# Rooflab Measurement Rigor v2: Fair Comparisons & High-Yield Experimental Design

Status: `2026-12-27` (shipped in `rooflab v0.7.0`; verified on quiet-host RTX 3090 @ `330 W` in [V07_RELEASE_GATE_REPORT_RTX3090.md](V07_RELEASE_GATE_REPORT_RTX3090.md)).
Origin: Methodology audit of `rooflab` against primary benchmarking literature (Kalibera & Jones 2013, Hoefler & Belli 2015, Yuan et al. 2025, Miller 2024, Yang et al. 2023, Mytkowicz et al. 2009).

---

## 1. Core Code & CLI Upgrades (`rooflab v0.7.0`)

| Item | Module / CLI | Bug / Gap Fixed | Verification Contract |
| :--- | :--- | :--- | :--- |
| **#5 Intentional Power-Cap Handling** | `rooflab/live_monitor.py` (`correlate_telemetry`) | Previously, any single `SW_POWER_CAP` sample set `confound_warning=True` -> `VOID_CONFOUND`, invalidating runs at an intentional power limit (`330 W` / `350 W`). Now hard thermal/HW throttling (`SW_THERMAL`, `HW_THERMAL`, `HW_SLOWDOWN`, `HW_POWER_BRAKE`) always voids; pure `SW_POWER_CAP` is gated by **per-arm residency imbalance** (`abs(on_pct - off_pct) >= 15.0 pp`). | Passes when both arms spend equal time at `SW_POWER_CAP`; fails when only one arm hits `SW_POWER_CAP` or any thermal throttle occurs. |
| **#6 Physically Bounded Clock Adjustment** | `rooflab/live_monitor.py` (`_ols_fit_covariates`, `correlate_telemetry`) | Unconstrained OLS could extrapolate an absurd slope from tiny within-arm clock jitter + one outlier (e.g. collapsing a real `+122%` gain to `+37.9%` on a `2.5%` clock difference). Now fits log-elasticity clamped to physical bounds `e in [0, 1]` (sign-consistent with `higher_is_better`), scales multiplicatively (`(f_ref / f)^e`), and distinguishes conservative utilization-driven power-cap boost sag (where a faster arm wins despite lower SM clocks) from clock-inflated confounds. | Real `2.22x` speedup with `2.5%` clock delta stays `~2.16x..2.22x`; fake `+4%` gain caused purely by `+4%` clock drops to `~0%` and triggers `confound_warning=True`; faster arm winning despite lower SM clock under fixed power cap does not falsely void. |
| **#7 Mandatory AA Noise Floor (Release Gate)** | `rooflab/gate_policy.py` (`RELEASE_GATE_POLICY`), `rooflab stats ab --release-policy` | `--noise-floor` was optional everywhere. `RELEASE_GATE_POLICY = GatePolicy(require_noise_floor=True)` blocks `STAT_WIN` (`NEEDS_AA_CALIBRATION`, CLI exit `2`) unless a calibrated `rooflab stats aa` floor is provided. | Missing `--noise-floor` under `--release-policy` returns `NEEDS_AA_CALIBRATION` (exit `2`), never `STAT_WIN`. |
| **#11 Speculative Throughput Decomposition** | `rooflab/stats_gate.py`, `rooflab stats spec-decompose` | Repeating the same 4 prompts 6 times only gives `n = 4` prompt degrees of freedom. Now decomposes `tps = 1000 * tau / t_step_ms`: hardware `t_step_ms` (few runs) x prompt acceptance `tau` (cheaply counted over 40..150+ prompts) with per-domain 95% CIs and optional `--measured-tps --strict` validation. | Prediction matches live `tps` on held-out prompts; fails when domain acceptances (code vs prose) are swapped. |
| **#13 Paired Non-Inferiority Quality Test** | `rooflab/stats_gate.py`, `rooflab stats non-inferiority` | Replaces informal `"0% quality loss"` wording with a pre-specified paired question-level non-inferiority test (Miller 2024 discordant-pair SE, 95% CI vs `-margin_pp`, and required prompt count `required_prompts_for_margin`). | Reproduces `564`-prompt Qwen3.8-27B (`0.00 pp`, `[-0.85, +0.85]` -> non-inferior at `1 pp`) vs Inkling (`-0.35 pp`, `[-2.81, +2.10]` -> requires `> 3,000` prompts for `1 pp`), and certifies `N = 400` Gemma-4-26B at `1.0 pp`. |
| **#14 Decode-Only Energy Windowing** | `rooflab/stats_gate.py` (`summarize_decode_energy_window`) | Drops run 1 warmup, isolates decode-only power/energy (excluding model load & idle), annotates `+/-5%` absolute NVML calibration error (Yang et al. 2023), and suppresses delta claims `< 1.0%`. | Flags `< 1%` energy deltas as `delta_reportable=False` while preserving relative same-card comparisons. |
| **#15 Folded Plackett-Burman Patch Screening** | `rooflab/doe_tuner.py`, `rooflab doe pb` | Screens up to 47 binary patch kill-switches in 48 runs (or 96 folded runs to de-alias 2-factor interactions) using exact Paley Type I matrices (`PB12/20/24/48`) in additive `us/token`, cutting run count 5-10x vs OAT while halving SE (`0.29 sigma` vs `0.58 sigma`). Includes mandatory `sum(effects)` vs `(all_on - all_off)` additivity cross-check. | Exact `X^T X = N * I`, exact additive recovery of 43 synthetic switches, and interaction residual alarm when non-additive coupling exceeds 15%. |

---

## 2. Mandatory Release Runbook (GPU Measurements Required Before Public Release Claims)

These items cannot be solved in Python alone and MUST execute on a quiet host before publishing release claims:

1. **Compare against Best Stock (#1):** Report both same-mode stock (`Stock-MTP`) and fastest stock baseline (`Stock-Plain`).
2. **Three-Arm Build Audit (#2):** Measure (a) unmodified upstream `llama.cpp` build, (b) patched build with all kill-switches OFF, and (c) patched build with patches ON. Never substitute kill-switches-OFF for unmodified Stock.
3. **Stock-vs-Stock Quality Baseline (#3) & Release-Build Quality (#4):** Run quality evaluation on the actual shipped binary, target GPU (`RTX 3090`), and production KV dtype (`Q8_0`), reporting text exact-match, verdict-flip rate, and KL alongside the stock-vs-stock baseline.
4. **Fixed-Text Logit KL Audit via `llama-perplexity` (#12):** Measure full-sequence logit divergence on fixed text (so a single greedy flip does not truncate the remainder) plus a stock-vs-stock `-ub` noise floor:
   ```bash
   ./stock/llama-perplexity -m model.gguf -f text.txt --kl-divergence-base stock.kld
   ./stock/llama-perplexity -m model.gguf -ub 256 --kl-divergence-base stock.kld --kl-divergence
   ./rooflab/llama-perplexity -m model.gguf --kl-divergence-base stock.kld --kl-divergence
   ```
   Complement with forced-token `B=1` / verify-kernel checks for decode paths not exercised by batched perplexity.
5. **Same-Session AB/BA Only (#8):** Never combine cross-session baselines; stock and final release candidate must run in the same session (`AB/BA`).
6. **Prompt Power Sizing (#9) & Reproducibility Metadata (#10):** Size prompt counts to the observed discordant rate (e.g., `~40` prompts for `+/-10%` spec speedup, `~150` for `+/-5%`; paired non-inferiority margin pre-specified before running). Record binary SHA-256, full CLI, driver version, power limit, prompt set hash, and explicit reason for every warning.
7. **Kalibera-Jones Hierarchical Variance Pilot (#16):** One-time `3 sessions x 3 process starts x 3 runs` self-comparison per model to locate the dominant variance tier and allocate repetitions there.
8. **Strict Search-vs-Confirm Split (#17):** Keep fast exploratory screening separate from publication; freeze the final binary once and run a single confirmatory measurement on held-out prompts in a fresh session. Aggregate overall scores from times/rates rather than ratios of ratios (Hoefler & Belli 2015).

### Publication Wording Rule
Use **"no measurable accuracy loss on N prompts (paired 95% CI [lo, hi] pp)"** with explicit model, binary, and pre-specified margin instead of unqualified `"0% quality loss"`.

---

## 3. References
1. Kalibera, Jones (2013): *Rigorous Benchmarking in Reasonable Time* (`doi:10.1145/2491894.2464160`)
2. `llama.cpp` `tools/perplexity/README.md` (`--kl-divergence-base`, `--kl-divergence`)
3. Yuan et al. (2025): *Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference* (`arXiv:2506.09501`)
4. Miller (2024): *Adding Error Bars to Evals* (`arXiv:2411.00640`)
5. Yang, Adamek, Armour (2023): *Part-time Power Measurements* (`arXiv:2312.02741`)
6. Mytkowicz et al. (2009): *Producing Wrong Data Without Doing Anything Obviously Wrong!* (`doi:10.1145/1508244.1508275`)
7. Hoefler, Belli (2015): *Scientific Benchmarking of Parallel Computing Systems* (`doi:10.1145/2807591.2807644`)
