# Rooflab v0.7 Measurement Rigor v2 Release Gate Report (RTX 3090 @ 330 W)

Date: `2026-12-27`
Model: `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (`14,249,045,120` bytes) + Stock MTP Drafter `gemma-4-26B-A4B-it-Q4_0-MTP.gguf` (`sha256: 747566fe...`)
Hardware: `NVIDIA GeForce RTX 3090` (`sm_86`, `24,576 MiB` GDDR6X, driver `620.85.02`, fixed power limit `330.0 W`, `VmSwap = 0 KB`, quiet host `loadavg1 = 1.60`, KV cache `-fa on -ctk q8_0 -ctv q8_0`)
Methodology Spec: [MEASUREMENT_RIGOR_V2.md](MEASUREMENT_RIGOR_V2.md)
Raw Receipt: [results/v07_release_gate_gemma4_26b_rtx3090_330w.json](../results/v07_release_gate_gemma4_26b_rtx3090_330w.json)

![rooflab v0.7.0 4-Phase Quiet-Host RTX 3090 Release Gate](../assets/figures/fig_v070_rtx3090_release_gate.png)

---

## 1. Binary & Suite Provenance (Item #10)

Both builds were compiled with the identical toolchain (`GCC 13.4.0`, `NVCC 12.8.93`, `CMAKE_CUDA_ARCHITECTURES=86`, `GGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3`, `GGML_CUDA_GRAPHS=ON`):

| Arm | Commit / Tree | `llama-server` SHA-256 | `llama-perplexity` SHA-256 | `libggml-cuda.so` SHA-256 |
| :--- | :--- | :--- | :--- | :--- |
| **Arm 0 (Unmodified Stock)** | `e300919cc` (`tag b12631`, exact merge-base) | `53c726123a7279f8...` | `5b74869b5c2cb99f...` | `e2b2a98f2bf1495a...` |
| **Arm 1 / Arm 2 (Patched)** | `9d5179326` (release branch) | `7e563272bda27e9a...` | `14a163ba27d58e30...` | `f6217cdba4e6fa8b...` |

Frozen evaluation suite SHA-256 hashes:
- Fixed-text KLD corpus: `8c5c72119d1a5ef56cd078e5f6967fbc8b34643e8d39e7500ef8bd6b239c6a7f`
- 48-prompt held-out speculative suite (`12` Code, `12` JSON, `12` Math, `12` German Prose): `78e01750a785e39d92d2452f6ccb3a650a376c77822e63fcfeeeadbdef9f618e`
- 100-question verifiable paired quality pilot suite: `a7c796d6720f34bccbf55b3da87515fb447296fa9485b3ac9d261795d98b5474`
- 400-question confirmatory paired non-inferiority quality suite (`100` Math, `100` Logic, `100` JSON, `100` Python Trace, `max_tokens = 512`): `d50eb206553b8e5176b21457213db1bb42428a137806de8587e924a4165602be`

---

## 2. Phase 1: Fixed-Text Logit KL Audit + Stock-vs-Stock Noise Floor (Items #3, #12)

### 2A. Full-Sequence Perplexity KLD (`llama-perplexity --kl-divergence-base`, `4` chunks x `512` tok = `2,048` tok, `Q8_0` KV)

| Comparison | Mean KLD (+/- SE) | Median KLD | 99% KLD | Same Top-1 (+/- SE) | RMS Delta-p | PPL(Q) / PPL(base) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Stock (`-ub 512`) vs Stock (`-ub 512`) repeat | `0.000000 +/- 0.000000` | `0.000000` | `0.000036` | `100.000 +/- 0.000%` | `0.001%` | `1.0607 +/- 0.0180` |
| **Stock (`-ub 256`) vs Stock (`-ub 512`) [Noise Floor]** | **`0.080424 +/- 0.008032`** | `0.014357` | `1.312078` | **`90.784 +/- 0.906%`** | `6.973%` | `1.0106 +/- 0.0254` |
| Patched-OFF (`-ub 512`) vs Stock (`-ub 512`) | `0.077666 +/- 0.007858` | `0.013157` | `1.234067` | `90.882 +/- 0.902%` | `6.550%` | `0.9979 +/- 0.0249` |
| **Patched-ON (`-ub 512`) vs Stock (`-ub 512`)** | **`0.081384 +/- 0.008027`** | `0.014550` | `1.179034` | **`91.275 +/- 0.884%`** | `7.139%` | `1.0333 +/- 0.0252` |

**Mechanism:** On a 128-expert Sparse MoE (`Gemma-4-26B-A4B`), changing only the micro-batch tiling (`-ub 512` vs `-ub 256`) inside unmodified upstream `llama.cpp` alters FP16/F32 reduction order enough to flip boundary top-8 MoE routing decisions on ~9% of tokens (`Mean KLD = 0.0804`). Both `Patched-OFF` (`0.0777`) and `Patched-ON` (`0.0814`, `Same Top-1 = 91.28% > 90.78%`) sit cleanly inside this unmodified Stock-vs-Stock noise floor (`Delta KLD = +0.0010 +/- 0.0114`, `z = 0.08`).

*Note on `PPL(Q) / PPL(base)`:* On the identical `Stock (-ub 512)` self-repeat, `test_ppl = 39.6739` matches `stock_base = 39.6739` exactly (`Mean KLD = 0.000000`, `Same Top-1 = 100.000%`), whereas upstream `llama-perplexity --kl-divergence` prints `base_ppl = 37.4039` (producing a constant `1.0607` ratio offset even on self-repeat); position-matched `Mean KLD` and `Same Top-1` are the primary divergence metrics.

### 2B. Teacher-Forced Small-Batch Decode / Verify Logits (`63` steps, Top-20 Logprobs)

| Comparison | Top-1 Agreement | Mean KLD | Max KLD | Max |Delta logprob| |
| :--- | :---: | :---: | :---: | :---: |
| Stock (`-ub 512`) repeat | `63 / 63 (100.00%)` | `0.000482` | `0.027355` | `0.2369` |
| **Stock (`-ub 8`) vs Stock (`-ub 512`) [Tiling Noise Floor]** | **`58 / 63 (92.06%)`** | **`0.076932`** | `1.622283` | `2.7434` |
| Patched-OFF Plain vs Stock | `62 / 63 (98.41%)` | `0.021266` | `0.362909` | `1.8496` |
| **Patched-ON Plain vs Stock** | **`59 / 63 (93.65%)`** | **`0.052806`** | `1.078139` | `3.3832` |
| **Patched-ON MTP vs Stock** | **`59 / 63 (93.65%)`** | **`0.052806`** | `1.078139` | `3.3822` |

Both `Patched-ON Plain` and `Patched-ON MTP` produce identical logits (`59/63`) and sit `31.4%` below Stock's own `-ub 8` micro-batch tiling KLD (`0.0528` vs `0.0769`).

---

## 3. Phase 2: Kalibera-Jones `3 x 3 x 3` Variance Pilot & AA Noise Floor (Items #7, #16)

Self-comparison of unmodified `Stock-Plain` (`llama-bench -p 0 -n 128 -r 4`, dropping repetition 1 warmup across `3 sessions x 3 fresh process starts x 3 measured runs = 27` runs):

- **Grand Mean:** `168.38 t/s` (`total_std = 0.495 t/s`, `CV = 0.294%`, `drift_warning = false`)
- **Nested Random-Effects Variance Decomposition:**
  - `process_start`: **`53.73%`** (dominant tier -> justifies fresh-process alternating AB/BA pairs)
  - `session`: `29.50%`
  - `within_run`: `16.77%`
- **Calibrated Release Gate AA Noise Floor (`rooflab stats aa`):** **`0.582%`** (`p95_abs_pair_diff_all27 = 0.469%`, `2 * paired_diff_std_proc9 = 0.582%`).

---

## 4. Phase 3: Three-Arm Same-Session AB/BA Release Benchmark (Items #1, #2, #5, #6, #8, #11, #14, #17)

All comparisons ran in one quiet session (`N = 6` counterbalanced `AB/BA/BA/AB/AB/BA` fresh-process pairs, run-1 warmup dropped, decode-only 50 ms NVML telemetry window, `VmSwap = 0 KB`, RTX 3090 @ `330 W`, evaluated with `rooflab stats ab --release-policy --noise-floor 0.582`):

| Comparison | OFF (t/s) | ON (t/s) | Speedup (95% t-CI) | `p_perm` | Release Verdict | Clock-Adj Gain | Decode Energy (J/tok, +/-5% NVML abs) | Telemetry Confound |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Plain Release:** Stock-Plain vs Patched-ON Plain | `163.03` | **`323.10`** | **`+98.19%`** `[+97.89, +98.49]%` (**`1.982x`**) | `0.03125` | **`STAT_WIN`** | `+98.50%` | `1.899 -> 0.887` (**`-53.31%`**) | `False` (`0` hard thr, balanced `330 W` cap) |
| **Best-Stock MTP Release:** Stock-MTP vs Patched-ON MTP | `206.28` | **`435.08`** | **`+110.92%`** `[+110.06, +111.78]%` (**`2.109x`**) | `0.03125` | **`STAT_WIN`** | `+110.92%` | `1.446 -> 0.606` (**`-58.10%`**) | `False` (`0` hard thr, balanced `330 W` cap) |
| **Plain-to-MTP End-to-End:** Stock-Plain vs Patched-ON MTP | `161.83` | **`432.62`** | **`+167.35%`** `[+165.58, +169.11]%` (**`2.673x`**) | `0.03125` | **`STAT_WIN`** | `+167.00%` | `1.910 -> 0.610` (**`-68.07%`**) | `False` (`0` hard thr, balanced `330 W` cap) |
| **Kill-Switch Audit (Arm 1):** Stock-Plain vs Patched-OFF (`496` switches OFF) | `162.77` | `144.52` | `-11.21%` `[-11.87, -10.55]%` (`0.888x`) | `0.03125` | `STAT_REGRESSION` | `-11.34%` | `1.891 -> 2.115` (`+11.84%`) | `True` (`13` `SW_THERMAL` samples, `11` graph reallocs) |

**Three-Arm Audit Finding (Item #2):** Disabling all `496` `ORION_DISABLE_*` switches simultaneously causes `11` extra graph reallocations and drops throughput `-11.21%` below unmodified upstream Stock (`144.52` vs `162.77 t/s`). This proves quantitatively why **Arm 0 (Unmodified Upstream Stock)** must be used as the release baseline and kill-switches-OFF must never substitute for Stock.

**Conservative Utilization-Driven Power-Cap Boost Sag Finding (Items #5, #6):** Under the fixed `330 W` power limit, the faster `Patched-ON` arms drive higher GPU utilization and therefore run at `6.2%..7.6%` *lower* SM boost clocks (`1785..1830 MHz`) than `Stock` (`1950..1965 MHz`), producing a negative clock-throughput correlation (`r = -0.96..-0.97`, i.e., `Patched-ON` won *despite* lower SM clocks). `rooflab/live_monitor.py` was upgraded and regression-tested to distinguish conservative anti-favoring power-cap boost sag from clock-inflated confounds.

### 4B. 48-Prompt Held-Out Multi-Domain Speculative Decomposition (Item #11, Hoefler & Belli Aggregation)

Measured across `48` held-out prompts (`12` Code, `12` JSON, `12` Math, `12` German Prose, `max_tokens = 192`):

| Domain (`n=12` each) | Stock-MTP `tau` (`95% CI`) | Stock-MTP Live / Pred (`err`) | Patched-ON MTP `tau` (`95% CI`) | Patched-ON MTP Live / Pred (`err`) | Live Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `code` | `3.071` `[2.905, 3.237]` | `228.85` / `228.55 t/s` (`0.13%`) | `3.090` `[2.930, 3.249]` | **`490.60`** / `492.75 t/s` (`0.44%`) | **`2.144x`** |
| `german_prose` | `2.571` `[2.477, 2.664]` | `192.35` / `191.30 t/s` (`0.54%`) | `2.512` `[2.419, 2.605]` | **`406.90`** / `400.60 t/s` (`1.55%`) | **`2.115x`** |
| `json` | `3.465` `[3.264, 3.666]` | `253.04` / `257.85 t/s` (`1.90%`) | `3.295` `[3.097, 3.493]` | **`520.68`** / `525.44 t/s` (`0.91%`) | **`2.058x`** |
| `math` | `3.368` `[3.179, 3.557]` | `247.15` / `250.64 t/s` (`1.41%`) | `3.315` `[3.102, 3.528]` | **`513.46`** / `528.65 t/s` (`2.96%`) | **`2.078x`** |
| **Overall (`n=48`)** | **`3.119`** (`t_step = 13.437 ms`) | **`227.51`** / `232.09 t/s` (`2.02%` PASS) | **`3.053`** (`t_step = 6.271 ms`) | **`477.97`** / `486.86 t/s` (`1.86%` PASS) | **`2.101x`** |

Every domain and overall validation passes `< 3.0%` relative error (`max_rel_err_pct = 10.0%`), confirming the `2.143x` hardware verification step reduction (`13.437 -> 6.271 ms`) drives the entire speedup cleanly across all four domains.

---

## 5. Phase 4: Release-Build Paired Non-Inferiority Quality Audit (Items #3, #4, #9, #13)

### 5A. Confirmatory 400-Question Paired Non-Inferiority Audit (`N = 400`, `max_tokens = 512`, `margin_pp = 1.0`)

Executed on the shipped RTX 3090 binary (`330 W`, `Q8_0` KV, `VmSwap = 0 KB`) across `N = 400` deterministic verifiable prompts (`100` Arithmetic/Modular Math, `100` Boolean Logic, `100` Structured JSON Extraction/Aggregation, `100` Python Execution Trace; suite SHA-256 `d50eb206553b8e51...`), including an unmodified **Stock-vs-Stock micro-batch tiling baseline** (`-ub 1024` vs `-ub 16`), evaluated via `rooflab stats non-inferiority --margin-pp 1.0 --strict`:

- **Per-Arm Accuracy & Wall Time (`400` completions each, `VmSwap = 0 KB`):**
  - `stock_plain_ub1024`: `390/400 (97.50%)` (`math 99/100, logic 100/100, json 100/100, python_trace 91/100`, `trunc = 11`, `397.1 s`)
  - `stock_plain_ub16`: `392/400 (98.00%)` (`math 99/100, logic 100/100, json 100/100, python_trace 93/100`, `trunc = 9`, `422.4 s`)
  - `patched_on_plain`: `391/400 (97.75%)` (`math 99/100, logic 100/100, json 100/100, python_trace 92/100`, `trunc = 9`, `217.7 s`, `1.824x` E2E)
  - `stock_mtp`: `392/400 (98.00%)` (`math 99/100, logic 100/100, json 100/100, python_trace 93/100`, `trunc = 8`, `252.8 s`)
  - `patched_on_mtp`: `393/400 (98.25%)` (`math 99/100, logic 100/100, json 100/100, python_trace 94/100`, `trunc = 6`, **`140.1 s`**, **`1.804x`** vs Stock-MTP / **`2.834x`** vs Stock-Plain E2E)

| Comparison (`N = 400`, `margin_pp = 1.0`) | Base Acc | Cand Acc | Exact Text Match | Verdict Flips (`b`, `c`) | Paired Delta (95% CI) | Non-Inferior (`1.0 pp`) | Publication-Safe Wording |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Stock (`-ub 1024`) vs Stock (`-ub 16`) [Noise Baseline]** | `97.50%` | `98.00%` | `74.25%` | `2 / 400` (`0`, `2`) | `+0.50 pp` `[-0.19, +1.19]` | **PASS (`req N=193`)** | no measurable accuracy loss on 400 prompts (paired 95% CI `[-0.19, +1.19]` pp) |
| **Patched-ON Plain vs Stock-Plain** | `97.50%` | **`97.75%`** | **`75.00%`** | **`1 / 400`** (`0`, `1`) | **`+0.25 pp`** `[-0.24, +0.74]` | **PASS (`req N=97`)** | no measurable accuracy loss on 400 prompts (paired 95% CI `[-0.24, +0.74]` pp) |
| **Patched-ON MTP vs Stock-MTP (Best-Stock)** | `98.00%` | **`98.25%`** | **`76.75%`** | **`3 / 400`** (`1`, `2`) | **`+0.25 pp`** `[-0.60, +1.10]` | **PASS (`req N=289`)** | no measurable accuracy loss on 400 prompts (paired 95% CI `[-0.60, +1.10]` pp) |
| **Patched-ON MTP vs Stock-Plain** | `97.50%` | **`98.25%`** | **`75.25%`** | **`3 / 400`** (`0`, `3`) | **`+0.75 pp`** `[-0.10, +1.60]` | **PASS (`req N=289`)** | no measurable accuracy loss on 400 prompts (paired 95% CI `[-0.10, +1.60]` pp) |

All four comparisons pass `rooflab stats non-inferiority --margin-pp 1.0 --strict` with full statistical power (`required_prompts_for_margin <= 289 < 400`), and every patched comparison achieves higher exact-text agreement (`75.00%..76.75%`) than unmodified Stock-vs-Stock micro-batch tiling (`74.25%`).

### 5B. Earlier 100-Question Pilot (`N = 100`, `max_tokens = 48`)

Initial pilot (`N = 100`, `max_tokens = 48`) passed `Patched-ON Plain vs Stock-Plain` (`+1.00 pp [-0.95, +2.95]`) and `Patched-ON MTP vs Stock-Plain` (`0/100` flips, `[+0.00, +0.00]`), while flagging `Patched-ON MTP vs Stock-MTP` (`1/100` flip, `[-2.95, +0.95]`) as underpowered (`req N = 385`) and prompting the full `N = 400`, `max_tokens = 512` confirmatory run in Section 5A above.

Per [MEASUREMENT_RIGOR_V2.md](MEASUREMENT_RIGOR_V2.md), we report exact paired CIs and prompt counts rather than unqualified `"0% quality loss"`.
