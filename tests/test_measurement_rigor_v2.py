"""Unit tests for Rooflab Measurement Rigor v2 upgrades (Items #5, #6, #7, #11, #13, #14, #15) and idle P8 doctor check."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from rooflab.cli import main as cli_main
from rooflab.doctor import run_doctor
from rooflab.doe_tuner import analyze_plackett_burman, generate_plackett_burman_design
from rooflab.gate_policy import RELEASE_GATE_POLICY, evaluate_gate_verdict
from rooflab.live_monitor import correlate_telemetry
from rooflab.stats_gate import (
    analyze_paired_ab,
    decompose_spec_throughput,
    paired_non_inferiority_test,
    summarize_decode_energy_window,
    validate_spec_decomposition,
)


class TestMeasurementRigorV2(unittest.TestCase):
    # --- Item #5: SW_POWER_CAP balanced vs asymmetric vs thermal throttle ---
    def test_item5_balanced_sw_power_cap_passes_and_asymmetric_fails(self) -> None:
        arms = ["off", "on", "on", "off", "on", "off", "off", "on"]
        vals = [1000.0, 880.0, 882.0, 1002.0, 879.0, 999.0, 1001.0, 881.0]

        # Both arms spend 100% at intentional 330 W SW_POWER_CAP -> MUST PASS (not confound)
        bal_samples = [
            {
                "t_ms": float(i * 50 + 25),
                "temp_c": 65.0,
                "power_w": 329.0,
                "clk_sm_mhz": 1545.0,
                "clk_mem_mhz": 9751.0,
                "clk_mem_max_mhz": 9751.0,
                "pstate": 0,
                "throttle_reasons": "SW_POWER_CAP",
                "thermal_throttled": True,
                "vm_swap_kb": 0,
            }
            for i in range(16)
        ]
        res_bal = correlate_telemetry(vals, bal_samples, arm_labels=arms, higher_is_better=False)
        self.assertFalse(res_bal["confound_warning"], res_bal["confound_reasons"])
        self.assertTrue(res_bal["sensor_summary"]["sw_power_cap_balanced"])
        self.assertEqual(res_bal["sensor_summary"]["hard_throttle_sample_count"], 0)

        # Only OFF hits SW_POWER_CAP while ON runs uncapped -> MUST FAIL (asymmetric confound)
        asym_samples = []
        for idx, arm in enumerate(arms):
            for k in range(2):
                asym_samples.append(
                    {
                        "t_ms": float((idx * 2 + k) * 50 + 25),
                        "temp_c": 65.0,
                        "power_w": 329.0 if arm == "off" else 260.0,
                        "clk_sm_mhz": 1545.0,
                        "clk_mem_mhz": 9751.0,
                        "clk_mem_max_mhz": 9751.0,
                        "pstate": 0,
                        "throttle_reasons": "SW_POWER_CAP" if arm == "off" else "None",
                        "thermal_throttled": arm == "off",
                        "vm_swap_kb": 0,
                    }
                )
        res_asym = correlate_telemetry(vals, asym_samples, arm_labels=arms, higher_is_better=False)
        self.assertTrue(res_asym["confound_warning"])
        self.assertFalse(res_asym["sensor_summary"]["sw_power_cap_balanced"])
        self.assertTrue(any("Asymmetric SW_POWER_CAP" in r for r in res_asym["confound_reasons"]))

        # Hard thermal throttling ALWAYS fails even if balanced across arms
        therm_samples = [dict(s, throttle_reasons="SW_THERMAL") for s in bal_samples]
        res_therm = correlate_telemetry(vals, therm_samples, arm_labels=arms, higher_is_better=False)
        self.assertTrue(res_therm["confound_warning"])
        self.assertGreater(res_therm["sensor_summary"]["hard_throttle_sample_count"], 0)

    # --- Item #6: Physically bounded clock adjustment (Inkling pass + pure-clock fail + power-cap sag) ---
    def test_item6_bounded_clock_slope_preserves_inkling_and_rejects_pure_clock_gain(self) -> None:
        arms = ["off", "off", "off", "off", "on", "on", "on", "on"]
        tps = [60.1, 59.9, 60.2, 59.8, 134.5, 134.8, 134.2, 125.63]
        clks = [1900.0, 1901.0, 1902.0, 1901.0, 1949.0, 1950.0, 1949.0, 1954.0]
        samples = [
            {
                "t_ms": float(i * 100 + 50),
                "temp_c": 62.0,
                "power_w": 300.0,
                "clk_sm_mhz": c,
                "clk_mem_mhz": 9751.0,
                "clk_mem_max_mhz": 9751.0,
                "pstate": 0,
                "throttle_reasons": "None",
                "thermal_throttled": False,
                "vm_swap_kb": 0,
            }
            for i, c in enumerate(clks)
        ]
        res_ink = correlate_telemetry(tps, samples, arm_labels=arms, higher_is_better=True)
        self.assertGreater(res_ink["clock_adjusted_gain_pct"], 110.0)
        self.assertLess(res_ink["clock_adjusted_gain_pct"], 125.0)
        self.assertGreaterEqual(res_ink["ols_adjustment"]["clock_elasticity_clamped"], 0.0)
        self.assertLessEqual(res_ink["ols_adjustment"]["clock_elasticity_clamped"], 1.0)
        self.assertFalse(res_ink["confound_warning"], res_ink["confound_reasons"])

        # Pure clock-driven fake gain (+4% from +4% SM clock, elasticity = 1.0) -> MUST FAIL
        fake_clks = [1800.0, 1810.0, 1790.0, 1805.0, 1872.0, 1882.0, 1862.0, 1877.0]
        fake_tps = [100.0 * (c / 1800.0) for c in fake_clks]
        fake_samples = [dict(samples[i], clk_sm_mhz=fake_clks[i]) for i in range(8)]
        res_fake = correlate_telemetry(fake_tps, fake_samples, arm_labels=arms, higher_is_better=True)
        self.assertGreater(res_fake["raw_gain_pct"], 3.5)
        self.assertLess(abs(res_fake["clock_adjusted_gain_pct"]), 0.2)
        self.assertTrue(res_fake["confound_warning"])

        # Conservative power-capped utilization sag: faster ON arm pulls SM boost clock LOWER
        # (-6.2%, r = -0.99). Must NOT flag confound_warning because ON won DESPITE lower SM clock.
        cons_tps = [163.0, 162.8, 163.1, 162.9, 323.5, 323.1, 322.8, 323.2]
        cons_clks = [1950.0, 1945.0, 1950.0, 1948.0, 1830.0, 1825.0, 1830.0, 1828.0]
        cons_samples = [
            dict(samples[i], clk_sm_mhz=cons_clks[i], power_w=328.0, throttle_reasons="SW_POWER_CAP")
            for i in range(8)
        ]
        res_cons = correlate_telemetry(cons_tps, cons_samples, arm_labels=arms, higher_is_better=True)
        self.assertGreater(res_cons["raw_gain_pct"], 95.0)
        self.assertGreater(res_cons["clock_adjusted_gain_pct"], 95.0)
        self.assertFalse(res_cons["confound_warning"], res_cons["confound_reasons"])

    # --- Item #7: Mandatory AA noise floor in release gate ---
    def test_item7_release_gate_requires_noise_floor(self) -> None:
        v_missing = evaluate_gate_verdict(
            n_pairs=6,
            mean_delta_pct=3.0,
            p_perm=0.03125,
            ci_low_pct=2.0,
            ci_high_pct=4.0,
            noise_floor_pct=None,
            policy=RELEASE_GATE_POLICY,
        )
        self.assertFalse(v_missing.passed)
        self.assertEqual(v_missing.verdict, "NEEDS_AA_CALIBRATION")

        v_ok = evaluate_gate_verdict(
            n_pairs=6,
            mean_delta_pct=3.0,
            p_perm=0.03125,
            ci_low_pct=2.0,
            ci_high_pct=4.0,
            noise_floor_pct=0.5,
            policy=RELEASE_GATE_POLICY,
        )
        self.assertTrue(v_ok.passed)
        self.assertEqual(v_ok.verdict, "STAT_WIN")

        ab_missing = analyze_paired_ab(
            [100.0] * 6,
            [104.0] * 6,
            noise_floor_pct=None,
            policy=RELEASE_GATE_POLICY,
        )
        self.assertEqual(ab_missing.stat_verdict, "NEEDS_AA_CALIBRATION")

    # --- Item #11: Speculative throughput decomposition (tau / t_step) ---
    def test_item11_spec_decomposition_passes_matched_and_fails_swapped_domain(self) -> None:
        step_ms = [10.0, 10.05, 9.95, 10.0]
        taus = [3.5, 3.6, 3.4, 3.5, 1.8, 1.9, 1.7, 1.8]
        domains = ["code", "code", "code", "code", "prose", "prose", "prose", "prose"]
        dec = decompose_spec_throughput(step_ms, taus, domain_labels=domains)
        self.assertAlmostEqual(dec["by_domain"]["code"]["predicted_tps"], 350.0, delta=2.0)
        self.assertAlmostEqual(dec["by_domain"]["prose"]["predicted_tps"], 180.0, delta=2.0)

        v_pass = validate_spec_decomposition(dec["by_domain"]["code"]["predicted_tps"], 345.0, max_rel_err_pct=10.0)
        self.assertTrue(v_pass["passed"])

        v_fail = validate_spec_decomposition(dec["by_domain"]["code"]["predicted_tps"], 182.0, max_rel_err_pct=10.0)
        self.assertFalse(v_fail["passed"])

    # --- Item #13: Paired question-level non-inferiority test (Miller 2024) ---
    def test_item13_paired_non_inferiority_reproduces_564_prompt_table(self) -> None:
        qwen = paired_non_inferiority_test(n_total=564, n_stock_only=3, n_cand_only=3, margin_pp=1.0)
        self.assertAlmostEqual(qwen["diff_pp"], 0.0, delta=0.01)
        self.assertAlmostEqual(qwen["ci_low_pp"], -0.85, delta=0.05)
        self.assertTrue(qwen["non_inferior"])

        ink = paired_non_inferiority_test(n_total=564, n_stock_only=26, n_cand_only=24, margin_pp=1.0)
        self.assertAlmostEqual(ink["diff_pp"], -0.35, delta=0.02)
        self.assertAlmostEqual(ink["ci_low_pp"], -2.81, delta=0.05)
        self.assertFalse(ink["non_inferior"])
        self.assertGreater(ink["required_prompts_for_margin"], 3000)

    # --- Item #14: Decode-only energy window ---
    def test_item14_decode_energy_suppresses_sub_1pct_noise(self) -> None:
        e_small = summarize_decode_energy_window([280.0, 282.0], 10.0, 1000, baseline_j_per_tok=2.82)
        self.assertFalse(e_small["delta_reportable"])
        self.assertEqual(e_small["nvml_abs_error_pct"], 5.0)
        e_real = summarize_decode_energy_window([250.0, 250.0], 10.0, 1000, baseline_j_per_tok=2.82)
        self.assertTrue(e_real["delta_reportable"])

    # --- Item #15: Folded Plackett-Burman screening for 43 binary patches ---
    def test_item15_folded_plackett_burman_43_patches_exact_and_additivity_check(self) -> None:
        names = [f"patch_{i:02d}" for i in range(43)]
        design = generate_plackett_burman_design(names, foldover=True)
        self.assertEqual(design["design"], "PB48_foldover")
        self.assertEqual(design["n_runs"], 96)

        n = design["n_runs"]
        for c1 in range(43):
            col1 = [r["signs"][c1] for r in design["runs"]]
            self.assertEqual(sum(col1), 0)
            for c2 in range(c1, 43):
                dot = sum(r["signs"][c1] * r["signs"][c2] for r in design["runs"])
                self.assertEqual(dot, n if c1 == c2 else 0)

        true_eff = {name: 0.0 for name in names}
        true_eff["patch_00"] = -400.0
        true_eff["patch_17"] = -250.0
        true_eff["patch_42"] = +120.0
        base_off = 5000.0

        latencies = []
        for r in design["runs"]:
            lat = base_off + sum(true_eff[nm] for nm, on in r["params"].items() if on)
            latencies.append(lat)

        all_on = base_off + sum(true_eff.values())
        an = analyze_plackett_burman(design, latencies, all_off_us=base_off, all_on_us=all_on)
        eff_map = {e["factor"]: e["effect_us"] for e in an["effects"]}
        self.assertAlmostEqual(eff_map["patch_00"], -400.0, delta=1e-3)
        self.assertAlmostEqual(eff_map["patch_17"], -250.0, delta=1e-3)
        self.assertAlmostEqual(eff_map["patch_42"], +120.0, delta=1e-3)
        self.assertTrue(an["additivity_check"]["additive_ok"])

        lat_int = []
        for r in design["runs"]:
            lat = base_off + sum(true_eff[nm] for nm, on in r["params"].items() if on)
            if r["params"]["patch_00"] and r["params"]["patch_17"]:
                lat += 200.0
            lat_int.append(lat)
        an_int = analyze_plackett_burman(design, lat_int, all_off_us=base_off, all_on_us=all_on + 200.0)
        self.assertAlmostEqual(an_int["foldover_even_interaction_rms_us"], 50.0, delta=0.1)
        self.assertFalse(an_int["additivity_check"]["additive_ok"])

        an_cliff = analyze_plackett_burman(design, latencies, all_off_us=base_off, all_on_us=all_on + 250.0)
        self.assertFalse(an_cliff["additivity_check"]["additive_ok"])
        self.assertGreater(an_cliff["additivity_check"]["interaction_residual_pct"], 15.0)

    # --- Doctor idle P8 PCIe ASPM fix ---
    def test_doctor_idle_p8_pcie_gen1_x16_pass_vs_active_and_x4_warn(self) -> None:
        def _host(**gpu_overrides: object) -> dict:
            gpu = {
                "index": 0,
                "vendor": "nvidia",
                "name": "NVIDIA GeForce RTX 3090",
                "vram_total_mib": 24576.0,
                "vram_used_mib": 120.0,
                "pstate": 8,
                "gpu_util_pct": 0.0,
                "clk_mem_mhz": 405.0,
                "clk_mem_max_mhz": 9751.0,
                "memory_temp_c": 46.0,
                "power_limit_w": 350.0,
                "default_power_limit_w": 350.0,
                "pcie_gen": 1,
                "pcie_gen_max": 4,
                "pcie_width": 16,
                "pcie_width_max": 16,
                "bar1_total_mib": 24576.0,
            }
            gpu.update(gpu_overrides)
            return {
                "os": {"system": "Linux"},
                "cpu": {"model": "Test CPU", "cores": 8},
                "ram": {"total_mib": 65536.0, "available_mib": 60000.0},
                "gpus": [gpu],
            }

        cmap_idle = {c["id"]: c for c in run_doctor(host_info=_host())["checks"]}
        self.assertEqual(cmap_idle["nvidia_gpu0_pcie_link"]["status"], "PASS")
        self.assertIn("idle P8 ASPM", cmap_idle["nvidia_gpu0_pcie_link"]["measured"])

        cmap_act = {
            c["id"]: c
            for c in run_doctor(host_info=_host(pstate=0, gpu_util_pct=85.0))["checks"]
        }
        self.assertEqual(cmap_act["nvidia_gpu0_pcie_link"]["status"], "WARN")

        cmap_x4 = {
            c["id"]: c
            for c in run_doctor(host_info=_host(pcie_width=4, pcie_width_max=16))["checks"]
        }
        self.assertEqual(cmap_x4["nvidia_gpu0_pcie_link"]["status"], "WARN")

    # --- CLI Wiring End-to-End Tests ---
    def _run_cli_json(self, argv: list[str]) -> tuple[int, dict]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(argv)
        return rc, json.loads(buf.getvalue())

    def test_cli_stats_ab_release_policy_gate(self) -> None:
        rc_miss, out_miss = self._run_cli_json(
            [
                "stats",
                "ab",
                "--off",
                "100,100,100,100,100,100",
                "--on",
                "104,104,104,104,104,104",
                "--release-policy",
            ]
        )
        self.assertEqual(rc_miss, 2)
        self.assertEqual(out_miss["stat_verdict"], "NEEDS_AA_CALIBRATION")

        rc_ok, out_ok = self._run_cli_json(
            [
                "stats",
                "ab",
                "--off",
                "100,100,100,100,100,100",
                "--on",
                "104,104,104,104,104,104",
                "--noise-floor",
                "0.5",
                "--release-policy",
            ]
        )
        self.assertEqual(rc_ok, 0)
        self.assertEqual(out_ok["stat_verdict"], "STAT_WIN")

    def test_cli_stats_spec_decompose_and_validate(self) -> None:
        rc, out = self._run_cli_json(
            [
                "stats",
                "spec-decompose",
                "--step-ms",
                "10.0,10.05,9.95,10.0",
                "--accepted",
                "3.5,3.6,3.4,3.5,1.8,1.9,1.7,1.8",
                "--domains",
                "code,code,code,code,prose,prose,prose,prose",
                "--measured-tps",
                "345.0",
                "--validate-domain",
                "code",
                "--strict",
            ]
        )
        self.assertEqual(rc, 0)
        self.assertAlmostEqual(out["by_domain"]["code"]["predicted_tps"], 350.0, delta=2.0)
        self.assertTrue(out["validation"]["passed"])

        rc_fail, out_fail = self._run_cli_json(
            [
                "stats",
                "spec-decompose",
                "--step-ms",
                "10.0,10.0",
                "--accepted",
                "3.5,3.5,1.8,1.8",
                "--domains",
                "code,code,prose,prose",
                "--measured-tps",
                "180.0",
                "--validate-domain",
                "code",
                "--strict",
            ]
        )
        self.assertEqual(rc_fail, 2)
        self.assertFalse(out_fail["validation"]["passed"])

    def test_cli_stats_non_inferiority(self) -> None:
        rc_pass, out_pass = self._run_cli_json(
            [
                "stats",
                "non-inferiority",
                "--n-total",
                "564",
                "--n-stock-only",
                "3",
                "--n-cand-only",
                "3",
                "--margin-pp",
                "1.0",
                "--strict",
            ]
        )
        self.assertEqual(rc_pass, 0)
        self.assertTrue(out_pass["non_inferior"])

        rc_fail, out_fail = self._run_cli_json(
            [
                "stats",
                "non-inferiority",
                "--n-total",
                "564",
                "--n-stock-only",
                "26",
                "--n-cand-only",
                "24",
                "--margin-pp",
                "1.0",
                "--strict",
            ]
        )
        self.assertEqual(rc_fail, 2)
        self.assertFalse(out_fail["non_inferior"])

        rc_vec, out_vec = self._run_cli_json(
            [
                "stats",
                "non-inferiority",
                "--stock-correct",
                "1,1,1,0,1,1,1,1,1,1",
                "--cand-correct",
                "1,1,1,0,1,1,1,1,1,1",
                "--margin-pp",
                "1.0",
                "--strict",
            ]
        )
        self.assertEqual(rc_vec, 0)
        self.assertEqual(out_vec["n_discordant"], 0)
        self.assertTrue(out_vec["non_inferior"])

    def test_cli_doe_pb_design_and_analysis(self) -> None:
        rc_d, design = self._run_cli_json(["doe", "pb", "--factors", "p0,p1,p2"])
        self.assertEqual(rc_d, 0)
        self.assertEqual(design["design"], "PB12_foldover")
        self.assertEqual(design["n_runs"], 24)

        true_eff = {"p0": -100.0, "p1": -50.0, "p2": 20.0}
        lats = [
            1000.0 + sum(true_eff[k] for k, on in r["params"].items() if on)
            for r in design["runs"]
        ]
        with tempfile.TemporaryDirectory() as td:
            dpath = Path(td) / "pb_design.json"
            dpath.write_text(json.dumps(design), encoding="utf-8")
            rc_a, an = self._run_cli_json(
                [
                    "doe",
                    "pb",
                    "--design-json",
                    str(dpath),
                    "--latencies",
                    ",".join(str(x) for x in lats),
                    "--all-off-us",
                    "1000.0",
                    "--all-on-us",
                    "870.0",
                    "--strict",
                ]
            )
            self.assertEqual(rc_a, 0)
            eff_map = {e["factor"]: e["effect_us"] for e in an["effects"]}
            self.assertAlmostEqual(eff_map["p0"], -100.0, delta=1e-3)
            self.assertAlmostEqual(eff_map["p1"], -50.0, delta=1e-3)
            self.assertAlmostEqual(eff_map["p2"], 20.0, delta=1e-3)
            self.assertTrue(an["additivity_check"]["additive_ok"])

            rc_bad, an_bad = self._run_cli_json(
                [
                    "doe",
                    "pb",
                    "--design-json",
                    str(dpath),
                    "--latencies",
                    ",".join(str(x) for x in lats),
                    "--all-off-us",
                    "1000.0",
                    "--all-on-us",
                    "950.0",
                    "--strict",
                ]
            )
            self.assertEqual(rc_bad, 2)
            self.assertFalse(an_bad["additivity_check"]["additive_ok"])

    # --- Regression guard for cross-OS Windows mode on Linux AMD hosts ---
    def test_detect_host_hardware_windows_mode_ignores_linux_drm_sysfs(self) -> None:
        from rooflab.roofline_probe import _profile_from_detected_host, detect_host_hardware

        fake_win = {
            "cpu_model": "AMD Ryzen AI Max+ 395 w/ Radeon 8060S",
            "physical_cores": 16,
            "logical_cpus": 32,
            "cpu_isa": ["AVX2"],
            "ram_total_mib": 131072,
            "ram_available_mib": 100000,
            "commit_limit_mib": 131072,
            "commit_used_mib": 20000,
            "swap_used_mib": 0,
            "power_plan": "high_performance",
            "display_adapters": [
                {
                    "vendor": "AMD",
                    "name": "AMD Radeon 8060S Graphics",
                    "arch": "gfx1151",
                    "pci_device_id": "0x1586",
                    "is_uma": True,
                    "vram_total_mib": 512,
                    "vram_used_mib": None,
                    "vram_free_mib": None,
                    "gtt_total_mib": None,
                    "gtt_used_mib": None,
                    "gtt_free_mib": None,
                }
            ],
        }
        host = detect_host_hardware(
            system_name="Windows",
            which_fn=lambda _: None,
            windows_probe_fn=lambda: fake_win,
        )
        self.assertEqual(len(host["gpus"]), 1)
        self.assertIsNone(host["gpus"][0].get("gtt_total_mib"))
        prof, _ = _profile_from_detected_host(host)
        self.assertEqual(prof.gpu_vram_mib, 512 + 65536)

    # --- Security & boundary input validation abuse cases ---
    def test_boundary_input_validation_rejects_malformed_design_and_alpha(self) -> None:
        bad_design: Any = []
        with self.assertRaises(TypeError):
            analyze_plackett_burman(bad_design, [])
        with self.assertRaises(ValueError):
            analyze_plackett_burman({"runs": [], "factor_names": ["p0"]}, [])
        with self.assertRaises(ValueError):
            analyze_plackett_burman({"runs": [{"signs": [1]}], "factor_names": ["p0", "p1"]}, [100.0])
        with self.assertRaises(ValueError):
            analyze_plackett_burman({"runs": [{"signs": [1]}, {"signs": [1]}], "factor_names": ["p0"]}, [100.0, 100.0])
        with self.assertRaises(ValueError):
            paired_non_inferiority_test(n_total=100, n_stock_only=0, n_cand_only=0, alpha=0.0)
        with self.assertRaises(ValueError):
            paired_non_inferiority_test(n_total=100, n_stock_only=0, n_cand_only=0, alpha=1.2)
        with self.assertRaises(ValueError):
            decompose_spec_throughput([10.0], [3.0, 3.1], alpha=1.0)
        with self.assertRaises(ValueError):
            validate_spec_decomposition(300.0, 300.0, max_rel_err_pct=-1.0)


if __name__ == "__main__":
    unittest.main()
