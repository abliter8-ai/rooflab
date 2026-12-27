"""Zero-NumPy unit tests for `rooflab drafter-audit` and `rooflab shootout`."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

from rooflab.cli import main as cli_main
from rooflab.drafter_audit import audit_drafter_gguf, render_drafter_audit_ascii
from rooflab.shootout import (
    build_context_prompt,
    parse_arm_spec,
    render_shootout_markdown,
    render_shootout_svg,
    run_shootout,
    write_shootout_artifacts,
)
from rooflab.wsp_inspect import (
    GGUF_MAGIC,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
)


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_minimal_gguf(
    path: Path,
    *,
    kvs: dict[str, tuple[int, object]],
    tensors: list[tuple[str, list[int], int]],
) -> Path:
    buf = bytearray()
    buf += GGUF_MAGIC
    buf += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, (vtype, val) in kvs.items():
        buf += _pack_gguf_str(k)
        buf += struct.pack("<I", vtype)
        if vtype == GGUF_TYPE_STRING:
            buf += _pack_gguf_str(str(val))
        elif vtype == GGUF_TYPE_UINT32:
            buf += struct.pack("<I", int(val))
        else:
            raise ValueError(f"Unsupported test vtype {vtype}")
    offset = 0
    for name, dims, ggml_type_id in tensors:
        buf += _pack_gguf_str(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", int(d))
        buf += struct.pack("<IQ", int(ggml_type_id), int(offset))
        offset += 64
    rem = len(buf) % 32
    if rem:
        buf += b"\x00" * (32 - rem)
    buf += b"\x00" * max(64, offset)
    path.write_bytes(bytes(buf))
    return path


class TestDrafterAuditAndShootout(unittest.TestCase):
    def test_drafter_audit_catches_context_length_mismatch_and_validates_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            target = _write_minimal_gguf(
                root / "target.gguf",
                kvs={
                    "general.architecture": (GGUF_TYPE_STRING, "gemma4"),
                    "gemma4.context_length": (GGUF_TYPE_UINT32, 262144),
                    "gemma4.vocab_size": (GGUF_TYPE_UINT32, 262144),
                    "tokenizer.ggml.model": (GGUF_TYPE_STRING, "spm"),
                    "tokenizer.ggml.bos_token_id": (GGUF_TYPE_UINT32, 2),
                    "tokenizer.ggml.eos_token_id": (GGUF_TYPE_UINT32, 1),
                },
                tensors=[("token_embd.weight", [2816, 262144], 2)],
            )
            draft_short_ctx = _write_minimal_gguf(
                root / "draft_131k.gguf",
                kvs={
                    "general.architecture": (GGUF_TYPE_STRING, "gemma4-assistant"),
                    "gemma4-assistant.context_length": (GGUF_TYPE_UINT32, 131072),
                    "gemma4-assistant.vocab_size": (GGUF_TYPE_UINT32, 262144),
                    "tokenizer.ggml.model": (GGUF_TYPE_STRING, "spm"),
                    "tokenizer.ggml.bos_token_id": (GGUF_TYPE_UINT32, 2),
                    "tokenizer.ggml.eos_token_id": (GGUF_TYPE_UINT32, 1),
                },
                tensors=[
                    ("token_embd.weight", [1024, 262144], 2),
                    ("d2t", [65536], 27),
                    ("output.weight", [1024, 65536], 2),
                ],
            )
            cfg = root / "config.json"
            cfg.write_text(json.dumps({"max_position_embeddings": 262144}), encoding="utf-8")

            rep = audit_drafter_gguf(draft_short_ctx, target_path=target, config_json_path=cfg, compute_sha256=False)
            self.assertEqual(rep["verdict"], "FAIL")
            failed_names = {c["name"] for c in rep["checks"] if c["status"] == "FAIL"}
            self.assertIn("context_length_vs_target", failed_names)
            self.assertIn("context_length_vs_config_json", failed_names)
            self.assertEqual(rep["draft"]["d2t"]["mode"], "STANDALONE_EMBEDDED_D2T")
            self.assertIn("ROOFLAB DRAFTER AUDIT", render_drafter_audit_ascii(rep))

            # CLI must exit 2 on FAIL
            rc = cli_main(["drafter-audit", str(draft_short_ctx), "--target", str(target), "--no-sha256", "--json"])
            self.assertEqual(rc, 2)

            # Sidecar 65024 + 512 dynamic slots == 65536 passes cleanly
            sidecar = _write_minimal_gguf(
                root / "bal65k_sidecar.gguf",
                kvs={
                    "general.architecture": (GGUF_TYPE_STRING, "gemma4-assistant"),
                    "rooflab.d2t.draft_vocab": (GGUF_TYPE_UINT32, 65024),
                },
                tensors=[
                    ("d2t", [65024], 27),
                    ("draft_lm_head.weight", [1024, 65024], 2),
                ],
            )
            readme = root / "README.md"
            readme.write_text(
                "Lossless TVD = 0 drafter. Tested on stock llama.cpp and CUDA build. Sidecar has 65024 base rows.\n",
                encoding="utf-8",
            )
            s_rep = audit_drafter_gguf(sidecar, target_path=target, readme_path=readme, compute_sha256=True)
            self.assertEqual(s_rep["verdict"], "PASS")
            self.assertEqual(s_rep["draft"]["d2t"]["mode"], "SIDECAR_D2T")
            self.assertEqual(s_rep["draft"]["d2t"]["effective_total_rows"], 65536)
            self.assertEqual(len(s_rep["draft"]["sha256"]), 64)

    def test_shootout_counterbalanced_parity_and_swap_referee(self) -> None:
        self.assertEqual(
            parse_arm_spec("llama=http://127.0.0.1:8080/v1|qwen4"),
            {"name": "llama", "url": "http://127.0.0.1:8080/v1", "model": "qwen4"},
        )
        p1 = build_context_prompt(1024, pair_idx=0)
        p2 = build_context_prompt(1024, pair_idx=0)
        self.assertEqual(p1, p2)
        self.assertGreater(len(p1), 3500)

        call_order: list[tuple[int, int, str]] = []

        def fake_runner(arm: dict, prompt: str, ctx_len: int, pair_idx: int) -> dict:
            call_order.append((ctx_len, pair_idx, arm["name"]))
            if arm["name"] == "llama":
                return {
                    "decode_tps": 200.0 + pair_idx * 0.5,
                    "ttft_ms": 120.0,
                    "peak_vram_mib": 19500.0,
                    "vm_swap_kb": 0.0,
                    "power_w": 280.0,
                    "output_text": "1. Bandwidth bound. 2. AB/BA. 3. TVD=0. 4. VmSwap=0.",
                }
            if arm["name"] == "fast_lossless":
                return {
                    "decode_tps": 240.0 + pair_idx * 0.5,
                    "ttft_ms": 100.0,
                    "peak_vram_mib": 19200.0,
                    "vm_swap_kb": 0.0,
                    "power_w": 290.0,
                    "output_text": "1. Bandwidth bound. 2. AB/BA. 3. TVD=0. 4. VmSwap=0.",
                }
            # Faster arm that cheats via lossy output -> MUST be disqualified!
            return {
                "decode_tps": 350.0,
                "ttft_ms": 80.0,
                "peak_vram_mib": 14000.0,
                "vm_swap_kb": 0.0,
                "power_w": 250.0,
                "output_text": "completely hallucinated garbage output from aggressive quant",
            }

        arms = [
            {"name": "llama", "url": "http://127.0.0.1:8080/v1"},
            {"name": "fast_lossless", "url": "http://127.0.0.1:8081/v1"},
            {"name": "lossy_cheater", "url": "http://127.0.0.1:8082/v1"},
        ]
        rep = run_shootout(arms, contexts=[1024], pairs=6, max_cer=0.02, runner_fn=fake_runner)

        # Verify counterbalanced AB/BA order (pair 0 forward, pair 1 reversed)
        p0 = [x[2] for x in call_order if x[1] == 0]
        p1_ord = [x[2] for x in call_order if x[1] == 1]
        self.assertEqual(p0, ["llama", "fast_lossless", "lossy_cheater"])
        self.assertEqual(p1_ord, ["lossy_cheater", "fast_lossless", "llama"])

        res0 = rep["results"][0]
        # lossy_cheater is faster (350 vs 240) but MUST NOT win because CER > 0.02
        self.assertEqual(res0["winner"], "fast_lossless")
        by_arm = {a["arm"]: a for a in res0["arms"]}
        self.assertEqual(by_arm["fast_lossless"]["parity_status"], "EXACT")
        self.assertLessEqual(by_arm["fast_lossless"]["p_perm"], 0.03125)
        self.assertEqual(by_arm["lossy_cheater"]["parity_status"], "PARITY_FAIL")
        self.assertFalse(by_arm["lossy_cheater"]["eligible"])

        with tempfile.TemporaryDirectory() as td:
            paths = write_shootout_artifacts(rep, td)
            md = Path(paths["markdown"]).read_text(encoding="utf-8")
            svg = Path(paths["svg"]).read_text(encoding="utf-8")
            self.assertIn("**fast_lossless**", md)
            self.assertIn("VOID: PARITY_FAIL", md)
            self.assertNotIn("\u2014", md)
            self.assertTrue(svg.startswith("<svg"))
            self.assertIn("350.0 VOID", svg)
            self.assertIn("Rooflab Cross-Engine Shootout", render_shootout_svg(rep))
            self.assertIn("| Context |", render_shootout_markdown(rep))

    def test_doctor_check_cmd_fa_fallback_and_amd_uma_sysctl(self) -> None:
        from rooflab.doctor import check_llama_cmd_pitfalls, run_doctor

        bad_cmd = "llama-server -m Qwen3.8-Flash-Next-UD-IQ4_XS.gguf -ctk q8_0 -ctv q4_0 -lm none"
        chks = {c["id"]: c for c in check_llama_cmd_pitfalls(bad_cmd, is_amd_uma=True)}
        self.assertEqual(chks["fa_quant_kv_disabled"]["status"], "WARN")
        self.assertEqual(chks["fa_mixed_kv_dtypes"]["status"], "WARN")
        self.assertEqual(chks["fa_qsa_sparse_quant_kv"]["status"], "WARN")
        self.assertEqual(chks["amd_uma_cmd_direct_io"]["status"], "WARN")

        good_cmd = "llama-server -m Qwen3.8-Flash-Next-UD-IQ4_XS.gguf -fa on -ctk f16 -ctv f16 -lm dio"
        good_chks = {c["id"]: c for c in check_llama_cmd_pitfalls(good_cmd, is_amd_uma=True)}
        self.assertEqual(good_chks["llama_cmd_fa_pitfalls"]["status"], "PASS")

        rep = run_doctor(
            host_info={
                "system": "linux",
                "cpu_model": "AMD Ryzen AI Max+ 395",
                "physical_cores": 16,
                "ram_total_mib": 131072,
                "swap_used_mib": 0,
                "load_mode": "dio",
                "vm_swappiness": 100,
                "watermark_boost_factor": 15000,
                "ttm": {"present": True, "pages_limit_mib": 124000, "page_pool_size_mib": 124000},
                "gpus": [{"vendor": "amd", "name": "Radeon 8060S", "arch": "gfx1151", "is_uma": True, "vram_total_mib": 2048, "gtt_total_mib": 120000}],
            },
            check_cmd=bad_cmd,
        )
        by_id = {c["id"]: c for c in rep["checks"]}
        self.assertEqual(by_id["amd_uma_no_mmap"]["status"], "PASS")
        self.assertEqual(by_id["amd_uma_vm_sysctl"]["status"], "WARN")
        self.assertIn("vm.swappiness=10", by_id["amd_uma_vm_sysctl"]["fix_cmd"])
        self.assertEqual(by_id["fa_qsa_sparse_quant_kv"]["status"], "WARN")


if __name__ == "__main__":
    unittest.main()
