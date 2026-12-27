"""Pre-Upload GGUF Drafter Audit Gate (`rooflab drafter-audit`).

Pure Python stdlib (zero NumPy required). Inspects GGUF draft models read-only
(0 MiB VRAM) and validates release invariants before uploading to Hugging Face:
  1. Context length parity (`draft.context_length >= target.context_length` and
     optional HF `config.json` `max_position_embeddings`).
  2. Vocabulary / `d2t` layout classification (standalone embedded `d2t`,
     sidecar `d2t` with dynamic prompt slots such as `65024 + 512 = 65536`,
     or untrimmed full-vocab head).
  3. Tokenizer and target compatibility (model family, BOS/EOS/EOT IDs, vocab
     size parity when present).
  4. Optional README release hygiene checks (stock `llama.cpp` baseline row,
     `TVD = 0` disclosure, zero em/en-dashes) and SHA-256 manifest.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .wsp_inspect import TensorInfo, parse_gguf_header

DRAFTER_AUDIT_SCHEMA_VERSION = "1.0.0"

_SIDE_CAR_D2T_TENSORS = {"d2t", "draft_lm_head.weight"}


def _clean_ascii(text: Any) -> str:
    s = str(text).replace("\u2014", "-").replace("\u2013", "-")
    s = re.sub(r"[\x00-\x1f\x7f]+", " ", s)
    return s.encode("ascii", errors="replace").decode("ascii").strip()


def _sha256_file(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _meta_get_suffix(meta: Mapping[str, Any], suffix: str) -> tuple[str | None, Any]:
    arch = meta.get("general.architecture")
    if isinstance(arch, str) and arch:
        key = f"{arch}.{suffix}"
        if key in meta:
            return key, meta[key]
    dot_suf = f".{suffix}"
    for k, v in meta.items():
        if k.endswith(dot_suf):
            return k, v
    return None, None


def _token_array_len(meta: Mapping[str, Any]) -> int | None:
    toks = meta.get("tokenizer.ggml.tokens")
    if isinstance(toks, dict) and "__array_len__" in toks:
        try:
            return int(toks["__array_len__"])
        except (TypeError, ValueError):
            return None
    if isinstance(toks, list):
        return len(toks)
    _, vc = _meta_get_suffix(meta, "vocab_size")
    if isinstance(vc, int) and not isinstance(vc, bool):
        return vc
    return None


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _classify_d2t(
    meta: Mapping[str, Any],
    tensors: Sequence[TensorInfo],
    *,
    expected_sidecar_dynamic_slots: int = 512,
) -> dict[str, Any]:
    by_name = {t.name: t for t in tensors}
    d2t_t = by_name.get("d2t")
    out_t = by_name.get("output.weight")
    side_head_t = by_name.get("draft_lm_head.weight")
    embd_t = by_name.get("token_embd.weight")

    tensor_names = set(by_name.keys())
    is_sidecar = (
        d2t_t is not None
        and side_head_t is not None
        and embd_t is None
        and tensor_names.issubset(_SIDE_CAR_D2T_TENSORS | {"d2t_inv"})
    )

    d2t_rows = int(d2t_t.dims[0]) if (d2t_t is not None and d2t_t.dims) else None
    meta_draft_vocab_key, meta_draft_vocab = _meta_get_suffix(meta, "d2t.draft_vocab")
    if isinstance(meta_draft_vocab, bool) or not isinstance(meta_draft_vocab, int):
        meta_draft_vocab = None
        meta_draft_vocab_key = None

    head_t = side_head_t if is_sidecar else (out_t or embd_t)
    head_rows = int(head_t.dims[-1]) if (head_t is not None and len(head_t.dims) >= 2) else None
    head_type = head_t.ggml_type if head_t is not None else None

    if is_sidecar:
        mode = "SIDECAR_D2T"
    elif d2t_t is not None:
        mode = "STANDALONE_EMBEDDED_D2T"
    else:
        mode = "FULL_VOCAB_DRAFTER"

    dyn_slots = int(expected_sidecar_dynamic_slots) if is_sidecar else 0
    effective_total = (d2t_rows + dyn_slots) if (d2t_rows is not None) else None

    return {
        "mode": mode,
        "has_d2t": d2t_t is not None,
        "d2t_rows": d2t_rows,
        "meta_draft_vocab_key": meta_draft_vocab_key,
        "meta_draft_vocab": meta_draft_vocab,
        "head_tensor": head_t.name if head_t is not None else None,
        "head_dims": list(head_t.dims) if head_t is not None else [],
        "head_rows": head_rows,
        "head_type": head_type,
        "sidecar_dynamic_slots": dyn_slots,
        "effective_total_rows": effective_total,
    }


def audit_drafter_gguf(
    draft_path: str | Path,
    *,
    target_path: str | Path | None = None,
    config_json_path: str | Path | None = None,
    readme_path: str | Path | None = None,
    expected_sidecar_dynamic_slots: int = 512,
    compute_sha256: bool = True,
) -> dict[str, Any]:
    """Audit a drafter GGUF against release invariants and optional target/config/README."""
    dp = Path(draft_path)
    if not dp.is_file():
        raise FileNotFoundError(f"Draft GGUF not found: {dp}")

    d_ver, d_meta, d_tensors, _ = parse_gguf_header(dp)
    d_size_bytes = dp.stat().st_size
    d_sha = _sha256_file(dp) if compute_sha256 else None
    d_arch = str(d_meta.get("general.architecture") or "unknown")
    d_ctx_key, d_ctx_raw = _meta_get_suffix(d_meta, "context_length")
    d_ctx = int(d_ctx_raw) if isinstance(d_ctx_raw, int) and not isinstance(d_ctx_raw, bool) else None
    d_vocab = _token_array_len(d_meta)
    d_tok_model = d_meta.get("tokenizer.ggml.model")
    d_bos = d_meta.get("tokenizer.ggml.bos_token_id")
    d_eos = d_meta.get("tokenizer.ggml.eos_token_id")

    d2t_info = _classify_d2t(
        d_meta,
        d_tensors,
        expected_sidecar_dynamic_slots=expected_sidecar_dynamic_slots,
    )

    checks: list[dict[str, Any]] = []

    def _add(name: str, status: str, detail: str) -> None:
        checks.append({"name": name, "status": status, "detail": _clean_ascii(detail)})

    # 1. Basic GGUF integrity
    _add(
        "gguf_header",
        "PASS",
        f"v{d_ver} arch={d_arch} tensors={len(d_tensors)} size={d_size_bytes / (1024.0 * 1024.0):.2f} MiB",
    )

    # 2. d2t shape & alignment audit
    mode = d2t_info["mode"]
    d2t_rows = d2t_info["d2t_rows"]
    head_rows = d2t_info["head_rows"]
    if mode in ("STANDALONE_EMBEDDED_D2T", "SIDECAR_D2T"):
        if d2t_rows is None or head_rows is None or d2t_rows != head_rows:
            _add(
                "d2t_shape_match",
                "FAIL",
                f"d2t rows ({d2t_rows}) != head tensor rows ({head_rows}) on {d2t_info['head_tensor']}",
            )
        else:
            _add(
                "d2t_shape_match",
                "PASS",
                f"{mode}: d2t={d2t_rows} matches {d2t_info['head_tensor']} ({d2t_info['head_type']})",
            )
        if d2t_info["meta_draft_vocab"] is not None and d2t_rows is not None:
            mk = d2t_info.get("meta_draft_vocab_key") or "d2t.draft_vocab"
            if d2t_info["meta_draft_vocab"] != d2t_rows:
                _add(
                    "d2t_meta_consistency",
                    "FAIL",
                    f"{mk}={d2t_info['meta_draft_vocab']} != d2t tensor rows={d2t_rows}",
                )
            else:
                _add("d2t_meta_consistency", "PASS", f"{mk}={d2t_rows}")

        if mode == "SIDECAR_D2T" and d2t_rows is not None:
            eff = d2t_info["effective_total_rows"]
            if eff is not None and _is_power_of_two(eff):
                _add(
                    "sidecar_slot_alignment",
                    "PASS",
                    f"sidecar base={d2t_rows} + {d2t_info['sidecar_dynamic_slots']} dynamic prompt slots = {eff} (exact power-of-two; document explicitly in HF card)",
                )
            elif not _is_power_of_two(d2t_rows):
                _add(
                    "sidecar_slot_alignment",
                    "WARN",
                    f"sidecar rows={d2t_rows} (plus {d2t_info['sidecar_dynamic_slots']} dynamic = {eff}) is non-power-of-two; document intentional row count in HF card",
                )
    else:
        if d_vocab is not None and d_vocab >= 200_000:
            _add(
                "untrimmed_large_vocab",
                "WARN",
                f"Full-vocab drafter without d2t (vocab={d_vocab}); auto-slicing to 65K ascending IDs can cause non-English OOV unless d2t is embedded",
            )
        else:
            _add("d2t_shape_match", "PASS", f"Full-vocab drafter (vocab={d_vocab}, head={d2t_info['head_type']})")

    # 3. Optional target GGUF comparison
    target_summary: dict[str, Any] | None = None
    if target_path is not None:
        tp = Path(target_path)
        if not tp.is_file():
            raise FileNotFoundError(f"Target GGUF not found: {tp}")
        t_ver, t_meta, t_tensors, _ = parse_gguf_header(tp)
        t_arch = str(t_meta.get("general.architecture") or "unknown")
        t_ctx_key, t_ctx_raw = _meta_get_suffix(t_meta, "context_length")
        t_ctx = int(t_ctx_raw) if isinstance(t_ctx_raw, int) and not isinstance(t_ctx_raw, bool) else None
        t_vocab = _token_array_len(t_meta)
        t_tok_model = t_meta.get("tokenizer.ggml.model")
        t_bos = t_meta.get("tokenizer.ggml.bos_token_id")
        t_eos = t_meta.get("tokenizer.ggml.eos_token_id")

        target_summary = {
            "path": str(tp.name),
            "gguf_version": t_ver,
            "arch": t_arch,
            "tensors": len(t_tensors),
            "context_length_key": t_ctx_key,
            "context_length": t_ctx,
            "vocab_size": t_vocab,
            "tokenizer_model": t_tok_model,
        }

        if mode != "SIDECAR_D2T":
            if d_ctx is not None and t_ctx is not None:
                if d_ctx < t_ctx:
                    _add(
                        "context_length_vs_target",
                        "FAIL",
                        f"draft {d_ctx_key}={d_ctx} < target {t_ctx_key}={t_ctx} (bump draft context_length header before release)",
                    )
                else:
                    _add(
                        "context_length_vs_target",
                        "PASS",
                        f"draft {d_ctx_key}={d_ctx} >= target {t_ctx_key}={t_ctx}",
                    )
            else:
                _add(
                    "context_length_vs_target",
                    "WARN",
                    f"Could not compare context_length (draft={d_ctx}, target={t_ctx})",
                )

            if d_tok_model is not None and t_tok_model is not None:
                if d_tok_model != t_tok_model:
                    _add("tokenizer_model_match", "FAIL", f"draft tokenizer={d_tok_model} != target={t_tok_model}")
                else:
                    _add("tokenizer_model_match", "PASS", f"tokenizer.ggml.model={d_tok_model}")

            for tok_name, dv, tv in (("bos_token_id", d_bos, t_bos), ("eos_token_id", d_eos, t_eos)):
                if dv is not None and tv is not None:
                    if dv != tv:
                        _add(f"tokenizer_{tok_name}", "FAIL", f"draft {tok_name}={dv} != target={tv}")
                    else:
                        _add(f"tokenizer_{tok_name}", "PASS", f"{tok_name}={dv}")

            if d_vocab is not None and t_vocab is not None:
                if d_vocab != t_vocab:
                    _add("vocab_size_vs_target", "FAIL", f"draft vocab={d_vocab} != target vocab={t_vocab}")
                else:
                    _add("vocab_size_vs_target", "PASS", f"vocab_size={d_vocab}")

    # 4. Optional HF config.json check
    config_summary: dict[str, Any] | None = None
    if config_json_path is not None:
        cp = Path(config_json_path)
        if not cp.is_file():
            raise FileNotFoundError(f"config.json not found: {cp}")
        cfg = json.loads(cp.read_text(encoding="utf-8"))
        c_ctx = cfg.get("max_position_embeddings")
        if not isinstance(c_ctx, int) and isinstance(cfg.get("text_config"), dict):
            c_ctx = cfg["text_config"].get("max_position_embeddings")
        c_ctx_i = int(c_ctx) if isinstance(c_ctx, int) and not isinstance(c_ctx, bool) else None
        config_summary = {"path": str(cp.name), "max_position_embeddings": c_ctx_i}
        if mode != "SIDECAR_D2T" and d_ctx is not None and c_ctx_i is not None:
            if d_ctx < c_ctx_i:
                _add(
                    "context_length_vs_config_json",
                    "FAIL",
                    f"draft {d_ctx_key}={d_ctx} < config.json max_position_embeddings={c_ctx_i}",
                )
            else:
                _add(
                    "context_length_vs_config_json",
                    "PASS",
                    f"draft {d_ctx_key}={d_ctx} >= config.json max_position_embeddings={c_ctx_i}",
                )

    # 5. Optional README release card hygiene check
    if readme_path is not None:
        rp = Path(readme_path)
        if not rp.is_file():
            raise FileNotFoundError(f"README not found: {rp}")
        rtxt = rp.read_text(encoding="utf-8")
        low = rtxt.lower()
        if "\u2014" in rtxt or "\u2013" in rtxt:
            _add("readme_no_em_en_dashes", "WARN", "README contains em-dash or en-dash characters")
        else:
            _add("readme_no_em_en_dashes", "PASS", "Zero em/en-dashes in README")

        if "stock" in low and ("llama.cpp" in low or "llama-server" in low):
            _add("readme_stock_baseline_disclosure", "PASS", "README mentions stock llama.cpp scope/baseline")
        else:
            _add(
                "readme_stock_baseline_disclosure",
                "WARN",
                "README does not mention a stock llama.cpp baseline row or scope disclosure",
            )

        if "tvd = 0" in low or "tvd=0" in low or "lossless" in low:
            _add("readme_lossless_contract", "PASS", "README states lossless / TVD=0 contract")
        else:
            _add("readme_lossless_contract", "WARN", "README missing explicit lossless / TVD=0 statement")

        if mode == "SIDECAR_D2T" and d2t_rows is not None and str(d2t_rows) not in rtxt:
            _add(
                "readme_sidecar_rows_documented",
                "WARN",
                f"Sidecar base row count ({d2t_rows}) not explicitly mentioned in README",
            )

    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    n_warn = sum(1 for c in checks if c["status"] == "WARN")
    n_pass = sum(1 for c in checks if c["status"] == "PASS")
    verdict = "FAIL" if n_fail > 0 else ("PASS_WITH_WARNINGS" if n_warn > 0 else "PASS")

    return {
        "schema_version": DRAFTER_AUDIT_SCHEMA_VERSION,
        "verdict": verdict,
        "counts": {"pass": n_pass, "warn": n_warn, "fail": n_fail},
        "draft": {
            "filename": dp.name,
            "gguf_version": d_ver,
            "size_bytes": d_size_bytes,
            "size_mib": round(d_size_bytes / (1024.0 * 1024.0), 2),
            "sha256": d_sha,
            "arch": d_arch,
            "tensors": len(d_tensors),
            "context_length_key": d_ctx_key,
            "context_length": d_ctx,
            "vocab_size": d_vocab,
            "tokenizer_model": d_tok_model,
            "d2t": d2t_info,
        },
        "target": target_summary,
        "config_json": config_summary,
        "checks": checks,
    }


def drafter_audit_to_json(report: Mapping[str, Any]) -> str:
    """Serialize drafter audit report to strict finite JSON."""
    return json.dumps(report, indent=2, allow_nan=False) + "\n"


def render_drafter_audit_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str:
    """Render concise <=78-column pure-ASCII drafter audit box."""
    w = max(68, min(78, int(max_width)))
    inner = w - 4
    bar = "+" + "-" * (w - 2) + "+"

    def _row(txt: str) -> str:
        c = _clean_ascii(txt)
        if len(c) > inner:
            c = c[: inner - 3] + "..."
        return f"| {c:<{inner}} |"

    d = report["draft"]
    cnt = report["counts"]
    d2t = d["d2t"]
    lines = [
        bar,
        _row(f"ROOFLAB DRAFTER AUDIT | Verdict={report['verdict']} ({cnt['pass']}P/{cnt['warn']}W/{cnt['fail']}F)"),
        bar,
        _row(f"File : {d['filename']} ({d['size_mib']:.2f} MiB, arch={d['arch']})"),
        _row(f"Ctx  : {d['context_length_key'] or 'n/a'}={d['context_length']} | Mode={d2t['mode']}"),
    ]
    if d.get("sha256"):
        lines.append(_row(f"SHA  : {d['sha256'][:32]}..."))
    lines.append(bar)
    for c in report.get("checks") or []:
        lines.append(_row(f"[{c['status']:<4}] {c['name']}: {c['detail']}"))
    lines.append(bar)
    return "\n".join(lines) + "\n"
