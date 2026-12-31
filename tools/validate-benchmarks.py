#!/usr/bin/env python3
"""Receipt-to-Markdown validator and deterministic table renderer for Kaggle benchmarks.

Verifies `artifacts/kaggle-benchmarks-raw.json` invariants (zero-leakage proof,
DT_NEEDED == [libc.so.6], BLOOD_THREADS 1T == 4T bit-equality, all 6 KPI score
thresholds, strict ensemble dominance over every constituent model, Huber parity,
full prediction SHA-256 digests, paired bootstrap 95% confidence intervals, and
ABBA interleaving) and checks Markdown documentation (`docs/kaggle-benchmarks.md`
or `--doc`) for `0` hand-typed numerical drift against the JSON receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RECEIPT = ROOT / "artifacts" / "kaggle-benchmarks-raw.json"
DEFAULT_DOC = ROOT / "docs" / "kaggle-benchmarks.md"

BEGIN_MARKER = "<!-- BEGIN_GENERATED_KAGGLE_RECEIPT_SUMMARY -->"
END_MARKER = "<!-- END_GENERATED_KAGGLE_RECEIPT_SUMMARY -->"


def index_metrics(doc: dict) -> dict[tuple[str, str], float]:
    return {(r["case"], r["metric"]): float(r["value"]) for r in doc.get("metrics", [])}


def index_timings(doc: dict) -> dict[tuple[str, str], dict]:
    return {(r["case"], r["stage"]): r for r in doc.get("timings", [])}


def validate_receipt(receipt: dict) -> list[str]:
    errors: list[str] = []

    if receipt.get("schema") != "bml.kaggle_benchmarks_report.v1":
        errors.append(f"unexpected schema: {receipt.get('schema')!r}")

    # 1. Pure-Blood linkage gate: sole DT_NEEDED = [libc.so.6]
    env = receipt.get("environment", {})
    needed = env.get("dt_needed", [])
    if needed != ["libc.so.6"]:
        errors.append(f"DT_NEEDED gate failed: expected ['libc.so.6'], got {needed!r}")

    # 2. Thread-count bit-invariance gate (1T == 4T)
    inv = receipt.get("invariance", {})
    if not inv.get("pass", False):
        errors.append("thread-count invariance gate failed (invariance.pass != true)")
    if not inv.get("t1") or inv.get("t1") != inv.get("t4"):
        errors.append(f"BLOOD_THREADS=1 vs BLOOD_THREADS=4 mismatch: t1={inv.get('t1')!r} t4={inv.get('t4')!r}")

    # 3. Executable zero-leakage perturbation invariance proof
    zl = receipt.get("zero_leakage", {})
    if not zl.get("pass", False):
        errors.append("zero-leakage perturbation invariance gate failed (zero_leakage.pass != true)")
    for case_name in ("house_prices", "titanic", "bike_sharing", "march_mania"):
        cz = zl.get("cases", {}).get(case_name, {})
        if not cz.get("pass", False) or cz.get("weight_bit_diffs", 1) != 0 or cz.get("val_tail_bit_diffs", 1) != 0:
            errors.append(f"zero-leakage failed on {case_name}: {cz!r}")

    # 4. ABBA interleaved ordering receipt
    abba = receipt.get("abba", {})
    if abba.get("order") != "ABBA" or int(abba.get("rounds", 0)) < 1:
        errors.append(f"missing ABBA interleaved ordering metadata: {abba!r}")

    # 5. Extract BML & Python metrics
    bml_m = index_metrics(receipt.get("bml", {}))
    py_m: dict[tuple[str, str], float] = {}
    for sub in receipt.get("python", {}).values():
        if isinstance(sub, dict):
            py_m.update(index_metrics(sub))

    def req_bml(case: str, key: str) -> float:
        val = bml_m.get((case, key))
        if val is None or not math.isfinite(val):
            errors.append(f"missing/non-finite BML metric {case}.{key}")
            return float("nan")
        return val

    # 6. Mandatory Wave P1 KPI thresholds & strict blend dominance
    # 6a. vision_digits: 5000 / 1000, val_accuracy >= 0.985
    if req_bml("vision_digits", "train_rows") != 5000.0 or req_bml("vision_digits", "val_rows") != 1000.0:
        errors.append("vision_digits must use stratified 5,000 train / 1,000 val split")
    vd_acc = req_bml("vision_digits", "val_accuracy")
    if vd_acc < 0.985:
        errors.append(f"vision_digits.val_accuracy {vd_acc:.6f} < 0.985 KPI floor")

    # 6b. audio_fsdd: 6 LOSO folds, 3000 OOF clips, accuracy >= 0.900, train loss >= 0.02, blend > constituents
    if req_bml("audio_fsdd", "test_clips") != 3000.0:
        errors.append(f"audio_fsdd.test_clips must be 3000 (6-fold LOSO OOF), got {bml_m.get(('audio_fsdd', 'test_clips'))}")
    ad_loss = req_bml("audio_fsdd", "conv1d_final_loss")
    if ad_loss < 0.02:
        errors.append(f"audio_fsdd.conv1d_final_loss {ad_loss:.6f} < 0.02 memorization floor")
    ad_lr = req_bml("audio_fsdd", "lr_acc")
    ad_hgb = req_bml("audio_fsdd", "hgb_acc")
    ad_c1 = req_bml("audio_fsdd", "conv1d_acc")
    ad_bl = req_bml("audio_fsdd", "blend_acc")
    if ad_bl < 0.900:
        errors.append(f"audio_fsdd.blend_acc {ad_bl:.6f} < 0.900 LOSO KPI floor")
    if not (ad_bl > max(ad_lr, ad_hgb, ad_c1)):
        errors.append(f"audio_fsdd blend_acc ({ad_bl:.6f}) did not strictly beat max constituent ({max(ad_lr, ad_hgb, ad_c1):.6f})")

    # 6c. bike_sharing: 9519 / 1367, blend_rmsle <= 0.340, strictly beats all constituents
    if req_bml("bike_sharing", "train_rows") != 9519.0 or req_bml("bike_sharing", "val_rows") != 1367.0:
        errors.append("bike_sharing must use 9,519 / 1,367 Q4-2012 chronological split")
    bk_const = [req_bml("bike_sharing", k) for k in ("ols_rmsle", "rf_rmsle", "gbr_rmsle", "mlp_rmsle")]
    bk_bl = req_bml("bike_sharing", "blend_rmsle")
    if bk_bl > 0.340:
        errors.append(f"bike_sharing.blend_rmsle {bk_bl:.6f} > 0.340 KPI ceiling")
    if not (bk_bl < min(bk_const)):
        errors.append(f"bike_sharing.blend_rmsle ({bk_bl:.6f}) did not strictly beat min constituent ({min(bk_const):.6f})")

    # 6d. march_mania: val_rows == 802, blend_brier <= 0.188, strictly beats all constituents
    if req_bml("march_mania", "val_rows") != 802.0:
        errors.append(f"march_mania.val_rows must be 802, got {bml_m.get(('march_mania', 'val_rows'))}")
    mm_const = [req_bml("march_mania", k) for k in ("seed_lr_brier", "sm_logit_brier", "lr_brier", "hgb_brier", "mlp_brier")]
    mm_bl = req_bml("march_mania", "blend_brier")
    if mm_bl > 0.188:
        errors.append(f"march_mania.blend_brier {mm_bl:.6f} > 0.188 KPI ceiling")
    if not (mm_bl < min(mm_const)):
        errors.append(f"march_mania.blend_brier ({mm_bl:.6f}) did not strictly beat min constituent ({min(mm_const):.6f})")

    # 6e. house_prices: untouched 1460 rows, blend_rmsle <= 0.122, strictly beats all constituents, huber parity <= 5e-3
    if req_bml("house_prices", "rows") != 1460.0:
        errors.append(f"house_prices.rows must be 1460 (untouched validation), got {bml_m.get(('house_prices', 'rows'))}")
    hp_const = [req_bml("house_prices", k) for k in ("ridge_rmsle", "lasso_rmsle", "enet_rmsle", "huber_rmsle", "gbr_rmsle")]
    hp_bl = req_bml("house_prices", "blend_rmsle")
    if hp_bl > 0.122:
        errors.append(f"house_prices.blend_rmsle {hp_bl:.6f} > 0.122 KPI ceiling")
    if not (hp_bl < min(hp_const)):
        errors.append(f"house_prices.blend_rmsle ({hp_bl:.6f}) did not strictly beat min constituent ({min(hp_const):.6f})")
    py_huber = py_m.get(("house_prices", "huber_rmsle"))
    if py_huber is None or abs(req_bml("house_prices", "huber_rmsle") - py_huber) > 5e-3:
        errors.append(f"house_prices.huber_rmsle parity > 5e-3: bml={bml_m.get(('house_prices', 'huber_rmsle'))} py={py_huber}")

    # 6f. titanic: 891 rows, blend_auc >= 0.875, strictly beats all constituents
    if req_bml("titanic", "rows") != 891.0:
        errors.append(f"titanic.rows must be 891, got {bml_m.get(('titanic', 'rows'))}")
    ti_const = [req_bml("titanic", k) for k in ("lr_auc", "svm_auc", "rf_auc", "hgb_auc", "mlp_auc")]
    ti_bl = req_bml("titanic", "blend_auc")
    if ti_bl < 0.875:
        errors.append(f"titanic.blend_auc {ti_bl:.6f} < 0.875 KPI floor")
    if not (ti_bl > max(ti_const)):
        errors.append(f"titanic.blend_auc ({ti_bl:.6f}) did not strictly beat max constituent ({max(ti_const):.6f})")

    # 7. Parity checks, prediction SHA-256 digests, and paired bootstrap 95% CIs
    for chk in receipt.get("parity_checks", []):
        if not chk.get("pass", False):
            errors.append(f"parity_check failed: {chk!r}")

    digests = receipt.get("prediction_digests", {})
    for case_name in ("house_prices", "titanic", "bike_sharing", "march_mania", "vision_digits", "audio_fsdd"):
        cd = digests.get(case_name, {})
        b_sha = cd.get("bml_sha256", "")
        p_sha = cd.get("python_sha256", "")
        if not (isinstance(b_sha, str) and len(b_sha) == 64 and isinstance(p_sha, str) and len(p_sha) == 64):
            errors.append(f"missing/invalid prediction SHA-256 digest for {case_name}: {cd!r}")

    boot = receipt.get("paired_bootstrap_cis", [])
    if len(boot) < 6:
        errors.append(f"expected >= 6 paired_bootstrap_cis entries, found {len(boot)}")
    for entry in boot:
        dc = entry.get("delta_bml_minus_py", {})
        if not (dc.get("low") is not None and dc.get("high") is not None and dc["low"] <= dc["mean"] <= dc["high"]):
            errors.append(f"malformed paired bootstrap CI: {entry!r}")

    return errors


def render_receipt_block(receipt: dict, receipt_sha256: str) -> str:
    env = receipt.get("environment", {})
    bml_m = index_metrics(receipt.get("bml", {}))
    py_m: dict[tuple[str, str], float] = {}
    for sub in receipt.get("python", {}).values():
        if isinstance(sub, dict):
            py_m.update(index_metrics(sub))

    bml_t = index_timings(receipt.get("bml", {}))
    py_t: dict[tuple[str, str], dict] = {}
    for sub in receipt.get("python", {}).values():
        if isinstance(sub, dict):
            py_t.update(index_timings(sub))

    lines = [
        BEGIN_MARKER,
        "## Receipt-verified Wave P1 ABBA scorecard",
        "",
        f"- **Receipt SHA-256**: `{receipt_sha256}`",
        f"- **Blood compiler**: `{env.get('blood_version', 'unknown')}` (`DT_NEEDED = {env.get('dt_needed', [])}`)",
        f"- **ABBA schedule**: `order={receipt.get('abba', {}).get('order')}`, `rounds={receipt.get('abba', {}).get('rounds')}`, `warmup={receipt.get('abba', {}).get('warmup')}`, `samples={receipt.get('abba', {}).get('samples')}`",
        f"- **Thread invariance (`1T == 4T`)**: `pass={receipt.get('invariance', {}).get('pass')}` (`{receipt.get('invariance', {}).get('t1')}`)",
        f"- **Zero-leakage perturbation proof**: `pass={receipt.get('zero_leakage', {}).get('pass')}` (`0`-bit IEEE-754 delta across all 4 tabular/CV pipelines)",
        "",
        "### Primary competition metrics and paired bootstrap 95% CIs",
        "",
        "| Case | Metric | BML | Python | Paired Delta 95% CI (BML - Py) | BML Pred SHA-256 |",
        "| --- | --- | ---: | ---: | --- | --- |",
    ]

    boot_map = {(e["case"], e["metric"]): e for e in receipt.get("paired_bootstrap_cis", [])}
    digests = receipt.get("prediction_digests", {})
    primary = [
        ("house_prices", "blend_rmsle"),
        ("house_prices", "huber_rmsle"),
        ("titanic", "blend_auc"),
        ("bike_sharing", "blend_rmsle"),
        ("march_mania", "blend_brier"),
        ("vision_digits", "val_accuracy"),
        ("audio_fsdd", "blend_acc"),
    ]
    for case, metric in primary:
        bv = bml_m.get((case, metric), float("nan"))
        pv = py_m.get((case, metric), float("nan"))
        ci = boot_map.get((case, metric), {}).get("delta_bml_minus_py", {})
        ci_str = (
            f"`[{ci['low']:+.6f}, {ci['high']:+.6f}]`"
            if "low" in ci and "high" in ci
            else "`n/a`"
        )
        sha_short = digests.get(case, {}).get("bml_sha256", "")[:16]
        lines.append(f"| `{case}` | `{metric}` | `{bv:.6f}` | `{pv:.6f}` | {ci_str} | `{sha_short}` |")

    lines.extend([
        "",
        "### ABBA stage latency medians (ms)",
        "",
        "| Case | Stage | BML median (ms) | Python median (ms) | Py / BML |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for (case, stage), bt in bml_t.items():
        bm = float(bt["median_ms"])
        pt = py_t.get((case, stage))
        if pt is None:
            lines.append(f"| `{case}` | `{stage}` | `{bm:.2f}` | `n/a` | `n/a` |")
        else:
            pm = float(pt["median_ms"])
            ratio = pm / bm if bm > 0 else 0.0
            lines.append(f"| `{case}` | `{stage}` | `{bm:.2f}` | `{pm:.2f}` | `{ratio:.2f}x` |")

    lines.append(END_MARKER)
    return "\n".join(lines)


def check_or_update_doc(doc_path: Path, expected_block: str, receipt: dict, receipt_sha: str, update: bool) -> list[str]:
    errors: list[str] = []
    if not doc_path.exists():
        if update:
            doc_path.parent.mkdir(parents=True, exist_ok=True)
            doc_path.write_text("# Kaggle competition end-to-end benchmarks\n\n" + expected_block + "\n", encoding="utf-8")
            return []
        return [f"missing Markdown document: {doc_path}"]

    text = doc_path.read_text(encoding="utf-8")
    if update:
        if BEGIN_MARKER in text and END_MARKER in text:
            pattern = re.compile(re.escape(BEGIN_MARKER) + r".*?" + re.escape(END_MARKER), re.DOTALL)
            new_text = pattern.sub(expected_block, text, count=1)
        else:
            new_text = text.rstrip() + "\n\n" + expected_block + "\n"
        # Also refresh artifact SHA-256 line if present in doc
        new_text = re.sub(
            r"(`artifacts/kaggle-benchmarks-raw\.json`:\s*`)[0-9a-f]{64}(`)",
            rf"\g<1>{receipt_sha}\2",
            new_text,
        )
        doc_path.write_text(new_text, encoding="utf-8")
        return []

    if BEGIN_MARKER not in text or END_MARKER not in text:
        errors.append(
            f"{doc_path} is missing generated receipt block markers ({BEGIN_MARKER} .. {END_MARKER}); "
            "run `python3 tools/validate-benchmarks.py --update` to eliminate hand-typed drift"
        )
        return errors

    start = text.index(BEGIN_MARKER)
    end = text.index(END_MARKER) + len(END_MARKER)
    actual_block = text[start:end]
    if actual_block != expected_block:
        act_lines = actual_block.splitlines()
        exp_lines = expected_block.splitlines()
        for idx, (al, el) in enumerate(zip(act_lines, exp_lines), start=1):
            if al != el:
                errors.append(f"Markdown drift in {doc_path} generated block line {idx}:\n  doc    : {al}\n  receipt: {el}")
                break
        if len(act_lines) != len(exp_lines):
            errors.append(f"Markdown line-count drift in {doc_path}: doc={len(act_lines)} vs receipt={len(exp_lines)}")

    m_sha = re.search(r"`artifacts/kaggle-benchmarks-raw\.json`:\s*`([0-9a-f]{64})`", text)
    if m_sha and m_sha.group(1) != receipt_sha:
        errors.append(f"stale artifacts/kaggle-benchmarks-raw.json SHA-256 in {doc_path}: {m_sha.group(1)} != {receipt_sha}")

    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate Kaggle benchmark JSON receipts and Markdown docs for 0 drift.")
    ap.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    ap.add_argument("--doc", type=Path, default=DEFAULT_DOC)
    ap.add_argument("--check", action="store_true", help="Verify receipt gates and 0 Markdown drift")
    ap.add_argument("--update", action="store_true", help="Deterministically update Markdown doc from receipt")
    ap.add_argument("--receipt-only", action="store_true", help="Verify receipt KPI/leakage/blend/parity gates only")
    args = ap.parse_args()

    if not args.receipt.exists():
        print(f"ERROR: missing receipt {args.receipt}", file=sys.stderr)
        return 1

    raw_bytes = args.receipt.read_bytes()
    receipt_sha = hashlib.sha256(raw_bytes).hexdigest()
    receipt = json.loads(raw_bytes.decode("utf-8"))

    errs = validate_receipt(receipt)
    if errs:
        print(f"FAILED receipt validation ({len(errs)} error(s)):", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1

    expected_block = render_receipt_block(receipt, receipt_sha)
    if args.update:
        doc_errs = check_or_update_doc(args.doc, expected_block, receipt, receipt_sha, update=True)
        if doc_errs:
            for e in doc_errs:
                print(f"  - {e}", file=sys.stderr)
            return 1
        print(f"Updated {args.doc} from {args.receipt} (sha256={receipt_sha[:16]}...)")

    if (args.check or not args.update) and not args.receipt_only:
        doc_errs = check_or_update_doc(args.doc, expected_block, receipt, receipt_sha, update=False)
        if doc_errs:
            print(f"FAILED Markdown drift check ({len(doc_errs)} error(s)):", file=sys.stderr)
            for e in doc_errs:
                print(f"  - {e}", file=sys.stderr)
            return 1

    print(
        f"OK: receipt {args.receipt.name} (sha256={receipt_sha[:16]}...) passed all KPI, "
        "zero-leakage, strict-blend, thread-invariance, digest, and bootstrap-CI checks"
        + ("" if args.receipt_only else f" with 0 Markdown drift against {args.doc.name}")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
