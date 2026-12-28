#!/usr/bin/env python3
"""Merge BML + Python Kaggle benchmark JSONs and verify parity bounds."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
from pathlib import Path


def wilson_ci(p: float, n: int, z: float = 1.959963984540054) -> dict:
    if n <= 0:
        return {"low": 0.0, "high": 0.0, "k": 0, "n": 0}
    k = int(round(p * n))
    phat = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (phat + z2 / (2.0 * n)) / denom
    half = z * math.sqrt((phat * (1.0 - phat) + z2 / (4.0 * n)) / n) / denom
    return {"low": max(0.0, center - half), "high": min(1.0, center + half), "k": k, "n": n}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def index_timings(doc: dict) -> dict[tuple[str, str], dict]:
    return {(r["case"], r["stage"]): r for r in doc.get("timings", [])}


def index_metrics(doc: dict) -> dict[tuple[str, str], float]:
    return {(r["case"], r["metric"]): float(r["value"]) for r in doc.get("metrics", [])}


def index_meta(doc: dict) -> dict[tuple[str, str], str]:
    return {(r["case"], r["key"]): str(r["value"]) for r in doc.get("meta", [])}


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bml", required=True)
    ap.add_argument("--py-frame", required=True)
    ap.add_argument("--py-sk", required=True)
    ap.add_argument("--py-sm", required=True)
    ap.add_argument("--py-torch", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--blood-version", required=True)
    ap.add_argument("--ldd-output", required=True)
    ap.add_argument("--invariance-json", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    bml_doc = load_json(Path(args.bml))
    py_frame = load_json(Path(args.py_frame))
    py_sk = load_json(Path(args.py_sk))
    py_sm = load_json(Path(args.py_sm))
    py_torch = load_json(Path(args.py_torch))
    manifest = load_json(Path(args.manifest))
    inv = load_json(Path(args.invariance_json))

    bml_t = index_timings(bml_doc)
    bml_m = index_metrics(bml_doc)
    bml_k = index_meta(bml_doc)

    py_t: dict[tuple[str, str], dict] = {}
    py_m: dict[tuple[str, str], float] = {}
    py_k: dict[tuple[str, str], str] = {}
    py_runtime_by_stage: dict[tuple[str, str], str] = {}
    for doc in [py_frame, py_sk, py_sm, py_torch]:
        rt = doc.get("runtime", "python")
        for key, val in index_timings(doc).items():
            py_t[key] = val
            py_runtime_by_stage[key] = rt
        py_m.update(index_metrics(doc))
        py_k.update(index_meta(doc))

    # Combine Python vision_digits parse_csv_only + normalize_only to align with BML parse_and_normalize.
    # Sum only stage medians; non-additive sample order statistics (p95_ms, min_ms, max_ms) across
    # separate process runs are recorded as None (null in JSON).
    dg_parse = py_t.get(("vision_digits", "parse_csv_only"))
    dg_norm = py_t.get(("vision_digits", "normalize_only"))
    if dg_parse is not None and dg_norm is not None:
        py_t[("vision_digits", "parse_and_normalize")] = {
            "case": "vision_digits",
            "stage": "parse_and_normalize",
            "warmup": dg_parse["warmup"],
            "samples": dg_parse["samples"],
            "median_ms": dg_parse["median_ms"] + dg_norm["median_ms"],
            "p95_ms": None,
            "min_ms": None,
            "max_ms": None,
            "checksum_bits": dg_norm["checksum_bits"],
        }
        py_runtime_by_stage[("vision_digits", "parse_and_normalize")] = "pandas+torchvision"

    # Compute and persist cross-venv Python ensemble blend metrics from cached prediction arrays
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
    cache_dir = Path(args.cache_dir)
    blend_metric_keys: list[tuple[str, str]] = [
        ("titanic", "blend_acc"),
        ("titanic", "blend_auc"),
        ("titanic", "blend_logloss"),
        ("titanic", "blend_f1"),
        ("bike_sharing", "blend_rmsle"),
        ("march_mania", "blend_brier"),
        ("march_mania", "blend_logloss"),
        ("march_mania", "blend_auc"),
        ("march_mania", "blend_acc"),
    ]
    ti_cl_p = cache_dir / "titanic_oof_classical.npz"
    ti_ml_p = cache_dir / "titanic_oof_mlp.npz"
    if ti_cl_p.exists() and ti_ml_p.exists():
        tc = np.load(ti_cl_p)
        tm = np.load(ti_ml_p)
        ty = tc["y"]
        tb = np.clip(0.25 * tc["lr"] + 0.20 * tc["svm"] + 0.25 * tc["rf"] + 0.10 * tc["ada"] + 0.20 * tm["mlp"], 1e-6, 1.0 - 1e-6)
        py_m[("titanic", "blend_acc")] = float(accuracy_score(ty, tb >= 0.5))
        py_m[("titanic", "blend_auc")] = float(roc_auc_score(ty, tb))
        py_m[("titanic", "blend_logloss")] = float(log_loss(ty, tb))
        py_m[("titanic", "blend_f1")] = float(f1_score(ty, tb >= 0.5))
    bk_sk_p = cache_dir / "bike_preds_sk.npz"
    bk_ml_p = cache_dir / "bike_preds_mlp.npz"
    if bk_sk_p.exists() and bk_ml_p.exists():
        bs = np.load(bk_sk_p)
        bm = np.load(bk_ml_p)
        bp = 0.40 * bs["rf"] + 0.40 * bs["gbr"] + 0.20 * bm["mlp"]
        yt = np.maximum(bs["count_va"], 0.0)
        yp = np.maximum(bp, 0.0)
        py_m[("bike_sharing", "blend_rmsle")] = float(np.sqrt(np.mean((np.log1p(yp) - np.log1p(yt)) ** 2)))
    mm_sk_p = cache_dir / "march_mania_preds_sk.npz"
    mm_ml_p = cache_dir / "march_mania_preds_mlp.npz"
    if mm_sk_p.exists() and mm_ml_p.exists():
        ms = np.load(mm_sk_p)
        mm_m = np.load(mm_ml_p)
        my = ms["y_va"]
        mb = np.clip(0.35 * ms["lr"] + 0.15 * ms["iso"] + 0.20 * ms["rf"] + 0.30 * mm_m["mlp"], 0.01, 0.99)
        py_m[("march_mania", "blend_brier")] = float(np.mean((my - mb) ** 2))
        py_m[("march_mania", "blend_logloss")] = float(log_loss(my, mb))
        py_m[("march_mania", "blend_auc")] = float(roc_auc_score(my, mb))
        py_m[("march_mania", "blend_acc")] = float(accuracy_score(my, mb >= 0.5))

    cross_venv_blends_doc = {
        "runtime": "pandas+torchvision",
        "timings": (
            [py_t[("vision_digits", "parse_and_normalize")]]
            if ("vision_digits", "parse_and_normalize") in py_t
            else []
        ),
        "metrics": [
            {"case": case, "metric": metric, "value": py_m[(case, metric)]}
            for (case, metric) in blend_metric_keys
            if (case, metric) in py_m
        ],
    }

    # Compute per-case sum of stage medians only (non-additive p95/min/max bounds are None)
    cases_order = ["house_prices", "titanic", "bike_sharing", "march_mania", "vision_digits", "audio_fsdd"]
    stage_sums: dict[str, dict[str, float | None]] = {}
    for c in cases_order:
        b_stages = [(k[1], v["median_ms"]) for k, v in bml_t.items() if k[0] == c]
        if not b_stages:
            continue
        b_sum = sum(ms for _, ms in b_stages)
        p_sum = sum(py_t[(c, st)]["median_ms"] for st, _ in b_stages if (c, st) in py_t)
        all_matched = all((c, st) in py_t for st, _ in b_stages)
        stage_sums[c] = {
            "bml_sum_ms": b_sum,
            "py_sum_ms": p_sum if all_matched else None,
            "py_over_bml": (p_sum / b_sum) if (all_matched and b_sum > 0) else None,
            "bml_p95_ms": None,
            "bml_min_ms": None,
            "bml_max_ms": None,
            "py_p95_ms": None,
            "py_min_ms": None,
            "py_max_ms": None,
        }

    # Feature shape and checksum verification
    parity_checks = []
    for case, keys in [
        ("house_prices", ["rows", "cols", "feature_sum"]),
        ("titanic", ["rows", "cols", "feature_sum"]),
        ("bike_sharing", ["train_rows", "val_rows", "cols", "feature_sum"]),
        ("march_mania", ["train_rows", "val_rows", "cols", "feature_sum", "quality_sum"]),
        ("vision_digits", ["train_rows", "val_rows"]),
        ("audio_fsdd", ["train_clips", "test_clips", "mfcc_sum"]),
    ]:
        for k in keys:
            bv = bml_m.get((case, k))
            pv = py_m.get((case, k))
            if bv is None or pv is None:
                continue
            abs_d = abs(bv - pv)
            rel_d = abs_d / max(1.0, abs(pv))
            ok = rel_d <= 1e-6 if k in ("rows", "cols", "train_rows", "val_rows", "train_clips", "test_clips") else rel_d <= 1e-4
            parity_checks.append({
                "case": case, "key": k, "bml": bv, "python": pv,
                "abs_diff": abs_d, "rel_diff": rel_d, "pass": ok,
            })

    # Convex model parity checks
    convex_checks = [
        ("house_prices", "ridge_rmsle", 1e-3),
        ("house_prices", "lasso_rmsle", 1e-3),
        ("house_prices", "enet_rmsle", 1e-3),
        ("titanic", "lr_auc", 5e-3),
        ("bike_sharing", "ols_rmsle", 1e-3),
        ("march_mania", "seed_lr_brier", 1e-3),
        ("march_mania", "sm_logit_brier", 1e-3),
        ("march_mania", "lr_brier", 1e-3),
    ]
    for case, k, tol in convex_checks:
        bv = bml_m.get((case, k))
        pv = py_m.get((case, k))
        if bv is None or pv is None:
            continue
        abs_d = abs(bv - pv)
        parity_checks.append({
            "case": case, "key": k, "bml": bv, "python": pv,
            "abs_diff": abs_d, "tol": tol, "pass": abs_d <= tol,
        })

    # Wilson 95% confidence intervals for discrete accuracy benchmarks
    confidence_intervals = []
    for case, metric, n_key in [
        ("vision_digits", "val_accuracy", "val_rows"),
        ("audio_fsdd", "rf_acc", "test_clips"),
        ("audio_fsdd", "mlp_acc", "test_clips"),
        ("audio_fsdd", "conv1d_acc", "test_clips"),
    ]:
        n_val = int(round(bml_m.get((case, n_key), 0.0)))
        if n_val <= 0:
            continue
        bv = bml_m.get((case, metric))
        pv = py_m.get((case, metric))
        if bv is not None and pv is not None:
            confidence_intervals.append({
                "case": case,
                "metric": metric,
                "n": n_val,
                "bml": {"p": bv, **wilson_ci(bv, n_val)},
                "python": {"p": pv, **wilson_ci(pv, n_val)},
            })

    # Recompute Bike Sharing blend RMSLE note / Titanic blend check if available
    git_rev = "unknown"
    git_dirty = False
    try:
        git_rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        git_dirty = bool(subprocess.check_output(["git", "status", "--short"], text=True).strip())
    except Exception:
        pass

    combined = {
        "schema": "bml.kaggle_benchmarks_report.v1",
        "environment": {
            "cpu": cpu_model(),
            "logical_cpus": os.cpu_count(),
            "platform": platform.platform(),
            "blood_version": args.blood_version,
            "git_commit": git_rev,
            "git_dirty": git_dirty,
            "ldd": args.ldd_output.strip().splitlines(),
            "thread_env": {
                "BLOOD_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            },
            "runtimes": {
                "bml": bml_doc.get("runtime"),
                "frame": py_frame.get("runtime"),
                "sklearn_scipy": py_sk.get("runtime"),
                "statsmodels": py_sm.get("runtime"),
                "torch_va": py_torch.get("runtime"),
            },
        },
        "invariance": inv,
        "datasets": manifest.get("datasets", {}),
        "bml": bml_doc,
        "python": {
            "frame": py_frame,
            "sklearn_scipy": py_sk,
            "statsmodels": py_sm,
            "torch_va": py_torch,
            "cross_venv_blends": cross_venv_blends_doc,
        },
        "parity_checks": parity_checks,
        "confidence_intervals": confidence_intervals,
        "stage_sums": stage_sums,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")

    print("\n=== PARITY CHECKS ===")
    failed = 0
    for chk in parity_checks:
        status = "PASS" if chk["pass"] else "FAIL"
        if not chk["pass"]:
            failed += 1
        print(f"  [{status}] {chk['case']}.{chk['key']}: bml={chk['bml']:.6g} py={chk['python']:.6g} diff={chk['abs_diff']:.3e}")

    print("\n=== WILSON 95% CONFIDENCE INTERVALS ===")
    for ci in confidence_intervals:
        print(
            f"  {ci['case']}.{ci['metric']} (n={ci['n']}): "
            f"bml={ci['bml']['p']:.4f} [{ci['bml']['low']:.4f}, {ci['bml']['high']:.4f}] | "
            f"py={ci['python']['p']:.4f} [{ci['python']['low']:.4f}, {ci['python']['high']:.4f}]"
        )

    print("\n=== COMPETITION METRIC PARITY ===")
    print(f"  {'Case':<16} {'Metric':<20} {'BML':>12} {'Python':>12} {'Diff':>12}")
    for (case, metric), bv in bml_m.items():
        if metric in ("rows", "cols", "train_rows", "val_rows", "train_clips", "test_clips", "feature_sum", "quality_sum", "mfcc_sum", "bmv1_bytes"):
            continue
        pv = py_m.get((case, metric))
        if pv is None:
            print(f"  {case:<16} {metric:<20} {bv:>12.6f} {'-':>12} {'-':>12}")
        else:
            print(f"  {case:<16} {metric:<20} {bv:>12.6f} {pv:>12.6f} {bv - pv:>+12.6f}")

    print("\n=== TIMING COMPARISON (median ms, 1 thread, f64) ===")
    print(f"  {'Case':<16} {'Stage':<26} {'BML ms':>10} {'Py ms':>10} {'Py/BML':>8}  Py runtime")
    for (case, stage), bt in bml_t.items():
        pt = py_t.get((case, stage))
        if pt is None:
            print(f"  {case:<16} {stage:<26} {bt['median_ms']:>10.2f} {'-':>10} {'-':>8}")
        else:
            ratio = pt["median_ms"] / bt["median_ms"] if bt["median_ms"] > 0 else 0.0
            rt = py_runtime_by_stage.get((case, stage), "")
            print(f"  {case:<16} {stage:<26} {bt['median_ms']:>10.2f} {pt['median_ms']:>10.2f} {ratio:>7.2f}x  {rt}")

    print("\n=== SUM OF STAGE MEDIANS (ms) ===")
    for c, s in stage_sums.items():
        if s["py_sum_ms"] is None:
            print(f"  {c:<16} BML={s['bml_sum_ms']:>10.2f} ms  Py=-")
        else:
            print(f"  {c:<16} BML={s['bml_sum_ms']:>10.2f} ms  Py={s['py_sum_ms']:>10.2f} ms  Py/BML={s['py_over_bml']:.2f}x")

    print("\n=== SEALED RELOAD CHECKS ===")
    for (case, k), v in sorted(bml_k.items()):
        print(f"  {case}.{k} = {v}")

    print(f"\nWrote {out_path}")
    if failed > 0:
        print(f"ERROR: {failed} parity check(s) FAILED", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
