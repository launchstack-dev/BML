#!/usr/bin/env python3
"""Merge ABBA-interleaved BML + Python Kaggle benchmark JSONs, compute SHA-256
prediction digests & paired bootstrap 95% CIs, and enforce all Wave P1 KPI &
zero-leakage gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

from py_common import fit_simplex_multiclass, fit_simplex_scalar, rmsle_np, write_f64_le_file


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


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_f64_le_file(path: Path) -> np.ndarray:
    return np.frombuffer(path.read_bytes(), dtype="<f8").astype(np.float64)


def aggregate_abba_docs(paths: list[Path]) -> dict:
    """Aggregate multiple ABBA leg JSONs (`A1`, `A2` or `B1`, `B2`) via median of leg medians."""
    docs = [load_json(p) for p in paths]
    if len(docs) == 1:
        return docs[0]
    base = docs[0]
    by_stage: dict[tuple[str, str], list[dict]] = {}
    for d in docs:
        for r in d.get("timings", []):
            by_stage.setdefault((r["case"], r["stage"]), []).append(r)

    merged_timings = []
    for (case, stage), items in by_stage.items():
        meds = sorted(float(x["median_ms"]) for x in items)
        m = len(meds)
        med_ms = meds[m // 2] if m % 2 == 1 else 0.5 * (meds[m // 2 - 1] + meds[m // 2])
        p95s = [float(x["p95_ms"]) for x in items if x.get("p95_ms") is not None]
        mins = [float(x["min_ms"]) for x in items if x.get("min_ms") is not None]
        maxs = [float(x["max_ms"]) for x in items if x.get("max_ms") is not None]
        merged_timings.append({
            "case": case,
            "stage": stage,
            "warmup": items[0]["warmup"],
            "samples": sum(int(x["samples"]) for x in items),
            "median_ms": med_ms,
            "p95_ms": max(p95s) if p95s else None,
            "min_ms": min(mins) if mins else None,
            "max_ms": max(maxs) if maxs else None,
            "checksum_bits": items[-1]["checksum_bits"],
        })
    return {
        "schema": base.get("schema", "bml.kaggle_bench.v1"),
        "runtime": base.get("runtime", "unknown"),
        "timings": merged_timings,
        "metrics": docs[-1].get("metrics", []),
        "meta": docs[-1].get("meta", []),
    }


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


def paired_bootstrap_ci(
    y_true: np.ndarray,
    bml_pred: np.ndarray,
    py_pred: np.ndarray,
    metric_fn,
    n_boot: int = 2000,
    seed: int = 20261230,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    b_full = float(metric_fn(y_true, bml_pred))
    p_full = float(metric_fn(y_true, py_pred))
    deltas = np.empty(n_boot, dtype=np.float64)
    b_vals = np.empty(n_boot, dtype=np.float64)
    p_vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        bv = float(metric_fn(yt, bml_pred[idx]))
        pv = float(metric_fn(yt, py_pred[idx]))
        b_vals[b] = bv
        p_vals[b] = pv
        deltas[b] = bv - pv
    return {
        "n": int(n),
        "resamples": int(n_boot),
        "bml": {
            "point": b_full,
            "low": float(np.percentile(b_vals, 2.5)),
            "high": float(np.percentile(b_vals, 97.5)),
        },
        "python": {
            "point": p_full,
            "low": float(np.percentile(p_vals, 2.5)),
            "high": float(np.percentile(p_vals, 97.5)),
        },
        "delta_bml_minus_py": {
            "mean": float(np.mean(deltas)),
            "low": float(np.percentile(deltas, 2.5)),
            "high": float(np.percentile(deltas, 97.5)),
        },
    }


def _safe_auc(yt: np.ndarray, yp: np.ndarray) -> float:
    if len(np.unique(yt)) < 2:
        return 0.5
    return float(roc_auc_score(yt, yp))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bml", nargs="+", required=True)
    ap.add_argument("--py-frame", nargs="+", required=True)
    ap.add_argument("--py-sk", nargs="+", required=True)
    ap.add_argument("--py-sm", nargs="+", required=True)
    ap.add_argument("--py-torch", nargs="+", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--preds-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--blood-version", required=True)
    ap.add_argument("--ldd-output", required=True)
    ap.add_argument("--dt-needed", nargs="+", default=["libc.so.6"])
    ap.add_argument("--invariance-json", required=True)
    ap.add_argument("--zero-leakage-json", required=True)
    ap.add_argument("--abba-rounds", type=int, default=1)
    ap.add_argument("--abba-warmup", type=int, default=1)
    ap.add_argument("--abba-samples", type=int, default=3)
    ap.add_argument("--blood-threads", default="4")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    bml_doc = aggregate_abba_docs([Path(p) for p in args.bml])
    py_frame = aggregate_abba_docs([Path(p) for p in args.py_frame])
    py_sk = aggregate_abba_docs([Path(p) for p in args.py_sk])
    py_sm = aggregate_abba_docs([Path(p) for p in args.py_sm])
    py_torch = aggregate_abba_docs([Path(p) for p in args.py_torch])
    manifest = load_json(Path(args.manifest))
    inv = load_json(Path(args.invariance_json))
    zl = load_json(Path(args.zero_leakage_json))

    bml_t = index_timings(bml_doc)
    bml_m = index_metrics(bml_doc)

    py_t: dict[tuple[str, str], dict] = {}
    py_m: dict[tuple[str, str], float] = {}
    for doc in [py_frame, py_sk, py_sm, py_torch]:
        py_t.update(index_timings(doc))
        py_m.update(index_metrics(doc))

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

    cache_dir = Path(args.cache_dir)
    preds_dir = Path(args.preds_dir)
    preds_dir.mkdir(parents=True, exist_ok=True)

    # Persist Python prediction files & cross-script leak-free SimplexBlender blends
    y_targets: dict[str, np.ndarray] = {}

    hp_sk_p = cache_dir / "house_prices_oof_sk.npz"
    if hp_sk_p.exists():
        hp_d = np.load(hp_sk_p)
        y_targets["house_prices"] = hp_d["y_all"]
        write_f64_le_file(preds_dir / "py_house_prices.f64", hp_d["blend"])

    ti_cl_p = cache_dir / "titanic_oof_classical.npz"
    ti_ml_p = cache_dir / "titanic_oof_mlp.npz"
    ti_f_p = cache_dir / "titanic_folds.npz"
    if ti_cl_p.exists() and ti_ml_p.exists() and ti_f_p.exists():
        tc = np.load(ti_cl_p)
        tm = np.load(ti_ml_p)
        tf = np.load(ti_f_p)
        ty = tc["y"]
        y_targets["titanic"] = ty
        tb = np.zeros(len(ty), dtype=np.float64)
        for fi in range(5):
            va = tf[f"va_{fi}"]
            ytr = tf[f"y_tr_{fi}"]
            in_oof = np.column_stack([tc[f"in_cl_{fi}"], tm[f"in_mlp_{fi}"]])
            in_aug = np.vstack([in_oof, 6.0 * np.eye(5, dtype=np.float64)])
            y_aug = np.concatenate([ytr, np.full(5, 6.0 / 5.0, dtype=np.float64)])
            w_ti = fit_simplex_scalar(in_aug, y_aug, loss="brier")
            va_mat = np.column_stack([tc["lr"][va], tc["svm"][va], tc["rf"][va], tc["hgb"][va], tm["mlp"][va]])
            tb[va] = va_mat @ w_ti
        tb_clip = np.clip(tb, 1e-12, 1.0 - 1e-12)
        py_m[("titanic", "blend_acc")] = float(accuracy_score(ty, tb >= 0.5))
        py_m[("titanic", "blend_auc")] = float(roc_auc_score(ty, tb_clip))
        py_m[("titanic", "blend_logloss")] = float(log_loss(ty, tb_clip))
        py_m[("titanic", "blend_f1")] = float(f1_score(ty, tb >= 0.5))
        write_f64_le_file(preds_dir / "py_titanic.f64", tb)

    bk_sk_p = cache_dir / "bike_preds_sk.npz"
    bk_ol_p = cache_dir / "bike_preds_ols.npz"
    bk_ml_p = cache_dir / "bike_preds_mlp.npz"
    if bk_sk_p.exists() and bk_ol_p.exists() and bk_ml_p.exists():
        bs = np.load(bk_sk_p)
        bo = np.load(bk_ol_p)
        bm = np.load(bk_ml_p)
        y_targets["bike_sharing"] = bs["count_va"]
        in_log = np.column_stack([
            np.log1p(np.maximum(bo["in_ols"], 0.0)),
            np.log1p(np.maximum(bs["in_rf"], 0.0)),
            np.log1p(np.maximum(bs["in_gbr"], 0.0)),
            np.log1p(np.maximum(bm["in_mlp"], 0.0)),
        ])
        w_bk = fit_simplex_scalar(in_log, bs["y_cnt_log_in_va"], loss="mse")
        va_log = np.column_stack([
            np.log1p(np.maximum(bo["ols"], 0.0)),
            np.log1p(np.maximum(bs["rf"], 0.0)),
            np.log1p(np.maximum(bs["gbr"], 0.0)),
            np.log1p(np.maximum(bm["mlp"], 0.0)),
        ])
        bp = np.maximum(np.expm1(va_log @ w_bk), 0.0)
        py_m[("bike_sharing", "blend_rmsle")] = rmsle_np(bs["count_va"], bp)
        write_f64_le_file(preds_dir / "py_bike_sharing.f64", bp)

    mm_sk_p = cache_dir / "march_mania_preds_sk.npz"
    mm_sm_p = cache_dir / "march_mania_preds_sm.npz"
    mm_ml_p = cache_dir / "march_mania_preds_mlp.npz"
    if mm_sk_p.exists() and mm_sm_p.exists() and mm_ml_p.exists():
        ms = np.load(mm_sk_p)
        msm = np.load(mm_sm_p)
        mml = np.load(mm_ml_p)
        my = ms["y_va"]
        y_targets["march_mania"] = my
        cal_mat = np.column_stack([msm["cal_sm"], ms["cal_lr"], ms["cal_hgb"], mml["cal_mlp"]])
        w_mm = fit_simplex_scalar(cal_mat, ms["cal_y"], loss="logloss")
        va_mat = np.column_stack([msm["sm_logit"], ms["lr"], ms["hgb"], mml["mlp"]])
        mb = va_mat @ w_mm
        mb_clip = np.clip(mb, 1e-12, 1.0 - 1e-12)
        py_m[("march_mania", "blend_brier")] = float(np.mean((my - mb) ** 2))
        py_m[("march_mania", "blend_logloss")] = float(log_loss(my, mb_clip))
        py_m[("march_mania", "blend_auc")] = float(roc_auc_score(my, mb_clip))
        py_m[("march_mania", "blend_acc")] = float(accuracy_score(my, mb >= 0.5))
        write_f64_le_file(preds_dir / "py_march_mania.f64", mb)

    dg_pr_p = cache_dir / "vision_digits_preds.npz"
    if dg_pr_p.exists():
        dgp = np.load(dg_pr_p)
        y_targets["vision_digits"] = dgp["y_va"]
        write_f64_le_file(preds_dir / "py_vision_digits.f64", dgp["preds"])

    ad_hg_p = cache_dir / "audio_oof_hgb.npz"
    ad_cv_p = cache_dir / "audio_oof_conv.npz"
    if ad_hg_p.exists() and ad_cv_p.exists():
        ah = np.load(ad_hg_p)
        ac = np.load(ad_cv_p)
        ay = ah["labels"]
        aspk = ah["spk_ids"]
        y_targets["audio_fsdd"] = ay.astype(np.float64)
        oof_b = np.zeros_like(ac["oof_conv"])
        for spk in range(6):
            tr = np.where(aspk != spk)[0]
            va = np.where(aspk == spk)[0]
            w_ad = fit_simplex_multiclass(
                [ac[f"in_conv_{spk}"], ah[f"in_lr_{spk}"], ah[f"in_hgb_{spk}"]],
                ay[tr],
                loss="logloss",
            )
            oof_b[va] = (
                w_ad[0] * ac["oof_conv"][va]
                + w_ad[1] * ah["oof_lr"][va]
                + w_ad[2] * ah["oof_hgb"][va]
            )
        ad_preds = oof_b.argmax(axis=1).astype(np.float64)
        py_m[("audio_fsdd", "blend_acc")] = float(np.mean(ad_preds == ay))
        write_f64_le_file(preds_dir / "py_audio_fsdd.f64", ad_preds)

    blend_metric_keys = [
        ("titanic", "blend_acc"),
        ("titanic", "blend_auc"),
        ("titanic", "blend_logloss"),
        ("titanic", "blend_f1"),
        ("bike_sharing", "blend_rmsle"),
        ("march_mania", "blend_brier"),
        ("march_mania", "blend_logloss"),
        ("march_mania", "blend_auc"),
        ("march_mania", "blend_acc"),
        ("audio_fsdd", "blend_acc"),
    ]
    cross_venv_blends_doc = {
        "runtime": "simplex-blender",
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
            ok = (
                rel_d <= 1e-6
                if k in ("rows", "cols", "train_rows", "val_rows", "train_clips", "test_clips")
                else rel_d <= 5e-3
            )
            parity_checks.append({
                "case": case,
                "key": k,
                "bml": bv,
                "python": pv,
                "abs_diff": abs_d,
                "rel_diff": rel_d,
                "pass": ok,
            })

    # Convex & Huber model parity checks (including mandatory huber_rmsle <= 5e-3!)
    convex_checks = [
        ("house_prices", "ridge_rmsle", 2e-3),
        ("house_prices", "lasso_rmsle", 2e-3),
        ("house_prices", "enet_rmsle", 2e-3),
        ("house_prices", "huber_rmsle", 5e-3),
        ("titanic", "lr_auc", 5e-3),
        ("bike_sharing", "ols_rmsle", 1e-3),
        ("march_mania", "seed_lr_brier", 1e-3),
        ("march_mania", "sm_logit_brier", 1e-3),
        ("march_mania", "lr_brier", 1e-3),
        ("audio_fsdd", "lr_acc", 5e-3),
    ]
    for case, k, tol in convex_checks:
        bv = bml_m.get((case, k))
        pv = py_m.get((case, k))
        if bv is None or pv is None:
            continue
        abs_d = abs(bv - pv)
        parity_checks.append({
            "case": case,
            "key": k,
            "bml": bv,
            "python": pv,
            "abs_diff": abs_d,
            "tol": tol,
            "pass": abs_d <= tol,
        })

    # Full IEEE-754 prediction SHA-256 digests + 2,000-resample paired bootstrap 95% CIs
    prediction_digests: dict[str, dict] = {}
    paired_bootstrap_cis: list[dict] = []

    metric_specs = [
        ("house_prices", "blend_rmsle", lambda yt, yp: float(np.sqrt(np.mean((yt - yp) ** 2)))),
        ("titanic", "blend_auc", _safe_auc),
        ("bike_sharing", "blend_rmsle", rmsle_np),
        ("march_mania", "blend_brier", lambda yt, yp: float(np.mean((yt - yp) ** 2))),
        ("vision_digits", "val_accuracy", lambda yt, yp: float(np.mean(yt == yp))),
        ("audio_fsdd", "blend_acc", lambda yt, yp: float(np.mean(yt == yp))),
    ]

    for case, metric_name, m_fn in metric_specs:
        b_file = preds_dir / f"bml_{case}.f64"
        p_file = preds_dir / f"py_{case}.f64"
        if b_file.exists() and p_file.exists():
            b_arr = read_f64_le_file(b_file)
            p_arr = read_f64_le_file(p_file)
            prediction_digests[case] = {
                "count": int(len(b_arr)),
                "bml_sha256": sha256_file(b_file),
                "python_sha256": sha256_file(p_file),
                "max_abs_diff": float(np.max(np.abs(b_arr - p_arr))) if len(b_arr) == len(p_arr) and len(b_arr) > 0 else None,
            }
            if case in y_targets and len(y_targets[case]) == len(b_arr) == len(p_arr):
                ci = paired_bootstrap_ci(y_targets[case], b_arr, p_arr, m_fn, n_boot=2000, seed=20261230 + len(case))
                paired_bootstrap_cis.append({
                    "case": case,
                    "metric": metric_name,
                    **ci,
                })

    confidence_intervals = []
    for case, metric, n_key in [
        ("vision_digits", "val_accuracy", "val_rows"),
        ("audio_fsdd", "lr_acc", "test_clips"),
        ("audio_fsdd", "hgb_acc", "test_clips"),
        ("audio_fsdd", "conv1d_acc", "test_clips"),
        ("audio_fsdd", "blend_acc", "test_clips"),
    ]:
        n_val = int(round(bml_m.get((case, n_key), 0.0)))
        bv = bml_m.get((case, metric))
        pv = py_m.get((case, metric))
        if n_val > 0 and bv is not None and pv is not None:
            confidence_intervals.append({
                "case": case,
                "metric": metric,
                "n": n_val,
                "bml": {"p": bv, **wilson_ci(bv, n_val)},
                "python": {"p": pv, **wilson_ci(pv, n_val)},
            })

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
            "dt_needed": list(args.dt_needed),
            "thread_env": {
                "BLOOD_THREADS": str(args.blood_threads),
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
        "abba": {
            "order": "ABBA",
            "rounds": int(args.abba_rounds),
            "warmup": int(args.abba_warmup),
            "samples": int(args.abba_samples),
        },
        "invariance": inv,
        "zero_leakage": zl,
        "datasets": manifest.get("datasets", {}),
        "bml": bml_doc,
        "python": {
            "frame": py_frame,
            "sklearn_scipy": py_sk,
            "statsmodels": py_sm,
            "torch_va": py_torch,
            "cross_venv_blends": cross_venv_blends_doc,
        },
        "stage_sums": stage_sums,
        "parity_checks": parity_checks,
        "prediction_digests": prediction_digests,
        "paired_bootstrap_cis": paired_bootstrap_cis,
        "confidence_intervals": confidence_intervals,
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_p}")

    # Hard verification gates: zero-leakage, parity checks, strict blend dominance, and KPI thresholds
    failures: list[str] = []
    if not zl.get("pass", False):
        failures.append("zero_leakage perturbation proof failed")
    if not inv.get("pass", False) or inv.get("t1") != inv.get("t4"):
        failures.append("BLOOD_THREADS 1T == 4T invariance failed")
    for chk in parity_checks:
        if not chk.get("pass", False):
            failures.append(f"parity_check failed: {chk}")

    # Strict blend dominance & KPI thresholds when all 6 cases are present
    if ("house_prices", "blend_rmsle") in bml_m:
        c = [bml_m[("house_prices", k)] for k in ("ridge_rmsle", "lasso_rmsle", "enet_rmsle", "huber_rmsle", "gbr_rmsle")]
        bl = bml_m[("house_prices", "blend_rmsle")]
        if bl > 0.122 or not (bl < min(c)):
            failures.append(f"house_prices KPI/dominance failed: blend={bl:.6f}, constituents={c}")
    if ("titanic", "blend_auc") in bml_m:
        c = [bml_m[("titanic", k)] for k in ("lr_auc", "svm_auc", "rf_auc", "hgb_auc", "mlp_auc")]
        bl = bml_m[("titanic", "blend_auc")]
        if bl < 0.875 or not (bl > max(c)):
            failures.append(f"titanic KPI/dominance failed: blend={bl:.6f}, constituents={c}")
    if ("bike_sharing", "blend_rmsle") in bml_m:
        c = [bml_m[("bike_sharing", k)] for k in ("ols_rmsle", "rf_rmsle", "gbr_rmsle", "mlp_rmsle")]
        bl = bml_m[("bike_sharing", "blend_rmsle")]
        if bl > 0.340 or not (bl < min(c)):
            failures.append(f"bike_sharing KPI/dominance failed: blend={bl:.6f}, constituents={c}")
    if ("march_mania", "blend_brier") in bml_m:
        c = [bml_m[("march_mania", k)] for k in ("seed_lr_brier", "sm_logit_brier", "lr_brier", "hgb_brier", "mlp_brier")]
        bl = bml_m[("march_mania", "blend_brier")]
        if bl > 0.188 or not (bl < min(c)):
            failures.append(f"march_mania KPI/dominance failed: blend={bl:.6f}, constituents={c}")
    if ("vision_digits", "val_accuracy") in bml_m:
        va = bml_m[("vision_digits", "val_accuracy")]
        if va < 0.985:
            failures.append(f"vision_digits KPI failed: val_accuracy={va:.6f} < 0.985")
    if ("audio_fsdd", "blend_acc") in bml_m:
        c = [bml_m[("audio_fsdd", "lr_acc")], bml_m[("audio_fsdd", "hgb_acc")], bml_m[("audio_fsdd", "conv1d_acc")]]
        bl = bml_m[("audio_fsdd", "blend_acc")]
        fl = bml_m[("audio_fsdd", "conv1d_final_loss")]
        if bl < 0.900 or fl < 0.02 or not (bl > max(c)):
            failures.append(f"audio_fsdd KPI/dominance failed: blend={bl:.6f}, constituents={c}, final_loss={fl:.6f}")

    if failures:
        for msg in failures:
            print(f"[FAIL] {msg}", file=sys.stderr)
        return 1

    print("[OK] All Wave P1 KPI thresholds, zero-leakage proofs, Huber parity, and strict blend dominance gates PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
