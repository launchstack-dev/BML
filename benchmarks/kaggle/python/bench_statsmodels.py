#!/usr/bin/env python3
"""statsmodels 0.15.0 Kaggle benchmarks (Bike Sharing OLS, March Mania Logit)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import statsmodels
import statsmodels.api as sm

from py_common import bench_call, brier_np, rmsle_np, write_json

MM_CORE_COLS = [0, 3, 6]


def std_scale_fit_transform(x_tr: np.ndarray, x_va: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = x_tr.mean(axis=0)
    sd = x_tr.std(axis=0, ddof=0)
    sd = np.where(sd == 0.0, 1.0, sd)
    return (x_tr - mu) / sd, (x_va - mu) / sd


def fit_predict_bk_ols(x_tr_ols: np.ndarray, yc: np.ndarray, yr: np.ndarray, x_va_ols: np.ndarray) -> np.ndarray:
    x_tr_s, x_va_s = std_scale_fit_transform(x_tr_ols, x_va_ols)
    ex_tr = sm.add_constant(x_tr_s, has_constant="add")
    ex_va = sm.add_constant(x_va_s, has_constant="add")
    fc = sm.OLS(yc, ex_tr).fit()
    fr = sm.OLS(yr, ex_tr).fit()
    return np.maximum(np.expm1(fc.predict(ex_va)), 0.0) + np.maximum(np.expm1(fr.predict(ex_va)), 0.0)


def fit_predict_mm_logit(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray):
    c_tr = x_tr[:, MM_CORE_COLS]
    c_va = x_va[:, MM_CORE_COLS]
    x_tr_s, x_va_s = std_scale_fit_transform(c_tr, c_va)
    ex_tr = sm.add_constant(x_tr_s, has_constant="add")
    ex_va = sm.add_constant(x_va_s, has_constant="add")
    res = sm.Logit(y_tr, ex_tr).fit(disp=False, maxiter=100)
    probs = res.predict(ex_va)
    return probs, float(res.aic), bool(res.mle_retvals.get("converged", False))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--samples", type=int, default=5)
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    timings: list[dict] = []
    metrics: list[dict] = []
    meta: list[dict] = []

    print("[py:statsmodels] bike_sharing OLS...")
    bk = np.load(cache_dir / "bike_sharing.npz")
    x_tr_o, x_va_o, yc, yr, cva = bk["x_tr_ols"], bk["x_va_ols"], bk["y_cas_tr"], bk["y_reg_tr"], bk["count_va"]

    def bk_ols():
        preds = fit_predict_bk_ols(x_tr_o, yc, yr, x_va_o)
        return rmsle_np(cva, preds), preds

    (ols_rmsle, ols_preds), st_ols = bench_call(bk_ols, args.warmup, args.samples, lambda r: r[0])
    in_ols_preds = fit_predict_bk_ols(bk["x_in_tr_ols"], bk["y_cas_in_tr"], bk["y_reg_in_tr"], bk["x_in_va_ols"])
    np.savez(cache_dir / "bike_preds_ols.npz", ols=ols_preds, in_ols=in_ols_preds)
    timings.append({"case": "bike_sharing", "stage": "statsmodels_ols", **st_ols})
    metrics.append({"case": "bike_sharing", "metric": "ols_rmsle", "value": float(ols_rmsle)})

    print("[py:statsmodels] march_mania Logit...")
    mm = np.load(cache_dir / "march_mania.npz")
    mx_tr, my_tr, mx_va, my_va = mm["x_tr"], mm["y_tr"], mm["x_va"], mm["y_va"]

    def mm_logit():
        probs, aic, conv = fit_predict_mm_logit(mx_tr, my_tr, mx_va)
        return brier_np(my_va, probs), aic, conv, probs

    (logit_brier, logit_aic, logit_conv, logit_probs), st_logit = bench_call(
        mm_logit, args.warmup, args.samples, lambda r: r[0]
    )
    cal_sm_list = []
    for cs in (2015, 2016, 2017, 2018):
        cp, _, _ = fit_predict_mm_logit(mm[f"cal_x_tr_{cs}"], mm[f"cal_y_tr_{cs}"], mm[f"cal_x_va_{cs}"])
        cal_sm_list.append(cp)
    np.savez(cache_dir / "march_mania_preds_sm.npz", sm_logit=logit_probs, cal_sm=np.concatenate(cal_sm_list))

    timings.append({"case": "march_mania", "stage": "statsmodels_logit", **st_logit})
    metrics.extend([
        {"case": "march_mania", "metric": "sm_logit_brier", "value": float(logit_brier)},
        {"case": "march_mania", "metric": "sm_logit_aic", "value": float(logit_aic)},
    ])
    meta.append({"case": "march_mania", "key": "sm_logit_converged", "value": "true" if logit_conv else "false"})

    write_json(Path(args.out), {
        "schema": "bml.kaggle_bench.v1",
        "runtime": f"statsmodels-{statsmodels.__version__}",
        "timings": timings,
        "metrics": metrics,
        "meta": meta,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
