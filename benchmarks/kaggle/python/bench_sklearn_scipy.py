#!/usr/bin/env python3
"""scikit-learn 1.10.0 + SciPy 1.18.1 Kaggle benchmarks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import sklearn
import scipy
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import ElasticNet, HuberRegressor, Lasso, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC

from py_common import bench_call, brier_np, kfold_split, rmse_np, rmsle_np, sigmoid_np, stratified_kfold_split, write_json


def hp_cv5_linear(X: np.ndarray, y: np.ndarray, folds):
    n = len(y)
    oof_r = np.zeros(n)
    oof_l = np.zeros(n)
    oof_e = np.zeros(n)
    oof_h = np.zeros(n)
    for tr, va in folds:
        sc = RobustScaler().fit(X[tr])
        x_tr = sc.transform(X[tr])
        x_va = sc.transform(X[va])
        oof_r[va] = Ridge(alpha=15.0, fit_intercept=True).fit(x_tr, y[tr]).predict(x_va)
        oof_l[va] = Lasso(alpha=0.0005, fit_intercept=True, max_iter=1000, tol=1e-4).fit(x_tr, y[tr]).predict(x_va)
        oof_e[va] = ElasticNet(alpha=0.0005, l1_ratio=0.9, fit_intercept=True, max_iter=1000, tol=1e-4).fit(x_tr, y[tr]).predict(x_va)
        oof_h[va] = HuberRegressor(alpha=10.0, epsilon=1.35, max_iter=30, tol=1e-4).fit(x_tr, y[tr]).predict(x_va)
    return oof_r, oof_l, oof_e, oof_h


def hp_cv5_gbr(X: np.ndarray, y: np.ndarray, folds):
    n = len(y)
    oof_g = np.zeros(n)
    for tr, va in folds:
        sc = RobustScaler().fit(X[tr])
        x_tr = sc.transform(X[tr])
        x_va = sc.transform(X[va])
        g = GradientBoostingRegressor(
            n_estimators=80,
            learning_rate=0.05,
            max_depth=3,
            min_samples_split=4,
            min_samples_leaf=5,
            random_state=42,
        ).fit(x_tr, y[tr])
        oof_g[va] = g.predict(x_va)
    return oof_g


def ti_cv5_lr_rf_ada(X: np.ndarray, y: np.ndarray, folds):
    n = len(y)
    oof_lr = np.zeros(n)
    oof_rf = np.zeros(n)
    oof_ada = np.zeros(n)
    for tr, va in folds:
        sc = StandardScaler().fit(X[tr])
        x_tr_s = sc.transform(X[tr])
        x_va_s = sc.transform(X[va])
        lr = LogisticRegression(alpha=1.0, l1_ratio=0.0, fit_intercept=True, solver="lbfgs", max_iter=200, tol=1e-9).fit(x_tr_s, y[tr])
        oof_lr[va] = lr.predict_proba(x_va_s)[:, 1]
        rf = RandomForestClassifier(
            n_estimators=50, criterion="gini", max_depth=6,
            min_samples_split=4, min_samples_leaf=2, max_features="sqrt", random_state=42, n_jobs=1,
        ).fit(X[tr], y[tr])
        oof_rf[va] = rf.predict_proba(X[va])[:, 1]
        ada = AdaBoostClassifier(n_estimators=50, learning_rate=0.5, random_state=42).fit(X[tr], y[tr])
        oof_ada[va] = ada.predict_proba(X[va])[:, 1]
    return oof_lr, oof_rf, oof_ada


def ti_cv5_svm(X: np.ndarray, y: np.ndarray, folds):
    n = len(y)
    oof_svm = np.zeros(n)
    for tr, va in folds:
        sc = StandardScaler().fit(X[tr])
        x_tr_s = sc.transform(X[tr])
        x_va_s = sc.transform(X[va])
        svm = SVC(C=2.0, kernel="rbf", gamma=0.05, max_iter=-1, tol=1e-3).fit(x_tr_s, y[tr])
        oof_svm[va] = sigmoid_np(svm.decision_function(x_va_s))
    return oof_svm


def bk_reconstruct(p_cas: np.ndarray, p_reg: np.ndarray) -> np.ndarray:
    return np.maximum(np.expm1(p_cas), 0.0) + np.maximum(np.expm1(p_reg), 0.0)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    import csv
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def mm_build_data(data_dir: Path):
    mm_dir = data_dir / "march-mania"
    seeds_rows = _read_csv_rows(mm_dir / "MNCAATourneySeeds.csv")
    tourn_rows = _read_csv_rows(mm_dir / "MNCAATourneyCompactResults.csv")
    reg_rows = _read_csv_rows(mm_dir / "MRegularSeasonCompactResults.csv")

    min_s, max_s = 2003, 2025
    seed_map: dict[tuple[int, int], float] = {}
    for r in seeds_rows:
        s = int(r["Season"])
        if min_s <= s <= max_s:
            seed_map[(s, int(r["TeamID"]))] = float(int(r["Seed"][1:3]))

    reg_by_s: dict[int, list[dict[str, str]]] = {s: [] for s in range(min_s, max_s + 1)}
    for r in reg_rows:
        s = int(r["Season"])
        if min_s <= s <= max_s:
            reg_by_s[s].append(r)

    elo_map: dict[tuple[int, int], float] = {}
    qual_map: dict[tuple[int, int], float] = {}
    winp_map: dict[tuple[int, int], float] = {}
    marg_map: dict[tuple[int, int], float] = {}
    rwinp_map: dict[tuple[int, int], float] = {}
    cg_iters_total = 0
    quality_sum = 0.0

    for s in range(min_s, max_s + 1):
        rows = reg_by_s[s]
        if not rows:
            continue
        teams = sorted({int(r["WTeamID"]) for r in rows} | {int(r["LTeamID"]) for r in rows})
        t_idx = {t: i for i, t in enumerate(teams)}
        nt = len(teams)
        elo = np.full(nt, 1500.0, dtype=np.float64)
        wins = np.zeros(nt)
        games = np.zeros(nt)
        msum = np.zeros(nt)
        rwins = np.zeros(nt)
        rgames = np.zeros(nt)

        w_arr = np.empty(len(rows), dtype=np.int64)
        l_arr = np.empty(len(rows), dtype=np.int64)
        y_arr = np.empty(len(rows), dtype=np.float64)

        for gi, r in enumerate(rows):
            day = int(r["DayNum"])
            wi = t_idx[int(r["WTeamID"])]
            li = t_idx[int(r["LTeamID"])]
            ws = float(r["WScore"])
            ls = float(r["LScore"])
            loc = r["WLoc"]
            diff = ws - ls
            mov = min(30.0, max(1.0, diff))
            h_adv = 100.0 if loc == "H" else (-100.0 if loc == "A" else 0.0)
            ew, el = elo[wi], elo[li]
            exp_w = 1.0 / (1.0 + 10.0 ** ((el - (ew + h_adv)) / 400.0))
            mult = np.log(mov + 1.0) * (2.2 / (abs(ew + h_adv - el) * 0.001 + 2.2))
            delta = 20.0 * mult * (1.0 - exp_w)
            elo[wi] = ew + delta
            elo[li] = el - delta

            wins[wi] += 1.0
            games[wi] += 1.0
            games[li] += 1.0
            msum[wi] += diff
            msum[li] -= diff
            if day >= 118:
                rwins[wi] += 1.0
                rgames[wi] += 1.0
                rgames[li] += 1.0

            w_arr[gi] = wi
            l_arr[gi] = li
            y_arr[gi] = min(30.0, max(-30.0, diff))

        # Sparse CSR normal matrix M = A^T A + 10 * I
        ng = len(rows)
        ar = np.concatenate([np.arange(ng), np.arange(ng)])
        ac = np.concatenate([w_arr, l_arr])
        av = np.concatenate([np.ones(ng), -np.ones(ng)])
        A = sp.csr_matrix((av, (ar, ac)), shape=(ng, nt))
        M = (A.T @ A + 10.0 * sp.eye(nt, format="csr")).tocsr()
        rhs = A.T @ y_arr
        it_cnt = [0]

        def cb(_xk):
            it_cnt[0] += 1

        q, _info = spla.cg(M, rhs, rtol=1e-10, atol=0.0, maxiter=500, callback=cb)
        cg_iters_total += it_cnt[0]
        quality_sum += float(np.abs(q).sum())

        for i, t in enumerate(teams):
            elo_map[(s, t)] = float(elo[i])
            qual_map[(s, t)] = float(q[i])
            wp = float(wins[i] / games[i]) if games[i] > 0 else 0.5
            winp_map[(s, t)] = wp
            marg_map[(s, t)] = float(msum[i] / games[i]) if games[i] > 0 else 0.0
            rwinp_map[(s, t)] = float(rwins[i] / rgames[i]) if rgames[i] > 0 else wp

    x_tr, y_tr, x_ctr, y_ctr, x_cva, y_cva, x_va, y_va = [], [], [], [], [], [], [], []
    fsum = 0.0
    for r in tourn_rows:
        s = int(r["Season"])
        if not (min_s <= s <= max_s):
            continue
        wt, lt = int(r["WTeamID"]), int(r["LTeamID"])
        if (s, wt) not in seed_map or (s, lt) not in seed_map:
            continue
        lo, hi = (wt, lt) if wt < lt else (lt, wt)
        y_lo = 1.0 if wt < lt else 0.0
        fwd = [
            seed_map[(s, lo)] - seed_map[(s, hi)],
            elo_map[(s, lo)] - elo_map[(s, hi)],
            qual_map[(s, lo)] - qual_map[(s, hi)],
            winp_map[(s, lo)] - winp_map[(s, hi)],
            marg_map[(s, lo)] - marg_map[(s, hi)],
            rwinp_map[(s, lo)] - rwinp_map[(s, hi)],
        ]
        rev = [-v for v in fwd]
        fsum += sum(abs(v) for v in fwd) + sum(abs(v) for v in rev)
        if s <= 2018:
            x_tr.extend([fwd, rev])
            y_tr.extend([y_lo, 1.0 - y_lo])
            if s <= 2014:
                x_ctr.extend([fwd, rev])
                y_ctr.extend([y_lo, 1.0 - y_lo])
            else:
                x_cva.extend([fwd, rev])
                y_cva.extend([y_lo, 1.0 - y_lo])
        else:
            x_va.extend([fwd, rev])
            y_va.extend([y_lo, 1.0 - y_lo])

    return (
        np.array(x_tr, dtype=np.float64), np.array(y_tr, dtype=np.float64),
        np.array(x_ctr, dtype=np.float64), np.array(y_ctr, dtype=np.float64),
        np.array(x_cva, dtype=np.float64), np.array(y_cva, dtype=np.float64),
        np.array(x_va, dtype=np.float64), np.array(y_va, dtype=np.float64),
        fsum, quality_sum, cg_iters_total,
    )


def mm_run_ml_lr_iso_rf(d):
    x_tr, y_tr, x_ctr, y_ctr, x_cva, y_cva, x_va, y_va = d[:8]
    seed_lr = LogisticRegression(alpha=1.0, l1_ratio=0.0, fit_intercept=True, solver="lbfgs", max_iter=200, tol=1e-9).fit(x_tr[:, :1], y_tr)
    seed_p = seed_lr.predict_proba(x_va[:, :1])[:, 1]

    sc = StandardScaler().fit(x_tr)
    x_tr_s, x_va_s = sc.transform(x_tr), sc.transform(x_va)
    lr = LogisticRegression(alpha=1.0, l1_ratio=0.0, fit_intercept=True, solver="lbfgs", max_iter=200, tol=1e-9).fit(x_tr_s, y_tr)
    lr_p = lr.predict_proba(x_va_s)[:, 1]

    sc_c = StandardScaler().fit(x_ctr)
    lr_c = LogisticRegression(alpha=1.0, l1_ratio=0.0, fit_intercept=True, solver="lbfgs", max_iter=200, tol=1e-9).fit(sc_c.transform(x_ctr), y_ctr)
    cal_raw = lr_c.predict_proba(sc_c.transform(x_cva))[:, 1]
    iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(cal_raw, y_cva)
    iso_p = iso.predict(lr_c.predict_proba(sc_c.transform(x_va))[:, 1])

    rf = RandomForestClassifier(
        n_estimators=50, criterion="gini", max_depth=5,
        min_samples_split=4, min_samples_leaf=2, max_features="sqrt", random_state=42, n_jobs=1,
    ).fit(x_tr, y_tr)
    rf_p = rf.predict_proba(x_va)[:, 1]
    return seed_p, lr_p, iso_p, rf_p


def main() -> int:
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--audio-rf-only", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir)
    out_path = Path(args.out)

    if args.audio_rf_only:
        doc = json.loads(out_path.read_text(encoding="utf-8"))
        print("[py:sklearn] audio_fsdd RF...")
        ad = np.load(cache_dir / "audio_fsdd.npz")
        ax_tr, ax_te, ay_tr, ay_te = ad["x_sum_tr"], ad["x_sum_te"], ad["y_tr"], ad["y_te"]

        def run_ad_rf():
            rf = RandomForestClassifier(
                n_estimators=50, criterion="gini", max_depth=8,
                min_samples_split=2, min_samples_leaf=1, max_features="sqrt", random_state=42, n_jobs=1,
            ).fit(ax_tr, ay_tr)
            return float(accuracy_score(ay_te, rf.predict(ax_te)))

        ad_rf_acc, st_ad_rf = bench_call(run_ad_rf, args.warmup, args.samples, lambda a: a)
        doc["timings"].append({"case": "audio_fsdd", "stage": "rf_only", **st_ad_rf})
        doc["metrics"].append({"case": "audio_fsdd", "metric": "rf_acc", "value": float(ad_rf_acc)})
        write_json(out_path, doc)
        return 0

    timings: list[dict] = []
    metrics: list[dict] = []

    # 1. House Prices
    print("[py:sklearn] house_prices...")
    hp = np.load(cache_dir / "house_prices.npz")
    hp_X, hp_y = hp["X"], hp["y"]
    hp_folds = kfold_split(len(hp_y), 5, True, 42)
    (oof_r, oof_l, oof_e, oof_h), st_hp_lin = bench_call(
        lambda: hp_cv5_linear(hp_X, hp_y, hp_folds), args.warmup, args.samples,
        lambda o: rmse_np(hp_y, o[0]) + rmse_np(hp_y, o[1]) + rmse_np(hp_y, o[2]) + rmse_np(hp_y, o[3]),
    )
    oof_g, st_hp_gbr = bench_call(
        lambda: hp_cv5_gbr(hp_X, hp_y, hp_folds), args.warmup, args.samples,
        lambda o: rmse_np(hp_y, o),
    )
    blend_hp = 0.30 * oof_l + 0.25 * oof_e + 0.15 * oof_r + 0.10 * oof_h + 0.20 * oof_g
    timings.extend([
        {"case": "house_prices", "stage": "cv5_linear_stack", **st_hp_lin},
        {"case": "house_prices", "stage": "cv5_gbr", **st_hp_gbr},
    ])
    metrics.extend([
        {"case": "house_prices", "metric": "ridge_rmsle", "value": rmse_np(hp_y, oof_r)},
        {"case": "house_prices", "metric": "lasso_rmsle", "value": rmse_np(hp_y, oof_l)},
        {"case": "house_prices", "metric": "enet_rmsle", "value": rmse_np(hp_y, oof_e)},
        {"case": "house_prices", "metric": "huber_rmsle", "value": rmse_np(hp_y, oof_h)},
        {"case": "house_prices", "metric": "gbr_rmsle", "value": rmse_np(hp_y, oof_g)},
        {"case": "house_prices", "metric": "blend_rmsle", "value": rmse_np(hp_y, blend_hp)},
    ])

    # 2. Titanic
    print("[py:sklearn] titanic...")
    ti = np.load(cache_dir / "titanic.npz")
    ti_X, ti_y = ti["X"], ti["y"]
    ti_folds = stratified_kfold_split(ti_y, 5, True, 42)
    (t_lr, t_rf, t_ada), st_ti_cl = bench_call(
        lambda: ti_cv5_lr_rf_ada(ti_X, ti_y, ti_folds), args.warmup, args.samples,
        lambda o: float(roc_auc_score(ti_y, o[0]) + roc_auc_score(ti_y, o[1])),
    )
    t_svm, st_ti_svm = bench_call(
        lambda: ti_cv5_svm(ti_X, ti_y, ti_folds), args.warmup, args.samples,
        lambda o: float(roc_auc_score(ti_y, o)),
    )
    timings.extend([
        {"case": "titanic", "stage": "cv5_lr_rf_ada", **st_ti_cl},
        {"case": "titanic", "stage": "cv5_svm_rbf", **st_ti_svm},
    ])
    metrics.extend([
        {"case": "titanic", "metric": "lr_acc", "value": float(accuracy_score(ti_y, t_lr >= 0.5))},
        {"case": "titanic", "metric": "lr_auc", "value": float(roc_auc_score(ti_y, t_lr))},
        {"case": "titanic", "metric": "lr_logloss", "value": float(log_loss(ti_y, np.clip(t_lr, 1e-6, 1 - 1e-6)))},
        {"case": "titanic", "metric": "lr_f1", "value": float(f1_score(ti_y, t_lr >= 0.5))},
        {"case": "titanic", "metric": "svm_acc", "value": float(accuracy_score(ti_y, t_svm >= 0.5))},
        {"case": "titanic", "metric": "svm_auc", "value": float(roc_auc_score(ti_y, t_svm))},
        {"case": "titanic", "metric": "rf_acc", "value": float(accuracy_score(ti_y, t_rf >= 0.5))},
        {"case": "titanic", "metric": "rf_auc", "value": float(roc_auc_score(ti_y, t_rf))},
        {"case": "titanic", "metric": "ada_acc", "value": float(accuracy_score(ti_y, t_ada >= 0.5))},
        {"case": "titanic", "metric": "ada_auc", "value": float(roc_auc_score(ti_y, t_ada))},
    ])
    np.savez(cache_dir / "titanic_oof_classical.npz", lr=t_lr, svm=t_svm, rf=t_rf, ada=t_ada, y=ti_y)

    # 3. Bike Sharing
    print("[py:sklearn] bike_sharing...")
    bk = np.load(cache_dir / "bike_sharing.npz")
    x_tr, x_va, yc, yr, cva = bk["x_tr"], bk["x_va"], bk["y_cas_tr"], bk["y_reg_tr"], bk["count_va"]

    def bk_rf():
        fc = RandomForestRegressor(n_estimators=15, max_depth=7, min_samples_split=10, min_samples_leaf=5, max_features="sqrt", random_state=42, n_jobs=1).fit(x_tr, yc)
        fr = RandomForestRegressor(n_estimators=15, max_depth=7, min_samples_split=10, min_samples_leaf=5, max_features="sqrt", random_state=42, n_jobs=1).fit(x_tr, yr)
        return bk_reconstruct(fc.predict(x_va), fr.predict(x_va))

    def bk_gbr():
        fc = GradientBoostingRegressor(n_estimators=40, learning_rate=0.1, max_depth=3, min_samples_split=10, min_samples_leaf=5, random_state=42).fit(x_tr, yc)
        fr = GradientBoostingRegressor(n_estimators=40, learning_rate=0.1, max_depth=3, min_samples_split=10, min_samples_leaf=5, random_state=42).fit(x_tr, yr)
        return bk_reconstruct(fc.predict(x_va), fr.predict(x_va))

    p_bk_rf, st_bk_rf = bench_call(bk_rf, args.warmup, args.samples, lambda p: rmsle_np(cva, p))
    p_bk_gbr, st_bk_gbr = bench_call(bk_gbr, args.warmup, args.samples, lambda p: rmsle_np(cva, p))
    timings.extend([
        {"case": "bike_sharing", "stage": "rf_decomposed", **st_bk_rf},
        {"case": "bike_sharing", "stage": "gbr_decomposed", **st_bk_gbr},
    ])
    metrics.extend([
        {"case": "bike_sharing", "metric": "rf_rmsle", "value": rmsle_np(cva, p_bk_rf)},
        {"case": "bike_sharing", "metric": "gbr_rmsle", "value": rmsle_np(cva, p_bk_gbr)},
    ])
    np.savez(cache_dir / "bike_preds_sk.npz", rf=p_bk_rf, gbr=p_bk_gbr, count_va=cva)

    # 4. March Mania
    print("[py:scipy+sklearn] march_mania...")
    mm_d, st_mm_fe = bench_call(lambda: mm_build_data(data_dir), args.warmup, args.samples, lambda o: o[9])
    np.savez(cache_dir / "march_mania.npz", x_tr=mm_d[0], y_tr=mm_d[1], x_va=mm_d[6], y_va=mm_d[7])
    (mm_seed, mm_lr, mm_iso, mm_rf), st_mm_ml = bench_call(
        lambda: mm_run_ml_lr_iso_rf(mm_d), args.warmup, args.samples, lambda o: brier_np(mm_d[7], o[1]) + brier_np(mm_d[7], o[3])
    )
    np.savez(cache_dir / "march_mania_preds_sk.npz", lr=mm_lr, iso=mm_iso, rf=mm_rf, y_va=mm_d[7])
    yva = mm_d[7]
    timings.extend([
        {"case": "march_mania", "stage": "parse_elo_sparse_cg_fe", **st_mm_fe},
        {"case": "march_mania", "stage": "ml_lr_iso_rf", **st_mm_ml},
    ])
    metrics.extend([
        {"case": "march_mania", "metric": "train_rows", "value": float(mm_d[0].shape[0])},
        {"case": "march_mania", "metric": "val_rows", "value": float(mm_d[6].shape[0])},
        {"case": "march_mania", "metric": "cols", "value": float(mm_d[0].shape[1])},
        {"case": "march_mania", "metric": "feature_sum", "value": float(mm_d[8])},
        {"case": "march_mania", "metric": "quality_sum", "value": float(mm_d[9])},
        {"case": "march_mania", "metric": "cg_iters_total", "value": float(mm_d[10])},
        {"case": "march_mania", "metric": "seed_lr_brier", "value": brier_np(yva, mm_seed)},
        {"case": "march_mania", "metric": "lr_brier", "value": brier_np(yva, mm_lr)},
        {"case": "march_mania", "metric": "lr_iso_brier", "value": brier_np(yva, mm_iso)},
        {"case": "march_mania", "metric": "rf_brier", "value": brier_np(yva, mm_rf)},
    ])

    write_json(out_path, {
        "schema": "bml.kaggle_bench.v1",
        "runtime": f"sklearn-{sklearn.__version__}/scipy-{scipy.__version__}",
        "timings": timings,
        "metrics": metrics,
        "meta": [],
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
