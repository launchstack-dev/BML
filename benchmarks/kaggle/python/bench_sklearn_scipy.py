#!/usr/bin/env python3
"""scikit-learn 1.10.0 + SciPy 1.18.1 fair leak-free Kaggle benchmarks."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import sklearn
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, HuberRegressor, Lasso, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from py_common import (
    bench_call,
    brier_np,
    fit_simplex_scalar,
    kfold_split,
    rmse_np,
    rmsle_np,
    stratified_group_kfold_split,
    write_json,
)


def hp_fit_predict_linear_fold(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray):
    pr = Ridge(alpha=120.0, fit_intercept=True).fit(x_tr, y_tr).predict(x_va)
    pl = Lasso(alpha=0.0025, fit_intercept=True, max_iter=2000, tol=1e-4).fit(x_tr, y_tr).predict(x_va)
    pe = ElasticNet(alpha=0.003, l1_ratio=0.75, fit_intercept=True, max_iter=2000, tol=1e-4).fit(x_tr, y_tr).predict(x_va)
    # Fair converged HuberRegressor (max_iter=300 removes old max_iter=30 non-convergence handicap!)
    ph = HuberRegressor(alpha=80.0, epsilon=1.35, max_iter=300, tol=1e-4).fit(x_tr, y_tr).predict(x_va)
    return pr, pl, pe, ph


def hp_fit_predict_gbr_fold(x_tr_tree: np.ndarray, y_tr: np.ndarray, x_va_tree: np.ndarray):
    return HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=180,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=8,
        l2_regularization=2.0,
        random_state=42,
    ).fit(x_tr_tree, y_tr).predict(x_va_tree)


def hp_cv5_linear(hp_npz):
    n = len(hp_npz["y_all"])
    oof_r = np.zeros(n)
    oof_l = np.zeros(n)
    oof_e = np.zeros(n)
    oof_h = np.zeros(n)
    for fi in range(5):
        va = hp_npz[f"va_{fi}"]
        pr, pl, pe, ph = hp_fit_predict_linear_fold(
            hp_npz[f"x_tr_{fi}"],
            hp_npz[f"y_tr_{fi}"],
            hp_npz[f"x_va_{fi}"],
        )
        oof_r[va], oof_l[va], oof_e[va], oof_h[va] = pr, pl, pe, ph
    return oof_r, oof_l, oof_e, oof_h


def hp_cv5_gbr(hp_npz):
    n = len(hp_npz["y_all"])
    oof_g = np.zeros(n)
    for fi in range(5):
        va = hp_npz[f"va_{fi}"]
        oof_g[va] = hp_fit_predict_gbr_fold(
            hp_npz[f"x_tr_tree_{fi}"],
            hp_npz[f"y_tr_{fi}"],
            hp_npz[f"x_va_tree_{fi}"],
        )
    return oof_g


TI_LR_COLS = [0, 1, 8, 12, 19, 20, 27, 28, 29, 30, 31]


def ti_fit_predict_lr_rf_hgb(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray):
    sc = StandardScaler().fit(x_tr[:, TI_LR_COLS])
    xts, xvs = sc.transform(x_tr[:, TI_LR_COLS]), sc.transform(x_va[:, TI_LR_COLS])
    # Fair solver="newton-cholesky" for binary LogisticRegression (removes old solver="lbfgs" handicap!)
    plr = LogisticRegression(
        C=0.20,
        fit_intercept=True,
        solver="newton-cholesky",
        max_iter=200,
        tol=1e-9,
    ).fit(xts, y_tr).predict_proba(xvs)[:, 1]
    prf = RandomForestClassifier(
        n_estimators=150,
        criterion="gini",
        max_depth=8,
        min_samples_split=6,
        min_samples_leaf=3,
        max_features=7,
        random_state=42,
        n_jobs=1,
    ).fit(x_tr, y_tr).predict_proba(x_va)[:, 1]
    phgb = HistGradientBoostingClassifier(
        max_iter=95,
        learning_rate=0.04,
        max_leaf_nodes=5,
        min_samples_leaf=20,
        l2_regularization=6.0,
        random_state=42,
    ).fit(x_tr, y_tr).predict_proba(x_va)[:, 1]
    return plr, prf, phgb


def ti_fit_predict_platt_svm(x_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray, x_va: np.ndarray, seed_off: int):
    in_folds = stratified_group_kfold_split(y_tr, g_tr, 5, True, 77 + seed_off)
    oof_dec = np.zeros(len(y_tr), dtype=np.float64)
    svms = []
    for itr, iva in in_folds:
        sci = StandardScaler().fit(x_tr[itr])
        sv = SVC(C=0.5, kernel="rbf", gamma=0.035, tol=1e-3).fit(sci.transform(x_tr[itr]), y_tr[itr])
        oof_dec[iva] = sv.decision_function(sci.transform(x_tr[iva]))
        svms.append((sci, sv))
    platt = LogisticRegression(
        C=1e4,
        fit_intercept=True,
        solver="newton-cholesky",
        max_iter=200,
    ).fit(oof_dec.reshape(-1, 1), y_tr)
    va_dec = np.mean([sv.decision_function(sci.transform(x_va)) for sci, sv in svms], axis=0)
    return platt.predict_proba(va_dec.reshape(-1, 1))[:, 1]


def ti_cv5_lr_rf_hgb(ti_npz):
    n = len(ti_npz["y_all"])
    oof_lr, oof_rf, oof_hgb = np.zeros(n), np.zeros(n), np.zeros(n)
    for fi in range(5):
        va = ti_npz[f"va_{fi}"]
        plr, prf, phgb = ti_fit_predict_lr_rf_hgb(ti_npz[f"x_tr_{fi}"], ti_npz[f"y_tr_{fi}"], ti_npz[f"x_va_{fi}"])
        oof_lr[va], oof_rf[va], oof_hgb[va] = plr, prf, phgb
    return oof_lr, oof_rf, oof_hgb


def ti_cv5_svm(ti_npz):
    n = len(ti_npz["y_all"])
    oof_svm = np.zeros(n)
    for fi in range(5):
        va = ti_npz[f"va_{fi}"]
        oof_svm[va] = ti_fit_predict_platt_svm(
            ti_npz[f"x_tr_{fi}"],
            ti_npz[f"y_tr_{fi}"],
            ti_npz[f"g_tr_{fi}"],
            ti_npz[f"x_va_{fi}"],
            fi,
        )
    return oof_svm


def bk_reconstruct(p_cas: np.ndarray, p_reg: np.ndarray) -> np.ndarray:
    return np.maximum(np.expm1(np.minimum(p_cas, 20.0)), 0.0) + np.maximum(np.expm1(np.minimum(p_reg, 20.0)), 0.0)


def bk_fit_predict_rf(x_tr: np.ndarray, yc: np.ndarray, yr: np.ndarray, x_va: np.ndarray) -> np.ndarray:
    p = x_tr.shape[1]
    fc = RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_split=4, min_samples_leaf=2, max_features=p, random_state=42, n_jobs=1).fit(x_tr, yc)
    fr = RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_split=4, min_samples_leaf=2, max_features=p, random_state=43, n_jobs=1).fit(x_tr, yr)
    return bk_reconstruct(fc.predict(x_va), fr.predict(x_va))


def bk_fit_predict_gbr(x_tr: np.ndarray, yc: np.ndarray, yr: np.ndarray, x_va: np.ndarray) -> np.ndarray:
    fc = HistGradientBoostingRegressor(loss="squared_error", max_iter=200, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=15, l2_regularization=1.0, random_state=42).fit(x_tr, yc)
    fr = HistGradientBoostingRegressor(loss="squared_error", max_iter=200, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=15, l2_regularization=1.0, random_state=43).fit(x_tr, yr)
    return bk_reconstruct(fc.predict(x_va), fr.predict(x_va))


def mm_build_data(data_dir: Path):
    """Vectorized pandas.read_csv + NumPy + SciPy CSR CG March Mania builder (removes DictReader handicap!)."""
    mm_dir = data_dir / "march-mania"
    df_s = pd.read_csv(mm_dir / "MNCAATourneySeeds.csv")
    df_t = pd.read_csv(mm_dir / "MNCAATourneyCompactResults.csv")
    df_r = pd.read_csv(mm_dir / "MRegularSeasonCompactResults.csv")

    min_s, max_s = 1985, 2025
    n_seasons = max_s - min_s + 1
    max_teams = 500

    seed_tab = np.full((n_seasons, max_teams), -1.0, dtype=np.float64)
    s_seasons = df_s["Season"].to_numpy(dtype=np.int64)
    s_teams = df_s["TeamID"].to_numpy(dtype=np.int64) - 1100
    s_nums = df_s["Seed"].astype(str).str.strip().str.slice(1, 3).astype(np.float64).to_numpy()
    valid_s = (s_seasons >= min_s) & (s_seasons <= max_s) & (s_teams >= 0) & (s_teams < max_teams)
    seed_tab[s_seasons[valid_s] - min_s, s_teams[valid_s]] = s_nums[valid_s]

    r_seasons = df_r["Season"].to_numpy(dtype=np.int64)
    r_days = df_r["DayNum"].to_numpy(dtype=np.int64)
    r_wt = df_r["WTeamID"].to_numpy(dtype=np.int64) - 1100
    r_lt = df_r["LTeamID"].to_numpy(dtype=np.int64) - 1100
    r_ot = df_r["NumOT"].to_numpy(dtype=np.float64) if "NumOT" in df_r.columns else np.zeros(len(df_r))
    ot_sc = 40.0 / (40.0 + 5.0 * r_ot)
    r_wsc = df_r["WScore"].to_numpy(dtype=np.float64) * ot_sc
    r_lsc = df_r["LScore"].to_numpy(dtype=np.float64) * ot_sc
    r_loc = df_r["WLoc"].astype(str).str.strip().to_numpy()

    stats_tab = np.zeros((n_seasons, max_teams, 6), dtype=np.float64)
    elo_prev = np.full(max_teams, 1500.0, dtype=np.float64)
    cg_iters_total = 0
    quality_sum = 0.0

    def solve_spd_weighted(nt_v: int, wd_v: np.ndarray, ld_v: np.ndarray, vals_v: np.ndarray, wts_v: np.ndarray, lam_v: float):
        rhs_v = np.zeros(nt_v, dtype=np.float64)
        np.add.at(rhs_v, wd_v, wts_v * vals_v)
        np.add.at(rhs_v, ld_v, -wts_v * vals_v)
        diag_v = np.full(nt_v, lam_v, dtype=np.float64)
        np.add.at(diag_v, wd_v, wts_v)
        np.add.at(diag_v, ld_v, wts_v)
        rc = np.concatenate([np.arange(nt_v), wd_v, ld_v])
        cc = np.concatenate([np.arange(nt_v), ld_v, wd_v])
        vc = np.concatenate([diag_v, -wts_v, -wts_v])
        mat_v = sp.coo_matrix((vc, (rc, cc)), shape=(nt_v, nt_v)).tocsr()
        it_box = [0]
        q_v, _ = spla.cg(mat_v, rhs_v, rtol=1e-10, atol=0.0, maxiter=500, callback=lambda _x: it_box.__setitem__(0, it_box[0] + 1))
        return q_v, it_box[0]

    for si in range(n_seasons):
        s_val = min_s + si
        mask = r_seasons == s_val
        if not np.any(mask):
            continue
        ws_a = r_wt[mask]
        ls_a = r_lt[mask]
        wsc_a = r_wsc[mask]
        lsc_a = r_lsc[mask]
        loc_a = r_loc[mask]
        day_a = r_days[mask].astype(np.float64)
        ng = len(ws_a)

        elo_cur = 0.75 * elo_prev + 0.25 * 1500.0
        diff_a = wsc_a - lsc_a
        h_pts_a = np.where(loc_a == "H", 3.4, np.where(loc_a == "A", -3.4, 0.0))
        am_raw_a = diff_a - h_pts_a
        adj_m = np.clip(am_raw_a, -24.0, 24.0)
        adj_logm = np.sign(am_raw_a) * np.log1p(np.abs(am_raw_a))
        day_w = 0.50 + 0.50 * np.clip(day_a / 132.0, 0.0, 1.0)
        colley_w = np.where(loc_a == "A", 1.25, np.where(loc_a == "H", 0.75, 1.0)) * day_w
        he_a = np.where(loc_a == "H", 95.0, np.where(loc_a == "A", -95.0, 0.0))
        mov_ln_a = np.log(np.clip(diff_a, 1.0, 24.0) + 1.0)

        for k in range(ng):
            wi, li = int(ws_a[k]), int(ls_a[k])
            ew, el = elo_cur[wi], elo_cur[li]
            he = float(he_a[k])
            exp_w = 1.0 / (1.0 + 10.0 ** ((el - (ew + he)) / 400.0))
            mult = float(mov_ln_a[k]) * (2.2 / (abs(ew + he - el) * 0.001 + 2.2))
            d = 22.0 * mult * (1.0 - exp_w)
            elo_cur[wi] = ew + d
            elo_cur[li] = el - d

        wins = np.bincount(ws_a, minlength=max_teams).astype(np.float64)
        games = wins + np.bincount(ls_a, minlength=max_teams).astype(np.float64)
        pf = np.bincount(ws_a, weights=wsc_a, minlength=max_teams) + np.bincount(ls_a, weights=lsc_a, minlength=max_teams)
        pa = np.bincount(ws_a, weights=lsc_a, minlength=max_teams) + np.bincount(ls_a, weights=wsc_a, minlength=max_teams)

        ds = np.where(games > 0)[0]
        nt = len(ds)
        s2d = np.zeros(max_teams, dtype=np.int64)
        s2d[ds] = np.arange(nt, dtype=np.int64)
        wd = s2d[ws_a]
        ld = s2d[ls_a]

        q_srs, it1 = solve_spd_weighted(nt, wd, ld, adj_m, day_w, 0.75)
        q_logsrs, it2 = solve_spd_weighted(nt, wd, ld, adj_logm, day_w, 0.75)
        q_col, it3 = solve_spd_weighted(nt, wd, ld, colley_w, np.ones(ng, dtype=np.float64), 2.0)
        cg_iters_total += it1 + it2 + it3
        quality_sum += float(np.abs(q_srs).sum())

        p_f = np.maximum(pf[ds], 1.0) ** 11.5
        p_a = np.maximum(pa[ds], 1.0) ** 11.5
        py = p_f / (p_f + p_a)
        comp = 0.55 * q_srs + 0.035 * (elo_cur[ds] - 1500.0) + 6.0 * q_col

        stats_tab[si, ds, 0] = elo_cur[ds]
        stats_tab[si, ds, 1] = q_srs
        stats_tab[si, ds, 2] = q_logsrs
        stats_tab[si, ds, 3] = q_col
        stats_tab[si, ds, 4] = py
        stats_tab[si, ds, 5] = comp
        elo_prev = elo_cur

    t_s = df_t["Season"].to_numpy(dtype=np.int64)
    t_w = df_t["WTeamID"].to_numpy(dtype=np.int64) - 1100
    t_l = df_t["LTeamID"].to_numpy(dtype=np.int64) - 1100

    by_s_x: dict[int, list[list[float]]] = {s: [] for s in range(min_s, max_s + 1)}
    by_s_y: dict[int, list[float]] = {s: [] for s in range(min_s, max_s + 1)}
    fsum = 0.0

    for k in range(len(t_s)):
        s_val = int(t_s[k])
        if s_val < min_s or s_val > max_s:
            continue
        si = s_val - min_s
        ws, ls = int(t_w[k]), int(t_l[k])
        if seed_tab[si, ws] < 0.0 or seed_tab[si, ls] < 0.0:
            continue
        lo_s, hi_s = (ws, ls) if ws < ls else (ls, ws)
        y_lo = 1.0 if ws < ls else 0.0
        slo, shi = float(seed_tab[si, lo_s]), float(seed_tab[si, hi_s])
        a, b = stats_tab[si, lo_s], stats_tab[si, hi_s]
        dsd = slo - shi
        fwd = [
            dsd,
            math.log(slo + 0.5) - math.log(shi + 0.5),
            float(a[0] - b[0]),
            float(a[1] - b[1]),
            float(a[2] - b[2]),
            float(a[3] - b[3]),
            float(a[4] - b[4]),
            float(a[5] - b[5]),
        ]
        if s_val <= 2018:
            fsum += 2.0 * sum(abs(v) for v in fwd)
        by_s_x[s_val].extend([fwd, [-v for v in fwd]])
        by_s_y[s_val].extend([y_lo, 1.0 - y_lo])

    def gather(s_lo: int, s_hi: int):
        xs, ys = [], []
        for sv in range(s_lo, s_hi + 1):
            xs.extend(by_s_x.get(sv, []))
            ys.extend(by_s_y.get(sv, []))
        return np.array(xs, dtype=np.float64), np.array(ys, dtype=np.float64)

    x_tr, y_tr = gather(1985, 2018)
    x_va, y_va = gather(2019, 2025)
    out = {
        "x_tr": x_tr,
        "y_tr": y_tr,
        "x_va": x_va,
        "y_va": y_va,
        "feature_sum": fsum,
        "quality_sum": quality_sum,
        "cg_iters_total": cg_iters_total,
    }
    for cs in (2015, 2016, 2017, 2018):
        cx_tr, cy_tr = gather(1985, cs - 1)
        cx_va, cy_va = gather(cs, cs)
        out[f"cal_x_tr_{cs}"] = cx_tr
        out[f"cal_y_tr_{cs}"] = cy_tr
        out[f"cal_x_va_{cs}"] = cx_va
        out[f"cal_y_va_{cs}"] = cy_va
    return out


MM_LR_COLS = [1, 2, 3, 4, 5, 6]


def mm_fit_predict_lr_hgb(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray):
    sc = StandardScaler().fit(x_tr[:, MM_LR_COLS])
    xts, xvs = sc.transform(x_tr[:, MM_LR_COLS]), sc.transform(x_va[:, MM_LR_COLS])
    plr = LogisticRegression(
        C=0.12,
        fit_intercept=True,
        solver="newton-cholesky",
        max_iter=200,
        tol=1e-9,
    ).fit(xts, y_tr).predict_proba(xvs)[:, 1]
    hgb = HistGradientBoostingClassifier(
        max_iter=110,
        learning_rate=0.035,
        max_leaf_nodes=5,
        min_samples_leaf=50,
        l2_regularization=10.0,
        random_state=42,
    ).fit(x_tr, y_tr)
    phgb = 0.5 * (hgb.predict_proba(x_va)[:, 1] + (1.0 - hgb.predict_proba(-x_va)[:, 1]))
    return plr, phgb


def mm_run_ml_stage(d: dict):
    x_tr, y_tr, x_va, y_va = d["x_tr"], d["y_tr"], d["x_va"], d["y_va"]
    seed_p = LogisticRegression(
        C=1.0,
        fit_intercept=True,
        solver="newton-cholesky",
        max_iter=200,
        tol=1e-9,
    ).fit(x_tr[:, :1], y_tr).predict_proba(x_va[:, :1])[:, 1]
    lr_p, hgb_p = mm_fit_predict_lr_hgb(x_tr, y_tr, x_va)
    return (
        brier_np(y_va, seed_p),
        brier_np(y_va, lr_p),
        brier_np(y_va, hgb_p),
        seed_p,
        lr_p,
        hgb_p,
    )


def ad_fit_predict_ovr_lr(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray) -> np.ndarray:
    sc = StandardScaler().fit(x_tr)
    xts, xvs = sc.transform(x_tr), sc.transform(x_va)
    raw = np.zeros((len(x_va), 10), dtype=np.float64)
    for c in range(10):
        yc = (y_tr == c).astype(np.float64)
        raw[:, c] = LogisticRegression(
            C=0.20,
            fit_intercept=True,
            solver="newton-cholesky",
            max_iter=100,
            tol=1e-8,
        ).fit(xts, yc).predict_proba(xvs)[:, 1]
    row_sums = np.maximum(raw.sum(axis=1, keepdims=True), 1e-15)
    return raw / row_sums


def ad_loso6_hgb(tab_all: np.ndarray, labels: np.ndarray, spk_ids: np.ndarray):
    n = len(labels)
    oof_lr = np.zeros((n, 10), dtype=np.float64)
    oof_hgb = np.zeros((n, 10), dtype=np.float64)
    for spk in range(6):
        tr = np.where(spk_ids != spk)[0]
        va = np.where(spk_ids == spk)[0]
        oof_lr[va] = ad_fit_predict_ovr_lr(tab_all[tr], labels[tr], tab_all[va])
        oof_hgb[va] = HistGradientBoostingClassifier(
            max_iter=90,
            learning_rate=0.06,
            max_leaf_nodes=12,
            min_samples_leaf=15,
            l2_regularization=2.0,
            random_state=42,
        ).fit(tab_all[tr], labels[tr]).predict_proba(tab_all[va])
    lr_acc = float(np.mean(oof_lr.argmax(axis=1) == labels))
    hgb_acc = float(np.mean(oof_hgb.argmax(axis=1) == labels))
    return lr_acc, hgb_acc, oof_lr, oof_hgb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--audio-hgb-only", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir)
    out_path = Path(args.out)

    if args.audio_hgb_only:
        import json

        doc = json.loads(out_path.read_text(encoding="utf-8"))
        ad = np.load(cache_dir / "audio_fsdd.npz")
        tab_all, labels, spk_ids = ad["tab_all"], ad["labels"], ad["speaker_ids"]
        (lr_acc, hgb_acc, oof_lr, oof_hgb), st_hgb = bench_call(
            lambda: ad_loso6_hgb(tab_all, labels, spk_ids),
            args.warmup,
            args.samples,
            lambda r: r[0] + r[1],
        )
        # Compute 2-fold speaker-disjoint inner GroupKFold OvR-LR & HistGBDT probas for combine_report.py SimplexBlender
        from sklearn.model_selection import GroupKFold

        in_hgb_by_spk = {}
        for spk in range(6):
            tr = np.where(spk_ids != spk)[0]
            in_l = np.zeros((len(tr), 10), dtype=np.float64)
            in_h = np.zeros((len(tr), 10), dtype=np.float64)
            for itr, iva in GroupKFold(n_splits=2).split(tab_all[tr], labels[tr], spk_ids[tr]):
                in_l[iva] = ad_fit_predict_ovr_lr(tab_all[tr[itr]], labels[tr[itr]], tab_all[tr[iva]])
                in_h[iva] = HistGradientBoostingClassifier(
                    max_iter=90,
                    learning_rate=0.06,
                    max_leaf_nodes=12,
                    min_samples_leaf=15,
                    l2_regularization=2.0,
                    random_state=42,
                ).fit(tab_all[tr[itr]], labels[tr[itr]]).predict_proba(tab_all[tr[iva]])
            in_hgb_by_spk[f"in_lr_{spk}"] = in_l
            in_hgb_by_spk[f"in_hgb_{spk}"] = in_h
        np.savez(
            cache_dir / "audio_oof_hgb.npz",
            oof_lr=oof_lr,
            oof_hgb=oof_hgb,
            labels=labels,
            spk_ids=spk_ids,
            **in_hgb_by_spk,
        )
        doc["timings"].append({"case": "audio_fsdd", "stage": "loso6_hgb", **st_hgb})
        doc["metrics"].append({"case": "audio_fsdd", "metric": "lr_acc", "value": float(lr_acc)})
        doc["metrics"].append({"case": "audio_fsdd", "metric": "hgb_acc", "value": float(hgb_acc)})
        write_json(out_path, doc)
        return 0

    timings: list[dict] = []
    metrics: list[dict] = []

    print("[py:sklearn] house_prices...")
    hp_npz = np.load(cache_dir / "house_prices_folds.npz")
    y_hp = hp_npz["y_all"]
    (oof_r, oof_l, oof_e, oof_h), st_hp_lin = bench_call(
        lambda: hp_cv5_linear(hp_npz),
        args.warmup,
        args.samples,
        lambda r: rmse_np(y_hp, r[0]) + rmse_np(y_hp, r[3]),
    )
    oof_g, st_hp_gbr = bench_call(
        lambda: hp_cv5_gbr(hp_npz),
        args.warmup,
        args.samples,
        lambda g: rmse_np(y_hp, g),
    )
    # Leak-free inner-4-fold SimplexBlender per outer fold
    oof_hp_blend = np.zeros(len(y_hp), dtype=np.float64)
    for fi in range(5):
        xtr, ytr, xva = hp_npz[f"x_tr_{fi}"], hp_npz[f"y_tr_{fi}"], hp_npz[f"x_va_{fi}"]
        xtr_t, xva_t = hp_npz[f"x_tr_tree_{fi}"], hp_npz[f"x_va_tree_{fi}"]
        va = hp_npz[f"va_{fi}"]
        in_oof = np.zeros((len(ytr), 5), dtype=np.float64)
        for itr, iva in kfold_split(len(ytr), 4, True, 100 + fi):
            pr, pl, pe, ph = hp_fit_predict_linear_fold(xtr[itr], ytr[itr], xtr[iva])
            pg = hp_fit_predict_gbr_fold(xtr_t[itr], ytr[itr], xtr_t[iva])
            in_oof[iva] = np.column_stack([pr, pl, pe, ph, pg])
        w_hp = fit_simplex_scalar(in_oof, ytr, loss="mse")
        va_mat = np.column_stack([oof_r[va], oof_l[va], oof_e[va], oof_h[va], oof_g[va]])
        oof_hp_blend[va] = va_mat @ w_hp
    np.savez(cache_dir / "house_prices_oof_sk.npz", y_all=y_hp, blend=oof_hp_blend)
    timings.extend([
        {"case": "house_prices", "stage": "cv5_linear_stack", **st_hp_lin},
        {"case": "house_prices", "stage": "cv5_gbr", **st_hp_gbr},
    ])
    metrics.extend([
        {"case": "house_prices", "metric": "ridge_rmsle", "value": rmse_np(y_hp, oof_r)},
        {"case": "house_prices", "metric": "lasso_rmsle", "value": rmse_np(y_hp, oof_l)},
        {"case": "house_prices", "metric": "enet_rmsle", "value": rmse_np(y_hp, oof_e)},
        {"case": "house_prices", "metric": "huber_rmsle", "value": rmse_np(y_hp, oof_h)},
        {"case": "house_prices", "metric": "gbr_rmsle", "value": rmse_np(y_hp, oof_g)},
        {"case": "house_prices", "metric": "blend_rmsle", "value": rmse_np(y_hp, oof_hp_blend)},
    ])

    print("[py:sklearn] titanic...")
    ti_npz = np.load(cache_dir / "titanic_folds.npz")
    ty = ti_npz["y_all"]
    (oof_lr, oof_rf, oof_hgb), st_ti_cl = bench_call(
        lambda: ti_cv5_lr_rf_hgb(ti_npz),
        args.warmup,
        args.samples,
        lambda r: float(roc_auc_score(ty, r[0]) + roc_auc_score(ty, r[1]) + roc_auc_score(ty, r[2])),
    )
    oof_svm, st_ti_svm = bench_call(
        lambda: ti_cv5_svm(ti_npz),
        args.warmup,
        args.samples,
        lambda s: float(roc_auc_score(ty, s)),
    )
    ti_inner_save = {"y": ty, "lr": oof_lr, "svm": oof_svm, "rf": oof_rf, "hgb": oof_hgb}
    for fi in range(5):
        n_tr = len(ti_npz[f"y_tr_{fi}"])
        in_cl = np.zeros((n_tr, 4), dtype=np.float64)
        for kf in range(5):
            iva = ti_npz[f"in_iva_{fi}_{kf}"]
            ixtr, iytr, igtr, ixva = (
                ti_npz[f"in_x_tr_{fi}_{kf}"],
                ti_npz[f"in_y_tr_{fi}_{kf}"],
                ti_npz[f"in_g_tr_{fi}_{kf}"],
                ti_npz[f"in_x_va_{fi}_{kf}"],
            )
            ilr, irf, ihgb = ti_fit_predict_lr_rf_hgb(ixtr, iytr, ixva)
            isvm = ti_fit_predict_platt_svm(ixtr, iytr, igtr, ixva, fi * 10 + kf)
            in_cl[iva] = np.column_stack([ilr, isvm, irf, ihgb])
        ti_inner_save[f"in_cl_{fi}"] = in_cl
    np.savez(cache_dir / "titanic_oof_classical.npz", **ti_inner_save)
    timings.extend([
        {"case": "titanic", "stage": "cv5_lr_rf_hgb", **st_ti_cl},
        {"case": "titanic", "stage": "cv5_svm_rbf", **st_ti_svm},
    ])
    metrics.extend([
        {"case": "titanic", "metric": "lr_acc", "value": float(accuracy_score(ty, oof_lr >= 0.5))},
        {"case": "titanic", "metric": "lr_auc", "value": float(roc_auc_score(ty, oof_lr))},
        {"case": "titanic", "metric": "lr_logloss", "value": float(log_loss(ty, np.clip(oof_lr, 1e-12, 1 - 1e-12)))},
        {"case": "titanic", "metric": "lr_f1", "value": float(f1_score(ty, oof_lr >= 0.5))},
        {"case": "titanic", "metric": "svm_acc", "value": float(accuracy_score(ty, oof_svm >= 0.5))},
        {"case": "titanic", "metric": "svm_auc", "value": float(roc_auc_score(ty, oof_svm))},
        {"case": "titanic", "metric": "rf_acc", "value": float(accuracy_score(ty, oof_rf >= 0.5))},
        {"case": "titanic", "metric": "rf_auc", "value": float(roc_auc_score(ty, oof_rf))},
        {"case": "titanic", "metric": "hgb_acc", "value": float(accuracy_score(ty, oof_hgb >= 0.5))},
        {"case": "titanic", "metric": "hgb_auc", "value": float(roc_auc_score(ty, oof_hgb))},
    ])

    print("[py:sklearn] bike_sharing...")
    bk = np.load(cache_dir / "bike_sharing.npz")
    x_tr, x_va, yc, yr, cva = bk["x_tr"], bk["x_va"], bk["y_cas_tr"], bk["y_reg_tr"], bk["count_va"]
    rf_preds, st_bk_rf = bench_call(
        lambda: bk_fit_predict_rf(x_tr, yc, yr, x_va),
        args.warmup,
        args.samples,
        lambda p: rmsle_np(cva, p),
    )
    gbr_preds, st_bk_gbr = bench_call(
        lambda: bk_fit_predict_gbr(x_tr, yc, yr, x_va),
        args.warmup,
        args.samples,
        lambda p: rmsle_np(cva, p),
    )
    in_rf = bk_fit_predict_rf(bk["x_in_tr"], bk["y_cas_in_tr"], bk["y_reg_in_tr"], bk["x_in_va"])
    in_gbr = bk_fit_predict_gbr(bk["x_in_tr"], bk["y_cas_in_tr"], bk["y_reg_in_tr"], bk["x_in_va"])
    np.savez(
        cache_dir / "bike_preds_sk.npz",
        rf=rf_preds,
        gbr=gbr_preds,
        in_rf=in_rf,
        in_gbr=in_gbr,
        y_cnt_log_in_va=bk["y_cnt_log_in_va"],
        count_va=cva,
    )
    timings.extend([
        {"case": "bike_sharing", "stage": "rf_decomposed", **st_bk_rf},
        {"case": "bike_sharing", "stage": "gbr_decomposed", **st_bk_gbr},
    ])
    metrics.extend([
        {"case": "bike_sharing", "metric": "rf_rmsle", "value": rmsle_np(cva, rf_preds)},
        {"case": "bike_sharing", "metric": "gbr_rmsle", "value": rmsle_np(cva, gbr_preds)},
    ])

    print("[py:scipy+sklearn] march_mania...")
    mm_d, st_mm_fe = bench_call(lambda: mm_build_data(data_dir), args.warmup, args.samples, lambda d: d["quality_sum"])
    np.savez(cache_dir / "march_mania.npz", **mm_d)
    (seed_b, lr_b, hgb_b, seed_p, lr_p, hgb_p), st_mm_ml = bench_call(
        lambda: mm_run_ml_stage(mm_d),
        args.warmup,
        args.samples,
        lambda r: r[1] + r[2],
    )
    cal_lr_list, cal_hgb_list, cal_y_list = [], [], []
    for cs in (2015, 2016, 2017, 2018):
        clr, chgb = mm_fit_predict_lr_hgb(mm_d[f"cal_x_tr_{cs}"], mm_d[f"cal_y_tr_{cs}"], mm_d[f"cal_x_va_{cs}"])
        cal_lr_list.append(clr)
        cal_hgb_list.append(chgb)
        cal_y_list.append(mm_d[f"cal_y_va_{cs}"])
    np.savez(
        cache_dir / "march_mania_preds_sk.npz",
        seed=seed_p,
        lr=lr_p,
        hgb=hgb_p,
        cal_lr=np.concatenate(cal_lr_list),
        cal_hgb=np.concatenate(cal_hgb_list),
        cal_y=np.concatenate(cal_y_list),
        y_va=mm_d["y_va"],
    )
    timings.extend([
        {"case": "march_mania", "stage": "parse_elo_sparse_cg_fe", **st_mm_fe},
        {"case": "march_mania", "stage": "ml_lr_hgb", **st_mm_ml},
    ])
    metrics.extend([
        {"case": "march_mania", "metric": "train_rows", "value": float(mm_d["x_tr"].shape[0])},
        {"case": "march_mania", "metric": "val_rows", "value": float(mm_d["x_va"].shape[0])},
        {"case": "march_mania", "metric": "cols", "value": float(mm_d["x_tr"].shape[1])},
        {"case": "march_mania", "metric": "feature_sum", "value": float(mm_d["feature_sum"])},
        {"case": "march_mania", "metric": "quality_sum", "value": float(mm_d["quality_sum"])},
        {"case": "march_mania", "metric": "cg_iters_total", "value": float(mm_d["cg_iters_total"])},
        {"case": "march_mania", "metric": "seed_lr_brier", "value": float(seed_b)},
        {"case": "march_mania", "metric": "lr_brier", "value": float(lr_b)},
        {"case": "march_mania", "metric": "hgb_brier", "value": float(hgb_b)},
    ])

    write_json(out_path, {
        "schema": "bml.kaggle_bench.v1",
        "runtime": f"sklearn-{sklearn.__version__}+scipy-{scipy.__version__}",
        "timings": timings,
        "metrics": metrics,
        "meta": [],
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
