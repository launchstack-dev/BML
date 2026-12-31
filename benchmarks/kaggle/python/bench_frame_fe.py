#!/usr/bin/env python3
"""pandas 3.1.2 leak-free fold-isolated feature-engineering benchmarks + shared .npz cache."""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

from py_common import (
    bench_call,
    fnv1a_cat_f64,
    kfold_split,
    stratified_group_kfold_split,
    write_json,
)

QUAL_MAP = {"Ex": 5.0, "Gd": 4.0, "TA": 3.0, "Fa": 2.0, "Po": 1.0}
FUNC_MAP = {"Typ": 7.0, "Min1": 6.0, "Min2": 5.0, "Mod": 4.0, "Maj1": 3.0, "Maj2": 2.0, "Sev": 1.0, "Sal": 0.0}
BSFIN_MAP = {"GLQ": 6.0, "ALQ": 5.0, "BLQ": 4.0, "Rec": 3.0, "LwQ": 2.0, "Unf": 1.0}
SLOPE_MAP = {"Gtl": 3.0, "Mod": 2.0, "Sev": 1.0}
SHAPE_MAP = {"Reg": 4.0, "IR1": 3.0, "IR2": 2.0, "IR3": 1.0}
HP_CAT_NAMES = [
    "Neighborhood", "MSSubClass", "MSZoning", "BldgType", "HouseStyle",
    "SaleCondition", "SaleType", "Foundation", "GarageType", "LotConfig",
    "LandContour", "Condition1", "Exterior1st", "MasVnrType",
]


def hp_parse_raw(csv_path: Path):
    df = pd.read_csv(csv_path, keep_default_na=False)

    def num(c: str) -> np.ndarray:
        return pd.to_numeric(df[c], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

    def plog(v: np.ndarray) -> np.ndarray:
        return np.log1p(np.maximum(v, 0.0))

    sp = num("SalePrice")
    y_log = plog(sp)
    gr = num("GrLivArea")
    lf_raw = pd.to_numeric(df["LotFrontage"], errors="coerce").to_numpy(dtype=np.float64)

    lotarea = num("LotArea")
    oq, oc = num("OverallQual"), num("OverallCond")
    yb, yr = num("YearBuilt"), num("YearRemodAdd")
    mas = num("MasVnrArea")
    bf1, bf2, bu = num("BsmtFinSF1"), num("BsmtFinSF2"), num("BsmtUnfSF")
    tbsmt, f1, f2, lowq = num("TotalBsmtSF"), num("1stFlrSF"), num("2ndFlrSF"), num("LowQualFinSF")
    bfb, bhb, fb, hb = num("BsmtFullBath"), num("BsmtHalfBath"), num("FullBath"), num("HalfBath")
    bed, kit, totrms, fp = num("BedroomAbvGr"), num("KitchenAbvGr"), num("TotRmsAbvGrd"), num("Fireplaces")
    gcars, garea = num("GarageCars"), num("GarageArea")
    gyr_raw = pd.to_numeric(df["GarageYrBlt"], errors="coerce").to_numpy(dtype=np.float64)
    gyr = np.where(np.isnan(gyr_raw), yb, gyr_raw)
    wdeck, opor, epor = num("WoodDeckSF"), num("OpenPorchSF"), num("EnclosedPorch")
    por3, spor, pool = num("3SsnPorch"), num("ScreenPorch"), num("PoolArea")
    mo, ys = num("MoSold"), num("YrSold")

    total_sf = tbsmt + f1 + f2
    total_bath = fb + 0.5 * hb + bfb + 0.5 * bhb
    house_age = np.maximum(0.0, ys - yb)
    remod_age = np.maximum(0.0, ys - yr)
    garage_age = np.maximum(0.0, ys - gyr)
    total_porch = opor + epor + por3 + spor + wdeck

    exq = df["ExterQual"].str.strip().map(QUAL_MAP).fillna(0.0).to_numpy(dtype=np.float64)
    exc = df["ExterCond"].str.strip().map(QUAL_MAP).fillna(0.0).to_numpy(dtype=np.float64)
    bq = df["BsmtQual"].str.strip().map(QUAL_MAP).fillna(0.0).to_numpy(dtype=np.float64)
    bc = df["BsmtCond"].str.strip().map(QUAL_MAP).fillna(0.0).to_numpy(dtype=np.float64)
    hqc = df["HeatingQC"].str.strip().map(QUAL_MAP).fillna(0.0).to_numpy(dtype=np.float64)
    kq = df["KitchenQual"].str.strip().map(QUAL_MAP).fillna(0.0).to_numpy(dtype=np.float64)
    fpq = df["FireplaceQu"].str.strip().map(QUAL_MAP).fillna(0.0).to_numpy(dtype=np.float64)
    gq = df["GarageQual"].str.strip().map(QUAL_MAP).fillna(0.0).to_numpy(dtype=np.float64)
    gc = df["GarageCond"].str.strip().map(QUAL_MAP).fillna(0.0).to_numpy(dtype=np.float64)
    pqc = df["PoolQC"].str.strip().map(QUAL_MAP).fillna(0.0).to_numpy(dtype=np.float64)
    func = df["Functional"].str.strip().map(FUNC_MAP).fillna(7.0).to_numpy(dtype=np.float64)
    bfin1 = df["BsmtFinType1"].str.strip().map(BSFIN_MAP).fillna(0.0).to_numpy(dtype=np.float64)
    bfin2 = df["BsmtFinType2"].str.strip().map(BSFIN_MAP).fillna(0.0).to_numpy(dtype=np.float64)
    slope = df["LandSlope"].str.strip().map(SLOPE_MAP).fillna(3.0).to_numpy(dtype=np.float64)
    lshape = df["LotShape"].str.strip().map(SHAPE_MAP).fillna(4.0).to_numpy(dtype=np.float64)
    air = (df["CentralAir"].str.strip() == "Y").astype(np.float64).to_numpy()
    pav = df["PavedDrive"].str.strip().map({"Y": 2.0, "P": 1.0}).fillna(0.0).to_numpy(dtype=np.float64)
    gfin = df["GarageFinish"].str.strip().map({"Fin": 3.0, "RFn": 2.0, "Unf": 1.0}).fillna(0.0).to_numpy(dtype=np.float64)
    bexp = df["BsmtExposure"].str.strip().map({"Gd": 4.0, "Av": 3.0, "Mn": 2.0, "No": 1.0}).fillna(0.0).to_numpy(dtype=np.float64)
    qual_sum = exq + bq + hqc + kq + fpq + gq

    base_num = np.column_stack([
        plog(lotarea), oq, oc, oq * oc, yb, yr, plog(mas),
        plog(bf1), plog(bf2), plog(bu), plog(tbsmt), plog(f1), plog(f2), plog(lowq), plog(gr),
        bfb, bhb, fb, hb, bed, kit, totrms, fp, gcars, plog(garea),
        plog(wdeck), plog(opor), plog(epor), plog(por3), plog(spor), plog(pool), mo, ys,
        plog(total_sf), total_bath, house_age, remod_age, garage_age, plog(total_porch),
        plog(oq * total_sf), total_bath * oq,
        (yr != yb).astype(np.float64), (pool > 0.0).astype(np.float64), (f2 > 0.0).astype(np.float64),
        (garea > 0.0).astype(np.float64), (tbsmt > 0.0).astype(np.float64), (fp > 0.0).astype(np.float64),
        exq, exc, bq, bc, hqc, kq, fpq, gq, gc, pqc, func, bfin1, bfin2, slope, lshape,
        air, pav, gfin, bexp, qual_sum,
    ])
    cat_mat = np.column_stack([
        np.array([fnv1a_cat_f64(v) for v in df[cn].astype(str)], dtype=np.float64)
        for cn in HP_CAT_NAMES
    ])
    return gr, sp, y_log, lf_raw, base_num, cat_mat


def hp_prepare_fold(gr, sp, y_log, lf_raw, base_num, cat_mat, tr_idx: np.ndarray, va_idx: np.ndarray):
    # Filter GrLivArea > 4000 & SalePrice < 300000 strictly on training fold!
    tr = tr_idx[~((gr[tr_idx] > 4000.0) & (sp[tr_idx] < 300000.0))]
    y_tr = y_log[tr]

    # Vectorized pandas groupby().transform("median") on training fold for Neighborhood LotFrontage
    tr_df = pd.DataFrame({"nb": cat_mat[tr, 0], "lf": lf_raw[tr]})
    g_med = float(tr_df["lf"].median())
    nb_med_map = tr_df.groupby("nb")["lf"].median()
    lf_tr = tr_df["lf"].fillna(tr_df["nb"].map(nb_med_map)).fillna(g_med).to_numpy(dtype=np.float64)
    va_nb_s = pd.Series(cat_mat[va_idx, 0])
    lf_va = pd.Series(lf_raw[va_idx]).fillna(va_nb_s.map(nb_med_map)).fillna(g_med).to_numpy(dtype=np.float64)

    # Inner-5-fold OOF smoothed TargetEncoder (smooth = 10.0)
    te_cols = [0, 1, 12, 5]
    te_tr = np.zeros((len(tr), len(te_cols)), dtype=np.float64)
    te_va = np.zeros((len(va_idx), len(te_cols)), dtype=np.float64)
    gm_full = float(y_tr.mean())
    in_folds = kfold_split(len(tr), 5, True, 42)
    for ci, cj in enumerate(te_cols):
        for itr, iva in in_folds:
            gm = float(y_tr[itr].mean())
            cit = cat_mat[tr[itr], cj]
            s_y = pd.Series(y_tr[itr]).groupby(cit).agg(["count", "mean"])
            enc_map = ((s_y["count"] * s_y["mean"] + 10.0 * gm) / (s_y["count"] + 10.0)).to_dict()
            te_tr[iva, ci] = [enc_map.get(u, gm) for u in cat_mat[tr[iva], cj]]
        cf = cat_mat[tr, cj]
        s_yf = pd.Series(y_tr).groupby(cf).agg(["count", "mean"])
        enc_f = ((s_yf["count"] * s_yf["mean"] + 10.0 * gm_full) / (s_yf["count"] + 10.0)).to_dict()
        te_va[:, ci] = [enc_f.get(u, gm_full) for u in cat_mat[va_idx, cj]]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(cat_mat[tr])
        ohe_tr, ohe_va = ohe.transform(cat_mat[tr]), ohe.transform(cat_mat[va_idx])
        ord_e = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1).fit(cat_mat[tr])
        ord_tr, ord_va = ord_e.transform(cat_mat[tr]), ord_e.transform(cat_mat[va_idx])

    num_tr = np.column_stack([base_num[tr], np.log1p(np.maximum(lf_tr, 0.0)), te_tr])
    num_va = np.column_stack([base_num[va_idx], np.log1p(np.maximum(lf_va, 0.0)), te_va])

    rsc = RobustScaler().fit(num_tr)
    xtr_r = np.column_stack([rsc.transform(num_tr), ohe_tr])
    xva_r = np.column_stack([rsc.transform(num_va), ohe_va])
    ssc = StandardScaler().fit(xtr_r)
    x_tr, x_va = ssc.transform(xtr_r), ssc.transform(xva_r)

    x_tr_tree = np.column_stack([num_tr, ord_tr])
    x_va_tree = np.column_stack([num_va, ord_va])
    fsum = float(x_tr.sum() + y_tr.sum())
    return x_tr, y_tr, x_va, x_tr_tree, x_va_tree, fsum


def _ti_title_code(name: str) -> int:
    c = name.find(",")
    d = name.find(".", c + 1) if c != -1 else -1
    t = name[c + 1 : d].strip() if (c != -1 and d != -1) else ""
    if t == "Mr":
        return 0
    if t in ("Mrs", "Mme", "Lady", "the Countess", "Dona"):
        return 1
    if t in ("Miss", "Mlle", "Ms"):
        return 2
    if t == "Master":
        return 3
    if t == "Rev":
        return 4
    return 5


def _ti_deck_code(cab: str) -> int:
    s = cab.strip()
    if not s:
        return 4
    c = s[0]
    if c in ("A", "B", "C"):
        return 0
    if c in ("D", "E"):
        return 1
    if c in ("F", "G"):
        return 2
    return 3


def _ti_ticket_block(t: str) -> str:
    s = t.strip().replace(".", "").replace("/", "").upper()
    parts = s.split()
    if len(parts) > 1 and parts[0]:
        return f"P_{parts[0][:2]}"
    last = parts[-1] if parts else ""
    if last.isdigit():
        if len(last) >= 4:
            return f"N{len(last)}_{last[:2]}"
        return f"S_{last[:1]}"
    return "OTHER"


def ti_parse_raw(csv_path: Path):
    df = pd.read_csv(csv_path, keep_default_na=False)
    y = pd.to_numeric(df["Survived"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    pclass = pd.to_numeric(df["Pclass"], errors="coerce").fillna(3.0).to_numpy(dtype=np.float64)
    sex = (df["Sex"].str.strip() == "female").astype(np.float64).to_numpy()
    age_raw = pd.to_numeric(df["Age"], errors="coerce").to_numpy(dtype=np.float64)
    sibsp = pd.to_numeric(df["SibSp"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    parch = pd.to_numeric(df["Parch"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    fare_num = pd.to_numeric(df["Fare"], errors="coerce").to_numpy(dtype=np.float64)
    fare_raw = np.where((~np.isnan(fare_num)) & (fare_num > 0.0), fare_num, np.nan)
    title = np.array([_ti_title_code(nm) for nm in df["Name"].astype(str)], dtype=np.int64)
    cab_s = df["Cabin"].astype(str).str.strip()
    deck = np.array([_ti_deck_code(c) for c in cab_s], dtype=np.int64)
    has_cab = (cab_s != "").astype(np.float64).to_numpy()
    emb = df["Embarked"].astype(str).str.strip().to_numpy()
    tickets = df["Ticket"].astype(str).str.strip().tolist()
    u_tickets = sorted(set(tickets))
    t_map = {t: float(i) for i, t in enumerate(u_tickets)}
    groups = np.array([t_map[t] for t in tickets], dtype=np.float64)
    tblock_h = np.array([fnv1a_cat_f64(_ti_ticket_block(t)) for t in tickets], dtype=np.float64)
    return y, pclass, sex, age_raw, sibsp, parch, fare_raw, title, deck, has_cab, emb, tickets, groups, tblock_h


def ti_groups_for_indices(tickets: list[str], idxs: np.ndarray) -> np.ndarray:
    sub = [tickets[int(i)] for i in idxs]
    uniq = sorted(set(sub))
    mp = {t: float(i) for i, t in enumerate(uniq)}
    return np.array([mp[t] for t in sub], dtype=np.float64)


def ti_prepare_fold(raw_tuple, tr_idx: np.ndarray, va_idx: np.ndarray):
    y, pclass, sex, age_raw, sibsp, parch, fare_raw, title, deck, has_cab, emb, tickets, _, tblock_h = raw_tuple
    y_tr = y[tr_idx]
    g_tr = ti_groups_for_indices(tickets, tr_idx)

    # Vectorized groupby().transform("median") on training fold (removes row-loop handicap!)
    gk_all = sex * 3.0 + (pclass - 1.0)
    tr_age_df = pd.DataFrame({"gk": gk_all[tr_idx], "age": age_raw[tr_idx]})
    age_global = float(tr_age_df["age"].median())
    age_tr_imp = tr_age_df["age"].fillna(tr_age_df.groupby("gk")["age"].transform("median")).fillna(age_global).to_numpy(dtype=np.float64)
    gk_med_map = tr_age_df.groupby("gk")["age"].median()
    age_va_imp = pd.Series(age_raw[va_idx]).fillna(pd.Series(gk_all[va_idx]).map(gk_med_map)).fillna(age_global).to_numpy(dtype=np.float64)

    m_obs = age_raw[tr_idx][(title[tr_idx] == 3) & (~np.isnan(age_raw[tr_idx]))]
    master_med = float(np.median(m_obs)) if len(m_obs) > 0 else 4.5

    solo_mask = (sibsp[tr_idx] == 0.0) & (parch[tr_idx] == 0.0) & (~np.isnan(fare_raw[tr_idx]))
    solo_defaults = {1.0: 30.0, 2.0: 13.0, 3.0: 7.85}
    solo_meds = {}
    for pc_v in (1.0, 2.0, 3.0):
        obs = fare_raw[tr_idx][solo_mask & (pclass[tr_idx] == pc_v)]
        solo_meds[pc_v] = float(np.median(obs)) if len(obs) > 0 else solo_defaults[pc_v]

    emb_tr = emb[tr_idx]
    ec_s = int(np.sum(emb_tr == "S"))
    ec_c = int(np.sum(emb_tr == "C"))
    ec_q = int(np.sum(emb_tr == "Q"))
    emb_mode = "C" if (ec_c > ec_s and ec_c >= ec_q) else ("Q" if ec_q > ec_s else "S")

    # Fold-isolated FrequencyEncoder on TicketBlock
    tb_ser_tr = pd.Series(tblock_h[tr_idx])
    freq_map = (tb_ser_tr.value_counts() / float(len(tr_idx))).to_dict()
    freq_tr = tb_ser_tr.map(freq_map).fillna(0.0).to_numpy(dtype=np.float64)
    freq_va = pd.Series(tblock_h[va_idx]).map(freq_map).fillna(0.0).to_numpy(dtype=np.float64)

    # Fold-isolated inner-5-fold KFold OOF TargetEncoder (smooth = 8.0, matching bml.ml.TargetEncoder)
    tp_all = title.astype(np.float64) * 4.0 + pclass
    te_cols_all = [tblock_h, tp_all]
    te_tr = np.zeros((len(tr_idx), 2), dtype=np.float64)
    te_va = np.zeros((len(va_idx), 2), dtype=np.float64)
    gm_full = float(y_tr.mean())
    in_kf = kfold_split(len(tr_idx), 5, True, 42)
    for ci, col_arr in enumerate(te_cols_all):
        for itr, iva in in_kf:
            gm = float(y_tr[itr].mean())
            cit = col_arr[tr_idx[itr]]
            agg = pd.Series(y_tr[itr]).groupby(cit).agg(["count", "mean"])
            mp = ((agg["count"] * agg["mean"] + 8.0 * gm) / (agg["count"] + 8.0)).to_dict()
            te_tr[iva, ci] = [mp.get(u, gm) for u in col_arr[tr_idx[iva]]]
        cf = col_arr[tr_idx]
        agg_f = pd.Series(y_tr).groupby(cf).agg(["count", "mean"])
        mp_f = ((agg_f["count"] * agg_f["mean"] + 8.0 * gm_full) / (agg_f["count"] + 8.0)).to_dict()
        te_va[:, ci] = [mp_f.get(u, gm_full) for u in col_arr[va_idx]]

    def assemble(idxs: np.ndarray, age_imp: np.ndarray, freq_v: np.ndarray, te_b: np.ndarray) -> np.ndarray:
        sx = sex[idxs]
        pc = pclass[idxs]
        age_miss = np.isnan(age_raw[idxs]).astype(np.float64)
        age = np.where((age_miss > 0.5) & (title[idxs] == 3), master_med, age_imp)
        solo_ref = np.where(pc == 1.0, solo_meds[1.0], np.where(pc == 2.0, solo_meds[2.0], solo_meds[3.0]))
        fv = np.where(np.isnan(fare_raw[idxs]), solo_ref, fare_raw[idxs])
        fam = sibsp[idxs] + parch[idxs] + 1.0
        est_party = np.maximum(fam, np.minimum(8.0, np.round(fv / np.maximum(solo_ref, 1.0))))
        fpp = fv / est_party
        em = np.where(emb[idxs] == "", emb_mode, emb[idxs])
        pc1 = (pc == 1.0).astype(np.float64)
        pc2 = (pc == 2.0).astype(np.float64)
        pc3 = (pc == 3.0).astype(np.float64)
        lfam = ((fam >= 5.0) | (est_party >= 5.0)).astype(np.float64)
        sfam = ((fam >= 2.0) & (fam <= 4.0) & (est_party <= 4.0)).astype(np.float64)
        dk = deck[idxs]
        tt = title[idxs]
        hc = has_cab[idxs]
        return np.column_stack([
            sx, pc - 2.0, pc1, pc2, pc3,
            sx * (pc1 + pc2), sx * pc3 * (1.0 - lfam), sx * pc3 * lfam,
            age / 50.0, age_miss, (age < 10.0).astype(np.float64),
            (1.0 - sx) * (age < 14.0).astype(np.float64) * (1.0 - lfam),
            fam / 5.0, (fam == 1.0).astype(np.float64), sfam, lfam,
            est_party / 5.0, freq_v,
            np.log1p(fpp) / 4.0, np.log1p(fv) / 5.0,
            hc, (1.0 - sx) * pc1 * hc,
            (dk == 0).astype(np.float64), (dk == 1).astype(np.float64), (dk == 2).astype(np.float64),
            (em == "S").astype(np.float64), (em == "C").astype(np.float64),
            (tt == 0).astype(np.float64), (tt == 1).astype(np.float64), (tt == 2).astype(np.float64),
            (tt == 3).astype(np.float64), (tt == 4).astype(np.float64),
            te_b[:, 0], te_b[:, 1],
        ])

    x_tr = assemble(tr_idx, age_tr_imp, freq_tr, te_tr)
    x_va = assemble(va_idx, age_va_imp, freq_va, te_va)
    fsum = float(x_tr.sum() + y_tr.sum())
    return x_tr, y_tr, g_tr, x_va, fsum


def fe_bike_sharing(csv_path: Path):
    df = pd.read_csv(csv_path)
    dt = pd.to_datetime(df["datetime"])
    yr = dt.dt.year.to_numpy(dtype=np.float64)
    mo = dt.dt.month.to_numpy(dtype=np.float64)
    dy = dt.dt.day.to_numpy(dtype=np.float64)
    hr = dt.dt.hour.to_numpy(dtype=np.float64)
    dow = dt.dt.dayofweek.to_numpy(dtype=np.float64)
    work = df["workingday"].to_numpy(dtype=np.float64)
    hol = df["holiday"].to_numpy(dtype=np.float64)
    temp = df["temp"].to_numpy(dtype=np.float64)
    atemp = df["atemp"].to_numpy(dtype=np.float64)
    hum = df["humidity"].to_numpy(dtype=np.float64)
    wind = df["windspeed"].to_numpy(dtype=np.float64)
    season = df["season"].to_numpy(dtype=np.int64)
    weather = np.clip(df["weather"].to_numpy(dtype=np.int64), 1, 3)
    weekend = ((work < 0.5) & (hol < 0.5)).astype(np.float64)

    two_pi = 2.0 * np.pi
    h1 = two_pi * hr / 24.0
    h2 = 2.0 * h1
    m1 = two_pi * mo / 12.0
    d1 = two_pi * dow / 7.0
    yr_f = yr - 2011.0

    X_ols = np.column_stack([
        yr_f, mo, dy, hr, dow,
        work, hol, temp, atemp, hum, wind,
        temp * hum, temp * wind,
        np.sin(h1), np.cos(h1), np.sin(h2), np.cos(h2), np.sin(m1), np.cos(m1),
        (season == 1).astype(np.float64), (season == 2).astype(np.float64), (season == 3).astype(np.float64),
        (weather == 1).astype(np.float64), (weather == 2).astype(np.float64),
    ])

    full_cols = [
        yr_f, mo, dy, hr, dow, work, hol, weekend,
        temp, atemp, hum, wind, temp * hum, temp * wind, temp - atemp,
        np.sin(h1), np.cos(h1), np.sin(h2), np.cos(h2),
        np.sin(m1), np.cos(m1), np.sin(d1), np.cos(d1),
        hr * work,
    ]
    for h in range(24):
        hv = (hr == float(h)).astype(np.float64)
        full_cols.append(hv)
        full_cols.append(hv * work)
    for d in range(7):
        full_cols.append((dow == float(d)).astype(np.float64))
    for s in (1, 2, 3, 4):
        full_cols.append((season == s).astype(np.float64))
    for w in (1, 2, 3):
        full_cols.append((weather == w).astype(np.float64))
    X_full = np.column_stack(full_cols)

    tr_mask = (yr == 2011.0) | ((yr == 2012.0) & (mo <= 9.0))
    va_mask = ~tr_mask
    in_tr_mask = (yr == 2011.0) | ((yr == 2012.0) & (mo <= 6.0))
    in_va_mask = (yr == 2012.0) & (mo >= 7.0) & (mo <= 9.0)

    yc_all = np.log1p(np.maximum(df["casual"].to_numpy(dtype=np.float64), 0.0))
    yr_all = np.log1p(np.maximum(df["registered"].to_numpy(dtype=np.float64), 0.0))
    cnt_all = df["count"].to_numpy(dtype=np.float64)
    fsum = float(X_full[tr_mask].sum())

    return {
        "x_tr": X_full[tr_mask],
        "x_tr_ols": X_ols[tr_mask],
        "x_va": X_full[va_mask],
        "x_va_ols": X_ols[va_mask],
        "y_cas_tr": yc_all[tr_mask],
        "y_reg_tr": yr_all[tr_mask],
        "x_in_tr": X_full[in_tr_mask],
        "x_in_tr_ols": X_ols[in_tr_mask],
        "x_in_va": X_full[in_va_mask],
        "x_in_va_ols": X_ols[in_va_mask],
        "y_cas_in_tr": yc_all[in_tr_mask],
        "y_reg_in_tr": yr_all[in_tr_mask],
        "y_cnt_log_in_va": np.log1p(np.maximum(cnt_all[in_va_mask], 0.0)),
        "count_va": cnt_all[va_mask],
        "feature_sum": fsum,
    }


def parse_digits_stratified_6000(csv_path: Path):
    """Select deterministic stratified 5,000 train (500/digit) / 1,000 val (100/digit) from 42k train.csv."""
    df = pd.read_csv(csv_path)
    labels_all = df.iloc[:, 0].to_numpy(dtype=np.int64)
    pixels_all = (df.iloc[:, 1:].to_numpy(dtype=np.float64) / 255.0).reshape(-1, 1, 28, 28)

    per_digit_idx = [np.where(labels_all == d)[0][:600] for d in range(10)]
    tr_order = [int(per_digit_idx[d][s]) for s in range(500) for d in range(10)]
    va_order = [int(per_digit_idx[d][s]) for s in range(500, 600) for d in range(10)]
    tr_arr = np.array(tr_order, dtype=np.int64)
    va_arr = np.array(va_order, dtype=np.int64)
    return pixels_all[tr_arr], labels_all[tr_arr], pixels_all[va_arr], labels_all[va_arr]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--samples", type=int, default=5)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    timings: list[dict] = []
    metrics: list[dict] = []

    print("[py:frame] house_prices...")
    hp_csv = data_dir / "house-prices" / "train.csv"
    hp_folds = kfold_split(1460, 5, True, 42)

    def run_hp_f0():
        gr, sp, y_log, lf_raw, base_num, cat_mat = hp_parse_raw(hp_csv)
        return hp_prepare_fold(gr, sp, y_log, lf_raw, base_num, cat_mat, hp_folds[0][0], hp_folds[0][1])

    hp_f0, st_hp = bench_call(run_hp_f0, args.warmup, args.samples, lambda r: r[5])
    gr, sp, y_hp, lf_raw, base_num, cat_mat = hp_parse_raw(hp_csv)
    hp_cache = {"y_all": y_hp}
    for fi, (tr, va) in enumerate(hp_folds):
        xtr, ytr, xva, xtr_t, xva_t, _ = hp_prepare_fold(gr, sp, y_hp, lf_raw, base_num, cat_mat, tr, va)
        hp_cache[f"tr_{fi}"] = tr
        hp_cache[f"va_{fi}"] = va
        hp_cache[f"x_tr_{fi}"] = xtr
        hp_cache[f"y_tr_{fi}"] = ytr
        hp_cache[f"x_va_{fi}"] = xva
        hp_cache[f"x_tr_tree_{fi}"] = xtr_t
        hp_cache[f"x_va_tree_{fi}"] = xva_t
    np.savez(cache_dir / "house_prices_folds.npz", **hp_cache)
    timings.append({"case": "house_prices", "stage": "parse_and_fe", **st_hp})
    metrics.extend([
        {"case": "house_prices", "metric": "rows", "value": float(len(y_hp))},
        {"case": "house_prices", "metric": "cols", "value": float(hp_f0[0].shape[1])},
        {"case": "house_prices", "metric": "feature_sum", "value": float(hp_f0[5])},
    ])

    print("[py:frame] titanic...")
    ti_csv = data_dir / "titanic" / "train.csv"
    ti_raw_init = ti_parse_raw(ti_csv)
    ti_folds = stratified_group_kfold_split(ti_raw_init[0], ti_raw_init[12], 5, True, 11)

    def run_ti_f0():
        rt = ti_parse_raw(ti_csv)
        return ti_prepare_fold(rt, ti_folds[0][0], ti_folds[0][1])

    ti_f0, st_ti = bench_call(run_ti_f0, args.warmup, args.samples, lambda r: r[4])
    ti_cache: dict[str, np.ndarray] = {"y_all": ti_raw_init[0], "groups_all": ti_raw_init[12]}
    for fi, (tr, va) in enumerate(ti_folds):
        xtr, ytr, gtr, xva, _ = ti_prepare_fold(ti_raw_init, tr, va)
        ti_cache[f"tr_{fi}"] = tr
        ti_cache[f"va_{fi}"] = va
        ti_cache[f"x_tr_{fi}"] = xtr
        ti_cache[f"y_tr_{fi}"] = ytr
        ti_cache[f"g_tr_{fi}"] = gtr
        ti_cache[f"x_va_{fi}"] = xva
        in_folds = stratified_group_kfold_split(ytr, gtr, 5, True, 200 + fi)
        for kf, (itr, iva) in enumerate(in_folds):
            ixtr, iytr, igtr, ixva, _ = ti_prepare_fold(ti_raw_init, tr[itr], tr[iva])
            ti_cache[f"in_itr_{fi}_{kf}"] = itr
            ti_cache[f"in_iva_{fi}_{kf}"] = iva
            ti_cache[f"in_x_tr_{fi}_{kf}"] = ixtr
            ti_cache[f"in_y_tr_{fi}_{kf}"] = iytr
            ti_cache[f"in_g_tr_{fi}_{kf}"] = igtr
            ti_cache[f"in_x_va_{fi}_{kf}"] = ixva
    np.savez(cache_dir / "titanic_folds.npz", **ti_cache)
    timings.append({"case": "titanic", "stage": "parse_and_fe", **st_ti})
    metrics.extend([
        {"case": "titanic", "metric": "rows", "value": float(len(ti_raw_init[0]))},
        {"case": "titanic", "metric": "cols", "value": float(ti_f0[0].shape[1])},
        {"case": "titanic", "metric": "feature_sum", "value": float(ti_f0[4])},
    ])

    print("[py:frame] bike_sharing...")
    bk_csv = data_dir / "bike-sharing" / "train.csv"
    bk_d, st_bk = bench_call(lambda: fe_bike_sharing(bk_csv), args.warmup, args.samples, lambda d: d["feature_sum"])
    np.savez(cache_dir / "bike_sharing.npz", **bk_d)
    timings.append({"case": "bike_sharing", "stage": "parse_and_fe", **st_bk})
    metrics.extend([
        {"case": "bike_sharing", "metric": "train_rows", "value": float(bk_d["x_tr"].shape[0])},
        {"case": "bike_sharing", "metric": "val_rows", "value": float(bk_d["x_va"].shape[0])},
        {"case": "bike_sharing", "metric": "cols", "value": float(bk_d["x_tr"].shape[1])},
        {"case": "bike_sharing", "metric": "feature_sum", "value": float(bk_d["feature_sum"])},
    ])

    print("[py:frame] vision_digits CSV parse (stratified 5000/1000 from 42000)...")
    dg_csv = data_dir / "digit-recognizer" / "train.csv"
    (x_dg_tr, y_dg_tr, x_dg_va, y_dg_va), st_dg = bench_call(
        lambda: parse_digits_stratified_6000(dg_csv),
        args.warmup,
        args.samples,
        lambda r: float(r[0][0].sum() + r[2][0].sum()),
    )
    np.savez(cache_dir / "vision_digits.npz", x_tr=x_dg_tr, y_tr=y_dg_tr, x_va=x_dg_va, y_va=y_dg_va)
    timings.append({"case": "vision_digits", "stage": "parse_csv_only", **st_dg})
    metrics.extend([
        {"case": "vision_digits", "metric": "train_rows", "value": float(len(y_dg_tr))},
        {"case": "vision_digits", "metric": "val_rows", "value": float(len(y_dg_va))},
    ])

    write_json(Path(args.out), {
        "schema": "bml.kaggle_bench.v1",
        "runtime": f"pandas-{pd.__version__}",
        "timings": timings,
        "metrics": metrics,
        "meta": [],
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
