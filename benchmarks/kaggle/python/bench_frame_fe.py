#!/usr/bin/env python3
"""pandas 3.1.2 feature-engineering benchmarks + shared .npz cache."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from py_common import bench_call, write_json

HP_NB = [
    "Blmngtn", "Blueste", "BrDale", "BrkSide", "ClearCr",
    "CollgCr", "Crawfor", "Edwards", "Gilbert", "IDOTRR",
    "MeadowV", "Mitchel", "NAmes", "NPkVill", "NWAmes",
    "NoRidge", "NridgHt", "OldTown", "SWISU", "Sawyer",
    "SawyerW", "Somerst", "StoneBr", "Timber", "Veenker",
]
HP_ZONING = ["C (all)", "FV", "RH", "RL", "RM"]
HP_BLDG = ["1Fam", "2fmCon", "Duplex", "Twnhs", "TwnhsE"]
HP_STYLE = ["1.5Fin", "1.5Unf", "1Story", "2.5Fin", "2.5Unf", "2Story", "SFoyer", "SLvl"]
HP_SALE = ["Abnorml", "AdjLand", "Alloca", "Family", "Normal", "Partial"]
HP_FOUND = ["BrkTil", "CBlock", "PConc", "Slab", "Stone", "Wood"]
HP_GARAGE = ["2Types", "Attchd", "Basment", "BuiltIn", "CarPort", "Detchd", "NA"]

QUAL_MAP = {"Ex": 5.0, "Gd": 4.0, "TA": 3.0, "Fa": 2.0, "Po": 1.0}
AIR_MAP = {"Y": 1.0}
PAV_MAP = {"Y": 2.0, "P": 1.0}
GFIN_MAP = {"Fin": 3.0, "RFn": 2.0, "Unf": 1.0}
BEXP_MAP = {"Gd": 4.0, "Av": 3.0, "Mn": 2.0, "No": 1.0}


def fe_house_prices(csv_text_path: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_text_path, keep_default_na=False)
    gr = pd.to_numeric(df["GrLivArea"], errors="coerce").fillna(0.0)
    sp = pd.to_numeric(df["SalePrice"], errors="coerce").fillna(0.0)
    df = df.loc[~((gr > 4000.0) & (sp < 300000.0))].reset_index(drop=True)

    def num(col: str) -> np.ndarray:
        return pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

    def pos_log1p(v: np.ndarray) -> np.ndarray:
        return np.log1p(np.maximum(v, 0.0))

    lf_raw = pd.to_numeric(df["LotFrontage"], errors="coerce")
    nb_med = lf_raw.groupby(df["Neighborhood"]).median()
    lf_global = float(lf_raw.median())
    lf = lf_raw.fillna(df["Neighborhood"].map(nb_med)).fillna(lf_global).to_numpy(dtype=np.float64)

    mssub = num("MSSubClass")
    lotarea = num("LotArea")
    oq = num("OverallQual")
    oc = num("OverallCond")
    yb = num("YearBuilt")
    yr = num("YearRemodAdd")
    mas = num("MasVnrArea")
    bf1 = num("BsmtFinSF1")
    bf2 = num("BsmtFinSF2")
    bu = num("BsmtUnfSF")
    tbsmt = num("TotalBsmtSF")
    f1 = num("1stFlrSF")
    f2 = num("2ndFlrSF")
    gr_v = num("GrLivArea")
    bfb = num("BsmtFullBath")
    bhb = num("BsmtHalfBath")
    fb = num("FullBath")
    hb = num("HalfBath")
    bed = num("BedroomAbvGr")
    kit = num("KitchenAbvGr")
    totrms = num("TotRmsAbvGrd")
    fp = num("Fireplaces")
    gcars = num("GarageCars")
    garea = num("GarageArea")
    wdeck = num("WoodDeckSF")
    opor = num("OpenPorchSF")
    epor = num("EnclosedPorch")
    por3 = num("3SsnPorch")
    spor = num("ScreenPorch")
    pool = num("PoolArea")
    mo = num("MoSold")
    ys = num("YrSold")

    total_sf = tbsmt + f1 + f2
    total_bath = fb + 0.5 * hb + bfb + 0.5 * bhb
    house_age = ys - yb
    remod_age = ys - yr
    total_porch = opor + epor + por3 + spor + wdeck
    qual_x_sf = oq * total_sf

    cols: list[np.ndarray] = [
        pos_log1p(mssub), pos_log1p(lotarea), oq, oc, yb, yr,
        pos_log1p(mas), pos_log1p(bf1), pos_log1p(bf2), pos_log1p(bu),
        pos_log1p(tbsmt), pos_log1p(f1), pos_log1p(f2), pos_log1p(gr_v),
        bfb, bhb, fb, hb, bed, kit, totrms, fp, gcars,
        pos_log1p(garea), pos_log1p(wdeck), pos_log1p(opor),
        pos_log1p(epor), pos_log1p(por3), pos_log1p(spor), pos_log1p(pool),
        mo, ys, pos_log1p(lf),
        pos_log1p(total_sf), total_bath, house_age, remod_age,
        pos_log1p(total_porch), pos_log1p(qual_x_sf),
        (pool > 0.0).astype(np.float64),
        (f2 > 0.0).astype(np.float64),
        (garea > 0.0).astype(np.float64),
        (tbsmt > 0.0).astype(np.float64),
        (fp > 0.0).astype(np.float64),
    ]

    for c in ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
              "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC"]:
        cols.append(df[c].str.strip().map(QUAL_MAP).fillna(0.0).to_numpy(dtype=np.float64))
    cols.append(df["CentralAir"].str.strip().map(AIR_MAP).fillna(0.0).to_numpy(dtype=np.float64))
    cols.append(df["PavedDrive"].str.strip().map(PAV_MAP).fillna(0.0).to_numpy(dtype=np.float64))
    cols.append(df["GarageFinish"].str.strip().map(GFIN_MAP).fillna(0.0).to_numpy(dtype=np.float64))
    cols.append(df["BsmtExposure"].str.strip().map(BEXP_MAP).fillna(0.0).to_numpy(dtype=np.float64))

    for col_name, vocab in [
        ("Neighborhood", HP_NB),
        ("MSZoning", HP_ZONING),
        ("BldgType", HP_BLDG),
        ("HouseStyle", HP_STYLE),
        ("SaleCondition", HP_SALE),
        ("Foundation", HP_FOUND),
        ("GarageType", HP_GARAGE),
    ]:
        ser = df[col_name].str.strip()
        for tok in vocab:
            cols.append((ser == tok).astype(np.float64).to_numpy())

    X = np.column_stack(cols)
    y = np.log1p(pd.to_numeric(df["SalePrice"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64))
    return X, y


def _title_code(name: str) -> int:
    comma = name.find(",")
    if comma == -1:
        return 4
    dot = name.find(".", comma + 1)
    if dot == -1:
        return 4
    t = name[comma + 1 : dot].strip()
    if t == "Mr":
        return 0
    if t in ("Mrs", "Mme"):
        return 1
    if t in ("Miss", "Mlle", "Ms"):
        return 2
    if t == "Master":
        return 3
    return 4


def _deck_group(cabin: str) -> int:
    s = cabin.strip()
    if not s:
        return 3
    c = s[0]
    if c in ("A", "B", "C"):
        return 0
    if c in ("D", "E"):
        return 1
    if c in ("F", "G", "T"):
        return 2
    return 3


def fe_titanic(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path, keep_default_na=False)
    sex = (df["Sex"].str.strip() == "female").astype(np.float64)
    pclass = pd.to_numeric(df["Pclass"], errors="coerce").fillna(3.0).astype(np.float64)
    age_raw = pd.to_numeric(df["Age"], errors="coerce")
    age_grp = age_raw.groupby([sex, pclass]).median()
    age_global = float(age_raw.median())
    age = age_raw.copy()
    for idx in df.index[age_raw.isna()]:
        key = (float(sex.iloc[idx]), float(pclass.iloc[idx]))
        v = age_grp.get(key, np.nan)
        age.iloc[idx] = age_global if pd.isna(v) else float(v)
    age_v = age.to_numpy(dtype=np.float64)
    sib = pd.to_numeric(df["SibSp"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    parch = pd.to_numeric(df["Parch"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    fam = sib + parch + 1.0
    is_alone = (fam == 1.0).astype(np.float64)
    t_str = df["Ticket"].str.strip()
    t_counts = t_str.map(t_str.value_counts()).to_numpy(dtype=np.float64)
    fare = pd.to_numeric(df["Fare"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    fare_pp = fare / t_counts
    log_fare = np.log1p(np.maximum(fare, 0.0))
    cabin = df["Cabin"].str.strip()
    has_cabin = (cabin != "").astype(np.float64).to_numpy()
    dgrp = cabin.map(_deck_group).to_numpy(dtype=np.int64)
    emb = df["Embarked"].str.strip().replace("", "S")
    title = df["Name"].str.strip().map(_title_code).to_numpy(dtype=np.int64)

    sx_v = sex.to_numpy(dtype=np.float64)
    pc_v = pclass.to_numpy(dtype=np.float64)
    pc1 = (pc_v == 1.0).astype(np.float64)
    pc2 = (pc_v == 2.0).astype(np.float64)
    pc3 = (pc_v == 3.0).astype(np.float64)

    cols = [
        sx_v, pc_v, pc1, pc2, pc3, sx_v * pc1, sx_v * pc2,
        age_v, (age_v < 12.0).astype(np.float64),
        sib, parch, fam, is_alone, t_counts, fare_pp, log_fare, has_cabin,
        (dgrp == 0).astype(np.float64), (dgrp == 1).astype(np.float64),
        (dgrp == 2).astype(np.float64), (dgrp == 3).astype(np.float64),
        (emb == "S").astype(np.float64).to_numpy(),
        (emb == "C").astype(np.float64).to_numpy(),
        (emb == "Q").astype(np.float64).to_numpy(),
        (title == 0).astype(np.float64), (title == 1).astype(np.float64),
        (title == 2).astype(np.float64), (title == 3).astype(np.float64),
        (title == 4).astype(np.float64),
    ]
    X = np.column_stack(cols)
    y = pd.to_numeric(df["Survived"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    return X, y


def fe_bike_sharing(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
    weather = df["weather"].to_numpy(dtype=np.int64)

    is_morning = ((work > 0.5) & (hr >= 7.0) & (hr <= 9.0)).astype(np.float64)
    is_evening = ((work > 0.5) & (hr >= 17.0) & (hr <= 19.0)).astype(np.float64)
    two_pi = 2.0 * np.pi
    h_ang = two_pi * hr / 24.0
    m_ang = two_pi * mo / 12.0

    X = np.column_stack([
        yr - 2011.0, mo, dy, hr, dow,
        np.sin(h_ang), np.cos(h_ang), np.sin(m_ang), np.cos(m_ang),
        temp, atemp, hum, wind, work, hol, temp * hum, is_morning, is_evening,
        (season == 1).astype(np.float64), (season == 2).astype(np.float64), (season == 3).astype(np.float64),
        (weather == 1).astype(np.float64), (weather == 2).astype(np.float64),
    ])
    # Strict chronological forward split: 2011-01..2012-09 train, 2012-10..2012-12 val (>11-day gap).
    tr_mask = (yr == 2011.0) | ((yr == 2012.0) & (mo <= 9.0))
    va_mask = ~tr_mask
    y_cas_tr = np.log1p(df["casual"].to_numpy(dtype=np.float64)[tr_mask])
    y_reg_tr = np.log1p(df["registered"].to_numpy(dtype=np.float64)[tr_mask])
    count_va = df["count"].to_numpy(dtype=np.float64)[va_mask]
    return X[tr_mask], X[va_mask], y_cas_tr, y_reg_tr, count_va


def fe_digits_parse(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    y = df.iloc[:, 0].to_numpy(dtype=np.int64)
    x = df.iloc[:, 1:].to_numpy(dtype=np.float64) / 255.0
    x = x.reshape(-1, 1, 28, 28)
    return x[:1000], y[:1000], x[1000:1200], y[1000:1200]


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

    print("[py:pandas] house_prices...")
    hp_path = data_dir / "house-prices" / "train.csv"
    (hp_X, hp_y), st_hp = bench_call(lambda: fe_house_prices(hp_path), args.warmup, args.samples, lambda r: float(r[0].sum()))
    np.savez(cache_dir / "house_prices.npz", X=hp_X, y=hp_y)
    timings.append({"case": "house_prices", "stage": "parse_and_fe", **st_hp})
    metrics.extend([
        {"case": "house_prices", "metric": "rows", "value": float(hp_X.shape[0])},
        {"case": "house_prices", "metric": "cols", "value": float(hp_X.shape[1])},
        {"case": "house_prices", "metric": "feature_sum", "value": float(hp_X.sum())},
    ])

    print("[py:pandas] titanic...")
    ti_path = data_dir / "titanic" / "train.csv"
    (ti_X, ti_y), st_ti = bench_call(lambda: fe_titanic(ti_path), args.warmup, args.samples, lambda r: float(r[0].sum()))
    np.savez(cache_dir / "titanic.npz", X=ti_X, y=ti_y)
    timings.append({"case": "titanic", "stage": "parse_and_fe", **st_ti})
    metrics.extend([
        {"case": "titanic", "metric": "rows", "value": float(ti_X.shape[0])},
        {"case": "titanic", "metric": "cols", "value": float(ti_X.shape[1])},
        {"case": "titanic", "metric": "feature_sum", "value": float(ti_X.sum())},
    ])

    print("[py:pandas] bike_sharing...")
    bk_path = data_dir / "bike-sharing" / "train.csv"
    (bk_xtr, bk_xva, bk_yc, bk_yr, bk_cva), st_bk = bench_call(
        lambda: fe_bike_sharing(bk_path), args.warmup, args.samples, lambda r: float(r[0].sum() + r[1].sum())
    )
    np.savez(cache_dir / "bike_sharing.npz", x_tr=bk_xtr, x_va=bk_xva, y_cas_tr=bk_yc, y_reg_tr=bk_yr, count_va=bk_cva)
    timings.append({"case": "bike_sharing", "stage": "parse_and_fe", **st_bk})
    metrics.extend([
        {"case": "bike_sharing", "metric": "train_rows", "value": float(bk_xtr.shape[0])},
        {"case": "bike_sharing", "metric": "val_rows", "value": float(bk_xva.shape[0])},
        {"case": "bike_sharing", "metric": "cols", "value": float(bk_xtr.shape[1])},
        {"case": "bike_sharing", "metric": "feature_sum", "value": float(bk_xtr.sum() + bk_xva.sum())},
    ])

    print("[py:pandas] digit_recognizer parse...")
    dg_path = data_dir / "digit-recognizer" / "subset_1200.csv"
    (dg_xtr, dg_ytr, dg_xva, dg_yva), st_dg = bench_call(
        lambda: fe_digits_parse(dg_path), args.warmup, args.samples, lambda r: float(r[0][0].sum() + r[2][0].sum())
    )
    np.savez(cache_dir / "digits.npz", x_tr=dg_xtr, y_tr=dg_ytr, x_va=dg_xva, y_va=dg_yva)
    timings.append({"case": "vision_digits", "stage": "parse_csv_only", **st_dg})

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
