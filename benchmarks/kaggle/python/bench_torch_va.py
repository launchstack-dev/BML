#!/usr/bin/env python3
"""PyTorch 2.16.0+cpu + torchvision 0.29.2+cpu + torchaudio 2.11.1+cpu benchmarks (f64, 1 thread)."""

from __future__ import annotations

import argparse
import csv
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchaudio
import torchaudio.transforms as AT
import torchvision
import torchvision.transforms.functional as TF

from py_common import bench_call, brier_np, rmsle_np, shuffle_u64, stratified_kfold_split, write_json

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)


def std_scale(x_tr: np.ndarray, x_va: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = x_tr.mean(axis=0)
    sd = x_tr.std(axis=0, ddof=0)
    sd = np.where(sd == 0.0, 1.0, sd)
    return (x_tr - mu) / sd, (x_va - mu) / sd


def ti_cv5_mlp(X: np.ndarray, y: np.ndarray, folds):
    oof = np.zeros(len(y), dtype=np.float64)
    for fi, (tr, va) in enumerate(folds):
        x_tr_s, x_va_s = std_scale(X[tr], X[va])
        xt = torch.from_numpy(x_tr_s)
        yt = torch.from_numpy(y[tr].reshape(-1, 1))
        xv = torch.from_numpy(x_va_s)
        torch.manual_seed(100 + fi)
        model = nn.Sequential(nn.Linear(X.shape[1], 24), nn.ReLU(), nn.Linear(24, 1))
        opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.01)
        crit = nn.BCEWithLogitsLoss()
        n_tr = len(tr)
        for ep in range(30):
            perm = shuffle_u64(n_tr, 42 + fi * 100 + ep)
            for s in range(0, n_tr, 64):
                idx = perm[s : s + 64]
                opt.zero_grad()
                loss = crit(model(xt[idx]), yt[idx])
                loss.backward()
                opt.step()
        with torch.no_grad():
            oof[va] = torch.sigmoid(model(xv)).squeeze(1).numpy()
    return oof


def bk_mlp_adamw(x_tr: np.ndarray, x_va: np.ndarray, yc: np.ndarray, yr: np.ndarray, cva: np.ndarray):
    x_tr_s, x_va_s = std_scale(x_tr, x_va)
    xt = torch.from_numpy(x_tr_s)
    yt = torch.from_numpy(np.column_stack([yc, yr]))
    xv = torch.from_numpy(x_va_s)
    torch.manual_seed(77)
    model = nn.Sequential(nn.Linear(x_tr.shape[1], 32), nn.ReLU(), nn.Linear(32, 2))
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=1e-4)
    crit = nn.MSELoss()
    n_tr = len(x_tr)
    for ep in range(20):
        perm = shuffle_u64(n_tr, 42 + ep)
        for s in range(0, n_tr, 128):
            idx = perm[s : s + 128]
            opt.zero_grad()
            loss = crit(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        sched.step()
    with torch.no_grad():
        out = model(xv).numpy()
    preds = np.maximum(np.expm1(out[:, 0]), 0.0) + np.maximum(np.expm1(out[:, 1]), 0.0)
    return rmsle_np(cva, preds), preds


def mm_mlp_adamw(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray):
    x_tr_s, x_va_s = std_scale(x_tr, x_va)
    xt = torch.from_numpy(x_tr_s)
    yt = torch.from_numpy(y_tr.reshape(-1, 1))
    xv = torch.from_numpy(x_va_s)
    torch.manual_seed(123)
    model = nn.Sequential(nn.Linear(x_tr.shape[1], 16), nn.ReLU(), nn.Linear(16, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.01)
    crit = nn.BCEWithLogitsLoss()
    n_tr = len(x_tr)
    for ep in range(25):
        perm = shuffle_u64(n_tr, 42 + ep)
        for s in range(0, n_tr, 64):
            idx = perm[s : s + 64]
            opt.zero_grad()
            loss = crit(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
    with torch.no_grad():
        return torch.sigmoid(model(xv)).squeeze(1).numpy()


class SmallConvNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 8, kernel_size=3, stride=2, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.head = nn.Linear(8 * 7 * 7, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.flatten(self.pool(torch.relu(self.conv(x))), 1))


def dg_normalize(x_tr_raw: np.ndarray, x_va_raw: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    x_tr = TF.normalize(torch.from_numpy(x_tr_raw), [0.1307], [0.3081])
    x_va = TF.normalize(torch.from_numpy(x_va_raw), [0.1307], [0.3081])
    return x_tr, x_va


def dg_train_cnn(x_tr: torch.Tensor, y_tr: np.ndarray):
    yt = torch.from_numpy(y_tr.astype(np.int64))
    torch.manual_seed(42)
    model = SmallConvNet()
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    n_tr = len(y_tr)
    init_loss = 0.0
    final_loss = 0.0
    first = True
    for ep in range(8):
        perm = shuffle_u64(n_tr, 42 + ep)
        for s in range(0, n_tr, 32):
            idx = perm[s : s + 32]
            opt.zero_grad()
            loss = crit(model(x_tr[idx]), yt[idx])
            lv = float(loss.item())
            if first:
                init_loss = lv
                first = False
            final_loss = lv
            loss.backward()
            opt.step()
    return model, init_loss, final_loss


def dg_infer(model: nn.Module, x_va: torch.Tensor, y_va: np.ndarray) -> float:
    with torch.no_grad():
        preds = model(x_va).argmax(dim=1).numpy()
    return float((preds == y_va).mean())


def load_wav_pcm16_mono(raw_bytes: bytes) -> np.ndarray:
    import io
    with wave.open(io.BytesIO(raw_bytes), "rb") as w:
        frames = w.readframes(w.getnframes())
    pcm = np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0
    return pcm


def ad_extract_all(wav_bytes_list: list[bytes], labels: list[int], splits: list[str], mfcc_tf: AT.MFCC):
    n_mfcc = 13
    seq_len = 24
    sum_tr, sum_te, seq_tr_raw, seq_te_raw, y_tr, y_te = [], [], [], [], [], []
    msum = 0.0
    for raw, lbl, sp in zip(wav_bytes_list, labels, splits):
        sig = torch.from_numpy(load_wav_pcm16_mono(raw))
        coeffs = mfcc_tf(sig).numpy()  # (13, n_frames)
        msum += float(coeffs.sum())
        mu = coeffs.mean(axis=1)
        sd = coeffs.std(axis=1, ddof=0)
        feat = np.empty(2 * n_mfcc, dtype=np.float64)
        feat[0::2] = mu
        feat[1::2] = sd
        seq = np.zeros((n_mfcc, seq_len), dtype=np.float64)
        take = min(seq_len, coeffs.shape[1])
        seq[:, :take] = coeffs[:, :take]
        if sp == "train":
            sum_tr.append(feat)
            seq_tr_raw.append(seq)
            y_tr.append(lbl)
        else:
            sum_te.append(feat)
            seq_te_raw.append(seq)
            y_te.append(lbl)

    seq_tr_a = np.stack(seq_tr_raw, axis=0)
    seq_te_a = np.stack(seq_te_raw, axis=0)
    ch_mu = seq_tr_a.mean(axis=(0, 2), keepdims=True)
    ch_sd = seq_tr_a.std(axis=(0, 2), ddof=0, keepdims=True)
    ch_sd = np.where(ch_sd > 1e-8, ch_sd, 1.0)
    return (
        np.stack(sum_tr, axis=0),
        np.stack(sum_te, axis=0),
        (seq_tr_a - ch_mu) / ch_sd,
        (seq_te_a - ch_mu) / ch_sd,
        np.array(y_tr, dtype=np.int64),
        np.array(y_te, dtype=np.int64),
        msum,
    )


def ad_train_mlp(x_tr_raw, x_te_raw, y_tr, y_te):
    x_tr_s, x_te_s = std_scale(x_tr_raw, x_te_raw)
    xt = torch.from_numpy(x_tr_s)
    yt = torch.from_numpy(y_tr)
    xte = torch.from_numpy(x_te_s)
    torch.manual_seed(23)
    model = nn.Sequential(nn.Linear(26, 32), nn.ReLU(), nn.Linear(32, 10))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    crit = nn.CrossEntropyLoss()
    n_tr = len(y_tr)
    for ep in range(30):
        perm = shuffle_u64(n_tr, 23 + ep)
        for s in range(0, n_tr, 32):
            idx = perm[s : s + 32]
            opt.zero_grad()
            loss = crit(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
    with torch.no_grad():
        acc = float((model(xte).argmax(dim=1).numpy() == y_te).mean())
    return acc


def ad_train_conv1d_adamw(seq_tr, seq_te, y_tr, y_te):
    xt = torch.from_numpy(seq_tr)
    yt = torch.from_numpy(y_tr)
    xte = torch.from_numpy(seq_te)
    torch.manual_seed(31)
    model = nn.Sequential(
        nn.Conv1d(13, 16, kernel_size=3, stride=1, padding=1),
        nn.ReLU(),
        nn.Flatten(1),
        nn.Linear(16 * 24, 10),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=1e-3)
    crit = nn.CrossEntropyLoss()
    n_tr = len(y_tr)
    init_loss = 0.0
    final_loss = 0.0
    first = True
    for ep in range(20):
        perm = shuffle_u64(n_tr, 31 + ep)
        for s in range(0, n_tr, 32):
            idx = perm[s : s + 32]
            opt.zero_grad()
            loss = crit(model(xt[idx]), yt[idx])
            lv = float(loss.item())
            if first:
                init_loss = lv
                first = False
            final_loss = lv
            loss.backward()
            opt.step()
    with torch.no_grad():
        acc = float((model(xte).argmax(dim=1).numpy() == y_te).mean())
    return acc, init_loss, final_loss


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
    timings: list[dict] = []
    metrics: list[dict] = []

    # 1. Titanic 5-fold MLP
    print("[py:torch] titanic 5-fold MLP (f64, 1 thread)...")
    ti = np.load(cache_dir / "titanic.npz")
    ti_X, ti_y = ti["X"], ti["y"]
    ti_folds = stratified_kfold_split(ti_y, 5, True, 42)
    oof_mlp, st_ti_mlp = bench_call(
        lambda: ti_cv5_mlp(ti_X, ti_y, ti_folds), args.warmup, args.samples,
        lambda o: float(o.mean()),
    )
    # AUC computed without sklearn using rank formula
    def binary_auc_np(yt, ys):
        order = np.argsort(ys, kind="mergesort")
        n = len(ys)
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i + 1
            while j < n and ys[order[j]] == ys[order[i]]:
                j += 1
            avg = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg
            i = j
        pos = yt == 1.0
        np_c = float(pos.sum())
        nn_c = float(n - np_c)
        return float((ranks[pos].sum() - np_c * (np_c + 1.0) / 2.0) / (np_c * nn_c))

    np.savez(cache_dir / "titanic_oof_mlp.npz", mlp=oof_mlp)
    timings.append({"case": "titanic", "stage": "cv5_torch_mlp", **st_ti_mlp})
    metrics.extend([
        {"case": "titanic", "metric": "mlp_acc", "value": float(((oof_mlp >= 0.5) == (ti_y >= 0.5)).mean())},
        {"case": "titanic", "metric": "mlp_auc", "value": binary_auc_np(ti_y, oof_mlp)},
    ])

    # 2. Bike Sharing 2-output MLP (AdamW + CosineAnnealingLR)
    print("[py:torch] bike_sharing MLP (AdamW + CosineAnnealingLR)...")
    bk = np.load(cache_dir / "bike_sharing.npz")
    (bk_mlp_sc, bk_p), st_bk_mlp = bench_call(
        lambda: bk_mlp_adamw(bk["x_tr"], bk["x_va"], bk["y_cas_tr"], bk["y_reg_tr"], bk["count_va"]),
        args.warmup, args.samples, lambda r: r[0],
    )
    np.savez(cache_dir / "bike_preds_mlp.npz", mlp=bk_p)
    timings.append({"case": "bike_sharing", "stage": "torch_mlp_adamw", **st_bk_mlp})
    metrics.append({"case": "bike_sharing", "metric": "mlp_rmsle", "value": float(bk_mlp_sc)})

    # 2b. March Mania MLP (6 -> 16 -> 1, AdamW)
    mm_path = cache_dir / "march_mania.npz"
    if mm_path.exists():
        print("[py:torch] march_mania MLP (AdamW)...")
        mm = np.load(mm_path)
        mx_tr, my_tr, mx_va, my_va = mm["x_tr"], mm["y_tr"], mm["x_va"], mm["y_va"]
        mm_mlp_p, st_mm_mlp = bench_call(
            lambda: mm_mlp_adamw(mx_tr, my_tr, mx_va),
            args.warmup, args.samples, lambda p: brier_np(my_va, p),
        )
        np.savez(cache_dir / "march_mania_preds_mlp.npz", mlp=mm_mlp_p)
        timings.append({"case": "march_mania", "stage": "torch_mlp", **st_mm_mlp})
        metrics.append({"case": "march_mania", "metric": "mlp_brier", "value": brier_np(my_va, mm_mlp_p)})

    # 3. Digit Recognizer SmallConvNet
    print("[py:torch+vision] digit_recognizer SmallConvNet (f64, 1 thread)...")
    dg = np.load(cache_dir / "digits.npz")
    dx_tr, dy_tr, dx_va, dy_va = dg["x_tr"], dg["y_tr"], dg["x_va"], dg["y_va"]
    (dg_xtr, dg_xva), st_dg_norm = bench_call(
        lambda: dg_normalize(dx_tr, dx_va),
        args.warmup, args.samples, lambda r: float(r[0][0].sum() + r[1][0].sum()),
    )
    (dg_model, dg_init, dg_fin), st_dg_tr = bench_call(
        lambda: dg_train_cnn(dg_xtr, dy_tr),
        args.warmup, args.samples, lambda r: r[2],
    )
    dg_acc, st_dg_inf = bench_call(
        lambda: dg_infer(dg_model, dg_xva, dy_va),
        args.warmup, args.samples, lambda v: v,
    )
    timings.extend([
        {"case": "vision_digits", "stage": "normalize_only", **st_dg_norm},
        {"case": "vision_digits", "stage": "cnn_train_8epochs", **st_dg_tr},
        {"case": "vision_digits", "stage": "cnn_infer_200", **st_dg_inf},
    ])
    metrics.extend([
        {"case": "vision_digits", "metric": "initial_loss", "value": float(dg_init)},
        {"case": "vision_digits", "metric": "final_loss", "value": float(dg_fin)},
        {"case": "vision_digits", "metric": "val_accuracy", "value": float(dg_acc)},
    ])

    # 4. Spoken Digits (FSDD) WAV decode + torchaudio MFCC + Audio MLP + Conv1d/AdamW
    print("[py:torchaudio+torch] audio_fsdd MFCC + MLP + Conv1d/AdamW...")
    sd_dir = data_dir / "spoken-digits"
    wav_bytes_list: list[bytes] = []
    labels: list[int] = []
    splits: list[str] = []
    with (sd_dir / "manifest.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            wav_bytes_list.append((sd_dir / row["filename"]).read_bytes())
            labels.append(int(row["label"]))
            splits.append(row["split"])

    mfcc_tf = AT.MFCC(
        sample_rate=8000,
        n_mfcc=13,
        dct_type=2,
        norm="ortho",
        log_mels=False,
        melkwargs={
            "n_fft": 256,
            "hop_length": 128,
            "win_length": 256,
            "n_mels": 32,
            "f_min": 0.0,
            "f_max": 4000.0,
            "center": True,
            "mel_scale": "htk",
            "norm": None,
            "power": 2.0,
        },
    )
    ad, st_ad_dsp = bench_call(
        lambda: ad_extract_all(wav_bytes_list, labels, splits, mfcc_tf),
        args.warmup, args.samples, lambda r: r[6],
    )
    np.savez(
        cache_dir / "audio_fsdd.npz",
        x_sum_tr=ad[0], x_sum_te=ad[1], y_tr=ad[4], y_te=ad[5],
    )
    ad_mlp_acc, st_ad_mlp = bench_call(
        lambda: ad_train_mlp(ad[0], ad[1], ad[4], ad[5]),
        args.warmup, args.samples, lambda v: v,
    )
    (ad_c1_acc, ad_c1_init, ad_c1_fin), st_ad_c1 = bench_call(
        lambda: ad_train_conv1d_adamw(ad[2], ad[3], ad[4], ad[5]),
        args.warmup, args.samples, lambda r: r[0],
    )
    timings.extend([
        {"case": "audio_fsdd", "stage": "wav_decode_and_mfcc", **st_ad_dsp},
        {"case": "audio_fsdd", "stage": "audio_mlp_only", **st_ad_mlp},
        {"case": "audio_fsdd", "stage": "conv1d_adamw_train_infer", **st_ad_c1},
    ])
    metrics.extend([
        {"case": "audio_fsdd", "metric": "mfcc_sum", "value": float(ad[6])},
        {"case": "audio_fsdd", "metric": "mlp_acc", "value": float(ad_mlp_acc)},
        {"case": "audio_fsdd", "metric": "conv1d_acc", "value": float(ad_c1_acc)},
        {"case": "audio_fsdd", "metric": "conv1d_init_loss", "value": float(ad_c1_init)},
        {"case": "audio_fsdd", "metric": "conv1d_final_loss", "value": float(ad_c1_fin)},
    ])

    write_json(Path(args.out), {
        "schema": "bml.kaggle_bench.v1",
        "runtime": f"torch-{torch.__version__}/tv-{torchvision.__version__}/ta-{torchaudio.__version__}",
        "timings": timings,
        "metrics": metrics,
        "meta": [],
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
