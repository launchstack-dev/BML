#!/usr/bin/env python3
"""PyTorch 2.16.0+cpu + torchvision 0.29.2+cpu + torchaudio 2.11.1+cpu fair benchmarks (f64, 1 thread).

All minibatch training loops use pre-indexed `torch.LongTensor` permutation tensors
(removing Python `list[int]` minibatch indexing overhead) with AdamW weight-decay
parameter groups, WarmupCosine LR schedules, EMA shadow weights, and Eval inference.
"""

from __future__ import annotations

import argparse
import csv
import math
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF

from py_common import SplitMix64, bench_call, brier_np, rmsle_np, shuffle_u64, write_json

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)


def std_scale(x_tr: np.ndarray, x_va: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = x_tr.mean(axis=0)
    sd = x_tr.std(axis=0, ddof=0)
    sd = np.where(sd == 0.0, 1.0, sd)
    return (x_tr - mu) / sd, (x_va - mu) / sd


def warmup_cosine_lr(step: int, warmup_steps: int, total_steps: int, max_lr: float, min_lr: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def make_adamw_groups(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for nm, p in model.named_parameters():
        if p.ndim == 1 or "bn" in nm or ".b1." in nm or ".b2." in nm or ".b3." in nm or "bias" in nm:
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
    )


class EmaShadow:
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = [p.detach().clone() for p in model.parameters()]
        self.backup: list[torch.Tensor] = []

    def update(self, model: nn.Module) -> None:
        with torch.no_grad():
            for s, p in zip(self.shadow, model.parameters()):
                s.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)

    def apply(self, model: nn.Module) -> None:
        self.backup = [p.detach().clone() for p in model.parameters()]
        with torch.no_grad():
            for p, s in zip(model.parameters(), self.shadow):
                p.copy_(s)

    def restore(self, model: nn.Module) -> None:
        with torch.no_grad():
            for p, b in zip(model.parameters(), self.backup):
                p.copy_(b)


def ti_fit_predict_mlp_one(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, seed_off: int) -> np.ndarray:
    x_tr_s, x_va_s = std_scale(x_tr, x_va)
    xt = torch.from_numpy(x_tr_s)
    yt = torch.from_numpy(y_tr.reshape(-1, 1))
    xv = torch.from_numpy(x_va_s)

    torch.manual_seed(500 + seed_off * 7)
    model = nn.Sequential(
        nn.Linear(x_tr.shape[1], 28),
        nn.ReLU(),
        nn.Dropout(0.25),
        nn.Linear(28, 1),
    )
    opt = make_adamw_groups(model, lr=0.004, weight_decay=0.06)
    ema = EmaShadow(model, 0.97)
    crit = nn.BCEWithLogitsLoss()
    n_tr = len(x_tr)
    bsz = 64
    epochs = 28
    steps_ep = (n_tr + bsz - 1) // bsz
    total_steps = epochs * steps_ep
    warmup_steps = 2 * steps_ep
    step_i = 0

    for ep in range(epochs):
        model.train()
        # Pre-indexed LongTensor permutation (zero per-batch Python list indexing!)
        perm = torch.tensor(shuffle_u64(n_tr, 42 + seed_off * 100 + ep), dtype=torch.long)
        for s in range(0, n_tr, bsz):
            idx = perm[s : s + bsz]
            lr = warmup_cosine_lr(step_i, warmup_steps, total_steps, 0.004, 1e-4)
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.zero_grad()
            loss = crit(model(xt[idx]), yt[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ema.update(model)
            step_i += 1

    model.eval()
    ema.apply(model)
    with torch.no_grad():
        preds = torch.sigmoid(model(xv)).squeeze(1).numpy()
    ema.restore(model)
    return preds


def ti_cv5_mlp(ti_npz) -> np.ndarray:
    oof = np.zeros(len(ti_npz["y_all"]), dtype=np.float64)
    for fi in range(5):
        va = ti_npz[f"va_{fi}"]
        oof[va] = ti_fit_predict_mlp_one(
            ti_npz[f"x_tr_{fi}"],
            ti_npz[f"y_tr_{fi}"],
            ti_npz[f"x_va_{fi}"],
            fi,
        )
    return oof


def bk_fit_predict_mlp(x_tr: np.ndarray, yc: np.ndarray, yr: np.ndarray, x_va: np.ndarray) -> np.ndarray:
    x_tr_s, x_va_s = std_scale(x_tr, x_va)
    xt = torch.from_numpy(x_tr_s)
    yt = torch.from_numpy(np.column_stack([yc, yr]))
    xv = torch.from_numpy(x_va_s)

    torch.manual_seed(7701)
    model = nn.Sequential(
        nn.Linear(x_tr.shape[1], 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 2),
    )
    opt = make_adamw_groups(model, lr=0.004, weight_decay=1e-3)
    ema = EmaShadow(model, 0.98)
    crit = nn.MSELoss()
    n_tr = len(x_tr)
    bsz = 128
    epochs = 35
    steps_ep = (n_tr + bsz - 1) // bsz
    total_steps = epochs * steps_ep
    warmup_steps = 2 * steps_ep
    step_i = 0

    for ep in range(epochs):
        model.train()
        perm = torch.tensor(shuffle_u64(n_tr, 42 + ep), dtype=torch.long)
        for s in range(0, n_tr, bsz):
            idx = perm[s : s + bsz]
            lr = warmup_cosine_lr(step_i, warmup_steps, total_steps, 0.004, 1e-5)
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.zero_grad()
            loss = crit(model(xt[idx]), yt[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ema.update(model)
            step_i += 1

    model.eval()
    ema.apply(model)
    with torch.no_grad():
        out = model(xv).numpy()
    ema.restore(model)
    return np.maximum(np.expm1(out[:, 0]), 0.0) + np.maximum(np.expm1(out[:, 1]), 0.0)


def mm_fit_predict_mlp(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, seed: int = 123) -> np.ndarray:
    mu = x_tr.mean(axis=0)
    sd = x_tr.std(axis=0, ddof=0)
    sd = np.where(sd == 0.0, 1.0, sd)
    xt = torch.from_numpy((x_tr - mu) / sd)
    yt = torch.from_numpy(y_tr.reshape(-1, 1))
    xv = torch.from_numpy((x_va - mu) / sd)
    xv_neg = torch.from_numpy((-x_va - mu) / sd)

    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(x_tr.shape[1], 24),
        nn.ReLU(),
        nn.Dropout(0.35),
        nn.Linear(24, 1),
    )
    opt = make_adamw_groups(model, lr=0.003, weight_decay=0.12)
    ema = EmaShadow(model, 0.98)
    crit = nn.BCEWithLogitsLoss()
    n_tr = len(x_tr)
    bsz = 64
    epochs = 25
    steps_ep = (n_tr + bsz - 1) // bsz
    total_steps = epochs * steps_ep
    warmup_steps = 2 * steps_ep
    step_i = 0

    for ep in range(epochs):
        model.train()
        perm = torch.tensor(shuffle_u64(n_tr, 42 + ep), dtype=torch.long)
        for s in range(0, n_tr, bsz):
            idx = perm[s : s + bsz]
            lr = warmup_cosine_lr(step_i, warmup_steps, total_steps, 0.003, 1e-4)
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.zero_grad()
            loss = crit(model(xt[idx]), yt[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ema.update(model)
            step_i += 1

    model.eval()
    ema.apply(model)
    with torch.no_grad():
        p1 = torch.sigmoid(model(xv)).squeeze(1).numpy()
        p2 = torch.sigmoid(model(xv_neg)).squeeze(1).numpy()
    ema.restore(model)
    return 0.5 * (p1 + (1.0 - p2))


class DigitsCnn2Stage(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(32)
        self.drop = nn.Dropout(0.15)
        self.fc = nn.Linear(32 * 7 * 7, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.max_pool2d(torch.relu(self.bn1(self.conv1(x))), 2)
        x = torch.max_pool2d(torch.relu(self.bn2(self.conv2(x))), 2)
        return self.fc(self.drop(torch.flatten(x, 1)))


def dg_normalize(x_tr_raw: np.ndarray, x_va_raw: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    x_tr = TF.normalize(torch.from_numpy(x_tr_raw), [0.1307], [0.3081])
    x_va = TF.normalize(torch.from_numpy(x_va_raw), [0.1307], [0.3081])
    return x_tr, x_va


def dg_pad_random_crop(batch: torch.Tensor, pad: int, seed: int) -> torch.Tensor:
    bsz, ch, h, w = batch.shape
    padded = torch.nn.functional.pad(batch, (pad, pad, pad, pad), mode="constant", value=0.0)
    out = torch.empty_like(batch)
    rng = SplitMix64(seed)
    span = 2 * pad + 1
    for i in range(bsz):
        top = int(rng.next_u64() % span)
        left = int(rng.next_u64() % span)
        out[i] = padded[i, :, top : top + h, left : left + w]
    return out


def dg_train_cnn(x_tr: torch.Tensor, y_tr: np.ndarray):
    yt = torch.from_numpy(y_tr.astype(np.int64))
    torch.manual_seed(420)
    model = DigitsCnn2Stage()
    opt = make_adamw_groups(model, lr=0.004, weight_decay=2e-3)
    crit = nn.CrossEntropyLoss(label_smoothing=0.01)
    n_tr = len(y_tr)
    bsz = 64
    epochs = 23
    steps_ep = (n_tr + bsz - 1) // bsz
    total_steps = epochs * steps_ep
    warmup_steps = steps_ep
    step_i = 0
    init_loss = 0.0
    final_loss = 0.0
    first = True

    for ep in range(epochs):
        model.train()
        perm = torch.tensor(shuffle_u64(n_tr, 42 + ep), dtype=torch.long)
        ep_loss_sum = 0.0
        b_idx = 0
        for s in range(0, n_tr, bsz):
            idx = perm[s : s + bsz]
            bx = dg_pad_random_crop(x_tr[idx], 1, 9000 + ep * 131 + b_idx)
            lr = warmup_cosine_lr(step_i, warmup_steps, total_steps, 0.004, 5e-5)
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.zero_grad()
            loss = crit(model(bx), yt[idx])
            lv = float(loss.item())
            if first:
                init_loss = lv
                first = False
            ep_loss_sum += lv * len(idx)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            step_i += 1
            b_idx += 1
        final_loss = ep_loss_sum / float(n_tr)

    model.eval()
    return model, init_loss, final_loss


def dg_infer(model: nn.Module, x_va: torch.Tensor, y_va: np.ndarray) -> tuple[float, np.ndarray]:
    model.eval()
    with torch.no_grad():
        preds = model(x_va).argmax(dim=1).numpy().astype(np.float64)
    return float((preds == y_va).mean()), preds


def load_wav_pcm16_mono(raw_bytes: bytes) -> np.ndarray:
    import io

    with wave.open(io.BytesIO(raw_bytes), "rb") as w:
        frames = w.readframes(w.getnframes())
    return np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0


def _hz_to_mel_htk(f: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_to_hz_htk(m: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


def ad_extract_all_features(wav_bytes_list: list[bytes], labels: list[int], speaker_ids: list[int]):
    sr, n_fft, hop, n_mels, t_align = 8000, 256, 80, 24, 24
    n_freqs = n_fft // 2 + 1
    win = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / float(n_fft)))

    m_pts = _mel_to_hz_htk(np.linspace(_hz_to_mel_htk(80.0), _hz_to_mel_htk(3800.0), n_mels + 2))
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs)
    fb = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for m in range(n_mels):
        fl, fc, fr = m_pts[m], m_pts[m + 1], m_pts[m + 2]
        up = (fft_freqs - fl) / max(fc - fl, 1e-12)
        dn = (fr - fft_freqs) / max(fr - fc, 1e-12)
        fb[m] = np.maximum(0.0, np.minimum(up, dn))

    k_vec = np.arange(13, dtype=np.float64)[:, None]
    n_vec = np.arange(n_mels, dtype=np.float64)[None, :]
    scales = np.where(k_vec == 0.0, math.sqrt(1.0 / n_mels), math.sqrt(2.0 / n_mels))
    dct13 = scales * np.cos(np.pi * k_vec * (n_vec + 0.5) / float(n_mels))
    lifter = 1.0 + 11.0 * np.sin(np.pi * np.arange(1, 13, dtype=np.float64) / 22.0)

    imgs = []
    tabs = []
    msum = 0.0

    for raw in wav_bytes_list:
        pcm_raw = load_wav_pcm16_mono(raw)
        pcm = pcm_raw - float(np.mean(pcm_raw)) if len(pcm_raw) > 0 else pcm_raw
        pk = float(np.max(np.abs(pcm))) if len(pcm) > 0 else 0.0
        if pk > 1e-6:
            pcm = pcm / pk
        if len(pcm) < n_fft:
            pcm = np.pad(pcm, (0, n_fft - len(pcm)))

        wlen = 160
        nf0 = 1 + (len(pcm) - wlen) // hop
        fr0 = np.lib.stride_tricks.as_strided(
            pcm,
            shape=(nf0, wlen),
            strides=(pcm.strides[0] * hop, pcm.strides[0]),
        )
        e0 = (10.0 / math.log(10.0)) * np.log(np.mean(fr0 * fr0, axis=1) + 1e-8)
        e0_sorted = np.sort(e0)
        ref_db = float(e0_sorted[((nf0 - 1) * 95) // 100])
        act = np.where(e0 >= ref_db - 20.0)[0]
        if len(act) > 0:
            s_i = int(act[0]) * hop - hop if int(act[0]) * hop >= hop else 0
            e_i = min(len(pcm), (int(act[-1]) + 2) * hop + wlen)
            if e_i >= s_i + n_fft:
                pcm = pcm[s_i:e_i]
        log_dur = math.log(float(len(pcm)) / 80.0 + 1.0)
        pcm_pe = np.concatenate([[pcm[0]], pcm[1:] - 0.97 * pcm[:-1]])

        n_fr = 1 + (len(pcm_pe) - n_fft) // hop
        frames = np.lib.stride_tricks.as_strided(
            pcm_pe,
            shape=(n_fr, n_fft),
            strides=(pcm_pe.strides[0] * hop, pcm_pe.strides[0]),
        ) * win
        spec_pow = np.abs(np.fft.rfft(frames, axis=1)) ** 2
        log_mel = np.log(np.maximum(spec_pow @ fb.T, 1e-8))

        if n_fr <= 1:
            aligned = np.repeat(log_mel, t_align, axis=0).T
        else:
            grid = np.linspace(0.0, float(n_fr - 1), t_align)
            i0 = np.floor(grid).astype(np.int64)
            i1 = np.minimum(i0 + 1, n_fr - 1)
            alpha = (grid - i0)[:, None]
            aligned = ((1.0 - alpha) * log_mel[i0] + alpha * log_mel[i1]).T  # (32, 32)

        al_f = aligned - aligned.mean(axis=0, keepdims=True)
        g_mu = float(al_f.mean())
        g_sd = math.sqrt(float(np.mean((al_f - g_mu) ** 2))) + 1e-5
        nm = (al_f - g_mu) / g_sd
        msum += float(np.abs(nm).sum())

        p1 = np.pad(nm, ((0, 0), (2, 2)), mode="edge")
        d1 = (2.0 * (p1[:, 4:] - p1[:, :-4]) + (p1[:, 3:-1] - p1[:, 1:-3])) * 0.1
        p2 = np.pad(d1, ((0, 0), (2, 2)), mode="edge")
        d2 = (2.0 * (p2[:, 4:] - p2[:, :-4]) + (p2[:, 3:-1] - p2[:, 1:-3])) * 0.1
        imgs.append(np.stack([nm, d1, d2], axis=0))

        c_all = dct13 @ aligned
        c1_12 = (c_all[1:] / g_sd) * lifter[:, None]
        c0_v = c_all[0]
        e_mu = float(c0_v.mean())
        e_sd = math.sqrt(float(np.mean((c0_v - e_mu) ** 2))) + 1e-5
        ec = (c0_v - e_mu) / e_sd
        c_mu = c1_12.mean(axis=1, keepdims=True)
        c1_cms = c1_12 - c_mu
        cp1 = np.pad(c1_12, ((0, 0), (2, 2)), mode="edge")
        cd1 = (2.0 * (cp1[:, 4:] - cp1[:, :-4]) + (cp1[:, 3:-1] - cp1[:, 1:-3])) * 0.1
        tabs.append(np.concatenate([
            c1_12.reshape(12, 4, 6).mean(axis=2).ravel(),
            c1_cms.reshape(12, 4, 6).mean(axis=2).ravel(),
            cd1[:8].reshape(8, 4, 6).mean(axis=2).ravel(),
            c1_12.std(axis=1, ddof=0),
            ec.reshape(4, 6).mean(axis=1),
            [log_dur],
        ]))

    seq_all = np.stack(imgs, axis=0)  # (N, 3, 24, 24)
    tab_all = np.stack(tabs, axis=0)  # (N, 145)
    return seq_all, tab_all, np.array(labels, dtype=np.int64), np.array(speaker_ids, dtype=np.int64), msum


class AudioSpecCnn2dNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(3, 14, kernel_size=3, stride=1, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(14)
        self.c2 = nn.Conv2d(14, 28, kernel_size=3, stride=1, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(28)
        self.c3 = nn.Conv2d(28, 42, kernel_size=3, stride=1, padding=1, bias=False)
        self.b3 = nn.BatchNorm2d(42)
        self.drop = nn.Dropout(0.20)
        self.fc = nn.Linear(336, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.max_pool2d(torch.relu(self.b1(self.c1(x))), 2)
        x = torch.max_pool2d(torch.relu(self.b2(self.c2(x))), 2)
        x = torch.relu(self.b3(self.c3(x)))
        x = torch.nn.functional.adaptive_avg_pool2d(x, (2, 4))
        return self.fc(self.drop(torch.flatten(x, 1)))


def ad_vtlp_spec_augment(bx: torch.Tensor, seed: int) -> torch.Tensor:
    bsz, _, h, w = bx.shape
    out = torch.zeros_like(bx)
    rng = SplitMix64(seed)
    base_f = torch.arange(h, dtype=bx.dtype)
    for b in range(bsz):
        alpha = 0.84 + 0.32 * (float(rng.next_u64() % 10001) / 10000.0)
        t_off = int(rng.next_u64() % 5) - 2
        src_f = torch.clamp((base_f - 11.5) * alpha + 11.5, 0.0, 23.0)
        f0 = src_f.floor().long()
        f1 = torch.clamp(f0 + 1, max=23)
        wf = (src_f - f0.to(bx.dtype)).view(1, h, 1)
        warped = (1.0 - wf) * bx[b, :, f0, :] + wf * bx[b, :, f1, :]
        if t_off > 0:
            out[b, :, :, t_off:] = warped[:, :, :-t_off]
        elif t_off < 0:
            out[b, :, :, :t_off] = warped[:, :, -t_off:]
        else:
            out[b] = warped

        fw = int(rng.next_u64() % 3)
        if fw > 0:
            fm = int(rng.next_u64() % (h - fw))
            out[b, :, fm : fm + fw, :] = 0.0
        tw = int(rng.next_u64() % 4)
        if tw > 0:
            tm = int(rng.next_u64() % (w - tw))
            out[b, :, :, tm : tm + tw] = 0.0
    return out


def ad_train_pred_conv1d_fold(seq_tr: np.ndarray, y_tr: np.ndarray, seq_va: np.ndarray, seed: int, epochs: int):
    xt = torch.from_numpy(seq_tr)
    yt = torch.from_numpy(y_tr)
    xv = torch.from_numpy(seq_va)

    torch.manual_seed(seed * 17 + 100)
    model = AudioSpecCnn2dNet()
    opt = make_adamw_groups(model, lr=0.005, weight_decay=1e-2)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    n_tr = len(y_tr)
    bsz = 64
    steps_ep = (n_tr + bsz - 1) // bsz
    total_steps = epochs * steps_ep
    warmup_steps = steps_ep
    step_i = 0
    init_loss = 0.0
    final_loss = 0.0
    first = True

    for ep in range(epochs):
        model.train()
        perm = torch.tensor(shuffle_u64(n_tr, seed + ep), dtype=torch.long)
        ep_loss_sum = 0.0
        b_idx = 0
        for s in range(0, n_tr, bsz):
            idx = perm[s : s + bsz]
            bx = ad_vtlp_spec_augment(xt[idx], seed * 1009 + ep * 131 + b_idx)
            lr = warmup_cosine_lr(step_i, warmup_steps, total_steps, 0.005, 5e-5)
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.zero_grad()
            loss = crit(model(bx), yt[idx])
            lv = float(loss.item())
            if first:
                init_loss = lv
                first = False
            ep_loss_sum += lv * len(idx)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            step_i += 1
            b_idx += 1
        final_loss = ep_loss_sum / float(n_tr)

    model.eval()
    with torch.no_grad():
        proba = torch.softmax(model(xv), dim=1).numpy()
    return proba, init_loss, final_loss


def ad_loso6_conv1d(seq_all: np.ndarray, labels: np.ndarray, spk_ids: np.ndarray):
    oof = np.zeros((len(labels), 10), dtype=np.float64)
    il_sum, fl_sum = 0.0, 0.0
    for spk in range(6):
        tr = np.where(spk_ids != spk)[0]
        va = np.where(spk_ids == spk)[0]
        pa, il, fl = ad_train_pred_conv1d_fold(seq_all[tr], labels[tr], seq_all[va], 42 + spk, 20)
        oof[va] = pa
        il_sum += il
        fl_sum += fl
    acc = float(np.mean(oof.argmax(axis=1) == labels))
    return acc, il_sum / 6.0, fl_sum / 6.0, oof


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

    print("[py:torch] titanic 5-fold MLP...")
    ti_npz = np.load(cache_dir / "titanic_folds.npz")
    ty = ti_npz["y_all"]
    oof_ti_mlp, st_ti = bench_call(
        lambda: ti_cv5_mlp(ti_npz),
        args.warmup,
        args.samples,
        lambda p: float(p.sum()),
    )
    from sklearn.metrics import accuracy_score, roc_auc_score

    ti_in_mlp = {"mlp": oof_ti_mlp}
    for fi in range(5):
        n_tr = len(ti_npz[f"y_tr_{fi}"])
        in_m = np.zeros(n_tr, dtype=np.float64)
        for kf in range(5):
            iva = ti_npz[f"in_iva_{fi}_{kf}"]
            in_m[iva] = ti_fit_predict_mlp_one(
                ti_npz[f"in_x_tr_{fi}_{kf}"],
                ti_npz[f"in_y_tr_{fi}_{kf}"],
                ti_npz[f"in_x_va_{fi}_{kf}"],
                fi * 10 + kf,
            )
        ti_in_mlp[f"in_mlp_{fi}"] = in_m
    np.savez(cache_dir / "titanic_oof_mlp.npz", **ti_in_mlp)
    timings.append({"case": "titanic", "stage": "cv5_torch_mlp", **st_ti})
    metrics.extend([
        {"case": "titanic", "metric": "mlp_acc", "value": float(accuracy_score(ty, oof_ti_mlp >= 0.5))},
        {"case": "titanic", "metric": "mlp_auc", "value": float(roc_auc_score(ty, oof_ti_mlp))},
    ])

    print("[py:torch] bike_sharing MLP AdamW...")
    bk = np.load(cache_dir / "bike_sharing.npz")
    (bk_mlp_rmsle, bk_mlp_preds), st_bk = bench_call(
        lambda: (
            lambda p: (rmsle_np(bk["count_va"], p), p)
        )(bk_fit_predict_mlp(bk["x_tr"], bk["y_cas_tr"], bk["y_reg_tr"], bk["x_va"])),
        args.warmup,
        args.samples,
        lambda r: r[0],
    )
    in_bk_mlp = bk_fit_predict_mlp(bk["x_in_tr"], bk["y_cas_in_tr"], bk["y_reg_in_tr"], bk["x_in_va"])
    np.savez(cache_dir / "bike_preds_mlp.npz", mlp=bk_mlp_preds, in_mlp=in_bk_mlp)
    timings.append({"case": "bike_sharing", "stage": "torch_mlp_adamw", **st_bk})
    metrics.append({"case": "bike_sharing", "metric": "mlp_rmsle", "value": float(bk_mlp_rmsle)})

    print("[py:torch] march_mania MLP...")
    mm = np.load(cache_dir / "march_mania.npz")
    mm_mlp_p, st_mm = bench_call(
        lambda: mm_fit_predict_mlp(mm["x_tr"], mm["y_tr"], mm["x_va"], 123),
        args.warmup,
        args.samples,
        lambda p: brier_np(mm["y_va"], p),
    )
    cal_mlp_list = []
    for cs in (2015, 2016, 2017, 2018):
        cal_mlp_list.append(
            mm_fit_predict_mlp(mm[f"cal_x_tr_{cs}"], mm[f"cal_y_tr_{cs}"], mm[f"cal_x_va_{cs}"], 100 + cs)
        )
    np.savez(cache_dir / "march_mania_preds_mlp.npz", mlp=mm_mlp_p, cal_mlp=np.concatenate(cal_mlp_list))
    timings.append({"case": "march_mania", "stage": "torch_mlp", **st_mm})
    metrics.append({"case": "march_mania", "metric": "mlp_brier", "value": brier_np(mm["y_va"], mm_mlp_p)})

    print("[py:torch+torchvision] vision_digits 2-stage CNN (5000/1000)...")
    dg = np.load(cache_dir / "vision_digits.npz")
    (x_dg_tr, x_dg_va), st_dg_norm = bench_call(
        lambda: dg_normalize(dg["x_tr"], dg["x_va"]),
        args.warmup,
        args.samples,
        lambda t: float(t[0][0].sum() + t[1][0].sum()),
    )
    (cnn_model, dg_init_l, dg_final_l), st_dg_tr = bench_call(
        lambda: dg_train_cnn(x_dg_tr, dg["y_tr"]),
        args.warmup,
        args.samples,
        lambda r: r[2],
    )
    (dg_acc, dg_preds), st_dg_inf = bench_call(
        lambda: dg_infer(cnn_model, x_dg_va, dg["y_va"]),
        args.warmup,
        args.samples,
        lambda r: r[0],
    )
    np.savez(cache_dir / "vision_digits_preds.npz", preds=dg_preds, y_va=dg["y_va"].astype(np.float64))
    timings.extend([
        {"case": "vision_digits", "stage": "normalize_only", **st_dg_norm},
        {"case": "vision_digits", "stage": "cnn_train", **st_dg_tr},
        {"case": "vision_digits", "stage": "cnn_infer", **st_dg_inf},
    ])
    metrics.extend([
        {"case": "vision_digits", "metric": "initial_loss", "value": float(dg_init_l)},
        {"case": "vision_digits", "metric": "final_loss", "value": float(dg_final_l)},
        {"case": "vision_digits", "metric": "val_accuracy", "value": float(dg_acc)},
    ])

    print("[py:torchaudio+torch] audio_fsdd 6-fold LOSO (3000 WAVs)...")
    sd_dir = data_dir / "spoken-digits"
    wav_bytes_list: list[bytes] = []
    ad_labels: list[int] = []
    ad_spks_raw: list[str] = []
    with (sd_dir / "manifest.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            wav_bytes_list.append((sd_dir / row["filename"]).read_bytes())
            ad_labels.append(int(row["label"]))
            ad_spks_raw.append(row["speaker"].strip())
    u_spks = sorted(set(ad_spks_raw))
    spk_map = {s: i for i, s in enumerate(u_spks)}
    ad_spk_ids = [spk_map[s] for s in ad_spks_raw]

    (seq_all, tab_all, y_ad, spk_ad, msum), st_ad_dsp = bench_call(
        lambda: ad_extract_all_features(wav_bytes_list, ad_labels, ad_spk_ids),
        args.warmup,
        args.samples,
        lambda r: r[4],
    )
    np.savez(cache_dir / "audio_fsdd.npz", seq_all=seq_all, tab_all=tab_all, labels=y_ad, speaker_ids=spk_ad)

    (ad_c1_acc, c1_il, c1_fl, oof_conv), st_ad_c1 = bench_call(
        lambda: ad_loso6_conv1d(seq_all, y_ad, spk_ad),
        args.warmup,
        args.samples,
        lambda r: r[0],
    )
    from sklearn.model_selection import GroupKFold

    in_conv_save = {"oof_conv": oof_conv}
    in_ti = 0
    for spk in range(6):
        tr = np.where(spk_ad != spk)[0]
        in_c = np.zeros((len(tr), 10), dtype=np.float64)
        for itr, iva in GroupKFold(n_splits=2).split(seq_all[tr], y_ad[tr], spk_ad[tr]):
            ipc, _, _ = ad_train_pred_conv1d_fold(
                seq_all[tr[itr]],
                y_ad[tr[itr]],
                seq_all[tr[iva]],
                100 + in_ti * 7,
                7,
            )
            in_c[iva] = ipc
            in_ti += 1
        in_conv_save[f"in_conv_{spk}"] = in_c
    np.savez(cache_dir / "audio_oof_conv.npz", **in_conv_save)

    timings.extend([
        {"case": "audio_fsdd", "stage": "wav_decode_and_logmel_cmvn", **st_ad_dsp},
        {"case": "audio_fsdd", "stage": "loso6_conv1d_trainer", **st_ad_c1},
    ])
    metrics.extend([
        {"case": "audio_fsdd", "metric": "train_clips", "value": float(np.sum(spk_ad != 0))},
        {"case": "audio_fsdd", "metric": "test_clips", "value": float(len(y_ad))},
        {"case": "audio_fsdd", "metric": "mfcc_sum", "value": float(msum)},
        {"case": "audio_fsdd", "metric": "conv1d_acc", "value": float(ad_c1_acc)},
        {"case": "audio_fsdd", "metric": "conv1d_init_loss", "value": float(c1_il)},
        {"case": "audio_fsdd", "metric": "conv1d_final_loss", "value": float(c1_fl)},
    ])

    write_json(Path(args.out), {
        "schema": "bml.kaggle_bench.v1",
        "runtime": f"torch-{torch.__version__}",
        "timings": timings,
        "metrics": metrics,
        "meta": [],
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
