"""Shared helpers for Python Kaggle benchmark scripts (stdlib + numpy only)."""

from __future__ import annotations

import gc
import json
import math
import struct
import time
from pathlib import Path

import numpy as np

MASK64 = (1 << 64) - 1


class SplitMix64:
    """Exact mirror of `bml.core.SplitMix64`."""

    def __init__(self, seed: int) -> None:
        self.state = seed & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64


def shuffle_u64(n: int, seed: int) -> list[int]:
    out = list(range(n))
    rng = SplitMix64(seed)
    i = n
    while i > 1:
        i -= 1
        j = rng.next_u64() % (i + 1)
        out[i], out[j] = out[j], out[i]
    return out


def kfold_split(n_samples: int, n_splits: int = 5, shuffle: bool = True, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    order = shuffle_u64(n_samples, seed) if shuffle else list(range(n_samples))
    base = n_samples // n_splits
    extra = n_samples % n_splits
    folds = []
    cur = 0
    for f in range(n_splits):
        size = base + (1 if f < extra else 0)
        start, stop = cur, cur + size
        test_idx = np.array(order[start:stop], dtype=np.int64)
        train_idx = np.array(order[:start] + order[stop:], dtype=np.int64)
        folds.append((train_idx, test_idx))
        cur = stop
    return folds


def stratified_kfold_split(y: np.ndarray, n_splits: int = 5, shuffle: bool = True, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    n = len(y)
    classes = sorted(set(float(v) for v in y))
    members: list[list[int]] = [[] for _ in classes]
    cls_map = {c: idx for idx, c in enumerate(classes)}
    for i in range(n):
        members[cls_map[float(y[i])]].append(i)
    fold_of = [0] * n
    rng = SplitMix64(seed)
    cursor = 0
    for lst in members:
        work = list(lst)
        if shuffle:
            i = len(work)
            while i > 1:
                i -= 1
                j = rng.next_u64() % (i + 1)
                work[i], work[j] = work[j], work[i]
        for idx in work:
            fold_of[idx] = cursor % n_splits
            cursor += 1
    folds = []
    for f in range(n_splits):
        tr = np.array([i for i in range(n) if fold_of[i] != f], dtype=np.int64)
        te = np.array([i for i in range(n) if fold_of[i] == f], dtype=np.int64)
        folds.append((tr, te))
    return folds


def f64_bits(val: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(val)))[0]


def compute_stats(warmup: int, times_ns: list[int], checksum_val: float) -> dict:
    s = sorted(times_ns)
    n = len(s)
    if n % 2 == 1:
        med_ns = float(s[n // 2])
    else:
        med_ns = 0.5 * (float(s[n // 2 - 1]) + float(s[n // 2]))
    idx95 = ((n * 95 + 99) // 100) - 1
    return {
        "warmup": int(warmup),
        "samples": int(n),
        "median_ms": med_ns / 1.0e6,
        "p95_ms": float(s[idx95]) / 1.0e6,
        "min_ms": float(s[0]) / 1.0e6,
        "max_ms": float(s[-1]) / 1.0e6,
        "checksum_bits": f64_bits(checksum_val),
    }


def bench_call(fn, warmup: int, samples: int, checksum_fn):
    for _ in range(warmup):
        _ = fn()
    gc.collect()
    times: list[int] = []
    out = None
    for _ in range(samples):
        t0 = time.perf_counter_ns()
        out = fn()
        t1 = time.perf_counter_ns()
        times.append(t1 - t0)
    if out is None:
        out = fn()
    return out, compute_stats(warmup, times, float(checksum_fn(out)))


def sigmoid_np(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def rmse_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def rmsle_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.maximum(y_true, 0.0)
    yp = np.maximum(y_pred, 0.0)
    return float(np.sqrt(np.mean((np.log1p(yp) - np.log1p(yt)) ** 2)))


def brier_np(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(np.mean((y_true - y_prob) ** 2))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
