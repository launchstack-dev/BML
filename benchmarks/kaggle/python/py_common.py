"""Shared helpers for Python Kaggle benchmark scripts (stdlib + numpy only)."""

from __future__ import annotations

import gc
import json
import math
import struct
import time
from functools import cmp_to_key
from pathlib import Path

import numpy as np

MASK64 = (1 << 64) - 1
MASK53 = (1 << 53) - 1


class SplitMix64:
    """Exact mirror of `bml.core.SplitMix64`."""

    def __init__(self, seed: int) -> None:
        self.state = int(seed) & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64


def fnv1a_cat_f64(s: str) -> float:
    """Exact mirror of `bml.kaggle_bench.fnv1a_cat_f64` (row-local 53-bit FNV-1a hash)."""
    raw = s.strip().encode("utf-8")
    h = 14695981039346656037
    for b in raw:
        h = ((h ^ b) * 1099511628211) & MASK64
    return float(h & MASK53)


def shuffle_u64(n: int, seed: int) -> list[int]:
    out = list(range(n))
    rng = SplitMix64(seed)
    i = n
    while i > 1:
        i -= 1
        j = rng.next_u64() % (i + 1)
        out[i], out[j] = out[j], out[i]
    return out


def kfold_split(
    n_samples: int,
    n_splits: int = 5,
    shuffle: bool = True,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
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


def stratified_group_kfold_split(
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    shuffle: bool = True,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Exact mirror of `bml.ml.StratifiedGroupKFold.split`."""
    n = len(y)
    classes = sorted(set(float(v) for v in y))
    nc = len(classes)
    cls_idx = {c: i for i, c in enumerate(classes)}
    ug = sorted(set(float(v) for v in groups))
    ng = len(ug)
    g_idx = {g: i for i, g in enumerate(ug)}
    group_of = [g_idx[float(groups[i])] for i in range(n)]
    group_sizes = [0] * ng
    group_y = [[0] * nc for _ in range(ng)]
    total_y = [0] * nc
    for i in range(n):
        g = group_of[i]
        c = cls_idx[float(y[i])]
        group_sizes[g] += 1
        group_y[g][c] += 1
        total_y[c] += 1

    group_order = list(range(ng))
    if shuffle:
        rng = SplitMix64(seed)
        i = ng
        while i > 1:
            i -= 1
            j = rng.next_u64() % (i + 1)
            group_order[i], group_order[j] = group_order[j], group_order[i]

    group_std = [
        math.sqrt(sum((group_y[g][c] - sum(group_y[g]) / nc) ** 2 for c in range(nc)) / nc)
        for g in range(ng)
    ]
    perm_rank = [0] * ng
    for pos, g in enumerate(group_order):
        perm_rank[g] = pos

    def cmp_g(a: int, b: int) -> int:
        if group_std[a] > group_std[b] + 1e-12:
            return -1
        if group_std[b] > group_std[a] + 1e-12:
            return 1
        if group_sizes[a] > group_sizes[b]:
            return -1
        if group_sizes[a] < group_sizes[b]:
            return 1
        return -1 if perm_rank[a] < perm_rank[b] else (1 if perm_rank[a] > perm_rank[b] else 0)

    group_order.sort(key=cmp_to_key(cmp_g))
    fold_y = [[0] * nc for _ in range(n_splits)]
    fold_sz = [0] * n_splits
    group_fold = [0] * ng
    empty_folds = n_splits

    for pos, g in enumerate(group_order):
        must_empty = empty_folds > 0 and (ng - pos) <= empty_folds
        best_f, best_cost, best_sz, have = 0, 0.0, 0, False
        for f in range(n_splits):
            if must_empty and fold_sz[f] > 0:
                continue
            cost = sum(
                (2.0 * fold_y[f][c] * group_y[g][c] + group_y[g][c] ** 2) / (total_y[c] ** 2)
                for c in range(nc)
                if total_y[c] > 0
            )
            if (
                (not have)
                or cost < best_cost - 1e-15
                or (abs(cost - best_cost) <= 1e-15 and fold_sz[f] < best_sz)
            ):
                have, best_f, best_cost, best_sz = True, f, cost, fold_sz[f]
        if fold_sz[best_f] == 0:
            empty_folds -= 1
        group_fold[g] = best_f
        fold_sz[best_f] += group_sizes[g]
        for c in range(nc):
            fold_y[best_f][c] += group_y[g][c]

    return [
        (
            np.array([i for i in range(n) if group_fold[group_of[i]] != f], dtype=np.int64),
            np.array([i for i in range(n) if group_fold[group_of[i]] == f], dtype=np.int64),
        )
        for f in range(n_splits)
    ]


def simplex_project(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    w = np.maximum(v - theta, 0.0)
    s = float(w.sum())
    return w / s if s > 0.0 else np.full(len(v), 1.0 / len(v))


def fit_simplex_scalar(P: np.ndarray, y: np.ndarray, loss: str = "mse") -> np.ndarray:
    """Exact mirror of `bml.ml.SimplexBlender.fit` (`mse`/`brier` or `logloss`)."""
    n, m = P.shape
    eps = 1e-15

    def eval_lg(w: np.ndarray) -> tuple[float, np.ndarray]:
        pr = P @ w
        if loss == "logloss":
            prc = np.clip(pr, eps, 1.0 - eps)
            lv = float(-np.mean(y * np.log(prc) + (1.0 - y) * np.log(1.0 - prc)))
            gs = ((1.0 - y) / (1.0 - prc) - y / prc) / n
            return lv, P.T @ gs
        d = pr - y
        return float(np.mean(d * d)), (2.0 / n) * (P.T @ d)

    singles = [eval_lg(np.eye(m)[k])[0] for k in range(m)]
    bk = int(np.argmin(singles))
    bw = np.eye(m)[bk].copy()
    bl = singles[bk]
    for init in [bw.copy(), np.full(m, 1.0 / m)]:
        w = init
        cl, g = eval_lg(w)
        step = 1.0
        for _ in range(500):
            acc = False
            ts = step
            for _ in range(35):
                cand = simplex_project(w - ts * g)
                nl, ng = eval_lg(cand)
                if nl < cl - 1e-16:
                    delta = cl - nl
                    w, cl, g, step, acc = cand, nl, ng, min(10.0, ts * 1.5), True
                    if delta <= 1e-12:
                        break
                    break
                ts *= 0.5
            if not acc:
                break
        if cl < bl:
            bw, bl = w, cl
    return bw


def fit_simplex_multiclass(P_list: list[np.ndarray], y_cls: np.ndarray, loss: str = "logloss") -> np.ndarray:
    """Exact mirror of `bml.ml.SimplexBlender.fit_multiclass`."""
    m = len(P_list)
    n, nc = P_list[0].shape
    eps = 1e-15
    y_oh = np.eye(nc)[y_cls]

    def eval_lg(w: np.ndarray) -> tuple[float, np.ndarray]:
        pr = sum(w[k] * P_list[k] for k in range(m))
        if loss == "logloss":
            pt = np.clip(pr[np.arange(n), y_cls], eps, 1.0 - eps)
            lv = float(-np.mean(np.log(pt)))
            g = np.array([float(-np.mean(P_list[k][np.arange(n), y_cls] / pt)) for k in range(m)])
            return lv, g
        d = pr - y_oh
        lv = float(np.mean(np.sum(d * d, axis=1)))
        g = np.array([float((2.0 / n) * np.sum(d * P_list[k])) for k in range(m)])
        return lv, g

    singles = [eval_lg(np.eye(m)[k])[0] for k in range(m)]
    bk = int(np.argmin(singles))
    bw = np.eye(m)[bk].copy()
    bl = singles[bk]
    for init in [bw.copy(), np.full(m, 1.0 / m)]:
        w = init
        cl, g = eval_lg(w)
        step = 1.0
        for _ in range(500):
            acc = False
            ts = step
            for _ in range(35):
                cand = simplex_project(w - ts * g)
                nl, ng = eval_lg(cand)
                if nl < cl - 1e-16:
                    w, cl, g, step, acc = cand, nl, ng, min(10.0, ts * 1.5), True
                    break
                ts *= 0.5
            if not acc:
                break
        if cl < bl:
            bw, bl = w, cl
    return bw


def f64_bits(val: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(val)))[0]


def write_f64_le_file(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.asarray(arr, dtype="<f8")
    path.write_bytes(a.tobytes(order="C"))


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
