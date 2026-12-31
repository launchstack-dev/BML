#!/usr/bin/env python3
"""Python reference microbenchmarks (NumPy/SciPy/scikit-learn) for ABBA comparison.

Runs single-threaded (OMP/OPENBLAS/MKL=1) matching the shapes and algorithms of
`benchmarks/micro/main.blood`, emitting full-element IEEE-754 SHA-256 digests
and nanosecond timing statistics to JSON.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import scipy.linalg
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge


class SplitMix64:
    """Bit-exact replica of `bml.core.SplitMix64`."""

    MASK = (1 << 64) - 1

    def __init__(self, seed: int) -> None:
        self.state = seed & self.MASK

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & self.MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & self.MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & self.MASK
        return (z ^ (z >> 31)) & self.MASK

    def next_f64(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / 9007199254740992.0)


def gen_f64_mat(seed: int, rows: int, cols: int, diag_boost: float = 0.0) -> np.ndarray:
    rng = SplitMix64(seed)
    arr = np.array([2.0 * rng.next_f64() - 1.0 for _ in range(rows * cols)], dtype=np.float64).reshape(rows, cols)
    if diag_boost != 0.0:
        d = min(rows, cols)
        arr[np.arange(d), np.arange(d)] += diag_boost
    return arr


def gen_spd_mat(seed: int, n: int, diag_boost: float) -> np.ndarray:
    rng = SplitMix64(seed)
    raw = np.array([(2.0 * rng.next_f64() - 1.0) * 0.5 for _ in range(n * n)], dtype=np.float64).reshape(n, n)
    sym = 0.5 * (raw + raw.T)
    sym[np.arange(n), np.arange(n)] += diag_boost
    return sym


def sha256_ndarray(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def bench_fn(name: str, shape: str, dtype: str, seed: int, warmup: int, samples: int, fn) -> dict:
    gc.collect()
    for _ in range(warmup):
        fn()
    times_ns: list[int] = []
    last_out = None
    for _ in range(samples):
        t0 = time.perf_counter_ns()
        last_out = fn()
        t1 = time.perf_counter_ns()
        times_ns.append(t1 - t0)
    times_ns.sort()
    n = len(times_ns)
    med_ns = times_ns[n // 2] if n % 2 == 1 else 0.5 * (times_ns[n // 2 - 1] + times_ns[n // 2])
    idx95 = ((n * 95 + 99) // 100) - 1
    if isinstance(last_out, np.ndarray):
        digest = sha256_ndarray(last_out)
        elems = int(last_out.size)
    else:
        h = hashlib.sha256()
        elems = 0
        for part in last_out:
            arr = np.ascontiguousarray(part)
            h.update(arr.tobytes())
            elems += int(arr.size)
        digest = h.hexdigest()
    return {
        "name": name,
        "backend": "python_oracle",
        "shape": shape,
        "dtype": dtype,
        "seed": seed,
        "threads": 1,
        "warmup": warmup,
        "samples": n,
        "element_count": elems,
        "median_ms": med_ns / 1.0e6,
        "p95_ms": times_ns[idx95] / 1.0e6,
        "min_ms": times_ns[0] / 1.0e6,
        "max_ms": times_ns[-1] / 1.0e6,
        "sha256": digest,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--samples", type=int, default=15)
    args = ap.parse_args()

    w, s = args.warmup, max(1, args.samples)
    rows: list[dict] = []

    m128_a64, m128_b64 = gen_f64_mat(101, 128, 128), gen_f64_mat(102, 128, 128)
    m128_a32, m128_b32 = gen_f64_mat(103, 128, 128).astype(np.float32), gen_f64_mat(104, 128, 128).astype(np.float32)
    m256_a64, m256_b64 = gen_f64_mat(201, 256, 256), gen_f64_mat(202, 256, 256)
    m256_a32, m256_b32 = gen_f64_mat(203, 256, 256).astype(np.float32), gen_f64_mat(204, 256, 256).astype(np.float32)
    m512_a64, m512_b64 = gen_f64_mat(501, 512, 512), gen_f64_mat(502, 512, 512)
    m512_a32, m512_b32 = gen_f64_mat(503, 512, 512).astype(np.float32), gen_f64_mat(504, 512, 512).astype(np.float32)

    rows.append(bench_fn("bml.array.matmul", "128x128@128x128", "f64", 101, w, s, lambda: m128_a64 @ m128_b64))
    rows.append(bench_fn("bml.array.matmul", "128x128@128x128", "f32", 103, w, s, lambda: m128_a32 @ m128_b32))
    rows.append(bench_fn("bml.array.matmul", "256x256@256x256", "f64", 201, w, s, lambda: m256_a64 @ m256_b64))
    rows.append(bench_fn("bml.array.matmul", "256x256@256x256", "f32", 203, w, s, lambda: m256_a32 @ m256_b32))
    rows.append(bench_fn("bml.array.matmul", "512x512@512x512", "f64", 501, w, s, lambda: m512_a64 @ m512_b64))
    rows.append(bench_fn("bml.array.matmul", "512x512@512x512", "f32", 503, w, s, lambda: m512_a32 @ m512_b32))

    m64_la = gen_f64_mat(601, 64, 64, 8.0)
    m64_spd = gen_spd_mat(601, 64, 32.0)
    rhs64 = gen_f64_mat(602, 64, 1).ravel()
    rows.append(bench_fn("bml.linalg.solve", "64x64", "f64", 601, w, s, lambda: np.linalg.solve(m64_la, rhs64)))
    rows.append(bench_fn("bml.linalg.lu", "64x64", "f64", 601, w, s, lambda: scipy.linalg.lu(m64_la)))
    rows.append(bench_fn("bml.linalg.cholesky", "64x64", "f64", 601, w, s, lambda: np.linalg.cholesky(m64_spd)))
    rows.append(bench_fn("bml.linalg.qr", "64x64", "f64", 601, w, s, lambda: np.linalg.qr(m64_la)))
    rows.append(bench_fn("bml.linalg.eigh", "64x64", "f64", 601, w, s, lambda: np.linalg.eigh(m64_spd)))
    rows.append(bench_fn("bml.linalg.svd", "64x64", "f64", 601, w, s, lambda: np.linalg.svd(m64_la, full_matrices=False)))

    x_ridge = gen_f64_mat(701, 512, 16)
    y_ridge = gen_f64_mat(702, 512, 1).ravel() * 5.0
    rows.append(bench_fn("bml.ml.Ridge.fit_predict", "512x16", "f64", 701, w, s, lambda: Ridge(alpha=0.1).fit(x_ridge, y_ridge).predict(x_ridge)))

    rng_h = SplitMix64(750)
    xh = np.zeros((512, 12), dtype=np.float64)
    yh = np.zeros(512, dtype=np.float64)
    for i in range(512):
        f0 = rng_h.next_f64() * 4.0 - 2.0
        f1 = rng_h.next_f64() * 4.0 - 2.0
        f2 = rng_h.next_f64() * 2.0 - 1.0
        f3 = rng_h.next_f64() * 2.0 - 1.0
        xh[i, :4] = [f0, f1, f2, f3]
        for j in range(4, 12):
            xh[i, j] = rng_h.next_f64() * 2.0 - 1.0
        yh[i] = 1.8 * f0 * f0 - 1.2 * f1 + (2.5 if f2 > 0.0 else -1.5) + 0.4 * f3
    rows.append(bench_fn(
        "bml.ml.HistGradientBoosting_1t",
        "512x12 (50 trees, 15 leaves)",
        "f64",
        750,
        w,
        s,
        lambda: HistGradientBoostingRegressor(
            max_iter=50, learning_rate=0.1, max_leaf_nodes=15, max_depth=6,
            l2_regularization=1.0, min_samples_leaf=10, early_stopping=False, random_state=42
        ).fit(xh, yh).predict(xh),
    ))

    fft_in = gen_f64_mat(4096, 4096, 1).ravel()
    rows.append(bench_fn("bml.sci.fft", "4096", "f64", 4096, w, s, lambda: np.fft.fft(fft_in)))

    payload = {
        "schema": "bml.py_micro_oracle.v1",
        "versions": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "results": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
