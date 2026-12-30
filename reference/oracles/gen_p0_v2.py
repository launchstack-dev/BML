#!/usr/bin/env python3
"""Generate Wave P0 ``bml.conformance.v2`` high-value non-toy oracle cassettes.

Covers:
  1. BLIS tile-crossing ``65x73`` and ``97x259`` ``array`` GEMM & transpose
     (crossing ``6x8``, ``6x16``, ``16x16``, and ``96x256x256`` panel boundaries)
     plus ``linalg`` tall ``65x18`` Householder QR & QR-preconditioned SVD.
  2. Rank-deficient zero-eigenvalue PSD / semi-simple ``sqrtm`` and unclamped
     tiny-spectrum ``svd`` down to ``1e-22``.
  3. ``HistGradientBoostingRegressor`` and ``HistGradientBoostingClassifier``
     with native ``NaN`` routing, heterogeneous ``ColumnTransformer`` +
     ``FeaturePipeline``, and transformer-only ``Pipeline`` save/reload.
  4. Exact-position ``"NaN"``, ``"+Inf"``, ``"-Inf"`` mask validation cassettes
     in ``array`` and ``sci``.
  5. ``expected.status == "error"`` cassettes with ``error_category`` validation
     across ``array``, ``linalg``, ``sci``, and ``ml``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import linalg as splinalg
from scipy import special as sps
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

ORACLES_DIR = Path(__file__).resolve().parent
if str(ORACLES_DIR) not in sys.path:
    sys.path.insert(0, str(ORACLES_DIR))

from common import (  # noqa: E402
    FIXTURES_DIR,
    SCHEMA_V2,
    TOL_EXACT_COPY,
    TOL_F32,
    TOL_F32_MATMUL,
    TOL_F64,
    TOL_LINEAR,
    arr,
    arr_v2,
    make_fixture,
    package_version,
    scalar,
    scalar_v2,
)

GENERATOR = "reference/oracles/gen_p0_v2.py"
TOL_ALG = {"rtol": 1e-9, "atol": 1e-10}
TOL_PANEL_F64 = {"rtol": 1e-11, "atol": 1e-10}
TOL_PANEL_F32 = {"rtol": 5e-5, "atol": 5e-4}
TOL_HGB = {"rtol": 1e-6, "atol": 1e-6}


def _dyadic_vec(n: int, mul: int, add: int) -> np.ndarray:
    idx = np.arange(n, dtype=np.int64)
    vals = ((idx * mul + add) % 31) - 15
    return vals.astype(np.float64) / 16.0


def _build_blis_pair(u_m: np.ndarray, u_k: np.ndarray, v_n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = len(u_m)
    k = len(u_k)
    n = len(v_n)
    ii = np.arange(m, dtype=np.int64)[:, None]
    pp = np.arange(k, dtype=np.int64)[None, :]
    base_a = (((ii * 17 + pp * 31 + 7) % 64) - 32).astype(np.float64) / 16.0
    a = base_a + u_m[:, None] * u_k[None, :]

    pp2 = np.arange(k, dtype=np.int64)[:, None]
    jj = np.arange(n, dtype=np.int64)[None, :]
    base_b = (((pp2 * 23 + jj * 19 + 11) % 64) - 32).astype(np.float64) / 16.0
    b = base_b - 0.5 * (u_k[:, None] * v_n[None, :])
    return a, b


def array_p0_fixtures() -> list[dict[str, Any]]:
    np_ver = package_version("numpy")
    fx: list[dict[str, Any]] = []

    # 1. BLIS 65x73 GEMM & transpose crossing 6x8 (f64), 6x16 (f32), and 16x16 transpose tiles.
    u_m65 = _dyadic_vec(65, 7, 3)
    u_k73 = _dyadic_vec(73, 11, 5)
    v_n67 = _dyadic_vec(67, 13, 9)
    a64, b64 = _build_blis_pair(u_m65, u_k73, v_n67)
    a32 = a64.astype(np.float32)
    b32 = b64.astype(np.float32)
    assert np.array_equal(a32.astype(np.float64), a64)
    assert np.array_equal(b32.astype(np.float64), b64)

    c64 = a64 @ b64  # (65, 67)
    c32 = (a32 @ b32).astype(np.float64)
    at64 = a64.T  # (73, 65)

    out_65x73 = {
        "c64_row_sums": arr(np.sum(c64, axis=1), "f64"),
        "c64_col_sums": arr(np.sum(c64, axis=0), "f64"),
        "c64_seam_9x9": arr(c64[56:65, 58:67], "f64"),
        "c32_row_sums": arr(np.sum(c32, axis=1), "f64"),
        "c32_col_sums": arr(np.sum(c32, axis=0), "f64"),
        "c32_seam_9x9": arr(c32[56:65, 58:67], "f64"),
        "at64_seam_9x9": arr(at64[60:69, 56:65], "f64"),
    }
    comp_65x73 = {
        "c64_row_sums": {"kind": "close", **TOL_PANEL_F64},
        "c64_col_sums": {"kind": "close", **TOL_PANEL_F64},
        "c64_seam_9x9": {"kind": "close", **TOL_PANEL_F64},
        "c32_row_sums": {"kind": "close", **TOL_PANEL_F32},
        "c32_col_sums": {"kind": "close", **TOL_PANEL_F32},
        "c32_seam_9x9": {"kind": "close", **TOL_PANEL_F32},
        "at64_seam_9x9": {"kind": "close", **TOL_EXACT_COPY},
    }
    fx.append(
        make_fixture(
            id="array/gemm_transpose_blis_65x73",
            schema=SCHEMA_V2,
            upstream_package="numpy",
            upstream_version=np_ver,
            upstream_function="numpy.matmul",
            operation="gemm_transpose_blis_tile",
            inputs={
                "u_m": arr(u_m65, "f64"),
                "u_k": arr(u_k73, "f64"),
                "v_n": arr(v_n67, "f64"),
            },
            options={"m": 65, "k": 73, "n": 67, "seam_r0": 56, "seam_c0": 58, "at_r0": 60, "at_c0": 56, "patch": 9},
            outputs=out_65x73,
            comparators=comp_65x73,
            tolerance=TOL_PANEL_F64,
            generator=GENERATOR,
            recipe=(
                "Dyadic exact (65,73) @ (73,67) GEMM in f64 (6x8 microkernel) and f32 (native 6x16 f32x8 "
                "FMA microkernel) plus 65x73 -> 73x65 16x16 blocked transpose and matmul_par bit-equality."
            ),
            notes="Crosses 6x8, 6x16, and 16x16 microkernel/transpose tile boundaries with non-multiple fringes.",
        )
    )

    # 2. BLIS 97x259 GEMM & transpose crossing MC=96, KC=256, NC=256 outer cache panels.
    u_m97 = _dyadic_vec(97, 9, 4)
    u_k259 = _dyadic_vec(259, 13, 7)
    v_n259 = _dyadic_vec(259, 19, 2)
    a97, b259 = _build_blis_pair(u_m97, u_k259, v_n259)
    a97_32 = a97.astype(np.float32)
    b259_32 = b259.astype(np.float32)
    c97_64 = a97 @ b259  # (97, 259)
    c97_32 = (a97_32 @ b259_32).astype(np.float64)
    at97_64 = a97.T  # (259, 97)

    out_97x259 = {
        "c64_row_sums": arr(np.sum(c97_64, axis=1), "f64"),
        "c64_col_sums": arr(np.sum(c97_64, axis=0), "f64"),
        "c64_seam_12x12": arr(c97_64[85:97, 247:259], "f64"),
        "c64_frobenius": scalar(float(np.linalg.norm(c97_64, "fro")), "f64"),
        "c32_row_sums": arr(np.sum(c97_32, axis=1), "f64"),
        "c32_col_sums": arr(np.sum(c97_32, axis=0), "f64"),
        "c32_seam_12x12": arr(c97_32[85:97, 247:259], "f64"),
        "at64_seam_12x12": arr(at97_64[247:259, 85:97], "f64"),
    }
    comp_97x259 = {
        "c64_row_sums": {"kind": "close", **TOL_PANEL_F64},
        "c64_col_sums": {"kind": "close", **TOL_PANEL_F64},
        "c64_seam_12x12": {"kind": "close", **TOL_PANEL_F64},
        "c64_frobenius": {"kind": "close", **TOL_PANEL_F64},
        "c32_row_sums": {"kind": "close", **TOL_PANEL_F32},
        "c32_col_sums": {"kind": "close", **TOL_PANEL_F32},
        "c32_seam_12x12": {"kind": "close", **TOL_PANEL_F32},
        "at64_seam_12x12": {"kind": "close", **TOL_EXACT_COPY},
    }
    fx.append(
        make_fixture(
            id="array/gemm_transpose_panel_97x259",
            schema=SCHEMA_V2,
            upstream_package="numpy",
            upstream_version=np_ver,
            upstream_function="numpy.matmul",
            operation="gemm_transpose_blis_panel",
            inputs={
                "u_m": arr(u_m97, "f64"),
                "u_k": arr(u_k259, "f64"),
                "v_n": arr(v_n259, "f64"),
            },
            options={"m": 97, "k": 259, "n": 259, "seam_r0": 85, "seam_c0": 247, "patch": 12},
            outputs=out_97x259,
            comparators=comp_97x259,
            tolerance=TOL_PANEL_F64,
            generator=GENERATOR,
            recipe=(
                "Dyadic exact (97,259) @ (259,259) GEMM in f64 and f32 plus 97x259 transpose, crossing "
                "all three BLIS outer panel loops (MC=96, KC=256 beta=1 accumulation, NC=256) and 16x16 transpose tiles."
            ),
            notes="12x12 seam patch straddles row 95|96 and col 255|256 simultaneously.",
        )
    )

    # 3. IEEE-754 exact-position NaN / +Inf / -Inf value mask cassette (div + SIMD Cody-Waite exp).
    num = np.array([[0.0, 3.5, -2.25, 6.0], [0.0, -4.0, 8.0, 0.0]], dtype=np.float64)
    den = np.array([[0.0, 0.0, 0.0, 1.5], [0.0, 2.0, 0.0, -5.0]], dtype=np.float64)
    exp_in64 = np.array(
        [[-1000.0, 0.0, 1.25, 1000.0], [np.inf, -np.inf, np.nan, -0.5]],
        dtype=np.float64,
    )
    exp_in32 = np.array([[-200.0, 0.0, 1.0, 200.0, np.inf, np.nan]], dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        quot64 = np.divide(num, den)
        exp_out64 = np.exp(exp_in64)
        exp_out32 = np.exp(exp_in32)

    fx.append(
        make_fixture(
            id="array/ieee754_nonfinite_exact_values",
            schema=SCHEMA_V2,
            upstream_package="numpy",
            upstream_version=np_ver,
            upstream_function="numpy.exp",
            operation="ieee754_nonfinite_exact",
            inputs={
                "num": arr(num, "f64"),
                "den": arr(den, "f64"),
                "exp_in64": arr_v2(exp_in64, "f64"),
                "exp_in32": arr_v2(exp_in32, "f32"),
            },
            options={},
            outputs={
                "quot_f64": arr_v2(quot64, "f64"),
                "exp_f64": arr_v2(exp_out64, "f64"),
                "exp_f32": arr_v2(exp_out32, "f32"),
            },
            comparators={
                "quot_f64": {"kind": "close", **TOL_F64},
                "exp_f64": {"kind": "close", **TOL_F64},
                "exp_f32": {"kind": "close", **TOL_F32},
            },
            tolerance=TOL_F64,
            generator=GENERATOR,
            recipe=(
                "IEEE-754 division by zero (0/0 -> NaN, +x/0 -> +Inf, -x/0 -> -Inf) and SIMD Cody-Waite "
                "Array.exp across overflow (+1000/+200 -> +Inf), underflow (-1000/-200 -> 0), +-Inf, NaN, and finite values."
            ),
            notes="Exercises bml.conformance.v2 exact-position NaN/+Inf/-Inf mask comparator.",
        )
    )

    # 4. Error cassette: incompatible GEMM shapes (5x4) @ (3x6) -> DimensionMismatch.
    a_bad = np.arange(1.0, 21.0, dtype=np.float64).reshape(5, 4)
    b_bad = np.arange(1.0, 19.0, dtype=np.float64).reshape(3, 6)
    fx.append(
        make_fixture(
            id="array/error_matmul_shape_mismatch",
            schema=SCHEMA_V2,
            upstream_package="numpy",
            upstream_version=np_ver,
            upstream_function="numpy.matmul",
            operation="matmul",
            inputs={"a": arr(a_bad, "f64"), "b": arr(b_bad, "f64")},
            options={},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category="DimensionMismatch",
            generator=GENERATOR,
            recipe="numpy.matmul((5, 4), (3, 6)) raises ValueError on inner dimension mismatch 4 != 3.",
            notes="bml.conformance.v2 error_category check for bml.core.Error.DimensionMismatch.",
        )
    )
    return fx


def linalg_p0_fixtures() -> list[dict[str, Any]]:
    np_ver = package_version("numpy")
    sp_ver = package_version("scipy")
    fx: list[dict[str, Any]] = []

    # 1. Tall 65x18 QR & QR-preconditioned SVD crossing 16x16 and 6x8 boundaries (m >= 2*n).
    u65 = _dyadic_vec(65, 5, 2)
    v18 = _dyadic_vec(18, 9, 1)
    ii = np.arange(65, dtype=np.int64)[:, None]
    jj = np.arange(18, dtype=np.int64)[None, :]
    a_tall = (
        (((ii * 13 + jj * 29 + 3) % 32) - 16).astype(np.float64) / 32.0
        + 0.25 * (u65[:, None] * v18[None, :])
    )
    for d in range(18):
        a_tall[d, d] += 3.0
    rhs65 = (((np.arange(65, dtype=np.int64) * 19 + 7) % 29) - 14).astype(np.float64) / 8.0

    q_np, r_np = np.linalg.qr(a_tall, mode="reduced")
    signs = np.where(np.diag(r_np) >= 0.0, 1.0, -1.0)
    q_canon = q_np * signs[None, :]
    r_canon = signs[:, None] * r_np
    s_np = np.linalg.svd(a_tall, compute_uv=False)
    sol_np, _, rank_np, _ = np.linalg.lstsq(a_tall, rhs65, rcond=1e-12)
    assert int(rank_np) == 18

    fx.append(
        make_fixture(
            id="linalg/qr_svd_tall_65x18",
            schema=SCHEMA_V2,
            upstream_package="numpy",
            upstream_version=np_ver,
            upstream_function="numpy.linalg.qr",
            operation="qr_svd_tall_panel",
            inputs={"u_m": arr(u65, "f64"), "v_n": arr(v18, "f64"), "rhs": arr(rhs65, "f64")},
            options={"m": 65, "n": 18, "seam_r0": 53},
            outputs={
                "r_canon": arr(r_canon, "f64"),
                "q_seam_12x18": arr(q_canon[53:65, :], "f64"),
                "svd_s": arr(s_np, "f64"),
                "lstsq_sol": arr(sol_np, "f64"),
                "rank": int(rank_np),
            },
            comparators={
                "r_canon": {"kind": "close", **TOL_ALG},
                "q_seam_12x18": {"kind": "close", **TOL_ALG},
                "svd_s": {"kind": "close", **TOL_ALG},
                "lstsq_sol": {"kind": "close", **TOL_ALG},
                "rank": {"kind": "int_exact"},
            },
            tolerance=TOL_ALG,
            generator=GENERATOR,
            recipe=(
                "Full-rank 65x18 tall matrix (m >= 2*n, crossing 16x16 transpose and 6x8 GEMM tiles): "
                "reduced QR canonicalized to diag(R) > 0, QR-preconditioned tall SVD singular values, and lstsq."
            ),
            notes="Exercises Wave P0 tall-matrix QR preconditioning in bml.linalg.svd and column-major SIMD QR.",
        )
    )

    # 2. Rank-deficient PSD & semi-simple zero-eigenvalue sqrtm (previously crashed with Singular).
    h6 = np.eye(6, dtype=np.float64)
    u1 = np.array([1.0, -1.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    u2 = np.array([0.0, 0.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)
    q6 = (h6 - 0.5 * np.outer(u1, u1)) @ (h6 - 0.5 * np.outer(u2, u2))
    eigs6 = np.array([0.0, 0.0, 0.0, 0.25, 2.25, 9.0], dtype=np.float64)
    a_psd6 = q6 @ np.diag(eigs6) @ q6.T
    s_psd6_expected = q6 @ np.diag(np.sqrt(eigs6)) @ q6.T
    s_psd6_sp = np.real(splinalg.sqrtm(a_psd6))
    assert np.max(np.abs(s_psd6_sp - s_psd6_expected)) < 1e-12

    a_zero4 = np.zeros((4, 4), dtype=np.float64)
    s_zero4 = np.zeros((4, 4), dtype=np.float64)

    l_uni = np.array(
        [[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [-1.0, 1.0, 1.0, 0.0], [0.0, -1.0, 1.0, 1.0]],
        dtype=np.float64,
    )
    u_uni = np.array(
        [[1.0, 1.0, -1.0, 0.0], [0.0, 1.0, 1.0, -1.0], [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    p_sim = l_uni @ u_uni
    pinv_sim = np.rint(np.linalg.inv(p_sim))
    a_nonsym_r3 = p_sim @ np.diag([0.0, 0.64, 1.44, 6.25]) @ pinv_sim
    s_nonsym_r3 = p_sim @ np.diag([0.0, 0.8, 1.2, 2.5]) @ pinv_sim
    assert np.max(np.abs(s_nonsym_r3 @ s_nonsym_r3 - a_nonsym_r3)) < 1e-12
    a_nonsym_r2 = p_sim @ np.diag([0.0, 0.0, 1.44, 6.25]) @ pinv_sim

    fx.append(
        make_fixture(
            id="linalg/sqrtm_psd_rank_deficient_6x6",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.linalg.sqrtm",
            operation="sqrtm_psd_rank_deficient",
            inputs={
                "a_psd": arr(a_psd6, "f64"),
                "a_zero": arr(a_zero4, "f64"),
                "a_nonsym_r3": arr(a_nonsym_r3, "f64"),
                "a_nonsym_r2": arr(a_nonsym_r2, "f64"),
            },
            options={},
            outputs={
                "sqrtm_psd": arr(s_psd6_expected, "f64"),
                "sqrtm_zero": arr(s_zero4, "f64"),
                "sqrtm_nonsym_r3": arr(s_nonsym_r3, "f64"),
                "sqrtm_nonsym_r2_sq": arr(a_nonsym_r2, "f64"),
            },
            comparators={
                "sqrtm_psd": {"kind": "close", **TOL_ALG},
                "sqrtm_zero": {"kind": "close", **TOL_EXACT_COPY},
                "sqrtm_nonsym_r3": {"kind": "close", **TOL_ALG},
                "sqrtm_nonsym_r2_sq": {"kind": "close", **TOL_ALG},
            },
            tolerance=TOL_ALG,
            generator=GENERATOR,
            recipe=(
                "Principal square root of a 6x6 symmetric PSD matrix of rank 3 (three zero eigenvalues), "
                "a 4x4 all-zero matrix, a 4x4 non-symmetric rank-3 matrix (forward X comparison), and "
                "a 4x4 non-symmetric rank-2 matrix with two zero eigenvalues (verified via X @ X == A)."
            ),
            notes="Regression cassette for Wave P0 sqrtm zero-eigenvalue Sylvester/eigh bugfix.",
        )
    )

    # 3. Unclamped tiny-spectrum 20x8 + 12x4 SVD (below 1e-12*smax and down to 1e-33, atol=0!).
    h4 = np.eye(4, dtype=np.float64) - 0.5 * np.outer([1.0, -1.0, 1.0, 1.0], [1.0, -1.0, 1.0, 1.0])
    h20 = np.zeros((20, 20), dtype=np.float64)
    for blk in range(5):
        h20[4 * blk : 4 * (blk + 1), 4 * blk : 4 * (blk + 1)] = h4
    h8 = np.zeros((8, 8), dtype=np.float64)
    h8[0:4, 0:4] = h4
    h8[4:8, 4:8] = np.eye(4, dtype=np.float64) - 0.5 * np.outer([1.0, 1.0, -1.0, 1.0], [1.0, 1.0, -1.0, 1.0])

    true_s = np.array([1.0, 1e-3, 1e-6, 1e-9, 5e-13, 1e-13, 3e-14, 1e-14], dtype=np.float64)
    d20x8 = np.zeros((20, 8), dtype=np.float64)
    for k_idx in range(8):
        d20x8[k_idx, k_idx] = true_s[k_idx]
    a_tiny = h20 @ d20x8 @ h8.T
    s_tiny_np = np.linalg.svd(a_tiny, compute_uv=False)
    assert np.max(np.abs(s_tiny_np - true_s) / true_s) < 1e-2

    h12 = np.zeros((12, 12), dtype=np.float64)
    for blk in range(3):
        h12[4 * blk : 4 * (blk + 1), 4 * blk : 4 * (blk + 1)] = h4
    true_s_sub = np.array([1e-20, 1e-24, 1e-29, 1e-33], dtype=np.float64)
    d12x4 = np.zeros((12, 4), dtype=np.float64)
    for k_idx in range(4):
        d12x4[4 * (k_idx % 3) + (k_idx // 3), k_idx] = true_s_sub[k_idx]
    a_sub = h12 @ d12x4 @ h4.T
    s_sub_np = np.linalg.svd(a_sub, compute_uv=False)
    assert np.max(np.abs(s_sub_np - true_s_sub) / true_s_sub) < 1e-2

    tol_mid = 2e-13
    tol_tiny = 1e-15
    fx.append(
        make_fixture(
            id="linalg/svd_tiny_spectrum_unclamped_20x8",
            schema=SCHEMA_V2,
            upstream_package="numpy",
            upstream_version=np_ver,
            upstream_function="numpy.linalg.svd",
            operation="svd_tiny_spectrum",
            inputs={"a": arr(a_tiny, "f64"), "a_sub": arr(a_sub, "f64")},
            options={"tol_mid": tol_mid, "tol_tiny": tol_tiny},
            outputs={
                "s": arr(s_tiny_np, "f64"),
                "s_sub": arr(s_sub_np, "f64"),
                "log10_s": arr(np.log10(s_tiny_np), "f64"),
                "rank_mid": int(np.sum(s_tiny_np > tol_mid)),
                "rank_tiny": int(np.sum(s_tiny_np > tol_tiny)),
            },
            comparators={
                "s": {"kind": "close", "rtol": 1e-2, "atol": 0.0},
                "s_sub": {"kind": "close", "rtol": 1e-2, "atol": 0.0},
                "log10_s": {"kind": "close", "rtol": 1e-3, "atol": 1e-3},
                "rank_mid": {"kind": "int_exact"},
                "rank_tiny": {"kind": "int_exact"},
            },
            tolerance={"rtol": 1e-2, "atol": 0.0},
            generator=GENERATOR,
            recipe=(
                "20x8 block-Householder matrix with spectrum [1, 1e-3, 1e-6, 1e-9, 5e-13, 1e-13, 3e-14, 1e-14] "
                "(4 values below 1e-12*smax) and 12x4 ultra-small matrix [1e-20, 1e-24, 1e-29, 1e-33], "
                "checked with pure relative tolerance (atol=0.0) so zero-clamping fails immediately."
            ),
            notes="Falsifies any 1e-12*smax zero-clamping inside svd while verifying matrix_rank cutoffs.",
        )
    )

    # 4. Error cassette: singular 4x4 linear system -> Singular.
    a_sing = np.array(
        [
            [2.0, -1.0, 3.0, 1.0],
            [1.0, 4.0, -2.0, 0.5],
            [3.0, 3.0, 1.0, 1.5],   # row0 + row1
            [3.0, -6.0, 8.0, 1.5],  # 2*row0 - row1
        ],
        dtype=np.float64,
    )
    b_sing = np.array([1.0, -2.0, 5.0, 0.5], dtype=np.float64)
    fx.append(
        make_fixture(
            id="linalg/error_singular_solve",
            schema=SCHEMA_V2,
            upstream_package="numpy",
            upstream_version=np_ver,
            upstream_function="numpy.linalg.solve",
            operation="solve",
            inputs={"a": arr(a_sing, "f64"), "b": arr(b_sing, "f64")},
            options={},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category="Singular",
            generator=GENERATOR,
            recipe="numpy.linalg.solve on a rank-2 4x4 matrix raises LinAlgError (Singular matrix).",
            notes="bml.conformance.v2 error_category check for bml.core.Error.Singular.",
        )
    )
    return fx


def sci_p0_fixtures() -> list[dict[str, Any]]:
    sp_ver = package_version("scipy")
    fx: list[dict[str, Any]] = []

    # 1. Non-finite poles and limits in bml.sci (normal_ppf endpoints + lgamma poles/NaN).
    p_grid = np.array([0.0, 0.025, 0.5, 0.975, 1.0], dtype=np.float64)
    x_gamma = np.array([np.nan, -2.0, -1.0, 0.0, 0.5, 1.0, 2.5, 5.0], dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ppf_out = sps.ndtri(p_grid)
        lgamma_out = sps.gammaln(x_gamma)

    fx.append(
        make_fixture(
            id="sci/special_nonfinite_poles_and_limits",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.special.ndtri",
            operation="special_nonfinite_poles",
            inputs={
                "p": arr(p_grid, "f64"),
                "x_gamma": arr_v2(x_gamma, "f64"),
            },
            options={},
            outputs={
                "ppf": arr_v2(ppf_out, "f64"),
                "lgamma": arr_v2(lgamma_out, "f64"),
                "empty_logsumexp": scalar_v2(-np.inf, "f64"),
            },
            comparators={
                "ppf": {"kind": "close", "rtol": 1e-8, "atol": 1e-9},
                "lgamma": {"kind": "close", "rtol": 1e-10, "atol": 1e-12},
                "empty_logsumexp": {"kind": "close", **TOL_EXACT_COPY},
            },
            tolerance={"rtol": 1e-8, "atol": 1e-9},
            generator=GENERATOR,
            recipe=(
                "scipy.special.ndtri([0, 0.025, 0.5, 0.975, 1]) -> [-Inf, ..., +Inf], "
                "scipy.special.gammaln([NaN, -2, -1, 0, 0.5, 1, 2.5, 5]) -> [NaN, +Inf, +Inf, +Inf, ...], "
                "and logsumexp([]) -> -Inf."
            ),
            notes="Exact-position NaN/+Inf/-Inf mask parity on special-function poles and limits.",
        )
    )

    # 2. Error cassette: normal_ppf(1.25) out of [0, 1] domain -> InvalidConfig.
    fx.append(
        make_fixture(
            id="sci/error_normal_ppf_domain",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.special.ndtri",
            operation="normal_ppf",
            inputs={"p": arr(np.array([0.25, 1.25], dtype=np.float64), "f64")},
            options={},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category="InvalidConfig",
            generator=GENERATOR,
            recipe="normal_ppf(1.25) outside [0, 1] fails with bml.core.Error.InvalidConfig.",
            notes="bml.conformance.v2 error_category check for domain validation.",
        )
    )
    return fx


def pipeline_p0_fixtures() -> list[dict[str, Any]]:
    sk_ver = package_version("scikit-learn")
    rng = np.random.RandomState(20261230)
    x_tr = np.round(rng.normal(loc=3.0, scale=2.5, size=(16, 4)), 4)
    x_ev = np.round(rng.normal(loc=2.5, scale=2.0, size=(6, 4)), 4)
    pipe = Pipeline([("scaler", StandardScaler(with_mean=True, with_std=True))]).fit(x_tr)
    sc: StandardScaler = pipe.named_steps["scaler"]
    z_tr = np.asarray(pipe.transform(x_tr), dtype=np.float64)
    z_ev = np.asarray(pipe.transform(x_ev), dtype=np.float64)

    return [
        make_fixture(
            id="pipeline/scaler_transformer_only",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.pipeline.Pipeline",
            operation="pipeline_scaler_transformer_only",
            inputs={"X_train": arr(x_tr, "f64"), "X_eval": arr(x_ev, "f64")},
            options={"steps": ["standard_scaler"], "save_reload_check": True},
            outputs={
                "scaler_mean": arr(np.asarray(sc.mean_, dtype=np.float64), "f64"),
                "scaler_scale": arr(np.asarray(sc.scale_, dtype=np.float64), "f64"),
                "transform_train": arr(z_tr, "f64"),
                "transform_eval": arr(z_ev, "f64"),
            },
            comparators={
                "scaler_mean": {"kind": "close", **TOL_LINEAR},
                "scaler_scale": {"kind": "close", **TOL_LINEAR},
                "transform_train": {"kind": "close", **TOL_LINEAR},
                "transform_eval": {"kind": "close", **TOL_LINEAR},
            },
            tolerance=TOL_LINEAR,
            generator=GENERATOR,
            recipe=(
                "Transformer-only Pipeline([('scaler', StandardScaler())]).fit(X_train).transform(X_eval) "
                "with BMML (estimator==2) bit-identical save/reload verification."
            ),
            notes="Verifies Wave P0 fix for previously unreachable FittedPipeline.transform.",
            metadata={
                "save_reload": {
                    "required": True,
                    "expectation": "bit_identical",
                    "fields_checked": ["scaler_mean", "scaler_scale", "transform_train", "transform_eval"],
                }
            },
        )
    ]


def ml_p0_fixtures() -> list[dict[str, Any]]:
    sk_ver = package_version("scikit-learn")
    fx: list[dict[str, Any]] = []

    # 1. HistGradientBoostingRegressor with native NaN routing against scikit-learn 1.10.0.
    rng_reg = np.random.RandomState(4201)
    n_reg = 64
    x_reg = np.round(rng_reg.uniform(-3.0, 3.0, size=(n_reg, 4)), 4)
    # Ensure distinct finite values per column so midpoint bin thresholds are 100% identical!
    for j in range(4):
        x_reg[:, j] += np.arange(n_reg, dtype=np.float64) * 1e-4
    nan_rows_0 = np.arange(0, n_reg, 5)
    nan_rows_2 = np.arange(2, n_reg, 6)
    x_reg[nan_rows_0, 0] = np.nan
    x_reg[nan_rows_2, 2] = np.nan
    y_reg = (
        np.where(np.isnan(x_reg[:, 0]), 4.5, 2.2 * x_reg[:, 0] - 0.4 * (x_reg[:, 0] ** 2))
        + 1.5 * x_reg[:, 1]
        + np.where(np.isnan(x_reg[:, 2]), -3.2, 0.9 * x_reg[:, 2])
        - 0.35 * x_reg[:, 3]
    )
    x_reg_ev = np.round(rng_reg.uniform(-2.5, 2.5, size=(16, 4)), 4)
    x_reg_ev[[1, 6, 11], 0] = np.nan
    x_reg_ev[[3, 9, 14], 2] = np.nan
    y_reg_ev = (
        np.where(np.isnan(x_reg_ev[:, 0]), 4.5, 2.2 * x_reg_ev[:, 0] - 0.4 * (x_reg_ev[:, 0] ** 2))
        + 1.5 * x_reg_ev[:, 1]
        + np.where(np.isnan(x_reg_ev[:, 2]), -3.2, 0.9 * x_reg_ev[:, 2])
        - 0.35 * x_reg_ev[:, 3]
    )

    hgb_reg = HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=20,
        learning_rate=0.1,
        max_leaf_nodes=6,
        max_depth=3,
        min_samples_leaf=8,
        l2_regularization=0.5,
        max_bins=255,
        early_stopping=False,
        random_state=0,
    ).fit(x_reg, y_reg)
    reg_pred_tr = np.asarray(hgb_reg.predict(x_reg), dtype=np.float64)
    reg_pred_ev = np.asarray(hgb_reg.predict(x_reg_ev), dtype=np.float64)
    reg_score_ev = float(hgb_reg.score(x_reg_ev, y_reg_ev))

    fx.append(
        make_fixture(
            id="ml/hist_gbdt_regressor_nan_routing",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.ensemble.HistGradientBoostingRegressor",
            operation="hist_gbdt_regressor",
            inputs={
                "X_train": arr_v2(x_reg, "f64"),
                "y_train": arr(y_reg, "f64"),
                "X_eval": arr_v2(x_reg_ev, "f64"),
                "y_eval": arr(y_reg_ev, "f64"),
            },
            options={
                "n_estimators": 20,
                "learning_rate": 0.1,
                "max_leaves": 6,
                "max_depth": 3,
                "min_samples_leaf": 8,
                "l2_regularization": 0.5,
                "max_bins": 255,
            },
            outputs={
                "train_predict": arr(reg_pred_tr, "f64"),
                "predict": arr(reg_pred_ev, "f64"),
                "score": scalar(reg_score_ev, "f64"),
                "n_iter": int(hgb_reg.n_iter_),
            },
            comparators={
                "train_predict": {"kind": "close", **TOL_HGB},
                "predict": {"kind": "close", **TOL_HGB},
                "score": {"kind": "close", **TOL_HGB},
                "n_iter": {"kind": "int_exact"},
            },
            tolerance=TOL_HGB,
            generator=GENERATOR,
            recipe=(
                "HistGradientBoostingRegressor(max_iter=20, learning_rate=0.1, max_leaf_nodes=6, "
                "max_depth=3, min_samples_leaf=8, l2_regularization=0.5, early_stopping=False) "
                "on 64x4 X_train with informative NaN missingness, plus fit_par and BMW3 reload check."
            ),
            notes="Second-order Newton histogram GBDT regression with learned NaN routing.",
        )
    )

    # 2. HistGradientBoostingClassifier (binary log-loss + NaN routing) against scikit-learn 1.10.0.
    rng_clf = np.random.RandomState(4202)
    n_clf = 72
    x_clf = np.round(rng_clf.uniform(-3.0, 3.0, size=(n_clf, 4)), 4)
    for j in range(4):
        x_clf[:, j] += np.arange(n_clf, dtype=np.float64) * 1e-4
    x_clf[np.arange(1, n_clf, 6), 0] = np.nan
    x_clf[np.arange(3, n_clf, 7), 1] = np.nan
    logit_tr = (
        np.where(np.isnan(x_clf[:, 0]), 2.4, 1.8 * x_clf[:, 0])
        + np.where(np.isnan(x_clf[:, 1]), -2.2, -1.4 * x_clf[:, 1])
        + 0.8 * x_clf[:, 2]
        - 0.4 * x_clf[:, 3]
    )
    y_clf = (logit_tr > 0.0).astype(np.int64)

    x_clf_ev = np.round(rng_clf.uniform(-2.5, 2.5, size=(18, 4)), 4)
    x_clf_ev[[0, 7, 13], 0] = np.nan
    x_clf_ev[[2, 10, 16], 1] = np.nan
    logit_ev = (
        np.where(np.isnan(x_clf_ev[:, 0]), 2.4, 1.8 * x_clf_ev[:, 0])
        + np.where(np.isnan(x_clf_ev[:, 1]), -2.2, -1.4 * x_clf_ev[:, 1])
        + 0.8 * x_clf_ev[:, 2]
        - 0.4 * x_clf_ev[:, 3]
    )
    y_clf_ev = (logit_ev > 0.0).astype(np.int64)

    hgb_clf = HistGradientBoostingClassifier(
        max_iter=20,
        learning_rate=0.1,
        max_leaf_nodes=6,
        max_depth=3,
        min_samples_leaf=8,
        l2_regularization=0.5,
        max_bins=255,
        early_stopping=False,
        random_state=0,
    ).fit(x_clf, y_clf)
    clf_raw = np.asarray(hgb_clf.decision_function(x_clf_ev), dtype=np.float64).reshape(-1, 1)
    clf_proba = np.asarray(hgb_clf.predict_proba(x_clf_ev), dtype=np.float64)
    clf_pred = np.asarray(hgb_clf.predict(x_clf_ev), dtype=np.int64)
    clf_score = float(hgb_clf.score(x_clf_ev, y_clf_ev))

    fx.append(
        make_fixture(
            id="ml/hist_gbdt_classifier_binary_nan",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.ensemble.HistGradientBoostingClassifier",
            operation="hist_gbdt_classifier",
            inputs={
                "X_train": arr_v2(x_clf, "f64"),
                "y_train": arr(y_clf, "i64"),
                "X_eval": arr_v2(x_clf_ev, "f64"),
                "y_eval": arr(y_clf_ev, "i64"),
            },
            options={
                "n_estimators": 20,
                "learning_rate": 0.1,
                "max_leaves": 6,
                "max_depth": 3,
                "min_samples_leaf": 8,
                "l2_regularization": 0.5,
                "max_bins": 255,
            },
            outputs={
                "classes": arr(np.asarray(hgb_clf.classes_, dtype=np.int64), "i64"),
                "decision_function": arr(clf_raw, "f64"),
                "predict_proba": arr(clf_proba, "f64"),
                "predict": arr(clf_pred, "i64"),
                "score": scalar(clf_score, "f64"),
            },
            comparators={
                "classes": {"kind": "int_exact"},
                "decision_function": {"kind": "close", **TOL_HGB},
                "predict_proba": {"kind": "close", **TOL_HGB},
                "predict": {"kind": "int_exact"},
                "score": {"kind": "close", **TOL_HGB},
            },
            tolerance=TOL_HGB,
            generator=GENERATOR,
            recipe=(
                "HistGradientBoostingClassifier(max_iter=20, learning_rate=0.1, max_leaf_nodes=6, "
                "max_depth=3, min_samples_leaf=8, l2_regularization=0.5, early_stopping=False) "
                "on 72x4 binary dataset with NaN features, plus fit_par and BMW3 reload check."
            ),
            notes="Second-order Newton binary log-loss histogram GBDT with calibrated predict_proba.",
        )
    )

    # 3. Heterogeneous ColumnTransformer + FeaturePipeline (NaN imputation + OHE + MinMax + Ridge).
    rng_ct = np.random.RandomState(4203)
    n_ct = 36
    col0 = np.round(rng_ct.normal(10.0, 3.0, size=n_ct), 4)
    col1 = np.round(rng_ct.normal(-2.0, 1.5, size=n_ct), 4)
    col2 = np.array([10.0, 20.0, 30.0] * (n_ct // 3), dtype=np.float64)
    col3 = np.round(np.linspace(5.0, 50.0, n_ct), 4)
    col4 = np.round(rng_ct.uniform(-100.0, 100.0, size=n_ct), 4)  # dropped noise column
    x_ct = np.column_stack([col0, col1, col2, col3, col4])
    x_ct[[1, 8, 17, 29], 0] = np.nan
    x_ct[[3, 14, 25], 1] = np.nan
    cat_effect = np.where(col2 == 10.0, 1.5, np.where(col2 == 20.0, -0.8, 2.4))
    y_ct = (
        0.6 * np.where(np.isnan(x_ct[:, 0]), 10.0, x_ct[:, 0])
        - 1.1 * np.where(np.isnan(x_ct[:, 1]), -2.0, x_ct[:, 1])
        + cat_effect
        + 0.08 * col3
        + 0.5
    )

    x_ct_ev = np.array(
        [
            [np.nan, -1.5, 10.0, 15.0, 77.0],
            [12.0, np.nan, 20.0, 35.0, -44.0],
            [8.5, -3.0, 30.0, 5.0, 12.0],
            [14.0, 0.5, 99.0, 50.0, -9.0],  # unseen category 99 -> all-zero OHE
            [9.2, -2.2, 20.0, 27.5, 0.0],
            [np.nan, np.nan, 30.0, 40.0, 33.0],
        ],
        dtype=np.float64,
    )
    y_ct_ev = np.array([10.5, 11.2, 11.8, 12.4, 9.8, 13.1], dtype=np.float64)

    ct_sk = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                [0, 1],
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [2]),
            ("mm", MinMaxScaler(feature_range=(0.0, 1.0)), [3]),
        ],
        remainder="drop",
    )
    pipe_sk = Pipeline([("ct", ct_sk), ("ridge", Ridge(alpha=0.5, fit_intercept=True))]).fit(x_ct, y_ct)
    z_ct_tr = np.asarray(pipe_sk.named_steps["ct"].transform(x_ct), dtype=np.float64)
    z_ct_ev = np.asarray(pipe_sk.named_steps["ct"].transform(x_ct_ev), dtype=np.float64)
    ct_pred = np.asarray(pipe_sk.predict(x_ct_ev), dtype=np.float64)
    ct_score = float(pipe_sk.score(x_ct_ev, y_ct_ev))

    fx.append(
        make_fixture(
            id="ml/column_transformer_feature_pipeline",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.compose.ColumnTransformer",
            operation="column_transformer_feature_pipeline",
            inputs={
                "X_train": arr_v2(x_ct, "f64"),
                "y_train": arr(y_ct, "f64"),
                "X_eval": arr_v2(x_ct_ev, "f64"),
                "y_eval": arr(y_ct_ev, "f64"),
            },
            options={"ridge_alpha": 0.5},
            outputs={
                "transformed_train": arr(z_ct_tr, "f64"),
                "transformed_eval": arr(z_ct_ev, "f64"),
                "predict": arr(ct_pred, "f64"),
                "score": scalar(ct_score, "f64"),
                "n_features_out": int(z_ct_ev.shape[1]),
            },
            comparators={
                "transformed_train": {"kind": "close", **TOL_LINEAR},
                "transformed_eval": {"kind": "close", **TOL_LINEAR},
                "predict": {"kind": "close", **TOL_LINEAR},
                "score": {"kind": "close", **TOL_LINEAR},
                "n_features_out": {"kind": "int_exact"},
            },
            tolerance=TOL_LINEAR,
            generator=GENERATOR,
            recipe=(
                "ColumnTransformer([('num', SimpleImputer(median)->StandardScaler, [0,1]), "
                "('cat', OneHotEncoder(handle_unknown='ignore'), [2]), ('mm', MinMaxScaler(), [3])], "
                "remainder='drop') -> Ridge(alpha=0.5) on 36x5 heterogeneous table with NaNs and unseen eval category."
            ),
            notes="Exercises open composable ColumnTransformer and FeaturePipeline (both supervised and transformer-only).",
        )
    )

    # 4. Error cassette: single-class targets in HistGradientBoostingClassifier -> InvalidLabels.
    x_err = np.arange(1.0, 25.0, dtype=np.float64).reshape(8, 3)
    y_err = np.ones(8, dtype=np.int64)
    fx.append(
        make_fixture(
            id="ml/error_single_class_classifier",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.ensemble.HistGradientBoostingClassifier",
            operation="hist_gbdt_classifier",
            inputs={"X_train": arr(x_err, "f64"), "y_train": arr(y_err, "i64")},
            options={
                "n_estimators": 10,
                "learning_rate": 0.1,
                "max_leaves": 4,
                "max_depth": 2,
                "min_samples_leaf": 2,
                "l2_regularization": 0.0,
                "max_bins": 255,
            },
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category="InvalidLabels",
            generator=GENERATOR,
            recipe="Classifier fit on single-class target vector y=[1,...,1] fails with InvalidLabels.",
            notes="bml.conformance.v2 error_category check for bml.core.Error.InvalidLabels.",
        )
    )
    return fx


def write_additive(fixtures: list[dict[str, Any]], fixtures_dir: Path | None = None) -> int:
    base = Path(fixtures_dir) if fixtures_dir is not None else FIXTURES_DIR
    count = 0
    for fixture in fixtures:
        module, case = fixture["id"].split("/", 1)
        module_dir = base / module
        module_dir.mkdir(parents=True, exist_ok=True)
        path = module_dir / f"{case}.json"
        text = json.dumps(fixture, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
        path.write_text(text, encoding="utf-8", newline="\n")
        count += 1
    return count


def main() -> int:
    groups = [
        ("array", array_p0_fixtures()),
        ("linalg", linalg_p0_fixtures()),
        ("sci", sci_p0_fixtures()),
        ("pipeline", pipeline_p0_fixtures()),
        ("ml", ml_p0_fixtures()),
    ]
    total = 0
    for mod, fxs in groups:
        n = write_additive(fxs)
        total += n
        print(f"[{mod}] wrote {n} Wave P0 v2 fixtures")
    print(f"TOTAL {total} Wave P0 v2 fixtures written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
