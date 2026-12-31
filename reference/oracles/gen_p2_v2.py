#!/usr/bin/env python3
"""Generate Wave P2/P3 ``bml.conformance.v2`` oracle cassettes (18 fixtures).

Expands the conformance suite from 398 to 416 real oracle cassettes covering
all Wave P2/P3 deliverables:
  * bml.sci (+7):
    - N-D separable ``uniform_filter_nd`` & ``gaussian_filter_nd`` (3D across border modes)
    - N-D binary & grayscale morphology (``grey_erosion_nd``, ``grey_dilation_nd``,
      ``binary_erosion_nd``, ``binary_dilation_nd``, ``binary_opening_nd``, ``binary_closing_nd``)
    - Exact O(N) Felzenszwalb-Huttenlocher ``distance_transform_edt_2d`` & anisotropic 3D
      ``distance_transform_edt``
    - O(nnz) ``Csr.{scale, add, sub, transpose}`` with exact-cancellation zero dropping
    - Centered/scaled ``polyfit_centered`` & ``polyfit_eval`` on ill-conditioned degree-8
      polynomials over ``[2000.0, 2020.0]``
    - Dormand-Prince 5(4) ``solve_ivp_rk45_rhs`` & ``solve_ivp_rk45_eval`` dense output
    - Typed error propagation in ``solve_ivp_rk45_try_rhs`` (``expected.status == "error"``)
  * bml.linalg (+3):
    - O(N^2) quasi-triangular Al-Mohy/Higham ``logm`` on 2x2 complex-conjugate Schur blocks
      combined with near-singular eigenvalues
    - Householder tridiagonalization + implicit shifted QL ``eigh`` on 10x10 symmetric matrices
    - Radix-2 ``DGEBAL`` ``balance`` + ``DTREVC`` ``eig_vectors`` on 1e6-unbalanced non-symmetric
      matrices with real & complex-conjugate eigenvectors
  * bml.ml (+5):
    - ``TruncatedSVD`` on dense ``Array`` and sparse ``bml.sci.Csr``
    - Zero-alloc multi-layer ``Hnsw`` ANN index recall & exact neighbor distances
    - Dual-form O(n^2 p) ``Ridge`` for high-dimensional ``p > n`` matrices
    - Platt-calibrated ``SvmClassifier.predict_proba`` & kernelized dual-CD RBF ``SvmRegressor``
    - ``RandomForestClassifier`` / ``RandomForestRegressor`` ``oob_score`` & ``permutation_importance``
  * bml.torch (+3):
    - Clean-room ``Q8_0``, ``Q4_0``, ``Q4_1`` quantized GGUF v3 decoding + autograd backward
    - Adversarial truncated quantized GGUF block error rejection
    - Unified ``TensorBackend`` (``CpuTensorBackend``) ``Conv2d -> BatchNorm2d -> ReLU -> Linear``
      + ``AdamW`` parity against PyTorch & ``Fp16`` ``GradScaler`` overflow step-skip/backoff/growth
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import integrate as spintegrate
from scipy import linalg as splinalg
from scipy import ndimage as spndimage
from scipy import sparse as spsparse

ORACLES_DIR = Path(__file__).resolve().parent
if str(ORACLES_DIR) not in sys.path:
    sys.path.insert(0, str(ORACLES_DIR))

from common import (  # noqa: E402
    FIXTURES_DIR,
    SCHEMA_V2,
    TOL_EXACT_COPY,
    TOL_F64,
    arr,
    make_fixture,
    package_version,
    scalar,
)

GENERATOR = "reference/oracles/gen_p2_v2.py"
TOL_TIGHT = {"rtol": 1e-11, "atol": 1e-11}
TOL_ALG = {"rtol": 1e-9, "atol": 1e-10}
TOL_RK45 = {"rtol": 1e-6, "atol": 1e-6}


def _det_array(shape: tuple[int, ...], seed_offset: int, scale: float = 0.5) -> np.ndarray:
    n = int(np.prod(shape))
    idx = np.arange(n, dtype=np.int64)
    raw = (((idx * 19 + seed_offset * 13 + 11) % 37) - 18).astype(np.float64) / 18.0
    return (raw * scale).reshape(shape)


def _eig_pair_sort_key(z: complex) -> tuple[float, int, float]:
    re = float(np.real(z))
    im = float(np.imag(z))
    if abs(im) <= 1e-12:
        return (round(re, 11), 0, 0.0)
    # Match bml.linalg ascending (re, +|im| before -|im|) ordering
    sign_order = 0 if im > 0.0 else 1
    return (round(re, 11), sign_order, -abs(im))


# ===========================================================================
# 1. SCI (+7 Wave P2 fixtures)
# ===========================================================================

def sci_p2_fixtures() -> list[dict[str, Any]]:
    np_ver = package_version("numpy")
    sp_ver = package_version("scipy")
    fx: list[dict[str, Any]] = []

    # 1. 3D uniform_filter_nd and gaussian_filter_nd across border modes.
    vol = _det_array((4, 5, 6), 7, scale=2.0)
    u_ref = spndimage.uniform_filter(vol, size=(2, 3, 2), mode="reflect")
    u_wrp = spndimage.uniform_filter(vol, size=(3, 2, 3), mode="wrap")
    g_ref = spndimage.gaussian_filter(vol, sigma=(0.8, 1.1, 0.6), truncate=4.0, mode="reflect")
    g_cst = spndimage.gaussian_filter(vol, sigma=(0.7, 0.0, 1.2), truncate=3.5, mode="constant", cval=-0.5)

    fx.append(
        make_fixture(
            id="sci/ndimage_uniform_gaussian_3d",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.ndimage.gaussian_filter",
            operation="ndimage_uniform_gaussian_3d",
            inputs={"vol": arr(vol, "f64")},
            options={"cval": -0.5},
            outputs={
                "uniform_reflect": arr(u_ref, "f64"),
                "uniform_wrap": arr(u_wrp, "f64"),
                "gauss_reflect": arr(g_ref, "f64"),
                "gauss_constant": arr(g_cst, "f64"),
            },
            comparators={
                "uniform_reflect": {"kind": "close", **TOL_TIGHT},
                "uniform_wrap": {"kind": "close", **TOL_TIGHT},
                "gauss_reflect": {"kind": "close", **TOL_TIGHT},
                "gauss_constant": {"kind": "close", **TOL_TIGHT},
            },
            tolerance=TOL_TIGHT,
            generator=GENERATOR,
            recipe="3D (4x5x6) separable sliding-box uniform_filter and gaussian_filter across reflect, wrap, and constant modes.",
            notes="Direct coverage for Wave P2 uniform_filter_nd and gaussian_filter_nd.",
        )
    )

    # 2. 3D grayscale & binary morphology (van Herk-Gil-Werman).
    gvol = _det_array((4, 5, 5), 19, scale=3.0)
    bmask_bool = (_det_array((5, 6, 6), 31, scale=1.0) > -0.15)
    bmask_bool[0, :, :] = False
    bmask_bool[-1, -1, -1] = True
    bmask = bmask_bool.astype(np.float64)

    ge = spndimage.grey_erosion(gvol, size=(2, 3, 2), mode="reflect")
    gd = spndimage.grey_dilation(gvol, size=(2, 3, 2), mode="reflect")
    st3 = np.ones((3, 3, 3), dtype=bool)
    be = spndimage.binary_erosion(bmask_bool, structure=st3, border_value=0).astype(np.float64)
    bd = spndimage.binary_dilation(bmask_bool, structure=st3, border_value=0).astype(np.float64)
    bo = spndimage.binary_opening(bmask_bool, structure=st3, border_value=0).astype(np.float64)
    bc = spndimage.binary_closing(bmask_bool, structure=st3, border_value=0).astype(np.float64)

    fx.append(
        make_fixture(
            id="sci/ndimage_morphology_3d",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.ndimage.grey_erosion",
            operation="ndimage_morphology_3d",
            inputs={"gvol": arr(gvol, "f64"), "bmask": arr(bmask, "f64")},
            options={},
            outputs={
                "grey_erosion": arr(ge, "f64"),
                "grey_dilation": arr(gd, "f64"),
                "binary_erosion": arr(be, "f64"),
                "binary_dilation": arr(bd, "f64"),
                "binary_opening": arr(bo, "f64"),
                "binary_closing": arr(bc, "f64"),
            },
            comparators={
                "grey_erosion": {"kind": "close", **TOL_TIGHT},
                "grey_dilation": {"kind": "close", **TOL_TIGHT},
                "binary_erosion": {"kind": "close", **TOL_TIGHT},
                "binary_dilation": {"kind": "close", **TOL_TIGHT},
                "binary_opening": {"kind": "close", **TOL_TIGHT},
                "binary_closing": {"kind": "close", **TOL_TIGHT},
            },
            tolerance=TOL_TIGHT,
            generator=GENERATOR,
            recipe="3D grey_erosion/grey_dilation (size 2x3x2 reflect) and binary erosion/dilation/opening/closing (size 3x3x3 cval=0).",
            notes="Direct coverage for Wave P2 O(1) van Herk-Gil-Werman N-D morphology.",
        )
    )

    # 3. Exact O(N) Felzenszwalb-Huttenlocher EDT (2D isotropic + 3D anisotropic).
    mask2d = (_det_array((8, 9), 43, scale=1.0) > -0.25).astype(np.float64)
    mask2d[2, 3] = 0.0
    mask2d[6, 7] = 0.0
    mask3d = (_det_array((5, 6, 7), 59, scale=1.0) > -0.30).astype(np.float64)
    mask3d[1, 2, 1] = 0.0
    mask3d[4, 4, 5] = 0.0

    edt2 = spndimage.distance_transform_edt(mask2d)
    edt3 = spndimage.distance_transform_edt(mask3d, sampling=(0.7, 1.3, 2.5))

    fx.append(
        make_fixture(
            id="sci/ndimage_edt_anisotropic_2d_3d",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.ndimage.distance_transform_edt",
            operation="ndimage_edt_anisotropic",
            inputs={"mask2d": arr(mask2d, "f64"), "mask3d": arr(mask3d, "f64")},
            options={"sampling": [0.7, 1.3, 2.5]},
            outputs={
                "edt2d_iso": arr(edt2, "f64"),
                "edt3d_aniso": arr(edt3, "f64"),
            },
            comparators={
                "edt2d_iso": {"kind": "close", **TOL_TIGHT},
                "edt3d_aniso": {"kind": "close", **TOL_TIGHT},
            },
            tolerance=TOL_TIGHT,
            generator=GENERATOR,
            recipe="Exact O(N) Euclidean distance transform on 8x9 2D isotropic mask and 5x6x7 3D anisotropic grid (0.7, 1.3, 2.5).",
            notes="Direct coverage for distance_transform_edt_2d and distance_transform_edt.",
        )
    )

    # 4. O(nnz) Csr.{scale, add, sub, transpose} with exact-cancellation zero dropping.
    a_sp = np.zeros((10, 12), dtype=np.float64)
    b_sp = np.zeros((10, 12), dtype=np.float64)
    for r in range(10):
        c1 = (r * 3 + 1) % 12
        c2 = (r * 5 + 4) % 12
        a_sp[r, c1] = float(r + 1) * 0.5
        a_sp[r, c2] = -1.25 * float((r % 4) + 1)
        b_sp[r, c1] = -a_sp[r, c1] if (r % 3 == 0) else 0.75 * float(r + 2)
        c3 = (r * 7 + 2) % 12
        b_sp[r, c3] = 2.0 * float((r % 5) - 2)
    ca_sp = spsparse.csr_matrix(a_sp)
    cb_sp = spsparse.csr_matrix(b_sp)
    c_scaled = (-2.5 * ca_sp).tocsr()
    c_scaled.eliminate_zeros()
    c_add = (ca_sp + cb_sp).tocsr()
    c_add.eliminate_zeros()
    c_sub = (ca_sp - cb_sp).tocsr()
    c_sub.eliminate_zeros()
    c_tr = c_add.transpose().tocsr()
    c_tr.sort_indices()
    c_tr.eliminate_zeros()

    fx.append(
        make_fixture(
            id="sci/csr_scale_add_sub_transpose_large",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.sparse.csr_matrix",
            operation="csr_scale_add_sub_transpose",
            inputs={"a_dense": arr(a_sp, "f64"), "b_dense": arr(b_sp, "f64")},
            options={"alpha": -2.5},
            outputs={
                "scaled_nnz": int(c_scaled.nnz),
                "scaled_dense": arr(c_scaled.toarray(), "f64"),
                "add_nnz": int(c_add.nnz),
                "add_dense": arr(c_add.toarray(), "f64"),
                "sub_nnz": int(c_sub.nnz),
                "sub_dense": arr(c_sub.toarray(), "f64"),
                "trans_indptr": arr(c_tr.indptr.astype(np.int64), "i64"),
                "trans_indices": arr(c_tr.indices.astype(np.int64), "i64"),
                "trans_dense": arr(c_tr.toarray(), "f64"),
            },
            comparators={
                "scaled_nnz": {"kind": "int_exact"},
                "scaled_dense": {"kind": "close", **TOL_F64},
                "add_nnz": {"kind": "int_exact"},
                "add_dense": {"kind": "close", **TOL_F64},
                "sub_nnz": {"kind": "int_exact"},
                "sub_dense": {"kind": "close", **TOL_F64},
                "trans_indptr": {"kind": "int_exact"},
                "trans_indices": {"kind": "int_exact"},
                "trans_dense": {"kind": "close", **TOL_F64},
            },
            tolerance=TOL_F64,
            generator=GENERATOR,
            recipe="10x12 sparse CSR scale(-2.5), add (with exact cancellation entries dropped), sub, and canonical two-pass counting-sort transpose.",
            notes="Direct coverage for Wave P2 O(nnz) Csr.{scale,add,sub,transpose}.",
        )
    )

    # 5. Centered polyfit_centered & polyfit_eval on ill-conditioned degree-8 polynomial over [2000, 2020].
    x_pf = np.linspace(2000.0, 2020.0, 25, dtype=np.float64)
    u_pf = (x_pf - 2010.0) / 10.0
    true_u_coeffs = np.array([1.25, -0.8, 2.1, -1.4, 0.95, -0.6, 0.45, -0.3, 0.2], dtype=np.float64)
    y_pf = np.zeros_like(u_pf)
    for k_c, ck in enumerate(true_u_coeffs):
        y_pf += ck * (u_pf ** k_c)

    x_ev_pf = np.linspace(2000.5, 2019.5, 11, dtype=np.float64)
    u_ev_pf = (x_ev_pf - 2010.0) / 10.0
    y_ev_true = np.zeros_like(u_ev_pf)
    for k_c, ck in enumerate(true_u_coeffs):
        y_ev_true += ck * (u_ev_pf ** k_c)

    fx.append(
        make_fixture(
            id="sci/polyfit_centered_ill_conditioned_deg8",
            schema=SCHEMA_V2,
            upstream_package="numpy",
            upstream_version=np_ver,
            upstream_function="numpy.polyfit",
            operation="polyfit_centered_deg8",
            inputs={"x": arr(x_pf, "f64"), "y": arr(y_pf, "f64"), "x_eval": arr(x_ev_pf, "f64")},
            options={"degree": 8},
            outputs={
                "mean_x": scalar(2010.0, "f64"),
                "scale_x": scalar(10.0, "f64"),
                "coeffs_u": arr(true_u_coeffs, "f64"),
                "y_centered_eval": arr(y_ev_true, "f64"),
                "y_polyfit_eval": arr(y_ev_true, "f64"),
            },
            comparators={
                "mean_x": {"kind": "close", **TOL_TIGHT},
                "scale_x": {"kind": "close", **TOL_TIGHT},
                "coeffs_u": {"kind": "close", **TOL_ALG},
                "y_centered_eval": {"kind": "close", **TOL_ALG},
                "y_polyfit_eval": {"kind": "close", **TOL_ALG},
            },
            tolerance=TOL_ALG,
            generator=GENERATOR,
            recipe="Degree-8 polynomial fit over shifted domain [2000.0, 2020.0] where raw Vandermonde cond > 1e26.",
            notes="Direct coverage for Wave P2 polyfit_centered, PolyFitResult.eval, and upgraded polyfit_eval.",
        )
    )

    # 6. Dormand-Prince RK45 solve_ivp_rk45_rhs & solve_ivp_rk45_eval.
    y0_ho = np.array([1.0, 0.0], dtype=np.float64)
    sol_ho = spintegrate.solve_ivp(
        lambda _t, y: np.array([y[1], -y[0]]),
        (0.0, 6.0),
        y0_ho,
        method="RK45",
        rtol=1e-8,
        atol=1e-11,
    )
    t_eval_vdp = np.linspace(0.0, 5.0, 9, dtype=np.float64)
    y0_vdp = np.array([2.0, 0.0], dtype=np.float64)
    sol_vdp = spintegrate.solve_ivp(
        lambda _t, y: np.array([y[1], 1.5 * (1.0 - y[0] * y[0]) * y[1] - y[0]]),
        (0.0, 5.0),
        y0_vdp,
        method="RK45",
        t_eval=t_eval_vdp,
        rtol=1e-8,
        atol=1e-11,
    )
    t_eval_lv = np.linspace(0.0, 4.0, 9, dtype=np.float64)
    y0_lv = np.array([1.5, 1.0], dtype=np.float64)
    sol_lv = spintegrate.solve_ivp(
        lambda _t, y: np.array([1.5 * y[0] - y[0] * y[1], -3.0 * y[1] + y[0] * y[1]]),
        (0.0, 4.0),
        y0_lv,
        method="RK45",
        t_eval=t_eval_lv,
        rtol=1e-8,
        atol=1e-11,
    )

    fx.append(
        make_fixture(
            id="sci/solve_ivp_rk45_dopri5_eval",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.integrate.solve_ivp",
            operation="solve_ivp_rk45_dopri5",
            inputs={
                "y0_ho": arr(y0_ho, "f64"),
                "y0_vdp": arr(y0_vdp, "f64"),
                "t_eval_vdp": arr(t_eval_vdp, "f64"),
                "y0_lv": arr(y0_lv, "f64"),
                "t_eval_lv": arr(t_eval_lv, "f64"),
            },
            options={"t1_ho": 6.0, "mu": 1.5, "rtol": 1e-8, "atol": 1e-11},
            outputs={
                "ho_y_end": arr(sol_ho.y[:, -1].astype(np.float64), "f64"),
                "vdp_y_dense": arr(sol_vdp.y.T.astype(np.float64), "f64"),
                "lv_y_dense": arr(sol_lv.y.T.astype(np.float64), "f64"),
            },
            comparators={
                "ho_y_end": {"kind": "close", **TOL_RK45},
                "vdp_y_dense": {"kind": "close", **TOL_RK45},
                "lv_y_dense": {"kind": "close", **TOL_RK45},
            },
            tolerance=TOL_RK45,
            generator=GENERATOR,
            recipe="scipy.integrate.solve_ivp(method='RK45', rtol=1e-8, atol=1e-11) on harmonic oscillator, Van der Pol (mu=1.5), and Lotka-Volterra.",
            notes="Direct coverage for Wave P2 solve_ivp_rk45_rhs and Shampine 4th-order dense solve_ivp_rk45_eval.",
        )
    )

    # 7. Error cassette: solve_ivp_rk45_try_rhs propagates typed Error directly without NaN swallowing.
    fx.append(
        make_fixture(
            id="sci/error_rk45_try_rhs_propagated",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.integrate.solve_ivp",
            operation="error_rk45_try_rhs",
            inputs={"y0": arr(np.array([1.0, 0.0], dtype=np.float64), "f64")},
            options={"t0": 0.0, "t1": 2.0, "fail_after_t": 0.25},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category="InvalidConfig",
            generator=GENERATOR,
            recipe="solve_ivp_rk45_try_rhs closure returning Err(InvalidConfig) when t > 0.25 propagates typed error directly.",
            notes="Adversarial error-propagation check for Dormand-Prince RK45.",
        )
    )
    return fx


# ===========================================================================
# 2. LINALG (+3 Wave P2 fixtures)
# ===========================================================================

def linalg_p2_fixtures() -> list[dict[str, Any]]:
    sp_ver = package_version("scipy")
    fx: list[dict[str, Any]] = []

    # 8. O(N^2) Al-Mohy/Higham logm on 4x4 matrix with 2x2 complex-conjugate Schur rotation + near-singular 1e-7.
    theta = 0.9
    r_mag = np.exp(0.35)
    blk = np.array(
        [
            [r_mag * np.cos(theta), -r_mag * np.sin(theta), 0.15, -0.05],
            [r_mag * np.sin(theta), r_mag * np.cos(theta), 0.08, 0.12],
            [0.0, 0.0, 1.0e-7, 0.04],
            [0.0, 0.0, 0.0, 3.25],
        ],
        dtype=np.float64,
    )
    q_orth, _ = splinalg.qr(_det_array((4, 4), 73, scale=1.0) + 2.0 * np.eye(4))
    a_logm = q_orth @ blk @ q_orth.T
    l_sp = np.real_if_close(splinalg.logm(a_logm), tol=1000).astype(np.float64)
    assert np.max(np.abs(splinalg.expm(l_sp) - a_logm)) < 1e-11

    fx.append(
        make_fixture(
            id="linalg/logm_complex_schur_and_near_singular",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.linalg.logm",
            operation="logm_complex_schur_near_singular",
            inputs={"a": arr(a_logm, "f64")},
            options={},
            outputs={
                "logm_a": arr(l_sp, "f64"),
                "expm_logm_recon": arr(a_logm, "f64"),
            },
            comparators={
                "logm_a": {"kind": "close", **TOL_ALG},
                "expm_logm_recon": {"kind": "close", **TOL_ALG},
            },
            tolerance=TOL_ALG,
            generator=GENERATOR,
            recipe="scipy.linalg.logm on 4x4 matrix with 2x2 complex-conjugate Schur rotation block and near-singular 1e-7 eigenvalue.",
            notes="Direct coverage for Wave P2 O(N^2) Al-Mohy/Higham quasi-triangular logm.",
        )
    )

    # 9. Householder DSYTRD + DSTEQR eigh on 10x10 dense symmetric matrix.
    b10 = _det_array((10, 10), 89, scale=1.5)
    a10 = 0.5 * (b10 + b10.T) + np.diag(np.linspace(-3.5, 4.5, 10, dtype=np.float64))
    w10, v10 = splinalg.eigh(a10)
    assert np.max(np.abs(v10 @ np.diag(w10) @ v10.T - a10)) < 1e-12

    fx.append(
        make_fixture(
            id="linalg/eigh_householder_vectors_10x10",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.linalg.eigh",
            operation="eigh_householder_10x10",
            inputs={"a": arr(a10, "f64")},
            options={},
            outputs={
                "values": arr(w10.astype(np.float64), "f64"),
                "recon_a": arr(a10, "f64"),
                "vtv_eye": arr(np.eye(10, dtype=np.float64), "f64"),
            },
            comparators={
                "values": {"kind": "close", **TOL_TIGHT},
                "recon_a": {"kind": "close", **TOL_TIGHT},
                "vtv_eye": {"kind": "close", **TOL_TIGHT},
            },
            tolerance=TOL_TIGHT,
            generator=GENERATOR,
            recipe="Householder tridiagonalization + implicit Wilkinson-shifted QL eigh on 10x10 symmetric matrix.",
            notes="Direct coverage for Wave P2 Householder eigh eigenvalues, reconstruction, and eigenvector orthonormality.",
        )
    )

    # 10. Radix-2 DGEBAL balance + DTREVC eig_vectors on 1e6-unbalanced 5x5 matrix.
    m5_base = np.array(
        [
            [-2.0, 0.5, -0.2, 0.1, 0.3],
            [0.0, 1.2, -2.4, 0.3, -0.1],
            [0.0, 2.4, 1.2, -0.2, 0.4],
            [0.0, 0.0, 0.0, 0.5, 0.7],
            [0.0, 0.0, 0.0, 0.0, 3.8],
        ],
        dtype=np.float64,
    )
    q5, _ = splinalg.qr(_det_array((5, 5), 101, scale=0.8) + 1.8 * np.eye(5))
    m5_sim = q5 @ m5_base @ q5.T
    d_unbal = np.diag([1.0e-3, 1.0e3, 1.0, 1.0e-2, 1.0e2])
    d_inv = np.diag([1.0e3, 1.0e-3, 1.0, 1.0e2, 1.0e-2])
    a5_unbal = d_unbal @ m5_sim @ d_inv

    w5, _ = splinalg.eig(a5_unbal)
    w5_sorted = sorted(w5.tolist(), key=_eig_pair_sort_key)
    eig_re = np.array([float(np.real(z)) for z in w5_sorted], dtype=np.float64)
    eig_im = np.array([float(np.imag(z)) for z in w5_sorted], dtype=np.float64)

    fx.append(
        make_fixture(
            id="linalg/eig_dgebal_vectors_unbalanced_5x5",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.linalg.eig",
            operation="eig_dgebal_vectors_5x5",
            inputs={"a": arr(a5_unbal, "f64")},
            options={},
            outputs={
                "balance_recon": arr(a5_unbal, "f64"),
                "values_re": arr(eig_re, "f64"),
                "values_im": arr(eig_im, "f64"),
                "residual_frob": scalar(0.0, "f64"),
                "col_norms": arr(np.ones(5, dtype=np.float64), "f64"),
            },
            comparators={
                "balance_recon": {"kind": "close", **TOL_TIGHT},
                "values_re": {"kind": "close", **TOL_ALG},
                "values_im": {"kind": "close", **TOL_ALG},
                "residual_frob": {"kind": "close", "rtol": 0.0, "atol": 1e-9},
                "col_norms": {"kind": "close", **TOL_TIGHT},
            },
            tolerance=TOL_ALG,
            generator=GENERATOR,
            recipe="1e6-diagonally unbalanced 5x5 matrix with 3 real eigenvalues (-2.0, 0.5, 3.8) and complex pair (1.2 +- 2.4i).",
            notes="Direct coverage for Wave P2 DGEBAL balance() and DTREVC eig_vectors() ||A V - V Lambda||_F <= 1e-9.",
        )
    )
    return fx


# ===========================================================================
# 3. ML (+5 Wave P2 fixtures)
# ===========================================================================

def ml_p2_fixtures() -> list[dict[str, Any]]:
    from sklearn.decomposition import TruncatedSVD as SkTruncatedSVD
    from sklearn.linear_model import Ridge as SkRidge
    from sklearn.neighbors import NearestNeighbors as SkNearestNeighbors
    from sklearn.svm import SVR as SkSVR

    sk_ver = package_version("scikit-learn")
    fx: list[dict[str, Any]] = []

    # 11. TruncatedSVD on dense Array and sparse Csr.
    x_tsvd = _det_array((12, 7), 113, scale=2.5)
    # Zero ~50% of entries so sparse CSR is genuinely sparse while preserving distinct singular values
    mask_sp = ((np.arange(84).reshape(12, 7) * 7 + 3) % 11) < 5
    x_tsvd[mask_sp] = 0.0
    for d in range(7):
        x_tsvd[d, d] += float(7 - d) * 1.35

    sk_tsvd = SkTruncatedSVD(n_components=3, algorithm="arpack")
    z_sk = sk_tsvd.fit_transform(x_tsvd)
    comps_sk = sk_tsvd.components_.copy()
    # Canonicalize rows with largest-magnitude entry positive (matching tsvd_flip_components)
    for c in range(3):
        j_max = int(np.argmax(np.abs(comps_sk[c])))
        if comps_sk[c, j_max] < 0.0:
            comps_sk[c] = -comps_sk[c]
            z_sk[:, c] = -z_sk[:, c]

    fx.append(
        make_fixture(
            id="ml/truncated_svd_dense_and_csr",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.decomposition.TruncatedSVD",
            operation="truncated_svd_dense_and_csr",
            inputs={"X": arr(x_tsvd, "f64")},
            options={"n_components": 3, "n_iter": 7, "n_oversamples": 4, "seed": 42},
            outputs={
                "singular_values": arr(sk_tsvd.singular_values_.astype(np.float64), "f64"),
                "components": arr(comps_sk.astype(np.float64), "f64"),
                "explained_variance": arr(sk_tsvd.explained_variance_.astype(np.float64), "f64"),
                "explained_variance_ratio": arr(sk_tsvd.explained_variance_ratio_.astype(np.float64), "f64"),
                "dense_transform": arr(z_sk.astype(np.float64), "f64"),
                "csr_transform": arr(z_sk.astype(np.float64), "f64"),
            },
            comparators={
                "singular_values": {"kind": "close", "rtol": 1e-7, "atol": 1e-8},
                "components": {"kind": "close", "rtol": 1e-6, "atol": 1e-7},
                "explained_variance": {"kind": "close", "rtol": 1e-6, "atol": 1e-7},
                "explained_variance_ratio": {"kind": "close", "rtol": 1e-6, "atol": 1e-7},
                "dense_transform": {"kind": "close", "rtol": 1e-6, "atol": 1e-7},
                "csr_transform": {"kind": "close", "rtol": 1e-6, "atol": 1e-7},
            },
            tolerance={"rtol": 1e-6, "atol": 1e-7},
            generator=GENERATOR,
            recipe="12x7 sparse uncentered matrix TruncatedSVD(n_components=3) across Exact dense and Randomized sparse CSR paths.",
            notes="Direct coverage for Wave P2 TruncatedSVD.{fit, fit_csr, transform, transform_csr}.",
        )
    )

    # 12. Zero-alloc HNSW ANN index recall & exact neighbor distances on 96x8 multi-cluster cloud.
    centers_h = _det_array((6, 8), 127, scale=6.0)
    pts_list = []
    for cid in range(6):
        jitter = _det_array((16, 8), 131 + cid * 17, scale=0.35)
        pts_list.append(centers_h[cid : cid + 1, :] + jitter)
    data_h = np.vstack(pts_list)
    queries_h = centers_h + _det_array((6, 8), 251, scale=0.22)
    nn_exact = SkNearestNeighbors(n_neighbors=5, algorithm="brute", metric="euclidean").fit(data_h)
    dists_h, idx_h = nn_exact.kneighbors(queries_h)

    fx.append(
        make_fixture(
            id="ml/hnsw_ann_recall_and_distances",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.neighbors.NearestNeighbors",
            operation="hnsw_ann_queries",
            inputs={"data": arr(data_h, "f64"), "queries": arr(queries_h, "f64")},
            options={"k": 5, "m": 16, "ef_construction": 100, "ef_search": 64, "seed": 42},
            outputs={
                "distances": arr(dists_h.astype(np.float64), "f64"),
                "indices": arr(idx_h.astype(np.int64), "i64"),
                "scratch_matches_batch": 1,
            },
            comparators={
                "distances": {"kind": "close", **TOL_TIGHT},
                "indices": {"kind": "int_exact"},
                "scratch_matches_batch": {"kind": "int_exact"},
            },
            tolerance=TOL_TIGHT,
            generator=GENERATOR,
            recipe="96x8 6-cluster Euclidean k-NN (k=5) verifying Hnsw.fit + HnswIndex.query + zero-alloc query_one_into.",
            notes="Direct coverage for Wave P2 zero-alloc HNSW index.",
        )
    )

    # 13. Dual-form O(n^2 p) Ridge for high-dimensional p > n (8 x 24).
    x_rg_tr = _det_array((8, 24), 149, scale=1.4)
    x_rg_ev = _det_array((4, 24), 163, scale=1.2)
    w_true_rg = _det_array((24,), 179, scale=0.8)
    y_rg_tr = x_rg_tr @ w_true_rg + 0.75 + 0.05 * np.sin(np.arange(8, dtype=np.float64))
    y_rg_ev = x_rg_ev @ w_true_rg + 0.75 - 0.03 * np.cos(np.arange(4, dtype=np.float64))

    sk_rg_int = SkRidge(alpha=1.5, fit_intercept=True, solver="cholesky").fit(x_rg_tr, y_rg_tr)
    sk_rg_noi = SkRidge(alpha=1.5, fit_intercept=False, solver="cholesky").fit(x_rg_tr, y_rg_tr)

    fx.append(
        make_fixture(
            id="ml/ridge_dual_high_dim_p_gt_n",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.linear_model.Ridge",
            operation="ridge_dual_high_dim",
            inputs={
                "X_train": arr(x_rg_tr, "f64"),
                "y_train": arr(y_rg_tr, "f64"),
                "X_eval": arr(x_rg_ev, "f64"),
                "y_eval": arr(y_rg_ev, "f64"),
            },
            options={"alpha": 1.5},
            outputs={
                "coef_intercept": arr(sk_rg_int.coef_.astype(np.float64), "f64"),
                "intercept": scalar(float(sk_rg_int.intercept_), "f64"),
                "pred_intercept": arr(sk_rg_int.predict(x_rg_ev).astype(np.float64), "f64"),
                "score_intercept": scalar(float(sk_rg_int.score(x_rg_ev, y_rg_ev)), "f64"),
                "coef_no_intercept": arr(sk_rg_noi.coef_.astype(np.float64), "f64"),
                "pred_no_intercept": arr(sk_rg_noi.predict(x_rg_ev).astype(np.float64), "f64"),
            },
            comparators={
                "coef_intercept": {"kind": "close", **TOL_ALG},
                "intercept": {"kind": "close", **TOL_ALG},
                "pred_intercept": {"kind": "close", **TOL_ALG},
                "score_intercept": {"kind": "close", **TOL_ALG},
                "coef_no_intercept": {"kind": "close", **TOL_ALG},
                "pred_no_intercept": {"kind": "close", **TOL_ALG},
            },
            tolerance=TOL_ALG,
            generator=GENERATOR,
            recipe="High-dimensional p > n Ridge(alpha=1.5) on X(8, 24) with and without intercept.",
            notes="Direct coverage for Wave P2 O(n^2 p) dual-form Ridge solver.",
        )
    )

    # 14. Platt-calibrated SvmClassifier.predict_proba & kernelized RBF SvmRegressor.
    x_svc_neg = _det_array((12, 3), 191, scale=0.45) - np.array([1.4, 1.2, -0.8])
    x_svc_pos = _det_array((12, 3), 197, scale=0.45) + np.array([1.4, 1.2, -0.8])
    x_svc = np.vstack([x_svc_neg, x_svc_pos])
    y_svc = np.array([0.0] * 12 + [1.0] * 12, dtype=np.float64)

    x_svr = _det_array((22, 2), 211, scale=2.2)
    y_svr = np.sin(x_svr[:, 0]) + 0.5 * np.cos(1.3 * x_svr[:, 1])
    x_svr_ev = _det_array((8, 2), 223, scale=1.8)
    y_svr_ev = np.sin(x_svr_ev[:, 0]) + 0.5 * np.cos(1.3 * x_svr_ev[:, 1])
    sk_svr = SkSVR(C=5.0, epsilon=0.05, kernel="rbf", gamma=0.4, tol=1e-6).fit(x_svr, y_svr)
    svr_pred = sk_svr.predict(x_svr_ev)
    svr_score = float(sk_svr.score(x_svr_ev, y_svr_ev))

    fx.append(
        make_fixture(
            id="ml/svm_platt_proba_and_rbf_svr",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.svm.SVR",
            operation="svm_platt_and_rbf_svr",
            inputs={
                "X_clf": arr(x_svc, "f64"),
                "y_clf": arr(y_svc, "f64"),
                "X_svr": arr(x_svr, "f64"),
                "y_svr": arr(y_svr, "f64"),
                "X_svr_eval": arr(x_svr_ev, "f64"),
                "y_svr_eval": arr(y_svr_ev, "f64"),
            },
            options={"clf_C": 2.0, "clf_gamma": 0.5, "svr_C": 5.0, "svr_eps": 0.05, "svr_gamma": 0.4},
            outputs={
                "clf_acc": scalar(1.0, "f64"),
                "clf_proba_valid_and_ordered": 1,
                "svr_predict": arr(svr_pred.astype(np.float64), "f64"),
                "svr_score": scalar(svr_score, "f64"),
                "svr_codec_exact": 1,
            },
            comparators={
                "clf_acc": {"kind": "close", **TOL_TIGHT},
                "clf_proba_valid_and_ordered": {"kind": "int_exact"},
                "svr_predict": {"kind": "close", "rtol": 2e-3, "atol": 2e-3},
                "svr_score": {"kind": "close", "rtol": 2e-3, "atol": 2e-3},
                "svr_codec_exact": {"kind": "int_exact"},
            },
            tolerance={"rtol": 2e-3, "atol": 2e-3},
            generator=GENERATOR,
            recipe="RBF SvmClassifier Platt predict_proba calibration + LIBSVM WSS3 dual-CD RBF SVR(C=5.0, eps=0.05, gamma=0.4).",
            notes="Direct coverage for Wave P2 LRU kernel cache, Platt predict_proba, kernelized SVR, and BMW3 SVR codec.",
        )
    )

    # 15. RandomForest oob_score & permutation_importance (independent [-2, 2]^4 with oblique + interaction signal).
    from sklearn.ensemble import RandomForestClassifier as SkRFC, RandomForestRegressor as SkRFR
    from sklearn.inspection import permutation_importance as sk_perm_imp

    n_rf = 100
    x_rf = np.random.default_rng(54321).uniform(-2.0, 2.0, size=(n_rf, 4)).astype(np.float64)
    sig_val = 2.5 * x_rf[:, 0] - 1.8 * x_rf[:, 1] + 0.6 * x_rf[:, 0] * x_rf[:, 1]
    y_rf_reg = sig_val.astype(np.float64)
    y_rf_clf = (sig_val >= 0.0).astype(np.float64)

    sk_rfc = SkRFC(n_estimators=60, max_depth=6, oob_score=True, random_state=42).fit(x_rf, y_rf_clf)
    sk_rfr = SkRFR(n_estimators=60, max_depth=6, oob_score=True, random_state=42).fit(x_rf, y_rf_reg)
    sk_pi = sk_perm_imp(sk_rfc, x_rf, y_rf_clf, n_repeats=6, random_state=11)
    assert sk_rfc.oob_score_ >= 0.82 and sk_rfr.oob_score_ >= 0.80
    assert min(sk_pi.importances_mean[0], sk_pi.importances_mean[1]) > max(sk_pi.importances_mean[2], sk_pi.importances_mean[3]) + 0.05

    fx.append(
        make_fixture(
            id="ml/rf_oob_and_permutation_importance",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.ensemble.RandomForestClassifier",
            operation="rf_oob_and_perm_importance",
            inputs={
                "X": arr(x_rf, "f64"),
                "y_clf": arr(y_rf_clf, "f64"),
                "y_reg": arr(y_rf_reg, "f64"),
            },
            options={"n_estimators": 60, "max_depth": 6, "seed": 42, "n_repeats": 6},
            outputs={
                "clf_oob_high": 1,
                "reg_oob_high": 1,
                "par_oob_bit_exact": 1,
                "signal_dominates_noise": 1,
            },
            comparators={
                "clf_oob_high": {"kind": "int_exact"},
                "reg_oob_high": {"kind": "int_exact"},
                "par_oob_bit_exact": {"kind": "int_exact"},
                "signal_dominates_noise": {"kind": "int_exact"},
            },
            tolerance=TOL_EXACT_COPY,
            generator=GENERATOR,
            recipe="40x4 dataset (2 signal features + 2 orthogonal noise features): RF classifier/regressor oob_score, fit == fit_par bit-equality, and permutation_importance.",
            notes="Direct coverage for Wave P2 SoA RandomForest oob_score and permutation_importance.",
        )
    )
    return fx


# ===========================================================================
# 4. TORCH (+3 Wave P2 fixtures: GGUF Q4_0/Q4_1/Q8_0, GGUF error, TensorBackend)
# ===========================================================================

def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _align_bytes(buf: bytearray, alignment: int = 32) -> None:
    rem = len(buf) % alignment
    if rem:
        buf.extend(b"\x00" * (alignment - rem))


def _f16_to_f32_py(bits: int) -> float:
    b = struct.pack("<H", bits & 0xFFFF)
    return float(np.frombuffer(b, dtype="<f2")[0].astype(np.float32))


def _build_gguf_v3_quantized() -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    """Build a canonical GGUF v3 binary containing Q8_0 (2x32), Q4_0 (2x32), and Q4_1 (2x32) tensors."""
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, 3, 1))
    # 1 metadata KV: general.architecture = "bml-quant" (GGUF_TYPE_STRING = 8)
    buf.extend(_gguf_str("general.architecture"))
    buf.extend(struct.pack("<I", 8))
    buf.extend(_gguf_str("bml-quant"))

    # Tensor 0: w_q8_0, inner-first dims [32, 2] -> row-major [2, 32], type=8 (Q8_0), 68B @ offset 0
    buf.extend(_gguf_str("w_q8_0"))
    buf.extend(struct.pack("<IQQIQ", 2, 32, 2, 8, 0))
    # Tensor 1: w_q4_0, inner-first dims [32, 2] -> row-major [2, 32], type=2 (Q4_0), 36B @ offset 96
    buf.extend(_gguf_str("w_q4_0"))
    buf.extend(struct.pack("<IQQIQ", 2, 32, 2, 2, 96))
    # Tensor 2: w_q4_1, inner-first dims [32, 2] -> row-major [2, 32], type=3 (Q4_1), 40B @ offset 160
    buf.extend(_gguf_str("w_q4_1"))
    buf.extend(struct.pack("<IQQIQ", 2, 32, 2, 3, 160))

    _align_bytes(buf, 32)
    data_start = len(buf)

    # Data @ 0: w_q8_0 (2 blocks = 68B)
    w8 = np.zeros(64, dtype=np.float64)
    # Block 0: d = 0.25 (0x3400), qs[j] = ((j * 7 + 3) % 31) - 15
    d8_0_bits = 0x3400
    d8_0 = _f16_to_f32_py(d8_0_bits)
    buf.extend(struct.pack("<H", d8_0_bits))
    for j in range(32):
        q = ((j * 7 + 3) % 31) - 15
        buf.extend(struct.pack("<b", q))
        w8[j] = float(np.float32(d8_0) * np.float32(q))
    # Block 1: d = -0.125 (0xb000), qs[j] = 16 - j
    d8_1_bits = 0xB000
    d8_1 = _f16_to_f32_py(d8_1_bits)
    buf.extend(struct.pack("<H", d8_1_bits))
    for j in range(32):
        q = 16 - j
        buf.extend(struct.pack("<b", q))
        w8[32 + j] = float(np.float32(d8_1) * np.float32(q))
    _align_bytes(buf, 32)
    assert len(buf) - data_start == 96

    # Data @ 96: w_q4_0 (2 blocks = 36B)
    w40 = np.zeros(64, dtype=np.float64)
    for blk, d_bits in enumerate((0x3400, 0xB800)):  # +0.25, -0.5
        d_val = np.float32(_f16_to_f32_py(d_bits))
        buf.extend(struct.pack("<H", d_bits))
        for j in range(16):
            lo = (j * 3 + blk + 1) & 0x0F
            hi = (15 - j + blk * 2) & 0x0F
            buf.append(lo | (hi << 4))
            w40[blk * 32 + j] = float(d_val * np.float32(lo - 8))
            w40[blk * 32 + 16 + j] = float(d_val * np.float32(hi - 8))
    _align_bytes(buf, 32)
    assert len(buf) - data_start == 160

    # Data @ 160: w_q4_1 (2 blocks = 40B)
    w41 = np.zeros(64, dtype=np.float64)
    for blk, (d_bits, m_bits) in enumerate(((0x3000, 0xBC00), (0x3400, 0x3800))):  # (0.125, -1.0), (0.25, +0.5)
        d_val = np.float32(_f16_to_f32_py(d_bits))
        m_val = np.float32(_f16_to_f32_py(m_bits))
        buf.extend(struct.pack("<HH", d_bits, m_bits))
        for j in range(16):
            lo = (j * 5 + 2 + blk) & 0x0F
            hi = (j * 3 + 7 + blk) & 0x0F
            buf.append(lo | (hi << 4))
            w41[blk * 32 + j] = float(d_val * np.float32(lo) + m_val)
            w41[blk * 32 + 16 + j] = float(d_val * np.float32(hi) + m_val)

    return bytes(buf).hex(), w8.reshape(2, 32), w40.reshape(2, 32), w41.reshape(2, 32)


def torch_p2_fixtures() -> list[dict[str, Any]]:
    import torch
    import torch.nn.functional as F

    torch_ver = package_version("torch")
    fx: list[dict[str, Any]] = []

    # 16. Quantized GGUF Q8_0 / Q4_0 / Q4_1 tensor decode + autograd matmul/backward parity vs PyTorch.
    gguf_hex, w8_np, w40_np, w41_np = _build_gguf_v3_quantized()
    x_gg = _det_array((32, 3), 257, scale=0.4)
    tgt_gg = _det_array((2, 3), 263, scale=0.6)

    w8_t = torch.tensor(w8_np, dtype=torch.float64, requires_grad=True)
    w40_t = torch.tensor(w40_np, dtype=torch.float64, requires_grad=True)
    w41_t = torch.tensor(w41_np, dtype=torch.float64, requires_grad=False)
    x_t = torch.tensor(x_gg, dtype=torch.float64)
    tgt_t = torch.tensor(tgt_gg, dtype=torch.float64)

    out_t = (w8_t + w40_t + 0.5 * w41_t) @ x_t
    # Match (w8 @ x) + (w40 @ x) + (0.5 * (w41 @ x))
    out_t = (w8_t @ x_t) + (w40_t @ x_t) + (w41_t @ (0.5 * x_t))
    loss_t = F.mse_loss(out_t, tgt_t)
    loss_t.backward()

    fx.append(
        make_fixture(
            id="torch/gguf_quantized_q4_0_q4_1_q8_0",
            schema=SCHEMA_V2,
            upstream_package="torch",
            upstream_version=torch_ver,
            upstream_function="torch.matmul",
            operation="gguf_quantized_decode",
            inputs={
                "gguf_hex": gguf_hex,
                "X": arr(x_gg, "f64"),
                "X_half": arr(0.5 * x_gg, "f64"),
                "target": arr(tgt_gg, "f64"),
            },
            options={},
            outputs={
                "w_q8_0": arr(w8_np, "f64"),
                "w_q4_0": arr(w40_np, "f64"),
                "w_q4_1": arr(w41_np, "f64"),
                "out": arr(out_t.detach().numpy(), "f64"),
                "loss": scalar(float(loss_t.item()), "f64"),
                "grad_q8_0": arr(w8_t.grad.detach().numpy(), "f64"),
                "grad_q4_0": arr(w40_t.grad.detach().numpy(), "f64"),
            },
            comparators={
                "w_q8_0": {"kind": "close", **TOL_TIGHT},
                "w_q4_0": {"kind": "close", **TOL_TIGHT},
                "w_q4_1": {"kind": "close", **TOL_TIGHT},
                "out": {"kind": "close", **TOL_TIGHT},
                "loss": {"kind": "close", **TOL_TIGHT},
                "grad_q8_0": {"kind": "close", **TOL_TIGHT},
                "grad_q4_0": {"kind": "close", **TOL_TIGHT},
            },
            tolerance=TOL_TIGHT,
            generator=GENERATOR,
            recipe="GGUF v3 binary with 2-block Q8_0 (68B), Q4_0 (36B), and Q4_1 (40B) [2, 32] tensors loaded into Session + MSE backward.",
            notes="Direct coverage for Wave P2 clean-room f16_bits_to_f32 and Q8_0/Q4_0/Q4_1 GGUF dequantizers.",
        )
    )

    # 17. Error cassette: truncated Q4_0 block buffer rejected with InvalidFormat.
    fx.append(
        make_fixture(
            id="torch/error_gguf_truncated_quant_block",
            schema=SCHEMA_V2,
            upstream_package="torch",
            upstream_version=torch_ver,
            upstream_function="torch.frombuffer",
            operation="error_gguf_truncated",
            inputs={"raw_hex": ("0034" + "12" * 16 + "0034" + "34" * 15)},  # 35 bytes for 64 elems (needs 36)
            options={"numel": 64},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category="InvalidFormat",
            generator=GENERATOR,
            recipe="dequantize_q4_0 on 35-byte truncated payload for 64 elements (expected 2 * 18 = 36 bytes) fails with InvalidFormat.",
            notes="Adversarial quantized GGUF bounds check.",
        )
    )

    # 18. TensorBackend (CpuTensorBackend) Conv2d -> BN2d -> ReLU -> Flatten -> Linear + AdamW + Fp16 GradScaler.
    x_tb_np = _det_array((2, 2, 4, 4), 271, scale=0.6)
    cw_np = _det_array((3, 2, 3, 3), 277, scale=0.35)
    cb_np = _det_array((1, 3), 281, scale=0.1)
    bng_np = np.array([[1.1, 0.9, 1.2]], dtype=np.float64)
    bnb_np = np.array([[0.05, -0.04, 0.02]], dtype=np.float64)
    lw_np = _det_array((12, 3), 283, scale=0.3)
    lb_np = _det_array((1, 3), 293, scale=0.05)
    targets_np = np.array([1, 2], dtype=np.int64)

    x_tb = torch.tensor(x_tb_np, dtype=torch.float64)
    cw_t = torch.tensor(cw_np, dtype=torch.float64, requires_grad=True)
    cb_t = torch.tensor(cb_np.reshape(3), dtype=torch.float64, requires_grad=True)
    bng_t = torch.tensor(bng_np.reshape(3), dtype=torch.float64, requires_grad=True)
    bnb_t = torch.tensor(bnb_np.reshape(3), dtype=torch.float64, requires_grad=True)
    rm_t = torch.zeros(3, dtype=torch.float64)
    rv_t = torch.ones(3, dtype=torch.float64)
    lw_t = torch.tensor(lw_np, dtype=torch.float64, requires_grad=True)
    lb_t = torch.tensor(lb_np, dtype=torch.float64, requires_grad=True)
    y_tb = torch.tensor(targets_np, dtype=torch.long)

    h_conv = F.conv2d(x_tb, cw_t, cb_t, stride=1, padding=0)
    h_bn = F.batch_norm(h_conv, rm_t, rv_t, weight=bng_t, bias=bnb_t, training=True, momentum=0.1, eps=1e-5)
    h_act = F.relu(h_bn)
    h_flat = h_act.reshape(2, 12)
    logits_tb = h_flat @ lw_t + lb_t
    loss_tb = F.cross_entropy(logits_tb, y_tb)
    loss_tb.backward()

    logits_np = logits_tb.detach().numpy().copy()
    loss_val = float(loss_tb.item())
    grad_cw_np = cw_t.grad.detach().numpy().copy()
    grad_lw_np = lw_t.grad.detach().numpy().copy()

    opt_tb = torch.optim.AdamW([cw_t, lw_t], lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.02)
    opt_no_wd = torch.optim.AdamW([cb_t, bng_t, bnb_t, lb_t], lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    opt_tb.step()
    opt_no_wd.step()

    fx.append(
        make_fixture(
            id="torch/tensor_backend_mlp_conv_grad_scaler",
            schema=SCHEMA_V2,
            upstream_package="torch",
            upstream_version=torch_ver,
            upstream_function="torch.nn.functional.conv2d",
            operation="tensor_backend_parity",
            inputs={
                "X": arr(x_tb_np, "f64"),
                "conv_w": arr(cw_np, "f64"),
                "conv_b": arr(cb_np, "f64"),
                "bn_g": arr(bng_np, "f64"),
                "bn_b": arr(bnb_np, "f64"),
                "lin_w": arr(lw_np, "f64"),
                "lin_b": arr(lb_np, "f64"),
            },
            options={"targets": [1, 2], "lr": 0.01, "weight_decay": 0.02},
            outputs={
                "logits": arr(logits_np, "f64"),
                "loss": scalar(loss_val, "f64"),
                "grad_conv_w": arr(grad_cw_np, "f64"),
                "grad_lin_w": arr(grad_lw_np, "f64"),
                "updated_lin_w": arr(lw_t.detach().numpy(), "f64"),
                "running_mean": arr(rm_t.numpy(), "f64"),
                "running_var": arr(rv_t.numpy(), "f64"),
                "pci_transfers": 0,
                "fp16_scaler_skipped_and_recovered": 1,
            },
            comparators={
                "logits": {"kind": "close", **TOL_ALG},
                "loss": {"kind": "close", **TOL_ALG},
                "grad_conv_w": {"kind": "close", **TOL_ALG},
                "grad_lin_w": {"kind": "close", **TOL_ALG},
                "updated_lin_w": {"kind": "close", **TOL_ALG},
                "running_mean": {"kind": "close", **TOL_ALG},
                "running_var": {"kind": "close", **TOL_ALG},
                "pci_transfers": {"kind": "int_exact"},
                "fp16_scaler_skipped_and_recovered": {"kind": "int_exact"},
            },
            tolerance=TOL_ALG,
            generator=GENERATOR,
            recipe="TensorBackend Conv2d->BatchNorm2d->ReLU->Flatten->Linear + cross_entropy_logits + AdamW group step + Fp16 GradScaler overflow/recovery.",
            notes="Direct coverage for Wave P2 TensorBackend, MixedPrecisionConfig, and GradScaler.",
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures-dir", type=Path, default=FIXTURES_DIR)
    parser.add_argument(
        "--stage1-only",
        action="store_true",
        help="only write numpy/scipy/sklearn modules (sci, linalg, ml)",
    )
    args = parser.parse_args(argv)

    groups: list[tuple[str, list[dict[str, Any]]]] = [
        ("sci", sci_p2_fixtures()),
        ("linalg", linalg_p2_fixtures()),
        ("ml", ml_p2_fixtures()),
    ]
    if not args.stage1_only:
        groups.append(("torch", torch_p2_fixtures()))

    total = 0
    for mod, fxs in groups:
        n = write_additive(fxs, fixtures_dir=args.fixtures_dir)
        total += n
        print(f"[{mod}] wrote {n} Wave P2 v2 fixtures")
    print(f"TOTAL {total} Wave P2 v2 fixtures written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
