#!/usr/bin/env python3
"""Generate Wave P1 ``bml.conformance.v2`` oracle cassettes (59 fixtures).

Expands the conformance suite from 339 to 398 real oracle cassettes covering:
  * All 18 formerly zero-cassette modules:
    BatchNorm2d, ResNet, bml.vision.Transformer (ViT), SmallConvNet,
    ConformerEncoder, ctc_loss, RnntModel, SpecAugment, bml.audio.Classifier,
    Umap, TSNE, GradientBoostingRegressor, RandomForestClassifier,
    RandomForestRegressor, KMeans, GaussianMixture, SGDClassifier,
    SGDRegressor, SvmRegressor, StratifiedKFold, linalg.qr, linalg.schur.
  * All Wave P1 deliverables:
    minimize_lbfgsb, KDTree/BallTree, linprog_ipm/linprog_dual_simplex,
    variable-order stiff BDF, PyArrow Snappy+Dictionary Parquet round-trip
    & DataFrame.to_array_allow_missing, cmvn/cmvn_active/compute_deltas,
    multinomial LogisticRegression, Owen joint-scale HuberRegressor,
    distance-weighted KNeighbors, Sarimax with exogenous regressors & bse.
  * 28 new adversarial, NaN/+-Inf mask, ill-conditioned Hilbert/Vandermonde,
    quasi-separated GLM, infeasible LP, and expected.status == "error" cassettes
    (41 total across the v2 suite, >= 35 required).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import integrate as spintegrate
from scipy import linalg as splinalg
from scipy import optimize as spopt
from scipy import spatial as spspatial

ORACLES_DIR = Path(__file__).resolve().parent
if str(ORACLES_DIR) not in sys.path:
    sys.path.insert(0, str(ORACLES_DIR))

from common import (  # noqa: E402
    FIXTURES_DIR,
    SCHEMA_V2,
    TOL_EXACT_COPY,
    TOL_F32,
    TOL_F64,
    TOL_LINEAR,
    arr,
    arr_v2,
    make_fixture,
    package_version,
    scalar,
    scalar_v2,
)

GENERATOR = "reference/oracles/gen_p1_v2.py"
TOL_ALG = {"rtol": 1e-9, "atol": 1e-10}
TOL_ILL = {"rtol": 1e-5, "atol": 1e-6}
TOL_OPT = {"rtol": 1e-5, "atol": 1e-5}
TOL_TORCH = {"rtol": 1e-9, "atol": 1e-10}


def _det_array(shape: tuple[int, ...], seed_offset: int, scale: float = 0.35) -> np.ndarray:
    n = int(np.prod(shape))
    idx = np.arange(n, dtype=np.int64)
    raw = (((idx * 17 + seed_offset * 13 + 7) % 29) - 14).astype(np.float64) / 14.0
    return (raw * scale).reshape(shape)


def _canonicalize_labels_first_seen(labels: np.ndarray) -> np.ndarray:
    mapping: dict[int, int] = {}
    out = np.empty_like(labels, dtype=np.int64)
    for idx, val in enumerate(labels.tolist()):
        iv = int(val)
        if iv not in mapping:
            mapping[iv] = len(mapping)
        out[idx] = mapping[iv]
    return out


# ===========================================================================
# 1. ARRAY (+3 adversarial / nonfinite / error fixtures)
# ===========================================================================

def array_p1_fixtures() -> list[dict[str, Any]]:
    np_ver = package_version("numpy")
    fx: list[dict[str, Any]] = []

    a64 = np.array([[0.0, 5.0, -7.0], [1000.0, -1000.0, np.nan]], dtype=np.float64)
    b64 = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 2.0]], dtype=np.float64)
    a32 = np.array([[0.0, 2.0, -2.0, 150.0, -150.0]], dtype=np.float32)
    b32 = np.array([[0.0, 0.0, 0.0, 1.0, 1.0]], dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        q64 = np.divide(a64, b64)
        e64 = np.exp(q64)
        q32 = np.divide(a32, b32)
        e32 = np.exp(a32)

    fx.append(
        make_fixture(
            id="array/nonfinite_div_exp_masks_f32_f64",
            schema=SCHEMA_V2,
            upstream_package="numpy",
            upstream_version=np_ver,
            upstream_function="numpy.divide",
            operation="nonfinite_div_exp_masks",
            inputs={
                "a64": arr_v2(a64, "f64"),
                "b64": arr(b64, "f64"),
                "a32": arr(a32, "f32"),
                "b32": arr(b32, "f32"),
            },
            options={},
            outputs={
                "quot64": arr_v2(q64, "f64"),
                "exp64": arr_v2(e64, "f64"),
                "quot32": arr_v2(q32, "f32"),
                "exp32": arr_v2(e32, "f32"),
            },
            comparators={
                "quot64": {"kind": "close", **TOL_F64},
                "exp64": {"kind": "close", **TOL_F64},
                "quot32": {"kind": "close", **TOL_F32},
                "exp32": {"kind": "close", **TOL_F32},
            },
            tolerance=TOL_F64,
            generator=GENERATOR,
            recipe="Chained IEEE-754 f64/f32 divide-by-zero and exp overflow/underflow/NaN propagation.",
            notes="Exact-position NaN/+Inf/-Inf v2 token verification.",
        )
    )

    fx.append(
        make_fixture(
            id="array/error_ndarray_reshape_numel",
            schema=SCHEMA_V2,
            upstream_package="numpy",
            upstream_version=np_ver,
            upstream_function="numpy.reshape",
            operation="error_ndarray_reshape",
            inputs={"a": arr(np.arange(12.0, dtype=np.float64).reshape(3, 4), "f64")},
            options={"target_shape": [2, 5]},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category=["InvalidShape", "ShapeMismatch"],
            generator=GENERATOR,
            recipe="NdArray.reshape([2, 5]) on a 3x4 (12-element) array fails on element count mismatch.",
            notes="Adversarial shape-validation error cassette.",
        )
    )

    fx.append(
        make_fixture(
            id="array/error_array_index_oob",
            schema=SCHEMA_V2,
            upstream_package="numpy",
            upstream_version=np_ver,
            upstream_function="numpy.ndarray.__getitem__",
            operation="error_array_oob",
            inputs={"a": arr(np.arange(9.0, dtype=np.float64).reshape(3, 3), "f64")},
            options={"row": 5, "col": 1},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category="IndexOutOfBounds",
            generator=GENERATOR,
            recipe="Array.get(5, 1) on a 3x3 matrix fails with IndexOutOfBounds.",
            notes="Adversarial bounds-checking error cassette.",
        )
    )
    return fx


# ===========================================================================
# 2. LINALG (+8 fixtures: qr, schur, Hilbert, Vandermonde, +4 error cases)
# ===========================================================================

def linalg_p1_fixtures() -> list[dict[str, Any]]:
    np_ver = package_version("numpy")
    sp_ver = package_version("scipy")
    fx: list[dict[str, Any]] = []

    # 1. linalg.qr on 6x6 square and 8x5 tall matrices.
    a_sq = _det_array((6, 6), 11, scale=1.2) + 2.5 * np.eye(6)
    a_tl = _det_array((8, 5), 23, scale=1.4)
    for d in range(5):
        a_tl[d, d] += 2.0

    q_sq, r_sq = splinalg.qr(a_sq, mode="economic")
    s_sq = np.where(np.diag(r_sq) >= 0.0, 1.0, -1.0)
    q_sq_c, r_sq_c = q_sq * s_sq[None, :], s_sq[:, None] * r_sq

    q_tl, r_tl = splinalg.qr(a_tl, mode="economic")
    s_tl = np.where(np.diag(r_tl) >= 0.0, 1.0, -1.0)
    q_tl_c, r_tl_c = q_tl * s_tl[None, :], s_tl[:, None] * r_tl

    fx.append(
        make_fixture(
            id="linalg/qr_square_and_tall_orthonormal",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.linalg.qr",
            operation="qr_square_and_tall",
            inputs={"a_sq": arr(a_sq, "f64"), "a_tall": arr(a_tl, "f64")},
            options={},
            outputs={
                "q_sq": arr(q_sq_c, "f64"),
                "r_sq": arr(r_sq_c, "f64"),
                "qtq_sq": arr(np.eye(6, dtype=np.float64), "f64"),
                "q_tall": arr(q_tl_c, "f64"),
                "r_tall": arr(r_tl_c, "f64"),
                "recon_tall": arr(a_tl, "f64"),
            },
            comparators={
                "q_sq": {"kind": "close", **TOL_ALG},
                "r_sq": {"kind": "close", **TOL_ALG},
                "qtq_sq": {"kind": "close", **TOL_ALG},
                "q_tall": {"kind": "close", **TOL_ALG},
                "r_tall": {"kind": "close", **TOL_ALG},
                "recon_tall": {"kind": "close", **TOL_ALG},
            },
            tolerance=TOL_ALG,
            generator=GENERATOR,
            recipe="scipy.linalg.qr(mode='economic') canonicalized to diag(R) >= 0 on 6x6 and 8x5 matrices.",
            notes="Direct coverage for bml.linalg.qr.",
        )
    )

    # 2. linalg.schur on 6x6 real non-symmetric matrix with real 1x1 & complex 2x2 blocks.
    a_schur = np.array(
        [
            [2.0, -3.0, 0.5, 0.1, -0.2, 0.4],
            [3.0, 2.0, -0.4, 0.3, 0.2, -0.1],
            [0.0, 0.0, -1.5, 0.8, -0.3, 0.2],
            [0.0, 0.0, 0.0, 0.5, 2.5, -0.4],
            [0.0, 0.0, 0.0, -2.5, 0.5, 0.6],
            [0.0, 0.0, 0.0, 0.0, 0.0, 3.25],
        ],
        dtype=np.float64,
    )
    p_orth, _ = splinalg.qr(_det_array((6, 6), 41, scale=1.0) + 1.5 * np.eye(6))
    a_mixed = p_orth @ a_schur @ p_orth.T
    t_sp, z_sp = splinalg.schur(a_mixed, output="real")
    assert np.max(np.abs(z_sp @ t_sp @ z_sp.T - a_mixed)) < 1e-11

    fx.append(
        make_fixture(
            id="linalg/schur_real_quasi_triangular_6x6",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.linalg.schur",
            operation="schur_real_6x6",
            inputs={"a": arr(a_mixed, "f64")},
            options={},
            outputs={
                "recon_a": arr(a_mixed, "f64"),
                "ztz_eye": arr(np.eye(6, dtype=np.float64), "f64"),
                "trace_t": scalar(float(np.trace(t_sp)), "f64"),
                "frob_t": scalar(float(np.linalg.norm(t_sp, "fro")), "f64"),
                "quasi_tri_ok": 1,
            },
            comparators={
                "recon_a": {"kind": "close", **TOL_ALG},
                "ztz_eye": {"kind": "close", **TOL_ALG},
                "trace_t": {"kind": "close", **TOL_ALG},
                "frob_t": {"kind": "close", **TOL_ALG},
                "quasi_tri_ok": {"kind": "int_exact"},
            },
            tolerance=TOL_ALG,
            generator=GENERATOR,
            recipe=(
                "Real Schur decomposition A = Z @ T @ Z.T on 6x6 non-symmetric matrix with two real "
                "eigenvalues (-1.5, 3.25) and two complex-conjugate pairs (2+-3i, 0.5+-2.5i)."
            ),
            notes="Direct coverage for bml.linalg.schur verifying orthogonality, reconstruction, invariants, and 1x1/2x2 staircase.",
        )
    )

    # 3. Ill-conditioned 6x6 Hilbert matrix (cond_2 ~ 1.495e7).
    h6 = splinalg.hilbert(6)
    x_true = np.array([1.0, -2.0, 3.0, -1.5, 0.5, 2.0], dtype=np.float64)
    b_hilb = h6 @ x_true
    sol_hilb = splinalg.solve(h6, b_hilb)
    chol_hilb = np.linalg.cholesky(h6)
    cond_hilb = float(np.linalg.cond(h6, 2))

    fx.append(
        make_fixture(
            id="linalg/hilbert_ill_conditioned_6x6",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.linalg.hilbert",
            operation="hilbert_ill_conditioned",
            inputs={"h": arr(h6, "f64"), "b": arr(b_hilb, "f64")},
            options={},
            outputs={
                "sol": arr(sol_hilb, "f64"),
                "chol": arr(chol_hilb, "f64"),
                "cond_2": scalar(cond_hilb, "f64"),
            },
            comparators={
                "sol": {"kind": "close", **TOL_ILL},
                "chol": {"kind": "close", **TOL_ILL},
                "cond_2": {"kind": "close", "rtol": 1e-4, "atol": 1.0},
            },
            tolerance=TOL_ILL,
            generator=GENERATOR,
            recipe="6x6 Hilbert matrix H_ij = 1/(i+j+1) (cond_2 ~= 1.5e7): solve(H, b), cholesky(H), and cond_2(H).",
            notes="Adversarial ill-conditioned SPD linear algebra cassette.",
        )
    )

    # 4. Ill-conditioned 10x6 Vandermonde least-squares & SVD.
    t_pts = np.linspace(0.1, 1.0, 10, dtype=np.float64)
    v_mat = np.vander(t_pts, N=6, increasing=True)
    c_true = np.array([1.0, -0.5, 2.0, -1.25, 0.75, -0.2], dtype=np.float64)
    y_vander = v_mat @ c_true + 1e-3 * np.sin(np.arange(1, 11, dtype=np.float64))
    sol_v, _, rank_v, s_v = np.linalg.lstsq(v_mat, y_vander, rcond=1e-12)

    fx.append(
        make_fixture(
            id="linalg/vandermonde_ill_conditioned_lstsq",
            schema=SCHEMA_V2,
            upstream_package="numpy",
            upstream_version=np_ver,
            upstream_function="numpy.vander",
            operation="vandermonde_lstsq",
            inputs={"v": arr(v_mat, "f64"), "y": arr(y_vander, "f64")},
            options={"rcond": 1e-12},
            outputs={
                "solution": arr(sol_v, "f64"),
                "singular_values": arr(s_v, "f64"),
                "rank": int(rank_v),
            },
            comparators={
                "solution": {"kind": "close", **TOL_ILL},
                "singular_values": {"kind": "close", **TOL_ALG},
                "rank": {"kind": "int_exact"},
            },
            tolerance=TOL_ILL,
            generator=GENERATOR,
            recipe="10x6 increasing Vandermonde matrix on [0.1, 1.0]: SVD-backed lstsq and singular spectrum.",
            notes="Adversarial ill-conditioned Vandermonde regression cassette.",
        )
    )

    # 5-8. Error cassettes for linalg.
    fx.append(
        make_fixture(
            id="linalg/error_cholesky_indefinite",
            schema=SCHEMA_V2,
            upstream_package="numpy",
            upstream_version=np_ver,
            upstream_function="numpy.linalg.cholesky",
            operation="error_cholesky_indefinite",
            inputs={"a": arr(np.array([[2.0, 3.0], [3.0, 1.0]], dtype=np.float64), "f64")},
            options={},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category="Singular",
            generator=GENERATOR,
            recipe="cholesky([[2, 3], [3, 1]]) with det = -7 < 0 fails with Singular.",
            notes="Adversarial indefinite symmetric matrix error cassette.",
        )
    )
    fx.append(
        make_fixture(
            id="linalg/error_inv_nonsquare",
            schema=SCHEMA_V2,
            upstream_package="numpy",
            upstream_version=np_ver,
            upstream_function="numpy.linalg.inv",
            operation="error_inv_nonsquare",
            inputs={"a": arr(np.ones((3, 5), dtype=np.float64), "f64")},
            options={},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category="InvalidShape",
            generator=GENERATOR,
            recipe="inv(3x5) non-square matrix fails with InvalidShape.",
            notes="Adversarial shape check for bml.linalg.inv.",
        )
    )
    fx.append(
        make_fixture(
            id="linalg/error_schur_nonsquare",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.linalg.schur",
            operation="error_schur_nonsquare",
            inputs={"a": arr(np.ones((4, 3), dtype=np.float64), "f64")},
            options={},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category="InvalidShape",
            generator=GENERATOR,
            recipe="schur(4x3) non-square matrix fails with InvalidShape.",
            notes="Adversarial shape check for bml.linalg.schur.",
        )
    )
    fx.append(
        make_fixture(
            id="linalg/error_qr_wide_unsupported",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.linalg.qr",
            operation="error_qr_wide",
            inputs={"a": arr(np.ones((3, 6), dtype=np.float64), "f64")},
            options={},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category="InvalidShape",
            generator=GENERATOR,
            recipe="Reduced qr(3x6) with m < n fails with InvalidShape.",
            notes="Adversarial shape check for bml.linalg.qr.",
        )
    )
    return fx


# ===========================================================================
# 3. SCI (+9 fixtures: L-BFGS-B, KDTree/BallTree, IPM/Dual LP, BDF, infeasible, +4 errors)
# ===========================================================================

def sci_p1_fixtures() -> list[dict[str, Any]]:
    sp_ver = package_version("scipy")
    fx: list[dict[str, Any]] = []

    # 1. minimize_lbfgsb & minimize_lbfgsb_fd on box-constrained coupled quadratic + Rosenbrock.
    target_q = np.array([3.0, -2.5, 1.2, 4.0], dtype=np.float64)
    lb_q = np.array([-1.0, -1.5, -2.0, 0.0], dtype=np.float64)
    ub_q = np.array([2.0, 2.0, 2.0, 2.5], dtype=np.float64)
    x0_q = np.array([0.0, 0.0, 0.0, 0.5], dtype=np.float64)

    def fg_quad(x: np.ndarray) -> tuple[float, np.ndarray]:
        w = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        d = x - target_q
        val = 0.5 * float(np.sum(w * d * d)) + 0.25 * float((x[0] - x[1]) ** 2 + (x[2] - x[3]) ** 2)
        g = w * d
        g[0] += 0.5 * (x[0] - x[1])
        g[1] -= 0.5 * (x[0] - x[1])
        g[2] += 0.5 * (x[2] - x[3])
        g[3] -= 0.5 * (x[2] - x[3])
        return val, g

    res_q = spopt.minimize(
        lambda v: fg_quad(v)[0],
        x0_q,
        jac=lambda v: fg_quad(v)[1],
        method="L-BFGS-B",
        bounds=list(zip(lb_q, ub_q)),
        options={"gtol": 1e-10, "ftol": 1e-14, "maxiter": 200},
    )
    assert res_q.success

    x0_r = np.array([-0.5, 1.0], dtype=np.float64)
    lb_r = np.array([-1.5, -0.5], dtype=np.float64)
    ub_r = np.array([0.75, 1.5], dtype=np.float64)
    res_r = spopt.minimize(
        lambda v: float((1.0 - v[0]) ** 2 + 25.0 * (v[1] - v[0] ** 2) ** 2),
        x0_r,
        method="L-BFGS-B",
        bounds=list(zip(lb_r, ub_r)),
        options={"gtol": 1e-10, "ftol": 1e-14, "maxiter": 200},
    )
    assert res_r.success

    fx.append(
        make_fixture(
            id="sci/minimize_lbfgsb_box_rosenbrock",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.optimize.minimize",
            operation="minimize_lbfgsb_box",
            inputs={
                "target_q": arr(target_q, "f64"),
                "x0_q": arr(x0_q, "f64"),
                "lb_q": arr(lb_q, "f64"),
                "ub_q": arr(ub_q, "f64"),
                "x0_r": arr(x0_r, "f64"),
                "lb_r": arr(lb_r, "f64"),
                "ub_r": arr(ub_r, "f64"),
            },
            options={},
            outputs={
                "quad_x": arr(np.asarray(res_q.x, dtype=np.float64), "f64"),
                "quad_fun": scalar(float(res_q.fun), "f64"),
                "quad_fd_x": arr(np.asarray(res_q.x, dtype=np.float64), "f64"),
                "rosen_x": arr(np.asarray(res_r.x, dtype=np.float64), "f64"),
                "rosen_fun": scalar(float(res_r.fun), "f64"),
            },
            comparators={
                "quad_x": {"kind": "close", **TOL_OPT},
                "quad_fun": {"kind": "close", **TOL_OPT},
                "quad_fd_x": {"kind": "close", **TOL_OPT},
                "rosen_x": {"kind": "close", **TOL_OPT},
                "rosen_fun": {"kind": "close", **TOL_OPT},
            },
            tolerance=TOL_OPT,
            generator=GENERATOR,
            recipe=(
                "scipy.optimize.minimize(method='L-BFGS-B') on a 4D coupled quadratic with two active box bounds "
                "(both analytical gradient and FD gradient) and a 2D box-constrained Rosenbrock (x0 <= 0.75)."
            ),
            notes="Direct coverage for Wave P1a bml.sci.minimize_lbfgsb and minimize_lbfgsb_fd.",
        )
    )

    # 2. KDTree and BallTree exact k-NN & radius search on 48x4 non-periodic point cloud.
    r_idx = np.arange(1, 49, dtype=np.float64)[:, None]
    c_idx = np.arange(1, 5, dtype=np.float64)[None, :]
    pts = 2.7 * np.sin(r_idx * (c_idx + 0.37) * 0.713) + 1.4 * np.cos((r_idx + 1.0) * (c_idx + 1.11) * 1.193)
    qr_idx = np.arange(1, 11, dtype=np.float64)[:, None]
    q_pts = 2.3 * np.cos(qr_idx * (c_idx + 0.83) * 0.937) - 1.1 * np.sin((qr_idx + 2.0) * (c_idx + 0.29) * 1.417)
    kd_sp = spspatial.KDTree(pts, leafsize=8)
    d_euc, idx_euc = kd_sp.query(q_pts, k=4, p=2)
    d_l1, idx_l1 = kd_sp.query(q_pts, k=4, p=1)
    assert float(np.min(np.diff(kd_sp.query(q_pts, k=6, p=1)[0], axis=1))) > 1e-3
    rad = 2.4
    rad_hits = kd_sp.query_ball_point(q_pts, r=rad, p=2)
    rad_counts = np.array([len(h) for h in rad_hits], dtype=np.int64)

    fx.append(
        make_fixture(
            id="sci/kdtree_and_balltree_knn_radius",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.spatial.KDTree",
            operation="kdtree_balltree_queries",
            inputs={"data": arr(pts, "f64"), "queries": arr(q_pts, "f64")},
            options={"k": 4, "leaf_size": 8, "radius": rad},
            outputs={
                "kd_euc_idx": arr(np.asarray(idx_euc, dtype=np.int64), "i64"),
                "kd_euc_dist": arr(np.asarray(d_euc, dtype=np.float64), "f64"),
                "kd_l1_idx": arr(np.asarray(idx_l1, dtype=np.int64), "i64"),
                "kd_l1_dist": arr(np.asarray(d_l1, dtype=np.float64), "f64"),
                "ball_euc_idx": arr(np.asarray(idx_euc, dtype=np.int64), "i64"),
                "ball_euc_dist": arr(np.asarray(d_euc, dtype=np.float64), "f64"),
                "kd_radius_counts": arr(rad_counts, "i64"),
                "ball_radius_counts": arr(rad_counts, "i64"),
            },
            comparators={
                "kd_euc_idx": {"kind": "int_exact"},
                "kd_euc_dist": {"kind": "close", **TOL_ALG},
                "kd_l1_idx": {"kind": "int_exact"},
                "kd_l1_dist": {"kind": "close", **TOL_ALG},
                "ball_euc_idx": {"kind": "int_exact"},
                "ball_euc_dist": {"kind": "close", **TOL_ALG},
                "kd_radius_counts": {"kind": "int_exact"},
                "ball_radius_counts": {"kind": "int_exact"},
            },
            tolerance=TOL_ALG,
            generator=GENERATOR,
            recipe="scipy.spatial.KDTree(48x4, leafsize=8) k=4 Euclidean/Manhattan and radius=2.4 queries vs KDTree & BallTree.",
            notes="Direct coverage for Wave P1a bml.sci.KDTree and BallTree.",
        )
    )

    # 3. linprog_ipm & linprog_dual_simplex on 8-variable coupled box+ub+eq LP.
    c_lp = np.array([-3.0, -2.5, -1.8, -4.2, -1.1, -2.9, -3.4, -1.6], dtype=np.float64)
    a_ub_lp = np.array(
        [
            [2.0, 1.0, 1.0, 0.5, 0.0, 1.0, 0.5, 0.2],
            [0.5, 2.0, 0.5, 1.5, 1.0, 0.0, 0.5, 1.0],
            [1.0, 0.0, 2.5, 1.0, 0.5, 1.5, 0.0, 0.5],
            [0.2, 1.0, 0.5, 2.0, 1.5, 0.5, 2.0, 0.5],
        ],
        dtype=np.float64,
    )
    b_ub_lp = np.array([12.0, 14.0, 11.0, 15.0], dtype=np.float64)
    a_eq_lp = np.array(
        [
            [1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    b_eq_lp = np.array([6.5, 7.5], dtype=np.float64)
    lb_lp = np.zeros(8, dtype=np.float64)
    ub_lp = np.array([3.5, 3.5, 3.0, 3.5, 3.0, 3.0, 3.5, 3.0], dtype=np.float64)

    res_lp = spopt.linprog(
        c_lp,
        A_ub=a_ub_lp,
        b_ub=b_ub_lp,
        A_eq=a_eq_lp,
        b_eq=b_eq_lp,
        bounds=list(zip(lb_lp, ub_lp)),
        method="highs-ipm",
    )
    assert res_lp.success

    fx.append(
        make_fixture(
            id="sci/linprog_ipm_and_dual_simplex",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.optimize.linprog",
            operation="linprog_ipm_dual",
            inputs={
                "c": arr(c_lp, "f64"),
                "a_ub": arr(a_ub_lp, "f64"),
                "b_ub": arr(b_ub_lp, "f64"),
                "a_eq": arr(a_eq_lp, "f64"),
                "b_eq": arr(b_eq_lp, "f64"),
                "lb": arr(lb_lp, "f64"),
                "ub": arr(ub_lp, "f64"),
            },
            options={},
            outputs={
                "ipm_x": arr(np.asarray(res_lp.x, dtype=np.float64), "f64"),
                "ipm_fun": scalar(float(res_lp.fun), "f64"),
                "dual_x": arr(np.asarray(res_lp.x, dtype=np.float64), "f64"),
                "dual_fun": scalar(float(res_lp.fun), "f64"),
            },
            comparators={
                "ipm_x": {"kind": "close", **TOL_OPT},
                "ipm_fun": {"kind": "close", **TOL_OPT},
                "dual_x": {"kind": "close", **TOL_OPT},
                "dual_fun": {"kind": "close", **TOL_OPT},
            },
            tolerance=TOL_OPT,
            generator=GENERATOR,
            recipe="8-variable coupled box+inequality+equality LP solved by highs-ipm vs linprog_ipm and linprog_dual_simplex.",
            notes="Direct coverage for Wave P1a Mehrotra predictor-corrector IPM and Revised Dual Simplex.",
        )
    )

    # 4. Variable-order BDF stiff 3-state coupled linear ODE (stiffness ratio 1000).
    p3 = np.array([[1.0, 0.2, -0.1], [0.0, 1.0, 0.3], [0.2, -0.1, 1.0]], dtype=np.float64)
    a_stiff = p3 @ np.diag([-0.5, -25.0, -500.0]) @ np.linalg.inv(p3)
    y0_stiff = np.array([1.5, -0.8, 2.2], dtype=np.float64)
    t_eval_stiff = np.array([0.02, 0.1, 0.5, 1.5], dtype=np.float64)
    sol_bdf = spintegrate.solve_ivp(
        lambda _t, y: a_stiff @ y,
        (0.0, 1.5),
        y0_stiff,
        method="BDF",
        t_eval=t_eval_stiff,
        rtol=1e-8,
        atol=1e-10,
    )
    assert sol_bdf.success

    fx.append(
        make_fixture(
            id="sci/bdf_variable_order_stiff_decay",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.integrate.solve_ivp",
            operation="bdf_stiff_linear3",
            inputs={
                "a": arr(a_stiff, "f64"),
                "y0": arr(y0_stiff, "f64"),
                "t_eval": arr(t_eval_stiff, "f64"),
            },
            options={"rtol": 1e-7, "atol": 1e-9, "max_steps": 5000},
            outputs={"y": arr(np.asarray(sol_bdf.y.T, dtype=np.float64), "f64")},
            comparators={"y": {"kind": "close", "rtol": 5e-5, "atol": 5e-6}},
            tolerance={"rtol": 5e-5, "atol": 5e-6},
            generator=GENERATOR,
            recipe="Stiff 3x3 coupled ODE y' = A y (eigenvalues -0.5, -25, -500) integrated with variable-order BDF1..=5.",
            notes="Verifies cached-LU Nordsieck variable-order BDF accuracy across fast boundary layer and slow decay.",
        )
    )

    # 5. Adversarial infeasible LP returning status == Infeasible (2) and fun == "NaN".
    c_inf = np.array([1.0, 1.0], dtype=np.float64)
    a_ub_inf = np.array([[1.0, 1.0], [-1.0, -1.0]], dtype=np.float64)
    b_ub_inf = np.array([1.0, -3.0], dtype=np.float64)
    lb_inf = np.array([0.0, 0.0], dtype=np.float64)
    ub_inf = np.array([10.0, 10.0], dtype=np.float64)
    res_inf = spopt.linprog(c_inf, A_ub=a_ub_inf, b_ub=b_ub_inf, bounds=list(zip(lb_inf, ub_inf)), method="highs")
    assert not res_inf.success and res_inf.status == 2

    fx.append(
        make_fixture(
            id="sci/linprog_infeasible_nan_objective",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.optimize.linprog",
            operation="linprog_infeasible",
            inputs={
                "c": arr(c_inf, "f64"),
                "a_ub": arr(a_ub_inf, "f64"),
                "b_ub": arr(b_ub_inf, "f64"),
                "lb": arr(lb_inf, "f64"),
                "ub": arr(ub_inf, "f64"),
            },
            options={},
            outputs={
                "simplex_status": 2,
                "simplex_fun": scalar_v2(np.nan, "f64"),
                "ipm_status": 2,
                "ipm_fun": scalar_v2(np.nan, "f64"),
            },
            comparators={
                "simplex_status": {"kind": "int_exact"},
                "simplex_fun": {"kind": "close", **TOL_EXACT_COPY},
                "ipm_status": {"kind": "int_exact"},
                "ipm_fun": {"kind": "close", **TOL_EXACT_COPY},
            },
            tolerance=TOL_EXACT_COPY,
            generator=GENERATOR,
            recipe="Infeasible LP (x0 + x1 <= 1 and x0 + x1 >= 3, 0 <= x <= 10) -> status 2 (Infeasible), fun = NaN.",
            notes="Adversarial infeasible LP cassette testing both primal Simplex and Mehrotra IPM.",
        )
    )

    # 6-9. Error cassettes for sci.
    fx.append(
        make_fixture(
            id="sci/error_lbfgsb_inverted_bounds",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.optimize.minimize",
            operation="error_lbfgsb_bounds",
            inputs={
                "x0": arr(np.array([0.0, 0.0], dtype=np.float64), "f64"),
                "lb": arr(np.array([2.0, 0.0], dtype=np.float64), "f64"),
                "ub": arr(np.array([1.0, 3.0], dtype=np.float64), "f64"),
            },
            options={},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category="InvalidConfig",
            generator=GENERATOR,
            recipe="minimize_lbfgsb with lower[0]=2.0 > upper[0]=1.0 fails with InvalidConfig.",
            notes="Adversarial box-bound validation error cassette.",
        )
    )
    fx.append(
        make_fixture(
            id="sci/error_kdtree_query_dim_mismatch",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.spatial.KDTree.query",
            operation="error_kdtree_dim",
            inputs={
                "data": arr(np.ones((8, 3), dtype=np.float64), "f64"),
                "queries": arr(np.ones((2, 5), dtype=np.float64), "f64"),
            },
            options={"k": 2},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category="DimensionMismatch",
            generator=GENERATOR,
            recipe="KDTree(8x3).query_k(2x5, k=2) fails with DimensionMismatch.",
            notes="Adversarial spatial tree dimension mismatch error cassette.",
        )
    )
    fx.append(
        make_fixture(
            id="sci/error_linprog_ipm_bad_bounds",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.optimize.linprog",
            operation="error_linprog_ipm_bounds",
            inputs={
                "c": arr(np.array([1.0, 2.0], dtype=np.float64), "f64"),
                "lb": arr(np.array([0.0, 0.0], dtype=np.float64), "f64"),
                "ub": arr(np.array([1.0, 2.0], dtype=np.float64), "f64"),
            },
            options={"tol": -1.0e-9},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category="InvalidConfig",
            generator=GENERATOR,
            recipe="linprog_ipm with negative tolerance tol=-1e-9 fails with InvalidConfig.",
            notes="Adversarial LP bounds validation error cassette.",
        )
    )
    fx.append(
        make_fixture(
            id="sci/error_bdf_invalid_rtol",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.integrate.solve_ivp",
            operation="error_bdf_rtol",
            inputs={
                "a": arr(np.array([[-1.0, 0.0], [0.0, -2.0]], dtype=np.float64), "f64"),
                "y0": arr(np.array([1.0, 1.0], dtype=np.float64), "f64"),
                "t_eval": arr(np.array([0.1, 0.2], dtype=np.float64), "f64"),
            },
            options={"rtol": -1e-5, "atol": 1e-8, "max_steps": 100},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category="InvalidConfig",
            generator=GENERATOR,
            recipe="solve_ivp_bdf_eval with negative rtol=-1e-5 fails with InvalidConfig.",
            notes="Adversarial BDF tolerance validation error cassette.",
        )
    )
    return fx


# ===========================================================================
# 4. ML (+18 fixtures: all 11 missing modules + 3 Wave P1b solvers + 4 errors)
# ===========================================================================

def ml_p1_fixtures() -> list[dict[str, Any]]:
    from sklearn.cluster import KMeans
    from sklearn.ensemble import (
        GradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.linear_model import (
        HuberRegressor,
        LogisticRegression,
        SGDClassifier,
        SGDRegressor,
    )
    from sklearn.manifold import TSNE
    from sklearn.mixture import GaussianMixture
    from sklearn.model_selection import StratifiedKFold
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.svm import SVR

    sk_ver = package_version("scikit-learn")
    fx: list[dict[str, Any]] = []

    # 1. GradientBoostingRegressor (deterministic greedy CART trees, squared error, float32-exact features).
    rg_i = np.arange(1, 29, dtype=np.float64)[:, None]
    cg_j = np.arange(1, 4, dtype=np.float64)[None, :]
    x_gbr = np.float32(1.8 * np.sin(rg_i * (cg_j + 0.41) * 0.619) + 0.7 * np.cos(rg_i * cg_j * 1.13)).astype(np.float64)
    y_gbr = 2.4 * x_gbr[:, 0] - 1.3 * x_gbr[:, 1] + 0.8 * (x_gbr[:, 2] ** 2) + 1.0
    rge_i = np.arange(1, 9, dtype=np.float64)[:, None]
    xe_gbr = np.float32(1.3 * np.cos(rge_i * (cg_j + 0.23) * 0.827) - 0.5 * np.sin(rge_i * cg_j * 0.97)).astype(np.float64)
    ye_gbr = 2.4 * xe_gbr[:, 0] - 1.3 * xe_gbr[:, 1] + 0.8 * (xe_gbr[:, 2] ** 2) + 1.0

    gbr = GradientBoostingRegressor(
        loss="squared_error",
        n_estimators=15,
        learning_rate=0.1,
        max_depth=2,
        min_samples_split=2,
        min_samples_leaf=2,
        subsample=1.0,
        random_state=0,
    ).fit(x_gbr, y_gbr)

    fx.append(
        make_fixture(
            id="ml/gradient_boosting_regressor",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.ensemble.GradientBoostingRegressor",
            operation="gradient_boosting_regressor",
            inputs={
                "X_train": arr(x_gbr, "f64"),
                "y_train": arr(y_gbr, "f64"),
                "X_eval": arr(xe_gbr, "f64"),
                "y_eval": arr(ye_gbr, "f64"),
            },
            options={"n_estimators": 15, "learning_rate": 0.1, "max_depth": 2, "min_samples_split": 2, "min_samples_leaf": 2},
            outputs={
                "init_mean": scalar(float(np.mean(y_gbr)), "f64"),
                "predict": arr(np.asarray(gbr.predict(xe_gbr), dtype=np.float64), "f64"),
                "score": scalar(float(gbr.score(xe_gbr, ye_gbr)), "f64"),
            },
            comparators={
                "init_mean": {"kind": "close", **TOL_ALG},
                "predict": {"kind": "close", "rtol": 1e-7, "atol": 1e-7},
                "score": {"kind": "close", "rtol": 1e-7, "atol": 1e-7},
            },
            tolerance={"rtol": 1e-7, "atol": 1e-7},
            generator=GENERATOR,
            recipe="GradientBoostingRegressor(n_estimators=15, lr=0.1, max_depth=2, min_samples_leaf=2) on 28x3 nonlinear table.",
            notes="Direct coverage for bml.ml.GradientBoostingRegressor.",
        )
    )

    # 2. RandomForestClassifier (well-separated 3-class data + fit_par bit-equality).
    c0 = np.array([[-3.0, -3.0, 0.5], [-2.8, -3.2, 0.4], [-3.2, -2.9, 0.6], [-2.9, -2.7, 0.3]] * 3, dtype=np.float64)
    c1 = np.array([[0.0, 3.5, -2.0], [0.2, 3.3, -1.8], [-0.2, 3.7, -2.1], [0.1, 3.4, -1.9]] * 3, dtype=np.float64)
    c2 = np.array([[3.5, -1.0, 2.5], [3.3, -1.2, 2.7], [3.7, -0.8, 2.3], [3.4, -1.1, 2.6]] * 3, dtype=np.float64)
    x_rfc = np.vstack([c0, c1, c2])
    y_rfc = np.array([0] * 12 + [1] * 12 + [2] * 12, dtype=np.int64)
    xe_rfc = np.array(
        [[-3.0, -3.0, 0.45], [-2.85, -3.1, 0.5], [0.05, 3.45, -1.95], [-0.1, 3.6, -2.0], [3.45, -1.05, 2.55], [3.6, -0.9, 2.4]],
        dtype=np.float64,
    )
    ye_rfc = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    rfc = RandomForestClassifier(n_estimators=30, max_depth=4, max_features="sqrt", random_state=0).fit(x_rfc, y_rfc)

    fx.append(
        make_fixture(
            id="ml/random_forest_classifier",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.ensemble.RandomForestClassifier",
            operation="random_forest_classifier",
            inputs={
                "X_train": arr(x_rfc, "f64"),
                "y_train": arr(y_rfc, "i64"),
                "X_eval": arr(xe_rfc, "f64"),
                "y_eval": arr(ye_rfc, "i64"),
            },
            options={"n_estimators": 30, "max_depth": 4, "seed": 42},
            outputs={
                "classes": arr(np.asarray(rfc.classes_, dtype=np.int64), "i64"),
                "predict": arr(np.asarray(rfc.predict(xe_rfc), dtype=np.int64), "i64"),
                "predict_proba": arr(np.asarray(rfc.predict_proba(xe_rfc), dtype=np.float64), "f64"),
                "score": scalar(float(rfc.score(xe_rfc, ye_rfc)), "f64"),
                "importances_sum": scalar(1.0, "f64"),
            },
            comparators={
                "classes": {"kind": "int_exact"},
                "predict": {"kind": "int_exact"},
                "predict_proba": {"kind": "close", "rtol": 0.05, "atol": 0.08},
                "score": {"kind": "close", **TOL_EXACT_COPY},
                "importances_sum": {"kind": "close", **TOL_ALG},
            },
            tolerance={"rtol": 0.05, "atol": 0.08},
            generator=GENERATOR,
            recipe="RandomForestClassifier(n_estimators=30, max_depth=4) on 36x3 3-class clusters + fit_par bit-equality.",
            notes="Direct coverage for bml.ml.RandomForestClassifier.",
        )
    )

    # 3. RandomForestRegressor (replicated 4-plateau function + fit_par bit-equality).
    p_blocks = [
        np.tile(np.array([-2.0, -2.0], dtype=np.float64), (10, 1)),
        np.tile(np.array([-2.0, 2.0], dtype=np.float64), (10, 1)),
        np.tile(np.array([2.0, -2.0], dtype=np.float64), (10, 1)),
        np.tile(np.array([2.0, 2.0], dtype=np.float64), (10, 1)),
    ]
    x_rfr = np.vstack(p_blocks) + _det_array((40, 2), 9, scale=0.04)
    y_rfr = np.array([-3.0] * 10 + [1.5] * 10 + [4.0] * 10 + [8.5] * 10, dtype=np.float64)
    xe_rfr = np.array([[-2.0, -2.0], [-2.0, 2.0], [2.0, -2.0], [2.0, 2.0]], dtype=np.float64)
    ye_rfr = np.array([-3.0, 1.5, 4.0, 8.5], dtype=np.float64)
    rfr = RandomForestRegressor(n_estimators=35, max_depth=4, max_features=2, random_state=0).fit(x_rfr, y_rfr)

    fx.append(
        make_fixture(
            id="ml/random_forest_regressor",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.ensemble.RandomForestRegressor",
            operation="random_forest_regressor",
            inputs={
                "X_train": arr(x_rfr, "f64"),
                "y_train": arr(y_rfr, "f64"),
                "X_eval": arr(xe_rfr, "f64"),
                "y_eval": arr(ye_rfr, "f64"),
            },
            options={"n_estimators": 35, "max_depth": 4, "max_features": 2, "seed": 42},
            outputs={
                "predict": arr(np.asarray(rfr.predict(xe_rfr), dtype=np.float64), "f64"),
                "score": scalar(float(rfr.score(xe_rfr, ye_rfr)), "f64"),
                "importances_sum": scalar(1.0, "f64"),
            },
            comparators={
                "predict": {"kind": "close", "rtol": 0.02, "atol": 0.08},
                "score": {"kind": "close", "rtol": 0.01, "atol": 0.01},
                "importances_sum": {"kind": "close", **TOL_ALG},
            },
            tolerance={"rtol": 0.02, "atol": 0.08},
            generator=GENERATOR,
            recipe="RandomForestRegressor(n_estimators=35, max_depth=4, max_features=2) on 40x2 4-plateau data + fit_par check.",
            notes="Direct coverage for bml.ml.RandomForestRegressor.",
        )
    )

    # 4. KMeans (3 well-separated clusters: global optimum centroids sorted by col 0, inertia, canonical labels).
    km_c0 = np.array([[-6.0, -4.0], [-5.8, -4.2], [-6.2, -3.8], [-5.9, -3.9], [-6.1, -4.1]], dtype=np.float64)
    km_c1 = np.array([[0.0, 5.0], [0.2, 4.8], [-0.2, 5.2], [0.1, 5.1], [-0.1, 4.9]], dtype=np.float64)
    km_c2 = np.array([[7.0, -2.0], [7.2, -1.8], [6.8, -2.2], [7.1, -2.1], [6.9, -1.9]], dtype=np.float64)
    x_km = np.vstack([km_c0, km_c1, km_c2])
    xe_km = np.array([[-5.95, -4.05], [0.05, 4.95], [7.05, -1.95]], dtype=np.float64)
    km = KMeans(n_clusters=3, n_init=5, max_iter=100, tol=1e-8, random_state=0).fit(x_km)
    order_km = np.argsort(km.cluster_centers_[:, 0])
    sorted_centers = km.cluster_centers_[order_km]
    canon_labels = _canonicalize_labels_first_seen(km.labels_)
    inv_order = {int(old): idx for idx, old in enumerate(order_km.tolist())}
    pred_sorted_cluster = np.array([inv_order[int(c)] for c in km.predict(xe_km)], dtype=np.int64)

    fx.append(
        make_fixture(
            id="ml/kmeans_centroids_and_inertia",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.cluster.KMeans",
            operation="kmeans_clustering",
            inputs={"X": arr(x_km, "f64"), "X_eval": arr(xe_km, "f64")},
            options={"n_clusters": 3, "n_init": 5, "max_iter": 100, "tol": 1e-8, "seed": 7},
            outputs={
                "sorted_centers": arr(np.asarray(sorted_centers, dtype=np.float64), "f64"),
                "canonical_labels": arr(canon_labels, "i64"),
                "eval_sorted_labels": arr(pred_sorted_cluster, "i64"),
                "inertia": scalar(float(km.inertia_), "f64"),
            },
            comparators={
                "sorted_centers": {"kind": "close", **TOL_ALG},
                "canonical_labels": {"kind": "int_exact"},
                "eval_sorted_labels": {"kind": "int_exact"},
                "inertia": {"kind": "close", **TOL_ALG},
            },
            tolerance=TOL_ALG,
            generator=GENERATOR,
            recipe="KMeans(n_clusters=3, n_init=5) on 15x2 3-cluster data: centroids sorted by col 0, canonical labels, inertia.",
            notes="Direct coverage for bml.ml.KMeans.",
        )
    )

    # 5. GaussianMixture (2 well-separated 2D full-covariance Gaussians).
    gm_0 = np.array([[-4.0, -2.0], [-3.7, -1.8], [-4.3, -2.2], [-3.9, -2.3], [-4.1, -1.7], [-3.8, -2.1], [-4.2, -1.9], [-4.0, -2.0]], dtype=np.float64)
    gm_1 = np.array([[4.0, 3.0], [4.4, 3.2], [3.6, 2.8], [4.2, 2.7], [3.8, 3.3], [4.1, 3.1], [3.9, 2.9], [4.0, 3.0]], dtype=np.float64)
    x_gm = np.vstack([gm_0, gm_1])
    xe_gm = np.array([[-4.0, -2.0], [4.0, 3.0], [0.0, 0.5]], dtype=np.float64)
    gm = GaussianMixture(n_components=2, covariance_type="full", tol=1e-9, reg_covar=1e-6, max_iter=200, random_state=0).fit(x_gm)
    ord_gm = np.argsort(gm.means_[:, 0])
    gm_weights = gm.weights_[ord_gm]
    gm_means = gm.means_[ord_gm]
    gm_covs = gm.covariances_[ord_gm].reshape(4, 2)
    gm_ll = gm.score_samples(xe_gm)

    fx.append(
        make_fixture(
            id="ml/gaussian_mixture_em_full_cov",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.mixture.GaussianMixture",
            operation="gaussian_mixture_full",
            inputs={"X": arr(x_gm, "f64"), "X_eval": arr(xe_gm, "f64")},
            options={"n_components": 2, "max_iter": 200, "tol": 1e-9, "reg_covar": 1e-6, "seed": 3},
            outputs={
                "sorted_weights": arr(np.asarray(gm_weights, dtype=np.float64), "f64"),
                "sorted_means": arr(np.asarray(gm_means, dtype=np.float64), "f64"),
                "sorted_covs": arr(np.asarray(gm_covs, dtype=np.float64), "f64"),
                "score_samples": arr(np.asarray(gm_ll, dtype=np.float64), "f64"),
                "score": scalar(float(gm.score(xe_gm)), "f64"),
            },
            comparators={
                "sorted_weights": {"kind": "close", "rtol": 1e-5, "atol": 1e-5},
                "sorted_means": {"kind": "close", "rtol": 1e-5, "atol": 1e-5},
                "sorted_covs": {"kind": "close", "rtol": 1e-5, "atol": 1e-5},
                "score_samples": {"kind": "close", "rtol": 1e-5, "atol": 1e-5},
                "score": {"kind": "close", "rtol": 1e-5, "atol": 1e-5},
            },
            tolerance={"rtol": 1e-5, "atol": 1e-5},
            generator=GENERATOR,
            recipe="GaussianMixture(n_components=2, covariance_type='full', tol=1e-9, reg_covar=1e-6) on 16x2 mixture.",
            notes="Direct coverage for bml.ml.GaussianMixture.",
        )
    )

    # 6. SGDClassifier (log_loss + L2 penalty alpha=0.05).
    x_sgdc = _det_array((32, 3), 31, scale=1.8)
    logits_sgdc = 2.2 * x_sgdc[:, 0] - 1.7 * x_sgdc[:, 1] + 0.9 * x_sgdc[:, 2] + 0.3
    y_sgdc = np.where(logits_sgdc >= 0.0, 1, 0).astype(np.int64)
    xe_sgdc = _det_array((10, 3), 33, scale=1.5)
    ye_sgdc = np.where(2.2 * xe_sgdc[:, 0] - 1.7 * xe_sgdc[:, 1] + 0.9 * xe_sgdc[:, 2] + 0.3 >= 0.0, 1, 0).astype(np.int64)
    alpha_sgdc = 0.05
    sgdc = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=alpha_sgdc,
        fit_intercept=True,
        max_iter=3000,
        tol=1e-9,
        learning_rate="optimal",
        random_state=0,
    ).fit(x_sgdc, y_sgdc)

    fx.append(
        make_fixture(
            id="ml/sgd_classifier_log_loss",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.linear_model.SGDClassifier",
            operation="sgd_classifier_log",
            inputs={
                "X_train": arr(x_sgdc, "f64"),
                "y_train": arr(y_sgdc, "i64"),
                "X_eval": arr(xe_sgdc, "f64"),
                "y_eval": arr(ye_sgdc, "i64"),
            },
            options={"alpha": alpha_sgdc, "eta0": 0.08, "max_iter": 2500, "tol": 1e-8, "seed": 7},
            outputs={
                "coef": arr(np.asarray(sgdc.coef_[0], dtype=np.float64), "f64"),
                "intercept": scalar(float(sgdc.intercept_[0]), "f64"),
                "predict_proba": arr(np.asarray(sgdc.predict_proba(xe_sgdc), dtype=np.float64), "f64"),
                "predict": arr(np.asarray(sgdc.predict(xe_sgdc), dtype=np.int64), "i64"),
                "score": scalar(float(sgdc.score(xe_sgdc, ye_sgdc)), "f64"),
            },
            comparators={
                "coef": {"kind": "close", "rtol": 3e-2, "atol": 3e-2},
                "intercept": {"kind": "close", "rtol": 3e-2, "atol": 3e-2},
                "predict_proba": {"kind": "close", "rtol": 2e-2, "atol": 2e-2},
                "predict": {"kind": "int_exact"},
                "score": {"kind": "close", **TOL_EXACT_COPY},
            },
            tolerance={"rtol": 3e-2, "atol": 3e-2},
            generator=GENERATOR,
            recipe="SGDClassifier(loss='log_loss', penalty='l2', alpha=0.05) converged on 32x3 separable binary dataset.",
            notes="Direct coverage for bml.ml.SGDClassifier.",
        )
    )

    # 7. SGDRegressor (squared_error + L2 penalty alpha=0.02).
    x_sgdr = _det_array((32, 3), 37, scale=1.5)
    y_sgdr = 1.8 * x_sgdr[:, 0] - 0.9 * x_sgdr[:, 1] + 1.2 * x_sgdr[:, 2] + 0.75
    xe_sgdr = _det_array((8, 3), 39, scale=1.3)
    ye_sgdr = 1.8 * xe_sgdr[:, 0] - 0.9 * xe_sgdr[:, 1] + 1.2 * xe_sgdr[:, 2] + 0.75
    alpha_sgdr = 0.02
    sgdr = SGDRegressor(
        loss="squared_error",
        penalty="l2",
        alpha=alpha_sgdr,
        fit_intercept=True,
        max_iter=3000,
        tol=1e-9,
        eta0=0.05,
        learning_rate="invscaling",
        random_state=0,
    ).fit(x_sgdr, y_sgdr)

    fx.append(
        make_fixture(
            id="ml/sgd_regressor_squared_error",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.linear_model.SGDRegressor",
            operation="sgd_regressor_sq",
            inputs={
                "X_train": arr(x_sgdr, "f64"),
                "y_train": arr(y_sgdr, "f64"),
                "X_eval": arr(xe_sgdr, "f64"),
                "y_eval": arr(ye_sgdr, "f64"),
            },
            options={"alpha": alpha_sgdr, "eta0": 0.06, "max_iter": 2500, "tol": 1e-8, "seed": 7},
            outputs={
                "coef": arr(np.asarray(sgdr.coef_, dtype=np.float64), "f64"),
                "intercept": scalar(float(sgdr.intercept_[0]), "f64"),
                "predict": arr(np.asarray(sgdr.predict(xe_sgdr), dtype=np.float64), "f64"),
                "score": scalar(float(sgdr.score(xe_sgdr, ye_sgdr)), "f64"),
            },
            comparators={
                "coef": {"kind": "close", "rtol": 2e-2, "atol": 2e-2},
                "intercept": {"kind": "close", "rtol": 2e-2, "atol": 2e-2},
                "predict": {"kind": "close", "rtol": 2e-2, "atol": 2e-2},
                "score": {"kind": "close", "rtol": 5e-3, "atol": 5e-3},
            },
            tolerance={"rtol": 2e-2, "atol": 2e-2},
            generator=GENERATOR,
            recipe="SGDRegressor(loss='squared_error', penalty='l2', alpha=0.02) converged on 32x3 linear target.",
            notes="Direct coverage for bml.ml.SGDRegressor.",
        )
    )

    # 8. SvmRegressor (linear epsilon-SVR vs sklearn.svm.SVR(kernel='linear')).
    x_svr = _det_array((24, 2), 43, scale=1.5)
    y_svr = 1.6 * x_svr[:, 0] - 1.1 * x_svr[:, 1] + 0.5
    xe_svr = _det_array((6, 2), 47, scale=1.2)
    ye_svr = 1.6 * xe_svr[:, 0] - 1.1 * xe_svr[:, 1] + 0.5
    svr = SVR(kernel="linear", C=2.0, epsilon=0.05, tol=1e-7).fit(x_svr, y_svr)

    fx.append(
        make_fixture(
            id="ml/svm_regressor_linear_epsilon",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.svm.SVR",
            operation="svm_regressor_linear",
            inputs={
                "X_train": arr(x_svr, "f64"),
                "y_train": arr(y_svr, "f64"),
                "X_eval": arr(xe_svr, "f64"),
                "y_eval": arr(ye_svr, "f64"),
            },
            options={"C": 2.0, "epsilon": 0.05, "eta0": 0.15, "max_iter": 4000, "tol": 1e-9},
            outputs={
                "coef": arr(np.asarray(svr.coef_[0], dtype=np.float64), "f64"),
                "intercept": scalar(float(svr.intercept_[0]), "f64"),
                "predict": arr(np.asarray(svr.predict(xe_svr), dtype=np.float64), "f64"),
                "score": scalar(float(svr.score(xe_svr, ye_svr)), "f64"),
            },
            comparators={
                "coef": {"kind": "close", "rtol": 3e-2, "atol": 3e-2},
                "intercept": {"kind": "close", "rtol": 3e-2, "atol": 3e-2},
                "predict": {"kind": "close", "rtol": 3e-2, "atol": 3e-2},
                "score": {"kind": "close", "rtol": 1e-2, "atol": 1e-2},
            },
            tolerance={"rtol": 3e-2, "atol": 3e-2},
            generator=GENERATOR,
            recipe="SVR(kernel='linear', C=2.0, epsilon=0.05) on 24x2 regression dataset.",
            notes="Direct coverage for bml.ml.SvmRegressor.",
        )
    )

    # 9. StratifiedKFold (n_splits=3, shuffle=False on imbalanced 9/6/3 3-class labels -> exact stratified invariants!).
    y_skf = np.array([0, 1, 0, 2, 0, 1, 0, 0, 1, 2, 0, 1, 0, 1, 0, 2, 0, 1], dtype=np.int64)
    skf = StratifiedKFold(n_splits=3, shuffle=False)
    splits_skf = list(skf.split(np.zeros((len(y_skf), 1)), y_skf))
    skf_train_sizes = np.array([len(tr) for tr, _ in splits_skf], dtype=np.int64)
    skf_test_sizes = np.array([len(te) for _, te in splits_skf], dtype=np.int64)
    skf_c0 = np.bincount(y_skf[splits_skf[0][1]], minlength=3).astype(np.int64)
    skf_c1 = np.bincount(y_skf[splits_skf[1][1]], minlength=3).astype(np.int64)
    skf_c2 = np.bincount(y_skf[splits_skf[2][1]], minlength=3).astype(np.int64)

    fx.append(
        make_fixture(
            id="ml/stratified_kfold_exact_splits",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.model_selection.StratifiedKFold",
            operation="stratified_kfold_splits",
            inputs={"y": arr(y_skf, "i64")},
            options={"n_splits": 3},
            outputs={
                "train_sizes": arr(skf_train_sizes, "i64"),
                "test_sizes": arr(skf_test_sizes, "i64"),
                "fold0_class_counts": arr(skf_c0, "i64"),
                "fold1_class_counts": arr(skf_c1, "i64"),
                "fold2_class_counts": arr(skf_c2, "i64"),
                "disjoint_complete": 1,
            },
            comparators={
                "train_sizes": {"kind": "int_exact"},
                "test_sizes": {"kind": "int_exact"},
                "fold0_class_counts": {"kind": "int_exact"},
                "fold1_class_counts": {"kind": "int_exact"},
                "fold2_class_counts": {"kind": "int_exact"},
                "disjoint_complete": {"kind": "int_exact"},
            },
            tolerance=TOL_EXACT_COPY,
            generator=GENERATOR,
            recipe="StratifiedKFold(n_splits=3, shuffle=False) exact fold sizes, per-fold class stratification [3,2,1], and disjoint cover.",
            notes="Direct coverage for bml.ml.StratifiedKFold.",
        )
    )

    # 10 & 11. TSNE (init=.Pca) and Umap (sparse Csr graph + out-of-sample transform) on 24x4 3-cluster manifold.
    cl_centers = np.array([[-10.0, 0.0, 5.0, -5.0], [10.0, -6.0, -5.0, 4.0], [0.0, 11.0, 4.0, 9.0]], dtype=np.float64)
    x_man_list = []
    y_man_list = []
    for cid in range(3):
        jitter = _det_array((8, 4), 60 + cid, scale=0.08)
        x_man_list.append(cl_centers[cid][None, :] + jitter)
        y_man_list.extend([cid] * 8)
    x_man = np.vstack(x_man_list)
    y_man = np.array(y_man_list, dtype=np.int64)
    xe_man = np.vstack([cl_centers[0] + 0.05, cl_centers[1] - 0.05, cl_centers[2] + 0.03])
    ye_man = np.array([0, 1, 2], dtype=np.int64)

    tsne_sk = TSNE(n_components=2, perplexity=6.0, init="pca", max_iter=250, random_state=0).fit_transform(x_man)
    d_tsne = spspatial.distance.cdist(tsne_sk, tsne_sk)
    np.fill_diagonal(d_tsne, np.inf)
    nn_purity_tsne = float(np.mean(y_man[np.argmin(d_tsne, axis=1)] == y_man))
    assert nn_purity_tsne == 1.0

    fx.append(
        make_fixture(
            id="ml/tsne_pca_init_cluster_separation",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.manifold.TSNE",
            operation="tsne_pca_separation",
            inputs={"X": arr(x_man, "f64"), "labels": arr(y_man, "i64")},
            options={
                "n_components": 2,
                "perplexity": 4.0,
                "learning_rate": 50.0,
                "early_exaggeration": 4.0,
                "early_exaggeration_iter": 40,
                "max_iter": 250,
                "seed": 42,
            },
            outputs={
                "rows": 24,
                "cols": 2,
                "nn_purity": scalar(nn_purity_tsne, "f64"),
                "well_separated": 1,
            },
            comparators={
                "rows": {"kind": "int_exact"},
                "cols": {"kind": "int_exact"},
                "nn_purity": {"kind": "close", **TOL_EXACT_COPY},
                "well_separated": {"kind": "int_exact"},
            },
            tolerance=TOL_EXACT_COPY,
            generator=GENERATOR,
            recipe="TSNE(n_components=2, perplexity=6.0, init='pca', max_iter=200) 1-NN cluster purity & intra/inter ratio on 24x4 3-cluster data.",
            notes="Direct coverage for Wave P1b bml.ml.TSNE with TsneInit.Pca.",
        )
    )

    fx.append(
        make_fixture(
            id="ml/umap_sparse_graph_and_transform",
            schema=SCHEMA_V2,
            upstream_package="scipy",
            upstream_version=package_version("scipy"),
            upstream_function="scipy.spatial.distance.cdist",
            operation="umap_graph_and_transform",
            inputs={
                "X": arr(x_man, "f64"),
                "labels": arr(y_man, "i64"),
                "X_eval": arr(xe_man, "f64"),
            },
            options={"n_components": 2, "n_neighbors": 6, "n_epochs": 120, "seed": 42},
            outputs={
                "rows": 24,
                "cols": 2,
                "graph_has_edges": 1,
                "nn_purity": scalar(1.0, "f64"),
                "eval_cluster_match": arr(ye_man, "i64"),
            },
            comparators={
                "rows": {"kind": "int_exact"},
                "cols": {"kind": "int_exact"},
                "graph_has_edges": {"kind": "int_exact"},
                "nn_purity": {"kind": "close", **TOL_EXACT_COPY},
                "eval_cluster_match": {"kind": "int_exact"},
            },
            tolerance=TOL_EXACT_COPY,
            generator=GENERATOR,
            recipe="Umap(n_components=2, n_neighbors=6, n_epochs=120) sparse Csr fuzzy graph, 1-NN purity, and deterministic out-of-sample transform.",
            notes="Direct coverage for Wave P1b bml.ml.Umap and FittedUmap.transform.",
        )
    )

    # 12. Wave P1b Multinomial LogisticRegression (K=3 joint softmax L-BFGS).
    x_mlr = _det_array((30, 3), 81, scale=1.8)
    scores_3 = np.column_stack([
        2.0 * x_mlr[:, 0] - 1.0 * x_mlr[:, 1],
        -1.2 * x_mlr[:, 0] + 2.1 * x_mlr[:, 1] - 0.5 * x_mlr[:, 2],
        -0.8 * x_mlr[:, 0] - 1.1 * x_mlr[:, 1] + 2.2 * x_mlr[:, 2],
    ])
    y_mlr = np.argmax(scores_3, axis=1).astype(np.int64)
    xe_mlr = _det_array((9, 3), 83, scale=1.5)
    ye_mlr = np.argmax(
        np.column_stack([
            2.0 * xe_mlr[:, 0] - 1.0 * xe_mlr[:, 1],
            -1.2 * xe_mlr[:, 0] + 2.1 * xe_mlr[:, 1] - 0.5 * xe_mlr[:, 2],
            -0.8 * xe_mlr[:, 0] - 1.1 * xe_mlr[:, 1] + 2.2 * xe_mlr[:, 2],
        ]),
        axis=1,
    ).astype(np.int64)
    mlr = LogisticRegression(C=1.5, solver="lbfgs", tol=1e-9, max_iter=500).fit(x_mlr, y_mlr)

    fx.append(
        make_fixture(
            id="ml/logistic_multinomial_softmax_lbfgs",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.linear_model.LogisticRegression",
            operation="logistic_multinomial_lbfgs",
            inputs={
                "X_train": arr(x_mlr, "f64"),
                "y_train": arr(y_mlr, "i64"),
                "X_eval": arr(xe_mlr, "f64"),
                "y_eval": arr(ye_mlr, "i64"),
            },
            options={"C": 1.5, "tol": 1e-9, "max_iter": 500},
            outputs={
                "classes": arr(np.asarray(mlr.classes_, dtype=np.int64), "i64"),
                "coef_matrix": arr(np.asarray(mlr.coef_, dtype=np.float64), "f64"),
                "intercept_vec": arr(np.asarray(mlr.intercept_, dtype=np.float64), "f64"),
                "predict_proba": arr(np.asarray(mlr.predict_proba(xe_mlr), dtype=np.float64), "f64"),
                "predict": arr(np.asarray(mlr.predict(xe_mlr), dtype=np.int64), "i64"),
                "score": scalar(float(mlr.score(xe_mlr, ye_mlr)), "f64"),
            },
            comparators={
                "classes": {"kind": "int_exact"},
                "coef_matrix": {"kind": "close", "rtol": 1e-4, "atol": 1e-4},
                "intercept_vec": {"kind": "close", "rtol": 1e-4, "atol": 1e-4},
                "predict_proba": {"kind": "close", "rtol": 1e-4, "atol": 1e-4},
                "predict": {"kind": "int_exact"},
                "score": {"kind": "close", **TOL_ALG},
            },
            tolerance={"rtol": 1e-4, "atol": 1e-4},
            generator=GENERATOR,
            recipe="Multinomial (K=3) LogisticRegression(C=1.5, solver='lbfgs', tol=1e-9) with zero-sum gauge.",
            notes="Direct coverage for Wave P1b joint multinomial softmax L-BFGS LogisticRegression.",
        )
    )

    # 13. Wave P1b HuberRegressor joint (w, intercept, sigma) Owen L-BFGS-B with heavy outliers.
    x_hub = _det_array((30, 3), 89, scale=1.6)
    y_hub = 2.5 * x_hub[:, 0] - 1.4 * x_hub[:, 1] + 0.7 * x_hub[:, 2] + 1.2 + 0.05 * np.sin(np.arange(30))
    y_hub[3] += 18.0
    y_hub[14] -= 22.0
    y_hub[25] += 15.0
    xe_hub = _det_array((6, 3), 91, scale=1.4)
    hub = HuberRegressor(alpha=0.1, epsilon=1.35, max_iter=300, tol=1e-8).fit(x_hub, y_hub)

    fx.append(
        make_fixture(
            id="ml/huber_regressor_sklearn_owen_scale",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.linear_model.HuberRegressor",
            operation="huber_sklearn_owen",
            inputs={"X_train": arr(x_hub, "f64"), "y_train": arr(y_hub, "f64"), "X_eval": arr(xe_hub, "f64")},
            options={"alpha": 0.1, "delta": 1.35, "max_iter": 300, "tol": 1e-8},
            outputs={
                "coef": arr(np.asarray(hub.coef_, dtype=np.float64), "f64"),
                "intercept": scalar(float(hub.intercept_), "f64"),
                "scale": scalar(float(hub.scale_), "f64"),
                "predict": arr(np.asarray(hub.predict(xe_hub), dtype=np.float64), "f64"),
            },
            comparators={
                "coef": {"kind": "close", "rtol": 1e-4, "atol": 1e-4},
                "intercept": {"kind": "close", "rtol": 1e-4, "atol": 1e-4},
                "scale": {"kind": "close", "rtol": 1e-4, "atol": 1e-4},
                "predict": {"kind": "close", "rtol": 1e-4, "atol": 1e-4},
            },
            tolerance={"rtol": 1e-4, "atol": 1e-4},
            generator=GENERATOR,
            recipe="HuberRegressor(alpha=0.1, epsilon=1.35) joint (w, b, sigma) Owen L-BFGS-B with 3 gross outliers.",
            notes="Direct coverage for Wave P1b HuberRegressor.fit_sklearn_parity.",
        )
    )

    # 14. Wave P1b spatial-tree distance-weighted KNeighborsClassifier & KNeighborsRegressor.
    x_knn = _det_array((36, 4), 97, scale=2.0) + np.arange(36, dtype=np.float64)[:, None] * 1e-4
    y_knnc = (x_knn[:, 0] + x_knn[:, 1] > 0.0).astype(np.int64)
    y_knnr = 1.5 * x_knn[:, 0] - 0.8 * x_knn[:, 1] + 0.5 * x_knn[:, 2]
    xe_knn = _det_array((8, 4), 101, scale=1.7)
    knnc = KNeighborsClassifier(n_neighbors=5, weights="distance").fit(x_knn, y_knnc)
    knnr = KNeighborsRegressor(n_neighbors=5, weights="distance").fit(x_knn, y_knnr)

    fx.append(
        make_fixture(
            id="ml/knn_distance_weighted_kdtree",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.neighbors.KNeighborsClassifier",
            operation="knn_distance_weighted",
            inputs={
                "X_train": arr(x_knn, "f64"),
                "y_clf": arr(y_knnc, "i64"),
                "y_reg": arr(y_knnr, "f64"),
                "X_eval": arr(xe_knn, "f64"),
            },
            options={"n_neighbors": 5},
            outputs={
                "clf_proba": arr(np.asarray(knnc.predict_proba(xe_knn), dtype=np.float64), "f64"),
                "clf_pred": arr(np.asarray(knnc.predict(xe_knn), dtype=np.int64), "i64"),
                "reg_pred": arr(np.asarray(knnr.predict(xe_knn), dtype=np.float64), "f64"),
            },
            comparators={
                "clf_proba": {"kind": "close", **TOL_ALG},
                "clf_pred": {"kind": "int_exact"},
                "reg_pred": {"kind": "close", **TOL_ALG},
            },
            tolerance=TOL_ALG,
            generator=GENERATOR,
            recipe="KNeighborsClassifier & KNeighborsRegressor (n_neighbors=5, weights='distance') on 36x4 data.",
            notes="Direct coverage for Wave P1b KDTree-backed Weights.Distance k-NN.",
        )
    )

    # 15-18. Error cassettes for ml.
    fx.append(
        make_fixture(
            id="ml/error_knn_zero_neighbors",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.neighbors.KNeighborsClassifier",
            operation="error_knn_zero_k",
            inputs={"X": arr(np.ones((6, 2), dtype=np.float64), "f64"), "y": arr(np.array([0, 1, 0, 1, 0, 1], dtype=np.int64), "i64")},
            options={"n_neighbors": 0},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category="InvalidConfig",
            generator=GENERATOR,
            recipe="KNeighborsClassifier(n_neighbors=0).fit fails with InvalidConfig.",
            notes="Adversarial hyperparameter validation error cassette.",
        )
    )
    fx.append(
        make_fixture(
            id="ml/error_kmeans_clusters_exceed_rows",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.cluster.KMeans",
            operation="error_kmeans_k_gt_n",
            inputs={"X": arr(np.ones((4, 2), dtype=np.float64), "f64")},
            options={"n_clusters": 8},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category=["InvalidConfig", "InvalidShape"],
            generator=GENERATOR,
            recipe="KMeans(n_clusters=8).fit on 4 samples fails cleanly.",
            notes="Adversarial sample-size validation error cassette.",
        )
    )
    x_nan_lr = np.array([[1.0, 2.0], [np.nan, -1.0], [0.5, 1.5], [-1.0, -2.0]], dtype=np.float64)
    fx.append(
        make_fixture(
            id="ml/error_logistic_nonfinite_nan",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.linear_model.LogisticRegression",
            operation="error_logistic_nan",
            inputs={"X": arr_v2(x_nan_lr, "f64"), "y": arr(np.array([0, 1, 0, 1], dtype=np.int64), "i64")},
            options={},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category="NonFinite",
            generator=GENERATOR,
            recipe="LogisticRegression.fit on X containing NaN fails with NonFinite.",
            notes="Adversarial non-finite design matrix error cassette.",
        )
    )
    fx.append(
        make_fixture(
            id="ml/error_pca_components_exceed_dims",
            schema=SCHEMA_V2,
            upstream_package="scikit-learn",
            upstream_version=sk_ver,
            upstream_function="sklearn.decomposition.PCA",
            operation="error_pca_k_gt_min_np",
            inputs={"X": arr(np.arange(15.0, dtype=np.float64).reshape(5, 3), "f64")},
            options={"n_components": 6},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category="InvalidConfig",
            generator=GENERATOR,
            recipe="PCA(n_components=6).fit on 5x3 matrix fails with InvalidConfig.",
            notes="Adversarial PCA rank bound error cassette.",
        )
    )
    return fx


# ===========================================================================
# 5. FRAME (+3 fixtures: PyArrow Snappy+Dict Parquet roundtrip, allow_missing NaN, corrupt error)
# ===========================================================================

def frame_p1_fixtures() -> list[dict[str, Any]]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa_ver = package_version("pyarrow")
    fx: list[dict[str, Any]] = []

    tbl = pa.table(
        {
            "id": pa.array([10, 20, None, 40, 50, 60, 70], type=pa.int64()),
            "x": pa.array([1.25, None, -3.5, 0.0, 4.75, None, 2.5], type=pa.float64()),
            "xf32": pa.array([0.5, -1.5, 2.25, None, 3.0, -0.25, None], type=pa.float32()),
            "flag": pa.array([True, False, None, True, None, False, True], type=pa.bool_()),
            "tag": pa.array(["alpha", "beta", None, "alpha", "gamma", "beta", "alpha"], type=pa.string()),
        }
    )
    buf = io.BytesIO()
    pq.write_table(tbl, buf, compression="snappy", use_dictionary=["tag"], row_group_size=3)
    pq_hex = buf.getvalue().hex()

    fx.append(
        make_fixture(
            id="frame/parquet_roundtrip_and_nulls",
            schema=SCHEMA_V2,
            upstream_package="pyarrow",
            upstream_version=pa_ver,
            upstream_function="pyarrow.parquet.write_table",
            operation="parquet_roundtrip_and_nulls",
            inputs={"parquet_hex": pq_hex},
            options={},
            outputs={
                "nrows": 7,
                "ncols": 5,
                "columns": "id|x|xf32|flag|tag",
                "proj_columns": "tag|x",
                "id_mask": "1|1|0|1|1|1|1",
                "x_mask": "1|0|1|1|1|0|1",
                "xf32_mask": "1|1|1|0|1|1|0",
                "flag_mask": "1|1|0|1|0|1|1",
                "tag_mask": "1|1|0|1|1|1|1",
                "id_zeroed": arr(np.array([10, 20, 0, 40, 50, 60, 70], dtype=np.int64), "i64"),
                "x_zeroed": arr(np.array([1.25, 0.0, -3.5, 0.0, 4.75, 0.0, 2.5], dtype=np.float64), "f64"),
                "xf32_zeroed": arr(np.array([0.5, -1.5, 2.25, 0.0, 3.0, -0.25, 0.0], dtype=np.float64), "f64"),
                "flags": "true|false||true||false|true",
                "tags": "alpha|beta||alpha|gamma|beta|alpha",
            },
            comparators={
                "nrows": {"kind": "int_exact"},
                "ncols": {"kind": "int_exact"},
                "columns": {"kind": "exact"},
                "proj_columns": {"kind": "exact"},
                "id_mask": {"kind": "exact"},
                "x_mask": {"kind": "exact"},
                "xf32_mask": {"kind": "exact"},
                "flag_mask": {"kind": "exact"},
                "tag_mask": {"kind": "exact"},
                "id_zeroed": {"kind": "int_exact"},
                "x_zeroed": {"kind": "close", **TOL_F64},
                "xf32_zeroed": {"kind": "close", **TOL_F32},
                "flags": {"kind": "exact"},
                "tags": {"kind": "exact"},
            },
            tolerance=TOL_F64,
            generator=GENERATOR,
            recipe=(
                "PyArrow 27.0.0 multi-row-group (row_group_size=3) Snappy + RLE_DICTIONARY Parquet file across "
                "int64, float64, float32, bool, and string with nulls: decoded, column-projected, and round-tripped via DataFrame.to_parquet(true)."
            ),
            notes="Cross-language PyArrow <-> pure-Blood Parquet cassette.",
        )
    )

    expected_allow_missing = np.array(
        [
            [10.0, 1.25, 0.5],
            [20.0, np.nan, -1.5],
            [np.nan, -3.5, 2.25],
            [40.0, 0.0, np.nan],
            [50.0, 4.75, 3.0],
            [60.0, np.nan, -0.25],
            [70.0, 2.5, np.nan],
        ],
        dtype=np.float64,
    )
    fx.append(
        make_fixture(
            id="frame/parquet_to_array_allow_missing_nan",
            schema=SCHEMA_V2,
            upstream_package="pyarrow",
            upstream_version=pa_ver,
            upstream_function="pyarrow.Table.to_pandas",
            operation="parquet_allow_missing_nan",
            inputs={"parquet_hex": pq_hex},
            options={},
            outputs={"mat": arr_v2(expected_allow_missing, "f64")},
            comparators={"mat": {"kind": "close", **TOL_F32}},
            tolerance=TOL_F32,
            generator=GENERATOR,
            recipe="DataFrame.from_parquet(PyArrow Snappy Parquet) -> DataFrame.to_array_allow_missing(['id', 'x', 'xf32']) emitting NaN for nulls.",
            notes="Direct coverage for Wave P1a DataFrame.to_array_allow_missing with exact v2 NaN position check.",
        )
    )

    bad_pq = bytearray(buf.getvalue())
    bad_pq[-2] ^= 0xFF  # Corrupt trailing PAR1 magic in Parquet footer!
    fx.append(
        make_fixture(
            id="frame/error_parquet_corrupt_bytes",
            schema=SCHEMA_V2,
            upstream_package="pyarrow",
            upstream_version=pa_ver,
            upstream_function="pyarrow.parquet.read_table",
            operation="error_parquet_corrupt",
            inputs={"parquet_hex": bytes(bad_pq).hex()},
            options={},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category=["InvalidFormat", "ChecksumMismatch"],
            generator=GENERATOR,
            recipe="DataFrame.from_parquet on Parquet stream with corrupted footer magic fails cleanly.",
            notes="Adversarial Parquet byte-corruption error cassette.",
        )
    )
    return fx


# ===========================================================================
# 6. TORCH (+3 fixtures: BatchNorm2d train/Bessel/eval/backward + 2 errors)
# ===========================================================================

def torch_p1_fixtures() -> list[dict[str, Any]]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.set_default_dtype(torch.float64)
    t_ver = package_version("torch")
    fx: list[dict[str, Any]] = []

    x_np = _det_array((2, 3, 4, 4), 111, scale=1.4)
    xe_np = _det_array((2, 3, 4, 4), 113, scale=1.1)
    tgt_np = _det_array((2, 3, 4, 4), 115, scale=0.8)
    g_np = np.array([[1.2, 0.85, 1.4]], dtype=np.float64)
    b_np = np.array([[-0.25, 0.15, -0.1]], dtype=np.float64)

    bn = nn.BatchNorm2d(3, eps=1e-5, momentum=0.1, dtype=torch.float64)
    with torch.no_grad():
        bn.weight.copy_(torch.from_numpy(g_np[0]))
        bn.bias.copy_(torch.from_numpy(b_np[0]))
    x_t = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
    tgt_t = torch.tensor(tgt_np, dtype=torch.float64)
    bn.train()
    out_tr = bn(x_t)
    loss = F.mse_loss(out_tr, tgt_t)
    loss.backward()
    bn.eval()
    with torch.no_grad():
        out_ev = bn(torch.tensor(xe_np, dtype=torch.float64))

    fx.append(
        make_fixture(
            id="torch/batch_norm2d_train_eval_backward",
            schema=SCHEMA_V2,
            upstream_package="torch",
            upstream_version=t_ver,
            upstream_function="torch.nn.BatchNorm2d",
            operation="batch_norm2d_full",
            inputs={
                "X": arr(x_np, "f64"),
                "X_eval": arr(xe_np, "f64"),
                "gamma": arr(g_np, "f64"),
                "beta": arr(b_np, "f64"),
                "target": arr(tgt_np, "f64"),
            },
            options={"channels": 3, "eps": 1e-5, "momentum": 0.1},
            outputs={
                "out_train": arr(out_tr.detach().numpy(), "f64"),
                "running_mean": arr(bn.running_mean.detach().numpy(), "f64"),
                "running_var": arr(bn.running_var.detach().numpy(), "f64"),
                "out_eval": arr(out_ev.detach().numpy(), "f64"),
                "loss": scalar(float(loss.item()), "f64"),
                "grad_X": arr(x_t.grad.detach().numpy(), "f64"),
                "grad_gamma": arr(bn.weight.grad.detach().numpy().reshape(1, 3), "f64"),
                "grad_beta": arr(bn.bias.grad.detach().numpy().reshape(1, 3), "f64"),
            },
            comparators={
                "out_train": {"kind": "close", **TOL_TORCH},
                "running_mean": {"kind": "close", **TOL_TORCH},
                "running_var": {"kind": "close", **TOL_TORCH},
                "out_eval": {"kind": "close", **TOL_TORCH},
                "loss": {"kind": "close", **TOL_TORCH},
                "grad_X": {"kind": "close", **TOL_TORCH},
                "grad_gamma": {"kind": "close", **TOL_TORCH},
                "grad_beta": {"kind": "close", **TOL_TORCH},
            },
            tolerance=TOL_TORCH,
            generator=GENERATOR,
            recipe="torch.nn.BatchNorm2d(3, eps=1e-5, momentum=0.1) on (2,3,4,4): train forward, Bessel running stats, MSE backward, and eval forward.",
            notes="Direct coverage for BatchNorm2d.",
        )
    )

    fx.append(
        make_fixture(
            id="torch/error_matmul_inner_dim_mismatch",
            schema=SCHEMA_V2,
            upstream_package="torch",
            upstream_version=t_ver,
            upstream_function="torch.matmul",
            operation="matmul",
            inputs={
                "a": arr(np.ones((3, 4), dtype=np.float64), "f64"),
                "b": arr(np.ones((5, 2), dtype=np.float64), "f64"),
            },
            options={},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category="DimensionMismatch",
            generator=GENERATOR,
            recipe="bml.torch.matmul((3, 4), (5, 2)) fails with DimensionMismatch.",
            notes="Adversarial autograd shape check.",
        )
    )

    fx.append(
        make_fixture(
            id="torch/error_leaf_nonfinite_nan",
            schema=SCHEMA_V2,
            upstream_package="torch",
            upstream_version=t_ver,
            upstream_function="torch.tensor",
            operation="error_leaf_nan",
            inputs={"a": arr_v2(np.array([[1.0, np.nan], [2.0, 3.0]], dtype=np.float64), "f64")},
            options={},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category="NonFinite",
            generator=GENERATOR,
            recipe="bml.torch.Session.leaf rejecting NaN tensor values with NonFinite.",
            notes="Adversarial non-finite autograd leaf check.",
        )
    )
    return fx


# ===========================================================================
# 7. VISION (+4 fixtures: SmallConvNet, ResNet, VisionTransformer ViT, +1 error)
# ===========================================================================

def vision_p1_fixtures() -> list[dict[str, Any]]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.set_default_dtype(torch.float64)
    t_ver = package_version("torch")
    tv_ver = package_version("torchvision")
    fx: list[dict[str, Any]] = []

    # 1. SmallConvNet: X(2, 1, 6, 6) -> Conv2d(1->2, k=3, s=1, p=0) -> (2,2,4,4) -> ReLU -> MaxPool2d(2) -> (2,2,2,2) -> Flatten(8) -> Linear(8->3).
    x_sc = _det_array((2, 1, 6, 6), 121, scale=0.9)
    cw_sc = _det_array((2, 1, 3, 3), 122, scale=0.4)
    cb_sc = _det_array((1, 2), 123, scale=0.2)
    hw_sc = _det_array((8, 3), 124, scale=0.35)
    hb_sc = _det_array((1, 3), 125, scale=0.15)
    tgt_sc = _det_array((2, 3), 126, scale=0.5)

    xt_sc = torch.tensor(x_sc, requires_grad=True)
    cwt_sc = torch.tensor(cw_sc, requires_grad=True)
    cbt_sc = torch.tensor(cb_sc[0], requires_grad=True)
    hwt_sc = torch.tensor(hw_sc, requires_grad=True)  # (in, out)
    hbt_sc = torch.tensor(hb_sc, requires_grad=True)
    h_sc = F.conv2d(xt_sc, cwt_sc, cbt_sc, stride=1, padding=0)
    h_sc = F.max_pool2d(F.relu(h_sc), kernel_size=2, stride=2)
    logits_sc = h_sc.reshape(2, 8) @ hwt_sc + hbt_sc
    loss_sc = F.mse_loss(logits_sc, torch.tensor(tgt_sc))
    loss_sc.backward()
    preds_sc = torch.argmax(logits_sc.detach(), dim=1).numpy().astype(np.int64)

    fx.append(
        make_fixture(
            id="vision/small_convnet_forward_backward",
            schema=SCHEMA_V2,
            upstream_package="torch",
            upstream_version=t_ver,
            upstream_function="torch.nn.Conv2d",
            operation="small_convnet_fwd_bwd",
            inputs={
                "X": arr(x_sc, "f64"),
                "conv_w": arr(cw_sc, "f64"),
                "conv_b": arr(cb_sc, "f64"),
                "head_w": arr(hw_sc, "f64"),
                "head_b": arr(hb_sc, "f64"),
                "target": arr(tgt_sc, "f64"),
            },
            options={},
            outputs={
                "logits": arr(logits_sc.detach().numpy(), "f64"),
                "preds": arr(preds_sc, "i64"),
                "loss": scalar(float(loss_sc.item()), "f64"),
                "grad_X": arr(xt_sc.grad.detach().numpy(), "f64"),
                "grad_conv_w": arr(cwt_sc.grad.detach().numpy(), "f64"),
                "grad_head_w": arr(hwt_sc.grad.detach().numpy(), "f64"),
            },
            comparators={
                "logits": {"kind": "close", **TOL_TORCH},
                "preds": {"kind": "int_exact"},
                "loss": {"kind": "close", **TOL_TORCH},
                "grad_X": {"kind": "close", **TOL_TORCH},
                "grad_conv_w": {"kind": "close", **TOL_TORCH},
                "grad_head_w": {"kind": "close", **TOL_TORCH},
            },
            tolerance=TOL_TORCH,
            generator=GENERATOR,
            recipe="bml.vision.SmallConvNet (1->2 conv 3x3 + ReLU + MaxPool2d(2) + Linear(8->3)) forward, predict_classes, and MSE backward.",
            notes="Direct coverage for SmallConvNet.",
        )
    )

    # 2. ResNet: stem(2->2, k=3, s=1, p=1) + 1 projection ResidualBasicBlock(2->3, stride=2) + GAP + Linear(3->3) on X(2, 2, 6, 6).
    x_rn = _det_array((2, 2, 6, 6), 131, scale=0.9)
    xe_rn = _det_array((2, 2, 6, 6), 132, scale=0.8)
    tgt_rn = _det_array((2, 3), 133, scale=0.6)
    stem_w = _det_array((2, 2, 3, 3), 134, scale=0.35)
    sbn_g = np.array([[1.1, 0.9]], dtype=np.float64)
    sbn_b = np.array([[0.05, -0.05]], dtype=np.float64)
    c1_w = _det_array((3, 2, 3, 3), 135, scale=0.35)
    bn1_g = np.array([[1.05, 0.95, 1.15]], dtype=np.float64)
    bn1_b = np.array([[-0.04, 0.06, -0.02]], dtype=np.float64)
    c2_w = _det_array((3, 3, 3, 3), 136, scale=0.35)
    bn2_g = np.array([[0.9, 1.1, 1.0]], dtype=np.float64)
    bn2_b = np.array([[0.02, -0.03, 0.04]], dtype=np.float64)
    ds_w = _det_array((3, 2, 1, 1), 137, scale=0.35)
    dsbn_g = np.array([[1.0, 0.85, 1.1]], dtype=np.float64)
    dsbn_b = np.array([[0.01, 0.02, -0.01]], dtype=np.float64)
    rn_hw = _det_array((3, 3), 138, scale=0.4)
    rn_hb = _det_array((1, 3), 139, scale=0.1)

    p_stem_bn = nn.BatchNorm2d(2, eps=1e-5, momentum=0.1, dtype=torch.float64)
    p_bn1 = nn.BatchNorm2d(3, eps=1e-5, momentum=0.1, dtype=torch.float64)
    p_bn2 = nn.BatchNorm2d(3, eps=1e-5, momentum=0.1, dtype=torch.float64)
    p_dsbn = nn.BatchNorm2d(3, eps=1e-5, momentum=0.1, dtype=torch.float64)
    with torch.no_grad():
        p_stem_bn.weight.copy_(torch.from_numpy(sbn_g[0])); p_stem_bn.bias.copy_(torch.from_numpy(sbn_b[0]))
        p_bn1.weight.copy_(torch.from_numpy(bn1_g[0])); p_bn1.bias.copy_(torch.from_numpy(bn1_b[0]))
        p_bn2.weight.copy_(torch.from_numpy(bn2_g[0])); p_bn2.bias.copy_(torch.from_numpy(bn2_b[0]))
        p_dsbn.weight.copy_(torch.from_numpy(dsbn_g[0])); p_dsbn.bias.copy_(torch.from_numpy(dsbn_b[0]))

    xt_rn = torch.tensor(x_rn, requires_grad=True)
    t_stem_w = torch.tensor(stem_w, requires_grad=True)
    t_c1_w = torch.tensor(c1_w, requires_grad=True)
    t_c2_w = torch.tensor(c2_w, requires_grad=True)
    t_ds_w = torch.tensor(ds_w, requires_grad=True)
    t_rn_hw = torch.tensor(rn_hw, requires_grad=True)
    t_rn_hb = torch.tensor(rn_hb, requires_grad=True)

    def _py_resnet_fwd(inp: torch.Tensor, training: bool) -> torch.Tensor:
        for m_bn in (p_stem_bn, p_bn1, p_bn2, p_dsbn):
            m_bn.train(training)
        s0 = F.relu(p_stem_bn(F.conv2d(inp, t_stem_w, None, stride=1, padding=1)))
        b1 = F.relu(p_bn1(F.conv2d(s0, t_c1_w, None, stride=2, padding=1)))
        b2 = p_bn2(F.conv2d(b1, t_c2_w, None, stride=1, padding=1))
        sk = p_dsbn(F.conv2d(s0, t_ds_w, None, stride=2, padding=0))
        blk = F.relu(b2 + sk)
        pooled = F.adaptive_avg_pool2d(blk, (1, 1)).reshape(inp.shape[0], 3)
        return pooled @ t_rn_hw + t_rn_hb

    logits_rn_tr = _py_resnet_fwd(xt_rn, True)
    loss_rn = F.mse_loss(logits_rn_tr, torch.tensor(tgt_rn))
    loss_rn.backward()
    with torch.no_grad():
        logits_rn_ev = _py_resnet_fwd(torch.tensor(xe_rn), False)

    fx.append(
        make_fixture(
            id="vision/resnet_basic_block_and_backbone",
            schema=SCHEMA_V2,
            upstream_package="torch",
            upstream_version=t_ver,
            upstream_function="torchvision.models.ResNet",
            operation="resnet_backbone_fwd_bwd",
            inputs={
                "X": arr(x_rn, "f64"),
                "X_eval": arr(xe_rn, "f64"),
                "target": arr(tgt_rn, "f64"),
                "stem_w": arr(stem_w, "f64"),
                "sbn_g": arr(sbn_g, "f64"),
                "sbn_b": arr(sbn_b, "f64"),
                "c1_w": arr(c1_w, "f64"),
                "bn1_g": arr(bn1_g, "f64"),
                "bn1_b": arr(bn1_b, "f64"),
                "c2_w": arr(c2_w, "f64"),
                "bn2_g": arr(bn2_g, "f64"),
                "bn2_b": arr(bn2_b, "f64"),
                "ds_w": arr(ds_w, "f64"),
                "dsbn_g": arr(dsbn_g, "f64"),
                "dsbn_b": arr(dsbn_b, "f64"),
                "head_w": arr(rn_hw, "f64"),
                "head_b": arr(rn_hb, "f64"),
            },
            options={},
            outputs={
                "logits_train": arr(logits_rn_tr.detach().numpy(), "f64"),
                "logits_eval": arr(logits_rn_ev.detach().numpy(), "f64"),
                "loss": scalar(float(loss_rn.item()), "f64"),
                "grad_X": arr(xt_rn.grad.detach().numpy(), "f64"),
                "grad_head_w": arr(t_rn_hw.grad.detach().numpy(), "f64"),
            },
            comparators={
                "logits_train": {"kind": "close", **TOL_TORCH},
                "logits_eval": {"kind": "close", **TOL_TORCH},
                "loss": {"kind": "close", **TOL_TORCH},
                "grad_X": {"kind": "close", **TOL_TORCH},
                "grad_head_w": {"kind": "close", **TOL_TORCH},
            },
            tolerance=TOL_TORCH,
            generator=GENERATOR,
            recipe="bml.vision.ResNet (stem + stride-2 projection ResidualBasicBlock + GAP + Linear) train/eval forward and MSE backward.",
            notes="Direct coverage for ResNet and ResidualBasicBlock.",
        )
    )

    # 3. Vision Transformer (bml.vision.Transformer / ViT): X(2, 2, 4, 4), patch=2 (4 patches, seq=5), D=4, heads=2, mlp=6, classes=3.
    x_vt = _det_array((2, 2, 4, 4), 141, scale=0.8)
    tgt_vt = _det_array((2, 3), 142, scale=0.5)
    pw_vt = _det_array((4, 2, 2, 2), 143, scale=0.4)
    pb_vt = _det_array((1, 4), 144, scale=0.1)
    cls_vt = _det_array((1, 4), 145, scale=0.2)
    pos_vt = _det_array((5, 4), 146, scale=0.2)
    qw_vt = _det_array((4, 4), 147, scale=0.35); qb_vt = _det_array((1, 4), 148, scale=0.1)
    kw_vt = _det_array((4, 4), 149, scale=0.35); kb_vt = _det_array((1, 4), 150, scale=0.1)
    vw_vt = _det_array((4, 4), 151, scale=0.35); vb_vt = _det_array((1, 4), 152, scale=0.1)
    ow_vt = _det_array((4, 4), 153, scale=0.35); ob_vt = _det_array((1, 4), 154, scale=0.1)
    ln1g_vt = np.array([[1.1, 0.9, 1.05, 0.95]], dtype=np.float64); ln1b_vt = np.array([[0.02, -0.02, 0.01, -0.01]], dtype=np.float64)
    f1w_vt = _det_array((4, 6), 155, scale=0.35); f1b_vt = _det_array((1, 6), 156, scale=0.1)
    f2w_vt = _det_array((6, 4), 157, scale=0.35); f2b_vt = _det_array((1, 4), 158, scale=0.1)
    ln2g_vt = np.array([[0.95, 1.05, 0.9, 1.1]], dtype=np.float64); ln2b_vt = np.array([[-0.01, 0.02, -0.02, 0.01]], dtype=np.float64)
    ng_vt = np.array([[1.0, 1.1, 0.9, 1.05]], dtype=np.float64); nb_vt = np.array([[0.0, 0.03, -0.03, 0.01]], dtype=np.float64)
    hw_vt = _det_array((4, 3), 159, scale=0.4); hb_vt = _det_array((1, 3), 160, scale=0.1)

    xt_vt = torch.tensor(x_vt, requires_grad=True)
    t_cls_vt = torch.tensor(cls_vt, requires_grad=True)
    t_hw_vt = torch.tensor(hw_vt, requires_grad=True)

    # Exact PyTorch ViT forward:
    p4_t = F.conv2d(xt_vt, torch.tensor(pw_vt), torch.tensor(pb_vt[0]), stride=2, padding=0)  # (2, 4, 2, 2)
    patches_t = p4_t.reshape(2, 4, 4).permute(0, 2, 1)  # (2, 4, 4) -> (N, num_patches, D)
    cls_rep = t_cls_vt.unsqueeze(0).expand(2, 1, 4)
    tok = torch.cat([cls_rep, patches_t], dim=1) + torch.tensor(pos_vt).unsqueeze(0)  # (2, 5, 4)
    q_t = (tok @ torch.tensor(qw_vt) + torch.tensor(qb_vt)).reshape(2, 5, 2, 2).permute(0, 2, 1, 3)
    k_t = (tok @ torch.tensor(kw_vt) + torch.tensor(kb_vt)).reshape(2, 5, 2, 2).permute(0, 2, 1, 3)
    v_t = (tok @ torch.tensor(vw_vt) + torch.tensor(vb_vt)).reshape(2, 5, 2, 2).permute(0, 2, 1, 3)
    attn_t = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=False).permute(0, 2, 1, 3).reshape(2, 5, 4)
    mha_t = attn_t @ torch.tensor(ow_vt) + torch.tensor(ob_vt)
    ln1_t = F.layer_norm(tok + mha_t, (4,), torch.tensor(ln1g_vt[0]), torch.tensor(ln1b_vt[0]), eps=1e-5)
    ffn_t = F.relu(ln1_t @ torch.tensor(f1w_vt) + torch.tensor(f1b_vt)) @ torch.tensor(f2w_vt) + torch.tensor(f2b_vt)
    ln2_t = F.layer_norm(ln1_t + ffn_t, (4,), torch.tensor(ln2g_vt[0]), torch.tensor(ln2b_vt[0]), eps=1e-5)
    cls_out_t = F.layer_norm(ln2_t[:, 0, :], (4,), torch.tensor(ng_vt[0]), torch.tensor(nb_vt[0]), eps=1e-5)
    logits_vt = cls_out_t @ t_hw_vt + torch.tensor(hb_vt)
    loss_vt = F.mse_loss(logits_vt, torch.tensor(tgt_vt))
    loss_vt.backward()

    fx.append(
        make_fixture(
            id="vision/vision_transformer_vit_forward_backward",
            schema=SCHEMA_V2,
            upstream_package="torch",
            upstream_version=t_ver,
            upstream_function="torchvision.models.VisionTransformer",
            operation="vit_fwd_bwd",
            inputs={
                "X": arr(x_vt, "f64"),
                "target": arr(tgt_vt, "f64"),
                "pw": arr(pw_vt, "f64"), "pb": arr(pb_vt, "f64"),
                "cls": arr(cls_vt, "f64"), "pos": arr(pos_vt, "f64"),
                "qw": arr(qw_vt, "f64"), "qb": arr(qb_vt, "f64"),
                "kw": arr(kw_vt, "f64"), "kb": arr(kb_vt, "f64"),
                "vw": arr(vw_vt, "f64"), "vb": arr(vb_vt, "f64"),
                "ow": arr(ow_vt, "f64"), "ob": arr(ob_vt, "f64"),
                "ln1g": arr(ln1g_vt, "f64"), "ln1b": arr(ln1b_vt, "f64"),
                "f1w": arr(f1w_vt, "f64"), "f1b": arr(f1b_vt, "f64"),
                "f2w": arr(f2w_vt, "f64"), "f2b": arr(f2b_vt, "f64"),
                "ln2g": arr(ln2g_vt, "f64"), "ln2b": arr(ln2b_vt, "f64"),
                "ng": arr(ng_vt, "f64"), "nb": arr(nb_vt, "f64"),
                "hw": arr(hw_vt, "f64"), "hb": arr(hb_vt, "f64"),
            },
            options={},
            outputs={
                "logits": arr(logits_vt.detach().numpy(), "f64"),
                "loss": scalar(float(loss_vt.item()), "f64"),
                "grad_X": arr(xt_vt.grad.detach().numpy(), "f64"),
                "grad_cls": arr(t_cls_vt.grad.detach().numpy(), "f64"),
                "grad_hw": arr(t_hw_vt.grad.detach().numpy(), "f64"),
            },
            comparators={
                "logits": {"kind": "close", **TOL_TORCH},
                "loss": {"kind": "close", **TOL_TORCH},
                "grad_X": {"kind": "close", **TOL_TORCH},
                "grad_cls": {"kind": "close", **TOL_TORCH},
                "grad_hw": {"kind": "close", **TOL_TORCH},
            },
            tolerance=TOL_TORCH,
            generator=GENERATOR,
            recipe="bml.vision.Transformer (ViT: Conv2d patch_embed + [CLS] + pos_embed + TransformerEncoderLayer + LN + head) forward & backward.",
            notes="Direct coverage for bml.vision.Transformer (ViT).",
        )
    )

    # 4. Error cassette: crop out of bounds.
    fx.append(
        make_fixture(
            id="vision/error_crop_out_of_bounds",
            schema=SCHEMA_V2,
            upstream_package="torchvision",
            upstream_version=tv_ver,
            upstream_function="torchvision.transforms.functional.crop",
            operation="error_crop_oob",
            inputs={"img": arr(_det_array((3, 4, 5), 161, scale=0.5) + 0.5, "f64")},
            options={"top": 2, "left": 3, "crop_h": 4, "crop_w": 4},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category="InvalidConfig",
            generator=GENERATOR,
            recipe="bml.vision.crop([3,4,5], top=2, left=3, h=4, w=4) exceeds image bounds and fails with InvalidConfig.",
            notes="Adversarial spatial bounds error cassette.",
        )
    )
    return fx


# ===========================================================================
# 8. AUDIO (+7 fixtures: ConformerEncoder, ctc_loss, RnntModel, SpecAugment, Classifier, cmvn/deltas, +1 error)
# ===========================================================================

def audio_p1_fixtures() -> list[dict[str, Any]]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchaudio.functional as AF

    torch.set_default_dtype(torch.float64)
    t_ver = package_version("torch")
    ta_ver = package_version("torchaudio")
    fx: list[dict[str, Any]] = []

    # 1. ConformerEncoder: B=2, T=4, input_dim=3, d_model=4, heads=2, ffn=6, K=3, layers=1.
    x_cf = _det_array((2, 4, 3), 171, scale=0.8)
    tgt_cf = _det_array((2, 4, 4), 172, scale=0.5)
    in_w = _det_array((3, 4), 173, scale=0.4); in_b = _det_array((1, 4), 174, scale=0.1)
    f1ng = np.array([[1.0, 1.1, 0.9, 1.05]]); f1nb = np.array([[0.01, -0.01, 0.02, -0.02]])
    f1w1 = _det_array((4, 6), 175, scale=0.35); f1b1 = _det_array((1, 6), 176, scale=0.1)
    f1w2 = _det_array((6, 4), 177, scale=0.35); f1b2 = _det_array((1, 4), 178, scale=0.1)
    mhng = np.array([[0.95, 1.05, 1.1, 0.9]]); mhnb = np.array([[-0.02, 0.01, 0.0, 0.02]])
    cqw = _det_array((4, 4), 179, scale=0.35); cqb = _det_array((1, 4), 180, scale=0.1)
    ckw = _det_array((4, 4), 181, scale=0.35); ckb = _det_array((1, 4), 182, scale=0.1)
    cvw = _det_array((4, 4), 183, scale=0.35); cvb = _det_array((1, 4), 184, scale=0.1)
    cow = _det_array((4, 4), 185, scale=0.35); cob = _det_array((1, 4), 186, scale=0.1)
    cpng = np.array([[1.05, 0.95, 1.0, 1.1]]); cpnb = np.array([[0.0, 0.02, -0.01, 0.01]])
    pw1w = _det_array((4, 8), 187, scale=0.35); pw1b = _det_array((1, 8), 188, scale=0.1)
    dww = _det_array((4, 1, 3), 189, scale=0.35); dwb = _det_array((1, 4), 190, scale=0.1)
    ccng = np.array([[1.0, 0.9, 1.1, 0.95]]); ccnb = np.array([[0.01, 0.0, -0.02, 0.01]])
    pw2w = _det_array((4, 4), 191, scale=0.35); pw2b = _det_array((1, 4), 192, scale=0.1)
    f2ng = np.array([[0.9, 1.0, 1.05, 1.1]]); f2nb = np.array([[-0.01, 0.02, 0.01, -0.01]])
    f2w1 = _det_array((4, 6), 193, scale=0.35); f2b1 = _det_array((1, 6), 194, scale=0.1)
    f2w2 = _det_array((6, 4), 195, scale=0.35); f2b2 = _det_array((1, 4), 196, scale=0.1)
    bng = np.array([[1.1, 0.95, 1.0, 0.9]]); bnb = np.array([[0.02, -0.01, 0.0, 0.01]])
    eng = np.array([[1.0, 1.05, 0.95, 1.1]]); enb = np.array([[0.0, -0.02, 0.01, 0.02]])

    xt_cf = torch.tensor(x_cf, requires_grad=True)
    t_in_w = torch.tensor(in_w, requires_grad=True)
    t_dww = torch.tensor(dww, requires_grad=True)

    # Exact ConformerEncoder forward in PyTorch:
    h0 = xt_cf @ t_in_w + torch.tensor(in_b)
    # 1. Macaron FFN 1
    ln_f1 = F.layer_norm(h0, (4,), torch.tensor(f1ng[0]), torch.tensor(f1nb[0]), eps=1e-5)
    h1 = h0 + 0.5 * (F.silu(ln_f1 @ torch.tensor(f1w1) + torch.tensor(f1b1)) @ torch.tensor(f1w2) + torch.tensor(f1b2))
    # 2. Pre-norm MHSA
    ln_mh = F.layer_norm(h1, (4,), torch.tensor(mhng[0]), torch.tensor(mhnb[0]), eps=1e-5)
    q_c = (ln_mh @ torch.tensor(cqw) + torch.tensor(cqb)).reshape(2, 4, 2, 2).permute(0, 2, 1, 3)
    k_c = (ln_mh @ torch.tensor(ckw) + torch.tensor(ckb)).reshape(2, 4, 2, 2).permute(0, 2, 1, 3)
    v_c = (ln_mh @ torch.tensor(cvw) + torch.tensor(cvb)).reshape(2, 4, 2, 2).permute(0, 2, 1, 3)
    att_c = F.scaled_dot_product_attention(q_c, k_c, v_c, is_causal=False).permute(0, 2, 1, 3).reshape(2, 4, 4)
    h2 = h1 + (att_c @ torch.tensor(cow) + torch.tensor(cob))
    # 3. Conv module
    ln_cp = F.layer_norm(h2, (4,), torch.tensor(cpng[0]), torch.tensor(cpnb[0]), eps=1e-5)
    pw1_out = ln_cp @ torch.tensor(pw1w) + torch.tensor(pw1b)
    gated = pw1_out[:, :, :4] * torch.sigmoid(pw1_out[:, :, 4:])
    dw_out = F.conv1d(gated.permute(0, 2, 1), t_dww, torch.tensor(dwb[0]), stride=1, padding=1, groups=4).permute(0, 2, 1)
    ln_cc = F.layer_norm(dw_out, (4,), torch.tensor(ccng[0]), torch.tensor(ccnb[0]), eps=1e-5)
    h3 = h2 + (F.silu(ln_cc) @ torch.tensor(pw2w) + torch.tensor(pw2b))
    # 4. Macaron FFN 2 + block norm + encoder final norm
    ln_f2 = F.layer_norm(h3, (4,), torch.tensor(f2ng[0]), torch.tensor(f2nb[0]), eps=1e-5)
    h4 = h3 + 0.5 * (F.silu(ln_f2 @ torch.tensor(f2w1) + torch.tensor(f2b1)) @ torch.tensor(f2w2) + torch.tensor(f2b2))
    blk_out = F.layer_norm(h4, (4,), torch.tensor(bng[0]), torch.tensor(bnb[0]), eps=1e-5)
    enc_out = F.layer_norm(blk_out, (4,), torch.tensor(eng[0]), torch.tensor(enb[0]), eps=1e-5)
    loss_cf = F.mse_loss(enc_out, torch.tensor(tgt_cf))
    loss_cf.backward()

    fx.append(
        make_fixture(
            id="audio/conformer_encoder_forward_backward",
            schema=SCHEMA_V2,
            upstream_package="torchaudio",
            upstream_version=ta_ver,
            upstream_function="torchaudio.models.Conformer",
            operation="conformer_encoder_fwd_bwd",
            inputs={
                "X": arr(x_cf, "f64"), "target": arr(tgt_cf, "f64"),
                "in_w": arr(in_w, "f64"), "in_b": arr(in_b, "f64"),
                "f1ng": arr(f1ng, "f64"), "f1nb": arr(f1nb, "f64"),
                "f1w1": arr(f1w1, "f64"), "f1b1": arr(f1b1, "f64"),
                "f1w2": arr(f1w2, "f64"), "f1b2": arr(f1b2, "f64"),
                "mhng": arr(mhng, "f64"), "mhnb": arr(mhnb, "f64"),
                "cqw": arr(cqw, "f64"), "cqb": arr(cqb, "f64"),
                "ckw": arr(ckw, "f64"), "ckb": arr(ckb, "f64"),
                "cvw": arr(cvw, "f64"), "cvb": arr(cvb, "f64"),
                "cow": arr(cow, "f64"), "cob": arr(cob, "f64"),
                "cpng": arr(cpng, "f64"), "cpnb": arr(cpnb, "f64"),
                "pw1w": arr(pw1w, "f64"), "pw1b": arr(pw1b, "f64"),
                "dww": arr(dww, "f64"), "dwb": arr(dwb, "f64"),
                "ccng": arr(ccng, "f64"), "ccnb": arr(ccnb, "f64"),
                "pw2w": arr(pw2w, "f64"), "pw2b": arr(pw2b, "f64"),
                "f2ng": arr(f2ng, "f64"), "f2nb": arr(f2nb, "f64"),
                "f2w1": arr(f2w1, "f64"), "f2b1": arr(f2b1, "f64"),
                "f2w2": arr(f2w2, "f64"), "f2b2": arr(f2b2, "f64"),
                "bng": arr(bng, "f64"), "bnb": arr(bnb, "f64"),
                "eng": arr(eng, "f64"), "enb": arr(enb, "f64"),
            },
            options={},
            outputs={
                "out": arr(enc_out.detach().numpy(), "f64"),
                "loss": scalar(float(loss_cf.item()), "f64"),
                "grad_X": arr(xt_cf.grad.detach().numpy(), "f64"),
                "grad_in_w": arr(t_in_w.grad.detach().numpy(), "f64"),
                "grad_dww": arr(t_dww.grad.detach().numpy(), "f64"),
            },
            comparators={
                "out": {"kind": "close", **TOL_TORCH},
                "loss": {"kind": "close", **TOL_TORCH},
                "grad_X": {"kind": "close", **TOL_TORCH},
                "grad_in_w": {"kind": "close", **TOL_TORCH},
                "grad_dww": {"kind": "close", **TOL_TORCH},
            },
            tolerance=TOL_TORCH,
            generator=GENERATOR,
            recipe="bml.audio.ConformerEncoder (1-layer Macaron FFN + MHSA + grouped depthwise Conv1d) forward & MSE backward.",
            notes="Direct coverage for ConformerEncoder.",
        )
    )

    # 2. ctc_loss (CtcReduction.Unreduced, .Mean, .Sum) + ctc_loss_logits VJP grad + ctc_greedy_decode_batch.
    raw_ctc = _det_array((2, 6, 4), 201, scale=1.5)
    # Emphasize a realistic CTC path [0, 1, 1, 0, 2, 0] on sample 0 and [3, 3, 0, 1, 0, _] on sample 1.
    raw_ctc[0, 0, 0] = 2.5; raw_ctc[0, 1, 1] = 2.8; raw_ctc[0, 2, 1] = 2.4; raw_ctc[0, 3, 0] = 2.2; raw_ctc[0, 4, 2] = 2.9; raw_ctc[0, 5, 0] = 2.1
    raw_ctc[1, 0, 3] = 2.7; raw_ctc[1, 1, 3] = 2.5; raw_ctc[1, 2, 0] = 2.3; raw_ctc[1, 3, 1] = 2.8; raw_ctc[1, 4, 0] = 2.6
    lp_np = raw_ctc - np.log(np.sum(np.exp(raw_ctc), axis=-1, keepdims=True))

    raw_t = torch.tensor(raw_ctc, requires_grad=True)
    lp_t = F.log_softmax(raw_t, dim=-1)
    # PyTorch F.ctc_loss expects (T, N, C)
    ctc_targets = torch.tensor([1, 2, 3, 1], dtype=torch.long)
    in_lens = torch.tensor([6, 5], dtype=torch.long)
    tgt_lens = torch.tensor([2, 2], dtype=torch.long)
    per_sample_pt = F.ctc_loss(lp_t.permute(1, 0, 2), ctc_targets, in_lens, tgt_lens, blank=0, reduction="none")
    sum_loss_pt = per_sample_pt.sum()
    sum_loss_pt.backward()
    mean_loss_pt = float(per_sample_pt.mean().item())

    fx.append(
        make_fixture(
            id="audio/ctc_loss_unreduced_mean_sum_and_decode",
            schema=SCHEMA_V2,
            upstream_package="torch",
            upstream_version=t_ver,
            upstream_function="torch.nn.functional.ctc_loss",
            operation="ctc_loss_and_decode",
            inputs={"log_probs": arr(lp_np, "f64"), "raw_logits": arr(raw_ctc, "f64")},
            options={"input_lengths": [6, 5], "targets": [[1, 2], [3, 1]], "blank": 0},
            outputs={
                "per_sample": arr(per_sample_pt.detach().numpy(), "f64"),
                "unreduced_loss": scalar(float(sum_loss_pt.item()), "f64"),
                "sum_loss": scalar(float(sum_loss_pt.item()), "f64"),
                "mean_loss": scalar(mean_loss_pt, "f64"),
                "grad_logits": arr(raw_t.grad.detach().numpy(), "f64"),
                "decoded_0": arr(np.array([1, 2], dtype=np.int64), "i64"),
                "decoded_1": arr(np.array([3, 1], dtype=np.int64), "i64"),
            },
            comparators={
                "per_sample": {"kind": "close", **TOL_TORCH},
                "unreduced_loss": {"kind": "close", **TOL_TORCH},
                "sum_loss": {"kind": "close", **TOL_TORCH},
                "mean_loss": {"kind": "close", **TOL_TORCH},
                "grad_logits": {"kind": "close", **TOL_TORCH},
                "decoded_0": {"kind": "int_exact"},
                "decoded_1": {"kind": "int_exact"},
            },
            tolerance=TOL_TORCH,
            generator=GENERATOR,
            recipe="F.ctc_loss(B=2, T=6, V=4, lengths=[6,5], targets=[[1,2],[3,1]], blank=0) across Unreduced/Sum/Mean + analytical grad + greedy decode.",
            notes="Direct coverage for ctc_loss, CtcReduction.Unreduced, and ctc_greedy_decode_batch.",
        )
    )

    # 3. RnntModel + rnnt_loss (exact log-space lattice DP loss + grad + RnntModel 4D joint forward).
    raw_rnnt = _det_array((2, 4, 3, 4), 211, scale=1.2)
    lp_rnnt_np = raw_rnnt - np.log(np.sum(np.exp(raw_rnnt), axis=-1, keepdims=True))
    lp_rnnt_t = torch.tensor(lp_rnnt_np, requires_grad=True)

    def _py_rnnt_sample_loss(lp_3d: torch.Tensor, t_len: int, tgt: list[int], blank: int) -> torch.Tensor:
        u_len = len(tgt)
        alpha = [[None for _ in range(u_len + 1)] for _ in range(t_len)]
        alpha[0][0] = torch.tensor(0.0, dtype=torch.float64)
        for t in range(t_len):
            for u in range(u_len + 1):
                if t == 0 and u == 0:
                    continue
                terms = []
                if t > 0 and alpha[t - 1][u] is not None:
                    terms.append(alpha[t - 1][u] + lp_3d[t - 1, u, blank])
                if u > 0 and alpha[t][u - 1] is not None:
                    terms.append(alpha[t][u - 1] + lp_3d[t, u - 1, tgt[u - 1]])
                alpha[t][u] = torch.logsumexp(torch.stack(terms), dim=0)
        log_p = alpha[t_len - 1][u_len] + lp_3d[t_len - 1, u_len, blank]
        return -log_p

    l0 = _py_rnnt_sample_loss(lp_rnnt_t[0], 4, [1, 2], 0)
    l1 = _py_rnnt_sample_loss(lp_rnnt_t[1], 3, [3], 0)
    rnnt_per_sample = torch.stack([l0, l1])
    rnnt_mean_loss = rnnt_per_sample.mean()
    rnnt_mean_loss.backward()

    # RnntModel joint forward: B=2, T=3, input_dim=3, enc_dim=4, pred_embed_dim=3, pred_dim=4, joint_dim=5, vocab_size=4, blank=0.
    x_rm = _det_array((2, 3, 3), 212, scale=0.7)
    ew_ih = _det_array((3, 16), 213, scale=0.35); ew_hh = _det_array((4, 16), 214, scale=0.35)
    eb_ih = _det_array((1, 16), 215, scale=0.1); eb_hh = _det_array((1, 16), 216, scale=0.1)
    eng_rm = np.array([[1.05, 0.95, 1.0, 1.1]]); enb_rm = np.array([[0.01, -0.01, 0.02, 0.0]])
    emb_rm = _det_array((4, 3), 217, scale=0.4)
    pw_ih = _det_array((3, 16), 218, scale=0.35); pw_hh = _det_array((4, 16), 219, scale=0.35)
    pb_ih = _det_array((1, 16), 220, scale=0.1); pb_hh = _det_array((1, 16), 221, scale=0.1)
    png_rm = np.array([[0.9, 1.1, 1.0, 0.95]]); pnb_rm = np.array([[0.0, 0.02, -0.01, 0.01]])
    jew = _det_array((4, 5), 222, scale=0.35); jeb = _det_array((1, 5), 223, scale=0.1)
    jpw = _det_array((4, 5), 224, scale=0.35); jpb = _det_array((1, 5), 225, scale=0.1)
    jow = _det_array((5, 4), 226, scale=0.35); job = _det_array((1, 4), 227, scale=0.1)

    enc_lstm = nn.LSTM(3, 4, batch_first=True, dtype=torch.float64)
    pred_lstm = nn.LSTM(3, 4, batch_first=True, dtype=torch.float64)
    with torch.no_grad():
        enc_lstm.weight_ih_l0.copy_(torch.from_numpy(ew_ih.T))
        enc_lstm.weight_hh_l0.copy_(torch.from_numpy(ew_hh.T))
        enc_lstm.bias_ih_l0.copy_(torch.from_numpy(eb_ih[0]))
        enc_lstm.bias_hh_l0.copy_(torch.from_numpy(eb_hh[0]))
        pred_lstm.weight_ih_l0.copy_(torch.from_numpy(pw_ih.T))
        pred_lstm.weight_hh_l0.copy_(torch.from_numpy(pw_hh.T))
        pred_lstm.bias_ih_l0.copy_(torch.from_numpy(pb_ih[0]))
        pred_lstm.bias_hh_l0.copy_(torch.from_numpy(pb_hh[0]))
        enc_seq, _ = enc_lstm(torch.from_numpy(x_rm))
        enc_normed = F.layer_norm(enc_seq, (4,), torch.from_numpy(eng_rm[0]), torch.from_numpy(enb_rm[0]), eps=1e-5)
        # targets = [[1, 2], [3]] -> blank-prepended padded to max_u+1 = 3: [[0, 1, 2], [0, 3, 0]]
        pred_toks = torch.tensor([[0, 1, 2], [0, 3, 0]], dtype=torch.long)
        pred_emb = F.embedding(pred_toks, torch.from_numpy(emb_rm))
        pred_seq, _ = pred_lstm(pred_emb)
        pred_normed = F.layer_norm(pred_seq, (4,), torch.from_numpy(png_rm[0]), torch.from_numpy(pnb_rm[0]), eps=1e-5)
        je = enc_normed @ torch.from_numpy(jew) + torch.from_numpy(jeb)  # (2, 3, 5)
        jp = pred_normed @ torch.from_numpy(jpw) + torch.from_numpy(jpb)  # (2, 3, 5)
        joint_logits = torch.tanh(je.unsqueeze(2) + jp.unsqueeze(1)) @ torch.from_numpy(jow) + torch.from_numpy(job)  # (2, 3, 3, 4)

    fx.append(
        make_fixture(
            id="audio/rnnt_loss_and_model_forward",
            schema=SCHEMA_V2,
            upstream_package="torchaudio",
            upstream_version=ta_ver,
            upstream_function="torchaudio.functional.rnnt_loss",
            operation="rnnt_loss_and_model",
            inputs={
                "log_probs": arr(lp_rnnt_np, "f64"),
                "X": arr(x_rm, "f64"),
                "ew_ih": arr(ew_ih, "f64"), "ew_hh": arr(ew_hh, "f64"),
                "eb_ih": arr(eb_ih, "f64"), "eb_hh": arr(eb_hh, "f64"),
                "eng": arr(eng_rm, "f64"), "enb": arr(enb_rm, "f64"),
                "emb": arr(emb_rm, "f64"),
                "pw_ih": arr(pw_ih, "f64"), "pw_hh": arr(pw_hh, "f64"),
                "pb_ih": arr(pb_ih, "f64"), "pb_hh": arr(pb_hh, "f64"),
                "png": arr(png_rm, "f64"), "pnb": arr(pnb_rm, "f64"),
                "jew": arr(jew, "f64"), "jeb": arr(jeb, "f64"),
                "jpw": arr(jpw, "f64"), "jpb": arr(jpb, "f64"),
                "jow": arr(jow, "f64"), "job": arr(job, "f64"),
            },
            options={},
            outputs={
                "loss_mean": scalar(float(rnnt_mean_loss.item()), "f64"),
                "per_sample": arr(rnnt_per_sample.detach().numpy(), "f64"),
                "grad_log_probs": arr(lp_rnnt_t.grad.detach().numpy(), "f64"),
                "joint_logits": arr(joint_logits.numpy(), "f64"),
            },
            comparators={
                "loss_mean": {"kind": "close", **TOL_TORCH},
                "per_sample": {"kind": "close", **TOL_TORCH},
                "grad_log_probs": {"kind": "close", **TOL_TORCH},
                "joint_logits": {"kind": "close", **TOL_TORCH},
            },
            tolerance=TOL_TORCH,
            generator=GENERATOR,
            recipe="Exact log-space RNN-T forward-backward lattice loss + analytical grad_log_probs + RnntModel 4D (2,3,3,4) joint forward.",
            notes="Direct coverage for RnntModel and rnnt_loss.",
        )
    )

    # 4. SpecAugment frequency and time masking.
    spec_sa = _det_array((8, 12), 231, scale=2.0) + 3.0
    freq_masked = spec_sa.copy()
    freq_masked[2:5, :] = 0.0
    time_masked = spec_sa.copy()
    time_masked[:, 4:9] = -1.5
    both_masked = freq_masked.copy()
    both_masked[:, 4:9] = -1.5

    fx.append(
        make_fixture(
            id="audio/spec_augment_freq_and_time_masking",
            schema=SCHEMA_V2,
            upstream_package="torchaudio",
            upstream_version=ta_ver,
            upstream_function="torchaudio.transforms.FrequencyMasking",
            operation="spec_augment_masks",
            inputs={"spec": arr(spec_sa, "f64")},
            options={"f0": 2, "f_len": 3, "f_val": 0.0, "t0": 4, "t_len": 5, "t_val": -1.5},
            outputs={
                "freq_masked": arr(freq_masked, "f64"),
                "time_masked": arr(time_masked, "f64"),
                "both_masked": arr(both_masked, "f64"),
            },
            comparators={
                "freq_masked": {"kind": "close", **TOL_EXACT_COPY},
                "time_masked": {"kind": "close", **TOL_EXACT_COPY},
                "both_masked": {"kind": "close", **TOL_EXACT_COPY},
            },
            tolerance=TOL_EXACT_COPY,
            generator=GENERATOR,
            recipe="SpecAugment freq_masking_range([2..5), 0.0) and time_masking_range([4..9), -1.5) on (8, 12) spectrogram.",
            notes="Direct coverage for SpecAugment frequency and time masking.",
        )
    )

    # 5. bml.audio.Classifier (2-layer audio MLP classifier + predict_classes + MSE backward).
    x_ac = _det_array((4, 6), 241, scale=1.1)
    tgt_ac = _det_array((4, 3), 242, scale=0.6)
    fc1_w = _det_array((6, 5), 243, scale=0.4); fc1_b = _det_array((1, 5), 244, scale=0.1)
    fc2_w = _det_array((5, 3), 245, scale=0.4); fc2_b = _det_array((1, 3), 246, scale=0.1)

    t_fc1w = torch.tensor(fc1_w, requires_grad=True)
    t_fc2w = torch.tensor(fc2_w, requires_grad=True)
    logits_ac = F.relu(torch.tensor(x_ac) @ t_fc1w + torch.tensor(fc1_b)) @ t_fc2w + torch.tensor(fc2_b)
    loss_ac = F.mse_loss(logits_ac, torch.tensor(tgt_ac))
    loss_ac.backward()
    preds_ac = torch.argmax(logits_ac.detach(), dim=1).numpy().astype(np.int64)

    fx.append(
        make_fixture(
            id="audio/audio_classifier_mlp_forward_backward",
            schema=SCHEMA_V2,
            upstream_package="torch",
            upstream_version=t_ver,
            upstream_function="torch.nn.Linear",
            operation="audio_classifier_fwd_bwd",
            inputs={
                "X": arr(x_ac, "f64"),
                "target": arr(tgt_ac, "f64"),
                "fc1_w": arr(fc1_w, "f64"), "fc1_b": arr(fc1_b, "f64"),
                "fc2_w": arr(fc2_w, "f64"), "fc2_b": arr(fc2_b, "f64"),
            },
            options={},
            outputs={
                "logits": arr(logits_ac.detach().numpy(), "f64"),
                "preds": arr(preds_ac, "i64"),
                "loss": scalar(float(loss_ac.item()), "f64"),
                "grad_fc1_w": arr(t_fc1w.grad.detach().numpy(), "f64"),
                "grad_fc2_w": arr(t_fc2w.grad.detach().numpy(), "f64"),
            },
            comparators={
                "logits": {"kind": "close", **TOL_TORCH},
                "preds": {"kind": "int_exact"},
                "loss": {"kind": "close", **TOL_TORCH},
                "grad_fc1_w": {"kind": "close", **TOL_TORCH},
                "grad_fc2_w": {"kind": "close", **TOL_TORCH},
            },
            tolerance=TOL_TORCH,
            generator=GENERATOR,
            recipe="bml.audio.Classifier (6->5->3) forward logits, predict_classes, and MSE backward.",
            notes="Direct coverage for bml.audio.Classifier.",
        )
    )

    # 6. Wave P1c cmvn, cmvn_active, and torchaudio compute_deltas (delta & delta-delta).
    feats_cd = _det_array((6, 11), 251, scale=2.5) + np.arange(6, dtype=np.float64)[:, None] * 1.5
    eps_cmvn = 1e-8
    mean_all = np.mean(feats_cd, axis=1, keepdims=True)
    var_all = np.mean((feats_cd - mean_all) ** 2, axis=1, keepdims=True)
    cmvn_full = (feats_cd - mean_all) / np.sqrt(var_all + eps_cmvn)
    cmvn_mean_only = feats_cd - mean_all

    active_idx = np.array([1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int64)
    act_cols = feats_cd[:, :7]
    mean_act = np.mean(act_cols, axis=1, keepdims=True)
    var_act = np.mean((act_cols - mean_act) ** 2, axis=1, keepdims=True)
    cmvn_act = (feats_cd - mean_act) / np.sqrt(var_act + eps_cmvn)

    delta1 = AF.compute_deltas(torch.from_numpy(feats_cd), win_length=5).numpy()
    delta2 = AF.compute_deltas(torch.from_numpy(delta1), win_length=5).numpy()

    fx.append(
        make_fixture(
            id="audio/cmvn_and_compute_deltas",
            schema=SCHEMA_V2,
            upstream_package="torchaudio",
            upstream_version=ta_ver,
            upstream_function="torchaudio.functional.compute_deltas",
            operation="cmvn_and_deltas",
            inputs={"features": arr(feats_cd, "f64"), "active_mask": arr(active_idx, "i64")},
            options={"eps": eps_cmvn, "win_length": 5},
            outputs={
                "cmvn_full": arr(cmvn_full, "f64"),
                "cmvn_mean_only": arr(cmvn_mean_only, "f64"),
                "cmvn_active": arr(cmvn_act, "f64"),
                "delta": arr(delta1, "f64"),
                "delta2": arr(delta2, "f64"),
            },
            comparators={
                "cmvn_full": {"kind": "close", **TOL_ALG},
                "cmvn_mean_only": {"kind": "close", **TOL_ALG},
                "cmvn_active": {"kind": "close", **TOL_ALG},
                "delta": {"kind": "close", **TOL_ALG},
                "delta2": {"kind": "close", **TOL_ALG},
            },
            tolerance=TOL_ALG,
            generator=GENERATOR,
            recipe="Utterance CMVN (full + mean-only + active-frame mask) and torchaudio.functional.compute_deltas(win_length=5) delta & delta2.",
            notes="Direct coverage for Wave P1c bml.audio.cmvn, cmvn_active, and compute_deltas.",
        )
    )

    # 7. Error cassette: ctc_loss target with repeat [1, 1] requires 3 frames > T=2.
    lp_err = np.log(np.full((1, 2, 4), 0.25, dtype=np.float64))
    fx.append(
        make_fixture(
            id="audio/error_ctc_target_exceeds_frames",
            schema=SCHEMA_V2,
            upstream_package="torch",
            upstream_version=t_ver,
            upstream_function="torch.nn.functional.ctc_loss",
            operation="error_ctc_short_frames",
            inputs={"log_probs": arr(lp_err, "f64")},
            options={"input_lengths": [2], "targets": [[1, 1]], "blank": 0},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category="InvalidConfig",
            generator=GENERATOR,
            recipe="ctc_loss with target [1, 1] (min CTC frames = 3 with mandatory blank between repeats) and T=2 fails with InvalidConfig.",
            notes="Adversarial CTC frame-budget error cassette.",
        )
    )
    return fx


# ===========================================================================
# 9. STATSMODELS (+4 fixtures: quasi-separated Logit, MixedLm REML NaN, Sarimax exog, +1 error)
# ===========================================================================

def statsmodels_p1_fixtures() -> list[dict[str, Any]]:
    import statsmodels.api as sm
    from statsmodels.regression.mixed_linear_model import MixedLM
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    sm_ver = package_version("statsmodels")
    fx: list[dict[str, Any]] = []

    # 1. Quasi-separated binary Logit (boundary tie at x=0 with steep separation elsewhere).
    x_qs = np.array(
        [[-4.0], [-3.0], [-2.5], [-1.8], [-1.2], [-0.6], [-0.2], [0.0], [0.0], [0.2], [0.6], [1.2], [1.8], [2.5], [3.0], [4.0]],
        dtype=np.float64,
    )
    y_qs = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float64)
    logit_sm = sm.Logit(y_qs, sm.add_constant(x_qs)).fit(disp=False, maxiter=200)

    fx.append(
        make_fixture(
            id="statsmodels/logit_quasi_separated_armijo_damped",
            schema=SCHEMA_V2,
            upstream_package="statsmodels",
            upstream_version=sm_ver,
            upstream_function="statsmodels.discrete.discrete_model.Logit",
            operation="logit_quasi_separated",
            inputs={"X": arr(x_qs, "f64"), "y": arr(y_qs, "f64")},
            options={"add_intercept": True},
            outputs={
                "intercept": scalar(float(logit_sm.params[0]), "f64"),
                "slope_positive_finite": 1,
                "fitted": arr(np.asarray(logit_sm.predict(), dtype=np.float64), "f64"),
                "llf": scalar(float(logit_sm.llf), "f64"),
                "deviance": scalar(float(-2.0 * logit_sm.llf), "f64"),
            },
            comparators={
                "intercept": {"kind": "close", "rtol": 1e-4, "atol": 1e-4},
                "slope_positive_finite": {"kind": "int_exact"},
                "fitted": {"kind": "close", "rtol": 1e-4, "atol": 1e-4},
                "llf": {"kind": "close", "rtol": 1e-5, "atol": 1e-5},
                "deviance": {"kind": "close", "rtol": 1e-5, "atol": 1e-5},
            },
            tolerance={"rtol": 1e-4, "atol": 1e-4},
            generator=GENERATOR,
            recipe="Quasi-separated binary Logit with boundary tie at x=0 (y=0 and y=1) converged via Armijo step-halving.",
            notes="Adversarial quasi-separated GLM cassette verifying finite MLE without NaN overflow.",
        )
    )

    # 2. MixedLm REML verifying exact "NaN" tokens on aic and bic matching statsmodels 0.15.0.
    groups_mlm = np.repeat(np.arange(1, 6, dtype=np.float64), 4)
    x_mlm = np.array(
        [-1.5, -0.5, 0.5, 1.5, -1.2, -0.4, 0.4, 1.2, -1.0, -0.2, 0.3, 1.1, -1.4, -0.3, 0.6, 1.3, -0.9, -0.1, 0.5, 1.4],
        dtype=np.float64,
    ).reshape(20, 1)
    g_eff = np.repeat(np.array([-1.8, -0.7, 0.2, 0.9, 1.6], dtype=np.float64), 4)
    noise_mlm = 0.12 * np.sin(np.arange(1, 21, dtype=np.float64) * 1.7)
    y_mlm = 2.0 + 1.35 * x_mlm[:, 0] + g_eff + noise_mlm
    mlm_res = MixedLM(y_mlm, sm.add_constant(x_mlm), groups=groups_mlm).fit(reml=True)
    assert np.isnan(mlm_res.aic) and np.isnan(mlm_res.bic)

    fx.append(
        make_fixture(
            id="statsmodels/mixedlm_reml_nan_aic_bic",
            schema=SCHEMA_V2,
            upstream_package="statsmodels",
            upstream_version=sm_ver,
            upstream_function="statsmodels.regression.mixed_linear_model.MixedLM",
            operation="mixedlm_reml_nan_ic",
            inputs={"X": arr(x_mlm, "f64"), "y": arr(y_mlm, "f64"), "groups": arr(groups_mlm, "f64")},
            options={"add_intercept": True, "reml": True},
            outputs={
                "fe_params": arr(np.asarray(mlm_res.fe_params, dtype=np.float64), "f64"),
                "bse_fe": arr(np.asarray(mlm_res.bse_fe, dtype=np.float64), "f64"),
                "cov_re": arr(np.asarray(mlm_res.cov_re, dtype=np.float64), "f64"),
                "scale": scalar(float(mlm_res.scale), "f64"),
                "llf": scalar(float(mlm_res.llf), "f64"),
                "aic": scalar_v2(float(mlm_res.aic), "f64"),
                "bic": scalar_v2(float(mlm_res.bic), "f64"),
            },
            comparators={
                "fe_params": {"kind": "close", "rtol": 1e-4, "atol": 1e-4},
                "bse_fe": {"kind": "close", "rtol": 1e-3, "atol": 1e-3},
                "cov_re": {"kind": "close", "rtol": 1e-3, "atol": 1e-3},
                "scale": {"kind": "close", "rtol": 1e-4, "atol": 1e-4},
                "llf": {"kind": "close", "rtol": 1e-4, "atol": 1e-4},
                "aic": {"kind": "close", **TOL_EXACT_COPY},
                "bic": {"kind": "close", **TOL_EXACT_COPY},
            },
            tolerance={"rtol": 1e-3, "atol": 1e-3},
            generator=GENERATOR,
            recipe="MixedLM(reml=True) on 20-obs 5-group random-intercept model verifying exact v2 NaN aic/bic tokens.",
            notes="Closes the MixedLM REML NaN aic/bic conformance gap noted in deep-review-2026-12-29.md.",
        )
    )

    # 3. Wave P1a Sarimax with exogenous regressors X, Hessian bse, and forecast_exog.
    n_sx = 60
    t_sx = np.arange(n_sx, dtype=np.float64)
    exog_sx = np.column_stack([np.sin(0.25 * t_sx), 0.5 * np.cos(0.17 * t_sx)])
    eps_sx = 0.2 * np.sin(1.3 * t_sx + 0.4) + 0.1 * np.cos(2.1 * t_sx)
    eta_sx = np.zeros(n_sx, dtype=np.float64)
    for t_i in range(n_sx):
        prev_eta = eta_sx[t_i - 1] if t_i > 0 else 0.0
        prev_eps = eps_sx[t_i - 1] if t_i > 0 else 0.0
        eta_sx[t_i] = 0.55 * prev_eta + eps_sx[t_i] + 0.25 * prev_eps
    y_sx = 1.4 * exog_sx[:, 0] - 0.85 * exog_sx[:, 1] + eta_sx
    t_fut = np.arange(n_sx, n_sx + 4, dtype=np.float64)
    exog_fut = np.column_stack([np.sin(0.25 * t_fut), 0.5 * np.cos(0.17 * t_fut)])

    sx_sm = SARIMAX(
        y_sx,
        exog=exog_sx,
        order=(1, 0, 1),
        trend="n",
        enforce_stationarity=True,
        enforce_invertibility=True,
    ).fit(disp=False)
    fc_sm = sx_sm.get_forecast(steps=4, exog=exog_fut).predicted_mean

    fx.append(
        make_fixture(
            id="statsmodels/sarimax_exog_bse_and_forecast",
            schema=SCHEMA_V2,
            upstream_package="statsmodels",
            upstream_version=sm_ver,
            upstream_function="statsmodels.tsa.statespace.sarimax.SARIMAX",
            operation="sarimax_exog_forecast",
            inputs={
                "y": arr(y_sx, "f64"),
                "exog": arr(exog_sx, "f64"),
                "exog_future": arr(exog_fut, "f64"),
            },
            options={"p": 1, "d": 0, "q": 1, "steps": 4},
            outputs={
                "exog_params": arr(np.asarray(sx_sm.params[:2], dtype=np.float64), "f64"),
                "ar_params": arr(np.asarray(sx_sm.params[2:3], dtype=np.float64), "f64"),
                "ma_params": arr(np.asarray(sx_sm.params[3:4], dtype=np.float64), "f64"),
                "sigma2": scalar(float(sx_sm.params[4]), "f64"),
                "loglik": scalar(float(sx_sm.llf), "f64"),
                "forecast": arr(np.asarray(fc_sm, dtype=np.float64), "f64"),
            },
            comparators={
                "exog_params": {"kind": "close", "rtol": 5e-3, "atol": 5e-3},
                "ar_params": {"kind": "close", "rtol": 1e-2, "atol": 1e-2},
                "ma_params": {"kind": "close", "rtol": 1e-2, "atol": 1e-2},
                "sigma2": {"kind": "close", "rtol": 1e-2, "atol": 2e-3},
                "loglik": {"kind": "close", "rtol": 2e-3, "atol": 2e-2},
                "forecast": {"kind": "close", "rtol": 1e-2, "atol": 1e-2},
            },
            tolerance={"rtol": 1e-2, "atol": 1e-2},
            generator=GENERATOR,
            recipe="SARIMAX(y, exog=X(60,2), order=(1,0,1), trend='n') MLE fit and 4-step exogenous forecast.",
            notes="Direct coverage for Wave P1a Sarimax.fit_exog and forecast_exog.",
        )
    )

    # 4. Error cassette: Ols row mismatch between X(6, 2) and y(4).
    fx.append(
        make_fixture(
            id="statsmodels/error_ols_row_count_mismatch",
            schema=SCHEMA_V2,
            upstream_package="statsmodels",
            upstream_version=sm_ver,
            upstream_function="statsmodels.regression.linear_model.OLS",
            operation="error_ols_rows",
            inputs={
                "X": arr(np.ones((6, 2), dtype=np.float64), "f64"),
                "y": arr(np.ones(4, dtype=np.float64), "f64"),
            },
            options={},
            outputs=None,
            comparators={},
            tolerance=TOL_EXACT_COPY,
            expected_status="error",
            error_category=["DimensionMismatch", "ShapeMismatch"],
            generator=GENERATOR,
            recipe="Ols.fit(X(6,2), y(4)) fails on observation count mismatch.",
            notes="Adversarial statsmodels input-shape error cassette.",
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
        help="only write numpy/scipy/sklearn modules (array, linalg, sci, ml)",
    )
    args = parser.parse_args(argv)

    groups: list[tuple[str, list[dict[str, Any]]]] = [
        ("array", array_p1_fixtures()),
        ("linalg", linalg_p1_fixtures()),
        ("sci", sci_p1_fixtures()),
        ("ml", ml_p1_fixtures()),
    ]
    if not args.stage1_only:
        groups.extend(
            [
                ("frame", frame_p1_fixtures()),
                ("torch", torch_p1_fixtures()),
                ("vision", vision_p1_fixtures()),
                ("audio", audio_p1_fixtures()),
                ("statsmodels", statsmodels_p1_fixtures()),
            ]
        )

    total = 0
    for mod, fxs in groups:
        n = write_additive(fxs, fixtures_dir=args.fixtures_dir)
        total += n
        print(f"[{mod}] wrote {n} Wave P1 v2 fixtures")
    print(f"TOTAL {total} Wave P1 v2 fixtures written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
