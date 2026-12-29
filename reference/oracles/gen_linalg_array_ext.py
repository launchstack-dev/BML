#!/usr/bin/env python3
"""Generate extended linalg (sqrtm, logm, solve_sylvester) and array (ComplexNdArray) fixtures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import linalg as splinalg

from common import (
    FIXTURES_DIR,
    TOL_F64,
    arr,
    make_fixture,
    package_version,
    scalar,
)

GENERATOR = "reference/oracles/gen_linalg_array_ext.py"
TOL_ALG = {"rtol": 1e-9, "atol": 1e-10}


def linalg_ext_fixtures() -> list[dict[str, Any]]:
    sp_ver = package_version("scipy")
    fx: list[dict[str, Any]] = []

    # 1. linalg/sqrtm_and_logm_4x4
    a_spd = np.array(
        [
            [4.5, 1.0, -0.5, 0.25],
            [1.0, 3.5, 0.75, -0.5],
            [-0.5, 0.75, 3.0, 0.5],
            [0.25, -0.5, 0.5, 5.0],
        ],
        dtype=np.float64,
    )
    # Unimodular similarity P = L @ U with det(P) = 1 for exact integer inverse
    l_uni = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [-1.0, 1.0, 1.0, 0.0],
            [0.0, -1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    u_uni = np.array(
        [
            [1.0, 1.0, -1.0, 0.0],
            [0.0, 1.0, 1.0, -1.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    p_sim = l_uni @ u_uni
    pinv_sim = np.rint(np.linalg.inv(p_sim))
    blk = np.array(
        [
            [1.5, -1.2, 0.0, 0.0],
            [1.2, 1.5, 0.0, 0.0],
            [0.0, 0.0, 2.5, 0.8],
            [0.0, 0.0, 0.0, 4.0],
        ],
        dtype=np.float64,
    )
    a_nonsym = p_sim @ blk @ pinv_sim

    s_spd = splinalg.sqrtm(a_spd)
    l_spd = splinalg.logm(a_spd)
    s_ns = splinalg.sqrtm(a_nonsym)
    l_ns = splinalg.logm(a_nonsym)
    for label, mat in (("s_spd", s_spd), ("l_spd", l_spd), ("s_ns", s_ns), ("l_ns", l_ns)):
        if np.max(np.abs(np.imag(mat))) > 1e-12:
            raise AssertionError(f"{label} unexpectedly has non-zero imaginary part")
    s_spd_r = np.real(s_spd)
    l_spd_r = np.real(l_spd)
    s_ns_r = np.real(s_ns)
    l_ns_r = np.real(l_ns)
    assert np.max(np.abs(s_spd_r @ s_spd_r - a_spd)) < 1e-12
    assert np.max(np.abs(splinalg.expm(l_spd_r) - a_spd)) < 1e-12
    assert np.max(np.abs(s_ns_r @ s_ns_r - a_nonsym)) < 1e-11
    assert np.max(np.abs(splinalg.expm(l_ns_r) - a_nonsym)) < 1e-11

    out_matfun = {
        "sqrtm_spd": arr(s_spd_r, "f64"),
        "logm_spd": arr(l_spd_r, "f64"),
        "sqrtm_nonsym": arr(s_ns_r, "f64"),
        "logm_nonsym": arr(l_ns_r, "f64"),
    }
    fx.append(
        make_fixture(
            id="linalg/sqrtm_and_logm_4x4",
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.linalg.sqrtm",
            operation="sqrtm_and_logm",
            inputs={"a_spd": arr(a_spd, "f64"), "a_nonsym": arr(a_nonsym, "f64")},
            options={},
            outputs=out_matfun,
            comparators={k: {"kind": "close", **TOL_ALG} for k in out_matfun},
            tolerance=TOL_ALG,
            generator=GENERATOR,
            recipe=(
                "scipy.linalg.sqrtm and scipy.linalg.logm on a 4x4 SPD matrix and a 4x4 "
                "non-normal matrix with complex conjugate pair 1.5+-1.2i and real eigenvalues 2.5, 4.0."
            ),
            notes="Real Schur Bjorck-Hammarling sqrtm and inverse scaling-and-squaring Pade logm",
        )
    )

    # 2. linalg/solve_sylvester_rect
    a_3x3 = np.array(
        [
            [1.0, -2.0, 0.5],
            [2.0, 1.0, -0.7],
            [0.3, -0.4, 3.5],
        ],
        dtype=np.float64,
    )
    b_2x2 = np.array([[2.0, 1.5], [-0.5, 4.0]], dtype=np.float64)
    q_3x2 = np.array([[1.0, -2.0], [3.5, 0.5], [-1.5, 2.5]], dtype=np.float64)
    x_tall = splinalg.solve_sylvester(a_3x3, b_2x2, q_3x2)
    assert np.max(np.abs(a_3x3 @ x_tall + x_tall @ b_2x2 - q_3x2)) < 1e-12

    a_2x2 = np.array([[0.5, -1.8], [1.8, 0.5]], dtype=np.float64)
    b_4x4 = np.array(
        [
            [1.5, -1.0, 0.4, -0.2],
            [1.0, 1.5, 0.3, 0.5],
            [-0.2, 0.6, 2.5, -2.0],
            [0.1, -0.3, 2.0, 2.5],
        ],
        dtype=np.float64,
    )
    q_2x4 = np.array(
        [[2.0, -1.0, 0.5, 3.0], [-0.5, 4.0, -2.0, 1.5]],
        dtype=np.float64,
    )
    x_wide = splinalg.solve_sylvester(a_2x2, b_4x4, q_2x4)
    assert np.max(np.abs(a_2x2 @ x_wide + x_wide @ b_4x4 - q_2x4)) < 1e-12

    out_sylv = {
        "x_tall": arr(x_tall, "f64"),
        "x_wide": arr(x_wide, "f64"),
    }
    fx.append(
        make_fixture(
            id="linalg/solve_sylvester_rect",
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.linalg.solve_sylvester",
            operation="solve_sylvester",
            inputs={
                "a_3x3": arr(a_3x3, "f64"),
                "b_2x2": arr(b_2x2, "f64"),
                "q_3x2": arr(q_3x2, "f64"),
                "a_2x2": arr(a_2x2, "f64"),
                "b_4x4": arr(b_4x4, "f64"),
                "q_2x4": arr(q_2x4, "f64"),
            },
            options={},
            outputs=out_sylv,
            comparators={k: {"kind": "close", **TOL_ALG} for k in out_sylv},
            tolerance=TOL_ALG,
            generator=GENERATOR,
            recipe=(
                "scipy.linalg.solve_sylvester on tall (3x3, 2x2 -> 3x2) and wide (2x2, 4x4 -> 2x4) "
                "non-symmetric systems with mixed real and complex-conjugate Schur blocks."
            ),
            notes="Bartels-Stewart continuous-time Sylvester solver A X + X B = Q",
        )
    )
    return fx


def array_ext_fixtures() -> list[dict[str, Any]]:
    np_ver = package_version("numpy")

    a_re = np.array([[[1.5, -2.0, -1.0]], [[0.5, 3.0, -2.5]]], dtype=np.float64)
    a_im = np.array([[[2.0, 1.5, -3.0]], [[-1.5, 0.0, 0.5]]], dtype=np.float64)
    b_re = np.array([[2.0, -1.0, 0.5], [-1.5, 2.5, 1.0]], dtype=np.float64)
    b_im = np.array([[0.5, 2.0, -1.5], [1.0, -0.5, 2.0]], dtype=np.float64)

    m1_re = np.array([[1.0, -2.0, 0.5], [3.0, 1.5, -1.0]], dtype=np.float64)
    m1_im = np.array([[0.5, 1.0, -1.5], [-0.5, 2.0, 0.25]], dtype=np.float64)
    m2_re = np.array([[2.0, -0.5], [1.0, 3.0], [-1.5, 0.5]], dtype=np.float64)
    m2_im = np.array([[-1.0, 1.5], [0.5, -2.0], [2.0, 1.0]], dtype=np.float64)

    a_c = a_re + 1j * a_im
    b_c = b_re + 1j * b_im
    m1_c = m1_re + 1j * m1_im
    m2_c = m2_re + 1j * m2_im

    add_c = a_c + b_c
    sub_c = a_c - b_c
    mul_c = a_c * b_c
    div_c = a_c / b_c
    conj_a = np.conj(a_c)
    abs_a = np.abs(a_c)
    angle_a = np.angle(a_c)
    tr_m1 = np.transpose(m1_c)
    rs_add = np.reshape(add_c, (4, 3))
    mm_c = m1_c @ m2_c
    sum_all_c = np.sum(add_c)
    sum_ax1_c = np.sum(add_c, axis=1, keepdims=True)

    outputs = {
        "add_re": arr(np.real(add_c), "f64"),
        "add_im": arr(np.imag(add_c), "f64"),
        "sub_re": arr(np.real(sub_c), "f64"),
        "sub_im": arr(np.imag(sub_c), "f64"),
        "mul_re": arr(np.real(mul_c), "f64"),
        "mul_im": arr(np.imag(mul_c), "f64"),
        "div_re": arr(np.real(div_c), "f64"),
        "div_im": arr(np.imag(div_c), "f64"),
        "conj_re": arr(np.real(conj_a), "f64"),
        "conj_im": arr(np.imag(conj_a), "f64"),
        "abs_a": arr(abs_a, "f64"),
        "angle_a": arr(angle_a, "f64"),
        "transpose_re": arr(np.real(tr_m1), "f64"),
        "transpose_im": arr(np.imag(tr_m1), "f64"),
        "reshape_re": arr(np.real(rs_add), "f64"),
        "reshape_im": arr(np.imag(rs_add), "f64"),
        "matmul_re": arr(np.real(mm_c), "f64"),
        "matmul_im": arr(np.imag(mm_c), "f64"),
        "sum_all_re": scalar(float(np.real(sum_all_c)), "f64"),
        "sum_all_im": scalar(float(np.imag(sum_all_c)), "f64"),
        "sum_axis1_re": arr(np.real(sum_ax1_c), "f64"),
        "sum_axis1_im": arr(np.imag(sum_ax1_c), "f64"),
    }

    return [
        make_fixture(
            id="array/complex_ndarray_ops_and_matmul",
            upstream_package="numpy",
            upstream_version=np_ver,
            upstream_function="numpy.ndarray",
            operation="complex_ndarray_ops_and_matmul",
            inputs={
                "a_re": arr(a_re, "f64"),
                "a_im": arr(a_im, "f64"),
                "b_re": arr(b_re, "f64"),
                "b_im": arr(b_im, "f64"),
                "m1_re": arr(m1_re, "f64"),
                "m1_im": arr(m1_im, "f64"),
                "m2_re": arr(m2_re, "f64"),
                "m2_im": arr(m2_im, "f64"),
            },
            options={"reshape_dims": [4, 3], "sum_axis": 1, "keepdims": True},
            outputs=outputs,
            comparators={k: {"kind": "close", **TOL_F64} for k in outputs},
            tolerance=TOL_F64,
            generator=GENERATOR,
            recipe=(
                "Complex128 N-D broadcasting arithmetic (+, -, *, /) on shapes (2,1,3) and (2,3), "
                "conj/abs/angle across all four quadrants, 2-D transpose and matmul, reshape to (4,3), "
                "sum_all, and sum_axis(1, keepdims=True)."
            ),
            notes="ComplexNdArray N-D broadcasting, unary transforms, views, 2-D matmul, and reductions",
        )
    ]


def write_additive(fixtures: list[dict[str, Any]], fixtures_dir: Path | None = None) -> int:
    """Write additive fixtures without deleting sibling cassettes in the module directory."""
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
    n_linalg = write_additive(linalg_ext_fixtures())
    n_array = write_additive(array_ext_fixtures())
    print(f"[linalg] wrote {n_linalg} ext fixtures")
    print(f"[array] wrote {n_array} ext fixtures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
