#!/usr/bin/env python3
"""Generate extended bml.sci conformance fixtures (ndimage, linprog/MIP, stiff BDF ODE)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import integrate as spintegrate
from scipy import ndimage as spndimage
from scipy import optimize as spopt

from common import (
    FIXTURES_DIR,
    arr,
    make_fixture,
    package_version,
    scalar,
)

GENERATOR = "reference/oracles/gen_sci_ext.py"
TOL_NDIMAGE = {"rtol": 1e-10, "atol": 1e-11}
TOL_LP = {"rtol": 1e-8, "atol": 1e-9}
TOL_BDF = {"rtol": 1e-4, "atol": 1e-6}


def sci_ext_fixtures() -> list[dict[str, Any]]:
    sp_ver = package_version("scipy")
    fx: list[dict[str, Any]] = []

    def add(
        case: str,
        fn: str,
        op: str,
        inputs: dict[str, Any],
        outputs: dict[str, Any],
        tol: dict[str, float],
        recipe: str,
        notes: str,
        options: dict[str, Any] | None = None,
    ) -> None:
        fx.append(
            make_fixture(
                id=f"sci/{case}",
                upstream_package="scipy",
                upstream_version=sp_ver,
                upstream_function=fn,
                operation=op,
                inputs=inputs,
                options=options or {},
                outputs=outputs,
                comparators={k: {"kind": "close", **tol} for k in outputs},
                tolerance=tol,
                generator=GENERATOR,
                recipe=recipe,
                notes=notes,
            )
        )

    # 1. ndimage 2-D filters (Gaussian, Uniform, Sobel, Median across all 4 border modes)
    img = np.array(
        [
            [1.0, 2.5, 4.0, 3.2, 1.8, 0.5],
            [3.1, 6.4, 2.0, 5.5, 7.2, 2.9],
            [0.8, 4.2, 25.0, 6.1, 3.3, 4.7],
            [2.4, 5.8, 7.1, 4.4, 2.6, 8.0],
            [6.0, 3.7, 1.9, 5.2, 9.1, 3.5],
        ],
        dtype=np.float64,
    )
    sigma_r, sigma_c, truncate = 1.0, 1.5, 4.0
    uniform_r, uniform_c = 3, 2
    median_r, median_c = 3, 3
    cval = -1.5

    gauss_reflect = spndimage.gaussian_filter(img, sigma=(sigma_r, sigma_c), mode="reflect", truncate=truncate)
    gauss_constant = spndimage.gaussian_filter(
        img, sigma=(sigma_r, sigma_c), mode="constant", cval=cval, truncate=truncate
    )
    uniform_nearest = spndimage.uniform_filter(img, size=(uniform_r, uniform_c), mode="nearest")
    uniform_wrap = spndimage.uniform_filter(img, size=(uniform_r, uniform_c), mode="wrap")
    sobel_axis0_reflect = spndimage.sobel(img, axis=0, mode="reflect")
    sobel_axis1_constant = spndimage.sobel(img, axis=1, mode="constant", cval=cval)
    median_reflect = spndimage.median_filter(img, size=(median_r, median_c), mode="reflect")
    median_nearest = spndimage.median_filter(img, size=(median_r, median_c), mode="nearest")

    add(
        "ndimage_gaussian_uniform_2d",
        "scipy.ndimage.gaussian_filter",
        "ndimage_filters_2d",
        {"img": arr(img, "f64")},
        {
            "gauss_reflect": arr(gauss_reflect, "f64"),
            "gauss_constant": arr(gauss_constant, "f64"),
            "uniform_nearest": arr(uniform_nearest, "f64"),
            "uniform_wrap": arr(uniform_wrap, "f64"),
            "sobel_axis0_reflect": arr(sobel_axis0_reflect, "f64"),
            "sobel_axis1_constant": arr(sobel_axis1_constant, "f64"),
            "median_reflect": arr(median_reflect, "f64"),
            "median_nearest": arr(median_nearest, "f64"),
        },
        TOL_NDIMAGE,
        "scipy.ndimage.{gaussian_filter, uniform_filter, sobel, median_filter} on 5x6 image across reflect, nearest, constant (cval=-1.5), and wrap modes.",
        "2-D separable Gaussian, box uniform, Sobel, and median filters across all 4 border modes",
        options={
            "sigma_r": sigma_r,
            "sigma_c": sigma_c,
            "truncate": truncate,
            "uniform_r": uniform_r,
            "uniform_c": uniform_c,
            "median_r": median_r,
            "median_c": median_c,
            "cval": cval,
        },
    )

    # 2. linprog (continuous LP with ub/eq/bounds + default [0, inf) LP + MILP)
    lp_c = np.array([2.0, -3.0, 1.5, -1.0], dtype=np.float64)
    lp_a_ub = np.array(
        [
            [1.0, 2.0, 1.0, 0.5],
            [-1.0, 1.0, 2.0, -1.0],
        ],
        dtype=np.float64,
    )
    lp_b_ub = np.array([7.0, 4.0], dtype=np.float64)
    lp_a_eq = np.array([[1.0, 1.0, 1.0, 1.0]], dtype=np.float64)
    lp_b_eq = np.array([5.0], dtype=np.float64)
    lp_lb = np.array([-2.0, -1.0, 0.0, 0.5], dtype=np.float64)
    lp_ub = np.array([3.0, 4.0, 5.0, 2.5], dtype=np.float64)
    res_lp = spopt.linprog(
        lp_c,
        A_ub=lp_a_ub,
        b_ub=lp_b_ub,
        A_eq=lp_a_eq,
        b_eq=lp_b_eq,
        bounds=list(zip(lp_lb.tolist(), lp_ub.tolist())),
        method="highs",
    )
    assert res_lp.success

    def_c = np.array([-4.0, -5.0, -2.0], dtype=np.float64)
    def_a_ub = np.array(
        [
            [2.0, 1.0, 1.0],
            [1.0, 3.0, 2.0],
        ],
        dtype=np.float64,
    )
    def_b_ub = np.array([10.0, 15.0], dtype=np.float64)
    def_a_eq = np.array([[1.0, 1.0, 2.0]], dtype=np.float64)
    def_b_eq = np.array([8.0], dtype=np.float64)
    res_def = spopt.linprog(
        def_c,
        A_ub=def_a_ub,
        b_ub=def_b_ub,
        A_eq=def_a_eq,
        b_eq=def_b_eq,
        bounds=(0.0, None),
        method="highs",
    )
    assert res_def.success

    mip_c = np.array([-10.0, -13.0, -5.5, -19.0], dtype=np.float64)
    mip_a_ub = np.array(
        [
            [2.0, 3.0, 1.5, 4.0],
            [1.0, 0.0, 2.0, 1.0],
        ],
        dtype=np.float64,
    )
    mip_b_ub = np.array([8.0, 3.5], dtype=np.float64)
    mip_lb = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    mip_ub = np.array([1.0, 2.0, 2.0, 1.0], dtype=np.float64)
    mip_integrality = [1, 1, 0, 1]
    res_mip = spopt.linprog(
        mip_c,
        A_ub=mip_a_ub,
        b_ub=mip_b_ub,
        bounds=list(zip(mip_lb.tolist(), mip_ub.tolist())),
        integrality=mip_integrality,
        method="highs",
    )
    assert res_mip.success

    add(
        "linprog_ub_eq_bounds",
        "scipy.optimize.linprog",
        "linprog_ub_eq_bounds",
        {
            "lp_c": arr(lp_c, "f64"),
            "lp_a_ub": arr(lp_a_ub, "f64"),
            "lp_b_ub": arr(lp_b_ub, "f64"),
            "lp_a_eq": arr(lp_a_eq, "f64"),
            "lp_b_eq": arr(lp_b_eq, "f64"),
            "lp_lb": arr(lp_lb, "f64"),
            "lp_ub": arr(lp_ub, "f64"),
            "def_c": arr(def_c, "f64"),
            "def_a_ub": arr(def_a_ub, "f64"),
            "def_b_ub": arr(def_b_ub, "f64"),
            "def_a_eq": arr(def_a_eq, "f64"),
            "def_b_eq": arr(def_b_eq, "f64"),
            "mip_c": arr(mip_c, "f64"),
            "mip_a_ub": arr(mip_a_ub, "f64"),
            "mip_b_ub": arr(mip_b_ub, "f64"),
            "mip_lb": arr(mip_lb, "f64"),
            "mip_ub": arr(mip_ub, "f64"),
        },
        {
            "lp_x": arr(res_lp.x, "f64"),
            "lp_fun": scalar(float(res_lp.fun), "f64"),
            "def_x": arr(res_def.x, "f64"),
            "def_fun": scalar(float(res_def.fun), "f64"),
            "mip_x": arr(res_mip.x, "f64"),
            "mip_fun": scalar(float(res_mip.fun), "f64"),
        },
        TOL_LP,
        "scipy.optimize.linprog(method='highs') on box-bounded ub+eq LP, default [0, inf) ub+eq LP, and mixed-integer LP.",
        "two-phase primal Simplex with Bland rule and branch-and-bound MILP",
        options={
            "max_iter": 500,
            "max_nodes": 500,
            "mip_is_integer": [bool(v) for v in mip_integrality],
        },
    )

    # 3. Stiff implicit BDF ODE solver (coupled stiff linear, Robertson kinetics, Van der Pol)
    lin_a = np.array([[-500.5, 499.5], [499.5, -500.5]], dtype=np.float64)
    lin_y0 = np.array([2.0, 0.0], dtype=np.float64)
    lin_t_eval = np.array([0.002, 0.1, 1.0, 2.0], dtype=np.float64)
    sol_lin = spintegrate.solve_ivp(
        lambda _t, y: lin_a @ y,
        t_span=(0.0, float(lin_t_eval[-1])),
        y0=lin_y0,
        method="BDF",
        t_eval=lin_t_eval,
        rtol=1e-11,
        atol=1e-13,
    )
    assert sol_lin.success

    rob_k1, rob_k2, rob_k3 = 0.04, 3.0e7, 1.0e4
    rob_y0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    rob_t_eval = np.array([0.01, 0.4, 2.0], dtype=np.float64)
    sol_rob = spintegrate.solve_ivp(
        lambda _t, y: [
            -rob_k1 * y[0] + rob_k3 * y[1] * y[2],
            rob_k1 * y[0] - rob_k2 * y[1] * y[1] - rob_k3 * y[1] * y[2],
            rob_k2 * y[1] * y[1],
        ],
        t_span=(0.0, float(rob_t_eval[-1])),
        y0=rob_y0,
        method="BDF",
        t_eval=rob_t_eval,
        rtol=1e-11,
        atol=1e-13,
    )
    assert sol_rob.success

    vdp_mu = 20.0
    vdp_y0 = np.array([2.0, 0.0], dtype=np.float64)
    vdp_t_eval = np.array([1.0, 5.0], dtype=np.float64)
    sol_vdp = spintegrate.solve_ivp(
        lambda _t, y: [y[1], vdp_mu * (1.0 - y[0] * y[0]) * y[1] - y[0]],
        t_span=(0.0, float(vdp_t_eval[-1])),
        y0=vdp_y0,
        method="BDF",
        t_eval=vdp_t_eval,
        rtol=1e-11,
        atol=1e-13,
    )
    assert sol_vdp.success

    add(
        "solve_ivp_bdf_stiff",
        "scipy.integrate.solve_ivp",
        "solve_ivp_bdf",
        {
            "lin_a": arr(lin_a, "f64"),
            "lin_y0": arr(lin_y0, "f64"),
            "lin_t_eval": arr(lin_t_eval, "f64"),
            "rob_y0": arr(rob_y0, "f64"),
            "rob_t_eval": arr(rob_t_eval, "f64"),
            "vdp_y0": arr(vdp_y0, "f64"),
            "vdp_t_eval": arr(vdp_t_eval, "f64"),
        },
        {
            "lin_y": arr(sol_lin.y.T, "f64"),
            "rob_y": arr(sol_rob.y.T, "f64"),
            "vdp_y": arr(sol_vdp.y.T, "f64"),
        },
        TOL_BDF,
        "scipy.integrate.solve_ivp(..., method='BDF', rtol=1e-11, atol=1e-13) on coupled stiff linear (lambda=-1,-1000), Robertson kinetics, and Van der Pol (mu=20).",
        "adaptive BDF1/BDF2 implicit ODE trajectories on stiff linear and nonlinear systems",
        options={
            "rtol": 1e-7,
            "atol": 1e-10,
            "max_steps": 10000,
            "rob_k1": rob_k1,
            "rob_k2": rob_k2,
            "rob_k3": rob_k3,
            "vdp_mu": vdp_mu,
        },
    )

    return fx


def write_sci_ext_fixtures(fixtures: list[dict[str, Any]], fixtures_dir: Path | None = None) -> int:
    """Write the 3 additive sci extension fixtures without removing existing sci cassettes."""
    base = Path(fixtures_dir) if fixtures_dir is not None else FIXTURES_DIR
    module_dir = base / "sci"
    module_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for fixture in fixtures:
        fid = fixture["id"]
        case = fid.split("/", 1)[1]
        path = module_dir / f"{case}.json"
        text = json.dumps(fixture, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
        path.write_text(text, encoding="utf-8", newline="\n")
        count += 1
    return count


def main() -> int:
    fixtures = sci_ext_fixtures()
    count = write_sci_ext_fixtures(fixtures)
    print(f"[sci_ext] wrote {count} fixtures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
