#!/usr/bin/env python3
"""Generate statsmodels 0.15.0 OLS parity fixtures for bml.statsmodels."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import chi2
import statsmodels.api as sm
import statsmodels
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.holtwinters import Holt, SimpleExpSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, adfuller, pacf
from statsmodels.tsa.vector_ar.var_model import VAR
from statsmodels.tsa.vector_ar.util import comp_matrix

from common import arr, make_fixture, scalar, write_module_fixtures
from datasets import linear_data

GENERATOR = "reference/oracles/gen_statsmodels.py"
VERSION = statsmodels.__version__
TOL = {"rtol": 1e-8, "atol": 1e-10}
INT_KEYS = {"nobs", "df_resid", "df_model"}


def build() -> list[dict[str, Any]]:
    data = linear_data()
    X = data["X"]
    y = data["y"]
    out: list[dict[str, Any]] = []
    for add_intercept in (True, False):
        Xd = sm.add_constant(X, has_constant="add") if add_intercept else X
        res = sm.OLS(y, Xd).fit()
        outputs = {
            "params": arr(np.asarray(res.params), "f64"),
            "bse": arr(np.asarray(res.bse), "f64"),
            "tvalues": arr(np.asarray(res.tvalues), "f64"),
            "pvalues": arr(np.asarray(res.pvalues), "f64"),
            "conf_lower": arr(np.asarray(res.conf_int(alpha=0.05)[:, 0]), "f64"),
            "conf_upper": arr(np.asarray(res.conf_int(alpha=0.05)[:, 1]), "f64"),
            "residuals": arr(np.asarray(res.resid), "f64"),
            "fitted": arr(np.asarray(res.fittedvalues), "f64"),
            "nobs": int(res.nobs),
            "df_resid": int(res.df_resid),
            "df_model": int(res.df_model),
            "r2": scalar(float(res.rsquared), "f64"),
            "adj_r2": scalar(float(res.rsquared_adj), "f64"),
            "fvalue": scalar(float(res.fvalue), "f64"),
            "f_pvalue": scalar(float(res.f_pvalue), "f64"),
            "ssr": scalar(float(res.ssr), "f64"),
            "ess": scalar(float(res.ess), "f64"),
            "tss": scalar(float(res.centered_tss if add_intercept else res.uncentered_tss), "f64"),
            "loglik": scalar(float(res.llf), "f64"),
            "aic": scalar(float(res.aic), "f64"),
            "bic": scalar(float(res.bic), "f64"),
        }
        comps = {}
        for k, v in outputs.items():
            if k in INT_KEYS:
                comps[k] = {"kind": "int_exact"}
            else:
                comps[k] = {"kind": "close", **TOL}
        fid = f"statsmodels/ols_intercept_{str(add_intercept).lower()}"
        out.append(
            make_fixture(
                id=fid,
                upstream_package="statsmodels",
                upstream_version=VERSION,
                upstream_function="statsmodels.api.OLS",
                operation="ols",
                inputs={"X": arr(X, "f64"), "y": arr(y, "f64")},
                options={"add_intercept": add_intercept},
                outputs=outputs,
                comparators=comps,
                tolerance=TOL,
                generator=GENERATOR,
                recipe=f"statsmodels.api.OLS(y, {'sm.add_constant(X)' if add_intercept else 'X'}).fit() on deterministic 8x3 linear_data.",
                notes="Householder QR in Blood vs statsmodels pinv/SVD; tight well-conditioned 8x3 data.",
            )
        )

    def add_linear(case: str, fn: str, op: str, inputs: dict[str, Any], options: dict[str, Any], res: Any, recipe: str) -> None:
        outputs = {
            "params": arr(np.asarray(res.params), "f64"),
            "bse": arr(np.asarray(res.bse), "f64"),
            "tvalues": arr(np.asarray(res.tvalues), "f64"),
            "pvalues": arr(np.asarray(res.pvalues), "f64"),
            "fitted": arr(np.asarray(res.fittedvalues), "f64"),
            "ssr": scalar(float(res.ssr), "f64"),
            "llf": scalar(float(res.llf), "f64"),
            "aic": scalar(float(res.aic), "f64"),
            "bic": scalar(float(res.bic), "f64"),
        }
        comps = {k: {"kind": "close", **TOL} for k in outputs}
        out.append(
            make_fixture(
                id=f"statsmodels/{case}",
                upstream_package="statsmodels",
                upstream_version=VERSION,
                upstream_function=fn,
                operation=op,
                inputs=inputs,
                options=options,
                outputs=outputs,
                comparators=comps,
                tolerance=TOL,
                generator=GENERATOR,
                recipe=recipe,
                notes="Linear-model parameters, inference, fitted values, SSR, log-likelihood, AIC/BIC.",
            )
        )

    # WLS with positive integer weights.
    w = np.array([1.0, 2.0, 1.0, 3.0, 1.0, 2.0, 1.0, 1.0])
    Xd = sm.add_constant(X, has_constant="add")
    wres = sm.WLS(y, Xd, weights=w).fit()
    add_linear("wls_intercept_true", "statsmodels.api.WLS", "wls", {"X": arr(X, "f64"), "y": arr(y, "f64"), "weights": arr(w, "f64")}, {"add_intercept": True, "weights": w.tolist()}, wres, "sm.WLS(y, sm.add_constant(X), weights=w).fit().")

    # GLS with AR(1)-style SPD covariance (rho = 0.3).
    n = len(y)
    rho = 0.3
    sigma = np.array([[rho ** abs(i - j) for j in range(n)] for i in range(n)], dtype=np.float64)
    gres = sm.GLS(y, Xd, sigma=sigma).fit()
    add_linear("gls_ar1_sigma", "statsmodels.api.GLS", "gls", {"X": arr(X, "f64"), "y": arr(y, "f64"), "sigma": arr(sigma, "f64")}, {"add_intercept": True, "rho": rho}, gres, "sm.GLS(y, sm.add_constant(X), sigma=ar1_corr(rho=0.3, n=8)).fit().")

    def add_glm(case: str, fn: str, op: str, inputs: dict[str, Any], options: dict[str, Any], res: Any, recipe: str, include_deviance: bool = True) -> None:
        outputs = {
            "params": arr(np.asarray(res.params), "f64"),
            "bse": arr(np.asarray(res.bse), "f64"),
            "zvalues": arr(np.asarray(res.tvalues), "f64"),
            "pvalues": arr(np.asarray(res.pvalues), "f64"),
            "fitted": arr(np.asarray(res.predict()), "f64"),
            "llf": scalar(float(res.llf), "f64"),
            "aic": scalar(float(res.aic), "f64"),
            "bic": scalar(float(res.bic), "f64"),
        }
        if include_deviance:
            outputs["deviance"] = scalar(float(res.deviance), "f64")
        comps = {k: {"kind": "close", **TOL} for k in outputs}
        out.append(
            make_fixture(
                id=f"statsmodels/{case}",
                upstream_package="statsmodels",
                upstream_version=VERSION,
                upstream_function=fn,
                operation=op,
                inputs=inputs,
                options=options,
                outputs=outputs,
                comparators=comps,
                tolerance=TOL,
                generator=GENERATOR,
                recipe=recipe,
                notes="GLM/discrete fit: parameters, standard errors, z/t values, p-values, fitted means, log-likelihood, AIC/BIC.",
            )
        )

    xl = np.array([-3.0, -2.0, -1.5, -1.0, 1.0, 1.5, 2.0, 3.0])
    yl = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0])
    lres = sm.Logit(yl, sm.add_constant(xl, has_constant="add")).fit(disp=False, tol=1e-10, maxiter=200)
    add_glm("logit_overlap", "statsmodels.api.Logit", "logit", {"X": arr(xl.reshape(-1, 1), "f64"), "y": arr(yl, "f64")}, {"add_intercept": True, "tol": 1e-10, "max_iter": 100}, lres, "sm.Logit(y, sm.add_constant(x)).fit(disp=False, tol=1e-10, maxiter=200) on non-separable 8x1 data.", include_deviance=False)

    xp = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    yp = np.array([1.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0])
    pres = sm.Poisson(yp, sm.add_constant(xp, has_constant="add")).fit(disp=False, tol=1e-10, maxiter=200)
    add_glm("poisson_log_link", "statsmodels.api.Poisson", "poisson", {"X": arr(xp.reshape(-1, 1), "f64"), "y": arr(yp, "f64")}, {"add_intercept": True, "tol": 1e-10, "max_iter": 100}, pres, "sm.Poisson(y, sm.add_constant(x)).fit(disp=False, tol=1e-10, maxiter=200) on nonnegative count data.", include_deviance=False)

    def add_general_glm(
        case: str,
        fn: str,
        op: str,
        inputs: dict[str, Any],
        options: dict[str, Any],
        res: Any,
        recipe: str,
        tol: dict[str, float] = TOL,
    ) -> None:
        outputs = {
            "params": arr(np.asarray(res.params), "f64"),
            "bse": arr(np.asarray(res.bse), "f64"),
            "zvalues": arr(np.asarray(res.tvalues), "f64"),
            "pvalues": arr(np.asarray(res.pvalues), "f64"),
            "fitted": arr(np.asarray(res.fittedvalues), "f64"),
            "pearson_residuals": arr(np.asarray(res.resid_pearson), "f64"),
            "deviance_residuals": arr(np.asarray(res.resid_deviance), "f64"),
            "nobs": int(res.nobs),
            "df_resid": int(res.df_resid),
            "llf": scalar(float(res.llf), "f64"),
            "aic": scalar(float(res.aic), "f64"),
            "bic": scalar(float(res.bic_llf), "f64"),
            "deviance": scalar(float(res.deviance), "f64"),
            "scale": scalar(float(res.scale), "f64"),
        }
        comps = {}
        for k in outputs:
            if k in INT_KEYS:
                comps[k] = {"kind": "int_exact"}
            else:
                comps[k] = {"kind": "close", **tol}
        out.append(
            make_fixture(
                id=f"statsmodels/{case}",
                upstream_package="statsmodels",
                upstream_version=VERSION,
                upstream_function=fn,
                operation=op,
                inputs=inputs,
                options=options,
                outputs=outputs,
                comparators=comps,
                tolerance=tol,
                generator=GENERATOR,
                recipe=recipe,
                notes="Fisher-scoring IRLS general GLM parity: params, bse, z, p, fitted, Pearson/deviance residuals, llf, deviance, scale, AIC, BIC (-2*llf + k*ln(n)).",
            )
        )

    # 1. Gaussian / Identity
    r_gauss = sm.GLM(y, sm.add_constant(X, has_constant="add"), family=sm.families.Gaussian(sm.families.links.Identity())).fit(scale="dev", tol=1e-12, maxiter=200)
    add_general_glm(
        "glm_gaussian_identity",
        "statsmodels.api.GLM",
        "glm",
        {"X": arr(X, "f64"), "y": arr(y, "f64")},
        {"family": "Gaussian", "link": "Identity", "add_intercept": True, "tol": 1e-10, "max_iter": 100},
        r_gauss,
        "sm.GLM(y, sm.add_constant(X), family=Gaussian(Identity())).fit(scale='dev', tol=1e-12, maxiter=200).",
    )

    # 2. Binomial / Logit (10x2 binary overlap)
    xb_2d = np.array(
        [
            [-2.5, 0.5],
            [-1.8, -0.4],
            [-1.2, 1.1],
            [-0.5, -0.8],
            [0.3, 0.9],
            [0.9, -0.6],
            [1.6, 0.4],
            [2.1, -1.0],
            [2.7, 0.8],
            [-0.8, 0.2],
        ],
        dtype=np.float64,
    )
    yb_bin = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float64)
    r_bin_logit = sm.GLM(yb_bin, sm.add_constant(xb_2d, has_constant="add"), family=sm.families.Binomial(sm.families.links.Logit())).fit(tol=1e-13, maxiter=200)
    add_general_glm(
        "glm_binomial_logit",
        "statsmodels.api.GLM",
        "glm",
        {"X": arr(xb_2d, "f64"), "y": arr(yb_bin, "f64")},
        {"family": "Binomial", "link": "Logit", "add_intercept": True, "tol": 1e-12, "max_iter": 200},
        r_bin_logit,
        "sm.GLM(y, sm.add_constant(X), family=Binomial(Logit())).fit(tol=1e-13, maxiter=200) on 10x2 binary overlap response.",
    )

    # 3. Binomial / Probit via Glm and via Probit struct
    r_bin_probit = sm.GLM(yb_bin, sm.add_constant(xb_2d, has_constant="add"), family=sm.families.Binomial(sm.families.links.Probit())).fit(tol=1e-13, maxiter=200)
    add_general_glm(
        "glm_binomial_probit",
        "statsmodels.api.GLM",
        "glm",
        {"X": arr(xb_2d, "f64"), "y": arr(yb_bin, "f64")},
        {"family": "Binomial", "link": "Probit", "add_intercept": True, "tol": 1e-12, "max_iter": 200},
        r_bin_probit,
        "sm.GLM(y, sm.add_constant(X), family=Binomial(Probit())).fit(tol=1e-13, maxiter=200) on 10x2 binary overlap response.",
        tol={"rtol": 1e-7, "atol": 1e-8},
    )

    r_probit_bin = sm.GLM(yl, sm.add_constant(xl, has_constant="add"), family=sm.families.Binomial(sm.families.links.Probit())).fit(tol=1e-13, maxiter=200)
    add_general_glm(
        "probit_overlap",
        "statsmodels.api.GLM",
        "probit",
        {"X": arr(xl.reshape(-1, 1), "f64"), "y": arr(yl, "f64")},
        {"add_intercept": True, "tol": 1e-12, "max_iter": 200},
        r_probit_bin,
        "sm.GLM(y, sm.add_constant(x), family=Binomial(Probit())).fit(tol=1e-13, maxiter=200) Fisher-scoring probit on 8x1 binary overlap data.",
        tol={"rtol": 1e-7, "atol": 1e-8},
    )

    # 4. Poisson / Log via Glm
    r_pois_glm = sm.GLM(yp, sm.add_constant(xp, has_constant="add"), family=sm.families.Poisson(sm.families.links.Log())).fit(tol=1e-13, maxiter=200)
    add_general_glm(
        "glm_poisson_log",
        "statsmodels.api.GLM",
        "glm",
        {"X": arr(xp.reshape(-1, 1), "f64"), "y": arr(yp, "f64")},
        {"family": "Poisson", "link": "Log", "add_intercept": True, "tol": 1e-12, "max_iter": 200},
        r_pois_glm,
        "sm.GLM(y, sm.add_constant(x), family=Poisson(Log())).fit(tol=1e-13, maxiter=200).",
    )

    # 5. Gamma / Log
    xg = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    yg = np.array([1.0, 1.2, 1.8, 2.7, 3.9, 5.8, 8.1], dtype=np.float64)
    r_gamma = sm.GLM(yg, sm.add_constant(xg, has_constant="add"), family=sm.families.Gamma(sm.families.links.Log())).fit(scale="dev", tol=1e-13, maxiter=200)
    add_general_glm(
        "glm_gamma_log",
        "statsmodels.api.GLM",
        "glm",
        {"X": arr(xg.reshape(-1, 1), "f64"), "y": arr(yg, "f64")},
        {"family": "Gamma", "link": "Log", "add_intercept": True, "tol": 1e-12, "max_iter": 200},
        r_gamma,
        "sm.GLM(y, sm.add_constant(x), family=Gamma(Log())).fit(scale='dev', tol=1e-13, maxiter=200).",
    )

    # 6. InverseGaussian / InverseSquared (canonical link)
    xig = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    yig = np.array([2.1, 1.6, 1.3, 1.1, 0.98, 0.88, 0.8], dtype=np.float64)
    r_ig = sm.GLM(yig, sm.add_constant(xig, has_constant="add"), family=sm.families.InverseGaussian(sm.families.links.InverseSquared())).fit(scale="dev", tol=1e-13, maxiter=200)
    add_general_glm(
        "glm_inverse_gaussian",
        "statsmodels.api.GLM",
        "glm",
        {"X": arr(xig.reshape(-1, 1), "f64"), "y": arr(yig, "f64")},
        {"family": "InverseGaussian", "link": "Inverse", "add_intercept": True, "tol": 1e-12, "max_iter": 200},
        r_ig,
        "sm.GLM(y, sm.add_constant(x), family=InverseGaussian(InverseSquared())).fit(scale='dev', tol=1e-13, maxiter=200).",
    )

    # 7. NegativeBinomial / Log (NB2 with fixed alpha = 0.5)
    xnb = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], dtype=np.float64)
    ynb = np.array([1.0, 2.0, 1.0, 7.0, 3.0, 12.0, 6.0, 20.0], dtype=np.float64)
    r_nb = sm.GLM(ynb, sm.add_constant(xnb, has_constant="add"), family=sm.families.NegativeBinomial(link=sm.families.links.Log(), alpha=0.5)).fit(tol=1e-13, maxiter=200)
    add_general_glm(
        "glm_negative_binomial_log",
        "statsmodels.api.GLM",
        "negative_binomial",
        {"X": arr(xnb.reshape(-1, 1), "f64"), "y": arr(ynb, "f64")},
        {"add_intercept": True, "alpha": 0.5, "tol": 1e-12, "max_iter": 200},
        r_nb,
        "sm.GLM(y, sm.add_constant(x), family=NegativeBinomial(Log(), alpha=0.5)).fit(tol=1e-13, maxiter=200).",
        tol={"rtol": 1e-7, "atol": 1e-8},
    )

    # 8. Poisson / Log with offset and exposure
    off = np.array([0.1, -0.1, 0.2, 0.0, -0.2, 0.1, 0.0, 0.15], dtype=np.float64)
    exp_vec = np.array([1.0, 1.5, 1.0, 2.0, 2.0, 3.0, 2.5, 4.0], dtype=np.float64)
    r_oe = sm.GLM(
        ynb,
        sm.add_constant(xnb, has_constant="add"),
        family=sm.families.Poisson(sm.families.links.Log()),
        offset=off,
        exposure=exp_vec,
    ).fit(tol=1e-13, maxiter=200)
    add_general_glm(
        "glm_poisson_offset_exposure",
        "statsmodels.api.GLM",
        "glm_offset",
        {"X": arr(xnb.reshape(-1, 1), "f64"), "y": arr(ynb, "f64"), "offset": arr(off, "f64"), "exposure": arr(exp_vec, "f64")},
        {"family": "Poisson", "link": "Log", "add_intercept": True, "tol": 1e-12, "max_iter": 200},
        r_oe,
        "sm.GLM(y, sm.add_constant(x), family=Poisson(Log()), offset=offset, exposure=exposure).fit(tol=1e-13, maxiter=200).",
    )

    def add_sm_case(
        case: str,
        fn: str,
        op: str,
        inputs: dict[str, Any],
        outputs: dict[str, Any],
        recipe: str,
        options: dict[str, Any] | None = None,
        int_keys: set[str] | None = None,
        tol: dict[str, float] = TOL,
    ) -> None:
        int_keys = int_keys or set()
        comps = {k: ({"kind": "int_exact"} if k in int_keys else {"kind": "close", **tol}) for k in outputs}
        out.append(
            make_fixture(
                id=f"statsmodels/{case}",
                upstream_package="statsmodels",
                upstream_version=VERSION,
                upstream_function=fn,
                operation=op,
                inputs=inputs,
                options=options or {},
                outputs=outputs,
                comparators=comps,
                tolerance=tol,
                generator=GENERATOR,
                recipe=recipe,
                notes="Wave 2 statsmodels 0.15.0 parity oracle for bml.statsmodels.",
            )
        )

    # 9. OLS influence diagnostics: leverage, internal/external studentized residuals, Cook's D.
    ols_inf = sm.OLS(y, Xd).fit()
    infl = ols_inf.get_influence()
    add_sm_case(
        "diagnostics_influence",
        "statsmodels.stats.outliers_influence.OLSInfluence",
        "diagnostics_influence",
        {"X": arr(X, "f64"), "y": arr(y, "f64")},
        {
            "leverage": arr(np.asarray(infl.hat_matrix_diag), "f64"),
            "standardized_residuals": arr(np.asarray(infl.resid_studentized_internal), "f64"),
            "studentized_residuals": arr(np.asarray(infl.resid_studentized_external), "f64"),
            "cooks_distance": arr(np.asarray(infl.cooks_distance[0]), "f64"),
        },
        "OLS(y, add_constant(X)).fit().get_influence() leverage, standardized/studentized residuals, Cook's distance.",
        options={"add_intercept": True},
    )

    # 10. Durbin-Watson, Jarque-Bera, Breusch-Pagan, and VIF.
    resid_ols = np.asarray(ols_inf.resid)
    dw_val = float(durbin_watson(resid_ols))
    jb_stat, jb_pval, jb_skew, jb_kurt = jarque_bera(resid_ols)
    bp_lm, bp_lmp, bp_f, bp_fp = het_breuschpagan(resid_ols, Xd)
    vif_vals = np.array([variance_inflation_factor(Xd, j + 1) for j in range(X.shape[1])], dtype=np.float64)
    add_sm_case(
        "diagnostics_dw_jb_bp_vif",
        "statsmodels.stats.diagnostic.het_breuschpagan",
        "diagnostics_dw_jb_bp_vif",
        {"X": arr(X, "f64"), "y": arr(y, "f64")},
        {
            "durbin_watson": scalar(dw_val, "f64"),
            "jb_stat": scalar(float(jb_stat), "f64"),
            "jb_pvalue": scalar(float(jb_pval), "f64"),
            "jb_skew": scalar(float(jb_skew), "f64"),
            "jb_kurtosis": scalar(float(jb_kurt), "f64"),
            "bp_lm": scalar(float(bp_lm), "f64"),
            "bp_lm_pvalue": scalar(float(bp_lmp), "f64"),
            "bp_fvalue": scalar(float(bp_f), "f64"),
            "bp_f_pvalue": scalar(float(bp_fp), "f64"),
            "vif": arr(vif_vals, "f64"),
        },
        "durbin_watson, jarque_bera, het_breuschpagan, and variance_inflation_factor on 8x3 linear_data.",
        options={"add_intercept": True},
    )

    # 11. Heteroscedasticity-consistent HC0..HC3 covariance & standard errors.
    hc0 = sm.OLS(y, Xd).fit(cov_type="HC0")
    hc1 = sm.OLS(y, Xd).fit(cov_type="HC1")
    hc2 = sm.OLS(y, Xd).fit(cov_type="HC2")
    hc3 = sm.OLS(y, Xd).fit(cov_type="HC3")
    add_sm_case(
        "diagnostics_hc0_to_hc3",
        "statsmodels.regression.linear_model.OLSResults.get_robustcov_results",
        "diagnostics_hc",
        {"X": arr(X, "f64"), "y": arr(y, "f64")},
        {
            "hc0_cov": arr(np.asarray(hc0.cov_params()), "f64"),
            "hc3_cov": arr(np.asarray(hc3.cov_params()), "f64"),
            "hc0_bse": arr(np.asarray(hc0.bse), "f64"),
            "hc1_bse": arr(np.asarray(hc1.bse), "f64"),
            "hc2_bse": arr(np.asarray(hc2.bse), "f64"),
            "hc3_bse": arr(np.asarray(hc3.bse), "f64"),
        },
        "OLS(y, add_constant(X)).fit(cov_type='HC0'..'HC3') sandwich covariances and standard errors.",
        options={"add_intercept": True},
    )

    # 12. Huber RLM with uncentered MAD scale and Huber H1 covariance.
    x_rlm = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0], [8.0]], dtype=np.float64)
    y_rlm = np.array([2.1, 3.9, 6.2, 8.0, 9.8, 12.1, 25.0, 16.0], dtype=np.float64)
    rlm_res = sm.RLM(y_rlm, sm.add_constant(x_rlm, has_constant="add"), M=sm.robust.norms.HuberT(t=1.345)).fit(
        maxiter=100,
        tol=1e-12,
        scale_est="mad",
        cov="H1",
    )
    add_sm_case(
        "rlm_huber_mad",
        "statsmodels.api.RLM",
        "rlm_huber",
        {"X": arr(x_rlm, "f64"), "y": arr(y_rlm, "f64")},
        {
            "params": arr(np.asarray(rlm_res.params), "f64"),
            "bse": arr(np.asarray(rlm_res.bse), "f64"),
            "zvalues": arr(np.asarray(rlm_res.tvalues), "f64"),
            "pvalues": arr(np.asarray(rlm_res.pvalues), "f64"),
            "fitted": arr(np.asarray(rlm_res.fittedvalues), "f64"),
            "residuals": arr(np.asarray(rlm_res.resid), "f64"),
            "weights": arr(np.asarray(rlm_res.weights), "f64"),
            "scale": scalar(float(rlm_res.scale), "f64"),
            "nobs": int(rlm_res.nobs),
            "df_resid": int(rlm_res.df_resid),
        },
        "sm.RLM(y, add_constant(X), M=HuberT(1.345)).fit(tol=1e-12, scale_est=MAD(center=0.0), cov='H1') with outlier at index 6.",
        options={"add_intercept": True, "huber_t": 1.345, "max_iter": 100, "tol": 1e-12},
        int_keys={"nobs", "df_resid"},
        tol={"rtol": 1e-7, "atol": 1e-8},
    )

    # 13. AutoReg AR(2) with constant + 4-step recursive forecasts.
    y_ar = np.array([1.2, 1.8, 2.5, 2.1, 2.9, 3.4, 3.1, 3.9, 4.2, 4.0, 4.8, 5.1], dtype=np.float64)
    ar_res = AutoReg(y_ar, lags=2, trend="c").fit()
    ols_ar = sm.OLS(y_ar[2:], np.column_stack([np.ones(len(y_ar) - 2), y_ar[1:-1], y_ar[:-2]])).fit()
    ar_fc = np.asarray(ar_res.predict(start=len(y_ar), end=len(y_ar) + 3), dtype=np.float64)
    add_sm_case(
        "autoreg_ar2_forecast",
        "statsmodels.tsa.ar_model.AutoReg",
        "autoreg",
        {"y": arr(y_ar, "f64")},
        {
            "params": arr(np.asarray(ar_res.params), "f64"),
            "bse": arr(np.asarray(ols_ar.bse), "f64"),
            "tvalues": arr(np.asarray(ols_ar.tvalues), "f64"),
            "pvalues": arr(np.asarray(ols_ar.pvalues), "f64"),
            "fitted": arr(np.asarray(ar_res.fittedvalues), "f64"),
            "residuals": arr(np.asarray(ar_res.resid), "f64"),
            "nobs": int(ar_res.nobs),
            "df_resid": int(ar_res.df_resid),
            "loglik": scalar(float(ols_ar.llf), "f64"),
            "aic": scalar(float(ols_ar.aic), "f64"),
            "bic": scalar(float(ols_ar.bic), "f64"),
            "forecast": arr(ar_fc, "f64"),
        },
        "AutoReg(y, lags=2, trend='c') conditional OLS fit and 4-step recursive forecast.",
        options={"lags": 2, "steps": 4},
        int_keys={"nobs", "df_resid"},
    )

    # 14. SimpleExpSmoothing and Holt fixed-parameter fits & forecasts.
    ses_res = SimpleExpSmoothing(y_ar, initialization_method="known", initial_level=float(y_ar[0])).fit(
        smoothing_level=0.35,
        optimized=False,
    )
    holt_res = Holt(
        y_ar,
        initialization_method="known",
        initial_level=float(2.0 * y_ar[0] - y_ar[1]),
        initial_trend=float(y_ar[1] - y_ar[0]),
    ).fit(smoothing_level=0.4, smoothing_trend=0.2, optimized=False)
    add_sm_case(
        "exp_smoothing_ses_and_holt",
        "statsmodels.tsa.holtwinters.Holt",
        "exp_smoothing",
        {"y": arr(y_ar, "f64")},
        {
            "ses_fitted": arr(np.asarray(ses_res.fittedvalues), "f64"),
            "ses_sse": scalar(float(ses_res.sse), "f64"),
            "ses_forecast": arr(np.asarray(ses_res.forecast(3)), "f64"),
            "holt_fitted": arr(np.asarray(holt_res.fittedvalues), "f64"),
            "holt_sse": scalar(float(holt_res.sse), "f64"),
            "holt_forecast": arr(np.asarray(holt_res.forecast(3)), "f64"),
        },
        "SimpleExpSmoothing(alpha=0.35) and Holt(alpha=0.4, beta=0.2) fitted values, SSE, and 3-step forecasts.",
        options={"ses_alpha": 0.35, "holt_alpha": 0.4, "holt_beta": 0.2, "steps": 3},
    )

    # 15. Classical seasonal_decompose (Additive and Multiplicative, even period=4).
    t_idx = np.arange(12, dtype=np.float64)
    seas_pat = np.array([1.5, -0.5, -1.2, 0.2] * 3, dtype=np.float64)
    y_sadd = 10.0 + 0.5 * t_idx + seas_pat + np.array([0.1, -0.05, 0.02, -0.08, 0.04, -0.02, 0.06, -0.04, 0.01, -0.03, 0.05, -0.01])
    y_smul = (10.0 + 0.4 * t_idx) * np.array([1.2, 0.9, 0.8, 1.1] * 3, dtype=np.float64)
    sd_add = seasonal_decompose(y_sadd, model="additive", period=4)
    sd_mul = seasonal_decompose(y_smul, model="multiplicative", period=4)
    add_sm_case(
        "seasonal_decompose_add_mul",
        "statsmodels.tsa.seasonal.seasonal_decompose",
        "seasonal_decompose",
        {"y_add": arr(y_sadd, "f64"), "y_mul": arr(y_smul, "f64")},
        {
            "add_trend_inner": arr(np.asarray(sd_add.trend[2:10]), "f64"),
            "add_seasonal": arr(np.asarray(sd_add.seasonal), "f64"),
            "add_resid_inner": arr(np.asarray(sd_add.resid[2:10]), "f64"),
            "mul_trend_inner": arr(np.asarray(sd_mul.trend[2:10]), "f64"),
            "mul_seasonal": arr(np.asarray(sd_mul.seasonal), "f64"),
            "mul_resid_inner": arr(np.asarray(sd_mul.resid[2:10]), "f64"),
        },
        "seasonal_decompose(period=4, model='additive' & 'multiplicative') centered 2x4 MA trend, seasonal, and interior residuals.",
        options={"period": 4, "inner_start": 2, "inner_end": 10},
    )

    # 16. Sample ACF, PACF (Yule-Walker 'ywm'), and Ljung-Box Q statistics/p-values.
    y_ts = np.array([1.2, 2.1, 1.5, 2.4, 1.8, 2.7, 2.0, 2.9, 2.2, 3.1, 2.5, 3.3, 2.7, 3.5], dtype=np.float64)
    acf_v = acf(y_ts, nlags=5, fft=False)
    pacf_v = pacf(y_ts, nlags=5, method="ywm")
    lb_df = acorr_ljungbox(y_ts, lags=4)
    add_sm_case(
        "tsa_acf_pacf_ljung_box",
        "statsmodels.tsa.stattools.acf",
        "acf_pacf_ljung_box",
        {"y": arr(y_ts, "f64")},
        {
            "acf": arr(np.asarray(acf_v), "f64"),
            "pacf": arr(np.asarray(pacf_v), "f64"),
            "lb_stat": arr(lb_df["lb_stat"].to_numpy(dtype=np.float64), "f64"),
            "lb_pvalue": arr(lb_df["lb_pvalue"].to_numpy(dtype=np.float64), "f64"),
        },
        "acf(y, nlags=5, fft=False), pacf(y, nlags=5, method='ywm'), and acorr_ljungbox(y, lags=4).",
        options={"nlags": 5, "lb_lags": 4},
    )

    # 17. Augmented Dickey-Fuller (ADF) unit-root test statistic (`c` and `ct`).
    adf_c = adfuller(y_ts, maxlag=1, autolag=None, regression="c", result_object=False)
    adf_ct = adfuller(y_ts, maxlag=1, autolag=None, regression="ct", result_object=False)
    add_sm_case(
        "tsa_adfuller_const",
        "statsmodels.tsa.stattools.adfuller",
        "adfuller",
        {"y": arr(y_ts, "f64")},
        {
            "c_stat": scalar(float(adf_c[0]), "f64"),
            "c_used_lag": int(adf_c[2]),
            "c_nobs": int(adf_c[3]),
            "ct_stat": scalar(float(adf_ct[0]), "f64"),
            "ct_used_lag": int(adf_ct[2]),
            "ct_nobs": int(adf_ct[3]),
        },
        "adfuller(y, maxlag=1, autolag=None, regression='c' & 'ct') OLS t-statistics and effective sample counts.",
        options={"lags": 1},
        int_keys={"c_used_lag", "c_nobs", "ct_used_lag", "ct_nobs"},
    )

    # 18. Kaplan-Meier survival estimator with tied events/censoring and Greenwood standard errors.
    km_dur = np.array([1.0, 2.0, 2.0, 4.0, 5.0, 6.0, 8.0, 9.0], dtype=np.float64)
    km_evt = np.array([1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0], dtype=np.float64)
    km_queries = np.array([0.5, 1.0, 2.5, 4.0, 6.0, 8.5], dtype=np.float64)
    sf = SurvfuncRight(km_dur, km_evt)
    step_vals = np.array([1.0 if q < sf.surv_times[0] else float(sf.surv_prob[np.searchsorted(sf.surv_times, q, side="right") - 1]) for q in km_queries])
    med_idx = int(np.where(sf.surv_prob <= 0.5 + 1e-12)[0][0])
    add_sm_case(
        "kaplan_meier_right_censored",
        "statsmodels.duration.survfunc.SurvfuncRight",
        "kaplan_meier",
        {"durations": arr(km_dur, "f64"), "events": arr(km_evt, "f64"), "queries": arr(km_queries, "f64")},
        {
            "event_times": arr(np.asarray(sf.surv_times, dtype=np.float64), "f64"),
            "event_survival": arr(np.asarray(sf.surv_prob, dtype=np.float64), "f64"),
            "event_bse": arr(np.asarray(sf.surv_prob_se, dtype=np.float64), "f64"),
            "event_at_risk": arr(np.asarray(sf.n_risk, dtype=np.float64), "f64"),
            "event_counts": arr(np.asarray(sf.n_events, dtype=np.float64), "f64"),
            "step_curve": arr(step_vals, "f64"),
            "median_survival": scalar(float(sf.surv_times[med_idx]), "f64"),
        },
        "SurvfuncRight(durations, events) Kaplan-Meier survival probabilities, Greenwood SE, risk sets, step evaluation, and median.",
    )

    # 19. Cox proportional hazards regression (Breslow ties) on right-censored data.
    cox_dur = np.array([1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], dtype=np.float64)
    cox_evt = np.array([1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0], dtype=np.float64)
    cox_exog = np.array(
        [
            [1.2, 0.5],
            [0.8, -0.3],
            [1.5, 0.2],
            [-0.2, 1.1],
            [0.4, -0.7],
            [-0.6, 0.4],
            [0.1, -0.9],
            [-1.1, 0.8],
            [-0.8, -0.2],
            [-1.4, 0.3],
            [-1.7, -0.6],
            [-2.0, 1.0],
        ],
        dtype=np.float64,
    )
    cox_new = np.array([[0.0, 0.0], [1.0, -0.5]], dtype=np.float64)
    cox_res = PHReg(cox_dur, cox_exog, status=cox_evt, ties="breslow").fit()
    cox_params = np.asarray(cox_res.params, dtype=np.float64)
    cox_ci = np.asarray(cox_res.conf_int(alpha=0.05), dtype=np.float64)
    cox_null_ll = float(cox_res.model.loglike(np.zeros(cox_exog.shape[1], dtype=np.float64)))
    cox_lr_stat = float(2.0 * (float(cox_res.llf) - cox_null_ll))
    cox_lr_pval = float(chi2.sf(cox_lr_stat, df=cox_exog.shape[1]))
    bh_times = np.asarray(cox_res.baseline_cumulative_hazard[0][0], dtype=np.float64)
    bh_sm_shifted = np.asarray(cox_res.baseline_cumulative_hazard[0][1], dtype=np.float64)
    # Right-continuous Breslow baseline cumulative hazard H_0(t_j) at distinct event times
    # (verified to match statsmodels PHReg baseline_cumulative_hazard increments to 1e-13).
    cox_risk = np.exp(cox_exog @ cox_params)
    breslow_ch_list = []
    ch_acc = 0.0
    for t_val in bh_times:
        d_cnt = float(np.sum((cox_dur == t_val) & (cox_evt == 1.0)))
        r_sum = float(np.sum(cox_risk[cox_dur >= t_val]))
        ch_acc += d_cnt / r_sum
        breslow_ch_list.append(ch_acc)
    breslow_ch = np.asarray(breslow_ch_list, dtype=np.float64)
    assert np.allclose(breslow_ch[:-1], bh_sm_shifted[1:], rtol=1e-13, atol=1e-14)
    cox_rr = np.asarray(cox_res.predict(exog=cox_new, pred_type="hr").predicted_values, dtype=np.float64)
    cox_surv = np.exp(-np.outer(cox_rr, breslow_ch))
    add_sm_case(
        "coxph_breslow_right_censored",
        "statsmodels.duration.hazard_regression.PHReg",
        "coxph_breslow",
        {
            "durations": arr(cox_dur, "f64"),
            "events": arr(cox_evt, "f64"),
            "exog": arr(cox_exog, "f64"),
            "exog_new": arr(cox_new, "f64"),
        },
        {
            "params": arr(cox_params, "f64"),
            "bse": arr(np.asarray(cox_res.bse, dtype=np.float64), "f64"),
            "zvalues": arr(np.asarray(cox_res.tvalues, dtype=np.float64), "f64"),
            "pvalues": arr(np.asarray(cox_res.pvalues, dtype=np.float64), "f64"),
            "hazard_ratios": arr(np.exp(cox_params), "f64"),
            "conf_lower": arr(cox_ci[:, 0], "f64"),
            "conf_upper": arr(cox_ci[:, 1], "f64"),
            "loglik": scalar(float(cox_res.llf), "f64"),
            "null_loglik": scalar(cox_null_ll, "f64"),
            "lr_stat": scalar(cox_lr_stat, "f64"),
            "lr_pvalue": scalar(cox_lr_pval, "f64"),
            "baseline_times": arr(bh_times, "f64"),
            "baseline_cum_hazard": arr(breslow_ch, "f64"),
            "relative_risk": arr(cox_rr, "f64"),
            "survival": arr(cox_surv, "f64"),
        },
        "PHReg(durations, exog, status=events, ties='breslow').fit() on 12-subject right-censored dataset with tied events/censorings.",
        options={"alpha": 0.05},
        tol={"rtol": 1e-7, "atol": 1e-8},
    )

    # 20. SARIMAX(1,0,1) exact state-space Kalman filter MLE and 4-step forecast.
    y_arma = np.array(
        [
            0.52, 0.89, 1.14, 0.41, -0.35, -0.78, -0.22, 0.63, 0.91, 0.48,
            -0.19, -0.64, -0.85, -0.31, 0.44, 1.02, 0.77, 0.15, -0.49, -0.72,
            -0.14, 0.58, 0.84, 0.39, -0.26, -0.68, -0.41, 0.27, 0.79, 0.93,
            0.34, -0.29, -0.74, -0.38, 0.21, 0.66,
        ],
        dtype=np.float64,
    )
    sx_res = SARIMAX(
        y_arma,
        order=(1, 0, 1),
        trend="n",
        enforce_stationarity=True,
        enforce_invertibility=True,
    ).fit(disp=False, method="bfgs", gtol=1e-10, maxiter=400)
    sx_fc = sx_res.get_forecast(steps=4)
    sx_ci = np.asarray(sx_fc.conf_int(alpha=0.05), dtype=np.float64)
    add_sm_case(
        "sarimax_kalman_ar1_ma1_forecast",
        "statsmodels.tsa.statespace.sarimax.SARIMAX",
        "sarimax_kalman",
        {"y": arr(y_arma, "f64")},
        {
            "params": arr(np.asarray(sx_res.params, dtype=np.float64), "f64"),
            "sigma2": scalar(float(sx_res.params[-1]), "f64"),
            "loglik": scalar(float(sx_res.llf), "f64"),
            "aic": scalar(float(sx_res.aic), "f64"),
            "bic": scalar(float(sx_res.bic), "f64"),
            "innovations": arr(np.asarray(sx_res.filter_results.forecasts_error[0], dtype=np.float64), "f64"),
            "innovation_variances": arr(np.asarray(sx_res.filter_results.forecasts_error_cov[0, 0], dtype=np.float64), "f64"),
            "forecast_mean": arr(np.asarray(sx_fc.predicted_mean, dtype=np.float64), "f64"),
            "forecast_se": arr(np.asarray(sx_fc.se_mean, dtype=np.float64), "f64"),
            "forecast_lower": arr(sx_ci[:, 0], "f64"),
            "forecast_upper": arr(sx_ci[:, 1], "f64"),
        },
        "SARIMAX(y, order=(1, 0, 1), trend='n') exact state-space Kalman filter MLE, innovations, and 4-step forecast with 95% intervals.",
        options={"p": 1, "d": 0, "q": 1, "sp": 0, "sd": 0, "sq": 0, "s": 0, "include_constant": False, "steps": 4, "alpha": 0.05},
        tol={"rtol": 1e-4, "atol": 1e-5},
    )

    # 21. VAR(2) with constant trend on a deterministic 3-variable system.
    var_rng = np.random.default_rng(20261228)
    var_T = 48
    var_k = 3
    var_A1 = np.array([[0.45, 0.10, -0.08], [-0.12, 0.40, 0.15], [0.05, -0.10, 0.50]], dtype=np.float64)
    var_A2 = np.array([[0.10, -0.05, 0.04], [0.08, 0.12, -0.06], [-0.04, 0.09, 0.15]], dtype=np.float64)
    var_c = np.array([0.6, -0.3, 0.2], dtype=np.float64)
    var_Y = np.zeros((var_T, var_k), dtype=np.float64)
    var_Y[0] = [1.0, 0.5, -0.4]
    var_Y[1] = [0.8, 0.3, -0.1]
    for t in range(2, var_T):
        var_Y[t] = var_c + var_A1 @ var_Y[t - 1] + var_A2 @ var_Y[t - 2] + var_rng.normal(0.0, 0.15, var_k)
    var_res = VAR(var_Y).fit(2, trend="c")
    var_fc = np.asarray(var_res.forecast(var_Y[-2:], steps=5), dtype=np.float64)
    var_fi = var_res.forecast_interval(var_Y[-2:], steps=5, alpha=0.05)
    var_comp = comp_matrix(var_res.coefs)
    var_moduli = np.sort(np.abs(np.linalg.eigvals(var_comp)))
    add_sm_case(
        "var_fit_two_lags_forecast",
        "statsmodels.tsa.vector_ar.var_model.VAR",
        "var_fit_two_lags_forecast",
        {"Y": arr(var_Y, "f64"), "y_init": arr(var_Y[-2:], "f64")},
        {
            "params": arr(var_res.params, "f64"),
            "sigma_u": arr(var_res.sigma_u, "f64"),
            "sigma_u_mle": arr(var_res.sigma_u_mle, "f64"),
            "llf": scalar(float(var_res.llf), "f64"),
            "aic": scalar(float(var_res.aic), "f64"),
            "bic": scalar(float(var_res.bic), "f64"),
            "hqic": scalar(float(var_res.hqic), "f64"),
            "fpe": scalar(float(var_res.fpe), "f64"),
            "resid": arr(var_res.resid, "f64"),
            "fittedvalues": arr(var_res.fittedvalues, "f64"),
            "forecast_mean": arr(var_fc, "f64"),
            "forecast_lower": arr(var_fi.forc_lower, "f64"),
            "forecast_upper": arr(var_fi.forc_upper, "f64"),
            "companion_matrix": arr(var_comp, "f64"),
            "root_moduli": arr(var_moduli, "f64"),
            "is_stable": scalar(1 if var_res.is_stable() else 0, "i64"),
        },
        "VAR(Y).fit(2, trend='c') OLS params, sigma_u/sigma_u_mle, Gaussian loglik, Luetkepohl AIC/BIC/HQIC/FPE, residuals, fitted values, 5-step forecast with 95% intervals, companion matrix, and sorted root moduli.",
        options={"lags": 2, "trend": "c", "steps": 5, "alpha": 0.05},
        int_keys={"is_stable"},
    )

    # 22. Impulse responses and forecast error variance decomposition.
    var_ir = var_res.irf(6)
    var_fevd = var_res.fevd(5)
    add_sm_case(
        "var_irf_fevd",
        "statsmodels.tsa.vector_ar.var_model.VARResults.irf",
        "var_irf_fevd",
        {"Y": arr(var_Y, "f64")},
        {
            "irfs": arr(np.asarray(var_ir.irfs, dtype=np.float64).reshape(-1), "f64"),
            "orth_irfs": arr(np.asarray(var_ir.orth_irfs, dtype=np.float64).reshape(-1), "f64"),
            "cum_effects": arr(np.asarray(var_ir.cum_effects, dtype=np.float64).reshape(-1), "f64"),
            "orth_cum_effects": arr(np.asarray(var_ir.orth_cum_effects, dtype=np.float64).reshape(-1), "f64"),
            "fevd": arr(np.asarray(var_fevd.decomp, dtype=np.float64).reshape(-1), "f64"),
        },
        "VAR(Y).fit(2, trend='c').irf(6) MA coefficients, Cholesky-orthogonalized IRFs, cumulative effects, and fevd(5).decomp flattened in C order.",
        options={"lags": 2, "trend": "c", "irf_periods": 6, "fevd_periods": 5},
    )

    # 23-24. Lag order selection by AIC/BIC/HQIC/FPE for trend 'c' and trend 'n'.
    var2_rng = np.random.default_rng(77)
    var2_T = 60
    var2_Y = np.zeros((var2_T, 2), dtype=np.float64)
    var2_Y[0] = [0.3, -0.2]
    for t in range(1, var2_T):
        var2_Y[t] = 0.2 + np.array([[0.55, 0.1], [0.15, 0.45]]) @ var2_Y[t - 1] + var2_rng.normal(0.0, 0.2, 2)
    sel_c = VAR(var2_Y).select_order(maxlags=5, trend="c")
    add_sm_case(
        "var_select_order_trend_c",
        "statsmodels.tsa.vector_ar.var_model.VAR.select_order",
        "var_select_order_trend_c",
        {"Y": arr(var2_Y, "f64")},
        {
            "aic_scores": arr(np.asarray(sel_c.ics["aic"], dtype=np.float64), "f64"),
            "bic_scores": arr(np.asarray(sel_c.ics["bic"], dtype=np.float64), "f64"),
            "hqic_scores": arr(np.asarray(sel_c.ics["hqic"], dtype=np.float64), "f64"),
            "fpe_scores": arr(np.asarray(sel_c.ics["fpe"], dtype=np.float64), "f64"),
            "selected_aic": scalar(int(sel_c.aic), "i64"),
            "selected_bic": scalar(int(sel_c.bic), "i64"),
            "selected_hqic": scalar(int(sel_c.hqic), "i64"),
            "selected_fpe": scalar(int(sel_c.fpe), "i64"),
        },
        "VAR(Y).select_order(maxlags=5, trend='c') IC arrays for orders 0..5 on the common sample starting at lag 5 and selected orders.",
        options={"maxlags": 5, "trend": "c"},
        int_keys={"selected_aic", "selected_bic", "selected_hqic", "selected_fpe"},
    )
    sel_n = VAR(var2_Y).select_order(maxlags=5, trend="n")
    add_sm_case(
        "var_select_order_trend_n",
        "statsmodels.tsa.vector_ar.var_model.VAR.select_order",
        "var_select_order_trend_n",
        {"Y": arr(var2_Y, "f64")},
        {
            "aic_scores": arr(np.asarray(sel_n.ics["aic"], dtype=np.float64), "f64"),
            "bic_scores": arr(np.asarray(sel_n.ics["bic"], dtype=np.float64), "f64"),
            "hqic_scores": arr(np.asarray(sel_n.ics["hqic"], dtype=np.float64), "f64"),
            "fpe_scores": arr(np.asarray(sel_n.ics["fpe"], dtype=np.float64), "f64"),
            "selected_aic": scalar(int(sel_n.aic), "i64"),
            "selected_bic": scalar(int(sel_n.bic), "i64"),
            "selected_hqic": scalar(int(sel_n.hqic), "i64"),
            "selected_fpe": scalar(int(sel_n.fpe), "i64"),
        },
        "VAR(Y).select_order(maxlags=5, trend='n') IC arrays for orders 1..5 and selected orders.",
        options={"maxlags": 5, "trend": "n"},
        int_keys={"selected_aic", "selected_bic", "selected_hqic", "selected_fpe"},
    )

    # 25. Deterministic trends 'ct' and 'ctt': params, forecasts, and intervals.
    var3_Y = np.zeros((26, 2), dtype=np.float64)
    var3_Y[0] = [1.0, 0.2]
    for t in range(1, 26):
        var3_Y[t] = (
            0.4
            + 0.1 * (t + 1)
            + np.array([[0.5, 0.05], [-0.05, 0.35]]) @ var3_Y[t - 1]
            + var2_rng.normal(0.0, 0.1, 2)
        )
    rct = VAR(var3_Y).fit(1, trend="ct")
    rctt = VAR(var3_Y).fit(1, trend="ctt")
    fict = rct.forecast_interval(var3_Y[-1:], steps=4, alpha=0.05)
    fictt = rctt.forecast_interval(var3_Y[-1:], steps=4, alpha=0.05)
    add_sm_case(
        "var_trend_ct_and_ctt",
        "statsmodels.tsa.vector_ar.var_model.VAR",
        "var_trend_ct_and_ctt",
        {"Y": arr(var3_Y, "f64"), "y_init": arr(var3_Y[-1:], "f64")},
        {
            "ct_params": arr(rct.params, "f64"),
            "ct_forecast": arr(np.asarray(fict.point_forecast, dtype=np.float64), "f64"),
            "ct_lower": arr(np.asarray(fict.forc_lower, dtype=np.float64), "f64"),
            "ct_upper": arr(np.asarray(fict.forc_upper, dtype=np.float64), "f64"),
            "ctt_params": arr(rctt.params, "f64"),
            "ctt_forecast": arr(np.asarray(fictt.point_forecast, dtype=np.float64), "f64"),
            "ctt_lower": arr(np.asarray(fictt.forc_lower, dtype=np.float64), "f64"),
            "ctt_upper": arr(np.asarray(fictt.forc_upper, dtype=np.float64), "f64"),
        },
        "VAR(Y).fit(1, trend='ct') and VAR(Y).fit(1, trend='ctt'): deterministic-term params plus 4-step forecasts and 95% intervals.",
        options={"lags": 1, "steps": 4, "alpha": 0.05},
    )

    # 26. GEE (Gaussian / Identity, Exchangeable working correlation) with Liang-Zeger sandwich covariance.
    gee_groups = np.repeat(np.arange(8, dtype=np.float64), 4)
    gee_t = np.tile(np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64), 8)
    gee_x1 = np.array(
        [
            -1.1, 0.4, 1.2, -0.5,
            0.8, -0.9, -0.3, 0.4,
            -0.6, 1.3, -0.2, -0.5,
            1.0, -0.4, -1.2, 0.6,
            -0.7, -0.3, 1.4, -0.4,
            0.5, 1.1, -0.8, -0.8,
            -1.3, 0.2, 0.7, 0.4,
            0.9, -1.0, 0.3, -0.2,
        ],
        dtype=np.float64,
    )
    gee_X = np.column_stack([gee_x1, gee_t])
    gee_Xd = sm.add_constant(gee_X, has_constant="add")
    gee_u0 = np.array([1.15, -0.90, 0.65, -1.20, 0.80, -0.55, 0.40, -0.35], dtype=np.float64)
    gee_eps = np.array(
        [
            0.14, -0.18, 0.21, -0.11,
            -0.15, 0.23, -0.09, 0.12,
            0.19, -0.14, 0.08, -0.22,
            -0.10, 0.16, -0.20, 0.17,
            0.13, -0.19, 0.15, -0.08,
            -0.21, 0.11, 0.18, -0.13,
            0.09, -0.16, 0.22, -0.15,
            -0.12, 0.20, -0.11, 0.14,
        ],
        dtype=np.float64,
    )
    gee_y = 2.0 + 1.25 * gee_x1 - 0.45 * gee_t + gee_u0[gee_groups.astype(int)] + gee_eps
    gee_X_new = np.array([[-0.5, 0.0], [0.25, 1.5], [1.0, 3.0]], dtype=np.float64)
    gee_res = GEE(
        gee_y,
        gee_Xd,
        groups=gee_groups,
        family=sm.families.Gaussian(),
        cov_struct=Exchangeable(),
    ).fit(maxiter=200, ctol=1e-12)
    gee_ci = np.asarray(gee_res.conf_int(alpha=0.05), dtype=np.float64)
    gee_pred = np.asarray(gee_res.predict(sm.add_constant(gee_X_new, has_constant="add")), dtype=np.float64)
    add_sm_case(
        "gee_exchangeable_gaussian",
        "statsmodels.genmod.generalized_estimating_equations.GEE",
        "gee_exchangeable_gaussian",
        {
            "X": arr(gee_X, "f64"),
            "y": arr(gee_y, "f64"),
            "groups": arr(gee_groups, "f64"),
            "X_new": arr(gee_X_new, "f64"),
        },
        {
            "params": arr(np.asarray(gee_res.params, dtype=np.float64), "f64"),
            "bse": arr(np.asarray(gee_res.bse, dtype=np.float64), "f64"),
            "naive_bse": arr(np.sqrt(np.diag(np.asarray(gee_res.cov_naive, dtype=np.float64))), "f64"),
            "zvalues": arr(np.asarray(gee_res.tvalues, dtype=np.float64), "f64"),
            "pvalues": arr(np.asarray(gee_res.pvalues, dtype=np.float64), "f64"),
            "conf_lower": arr(gee_ci[:, 0], "f64"),
            "conf_upper": arr(gee_ci[:, 1], "f64"),
            "cov_params": arr(np.asarray(gee_res.cov_robust, dtype=np.float64), "f64"),
            "scale": scalar(float(gee_res.scale), "f64"),
            "dep_param": scalar(float(gee_res.cov_struct.dep_params), "f64"),
            "predict": arr(gee_pred, "f64"),
        },
        "GEE(y, add_constant(X), groups=groups, family=Gaussian(), cov_struct=Exchangeable()).fit(maxiter=200, ctol=1e-12) on 8x4 clustered dataset.",
        options={"family": "Gaussian", "link": "Identity", "cov_struct": "Exchangeable", "add_intercept": True, "alpha": 0.05},
        tol={"rtol": 1e-8, "atol": 1e-10},
    )

    # 27. MixedLM random-intercept REML on the 8x4 clustered dataset.
    mlm_res = MixedLM(gee_y, gee_Xd, groups=gee_groups).fit(reml=True, method="powell")
    p_fe = gee_Xd.shape[1]
    mlm_ci = np.asarray(mlm_res.conf_int(alpha=0.05)[:p_fe], dtype=np.float64)
    mlm_re = np.array([[float(mlm_res.random_effects[float(g)].iloc[0])] for g in range(8)], dtype=np.float64)
    mlm_pred = np.asarray(sm.add_constant(gee_X_new, has_constant="add") @ np.asarray(mlm_res.fe_params, dtype=np.float64), dtype=np.float64)
    add_sm_case(
        "mixedlm_random_intercept_reml",
        "statsmodels.regression.mixed_linear_model.MixedLM",
        "mixedlm_random_intercept_reml",
        {
            "X": arr(gee_X, "f64"),
            "y": arr(gee_y, "f64"),
            "groups": arr(gee_groups, "f64"),
            "X_new": arr(gee_X_new, "f64"),
        },
        {
            "fe_params": arr(np.asarray(mlm_res.fe_params, dtype=np.float64), "f64"),
            "bse_fe": arr(np.asarray(mlm_res.bse_fe, dtype=np.float64), "f64"),
            "zvalues": arr(np.asarray(mlm_res.tvalues[:p_fe], dtype=np.float64), "f64"),
            "pvalues": arr(np.asarray(mlm_res.pvalues[:p_fe], dtype=np.float64), "f64"),
            "conf_lower": arr(mlm_ci[:, 0], "f64"),
            "conf_upper": arr(mlm_ci[:, 1], "f64"),
            "cov_re": arr(np.asarray(mlm_res.cov_re, dtype=np.float64), "f64"),
            "scale": scalar(float(mlm_res.scale), "f64"),
            "llf": scalar(float(mlm_res.llf), "f64"),
            "random_effects": arr(mlm_re, "f64"),
            "predict": arr(mlm_pred, "f64"),
        },
        "MixedLM(y, add_constant(X), groups=groups).fit(reml=True, method='powell') random-intercept REML fit, BLUP random effects, and marginal predictions.",
        options={"add_intercept": True, "reml": True, "alpha": 0.05},
        tol={"rtol": 1e-6, "atol": 1e-7},
    )
    return out


def main() -> int:
    import gen_p1_v2

    count = write_module_fixtures("statsmodels", build() + gen_p1_v2.statsmodels_p1_fixtures())
    print(f"[statsmodels] wrote {count} fixtures (statsmodels {VERSION})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
