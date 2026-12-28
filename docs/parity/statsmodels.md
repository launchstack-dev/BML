# `bml.statsmodels` scorecard

- Upstream reference: `statsmodels` (`0.15.0`), using SciPy (`1.18.1`) and NumPy (`2.5.5`).
- Pinned oracle versions: statsmodels `0.15.0` (`reference/.venv-statsmodels`), SciPy `1.18.1`, and NumPy `2.5.5`.
- Blood package state: built with **52 passing unit tests** and **32 statsmodels 0.15.0 cassettes** (`statsmodels/*`).
- Comparator and cassettes: [parity README](README.md).

## Comparator notes

Fitted parameters, standard errors, t/z-statistics, two-sided p-values, confidence intervals, log-likelihood, deviance, AIC/BIC/HQIC/FPE, residuals, diagnostics, survival curves, Kalman filter innovations, VAR impulse responses/FEVD, and multi-step forecasts compare under family tolerances. Structured design matrices (`add_intercept: bool`) and typed enums (`GlmFamily`, `GlmLink`, `HcKind`, `ArTrend`, `VarTrend`, `IcKind`, `DecomposeMode`) replace formula strings. `CoxPHResults.baseline_cum_hazard` uses the standard right-continuous Breslow cumulative hazard `H_0(t_j) = sum_{l <= j} d_l / sum_{i in R(t_l)} exp(x_i^T beta)` at distinct observed event times (its increments match `PHReg(..., ties="breslow").baseline_cumulative_hazard` to `1e-13`).

## API families

| API family | Status | Implementation | Oracle evidence (32 cassettes) |
| --- | --- | --- | --- |
| OLS, WLS, GLS (`Ols`, `Wls`, `Gls`, `OlsResults`) | parity | built (Householder QR OLS, weighted whitening WLS, Cholesky whitening GLS with whitened-intercept-projected TSS/`R^2`/`F`; params, bse, t/p, CI, loglik, AIC/BIC) | 4 cassettes pass (`ols_intercept_true`, `ols_intercept_false`, `wls_intercept_true`, `gls_ar1_sigma`) + `Sigma`-scaling & WLS/GLS equivalence unit tests |
| General `Glm` with families, links, offsets, and exposure | adapted | built (`GlmFamily`: Gaussian, Binomial, Poisson, Gamma, InverseGaussian, NegativeBinomial; `GlmLink`: Identity, Logit, Probit, Log, Inverse; `fit`, `fit_offset`, `nb_moment_alpha`) | 8 cassettes pass (`glm_gaussian_identity`, `glm_binomial_logit`, `glm_binomial_probit`, `glm_poisson_log`, `glm_poisson_offset_exposure`, `glm_gamma_log`, `glm_inverse_gaussian`, `glm_negative_binomial_log`) |
| Discrete models (`Logit`, `Probit`, `Poisson`, `NegativeBinomial`) | adapted | built (IRLS with full `GlmResults` inference) | 3 cassettes pass (`logit_overlap`, `probit_overlap`, `poisson_log_link`) + general GLM discrete cassettes |
| Robust linear models & regularized OLS (`Rlm`, `RidgeOls`) | adapted | built (Huber-T IRLS with MAD scale estimation; closed-form `RidgeOls` with effective df) | `rlm_huber_mad` passes + unit tests |
| Regression diagnostics & robust covariance (`hat_diagonals`, standardized/studentized residuals, `cooks_distance`, `durbin_watson`, `jarque_bera`, `breusch_pagan`, `variance_inflation_factors`, `hc_covariance`/`hc_bse` `Hc0`..`Hc3`) | parity | built (whitened estimation-space diagnostics and Breusch-Pagan for WLS and GLS) | 3 cassettes pass (`diagnostics_influence`, `diagnostics_dw_jb_bp_vif`, `diagnostics_hc0_to_hc3`) + weighted leverage/LOO unit tests |
| Time series (`AutoReg` + `ar_select_order` + Wold interval forecasts, `SimpleExpSmoothing`, `Holt`, `seasonal_decompose`, `acf`, `pacf`, `ljung_box`, `adfuller` with MacKinnon critical/p-values) | adapted | built | 5 cassettes pass (`autoreg_ar2_forecast`, `exp_smoothing_ses_and_holt`, `seasonal_decompose_add_mul`, `tsa_acf_pacf_ljung_box`, `tsa_adfuller_const`) |
| State-space `KalmanFilter` & `Sarimax` (`(p, d, q)(P, D, Q, s)` with optional constant trend, Smith Lyapunov doubling, PACF/Jones stationarity transform, concentrated BFGS + Nelder-Mead MLE, integrated interval forecasts) | adapted | built (`KalmanFilter`, `KalmanFilterResults`, `KalmanForecast`, `solve_discrete_lyapunov`, `Sarimax`, `SarimaxResults`) | `sarimax_kalman_ar1_ma1_forecast` cassette + 5 unit tests (local-level analytical check, Lyapunov check, ARMA(1,1) oracle cross-check, ARIMA(1,1,1)/seasonal/constant, direct KalmanFilter parity) |
| Survival analysis (`KaplanMeier` with Greenwood SEs/quantiles, `CoxPH` Breslow ties with damped Newton-Raphson, baseline cumulative hazard, relative risk & survival prediction) | parity | built (`KaplanMeier`, `KaplanMeierResults`, `CoxPH`, `CoxPHResults`) | `kaplan_meier_right_censored` and `coxph_breslow_right_censored` cassettes + 5 unit tests |
| Sealed model persistence (`OlsResults.to_bytes`/`from_bytes`, `GlmResults.to_bytes`/`from_bytes`, magic `BMSM` v1 inside `BML1`) | adapted | built (pickle-free CRC-32 envelope) | `codec_tests.blood` round-trip/corruption tests + `bml.examples` reload check |
| Vector autoregression (`Var` with `VarTrend` `n`/`c`/`ct`/`ctt`, Luetkepohl AIC/BIC/HQIC/FPE `select_order`, multi-step forecasts and Gaussian forecast intervals, companion matrix/stability/root moduli, non-orthogonal + Cholesky-orthogonal IRF/cumulative IRF, FEVD) | parity | built (`Var`, `VarTrend`, `VarResults`, `VarOrderSelection`, `VarForecastInterval`, `VarIrf`, `VarFevd`) | 5 cassettes pass (`var_fit_two_lags_forecast`, `var_irf_fevd`, `var_select_order_trend_c`, `var_select_order_trend_n`, `var_trend_ct_and_ctt`) + 3 unit tests |
| Patsy / R-style formula strings and summary ASCII art | excluded | replaced by typed design matrices and result accessors | intentional exclusion |
| GEE, mixed linear models | pending | not started | none yet |

## Explicit exclusions

- Formula strings and Patsy integration.
- Pickle serialization, plotting, and formatted summary text parity.
- Python callbacks in IRLS/optimization loops, object arrays, and warning message strings.
