# `bml.sci` scorecard

- Upstream reference: SciPy (`scipy.special`, `scipy.stats`, `scipy.integrate`, `scipy.optimize`, `scipy.interpolate`, `scipy.fft`, `scipy.signal`, `scipy.spatial`, `scipy.sparse`, `scipy.ndimage`).
- Pinned oracle versions: SciPy `1.18.1` and NumPy `2.5.5` (`reference/.venv`).
- Blood package state: built with **62 passing unit tests** (`0` lint findings) and **51 SciPy/NumPy cassettes** (`sci/*`: 48 existing conformance cassettes plus 3 extension cassettes `ndimage_gaussian_uniform_2d`, `linprog_ub_eq_bounds`, `solve_ivp_bdf_stiff`).
- Comparator and cassettes: [parity README](README.md).

## Comparator notes

Because Blood 0.0.26 closures are call-site literals that cannot be stored inside structs, `bml.sci` exposes both higher-order call-site functions (`brentq`, `minimize_scalar_golden`, `nelder_mead`, `minimize_lbfgsb`, `minimize_lbfgsb_with`, `minimize_lbfgsb_fd`, `quad`, `solve_ivp_rk4`, `solve_ivp_bdf_rhs`, `solve_ivp_bdf_try_rhs`) and storable closed specification enums (`ScalarFn`, `OdeSystem`) where needed. FFT supports exact radix-2 Cooley-Tukey and general non-power-of-two lengths via Bluestein's chirp-z algorithm.

## API families

| API family | Status | Implementation | Oracle evidence (51 cassettes) |
| --- | --- | --- | --- |
| Special and incomplete functions (`sigmoid`, `softplus`, `log_sigmoid`, `lgamma`, `lbeta`, `logsumexp`, `softmax`, `log_softmax`, `normal_{pdf,cdf,ppf,logcdf}`, regularized incomplete beta/gamma, Student-t/chi2/F CDF and PPF) | adapted | built | 12 cassettes pass (`expit_basic`, `softplus_basic`, `logsumexp_basic`, `softmax_basic`, `log_softmax_basic`, `gammaln_basic`, `normal_{pdf,cdf,ppf,logcdf}_basic`, `incomplete_beta_gamma`, `student_t_chi2_f_dists`) |
| Probability distributions (`Normal`, `StudentT`, `ChiSquare`, `Exponential`, `GammaDist`, `BetaDist`, `PoissonDist`, `BinomialDist`) and descriptive stats (`describe`, `quantile`, `covariance`, `correlation`, `zscore`) | adapted | built (`pdf`/`pmf`, `logpdf`/`logpmf`, `cdf`, `ppf`, `mean`, `var`, `SplitMix64` `sample`) | 6 cassettes pass (`dist_student_t_and_chisquare`, `dist_expon_gamma_beta`, `dist_poisson_and_binomial`, `describe_basic`, `quantile_linear`, `covariance_correlation`) |
| Hypothesis tests (`ttest_1samp`, `ttest_ind` Student/Welch, `chi2_contingency`, `ks_1samp`, `mannwhitneyu`) | adapted | built | 3 cassettes pass (`hypothesis_ttest_1samp_and_ind`, `hypothesis_chi2_contingency`, `hypothesis_ks_1samp_and_mannwhitneyu`) |
| Integration and explicit/implicit ODEs (`integrate_trapezoid`, `cumulative_trapezoid`, `integrate_simpson`, adaptive `quad`/`quad_fn`, `solve_ivp_rk4`, stiff variable-order `BDF1..=5` `solve_ivp_bdf`/`solve_ivp_bdf_eval`/`solve_ivp_bdf_rhs`/`solve_ivp_bdf_try_rhs` with Nordsieck dense output, cached-Jacobian + cached-LU Newton reuse, and direct typed error propagation) | adapted | built | 5 cassettes pass (`integrate_trapezoid_nonuniform`, `integrate_simpson_uniform`, `quad_adaptive_simpson`, `solve_ivp_rk4_systems`, `solve_ivp_bdf_stiff`) + Robertson/Van der Pol/typed-error unit tests |
| Optimization, root finding, and linear/mixed-integer programming (`brentq`/`brentq_fn`, `minimize_scalar_golden`, `nelder_mead`, box-constrained L-BFGS-B `minimize_lbfgsb`/`minimize_lbfgsb_with`/`minimize_lbfgsb_fd`, SVD `least_squares`, two-phase primal Simplex `linprog`, Revised Dual Simplex `linprog_dual_simplex`, primal-dual Mehrotra predictor-corrector interior-point `linprog_ipm`, `linprog_with_method`, branch-and-bound MILP `linprog_mip`) | adapted | built | 6 cassettes pass (`brentq_roots`, `minimize_scalar_golden_quartic`, `nelder_mead_quadratic_2d`, `least_squares_overdetermined`, `least_squares_underdetermined`, `linprog_ub_eq_bounds`) + 8D Rosenbrock/KKT L-BFGS-B and 64x64 coupled LP unit tests |
| Interpolation and polynomial fit (`interp_linear`, `interp1d_linear` with boundary modes, `CubicSpline` natural/not-a-knot + derivatives, `polyfit_eval`) | adapted | built | 4 cassettes pass (`interp_linear_interior`, `interp1d_linear_boundaries`, `cubic_spline_natural_and_not_a_knot`, `polyfit_eval_deg2`) |
| FFT and convolution (`Complex`, `FftPlan`, `fft_complex`, `ifft_complex`, `fft`, `ifft_real`, `fft_magnitudes`, `convolve`) | parity | built (SoA SIMD radix-2 + modular-phase Bluestein `O(n log n)` arbitrary-N) | 4 cassettes pass (`fft_complex_4`, `fft_pow2_8`, `fft_nonpow2_6`, `convolve_full`) + prime-length unit tests |
| Signal processing (`convolve_mode`, `correlate`, `hann`/`hamming`/`blackman`, IIR/FIR `lfilter`, `periodogram`, `welch`) | adapted | built | 4 cassettes pass (`signal_convolve_correlate_modes`, `signal_windows_hann_hamming_blackman`, `signal_lfilter_iir`, `signal_periodogram_and_welch`) |
| Sparse CSR matrices and iterative solvers (`Csr` from COO/dense, transpose, add/sub, matvec, matmat, `solve_cg`) | adapted | built (zero-allocation 4-buffer SIMD `solve_cg`) | 4 cassettes pass (`csr_from_coo_canonical`, `csr_transpose_arith`, `csr_matvec_matmat`, `csr_solve_cg`) |
| Spatial distances, `KDTree`, and `BallTree` neighbor search (`pdist`, `squareform`, `cdist`, `spatial_knn`, `KDTree.{build,new,query_k,query_radius}`, `BallTree.{build,new,query_k,query_radius}` across Euclidean/SqEuclidean/Manhattan/Chebyshev; Cosine in `pdist`/`cdist`/`spatial_knn`) | adapted | built | 2 cassettes pass (`spatial_pdist_cdist_metrics`, `spatial_knn_euclidean_manhattan`) + bit-for-bit `500x8` brute-force parity unit tests |
| 2-D image filtering (`ndimage`: `BorderMode.{Reflect, Nearest, Constant, Wrap}`, `gaussian_filter_2d`, `uniform_filter_2d`, `sobel_2d`, `median_filter_2d`) | adapted | built | 1 cassette passes (`ndimage_gaussian_uniform_2d`) |

## Explicit exclusions

- Cython, `LowLevelCallable`, Fortran/C ABI wrappers, and compiled extension internals.
- Storable heap-allocated closures in structs (replaced by call-site closures and closed `ScalarFn`/`OdeSystem` enums).
- Object arrays, deprecated legacy SciPy aliases, plotting, and formatted repr parity.
