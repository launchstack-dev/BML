# `bml.linalg` scorecard

- Upstream reference: `numpy.linalg` and `scipy.linalg`.
- Pinned oracle versions: NumPy `2.5.5` and SciPy `1.18.1` (`reference/.venv`).
- Blood package state: built with **46 passing unit tests** and **17 NumPy/SciPy cassettes** (`linalg/*`).
- Comparator and cassettes: [parity README](README.md).

## Comparator notes

Factorizations follow non-identifiability rules: singular values for SVD, sorted eigenvalues for symmetric (`eigh`) and general non-symmetric (`eig`, including complex-conjugate pairs `(re, im)` sorted deterministically) problems, and `P A = L U` reconstruction and pivot structure for partial-pivot LU. Rank-deficient least squares and Moore-Penrose pseudo-inverse use SVD singular-value cutoff `rcond * sigma_max`. Matrix exponential `expm` uses scaling-and-squaring with Pade approximants. Matrix square root `sqrtm` uses real Schur decomposition (`schur`) with the Bjorck-Hammarling triangular Sylvester recursion, matrix logarithm `logm` uses real Schur inverse scaling-and-squaring with the `[8/8]` diagonal Pade approximant in Gauss-Legendre partial fraction form and exact diagonal-block refresh, and `solve_sylvester` uses the Bartels-Stewart algorithm over real Schur factors for rectangular `A X + X B = Q`.

## API families

| API family | Status | Implementation | Oracle evidence (17 cassettes) |
| --- | --- | --- | --- |
| Dense linear solves (`solve`, `solve_matrix`) | adapted | built (f64 row-equilibrated partial-pivot Gaussian elimination) | `solve_3x3`, `solve_matrix_3x2` pass + row-scaling unit tests |
| Norms, determinant, log-determinant, inverse, rank, condition (`slogdet`, `det`, `inv`, Frobenius/1/inf norms, `cond_2`, `matrix_rank`) | adapted | built (`slogdet` `(sign, logabsdet)` avoids pivot-product overflow/underflow) | `det_3x3`, `inv_3x3`, `norms_3x2`, `lstsq_rank_deficient_pinv_rank` pass |
| LU, QR, Cholesky (`lu`, `perm_matrix`, `qr`, `qr_r_and_qty`, `cholesky`) | adapted | built (square and rectangular `lu`, Householder `qr` and Q-free `qr_r_and_qty`, lower `cholesky`) | `lu_square_and_rectangular`, `cholesky_3x3` pass + QR reconstruction/orthogonality unit tests |
| Symmetric, generalized symmetric-definite, and general eigendecomposition & SVD (`eigh`, `eigh_generalized`, `hessenberg`, `eig`, `svd`) | adapted | built (`eigh` Jacobi, `eigh_generalized` Cholesky reduction + back-solve with canonical sign rule, `eig` Hessenberg + Francis double-shift QR returning `Vec<(f64, f64)>`, reduced `svd`) | `eigh_values_3x3`, `eigh_generalized_spd_4x4`, `eig_real_nonsymmetric_4x4`, `eig_complex_conjugate_4x4`, `svd_singular_values_3x2` |
| Least squares and pseudo-inverse (`lstsq`, `lstsq_rcond`, `lstsq_matrix`, `pinv`) | adapted | built (SVD minimum-norm solver with residuals, rank, singular values) | `lstsq_overdetermined_and_matrix`, `lstsq_rank_deficient_pinv_rank` pass |
| Matrix exponential (`expm`) | parity | built (Higham scaling-and-squaring Pade `[13/13]`) | `expm_small_and_scaled` passes |
| Real Schur, matrix `sqrtm`/`logm`, and Sylvester solver (`schur`, `sqrtm`, `logm`, `solve_sylvester`) | adapted | built (`matfun.blood`: real Schur `A = Z T Z^T` with canonical 2x2 blocks, Bjorck-Hammarling `sqrtm`, inverse scaling-and-squaring `[8/8]` Gauss-Legendre Pade `logm`, rectangular Bartels-Stewart `solve_sylvester` covering continuous Lyapunov as `B = A^T`) | `sqrtm_and_logm_4x4`, `solve_sylvester_rect` + 5 `matfun_tests.blood` suites |

## Explicit exclusions

- Direct BLAS and LAPACK ABI wrappers (`get_lapack_funcs`, low-level overwrite flags).
- Object arrays and Python callbacks in decomposition routines.
- Compiled extension internals and vendor library bindings as public API.
- Formatted matrix printing or repr parity.
