# `bml.array` scorecard

- Upstream reference: NumPy `ndarray` semantics.
- Pinned oracle version: NumPy `2.5.5` (`reference/.venv`).
- Blood package state: built with **27 passing unit tests** and **61 NumPy 2.5.5 cassettes** (`array/*`), covering owned f32/f64 1D `Vector`, dense 2D `Array`, arbitrary-rank strided f64 `NdArray` views, arbitrary-rank complex f64 `ComplexNdArray`, `BoolNdArray` and `I64NdArray`, boolean mask indexing (`mask_select`, broadcasted `where_mask`), negative-wrapping integer fancy indexing (`take_flat`, `take_axis`), stable NaN-last `argsort_f64`, broadcasting, axis reductions, non-finite masks, cache-packed BLIS `6x8` `f64x4` SIMD FMA GEMM, and the official `blas` (`anomalyco/blood@v0.0.25`) `blas.Blas` service bridge (zero-alloc general `SimdBlas` and `blas.Ref`).
- Comparator and cassettes: [parity README](README.md).

## Comparator notes

Shape and dtype are exact. Default numeric tolerances (`f64.default`: `atol=1e-12, rtol=1e-9`; `f32.default`: `atol=1e-6, rtol=1e-5`) apply to floating values. `f32` matrix products accumulate inner products in `f64` before rounding to `f32`. Non-finite masks (`is_nan_mask`, `is_pos_inf_mask`, `is_neg_inf_mask`) compare exact positions. Complex `ComplexNdArray` cassettes compare real and imaginary `f64` components, modulus (`abs`), and phase (`angle`) against NumPy `complex128` outputs.

## API families

| API family | Status | Implementation | Oracle evidence (61 cassettes) |
| --- | --- | --- | --- |
| 1D f32/f64 `Vector` construction, arithmetic, reductions, finiteness | parity | built | unit tests + indirect coverage across linalg/sci/ml/statsmodels cassettes |
| 2D dense f32/f64 `Array` construction, access, `transpose`, `reshape`, builders | parity | built | `transpose_f64`, `transpose_f32` pass + unit tests |
| 2D elementwise arithmetic (`add`, `sub`, `mul`, `div`) & broadcasting | adapted | built (f32/f64 + mixed f64/f32 promotion) | 28 cassettes pass (`{add,sub,mul,div}_{f32,f64}_{same,bcast_row,bcast_col}` + `{add,sub,mul,div}_mixed_f64_f32`) |
| `matmul`, `matvec` (f32 and f64) | adapted | built (cache-packed BLIS `6x8` `f64x4` SIMD FMA kernels; streaming zero-alloc `f32 -> f64` panel packing preserves `f64` accumulation; shape-invariant IEEE-754 `NaN`/`Inf` propagation) | 4 cassettes pass (`matmul_f64`, `matmul_f32`, `matvec_f64`, `matvec_f32`) |
| `blas.Blas` service bridge (`matmul_blas`, `matvec_blas`, `dot_blas`, `SimdBlas`) | adapted | built (`source: .Blood` official `blas@v0.0.25`; exports pure-Blood zero-alloc general `SimdBlas` layer alongside `blas.Ref`, external callers may swap `blas.cblas.Live`) | `blas_bridge.blood` unit tests pass |
| 2D reductions (`sum`, `mean`, axis 0/1, `keepdims`) | adapted | built | 20 cassettes pass (`{sum,mean}_{f32,f64}_{all,all_keepdims,axis0,axis1,axis1_keepdims}`) |
| General N-D `NdArray`: strided views, `slice`, `slice_axis`, `permute`, `transpose`, `reshape`, `to_contiguous` | adapted | built (f64 arbitrary rank with offset + strides) | `ndarray_views_slice_permute_transpose` passes + 6 `ndarray_tests.blood` suites |
| N-D broadcasting arithmetic and arbitrary-axis reductions (`sum_axis`, `mean_axis`, `min_axis`, `max_axis`) | adapted | built (f64 `NdArray`) | `ndarray_broadcast_3d`, `ndarray_axis_reductions_3d` pass |
| Non-finite masks (`is_nan_mask`, `is_pos_inf_mask`, `is_neg_inf_mask`, `require_finite`) | parity | built | `ndarray_nonfinite_masks` passes |
| Boolean/integer N-D arrays (`BoolNdArray`, `I64NdArray`), comparisons, boolean mask indexing (`mask_select`, `where_mask`), integer fancy indexing (`take_flat`, `take_axis`), and stable `argsort_f64` | adapted | built (`fancy_index.blood`: logical `and`/`or`/`not`, scalar and broadcasted comparisons, negative wrap-around indexing, NaN-last stable merge argsort) | `ndarray_boolean_mask_and_where`, `ndarray_integer_take_and_argsort` cassettes + 4 `fancy_index_tests.blood` suites |
| Complex `NdArray` (`ComplexNdArray`) | adapted | built (`complex_ndarray.blood`: arbitrary-rank strided complex128 views, `from_re_im`/`from_ndarrays`/`from_real`/`from_pairs`/`full`/`zeros`/`ones`, broadcasted `add`/`sub`/`mul`/`div` with Smith scaling, `conj`/`abs`/`angle`/`real`/`imag`, `transpose`/`permute`/`reshape`, `matmul_2d`, `sum_all`, `sum_axis`) | `complex_ndarray_ops_and_matmul` + 5 `complex_ndarray_tests.blood` suites |
| Optional native GPU acceleration (`bml.gpu`) | adapted | built separately in `packages/gpu` (off by default, runtime `dlopen("libcuda.so.1")` PTX ISA 7.0 & 8.7 `sm_89` Tensor Cores via `bml.ptx`, zero-fork Blood->NVPTX64 kernels, linear `GpuSession`) | 15 `bml.gpu` tests verify `f64`/`f32`/`f16`/`bf16`/`fp8` kernels, `add`, `mul`, `relu`, `matmul`, multi-session isolation, lease fencing, and CPU fallback |

## Explicit exclusions

- Object dtype and ragged Python objects.
- NumPy C API and compiled extension modules.
- `ndarray` subclasses and `__array_function__` or `__array_ufunc__` dispatch hooks.
- NumPy pickle support, `np.matrix`, `np.vectorize`, and formatted repr parity.
- NumPy random streams (RNG parity uses `SplitMix64` known answers and deterministic fixtures).
