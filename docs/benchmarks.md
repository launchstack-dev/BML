# Benchmarks

All timings in this document are verified engineering baselines measured in strict compliance with [benchmark-policy.md](benchmark-policy.md). Correctness was verified first via `bash tools/stage1-e2e.sh` (**442/442 workspace unit tests** = `423` pure-Blood incl. `135` `bml.ml`, `4` `bml.ptx` + `19` opt-in `bml.gpu`, **311/311 oracle conformance cassettes**, all standalone examples and sealed binary reloads passed) and the 11-package CI `blood lint` gate (**0 lint findings** across `core`, `array`, `linalg`, `sci`, `statsmodels`, `ml`, `vision`, `audio`, `ptx`, `gpu`, `examples`). Pure-Blood CPU results and optional `bml.gpu` CUDA PTX results are reported separately; default `bml.*` builds and `bml.ptx` never link or require CUDA or native libraries (`DT_NEEDED = [libc.so.6]`). See [gpu-architecture.md](gpu-architecture.md) for the Anomaly `pkg/gpu`, pure-Blood `bml.ptx`, zero-fork Blood-to-NVPTX64 pipeline, `GpuAutograd`, and `sm_89` Tensor Core architecture summary, and [upstream-anomaly-watch.md](upstream-anomaly-watch.md) for the upstream compiler and `pkg/*` watch report.

## Visual summary

Regenerate all nine vector SVG plots directly from `artifacts/benchmarks-raw.json`, `artifacts/gpu-benchmarks-raw.json`, `artifacts/kaggle-benchmarks-raw.json`, and `artifacts/stage1-judge-report.json` with `py -3.13 tools/generate-benchmark-plots.py`:

### Pure-Blood CPU kernels and optional `bml.gpu` CUDA PTX

![Pure Blood CPU kernels and optional CUDA PTX comparison](plots/microbench_cpu_vs_gpu.svg)

### Optional `bml.gpu` tiled PTX scaling (256 to 2048 GEMM + 3-layer MLP)

![Optional CUDA PTX vs Pure Blood CPU scaling](plots/gpu_ptx_vs_cpu_scaling.svg)

### Pure-Blood `bml.ptx` `sm_89` Tensor Core scaling (`f64`, `f32`, `bf16`, `f16`, `fp8 e4m3`)

![Pure Blood bml.ptx sm_89 Tensor Core precision scaling and 3-layer MLPs](plots/gpu_tensorcore_precisions.svg)

### Zero-fork Blood-source to NVPTX64 (`sm_89`) kernels

![Zero-fork Blood-source to NVPTX64 kernel benchmarks](plots/blood_nvptx64_kernels.svg)

### Verification KPIs and oracle conformance coverage

![BML verification KPIs and oracle conformance cassette coverage](plots/conformance_kpi_coverage.svg)

## Reproducibility record

- **Commands**:
  ```sh
  cd BML
  bash tools/run-benchmarks.sh
  bash tools/run-gpu-benchmarks.sh
  ```
  `tools/run-benchmarks.sh` stages an isolated ephemeral workspace in `/tmp/bml-bench-ws` (on WSL ext4 `/tmp`), copies `package.lock`, runs `blood pkg fetch`, builds `/tmp/bml-bench-ws/bml-bench` with `--release --opt 3 --lto thin` against `/tmp/bml-bench-db`, checks thread-count invariance across `BLOOD_THREADS` in `{1, 2, 4, 16}`, runs the timed suite, and writes raw JSON evidence to `artifacts/benchmarks-raw.json`.
  `tools/run-gpu-benchmarks.sh` stages `/tmp/bml-gpu-bench-ws`, builds `bml.gpubench.main` with `--release --opt 3 --lto thin`, enforces strict `is_finite()` checks (`bml.core.Error.NonFinite`), verifies `100%` of every output matrix (`check_rows = n`, including all `16,777,216` elements at `4096x4096`), runs non-oracle static FP8 activation scaling on a disjoint unseen batch (`seed_base + 101`, `1.05x` headroom), benchmarks `256..2048` GEMM (`f32`, `f32_exact`, `f64`), `512..4096` `sm_89` Tensor Core GEMMs (`f16`, `bf16`, `fp8 e4m3` NN/NT, plus `4096` `f32_simt`), two 3-layer MLP inference chains (`256x512->512->256->10` and `2048x2048->2048->2048->64`), and five zero-fork Blood-source NVPTX64 kernels (including DRAM-bound `saxpy_16m_f32` at `192 MiB`), writing `artifacts/gpu-benchmarks-raw.json` (`bml.gpu_benchmarks.v2`).
- **Revision**: git base `cd3adb60aa0c84aa6f49c9ae8994740d7efb4571` (`git_dirty: true`, pure-Blood `bml.ptx` compiler + zero-fork Blood-source NVPTX64 pipeline + `sm_70` `64x64x16` small-grid dispatch + `sm_89` PTX ISA 8.7 Tensor Core integration + `16`-byte `mod_key` kernel cache lookup + hardened verification harnesses). File SHA-256 digests:
  - `tools/run-benchmarks.sh`: `ecd217287371aeb37f642e8b924987e4b0e538cc2b78f28471052a4f50b5138e`
  - `tools/run-gpu-benchmarks.sh`: `853ca0ccd2145fdaeda0321bb6ce0fed1b6d8b44e4f215aa8c45444ba419800e`
  - `tools/run-kaggle-benchmarks.sh`: `fd079ccd554c26cbb49f599d11410fedad565739caa01e954b91b6b026b9883b`
  - `tools/compile-blood-nvptx.py`: `afac67199f49bfb98c96a615b00054793012fa87a86db52c10daf483e56c17d2`
  - `tools/stage1-e2e.sh`: `f616ad0a437c59c989f7e33542545aed60cc41fa5c85ceb70313474f662afb8f`
  - `packages/ptx/blood_kernels.blood`: `de1e41465ef91f87e5a37bcea8fe16fe3c596ce9acdf07ce2ff34053ce2295db`
  - `packages/gpu/blood_nvptx_gen.blood`: `12f2d52235f13d09f076e87d6fc3a54e05be295bb206784119bed25dbe195d55`
  - `packages/examples/data/linear.csv`: `a351f00ebb8f72aa282b679054020ca230a78636f5056e579cf8a6416553df70`
  - `artifacts/benchmarks-raw.json`: `e42dac2d395d4d717d6c6b80c04b84af2db2ccf61eed6826b38abb49f9e7a291`
  - `artifacts/gpu-benchmarks-raw.json`: `79915c1139de57ec576dbdf67baf601b532bddb3778825b06bec809ac00bde8b`
  - `artifacts/kaggle-benchmarks-raw.json`: `9d2f80c769b8d577ba7bcaee008e3e2d56672f2a808f9003af7cb8812221c089`
  - `artifacts/stage1-judge-report.json` (311 cassettes, refreshed 2026-12-28): `1eb1f34dfeef9f7f908686b674e0b0249412baece18663bf77c777c7c3705e99`
- **Timestamps and provenance** (Observed in JSON `environment` objects):
  - `benchmarks-raw.json`: `2026-12-27T21:44:25.154001+00:00`
  - `gpu-benchmarks-raw.json`: `2026-12-27T21:45:17.697956+00:00` (`full_matrix_verified: true`, `fp8_scaling: "static_disjoint_calibration_1.05x"`)
  - Note: JSON `environment.nvidia_smi` reads `"unknown"` because WSL2 places `nvidia-smi` at `/usr/lib/wsl/lib/nvidia-smi` (off default `PATH`). Invoked separately (Observed): `NVIDIA GeForce RTX 4070 Ti SUPER, driver 621.47, 2640 MHz SM, 10501 MHz mem, 54.30 C, 56.84 W, 16376 MiB`.
- **Compiler and build**:
  - `blood 0.0.19 (#5e13f0cd, store vintage #c0ae8ad1)`
  - Target: `x86_64-unknown-linux-gnu` (`--release --opt 3 --lto thin`; `@overflow(wrap)` and upfront `assert` bounds checks applied only to verified inner numerical kernels).
- **Machine and OS**:
  - CPU: `AMD Ryzen 7 9800X3D 8-Core Processor` (1 socket, 8 physical cores, 16 logical threads; 384 KiB L1d, 256 KiB L1i, 8 MiB L2, 96 MiB L3; AVX2, FMA, AVX-512).
  - Memory: `30 GiB` WSL2 system RAM + `8.0 GiB` swap.
  - GPU (optional `bml.gpu` section only): `NVIDIA GeForce RTX 4070 Ti SUPER`, compute capability `8.9` (`sm_89`), `66` SMs, `264` 4th-gen Tensor Cores, `16376 MiB` (`17,170,956,288` bytes) VRAM, CUDA Driver API `13050` loaded dynamically via `/usr/lib/wsl/lib/libcuda.so.1`.
  - OS & WSL: Ubuntu under WSL2 (`Linux 6.18.58.1-microsoft-standard-WSL2 #1 SMP PREEMPT_DYNAMIC x86_64`).
- **Threads**:
  - Baseline tables run with `BLOOD_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`.
  - Pure-Blood kernels execute sequentially on 1 CPU thread, whereas GPU runs use all 66 SMs of the RTX 4070 Ti SUPER.
- **Backends**:
  - `pure`: 100% pure Blood (`bml.array` cache-packed BLIS `6x8` `f64x4` SIMD FMA GEMM with streaming `f32 -> f64` panel packing, `bml.linalg`, `bml.ml`, `bml.torch`, `bml.audio`, `bml.ptx`), zero FFI, zero C/BLAS libraries (`DT_NEEDED = [libc.so.6]`).
  - `bml.gpu (CUDA PTX)`: optional `packages/gpu` combining `pkg/gpu` primitives, `cuda_shim.c` (`-std=c11 -O2 -Wall -Wextra -ldl`), runtime `dlopen("libcuda.so.1")`, PTX ISA 7.0 (`sm_70` `64x64x16`, `128x128x8`, `32x32x16`), and `bml.ptx` PTX ISA 8.7 (`sm_89` `ldmatrix` + `mma.sync` Tensor Cores for `f16`, `bf16`, `fp8 e4m3/e5m2`).

## Thread-count invariance

Verified from `tools/run-benchmarks.sh` step `[2/3]` across `BLOOD_THREADS` in `{1, 2, 4, 16}`:

| `BLOOD_THREADS` | `128x128` `f64` `matmul` sum (IEEE-754 bits) | `128x8` `RandomForestClassifier` pred sum (IEEE-754 bits) | Result |
| --- | --- | --- | --- |
| `1` | `4644667154903829149` | `4634274385308418048` | pass (reference) |
| `2` | `4644667154903829149` | `4634274385308418048` | bit-identical |
| `4` | `4644667154903829149` | `4634274385308418048` | bit-identical |
| `16` | `4644667154903829149` | `4634274385308418048` | bit-identical |

## Pure-Blood CPU baselines (`--release --opt 3 --lto thin`, `BLOOD_THREADS=1`)

Observed from `artifacts/benchmarks-raw.json` (`AMD Ryzen 7 9800X3D`):

| Workload | Shape / config | Dtype | Seed | Warmup / Samples | Median (ms) | p95 (ms) | Min (ms) | Max (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bml.array.matmul` | `128x128@128x128` | `f64` | `101` | `5 / 30` | `0.103` | `0.121` | `0.065` | `0.125` |
| `bml.array.matmul` | `128x128@128x128` | `f32` | `103` | `5 / 30` | `0.132` | `0.138` | `0.075` | `0.148` |
| `bml.array.matmul` | `256x256@256x256` | `f64` | `201` | `3 / 20` | `0.672` | `0.898` | `0.518` | `0.973` |
| `bml.array.matmul` | `256x256@256x256` | `f32` | `203` | `3 / 20` | `0.611` | `0.930` | `0.565` | `0.950` |
| `bml.array.matmul` | `512x512@512x512` | `f64` | `501` | `3 / 20` | `4.346` | `4.916` | `3.979` | `5.148` |
| `bml.array.matmul` | `512x512@512x512` | `f32` | `503` | `3 / 20` | `4.602` | `5.209` | `4.243` | `5.997` |
| `bml.linalg.solve` | `64x64` | `f64` | `601` | `5 / 30` | `0.013` | `0.013` | `0.013` | `0.013` |
| `bml.linalg.qr` | `64x64` | `f64` | `601` | `5 / 30` | `0.049` | `0.073` | `0.049` | `0.085` |
| `bml.linalg.svd` | `64x64` | `f64` | `601` | `3 / 25` | `2.249` | `2.929` | `1.840` | `3.274` |
| `bml.ml.Ridge.fit_predict` | `512x16` | `f64` | `701` | `5 / 30` | `0.028` | `0.033` | `0.026` | `0.042` |
| `bml.ml.RandomForestClassifier.fit_predict` | `128x8 (25 trees, depth<=6)` | `f64` | `801` | `3 / 25` | `0.516` | `0.577` | `0.404` | `0.590` |
| `bml.torch.Mlp.train_step` | `64x16->32->1` | `f64` | `901` | `5 / 30` | `0.027` | `0.027` | `0.026` | `0.039` |
| `bml.torch.Conv2d.train_step` | `4x3x16x16->8 (k=3,s=1,p=1)` | `f64` | `951` | `3 / 20` | `0.151` | `0.192` | `0.145` | `0.194` |
| `bml.audio.stft` | `16000 (n_fft=512,hop=160,win=400)` | `f64` | `0` | `3 / 20` | `0.370` | `0.390` | `0.230` | `0.514` |
| `bml.audio.mfcc` | `16000 (13x40,n_fft=512,hop=160)` | `f64` | `0` | `3 / 20` | `0.318` | `0.380` | `0.295` | `0.438` |

## Optional `bml.gpu` CUDA PTX vs Pure-Blood CPU (per-call `artifacts/benchmarks-raw.json`)

This GPU path is optional and off by default. Every timed `bml.gpu.matmul` call includes slice borrowing, `require_finite()` input validation, H2D/D2H transfers via the persistent device scratch pool and internal `CUstream`, tiled PTX kernel launch (`64x64x16` `bml.ptx` for small `f32`, `32x32x16` for `f64`), and `cuStreamSynchronize`.

| Shape | Dtype | Seed | Pure-Blood CPU Median / p95 (ms) | `bml.gpu` CUDA PTX Median / p95 (ms) | Prior Naive PTX (ms) | Winner (median) | `max_abs_err` vs CPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `256x256@256x256` | `f64` | `201` | `0.672 / 0.898` | `0.346 / 0.486` | `1.320` | GPU `1.94x` | `0.0` |
| `256x256@256x256` | `f32` | `203` | `0.611 / 0.930` | `0.202 / 0.247` | `1.232` | GPU `3.02x` | `1.526e-5` |
| `512x512@512x512` | `f64` | `501` | `4.346 / 4.916` | `1.266 / 1.576` | `3.467` | GPU `3.43x` | `6.395e-14` |
| `512x512@512x512` | `f32` | `503` | `4.602 / 5.209` | `0.459 / 0.562` | `3.470` | GPU `10.03x` | `3.052e-5` |

## Optional `bml.gpu` scaling: SIMT GEMM `256..2048` (`artifacts/gpu-benchmarks-raw.json`)

Measured on `NVIDIA GeForce RTX 4070 Ti SUPER` (`sm_89`, `66` SMs, `16,376 MiB` VRAM, CUDA Driver `13050`) vs single-thread pure-Blood BLIS `6x8` SIMD CPU (`AMD Ryzen 7 9800X3D`, `BLOOD_THREADS=1`). Resident GPU loops use `warmup=5, samples=30`; CPU `1024`/`2048` use `warmup=1, samples=5`. `f32` dispatches `bml.ptx`'s `64x64x16` kernel when `ceil(M/128) * ceil(N/128) < 66` (`256`, `512`) and `128x128x8` otherwise (`1024`, `2048`, `4096`):

| Shape | Dtype | CPU Median (ms) | Per-Call GPU Median (ms) | Resident GPU Median (ms) | Resident GFLOP/s | Resident vs CPU | `max_abs_err` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `256x256` | `f32` | `0.585` | `0.220` | `0.036` | `929.1` | `16.21x` | `1.72e-5` |
| `256x256` | `f32_exact` | `0.586` | `0.270` | `0.118` | `284.9` | `4.98x` | `0.0` |
| `256x256` | `f64` | `0.519` | `0.312` | `0.124` | `271.3` | `4.19x` | `0.0` |
| `512x512` | `f32` | `4.633` | `0.458` | `0.066` | `4,055.7` | `69.99x` | `3.24e-5` |
| `512x512` | `f32_exact` | `5.027` | `0.852` | `0.498` | `539.3` | `10.10x` | `0.0` |
| `512x512` | `f64` | `4.859` | `1.115` | `0.450` | `596.7` | `10.80x` | `6.04e-14` |
| `1024x1024` | `f32` | `47.490` | `1.243` | `0.175` | `12,249.9` | `270.90x` | `8.20e-5` |
| `1024x1024` | `f32_exact` | `40.410` | `5.155` | `3.794` | `566.1` | `10.65x` | `0.0` |
| `1024x1024` | `f64` | `42.899` | `5.806` | `3.774` | `569.0` | `11.37x` | `1.35e-13` |
| `2048x2048` | `f32` | `390.108` | `6.082` | `0.726` | `23,679.8` | `537.70x` | `1.49e-4` |
| `2048x2048` | `f32_exact` | `336.755` | `36.457` | `33.174` | `517.9` | `10.15x` | `0.0` |
| `2048x2048` | `f64` | `339.412` | `47.528` | `28.531` | `602.1` | `11.90x` | `4.05e-13` |

## Pure-Blood `bml.ptx` `sm_89` Tensor Core GEMMs (`artifacts/gpu-benchmarks-raw.json`)

Compiled at runtime from `packages/ptx` typed IR (`PTX ISA 8.7`, `ldmatrix` + `mma.sync`, `local = 0B` spills, zero `cuBLAS`, `warmup=5, samples=30`). Accuracy checks run against exact `f64` CPU matmul across **100% of every output matrix** (`full_matrix_verified: true`, including all `16,777,216` elements at `4096x4096`) with strict `is_finite()` enforcement. `fp8_e4m3_*_f16acc` scales operands into `[-8, 8]` so unscaled dot products stay well below `f16` max (`65,504`).

| Kernel / dtype | `512` med (ms / TF/s) | `1024` med (ms / TF/s) | `2048` med (ms / TF/s) | `4096` med (ms / TF/s) | `4096` `rel_l2_err` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `f32_simt` (`128x128x8`) | `0.066 / 4.06` | `0.175 / 12.25` | `0.726 / 23.68` | `6.166 / 22.29` | `1.15e-6` |
| `f16_f32acc` (`m16n8k16`) | `0.033 / 8.08` | `0.087 / 24.58` | `0.301 / 57.01` | `2.233 / 61.56` | `3.33e-4` |
| `f16_f16acc` (`m16n8k16`) | `0.029 / 9.40` | `0.075 / 28.51` | `0.228 / 75.25` | `1.256 / 109.40` | `3.33e-3` |
| `bf16_f32acc` (`m16n8k16`) | `0.047 / 5.74` | `0.085 / 25.15` | `0.321 / 53.52` | `2.259 / 60.85` | `2.67e-3` |
| `fp8_e4m3_nn_f32acc` (`m16n8k32`) | `0.058 / 4.60` | `0.078 / 27.50` | `0.292 / 58.86` | `2.097 / 65.53` | `3.61e-2` |
| `fp8_e4m3_nt_f32acc` (`m16n8k32`) | `0.079 / 3.41` | `0.049 / 44.07` | `0.225 / 76.24` | `1.023 / 134.38` | `3.61e-2` |
| `fp8_e4m3_nn_f16acc` (`m16n8k32`) | `0.056 / 4.75` | `0.097 / 22.19` | `0.334 / 51.43` | `1.782 / 77.13` | `3.35e-2` |
| `fp8_e4m3_nt_f16acc` (`m16n8k32`) | `0.052 / 5.20` | `0.100 / 21.50` | `0.165 / 104.39` | `0.726 / 189.30` | `3.35e-2` |

## Zero-fork Blood-source to NVPTX64 (`sm_89`) kernels (`artifacts/gpu-benchmarks-raw.json`)

Compiled from safe-slice Blood source (`packages/ptx/blood_kernels.blood`, `caps: []`, zero `std.Unsafe`, zero FFI) via stock unforked `blood 0.0.19 --emit ir`, `opt-18 -O3`, and `llc-18 -mtriple=nvptx64-nvidia-cuda -mcpu=sm_89 -O3` (`local = 0B` spills on all kernels). `gpu_resident_e2e` includes uploading `x` (and `y` for SAXPY), running the kernel, and downloading `out` over PCIe. `saxpy_f32` (`48 MiB`) fits inside the RTX 4070 Ti SUPER `48 MiB` L2 cache; `saxpy_16m_f32` (`192 MiB`) exceeds both GPU `48 MiB` L2 and CPU `96 MiB` L3 to measure true GDDR6X DRAM streaming (`557.1 GB/s`, `82.9%` of `672.3 GB/s` theoretical peak). `actual_passes_bytes` tracks multi-pass memory traffic (`80 MiB` for 3-pass `row_softmax_f32`, `64 MiB` for 3-pass `row_layernorm_f32`).

| Kernel | Shape / ideal (actual) traffic | Regs | CPU `1T` med (ms / GB/s) | Compute med (ms / ideal / actual GB/s) | E2E med (ms / GB/s) | Speedup (comp / E2E) | `max_abs_err` / `rel_l2_err` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `blood_nv_saxpy_f32` | `4,194,304` (`48 MiB`, L2-res) | `18` | `0.451 / 111.7` | `0.075 / 670.2 / 670.2` | `4.480 / 11.2` | `6.0x / 0.1x` | `0.0 / 0.0` |
| `blood_nv_saxpy_16m_f32` | `16,777,216` (`192 MiB`, DRAM) | `18` | `4.780 / 42.1` | `0.361 / 557.1 / 557.1` | `44.082 / 4.6` | `13.2x / 0.1x` | `0.0 / 0.0` |
| `blood_nv_gelu_f32` | `4,194,304` (`32 MiB`) | `22` | `41.912 / 0.8` | `0.068 / 494.7 / 494.7` | `3.064 / 11.0` | `617.9x / 13.7x` | `2.38e-7 / 2.33e-8` |
| `blood_nv_row_softmax_f32` | `4096x1024` (`32 / 80 MiB`) | `36` | `20.467 / 1.6` | `0.646 / 52.0 / 129.9` | `4.114 / 8.2` | `31.7x / 5.0x` | `1.63e-9 / 7.64e-8` |
| `blood_nv_row_layernorm_f32` | `4096x1024` (`32 / 64 MiB`) | `38` | `3.614 / 9.3` | `0.483 / 69.5 / 138.9` | `3.655 / 9.2` | `7.5x / 1.0x` | `2.38e-7 / 4.72e-8` |

## 3-layer MLP inference chains across 5 precisions (`artifacts/gpu-benchmarks-raw.json`)

FP8 hidden-layer activation scales (`cal_h1`, `cal_h2`) are calibrated statically on a disjoint unseen batch (`seed_base + 101`) with `1.05x` headroom (`fp8_scaling: "static_disjoint_calibration_1.05x"`), avoiding oracle test-batch scaling.

### `256x512 -> 512 -> 256 -> 10` (`CPU f64 = 4.763 ms`, `CPU f32 = 5.121 ms`)

| Precision / mode | Resident E2E (ms) | Resident Compute (ms) | Compute rate | Speedup vs CPU `f64` (E2E / comp) | `rel_l2_err` vs `f64` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `f64` (per-call: `3.548 ms`) | `0.735` | `0.581` | `348.9 GFLOP/s` | `6.5x / 8.2x` | `4.55e-16` |
| `f32` (per-call: `2.099 ms`) | `0.244` | `0.132` | `1.53 TFLOP/s` | `19.5x / 36.1x` | `2.70e-7` |
| `f16_f32acc` | `0.199` | `0.138` | `1.47 TFLOP/s` | `23.9x / 34.5x` | `4.26e-4` |
| `f16_f16acc` | `0.201` | `0.067` | `3.02 TFLOP/s` | `23.7x / 71.0x` | `1.04e-3` |
| `bf16_f32acc` | `0.184` | `0.078` | `2.61 TFLOP/s` | `25.8x / 61.3x` | `3.19e-3` |
| `fp8_e4m3_f32acc` (fused NT) | `0.166` | `0.047` | `4.28 TFLOP/s` | `28.8x / 100.7x` | `3.04e-2` |
| `fp8_e4m3_f16acc` (fused NT) | `0.154` | `0.051` | `3.97 TFLOP/s` | `30.9x / 93.4x` | `3.09e-2` |

### `2048x2048 -> 2048 -> 2048 -> 64` (`CPU f64 = 684.707 ms`, `CPU f32 = 653.120 ms`)

| Precision / mode | Resident E2E (ms) | Resident Compute (ms) | Compute rate | Speedup vs CPU `f64` (E2E / comp) | `rel_l2_err` vs `f64` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `f64` | `61.145` | `57.559` | `606.3 GFLOP/s` | `11.2x / 11.9x` | `1.58e-15` |
| `f32` | `3.973` | `1.495` | `23.34 TFLOP/s` | `172.4x / 458.0x` | `8.88e-7` |
| `f16_f32acc` | `2.683` | `0.620` | `56.24 TFLOP/s` | `255.2x / 1,103.6x` | `4.96e-4` |
| `f16_f16acc` | `2.488` | `0.404` | `86.44 TFLOP/s` | `275.2x / 1,696.1x` | `3.22e-3` |
| `bf16_f32acc` | `2.654` | `0.610` | `57.21 TFLOP/s` | `258.0x / 1,122.6x` | `3.94e-3` |
| `fp8_e4m3_f32acc` (fused NT) | `2.298` | `0.330` | `105.77 TFLOP/s` | `298.0x / 2,075.4x` | `4.99e-2` |
| `fp8_e4m3_f16acc` (fused NT) | `2.178` | `0.253` | `137.97 TFLOP/s` | `314.4x / 2,707.1x` | `4.79e-2` |

Notes on hardware peak utilization and benchmark scope:
- Replacing the per-launch `1.55 MB` `sm89_ptx` BLAKE3 re-hash inside `ensure_kernel_from_module` with a `16`-byte `mod_key` hash removed `~0.55 ms` of CPU launch overhead per kernel call.
- Resident `2048x2048 f32` reaches **23.68 TFLOP/s** median (`0.697 ms` min = **24.65 TFLOP/s**, **53.1% to 55.9%** of the `44.1` to `44.6 TFLOP/s` FP32 SIMT ceiling); `2048x2048 f64` reaches **602.1 GFLOP/s** median (`27.45 ms` min = **625.8 GFLOP/s**, **86.4% to 89.8%** of the `697 GFLOP/s` FP64 SIMT ceiling); and `2048x2048->2048->2048->64` `f64` MLP reaches **606.3 GFLOP/s** (**87.0%** of FP64 peak).
- On `4096x4096` (100% output verified = `16,777,216` elements), `bml.ptx` `sm_89` Tensor Cores hit **189.30 TFLOP/s** (`fp8_e4m3_nt_f16acc`, `0.706 ms` min = **194.63 TFLOP/s**, `8.49x` over `f32` SIMT), **134.38 TFLOP/s** (`fp8_e4m3_nt_f32acc`, `~76%` peak), **109.40 TFLOP/s** (`f16_f16acc`, `~61%` peak), **60.85 TFLOP/s** (`bf16_f32acc`, `min 1.998 ms = 68.79 TF/s`, `~78%` peak), and **61.56 TFLOP/s** (`f16_f32acc`, `min 1.994 ms = 68.93 TF/s`, `~78%` peak).
- Steady-state GPU medians run after warmup and exclude one-time cold CUDA context creation (`~175 ms`) and PTX-to-SASS JIT compilation. `mlp_infer` / `mlp_large` `gpu_resident_e2e` timings include uploading a host `f32` batch, casting on GPU (`cast_into`), executing the 3 fused layers, and downloading `f32` logits.

## Before vs. after optimization summary

Comparing `artifacts/benchmarks-raw-before.json` (scalar CPU loops, naive global-memory PTX, earlier WSL2 session) against `artifacts/benchmarks-raw.json` (BLIS `6x8` SIMD CPU kernels, `bml.ptx` `64x64x16` / `128x128x8` / `32x32x16` tiled PTX + persistent scratch pool):

| Workload | Backend | Shape | Dtype | Before (ms) | After (ms) | Ratio |
| --- | --- | --- | --- | --- | --- | --- |
| `bml.array.matmul` | `pure` | `128x128@128x128` | `f64` | `1.740` | `0.103` | `16.94x` |
| `bml.array.matmul` | `pure` | `128x128@128x128` | `f32` | `2.421` | `0.132` | `18.33x` |
| `bml.array.matmul` | `pure` | `256x256@256x256` | `f64` | `18.231` | `0.672` | `27.11x` |
| `bml.array.matmul` | `pure` | `256x256@256x256` | `f32` | `19.498` | `0.611` | `31.90x` |
| `bml.array.matmul` | `pure` | `512x512@512x512` | `f64` | `313.916` | `4.346` | `72.23x` |
| `bml.array.matmul` | `pure` | `512x512@512x512` | `f32` | `230.741` | `4.602` | `50.14x` |
| `bml.linalg.solve` | `pure` | `64x64` | `f64` | `0.038` | `0.013` | `2.89x` |
| `bml.linalg.qr` | `pure` | `64x64` | `f64` | `0.406` | `0.049` | `8.21x` |
| `bml.linalg.svd` | `pure` | `64x64` | `f64` | `3.044` | `2.249` | `1.35x` |
| `bml.ml.Ridge.fit_predict` | `pure` | `512x16` | `f64` | `0.127` | `0.028` | `4.57x` |
| `bml.ml.RandomForestClassifier.fit_predict` | `pure` | `128x8 (25 trees, depth<=6)` | `f64` | `2.491` | `0.516` | `4.83x` |
| `bml.torch.Mlp.train_step` | `pure` | `64x16->32->1` | `f64` | `0.147` | `0.027` | `5.53x` |
| `bml.torch.Conv2d.train_step` | `pure` | `4x3x16x16->8 (k=3,s=1,p=1)` | `f64` | `0.972` | `0.151` | `6.44x` |
| `bml.audio.stft` | `pure` | `16000 (n_fft=512,hop=160,win=400)` | `f64` | `0.916` | `0.370` | `2.47x` |
| `bml.audio.mfcc` | `pure` | `16000 (13x40,n_fft=512,hop=160)` | `f64` | `1.895` | `0.318` | `5.95x` |
| `bml.gpu.matmul` | `bml.gpu (CUDA PTX)` | `256x256@256x256` | `f64` | `2.194` | `0.346` | `6.34x` |
| `bml.gpu.matmul` | `bml.gpu (CUDA PTX)` | `256x256@256x256` | `f32` | `3.385` | `0.202` | `16.75x` |
| `bml.gpu.matmul` | `bml.gpu (CUDA PTX)` | `512x512@512x512` | `f64` | `15.031` | `1.266` | `11.87x` |
| `bml.gpu.matmul` | `bml.gpu (CUDA PTX)` | `512x512@512x512` | `f32` | `11.982` | `0.459` | `26.13x` |

## Kaggle competition end-to-end benchmarks

See [kaggle-benchmarks.md](kaggle-benchmarks.md) for the six-dataset end-to-end benchmark suite replicating Kaggle winning-solution patterns in pure Blood (`DT_NEEDED = [libc.so.6]`, `--release --opt 3 --lto thin`, `f64`, single-threaded) against pinned `pandas`, `scipy`, `scikit-learn`, `statsmodels`, `PyTorch`, `torchvision`, and `torchaudio`.
