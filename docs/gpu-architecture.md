# GPU architecture: Anomaly `pkg/gpu`, pure-Blood `bml.ptx`, and zero-fork NVPTX64

This document records what Anomaly (`anomalyco/blood`, inspected at `v0.0.19` commit `2d107f137191b2c89b36998034017627a48fbf34` and `dev`) provides for GPU compute, how pure-Blood `packages/ptx` (`bml.ptx`) compiles typed IR into verified PTX ISA 7.0 and 8.7 modules with zero FFI, how stock unforked `blood 0.0.19 --emit ir` compiles freestanding Blood functions to `sm_89` NVPTX64 PTX, how optional `packages/gpu` (`bml.gpu`) executes those kernels on CUDA hardware, and the exact upstream gap spec for `anomalyco/blood`.

## 1. Status of GPU support in Blood (`v0.0.19` / `dev`)

| Component | Status (Verified) | Compute support | External backend extensibility |
| --- | --- | --- | --- |
| `pkg/gpu` (`Dep { name: "gpu", source: .Blood }`) | Pure-Blood, zero-FFI, `caps: []`, `@budget(max_heap_allocs: 0)` on core hot paths | `service Gpu` defines a full compute pass API (`create_compute_pipeline`, `begin_compute`, `dispatch`, `submit -> Fence`, `wait_fence`) and `Gpu.Sim` simulator | Blocked for native hardware: linear handle payloads (`priv issuer`, `priv raw`) are private to `namespace gpu` with no raw-handle bridge yet; `ShaderFormat` lists only `Wgsl`, `Msl`, `Spirv`, `Metallib`, `Dxil` (no `Ptx`) |
| `pkg/shader` | Pure-Blood fragment shader compiler (WGSL subset -> MSL 3.x + CPU interpreter) | Graphics/fragment only (`shader_vs` + `shader_fs`); no compute shaders, no PTX, no `f64` | N/A |
| `pkg/ui` native backends | Graphics UI renderers (`wgpu_linux.c`, `d3d12_win.c`, `metal_mac.m`) | UI rendering only; none implement `pkg/gpu`'s `service Gpu` | N/A |
| Blood compiler (`compiler/`) | Native CPU (LLVM) and WebAssembly codegen | No NVPTX, SPIR-V, or GPU kernel target exists yet | N/A |

Observed WSL2 host hardware and driver environment (`NVIDIA GeForce RTX 4070 Ti SUPER`, Ada Lovelace `sm_89`, `66` SMs, `264` 4th-gen Tensor Cores, `16,376 MiB` VRAM):
- `/usr/lib/wsl/lib/libcuda.so.1` (CUDA Driver API `13050`) is present and JIT-compiles both PTX ISA 7.0 (`sm_70`) and PTX ISA 8.7 (`sm_89`) modules at runtime via `dlopen`, requiring zero CUDA toolkit headers, zero `cuBLAS`/`CUTLASS`, and zero `-lcuda` static link dependencies.
- Theoretical ceilings on RTX 4070 Ti SUPER (`66` SMs, `2.61` to `2.64 GHz` boost): `~697 GFLOP/s` FP64 SIMT (`1/64` rate), `44.1` to `44.6 TFLOP/s` FP32 SIMT, `~88` to `89 TFLOP/s` `bf16` / `f16` (`f32` acc) Tensor Core, `~176` to `178 TFLOP/s` `f16` (`f16` acc) and `fp8` (`f32` acc) Tensor Core, and `~352` to `357 TFLOP/s` `fp8` (`f16` acc) Tensor Core. (4-bit `NVFP4` requires Blackwell `sm_100` / `sm_120` and is not supported on Ada `sm_89`.)
- Vulkan ICDs on this WSL2 host expose Mesa software/non-NVIDIA drivers only, and `reference/.venv-torch` ships CPU-only PyTorch (`2.16.0+cpu`, `torch.cuda.is_available() == False`).

## 2. Pure-Blood PTX compiler package (`packages/ptx`, `bml.ptx`)

Modeled after Anomaly's pure-Blood `pkg/shader`, `packages/ptx` has **`caps: []`**, zero FFI, and depends only on `bml.core` (`4/4` unit tests passing, `0` `blood lint` findings). Default `bml.*` packages stay 100% pure Blood with `DT_NEEDED = [libc.so.6]`, and `bml.array.DType` remains `{ F32, F64 }`.

| File | Responsibility |
| --- | --- |
| `packages/ptx/types.blood` | `PtxVersion` (`PTX_V7_0`, `PTX_V7_1`, `PTX_V8_0`, `PTX_V8_4`, `PTX_V8_7`), `PtxArch` (`Sm70..Sm90`), `PtxType`, `RegClass`, `StateSpace`, `MmaShape`, `MmaDType`, `MmaAccType`, `PtxError`, and bit-exact software IEEE/OCP codecs (`f32_to_f16_bits`, `f16_bits_to_f32`, `f32_to_bf16_bits`, `bf16_bits_to_f32`, `f32_to_e4m3_bits`, `e4m3_bits_to_f32`, `f32_to_e5m2_bits`, `e5m2_bits_to_f32`) |
| `packages/ptx/ir.blood` | Typed PTX IR (`VReg`, `ParamDecl`, `SharedDecl`, `Inst` incl. `CvtPack2`, `CvtUnpackF16x2`, `LdMatrix`, `MmaSync`), `KernelIr`, `PtxModule`, `ModuleBuilder`, and `KernelBuilder` (with 1D `set_reqntid` and 3D `set_reqntid_3d`) |
| `packages/ptx/verify.blood` | `verify_module`: enforces `MAX_STATIC_SHARED_BYTES = 49,152`, power-of-two alignments, version/arch gates (incl. `PTX_V8_7` for FP8 `m16n8k32` with `f16` accumulation and `PTX_V8_4` for `f32` accumulation), label/param/shared resolution, and `LdMatrix`/`MmaSync` arity and register classes |
| `packages/ptx/emit.blood` | Deterministic `compile_module` text emitter (always runs `verify_module` first, guards `push_byte` with `< 128u8` proof) |
| `packages/ptx/kernels.blood` | Generates `build_sm70_small_f32_module()` (`19,445 B`, 2 kernels) and `build_sm89_tensor_module()` (`1,554,057 B`, 38 kernels: 10 cast/quantize/dequantize/row-bias utilities + 28 double-buffered `ldmatrix` + `mma.sync` Tensor Core GEMM & fused epilogue kernels) |
| `packages/ptx/blood_kernels.blood` | Four freestanding `@overflow(wrap)` safe-slice Blood kernels (`blood_nv_saxpy_f32`, `blood_nv_gelu_f32`, warp-cooperative `blood_nv_row_softmax_f32`, warp-cooperative `blood_nv_row_layernorm_f32`) with CPU-runnable intrinsic stubs (`nv_tid_x`, `nv_ctaid_x`, `nv_ntid_x`, `nv_nctaid_x`, `nv_warp_size`, `nv_shfl_down_f32`, `nv_shfl_idx_f32`, `nv_exp_f32`, `nv_rsqrt_f32`) |

Verified via `cuFuncGetAttribute` on RTX 4070 Ti SUPER: all 15 inspected `sm_70` / `sm_89` kernels have **`local = 0B`** (zero register spills), `48` to `128` registers, and `8,704 B` to `40,960 B` static shared memory.

### Generated kernel families

- **Small-grid `sm_70` `f32` SIMT (`build_sm70_small_f32_module`).** `matmul_f32_64x64` and `matmul_bias_relu_f32_64x64` use `.reqntid 16, 16, 1` (`256` threads, `4x4` per-thread register tile, `48` regs, `8,704 B` SMEM with transposed `sA` stride `68` and `sB` stride `68`). `GpuSession` dispatches these when `ceil(M / 128) * ceil(N / 128) < 66`.
- **Ada `sm_89` Tensor Core & conversion module (`build_sm89_tensor_module`, `.version 8.7`).**
  - Precision utilities: `cast_f32_to_f16`, `cast_f16_to_f32`, `cast_f32_to_bf16`, `cast_bf16_to_f32`, `quant_f32_to_e4m3`, `dequant_e4m3_to_f32`, `quant_f32_to_e5m2`, `dequant_e5m2_to_f32`, `add_row_bias_f16`, `add_row_bias_bf16`. Vectorized `cvt.rn[.satfinite].{f16x2,bf16x2,e4m3x2,e5m2x2}.f32` packing matches `bml.ptx` software codecs bit-for-bit across aligned and odd lengths.
  - `f16` and `bf16` Tensor Core GEMMs (`{64,128}x{64,128}x32`, `ldmatrix.m8n8.x4` + `.x2.trans`, `mma.sync.aligned.m16n8k16`): `f16` with `f32` and `f16` accumulators, `bf16` with `f32` accumulator, each with fused `bias_relu` variants.
  - `fp8` `e4m3` Tensor Core GEMMs (`{64,128}x{64,128}x64`, `ldmatrix.m8n8.x4` + `.x2`, `mma.sync.aligned.m16n8k32`): NN and NT layouts, `f32` and `f16` accumulators, fused NT `bias_relu` requantizing directly to `e4m3`, and fused NT `bias` outputting `f32` logits.
  - **FP8 + FP16 accumulation scaling note:** `mma.sync.m16n8k32...f16` accumulates unscaled `e4m3 * e4m3` products in `f16` (`max = 65,504`) before applying `alpha = a.scale * b.scale` in the epilogue. Full-range `absmax / 448` scaling overflows `f16` (`448 * 448 = 200,704 > 65,504`). Use `upload_fp8_e4m3_with_scale` with FP16-safe scaling (`absmax / 8` keeps dot products well under `65,504` up to `K = 4096`) when selecting `AccumMode.F16`.

### Zero-fork Blood-source to NVPTX64 pipeline (`tools/compile-blood-nvptx.py`)

`anomalyco/blood` does not need to be forked to compile Blood functions to PTX. Although `compiler/package.blood` (`trust: .Compiler`) cannot be imported as a library and stock `blood 0.0.19 --target nvptx64-nvidia-cuda` rejects native linking, stock `blood 0.0.19 --emit ir` exports LLVM IR shards for any pure-Blood package without unresolved `extern service` symbols.

1. `packages/ptx/blood_kernels.blood` defines four safe-slice (`[f32]`, `mut [f32]`), `@overflow(wrap)` kernels with zero `std.Unsafe` and zero FFI. Default `nv_*` placeholder functions (including `nv_warp_size() -> 1u32`, `nv_shfl_down_f32`, and `nv_shfl_idx_f32`) let the same source execute single-lane per row directly on CPU during `blood test`, while NVPTX64 runs 1 warp (32 coalesced lanes) per row with unrolled `shfl.sync.down.b32` / `shfl.sync.idx.b32` reductions and zero shared memory.
2. `tools/compile-blood-nvptx.py` (stdlib-only Python 3) invokes stock `blood 0.0.19 --emit ir` (32 LLVM IR shards), extracts the four Blood definitions, rewrites `nv_*` calls to LLVM NVVM intrinsics (`tid.x`, `ctaid.x`, `ntid.x`, `nctaid.x`, `i32 32`, `shfl.sync.down.f32`, `shfl.sync.idx.f32`, `ex2.approx.f`, `sqrt.rn.f`), lowers `@__blood_trap*` calls to `@llvm.trap()`, strips host `!prof` metadata references that collide with `!nvvm.annotations`, wraps each body in a `ptx_kernel` entry point, and runs `opt-18 -O3` followed by `llc-18 -mtriple=nvptx64-nvidia-cuda -mcpu=sm_89 -O3`.
3. The script validates the resulting `19,069 B` `sm_89` PTX via `cuModuleLoadDataEx` and `cuFuncGetAttribute` (all 4 kernels load cleanly with `local = 0B` spills: `18`, `22`, `37`, and `38` registers, `0B` SMEM, `maxT = 1024`) and writes `packages/gpu/blood_nvptx_gen.blood` (`20,434 B`, escaping literal `$` as `$$` for Blood strings, recording `BLOOD_NVPTX_SOURCE_SHA256 = d957cf18e1139cb24f80e178bc0a5f776836d02fdc5bfa181c2397d23bee4d8a`). `GpuSession` launches `row_softmax_f32` and `row_layernorm_f32` with `rows * 32` threads (block size `256`, 8 warps per block).

## 3. Hybrid runtime and opt-in GPU autograd in `packages/gpu` (`bml.gpu`)

Optional `packages/gpu` combines Anomaly's official `pkg/gpu` primitives (`LeaseTracker`, `FrameRing`, `next_cap_pow2`, `CacheKey`, `LruIndex`, `Gpu.Sim`, `SimGpuTape`) with static PTX ISA 7.0 kernels (`packages/gpu/ptx.blood`, 20 kernels: `128x128x8` double-buffered `f32`, `32x32x16` `f64`, hoisted `.shared .f64` `f32_exact`, 2D-grid row-bias, vectorized elementwise, and `vec_relu_bwd_f32`) and on-demand modules compiled by `bml.ptx`.

- **Opt-in GPU autograd tape executor (`packages/gpu/autograd.blood`).** `GpuAutograd` records reverse-mode autograd tapes backed by resident `F32` `DeviceArray` buffers inside `GpuSession` (keeping `packages/torch` strictly pure Blood with `caps: []` and zero FFI). Supported ops: `param`, `input`, `add` (same-shape and `(1, cols)` row bias), `mul`, `matmul`, `linear` (`x @ W + b`), `relu`, `gelu`, `layer_norm`, `softmax_rows`, `mse`, `cross_entropy_logits`, `backward`, `sgd_step`, `adamw_step`, `zero_grad`, `clear_tape`, and `to_param_map` / `load_param_map` (`BMT2` CRC-32 sealed byte interop with `bml.torch.ParamMap`). When `libcuda.so.1` is absent (or via `GpuAutograd.new_cpu()`), `GpuAutograd.new()` falls back automatically to pure-Blood CPU execution so CPU-only CI passes every test. Every `DeviceArray` is released via `GpuSession.destroy` on `clear_tape` and `close` (`live_buffer_count() == 0` verified).

- **16-byte `mod_key` kernel cache lookup.** `ensure_kernel_from_module` hashes the precomputed 16-byte BLAKE3 module digest (`mod_key.lo`, `mod_key.hi`) paired with `kernel_name` instead of re-hashing the `1.55 MB` `sm89_ptx` string on each launch, and materializes `ptx_bytes` only on LRU cache misses. This eliminated `~0.55 ms` of per-launch CPU hashing overhead.
- **Multi-precision `DeviceArray` and `GpuSession` API.** Adds `DeviceDType { F64, F32, F16, Bf16, Fp8E4m3, Fp8E5m2 }`, `AccumMode { F32, F16 }`, `alloc_device_zeros`, `upload_{f16,bf16,fp8_e4m3,fp8_e4m3_with_scale,fp8_e5m2,fp8_e5m2_with_scale}`, `download_{u16,u8,to_f32}`, `cast_into`, `matmul_tc_into`, `matmul_nt_tc_into`, `matmul_bias_relu_tc_into`, `matmul_nt_bias_relu_fp8_into`, and `matmul_nt_bias_fp8_into`.
- **Sealed FFI, linear VRAM ownership, and DMA safety.** All `CudaSys` bindings stay `priv fn`; `DeviceArray` is a `pub linear struct` fenced by `LeaseTracker` + `CUevent` inside `GpuSession.destroy`; concurrent sessions isolate physical `CUfunction` slots and reference-counted `CUmodule` entries; `FrameRing` allocates pinned memory before `grow_active` and falls back to synchronous `cuMemcpyHtoD_v2` above `16 MiB` (`STAGING_MAX_BYTES`).

### Verified throughput on RTX 4070 Ti SUPER (`artifacts/gpu-benchmarks-raw.json`)

Measured with `warmup=5, samples=30` resident loops, `100%` full-matrix exact `f64` verification (`full_matrix_verified: true`, including all `16,777,216` elements at `4096x4096`), strict `is_finite()` checks, and non-oracle static FP8 activation calibration (`seed_base + 101`, `1.05x` headroom):

| Kernel / Workload | Size | Resident median | Throughput | `rel_l2_err` vs exact `f64` |
| --- | --- | ---: | ---: | ---: |
| `matmul_f64` (`sm_70` `32x32x16`) | `2048x2048` | `28.531 ms` | `602.1 GFLOP/s` (`86.4%` FP64 peak) | `1.58e-15` |
| `matmul_f32_f64acc` (`sm_70` hoisted) | `2048x2048` | `33.174 ms` | `517.9 GFLOP/s` (`74.3%` FP64 peak) | `0.0` |
| `matmul_f32` (`sm_70` `128x128x8`) | `2048x2048` | `0.726 ms` | `23.68 TFLOP/s` (`53.1%` to `53.7%` FP32 peak) | `8.10e-7` |
| `matmul_f32` (`sm_70` `128x128x8`) | `4096x4096` | `6.166 ms` | `22.29 TFLOP/s` | `1.15e-6` |
| `matmul_bf16_f32acc_128` (`sm_89` TC) | `4096x4096` | `2.259 ms` | `60.85 TFLOP/s` (`min 1.998 ms = 68.79 TF/s`) | `2.67e-3` |
| `matmul_f16_f32acc_128` (`sm_89` TC) | `4096x4096` | `2.233 ms` | `61.56 TFLOP/s` (`min 1.994 ms = 68.93 TF/s`) | `3.33e-4` |
| `matmul_f16_f16acc_128` (`sm_89` TC) | `4096x4096` | `1.256 ms` | `109.40 TFLOP/s` (`~61%` peak) | `3.33e-3` |
| `matmul_nt_fp8_e4m3_f32acc_128` (`sm_89` TC) | `4096x4096` | `1.023 ms` | `134.38 TFLOP/s` (`~76%` peak) | `3.61e-2` |
| `matmul_nt_fp8_e4m3_f16acc_128` (`sm_89` TC) | `4096x4096` | `0.726 ms` | `189.30 TFLOP/s` (`min 0.706 ms = 194.63 TF/s`) | `3.35e-2` |
| 3-layer MLP `fp8_e4m3_f16acc` (fused NT) | `2048x2048->2048->2048->64` | `0.253 ms` compute | `137.97 TFLOP/s` (`2,707x` vs CPU `f64`) | `4.79e-2` |
| `blood_nv_saxpy_f32` (Blood -> NVPTX64, L2) | `4,194,304` (`48 MiB`) | `0.075 ms` compute | `670.2 GB/s` (`6.0x` vs CPU `1T`) | `0.0` (bit-exact) |
| `blood_nv_saxpy_16m_f32` (Blood -> NVPTX64, DRAM) | `16,777,216` (`192 MiB`) | `0.361 ms` compute | `557.1 GB/s` (`82.9%` GDDR6X peak, `13.2x` vs CPU `1T`) | `0.0` (bit-exact) |
| `blood_nv_gelu_f32` (Blood -> NVPTX64) | `4,194,304` (`32 MiB`) | `0.068 ms` compute | `494.7 GB/s` / `618.4 GF/s` (`617.9x` vs CPU `1T`) | `2.33e-8` |
| `blood_nv_row_softmax_f32` (Blood -> NVPTX64) | `4096x1024` (`32 / 80 MiB`) | `0.646 ms` compute | `52.0 GB/s` ideal / `129.9 GB/s` actual (`31.7x`) | `7.64e-8` |
| `blood_nv_row_layernorm_f32` (Blood -> NVPTX64) | `4096x1024` (`32 / 64 MiB`) | `0.483 ms` compute | `69.5 GB/s` ideal / `138.9 GB/s` actual (`7.5x`) | `4.72e-8` |

Note: The `artifacts/gpu-benchmarks-raw.json` table above records the prior baseline before upgrading `blood_nv_row_softmax_f32` and `blood_nv_row_layernorm_f32` to 32-lane warp-cooperative `shfl.sync` reductions (`rows * 32` threads, block size `256`). `blood_nv_saxpy_f32` (`48 MiB`) fits in the `48 MiB` L2 cache, so `blood_nv_saxpy_16m_f32` (`192 MiB`) isolates true GDDR6X DRAM throughput (`557.1 GB/s` vs `672.3 GB/s` peak). Note: `nvidia-smi` sits at `/usr/lib/wsl/lib/nvidia-smi` on WSL2 (off default `PATH`), observed separately as driver `621.47`, `2640 MHz` SM, `10501 MHz` mem, `54.30 C`, `56.84 W`.

## 4. Upstream Anomaly gap spec (no fork required today)

Forking `anomalyco/blood` is not required for `nvptx64` kernel compilation because `tools/compile-blood-nvptx.py` compiles safe Blood source via stock `blood 0.0.19 --emit ir` + LLVM 18. Only the following narrow upstream additions remain missing in `anomalyco/blood`:

1. **`pkg/gpu` raw-handle bridge.** Expose a capability-gated adapter inside `pkg/gpu` so external native backends like `bml.gpu` can construct and inspect linear GPU handles while keeping payload fields private to ordinary callers.
2. **`ShaderFormat.Ptx` variant.** Extend `pub enum ShaderFormat` in `pkg/gpu/handles.blood` with `Ptx` (and optionally `Cubin` / `Fatbin`) so CUDA Driver API backends can implement `service Gpu` directly via `Gpu.compile_shader(.Ptx, ptx_bytes)`.
3. **Native compiler (`compiler/`) `--target nvptx64` backend and sub-32-bit float types.** Adding first-class `nvptx64-nvidia-cuda` target lowering plus built-in `f16` / `bf16` / `fp8` scalar types and NVVM intrinsic declarations would eliminate the external `opt-18` / `llc-18` IR rewrite script.
