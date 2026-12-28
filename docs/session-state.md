# Session state

**REMOTE COLAB EXECUTION ACTIVE (2026-12-28 UTC): local PC compute remains paused per user request ("pause progress and make sure that we use colab instead of using local I wanna game").**
Do not run local Blood/Python builds, tests, benchmarks, or GPU workloads. Local WSL2 CUDA is disabled by default in `packages/gpu/cuda_shim.c`, `tools/compile-blood-nvptx.py`, and `tools/run-gpu-benchmarks.sh` (`BML_ALLOW_LOCAL_CUDA=1` opts in; `BML_CUDA_DISABLE=1` forces CPU fallback). Run all execution remotely on Google Colab via `tools/bml_colab.ipynb` or the `colab` CLI. All three local resume automations remain paused.

Updated: 2026-12-28 (UTC), after verifying the local WSL2 GPU lockout, Colab workflow (`tools/bml_colab.ipynb`), and `bml.statsmodels` `VAR` slice remotely on Google Colab (`blood 0.0.25`, `446/446` unit tests, `0` lint findings across all 11 packages, `316/316` conformance cassettes, `DT_NEEDED = [libc.so.6]`).

## Goal

Build the Blood AI stack (`bml.*`) end to end with module-by-module parity against pinned Python oracles. Pure-Blood runtime by default; Python only under `reference/` as a dev oracle. Optional `bml.gpu` loads vendor drivers via dlopen and is off by default.

## Resume automations (PAUSED 2026-12-28 at user request)

- `aut_2a07422ad0018Tqcf3k143BaPx` - BML 5h quota checkpoint - **paused** (next was 2026-12-28T21:11:35Z)
- `aut_2a074235f0018C5PlkVoiXcsWT` - BML weekly quota resume - **paused** (next was 2026-12-30T00:11:35Z)
- `aut_2a07423f5001u2Y9BbgbrNfXx8` - BML monthly quota resume - **paused** (next was 2027-01-01T00:10:00Z)

Do not resume these timers or run local compute until the user says local execution is allowed. Execute remotely on Google Colab (`tools/bml_colab.ipynb`).

## Verified state now

Verified remotely on Google Colab (isolated CPU VM, Ubuntu 24.04.5 LTS, Clang 18.1.3, `blood 0.0.25`, `/content/oracle-venv` with `numpy==2.5.5`, `scipy==1.18.1`, `statsmodels==0.15.0`, `scikit-learn==1.10.0`):

- **446/446 workspace unit tests** (`427` pure-Blood incl. `135` `bml.ml`, `56` `bml.torch`, `52` `bml.statsmodels`, `41` `bml.linalg`, `22` `bml.array`, `4` `bml.ptx` + `19` opt-in `bml.gpu` CPU-fallback) in a fresh isolated store (`BLOOD_NO_VERDICT_CACHE=1`), **0 lint findings** across all 11 CI-gated hand-written packages (`core`, `array`, `linalg`, `sci`, `statsmodels`, `ml`, `vision`, `audio`, `ptx`, `gpu`, `examples`)
- **316/316 conformance cassettes** (15 modules, including `64` `bml.torch`, `64` total scikit-learn / `41` `ml`, `60` `array`, `15` `linalg`, `32` `statsmodels` incl. 5 new VAR cassettes; `stage1-judge-report.json` SHA-256 `42815ec4aa1a72495b1a446791bf21ee9abf109fa891a017313c291e1ac7b82f`) against pinned NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, statsmodels 0.15.0, scikit-learn 1.10.0, PyTorch 2.16.0+cpu, torchvision 0.29.2+cpu, torchaudio 2.11.1+cpu
- **Local WSL2 GPU lockout verified**: `cc -std=c11 -O2 -Wall -Wextra -c packages/gpu/cuda_shim.c` (0 warnings), simulated `WSL_DISTRO_NAME=Ubuntu` and `BML_CUDA_DISABLE=1` pass `19/19` `bml.gpu` CPU-fallback tests and make `tools/run-gpu-benchmarks.sh` exit with code `2`; `Not run:` live Colab CUDA hardware timings deferred while an unrelated Colab session holds the GPU slot
- **14 workspace packages**, **10 locked `.Blood` dependencies** in `package.lock` pinned to `anomalyco/blood@v0.0.25` (`arrow`, `blas`, `csv`, `flac`, `gguf`, `gpu`, `image`, `lz4`, `parquet`, `snappy`); `bml.ptx` is 100% standalone (`caps: []`, `deps: []`); default `bml.*` binaries keep sole `DT_NEEDED = [libc.so.6]`
- Standalone `bml.examples` binary runs tabular ML, frame, statsmodels, sci/linalg, Conv2d/Transformer, vision, audio, bundled datasets, and official `.Blood` package demos

Latest slices:
- `2026-12-28` (Colab remote workflow + local WSL2 CUDA lockout + `bml.statsmodels` VAR): disabled local WSL2 CUDA by default in `packages/gpu/cuda_shim.c`, `tools/compile-blood-nvptx.py`, and `tools/run-gpu-benchmarks.sh` (`BML_ALLOW_LOCAL_CUDA=1` opt-in, `BML_CUDA_DISABLE=1` force-CPU) and added `tools/bml_colab.ipynb`; implemented `packages/statsmodels/var.blood` (`VarTrend`, `Var`, `VarResults`, `VarOrderSelection`, `VarForecastInterval`, `VarIrf`, `VarFevd`; OLS equation-by-equation VAR with trends `n`/`c`/`ct`/`ctt`, Luetkepohl AIC/BIC/HQIC/FPE `select_order`, Gaussian forecast intervals, companion stability/root moduli, non-orthogonal + Cholesky-orthogonal IRF/cumulative IRF, FEVD) + `packages/statsmodels/var_tests.blood` (`+3` unit tests, `+5` statsmodels 0.15.0 cassettes); verified `446/446` tests, `0` lint findings, `316/316` cassettes, and updated `docs/plots/conformance_kpi_coverage.svg` remotely on Google Colab.
- `2026-12-28` (Blood `v0.0.25` upgrade + re-benchmark): upgraded `tools/bootstrap-blood.sh`, `.github/workflows/ci.yml`, `tools/compile-blood-nvptx.py`, and `package.lock` (10 deps including transitive `snappy`) to Blood `0.0.25` (`store vintage #e480e909`); made `packages/ptx/package.blood` zero-dependency (`deps: []`); eliminated `m * n` heap allocations in `SimdBlas` and added general `(.Trans, .Trans)` + arbitrary `lda`/`ldb`/`ldc` SIMD fast paths (`40.04x` over `blas.Ref` at `512^3 NN`, `21.53x` at `512^3 TT` `alpha=-0.75`); added `SmallConvNet.new_kaiming` and `AudioClassifier.new_kaiming`; regenerated `blood_nvptx_gen.blood` (`0B` spills, `src_sha = 4ad76a33...`); re-measured all 3 benchmark suites sequentially (`202.17 TF/s` fp8 TC, `580.9 GB/s` DRAM, `269.1 GB/s` warp softmax, `657.6 GB/s` warp layernorm, `23/23` Kaggle stage wins, `march_mania.rf_brier = 0.1953`, `vision_digits = 0.900`, `audio_fsdd.conv1d = 0.810`) and regenerated all 9 SVGs.
- `2026-12-28` (Wave 2/3): CI gates (`ci.yml` oracle replay, codegen/NVPTX SHA-256 sync, 11-package `blood lint` = `0 findings`); warp-cooperative NVPTX64 softmax/LayerNorm reductions (`0B` spills) + `GpuAutograd` reverse-mode tape (`BMT2` interop + CPU fallback); Kaiming uniform init + 5D `TensorShape.d5` + `ConvTranspose1d`/`ConvTranspose2d`/`Conv3d` autograd (`+3` torch cassettes); calibrated tree/ensemble `predict_proba` (`BMW3`), Gini SAMME `AdaBoostClassifier`, MAD `HuberRegressor`, `SpectralClustering`, `TSNE` (`+4` ml cassettes); `BoolNdArray`/`I64NdArray` fancy indexing + `argsort_f64` + `eigh_generalized` (`+2` array, `+1` linalg cassettes); `CoxPH` + `KalmanFilter`/`Sarimax` (`+2` statsmodels cassettes); upstream `anomalyco/blood` audit in [upstream-anomaly-watch.md](upstream-anomaly-watch.md); full `stage1-e2e.sh` pass (`stage1-judge-report.json` SHA-256 `1eb1f34dfeef9f7f908686b674e0b0249412baece18663bf77c777c7c3705e99`).
- `2026-12-28`: `bml.ml` text extraction (`packages/ml/text.blood`: `tokenize_text`, `CountVectorizer`, `TfidfTransformer`, `TfidfVectorizer`, 3 unit tests, 4 sklearn cassettes), fixed missing `.toarray()` at `reference/oracles/gen_ml_wave3.py:828`, `OneVsRestLogistic` and `OneVsRestSvm` (`packages/ml/multiclass.blood`, 2 unit tests, 2 sklearn cassettes), and full markdown/plot/KPI sync (`stage1-judge-report.json` SHA-256 `dfa4d3bb7725f3f0fe6bb2d582f5374625546df5b209e22bad372932835b5cb1`).
- `2026-12-27`: pure-Blood `bml.ptx` (`packages/ptx`, 4 tests, zero FFI), zero-fork Blood->NVPTX64 pipeline (`tools/compile-blood-nvptx.py`), `sm_89` Tensor Cores (`189.30 TF/s` `4096 fp8_e4m3_nt_f16acc`, 100% matrix verified, non-oracle FP8 `1.05x` static calibration), `16M` DRAM SAXPY (`557.1 GB/s`), hardened benchmark re-measurements (`23/23` Kaggle stage wins at uniform `w=2/s=20`, 6-speaker LOSO FSDD, chronological Bike Sharing), and `DBSCAN` (`packages/ml/cluster.blood`).
- `2026-12-26`: hardened numerical stability (`Gls` whitened TSS/`R^2`/`F`, whitened WLS/GLS diagnostics, row-equilibrated `solve`/`inv` + `slogdet`, Bluestein `O(n log n)` FFT, zero-alloc `solve_cg`, centered QR/SVD `LinearRegression`, cancellation-free RBF SVM and centered CART regression, `Op.Div` underflow-safe backward), upgraded CPU BLIS `6x8` SIMD GEMM + `SimdBlas` + zero-alloc `f32 -> f64` panel packing + `Session` buffer recycling + `Op.Linear`.

Environment notes: Blood checks must run from the ext4-staged workspace (`tools/stage1-e2e.sh` stages to `/tmp/bml-e2e-ws`) because locked `.Blood` package mounts differ on the v9fs `/mnt/f` mount. WSL Ubuntu on D: failed to start while D: was full (1.4 MB free); freeing space via the `D:\ModelCaches` junction to `F:\ModelCaches` restored it.

## Remaining pending items (from docs/parity scorecards)

1. `bml.ml`: additional manifold learning (`UMAP`). (`DBSCAN`, OvR wrappers, text TF-IDF, calibrated `predict_proba`, `SpectralClustering`, and `TSNE` done 2026-12-27..28.)
2. `bml.statsmodels`: GEE, mixed linear models. (`CoxPH`, `KalmanFilter`, state-space `Sarimax`, and `Var`/VAR lag selection/forecast/IRF/FEVD done 2026-12-28.)
3. `bml.sci`: multidimensional `ndimage` filtering, `linprog` (LP/MIP), stiff implicit BDF ODEs.
4. `bml.linalg`: `logm`/`sqrtm`, Sylvester solver. (`eigh_generalized` and `solve_discrete_lyapunov` done 2026-12-28.)
5. `bml.array`: complex `NdArray` dtype. (`BoolNdArray`/`I64NdArray` fancy indexing & `argsort_f64` done 2026-12-28.)
6. `bml.vision`: large ResNet/ViT backbones, video decoding.
7. `bml.audio`: MP3/Opus codecs, RNN-T/Conformer speech models, optional FFmpeg FFI.
8. Stage 6+: optional OpenBLAS CPU FFI backend, future Blood `v0.0.26` compiler upgrade when tagged (see [upstream-anomaly-watch.md](upstream-anomaly-watch.md)). (Blood `v0.0.25` upgrade, resident `GpuSession`, `GpuAutograd`, and CI regression gates are implemented.)

## Constraints / tips

- **Local compute is paused by user request (2026-12-28): do not run Blood checks/tests/benchmarks or GPU work on the local machine; use Colab (`tools/bml_colab.ipynb`).** All three quota timers are paused.
- Quota interruptions can kill subagents mid-edit. After any timer fires, run the full proof, inspect partial files, and record the exact next step here before continuing.
- Use isolated stores (`--db /tmp/bml-<name>-db`) for package runs; the default store on `/mnt/f` can supersede concurrent runs and reject locked package mounts.
- After fixture changes: regenerate with the owning venv, run `reference/oracles/emit_blood_conformance.py`, update `reference/check_fixtures.py` manifest IDs, and update the counts in `README.md`, `docs/parity/README.md`, and `docs/roadmap.md`.
- Never add Python, C, or native library runtime dependencies to default Blood packages. Optional acceleration stays behind explicit FFI/dlopen with a pure CPU fallback.
