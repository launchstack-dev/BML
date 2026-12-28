# Session state

Updated: 2026-12-28 (UTC), after completing Wave 2/3 integration (warp-cooperative NVPTX64 + `GpuAutograd`, Kaiming + `ConvTranspose1d/2d` + `Conv3d`, calibrated tree `predict_proba` + SAMME + MAD Huber + `SpectralClustering` + `TSNE`, `BoolNdArray`/`I64NdArray` fancy indexing + `eigh_generalized`, `CoxPH` + `KalmanFilter`/`Sarimax`, CI gates, and [upstream-anomaly-watch.md](upstream-anomaly-watch.md)).

## Goal

Build the Blood AI stack (`bml.*`) end to end with module-by-module parity against pinned Python oracles. Pure-Blood runtime by default; Python only under `reference/` as a dev oracle. Optional `bml.gpu` loads vendor drivers via dlopen and is off by default.

## Resume automations (verified active 2026-12-25)

- `aut_2a07422ad0018Tqcf3k143BaPx` - BML 5h quota checkpoint (every 5 hours, UTC; next 2026-12-25T08:11:35Z, fired 10 times)
- `aut_2a074235f0018C5PlkVoiXcsWT` - BML weekly quota resume (every 167 hours, UTC; next 2026-12-30T00:11:35Z)
- `aut_2a07423f5001u2Y9BbgbrNfXx8` - BML monthly quota resume (cron `10 0 1 * *`, UTC; next 2027-01-01T00:10:00Z)

When a timer resumes work: read this file and `docs/roadmap.md`, run `bash tools/stage1-e2e.sh`, repair any partial files, then continue the next pending item below.

## Verified state now

`bash tools/stage1-e2e.sh` and the 11-package CI `blood lint` gate pass end to end:

- **442/442 workspace unit tests** (`423` pure-Blood incl. `135` `bml.ml`, `56` `bml.torch`, `49` `bml.statsmodels`, `41` `bml.linalg`, `21` `bml.array`, `4` `bml.ptx` + `19` opt-in `bml.gpu`) in a fresh isolated ext4-staged store (`BLOOD_NO_VERDICT_CACHE=1`), **0 lint findings** across all 11 CI-gated hand-written packages (`core`, `array`, `linalg`, `sci`, `statsmodels`, `ml`, `vision`, `audio`, `ptx`, `gpu`, `examples`)
- **311/311 conformance cassettes** (15 modules, including `64` `bml.torch`, `64` total scikit-learn / `41` `ml`, `60` `array`, `15` `linalg`, `27` `statsmodels`) against pinned NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, statsmodels 0.15.0, scikit-learn 1.10.0, PyTorch 2.16.0+cpu, torchvision 0.29.2+cpu, torchaudio 2.11.1+cpu
- **14 workspace packages**, **9 locked `.Blood` dependencies** in `package.lock` (`arrow`, `blas`, `csv`, `flac`, `gguf`, `gpu`, `image`, `lz4`, `parquet`); default `bml.*` binaries keep sole `DT_NEEDED = [libc.so.6]`
- Standalone `bml.examples` binary runs tabular ML, frame, statsmodels, sci/linalg, Conv2d/Transformer, vision, audio, bundled datasets, and official `.Blood` package demos

Latest slices:
- `2026-12-28` (Wave 2/3): CI gates (`ci.yml` oracle replay, codegen/NVPTX SHA-256 sync, 11-package `blood lint` = `0 findings`); warp-cooperative NVPTX64 softmax/LayerNorm reductions (`0B` spills) + `GpuAutograd` reverse-mode tape (`BMT2` interop + CPU fallback); Kaiming uniform init + 5D `TensorShape.d5` + `ConvTranspose1d`/`ConvTranspose2d`/`Conv3d` autograd (`+3` torch cassettes); calibrated tree/ensemble `predict_proba` (`BMW3`), Gini SAMME `AdaBoostClassifier`, MAD `HuberRegressor`, `SpectralClustering`, `TSNE` (`+4` ml cassettes); `BoolNdArray`/`I64NdArray` fancy indexing + `argsort_f64` + `eigh_generalized` (`+2` array, `+1` linalg cassettes); `CoxPH` + `KalmanFilter`/`Sarimax` (`+2` statsmodels cassettes); upstream `anomalyco/blood` audit in [upstream-anomaly-watch.md](upstream-anomaly-watch.md); full `stage1-e2e.sh` pass (`stage1-judge-report.json` SHA-256 `1eb1f34dfeef9f7f908686b674e0b0249412baece18663bf77c777c7c3705e99`).
- `2026-12-28`: `bml.ml` text extraction (`packages/ml/text.blood`: `tokenize_text`, `CountVectorizer`, `TfidfTransformer`, `TfidfVectorizer`, 3 unit tests, 4 sklearn cassettes), fixed missing `.toarray()` at `reference/oracles/gen_ml_wave3.py:828`, `OneVsRestLogistic` and `OneVsRestSvm` (`packages/ml/multiclass.blood`, 2 unit tests, 2 sklearn cassettes), and full markdown/plot/KPI sync (`stage1-judge-report.json` SHA-256 `dfa4d3bb7725f3f0fe6bb2d582f5374625546df5b209e22bad372932835b5cb1`).
- `2026-12-27`: pure-Blood `bml.ptx` (`packages/ptx`, 4 tests, zero FFI), zero-fork Blood->NVPTX64 pipeline (`tools/compile-blood-nvptx.py`), `sm_89` Tensor Cores (`189.30 TF/s` `4096 fp8_e4m3_nt_f16acc`, 100% matrix verified, non-oracle FP8 `1.05x` static calibration), `16M` DRAM SAXPY (`557.1 GB/s`), hardened benchmark re-measurements (`23/23` Kaggle stage wins at uniform `w=2/s=20`, 6-speaker LOSO FSDD, chronological Bike Sharing), and `DBSCAN` (`packages/ml/cluster.blood`).
- `2026-12-26`: hardened numerical stability (`Gls` whitened TSS/`R^2`/`F`, whitened WLS/GLS diagnostics, row-equilibrated `solve`/`inv` + `slogdet`, Bluestein `O(n log n)` FFT, zero-alloc `solve_cg`, centered QR/SVD `LinearRegression`, cancellation-free RBF SVM and centered CART regression, `Op.Div` underflow-safe backward), upgraded CPU BLIS `6x8` SIMD GEMM + `SimdBlas` + zero-alloc `f32 -> f64` panel packing + `Session` buffer recycling + `Op.Linear`.

Environment notes: Blood checks must run from the ext4-staged workspace (`tools/stage1-e2e.sh` stages to `/tmp/bml-e2e-ws`) because locked `.Blood` package mounts differ on the v9fs `/mnt/f` mount. WSL Ubuntu on D: failed to start while D: was full (1.4 MB free); freeing space via the `D:\ModelCaches` junction to `F:\ModelCaches` restored it.

## Remaining pending items (from docs/parity scorecards)

1. `bml.ml`: additional manifold learning (`UMAP`). (`DBSCAN`, OvR wrappers, text TF-IDF, calibrated `predict_proba`, `SpectralClustering`, and `TSNE` done 2026-12-27..28.)
2. `bml.statsmodels`: VAR, GEE, mixed linear models. (`CoxPH`, `KalmanFilter`, and state-space `Sarimax` done 2026-12-28.)
3. `bml.sci`: multidimensional `ndimage` filtering, `linprog` (LP/MIP), stiff implicit BDF ODEs.
4. `bml.linalg`: `logm`/`sqrtm`, Sylvester solver. (`eigh_generalized` and `solve_discrete_lyapunov` done 2026-12-28.)
5. `bml.array`: complex `NdArray` dtype. (`BoolNdArray`/`I64NdArray` fancy indexing & `argsort_f64` done 2026-12-28.)
6. `bml.vision`: large ResNet/ViT backbones, video decoding.
7. `bml.audio`: MP3/Opus codecs, RNN-T/Conformer speech models, optional FFmpeg FFI.
8. Stage 6+: optional OpenBLAS CPU FFI backend, Blood `v0.0.25` compiler upgrade (see [upstream-anomaly-watch.md](upstream-anomaly-watch.md)). (Resident `GpuSession`, `GpuAutograd`, and CI regression gates are implemented.)

## Constraints / tips

- Quota interruptions can kill subagents mid-edit. After any timer fires, run the full proof, inspect partial files, and record the exact next step here before continuing.
- Use isolated stores (`--db /tmp/bml-<name>-db`) for package runs; the default store on `/mnt/f` can supersede concurrent runs and reject locked package mounts.
- After fixture changes: regenerate with the owning venv, run `reference/oracles/emit_blood_conformance.py`, update `reference/check_fixtures.py` manifest IDs, and update the counts in `README.md`, `docs/parity/README.md`, and `docs/roadmap.md`.
- Never add Python, C, or native library runtime dependencies to default Blood packages. Optional acceleration stays behind explicit FFI/dlopen with a pure CPU fallback.
