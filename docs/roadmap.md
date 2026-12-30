# Roadmap

Stages are ordered by dependency and verification evidence. A stage milestone is complete only when every exit gate passes on the pinned Blood 0.0.25 compiler and pinned dev-only Python oracle environments (`bash tools/stage1-e2e.sh`). Remaining long-tail upstream families stay explicitly marked `pending` in [docs/parity/](parity/README.md).

## Status markers

- `[x]` implemented and covered by passing unit tests and/or oracle conformance cassettes.
- `[~]` partially implemented or broader multi-year depth still open.
- `[ ]` pending.

## Stage 0: Bootstrap and contracts

Goal: make the compiler, workspace, oracle pins, fixture format, and core architectural contracts reproducible.

- [x] Checksummed Blood 0.0.25 bootstrap script for Linux x86_64 and arm64: `tools/bootstrap-blood.sh`.
- [x] Workspace manifest `workspace.blood` with `members: ["packages/*"]`.
- [x] `bml.core` implemented with 4 unit tests: typed `Error`, `SplitMix64` RNG, IEEE CRC-32, little-endian helpers, `BML1` sealed envelope codec.
- [x] `bml.array` foundation implemented with unit tests.
- [x] Architecture, parity policy, benchmark policy, and ADRs 0001 to 0005 recorded.
- [x] Dev-only Python reference harness and pinned locks recorded (`reference/requirements-stage1.lock`, `reference/versions-stage1.json`, `reference/versions-external.json`).
- [x] Cassette schema `bml.conformance.v1` and self-tested judge (`reference/check_fixtures.py`, `reference/judge.py`) verified.

**Stage 0 status: complete.**

## Stage 1: Walking skeleton

Goal: end-to-end pure-Blood tabular ML workflows from input to fitted model, metrics, sealed persistence, and oracle comparison.

- [x] `bml.array` f32/f64 1D `Vector` and dense 2D `Array` arithmetic, 2D broadcasting, matmul/matvec, and reductions.
- [x] `bml.ml` Stage 1 estimators (`StandardScaler`, `LinearRegression`, `Ridge`, `LogisticRegression`), `Pipeline`, `train_test_split`, and core metrics.
- [x] Versioned CRC-32 model persistence (`BMML` v1 inside `BML1` envelope) with corruption/truncation rejection tests.
- [x] Pure-Blood `bml.conformance` replay binary and `reference/judge.py` passing all 77 Stage 1 cassettes.
- [x] Synthetic and CSV workflows in `bml.examples` plus one-command proof `tools/stage1-e2e.sh`.

**Stage 1 status: complete** (77/77 Stage 1 cassettes passing).

## Stage 2: Numeric core and linear algebra

Goal: dense/strided N-D arrays, dense linear algebra, and scientific computing routines with oracle parity.

- [x] `bml.array` arbitrary-rank strided f64 `NdArray` (`slice`, `slice_axis`, `permute`, `transpose`, `reshape`, `to_contiguous`, N-D broadcasting, arbitrary-axis reductions, NaN/+Inf/-Inf masks), `ComplexNdArray` (N-D broadcasting arithmetic, `conj`/`abs`/`angle`, views, `matmul_2d`, reductions), `BoolNdArray`/`I64NdArray` boolean & integer fancy indexing (`mask_select`, `where_mask`, `take_flat`, `take_axis`, `argsort_f64`), cache-packed BLIS `6x8` `f64x4` SIMD FMA GEMM (with streaming zero-alloc `f32 -> f64` panel packing), plus official `blas` (`blas.Blas` service bridge and zero-alloc general `SimdBlas` layer supporting all transpose pairs and arbitrary leading dimensions) (**27 tests, 61 cassettes pass**).
- [x] `bml.linalg` dense f64 row-equilibrated `solve`, `solve_matrix`, `inv`, `slogdet`, `det`, `lu`, `cholesky`, `qr` (`qr_r_and_qty`), `eigh`, `eigh_generalized`, general `eig` (Hessenberg + Francis double-shift QR), real `schur`, `svd`, `lstsq`, `pinv`, `matrix_rank`, `expm`, `sqrtm`, `logm`, `solve_sylvester`, and matrix norms (**46 tests, 17 cassettes pass**).
- [x] `bml.sci` special & incomplete functions, 8 probability distributions (`Normal`, `StudentT`, `ChiSquare`, `Exponential`, `GammaDist`, `BetaDist`, `PoissonDist`, `BinomialDist`), hypothesis tests (`ttest_1samp`, `ttest_ind`, `chi2_contingency`, `ks_1samp`, `mannwhitneyu`), quadrature (`trapezoid`, `simpson`, adaptive `quad`), explicit `solve_ivp_rk4` and stiff implicit `solve_ivp_bdf`, optimization (`brentq`, `minimize_scalar_golden`, `nelder_mead`, SVD `least_squares`, two-phase Simplex `linprog`, branch-and-bound `linprog_mip`), `interp1d_linear` and `CubicSpline`, radix-2 SoA `FftPlan` and modular-phase Bluestein `O(n log n)` `fft`, signal processing (`lfilter`, `periodogram`, `welch`, windows), 2D `ndimage` filters (`gaussian_filter_2d`, `uniform_filter_2d`, `sobel_2d`, `median_filter_2d`), spatial distances/KNN, and `Csr` sparse matrices + zero-allocation SIMD `solve_cg` (**55 tests, 51 cassettes pass**).
- [x] Reproducible `--release --opt 3` CPU benchmarks and thread-count invariance recorded in [benchmarks.md](benchmarks.md) following [benchmark-policy.md](benchmark-policy.md).
- [ ] Long-tail extensions (N-D >2D `ndimage` filtering and morphological ops, large-scale interior-point LP) remain `pending` in scorecards.

**Stage 2 status: v1 target families complete** (129 numeric-core cassettes passing across `array`, `linalg`, and `sci`).

## Stage 3: Frame and statistical models

Goal: typed masked tabular analytics and cross-sectional, generalized linear, robust, survival, and time-series statistical models without formula eval or pickle.

- [x] `bml.frame`: typed columns (`F64`, `F32`, `I64`, `Bool`, `Str`) with validity masks, selection/filtering/null-last sort, null-propagating column & DataFrame arithmetic, `inner_join`/`left_join`, `groupby_agg`, `pivot_table`/`melt`/`get_dummies`, `rolling_*`/`expanding_*`/`ewm_mean`, string/categorical/ISO-date helpers, CSV & TSV parser/exporter, official `csv`/`arrow` (`RecordBatch` + IPC stream)/`parquet` (metadata, column stats, exact `INT32`/`INT64` sums) bridges, and `BMDF` sealed binary codec - **31 tests, 18 pandas 3.1.2 cassettes pass**.
- [x] `bml.statsmodels`: `Ols`, `Wls`, `Gls` (whitened TSS/`R^2`/`F`), 6-family `Glm` (Gaussian, Binomial, Poisson, Gamma, InverseGaussian, NegativeBinomial with links and offset/exposure), `Gee` (clustered Gaussian/Binomial/Poisson with `Independence`/`Exchangeable`/`Ar1` correlation and Liang-Zeger sandwich SEs), `MixedLm` (exact profiled REML/MLE random-intercept and random-slope mixed effects with BLUP random effects), `Logit`, `Probit`, `Poisson`, `Rlm` Huber-T, `RidgeOls`, whitened OLS/WLS/GLS influence & specification diagnostics (`hat_diagonals`, standardized/studentized residuals, `cooks_distance`, `durbin_watson`, `jarque_bera`, `breusch_pagan`, VIF, `Hc0`..`Hc3` sandwich SEs), time series (`AutoReg` with AIC/BIC order selection and Wold intervals, `Var` with `VarTrend`, Luetkepohl AIC/BIC/HQIC/FPE `select_order`, multi-step Gaussian forecast intervals, companion stability/roots, IRF/cumulative IRF, and FEVD, `SimpleExpSmoothing`, `Holt`, `seasonal_decompose`, `acf`, `pacf`, `ljung_box`, `adfuller`, `KalmanFilter`, `solve_discrete_lyapunov`, state-space `Sarimax`), `KaplanMeier` and `CoxPH` (Breslow) survival models, and `BMSM` sealed persistence - **62 tests, 34 statsmodels 0.15.0 cassettes pass**.
- [x] End-to-end pure-Blood frame (`BMDF`) and statsmodels (`BMSM`) workflows verified in `bml.examples`.
- [ ] Full row-level Parquet DataFrame decoding (not yet exposed in `parquet@v0.0.25`) remains `pending`.

**Stage 3 status: v1 target families complete** (52 tabular & statistical cassettes passing).

## Stage 4: scikit-learn breadth

Goal: broad classical ML coverage with non-identifiability handling and pickle-free persistence for fitted estimators.

- [x] Preprocessing, imputation, and feature engineering: `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `SimpleImputer`, `OneHotEncoder`, `PolynomialFeatures`.
- [x] Feature selection: `VarianceThreshold`, `SelectKBest` (ANOVA F and chi2), `RFE`.
- [x] Linear, sparse, and robust estimators: `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `HuberRegressor`, `SGDClassifier`, `SGDRegressor`, `LogisticRegression`.
- [x] Neighbors, naive Bayes, SVM, and GP: `KNeighborsClassifier`/`Regressor`, `GaussianNB`/`MultinomialNB`/`BernoulliNB`, SMO `SvmClassifier` (`Linear`/`Rbf`/`Polynomial`/`Sigmoid`) & `SvmRegressor`, RBF `GaussianProcessRegressor`.
- [x] Trees and ensembles: calibrated per-leaf `predict_proba` CART `DecisionTreeClassifier`/`Regressor`, `BaggingClassifier`/`Regressor`, `RandomForestClassifier`/`Regressor`, Gini SAMME `AdaBoostClassifier`, `GradientBoostingRegressor`.
- [x] Unsupervised, manifold, & calibration: `KMeans` (k-means++), `DBSCAN`, `SpectralClustering`, `TSNE`, `Umap` (with out-of-sample `transform`), sign-canonicalized `PCA`, EM `GaussianMixture` (full/diag), PAVA `IsotonicRegression`.
- [x] Multiclass wrappers & text extraction: `OneVsRestLogistic`, `OneVsRestSvm`, `tokenize_text`, `CountVectorizer`, `TfidfTransformer`, `TfidfVectorizer`.
- [x] Model selection & metrics: `train_test_split`, `KFold`, `StratifiedKFold`, `cross_val_score`, `GridSearchCV`, multiclass `confusion_matrix`, `precision`/`recall`/`f1`, `mean_absolute_error`, `log_loss`, tie-aware `roc_auc_score`.
- [x] Sealed persistence (`BMML`, `BMS4`, `BMW3`) with bit-identical reload and corruption tests across all core fitted estimators - **141 tests, 64 cassettes pass**.

**Stage 4 status: v1 target families complete** (64 ML cassettes and 141 ML unit tests passing).

## Stage 5: PyTorch CPU v1

Goal: pure-Blood CPU deep learning with explicit `Session`/`Tape` autograd, spatial/recurrent/attention layers, optimizers, schedulers, batching, and pickle-free checkpoints.

- [x] N-D logical `TensorShape` (`1D`..`5D`), explicit `Session`/`Tape`, `enter_no_grad`, `detach`, `compact_tape`, `clear_tape`, and `clip_grad_norm`.
- [x] Differentiable elementwise, broadcast, reduction, transpose, reshape, slice, and element indexing kernels.
- [x] Layers: `Linear`, `Mlp`, `Sequential`, `Conv1d`, `Conv2d`, `Conv3d`, `ConvTranspose1d`, `ConvTranspose2d`, `MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d`, `Flatten`, `LayerNorm`, `BatchNorm`, `Dropout`, `Embedding`, `Rnn`/`Gru`/`Lstm`, `scaled_dot_product_attention` (`None`/`Causal`/`Additive` masks), `MultiHeadAttention`, and `TransformerEncoderLayer`, with Glorot and PyTorch-parity fan-in Kaiming uniform (`new_kaiming`) constructors.
- [x] Losses, optimizers, schedulers, and data loading: `mse`, `bce_with_logits`, `cross_entropy_logits`, `Sgd`, `Adam`, `AdamW`, `Rmsprop`, `Adagrad`, `StepLr`, `MultiStepLr`, `CosineAnnealingLr`, `ExponentialLr`, `BatchSampler`, and `DataLoader`.
- [x] Sealed parameter codecs (`BMTP` positional and `BMT2` named N-D `ParamMap`) plus official `gguf` v2/v3 tensor loader (`F32`/`F16`/`F64`) verified with training and reload tests in `bml.torch` and `bml.examples` - **56 torch tests and 64 PyTorch 2.16.0+cpu cassettes pass**.

**Stage 5 status: v1 target families complete** (64 PyTorch CPU cassettes and 56 unit tests passing).

## Stage 6: Depth, performance, GPU, vision, and audio

Goal: add pure-Blood vision and audio modalities with pinned oracles plus optional vendor-driver GPU acceleration without weakening the pure-Blood default build.

- [x] Default pure-Blood packages (`core`, `array`, `linalg`, `sci`, `frame`, `statsmodels`, `ml`, `torch`, `vision`, `audio`, `ptx`, `conformance`, `examples`) build and pass all tests with zero C/CUDA link dependencies (`DT_NEEDED = [libc.so.6]`).
- [x] Standalone pure-Blood `bml.ptx` (`packages/ptx`, `caps: []`, `deps: []`, zero FFI) provides typed PTX IR, verifier, emitter, `f16`/`bf16`/`fp8` codecs, `sm_70` `64x64x16` & `sm_89` PTX ISA 8.7 Tensor Core generators, plus zero-fork Blood-source warp-cooperative NVPTX64 compilation (`tools/compile-blood-nvptx.py` & `packages/ptx/blood_kernels.blood`) - **4 tests, 0 lint findings**.
- [x] Optional `bml.gpu` (`packages/gpu`) dynamically loads `libcuda.so.1` via `dlopen`/`dlsym` (`cuda_shim.c`), pairs official `pkg/gpu` (`LeaseTracker`, `FrameRing`, `LruIndex`, `Gpu.Sim`) with sealed handle tokens, `bml.ptx` (`sm_70` + `sm_89` Tensor Cores), warp-cooperative Blood->NVPTX64 kernels (`0B` spills), and the opt-in `bml.gpu.Autograd` reverse-mode tape executor (`BMT2` `ParamMap` interop + automatic CPU fallback), verified on both local NVIDIA GeForce RTX 4070 Ti SUPER (`sm_89`, Blood `0.0.25`: `4096x4096` `fp8_e4m3_nt_f16acc` `202.17 TFLOP/s` 100% matrix verified, large FP8 MLP `149.09 TFLOP/s`, Blood->NVPTX64 `580.9 GB/s` DRAM `16M` SAXPY / `732.0 GB/s` L2 `4M` SAXPY / `652.9 GB/s` GELU / `269.1 GB/s` warp softmax / `657.6 GB/s` warp LayerNorm) and live Google Colab NVIDIA Tesla T4 (`sm_75`, `23/23` `ptx`+`gpu` tests, `51` `run-gpu-benchmarks.sh` rows, `4.13 TFLOP/s` `4096x4096` `f32` SIMT) (**19 tests, 0 lint findings**, see [gpu-architecture.md](gpu-architecture.md)).
- [x] `bml.vision` pinned against `torchvision==0.29.2+cpu` (`ImageTensor`, pure-Blood PPM/PGM + official `image` PNG/JPEG/GIF/WebP/BMP/QOI codecs and Lanczos resampling, spatial/color transforms, `box_iou`/`nms`, `ImageDataset`, `SmallConvNet` `BMV1` with Glorot & Kaiming constructors, plus `BatchNorm2d`, `ResidualBasicBlock`, `ResNet` (`resnet18`/`resnet34`), and `bml.vision.Transformer` (`vit_b_16`) with `BMT2` persistence) (**17 tests, 8 cassettes pass**).
- [x] `bml.audio` pinned against `torchaudio==2.11.1+cpu` (`Waveform`, pure-Blood PCM16 WAV + official RFC 9639 `flac` codecs, `stft`/`istft`, `spectrogram`, HTK/Slaney `mel_filterbank`, `mel_spectrogram`, `amplitude_to_db`, `mfcc`, sinc `resample`, SpecAugment, `bml.audio.Dataset`, `bml.audio.Classifier` `BMA1` with Glorot & Kaiming constructors, plus `ConformerEncoder`, exact log-space `ctc_loss`/`ctc_greedy_decode`, and `RnntModel`/`rnnt_loss` with `BMT2` persistence) (**15 tests, 7 cassettes pass**).
- [x] Upgraded toolchain and locked dependencies (`10` entries in `package.lock`) to Blood `v0.0.25`; re-measured policy-compliant `--release --opt 3 --lto thin` CPU, optional CUDA PTX, and six-dataset Kaggle benchmarks in [benchmarks.md](benchmarks.md) and [kaggle-benchmarks.md](kaggle-benchmarks.md); `.github/workflows/ci.yml` gates oracle replay, codegen/NVPTX hash sync, 11-package `blood lint` (`0 findings`), and link purity (`DT_NEEDED = [libc.so.6]`); upstream `anomalyco/blood` audit recorded in [upstream-anomaly-watch.md](upstream-anomaly-watch.md).
- [ ] Optional OpenBLAS CPU FFI backend (`blas.cblas.Live` kept opt-in outside default deps), MP3/Opus codecs, video decoding, and future Blood `v0.0.26` compiler upgrade remain future Stage 6+ work.

**Stage 6 status: v1 milestone complete** (`bash tools/stage1-e2e.sh` and live remote Colab Tesla T4 GPU verification via `tools/bml_colab.ipynb` pass **496/496 unit tests** = `477` pure-Blood + `19` opt-in `bml.gpu`, and **324/324 conformance cassettes** across **15 modules**).
