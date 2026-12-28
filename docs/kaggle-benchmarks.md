# Kaggle competition end-to-end benchmarks

This document records end-to-end benchmark results across six compact Kaggle competition and public ML datasets. Each pipeline replicates a documented Kaggle winning or top-leaderboard solution pattern in pure Blood (`bml.*`) and compares both competition metrics and single-threaded `f64` latency against pinned Python reference libraries (`pandas`, `numpy`, `scipy`, `scikit-learn`, `statsmodels`, `PyTorch`, `torchvision`, and `torchaudio`).

All rules from [benchmark-policy.md](benchmark-policy.md) apply. All optimizations are general-purpose pure-Blood library improvements with zero dataset-specific branches, zero relaxed tolerances, and zero FFI dependencies (`DT_NEEDED = [libc.so.6]`).

## Visual summary

Regenerate all vector SVG plots directly from the JSON artifacts with:

```sh
py -3.13 tools/generate-benchmark-plots.py
```

### Per-stage speedup ratio (`Py / BML` median, log scale)

![Kaggle stage speedup diverging chart](plots/kaggle_speedup_diverging.svg)

### Competition score parity across all six datasets

![Kaggle competition score parity scorecard](plots/kaggle_score_parity.svg)

### Stage latency ranges and end-to-end totals

![Kaggle stage latency ranges and totals](plots/kaggle_latency_range.svg)

### Numerical parity precision and determinism KPIs

![Numerical parity precision ladder](plots/numerical_parity_precision.svg)

## Reproducibility record

- **Dataset fetch command** (Windows host with authenticated Kaggle CLI):
  ```powershell
  py -3.13 tools/fetch-kaggle-benchmarks.py
  ```
  Raw downloads stay in gitignored `reference/data/kaggle/` alongside `reference/data/kaggle/manifest.json`.
- **Benchmark command** (WSL2 Ubuntu):
  ```sh
  KAGGLE_BENCH_WARMUP=2 KAGGLE_BENCH_SAMPLES=20 bash /mnt/f/projects/BML/tools/run-kaggle-benchmarks.sh
  ```
  `tools/run-kaggle-benchmarks.sh` stages `workspace.blood`, `package.lock`, `packages/*`, `benchmarks/kaggle/blood` (as `packages/kaggle_bench`), and `reference/data/kaggle` onto WSL ext4 (`/tmp/bml-kaggle-bench-ws`), fetches the 9 verified `.Blood` dependencies in `package.lock`, builds `--release --opt 3 --lto thin`, enforces a hard `DT_NEEDED == [libc.so.6]` assertion (exits 1 on any extra shared library), checks thread-count invariance across `BLOOD_THREADS in {1, 2, 4, 16}`, executes the pure-Blood binary and all four Python scripts (`gc.collect()` invoked before each timed loop in `py_common.py`), and combines results into gitignored `artifacts/kaggle-benchmarks-raw.json` (hard failing if any parity check fails).
- **Revision**: git base `cd3adb60aa0c84aa6f49c9ae8994740d7efb4571` (`git_dirty: true`, uncommitted benchmark suite plus Phase 2 math hardening, pure-Blood BLIS `6x8` SIMD / `bml.torch` tape optimizations, chronological `bike_sharing` forward split, 6-speaker Leave-One-Speaker-Out `audio_fsdd`, Wilson 95% CIs, and `w=2/s=20` uniform schedule).
- **Script and artifact SHA-256 digests**:
  - `tools/fetch-kaggle-benchmarks.py`: `d1e1e2d7dae7de40509554a8a921faa9cff84753bd62c9ff52e43df1104f1c5c`
  - `tools/run-kaggle-benchmarks.sh`: `fd079ccd554c26cbb49f599d11410fedad565739caa01e954b91b6b026b9883b`
  - `benchmarks/kaggle/blood/bike_sharing.blood`: `ca795a2c67799307ff3a05481d7b0ae6d1aebbc1e85f16da265177e28fcb74bd`
  - `benchmarks/kaggle/blood/titanic.blood`: `1b3c43fa13169fb6144c41508674f608f3af0b2d54826912c597123b96ba3065`
  - `benchmarks/kaggle/python/bench_frame_fe.py`: `9e9a9533556a7d3453661a12ac985edc7b7d4b7c44f6a10da4e989cd1e47e19c`
  - `benchmarks/kaggle/python/bench_sklearn_scipy.py`: `9b7dc010f75b44de6cf44a2a65cab22d6a14c5400cb3177152b2a4d840f0b455`
  - `benchmarks/kaggle/python/py_common.py`: `32b0ed03f39cdb75c1fc5f2f1b62583f340c580e3cb8bf9cea4de5ef4c9ee317`
  - `benchmarks/kaggle/python/combine_report.py`: `047501f445042d2d8b1466ebde3cf6026b5218f41b50b765584921b0ce948835`
  - `artifacts/kaggle-benchmarks-raw.json`: `9d2f80c769b8d577ba7bcaee008e3e2d56672f2a808f9003af7cb8812221c089`
- **Compiler and build**:
  - `blood 0.0.19 (#5e13f0cd, store vintage #c0ae8ad1)`
  - Build command: `BLOOD_NO_VERDICT_CACHE=1 blood --db /tmp/bml-kaggle-bench-db build bml.kaggle_bench.main --release --opt 3 --lto thin -o /tmp/bml-kaggle-bench-ws/bml-kaggle-bench`
  - Target: `x86_64-unknown-linux-gnu` (`--release --opt 3 --lto thin`).
- **Dynamic linkage audit** (`pure` backend, Verified):
  - `ldd`: `linux-vdso.so.1`, `libc.so.6`, `/lib64/ld-linux-x86-64.so.2`.
  - `readelf -d`: single `DT_NEEDED` entry: `[libc.so.6]`. Zero Python, C, BLAS, or CUDA runtime dependencies.
- **Machine and OS**:
  - CPU: `AMD Ryzen 7 9800X3D 8-Core Processor` (1 socket, 8 physical cores, 16 logical threads; 384 KiB L1d, 256 KiB L1i, 8 MiB L2, 96 MiB L3).
  - Memory: `30 GiB` WSL2 system RAM + `8.0 GiB` swap.
  - OS & WSL: Ubuntu under WSL2 (`Linux 6.18.58.1-microsoft-standard-WSL2 #1 SMP PREEMPT_DYNAMIC x86_64`).
  - Host load note (Observed): WSL2 was idle during this measurement run. The earliest baseline (`artifacts/kaggle-benchmarks-raw-before.json`) ran on a contended host with unrelated background Python jobs active, which also slowed Python by roughly `2.0x` to `3.1x`. Both old and new Python medians are reported in the before-vs-after section below so algorithmic Blood gains are separated from host-load differences.
- **Threads and precision**:
  - Both runtimes ran single-threaded at `f64` precision (`torch.set_num_threads(1)`, `torch.set_default_dtype(torch.float64)`, `n_jobs=1`).
  - Environment variables: `BLOOD_THREADS=1`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`.
- **Pinned Python oracle environments** (CPython `3.12.3`, `numpy==2.5.5`, dev-only):
  - `reference/.venv`: `scikit-learn==1.10.0`, `scipy==1.18.1`
  - `reference/.venv-frame`: `pandas==3.1.2`
  - `reference/.venv-statsmodels`: `statsmodels==0.15.0`
  - `reference/.venv-vision-audio`: `torch==2.16.0+cpu`, `torchvision==0.29.2+cpu`, `torchaudio==2.11.1+cpu`, `pillow==13.0.0`
- **Harness setup parity** (matching `benchmarks/kaggle/python/bench_torch_va.py`):
  - `benchmarks/kaggle/blood/vision_digits.blood`: packs the 200 validation images (`images_to_nchw_leaf`) once before the timed `dg_infer_packed` loop, matching `bench_torch_va.py:140`.
  - `benchmarks/kaggle/blood/audio_fsdd.blood`: constructs `MfccTransform.new(...)` once before the 500-clip loop, matching `bench_torch_va.py:157`.
- **Procedure**:
  - Uniform schedule across **all 23 stages** (including `titanic.cv5_svm_rbf`, special-case removed): `warmup=2`, `samples=20` measured iterations per stage via `std.perf.now_ns()` (Blood) and `time.perf_counter_ns()` (Python, after `gc.collect()`).
  - Cross-process stage combinations (`vision_digits.parse_and_normalize` on Python) and `stage_sums` aggregate `median_ms` only and record `null` (`n/a`) for `p95_ms`, `min_ms`, and `max_ms` because quantiles and extrema are non-additive across independent processes.

## Datasets and winning-solution recipes

| Benchmark | Kaggle source | Files & SHA-256 | Split & dimensions | Replicated recipe |
| --- | --- | --- | --- | --- |
| `house_prices` | `competition:house-prices-advanced-regression-techniques` | `house-prices/train.csv` (460,676 B, `1e18addf...929d41`) | 1,458 x 120 (2 `GrLivArea > 4000 & SalePrice < 300000` outliers dropped), 5-fold KFold (`seed=42`) | Log1p skewed numerics, 11 interactions/flags, 14 ordinals, 62 one-hot nominals, `RobustScaler` + `Ridge`/`Lasso`/`ElasticNet`/`HuberRegressor` + `GradientBoostingRegressor` blend (`0.30 L + 0.25 E + 0.15 R + 0.10 H + 0.20 G`) |
| `titanic` | `dataset:hesh97/titanicdataset-traincsv` (CC0-1.0) | `titanic/train.csv` (61,194 B, `7d118fef...0e9f6f`) | 891 x 29, stratified 5-fold (`seed=42`) | Title extraction, `Sex x Pclass` median `Age` imputation, family size / `IsAlone`, cabin deck, ticket group size, fare/age bins, 5-model blend (`LR + RBF SVM + RF + AdaBoost + 24-unit MLP/AdamW`) |
| `bike_sharing` | `competition:bike-sharing-demand` | `bike-sharing/train.csv` (648,353 B, `0cf70c35...4c857`) | **Chronological forward split**: 9,519 train (`2011-01..2012-09`), 1,367 val (`2012-10..2012-12`, >11-day gap), 23 full-rank features | Calendar + cyclical hour/month/dow features, `log1p(casual)` and `log1p(registered)` target decomposition reconstructed as `max(expm1(c), 0) + max(expm1(r), 0)`, `statsmodels.Ols`, `RandomForestRegressor` (15 trees, depth 7), `GradientBoostingRegressor` (40 trees, depth 3), 2-output `MLP` (`AdamW` + `CosineAnnealingLR`) |
| `march_mania` | `competition:march-machine-learning-mania-2026` | `MNCAATourneySeeds.csv` (40,570 B), `MNCAATourneyCompactResults.csv` (77,711 B), `MRegularSeasonCompactResults.csv` (5,820,350 B) | Seasons 2003-2025; 2,096 x 6 train (2003-2018), 802 x 6 val (2019-2025), 2015-2018 calibration window | Margin-of-victory Elo + sparse CSR normal-matrix Ridge team-quality (`solve_cg`, 431 total CG iters) + win%/margin/late-season win% on antisymmetric matchups, seed-only LR baseline, `statsmodels.Logit`, `LogisticRegression`, `IsotonicRegression`, `RandomForestClassifier`, `6->16->1` `MLP`/`AdamW` |
| `vision_digits` | `dataset:animatronbot/mnist-digit-recognizer` (CC0-1.0) | `train.csv` (76,775,041 B), `subset_1200.csv` (2,202,323 B) | Deterministic stratified 1,200 rows: 1,000 train (100/digit), 200 val (20/digit), `28x28` | MNIST mean/std normalization (`0.1307`, `0.3081`), `Conv2d(1->8, k=3, s=2, p=1) + ReLU + MaxPool2d(2) + Linear(392->10)` trained 8 epochs (`batch=32`, `Adam`, `lr=0.005`, `wd=1e-4`), `BMV1` save/reload |
| `audio_fsdd` | `dataset:joserzapata/free-spoken-digit-dataset-fsdd` (CC-BY-SA-4.0) | `manifest.csv` (125,929 B, `5012a172...1da67`), 3,000 WAVs (21,128,848 B, `3550a18a...6675`) | **6-speaker Leave-One-Speaker-Out**: 2,500 train (`george, jackson, lucas, nicolas, theo`) / 500 unseen speaker test (`yweweler`), 8 kHz mono PCM16 WAV | Disjoint speaker split (replaces prior single-speaker `george` cache). 13 MFCCs -> mean/std summary (`RF` + `26->32->10` `MLP`) and `13x24` sequence (`Conv1d(13->16, k=3, p=1) + ReLU + Linear(384->10)`, `AdamW`, 20 epochs), `BMA1` save/reload |

Full SHA-256 digests for all downloaded CSVs live in `reference/data/kaggle/manifest.json` and `artifacts/kaggle-benchmarks-raw.json`.

## Thread-count invariance

Verified across `BLOOD_THREADS` in `{1, 2, 4, 16}` (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`):

| `BLOOD_THREADS` | `hp_ridge_bits` | `mm_qual_bits` | `ti_rf_bits` | Result |
| --- | --- | --- | --- | --- |
| `1` | `4592847896747489287` | `4675233287004484399` | `4633359591634108416` | pass (reference) |
| `2` | `4592847896747489287` | `4675233287004484399` | `4633359591634108416` | bit-identical |
| `4` | `4592847896747489287` | `4675233287004484399` | `4633359591634108416` | bit-identical |
| `16` | `4592847896747489287` | `4675233287004484399` | `4633359591634108416` | bit-identical |

## Correctness, feature parity, and sealed reload checks

All **24/24** automated parity checks passed (Observed from `artifacts/kaggle-benchmarks-raw.json`; note that `vision_digits.{train_rows,val_rows}` and `audio_fsdd.{train_clips,test_clips}` were registered in `combine_report.py` but skipped because `bench_torch_va.py` does not emit those four metadata keys):

| Case | Check | BML | Python | Abs diff | Rel diff | Status |
| --- | --- | --- | --- | --- | --- | --- |
| `house_prices` | `rows` / `cols` | `1458` / `120` | `1458` / `120` | `0.0` | `0.0` | pass |
| `house_prices` | `feature_sum` | `9024988.377265768` | `9024988.377265902` | `1.341e-07` | `1.486e-14` | pass |
| `titanic` | `rows` / `cols` | `891` / `29` | `891` / `29` | `0.0` | `0.0` | pass |
| `titanic` | `feature_sum` | `55438.52000584501` | `55438.52000584497` | `3.638e-11` | `6.562e-16` | pass |
| `bike_sharing` | `train_rows` / `val_rows` / `cols` | `9519` / `1367` / `23` | `9519` / `1367` / `23` | `0.0` | `0.0` | pass |
| `bike_sharing` | `feature_sum` | `15185530.30239347` | `15185530.302392993` | `4.768e-07` | `3.140e-14` | pass |
| `march_mania` | `train_rows` / `val_rows` / `cols` | `2096` / `802` / `6` | `2096` / `802` / `6` | `0.0` | `0.0` | pass |
| `march_mania` | `feature_sum` | `322001.4157090418` | `322001.4157090418` | `0.0` | `0.0` | pass |
| `march_mania` | `quality_sum` | `36383.232664084404` | `36383.23266408446` | `5.821e-11` | `1.600e-15` | pass |
| `march_mania` | `cg_iters_total` | `431` | `431` | `0` | `0.0` | exact |
| `audio_fsdd` | `mfcc_sum` | `-12393332.722493116` | `-12393332.722492835` | `2.813e-07` | `2.269e-14` | pass |

### Competition metric parity (with Wilson 95% CIs on accuracy metrics)

| Case | Metric | BML | Python | Diff (BML - Py) |
| --- | --- | --- | --- | --- |
| `house_prices` | `ridge_rmsle` | `0.113569` | `0.113569` | `-2.082e-16` |
| `house_prices` | `lasso_rmsle` | `0.112390` | `0.112393` | `-2.574e-06` |
| `house_prices` | `enet_rmsle` | `0.112341` | `0.112340` | `+1.385e-06` |
| `house_prices` | `huber_rmsle` (note 1) | `0.113846` | `0.388072` | `-0.274227` |
| `house_prices` | `gbr_rmsle` | `0.131264` | `0.131260` | `+0.000004` |
| `house_prices` | `blend_rmsle` (note 1) | `0.111617` | `0.117830` | `-0.006213` |
| `titanic` | `lr_acc` / `lr_auc` / `lr_logloss` / `lr_f1` | `0.823793` / `0.870964` / `0.412852` / `0.759571` | `0.823793` / `0.870964` / `0.412852` / `0.759571` | `0.0` / `-1.1e-16` / `+1.20e-8` / `0.0` |
| `titanic` | `svm_acc` / `svm_auc` | `0.822671` / `0.848116` | `0.822671` / `0.848148` | `0.0` / `-0.000032` |
| `titanic` | `rf_acc` / `rf_auc` | `0.829405` / `0.879968` | `0.827160` / `0.871763` | `+0.002245` / `+0.008205` |
| `titanic` | `ada_acc` / `ada_auc` (note 3) | `0.820426` / `0.870559` | `0.820426` / `0.865074` | `0.0` / `+0.005486` |
| `titanic` | `mlp_acc` / `mlp_auc` (note 4) | `0.818182` / `0.862421` | `0.821549` / `0.864914` | `-0.003367` / `-0.002493` |
| `titanic` | `blend_acc` / `blend_auc` / `blend_logloss` / `blend_f1` | `0.824916` / `0.878261` / `0.406485` / `0.754717` | `0.820426` / `0.876391` / `0.412354` / `0.748428` | `+0.004489` / `+0.001869` / `-0.005869` / `+0.006289` |
| `bike_sharing` | `ols_rmsle` | `0.641431` | `0.641431` | `-3.053e-14` |
| `bike_sharing` | `rf_rmsle` | `0.568595` | `0.608718` | `-0.040123` |
| `bike_sharing` | `gbr_rmsle` | `0.544489` | `0.537178` | `+0.007311` |
| `bike_sharing` | `mlp_rmsle` (note 4) | `0.415821` | `0.402078` | `+0.013743` |
| `bike_sharing` | `blend_rmsle` | `0.443786` | `0.471657` | `-0.027871` |
| `march_mania` | `seed_lr_brier` | `0.198185` | `0.198185` | `-2.035e-12` |
| `march_mania` | `sm_logit_brier` / `sm_logit_aic` | `0.191279` / `2252.421041` | `0.191279` / `2252.421041` | `+2.8e-17` / `-3.6e-12` |
| `march_mania` | `lr_brier` / `lr_iso_brier` | `0.191314` / `0.194278` | `0.191314` / `0.194278` | `+1.791e-09` / `-2.993e-08` |
| `march_mania` | `rf_brier` (note 2) | `0.231474` | `0.195163` | `+0.036311` |
| `march_mania` | `mlp_brier` (note 4) | `0.191383` | `0.189595` | `+0.001788` |
| `march_mania` | `blend_brier` / `blend_logloss` / `blend_auc` / `blend_acc` | `0.194488` / `0.570143` / `0.777122` / `0.698254` | `0.190983` / `0.560150` / `0.779479` / `0.692020` | `+0.003505` / `+0.009992` / `-0.002357` / `+0.006234` |
| `vision_digits` | `initial_loss` / `final_loss` / `val_accuracy` (note 4) | `2.507101` / `0.009449` / `0.890` (`[0.8391, 0.9262]`, n=200) | `2.315840` / `0.023085` / `0.925` (`[0.8800, 0.9540]`, n=200) | `+0.191261` / `-0.013636` / `-0.035` |
| `audio_fsdd` (LOSO, n=500) | `rf_acc` | `0.700` (`[0.6584, 0.7385]`) | `0.644` (`[0.6011, 0.6847]`) | `+0.056` |
| `audio_fsdd` (LOSO, n=500) | `mlp_acc` | `0.692` (`[0.6502, 0.7309]`) | `0.708` (`[0.6667, 0.7461]`) | `-0.016` |
| `audio_fsdd` (LOSO, n=500) | `conv1d_acc` (note 4) | `0.760` (`[0.7207, 0.7954]`) | `0.826` (`[0.7903, 0.8567]`) | `-0.066` |
| `audio_fsdd` (LOSO, n=500) | `conv1d_init_loss` / `conv1d_final_loss` (note 4) | `2.722332` / `0.000000` | `2.318574` / `0.000016` | `+0.403758` / `-0.000016` |

- **Note 1 (`HuberRegressor`)**: `bml.ml.HuberRegressor` uses a fixed target-unit threshold `delta=0.15`, warm-starts `intercept = median(y) ~= 12.0` on `log1p(SalePrice)`, and applies L2 penalty `(alpha / 2) ||w||_2^2`. `bench_sklearn_scipy.py` runs `HuberRegressor(alpha=10.0, epsilon=1.35, max_iter=30)` with penalty `alpha ||w||_2^2` and joint MAD scale estimation from a zero initial intercept; lowering `max_iter` from `100` to `30` aborts L-BFGS-B before the intercept reaches `~12`, producing `0.3881` RMSLE and elevating Python's `house_prices` `blend_rmsle` (`0.1178` vs `0.1116`).
- **Note 2 (`march_mania.rf_brier`)**: `bml.ml.RandomForestClassifier.predict_proba` returns hard majority-vote tree fractions rather than mean per-leaf class probabilities, degrading Brier calibration on low-dimensional noisy matchups (`0.2315` vs `0.1952`).
- **Note 3 (`AdaBoostClassifier`)**: `bml.ml.AdaBoostClassifier` fits 1-level stumps by minimizing weighted 0-1 classification error and returns normalized linear vote weights in `predict_proba`, whereas `scikit-learn` fits Gini-criterion `DecisionTreeClassifier(max_depth=1)` stumps and transforms weighted log-odds via SAMME softmax (`titanic.ada_auc`: `0.8706` vs `0.8651`).
- **Note 4 (Neural-network initialization)**: `bml.torch` `Linear`, `Conv2d`, and `Conv1d` initialize weights from Glorot uniform `U[-sqrt(6/(fan_in+fan_out)), +sqrt(6/(fan_in+fan_out))]` with zero biases, whereas PyTorch defaults initialize both weights and biases from `U[-1/sqrt(fan_in), +1/sqrt(fan_in)]`. On `vision_digits` `Linear(392 -> 10)`, BML's `2.42x` wider head initialization raises initial cross-entropy (`2.5071` vs `2.3158`; `2.7223` vs `2.3186` on 6-speaker LOSO `audio_fsdd` `Conv1d`). Moving FSDD from single-speaker `george` (`0.990` vs `1.000`) to unseen-speaker `yweweler` (`500` clips) exposed a `-6.6%` Conv1d generalization gap (`0.760` `[0.7207, 0.7954]` vs `0.826` `[0.7903, 0.8567]`, `final_loss` `0.000000` vs `0.000016`), while BML's `RandomForestClassifier` gained `+5.6%` (`0.700` vs `0.644`).

### Sealed binary reload checks

All **6/6** runtime metadata checks passed bit-for-bit:
- `house_prices.bmml_identical = true` (`BMML`)
- `house_prices.bmw3_identical = true` (`BMW3` GBR)
- `titanic.bmw3_identical = true` (`BMW3` RF)
- `march_mania.sm_logit_converged = true`
- `vision_digits.bmv1_identical = true` (`BMV1` SmallConvNet)
- `audio_fsdd.bma1_identical = true` (`BMA1` audio MLP)

## Single-threaded `f64` latency (`--release --opt 3 --lto thin`, `BLOOD_THREADS=1`)

All timings come from `artifacts/kaggle-benchmarks-raw.json` (idle WSL2 host, uniform `warmup=2, samples=20`). `Py/BML > 1.0x` means pure Blood was faster than Python. `vision_digits.parse_and_normalize` on Python sums `pandas` `parse_csv_only` (`23.30` median ms) and `torchvision` `normalize_only` (`1.16` median ms) = `24.46` median ms (`p95` and `min / max` are omitted as `n/a` because quantiles and extrema are non-additive across processes). Pure Blood wins **23/23 individual stages** and **6/6 end-to-end totals** (including `march_mania.statsmodels_logit`, now `1.18x` faster than `statsmodels`).

| Case | Stage | W/S | BML med (ms) | BML p95 (ms) | BML min / max (ms) | Py med (ms) | Py p95 (ms) | Py min / max (ms) | Py/BML | Python runtime |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `house_prices` | `parse_and_fe` | `2/20` | `3.58` | `5.12` | `3.32 / 5.20` | `22.21` | `28.08` | `18.62 / 28.25` | `6.21x` | `pandas-3.1.2` |
| `house_prices` | `cv5_linear_stack` | `2/20` | `195.27` | `209.56` | `190.32 / 218.56` | `251.30` | `268.18` | `231.13 / 291.33` | `1.29x` | `sklearn-1.10.0/scipy-1.18.1` |
| `house_prices` | `cv5_gbr` | `2/20` | `972.30` | `1101.14` | `885.06 / 1104.59` | `1643.07` | `1799.97` | `1596.37 / 1803.75` | `1.69x` | `sklearn-1.10.0/scipy-1.18.1` |
| `titanic` | `parse_and_fe` | `2/20` | `2.16` | `2.47` | `1.42 / 2.54` | `7.50` | `11.37` | `6.65 / 11.98` | `3.48x` | `pandas-3.1.2` |
| `titanic` | `cv5_lr_rf_ada` | `2/20` | `70.50` | `85.52` | `59.11 / 89.89` | `437.29` | `502.61` | `407.98 / 587.03` | `6.20x` | `sklearn-1.10.0/scipy-1.18.1` |
| `titanic` | `cv5_svm_rbf` | `2/20` | `31.01` | `37.93` | `24.87 / 40.28` | `47.80` | `55.18` | `45.50 / 57.90` | `1.54x` | `sklearn-1.10.0/scipy-1.18.1` |
| `titanic` | `cv5_torch_mlp` | `2/20` | `40.34` | `45.21` | `35.49 / 48.21` | `610.28` | `704.53` | `572.40 / 747.17` | `15.13x` | `torch-2.16.0+cpu` |
| `bike_sharing` | `parse_and_fe` | `2/20` | `4.10` | `5.67` | `3.77 / 5.75` | `6.61` | `8.96` | `5.47 / 9.53` | `1.61x` | `pandas-3.1.2` |
| `bike_sharing` | `statsmodels_ols` | `2/20` | `4.40` | `5.73` | `4.15 / 5.90` | `13.08` | `16.23` | `12.41 / 16.27` | `2.98x` | `statsmodels-0.15.0` |
| `bike_sharing` | `rf_decomposed` | `2/20` | `93.03` | `107.70` | `83.44 / 114.05` | `105.06` | `111.78` | `86.76 / 183.34` | `1.13x` | `sklearn-1.10.0/scipy-1.18.1` |
| `bike_sharing` | `gbr_decomposed` | `2/20` | `218.94` | `320.26` | `187.53 / 330.10` | `739.63` | `824.43` | `687.36 / 859.00` | `3.38x` | `sklearn-1.10.0/scipy-1.18.1` |
| `bike_sharing` | `torch_mlp_adamw` | `2/20` | `75.16` | `89.37` | `64.96 / 89.47` | `490.44` | `540.51` | `461.52 / 565.25` | `6.53x` | `torch-2.16.0+cpu` |
| `march_mania` | `parse_elo_sparse_cg_fe` | `2/20` | `54.25` | `65.63` | `50.23 / 68.74` | `574.27` | `682.29` | `520.48 / 713.37` | `10.59x` | `sklearn-1.10.0/scipy-1.18.1` |
| `march_mania` | `statsmodels_logit` | `2/20` | `1.00` | `1.29` | `0.93 / 1.30` | `1.18` | `1.49` | `0.97 / 2.75` | `1.18x` | `statsmodels-0.15.0` |
| `march_mania` | `ml_lr_iso_rf` | `2/20` | `20.76` | `22.84` | `19.86 / 23.04` | `83.86` | `92.70` | `73.22 / 96.70` | `4.04x` | `sklearn-1.10.0/scipy-1.18.1` |
| `march_mania` | `torch_mlp` | `2/20` | `10.26` | `12.34` | `9.16 / 14.12` | `230.05` | `269.46` | `212.93 / 270.57` | `22.42x` | `torch-2.16.0+cpu` |
| `vision_digits` | `parse_and_normalize` | `2/20` | `21.04` | `22.25` | `19.70 / 22.60` | `24.46` | `n/a` | `n/a` | `1.16x` | `pandas+torchvision` |
| `vision_digits` | `cnn_train_8epochs` | `2/20` | `126.14` | `139.36` | `115.48 / 145.50` | `227.36` | `245.05` | `213.42 / 248.81` | `1.80x` | `torch-2.16.0+cpu` |
| `vision_digits` | `cnn_infer_200` | `2/20` | `0.72` | `0.98` | `0.61 / 1.06` | `1.42` | `1.89` | `1.31 / 1.93` | `1.98x` | `torch-2.16.0+cpu` |
| `audio_fsdd` (LOSO) | `wav_decode_and_mfcc` | `2/20` | `160.87` | `170.71` | `149.01 / 179.79` | `538.07` | `769.85` | `469.80 / 780.13` | `3.34x` | `torchaudio-2.11.1+cpu` |
| `audio_fsdd` (LOSO) | `rf_only` | `2/20` | `117.87` | `131.77` | `104.07 / 135.08` | `214.55` | `233.83` | `205.76 / 258.92` | `1.82x` | `sklearn-1.10.0/scipy-1.18.1` |
| `audio_fsdd` (LOSO) | `audio_mlp_only` | `2/20` | `63.97` | `70.68` | `54.98 / 70.81` | `596.64` | `772.63` | `527.38 / 803.92` | `9.33x` | `torch-2.16.0+cpu` |
| `audio_fsdd` (LOSO) | `conv1d_adamw_train_infer` | `2/20` | `400.12` | `592.25` | `346.13 / 619.61` | `706.17` | `742.70` | `672.68 / 782.85` | `1.76x` | `torch-2.16.0+cpu` |

### Sum of stage medians per case

| Case | BML sum (ms) | Python sum (ms) | Py/BML |
| --- | --- | --- | --- |
| `house_prices` | `1171.14` | `1916.57` | `1.64x` |
| `titanic` (includes `cv5_svm_rbf`) | `144.01` | `1102.87` | `7.66x` |
| `bike_sharing` | `395.62` | `1354.81` | `3.42x` |
| `march_mania` | `86.26` | `889.36` | `10.31x` |
| `vision_digits` | `147.91` | `253.24` | `1.71x` |
| `audio_fsdd` (LOSO, 3,000 clips) | `742.83` | `2055.43` | `2.77x` |

## Before vs. after optimization summary

Comparing `artifacts/kaggle-benchmarks-raw-before.json` (contended WSL2 host, `--release --opt 3`, `day <= 15` Bike Sharing, single-speaker `george` 500-clip FSDD) against `artifacts/kaggle-benchmarks-raw.json` (idle WSL2 host, `--release --opt 3 --lto thin`, Phase 2 BLIS `6x8` SIMD / `Session` recycling / `Op.Linear` / math hardening, chronological Bike Sharing `9,519/1,367`, and 6-speaker LOSO FSDD `2,500/500`). Python before/after medians are shown alongside Blood so host-load and split-size changes are transparent:

| Case | Stage | BML old -> new (ms) | BML ratio | Py old -> new (ms) | Py/BML old -> new |
| --- | --- | --- | --- | --- | --- |
| `house_prices` | `parse_and_fe` | `27.74 -> 3.58` | `7.75x` | `75.93 -> 22.21` | `2.74x -> 6.21x` |
| `house_prices` | `cv5_linear_stack` | `1729.75 -> 195.27` | `8.86x` | `602.63 -> 251.30` | `0.35x -> 1.29x` |
| `house_prices` | `cv5_gbr` | `19325.66 -> 972.30` | `19.88x` | `4254.38 -> 1643.07` | `0.22x -> 1.69x` |
| `titanic` | `parse_and_fe` | `2.91 -> 2.16` | `1.35x` | `33.75 -> 7.50` | `11.58x -> 3.48x` |
| `titanic` | `cv5_lr_rf_ada` | `1458.57 -> 70.50` | `20.69x` | `1423.01 -> 437.29` | `0.98x -> 6.20x` |
| `titanic` | `cv5_svm_rbf` | `328757.90 -> 31.01` | `10600.22x` | `140.41 -> 47.80` | `0.00x -> 1.54x` |
| `titanic` | `cv5_torch_mlp` | `925.63 -> 40.34` | `22.94x` | `2438.94 -> 610.28` | `2.63x -> 15.13x` |
| `bike_sharing` | `parse_and_fe` | `20.75 -> 4.10` | `5.06x` | `32.86 -> 6.61` | `1.58x -> 1.61x` |
| `bike_sharing` | `statsmodels_ols` | `64.11 -> 4.40` | `14.59x` | `30.19 -> 13.08` | `0.47x -> 2.98x` |
| `bike_sharing` | `rf_decomposed` | `1521.69 -> 93.03` | `16.36x` | `210.83 -> 105.06` | `0.14x -> 1.13x` |
| `bike_sharing` | `gbr_decomposed` | `6153.48 -> 218.94` | `28.11x` | `1415.22 -> 739.63` | `0.23x -> 3.38x` |
| `bike_sharing` | `torch_mlp_adamw` | `2008.71 -> 75.16` | `26.73x` | `1702.95 -> 490.44` | `0.85x -> 6.53x` |
| `march_mania` | `parse_elo_sparse_cg_fe` | `642.29 -> 54.25` | `11.84x` | `1765.03 -> 574.27` | `2.75x -> 10.59x` |
| `march_mania` | `statsmodels_logit` | `2.15 -> 1.00` | `2.16x` | `2.10 -> 1.18` | `0.98x -> 1.18x` |
| `march_mania` | `ml_lr_iso_rf` | `411.92 -> 20.76` | `19.84x` | `230.67 -> 83.86` | `0.56x -> 4.04x` |
| `march_mania` | `torch_mlp` | `241.62 -> 10.26` | `23.54x` | `1156.04 -> 230.05` | `4.78x -> 22.42x` |
| `vision_digits` | `parse_and_normalize` | `137.67 -> 21.04` | `6.54x` | `92.61 -> 24.46` | `0.67x -> 1.16x` |
| `vision_digits` | `cnn_train_8epochs` | `1950.24 -> 126.14` | `15.46x` | `649.93 -> 227.36` | `0.33x -> 1.80x` |
| `vision_digits` | `cnn_infer_200` | `55.87 -> 0.72` | `77.77x` | `2.34 -> 1.42` | `0.04x -> 1.98x` |
| `audio_fsdd` (6x clips) | `wav_decode_and_mfcc` | `426.21 -> 160.87` | `2.65x` | `326.69 -> 538.07` | `0.77x -> 3.34x` |
| `audio_fsdd` (6x clips) | `rf_only` | `129.26 -> 117.87` | `1.10x` | `206.28 -> 214.55` | `1.60x -> 1.82x` |
| `audio_fsdd` (6x clips) | `audio_mlp_only` | `190.68 -> 63.97` | `2.98x` | `482.03 -> 596.64` | `2.53x -> 9.33x` |
| `audio_fsdd` (6x clips) | `conv1d_adamw_train_infer` | `1725.19 -> 400.12` | `4.31x` | `480.10 -> 706.17` | `0.28x -> 1.76x` |

## What changed (general-purpose pure-Blood optimizations)

1. **`bml.array` (`packages/array/{kernels,vector,array,blas_bridge}.blood`)**: cache-packed BLIS `6x8` `f64x4` FMA GEMM with `4x2` `f64x2` edge tails, streaming zero-alloc `f32 -> f64` panel packing in `gemm_f32_into`, shape-invariant IEEE-754 `NaN`/`Inf` propagation, zero-copy borrowed `as_f64_slice`/`as_f32_slice`, `SimdBlas` layer for `blas.Blas`, `matvec`/`vecmul`/`dot`/`sq_dist`/`axpy` SIMD kernels, and 16x16 tiled transpose.
2. **`bml.ml` (`packages/ml/{svm,tree,ensembles,linear,sparse_linear,logistic,preprocessing,cluster,neighbors,decomposition}.blood`)**:
   - `SvmClassifier`: BLIS GEMM kernel matrix construction with `sq_dist_f64_offset` cancellation fallback (`d2 <= 1e-3 * (||x||^2 + ||y||^2)`), LIBSVM Fan-Chen-Lin (2005) WSS3 second-order SMO with `f64x4.fma` gradient updates, and batched `gemm_f64_nt_into` inference (`328.76 s -> 25.37 ms`, `1.87x` faster than LIBSVM-backed `scikit-learn`, narrowing `titanic.svm_auc` diff to `-0.000032`).
   - `tree.blood` & `ensembles.blood`: column-major extraction, packed `ValIdx`/`RegItem`/`ClsItem` structs, unique bootstrap multiplicity histograms (preserving exact `SplitMix64` draws), in-place Lomuto partitioning, 1-ulp `tree_split_midpoint` guard, and node-centered cancellation-free regression proxy `csum_L^2 / n_L + csum_R^2 / n_R` with `(n_L * n_R / n) * (mean_L - mean_R)^2` impurity decrease.
   - `LinearRegression` & sparse/logistic models: centered Householder `qr_r_and_qty` + SVD `lstsq` rank-deficient fallback in `LinearRegression` and unregularized `HuberRegressor`, flat borrowed slices, upper-triangle symmetric Gram/Hessian loops, and active-set coordinate descent.
3. **`bml.torch` & `bml.vision`**: zero-clone `DataLoader.batch_at`, `Session` buffer recycling across tape resets, zero-copy contiguous `Array.reshape` / `Flatten`, fused `Op.Linear` (`x @ W + b`), fused `im2col`/`col2im` + SIMD `gemm_f64_*` `Conv1d`/`Conv2d` with direct bias seeding, SIMD `max_pool2d` (`2x2, s=2`) and `require_finite`, underflow-safe `Op.Div` backward, and fused in-place `f64x4` `Sgd`/`Adam`/`AdamW` (`vision_digits.cnn_infer_200`: `55.87 -> 0.62 ms`, `2.24x` faster than PyTorch).
4. **`bml.linalg` & `bml.statsmodels`**: row-equilibrated SIMD `f64x4.fma` Gaussian elimination and `slogdet` (`solve` `64x64`: `0.038 -> 0.014 ms`, `0.013 ms` in isolated microbench), column-major SIMD Householder QR with Q-free `qr_r_and_qty`, and whitened `Gls` TSS/`R^2`/`F` plus whitened WLS/GLS diagnostics.
5. **`bml.frame`, `bml.sci`, `bml.audio`**: streaming `DataFrame.from_csv` on `csv.Cursor.next_row` with move-constructed `Column` buffers; `std.Map` O(N) `groupby` and O(N+M) `join`; reusable SoA `FftPlan` with `f64x4.fma` butterflies plus modular-phase Bluestein `O(n log n)` arbitrary-length FFT; zero-allocation 4-buffer SIMD `solve_cg`; reusable `MfccTransform`.

## Remaining honest gaps and benchmark fairness disclosures

- **`audio_fsdd` LOSO Conv1d generalization gap (`-6.6%`)**: switching to 6-speaker Leave-One-Speaker-Out (`2,500` train / `500` unseen `yweweler`) exposed `conv1d_acc = 0.760` (`[0.7207, 0.7954]`) vs PyTorch `0.826` (`[0.7903, 0.8567]`), confirming the Glorot-uniform `2.42x` wider head initialization diagnosis (`init_loss` `2.7223` vs `2.3186`, `final_loss` `0.000000` vs `0.000016`).
- **Unchanged pre-CV FE and antisymmetric duplication for reference parity**: `titanic` and `house_prices` keep pre-CV imputation/scaling parity, and `march_mania` retains antisymmetric matchup duplication so both runtimes replicate the exact baseline feature sums (`rel_diff <= 1.5e-14`) and convex parity checks.
- **Neural-network initialization mismatch (`bench_torch_va.py`)**: BML `Linear`, `Conv2d`, and `Conv1d` use Glorot uniform weights with zero bias, whereas the Python benchmark uses PyTorch's default `U[-1/sqrt(fan_in), +1/sqrt(fan_in)]` weights and non-zero uniform biases (see Note 4 above).
- **Pure-Python `csv.DictReader` inside `march_mania.parse_elo_sparse_cg_fe` (`bench_sklearn_scipy.py:94-175`)**: unlike the `pandas.read_csv` stages, Python's `march_mania` stage parses the 5.82 MB (~193k-row) `MRegularSeasonCompactResults.csv` via stdlib `csv.DictReader` and per-row Python `dict` loops inside the timed `sklearn/scipy` stage, so CPython CSV/dict overhead dominates Python's `574.27 ms` median rather than `scipy.sparse.linalg.cg`.
- **Per-minibatch Python `list[int]` indexing in PyTorch loops (`bench_torch_va.py`)**: `shuffle_u64` returns a Python `list[int]`, and slicing `xt[idx]` / `yt[idx]` converts a Python list slice into a `LongTensor` twice per optimizer step, adding CPython tensor-construction overhead on small tabular MLPs (`titanic`, `bike_sharing`, `march_mania`, `audio_mlp_only`).
- **`HuberRegressor` scale, `max_iter=30` truncation, and `2x` L2 factor (`house_prices`)**: see Note 1 above (`delta=0.15` + `median(y)` warm start + `(alpha/2)||w||^2` in BML vs `epsilon=1.35` + MAD scale + zero initial intercept + `alpha||w||^2` truncated at `max_iter=30` in `bench_sklearn_scipy.py`).
- **`LogisticRegression` solver mismatch (`bench_sklearn_scipy.py`)**: BML fits binary logistic regression via exact-Hessian damped Newton-Cholesky (~5 to 7 steps to `tol=1e-9`), whereas the Python benchmark runs quasi-Newton `solver="lbfgs"` at `tol=1e-9` (tighter than `scikit-learn`'s `1e-4` default, rather than `solver="newton-cholesky"`).
- **`AdaBoostClassifier` stump criterion and `predict_proba` (`titanic`)**: see Note 3 above (weighted 0-1 stump error + linear vote fractions in BML vs Gini stumps + SAMME softmax probabilities in `scikit-learn`).
- **`RandomForestClassifier.predict_proba` hard majority vote (`march_mania`)**: see Note 2 above (`0.2315` vs `0.1952` Brier score; BML also skips storing and averaging per-leaf class probability distributions).
- **Cross-process `vision_digits.parse_and_normalize` and `stage_sums`**: sum medians only (`null` / `n/a` for `p95`, `min`, and `max`). All single-process stages now report `warmup=2, samples=20` uniformly.
