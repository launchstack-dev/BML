# Examples

`packages/examples` (`bml.examples`) demonstrates end-to-end pure-Blood workflows across every core package in Blood AI, including synthetic sanity checks and six offline classic datasets bundled under [datasets/](../datasets/README.md). It has zero Python, C, or CUDA dependencies (`DT_NEEDED` is solely `libc.so.6`).

## Run all examples and tests

```sh
blood --db /tmp/bml-dev-db build bml.examples.main -o artifacts/bml-examples
./artifacts/bml-examples
```

Run the 19 `bml.examples` unit tests (including all six dataset tests and the official `.Blood` core package demo):

```sh
blood --db /tmp/bml-dev-db test packages/examples
```

## Bundled dataset workflows

| Dataset | Rows / Files | Packages exercised | Key result (verified) |
| --- | --- | --- | --- |
| [datasets/iris.csv](../datasets/iris.csv) | 150 rows | `bml.frame`, `bml.ml` | `groupby_agg` + `BMDF` reload; `RandomForestClassifier` `96.67%`, RBF `SvmClassifier` `100%`, `BMW3` reload bit-identical |
| [datasets/diabetes.csv](../datasets/diabetes.csv) | 442 rows | `bml.ml`, `bml.statsmodels` | `Ridge` R2 `0.5413`, `Lasso` R2 `0.5371`, 5-fold `GridSearchCV` (`alpha=50.0`) R2 `0.5289`, `Ols` R2 `0.5089`, DW `1.9978`, Huber `Rlm` converged, `BMSM` reload bit-identical |
| [datasets/wine.csv](../datasets/wine.csv) | 178 rows | `bml.torch`, `bml.ml`, `bml.frame` | `13 -> 16 -> 3` MLP with `DataLoader`, `cross_entropy_logits`, `Adam`: loss `1.1929 -> 0.000406`, test acc `100%`, `BMT2` reload bit-identical |
| [datasets/air_passengers.csv](../datasets/air_passengers.csv) | 144 monthly rows | `bml.frame`, `bml.statsmodels` | `parse_iso_date_column` (`1949-1960`), 12-month `rolling_mean` (`476.17`), `ewm_mean` (`461.77`), multiplicative `seasonal_decompose`, `AutoReg` lag `12` (`fc6=583.57`), `adfuller` (`-1.5094`), `ljung_box` (`114.84`) |
| [datasets/digits/](../datasets/digits/labels.csv) | 60 PGM 8x8 images | `bml.vision`, `bml.torch` | Pure-Blood `decode_pgm`, `resize_bilinear`, `SmallConvNet` loss `1.0743 -> 0.000401`, test acc `100%`, `BMV1` reload bit-identical |
| [datasets/audio/](../datasets/audio/labels.csv) | 12 WAV PCM16 clips | `bml.audio`, `bml.sci`, `bml.torch` | Pure-Blood `decode_wav_pcm16`, `periodogram` peak `440.0 Hz`, `mfcc` + `bml.audio.Classifier` loss `44.2723 -> 2.13e-5`, train acc `100%`, `BMA1` reload bit-identical |

## API snippets

### Tabular CSV, groupby, sealed `BMDF` reload, and RandomForest (`bml.frame` + `bml.ml`)

```blood
let df = bml.frame.DataFrame.from_csv(csv_text, true, ',')?
let grouped = bml.frame.groupby_agg(df, "species", "petal_length", .Mean)?
let bytes = grouped.to_bytes()
let reloaded = bml.frame.DataFrame.from_bytes(bytes)?

let x = df.to_array(["sepal_length", "sepal_width", "petal_length", "petal_width"])?
let rf = bml.ml.RandomForestClassifier {
    n_estimators: 25,
    criterion: 0,
    max_depth: 6,
    min_samples_split: 2,
    min_samples_leaf: 1,
    max_features: 0,
    seed: 7,
}
let fitted = rf.fit(x_train, y_train)?
let preds = fitted.predict(x_test)?
let saved = fitted.to_bytes() // sealed "BMW3" inside BML1 CRC-32 envelope
```

### Statistical modeling and time series (`bml.statsmodels`)

```blood
let ols = bml.statsmodels.Ols { add_intercept: true }.fit(x_train, y_train)?
let dw = bml.statsmodels.durbin_watson(ols.residuals())?
let rlm = bml.statsmodels.Rlm { add_intercept: true, huber_t: 1.345, max_iter: 50, tol: 1.0e-7, strict_convergence: false }.fit(x_train, y_train)?

let _decomp = bml.statsmodels.seasonal_decompose(series, 12, .Multiplicative)?
let sel = bml.statsmodels.ar_select_order(series, 12, .Aic, .ConstantTrend)?
let ar = bml.statsmodels.AutoReg { lags: sel.selected_lag(), trend: .ConstantTrend }.fit(series)?
let forecast = ar.forecast(6)?
```

### Explicit `Session`/`Tape` deep learning (`bml.torch`)

```blood
let s = bml.torch.Session.new()
let mlp = bml.torch.Mlp.new(mut s, 13, 13, 16, 3)?
let params = bml.torch.Mlp.parameters(mlp)
let opt = bml.torch.Adam { lr: 0.05, beta1: 0.9, beta2: 0.999, eps: 1.0e-8, weight_decay: 1.0e-4 }
let state = bml.torch.Adam.init(opt, s, params)
let loader = bml.torch.DataLoader.new(x_train, y_one_hot, 32, .Shuffled(42), false)?
for epoch in 0..25u64 {
    loader.reset_shuffled(42 + epoch)
    for b in 0..loader.num_batches() {
        let leaves = loader.batch_at(b)?.to_leaves(mut s)?
        let logits = bml.torch.Mlp.forward(mlp, mut s, leaves.0)?
        let loss = bml.torch.cross_entropy_logits(mut s, logits, leaves.1)?
        bml.torch.Session.zero_grad(mut s)
        bml.torch.Session.backward(mut s, loss)?
        bml.torch.Adam.step(opt, mut s, params, mut state)?
        bml.torch.compact_tape(mut s)
    }
}
```

### Official `anomalyco/blood@v0.0.19` `.Blood` core adapters (`official_pkg_demos.blood`)

```blood
let df = bml.frame.DataFrame.from_csv_official(iris_csv, true, ',')?
let ipc = df.to_arrow_ipc()?
let df_back = bml.frame.DataFrame.from_arrow_ipc(ipc)?

let w_id = bml.torch.load_gguf_tensor(mut s, gguf_buf, g_names[0], true)?

let png = bml.vision.encode_png(img)?
let jpg = bml.vision.encode_jpeg(img, 90u8)?
let resized = bml.vision.resize_lanczos(img, 12, 12)?

let flac = bml.audio.encode_flac(wf)?
let wf_back = bml.audio.decode_flac(flac, 4 * 1024 * 1024)?
```

### Vision (`bml.vision`), audio (`bml.audio`), and optional CUDA PTX (`bml.gpu`)

```blood
let img = bml.vision.decode_pgm(pgm_bytes)?
let resized = bml.vision.resize_bilinear(img, 8, 8)?
let net = bml.vision.SmallConvNet.new(mut s, 11, 1, 8, 8, 4, 3, 1, 0, 2, 3)?

let wf = bml.audio.decode_wav_pcm16(wav_bytes)?
let (freqs, psd) = bml.sci.periodogram(wf.channel_vector(0)?, wf.sample_rate.to_f64())?

// Optional opt-in GPU package (off by default, runtime dlopen("libcuda.so.1"), CPU fallback)
provide { bml.gpu.LiveCuda } {
    let out = bml.gpu.matmul_with_fallback(a, b, bml.gpu.Backend.Cuda)?
}
```

## Verified output (`./artifacts/bml-examples`)

```text
Synthetic regression
  rows: train=9, test=3
  predictions: [10.884467953264716, 11.453596077313133, 14.036912474572395]
  R2: 0.9913197081737269, MSE: 0.01731371007668413, reload_identical=true, sealed_bytes=129
CSV regression
  rows: train=9, test=3
  predictions: [10.884467953264716, 11.453596077313133, 14.036912474572395]
  R2: 0.9913197081737269, MSE: 0.01731371007668413, reload_identical=true, sealed_bytes=129
Synthetic classification
  rows: train=9, test=3, accuracy=1.0
  predictions: [1.0, 1.0, 1.0]
  positive probability: [0.8885907376897473, 0.975757414732411, 0.977210589737901]
  reload_identical=true
Torch XOR MLP
  BCE loss: initial=0.6839593346156803 final=0.0014153778933335176 accuracy=1.0 reload_identical=true sealed_bytes=364
ML Wave 3 (Pipeline + RandomForest + RBF SVM + BMW3)
  accuracy: pipeline=1.0 rf=1.0 svm=1.0 bmw3_reload=(rf=true, svm=true) bytes=(2061, 313)
Frame workflow (CSV/TSV -> left_join -> groupby -> rolling -> pivot -> BMDF)
  joined_rows=6 groups=2 pivot=2x3 rolling_last=176.66666666666666 bmdf_identical=true bytes=169
Statsmodels workflow (OLS + diagnostics + Poisson GLM + AutoReg + BMSM)
  ols_r2=0.999657598897146 hat_sum=2.999999999999999 dw=1.4005533162672223 hc1_bse=0.025511029723107436 glm_dev=0.04676301291649089 ar_fc4=28.56552175368008 bmsm_identical=true bytes=978
Sci & Linalg workflow (CSR CG + FFT + CubicSpline + brentq + expm + eig)
  cg_iters=2 fft_err=0.0 spline(1.5)=2.2 brentq_root=0.7390851332151559 expm_tr=1.0806046117362795 |eig_im|=1.0
Torch Conv2d & TransformerEncoderLayer (BMT2)
  conv_mse: 0.3884689586409341 -> 0.06398209118578084 bmt2_identical=true (286B); seq_mse: 1.0501500959105792 -> 0.42072965359850034 bmt2_identical=true (2516B)
Vision workflow (PPM round-trip + resize_bilinear + box_iou/nms)
  ppm_bytes=59 exact=true resized=3x8x8 iou=0.8223234624145785 nms_kept=2
Audio workflow (WAV PCM16 round-trip + mel_spectrogram + MFCC)
  wav_bytes=1068 frames=512 max_err=1.5223984259238321e-5 mel=16x9 mfcc=8x9
Dataset Iris (bml.frame + RandomForest + RBF SVM + BMDF/BMW3)
  rows=150 groups=3 rf_acc=0.9666666666666667 svm_acc=1.0 bmdf_identical=true bmw3_identical=true
Dataset Diabetes (Ridge + Lasso + GridSearchCV + OLS/RLM + BMSM)
  rows=442 ridge_r2=0.5412543361156261 lasso_r2=0.5371188950128194 gs_alpha=50.0 gs_r2=0.5288909133420994 ols_r2=0.5088537500460719 dw=1.997843976455037 rlm_conv=true bmsm_identical=true
Dataset Wine (bml.torch 13->16->3 MLP + DataLoader + Adam + BMT2)
  rows=178 ce_loss: 1.1928764832336174 -> 0.0004057561748162699 test_acc=1.0 bmt2_identical=true
Dataset Air Passengers (parse_iso_date + rolling/EWM + decompose + AutoReg/ADF/LB)
  rows=144 span=1949-1960 roll12=476.1666666666667 ewm=461.7665886331188 ar_lag=12 fc6=583.5699248447551 adf=-1.509362584773135 lb=114.84076357840972
Dataset Digits PGM (bml.vision SmallConvNet + BMV1)
  images=60 loss: 1.0742618481204225 -> 0.00040061399568771156 test_acc=1.0 bmv1_identical=true
Dataset Audio WAV (periodogram + MFCC + bml.audio.Classifier + BMA1)
  clips=12 peak_hz=440.0 loss: 44.27225905926449 -> 2.125222679853304e-5 train_acc=1.0 bma1_identical=true
Official .Blood core packages (blas + csv/arrow + gguf + image + flac)
  blas_sum=13.0 arrow=150x5 (7472B exact=true) gguf=v3 (1 tensor sum=6.0) png=181B (exact=true) jpg=672B lanczos=12x12 flac=860B/4044B (exact=true)
Saved sealed model: artifacts/ridge_pipeline.bml
```
