#!/usr/bin/env bash
# Build and run the Kaggle Competition Winning-Solutions Benchmark Suite
# comparing pure-Blood BML (--release --opt 3 --lto thin, DT_NEEDED=libc.so.6) against
# pinned single-threaded Python packages (pandas 3.1.2, numpy 2.5.5,
# scipy 1.18.1, scikit-learn 1.10.0, statsmodels 0.15.0, torch 2.16.0+cpu,
# torchvision 0.29.2+cpu, torchaudio 2.11.1+cpu).
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

blood="${BLOOD_BIN:-$HOME/.local/bin/blood}"
py_sk="${PYTHON_BIN:-$root/reference/.venv/bin/python}"
py_frame="${FRAME_PYTHON_BIN:-$root/reference/.venv-frame/bin/python}"
py_sm="${STATSMODELS_PYTHON_BIN:-$root/reference/.venv-statsmodels/bin/python}"
py_va="${VISION_AUDIO_PYTHON_BIN:-$root/reference/.venv-vision-audio/bin/python}"

warmup="${KAGGLE_BENCH_WARMUP:-1}"
samples="${KAGGLE_BENCH_SAMPLES:-5}"
case_filter="${KAGGLE_BENCH_CASE:-all}"

if [ ! -x "$blood" ]; then
  echo "blood not found at $blood; run tools/bootstrap-blood.sh first" >&2
  exit 1
fi
if [ ! -f "$root/reference/data/kaggle/manifest.json" ]; then
  echo "missing reference/data/kaggle/manifest.json; run tools/fetch-kaggle-benchmarks.py first" >&2
  exit 1
fi

mkdir -p "$root/artifacts"
ws="${BML_KAGGLE_STAGE_DIR:-/tmp/bml-kaggle-bench-ws}"
db="${BML_KAGGLE_DB_DIR:-/tmp/bml-kaggle-bench-db}"
rm -rf "$ws" "$db"
mkdir -p "$ws/packages" "$ws/benchmarks/kaggle" "$ws/py_cache"

# Mirror the root workspace layout (workspace.blood lists "packages/*" and
# "benchmarks/kaggle/blood") so the bench manifest's ../../../packages/* paths
# resolve identically in root and staged builds, with a staging-private --db.
cp "$root/workspace.blood" "$root/package.lock" "$ws/"
cp -r "$root/packages/"* "$ws/packages/"
cp -r "$root/benchmarks/kaggle/blood" "$ws/benchmarks/kaggle/blood"
cp -r "$root/reference/data/kaggle" "$ws/data"

echo "[1/7] Fetch verified official .Blood dependencies and build release binary (--release --opt 3 --lto thin)"
(
  cd "$ws"
  "$blood" pkg fetch
  BLOOD_NO_VERDICT_CACHE=1 "$blood" --db "$db" build bml.kaggle_bench.main --release --opt 3 --lto thin -o "$ws/bml-kaggle-bench"
)

echo "[2/7] Verify dynamic linkage (pure-Blood DT_NEEDED audit)"
ldd_out="$(ldd "$ws/bml-kaggle-bench" 2>&1 || true)"
echo "$ldd_out"
needed_libs="$(readelf -d "$ws/bml-kaggle-bench" 2>/dev/null | grep NEEDED || true)"
echo "$needed_libs"
needed_count="$(printf '%s\n' "$needed_libs" | grep -c 'Shared library:' || true)"
if [ "$needed_count" -ne 1 ] || ! printf '%s\n' "$needed_libs" | grep -q '\[libc.so.6\]'; then
  echo "ERROR: DT_NEEDED audit failed; expected sole [libc.so.6]" >&2
  exit 1
fi

echo "[3/7] Verify thread-count invariance across BLOOD_THREADS in {1, 2, 4, 16}"
sig1="$(BLOOD_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$ws/bml-kaggle-bench" --invariance-only --data-dir "$ws/data")"
sig2="$(BLOOD_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 "$ws/bml-kaggle-bench" --invariance-only --data-dir "$ws/data")"
sig4="$(BLOOD_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 "$ws/bml-kaggle-bench" --invariance-only --data-dir "$ws/data")"
sig16="$(BLOOD_THREADS=16 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 "$ws/bml-kaggle-bench" --invariance-only --data-dir "$ws/data")"
echo "  BLOOD_THREADS=1 : $sig1"
echo "  BLOOD_THREADS=2 : $sig2"
echo "  BLOOD_THREADS=4 : $sig4"
echo "  BLOOD_THREADS=16: $sig16"
if [ "$sig1" != "$sig2" ] || [ "$sig1" != "$sig4" ] || [ "$sig1" != "$sig16" ]; then
  echo "thread-count invariance check FAILED" >&2
  exit 1
fi
cat > "$ws/invariance.json" <<EOF
{"pass": true, "t1": "$sig1", "t2": "$sig2", "t4": "$sig4", "t16": "$sig16"}
EOF

echo "[4/7] Run pure-Blood release Kaggle benchmarks (warmup=$warmup, samples=$samples, case=$case_filter)"
BLOOD_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$ws/bml-kaggle-bench" --case "$case_filter" --data-dir "$ws/data" --out "$ws/bml-raw.json" --warmup "$warmup" --samples "$samples"

echo "[5/7] Run pinned single-threaded Python benchmarks (warmup=$warmup, samples=$samples)"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$root/benchmarks/kaggle/python"

"$py_frame" "$root/benchmarks/kaggle/python/bench_frame_fe.py" \
  --data-dir "$ws/data" --cache-dir "$ws/py_cache" --out "$ws/py-frame.json" --warmup "$warmup" --samples "$samples"

"$py_sk" "$root/benchmarks/kaggle/python/bench_sklearn_scipy.py" \
  --data-dir "$ws/data" --cache-dir "$ws/py_cache" --out "$ws/py-sk.json" --warmup "$warmup" --samples "$samples"

"$py_va" "$root/benchmarks/kaggle/python/bench_torch_va.py" \
  --data-dir "$ws/data" --cache-dir "$ws/py_cache" --out "$ws/py-torch.json" --warmup "$warmup" --samples "$samples"

"$py_sk" "$root/benchmarks/kaggle/python/bench_sklearn_scipy.py" \
  --data-dir "$ws/data" --cache-dir "$ws/py_cache" --out "$ws/py-sk.json" --warmup "$warmup" --samples "$samples" --audio-rf-only

"$py_sm" "$root/benchmarks/kaggle/python/bench_statsmodels.py" \
  --cache-dir "$ws/py_cache" --out "$ws/py-sm.json" --warmup "$warmup" --samples "$samples"

echo "[6/7] Combine and verify parity -> artifacts/kaggle-benchmarks-raw.json"
blood_ver="$("$blood" --version)"
"$py_sk" "$root/benchmarks/kaggle/python/combine_report.py" \
  --bml "$ws/bml-raw.json" \
  --py-frame "$ws/py-frame.json" \
  --py-sk "$ws/py-sk.json" \
  --py-sm "$ws/py-sm.json" \
  --py-torch "$ws/py-torch.json" \
  --cache-dir "$ws/py_cache" \
  --manifest "$root/reference/data/kaggle/manifest.json" \
  --blood-version "$blood_ver" \
  --ldd-output "$ldd_out" \
  --invariance-json "$ws/invariance.json" \
  --out "$root/artifacts/kaggle-benchmarks-raw.json"

echo "[7/7] Kaggle benchmark suite complete"
