#!/usr/bin/env bash
# Build and run the Wave P1 Kaggle Competition Winning-Solutions Benchmark Suite
# with executable zero-leakage perturbation proofs, PoolTasks 1T == 4T bit-invariance,
# ABBA interleaved execution, SHA-256 prediction digests, paired bootstrap 95% CIs,
# and automated receipt validation.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

blood="${BLOOD_BIN:-$HOME/.local/bin/blood}"
default_py="$root/reference/.venv/bin/python"
if [ ! -x "$default_py" ] && [ -x "/content/oracle-venv/bin/python" ]; then
  default_py="/content/oracle-venv/bin/python"
fi
py_sk="${PYTHON_BIN:-$default_py}"
py_frame="${FRAME_PYTHON_BIN:-${PYTHON_BIN:-$default_py}}"
if [ -x "$root/reference/.venv-frame/bin/python" ] && [ -z "${FRAME_PYTHON_BIN:-}" ] && [ -z "${PYTHON_BIN:-}" ]; then
  py_frame="$root/reference/.venv-frame/bin/python"
fi
py_sm="${STATSMODELS_PYTHON_BIN:-${PYTHON_BIN:-$default_py}}"
if [ -x "$root/reference/.venv-statsmodels/bin/python" ] && [ -z "${STATSMODELS_PYTHON_BIN:-}" ] && [ -z "${PYTHON_BIN:-}" ]; then
  py_sm="$root/reference/.venv-statsmodels/bin/python"
fi
py_va="${VISION_AUDIO_PYTHON_BIN:-${PYTHON_BIN:-$default_py}}"
if [ -x "$root/reference/.venv-vision-audio/bin/python" ] && [ -z "${VISION_AUDIO_PYTHON_BIN:-}" ] && [ -z "${PYTHON_BIN:-}" ]; then
  py_va="$root/reference/.venv-vision-audio/bin/python"
fi

data_src="${BML_KAGGLE_DATA_DIR:-$root/reference/data/kaggle}"
if [ ! -f "$data_src/manifest.json" ] && [ -f "/content/kaggle-data/manifest.json" ]; then
  data_src="/content/kaggle-data"
fi

warmup="${KAGGLE_BENCH_WARMUP:-0}"
samples="${KAGGLE_BENCH_SAMPLES:-1}"
abba_rounds="${KAGGLE_ABBA_ROUNDS:-1}"
blood_threads="${BLOOD_BENCH_THREADS:-4}"
case_filter="${KAGGLE_BENCH_CASE:-all}"

if [ ! -x "$blood" ]; then
  echo "blood not found at $blood; run tools/bootstrap-blood.sh first" >&2
  exit 1
fi
if [ ! -f "$data_src/manifest.json" ]; then
  echo "missing Kaggle dataset manifest at $data_src/manifest.json; run tools/fetch-kaggle-benchmarks.py first" >&2
  exit 1
fi

mkdir -p "$root/artifacts"
ws="${BML_KAGGLE_STAGE_DIR:-/tmp/bml-kaggle-bench-ws}"
db="${BML_KAGGLE_DB_DIR:-/tmp/bml-kaggle-bench-db}"
rm -rf "$ws"
mkdir -p "$ws/packages" "$ws/benchmarks/kaggle" "$ws/py_cache" "$ws/preds" "$ws/abba"

cp "$root/workspace.blood" "$root/package.lock" "$ws/"
if [ -f "$root/blood-lint.json" ]; then
  cp "$root/blood-lint.json" "$ws/"
fi
cp -r "$root/packages/"* "$ws/packages/"
cp -r "$root/benchmarks/kaggle/blood" "$ws/benchmarks/kaggle/blood"
if [ -d "$root/benchmarks/micro" ]; then
  cp -r "$root/benchmarks/micro" "$ws/benchmarks/micro"
fi
ln -sfn "$data_src" "$ws/data"

echo "[1/8] Fetch verified official .Blood dependencies and build release binary (--release --opt 3 --lto thin)"
(
  cd "$ws"
  "$blood" pkg fetch
  "$blood" --db "$db" load . >/dev/null 2>&1 || rm -rf "$db"
  "$blood" --db "$db" build bml.kaggle_bench.main --release --opt 3 --lto thin -o "$ws/bml-kaggle-bench"
)

echo "[2/8] Verify dynamic linkage (pure-Blood DT_NEEDED == [libc.so.6] audit)"
ldd_out="$(ldd "$ws/bml-kaggle-bench" 2>&1 || true)"
echo "$ldd_out"
needed_libs="$(readelf -d "$ws/bml-kaggle-bench" 2>/dev/null | grep NEEDED || true)"
echo "$needed_libs"
needed_count="$(printf '%s\n' "$needed_libs" | grep -c 'Shared library:' || true)"
if [ "$needed_count" -ne 1 ] || ! printf '%s\n' "$needed_libs" | grep -q '\[libc.so.6\]'; then
  echo "ERROR: DT_NEEDED audit failed; expected sole [libc.so.6]" >&2
  exit 1
fi

echo "[3/8] Run executable zero-leakage perturbation invariance proof (--verify-zero-leakage)"
BLOOD_THREADS="$blood_threads" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$ws/bml-kaggle-bench" --verify-zero-leakage --data-dir "$ws/data" --out "$ws/zero-leakage.json"

echo "[4/8] Verify PoolTasks thread-count bit-invariance across BLOOD_THREADS in {1, 2, 4, 16}"
sig1="$(BLOOD_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$ws/bml-kaggle-bench" --invariance-only --data-dir "$ws/data")"
sig2="$(BLOOD_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$ws/bml-kaggle-bench" --invariance-only --data-dir "$ws/data")"
sig4="$(BLOOD_THREADS=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$ws/bml-kaggle-bench" --invariance-only --data-dir "$ws/data")"
sig16="$(BLOOD_THREADS=16 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$ws/bml-kaggle-bench" --invariance-only --data-dir "$ws/data")"
echo "  BLOOD_THREADS=1 : $sig1"
echo "  BLOOD_THREADS=2 : $sig2"
echo "  BLOOD_THREADS=4 : $sig4"
echo "  BLOOD_THREADS=16: $sig16"
if [ "$sig1" != "$sig2" ] || [ "$sig1" != "$sig4" ] || [ "$sig1" != "$sig16" ]; then
  echo "ERROR: thread-count invariance check FAILED" >&2
  exit 1
fi
cat > "$ws/invariance.json" <<EOF
{"pass": true, "t1": "$sig1", "t2": "$sig2", "t4": "$sig4", "t16": "$sig16"}
EOF

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$root/benchmarks/kaggle/python"

run_bml_leg() {
  local tag="$1"
  local w="$2"
  echo "  [ABBA:$tag] Pure-Blood BML (BLOOD_THREADS=$blood_threads, warmup=$w, samples=$samples)..."
  BLOOD_THREADS="$blood_threads" "$ws/bml-kaggle-bench" \
    --case "$case_filter" \
    --data-dir "$ws/data" \
    --preds-dir "$ws/preds" \
    --out "$ws/abba/bml-$tag.json" \
    --warmup "$w" \
    --samples "$samples"
}

run_py_leg() {
  local tag="$1"
  local w="$2"
  echo "  [ABBA:$tag] Fair Python baselines (warmup=$w, samples=$samples)..."
  "$py_frame" "$root/benchmarks/kaggle/python/bench_frame_fe.py" \
    --data-dir "$ws/data" --cache-dir "$ws/py_cache" --out "$ws/abba/py-frame-$tag.json" --warmup "$w" --samples "$samples"
  "$py_sk" "$root/benchmarks/kaggle/python/bench_sklearn_scipy.py" \
    --data-dir "$ws/data" --cache-dir "$ws/py_cache" --out "$ws/abba/py-sk-$tag.json" --warmup "$w" --samples "$samples"
  "$py_va" "$root/benchmarks/kaggle/python/bench_torch_va.py" \
    --data-dir "$ws/data" --cache-dir "$ws/py_cache" --out "$ws/abba/py-torch-$tag.json" --warmup "$w" --samples "$samples"
  "$py_sk" "$root/benchmarks/kaggle/python/bench_sklearn_scipy.py" \
    --data-dir "$ws/data" --cache-dir "$ws/py_cache" --out "$ws/abba/py-sk-$tag.json" --warmup "$w" --samples "$samples" --audio-hgb-only
  "$py_sm" "$root/benchmarks/kaggle/python/bench_statsmodels.py" \
    --cache-dir "$ws/py_cache" --out "$ws/abba/py-sm-$tag.json" --warmup "$w" --samples "$samples"
}

echo "[5/8] Execute ABBA interleaved benchmark schedule (rounds=$abba_rounds, warmup=$warmup, samples=$samples)"
bml_jsons=()
py_frame_jsons=()
py_sk_jsons=()
py_sm_jsons=()
py_torch_jsons=()

for ((r = 1; r <= abba_rounds; r++)); do
  w_first=0
  if [ "$r" -eq 1 ]; then
    w_first="$warmup"
  fi
  run_bml_leg "r${r}a1" "$w_first"
  run_py_leg "r${r}b1" "$w_first"
  run_py_leg "r${r}b2" 0
  run_bml_leg "r${r}a2" 0

  bml_jsons+=("$ws/abba/bml-r${r}a1.json" "$ws/abba/bml-r${r}a2.json")
  py_frame_jsons+=("$ws/abba/py-frame-r${r}b1.json" "$ws/abba/py-frame-r${r}b2.json")
  py_sk_jsons+=("$ws/abba/py-sk-r${r}b1.json" "$ws/abba/py-sk-r${r}b2.json")
  py_sm_jsons+=("$ws/abba/py-sm-r${r}b1.json" "$ws/abba/py-sm-r${r}b2.json")
  py_torch_jsons+=("$ws/abba/py-torch-r${r}b1.json" "$ws/abba/py-torch-r${r}b2.json")
done

echo "[6/8] Combine ABBA rounds, compute paired bootstrap 95% CIs & SHA-256 digests -> artifacts/kaggle-benchmarks-raw.json"
blood_ver="$("$blood" --version)"
"$py_sk" "$root/benchmarks/kaggle/python/combine_report.py" \
  --bml "${bml_jsons[@]}" \
  --py-frame "${py_frame_jsons[@]}" \
  --py-sk "${py_sk_jsons[@]}" \
  --py-sm "${py_sm_jsons[@]}" \
  --py-torch "${py_torch_jsons[@]}" \
  --cache-dir "$ws/py_cache" \
  --preds-dir "$ws/preds" \
  --manifest "$data_src/manifest.json" \
  --blood-version "$blood_ver" \
  --ldd-output "$ldd_out" \
  --dt-needed "libc.so.6" \
  --invariance-json "$ws/invariance.json" \
  --zero-leakage-json "$ws/zero-leakage.json" \
  --abba-rounds "$abba_rounds" \
  --abba-warmup "$warmup" \
  --abba-samples "$samples" \
  --blood-threads "$blood_threads" \
  --out "$root/artifacts/kaggle-benchmarks-raw.json"

echo "[7/8] Validate JSON receipt via tools/validate-benchmarks.py"
if [ "${KAGGLE_SYNC_DOCS:-0}" = "1" ]; then
  "$py_sk" "$root/tools/validate-benchmarks.py" --update --receipt "$root/artifacts/kaggle-benchmarks-raw.json"
  "$py_sk" "$root/tools/validate-benchmarks.py" --check --receipt "$root/artifacts/kaggle-benchmarks-raw.json"
elif [ "$case_filter" = "all" ]; then
  "$py_sk" "$root/tools/validate-benchmarks.py" --check --receipt-only --receipt "$root/artifacts/kaggle-benchmarks-raw.json"
fi

echo "[8/8] Wave P1 Kaggle benchmark suite complete"
