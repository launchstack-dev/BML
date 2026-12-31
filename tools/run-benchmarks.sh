#!/usr/bin/env bash
# Reproducible release microbenchmark harness for Blood AI (BML).
# - Runs native Blood 0.0.26 `blood bench` (`std.perf.Bencher`) on `benchmarks/micro`
# - Builds pure-Blood release runner `bml.micro.main` (`--release --opt 3 --lto thin`)
# - Audits sole `DT_NEEDED = [libc.so.6]`
# - Hard-asserts 100% full-element IEEE-754 SHA-256 `1T == 4T` bit-equality
#   both in-process (`Tasks.Deterministic` vs `PoolTasks`) and cross-process
#   (`BLOOD_THREADS` in {1, 2, 4, 16})
# - Runs ABBA interleaved comparison vs pinned Python (NumPy/SciPy/scikit-learn)
# - Writes structured JSON receipt to `artifacts/benchmarks-raw.json` (`bml.benchmarks.v2`)
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

blood="${BLOOD_BIN:-$HOME/.local/bin/blood}"
if [ ! -x "$blood" ]; then
  echo "blood not found at $blood; run tools/bootstrap-blood.sh first" >&2
  exit 1
fi

py_oracle="${PYTHON_BIN:-}"
if [ -z "$py_oracle" ]; then
  if [ -x "/content/oracle-venv/bin/python" ]; then
    py_oracle="/content/oracle-venv/bin/python"
  elif [ -x "$root/reference/.venv/bin/python" ]; then
    py_oracle="$root/reference/.venv/bin/python"
  fi
fi

warmup="${BENCH_WARMUP:-3}"
samples="${BENCH_SAMPLES:-15}"
native_samples="${BENCH_NATIVE_SAMPLES:-5}"
plant_bug="${BENCH_PLANT_BUG:-none}"

mkdir -p "$root/artifacts"
ws="${BML_BENCH_STAGE_DIR:-/tmp/bml-bench-ws}"
db="${BML_BENCH_DB_DIR:-/tmp/bml-bench-db}"
rm -rf "$ws"
mkdir -p "$ws/packages" "$ws/benchmarks" "$ws/abba"

cat > "$ws/workspace.blood" <<'EOF'
Workspace {
    members: ["packages/*", "benchmarks/micro"]
}
EOF

cp "$root/package.lock" "$ws/package.lock"
if [ -f "$root/blood-lint.json" ]; then
  cp "$root/blood-lint.json" "$ws/blood-lint.json"
fi
cp -r "$root/packages/core" "$root/packages/array" "$root/packages/linalg" \
      "$root/packages/sci" "$root/packages/ml" "$root/packages/torch" \
      "$root/packages/audio" "$ws/packages/"
cp -r "$root/benchmarks/micro" "$ws/benchmarks/micro"

echo "[1/5] Fetch dependencies and build pure-Blood release microbenchmark runner (--release --opt 3 --lto thin)"
(
  cd "$ws"
  "$blood" pkg fetch
  BLOOD_NO_VERDICT_CACHE=1 "$blood" --db "$db" build bml.micro.main --release --opt 3 --lto thin -o "$ws/bml-micro-bench"
)

echo "[2/5] Verify pure-Blood dynamic linkage (sole DT_NEEDED == [libc.so.6])"
needed_libs="$(readelf -d "$ws/bml-micro-bench" 2>/dev/null | grep NEEDED || true)"
echo "$needed_libs"
needed_count="$(printf '%s\n' "$needed_libs" | grep -c 'Shared library:' || true)"
if [ "$needed_count" -ne 1 ] || ! printf '%s\n' "$needed_libs" | grep -q '\[libc.so.6\]'; then
  echo "ERROR: DT_NEEDED audit failed; expected sole [libc.so.6]" >&2
  exit 1
fi

echo "[3/5] Run native Blood std.perf.Bencher suite (blood bench benchmarks/micro)"
(
  cd "$ws"
  BLOOD_NO_VERDICT_CACHE=1 "$blood" --db "$db" bench \
    --samples "$native_samples" --warmup-ms 25 --min-ms 25 --json benchmarks/micro \
    > "$ws/native-bench-raw.json"
)
echo "  native blood bench JSON captured -> $ws/native-bench-raw.json"

echo "[4/5] Hard-assert full-element IEEE-754 SHA-256 1T == 4T bit-equality"
BLOOD_THREADS=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$ws/bml-micro-bench" --verify-1t-4t --plant-bug "$plant_bug" > "$ws/invariance-1t-4t.json"
cat "$ws/invariance-1t-4t.json"

sig1="$(BLOOD_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$ws/bml-micro-bench" --invariance-only --plant-bug none)"
sig2="$(BLOOD_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$ws/bml-micro-bench" --invariance-only --plant-bug none)"
sig4="$(BLOOD_THREADS=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$ws/bml-micro-bench" --invariance-only --plant-bug "$plant_bug")"
sig16="$(BLOOD_THREADS=16 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$ws/bml-micro-bench" --invariance-only --plant-bug none)"
echo "  BLOOD_THREADS=1 : $sig1"
echo "  BLOOD_THREADS=2 : $sig2"
echo "  BLOOD_THREADS=4 : $sig4"
echo "  BLOOD_THREADS=16: $sig16"
if [ "$sig1" != "$sig2" ] || [ "$sig1" != "$sig4" ] || [ "$sig1" != "$sig16" ]; then
  echo "ERROR: cross-process full-element SHA-256 thread-count invariance FAILED" >&2
  exit 1
fi

echo "[5/5] Run ABBA interleaved BML vs Python microbenchmarks -> artifacts/benchmarks-raw.json"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

BLOOD_THREADS=4 "$ws/bml-micro-bench" --warmup "$warmup" --samples "$samples" --plant-bug "$plant_bug" --out "$ws/abba/bml-a1.json"
if [ -n "$py_oracle" ] && [ -x "$py_oracle" ]; then
  "$py_oracle" "$root/benchmarks/micro/py_micro_oracle.py" --warmup "$warmup" --samples "$samples" --out "$ws/abba/py-b1.json"
  "$py_oracle" "$root/benchmarks/micro/py_micro_oracle.py" --warmup 0 --samples "$samples" --out "$ws/abba/py-b2.json"
fi
BLOOD_THREADS=4 "$ws/bml-micro-bench" --warmup 0 --samples "$samples" --plant-bug "$plant_bug" --out "$ws/abba/bml-a2.json"

python3 - "$root/artifacts/benchmarks-raw.json" "$ws" "$("$blood" --version)" "$sig1" "$sig2" "$sig4" "$sig16" "$warmup" "$samples" <<'PY'
import datetime, json, os, pathlib, platform, re, subprocess, sys

out_path = pathlib.Path(sys.argv[1])
ws = pathlib.Path(sys.argv[2])
blood_ver = sys.argv[3]
sig1, sig2, sig4, sig16 = sys.argv[4:8]
warmup, samples = int(sys.argv[8]), int(sys.argv[9])

def sh(cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"

cpu = "unknown"
try:
    for ln in pathlib.Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
        if ln.startswith("model name"):
            cpu = ln.split(":", 1)[1].strip()
            break
except OSError:
    pass

a1 = json.loads((ws / "abba" / "bml-a1.json").read_text(encoding="utf-8"))
a2 = json.loads((ws / "abba" / "bml-a2.json").read_text(encoding="utf-8"))

# Verify bit-identical full-element SHA-256 across ABBA legs A1 and A2
a2_map = {(r["name"], r["shape"], r["dtype"], r["threads"]): r for r in a2["results"]}
merged_results = []
for r1 in a1["results"]:
    key = (r1["name"], r1["shape"], r1["dtype"], r1["threads"])
    r2 = a2_map[key]
    if r1["sha256"] != r2["sha256"]:
        raise SystemExit(f"ERROR: ABBA leg SHA-256 drift on {key}: {r1['sha256']} != {r2['sha256']}")
    row = dict(r1)
    row["median_ms"] = 0.5 * (float(r1["median_ms"]) + float(r2["median_ms"]))
    row["p95_ms"] = max(float(r1["p95_ms"]), float(r2["p95_ms"]))
    row["min_ms"] = min(float(r1["min_ms"]), float(r2["min_ms"]))
    row["max_ms"] = max(float(r1["max_ms"]), float(r2["max_ms"]))
    row["samples"] = int(r1["samples"]) + int(r2["samples"])
    merged_results.append(row)

py_results = []
py_versions = {}
py_b1_p = ws / "abba" / "py-b1.json"
py_b2_p = ws / "abba" / "py-b2.json"
if py_b1_p.exists() and py_b2_p.exists():
    b1 = json.loads(py_b1_p.read_text(encoding="utf-8"))
    b2 = json.loads(py_b2_p.read_text(encoding="utf-8"))
    py_versions = b1.get("versions", {})
    b2_map = {(r["name"], r["shape"], r["dtype"]): r for r in b2["results"]}
    for r1 in b1["results"]:
        key = (r1["name"], r1["shape"], r1["dtype"])
        r2 = b2_map[key]
        row = dict(r1)
        row["median_ms"] = 0.5 * (float(r1["median_ms"]) + float(r2["median_ms"]))
        row["p95_ms"] = max(float(r1["p95_ms"]), float(r2["p95_ms"]))
        row["min_ms"] = min(float(r1["min_ms"]), float(r2["min_ms"]))
        row["max_ms"] = max(float(r1["max_ms"]), float(r2["max_ms"]))
        row["samples"] = int(r1["samples"]) + int(r2["samples"])
        py_results.append(row)

native_bench_records = []
nb_path = ws / "native-bench-raw.json"
if nb_path.exists():
    raw_txt = nb_path.read_text(encoding="utf-8").strip()
    try:
        parsed = json.loads(raw_txt)
        native_bench_records = parsed if isinstance(parsed, list) else [parsed]
    except json.JSONDecodeError:
        for ln in raw_txt.splitlines():
            ln = ln.strip()
            if ln.startswith("{") and ln.endswith("}"):
                try:
                    native_bench_records.append(json.loads(ln))
                except json.JSONDecodeError:
                    pass

readelf_out = sh(["readelf", "-d", str(ws / "bml-micro-bench")])
dt_needed = re.findall(r"Shared library:\s*\[([^\]]+)\]", readelf_out)

doc = {
    "schema": "bml.benchmarks.v2",
    "cuda_available": False,
    "cuda_device": "none",
    "cuda_driver_version": 0,
    "cuda_total_mem_bytes": 0,
    "abba": {
        "order": "ABBA" if py_results else "AA",
        "rounds": 1,
        "warmup": warmup,
        "samples_per_leg": samples,
    },
    "invariance_1t_4t": a1["invariance_1t_4t"],
    "cross_process_invariance": {
        "pass": (sig1 == sig2 == sig4 == sig16),
        "t1": sig1,
        "t2": sig2,
        "t4": sig4,
        "t16": sig16,
    },
    "native_blood_bench": native_bench_records,
    "results": merged_results,
    "python_oracle_results": py_results,
    "environment": {
        "git_commit": sh(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(sh(["git", "status", "--short"])),
        "blood_version": blood_ver,
        "dt_needed": dt_needed,
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "platform": platform.platform(),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python_versions": py_versions,
        "thread_env": {
            "BLOOD_THREADS": "1 and 4 (PoolTasks)",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
        "nvidia_smi": sh(["nvidia-smi", "--query-gpu=name,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw,memory.total", "--format=csv,noheader"]),
    },
}
out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
print(f"wrote {out_path} ({len(merged_results)} BML rows, {len(py_results)} Python rows, {len(native_bench_records)} native bench records, DT_NEEDED={dt_needed})")
PY
