#!/usr/bin/env python3
"""Download and prepare 6 compact Kaggle datasets for BML vs Python benchmarks.

Python stdlib only. Shells out to the local Kaggle CLI:
- Windows: `py -3.13 -m kaggle.cli` with user site-packages on PYTHONPATH if needed
- Other:   `kaggle` on PATH

Downloads stay under gitignored `reference/data/kaggle/` and produce a SHA-256
`manifest.json`. Idempotent: skips downloading files that already exist and
pass basic non-empty checks.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import wave
import zipfile
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "reference" / "data" / "kaggle"
WIN_USER_SITE = Path(
    r"C:\Users\MoZayed\AppData\Roaming\Python\Python313\site-packages"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def kaggle_cmd_prefix() -> tuple[list[str], dict[str, str]]:
    env = os.environ.copy()
    if os.name == "nt":
        if WIN_USER_SITE.is_dir():
            existing = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = (
                f"{WIN_USER_SITE};{existing}" if existing else str(WIN_USER_SITE)
            )
        return ["py", "-3.13", "-m", "kaggle.cli"], env
    kaggle_bin = shutil.which("kaggle")
    if kaggle_bin:
        return [kaggle_bin], env
    raise RuntimeError("kaggle CLI not found on PATH")


def run_kaggle(args: list[str]) -> None:
    prefix, env = kaggle_cmd_prefix()
    cmd = prefix + args
    print(f"  $ {' '.join(args)}")
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout, file=sys.stderr)
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"Kaggle CLI failed (rc={res.returncode}): {' '.join(args)}")
    if res.stdout.strip():
        for line in res.stdout.strip().splitlines()[-5:]:
            print(f"    {line}")


def unzip_if_present(dest_dir: Path, filename: str) -> Path:
    target = dest_dir / filename
    zip_path = dest_dir / f"{filename}.zip"
    if zip_path.exists():
        print(f"  unzipping {zip_path.name}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dest_dir)
        zip_path.unlink()
    if not target.exists():
        # Sometimes kaggle wraps single-file downloads in <competition>.zip
        for zp in sorted(dest_dir.glob("*.zip")):
            with zipfile.ZipFile(zp, "r") as zf:
                if filename in zf.namelist():
                    zf.extract(filename, dest_dir)
            zp.unlink()
    if not target.exists():
        raise FileNotFoundError(f"Expected {target} after download/unzip")
    return target


def ensure_comp_file(dest_dir: Path, comp: str, filename: str) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / filename
    if target.exists() and target.stat().st_size > 0:
        print(f"  [cached] {target.relative_to(REPO_ROOT)} ({target.stat().st_size} B)")
        return target
    run_kaggle(["competitions", "download", "-c", comp, "-f", filename, "-p", str(dest_dir)])
    return unzip_if_present(dest_dir, filename)


def ensure_dataset_unzip(dest_dir: Path, slug: str, sentinel: str) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / sentinel
    if target.exists() and target.stat().st_size > 0:
        print(f"  [cached] {target.relative_to(REPO_ROOT)} ({target.stat().st_size} B)")
        return target
    run_kaggle(["datasets", "download", "-d", slug, "--unzip", "-p", str(dest_dir)])
    if not target.exists():
        raise FileNotFoundError(f"Expected sentinel {target} in {dest_dir}")
    return target


def build_digit_subset(src_csv: Path, dst_csv: Path) -> dict:
    if dst_csv.exists() and dst_csv.stat().st_size > 0:
        print(f"  [cached] {dst_csv.relative_to(REPO_ROOT)} ({dst_csv.stat().st_size} B)")
        with dst_csv.open("r", newline="", encoding="utf-8") as f:
            rows = sum(1 for _ in f) - 1
        return {"rows": rows, "train_rows": 1000, "val_rows": 200}

    per_digit: dict[int, list[str]] = defaultdict(list)
    with src_csv.open("r", encoding="utf-8") as f:
        header = f.readline()
        for line in f:
            if not line.strip():
                continue
            comma = line.find(",")
            lbl = int(line[:comma])
            if len(per_digit[lbl]) < 120:
                per_digit[lbl].append(line)
            if all(len(per_digit[d]) >= 120 for d in range(10)):
                break

    for d in range(10):
        if len(per_digit[d]) < 120:
            raise RuntimeError(f"Digit {d} had only {len(per_digit[d])} rows (<120)")

    # Interleave by digit: index i -> digit (i % 10), sample (i // 10)
    # Rows 0..999 = 100 per digit (train), 1000..1199 = 20 per digit (val)
    with dst_csv.open("w", encoding="utf-8", newline="\n") as out:
        out.write(header if header.endswith("\n") else header + "\n")
        for sample_idx in range(120):
            for d in range(10):
                row = per_digit[d][sample_idx]
                out.write(row if row.endswith("\n") else row + "\n")

    return {"rows": 1200, "train_rows": 1000, "val_rows": 200}


def build_spoken_digits_manifest(fsdd_dir: Path, manifest_csv: Path) -> dict:
    rec_dir = fsdd_dir / "recordings"
    if not rec_dir.is_dir():
        raise FileNotFoundError(f"Missing recordings directory: {rec_dir}")

    if manifest_csv.exists() and manifest_csv.stat().st_size > 0:
        with manifest_csv.open("r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        tr_rows = [r for r in rows if r["split"] == "train"]
        te_rows = [r for r in rows if r["split"] == "test"]
        tr_spk = {r["speaker"] for r in tr_rows}
        te_spk = {r["speaker"] for r in te_rows}
        all_spk = tr_spk | te_spk
        if len(rows) == 3000 and len(all_spk) == 6 and tr_spk.isdisjoint(te_spk):
            print(f"  [cached] {manifest_csv.relative_to(REPO_ROOT)} ({manifest_csv.stat().st_size} B, 6-speaker LOSO)")
            return {
                "rows": len(rows),
                "train_rows": len(tr_rows),
                "test_rows": len(te_rows),
                "split_scheme": "leave_one_speaker_out",
                "train_speakers": sorted(tr_spk),
                "test_speakers": sorted(te_spk),
            }
        print(f"  [rebuild] {manifest_csv.relative_to(REPO_ROOT)} (old single-speaker cache -> 6-speaker LOSO)")

    by_speaker: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for wav_path in sorted(rec_dir.glob("*.wav")):
        parts = wav_path.stem.split("_")
        if len(parts) != 3:
            continue
        digit_s, speaker, idx_s = parts
        if not digit_s.isdigit() or not idx_s.isdigit():
            continue
        digit = int(digit_s)
        if digit < 0 or digit > 9:
            continue
        # Validate RIFF/WAVE PCM16 mono 8 kHz
        with wave.open(str(wav_path), "rb") as w:
            if (
                w.getnchannels() != 1
                or w.getsampwidth() != 2
                or w.getframerate() != 8000
                or w.getnframes() == 0
            ):
                continue
        rel = f"recordings/{wav_path.name}"
        by_speaker[speaker].append((digit, rel))

    all_speakers = sorted(by_speaker.keys())
    if len(all_speakers) != 6:
        raise RuntimeError(f"Expected 6 FSDD speakers, found {len(all_speakers)}: {all_speakers}")
    test_speaker = "yweweler"
    if test_speaker not in by_speaker:
        raise RuntimeError(f"Expected held-out speaker {test_speaker!r} in {all_speakers}")
    train_speakers = [s for s in all_speakers if s != test_speaker]
    assert set(train_speakers).isdisjoint({test_speaker})

    selected_rows: list[tuple[str, int, str, str]] = []
    for spk in train_speakers:
        for digit, rel in sorted(by_speaker[spk], key=lambda t: (t[0], t[1])):
            selected_rows.append((rel, digit, spk, "train"))
    for digit, rel in sorted(by_speaker[test_speaker], key=lambda t: (t[0], t[1])):
        selected_rows.append((rel, digit, test_speaker, "test"))

    # Write train rows first (5 speakers), then test rows (unseen speaker yweweler)
    with manifest_csv.open("w", encoding="utf-8", newline="\n") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["filename", "label", "speaker", "split"])
        for rel, d, speaker, split in selected_rows:
            writer.writerow([rel, d, speaker, split])

    n_tr = sum(1 for r in selected_rows if r[3] == "train")
    n_te = sum(1 for r in selected_rows if r[3] == "test")
    return {
        "rows": len(selected_rows),
        "train_rows": n_tr,
        "test_rows": n_te,
        "split_scheme": "leave_one_speaker_out",
        "train_speakers": train_speakers,
        "test_speakers": [test_speaker],
    }


def file_record(path: Path) -> dict:
    return {
        "path": path.relative_to(DATA_ROOT).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def main() -> int:
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    datasets_meta: dict[str, dict] = {}

    print("[1/6] house-prices (house-prices-advanced-regression-techniques)")
    hp_dir = DATA_ROOT / "house-prices"
    hp_train = ensure_comp_file(hp_dir, "house-prices-advanced-regression-techniques", "train.csv")
    datasets_meta["house-prices"] = {
        "source": "competition:house-prices-advanced-regression-techniques",
        "files": [file_record(hp_train)],
    }

    print("[2/6] titanic (dataset: hesh97/titanicdataset-traincsv)")
    ti_dir = DATA_ROOT / "titanic"
    ti_train = ensure_dataset_unzip(ti_dir, "hesh97/titanicdataset-traincsv", "train.csv")
    datasets_meta["titanic"] = {
        "source": "dataset:hesh97/titanicdataset-traincsv",
        "files": [file_record(ti_train)],
    }

    print("[3/6] bike-sharing (bike-sharing-demand)")
    bk_dir = DATA_ROOT / "bike-sharing"
    bk_train = ensure_comp_file(bk_dir, "bike-sharing-demand", "train.csv")
    datasets_meta["bike-sharing"] = {
        "source": "competition:bike-sharing-demand",
        "files": [file_record(bk_train)],
    }

    print("[4/6] march-mania (march-machine-learning-mania-2026)")
    mm_dir = DATA_ROOT / "march-mania"
    mm_seeds = ensure_comp_file(mm_dir, "march-machine-learning-mania-2026", "MNCAATourneySeeds.csv")
    mm_tourn = ensure_comp_file(
        mm_dir, "march-machine-learning-mania-2026", "MNCAATourneyCompactResults.csv"
    )
    mm_reg = ensure_comp_file(
        mm_dir, "march-machine-learning-mania-2026", "MRegularSeasonCompactResults.csv"
    )
    datasets_meta["march-mania"] = {
        "source": "competition:march-machine-learning-mania-2026",
        "files": [file_record(mm_seeds), file_record(mm_tourn), file_record(mm_reg)],
    }

    print("[5/6] digit-recognizer (dataset: animatronbot/mnist-digit-recognizer)")
    dg_dir = DATA_ROOT / "digit-recognizer"
    dg_train = ensure_dataset_unzip(dg_dir, "animatronbot/mnist-digit-recognizer", "train.csv")
    dg_sub = dg_dir / "subset_1200.csv"
    dg_info = build_digit_subset(dg_train, dg_sub)
    datasets_meta["digit-recognizer"] = {
        "source": "dataset:animatronbot/mnist-digit-recognizer",
        "subset": dg_info,
        "files": [file_record(dg_train), file_record(dg_sub)],
    }

    print("[6/6] spoken-digits (dataset: joserzapata/free-spoken-digit-dataset-fsdd)")
    sd_dir = DATA_ROOT / "spoken-digits"
    ensure_dataset_unzip(
        sd_dir, "joserzapata/free-spoken-digit-dataset-fsdd", "recordings/0_george_0.wav"
    )
    sd_manifest = sd_dir / "manifest.csv"
    sd_info = build_spoken_digits_manifest(sd_dir, sd_manifest)
    wav_files = []
    with sd_manifest.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            wav_files.append(sd_dir / row["filename"])
    wav_digest = hashlib.sha256()
    wav_total = 0
    for wf in wav_files:
        wav_digest.update(wf.name.encode("utf-8"))
        wav_digest.update(b":")
        wav_digest.update(sha256_file(wf).encode("utf-8"))
        wav_digest.update(b"\n")
        wav_total += wf.stat().st_size
    datasets_meta["spoken-digits"] = {
        "source": "dataset:joserzapata/free-spoken-digit-dataset-fsdd",
        "subset": sd_info,
        "files": [file_record(sd_manifest)],
        "selected_wavs": {
            "count": len(wav_files),
            "total_bytes": wav_total,
            "aggregate_sha256": wav_digest.hexdigest(),
        },
    }

    manifest = {
        "schema": "bml.kaggle_datasets.v1",
        "root": str(DATA_ROOT.relative_to(REPO_ROOT).as_posix()),
        "datasets": datasets_meta,
    }
    manifest_path = DATA_ROOT / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {manifest_path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
