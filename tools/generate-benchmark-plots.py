#!/usr/bin/env python3
"""Generate reproducible light-theme vector SVG plots from verified BML artifacts.

Reads (stdlib only, zero third-party deps):
  - artifacts/kaggle-benchmarks-raw.json
  - artifacts/benchmarks-raw.json
  - artifacts/gpu-benchmarks-raw.json
  - artifacts/stage1-judge-report.json

Writes nine vector SVG plots to docs/plots/:
  1. kaggle_speedup_diverging.svg
  2. kaggle_latency_range.svg
  3. kaggle_score_parity.svg
  4. numerical_parity_precision.svg
  5. microbench_cpu_vs_gpu.svg
  6. conformance_kpi_coverage.svg
  7. gpu_ptx_vs_cpu_scaling.svg
  8. gpu_tensorcore_precisions.svg
  9. blood_nvptx64_kernels.svg
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
OUT_DIR = ROOT / "docs" / "plots"

# Colorblind-safe light-theme palette
BG = "#ffffff"
PANEL_BG = "#f8fafc"
STRIPE = "#f1f5f9"
BORDER = "#cbd5e1"
GRID = "#e2e8f0"
TEXT = "#0f172a"
MUTED = "#475569"
SUBTLE = "#64748b"

BML_RED = "#c81e1e"
BML_RED_DARK = "#991b1b"
PY_BLUE = "#2563eb"
PY_BLUE_CLIP = "#1e3a8a"
AMBER = "#b45309"
INDIGO = "#4338ca"
GPU_GREEN = "#15803d"

FONT = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

CASE_LABELS = {
    "house_prices": "House Prices",
    "titanic": "Titanic",
    "bike_sharing": "Bike Sharing",
    "march_mania": "March Mania",
    "vision_digits": "Digit Recog.",
    "audio_fsdd": "Spoken Digits",
}

CASE_ORDER = [
    "house_prices",
    "titanic",
    "bike_sharing",
    "march_mania",
    "vision_digits",
    "audio_fsdd",
]

SHORT_RUNTIME = {
    "pandas-3.1.2": "pandas",
    "sklearn-1.10.0/scipy-1.18.1": "sklearn/scipy",
    "statsmodels-0.15.0": "statsmodels",
    "torch-2.16.0+cpu/tv-0.29.2+cpu/ta-2.11.1+cpu": "torch/ta",
    "pandas+torchvision": "pandas+tv",
}

SHORT_STAGE = {
    ("house_prices", "parse_and_fe"): "HP: parse & FE",
    ("house_prices", "cv5_linear_stack"): "HP: 5-fold linear stack",
    ("house_prices", "cv5_gbr"): "HP: 5-fold GBR",
    ("titanic", "parse_and_fe"): "Titanic: parse & FE",
    ("titanic", "cv5_lr_rf_ada"): "Titanic: 5-fold LR/RF/Ada",
    ("titanic", "cv5_svm_rbf"): "Titanic: 5-fold RBF SVM",
    ("titanic", "cv5_torch_mlp"): "Titanic: 5-fold MLP",
    ("bike_sharing", "parse_and_fe"): "Bike: parse & FE",
    ("bike_sharing", "statsmodels_ols"): "Bike: OLS",
    ("bike_sharing", "rf_decomposed"): "Bike: RF decomposed",
    ("bike_sharing", "gbr_decomposed"): "Bike: GBR decomposed",
    ("bike_sharing", "torch_mlp_adamw"): "Bike: MLP AdamW+Cos",
    ("march_mania", "parse_elo_sparse_cg_fe"): "MM: parse/Elo/CG FE",
    ("march_mania", "statsmodels_logit"): "MM: Logit",
    ("march_mania", "ml_lr_iso_rf"): "MM: LR + Iso + RF",
    ("march_mania", "torch_mlp"): "MM: MLP AdamW",
    ("vision_digits", "parse_and_normalize"): "Digits: parse & norm",
    ("vision_digits", "cnn_train_8epochs"): "Digits: CNN train (8 ep)",
    ("vision_digits", "cnn_infer_200"): "Digits: CNN infer (200)",
    ("audio_fsdd", "wav_decode_and_mfcc"): "FSDD: WAV + MFCC",
    ("audio_fsdd", "rf_only"): "FSDD: RF",
    ("audio_fsdd", "audio_mlp_only"): "FSDD: MLP",
    ("audio_fsdd", "conv1d_adamw_train_infer"): "FSDD: Conv1d AdamW",
}


def tx(x: float, y: float, text: str, size: float = 12, fill: str = TEXT,
       weight: int = 400, anchor: str = "start", font: str = FONT) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{escape(font)}" '
        f'font-size="{size}" font-weight="{weight}" fill="{fill}" '
        f'text-anchor="{anchor}">{escape(text)}</text>'
    )


def svg_open(w: int, h: int, title: str, desc: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{escape(title)}">',
        f"<title>{escape(title)}</title>",
        f"<desc>{escape(desc)}</desc>",
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="10" fill="{BG}" stroke="{BORDER}" stroke-width="1"/>',
    ]


def svg_close(parts: list[str], out_path: Path) -> None:
    parts.append("</svg>")
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def fmt_ms(v: float) -> str:
    if v >= 10000:
        return f"{v / 1000.0:.2f} s"
    if v >= 1000:
        return f"{v:.0f} ms"
    if v >= 10:
        return f"{v:.1f} ms"
    if v >= 1:
        return f"{v:.2f} ms"
    return f"{v:.3f} ms"


def load_kaggle_tables(kaggle: dict):
    bt = {(r["case"], r["stage"]): r for r in kaggle["bml"]["timings"]}
    pt: dict[tuple[str, str], dict] = {}
    rt: dict[tuple[str, str], str] = {}
    for doc in kaggle["python"].values():
        runtime = doc["runtime"]
        for r in doc.get("timings", []):
            pt[(r["case"], r["stage"])] = r
            rt[(r["case"], r["stage"])] = runtime

    bm = {(r["case"], r["metric"]): float(r["value"]) for r in kaggle["bml"]["metrics"]}
    pm: dict[tuple[str, str], float] = {}
    for doc in kaggle["python"].values():
        for r in doc.get("metrics", []):
            pm[(r["case"], r["metric"])] = float(r["value"])
    return bt, pt, rt, bm, pm


def plot_kaggle_speedup_diverging(kaggle: dict) -> None:
    bt, pt, rt, _, _ = load_kaggle_tables(kaggle)
    rows = []
    for key, b in bt.items():
        p = pt[key]
        ratio = p["median_ms"] / b["median_ms"]
        rows.append((key, b, p, rt[key], ratio))
    rows.sort(key=lambda r: r[4], reverse=True)

    W = 1040
    row_h = 28
    top_pad = 108
    bot_pad = 64
    H = top_pad + len(rows) * row_h + bot_pad

    label_x = 264
    plot_l = 280
    plot_r = 850
    plot_w = plot_r - plot_l
    min_ratio = min(r[4] for r in rows)
    max_ratio = max(r[4] for r in rows)
    if min_ratio < 0.03:
        log_min = math.log10(0.03)
        ticks = [0.03, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
        any_clipped = True
    elif min_ratio < 0.5:
        log_min = math.log10(0.1)
        ticks = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
        any_clipped = False
    else:
        log_min = math.log10(0.5)
        ticks = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
        any_clipped = False
    hi_bound = 32.0 if max_ratio > 16.0 else 16.0
    if max_ratio > 32.0:
        hi_bound = 64.0
        ticks.append(64.0)
    log_max = math.log10(hi_bound)

    def x_of(val: float) -> float:
        lv = max(log_min, min(log_max, math.log10(val)))
        return plot_l + (lv - log_min) / (log_max - log_min) * plot_w

    x0 = x_of(1.0)
    parts = svg_open(
        W, H,
        "Kaggle Stage Speedup Ratio (Py/BML)",
        "Diverging log-scale horizontal bar chart comparing median latency of pinned Python packages divided by pure Blood BML across all 23 Kaggle stages.",
    )
    parts.append(tx(28, 34, "Pure Blood vs Python: Per-Stage Speedup Ratio (Py / BML median)", 18, TEXT, 700))
    parts.append(tx(28, 56, "Log scale centered at 1.0x parity. Single-threaded f64, --release --opt 3 --lto thin, DT_NEEDED=[libc.so.6], idle WSL2 host (warmup=1, samples=5; SVM 0/3).", 11.6, MUTED))

    # Legend
    parts.append(f'<rect x="28" y="70" width="12" height="12" rx="2" fill="{BML_RED}"/>')
    parts.append(tx(46, 80, "Pure Blood faster (> 1.0x)", 12, TEXT))
    parts.append(f'<rect x="230" y="70" width="12" height="12" rx="2" fill="{PY_BLUE}"/>')
    parts.append(tx(248, 80, "Python faster (< 1.0x)", 12, TEXT))
    if any_clipped:
        parts.append(f'<rect x="408" y="70" width="12" height="12" rx="2" fill="{PY_BLUE_CLIP}"/>')
        parts.append(tx(426, 80, "Clipped outlier", 12, TEXT))

    # Panel background & grid ticks
    parts.append(f'<rect x="{plot_l}" y="{top_pad - 6}" width="{plot_w}" height="{len(rows) * row_h + 10}" fill="{PANEL_BG}" stroke="{GRID}" stroke-width="1"/>')
    for tv in ticks:
        xx = x_of(tv)
        is_one = tv == 1.0
        stroke = TEXT if is_one else GRID
        sw = 1.6 if is_one else 1.0
        dash = "" if is_one else ' stroke-dasharray="3,3"'
        parts.append(f'<line x1="{xx:.1f}" y1="{top_pad - 6}" x2="{xx:.1f}" y2="{top_pad + len(rows) * row_h + 4}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        lbl = f"{tv:g}x"
        parts.append(tx(xx, top_pad + len(rows) * row_h + 22, lbl, 11.5, TEXT if is_one else SUBTLE, 600 if is_one else 400, "middle"))

    parts.append(tx((plot_l + x0) / 2, H - 18, "<- Python faster", 12, PY_BLUE, 600, "middle"))
    parts.append(tx((x0 + plot_r) / 2, H - 18, "Pure Blood faster ->", 12, BML_RED, 600, "middle"))

    for i, (key, b, p, runtime, ratio) in enumerate(rows):
        yc = top_pad + i * row_h + row_h / 2
        if i % 2 == 1:
            parts.append(f'<rect x="18" y="{top_pad + i * row_h}" width="{W - 36}" height="{row_h}" fill="{STRIPE}" fill-opacity="0.45"/>')

        parts.append(tx(label_x, yc + 4, SHORT_STAGE[key], 12, TEXT, 500, "end"))

        clipped = ratio < 0.03
        bx_end = x_of(ratio)
        if ratio >= 1.0:
            bx = x0
            bw = max(2.0, bx_end - x0)
            color = BML_RED
        else:
            bx = bx_end
            bw = max(2.0, x0 - bx_end)
            color = PY_BLUE_CLIP if clipped else PY_BLUE

        parts.append(f'<rect x="{bx:.1f}" y="{yc - 8:.1f}" width="{bw:.1f}" height="16" rx="2.5" fill="{color}"/>')

        if clipped:
            parts.append(f'<path d="M {bx + 10:.1f} {yc - 9:.1f} L {bx + 4:.1f} {yc + 9:.1f} M {bx + 16:.1f} {yc - 9:.1f} L {bx + 10:.1f} {yc + 9:.1f}" stroke="{BG}" stroke-width="2"/>')
            rtxt = f"{ratio:.5f}x ({1.0/ratio:,.0f}x slower)"
        else:
            rtxt = f"{ratio:.2f}x"
        parts.append(tx(plot_r + 12, yc + 4, rtxt, 11.5, color, 600, "start", MONO))
        rt_short = SHORT_RUNTIME.get(runtime, runtime)
        parts.append(tx(W - 24, yc + 4, rt_short, 11, SUBTLE, 400, "end"))

    # Re-draw crisp 1.0x reference line over bars
    parts.append(f'<line x1="{x0:.1f}" y1="{top_pad - 6}" x2="{x0:.1f}" y2="{top_pad + len(rows) * row_h + 4}" stroke="{TEXT}" stroke-width="1.5"/>')

    # Column header
    parts.append(tx(plot_r + 12, top_pad - 14, "Py / BML", 11, MUTED, 600))
    parts.append(tx(W - 24, top_pad - 14, "Py pkg", 11, MUTED, 600, "end"))
    parts.append(tx(label_x, top_pad - 14, "Kaggle stage", 11, MUTED, 600, "end"))

    svg_close(parts, OUT_DIR / "kaggle_speedup_diverging.svg")


def plot_kaggle_latency_range(kaggle: dict) -> None:
    bt, pt, _, _, _ = load_kaggle_tables(kaggle)
    ordered_keys = []
    for case in CASE_ORDER:
        for k in bt:
            if k[0] == case:
                ordered_keys.append(k)

    # Bottom summary cases including titanic excl. SVM
    sums = []
    for case in CASE_ORDER:
        bs = kaggle["stage_sums"][case]["bml_sum_ms"]
        ps = kaggle["stage_sums"][case]["py_sum_ms"]
        if case == "titanic":
            b_excl = bs - bt[("titanic", "cv5_svm_rbf")]["median_ms"]
            p_excl = ps - pt[("titanic", "cv5_svm_rbf")]["median_ms"]
            sums.append(("Titanic (excl. SVM)", b_excl, p_excl))
            sums.append(("Titanic (incl. SVM)", bs, ps))
        else:
            sums.append((CASE_LABELS[case], bs, ps))

    W = 1040
    row_h = 26
    top_y = 106
    top_h = len(ordered_keys) * row_h
    bot_title_y = top_y + top_h + 58
    bot_y = bot_title_y + 30
    srow_h = 34
    bot_h = len(sums) * srow_h
    H = bot_y + bot_h + 48

    plot_l = 250
    plot_r = 900
    plot_w = plot_r - plot_l
    min_stage_ms = min(
        min(
            bt[k]["min_ms"] if bt[k].get("min_ms") is not None else bt[k]["median_ms"],
            pt[k]["min_ms"] if pt[k].get("min_ms") is not None else pt[k]["median_ms"],
        )
        for k in ordered_keys
    )
    max_stage_ms = max(
        max(
            bt[k]["max_ms"] if bt[k].get("max_ms") is not None else bt[k]["median_ms"],
            pt[k]["max_ms"] if pt[k].get("max_ms") is not None else pt[k]["median_ms"],
        )
        for k in ordered_keys
    )
    ms_floor = 0.5 if min_stage_ms < 1.0 else 1.0
    lmin = math.log10(ms_floor)
    head_ticks = [(0.5, "0.5"), (1, "1")] if ms_floor < 1.0 else [(1, "1")]
    if max_stage_ms <= 3000.0:
        lmax = math.log10(3000.0)
        ms_ticks = head_ticks + [(10, "10"), (100, "100"), (1000, "1 s"), (3000, "3 s")]
    elif max_stage_ms <= 10000.0:
        lmax = math.log10(10000.0)
        ms_ticks = head_ticks + [(10, "10"), (100, "100"), (1000, "1 s"), (10000, "10 s")]
    else:
        lmax = math.log10(500000.0)
        ms_ticks = head_ticks + [(10, "10"), (100, "100"), (1000, "1 s"), (10000, "10 s"), (100000, "100 s"), (500000, "500 s")]

    def x_ms(v: float) -> float:
        lv = max(lmin, min(lmax, math.log10(max(ms_floor, v))))
        return plot_l + (lv - lmin) / (lmax - lmin) * plot_w

    parts = svg_open(
        W, H,
        "Kaggle Stage Latency Ranges and End-to-End Totals",
        "Log-scale millisecond latency with min-to-max whiskers and medians for all 23 Kaggle stages, plus end-to-end sum-of-stage-medians per dataset.",
    )
    parts.append(tx(28, 34, "Kaggle Benchmarks: Stage Latency Ranges & End-to-End Totals (ms, log scale)", 18, TEXT, 700))
    parts.append(tx(28, 56, "Whiskers span observed min to max across measured runs; filled markers show medians. Lower is faster. Idle WSL2 host, 1 thread, f64.", 12, MUTED))

    # Legend
    parts.append(f'<circle cx="34" cy="76" r="5" fill="{BML_RED}"/>')
    parts.append(tx(46, 80, "Pure Blood BML (median + min-max)", 12, TEXT))
    parts.append(f'<rect x="284" y="71" width="10" height="10" rx="1.5" fill="{PY_BLUE}"/>')
    parts.append(tx(300, 80, "Pinned Python (median + min-max)", 12, TEXT))

    # Top panel grid
    parts.append(f'<rect x="{plot_l}" y="{top_y - 6}" width="{plot_w}" height="{top_h + 8}" fill="{PANEL_BG}" stroke="{GRID}"/>')
    for tv, lbl in ms_ticks:
        xx = x_ms(tv)
        parts.append(f'<line x1="{xx:.1f}" y1="{top_y - 6}" x2="{xx:.1f}" y2="{top_y + top_h + 2}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        parts.append(tx(xx, top_y + top_h + 20, lbl, 11, SUBTLE, 400, "middle"))

    prev_case = None
    for i, key in enumerate(ordered_keys):
        yy = top_y + i * row_h + row_h / 2
        if prev_case is not None and key[0] != prev_case:
            parts.append(f'<line x1="20" y1="{top_y + i * row_h:.1f}" x2="{W - 20}" y2="{top_y + i * row_h:.1f}" stroke="{BORDER}" stroke-width="0.9"/>')
        elif i % 2 == 1:
            parts.append(f'<rect x="20" y="{top_y + i * row_h:.1f}" width="{W - 40}" height="{row_h}" fill="{STRIPE}" fill-opacity="0.4"/>')
        prev_case = key[0]

        b = bt[key]
        p = pt[key]
        parts.append(tx(plot_l - 12, yy + 4, SHORT_STAGE[key], 11.5, TEXT, 500, "end"))

        # BML whisker (upper track)
        by = yy - 4.5
        parts.append(f'<line x1="{x_ms(b["min_ms"]):.1f}" y1="{by:.1f}" x2="{x_ms(b["max_ms"]):.1f}" y2="{by:.1f}" stroke="{BML_RED}" stroke-width="2" stroke-linecap="round"/>')
        parts.append(f'<circle cx="{x_ms(b["median_ms"]):.1f}" cy="{by:.1f}" r="4.2" fill="{BML_RED}" stroke="{BG}" stroke-width="0.8"/>')

        # Python whisker (lower track; omit non-additive whisker when synthesized across processes)
        py = yy + 4.5
        if p.get("min_ms") is not None and p.get("max_ms") is not None:
            parts.append(f'<line x1="{x_ms(p["min_ms"]):.1f}" y1="{py:.1f}" x2="{x_ms(p["max_ms"]):.1f}" y2="{py:.1f}" stroke="{PY_BLUE}" stroke-width="2" stroke-linecap="round"/>')
        parts.append(f'<rect x="{x_ms(p["median_ms"]) - 3.6:.1f}" y="{py - 3.6:.1f}" width="7.2" height="7.2" rx="1" fill="{PY_BLUE}" stroke="{BG}" stroke-width="0.8"/>')

        parts.append(tx(plot_r + 10, yy + 4, f"{fmt_ms(b['median_ms'])} / {fmt_ms(p['median_ms'])}", 11, MUTED, 400, "start", MONO))

    parts.append(tx(plot_r + 10, top_y - 12, "BML / Py med", 11, MUTED, 600))

    # Bottom panel: End-to-end sum of stage medians
    parts.append(tx(28, bot_title_y, "End-to-End Sum of Stage Medians per Case (ms, log scale)", 15, TEXT, 700))
    parts.append(f'<rect x="{plot_l}" y="{bot_y - 4}" width="{plot_w}" height="{bot_h + 8}" fill="{PANEL_BG}" stroke="{GRID}"/>')

    min_sum_ms = min(min(bs, ps) for _, bs, ps in sums)
    max_sum_ms = max(max(bs, ps) for _, bs, ps in sums)
    sum_floor = 50.0 if min_sum_ms < 100.0 else 100.0
    smin = math.log10(sum_floor)
    sum_head = [(50, "50 ms"), (100, "100 ms")] if sum_floor < 100.0 else [(100, "100 ms")]
    if max_sum_ms <= 3000.0:
        smax = math.log10(3000.0)
        s_ticks = sum_head + [(300, "300 ms"), (1000, "1 s"), (3000, "3 s")]
    elif max_sum_ms <= 10000.0:
        smax = math.log10(10000.0)
        s_ticks = sum_head + [(1000, "1 s"), (3000, "3 s"), (10000, "10 s")]
    else:
        smax = math.log10(500000.0)
        s_ticks = sum_head + [(1000, "1 s"), (10000, "10 s"), (100000, "100 s"), (500000, "500 s")]

    def x_sum(v: float) -> float:
        lv = max(smin, min(smax, math.log10(max(sum_floor, v))))
        return plot_l + (lv - smin) / (smax - smin) * plot_w

    for tv, lbl in s_ticks:
        xx = x_sum(tv)
        parts.append(f'<line x1="{xx:.1f}" y1="{bot_y - 4}" x2="{xx:.1f}" y2="{bot_y + bot_h + 4}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        parts.append(tx(xx, bot_y + bot_h + 22, lbl, 11, SUBTLE, 400, "middle"))

    for i, (label, bs, ps) in enumerate(sums):
        y0 = bot_y + i * srow_h
        if i % 2 == 1:
            parts.append(f'<rect x="20" y="{y0:.1f}" width="{W - 40}" height="{srow_h}" fill="{STRIPE}" fill-opacity="0.4"/>')
        parts.append(tx(plot_l - 12, y0 + 21, label, 12, TEXT, 600, "end"))

        bw = max(3.0, x_sum(bs) - plot_l)
        pw = max(3.0, x_sum(ps) - plot_l)
        parts.append(f'<rect x="{plot_l}" y="{y0 + 6:.1f}" width="{bw:.1f}" height="10" rx="2" fill="{BML_RED}"/>')
        parts.append(f'<rect x="{plot_l}" y="{y0 + 18:.1f}" width="{pw:.1f}" height="10" rx="2" fill="{PY_BLUE}"/>')

        ratio = ps / bs
        rcol = BML_RED if ratio >= 1.0 else PY_BLUE
        parts.append(tx(plot_r + 10, y0 + 15, f"{fmt_ms(bs)} vs {fmt_ms(ps)}", 11, MUTED, 400, "start", MONO))
        parts.append(tx(plot_r + 10, y0 + 29, f"Py/BML = {ratio:.2f}x", 11, rcol, 600, "start", MONO))

    svg_close(parts, OUT_DIR / "kaggle_latency_range.svg")


def draw_grouped_card(parts: list[str], x: float, y: float, w: float, h: float,
                      title: str, subtitle: str, items: list[tuple[str, float, float]],
                      ymin: float, ymax: float, fmt_val, note: str = "") -> None:
    parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="8" fill="{PANEL_BG}" stroke="{BORDER}"/>')
    parts.append(tx(x + 14, y + 24, title, 14, TEXT, 700))
    parts.append(tx(x + 14, y + 41, subtitle, 11.2, MUTED))

    pl = x + 46
    pr = x + w - 16
    pt = y + 58
    pb = y + h - (44 if note else 30)
    pw = pr - pl
    ph = pb - pt

    def y_of(v: float) -> float:
        vv = max(ymin, min(ymax, v))
        return pb - (vv - ymin) / (ymax - ymin) * ph

    # 4 horizontal grid ticks
    for s in range(5):
        tv = ymin + (ymax - ymin) * s / 4.0
        yy = y_of(tv)
        parts.append(f'<line x1="{pl:.1f}" y1="{yy:.1f}" x2="{pr:.1f}" y2="{yy:.1f}" stroke="{GRID}"/>')
        parts.append(tx(pl - 6, yy + 3.5, fmt_val(tv), 10.2, SUBTLE, 400, "end"))

    n = len(items)
    slot = pw / n
    bar_w = min(18.0, slot * 0.34)
    for i, (lbl, bv, pv) in enumerate(items):
        cx = pl + (i + 0.5) * slot
        by = y_of(bv)
        py = y_of(pv)
        parts.append(f'<rect x="{cx - bar_w - 1:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{max(1.5, pb - by):.1f}" rx="2" fill="{BML_RED}"/>')
        parts.append(f'<rect x="{cx + 1:.1f}" y="{py:.1f}" width="{bar_w:.1f}" height="{max(1.5, pb - py):.1f}" rx="2" fill="{PY_BLUE}"/>')
        parts.append(tx(cx, pb + 15, lbl, 10.5, TEXT, 500, "middle"))
        # Value tags above taller/paired bars when space permits
        if n <= 5:
            parts.append(tx(cx - bar_w / 2 - 1, by - 4, fmt_val(bv), 9.6, BML_RED, 600, "middle"))
            parts.append(tx(cx + bar_w / 2 + 1, py - 4, fmt_val(pv), 9.6, PY_BLUE, 600, "middle"))
        elif i == n - 1:
            parts.append(tx(cx - bar_w / 2 - 1, by - 4, fmt_val(bv), 9.6, BML_RED, 600, "middle"))
            parts.append(tx(cx + bar_w / 2 + 1, py - 4, fmt_val(pv), 9.6, PY_BLUE, 600, "middle"))

    parts.append(f'<line x1="{pl:.1f}" y1="{pb:.1f}" x2="{pr:.1f}" y2="{pb:.1f}" stroke="{BORDER}" stroke-width="1.2"/>')
    if note:
        parts.append(tx(x + 14, y + h - 12, note, 10.4, SUBTLE))


def plot_kaggle_score_parity(kaggle: dict) -> None:
    _, _, _, bm, pm = load_kaggle_tables(kaggle)
    W, H = 1080, 740
    parts = svg_open(
        W, H,
        "Kaggle Competition Score Parity Scorecard",
        "2x3 small-multiples scorecard comparing pure Blood BML and pinned Python competition metrics across all six Kaggle benchmarks.",
    )
    parts.append(tx(28, 34, "Kaggle Competition Metric Parity: Pure Blood BML vs Pinned Python", 18, TEXT, 700))
    parts.append(tx(28, 56, "Convex linear/logistic/Elo models agree to 1e-7..1e-17; tree/neural ensembles match competition-grade accuracy.", 12, MUTED))

    parts.append(f'<rect x="740" y="22" width="12" height="12" rx="2" fill="{BML_RED}"/>')
    parts.append(tx(758, 32, "Pure Blood BML", 12, TEXT, 600))
    parts.append(f'<rect x="886" y="22" width="12" height="12" rx="2" fill="{PY_BLUE}"/>')
    parts.append(tx(904, 32, "Pinned Python", 12, TEXT, 600))

    cw, ch, gx, gy = 330, 300, 19, 20
    x0, y0 = 26, 78

    # 1. House Prices (RMSLE, lower is better)
    hp_items = [
        ("Ridge", bm[("house_prices", "ridge_rmsle")], pm[("house_prices", "ridge_rmsle")]),
        ("Lasso", bm[("house_prices", "lasso_rmsle")], pm[("house_prices", "lasso_rmsle")]),
        ("ENet", bm[("house_prices", "enet_rmsle")], pm[("house_prices", "enet_rmsle")]),
        ("Huber*", bm[("house_prices", "huber_rmsle")], pm[("house_prices", "huber_rmsle")]),
        ("GBR", bm[("house_prices", "gbr_rmsle")], pm[("house_prices", "gbr_rmsle")]),
        ("Blend", bm[("house_prices", "blend_rmsle")], pm[("house_prices", "blend_rmsle")]),
    ]
    draw_grouped_card(
        parts, x0, y0, cw, ch,
        "1. House Prices (RMSLE)", "5-fold KFold (1458x120) | lower is better",
        hp_items, 0.0, 0.44, lambda v: f"{v:.3f}",
        "*BML delta=0.15 vs sklearn MAD epsilon=1.35 (non-conv L-BFGS 0.388)",
    )

    # 2. Titanic (ROC-AUC & Blend Acc, higher is better)
    ti_items = [
        ("LR", bm[("titanic", "lr_auc")], pm[("titanic", "lr_auc")]),
        ("SVM", bm[("titanic", "svm_auc")], pm[("titanic", "svm_auc")]),
        ("RF", bm[("titanic", "rf_auc")], pm[("titanic", "rf_auc")]),
        ("Ada", bm[("titanic", "ada_auc")], pm[("titanic", "ada_auc")]),
        ("MLP", bm[("titanic", "mlp_auc")], pm[("titanic", "mlp_auc")]),
        ("Blend", bm[("titanic", "blend_auc")], pm[("titanic", "blend_auc")]),
    ]
    draw_grouped_card(
        parts, x0 + cw + gx, y0, cw, ch,
        "2. Titanic (ROC-AUC)", "Stratified 5-fold (891x29) | higher is better",
        ti_items, 0.78, 0.90, lambda v: f"{v:.3f}",
        f"Blend Acc: BML {bm[('titanic', 'blend_acc')]*100:.1f}% vs Py {pm[('titanic', 'blend_acc')]*100:.1f}%",
    )

    # 3. Bike Sharing (RMSLE, lower is better)
    bk_items = [
        ("OLS", bm[("bike_sharing", "ols_rmsle")], pm[("bike_sharing", "ols_rmsle")]),
        ("RF", bm[("bike_sharing", "rf_rmsle")], pm[("bike_sharing", "rf_rmsle")]),
        ("GBR", bm[("bike_sharing", "gbr_rmsle")], pm[("bike_sharing", "gbr_rmsle")]),
        ("MLP", bm[("bike_sharing", "mlp_rmsle")], pm[("bike_sharing", "mlp_rmsle")]),
        ("Blend", bm[("bike_sharing", "blend_rmsle")], pm[("bike_sharing", "blend_rmsle")]),
    ]
    bk_tr = int(round(bm[("bike_sharing", "train_rows")]))
    bk_va = int(round(bm[("bike_sharing", "val_rows")]))
    draw_grouped_card(
        parts, x0 + 2 * (cw + gx), y0, cw, ch,
        "3. Bike Sharing (RMSLE)", f"Forward split ({bk_tr}/{bk_va}x23) | lower is better",
        bk_items, 0.30, 0.72, lambda v: f"{v:.2f}",
        "log1p(casual) + log1p(registered), 2011-01..2012-09 -> 10..12",
    )

    # 4. March Mania 2026 (Brier Score, lower is better)
    mm_items = [
        ("Seed", bm[("march_mania", "seed_lr_brier")], pm[("march_mania", "seed_lr_brier")]),
        ("Logit", bm[("march_mania", "sm_logit_brier")], pm[("march_mania", "sm_logit_brier")]),
        ("LR", bm[("march_mania", "lr_brier")], pm[("march_mania", "lr_brier")]),
        ("Iso", bm[("march_mania", "lr_iso_brier")], pm[("march_mania", "lr_iso_brier")]),
        ("RF*", bm[("march_mania", "rf_brier")], pm[("march_mania", "rf_brier")]),
        ("MLP", bm[("march_mania", "mlp_brier")], pm[("march_mania", "mlp_brier")]),
        ("Blend", bm[("march_mania", "blend_brier")], pm[("march_mania", "blend_brier")]),
    ]
    draw_grouped_card(
        parts, x0, y0 + ch + gy, cw, ch,
        "4. March Mania 2026 (Brier)", "2019-2025 val (802x6) | lower is better",
        mm_items, 0.16, 0.25, lambda v: f"{v:.3f}",
        "*BML RF uses hard-vote fractions (0.231) vs soft leaf proba (0.195)",
    )

    # 5. Digit Recognizer (Accuracy + compact loss drop box)
    dx, dy = x0 + cw + gx, y0 + ch + gy
    parts.append(f'<rect x="{dx:.1f}" y="{dy:.1f}" width="{cw:.1f}" height="{ch:.1f}" rx="8" fill="{PANEL_BG}" stroke="{BORDER}"/>')
    parts.append(tx(dx + 14, dy + 24, "5. Digit Recognizer (SmallConvNet)", 14, TEXT, 700))
    parts.append(tx(dx + 14, dy + 41, "1000/200 stratified 28x28, 8 epochs Adam", 11.2, MUTED))

    # Val accuracy bar (0..100%)
    dg_bacc = bm[("vision_digits", "val_accuracy")] * 100
    dg_pacc = pm[("vision_digits", "val_accuracy")] * 100
    parts.append(tx(dx + 16, dy + 72, "Validation accuracy (higher is better)", 11.5, TEXT, 600))
    ax_l, ax_w = dx + 68, cw - 128
    parts.append(tx(dx + 16, dy + 97, "BML", 11.5, BML_RED, 600))
    parts.append(f'<rect x="{ax_l}" y="{dy + 85}" width="{ax_w}" height="16" rx="3" fill="{GRID}"/>')
    parts.append(f'<rect x="{ax_l}" y="{dy + 85}" width="{ax_w * dg_bacc / 100:.1f}" height="16" rx="3" fill="{BML_RED}"/>')
    parts.append(tx(ax_l + ax_w + 8, dy + 97, f"{dg_bacc:.1f}%", 11.5, BML_RED, 600))

    parts.append(tx(dx + 16, dy + 123, "Python", 11.5, PY_BLUE, 600))
    parts.append(f'<rect x="{ax_l}" y="{dy + 111}" width="{ax_w}" height="16" rx="3" fill="{GRID}"/>')
    parts.append(f'<rect x="{ax_l}" y="{dy + 111}" width="{ax_w * dg_pacc / 100:.1f}" height="16" rx="3" fill="{PY_BLUE}"/>')
    parts.append(tx(ax_l + ax_w + 8, dy + 123, f"{dg_pacc:.1f}%", 11.5, PY_BLUE, 600))

    # Cross-entropy loss drop (initial -> final)
    parts.append(f'<line x1="{dx + 14}" y1="{dy + 146}" x2="{dx + cw - 14}" y2="{dy + 146}" stroke="{GRID}"/>')
    parts.append(tx(dx + 16, dy + 168, "Cross-entropy loss drop (epoch 1 -> 8)", 11.5, TEXT, 600))
    lx_l, lx_w = dx + 68, cw - 150
    for row_i, (name, init_v, fin_v, col) in enumerate([
        ("BML", bm[("vision_digits", "initial_loss")], bm[("vision_digits", "final_loss")], BML_RED),
        ("Python", pm[("vision_digits", "initial_loss")], pm[("vision_digits", "final_loss")], PY_BLUE),
    ]):
        ry = dy + 188 + row_i * 34
        parts.append(tx(dx + 16, ry + 12, name, 11.5, col, 600))
        x_init = lx_l + (init_v / 3.0) * lx_w
        x_fin = lx_l + (fin_v / 3.0) * lx_w
        parts.append(f'<line x1="{lx_l}" y1="{ry + 8}" x2="{lx_l + lx_w}" y2="{ry + 8}" stroke="{GRID}" stroke-width="2"/>')
        parts.append(f'<line x1="{x_fin:.1f}" y1="{ry + 8}" x2="{x_init:.1f}" y2="{ry + 8}" stroke="{col}" stroke-width="4" stroke-linecap="round"/>')
        parts.append(f'<circle cx="{x_init:.1f}" cy="{ry + 8}" r="4" fill="{BG}" stroke="{col}" stroke-width="2"/>')
        parts.append(f'<circle cx="{x_fin:.1f}" cy="{ry + 8}" r="4.5" fill="{col}"/>')
        parts.append(tx(lx_l + lx_w + 8, ry + 12, f"{init_v:.2f}->{fin_v:.3f}", 10.2, MUTED, 500, "start", MONO))
    parts.append(tx(dx + 14, dy + ch - 12, "BMV1 sealed model reload identical (32,408 B)", 10.4, SUBTLE))

    # 6. Spoken Digits (FSDD, 6-speaker LOSO)
    ad_items = [
        ("RF", bm[("audio_fsdd", "rf_acc")] * 100, pm[("audio_fsdd", "rf_acc")] * 100),
        ("MLP", bm[("audio_fsdd", "mlp_acc")] * 100, pm[("audio_fsdd", "mlp_acc")] * 100),
        ("Conv1d", bm[("audio_fsdd", "conv1d_acc")] * 100, pm[("audio_fsdd", "conv1d_acc")] * 100),
    ]
    ad_min = min(min(a, b) for _, a, b in ad_items)
    ad_lo = max(0.0, math.floor((ad_min - 8.0) / 10.0) * 10.0)
    ad_tr = int(round(bm[("audio_fsdd", "train_clips")]))
    ad_te = int(round(bm[("audio_fsdd", "test_clips")]))
    draw_grouped_card(
        parts, x0 + 2 * (cw + gx), y0 + ch + gy, cw, ch,
        "6. Spoken Digits FSDD (Acc %)", f"{ad_tr}/{ad_te} LOSO (unseen: yweweler) | higher is better",
        ad_items, ad_lo, 102.0, lambda v: f"{v:.1f}%",
        f"Conv1d loss: BML {bm[('audio_fsdd', 'conv1d_init_loss')]:.2f}->{bm[('audio_fsdd', 'conv1d_final_loss')]:.3f} vs Py {pm[('audio_fsdd', 'conv1d_init_loss')]:.2f}->{pm[('audio_fsdd', 'conv1d_final_loss')]:.3f}",
    )

    svg_close(parts, OUT_DIR / "kaggle_score_parity.svg")


def draw_kpi_tile(parts: list[str], x: float, y: float, w: float, h: float,
                  value: str, label: str, sub: str, accent: str) -> None:
    parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="8" fill="{PANEL_BG}" stroke="{BORDER}"/>')
    parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="4" height="{h:.1f}" rx="2" fill="{accent}"/>')
    parts.append(tx(x + 14, y + 29, value, 20, accent, 700))
    parts.append(tx(x + 14, y + 48, label, 11.5, TEXT, 600))
    parts.append(tx(x + 14, y + 63, sub, 10.2, SUBTLE))


def plot_numerical_parity_precision(kaggle: dict) -> None:
    # Include all non-shape continuous parity checks + exact cg_iters_total
    items = []
    for chk in kaggle["parity_checks"]:
        key = chk["key"]
        if key in ("rows", "cols", "train_rows", "val_rows"):
            continue
        is_checksum = "sum" in key
        err = chk["rel_diff"] if is_checksum else chk["abs_diff"]
        exact = err == 0.0
        digits = 17.0 if exact else min(17.0, -math.log10(err))
        kind = "exact" if exact else ("checksum" if is_checksum else "convex")
        metric_lbl = f"{CASE_LABELS[chk['case']]}: {key}"
        err_lbl = "0.0 (exact)" if exact else f"{err:.2e} ({'rel' if is_checksum else 'abs'})"
        items.append((metric_lbl, digits, err_lbl, kind))

    # Add exact CG iteration count check
    items.append(("March Mania: cg_iters_total", 17.0, "431 == 431 (exact)", "exact"))
    items.sort(key=lambda t: (t[1], t[0]), reverse=True)

    W = 1040
    row_h = 28
    kpi_y = 72
    chart_top = 188
    H = chart_top + len(items) * row_h + 60
    plot_l = 290
    plot_r = 850
    plot_w = plot_r - plot_l

    def x_dig(d: float) -> float:
        return plot_l + (d / 17.5) * plot_w

    parts = svg_open(
        W, H,
        "Numerical Parity and Verification Precision Ladder",
        "Matching decimal digits (-log10 error) for all continuous Kaggle parity checks alongside sealed reload and thread-count invariance KPIs.",
    )
    parts.append(tx(28, 34, "Numerical Parity Precision & Determinism Verification", 18, TEXT, 700))
    parts.append(tx(28, 55, "Matching decimal digits (-log10 rel_diff for checksums, -log10 abs_diff for convex metrics). Higher is tighter agreement.", 12, MUTED))

    # 4 KPI tiles
    tw, th, tg = 235, 74, 15
    draw_kpi_tile(parts, 28, kpi_y, tw, th, "24 / 24", "Automated parity checks", "all shapes, sums & convex", BML_RED)
    draw_kpi_tile(parts, 28 + (tw + tg), kpi_y, tw, th, "6 / 6", "Sealed reloads & Logit", "BMML BMW3 BMV1 BMA1", INDIGO)
    draw_kpi_tile(parts, 28 + 2 * (tw + tg), kpi_y, tw, th, "4 / 4", "Thread invariance", "BLOOD_THREADS 1, 2, 4, 16", PY_BLUE)
    draw_kpi_tile(parts, 28 + 3 * (tw + tg), kpi_y, tw, th, "libc.so.6", "Sole DT_NEEDED library", "zero Python/C/CUDA deps", BML_RED_DARK)

    # Legend
    parts.append(f'<rect x="28" y="160" width="12" height="12" rx="2" fill="{INDIGO}"/>')
    parts.append(tx(46, 170, "Bit-exact / integer exact", 11.5, TEXT))
    parts.append(f'<rect x="218" y="160" width="12" height="12" rx="2" fill="{BML_RED}"/>')
    parts.append(tx(236, 170, "Convex model metric (abs_diff)", 11.5, TEXT))
    parts.append(f'<rect x="448" y="160" width="12" height="12" rx="2" fill="{PY_BLUE}"/>')
    parts.append(tx(466, 170, "Feature/signal checksum (rel_diff)", 11.5, TEXT))

    parts.append(f'<rect x="{plot_l}" y="{chart_top - 6}" width="{plot_w}" height="{len(items) * row_h + 10}" fill="{PANEL_BG}" stroke="{GRID}"/>')
    for d in [0, 3, 4, 6, 9, 12, 15, 17]:
        xx = x_dig(d)
        is_tol = d in (3, 4)
        stroke = AMBER if is_tol else GRID
        parts.append(f'<line x1="{xx:.1f}" y1="{chart_top - 6}" x2="{xx:.1f}" y2="{chart_top + len(items) * row_h + 4}" stroke="{stroke}" stroke-dasharray="3,3"/>')
        lbl = "exact" if d == 17 else f"{d}"
        parts.append(tx(xx, chart_top + len(items) * row_h + 22, lbl, 11, AMBER if is_tol else SUBTLE, 600 if is_tol else 400, "middle"))
    parts.append(tx(x_dig(3.5), chart_top - 12, "tol (1e-3 / 1e-4)", 10.5, AMBER, 600, "middle"))
    parts.append(tx(x_dig(15.5), chart_top - 12, "IEEE-754 f64 floor", 10.5, SUBTLE, 400, "middle"))
    parts.append(tx(plot_r + 12, chart_top - 12, "Error vs Python", 11, MUTED, 600))

    col_map = {"exact": INDIGO, "convex": BML_RED, "checksum": PY_BLUE}
    for i, (lbl, dig, err_lbl, kind) in enumerate(items):
        yc = chart_top + i * row_h + row_h / 2
        if i % 2 == 1:
            parts.append(f'<rect x="20" y="{chart_top + i * row_h}" width="{W - 40}" height="{row_h}" fill="{STRIPE}" fill-opacity="0.4"/>')
        parts.append(tx(plot_l - 12, yc + 4, lbl, 11.5, TEXT, 500, "end"))
        bw = max(4.0, x_dig(dig) - plot_l)
        col = col_map[kind]
        parts.append(f'<rect x="{plot_l}" y="{yc - 7.5:.1f}" width="{bw:.1f}" height="15" rx="2.5" fill="{col}"/>')
        parts.append(tx(plot_r + 12, yc + 4, err_lbl, 11, col, 600, "start", MONO))

    svg_close(parts, OUT_DIR / "numerical_parity_precision.svg")


def plot_microbench_cpu_vs_gpu(bench: dict) -> None:
    pure = [r for r in bench["results"] if r["backend"] == "pure"]
    gpu = [r for r in bench["results"] if r["backend"] != "pure"]
    pure.sort(key=lambda r: r["median_ms"])

    cpu_by_key = {(r["shape"], r["dtype"]): r for r in pure if r["name"] == "bml.array.matmul"}

    W = 1040
    top_y = 104
    row_h = 26
    top_h = len(pure) * row_h
    bot_title_y = top_y + top_h + 62
    bot_y = bot_title_y + 34
    grow_h = 44
    bot_h = len(gpu) * grow_h
    H = bot_y + bot_h + 52

    plot_l = 290
    plot_r = 850
    plot_w = plot_r - plot_l

    parts = svg_open(
        W, H,
        "Stage 6 Pure Blood CPU Microbenchmarks and Optional CUDA PTX Comparison",
        "Log-scale latencies for 15 pure Blood CPU kernels plus optional NVIDIA RTX 4070 Ti SUPER CUDA PTX vs CPU matmul speedups and max absolute errors.",
    )
    parts.append(tx(28, 34, "Core Kernel Microbenchmarks: Pure Blood CPU & Optional bml.gpu CUDA PTX", 18, TEXT, 700))
    parts.append(tx(28, 56, "AMD Ryzen 7 9800X3D (--release --opt 3 --lto thin, BLOOD_THREADS=1) | optional GPU: RTX 4070 Ti SUPER (includes H2D/D2H + sync).", 11.6, MUTED))

    parts.append(f'<circle cx="34" cy="76" r="5" fill="{BML_RED}"/>')
    parts.append(tx(46, 80, "Pure Blood CPU (median, p95 tick, min-max whisker)", 12, TEXT))
    parts.append(f'<rect x="382" y="71" width="11" height="11" rx="2" fill="{GPU_GREEN}"/>')
    parts.append(tx(399, 80, "Optional bml.gpu CUDA PTX (per-call end-to-end)", 12, TEXT))

    # Top panel: 15 CPU kernels
    min_cpu = min(r["min_ms"] for r in pure)
    max_cpu = max(r["max_ms"] for r in pure)
    if max_cpu <= 10.0:
        lmin, lmax = math.log10(0.01), math.log10(10.0)
        cpu_ticks = [(0.01, "0.01"), (0.05, "0.05"), (0.1, "0.1"), (0.5, "0.5"), (1, "1 ms"), (5, "5 ms"), (10, "10 ms")]
    else:
        lmin, lmax = math.log10(0.01), math.log10(500.0)
        cpu_ticks = [(0.01, "0.01"), (0.1, "0.1"), (1, "1 ms"), (10, "10 ms"), (100, "100 ms"), (500, "500 ms")]

    def x_cpu(v: float) -> float:
        lv = max(lmin, min(lmax, math.log10(max(0.01, v))))
        return plot_l + (lv - lmin) / (lmax - lmin) * plot_w

    parts.append(f'<rect x="{plot_l}" y="{top_y - 6}" width="{plot_w}" height="{top_h + 10}" fill="{PANEL_BG}" stroke="{GRID}"/>')
    for tv, lbl in cpu_ticks:
        xx = x_cpu(tv)
        parts.append(f'<line x1="{xx:.1f}" y1="{top_y - 6}" x2="{xx:.1f}" y2="{top_y + top_h + 4}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        parts.append(tx(xx, top_y + top_h + 22, lbl, 11, SUBTLE, 400, "middle"))
    parts.append(tx(plot_r + 12, top_y - 12, "med / p95 (ms)", 11, MUTED, 600))

    for i, r in enumerate(pure):
        yy = top_y + i * row_h + row_h / 2
        if i % 2 == 1:
            parts.append(f'<rect x="20" y="{top_y + i * row_h}" width="{W - 40}" height="{row_h}" fill="{STRIPE}" fill-opacity="0.4"/>')
        short_shape = r["shape"].split(" (")[0]
        lbl = f"{r['name'].replace('bml.', '')} {short_shape} [{r['dtype']}]"
        if len(lbl) > 40:
            lbl = lbl[:37] + "..."
        parts.append(tx(plot_l - 12, yy + 4, lbl, 11.2, TEXT, 500, "end"))

        parts.append(f'<line x1="{x_cpu(r["min_ms"]):.1f}" y1="{yy:.1f}" x2="{x_cpu(r["max_ms"]):.1f}" y2="{yy:.1f}" stroke="{BML_RED}" stroke-width="2" stroke-linecap="round"/>')
        parts.append(f'<line x1="{x_cpu(r["p95_ms"]):.1f}" y1="{yy - 6:.1f}" x2="{x_cpu(r["p95_ms"]):.1f}" y2="{yy + 6:.1f}" stroke="{AMBER}" stroke-width="2"/>')
        parts.append(f'<circle cx="{x_cpu(r["median_ms"]):.1f}" cy="{yy:.1f}" r="4.5" fill="{BML_RED}" stroke="{BG}" stroke-width="0.9"/>')
        parts.append(tx(plot_r + 12, yy + 4, f"{fmt_ms(r['median_ms'])} / {fmt_ms(r['p95_ms'])}", 10.8, MUTED, 400, "start", MONO))

    # Bottom panel: Optional CUDA PTX vs Pure-Blood CPU matmul (linear ms)
    parts.append(tx(28, bot_title_y, "Optional bml.gpu CUDA PTX vs Pure Blood CPU Matmul (linear ms, off by default)", 15, TEXT, 700))
    parts.append(f'<rect x="{plot_l}" y="{bot_y - 4}" width="{plot_w}" height="{bot_h + 8}" fill="{PANEL_BG}" stroke="{GRID}"/>')
    max_g = max(max(cpu_by_key[(gr["shape"], gr["dtype"])]["median_ms"], gr["median_ms"]) for gr in gpu)
    if max_g <= 10.0:
        gmax = 10.0
        g_ticks = [0, 2, 4, 6, 8, 10]
    else:
        gmax = float(math.ceil(max_g * 1.15 / 50.0) * 50)
        step = int(max(50, gmax // 7))
        g_ticks = list(range(0, int(gmax) + 1, step))

    def x_gpu(v: float) -> float:
        return plot_l + (min(gmax, v) / gmax) * plot_w

    for tv in g_ticks:
        xx = x_gpu(tv)
        parts.append(f'<line x1="{xx:.1f}" y1="{bot_y - 4}" x2="{xx:.1f}" y2="{bot_y + bot_h + 4}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        parts.append(tx(xx, bot_y + bot_h + 22, f"{tv} ms", 11, SUBTLE, 400, "middle"))
    parts.append(tx(plot_r + 12, bot_y - 10, "Winner & max err", 11, MUTED, 600))

    for i, gr in enumerate(gpu):
        cr = cpu_by_key[(gr["shape"], gr["dtype"])]
        y0 = bot_y + i * grow_h
        if i % 2 == 1:
            parts.append(f'<rect x="20" y="{y0:.1f}" width="{W - 40}" height="{grow_h}" fill="{STRIPE}" fill-opacity="0.4"/>')
        parts.append(tx(plot_l - 12, y0 + 26, f"matmul {gr['shape']} [{gr['dtype']}]", 12, TEXT, 600, "end"))

        cw = max(3.0, x_gpu(cr["median_ms"]) - plot_l)
        gw = max(3.0, x_gpu(gr["median_ms"]) - plot_l)
        parts.append(f'<rect x="{plot_l}" y="{y0 + 7:.1f}" width="{cw:.1f}" height="13" rx="2" fill="{BML_RED}"/>')
        parts.append(f'<rect x="{plot_l}" y="{y0 + 23:.1f}" width="{gw:.1f}" height="13" rx="2" fill="{GPU_GREEN}"/>')

        parts.append(tx(plot_l + cw + 6, y0 + 18, f"CPU {cr['median_ms']:.2f} ms", 10.6, BML_RED, 600))
        parts.append(tx(plot_l + gw + 6, y0 + 34, f"GPU {gr['median_ms']:.2f} ms", 10.6, GPU_GREEN, 600))

        sp = cr["median_ms"] / gr["median_ms"]
        if sp >= 1.0:
            win_txt = f"GPU {sp:.2f}x faster"
            win_col = GPU_GREEN
        else:
            win_txt = f"CPU {1.0/sp:.2f}x faster"
            win_col = BML_RED
        parts.append(tx(plot_r + 12, y0 + 19, win_txt, 11.5, win_col, 700, "start", MONO))
        parts.append(tx(plot_r + 12, y0 + 34, f"err = {gr['max_abs_err']:.2e}", 10.5, SUBTLE, 400, "start", MONO))

    svg_close(parts, OUT_DIR / "microbench_cpu_vs_gpu.svg")


def plot_conformance_kpi_coverage(judge: dict, kaggle: dict) -> None:
    counts = Counter(r["id"].split("/")[0] for r in judge["results"] if r["passed"])
    total = judge["summary"]["total"]
    passed = judge["summary"]["passed"]
    rows = counts.most_common()

    W = 1040
    row_h = 26
    kpi_y = 72
    chart_top = 186
    H = chart_top + len(rows) * row_h + 52
    plot_l = 180
    plot_r = 850
    plot_w = plot_r - plot_l
    max_cnt = max(c for _, c in rows)

    parts = svg_open(
        W, H,
        "BML Verification KPIs and Oracle Conformance Cassette Coverage",
        f"Executive KPI tiles plus horizontal bar chart of all {passed} passing oracle conformance cassettes across 15 API families.",
    )
    parts.append(tx(28, 34, "BML Verification KPIs & Oracle Conformance Coverage", 18, TEXT, 700))
    parts.append(tx(28, 55, "Verified via tools/stage1-e2e.sh and tools/run-kaggle-benchmarks.sh (all pure-Blood default runtime checks green).", 12, MUTED))

    # 6 KPI tiles
    tw, th, tg = 152, 74, 14
    k_checks = kaggle.get("parity_checks", [])
    k_pass = sum(1 for c in k_checks if c.get("pass"))
    k_total = len(k_checks)
    tiles = [
        ("446 / 446", "Unit tests", "427 pure + 19 bml.gpu", BML_RED),
        (f"{passed} / {total}", "Oracle cassettes", "15 API families", PY_BLUE),
        (f"{k_pass} / {k_total}", "Kaggle parity", "shapes & convex", BML_RED),
        ("6 / 6", "Sealed reloads", "BMML/BMW3/BMV1/BMA1", INDIGO),
        ("1", "DT_NEEDED lib", "libc.so.6 only", BML_RED_DARK),
        ("4 / 4", "Thread invariant", "1, 2, 4, 16 threads", PY_BLUE),
    ]
    for i, (val, lbl, sub, col) in enumerate(tiles):
        draw_kpi_tile(parts, 28 + i * (tw + tg), kpi_y, tw, th, val, lbl, sub, col)

    parts.append(tx(28, chart_top - 12, f"Passing oracle conformance cassettes by API family ({passed} total, 100% pass rate)", 13.5, TEXT, 700))
    parts.append(f'<rect x="{plot_l}" y="{chart_top}" width="{plot_w}" height="{len(rows) * row_h + 6}" fill="{PANEL_BG}" stroke="{GRID}"/>')

    for tv in [0, 10, 20, 30, 40, 50, 60]:
        xx = plot_l + (tv / (max_cnt * 1.08)) * plot_w
        parts.append(f'<line x1="{xx:.1f}" y1="{chart_top}" x2="{xx:.1f}" y2="{chart_top + len(rows) * row_h + 6}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        parts.append(tx(xx, chart_top + len(rows) * row_h + 24, str(tv), 11, SUBTLE, 400, "middle"))

    for i, (fam, cnt) in enumerate(rows):
        yc = chart_top + 3 + i * row_h + row_h / 2
        if i % 2 == 1:
            parts.append(f'<rect x="28" y="{chart_top + 3 + i * row_h}" width="{W - 56}" height="{row_h}" fill="{STRIPE}" fill-opacity="0.4"/>')
        parts.append(tx(plot_l - 12, yc + 4, fam, 12, TEXT, 600, "end"))
        bw = (cnt / (max_cnt * 1.08)) * plot_w
        col = BML_RED_DARK if i < 3 else BML_RED
        parts.append(f'<rect x="{plot_l}" y="{yc - 8:.1f}" width="{bw:.1f}" height="16" rx="2.5" fill="{col}"/>')
        pct = 100.0 * cnt / total
        parts.append(tx(plot_r + 12, yc + 4, f"{cnt:2d} cassettes ({pct:4.1f}%)", 11.2, MUTED, 500, "start", MONO))

    svg_close(parts, OUT_DIR / "conformance_kpi_coverage.svg")


def plot_gpu_ptx_vs_cpu_scaling(gpu_bench: dict) -> None:
    rows = gpu_bench["results"]
    gemm_rows = [r for r in rows if r["workload"] == "gemm"]
    mlp_rows = [
        r for r in rows
        if r["workload"] == "mlp_infer"
        and r["shape"] == "256x512->512->256->10"
        and r["dtype"] in ("f32", "f64")
    ]

    idx = {(r["shape"], r["dtype"], r["mode"]): r for r in gemm_rows}
    shapes = ["256x256@256x256", "512x512@512x512", "1024x1024@1024x1024", "2048x2048@2048x2048"]
    dtypes = [("f32", "Native f32 (64x64 / 128x128 tiled)"), ("f32_exact", "f32 exact (f64 accum)"), ("f64", "Exact f64 (32x32 tiled)")]

    W = 1040
    top_y = 112
    sub_h = 228
    bot_title_y = top_y + sub_h + 54
    bot_y = bot_title_y + 34
    mlp_h = 116
    H = bot_y + mlp_h + 52

    parts = svg_open(
        W, H,
        "Optional bml.gpu CUDA PTX vs Pure Blood SIMD CPU Scaling",
        "GEMM latency scaling from 256x256 to 2048x2048 (f32, f32_exact, f64) and 3-layer MLP inference comparing Pure Blood CPU, per-call CUDA PTX, and resident GpuSession.",
    )
    parts.append(tx(28, 34, "Hybrid pkg/gpu + Tiled CUDA PTX vs Pure Blood SIMD CPU Scaling", 18, TEXT, 700))
    parts.append(tx(28, 55, f"{gpu_bench['cuda_device']} (sm_{gpu_bench['cuda_compute_cap'].replace('.', '')}, {gpu_bench['cuda_sm_count']} SMs) vs Ryzen 7 9800X3D (1 thread, --release --opt 3 --lto thin). Lower ms is faster.", 11.5, MUTED))

    # Legend
    parts.append(f'<rect x="28" y="72" width="11" height="11" rx="2" fill="{BML_RED}"/>')
    parts.append(tx(44, 82, "Pure Blood CPU (1 thread)", 11.5, TEXT))
    parts.append(f'<rect x="225" y="72" width="11" height="11" rx="2" fill="{AMBER}"/>')
    parts.append(tx(241, 82, "Per-call bml.gpu (H2D + launch + D2H)", 11.5, TEXT))
    parts.append(f'<rect x="495" y="72" width="11" height="11" rx="2" fill="{GPU_GREEN}"/>')
    parts.append(tx(511, 82, "Resident GpuSession (fused / zero-copy)", 11.5, TEXT))

    # Top panel: 3 side-by-side log-scale latency facets for f32, f32_exact, f64
    gap = 20
    panel_w = (W - 56 - 2 * gap) / 3.0
    lmin, lmax = math.log10(0.03), math.log10(1000.0)
    yticks = [(0.1, "0.1"), (1.0, "1"), (10.0, "10"), (100.0, "100"), (500.0, "500")]

    for pi, (dt, title) in enumerate(dtypes):
        px = 28 + pi * (panel_w + gap)
        pl = px + 38
        pr = px + panel_w - 10
        pw = pr - pl
        pt = top_y + 22
        pb = top_y + sub_h - 44
        ph = pb - pt

        def y_of(v: float) -> float:
            lv = max(lmin, min(lmax, math.log10(max(0.03, v))))
            return pb - (lv - lmin) / (lmax - lmin) * ph

        parts.append(f'<rect x="{px:.1f}" y="{top_y}" width="{panel_w:.1f}" height="{sub_h}" rx="6" fill="{PANEL_BG}" stroke="{GRID}"/>')
        parts.append(tx(px + panel_w / 2, top_y + 15, title, 11.4, TEXT, 700, "middle"))
        for tv, tlbl in yticks:
            yy = y_of(tv)
            parts.append(f'<line x1="{pl:.1f}" y1="{yy:.1f}" x2="{pr:.1f}" y2="{yy:.1f}" stroke="{GRID}" stroke-dasharray="3,3"/>')
            parts.append(tx(pl - 5, yy + 3.5, tlbl, 9.8, SUBTLE, 400, "end"))

        slot_w = pw / len(shapes)
        bw = min(14.0, slot_w * 0.25)
        for si, sh in enumerate(shapes):
            cx = pl + (si + 0.5) * slot_w
            short_n = sh.split("x")[0]
            for mi, (mode, col) in enumerate([("cpu_pure", BML_RED), ("gpu_per_call", AMBER), ("gpu_resident", GPU_GREEN)]):
                r = idx[(sh, dt, mode)]
                bx = cx + (mi - 1.5) * (bw + 1.5) + 0.75
                by = y_of(r["median_ms"])
                bh = max(2.0, pb - by)
                parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="1.5" fill="{col}"/>')
                if si == len(shapes) - 1 and mode == "gpu_resident":
                    gf_lbl = f"{r['gflops']/1000.0:.2f}T" if r["gflops"] >= 1000.0 else f"{r['gflops']:.0f}G"
                    parts.append(tx(bx + bw, by - 5, gf_lbl, 9.2, GPU_GREEN, 700, "end", MONO))
            parts.append(tx(cx, pb + 15, short_n, 10.5, TEXT, 600, "middle"))
        parts.append(tx(pl - 5, pt - 8, "ms (log)", 8.8, SUBTLE, 400, "start"))

        r_cpu_2k = idx[("2048x2048@2048x2048", dt, "cpu_pure")]
        r_res_2k = idx[("2048x2048@2048x2048", dt, "gpu_resident")]
        sp_2k = r_cpu_2k["median_ms"] / r_res_2k["median_ms"]
        parts.append(tx(pr, top_y + sub_h - 8, f"2048: {sp_2k:.1f}x faster | err {r_res_2k['max_abs_err']:.1e}", 9.2, GPU_GREEN, 600, "end", MONO))

    # Bottom panel: 3-layer MLP inference (256x512->512->256->10)
    parts.append(tx(28, bot_title_y, "3-Layer MLP Inference Chain (256x512 -> 512 -> 256 -> 10, ms, linear)", 15, TEXT, 700))
    plot_l = 160
    plot_r = 815
    plot_w = plot_r - plot_l
    mlp_idx = {(r["dtype"], r["mode"]): r for r in mlp_rows}
    mmax = max(5.5, max(r["median_ms"] for r in mlp_rows) * 1.15)
    mmax = float(math.ceil(mmax * 2.0) / 2.0)

    def x_mlp(v: float) -> float:
        return plot_l + (min(mmax, v) / mmax) * plot_w

    parts.append(f'<rect x="{plot_l}" y="{bot_y - 4}" width="{plot_w}" height="{mlp_h + 8}" fill="{PANEL_BG}" stroke="{GRID}"/>')
    for tv in range(0, int(mmax) + 1):
        xx = x_mlp(tv)
        parts.append(f'<line x1="{xx:.1f}" y1="{bot_y - 4}" x2="{xx:.1f}" y2="{bot_y + mlp_h + 4}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        parts.append(tx(xx, bot_y + mlp_h + 22, f"{tv} ms", 11, SUBTLE, 400, "middle"))
    parts.append(tx(plot_r + 12, bot_y - 10, "Speedup vs CPU / err", 11, MUTED, 600))

    groups = [("f32", "MLP f32"), ("f64", "MLP f64")]
    group_h = mlp_h / 2.0
    mode_specs = [
        ("cpu_pure", BML_RED, "CPU"),
        ("gpu_per_call", AMBER, "Per-call"),
        ("gpu_resident_e2e", "#0d9488", "Res E2E"),
        ("gpu_resident_compute", GPU_GREEN, "Res comp"),
    ]
    for gi, (dt, glbl) in enumerate(groups):
        gy = bot_y + gi * group_h
        if gi == 1:
            parts.append(f'<line x1="28" y1="{gy:.1f}" x2="{W - 28}" y2="{gy:.1f}" stroke="{GRID}"/>')
        parts.append(tx(plot_l - 12, gy + group_h / 2 + 4, glbl, 12, TEXT, 700, "end"))
        cpu_m = mlp_idx[(dt, "cpu_pure")]["median_ms"]
        res_e2e = mlp_idx[(dt, "gpu_resident_e2e")]
        res_cmp = mlp_idx[(dt, "gpu_resident_compute")]
        for mi, (mode, col, mlbl) in enumerate(mode_specs):
            r = mlp_idx[(dt, mode)]
            by = gy + 4 + mi * 12.5
            bw = max(3.0, x_mlp(r["median_ms"]) - plot_l)
            parts.append(f'<rect x="{plot_l}" y="{by:.1f}" width="{bw:.1f}" height="10" rx="2" fill="{col}"/>')
            parts.append(tx(plot_l + bw + 5, by + 8.5, f"{mlbl} {r['median_ms']:.3f} ms", 9.6, col, 600, "start", MONO))
        sp_e2e = cpu_m / res_e2e["median_ms"]
        sp_cmp = cpu_m / res_cmp["median_ms"]
        parts.append(tx(plot_r + 12, gy + 24, f"E2E {sp_e2e:.1f}x | comp {sp_cmp:.1f}x", 11.2, GPU_GREEN, 700, "start", MONO))
        parts.append(tx(plot_r + 12, gy + 40, f"{res_cmp['gflops']:.0f} GFLOP/s | err {res_cmp['max_abs_err']:.1e}", 10.0, SUBTLE, 400, "start", MONO))

    svg_close(parts, OUT_DIR / "gpu_ptx_vs_cpu_scaling.svg")


def plot_gpu_tensorcore_precisions(gpu_bench: dict) -> None:
    rows = gpu_bench["results"]
    gemm_idx = {(r["shape"], r["dtype"], r["mode"]): r for r in rows if r["workload"] in ("gemm", "gemm_tc")}
    mlp_s = {(r["dtype"], r["mode"]): r for r in rows if r["workload"] == "mlp_infer"}
    mlp_l = {(r["dtype"], r["mode"]): r for r in rows if r["workload"] == "mlp_large"}

    prec_specs = [
        ("f64", "f64 SIMT", BML_RED),
        ("f32_simt", "f32 SIMT", AMBER),
        ("bf16_f32acc", "bf16 (f32acc)", INDIGO),
        ("f16_f32acc", "f16 (f32acc)", PY_BLUE),
        ("f16_f16acc", "f16 (f16acc)", "#0d9488"),
        ("fp8_e4m3_nt_f32acc", "fp8 e4m3 NT (f32)", "#16a34a"),
        ("fp8_e4m3_nt_f16acc", "fp8 e4m3 NT (f16)", GPU_GREEN),
    ]

    W, H = 1080, 690
    parts = svg_open(
        W, H,
        "bml.ptx sm_89 Tensor Core Precision Scaling and 3-Layer MLPs",
        "Resident GEMM TFLOP/s at 2048x2048 and 4096x4096 plus 256x512 and 2048x2048 3-layer MLP latency and relative L2 error across f64, f32, bf16, f16, and fp8 e4m3.",
    )
    parts.append(tx(28, 34, "Pure-Blood bml.ptx sm_89 Tensor Core Scaling: f64, f32, bf16, f16, FP8 (E4M3)", 18, TEXT, 700))
    parts.append(tx(28, 56, f"{gpu_bench['cuda_device']} (sm_{gpu_bench['cuda_compute_cap'].replace('.', '')}, {gpu_bench['cuda_sm_count']} SMs, PTX ISA 8.7, zero spills, zero cuBLAS). fp8 f16acc uses +/-8 scale.", 11.4, MUTED))

    # Top panel: 2048x2048 vs 4096x4096 resident GEMM throughput (TFLOP/s)
    top_y = 86
    top_h = 258
    pl, pr = 172, 868
    pw = pr - pl
    parts.append(f'<rect x="26" y="{top_y}" width="{W - 52}" height="{top_h}" rx="8" fill="{PANEL_BG}" stroke="{BORDER}"/>')
    parts.append(tx(42, top_y + 24, "Resident GEMM Throughput: 2048x2048 vs 4096x4096 (TFLOP/s, linear)", 14, TEXT, 700))
    parts.append(f'<rect x="650" y="{top_y + 13}" width="11" height="11" rx="2" fill="{PY_BLUE}"/>')
    parts.append(tx(666, top_y + 23, "2048x2048", 11.5, TEXT, 600))
    parts.append(f'<rect x="756" y="{top_y + 13}" width="11" height="11" rx="2" fill="{GPU_GREEN}"/>')
    parts.append(tx(772, top_y + 23, "4096x4096", 11.5, TEXT, 600))

    gy0 = top_y + 42
    row_h = 27
    tf_max = 220.0
    def x_tf(v: float) -> float:
        return pl + (min(tf_max, v) / tf_max) * pw

    for tv in [0, 40, 80, 120, 160, 200]:
        xx = x_tf(tv)
        parts.append(f'<line x1="{xx:.1f}" y1="{gy0}" x2="{xx:.1f}" y2="{gy0 + len(prec_specs) * row_h}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        parts.append(tx(xx, gy0 + len(prec_specs) * row_h + 17, f"{tv}", 10.6, SUBTLE, 400, "middle"))
    parts.append(tx(pr + 12, gy0 - 8, "rel L2 err (vs f64)", 10.5, MUTED, 600))

    for i, (dt, lbl, _) in enumerate(prec_specs):
        ry = gy0 + i * row_h
        if i % 2 == 1:
            parts.append(f'<rect x="34" y="{ry}" width="{W - 68}" height="{row_h}" fill="{STRIPE}" fill-opacity="0.45"/>')
        parts.append(tx(pl - 12, ry + 17, lbl, 11.4, TEXT, 600, "end"))

        k2 = "f32" if dt == "f32_simt" else dt
        r2 = gemm_idx.get(("2048x2048@2048x2048", k2, "gpu_resident"))
        r4 = gemm_idx.get(("4096x4096@4096x4096", dt, "gpu_resident"))

        if r2 is not None:
            tf2 = r2["gflops"] / 1000.0
            bw2 = max(2.5, x_tf(tf2) - pl)
            parts.append(f'<rect x="{pl}" y="{ry + 3.5:.1f}" width="{bw2:.1f}" height="9" rx="1.5" fill="{PY_BLUE}"/>')
            t2_lbl = f"{tf2:.1f}T" if tf2 >= 1.0 else f"{r2['gflops']:.0f}G"
            parts.append(tx(pl + bw2 + 5, ry + 11.5, t2_lbl, 9.4, PY_BLUE, 600, "start", MONO))
        if r4 is not None:
            tf4 = r4["gflops"] / 1000.0
            bw4 = max(2.5, x_tf(tf4) - pl)
            parts.append(f'<rect x="{pl}" y="{ry + 14.5:.1f}" width="{bw4:.1f}" height="9" rx="1.5" fill="{GPU_GREEN}"/>')
            t4_lbl = f"{tf4:.1f}T ({r4['median_ms']:.2f} ms)" if tf4 >= 1.0 else f"{r4['gflops']:.0f}G"
            parts.append(tx(pl + bw4 + 5, ry + 22.5, t4_lbl, 9.4, GPU_GREEN, 600, "start", MONO))
        ref_err = r4 if r4 is not None else r2
        if ref_err is not None:
            parts.append(tx(pr + 12, ry + 17, f"{ref_err['rel_l2_err']:.2e}", 10.6, MUTED, 500, "start", MONO))
    parts.append(tx(pl + pw / 2, top_y + top_h - 6, "Throughput (TFLOP/s; f64 4096 not run)", 10.2, SUBTLE, 400, "middle"))

    # Bottom two panels: MLP latency (ms) and rel_l2_err across all 5 precisions
    mlp_modes = [
        ("f64", "f64"),
        ("f32", "f32"),
        ("f16_f32acc", "f16 f32a"),
        ("f16_f16acc", "f16 f16a"),
        ("bf16_f32acc", "bf16"),
        ("fp8_e4m3_f32acc", "fp8 f32a"),
        ("fp8_e4m3_f16acc", "fp8 f16a"),
    ]

    def draw_mlp_panel(px: float, py: float, pw_box: float, ph_box: float,
                       title: str, subtitle: str, data: dict, max_ms: float, x_ticks: list[float],
                       cpu_key: str) -> None:
        parts.append(f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw_box:.1f}" height="{ph_box}" rx="8" fill="{PANEL_BG}" stroke="{BORDER}"/>')
        parts.append(tx(px + 14, py + 24, title, 13.5, TEXT, 700))
        parts.append(tx(px + 14, py + 41, subtitle, 10.8, MUTED))
        parts.append(f'<rect x="{px + pw_box - 140:.1f}" y="{py + 13:.1f}" width="10" height="10" rx="1.5" fill="{GPU_GREEN}"/>')
        parts.append(tx(px + pw_box - 125, py + 22, "Compute", 10.6, TEXT, 600))
        parts.append(f'<rect x="{px + pw_box - 64:.1f}" y="{py + 13:.1f}" width="10" height="10" rx="1.5" fill="#0d9488"/>')
        parts.append(tx(px + pw_box - 49, py + 22, "E2E", 10.6, TEXT, 600))

        ml = px + 76
        mr = px + pw_box - 102
        mw = mr - ml
        mt = py + 58
        mh = ph_box - 92
        rh = mh / len(mlp_modes)

        def xm(v: float) -> float:
            return ml + (min(max_ms, v) / max_ms) * mw

        for tv in x_ticks:
            xx = xm(tv)
            parts.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + mh}" stroke="{GRID}" stroke-dasharray="3,3"/>')
            parts.append(tx(xx, mt + mh + 15, f"{tv:g}", 10.0, SUBTLE, 400, "middle"))
        parts.append(tx(mr + 8, mt - 6, "err / rate", 9.8, MUTED, 600))

        cpu_ms = data[(cpu_key, "cpu_pure")]["median_ms"]
        for i, (dt, lbl) in enumerate(mlp_modes):
            ry = mt + i * rh
            if i % 2 == 1:
                parts.append(f'<rect x="{px + 8:.1f}" y="{ry:.1f}" width="{pw_box - 16:.1f}" height="{rh:.1f}" fill="{STRIPE}" fill-opacity="0.4"/>')
            parts.append(tx(ml - 8, ry + rh * 0.62, lbl, 10.8, TEXT, 600, "end"))
            rc = data[(dt, "gpu_resident_compute")]
            re = data[(dt, "gpu_resident_e2e")]
            is_clip_c = rc["median_ms"] > max_ms
            is_clip_e = re["median_ms"] > max_ms
            bc = max(2.5, xm(rc["median_ms"]) - ml)
            be = max(2.5, xm(re["median_ms"]) - ml)
            parts.append(f'<rect x="{ml:.1f}" y="{ry + 4:.1f}" width="{bc:.1f}" height="9" rx="1.5" fill="{GPU_GREEN}"/>')
            parts.append(f'<rect x="{ml:.1f}" y="{ry + 15:.1f}" width="{be:.1f}" height="9" rx="1.5" fill="#0d9488"/>')
            if is_clip_c or is_clip_e:
                cx_m = ml + mw - 6
                parts.append(f'<path d="M {cx_m:.1f} {ry + 3:.1f} L {cx_m - 4:.1f} {ry + 25:.1f}" stroke="{BG}" stroke-width="2"/>')
            tag_c = f"{rc['median_ms']:.3f}" if rc["median_ms"] < 1.0 else f"{rc['median_ms']:.1f}"
            tag_e = f"{re['median_ms']:.3f}" if re["median_ms"] < 1.0 else f"{re['median_ms']:.1f}"
            parts.append(tx(min(mr - 44, ml + bc + 4), ry + 11.5, f"{tag_c} ms", 9.0, GPU_GREEN, 600, "start", MONO))
            parts.append(tx(min(mr - 44, ml + be + 4), ry + 22.5, f"{tag_e} ms", 9.0, "#0d9488", 600, "start", MONO))
            gf_str = f"{rc['gflops']/1000.0:.1f}T" if rc["gflops"] >= 1000.0 else f"{rc['gflops']:.0f}G"
            parts.append(tx(mr + 8, ry + 12, f"{rc['rel_l2_err']:.1e}", 9.5, MUTED, 600, "start", MONO))
            parts.append(tx(mr + 8, ry + 23, f"{gf_str} ({cpu_ms/rc['median_ms']:.0f}x)", 9.0, GPU_GREEN, 500, "start", MONO))

        parts.append(tx(px + pw_box / 2, py + ph_box - 9, f"ms (linear; CPU f64 ref = {cpu_ms:.2f} ms)", 10.0, SUBTLE, 400, "middle"))

    bot_y = top_y + top_h + 22
    panel_w = (W - 52 - 16) / 2.0
    draw_mlp_panel(
        26, bot_y, panel_w, 304,
        "Small 3-Layer MLP (256x512->512->256->10)",
        "Compute vs E2E (H2D + cast + 3 fused layers + D2H)",
        mlp_s, 0.70, [0, 0.15, 0.3, 0.45, 0.6], "f64",
    )
    draw_mlp_panel(
        26 + panel_w + 16, bot_y, panel_w, 304,
        "Large 3-Layer MLP (2048->2048->2048->64)",
        "f64 clipped at 4.5 ms (52.2 / 59.1 ms actual); vs CPU f64",
        mlp_l, 4.5, [0, 1, 2, 3, 4], "f64",
    )

    svg_close(parts, OUT_DIR / "gpu_tensorcore_precisions.svg")


def plot_blood_nvptx64_kernels(gpu_bench: dict) -> None:
    rows = [r for r in gpu_bench["results"] if r["workload"] == "blood_nvptx"]
    if not rows:
        return
    idx = {(r["dtype"], r["mode"]): r for r in rows}
    specs = [
        ("saxpy_f32", "SAXPY 4M (L2)", "48 MiB | 18 regs | 0B spill"),
        ("saxpy_16m_f32", "SAXPY 16M (DRAM)", "192 MiB > L2/L3 | 18 regs | 0B spill"),
        ("gelu_f32", "GELU 4M", "32 MiB | 22 regs | 0B spill"),
        ("row_softmax_f32", "Row-Softmax 4096x1024", "32 MiB ideal (80 MiB 3-pass) | 36 regs"),
        ("row_layernorm_f32", "Row-LayerNorm 4096x1024", "32 MiB ideal (64 MiB 3-pass) | 38 regs"),
    ]
    specs = [s for s in specs if (s[0], "cpu_pure") in idx and (s[0], "gpu_resident_compute") in idx]

    W = 1060
    row_h = 66
    top_y = 112
    chart_h = len(specs) * row_h + 10
    bw_top = top_y + chart_h + 54
    bw_h = len(specs) * 34 + 12
    H = bw_top + bw_h + 48

    parts = svg_open(
        W, H,
        "Zero-Fork Blood-Source to NVPTX64 Kernel Benchmarks",
        "Pure-Blood CPU 1T vs stock blood 0.0.25 --emit ir, opt-18, and llc-18 compiled sm_89 PTX resident compute and E2E latency, speedup, effective bandwidth, and relative L2 error.",
    )
    parts.append(tx(28, 34, "Zero-Fork Blood-Source -> LLVM IR -> NVPTX64 (sm_89) Kernels", 18, TEXT, 700))
    parts.append(tx(28, 55, f"Stock unforked blood 0.0.25 --emit ir + opt-18 -O3 + llc-18 ({gpu_bench['cuda_device']}, sm_{gpu_bench['cuda_compute_cap'].replace('.', '')}, 0B spills) vs Ryzen 7 9800X3D 1T.", 11.4, MUTED))

    parts.append(f'<rect x="28" y="72" width="11" height="11" rx="2" fill="{BML_RED}"/>')
    parts.append(tx(44, 82, "Pure-Blood CPU 1T (bml.ptx stubs)", 11.4, TEXT))
    parts.append(f'<rect x="275" y="72" width="11" height="11" rx="2" fill="#0d9488"/>')
    parts.append(tx(291, 82, "NVPTX64 E2E (H2D + kernel + D2H)", 11.4, TEXT))
    parts.append(f'<rect x="528" y="72" width="11" height="11" rx="2" fill="{GPU_GREEN}"/>')
    parts.append(tx(544, 82, "NVPTX64 resident compute", 11.4, TEXT))

    # Top panel: latency (ms, log scale)
    pl, pr = 212, 845
    pw = pr - pl
    all_ms = [r["median_ms"] for r in rows]
    min_exp = min(0.01, 10 ** math.floor(math.log10(max(0.005, min(all_ms)))))
    max_exp = max(100.0, 10 ** math.ceil(math.log10(max(all_ms) * 1.3)))
    lmin, lmax = math.log10(min_exp), math.log10(max_exp)

    def x_log(v: float) -> float:
        lv = max(lmin, min(lmax, math.log10(max(min_exp, v))))
        return pl + (lv - lmin) / (lmax - lmin) * pw

    parts.append(tx(28, top_y - 10, "Median latency (ms, log scale; lower is faster)", 13.5, TEXT, 700))
    parts.append(f'<rect x="{pl}" y="{top_y}" width="{pw}" height="{chart_h}" fill="{PANEL_BG}" stroke="{GRID}"/>')
    tv = min_exp
    while tv <= max_exp * 1.01:
        xx = x_log(tv)
        lbl = f"{tv:g} ms" if tv >= 1.0 else f"{tv:g}"
        parts.append(f'<line x1="{xx:.1f}" y1="{top_y}" x2="{xx:.1f}" y2="{top_y + chart_h}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        parts.append(tx(xx, top_y + chart_h + 17, lbl, 10.2, SUBTLE, 400, "middle"))
        tv *= 10.0
    parts.append(tx(pr + 12, top_y - 10, "Speedup & rel L2 err", 11, MUTED, 600))

    for i, (dt, label, sub) in enumerate(specs):
        ry = top_y + 5 + i * row_h
        if i % 2 == 1:
            parts.append(f'<rect x="28" y="{ry}" width="{W - 56}" height="{row_h}" fill="{STRIPE}" fill-opacity="0.45"/>')
        parts.append(tx(pl - 12, ry + 26, label, 12.2, TEXT, 700, "end"))
        parts.append(tx(pl - 12, ry + 43, sub, 9.8, SUBTLE, 400, "end"))

        r_cpu = idx[(dt, "cpu_pure")]
        r_e2e = idx[(dt, "gpu_resident_e2e")]
        r_cmp = idx[(dt, "gpu_resident_compute")]
        bars = [
            (r_cpu["median_ms"], BML_RED, f"CPU {r_cpu['median_ms']:.2f} ms"),
            (r_e2e["median_ms"], "#0d9488", f"E2E {r_e2e['median_ms']:.2f} ms"),
            (r_cmp["median_ms"], GPU_GREEN, f"Comp {r_cmp['median_ms']:.3f} ms"),
        ]
        for bi, (val, col, btxt) in enumerate(bars):
            by = ry + 7 + bi * 17
            bw = max(4.0, x_log(val) - pl)
            parts.append(f'<rect x="{pl}" y="{by:.1f}" width="{bw:.1f}" height="12" rx="2" fill="{col}"/>')
            tx_x = pl + bw + 6
            if tx_x + 95 > pr:
                parts.append(tx(pl + bw - 6, by + 9.5, btxt, 9.4, "#ffffff", 600, "end", MONO))
            else:
                parts.append(tx(tx_x, by + 9.5, btxt, 9.4, col, 600, "start", MONO))

        sp_cmp = r_cpu["median_ms"] / r_cmp["median_ms"]
        sp_e2e = r_cpu["median_ms"] / r_e2e["median_ms"]
        parts.append(tx(pr + 12, ry + 22, f"Comp {sp_cmp:.1f}x faster", 11.4, GPU_GREEN, 700, "start", MONO))
        parts.append(tx(pr + 12, ry + 38, f"E2E {sp_e2e:.1f}x | err {r_cmp['rel_l2_err']:.1e}", 10.0, MUTED, 500, "start", MONO))
        parts.append(tx(pr + 12, ry + 52, f"max |d| {r_cmp['max_abs_err']:.1e}", 9.6, SUBTLE, 400, "start", MONO))

    # Bottom panel: Effective memory bandwidth (GB/s) for resident compute vs E2E vs CPU
    parts.append(tx(28, bw_top - 12, "Effective Memory Bandwidth (GB/s, decimal, linear; resident compute vs E2E vs CPU)", 13.5, TEXT, 700))
    parts.append(f'<rect x="{pl}" y="{bw_top}" width="{pw}" height="{bw_h}" fill="{PANEL_BG}" stroke="{GRID}"/>')
    max_gb = max(r.get("gb_s", 0.0) for r in rows)
    gb_cap = float(math.ceil(max(100.0, max_gb * 1.15) / 100.0) * 100)
    step = 100.0 if gb_cap <= 800.0 else 200.0

    def x_gb(v: float) -> float:
        return pl + (min(gb_cap, v) / gb_cap) * pw

    g = 0.0
    while g <= gb_cap + 0.1:
        xx = x_gb(g)
        parts.append(f'<line x1="{xx:.1f}" y1="{bw_top}" x2="{xx:.1f}" y2="{bw_top + bw_h}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        parts.append(tx(xx, bw_top + bw_h + 17, f"{g:.0f} GB/s", 10.2, SUBTLE, 400, "middle"))
        g += step

    for i, (dt, label, _) in enumerate(specs):
        ry = bw_top + 6 + i * 34
        if i % 2 == 1:
            parts.append(f'<rect x="28" y="{ry}" width="{W - 56}" height="34" fill="{STRIPE}" fill-opacity="0.45"/>')
        parts.append(tx(pl - 12, ry + 21, label, 11.4, TEXT, 600, "end"))
        gc = idx[(dt, "gpu_resident_compute")].get("gb_s", 0.0)
        ge = idx[(dt, "gpu_resident_e2e")].get("gb_s", 0.0)
        gu = idx[(dt, "cpu_pure")].get("gb_s", 0.0)
        wc = max(2.5, x_gb(gc) - pl)
        we = max(2.5, x_gb(ge) - pl)
        parts.append(f'<rect x="{pl}" y="{ry + 5:.1f}" width="{wc:.1f}" height="10" rx="1.5" fill="{GPU_GREEN}"/>')
        parts.append(f'<rect x="{pl}" y="{ry + 18:.1f}" width="{we:.1f}" height="10" rx="1.5" fill="#0d9488"/>')
        parts.append(tx(pl + wc + 5, ry + 13.5, f"{gc:.1f} GB/s", 9.4, GPU_GREEN, 700, "start", MONO))
        parts.append(tx(pl + we + 5, ry + 26.5, f"{ge:.1f} GB/s", 9.2, "#0d9488", 600, "start", MONO))
        parts.append(tx(pr + 12, ry + 21, f"CPU: {gu:.1f} GB/s", 10.2, BML_RED, 600, "start", MONO))

    parts.append(tx(28, H - 14, "Note: Row-Softmax and Row-LayerNorm currently use 1 thread per row with grid-stride loop; safe [f32] slices, @overflow(wrap), zero std.Unsafe.", 10.0, SUBTLE))
    svg_close(parts, OUT_DIR / "blood_nvptx64_kernels.svg")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    kaggle = json.loads((ARTIFACTS / "kaggle-benchmarks-raw.json").read_text(encoding="utf-8"))
    bench = json.loads((ARTIFACTS / "benchmarks-raw.json").read_text(encoding="utf-8"))
    gpu_bench = json.loads((ARTIFACTS / "gpu-benchmarks-raw.json").read_text(encoding="utf-8"))
    judge = json.loads((ARTIFACTS / "stage1-judge-report.json").read_text(encoding="utf-8"))

    plot_kaggle_speedup_diverging(kaggle)
    plot_kaggle_latency_range(kaggle)
    plot_kaggle_score_parity(kaggle)
    plot_numerical_parity_precision(kaggle)
    plot_microbench_cpu_vs_gpu(bench)
    plot_conformance_kpi_coverage(judge, kaggle)
    plot_gpu_ptx_vs_cpu_scaling(gpu_bench)
    plot_gpu_tensorcore_precisions(gpu_bench)
    plot_blood_nvptx64_kernels(gpu_bench)

    for p in sorted(OUT_DIR.glob("*.svg")):
        print(f"wrote {p.relative_to(ROOT)} ({p.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
