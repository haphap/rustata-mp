#!/usr/bin/env python3
"""Draw the Logit and Probit charts from bench-mp-binary.py --stata17 output."""

import argparse
import csv
import math
from pathlib import Path
import runpy
from statistics import median


STYLE = runpy.run_path(str(Path(__file__).with_name("plot-mp-estimation.py")))["STYLE"]
MODELS = ("logit", "probit")
MODES = ("1", "8", "16", "32", "auto")
SERIES = {
    "stata17": ("Stata/SE 17.0", "se17"),
    "upstream": ("Rustata", "rust"),
    "mp": ("Rustata/MP", "mp"),
}


def times(path):
    groups = {}
    panels = set()
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            model, build, mode = row["layout"], row["build"], row["mode"]
            if model not in MODELS or build not in SERIES:
                continue
            panels.add((int(row["n"]), int(row["k"])))
            key = model, build, mode
            sample = groups.setdefault(key, {})
            run, ms = int(row["round"]), float(row["fit_ms"])
            if run in sample or not math.isfinite(ms) or ms <= 0:
                raise ValueError(f"Duplicate or invalid time for {key}, run {run}")
            sample[run] = ms
    if len(panels) != 1:
        raise ValueError("Expected one panel size")
    required = {(m, b, t) for m in MODELS for b in SERIES for t in MODES
                if b != "stata17" or t == "1"}
    if groups.keys() != required:
        raise ValueError("Expected Stata/SE 17 on one CPU and both Rust builds at 1, 8, 16, 32 and auto")
    rounds = len(next(iter(groups.values())))
    if any(sample.keys() != set(range(1, rounds + 1)) for sample in groups.values()):
        raise ValueError("Expected the same rounds for every fit")
    return panels.pop(), rounds, {key: median(sample.values()) for key, sample in groups.items()}


def draw(path, panel, rounds, ms, mobile):
    width, height = (398, 824) if mobile else (880, 465)
    speed = {key: ms[key[0], "stata17", "1"] / value for key, value in ms.items()}
    scale = math.ceil(max(speed.values()))
    title = f"{panel[0]:,} observations · {panel[1]} predictors"
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">Logit and Probit speed relative to Stata/SE 17.0 on one core</title>',
        f'<desc id="desc">{title}. Median times over {rounds} runs, in milliseconds. '
        'Bar lengths show the Stata time for each model divided by the time of each fit. '
        'Both panels have the same linear scale. Only Rustata and Rustata/MP use multiple threads.</desc>',
        '<style>' + STYLE + """
.num { font-size: 14px }
.speed { font-size: 14px; font-weight: 600 }
.divider { stroke: #9ba3ab; opacity: 0.45 }
</style>""",
    ]

    def label(x, y, text, style="note", anchor="start"):
        svg.append(f'<text x="{x:.2f}" y="{y}" text-anchor="{anchor}" class="{style}">{text}</text>')

    def rect(x, y, w, h, style, radius=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" rx="{radius}" class="{style}"/>')

    rect(0, 0, width, height, "paper", 10)
    if not mobile:
        label(17, 29, title, "title")
        count = "One run" if rounds == 1 else f"Median of {rounds} runs"
        label(width - 17, 28, f"{count}  ·  milliseconds per fit", "note", "end")
    positions = (12, 155, 257) if mobile else (17, 187, 305)
    for x, (name, color) in zip(positions, SERIES.values(), strict=True):
        y = 23 if mobile else 57
        rect(x, y - 11, 13, 10, color, 2)
        label(x + 20, y, name, "small")
    subtitle = "Speed vs. Stata/SE on one core  ·  longer is faster"
    if mobile:
        label(width / 2, 50, subtitle, "note", "middle")
    else:
        label(width - 17, 57, subtitle, "note", "end")
        svg.append('<path class="divider" d="M440 77V449"/>')

    for col, model in enumerate(MODELS):
        x = 0 if mobile else col * 440
        y = 63 + col * 372 if mobile else 75
        left, right = x + 69, x + (width - 14 if mobile else 422)
        label(x + 11, y + 23, "Threads")
        label(left + 9, y + 23, model.title(), "title")
        label(right, y + 23, "ms / fit", "note", "end")
        top = y + 36
        for i, mode in enumerate(MODES):
            builds = [b for b in SERIES if (model, b, mode) in ms]
            row_height = 10 + 26 * len(builds)
            if i % 2 or mode == "auto":
                rect(x, top, width if mobile else 440, row_height, "tint" if mode == "auto" else "band")
            label(x + 34, top + row_height // 2 + 5, mode, "model", "middle")
            for j, build in enumerate(builds):
                key = model, build, mode
                color = SERIES[build][1]
                length = speed[key] / scale * (176 if mobile else 210)
                bar_y = top + 11 + j * 26
                rect(left, bar_y, length, 13, color, 2)
                label(left + length + 7, bar_y + 12, f"{speed[key]:.2f}×", "speed " + color)
                label(right, bar_y + 12, f"{ms[key]:,.2f}", "num " + color, "end")
            top += row_height
    svg.append("</svg>")
    path.write_text("\n".join(svg) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/images"))
    args = parser.parse_args()
    panel, rounds, ms = times(args.csv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for mobile in (False, True):
        name = "mp-binary-scheduling" + ("-mobile" if mobile else "") + ".svg"
        draw(args.out_dir / name, panel, rounds, ms, mobile)


if __name__ == "__main__":
    main()
