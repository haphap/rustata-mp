#!/usr/bin/env python3
"""Draw the README speed comparisons from the two Stata/SE 17 benchmark CSVs."""

import argparse
import csv
from html import escape
import math
from pathlib import Path
from statistics import median

MODES = ("1", "8", "16", "32", "auto")
ENGINES = ("Stata/SE 17", "Rustata", "Rustata/MP")
FITS = {
    "ols": "OLS", "cluster": "Clustered OLS", "fe": "Fixed effects", "iv": "2SLS",
    "logit": "Logit", "probit": "Probit", "pair": "Logit + Probit", "full": "Six models",
}
PRODUCTS = {
    **{f"square{n}": f"{n:,} × {n:,}" for n in (64, 128, 256, 512, 1024, 2048, 4096)},
    "tall": "4,096 × 256 · k=128", "wide": "256 × 4,096 · k=128",
    "long_dot": "128 × 128 · k=8,192",
}
COMMANDS = {
    "loop400": "Loop · 400", "loop800": "Loop · 800", "sort": "Sort twice",
    "cross": "Cross-product", "predict": "Prediction", "ols": "OLS · 2 predictors",
}
GROUPS = {"Regressions": FITS, "Matrix products": PRODUCTS, "Commands": COMMANDS}
STYLE = """
text { font: 14px -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif; fill: #202a3a }
.paper { fill: #ffffff }
.header { fill: #eef2f6 }
.band { fill: #f6f8fa }
.tint { fill: #fff0e9 }
.line { fill: #dce3eb }
.caption { fill: #566377; font-size: 13px; font-weight: 600 }
.name { font-weight: 600 }
.value { font: 14px "Liberation Mono", "Courier New", monospace }
.bold { font-weight: 700 }
.mp { fill: #b03711 }
.se { fill: #007567 }
.rust { fill: #2458ac }
@media (prefers-color-scheme: dark) {
  text { fill: #edf1f6 }
  .paper { fill: #151b23 }
  .header { fill: #28323f }
  .band { fill: #1c242e }
  .tint { fill: #3b2925 }
  .line { fill: #354151 }
  .caption { fill: #c8d1dc }
  .mp { fill: #ffac85 }
  .se { fill: #6cdbbd }
  .rust { fill: #95bfff }
}
"""


def read(path, fits):
    samples, checks, limits, panels = {}, {}, set(), set()
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if fits:
                build = {"stata17": 0, "upstream": 1, "mp": 2}[row["build"]]
                mode = row["mode"]
                panels.add((int(row["n"]), int(row["k"])))
                item = row["layout"]
                times = {item: row["fit_ms"]}
                if item == "full":
                    for model in ("ols", "cluster", "fe", "iv"):
                        times[model] = row[model + "_ms"]
            else:
                engine = row["build"]
                build = ENGINES.index(engine.removesuffix(" auto").removesuffix(".0"))
                mode = "auto" if engine.endswith(" auto") else row["threads"]
                if mode == "auto":
                    limits.add(int(row["threads"]))
                item = row["workload"]
                times = {item: row["ms"]}
                count, result = int(row["repetitions"]), float(row["checksum"])
                expected, ref = checks.setdefault(item, (count, result))
                if count != expected or not math.isclose(result, ref, rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError(f"Mismatched workload or checksum for {item}")
            if mode not in MODES or (build == 0 and mode != "1"):
                raise ValueError(f"Invalid thread setting for {item}")
            run = int(row["round"])
            for name, value in times.items():
                key = name, build, mode
                group = samples.setdefault(key, {})
                ms = float(value)
                if run in group or ms <= 0 or not math.isfinite(ms):
                    raise ValueError(f"Duplicate or invalid run {run} for {key}")
                group[run] = ms
    if (fits and len(panels) != 1) or (not fits and len(limits) != 1):
        raise ValueError("Expected one regression panel and matching automatic processor limits")
    expected_items = FITS if fits else PRODUCTS | COMMANDS
    for name in expected_items:
        rounds = len(samples.get((name, 0, "1"), {}))
        for build in range(3):
            for mode in MODES if build else ("1",):
                if not rounds or samples.get((name, build, mode), {}).keys() != set(range(1, rounds + 1)):
                    raise ValueError(f"Incomplete measurements for {name}, {ENGINES[build]}, {mode}")
    return {key: median(values.values()) for key, values in samples.items()}


def values(data, items, mode):
    for key, name in items.items():
        se, rust, mp = data[key, 0, "1"], data[key, 1, mode], data[key, 2, mode]
        yield name, se, rust, mp, se / mp, rust / mp


def ms(value):
    digits = 2 if value >= 1 else 3 if value >= .1 else 4
    return f"{value:,.{digits}f}"


def draw(path, title, rows, mobile):
    width, step = (398, 67) if mobile else (880, 43)
    top = 79 if mobile else 66
    height = top + step * len(rows) + 6
    # Use the same zero-based scale down a column. Stata and upstream Rustata
    # are separate baselines, so print each column's range in the heading.
    scales = []
    for i in (4, 5):
        peak = max(row[i] for row in rows)
        step_size = 5 if peak > 10 else 1
        scales.append(step_size * math.ceil(peak / step_size))
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title>',
        '<desc id="desc">Median milliseconds for Stata/SE 17 on one CPU and both Rust builds on auto. '
        'The two speedup columns divide each reference time by MP time. Each column has a labeled linear scale.</desc>',
        '<style>' + STYLE + ('.value { font-size: 12px } .name, .caption { font-size: 12px }' if mobile else '') + '</style>',
    ]

    def rect(x, y, w, h, style, radius=0):
        lines.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" rx="{radius}" class="{style}"/>')

    def text(x, y, value, style, anchor="start"):
        lines.append(f'<text x="{x}" y="{y}" class="{style}" text-anchor="{anchor}">{escape(value)}</text>')

    rect(0, 0, width, height, "paper", 10)
    rect(0, 0, width, top, "header", 9)
    rect(0, top - 10, width, 10, "header")
    split = 234 if mobile else 501
    pos = (77, 151, 225) if mobile else (261, 366, 484)
    columns = (314, 389) if mobile else (683, 862)
    text(10 if mobile else 166, 22, "Median time · ms", "caption")
    text(split + 10 if mobile else split + 16, 22, "Rustata/MP speedup", "caption")
    if not mobile:
        text(16, 50, "Workload", "name")
    for x, engine, color in zip(pos, ENGINES, ("se", "rust", "mp"), strict=True):
        text(x, 50, "MP" if mobile and color == "mp" else engine, "name " + color, "end")
    for j, name in enumerate(("vs. Stata", "vs. Rustata")):
        text(columns[j] if mobile else columns[j] - 160, 50, name,
             "name " + ("se" if j == 0 else "rust"), "end" if mobile else "start")
        text(columns[j], 68 if mobile else 50, f"0–{scales[j]}×", "caption", "end")
    for i, (name, se, rust, mp, vs_se, vs_rust) in enumerate(rows):
        y = top + i * step
        if mobile:
            rect(0, y, width, 25, "band")
            rect(157, y + 25, 76, step - 25, "tint")
            text(10, y + 17, name, "name")
        else:
            if i % 2:
                rect(0, y, width, step, "band")
            rect(380, y, 120, step, "tint")
            text(16, y + 27, name, "name")
        baseline = y + (46 if mobile else 27)
        for x, value, style in zip(pos, (se, rust, mp), ("value", "value", "value mp bold"), strict=True):
            text(x, baseline, ms(value), style, "end")
        for x, speed, style, scale in zip(columns, (vs_se, vs_rust), ("se", "rust"), scales, strict=True):
            bar = 65 if mobile else 91
            start = x - (bar if mobile else 160)
            offset = y + (53 if mobile else 17)
            rect(start, offset, bar, 5 if mobile else 9, "line", 2)
            rect(start, offset, bar * speed / scale, 5 if mobile else 9, style, 2)
            text(x, baseline, f"{speed:.2f}×", "value bold " + style, "end")
    rect(split, 9, 1, height - 18, "line")
    lines.append("</svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def table(data, items):
    lines = ["| Workload | Engine | 1 | 8 | 16 | 32 | Auto |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for key, name in items.items():
        for build, engine in enumerate(ENGINES):
            cells = [ms(data[key, build, mode]) if build or mode == "1" else "—" for mode in MODES]
            lines.append("| " + " | ".join([name if not build else "", engine, *cells]) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path)
    parser.add_argument("workloads", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/images"))
    parser.add_argument("--tables", type=Path, help="also write the Markdown tables for all thread limits")
    args = parser.parse_args()
    fits, workloads = read(args.fits, True), read(args.workloads, False)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tables = []
    for title, items in GROUPS.items():
        data = fits if items is FITS else workloads
        rows = list(values(data, items, "auto"))
        tables.append(f"## {title}\n\n" + table(data, items))
        slug = title.lower().replace(" ", "-")
        for mobile in (False, True):
            filename = f"mp-performance-{slug}" + ("-mobile" if mobile else "") + ".svg"
            draw(args.out_dir / filename, title, rows, mobile)
    if args.tables:
        args.tables.write_text("\n\n".join(tables) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
