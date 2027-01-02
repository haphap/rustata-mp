#!/usr/bin/env python3
"""Draw the published four-way comparisons or plot a new Stata/SE 17 benchmark run."""

import argparse
import csv
from html import escape
import json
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
    **{f"loop{n}": f"Loop · {n:,}" for n in (400, 800, 1600, 3200, 6400, 9600, 12800)},
    "sort": "Sort twice",
    "cross": "Cross-product", "predict": "Prediction", "ols": "OLS · 2 predictors",
}
OLS = {
    f"{n}x{k}": f"{n:,} × {k}"
    for n in (65_536, 262_147, 1_000_000)
    for k in (2, 8, 10, 32, 100) if k < 100 or n == 1_000_000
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
                # Earlier CSVs called the upstream default "Rustata auto".
                name = engine.removesuffix(" default").removesuffix(" auto")
                build = ENGINES.index(name.removesuffix(".0"))
                mode = "auto" if engine.endswith((" default", " auto")) else row["threads"]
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


def published(path):
    """Read medians at full precision. The two headline OLS rows share the grid's measurements."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc["modes"] != list(MODES):
        raise ValueError("Unexpected order of thread settings")
    groups = {**GROUPS, "OLS": OLS}
    sections = doc["sections"]
    if set(sections) != set(groups):
        raise ValueError("Unexpected benchmark sections")
    for title, case in [("Regressions", "1000000x100"), ("Commands", "262147x2")]:
        if "ols" in sections[title]:
            raise ValueError(f"Duplicate OLS data in {title}")
        sections[title]["ols"] = sections["OLS"][case]
    for title, items in groups.items():
        data = {}
        if set(items) != set(sections[title]):
            raise ValueError(f"Unexpected workloads in {title}")
        for key in items:
            case = sections[title][key]
            if set(case) != {"se14", "se17", "upstream", "mp"}:
                raise ValueError(f"Incomplete comparison for {key}")
            data[key, 0, "1"] = case["se17"]
            data[key, 3, "1"] = case["se14"]
            for engine, series in [(1, "upstream"), (2, "mp")]:
                for mode, elapsed in zip(MODES, case[series], strict=True):
                    data[key, engine, mode] = elapsed
        if not all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in data.values()):
            raise ValueError(f"Invalid time in {title}")
        yield title, items, data


def values(data, items, mode):
    for key, name in items.items():
        se, rust, mp = data[key, 0, "1"], data[key, 1, mode], data[key, 2, mode]
        times = [se, rust, mp]
        if (key, 3, "1") in data:
            times.insert(0, data[key, 3, "1"])
        yield name, times, (se / mp, rust / mp)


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
    four = len(rows[0][1]) == 4
    versions = "14.2 and 17.0" if four else "17.0"
    for i in range(2):
        peak = max(row[2][i] for row in rows)
        step_size = 5 if peak > 10 else 1
        scales.append(step_size * math.ceil(peak / step_size))
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">Median milliseconds for Stata/SE {versions} on one CPU, upstream Rustata on Default and Rustata/MP on Auto. '
        'Speedups compare MP with Stata/SE 17 and upstream Rustata. Each column has a labeled linear scale.</desc>',
        '<style>' + STYLE + ('.value { font-size: 12px } .name, .caption { font-size: 12px }' if mobile else '') + '</style>',
    ]

    def rect(x, y, w, h, style, radius=0):
        lines.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" rx="{radius}" class="{style}"/>')

    def text(x, y, value, style, anchor="start"):
        lines.append(f'<text x="{x}" y="{y}" class="{style}" text-anchor="{anchor}">{escape(value)}</text>')

    rect(0, 0, width, height, "paper", 10)
    rect(0, 0, width, top, "header", 9)
    rect(0, top - 10, width, 10, "header")
    # Keep the same canvas and column order on every chart. Phones put
    # workload names above each row so both Stata times fit side by side.
    split = 278 if mobile else 553
    pos = (69, 137, 205, 273) if mobile else (246, 340, 442, 540)
    columns = (335, 393) if mobile else (708, 865)
    engines = ("SE 14", "SE 17", "Rustata", "MP") if mobile else (
        "Stata/SE 14", "Stata/SE 17", "Rustata", "Rustata/MP"
    )
    colors = ("se", "se", "rust", "mp")
    if not four:
        pos = (85, 175, 266) if mobile else (269, 402, 540)
        engines, colors = engines[1:], colors[1:]
    text(8 if mobile else 166, 22, "Median time · ms", "caption")
    text(pos[-1], 22, "Rustata Default · MP Auto", "caption", "end")
    text(split + (8 if mobile else 14), 22, "MP speedup vs." if mobile else "Rustata/MP speedup", "caption")
    if not mobile:
        text(16, 50, "Rows × predictors" if title == "OLS" else "Workload", "name")
    for x, engine, color in zip(pos, engines, colors, strict=True):
        text(x, 50, engine, "name " + color, "end")
    for j, name in enumerate(("SE 17", "Rustata")):
        text(columns[j] if mobile else columns[j] - 141, 50, name if mobile else "vs. " + name,
             "name " + ("se" if j == 0 else "rust"), "end" if mobile else "start")
        text(columns[j], 68 if mobile else 50, f"0–{scales[j]}×", "caption", "end")
    for i, (name, times, speeds) in enumerate(rows):
        y = top + i * step
        if mobile:
            rect(0, y, width, 25, "band")
            rect(pos[-2] + 3, y + 25, split - pos[-2] - 4, step - 25, "tint")
            text(10, y + 17, name, "name")
        else:
            if i % 2:
                rect(0, y, width, step, "band")
            rect(pos[-2] + 7, y, split - pos[-2] - 8, step, "tint")
            text(16, y + 27, name, "name")
        baseline = y + (46 if mobile else 27)
        for x, value in zip(pos, times, strict=True):
            text(x, baseline, ms(value), "value mp bold" if x == pos[-1] else "value", "end")
        for x, speed, style, scale in zip(columns, speeds, ("se", "rust"), scales, strict=True):
            bar = 51 if mobile else 79
            start = x - (bar if mobile else 141)
            offset = y + (53 if mobile else 17)
            rect(start, offset, bar, 5 if mobile else 9, "line", 2)
            rect(start, offset, bar * speed / scale, 5 if mobile else 9, style, 2)
            text(x, baseline, f"{speed:.2f}×", "value bold " + style, "end")
    rect(split, 9, 1, height - 18, "line")
    lines.append("</svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def table(data, items, *, rust_only=False):
    column = "Rows × predictors" if items is OLS else "Workload"
    lines = [f"| {column} | Engine | 1 | 8 | 16 | 32 | Default / Auto |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for key, name in items.items():
        engines = [(1, "Rustata"), (2, "Rustata/MP")]
        if not rust_only:
            engines.insert(0, (0, "Stata/SE 17"))
            if (key, 3, "1") in data:
                engines.insert(0, (3, "Stata/SE 14"))
        for i, (build, engine) in enumerate(engines):
            cells = [ms(data[key, build, mode]) if build in (1, 2) or mode == "1" else "—" for mode in MODES]
            lines.append("| " + " | ".join([name if i == 0 else "", engine, *cells]) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", nargs="?", type=Path)
    parser.add_argument("workloads", nargs="?", type=Path)
    parser.add_argument("--snapshot", type=Path, help="published four-way timings in JSON")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/images"))
    parser.add_argument("--tables", type=Path, help="also write the Markdown tables for all thread limits")
    parser.add_argument("--rust-only", action="store_true", help="limit the Markdown tables to the two Rust builds")
    args = parser.parse_args()
    if args.rust_only and not args.tables:
        parser.error("--rust-only requires --tables")
    if args.snapshot:
        if args.fits or args.workloads:
            parser.error("supply --snapshot or both benchmark CSVs")
        sections = list(published(args.snapshot))
    else:
        if not (args.fits and args.workloads):
            parser.error("supply --snapshot or both benchmark CSVs")
        fits, workloads = read(args.fits, True), read(args.workloads, False)
        sections = [(title, items, fits if items is FITS else workloads) for title, items in GROUPS.items()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tables = []
    for title, items, data in sections:
        rows = list(values(data, items, "auto"))
        tables.append(f"## {title}\n\n" + table(data, items, rust_only=args.rust_only))
        slug = title.lower().replace(" ", "-")
        for mobile in (False, True):
            filename = f"mp-performance-{slug}" + ("-mobile" if mobile else "") + ".svg"
            draw(args.out_dir / filename, title, rows, mobile)
    if args.tables:
        args.tables.write_text("\n\n".join(tables) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
