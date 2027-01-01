#!/usr/bin/env python3
"""Draw the README regression charts from bench-mp-estimation.py CSV output."""

import argparse
import csv
from html import escape
import math
from pathlib import Path
from statistics import median


MODELS = {"ols": "OLS", "cluster": "Clustered OLS", "fe": "Fixed effects",
          "iv": "IV / 2SLS", "logit": "Logit"}
THREADS = ("1", "8", "16", "32", "auto")
PANELS = {100_000: "100k", 1_000_000: "1m", 10_000_000: "10m"}
STYLE = """
text { font: 14px Inter, -apple-system, "Segoe UI", Arial, sans-serif; fill: #21242c }
.title { font-size: 18px; font-weight: 700 }
.model { font-size: 15px; font-weight: 700 }
.small { font-size: 13px; font-weight: 600 }
.num { font: 600 15px "JetBrains Mono", "Liberation Mono", monospace }
.note { font-size: 13px; fill: #505968 }
.paper { fill: #fbfaf6 }
.band { fill: #eeeee8 }
.tint { fill: #f5ece3 }
.line { fill: #dfe2e1 }
.se14 { fill: #75518c }
.se17 { fill: #087466 }
.rust { fill: #1e4da0 }
.mp { fill: #b43218 }
@media (prefers-color-scheme: dark) {
  text { fill: #f5f5ef }
  .note { fill: #c3ccda }
  .paper { fill: #191e25 }
  .band { fill: #252b35 }
  .tint { fill: #352620 }
  .line { fill: #414852 }
  .se14 { fill: #d8baff }
  .se17 { fill: #78debf }
  .rust { fill: #93baff }
  .mp { fill: #ffa28b }
}
"""


def read_runs(path):
    times, limits = {}, set()
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            key = int(row["n"]), int(row["k"]), row["model"]
            channel = row["build"]
            if channel.endswith(" auto"):
                limits.add(int(row["threads"]))
            elif channel in ("baseline", "candidate"):
                channel += " " + row["threads"]
            sample = times.setdefault(key, {}).setdefault(channel, {})
            run, ms = int(row["round"]), float(row["ms"])
            if run in sample or not math.isfinite(ms) or ms <= 0:
                raise ValueError(f"Duplicate or invalid measurement for {key}, {channel}, run {run}")
            sample[run] = ms
    if len(limits) != 1:
        raise ValueError("Expected a common detected limit for the two automatic runs")
    return times, limits.pop()


def timings(times, n, k, model, rounds):
    sample = times[n, k, model]

    def value(channel):
        return median(sample[channel][i] for i in range(1, rounds + 1))

    stata = value("SE14.2"), value("SE17.0")
    upstream = [value(f"baseline {t}") for t in THREADS]
    mp = [value("MP auto" if t == "auto" else f"candidate {t}") for t in THREADS]
    return stata, upstream, mp


def label(ms):
    return f"{ms:,.0f}" if ms >= 1000 else f"{ms:.1f}" if ms >= 100 else f"{ms:.2f}"


def draw(path, times, n, limit, mobile, headline):
    width = 390 if mobile else 880
    rounds = len(times[n, 100, "ols"]["SE14.2"]) if headline else 1
    count = f"Median of {rounds} runs" if rounds > 1 else "One run"
    title = f"{n:,} observations" + (" · 100 regressors" if headline else "")
    rows = []

    def rect(x, y, w, h, style):
        rows.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" class="{style}"/>')

    def text(x, y, value, style, anchor="middle"):
        rows.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" class="{style}">'
                    f'{escape(value)}</text>')

    def headings(y):
        for i, name in enumerate(THREADS):
            text(centers[i], y, name, "small")
        text(11 if mobile else 293, y, "Threads", "note", "start")

    def engine(y, values, name, color, scale):
        text(11 if mobile else 293, y, name, "small " + color, "start")
        for x, ms in zip(centers, values, strict=True):
            text(x, y, label(ms), "num " + color)
            rect(x - bar // 2, y + 5, bar, 4, "line")
            rect(x - bar // 2, y + 5, bar * ms / scale, 4, color)

    if mobile:
        centers, bar = [106 + 62 * i for i in range(5)], 52
        text(11, 23, title, "model", "start")
        text(11, 44, f"{count}  ·  ms per fit  ·  Stata/SE on one core", "note", "start")
        y = 56
    else:
        centers, bar = [422 + 101 * i for i in range(5)], 78
        text(16, 31, title, "title", "start")
        text(width - 16, 30, f"{count}  ·  milliseconds per fit", "note", "end")
        rect(0, 48, width, 36, "band")
        text(16, 71, "Model", "small", "start")
        text(145, 71, "Stata/SE · 1 core", "small", "start")
        headings(71)
        y = 84

    for k in ([100] if headline else [10, 50, 100]):
        if not headline:
            rect(0, y, width, 32, "band")
            text(12, y + 22, f"{k} regressors", "model", "start")
            y += 32
        for model, name in MODELS.items():
            stata, upstream, mp = timings(times, n, k, model, rounds)
            scale = max(*upstream, *mp)
            ratio = f"Auto {upstream[-1] / mp[-1]:.2f}×"
            if mobile:
                rect(0, y, width, 31, "band")
                text(11, y + 21, name, "model", "start")
                text(377, y + 21, ratio, "small", "end")
                text(11, y + 51, "SE 14.2", "small se14", "start")
                text(175, y + 51, label(stata[0]), "num se14", "end")
                text(207, y + 51, "SE 17.0", "small se17", "start")
                text(377, y + 51, label(stata[1]), "num se17", "end")
                rect(324, y + 60, 61, 87, "tint")
                headings(y + 77)
                first, height = y + 100, 154
            else:
                first, height = y + 26, 76
                rect(776, y, 100, height, "tint")
                text(16, first, name, "model", "start")
                text(16, first + 31, ratio, "note", "start")
                for j, (version, color) in enumerate([("14.2", "se14"), ("17.0", "se17")]):
                    text(145, first + 31 * j, version, "small " + color, "start")
                    text(260, first + 31 * j, label(stata[j]), "num " + color, "end")
                rect(275, y + 10, 1, height - 20, "line")
                rect(8, y + height - 1, width - 16, 1, "line")
            engine(first, upstream, "Rustata", "rust", scale)
            engine(first + 31, mp, "MP" if mobile else "Rustata/MP", "mp", scale)
            y += height
    note = f"Auto · {limit} threads available"
    ratio_note = "Auto speedup = Rustata time ÷ MP time"
    if mobile:
        text(11, y + 17, note + "  ·  MP = Rustata/MP", "note", "start")
        text(11, y + 37, ratio_note, "note", "start")
        text(11, y + 57, "Shorter bars are faster. Scale varies by model.", "note", "start")
        y += 72
    else:
        text(16, y + 24, note + "    ·    " + ratio_note, "note", "start")
        text(width - 16, y + 24, "Shorter bars are faster. Scale varies by model.", "note", "end")
        y += 40
    desc = (f"{count} in milliseconds. Stata/SE 14.2 and 17.0 on one core. Rustata and Rustata/MP "
            f"at 1, 8, 16 and 32 threads, and automatic runs with a limit of {limit}. "
            "Only Rust times have bars, on one linear scale per model and sample size.")
    css = STYLE + (".num { font-size: 12px }\n.small { font-size: 12px }" if mobile else "")
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{y}" '
        f'viewBox="0 0 {width} {y}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title>', f'<desc id="desc">{desc}</desc>',
        f'<style>{css}</style>', f'<rect class="paper" width="{width}" height="{y}" rx="9"/>',
        *rows, "</svg>",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headline", type=Path, help="1M rows by 100 regressors, all rounds")
    parser.add_argument("--grid", type=Path,
                        help="nine panels, using round one from --headline for the shared panel")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/images"))
    args = parser.parse_args()
    if not (args.headline or args.grid):
        parser.error("provide --headline, --grid or both")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.headline:
        focus, focus_limit = read_runs(args.headline)
        for model in MODELS:
            sample = focus[1_000_000, 100, model]
            rounds = len(focus[1_000_000, 100, "ols"]["SE14.2"])
            if any(set(runs) != set(range(1, rounds + 1)) for runs in sample.values()):
                parser.error(f"inconsistent round counts for {model}")
        for mobile in (False, True):
            name = "mp-estimation-mobile.svg" if mobile else "mp-estimation.svg"
            draw(args.out_dir / name, focus, 1_000_000, focus_limit, mobile, True)
    if args.grid:
        times, limit = read_runs(args.grid)
        if args.headline:
            if limit != focus_limit:
                parser.error("automatic limits differ between the headline and the grid")
            for model in MODELS:
                key = 1_000_000, 100, model
                times[key] = focus[key]
        for n, suffix in PANELS.items():
            for mobile in (False, True):
                name = f"mp-estimation-{suffix}" + ("-mobile" if mobile else "") + ".svg"
                draw(args.out_dir / name, times, n, limit, mobile, False)


if __name__ == "__main__":
    main()
