#!/usr/bin/env python3
"""Compare three release builds on Logit and Probit. Requires Linux, NumPy and pandas."""

import argparse
import csv
import hashlib
from itertools import permutations
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

FLOW = runpy.run_path(str(Path(__file__).with_name("bench-mp-workflows.py")))
BENCH = FLOW["BENCH"]
MODELS = list(BENCH["commands"](3))
LAYOUTS = {"logit": ["logit"], "probit": ["probit"], "pair": ["logit", "probit"], "full": MODELS}
BUILDS = ("upstream", "before", "after")


def schedule(modes, rounds):
    orders = list(permutations(BUILDS))
    for r in range(rounds):
        shift = r % len(modes)
        for j, t in enumerate(modes[shift:] + modes[:shift]):
            layouts = list(LAYOUTS)
            if (r + j) % 2:
                layouts.reverse()
            for layout in layouts:
                offset = modes.index(t) + list(LAYOUTS).index(layout)
                yield r + 1, t, layout, orders[(r + offset) % len(orders)]


def run(args, data):
    builds = {b: FLOW["release"](getattr(args, b)) for b in BUILDS}
    modes = [*args.threads, None]
    reference, values = {}, {}
    with data.open("rb") as stream:
        panel = hashlib.file_digest(stream, "sha256").hexdigest()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow([
        "round", "order", "build", "source_sha256", "panel_sha256", "n", "k", "mode", "processors",
        "layout", "fit_ms", "wall_ms", "peak_rss_kib", "minor_faults", "major_faults",
        *[m + "_ms" for m in MODELS], *[m + "_sha256" for m in MODELS],
    ])
    for r, t, layout, order in schedule(modes, args.rounds):
        settings = SimpleNamespace(models=LAYOUTS[layout], pin=True)
        for i, b in enumerate(order, start=1):
            binary, digest = builds[b]
            profile = FLOW["Profile"]()
            blocks, cpus = BENCH["measure"](
                binary, data, args.rows, args.columns, settings, t, None,
                None if b == "upstream" else "auto", runner=profile,
            )
            if cpus != (t or len(os.sched_getaffinity(0))):
                raise ValueError(f"Unexpected session limit: {b}, {t}, {cpus}")
            times, hashes = {}, {}
            for m, block in zip(settings.models, blocks, strict=True):
                result = block[:, :-1]
                raw = result.tobytes()
                if reference.setdefault(m, raw) != raw:
                    raise ValueError(f"Numerical mismatch: round {r}, {b}, {t}, {layout}, {m}")
                if (b, m) not in values:
                    values[b, m] = result.copy()
                times[m] = block[0, -1] * 1000
                hashes[m] = hashlib.sha256(raw).hexdigest()
            writer.writerow([
                r, i, b, digest, panel, args.rows, args.columns, t or "auto", cpus, layout,
                f"{sum(times.values()):.6f}", f"{profile.wall_ms:.6f}", profile.peak_kib,
                profile.minor, profile.major, *[times.get(m, "") for m in MODELS],
                *[hashes.get(m, "") for m in MODELS],
            ])
            sys.stdout.flush()
    if args.matrices:
        np.savez(args.matrices, **{b + "_" + m: v for (b, m), v in values.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for b in BUILDS:
        parser.add_argument(b)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 8, 16, 32])
    parser.add_argument("--rounds", type=int, default=6, help="use multiples of six for balanced order")
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--columns", type=int, default=100)
    parser.add_argument("--panel", type=Path, help="existing synthetic data from bench-mp-estimation")
    parser.add_argument("--matrices", type=Path, help="save coefficient and covariance matrices as NPZ")
    args = parser.parse_args()
    if not sys.platform.startswith("linux") or sys.version_info < (3, 11):
        parser.error("requires Linux and Python 3.11 or later")
    if args.rows <= 0 or args.rows % 20 or args.columns < 3 or args.rounds <= 0:
        parser.error("use positive rounds, a positive multiple of 20 rows and at least three columns")
    if (len(set(args.threads)) != len(args.threads) or min(args.threads) <= 0
            or max(args.threads) > len(os.sched_getaffinity(0))):
        parser.error("choose distinct positive thread counts within the available processor count")
    with tempfile.TemporaryDirectory() as folder:
        data = Path(folder) / "panel.dta"
        if args.panel:
            data.symlink_to(args.panel.resolve(strict=True))
        else:
            BENCH["panel"](data, args.rows, args.columns)
        run(args, data)


if __name__ == "__main__":
    main()
