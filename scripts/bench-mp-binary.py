#!/usr/bin/env python3
"""Benchmark Rustata, Rustata/MP and optionally Stata/SE 17 on Logit and Probit."""

import argparse
import csv
import hashlib
from itertools import permutations
import os
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

FLOW = runpy.run_path(str(Path(__file__).with_name("bench-mp-workflows.py")))
BENCH = FLOW["BENCH"]
MODELS = list(BENCH["commands"](3))
LAYOUTS = {"logit": ["logit"], "probit": ["probit"], "pair": ["logit", "probit"], "full": MODELS}


def schedule(modes, rounds, builds):
    orders = list(permutations(b for b in builds if b != "stata17"))
    for r in range(rounds):
        shift = r % len(modes)
        for j, t in enumerate(modes[shift:] + modes[:shift]):
            layouts = list(LAYOUTS)
            if (r + j) % 2:
                layouts.reverse()
            for layout in layouts:
                offset = modes.index(t) + list(LAYOUTS).index(layout)
                yield r + 1, t, layout, orders[(r + offset) % len(orders)]
    # SE has a single processor setting. Run its four layouts once per
    # round, independently of the number of Rust thread configurations.
    if "stata17" in builds:
        for r in range(rounds):
            for layout in (reversed(LAYOUTS) if r % 2 else LAYOUTS):
                yield r + 1, 1, layout, ("stata17",)


def run(args, data):
    builds = {"upstream": FLOW["release"](args.upstream)}
    # Preserve the CSV and matrix keys used by the three-build benchmarks.
    mp = "after" if args.before else "mp"
    if args.before:
        builds["before"] = FLOW["release"](args.before)
    builds[mp] = FLOW["release"](args.mp)
    if args.stata17:
        builds["stata17"] = (args.stata17, "")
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
    for r, t, layout, order in schedule(modes, args.rounds, builds):
        settings = SimpleNamespace(models=LAYOUTS[layout], pin=True)
        for i, b in enumerate(order, start=1):
            binary, digest = builds[b]
            profile = FLOW["Profile"]()
            version = "17.0" if b == "stata17" else None
            blocks, cpus = BENCH["measure"](
                binary, data, args.rows, args.columns, settings, t, version,
                "auto" if b in ("before", mp) else None, runner=profile,
            )
            if cpus != (t or len(os.sched_getaffinity(0))):
                raise ValueError(f"Unexpected session limit: {b}, {t}, {cpus}")
            times, hashes = {}, {}
            for m, block in zip(settings.models, blocks, strict=True):
                result = block[:, :-1]
                raw = result.tobytes()
                # Require exact repeatability within each implementation.
                # Stata and the Rust solvers can differ in their last bits.
                if reference.setdefault((version, m), raw) != raw:
                    raise ValueError(f"Numerical mismatch: round {r}, {b}, {t}, {layout}, {m}")
                if version:
                    error = abs(result - values[mp, m]) / np.maximum(1, abs(result))
                    tolerance = 1e-12 if m in ("logit", "probit") else 1e-10
                    if error.max() > tolerance:
                        raise ValueError(f"{m} differs from Stata/SE 17 by {error.max():.3g} (scaled)")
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
    parser.add_argument("upstream")
    parser.add_argument("before", nargs="?", help="optional additional MP release build")
    parser.add_argument("mp")
    parser.add_argument("--stata17", metavar="PATH", help="also time a licensed Stata/SE 17 on one CPU")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 8, 16, 32])
    parser.add_argument("--rounds", type=int, default=6, help="six rounds balance either two or three Rust builds")
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--columns", type=int, default=100)
    parser.add_argument("--panel", type=Path, help="existing synthetic data from bench-mp-estimation")
    parser.add_argument("--matrices", type=Path, help="save coefficient and covariance matrices as NPZ")
    args = parser.parse_args()
    if not sys.platform.startswith("linux") or sys.version_info < (3, 11):
        parser.error("requires Linux and Python 3.11 or later")
    if args.stata17:
        path = shutil.which(args.stata17)
        if not path:
            parser.error(f"Stata/SE 17 executable not found: {args.stata17}")
        args.stata17 = Path(path).absolute()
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
