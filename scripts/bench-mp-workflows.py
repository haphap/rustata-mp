#!/usr/bin/env python3
"""Pair upstream Rustata and Rustata/MP release builds in fresh Linux processes and in multi-fit sessions."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

# Use exactly the inputs, commands, timers and numerical extraction of the README.
BENCH = runpy.run_path(str(Path(__file__).with_name("bench-mp-estimation.py")))
MODELS = list(BENCH["commands"](3))


class Profile:
    """Collect the high-water mark of one child, including short-lived allocations."""

    def __call__(self, argv, *, cwd, env, timeout, stdout, stderr, check):
        # Never block on a full pipe. Only automatic runs need the CLI's stdout.
        with tempfile.TemporaryFile() as log:
            sink = log if stdout == subprocess.PIPE else stdout
            start = time.monotonic_ns()
            with subprocess.Popen(argv, cwd=cwd, env=env, stdout=sink, stderr=stderr) as child:
                try:
                    deadline = time.monotonic() + timeout
                    while True:
                        pid, status, usage = os.wait4(child.pid, os.WNOHANG)
                        if pid:
                            break
                        if time.monotonic() >= deadline:
                            raise subprocess.TimeoutExpired(argv, timeout)
                        time.sleep(0.001)
                    child.returncode = os.waitstatus_to_exitcode(status)
                except BaseException:
                    child.kill()
                    raise
                self.wall_ms = (time.monotonic_ns() - start) / 1e6
                self.peak_kib = usage.ru_maxrss
                self.minor = usage.ru_minflt
                self.major = usage.ru_majflt
                log.seek(0)
                result = subprocess.CompletedProcess(argv, child.returncode, log.read())
                if check:
                    result.check_returncode()
                return result


def release(path):
    path = Path(shutil.which(path) or path).absolute()
    info = json.loads(subprocess.check_output([path, "__build-fingerprint"]))
    if (info["profile"], info["opt_level"]) != ("release", "3"):
        raise ValueError(f"{path} is not a standard release build")
    return path, info["source_sha256"]


def schedule(models, modes, rounds, layout):
    # Keep each pair adjacent. Rotate processor limits and reverse both build
    # and layout order between rounds. Never reorder fits inside a workflow.
    layouts = [] if layout == "workflow" else [[key] for key in models]
    if layout != "single":
        layouts.append(models)
    for r in range(rounds):
        for j, mode in enumerate(modes[r % len(modes):] + modes[:r % len(modes)]):
            for i in (reversed(range(len(layouts))) if (r + j) % 2 else range(len(layouts))):
                pair = ("before", "after")
                if (r + i + modes.index(mode)) % 2:
                    pair = pair[::-1]
                yield r + 1, mode, layouts[i], pair


def run(args, data, builds, modes):
    reference = {}
    with data.open("rb") as f:
        panel_hash = hashlib.file_digest(f, "sha256").hexdigest()
    writer = csv.writer(sys.stdout)
    writer.writerow(["round", "order", "build", "source_sha256", "panel_sha256", "n", "k",
                     "mode", "processors", "layout", "models", "fit_ms", "wall_ms",
                     "peak_rss_kib", "minor_faults", "major_faults",
                     *[f"{name}_ms" for name in args.models],
                     *[f"{name}_sha256_b_v" for name in args.models]])
    for r, mode, group, pair in schedule(args.models, modes, args.rounds, args.layout):
        layout = "single" if len(group) == 1 else "workflow"
        settings = SimpleNamespace(models=group, pin=True)
        for pos, build in enumerate(pair, start=1):
            binary, digest = builds[build]
            profile = Profile()
            blocks, threads = BENCH["measure"](
                binary, data, args.rows, args.columns, settings, mode, None,
                "auto" if build == "after" else None, runner=profile,
            )
            if mode is None and threads != len(os.sched_getaffinity(0)):
                raise RuntimeError(f"Unexpected automatic processor limit: {threads}")
            times, hashes = {}, {}
            for model, block in zip(group, blocks, strict=True):
                # Exclude repeated timer values. Include signed zeros and both
                # halves of the covariance matrix, in the original stripe order.
                raw = block[:, :-1].tobytes()
                if raw != reference.setdefault(model, raw):
                    raise ValueError(f"Result mismatch: {r}, {mode}, {group}, {build}, {model}")
                hashes[model] = hashlib.sha256(raw).hexdigest()
                times[model] = block[0, -1] * 1000
            writer.writerow([r, pos, build, digest, panel_hash, args.rows, args.columns,
                             mode or "auto", threads, layout, "+".join(group),
                             f"{sum(times.values()):.6f}", f"{profile.wall_ms:.6f}",
                             profile.peak_kib, profile.minor, profile.major,
                             *[f"{times[k]:.6f}" if k in times else "" for k in args.models],
                             *[hashes.get(k, "") for k in args.models]])
            sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--columns", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 8, 16, 32])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=BENCH["DEFAULT_MODELS"])
    parser.add_argument("--layout", choices=["both", "single", "workflow"], default="both")
    parser.add_argument("--panel", type=Path, help="reuse a synthetic panel from bench-mp-estimation")
    args = parser.parse_args()
    if not sys.platform.startswith("linux") or sys.version_info < (3, 11):
        parser.error("Linux with Python 3.11+ required")
    if args.rows <= 0 or args.rows % 20 or args.columns < 3 or args.rounds < 1:
        parser.error("use positive rounds, a positive multiple of 20 rows and at least 3 columns")
    if len(set(args.models)) != len(args.models):
        parser.error("choose distinct models")
    if args.layout != "single" and len(args.models) < 2:
        parser.error("workflows need at least two models")
    if (len(set(args.threads)) != len(args.threads) or min(args.threads) < 1
            or max(args.threads) > len(os.sched_getaffinity(0))):
        parser.error("use distinct positive thread limits within the available CPU count")
    builds = {"before": release(args.baseline), "after": release(args.candidate)}
    modes = [*args.threads, None]
    with tempfile.TemporaryDirectory() as td:
        if args.panel:
            # Link into our own working directory so the source can be read-only.
            data = Path(td) / "panel.dta"
            data.symlink_to(args.panel.resolve(strict=True))
        else:
            data = Path(td) / "panel.dta"
            BENCH["panel"](data, args.rows, args.columns)
        run(args, data, builds, modes)


if __name__ == "__main__":
    main()
