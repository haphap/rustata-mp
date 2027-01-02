#!/usr/bin/env python3
"""Compare Rustata builds and optionally Stata/SE on synthetic data. Write one CSV row per run."""

import argparse
import csv
import math
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile

MATA = "clear all\nquietly set obs 1\n"
LOOP = """mata:
real scalar mp_row(real scalar i) {
    real scalar j, s
    s=0
    for (j=1; j<=i; j++) s=s+sqrt(i*j)
    return(s)
}
real scalar mp_sum(real scalar n) {
    real scalar i, total
    total=0
    for (i=1; i<=n; i++) total=total+mp_row(i)
    return(total)
}
end
"""
# Outer iterations -> (warm-up calls, timed calls) for the release builds.
LOOP_BATCHES = {
    400: (12, 240), 800: (12, 104), 1600: (12, 48), 3200: (8, 20),
    6400: (8, 12), 9600: (6, 8), 12800: (6, 6),
}
# One large loop already takes seconds on SE. In the dedicated comparison,
# warm up once and time at least about half a second per Stata batch.
SE_LOOP_REPS = {400: 120, 800: 32, 1600: 8, 3200: 2, 6400: 1, 9600: 1, 12800: 1}
LOOP_ROUNDS = 17
SE_LOOP_ROUNDS = 5
DATA = """clear all
quietly set obs 262147
quietly generate double id = _n
quietly generate double k = mod(_n*65537, 262147)
quietly generate double x = mod(_n, 1031)/1031
quietly generate double z = mod(_n, 7993)/7993
quietly generate double y = 4 + 2*x - z + mod(_n, 23)/23
"""


def square(n, reps):
    setup = f"mata: L=(1::{n})*(1..{n})\nmata: A=mod(L,61)\nmata: B=mod(L,47)\n"
    return f"square{n}", MATA + setup, "mata: C=A*B\n", reps, ""


def workloads(square_sizes=None, *, for_stata=False):
    """Yield a name, setup, timed operation, repeat count and untimed result capture."""
    # The separate five-product benchmark supplies the 1024 row in the scaling chart.
    sizes = square_sizes or (64, 128, 256, 512, 1024, 2048, 4096)
    # Batch small products to amortize timer resolution, including custom sizes.
    batches = [(64, 256, 4096), (128, 128, 512), (256, 32, 64), (512, 8, 12), (1025, 3, 3)]
    for n in sizes:
        if square_sizes is None and not for_stata and n == 1024:
            continue
        reps = next((se if for_stata else cli for limit, cli, se in batches if n <= limit), 1)
        yield square(n, reps)
    if square_sizes is not None:
        return

    # All three shapes use 512**3 scalar multiplications.
    for name, n, k, m in [
        ("tall", 4096, 128, 256),
        ("wide", 256, 128, 4096),
        ("long_dot", 128, 8192, 128),
    ]:
        setup = f"mata: A=mod((1::{n})*(1..{k}),61)\nmata: B=mod((1::{k})*(1..{m}),47)\n"
        yield name, MATA + setup, "mata: C=A*B\n", 8, ""

    design = MATA + "mata: X=mod((1::32768)*(1..32),113):-56\n"
    yield "cross", design, "mata: C=X'*X\n", 8, ""
    yield "predict", design + "mata: b=(1::32)\n", "mata: C=X*b\n", 32, ""
    for n, (_, reps) in LOOP_BATCHES.items():
        yield f"loop{n}", MATA + LOOP, f"mata: C=mp_sum({n})\n", reps, ""
    yield "sort", DATA, "sort k\nsort id\n", 4, (
        'assert id == _n\nassert k == mod(id*65537, 262147)\nmata: C=st_data(.,("id","k"))\n'
    )
    yield "ols", DATA, "quietly regress y x z\n", 128, 'mata: C=st_matrix("e(b)")\n'


def stata_workloads(square_sizes=None):
    # Amortize Stata's millisecond timer resolution on short operations.
    # The full workload comparison uses the same batches for each engine.
    repeat = {
        "tall": 12, "wide": 12, "long_dot": 12, "cross": 16, "predict": 128,
        "sort": 3,
    }
    for name, setup, op, reps, capture in workloads(square_sizes, for_stata=True):
        yield name, setup, op, repeat.get(name, reps), capture


def run_stata(binary, version, path):
    # Use run to suppress command echo. Read only the numeric sidecar.
    (path / "driver.do").write_text(
        "assert c(SE) == 1 & c(MP) == 0 & c(processors) == 1\n"
        f"assert c(stata_version) == {version}\n"
        'run bench.do\n'
        'mata: fh=fopen("measurement.bin","w")\n'
        'mata: fbufput(bufio(),fh,"%8z",(st_numscalar("seconds"),st_numscalar("check")))\n'
        'mata: fclose(fh)\n',
        encoding="utf-8",
    )
    subprocess.run(
        [str(binary), "-b", "do", "driver.do"], cwd=path, timeout=600, check=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    output = path / "measurement.bin"
    if not output.is_file():
        raise RuntimeError(f"Expected Stata/SE {version} with one processor and a completed run")
    return struct.unpack("<dd", output.read_bytes())


def run(binary, threads, case, stata_version=None, *, upstream_auto=False, warmups=None):
    name, setup, op, reps, capture = case
    # A two-predictor fit can take less than a millisecond. Warm the worker
    # pool before comparing steady-state times across fresh processes.
    if warmups is None:
        warmups = 64 if name == "ols" else 1
        if name.startswith("loop"):
            warmups = LOOP_BATCHES[int(name.removeprefix("loop"))][0]
    source = (
        setup + op * warmups + "timer clear 1\ntimer on 1\n" + op * reps + "timer off 1\n"
        + capture + 'mata: st_numscalar("seconds",timer_value(1)[1])\n'
        'mata: st_numscalar("check",sum(C))\n'
    )
    if stata_version is None:
        source += (
            'display "THREADS " c(processors)\n'
            'display "TIME " %21.12f scalar(seconds)\n'
            'display "CHECK " %24.17g scalar(check)\n'
        )
        if threads is None and not upstream_auto:
            source += 'display "MODE " c(mpthreads_setting)\ndisplay "LIMIT " c(mpthreads)\n'
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "bench.do").write_text(source, encoding="utf-8")
        if stata_version is not None:
            seconds, check = run_stata(binary, stata_version, path)
        else:
            env = dict(os.environ, HOME=tmp, RUSTATA_STATE_ROOT=str(path / "state"))
            for key in ("RUSTATA_THREADS", "RAYON_NUM_THREADS", "RUSTATA_MP_THREADS"):
                env.pop(key, None)
            limit = "auto" if threads is None else str(threads)
            options = [] if upstream_auto else ["--threads", limit]
            result = subprocess.run(
                [str(binary), "run", "--offline", *options, "bench.do"],
                cwd=path, env=env, capture_output=True, text=True, timeout=600,
            )
            fields = dict(re.findall(r"^(THREADS|TIME|CHECK|MODE|LIMIT) +(\S+)", result.stdout, re.M))
            if result.returncode or not {"THREADS", "TIME", "CHECK"} <= fields.keys():
                raise RuntimeError(f"{binary} {name}: {result.stderr} {result.stdout[-500:]}")
            if threads is None:
                threads = int(fields["THREADS"])
                mp_auto = fields.get("MODE") == "auto" and fields.get("LIMIT") == str(threads)
                if threads < 1 or not (upstream_auto or mp_auto):
                    raise RuntimeError(f"{name}: unexpected automatic settings {fields}")
            elif fields["THREADS"] != str(threads):
                raise RuntimeError(f"{name}: expected {threads} threads, got {fields['THREADS']}")
            seconds, check = float(fields["TIME"]), float(fields["CHECK"])
    ms = seconds * 1000 / reps
    if not math.isfinite(ms) or ms <= 0 or not math.isfinite(check):
        raise ValueError(f"{name}: invalid timing or checksum {seconds}, {check}")
    return ms, check, threads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path, nargs="?", help="omit for --mp-auto-only")
    parser.add_argument("mp", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--stata-workloads", action="store_true",
        help="use the Stata comparison workloads for both Rustata builds, without Stata",
    )
    mode.add_argument(
        "--mp-auto-only", action="store_true",
        help="run just Rustata/MP on the Stata workloads with --threads auto",
    )
    parser.add_argument("--threads", type=int, nargs="+")
    mode.add_argument(
        "--stata-se", nargs=2, metavar=("STATA14", "STATA17"),
        help="include Stata/SE 14.2 and 17.0 at one thread",
    )
    mode.add_argument("--stata17", metavar="PATH",
                      help="include Stata/SE 17 on one CPU, upstream Default and MP Auto")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument(
        "--loops-only", action="store_true",
        help="benchmark the seven Mata loops, including Default and Auto",
    )
    subset.add_argument(
        "--square-sizes", type=int, nargs="+", metavar="N",
        help="run only the selected square products, e.g. 2048 4096 or 1023 1024 1025",
    )
    parser.add_argument(
        "--rounds", type=int,
        help="override rounds for all engines (default 15, 17 for loops, 5 for SE with "
             "--loops-only, 24 for OLS, 5 for 4096 × 4096)",
    )
    parser.add_argument("--pin", action="store_true", help="use the first N allowed CPUs on Linux")
    args = parser.parse_args()
    if args.mp_auto_only:
        if args.upstream or args.threads or args.stata_se or args.pin:
            parser.error("--mp-auto-only needs the MP binary without an upstream binary or CPU limits")
    elif not args.upstream:
        parser.error("provide both the upstream and MP binaries")
    full_grid = bool(args.stata17) or (args.loops_only and not args.mp_auto_only)
    if args.threads is None:
        args.threads = [1] if args.stata_se else [1, 8, 32]
        if full_grid:
            args.threads = [1, 8, 16, 32]
    if len(args.threads) != len(set(args.threads)):
        parser.error("thread limits must be distinct")
    if (args.stata17 or args.stata_se) and 1 not in args.threads:
        parser.error("include 1 in the thread list for the Stata reference")
    if args.stata_se and not args.loops_only and args.threads != [1]:
        parser.error("--stata-se requires a single thread for all engines")
    if args.square_sizes:
        if min(args.square_sizes) < 1 or len(set(args.square_sizes)) != len(args.square_sizes):
            parser.error("square sizes must be distinct positive integers")
    if (args.rounds is not None and args.rounds < 1) or min(args.threads) < 1:
        parser.error("rounds and thread counts must be positive")
    if args.pin and not hasattr(os, "sched_setaffinity"):
        parser.error("--pin requires sched_setaffinity")
    cpus = sorted(os.sched_getaffinity(0)) if args.pin else []
    if args.pin and max(args.threads) > len(cpus):
        parser.error("fewer CPUs available than requested")
    if args.mp_auto_only:
        builds = [("Rustata/MP auto", args.mp.resolve(), None)]
    else:
        builds = [
            ("Rustata", args.upstream.resolve(), None),
            ("Rustata/MP", args.mp.resolve(), None),
        ]
    stata = [(args.stata17, "17.0")] if args.stata17 else zip(args.stata_se or (), ("14.2", "17.0"))
    for command, version in stata:
        exe = shutil.which(command)
        if exe is None:
            parser.error(f"Stata executable not found: {command}")
        builds.append((f"Stata/SE {version}", Path(exe).absolute(), version))
    use_stata_cases = args.stata_se or args.stata_workloads or args.mp_auto_only or args.stata17
    cases = (stata_workloads if use_stata_cases else workloads)(args.square_sizes)
    limits = [None] if args.mp_auto_only else args.threads
    if full_grid:
        limits = [*limits, None]
    pairs = []
    for case in cases:
        if args.loops_only and not case[0].startswith("loop"):
            continue
        default = {"square4096": 5, "ols": 24}.get(case[0], 15)
        if case[0].startswith("loop"):
            default = LOOP_ROUNDS
        count = args.rounds or default
        pairs.extend((case, n, count) for n in limits)
    rounds = max(count for _, _, count in pairs)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["round", "workload", "threads", "build", "repetitions", "ms", "checksum"])
    rng = random.Random(745713)
    checks = {}
    for rd in range(1, rounds + 1):
        rng.shuffle(pairs)
        for case, n, count in pairs:
            if rd > count:
                continue
            if args.pin:
                os.sched_setaffinity(0, cpus if n is None else cpus[:n])
            rng.shuffle(builds)
            for label, binary, version in builds:
                if version and n != 1:
                    continue
                reps = case[3]
                if version and args.loops_only:
                    if rd > (args.rounds or SE_LOOP_ROUNDS):
                        continue
                    name, setup, op, _, capture = case
                    reps = SE_LOOP_REPS[int(name.removeprefix("loop"))]
                    batch = (name, setup, op, reps, capture)
                    ms, check, actual = run(binary, n, batch, version, warmups=1)
                elif full_grid and n is None:
                    ms, check, actual = run(binary, n, case, upstream_auto=label == "Rustata")
                    label += " default" if label == "Rustata" else " auto"
                else:
                    ms, check, actual = run(binary, n, case, version)
                reference = checks.setdefault(case[0], check)
                # The ordered loop totals must round-trip exactly, including from Rustata's display.
                if case[0].startswith("loop"):
                    matches = check.hex() == reference.hex()
                else:
                    matches = math.isclose(check, reference, rel_tol=1e-12, abs_tol=1e-12)
                if not matches:
                    raise ValueError(f"{case[0]}: {check} differs from {reference}")
                writer.writerow([rd, case[0], actual, label, reps, f"{ms:.9f}", check])
                if full_grid:
                    sys.stdout.flush()
        sys.stdout.flush()
        print(f"Completed round {rd}/{rounds}", file=sys.stderr)


if __name__ == "__main__":
    main()
