#!/usr/bin/env python3
"""Time estimators on synthetic panels. Requires NumPy and pandas for the driver only."""

import argparse
import csv
import hashlib
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd


def panel(path, n, k):
    """Twenty observations per firm. x1 shares a shock with y. z instruments x1."""
    rng = np.random.default_rng(20270101)

    def draw(count=n):
        return rng.integers(-12, 13, count, dtype=np.int8)

    z, u = draw(), draw()
    x1, x2, x3 = z + u, draw(), draw()
    firm = np.arange(n, dtype=np.int32) // 20 + 1
    y = 2 * x1.astype(np.int16) + x2 - x3 + u + draw() + draw(n // 20).repeat(20)
    p = 1 / (1 + np.exp(-(.04 * x1 + .03 * x2 - .02 * x3)))
    buy = (rng.random(n) < p).astype(np.int8)
    cols = dict(firm=firm, y=y, buy=buy, z=z, x1=x1, x2=x2, x3=x3)
    for j in range(4, k + 1):
        cols[f"x{j}"] = draw()
    pd.DataFrame(cols, copy=False).to_stata(path, write_index=False, version=118)


DEFAULT_MODELS = ["ols", "cluster", "fe", "iv", "logit"]


def commands(k):
    x = [f"x{i}" for i in range(1, k + 1)]
    rhs = " ".join(x)
    return {
        "ols": f"regress y {rhs}",
        "cluster": f"regress y {rhs}, vce(cluster firm)",
        "fe": f"xtreg y {rhs}, fe",
        "iv": f"ivregress 2sls y {' '.join(x[1:])} (x1 = z)",
        "logit": f"logit buy {rhs}, nolog",
        "probit": f"probit buy {rhs}, nolog",
    }


def do_file(n, k, models, threads, version):
    code = ["clear all", 'quietly use "data.dta", clear']
    if threads is None:
        code.append('display "AUTO_LIMIT " c(processors)')
    else:
        code.append(f"assert c(processors)=={threads}")
    if version:
        code.append(f"assert c(stata_version)=={version} & c(SE)==1")
    if "fe" in models:
        code.append("quietly xtset firm")
    for i, name in enumerate(models):
        code.extend([
            "timer clear 1", "timer on 1", "quietly " + commands(k)[name], "timer off 1",
            f'mata: R{i}=(st_matrix("e(b)") \\ st_matrix("e(V)"))',
            f"mata: R{i}=R{i},J(rows(R{i}),1,timer_value(1)[1])",
            f"assert e(N)=={n}",
        ])
        if name in ("logit", "probit"):
            code.append("assert e(converged)==1")
    blocks = " \\ ".join(f"R{i}" for i in range(len(models)))
    code.append(f"mata: results=({blocks})")
    if version:
        code.extend([
            'mata: fh=fopen("out.bin","w")',
            'mata: fbufput(bufio(),fh,"%8z",results)',
            "mata: fclose(fh)",
        ])
    else:
        code.extend([
            "clear", f"quietly set obs {(k + 2) * len(models)}",
            f'mata: idx=st_addvar("double","var":+strofreal(1..{k + 2}))',
            "mata: st_store(.,idx,results)", 'save "out.dta", replace',
        ])
    return "\n".join(code) + "\n"


def measure(binary, data, n, k, args, threads, version, limit, *, runner=subprocess.run):
    # Automatic detection must see the original affinity and no session override.
    auto = threads is None
    pin = args.pin and not auto
    with tempfile.TemporaryDirectory(dir=data.parent) as folder:
        wd = Path(folder)
        (wd / "data.dta").symlink_to(data)
        code = do_file(n, k, args.models, threads, version)
        (wd / "bench.do").write_text(code, encoding="utf-8")
        env = os.environ.copy()
        if version:
            (wd / "driver.do").write_text("run bench.do\n", encoding="utf-8")
            options = ["-b", "do", "driver.do"]
        else:
            env.update(HOME=folder, RUSTATA_STATE_ROOT=str(wd / "state"))
            for key in ("RUSTATA_THREADS", "RAYON_NUM_THREADS", "RUSTATA_MP_THREADS"):
                env.pop(key, None)
            options = ["run", "--offline"]
            if not auto:
                options.extend(["--threads", str(threads)])
            elif limit == "auto":
                options.extend(["--threads", "auto"])
            if limit and limit != "auto":
                options.extend(["--mp-threads", limit])
            options.append("bench.do")
        if pin:
            allowed = os.sched_getaffinity(0)
            os.sched_setaffinity(0, sorted(allowed)[:threads])
        try:
            proc = runner(
                [binary, *options], cwd=wd, env=env, timeout=2400, check=True,
                stdout=subprocess.PIPE if auto else subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        finally:
            if pin:
                os.sched_setaffinity(0, allowed)
        if auto:
            match = re.search(rb"^AUTO_LIMIT +([0-9]+)$", proc.stdout, re.M)
            if not match or int(match[1]) < 1:
                raise RuntimeError("Missing automatic session thread count")
            threads = int(match[1])
        if version:
            raw = np.fromfile(wd / "out.bin", dtype="<f8")
        else:
            raw = pd.read_stata(wd / "out.dta").to_numpy(dtype="<f8")
        blocks = raw.reshape(len(args.models), k + 2, k + 2)
        if not np.isfinite(blocks).all() or (blocks[:, 0, -1] <= 0).any():
            raise ValueError("Nonfinite result or insufficient timer resolution")
        return blocks, threads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", help="upstream or previous release binary")
    parser.add_argument("candidate")
    parser.add_argument("--stata-se", nargs=2, metavar=("STATA14", "STATA17"))
    parser.add_argument("--threads", type=int, nargs="+", default=[8], metavar="N",
                        help="one or more fixed session limits for both binaries (default 8)")
    parser.add_argument("--include-auto", action="store_true",
                        help="also run the candidate with --threads auto")
    parser.add_argument("--include-upstream-auto", action="store_true",
                        help="also run the baseline with no thread options")
    parser.add_argument("--check-bits", action="store_true",
                        help="require identical coefficient and covariance bits across Rust runs")
    parser.add_argument("--mp-threads", help=argparse.SUPPRESS)
    parser.add_argument("--upstream-scheduling", dest="mp_threads", action="store_const", const="1",
                        help="use upstream scheduling in the candidate for fixed-count diagnostics")
    parser.add_argument("--pin", action="store_true", help="use the first N allowed CPUs on Linux")
    parser.add_argument("--rows", type=int, nargs="+", default=[100_000, 1_000_000, 10_000_000])
    parser.add_argument("--columns", type=int, nargs="+", default=[10, 50, 100])
    parser.add_argument("--models", nargs="+", choices=list(commands(3)), default=DEFAULT_MODELS)
    parser.add_argument("--rounds", type=int, default=1, help="reverse build order on even rounds")
    args = parser.parse_args()
    if min(args.rounds, *args.threads) < 1 or min(args.columns) < 3:
        parser.error("positive rounds and threads and at least three columns required")
    if any(n <= 0 or n % 20 for n in args.rows):
        parser.error("each row count must be a positive multiple of 20")
    if args.pin and (not hasattr(os, "sched_getaffinity") or max(args.threads) > len(os.sched_getaffinity(0))):
        parser.error("--pin requires sufficient available CPUs and Linux affinity support")

    def resolve(name):
        path = shutil.which(name)
        if not path:
            parser.error(f"executable not found: {name}")
        return Path(path).absolute()

    if len(set(args.threads)) != len(args.threads):
        parser.error("each fixed thread count must be unique")
    baseline, candidate = resolve(args.baseline), resolve(args.candidate)
    builds = []
    for threads in args.threads:
        builds.append(("baseline", baseline, threads, None, None))
        builds.append(("candidate", candidate, threads, None, args.mp_threads))
    if args.include_upstream_auto:
        builds.append(("baseline auto", baseline, None, None, None))
    if args.include_auto:
        builds.append(("MP auto", candidate, None, None, "auto"))
    if args.stata_se:
        for name, version in zip(args.stata_se, ["14.2", "17.0"]):
            builds.append((f"SE{version}", resolve(name), 1, version, None))
    writer = csv.writer(sys.stdout)
    writer.writerow(["n", "k", "threads", "round", "build", "model", "ms", "sha256_b_v",
                     "max_abs_b_vs_baseline", "max_abs_v_vs_baseline"])
    for n in args.rows:
        for k in args.columns:
            with tempfile.TemporaryDirectory() as folder:
                data = Path(folder) / "panel.dta"
                panel(data, n, k)
                expected = None
                for r in range(args.rounds):
                    results = {}
                    for label, path, t, version, limit in (reversed(builds) if r % 2 else builds):
                        results[label, t] = measure(path, data, n, k, args, t, version, limit)
                    reference = results["baseline", args.threads[0]][0]
                    if expected is None:
                        expected = reference[:, :, :-1].tobytes()
                    for label, _, t, version, _ in builds:
                        blocks, detected = results[label, t]
                        if args.check_bits and not version and blocks[:, :, :-1].tobytes() != expected:
                            raise ValueError(
                                f"Rust results differ for {label}, {detected} threads, "
                                f"{n} rows, {k} regressors, round {r + 1}"
                            )
                        for i, model in enumerate(args.models):
                            block = blocks[i]
                            values = block[:, :-1]
                            diff = abs(values - reference[i, :, :-1])
                            writer.writerow([
                                n, k, detected, r + 1, label, model,
                                f"{block[0, -1] * 1000:.6f}", hashlib.sha256(values.tobytes()).hexdigest(),
                                diff[0].max(), diff[1:].max(),
                            ])
                    sys.stdout.flush()


if __name__ == "__main__":
    main()
