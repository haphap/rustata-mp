# Scheduling dense Logit and Probit fits

With automatic thread selection on this machine, Logit took 891.70 ms before and 752.30 ms after the change (-15.6%). Probit took 878.62 ms before and 760.09 ms after the change (-13.5%). Each comparison uses the median of six runs per build and thread setting. In the tables below, negative percentages mean less time or lower peak memory.

At 32 threads and on auto, we observed 32 workers in the gradient and Hessian kernel for both binary models, up from 16 in the previous build. The observations come from separate CPU-cycle sampling runs after timing. On auto, median process peak RSS rose by about 97 MiB for Logit, 94 MiB for Probit and 125 MiB for the two-fit workflow relative to previous MP. The six-model workflow used about 7 MiB more. On one thread, the largest absolute change in median model time relative to previous MP across these four layouts was below 1%.

## Comparison

We ran [upstream 263bde6](https://github.com/AIEconomist/rustata/commit/263bde6a485c85d5d3aa09f1098be95f08e8b825), [previous MP d91275a](https://github.com/haphap/rustata-mp/commit/d91275a7a1fc52d0501294ad917b4207e6d3acfb) and [updated MP 56ffc63](https://github.com/haphap/rustata-mp/commit/56ffc63f10d9c0a998264af4d14ccae9d2afdcd6). We checked their embedded source manifests, whose SHA-256 prefixes in that order are `ef7c685ca848`, `4557394b78de`, `7d1a806e0398`. All three used Rust 1.94.1 with the standard release profile on Linux x86-64, Ryzen 9 7950X, 16 physical cores and 32 logical processors.

The inputs are the same 1,000,000 synthetic observations in 50,000 groups of 20. Both binary models use `buy` and 100 byte predictors plus a constant. We ran Logit and Probit separately, then together in that order, and finally after OLS, clustered OLS, fixed effects and 2SLS in one process. Every layout starts in a new process. Fixed settings bind the first N available logical CPUs. Automatic runs inherit the CPU affinity and use no thread overrides, with the option omitted on upstream and `--threads auto` on both MP builds. Both automatic and explicit 32-thread runs reported a session limit of 32.

Each group covers all six orders of the three programs. We sum model command times within a process before taking the median, excluding startup and data loading. Linux `wait4` measures the maximum resident set over the whole process. Differences of a few milliseconds or MiB can reflect system load and allocator behavior. These results apply to this panel and machine.

## Logit

### Model time in milliseconds

| Threads | Upstream | Previous MP | Updated MP | vs. upstream | vs. previous MP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 5,879.09 | 5,292.46 | 5,266.91 | -10.41% | -0.48% |
| 8 | 1,330.64 | 1,030.67 | 942.27 | -29.19% | -8.58% |
| 16 | 1,370.13 | 887.73 | 779.59 | -43.10% | -12.18% |
| 32 | 1,468.69 | 890.95 | 751.00 | -48.87% | -15.71% |
| auto | 1,492.95 | 891.70 | 752.30 | -49.61% | -15.63% |

### Process peak RSS in MiB

| Threads | Upstream | Previous MP | Updated MP | vs. upstream | vs. previous MP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,775.3 | 1,773.9 | 1,776.1 | +0.04% | +0.12% |
| 8 | 1,892.5 | 1,891.2 | 1,894.2 | +0.09% | +0.16% |
| 16 | 1,899.1 | 1,895.5 | 1,900.5 | +0.07% | +0.26% |
| 32 | 1,943.5 | 1,852.6 | 1,943.9 | +0.02% | +4.93% |
| auto | 1,944.4 | 1,850.9 | 1,948.0 | +0.18% | +5.24% |

## Probit

### Model time in milliseconds

| Threads | Upstream | Previous MP | Updated MP | vs. upstream | vs. previous MP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 5,838.36 | 5,317.77 | 5,312.25 | -9.01% | -0.10% |
| 8 | 1,332.83 | 1,033.44 | 947.00 | -28.95% | -8.36% |
| 16 | 1,376.97 | 864.56 | 843.98 | -38.71% | -2.38% |
| 32 | 1,458.77 | 863.91 | 753.40 | -48.35% | -12.79% |
| auto | 1,464.20 | 878.62 | 760.09 | -48.09% | -13.49% |

### Process peak RSS in MiB

| Threads | Upstream | Previous MP | Updated MP | vs. upstream | vs. previous MP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,773.7 | 1,773.8 | 1,776.1 | +0.13% | +0.13% |
| 8 | 1,892.8 | 1,890.8 | 1,893.3 | +0.03% | +0.13% |
| 16 | 1,900.5 | 1,894.8 | 1,900.7 | +0.01% | +0.31% |
| 32 | 1,946.3 | 1,854.3 | 1,948.2 | +0.10% | +5.07% |
| auto | 1,946.4 | 1,853.2 | 1,947.2 | +0.04% | +5.07% |

## Logit then Probit

### Model time in milliseconds

| Threads | Upstream | Previous MP | Updated MP | vs. upstream | vs. previous MP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 11,634.65 | 10,490.32 | 10,389.87 | -10.70% | -0.96% |
| 8 | 2,451.26 | 2,044.38 | 1,872.91 | -23.59% | -8.39% |
| 16 | 2,379.06 | 1,697.71 | 1,543.91 | -35.10% | -9.06% |
| 32 | 2,775.65 | 1,733.80 | 1,473.98 | -46.90% | -14.99% |
| auto | 2,738.06 | 1,749.24 | 1,490.02 | -45.58% | -14.82% |

### Process peak RSS in MiB

| Threads | Upstream | Previous MP | Updated MP | vs. upstream | vs. previous MP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,856.6 | 1,854.6 | 1,857.0 | +0.02% | +0.13% |
| 8 | 1,925.2 | 1,922.8 | 1,924.6 | -0.03% | +0.09% |
| 16 | 1,948.4 | 1,948.0 | 1,948.5 | +0.01% | +0.03% |
| 32 | 1,992.9 | 1,865.6 | 1,997.6 | +0.23% | +7.08% |
| auto | 1,997.8 | 1,871.5 | 1,996.5 | -0.07% | +6.68% |

## Six models

### Model time in milliseconds

| Threads | Upstream | Previous MP | Updated MP | vs. upstream | vs. previous MP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 16,433.64 | 14,892.51 | 14,909.30 | -9.28% | +0.11% |
| 8 | 5,175.68 | 3,426.63 | 3,273.75 | -36.75% | -4.46% |
| 16 | 5,080.82 | 2,911.00 | 2,762.32 | -45.63% | -5.11% |
| 32 | 5,210.73 | 2,969.39 | 2,752.43 | -47.18% | -7.31% |
| auto | 5,230.96 | 2,969.90 | 2,720.43 | -47.99% | -8.40% |

### Process peak RSS in MiB

| Threads | Upstream | Previous MP | Updated MP | vs. upstream | vs. previous MP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 2,519.6 | 2,589.0 | 2,556.2 | +1.45% | -1.27% |
| 8 | 3,231.6 | 3,168.3 | 3,170.4 | -1.90% | +0.07% |
| 16 | 3,361.1 | 3,359.6 | 3,361.6 | +0.01% | +0.06% |
| 32 | 3,511.9 | 3,494.0 | 3,504.8 | -0.20% | +0.31% |
| auto | 3,513.4 | 3,490.8 | 3,498.1 | -0.43% | +0.21% |

## Binary stages within each workflow

Each cell reads upstream → previous MP → updated MP. Individual medians do not necessarily sum to the median workflow time.

| Workflow | Threads | Logit (ms) | Probit (ms) |
| --- | ---: | ---: | ---: |
| Logit then Probit | 1 | 5,916.80 → 5,302.62 → 5,262.76 | 5,716.75 → 5,200.50 → 5,114.59 |
| Logit then Probit | 8 | 1,319.07 → 1,030.84 → 945.92 | 1,123.31 → 1,013.01 → 929.74 |
| Logit then Probit | 16 | 1,297.26 → 870.55 → 805.43 | 1,095.88 → 809.34 → 753.82 |
| Logit then Probit | 32 | 1,454.47 → 881.57 → 743.37 | 1,304.20 → 855.67 → 733.58 |
| Logit then Probit | auto | 1,466.99 → 878.40 → 749.90 | 1,295.73 → 854.75 → 740.60 |
| Six models | 1 | 5,900.70 → 5,097.84 → 5,100.68 | 5,719.01 → 5,165.07 → 5,166.80 |
| Six models | 8 | 1,097.64 → 1,007.05 → 932.42 | 1,116.02 → 1,000.60 → 919.21 |
| Six models | 16 | 1,146.28 → 832.50 → 714.90 | 1,134.18 → 816.63 → 764.17 |
| Six models | 32 | 1,265.89 → 854.96 → 745.25 | 1,273.49 → 854.52 → 719.92 |
| Six models | auto | 1,317.61 → 864.17 → 722.75 | 1,275.23 → 828.54 → 723.41 |

## Supplemental 16-thread runs

The first independent Probit timing at 16 threads was unusually high. After completing the main test, we repeated the two independent fits at 16 threads in 12 paired rounds, alternating the model and build orders. Each MP build ran first six times for each model. All original timings remain in the main comparison. The table below reports the extra runs separately.

| Model | Previous MP (ms) | Updated MP (ms) | Change | Updated MP faster |
| --- | ---: | ---: | ---: | ---: |
| Logit | 868.83 | 770.05 | -11.4% | 11/12 |
| Probit | 844.94 | 759.45 | -10.1% | 11/12 |

## What changed

1. The scheduler accounts for per-row setup as well as the SIMD operations of each triangular Hessian row. Wide fits can have more output partitions than workers.
2. The panel size depends on the number of workers, partitions and padded row width. The scheduler evens out the final panel. All partitions finish a panel before starting the next.
3. A single pool serves the fit. On this panel the row passes use up to 16 simultaneous tasks at the 32-thread and automatic settings, while the gradient and Hessian can use all 32 workers.
4. Each worker computes independent column sums and squared norms from the original selected rows. Predictions run independently by row and the main thread tallies completely determined outcomes in row order.
5. Each fit reuses the same squared norms for Newton steps and final inversion. Replicates compute fresh norms for their own weights.

The schedule applies to sufficiently large dense fits. Every sum and compensation retains its original floating-point order. The [earlier measurements](mp-binary.md) cover the previous change to the SIMD kernel.

## Numerical checks

The 900 Rust fits in 360 processes agreed bit for bit on the 101 coefficients and all 10,201 covariance entries per model. The driver also verified sample size and binary convergence. For the same panel Stata/SE 14.2 and 17.0 agreed bit for bit in all four layouts. The scaled error below is the absolute difference divided by `max(1, abs(Stata value))`.

| Model | Maximum coefficient error | Maximum covariance error | Scaled tolerance 1e-12 | Scaled tolerance 1e-10 |
| --- | ---: | ---: | ---: | ---: |
| Logit | 5.2e-17 | 7.2e-20 | Pass | Pass |
| Probit | 8.67e-18 | 1.72e-20 | Pass | Pass |
| OLS | 2.72e-12 | 4.26e-17 | Above tolerance | Pass |
| Clustered OLS | 2.72e-12 | 8.61e-17 | Above tolerance | Pass |
| Fixed effects | 3.37e-13 | 5.01e-19 | Pass | Pass |
| 2SLS | 2.71e-12 | 5.5e-17 | Above tolerance | Pass |

A separate 100,000-row sequence checked sample membership, iteration counts, likelihood histories, gradients, means, completely determined outcome counts, coefficients and covariance across all three Rust builds and five settings. A filtered test with offsets and frequency weights also checked both Stata versions. All programs reported 430 and 582 for the two weighted counts and identical column means.

Across ten further mixed-type cases the Rust outputs matched bit for bit. Four default fits with exclusions or frequency weights differed between the two Stata versions. Maximum absolute differences across coefficients and covariance entries were 6.34e-9 versus 14.2 and 3.98e-12 versus 17.0. These differences also occur in upstream Rustata.

## Reproduce

Build each checkout separately with `cargo build --locked --release --bin rustata-cli`. The driver requires Linux, Python 3.11 or newer, NumPy and pandas. It generates the panel from seed 20270101.

```sh
python3 scripts/bench-mp-binary.py "$UPSTREAM" "$PREVIOUS_MP" "$UPDATED_MP" \
  --threads 1 8 16 32 --rounds 6 --matrices values.npz > runs.csv
```

Use `scripts/bench-mp-estimation.py` with the upstream and updated executable paths, `--rows 1000000 --columns 100 --threads 16 --pin --check-bits --stata-se stata14 stata17` and `--models logit probit` for the paired numerical comparison. Supply the licensed executables in PATH. Select one model for each independent run, or all six for the longer sequence.
