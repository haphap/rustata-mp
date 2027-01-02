# Rustata/MP benchmark results

[Regressions](#regressions) · [OLS](#ols) · [Matrix products](#matrix-products) · [Commands](#commands) · [Checks](#checks) · [Reproduce](#reproduce)

All times are **median milliseconds**. The charts divide each reference median by the MP median before rounding. Values below 1× favor the reference. Small differences can vary between runs.

Stata/SE 14.2 and 17.0 used one CPU. We built [upstream Rustata `263bde6`](https://github.com/AIEconomist/rustata/commit/263bde6a485c85d5d3aa09f1098be95f08e8b825) and [Rustata/MP `1a81f95`](https://github.com/haphap/rustata-mp/commit/1a81f9591564a1c60fcd125d998e957c7b50056c) in release mode with Rust 1.94.1 on Linux x86-64. The Ryzen 9 7950X has 16 physical cores and 32 logical CPUs. Loop timings use [MP `647b8d8`](https://github.com/haphap/rustata-mp/commit/647b8d85aacd34091429b2e9305502ecb5401e83). Standalone Logit, Probit, their two-model workflow, matrix products, sorting, cross-product and prediction retain the measurements from [MP `56ffc63`](https://github.com/haphap/rustata-mp/commit/56ffc63f10d9c0a998264af4d14ccae9d2afdcd6).

The numbers 1, 8, 16 and 32 set thread limits. **Default** means omitting `--threads` on upstream Rustata. **Auto** means passing `--threads auto` to Rustata/MP. Both detected 32 CPUs. We left CPU affinity unrestricted for standalone OLS, loops and automatic runs. Other fixed Rust runs used the first N available CPUs.

## Regressions

One million rows and 100 predictors. OLS, Logit and Probit show standalone fits. Clustered OLS, fixed effects and 2SLS show individual command times from the six-model session. Workflow totals sum command times within each session before taking the median. The [six-model session](mp-binary-scheduling.md#comparison) follows the order shown.

For the workflows and binary models we used six rounds for upstream, Stata/SE 17 and the unchanged MP paths. We measured Stata/SE 14 and the new MP six-model workflow for three rounds each on the same panel. Standalone OLS follows the protocol below.

| Workload | Engine | 1 | 8 | 16 | 32 | Default / Auto |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| OLS | Stata/SE 14 | 3,849.00 | — | — | — | — |
|  | Stata/SE 17 | 3,205.00 | — | — | — | — |
|  | Rustata | 666.61 | 369.99 | 337.03 | 170.39 | 163.78 |
|  | Rustata/MP | 645.29 | 131.54 | 98.08 | 98.31 | 97.74 |
| Clustered OLS | Stata/SE 14 | 4,700.00 | — | — | — | — |
|  | Stata/SE 17 | 4,012.00 | — | — | — | — |
|  | Rustata | 849.09 | 416.30 | 377.01 | 344.74 | 341.97 |
|  | Rustata/MP | 817.34 | 178.06 | 175.93 | 147.42 | 146.73 |
| Fixed effects | Stata/SE 14 | 18,253.00 | — | — | — | — |
|  | Stata/SE 17 | 16,136.00 | — | — | — | — |
|  | Rustata | 1,409.83 | 643.09 | 601.23 | 438.90 | 435.52 |
|  | Rustata/MP | 1,243.19 | 376.84 | 335.40 | 320.52 | 322.17 |
| 2SLS | Stata/SE 14 | 29,248.00 | — | — | — | — |
|  | Stata/SE 17 | 24,998.00 | — | — | — | — |
|  | Rustata | 1,725.43 | 1,517.63 | 1,498.71 | 1,498.22 | 1,498.82 |
|  | Rustata/MP | 1,714.26 | 727.90 | 721.66 | 687.11 | 698.34 |
| Logit | Stata/SE 14 | 15,603.00 | — | — | — | — |
|  | Stata/SE 17 | 14,597.00 | — | — | — | — |
|  | Rustata | 5,879.09 | 1,330.64 | 1,370.13 | 1,468.69 | 1,492.95 |
|  | Rustata/MP | 5,266.91 | 942.27 | 779.59 | 751.00 | 752.30 |
| Probit | Stata/SE 14 | 15,636.00 | — | — | — | — |
|  | Stata/SE 17 | 11,639.50 | — | — | — | — |
|  | Rustata | 5,838.36 | 1,332.83 | 1,376.97 | 1,458.77 | 1,464.20 |
|  | Rustata/MP | 5,312.25 | 947.00 | 843.98 | 753.40 | 760.09 |
| Logit + Probit | Stata/SE 14 | 31,243.00 | — | — | — | — |
|  | Stata/SE 17 | 26,088.00 | — | — | — | — |
|  | Rustata | 11,634.65 | 2,451.26 | 2,379.06 | 2,775.65 | 2,738.06 |
|  | Rustata/MP | 10,389.87 | 1,872.91 | 1,543.91 | 1,473.98 | 1,490.02 |
| Six models | Stata/SE 14 | 87,457.00 | — | — | — | — |
|  | Stata/SE 17 | 74,766.00 | — | — | — | — |
|  | Rustata | 16,433.64 | 5,175.68 | 5,080.82 | 5,210.73 | 5,230.96 |
|  | Rustata/MP | 14,745.75 | 3,285.22 | 2,953.93 | 2,727.86 | 2,728.31 |

## OLS

Each row gives observations × predictors. The two OLS entries in the main charts use these same standalone fits. The 10- and 100-predictor designs use packed columns. The other designs use doubles.

Each Rust process warmed up for 3–64 fits, then timed 10–128 fits. We divided elapsed time by the batch size and took the median over 6–24 rounds. The 262,147 × 2 case used 64 warm-ups, 128 timed fits and 24 rounds. The 1,000,000 × 100 case used 3, 10 and 6 respectively. Each Stata version ran three rounds with one warm-up and 1–16 timed fits per round.

On this machine MP selected 4 workers for 65,536 rows, 8 for 262,147 × 2 and 16 for the remaining designs on `auto`. The session limit stayed at 32.

| Rows × predictors | Engine | 1 | 8 | 16 | 32 | Default / Auto |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 65,536 × 2 | Stata/SE 14 | 6.12 | — | — | — | — |
|  | Stata/SE 17 | 5.88 | — | — | — | — |
|  | Rustata | 0.166 | 0.0877 | 0.0913 | 0.0924 | 0.0925 |
|  | Rustata/MP | 0.166 | 0.0836 | 0.0842 | 0.0822 | 0.0840 |
| 65,536 × 8 | Stata/SE 14 | 12.00 | — | — | — | — |
|  | Stata/SE 17 | 11.00 | — | — | — | — |
|  | Rustata | 0.660 | 0.230 | 0.235 | 0.239 | 0.240 |
|  | Rustata/MP | 0.667 | 0.228 | 0.229 | 0.226 | 0.232 |
| 65,536 × 10 | Stata/SE 14 | 15.25 | — | — | — | — |
|  | Stata/SE 17 | 14.50 | — | — | — | — |
|  | Rustata | 1.35 | 0.894 | 0.979 | 1.00 | 0.909 |
|  | Rustata/MP | 1.38 | 0.365 | 0.368 | 0.406 | 0.376 |
| 65,536 × 32 | Stata/SE 14 | 46.25 | — | — | — | — |
|  | Stata/SE 17 | 40.50 | — | — | — | — |
|  | Rustata | 2.60 | 0.775 | 0.787 | 0.794 | 0.788 |
|  | Rustata/MP | 2.60 | 0.773 | 0.776 | 0.778 | 0.780 |
| 262,147 × 2 | Stata/SE 14 | 17.00 | — | — | — | — |
|  | Stata/SE 17 | 15.38 | — | — | — | — |
|  | Rustata | 0.601 | 0.193 | 0.206 | 0.272 | 0.270 |
|  | Rustata/MP | 0.601 | 0.195 | 0.195 | 0.196 | 0.193 |
| 262,147 × 8 | Stata/SE 14 | 40.50 | — | — | — | — |
|  | Stata/SE 17 | 36.50 | — | — | — | — |
|  | Rustata | 2.56 | 0.468 | 0.450 | 0.481 | 0.486 |
|  | Rustata/MP | 2.55 | 0.479 | 0.459 | 0.426 | 0.449 |
| 262,147 × 10 | Stata/SE 14 | 52.50 | — | — | — | — |
|  | Stata/SE 17 | 49.50 | — | — | — | — |
|  | Rustata | 5.52 | 2.35 | 3.21 | 5.30 | 5.36 |
|  | Rustata/MP | 5.69 | 0.850 | 1.52 | 1.44 | 1.48 |
| 262,147 × 32 | Stata/SE 14 | 173.50 | — | — | — | — |
|  | Stata/SE 17 | 153.00 | — | — | — | — |
|  | Rustata | 27.03 | 6.08 | 4.95 | 5.14 | 5.21 |
|  | Rustata/MP | 26.61 | 5.94 | 4.73 | 4.78 | 4.90 |
| 1,000,000 × 2 | Stata/SE 14 | 59.00 | — | — | — | — |
|  | Stata/SE 17 | 52.67 | — | — | — | — |
|  | Rustata | 2.32 | 0.683 | 0.619 | 0.671 | 0.657 |
|  | Rustata/MP | 2.33 | 0.679 | 0.624 | 0.590 | 0.610 |
| 1,000,000 × 8 | Stata/SE 14 | 147.00 | — | — | — | — |
|  | Stata/SE 17 | 132.00 | — | — | — | — |
|  | Rustata | 9.96 | 2.47 | 1.66 | 1.84 | 1.84 |
|  | Rustata/MP | 9.92 | 2.48 | 1.68 | 1.69 | 1.68 |
| 1,000,000 × 10 | Stata/SE 14 | 195.00 | — | — | — | — |
|  | Stata/SE 17 | 186.00 | — | — | — | — |
|  | Rustata | 23.16 | 9.76 | 15.64 | 16.63 | 16.67 |
|  | Rustata/MP | 23.63 | 6.51 | 5.52 | 5.58 | 5.57 |
| 1,000,000 × 32 | Stata/SE 14 | 655.00 | — | — | — | — |
|  | Stata/SE 17 | 574.00 | — | — | — | — |
|  | Rustata | 103.20 | 21.91 | 17.38 | 20.00 | 19.87 |
|  | Rustata/MP | 101.49 | 21.40 | 17.26 | 17.13 | 17.16 |
| 1,000,000 × 100 | Stata/SE 14 | 3,849.00 | — | — | — | — |
|  | Stata/SE 17 | 3,205.00 | — | — | — | — |
|  | Rustata | 666.61 | 369.99 | 337.03 | 170.39 | 163.78 |
|  | Rustata/MP | 645.29 | 131.54 | 98.08 | 98.31 | 97.74 |

## Matrix products

Times exclude setup and represent one product after warm-up. Dimensions describe the result. For square matrices both inputs have the same dimensions. Where shown, `k` counts terms in each dot product. We used three rounds per setting for the Rust builds and Stata/SE 17. Stata/SE 14 used 15 rounds, or five for 4,096 × 4,096.

| Workload | Engine | 1 | 8 | 16 | 32 | Default / Auto |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 64 × 64 | Stata/SE 14 | 0.0723 | — | — | — | — |
|  | Stata/SE 17 | 0.0200 | — | — | — | — |
|  | Rustata | 0.0116 | 0.0121 | 0.0119 | 0.0116 | 0.0122 |
|  | Rustata/MP | 0.0109 | 0.0112 | 0.0113 | 0.0110 | 0.0111 |
| 128 × 128 | Stata/SE 14 | 0.521 | — | — | — | — |
|  | Stata/SE 17 | 0.0957 | — | — | — | — |
|  | Rustata | 0.0784 | 0.0787 | 0.0814 | 0.0803 | 0.0919 |
|  | Rustata/MP | 0.0752 | 0.0192 | 0.0438 | 0.0719 | 0.0726 |
| 256 × 256 | Stata/SE 14 | 4.03 | — | — | — | — |
|  | Stata/SE 17 | 0.609 | — | — | — | — |
|  | Rustata | 0.695 | 0.722 | 0.713 | 0.715 | 0.856 |
|  | Rustata/MP | 0.681 | 0.112 | 0.151 | 0.204 | 0.202 |
| 512 × 512 | Stata/SE 14 | 33.08 | — | — | — | — |
|  | Stata/SE 17 | 4.75 | — | — | — | — |
|  | Rustata | 6.93 | 6.95 | 7.14 | 7.16 | 8.45 |
|  | Rustata/MP | 5.90 | 0.869 | 0.718 | 0.813 | 0.811 |
| 1,024 × 1,024 | Stata/SE 14 | 258.67 | — | — | — | — |
|  | Stata/SE 17 | 34.67 | — | — | — | — |
|  | Rustata | 62.37 | 62.48 | 63.37 | 62.23 | 72.63 |
|  | Rustata/MP | 51.79 | 7.84 | 5.15 | 5.70 | 5.79 |
| 2,048 × 2,048 | Stata/SE 14 | 2,399.00 | — | — | — | — |
|  | Stata/SE 17 | 242.00 | — | — | — | — |
|  | Rustata | 874.14 | 882.16 | 872.70 | 869.72 | 867.60 |
|  | Rustata/MP | 742.27 | 107.59 | 56.89 | 51.00 | 52.56 |
| 4,096 × 4,096 | Stata/SE 14 | 23,586.00 | — | — | — | — |
|  | Stata/SE 17 | 1,783.00 | — | — | — | — |
|  | Rustata | 8,443.84 | 8,470.29 | 8,439.06 | 8,472.17 | 8,464.79 |
|  | Rustata/MP | 6,333.11 | 839.66 | 464.86 | 385.22 | 379.24 |
| 4,096 × 256 · k=128 | Stata/SE 14 | 32.67 | — | — | — | — |
|  | Stata/SE 17 | 5.25 | — | — | — | — |
|  | Rustata | 6.25 | 6.32 | 6.23 | 6.29 | 7.07 |
|  | Rustata/MP | 5.94 | 0.971 | 1.10 | 1.14 | 1.13 |
| 256 × 4,096 · k=128 | Stata/SE 14 | 33.92 | — | — | — | — |
|  | Stata/SE 17 | 6.00 | — | — | — | — |
|  | Rustata | 7.24 | 7.35 | 7.52 | 7.51 | 7.87 |
|  | Rustata/MP | 7.09 | 1.14 | 1.20 | 1.28 | 1.19 |
| 128 × 128 · k=8,192 | Stata/SE 14 | 32.75 | — | — | — | — |
|  | Stata/SE 17 | 5.83 | — | — | — | — |
|  | Rustata | 5.21 | 5.18 | 5.24 | 5.23 | 5.57 |
|  | Rustata/MP | 5.24 | 1.21 | 0.786 | 0.809 | 0.774 |

## Commands

The Mata loop sums `sqrt(i*j)` for `j = 1…i` at each outer iteration `i`. We report the median time per call across 17 rounds for each Rust build and five rounds for each Stata/SE version. Both Stata versions warmed up once per round. We timed more calls for short loops to reduce rounding from the millisecond timer.

| Outer iterations | Rust warm-ups | Rust timed calls | SE timed calls |
| ---: | ---: | ---: | ---: |
| 400 | 12 | 240 | 120 |
| 800 | 12 | 104 | 32 |
| 1,600 | 12 | 48 | 8 |
| 3,200 | 8 | 20 | 2 |
| 6,400 | 8 | 12 | 1 |
| 9,600 | 6 | 8 | 1 |
| 12,800 | 6 | 6 | 1 |

At 1,600 iterations MP typically parallelized the outer loop while upstream ran it serially. In earlier tests at 3,200 iterations, upstream sometimes switched back to serial execution during longer batches.

Sorting permutes and restores 262,147 rows. Cross-product and prediction use a 32,768 × 32 matrix. These three commands use the same round counts as small matrix products. OLS uses the [262,147 × 2 design](#ols).

| Workload | Engine | 1 | 8 | 16 | 32 | Default / Auto |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Loop · 400 | Stata/SE 14 | 4.43 | — | — | — | — |
|  | Stata/SE 17 | 4.26 | — | — | — | — |
|  | Rustata | 0.373 | 0.503 | 0.501 | 0.507 | 0.505 |
|  | Rustata/MP | 0.302 | 0.314 | 0.312 | 0.314 | 0.315 |
| Loop · 800 | Stata/SE 14 | 17.47 | — | — | — | — |
|  | Stata/SE 17 | 16.81 | — | — | — | — |
|  | Rustata | 1.01 | 1.29 | 1.29 | 1.30 | 1.30 |
|  | Rustata/MP | 0.694 | 0.717 | 0.714 | 0.718 | 0.715 |
| Loop · 1,600 | Stata/SE 14 | 69.75 | — | — | — | — |
|  | Stata/SE 17 | 67.88 | — | — | — | — |
|  | Rustata | 3.17 | 3.72 | 3.74 | 3.74 | 3.72 |
|  | Rustata/MP | 1.76 | 0.402 | 0.375 | 0.366 | 0.375 |
| Loop · 3,200 | Stata/SE 14 | 278.50 | — | — | — | — |
|  | Stata/SE 17 | 266.50 | — | — | — | — |
|  | Rustata | 10.83 | 2.33 | 1.64 | 1.48 | 1.46 |
|  | Rustata/MP | 5.05 | 0.971 | 0.792 | 0.679 | 0.723 |
| Loop · 6,400 | Stata/SE 14 | 1,107.00 | — | — | — | — |
|  | Stata/SE 17 | 1,082.00 | — | — | — | — |
|  | Rustata | 39.02 | 6.96 | 4.52 | 3.86 | 3.85 |
|  | Rustata/MP | 16.00 | 2.95 | 2.09 | 1.59 | 1.56 |
| Loop · 9,600 | Stata/SE 14 | 2,503.00 | — | — | — | — |
|  | Stata/SE 17 | 2,397.00 | — | — | — | — |
|  | Rustata | 84.50 | 14.29 | 8.73 | 7.32 | 7.28 |
|  | Rustata/MP | 33.03 | 5.27 | 3.66 | 2.89 | 2.91 |
| Loop · 12,800 | Stata/SE 14 | 4,452.00 | — | — | — | — |
|  | Stata/SE 17 | 4,271.00 | — | — | — | — |
|  | Rustata | 147.30 | 23.54 | 14.35 | 11.63 | 11.79 |
|  | Rustata/MP | 56.18 | 8.51 | 5.70 | 4.35 | 4.38 |
| Sort twice | Stata/SE 14 | 119.00 | — | — | — | — |
|  | Stata/SE 17 | 42.33 | — | — | — | — |
|  | Rustata | 7.04 | 3.28 | 5.67 | 7.28 | 7.48 |
|  | Rustata/MP | 7.38 | 3.41 | 4.88 | 7.55 | 7.30 |
| Cross-product | Stata/SE 14 | 12.19 | — | — | — | — |
|  | Stata/SE 17 | 5.38 | — | — | — | — |
|  | Rustata | 0.846 | 0.877 | 0.852 | 0.875 | 0.951 |
|  | Rustata/MP | 0.798 | 0.795 | 0.805 | 0.803 | 0.803 |
| Prediction | Stata/SE 14 | 2.28 | — | — | — | — |
|  | Stata/SE 17 | 0.531 | — | — | — | — |
|  | Rustata | 0.161 | 0.163 | 0.165 | 0.165 | 0.168 |
|  | Rustata/MP | 0.160 | 0.166 | 0.166 | 0.163 | 0.165 |
| OLS · 2 predictors | Stata/SE 14 | 17.00 | — | — | — | — |
|  | Stata/SE 17 | 15.38 | — | — | — | — |
|  | Rustata | 0.601 | 0.193 | 0.206 | 0.272 | 0.270 |
|  | Rustata/MP | 0.601 | 0.195 | 0.195 | 0.196 | 0.193 |

## Checks

For all 13 standalone OLS designs, both Rust builds agreed bit for bit across all five thread settings on coefficients, the full covariance matrix, sample size, degrees of freedom, R², RSS and RMSE. The estimation samples and degrees of freedom matched both Stata versions. The largest absolute difference divided by `max(1, abs(Stata value))` was `2.72e-12` against a tolerance of `1e-10`.

The six-model runs matched the upstream coefficients and covariance entries bit for bit. All six models passed the `1e-10` scaled tolerance against both Stata versions. See [model checks](mp-binary-scheduling.md#numerical-checks) and [peak memory for the binary scheduling benchmarks](mp-binary-scheduling.md#individual-runs).

All seven loop totals matched bit for bit across Stata/SE 14.2, Stata/SE 17.0 and both Rust builds at every tested thread setting.

For matrix products, sorting, cross-product and prediction, the workload driver checked the sum of each result with relative and absolute tolerances of `1e-12`. We also verified all seven square-product totals against independent integer calculations. These checksums cannot establish elementwise equality. The [earlier matrix validation](https://github.com/haphap/rustata-mp/blob/059d7585d4154bb755b8e15a3489adf6e2cd5f7e/README.md#numerical-checks) used different builds.

## Reproduce

Regenerate the README charts and timing tables from the [published medians](benchmarks/mp-performance.json) with Python 3.11+. Add `--rust-only` to export the shorter tables used in the README.

```sh
python3 scripts/plot-mp-performance.py --snapshot docs/benchmarks/mp-performance.json --tables timings.md
```

To repeat the seven loop comparisons, point `UPSTREAM` and `MP` at the release binaries and supply both local Stata/SE commands.

```sh
python3 scripts/bench-mp-workloads.py "$UPSTREAM" "$MP" --loops-only --stata-se stata14 stata17 > loops.csv
```

To collect fresh three-way results for the standard workloads, use Linux, NumPy, pandas and a licensed Stata/SE 17.0 command. Set `UPSTREAM` and `MP` to the release executables. These drivers cover the six-model workflow and command benchmarks. The separate 13-design OLS measurements and Stata/SE 14 results are included in the published medians.

```sh
python3 scripts/bench-mp-binary.py "$UPSTREAM" "$MP" --stata17 stata17 --rounds 6 > fits.csv
python3 scripts/bench-mp-workloads.py "$UPSTREAM" "$MP" --stata17 stata17 --pin --rounds 3 > workloads.csv
python3 scripts/plot-mp-performance.py fits.csv workloads.csv --out-dir charts --tables timings.md
```

## Scheduling

The session limit applies to both Rustata and MP code. The deprecated `--mp-threads` and `set mpthreads` can impose a lower MP-only limit. Use `--threads 1` for a fully serial session.

For plain full-sample OLS, MP also limits the worker pool by sample size, predictor count and available hardware. Reducing the worker count leaves the order of floating-point operations unchanged.

Dense regression products use 64-byte-aligned temporary panels and reuse the same space across row stripes. For a large, full-sample single-threaded fixed-effects fit with conventional errors and packed predictors, MP releases each batch of widened inputs after demeaning. It reloads the original values into the same storage used for the within estimates, preserving rounding and column order.

For large dense real products, workers compute independent blocks of rows. Each dot product uses the upstream SIMD kernel and summation order. Sparse products, missing values and the browser build keep their upstream computation paths. The browser also keeps its original allocation size.

On native builds, `regress`, `xtreg, fe` and `ivregress` can prepare several columns at once for full samples of at least 32,768 rows with plain continuous predictors. It widens complete `byte`, `int`, `long` and `float` columns to doubles using AVX2 on supported x86-64 CPUs and scalar conversion elsewhere. OLS and fixed effects can borrow complete `double` columns. The solvers keep their original summation order.

A session shares up to 1 GiB of empty column buffers across these fits. Each fit rereads the current data. A narrower design releases excess buffers, and a filtered sample or a factor expansion discards incompatible storage. Logit and Probit can also create, reuse and return empty column buffers, even when the session starts with a binary fit. Replacing the dataset or setting the session limit to 1 releases these buffers.

On large dense binary models, the solver transposes small tiles and processes observations in ordered panels shared across independent gradient and information rows. The [scheduler](mp-binary-scheduling.md#what-changed) can use more workers for the gradient and Hessian than for lighter passes over the same rows. Each fit reuses squared column norms and preserves the original summation order. The session limit bounds all stages.

For eligible Mata loops, MP computes independent products and square roots with SIMD, then adds the terms in order. For growing workloads it shrinks tasks near the end of the loop. Workers reuse buffers across batches and store scalar updates compactly. The main thread applies those updates in iteration order.

## Earlier results

The [45 regression cases](mp-estimation.md#workload-grid), [five-model workflows](mp-workflows.md) and [matrix and command tests](https://github.com/haphap/rustata-mp/blob/059d7585d4154bb755b8e15a3489adf6e2cd5f7e/README.md#mata-matrix-multiplication-benchmarks) use earlier builds and timings.
