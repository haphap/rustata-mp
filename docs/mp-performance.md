# Rustata/MP benchmark results

[Regressions](#regressions) · [Matrix products](#matrix-products) · [Commands](#commands) · [Checks](#checks) · [Reproduce](#reproduce)

All times are **median milliseconds**. Stata/SE 17.0 ran on one CPU. The Rust columns use fixed thread limits or automatic detection. Each README speedup divides the reference median by the Rustata/MP median before rounding. Values below 1× favor the reference program. Small differences can vary between runs.

We used [Rustata `263bde6`](https://github.com/AIEconomist/rustata/commit/263bde6a485c85d5d3aa09f1098be95f08e8b825) and [Rustata/MP `56ffc63`](https://github.com/haphap/rustata-mp/commit/56ffc63f10d9c0a998264af4d14ccae9d2afdcd6) built with Rust 1.94.1 in release mode on Linux x86-64. The Ryzen 9 7950X has 16 physical cores and 32 logical CPUs. Fixed settings use the first N available CPUs. Automatic runs use the default on Rustata and `--threads auto` on MP. Both detected 32 CPUs.

## Regressions

Six rounds on one million synthetic observations with 100 predictors. The first four rows of the chart use individual command times from the six-model workflow. Logit and Probit use standalone fits. The last two rows sum commands within each session before taking the median. The six-model session follows the order shown. Stata timings were collected separately on the same panel. [Method and inputs](mp-binary-scheduling.md#comparison)

| Workload | Engine | 1 | 8 | 16 | 32 | Auto |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| OLS | Stata/SE 17 | 3,302.00 | — | — | — | — |
|  | Rustata | 835.94 | 376.66 | 341.37 | 342.65 | 349.25 |
|  | Rustata/MP | 833.92 | 143.94 | 108.02 | 118.81 | 114.18 |
| Clustered OLS | Stata/SE 17 | 4,012.00 | — | — | — | — |
|  | Rustata | 849.09 | 416.30 | 377.01 | 344.74 | 341.97 |
|  | Rustata/MP | 823.79 | 176.21 | 132.87 | 138.71 | 142.44 |
| Fixed effects | Stata/SE 17 | 16,136.00 | — | — | — | — |
|  | Rustata | 1,409.83 | 643.09 | 601.23 | 438.90 | 435.52 |
|  | Rustata/MP | 1,257.79 | 371.52 | 322.02 | 333.61 | 333.61 |
| 2SLS | Stata/SE 17 | 24,998.00 | — | — | — | — |
|  | Rustata | 1,725.43 | 1,517.63 | 1,498.71 | 1,498.22 | 1,498.82 |
|  | Rustata/MP | 1,734.97 | 726.03 | 713.73 | 687.54 | 693.09 |
| Logit | Stata/SE 17 | 14,597.00 | — | — | — | — |
|  | Rustata | 5,879.09 | 1,330.64 | 1,370.13 | 1,468.69 | 1,492.95 |
|  | Rustata/MP | 5,266.91 | 942.27 | 779.59 | 751.00 | 752.30 |
| Probit | Stata/SE 17 | 11,639.50 | — | — | — | — |
|  | Rustata | 5,838.36 | 1,332.83 | 1,376.97 | 1,458.77 | 1,464.20 |
|  | Rustata/MP | 5,312.25 | 947.00 | 843.98 | 753.40 | 760.09 |
| Logit + Probit | Stata/SE 17 | 26,088.00 | — | — | — | — |
|  | Rustata | 11,634.65 | 2,451.26 | 2,379.06 | 2,775.65 | 2,738.06 |
|  | Rustata/MP | 10,389.87 | 1,872.91 | 1,543.91 | 1,473.98 | 1,490.02 |
| Six models | Stata/SE 17 | 74,766.00 | — | — | — | — |
|  | Rustata | 16,433.64 | 5,175.68 | 5,080.82 | 5,210.73 | 5,230.96 |
|  | Rustata/MP | 14,909.30 | 3,273.75 | 2,762.32 | 2,752.43 | 2,720.43 |

## Matrix products

Three rounds per setting, with a warm-up before each timed batch. Dimensions describe the result. For square matrices each input has the same dimensions. Where shown, `k` is the number of terms in each dot product. Times exclude setup and are divided by the batch size.

| Workload | Engine | 1 | 8 | 16 | 32 | Auto |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 64 × 64 | Stata/SE 17 | 0.0200 | — | — | — | — |
|  | Rustata | 0.0116 | 0.0121 | 0.0119 | 0.0116 | 0.0122 |
|  | Rustata/MP | 0.0109 | 0.0112 | 0.0113 | 0.0110 | 0.0111 |
| 128 × 128 | Stata/SE 17 | 0.0957 | — | — | — | — |
|  | Rustata | 0.0784 | 0.0787 | 0.0814 | 0.0803 | 0.0919 |
|  | Rustata/MP | 0.0752 | 0.0192 | 0.0438 | 0.0719 | 0.0726 |
| 256 × 256 | Stata/SE 17 | 0.609 | — | — | — | — |
|  | Rustata | 0.695 | 0.722 | 0.713 | 0.715 | 0.856 |
|  | Rustata/MP | 0.681 | 0.112 | 0.151 | 0.204 | 0.202 |
| 512 × 512 | Stata/SE 17 | 4.75 | — | — | — | — |
|  | Rustata | 6.93 | 6.95 | 7.14 | 7.16 | 8.45 |
|  | Rustata/MP | 5.90 | 0.869 | 0.718 | 0.813 | 0.811 |
| 1,024 × 1,024 | Stata/SE 17 | 34.67 | — | — | — | — |
|  | Rustata | 62.37 | 62.48 | 63.37 | 62.23 | 72.63 |
|  | Rustata/MP | 51.79 | 7.84 | 5.15 | 5.70 | 5.79 |
| 2,048 × 2,048 | Stata/SE 17 | 242.00 | — | — | — | — |
|  | Rustata | 874.14 | 882.16 | 872.70 | 869.72 | 867.60 |
|  | Rustata/MP | 742.27 | 107.59 | 56.89 | 51.00 | 52.56 |
| 4,096 × 4,096 | Stata/SE 17 | 1,783.00 | — | — | — | — |
|  | Rustata | 8,443.84 | 8,470.29 | 8,439.06 | 8,472.17 | 8,464.79 |
|  | Rustata/MP | 6,333.11 | 839.66 | 464.86 | 385.22 | 379.24 |
| 4,096 × 256 · k=128 | Stata/SE 17 | 5.25 | — | — | — | — |
|  | Rustata | 6.25 | 6.32 | 6.23 | 6.29 | 7.07 |
|  | Rustata/MP | 5.94 | 0.971 | 1.10 | 1.14 | 1.13 |
| 256 × 4,096 · k=128 | Stata/SE 17 | 6.00 | — | — | — | — |
|  | Rustata | 7.24 | 7.35 | 7.52 | 7.51 | 7.87 |
|  | Rustata/MP | 7.09 | 1.14 | 1.20 | 1.28 | 1.19 |
| 128 × 128 · k=8,192 | Stata/SE 17 | 5.83 | — | — | — | — |
|  | Rustata | 5.21 | 5.18 | 5.24 | 5.23 | 5.57 |
|  | Rustata/MP | 5.24 | 1.21 | 0.786 | 0.809 | 0.774 |

## Commands

Three rounds per setting with the same timing procedure. The loops have increasing work per iteration. Sorting permutes and restores 262,147 rows. Cross-product and prediction use a 32,768 × 32 matrix. OLS uses 262,147 observations and two predictors.

| Workload | Engine | 1 | 8 | 16 | 32 | Auto |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Loop · 400 | Stata/SE 17 | 4.06 | — | — | — | — |
|  | Rustata | 0.357 | 0.488 | 0.506 | 0.488 | 0.499 |
|  | Rustata/MP | 0.351 | 0.503 | 0.481 | 0.484 | 0.488 |
| Loop · 800 | Stata/SE 17 | 15.88 | — | — | — | — |
|  | Rustata | 0.992 | 1.29 | 1.28 | 1.30 | 1.31 |
|  | Rustata/MP | 0.950 | 1.27 | 1.24 | 1.26 | 1.24 |
| Sort twice | Stata/SE 17 | 42.33 | — | — | — | — |
|  | Rustata | 7.04 | 3.28 | 5.67 | 7.28 | 7.48 |
|  | Rustata/MP | 7.38 | 3.41 | 4.88 | 7.55 | 7.30 |
| Cross-product | Stata/SE 17 | 5.38 | — | — | — | — |
|  | Rustata | 0.846 | 0.877 | 0.852 | 0.875 | 0.951 |
|  | Rustata/MP | 0.798 | 0.795 | 0.805 | 0.803 | 0.803 |
| Prediction | Stata/SE 17 | 0.531 | — | — | — | — |
|  | Rustata | 0.161 | 0.163 | 0.165 | 0.165 | 0.168 |
|  | Rustata/MP | 0.160 | 0.166 | 0.166 | 0.163 | 0.165 |
| OLS · 2 predictors | Stata/SE 17 | 15.25 | — | — | — | — |
|  | Rustata | 0.671 | 0.242 | 0.342 | 0.403 | 0.345 |
|  | Rustata/MP | 0.620 | 0.245 | 0.280 | 0.336 | 0.387 |

## Checks

The [regression checks](mp-binary-scheduling.md#numerical-checks) cover all coefficients and covariance entries. The two Rust builds matched bit for bit. All six models passed the `1e-10` scaled tolerance against Stata/SE 14.2 and 17.0. See [individual runs and peak memory](mp-binary-scheduling.md#individual-runs) for the memory cost.

The workload driver checked the sum of each result with relative and absolute tolerances of `1e-12`. We also verified all seven square-product totals against independent integer calculations. These checksums cannot establish elementwise equality. The [earlier matrix validation](https://github.com/haphap/rustata-mp/blob/059d7585d4154bb755b8e15a3489adf6e2cd5f7e/README.md#numerical-checks) used different builds.

## Reproduce

Use Linux, Python 3.11+, NumPy, pandas and a licensed Stata/SE 17.0 command. Set `UPSTREAM` and `MP` to the two release executables. Run from the MP checkout.

```sh
python3 scripts/bench-mp-binary.py "$UPSTREAM" "$MP" --stata17 stata17 --rounds 6 > fits.csv
python3 scripts/bench-mp-workloads.py "$UPSTREAM" "$MP" --stata17 stata17 --pin --rounds 3 > workloads.csv
python3 scripts/plot-mp-performance.py fits.csv workloads.csv --tables timings.md
```

## Scheduling

The session limit applies to both Rustata and MP code. The deprecated `--mp-threads` and `set mpthreads` can impose a lower MP-only limit. Use `--threads 1` for a fully serial session.

Dense regression products use 64-byte-aligned temporary panels and reuse the same space across row stripes. For a large, full-sample single-threaded fixed-effects fit with conventional errors and packed predictors, MP releases each batch of widened inputs after demeaning. It reloads the original values into the same storage used for the within estimates, preserving rounding and column order.

For large dense real products, workers compute independent blocks of rows. Each dot product uses the upstream SIMD kernel and summation order. Sparse products, missing values and the browser build keep their upstream computation paths. The browser also keeps its original allocation size.

On native builds, `regress`, `xtreg, fe` and `ivregress` can prepare several columns at once for full samples of at least 32,768 rows with plain continuous predictors. It widens complete `byte`, `int`, `long` and `float` columns to doubles using AVX2 on supported x86-64 CPUs and scalar conversion elsewhere. OLS and fixed effects can borrow complete `double` columns. The solvers keep their original summation order.

A session shares up to 1 GiB of empty column buffers across these fits. Each fit rereads the current data. A narrower design releases excess buffers, and a filtered sample or a factor expansion discards incompatible storage. Logit and Probit can also create, reuse and return empty column buffers, even when the session starts with a binary fit. Replacing the dataset or setting the session limit to 1 releases these buffers.

On large dense binary models, the solver transposes small tiles and processes observations in ordered panels shared across independent gradient and information rows. The [scheduler](mp-binary-scheduling.md#what-changed) can use more workers for the gradient and Hessian than for lighter passes over the same rows. Each fit reuses squared column norms and preserves the original summation order. The session limit bounds all stages.

For loops with increasing iteration costs, MP supplements the initial timing with a sample three quarters of the way through the remaining iterations. The session limit also applies to these loops.

## Earlier results

The [45 regression cases](mp-estimation.md#workload-grid), [five-model workflows](mp-workflows.md) and [matrix and command tests](https://github.com/haphap/rustata-mp/blob/059d7585d4154bb755b8e15a3489adf6e2cd5f7e/README.md#mata-matrix-multiplication-benchmarks) use earlier builds and timings.
