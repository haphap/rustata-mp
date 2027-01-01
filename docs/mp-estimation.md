# Regression benchmarks

## Changes in MP

In `ivregress`, MP now uses the session's MP limit for regressor screening, conversion of the design and instrument matrices to row-major storage, and selected dense cross products. Each worker computes whole tiles in observation order. In `xtreg, fe`, MP checks the variation of separate columns in parallel and computes fitted values for disjoint blocks of rows in coefficient order.

Both paths start at 32,768 observations and respect `--mp-threads`. A limit of 1 disables the added work while the session retains its upstream parallelism. Small cross products also use the existing serial path. These changes leave the OLS, clustered OLS and Logit commands as controls.

## Paired runs on one million observations

The prior MP build was `23f244a`. The new build was `9a7f535`. Each pair ran the same two commands, fixed effects then IV, in a fresh process per build. We alternated which build ran first. Times are medians per command. Speedup is the prior median divided by the new one, using unrounded times. The last column counts pairs where the new build took less time. Single-thread runs give a control for timing variation.

| Model | Regressors | Threads | Prior MP (ms) | New MP (ms) | Speedup | New MP faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed effects | 100 | 1 | 2,299.38 | 2,300.80 | 1.00× | 1/4 |
| Fixed effects | 10 | 8 | 118.50 | 105.95 | 1.12× | 6/6 |
| Fixed effects | 50 | 8 | 376.84 | 325.34 | 1.16× | 6/6 |
| Fixed effects | 100 | 8 | 720.89 | 625.78 | 1.15× | 6/6 |
| Fixed effects | 100 | 32 | 685.52 | 585.76 | 1.17× | 6/6 |
| IV / 2SLS | 100 | 1 | 1,703.51 | 1,683.20 | 1.01× | 4/4 |
| IV / 2SLS | 10 | 8 | 123.61 | 64.97 | 1.90× | 6/6 |
| IV / 2SLS | 50 | 8 | 722.44 | 363.28 | 1.99× | 6/6 |
| IV / 2SLS | 100 | 8 | 1,619.37 | 746.49 | 2.17× | 6/6 |
| IV / 2SLS | 100 | 32 | 1,602.76 | 720.30 | 2.23× | 6/6 |

## Numerical checks

For each configuration we compared all 2,445 coefficients and 193,845 covariance entries from the 45 fits. Upstream Rustata and the new MP build at one and eight threads and the prior MP build at eight threads all agreed bit for bit. Stata/SE 14.2 and 17.0 agreed bit for bit with each other. The number of observations was checked on every run. Every Logit fit converged.

Against either Stata version, **24 of 45 fits** met a maximum scaled difference of 1e-12. We divided each absolute difference by the larger of 1 and the absolute Stata value. The largest absolute coefficient difference was 3.9e-11. The largest absolute covariance difference was 2.5e-16. The same discrepancies were present in upstream Rustata.

| Model | Fits within 1e-12 | Max absolute coefficient difference | Max absolute covariance difference |
| --- | ---: | ---: | ---: |
| OLS | 3/9 | 3.9e-11 | 4.26e-17 |
| Clustered OLS | 3/9 | 3.9e-11 | 8.61e-17 |
| Fixed effects | 6/9 | 2.18e-12 | 4.88e-18 |
| IV / 2SLS | 3/9 | 2.38e-11 | 2.5e-16 |
| Logit | 9/9 | 7.46e-17 | 4.68e-19 |

## Workload grid

All times below are individual command timings in milliseconds. The grid covers changes in workload size. Use the paired runs above to estimate the effect of the new scheduling. Some runs overlapped other CPU work, including Stata checks on separate cores. No Stata/MP configuration was measured.

| Label | Build |
| --- | --- |
| SE 14 and SE 17 | Stata/SE 14.2 and 17.0, one core each |
| Rustata | Upstream Rustata at `4ef89a0` |
| Prior MP | Rustata/MP at `23f244a` |
| New MP | Rustata/MP at `9a7f535` |

The number after a Rustata build name is its session thread limit. Both MP builds used the default automatic MP limit. The machine had a Ryzen 9 7950X with 16 cores and 32 logical processors. We used the Cargo release profile with Rust 1.94.1. The one- and eight-thread runs used CPU 0 and CPUs 0–7 respectively. The 32-thread runs used all logical processors.

### 100,000 observations

| Model | Regressors | SE 14 | SE 17 | Rustata 1 | New MP 1 | Rustata 8 | Prior MP 8 | New MP 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OLS | 10 | 27.00 | 92.00 | 6.09 | 4.35 | 2.72 | 2.64 | 2.64 |
| Clustered OLS | 10 | 32.00 | 32.00 | 8.75 | 5.85 | 3.16 | 3.20 | 3.18 |
| Fixed effects | 10 | 188.00 | 183.00 | 27.81 | 20.61 | 9.66 | 9.42 | 8.39 |
| IV / 2SLS | 10 | 196.00 | 182.00 | 18.89 | 12.26 | 14.67 | 13.33 | 7.70 |
| Logit | 10 | 210.00 | 279.00 | 43.29 | 29.97 | 23.80 | 20.67 | 21.38 |
| OLS | 50 | 144.00 | 192.00 | 33.02 | 25.00 | 14.58 | 14.56 | 14.67 |
| Clustered OLS | 50 | 182.00 | 163.00 | 33.58 | 25.34 | 9.98 | 9.73 | 9.51 |
| Fixed effects | 50 | 778.00 | 701.00 | 111.20 | 97.85 | 29.25 | 29.06 | 23.56 |
| IV / 2SLS | 50 | 1,055.00 | 905.00 | 94.89 | 71.53 | 70.57 | 69.69 | 33.51 |
| Logit | 50 | 683.00 | 702.00 | 267.67 | 185.12 | 66.89 | 64.97 | 64.23 |
| OLS | 100 | 401.00 | 414.00 | 69.70 | 55.88 | 29.48 | 29.54 | 29.54 |
| Clustered OLS | 100 | 499.00 | 427.00 | 71.80 | 59.82 | 20.04 | 19.98 | 20.39 |
| Fixed effects | 100 | 1,912.00 | 1,667.00 | 237.20 | 213.72 | 55.96 | 57.06 | 45.33 |
| IV / 2SLS | 100 | 3,113.00 | 2,633.00 | 216.34 | 167.15 | 155.52 | 164.00 | 72.47 |
| Logit | 100 | 1,738.00 | 1,683.00 | 821.49 | 572.42 | 150.54 | 152.62 | 153.47 |

### 1,000,000 observations

| Model | Regressors | SE 14 | SE 17 | Rustata 1 | New MP 1 | Rustata 8 | Prior MP 8 | New MP 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OLS | 10 | 215.00 | 278.00 | 63.63 | 44.94 | 28.36 | 28.12 | 28.45 |
| Clustered OLS | 10 | 293.00 | 266.00 | 89.61 | 61.67 | 28.61 | 28.88 | 28.53 |
| Fixed effects | 10 | 1,833.00 | 1,718.00 | 271.84 | 211.02 | 96.89 | 96.73 | 82.17 |
| IV / 2SLS | 10 | 1,817.00 | 1,711.00 | 172.89 | 120.39 | 122.54 | 123.95 | 63.48 |
| Logit | 10 | 1,209.00 | 1,161.00 | 451.26 | 320.46 | 170.32 | 177.01 | 217.03 |
| OLS | 50 | 1,387.00 | 1,298.00 | 496.00 | 397.93 | 177.30 | 181.71 | 179.13 |
| Clustered OLS | 50 | 1,876.00 | 1,600.00 | 496.13 | 444.67 | 202.08 | 200.73 | 200.39 |
| Fixed effects | 50 | 7,703.00 | 6,848.00 | 1,156.67 | 1,001.13 | 380.36 | 375.61 | 323.78 |
| IV / 2SLS | 50 | 10,333.00 | 8,628.00 | 997.42 | 738.37 | 741.11 | 710.31 | 361.84 |
| Logit | 50 | 5,894.00 | 5,761.00 | 2,583.14 | 1,696.97 | 578.52 | 566.56 | 567.49 |
| OLS | 100 | 3,969.00 | 3,426.00 | 1,240.41 | 910.50 | 373.94 | 382.81 | 380.87 |
| Clustered OLS | 100 | 4,891.00 | 4,156.00 | 1,283.97 | 909.62 | 421.69 | 429.82 | 421.88 |
| Fixed effects | 100 | 19,177.00 | 16,868.00 | 2,548.33 | 2,123.72 | 726.30 | 757.84 | 628.03 |
| IV / 2SLS | 100 | 30,774.00 | 26,062.00 | 2,322.40 | 1,694.07 | 1,583.87 | 1,564.49 | 738.88 |
| Logit | 100 | 16,301.00 | 15,417.00 | 6,191.23 | 5,311.79 | 1,312.37 | 1,313.20 | 1,317.03 |

### 10,000,000 observations

| Model | Regressors | SE 14 | SE 17 | Rustata 1 | New MP 1 | Rustata 8 | Prior MP 8 | New MP 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OLS | 10 | 2,070.00 | 2,064.00 | 478.67 | 497.39 | 321.04 | 322.83 | 319.44 |
| Clustered OLS | 10 | 3,070.00 | 2,872.00 | 912.12 | 912.35 | 555.18 | 558.98 | 551.56 |
| Fixed effects | 10 | 18,418.00 | 18,157.00 | 2,631.43 | 2,611.35 | 1,386.60 | 1,398.89 | 1,248.08 |
| IV / 2SLS | 10 | 17,677.00 | 16,882.00 | 1,670.76 | 1,796.55 | 1,559.03 | 1,570.58 | 1,041.70 |
| Logit | 10 | 11,210.00 | 10,188.00 | 3,805.96 | 3,848.79 | 2,203.62 | 3,231.87 | 2,547.23 |
| OLS | 50 | 13,798.00 | 12,259.00 | 3,983.28 | 4,042.88 | 1,670.68 | 1,754.79 | 1,774.35 |
| Clustered OLS | 50 | 18,643.00 | 16,383.00 | 4,835.00 | 4,742.16 | 1,910.00 | 1,967.86 | 2,012.89 |
| Fixed effects | 50 | 76,089.00 | 68,316.00 | 11,679.26 | 11,549.31 | 4,291.30 | 4,266.19 | 3,700.58 |
| IV / 2SLS | 50 | 101,332.00 | 87,494.00 | 9,159.00 | 9,146.33 | 8,390.71 | 8,193.29 | 4,483.46 |
| Logit | 50 | 62,314.00 | 55,351.00 | 20,490.17 | 18,906.34 | 6,704.46 | 6,464.58 | 6,341.71 |
| OLS | 100 | 39,955.00 | 33,930.00 | 9,976.54 | 9,426.35 | 3,692.00 | 3,877.03 | 3,640.22 |
| Clustered OLS | 100 | 48,298.00 | 41,282.00 | 12,848.85 | 11,052.14 | 3,957.57 | 4,065.37 | 3,909.77 |
| Fixed effects | 100 | 208,313.00 | 167,525.00 | 24,345.07 | 23,911.25 | 8,488.49 | 8,181.69 | 6,830.97 |
| IV / 2SLS | 100 | 307,319.00 | 274,002.00 | 20,701.32 | 19,848.04 | 20,915.19 | 17,713.64 | 9,545.48 |
| Logit | 100 | 161,196.00 | 150,107.00 | 59,747.36 | 58,117.12 | 14,550.83 | 14,468.45 | 14,319.24 |

## Reproduction

The [driver](../scripts/bench-mp-estimation.py) generates synthetic panels of 20 observations per firm using NumPy 2.6.0 and pandas 3.1.2 with seed 20270101. The regressor count excludes the constant. The first regressor contains a shock shared with the outcome. The IV model instruments it with one independent variable. The clustered model clusters by firm. Fixed effects absorb firm means. Logit has a separate binary outcome. The timer excludes file loading, panel setup and the extraction of the coefficient vector and covariance matrix.

For the paired comparison, pass the prior and new MP binaries. Run from the repository root with Python, NumPy and pandas available. The CLI itself has no Python dependency.

```sh
python3 scripts/bench-mp-estimation.py ./prior/rustata-cli ./target/release/rustata-cli \
  --rows 1000000 --columns 10 50 100 --models fe iv --threads 8 --rounds 6 --pin > paired.csv
```

Use `--columns 100 --threads 1 --rounds 4` or `--columns 100 --threads 32 --rounds 6` for the other limits. For the grid, pass the upstream and new binaries and optionally both local Stata/SE executables. The largest case used about 25 GiB of resident memory per Rustata process. Start with `--rows 100000` on smaller machines. The `--pin` option requires Linux.

```sh
python3 scripts/bench-mp-estimation.py ./upstream/rustata-cli ./target/release/rustata-cli \
  --threads 8 --pin --stata-se stata14 stata17 > grid.csv
```

Repeat with `--threads 1` for the single-thread columns or substitute the prior MP binary for the new one. The driver reports times, a digest of all coefficients and covariance elements, and maximum absolute differences from the first binary. To check the extra MP worker limit separately, add `--mp-threads 1`, `--mp-threads 3` or `--mp-threads auto`.
