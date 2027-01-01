# Regression benchmarks

## Four-way comparison

The [README chart](../README.md#regression-benchmarks) compares one million observations and 100 regressors. Each entry is the median of three fresh runs on the same synthetic panel. The nine configurations ran one at a time, with the order reversed on the second round. Each Stata/SE version used one processor. The automatic run reported a 32-thread limit on every round.

The fixed columns show **Rustata → Rustata/MP** in milliseconds. The last column is a separate MP run with no fixed session limit.

| Model | SE 14 | SE 17 | 1 thread | 8 threads | 32 threads | MP auto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OLS | 3,822.00 | 3,274.00 | 913.73 → 912.18 | 369.96 → 377.11 | 344.06 → 338.76 | 348.50 |
| Clustered OLS | 4,624.00 | 3,980.00 | 940.57 → 911.35 | 424.38 → 425.35 | 389.28 → 391.16 | 382.22 |
| Fixed effects | 18,290.00 | 15,971.00 | 2,125.26 → 2,119.57 | 719.16 → 623.76 | 674.88 → 577.11 | 579.67 |
| IV / 2SLS | 28,951.00 | 24,695.00 | 1,706.60 → 1,697.04 | 1,612.55 → 751.54 | 1,603.53 → 719.69 | 721.98 |
| Logit | 15,649.00 | 14,599.00 | 5,421.16 → 5,374.70 | 1,327.66 → 1,358.45 | 1,439.45 → 1,458.63 | 1,531.37 |

### Fixed 32 and automatic runs

Both settings gave MP the same scheduling policy and the same thread ceiling on this machine. The table shows all three measurements in milliseconds, in round order. Fixed effects varied substantially between runs. Three rounds give a limited view of that variation.

| Model | Fixed 32 · runs 1 / 2 / 3 | MP auto · runs 1 / 2 / 3 |
| --- | ---: | ---: |
| OLS | 338.76 / 338.36 / 344.65 | 348.50 / 343.51 / 356.39 |
| Clustered OLS | 391.16 / 398.32 / 384.49 | 382.22 / 337.57 / 394.26 |
| Fixed effects | 585.92 / 573.77 / 577.11 | 580.06 / 402.32 / 579.67 |
| IV / 2SLS | 741.23 / 719.69 / 715.32 | 739.06 / 699.92 / 721.98 |
| Logit | 1,467.69 / 1,444.17 / 1,458.63 | 1,541.65 / 1,531.37 / 1,525.66 |

The single measurements for this panel in the [workload grid](#workload-grid) come from a separate run. The [paired runs](#paired-runs-on-one-million-observations) compare two MP builds and use a different command sequence.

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

For each configuration we compared all 2,445 coefficients and 193,845 covariance entries from the 45 fits. Upstream Rustata and the new MP build agreed bit for bit at 1, 8 and 32 threads. The separate MP `auto` runs and the prior MP build at eight threads matched those results too. Stata/SE 14.2 and 17.0 agreed bit for bit with each other. The number of observations was checked on every run. Every Logit fit converged.

Against either Stata version, **24 of 45 fits** met a maximum scaled difference of 1e-12. We divided each absolute difference by the larger of 1 and the absolute Stata value. The largest absolute coefficient difference was 3.9e-11. The largest absolute covariance difference was 2.5e-16. The same discrepancies were present in upstream Rustata.

| Model | Fits within 1e-12 | Max absolute coefficient difference | Max absolute covariance difference |
| --- | ---: | ---: | ---: |
| OLS | 3/9 | 3.9e-11 | 4.26e-17 |
| Clustered OLS | 3/9 | 3.9e-11 | 8.61e-17 |
| Fixed effects | 6/9 | 2.18e-12 | 4.88e-18 |
| IV / 2SLS | 3/9 | 2.38e-11 | 2.5e-16 |
| Logit | 9/9 | 7.46e-17 | 4.68e-19 |

## Workload grid

Each entry is one command timing in milliseconds. The grid combines the original measurements with separate runs for 32 threads and MP `auto`. Some of the original runs overlapped other CPU work, including Stata checks on separate cores. Small differences can reflect run-to-run variation. Use the paired runs above to estimate the effect of the new scheduling. Both Stata versions were SE editions.

| Label | Build |
| --- | --- |
| SE 14 and SE 17 | Stata/SE 14.2 and 17.0, one core each |
| Rustata | Upstream Rustata at `4ef89a0` |
| Prior MP | Rustata/MP at `23f244a` |
| New MP | Rustata/MP at `9a7f535` |

Each fixed thread column shows **upstream Rustata → new Rustata/MP**. The last column preserves the earlier eight-thread MP result for comparison. The fixed runs used `--threads` and left `--mp-threads` at its default. For **MP auto**, the driver passed `--mp-threads auto`, omitted `--threads`, cleared thread overrides and left CPU affinity unrestricted. It verified `c(mpthreads_setting)`, checked that `c(mpthreads)` matched `c(processors)` and recorded the limit. All nine panels reported 32 logical processors. Auto and fixed 32 therefore used the same worker limit in separate runs. Individual operations can use fewer workers.

We used a Ryzen 9 7950X with 16 cores and 32 logical processors, Rust 1.94.1 and the Cargo release profile. The fixed Rustata runs used CPU 0, CPUs 0–7 or all 32 logical processors. Each Stata/SE run used one core.

### 100,000 observations

| Model | Regressors | SE 14 | SE 17 | 1 thread | 8 threads | 32 threads | MP auto | Prior MP 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OLS | 10 | 27.00 | 92.00 | 6.09 → 4.35 | 2.72 → 2.64 | 3.21 → 3.50 | 3.68 | 2.64 |
| Clustered OLS | 10 | 32.00 | 32.00 | 8.75 → 5.85 | 3.16 → 3.18 | 3.82 → 3.96 | 5.02 | 3.20 |
| Fixed effects | 10 | 188.00 | 183.00 | 27.81 → 20.61 | 9.66 → 8.39 | 11.24 → 11.22 | 11.59 | 9.42 |
| IV / 2SLS | 10 | 196.00 | 182.00 | 18.89 → 12.26 | 14.67 → 7.70 | 15.19 → 9.52 | 9.61 | 13.33 |
| Logit | 10 | 210.00 | 279.00 | 43.29 → 29.97 | 23.80 → 21.38 | 31.25 → 24.64 | 29.52 | 20.67 |
| OLS | 50 | 144.00 | 192.00 | 33.02 → 25.00 | 14.58 → 14.67 | 15.57 → 16.03 | 15.18 | 14.56 |
| Clustered OLS | 50 | 182.00 | 163.00 | 33.58 → 25.34 | 9.98 → 9.51 | 10.01 → 11.22 | 13.73 | 9.73 |
| Fixed effects | 50 | 778.00 | 701.00 | 111.20 → 97.85 | 29.25 → 23.56 | 34.94 → 28.34 | 29.80 | 29.06 |
| IV / 2SLS | 50 | 1,055.00 | 905.00 | 94.89 → 71.53 | 70.57 → 33.51 | 73.53 → 38.50 | 38.64 | 69.69 |
| Logit | 50 | 683.00 | 702.00 | 267.67 → 185.12 | 66.89 → 64.23 | 83.46 → 65.87 | 67.91 | 64.97 |
| OLS | 100 | 401.00 | 414.00 | 69.70 → 55.88 | 29.48 → 29.54 | 29.60 → 31.33 | 30.06 | 29.54 |
| Clustered OLS | 100 | 499.00 | 427.00 | 71.80 → 59.82 | 20.04 → 20.39 | 25.13 → 27.07 | 25.56 | 19.98 |
| Fixed effects | 100 | 1,912.00 | 1,667.00 | 237.20 → 213.72 | 55.96 → 45.33 | 59.60 → 47.27 | 48.63 | 57.06 |
| IV / 2SLS | 100 | 3,113.00 | 2,633.00 | 216.34 → 167.15 | 155.52 → 72.47 | 158.84 → 74.39 | 74.04 | 164.00 |
| Logit | 100 | 1,738.00 | 1,683.00 | 821.49 → 572.42 | 150.54 → 153.47 | 137.16 → 143.38 | 148.30 | 152.62 |

### 1,000,000 observations

| Model | Regressors | SE 14 | SE 17 | 1 thread | 8 threads | 32 threads | MP auto | Prior MP 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OLS | 10 | 215.00 | 278.00 | 63.63 → 44.94 | 28.36 → 28.45 | 28.02 → 27.90 | 28.02 | 28.12 |
| Clustered OLS | 10 | 293.00 | 266.00 | 89.61 → 61.67 | 28.61 → 28.53 | 34.47 → 33.18 | 32.72 | 28.88 |
| Fixed effects | 10 | 1,833.00 | 1,718.00 | 271.84 → 211.02 | 96.89 → 82.17 | 96.83 → 87.61 | 86.79 | 96.73 |
| IV / 2SLS | 10 | 1,817.00 | 1,711.00 | 172.89 → 120.39 | 122.54 → 63.48 | 126.83 → 68.48 | 67.36 | 123.95 |
| Logit | 10 | 1,209.00 | 1,161.00 | 451.26 → 320.46 | 170.32 → 217.03 | 295.25 → 229.28 | 234.80 | 177.01 |
| OLS | 50 | 1,387.00 | 1,298.00 | 496.00 → 397.93 | 177.30 → 179.13 | 166.71 → 172.07 | 168.78 | 181.71 |
| Clustered OLS | 50 | 1,876.00 | 1,600.00 | 496.13 → 444.67 | 202.08 → 200.39 | 193.94 → 192.50 | 198.99 | 200.73 |
| Fixed effects | 50 | 7,703.00 | 6,848.00 | 1,156.67 → 1,001.13 | 380.36 → 323.78 | 349.75 → 299.48 | 299.56 | 375.61 |
| IV / 2SLS | 50 | 10,333.00 | 8,628.00 | 997.42 → 738.37 | 741.11 → 361.84 | 725.52 → 331.16 | 341.00 | 710.31 |
| Logit | 50 | 5,894.00 | 5,761.00 | 2,583.14 → 1,696.97 | 578.52 → 567.49 | 726.03 → 700.43 | 716.13 | 566.56 |
| OLS | 100 | 3,969.00 | 3,426.00 | 1,240.41 → 910.50 | 373.94 → 380.87 | 347.55 → 343.94 | 355.76 | 382.81 |
| Clustered OLS | 100 | 4,891.00 | 4,156.00 | 1,283.97 → 909.62 | 421.69 → 421.88 | 388.46 → 340.67 | 351.71 | 429.82 |
| Fixed effects | 100 | 19,177.00 | 16,868.00 | 2,548.33 → 2,123.72 | 726.30 → 628.03 | 676.70 → 406.63 | 404.12 | 757.84 |
| IV / 2SLS | 100 | 30,774.00 | 26,062.00 | 2,322.40 → 1,694.07 | 1,583.87 → 738.88 | 1,547.73 → 707.25 | 713.36 | 1,564.49 |
| Logit | 100 | 16,301.00 | 15,417.00 | 6,191.23 → 5,311.79 | 1,312.37 → 1,317.03 | 1,434.94 → 1,483.10 | 1,492.76 | 1,313.20 |

### 10,000,000 observations

| Model | Regressors | SE 14 | SE 17 | 1 thread | 8 threads | 32 threads | MP auto | Prior MP 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OLS | 10 | 2,070.00 | 2,064.00 | 478.67 → 497.39 | 321.04 → 319.44 | 306.65 → 308.26 | 306.91 | 322.83 |
| Clustered OLS | 10 | 3,070.00 | 2,872.00 | 912.12 → 912.35 | 555.18 → 551.56 | 540.05 → 524.91 | 536.01 | 558.98 |
| Fixed effects | 10 | 18,418.00 | 18,157.00 | 2,631.43 → 2,611.35 | 1,386.60 → 1,248.08 | 1,332.15 → 1,137.85 | 1,149.40 | 1,398.89 |
| IV / 2SLS | 10 | 17,677.00 | 16,882.00 | 1,670.76 → 1,796.55 | 1,559.03 → 1,041.70 | 1,605.39 → 1,018.67 | 1,014.65 | 1,570.58 |
| Logit | 10 | 11,210.00 | 10,188.00 | 3,805.96 → 3,848.79 | 2,203.62 → 2,547.23 | 2,058.81 → 2,037.58 | 2,604.20 | 3,231.87 |
| OLS | 50 | 13,798.00 | 12,259.00 | 3,983.28 → 4,042.88 | 1,670.68 → 1,774.35 | 1,669.89 → 1,644.63 | 1,644.75 | 1,754.79 |
| Clustered OLS | 50 | 18,643.00 | 16,383.00 | 4,835.00 → 4,742.16 | 1,910.00 → 2,012.89 | 1,860.90 → 1,844.93 | 1,884.42 | 1,967.86 |
| Fixed effects | 50 | 76,089.00 | 68,316.00 | 11,679.26 → 11,549.31 | 4,291.30 → 3,700.58 | 4,018.48 → 3,342.65 | 3,317.71 | 4,266.19 |
| IV / 2SLS | 50 | 101,332.00 | 87,494.00 | 9,159.00 → 9,146.33 | 8,390.71 → 4,483.46 | 8,028.00 → 4,504.14 | 4,411.92 | 8,193.29 |
| Logit | 50 | 62,314.00 | 55,351.00 | 20,490.17 → 18,906.34 | 6,704.46 → 6,341.71 | 7,306.40 → 7,181.62 | 7,277.34 | 6,464.58 |
| OLS | 100 | 39,955.00 | 33,930.00 | 9,976.54 → 9,426.35 | 3,692.00 → 3,640.22 | 3,211.53 → 3,314.22 | 3,190.56 | 3,877.03 |
| Clustered OLS | 100 | 48,298.00 | 41,282.00 | 12,848.85 → 11,052.14 | 3,957.57 → 3,909.77 | 3,458.22 → 3,485.80 | 3,443.94 | 4,065.37 |
| Fixed effects | 100 | 208,313.00 | 167,525.00 | 24,345.07 → 23,911.25 | 8,488.49 → 6,830.97 | 7,542.99 → 6,383.01 | 6,268.21 | 8,181.69 |
| IV / 2SLS | 100 | 307,319.00 | 274,002.00 | 20,701.32 → 19,848.04 | 20,915.19 → 9,545.48 | 17,182.38 → 8,988.40 | 8,902.85 | 17,713.64 |
| Logit | 100 | 161,196.00 | 150,107.00 | 59,747.36 → 58,117.12 | 14,550.83 → 14,319.24 | 16,609.54 → 17,073.67 | 16,294.47 | 14,468.45 |

## Reproduction

The [driver](../scripts/bench-mp-estimation.py) generates synthetic panels of 20 observations per firm using NumPy 2.6.0 and pandas 3.1.2 with seed 20270101. The regressor count excludes the constant. The first regressor contains a shock shared with the outcome. The IV model instruments it with one independent variable. The clustered model clusters by firm. Fixed effects absorb firm means. Logit has a separate binary outcome. The timer excludes file loading, panel setup and the extraction of the coefficient vector and covariance matrix.

For the paired comparison, pass the prior and new MP binaries. Run from the repository root with Python, NumPy and pandas available. The CLI itself has no Python dependency.

```sh
python3 scripts/bench-mp-estimation.py ./prior/rustata-cli ./target/release/rustata-cli \
  --rows 1000000 --columns 10 50 100 --models fe iv --threads 8 --rounds 6 --pin > paired.csv
```

Use `--columns 100 --threads 1 --rounds 4` or `--columns 100 --threads 32 --rounds 6` for the other limits. The `--pin` option requires Linux and applies only to the fixed runs. The largest panel used about 25 GiB of resident memory per Rustata process. Start with `--rows 100000` on smaller machines.

For the four-way README chart, pass the upstream binary first, the current MP binary second and the two local Stata/SE executables after `--stata-se`. The driver reverses the configuration order on the second round. Compute the median of `ms` for each combination of `model`, `build` and `threads`. The `MP auto` build label distinguishes the automatic run from the fixed run even when they report the same thread count.

```sh
python3 scripts/bench-mp-estimation.py ./upstream/rustata-cli ./target/release/rustata-cli \
  --rows 1000000 --columns 100 --threads 1 8 32 --include-auto \
  --stata-se stata14 stata17 --rounds 3 --pin > regression-chart.csv
```

To time all 45 cases once, omit the panel and round arguments. The following command runs each configuration in a fresh process. The earlier MP column can be reproduced separately by substituting the prior binary as the candidate and using `--threads 8`.

```sh
python3 scripts/bench-mp-estimation.py ./upstream/rustata-cli ./target/release/rustata-cli \
  --threads 1 8 32 --include-auto --pin --stata-se stata14 stata17 > grid.csv
```

Omit `--stata-se stata14 stata17` for a Rustata-only run. The CSV includes the observed session limit, the time, a digest of all coefficients and covariance elements, and maximum absolute differences from the first baseline thread count. Use `--mp-threads 1` or `--mp-threads 3` to limit only the candidate's extra MP work in fixed sessions. The additional run requested by `--include-auto` always uses automatic settings.
