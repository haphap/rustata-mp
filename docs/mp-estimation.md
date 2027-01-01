# Regression benchmarks

## Four-way comparison

The [README chart](../README.md#regression-benchmarks) compares Stata/SE 14.2 and 17.0, [Rustata `263bde6`](https://github.com/AIEconomist/rustata/commit/263bde6a485c85d5d3aa09f1098be95f08e8b825) and [Rustata/MP `c15799d`](https://github.com/haphap/rustata-mp/commit/c15799dfcd66fb70f5c0feb327d5592600fc6592). Each cell shows the median of three runs on one million observations with 100 regressors. The first round also appears in the [workload grid](#workload-grid).

The fixed columns show **Rustata → Rustata/MP** in milliseconds. The last column is a separate MP run with no fixed session limit.

| Model | SE 14 | SE 17 | 1 thread | 8 threads | 32 threads | MP auto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OLS | 3,999.00 | 3,410.00 | 870.66 → 869.62 | 383.17 → 381.20 | 357.66 → 365.72 | 366.66 |
| Clustered OLS | 4,978.00 | 4,147.00 | 919.59 → 868.40 | 431.61 → 431.75 | 388.37 → 362.45 | 361.46 |
| Fixed effects | 19,048.00 | 16,772.00 | 1,466.52 → 1,467.45 | 679.35 → 604.05 | 650.91 → 399.54 | 394.65 |
| IV / 2SLS | 30,922.00 | 25,842.00 | 1,810.38 → 1,771.51 | 1,604.71 → 769.60 | 1,591.12 → 761.19 | 780.47 |
| Logit | 16,275.00 | 15,237.00 | 5,828.81 → 5,977.16 | 1,178.29 → 1,122.98 | 1,434.39 → 1,407.67 | 1,395.24 |

### Fixed 32 and automatic runs

The two MP settings resolved to the same limit in every run. These are three independent timings per setting, in milliseconds. Small differences can reflect run-to-run variation.

| Model | Fixed 32 · runs 1 / 2 / 3 | MP auto · runs 1 / 2 / 3 |
| --- | ---: | ---: |
| OLS | 368.29 / 364.73 / 365.72 | 369.05 / 354.58 / 366.66 |
| Clustered OLS | 362.45 / 359.53 / 365.29 | 358.03 / 361.46 / 366.77 |
| Fixed effects | 399.54 / 398.04 / 402.19 | 390.91 / 394.65 / 394.97 |
| IV / 2SLS | 775.19 / 761.19 / 756.60 | 780.47 / 735.00 / 786.89 |
| Logit | 1,407.67 / 1,550.73 / 1,403.93 | 1,353.98 / 1,435.44 / 1,395.24 |

## OLS version comparison

The [main chart](#four-way-comparison) shows three-run medians. Between benchmark sessions with one million rows and 100 regressors, median OLS time in MP rose from 338.76 to 365.72 ms at 32 threads and from 348.50 to 366.66 ms on `auto`. We repeated OLS alone, alternating old and new release binaries on the same inputs. Both `ols_direct.rs` and `gram.rs` match the corresponding upstream files in each version. The ordinary OLS solver takes its worker count from `c(processors)`.

Each entry is a median in milliseconds. Negative percentages mean the new MP took less time. The last column counts rounds where the new MP took less time than the previous MP. Both inputs have 100 regressors.

| Rows | Threads | Rounds | Old Rustata | Old MP | Rustata | MP | MP time change | New MP faster |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000,000 | 1 | 4 | 959.11 | 953.40 | 871.53 | 863.97 | -9.38% | 4/4 |
| 1,000,000 | 8 | 8 | 382.04 | 389.70 | 382.59 | 385.47 | -1.09% | 4/8 |
| 1,000,000 | 32 | 8 | 354.74 | 357.11 | 356.21 | 361.24 | +1.16% | 4/8 |
| 1,000,000 | auto | 8 | — | 354.20 | — | 362.09 | +2.23% | 4/8 |
| 10,000,000 | 8 | 4 | 3,805.03 | 3,777.74 | 3,736.72 | 3,772.28 | -0.14% | 3/4 |
| 10,000,000 | 32 | 4 | 3,347.84 | 3,340.98 | 3,335.79 | 3,344.00 | +0.09% | 3/4 |
| 10,000,000 | auto | 4 | — | 3,370.71 | — | 3,345.12 | -0.76% | 3/4 |

At one million observations the 32-thread and automatic runs each split evenly. At 32 threads the earlier MP ranged from 339.9 to 384.0 ms and the current MP from 346.8 to 373.5 ms. The earlier 8% increase did not recur in this comparison. At ten million observations the median MP times changed by less than 1% at both fixed thread limits and on `auto`.

We also ran four pairs of ten-million-row fits on MP `auto`, alternating the order of two conditions. Running alone took a median 3,368.45 ms. With both Stata/SE versions simultaneously fitting one-million-row models on CPUs 8 and 11, the median rose to 3,484.09 ms (+3.43%). All four concurrent fits were slower. This illustrates a source of variation in the large grid. The Rustata runs in the one-million-row headline chart started after both Stata jobs finished.

The earlier upstream was `4ef89a0`. We used the previous Linux MP benchmark binary. Its source manifest differs from `997f5f6` only in the comment and WebAssembly condition on the OLS row threshold. Both Linux builds use 32,768 rows. We rotated the four binaries at each fixed thread count so each occupied each position equally often. Automatic runs alternated the two MP versions. Every coefficient and covariance entry matched across all four binaries.

To repeat a two-build comparison, pass the earlier executable first and the current executable second to the [driver](../scripts/bench-mp-estimation.py). For example, use `--rows 1000000 --columns 100 --threads 8 32 --models ols --rounds 8 --pin` for fixed limits. To compare automatic settings, run each MP build as the candidate with `--include-auto` and compare the `MP auto` rows.

## Changes in MP

In `ivregress`, MP now uses the session's MP limit for regressor screening, conversion of the design and instrument matrices to row-major storage, and selected dense cross products. Each worker computes whole tiles in observation order. In `xtreg, fe`, MP checks the variation of separate columns in parallel and computes fitted values for disjoint blocks of rows in coefficient order.

Both paths start at 32,768 observations and respect `--mp-threads`. A limit of 1 disables the added work while the session retains its upstream parallelism. Small cross products also use the existing serial path. These changes leave the OLS, clustered OLS and Logit commands as controls.

The merge keeps upstream's sparse columns in fixed-effects fits. Workers use absolute row indices to read the listed entries and write disjoint ranges of fitted values.

## Paired runs on one million observations

Each pair ran fixed effects then IV in a fresh process for each build. We alternated which build went first. Speedup is the ratio of the unrounded Rustata and MP medians. The last column counts pairs in which MP took less time. These two-command runs are separate from the five-command chart above.

| Model | Regressors | Threads | Rustata (ms) | MP (ms) | Speedup | MP faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed effects | 100 | 1 | 1,611.11 | 1,659.26 | 0.97× | 0/4 |
| Fixed effects | 10 | 8 | 95.64 | 85.16 | 1.12× | 6/6 |
| Fixed effects | 50 | 8 | 350.03 | 316.83 | 1.10× | 6/6 |
| Fixed effects | 100 | 8 | 698.57 | 632.05 | 1.11× | 6/6 |
| Fixed effects | 100 | 32 | 651.37 | 617.90 | 1.05× | 5/6 |
| IV / 2SLS | 100 | 1 | 1,608.61 | 1,791.48 | 0.90× | 0/4 |
| IV / 2SLS | 10 | 8 | 116.50 | 69.64 | 1.67× | 6/6 |
| IV / 2SLS | 50 | 8 | 769.92 | 430.90 | 1.79× | 6/6 |
| IV / 2SLS | 100 | 8 | 1,799.40 | 985.24 | 1.83× | 6/6 |
| IV / 2SLS | 100 | 32 | 1,589.05 | 1,012.53 | 1.57× | 6/6 |

## Numerical checks

For each configuration, Rustata and Rustata/MP agreed **bit for bit on all 2,445 coefficients and 193,845 covariance entries** across all 45 cases. This includes 1, 8 and 32 threads and the separate MP `auto` run. Stata/SE 14.2 and 17.0 also agreed bit for bit with each other. Every fit used the expected number of observations and every Logit fit converged.

Against each Stata version, **24 of 45 fits** met the threshold `abs(x - ref) <= 1e-12 * max(1, abs(ref))` for every entry. The largest absolute differences were 3.90e-11 for a coefficient and 2.50e-16 for a covariance entry. Both Rustata builds had the same differences. The maximum scaled difference was 2.22e-11. All 45 fits were within 1e-10. The largest absolute coefficient differences occurred in OLS and clustered OLS on the 10-million-row panels.

| Model | Fits within 1e-12 | Max abs. Δ coefficient | Max abs. Δ covariance | Max scaled Δ |
| --- | ---: | ---: | ---: | ---: |
| OLS | 3/9 | 3.90e-11 | 4.26e-17 | 2.22e-11 |
| Clustered OLS | 3/9 | 3.90e-11 | 8.61e-17 | 2.22e-11 |
| Fixed effects | 6/9 | 2.18e-12 | 4.88e-18 | 2.18e-12 |
| IV / 2SLS | 3/9 | 2.38e-11 | 2.50e-16 | 2.21e-11 |
| Logit | 9/9 | 7.46e-17 | 4.68e-19 | 7.46e-17 |

<details>
<summary>Maximum scaled difference from either Stata version in all 45 fits</summary>

Each entry is the maximum of `abs(x - ref) / max(1, abs(ref))`, across the full coefficient vector and covariance matrix. The pass counts above use unrounded values.

| Rows | Regressors | OLS | Clustered OLS | Fixed effects | IV / 2SLS | Logit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100,000 | 10 | 9.681e-14 | 9.681e-14 | 2.520e-14 | 9.470e-14 | 3.166e-17 |
| 100,000 | 50 | 9.648e-14 | 9.648e-14 | 2.487e-14 | 9.492e-14 | 4.879e-17 |
| 100,000 | 100 | 9.737e-14 | 9.737e-14 | 2.520e-14 | 9.470e-14 | 1.366e-17 |
| 1,000,000 | 10 | 2.715e-12 | 2.715e-12 | 3.376e-13 | 2.712e-12 | 7.459e-17 |
| 1,000,000 | 50 | 2.715e-12 | 2.715e-12 | 3.373e-13 | 2.711e-12 | 2.017e-17 |
| 1,000,000 | 100 | 2.715e-12 | 2.715e-12 | 3.369e-13 | 2.711e-12 | 5.204e-17 |
| 10,000,000 | 10 | 2.215e-11 | 2.215e-11 | 2.183e-12 | 2.213e-11 | 9.704e-18 |
| 10,000,000 | 50 | 2.215e-11 | 2.215e-11 | 2.183e-12 | 2.213e-11 | 1.576e-17 |
| 10,000,000 | 100 | 2.215e-11 | 2.215e-11 | 2.182e-12 | 2.213e-11 | 1.670e-17 |

</details>

We also ran 60 checks on the 100,000-row panels, with eight session threads and MP limits of `1`, `3`, `32` and `auto`. The effective limits were 1, 3, 8 and 8. Every coefficient and covariance entry matched upstream Rustata bit for bit.

## Workload grid

The tables show one measurement per command in milliseconds. Each fixed thread column shows **Rustata → Rustata/MP**. The final column gives MP `auto`. The fixed runs used `--threads` and the default MP setting. The automatic runs used `--mp-threads auto` with no `--threads` argument, no thread environment overrides and unrestricted CPU affinity. We checked `c(mpthreads_setting)`, `c(mpthreads)` and `c(processors)`. All nine panels reported a 32-thread ceiling. Individual operations can use fewer workers.

We used a Ryzen 9 7950X with 16 cores and 32 logical processors, Rust 1.94.1 and the Cargo release profile. Fixed Rustata runs used CPU 0, CPUs 0–7 or all 32 logical processors. The Rustata configurations ran one at a time, reversing order for the second round of the main chart. Stata/SE 14.2 and 17.0 ran on CPUs 8 and 11 concurrently. Compilation overlapped some Stata and single-thread Rustata runs. The first part of the Rustata grid overlapped the final Stata runs. The Rustata headline and paired timings were measured separately after the other jobs completed. The reproduction commands below run all configurations sequentially. Use the [paired runs](#paired-runs-on-one-million-observations) to estimate the effect of MP scheduling.

### 100,000 observations

| Model | Regressors | SE 14 | SE 17 | 1 thread | 8 threads | 32 threads | MP auto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OLS | 10 | 27.00 | 100.00 | 3.46 → 3.53 | 2.79 → 2.78 | 3.11 → 3.10 | 3.28 |
| Clustered OLS | 10 | 33.00 | 33.00 | 3.55 → 3.65 | 1.94 → 2.07 | 3.12 → 3.19 | 3.14 |
| Fixed effects | 10 | 195.00 | 188.00 | 11.97 → 12.29 | 6.31 → 5.80 | 8.51 → 8.26 | 8.77 |
| IV / 2SLS | 10 | 206.00 | 185.00 | 11.37 → 11.20 | 13.35 → 8.17 | 13.55 → 9.97 | 10.13 |
| Logit | 10 | 227.00 | 305.00 | 27.67 → 28.55 | 17.58 → 23.34 | 31.63 → 25.48 | 22.14 |
| OLS | 50 | 146.00 | 202.00 | 22.16 → 22.16 | 15.34 → 17.22 | 16.53 → 16.71 | 17.04 |
| Clustered OLS | 50 | 195.00 | 165.00 | 23.18 → 18.85 | 8.97 → 10.78 | 11.43 → 13.63 | 12.21 |
| Fixed effects | 50 | 787.00 | 703.00 | 77.76 → 60.42 | 24.65 → 22.53 | 26.67 → 25.47 | 25.28 |
| IV / 2SLS | 50 | 1,070.00 | 922.00 | 73.59 → 67.78 | 66.20 → 34.15 | 71.68 → 36.73 | 55.39 |
| Logit | 50 | 686.00 | 726.00 | 185.45 → 192.76 | 55.95 → 55.80 | 99.22 → 91.29 | 77.10 |
| OLS | 100 | 409.00 | 413.00 | 50.03 → 50.60 | 31.35 → 30.78 | 33.96 → 32.98 | 32.12 |
| Clustered OLS | 100 | 494.00 | 424.00 | 49.04 → 48.19 | 20.30 → 19.89 | 25.88 → 23.56 | 32.23 |
| Fixed effects | 100 | 1,911.00 | 1,692.00 | 139.15 → 139.77 | 51.43 → 41.64 | 56.60 → 46.82 | 48.75 |
| IV / 2SLS | 100 | 3,136.00 | 2,622.00 | 166.70 → 160.44 | 154.54 → 76.71 | 162.60 → 78.57 | 83.31 |
| Logit | 100 | 1,745.00 | 1,693.00 | 580.77 → 607.73 | 129.75 → 136.16 | 145.46 → 149.69 | 149.74 |

### 1,000,000 observations

| Model | Regressors | SE 14 | SE 17 | 1 thread | 8 threads | 32 threads | MP auto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OLS | 10 | 227.00 | 275.00 | 38.18 → 39.29 | 28.70 → 29.03 | 30.12 → 29.16 | 28.35 |
| Clustered OLS | 10 | 296.00 | 262.00 | 44.04 → 42.94 | 18.59 → 19.79 | 24.53 → 24.13 | 25.27 |
| Fixed effects | 10 | 1,801.00 | 1,706.00 | 150.43 → 150.50 | 78.48 → 63.15 | 78.29 → 70.64 | 71.49 |
| IV / 2SLS | 10 | 1,818.00 | 1,709.00 | 110.31 → 111.98 | 120.77 → 66.86 | 127.05 → 71.36 | 72.20 |
| Logit | 10 | 1,205.00 | 1,163.00 | 309.32 → 325.63 | 181.14 → 183.17 | 274.70 → 325.12 | 300.12 |
| OLS | 50 | 1,381.00 | 1,295.00 | 336.24 → 339.61 | 191.38 → 181.70 | 181.50 → 177.57 | 194.22 |
| Clustered OLS | 50 | 1,845.00 | 1,589.00 | 315.51 → 304.54 | 197.63 → 199.02 | 202.00 → 203.55 | 204.55 |
| Fixed effects | 50 | 7,638.00 | 6,860.00 | 655.32 → 656.11 | 349.83 → 310.62 | 342.10 → 308.72 | 301.28 |
| IV / 2SLS | 50 | 10,301.00 | 8,787.00 | 762.07 → 750.61 | 698.45 → 353.97 | 715.11 → 368.76 | 354.69 |
| Logit | 50 | 5,876.00 | 5,455.00 | 1,920.44 → 1,996.17 | 505.37 → 497.19 | 771.93 → 921.35 | 786.39 |
| OLS | 100 | 3,999.00 | 3,410.00 | 870.66 → 869.62 | 390.40 → 393.49 | 359.50 → 368.29 | 369.05 |
| Clustered OLS | 100 | 4,978.00 | 4,147.00 | 895.62 → 866.49 | 431.61 → 431.75 | 403.95 → 362.45 | 358.03 |
| Fixed effects | 100 | 18,781.00 | 16,749.00 | 1,466.52 → 1,457.40 | 673.46 → 604.05 | 664.69 → 399.54 | 390.91 |
| IV / 2SLS | 100 | 30,981.00 | 25,342.00 | 1,810.38 → 1,780.91 | 1,600.64 → 764.27 | 1,591.12 → 775.19 | 780.47 |
| Logit | 100 | 16,327.00 | 15,298.00 | 5,550.42 → 6,254.88 | 1,178.29 → 1,122.98 | 1,448.76 → 1,407.67 | 1,353.98 |

### 10,000,000 observations

| Model | Regressors | SE 14 | SE 17 | 1 thread | 8 threads | 32 threads | MP auto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OLS | 10 | 2,097.00 | 1,892.00 | 416.36 → 446.58 | 331.90 → 335.15 | 328.95 → 324.49 | 328.76 |
| Clustered OLS | 10 | 3,073.00 | 2,799.00 | 733.55 → 765.00 | 436.43 → 439.83 | 427.56 → 439.13 | 431.43 |
| Fixed effects | 10 | 18,036.00 | 17,316.00 | 1,838.61 → 1,905.86 | 1,131.18 → 989.58 | 1,107.99 → 934.54 | 954.26 |
| IV / 2SLS | 10 | 17,510.00 | 16,653.00 | 1,627.15 → 1,752.68 | 1,673.28 → 1,103.03 | 1,690.24 → 1,104.29 | 1,091.33 |
| Logit | 10 | 11,313.00 | 10,151.00 | 3,529.30 → 3,677.74 | 1,921.51 → 1,745.76 | 2,952.15 → 2,665.01 | 3,253.20 |
| OLS | 50 | 13,045.00 | 12,001.00 | 3,619.51 → 3,837.55 | 1,826.78 → 1,815.86 | 1,707.07 → 1,749.36 | 1,813.34 |
| Clustered OLS | 50 | 18,662.00 | 15,017.00 | 4,466.97 → 4,621.22 | 1,930.48 → 1,951.89 | 1,794.33 → 1,814.45 | 1,918.51 |
| Fixed effects | 50 | 79,047.00 | 66,580.00 | 7,652.27 → 7,853.46 | 3,671.42 → 3,327.59 | 3,420.68 → 3,019.80 | 3,030.80 |
| IV / 2SLS | 50 | 105,989.00 | 86,440.00 | 8,590.72 → 8,412.13 | 7,643.23 → 4,420.13 | 7,568.61 → 4,395.67 | 4,465.16 |
| Logit | 50 | 58,263.00 | 58,075.00 | 20,190.47 → 19,555.56 | 5,699.92 → 5,782.11 | 7,166.59 → 7,315.09 | 7,574.52 |
| OLS | 100 | 39,364.00 | 33,724.00 | 8,694.57 → 9,073.00 | 3,732.36 → 3,779.94 | 3,453.72 → 3,485.31 | 3,516.39 |
| Clustered OLS | 100 | 48,229.00 | 41,111.00 | 10,489.67 → 11,023.04 | 3,903.16 → 3,969.11 | 3,516.23 → 3,526.38 | 3,631.85 |
| Fixed effects | 100 | 229,350.00 | 193,719.00 | 16,478.53 → 16,252.61 | 6,929.37 → 6,166.55 | 6,714.05 → 5,752.89 | 5,754.81 |
| IV / 2SLS | 100 | 311,763.00 | 262,071.00 | 19,490.31 → 18,961.71 | 16,860.77 → 8,947.86 | 16,907.42 → 8,474.07 | 9,264.30 |
| Logit | 100 | 190,691.00 | 153,532.00 | 59,773.23 → 59,134.64 | 13,052.03 → 12,691.06 | 16,472.53 → 16,134.56 | 16,435.11 |

## Reproduction

The [driver](../scripts/bench-mp-estimation.py) generates synthetic panels of 20 observations per firm using NumPy 2.6.0 and pandas 3.1.2 with seed 20270101. The regressor count excludes the constant. The first regressor contains a shock shared with the outcome. The IV model instruments it with one independent variable. The clustered model clusters by firm. Fixed effects absorb firm means. Logit has a separate binary outcome. The timer excludes file loading, panel setup and the extraction of the coefficient vector and covariance matrix.

For the paired comparison, pass the upstream and MP release binaries. Run from the repository root with Python, NumPy and pandas available. The CLI itself has no Python dependency.

```sh
python3 scripts/bench-mp-estimation.py ./upstream/rustata-cli ./target/release/rustata-cli \
  --rows 1000000 --columns 10 50 100 --models fe iv --threads 8 --rounds 6 --pin > paired.csv
```

Use `--columns 100 --threads 1 --rounds 4` or `--columns 100 --threads 32 --rounds 6` for the other limits. The `--pin` option requires Linux and applies only to the fixed runs. The largest panel used about 25 GiB of resident memory per Rustata process. Start with `--rows 100000` on smaller machines.

For the four-way README chart, pass the upstream binary first, the current MP binary second and the two local Stata/SE executables after `--stata-se`. The driver reverses the configuration order on the second round. Compute the median of `ms` for each combination of `model`, `build` and `threads`. The `MP auto` build label distinguishes the automatic run from the fixed run even when they report the same thread count.

```sh
python3 scripts/bench-mp-estimation.py ./upstream/rustata-cli ./target/release/rustata-cli \
  --rows 1000000 --columns 100 --threads 1 8 32 --include-auto \
  --stata-se stata14 stata17 --rounds 3 --pin > regression-chart.csv
```

To time all 45 cases once, omit the panel and round arguments. The following command runs each configuration in a fresh process.

```sh
python3 scripts/bench-mp-estimation.py ./upstream/rustata-cli ./target/release/rustata-cli \
  --threads 1 8 32 --include-auto --pin --stata-se stata14 stata17 > grid.csv
```

Omit `--stata-se stata14 stata17` for a Rustata-only run. The CSV includes the observed session limit, the time, a digest of all coefficients and covariance elements, and maximum absolute differences from the first baseline thread count. Use `--mp-threads 1` or `--mp-threads 3` to limit only the candidate's extra MP work in fixed sessions. The additional run requested by `--include-auto` always uses automatic settings.
