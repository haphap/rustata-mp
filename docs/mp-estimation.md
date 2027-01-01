# Regression benchmarks

## Four-way comparison

The [archived four-way chart](https://github.com/haphap/rustata-mp/blob/059d7585d4154bb755b8e15a3489adf6e2cd5f7e/README.md#earlier-four-way-measurements) compares Stata/SE 14.2 and 17.0 with release builds of [Rustata `263bde6`](https://github.com/AIEconomist/rustata/commit/263bde6a485c85d5d3aa09f1098be95f08e8b825) and [Rustata/MP `0972619`](https://github.com/haphap/rustata-mp/commit/09726194a2d4762ff87607687e0e78db03ea2998). Each entry is the median of three timings in milliseconds on one million observations with 100 regressors. Every thread column lists **Rustata → Rustata/MP**. The Stata columns show single-core timings.

| Model | SE 14.2 | SE 17.0 | 1 thread | 8 threads | 16 threads | 32 threads | Auto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OLS | 3,999.00 | 3,410.00 | 865.89 → 867.42 | 370.68 → 155.52 | 341.48 → 128.87 | 346.96 → 123.66 | 344.31 → 121.32 |
| Clustered OLS | 4,978.00 | 4,147.00 | 881.06 → 900.21 | 415.67 → 184.27 | 376.16 → 152.06 | 373.47 → 146.80 | 344.81 → 145.73 |
| Fixed effects | 19,048.00 | 16,772.00 | 1,445.35 → 1,457.54 | 662.19 → 581.54 | 614.79 → 528.94 | 629.22 → 575.04 | 454.19 → 541.50 |
| IV / 2SLS | 30,922.00 | 25,842.00 | 1,760.19 → 1,764.68 | 1,548.48 → 746.09 | 1,536.66 → 732.68 | 1,533.74 → 971.76 | 1,537.77 → 742.76 |
| Logit | 16,275.00 | 15,237.00 | 5,876.39 → 5,779.17 | 1,259.72 → 1,170.56 | 1,244.48 → 1,170.66 | 1,588.50 → 1,617.57 | 1,475.41 → 1,476.45 |

The two Rust builds each ran with session limits of 1, 8, 16 and 32, plus a separate automatic run. The bars in each model use a common linear scale for the ten Rust measurements. The Stata times are numerical references. The auto speedup is the unrounded upstream auto median divided by the MP auto median.

### Fixed 32 and automatic runs

Each cell below lists the three timings in run order. At 16 threads we used one logical CPU on each physical core. Both fixed 32 and auto had access to all 32 logical CPUs. For auto we cleared the thread overrides and omitted `--threads` for both programs. MP also received `--mp-threads auto`. We checked `c(processors)` in both programs and the requested and effective MP limits in Rustata/MP.

| Model | Program | 16 threads | 32 threads | Auto |
| --- | ---: | ---: | ---: | ---: |
| OLS | Rustata | 339.24 / 348.06 / 341.48 | 346.75 / 347.74 / 346.96 | 338.41 / 352.18 / 344.31 |
| OLS | MP | 130.80 / 120.34 / 128.87 | 122.40 / 123.66 / 130.69 | 127.62 / 121.32 / 120.14 |
| Clustered OLS | Rustata | 381.79 / 374.93 / 376.16 | 383.27 / 373.47 / 347.71 | 344.81 / 341.25 / 378.26 |
| Clustered OLS | MP | 152.06 / 145.56 / 153.46 | 150.12 / 145.46 / 146.80 | 147.79 / 145.73 / 140.18 |
| Fixed effects | Rustata | 617.15 / 606.28 / 614.79 | 629.22 / 661.70 / 450.74 | 454.19 / 452.12 / 622.23 |
| Fixed effects | MP | 528.94 / 527.61 / 534.78 | 576.23 / 575.04 / 548.67 | 545.81 / 541.50 / 536.06 |
| IV / 2SLS | Rustata | 1,536.66 / 1,531.60 / 1,549.60 | 1,521.78 / 1,731.39 / 1,533.74 | 1,548.00 / 1,537.77 / 1,519.47 |
| IV / 2SLS | MP | 707.08 / 748.79 / 732.68 | 971.76 / 1,003.10 / 734.74 | 742.76 / 749.63 / 735.66 |
| Logit | Rustata | 1,269.82 / 1,244.48 / 1,219.09 | 1,588.50 / 1,713.42 / 1,528.50 | 1,470.02 / 1,475.41 / 1,514.13 |
| Logit | MP | 1,170.66 / 1,170.02 / 1,236.22 | 1,617.57 / 1,619.54 / 1,459.29 | 1,392.72 / 1,587.52 / 1,476.45 |

The same thread limit can give different timings. For example, the three upstream fixed-effects runs on auto ranged from 452.12 to 622.23 ms. Its median was lower than MP's on auto, while MP had a lower median at fixed 16 and 32 threads. Three runs give limited evidence for choosing a thread count.

## Changes in MP

For `regress`, MP prepares independent predictor columns in the existing session pool. This path requires a native build, at least 32,768 rows, the full sample, plain continuous terms and an effective MP limit above one. On x86-64 CPUs with AVX2 it widens four packed `byte`, `int`, `long` or `float` values at once. Scalar conversion handles the tail and CPUs without AVX2. Complete `double` columns remain borrowed. The solver, column order and order of floating-point operations stay unchanged.

A session retains at most 1 GiB of empty column buffers for reuse. Every fit reads the current values. Replacing the dataset or setting either thread limit to one releases the buffers. In these panels the predictors are stored as bytes. Datasets already stored as doubles avoid this conversion even on upstream Rustata. Clustered OLS runs second and can reuse storage from the first fit.

In `ivregress`, MP schedules regressor screening, matrix packing and selected cross products. Workers compute whole tiles in observation order. In `xtreg, fe`, workers check variation in separate columns and compute fitted values in coefficient order. An MP limit of one leaves upstream scheduling in place.

## OLS version comparison

We measured the OLS change separately from the four-way chart. Here the baseline is [the previous MP release build `c15799d`](https://github.com/haphap/rustata-mp/commit/c15799dfcd66fb70f5c0feb327d5592600fc6592), and the candidate is [MP `0972619`](https://github.com/haphap/rustata-mp/commit/09726194a2d4762ff87607687e0e78db03ea2998). Both include upstream `263bde6`. Each fresh process ran ordinary OLS and then clustered OLS. We alternated which build went first and rotated the thread settings. Both panels have 100 regressors. The last column counts pairs where the new build was faster. Times are medians.

| Model | Rows | Threads | Prior MP (ms) | MP (ms) | Speedup | MP faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OLS | 1,000,000 | 1 | 960.37 | 955.29 | 1.01× | 3/6 |
| OLS | 1,000,000 | 8 | 399.26 | 157.53 | 2.53× | 6/6 |
| OLS | 1,000,000 | 16 | 362.21 | 125.43 | 2.89× | 6/6 |
| OLS | 1,000,000 | 32 | 365.66 | 128.42 | 2.85× | 6/6 |
| OLS | 1,000,000 | auto | 374.32 | 126.19 | 2.97× | 6/6 |
| OLS | 10,000,000 | 1 | 9,825.12 | 9,846.43 | 1.00× | 3/4 |
| OLS | 10,000,000 | 8 | 3,912.35 | 1,889.98 | 2.07× | 4/4 |
| OLS | 10,000,000 | 16 | 3,477.24 | 1,411.51 | 2.46× | 4/4 |
| OLS | 10,000,000 | 32 | 3,513.01 | 1,455.63 | 2.41× | 4/4 |
| OLS | 10,000,000 | auto | 3,501.53 | 1,430.61 | 2.45× | 4/4 |
| Clustered OLS | 1,000,000 | 1 | 920.56 | 907.32 | 1.01× | 3/6 |
| Clustered OLS | 1,000,000 | 8 | 445.88 | 191.93 | 2.32× | 6/6 |
| Clustered OLS | 1,000,000 | 16 | 401.60 | 150.86 | 2.66× | 6/6 |
| Clustered OLS | 1,000,000 | 32 | 371.26 | 151.65 | 2.45× | 6/6 |
| Clustered OLS | 1,000,000 | auto | 398.09 | 153.37 | 2.60× | 6/6 |
| Clustered OLS | 10,000,000 | 1 | 11,105.14 | 10,837.80 | 1.02× | 3/4 |
| Clustered OLS | 10,000,000 | 8 | 4,061.33 | 2,192.09 | 1.85× | 4/4 |
| Clustered OLS | 10,000,000 | 16 | 3,573.50 | 1,778.32 | 2.01× | 4/4 |
| Clustered OLS | 10,000,000 | 32 | 3,591.73 | 1,729.85 | 2.08× | 4/4 |
| Clustered OLS | 10,000,000 | auto | 3,591.82 | 1,691.79 | 2.12× | 4/4 |

### Repeated fits

We also ran five ordinary regressions in one session on one million observations with 96 through 100 regressors. The table shows the median of four rounds in milliseconds. Fit times sum the five timers within each round. Process times include startup, loading, extraction of results, cleanup and exit.

| Threads | Fits before | Fits after | Speedup | Process before | Process after | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3,797.19 | 3,793.40 | 1.00× | 3,905.58 | 3,901.21 | 1.00× |
| 8 | 1,936.46 | 766.63 | 2.53× | 1,968.87 | 842.42 | 2.34× |
| 16 | 1,756.99 | 572.59 | 3.07× | 1,798.61 | 656.99 | 2.74× |
| 32 | 1,549.84 | 577.29 | 2.68× | 1,645.04 | 666.32 | 2.47× |
| auto | 1,683.15 | 586.90 | 2.87× | 1,755.84 | 674.34 | 2.60× |

At 32 threads the median peak resident memory for the five-fit process was 1,047 MiB before and 1,040 MiB after. Peak memory and the capacity a session retains between fits are different measurements.

The earlier [upstream version comparison](https://github.com/haphap/rustata-mp/blob/03b1ad311cf07b3af4e3297878e981d1a611f9b9/docs/mp-estimation.md#ols-version-comparison) and [paired fixed-effects and 2SLS timings](https://github.com/haphap/rustata-mp/blob/03b1ad311cf07b3af4e3297878e981d1a611f9b9/docs/mp-estimation.md#paired-runs-on-one-million-observations) used the MP build before this OLS change.

## Numerical checks

For every thread setting, upstream Rustata and MP agreed **bit for bit on 2,445 coefficients and 193,845 covariance entries** across 45 fits. This covers 1, 8, 16, 32 and auto for both programs. Stata/SE 14.2 and 17.0 agreed bit for bit with each other. Each fit used the expected sample size. All Logit fits converged.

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

The separate before-and-after OLS tests also covered mixed storage types, column reordering, changes to the data, sample filters, extended missing values and weights. All 128,236 coefficient and covariance entries in those 28 models matched across MP versions and thread settings. Against either Stata version, 11 of the 28 models met the 1e-12 criterion and all 28 met 1e-10.

## Workload grid

Each table gives single-run timings in milliseconds. The thread columns show **Rustata → Rustata/MP**, including the two automatic runs. The one-million-row panel with 100 regressors uses round one of the main chart. The column `k` counts regressors excluding the constant.

We ran the Rust builds one at a time on Linux x86-64, using a Ryzen 9 7950X with 16 cores, 32 logical CPUs and Rust 1.94.1. The fixed runs used CPUs 0, 0–7, 0–15 and 0–31 respectively. Both automatic runs detected a limit of 32 on all nine panels. The second round of the main chart reversed the run order.

The Stata/SE measurements and numeric reference files come from the [earlier run on the same nine datasets](https://github.com/haphap/rustata-mp/blob/03b1ad311cf07b3af4e3297878e981d1a611f9b9/docs/mp-estimation.md#workload-grid). Stata 14.2 and 17.0 ran concurrently on CPUs 8 and 11. Some of those runs overlapped compilation or other benchmarks. We reused those timings and compared the new Rust results against the stored coefficient vectors and full covariance matrices.

We also regenerated two panels and reran both Stata versions. We checked all five models on 100,000 rows with 10 regressors, plus ordinary and clustered OLS on one million rows with 100 regressors. All seven fits reproduced the stored coefficient and covariance hashes for both Stata versions. We excluded these extra timings from the charts. The commands below run the four programs sequentially.

### 100,000 observations

| Model | k | SE 14.2 | SE 17.0 | 1 thread | 8 threads | 16 threads | 32 threads | Auto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OLS | 10 | 27.00 | 100.00 | 3.69 → 3.58 | 2.59 → 1.06 | 3.24 → 1.30 | 3.17 → 1.42 | 3.13 → 1.28 |
| Clustered OLS | 10 | 33.00 | 33.00 | 3.65 → 3.62 | 1.99 → 1.53 | 2.96 → 1.95 | 2.78 → 2.00 | 3.44 → 2.01 |
| Fixed effects | 10 | 195.00 | 188.00 | 12.24 → 12.85 | 6.33 → 7.52 | 8.46 → 8.99 | 7.50 → 9.89 | 8.61 → 10.35 |
| IV / 2SLS | 10 | 206.00 | 185.00 | 11.11 → 11.47 | 12.79 → 7.74 | 15.72 → 9.23 | 13.74 → 10.15 | 14.50 → 9.50 |
| Logit | 10 | 227.00 | 305.00 | 28.81 → 27.69 | 19.26 → 15.84 | 29.63 → 16.67 | 25.30 → 26.10 | 28.06 → 22.90 |
| OLS | 50 | 146.00 | 202.00 | 22.24 → 22.27 | 15.15 → 6.50 | 16.96 → 7.03 | 16.05 → 6.45 | 16.32 → 6.99 |
| Clustered OLS | 50 | 195.00 | 165.00 | 19.11 → 19.26 | 8.86 → 7.55 | 11.98 → 7.02 | 11.66 → 7.23 | 13.96 → 7.18 |
| Fixed effects | 50 | 787.00 | 703.00 | 59.59 → 62.40 | 23.50 → 28.90 | 28.00 → 27.68 | 25.87 → 28.80 | 26.15 → 27.95 |
| IV / 2SLS | 50 | 1,070.00 | 922.00 | 67.46 → 66.03 | 64.70 → 32.29 | 67.87 → 35.01 | 67.78 → 36.63 | 68.01 → 36.06 |
| Logit | 50 | 686.00 | 726.00 | 192.75 → 187.13 | 55.37 → 56.72 | 73.79 → 70.46 | 65.50 → 64.73 | 63.33 → 60.63 |
| OLS | 100 | 409.00 | 413.00 | 51.14 → 50.49 | 31.30 → 12.81 | 31.02 → 11.63 | 30.88 → 12.24 | 30.99 → 12.40 |
| Clustered OLS | 100 | 494.00 | 424.00 | 46.91 → 46.65 | 19.15 → 16.43 | 23.12 → 16.13 | 24.31 → 16.41 | 25.14 → 16.28 |
| Fixed effects | 100 | 1,911.00 | 1,692.00 | 140.96 → 137.84 | 48.60 → 58.59 | 53.97 → 57.14 | 52.34 → 56.70 | 55.21 → 56.77 |
| IV / 2SLS | 100 | 3,136.00 | 2,622.00 | 159.03 → 157.87 | 158.74 → 73.53 | 154.94 → 80.52 | 157.92 → 75.26 | 150.80 → 76.62 |
| Logit | 100 | 1,745.00 | 1,693.00 | 584.90 → 580.53 | 138.46 → 182.49 | 125.83 → 138.40 | 146.19 → 135.95 | 125.49 → 140.26 |

### 1,000,000 observations

| Model | k | SE 14.2 | SE 17.0 | 1 thread | 8 threads | 16 threads | 32 threads | Auto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OLS | 10 | 227.00 | 275.00 | 38.51 → 37.97 | 29.27 → 11.26 | 28.60 → 9.83 | 27.98 → 9.65 | 30.05 → 10.51 |
| Clustered OLS | 10 | 296.00 | 262.00 | 40.98 → 41.91 | 17.29 → 16.77 | 23.39 → 14.73 | 22.78 → 15.19 | 22.12 → 15.35 |
| Fixed effects | 10 | 1,801.00 | 1,706.00 | 145.81 → 147.01 | 72.55 → 89.35 | 72.37 → 78.24 | 73.37 → 78.68 | 76.17 → 81.46 |
| IV / 2SLS | 10 | 1,818.00 | 1,709.00 | 107.41 → 107.40 | 112.15 → 96.66 | 120.50 → 69.82 | 115.45 → 65.39 | 115.30 → 66.01 |
| Logit | 10 | 1,205.00 | 1,163.00 | 305.13 → 305.91 | 151.59 → 210.18 | 238.71 → 226.07 | 159.63 → 197.86 | 196.73 → 216.71 |
| OLS | 50 | 1,381.00 | 1,295.00 | 327.59 → 352.22 | 175.16 → 66.01 | 172.15 → 55.36 | 167.17 → 57.41 | 173.14 → 57.79 |
| Clustered OLS | 50 | 1,845.00 | 1,589.00 | 297.14 → 298.91 | 186.37 → 74.58 | 182.11 → 62.32 | 184.02 → 66.38 | 186.59 → 66.00 |
| Fixed effects | 50 | 7,638.00 | 6,860.00 | 631.99 → 629.81 | 326.31 → 280.59 | 309.85 → 258.76 | 307.35 → 265.19 | 317.13 → 265.61 |
| IV / 2SLS | 50 | 10,301.00 | 8,787.00 | 725.53 → 720.63 | 653.90 → 325.72 | 656.76 → 315.17 | 649.99 → 310.08 | 650.00 → 307.16 |
| Logit | 50 | 5,876.00 | 5,455.00 | 1,891.02 → 1,894.73 | 465.64 → 482.81 | 584.08 → 611.44 | 677.54 → 590.06 | 597.56 → 583.66 |
| OLS | 100 | 3,999.00 | 3,410.00 | 864.36 → 870.83 | 369.13 → 155.52 | 339.24 → 130.80 | 346.75 → 122.40 | 338.41 → 127.62 |
| Clustered OLS | 100 | 4,978.00 | 4,147.00 | 881.36 → 915.77 | 415.61 → 179.66 | 381.79 → 152.06 | 383.27 → 150.12 | 344.81 → 147.79 |
| Fixed effects | 100 | 18,781.00 | 16,749.00 | 1,440.24 → 1,457.54 | 651.27 → 572.37 | 617.15 → 528.94 | 629.22 → 576.23 | 454.19 → 545.81 |
| IV / 2SLS | 100 | 30,981.00 | 25,342.00 | 1,760.52 → 1,764.68 | 1,536.39 → 738.14 | 1,536.66 → 707.08 | 1,521.78 → 971.76 | 1,548.00 → 742.76 |
| Logit | 100 | 16,327.00 | 15,298.00 | 5,944.61 → 5,966.87 | 1,259.72 → 1,170.56 | 1,269.82 → 1,170.66 | 1,588.50 → 1,617.57 | 1,470.02 → 1,392.72 |

### 10,000,000 observations

| Model | k | SE 14.2 | SE 17.0 | 1 thread | 8 threads | 16 threads | 32 threads | Auto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OLS | 10 | 2,097.00 | 1,892.00 | 427.87 → 427.19 | 309.85 → 105.91 | 298.67 → 87.85 | 300.79 → 91.17 | 300.67 → 90.62 |
| Clustered OLS | 10 | 3,073.00 | 2,799.00 | 735.93 → 734.48 | 418.98 → 216.11 | 396.00 → 198.64 | 406.34 → 201.25 | 404.33 → 198.82 |
| Fixed effects | 10 | 18,036.00 | 17,316.00 | 1,809.65 → 1,832.90 | 1,064.43 → 849.99 | 978.45 → 838.71 | 985.11 → 795.49 | 997.67 → 799.58 |
| IV / 2SLS | 10 | 17,510.00 | 16,653.00 | 1,627.37 → 1,602.91 | 1,509.48 → 830.42 | 1,506.69 → 817.68 | 1,502.25 → 817.62 | 1,509.77 → 826.34 |
| Logit | 10 | 11,313.00 | 10,151.00 | 3,561.17 → 3,492.02 | 1,756.54 → 1,956.17 | 1,694.01 → 1,931.14 | 1,746.89 → 2,156.29 | 2,444.82 → 2,008.63 |
| OLS | 50 | 13,045.00 | 12,001.00 | 3,596.92 → 3,635.03 | 1,714.37 → 699.01 | 1,591.95 → 621.44 | 1,559.71 → 564.33 | 1,582.65 → 548.70 |
| Clustered OLS | 50 | 18,662.00 | 15,017.00 | 4,403.98 → 4,390.81 | 1,815.49 → 904.08 | 1,652.54 → 741.28 | 1,671.75 → 724.18 | 1,660.38 → 731.66 |
| Fixed effects | 50 | 79,047.00 | 66,580.00 | 7,464.72 → 7,467.95 | 3,539.68 → 2,838.62 | 3,242.70 → 2,504.49 | 3,277.73 → 2,541.56 | 3,316.48 → 2,537.37 |
| IV / 2SLS | 50 | 105,989.00 | 86,440.00 | 8,104.14 → 8,125.84 | 7,440.37 → 3,973.13 | 7,451.47 → 4,033.85 | 7,384.76 → 3,777.74 | 7,361.08 → 3,833.13 |
| Logit | 50 | 58,263.00 | 58,075.00 | 19,231.98 → 20,414.92 | 5,575.43 → 5,219.93 | 6,323.47 → 5,406.09 | 8,363.86 → 7,224.74 | 8,129.47 → 7,099.47 |
| OLS | 100 | 39,364.00 | 33,724.00 | 8,670.46 → 8,870.62 | 3,738.35 → 1,756.10 | 3,404.89 → 1,433.95 | 3,519.22 → 1,436.55 | 3,518.80 → 1,454.21 |
| Clustered OLS | 100 | 48,229.00 | 41,111.00 | 10,330.21 → 10,897.83 | 3,894.55 → 2,063.00 | 3,481.88 → 1,727.39 | 3,650.03 → 1,645.95 | 3,637.36 → 1,746.71 |
| Fixed effects | 100 | 229,350.00 | 193,719.00 | 15,983.10 → 16,318.76 | 6,873.58 → 5,842.83 | 6,803.92 → 5,552.77 | 7,060.04 → 5,762.92 | 7,098.13 → 5,848.07 |
| IV / 2SLS | 100 | 311,763.00 | 262,071.00 | 19,657.71 → 18,836.37 | 16,854.53 → 10,718.17 | 17,761.38 → 9,452.51 | 17,341.45 → 9,828.26 | 17,352.43 → 9,402.31 |
| Logit | 100 | 190,691.00 | 153,532.00 | 58,731.94 → 57,119.49 | 12,837.68 → 12,866.70 | 15,086.42 → 14,130.59 | 18,596.37 → 19,614.33 | 18,940.38 → 19,243.20 |

## Reproduction

The [driver](../scripts/bench-mp-estimation.py) generates synthetic panels of 20 observations per firm using NumPy 2.6.0 and pandas 3.1.2 with seed 20270101. The regressor count excludes the constant. The first regressor contains a shock shared with the outcome. The IV model instruments it with one independent variable. The clustered model clusters by firm. Fixed effects absorb firm means. Logit has a separate binary outcome. The timer excludes file loading, panel setup and the extraction of the coefficient vector and covariance matrix.

Build both CLI programs with `cargo build --release --locked --bin rustata-cli` in their own checkouts. Pass the upstream executable first. Replace the Stata commands with the paths to your licensed Stata/SE installations. The benchmark driver requires Python with NumPy and pandas. The plot script uses only the Python 3.10+ standard library.

```sh
python3 scripts/bench-mp-estimation.py ./upstream/rustata-cli ./target/release/rustata-cli \
  --rows 1000000 --columns 100 --threads 1 8 16 32 --rounds 3 --pin \
  --include-upstream-auto --include-auto --check-bits --stata-se stata14 stata17 > chart.csv

python3 scripts/bench-mp-estimation.py ./upstream/rustata-cli ./target/release/rustata-cli \
  --threads 1 8 16 32 --pin --include-upstream-auto --include-auto --check-bits \
  --stata-se stata14 stata17 > grid.csv

python3 scripts/plot-mp-estimation.py --headline chart.csv --grid grid.csv
```

The chart script draws desktop and mobile SVGs under `docs/images`. When given both CSVs, it automatically uses the first round of the headline measurements for the shared panel in the grid.

The driver records the observed session limit and keeps `baseline auto` and `MP auto` distinct from fixed 32. With `--check-bits` it stops if any Rust coefficient or covariance entry differs from the first baseline run. Stata results have separate hashes and absolute differences. The `--pin` option applies to fixed runs on Linux. On a smaller machine, start with `--rows 100000` and choose the available fixed thread counts.

To repeat the OLS comparison, supply the previous MP executable as the baseline and use `--models ols cluster --columns 100`. Pass `--rows 1000000 --rounds 6` or `--rows 10000000 --rounds 4`. Use `--include-auto` for the candidate and `--include-upstream-auto` for the baseline. The latter uses the baseline's default automatic policy. The original paired OLS runs passed `--mp-threads auto` explicitly to both MP executables.
