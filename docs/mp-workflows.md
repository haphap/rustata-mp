# Regression workflows

These measurements predate the dense binary likelihood changes. See [Logit and Probit](mp-binary.md) for the three-build comparison.

A fixed-effects regression following two OLS fits can have a different memory footprint from the same regression in a fresh session. The [workflow driver](../scripts/bench-mp-workflows.py) measures both cases on the same synthetic data. It compares upstream Rustata and Rustata/MP with the same session limits. The [earlier four-way charts](mp-estimation.md) have a different baseline and run all five estimators in one process.

## Upstream comparison with unified thread controls

Each cell gives **upstream Rustata → Rustata/MP**. We used [Rustata `263bde6`](https://github.com/AIEconomist/rustata/commit/263bde6a485c85d5d3aa09f1098be95f08e8b825) and the local MP build (source fingerprint `584ea5413f30`, based on `27f4f18`). We verified the embedded source manifests in both release binaries. The earlier MP comparison below uses a different baseline.

The panel has 1,000,000 observations, 50,000 groups and 100 byte predictors. Both builds used Rust 1.94.1 on the same Linux host with a Ryzen 9 7950X (16 cores, 32 logical CPUs). Each entry is the median of six paired runs. Both automatic settings detected 32 processors. Fixed 32 and auto are separate measurements. Small differences can change direction across runs.

### Fitting time in milliseconds

| Model or session | 1 thread | 8 threads | 16 threads | 32 threads | Auto |
| --- | ---: | ---: | ---: | ---: | ---: |
| OLS | 833.57 → 833.30 | 369.56 → 144.28 | 347.08 → 110.65 | 344.49 → 119.16 | 348.29 → 118.39 |
| Clustered OLS | 1,007.52 → 1,006.04 | 414.64 → 188.85 | 379.10 → 146.60 | 384.74 → 155.66 | 383.79 → 155.98 |
| Fixed effects | 1,550.28 → 1,438.33 | 683.59 → 385.25 | 630.30 → 324.68 | 623.60 → 348.43 | 612.50 → 350.56 |
| 2SLS | 1,921.89 → 1,913.10 | 1,764.83 → 746.21 | 1,756.84 → 758.81 | 1,755.73 → 723.83 | 1,744.92 → 720.68 |
| Logit | 5,894.33 → 5,709.60 | 1,340.57 → 1,324.86 | 1,309.23 → 1,329.36 | 1,497.70 → 1,482.73 | 1,498.03 → 1,483.50 |
| Three fits in sequence | 3,088.77 → 2,907.26 | 1,427.52 → 689.90 | 1,324.58 → 636.45 | 1,122.69 → 586.74 | 1,330.89 → 586.66 |
| Five fits in sequence | 10,596.63 → 10,380.26 | 4,053.56 → 2,522.81 | 3,966.44 → 2,381.74 | 3,870.23 → 2,516.24 | 4,071.08 → 2,524.19 |

On auto, the ratios of upstream to MP execution time were 2.94× for independent OLS, 1.75× for independent fixed effects and 1.61× for all five models in one session. The three-fit session stops after fixed effects. The five-fit session adds 2SLS and Logit. Session totals are computed before taking medians.

### Peak resident memory in MiB

| Model or session | 1 thread | 8 threads | 16 threads | 32 threads | Auto |
| --- | ---: | ---: | ---: | ---: | ---: |
| OLS | 916.8 → 917.3 | 943.5 → 945.9 | 975.8 → 978.0 | 1,032.6 → 1,035.5 | 1,034.6 → 1,035.0 |
| Clustered OLS | 954.2 → 954.6 | 990.5 → 990.4 | 1,024.2 → 1,025.4 | 1,081.4 → 1,080.4 | 1,080.0 → 1,084.2 |
| Fixed effects | 1,777.4 → 1,040.8 | 1,850.2 → 1,834.6 | 1,916.2 → 1,902.3 | 1,948.6 → 1,934.3 | 1,950.1 → 1,936.6 |
| 2SLS | 2,505.3 → 2,506.1 | 2,537.7 → 2,539.2 | 2,570.5 → 2,570.4 | 2,626.0 → 2,626.7 | 2,620.3 → 2,626.1 |
| Logit | 1,775.9 → 1,776.1 | 1,892.7 → 1,893.7 | 1,900.0 → 1,900.7 | 1,948.7 → 1,946.8 | 1,943.8 → 1,948.3 |
| Three fits in sequence | 1,790.9 → 1,048.9 | 1,870.2 → 1,855.7 | 1,940.4 → 1,925.5 | 1,970.6 → 1,959.7 | 1,969.0 → 1,957.3 |
| Five fits in sequence | 2,523.1 → 2,521.0 | 3,170.2 → 3,170.1 | 3,362.0 → 3,362.0 | 3,511.5 → 3,503.8 | 3,511.4 → 3,502.4 |

With one thread, the change in peak RSS was -41.4% for fixed effects, -41.4% for the three-fit session and -0.1% for the five-fit session. For eligible fixed-effects fits, the serial path releases widened columns one batch at a time. The model reloads original packed observations after solving, without adding means back to reconstruct inputs. Dense regression products use aligned scratch space across row stripes.

### Numerical agreement

All 780 timed fits in 420 Rust processes matched the corresponding coefficients and full covariance matrices bit for bit. Each model has 101 coefficients and 10,201 covariance entries. We checked full sample sizes and Logit convergence.

We reran both isolated and consecutive fits in Stata/SE 14.2 and 17.0. The Stata results matched each other bit for bit. Compared with Stata, the largest absolute differences were `2.72e-12` for coefficients and `8.61e-17` for covariance entries. Using `abs(difference) / max(1, abs(Stata value))`, 2 of five models passed at `1e-12` and all five passed at `1e-10`.

A separate 16-fit sequence on 99,999 rows covered mixed storage types, weights, missing values, changes to observations, partial groups and reordering. We checked sample membership row by row. The two Rust builds agreed bit for bit across thread limits. The largest scaled difference against either Stata version was `2.99e-13`.

## Earlier MP comparison on one million observations

Each cell gives **previous MP → shared buffers**, using medians of six paired runs on a Ryzen 9 7950X with 16 cores and 32 logical CPUs. The panel had 100 regressors stored as bytes and 50,000 groups. Both binaries used Rust 1.94.1, the standard release profile and the same Linux host. We checked their embedded source manifests against [the baseline at `27f4f18`](https://github.com/haphap/rustata-mp/commit/27f4f18f38dd46caf7f4318571df018d00f3335d) and the local candidate (source fingerprint `36fe18c2b79b`). Both automatic runs reported 32 logical CPUs. Small timing differences can change direction across runs.

### Separate processes

Median fit times in milliseconds.

| Threads | OLS | Clustered OLS | Fixed effects | 2SLS | Logit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 888.3 → 863.7 | 1,063.4 → 1,065.7 | 1,591.2 → 1,592.8 | 1,914.3 → 1,917.7 | 5,781.6 → 5,830.0 |
| 8 | 144.3 → 145.5 | 195.1 → 196.0 | 615.9 → 390.8 | 985.5 → 746.8 | 1,313.2 → 1,322.3 |
| 16 | 117.5 → 114.1 | 160.2 → 149.6 | 553.1 → 322.5 | 942.7 → 739.2 | 1,332.5 → 1,352.7 |
| 32 | 121.5 → 120.4 | 159.2 → 162.0 | 584.5 → 353.1 | 951.7 → 703.4 | 1,458.2 → 1,482.3 |
| auto | 122.0 → 118.9 | 158.0 → 163.7 | 565.4 → 351.8 | 968.1 → 713.5 | 1,488.4 → 1,449.6 |

The six paired automatic runs all showed slower standalone clustered OLS, with a 3.6% increase in median time. A separate 16-pair check did not reproduce this slowdown. Its medians were 161.5 → 160.3 ms on auto and 159.2 → 159.7 ms at fixed 32. These extra pairs are excluded from the tables.

Median process peak RSS in MiB.

| Threads | OLS | Clustered OLS | Fixed effects | 2SLS | Logit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 928.7 → 916.6 | 966.5 → 954.4 | 1,790.8 → 1,778.6 | 2,516.4 → 2,505.5 | 1,785.3 → 1,773.5 |
| 8 | 958.7 → 946.0 | 1,003.4 → 990.5 | 1,862.8 → 1,849.9 | 2,550.9 → 2,538.7 | 1,904.5 → 1,893.1 |
| 16 | 991.3 → 978.1 | 1,036.9 → 1,024.5 | 1,930.0 → 1,916.7 | 2,583.1 → 2,570.4 | 1,914.1 → 1,903.1 |
| 32 | 1,049.4 → 1,036.4 | 1,094.2 → 1,081.4 | 1,960.0 → 1,949.9 | 2,639.7 → 2,626.9 | 1,954.9 → 1,946.4 |
| auto | 1,050.9 → 1,036.0 | 1,095.0 → 1,083.7 | 1,959.5 → 1,948.9 | 2,640.1 → 2,627.5 | 1,958.0 → 1,945.3 |

### Multi-model sessions

The updated five-model workflow was fastest at 16 threads. Its largest relative reduction in median fit time was 21.6% at 32 threads. Peak RSS fell by 779.5 MiB on auto.

The three-fit sequence ends after fixed effects. The five-fit sequence continues with 2SLS and Logit. Each time is the median of the six within-process sums.

| Threads | Three fits (ms) | Peak (MiB) | Five fits (ms) | Peak (MiB) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 3,107.4 → 3,098.4 | 1,803.8 → 1,790.8 | 10,646.9 → 10,526.5 | 2,531.4 → 2,519.4 |
| 8 | 899.4 → 705.0 | 2,645.5 → 1,870.6 | 2,742.5 → 2,506.6 | 3,976.3 → 3,170.3 |
| 16 | 778.9 → 580.4 | 2,717.7 → 1,941.2 | 2,650.0 → 2,397.1 | 4,136.6 → 3,362.4 |
| 32 | 838.0 → 602.4 | 2,749.2 → 1,967.9 | 3,279.9 → 2,571.9 | 4,282.9 → 3,514.8 |
| auto | 838.2 → 597.3 | 2,749.4 → 1,974.6 | 2,797.9 → 2,526.3 | 4,291.5 → 3,512.0 |

Median fit times in milliseconds within the five-fit session.

| Threads | OLS | Clustered OLS | Fixed effects | 2SLS | Logit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 891.4 → 892.0 | 852.7 → 853.7 | 1,406.1 → 1,413.0 | 1,719.6 → 1,722.9 | 5,779.1 → 5,642.6 |
| 8 | 144.2 → 145.7 | 180.3 → 179.2 | 574.0 → 376.1 | 739.7 → 718.4 | 1,100.9 → 1,082.8 |
| 16 | 112.4 → 118.3 | 138.4 → 135.2 | 526.4 → 324.2 | 755.6 → 723.0 | 1,126.9 → 1,111.5 |
| 32 | 122.9 → 122.5 | 140.8 → 142.3 | 574.1 → 337.6 | 942.1 → 689.7 | 1,486.7 → 1,281.2 |
| auto | 120.6 → 120.4 | 143.2 → 142.0 | 537.8 → 336.8 | 739.3 → 672.4 | 1,260.9 → 1,257.0 |

### Numerical checks

All 780 fits across 420 MP processes matched the reference MP coefficient and covariance bits for the corresponding model. The same five models ran separately and together in Stata/SE 14.2 and 17.0. Both Stata versions agreed bit for bit. The maximum absolute difference between MP and Stata was 2.72e-12 for coefficients and 8.61e-17 for covariance entries. The maximum difference divided by `max(1, abs(Stata value))` was 2.72e-12. 2 of five models met the 1e-12 criterion and all five met 1e-10.

A separate sequence of 14 mixed-storage fits on 99,999 observations checked the sample row by row. It included edits, filters, extended missing values, weights, changing column order and changing model width. Both MP versions returned identical bits across all five thread settings. The largest scaled difference against either Stata version was 2.63e-13.

## Run the comparison

Use Linux, Python 3.11 or later, NumPy and pandas. Build each revision in its own checkout with `cargo build --release --locked --bin rustata-cli`. The driver checks the release profile and records both source fingerprints. Example commands for a 32-logical-CPU host follow.

```sh
python3 scripts/bench-mp-workflows.py ../upstream/target/release/rustata-cli target/release/rustata-cli \
  --rows 1000000 --columns 100 --threads 1 8 16 32 --rounds 6 > runs.csv

python3 scripts/bench-mp-workflows.py ../upstream/target/release/rustata-cli target/release/rustata-cli \
  --layout workflow --models ols cluster fe --rounds 6 > through-fe.csv
```

Choose available CPU counts with `--threads`. The driver pins each fixed run to the first N allowed logical CPUs. For automatic runs the driver keeps the original CPU affinity, clears thread overrides, omits the option for upstream and passes `--threads auto` to the new MP build. The do-file checks the fixed limit or reports the detected count. Both programs execute identical do-files. The earlier MP comparison used the previous driver with `--mp-threads auto` on both binaries. The driver alternates which release runs first within a pair and rotates thread limits across rounds. Use an even number of rounds to balance order.

The default `--layout both` runs each estimator in a separate process, then benchmarks the sequence in one session, varying which layout goes first. The sequence always runs ordinary OLS, clustered OLS, fixed effects, 2SLS and Logit in that order. The shorter command ends the session after fixed effects so later allocations cannot hide earlier memory peaks.

## Interpret the CSV

Each row is one process. For each model and thread setting, compare the median before and after across rounds. For workflows take the median of the per-process totals.

- `fit_ms` is the sum of the individual command timers in that process. It excludes startup, file loading, panel setup, extraction and shutdown.
- `wall_ms` includes the entire child lifetime. Data generation and Python result parsing are outside the timer.
- `peak_rss_kib` is the process high-water mark returned by Linux `wait4`. Divide by 1024 for MiB. Report one peak per workflow. Peaks cannot be added across processes or attributed to a single fit in a shared process.
- `minor_faults` and `major_faults` are child process counters. Returning storage to the allocator may leave pages resident.
- The driver checks the expected full sample size, Logit convergence, and exact coefficient and covariance bytes across both builds, both layouts, all rounds and all thread counts. It records one hash per model. The hash excludes timers.

To check against licensed Stata/SE installations, run the [four-way driver](../scripts/bench-mp-estimation.py) with the same dimensions, seed and package versions. Use the Stata columns to compare differences independently from the bitwise Rust check. To check a standalone fit, add, for example, `--models fe`.

```sh
python3 scripts/bench-mp-estimation.py ../upstream/target/release/rustata-cli target/release/rustata-cli \
  --rows 1000000 --columns 100 --threads 16 --pin --check-bits --stata-se stata14 stata17 > values.csv
```
