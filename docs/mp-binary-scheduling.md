# Logit and Probit compared with Stata/SE 17

On one core, Logit took 14,597.00 ms in Stata/SE 17.0, 5,879.09 ms in Rustata and 5,266.91 ms in Rustata/MP. Probit took 11,639.50 ms, 5,838.36 ms and 5,312.25 ms respectively. With automatic thread selection, MP completed both models in one session in 1,490.02 ms. Stata/SE used the least peak memory in every workload.

[README chart](../README.md#logit-and-probit) · [Individual runs](#individual-runs) · [Numerical checks](#numerical-checks) · [Reproduce](#reproduce)

## Comparison

All three programs used the same synthetic panel of 1,000,000 observations in 50,000 groups of 20. Both binary models use `buy`, 100 byte predictors and a constant. The two workflows run their models in order without restarting the process.

- **Stata/SE 17.0** ran on a single logical CPU. We verified the edition, version and processor count in the do-file. This is the reference for every speed ratio.
- **[Rustata `263bde6`](https://github.com/AIEconomist/rustata/commit/263bde6a485c85d5d3aa09f1098be95f08e8b825) and [Rustata/MP `56ffc63`](https://github.com/haphap/rustata-mp/commit/56ffc63f10d9c0a998264af4d14ccae9d2afdcd6)** used the standard Rust 1.94.1 release profile. We checked the source manifests embedded in both executables (`ef7c685ca848` and `7d1a806e0398`, respectively). Fixed thread counts use the first N available logical CPUs. For `auto`, Rustata received no thread option and MP received `--threads auto`. Both detected 32 logical CPUs with no affinity restriction or thread overrides.
- **Hardware and order.** All runs used Linux x86-64 on a Ryzen 9 7950X with 16 physical cores and 32 logical CPUs. We reused six runs per setting from the Rust benchmarks. Each Rust build ran first relative to the other in three rounds. We timed Stata/SE separately on the same host and input, reversing the order of the four workloads every round.
- **Time and memory.** Each row shows medians of six fresh processes. We timed only estimation commands, adding their times within each workflow before taking the median. Startup, loading, panel setup and result extraction are excluded. Linux `wait4` measures peak resident memory for the entire process. Speed equals the Stata/SE median divided by the row's median, using unrounded values. Only the one-thread rows compare equal CPU limits.

The [individual runs](#individual-runs) include all 264 process timings and peak memory measurements. Small differences between fixed 32 and automatic settings can reflect run-to-run variation.

## Logit

| Engine | Threads | Time (ms) | Speed vs. SE 17 | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Stata/SE 17.0 | 1 | 14,597.00 | 1.00× | 197.4 |
| Rustata | 1 | 5,879.09 | 2.48× | 1,775.3 |
| Rustata/MP | 1 | 5,266.91 | 2.77× | 1,776.1 |
| Rustata | 8 | 1,330.64 | 10.97× | 1,892.5 |
| Rustata/MP | 8 | 942.27 | 15.49× | 1,894.2 |
| Rustata | 16 | 1,370.13 | 10.65× | 1,899.1 |
| Rustata/MP | 16 | 779.59 | 18.72× | 1,900.5 |
| Rustata | 32 | 1,468.69 | 9.94× | 1,943.5 |
| Rustata/MP | 32 | 751.00 | 19.44× | 1,943.9 |
| Rustata | auto | 1,492.95 | 9.78× | 1,944.4 |
| Rustata/MP | auto | 752.30 | 19.40× | 1,948.0 |

## Probit

| Engine | Threads | Time (ms) | Speed vs. SE 17 | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Stata/SE 17.0 | 1 | 11,639.50 | 1.00× | 197.4 |
| Rustata | 1 | 5,838.36 | 1.99× | 1,773.7 |
| Rustata/MP | 1 | 5,312.25 | 2.19× | 1,776.1 |
| Rustata | 8 | 1,332.83 | 8.73× | 1,892.8 |
| Rustata/MP | 8 | 947.00 | 12.29× | 1,893.3 |
| Rustata | 16 | 1,376.97 | 8.45× | 1,900.5 |
| Rustata/MP | 16 | 843.98 | 13.79× | 1,900.7 |
| Rustata | 32 | 1,458.77 | 7.98× | 1,946.3 |
| Rustata/MP | 32 | 753.40 | 15.45× | 1,948.2 |
| Rustata | auto | 1,464.20 | 7.95× | 1,946.4 |
| Rustata/MP | auto | 760.09 | 15.31× | 1,947.2 |

## Logit then Probit

| Engine | Threads | Time (ms) | Speed vs. SE 17 | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Stata/SE 17.0 | 1 | 26,088.00 | 1.00× | 197.8 |
| Rustata | 1 | 11,634.65 | 2.24× | 1,856.6 |
| Rustata/MP | 1 | 10,389.87 | 2.51× | 1,857.0 |
| Rustata | 8 | 2,451.26 | 10.64× | 1,925.2 |
| Rustata/MP | 8 | 1,872.91 | 13.93× | 1,924.6 |
| Rustata | 16 | 2,379.06 | 10.97× | 1,948.4 |
| Rustata/MP | 16 | 1,543.91 | 16.90× | 1,948.5 |
| Rustata | 32 | 2,775.65 | 9.40× | 1,992.9 |
| Rustata/MP | 32 | 1,473.98 | 17.70× | 1,997.6 |
| Rustata | auto | 2,738.06 | 9.53× | 1,997.8 |
| Rustata/MP | auto | 1,490.02 | 17.51× | 1,996.5 |

## Six models

The sequence is OLS, clustered OLS, fixed effects, 2SLS, Logit and Probit.

| Engine | Threads | Time (ms) | Speed vs. SE 17 | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Stata/SE 17.0 | 1 | 74,766.00 | 1.00× | 236.4 |
| Rustata | 1 | 16,433.64 | 4.55× | 2,519.6 |
| Rustata/MP | 1 | 14,909.30 | 5.01× | 2,556.2 |
| Rustata | 8 | 5,175.68 | 14.45× | 3,231.6 |
| Rustata/MP | 8 | 3,273.75 | 22.84× | 3,170.4 |
| Rustata | 16 | 5,080.82 | 14.72× | 3,361.1 |
| Rustata/MP | 16 | 2,762.32 | 27.07× | 3,361.6 |
| Rustata | 32 | 5,210.73 | 14.35× | 3,511.9 |
| Rustata/MP | 32 | 2,752.43 | 27.16× | 3,504.8 |
| Rustata | auto | 5,230.96 | 14.29× | 3,513.4 |
| Rustata/MP | auto | 2,720.43 | 27.48× | 3,498.1 |

## Binary stages within each workflow

These are the individual command medians in milliseconds. Their sum can differ from the median of the workflow totals.

| Engine | Threads | Pair Logit | Pair Probit | Six models Logit | Six models Probit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stata/SE 17.0 | 1 | 14,667.00 | 11,429.00 | 14,683.00 | 11,560.00 |
| Rustata | 1 | 5,916.80 | 5,716.75 | 5,900.70 | 5,719.01 |
| Rustata/MP | 1 | 5,262.76 | 5,114.59 | 5,100.68 | 5,166.80 |
| Rustata | 8 | 1,319.07 | 1,123.31 | 1,097.64 | 1,116.02 |
| Rustata/MP | 8 | 945.92 | 929.74 | 932.42 | 919.21 |
| Rustata | 16 | 1,297.26 | 1,095.88 | 1,146.28 | 1,134.18 |
| Rustata/MP | 16 | 805.43 | 753.82 | 714.90 | 764.17 |
| Rustata | 32 | 1,454.47 | 1,304.20 | 1,265.89 | 1,273.49 |
| Rustata/MP | 32 | 743.37 | 733.58 | 745.25 | 719.92 |
| Rustata | auto | 1,466.99 | 1,295.73 | 1,317.61 | 1,275.23 |
| Rustata/MP | auto | 749.90 | 740.60 | 722.75 | 723.41 |

At 16 threads the standalone MP Probit times varied from 816.56 to 1,086.66 ms. All six original runs are included.

## What changed

1. The scheduler accounts for per-row setup as well as the SIMD operations of each triangular Hessian row. Wide fits can have more output partitions than workers.
2. The panel size depends on the number of workers, partitions and padded row width. The scheduler evens out the final panel. All partitions finish a panel before starting the next.
3. A single pool serves the fit. On this panel the row passes use up to 16 simultaneous tasks at the 32-thread and automatic settings, while the gradient and Hessian can use all 32 workers.
4. Each worker computes independent column sums and squared norms from the original selected rows. Predictions run independently by row and the main thread tallies completely determined outcomes in row order.
5. Each fit reuses the same squared norms for Newton steps and final inversion. Replicates compute fresh norms for their own weights.

The schedule applies to sufficiently large dense fits. Every sum and compensation retains its original floating-point order.

## Numerical checks

The 600 Rust fits in 240 processes agreed bit for bit on the 101 coefficients and all 10,201 covariance entries per model. The driver also verified sample size and binary convergence. All 60 timed Stata/SE 17.0 fits matched the separately collected Stata/SE 14.2 and 17.0 coefficients and covariance matrices bit for bit on this panel. The scaled error below is the absolute difference divided by `max(1, abs(Stata value))`.

| Model | Maximum coefficient error | Maximum covariance error | Scaled tolerance 1e-12 | Scaled tolerance 1e-10 |
| --- | ---: | ---: | ---: | ---: |
| Logit | 5.2e-17 | 7.2e-20 | Pass | Pass |
| Probit | 8.67e-18 | 1.72e-20 | Pass | Pass |
| OLS | 2.72e-12 | 4.26e-17 | Above tolerance | Pass |
| Clustered OLS | 2.72e-12 | 8.61e-17 | Above tolerance | Pass |
| Fixed effects | 3.37e-13 | 5.01e-19 | Pass | Pass |
| 2SLS | 2.71e-12 | 5.5e-17 | Above tolerance | Pass |

A separate 100,000-row sequence checked sample membership, iteration counts, likelihood histories, gradients, means, completely determined outcome counts, coefficients and covariance across both Rust builds and all five settings. A filtered test with offsets and frequency weights also checked both Stata versions. All programs reported 430 and 582 for the two weighted counts and identical column means.

Across ten further mixed-type cases the Rust outputs matched bit for bit. Four default fits with exclusions or frequency weights differed between the two Stata versions. Maximum absolute differences across coefficients and covariance entries were 6.34e-9 versus 14.2 and 3.98e-12 versus 17.0. These differences also occur in upstream Rustata.

## Individual runs

Each cell reports one process. The timings sum the model commands within a workflow. The memory tables show the peak over that same process. Values below are rounded to two decimal places for display. We computed medians and speed ratios before rounding.

<details>
<summary>Fit time in milliseconds by round</summary>

**Logit**

| Engine | Threads | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Run 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stata/SE 17.0 | 1 | 14,627.00 | 14,848.00 | 14,617.00 | 14,567.00 | 14,577.00 | 14,551.00 |
| Rustata | 1 | 5,995.92 | 5,878.53 | 5,796.67 | 5,871.99 | 5,879.65 | 5,883.85 |
| Rustata/MP | 1 | 5,265.56 | 5,266.76 | 5,267.30 | 5,267.05 | 5,270.18 | 5,264.57 |
| Rustata | 8 | 1,333.30 | 1,321.21 | 1,303.86 | 1,327.98 | 1,336.96 | 1,334.20 |
| Rustata/MP | 8 | 941.96 | 954.63 | 941.93 | 945.00 | 936.73 | 942.58 |
| Rustata | 16 | 1,369.40 | 1,394.29 | 1,346.62 | 1,353.48 | 1,472.14 | 1,370.86 |
| Rustata/MP | 16 | 764.52 | 748.22 | 847.30 | 776.71 | 782.47 | 819.91 |
| Rustata | 32 | 1,455.43 | 1,506.36 | 1,384.69 | 1,481.95 | 1,504.63 | 1,454.72 |
| Rustata/MP | 32 | 748.75 | 744.78 | 753.24 | 743.53 | 766.14 | 761.57 |
| Rustata | auto | 1,464.96 | 1,478.01 | 1,490.44 | 1,511.54 | 1,495.47 | 1,496.13 |
| Rustata/MP | auto | 764.43 | 735.85 | 724.96 | 766.71 | 757.53 | 747.06 |

**Probit**

| Engine | Threads | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Run 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stata/SE 17.0 | 1 | 11,657.00 | 11,631.00 | 11,648.00 | 11,586.00 | 11,654.00 | 11,596.00 |
| Rustata | 1 | 5,838.74 | 5,837.98 | 5,718.60 | 5,855.86 | 5,893.19 | 5,740.12 |
| Rustata/MP | 1 | 5,397.02 | 5,295.86 | 5,306.38 | 5,334.80 | 5,291.91 | 5,318.13 |
| Rustata | 8 | 1,344.30 | 1,339.03 | 1,326.64 | 1,323.95 | 1,324.13 | 1,342.24 |
| Rustata/MP | 8 | 951.88 | 942.10 | 943.08 | 949.46 | 948.85 | 945.14 |
| Rustata | 16 | 1,310.86 | 1,371.44 | 1,383.28 | 1,352.85 | 1,464.16 | 1,382.50 |
| Rustata/MP | 16 | 1,086.66 | 866.84 | 829.10 | 821.72 | 816.56 | 858.85 |
| Rustata | 32 | 1,489.34 | 1,426.19 | 1,457.15 | 1,460.39 | 1,482.33 | 1,414.05 |
| Rustata/MP | 32 | 727.80 | 744.36 | 762.44 | 781.97 | 735.99 | 770.44 |
| Rustata | auto | 1,492.50 | 1,446.96 | 1,474.58 | 1,454.91 | 1,473.49 | 1,438.23 |
| Rustata/MP | auto | 782.98 | 766.08 | 755.85 | 738.96 | 724.91 | 764.32 |

**Logit then Probit**

| Engine | Threads | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Run 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stata/SE 17.0 | 1 | 26,173.00 | 26,038.00 | 26,230.00 | 26,087.00 | 26,040.00 | 26,089.00 |
| Rustata | 1 | 11,750.33 | 11,767.32 | 11,402.08 | 11,590.17 | 11,679.13 | 11,454.24 |
| Rustata/MP | 1 | 10,401.83 | 10,377.91 | 10,476.50 | 10,357.64 | 10,359.73 | 10,545.16 |
| Rustata | 8 | 2,470.35 | 2,457.00 | 2,445.51 | 2,426.18 | 2,433.34 | 2,463.40 |
| Rustata/MP | 8 | 1,880.27 | 1,871.57 | 1,906.89 | 1,874.24 | 1,866.20 | 1,868.64 |
| Rustata | 16 | 2,444.51 | 2,368.71 | 2,389.42 | 2,334.07 | 2,426.78 | 2,364.05 |
| Rustata/MP | 16 | 1,635.93 | 1,528.84 | 1,512.61 | 1,610.03 | 1,558.99 | 1,497.55 |
| Rustata | 32 | 2,816.63 | 2,684.46 | 2,774.78 | 2,668.06 | 2,776.51 | 2,898.47 |
| Rustata/MP | 32 | 1,493.32 | 1,470.40 | 1,477.56 | 1,453.26 | 1,496.40 | 1,458.92 |
| Rustata | auto | 2,824.87 | 2,748.10 | 2,809.87 | 2,728.02 | 2,711.80 | 2,710.48 |
| Rustata/MP | auto | 1,531.67 | 1,451.63 | 1,451.04 | 1,498.37 | 1,484.63 | 1,495.40 |

**Six models**

| Engine | Threads | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Run 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stata/SE 17.0 | 1 | 74,889.00 | 74,761.00 | 74,658.00 | 74,771.00 | 74,974.00 | 74,534.00 |
| Rustata | 1 | 16,537.11 | 16,438.26 | 16,301.78 | 16,488.76 | 16,429.02 | 16,403.57 |
| Rustata/MP | 1 | 14,849.15 | 15,024.90 | 14,932.04 | 14,886.56 | 14,856.04 | 14,961.11 |
| Rustata | 8 | 5,167.65 | 5,195.26 | 5,186.18 | 5,131.56 | 5,168.77 | 5,182.58 |
| Rustata/MP | 8 | 3,261.31 | 3,282.83 | 3,287.61 | 3,257.12 | 3,264.67 | 3,284.84 |
| Rustata | 16 | 5,164.37 | 5,093.75 | 5,028.19 | 5,119.80 | 5,067.89 | 5,041.55 |
| Rustata/MP | 16 | 2,731.54 | 2,921.61 | 2,773.03 | 2,751.62 | 2,708.58 | 2,835.08 |
| Rustata | 32 | 5,242.69 | 5,413.13 | 5,289.32 | 5,131.97 | 5,178.77 | 5,161.67 |
| Rustata/MP | 32 | 2,767.22 | 2,738.43 | 2,758.71 | 2,779.47 | 2,746.15 | 2,683.25 |
| Rustata | auto | 5,225.72 | 5,236.20 | 5,151.61 | 5,240.31 | 5,190.77 | 5,267.19 |
| Rustata/MP | auto | 2,703.55 | 2,727.35 | 2,794.00 | 2,713.50 | 2,746.88 | 2,708.10 |

</details>

<details>
<summary>Peak RSS in MiB by round</summary>

**Logit**

| Engine | Threads | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Run 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stata/SE 17.0 | 1 | 197.43 | 197.33 | 197.42 | 197.41 | 197.43 | 197.41 |
| Rustata | 1 | 1,774.11 | 1,775.32 | 1,775.35 | 1,775.59 | 1,775.27 | 1,775.82 |
| Rustata/MP | 1 | 1,776.51 | 1,776.01 | 1,776.04 | 1,775.94 | 1,776.29 | 1,776.12 |
| Rustata | 8 | 1,893.30 | 1,892.73 | 1,892.38 | 1,892.31 | 1,892.57 | 1,891.73 |
| Rustata/MP | 8 | 1,893.16 | 1,894.64 | 1,895.11 | 1,893.16 | 1,893.95 | 1,894.39 |
| Rustata | 16 | 1,901.43 | 1,898.31 | 1,896.54 | 1,896.52 | 1,908.79 | 1,899.85 |
| Rustata/MP | 16 | 1,899.63 | 1,898.05 | 1,900.63 | 1,900.75 | 1,900.37 | 1,901.18 |
| Rustata | 32 | 1,940.72 | 1,946.95 | 1,951.09 | 1,942.93 | 1,942.20 | 1,944.07 |
| Rustata/MP | 32 | 1,943.92 | 1,948.75 | 1,937.77 | 1,943.82 | 1,943.70 | 1,948.16 |
| Rustata | auto | 1,942.80 | 1,954.42 | 1,938.59 | 1,938.83 | 1,947.91 | 1,946.07 |
| Rustata/MP | auto | 1,949.68 | 1,943.72 | 1,948.78 | 1,943.88 | 1,947.52 | 1,948.39 |

**Probit**

| Engine | Threads | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Run 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stata/SE 17.0 | 1 | 197.38 | 197.41 | 197.41 | 197.41 | 197.40 | 197.39 |
| Rustata | 1 | 1,774.11 | 1,773.82 | 1,773.68 | 1,773.64 | 1,775.48 | 1,773.62 |
| Rustata/MP | 1 | 1,775.96 | 1,776.27 | 1,775.94 | 1,776.45 | 1,776.04 | 1,776.20 |
| Rustata | 8 | 1,892.27 | 1,893.55 | 1,892.77 | 1,892.88 | 1,894.30 | 1,892.59 |
| Rustata/MP | 8 | 1,894.57 | 1,893.05 | 1,893.57 | 1,892.05 | 1,892.24 | 1,893.60 |
| Rustata | 16 | 1,899.37 | 1,898.77 | 1,908.62 | 1,897.87 | 1,901.56 | 1,906.34 |
| Rustata/MP | 16 | 1,910.54 | 1,907.89 | 1,899.40 | 1,896.63 | 1,898.41 | 1,902.02 |
| Rustata | 32 | 1,937.56 | 1,945.60 | 1,947.31 | 1,946.63 | 1,945.96 | 1,949.06 |
| Rustata/MP | 32 | 1,947.84 | 1,953.46 | 1,946.43 | 1,948.62 | 1,952.85 | 1,946.88 |
| Rustata | auto | 1,946.30 | 1,942.65 | 1,949.14 | 1,946.54 | 1,942.54 | 1,952.88 |
| Rustata/MP | auto | 1,948.05 | 1,942.30 | 1,948.15 | 1,944.83 | 1,948.48 | 1,946.27 |

**Logit then Probit**

| Engine | Threads | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Run 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stata/SE 17.0 | 1 | 197.83 | 197.85 | 197.80 | 197.86 | 197.84 | 197.85 |
| Rustata | 1 | 1,856.71 | 1,856.01 | 1,856.51 | 1,856.75 | 1,856.62 | 1,856.61 |
| Rustata/MP | 1 | 1,856.75 | 1,857.08 | 1,857.12 | 1,856.67 | 1,857.18 | 1,856.91 |
| Rustata | 8 | 1,923.70 | 1,925.93 | 1,924.66 | 1,928.73 | 1,925.68 | 1,922.30 |
| Rustata/MP | 8 | 1,925.96 | 1,924.63 | 1,923.60 | 1,923.87 | 1,924.49 | 1,925.05 |
| Rustata | 16 | 1,946.82 | 1,946.61 | 1,948.15 | 1,949.58 | 1,948.71 | 1,949.52 |
| Rustata/MP | 16 | 1,941.75 | 1,955.05 | 1,950.29 | 1,946.79 | 1,941.63 | 1,950.68 |
| Rustata | 32 | 1,993.54 | 1,983.08 | 1,992.27 | 2,003.69 | 1,997.01 | 1,990.02 |
| Rustata/MP | 32 | 1,992.64 | 1,998.04 | 1,999.76 | 1,994.97 | 1,997.09 | 2,003.89 |
| Rustata | auto | 2,000.52 | 1,992.76 | 1,997.13 | 1,996.83 | 1,998.48 | 1,998.56 |
| Rustata/MP | auto | 1,992.68 | 1,998.55 | 1,995.95 | 2,006.92 | 1,997.03 | 1,994.46 |

**Six models**

| Engine | Threads | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Run 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stata/SE 17.0 | 1 | 236.41 | 236.38 | 236.37 | 236.36 | 236.36 | 236.38 |
| Rustata | 1 | 2,519.98 | 2,519.27 | 2,519.72 | 2,519.39 | 2,519.23 | 2,519.96 |
| Rustata/MP | 1 | 2,521.27 | 2,520.86 | 2,591.73 | 2,591.08 | 2,520.55 | 2,591.40 |
| Rustata | 8 | 3,169.71 | 3,231.44 | 3,169.47 | 3,239.81 | 3,233.21 | 3,231.79 |
| Rustata/MP | 8 | 3,169.67 | 3,233.01 | 3,107.29 | 3,169.39 | 3,171.04 | 3,233.34 |
| Rustata | 16 | 3,360.12 | 3,361.38 | 3,360.66 | 3,362.89 | 3,361.36 | 3,360.88 |
| Rustata/MP | 16 | 3,361.77 | 3,363.94 | 3,363.11 | 3,360.28 | 3,361.33 | 3,360.92 |
| Rustata | 32 | 3,514.18 | 3,510.35 | 3,494.04 | 3,496.17 | 3,513.52 | 3,514.57 |
| Rustata/MP | 32 | 3,485.89 | 3,519.11 | 3,516.71 | 3,513.95 | 3,495.75 | 3,494.71 |
| Rustata | auto | 3,522.82 | 3,512.98 | 3,507.97 | 3,520.61 | 3,513.83 | 3,498.68 |
| Rustata/MP | auto | 3,498.17 | 3,501.70 | 3,493.73 | 3,498.25 | 3,489.13 | 3,498.09 |

</details>

## Reproduce

Build the two Rust checkouts separately with `cargo build --locked --release --bin rustata-cli`. Use the [benchmark driver](../scripts/bench-mp-binary.py) from the current MP checkout with Linux, Python 3.11 or newer, NumPy, pandas and a licensed Stata/SE 17.0 executable. Set `UPSTREAM` and `MP` to the release binaries and replace `stata17` with the local command if needed.

```sh
python3 scripts/bench-mp-binary.py "$UPSTREAM" "$MP" --stata17 stata17 \
  --threads 1 8 16 32 --rounds 6 --matrices values.npz > runs.csv
```

The driver generates the panel once with seed 20270101 and adds `auto` to the fixed settings. It alternates the two Rust builds, then runs Stata/SE once per workload per round. Its CSV includes the command timings, peak RSS and numerical fingerprints. It checks equality within the Rust runs and within the Stata runs, then compares coefficients and the full covariance matrix with Stata using a scaled tolerance of `1e-12` for Logit and Probit and `1e-10` for the four other models. The `build` column uses `stata17`, `upstream` and `mp`. Divide `peak_rss_kib` by 1,024 to obtain MiB.

To generate desktop and mobile charts from your own measurements, run the [plotting script](../scripts/plot-mp-binary.py) with the CSV written by the command above.

```sh
python3 scripts/plot-mp-binary.py runs.csv
```

For the separate cross-version checks use [bench-mp-estimation.py](../scripts/bench-mp-estimation.py) with the same binaries, `--rows 1000000 --columns 100 --threads 16 --pin --check-bits --stata-se stata14 stata17` and `--models logit probit`. Select one model for each standalone run or `--models ols cluster fe iv logit probit` for the longer workflow.
