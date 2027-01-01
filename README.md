# Rustata/MP

Rustata/MP runs Stata do-files and uses multiple CPU cores for design matrix preparation in OLS, fixed-effects and instrumental-variable regressions, Logit and Probit estimation, dense Mata matrix products, and selected loops. It tracks the `master` branch of [Rustata](https://github.com/AIEconomist/rustata).

[Regression benchmarks](#regression-benchmarks) · [Matrix and command comparison](#stata-14-and-17-vs-rustata-and-rustatamp) · [15 more workloads](#15-more-workloads) · [Build and run](#run-rustatamp) · [Thread controls](#thread-controls) · [Numerical checks](#numerical-checks) · [Track upstream](#track-upstream)

## Regression benchmarks

### Logit and Probit

On one million observations with 100 predictors, **Logit ran 1.98× as fast as upstream Rustata and Probit ran 1.93× as fast** on `auto`. Compared with the previous MP release build, median fit time fell **15.6% for Logit** and **13.5% for Probit**. Peak resident memory rose about 5% for each fit.

<picture>
  <source media="(max-width: 680px)" srcset="docs/images/mp-binary-scheduling-mobile.svg">
  <img src="docs/images/mp-binary-scheduling.svg" width="880" alt="Standalone fit times at 1, 8, 16 and 32 threads and on auto. From previous to updated MP, Logit fell from 891.70 to 752.30 ms on auto and Probit from 878.62 to 760.09 ms. Both changed by less than 1% on one thread.">
</picture>

**Automatic thread selection.** Times are in milliseconds. Both change columns compare updated MP with previous MP. Peak RSS covers the whole process.

| Workload | Rustata | Previous MP | Updated MP | Time change | Peak RSS change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logit | 1,492.95 | 891.70 | **752.30** | -15.6% | +97 MiB (+5.2%) |
| Probit | 1,464.20 | 878.62 | **760.09** | -13.5% | +94 MiB (+5.1%) |
| Logit then Probit | 2,738.06 | 1,749.24 | **1,490.02** | -14.8% | +125 MiB (+6.7%) |
| Six models | 5,230.96 | 2,969.90 | **2,720.43** | -8.4% | +7 MiB (+0.2%) |

The six-model run fits OLS, clustered OLS, fixed effects and 2SLS before Logit and Probit in the same process. Times exclude startup and loading. Each cell uses the median of six runs on a Ryzen 9 7950X. We omitted the thread option on [Rustata `263bde6`](https://github.com/AIEconomist/rustata/commit/263bde6a485c85d5d3aa09f1098be95f08e8b825) and passed `--threads auto` to [previous MP `d91275a`](https://github.com/haphap/rustata-mp/commit/d91275a7a1fc52d0501294ad917b4207e6d3acfb) and [updated MP `56ffc63`](https://github.com/haphap/rustata-mp/commit/56ffc63f10d9c0a998264af4d14ccae9d2afdcd6). All three detected 32 logical CPUs.

All three Rust builds returned bit-identical coefficients and covariance matrices across all five thread settings. [Full timings and peak RSS](docs/mp-binary-scheduling.md#comparison) · [Stata/SE 14.2 and 17.0 checks](docs/mp-binary-scheduling.md#numerical-checks) · [Reproduce the benchmark](docs/mp-binary-scheduling.md#reproduce)

<details>
<summary>Earlier Logit, Probit and five-model benchmarks</summary>

In the [previous Logit and Probit comparison](docs/mp-binary.md), standalone fit times on `auto` fell 41.3% and 39.4% respectively against the preceding MP build. In the [earlier five-model workflow](docs/mp-workflows.md), MP ran at 1.61× upstream speed on `auto` with 0.3% lower peak RSS.

</details>

### Earlier four-way measurements

**OLS ran 2.84× as fast on auto** with one million observations and 100 regressors. Median time fell from **344.31 ms in Rustata to 121.32 ms in Rustata/MP**. At 16 threads the same fit took 341.48 ms and 128.87 ms respectively.

<picture>
  <source media="(max-width: 680px)" srcset="docs/images/mp-estimation-mobile.svg">
  <img src="docs/images/mp-estimation.svg" width="880" alt="Median time for five models on one million rows with 100 regressors. Stata/SE 14.2 and 17.0 on one core, Rustata and Rustata/MP at 1, 8, 16 and 32 threads and on auto. OLS on auto took 344.31 ms in Rustata and 121.32 ms in MP. Full timings follow.">
</picture>

The chart compares Stata/SE 14.2 and 17.0 on one core each with release builds of [Rustata `263bde6`](https://github.com/AIEconomist/rustata/commit/263bde6a485c85d5d3aa09f1098be95f08e8b825) and [Rustata/MP `0972619`](https://github.com/haphap/rustata-mp/commit/09726194a2d4762ff87607687e0e78db03ea2998). The bars compare the Rust builds on a linear scale within each model. **Shorter is faster.** Times are medians of three runs on a Ryzen 9 7950X. We remeasured both Rust builds and reused [Stata timings from the same datasets](docs/mp-estimation.md#workload-grid).

On `auto`, MP was **2.37× as fast for clustered OLS** and **2.07× as fast for 2SLS**. Upstream was faster for fixed effects (454.19 vs 541.50 ms). Logit times differed by about 1 ms. Both programs detected 32 logical processors on `auto`. The fixed 32-thread and automatic runs were timed separately. [Individual runs and settings](docs/mp-estimation.md#fixed-32-and-automatic-runs)

<details>
<summary><strong>All 12 timings per model, including 16 threads and auto</strong></summary>

Each thread column gives **Rustata → Rustata/MP** in milliseconds. In this earlier comparison both programs used automatic detection without a fixed thread count.

| Model | SE 14.2 | SE 17.0 | 1 thread | 8 threads | 16 threads | 32 threads | Auto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OLS | 3,999.00 | 3,410.00 | 865.89 → 867.42 | 370.68 → 155.52 | 341.48 → 128.87 | 346.96 → 123.66 | 344.31 → 121.32 |
| Clustered OLS | 4,978.00 | 4,147.00 | 881.06 → 900.21 | 415.67 → 184.27 | 376.16 → 152.06 | 373.47 → 146.80 | 344.81 → 145.73 |
| Fixed effects | 19,048.00 | 16,772.00 | 1,445.35 → 1,457.54 | 662.19 → 581.54 | 614.79 → 528.94 | 629.22 → 575.04 | 454.19 → 541.50 |
| IV / 2SLS | 30,922.00 | 25,842.00 | 1,760.19 → 1,764.68 | 1,548.48 → 746.09 | 1,536.66 → 732.68 | 1,533.74 → 971.76 | 1,537.77 → 742.76 |
| Logit | 16,275.00 | 15,237.00 | 5,876.39 → 5,779.17 | 1,259.72 → 1,170.56 | 1,244.48 → 1,170.66 | 1,588.50 → 1,617.57 | 1,475.41 → 1,476.45 |

</details>

<details>
<summary><strong>All 45 cases · 100,000 to 10 million observations · 10, 50 and 100 regressors</strong></summary>

Each chart shows one run per setting across three model widths. The one-million-row chart includes the first run of the comparison above. Stata/SE values come from the same synthetic panels measured earlier. [Timing tables](docs/mp-estimation.md#workload-grid) · [Numerical checks](docs/mp-estimation.md#numerical-checks)

<picture>
  <source media="(max-width: 680px)" srcset="docs/images/mp-estimation-100k-mobile.svg">
  <img src="docs/images/mp-estimation-100k.svg" width="880" alt="100,000 observations, five models and 10, 50 or 100 regressors. Stata/SE 14.2 and 17.0 and both Rust builds at 1, 8, 16 and 32 threads and on auto. Single-run timings in milliseconds.">
</picture>

<picture>
  <source media="(max-width: 680px)" srcset="docs/images/mp-estimation-1m-mobile.svg">
  <img src="docs/images/mp-estimation-1m.svg" width="880" alt="1,000,000 observations, five models and 10, 50 or 100 regressors. Stata/SE 14.2 and 17.0 and both Rust builds at 1, 8, 16 and 32 threads and on auto. Single-run timings in milliseconds.">
</picture>

<picture>
  <source media="(max-width: 680px)" srcset="docs/images/mp-estimation-10m-mobile.svg">
  <img src="docs/images/mp-estimation-10m.svg" width="880" alt="10,000,000 observations, five models and 10, 50 or 100 regressors. Stata/SE 14.2 and 17.0 and both Rust builds at 1, 8, 16 and 32 threads and on auto. Single-run timings in milliseconds.">
</picture>

</details>

### What changed in OLS

MP prepares independent columns in parallel, converts packed numeric values to doubles with AVX2 on supported CPUs and reuses empty buffers between fits. Each fit reads the current data. The solver keeps upstream's floating-point order. [Thread and memory controls](#thread-controls)

In a separate comparison with the **previous MP build**, ordinary OLS on ten million observations and 100 regressors took **3.48 s → 1.41 s at 16 threads** and **3.50 s → 1.43 s on auto**. These are medians of four paired runs. [Before and after at all five settings](docs/mp-estimation.md#ols-version-comparison)

These charts predate the shared buffers and single-thread memory changes. See [workflow benchmarks](docs/mp-workflows.md) for timings and peak memory against upstream with the current thread controls.

The two Rust builds returned identical coefficient and covariance bits across the 45 cases. [Stata comparisons](docs/mp-estimation.md#numerical-checks) · [Reproduce the charts](docs/mp-estimation.md#reproduction) · [Benchmark script](scripts/bench-mp-estimation.py)

## Mata matrix multiplication benchmarks

> The matrix and command charts below report earlier benchmarks against Rustata `4ef89a0`. The [regression benchmarks](#regression-benchmarks) above use upstream `263bde6` and include the OLS update.

With 8 threads, Rustata/MP multiplied two 1024 × 1024 real matrices **8.43× as fast** as upstream Rustata. The time per product fell from **62.32 ms to 7.40 ms**.

<picture>
  <source media="(max-width: 600px)" srcset="docs/images/mata-product-mobile.svg">
  <img src="docs/images/mata-product.svg" width="880" alt="Time per 1024 × 1024 matrix product, Rustata vs Rustata/MP. One thread, 62.34 vs 51.64 ms (1.21×). Eight threads, 62.32 vs 7.40 ms (8.43×). 32 threads, 62.18 vs 5.25 ms (11.83×).">
</picture>

AMD Ryzen 9 7950X · Linux x86-64 · Release builds · Median of 15 runs per setting

Each pair uses the same thread limit. All bars share one scale. We timed `C = A * B` with both inputs in memory. Other commands and matrix sizes can scale differently.

<details>
<summary><strong>Compare all four builds and reproduce the chart</strong></summary>

Times are milliseconds per product with default MP scheduling. The paired bars follow the [Rustata homepage](https://rustata.org/) layout and compare the first and last rows below. Speedup uses the unrounded medians.

| Release build | 1 thread | 8 threads | 32 threads |
| --- | ---: | ---: | ---: |
| [Upstream Rustata · 4ef89a0](https://github.com/AIEconomist/rustata/commit/4ef89a0bec0237a441a62d7527859cd4b2e213e4) | 62.339 | 62.316 | 62.180 |
| [MP with adaptive scheduling · 07455d0](https://github.com/haphap/rustata-mp/commit/07455d066657e13844084d41f786ea1d947aef4d) | 62.977 | 8.984 | 5.761 |
| [MP with thread controls · 86f8756](https://github.com/haphap/rustata-mp/commit/86f87560fbdcbceff2bc9bc44220916bff0fb8b0) | 52.600 | 7.458 | 5.294 |
| [MP with 64-byte alignment · 23f244a](https://github.com/haphap/rustata-mp/commit/23f244afc8e63753aae08f60438b0b3e46e26f49) | **51.636** | **7.396** | **5.254** |

Use the same [benchmark do-file](scripts/bench-mp.do) with each binary. Run the following command in a fresh process for each measurement, replacing `8` with `1` or `32` for the other columns.

```sh
./target/release/rustata-cli run --offline --threads 8 scripts/bench-mp.do
```

The script warms up once, times five products, then checks the sum. Each of 15 rounds ran the configurations in random order. We used Rust 1.94.1 and the workspace release profile. One thread used CPU 0, eight used physical cores 0–7 sharing an L3 cache, and 32 used all logical CPUs.

</details>

<details>
<summary><strong>Alignment check at 1023, 1024 and 1025 columns</strong></summary>

Earlier builds sometimes gave different timings with `--mp-threads auto` and with the option omitted. Both forms select the same policy, but the command line could change the starting address of the right-hand matrix.

A row of 1024 doubles occupies 8192 bytes, exactly 128 cache lines of 64 bytes each. When the first row starts on a cache line, every row does. Removing or adding one column shifts each successive row by −8 or +8 bytes relative to that boundary. These three widths test sensitivity to alignment with almost the same arithmetic cost.

We timed five square products per run at eight threads. The table shows median milliseconds per product across 15 runs.

| Columns | Bytes per row | Before · omitted | Before · `auto` | Aligned · omitted | Aligned · `auto` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1023 | 8184 | 8.42 | 8.41 | 8.44 | 8.42 |
| 1024 | 8192 | 8.80 | 7.46 | 7.40 | 7.43 |
| 1025 | 8200 | 9.11 | 9.05 | 9.11 | 9.13 |

A longer follow-up at 1024 columns with 48 balanced groups and 32 timed products per run measured a **0.33%** difference (95% bootstrap interval −0.40% to +0.83%).

On native builds, dense real matrices with at least 512 elements reserve up to seven extra doubles to align the first element to 64 bytes when space permits. Rows remain contiguous. Widths of 1023 and 1025 doubles saw little benefit. Constructing the inputs alone took about 3–5% longer. Including construction and one 1024 × 1024 product, the eight-thread default went from 15.12 to 13.85 ms.

</details>

<a name="stata-14-and-17-on-one-core"></a>

<a name="stata-14-and-17-vs-rustatamp-auto"></a>

## Stata 14 and 17 vs Rustata and Rustata/MP

Compare **Rustata** (blue) and **Rustata/MP** (red) at the same limit of **1, 8 or 32 threads**. Both Stata/SE versions used one processor. The separate MP `auto` run allowed up to 32 threads.

Square sizes double from **64 × 64 to 4096 × 4096**. For the largest product at 32 threads, Rustata took **8.45 s** and MP took **0.376 s**. The two builds had similar OLS times at 8 threads (0.323 and 0.325 ms).

<picture>
  <source media="(max-width: 680px)" srcset="docs/images/stata-rustata-threads-mobile.svg">
  <img src="docs/images/stata-rustata-threads.svg" width="880" alt="Median milliseconds for 16 workloads including seven square products from 64 to 4096 per side. Stata/SE 14.2 and 17.0 appear alongside three pairs of Rustata and Rustata/MP timings at 1, 8 and 32 threads, plus a separate Rustata/MP auto run. The full table follows.">
</picture>

AMD Ryzen 9 7950X · Linux x86-64 · Synthetic data · Median milliseconds per operation · 15 rounds, except 5 for 4096 × 4096

**Shorter bars are faster. Each workload has its own scale.** Among single-threaded runs, Stata/SE 17.0 led on square products from 256 × 256 up. MP `auto` beat single-threaded MP on 12 of 16 workloads. The 64 × 64 product, cross-product, prediction and 400-iteration loop took longer with `auto`.

The [other products](#matrix-shapes) use 128, 128 and 8192 terms per output cell, respectively. The cross-product (`X′X`) and prediction (`Xb`) use a 32,768 × 32 matrix. Sorting and OLS use 262,147 observations. [Numerical checks](#numerical-checks) cover all 16 workloads.

<details>
<summary><strong>All nine timings and repeat counts for each workload</strong></summary>

The 1-, 8- and 32-thread columns show **Rustata → Rustata/MP** in milliseconds. The last timing column shows automatic detection in MP. Every configuration used the same repeat count within a row. Sorting includes both the sort by key and the return to the original order.

| Workload | SE 14.2 | SE 17.0 | 1 thread | 8 threads | 32 threads | MP auto | Repeats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 × 64 | 0.0723 | 0.0200 | 0.0116 → 0.0107 | 0.0118 → 0.0110 | 0.0119 → 0.0110 | 0.0111 | 4096 |
| 128 × 128 | 0.521 | 0.0957 | 0.0760 → 0.0748 | 0.0772 → 0.0191 | 0.0775 → 0.0699 | 0.0695 | 512 |
| 256 × 256 | 4.031 | 0.625 | 0.665 → 0.658 | 0.686 → 0.112 | 0.694 → 0.207 | 0.204 | 64 |
| 512 × 512 | 33.08 | 4.667 | 5.777 → 5.644 | 5.951 → 0.849 | 5.957 → 0.823 | 0.812 | 12 |
| 1024 × 1024 | 258.67 | 34.67 | 52.77 → 52.15 | 52.22 → 7.930 | 53.08 → 5.707 | 5.693 | 3 |
| 2048 × 2048 | 2399.0 | 240.00 | 864.94 → 721.44 | 867.04 → 100.68 | 869.13 → 51.79 | 51.54 | 1 |
| 4096 × 4096 | 23586 | 1779.0 | 8415.7 → 6303.1 | 8450.8 → 855.28 | 8451.7 → 375.96 | 380.53 | 1 |
| 4096 × 256 · 128 terms | 32.67 | 5.333 | 5.906 → 5.903 | 6.053 → 0.946 | 6.137 → 1.147 | 1.133 | 12 |
| 256 × 4096 · 128 terms | 33.92 | 5.917 | 9.222 → 7.029 | 9.442 → 1.137 | 9.437 → 1.235 | 1.173 | 12 |
| 128 × 128 · 8192 terms | 32.75 | 5.750 | 8.506 → 7.352 | 8.586 → 1.237 | 8.621 → 0.782 | 0.778 | 12 |
| Cross-product | 12.19 | 5.438 | 0.748 → 0.748 | 0.777 → 0.778 | 0.776 → 0.779 | 0.780 | 16 |
| Prediction | 2.281 | 0.570 | 0.158 → 0.157 | 0.164 → 0.164 | 0.166 → 0.167 | 0.167 | 128 |
| Loop · 400 | 4.250 | 4.062 | 1.050 → 1.003 | 1.194 → 0.253 | 1.190 → 1.177 | 1.182 | 16 |
| Loop · 800 | 16.75 | 15.88 | 3.885 → 3.730 | 0.792 → 0.765 | 0.549 → 0.537 | 0.555 | 8 |
| Sort twice | 119.00 | 42.00 | 7.741 → 7.692 | 3.126 → 3.175 | 6.884 → 6.796 | 6.935 | 3 |
| OLS | 17.00 | 15.38 | 1.204 → 1.165 | 0.323 → 0.325 | 0.427 → 0.401 | 0.419 | 8 |

</details>

<details>
<summary><strong>Reproduce the four-way comparison</strong></summary>

Use the [benchmark script](scripts/bench-mp-workloads.py) with the same [Rustata](https://github.com/AIEconomist/rustata/commit/4ef89a0bec0237a441a62d7527859cd4b2e213e4) and [Rustata/MP](https://github.com/haphap/rustata-mp/commit/23f244afc8e63753aae08f60438b0b3e46e26f49) release builds as above. Replace `stata14` and `stata17` with the commands for your licensed Stata/SE 14.2 and 17.0 installations.

```sh
python3 scripts/bench-mp-workloads.py ./upstream/rustata-cli ./target/release/rustata-cli \
  --stata-se stata14 stata17 --pin > one-core.csv
```

`--stata-se` sets both Rustata builds to one thread and checks the Stata versions, editions and processor counts. On Linux, `--pin` selects the first allowed logical CPU (CPU 0 here). The comparison covers Stata/SE only.

For the **8- and 32-thread pairs**, `--stata-workloads` selects the same 16 inputs and repeat counts without running Stata. Both builds used CPUs 0–7 at 8 threads and all 32 logical CPUs at 32 threads. MP kept its default automatic scheduling within each session limit. A command may use fewer threads.

```sh
python3 scripts/bench-mp-workloads.py ./upstream/rustata-cli ./target/release/rustata-cli \
  --stata-workloads --threads 8 32 --pin > multi-core.csv
```

For **MP auto**, the current script passes `--threads auto` and clears thread overrides from the environment. It verifies the MP setting and records the detected thread limit. All 230 runs reported 32 here.

```sh
python3 scripts/bench-mp-workloads.py --mp-auto-only ./target/release/rustata-cli > mp-auto.csv
```

The **2,070 measurements** cover nine configurations. We kept the original runs for the 14 unchanged workloads. We measured 2048 and 4096 separately, shuffling the order of thread limits and programs within each round. The 4096 case uses five rounds because a single product can take tens of seconds. All others use 15. Use `--rounds N` to override the count for every workload.

Each fresh process warmed up once. The timer covered only the repeated commands. We divided by the repeat count and took the median across rounds. The 2048 and 4096 cases time one product per run. The 1024 case times three, compared with five in the [first chart](#mata-matrix-multiplication-benchmarks).

To run just the two largest sizes, append `--square-sizes 2048 4096` before the output redirection. Use `--square-sizes 1023 1024 1025` to examine neighboring widths.

</details>

## 15 more workloads

[Square matrices](#square-matrices) · [Matrix shapes](#matrix-shapes) · [Loops and data commands](#loops-and-data-commands) · [Benchmark script](scripts/bench-mp-workloads.py)

We compared upstream Rustata with the aligned MP build at the same thread limit. **1× means equal time.** Above 1×, MP was faster. Below 1×, upstream was faster. Small differences around 1× can vary between runs.

### Square matrices

Doubling the side length quadruples the number of output cells and doubles the terms per cell. At 256 × 256, MP took **0.117 ms with 8 threads** and **0.212 ms with 32**. At 4096 × 4096, MP took **855.3 ms with 8 threads** and **376.0 ms with 32**.

<picture>
  <source media="(max-width: 600px)" srcset="docs/images/mp-square-scaling-mobile.svg">
  <img src="docs/images/mp-square-scaling.svg" width="880" alt="Speedup over upstream at 1, 8 and 32 threads. The 64 × 64 case stayed near 1×. At 256 × 256 the ratios were 1.02×, 5.93× and 3.31×. At 4096 × 4096 they were 1.34×, 9.88× and 22.48×.">
</picture>

The 1024 row uses the [original five-product benchmark](#mata-matrix-multiplication-benchmarks). The 2048 and 4096 rows use the same measurements as the [four-way comparison](#stata-14-and-17-vs-rustata-and-rustatamp). Medians cover 15 rounds for each size except 4096, which uses five.

All seven row widths here are multiples of 64 bytes. The alignment check above shows how nearby widths can change timings even when the arithmetic count barely changes.

### Matrix shapes

Each product below uses **134,217,728 scalar multiplications**. At 8 threads, the largest speedup came from a wide result with 256 rows and 4096 columns. The 512 × 512 product had the lowest elapsed time.

<picture>
  <source media="(max-width: 600px)" srcset="docs/images/mp-shapes-mobile.svg">
  <img src="docs/images/mp-shapes.svg" width="880" alt="Eight-thread speedups by output shape. 512 × 512 reached 6.73×, 4096 × 256 reached 6.07×, 256 × 4096 reached 7.90× and 128 × 128 reached 6.99×.">
</picture>

For an output with `n` rows, `m` columns and `k` terms per cell, the inputs are `n × k` and `k × m`. All four rows use the same time scale.

### Loops and data commands

At 8 threads, the 400-iteration Mata loop ran **4.83× as fast** in MP. In separate worker checks, upstream ran this loop serially. At 800 iterations both builds used parallel workers and their times were nearly identical.

<picture>
  <source media="(max-width: 600px)" srcset="docs/images/mp-commands-mobile.svg">
  <img src="docs/images/mp-commands.svg" width="880" alt="Eight-thread speedups. The 400- and 800-iteration loops measured 4.83× and 1.01×. The cross-product and prediction measured 1.00× each, sorting 1.03× and OLS 0.99×.">
</picture>

Compare bars **within each row**. The cross-product `X′X` and predictions `Xb` use the same 32,768 × 32 matrix. Sorting orders the rows by a permuted key and then restores their original order. Ordinary least squares (OLS) fits two predictors and an intercept.

<details>
<summary><strong>All 15 workloads at 1, 8 and 32 threads</strong></summary>

Median milliseconds per operation, **Rustata → Rustata/MP**. Ratios in the figures use unrounded medians.

| Workload | 1 thread | 8 threads | 32 threads |
| --- | ---: | ---: | ---: |
| 64 × 64 | 0.0114 → 0.0112 | 0.0112 → 0.0111 | 0.0112 → 0.0110 |
| 128 × 128 | 0.0782 → 0.0769 | 0.0776 → 0.0201 | 0.0789 → 0.0741 |
| 256 × 256 | 0.691 → 0.675 | 0.696 → 0.117 | 0.700 → 0.212 |
| 512 × 512 | 5.833 → 5.791 | 5.996 → 0.890 | 6.000 → 0.851 |
| 2048 × 2048 | 864.94 → 721.44 | 867.04 → 100.68 | 869.13 → 51.79 |
| 4096 × 4096 | 8415.7 → 6303.1 | 8450.8 → 855.28 | 8451.7 → 375.96 |
| 4096 × 256 · 128 terms | 6.049 → 5.948 | 6.275 → 1.033 | 6.241 → 1.235 |
| 256 × 4096 · 128 terms | 9.217 → 7.220 | 9.569 → 1.211 | 9.458 → 1.347 |
| 128 × 128 · 8192 terms | 8.513 → 7.386 | 8.605 → 1.231 | 8.705 → 0.791 |
| Cross-product | 0.778 → 0.774 | 0.777 → 0.779 | 0.774 → 0.776 |
| Prediction | 0.164 → 0.165 | 0.164 → 0.164 | 0.165 → 0.164 |
| Loop · 400 | 1.071 → 1.035 | 1.212 → 0.251 | 1.195 → 1.198 |
| Loop · 800 | 3.950 → 3.717 | 0.789 → 0.783 | 0.558 → 0.547 |
| Sort twice | 7.669 → 7.794 | 3.166 → 3.076 | 6.902 → 6.851 |
| OLS | 1.177 → 1.176 | 0.292 → 0.295 | 0.377 → 0.359 |

</details>

<details>
<summary><strong>Reproduce the 15-workload comparison</strong></summary>

Use the [Python 3 benchmark script](scripts/bench-mp-workloads.py) with the [upstream](https://github.com/AIEconomist/rustata/commit/4ef89a0bec0237a441a62d7527859cd4b2e213e4) and [MP](https://github.com/haphap/rustata-mp/commit/23f244afc8e63753aae08f60438b0b3e46e26f49) release binaries, in that order. It uses the Python standard library and generates synthetic inputs in temporary directories.

```sh
python3 scripts/bench-mp-workloads.py ./upstream/rustata-cli ./target/release/rustata-cli \
  --threads 1 8 32 --pin > timings.csv
```

Use thread counts available on your machine. On Linux, `--pin` selects the first N allowed logical CPUs. Omit it on other systems. We used the same Ryzen 9 7950X and CPU placement as the first chart. MP used its default automatic scheduling.

The 15 workloads, three thread limits and two builds produced **1,290 timings**, including the shared 2048 and 4096 results. We shuffled workload and thread combinations and ran the two builds in random order. The CSV records the repeat count, mean milliseconds per operation and checksum for each fresh process. Setup, warm-up and checksum checks were outside the timer.

</details>

## Run Rustata/MP

Build from this repository with [Rust](https://rustup.rs). Automatic scheduling is on by default.

```sh
git clone https://github.com/haphap/rustata-mp.git
cd rustata-mp
git config core.hooksPath .githooks
cargo build --locked --release --bin rustata-cli
./target/release/rustata-cli run --offline --threads 8 scripts/bench-mp.do
```

Replace `scripts/bench-mp.do` with your own do-file to run an analysis. [Coming from Stata](docs/coming-from-stata.md) covers syntax and compatibility.

### Thread controls

Use **`--threads`** with `run`, `eval` or `serve`. The session limit covers both upstream work and MP optimizations. Individual operations may use fewer workers.

| Option | Behavior |
| --- | --- |
| `--threads 1` | Run serially, with the same aligned storage and floating-point order. |
| `--threads N` | Request a positive number of workers, for example 8, 16 or 32. |
| `--threads auto` or omitted | Use the first valid limit from `RUSTATA_THREADS`, then `RAYON_NUM_THREADS`, then the available logical CPUs. |

```sh
./target/release/rustata-cli run --threads auto analysis.do
./target/release/rustata-cli run --threads 8 analysis.do
```

Within a session, use `set processors` to change the limit and `c(processors)` to read it.

```stata
set processors 8
display c(processors)
set processors 1
```

Older scripts can still set a lower MP-only cap with the deprecated `--mp-threads` or `set mpthreads`. To migrate, remove the old cap and set the desired session limit. An old MP-only cap of 1 left upstream work parallel. Use `--threads 1` for a fully serial session.

<details>
<summary><strong>Scheduling and memory use</strong></summary>

Dense regression products use 64-byte-aligned temporary panels and reuse the same space across row stripes. For a large, full-sample single-threaded fixed-effects fit with conventional errors and packed predictors, MP releases each batch of widened inputs after demeaning. It reloads the original values into the same storage used for the within estimates, preserving rounding and column order.

For large dense real products, workers compute independent blocks of rows. Each dot product uses the upstream SIMD kernel and summation order. Sparse products, missing values and the browser build keep their upstream computation paths. The browser also keeps its original allocation size.

On native builds, `regress`, `xtreg, fe` and `ivregress` can prepare several columns at once for full samples of at least 32,768 rows with plain continuous predictors. It widens complete `byte`, `int`, `long` and `float` columns to doubles using AVX2 on supported x86-64 CPUs and scalar conversion elsewhere. OLS and fixed effects can borrow complete `double` columns. The solvers keep their original summation order.

A session shares up to 1 GiB of empty column buffers across these fits. Each fit rereads the current data. A narrower design releases excess buffers, and a filtered sample or a factor expansion discards incompatible storage. Logit and Probit can also create, reuse and return empty column buffers, even when the session starts with a binary fit. Replacing the dataset or setting the session limit to 1 releases these buffers.

On large dense binary models, the solver transposes small tiles and processes observations in ordered panels shared across independent gradient and information rows. The [scheduler](docs/mp-binary-scheduling.md#what-changed) can use more workers for the gradient and Hessian than for lighter passes over the same rows. Each fit reuses squared column norms and preserves the original summation order. The session limit bounds all stages.

For loops with increasing iteration costs, MP supplements the initial timing with a sample three quarters of the way through the remaining iterations. The session limit also applies to these loops.

</details>

## Numerical checks

**Logit and Probit scheduling.** Across 900 fits on the million-row panel, the three Rust builds agreed bit for bit on every coefficient and covariance entry. Against Stata/SE 14.2 and 17.0, maximum absolute coefficient errors were `5.20e-17` for Logit and `8.67e-18` for Probit. Both passed the `1e-12` scaled tolerance for coefficients and covariance. [Full checks, including mixed-type inputs](docs/mp-binary-scheduling.md#numerical-checks)

**Earlier regression benchmarks.** Rustata/MP matched upstream Rustata bit for bit on all 196,290 entries at 1, 8, 16 and 32 threads and on `auto`. Against each Stata/SE version, **24 of 45 fits** met the `1e-12` scaled tolerance for every coefficient and covariance entry. The largest absolute differences were `3.90e-11` for coefficients and `2.50e-16` for covariance entries. [Checks by model](docs/mp-estimation.md#numerical-checks)

**Matrix and command comparison.** We checked 25,039,883 output values per configuration separately from the timings. Rustata and Rustata/MP matched bit for bit at 1, 8 and 32 threads and in the separate MP `auto` run. Against each Stata/SE version, **15 of 16 workloads matched bit for bit and all 16 passed the tolerance below**. Both new sizes also matched an independent integer calculation in every cell. Only the three OLS coefficients differed. The maximum normalized error was 4.27 × 10⁻¹⁴.

**Additional workloads.** In separate checks of the [15 additional workloads](#15-more-workloads), upstream and MP produced identical output bits at all three thread limits. We checked 23,991,307 values per configuration, including full result matrices, loop totals, sorted IDs and keys, and all three OLS coefficients. Against both Stata 14 and Stata 17, 14 of 15 workloads matched bit for bit. Only the OLS coefficients differed, with a maximum normalized error below 4.28 × 10⁻¹⁴.

**Matrix test suite.** The two MP builds immediately before and after alignment produced **bit-for-bit identical results** across 43 synthetic cases. We compared 5,899,418 output values per configuration at 1, 8 and 32 threads, with the MP option omitted and with explicit `auto`.

| Reference | Bit-for-bit matches | Matches within tolerance |
| --- | ---: | ---: |
| Stata 14 | 43 / 43 | 43 / 43 |
| Stata 17 | 34 / 43 | 42 / 43 |

The tolerance was `abs(x - ref) <= 1e-12 * max(1, abs(ref))`. One cancellation case already differed before alignment. Stata 17 returned −1 in 16,896 cells where Stata 14 and both MP builds returned 0.

## Track upstream

Run `scripts/check-mp-upstream.sh` to fetch `AIEconomist/rustata` into `upstream/master` and preview the merge. Use `--local` for an offline check after fetching. On GitHub, the read-only [upstream check](.github/workflows/mp-upstream.yml) runs daily and on request. Its summary reports incoming commits and possible conflicts. It never merges or pushes.

<details>
<summary><strong>Preview and merge upstream changes</strong></summary>

Review incoming changes on a separate branch. Keep the original upstream commits and use a merge commit to make the next comparison straightforward.

```sh
git switch main
scripts/check-mp-upstream.sh
git switch -c sync/rustata-$(git rev-parse --short upstream/master)
git merge --no-ff upstream/master
cargo test --locked -p rustata-kernel --test adaptive_mata_products
scripts/run-gates.sh
```

If the preview reports conflicts, inspect them on the sync branch and resolve them before testing. Compare the result with `git diff upstream/master...HEAD` before integrating it into `main`. The [upstream contribution guide](CONTRIBUTING.md) covers the clean-room rules.

</details>

## Upstream Rustata

The documentation below describes the upstream project. Its hosted app, installers and benchmarks belong to upstream. Build the source above to run Rustata/MP.

<details>
<summary><strong>Upstream features, downloads, builds and contribution guide</strong></summary>

Rustata runs Stata do-files without Stata. It's a free, open-source engine written in Rust, with a browser version, a desktop app and a command-line program.

It isn't finished. Coverage varies by command and by option, and some do-files stop partway through. The [roadmap](https://rustata.org/roadmap) shows how many real replication workflows run today and what still fails, and the [benchmarks](https://rustata.org/benchmarks) show how results and run times compare with Stata. Compare Rustata's results with Stata's before you rely on them.

## Try it

- **In the browser:** sign in at [rustata.org/play](https://rustata.org/play). The engine runs inside your browser tab, and files you open stay on your computer.
- **On your computer:** get the desktop app for macOS, Windows or Linux from [rustata.org/downloads](https://rustata.org/downloads). It includes the command-line program, which you can also download on its own for a server.
- **From source:** see [Build from source](#build-from-source).

**Used to Stata?** [Coming from Stata](docs/coming-from-stata.md) is one page on what carries over, what's different and what to type instead.

To run a do-file from the command line:

```bash
rustata run analysis.do
```

The Windows installer and the Ubuntu and Debian package set up the `rustata` command. On a Mac, and with the AppImage, open the app and choose **Install Command Line Tool…** from its menu. The command-line download keeps the program in its `bin` folder. If you built it from source, it's called `rustata-cli` instead.

The other commands you're likely to use:

| Command | What it does |
|---|---|
| `eval` | Run one Stata command or a short snippet |
| `validate` | Check a do-file's syntax without running it |
| `inspect` | Scan a project folder for do-files, data and likely problems |
| `serve` | Open the workbench in your browser, on this computer or a remote server (not in the desktop app's copy) |

Run `rustata <command> --help` for the options.

## What it covers

- **Data:** `.dta`, CSV and Excel files, `merge`, `append`, `reshape`, `collapse`, `egen`, labels, missing values and time-series operators
- **Estimation:** linear, fixed-effects, IV, GLM, panel, survival, survey, multilevel and structural equation models, with `predict`, `margins`, `test` and other postestimation commands
- **Programming:** macros, loops, `program`, `syntax`, `tempfile`, `preserve`, community `.ado` files and Mata
- **Tables and graphs:** `esttab`, `outreg2`, `etable`, `putexcel`, `putdocx`, `twoway`, `histogram`, `coefplot` and `binscatter`
- **Community packages:** `reghdfe`, `ivreg2`, `ivreghdfe`, `ppmlhdfe`, `gtools`, `rdrobust` and others in the [package catalog](https://rustata.org/packages)

Being listed here doesn't mean every option works. Unsupported commands and options should stop with an error. If you get a number that differs from Stata's, please [report it](CONTRIBUTING.md#report-a-gap).

## How results are checked

We run the same do-file in Rustata and in StataNow/SE 19.5, then compare the data, stored results and files each one produces. The Stata results are saved in this repository as reference snapshots, so you can run the comparison without a Stata license.

Rustata is a clean-room implementation. Stata's behavior is established by running it, never by reading StataCorp's source. The [contributor guide](CONTRIBUTING.md#the-clean-room-rule) explains what that rules out, and the test harness and pre-push check both enforce parts of it.

Rustata is an independent project. It isn't affiliated with or endorsed by StataCorp. Stata is a registered trademark of StataCorp LLC.

## Usage reports

The desktop app sends usage reports: which Rustata commands ran, whether they worked, how long they took, the rough size of the dataset, errors of the app itself, and the app's version and system, under a random number. They never hold your data, do-files, file names or variable names. To turn them off, open Settings in the app or set `RUSTATA_TELEMETRY=0`. The command-line program sends nothing, and neither does a copy you build yourself.

## Contribute

The best contribution is a short do-file that works in Stata and fails in Rustata. You don't need to know Rust. [Open an issue](https://github.com/AIEconomist/rustata/issues/new) with it. [Report a gap](CONTRIBUTING.md#report-a-gap) says what to include.

Pull requests are welcome when they close an issue you've claimed. Typos, small changes to the docs and tests that show a gap don't need a claim. Start with the issues labeled [`help wanted`](https://github.com/AIEconomist/rustata/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22help%20wanted%22%20no%3Aassignee). You don't need Stata or Linux to send a fix, and coding agents are fine. [CONTRIBUTING.md](CONTRIBUTING.md#whats-in-scope-right-now) says what's in scope and how it works.

Please report security problems [by email](SECURITY.md).

## Ecosystem

Tools that run Rustata, such as Jupyter and Quarto kernels or editor extensions, live in their own repositories, and we list them here. There are none on the list yet. To add yours, [open an issue](https://github.com/AIEconomist/rustata/issues/new) with a link to it.

## Build from source

You need Rust, installed with [rustup](https://rustup.rs). The right version is picked up from `rust-toolchain.toml`.

```bash
cargo build --release --locked -p rustata-cli
target/release/rustata-cli run analysis.do
```

To run the engine's checks, without Stata (they also need Python 3):

```bash
git config core.hooksPath .githooks
.githooks/pre-push
```

### Browser workbench

The workbench needs Node to build. `rustata-cli serve` prints an access token and listens only on your own computer unless you tell it otherwise.

```bash
cd ui && npm ci && npm run build && cd ..
cargo run --release --locked -p rustata-cli -- serve --assets-dir ui/dist --workspace-root .
```

An installed copy finds the workbench files next to the program, in `../share/rustata/ui/`, so it doesn't need `--assets-dir`.

### Desktop app

The desktop app is a separate Cargo project, so building the command-line program never requires Node or a system web view. Build `ui/` first, as above.

On Linux, install the development packages for `webkit2gtk-4.1`, `gtk+-3.0` and `librsvg-2.0`, then run:

```bash
cargo check --locked --manifest-path crates/rustata-app/Cargo.toml
cargo test --locked --manifest-path crates/rustata-app/Cargo.toml
```

The macOS and Windows installers are built on those systems by the [release workflow](.github/workflows/workbench-release.yml).

## Repository layout

| Path | Contents |
|---|---|
| [crates/rustata-kernel](crates/rustata-kernel) | The engine: datasets, commands, estimators, graphs |
| [crates/rustata-mata](crates/rustata-mata) | Mata |
| [crates/rustata-cli](crates/rustata-cli) | The command-line program and the `serve` workbench server |
| [crates/rustata-protocol](crates/rustata-protocol) | Messages between the engine and the workbench |
| [crates/rustata-stata-test](crates/rustata-stata-test) | The tests that compare Rustata with Stata |
| [crates/rustata-app](crates/rustata-app) | The desktop app, built separately |
| [crates/rustata-wasm](crates/rustata-wasm) | The browser engine, built separately |
| [ui](ui) | The workbench interface, shared by the browser and desktop versions |
| [tests/differential/golden](tests/differential/golden) | Saved Stata results used by the offline tests |
| [docs/adr](docs/adr) | Design decisions and the reasons for them |
| [.agents/skills](.agents/skills) | Instructions for coding agents that fix or review something here |

[GLOSSARY.md](GLOSSARY.md) defines the project's terms. Maintainers' release and benchmark checks are in [docs/agents/validation-tiers.md](docs/agents/validation-tiers.md).

</details>

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your choice. The code of others that Rustata builds on keeps its own terms, which every download carries in its `licenses` folder.
