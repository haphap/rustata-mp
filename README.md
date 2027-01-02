# Rustata/MP

Rustata/MP accelerates regressions, matrix products and loops in Stata do-files while preserving [Rustata](https://github.com/AIEconomist/rustata)'s floating-point evaluation order.

[Build and run](#run-rustatamp) · [Thread controls](#thread-controls) · [All timings](docs/mp-performance.md) · [Numerical checks](#numerical-checks) · [Upstream updates](#track-upstream)

## Performance

**Stata/SE 14.2 and 17.0** ran on one CPU. **Upstream Rustata** used **Default** (no thread flag) and **Rustata/MP** used **Auto** (`--threads auto`) on a Ryzen 9 7950X with 32 logical CPUs. Each chart shows median times in milliseconds. Expand the tables to compare thread limits.

<a name="regression-benchmarks"></a>
<a name="logit-and-probit"></a>
<a name="earlier-four-way-measurements"></a>
<a name="what-changed-in-ols"></a>

### Regressions

**OLS (1 million rows, 100 predictors)** · 32.79× vs. Stata/SE 17 · **1.68× vs. Rustata**

<picture>
  <source media="(max-width: 680px)" srcset="docs/images/mp-performance-regressions-mobile.svg">
  <img src="docs/images/mp-performance-regressions.svg" width="880" alt="Regressions. OLS (1 million rows, 100 predictors) took 3,849.00 ms in Stata/SE 14.2, 3,205.00 ms in Stata/SE 17, 163.78 ms in upstream Rustata and 97.74 ms in Rustata/MP. Rustata used Default and Rustata/MP used Auto.">
</picture>

<details>
<summary><strong>Upstream Rustata vs. Rustata/MP · 1, 8, 16, 32 threads and Default / Auto (ms)</strong></summary>

| Workload | Engine | 1 | 8 | 16 | 32 | Default / Auto |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| OLS | Rustata | 666.61 | 369.99 | 337.03 | 170.39 | 163.78 |
|  | Rustata/MP | 645.29 | 131.54 | 98.08 | 98.31 | 97.74 |
| Clustered OLS | Rustata | 849.09 | 416.30 | 377.01 | 344.74 | 341.97 |
|  | Rustata/MP | 817.34 | 178.06 | 175.93 | 147.42 | 146.73 |
| Fixed effects | Rustata | 1,409.83 | 643.09 | 601.23 | 438.90 | 435.52 |
|  | Rustata/MP | 1,243.19 | 376.84 | 335.40 | 320.52 | 322.17 |
| 2SLS | Rustata | 1,725.43 | 1,517.63 | 1,498.71 | 1,498.22 | 1,498.82 |
|  | Rustata/MP | 1,714.26 | 727.90 | 721.66 | 687.11 | 698.34 |
| Logit | Rustata | 5,879.09 | 1,330.64 | 1,370.13 | 1,468.69 | 1,492.95 |
|  | Rustata/MP | 5,266.91 | 942.27 | 779.59 | 751.00 | 752.30 |
| Probit | Rustata | 5,838.36 | 1,332.83 | 1,376.97 | 1,458.77 | 1,464.20 |
|  | Rustata/MP | 5,312.25 | 947.00 | 843.98 | 753.40 | 760.09 |
| Logit + Probit | Rustata | 11,634.65 | 2,451.26 | 2,379.06 | 2,775.65 | 2,738.06 |
|  | Rustata/MP | 10,389.87 | 1,872.91 | 1,543.91 | 1,473.98 | 1,490.02 |
| Six models | Rustata | 16,433.64 | 5,175.68 | 5,080.82 | 5,210.73 | 5,230.96 |
|  | Rustata/MP | 14,745.75 | 3,285.22 | 2,953.93 | 2,727.86 | 2,728.31 |

</details>

<details>
<summary><strong>OLS scaling · 13 combinations of sample size and predictor count</strong></summary>

<picture>
  <source media="(max-width: 680px)" srcset="docs/images/mp-performance-ols-mobile.svg">
  <img src="docs/images/mp-performance-ols.svg" width="880" alt="OLS median times for 13 combinations of rows and predictors. Stata/SE 14.2 and 17 ran on one CPU. Rustata used Default and Rustata/MP used Auto.">
</picture>

| Rows × predictors | Engine | 1 | 8 | 16 | 32 | Default / Auto |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 65,536 × 2 | Rustata | 0.166 | 0.0877 | 0.0913 | 0.0924 | 0.0925 |
|  | Rustata/MP | 0.166 | 0.0836 | 0.0842 | 0.0822 | 0.0840 |
| 65,536 × 8 | Rustata | 0.660 | 0.230 | 0.235 | 0.239 | 0.240 |
|  | Rustata/MP | 0.667 | 0.228 | 0.229 | 0.226 | 0.232 |
| 65,536 × 10 | Rustata | 1.35 | 0.894 | 0.979 | 1.00 | 0.909 |
|  | Rustata/MP | 1.38 | 0.365 | 0.368 | 0.406 | 0.376 |
| 65,536 × 32 | Rustata | 2.60 | 0.775 | 0.787 | 0.794 | 0.788 |
|  | Rustata/MP | 2.60 | 0.773 | 0.776 | 0.778 | 0.780 |
| 262,147 × 2 | Rustata | 0.601 | 0.193 | 0.206 | 0.272 | 0.270 |
|  | Rustata/MP | 0.601 | 0.195 | 0.195 | 0.196 | 0.193 |
| 262,147 × 8 | Rustata | 2.56 | 0.468 | 0.450 | 0.481 | 0.486 |
|  | Rustata/MP | 2.55 | 0.479 | 0.459 | 0.426 | 0.449 |
| 262,147 × 10 | Rustata | 5.52 | 2.35 | 3.21 | 5.30 | 5.36 |
|  | Rustata/MP | 5.69 | 0.850 | 1.52 | 1.44 | 1.48 |
| 262,147 × 32 | Rustata | 27.03 | 6.08 | 4.95 | 5.14 | 5.21 |
|  | Rustata/MP | 26.61 | 5.94 | 4.73 | 4.78 | 4.90 |
| 1,000,000 × 2 | Rustata | 2.32 | 0.683 | 0.619 | 0.671 | 0.657 |
|  | Rustata/MP | 2.33 | 0.679 | 0.624 | 0.590 | 0.610 |
| 1,000,000 × 8 | Rustata | 9.96 | 2.47 | 1.66 | 1.84 | 1.84 |
|  | Rustata/MP | 9.92 | 2.48 | 1.68 | 1.69 | 1.68 |
| 1,000,000 × 10 | Rustata | 23.16 | 9.76 | 15.64 | 16.63 | 16.67 |
|  | Rustata/MP | 23.63 | 6.51 | 5.52 | 5.58 | 5.57 |
| 1,000,000 × 32 | Rustata | 103.20 | 21.91 | 17.38 | 20.00 | 19.87 |
|  | Rustata/MP | 101.49 | 21.40 | 17.26 | 17.13 | 17.16 |
| 1,000,000 × 100 | Rustata | 666.61 | 369.99 | 337.03 | 170.39 | 163.78 |
|  | Rustata/MP | 645.29 | 131.54 | 98.08 | 98.31 | 97.74 |

[All four OLS timing series](docs/mp-performance.md#ols)

</details>

[All four engines and thread settings](docs/mp-performance.md#regressions)

<a name="mata-matrix-multiplication-benchmarks"></a>
<a name="stata-14-and-17-on-one-core"></a>
<a name="stata-14-and-17-vs-rustatamp-auto"></a>
<a name="stata-14-and-17-vs-rustata-and-rustatamp"></a>
<a name="15-more-workloads"></a>
<a name="square-matrices"></a>
<a name="matrix-shapes"></a>

### Matrix products

**4,096 × 4,096 product** · 4.70× vs. Stata/SE 17 · **22.32× vs. Rustata**

<picture>
  <source media="(max-width: 680px)" srcset="docs/images/mp-performance-matrix-products-mobile.svg">
  <img src="docs/images/mp-performance-matrix-products.svg" width="880" alt="Matrix products. 4,096 × 4,096 product took 23,586.00 ms in Stata/SE 14.2, 1,783.00 ms in Stata/SE 17, 8,464.79 ms in upstream Rustata and 379.24 ms in Rustata/MP. Rustata used Default and Rustata/MP used Auto.">
</picture>

<details>
<summary><strong>Upstream Rustata vs. Rustata/MP · 1, 8, 16, 32 threads and Default / Auto (ms)</strong></summary>

| Workload | Engine | 1 | 8 | 16 | 32 | Default / Auto |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 64 × 64 | Rustata | 0.0116 | 0.0121 | 0.0119 | 0.0116 | 0.0122 |
|  | Rustata/MP | 0.0109 | 0.0112 | 0.0113 | 0.0110 | 0.0111 |
| 128 × 128 | Rustata | 0.0784 | 0.0787 | 0.0814 | 0.0803 | 0.0919 |
|  | Rustata/MP | 0.0752 | 0.0192 | 0.0438 | 0.0719 | 0.0726 |
| 256 × 256 | Rustata | 0.695 | 0.722 | 0.713 | 0.715 | 0.856 |
|  | Rustata/MP | 0.681 | 0.112 | 0.151 | 0.204 | 0.202 |
| 512 × 512 | Rustata | 6.93 | 6.95 | 7.14 | 7.16 | 8.45 |
|  | Rustata/MP | 5.90 | 0.869 | 0.718 | 0.813 | 0.811 |
| 1,024 × 1,024 | Rustata | 62.37 | 62.48 | 63.37 | 62.23 | 72.63 |
|  | Rustata/MP | 51.79 | 7.84 | 5.15 | 5.70 | 5.79 |
| 2,048 × 2,048 | Rustata | 874.14 | 882.16 | 872.70 | 869.72 | 867.60 |
|  | Rustata/MP | 742.27 | 107.59 | 56.89 | 51.00 | 52.56 |
| 4,096 × 4,096 | Rustata | 8,443.84 | 8,470.29 | 8,439.06 | 8,472.17 | 8,464.79 |
|  | Rustata/MP | 6,333.11 | 839.66 | 464.86 | 385.22 | 379.24 |
| 4,096 × 256 · k=128 | Rustata | 6.25 | 6.32 | 6.23 | 6.29 | 7.07 |
|  | Rustata/MP | 5.94 | 0.971 | 1.10 | 1.14 | 1.13 |
| 256 × 4,096 · k=128 | Rustata | 7.24 | 7.35 | 7.52 | 7.51 | 7.87 |
|  | Rustata/MP | 7.09 | 1.14 | 1.20 | 1.28 | 1.19 |
| 128 × 128 · k=8,192 | Rustata | 5.21 | 5.18 | 5.24 | 5.23 | 5.57 |
|  | Rustata/MP | 5.24 | 1.21 | 0.786 | 0.809 | 0.774 |

</details>

[All four engines and thread settings](docs/mp-performance.md#matrix-products)

<a name="loops-and-data-commands"></a>

### Commands

**Loop (12,800 iterations)** · 975.16× vs. Stata/SE 17 · **2.69× vs. Rustata**

<picture>
  <source media="(max-width: 680px)" srcset="docs/images/mp-performance-commands-mobile.svg">
  <img src="docs/images/mp-performance-commands.svg" width="880" alt="Commands. The 12,800-iteration loop took 4,452.00 ms in Stata/SE 14.2, 4,271.00 ms in Stata/SE 17, 11.79 ms in upstream Rustata and 4.38 ms in Rustata/MP. Rustata used Default and Rustata/MP used Auto.">
</picture>

<details>
<summary><strong>Upstream Rustata vs. Rustata/MP · 1, 8, 16, 32 threads and Default / Auto (ms)</strong></summary>

| Workload | Engine | 1 | 8 | 16 | 32 | Default / Auto |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Loop · 400 | Rustata | 0.373 | 0.503 | 0.501 | 0.507 | 0.505 |
|  | Rustata/MP | 0.302 | 0.314 | 0.312 | 0.314 | 0.315 |
| Loop · 800 | Rustata | 1.01 | 1.29 | 1.29 | 1.30 | 1.30 |
|  | Rustata/MP | 0.694 | 0.717 | 0.714 | 0.718 | 0.715 |
| Loop · 1,600 | Rustata | 3.17 | 3.72 | 3.74 | 3.74 | 3.72 |
|  | Rustata/MP | 1.76 | 0.402 | 0.375 | 0.366 | 0.375 |
| Loop · 3,200 | Rustata | 10.83 | 2.33 | 1.64 | 1.48 | 1.46 |
|  | Rustata/MP | 5.05 | 0.971 | 0.792 | 0.679 | 0.723 |
| Loop · 6,400 | Rustata | 39.02 | 6.96 | 4.52 | 3.86 | 3.85 |
|  | Rustata/MP | 16.00 | 2.95 | 2.09 | 1.59 | 1.56 |
| Loop · 9,600 | Rustata | 84.50 | 14.29 | 8.73 | 7.32 | 7.28 |
|  | Rustata/MP | 33.03 | 5.27 | 3.66 | 2.89 | 2.91 |
| Loop · 12,800 | Rustata | 147.30 | 23.54 | 14.35 | 11.63 | 11.79 |
|  | Rustata/MP | 56.18 | 8.51 | 5.70 | 4.35 | 4.38 |
| Sort twice | Rustata | 7.04 | 3.28 | 5.67 | 7.28 | 7.48 |
|  | Rustata/MP | 7.38 | 3.41 | 4.88 | 7.55 | 7.30 |
| Cross-product | Rustata | 0.846 | 0.877 | 0.852 | 0.875 | 0.951 |
|  | Rustata/MP | 0.798 | 0.795 | 0.805 | 0.803 | 0.803 |
| Prediction | Rustata | 0.161 | 0.163 | 0.165 | 0.165 | 0.168 |
|  | Rustata/MP | 0.160 | 0.166 | 0.166 | 0.163 | 0.165 |
| OLS · 2 predictors | Rustata | 0.601 | 0.193 | 0.206 | 0.272 | 0.270 |
|  | Rustata/MP | 0.601 | 0.195 | 0.195 | 0.196 | 0.193 |

</details>

[All four engines and thread settings](docs/mp-performance.md#commands)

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

Use **`--threads`** with `run`, `eval` or `serve`. The session limit covers both upstream work and MP optimizations. Plain OLS can use fewer workers based on the number of rows and predictors.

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

[Scheduling, memory and legacy settings](docs/mp-performance.md#scheduling)

## Numerical checks

Across 13 OLS designs and five thread settings, Rustata and Rustata/MP returned bit-identical coefficients and covariance matrices. Against Stata/SE 14.2 and 17.0, maximum scaled error was `2.72e-12` for OLS and below `1e-12` for Logit and Probit.

[Accuracy and peak memory](docs/mp-binary-scheduling.md) · [Matrix and command checks](docs/mp-performance.md#checks) · [45 regression cases](docs/mp-estimation.md#workload-grid)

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
