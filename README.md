# Rustata/MP

Rustata/MP runs Stata do-files and uses multiple CPU cores for dense Mata matrix products and selected loops. It tracks the `master` branch of [Rustata](https://github.com/AIEconomist/rustata).

[Build and run](#run-rustatamp) · [Thread controls](#thread-controls) · [Numerical checks](#numerical-checks) · [Track upstream](#track-upstream)

## Mata matrix multiplication benchmarks

With 8 threads, Rustata/MP multiplied two 1024 × 1024 real matrices **8.43× as fast** as upstream Rustata. The time per product fell from **62.32 ms to 7.40 ms**.

<picture>
  <source media="(max-width: 600px)" srcset="docs/images/mata-product-mobile.svg">
  <img src="docs/images/mata-product.svg" width="880" alt="Time per 1024 × 1024 matrix product, Rustata vs Rustata/MP. One thread, 62.34 vs 51.64 ms (1.21×). Eight threads, 62.32 vs 7.40 ms (8.43×). 32 threads, 62.18 vs 5.25 ms (11.83×).">
</picture>

AMD Ryzen 9 7950X · Linux x86-64 · Release builds · Median of 15 runs per setting

Each pair uses the same thread limit. All bars share one scale. We timed `C = A * B` with both inputs in memory. Other commands and matrix sizes can scale differently.

<details>
<summary><strong>Compare all four builds and reproduce the chart</strong></summary>

Times are milliseconds per product with `--mp-threads` omitted. The paired bars follow the [Rustata homepage](https://rustata.org/) layout and compare the first and last rows below. Speedup uses the unrounded medians.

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
<summary><strong>Why did omitting <code>--mp-threads auto</code> change the timing?</strong></summary>

Both forms select the same scheduling policy. In earlier builds the command line could change where the allocator placed the right-hand matrix. When a row spans a whole number of cache lines, the same starting offset repeats on every row.

A separate eight-thread experiment measured the effect on a 1024 × 1024 product.

| Matrix storage | Option omitted | Explicit `auto` |
| --- | ---: | ---: |
| Before alignment | 8.80 ms | 7.46 ms |
| 64-byte alignment | 7.40 ms | 7.43 ms |

A longer follow-up with 48 balanced groups and 32 timed products per run measured a **0.33%** difference (95% bootstrap interval −0.40% to +0.83%).

On native builds, dense real matrices with at least 512 elements reserve up to seven extra doubles to align the first element to 64 bytes when space permits. Rows remain contiguous. Widths of 1023 and 1025 doubles saw little benefit. Constructing the inputs alone took about 3–5% longer. Including construction and one 1024 × 1024 product, the eight-thread default went from 15.12 to 13.85 ms.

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

**`--threads` sets the session limit.** Use `--threads 1` or `set processors 1` for a single-threaded run.

**`--mp-threads` limits only the extra parallel work in Rustata/MP.** The times below use the aligned build, the same 1024 × 1024 product and an eight-thread session.

| MP setting | What it does | Time |
| --- | --- | ---: |
| Omitted | Select `auto` | 7.40 ms |
| `auto` | Choose how to split the work within the session limit | 7.49 ms |
| `3` | Use at most three workers for extra MP work | 18.21 ms |
| `1` | Keep upstream scheduling and aligned storage | 52.30 ms |

You can set any positive worker count. If you change `set processors`, the effective MP limit stays at or below the new session limit. Upstream parallel operations keep their usual behavior.

<details>
<summary><strong>Command-line and do-file examples</strong></summary>

Use `--mp-threads` with `run`, `eval` or `serve`.

```sh
./target/release/rustata-cli run --threads 8 --mp-threads 3 analysis.do
```

In a Rustata/MP do-file or the workbench command window, change the limit during the session.

```stata
set processors 8
set mpthreads 3
display c(processors)          // session limit
display c(mpthreads_setting)   // requested MP setting
display c(mpthreads)           // effective MP limit
set mpthreads auto
```

For large dense real products, workers compute independent blocks of rows. Each dot product uses the upstream SIMD kernel and summation order. Sparse products, missing values and the browser build keep their upstream computation paths. The browser also keeps its original allocation size.

For loops with increasing iteration costs, MP supplements the initial timing with a sample three quarters of the way through the remaining iterations. The MP limit applies only to loops newly selected by this estimate.

</details>

## Numerical checks

The two MP builds immediately before and after alignment produced **bit-for-bit identical results** across 43 synthetic cases. We compared 5,899,418 output values per configuration at 1, 8 and 32 threads, with the MP option omitted and with explicit `auto`.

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

We don't take pull requests from outside the project. Fixes are written here and checked against Stata before they go in. [CONTRIBUTING.md](CONTRIBUTING.md#fix-a-gap) shows how that works, also if you want to change your own copy.

Please report security problems [by email](SECURITY.md).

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

[GLOSSARY.md](GLOSSARY.md) defines the project's terms. Maintainers' release and benchmark checks are in [docs/agents/validation-tiers.md](docs/agents/validation-tiers.md).

</details>

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your choice. The code of others that Rustata builds on keeps its own terms, which every download carries in its `licenses` folder.
