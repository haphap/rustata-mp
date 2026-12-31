# Rustata/MP

Rustata/MP is an independent build of [Rustata](https://github.com/AIEconomist/rustata) focused on CPU multithreading. It follows the upstream `master` branch for language support, estimators and fixes. The MP changes are confined to parallel execution and its tests.

## Run Rustata/MP

```sh
git config core.hooksPath .githooks
cargo build --locked --release --bin rustata-cli
./target/release/rustata-cli run analysis.do
```

### Choose how many workers Rustata/MP can use

Use `--mp-threads` with `run`, `eval` or `serve`. The same setting is available in the workbench command window and do-files as `set mpthreads`.

| Value | Behavior |
| --- | --- |
| `1` | Use upstream matrix multiplication and loop scheduling. Existing upstream parallel operations remain enabled. |
| `auto` (default) | Let Rustata/MP decide when to split work across the available session workers. |
| `N` | Allow at most N workers for extra Rustata/MP work, bounded by the current session processor count. Small jobs can still run serially. |

For example, keep the upstream session at eight processors in all three runs.

```sh
./target/release/rustata-cli run --threads 8 --mp-threads 1 analysis.do
./target/release/rustata-cli run --threads 8 --mp-threads auto analysis.do
./target/release/rustata-cli run --threads 8 --mp-threads 3 analysis.do
```

```stata
set processors 8
set mpthreads 3
display c(processors)          // current session limit
display c(mpthreads_setting)   // requested MP setting, "auto" or a number as text
display c(mpthreads)           // effective MP limit
set mpthreads 1
set mpthreads auto
```

The upstream `--threads` option sets the initial session limit. A later `set processors` can raise or lower it. The MP limit follows that change while retaining the requested value. For a fully serial comparison, use `set processors 1`. Keep `set mpthreads` and the two MP queries in Rustata/MP scripts only.

Large dense real Mata products such as `C = A * B` split into independent row blocks. Each dot product keeps the upstream SIMD kernel and summation order. Sparse products, missing values and the browser build keep their upstream paths. For loops whose iterations become more expensive, Rustata/MP combines the initial timing with a sample three quarters of the way through the remaining work. Only loops added by this estimate use the MP limit. Loops already eligible for upstream parallelism keep the session limit.

Native dense Mata real matrices with at least 512 elements start on a 64-byte boundary when space permits. The buffer reserves up to seven extra doubles per matrix and keeps rows contiguous. Each row starts on a cache line only when its width is a multiple of eight doubles. This layout applies at every thread setting, including `--mp-threads 1`. The browser build keeps the original allocation size.

## Track upstream

Run `scripts/check-mp-upstream.sh` to fetch `AIEconomist/rustata` into `upstream/master` and preview the merge. Use `--local` for an offline check after fetching. On GitHub, the read-only [upstream check](.github/workflows/mp-upstream.yml) runs daily and on request. Its summary reports incoming commits and possible conflicts. It never merges or pushes.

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

## Upstream Rustata

The documentation below describes the upstream project. Its hosted app, installers and benchmarks belong to upstream. Build the source above to run Rustata/MP.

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

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your choice. The code of others that Rustata builds on keeps its own terms, which every download carries in its `licenses` folder.
