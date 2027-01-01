# Review profile

For anyone who reviews a change, person or agent. Paths under "Where" start at the repository root.

## Standards

- [AGENTS.md](../../AGENTS.md): architecture, the clean-room rule, pushing.
- [CONTRIBUTING.md](../../CONTRIBUTING.md): how a test is written, tolerances, and "Try to break your own fix".
- [GLOSSARY.md](../../GLOSSARY.md) for the project's terms, and [docs/adr](../adr/) for numeric, threading and desktop decisions.

## Already checked

`.githooks/pre-push` runs the clean-room guard, format, clippy with warnings denied, every workspace test offline, and a WASM compile where that target is installed. It runs only in a clone where `git config core.hooksPath` prints `.githooks`. The guard runs on every push; the other gates are not repeated when the same inputs passed them on this clone in the last 7 days (`scripts/pre-push-receipt.sh`).

A pull request from a fork is also checked on GitHub: the guard inspects every commit, and a second check, which a maintainer has to start, builds the branch and runs tests offline. That check can cover less than the hook, so read what it ran. Changes pushed by maintainers are not tested on GitHub, and there the hook is the only gate.

A test marked `// Good test, <date>: ...` has stopped a real mistake; the comment says which one. Treat a change that deletes or loosens such a test as a finding unless the same mistake still fails another test. List them with `git grep 'Good test, '`.

The hook does not cover:

- `ui/` and `crates/rustata-app`. `scripts/verify-workbench-release.sh` tests both.
- A case listed in `tests/differential/pending_goldens.txt`. It runs in Rustata and is compared with nothing, and it passes even if Rustata stopped with an error. Only the `assert!` lines in the test check it. Ask where each asserted number comes from: Rustata's own output doesn't count.
- Whatever a golden case does not name. A case compares only its required scalars and matrices, and the sample, dataset, output files or printed text it asks for. Few compare printed text.
- More than one thread. Goldens run on one.

## Proving a finding offline

A new golden needs live Stata, so do not start there. Build once, then write a do-file with made-up data and `assert` lines:

```bash
export CARGO_BUILD_JOBS=8 CARGO_INCREMENTAL=0
cargo build --locked --bin rustata-cli
RUSTATA_STATE_ROOT=/tmp/review-state target/debug/rustata-cli run --offline --threads 1 repro.do
```

A false `assert` prints r(9) and exits 1. A run takes well under a second. With those settings a first build takes about five minutes and 2 GB.

The expected value must come from one of these, never from memory:

1. **A recorded golden.** `tests/differential/golden/<case_id>.json` holds results only. Search the tests for the `case_id` to find its do-file.
2. **Two forms Stata treats as one**: a short and a full option name, `by g:` and `if g == 2`, a fit and its replay, the same rows in another order.
3. **The build before the change**, for anything the change should not alter. Build it in a second worktree and run the same do-file on both. This is how a fit that silently became OLS was caught.
4. **The published manual or paper** behind the command.
5. **One run of live Stata**, when the first four do not settle it and the machine has Stata. Without Linux and `bubblewrap`, run the do-file in Stata yourself and compare the numbers. With them, in a scratch copy, add a small case on made-up data and run only that case with `RUSTATA_STATA_MODE=live`. It compares Rustata with Stata directly and writes no golden. Report the numbers, never the log.

With none of them, call the finding unproven and give the do-file that live Stata would settle.

To run an existing case, pin the binary you just built. Without the pin, every run builds the command line again:

```bash
RUSTATA_CLI_BIN="$PWD/target/debug/rustata-cli" \
  cargo test --locked -p rustata-stata-test --test wave2f_ts_factor_postest_parity m12_1
```

Rebuild the binary after any source change. "Prove it" below gives the `--test` target and filter to put in this command.

## Risk areas

"Could" marks a bug caught before merge. The others were on `master` or in a beta when found.

### Real data unlike the test data

- Where: `crates/rustata-kernel/src/commands/xi.rs`, `commands/panel.rs`, `estimation/xtreg.rs`, `estimation/fvcmd.rs`, `dataset/dta_io.rs` in the same crate
- Must stay true: a paper's do-file that ran before still runs, with data that carries old settings, dropped variables, stale notes or non-English names.
- Has gone wrong: `xtreg, fe` failed on two papers whose `xtset` time variable had been dropped. Repeated `xi:` left 100 extra variables in another paper's data, right after a change to how it reads old names. `fvexpand` crashed on any accented variable name.
- Prove it: `wave2f_ts_factor_postest_parity m12_1`, `wave2d_syntax_parser_parity m17_1`.

### Options and syntax read differently from Stata

- Where: `crates/rustata-kernel/src/runtime/`, `src/stata_parser/`, and the option parser inside each command
- Must stay true: every valid spelling, abbreviation, order and repetition Stata accepts gives the same result, and what it refuses stays refused. When both engines reject malformed input and only the return code differs, report as P3 unless a supported workflow or Dev paper branches on that code.
- Has gone wrong: this is among the most repeated review findings. `[w=x]` could be read as the wrong kind of weight by four commands. Replays of `margins` could refuse short option names, and shortened weight types could fail inside programs.
- Prove it: `wave2d_syntax_parser_parity m19`. Commands have their own abbreviation helpers, so test the command itself. Block headers are read in two places, `runtime/control_flow.rs` and `runtime/mata_runtime.rs`.

### What a command leaves behind

- Where: `crates/rustata-kernel/src/estimation/postest.rs`, `result.rs`, `predict.rs`, `margins.rs`, `estimates.rs`; `src/runtime/control_flow.rs`
- Must stay true: `r()`, `e()`, `_rc`, matrix names and helper variables match Stata after success, after failure and after a replay, and every reader of a changed result still works.
- Has gone wrong: posting more in `r(table)` could print parameters twice in `putdocx`. `predict` after `ereturn repost` could silently use the wrong equation. A failing by-group could leave the wrong `r()`.
- Prove it: `data_parity repost_postestimation`. Search for other readers of the result, then run one of them.

### Tables and files a do-file writes

- Where: `crates/rustata-kernel/src/estimation/outreg.rs`, `estout.rs`, `esttab_tex.rs`; `src/commands/graphics/export.rs`, `src/commands/data_glue/`, `src/commands/io.rs`
- Must stay true: the table shows the numbers and labels Stata's would, and a refused command leaves the existing file as it was.
- Has gone wrong: `collect export` could overwrite a `.md` file nobody named, and `esttab` could empty its output file before rejecting an option.
- Prove it: `wave2j_table_export_parity m16_name_lists`, `data_parity crater_m3b_r8`. For files, write one first, run the bad command under `capture`, then `type` it.

### Factor levels, bases and omitted terms

- Where: `crates/rustata-kernel/src/estimation/factor.rs`, `fvcmd.rs`, `estimability.rs`, `iv.rs`
- Must stay true: the same terms are kept, omitted and used as base as in Stata, in the same column order and names.
- Has gone wrong: `ivreg2` used an omitted `o.u` as an instrument, and `testparm` tested two restrictions instead of one. A listed or omitted level could change the base of the whole factor.
- Prove it: `wave2f_ts_factor_postest_parity m13_listed`. Vary interactions, `ib#.`, `o.`, a regressor listed twice, and time-series operators.

### Empty, tiny and awkward samples

- Where: `crates/rustata-kernel/src/estimation/sample.rs`, `statsby.rs`, `ml_common.rs`, `mixed_effects.rs`; `src/commands/stats.rs`, `src/runtime/mod.rs`
- Must stay true: empty groups, one observation, all-missing values, zero weights, perfect fits and badly scaled data end in Stata's result or return code, never a crash or a made-up number.
- Has gone wrong: `lincom` crashed on missing degrees of freedom, and `xtreg, fe` was wrong for regressors shifted by 1e8. A mixed model whose outer level came out empty could crash.
- Prove it: `wave2d_syntax_parser_parity by_return_values`, `estimation_parity heavy_m2_error_and_edge` (over a minute).

### A faster path that gives another answer

- Where: `crates/rustata-mata/src/`, `crates/rustata-kernel/src/parallel.rs`, `src/runtime/stmt_cache.rs`, `src/estimation/gram.rs`, `crates/rustata-wasm/vendor/fixreg-core/`
- Must stay true: a speed change alters no result beyond what the [Mata](../adr/2026-12-12-mata-numerical-parity-contract.md) and [threading](../adr/2026-12-13-multicore-determinism-and-mp-scaling.md) decisions allow, including for missing values, overflow and cancelled runs.
- Has gone wrong: a shortcut in instrumental-variable fits could turn a missing result into a number after overflow. `sum()` could carry totals over from an earlier statement. A batched Mata loop could hang.
- Prove it: print results with `%21x` at `--threads 1` and `--threads 4`, or from binaries built before and after the change. Then `cargo test --locked -p rustata-kernel --test kernel_regressions mp_scaling`.

### The boundary around a user's files

- Where: `ui/src/lib/telemetry.ts`, `ui/src/state/store.ts`, `crates/rustata-app/src/telemetry.rs`; `crates/rustata-kernel/src/session/workspace.rs`, `crates/rustata-protocol/src/files.rs`, `crates/rustata-cli/src/commands/serve.rs`
- Must stay true: no file name, path, variable name or data value leaves in a report, and a `serve` or browser session reaches only its own folder and files the user opened. The desktop app reaches every file its user can, like `rustata run`, but never an installed Stata, and `shell` stays off in it.
- Has gone wrong: betas up to `v0.2.0-beta.4` sent error messages with file paths such as `data/smith.dta`, and variable names as if they were commands. A signed-out browser session kept receiving output.
- Prove it: `cargo test --locked -p rustata-protocol --test security_regressions --test file_access`. For reports, start from `ui/src/lib/telemetry.test.ts` and the tests inside `crates/rustata-app/src/telemetry.rs`.

## Hard to undo

- **A clean-room leak that was pushed.** It stays in Git history. The guard catches file headers, install paths and pinned payloads. It cannot see code or comments derived from StataCorp or community source, so look for behaviour explained without a run, manual or paper.
- **A look at the sealed papers, or a published salt.** We tune Rustata on some published papers (the Dev papers) and keep the others, the Hold-Out, sealed for one blind test. A secret salt decides which is which. The blind test cannot be made blind again.
- **A shipped beta.** Installed desktop apps keep their bugs until the user updates.

## Severity and rounds

- **Block (P0/P1):** reproducible silent wrong numbers, wrong models, wrong samples, materially wrong stored state or output files, uncontrolled hangs or crashes, data loss, clean-room violations, and realistic supported inputs that worked at the base and now fail.
- **Every P0/P1 must include:** a minimal reproducer, observed `stata-se` / base / `HEAD` results, the affected observable, realistic user impact (who would write this: a Dev paper, documented example, or ordinary data), and classification as *introduced*, *pre-existing*, or *caused by a prior fix*. Group variants by root cause.
- **Do not block (P2/P3 follow-up):**
  - Both engines reject malformed input with different return codes, unless a supported workflow depends on that code.
  - Pre-existing gaps that already existed at the base (open an issue instead of blocking the change).
  - A clear refusal (`r(198)` / `r(199)`) for a newly unsupported or exotic construction that preserves existing supported behavior and leaves data and files intact.
- **Round discipline (3-round cap):**
  - **R1:** full review of the change.
  - **R2:** verify R1 fixes and neighboring invariants.
  - **R3:** delta and unresolved blockers only.
  - **After R3 (no R4+ patch loops):** any remaining blocker triggers scope reduction, fail-closed refusal (`r(198)`/`r(199)`), rollback of the risky extension, or a question to a maintainer. P1s recurring in the same function across two rounds mean refuse, revert, or redesign — never another ad-hoc patch. Never silently approve known corruption.
- **While a review is open:** do not fix P2/P3 findings unless they share the exact same root-cause fix and add no behavioral scope; open issues for them instead. Do not add ad-hoc text scanners to emulate Stata on malformed inputs.

## Do not flag

Report as a follow-up, never as blocking: a difference that needs malformed syntax or a mix of options/values no paper would use, such as a bandwidth of `1e8`, malformed `addstat()` literals, or double-crossed conflicting factor bases. If this change introduced silent acceptance with a wrong number on such an input, the required fix is to refuse the input cleanly (`r(198)` / `r(199)`), not to emulate Stata's quirks on garbage — and adding a clean refusal closes the finding without opening new syntax scope.

- The layout of results on screen or in a session log: spacing, line breaks, column widths. The paper tests skip logs too (`crater/runner.rs`). Numbers, labels, row order and text a do-file formats itself with `display` must match, and so must every file a command writes, such as an `esttab` or `outreg2` table.
- An unsupported option that stops with a clear error, usually r(199). That is the intended result; a wrong number is the bug.
- Stata behaviour that looks wrong but has a golden or a pinned value. For example, `regress` clears `e()` on r(2000) and keeps it on r(2001).
- `sysuse auto` failing with r(601): Rustata does not ship StataCorp's data.
- Two deliberate differences: temporary names skip names the data already uses (`w2_harness_self_tests.rs`), and `fracreg` with two offsets applies each to its own part (`fracreg.rs`).
- **Approved numerical improvements over Stata.** The default stays strict parity with Stata: semantics, degrees of freedom, tie-breaking, missing values, base levels, error codes. Do not flag a divergence that a maintainer has approved explicitly and where all four hold: (1) the model and the estimand are the same; (2) Stata fails or gives a demonstrably wrong number because of floating-point overflow or cancellation, shown by an analytic or shift-invariance identity; (3) well-conditioned inputs still match Stata in a golden recorded from live Stata; (4) a separate invariance or analytic test pins the improved result. An improvement that nobody approved is a finding.
- Last-digit differences between native, WASM and thread counts within the [numeric policy](../adr/2026-12-13-cross-target-numeric-policy.md).
- Plain sequential sums in Mata that look slow. The order is part of the contract.

## Limits for a reviewer

- Work offline, on made-up data, live Stata included. Without `--offline`, `ssc install` downloads.
- Never open StataCorp files, raw Stata logs or other people's replication files, and never use `which`, `viewsource` or `set trace` to explain a difference.
- Never read or print the split salt, Hold-Out papers, or the caches under `~/.cache/rustata-*`.
- Never set `RUSTATA_UPDATE_GOLDEN`, edit a golden or widen a tolerance to make a point.
- Run one test target with a filter, never the whole workspace.
