# Working on Rustata

Rustata runs Stata do-files. Read [CONTRIBUTING.md](CONTRIBUTING.md) before you change anything: it explains how to write a test, record what Stata does and check a fix. [GLOSSARY.md](GLOSSARY.md) defines the project's terms.

## Rustata/MP performance changes

- Preserve upstream precision and floating-point evaluation order, including the order of each reduction. Do not trade accuracy for speed with narrower types, approximate arithmetic, reassociation or a different summation tree. Keep any path that cannot preserve results disabled by default.
- Prefer parallel work on independent outputs, exact SIMD operations, better memory layout and cache locality, and bounded scratch-buffer reuse. Refresh data on every fit. Preserve missing values, sample selection and column order.
- Keep MP changes localized so upstream updates stay easy to merge. Use the session limit (`--threads` or `set processors`) for both upstream and MP work. Preserve the legacy MP-only cap for existing scripts. Test it separately from the public thread settings.
- Compare the previous and candidate release builds on identical inputs at 1, 8, 16 and 32 threads and in a separate `auto` run. For automatic runs, pass `--threads auto` to MP and omit the option on upstream or older builds that only accept numbers. Clear thread overrides and record the detected limit. Report the revisions, hardware, run counts and any unavailable configurations.
- Require bit-for-bit agreement before and after optimization and across thread settings on the same platform. For regressions check the sample, coefficients and full covariance matrix. Investigate any mismatch before enabling the optimization.
- Validate against Stata/SE 14.2 and 17.0 on the same synthetic inputs. Distinguish exact agreement between Rust builds from differences against Stata. State the tolerances, largest errors and any checks that could not be run.

## The clean-room rule

This rule has no exceptions. Never read, trace, quote or commit:

- StataCorp's `.ado`, `.mata` or `.mlib` files, or anything else from a Stata installation
- the output of `viewsource`, `which` or `set trace on`
- raw Stata `.log` or `.smcl` files, or a Stata license
- data or code from someone else's replication package

Learn how Stata behaves only by running do-files on made-up data, or from published manuals and papers. Don't copy or translate the code of community packages.

## Skills

Two skills for any coding agent, as plain text files. Read the file and follow it, even if your tool doesn't list it:

- [.agents/skills/rustata-contribute/SKILL.md](.agents/skills/rustata-contribute/SKILL.md): to fix an issue from a fork and open a pull request.
- [.agents/skills/rustata-review/SKILL.md](.agents/skills/rustata-review/SKILL.md): to review a finished change, in a new session or with another model.

## Layout

- The root Cargo workspace is pure Rust: `rustata-kernel`, `rustata-mata`, `rustata-protocol`, `rustata-cli`, `rustata-stata-test` and `rustata-test-features`. It never needs Python, Node or a system web view, neither to build nor to run.
- `ui/` is the workbench, in React and TypeScript. `ui/dist/` is not in git and is never built into the command-line program.
- `crates/rustata-app` (desktop, Tauri) and `crates/rustata-wasm` (browser) are outside the workspace, each with its own `Cargo.lock`.
- [docs/adr](docs/adr) holds the decisions behind this, and the rules for numbers and threads.

## Checks

- Once per clone: `git config core.hooksPath .githooks`. The hook then runs the full offline check before each push. Never skip it with `--no-verify`. On macOS, the hook can't pass yet: see [CONTRIBUTING.md](CONTRIBUTING.md#6-run-the-full-check) for what to run instead.
- While you work, run one suite with a filter, such as `cargo test --locked -p rustata-stata-test --test data_parity my_case`.
- `scripts/run-gates.sh tests` runs every offline test, several programs at a time.
- On Linux with Stata and `bubblewrap`, `RUSTATA_STATA_MODE=live` runs a test in both programs. Without them, list a new test in `tests/differential/pending_goldens.txt` ([Path 1](CONTRIBUTING.md#path-1-list-the-golden-as-pending)).
- The hook doesn't cover `ui/` and the desktop app. For `ui/`, run `npm ci`, `npm run build` and `npx vitest run` there. For the app, build `ui/` first, then run `cargo test --locked --manifest-path crates/rustata-app/Cargo.toml`.
- [docs/agents/validation-tiers.md](docs/agents/validation-tiers.md) has the slower checks for speed changes and releases.
- Build in this checkout's own `target/`. A target folder shared by two checkouts can test old code.
- Before you review a change, read [docs/agents/review.md](docs/agents/review.md).

## Changes

- A wrong number is much worse than a missing feature. An option that isn't supported stops with a clear error.
- Never edit a golden by hand, loosen a tolerance, or remove or skip a test to get a pass.
- Say what you couldn't check against Stata.
- Don't commit plans or notes. Decisions that should last go to `docs/adr/`.
