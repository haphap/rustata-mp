# Contributing to Rustata

The most useful thing you can send is a do-file that works in Stata and fails in Rustata, or gives different numbers. You don't need to know Rust to do that. The sections [The clean-room rule](#the-clean-room-rule) and [Report a gap](#report-a-gap) are all you need.

We also take pull requests, as long as they close an issue you've claimed. A fix for a typo, a small change to the docs, or a test that shows a gap doesn't need a claim. [Send a pull request](#send-a-pull-request) explains how it works, and [Fix a gap](#fix-a-gap) goes through the work step by step. That part assumes you know Stata and econometrics, but not Rust.

Coding agents are welcome. Most of Rustata was written with them, and you don't have to say that you used one. You are responsible for what you send: that it follows the clean-room rule, and that it's correct.

## What's in scope right now

Core first, extras later. The aim is that a do-file written for Stata runs here and gives the same results.

| What | Where |
|---|---|
| Stata commands, options and functions that are missing or give a different result | Here |
| Popular community packages, such as `reghdfe` or `ivreg2` | Here |
| Mata | Here |
| Bug fixes in the workbench | Here |
| Building and running on macOS, Windows and Linux | Here |
| Tests on made-up data, and docs | Here |
| Jupyter and Quarto kernels, editor extensions and other tools that run Rustata | In a repository of your own. We list them under [Ecosystem](README.md#ecosystem) in the README. |
| Refactoring, restyling or new dependencies that nobody asked for | Please don't send these |

If you're not sure, ask in an issue before you start.

## The clean-room rule

Rustata reproduces what Stata does. It never copies how StataCorp wrote it. You find out how a command behaves by running it, reading the published manuals, and reading the papers behind the estimator.

This rule is easy to break by accident. Stata installs many of its own commands as readable text files, and a coding agent looking for an answer may open them.

The rule holds for issues and pull requests, and for you and your coding agent. So please don't:

- open, search, quote or translate StataCorp's `.ado`, `.mata` or `.mlib` files
- use `viewsource`, `which` or `set trace on` to see how a command works
- commit or post a Stata `.log` or `.smcl` file, since the header can include your name and serial number
- commit a Stata license file
- commit data or code from someone else's replication package

If you have already read StataCorp's source for a command, please don't write Rustata's version of that command. You can still report the gap and suggest test cases.

Community packages from SSC or GitHub have their own licenses, and some are GPL. Rustata is MIT/Apache-2.0, so don't copy or translate their code either. Run the package in Stata and match the results.

We close a pull request that breaks this rule, even if the files were deleted in a later commit, because they stay in its history.

## Report a gap

[Open an issue](https://github.com/AIEconomist/rustata/issues/new) with a short do-file that anyone can run. Use one issue for each bug, or one for several that clearly share a cause. Make the data inside the do-file, so it doesn't depend on a file only you have:

```stata
clear all
set obs 40
gen byte g = mod(_n, 3)
gen double x = mod(_n * 7, 11) + 0.25
gen double w = 1 + mod(_n, 4)
collapse (p50) x [aw=w], by(g)
list
```

Formulas like these are better than `runiform()`, because everyone gets the same data without worrying about seeds.

Then cut it down. Delete lines until removing one more makes the problem go away. Run what's left in Rustata:

```bash
rustata run repro.do
```

If you built Rustata from source, the program is called `rustata-cli`.

In the issue, include:

1. The do-file.
2. What Stata gives: the return code, and the few numbers that matter. `display %21.0g e(rmse)` shows enough digits to compare. If you don't have Stata, say so and tell us why the result looks wrong. We'll run the do-file in Stata.
3. What Rustata gives for the same lines.
4. Your versions. In Stata, run `display c(stata_version)`. For Rustata, run `rustata --version`. Don't paste the output of `about`, which shows your license details.

Paste the numbers, not the log.

If a whole Stata command is missing, look it up on the [roadmap](https://rustata.org/roadmap) and ask for it in [issue #17](https://github.com/AIEconomist/rustata/issues/17). If a community package is missing, open an issue for it. Either way, tell us what you use it for.

## Send a pull request

1. **Claim an issue.** Pick one labeled [`help wanted`](https://github.com/AIEconomist/rustata/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22help%20wanted%22%20no%3Aassignee) that isn't assigned to anyone, and say in a comment that you'd like to take it. We'll assign it to you. For any other issue, ask there first, because someone may already be working on it. If we hear nothing for 14 days, we may give the issue to someone else.
2. **Fork the repository to your personal account.** GitHub doesn't let us push to a fork that belongs to an organization.
3. **Check your commit email.** `git config user.email` should show an address that is [linked to your GitHub account](https://github.com/settings/emails). The `noreply` address GitHub gives you works too. With any other address, GitHub can't credit you.
4. **Do the work.** [Fix a gap](#fix-a-gap) has the steps. Keep each pull request to one command, or one closely related group of options.
5. **Open the pull request** against `master`. Fill in the template and leave **Allow edits by maintainers** checked.

On GitHub, a guard looks for forbidden files in every commit, and a second check builds your branch and runs tests without Stata. The second one waits until a maintainer starts it. The guard also stays red until a maintainer has approved the commit if you add or change a golden, set a tolerance, edit an existing parity test, remove or skip any other test, or edit the test harness, build files, scripts, workflows or the instructions for agents. That's expected for a golden on Path 2. For anything else on this list, say in the pull request why you need it.

We then check the results against StataNow/SE 19.5. If only details are left, we push them to your branch ourselves instead of asking you for another round.

We squash your pull request into one commit with you as its author, so it counts as your contribution on GitHub. We write the message of that commit, and leave out co-author lines that tools add. If we can't push to your branch, we put the change on `master` in one commit with you as its author, and close the pull request with a link to it.

## Fix a gap

### Two ways to check against Stata

A test compares Rustata with a **golden**, which is a saved copy of what Stata produced. All goldens come from StataNow/SE 19.5 on Linux. You can send a fix without it:

| | You have | What you send |
|---|---|---|
| **Path 1** | macOS, Windows, no Stata, or another version of Stata | The test, listed as waiting for its golden. If you can run Stata anywhere, also the numbers it gave, as `assert!` lines in the test. |
| **Path 2** | Linux, StataNow/SE 19.5 and `bubblewrap` | The test and the golden you recorded |

On Path 1, we record the golden before the change goes in. On Path 2, we record it again and expect no difference. Most steps below are the same for both.

### 1. Set up

Install Rust with [rustup](https://rustup.rs). You also need Python 3 for the checks. Clone your fork, and from inside it run:

```bash
git config core.hooksPath .githooks
cargo build --release --locked -p rustata-cli
```

The first line turns on the checks that run before each push. The second builds the command-line program at `target/release/rustata-cli`. The first build is slow. Later ones only rebuild what changed.

We run the test suite on Linux. On Windows, use WSL. On macOS, leave out the first line for now: some tests still assume Linux and fail there, so the hook would stop every push. [Step 6](#6-run-the-full-check) says what to run instead.

### 2. Write the test before the fix

A test is a short do-file plus a list of what to compare. Rustata runs it and checks the results against the golden.

Add your test to the suite that fits, under `crates/rustata-stata-test/tests/`:

| Suite | What goes there |
|---|---|
| `data_parity` | Data cleaning, `merge`, `reshape`, `egen`, import and export |
| `estimation_parity` | Estimators, standard errors, postestimation |
| `graphics_parity` | Graphs |
| `mata_lang_parity` | Mata, programs, macros and control flow |
| `community_parity` | Community packages |

Each suite is a folder. Put your test in a new `.rs` file there, and add a plain line `mod <name>;` to the folder's `main.rs`. Only these two pass the guard on GitHub without a maintainer's approval: editing an existing parity test file, or a file in `tests/differential/` other than `pending_goldens.txt`, needs one.

Here is a complete test for the example above:

```rust
use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

#[test]
fn collapse_weighted_median_by_group() {
    let script = r#"
clear all
set obs 40
gen byte g = mod(_n, 3)
gen double x = mod(_n * 7, 11) + 0.25
gen double w = 1 + mod(_n, 4)
collapse (p50) x [aw=w], by(g)
* @OBSERVE
"#;
    let case = DiffCase::new("collapse_weighted_median_by_group", script).compare_dataset(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("parity failed: {e:?}"));
}
```

`* @OBSERVE` marks the point where the two programs are compared. The name passed to `DiffCase::new` becomes the golden's file name, so it has to be unique.

`compare_dataset(true)` compares the data in memory. For an estimator, compare the stored results instead:

```rust
let case = DiffCase::new("areg_cluster_example", script)
    .require_scalars(["e(N)", "e(df_r)", "e(r2)", "e(rmse)"])
    .require_matrices(["e(b)", "e(V)"])
    .require_sample(true);
```

With the two functions of `crates/rustata-stata-test/tests/common/`, a test with many scalars can take their names from the do-file: `.require_scalars(counted(167, script_scalars(script)))`, where the number is the exact count of scalars you compare, so that a deleted `scalar` line fails the test instead of dropping a comparison unnoticed.

If the correct behavior is an error, test for the error. Put `capture` in front of the command that fails, right above `* @OBSERVE`, and add `.expected_rc(198)`, for example.

### 3. Say what Stata does

Use the path that fits your computer. Never write or edit a file in `tests/differential/golden/` by hand.

#### Path 1: list the golden as pending

Add the name you passed to `DiffCase::new` to `tests/differential/pending_goldens.txt`, on a line of its own:

```text
collapse_weighted_median_by_group
```

The test now runs without a golden. It prints `PENDING golden:` with the test's name and Rustata's return code, and compares nothing with Stata. It passes even if Rustata stopped with an error, so the test needs checks of its own. Always check the return code: 0, or the error Stata gives. If you can run Stata, on any system and in any version, run the same do-file there and check its numbers too.

For the first median of the example, add `scalar median = x[1]` to the do-file, above `* @OBSERVE`. Then replace the last lines of the test:

```rust
    let case = DiffCase::new("collapse_weighted_median_by_group", script)
        .compare_dataset(true)
        .require_scalars(["scalar(median)"]);
    let seen = run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("parity failed: {e:?}"));
    assert_eq!(seen.observed_rc, 0);
    // <your Stata version>, <your system>: display %21.0g median
    let median = &seen.scalars["scalar(median)"];
    assert!(
        matches!(median, ScalarValue::Float(v) if (v - 6.25).abs() < 1e-8),
        "median is {median}"
    );
```

Add `ScalarValue` to the `use` line at the top. These checks should fail before your fix and pass after it. Keep them: they still hold after the golden is there.

Only assert numbers that come from Stata, a published manual or paper, or a calculation you can show. Never copy them from Rustata's own output. If you have no Stata, leave them out, and write in the pull request that you have no Stata and which numbers we should look at.

We record the golden and take the name off the list before the change goes in. The list is always empty on `master`.

#### Path 2: record the golden

The test harness runs both programs inside a `bubblewrap` sandbox, so you need Linux, StataNow/SE 19.5 and `bubblewrap`. If one of them is missing, use Path 1.

```bash
RUSTATA_STATA_MODE=live RUSTATA_UPDATE_GOLDEN=1 \
  cargo test --locked -p rustata-stata-test --test data_parity collapse_weighted_median_by_group
```

If Stata isn't at `/usr/local/stata19/stata-se` or on your `PATH` as `stata-se`, set `RUSTATA_STATA_BIN` to its full path.

Always put your test's name at the end of that command. Without it, you re-record every golden in the suite.

The golden is saved to `tests/differential/golden/`. It's written even when Rustata gets the answer wrong, so at this point the test should fail, and the message tells you what differs. Commit the golden with your test, and don't put its name on the pending list: a name that is on the list and also has a golden is an error.

### 4. Fix it

Most commands live in `crates/rustata-kernel/src/`. Estimators are in `estimation/`, data commands are in `commands/`, and the code that decides which command to run is in `runtime/mod.rs`. Mata has its own crate, `crates/rustata-mata/`.

Run your test without Stata as often as you like:

```bash
cargo test --locked -p rustata-stata-test --test data_parity collapse_weighted_median_by_group
```

If an option still isn't supported when you finish, Rustata should stop with a clear error. A wrong number is much worse than a missing feature.

### 5. Try to break your own fix

The most common problem we find in review is a fix that works for the example in the issue and nothing else. Before you call it done, try inputs that look different from yours:

- missing values, including `.a` to `.z`
- `if` and `in`, and a sample with no observations
- each weight type the command accepts, and one it doesn't
- factor variables, collinear regressors and groups with one observation
- string variables where numbers are expected
- the option combined with the command's other common options

Add a test for anything that turned up a difference, in the same way as the first one. On Path 1 without Stata, add a test for each case you aren't sure about, and we'll see what Stata does.

Don't loosen a tolerance to make a test pass. The defaults are `1e-8` absolute and `1e-7` relative. If a result can't match that closely, for example because an optimizer stops at a slightly different point, set a wider tolerance on that one test and explain why in a comment next to it.

### 6. Run the full check

```bash
.githooks/pre-push
```

This checks for forbidden files, formatting and compiler warnings, then runs every test offline. It works the same on both paths and has to finish with no failures. Don't skip it with `--no-verify`.

If you only changed docs, you don't have to run anything yourself: the checks on your pull request are enough.

On macOS, run these before each push instead, with your own suite and test name:

```bash
scripts/pre-push-guard.sh
cargo fmt --all -- --check
cargo test --locked -p rustata-stata-test --test data_parity collapse_weighted_median_by_group
```

The checks on your pull request run on Linux and cover the rest. Say in the pull request that you work on macOS.

If you changed `ui/`, also run `npm ci`, `npm run build` and `npx vitest run` in that folder. The hook doesn't cover it.

## Using a coding agent

Coding agents work well on this project because Stata gives a clear right answer to check against. The risk is that your machine has Stata installed, so the agent can reach files it must not read.

This repository has two skills for coding agents. They are plain text files, so they work with any agent:

- [`rustata-contribute`](.agents/skills/rustata-contribute/SKILL.md) goes from claiming an issue to an open pull request.
- [`rustata-review`](.agents/skills/rustata-review/SKILL.md) reviews a finished change.

Some agents find them on their own. To be safe, paste this at the start of the session, along with the issue or your do-file:

```text
You are fixing a gap in Rustata, a Stata-compatible engine written in Rust.
Read AGENTS.md, CONTRIBUTING.md and .agents/skills/rustata-contribute/SKILL.md
first, and follow the steps in the skill.

Clean-room rule: learn how Stata behaves only by running do-files, or from
published manuals and papers. Never open, search, list or quote anything in the
Stata installation folder or in any StataCorp .ado, .mata or .mlib file. Never
use viewsource, which or set trace. Never read or commit Stata .log or .smcl
files. Don't look for StataCorp source online. Don't copy or translate code from
community packages.

Never edit a golden by hand, loosen a tolerance, or delete or skip a test to get
a pass. Tell me about anything you could not check against Stata.
```

**Which model.** Use the strongest coding model you have, with its reasoning setting turned up. Current Claude Opus and GPT models are both good choices. Small, fast models tend to produce fixes that only handle the example.

**Get a second review.** Before you open the pull request, have a different model review the change, or at least a new session that hasn't seen the first one's reasoning. Start it in the same folder with this request:

```text
Read .agents/skills/rustata-review/SKILL.md and review the changes on this
branch against master. Don't change any code.
```

If you have Stata, run the do-files it gives you in both programs. Reviewers can be wrong too, and Stata settles it.

You should be able to say what changed and how you know it's right.

## License

Rustata is licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at the user's choice. By contributing, with a pull request or with a do-file in an issue that we turn into a test, you agree that your contribution is licensed the same way and that you have the right to submit it. There is nothing else to sign.
