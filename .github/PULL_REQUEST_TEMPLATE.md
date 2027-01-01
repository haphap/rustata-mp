<!--
CONTRIBUTING.md explains all of this: https://github.com/AIEconomist/rustata/blob/HEAD/CONTRIBUTING.md#send-a-pull-request
Before you open the pull request:
- Open it from a fork on your personal account, and leave "Allow edits by maintainers" checked, so that we can push small fixes to your branch.
- Use a commit email that is linked to your GitHub account. Otherwise GitHub can't credit you.
-->

Closes #

<!-- No issue needed for a typo, a small change to the docs or a test that shows a gap. Then delete the line above. -->

## What changed

<!-- Two or three sentences: what was wrong, and what Rustata does now. -->

## How it was checked

<!--
- Path 1 (golden is pending) or Path 2 (golden recorded from StataNow/SE 19.5 on Linux), or "no engine change".
- The Stata version you compared with, or "no Stata".
- Anything you couldn't check, and why any golden, tolerance, build file, script or workflow changed.
-->

## Before we can merge

All three are required.

- [ ] **Clean room.** Neither I nor my coding agent opened, searched or copied StataCorp's `.ado`, `.mata` or `.mlib` files, used `viewsource`, `which` or `set trace on`, or copied or translated the code of a community package. There is no Stata log, license file or data from someone else's replication package in any commit.
- [ ] **License.** I have the right to submit this, and I license it under MIT OR Apache-2.0, like the rest of Rustata.
- [ ] **Checks.** I ran what [step 6](https://github.com/AIEconomist/rustata/blob/HEAD/CONTRIBUTING.md#6-run-the-full-check) asks for this change, on my last commit, and it passed. For a change to the engine, "How it was checked" names my path and my Stata version. No golden was edited by hand.
