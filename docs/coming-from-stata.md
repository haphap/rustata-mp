# Coming from Stata

Your do-files should run as they are. This page lists the habits that carry over, the few that don't, and what to type instead. It describes version 0.2.0-beta.11 and later.

## What works as you're used to

| In Stata | In Rustata |
|---|---|
| `do analysis.do` | The same. In a terminal: `rustata run analysis.do` |
| `version 17`, `set more off`, `set matsize`, `set maxvar`, `set scheme` | Leave them in your do-file. |
| `set seed 12345` | Gives the same random numbers as Stata. |
| `reghdfe`, `ivreg2`, `ivreghdfe`, `ppmlhdfe`, `estout`, `coefplot`, `outreg2`, `rdrobust`, `gtools` | Built in, with nothing to install. In the desktop app and on the command line, a line like `ssc install reghdfe` does no harm. |
| `ssc install winsor2` | Installs the package, in the desktop app and on the command line. The [package catalog](https://rustata.org/packages) lists what we've tried. |
| `browse`, `edit`, `doedit` | Show the data or open the do-file. `browse price if year > 2000` goes to the first match, with the whole dataset around it. The data can't be edited by hand: use `replace`. On the command line these print a note and the do-file goes on. |
| Ctrl+D (⇧⌘D on a Mac) | Runs the selected lines, or the whole do-file if nothing is selected. Ctrl+Enter (⌘Enter) runs one command and moves to the next. |

## What's different, and what to do

Rustata contains nothing of StataCorp's: no code, help files or datasets. It also won't let a do-file you got from someone else start other programs unless you run it from a terminal.

| In Stata | In Rustata | Do this instead |
|---|---|---|
| `sysuse auto` | Stata's example datasets aren't included. From 0.2.0-beta.12 on, `sysuse dir` lists your own `.dta` files in the current folder and on the ado path. | In Stata, run `sysuse auto` and `save auto.dta`, then `use auto.dta` in Rustata. Without Stata, start from a tutorial in the [browser version](https://rustata.org/play). |
| `webuse nhanes2`, `use "https://…"` | Doesn't open data from the web yet. | Download the file, then `use` it. |
| `help regress` | From 0.2.0-beta.12 on, it says whether Rustata has the command and gives the link to Stata's help online. For a community package you installed, `help` shows the package's own help file. In 0.2.0-beta.11, `help` stops with r(199). | For syntax and options, read [Stata's help online](https://www.stata.com/help.cgi?contents). |
| `shell`, `!`, `winexec` | `shell` and `!` work only with `rustata run`. The app and the browser refuse them. | Use `mkdir`, `copy`, `erase` and `cd`, or run the do-file from a terminal. |
| `python:` | There's no Python inside. | In a terminal run, use `shell python3 script.py` and pass the data as a CSV file. |
| Packages with a `.plugin` or `.mlib` file | Compiled files aren't loaded. | Check the [package catalog](https://rustata.org/packages): the common ones are built in. |
| Packages you installed in Stata | Rustata keeps its own folder, so it can't change Stata's. | `adopath + "/Users/ann/ado/plus"`, with your own folder. |
| `profile.do` | Doesn't run when Rustata starts. | Put `do "~/profile.do"` at the top of your do-file. |
| `cd "C:\paper"` in the browser version | A browser tab can't see your folders. | Choose **Import**, add your files and use their names alone. Or use the [desktop app](https://rustata.org/downloads). |
| `glm` with an outcome of about 1e12 or more, such as GDP in dollars. Stata 19.5 can report standard errors that are too small, or 0. | The standard errors are right: the same as with the outcome in millions. | Nothing. To compare with Stata, give the outcome in millions in both. |
| `inlist()` with more than 9 texts or 249 numbers to compare with. Stata stops with r(130). | Longer lists work. | Nothing. If the do-file must also run in Stata, split the list with `\|`: `keep if (inlist(state, "CA", "NY") \| inlist(state, "TX", "WA"))`. |

## If a line stops your do-file

Rustata should stop with an error rather than give you a wrong number. Send us [the shortest do-file that shows it](../CONTRIBUTING.md#report-a-gap), without your data. That's how we decide what to fix next.
