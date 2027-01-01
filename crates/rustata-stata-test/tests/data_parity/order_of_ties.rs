//! The order of rows with equal sort keys.
//!
//! Stata's `sort` shuffles the rows with random numbers of its own before it sorts them, so which
//! of two equal rows comes first follows from `set sortseed`, and in a fresh session from the
//! start value 1001. Many other commands sort inside and take numbers from the same stream; what
//! they take decides the order of ties in the next `sort`. The goldens hold the order of all rows
//! and the state of the stream, both from Stata/SE 19.5.

use std::fmt::Write as _;

use crate::data_glue_fn_parity::{data_case, run, scalar_case};

/// 240 rows, 24 panels of 10 rows, in the order of a random variable.
const PANEL: &str = "clear
set seed 5
set obs 240
gen id = ceil(_n / 10)
gen t = mod(_n - 1, 10) + 1
gen st = ceil(id / 4)
gen r = mod(id, 5)
gen s = \"g\" + string(st)
gen x = rnormal()
gen z = rnormal() + x
gen y = x + rnormal()
gen c = floor(6 * runiform())
gen m = cond(runiform() < .3, ., cond(runiform() < .2, .a, c))
gen u = runiform()
gen d = u > .5
";

/// The number behind the next `sort`, as scalar `name`.
fn state(name: &str) -> String {
    format!(
        "scalar {name} = real(substr(\"`c(sortseed)'\", 1, strpos(\"`c(sortseed)'\", \"X\") - 1))\n"
    )
}

/// Runs each of the `commands` on the panel sorted by `order` and compares its return code and
/// what it leaves of the stream.
#[track_caller]
fn compare_streams(case_id: &str, order: &str, commands: &[&str]) {
    let mut script = format!("{PANEL}quietly xtset id t\n{order}\nquietly save panel, replace\n");
    for (i, command) in commands.iter().enumerate() {
        let _ = write!(
            script,
            "use panel, clear\nset seed 5\nset sortseed 777\ncapture quietly {command}\nscalar code{i} = _rc\n{}",
            state(&format!("state{i}"))
        );
    }
    run(&scalar_case(case_id, 2 * commands.len(), &script));
}

#[test]
fn a_fresh_session_orders_ties_like_stata() {
    let script = format!(
        "{PANEL}{}sort c
gen a1 = _n
sort st c
gen a2 = _n
sort s
gen a3 = _n
sort m d
gen a4 = _n
bysort r (d): gen a5 = _n
sort c, stable
gen a6 = _n
sort d in 20/200
gen a7 = _n
sort id t
sort id
gen a8 = _n
{}sort c
keep id t a?
",
        state("before"),
        state("after")
    );
    run(&data_case("ties_fresh_session", 2, &script));
}

#[test]
fn gsort_orders_ties_like_stata() {
    let script = format!(
        "{PANEL}set sortseed 42
gsort -c
gen a1 = _n
gsort st -c
gen a2 = _n
gsort -s d
gen a3 = _n
gsort -m, mfirst
gen a4 = _n
gsort +r -m +d
gen a5 = _n
gsort c, generate(number)
gsort -d, generate(falling)
keep id t a? number falling
{}",
        state("after")
    );
    run(&data_case("ties_gsort", 1, &script));
}

#[test]
fn small_and_large_groups_keep_the_steps_of_the_sort() {
    let mut script = String::from("clear\nset sortseed 9\n");
    // Below 8 rows Stata inserts, above it splits; all rows equal, two values, few values.
    for (i, rows) in [2, 3, 7, 8, 9, 40, 1000, 20_000].into_iter().enumerate() {
        let _ = write!(
            script,
            "clear
quietly set obs {rows}
gen long row = _n
gen k = mod(_n * 7919, 5)
gen w = mod(_n * 104729, 3)
sort k
quietly gen double h = _n * mod(row, 1009)
quietly summarize h
scalar one{i} = r(sum)
sort w k
quietly replace h = _n * mod(row, 1009)
quietly summarize h
scalar two{i} = r(sum)
{}",
            state(&format!("state{i}"))
        );
    }
    run(&scalar_case("ties_sizes", 24, &script));
}

#[test]
fn set_sortseed_accepts_what_stata_accepts() {
    let mut script = String::from("clear\nset obs 12\ngen row = _n\n");
    let seeds = [
        "0",
        "1",
        "1001",
        "0012",
        "1e3",
        "12.9",
        "2147483647",
        "2147483648",
        "-1",
        "abc",
        "12XZA",
    ];
    for (i, seed) in seeds.iter().enumerate() {
        let _ = write!(
            script,
            "set sortseed 5\ncapture set sortseed {seed}\nscalar code{i} = _rc\n{}",
            state(&format!("state{i}"))
        );
    }
    // The code that `c(sortseed)` shows can be given back.
    script += "set sortseed 31
gen one = 1
gen k = mod(row, 2)
local code `c(sortseed)'
sort k
gen first = _n
sort row
set sortseed `code'
sort k
gen second = _n
";
    script += &state("last");
    run(&data_case("ties_sortseed", 23, &script));
}

#[test]
fn commands_on_data_leave_the_stream_of_stata() {
    compare_streams(
        "ties_after_data_commands",
        "sort u",
        &[
            "xtset id t",
            "xtset id",
            "tsset id t",
            "xtset, clear",
            "isid id t",
            "isid id t, sort",
            "duplicates report id",
            "duplicates report id if d",
            "duplicates tag id, gen(q)",
            "duplicates tag, gen(q)",
            "duplicates drop id c, force",
            "duplicates list id t",
            "encode s, gen(q)",
            "separate y, by(d)",
            "xtile q = y, nquantiles(4)",
            "xtile q = y if d, nquantiles(4)",
            "centile y, centile(10 50)",
            "cumul y, gen(q)",
            "cumul y, by(st) gen(q)",
            "summarize y, detail",
            "summarize y z, detail",
            "tabstat y, by(st) statistics(mean p50)",
            "_pctile y, nquantiles(5)",
            "collapse (mean) y, by(st)",
            "contract st c",
            "reshape wide x z y c m u d, i(id st r s) j(t)",
            "fillin id c",
            "sample 50",
            "bsample",
            "expand 2",
            "levelsof c",
            "tabulate c d",
            "xi i.c",
            "statsby, by(st) clear: regress y x",
            "stset t, id(id) failure(d)",
            "ipolate y t, gen(q) by(id)",
            "tsfill",
            "joinby id using panel",
            "append using panel",
            "merge 1:1 id t using panel",
            "merge 1:1 id t using panel, keep(master match)",
            "merge 1:1 id t using panel, keep(match) nogenerate",
        ],
    );
}

#[test]
fn egen_leaves_the_stream_of_stata() {
    compare_streams(
        "ties_after_egen",
        "sort u",
        &[
            "egen q = mean(y)",
            "egen q = mean(y), by(id)",
            "bysort id: egen q = mean(y)",
            "egen q = total(y) if d, by(st)",
            "egen q = rank(y)",
            "egen q = rank(y), by(st)",
            "egen q = rank(y) if d, by(st)",
            "egen q = median(y)",
            "egen q = median(y), by(st)",
            "egen q = median(y) if d, by(st)",
            "egen q = median(y) in 5/200, by(st)",
            "egen q = pctile(y), p(25) by(st)",
            "egen q = group(id c)",
            "egen q = group(id c) if d",
            "egen q = tag(id c)",
            "egen q = tag(id m) if d",
            "egen q = tag(id m), missing",
            "egen q = mode(c), by(id)",
            "egen q = mode(c), by(id) minmode",
            "egen q = mode(c), by(id) nummode(1)",
            "egen q = mode(c) if d, by(id) maxmode",
            "egen q = seq(), from(1) to(5)",
            "egen q = seq(), by(id)",
            "egen q = count(m), by(c)",
            "egen q = cut(y), group(4)",
            "egen q = rowmean(x y z)",
            "egen q = sd(y), by(id t)",
        ],
    );
}

#[test]
fn estimation_leaves_the_stream_of_stata() {
    compare_streams(
        "ties_after_estimation",
        "sort u",
        &[
            "regress y x",
            "regress y x, vce(cluster id)",
            "regress y x if d, vce(cluster st)",
            "areg y x, absorb(id)",
            "areg y x, absorb(id) vce(cluster st)",
            "logit d x",
            "logit d x, vce(cluster st)",
            "poisson c x, vce(cluster id)",
            "nbreg c x",
            "qreg y x",
            "ivregress 2sls y (x = z)",
            "ivregress 2sls y (x = z), vce(cluster id)",
            "xtreg y x, fe",
            "xtreg y x, re",
            "xtreg y x, be",
            "xtlogit d x, fe",
            "clogit d x, group(st)",
            "mean y",
            "mean y, over(d)",
            "mean y, vce(cluster id)",
            "mean y, over(d) vce(cluster id)",
            "mean y, over(st) vce(cluster id)",
            "regress y x, vce(jackknife, cluster(st))",
            "bootstrap r(mean), reps(5): summarize y",
            "bootstrap _b, reps(4) strata(st): regress y x",
            "ranksum y, by(d)",
            "signrank y = x",
            "kwallis y, by(c)",
            "ksmirnov y, by(d)",
            "spearman y x z",
            "ttest y, by(d)",
            "margins, dydx(*) noesample",
        ],
    );
}

/// Loops and `by:` run some commands on a way of their own, and prefixes have options in front of
/// the colon.
#[test]
fn estimation_in_loops_and_behind_prefixes_leaves_the_stream_of_stata() {
    compare_streams(
        "ties_after_prefixes",
        "sort u\nsvyset st [pw=u]",
        &[
            "forvalues i = 1/3 {\nregress y x, vce(cluster st)\n}",
            "foreach v in x z {\nregress y `v' if d, vce(cluster id)\n}",
            "bysort st: regress y x, vce(cluster id)",
            "bysort d: regress y x z, vce(cluster st)",
            "bysort d: logit r x if r < 2, vce(cluster st)",
            "svy: regress y x",
            "svy, subpop(d): regress y x",
            "svy, subpop(d): mean y",
            "svy, subpop(d): logit d x",
            "jackknife, cluster(st): regress y x",
            "bootstrap, reps(5) saving(draws, replace): regress y x",
            "bootstrap, reps(5) bca: regress y x",
            "{\nxtset id\nbootstrap, reps(5) cluster(st) nodots: regress y x, vce(cluster st)\n}",
            "{\nxtset id\nbootstrap, reps(5) cluster(id) idcluster(copy) strata(st): regress y x\n}",
            "xtreg y x, be vce(bootstrap, reps(4))",
            "bootstrap, reps(4): regress m x",
            "{\nxtset id\nbootstrap, reps(4) cluster(st) strata(d) idcluster(copy): regress m x\n}",
            "{\nxtset id\nregress m x, vce(bootstrap, reps(4) cluster(st))\n}",
            "xtreg y x if u > .3, fe vce(bootstrap, reps(4))",
            "xtreg m x, re vce(bootstrap, reps(4))",
            "jackknife, nodots: regress y x",
            "jackknife: regress y x if u > .3",
            "jackknife, cluster(st): regress m x",
            "simulate b=_b[x], reps(3) nodots: regress y x",
            "bootstrap mean=r(mean), reps(6) bca nodots: summarize y",
            "gmm (y - {xb: x} - {b0}), instruments(z) vce(cluster r)",
            "xtreg y x, fe i(id)",
            "xtreg y x, be i(id)",
            "tobi y x, ll(0)",
            "xttobit y x, ll(-1)",
            "xtdesc",
            "graph pie u, over(r) by(c) nodraw",
            "graph pie u, over(st) by(id) nodraw",
            "centile y if 0",
            "duplicates tag if 0, gen(q)",
        ],
    );
}

/// At its end a `sortpreserve` program puts the rows back. That is a sort where it added or dropped
/// rows or changed a key, and rows that it added have an order of their own.
#[test]
fn sortpreserve_programs_put_the_rows_back_like_stata() {
    let bodies = [
        "sort u",
        "expand 2",
        "expand 3 if u < .7",
        "expand k + 1\nsort u",
        "local n = _N + 25\nset obs `n'\nreplace k = 1 if missing(k)\nsort u",
        "drop in 1/9",
        "expand 4\ndrop if mod(_n, 7) == 3",
        "replace k = 3 - k",
        "replace k = k + 10",
        "sort u\ndrop k",
    ];
    let mut script = String::from("clear all\n");
    for (i, body) in bodies.iter().enumerate() {
        let _ = write!(
            script,
            "program define p{i}, sortpreserve\n{body}\ngen long row = _n\nend\n"
        );
    }
    let orders = ["", "sort k", "sort k u", "sort u"];
    let cases = (0..bodies.len()).flat_map(|i| orders.iter().map(move |order| (i, order)));
    for (case, (i, order)) in cases.enumerate() {
        // `order` holds the place of each row in one number.
        let _ = write!(
            script,
            "clear\nset seed 9\nset obs 60\ngen byte k = mod(_n * 7, 4)\ngen double u = runiform()\n{order}\n\
             set sortseed 777\nquietly p{i}\ngen double w = mod(_n * row, 1009) * _n\nquietly summarize w\n\
             scalar order{case} = r(sum)\n{}",
            state(&format!("state{case}"))
        );
    }
    let count = 2 * bodies.len() * orders.len();
    run(&scalar_case("ties_sortpreserve", count, &script));
}

/// What a `sortpreserve` program preserved and did not restore is back before its rows are put back.
#[test]
fn programs_that_end_with_an_open_preserve_leave_the_rows_of_stata() {
    let bodies = [
        "preserve\ndrop in 1/4",
        "sort u\npreserve\ndrop in 1/4",
        "preserve\nsort u\ndrop in 1/4",
        "marksample touse\npreserve\nkeep if `touse' & _n > 3\nsummarize u",
        "tempvar a\ngen `a' = _n\npreserve\ntempvar b c d\ngen `b'x = 1\ndrop in 5/9",
        "preserve\ndrop in 1/4\nrestore, preserve\ndrop in 2/3",
        "preserve\ndrop in 1/4\nrestore, not",
        "preserve\ncollapse (mean) u, by(k)",
        "preserve\nreplace k = mod(k, 2)",
        "replace k = mod(k, 2)\npreserve\ndrop in 1/4",
        "expand 2 in 1/5\npreserve\ndrop in 1/4",
        "sort u\npreserve\ndrop k",
        "gsort -k\npreserve\nkeep if k == 1",
        "preserve\ndrop in 1/4\nerror 459",
        "preserve\ndrop in 1/4\ninner",
    ];
    let mut script = String::from(
        "clear all\nprogram define inner, sortpreserve\nsort u\npreserve\ndrop in 1/9\nend\n",
    );
    for (i, body) in bodies.iter().enumerate() {
        let _ = write!(
            script,
            "program define p{i}, sortpreserve\nsyntax [varlist]\n{body}\nend\n"
        );
    }
    let orders = ["", "sort k", "sort u"];
    let cases = (0..bodies.len()).flat_map(|i| orders.iter().map(move |order| (i, order)));
    for (case, (i, order)) in cases.enumerate() {
        let _ = write!(
            script,
            "clear\nset seed 9\nset obs 60\ngen byte k = mod(_n * 7, 4)\ngen double u = runiform()\n\
             gen long row = _n\n{order}\nset sortseed 777\ncapture quietly p{i}\n\
             scalar order{case} = 10000 * c(k)\ngen double w = mod(_n * row, 1009) * _n\n\
             quietly summarize w\nscalar order{case} = order{case} + r(sum)\n{}",
            state(&format!("state{case}"))
        );
    }
    let count = 2 * bodies.len() * orders.len();
    run(&scalar_case("ties_open_preserve", count, &script));
}

/// `_n` and `_N` in the argument of `egen` count the rows of a group in the order that the sort by
/// the groups gives them.
#[test]
fn egen_numbers_the_rows_of_a_group_like_stata() {
    let terms = [
        "max(id * (_n == _N)), by(r)",
        "total(row * (_n == 1)), by(r)",
        "total(row * (_n == 1)) if u > .3, by(r)",
        "total(row * (_n == 2)), by(r st)",
        "sd(row * (_n < 4)), by(st)",
        "median(row * (_n < 4)), by(st)",
        "total(row[_n - 1] * _n), by(r)",
        "total(row * (_n == 1)) if _n <= 20, by(s)",
        "count(row) if _n < 4, by(r)",
    ];
    let mut script = format!("{PANEL}gen row = _n\nsort u\nquietly save numbered, replace\n");
    for (i, term) in terms.iter().enumerate() {
        for (k, order) in ["", "sort r", "bysort"].into_iter().enumerate() {
            let command = match (order, term.split_once(", by(")) {
                ("bysort", Some((term, by))) => {
                    format!(
                        "bysort {}: egen double q = {term}",
                        by.trim_end_matches(')')
                    )
                }
                _ => format!("{order}\negen double q = {term}"),
            };
            let _ = write!(
                script,
                "use numbered, clear\nset sortseed 777\n{command}\n\
                 gen double w = q * mod(row, 101)\nquietly summarize w\n\
                 scalar sum{i}_{k} = r(sum)\n{}",
                state(&format!("state{i}_{k}"))
            );
        }
    }
    let count = 2 * 3 * terms.len();
    run(&scalar_case("ties_egen_rows", count, &script));
}

/// Panels in a random order, rows out of the sample, strata that are missing there, and names of
/// options in the arguments of others.
#[test]
fn bootstraps_of_panels_leave_the_stream_of_stata() {
    compare_streams(
        "ties_after_panel_bootstraps",
        "gen s2 = mod(id, 2) if m < .\nsort u",
        &[
            "xtreg m x, fe vce(bootstrap, reps(4) strata(s2))",
            "xtreg m x, re vce(bootstrap, reps(4) strata(s2))",
            "xtreg m x, mle",
            "xtreg m x, mle vce(bootstrap, reps(4))",
            "xtreg y x if u > .3, re vce(bootstrap, reps(4))",
            "xtreg y x if u > .3, be vce(bootstrap, reps(4))",
            "xtlogit d x, re vce(bootstrap, reps(4))",
            "xtreg y x if 0, fe vce(bootstrap, reps(4))",
            "xtreg y x, fe vce(bootstrap, reps(4) reject(1))",
            "xtreg y x, fe vce(bootstrap, reps(4) size(-5))",
            "{\nxtset id\nxtreg m x, be\n}",
            "{\nxtset id\nsort id\nxtreg m x, be\n}",
            "{\nxtset id\ngmm (y - {xb: x} - {b0}), instruments(z) vce(cluster r)\n}",
            "{\nxtset id\ngmm (y - {xb: x} - {b0}), instruments(z)\n}",
            "bootstrap a=(1) b=r(sd), reps(5) bca: summarize y",
            "bootstrap, reps(5) nodots title(my trace): regress y x",
            "bootstrap, reps(5) dots(0): regress y x",
            "nbreg c x, vce(bootstrap, reps(5) nodots)",
            "jackknife, nodots: nbreg c x if id < 4",
            "tob y x, ll(.5)",
            "clog d x, group(st)",
        ],
    );
}

/// `vce(bootstrap)` leaves the rows of most commands for panels in the order of panels and times,
/// and says so when all of them are in the sample.
#[test]
fn bootstraps_of_panels_leave_the_rows_in_the_order_of_stata() {
    let commands = [
        "xtlogit d x, re vce(bootstrap, reps(3))",
        "xtlogit d x if u > .2, re vce(bootstrap, reps(3))",
        "xtpoisson c x, fe vce(bootstrap, reps(3) strata(st))",
        "xttobit y x, ll(0) vce(bootstrap, reps(3))",
        "xtlogit d x, re vce(bootstrap, reps(3) reject(1))",
        "xtlogit d x if 0, re vce(bootstrap, reps(3))",
        "xtreg y x, fe vce(bootstrap, reps(3))",
        "xtivreg y (x = z), re vce(bootstrap, reps(3))",
        "bootstrap, reps(3): xtlogit d x, re",
        "{\nxtset id\nxtlogit d x, re vce(bootstrap, reps(3))\n}",
    ];
    let mut script = format!("{PANEL}gen row = _n\nxtset id t\nquietly save rows, replace\n");
    let orders = ["sort u", "sort id t u"];
    let cases = commands.iter().flat_map(|c| orders.map(|order| (c, order)));
    for (i, (command, order)) in cases.enumerate() {
        let _ = write!(
            script,
            "use rows, clear\n{order}\nset seed 5\ncapture quietly {command}\n\
             scalar code{i} = _rc\nlocal by : sortedby\n\
             scalar by{i} = cond(\"`by'\" == \"\", 0, cond(\"`by'\" == \"id t\", 1, 2))\n\
             gen double w{i} = mod(_n * row, 1009) * _n\n\
             gen byte in{i} = e(sample)\nquietly summarize w{i}\nscalar order{i} = r(sum)\n\
             quietly summarize w{i} if in{i}\nscalar sample{i} = r(sum)\n"
        );
    }
    let count = 4 * commands.len() * orders.len();
    run(&scalar_case(
        "ties_rows_after_panel_bootstraps",
        count,
        &script,
    ));
}

/// Bootstraps go by the panels and times that are left: `drop` leaves the names of `xtset` behind,
/// times may be missing, and there may be no panels. A first run without rows or variables sorts
/// nothing; one that fails later leaves the rows sorted.
#[test]
fn bootstraps_go_by_the_panels_and_times_that_are_left() {
    let states = [
        "xtset id t",
        "xtset id t\ndrop t",
        "replace t = . if mod(row, 7) < 3\nxtset id t",
        "gen long tt = _n\ntsset tt",
    ];
    let commands = [
        "xtlogit d x, re vce(bootstrap, reps(3))",
        "xttobit y x if u > .2, ll(0) vce(bootstrap, reps(3) nodots)",
        "xtreg m x, fe vce(bootstrap, reps(3) strata(s2))",
        "xtreg y x, re vce(bootstrap, reps(3) size(-5))",
        "clogit d x if u > .2, group(id) vce(bootstrap, reps(3) nodots)",
        "regress y x, vce(bootstrap, reps(3) cluster(st))",
        "regress y nosuch, vce(bootstrap, reps(3) cluster(st))",
        "regress y x if 0, vce(bootstrap, reps(3) cluster(st))",
        "logit one x, vce(bootstrap, reps(3) cluster(st))",
        "xtpoisson c x if u > .2, fe vce(bootstrap, reps(3) size(-5))",
    ];
    let mut script = format!("{PANEL}gen row = _n\ngen one = 1\ngen s2 = mod(id, 2) if m < .\n");
    for (i, state) in states.iter().enumerate() {
        let _ = write!(
            script,
            "preserve\n{state}\nquietly save state{i}, replace\nrestore\n"
        );
    }
    let orders = ["sort u", "sort id u"];
    let cases = (0..states.len()).flat_map(|i| orders.map(|order| (i, order)));
    let cases = cases.flat_map(|(i, order)| commands.map(|command| (i, order, command)));
    let mut count = 0;
    for (case, (i, order, command)) in cases.enumerate() {
        // The search of `ml` with random effects may take a step more or less than in Stata.
        let searches = command.starts_with("xtlogit") || command.starts_with("xttobit");
        let numbers = if searches {
            String::new()
        } else {
            state(&format!("state{case}"))
        };
        count += 1 + usize::from(!searches);
        let _ = write!(
            script,
            "use state{i}, clear\n{order}\nset seed 5\nset sortseed 777\nreturn clear\n\
             capture quietly {command}\nlocal rc = _rc\nlocal keys : sortedby\n{numbers}\
             gen double w = mod(_n * row, 1009) * _n * (1 + e(sample))\n\
             quietly summarize w\n\
             scalar left{case} = \"`rc' [`keys'] \" + string(r(sum), \"%20.0f\")\n"
        );
    }
    run(&scalar_case("ties_panels_that_are_left", count, &script));
}

/// `vce(bootstrap)` does not sort for lags in the command: r(5), and the data stay as they are.
#[test]
fn bootstraps_with_lags_need_the_rows_in_order() {
    let commands = [
        "xtreg y L.x, fe vce(bootstrap, reps(3))",
        "xtreg L.y x, fe vce(bootstrap, reps(3) size(-5))",
        "xtreg y D.x, re vce(bootstrap, reps(3))",
        "xtreg y x if L.x < 1, re vce(bootstrap, reps(3))",
        "xtreg y L.nosuch, fe vce(bootstrap, reps(3))",
        "regress y L.x, vce(bootstrap, reps(3) nodots)",
        "regress y L.x, vce(bootstrap, reps(3) cluster(id) nodots)",
        "xtivreg y (L.x = z), fe vce(bootstrap, reps(3))",
        "xtivreg y (x = L.z), re vce(bootstrap, reps(3))",
        "xtivreg y (x = z), fd vce(bootstrap, reps(3))",
        "bootstrap, reps(3) nodots cluster(id): regress y L.x",
        "bootstrap r(mean), reps(3) nodots: summarize y if L.x < 1",
    ];
    compare_streams("ties_after_lags_in_order", "sort id t", &commands);
    compare_streams("ties_after_lags_of_unsorted_rows", "sort u", &commands);
}

/// A command reads its variables and rows before the option form of a bootstrap sorts them, and its
/// other options after that. The data lose their mark only if the first run counts.
#[test]
fn bootstraps_that_fail_leave_the_rows_of_stata() {
    let failures = [
        ("nothing x", "", ""),
        ("OUTCOME nothing", "", ""),
        ("OUTCOME x if u > 9", "", ""),
        ("OUTCOME x if row == 1", "", ""),
        ("OUTCOME nosuch", "", ""),
        ("OUTCOME i.u", "", ""),
        ("OUTCOME text", "", ""),
        ("OUTCOME x [iw=nothing]", "", ""),
        ("OUTCOME x", "nosuch", ""),
        ("OUTCOME x if u > .2", "nosuch", ""),
        ("OUTCOME x if u > .2", "", "reject(1)"),
        ("OUTCOME x if u > .2", "", "size(500)"),
        ("OUTCOME x if u > .2", "", "saving(/no/such/folder/file)"),
        ("OUTCOME x if u > .2", "", ""),
        ("OUTCOME x", "", ""),
        ("OUTCOME x", "", "strata(part)"),
        ("OUTCOME x", "", "strata(part) size(5)"),
    ];
    let commands = [
        ("xtlogit", "d", "re", ""),
        ("xtpoisson", "c", "fe", ""),
        ("xttobit", "y", "ll(0)", ""),
        ("xtreg", "y", "fe", ""),
        ("regress", "y", "", "cluster(id)"),
    ];
    let mut groups: Vec<Vec<String>> = Vec::new();
    for (command, outcome, option, clusters) in commands {
        let case = |(rows, other, bootstrap): (&str, &str, &str)| {
            let rows = rows.replace("OUTCOME", outcome);
            let bootstrap = format!("reps(2) seed(3) nodots {clusters} {bootstrap}");
            format!("{command} {rows}, {option} {other} vce(bootstrap, {bootstrap})")
        };
        groups.push(failures.map(case).to_vec());
    }
    // `regress` cannot read these.
    let others = [
        "biprobit (d = x) (st = x)",
        "ivprobit d (x = z)",
        "ivregress 2sls y (x = z)",
        "intreg nothing y x",
    ];
    let case = |main| format!("{main}, nosuch vce(bootstrap, reps(2) nodots cluster(id))");
    groups.push(others.map(case).to_vec());

    let mut script = format!(
        "{PANEL}gen row = _n
gen nothing = .
gen text = \"a\"
gen part = st if st > 1
quietly xtset id t
sort u
quietly save failing, replace
"
    );
    for (i, group) in groups.iter().enumerate() {
        for (k, earlier) in ["ereturn clear", "quietly regress y x if u < .4"]
            .iter()
            .enumerate()
        {
            script.push_str("local left\n");
            for command in group {
                let _ = write!(
                    script,
                    "use failing, clear
{earlier}
set sortseed 777
capture quietly {command}
local moved = substr(\"`c(sortseed)'\", 1, 4) != \"777X\"
local left \"`left'`: sortedby' `=row[1]' `moved',\"
"
                );
            }
            let _ = writeln!(script, "scalar left_{i}_{k} = \"`left'\"");
        }
    }
    run(&scalar_case(
        "ties_after_failing_bootstraps",
        2 * groups.len(),
        &script,
    ));
}

/// Predictions for the rows of the fit go by `e(sample)`, which moves with the rows.
#[test]
fn predictions_find_the_rows_of_the_fit_after_a_sort() {
    let panel_models = [
        "xtivreg y (x = z) if u > .2, fe",
        "xtivreg m (x = z), re",
        "xtivreg y (x = z) if u > .2, be",
        "xtreg y x if u > .2, fe",
    ];
    let moves = [
        "",
        "sort x",
        "gsort -z",
        "sort x\nexpand 2\nsort z t",
        "use moved, clear",
        "estimates store A\nquietly regress y z\nsort z\nquietly estimates restore A",
        "quietly COMMAND vce(bootstrap, reps(2) seed(3) nodots)",
        "capture quietly COMMAND vce(bootstrap, reps(2) seed(3) nodots size(-5))",
        "capture xtlogit d x, re vce(bootstrap, reps(2) seed(3) nodots reject(1))\nquietly COMMAND",
    ];
    let mixed_models = [
        "mixed y x if u > .2 || id:",
        "mixed y x if u > .2 || id:, residuals(ar 1, t(t))",
    ];
    // The limit is the smallest or largest outcome of the fit, also for rows of other data.
    let censored_models = [
        "metobit low x if u > .3 || id:, ll",
        "metobit high x if u > .3 || id:, ul",
    ];
    let others = ["", "sort x", "use moved, clear", "keep if !e(sample)"];
    let mut script = format!(
        "{PANEL}gen low = max(y, 0)
gen high = min(y, 1)
quietly xtset id t
sort u
quietly save moved, replace
"
    );
    let cases = panel_models
        .iter()
        .flat_map(|model| moves.iter().map(move |moved| (*model, *moved, "u e xbu")))
        .chain(mixed_models.iter().flat_map(|model| {
            moves[..4]
                .iter()
                .map(move |moved| (*model, *moved, "rstandard"))
        }))
        .chain(censored_models.iter().flat_map(|model| {
            others
                .iter()
                .map(move |moved| (*model, *moved, "mu reffects"))
        }));
    let mut count = 0;
    for (i, (model, moved, statistics)) in cases.enumerate() {
        let moved = moved.replace("COMMAND", model);
        // The fits of `metobit` agree in four digits.
        let unit = if model.starts_with("metobit") {
            "1"
        } else {
            ".01"
        };
        let _ = write!(
            script,
            "use moved, clear
quietly {model}
{moved}
local wrong
local sum = 0
foreach statistic in {statistics} {{
quietly predict double p, `statistic'
quietly count if missing(p) != !e(sample)
local wrong `wrong' `r(N)'
quietly replace p = p * mod(10 * id + t, 17)
quietly summarize p
local wrong `wrong' `r(N)'
local sum = `sum' + r(sum)
drop p
}}
scalar rows{i} = \"`wrong'\"
scalar sum{i} = round(`sum', {unit})
"
        );
        count += 2;
    }
    run(&scalar_case("predictions_after_a_sort", count, &script));
}

/// Conditional logits find rows that stand in the order of groups and outcomes, and whole groups
/// that the condition leaves out.
#[test]
fn conditional_logits_leave_the_stream_of_stata() {
    let conditions = [
        "",
        "if id > 1",
        "if id > 3",
        "in 31/240",
        "if id < 24",
        "if u > .1",
    ];
    let more = [
        "if id > 3 & u > .1",
        "if d == 1 | id > 3",
        "if d == 1 | id < 24",
    ];
    let conditions = || conditions.iter().chain(&more);
    let logits = conditions().map(|part| format!("clogit d x {part}, group(id)"));
    let panels = conditions().map(|part| format!("xtlogit d x {part}, fe"));
    let counts = conditions().map(|part| format!("xtpoisson c x {part}, fe"));
    // Panel 7 has one row here, and panels 3, 9 and 10 have only zeros.
    let few = [
        ("xtpoisson", ""),
        ("xtnbreg", ""),
        ("xtpoisson", "vce(robust)"),
    ]
    .map(|(name, vce)| {
        format!(
            "{{
replace c = 0 if inlist(id, 3, 9, 10)
{name} c x if (id != 7 | t == 3) & u > .1, fe {vce}
}}"
        )
    });
    let commands: Vec<String> = (logits.chain(panels).chain(counts).chain(few)).collect();
    let commands: Vec<&str> = commands.iter().map(String::as_str).collect();
    compare_streams("ties_after_conditional_logits", "sort id d", &commands);
}

/// `xtset` sorts once more when all panels have the same number of rows, but not when a time is
/// missing.
#[test]
fn xtset_with_missing_times_leaves_the_stream_of_stata() {
    let changes = [
        "",
        "replace t = . if t == 2",
        "replace t = . if t == mod(id, 5) + 1",
        "replace t = .a in 7",
        "replace t = . if id == 3",
        "replace id = . if id == 20",
        "replace id = . if id == 20\nreplace t = . if id == .",
        "drop in 8",
        "replace t = t + id",
    ];
    let commands = [
        "xtset id t",
        "xtset id t\nxtset",
        "tsset id t\nsort u\nxtset",
    ];
    let cases = changes.iter().flat_map(|change| {
        commands
            .iter()
            .map(move |command| format!("{{\n{change}\nsort x\nset sortseed 777\n{command}\n}}"))
    });
    let cases: Vec<String> = cases.collect();
    let cases: Vec<&str> = cases.iter().map(String::as_str).collect();
    compare_streams("ties_after_xtset", "sort u", &cases);
}

/// `xtset` and `xtile` are no panel models, although their names begin like those of one: the sample
/// of the last model does not make them sort.
#[test]
fn xtset_and_xtile_behind_a_panel_model_leave_the_stream_of_stata() {
    let models = [
        "xtprobit d x if c < 3, pa",
        "xtlogit d x z if c < 3, pa",
        "xtreg y x if c < 3, fe",
        "xtreg y x if c < 3, re",
        "xtlogit d x if c < 3, fe",
        "regress y x if c < 3",
    ];
    let commands = models.iter().flat_map(|model| {
        ["xtset id", "xtset id t", "xtile q = x, nquantiles(4)"]
            .map(|command| format!("{{\n{model}\nset sortseed 88\n{command}\n}}"))
    });
    let commands: Vec<String> = commands.collect();
    let commands: Vec<&str> = commands.iter().map(String::as_str).collect();
    compare_streams("ties_xtset_behind_panel_models", "sort id t", &commands);
}

#[test]
fn mata_sorts_leave_the_ties_and_the_stream_of_stata() {
    let script = format!(
        "clear
set sortseed 777
mata:
void keep(string scalar name, real matrix p) {{
    real scalar h, i
    h = 0
    for (i = 1; i <= rows(p); i++) h = mod(h * 31 + p[i, 1], 1000003)
    st_numscalar(name, h)
}}
X = mod((1::500) :* 7919, 6), mod((1::500) :* 104729, 4), (1::500)
keep(\"m1\", order(X, 1))
keep(\"m2\", order(X, (2, 1)))
keep(\"m3\", order(X, -1))
keep(\"m4\", sort(X, (1, -2))[., 3])
Y = X
_sort(Y, 2)
keep(\"m5\", Y[., 3])
keep(\"m6\", order(X[|1, 1 \\ 5, 3|], 1))
keep(\"m7\", order(strofreal(X), 1))
keep(\"m8\", uniqrows(X[., 1]))
end
{}scalar k1 = m1
scalar k2 = m2
scalar k3 = m3
scalar k4 = m4
scalar k5 = m5
scalar k6 = m6
scalar k7 = m7
scalar k8 = m8
",
        state("after")
    );
    run(&scalar_case("ties_mata", 9, &script));
}

/// More than 10,000 whole numbers in one column are not sorted if the largest is less than two numbers
/// per row above the smallest.
#[test]
fn mata_uniqrows_sorts_like_stata() {
    let matrices = [
        "mod((1::10000), 7)",
        "mod((1::10001), 7)",
        "J(10001, 1, 3)",
        "J(9999, 1, -5) \\ 0 \\ 19996",
        "J(9999, 1, -5) \\ 0 \\ 19997",
        "J(9999, 1, 1e9) \\ 1e9 + 1 \\ 1e9 + 20001",
        "J(9999, 1, 1e9) \\ 1e9 + 1 \\ 1e9 + 20002",
        "J(15000, 1, .) \\ .b \\ mod((1::4999), 7)",
        "J(15000, 1, .) \\ .b \\ mod((1::4998), 7) \\ .5",
        "J(15000, 1, .)",
        "mod((1::15000), 7) :/ 2",
        "J(15000, 1, 0) :* -1 \\ 4",
        "(mod((1::15000), 7), mod((1::15000), 2))",
        "J(15000, 0, .)",
        "J(5, 0, .)",
        "J(5, 0, \"\")",
        "strofreal(mod((1::15000), 7))",
        "J(9999, 1, .) \\ 0 \\ 20001",
        "J(9999, 1, .) \\ 0 \\ 20002",
        "2^40 :+ mod((1::10001), 7)",
        "mod((1::10001), 7), 1",
        "mod((1::10000), 7), 1",
        "J(5, 0, .), 1",
        "J(5, 0, \"\"), 1",
    ];
    let mut script = String::from("clear\nset sortseed 777\n");
    for (i, matrix) in matrices.iter().enumerate() {
        let _ = write!(
            script,
            "mata: st_numscalar(\"m\", rows(uniqrows({matrix})))\nscalar rows{i} = m\n{}",
            state(&format!("state{i}"))
        );
    }
    run(&scalar_case(
        "ties_mata_uniqrows",
        2 * matrices.len(),
        &script,
    ));
}

/// `: sortedby` after commands that may leave the rows in order. A later `by` and lags go by that
/// list, not by the data.
#[test]
fn which_commands_keep_the_rows_sorted() {
    let commands = [
        "replace z = 1",
        "replace z = 1 in 3",
        "by a: replace b = _n",
        "replace b = 2 if a == 9",
        "replace s = \"x\" if b > 1",
        "replace z = 2 in 3",
        "replace b = 7 in 8",
        "sort b in 2/2",
        "sort a b in 1/3",
        "sort b in 3/6",
        "sort a in 1/8",
        "sort b in 1/8",
        "sort s in 2/4, stable",
        "gsort -b",
        "mata: st_store(3, \"b\", 9)",
        "mata: st_sstore(3, \"s\", \"y\")",
        "mata: st_view(V = ., ., \"a\"); V[., .] = V :+ 1",
        "mata: _st_store(8, st_varindex(\"z\"), 5)",
        // What is left of the longer text stood there before.
        "{\nreplace s = \"abc\"\nsort s\nreplace s = \"abcd\", nopromote\n}",
        "{\nreplace s = \"abc\"\nsort s\nreplace s = \"abc\", nopromote\n}",
    ];
    let mut script = String::new();
    for (i, command) in commands.iter().enumerate() {
        let _ = write!(
            script,
            "clear
set obs 8
gen a = ceil(_n / 4)
gen b = mod(_n - 1, 4) + 1
gen str3 s = \"x\"
gen z = 1
sort a b z
capture quietly {command}
scalar code{i} = _rc
scalar keys{i} = \"`: sortedby'\"
capture quietly by a b: gen n = _N
scalar by{i} = _rc
"
        );
    }
    script.push_str(
        "drop _all
set obs 8
gen a = ceil(_n / 4)
gen b = mod(_n - 1, 4) + 1
gen y = _n^2
xtset a b
mata: st_store(4, \"b\", 9)
capture gen l = L.y
scalar lag_code = _rc
scalar lags = l[2] + l[3] + l[6]
scalar gap = l[4]
",
    );
    run(&scalar_case(
        "rows_that_stay_sorted",
        3 * commands.len() + 3,
        &script,
    ));
}
