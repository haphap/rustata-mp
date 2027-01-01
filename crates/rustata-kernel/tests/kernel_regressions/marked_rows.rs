//! Rows that a marker variable or `e(sample)` marks, columns like `L.x`, and the columns that a
//! condition was searched in are kept or found in a quick way. Whatever happens to the data in
//! between, a command gives what it gives when nothing is known about them.

use rustata_kernel::session::StataSession;

/// 50 groups of 40 rows: enough rows for the quick ways to be taken.
const DATA: &str = "set seed 11
set obs 2000
generate int g = ceil(_n / 40)
generate int t = _n - 40 * (g - 1)
replace t = t + 1 if t > 30
generate long n = _n
generate double x = rnormal()
generate float y = x + rnormal()
generate byte b = x > 1
replace x = . if mod(_n, 23) == 0
replace y = .c if mod(_n, 37) == 0
xtset g t
";

fn session() -> StataSession {
    let mut session = StataSession::new(std::env::temp_dir());
    session.set_output_enabled(false);
    run(&mut session, DATA);
    session
}

fn run(session: &mut StataSession, script: &str) {
    session
        .run_script(script)
        .unwrap_or_else(|error| panic!("{script}: {error}"));
}

/// Conditions on the marks `m`, and the same ones in a form in which nobody looks for marks.
const SAME: &[(&str, &str)] = &[
    ("m", "cond(m, 1, 0)"),
    ("m == 1", "cond(m == 1, 1, 0)"),
    ("m == 0", "cond(m == 0, 1, 0)"),
    ("!m", "cond(m, 0, 1)"),
    ("m & x > 0", "cond(m, x > 0, 0)"),
    ("x < y & m", "cond(m, x < y, 0)"),
    ("m & x > x[_n - 1]", "cond(m, x > x[_n - 1], 0)"),
    ("m | g == 7", "cond(m, 1, g == 7)"),
    ("e(sample)", "cond(e(sample), 1, 0)"),
    ("e(sample) == 1 & y > 0", "cond(e(sample), y > 0, 0)"),
    ("m & e(sample)", "cond(m, e(sample), 0)"),
];

#[test]
fn marks_are_found_whatever_happens_to_the_marker() {
    let changes = [
        "",
        "replace m = 1 in 1500",
        "replace m = .a in 2/4",
        "replace m = 0 if g == 3 & t < 9",
        "sort x, stable",
        "gsort -n",
        "sort n",
        "markout m y",
        "rename m old\ngenerate byte m = g == 5\ndrop old",
        "generate byte copy = m\ndrop m\nrename copy m\nreplace m = 1 in 77",
        "mata: st_store(1200, \"m\", 1)",
        "mata: st_view(V = ., ., \"m\"); V[600, 1] = 1",
        "drop in 1/11",
        "set obs 2100",
        "expand 2 if g == 4",
        "recast double m",
        "recast byte m",
        "preserve\nreplace m = 1 in 900\nrestore",
        "preserve\nreplace m = 1 in 900\nrestore, not",
        "keep if g < 40",
        "replace m = 1",
    ];
    for marker in [
        "mark m if g == 3",
        "mark m if g == 3 | n == 1999",
        "mark m in 90/100\nmarkout m x",
        "generate byte m = g == 3",
    ] {
        let mut session = session();
        run(&mut session, marker);
        run(&mut session, "regress y x if m");
        for change in changes {
            run(&mut session, change);
            for (condition, plain) in SAME {
                let script = format!(
                    "count if {plain}
local rows = r(N)
count if {condition}
assert r(N) == `rows'
summarize n if {plain}
local rows = r(N)
local sum = r(sum)
summarize n if {condition}
assert r(N) == `rows' & r(sum) == `sum'
generate byte is = 1 if {condition}
count if is == 1 & !({plain})
assert r(N) == 0
drop is"
                );
                run(&mut session, &script);
            }
        }
    }
}

#[test]
fn the_marks_of_a_program_belong_to_its_group() {
    let mut session = session();
    run(
        &mut session,
        "program marked, byable(recall)
    syntax varlist [if] [in] [, STAY]
    marksample touse
    markout `touse' b
    if \"`stay'\" != \"\" {
        replace `touse' = 1 in 3
    }
    count if `touse' & n > 2
    global counts $counts `r(N)'
end
by g: marked y x
global plain $counts
global counts
by g: marked y x, stay
global stay $counts
forvalues g = 1/50 {
    count if g == `g' & !missing(x, y) & n > 2
    local all `all' `r(N)'
    count if ((g == `g' & !missing(x, y)) | _n == 3) & n > 2
    local more `more' `r(N)'
}
assert \"`: list retokenize all'\" == \"`: list retokenize global(plain)'\"
assert \"`: list retokenize more'\" == \"`: list retokenize global(stay)'\"
",
    );
}

/// The numbers that a command left, or its error.
fn results(session: &mut StataSession, command: &str) -> String {
    let outcome = session.run_script(command);
    let outcome = outcome.map(|_| ()).map_err(|error| error.to_string());
    let (r, e) = (session.r_returns(), session.e_returns());
    let numbers = format!("{:?}\n{:?}\n{:?}", r.scalars, e.scalars, e.matrices);
    format!("{outcome:?}\n{numbers}")
}

#[test]
fn lags_follow_every_change_of_their_data() {
    let mut session = session();
    // The lags of `x` are asked for right before and right after each change.
    let commands = [
        "regress y L.x if g == 3",
        "regress y F.x L.b",
        "regress y L.x D.x L2.y if inlist(g, 3, 4)",
        "summarize L.x if g == 3",
        "regress y L.x if g == 3",
        "regress y L.x if g == 3",
    ];
    for change in [
        "",
        "replace x = x + 1 in 85",
        "replace y = . in 90",
        "replace t = t + 100 in 1200",
        "sort g t",
        "replace t = t + 1 if g == 3 & t > 20\nsort g t",
        "replace t = 2 * t\nxtset g t, delta(2)",
        "replace t = t / 2\nxtset g t",
        "sort x",
        "sort g t",
        "tsset n",
        "xtset g t",
        "sort g t",
        "rename x z\ngenerate double x = z * 2\ndrop z",
        "mata: st_store(100, \"x\", 5)",
        "drop if t == 5",
        "preserve\nreplace x = 1 in 91\nregress y L.x if g == 3\nrestore",
        "drop if g == 4 & t > 20",
        "recast float x, force",
        "set obs 1990",
    ] {
        run(&mut session, change);
        for command in commands {
            // A copy of the data has no lags yet.
            let mut fresh = session.clone();
            let expected = results(&mut fresh, command);
            let found = results(&mut session, command);
            assert_eq!(found, expected, "{change}: {command}");
        }
    }
}

/// `keep` with few rows, and a loop with `preserve` and `restore`, whose data are copies.
#[test]
fn a_loop_with_keep_and_restore_sees_its_group() {
    let mut session = session();
    run(
        &mut session,
        "regress y x if g < 9
estimates store some
replace g = 60 - g if mod(n, 3) == 0
forvalues k = 1/12 {
    summarize y if cond(g == `k', 1, 0)
    scalar total = r(sum)
    local values = r(N)
    count if cond(g == `k', e(sample), 0)
    local used = r(N)
    count if cond(g == `k', 1, 0)
    local rows = r(N)
    preserve
    keep if g == `k'
    assert _N == `rows' & g == `k'
    assert n > n[_n - 1] if _n > 1
    count if e(sample)
    assert r(N) == `used'
    estimates restore some
    count if e(sample)
    assert r(N) == `used'
    summarize y
    assert r(sum) == total & r(N) == `values'
    count if x > 0 & !missing(x) & n < 1000
    local rows = r(N)
    keep if x > 0 & !missing(x) & n < 1000
    assert _N == `rows'
    restore
    assert _N == 2000
    if mod(`k', 4) == 0 {
        replace g = `k' in 1/9
    }
    count if cond(g == `k', 1, 0)
    local rows = r(N)
    count if g == `k'
    assert r(N) == `rows'
}
",
    );
}
