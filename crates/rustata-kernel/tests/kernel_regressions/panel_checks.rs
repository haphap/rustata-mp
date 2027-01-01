//! `xtset` / `tsset`: which declarations are refused, and `r(balanced)` / `r(gaps)`.
//!
//! The expected values are results of Stata/SE 19.5 on the same statements, run as a black box.

use rustata_kernel::session::{StataScalar, StataSession};

/// Three panels of four rows each, stored with the last panel first and the times out of order.
const PANELS: &str = "clear
quietly set obs 12
gen double id = 3 - int((_n - 1) / 4)
gen t = 2000 + mod(_n * 3, 4)
";

/// `r(balanced)` and `r(gaps)` after `script`.
fn balance(script: &str) -> (Option<String>, bool) {
    let mut session = StataSession::new(std::env::temp_dir());
    session
        .run_script(&format!("{PANELS}{script}"))
        .unwrap_or_else(|err| panic!("{script}: {err}"));
    let r = session.r_returns();
    let gaps = match r.get_scalar("gaps") {
        Some(StataScalar::Float(v)) => *v == 1.0,
        other => panic!("{script}: r(gaps) is {other:?}"),
    };
    (r.get_macro("balanced").map(str::to_string), gaps)
}

#[test]
fn balance_and_gaps_follow_the_panels() {
    for (script, balanced, gaps) in [
        ("xtset id t", "strongly balanced", false),
        // The same number of periods, but not the same periods.
        (
            "replace t = t + 1 if id == 2\nxtset id t",
            "weakly balanced",
            false,
        ),
        // The same hole in every panel.
        (
            "replace t = t + 1 if t >= 2002\nxtset id t",
            "strongly balanced",
            true,
        ),
        ("drop in 2\nxtset id t", "unbalanced", true),
        // The rows of panel `.` are counted, the panel is not; panel `.a` is an ordinary panel.
        (
            "replace id = . if id == 3\nxtset id t",
            "weakly balanced",
            false,
        ),
        (
            "replace id = .a if id == 3\nxtset id t",
            "strongly balanced",
            false,
        ),
        ("replace t = . in 4\nxtset id t", "unbalanced", false),
        ("replace t = .\nxtset id t", "weakly balanced", false),
        ("keep if id == 1\ntsset t", "", false),
        (
            "keep if id == 1\nreplace t = 9 if t == 2003\ntsset t",
            "",
            true,
        ),
    ] {
        let balanced = (!balanced.is_empty()).then(|| balanced.to_string());
        assert_eq!(balance(script), (balanced, gaps), "{script}");
    }
}

/// A repeat is reported first, even where an earlier panel has a step shorter than `delta()`.
#[test]
fn repeated_times_are_reported_before_short_steps() {
    let short = "replace t = 2 * t\nreplace t = 4001 if id == 1 & t == 4002";
    for (script, message) in [
        (
            format!("{short}\nreplace t = 4002 if id == 3 & t == 4004\nxtset id t, delta(2)"),
            "repeated time values within panel",
        ),
        (
            format!("{short}\nxtset id t, delta(2)"),
            "time values with period less than delta() found",
        ),
        ("tsset t".to_string(), "repeated time values in sample"),
    ] {
        let mut session = StataSession::new(std::env::temp_dir());
        let err = session
            .run_script(&format!("{PANELS}{script}"))
            .expect_err(&script);
        assert_eq!(err.rc(), 451, "{script}");
        assert!(err.to_string().contains(message), "{script}: {err}");
    }
}

/// Each group of `by` runs on a copy of its rows, where the panels that `i()` declares would be lost.
/// Stata runs it; here it stops before the first group, in any spelling.
#[test]
fn xtsum_with_panels_stops_under_by() {
    for call in [
        "bysort t: xtsum id, i(t)",
        "by t, sort: xtsum id if _n <= 3, i(t)",
        "bysort t, rc0: xtsum id, i(t)",
        "quietly bysort t: xtsum id, i()",
        "bysort t: xtsum id, , if id > 0,i(t)",
        "bysort t: xtsum id,,,i(t)",
    ] {
        let mut session = StataSession::new(std::env::temp_dir());
        session
            .run_script(&format!("{PANELS}xtset id t"))
            .expect("panels");
        let err = session.run_script(call).expect_err(call);
        assert_eq!(err.rc(), 199, "{call}: {err}");
        assert_eq!(session.dataset().ts_panel(), Some("id"), "{call}");
    }
    // What only looks like the option.
    for call in [
        "bysort t: xtsum id",
        "bysort t: xtsum id, , if i == 1",
        "bysort t: xtsum id, , if s != \"(\"",
        "bysort t: xtsum id, , if s == \"a i b\"",
        "bysort t, rc0: xtsum id, bad(",
    ] {
        let data = format!("{PANELS}xtset id t\ngen i = 1\ngen s = \"a i b\"\n{call}");
        StataSession::new(std::env::temp_dir())
            .run_script(&data)
            .unwrap_or_else(|err| panic!("{call}: {err}"));
    }
}
