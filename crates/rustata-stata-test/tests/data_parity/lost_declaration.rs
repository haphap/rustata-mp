//! `collapse` and the panels of `xtset`: which declarations are lost.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

const HEAD: &str = r#"clear all
set linesize 80
program data
    clear
    quietly set obs 96
    generate g = ceil(_n / 6)
    quietly bysort g: generate t = _n
    generate t2 = t + 1
    generate h = ceil(g / 2)
    generate byte s = g > 8
    generate double x = cos(_n * .9)
    generate double y = 1 + .5 * x + sin(_n * 5.1)
    quietly xtset g t
end
program state
    capture xtset
    display "xtset " _rc " `r(panelvar)' `r(timevar)'"
    capture generate l = L.y
    display "L.y " _rc
    capture xtsum y
    display "xtsum " _rc
    capture xtgls y
    display "xtgls " _rc
    capture tsfill
    display "tsfill " _rc " " _N
    local tis : char _dta[tis]
    local iis : char _dta[iis]
    display "`iis' `tis' : `: sortedby'"
end
"#;

#[track_caller]
fn check(name: &str, body: &str) {
    check_after(name, HEAD, body);
}

#[track_caller]
fn check_after(name: &str, head: &str, body: &str) {
    let show = format!("{head}program show\n{body}end\n");
    let case = DiffCase::new(name, "run show.do\nshow\n* @OBSERVE\n")
        .with_input_file("show.do", show.into_bytes())
        .compare_stdout(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("{name} failed: {e}"));
}

/// A panel or time variable that a statistic reads is no longer declared, even if a result has its name.
#[test]
fn collapse_loses_the_declared_source_parity() {
    let commands = [
        "collapse y t, by(g)",
        "collapse y (max) t, by(g h)",
        "collapse y (last) end = t, by(g)",
        "collapse y g, by(h t)",
        "collapse y g t [aw = t2], by(h) cw",
        "collapse (count) t if x > 0, by(g) fast",
        "collapse y, by(g t)",
        "collapse y t = t2, by(g)",
        "collapse y if t > 2 [aw = t], by(g)",
        "collapse y t",
        "collapse y t, by(g h)\ncollapse y, by(g t)",
        "collapse y t, by(g)\nquietly save lost, replace\nuse lost, clear",
        "collapse y t, by(g)\nrename (g t) (firm year)",
        "collapse y (max) t, by(g)\nquietly xtset g t",
        "collapse y t, by(g)\nquietly xtset g",
        "collapse y t, by(g)\nxtset, clear",
        "quietly xtset g\ncollapse y t, by(g)",
        "quietly xtset g\ncollapse y g, by(h)",
        "drop t2\ncontract g t",
    ];
    let body = commands.map(|c| {
        format!(
            "display _n `\"{}\"'\ndata\n{c}\nstate\n",
            c.replace('\n', "; ")
        )
    });
    check("collapse_lost_declaration", &body.concat());
}

/// Commands for one series stop where the panel is lost, whether its rows would give one series or
/// several. `gmm` and `tssmooth` go on with rows whose times do not repeat.
#[test]
fn series_commands_without_the_declared_panel_parity() {
    let losses = [
        "collapse y x t2 h (max) g, by(t)",
        "collapse y x (first) id = g, by(h t)",
        "quietly replace t = t + 100 * g\nquietly xtset g t\ncollapse y x g, by(h t)",
        "collapse y x g t, by(h t2)",
        "drop g",
    ];
    let calls = [
        "dfuller y",
        "pperron y",
        "corrgram y",
        "ac y, generate(q)",
        "pac y, generate(q)",
        "var y x, lags(1)",
        "varsoc y x, maxlag(1)",
        "regress y x|estat dwatson",
        "regress y x|estat bgodfrey",
        "dfuller y if h == 1",
    ];
    // After the other losses, a temporary variable of Stata can get the name of the lost panel.
    let one_series = [
        "gmm (y - {a} - {c} * x), instruments(x) onestep vce(hac bartlett 2)|display %9.4f _se[/c]",
        "gmm (y - {a}) if t != 3, instruments(x) wmatrix(hac bartlett 1)|display %9.4f _se[/a]",
        "tssmooth ma q = y, window(1 1 1)|summarize q|display %9.5f r(mean)",
        "tssmooth hwinters q = y, parms(.3 .3)|summarize q|display %9.5f r(mean)",
    ];
    let mut body = String::new();
    for loss in losses {
        let more = if loss.ends_with("by(t)") {
            &one_series[..]
        } else {
            &[]
        };
        for call in calls.iter().chain(more) {
            body += &format!("data\n{loss}\ncapture generate h = 1\ndisplay \"{call:.40}\"\n");
            for step in call.split('|') {
                body += &match step.starts_with("display") {
                    true => format!("if !_rc {step}\n"),
                    false => format!("capture {step}\ndisplay _rc\n"),
                };
            }
        }
    }
    body += "data\ndrop t\nquietly xtsum y\ndisplay r(n)\ndrop t2\ncapture xtsum y\ndisplay _rc\n";
    check("collapse_lost_panel_series", &body);
}

/// A dropped panel variable whose name is short for another one is that one. A dropped temporary one
/// is not like that of `collapse`.
#[test]
fn dropped_panels_with_another_name_parity() {
    let temporary = "keep if g == 1|tempvar p|generate `p' = 1|xtset `p' t|drop `p'";
    let calls = [
        "keep if g == 1|generate g2 = g|drop g|dfuller y|display %9.5f r(Zt)".to_string(),
        "keep if g == 1|generate g2 = g|drop g|regress y x|estat dwatson|display %9.5f r(dw)"
            .to_string(),
        "generate g2 = g|drop g|regress y x|estat bgodfrey".to_string(),
        format!("{temporary}|gmm (y - {{a}} - {{c}} * x), instruments(x) vce(hac bartlett 2)"),
        format!("{temporary}|tssmooth ma q = y, window(1 1)"),
    ];
    let mut body = String::new();
    for (nth, call) in calls.iter().enumerate() {
        body += &format!("display _n \"call {nth}\"\ndata\n");
        for step in call.split('|') {
            body += &match step.starts_with("display") {
                true => format!("if !_rc {step}\n"),
                false => format!("capture {step}\ndisplay _rc\n"),
            };
        }
    }
    check("panel_not_read_or_renamed", &body);
}

/// `xtgee` and `xtgls` read the time, and declare that of `t()`, only for models that need it. Other
/// models keep the rows without a time.
#[test]
fn panel_models_that_need_no_time_parity() {
    let models = [
        "xtgee y x",
        "xtgee y x, corr(independent) vce(robust)",
        "xtgee y x, corr(ar1) force",
        "xtgls y x",
        "xtgls y x, panels(heteroskedastic)",
        "xtgls y x, corr(ar1) force",
        "xtpoisson n x, pa",
    ];
    let options = ["", "t(t2)", "i(g) t(t2)", "i(g) t(nothing)", "i(g) t(t t2)"];
    let mut body = String::new();
    for model in models {
        for option in options {
            let comma = if model.contains(',') { "" } else { "," };
            body += &format!(
                "data\ngenerate n = mod(_n * 7, 5)\nquietly replace t = . in 3\n\
                 quietly replace t2 = . in 9/10\ndisplay _n \"{model}{comma} {option}\"\n\
                 capture {model}{comma} {option}\ndisplay _rc _continue\n\
                 if !_rc display \" \" e(N) %9.5f _b[x] %9.5f _se[x]\nelse display\n\
                 capture xtset\ndisplay \"xtset \" _rc \" `r(panelvar)' `r(timevar)'\"\n"
            );
        }
    }
    check("panel_models_unread_time", &body);
}

/// Stata's lags among rows with the same missing time depend on how it breaks ties.
#[test]
fn var_with_several_missing_times_is_refused() {
    let data = "set obs 40\ngenerate t = _n\ngenerate x = sin(_n^2)\n\
        generate y = x + cos(3 * _n^2)\ntsset t\n";
    for (missing, rc) in [
        ("replace t = . in 7", 0),
        ("replace t = . in 7/8", 199),
        ("set obs 45", 0),
        ("replace t = . in 7\nset obs 45", 0),
    ] {
        for command in ["var y x, lags(1)", "varsoc y x, maxlag(2)"] {
            let mut session = rustata_kernel::session::StataSession::new(".");
            let script = format!("{data}{missing}\ncapture {command}\nscalar code = _rc\n");
            session.run_script(&script).expect("the script runs");
            session
                .eval(&format!("assert code == {rc}"))
                .unwrap_or_else(|e| panic!("`{command}` after `{missing}`: {e}"));
        }
    }
}

/// Rows without a panel stay in a series, and each missing value is a panel of its own for lags.
#[test]
fn series_with_missing_panels_parity() {
    let panels = [
        "quietly replace g = cond(_n <= 40, 1, .)",
        "quietly replace g = cond(_n <= 40, 1, cond(_n <= 70, .a, .))|quietly replace t = _n - 40 if _n > 40",
        "quietly replace g = . in 30|quietly replace g = 1 if g < .",
        "quietly replace g = .|quietly replace t = . in 12",
        "quietly replace g = .|quietly replace t = mod(_n, 48)",
        "quietly replace g = 1 + (_n > 50)",
        "generate str1 g2 = cond(_n > 40, \"a\", \"b\")|drop g",
        "quietly generate g2 = .|drop g",
        "quietly replace g = cond(_n <= 40, 1, 2)|quietly replace y = . if g == 2",
        "quietly replace g = 1 + (_n > 60)|quietly replace t = . if g == 2",
        "quietly replace g = max(1, _n - 60)|quietly replace t = 1e18 in 96",
        "quietly replace g = 1 + (_n > 50)|quietly replace t = _n - 4 * (g == 2)",
    ];
    check_series("series_with_missing_panels", &panels);
}

/// Times that are no whole number of periods apart are never lags of each other, also on a clock.
#[test]
fn series_with_uneven_times_parity() {
    let panels = [
        "quietly replace g = cond(_n <= 48, 1, .)|quietly replace t = 2 * _n - 95 * (_n > 48)|quietly xtset g t, delta(2)",
        "quietly replace t = 5 * _n|quietly xtset g t, delta(5)|quietly replace t = 52 in 10",
        "quietly replace g = 1|quietly replace t = 3 * _n + (_n > 50)|quietly xtset g t, delta(3)",
        "quietly replace g = 1|quietly replace t = 3600000 * _n + (_n > 50)|quietly xtset g t, delta(3600000)",
        "quietly replace g = cond(_n <= 50, 1, .)|quietly replace t = 3600000 * (_n + 9) - 1000 * (_n > 50)|quietly xtset g t, delta(3600000)",
        "quietly replace g = 1 + (_n > 50)|quietly replace t = _n - 2 * (g == 2)",
    ];
    check_series("series_with_uneven_times", &panels);
}

/// Every command for one series on each declaration in `panels`.
fn check_series(name: &str, panels: &[&str]) {
    let calls = [
        "dfuller y|display r(N) %10.5f r(Zt)",
        "dfuller y, trend lags(1)|display r(N) %10.5f r(Zt)",
        "pperron y, trend lags(2)|display r(N) %10.5f r(Zt) %10.4f r(Zrho)",
        "corrgram y, lags(3)|display %9.5f r(ac1) %9.5f r(pac2) %9.4f r(q3)",
        "pac y, lags(3) generate(q)|summarize q|display r(N) %9.5f r(mean)",
        "var y x, lags(1/2)|display e(N) \" \" e(tmin) \" \" e(tmax) \" \" e(N_gaps) %12.5f e(ll)",
        "varsoc y x, maxlag(2)|display r(N) \" \" r(tmin) \" \" r(N_gaps)",
        "vecrank y x, lags(2)|matrix c = e(ll)|display e(N) %12.5f c[1,1]",
        "corrgram y if t > 20, lags(3) yw|display %9.5f r(ac1) %9.5f r(pac2) %9.5f r(pac3)",
        "regress y x|estat dwatson|display %9.5f r(dw) \" \" r(N_gaps)",
        "regress y x|estat bgodfrey, nomiss0|matrix c = r(chi2)|display %9.5f c[1,1] \" \" r(N_gaps)",
        "arima y, ar(1)|display e(N) %10.4f e(ll)",
        "dfuller y if t > 20|display r(N) %10.5f r(Zt)",
        "dfuller y if r < 60|display r(N) %10.5f r(Zt)",
        "var y x if g == 1 + (t > 50), lags(1)|display e(N) \" \" e(tmin) \" \" e(tmax) \" \" e(N_gaps)",
        "vecrank y x if g == 1 + (t > 50), lags(2)",
        "corrgram y if r < 60, lags(3)|display %9.5f r(ac1) %9.5f r(pac2) %9.4f r(q3)",
    ];
    let mut body = String::new();
    for (nth, panel) in panels.iter().enumerate() {
        for call in calls {
            // These refuse missing and repeated times, with which Stata runs, and `arima` a panel
            // that is only an abbreviation. `var` and `varsoc` refuse several rows without a time.
            // Stata's `arima` stops where not all times are whole periods apart.
            let times = panel.contains("replace t = . in") || panel.contains("mod(_n");
            if times && (call.contains("estat") || call.contains("yw"))
                || (panel.contains("drop g") || panel.contains("delta")) && call.contains("arima")
                || panel.contains("t = . if") && ["var", "ari"].contains(&&call[..3])
            {
                continue;
            }
            body += &format!(
                "data\ngenerate r = _n\nquietly replace y = y + sin(_n^2)\nquietly replace x = x + cos(3 * _n^2)\nquietly replace t = _n\n{}\nlocal bad 0\n",
                panel.replace('|', "\n")
            );
            body += &format!("display \"{nth} {call:.12}\"\n");
            for step in call.split('|') {
                body += &match step.starts_with("display") {
                    true => format!("if !`bad' {step}\n"),
                    false => format!("capture {step}\nlocal bad = `bad' + _rc\ndisplay _rc\n"),
                };
            }
        }
    }
    check(name, &body);
}

/// `i()` and `t()` of `xtdescribe` and `i()` of `xtsum` declare the panels and stay, without moving a row.
/// After an error the old settings stay. `in` and `_n` count the rows sorted by panel and time.
/// `xtsum` counts them as they stand when no time is known; a time that repeats is dropped, but only after
/// it has sorted them. An `if` and lags are worked out once, after all this.
#[test]
fn panel_options_declare_parity() {
    let settings = [
        "xtset, clear",
        "quietly xtset g t",
        "quietly xtset g",
        "quietly xtset g t4, delta(2)",
        "quietly tsset n",
        "xtset, clear\niis g",
        "xtset, clear\ntis t",
        "quietly xtset g t\nrepeats",
        "quietly xtset g gone\ndrop gone",
        "quietly xtset pp t\ndrop pp",
    ];
    let calls = [
        "xtdescribe, i(g) t(t)",
        "xtdescribe, i(g)",
        "xtdescribe, t(t)",
        "xtdescribe, i(k) t(m)",
        "xtdescribe, i(k)",
        "xtdescribe, t(m)",
        "xtdescribe, i() t(t)",
        "xtdescribe if x > 0, i(g) t(t2) patterns(2)",
        "xtdescribe if nosuch, i(k) t(m)",
        "xtdescribe if x > 5, i(k) t(m)",
        "xtdescribe, i(g) t(k)",
        "xtdescribe, i(name) t(t)",
        "xtdescribe, i(g) t(half)",
        "xtdescribe, i(g k) t(t)",
        "xtdescribe, i(g) t(nosuch)",
        "xtdescribe, i(g) i(k) t(t)",
        "xtdescribe, i t(t)",
        "xtdescribe, i(g) t(name)",
        "xtdescribe if x > 1e9, i(g) t(t)",
        "xtdescribe in 1/12, i(g) t(t)",
        "xtdescribe if _n < 12",
        "xtsum y in 1/12, i(g)",
        "xtsum y if y[_n-1] > 2, i(g)",
        "xtsum y in 1/12, i(k)",
        "xtsum y in 1/12",
        "xtsum y, i(g)",
        "xtsum y if x > 0, i(k)",
        "xtsum y, i(gap)",
        "xtsum y, i()",
        "xtsum y, i(name)",
        "xtsum y, i(g k)",
        "xtsum nosuch, i(k)",
        "xtsum y, i(k) t(m)",
        "xtsum y, i(k) i(g)",
        "xtsum y, i() i(g)",
        "xtsum D.y, i(k)",
        "xtsum y if L.y > 1, i(k)",
        "xtsum L.y, i(m)",
        "xtsum y if runiform() < .5, i(k)",
        "xtdescribe if D.y > 0, i(g) t(t2)",
        "xtdescribe if runiform() < .7 & _n < 60, t(t)",
    ];
    let mut body = String::new();
    for setting in settings {
        for call in calls {
            let title = format!("{setting}: {call}").replace('\n', "; ");
            body += &format!("display _n \"{title}\"\nmore_data\n{setting}\nafter {call}\n");
        }
    }
    let head = format!("{HEAD}{PANEL_OPTIONS}");
    check_after("panel_options_declare", &head, &body);
}

const PANEL_OPTIONS: &str = r#"program more_data
    data
    generate k = 1 + mod(_n, 8)
    generate m = ceil(_n / 8)
    generate t4 = 2 * t
    generate n = 200 - _n
    generate half = t + .5
    generate gap = g
    quietly replace gap = . in 3/4
    generate name = string(g)
    quietly drop in 7
    quietly drop in 30/31
    sort x
    generate gone = t
    generate pp = g
    set sortseed 7
    set seed 11
end
program repeats
    quietly replace t = 1 in 1/9
end
program after
    capture `0'
    display "r(" _rc ") N " r(N) " mean " %9.0g r(mean) " sd " %9.0g r(sd) " " %9.0g r(sd_b)
    foreach name in _TSpanel _TStvar iis tis _TSdelta {
        local `name' : char _dta[`name']
    }
    display "`_TSpanel' `_TStvar' `_TSdelta', `iis' `tis': `: sortedby' " g[1] " " t[1]
end
"#;
