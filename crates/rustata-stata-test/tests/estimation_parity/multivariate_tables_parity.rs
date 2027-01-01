//! Clean-room synthetic parity tests for what `factor`, `rotate`, `pca`, `alpha` and `varsoc` print.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

/// Both engines must print the same for `calls`, one command per line, and leave the same results.
#[track_caller]
fn printed(id: &str, data: &str, calls: &str, matrices: &[&str]) {
    let show = format!("{data}\nprogram show\nset linesize 80\n{calls}\nend\n");
    let case = DiffCase::new(
        format!("multivariate_tables_{id}"),
        "run show.do\nshow\n* @OBSERVE\n",
    )
    .with_input_file("show.do", show.into_bytes())
    .require_matrices(matrices.iter().copied())
    .compare_stdout(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{id}: Stata and Rustata must print the same: {err}"));
}

#[test]
fn factor_methods() {
    printed("factor_methods", ITEMS, FACTOR_METHODS, &[]);
}

/// A replay takes `blanks()` and `norotated`, and a rotation of some factors keeps the others.
#[test]
fn factor_rotations_and_replays() {
    let matrices = ["e(r_L)", "e(r_T)", "e(r_Ev)"];
    printed("factor_rotations", ITEMS, FACTOR_ROTATIONS, &matrices);
}

#[test]
fn factor_boundary_cases() {
    printed("factor_boundaries", ITEMS, FACTOR_BOUNDARIES, &[]);
}

#[test]
fn pca_tables() {
    printed("pca", ITEMS, PCA, &["e(Psi)"]);
}

#[test]
fn pca_rotations_and_wide_tables() {
    let matrices = ["e(r_L)", "e(r_Ev)"];
    printed("pca_rotations", ITEMS, PCA_ROTATIONS, &matrices);
}

#[test]
fn alpha_items_and_matrices() {
    let matrices = ["r(Alpha)", "r(ItemRestCorr)"];
    printed("alpha_items", ITEMS, ALPHA_ITEMS, &matrices);
}

/// The items to reverse come from a factor analysis of the rows that have all items. Stata's
/// `r(ItemRestCorr)` of these data is right to 7 digits only, so just the printed 4 are compared.
#[test]
fn alpha_signs_of_weak_items() {
    printed("alpha_signs", WEAK_ITEMS, ALPHA_SIGNS, &["r(Alpha)"]);
}

/// `min()` leaves out rows with fewer items, and constant items count there.
#[test]
fn alpha_min_with_constant_items() {
    printed("alpha_min", ANSWERS, ALPHA_MIN, &["r(Alpha)"]);
}

/// The communalities of a boundary case settle only after many rounds.
#[test]
fn factor_iterations_of_a_boundary_case() {
    printed("factor_iterations", ITEMS, FACTOR_ITERATIONS, &[]);
}

/// The table with labels has a short form and one for long lines.
#[test]
fn alpha_labels() {
    printed("alpha_labels", ITEMS, ALPHA_LABELS, &[]);
}

#[test]
fn varsoc_lag_orders() {
    printed("varsoc", SERIES, VARSOC, &["r(stats)"]);
}

/// After `var`, what `varsoc` is given replaces that part of the fit.
#[test]
fn varsoc_after_var() {
    printed("varsoc_after_var", SERIES, VARSOC_AFTER_VAR, &["r(stats)"]);
}

const ITEMS: &str = r#"
clear
set seed 4711
set obs 1100
gen double f = rnormal()
gen double g = rnormal()
forvalues i = 1/9 {
    gen double v`i' = cond(mod(`i', 3) == 0, f, g) + (.5 + `i' / 20) * rnormal()
}
gen double a_rather_long_variable_name = f + rnormal()
gen double m1 = -g + rnormal()
gen double m2 = -g + rnormal()
replace m1 = . in 1/300
gen double c1 = 3
gen double c2 = 4
gen byte w = 1 + mod(_n, 3)
gen double b1 = 1e6 * v1
gen double b4 = 1e6 * v4
gen double b5 = 1e6 * v5
forvalues i = 1/4 {
    gen byte q`i' = g + rnormal() > 0
}
label variable q1 "one two three four five six seven eight nine ten seventeen fourteen"
label variable q2 "awordthatislongerthanthewholecolumnofthetable and more"
label variable q3 "exactly twenty-eight letters"
"#;

const FACTOR_METHODS: &str = "
factor v1-v6
factor v1-v6, pcf blanks(.3)
factor v1-v6 [aw=w], factors(1) altdivisor
factor v1-v6 [fw=w], ipf factors(2)
factor v2 v4 v5 v7 v8, ml factors(1) nolog";

const FACTOR_ROTATIONS: &str = "
quietly factor v1-v6 a_rather_long_variable_name, pcf factors(3)
rotate, normalize
factor, blanks(.4) altdivisor
factor, norotated
rotate, factors(2) blanks(.2)
rotate, promax
rotate, clear
factor
quietly factor v1-v6 a_rather_long_variable_name
rotate, factors(2)";

const FACTOR_BOUNDARIES: &str = "
factor v1 v2 v3 c1 c2
factor v1-v4, ml factors(2) nolog
factor v1-v4, mineigen(9)
capture rotate
display _rc
factor v1-v9, factors(6)
capture factor v1-v4, norotated
display _rc
quietly regress v1 v2
capture factor
display _rc";

const PCA: &str = "
pca v1-v4
pca v1-v4 c1, covariance components(1) blanks(.5)
capture pca, norotated
display _rc
pca v1-v4, mineigen(9)
capture rotate
display _rc
pca v1-v6, components(2)
pca
capture pca, components(2)
display _rc";

const PCA_ROTATIONS: &str = "
quietly pca v1-v7, components(2)
rotate
rotate, promax blanks(.3)
pca, norotated blanks(.3)
pca v1-v9, components(7)
set linesize 100
pca
set linesize 80
quietly pca v1-v6, components(3)
quietly rotate, components(2)
pca, norotated";

const ALPHA_ITEMS: &str = "
alpha v1 v4 m1 m2
alpha v1 v4 m1 m2, std
alpha v1 v4 m1 m2, item detail
alpha v1 v4 a_rather_long_variable_name m1, item std casewise detail
alpha v1 v4 m1, item asis
alpha v1 v4 c1 c2, item
capture alpha v1 c1
display _rc
alpha v1-v9 m2, detail
alpha b1 v4 v5, detail
alpha b1 b4 b5, item";

const WEAK_ITEMS: &str = r#"
clear
set seed 4713
set obs 40
forvalues s = 1/4 {
    forvalues i = 1/5 {
        gen double s`s'x`i' = rnormal()
        replace s`s'x`i' = . if runiform() < .08
    }
}
gen double p1 = rnormal() if mod(_n, 2)
gen double p2 = rnormal() if !mod(_n, 2)
"#;

const ALPHA_SIGNS: &str = "
capture alpha p1 p2 s1x1
display _rc
alpha s1x1-s1x5
alpha s2x1-s2x5
alpha s3x1-s3x5, std
alpha s4x1-s4x5, item";

const ANSWERS: &str = r#"
clear
set seed 101
set obs 100
gen double f = rnormal()
forvalues i = 1/3 {
    gen double x`i' = f + `i' / 4 * rnormal()
    replace x`i' = . if runiform() < .3
}
gen double c1 = 5
gen double c2 = 6
replace c2 = . if mod(_n, 3) == 0
gen double o1 = cond(mod(_n - 1, 2) == 0, 1, -1)
gen double o2 = cond(mod(floor((_n - 1) / 2), 2) == 0, 1, -1)
"#;

const ALPHA_MIN: &str = "
alpha x1-x3, min(2)
capture alpha o1 o2
display _rc r(alpha)
alpha x1-x3 c1 c2, min(2) std
quietly alpha x1-x3 c1 c2, min(4) generate(s)
summarize s
alpha x1-x3 c1 c2, item min(4)";

const FACTOR_ITERATIONS: &str = "
factor v1 v2 v3 v6 v9 in 1/300, ipf factors(2)";

const ALPHA_LABELS: &str = "
alpha q1-q4, item label
alpha q1-q4, item label std
alpha v1 v4 m1, item label
set linesize 110
alpha q1-q4, item label
alpha q1-q4, item label std";

const SERIES: &str = r#"
clear
set seed 4712
set obs 90
gen t = tq(1990q1) + _n - 1
format t %tq
tsset t
gen double x = rnormal()
gen double y = rnormal()
gen double z = rnormal()
replace y = .5 * L.y + .2 * L2.y + .3 * x + rnormal() if _n > 2
replace z = .3 * L.y + .3 * L.z + rnormal() if _n > 1
gen double a_rather_long_variable_name = z + rnormal()
gen double y2 = y
replace y2 = . in 40
gen double y3 = y2
replace y3 = . in 60
"#;

const VARSOC: &str = "
varsoc y z
varsoc y z, maxlag(6) separator(2) level(50)
varsoc y z, level(99.9)
varsoc y z, lutstats exog(x L.x)
varsoc y2 z, noconstant
varsoc y3 z, noconstant exog(x)
varsoc D.y L.z if t > tq(1995q1), maxlag(2)
varsoc y z, exog(x a_rather_long_variable_name L.x L2.x L3.x L.a_rather_long_variable_name L2.a_rather_long_variable_name)
capture varsoc y z, maxlag(1)
display _rc
capture varsoc y z, level(5)
display _rc
quietly regress y z
capture varsoc
display _rc
quietly var y z if t < tq(2005q1), lags(1/3) exog(x)
varsoc, separator(1)
quietly var y z, noconstant
varsoc, estimates(.)";

const VARSOC_AFTER_VAR: &str = "
quietly var y z if t < tq(2005q1), lags(1/3) exog(x)
quietly varsoc, maxlag(5)
display r(N) r(mlag) r(exog) el(r(stats), 6, 7)
quietly varsoc, exog(D.x)
display r(N) r(mlag) r(exog) el(r(stats), 4, 7)
quietly varsoc, noconstant
display r(N) r(mlag) r(exog) el(r(stats), 4, 7)
quietly varsoc if t > tq(1995q1)
display r(N) r(mlag) r(exog) el(r(stats), 4, 7)
quietly varsoc y2 z, estimates(.)
display r(N) r(mlag) r(endog) el(r(stats), 4, 7)
capture varsoc x z, estimates(.)
display _rc
capture varsoc, exog(z)
display _rc
generate double level = 1e5 + x
quietly varsoc y z, maxlag(2) noconstant exog(level)
display r(N) r(mlag) r(exog) el(r(stats), 3, 7)
quietly varsoc y z in 1/15, noconstant exog(x)
display r(N) r(mlag) r(exog) el(r(stats), 5, 7)
quietly varsoc y z, maxlag(2) exog(L3.y x)
display r(N) r(mlag) r(exog) el(r(stats), 3, 7)
quietly var y z, lags(1/2) exog(L4.y) lutstats
quietly varsoc
display r(N) r(mlag) r(exog) el(r(stats), 3, 7)
quietly var y z, lags(1)
capture varsoc
display _rc
set level 50
varsoc, maxlag(4)";
