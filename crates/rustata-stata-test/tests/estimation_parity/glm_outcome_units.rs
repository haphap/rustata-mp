//! `glm` for the same outcome in other units, such as an income in dollars or in billions: only the
//! units of the coefficients and of their standard errors may change.

use rustata_kernel::StataSession;
use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

/// `units CALL` runs a fit for `y` times `$UNIT` and leaves the row `ROW`: the numbers without a unit,
/// then the coefficients and standard errors over that unit to the power of `$POWER`.
const DATA: &str = r"
clear
set obs 300
gen int id = _n
gen int firm = mod(_n, 30) + 1
gen byte k = mod(_n, 4)
gen double x = mod(_n * 37, 101) / 10
gen double z = mod(_n * 53, 89) / 7 - 5
gen double noise = mod(_n * 7919, 997) / 997 - .5
gen double copy = 3 * x - z + 2e-6 * noise
gen byte w = 1 + mod(_n * 11, 5)
gen double base = 1300 + 12 * x - 7 * z + 20 * k + 170 * noise
gen double part = mod(_n * 17, 23)
gen double y = .
gen double off = .
program define units
    quietly replace y = base * $UNIT
    quietly replace off = part * $UNIT
    mat START = (12 * $UNIT, -7 * $UNIT, 1330 * $UNIT)
    mat colnames START = x z _cons
    quietly `0'
    mat ROW = (e(rank), e(df_m), e(chi2), e(p), e(N))
    local terms = colsof(e(b))
    forvalues j = 1/`terms' {
        mat ROW = (ROW, el(e(b), 1, `j') / $UNIT^$POWER, sqrt(el(e(V), `j', `j')) / $UNIT^$POWER)
    }
    forvalues j = 1/`=colsof(ROW)' {
        if missing(ROW[1, `j']) mat ROW[1, `j'] = -9
    }
end
global POWER 1
";

const FITS: &str = "glm y x z
glm y x z, vce(oim)
glm y x z, vce(eim)
glm y x z, vce(robust)
glm y x z, vce(cluster firm)
glm y x z, vce(opg)
glm y x z [aw=w]
glm y x z [fw=w]
glm y x z [pw=w]
glm y x z [iw=w]
glm y x z [aw=w], vce(cluster firm)
glm y x z [pw=w], vce(eim)
glm y x z, scale(x2)
glm y x z, technique(bfgs)
glm y x i.k
glm y x i.k, vce(robust)
glm y x z, noconstant
glm y";

/// The model is the same in all units in which Stata's own limits do no harm.
#[test]
fn glm_outcomes_in_moderate_units() {
    let mut lines = vec![DATA.to_string()];
    for unit in ["1e-6", "1", "1e6"] {
        lines.push(format!("global UNIT {unit}"));
        for fit in FITS.lines().chain(["glm y x z, offset(off)"]) {
            lines.push(format!(
                "units {fit}\nmat ROW = (ROW, J(1, 18 - colsof(ROW), 0))\nmat ALL = (nullmat(ALL) \\ ROW)"
            ));
        }
    }
    let case = DiffCase::new("glm_outcomes_in_moderate_units", lines.join("\n"))
        .require_matrices(["ALL"])
        .tolerances(1e-7, 1e-7);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("parity failed: {e:?}"));
}

/// Where the first steps converge with all terms, large outcomes give what they give in Stata. The start
/// alone would lose terms here.
#[test]
fn glm_steps_that_converge_for_a_large_outcome() {
    let mut lines = vec![DATA.to_string(), "gen double far = 0".into()];
    for (unit, level, options) in [
        (
            "1e4",
            0,
            "family(igaussian) link(identity) technique(bfgs) from(START)",
        ),
        (
            "1e8",
            900,
            "family(gaussian) link(identity) technique(bfgs) offset(far)",
        ),
        (
            "1e8",
            900,
            "family(gaussian) link(identity) technique(dfp) offset(far)",
        ),
        ("1e8", 900, "family(gaussian) link(identity) offset(far)"),
    ] {
        lines.push(format!(
            "global UNIT {unit}
quietly replace far = ({level} + 90 * x) * $UNIT
units glm y x z, {options}
mat ALL = (nullmat(ALL) \\ ROW)"
        ));
    }
    let case = DiffCase::new(
        "glm_steps_that_converge_for_a_large_outcome",
        lines.join("\n"),
    )
    .require_matrices(["ALL"])
    .tolerances(1e-4, 1e-4);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("parity failed: {e:?}"));
}

fn run(session: &mut StataSession, script: &str) {
    if let Err(error) = session.run_script(script) {
        panic!("{error:?} in\n{script}");
    }
}

/// `fit` in `units` gives the row that it gives for the outcome as it is.
fn assert_same_model(session: &mut StataSession, fit: &str, power: &str, units: &[&str]) {
    run(
        session,
        &format!("global POWER {power}\nglobal UNIT 1\nunits {fit}\nmat ONE = ROW"),
    );
    for unit in units {
        run(session, &format!("global UNIT {unit}\nunits {fit}"));
        let check = "forvalues j = 1/`=colsof(ONE)' {
            assert reldif(ROW[1, `j'], ONE[1, `j']) < 1e-6
            assert abs(ROW[1, `j'] - ONE[1, `j']) <= 1e-6 * abs(ONE[1, `j']) + 1e-12
        }";
        if let Err(error) = session.run_script(check) {
            panic!("{fit} in units of {unit}: {error:?}");
        }
    }
}

/// GitHub #69, an approved difference from Stata: 19.5 drops terms from `e(V)` for outcomes from about
/// 1e12 on, with return code 0, because the limits of its matrix inverse have a fixed size. The proof is
/// that the outcome in other units is the same model.
#[test]
fn glm_with_a_large_outcome_keeps_its_standard_errors() {
    let mut session = StataSession::new(std::env::temp_dir());
    run(&mut session, DATA);
    let large = ["1e8", "1e9", "1e10", "1e12", "1e15"];
    for fit in FITS.lines() {
        assert_same_model(&mut session, fit, "1", &large);
    }
    assert_same_model(&mut session, "glm y i.k##c.x z, vce(robust)", "1", &large);
}

/// GitHub #69: the steps of the optimizer meet the same limits. Fits that need steps ended far from the
/// maximum, or at it after 300 steps, with `e(converged)` = 0, or in r(430).
#[test]
fn glm_with_a_large_outcome_converges() {
    let mut session = StataSession::new(std::env::temp_dir());
    run(&mut session, DATA);
    for (fit, power) in [
        ("glm y x z, offset(off)", "1"),
        ("glm y x z [aw=w], offset(off) vce(cluster firm)", "1"),
        ("glm y x z, from(_cons=0)", "1"),
        ("glm y x z, link(power 1)", "1"),
        ("glm y x z, link(power 2)", "2"),
        ("glm y x z, family(gamma) link(identity)", "1"),
        (
            "glm y x z [pw=w], family(gamma) link(identity) vce(robust)",
            "1",
        ),
        ("glm y x z, family(igaussian) link(identity)", "1"),
    ] {
        let fit = format!("{fit} nrtolerance(1e-10)");
        for unit in ["1", "1e4", "1e9", "1e12", "1e15"] {
            assert_same_model(&mut session, &fit, power, &[unit]);
            run(&mut session, "assert e(converged) == 1");
        }
    }
}

/// GitHub #69: fits that stop sooner find the same maximum, as close as their steps come to it. Their
/// dispersion can be that of a step before, which is up to 1 % off for the outcome as it is. In Stata
/// `bfgs` and `dfp` end in r(430) here, and `nonrtolerance` at other coefficients.
#[test]
fn glm_with_a_large_outcome_and_loose_steps() {
    let mut session = StataSession::new(std::env::temp_dir());
    run(&mut session, DATA);
    for options in [
        "family(igaussian) link(identity) technique(bfgs)",
        "family(igaussian) link(identity) technique(dfp)",
        "family(igaussian) link(identity) from(START)",
        "family(gamma) link(identity) nonrtolerance",
        "offset(off) nonrtolerance",
        "offset(off) technique(bfgs)",
        "family(gamma) link(identity) technique(dfp) from(START)",
    ] {
        for unit in ["1", "1e12", "1e15"] {
            let fit = format!(
                "global UNIT {unit}
units glm y x z, {options}
if $UNIT == 1 mat ONE = ROW
assert e(converged) == 1 & e(rank) == 3
assert mreldif(ROW, ONE) < 3e-2"
            );
            run(&mut session, &fit);
        }
    }
}

/// An exact fit and one without degrees of freedom have no dispersion: r(430) as in Stata, and no missing
/// values in `e(V)`.
#[test]
fn glm_with_a_large_outcome_and_no_dispersion() {
    let mut session = StataSession::new(std::env::temp_dir());
    run(&mut session, DATA);
    run(
        &mut session,
        "quietly keep in 1/50
quietly replace x = _n / 10
quietly replace off = .1 * x * 1e12
quietly replace y = 1e14
capture glm y x, offset(off) technique(bfgs)
assert _rc == 430
quietly keep in 1/4
quietly replace y = (100 + 50 * _n + 7 * mod(_n, 2)) * 1e12
mat S = (0, 55e12, 105e12, 155e12, 150e12)
mat colnames S = 1b.id 2.id 3.id 4.id _cons
capture glm y i.id, family(gamma) link(identity) from(S) technique(bfgs)
assert _rc == 430",
    );
}

/// GitHub #69: what reads the results of such a fit.
#[test]
fn postestimation_after_glm_with_a_large_outcome() {
    let mut session = StataSession::new(std::env::temp_dir());
    run(&mut session, DATA);
    for unit in ["1", "1e12"] {
        let readers = format!(
            "global UNIT {unit}
capture drop xb se
units glm y x i.k, vce(robust)
predict double xb, xb
predict double se, stdp
summarize se, meanonly
mat NOW = (r(mean) / $UNIT, r(max) / $UNIT)
test x 2.k
mat NOW = (NOW, r(chi2), r(df))
lincom x - 2.k
mat NOW = (NOW, r(estimate) / $UNIT, r(se) / $UNIT)
margins k
mat NOW = (NOW, el(r(V), 1, 1) / $UNIT^2, el(r(V), 4, 4) / $UNIT^2)
if $UNIT == 1 mat ONE = NOW
forvalues j = 1/8 {{
    assert NOW[1, `j'] != 0 & reldif(NOW[1, `j'], ONE[1, `j']) < 1e-6
}}"
        );
        run(&mut session, &readers);
    }
}

/// A term that the others do not identify goes in every unit, and always the same one.
#[test]
fn glm_with_a_large_outcome_still_drops_collinear_terms() {
    let mut session = StataSession::new(std::env::temp_dir());
    run(&mut session, DATA);
    for terms in ["x z copy", "x z c.x#c.x i.k i.firm"] {
        let fit = format!("glm y {terms}");
        run(&mut session, &format!("global UNIT 1\nunits {fit}"));
        run(&mut session, "assert e(rank) < colsof(e(b))");
        assert_same_model(&mut session, &fit, "1", &["1e6", "1e9", "1e12", "1e15"]);
    }
}
