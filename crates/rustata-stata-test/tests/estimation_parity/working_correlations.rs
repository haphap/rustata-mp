//! Correlations within the panels of population-averaged models.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

/// Posts the return code of `fits`, one of the working correlations, a coefficient and its standard
/// error for each of the `shapes` (panels, rows of each) and `errors` (names and how to get them from
/// `u`, the same in a panel, and `e`, whose mean in the panel is `m`).
fn case(name: &str, shapes: &str, errors: &[(&str, &str)], fits: &[&str]) -> DiffCase {
    case_with(name, shapes, "rnormal()", errors, fits)
}

/// [`case`] with another regressor `x`.
fn case_with(
    name: &str,
    shapes: &str,
    x: &str,
    errors: &[(&str, &str)],
    fits: &[&str],
) -> DiffCase {
    let errors: String = (errors.iter())
        .map(|(name, exp)| format!("quietly generate double {name} = {exp}\n"))
        .collect();
    let fits: String = (fits.iter())
        .map(|fit| {
            format!(
                "capture {fit}\nlocal rc = _rc\n\
                 if `rc' == 0 {{\nmatrix R = e(R)\n\
                 post `all' (`rc') (rowsof(R)) (R[2,1]) (_b[x]) (_se[x])\n}}\n\
                 else post `all' (`rc') (.) (.) (.) (.)\n"
            )
        })
        .collect();
    let script = format!(
        r#"
tempname all
tempfile results
postfile `all' double(rc size r b se) using "`results'"
foreach shape in {shapes} {{
    clear
    set seed 7
    quietly set obs `=word("`shape'", 1)'
    generate long id = _n
    generate double u = rnormal()
    quietly expand `=word("`shape'", 2)'
    bysort id: generate int time = _n
    generate double x = {x}
    generate double e = rnormal()
    bysort id: egen double m = mean(e)
    {errors}
    quietly xtset id time
    {fits}
}}
postclose `all'
use "`results'", clear
"#
    );
    DiffCase::new(name, script).compare_dataset(true)
}

fn run(case: &DiffCase) {
    run_case_from_env(case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{}: {err}", case.case_id));
}

/// Stata takes the estimate of the correlation as it is, next to its limits, too.
#[test]
fn correlations_next_to_their_limits() {
    let errors = [
        ("low", "e - 0.99 * m"),
        ("high", "u + 0.01 * e"),
        ("higher", "u + 0.0003 * e"),
    ];
    let fits = [
        "xtgee low x, corr(exchangeable)",
        "xtgee high x, corr(exchangeable)",
        "xtgee higher x, corr(exchangeable)",
        "xtgee higher x if id < 21, corr(ar1)",
    ];
    let shapes = r#""20 5" "8 40" "60 2" "3 200""#;
    run(&case("correlations_next_to_their_limits", shapes, &errors, &fits).tolerances(1e-7, 1e-4));
}

/// The estimate of the first step is above one, those of the later ones are not. Stata goes on then
/// with the observations that fit to each other.
#[test]
fn a_first_step_without_a_correlation() {
    let errors = [
        ("y", "1 + 0.01 * x + u + 0.03 * e"),
        ("w", "1 + 0.1 * x + u + 0.01 * time * e"),
        ("low", "e - 1.03 * m"),
    ];
    let fits = [
        "xtgee y x, corr(ar1)",
        "xtgee y x i.time, corr(ar1)",
        "xtgee y x, corr(ar1) vce(robust)",
        "xtgee w x, corr(ar1)",
        "xtgee low x, corr(exchangeable)",
        "xtgee low x, corr(unstructured)",
    ];
    let shapes = r#""40 3""#;
    run(&case("a_first_step_without_a_correlation", shapes, &errors, &fits).tolerances(1e-7, 1e-4));
}

/// Without variation within the panels, there is no such correlation.
#[test]
fn correlations_beyond_their_limits() {
    let errors = [("low", "e - m"), ("y", "u"), ("d", "u > 0")];
    let fits = [
        "xtgee low x, corr(exchangeable)",
        "xtgee y x, corr(exchangeable)",
        "xtgee y x, corr(ar1)",
        "xtlogit d x, pa",
        "xtprobit d x, pa",
    ];
    let shapes = r#""20 5" "12 10" "8 40""#;
    run(&case("correlations_beyond_their_limits", shapes, &errors, &fits).tolerances(1e-7, 1e-4));
}

/// Longer than the panels whose correlation is inverted as a matrix.
#[test]
fn correlations_in_long_panels() {
    let errors = [
        ("y", "1 + x + 0.5 * u + e"),
        ("d", "y > 1"),
        ("c", "rpoisson(exp(0.3 * x + 0.2 * u))"),
    ];
    let fits = [
        "xtgee y x, corr(independent)",
        "xtgee y x, corr(exchangeable) vce(robust)",
        "xtgee y x if e < 1.5, corr(ar1) force",
        "xtlogit d x, pa",
        "xtprobit d x if time > 10 * id, pa corr(ar1)",
        "xtpoisson c x, pa",
    ];
    let shapes = r#""12 60" "5 170""#;
    run(&case("correlations_in_long_panels", shapes, &errors, &fits).tolerances(1e-6, 1e-5));
}

/// A huge first value in two panels, and a correlation of nearly zero with it: the later values, which
/// alone say something about `x`, keep their digits.
#[test]
fn correlations_beside_a_huge_value() {
    let huge = "(id == 1) - (id == 2)";
    let errors = [
        ("y", format!("cond(time == 1, 1e10 * ({huge}), x + e)")),
        ("far", format!("cond(time == 1, 1e12 * ({huge}), x + e)")),
    ];
    let errors: Vec<_> = (errors.iter().map(|(name, exp)| (*name, exp.as_str()))).collect();
    let fits = [
        "xtgee y x, corr(exchangeable) noconstant",
        "xtgee far x, corr(exchangeable) noconstant vce(robust)",
        "xtgee y x, corr(ar1) noconstant",
        "xtgee far x, corr(ar1) noconstant vce(robust)",
    ];
    let (shapes, x) = (r#""10 48" "10 49" "6 150""#, "rnormal() * (time > 1)");
    let case = case_with(
        "correlations_beside_a_huge_value",
        shapes,
        x,
        &errors,
        &fits,
    );
    run(&case.tolerances(1e-7, 1e-4));
}
