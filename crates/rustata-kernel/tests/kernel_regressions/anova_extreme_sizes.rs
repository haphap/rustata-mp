//! `anova` with covariates in many rows, where a value is of an extreme size or has almost no weight.

use rustata_kernel::{StataSession, session::StataScalar};

/// Every cell of `g` and `h` has many rows, so that a few rows can stand for it.
const DATA: &str = "clear
set seed 4003
set obs 6000
gen byte g = mod(_n - 1, 25) + 1
gen byte h = mod(floor((_n - 1) / 25), 3) + 1
gen double z = rnormal()
gen double y = 5 + 0.1 * g + h + 2 * z + rnormal()
gen int k = ceil(_n / 75)
gen int back = -_n
";

/// Runs the lines and compares scalars with `wanted`, as shares of their value.
fn check(script: &str, wanted: &[(&str, f64)]) {
    let mut session = StataSession::new(std::env::temp_dir());
    let mut script = format!("{DATA}{script}\n");
    for (at, (result, _)) in wanted.iter().enumerate() {
        script += &format!("scalar result_{at} = {result}\n");
    }
    session
        .run_script(&script)
        .unwrap_or_else(|err| panic!("{script}: {err}"));
    for (at, (result, value)) in wanted.iter().enumerate() {
        match session.scalar(&format!("result_{at}")) {
            Some(StataScalar::Float(v)) if (v - value).abs() <= 1e-10 * value.abs() => {}
            other => panic!("{script}{result} is {other:?} and not {value}"),
        }
    }
}

/// A very uncertain row, weighted by its precision, takes no digits from the others, whether it is the
/// first or the last of its cell.
#[test]
fn an_uncertain_row_takes_no_digits_from_its_cell() {
    for order in ["", "sort back"] {
        let script = format!(
            "gen double w = cond(_n == 1, 1e-32, 1)
quietly replace z = 1e16 in 1
quietly replace y = 1e16 in 1
{order}
quietly anova y g##h c.z [aw=w]
matrix b = e(b)"
        );
        check(
            &script,
            &[
                ("e(df_m)", 75.0),
                ("e(mss)", 30451.0457243592),
                ("e(rss)", 5741.81431209905),
                ("e(ss_1)", 3349.00603476300),
                ("e(ss_3)", 44.6918725693),
                ("e(ss_4)", 22963.6557121769),
                ("b[1, 103]", -0.447692653053),
                ("b[1, 104]", 2.00770995257238),
            ],
        );
    }
}

/// Values whose squares are too large or too small for a number keep their variation within a cell.
#[test]
fn sizes_whose_squares_are_no_numbers_keep_their_variation() {
    let large = "gen double x = cond(g == 2, 1e152 * h * h + cond(k <= 40, 1e154, -1e154), cond(g > 2, z, 0))
quietly anova y g h g#c.x";
    check(
        large,
        &[
            ("e(df_m)", 49.0),
            ("e(df_3)", 23.0),
            ("e(mss)", 28809.8010215423),
            ("e(rss)", 7390.63080519206),
            ("e(ss_3)", 21522.2204280309),
            ("e(F_1)", 106.770645222473),
        ],
    );
    let in_one_cell = "quietly drop if g == 1 & h == 1 & k > 2
gen double x = cond(g == 1 & h == 1, cond(k == 1, 1e155, -1e155), z)
quietly anova y g##h c.x";
    check(
        in_one_cell,
        &[
            ("e(df_m)", 74.0),
            ("e(df_4)", 0.0),
            ("e(mss)", 7169.71755033561),
            ("e(rss)", 28422.6658349278),
        ],
    );
    let small = "quietly drop if g == 2 & k > 2
gen double x = cond(g == 2, cond(k == 1, 1e-165, -1e-165), 0)
quietly anova y g##h g#c.x c.z, dropemptycells
matrix b = e(b)
local names : colfullnames b
scalar kept = strpos(\"`names'\", \"2o.g#co.x\") > 0";
    check(
        small,
        &[
            ("e(df_m)", 75.0),
            ("e(mss)", 29189.0527531998),
            ("e(rss)", 5500.98240260512),
            ("kept", 1.0),
        ],
    );
}

/// A design whose squares are no numbers is refused, whatever a few rows for each cell would give.
#[test]
fn a_design_with_squares_that_are_no_numbers_is_refused() {
    let script = "gen double x = cond(g == 2, cond(k <= 40, 1e154, -1e154), z)
capture anova y g##h##c.x if g != 2 | k == 40 | k == 41
scalar code = _rc";
    check(script, &[("code", 498.0)]);
}

/// A product of two covariates that is too large in one cell leaves the other cells alone.
#[test]
fn a_product_that_is_no_number_stays_in_its_cell() {
    let script = "gen double u = cond(g == 1, 1e200, rnormal())
quietly replace z = 1e200 if g == 1
quietly replace y = y + u * z if g > 1
quietly anova y g##h g#c.u#c.z";
    check(
        script,
        &[
            ("e(df_m)", 98.0),
            ("e(df_4)", 24.0),
            ("e(mss)", 12776.0845613034),
            ("e(rss)", 28396.9348571633),
        ],
    );
}
