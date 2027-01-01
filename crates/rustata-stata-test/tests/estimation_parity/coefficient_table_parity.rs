//! The printed table of coefficients, compared with Stata's as text: which rows have a test, the
//! kind of limits, the names of equations and factor levels, small numbers, and the header of
//! `xtreg`.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

const DATA: &str = "
clear all
set obs 200
generate id = ceil(_n / 10)
generate t = mod(_n - 1, 10) + 1
generate double x = mod(_n * 7, 13) / 3
generate double z = mod(_n * 5, 11) / 2 - x / 5
generate double w = 1 + mod(_n, 4)
generate double u = mod(id * 7, 9) / 3
generate double e = mod(_n * 17, 23) / 5 - 2
generate double y = 1 + .5 * x - .25 * z + u + e
generate byte rare = _n <= 5
generate byte b = (x - z / 2 + u - 1 + e * 1.7) > 1
generate byte o = 1 + (y > 2) + (y > 4)
generate byte g = 1 + mod(_n * 3, 7) / 3
generate double small = 1e-9 * x + 1e-10 * e
generate byte arm = mod(ceil(_n / 4), 3)
label define arm 0 \"control group\" 1 \"low\" 2 \"high dose\"
label values arm arm
generate byte binary_treatment_indicator = mod(_n, 2)
generate byte binary_treatment_indicatox = mod(ceil(_n / 2), 2)
generate psu = mod(id - 1, 4) + 1
generate str = ceil(id / 5)
svyset psu [pw = w], strata(str)
xtset id t
";

/// Both engines must print the same tables for `calls`, one command per line. The lines of a table
/// have a `|`, or a `+` in a rule; headers and iterations are not compared.
#[track_caller]
fn printed(id: &str, calls: &str) {
    printed_lines(id, calls, "[|]|-[+]-", "");
}

/// Both engines must print the same lines among those that match `kept`, after the command `then`.
#[track_caller]
fn printed_lines(id: &str, calls: &str, kept: &str, then: &str) {
    let show = format!("{DATA}\nprogram show\nset linesize 80\n{calls}\nend\n");
    let case = DiffCase::new(
        format!("coefficient_table_{id}"),
        format!(
            "quietly run show.do
log using shown.txt, text replace
noisily show
log close
clear
quietly infix str80 line 1-80 using shown.txt
keep if regexm(line, \"{kept}\")
{then}
* @OBSERVE
"
        ),
    )
    .with_input_file("show.do", show.into_bytes())
    .compare_dataset(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{id}: Stata and Rustata must print the same: {err}"));
}

#[test]
fn proportions_have_no_test_and_limits_on_the_logit_scale() {
    printed(
        "proportions",
        "
proportion rare
proportion rare, over(g)
proportion rare, citype(normal)
proportion rare [pw = w], level(90)
svy: proportion rare
",
    );
}

#[test]
fn variances_have_no_test_and_limits_on_the_log_scale() {
    printed(
        "variances",
        "
tobit y x, ll(3)
metobit y x || id:, ll(2)
",
    );
}

/// The two programs stop at estimates that differ in the seventh digit, so four decimals count,
/// without the spaces before them.
#[test]
fn mixed_has_a_table_of_its_own_for_the_random_effects() {
    let fits = "mixed y x || id:\nmixed, stddeviations\nmixed y x || id:, vce(robust)";
    let short =
        r#"replace line = ustrregexra(stritrim(line), "([.][0-9][0-9][0-9][0-9])[0-9]+", "\$1")"#;
    printed_lines("mixed", fits, "[|]|-[+]-", short);
}

#[test]
fn xtreg_headers_have_the_fit_and_the_test_of_the_coefficients() {
    printed_lines(
        "xtreg",
        "
xtreg y x z, fe vce(cluster id)
xtreg y x z, re
xtreg y x z, be
",
        "Within|Between|Overall|F\\(|chi2|corr|Number",
        "",
    );
}

#[test]
fn equations_have_a_heading() {
    printed(
        "equations",
        "
mlogit o x z
sureg (y x) (z x t)
ologit o x
",
    );
}

#[test]
fn long_factor_names_and_small_numbers() {
    printed(
        "names",
        "
regress small x z, noheader
regress y i.binary_treatment_indicator##i.binary_treatment_indicatox i.arm##c.x, noheader
",
    );
}

#[test]
fn time_ratios_and_zero_means() {
    printed(
        "ratios",
        "
quietly stset t, failure(b)
streg x, distribution(weibull) time tr
streg, nocoef
streg, nocoef noheader
bootstrap, reps(5) seed(1): streg x, distribution(weibull) time tr
generate double zero = (g > 1) * x
generate double some = w * (g > 1)
mean zero, over(g)
total zero y
svyset psu [pw = some]
svy: mean x, over(g)
",
    );
}

/// Empty cells are those of the fit, whatever has happened to the data.
#[test]
fn replays_after_the_data_have_changed() {
    printed(
        "replays",
        "
drop if g == 2 & arm == 1
regress y i.g##c.x, noheader base
regress y i.g##i.arm, noheader
replace g = 9
regress, noheader
keep if arm == 0
regress, noheader
",
    );
}

#[test]
fn xtreg_headers_after_a_bootstrap_have_a_wald_test() {
    printed_lines(
        "xtreg_bootstrap",
        "
xtreg y x z, fe vce(bootstrap, reps(6) seed(1))
xtreg y x z, be vce(bootstrap, reps(6) seed(1))
",
        "Within|Wald|corr|sd\\(",
        "",
    );
}

/// The empty cells of a fit are its own, not those of the fit before it, and a table on screen does
/// not change what `_ms_display` finds in the results.
#[test]
fn notes_of_one_fit_after_another() {
    let mut calls = "
generate byte cell = g == 2 & arm == 1
generate byte late = t > 5
regress y 2.g i.g if g != 2, noheader
NOTES
bysort late: regress y i.g##i.arm if !(cell & late), noheader
NOTES
bysort late: regress y 2.g i.g if g != 2 | !late, noheader
NOTES
"
    .to_string();
    for (more, rows) in [("", ""), ("", "if !cell"), ("cell", "")] {
        let fit = format!("logit b {more} i.g##i.arm {rows}\nNOTES\n");
        calls += &format!("quietly {fit}{fit}");
    }
    let notes = "forvalues j = 1/`=colsof(e(b))' {
    quietly _ms_display, element(`j') matrix(e(b))
    if !inlist(\"`r(note)'\", \"\", \"(base)\") display \"| `j' `r(note)'\"
}";
    let calls = calls.replace("NOTES", notes);
    printed_lines("notes", &calls, "[|].*[(](empty|omitted)", "");
}
