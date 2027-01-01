//! `anova` with covariates in many rows, where each cell of the factors takes part in the fit with a
//! few rows: empty cells, nested terms, a covariate that is constant in some cells, and large means.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

#[test]
fn anova_with_covariates_in_many_rows() {
    let script = r#"
clear
set seed 9
set obs 6000
generate byte g = ceil(30 * runiform())
generate byte h = ceil(3 * runiform())
generate double x = rnormal()
generate double year = 2000 + mod(_n, 20)
generate double part = cond(g < 6, 1, x)
generate double twice = 2 * x + 1
generate byte w = ceil(3 * runiform())
generate double y = 1000 + x / 3 + g / 20 + h * x / 10 + rnormal()
drop if g == 3 & h == 1
program keep_results
    matrix all = nullmat(all) \ (e(N), e(df_m), e(df_r), e(mss), e(rss), e(F), ///
        e(df_1), e(ss_1), e(F_1), e(df_2), e(ss_2), e(F_2), e(df_3), e(ss_3), e(F_3), ///
        e(df_4), e(ss_4), e(F_4), e(df_5), e(ss_5), e(F_5))
end
quietly anova y g##h c.x
keep_results
quietly anova y g##h c.x, sequential
keep_results
quietly anova y g##c.x h [fw=w]
keep_results
quietly anova y g##h c.x c.twice
keep_results
quietly anova y h / g|h c.part
keep_results
quietly anova y g##h c.year
keep_results
quietly anova y g##h c.x if h != 2 | w == 1, noconstant
keep_results
quietly anova y g##h c.x [aw=w]
keep_results
quietly test g h
matrix all = all \ (r(df), r(df_r), r(F), r(p), r(ss), r(rss), J(1, 15, 0))
predict double fit
predict double error, stdp
matrix b = e(b)'
matrix all = vec(all)
keep in 1/60
keep fit error
svmat double all
svmat double b
"#;
    let case = DiffCase::new("anova_with_covariates_in_many_rows", script.to_string())
        .compare_dataset(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{}: {err}", case.case_id));
}

/// Rows weighted by their precision, over many powers of ten: one with a huge value and almost no
/// weight is the first of its cell, and then the last.
#[test]
fn anova_with_covariates_and_uncertain_rows() {
    let script = r#"
clear
set seed 5
set obs 6000
generate byte g = 1 + mod(_n - 1, 25)
generate byte h = 1 + mod(floor((_n - 1) / 25), 3)
generate double sd = cond(mod(_n, 7), 1 + g / 10, 10^(1 + mod(_n, 9)))
quietly replace sd = 1e16 in 1
quietly replace sd = 1e8 in 2
generate double x = sd * rnormal()
generate double y = 5 + g / 5 - h / 2 + 3 * x + sd * rnormal()
generate back = -_n
program keep_results
    matrix all = nullmat(all) \ (e(N), e(df_m), e(df_r), e(mss), e(rss), e(F), ///
        e(df_1), e(ss_1), e(F_1), e(df_2), e(ss_2), e(F_2), e(df_3), e(ss_3), e(F_3), ///
        e(df_4), e(ss_4), e(F_4))
end
foreach round in first last {
    quietly anova y g##h c.x [aw=1/sd^2]
    keep_results
    matrix b_`round' = e(b)'
    quietly anova y h g##c.x [aw=1/sd^2]
    keep_results
    sort back
}
matrix all = vec(all)
keep in 1/108
keep g
svmat double all
svmat double b_first
svmat double b_last
"#;
    let case = DiffCase::new(
        "anova_with_covariates_and_uncertain_rows",
        script.to_string(),
    )
    .compare_dataset(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{}: {err}", case.case_id));
}
