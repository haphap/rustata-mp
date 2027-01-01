//! Comparisons of many means with one control or with each other.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

#[test]
fn comparisons_of_means_in_groups_of_different_sizes() {
    let script = r#"
clear
set seed 4
set obs 90
generate byte g = cond(_n <= 6, _n, 1 + mod(_n, 7))
generate double y = g / 3 + rnormal()
foreach method in duncan snk tukey {
    quietly pwmean y, over(g) mcompare(`method') effects level(90)
    matrix all = nullmat(all) \ r(table_vs)'
}
* Two degrees of freedom
quietly pwmean y in 1/9 if g < 7, over(g) mcompare(tukey) effects
matrix all = all \ r(table_vs)'
quietly anova y g
quietly pwcompare g, mcompare(tukey) effects
matrix all = all \ r(table_vs)'
clear
svmat double all, names(col)
"#;
    let case = DiffCase::new(
        "comparisons_of_means_in_groups_of_different_sizes",
        script.to_string(),
    )
    .compare_dataset(true)
    .tolerances(1e-7, 1e-7);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{}: {err}", case.case_id));
}

/// The critical value of Stata is 4e-5 away from the exact one here, and that of Rustata 2e-14.
#[test]
fn comparisons_of_means_with_a_control() {
    let script = r#"
clear
set seed 4
set obs 90
generate byte g = mod(_n, 6)
generate double y = g / 5 + rnormal()
quietly pwmean y, over(g) mcompare(dunnett) effects
matrix all = r(table_vs)'
clear
svmat double all, names(col)
"#;
    let case = DiffCase::new("comparisons_of_means_with_a_control", script.to_string())
        .compare_dataset(true)
        .tolerances(5e-4, 1e-4);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{}: {err}", case.case_id));
}
