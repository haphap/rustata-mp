//! `pca` and `factor` of more variables than fit into one block of rotations.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

#[test]
fn components_and_factors_of_many_variables() {
    let script = r#"
clear
set seed 3
set obs 400
generate double a = rnormal()
generate double b = rnormal()
forvalues i = 1/27 {
    generate double v`i' = a * runiform() + b * runiform() + (1 + `i' / 9) * rnormal()
}
quietly pca v*, components(4)
matrix values = e(Ev)'
matrix loadings = e(L)
quietly factor v*, ipf factors(2)
matrix values = values, e(Ev)'
matrix loadings = loadings, e(L), e(Psi)'
quietly factor v*, pcf factors(3)
matrix values = values, e(Ev)'
matrix loadings = loadings, e(L)
clear
svmat double values
svmat double loadings
"#;
    let case = DiffCase::new(
        "components_and_factors_of_many_variables",
        script.to_string(),
    )
    .compare_dataset(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{}: {err}", case.case_id));
}
