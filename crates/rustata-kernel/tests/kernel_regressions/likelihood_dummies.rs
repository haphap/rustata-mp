//! Likelihood models with hundreds of dummies, whose information matrix is inverted in blocks.

use rustata_kernel::StataSession;

fn run(script: &str) {
    StataSession::new(".")
        .run_script(script)
        .unwrap_or_else(|e| panic!("{e}"));
}

const DATA: &str = r#"
set seed 73
set obs 9000
generate int g = mod(_n, 300)
generate double x = rnormal()
generate y = rpoisson(exp(mod(g, 7) / 5 + x / 4))
generate byte d = mod(floor(_n / 300) * 7 + g, 30) < 4 + mod(g, 11) * 2
generate byte clus = floor(10 * runiform())
"#;

/// With one parameter per group the estimates and their variances are known.
#[test]
fn a_model_of_group_means_has_the_known_estimates_and_variances() {
    run(&format!(
        r#"{DATA}
bysort g: egen double total = total(y)
bysort g: egen double squares = total((y - total / 30)^2)
bysort g: egen double share = mean(d)
summarize total if g == 0, meanonly
scalar t0 = r(mean)
summarize squares if g == 0, meanonly
scalar q0 = r(mean)
summarize share if g == 0, meanonly
scalar p0 = r(mean)
foreach k in 1 5 160 299 {{
    foreach v in total squares share {{
        summarize `v' if g == `k', meanonly
        scalar `v'`k' = r(mean)
    }}
}}

foreach command in "poisson y i.g" "glm y i.g, family(poisson)" {{
    `command'
    assert e(converged) == 1 & e(rank) == 300
    matrix V = e(V)
    assert issymmetric(V)
    foreach k in 1 5 160 299 {{
        assert reldif(_b[`k'.g], ln(total`k' / t0)) < 1e-9
        assert reldif(_se[`k'.g]^2, 1 / total`k' + 1 / t0) < 1e-9
    }}
    assert reldif(V["y:5.g", "y:160.g"], 1 / t0) < 1e-9
}}
poisson y i.g, vce(robust)
assert e(rank) == 300
foreach k in 1 5 160 299 {{
    assert reldif(_se[`k'.g]^2, (squares`k' / total`k'^2 + q0 / t0^2) * 9000 / 8999) < 1e-9
}}
* This way goes through all cells.
scalar chi2 = e(chi2)
testparm i.g
assert reldif(r(chi2), chi2) < 1e-8 & r(df) == 299

logit d i.g
assert e(rank) == 300
foreach k in 1 5 160 299 {{
    assert reldif(_b[`k'.g], logit(share`k') - logit(p0)) < 1e-5
    assert reldif(_se[`k'.g]^2, 1 / (30 * share`k' * (1 - share`k')) + 1 / (30 * p0 * (1 - p0))) < 1e-5
}}
matrix b = e(b)
ologit d i.g
foreach k in 1 5 160 299 {{
    assert reldif(_b[`k'.g], b[1, `k' + 1]) < 1e-5
}}
assert reldif(-_b[/cut1], b[1, 301]) < 1e-5
probit d i.g
foreach k in 1 5 160 299 {{
    assert reldif(_b[`k'.g], invnormal(share`k') - invnormal(p0)) < 1e-5
}}
"#
    ));
}

/// The place of the dummies among the columns does not matter, nor does the way to the estimates.
#[test]
fn a_model_with_a_regressor_agrees_with_other_ways_to_it() {
    run(&format!(
        r#"{DATA}
xtset g
xtpoisson y x, fe
scalar b = _b[x]
foreach terms in "x i.g" "i.g x" "ibn.g x, noconstant" {{
    poisson y `terms'
    assert reldif(_b[x], b) < 1e-7
}}
poisson y x i.g, vce(cluster g)
scalar s = _se[x]
glm y i.g x, family(poisson) vce(cluster g)
assert reldif(_se[x], s) < 1e-8

* A variance from ten clusters has few dimensions, and there is no test of all coefficients.
poisson y x i.g, vce(cluster clus)
assert e(rank) == 9 & missing(e(chi2)) & e(N_clust) == 10

* Levels without a success leave the sample of `logit`.
replace d = 0 if inlist(g, 8, 210)
logit d x i.g
assert e(N) == 8940 & e(rank) == 299 & _b[210.g] == 0 & _se[210.g] == 0
scalar b = _b[x]
xtlogit d x, fe
assert abs(_b[x] - b) < _se[x]
"#
    ));
}

#[test]
fn models_with_one_more_parameter_agree_with_what_is_known() {
    run(&format!(
        r#"{DATA}
* Without a censored row these are the estimates of a regression.
generate double c = x + mod(g, 5) + rnormal()
regress c x i.g
scalar b = _b[x]
scalar v = e(rss) / e(N)
tobit c x i.g, ll(-1000)
assert reldif(_b[x], b) < 1e-9 & reldif(_b[/var(e.c)], v) < 1e-9
assert e(rank) == 302 & e(converged) == 1

* The means of the groups fit whatever the dispersion is.
generate many = rpoisson(exp(mod(g, 7) / 5) * rgamma(2, .5))
bysort g: egen double mean = mean(many)
nbreg many i.g
assert e(rank) == 301 & e(converged) == 1 & e(alpha) > .1
foreach k in 1 5 160 299 {{
    summarize mean if g == `k', meanonly
    assert reldif(_b[_cons] + _b[`k'.g], ln(r(mean))) < 1e-6
}}
"#
    ));
}

/// Groups with one row are fitted exactly. So in a robust variance the coefficients of ten such groups
/// follow from the constant and each other: the slopes have nine dimensions less.
#[test]
fn groups_with_one_row_do_not_count_in_a_robust_test() {
    run(&format!(
        r#"{DATA}
replace g = cond(_n <= 310, _n, 1 + mod(_n, 300))
replace y = y + 1
poisson y x i.g, vce(robust)
assert e(df_m) == 301
scalar b = _b[x]
scalar s = _se[x]
nbreg y x i.g, vce(robust)
assert reldif(_b[x], b) < 1e-8 & reldif(_se[x], s) < 1e-4
poisson y x i.g, vce(cluster g)
assert missing(e(chi2)) & reldif(_b[x], b) < 1e-8
"#
    ));
}

/// Without a count in the base group the estimates run to infinity. That is decided with all cells, for
/// the same random sample.
#[test]
fn a_model_that_starts_again_keeps_its_sample_and_the_random_numbers() {
    run(&format!(
        r#"{DATA}
replace y = 0 if g == 0
poisson y x i.g if g != 0
scalar ll = e(ll)
scalar b = _b[x]
poisson y x i.g
assert reldif(e(ll), ll) < 1e-6 & reldif(_b[x], b) < 1e-6

set seed 5
generate double u = runiform()
scalar next = runiform()
count if u < .9
scalar n = r(N)
foreach command in "poisson y x i.g" "logit d x i.g" "tobit y x i.g" {{
    local options = cond(strpos("`command'", "tobit"), ", ll(0)", "")
    set seed 5
    `command' if runiform() < .9 `options'
    assert runiform() == next
    count if e(sample) & u < .9
    assert r(N) == e(N) & (r(N) == n | "`e(cmd)'" == "logit")
}}
"#
    ));
}

/// `irls` stops where the deviance changes by less than a millionth, whatever its size. For groups that
/// run to infinity that takes one step after the other.
#[test]
fn reweighted_least_squares_have_the_known_estimates_and_number_of_steps() {
    run(&format!(
        r#"{DATA}
bysort g: egen double total = total(y)
bysort g: egen double hits = total(d)
foreach k in 0 1 5 160 299 {{
    foreach v in total hits {{
        summarize `v' if g == `k', meanonly
        scalar `v'`k' = r(mean)
    }}
}}
glm y i.g, family(poisson) irls
assert e(rank) == 300 & e(df_m) == 299
foreach k in 1 5 160 299 {{
    assert reldif(_b[`k'.g], ln(total`k' / total0)) < 1e-7
    assert reldif(_se[`k'.g]^2, 1 / total`k' + 1 / total0) < 1e-4
}}
glm d i.g, family(binomial) irls
foreach k in 1 5 160 299 {{
    assert reldif(_b[`k'.g], logit(hits`k' / 30) - logit(hits0 / 30)) < 1e-6
}}

* Groups without a count, and groups with every trial.
generate long trials = 10000
generate long many = cond(inrange(g, 1, 5), 0, round(trials * invlogit(x / 4 + mod(g, 7) / 5)))
replace many = trials if inrange(g, 6, 10)
foreach family in poisson "binomial trials" "nbinomial 1" {{
    glm many x i.g if !inrange(g, 1, cond("`family'" == "binomial trials", 10, 5)), family(`family') irls
    scalar b = _b[x]
    glm many x i.g, family(`family') irls
    assert reldif(_b[x], b) < 1e-5 & _b[3.g] < -9
    local steps = e(ic)
    assert `steps' > 10
    glm many x i.g, family(`family') irls iterate(`steps')
    assert e(ic) == `steps'
    capture glm many x i.g, family(`family') irls iterate(`=`steps' - 1')
    assert _rc == 430
}}
"#
    ));
}
