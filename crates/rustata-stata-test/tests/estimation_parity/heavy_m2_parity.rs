//! Differential parity suite: linear & generalized linear mixed-effects
//! (`mixed`/`xtmixed`, `melogit`/`xtmelogit`, `meologit`, `meoprobit`, `metobit`, `mepoisson`)
//! and heavy panel estimators (`xtpcse`, `xtgee`, `xtlogit`, `xtprobit`, `xtnbreg`, `xtpoisson`,
//! `xtabond`, `xtregar`, `xtivreg`), plus full `predict` contracts, verified black-box against
//! StataNow/SE 19.5.

use rustata_kernel::estimation::result::EstimationResult;
use rustata_kernel::session::{StataScalar, StataSession};
use rustata_stata_test::{DiffCase, GoldenStore, run_workflow_from_env};

/// These are the slowest models of the suite. The default limit of 30 s is wall-clock time, and on a
/// busy host a healthy run passed it and stopped a whole pre-push run. A hang still ends the run.
const HEAVY_TIMEOUT_SECS: u64 = 180;

fn run_bundle(case: &DiffCase) {
    let case = &case.clone().timeout_secs(HEAVY_TIMEOUT_SECS);
    run_workflow_from_env(case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("parity failed for {}: {e:?}", case.case_id));
}

fn strings(keys: &[&str]) -> Vec<String> {
    keys.iter().map(|k| (*k).to_string()).collect()
}

fn packed_script(fixture: &str, bodies: &[(&str, &str)]) -> String {
    let mut script = format!("{fixture}\n");
    for (body, keep_vars) in bodies {
        script.push_str("estimates clear\npreserve\n");
        script.push_str(body);
        script.push_str("\nkeep ");
        script.push_str(keep_vars);
        script.push_str("\n* @OBSERVE\nrestore\n");
    }
    script
}

const MIXED_FIXTURE: &str = r#"
clear all
set obs 120
gen byte grp = ceil(_n / 6)
gen byte subgrp = ceil(_n / 3)
gen byte cl = ceil(grp / 2)
gen double x1 = mod(7 * _n, 13) * 0.25 - 1.5
gen double x2 = mod(5 * _n, 11) * 0.3 - 1.5
gen double u_g = (mod(grp * 7, 11) - 5) * 0.35
gen double u_s = (mod(subgrp * 5, 9) - 4) * 0.20
gen double s_g = (mod(grp * 3, 7) - 3) * 0.15
gen double eps = (mod(17 * _n, 19) - 9) * 0.18
gen double y = 1.5 + 0.8*x1 - 0.5*x2 + u_g + s_g*x1 + u_s + eps
gen double yt = max(0, y - 0.5)
gen double lin = 0.2 + 0.7*x1 - 0.5*x2 + u_g + eps
gen byte yb = (lin > 0)
gen byte yo = cond(lin < -0.5, 1, cond(lin < 0.8, 2, 3))
gen int yc = floor(exp(0.4 + 0.35*x1 - 0.25*x2 + 0.4*u_g) * (0.4 + mod(11*_n, 7)/3))
"#;

const PANEL_FIXTURE: &str = r#"
clear all
set obs 160
gen int id = ceil(_n / 8)
bysort id: gen int t = _n
xtset id t
gen double u = (mod(id * 7, 13) - 6) * 0.25
gen double x1 = mod(7 * _n, 11) * 0.25 - 1.25
gen double x2 = mod(5 * _n, 13) * 0.2 - 1.2
gen double z1 = mod(11 * _n, 17) * 0.2 - 1.6
gen double z2 = mod(13 * _n, 19) * 0.18 - 1.5
gen double e = (mod(23 * _n, 29) - 14) * 0.12
gen double e_ar = e
bysort id (t): replace e_ar = 0.45 * e_ar[_n-1] + e if _n > 1
gen double y = 1.0 + 0.8*x1 - 0.5*x2 + u + e_ar
gen double x_end = 0.65*z1 + 0.45*z2 + 0.4*e + (mod(19*_n, 13) - 6)*0.08
gen double y_iv = 1.0 + 0.9*x_end - 0.4*x1 + u + e
gen double y_dyn = 0.5 + 0.4*x1 - 0.3*x2 + u + e
bysort id (t): replace y_dyn = 0.5 + 0.45*y_dyn[_n-1] + 0.4*x1 - 0.3*x2 + u + e if _n > 1
gen double lin = 0.15 + 0.65*x1 - 0.45*x2 + u + (mod(17*_n, 23) - 11)*0.22
gen byte yb = (lin > 0)
gen int yc = floor(exp(0.35 + 0.35*x1 - 0.25*x2 + 0.45*u) * (0.35 + mod(13*_n, 9)/4))
replace yc = 0 if mod(_n, 7) == 0
"#;

#[test]
fn heavy_m2_mixed() {
    let script = packed_script(
        MIXED_FIXTURE,
        &[
            (
                "mixed y x1 x2 || grp:\npredict double pxb, xb\npredict double pfit, fitted\npredict double pre, reffects\npredict double pse, reses\npredict double pres, residuals\npredict double prst, rstandard",
                "pxb pfit pre pse pres prst",
            ),
            (
                "mixed y x1 x2 || grp:, reml\npredict double pxb, xb\npredict double pfit, fitted\npredict double pre, reffects\npredict double pse, reses",
                "pxb pfit pre pse",
            ),
            (
                "xtmixed y x1 x2 || grp: x1, cov(unstructured)\npredict double pfit, fitted\npredict double re1 re2, reffects\npredict double se1 se2, reses",
                "pfit re1 re2 se1 se2",
            ),
            (
                "mixed y x1 x2 || grp: x1, cov(independent)\npredict double pfit, fitted",
                "pfit",
            ),
            (
                "mixed y x1 x2 || grp: x1, cov(exchangeable)\npredict double pfit, fitted",
                "pfit",
            ),
            (
                "mixed y x1 x2 || grp: x1, cov(identity)\npredict double pfit, fitted",
                "pfit",
            ),
            (
                "mixed y x1 x2 || grp: || subgrp:\npredict double pfit, fitted\npredict double rg rs, reffects",
                "pfit rg rs",
            ),
            (
                "mixed y x1 x2 || grp:, vce(robust)\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "mixed y x1 x2 || grp:, vce(cluster cl)\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "mixed y x1 x2, vce(robust)\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "mixed y x1 x2, vce(cluster cl)\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "gen int fw = 1 + mod(grp, 3)\nmixed y x1 x2 [fw=fw] || grp:\npredict double pfit, fitted\npredict double pre, reffects",
                "pfit pre",
            ),
            (
                "bysort grp: gen int t_m = _n\ngen double w_ar = sin(_n * 1.7) * 1.2 + cos(_n * 2.9) * 0.8\ngen double e_ar = w_ar\nbysort grp (t_m): replace e_ar = 0.45 * e_ar[_n-1] + w_ar if _n > 1\ngen double y_ar = 1.5 + 0.8*x1 - 0.5*x2 + 2.5*u_g + e_ar\nmixed y_ar x1 x2 || grp:, residuals(ar 1, t(t_m))\npredict double pfit, fitted\npredict double pre, reffects\npredict double pse, reses",
                "pfit pre pse",
            ),
            (
                "bysort grp: gen int t_m = _n\ngen double w_ar = sin(_n * 1.7) * 1.2 + cos(_n * 2.9) * 0.8\ngen double e_ar = w_ar\nbysort grp (t_m): replace e_ar = 0.45 * e_ar[_n-1] + w_ar if _n > 1\ngen double y_ar = 1.5 + 0.8*x1 - 0.5*x2 + 2.5*u_g + e_ar\nmixed y_ar x1 x2 || grp:, reml residuals(ar 1, t(t_m))\npredict double pfit, fitted",
                "pfit",
            ),
            (
                "mixed y x1 x2 if grp < 20 || grp:\npredict double pfit, fitted\npredict double pre, reffects",
                "pfit pre",
            ),
        ],
    );

    let case = DiffCase::workflow("heavy_m2_mixed", script)
        .require_scalars(strings(&[
            "e(N)",
            "e(ll)",
            "e(chi2)",
            "e(df_m)",
            "e(p)",
            "e(k_f)",
            "e(k_r)",
            "e(converged)",
            "e(cmd)",
            "e(depvar)",
            "e(method)",
        ]))
        .optional_scalars(strings(&[
            "e(ivars)",
            "e(vce)",
            "e(ll_c)",
            "e(chi2_c)",
            "e(p_c)",
            "e(N_clust)",
            "e(clustvar)",
            "e(vcetype)",
            "e(rc)",
            "e(rstructure)",
            "e(resopt)",
        ]))
        .require_matrices(strings(&["e(b)", "e(V)"]))
        .optional_matrices(strings(&["e(N_g)", "e(g_min)", "e(g_avg)", "e(g_max)"]))
        .require_sample(true)
        .compare_dataset(true)
        .tolerances(1e-3, 2e-3);
    run_bundle(&case);
}

#[test]
fn heavy_m2_meglm() {
    let script = packed_script(
        MIXED_FIXTURE,
        &[
            (
                "melogit yb x1 x2 || grp:\npredict double pmu, mu\npredict double peta, eta\npredict double pxb, xb\npredict double pre, reffects reses(double pse)",
                "pmu peta pxb pre pse",
            ),
            ("metobit yt x1 x2, ll(0)\npredict double pxb, xb", "pxb"),
            (
                "xtmelogit yb x1 x2 || grp:, intpoints(7)\npredict double pxb, xb",
                "pxb",
            ),
            (
                "melogit yb x1 x2 || grp:, vce(robust)\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "meologit yo x1 x2 || grp:\npredict double p1, pr outcome(1)\npredict double pxb, xb\npredict double pre, reffects",
                "p1 pxb pre",
            ),
            (
                "meoprobit yo x1 x2 || grp:\npredict double p2, pr outcome(2)\npredict double pxb, xb\npredict double pre, reffects",
                "p2 pxb pre",
            ),
            (
                "metobit yt x1 x2 || grp:, ll(0)\npredict double pxb, xb\npredict double peta, eta\npredict double pre, reffects",
                "pxb peta pre",
            ),
            (
                "mepoisson yc x1 x2 || grp:\npredict double pmu, mu\npredict double peta, eta\npredict double pxb, xb\npredict double pre, reffects",
                "pmu peta pxb pre",
            ),
            (
                "melogit yb x1 x2 || grp:, intmethod(ghermite) intpoints(3)\npredict double pmu, mu",
                "pmu",
            ),
            (
                "melogit yb x1 x2 || grp:, intmethod(mcaghermite) intpoints(3)\npredict double pmu, mu",
                "pmu",
            ),
            (
                "melogit yb x1 x2 || grp:, intmethod(laplace)\npredict double pmu, mu",
                "pmu",
            ),
            (
                "melogit yb x1 x2 || grp:, vce(opg)\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "mepoisson yc x1 x2 || grp:, vce(opg)\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "metobit yt x1 x2 || grp:, ll(0) vce(opg)\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "melogit yb x1 x2 if grp < 20 || grp:\npredict double pmu, mu\npredict double pre, reffects reses(double pse)",
                "pmu pre pse",
            ),
        ],
    );

    let case = DiffCase::workflow("heavy_m2_meglm", script)
        .require_scalars(strings(&[
            "e(N)",
            "e(ll)",
            "e(chi2)",
            "e(df_m)",
            "e(p)",
            "e(converged)",
            "e(cmd)",
            "e(depvar)",
        ]))
        .optional_scalars(strings(&[
            "e(cmd2)",
            "e(ivars)",
            "e(vce)",
            "e(intmethod)",
            "e(rc)",
            "e(ll_c)",
            "e(chi2_c)",
            "e(p_c)",
            "e(N_clust)",
            "e(clustvar)",
            "e(vcetype)",
        ]))
        .require_matrices(strings(&["e(b)", "e(V)"]))
        .optional_matrices(strings(&["e(N_g)", "e(g_min)", "e(g_avg)", "e(g_max)"]))
        .require_sample(true)
        .compare_dataset(true)
        .tolerances(2e-3, 5e-3);
    run_bundle(&case);
}

#[test]
fn heavy_m2_xtpcse_xtgee() {
    let script = packed_script(
        PANEL_FIXTURE,
        &[
            (
                "xtpcse y x1 x2\npredict double pxb, xb\npredict double pstdp, stdp",
                "pxb pstdp",
            ),
            (
                "xtpcse y x1 x2, hetonly\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "xtpcse y x1 x2, independent\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "xtpcse y x1 x2, independent nmk\npredict double pstdp, stdp",
                "pstdp",
            ),
            ("xtpcse y x1 x2, corr(ar1)\npredict double pxb, xb", "pxb"),
            (
                "xtpcse y x1 x2, corr(ar1) rhotype(freg)\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtpcse y x1 x2, corr(ar1) rhotype(tscorr)\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtpcse y x1 x2, corr(ar1) rhotype(dw)\npredict double pxb, xb",
                "pxb",
            ),
            ("xtpcse y x1 x2, corr(psar1)\npredict double pxb, xb", "pxb"),
            (
                "drop if id == 1 & t > 5\ndrop if id == 2 & t == 4\nxtpcse y x1 x2, corr(ar1) p\npredict double pxb, xb",
                "pxb",
            ),
            (
                "gen double aw = 1 + mod(_n, 4)\ndrop if id == 1 & t > 5\nxtpcse y x1 x2 [aw=aw], corr(ar1) p\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtgee y x1 x2, family(gaussian) link(identity) corr(exchangeable)\npredict double pmu, mu\npredict double pxb, xb\npredict double pstdp, stdp",
                "pmu pxb pstdp",
            ),
            (
                "xtgee y x1 x2, family(gaussian) link(identity) corr(ar1) vce(robust)\npredict double pmu, mu",
                "pmu",
            ),
            (
                "xtgee yb x1 x2, family(binomial) link(logit) corr(exchangeable)\npredict double pmu, mu",
                "pmu",
            ),
            (
                "xtgee yc x1 x2, family(poisson) link(log) corr(exchangeable)\npredict double pmu, mu\npredict double pxb, xb",
                "pmu pxb",
            ),
            (
                "xtgee yc x1 x2, family(nbinomial) link(log) corr(exchangeable)\npredict double pmu, mu",
                "pmu",
            ),
            (
                "xtgee yc x1 x2, family(nbinomial 2) link(log) corr(exchangeable) scale(x2)\npredict double pmu, mu",
                "pmu",
            ),
            (
                "xtgee yc x1 x2, family(nbinomial 2) link(nbinomial) corr(exchangeable)\npredict double pmu, mu",
                "pmu",
            ),
            (
                "gen double iw = 1.0 + mod(id, 4) * 0.5\nxtpcse y x1 x2 [iw=iw]\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "gen double iw = 1.0 + mod(id, 4) * 0.5\nxtpcse y x1 x2 [iw=iw], nmk\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "drop if id == 1 & t == 4\nxtgee y x1 x2, family(gaussian) link(identity) corr(ar1)\npredict double pmu, mu",
                "pmu",
            ),
            (
                "drop if id == 1 & t == 4\nxtgee y x1 x2, family(gaussian) link(identity) corr(ar1) force\npredict double pmu, mu",
                "pmu",
            ),
            (
                "keep if t <= 4\nxtgee y x1 x2, family(gaussian) link(identity) corr(unstructured)\npredict double pmu, mu",
                "pmu",
            ),
            (
                "gen int fw = 1 + mod(id, 3)\nxtgee y x1 x2 [fw=fw], family(gaussian) link(identity) corr(exchangeable)\npredict double pmu, mu",
                "pmu",
            ),
            (
                "gen double iw = 1.0 + mod(id, 4) * 0.5\nxtgee y x1 x2 [iw=iw], family(gaussian) link(identity) corr(exchangeable)\npredict double pmu, mu",
                "pmu",
            ),
            (
                "gen double iw = 1.0 + mod(id, 4) * 0.5\nxtgee y x1 x2 [pw=iw], family(gaussian) link(identity) corr(exchangeable)\npredict double pmu, mu",
                "pmu",
            ),
            (
                "xtgee y x1 x2, family(gaussian) link(identity) corr(exchangeable) scale(phi)\npredict double pmu, mu",
                "pmu",
            ),
            (
                "gen int bin_k = floor(12 * invlogit(0.2 + 0.5*x1 - 0.3*x2 + u))\nxtgee bin_k x1 x2, family(binomial 12) link(logit) corr(exchangeable)\npredict double pmu, mu",
                "pmu",
            ),
            (
                "gen double ypos = exp(0.5 + 0.3*x1 - 0.2*x2 + 0.2*u)\nxtgee ypos x1 x2, family(gamma) link(power 0.5) corr(exchangeable)\npredict double pmu, mu",
                "pmu",
            ),
            (
                "gen double expo = 1.0 + mod(_n, 5)\nxtgee yc x1 x2, family(poisson) link(log) exposure(expo) corr(exchangeable)\npredict double prate, rate",
                "prate",
            ),
        ],
    );

    let case = DiffCase::workflow("heavy_m2_xtpcse_xtgee", script)
        .require_scalars(strings(&[
            "e(N)",
            "e(N_g)",
            "e(chi2)",
            "e(df_m)",
            "e(p)",
            "e(cmd)",
            "e(depvar)",
            "e(ivar)",
            "e(corr)",
        ]))
        .optional_scalars(strings(&[
            "e(r2)",
            "e(phi)",
            "e(disp)",
            "e(panels)",
            "e(rhotype)",
            "e(vce)",
            "e(vcetype)",
            "e(family)",
            "e(link)",
            "e(denom)",
            "e(power)",
        ]))
        .require_matrices(strings(&["e(b)", "e(V)"]))
        .optional_matrices(strings(&["e(R)", "e(Sigma)"]))
        .require_sample(true)
        .compare_dataset(true)
        .tolerances(2e-3, 5e-3);
    run_bundle(&case);
}

#[test]
fn heavy_m2_xt_nonlinear() {
    let script = packed_script(
        PANEL_FIXTURE,
        &[
            (
                "xtlogit yb x1 x2, re\npredict double pxb, xb\npredict double ppu0, pu0\npredict double ppr, pr\npredict double pstdp, stdp",
                "pxb ppu0 ppr pstdp",
            ),
            (
                "xtlogit yb x1 x2, fe\npredict double pxb, xb\npredict double ppc1, pc1\npredict double ppu0, pu0",
                "pxb ppc1 ppu0",
            ),
            ("xtlogit yb x1 x2, pa\npredict double pmu, mu", "pmu"),
            (
                "xtprobit yb x1 x2, re\npredict double pxb, xb\npredict double ppu0, pu0\npredict double ppr, pr\npredict double pstdp, stdp",
                "pxb ppu0 ppr pstdp",
            ),
            ("xtprobit yb x1 x2, pa\npredict double pmu, mu", "pmu"),
            (
                "xtnbreg yc x1 x2, re\npredict double pxb, xb\npredict double pnu0, nu0\npredict double piru0, iru0\npredict double pstdp, stdp",
                "pxb pnu0 piru0 pstdp",
            ),
            (
                "xtnbreg yc x1 x2, fe\npredict double pxb, xb\npredict double pnu0, nu0",
                "pxb pnu0",
            ),
            ("xtnbreg yc x1 x2, pa\npredict double pmu, mu", "pmu"),
            (
                "xtpoisson yc x1 x2, re\npredict double pxb, xb\npredict double pnu0, nu0\npredict double piru0, iru0\npredict double pstdp, stdp",
                "pxb pnu0 piru0 pstdp",
            ),
            (
                "xtpoisson yc x1 x2, re normal\npredict double pxb, xb\npredict double pn, n\npredict double pnu0, nu0\npredict double piru0, iru0",
                "pxb pn pnu0 piru0",
            ),
            (
                "xtpoisson yc x1 x2, re normal vce(robust)\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "gen int cl = ceil(id / 2)\nxtpoisson yc x1 x2, re normal vce(cluster cl)\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "xtlogit yb x1 x2, re intmethod(ghermite) intpoints(7)\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtprobit yb x1 x2, re intmethod(ghermite) intpoints(7)\npredict double pxb, xb",
                "pxb",
            ),
            (
                "gen double iw = 1.0 + mod(id, 4) * 0.5\nxtlogit yb x1 x2 [iw=iw], re\npredict double pxb, xb",
                "pxb",
            ),
            (
                "gen double iw = 1.0 + mod(id, 4) * 0.5\nxtpoisson yc x1 x2 [iw=iw], re\npredict double pxb, xb",
                "pxb",
            ),
            ("xtpoisson yc x1 x2, fe\npredict double pxb, xb", "pxb"),
            (
                "replace yc = 0 if id == 1\ndrop if id == 2 & t > 1\ngen double x_ti = mod(id, 3)\nxtpoisson yc x1 x_ti, fe\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtpoisson yc x1 x2, fe vce(robust)\npredict double pstdp, stdp",
                "pstdp",
            ),
            ("xtpoisson yc x1 x2, pa\npredict double pmu, mu", "pmu"),
        ],
    );

    let case = DiffCase::workflow("heavy_m2_xt_nonlinear", script)
        .require_scalars(strings(&[
            "e(N)",
            "e(N_g)",
            "e(chi2)",
            "e(df_m)",
            "e(p)",
            "e(cmd)",
            "e(depvar)",
            "e(ivar)",
            "e(model)",
        ]))
        .optional_scalars(strings(&[
            "e(cmd2)",
            "e(ll)",
            "e(ll_c)",
            "e(chi2_c)",
            "e(sigma_u)",
            "e(rho)",
            "e(alpha)",
            "e(phi)",
        ]))
        .require_matrices(strings(&["e(b)", "e(V)"]))
        .require_sample(true)
        .compare_dataset(true)
        .tolerances(2e-3, 5e-3);
    run_bundle(&case);
}

#[test]
fn heavy_m2_xtabond_xtregar_xtivreg() {
    let script = packed_script(
        PANEL_FIXTURE,
        &[
            (
                "xtabond y_dyn x1 x2\npredict double pxb, xb\npredict double pe, e\npredict double pdiff, diff",
                "pxb pe pdiff",
            ),
            (
                "xtabond y_dyn x1 x2, vce(robust)\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtabond y_dyn x1 x2, twostep\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtabond y_dyn x1 x2, twostep vce(robust) maxldep(3)\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtabond y_dyn x1 x2, twostep vce(robust) noconstant\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtabond y_dyn x1 x2, lags(2) maxldep(3)\npredict double pxb, xb",
                "pxb",
            ),
            ("xtabond y_dyn x1, pre(x2)\npredict double pxb, xb", "pxb"),
            (
                "xtabond y_dyn x1, endogenous(x2)\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtabond y_dyn x1 x2, noconstant\npredict double pxb, xb",
                "pxb",
            ),
            (
                "gen double x_ti = mod(id, 3)\nxtabond y_dyn x1 x_ti\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtregar y x1 x2, fe lbi\npredict double pxb, xb\npredict double pu, u\npredict double pe, e\npredict double pue, ue",
                "pxb pu pe pue",
            ),
            (
                "xtregar y x1 x2, fe rhotype(regress)\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtregar y x1 x2, fe rhotype(tscorr)\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtregar y x1 x2, re lbi\npredict double pxb, xb\npredict double pu, u\npredict double pe, e\npredict double pue, ue",
                "pxb pu pe pue",
            ),
            (
                "xtivreg y_iv x1 (x_end = z1 z2), fe\npredict double pxb, xb\npredict double pu, u\npredict double pe, e\npredict double pue, ue\npredict double pxbu, xbu",
                "pxb pu pe pue pxbu",
            ),
            (
                "xtivreg y_iv x1 (x_end = z1 z2), fe small\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtivreg y_iv x1 (x_end = z1 z2), re\npredict double pxb, xb\npredict double pu, u",
                "pxb pu",
            ),
            (
                "xtivreg y_iv x1 (x_end = z1 z2), re nosa\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtivreg y_iv x1 (x_end = z1 z2), ec2sls\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtivreg y_iv x1 (x_end = z1 z2), be\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtivreg y_iv x1 (x_end = z1 z2), fd\npredict double pxb, xb",
                "pxb",
            ),
            (
                "gen int cl = ceil(id / 2)\nxtivreg y_iv x1 (x_end = z1 z2), fe vce(robust)\npredict double pxb, xb",
                "pxb",
            ),
            (
                "gen int cl = ceil(id / 2)\nxtivreg y_iv x1 (x_end = z1 z2), fe vce(cluster cl) small\npredict double pxb, xb",
                "pxb",
            ),
            (
                "gen int cl = ceil(id / 2)\nxtivreg y_iv x1 (x_end = z1 z2), re vce(robust)\npredict double pxb, xb",
                "pxb",
            ),
            (
                "gen int cl = ceil(id / 2)\nxtivreg y_iv x1 (x_end = z1 z2), ec2sls vce(cluster cl)\npredict double pxb, xb",
                "pxb",
            ),
            (
                "gen int cl = ceil(id / 2)\nxtivreg y_iv x1 (x_end = z1 z2), be vce(cluster cl)\npredict double pxb, xb",
                "pxb",
            ),
            (
                "gen int cl = ceil(id / 2)\nxtivreg y_iv x1 (x_end = z1 z2), fd vce(cluster cl) small\npredict double pxb, xb",
                "pxb",
            ),
            ("xtabond y_dyn x1, inst(z1)\npredict double pxb, xb", "pxb"),
            (
                "xtabond y_dyn x1, pre(x2, lagstruct(1,2))\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtabond y_dyn x1, endogenous(x2, lagstruct(1,2))\npredict double pxb, xb",
                "pxb",
            ),
            ("xtabond y_dyn L.x1\npredict double pxb, xb", "pxb"),
            (
                "gen double xx1 = x1\nxtabond y_dyn x1 xx1\npredict double pxb, xb",
                "pxb",
            ),
            ("xtregar y x1 x2, fe twostep\npredict double pxb, xb", "pxb"),
            (
                "xtregar y x1 x2, fe rhotype(theil)\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtregar y x1 x2, fe rhotype(nagar)\npredict double pxb, xb",
                "pxb",
            ),
            ("xtregar y x1 x2, re twostep\npredict double pxb, xb", "pxb"),
            (
                "gen int cl = ceil(id / 2)\nxtivreg y_iv x1 (x_end = z1 z2), fe vce(cluster cl)\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtivreg y_iv x1 (x_end = z1 z2), fd noconstant\npredict double pxb, xb\npredict double pe, e",
                "pxb pe",
            ),
            (
                "gen int cl = ceil(id / 2)\nxtivreg y_iv x1 (x_end = z1 z2), fd vce(cluster cl)\npredict double pxb, xb",
                "pxb",
            ),
        ],
    );

    let case = DiffCase::workflow("heavy_m2_xtabond_xtregar_xtivreg", script)
        .require_scalars(strings(&[
            "e(N)",
            "e(N_g)",
            "e(df_m)",
            "e(cmd)",
            "e(depvar)",
            "e(ivar)",
        ]))
        .optional_scalars(strings(&[
            "e(chi2)",
            "e(F)",
            "e(df_r)",
            "e(p)",
            "e(ll)",
            "e(rss)",
            "e(rank)",
            "e(zrank)",
            "e(sargan)",
            "e(sig2)",
            "e(rho_ar)",
            "e(sigma_u)",
            "e(sigma_e)",
            "e(rho)",
            "e(rho_fov)",
            "e(LBI)",
            "e(d1)",
            "e(r2_w)",
            "e(r2_b)",
            "e(r2_o)",
            "e(model)",
            "e(vce)",
            "e(vcetype)",
            "e(N_clust)",
            "e(clustvar)",
        ]))
        .require_matrices(strings(&["e(b)", "e(V)"]))
        .require_sample(true)
        .compare_dataset(true)
        .tolerances(3e-3, 8e-3);
    run_bundle(&case);
}

fn get_f(e: &EstimationResult, k: &str) -> f64 {
    match e.scalars.get(k) {
        Some(StataScalar::Float(v)) => *v,
        other => panic!("expected float scalar {k}, got {other:?}"),
    }
}

#[test]
fn heavy_m2_error_and_edge_contracts() {
    let mut session = StataSession::new(".");
    session
        .run_script(PANEL_FIXTURE)
        .expect("fixture should succeed");

    // 1. `xtprobit, fe` rejected with r(198)
    let err = session
        .eval("xtprobit yb x1 x2, fe")
        .expect_err("xtprobit, fe must fail");
    assert_eq!(err.rc(), 198);

    // 2. `xtpcse, rhotype(theil)` rejected with r(198)
    let err = session
        .eval("xtpcse y x1 x2, corr(ar1) rhotype(theil)")
        .expect_err("xtpcse rhotype(theil) must fail");
    assert_eq!(err.rc(), 198);

    // 3. `xtregar` predict `xbu` rejected with r(198)
    session
        .eval("xtregar y x1 x2, fe")
        .expect("xtregar fe should succeed");
    let err = session
        .eval("predict double p_bad, xbu")
        .expect_err("xtregar predict xbu must fail");
    assert_eq!(err.rc(), 198);

    // 4. `constraints()` rejected cleanly with r(199)
    let err = session
        .eval("xtlogit yb x1 x2, re constraints(1)")
        .expect_err("constraints() must fail");
    assert_eq!(err.rc(), 199);

    // 5. Panel estimators require `xtset` (r(459))
    let mut unset = StataSession::new(".");
    unset
        .run_script("clear all\nset obs 20\ngen y = _n\ngen x = _n * 0.5\n")
        .expect("setup");
    for cmd in [
        "xtpcse y x",
        "xtgee y x",
        "xtlogit y x",
        "xtprobit y x",
        "xtnbreg y x",
        "xtpoisson y x",
        "xtabond y x",
        "xtregar y x",
        "xtivreg y (x = y)",
    ] {
        let err = unset.eval(cmd).expect_err(cmd);
        assert_eq!(err.rc(), 459, "expected r(459) for `{cmd}` without xtset");
    }

    // 6. Replay works for `mixed` and `xtpcse`
    session.eval("mixed y x1 x2 || id:").expect("mixed fit");
    session.eval("mixed").expect("mixed replay");
    session.eval("xtpcse y x1 x2").expect("xtpcse fit");
    session.eval("xtpcse").expect("xtpcse replay");

    // 7. Round-1 P0/P1 error contracts (all verified black-box against StataNow/SE 19.5)
    session
        .run_script("gen int nonnest = mod(_n, 5)\ngen int fw = 1 + mod(id, 3)\ngen int cl = ceil(id / 2)\n")
        .expect("aux vars");

    // `xtivreg, noconstant` rejected on fe/re/be/ec2sls (only fd allows it)
    for model in ["fe", "re", "be", "ec2sls"] {
        let cmd = format!("xtivreg y_iv x1 (x_end = z1 z2), {model} noconstant");
        let err = session.eval(&cmd).expect_err(&cmd);
        assert_eq!(err.rc(), 198, "expected r(198) for `{cmd}`");
    }

    // `xtgee` nonconvergence / non-PD working correlation fails with r(430)
    let err = session
        .eval("xtgee y x1 x2, family(gaussian) link(identity) corr(unstructured) iterate(1)")
        .expect_err("xtgee iterate(1) must fail");
    assert_eq!(err.rc(), 430);
    let err = session
        .eval("xtgee y x1 x2, family(gaussian) link(identity) corr(unstructured)")
        .expect_err("xtgee rank-deficient T=8 unstructured must fail");
    assert_eq!(err.rc(), 430);
    let err = session
        .eval("xtgee y x1 x2 if id <= 3, family(gaussian) link(identity) corr(unstructured)")
        .expect_err("xtgee non-PD unstructured must fail");
    assert_eq!(err.rc(), 430);

    // `mixed, iterate(0)` posts `e(converged)==0` and `e(rc)==430` (matching Stata 19.5)
    session
        .eval("mixed y x1 x2 || id:, iterate(0)")
        .expect("mixed iterate(0) returns rc=0 with e(rc)=430");
    let est_iter0 = session.active_estimation().expect("mixed iterate(0) e()");
    assert_eq!(
        est_iter0.scalars.get("converged"),
        Some(&StataScalar::Float(0.0))
    );
    assert_eq!(
        est_iter0.scalars.get("rc"),
        Some(&StataScalar::Float(430.0))
    );

    // Non-nested clustering rejected with r(498); `xtpoisson, re normal nonest` -> r(198)
    for cmd in [
        "xtlogit yb x1 x2, re vce(cluster nonnest)",
        "xtlogit yb x1 x2, re vce(cluster nonnest) nonest",
        "xtprobit yb x1 x2, re vce(cluster nonnest)",
        "xtpoisson yc x1 x2, re normal vce(cluster nonnest)",
        "xtivreg y_iv x1 (x_end = z1 z2), fe vce(cluster nonnest)",
        "xtivreg y_iv x1 (x_end = z1 z2), re vce(cluster nonnest)",
        "xtivreg y_iv x1 (x_end = z1 z2), fd vce(cluster nonnest)",
        "xtivreg y_iv x1 (x_end = z1 z2), be vce(cluster nonnest)",
        "xtivreg y_iv x1 (x_end = z1 z2), ec2sls vce(cluster nonnest)",
    ] {
        let err = session.eval(cmd).expect_err(cmd);
        assert_eq!(err.rc(), 498, "expected r(498) for `{cmd}`");
    }
    let err = session
        .eval("xtpoisson yc x1 x2, re normal vce(cluster nonnest) nonest")
        .expect_err("xtpoisson nonest must fail");
    assert_eq!(err.rc(), 198);

    // Option, weight, VCE, and domain validation
    for (cmd, expected_rc) in [
        ("xtpcse y x1 x2, independent hetonly", 198),
        ("xtgee yc x1 x2, family(binomial 2) link(logit)", 499),
        ("xtlogit yb x1 x2, re intmethod(bogus)", 198),
        ("xtlogit yb x1 x2 [fw=fw], re", 101),
        ("xtprobit yb x1 x2 [fw=fw], re", 101),
        ("xtpoisson yc x1 x2 [fw=fw], re", 101),
        ("xtnbreg yc x1 x2 [fw=fw], re", 101),
        ("xtpcse y x1 x2 [fw=fw]", 101),
        ("xtgee y x1 x2 [aw=fw]", 101),
        ("xtlogit yb x1 x2, re vce(opg)", 198),
        ("xtprobit yb x1 x2, re vce(opg)", 198),
        ("xtpoisson yc x1 x2, re vce(opg)", 198),
        ("xtpoisson yc x1 x2, fe vce(cluster cl)", 198),
        ("xtnbreg yc x1 x2, re vce(robust)", 198),
        ("xtnbreg yc x1 x2, fe vce(cluster cl)", 198),
        ("mixed y x1 x2 || id:, ml reml", 198),
        ("mixed y x1 x2 || id:, reml vce(robust)", 198),
        ("mixed y x1 x2 [fw=fw] || id:, reml", 101),
        ("melogit yb x1 x2 || id:, intpoints(1)", 198),
        (
            "melogit yb x1 x2 || id:, intmethod(laplace) intpoints(3)",
            198,
        ),
        ("melogit yb x1 x2 || id:, laplace", 198),
        ("xtmelogit yb x1 x2 || id:, vce(opg)", 198),
    ] {
        let err = session.eval(cmd).expect_err(cmd);
        assert_eq!(
            err.rc(),
            expected_rc,
            "expected r({expected_rc}) for `{cmd}`"
        );
    }

    // predict option validation for `xtpoisson` and `xtivreg, fd`
    session
        .eval("xtpoisson yc x1 x2, re")
        .expect("xtpoisson gamma re");
    assert_eq!(session.eval("predict double p_n, n").unwrap_err().rc(), 198);
    assert_eq!(
        session.eval("predict double p_ir, ir").unwrap_err().rc(),
        198
    );
    session
        .eval("xtivreg y_iv x1 (x_end = z1 z2), fd")
        .expect("xtivreg fd");
    for opt in ["u", "ue", "xbu"] {
        let cmd = format!("predict double p_{opt}, {opt}");
        assert_eq!(session.eval(&cmd).unwrap_err().rc(), 198, "{cmd}");
    }

    // Error & loud-rejection contracts
    session
        .run_script("gen byte ysep = (x1 > 0)\ngen double t_frac = t + 0.5\ngen byte zero = 0\n")
        .expect("r2 edge aux vars");
    for (cmd, expected_rc) in [
        ("xtlogit ysep x1, re", 2000),
        ("xtprobit ysep x1, re", 2000),
        ("melogit yb x1 x2 || id:, noconstant", 198),
        ("mixed y x1 x2 || id:, reml dfmethod(residual)", 199),
        ("mixed y x1 x2 || id:, mle dfmethod(satterthwaite)", 198),
        ("mixed y x1 x2 || id:, reml dfmethod(bogus)", 198),
        ("melogit yb x1 x2 [aw=fw] || id:", 101),
        ("xtlogit yb x1 x2, fe vce(robust)", 198),
        ("xtlogit yb x1 x2 [fw=fw], fe", 101),
        ("xtmelogit yb x1 x2 || id:, vce(robust)", 198),
        ("xtmelogit yb x1 x2 || id:, intmethod(ghermite)", 198),
        ("xtabond y_dyn x1, diffvars(x2)", 199),
        ("mixed y x1 x2 || id:, residuals(ar 1, t(t_frac))", 459),
        ("mixed y x1 x2, residuals(ar 1, t(t))", 459),
        ("xtgee yc x1 x2, family(nbinomial 0) link(log)", 198),
        ("xtlogit yb x1 x2, re intpoints(2)", 198),
        ("xtprobit yb x1 x2, re intpoints(3)", 198),
        ("xtpoisson yc x1 x2, re normal intpoints(2)", 198),
        ("xtgee y x1 x2 if t == 1, corr(ar1)", 2000),
        ("xtgee y x1 x2 if t == 1, corr(exch)", 430),
    ] {
        let err = session.eval(cmd).expect_err(cmd);
        assert_eq!(
            err.rc(),
            expected_rc,
            "expected r({expected_rc}) for `{cmd}`"
        );
    }

    // `xtgee` and `xtpoisson/xtnbreg, pa`: `predict, n` and `predict, ir` rejected with r(198)
    for fit_cmd in [
        "xtgee yc x1 x2, family(poisson) link(log) corr(exch)",
        "xtpoisson yc x1 x2, pa",
        "xtnbreg yc x1 x2, pa",
    ] {
        session.eval(fit_cmd).expect(fit_cmd);
        assert_eq!(session.eval("predict double pn, n").unwrap_err().rc(), 198);
        assert_eq!(
            session.eval("predict double pir, ir").unwrap_err().rc(),
            198
        );
    }

    // Screened-empty outer RE level must not panic (`melogit || cl: zero, noconstant || id:`)
    session
        .eval("melogit yb x1 x2 || cl: zero, noconstant || id:")
        .expect("screened-empty outer RE must succeed without panicking");

    // Edge contracts:
    // 1. Exact shift invariance: `mixed || id: age, cov(un)` == `mixed || id: year, cov(un)`
    let mut s_inv = StataSession::new(".");
    s_inv
        .run_script(
            r#"
clear all
set seed 504
set obs 640
gen int id = ceil(_n / 8)
bysort id: gen int t = _n
gen int age = 9 + t
gen int year = 2000 + t
drop if mod(id * 3 + t, 7) == 0
gen double u0 = rnormal()
bysort id (t): gen double a = u0[1]
bysort id (t): gen double b = 0.25 * u0[2]
gen double x1 = rnormal()
gen double y = 5 + a + (0.5 + b) * (age - 13) + 0.3 * x1 + rnormal()
"#,
        )
        .expect("shift invariance fixture");
    s_inv
        .eval("mixed y age x1 || id: age, cov(un)")
        .expect("mixed age cov(un)");
    let est_age = s_inv.active_estimation().expect("age est").clone();
    s_inv
        .eval("mixed y year x1 || id: year, cov(un)")
        .expect("mixed year cov(un)");
    let est_year = s_inv.active_estimation().expect("year est").clone();
    assert_eq!(get_f(&est_age, "converged"), 1.0);
    assert_eq!(get_f(&est_year, "converged"), 1.0);
    assert!(
        (get_f(&est_age, "ll") - get_f(&est_year, "ll")).abs() < 1e-6,
        "mixed cov(un) shift invariance violated: ll_age={} vs ll_year={}",
        get_f(&est_age, "ll"),
        get_f(&est_year, "ll"),
    );
    assert!((est_age.b[0] - est_year.b[0]).abs() < 1e-6);
    assert!((est_age.v[0].sqrt() - est_year.v[0].sqrt()).abs() < 1e-6);

    // 2. Explicit `iterate(1)` posts `e(converged)==0, e(rc)==0` and returns `rc=0`
    for cmd in [
        "melogit yb x1 x2 || id:, iterate(1)",
        "xtlogit yb x1 x2, re iterate(1)",
        "xtpoisson yc x1 x2, re iterate(1)",
        "xtnbreg yc x1 x2, re iterate(1)",
    ] {
        session.eval(cmd).expect(cmd);
        let e = session.active_estimation().expect("est");
        assert_eq!(
            e.scalars.get("converged"),
            Some(&StataScalar::Float(0.0)),
            "expected converged==0 for `{cmd}`"
        );
        assert_eq!(
            e.scalars.get("rc"),
            Some(&StataScalar::Float(0.0)),
            "expected e(rc)==0 for explicit iterate in `{cmd}`"
        );
    }

    // 3. `xtabond, pre(L(0/1).x)` rejected with r(101) matching Stata
    assert_eq!(
        session
            .eval("xtabond y_dyn x1, pre(L(0/1).x2)")
            .unwrap_err()
            .rc(),
        101
    );
}

/// Boundary check: `xtpoisson, re` on near-zero-heterogeneity data (Stata seed 63)
/// must keep accurate Wald chi2 (~93.405) and SEs (~0.03088, 0.03131) as alpha -> 0.
#[test]
fn heavy_m2_xtpoisson_without_heterogeneity() {
    let mut s_pois = StataSession::new(".");
    s_pois
        .run_script(
            r#"
clear all
set seed 63
set obs 600
gen int id = ceil(_n / 6)
bysort id: gen int t = _n
gen double x1 = rnormal()
gen double x2 = rnormal()
gen int y = floor(exp(0.5 + 0.3 * x1) + runiform())
xtset id t
"#,
        )
        .expect("seed 63 fixture");
    s_pois
        .eval("xtpoisson y x1 x2, re")
        .expect("xtpoisson re near alpha=0");
    let ep = s_pois.active_estimation().expect("xtpoisson est");
    assert_eq!(get_f(ep, "converged"), 1.0);
    assert!(
        get_f(ep, "alpha") < 1e-5,
        "expected boundary alpha < 1e-5, got {}",
        get_f(ep, "alpha")
    );
    // Exact Poisson limit chi2 on this seed (~93.4); SEs ~0.031 (pre-fix Rustata gave chi2=34203!)
    assert!(
        (get_f(ep, "chi2") - 93.4).abs() < 2.0,
        "unexpected chi2 near alpha=0: {}",
        get_f(ep, "chi2")
    );
    let k_p = ep.b.len();
    assert!(
        (ep.v[0].sqrt() - 0.0309).abs() < 1e-3,
        "se[x1]={}",
        ep.v[0].sqrt()
    );
    assert!(
        (ep.v[k_p + 1].sqrt() - 0.0313).abs() < 1e-3,
        "se[x2]={}",
        ep.v[k_p + 1].sqrt()
    );
}

/// Zero-RE boundary convergence (`rc=0`, `e(converged)=1`) and exact
/// pooled-MLE equivalence (ll, beta, fixed-effect SEs) for `xtpoisson, re normal`, and Stata's own
/// numbers for `xtprobit, re` and `xtlogit, re`, across multiple fresh seeds.
#[test]
fn heavy_m2_panel_models_without_a_random_effect_match_the_pooled_ones() {
    let mut bnd_hits = 0;
    for seed in [101u64, 102, 103] {
        let mut sb = StataSession::new(".");
        sb.run_script(&format!(
            r#"
clear all
set seed {seed}
set obs 480
gen int id = ceil(_n / 8)
bysort id: gen int t = _n
gen double x1 = rnormal()
gen double x2 = rnormal()
gen byte yb = runiform() < invlogit(0.2 + 0.6 * x1 - 0.4 * x2)
gen int yp = floor(exp(0.5 + 0.3 * x1 - 0.2 * x2) + 2 * runiform())
xtset id t
"#
        ))
        .expect("zero-re fixture");
        // Pooled references
        sb.eval("poisson yp x1 x2").expect("pooled poisson");
        let ep_p = sb.active_estimation().expect("pois").clone();
        sb.eval("xtpoisson yp x1 x2, re normal")
            .expect("xtpoisson re normal zero-re must converge");
        let ep_xtp = sb.active_estimation().expect("xtp");
        assert_eq!(get_f(ep_xtp, "converged"), 1.0);
        assert!(get_f(ep_xtp, "ll") >= get_f(&ep_p, "ll") - 1e-4);
        if get_f(ep_xtp, "sigma_u") < 1e-3 {
            bnd_hits += 1;
            assert!((ep_xtp.b[0] - ep_p.b[0]).abs() < 1e-4);
            assert!((ep_xtp.v[0].sqrt() - ep_p.v[0].sqrt()).abs() / ep_p.v[0].sqrt() < 5e-4);
        }

        // Black-box: Stata stops where the likelihood has settled, not at the pooled model.
        for (cmd, fits) in [
            (
                "xtprobit",
                [
                    [
                        -302.03874621551,
                        0.000810512184,
                        0.38475683606,
                        0.004109299978,
                    ],
                    [
                        -302.78235532784,
                        0.219652432952,
                        0.373717417491,
                        0.004169638861,
                    ],
                    [
                        -313.04815725755,
                        0.000015349679,
                        0.294065706011,
                        0.003497643685,
                    ],
                ],
            ),
            (
                "xtlogit",
                [
                    [
                        -302.07709927634,
                        0.001831551538,
                        0.629252629958,
                        0.011646726298,
                    ],
                    [
                        -302.93082006653,
                        0.367650228317,
                        0.608996476389,
                        0.011706935207,
                    ],
                    [
                        -313.08122778519,
                        0.0012758261,
                        0.475633251425,
                        0.009497773067,
                    ],
                ],
            ),
        ] {
            sb.eval(&format!("{cmd} yb x1 x2, re"))
                .unwrap_or_else(|e| panic!("{cmd} must converge: {e}"));
            let fit = sb.active_estimation().expect(cmd);
            assert_eq!(get_f(fit, "converged"), 1.0);
            assert_eq!(get_f(fit, "rank"), 4.0);
            let got = [get_f(fit, "ll"), get_f(fit, "sigma_u"), fit.b[0], fit.v[0]];
            for (got, stata) in got.into_iter().zip(fits[seed as usize - 101]) {
                assert!(
                    (got - stata).abs() < 1e-9 * stata.abs().max(1e-2),
                    "{cmd} seed={seed}: {got} vs {stata}"
                );
            }
        }
    }
    assert!(bnd_hits >= 2, "bnd_hits={bnd_hits}");
}

/// Bonus P2: `xtgee` exact scale invariance on tiny Gaussian outcomes (`y ~ 1e-6`)
#[test]
fn heavy_m2_xtgee_of_a_tiny_outcome() {
    let mut sg = StataSession::new(".");
    sg.run_script(
        r#"
clear all
set seed 20261220
set obs 480
gen int id = ceil(_n / 8)
bysort id: gen int t = _n
gen double u0 = rnormal()
bysort id (t): gen double u = 0.6 * u0[1]
gen double x1 = rnormal()
gen double x2 = rnormal()
gen double y0 = 1 + 0.6 * x1 - 0.4 * x2 + u + rnormal()
gen double y_tiny = 1e-6 * y0
xtset id t
"#,
    )
    .expect("xtgee tiny fixture");
    for corr in ["exch", "ar1", "uns"] {
        sg.eval(&format!("xtgee y0 x1 x2, corr({corr})"))
            .expect("xtgee unit scale");
        let e0 = sg.active_estimation().expect("e0").clone();
        sg.eval(&format!("xtgee y_tiny x1 x2, corr({corr})"))
            .expect("xtgee 1e-6 scale");
        let et = sg.active_estimation().expect("et");
        assert!((et.b[0] - e0.b[0] * 1e-6).abs() / (e0.b[0].abs() * 1e-6) < 1e-6);
        assert!((et.v[0].sqrt() - e0.v[0].sqrt() * 1e-6).abs() / (e0.v[0].sqrt() * 1e-6) < 1e-6);
        assert!((get_f(et, "chi2") - get_f(&e0, "chi2")).abs() / get_f(&e0, "chi2") < 1e-6);
    }
}

/// Multi-seed nested `cov(un) >= cov(ind)` invariant on growth models
/// (small slope SD 0.12, including exact seed 1202520). Must always converge with ll_un >= ll_ind.
#[test]
fn heavy_m2_unstructured_covariance_is_never_worse_than_independent() {
    for seed in [1202520u64].into_iter().chain(1202401..=1202460) {
        let mut sm = StataSession::new(".");
        sm.run_script(&format!(
            r#"
clear all
set seed {seed}
set obs 80
gen int id = _n
gen double a = rnormal()
gen double b = 0.4 * a + sqrt(1 - 0.16) * rnormal()
expand 6
bysort id: gen int t = _n - 1
gen double y = 1 + 0.5 * t + 0.7 * a + 0.12 * b * t + rnormal()
"#
        ))
        .expect("growth fixture");
        sm.eval("mixed y t || id: t, cov(ind)")
            .expect("mixed cov(ind)");
        let ll_ind = get_f(sm.active_estimation().expect("ind"), "ll");
        sm.eval("mixed y t || id: t, cov(un)")
            .expect("mixed cov(un)");
        let e_un = sm.active_estimation().expect("un");
        assert_eq!(
            get_f(e_un, "converged"),
            1.0,
            "seed {seed} failed to converge"
        );
        let ll_un = get_f(e_un, "ll");
        assert!(
            ll_un >= ll_ind - 1e-4,
            "seed {seed}: cov(un) ll={ll_un} < cov(ind) ll={ll_ind}"
        );
    }
}

/// P1-1: |rho| = 1 boundary in `mixed, cov(un)` must never report spurious
/// precision (`p < 0.001`) on `atr1_1_1_2` when the Cholesky diagonal collapses.
#[test]
fn heavy_m2_correlation_at_the_boundary_is_never_significant() {
    let mut s_rho = StataSession::new(".");
    s_rho
        .run_script(
            r#"
clear all
set seed 7130131
set obs 120
gen int id = _n
gen double a = rnormal()
expand 6
bysort id: gen int t = _n - 1
gen double y = 1 + 0.5 * t + 0.8 * a - 0.15 * a * t + rnormal()
"#,
        )
        .expect("seed 7130131 fixture");
    s_rho
        .eval("mixed y t || id: t, cov(un)")
        .expect("seed 7130131 mixed cov(un)");
    let er = s_rho.active_estimation().expect("er");
    assert_eq!(get_f(er, "converged"), 1.0);
    assert!((get_f(er, "ll") - (-1078.81473)).abs() < 1e-3);
    let kr = er.b.len();
    let atr = er.b[4];
    let se_atr = er.v[4 * kr + 4].sqrt();
    assert!(
        se_atr == 0.0 || (atr / se_atr).abs() < 0.5,
        "seed 7130131 spurious atr precision: atr={atr}, se_atr={se_atr}"
    );
    // Multi-seed |rho| = 1 sweep: 0 boundary fits may report spurious p < 0.001 (|z| > 3.29)
    let mut bnd_atr_count = 0usize;
    for (idx, seed) in (7130001u64..=7130040).enumerate() {
        let s_slope = [0.0, 0.02, 0.08, 0.15][idx % 4];
        let rho_true = [-1.0, -0.95, 0.0, 1.0][idx % 4];
        let mut sm = StataSession::new(".");
        sm.run_script(&format!(
            r#"
clear all
set seed {seed}
set obs 100
gen int id = _n
gen double a = rnormal()
gen double b = {rho_true} * a + sqrt(max(0, 1 - ({rho_true})^2)) * rnormal()
expand 6
bysort id: gen int t = _n - 1
gen double y = 1 + 0.5 * t + 0.8 * a + {s_slope} * b * t + rnormal()
"#
        ))
        .expect("rho sweep fixture");
        sm.eval("mixed y t || id: t, cov(un)")
            .expect("mixed cov(un) sweep");
        let e = sm.active_estimation().expect("e");
        let k = e.b.len();
        let a_hat = e.b[4];
        let se_a = e.v[4 * k + 4].sqrt();
        if a_hat.abs() >= 2.5 {
            bnd_atr_count += 1;
            assert!(
                se_a == 0.0 || (a_hat / se_a).abs() < 3.29,
                "seed {seed} spurious boundary atr significance: atr={a_hat}, se_atr={se_a}"
            );
        }
    }
    assert!(
        bnd_atr_count >= 10,
        "expected >= 10 boundary fits, got {bnd_atr_count}"
    );
}

/// Exact scale invariance of `mixed` from 1e-12 to 1e+12
/// (well past previous e^20 ~ 4.9e8 RE SD and e^25 ~ 7.2e10 residual SD ceilings).
#[test]
fn heavy_m2_mixed_is_invariant_to_scale_and_shift() {
    let mut s_big = StataSession::new(".");
    s_big
        .run_script(
            r#"
clear all
set seed 20261216
set obs 60
gen int id = _n
gen double u0 = rnormal()
gen double u1 = 0.81 * u0 + sqrt(1 - 0.81^2) * rnormal()
expand 15
bysort id: gen int t = _n
gen double x = rnormal()
gen double y1 = 10 + 2.5 * x + 1.66 * u1 * t + 5.0 * u0 + 10.0 * rnormal()
gen double y_gdp = y1 * 1e11
gen double y_tiny = y1 * 1e-11
"#,
        )
        .expect("extreme scale fixture");
    s_big
        .eval("mixed y1 x || id: t, cov(un)")
        .expect("mixed unit scale");
    let e_unit = s_big.active_estimation().expect("e_unit").clone();
    for (var, mult) in [("y_gdp", 1e11_f64), ("y_tiny", 1e-11_f64)] {
        s_big
            .eval(&format!("mixed {var} x || id: t, cov(un)"))
            .expect("mixed extreme scale");
        let es = s_big.active_estimation().expect("es");
        assert_eq!(get_f(es, "converged"), 1.0);
        let k = es.b.len();
        assert!((es.b[0] / mult - e_unit.b[0]).abs() / e_unit.b[0].abs() < 1e-5);
        assert!((es.b[2] - mult.ln() - e_unit.b[2]).abs() < 1e-4);
        assert!((es.b[3] - mult.ln() - e_unit.b[3]).abs() < 1e-4);
        assert!((es.b[4] - e_unit.b[4]).abs() < 1e-3);
        assert!((es.b[5] - mult.ln() - e_unit.b[5]).abs() < 1e-4);
        assert!(
            (es.v[2 * k + 2].sqrt() - e_unit.v[2 * k + 2].sqrt()).abs()
                / e_unit.v[2 * k + 2].sqrt()
                < 1e-3
        );
        assert!(
            (es.v[4 * k + 4].sqrt() - e_unit.v[4 * k + 4].sqrt()).abs()
                / e_unit.v[4 * k + 4].sqrt()
                < 5e-3
        );
    }

    // 10. Interior calendar-year `mixed y year || id: year, cov(un)` (`|atr| > 6`
    // in original coordinates despite interior centered correlation) must preserve `se(atr)`,
    // while a true `|rho| = 1` fit on raw calendar years still zeroes `se(atr)`.
    let mut s_yr = StataSession::new(".");
    s_yr.run_script(
        r#"
clear all
set seed 9200031
set obs 200
gen int id = _n
gen double a = rnormal()
gen double b = rnormal()
expand 10
bysort id: gen int year = 1990 + _n - 1
gen double y = 1 + 0.1 * (year - 1994.5) + 0.5 * a + 0.15 * b * (year - 1994.5) + 0.5 * rnormal()
"#,
    )
    .expect("seed 9200031 fixture");
    s_yr.eval("mixed y year || id: year, cov(un)")
        .expect("raw-year mixed cov(un)");
    let ey = s_yr.active_estimation().expect("ey");
    assert_eq!(get_f(ey, "converged"), 1.0);
    let ky = ey.b.len();
    assert!(
        ey.b[4] < -6.5,
        "expected original atr < -6.5, got {}",
        ey.b[4]
    );
    let se_atr_yr = ey.v[4 * ky + 4].sqrt();
    assert!(
        (se_atr_yr - 0.081124).abs() < 1e-3,
        "expected interior raw-year se(atr) ~ 0.0811, got {se_atr_yr}"
    );
    let mut s_yr_bnd = StataSession::new(".");
    s_yr_bnd
        .run_script(
            r#"
clear all
set seed 7130001
set obs 120
gen int id = _n
gen double a = rnormal()
expand 6
bysort id: gen int t = _n - 1
gen int year = 1990 + t
gen double y = 1 + 0.5 * t + 0.8 * a - 0.15 * a * t + rnormal()
"#,
        )
        .expect("raw-year boundary fixture");
    s_yr_bnd
        .eval("mixed y year || id: year, cov(un)")
        .expect("raw-year boundary mixed cov(un)");
    let eyb = s_yr_bnd.active_estimation().expect("eyb");
    let kyb = eyb.b.len();
    assert_eq!(
        eyb.v[4 * kyb + 4],
        0.0,
        "true |rho|=1 on raw year must still zero V[atr, atr]"
    );

    // 11. Exact translation invariance of `mixed` under large outcome mean (1e6)
    let mut s_sh = StataSession::new(".");
    s_sh.run_script(
        r#"
clear all
set seed 445566
set obs 120
gen int id = _n
gen double u = 0.8 * rnormal()
expand 8
bysort id: gen int t = _n
gen double x = rnormal()
gen double y0 = 1 + 0.5 * x + u + rnormal()
gen double y1m = 1e6 + y0
"#,
    )
    .expect("large-mean fixture");
    s_sh.eval("mixed y0 x || id:").expect("mixed y0");
    let e0 = s_sh.active_estimation().expect("e0").clone();
    s_sh.eval("mixed y1m x || id:").expect("mixed y1m");
    let e1m = s_sh.active_estimation().expect("e1m");
    let km = e0.b.len();
    assert!((get_f(e1m, "ll") - get_f(&e0, "ll")).abs() < 1e-6);
    assert!(((e1m.b[1] - 1e6) - e0.b[1]).abs() < 1e-4);
    assert!((e1m.v[2 * km + 2].sqrt() - e0.v[2 * km + 2].sqrt()).abs() < 1e-6);
    assert!((e1m.v[3 * km + 3].sqrt() - e0.v[3 * km + 3].sqrt()).abs() < 1e-6);

    // 12. `mixed ..., noconstant` when covariates span constant (`ibn.g`) at mean 1e5
    let mut s_nc = StataSession::new(".");
    s_nc.run_script(
        r#"
clear all
set seed 7788
set obs 120
gen int id = _n
gen double u = 0.8 * rnormal()
expand 8
bysort id: gen int t = _n
gen byte g = mod(_n, 3) + 1
gen double y0 = 1 + 0.5 * (g == 2) - 0.3 * (g == 3) + u + rnormal()
gen double y100k = 1e5 + y0
"#,
    )
    .expect("noconstant large-mean fixture");
    s_nc.eval("mixed y0 ibn.g, noconstant || id:")
        .expect("mixed y0 noconstant");
    let enc0 = s_nc.active_estimation().expect("enc0").clone();
    s_nc.eval("mixed y100k ibn.g, noconstant || id:")
        .expect("mixed y100k noconstant");
    let enc1 = s_nc.active_estimation().expect("enc1");
    let knc = enc0.b.len();
    assert!((get_f(enc1, "ll") - get_f(&enc0, "ll")).abs() < 1e-6);
    assert!(((enc1.b[0] - 1e5) - enc0.b[0]).abs() < 1e-4);
    assert!((enc1.v[3 * knc + 3].sqrt() - enc0.v[3 * knc + 3].sqrt()).abs() < 1e-6);
    assert!((enc1.v[4 * knc + 4].sqrt() - enc0.v[4 * knc + 4].sqrt()).abs() < 1e-6);
}

/// 12-seed sweep of separated dummy `d` in `meologit yo x d || id:`
/// must keep `rank = 5` and never produce spurious significance (`|z_d| < 0.1`).
#[test]
fn heavy_m2_separated_dummy_keeps_a_large_standard_error() {
    for seed in 1u64..=12 {
        let mut s_sep = StataSession::new(".");
        s_sep
            .run_script(&format!(
                r#"
clear all
set seed {seed}
set obs 200
gen int id = _n
gen double a = rnormal()
gen byte female = runiform() > 0.5
expand 4
bysort id: gen int year = 2004 + _n
gen double x = rnormal()
gen double eta = 0.5 * x + 0.8 * a + 0.3 * female
gen int yo = 1 + (eta + logit(runiform()) > -1) + (eta + logit(runiform()) > 1.5)
gen byte d = (yo == 3 & runiform() < 0.2)
"#
            ))
            .expect("separated meologit fixture");
        s_sep
            .eval("meologit yo x d || id:")
            .expect("meologit separated d");
        let es = s_sep.active_estimation().expect("es");
        assert_eq!(get_f(es, "rank"), 5.0, "seed {seed} dropped rank");
        let ks = es.b.len();
        let se_d = es.v[ks + 1].sqrt();
        assert!(
            se_d == 0.0 || (es.b[1] / se_d).abs() < 0.1,
            "seed {seed} spurious separated-dummy significance: b_d={}, se_d={se_d}",
            es.b[1]
        );
    }
}

/// Separated group coded as factor base (`i.region`), inverse dummy (`!d`),
/// and 1/2 indicator across `meoprobit`/`meologit` (RE & fixed-only) must keep exact chi2
/// invariance across codings and never report spurious significance (`|z| < 0.1`).
#[test]
fn heavy_m2_separated_base_level_across_codings() {
    for seed in 1u64..=8 {
        let mut s_reg = StataSession::new(".");
        s_reg
            .run_script(&format!(
                r#"
clear all
set seed {seed}
set obs 200
gen int id = _n
gen double a = rnormal()
gen byte region = 2 + floor(3 * runiform())
replace region = 1 if _n <= 5
expand 4
gen double x = rnormal()
gen double eta = 0.5 * x + 0.8 * a
gen int yo = 1 + (eta + logit(runiform()) > -1) + (eta + logit(runiform()) > 1.5)
replace yo = 3 if region == 1
gen byte d = (region == 1)
gen byte nd = !d
gen byte d12 = 1 + d
"#
            ))
            .expect("separated base-level fixture");
        for (cmd, col_idx, expect_rk) in [
            ("meoprobit yo x i.region || id:", 2usize, 7.0),
            ("meologit yo x i.region || id:", 2usize, 7.0),
            ("meologit yo x i.region", 2usize, 6.0),
            ("meoprobit yo x i.region", 2usize, 6.0),
        ] {
            s_reg.eval(cmd).expect(cmd);
            let er = s_reg.active_estimation().expect("er");
            let k = er.b.len();
            let se = er.v[col_idx * k + col_idx].sqrt();
            assert_eq!(
                get_f(er, "rank"),
                expect_rk,
                "seed {seed} `{cmd}` rank mismatch"
            );
            assert!(
                se > 0.0 && (er.b[col_idx] / se).abs() < 0.1,
                "seed {seed} `{cmd}` spurious separated base-level z: b={}, se={se}",
                er.b[col_idx]
            );
        }
        // Exact coding invariance across `d`, `!d`, and `1 + d`
        let mut chi2s = Vec::new();
        for vname in ["d", "nd", "d12"] {
            s_reg
                .eval(&format!("meologit yo x {vname} || id:"))
                .expect("meologit coding");
            let ec = s_reg.active_estimation().expect("ec");
            let k = ec.b.len();
            let se = ec.v[k + 1].sqrt();
            assert_eq!(get_f(ec, "rank"), 5.0, "seed {seed} `{vname}` rank");
            assert!(
                se > 0.0 && (ec.b[1] / se).abs() < 0.1,
                "seed {seed} `{vname}` bad sep SE: b={}, se={se}",
                ec.b[1]
            );
            chi2s.push(get_f(ec, "chi2"));
        }
        assert!(
            (chi2s[0] - chi2s[1]).abs() < 1e-2 && (chi2s[0] - chi2s[2]).abs() < 1e-2,
            "seed {seed} coding chi2 drift: {chi2s:?}"
        );
    }
}

/// Zero-panel-variance, nested, random-slope, `xtmelogit`,
/// `melogit`/`xtlogit`/`xtprobit` base-level separation, `mepoisson`, `metobit`, and
/// `xtpoisson, re normal` must report full rank, positive huge SE (`|z| < 0.1`), exact `N`,
/// and exact `chi2` invariance across `d`/`!d` and `i.region`/`ib2.region`.
#[test]
fn heavy_m2_separation_across_estimators() {
    {
        let mut s_r10 = StataSession::new(".");
        // Zero-panel-variance `meologit` / `meoprobit` (both `var == 0` boundary and Repro A `var > 0`)
        for (extra, seed_a) in [("", 501u64), ("gen double a = 0 * rnormal()\n", 501u64)] {
            s_r10
                .run_script(&format!(
                    r#"
clear all
set seed {seed_a}
set obs 80
gen int id = _n
{extra}gen byte region = 2 + floor(3 * runiform())
replace region = 1 if _n <= 12
expand 3
gen double x = rnormal()
gen int yo = 1 + (0.5 * x + logit(runiform()) > -1) + (0.5 * x + logit(runiform()) > 1.5)
replace yo = 3 if region == 1
gen byte d = (region == 1)
gen byte nd = !d
"#
                ))
                .expect("R10 Repro A fixture");
            for cmd in ["meologit", "meoprobit"] {
                s_r10.eval(&format!("{cmd} yo x d || id:")).expect(cmd);
                let e_d = s_r10.active_estimation().expect("e_d").clone();
                let k = e_d.b.len();
                let se_d = e_d.v[k + 1].sqrt();
                let expect_rk = 4.0 + if e_d.b[k - 1] > 1e-8 { 1.0 } else { 0.0 };
                assert_eq!(
                    get_f(&e_d, "rank"),
                    expect_rk,
                    "{cmd} zero-var rank (var={})",
                    e_d.b[k - 1]
                );
                assert!(
                    se_d > 0.0 && (e_d.b[1] / se_d).abs() < 0.1,
                    "{cmd} zero-var d false sig: b={} se={se_d}",
                    e_d.b[1]
                );
                s_r10.eval(&format!("{cmd} yo x nd || id:")).expect(cmd);
                let e_nd = s_r10.active_estimation().expect("e_nd");
                assert!((get_f(&e_d, "chi2") - get_f(e_nd, "chi2")).abs() < 1e-2);
            }
        }

        // Nested, random-slope, `xtmelogit`, `melogit`/`xtlogit`/`xtprobit`, `mepoisson`, `metobit`, `xtpoisson, re normal`
        s_r10
            .run_script(
                r#"
clear all
set seed 5
set obs 120
gen int id = _n
gen int g = ceil(_n / 10)
gen double a = rnormal()
gen double ag = 0.6 * rnormal()
bysort g (id): replace ag = ag[1]
gen byte region = 2 + floor(3 * runiform())
replace region = 1 if _n <= 12
expand 4
gen double x = rnormal()
gen double eta = 0.5 * x + 0.7 * a + ag
gen byte yb = (eta + logit(runiform()) > 0)
replace yb = 1 if region == 1
gen int yo = 1 + (eta + logit(runiform()) > -1) + (eta + logit(runiform()) > 1.5)
replace yo = 3 if region == 1
gen int yc = floor(exp(0.3 + 0.5 * x + 0.5 * a + 0.4 * ag) + 2 * runiform())
replace yc = 0 if region == 1
gen double yt = max(0, 1 + 0.5 * x + 0.6 * a + 0.4 * ag + rnormal())
replace yt = 0 if region == 1
gen byte d = (region == 1)
gen byte nd = !d
"#,
            )
            .expect("R10 multi-family fixture");

        // Nested & random-slope ordered/count/tobit models: `d` vs `nd` and `i.region` vs `ib2.region`
        for (c1, c2, idx1, non_re_k) in [
            (
                "meologit yo x d || g: || id:",
                "meologit yo x nd || g: || id:",
                1usize,
                4usize,
            ),
            (
                "meoprobit yo x d || id: x",
                "meoprobit yo x nd || id: x",
                1usize,
                4usize,
            ),
            (
                "meologit yo x i.region || g: || id:",
                "meologit yo x ib2.region || g: || id:",
                2usize,
                6usize,
            ),
            (
                "mepoisson yc x d || g: || id:",
                "mepoisson yc x nd || g: || id:",
                1usize,
                3usize,
            ),
            (
                "metobit yt x d || g: || id:, ll(0)",
                "metobit yt x nd || g: || id:, ll(0)",
                1usize,
                4usize,
            ),
            (
                "xtpoisson yc x d, re normal i(id)",
                "xtpoisson yc x nd, re normal i(id)",
                1usize,
                3usize,
            ),
        ] {
            s_r10.eval(c1).expect(c1);
            let e1 = s_r10.active_estimation().expect("e1").clone();
            let k = e1.b.len();
            let se1 = e1.v[idx1 * k + idx1].sqrt();
            let rk1 = get_f(&e1, "rank");
            assert!(
                rk1 >= non_re_k as f64,
                "`{c1}` dropped non-RE parameter: rank={rk1} < {non_re_k}"
            );
            assert!(
                se1 > 0.0 && (e1.b[idx1] / se1).abs() < 0.1,
                "`{c1}` false sig: b={} se={se1}",
                e1.b[idx1]
            );
            s_r10.eval(c2).expect(c2);
            let e2 = s_r10.active_estimation().expect("e2");
            assert_eq!(get_f(e2, "rank"), rk1, "`{c1}` vs `{c2}` rank mismatch");
            assert!(
                (get_f(&e1, "chi2") - get_f(e2, "chi2")).abs() < 1e-2 * get_f(&e1, "chi2").max(1.0),
                "`{c1}` vs `{c2}` chi2 drift: {} vs {}",
                get_f(&e1, "chi2"),
                get_f(e2, "chi2")
            );
        }

        // `xtmelogit` keeps all N=480 rows for both `d` and `i.region`, with full rank and huge SE
        for (cmd, idx, rk) in [
            ("xtmelogit yb x d || id:", 1usize, 4.0),
            ("xtmelogit yb x i.region || id:", 2usize, 6.0),
        ] {
            s_r10.eval(cmd).expect(cmd);
            let ex = s_r10.active_estimation().expect("ex");
            let k = ex.b.len();
            let se = ex.v[idx * k + idx].sqrt();
            assert_eq!(get_f(ex, "N"), 480.0, "`{cmd}` must not drop rows");
            assert_eq!(get_f(ex, "rank"), rk, "`{cmd}` rank");
            assert!(
                se > 0.0 && (ex.b[idx] / se).abs() < 0.1,
                "`{cmd}` false sig"
            );
        }

        // `melogit`, `xtlogit, re`, `xtprobit, re` drop the 48 separated base-level rows (N=432)
        // and achieve exact chi2 invariance across `i.region` and `ib2.region`
        for (c1, c2) in [
            (
                "melogit yb x i.region || id:",
                "melogit yb x ib2.region || id:",
            ),
            (
                "xtlogit yb x i.region, re i(id)",
                "xtlogit yb x ib2.region, re i(id)",
            ),
            (
                "xtprobit yb x i.region, re i(id)",
                "xtprobit yb x ib2.region, re i(id)",
            ),
        ] {
            s_r10.eval(c1).expect(c1);
            let e1 = s_r10.active_estimation().expect("e1").clone();
            s_r10.eval(c2).expect(c2);
            let e2 = s_r10.active_estimation().expect("e2");
            assert_eq!(get_f(&e1, "N"), 432.0, "`{c1}` expected N=432");
            assert_eq!(get_f(e2, "N"), 432.0, "`{c2}` expected N=432");
            assert_eq!(get_f(&e1, "rank"), 5.0, "`{c1}` expected rank=5");
            assert!(
                (get_f(&e1, "chi2") - get_f(e2, "chi2")).abs() < 1e-3,
                "`{c1}` vs `{c2}` chi2 drift: {} vs {}",
                get_f(&e1, "chi2"),
                get_f(e2, "chi2")
            );
        }
    }
}

/// Collapsed variance/ancillary parameters (`me* cov(un)` with zero
/// slope variance OIM & robust, `xtnbreg, re` without overdispersion, `mixed cov(un)` with zero
/// slope variance) and `vce(opg)` with `g0 == active_count` must NEVER inflate SEs of
/// well-identified parameters, while combined separation + zero slope variance keeps both
/// blocks clean.
#[test]
fn heavy_m2_collapsed_variances_leave_other_standard_errors_alone() {
    {
        let mut s_r11 = StataSession::new(".");
        // `melogit, cov(un)` seed 44 (OIM & robust) vs RI model without empty random slope
        s_r11
            .run_script(
                r#"
clear all
set seed 44
set obs 200
gen int id = _n
gen double a = 0.8 * rnormal()
gen double ax = 0 * rnormal()
expand 4
bysort id: gen int t = _n
sort id t
gen double x = rnormal()
gen double w2 = rnormal() + 0.3 * x
gen double eta = 0.5 * x - 0.3 * w2 + a + ax * x
gen double u1 = runiform()
gen byte yb = (eta + logit(u1) > 0)
"#,
            )
            .expect("R11 melogit fixture");
        for (ri_cmd, un_cmd) in [
            (
                "melogit yb x w2 || id:",
                "melogit yb x w2 || id: x, cov(un)",
            ),
            (
                "melogit yb x w2 || id:, vce(robust)",
                "melogit yb x w2 || id: x, cov(un) vce(robust)",
            ),
        ] {
            s_r11.eval(ri_cmd).expect(ri_cmd);
            let e0 = s_r11.active_estimation().expect("e0").clone();
            let k0 = e0.b.len();
            let sx0 = e0.v[0].sqrt();
            let sw0 = e0.v[k0 + 1].sqrt();
            s_r11.eval(un_cmd).expect(un_cmd);
            let e1 = s_r11.active_estimation().expect("e1");
            let k1 = e1.b.len();
            let sx1 = e1.v[0].sqrt();
            let sw1 = e1.v[k1 + 1].sqrt();
            assert!(
                (sx1 - sx0).abs() / sx0 < 0.05 && (sw1 - sw0).abs() / sw0 < 0.05,
                "`{un_cmd}` SE inflated vs RI: x {sx0}->{sx1}, w2 {sw0}->{sw1}"
            );
        }

        // `xtnbreg, re` seed 40169 (Poisson, no overdispersion) vs `xtpoisson, re`
        s_r11
            .run_script(
                r#"
clear all
set seed 40169
set obs 150
gen int id = _n
gen double a = 0.5 * rnormal()
expand 5
bysort id: gen int t = _n
sort id t
gen double x = rnormal()
gen byte treat = runiform() < 0.5
gen double mu = exp(0.7 + 0.3 * x + 0.2 * treat + a + 0 * rnormal())
gen double u = runiform()
gen int yc = 0
gen double p = exp(-mu)
gen double F = p
forvalues k = 1/60 {
    quietly replace yc = `k' if u > F
    quietly replace p = p * mu / `k'
    quietly replace F = F + p
}
xtset id t
"#,
            )
            .expect("R11 xtnbreg fixture");
        s_r11.eval("xtpoisson yc x i.treat, re").expect("xtpoisson");
        let ep = s_r11.active_estimation().expect("ep").clone();
        let kp = ep.b.len();
        let sp_x = ep.v[0].sqrt();
        let sp_t = ep.v[2 * kp + 2].sqrt();
        s_r11.eval("xtnbreg yc x i.treat, re").expect("xtnbreg");
        let en = s_r11.active_estimation().expect("en");
        let kn = en.b.len();
        let sn_x = en.v[0].sqrt();
        let sn_t = en.v[2 * kn + 2].sqrt();
        assert!(
            (sn_x - sp_x).abs() / sp_x < 0.02 && (sn_t - sp_t).abs() / sp_t < 0.02,
            "xtnbreg 40169 SE drift vs xtpoisson: x {sp_x}->{sn_x}, treat {sp_t}->{sn_t}"
        );

        // `mixed, cov(un)` seed 6187 (zero slope variance) vs RI `mixed`: `lnsig_e` & `lns1_1_2` SEs
        s_r11
            .run_script(
                r#"
clear all
set seed 6187
set obs 400
gen int id = _n
gen double a = rnormal()
gen double b = 0 * rnormal()
expand 4
bysort id: gen int t = _n
sort id t
gen double tc = t - 2.5
gen double x = rnormal()
gen double e = rnormal()
gen double y = 10 + 0.5 * x + 0.2 * t + a + b * tc + e
"#,
            )
            .expect("R11 mixed fixture");
        s_r11.eval("mixed y x t || id:").expect("mixed ri");
        let em0 = s_r11.active_estimation().expect("em0").clone();
        let km0 = em0.b.len();
        let se_e0 = em0.v[(km0 - 1) * km0 + (km0 - 1)].sqrt();
        s_r11
            .eval("mixed y x t || id: t, cov(un)")
            .expect("mixed un");
        let em1 = s_r11.active_estimation().expect("em1");
        let km1 = em1.b.len();
        let se_e1 = em1.v[(km1 - 1) * km1 + (km1 - 1)].sqrt();
        let lns2_idx = em1
            .stripes
            .iter()
            .position(|(eq, _)| eq == "lns1_1_2")
            .expect("lns1_1_2");
        let se_lns2 = em1.v[lns2_idx * km1 + lns2_idx].sqrt();
        assert!(
            (se_e1 - se_e0).abs() / se_e0 < 0.05 && se_lns2 > 0.01 && se_lns2 < 0.2,
            "mixed 6187 SE drift: lnsig_e {se_e0}->{se_e1}, lns1_1_2={se_lns2}"
        );

        // Combined separated dummy + zero slope variance in `cov(un)`: Branch B keeps `d` non-sig
        // AND keeps well-identified `x` and variance SEs clean
        s_r11
            .run_script(
                r#"
clear all
set seed 44
set obs 120
gen int id = _n
gen double a = 0.8 * rnormal()
gen byte d = (_n <= 12)
expand 4
gen double x = rnormal()
gen int yo = 1 + (0.5 * x + a + logit(runiform()) > -1) + (0.5 * x + a + logit(runiform()) > 1.5)
replace yo = 3 if d == 1
"#,
            )
            .expect("R11 combined sep + cov(un)");
        s_r11.eval("meologit yo x d || id:").expect("meologit ri");
        let er0 = s_r11.active_estimation().expect("er0").clone();
        let sx_ri = er0.v[0].sqrt();
        s_r11
            .eval("meologit yo x d || id: x, cov(un)")
            .expect("meologit sep cov(un)");
        let er1 = s_r11.active_estimation().expect("er1");
        let kr1 = er1.b.len();
        let sx_un = er1.v[0].sqrt();
        let sd_un = er1.v[kr1 + 1].sqrt();
        assert!(
            sd_un > 0.0 && (er1.b[1] / sd_un).abs() < 0.1 && (sx_un - sx_ri).abs() / sx_ri < 0.35,
            "combined sep + cov(un) bad SEs: d b={} se={sd_un}, x {sx_ri}->{sx_un}",
            er1.b[1]
        );
    }
}

/// Exact shift-invariance of `i.treat##c.year` vs `i.treat##c.yc`
/// interaction SE across nested `melogit`, `meologit`, `mepoisson`, and `xtmelogit`.
#[test]
fn heavy_m2_year_interactions_are_invariant_to_centring() {
    let mut s_int = StataSession::new(".");
    s_int
        .run_script(
            r#"
clear all
set seed 1
set obs 100
gen int g = ceil(_n / 10)
gen int id = _n
gen byte treat = runiform() > 0.5
gen double a = rnormal()
expand 5
bysort id: gen int year = 2004 + _n
gen double yc = year - 2007
gen double x = rnormal()
gen double e = 0.5 * x + a + 0.1 * yc + 0.15 * treat * yc + logit(runiform())
gen byte yb = e > 0
gen int yo = 1 + (e > -1) + (e > 1.5)
gen int ycnt = floor(exp(0.2 + 0.3 * x + 0.4 * a + 0.05 * yc + 0.08 * treat * yc) + 2 * runiform())
"#,
        )
        .expect("interaction shift fixture");
    for (cmd_raw, cmd_cen) in [
        (
            "melogit yb x i.treat##c.year || g: || id:",
            "melogit yb x i.treat##c.yc || g: || id:",
        ),
        (
            "meologit yo x i.treat##c.year || g: || id:",
            "meologit yo x i.treat##c.yc || g: || id:",
        ),
        (
            "mepoisson ycnt x i.treat##c.year || g: || id:",
            "mepoisson ycnt x i.treat##c.yc || g: || id:",
        ),
        (
            "xtmelogit yb x i.treat##c.year || g: || id:",
            "xtmelogit yb x i.treat##c.yc || g: || id:",
        ),
    ] {
        s_int.eval(cmd_raw).expect(cmd_raw);
        let e_raw = s_int.active_estimation().expect("e_raw").clone();
        s_int.eval(cmd_cen).expect(cmd_cen);
        let e_cen = s_int.active_estimation().expect("e_cen");
        let k = e_raw.b.len();
        // Interaction `1.treat#c.year` is at index 5 (`x`, `0b.treat`, `1.treat`, `year`, `0b.treat#c.year`, `1.treat#c.year`)
        let int_idx = e_raw
            .stripes
            .iter()
            .position(|(_, name)| name == "1.treat#c.year")
            .expect("1.treat#c.year stripe");
        let b_raw = e_raw.b[int_idx];
        let b_cen = e_cen.b[int_idx];
        let se_raw = e_raw.v[int_idx * k + int_idx].sqrt();
        let se_cen = e_cen.v[int_idx * k + int_idx].sqrt();
        assert!(
            (b_raw - b_cen).abs() < 1e-5,
            "`{cmd_raw}` b drift: {b_raw} vs {b_cen}"
        );
        assert!(
            (se_raw - se_cen).abs() / se_cen.max(1e-12) < 1e-4,
            "`{cmd_raw}` se drift: {se_raw} vs {se_cen}"
        );
    }
}

/// Strong panel heterogeneity (`sigma_u = 2.5..7.0` for `xtlogit, re` and
/// `1.8..4.0` for `xtprobit, re`, plus large-`|xb|` `nev_mar`-like panels) must converge
/// cleanly (`rc = 0`, `e(converged) = 1`, full `e(rank)`, well-behaved finite SEs) with zero
/// `r(430)` aborts or frozen-grid Hessian blowups.
#[test]
fn heavy_m2_strong_panel_heterogeneity_converges() {
    for su in [2.5_f64, 3.0, 4.0, 5.0, 7.0] {
        for rep in 1u64..=3 {
            let seed = 51000 + (su * 100.0) as u64 + rep;
            let mut s_hi = StataSession::new(".");
            s_hi.run_script(&format!(
                r#"
clear all
set seed {seed}
set obs 160
gen int id = _n
gen double u = {su} * rnormal()
expand 6
bysort id: gen int t = _n
gen double x1 = rnormal()
gen double x2 = rnormal()
gen byte y = runiform() < invlogit(-0.3 + 0.6 * x1 - 0.4 * x2 + u)
xtset id t
"#
            ))
            .expect("high-sigma xtlogit fixture");
            s_hi.eval("xtlogit y x1 x2, re")
                .unwrap_or_else(|e| panic!("xtlogit su={su} seed={seed} failed: {e}"));
            let e = s_hi.active_estimation().expect("xtlogit est");
            let se_x1 = e.v[0].sqrt();
            assert_eq!(get_f(e, "converged"), 1.0, "xtlogit su={su} seed={seed}");
            assert_eq!(get_f(e, "rank"), 4.0, "xtlogit su={su} seed={seed} rank");
            assert!(
                get_f(e, "sigma_u") > 1.0 && se_x1 > 0.02 && se_x1 < 1.5,
                "xtlogit su={su} seed={seed} bad est: sigu={} se_x1={se_x1}",
                get_f(e, "sigma_u")
            );
        }
    }
    for su in [1.8_f64, 2.4, 3.0, 4.0] {
        for rep in 1u64..=3 {
            let seed = 52000 + (su * 100.0) as u64 + rep;
            let mut s_hi = StataSession::new(".");
            s_hi.run_script(&format!(
                r#"
clear all
set seed {seed}
set obs 160
gen int id = _n
gen double u = {su} * rnormal()
expand 6
bysort id: gen int t = _n
gen double x1 = rnormal()
gen double x2 = rnormal()
gen byte y = (-0.2 + 0.5 * x1 - 0.3 * x2 + u + rnormal()) > 0
xtset id t
"#
            ))
            .expect("high-sigma xtprobit fixture");
            s_hi.eval("xtprobit y x1 x2, re")
                .unwrap_or_else(|e| panic!("xtprobit su={su} seed={seed} failed: {e}"));
            let e = s_hi.active_estimation().expect("xtprobit est");
            let se_x1 = e.v[0].sqrt();
            assert_eq!(get_f(e, "converged"), 1.0, "xtprobit su={su} seed={seed}");
            assert_eq!(get_f(e, "rank"), 4.0, "xtprobit su={su} seed={seed} rank");
            assert!(
                get_f(e, "sigma_u") > 0.8 && se_x1 > 0.02 && se_x1 < 1.5,
                "xtprobit su={su} seed={seed} bad est: sigu={} se_x1={se_x1}",
                get_f(e, "sigma_u")
            );
        }
    }
    // Large-|xb| strong-heterogeneity panel (`|xb| > 20`, `sigma_u ~ 8`, `nev_mar`-like):
    // must keep adaptive quadrature active and report SPD OIM SEs (not 300+ spectral-floor blowup)
    let mut s_nm = StataSession::new(".");
    s_nm.run_script(
        r#"
clear all
set seed 53001
set obs 300
gen int id = _n
gen double u = 8.0 * rnormal()
gen double grade = 12 + 2 * rnormal()
expand 6
bysort id: gen int t = _n
gen double age = 19 + 2 * t
gen byte y = runiform() < invlogit(14 - 0.9 * age + 0.7 * grade + u)
xtset id t
"#,
    )
    .expect("large-xb high-sigma fixture");
    s_nm.eval("xtlogit y age grade, re")
        .expect("large-xb xtlogit must converge");
    let enm = s_nm.active_estimation().expect("enm");
    let se_age = enm.v[0].sqrt();
    assert_eq!(get_f(enm, "converged"), 1.0);
    assert_eq!(get_f(enm, "rank"), 4.0);
    assert!(
        get_f(enm, "sigma_u") > 4.0 && se_age > 0.01 && se_age < 1.0,
        "large-xb high-sigma bad SE: sigu={} b_age={} se_age={se_age}",
        get_f(enm, "sigma_u"),
        enm.b[0]
    );
}

/// Contracts:
/// (a) High-order Gauss-Hermite (`intpoints(60/64/80/195)`) across `xtlogit`, `xtprobit`,
///     `melogit`, and `xtpoisson, re normal` must match exact log-space weights with zero
///     tail-floor overflow (`e(ll) < 0` and invariance across 64 vs 195).
#[test]
fn heavy_m2_quadrature_on_hard_panels() {
    {
        let mut s_ip = StataSession::new(".");
        s_ip.run_script(
            r#"
clear all
set seed 99
set obs 200
gen int id = _n
gen double u = 0.8 * rnormal()
expand 5
bysort id: gen int t = _n
gen double x1 = rnormal()
gen double x2 = runiform() < 0.4
gen byte y = runiform() < invlogit(-0.3 + 0.6 * x1 - 0.4 * x2 + u)
gen int yc = floor(exp(0.2 + 0.4 * x1 - 0.3 * x2 + 0.5 * u) + runiform())
xtset id t
"#,
        )
        .expect("R13 intpoints fixture");
        s_ip.eval("xtlogit y x1 x2, re intpoints(64)")
            .expect("xtlogit intpoints(64)");
        let e64 = s_ip.active_estimation().expect("e64").clone();
        s_ip.eval("xtlogit y x1 x2, re intpoints(195)")
            .expect("xtlogit intpoints(195)");
        let e195 = s_ip.active_estimation().expect("e195").clone();
        assert_eq!(get_f(&e64, "converged"), 1.0);
        assert_eq!(get_f(&e195, "converged"), 1.0);
        assert!(get_f(&e64, "ll") < -500.0 && get_f(&e195, "ll") < -500.0);
        assert!(
            (get_f(&e64, "ll") - get_f(&e195, "ll")).abs() < 1e-6,
            "intpoints(64) vs (195) ll drift: {} vs {}",
            get_f(&e64, "ll"),
            get_f(&e195, "ll")
        );
        assert!(
            (e64.v[0].sqrt() - e195.v[0].sqrt()).abs() < 1e-6,
            "intpoints(64) vs (195) se drift"
        );
        for cmd in [
            "xtprobit y x1 x2, re intpoints(60)",
            "melogit y x1 x2 || id:, intpoints(64)",
            "xtpoisson yc x1 x2, re normal intpoints(64)",
        ] {
            s_ip.eval(cmd).unwrap_or_else(|e| panic!("{cmd}: {e}"));
            let e = s_ip.active_estimation().expect(cmd);
            assert_eq!(get_f(e, "converged"), 1.0, "{cmd}");
            assert!(get_f(e, "ll") < -500.0, "{cmd} bad ll {}", get_f(e, "ll"));
            assert!(e.v[0].sqrt() > 0.02 && e.v[0].sqrt() < 0.5, "{cmd} bad se");
        }
    }

    // (b) Persistent / rarely-switching panels (2% switchers, seed 910631 +
    //     neighbors) converge in Stata, with the numbers below and never with collapsed SEs.
    for seed in [910_631u64, 910_621, 910_625, 910_635] {
        let mut s_per = StataSession::new(".");
        s_per
            .run_script(&format!(
                r#"
clear all
set seed {seed}
set obs 300
gen int id = _n
gen double gx = rnormal()
gen byte fem = runiform() < 0.5
gen byte base = runiform() < invlogit(logit(0.5) + 0.5 * gx - 0.3 * fem)
gen byte switcher = runiform() < 0.02
expand 6
bysort id: gen int t = _n
by id: gen int sp = 2 + floor((6 - 1) * runiform()) if _n == 1
by id: replace sp = sp[1]
gen byte y = base
replace y = 1 - base if switcher & t >= sp
gen double x1 = 20 + t + 3 * gx
gen double x2 = fem
xtset id t
"#
            ))
            .expect("persistent switcher fixture");
        for cmd in ["xtlogit", "xtprobit"] {
            s_per
                .eval(&format!("{cmd} y x1 x2, re"))
                .unwrap_or_else(|e| panic!("{cmd} seed={seed}: {e}"));
            let est = s_per.active_estimation().expect("converged est");
            let k = est.b.len();
            let se2 = est.v[k + 1].sqrt();
            assert_eq!(get_f(est, "converged"), 1.0, "{cmd} seed={seed}");
            assert!(
                get_f(est, "ll") <= 0.0 && se2 > 0.25 && (est.b[1] / se2).abs() < 10.0,
                "{cmd} seed={seed} collapsed SE: ll={} b2={} se2={se2}",
                get_f(est, "ll"),
                est.b[1]
            );
            let stata = match (cmd, seed) {
                ("xtlogit", 910_631) => {
                    [-208.783594987, 6.4236386753, -1.72189559272, 0.559452063025]
                }
                ("xtprobit", 910_631) => [
                    -246.380779012,
                    15.7769073806,
                    -0.916564552712,
                    0.818909614287,
                ],
                ("xtlogit", 910_621) => [
                    -209.168193216,
                    6.43796160053,
                    -0.01383300475,
                    0.883402713565,
                ],
                _ => continue,
            };
            let got = [
                get_f(est, "ll"),
                get_f(est, "sigma_u"),
                est.b[1],
                est.v[k + 1],
            ];
            for (got, stata) in got.into_iter().zip(stata) {
                assert!(
                    (got - stata).abs() < 1e-8 * stata.abs().max(1e-1),
                    "{cmd} seed={seed}: {got} vs {stata}"
                );
            }
        }
    }

    // (c) `intmethod(aghermite)` safeguarded 1D mode Newton must never enter the `0 <-> -6`
    //     limit cycle on shifted/symmetric panels, keeping SEs tight vs exact
    //     dense quadrature.
    {
        let mut s_agh = StataSession::new(".");
        s_agh
            .run_script(
                r#"
clear all
set seed 5015
set obs 150
gen int id = _n
gen double u = 2.4 * rnormal()
expand 3
bysort id: gen int t = _n
gen double x1 = rnormal()
gen double x2 = runiform() < 0.4
gen byte y = runiform() < invlogit(3.0 + 0.8 * x1 - 0.5 * x2 + u)
xtset id t
"#,
            )
            .expect("R13 aghermite shifted fixture");
        s_agh
            .eval("xtlogit y x1 x2, re intpoints(30)")
            .expect("xtlogit 30pt ref");
        let e_ref = s_agh.active_estimation().expect("e_ref").clone();
        s_agh
            .eval("xtlogit y x1 x2, re intmethod(aghermite)")
            .expect("xtlogit aghermite");
        let e_agh = s_agh.active_estimation().expect("e_agh");
        let k = e_ref.b.len();
        let se1_ref = e_ref.v[0].sqrt();
        let se2_ref = e_ref.v[k + 1].sqrt();
        let se1_agh = e_agh.v[0].sqrt();
        let se2_agh = e_agh.v[k + 1].sqrt();
        assert_eq!(get_f(e_agh, "converged"), 1.0);
        assert!(
            (se1_agh - se1_ref).abs() / se1_ref < 0.05
                && (se2_agh - se2_ref).abs() / se2_ref < 0.05,
            "aghermite SE drift vs 30pt MLE: x1 {se1_ref}->{se1_agh}, x2 {se2_ref}->{se2_agh}"
        );
    }
}

/// `[iw=c*w]` for `xtlogit, re` and `xtprobit, re`: the same fit for survey-scale weights (`5000`,
/// `100000`), Stata's own numbers for tiny ones (`1e-4`), where its tolerances stop it earlier, and
/// for weighted panels that rarely switch.
#[test]
fn heavy_m2_importance_weight_scale() {
    {
        let mut s_iw = StataSession::new(".");
        s_iw.run_script(
            r#"
clear all
set seed 99
set obs 600
gen int id = _n
gen double u = 2 * rnormal()
expand 5
bysort id: gen int t = _n
gen double x1 = rnormal()
gen double x2 = runiform() < 0.4
gen byte y = runiform() < normal(-0.3 + 0.6 * x1 - 0.4 * x2 + u)
gen double w0 = 1 + (mod(id, 3) == 0)
gen double w_tiny = 1e-4 * w0
gen double w_5k = 5000 * w0
gen double w_100k = 100000 * w0
xtset id t
"#,
        )
        .expect("R14 iweight fixture");
        for cmd_name in ["xtlogit", "xtprobit"] {
            s_iw.eval(&format!("{cmd_name} y x1 x2 [iw=w0], re"))
                .expect("base iweight fit");
            let e0 = s_iw.active_estimation().expect("e0").clone();
            let k = e0.b.len();
            assert_eq!(get_f(&e0, "converged"), 1.0);
            let ll0 = get_f(&e0, "ll");
            let sig0 = get_f(&e0, "sigma_u");
            s_iw.eval(&format!("{cmd_name} y x1 x2 [iw=w_tiny], re"))
                .unwrap_or_else(|e| panic!("{cmd_name} [iw=w_tiny] failed: {e}"));
            let e = s_iw.active_estimation().expect("tiny weights");
            let stata = match cmd_name {
                "xtlogit" => [
                    -0.1967231958154,
                    3.13080030238,
                    1.03272796824,
                    44.5227038327,
                ],
                _ => [
                    -0.19675091183917,
                    1.78060597562,
                    0.58627079132,
                    13.4916537521,
                ],
            };
            let got = [get_f(e, "ll"), get_f(e, "sigma_u"), e.b[0], e.v[0]];
            for (got, stata) in got.into_iter().zip(stata) {
                assert!(
                    (got - stata).abs() < 1e-9 * stata.abs(),
                    "{cmd_name} w_tiny: {got} vs {stata}"
                );
            }
            for (wv, scale) in [("w_5k", 5000.0_f64), ("w_100k", 100_000.0)] {
                s_iw.eval(&format!("{cmd_name} y x1 x2 [iw={wv}], re"))
                    .unwrap_or_else(|e| panic!("{cmd_name} [iw={wv}] failed: {e}"));
                let e = s_iw.active_estimation().expect("scaled est");
                assert_eq!(get_f(e, "converged"), 1.0, "{cmd_name} {wv}");
                assert_eq!(get_f(e, "rank"), get_f(&e0, "rank"), "{cmd_name} {wv} rank");
                assert!(
                    (get_f(e, "sigma_u") - sig0).abs() < 1e-9,
                    "{cmd_name} {wv} sigma_u drift: {} vs {sig0}",
                    get_f(e, "sigma_u")
                );
                assert!(
                    (get_f(e, "ll") / scale - ll0).abs() / ll0.abs().max(1.0) < 1e-10,
                    "{cmd_name} {wv} ll/c drift: {} vs {ll0}",
                    get_f(e, "ll") / scale
                );
                for j in 0..k {
                    assert!(
                        (e.b[j] - e0.b[j]).abs() < 1e-8,
                        "{cmd_name} {wv} b[{j}] drift: {} vs {}",
                        e.b[j],
                        e0.b[j]
                    );
                    let se0 = e0.v[j * k + j].sqrt();
                    let se_scaled = e.v[j * k + j].sqrt() * scale.sqrt();
                    assert!(
                        (se_scaled - se0).abs() / se0.max(1e-12) < 1e-7,
                        "{cmd_name} {wv} se[{j}]*sqrt(c) drift: {se_scaled} vs {se0}"
                    );
                }
            }
        }

        let mut s_pw = StataSession::new(".");
        s_pw.run_script(
            r#"
clear all
set seed 910631
set obs 300
gen int id = _n
gen double gx = rnormal()
gen byte fem = runiform() < 0.5
gen byte base = runiform() < invlogit(logit(0.5) + 0.5 * gx - 0.3 * fem)
gen byte switcher = runiform() < 0.02
expand 6
bysort id: gen int t = _n
by id: gen int sp = 2 + floor((6 - 1) * runiform()) if _n == 1
by id: replace sp = sp[1]
gen byte y = base
replace y = 1 - base if switcher & t >= sp
gen double x1 = 20 + t + 3 * gx
gen double x2 = fem
gen double w_5k = 5000 * (1 + (mod(id, 3) == 0))
gen double w_tiny = 1e-4 * (1 + (mod(id, 3) == 0))
xtset id t
"#,
        )
        .expect("weighted persistent fixture");
        s_pw.eval("xtlogit y x1 x2 [iw=w_5k], re")
            .expect("weighted panels that rarely switch");
        let est = s_pw.active_estimation().expect("weighted est");
        let got = [get_f(est, "ll"), get_f(est, "sigma_u"), est.b[0], est.b[1]];
        let stata = [
            -1_491_855.802621008,
            6.3605919651162,
            0.427005443162,
            -2.41659182057,
        ];
        for (got, stata) in got.into_iter().zip(stata) {
            assert!((got - stata).abs() < 1e-9 * stata.abs(), "{got} vs {stata}");
        }
        s_pw.eval("xtlogit y x1 x2 [iw=w_tiny], re")
            .expect("tiny weights on panels that rarely switch");
        let est = s_pw.active_estimation().expect("weighted est");
        assert!((get_f(est, "sigma_u") - 6.3604742855713).abs() < 1e-3);
    }
}

const VARIED_M2_MIXED_FIXTURE: &str = r#"
clear all
set seed 20261215
set obs 240
gen int id = ceil(_n / 8)
bysort id: gen int t = _n
gen int t_all = _n
gen int sub = ceil(t / 4)
gen int year = 1994 + t
gen double u0 = rnormal()
gen double u1 = rnormal()
gen double u2 = rnormal()
bysort id (t): gen double u = 0.8 * u0[1]
bysort id (t): gen double a1 = 0.7 * u1[1]
bysort id (t): gen double a2 = 0.6 * u2[1]
gen double s0 = rnormal()
bysort id sub (t): gen double s = 0.7 * s0[1]
sort id t
gen double x1 = rnormal()
gen double x1k = 1000 * x1
gen double x2n = rnormal()
gen byte yb3 = runiform() < invlogit(0.2 + (0.7 + a1) * x1 + (-0.5 + a2) * x2n + u)
gen double x2 = runiform()
gen double x2u = 3 + 3 * x2
gen double y = 1 + 0.5 * x1 - 0.4 * x2 + u + s + rnormal()
gen double y_rs = y + a1 * x1
gen double y_3re = 2 + 0.5 * x1 - 0.4 * x2u + u + a1 * x1 + a2 * (x2u - 4.5) + rnormal()
gen double yt = max(0, y)
gen double yt_big = 2e4 * yt
gen double yt_huge = 5 * yt_big
gen byte yb = runiform() < invlogit(0.2 + 0.7 * x1 - 0.5 * x2 + u + s)
gen int yc = floor(exp(0.2 + 0.4 * x1 - 0.3 * x2 + 0.5 * u) + 2 * runiform())
gen int yc_rs = floor(exp(0.6 + (0.4 + 0.6 * a1) * x1 - 0.3 * x2 + 0.5 * u) + 2 * runiform())
gen double e_o = rnormal()
gen byte yo = cond(u + s + 0.6 * x1 - 0.4 * x2 + e_o < -0.4, 1, cond(u + s + 0.6 * x1 - 0.4 * x2 + e_o < 0.7, 2, 3))
gen byte half = (t <= 4)
gen byte pq = (yb == 1 & mod(_n, 9) == 0)
gen byte rare_ok = (mod(_n, 23) == 0)
"#;

const VARIED_M2_XT_FIXTURE: &str = r#"
clear all
set seed 20261215
set obs 480
gen int id = ceil(_n / 8)
bysort id: gen int t = _n
gen int sub = ceil(t / 4)
gen int year = 1994 + t
gen double u0 = rnormal()
bysort id (t): gen double u = 0.8 * u0[1]
gen double s0 = rnormal()
bysort id sub (t): gen double s = 0.7 * s0[1]
bysort id (t): gen double xti_d = u0[2]
sort id t
gen double x1 = rnormal()
gen double x2 = runiform()
gen double z1 = rnormal()
gen double z2 = rnormal()
gen double v = rnormal()
gen double xe = 0.6 * z1 + 0.5 * z2 + 0.3 * x1 + v
gen double yiv = 1 + xe + 0.5 * x1 + u + 0.6 * v + rnormal()
gen double y = 1 + 0.5 * x1 - 0.4 * x2 + u + s + rnormal()
gen byte yb = runiform() < invlogit(0.2 + 0.7 * x1 - 0.5 * x2 + u + s)
gen int yc = floor(exp(0.2 + 0.4 * x1 - 0.3 * x2 + 0.5 * u) + 2 * runiform())
gen int yc_lowhet = floor(exp(0.5 + 0.3 * x1 + 0.45 * u) * (0.4 + mod(13 * _n, 7) / 3))
gen double pop = 3e6 + 5e5 * x2
gen int yc_pop = floor(exp(0.5 + 1e-7 * (pop - 3e6) + 0.3 * x1 + 0.5 * u) * (0.3 + mod(11 * _n, 7) / 2.5))
gen double y_big = 1e5 * y
gen double y_huge = 1e6 * y
gen byte half = (t <= 4)
gen byte pq = (yb == 1 & mod(_n, 9) == 0)
gen double iw_var = 1 + abs(x1)
gen double iw_panel = 1 + mod(id, 4) * 0.5
gen int cl_xt = ceil(id / 3)
gen double u_small = 0.15 * u
gen double u_tiny = 0.04 * u
gen double expo_big = exp(0.5 + 0.3 * x2)
gen double yc_100_sh = max(0, round(exp(4.6 + 0.2 * x1 - 0.1 * x2 + u_tiny) + 10 * rnormal()))
gen double yc_500 = floor(exp(6.2 + 0.2 * x1 - 0.1 * x2 + u_small) + 40 * runiform())
gen double yc_5k = floor(exp(8.5 + 0.2 * x1 - 0.1 * x2 + u_small) + 120 * runiform())
gen double yc_200k = floor(exp(12.2 + 0.2 * x1 - 0.1 * x2 + u_small) + 800 * runiform())
xtset id t
"#;

#[test]
fn heavy_m2_varied_mixed_meglm() {
    let script = packed_script(
        VARIED_M2_MIXED_FIXTURE,
        &[
            // Nested Pinheiro-Chao mvaghermite across all 5 me* commands + 3-RE single level
            (
                "melogit yb x1 x2 || id: || sub:\npredict double pmu, mu\npredict double r1 r2, reffects",
                "pmu r1 r2",
            ),
            (
                "mepoisson yc x1 x2 || id: || sub:\npredict double pmu, mu",
                "pmu",
            ),
            (
                "meoprobit yo x1 x2 || id: || sub:\npredict double p1, pr outcome(1)",
                "p1",
            ),
            (
                "metobit yt x1 x2 || id: || sub:, ll(0)\npredict double peta, eta",
                "peta",
            ),
            (
                "xtmelogit yb x1 x2 || id: || sub:\npredict double rx1 rx2, reffects\npredict double pmx, mu",
                "rx1 rx2 pmx",
            ),
            (
                "melogit yb3 x1 x2n || id: x1 x2n, intpoints(4)\npredict double pxb, xb",
                "pxb",
            ),
            // Perfect predictor drops rows & omits col; rare non-separating dummy kept
            ("melogit yb x1 pq || id:\npredict double pxb, xb", "pxb"),
            (
                "melogit yb x1 rare_ok || id:\npredict double pxb, xb",
                "pxb",
            ),
            // Fixed-only me* exact analytic gradient SEs on year covariate
            ("melogit yb year\npredict double pstdp, stdp", "pstdp"),
            ("mepoisson yc year\npredict double pstdp, stdp", "pstdp"),
            // Nested lowest-level AR(1), fixed-only AR(1), and AR(1) whitened rstandard
            (
                "mixed y x1 x2 || id: || sub:, residuals(ar 1, t(t))\npredict double pfit, fitted\npredict double prs, rstandard",
                "pfit prs",
            ),
            (
                "mixed y x1 x2 if id <= 5, residuals(ar 1, t(t_all))\npredict double pfit, fitted\npredict double prs, rstandard",
                "pfit prs",
            ),
            (
                "mixed y x1 x2 if half || id:, residuals(ar 1, t(t))\npredict double prs, rstandard",
                "prs",
            ),
            // cov(identity) & cov(exchangeable) full Stata e(b)/e(V) shape
            (
                "melogit yb x2 || id: x1, cov(identity)\npredict double pxb, xb",
                "pxb",
            ),
            (
                "melogit yb3 x2 || id: x1, cov(exchangeable)\npredict double pxb, xb",
                "pxb",
            ),
            // Scale-invariant random slopes (x1k=1000*x1 REML + mepoisson year cov(un))
            (
                "mixed y_rs x1k x2 || id: x1k, reml cov(un)\npredict double pfit, fitted",
                "pfit",
            ),
            (
                "mepoisson yc_rs x1 year || id: x1, cov(un)\npredict double pmu, mu",
                "pmu",
            ),
            // Prediction-sample EB on `if half` + xtmelogit posterior modes
            (
                "melogit yb x1 x2 if half || id:\npredict double pr_all, reffects reses(double ps_all)\npredict double pmu_all, mu\npredict double peta_all, eta",
                "pr_all ps_all pmu_all peta_all",
            ),
            (
                "xtmelogit yb x1 x2 || id:\npredict double rx, reffects\npredict double sx, reses\npredict double mux, mu",
                "rx sx mux",
            ),
            // 3-RE uncentered `cov(un)` + 2-RE `cov(un)` with AR(1) residuals
            (
                "mixed y_3re x1 x2u || id: x1 x2u, cov(un)\npredict double pfit, fitted\npredict double r1 r2 r3, reffects",
                "pfit r1 r2 r3",
            ),
            (
                "mixed y_3re x1 x2u || id: x2u, cov(un) residuals(ar 1, t(t))\npredict double pfit, fitted",
                "pfit",
            ),
            // Dollar-scale `metobit` (2e4 and 1e5) + `predict, reffects ebmeans`
            (
                "metobit yt_big x1 x2 || id:, ll(0)\npredict double eb_big, reffects ebmeans",
                "eb_big",
            ),
            (
                "metobit yt_huge x1 x2 || id:, ll(0)\npredict double eb_huge, reffects ebmeans",
                "eb_huge",
            ),
        ],
    );

    let case = DiffCase::workflow("heavy_m2_varied_mixed_meglm", script)
        .require_scalars(strings(&["e(N)", "e(ll)", "e(cmd)", "e(depvar)"]))
        .optional_scalars(strings(&[
            "e(chi2)",
            "e(df_m)",
            "e(p)",
            "e(n_quad)",
            "e(intmethod)",
            "e(converged)",
        ]))
        .require_matrices(strings(&["e(b)", "e(V)"]))
        .require_sample(true)
        .compare_dataset(true)
        .tolerances(5e-4, 2e-3);
    run_bundle(&case);
}

#[test]
fn heavy_m2_varied_xt_panel() {
    let unbal = "drop if t > 3 + mod(id, 6)\ndrop if id == 5 & t == 3\ndrop if id == 17 & t == 4\n";
    let script = packed_script(
        VARIED_M2_XT_FIXTURE,
        &[
            // xtlogit, re perfect predictor drops rows & omits column
            ("xtlogit yb x1 pq, re\npredict double pxb, xb", "pxb"),
            // xtivreg scale, double xti, regress, be u/r2_b, re ec2sls, re small, unbal
            (
                "xtivreg yiv year x1 (xe = z1 z2), fe\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtivreg yiv year x1 (xe = z1 z2), fd\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtivreg yiv x1 xti_d (xe = z1 z2), re\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtivreg yiv x1 xti_d (xe = z1 z2), fe\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtivreg yiv x1 (xe = z1 z2), fe regress\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtivreg yiv x1 (xe = z1 z2), be\npredict double pxb, xb\npredict double pu, u\npredict double pe, e\npredict double pxbu, xbu",
                "pxb pu pe pxbu",
            ),
            (
                "xtivreg yiv x1 (xe = z1 z2) if half, fe\npredict double pu, u\npredict double pe, e\npredict double pxbu, xbu",
                "pu pe pxbu",
            ),
            (
                "xtivreg yiv x1 (xe = z1 z2), re ec2sls\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtivreg yiv x1 (xe = z1 z2), re small\npredict double pxb, xb",
                "pxb",
            ),
            (
                &format!("{unbal}xtivreg yiv x1 (xe = z1 z2), re\npredict double pu, u"),
                "pu",
            ),
            (
                &format!("{unbal}xtivreg yiv x1 (xe = z1 z2), re nosa\npredict double pu, u"),
                "pu",
            ),
            (
                &format!("{unbal}xtivreg yiv x1 (xe = z1 z2), ec2sls\npredict double pu, u"),
                "pu",
            ),
            // xtregar, fe V[_cons,x] + unbalanced gapped _cons/u/e + double xti omitted
            (
                &format!(
                    "{unbal}xtregar y x1 x2 xti_d, fe\npredict double pxb, xb\npredict double pu, u\npredict double pe, e"
                ),
                "pxb pu pe",
            ),
            // xtlogit, fe double time-invariant regressor omitted
            ("xtlogit yb x1 x2 xti_d, fe\npredict double pxb, xb", "pxb"),
            // xtabond unbal _cons + singular W1 Windmeijer + tsfill endog + inst(L.z1)
            (
                &format!("{unbal}xtabond y x1, lags(2)\npredict double pxb, xb"),
                "pxb",
            ),
            (
                &format!(
                    "{unbal}xtabond y x1, lags(1) twostep vce(robust)\npredict double pxb, xb"
                ),
                "pxb",
            ),
            (
                &format!(
                    "{unbal}tsfill\nxtabond y x1, endog(x2, lag(1,2)) twostep vce(robust)\npredict double pxb, xb"
                ),
                "pxb",
            ),
            ("xtabond y x1, inst(L.z1)\npredict double pxb, xb", "pxb"),
            // P1-1/5/6/10/11: xtgee rgf, nmp, power(1), [iw] robust, staggered e(R), xtpcse [iw] & np1
            (
                "xtgee y x1 x2, corr(exch) vce(robust) rgf\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "xtgee y x1 x2, corr(exch) nmp\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "xtgee y x1 x2, corr(ar1) nmp\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "xtgee y x1 x2, family(gaussian) link(power 1) corr(ind)\npredict double pmu, mu",
                "pmu",
            ),
            (
                "xtgee y x1 x2 [iw=iw_panel], corr(exch) vce(robust)\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "replace t = t + 8 if id > 30\nxtset id t\nxtgee y x1 x2, corr(exch)\npredict double pmu, mu",
                "pmu",
            ),
            (
                "xtpcse y x1 x2 [iw=iw_var], corr(ar1)\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                &format!(
                    "{unbal}xtpcse y x1 x2, corr(ar1) np1 pairwise\npredict double pstdp, stdp"
                ),
                "pstdp",
            ),
            // xtpoisson, re normal with year covariate
            (
                "xtpoisson yc x1 year, re normal\npredict double pstdp, stdp",
                "pstdp",
            ),
            // xtpoisson, re low-heterogeneity + large-scale `pop ~ 3e6` across count models
            (
                "xtpoisson yc_lowhet x1 x2, re\npredict double pxb, xb",
                "pxb",
            ),
            ("xtpoisson yc_pop pop x1, re\npredict double pxb, xb", "pxb"),
            ("xtnbreg yc_pop pop x1, re\npredict double pxb, xb", "pxb"),
            ("xtnbreg yc_pop pop x1, fe\npredict double pxb, xb", "pxb"),
            ("xtpoisson yc_pop pop x1, fe\npredict double pxb, xb", "pxb"),
            // Strongly unbalanced `xtivreg, ec2sls` (panel sizes 2 and 8)
            (
                "drop if mod(id, 2) == 1 & t > 2\nxtivreg yiv x1 x2 (xe = z1 z2), ec2sls\npredict double pu, u",
                "pu",
            ),
            // `xtgee` Gaussian large outcomes (`1e5`, `1e6`) across exch/ar1/uns
            (
                "xtgee y_big x1 x2, corr(exch)\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "xtgee y_huge x1 x2, corr(ar1)\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "xtgee y_big x1 x2, corr(uns)\npredict double pstdp, stdp",
                "pstdp",
            ),
            // `L(0/1).x` distributed-lag numlists in `xtabond` and `xtivreg`
            (
                "xtabond y L(0/1).x1, inst(L(0/1).z1)\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtivreg yiv L(0/1).x1 (xe = L(0/1).z1 z2), fe\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtivreg yiv L(0/1).x1 (xe = L(0/1).z1 z2), ec2sls\npredict double pxb, xb",
                "pxb",
            ),
            (
                "xtivreg yiv x1 (L(0/1).xe = L(0/1).z1 L(0/1).z2), fe\npredict double pxb, xb",
                "pxb",
            ),
            // Large-count `xtpoisson, re` (~100 small-het, ~500, ~5,000, ~200,000, exposure, normal cluster)
            (
                "xtpoisson yc_100_sh x1 x2, re\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "xtpoisson yc_500 x1 x2, re\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "xtpoisson yc_5k x1 x2, re\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "xtpoisson yc_200k x1 x2, re\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "xtpoisson yc_5k x1 x2, re exposure(expo_big)\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "xtpoisson yc_500 x1 x2, re normal vce(cluster cl_xt)\npredict double pstdp, stdp",
                "pstdp",
            ),
        ],
    );

    let case = DiffCase::workflow("heavy_m2_varied_xt_panel", script)
        .require_scalars(strings(&["e(N)", "e(cmd)", "e(depvar)"]))
        .optional_scalars(strings(&[
            "e(N_g)",
            "e(ll)",
            "e(chi2)",
            "e(F)",
            "e(df_m)",
            "e(df_r)",
            "e(p)",
            "e(r2_b)",
            "e(rss)",
            "e(phi)",
            "e(sigma_u)",
            "e(sigma_e)",
            "e(n_quad)",
            "e(intmethod)",
            "e(converged)",
        ]))
        .require_matrices(strings(&["e(b)", "e(V)"]))
        .optional_matrices(strings(&["e(R)", "e(Sigma)"]))
        .require_sample(true)
        .compare_dataset(true)
        .tolerances(2e-4, 5e-4);
    run_bundle(&case);
}

#[test]
fn heavy_m2_zero_re_boundary() {
    let fixture = r#"
clear all
set seed 20261222
set obs 480
gen int id = ceil(_n / 8)
bysort id: gen int t = _n
gen int cl = ceil(id / 3)
gen double x1 = rnormal()
gen double x2 = rnormal()
gen byte yb0 = runiform() < invlogit(0.2 + 0.6 * x1 - 0.4 * x2)
gen int yp0 = floor(exp(0.5 + 0.3 * x1 - 0.2 * x2) + 2 * runiform())
drop if t > 3 + mod(id, 6)
xtset id t
"#;
    let script = packed_script(
        fixture,
        &[
            (
                "xtpoisson yp0 x1 x2, re normal\npredict double pxb, xb\npredict double pstdp, stdp",
                "pxb pstdp",
            ),
            (
                "xtprobit yb0 x1 x2, re\npredict double pxb, xb\npredict double pstdp, stdp",
                "pxb pstdp",
            ),
            (
                "xtlogit yb0 x1 x2, re\npredict double pxb, xb\npredict double pstdp, stdp",
                "pxb pstdp",
            ),
            (
                "xtlogit yb0 x1 x2, re vce(robust)\npredict double pxb, xb\npredict double pstdp, stdp",
                "pxb pstdp",
            ),
            (
                "xtlogit yb0 x1 x2, re vce(cluster cl)\npredict double pxb, xb\npredict double pstdp, stdp",
                "pxb pstdp",
            ),
            (
                "xtprobit yb0 x1 x2, re vce(cluster cl)\npredict double pxb, xb\npredict double pstdp, stdp",
                "pxb pstdp",
            ),
        ],
    );
    let case = DiffCase::workflow("heavy_m2_zero_re_boundary", script)
        .require_scalars(strings(&[
            "e(N)",
            "e(N_g)",
            "e(ll)",
            "e(chi2)",
            "e(p)",
            "e(rank)",
            "e(converged)",
            "e(cmd)",
            "e(depvar)",
        ]))
        .require_sample(true)
        .compare_dataset(true)
        .tolerances(5e-4, 1e-3);
    run_bundle(&case);
}

#[test]
fn heavy_m2_nested_zero_var() {
    let fixture = r#"
clear all
set seed 20261223
set obs 240
gen int id = ceil(_n / 8)
bysort id: gen int t = _n
gen int sub = ceil(t / 4)
gen double s0 = rnormal()
bysort id sub (t): gen double s = 0.8 * s0[1]
sort id t
gen double x1 = rnormal()
gen double x2 = rnormal()
gen double yt_zo = max(0, 1 + 0.6 * x1 - 0.4 * x2 + s + rnormal())
gen byte yb_zo = runiform() < invlogit(0.2 + 0.7 * x1 - 0.5 * x2 + s)
gen int yp_zo = floor(exp(0.3 + 0.4 * x1 - 0.3 * x2 + 0.5 * s) + 2 * runiform())
gen double e_o = rnormal()
gen byte yo_zo = cond(s + 0.6 * x1 - 0.4 * x2 + e_o < -0.4, 1, cond(s + 0.6 * x1 - 0.4 * x2 + e_o < 0.7, 2, 3))
"#;
    let script = packed_script(
        fixture,
        &[
            (
                "metobit yt_zo x1 x2 || id: || sub:, ll(0)\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "melogit yb_zo x1 x2 || id: || sub:\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "mepoisson yp_zo x1 x2 || id: || sub:\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "meoprobit yo_zo x1 x2 || id: || sub:\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "metobit yt_zo x1 x2 || id: || sub:, ll(0) vce(robust)\npredict double pstdp, stdp",
                "pstdp",
            ),
        ],
    );
    let case = DiffCase::workflow("heavy_m2_nested_zero_var", script)
        .require_scalars(strings(&[
            "e(N)",
            "e(ll)",
            "e(chi2)",
            "e(df_m)",
            "e(p)",
            "e(rank)",
            "e(converged)",
            "e(cmd)",
            "e(depvar)",
        ]))
        .require_matrices(strings(&["e(b)", "e(V)"]))
        .require_sample(true)
        .compare_dataset(true)
        .tolerances(5e-4, 2e-3);
    run_bundle(&case);
}

#[test]
fn heavy_m2_mixed_scale_and_lrtest() {
    // 1. Dollars-vs-thousands `mixed ..., cov(un)` (ML, REML, vce(robust), `lrtest I U`) — verifies
    //    exact `e(b)`, `e(V)` (including `se[atr1_1_1_2]`), and `e(rank)` at outcome scale 1x & 1000x.
    // 2. Boundary `e(rank)`, `estat ic` (AIC/BIC), and `lrtest` for `mixed` (null random slope,
    //    3-level zero outer variance) and `xt*, re` (`xtpoisson` Gamma/Normal, `xtprobit`, `xtlogit`).
    let fixture = r#"
clear all
set seed 95000
set obs 120
gen int id = _n
gen double a = rnormal()
gen double b = 0.4 * a + sqrt(1 - 0.16) * rnormal()
expand 8
bysort id: gen int t = _n
gen int sub = ceil(t / 4)
gen double tc = t - 4.5
gen double inc1 = 40 + 1.2 * tc + 6 * a + 0.8 * b * tc + 4 * rnormal()
gen double inc_tiny = 1e-5 * inc1
gen double inc1k = 1000 * inc1
gen double inc1m = 1e6 * inc1
gen double inc1e11 = 1e11 * inc1
gen double y_ns = 1 + 0.7 * a + rnormal()
gen double s0 = rnormal()
bysort id sub (t): gen double s_in = 0.8 * s0[1]
sort id t
gen double y_zo = 1 + 0.5 * tc + s_in + rnormal()
gen double x1 = rnormal()
gen double x2 = rnormal()
gen double x3 = rnormal()
gen double x4 = rnormal()
gen double x5 = rnormal()
gen double x6 = rnormal()
gen int cl8 = ceil(id / 15)
gen int cl4 = ceil(id / 30)
gen double y_cl = 1 + 0.5 * x1 - 0.4 * x2 + 0.3 * x3 + 0.2 * x4 - 0.1 * x5 + 0.2 * x6 + 0.7 * a + rnormal()
gen byte yb_cl = runiform() < invlogit(0.2 + 0.5 * x1 - 0.4 * x2 + 0.3 * x3 + 0.2 * x4 - 0.1 * x5 + 0.2 * x6 + 0.7 * a)
gen int yp_cl = max(0, round(exp(0.5 + 0.3 * x1 - 0.2 * x2 + 0.2 * x3 + 0.1 * x4 - 0.1 * x5 + 0.1 * x6 + 0.3 * a) + 2 * rnormal()))
gen byte yb0 = runiform() < invlogit(0.2 + 0.6 * x1)
gen int yp0 = max(0, round(exp(0.5 + 0.3 * x1) + 2 * rnormal()))
xtset id t
"#;
    // Part A: full `e(b)` / `e(V)` / `e(rank)` + `lrtest` parity across scales 1e-5..1e6 + seed 1202520
    let script_scale = packed_script(
        fixture,
        &[
            (
                "mixed inc1 tc || id: tc, cov(ind)\nestimates store I1\nmixed inc1 tc || id: tc, cov(un)\nestimates store U1\nlrtest I1 U1\ngen double lr_p = r(p)\ngen double lr_df = r(df)\npredict double pfit, fitted",
                "lr_p lr_df pfit",
            ),
            (
                "mixed inc_tiny tc || id: tc, cov(ind)\nestimates store It\nmixed inc_tiny tc || id: tc, cov(un)\nestimates store Ut\nlrtest It Ut\ngen double lr_p = r(p)\ngen double lr_df = r(df)\npredict double pfit, fitted",
                "lr_p lr_df pfit",
            ),
            (
                "mixed inc1k tc || id: tc, cov(ind)\nestimates store Ik\nmixed inc1k tc || id: tc, cov(un)\nestimates store Uk\nlrtest Ik Uk\ngen double lr_p = r(p)\ngen double lr_df = r(df)\npredict double pfit, fitted",
                "lr_p lr_df pfit",
            ),
            (
                "mixed inc1m tc || id: tc, cov(ind)\nestimates store Im\nmixed inc1m tc || id: tc, cov(un)\nestimates store Um\nlrtest Im Um\ngen double lr_p = r(p)\ngen double lr_df = r(df)\npredict double pfit, fitted",
                "lr_p lr_df pfit",
            ),
            // Extreme outcome scale (1e11, sigma_re ~ 6e11 > e^20, sigma_e ~ 4e11 > e^25)
            (
                "mixed inc1e11 tc || id: tc, cov(ind)\nestimates store I11\nmixed inc1e11 tc || id: tc, cov(un)\nestimates store U11\nlrtest I11 U11\ngen double lr_p = r(p)\ngen double lr_df = r(df)\npredict double pfit, fitted\npredict double prs, rstandard",
                "lr_p lr_df pfit prs",
            ),
            (
                "mixed inc1e11 t || id:\npredict double pfit, fitted\npredict double prs, rstandard",
                "pfit prs",
            ),
            (
                "mixed inc1e11 tc || id: tc, reml cov(un)\npredict double pfit, fitted",
                "pfit",
            ),
            (
                "mixed inc1k tc || id: tc, reml cov(un)\npredict double pfit, fitted",
                "pfit",
            ),
            (
                "mixed inc1k tc || id: tc, cov(un) vce(robust)\npredict double pstdp, stdp",
                "pstdp",
            ),
            // Exact repro (seed 1202520, small slope SD 0.12)
            (
                "clear\nset seed 1202520\nset obs 200\ngen int id = _n\ngen double a = rnormal()\ngen double b = 0.4 * a + sqrt(1 - 0.16) * rnormal()\nexpand 6\nbysort id: gen int t = _n - 1\ngen double y = 1 + 0.5 * t + 0.7 * a + 0.12 * b * t + rnormal()\nmixed y t || id: t, cov(ind)\nestimates store I12\nmixed y t || id: t, cov(un)\nestimates store U12\nlrtest I12 U12\ngen double lr_chi2 = r(chi2)\ngen double lr_p = r(p)",
                "lr_chi2 lr_p",
            ),
        ],
    );
    let case_scale = DiffCase::workflow("heavy_m2_mixed_cov_un_scale", script_scale)
        .require_scalars(strings(&[
            "e(N)",
            "e(ll)",
            "e(chi2)",
            "e(rank)",
            "e(converged)",
            "e(cmd)",
            "e(depvar)",
        ]))
        .require_matrices(strings(&["e(b)", "e(V)"]))
        .require_sample(true)
        .compare_dataset(true)
        .tolerances(5e-4, 2e-3);
    run_bundle(&case_scale);

    // Part B: boundary `e(rank)`, variance-component SEs, `estat ic`, `lrtest`, and few-cluster Wald
    let script_lr = packed_script(
        fixture,
        &[
            (
                "mixed y_ns x1 || id:\nestimates store M0\nmixed y_ns x1 || id: x1\nestimates store M1\ngen double se_u = _se[lns1_1_2:_cons]\ngen double se_e = _se[lnsig_e:_cons]\nestat ic\nmatrix IC = r(S)\ngen double aic = IC[1,5]\ngen double bic = IC[1,6]\nlrtest M0 M1\ngen double lr_df = r(df)\npredict double pstdp, stdp",
                "se_u se_e aic bic lr_df pstdp",
            ),
            (
                "mixed y_zo tc || id: || sub:\ngen double se_sub = _se[lns2_1_1:_cons]\ngen double se_e = _se[lnsig_e:_cons]\nestat ic\nmatrix IC = r(S)\ngen double aic = IC[1,5]\npredict double pstdp, stdp",
                "se_sub se_e aic pstdp",
            ),
            // Exact seed (880000+97*47): inner SD & lnsig_e SEs (OIM & robust)
            (
                "clear\nset seed 884559\nset obs 60\ngen int id = _n\nexpand 8\nbysort id: gen int t = _n\ngen int sub = ceil(t / 4)\ngen int idsub = 10 * id + sub\ngen double x = rnormal()\ngen double u0 = rnormal()\nbysort idsub (t): gen double u = 0.8 * u0[1]\nsort id t\ngen double y3 = 1 + 0.5 * x + u + rnormal()\nmixed y3 x || id: || sub:\ngen double se_sub = _se[lns2_1_1:_cons]\ngen double se_e = _se[lnsig_e:_cons]\npredict double pstdp, stdp",
                "se_sub se_e pstdp",
            ),
            (
                "clear\nset seed 884559\nset obs 60\ngen int id = _n\nexpand 8\nbysort id: gen int t = _n\ngen int sub = ceil(t / 4)\ngen int idsub = 10 * id + sub\ngen double x = rnormal()\ngen double u0 = rnormal()\nbysort idsub (t): gen double u = 0.8 * u0[1]\nsort id t\ngen double y3 = 1 + 0.5 * x + u + rnormal()\nmixed y3 x || id: || sub:, vce(robust)\ngen double se_sub = _se[lns2_1_1:_cons]\ngen double se_e = _se[lnsig_e:_cons]\npredict double pstdp, stdp",
                "se_sub se_e pstdp",
            ),
            (
                "xtpoisson yp0, re\nestimates store PG0\nxtpoisson yp0 x1, re\nestimates store PG1\nestat ic\nmatrix IC = r(S)\ngen double aic = IC[1,5]\nlrtest PG0 PG1\ngen double lr_df = r(df)\ngen double lr_chi2 = r(chi2)\npredict double pstdp, stdp",
                "aic lr_df lr_chi2 pstdp",
            ),
            (
                "xtpoisson yp0, re normal\nestimates store PN0\nxtpoisson yp0 x1, re normal\nestimates store PN1\nestat ic\nmatrix IC = r(S)\ngen double aic = IC[1,5]\nlrtest PN0 PN1\ngen double lr_df = r(df)\ngen double lr_chi2 = r(chi2)\npredict double pstdp, stdp",
                "aic lr_df lr_chi2 pstdp",
            ),
            (
                "xtprobit yb0, re\nestimates store PR0\nxtprobit yb0 x1, re\nestimates store PR1\nestat ic\nmatrix IC = r(S)\ngen double aic = IC[1,5]\nlrtest PR0 PR1\ngen double lr_df = r(df)\ngen double lr_chi2 = r(chi2)\npredict double pstdp, stdp",
                "aic lr_df lr_chi2 pstdp",
            ),
            (
                "xtlogit yb0, re\nestimates store LG0\nxtlogit yb0 x1, re\nestimates store LG1\nestat ic\nmatrix IC = r(S)\ngen double aic = IC[1,5]\nlrtest LG0 LG1\ngen double lr_df = r(df)\ngen double lr_chi2 = r(chi2)\npredict double pstdp, stdp",
                "aic lr_df lr_chi2 pstdp",
            ),
            // Few-cluster Wald test (8 clusters and 4 clusters with 6 regressors)
            (
                "mixed y_cl x1 x2 x3 x4 x5 x6 || id:, vce(cluster cl8)\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "mixed y_cl x1 x2 x3 x4 x5 x6 || id:, vce(cluster cl4)\npredict double pstdp, stdp",
                "pstdp",
            ),
            // Fixed-only mixed with vce(cluster) posts full active rank (8, not cl-1)
            (
                "mixed y_cl x1 x2 x3 x4 x5 x6, vce(cluster cl4)\npredict double pstdp, stdp",
                "pstdp",
            ),
            // P1-1: |rho| = 1 boundary (seed 7130001: exact rank=6, se_lns1/2, and
            // non-significant / missing se_atr)
            (
                "clear\nset seed 7130001\nset obs 120\ngen int id = _n\ngen double a = rnormal()\nexpand 6\nbysort id: gen int t = _n - 1\ngen double y = 1 + 0.5 * t + 0.8 * a - 0.15 * a * t + rnormal()\nmixed y t || id: t, cov(un)\ngen double se_lns1 = _se[lns1_1_1:_cons]\ngen double se_lns2 = _se[lns1_1_2:_cons]\ngen byte atr_insig = (_se[atr1_1_1_2:_cons] == 0 | abs(_b[atr1_1_1_2:_cons] / _se[atr1_1_1_2:_cons]) < 0.5)\npredict double pfit, fitted",
                "se_lns1 se_lns2 atr_insig pfit",
            ),
            (
                "melogit yb_cl x1 x2 x3 x4 x5 x6 || id:, vce(cluster cl8)\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "xtlogit yb_cl x1 x2 x3 x4 x5 x6, re vce(cluster cl8)\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "xtprobit yb_cl x1 x2 x3 x4 x5 x6, re vce(cluster cl4)\npredict double pstdp, stdp",
                "pstdp",
            ),
            (
                "xtpoisson yp_cl x1 x2 x3 x4 x5 x6, re normal vce(cluster cl8)\npredict double pstdp, stdp",
                "pstdp",
            ),
        ],
    );
    let case_lr = DiffCase::workflow("heavy_m2_boundary_rank_lrtest", script_lr)
        .require_scalars(strings(&[
            "e(N)",
            "e(ll)",
            "e(rank)",
            "e(converged)",
            "e(cmd)",
            "e(depvar)",
        ]))
        .optional_scalars(strings(&["e(df_m)", "e(chi2)", "e(p)"]))
        .require_sample(true)
        .compare_dataset(true)
        .tolerances(5e-4, 2e-3);
    run_bundle(&case_lr);

    // Part C: (raw calendar-year interior `mixed, cov(un)` `_se[atr1_1_1_2:_cons]`),
    // near-boundary `rho = -0.999` (`seed 7130008`), P1-2 (raw calendar-year `meologit`/`meoprobit`),
    // and P2-1 (large mean `mixed`)
    let script_r7 = packed_script(
        "clear all\n",
        &[
            (
                "clear\nset seed 7130008\nset obs 120\ngen int id = _n\ngen double a = rnormal()\nexpand 6\nbysort id: gen int t = _n - 1\ngen double y = 1 + 0.5 * t + 0.8 * a - 0.15 * a * t + rnormal()\nmixed y t || id: t, cov(un)\ngen double se_lns1 = _se[lns1_1_1:_cons]\ngen double se_lns2 = _se[lns1_1_2:_cons]\ngen double se_atr = _se[atr1_1_1_2:_cons]\npredict double pfit, fitted",
                "se_lns1 se_lns2 se_atr pfit",
            ),
            (
                "clear\nset seed 101\nset obs 480\ngen int id = ceil(_n / 8)\ngen int year = 1990 + mod(_n - 1, 8)\ngen double a0 = rnormal()\ngen double b0 = rnormal()\nbysort id (year): gen double a = a0[1]\nbysort id (year): gen double b = b0[1]\nsort id year\ngen double y = 1 + 0.2 * (year - 1993.5) + 1.8 * a + 0.2 * b * (year - 1993.5) + 0.5 * rnormal()\nmixed y year || id: year, cov(un)\ngen double atr = _b[atr1_1_1_2:_cons]\ngen double se_atr = _se[atr1_1_1_2:_cons]\ngen double se_lns1 = _se[lns1_1_1:_cons]\npredict double pfit, fitted",
                "atr se_atr se_lns1 pfit",
            ),
            (
                "clear\nset seed 1798\nset obs 64\ngen int id = _n\ngen int g = ceil(_n / 8)\ngen double a = rnormal()\ngen double c = rnormal()\nbysort g (id): gen double gg = c[1]\nsort id\nexpand 6\nbysort id: gen int year = 2004 + _n\ngen double x = rnormal()\ngen double eta = 0.3 * x + 0.7 * a + 0.5 * gg\ngen int yo = 1 + (eta + logit(runiform()) > -1) + (eta + logit(runiform()) > 3)\nmeologit yo x year || g: || id:\ngen double b_yr = _b[year]\ngen double se_yr = _se[year]\ngen double cut1 = _b[/cut1]\ngen double se_cut1 = _se[/cut1]\npredict double pxb, xb",
                "b_yr se_yr cut1 se_cut1 pxb",
            ),
            (
                "clear\nset seed 1798\nset obs 64\ngen int id = _n\ngen int g = ceil(_n / 8)\ngen double a = rnormal()\ngen double c = rnormal()\nbysort g (id): gen double gg = c[1]\nsort id\nexpand 6\nbysort id: gen int year = 2004 + _n\ngen double x = rnormal()\ngen double eta = 0.3 * x + 0.7 * a + 0.5 * gg\ngen int yo = 1 + (eta + logit(runiform()) > -1) + (eta + logit(runiform()) > 3)\nmeoprobit yo x year || g: || id:\ngen double b_yr = _b[year]\ngen double se_yr = _se[year]\ngen double cut1 = _b[/cut1]\ngen double se_cut1 = _se[/cut1]",
                "b_yr se_yr cut1 se_cut1",
            ),
            (
                "clear\nset seed 1798\nset obs 64\ngen int id = _n\ngen double a = rnormal()\ngen double b1 = rnormal()\nexpand 6\nbysort id: gen int year = 2004 + _n\ngen double x = rnormal()\ngen double eta = (0.3 + 0.6 * b1) * x + 0.7 * a\ngen int yo = 1 + (eta + logit(runiform()) > -1) + (eta + logit(runiform()) > 3)\nmeologit yo x year || id: x, vce(robust)\ngen double se_yr = _se[year]\ngen double se_x = _se[x]\ngen double se_cut1 = _se[/cut1]",
                "se_yr se_x se_cut1",
            ),
            (
                "clear\nset seed 445566\nset obs 120\ngen int id = _n\ngen double u = 0.8 * rnormal()\nexpand 8\nbysort id: gen int t = _n\ngen double x = rnormal()\ngen double y1200 = 1800 + 1 + 0.5 * x + u + rnormal()\nmixed y1200 x || id:\ngen double b_cons = _b[_cons]\ngen double se_lns1 = _se[lns1_1_1:_cons]\ngen double se_e = _se[lnsig_e:_cons]\npredict double pfit, fitted",
                "b_cons se_lns1 se_e pfit",
            ),
        ],
    );
    let case_r7 = DiffCase::workflow("heavy_m2_raw_year_and_mean", script_r7)
        .require_scalars(strings(&[
            "e(N)",
            "e(ll)",
            "e(rank)",
            "e(converged)",
            "e(cmd)",
            "e(depvar)",
        ]))
        .optional_scalars(strings(&["e(df_m)", "e(chi2)", "e(p)"]))
        .require_sample(true)
        .compare_dataset(true)
        .tolerances(5e-4, 3e-3);
    run_bundle(&case_r7);
}

#[test]
fn heavy_m2_ordered_collin_and_xtivreg_year() {
    // P1-A (separated dummy in `meologit`), P1-B (collinearity with implicit cutpoint
    // constant in `meologit`/`meoprobit`), P1-C (`xtivreg, re/be/ec2sls` on almost-balanced raw
    // `year`), and P2-1 (`mixed ..., noconstant` when covariates span constant under large mean).
    let script = packed_script(
        "clear all\n",
        &[
            // P1-A: separated dummy in `meologit` (with & without raw `year`)
            (
                "clear\nset seed 2\nset obs 300\ngen int id = _n\ngen double a = rnormal()\ngen byte female = runiform() > 0.5\nexpand 4\nbysort id: gen int year = 2004 + _n\ngen double x = rnormal()\ngen double eta = 0.5 * x + 0.8 * a + 0.3 * female\ngen int yo = 1 + (eta + logit(runiform()) > -1) + (eta + logit(runiform()) > 1.5)\ngen byte d = (yo == 3 & runiform() < 0.2)\nmeologit yo x d || id:\ngen double b_x = _b[x]\ngen double se_x = _se[x]\ngen byte d_insig = (_se[d] == 0 | abs(_b[d] / _se[d]) < 0.1)",
                "b_x se_x d_insig",
            ),
            (
                "clear\nset seed 2\nset obs 300\ngen int id = _n\ngen double a = rnormal()\ngen byte female = runiform() > 0.5\nexpand 4\nbysort id: gen int year = 2004 + _n\ngen double x = rnormal()\ngen double eta = 0.5 * x + 0.8 * a + 0.3 * female\ngen int yo = 1 + (eta + logit(runiform()) > -1) + (eta + logit(runiform()) > 1.5)\ngen byte d = (yo == 3 & runiform() < 0.2)\nmeologit yo x year d || id:\ngen double se_yr = _se[year]\ngen byte d_insig = (_se[d] == 0 | abs(_b[d] / _se[d]) < 0.1)",
                "se_yr d_insig",
            ),
            // P1-B: covariates collinear with implicit constant in `meologit` & `meoprobit`
            (
                "clear\nset seed 2\nset obs 300\ngen int id = _n\ngen double a = rnormal()\ngen byte female = runiform() > 0.5\ngen byte male = !female\nexpand 4\nbysort id: gen int year = 2004 + _n\ngen double x = rnormal()\ngen double eta = 0.5 * x + 0.8 * a + 0.3 * female\ngen int yo = 1 + (eta + logit(runiform()) > -1) + (eta + logit(runiform()) > 1.5)\nmeologit yo x male female || id:\ngen double b_male = _b[male]\ngen double se_male = _se[male]\ngen double b_fem = _b[female]",
                "b_male se_male b_fem",
            ),
            (
                "clear\nset seed 1\nset obs 300\ngen int id = _n\ngen double a = rnormal()\ngen byte female = runiform() > 0.5\nexpand 4\nbysort id: gen int year = 2004 + _n\ngen double x = rnormal()\ngen double eta = 0.5 * x + 0.8 * a + 0.3 * female\ngen int yo = 1 + (eta + logit(runiform()) > -1) + (eta + logit(runiform()) > 1.5)\nmeologit yo x i.year year || id:\ngen double b2006 = _b[2006.year]\ngen double se2006 = _se[2006.year]\ngen double b_yr = _b[year]",
                "b2006 se2006 b_yr",
            ),
            (
                "clear\nset seed 1\nset obs 300\ngen int id = _n\ngen double a = rnormal()\ngen byte female = runiform() > 0.5\nexpand 4\nbysort id: gen int year = 2004 + _n\ngen double x = rnormal()\ngen double eta = 0.5 * x + 0.8 * a + 0.3 * female\ngen int yo = 1 + (eta + logit(runiform()) > -1) + (eta + logit(runiform()) > 1.5)\nmeologit yo x female if female == 1 || id:\ngen double b_fem = _b[female]\ngen double se_fem = _se[female]",
                "b_fem se_fem",
            ),
            (
                "clear\nset seed 1\nset obs 300\ngen int id = _n\ngen double a = rnormal()\ngen byte female = runiform() > 0.5\ngen byte male = !female\nexpand 4\nbysort id: gen int year = 2004 + _n\ngen double x = rnormal()\ngen double eta = 0.5 * x + 0.8 * a + 0.3 * female\ngen int yo = 1 + (eta + logit(runiform()) > -1) + (eta + logit(runiform()) > 1.5)\nmeoprobit yo x male female || id:\ngen double b_male = _b[male]\ngen double b_fem = _b[female]",
                "b_male b_fem",
            ),
            // P1-C: `xtivreg, re`, `be`, `re ec2sls`, `re vce(robust)` on almost-balanced raw `year`
            (
                "clear\nset seed 3\nset obs 1000\ngen int id = _n\ngen double a = rnormal()\ngen double w = rnormal()\nexpand 5\nbysort id: gen int t = _n\ngen int year = 2010 + t\ngen double z = rnormal()\ngen double v = rnormal()\ngen double x = 0.6 * z + v + 0.5 * a\ngen double y = 1 + 0.5 * x + 0.1 * t + 0.8 * a + 0.5 * v + 0.3 * w + rnormal()\nreplace y = . in 17\nxtset id year\nxtivreg y year w (x = z), re\ngen double sigu = e(sigma_u)\ngen double bx = _b[x]\ngen double sex = _se[x]\ngen double sew = _se[w]\ngen double seyr = _se[year]",
                "sigu bx sex sew seyr",
            ),
            (
                "clear\nset seed 3\nset obs 1000\ngen int id = _n\ngen double a = rnormal()\ngen double w = rnormal()\nexpand 5\nbysort id: gen int t = _n\ngen int year = 2010 + t\ngen double z = rnormal()\ngen double v = rnormal()\ngen double x = 0.6 * z + v + 0.5 * a\ngen double y = 1 + 0.5 * x + 0.1 * t + 0.8 * a + 0.5 * v + 0.3 * w + rnormal()\nreplace y = . in 17\nxtset id year\nxtivreg y year w (x = z), re ec2sls\ngen double sigu = e(sigma_u)\ngen double bx = _b[x]\ngen double sex = _se[x]\ngen double sew = _se[w]",
                "sigu bx sex sew",
            ),
            (
                "clear\nset seed 3\nset obs 1000\ngen int id = _n\ngen double a = rnormal()\ngen double w = rnormal()\nexpand 5\nbysort id: gen int t = _n\ngen int year = 2010 + t\ngen double z = rnormal()\ngen double v = rnormal()\ngen double x = 0.6 * z + v + 0.5 * a\ngen double y = 1 + 0.5 * x + 0.1 * t + 0.8 * a + 0.5 * v + 0.3 * w + rnormal()\nreplace y = . in 17\nxtset id year\nxtivreg y year w (x = z), re vce(robust)\ngen double sex = _se[x]\ngen double sew = _se[w]",
                "sex sew",
            ),
            // `mixed ..., noconstant` when factor dummies span constant under large mean (4000)
            (
                "clear\nset seed 7788\nset obs 120\ngen int id = _n\ngen double u = 0.8 * rnormal()\nexpand 8\nbysort id: gen int t = _n\ngen byte g = mod(_n, 3) + 1\ngen double y4k = 4000 + 1 + 0.5 * (g == 2) - 0.3 * (g == 3) + u + rnormal()\nmixed y4k ibn.g, noconstant || id:\ngen double b1 = _b[1.g]\ngen double se_lns1 = _se[lns1_1_1:_cons]\ngen double se_e = _se[lnsig_e:_cons]",
                "b1 se_lns1 se_e",
            ),
        ],
    );
    let case = DiffCase::workflow("heavy_m2_ordered_collin_and_xtivreg_year", script)
        .require_scalars(strings(&["e(N)", "e(cmd)", "e(depvar)"]))
        .optional_scalars(strings(&[
            "e(ll)",
            "e(rank)",
            "e(converged)",
            "e(chi2)",
            "e(sigma_u)",
            "e(sigma_e)",
        ]))
        .require_sample(true)
        .compare_dataset(true)
        .tolerances(5e-4, 2e-3);
    run_bundle(&case);

    // Separate checkpoint for `xtivreg y year w (x = z), be` on the 1-missing-row 1000-panel
    // raw-year fixture (Stata's `invsym(V)` drops `e(rank)` from 4 to 3 on the 1e7 `_cons`
    // variance, whereas `xtivreg y t w (x = z), be` has `e(rank) = 4`; all coefficients, SEs,
    // and `e(df_m)` match Stata to 6 digits).
    let script_be = packed_script(
        "clear all\n",
        &[(
            "clear\nset seed 3\nset obs 1000\ngen int id = _n\ngen double a = rnormal()\ngen double w = rnormal()\nexpand 5\nbysort id: gen int t = _n\ngen int year = 2010 + t\ngen double z = rnormal()\ngen double v = rnormal()\ngen double x = 0.6 * z + v + 0.5 * a\ngen double y = 1 + 0.5 * x + 0.1 * t + 0.8 * a + 0.5 * v + 0.3 * w + rnormal()\nreplace y = . in 17\nxtset id year\nxtivreg y year w (x = z), be\ngen double bx = _b[x]\ngen double sex = _se[x]\ngen double bw = _b[w]\ngen double sew = _se[w]\ngen double byr = _b[year]\ngen double seyr = _se[year]",
            "bx sex bw sew byr seyr",
        )],
    );
    let case_be = DiffCase::workflow("heavy_m2_xtivreg_be_raw_year", script_be)
        .require_scalars(strings(&[
            "e(N)",
            "e(N_g)",
            "e(df_m)",
            "e(cmd)",
            "e(depvar)",
        ]))
        .require_sample(true)
        .compare_dataset(true)
        .tolerances(5e-4, 2e-3);
    run_bundle(&case_be);
}

#[test]
fn heavy_m2_ordered_separated_base_level() {
    // P1-1 (separated group as factor base `i.region` in `meoprobit`/`meologit`,
    // RE & fixed-only).
    let script_sep = packed_script(
        "clear all\n",
        &[
            (
                "clear\nset seed 1\nset obs 300\ngen int id = _n\ngen double a = rnormal()\ngen byte region = 2 + floor(3 * runiform())\nreplace region = 1 if _n <= 5\nexpand 4\ngen double x = rnormal()\ngen double eta = 0.5 * x + 0.8 * a\ngen int yo = 1 + (eta + logit(runiform()) > -1) + (eta + logit(runiform()) > 1.5)\nreplace yo = 3 if region == 1\nmeoprobit yo x i.region || id:\ngen double b_x = _b[x]\ngen double se_x = _se[x]\ngen byte reg_insig = (_se[2.region] > 0 & abs(_b[2.region] / _se[2.region]) < 0.1)",
                "b_x se_x reg_insig",
            ),
            (
                "clear\nset seed 1\nset obs 300\ngen int id = _n\ngen double a = rnormal()\ngen byte region = 2 + floor(3 * runiform())\nreplace region = 1 if _n <= 5\nexpand 4\ngen double x = rnormal()\ngen double eta = 0.5 * x + 0.8 * a\ngen int yo = 1 + (eta + logit(runiform()) > -1) + (eta + logit(runiform()) > 1.5)\nreplace yo = 3 if region == 1\nmeologit yo x i.region\ngen double b_x = _b[x]\ngen double se_x = _se[x]\ngen byte reg_insig = (_se[2.region] > 0 & abs(_b[2.region] / _se[2.region]) < 0.1)",
                "b_x se_x reg_insig",
            ),
            (
                "clear\nset seed 1\nset obs 300\ngen int id = _n\ngen double a = rnormal()\ngen byte region = 2 + floor(3 * runiform())\nreplace region = 1 if _n <= 5\nexpand 4\ngen double x = rnormal()\ngen double eta = 0.5 * x + 0.8 * a\ngen int yo = 1 + (eta + logit(runiform()) > -1) + (eta + logit(runiform()) > 1.5)\nreplace yo = 3 if region == 1\nmeoprobit yo x i.region\ngen double b_x = _b[x]\ngen double se_x = _se[x]\ngen byte reg_insig = (_se[2.region] > 0 & abs(_b[2.region] / _se[2.region]) < 0.1)",
                "b_x se_x reg_insig",
            ),
        ],
    );
    let case_sep = DiffCase::workflow("heavy_m2_ordered_sep_base", script_sep)
        .require_scalars(strings(&[
            "e(N)",
            "e(ll)",
            "e(chi2)",
            "e(converged)",
            "e(cmd)",
        ]))
        .require_sample(true)
        .compare_dataset(true)
        .tolerances(5e-4, 2e-3);
    run_bundle(&case_sep);
}

#[test]
fn heavy_m2_binary_separated_base_level() {
    // Base-level perfect-predictor screening in `melogit`/`xtlogit`/`xtprobit`
    // vs non-dropping `xtmelogit`
    let sep_bin_fixture = r#"
clear all
set seed 5
set obs 160
gen int id = _n
gen int g = ceil(_n / 10)
gen double a = rnormal()
gen double ag = 0.6 * rnormal()
bysort g (id): replace ag = ag[1]
gen byte region = 2 + floor(3 * runiform())
replace region = 1 if _n <= 10
expand 4
gen double x = rnormal()
gen double eta = 0.5 * x + 0.8 * a + ag
gen byte yb = (eta + logit(runiform()) > 0)
replace yb = 1 if region == 1
gen byte d = (region == 1)
"#;
    let script_sep_bin = packed_script(
        sep_bin_fixture,
        &[
            (
                "melogit yb x i.region || id:\ngen double b2 = _b[2.region]\ngen double se2 = _se[2.region]\ngen double b4 = _b[4.region]",
                "b2 se2 b4",
            ),
            (
                "melogit yb x i.region || g: || id:\ngen double b2 = _b[2.region]\ngen double se2 = _se[2.region]",
                "b2 se2",
            ),
            (
                "melogit yb i.region##c.x || id:\ngen double b2 = _b[2.region]\ngen double b2x = _b[2.region#c.x]",
                "b2 b2x",
            ),
            (
                "xtlogit yb x i.region, re i(id)\ngen double b2 = _b[2.region]\ngen double se2 = _se[2.region]\ngen double b4 = _b[4.region]",
                "b2 se2 b4",
            ),
            (
                "xtprobit yb x i.region, re i(id)\ngen double b2 = _b[2.region]\ngen double se2 = _se[2.region]\ngen double b4 = _b[4.region]",
                "b2 se2 b4",
            ),
            (
                "xtmelogit yb x i.region || id:\ngen double b_x = _b[x]\ngen double se_x = _se[x]\ngen byte reg_insig = (_se[2.region] > 0 & abs(_b[2.region] / _se[2.region]) < 0.1)",
                "b_x se_x reg_insig",
            ),
            (
                "xtmelogit yb x d || id:\ngen double b_x = _b[x]\ngen double se_x = _se[x]\ngen byte d_insig = (_se[d] > 0 & abs(_b[d] / _se[d]) < 0.1)",
                "b_x se_x d_insig",
            ),
        ],
    );
    let case_sep_bin = DiffCase::workflow("heavy_m2_sep_binary_base", script_sep_bin)
        .require_scalars(strings(&[
            "e(N)",
            "e(ll)",
            "e(rank)",
            "e(chi2)",
            "e(converged)",
            "e(cmd)",
        ]))
        .require_sample(true)
        .compare_dataset(true)
        .tolerances(5e-4, 2e-3);
    run_bundle(&case_sep_bin);
}

#[test]
fn heavy_m2_separation_in_zero_count_and_tobit() {
    // Zero-panel-variance & nested `meologit`, all-zero `mepoisson` and
    // `xtpoisson, re normal`, and fully-censored `metobit` (`d` and `i.region`)
    let script_sep_all = packed_script(
        "clear all\n",
        &[
            (
                "clear\nset seed 501\nset obs 80\ngen int id = _n\ngen byte region = 2 + floor(3 * runiform())\nreplace region = 1 if _n <= 12\nexpand 3\ngen double x = rnormal()\ngen int yo = 1 + (0.5 * x + logit(runiform()) > -1) + (0.5 * x + logit(runiform()) > 1.5)\nreplace yo = 3 if region == 1\ngen byte d = (region == 1)\nmeologit yo x d || id:\ngen double b_x = _b[x]\ngen double se_x = _se[x]\ngen byte d_insig = (_se[d] > 0 & abs(_b[d] / _se[d]) < 0.1)",
                "b_x se_x d_insig",
            ),
            (
                "clear\nset seed 5\nset obs 160\ngen int id = _n\ngen int g = ceil(_n / 10)\ngen double a = rnormal()\ngen double ag = 0.6 * rnormal()\nbysort g (id): replace ag = ag[1]\ngen byte region = 2 + floor(3 * runiform())\nreplace region = 1 if _n <= 8\nexpand 4\ngen double x = rnormal()\ngen double eta = 0.5 * x + 0.8 * a + ag\ngen int yo = 1 + (eta + logit(runiform()) > -1) + (eta + logit(runiform()) > 1.5)\nreplace yo = 3 if region == 1\ngen byte d = (region == 1)\nmeologit yo x d || g: || id:\ngen double b_x = _b[x]\ngen double se_x = _se[x]\ngen byte d_insig = (_se[d] > 0 & abs(_b[d] / _se[d]) < 0.1)",
                "b_x se_x d_insig",
            ),
            (
                "clear\nset seed 5\nset obs 300\ngen int id = _n\ngen double a = 0.5 * rnormal()\ngen byte d = (_n <= 60)\nexpand 3\ngen double x = rnormal()\ngen int yc = floor(exp(0.3 + 0.5 * x + a) + 2 * runiform())\nreplace yc = 0 if d == 1\nmepoisson yc x d || id:\ngen double b_x = _b[x]\ngen double se_x = _se[x]\ngen byte d_insig = (_se[d] > 0 & abs(_b[d] / _se[d]) < 0.1)",
                "b_x se_x d_insig",
            ),
            (
                "clear\nset seed 5\nset obs 300\ngen int id = _n\ngen double a = 0.5 * rnormal()\ngen byte d = (_n <= 60)\nexpand 3\ngen double x = rnormal()\ngen int yc = floor(exp(0.3 + 0.5 * x + a) + 2 * runiform())\nreplace yc = 0 if d == 1\nxtpoisson yc x d, re normal i(id)\ngen double b_x = _b[x]\ngen double se_x = _se[x]\ngen byte d_insig = (_se[d] > 0 & abs(_b[d] / _se[d]) < 0.1)",
                "b_x se_x d_insig",
            ),
            (
                "clear\nset seed 5\nset obs 200\ngen int id = _n\ngen double a = 0.6 * rnormal()\ngen byte region = 2 + floor(3 * runiform())\nreplace region = 1 if _n <= 20\ngen byte d = (region == 1)\nexpand 4\ngen double x = rnormal()\ngen double yt = max(0, 1 + 0.5 * x + a + rnormal())\nreplace yt = 0 if region == 1\nmetobit yt x d || id:, ll(0)\ngen double b_x = _b[x]\ngen double se_x = _se[x]\ngen byte d_insig = (_se[d] > 0 & abs(_b[d] / _se[d]) < 0.1)",
                "b_x se_x d_insig",
            ),
            (
                "clear\nset seed 5\nset obs 200\ngen int id = _n\ngen double a = 0.6 * rnormal()\ngen byte region = 2 + floor(3 * runiform())\nreplace region = 1 if _n <= 20\nexpand 4\ngen double x = rnormal()\ngen double yt = max(0, 1 + 0.5 * x + a + rnormal())\nreplace yt = 0 if region == 1\nmetobit yt x i.region || id:, ll(0)\ngen double b_x = _b[x]\ngen double se_x = _se[x]\ngen byte reg_insig = (_se[2.region] > 0 & abs(_b[2.region] / _se[2.region]) < 0.1)",
                "b_x se_x reg_insig",
            ),
        ],
    );
    let case_sep_all = DiffCase::workflow("heavy_m2_sep_zero_count_tobit", script_sep_all)
        .require_scalars(strings(&[
            "e(N)",
            "e(ll)",
            "e(rank)",
            "e(chi2)",
            "e(converged)",
            "e(cmd)",
        ]))
        .require_sample(true)
        .compare_dataset(true)
        .tolerances(5e-4, 2e-3);
    run_bundle(&case_sep_all);
}

#[test]
fn heavy_m2_raw_year_interactions() {
    // Raw calendar-year interaction `i.treat##c.year` across nested/random-slope/cov(un)/robust `me*`
    let int_fixture = r#"
clear all
set seed 1
set obs 100
gen int g = ceil(_n / 10)
gen int id = _n
gen byte treat = runiform() > 0.5
gen double a = rnormal()
expand 5
bysort id: gen int year = 2004 + _n
gen double x = rnormal()
gen double e = 0.5 * x + a + 0.1 * (year - 2007) + 0.15 * treat * (year - 2007) + logit(runiform())
gen byte yb = e > 0
gen int yo = 1 + (e > -1) + (e > 1.5)
gen int yc = floor(exp(0.2 + 0.3 * x + 0.4 * a + 0.05 * (year - 2007) + 0.08 * treat * (year - 2007)) + 2 * runiform())
"#;
    let script_int = packed_script(
        int_fixture,
        &[
            (
                "melogit yb x i.treat##c.year || g: || id:\ngen double b_int = _b[1.treat#c.year]\ngen double se_int = _se[1.treat#c.year]\ngen double se_tr = _se[1.treat]\ngen double se_yr = _se[year]",
                "b_int se_int se_tr se_yr",
            ),
            (
                "meologit yo x i.treat##c.year || g: || id:\ngen double b_int = _b[1.treat#c.year]\ngen double se_int = _se[1.treat#c.year]\ngen double se_c1 = _se[/cut1]",
                "b_int se_int se_c1",
            ),
            (
                "mepoisson yc x i.treat##c.year || g: || id:\ngen double b_int = _b[1.treat#c.year]\ngen double se_int = _se[1.treat#c.year]",
                "b_int se_int",
            ),
        ],
    );
    let case_int = DiffCase::workflow("heavy_m2_raw_year_interactions", script_int)
        .require_scalars(strings(&[
            "e(N)",
            "e(ll)",
            "e(rank)",
            "e(converged)",
            "e(cmd)",
            "e(depvar)",
        ]))
        .optional_scalars(strings(&["e(chi2)", "e(p)"]))
        .require_sample(true)
        .compare_dataset(true)
        .tolerances(5e-4, 2e-3);
    run_bundle(&case_int);
}

#[test]
fn heavy_m2_raw_year_interactions_with_a_random_slope() {
    let int_rs_fixture = r#"
clear all
set seed 1
set obs 100
gen int id = _n
gen byte treat = runiform() > 0.5
gen double a = rnormal()
gen double b1 = 0.6 * rnormal()
expand 5
bysort id: gen int year = 2004 + _n
gen double x = rnormal()
gen double e = (0.5 + b1) * x + a + 0.1 * (year - 2007) + 0.15 * treat * (year - 2007) + logit(runiform())
gen byte yb = e > 0
"#;
    let script_int_rs = packed_script(
        int_rs_fixture,
        &[
            (
                "melogit yb x i.treat##c.year || id: x, vce(robust)\ngen double b_int = _b[1.treat#c.year]\ngen double se_int = _se[1.treat#c.year]",
                "b_int se_int",
            ),
            (
                "melogit yb x i.treat##c.year || id: x, cov(un)\ngen double b_int = _b[1.treat#c.year]\ngen double se_int = _se[1.treat#c.year]",
                "b_int se_int",
            ),
        ],
    );
    let case_int_rs = DiffCase::workflow("heavy_m2_raw_year_interactions_rs", script_int_rs)
        .require_scalars(strings(&[
            "e(N)",
            "e(ll)",
            "e(rank)",
            "e(converged)",
            "e(cmd)",
            "e(depvar)",
        ]))
        .optional_scalars(strings(&["e(chi2)", "e(p)"]))
        .require_sample(true)
        .compare_dataset(true)
        .tolerances(5e-4, 2e-3);
    run_bundle(&case_int_rs);
}

#[test]
fn heavy_m2_raw_year_interactions_ordered_probit() {
    let int_op_fixture = r#"
clear all
set seed 1
set obs 60
gen int g = ceil(_n / 10)
gen int id = _n
gen byte treat = runiform() > 0.5
gen double a = rnormal()
expand 5
bysort id: gen int year = 2004 + _n
gen double x = rnormal()
gen double e = 0.5 * x + a + 0.1 * (year - 2007) + 0.15 * treat * (year - 2007) + logit(runiform())
gen int yo = 1 + (e > -1) + (e > 1.5)
"#;
    let script_int_op = packed_script(
        int_op_fixture,
        &[(
            "meoprobit yo x i.treat##c.year || g: || id:\ngen double b_int = _b[1.treat#c.year]\ngen double se_int = _se[1.treat#c.year]",
            "b_int se_int",
        )],
    );
    let case_int_op = DiffCase::workflow("heavy_m2_raw_year_interactions_op", script_int_op)
        .require_scalars(strings(&[
            "e(N)",
            "e(ll)",
            "e(rank)",
            "e(converged)",
            "e(cmd)",
            "e(depvar)",
        ]))
        .optional_scalars(strings(&["e(chi2)", "e(p)"]))
        .require_sample(true)
        .compare_dataset(true)
        .tolerances(5e-4, 2e-3);
    run_bundle(&case_int_op);
}

#[test]
fn heavy_m2_collapsed_ancillary_vce() {
    // Live Stata parity for collapsed variance/ancillary directions
    // (`melogit cov(un)` OIM & robust, `xtnbreg, re` without overdispersion, `mixed cov(un)`
    // zero slope variance) and `vce(opg)` when `n_groups == active_count`.
    let script_anc = packed_script(
        "clear all\n",
        &[
            (
                "clear\nset seed 44\nset obs 200\ngen int id = _n\ngen double a = 0.8 * rnormal()\ngen double ax = 0 * rnormal()\nexpand 4\nbysort id: gen int t = _n\nsort id t\ngen double x = rnormal()\ngen double w2 = rnormal() + 0.3 * x\ngen double eta = 0.5 * x - 0.3 * w2 + a + ax * x\ngen double u1 = runiform()\ngen byte yb = (eta + logit(u1) > 0)\nmelogit yb x w2 || id: x, cov(un)\ngen double sex = _se[x]\ngen double sew2 = _se[w2]",
                "sex sew2",
            ),
            (
                "clear\nset seed 44\nset obs 200\ngen int id = _n\ngen double a = 0.8 * rnormal()\ngen double ax = 0 * rnormal()\nexpand 4\nbysort id: gen int t = _n\nsort id t\ngen double x = rnormal()\ngen double w2 = rnormal() + 0.3 * x\ngen double eta = 0.5 * x - 0.3 * w2 + a + ax * x\ngen double u1 = runiform()\ngen byte yb = (eta + logit(u1) > 0)\nmelogit yb x w2 || id: x, cov(un) vce(robust)\ngen double sex = _se[x]\ngen double sew2 = _se[w2]",
                "sex sew2",
            ),
            (
                "clear\nset seed 40169\nset obs 150\ngen int id = _n\ngen double a = 0.5 * rnormal()\nexpand 5\nbysort id: gen int t = _n\nsort id t\ngen double x = rnormal()\ngen byte treat = runiform() < 0.5\ngen double mu = exp(0.7 + 0.3 * x + 0.2 * treat + a + 0 * rnormal())\ngen double u = runiform()\ngen int yc = 0\ngen double p = exp(-mu)\ngen double F = p\nforvalues k = 1/60 {\nquietly replace yc = `k' if u > F\nquietly replace p = p * mu / `k'\nquietly replace F = F + p\n}\nxtset id t\nxtnbreg yc x i.treat, re\ngen double sex = _se[x]\ngen double setr = _se[1.treat]",
                "sex setr",
            ),
            (
                "clear\nset seed 6187\nset obs 400\ngen int id = _n\ngen double a = rnormal()\ngen double b = 0 * rnormal()\nexpand 4\nbysort id: gen int t = _n\nsort id t\ngen double tc = t - 2.5\ngen double x = rnormal()\ngen double e = rnormal()\ngen double y = 10 + 0.5 * x + 0.2 * t + a + b * tc + e\nmixed y x t || id: t, cov(un)\ngen double se_e = _se[lnsig_e:_cons]\ngen double se_x = _se[x]",
                "se_e se_x",
            ),
            (
                "clear\nset seed 12\nset obs 6\ngen int id = _n\ngen double a = 0.6 * rnormal()\nexpand 20\ngen double x = rnormal()\ngen double w = rnormal()\ngen double yt = max(0, 1 + 0.5 * x - 0.3 * w + a + rnormal())\nmetobit yt x w || id:, ll(0) vce(opg)\ngen double sex = _se[x]\ngen double sew = _se[w]",
                "sex sew",
            ),
        ],
    );
    let case_anc = DiffCase::workflow("heavy_m2_collapsed_ancillary_vce", script_anc)
        .require_scalars(strings(&["e(N)", "e(ll)", "e(converged)", "e(cmd)"]))
        .optional_scalars(strings(&["e(chi2)"]))
        .require_sample(true)
        .compare_dataset(true)
        .tolerances(5e-4, 3e-3);
    run_bundle(&case_anc);
}

#[test]
fn heavy_m2_xt_binary_high_sigma() {
    // Live Stata parity for `xtlogit, re` and `xtprobit, re` under strong panel
    // heterogeneity (`sigma_u = 1.8..5.0`) across OIM, `vce(robust)`, `vce(cluster)`,
    // `intmethod(ghermite)`, and `intpoints(30)`.
    let script = packed_script(
        "clear all\n",
        &[
            (
                "clear\nset seed 10251\nset obs 200\ngen int id = _n\ngen double u = 2.5 * rnormal()\nexpand 6\nbysort id: gen int t = _n\ngen double x1 = rnormal()\ngen double x2 = rnormal()\ngen byte y = runiform() < invlogit(-0.3 + 0.6 * x1 - 0.4 * x2 + u)\nxtset id t\nxtlogit y x1 x2, re\ngen double bx1 = _b[x1]\ngen double sex1 = _se[x1]\ngen double sigu = e(sigma_u)\npredict double pstdp, stdp",
                "bx1 sex1 sigu pstdp",
            ),
            (
                "clear\nset seed 20181\nset obs 200\ngen int id = _n\ngen double u = 1.8 * rnormal()\nexpand 6\nbysort id: gen int t = _n\ngen double x1 = rnormal()\ngen double x2 = rnormal()\ngen byte y = (-0.2 + 0.5 * x1 - 0.3 * x2 + u + rnormal()) > 0\nxtset id t\nxtprobit y x1 x2, re\ngen double bx1 = _b[x1]\ngen double sex1 = _se[x1]\ngen double sigu = e(sigma_u)\npredict double pstdp, stdp",
                "bx1 sex1 sigu pstdp",
            ),
            (
                "clear\nset seed 10351\nset obs 200\ngen int id = _n\ngen int cl = ceil(_n / 5)\ngen double u = 3.5 * rnormal()\nexpand 6\nbysort id: gen int t = _n\ngen double x1 = rnormal()\ngen double x2 = rnormal()\ngen byte y = runiform() < invlogit(-0.3 + 0.6 * x1 - 0.4 * x2 + u)\nxtset id t\nxtlogit y x1 x2, re\ngen double bx1 = _b[x1]\ngen double sex1 = _se[x1]\ngen double sigu = e(sigma_u)",
                "bx1 sex1 sigu",
            ),
            (
                "clear\nset seed 10351\nset obs 200\ngen int id = _n\ngen int cl = ceil(_n / 5)\ngen double u = 3.5 * rnormal()\nexpand 6\nbysort id: gen int t = _n\ngen double x1 = rnormal()\ngen double x2 = rnormal()\ngen byte y = runiform() < invlogit(-0.3 + 0.6 * x1 - 0.4 * x2 + u)\nxtset id t\nxtlogit y x1 x2, re vce(robust)\ngen double bx1 = _b[x1]\ngen double sex1 = _se[x1]",
                "bx1 sex1",
            ),
            (
                "clear\nset seed 10351\nset obs 200\ngen int id = _n\ngen int cl = ceil(_n / 5)\ngen double u = 3.5 * rnormal()\nexpand 6\nbysort id: gen int t = _n\ngen double x1 = rnormal()\ngen double x2 = rnormal()\ngen byte y = runiform() < invlogit(-0.3 + 0.6 * x1 - 0.4 * x2 + u)\nxtset id t\nxtlogit y x1 x2, re vce(cluster cl)\ngen double bx1 = _b[x1]\ngen double sex1 = _se[x1]",
                "bx1 sex1",
            ),
            (
                "clear\nset seed 10351\nset obs 200\ngen int id = _n\ngen double u = 3.5 * rnormal()\nexpand 6\nbysort id: gen int t = _n\ngen double x1 = rnormal()\ngen double x2 = rnormal()\ngen byte y = runiform() < invlogit(-0.3 + 0.6 * x1 - 0.4 * x2 + u)\nxtset id t\nxtlogit y x1 x2, re intmethod(ghermite)\ngen double bx1 = _b[x1]\ngen double sex1 = _se[x1]\ngen double sigu = e(sigma_u)",
                "bx1 sex1 sigu",
            ),
            (
                "clear\nset seed 20241\nset obs 200\ngen int id = _n\ngen double u = 2.4 * rnormal()\nexpand 6\nbysort id: gen int t = _n\ngen double x1 = rnormal()\ngen double x2 = rnormal()\ngen byte y = (-0.2 + 0.5 * x1 - 0.3 * x2 + u + rnormal()) > 0\nxtset id t\nxtprobit y x1 x2, re\ngen double bx1 = _b[x1]\ngen double sex1 = _se[x1]\ngen double sigu = e(sigma_u)",
                "bx1 sex1 sigu",
            ),
            (
                "clear\nset seed 20241\nset obs 200\ngen int id = _n\ngen double u = 2.4 * rnormal()\nexpand 6\nbysort id: gen int t = _n\ngen double x1 = rnormal()\ngen double x2 = rnormal()\ngen byte y = (-0.2 + 0.5 * x1 - 0.3 * x2 + u + rnormal()) > 0\nxtset id t\nxtprobit y x1 x2, re vce(robust)\ngen double bx1 = _b[x1]\ngen double sex1 = _se[x1]",
                "bx1 sex1",
            ),
            (
                "clear\nset seed 10452\nset obs 200\ngen int id = _n\ngen double u = 4.5 * rnormal()\nexpand 6\nbysort id: gen int t = _n\ngen double x1 = rnormal()\ngen double x2 = rnormal()\ngen byte y = runiform() < invlogit(-0.3 + 0.6 * x1 - 0.4 * x2 + u)\nxtset id t\nxtlogit y x1 x2, re intpoints(30)\ngen double bx1 = _b[x1]\ngen double sex1 = _se[x1]\ngen double sigu = e(sigma_u)",
                "bx1 sex1 sigu",
            ),
            (
                "clear\nset seed 99\nset obs 200\ngen int id = _n\ngen double u = 0.8 * rnormal()\nexpand 5\nbysort id: gen int t = _n\ngen double x1 = rnormal()\ngen double x2 = runiform() < 0.4\ngen byte y = runiform() < invlogit(-0.3 + 0.6 * x1 - 0.4 * x2 + u)\nxtset id t\nxtlogit y x1 x2, re intpoints(80)\ngen double bx2 = _b[x2]\ngen double sex2 = _se[x2]\ngen double sigu = e(sigma_u)",
                "bx2 sex2 sigu",
            ),
            (
                "clear\nset seed 99\nset obs 200\ngen int id = _n\ngen double u = 0.8 * rnormal()\nexpand 5\nbysort id: gen int t = _n\ngen double x1 = rnormal()\ngen double x2 = runiform() < 0.4\ngen byte y = runiform() < invlogit(-0.3 + 0.6 * x1 - 0.4 * x2 + u)\nxtset id t\nxtlogit y x1 x2, re intpoints(195)\ngen double bx2 = _b[x2]\ngen double sex2 = _se[x2]\ngen double sigu = e(sigma_u)",
                "bx2 sex2 sigu",
            ),
            (
                "clear\nset seed 99\nset obs 200\ngen int id = _n\ngen double u = 0.8 * rnormal()\nexpand 5\nbysort id: gen int t = _n\ngen double x1 = rnormal()\ngen double x2 = runiform() < 0.4\ngen byte y = runiform() < invlogit(-0.3 + 0.6 * x1 - 0.4 * x2 + u)\nxtset id t\nxtprobit y x1 x2, re intpoints(60)\ngen double bx2 = _b[x2]\ngen double sex2 = _se[x2]\ngen double sigu = e(sigma_u)",
                "bx2 sex2 sigu",
            ),
            (
                "clear\nset seed 99\nset obs 200\ngen int id = _n\ngen double u = 0.8 * rnormal()\nexpand 5\nbysort id: gen int t = _n\ngen double x1 = rnormal()\ngen double x2 = runiform() < 0.4\ngen byte y = runiform() < invlogit(-0.3 + 0.6 * x1 - 0.4 * x2 + u)\nmelogit y x1 x2 || id:, intpoints(64)\ngen double bx2 = _b[x2]\ngen double sex2 = _se[x2]",
                "bx2 sex2",
            ),
            (
                "clear\nset seed 5012\nset obs 150\ngen int id = _n\ngen double u = 1.5 * rnormal()\nexpand 4\nbysort id: gen int t = _n\ngen double x1 = rnormal()\ngen double x2 = runiform() < 0.4\ngen byte y = runiform() < invlogit(2.5 + 0.8 * x1 - 0.5 * x2 + u)\nxtset id t\nxtlogit y x1 x2, re intmethod(aghermite)\ngen double bx1 = _b[x1]\ngen double sex1 = _se[x1]\ngen double bx2 = _b[x2]\ngen double sex2 = _se[x2]",
                "bx1 sex1 bx2 sex2",
            ),
            (
                "clear\nset seed 99\nset obs 600\ngen int id = _n\ngen double u = 2 * rnormal()\nexpand 5\nbysort id: gen int t = _n\ngen double x1 = rnormal()\ngen double x2 = runiform() < 0.4\ngen byte y = runiform() < normal(-0.3 + 0.6 * x1 - 0.4 * x2 + u)\ngen double w = 5000 * (1 + (mod(id, 3) == 0))\nxtset id t\nxtlogit y x1 x2 [iw=w], re\ngen double bx1 = _b[x1]\ngen double sex1 = _se[x1]\ngen double sigu = e(sigma_u)",
                "bx1 sex1 sigu",
            ),
            (
                "clear\nset seed 99\nset obs 600\ngen int id = _n\ngen double u = 2 * rnormal()\nexpand 5\nbysort id: gen int t = _n\ngen double x1 = rnormal()\ngen double x2 = runiform() < 0.4\ngen byte y = runiform() < normal(-0.3 + 0.6 * x1 - 0.4 * x2 + u)\ngen double w = 5000 * (1 + (mod(id, 3) == 0))\nxtset id t\nxtprobit y x1 x2 [iw=w], re\ngen double bx1 = _b[x1]\ngen double sex1 = _se[x1]\ngen double sigu = e(sigma_u)",
                "bx1 sex1 sigu",
            ),
        ],
    );
    let case = DiffCase::workflow("heavy_m2_xt_binary_high_sigma", script)
        .require_scalars(strings(&[
            "e(N)",
            "e(ll)",
            "e(rank)",
            "e(converged)",
            "e(cmd)",
        ]))
        .optional_scalars(strings(&["e(N_g)", "e(chi2)", "e(sigma_u)"]))
        .require_sample(true)
        .compare_dataset(true)
        .tolerances(1e-3, 1e-2);
    run_bundle(&case);
}

/// What `e()` holds beside the coefficients: the numbers of estimated coefficients, covariances and
/// autocorrelations. Panel 2 and panel 5 have no period in common in `y2`.
#[test]
fn xtpcse_counts_of_estimates() {
    let script = r#"
clear all
set seed 3
set obs 60
gen int id = ceil(_n / 10)
gen int yr = mod(_n - 1, 10)
gen double x = rnormal()
gen double z = rnormal() + .3 * x
gen double x2 = x / 2
gen int g = mod(id, 3)
gen double y = x + rnormal() * (1 + mod(id, 3))
gen double y2 = y
replace y2 = . if id == 2 & yr < 6
replace y2 = . if id == 5 & yr > 5
xtset id yr
xtpcse y x z
* @OBSERVE
xtpcse y x x2 z, hetonly
* @OBSERVE
xtpcse y x z, independent noconstant
* @OBSERVE
xtpcse y x i.g, corr(ar1) hetonly
* @OBSERVE
xtpcse y x z, corr(psar1)
* @OBSERVE
xtpcse y2 x z, pairwise
* @OBSERVE
"#;
    let case = DiffCase::workflow("xtpcse_counts_of_estimates", script)
        .require_scalars(strings(&[
            "e(N)", "e(n_cf)", "e(n_cv)", "e(n_cr)", "e(rank)",
        ]))
        .require_matrices(strings(&["e(b)", "e(V)", "e(Sigma)"]))
        .tolerances(1e-10, 1e-8);
    run_bundle(&case);
}

/// More panels than a matrix has rows: without correlated panels the fit works and leaves out the
/// matrices that would have a row or column per panel.
#[test]
fn xtpcse_with_more_panels_than_rows_of_a_matrix() {
    let script = r#"
clear all
set seed 5
set obs 33003
gen long id = ceil(_n / 3)
gen int yr = mod(_n, 3)
gen double x = rnormal()
gen double y = x + rnormal() * (1 + mod(id, 3))
xtset id yr
capture xtpcse y x
scalar correlated = _rc
capture xtpcse y x, pairwise
scalar pairwise = _rc
xtpcse y x, independent
local m : e(matrices)
scalar has_sigma = `: list posof "Sigma" in m' > 0
* @OBSERVE
xtpcse y x, hetonly corr(ar1)
local m : e(matrices)
scalar has_sigma = `: list posof "Sigma" in m' > 0
scalar has_rho = `: list posof "rhomat" in m' > 0
* @OBSERVE
xtpcse y x, hetonly corr(psar1)
local m : e(matrices)
scalar has_sigma = `: list posof "Sigma" in m' > 0
scalar has_rho = `: list posof "rhomat" in m' > 0
* @OBSERVE
xtpcse y x in 1/33000, hetonly
local m : e(matrices)
scalar has_sigma = `: list posof "Sigma" in m' > 0
* @OBSERVE
"#;
    let case = DiffCase::workflow("xtpcse_with_more_panels_than_rows_of_a_matrix", script)
        .require_scalars(strings(&[
            "e(N)",
            "e(N_g)",
            "e(n_cf)",
            "e(n_cv)",
            "e(n_cr)",
            "scalar(correlated)",
            "scalar(pairwise)",
            "scalar(has_sigma)",
        ]))
        .optional_scalars(strings(&["scalar(has_rho)"]))
        .require_matrices(strings(&["e(b)", "e(V)"]))
        .tolerances(1e-10, 1e-8);
    run_bundle(&case);
}
