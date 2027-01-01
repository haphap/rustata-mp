//! Clean-room native Rust implementation of Stata's `fracreg` (fractional response regression:
//! Papke & Wooldridge 1996 quasi-maximum likelihood for bounded outcomes `y in [0, 1]`).
//!
//! Supports:
//! - `fracreg logit depvar [indepvars] [if] [in] [weight] [, options]`
//! - `fracreg probit depvar [indepvars] [if] [in] [weight] [, het(varlist [, offset(varname)]) options]`
//! - `vce(robust)` (default) and `vce(cluster clustvar)` (with `e(V_modelbased)` stored alongside `e(V)`),
//!   rejecting `vce(oim)` / standalone `robust` / `cluster()` with `r(198)` to match Stata 19.5
//! - `[fweight]`, `[pweight]`, `[iweight]` (`[aweight]` rejected with `r(101)`)
//! - `noconstant`, `offset(varname)`, `het(varlist [, offset(varname)])`, `or`, `level(#)`, `iterate(#)`
//! - factor variables, time-series operators, `by:` prefix, and replay (`fracreg [, or ...]`)
//! - exact Bernoulli quasi-log-likelihood, analytical gradient & Hessian (`lf2`), `e(ll_0)`, `e(r2_p)`,
//!   and standardized optimization (`DesignScale`) for numerical robustness under extreme covariate scales.

use std::collections::BTreeMap;
use std::ops::Range;

use rustata_mata::vmath;

use crate::commands::{extract_if_in, split_options};
use crate::dataset::ts_ops::{materialize_ts_columns, with_ts_columns};
use crate::estimation::count_rows::Column;
use crate::estimation::design_rows::DesignRows;
use crate::estimation::factor::{
    FittedComponent, expand_design_matrix, expand_plain_wildcards, parse_factor_varlist,
};
use crate::estimation::heavy_math::{
    DesignScale, combine_designs, inv_mills, ln_norm_cdf, maximize_damped, norm_cdf,
    resolve_single_var, weighted_ols,
};
use crate::estimation::ml_common::{
    MlDerivs, MlProblem, Technique, VceSpec, abbrev, chi2_tail, cluster_groups, effective_n, embed,
    gather_x, invert_sym, is_ignorable_ml_option, kept_values, maximize_as_ml, parse_iterate,
    parse_vce, put, put_macros, put_weight_macros, screen_collinear, sym_invsym_pivoted,
    symmetrize, wald_invsym,
};
use crate::estimation::normal_rows::mills;
use crate::estimation::ordered_products::{Cells, FEW_COLS, Products, Table};
use crate::estimation::result::{
    DEFAULT_CONFIDENCE_LEVEL, DisplayOptions, EstimationResult, PredictionLink,
    abbreviated_display_option, is_level_option, parse_level_option,
};
use crate::estimation::row_blocks::{
    Block, ROWS, add_up, in_row_order, index_of, multiply_all, no_derivs, rows_before, sum_in_order,
};
use crate::estimation::sample::{
    SampleRoleSpec, WeightKind, build_estimation_sample, extract_weight_clause_with_default,
};
use crate::estimation::selection_multi::MlTolerances;
use crate::runtime::ado_loader::{OptionToken, split_option_tokens};
use crate::session::{MatrixCell, SessionError, StataMatrix, StataMissing, StataSession};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FracregModel {
    Logit,
    Probit,
    HetProbit,
}

impl FracregModel {
    fn estimator_name(self) -> &'static str {
        match self {
            Self::Logit => "logit",
            Self::Probit => "probit",
            Self::HetProbit => "hetprobit",
        }
    }

    fn title(self) -> &'static str {
        match self {
            Self::Logit => "Fractional logistic regression",
            Self::Probit => "Fractional probit regression",
            Self::HetProbit => "Fractional heteroskedastic probit regression",
        }
    }

    fn prediction_link(self) -> PredictionLink {
        match self {
            Self::Logit => PredictionLink::Logistic,
            Self::Probit | Self::HetProbit => PredictionLink::Probit,
        }
    }
}

/// Overflow-free Bernoulli logistic quasi-log-likelihood, score `dl/d(eta)`, and negative
/// curvature `-d^2l/d(eta)^2` for `y in [0, 1]`.
#[inline]
pub(crate) fn frac_logit_obs(y: f64, eta: f64) -> (f64, f64, f64) {
    let (ll, p) = if eta >= 0.0 {
        let e = (-eta).exp();
        let ll = (y - 1.0) * eta - e.ln_1p();
        let p = 1.0 / (1.0 + e);
        (ll, p)
    } else {
        let e = eta.exp();
        let ll = y * eta - e.ln_1p();
        let p = e / (1.0 + e);
        (ll, p)
    };
    let s = y - p;
    let h = p * (1.0 - p);
    (ll, s, h)
}

/// Overflow-free Bernoulli probit quasi-log-likelihood, score `dl/d(v)`, and negative
/// curvature `-d^2l/d(v)^2` for `y in [0, 1]`, guarding exact `y == 0` / `y == 1` endpoints.
#[inline]
pub(crate) fn frac_probit_obs(y: f64, v: f64) -> (f64, f64, f64) {
    let mut ll = 0.0;
    let mut s = 0.0;
    let mut h = 0.0;
    if y > 0.0 {
        ll += y * ln_norm_cdf(v);
        let r1 = inv_mills(v);
        s += y * r1;
        h += y * r1 * (v + r1);
    }
    if y < 1.0 {
        let om = 1.0 - y;
        ll += om * ln_norm_cdf(-v);
        let r0 = inv_mills(-v);
        s -= om * r0;
        h += om * r0 * (-v + r0);
    }
    (ll, s, h)
}

/// [`frac_logit_obs`] of up to [`ROWS`] outcomes: the log likelihoods, and the scores and curvatures if
/// there is space for them.
fn frac_logits(y: &[f64], eta: &[f64], out: &mut [Column]) {
    let n = y.len();
    let eta = &eta[..n];
    let mut exp = [0.0; ROWS];
    let exp = &mut exp[..n];
    exp.iter_mut().zip(eta).for_each(|(e, v)| *e = -v.abs());
    vmath::exp(exp);
    let mut ln = [0.0; ROWS];
    let ln = &mut ln[..n];
    ln.copy_from_slice(exp);
    vmath::ln_1p(ln);
    for k in 0..n {
        let share = if eta[k] >= 0.0 { y[k] - 1.0 } else { y[k] };
        out[0][k] = share * eta[k] - ln[k];
    }
    if let [_, s, h] = out {
        for k in 0..n {
            let p = if eta[k] >= 0.0 { 1.0 } else { exp[k] } / (1.0 + exp[k]);
            s[k] = y[k] - p;
            h[k] = p * (1.0 - p);
        }
    }
}

/// [`frac_probit_obs`] of up to [`ROWS`] outcomes, as [`frac_logits`].
fn frac_probits(y: &[f64], v: &[f64], out: &mut [Column]) {
    let n = y.len();
    let v = &v[..n];
    out.iter_mut().for_each(|out| out[..n].fill(0.0));
    // The part with `y`, then the one with `1 - y`.
    for rest in [false, true] {
        let (mut rows, mut z, mut found) = ([0; ROWS], [0.0; ROWS], 0);
        for (k, (&y, &v)) in y.iter().zip(v).enumerate() {
            (rows[found], z[found]) = (k, if rest { -v } else { v });
            found += usize::from(if rest { y < 1.0 } else { y > 0.0 });
        }
        let mut parts = [[0.0; ROWS]; 3];
        mills(&z[..found], &mut parts[..out.len()]);
        for (j, &k) in rows[..found].iter().enumerate() {
            let share = if rest { 1.0 - y[k] } else { y[k] };
            out[0][k] += share * parts[0][j];
            if let [_, s, h] = &mut *out {
                let lam = parts[1][j];
                s[k] += if rest { -(share * lam) } else { share * lam };
                h[k] += share * lam * (z[j] + lam);
            }
        }
    }
}

/// [`frac_logits`] or [`frac_probits`].
fn frac_rows(is_logit: bool, y: &[f64], v: &[f64], out: &mut [Column]) {
    let one = if is_logit {
        frac_logits(y, v, out);
        frac_logit_obs
    } else {
        frac_probits(y, v, out);
        frac_probit_obs
    };
    for (k, (&y, &v)) in y.iter().zip(v).enumerate() {
        if !v.is_finite() {
            let (ll, s, h) = one(y, v);
            out.iter_mut()
                .zip([ll, s, h])
                .for_each(|(out, v)| out[k] = v);
        }
    }
}

/// Single-equation fractional response ML problem (`logit` or homoskedastic `probit`).
struct FracregSingleMl<'a> {
    is_logit: bool,
    x: &'a [f64],
    y: &'a [f64],
    w: &'a [f64],
    off: &'a [f64],
    n: usize,
    px: usize,
    threads: usize,
}

impl FracregSingleMl<'_> {
    /// The log likelihood of the `rows`, and in a block of three columns the score and the curvature
    /// by the index; and how many rows come before the first one without them.
    fn rows<const K: usize>(&self, b: &[f64], rows: Range<usize>, terms: &mut Block<K>) -> usize {
        let x = DesignRows::all(self.x, self.n, self.px);
        let eta = index_of(&x, b, self.off, &rows);
        frac_rows(self.is_logit, &self.y[rows.clone()], &eta, terms);
        rows_before(rows.len(), |k| {
            terms
                .iter()
                .fold(eta[k].is_finite(), |all, v| all & v[k].is_finite())
        })
    }

    fn scores(&self, b: &[f64]) -> Vec<f64> {
        let p = self.px;
        let mut sc = Vec::with_capacity(self.n * p);
        // Rows without a likelihood have scores all the same.
        let compute = |own: Range<usize>, terms: &mut Block<3>| {
            self.rows(b, own.clone(), terms);
            own.len()
        };
        in_row_order(self.n, self.threads, compute, |own, [_, s, _]| {
            for (i, s) in own.zip(s) {
                sc.extend(self.x[i * p..(i + 1) * p].iter().map(|x| s * x));
            }
        });
        sc
    }
}

impl MlProblem for FracregSingleMl<'_> {
    fn dim(&self) -> usize {
        self.px
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        sum_in_order(self.n, self.threads, |rows, terms| {
            let good = self.rows(b, rows.clone(), terms);
            multiply_all(terms, &self.w[rows]);
            good
        })
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        self.derivatives(b, true)
    }
}

impl FracregSingleMl<'_> {
    /// With [`FEW_COLS`] columns or more the Hessian is 0 without `with_hessian`.
    fn derivatives(&self, b: &[f64], with_hessian: bool) -> MlDerivs {
        let p = self.px;
        let mut ll = 0.0;
        let mut grad = vec![0.0; p];
        let mut neg_h = vec![0.0; p * p];
        // With many columns the Hessian is computed from the factors of its rows at the end.
        let few = p < FEW_COLS;
        let mut factors = Vec::with_capacity(if few { 0 } else { self.n });
        let compute = |rows: Range<usize>, terms: &mut Block<3>| {
            let good = self.rows(b, rows.clone(), terms);
            multiply_all(terms, &self.w[rows]);
            good
        };
        let all = in_row_order(self.n, self.threads, compute, |rows, terms| {
            let [li, ws, wh] = terms.each_ref().map(|v| &v[..rows.len()]);
            add_up(&mut ll, li);
            if !few {
                factors.extend_from_slice(wh);
            }
            for (i, (ws, wh)) in rows.zip(ws.iter().zip(wh)) {
                let xrow = &self.x[i * p..(i + 1) * p];
                for j in 0..p {
                    let xj = xrow[j];
                    grad[j] += ws * xj;
                    if few {
                        let whxj = wh * xj;
                        for k in 0..=j {
                            neg_h[j * p + k] += whxj * xrow[k];
                        }
                    }
                }
            }
        });
        if !all {
            return no_derivs(p);
        }
        if !few && with_hessian {
            let x = Table::rows(self.x, p);
            let products = Products {
                rows: self.n,
                x,
                f: |i: usize| factors[i],
                y: x,
                cells: Cells::Lower,
            };
            products.add_to(&mut neg_h, p, self.threads);
        }
        for j in 0..p {
            for k in 0..j {
                neg_h[k * p + j] = neg_h[j * p + k];
            }
        }
        MlDerivs { ll, grad, neg_h }
    }
}

/// Two-equation fractional heteroskedastic probit ML problem:
/// `E[y | x, z] = Phi((x'beta + off_x) / exp(z'gamma + off_z))`.
struct FracregHetProbitMl<'a> {
    x: &'a [f64],
    z: &'a [f64],
    y: &'a [f64],
    w: &'a [f64],
    off_x: &'a [f64],
    off_z: &'a [f64],
    n: usize,
    px: usize,
    pz: usize,
    threads: usize,
}

impl FracregHetProbitMl<'_> {
    /// The log likelihood of the `rows`, and in a block of six columns its derivatives by the two
    /// indexes, then the second ones, times -1, by the first, by both and by the second one; and how
    /// many rows come before the first one without them.
    fn rows<const K: usize>(&self, b: &[f64], rows: Range<usize>, terms: &mut Block<K>) -> usize {
        let n = rows.len();
        let x = DesignRows::all(self.x, self.n, self.px);
        let z = DesignRows::all(self.z, self.n, self.pz);
        let eta = index_of(&x, b, self.off_x, &rows);
        let zeta = index_of(&z, &b[self.px..], self.off_z, &rows);
        let mut inv_sig = zeta;
        inv_sig[..n].iter_mut().for_each(|v| *v = -*v);
        vmath::exp(&mut inv_sig[..n]);
        let v: Column = std::array::from_fn(|k| eta[k] * inv_sig[k]);
        let mut parts = [[0.0; ROWS]; 3];
        let parts = &mut parts[..if K > 1 { 3 } else { 1 }];
        frac_rows(false, &self.y[rows], &v, parts);
        terms[0] = parts[0];
        if let ([_, d_eta, d_zeta, h_ee, h_ez, h_zz], [_, s, h]) = (&mut terms[..], &*parts) {
            for k in 0..n {
                let (sv, hv, v, inv_sig) = (s[k], h[k], v[k], inv_sig[k]);
                d_eta[k] = sv * inv_sig;
                d_zeta[k] = -sv * v;
                h_ee[k] = hv * inv_sig * inv_sig;
                h_ez[k] = (sv - hv * v) * inv_sig;
                h_zz[k] = hv * v * v - sv * v;
            }
        }
        // `v` is no number either if one of the indexes is none.
        rows_before(n, |k| {
            let known = v[k].is_finite() & (zeta[k].abs() <= 30.0);
            parts.iter().fold(known, |all, v| all & v[k].is_finite())
        })
    }

    fn scores(&self, b: &[f64]) -> Vec<f64> {
        let (px, pz) = (self.px, self.pz);
        let mut sc = Vec::with_capacity(self.n * (px + pz));
        // Rows without a likelihood have scores all the same.
        let compute = |own: Range<usize>, terms: &mut Block<6>| {
            self.rows(b, own.clone(), terms);
            own.len()
        };
        in_row_order(self.n, self.threads, compute, |own, terms| {
            for (k, i) in own.enumerate() {
                let (d_eta, d_zeta) = (terms[1][k], terms[2][k]);
                sc.extend(self.x[i * px..(i + 1) * px].iter().map(|x| d_eta * x));
                sc.extend(self.z[i * pz..(i + 1) * pz].iter().map(|z| d_zeta * z));
            }
        });
        sc
    }
}

impl MlProblem for FracregHetProbitMl<'_> {
    fn dim(&self) -> usize {
        self.px + self.pz
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        sum_in_order(self.n, self.threads, |rows, terms| {
            let good = self.rows(b, rows.clone(), terms);
            multiply_all(terms, &self.w[rows]);
            good
        })
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        self.derivatives(b, true)
    }
}

impl FracregHetProbitMl<'_> {
    /// With [`FEW_COLS`] columns or more the Hessian is 0 without `with_hessian`.
    fn derivatives(&self, b: &[f64], with_hessian: bool) -> MlDerivs {
        let p = self.px + self.pz;
        let mut ll = 0.0;
        let mut grad = vec![0.0; p];
        let mut neg_h = vec![0.0; p * p];
        // With many columns the Hessian is computed from the factors of its rows at the end.
        let few = p < FEW_COLS;
        let mut factors = Vec::with_capacity(if few { 0 } else { 3 * self.n });
        let compute = |rows: Range<usize>, terms: &mut Block<6>| {
            let good = self.rows(b, rows.clone(), terms);
            multiply_all(terms, &self.w[rows]);
            good
        };
        let all = in_row_order(self.n, self.threads, compute, |rows, terms| {
            add_up(&mut ll, &terms[0][..rows.len()]);
            for (row, i) in rows.enumerate() {
                let xrow = &self.x[i * self.px..(i + 1) * self.px];
                let zrow = &self.z[i * self.pz..(i + 1) * self.pz];
                let [_, w_de, w_dz, w_ee, w_ez, w_zz] = terms.each_ref().map(|v| v[row]);
                if !few {
                    factors.extend([w_ee, w_ez, w_zz]);
                }
                for j in 0..self.px {
                    let xj = xrow[j];
                    grad[j] += w_de * xj;
                    if few {
                        let wee_xj = w_ee * xj;
                        for k in 0..=j {
                            neg_h[j * p + k] += wee_xj * xrow[k];
                        }
                    }
                }
                for j in 0..self.pz {
                    let zj = zrow[j];
                    let r = self.px + j;
                    grad[r] += w_dz * zj;
                    if few {
                        let wez_zj = w_ez * zj;
                        for k in 0..self.px {
                            neg_h[r * p + k] += wez_zj * xrow[k];
                        }
                        let wzz_zj = w_zz * zj;
                        for k in 0..=j {
                            neg_h[r * p + (self.px + k)] += wzz_zj * zrow[k];
                        }
                    }
                }
            }
        });
        if !all {
            return no_derivs(p);
        }
        if !few && with_hessian {
            let (x, z) = (Table::rows(self.x, self.px), Table::rows(self.z, self.pz));
            // The rows of `z` begin at row `px`; without `z` there are none.
            let (zx, zz) = (self.px * p, (self.px * p + self.px).min(p * p));
            for (k, (left, right, cells, at)) in [
                (x, x, Cells::Lower, 0),
                (z, x, Cells::All, zx),
                (z, z, Cells::Lower, zz),
            ]
            .into_iter()
            .enumerate()
            {
                let products = Products {
                    rows: self.n,
                    x: left,
                    f: |i: usize| factors[3 * i + k],
                    y: right,
                    cells,
                };
                products.add_to(&mut neg_h[at..], p, self.threads);
            }
        }
        for r in 0..p {
            for c in 0..r {
                neg_h[c * p + r] = neg_h[r * p + c];
            }
        }
        MlDerivs { ll, grad, neg_h }
    }
}

struct ParsedHetClause {
    rhs_raw: String,
    offset_var: Option<String>,
}

fn parse_het_clause(session: &StataSession, raw: &str) -> Result<ParsedHetClause, SessionError> {
    let (main_raw, opts_raw) = split_options(raw);
    let rhs = main_raw.trim();
    if rhs.is_empty() {
        return Err(SessionError::runtime(
            198,
            "het() requires at least one variable",
        ));
    }
    let mut offset_var: Option<String> = None;
    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "offset", 3) {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("offset() requires a variable"))?;
            offset_var = Some(resolve_single_var(session, v));
        } else {
            return Err(SessionError::runtime(
                198,
                format!("option {name} not allowed in het()"),
            ));
        }
    }
    Ok(ParsedHetClause {
        rhs_raw: rhs.to_string(),
        offset_var,
    })
}

/// Unscale a joint `(px + pz) x (px + pz)` covariance matrix where the leading `px` parameters
/// were standardized with `x_scale` and the trailing `pz` parameters (no constant) were
/// RMS-scaled with `z_scale`.
fn unscale_joint_vce(
    x_scale: &DesignScale,
    z_scale: &DesignScale,
    v_std: &[f64],
    p_total: usize,
) -> Vec<f64> {
    let mut v = x_scale.unscale_vce(v_std, p_total);
    let px = x_scale.px;
    for j in 0..z_scale.px {
        let inv_s = 1.0 / z_scale.scale[j];
        let idx = px + j;
        for c in 0..p_total {
            v[idx * p_total + c] *= inv_s;
        }
        for r in 0..p_total {
            v[r * p_total + idx] *= inv_s;
        }
    }
    v
}

/// Condition-number-safe sandwich variance `c * sum_g (B u_g)(B u_g)'` (or `c * sum_i c_i
/// (B s_i)(B s_i)'` without clusters). Mathematically identical to `c * B * meat * B'`, but
/// multiplies by `B` before squaring so ill-conditioned boundary separation (e.g., an all-zero
/// outcome group where `B ~ 1e10` and `s_i ~ 1e-11`) never suffers catastrophic cancellation or
/// produces negative diagonal variances.
#[allow(clippy::too_many_arguments)]
fn sandwich_outer(
    bread: &[f64],
    p: usize,
    scores: &[f64],
    w: &[f64],
    weight_kind: Option<WeightKind>,
    clusters: Option<(&[usize], usize)>,
    n_eff: f64,
    threads: usize,
) -> Vec<f64> {
    let mut sums = Vec::new();
    // The scores to transform, with a factor for each of them.
    let (scores, factors, factor) = match clusters {
        Some((ids, g)) => {
            sums.resize(g * p, 0.0);
            for ((&id, &w), scores) in ids.iter().zip(w).zip(scores.chunks_exact(p)) {
                let sums = sums[id * p..][..p].iter_mut();
                sums.zip(scores).for_each(|(sum, s)| *sum += w * s);
            }
            let gf = g as f64;
            let factor = if g <= 1 { 0.0 } else { gf / (gf - 1.0) };
            (&sums[..], vec![1.0; g], factor)
        }
        None => {
            let fw = weight_kind == Some(WeightKind::Frequency);
            let square = |w: &f64| if fw { *w } else { w * w };
            let factor = if n_eff > 1.0 {
                n_eff / (n_eff - 1.0)
            } else {
                0.0
            };
            (scores, w.iter().map(square).collect(), factor)
        }
    };
    let mut v = vec![0.0; p * p];
    let bread = Table::transposed(bread, p, p);
    let mut transformed = Vec::new();
    // So many rows that their transformed scores stay in the cache.
    for (scores, factors) in scores.chunks(512 * p).zip(factors.chunks(512)) {
        let rows = factors.len();
        transformed.clear();
        transformed.resize(rows * p, 0.0);
        let products = Products {
            rows: p,
            x: Table::transposed(scores, rows, p),
            f: |_| 1.0,
            y: bread,
            cells: Cells::All,
        };
        products.add_to(&mut transformed, p, threads);
        let transformed = Table::rows(&transformed, p);
        let products = Products {
            rows,
            x: transformed,
            f: |i: usize| factors[i],
            y: transformed,
            cells: Cells::Upper,
        };
        products.add_to(&mut v, p, threads);
    }
    for a in 0..p {
        for c in a..p {
            let val = v[a * p + c] * factor;
            v[a * p + c] = val;
            v[c * p + a] = val;
        }
    }
    symmetrize(&mut v, p);
    v
}

fn cell_from_f64(v: f64) -> MatrixCell {
    if v.is_finite() {
        MatrixCell::Finite(v)
    } else {
        MatrixCell::Missing(StataMissing::Dot)
    }
}

fn stata_matrix_with_stripes(stripes: &[(String, String)], values: &[f64]) -> StataMatrix {
    let k = stripes.len();
    StataMatrix {
        rows: k,
        cols: k,
        row_stripes: stripes.to_vec(),
        col_stripes: stripes.to_vec(),
        values: values.iter().map(|&v| cell_from_f64(v)).collect(),
        notes: Default::default(),
    }
}

fn row_matrix_with_stripes(stripes: &[(String, String)], values: &[f64]) -> StataMatrix {
    StataMatrix {
        rows: 1,
        cols: stripes.len(),
        row_stripes: vec![(String::new(), "r1".to_string())],
        col_stripes: stripes.to_vec(),
        values: values.iter().map(|&v| cell_from_f64(v)).collect(),
        notes: Default::default(),
    }
}

/// Execute `fracreg <logit|probit> depvar [indepvars] [if] [in] [weight] [, options]`.
pub fn exec_fracreg(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| exec_fracreg_inner(session, rest))
}

fn exec_fracreg_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut include_constant = true;
    let mut offset_var: Option<String> = None;
    let mut het_raw: Option<String> = None;
    let mut vce_opt: Option<VceSpec> = None;
    let mut technique = Technique::default();
    let mut max_iter = 300usize;
    let mut explicit_iterate = false;
    let mut level = DEFAULT_CONFIDENCE_LEVEL;
    let mut display = DisplayOptions::default();

    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "noconstant", 3) && arg.is_none() {
            include_constant = false;
        } else if abbrev(&lower, "offset", 3) {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("offset() requires a variable"))?;
            offset_var = Some(resolve_single_var(session, v));
        } else if lower == "het" {
            het_raw = Some(arg.unwrap_or_default());
        } else if lower == "or" && arg.is_none() {
            display.eform = true;
        } else if lower == "vce" {
            if vce_opt.is_some() {
                return Err(SessionError::syntax(
                    "multiple vce specifications not allowed",
                ));
            }
            let parsed = parse_vce(arg.as_deref().unwrap_or(""))?;
            match &parsed {
                VceSpec::Robust | VceSpec::Cluster(_) => vce_opt = Some(parsed),
                other => {
                    return Err(SessionError::runtime(
                        198,
                        format!(
                            "vcetype {} not allowed; default vcetype for fracreg is robust",
                            other.stata_name()
                        ),
                    ));
                }
            }
        } else if abbrev(&lower, "robust", 1) && arg.is_none() {
            return Err(SessionError::runtime(198, "option robust not allowed"));
        } else if abbrev(&lower, "cluster", 2) {
            return Err(SessionError::runtime(198, "option cluster() not allowed"));
        } else if abbrev(&lower, "iterate", 4) {
            max_iter = parse_iterate(arg.as_deref())?;
            explicit_iterate = true;
        } else if is_level_option(&lower) {
            level = parse_level_option(arg.as_deref())?;
        } else if let Some(dopt) = abbreviated_display_option(&lower) {
            display.set(dopt);
        } else if abbrev(&lower, "constraints", 1) {
            return Err(SessionError::not_implemented("fracreg with constraints()"));
        } else if lower == "nocoef" {
            return Err(SessionError::not_implemented("fracreg with nocoef"));
        } else if abbrev(&lower, "technique", 4) {
            technique.set(arg.as_deref())?;
        } else if is_ignorable_ml_option(&lower)
            || abbrev(&lower, "nolog", 4)
            || abbrev(&lower, "difficult", 4)
            || abbrev(&lower, "showtolerance", 7)
            || abbrev(&lower, "nonrtolerance", 7)
            || abbrev(&lower, "allbaselevels", 7)
            || abbrev(&lower, "baselevels", 4)
            || abbrev(&lower, "noemptycells", 7)
            || abbrev(&lower, "nocnsreport", 6)
            || lower == "fvlabel"
            || lower == "collinear"
            || lower == "from"
        {
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    let tolerances = MlTolerances::from_command(rest)?;

    // Replay: `fracreg [, or level(#) ...]`
    if main_raw.trim().is_empty() {
        let Some(est) = session.active_estimation().cloned() else {
            return Err(SessionError::runtime(301, "last estimates not found"));
        };
        if est.cmd != "fracreg" {
            return Err(SessionError::runtime(301, "last estimates not found"));
        }
        return est.publish_owned_with_display(session, level, display);
    }

    // First token must be exact `logit` or `probit` (verified black-box Stata 19.5).
    let main_trim = main_raw.trim();
    let (model_tok, after_model) = match main_trim.find(char::is_whitespace) {
        Some(idx) => (&main_trim[..idx], main_trim[idx..].trim()),
        None => (main_trim, ""),
    };
    let het_nonempty = het_raw.as_deref().is_some_and(|raw| !raw.trim().is_empty());
    let model = match model_tok {
        "logit" => {
            if het_raw.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option het() only valid with probit",
                ));
            }
            FracregModel::Logit
        }
        "probit" => {
            if display.eform {
                return Err(SessionError::runtime(198, "option or not allowed"));
            }
            if het_nonempty {
                FracregModel::HetProbit
            } else {
                FracregModel::Probit
            }
        }
        other => {
            return Err(SessionError::runtime(
                198,
                format!("{other} not a valid estimator"),
            ));
        }
    };

    let het_spec = if het_nonempty {
        Some(parse_het_clause(
            session,
            het_raw.as_deref().expect("nonempty"),
        )?)
    } else {
        None
    };

    let (body, weight) = extract_weight_clause_with_default(after_model, WeightKind::Frequency)?;
    if weight
        .as_ref()
        .is_some_and(|w| w.kind == WeightKind::Analytic)
    {
        return Err(SessionError::runtime(101, "aweights not allowed"));
    }
    let vce = vce_opt.unwrap_or(VceSpec::Robust);

    let (varlist_raw, if_expr, in_range) = extract_if_in(&body)?;
    let varlist = varlist_raw.trim();
    if varlist.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let (dep_raw, rhs_raw) = match varlist.split_once(char::is_whitespace) {
        Some((d, r)) => (d, r.trim()),
        None => (varlist, ""),
    };
    let depvar = resolve_single_var(session, dep_raw);
    let rhs_exp_str = expand_plain_wildcards(session.dataset(), rhs_raw)?;
    let parsed_x = parse_factor_varlist(&rhs_exp_str)?;

    let parsed_z = match &het_spec {
        Some(hs) => {
            let z_exp_str = expand_plain_wildcards(session.dataset(), &hs.rhs_raw)?;
            Some(parse_factor_varlist(&z_exp_str)?)
        }
        None => None,
    };

    let mut required_vars = vec![depvar.clone()];
    required_vars.extend(parsed_x.referenced_variables());
    if let Some(ref pz) = parsed_z {
        required_vars.extend(pz.referenced_variables());
    }
    if let Some(ref ov) = offset_var {
        required_vars.push(ov.clone());
    }
    if let Some(ref hs) = het_spec
        && let Some(ref ov2) = hs.offset_var
    {
        required_vars.push(ov2.clone());
    }
    let ts_terms: Vec<String> = required_vars
        .iter()
        .filter(|v| v.contains('.'))
        .cloned()
        .collect();
    if !ts_terms.is_empty() {
        materialize_ts_columns(session, &ts_terms)?;
    }
    let mut cluster_vars = Vec::new();
    if let VceSpec::Cluster(ref cv) = vce {
        let resolved_cv = resolve_single_var(session, cv);
        cluster_vars.push(resolved_cv);
    }
    let vce = match vce {
        VceSpec::Cluster(_) => VceSpec::Cluster(cluster_vars[0].clone()),
        other => other,
    };

    let roles = SampleRoleSpec {
        if_expr,
        in_range,
        required_numeric_vars: required_vars,
        required_any_type_vars: cluster_vars,
        weight: weight.clone(),
    };
    let sample = build_estimation_sample(session, &roles)?;
    let n = sample.n_kept();
    if n == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }

    let y = kept_values(session, &depvar, &sample)?;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for &yi in &y {
        if !(0.0..=1.0).contains(&yi) {
            return Err(SessionError::runtime(
                2000,
                "invalid outcome variable; values must lie in [0, 1]",
            ));
        }
        if yi < y_min {
            y_min = yi;
        }
        if yi > y_max {
            y_max = yi;
        }
    }
    if (y_max - y_min) <= 0.0 {
        return Err(SessionError::runtime(
            2000,
            format!("outcome variable {depvar} does not vary"),
        ));
    }

    let w: Vec<f64> = sample
        .weights()
        .map_or_else(|| vec![1.0; n], |ws| ws.to_vec());
    let w_kind = weight.as_ref().map(|ws| ws.kind);
    let all_rows: Vec<usize> = (0..n).collect();
    let n_eff = effective_n(&w, &all_rows, w_kind);

    let off_x = match &offset_var {
        Some(v) => kept_values(session, v, &sample)?,
        None => vec![0.0; n],
    };
    let off_z = match &het_spec {
        Some(hs) => match &hs.offset_var {
            Some(v) => kept_values(session, v, &sample)?,
            None => vec![0.0; n],
        },
        None => vec![0.0; n],
    };

    let mut x_exp = expand_design_matrix(
        session.dataset(),
        &sample,
        &parsed_x,
        &depvar,
        include_constant,
    )?;
    let kept_x = screen_collinear(&mut x_exp, &all_rows, &w, false);
    let px = kept_x.len();
    if px == 0 {
        return Err(SessionError::runtime(2000, "no estimable parameters"));
    }
    let x_orig = gather_x(&x_exp, &all_rows, &kept_x);
    let has_const = include_constant
        && kept_x.last().is_some_and(|&idx| {
            matches!(
                x_exp.spec.columns[idx].components.as_slice(),
                [FittedComponent::Constant]
            )
        });

    let clusters = match &vce {
        VceSpec::Cluster(cv) => Some(cluster_groups(session, cv, &sample, &all_rows)?),
        _ => None,
    };
    let cluster_arg = clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g));

    // Weighted mean of y for constant-only null log-pseudolikelihood and starting intercept.
    let w_sum: f64 = w.iter().copied().sum::<f64>().max(1e-30);
    let y_bar =
        (y.iter().zip(&w).map(|(&yi, &wi)| wi * yi).sum::<f64>() / w_sum).clamp(1e-12, 1.0 - 1e-12);
    let ll_0_const: f64 = y
        .iter()
        .zip(&w)
        .map(|(&yi, &wi)| {
            let mut li = 0.0;
            if yi > 0.0 {
                li += yi * y_bar.ln();
            }
            if yi < 1.0 {
                li += (1.0 - yi) * (1.0 - y_bar).ln();
            }
            wi * li
        })
        .sum();

    // Compute `e(mns)`: 1 x kx unweighted means of equation-1 columns (0 for omitted/base),
    // matching Stata 19.5's exact layout (non-constant columns reversed, `_cons` at end).
    let kx = x_exp.spec.n_cols();
    let n_f = n as f64;
    let mut mns_vals = vec![0.0; kx];
    for (c, slot) in mns_vals.iter_mut().enumerate().take(kx) {
        if x_exp.spec.columns[c].is_omitted {
            continue;
        }
        let col = &x_exp.full_columns[c];
        *slot = col.iter().copied().sum::<f64>() / n_f;
    }
    let rev_len = if has_const { kx.saturating_sub(1) } else { kx };
    mns_vals[..rev_len].reverse();

    let cancel = session.cancel_token().clone();
    let threads = session.processors();

    // Starting values on standardized X.
    let mut b0_x = vec![0.0; px];
    if has_const && px > 0 {
        b0_x[px - 1] = match model {
            FracregModel::Logit => (y_bar / (1.0 - y_bar)).ln(),
            FracregModel::Probit | FracregModel::HetProbit => {
                statrs::distribution::ContinuousCDF::inverse_cdf(
                    &statrs::distribution::Normal::new(0.0, 1.0).unwrap(),
                    y_bar,
                )
            }
        };
    }

    // Normalize extreme weights (`< 1e-4` or `> 1e4`) during Newton-Raphson optimization so
    // tiny `pweight`/`iweight` scales (e.g. `1e-9`) do not trip gradient tolerances at iter 0.
    let w_mean = w_sum / n_f;
    let w_scale = if w_mean > 0.0 && !(1e-4..=1e4).contains(&w_mean) {
        w_mean
    } else {
        1.0
    };
    let w_opt: Vec<f64> = if (w_scale - 1.0).abs() > 0.0 {
        w.iter().map(|&wi| wi / w_scale).collect()
    } else {
        w.clone()
    };

    match model {
        FracregModel::Logit | FracregModel::Probit => {
            let is_logit = model == FracregModel::Logit;
            let prob = FracregSingleMl {
                is_logit,
                x: &x_orig,
                y: &y,
                w: &w,
                off: &off_x,
                n,
                px,
                threads,
            };
            // Black-box Stata 19.5 (`iterate(0)`): the coefficients of `regress`, without the offset.
            let start = weighted_ols(&x_orig, &y, &w, n, px).unwrap_or(b0_x);
            let fit = maximize_as_ml(&prob, start, max_iter, &tolerances, &cancel)?;
            // In the user's units, so that a separated level far out keeps its variance. `invert_sym`
            // also separates calendar years, their squares and the constant.
            let bread = invert_sym(&fit.derivs.neg_h, px)
                .unwrap_or_else(|| sym_invsym_pivoted(&fit.derivs.neg_h, px).0);
            let scores = prob.scores(&fit.b);
            let v_act =
                sandwich_outer(&bread, px, &scores, &w, w_kind, cluster_arg, n_eff, threads);
            let (_, rank_act) = sym_invsym_pivoted(&v_act, px);

            let (b_full, v_full) = embed(&fit.b, &v_act, &kept_x, kx);
            let (_, v_mb_full) = embed(&fit.b, &bread, &kept_x, kx);

            let mut grad_full = vec![0.0; kx];
            for (ai, &ci) in kept_x.iter().enumerate() {
                grad_full[ci] = fit.derivs.grad[ai];
            }

            let design = x_exp.spec;
            let stripes: Vec<(String, String)> =
                design.columns.iter().map(|c| c.stripe.clone()).collect();
            let non_cons: Vec<usize> = kept_x
                .iter()
                .copied()
                .filter(|&c| {
                    !matches!(
                        design.columns[c].components.as_slice(),
                        [FittedComponent::Constant]
                    )
                })
                .collect();
            let (chi2, df_m, p_val) = if non_cons.is_empty() {
                (f64::NAN, f64::NAN, f64::NAN)
            } else {
                let (w_stat, w_df) = wald_invsym(&b_full, &v_full, kx, &non_cons);
                if w_df == 0 {
                    (f64::NAN, 0.0, f64::NAN)
                } else {
                    (w_stat, w_df as f64, chi2_tail(w_df as f64, w_stat))
                }
            };

            let ll = fit.derivs.ll;
            let r2_p = if ll_0_const.is_finite() && ll_0_const < 0.0 {
                1.0 - ll / ll_0_const
            } else {
                f64::NAN
            };

            let mut scalars = BTreeMap::new();
            put(&mut scalars, "N", n_eff);
            put(&mut scalars, "ll", ll);
            put(&mut scalars, "ll_0", ll_0_const);
            put(&mut scalars, "r2_p", r2_p);
            if !non_cons.is_empty() {
                put(&mut scalars, "df_m", df_m);
                put(&mut scalars, "chi2", chi2);
            }
            put(&mut scalars, "p", p_val);
            put(&mut scalars, "k", kx as f64);
            put(&mut scalars, "k_eq", 1.0);
            put(&mut scalars, "k_eq_model", 1.0);
            put(&mut scalars, "k_dv", 1.0);
            put(&mut scalars, "rank", rank_act as f64);
            put(&mut scalars, "ic", fit.iterations as f64);
            put(
                &mut scalars,
                "converged",
                if fit.converged { 1.0 } else { 0.0 },
            );
            put(
                &mut scalars,
                "rc",
                if fit.converged || explicit_iterate {
                    0.0
                } else {
                    430.0
                },
            );
            if let Some((_, g)) = clusters {
                put(&mut scalars, "N_clust", g as f64);
            }

            let mut macros = BTreeMap::new();
            put_macros(
                &mut macros,
                &[
                    ("cmd", "fracreg"),
                    ("cmdline", &format!("fracreg {}", rest.trim())),
                    ("depvar", &depvar),
                    ("estimator", model.estimator_name()),
                    ("title", model.title()),
                    ("predict", "fracreg_p"),
                    ("estat_cmd", "fracreg_estat"),
                    ("marginsnotok", "stdp scores"),
                    ("ml_method", "lf2"),
                    ("opt", "moptimize"),
                    ("which", "max"),
                    ("technique", technique.name()),
                    ("vce", vce.stata_name()),
                    ("vcetype", "Robust"),
                    ("properties", "b V"),
                ],
            );
            if !non_cons.is_empty() {
                macros.insert("chi2type".to_string(), "Wald".to_string());
            }
            if let VceSpec::Cluster(ref cv) = vce {
                macros.insert("clustvar".to_string(), cv.clone());
            }
            if let Some(ref ov) = offset_var {
                macros.insert("offset".to_string(), ov.clone());
            }
            put_weight_macros(&mut macros, weight.as_ref());

            let mut extra_matrices = BTreeMap::new();
            extra_matrices.insert(
                "V_modelbased".to_string(),
                stata_matrix_with_stripes(&stripes, &v_mb_full),
            );
            let grad_stripes: Vec<(String, String)> = (1..=grad_full.len())
                .map(|j| (String::new(), format!("c{j}")))
                .collect();
            extra_matrices.insert(
                "gradient".to_string(),
                row_matrix_with_stripes(&grad_stripes, &grad_full),
            );
            extra_matrices.insert(
                "mns".to_string(),
                row_matrix_with_stripes(
                    &stripes[..kx]
                        .iter()
                        .map(|(_, t)| (String::new(), t.clone()))
                        .collect::<Vec<_>>(),
                    &mns_vals,
                ),
            );

            let res = EstimationResult {
                cmd: "fracreg".to_string(),
                depvar,
                title: model.title().to_string(),
                stripes,
                b: b_full,
                v: v_full,
                scalars,
                macros,
                extra_matrices,
                esample: sample.kept_mask(),
                design,
                absorbed_fe: Vec::new(),
                absorbed_constant_shift: 0.0,
                prediction_link: model.prediction_link(),
                use_t_dist: false,
                areg_sample_signature: None,
                ml_model: None,
                anova_state: None,
            };
            res.publish_owned_with_display(session, level, display)?;
            if !fit.converged && !explicit_iterate {
                return Err(SessionError::runtime(430, "convergence not achieved"));
            }
            Ok(())
        }
        FracregModel::HetProbit => {
            let parsed_z = parsed_z.as_ref().expect("het_spec verified");
            let (x_scale, x_std) = DesignScale::fit(&x_orig, &w, n, px, has_const);
            let mut z_exp = expand_design_matrix(
                session.dataset(),
                &sample,
                parsed_z,
                "lnsigma",
                false, // Stata het() never includes a constant in lnsigma
            )?;
            // Scale is identified only up to a constant shift absorbed into `beta`, so `lnsigma`
            // drops any column collinear with an implicit constant (matching Stata 19.5).
            // Note: when both `offset(a)` and `het(..., offset(b))` are supplied simultaneously,
            // Rustata intentionally applies `(eta + a) / exp(zeta + b)` consistently across
            // estimation, `predict`, and `margins` (Stata 19.5 has an upstream macro collision
            // applying `b` to both during estimation and `a` to both during `predict`).
            let kept_z = screen_collinear(&mut z_exp, &all_rows, &w, true);
            let pz = kept_z.len();
            let z_orig = gather_x(&z_exp, &all_rows, &kept_z);
            let (z_scale, z_std) = DesignScale::fit(&z_orig, &w, n, pz, false);

            // Warm start from homoskedastic probit (matches Stata's Iteration 0 LL).
            let homo_prob = FracregSingleMl {
                is_logit: false,
                x: &x_std,
                y: &y,
                w: &w_opt,
                off: &off_x,
                n,
                px,
                threads,
            };
            let homo_fit = maximize_damped(&homo_prob, b0_x, max_iter, &cancel)?;
            let mut b0_joint = Vec::with_capacity(px + pz);
            b0_joint.extend_from_slice(&homo_fit.b);
            b0_joint.resize(px + pz, 0.0);

            let p_act = px + pz;
            let het_prob = FracregHetProbitMl {
                x: &x_std,
                z: &z_std,
                y: &y,
                w: &w_opt,
                off_x: &off_x,
                off_z: &off_z,
                n,
                px,
                pz,
                threads,
            };
            let fit = maximize_damped(&het_prob, b0_joint, max_iter, &cancel)?;

            // Null model for `e(ll_0)`: constant-only `y` (no offset1) + `lnsigma` (`z` + `offset2`).
            let ones_x = vec![1.0; n];
            let zeros_off = vec![0.0; n];
            let mut b0_null = vec![0.0; 1 + pz];
            b0_null[0] = statrs::distribution::ContinuousCDF::inverse_cdf(
                &statrs::distribution::Normal::new(0.0, 1.0).unwrap(),
                y_bar,
            );
            let null_prob = FracregHetProbitMl {
                x: &ones_x,
                z: &z_std,
                y: &y,
                w: &w_opt,
                off_x: &zeros_off,
                off_z: &off_z,
                n,
                px: 1,
                pz,
                threads,
            };
            let ll_0 = maximize_damped(&null_prob, b0_null, max_iter, &cancel)
                .map(|f| f.derivs.ll * w_scale)
                .unwrap_or(ll_0_const);

            let mut b_orig = x_scale.beta_to_orig(&fit.b[..px]);
            for j in 0..pz {
                b_orig.push(fit.b[px + j] / z_scale.scale[j]);
            }

            let (mut bread_std, _) = sym_invsym_pivoted(&fit.derivs.neg_h, p_act);
            if (w_scale - 1.0).abs() > 0.0 {
                for entry in &mut bread_std {
                    *entry /= w_scale;
                }
            }
            let scores_std = het_prob.scores(&fit.b);
            let v_std = sandwich_outer(
                &bread_std,
                p_act,
                &scores_std,
                &w,
                w_kind,
                cluster_arg,
                n_eff,
                threads,
            );
            let v_act = unscale_joint_vce(&x_scale, &z_scale, &v_std, p_act);
            let v_mb_act = unscale_joint_vce(&x_scale, &z_scale, &bread_std, p_act);
            let (_, rank_act) = sym_invsym_pivoted(&v_act, p_act);

            let kz = z_exp.spec.n_cols();
            let k_total = kx + kz;
            let mut act_cols = kept_x.clone();
            act_cols.extend(kept_z.iter().map(|&c| kx + c));

            let (b_full, v_full) = embed(&b_orig, &v_act, &act_cols, k_total);
            let (_, v_mb_full) = embed(&b_orig, &v_mb_act, &act_cols, k_total);

            let prob_orig = FracregHetProbitMl {
                x: &x_orig,
                z: &z_orig,
                y: &y,
                w: &w,
                off_x: &off_x,
                off_z: &off_z,
                n,
                px,
                pz,
                threads,
            };
            let grad_orig_act = prob_orig.derivatives(&b_orig, false).grad;
            let mut grad_full = vec![0.0; k_total];
            for (ai, &ci) in act_cols.iter().enumerate() {
                grad_full[ci] = grad_orig_act[ai];
            }

            let design = combine_designs(&depvar, &[&x_exp.spec, &z_exp.spec], Vec::new());
            let stripes: Vec<(String, String)> =
                design.columns.iter().map(|c| c.stripe.clone()).collect();
            let non_cons: Vec<usize> = kept_x
                .iter()
                .copied()
                .filter(|&c| {
                    !matches!(
                        design.columns[c].components.as_slice(),
                        [FittedComponent::Constant]
                    )
                })
                .collect();
            let (chi2, df_m, p_val) = if non_cons.is_empty() {
                (f64::NAN, f64::NAN, f64::NAN)
            } else {
                let (w_stat, w_df) = wald_invsym(&b_full, &v_full, k_total, &non_cons);
                if w_df == 0 {
                    (f64::NAN, 0.0, f64::NAN)
                } else {
                    (w_stat, w_df as f64, chi2_tail(w_df as f64, w_stat))
                }
            };

            let ll = fit.derivs.ll * w_scale;
            let r2_p = if ll_0.is_finite() && ll_0 < 0.0 {
                1.0 - ll / ll_0
            } else {
                f64::NAN
            };

            let mut scalars = BTreeMap::new();
            put(&mut scalars, "N", n_eff);
            put(&mut scalars, "ll", ll);
            put(&mut scalars, "ll_0", ll_0);
            put(&mut scalars, "r2_p", r2_p);
            if !non_cons.is_empty() {
                put(&mut scalars, "df_m", df_m);
                put(&mut scalars, "chi2", chi2);
            }
            put(&mut scalars, "p", p_val);
            put(&mut scalars, "k", k_total as f64);
            put(&mut scalars, "k_eq", 2.0);
            put(&mut scalars, "k_eq_model", 1.0);
            put(&mut scalars, "k_dv", 1.0);
            put(&mut scalars, "rank", rank_act as f64);
            put(&mut scalars, "ic", fit.iterations as f64);
            put(
                &mut scalars,
                "converged",
                if fit.converged { 1.0 } else { 0.0 },
            );
            put(
                &mut scalars,
                "rc",
                if fit.converged || explicit_iterate {
                    0.0
                } else {
                    430.0
                },
            );
            if let Some((_, g)) = clusters {
                put(&mut scalars, "N_clust", g as f64);
            }

            let mut macros = BTreeMap::new();
            put_macros(
                &mut macros,
                &[
                    ("cmd", "fracreg"),
                    ("cmdline", &format!("fracreg {}", rest.trim())),
                    ("depvar", &depvar),
                    ("estimator", model.estimator_name()),
                    ("title", model.title()),
                    ("predict", "fracreg_p"),
                    ("estat_cmd", "fracreg_estat"),
                    ("marginsnotok", "stdp scores"),
                    ("ml_method", "lf2"),
                    ("opt", "moptimize"),
                    ("which", "max"),
                    ("technique", technique.name()),
                    ("vce", vce.stata_name()),
                    ("vcetype", "Robust"),
                    ("properties", "b V"),
                ],
            );
            if !non_cons.is_empty() {
                macros.insert("chi2type".to_string(), "Wald".to_string());
            }
            if let VceSpec::Cluster(ref cv) = vce {
                macros.insert("clustvar".to_string(), cv.clone());
            }
            if let Some(ref ov) = offset_var {
                macros.insert("offset".to_string(), ov.clone());
            }
            if let Some(ref hs) = het_spec
                && let Some(ref ov2) = hs.offset_var
            {
                macros.insert("offset2".to_string(), ov2.clone());
            }
            put_weight_macros(&mut macros, weight.as_ref());

            let mut extra_matrices = BTreeMap::new();
            extra_matrices.insert(
                "V_modelbased".to_string(),
                stata_matrix_with_stripes(&stripes, &v_mb_full),
            );
            let grad_stripes: Vec<(String, String)> = (1..=grad_full.len())
                .map(|j| (String::new(), format!("c{j}")))
                .collect();
            extra_matrices.insert(
                "gradient".to_string(),
                row_matrix_with_stripes(&grad_stripes, &grad_full),
            );
            extra_matrices.insert(
                "mns".to_string(),
                row_matrix_with_stripes(
                    &stripes[..kx]
                        .iter()
                        .map(|(_, t)| (String::new(), t.clone()))
                        .collect::<Vec<_>>(),
                    &mns_vals,
                ),
            );

            let res = EstimationResult {
                cmd: "fracreg".to_string(),
                depvar,
                title: model.title().to_string(),
                stripes,
                b: b_full,
                v: v_full,
                scalars,
                macros,
                extra_matrices,
                esample: sample.kept_mask(),
                design,
                absorbed_fe: Vec::new(),
                absorbed_constant_shift: 0.0,
                prediction_link: model.prediction_link(),
                use_t_dist: false,
                areg_sample_signature: None,
                ml_model: None,
                anova_state: None,
            };
            res.publish_owned_with_display(session, level, display)?;
            if !fit.converged && !explicit_iterate {
                return Err(SessionError::runtime(430, "convergence not achieved"));
            }
            Ok(())
        }
    }
}

/// Evaluate `fracreg` conditional mean `E[y | x, z]` (used by `heavy_predict.rs` and `margins.rs`).
#[must_use]
pub(crate) fn fracreg_cond_mean(estimator: &str, eta: f64, zeta: f64) -> f64 {
    match estimator {
        "logit" => {
            if eta >= 0.0 {
                1.0 / (1.0 + (-eta).exp())
            } else {
                let e = eta.exp();
                e / (1.0 + e)
            }
        }
        "hetprobit" => {
            let v = eta * (-zeta).exp();
            norm_cdf(v)
        }
        _ => norm_cdf(eta),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_have_the_bits_of_single_rows() {
        let odd = [
            0.0,
            -0.0,
            1e-300,
            -1e-17,
            6.0,
            6.1,
            -6.1,
            36.0,
            -36.7,
            38.4,
            38.6,
            -38.6,
            746.0,
            -746.0,
            1e200,
            -1e200,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        let usual = (0..3000).map(|i| f64::from(i) * 0.03 - 45.0);
        let indexes: Vec<f64> = odd.into_iter().chain(usual).collect();
        let shares = [0.0, 1.0, 0.25, 1e-20, 1.0 - 1e-16, 0.0, 0.7];
        let bits = |v: f64| if v.is_nan() { u64::MAX } else { v.to_bits() };
        for (at, v) in indexes.chunks(ROWS - 3).enumerate() {
            for shift in 0..shares.len() {
                let y: Vec<f64> = (0..v.len())
                    .map(|k| shares[(k + at + shift) % shares.len()])
                    .collect();
                for (is_logit, one) in [
                    (true, frac_logit_obs as fn(f64, f64) -> (f64, f64, f64)),
                    (false, frac_probit_obs),
                ] {
                    let mut all = [[0.5; ROWS]; 3];
                    let mut lls = [[0.5; ROWS]; 1];
                    frac_rows(is_logit, &y, v, &mut all);
                    frac_rows(is_logit, &y, v, &mut lls);
                    for k in 0..v.len() {
                        let (ll, s, h) = one(y[k], v[k]);
                        let found = [all[0][k], all[1][k], all[2][k], lls[0][k]].map(bits);
                        assert_eq!(found, [ll, s, h, ll].map(bits), "{} {}", y[k], v[k]);
                    }
                }
            }
        }
    }
}
