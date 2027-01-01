//! Pure-Rust discrete-choice estimators, black-box verified against StataNow/SE 19.5:
//!
//! - `ologit` / `oprobit`: ordered logit / probit MLE with cutpoints `/:cut1 ... /:cut{J-1}`
//!   (`P(y = j) = F(cut_j - xb) - F(cut_{j-1} - xb)`), `[fw|pw|iw]` weights,
//!   `vce(oim|robust|cluster var)`, `offset()`, factor variables and time-series operators;
//!   posts `e(cat)`, `e(k_cat)`, `e(k_aux)`, `e(ll_0)` (the cutpoint-only model) and an LR (or,
//!   robust, Wald) `e(chi2)`.
//! - `mlogit`: multinomial logit MLE with `baseoutcome(#)` (default: the most frequent outcome),
//!   one equation per outcome named by its value label (non-alphanumeric characters as `_`,
//!   at most 32 characters, a repeated name as `_eq_<k>`) or else its value (the base equation
//!   carries omitted `o.` stripes), `e(out)`, `e(k_out)`, `e(baseout)`, `e(ibaseout)`,
//!   `e(eqnames)`; `e(depvar_outcomes)` keeps the values.
//! - `predict` after all three: `pr` (default; one variable per outcome, a `stub*`, or one
//!   variable with `outcome(#)` / `outcome(#k)` / `outcome(eqname)`, `outcome(#1)` assumed),
//!   `xb` and `stdp`
//!   (`outcome()` selects the `mlogit` equation), for any observation with non-missing
//!   covariates, in `e(cat)` / `e(out)` order.

use std::collections::BTreeMap;
use std::ops::Range;

use faer::traits::pulp::{Arch, Simd, WithSimd};
use rustata_mata::vmath;
use statrs::distribution::{Continuous, ContinuousCDF, Normal};

use crate::commands::split_options;
use crate::dataset::ts_ops::with_ts_columns;
use crate::dataset::{StataNum, StataStorageType, StataVariable};
use crate::estimation::design_rows::DesignRows;
use crate::estimation::factor::{FittedColumnSpec, FittedComponent, FittedDesignSpec};
use crate::estimation::ml_common::{
    Bread, MlDerivs, MlProblem, ModelData, ModelDataSpec, Technique, VceSpec, abbrev,
    build_model_data, chi2_tail, cluster_groups, effective_n, embed, fmt_value, gather_x,
    invert_sym, is_ignorable_ml_option, kept_values, maximize, maximize_as_ml, parse_iterate,
    parse_vce, put, put_macros, put_weight_macros, reject_blocks_for_groups, row_matrix, sandwich,
    sandwich_rows, screen_collinear, wald,
};
use crate::estimation::ml_constraints::{Restricted, is_constraints};
use crate::estimation::ordered_products::{Cells, Products, Table};
use crate::estimation::predict::{
    add_prediction_variable, parse_predict_targets, predict_head_and_mask,
};
use crate::estimation::product_factor::{MIN_LISTED, reject_blocks, settle};
use crate::estimation::result::{EstimationResult, PredictionLink};
use crate::estimation::sample::WeightKind;
use crate::estimation::selection_multi::MlTolerances;
use crate::estimation::xb_rows::{Covariance, XbRows};
use crate::runtime::ado_loader::split_option_tokens;
use crate::session::{SessionError, StataSession};

/// Rows whose exponentials and logarithms are taken together.
const ROW_BLOCK: usize = 256;

// ---------------------------------------------------------------------------------------------
// Ordered models
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OrderedLink {
    Logit,
    Probit,
}

fn std_normal() -> Normal {
    Normal::new(0.0, 1.0).expect("standard normal")
}

/// The logistic `(F(z), F(-z))` given `exp == exp(-|z|)`.
#[inline]
fn logit_tails(z: f64, exp: f64) -> (f64, f64) {
    let (near, far) = (1.0 / (1.0 + exp), exp / (1.0 + exp));
    if z >= 0.0 { (near, far) } else { (far, near) }
}

impl OrderedLink {
    fn cdf(self, z: f64) -> f64 {
        if z == f64::INFINITY {
            return 1.0;
        }
        if z == f64::NEG_INFINITY {
            return 0.0;
        }
        match self {
            Self::Logit => {
                if z >= 0.0 {
                    1.0 / (1.0 + (-z).exp())
                } else {
                    let e = z.exp();
                    e / (1.0 + e)
                }
            }
            Self::Probit => std_normal().cdf(z),
        }
    }

    fn pdf(self, z: f64) -> f64 {
        if !z.is_finite() {
            return 0.0;
        }
        match self {
            Self::Logit => self.cdf(z) * self.cdf(-z),
            Self::Probit => std_normal().pdf(z),
        }
    }

    /// `(P, f(a), f(b), f'(a), f'(b))` with `P = F(a) - F(b)` as in [`Self::interval`], each
    /// exponential and density evaluated once.
    #[inline]
    fn pieces(self, a: f64, b: f64) -> (f64, f64, f64, f64, f64) {
        match self {
            Self::Logit => {
                let tails = |z: f64| logit_tails(z, (-z.abs()).exp());
                let density = |z: f64, (lower, upper): (f64, f64)| {
                    if z.is_finite() {
                        let f = lower * upper;
                        (f, f * (upper - lower))
                    } else {
                        (0.0, 0.0)
                    }
                };
                let (ta, tb) = (tails(a), tails(b));
                let p = if b > 0.0 { tb.1 - ta.1 } else { ta.0 - tb.0 };
                let ((fa, da), (fb, db)) = (density(a, ta), density(b, tb));
                (p, fa, fb, da, db)
            }
            Self::Probit => {
                let (fa, fb) = (self.pdf(a), self.pdf(b));
                let slope = |z: f64, f: f64| if z.is_finite() { -z * f } else { 0.0 };
                (self.interval(a, b), fa, fb, slope(a, fa), slope(b, fb))
            }
        }
    }

    pub(crate) fn quantile(self, p: f64) -> f64 {
        match self {
            Self::Logit => (p / (1.0 - p)).ln(),
            Self::Probit => std_normal().inverse_cdf(p),
        }
    }

    /// `F(a) - F(b)` for `b < a`, evaluated in the tail that keeps relative precision.
    fn interval(self, a: f64, b: f64) -> f64 {
        if b > 0.0 {
            self.cdf(-b) - self.cdf(-a)
        } else {
            self.cdf(a) - self.cdf(b)
        }
    }

    /// [`Self::interval`] of up to [`ROW_BLOCK`] rows.
    fn intervals(self, a: &[f64], b: &[f64], out: &mut [f64]) {
        if self == Self::Probit {
            for ((out, &a), &b) in out.iter_mut().zip(a).zip(b) {
                *out = self.interval(a, b);
            }
            return;
        }
        let (mut exp_a, mut exp_b) = ([0.0; ROW_BLOCK], [0.0; ROW_BLOCK]);
        for (exp, z) in [(&mut exp_a, a), (&mut exp_b, b)] {
            let exp = &mut exp[..z.len()];
            exp.iter_mut().zip(z).for_each(|(e, z)| *e = -z.abs());
            vmath::exp(exp);
        }
        for (k, (out, (&a, &b))) in out.iter_mut().zip(a.iter().zip(b)).enumerate() {
            let (a, below) = (logit_tails(a, exp_a[k]), logit_tails(b, exp_b[k]));
            *out = if b > 0.0 {
                below.1 - a.1
            } else {
                a.0 - below.0
            };
        }
    }

    pub(crate) fn cmd(self) -> &'static str {
        match self {
            Self::Logit => "ologit",
            Self::Probit => "oprobit",
        }
    }
}

pub(crate) struct OrderedProblem {
    pub(crate) link: OrderedLink,
    /// `n x k` regressors (row-major).
    pub(crate) x: Vec<f64>,
    pub(crate) yidx: Vec<usize>,
    pub(crate) w: Vec<f64>,
    pub(crate) off: Vec<f64>,
    pub(crate) k: usize,
    pub(crate) ncut: usize,
}

/// Per-observation pieces of the ordered log likelihood: `ln P`, and the first / second
/// derivatives with respect to the upper (`a`) and lower (`b`) cutpoint indices.
struct OrderedObs {
    ln_p: f64,
    l_a: f64,
    l_b: f64,
    l_aa: f64,
    l_bb: f64,
    l_ab: f64,
}

impl OrderedProblem {
    fn n(&self) -> usize {
        self.yidx.len()
    }

    fn eta(&self, i: usize, b: &[f64]) -> f64 {
        let xi = &self.x[i * self.k..(i + 1) * self.k];
        xi.iter().zip(b).map(|(a, c)| a * c).sum::<f64>() + self.off[i]
    }

    fn bounds(&self, i: usize, b: &[f64]) -> (f64, f64) {
        self.bounds_at(i, self.eta(i, b), b)
    }

    #[inline]
    fn bounds_at(&self, i: usize, eta: f64, b: &[f64]) -> (f64, f64) {
        let j = self.yidx[i];
        let cut = &b[self.k..];
        let a = if j < self.ncut {
            cut[j] - eta
        } else {
            f64::INFINITY
        };
        let lo = if j > 0 {
            cut[j - 1] - eta
        } else {
            f64::NEG_INFINITY
        };
        (a, lo)
    }

    fn obs(&self, i: usize, b: &[f64]) -> OrderedObs {
        self.obs_between(self.bounds(i, b))
    }

    #[inline]
    fn obs_between(&self, (a, lo): (f64, f64)) -> OrderedObs {
        let (p, fa, fb, da, db) = self.link.pieces(a, lo);
        if p.is_nan() || p <= 0.0 || !p.is_finite() || lo >= a {
            return OrderedObs {
                ln_p: f64::NEG_INFINITY,
                l_a: 0.0,
                l_b: 0.0,
                l_aa: 0.0,
                l_bb: 0.0,
                l_ab: 0.0,
            };
        }
        let ga = fa / p;
        let gb = fb / p;
        OrderedObs {
            ln_p: p.ln(),
            l_a: ga,
            l_b: -gb,
            l_aa: da / p - ga * ga,
            l_bb: -db / p - gb * gb,
            l_ab: ga * gb,
        }
    }

    /// Per-observation score vectors (`n x (k + ncut)`).
    pub(crate) fn scores(&self, b: &[f64]) -> Vec<f64> {
        let p = self.k + self.ncut;
        let mut out = vec![0.0; self.n() * p];
        for i in 0..self.n() {
            let o = self.obs(i, b);
            let d_eta = -(o.l_a + o.l_b);
            for a in 0..self.k {
                out[i * p + a] = d_eta * self.x[i * self.k + a];
            }
            let j = self.yidx[i];
            if j < self.ncut {
                out[i * p + self.k + j] += o.l_a;
            }
            if j > 0 {
                out[i * p + self.k + j - 1] += o.l_b;
            }
        }
        out
    }
}

impl MlProblem for OrderedProblem {
    fn dim(&self) -> usize {
        self.k + self.ncut
    }

    fn has_probabilities(&self) -> bool {
        true
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        let mut ll = 0.0;
        let mut block = [[0.0; ROW_BLOCK]; 3];
        for start in (0..self.n()).step_by(ROW_BLOCK) {
            let rows = start..self.n().min(start + ROW_BLOCK);
            let [upper, lower, ln_p] = block.each_mut().map(|v| &mut v[..rows.len()]);
            for (k, i) in rows.clone().enumerate() {
                (upper[k], lower[k]) = self.bounds(i, b);
            }
            self.link.intervals(upper, lower, ln_p);
            vmath::ln(ln_p);
            for (k, i) in rows.enumerate() {
                if self.w[i] <= 0.0 {
                    continue;
                }
                // The logarithm of a probability that is not positive is no number or -infinity.
                if lower[k] >= upper[k] || ln_p[k].is_nan() || ln_p[k] == f64::NEG_INFINITY {
                    return f64::NEG_INFINITY;
                }
                ll += self.w[i] * ln_p[k];
            }
        }
        ll
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let k = self.k;
        let p = self.dim();
        let mut grad = vec![0.0; p];
        let mut h = vec![0.0; p * p];
        let mut ll = 0.0;
        let finite_b = b.iter().all(|v| v.is_finite());
        let mut nonzero = vec![0usize; k];
        for i in 0..self.n() {
            let w = self.w[i];
            if w <= 0.0 {
                continue;
            }
            let xi = &self.x[i * k..(i + 1) * k];
            // Sums that start at 0.0 are never -0.0, so products with a zero regressor do not
            // change them. With at most half of the regressors nonzero, and finite numbers, only
            // those are visited; past that, whole rows are faster.
            let mut len = 0;
            let mut sparse = finite_b && 2 * xi.iter().filter(|v| **v != 0.0).count() <= k;
            if sparse {
                for (a, &v) in xi.iter().enumerate() {
                    nonzero[len] = a;
                    len += usize::from(v != 0.0);
                    sparse &= v.is_finite();
                }
            }
            let cols = &nonzero[..len];
            let eta = if sparse {
                cols.iter().map(|&a| xi[a] * b[a]).sum::<f64>() + self.off[i]
            } else {
                self.eta(i, b)
            };
            // `row += f x_i`, where `cols` lists the nonzero regressors within `row`.
            let add = |row: &mut [f64], f: f64, cols: &[usize]| {
                if sparse && f.is_finite() {
                    for &c in cols {
                        row[c] += f * xi[c];
                    }
                } else {
                    for (cell, x) in row.iter_mut().zip(xi) {
                        *cell += f * x;
                    }
                }
            };
            let o = self.obs_between(self.bounds_at(i, eta, b));
            ll += w * o.ln_p;
            let j = self.yidx[i];
            let d_eta = -(o.l_a + o.l_b);
            let h_ee = o.l_aa + 2.0 * o.l_ab + o.l_bb;
            let h_ea = -(o.l_aa + o.l_ab);
            let h_eb = -(o.l_ab + o.l_bb);
            add(&mut grad[..k], w * d_eta, cols);
            let f = w * h_ee;
            if sparse && f.is_finite() {
                for (m, &a) in cols.iter().enumerate() {
                    add(&mut h[a * p..=a * p + a], f * xi[a], &cols[..=m]);
                }
            } else {
                for (a, x) in xi.iter().enumerate() {
                    add(&mut h[a * p..=a * p + a], f * x, &[]);
                }
            }
            if j < self.ncut {
                let ca = k + j;
                grad[ca] += w * o.l_a;
                h[ca * p + ca] += w * o.l_aa;
                add(&mut h[ca * p..ca * p + k], w * h_ea, cols);
            }
            if j > 0 {
                let cb = k + j - 1;
                grad[cb] += w * o.l_b;
                h[cb * p + cb] += w * o.l_bb;
                add(&mut h[cb * p..cb * p + k], w * h_eb, cols);
                if j < self.ncut {
                    // `cb < ca`: store in the lower triangle row `ca`.
                    h[(k + j) * p + cb] += w * o.l_ab;
                }
            }
        }
        // Fill the upper triangle from the lower one and negate.
        let mut neg_h = vec![0.0; p * p];
        for r in 0..p {
            for c in 0..=r {
                let v = -h[r * p + c];
                neg_h[r * p + c] = v;
                neg_h[c * p + r] = v;
            }
        }
        MlDerivs { ll, grad, neg_h }
    }
}

struct CommonOpts {
    vce: Option<VceSpec>,
    technique: Technique,
    max_iter: usize,
    level: f64,
    offset: Option<String>,
    baseoutcome: Option<f64>,
    noconstant: bool,
    eform: bool,
    constraints: Option<String>,
}

fn is_stata_missing_literal(s: &str) -> bool {
    let b = s.as_bytes();
    b == b"." || (b.len() == 2 && b[0] == b'.' && b[1].is_ascii_lowercase())
}

fn parse_common_opts(cmd: &str, opts_raw: &str) -> Result<CommonOpts, SessionError> {
    let mut out = CommonOpts {
        vce: None,
        technique: Technique::default(),
        max_iter: 16_000,
        level: crate::estimation::result::DEFAULT_CONFIDENCE_LEVEL,
        offset: None,
        baseoutcome: None,
        noconstant: false,
        eform: false,
        constraints: None,
    };
    let is_mlogit = cmd == "mlogit";
    let mut saw_baseoutcome = false;
    let mut vce_builder = crate::estimation::VceOptionBuilder::<VceSpec, String>::default();
    for opt in split_option_tokens(opts_raw) {
        let lower = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref();
        if lower == "vce" {
            let a = arg.ok_or_else(|| SessionError::syntax("vce() requires an argument"))?;
            if a.trim().is_empty() {
                continue;
            }
            let v = parse_vce(a)?;
            match v {
                VceSpec::Oim | VceSpec::Robust | VceSpec::Cluster(_) => vce_builder.set_vce(v)?,
                VceSpec::Opg => {
                    return Err(SessionError::not_implemented(format!(
                        "{cmd}, vce(opg) is not implemented"
                    )));
                }
                _ => {
                    return Err(SessionError::runtime(
                        198,
                        format!("vce({}) not allowed", arg.unwrap_or("")),
                    ));
                }
            }
        } else if abbrev(&lower, "robust", 1) && arg.is_none() {
            vce_builder.set_robust()?;
        } else if abbrev(&lower, "cluster", 2) {
            let var = arg.unwrap_or("").trim();
            if var.is_empty() || var.split_whitespace().count() != 1 {
                return Err(SessionError::syntax("cluster() requires one variable"));
            }
            vce_builder.set_cluster(var.to_string())?;
        } else if abbrev(&lower, "iterate", 4) {
            out.max_iter = parse_iterate(arg)?;
        } else if crate::estimation::result::is_level_option(&lower) {
            out.level = crate::estimation::result::parse_level_option(arg)?;
        } else if !is_mlogit && abbrev(&lower, "offset", 3) && arg.is_some() {
            let v = arg.unwrap_or("").trim();
            if v.split_whitespace().count() != 1 {
                return Err(SessionError::syntax("offset() requires one variable"));
            }
            out.offset = Some(v.to_string());
        } else if is_mlogit
            && (abbrev(&lower, "baseoutcome", 1) || abbrev(&lower, "basecategory", 4))
            && arg.is_some()
        {
            if saw_baseoutcome {
                return Err(SessionError::runtime(
                    198,
                    "option baseoutcome() already specified",
                ));
            }
            saw_baseoutcome = true;
            let raw = arg.unwrap_or("").trim();
            if raw.is_empty() || is_stata_missing_literal(raw) {
                out.baseoutcome = None;
            } else {
                let v: f64 = raw
                    .parse()
                    .map_err(|_| SessionError::syntax(format!("baseoutcome({raw}) invalid")))?;
                if !v.is_finite() {
                    return Err(SessionError::syntax(format!("baseoutcome({raw}) invalid")));
                }
                out.baseoutcome = Some(v);
            }
        } else if (abbrev(&lower, "baselevels", 4)
            || abbrev(&lower, "allbaselevels", 7)
            || abbrev(&lower, "nobaselevels", 6)
            || abbrev(&lower, "noomitted", 6)
            || lower == "omitted"
            || lower == "vsquish")
            && arg.is_none()
        {
            // Display-only table formatting flags.
        } else if is_mlogit && abbrev(&lower, "noconstant", 6) && arg.is_none() {
            out.noconstant = true;
        } else if ((is_mlogit && lower == "rrr") || (cmd == "ologit" && lower == "or"))
            && arg.is_none()
        {
            out.eform = true;
        } else if abbrev(&lower, "technique", 4) {
            out.technique.set(arg)?;
        } else if is_ignorable_ml_option(&lower)
            || lower == "nocoef"
            || abbrev(&lower, "notable", 5)
            || !is_mlogit && is_constraints(&lower, arg, &mut out.constraints)?
        {
        } else if is_mlogit && abbrev(&lower, "constraints", 1)
            || abbrev(&lower, "collinear", 3)
            || lower == "from"
            || abbrev(&lower, "score", 3)
        {
            return Err(SessionError::not_implemented(format!(
                "{cmd} option {} is not implemented",
                opt.name
            )));
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    out.vce = vce_builder.finish(|| VceSpec::Robust, VceSpec::Cluster);
    Ok(out)
}

/// Resolve the VCE: `[pw]` forces robust (`vce(oim)` with `[pw]` is `r(198)`).
fn resolve_vce(
    opts: &CommonOpts,
    weight_kind: Option<WeightKind>,
) -> Result<VceSpec, SessionError> {
    let vce = opts.technique.vce(opts.vce.clone(), weight_kind);
    if vce == Some(VceSpec::Opg) {
        return Err(SessionError::not_implemented(
            "technique(bhhh) needs vce(oim), vce(robust) or vce(cluster)",
        ));
    }
    if weight_kind == Some(WeightKind::Probability) {
        return match vce {
            None => Ok(VceSpec::Robust),
            Some(VceSpec::Oim) => Err(SessionError::runtime(
                198,
                "pweight not allowed with vce(oim)",
            )),
            Some(v) => Ok(v),
        };
    }
    Ok(vce.unwrap_or(VceSpec::Oim))
}

/// Execute `ologit depvar [indepvars] [if] [in] [weight] [, options]`.
pub fn exec_ologit(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let run = |s: &mut StataSession, r: &str| exec_ordered(s, r, OrderedLink::Logit);
    settle(session, |session| run_guarded(session, rest, run))
}

/// Execute `oprobit depvar [indepvars] [if] [in] [weight] [, options]`.
pub fn exec_oprobit(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let run = |s: &mut StataSession, r: &str| exec_ordered(s, r, OrderedLink::Probit);
    settle(session, |session| run_guarded(session, rest, run))
}

/// Execute `mlogit depvar [indepvars] [if] [in] [weight] [, options]`.
pub fn exec_mlogit(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    run_guarded(session, rest, exec_mlogit_inner)
}

fn run_guarded(
    session: &mut StataSession,
    rest: &str,
    f: impl Fn(&mut StataSession, &str) -> Result<(), SessionError>,
) -> Result<(), SessionError> {
    crate::estimation::fixreg_bridge::with_interrupt_rollback(session, |session| {
        with_ts_columns(session, true, |session| f(session, rest))
    })
}

/// Distinct sorted outcome values and the index of each observation's outcome.
pub(crate) fn categorize(y: &[f64]) -> (Vec<f64>, Vec<usize>) {
    let mut cats: Vec<f64> = y.to_vec();
    cats.sort_by(f64::total_cmp);
    cats.dedup();
    let idx = y
        .iter()
        .map(|v| cats.binary_search_by(|c| c.total_cmp(v)).unwrap_or(0))
        .collect();
    (cats, idx)
}

/// Weights of `ologit`, `oprobit` (analytic ones before version 19) and `mlogit` (before 18).
fn allowed_weights(analytic: bool) -> &'static [WeightKind] {
    const KINDS: &[WeightKind] = &[
        WeightKind::Frequency,
        WeightKind::Probability,
        WeightKind::Importance,
        WeightKind::Analytic,
    ];
    &KINDS[..if analytic { 4 } else { 3 }]
}

/// Rescale analytic weights to sum to the number of observations.
fn normalize_analytic_weights(md: &mut ModelData) {
    if md.sample.weight_kind() == Some(WeightKind::Analytic) {
        let scale = md.w.len() as f64 / md.w.iter().sum::<f64>();
        md.w.iter_mut().for_each(|w| *w *= scale);
    }
}

fn push_vce_macros(macros: &mut BTreeMap<String, String>, vce: &VceSpec) {
    match vce {
        VceSpec::Robust => {
            macros.insert("vce".into(), "robust".into());
            macros.insert("vcetype".into(), "Robust".into());
        }
        VceSpec::Cluster(cv) => {
            macros.insert("vce".into(), "cluster".into());
            macros.insert("vcetype".into(), "Robust".into());
            macros.insert("clustvar".into(), cv.clone());
        }
        other => {
            macros.insert("vce".into(), other.stata_name().into());
        }
    }
}

/// Whether all rows at the base of a factor have the lowest outcome, or all the highest.
///
/// The coefficients of the other levels then run to infinity together. That ends in variances which are
/// too large for blocks, and a fit that began with them would have to start again.
fn has_separated_base(spec: &FittedDesignSpec, cols: &[usize], problem: &OrderedProblem) -> bool {
    let mut factors: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (at, &c) in cols.iter().enumerate() {
        if let [FittedComponent::FactorLevel { var, .. }] = &spec.columns[c].components[..] {
            factors.entry(var).or_default().push(at);
        }
    }
    factors.values().any(|levels| {
        let mut outcomes = (problem.x.chunks_exact(problem.k).zip(&problem.yidx))
            .filter(|(row, _)| levels.iter().all(|&at| row[at] == 0.0))
            .map(|(_, &outcome)| outcome);
        let first = outcomes.next();
        first.is_some_and(|first| {
            (first == 0 || first == problem.ncut) && outcomes.all(|outcome| outcome == first)
        })
    })
}

#[allow(clippy::too_many_lines)]
fn exec_ordered(
    session: &mut StataSession,
    rest: &str,
    link: OrderedLink,
) -> Result<(), SessionError> {
    let cmd = link.cmd();
    let (main_raw, opts_raw) = split_options(rest);
    if main_raw.trim().is_empty() {
        let mut level = crate::estimation::result::DEFAULT_CONFIDENCE_LEVEL;
        let mut display = crate::estimation::result::DisplayOptions::default();
        for opt in crate::commands::parse_options(opts_raw)? {
            let lower = opt.name.to_ascii_lowercase();
            let arg = opt.arg.as_deref();
            if let Some(d) = crate::estimation::result::abbreviated_display_option(&lower)
                && arg.is_none()
            {
                display.set(d);
            } else if crate::estimation::result::is_level_option(&lower) {
                level = crate::estimation::result::parse_level_option(arg)?;
            } else if cmd == "ologit" && lower == "or" && arg.is_none() {
                display.eform = true;
            } else if (abbrev(&lower, "baselevels", 4)
                || abbrev(&lower, "allbaselevels", 7)
                || abbrev(&lower, "nobaselevels", 6)
                || abbrev(&lower, "noomitted", 6)
                || abbrev(&lower, "coeflegend", 5)
                || abbrev(&lower, "nofvlabel", 6)
                || lower == "omitted"
                || lower == "vsquish"
                || lower == "nocoef"
                || lower == "noci"
                || lower == "nopvalues")
                && arg.is_none()
            {
                // Display-only replay flags.
            } else if (abbrev(&lower, "cformat", 4)
                || abbrev(&lower, "pformat", 4)
                || abbrev(&lower, "sformat", 4)
                || abbrev(&lower, "fvwrap", 6)
                || abbrev(&lower, "fvwrapon", 8))
                && arg.is_some()
            {
                // Display-only format replay options.
            } else {
                return Err(SessionError::option_not_allowed(&opt.name));
            }
        }
        let Some(est) = session.active_estimation().cloned() else {
            return Err(SessionError::runtime(301, "last estimates not found"));
        };
        if est.cmd != cmd {
            return Err(SessionError::runtime(301, "last estimates not found"));
        }
        return est.publish_owned_with_display(session, level, display);
    }
    let opts = parse_common_opts(cmd, opts_raw)?;
    let tolerances = MlTolerances::from_options_or_empty(opts_raw)?;
    let mut extra_numeric = Vec::new();
    if let Some(o) = &opts.offset {
        extra_numeric.push(o.clone());
    }
    let mut extra_any = Vec::new();
    if let Some(VceSpec::Cluster(cv)) = &opts.vce {
        extra_any.push(cv.clone());
    }
    let mut md = build_model_data(
        session,
        main_raw,
        &ModelDataSpec {
            eq_is_depvar: true,
            include_constant: false,
            extra_numeric: &extra_numeric,
            extra_any: &extra_any,
            allowed_weights: allowed_weights(session.version_num() < 19.0),
            deferred_weights: &[],
            has_depvar: true,
        },
    )?;
    normalize_analytic_weights(&mut md);
    let vce = resolve_vce(&opts, md.sample.weight_kind())?;
    let n = md.sample.n_kept();
    let (cats, yidx) = categorize(&md.y);
    if cats.len() < 2 {
        return Err(SessionError::runtime(2000, "outcome does not vary"));
    }
    if cats.len() > 100 {
        return Err(SessionError::runtime(149, "too many outcome categories"));
    }
    if opts.noconstant && md.expanded.spec.n_cols() == 0 {
        return Err(SessionError::runtime(102, "too few variables specified"));
    }
    let rows: Vec<usize> = (0..n).collect();
    let cols = screen_collinear(&mut md.expanded, &rows, &md.w, true);
    let k = cols.len();
    let ncut = cats.len() - 1;
    let off = match &opts.offset {
        Some(o) => kept_values(session, o, &md.sample)?,
        None => vec![0.0; n],
    };
    let problem = OrderedProblem {
        link,
        x: gather_x(&md.expanded, &rows, &cols),
        yidx: yidx.clone(),
        w: md.w.clone(),
        off: off.clone(),
        k,
        ncut,
    };

    // Cutpoint-only model: closed form when there is no offset.
    let sw: f64 = md.w.iter().sum();
    let mut wj = vec![0.0; cats.len()];
    for (i, &j) in yidx.iter().enumerate() {
        wj[j] += md.w[i];
    }
    let mut b0 = vec![0.0; k + ncut];
    let mut cum = 0.0;
    for j in 0..ncut {
        cum += wj[j];
        b0[k + j] = link.quantile(cum / sw);
    }
    let cancel = session.cancel_token().clone();
    let mut names = md.expanded.spec.stripes();
    let kept: Vec<usize> = cols
        .iter()
        .copied()
        .chain(names.len()..names.len() + ncut)
        .collect();
    names.extend((1..=ncut).map(|j| ("/".to_string(), format!("cut{j}"))));
    let restricted = Restricted::read(session, cmd, opts.constraints.as_deref(), &names, &kept)?;
    let ll_0 = if opts.offset.is_some() {
        let null = OrderedProblem {
            link,
            x: Vec::new(),
            yidx: yidx.clone(),
            w: md.w.clone(),
            off: off.clone(),
            k: 0,
            ncut,
        };
        let fit0 = maximize(&null, b0[k..].to_vec(), 16_000, &cancel)?;
        fit0.derivs.ll
    } else {
        wj.iter()
            .filter(|&&c| c > 0.0)
            .map(|&c| c * (c / sw).ln())
            .sum()
    };
    if k >= MIN_LISTED && has_separated_base(&md.expanded.spec, &cols, &problem) {
        reject_blocks();
    } else {
        let x = DesignRows::all(&problem.x, n, k);
        reject_blocks_for_groups(session, &vce, &md.sample, k, &x);
    }
    session.clear_estimation();
    let fit = match &restricted {
        Some(r) => r.maximize(&problem, &b0, true, opts.max_iter, &cancel)?,
        None => maximize_as_ml(&problem, b0, opts.max_iter, &tolerances, &cancel)?,
    };
    let p = k + ncut;
    let v_oim = match &restricted {
        Some(r) => r.inverse(&fit.derivs.neg_h)?.into(),
        None => Bread::of_information(&fit.derivs.neg_h, p)
            .ok_or_else(|| SessionError::runtime(430, "Hessian is not negative semidefinite"))?,
    };
    let n_eff = effective_n(&md.w, &rows, md.sample.weight_kind());
    let (v, n_clust) = match &vce {
        VceSpec::Oim => (v_oim.to_vec(), None),
        VceSpec::Robust => {
            let s = problem.scores(&fit.b);
            (
                sandwich(&v_oim, p, &s, &md.w, md.sample.weight_kind(), None, n_eff),
                None,
            )
        }
        VceSpec::Cluster(cv) => {
            let s = problem.scores(&fit.b);
            let (ids, g) = cluster_groups(session, cv, &md.sample, &rows)?;
            (
                sandwich(
                    &v_oim,
                    p,
                    &s,
                    &md.w,
                    md.sample.weight_kind(),
                    Some((&ids, g)),
                    n_eff,
                ),
                Some(g),
            )
        }
        _ => unreachable!("ordered vce restricted at parse"),
    };

    // Layout: modern Stata 11+ keeps all columns (including `o.*` omitted) with `/:cut#`
    // stripes; legacy `version < 11` prunes omitted predictors and uses `cut#:_cons` stripes
    // matching `e(version) = 2`.
    let legacy_v10 = session.version_num() < 11.0;
    let kx_total = md.expanded.spec.n_cols();
    let (solver_cols, k_total, mut design) = if legacy_v10 {
        let mut d = md.expanded.spec.clone();
        d.columns = cols.iter().map(|&c| d.columns[c].clone()).collect();
        ((0..k + ncut).collect::<Vec<_>>(), k + ncut, d)
    } else {
        let mut sc = cols.clone();
        for j in 0..ncut {
            sc.push(kx_total + j);
        }
        (sc, kx_total + ncut, md.expanded.spec.clone())
    };
    let (b_full, v_full) = embed(&fit.b, &v, &solver_cols, k_total);
    for j in 0..ncut {
        let stripe = if legacy_v10 {
            (format!("cut{}", j + 1), "_cons".to_string())
        } else {
            ("/".to_string(), format!("cut{}", j + 1))
        };
        design.columns.push(FittedColumnSpec {
            stripe,
            components: vec![FittedComponent::Constant],
            is_base: false,
            is_empty: false,
            is_duplicate: false,
            is_omitted: false,
            drops_predicted_obs: false,
            perfect_pred_kept_value: 0.0,
        });
    }
    let stripes = design.stripes();

    let ll = fit.derivs.ll;
    let robust = !matches!(vce, VceSpec::Oim);
    let has_offset = opts.offset.is_some();
    let use_wald = robust || has_offset;
    let is_consonly = kx_total == 0;
    let slope_idx: Vec<usize> = (0..k).collect();
    // Under any non-OIM VCE (`vce(robust)`, `vce(cluster)`, or `[pw]`), `e(V)` can be
    // rank-deficient (e.g. small clusters or singleton dummy with zero MLE score): Stata 19.5
    // posts `e(rank) = rank(e(V))`, `e(df_m) = max(rank - #cutpoints, 0)` and missing `e(chi2)`.
    let v_rank = if robust {
        crate::estimation::fixreg_bridge::scale_invariant_rank_row_major(&v, p)
    } else {
        p
    };
    let (chi2, df_m) = if v_rank < p {
        (f64::NAN, v_rank.saturating_sub(ncut) as f64)
    } else if use_wald {
        if k == 0 {
            (f64::NAN, 0.0)
        } else {
            let (w_stat, rank) = wald(&fit.b, &v, p, &slope_idx);
            (w_stat, rank as f64)
        }
    } else {
        (2.0 * (ll - ll_0), k as f64)
    };
    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n_eff);
    put(
        &mut scalars,
        "converged",
        if fit.converged { 1.0 } else { 0.0 },
    );
    put(&mut scalars, "ll", ll);
    put(&mut scalars, "N_cd", 0.0);
    put(&mut scalars, "k_cat", cats.len() as f64);
    put(&mut scalars, "k_aux", ncut as f64);
    put(&mut scalars, "df_m", df_m);
    if legacy_v10 {
        put(
            &mut scalars,
            "k_eq",
            if k == 0 {
                ncut as f64
            } else {
                (1 + ncut) as f64
            },
        );
        put(&mut scalars, "ll_0", ll_0);
        put(&mut scalars, "r2_p", 1.0 - ll / ll_0);
        put(
            &mut scalars,
            "chi2",
            if k == 0 && v_rank == p { 0.0 } else { chi2 },
        );
        put(&mut scalars, "version", 2.0);
    } else {
        put(&mut scalars, "rank", v_rank as f64);
        put(&mut scalars, "ic", fit.iterations as f64);
        put(&mut scalars, "k", k_total as f64);
        put(
            &mut scalars,
            "k_eq",
            if is_consonly {
                ncut as f64
            } else {
                (1 + ncut) as f64
            },
        );
        // Black-box Stata 19.5: ordered models carry no equation-1 intercept (`e(noconstant) = 1`,
        // `e(consonly) = 0`, `e(k_eq) = 1 + ncut`, `e(k_eq_model) = 1`) whenever any RHS term is
        // supplied (even if all are omitted); cutpoint-only `ologit y` / `oprobit y` (`kx_total == 0`)
        // sets `e(noconstant) = 0`, `e(consonly) = 1`, `e(k_eq) = ncut`, `e(k_eq_model) = 0`.
        put(
            &mut scalars,
            "noconstant",
            if is_consonly { 0.0 } else { 1.0 },
        );
        put(
            &mut scalars,
            "consonly",
            if is_consonly { 1.0 } else { 0.0 },
        );
        put(&mut scalars, "k_dv", 1.0);
        put(&mut scalars, "rc", 0.0);
        put(&mut scalars, "k_autoCns", (kx_total - k) as f64);
        put(
            &mut scalars,
            "k_eq_model",
            if is_consonly { 0.0 } else { 1.0 },
        );
        if link == OrderedLink::Logit && is_consonly {
            put(&mut scalars, "k_eform", 0.0);
        }
        if !has_offset {
            put(&mut scalars, "ll_0", ll_0);
            put(&mut scalars, "r2_p", 1.0 - ll / ll_0);
        }
        if !(is_consonly && use_wald) {
            put(
                &mut scalars,
                "chi2",
                if df_m > 0.0 || v_rank < p || use_wald {
                    chi2
                } else {
                    0.0
                },
            );
            put(&mut scalars, "p", chi2_tail(df_m, chi2));
        }
        put(&mut scalars, "version", 3.0);
    }
    if let Some(g) = n_clust {
        put(&mut scalars, "N_clust", g as f64);
    }

    let mut macros = BTreeMap::new();
    let title = match link {
        OrderedLink::Logit => "Ordered logistic regression",
        OrderedLink::Probit => "Ordered probit regression",
    };
    put_macros(
        &mut macros,
        &[
            ("cmd", cmd),
            (
                "predict",
                if link == OrderedLink::Logit {
                    "ologit_p"
                } else {
                    "oprobi_p"
                },
            ),
            ("title", title),
            ("chi2type", if use_wald { "Wald" } else { "LR" }),
            ("opt", "moptimize"),
            ("ml_method", if robust { "e2" } else { "d2" }),
            ("technique", opts.technique.name()),
            ("which", "max"),
            (
                "crittype",
                if robust || md.sample.weight_kind() == Some(WeightKind::Probability) {
                    "log pseudolikelihood"
                } else {
                    "log likelihood"
                },
            ),
            ("properties", "b V"),
            ("marginsprop", "addcons"),
        ],
    );
    if link == OrderedLink::Logit {
        macros.insert("estat_cmd".into(), "ologit_estat".into());
    }
    macros.insert("depvar".into(), md.depvar.clone());
    macros.insert("cmdline".into(), format!("{cmd} {}", rest.trim()));
    macros.insert(
        "depvar_outcomes".into(),
        cats.iter()
            .map(|c| fmt_value(*c))
            .collect::<Vec<_>>()
            .join(" "),
    );
    if let Some(o) = &opts.offset {
        macros.insert("offset".into(), o.clone());
    }
    push_vce_macros(&mut macros, &vce);
    put_weight_macros(&mut macros, md.weight.as_ref());

    let mut extra = BTreeMap::new();
    extra.insert("cat".to_string(), row_matrix(&cats));
    if session.version_num() >= 11.0 {
        let omitted_cols: Vec<usize> = (0..kx_total).filter(|c| !cols.contains(c)).collect();
        if let Some(cns) = build_auto_cns_matrix(&omitted_cols, &stripes) {
            extra.insert("Cns".to_string(), cns);
        }
        if robust {
            let mut vmb_stripes = stripes.clone();
            if is_consonly && !vmb_stripes.is_empty() {
                vmb_stripes[0] = ("cut1".to_string(), "_cons".to_string());
            }
            extra.insert(
                "V_modelbased".to_string(),
                build_v_modelbased_matrix(&v_oim, &solver_cols, k_total, &vmb_stripes),
            );
        }
    }
    let mut result = EstimationResult {
        cmd: cmd.to_string(),
        depvar: md.depvar.clone(),
        title: title.to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices: extra,
        esample: md.sample.kept_mask(),
        design,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: if link == OrderedLink::Logit {
            PredictionLink::Logistic
        } else {
            PredictionLink::Probit
        },
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    if let Some(restricted) = restricted {
        restricted.post(session, &mut result, (&fit.b, &v), &slope_idx);
    }
    let display = crate::estimation::result::DisplayOptions {
        eform: opts.eform,
        ..Default::default()
    };
    result.publish_owned_with_display(session, opts.level, display)
}

// ---------------------------------------------------------------------------------------------
// Multinomial logit
// ---------------------------------------------------------------------------------------------

pub(crate) struct MlogitProblem<'a> {
    pub(crate) x: DesignRows<'a>,
    pub(crate) p: usize,
    pub(crate) yidx: Vec<usize>,
    pub(crate) w: Vec<f64>,
    /// Outcome indices of the estimated (non-base) equations, in outcome order.
    pub(crate) eqs: Vec<usize>,
}

impl MlogitProblem<'_> {
    fn n(&self) -> usize {
        self.yidx.len()
    }

    /// Calls `block` with up to [`ROW_BLOCK`] rows after the other, the log probability of the
    /// outcome of each row and, if `with_probs`, the probabilities: [`ROW_BLOCK`] for each equation.
    fn each_block(
        &self,
        b: &[f64],
        with_probs: bool,
        mut block: impl FnMut(Range<usize>, &[f64], &[f64]),
    ) {
        let (p, ne) = (self.p, self.eqs.len());
        let index: Vec<_> = (0..ne)
            .map(|e| self.x.dots(&b[e * p..(e + 1) * p]))
            .collect();
        let mut etas = vec![0.0; ne * ROW_BLOCK];
        let mut probs = etas.clone();
        let mut buffers = [[0.0; ROW_BLOCK]; 4];
        for start in (0..self.n()).step_by(ROW_BLOCK) {
            let rows = start..self.n().min(start + ROW_BLOCK);
            let len = rows.len();
            let [largest, exp, lse, own] = buffers.each_mut().map(|v| &mut v[..len]);
            // `lse = ln(1 + sum of exp(eta))`, where `largest`, the largest of 0 and the `eta`, is
            // taken out of the exponentials.
            largest.fill(0.0);
            for (eta, index) in etas.chunks_exact_mut(ROW_BLOCK).zip(&index) {
                for ((eta, largest), i) in eta.iter_mut().zip(&mut *largest).zip(rows.clone()) {
                    *eta = index(i);
                    *largest = f64::max(*largest, *eta);
                }
            }
            lse.fill(0.0);
            for eta in etas.chunks_exact(ROW_BLOCK) {
                for ((exp, eta), largest) in exp.iter_mut().zip(eta).zip(&*largest) {
                    *exp = eta - largest;
                }
                vmath::exp(exp);
                lse.iter_mut().zip(&*exp).for_each(|(sum, exp)| *sum += exp);
            }
            for (exp, largest) in exp.iter_mut().zip(&*largest) {
                *exp = -largest;
            }
            vmath::exp(exp);
            lse.iter_mut().zip(&*exp).for_each(|(sum, exp)| *sum += exp);
            vmath::ln(lse);
            for (lse, largest) in lse.iter_mut().zip(&*largest) {
                *lse += largest;
            }

            for (k, i) in rows.clone().enumerate() {
                own[k] = match self.eqs.iter().position(|&o| o == self.yidx[i]) {
                    Some(e) => etas[e * ROW_BLOCK + k] - lse[k],
                    None => -lse[k],
                };
            }
            if with_probs {
                let equations = probs.chunks_exact_mut(ROW_BLOCK);
                for (probs, eta) in equations.zip(etas.chunks_exact(ROW_BLOCK)) {
                    let probs = &mut probs[..len];
                    for ((prob, eta), lse) in probs.iter_mut().zip(eta).zip(&*lse) {
                        *prob = eta - lse;
                    }
                    vmath::exp(probs);
                }
            }
            block(rows, own, &probs);
        }
    }

    pub(crate) fn scores(&self, b: &[f64]) -> DesignRows<'static> {
        let mut r = Vec::with_capacity(self.n() * self.eqs.len());
        self.each_block(b, true, |rows, _, probs| {
            for (k, i) in rows.enumerate() {
                for (e, &o) in self.eqs.iter().enumerate() {
                    r.push(f64::from(u8::from(self.yidx[i] == o)) - probs[e * ROW_BLOCK + k]);
                }
            }
        });
        self.x.scaled(&r, self.eqs.len())
    }
}

/// Regressors from which on, without many zeros, the sums of one pair of equations after the other
/// are faster.
const LONG_ROW: usize = 8;

/// Pairs of equations from which on their sums are faster side by side.
const MIN_PAIRS: usize = 21;

/// Adds the terms of some rows to the second derivatives of [`MlogitProblem`]. The cells of all
/// pairs `(e, f)` of equations with `f <= e` lie side by side for each pair of columns. Every cell
/// gets its terms in the order of the rows.
struct PairSums<'a> {
    problem: &'a MlogitProblem<'a>,
    rows: Range<usize>,
    /// [`ROW_BLOCK`] probabilities for each equation.
    probs: &'a [f64],
    cells: &'a mut [f64],
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for PairSums<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let MlogitProblem { x, p, w, eqs, .. } = self.problem;
        let (p, ne) = (*p, eqs.len());
        let columns: Vec<u32> = (0..p as u32).collect();
        let mut own = vec![0.0; ne];
        let mut coefs = vec![0.0; ne * (ne + 1) / 2];
        let mut scaled = coefs.clone();
        for (k, i) in self.rows.enumerate() {
            for (own, probs) in own.iter_mut().zip(self.probs.chunks_exact(ROW_BLOCK)) {
                *own = probs[k];
            }
            let mut left = &mut coefs[..];
            for (e, prob_e) in own.iter().enumerate() {
                let (coefs, rest) = left.split_at_mut(e + 1);
                left = rest;
                let f = w[i] * prob_e;
                for (coef, prob_f) in coefs.iter_mut().zip(&own) {
                    *coef = f * (0.0 - prob_f);
                }
                coefs[e] = f * (1.0 - prob_e);
            }
            let size = coefs.iter().fold(0.0, |sum, coef| sum + coef.abs());
            let full;
            let (cols, vals) = match x.nonzero_row(i, size) {
                Some(row) => row,
                None => {
                    full = x.row(i);
                    (&columns[..], &full[..])
                }
            };
            for (&a, xa) in cols.iter().zip(vals) {
                for (scaled, coef) in scaled.iter_mut().zip(&coefs) {
                    *scaled = coef * xa;
                }
                for (&b, xb) in cols.iter().zip(vals) {
                    let at = (a as usize * p + b as usize) * scaled.len();
                    let cells = &mut self.cells[at..at + scaled.len()];
                    for (cell, scaled) in cells.iter_mut().zip(&scaled) {
                        *cell += scaled * xb;
                    }
                }
            }
        }
    }
}

impl MlProblem for MlogitProblem<'_> {
    fn dim(&self) -> usize {
        self.p * self.eqs.len()
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        // Where the sum of an iterator starts.
        let mut ll = -0.0;
        self.each_block(b, false, |rows, own, _| {
            for (w, own) in self.w[rows].iter().zip(own) {
                ll += w * own;
            }
        });
        ll
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let p = self.p;
        let q = self.dim();
        let ne = self.eqs.len();
        let mut grad = vec![0.0; q];
        let mut neg_h = vec![0.0; q * q];
        let mut ll = 0.0;
        let pairs = ne * (ne + 1) / 2;
        let long_rows = self.x.all_entries().filter(|_| p >= LONG_ROW);
        let mut together =
            (long_rows.is_none() && pairs >= MIN_PAIRS).then(|| vec![0.0; p * p * pairs]);
        let mut coefs = [0.0; ROW_BLOCK];
        self.each_block(b, true, |rows, own, probs| {
            for (w, own) in self.w[rows.clone()].iter().zip(own) {
                ll += w * own;
            }
            if let Some(cells) = &mut together {
                Arch::new().dispatch(PairSums {
                    problem: self,
                    rows: rows.clone(),
                    probs,
                    cells,
                });
            }
            for e in 0..ne {
                let (probs_e, grad) = (&probs[e * ROW_BLOCK..], &mut grad[e * p..(e + 1) * p]);
                for (i, prob) in rows.clone().zip(probs_e) {
                    let r = f64::from(u8::from(self.yidx[i] == self.eqs[e])) - prob;
                    self.x.add_row(i, self.w[i] * r, 1.0, grad);
                }
                if together.is_some() {
                    continue;
                }
                for f in 0..=e {
                    let (same, probs_f) = (f64::from(u8::from(e == f)), &probs[f * ROW_BLOCK..]);
                    let factors = self.w[rows.clone()].iter().zip(probs_e.iter().zip(probs_f));
                    for (coef, (w, (prob_e, prob_f))) in coefs.iter_mut().zip(factors) {
                        *coef = w * prob_e * (same - prob_f);
                    }
                    let block = &mut neg_h[e * p * q + f * p..];
                    if let Some(x) = long_rows {
                        let x = Table::rows(&x[rows.start * p..], p);
                        let products = Products {
                            rows: rows.len(),
                            x,
                            f: |k: usize| coefs[k],
                            y: x,
                            cells: if e == f { Cells::Lower } else { Cells::All },
                        };
                        products.add_to(block, q, 1);
                        continue;
                    }
                    for (i, &coef) in rows.clone().zip(&coefs) {
                        if coef != 0.0 {
                            self.x.add_outer(i, coef, block, q);
                        }
                    }
                }
            }
        });
        for (ab, sums) in together.iter().flat_map(|c| c.chunks(pairs).enumerate()) {
            let (a, b) = (ab / p, ab % p);
            let places = (0..ne).flat_map(|e| (0..=e).map(move |f| (e, f)));
            for ((e, f), sum) in places.zip(sums) {
                neg_h[(e * p + a) * q + f * p + b] = *sum;
            }
        }
        for r in 0..q {
            for c in (r + 1)..q {
                neg_h[r * q + c] = neg_h[c * q + r];
            }
        }
        MlDerivs { ll, grad, neg_h }
    }
}

#[allow(clippy::too_many_lines)]
fn exec_mlogit_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let opts = parse_common_opts("mlogit", opts_raw)?;
    let tolerances = MlTolerances::from_options_or_empty(opts_raw)?;
    if main_raw.trim().is_empty() {
        let Some(est) = session.active_estimation().cloned() else {
            return Err(SessionError::runtime(301, "last estimates not found"));
        };
        if est.cmd != "mlogit" {
            return Err(SessionError::runtime(301, "last estimates not found"));
        }
        return est.publish_owned_with_display(
            session,
            opts.level,
            crate::estimation::result::DisplayOptions {
                eform: opts.eform,
                ..Default::default()
            },
        );
    }
    let mut extra_any = Vec::new();
    if let Some(VceSpec::Cluster(cv)) = &opts.vce {
        extra_any.push(cv.clone());
    }
    let mut md = build_model_data(
        session,
        main_raw,
        &ModelDataSpec {
            eq_is_depvar: false,
            include_constant: !opts.noconstant,
            extra_numeric: &[],
            extra_any: &extra_any,
            allowed_weights: allowed_weights(session.version_num() < 18.0),
            deferred_weights: &[],
            has_depvar: true,
        },
    )?;
    normalize_analytic_weights(&mut md);
    let vce = resolve_vce(&opts, md.sample.weight_kind())?;
    let n = md.sample.n_kept();
    let (outs, yidx) = categorize(&md.y);
    if outs.len() < 2 {
        return Err(SessionError::runtime(2000, "outcome does not vary"));
    }
    if outs.len() > 50 {
        return Err(SessionError::runtime(149, "too many outcomes"));
    }
    let mut wj = vec![0.0; outs.len()];
    for (i, &j) in yidx.iter().enumerate() {
        wj[j] += md.w[i];
    }
    let base = match opts.baseoutcome {
        Some(v) => outs.iter().position(|&o| o == v).ok_or_else(|| {
            SessionError::runtime(111, format!("outcome {} not found", fmt_value(v)))
        })?,
        None => {
            let mut best = 0usize;
            for j in 1..outs.len() {
                if wj[j] > wj[best] {
                    best = j;
                }
            }
            best
        }
    };
    if opts.noconstant && md.expanded.spec.n_cols() == 0 {
        return Err(SessionError::runtime(102, "too few variables specified"));
    }
    let rows: Vec<usize> = (0..n).collect();
    let cols = screen_collinear(&mut md.expanded, &rows, &md.w, false);
    let p = cols.len();
    let eqs: Vec<usize> = (0..outs.len()).filter(|&j| j != base).collect();
    let problem = MlogitProblem {
        x: DesignRows::gather(&md.expanded, &rows, &cols),
        p,
        yidx: yidx.clone(),
        w: md.w.clone(),
        eqs: eqs.clone(),
    };
    let sw: f64 = md.w.iter().sum();
    let ll_0: f64 = wj
        .iter()
        .filter(|&&c| c > 0.0)
        .map(|&c| c * (c / sw).ln())
        .sum();
    let cons_pos = md
        .expanded
        .spec
        .include_constant
        .then(|| {
            cols.iter()
                .position(|&c| c == md.expanded.spec.n_cols() - 1)
        })
        .flatten();
    let mut b0 = vec![0.0; problem.dim()];
    if let Some(cp) = cons_pos {
        for (e, &o) in eqs.iter().enumerate() {
            if wj[o] > 0.0 && wj[base] > 0.0 {
                b0[e * p + cp] = (wj[o] / wj[base]).ln();
            }
        }
    }
    let cancel = session.cancel_token().clone();
    session.clear_estimation();
    // Black-box Stata 19.5: 0-free-parameter `mlogit` (`q == 0`, `noconstant`) under any
    // sandwich VCE (`vce(robust)`, `vce(cluster)`, or `[pw]`) clears `e()` and returns r(2000).
    if problem.dim() == 0 && !matches!(vce, VceSpec::Oim) {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let fit = maximize_as_ml(&problem, b0, opts.max_iter, &tolerances, &cancel)?;
    let q = problem.dim();
    let v_oim = invert_sym(&fit.derivs.neg_h, q)
        .ok_or_else(|| SessionError::runtime(430, "Hessian is not negative semidefinite"))?;
    let n_eff = effective_n(&md.w, &rows, md.sample.weight_kind());
    let (v, n_clust) = match &vce {
        VceSpec::Oim => (v_oim.clone(), None),
        VceSpec::Robust => {
            let s = problem.scores(&fit.b);
            (
                sandwich_rows(&v_oim, q, &s, &md.w, md.sample.weight_kind(), None, n_eff),
                None,
            )
        }
        VceSpec::Cluster(cv) => {
            let s = problem.scores(&fit.b);
            let (ids, g) = cluster_groups(session, cv, &md.sample, &rows)?;
            (
                sandwich_rows(
                    &v_oim,
                    q,
                    &s,
                    &md.w,
                    md.sample.weight_kind(),
                    Some((&ids, g)),
                    n_eff,
                ),
                Some(g),
            )
        }
        _ => unreachable!("mlogit vce restricted at parse"),
    };

    // Full layout: one block of all design columns per outcome (in outcome order).
    let kx = md.expanded.spec.n_cols();
    let legacy_v10 = session.version_num() < 11.0;
    let eq_order: Vec<usize> = if legacy_v10 {
        eqs.clone()
    } else {
        (0..outs.len()).collect()
    };
    let k_total = eq_order.len() * kx;
    let mut solver_cols = Vec::with_capacity(q);
    for (pos, &o) in eq_order.iter().enumerate() {
        if o == base {
            continue;
        }
        for &c in &cols {
            solver_cols.push(pos * kx + c);
        }
    }
    let (b_full, v_full) = embed(&fit.b, &v, &solver_cols, k_total);
    let eq_names = mlogit_equation_names(session, &md.depvar, &outs);
    let eqname = |j: usize| eq_names[j].clone();
    let mut design = md.expanded.spec.clone();
    design.columns.clear();
    for &j in &eq_order {
        for col in &md.expanded.spec.columns {
            let mut c = col.clone();
            if j == base && !c.is_omitted {
                c.mark_omitted();
            }
            c.stripe.0 = eqname(j);
            design.columns.push(c);
        }
    }
    let stripes = design.stripes();

    let ll = fit.derivs.ll;
    let robust = !matches!(vce, VceSpec::Oim);
    let use_wald = robust || opts.noconstant;
    let slope_idx: Vec<usize> = (0..eqs.len())
        .flat_map(|e| {
            (0..p)
                .filter(move |&a| Some(a) != cons_pos)
                .map(move |a| e * p + a)
        })
        .collect();
    let v_rank = if robust {
        crate::estimation::fixreg_bridge::scale_invariant_rank_row_major(&v, q)
    } else {
        q
    };
    let n_cons = if cons_pos.is_some() { eqs.len() } else { 0 };
    let is_consonly = !opts.noconstant && kx == 1;
    let (chi2, df_m) = if v_rank < q {
        (f64::NAN, v_rank.saturating_sub(n_cons) as f64)
    } else if use_wald {
        if slope_idx.is_empty() {
            (f64::NAN, 0.0)
        } else {
            let (w_stat, rank) = wald(&fit.b, &v, q, &slope_idx);
            (w_stat, rank as f64)
        }
    } else {
        (2.0 * (ll - ll_0), slope_idx.len() as f64)
    };
    let mut scalars = BTreeMap::new();
    put(&mut scalars, "rank", v_rank as f64);
    put(&mut scalars, "N", n_eff);
    put(
        &mut scalars,
        "ic",
        if q == 0 { -1.0 } else { fit.iterations as f64 },
    );
    put(&mut scalars, "k", (kx * eqs.len()) as f64);
    put(
        &mut scalars,
        "noconstant",
        if opts.noconstant { 1.0 } else { 0.0 },
    );
    put(
        &mut scalars,
        "consonly",
        if is_consonly { 1.0 } else { 0.0 },
    );
    put(&mut scalars, "k_dv", 1.0);
    put(
        &mut scalars,
        "converged",
        if fit.converged { 1.0 } else { 0.0 },
    );
    put(&mut scalars, "rc", 0.0);
    put(&mut scalars, "k_autoCns", ((kx - p) * eqs.len()) as f64);
    put(&mut scalars, "ll", ll);
    if !opts.noconstant {
        put(&mut scalars, "ll_0", ll_0);
    }
    put(&mut scalars, "df_m", df_m);
    if !(is_consonly && use_wald) {
        put(&mut scalars, "chi2", chi2);
        put(&mut scalars, "p", chi2_tail(df_m, chi2));
    }
    put(&mut scalars, "N_cd", 0.0);
    put(&mut scalars, "ibaseout", (base + 1) as f64);
    put(&mut scalars, "baseout", outs[base]);
    if legacy_v10 {
        put(&mut scalars, "k_eq_model", eqs.len() as f64);
        put(&mut scalars, "k_eform", eqs.len() as f64);
    } else {
        put(&mut scalars, "k_eq", outs.len() as f64);
        put(&mut scalars, "k_eq_model", outs.len() as f64);
        put(&mut scalars, "k_eq_base", (base + 1) as f64);
        put(&mut scalars, "k_eform", outs.len() as f64);
    }
    if !opts.noconstant {
        put(&mut scalars, "r2_p", 1.0 - ll / ll_0);
    }
    put(&mut scalars, "k_out", outs.len() as f64);
    if session.version_num() < 10.0 {
        put(&mut scalars, "k_cat", outs.len() as f64);
        put(&mut scalars, "basecat", outs[base]);
        put(&mut scalars, "ibasecat", (base + 1) as f64);
    }
    if let Some(g) = n_clust {
        put(&mut scalars, "N_clust", g as f64);
    }

    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "mlogit"),
            ("predict", "mlogit_p"),
            ("title", "Multinomial logistic regression"),
            ("chi2type", if use_wald { "Wald" } else { "LR" }),
            ("opt", "moptimize"),
            ("ml_method", if robust { "e2" } else { "d2" }),
            ("technique", opts.technique.name()),
            ("which", "max"),
            (
                "crittype",
                if robust || md.sample.weight_kind() == Some(WeightKind::Probability) {
                    "log pseudolikelihood"
                } else {
                    "log likelihood"
                },
            ),
            ("properties", "b V"),
            ("marginsnotok", "stdp stddp SCores"),
        ],
    );
    macros.insert("depvar".into(), md.depvar.clone());
    macros.insert("cmdline".into(), format!("mlogit {}", rest.trim()));
    let names: Vec<String> = eq_order.iter().map(|&j| eqname(j)).collect();
    macros.insert("eqnames".into(), names.join(" "));
    // Black-box Stata 19.5: `e(depvar_outcomes)` keeps the outcome values even when the
    // equations are named after value labels.
    let values: Vec<String> = outs.iter().map(|&o| fmt_value(o)).collect();
    macros.insert("depvar_outcomes".into(), values.join(" "));
    push_vce_macros(&mut macros, &vce);
    put_weight_macros(&mut macros, md.weight.as_ref());

    let mut extra = BTreeMap::new();
    extra.insert("out".to_string(), row_matrix(&outs));
    if session.version_num() < 10.0 {
        extra.insert("cat".to_string(), row_matrix(&outs));
    }
    if !legacy_v10 {
        let mut mlogit_omitted_cols = Vec::new();
        for (pos, &o) in eq_order.iter().enumerate() {
            if o == base {
                continue;
            }
            for c in 0..kx {
                if !cols.contains(&c) {
                    mlogit_omitted_cols.push(pos * kx + c);
                }
            }
        }
        if let Some(cns) = build_auto_cns_matrix(&mlogit_omitted_cols, &stripes) {
            extra.insert("Cns".to_string(), cns);
        }
        if robust {
            // Black-box Stata 19.5: `mlogit` `e(V_modelbased)` uses un-omitted covariate column names
            // in the base block and empty equation names on the base block (and across all blocks when
            // the base outcome is first in `eq_order`).
            let base_first = eq_order.first() == Some(&base);
            let mut vmb_stripes = Vec::with_capacity(k_total);
            for &j in &eq_order {
                let eq = if base_first || j == base {
                    String::new()
                } else {
                    eqname(j)
                };
                for col in &md.expanded.spec.columns {
                    vmb_stripes.push((eq.clone(), col.stripe.1.clone()));
                }
            }
            extra.insert(
                "V_modelbased".to_string(),
                build_v_modelbased_matrix(&v_oim, &solver_cols, k_total, &vmb_stripes),
            );
        }
    }
    let result = EstimationResult {
        cmd: "mlogit".to_string(),
        depvar: md.depvar.clone(),
        title: "Multinomial logistic regression".to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices: extra,
        esample: md.sample.kept_mask(),
        design,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Logistic,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    let display = crate::estimation::result::DisplayOptions {
        eform: opts.eform,
        ..Default::default()
    };
    result.publish_owned_with_display(session, opts.level, display)
}

/// Build Stata's `e(Cns)` auto-constraint matrix (`n_cns x (k_total + 1)`) for omitted/base
/// columns (`k_autoCns > 0`), with column stripes matching `e(b)` plus `_Cns:_r`.
fn build_auto_cns_matrix(
    omitted_cols: &[usize],
    stripes: &[(String, String)],
) -> Option<crate::session::StataMatrix> {
    if omitted_cols.is_empty() {
        return None;
    }
    let n_cns = omitted_cols.len();
    let cns_cols = stripes.len() + 1;
    let mut vals = vec![0.0; n_cns * cns_cols];
    for (r, &col_idx) in omitted_cols.iter().enumerate() {
        vals[r * cns_cols + col_idx] = 1.0;
    }
    let mut col_stripes = stripes.to_vec();
    col_stripes.push(("_Cns".to_string(), "_r".to_string()));
    Some(crate::session::StataMatrix::new(
        n_cns,
        cns_cols,
        (1..=n_cns)
            .map(|i| (String::new(), format!("r{i}")))
            .collect(),
        col_stripes,
        vals.into_iter()
            .map(crate::session::MatrixCell::Finite)
            .collect(),
    ))
}

/// Embed the OIM covariance matrix (`v_oim`, solver-space) into full `e(b)` stripe coordinates
/// as Stata's `e(V_modelbased)` under robust / clustered VCEs.
fn build_v_modelbased_matrix(
    v_oim: &[f64],
    solver_cols: &[usize],
    k_total: usize,
    stripes: &[(String, String)],
) -> crate::session::StataMatrix {
    let p = solver_cols.len();
    let mut vmb = vec![0.0; k_total * k_total];
    for (a, &ca) in solver_cols.iter().enumerate() {
        for (c, &cc) in solver_cols.iter().enumerate() {
            vmb[ca * k_total + cc] = v_oim[a * p + c];
        }
    }
    crate::session::StataMatrix::new(
        k_total,
        k_total,
        stripes.to_vec(),
        stripes.to_vec(),
        vmb.into_iter()
            .map(crate::session::MatrixCell::Finite)
            .collect(),
    )
}

// ---------------------------------------------------------------------------------------------
// predict
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiscreteStat {
    Pr,
    Xb,
    Stdp,
}

fn est_row_values(est: &EstimationResult, name: &str) -> Vec<f64> {
    est.extra_matrices
        .get(name)
        .map(|m| {
            m.values
                .iter()
                .map(|c| match c {
                    crate::session::MatrixCell::Finite(v) => *v,
                    crate::session::MatrixCell::Missing(_) => f64::NAN,
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Equation names of the `mlogit` outcomes (black-box Stata 19.5): the outcome's value label
/// when it has a non-empty one, with every character that is not a (Unicode) letter, digit or
/// `_` replaced by `_` and truncated to 32 characters; otherwise the outcome value. A name that
/// repeats an earlier outcome's becomes `_eq_<k>` (`k` the 1-based outcome index).
pub(crate) fn mlogit_equation_names(
    session: &StataSession,
    depvar: &str,
    outs: &[f64],
) -> Vec<String> {
    let ds = session.dataset();
    let labels = ds
        .variable(depvar)
        .and_then(|v| v.value_label_name.as_deref())
        .and_then(|name| ds.value_labels().get(name));
    let mut names: Vec<String> = Vec::with_capacity(outs.len());
    for (j, &o) in outs.iter().enumerate() {
        let label = labels
            .filter(|_| o.fract() == 0.0 && o >= f64::from(i32::MIN) && o <= f64::from(i32::MAX))
            .and_then(|map| map.get(&(o as i32)))
            .filter(|text| !text.is_empty());
        let name = match label {
            Some(text) => text
                .chars()
                .map(|c| {
                    if c.is_alphanumeric() || c == '_' {
                        c
                    } else {
                        '_'
                    }
                })
                .take(32)
                .collect(),
            None => fmt_value(o),
        };
        let name = if names.contains(&name) {
            format!("_eq_{}", j + 1)
        } else {
            name
        };
        names.push(name);
    }
    names
}

/// Resolve `outcome(#k)` / `outcome(value)` / `outcome(eqname)` (an `e(eqnames)` entry, e.g. a
/// value-label equation name) to an outcome index.
///
/// Black-box Stata 19.5: the argument may be double-quoted (`outcome("Middle")`, `"#2"`,
/// `" Middle"` all work: quotes and surrounding blanks are stripped); a number (quoted or not)
/// only ever matches an outcome VALUE, never an equation name that looks numeric (with a value
/// label `3 "42"`, `outcome(42)` and `outcome("42")` are `r(303)`); equation names match
/// exactly (case-sensitive).
fn resolve_outcome(
    raw: &str,
    outs: &[f64],
    eqnames: Option<&str>,
    missing_rc: i32,
    legacy_omitted_base: Option<usize>,
    depvar_vlab: Option<&std::collections::BTreeMap<i32, String>>,
) -> Result<usize, SessionError> {
    let mut t = raw.trim();
    if let Some(inner) = t
        .strip_prefix("`\"")
        .and_then(|s| s.strip_suffix("\"'"))
        .or_else(|| t.strip_prefix('"').and_then(|s| s.strip_suffix('"')))
    {
        t = inner.trim();
    }
    if let Some(k) = t.strip_prefix('#') {
        let k: usize = k
            .trim()
            .parse()
            .map_err(|_| SessionError::syntax(format!("outcome({t}) invalid")))?;
        if let Some(base_i) = legacy_omitted_base {
            // Black-box Stata 19.5: under legacy `version < 11: mlogit`, `e(b)` holds only the
            // `K - 1` non-base equations, so `#k` indexes the k-th non-base equation (1-based)
            // and `#K` returns r(303).
            if k == 0 {
                return Err(SessionError::runtime(
                    missing_rc,
                    format!("there is no outcome #{k}"),
                ));
            }
            return (0..outs.len())
                .filter(|&j| j != base_i)
                .nth(k - 1)
                .ok_or_else(|| {
                    SessionError::runtime(missing_rc, format!("there is no outcome #{k}"))
                });
        }
        if k == 0 || k > outs.len() {
            return Err(SessionError::runtime(
                missing_rc,
                format!("there is no outcome #{k}"),
            ));
        }
        return Ok(k - 1);
    }
    let numeric_like = t
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_digit() || matches!(c, '-' | '+' | '.'));
    if numeric_like && let Ok(v) = t.parse::<f64>() {
        return outs
            .iter()
            .position(|&o| o == v)
            .ok_or_else(|| SessionError::runtime(missing_rc, format!("outcome {t} not found")));
    }
    if let Some(base_i) = legacy_omitted_base {
        // Black-box Stata 19.5: under legacy `version < 11: mlogit` with value labels attached,
        // `outcome(label)` matches ONLY exact value labels (including spaces, e.g. `"low inc"`,
        // and the omitted base label `"mid"`), rejecting underscore-sanitized equation names like
        // `low_inc` with r(303).
        if let Some(vlab) = depvar_vlab {
            if let Some(idx) = outs.iter().position(|&o| {
                o.fract() == 0.0 && vlab.get(&(o as i32)).is_some_and(|lbl| lbl == t)
            }) {
                return Ok(idx);
            }
            return Err(SessionError::runtime(
                missing_rc,
                format!("outcome {t} not found"),
            ));
        }
        if let Some(idx) = eqnames
            .and_then(|names| names.split_whitespace().position(|name| name == t))
            .and_then(|pos| (0..outs.len()).filter(|&j| j != base_i).nth(pos))
        {
            return Ok(idx);
        }
        return Err(SessionError::runtime(
            missing_rc,
            format!("outcome {t} not found"),
        ));
    }
    if let Some(idx) = eqnames
        .and_then(|names| names.split_whitespace().position(|name| name == t))
        .filter(|&j| j < outs.len())
    {
        return Ok(idx);
    }
    Err(SessionError::runtime(
        missing_rc,
        format!("outcome {t} not found"),
    ))
}

/// `predict` after `ologit`, `oprobit` and `mlogit`.
#[allow(clippy::too_many_lines)]
pub(crate) fn predict_discrete(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    let is_mlogit = est.cmd == "mlogit";
    let outs = est_row_values(est, if is_mlogit { "out" } else { "cat" });
    let (main_raw, opts_raw) = split_options(rest);
    let mut stat: Option<DiscreteStat> = None;
    let mut outcome: Option<String> = None;
    let mut nooffset = false;
    for opt in split_option_tokens(opts_raw) {
        // Black-box Stata 19.5: `predict` after `mlogit`/`ologit`/`oprobit` matches option names
        // case-sensitively (`OUTCOME()` is r(198)), rejects arguments on flag statistics (`pr(x)`
        // is r(198)), and rejects duplicate statistics (`pr pr`, `xb xb`, `stdp stdp` -> r(198)).
        let rn = opt.name.as_str();
        let s = if rn == "pr" || rn == "p" {
            opt.no_arg()?;
            Some(DiscreteStat::Pr)
        } else if rn == "xb" {
            opt.no_arg()?;
            Some(DiscreteStat::Xb)
        } else if rn == "stdp" {
            opt.no_arg()?;
            Some(DiscreteStat::Stdp)
        } else if abbrev(rn, "outcome", 2) && opt.arg.is_some() {
            if outcome.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option outcome() specified more than once",
                ));
            }
            outcome = opt.arg.clone();
            None
        } else if abbrev(rn, "nooffset", 5) && !is_mlogit {
            if opt.arg.is_some() || nooffset {
                return Err(SessionError::runtime(
                    198,
                    "option nooffset invalid or specified more than once",
                ));
            }
            nooffset = true;
            None
        } else if abbrev(rn, "scores", 2) || rn == "stddp" {
            return Err(SessionError::not_implemented(format!(
                "predict, {} after {} is not implemented",
                opt.name, est.cmd
            )));
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        };
        if let Some(s) = s {
            if stat.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "only one statistic may be specified",
                ));
            }
            stat = Some(s);
        }
    }
    let stat = stat.unwrap_or(DiscreteStat::Pr);
    // Black-box Stata 19.5: `outcome()` with `xb`/`stdp` is `r(198)` after the ordered models.
    if !is_mlogit && outcome.is_some() && stat != DiscreteStat::Pr {
        return Err(SessionError::runtime(
            198,
            "outcome() not allowed with xb or stdp",
        ));
    }
    let legacy_omitted_base = if is_mlogit {
        let mut distinct_eqs: Vec<&str> = Vec::new();
        for (eq, _) in &est.stripes {
            if distinct_eqs.last().copied() != Some(eq.as_str()) {
                distinct_eqs.push(eq.as_str());
            }
        }
        if distinct_eqs.len() + 1 == outs.len() {
            let ibase = est
                .scalars
                .get("ibaseout")
                .or_else(|| est.scalars.get("ibasecat"))
                .and_then(|s| match s {
                    crate::session::StataScalar::Float(v) => Some(*v as usize),
                    _ => None,
                })
                .and_then(|k| k.checked_sub(1))
                .filter(|&i| i < outs.len())
                .unwrap_or(0);
            Some(ibase)
        } else {
            None
        }
    } else {
        None
    };
    let depvar_vlab = session
        .dataset()
        .variable(&est.depvar)
        .and_then(|v| v.value_label_name.as_deref())
        .and_then(|ln| session.dataset().value_labels().get(ln));
    let missing_rc = if is_mlogit { 303 } else { 111 };
    let outcome_idx = match &outcome {
        Some(raw) => Some(resolve_outcome(
            raw,
            &outs,
            if is_mlogit {
                est.macros.get("eqnames").map(String::as_str)
            } else {
                None
            },
            missing_rc,
            legacy_omitted_base,
            depvar_vlab,
        )?),
        None => None,
    };
    // Black-box Stata 19.5: under legacy `version < 11: mlogit`, `predict, xb` and `predict, stdp`
    // without `outcome()` return r(198) before creating any variables.
    if is_mlogit
        && legacy_omitted_base.is_some()
        && matches!(stat, DiscreteStat::Xb | DiscreteStat::Stdp)
        && outcome_idx.is_none()
    {
        return Err(SessionError::runtime(
            198,
            "outcome() required with xb or stdp after legacy mlogit",
        ));
    }
    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let default_type = session.default_numeric_type();
    let stub_count = if stat == DiscreteStat::Pr && outcome_idx.is_none() {
        outs.len()
    } else {
        1
    };
    let targets = parse_predict_targets(session, &head, stub_count, default_type)?;
    let nvars = targets.vars.len();
    // Which outcomes each new variable holds.
    let outcomes: Vec<usize> = if stat == DiscreteStat::Pr && outcome_idx.is_none() {
        if nvars == 1 {
            if is_mlogit && legacy_omitted_base.is_some() {
                // Black-box Stata 19.5: under legacy `version < 11: mlogit`, single-variable
                // `predict p, pr` without `outcome()` returns r(102).
                return Err(SessionError::runtime(102, "too few variables specified"));
            }
            vec![0]
        } else if nvars < outs.len() {
            return Err(SessionError::runtime(102, "too few variables specified"));
        } else if nvars > outs.len() {
            return Err(SessionError::runtime(103, "too many variables specified"));
        } else {
            (0..outs.len()).collect()
        }
    } else {
        if nvars > 1 {
            return Err(SessionError::runtime(103, "too many variables specified"));
        }
        vec![outcome_idx.unwrap_or(0)]
    };

    est.design.validate_variables_present(session.dataset())?;
    let offset_var = if nooffset {
        None
    } else {
        est.macros.get("offset").cloned()
    };
    let link = if est.cmd == "oprobit" {
        OrderedLink::Probit
    } else {
        OrderedLink::Logit
    };
    let k_total = est.stripes.len();
    // Equation column ranges (handles both modern `mlogit` with `outs.len()` equations and
    // legacy `version < 11` `mlogit` whose `e(b)` omits the base outcome equation).
    let (kx, eq_width, mlogit_eq_slots) = if is_mlogit {
        let mut distinct_eqs: Vec<&str> = Vec::new();
        for (eq, _) in &est.stripes {
            if !distinct_eqs.contains(&eq.as_str()) {
                distinct_eqs.push(eq.as_str());
            }
        }
        let n_eq = distinct_eqs.len().max(1);
        let legacy_no_base = n_eq + 1 == outs.len();
        let base_idx = est
            .scalars
            .get("ibaseout")
            .or_else(|| est.scalars.get("ibasecat"))
            .and_then(|s| match s {
                crate::session::StataScalar::Float(v) if v.is_finite() => {
                    Some((*v as usize).saturating_sub(1))
                }
                _ => None,
            })
            .unwrap_or(0)
            .min(outs.len().saturating_sub(1));
        let slots: Vec<Option<usize>> = (0..outs.len())
            .map(|j| {
                if !legacy_no_base {
                    Some(j)
                } else if j == base_idx {
                    None
                } else if j < base_idx {
                    Some(j)
                } else {
                    Some(j - 1)
                }
            })
            .collect();
        (0, k_total / n_eq, slots)
    } else {
        // Handles both modern Stata 11+ (`/:cut#`) and legacy `version < 11` (`cut#:_cons`) stripes.
        (
            k_total.saturating_sub(outs.len().saturating_sub(1)),
            0,
            Vec::new(),
        )
    };
    let n_obs = session.dataset().n_obs();
    let mut values: Vec<Vec<Option<f64>>> = vec![vec![None; n_obs]; nvars];
    let ds = session.dataset();
    let offset = (offset_var.as_deref()).map(|name| ds.variable(name).map(StataVariable::data));
    // The columns of each linear prediction, and none for a base outcome without an equation.
    let equations: Vec<Option<Range<usize>>> = if is_mlogit {
        let slots = mlogit_eq_slots.iter();
        slots
            .map(|slot| slot.map(|slot| slot * eq_width..(slot + 1) * eq_width))
            .collect()
    } else {
        vec![Some(0..kx)]
    };
    let rows_of = |columns: &Range<usize>| {
        XbRows::of_columns(&est.design, session.dataset(), &est.b, columns.clone())
    };
    let mut rows: Vec<Option<XbRows<'_>>> = (equations.iter())
        .map(|columns| columns.as_ref().map(rows_of))
        .collect();
    let mut etas = vec![0.0; equations.len()];
    let covariance = Covariance::new(&est.v, k_total);
    let mut x = Vec::new();
    // `x_i' V x_i` of an equation, `None` without one.
    let mut variance = |rows: &mut [Option<XbRows<'_>>], equation: usize, row: usize| {
        let (Some(rows), Some(columns)) = (&mut rows[equation], &equations[equation]) else {
            return Ok::<_, SessionError>(None);
        };
        rows.nonzeros(row, &mut x)?;
        let columns: Vec<usize> = columns.clone().collect();
        Ok(Some(covariance.quad_form(&x, &columns).max(0.0)))
    };
    'rows: for (row, &active) in mask.iter().enumerate() {
        if !active {
            continue;
        }
        // The whole design decides whether a row is missing, so all equations are or none.
        for (rows, eta) in rows.iter_mut().zip(&mut etas) {
            if let Some(rows) = rows {
                match rows.get(row)? {
                    Some(xb) => *eta = xb,
                    None => continue 'rows,
                }
            }
        }
        let off = match offset {
            Some(data) => match data.and_then(|data| data.get_num(row)) {
                Some(StataNum::Finite(v)) => v,
                _ => continue,
            },
            None => 0.0,
        };
        if is_mlogit {
            match stat {
                DiscreteStat::Pr => {
                    let m = etas.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let denom: f64 = etas.iter().map(|e| (e - m).exp()).sum();
                    for (vi, &j) in outcomes.iter().enumerate() {
                        values[vi][row] = Some((etas[j] - m).exp() / denom);
                    }
                }
                DiscreteStat::Xb => values[0][row] = Some(etas[outcomes[0]]),
                DiscreteStat::Stdp => {
                    let variance = variance(&mut rows, outcomes[0], row)?;
                    values[0][row] = Some(variance.map_or(0.0, f64::sqrt));
                }
            }
        } else {
            let xb = etas[0] + off;
            match stat {
                DiscreteStat::Pr => {
                    let cuts = &est.b[kx..];
                    for (vi, &j) in outcomes.iter().enumerate() {
                        let a = if j < cuts.len() {
                            cuts[j] - xb
                        } else {
                            f64::INFINITY
                        };
                        let lo = if j > 0 {
                            cuts[j - 1] - xb
                        } else {
                            f64::NEG_INFINITY
                        };
                        values[vi][row] = Some(link.interval(a, lo));
                    }
                }
                DiscreteStat::Xb => values[0][row] = Some(xb),
                DiscreteStat::Stdp => {
                    let variance = variance(&mut rows, 0, row)?;
                    values[0][row] = Some(variance.map_or(0.0, f64::sqrt));
                }
            }
        }
    }
    drop(rows);
    let depvar = &est.depvar;
    for (vi, (name, ty)) in targets.vars.iter().enumerate() {
        let j = outcomes[vi];
        let label = match (stat, is_mlogit) {
            (DiscreteStat::Pr, _) => format!("Pr({depvar}=={})", fmt_value(outs[j])),
            (DiscreteStat::Xb, false) => "Linear prediction (cutpoints excluded)".to_string(),
            (DiscreteStat::Stdp, false) => {
                "S.E. of linear prediction (cutpoints excluded)".to_string()
            }
            (DiscreteStat::Xb, true) => {
                format!("Linear prediction, {depvar}=={}", fmt_value(outs[j]))
            }
            (DiscreteStat::Stdp, true) => {
                format!(
                    "S.E. of linear prediction, {depvar}=={}",
                    fmt_value(outs[j])
                )
            }
        };
        let ty: StataStorageType = *ty;
        add_prediction_variable(session, name, ty, &values[vi], &label)?;
    }
    if !is_mlogit && stat == DiscreteStat::Pr {
        session.r_returns_mut().clear();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimation::product_factor::{SECOND_RUNS, has_fused_instructions};
    use crate::session::StataScalar;

    #[test]
    fn ordered_interval_is_accurate_in_both_tails() {
        let l = OrderedLink::Logit;
        let p = l.interval(40.0, 39.0);
        let exact = (-39.0f64).exp() / (1.0 + (-39.0f64).exp())
            - (-40.0f64).exp() / (1.0 + (-40.0f64).exp());
        assert!((p - exact).abs() / exact < 1e-12);
        let q = OrderedLink::Probit.interval(f64::INFINITY, -1.0);
        assert!((q - std_normal().cdf(1.0)).abs() < 1e-15);
    }

    /// `f'(z)` as a product of densities and tails evaluated separately.
    fn dpdf(link: OrderedLink, z: f64) -> f64 {
        if !z.is_finite() {
            return 0.0;
        }
        match link {
            OrderedLink::Logit => link.pdf(z) * (link.cdf(-z) - link.cdf(z)),
            OrderedLink::Probit => -z * std_normal().pdf(z),
        }
    }

    #[test]
    fn link_pieces_match_separate_evaluations_bit_for_bit() {
        let inf = f64::INFINITY;
        let points = [
            -inf,
            -800.0,
            -40.0,
            -2.5,
            -1e-9,
            -0.0,
            0.0,
            1e-9,
            0.7,
            3.0,
            38.0,
            745.0,
            inf,
            f64::NAN,
        ];
        for link in [OrderedLink::Logit, OrderedLink::Probit] {
            for a in points {
                let mut together = [0.0; 14];
                link.intervals(&[a; 14], &points, &mut together);
                for (b, p) in points.into_iter().zip(together) {
                    let alone = link.interval(a, b);
                    assert!(
                        p.to_bits() == alone.to_bits() || (p.is_nan() && alone.is_nan()),
                        "{link:?} a={a} b={b}: {p} vs {alone}"
                    );
                    let old = [
                        link.interval(a, b),
                        link.pdf(a),
                        link.pdf(b),
                        dpdf(link, a),
                        dpdf(link, b),
                    ];
                    let (p, fa, fb, da, db) = link.pieces(a, b);
                    for (x, y) in old.into_iter().zip([p, fa, fb, da, db]) {
                        assert!(
                            x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
                            "{link:?} a={a} b={b}: {x} vs {y}"
                        );
                    }
                }
            }
        }
    }

    /// The loop over all `k (k + 1) / 2` cells per row that [`OrderedProblem::derivs`] replaces.
    fn dense_derivs(prob: &OrderedProblem, b: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
        let (k, p) = (prob.k, prob.dim());
        let (mut ll, mut grad, mut h) = (0.0, vec![0.0; p], vec![0.0; p * p]);
        for i in (0..prob.n()).filter(|&i| prob.w[i] > 0.0) {
            let (w, o, j) = (prob.w[i], prob.obs(i, b), prob.yidx[i]);
            ll += w * o.ln_p;
            let xi = &prob.x[i * k..(i + 1) * k];
            let d_eta = -(o.l_a + o.l_b);
            let h_ee = o.l_aa + 2.0 * o.l_ab + o.l_bb;
            for a in 0..k {
                grad[a] += w * d_eta * xi[a];
                for c in 0..=a {
                    h[a * p + c] += w * h_ee * xi[a] * xi[c];
                }
            }
            if j < prob.ncut {
                grad[k + j] += w * o.l_a;
                h[(k + j) * p + k + j] += w * o.l_aa;
                for a in 0..k {
                    h[(k + j) * p + a] += w * -(o.l_aa + o.l_ab) * xi[a];
                }
            }
            if j > 0 {
                grad[k + j - 1] += w * o.l_b;
                h[(k + j - 1) * p + k + j - 1] += w * o.l_bb;
                for a in 0..k {
                    h[(k + j - 1) * p + a] += w * -(o.l_ab + o.l_bb) * xi[a];
                }
                if j < prob.ncut {
                    h[(k + j) * p + k + j - 1] += w * o.l_ab;
                }
            }
        }
        let cell = |r: usize, c: usize| -h[r.max(c) * p + r.min(c)];
        let neg_h = (0..p * p).map(|i| cell(i / p, i % p)).collect();
        (ll, grad, neg_h)
    }

    #[test]
    fn ordered_derivs_match_the_dense_loop_bit_for_bit() {
        let n = 2 * ROW_BLOCK + 61;
        for link in [OrderedLink::Logit, OrderedLink::Probit] {
            // Rows with few, about half and all columns nonzero; then non-finite numbers and a
            // regressor whose product with the weight overflows.
            for (k, keep, odd) in [
                (0, 1, None),
                (1, 1, None),
                (9, 5, None),
                (9, 2, None),
                (6, 1, None),
                (6, 3, Some(f64::INFINITY)),
                (6, 3, Some(f64::NAN)),
                (6, 3, Some(1e300)),
            ] {
                let mut prob = OrderedProblem {
                    link,
                    x: (0..n * k)
                        .map(|i| match i * 7 % 11 {
                            r if r % keep == 0 => (i as f64 * 0.77).sin(),
                            r if r % 2 == 0 => -0.0,
                            _ => 0.0,
                        })
                        .collect(),
                    yidx: (0..n).map(|i| i * i % 4).collect(),
                    w: (0..n).map(|i| [1.0, 0.0, 1e10, 0.3][i % 4]).collect(),
                    off: (0..n).map(|i| (i % 3) as f64 * 0.1).collect(),
                    k,
                    ncut: 3,
                };
                let mut b: Vec<f64> = (0..k).map(|a| 0.4 - 0.13 * a as f64).collect();
                b.extend([-0.9, 0.0, 1.1]);
                let mut points = vec![b.clone()];
                if let Some(v) = odd {
                    prob.x[2 * k + 3] = v;
                    points.extend([b.clone(), b.clone()]);
                    points[1][1] = v;
                    points[2][3] = 0.0;
                }
                for b in points {
                    let mut rows = (0..n).filter(|&i| prob.w[i] > 0.0);
                    let ll = rows.try_fold(0.0, |ll, i| {
                        let (upper, lower) = prob.bounds(i, &b);
                        let p = link.interval(upper, lower);
                        (lower < upper && p > 0.0).then(|| ll + prob.w[i] * p.ln())
                    });
                    let ll = ll.unwrap_or(f64::NEG_INFINITY);
                    assert_eq!(prob.loglik(&b).to_bits(), ll.to_bits());
                    let (ll, grad, neg_h) = dense_derivs(&prob, &b);
                    let new = prob.derivs(&b);
                    let old = [&[ll], &grad[..], &neg_h].concat();
                    let new = [&[new.ll], &new.grad[..], &new.neg_h].concat();
                    for (i, (x, y)) in old.iter().zip(&new).enumerate() {
                        assert!(
                            x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
                            "{link:?} k={k} keep={keep} odd={odd:?} [{i}]: {x} vs {y}"
                        );
                    }
                }
            }
        }
    }

    /// The probabilities of the equations of `mlogit` for one row, and `ln(1 + sum of exp(eta))`.
    fn one_row(etas: &[f64]) -> (Vec<f64>, f64) {
        let m = etas.iter().copied().fold(0.0f64, f64::max);
        let denom = (-m).exp() + etas.iter().map(|e| (e - m).exp()).sum::<f64>();
        let lse = m + denom.ln();
        (etas.iter().map(|e| (e - lse).exp()).collect(), lse)
    }

    #[test]
    fn blocks_of_mlogit_match_the_rule_for_one_row_bit_for_bit() {
        let few = (3, vec![0, 2, 3], 1);
        let long = (11, vec![0, 1, 3], 1);
        let many = (3, (1..8).collect(), 1);
        for (p, eqs, every) in [few, long, many, (9, (0..6).collect(), 4)] {
            mlogit_matches_the_rule_for_one_row(p, &eqs, every);
        }
    }

    /// `every`: one of so many entries is not zero.
    fn mlogit_matches_the_rule_for_one_row(p: usize, eqs: &[usize], every: usize) {
        let n = 2 * ROW_BLOCK + 61;
        let q = p * eqs.len();
        let entry =
            |i: usize| f64::from(u8::from(i.is_multiple_of(every))) * (i as f64 * 0.77).sin();
        let mut x: Vec<f64> = (0..n * p).map(entry).collect();
        // Indices whose exponentials overflow or vanish, and a missing one.
        for (row, size) in [
            (3, 900.0),
            (4, -900.0),
            (ROW_BLOCK, 40.0),
            (n - 1, f64::NAN),
        ] {
            x[row * p] = size;
        }
        for used in [n, n - 1, ROW_BLOCK, 7] {
            let prob = MlogitProblem {
                x: if every == 1 {
                    DesignRows::all(&x[..used * p], used, p)
                } else {
                    DesignRows::nonzero_of(&x[..used * p], used, p)
                },
                p,
                yidx: (0..used).map(|i| i * i % 11 % (eqs.len() + 1)).collect(),
                w: (0..used).map(|i| [1.0, 0.0, 1e10, 0.3][i % 4]).collect(),
                eqs: eqs.to_vec(),
            };
            let b: Vec<f64> = (0..q).map(|a| 0.9 - 0.23 * a as f64).collect();
            let (mut grad, mut neg_h) = (vec![0.0; q], vec![0.0; q * q]);
            let (mut terms, mut scores) = (Vec::new(), Vec::new());
            for (i, xi) in x[..used * p].chunks(p).enumerate() {
                let index = |b: &[f64]| xi.iter().zip(b).map(|(x, b)| x * b).sum::<f64>();
                let etas: Vec<f64> = b.chunks(p).map(index).collect();
                let (probs, lse) = one_row(&etas);
                let own = eqs.iter().position(|&o| o == prob.yidx[i]);
                terms.push(prob.w[i] * own.map_or(-lse, |e| etas[e] - lse));
                let r = |e: usize| f64::from(u8::from(own == Some(e))) - probs[e];
                for a in 0..q {
                    let (e, x_a) = (a / p, xi[a % p]);
                    scores.push(r(e) * x_a);
                    grad[a] += prob.w[i] * r(e) * x_a;
                    // The upper triangle is a copy of the lower one.
                    for c in 0..=a {
                        let f = c / p;
                        let same = f64::from(u8::from(e == f));
                        let coef = prob.w[i] * probs[e] * (same - probs[f]);
                        if coef != 0.0 {
                            neg_h[a * q + c] += coef * x_a * xi[c % p];
                            neg_h[c * q + a] = neg_h[a * q + c];
                        }
                    }
                }
            }
            let new = prob.derivs(&b);
            let old = [
                &[terms.iter().sum(), terms.iter().fold(0.0, |a, t| a + t)],
                &grad[..],
            ];
            let new_ll = [prob.loglik(&b), new.ll];
            let new_scores = prob.scores(&b);
            let new_scores: Vec<f64> = (0..used).flat_map(|i| new_scores.row(i).to_vec()).collect();
            let old = [&old.concat()[..], &scores, &neg_h].concat();
            let new = [&new_ll, &new.grad[..], &new_scores, &new.neg_h].concat();
            for (i, (x, y)) in old.iter().zip(&new).enumerate() {
                // Scores without their zeros have no `-0`.
                let zeros = every > 1 && *x == 0.0 && *y == 0.0;
                assert!(
                    x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()) || zeros,
                    "{used} rows [{i}]: {x} vs {y}"
                );
            }
        }
    }

    #[test]
    fn categorize_orders_outcomes() {
        let (c, idx) = categorize(&[3.0, 1.0, 5.0, 1.0]);
        assert_eq!(c, vec![1.0, 3.0, 5.0]);
        assert_eq!(idx, vec![1, 0, 2, 0]);
    }

    /// Data for `script`: 3,000 rows in 300 groups `g`, the outcome `o` from 1 to 3 and the count `c`.
    fn session_with_groups(script: &str) -> StataSession {
        let mut session = StataSession::new(".");
        let data = "set seed 7
            set obs 3000
            gen int g = 1 + mod(_n - 1, 300)
            gen double x = rnormal()
            gen double index = x / 2 + sin(g) / 3
            gen byte o = 1 + (index + rlogistic() > -0.6) + (index + rlogistic() > 1)
            gen int c = rpoisson(2 * exp(index) * rgamma(2, 0.5))";
        for line in data.lines().chain(script.lines()) {
            session.run_script(&format!("{}\n", line.trim())).unwrap();
        }
        session
    }

    #[test]
    fn a_fit_that_would_start_again_does_not_begin_with_blocks() {
        let second_runs = |script: &str| {
            let before = SECOND_RUNS.get();
            session_with_groups(script);
            SECOND_RUNS.get() - before
        };
        for command in ["ologit o", "oprobit o"] {
            let fit = |change: &str, terms: &str| {
                second_runs(&format!("{change}\n{command} x {terms}\n"))
            };
            assert_eq!(fit("", "i.g"), 0, "{command}");
            // Clusters of whole groups, and others.
            let clusters = |k: &str| fit(&format!("gen s = mod({k}, 30)"), "i.g, vce(cluster s)");
            assert_eq!(clusters("g"), 0, "{command}");
            assert_eq!(clusters("_n + g"), 0, "{command}");
            // All rows of a base level with the lowest outcome, or the highest.
            assert_eq!(fit("replace o = 1 if g == 1", "i.g"), 0, "{command}");
            assert_eq!(fit("replace o = 3 if g == 5", "ib5.g"), 0, "{command}");
            let year = "gen t = mod(_n, 7)\nreplace o = 1 if t == 0";
            assert_eq!(fit(year, "i.g i.t"), 0, "{command}");
        }
        assert_eq!(
            second_runs("gen s = mod(g, 30)\nnbreg c x i.g, vce(cluster s)"),
            0
        );
    }

    #[test]
    fn a_command_that_starts_again_keeps_the_rows_of_its_condition() {
        // A base level without a single count.
        let before = SECOND_RUNS.get();
        let session = session_with_groups(
            "replace c = 0 if g == 1
            gen s = cond(_n == 1, \"cat\", \"dog\")
            scalar found = regexm(\"seed\", \"(seed)\")
            poisson c x i.g if _n > 1 | (regexs(1) == \"seed\" & regexm(s, \"(cat)\"))",
        );
        let again = usize::from(has_fused_instructions());
        assert_eq!(SECOND_RUNS.get() - before, again);
        let n = session.e_returns().get_scalar("N").cloned();
        assert_eq!(n, Some(StataScalar::from_f64(3_000.0)));
    }
}
