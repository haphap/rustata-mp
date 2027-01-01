//! Pure-Rust `ivregress 2sls|liml|gmm`, black-box verified against StataNow/SE 19.5,
//! plus the shared linear-model `predict` used by `ivregress` and `newey` and the kernel-weighted
//! HAC long-run sum shared with `newey`.
//!
//! - Syntax: `ivregress estimator depvar [exog] (endog = excluded) [if] [in] [weight] [, ...]`
//!   with `[fw|aw|pw|iw]` (`[aw]` / `[pw]` normalised to sum to `N`), `noconstant`, `small`,
//!   `vce(unadjusted|robust|cluster var|hac kernel #)`, `perfect`, `first` (display only), and
//!   for `gmm` `wmatrix(robust|cluster var|unadjusted|hac kernel #)`.
//! - `2sls` / `liml` share the k-class solution `b = [(1-k) X'WX + k X'P_Z X]^{-1} [(1-k) X'Wy +
//!   k X'P_Z y]` (`k = 1` for 2SLS, the smallest LIML eigenvalue otherwise); the model-based
//!   variance is `s^2 A^{-1}` with `s^2 = RSS / N` (`/ (N - k)` with `small`), and the robust /
//!   cluster / HAC sandwiches use the k-class instruments `(1-k) x_i + k xhat_i`.
//! - `gmm` is two-step efficient GMM from 2SLS residuals, posting `e(J)`, `e(W)` and `e(S)`.
//! - Unimplemented valid options (`igmm`, `center`, `vce(bootstrap|jackknife)`, `hac
//!   quadraticspectral`, automatic HAC lags) are `_rc = 199`.

use std::collections::{BTreeMap, HashMap};

use crate::commands::split_options;
use crate::dataset::StataNum;
use crate::dataset::ts_ops::{materialize_ts_columns, with_ts_columns};
use crate::estimation::estat::trunc_iweight_sum;
use crate::estimation::factor::{
    UnseenLevelPolicy, expand_design_matrix, expand_plain_wildcards, parse_factor_varlist,
};
use crate::estimation::ml_common::{
    ModelDataSpec, VceSpec, abbrev, build_model_data, cluster_groups, cross, cross_vec,
    cross_with_threads, embed, invert_sym, matmul, put, put_macros, put_weight_macros,
    screen_class, screen_collinear_with_threads, sym_eigen, sym_ginv, transpose, wald, wald_invsym,
};
use crate::estimation::predict::{
    add_prediction_variable, parse_predict_targets, predict_head_and_mask,
};
use crate::estimation::result::{EstimationResult, PredictionLink, replay_table};
use crate::estimation::sample::WeightKind;
use crate::estimation::timeseries::{
    kept_panels, not_one_panel, panel_numbers, time_not_set, tsset_names,
};
use crate::runtime::ado_loader::split_option_tokens;
use crate::session::{MatrixCell, SessionError, StataMatrix, StataMissing, StataSession};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IvEstimator {
    Tsls,
    Liml,
    Gmm,
}

impl IvEstimator {
    fn name(self) -> &'static str {
        match self {
            Self::Tsls => "2sls",
            Self::Liml => "liml",
            Self::Gmm => "gmm",
        }
    }
}

/// Variance / weight-matrix specification of the moment covariance.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum MomentSpec {
    Unadjusted,
    Robust,
    Cluster(String),
    Hac { kernel: String, lags: usize },
}

impl MomentSpec {
    fn macro_text(&self) -> String {
        match self {
            Self::Unadjusted => "unadjusted".into(),
            Self::Robust => "robust".into(),
            Self::Cluster(_) => "cluster".into(),
            Self::Hac { kernel, lags } => format!("hac {kernel} {lags}"),
        }
    }
}

pub(crate) struct IvOpts {
    pub noconstant: bool,
    pub small: bool,
    pub vce: Option<MomentSpec>,
    pub wmatrix: Option<MomentSpec>,
    pub level: f64,
}

/// Execute `ivregress estimator depvar [varlist1] (varlist2 = varlist_iv) [if] [in] [weight]
/// [, options]`.
pub fn exec_ivregress(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    crate::estimation::fixreg_bridge::with_interrupt_rollback(session, |session| {
        with_ts_columns(session, true, |session| {
            let (main, options) = split_options(rest);
            replay_table(session, "ivregress", main, options)
                .unwrap_or_else(|| exec_ivregress_with_mode(session, rest, false))
        })
    })
}

/// Legacy `ivreg depvar [varlist1] (varlist2 = varlist_iv) [if] [in] [weight] [, options]`:
/// equivalent to `ivregress 2sls ..., small` with `e(cmd) = "ivreg"`.
pub fn exec_ivreg(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    crate::estimation::fixreg_bridge::with_interrupt_rollback(session, |session| {
        with_ts_columns(session, true, |session| {
            exec_ivregress_with_mode(session, rest, true)
        })
    })
}

/// Placeholder lag count of `hac kernel` without `#`, resolved to `N - 2` once the sample is
/// known (black-box Stata 19.5 `e(hac_lag)`).
const HAC_DEFAULT_LAGS: usize = usize::MAX;

/// Black-box Stata 19.5: other numbers than 1 to `N - 1` are refused.
fn resolve_hac_lags(spec: &mut Option<MomentSpec>, n: usize) -> Result<(), SessionError> {
    if let Some(MomentSpec::Hac { lags, .. }) = spec {
        if *lags == HAC_DEFAULT_LAGS {
            *lags = n.saturating_sub(2);
        } else if !(1..n).contains(lags) {
            return Err(SessionError::syntax("invalid number of HAC lags"));
        }
    }
    Ok(())
}

fn parse_moment_spec(arg: &str, what: &str) -> Result<MomentSpec, SessionError> {
    let v = crate::estimation::ml_common::parse_vce(arg)?;
    Ok(match v {
        VceSpec::Unadjusted => MomentSpec::Unadjusted,
        VceSpec::Robust => MomentSpec::Robust,
        VceSpec::Cluster(c) => MomentSpec::Cluster(c),
        VceSpec::Hac { kernel, lags } => MomentSpec::Hac {
            kernel,
            lags: lags.unwrap_or(HAC_DEFAULT_LAGS),
        },
        _ => {
            return Err(SessionError::runtime(
                198,
                format!("{what}({arg}) not allowed"),
            ));
        }
    })
}

fn parse_iv_opts(estimator: IvEstimator, opts_raw: &str) -> Result<IvOpts, SessionError> {
    let mut out = IvOpts {
        noconstant: false,
        small: false,
        vce: None,
        wmatrix: None,
        level: crate::estimation::result::DEFAULT_CONFIDENCE_LEVEL,
    };
    let mut vce_builder = crate::estimation::VceOptionBuilder::<MomentSpec, String>::default();
    for opt in split_option_tokens(opts_raw) {
        let lower = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref();
        if abbrev(&lower, "noconstant", 3) {
            out.noconstant = true;
        } else if lower == "small" {
            out.small = true;
        } else if lower == "vce" {
            vce_builder.set_vce(parse_moment_spec(arg.unwrap_or(""), "vce")?)?;
        } else if abbrev(&lower, "robust", 1) && arg.is_none() {
            vce_builder.set_robust()?;
        } else if abbrev(&lower, "cluster", 2) && arg.is_some() {
            vce_builder.set_cluster(arg.unwrap_or("").trim().to_string())?;
        } else if abbrev(&lower, "wmatrix", 2) && arg.is_some() {
            if estimator != IvEstimator::Gmm {
                return Err(SessionError::runtime(
                    198,
                    "wmatrix() may only be specified with gmm",
                ));
            }
            out.wmatrix = Some(parse_moment_spec(arg.unwrap_or(""), "wmatrix")?);
        } else if crate::estimation::result::is_level_option(&lower) {
            out.level = crate::estimation::result::parse_level_option(arg)?;
        } else if lower == "first"
            || lower == "perfect"
            || lower == "beta"
            || abbrev(&lower, "noheader", 5)
            || abbrev(&lower, "depname", 3)
            || lower == "eform"
            || crate::estimation::result::is_table_option(&lower, arg.is_some())
        {
        } else if estimator != IvEstimator::Gmm
            && (lower == "igmm"
                || lower == "center"
                || lower == "eps"
                || lower == "weps"
                || abbrev(&lower, "iterate", 4))
        {
            return Err(SessionError::runtime(
                198,
                format!("option {} may only be specified with gmm", opt.name),
            ));
        } else if abbrev(&lower, "hascons", 4)
            || lower == "igmm"
            || lower == "center"
            || lower == "eps"
            || lower == "weps"
            || abbrev(&lower, "iterate", 4)
            || lower == "nodisplay"
        {
            return Err(SessionError::not_implemented(format!(
                "ivregress option {} is not implemented",
                opt.name
            )));
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    out.vce = vce_builder.finish(|| MomentSpec::Robust, MomentSpec::Cluster);
    Ok(out)
}

/// Split `[exog] [(endog = inst)] [exog] [if] [in] [weight]` into the regressor string with the
/// endogenous block (when present) moved directly after the dependent variable, the endogenous
/// varlist and the excluded-instrument varlist.
pub(crate) fn split_iv_clause(main_raw: &str) -> Result<(String, String, String), SessionError> {
    let bytes: Vec<char> = main_raw.chars().collect();
    let mut depth = 0usize;
    let mut group_depth = 0usize;
    let mut start = None;
    let mut end = None;
    let mut word = String::new();
    let mut prev: Option<char> = None;
    for (i, &ch) in bytes.iter().enumerate() {
        let glued = prev.is_some_and(|p| !p.is_whitespace() && p != '(' && p != '=');
        prev = Some(ch);
        if group_depth > 0 || (depth == 0 && ch == '(' && glued) {
            match ch {
                '(' => group_depth += 1,
                ')' => group_depth -= 1,
                _ => {}
            }
            if depth == 0 {
                word.push(ch);
            }
            continue;
        }
        if depth == 0 && (ch.is_whitespace() || ch == '[') {
            let w = word.to_ascii_lowercase();
            if (w == "if" || w == "in") || ch == '[' {
                break;
            }
            word.clear();
            continue;
        }
        match ch {
            '(' => {
                if depth == 0 {
                    start = Some(i);
                }
                depth += 1;
            }
            ')' => {
                if depth == 0 {
                    return Err(SessionError::syntax("unmatched closing parenthesis"));
                }
                depth -= 1;
                if depth == 0 {
                    end = Some(i);
                    break;
                }
            }
            _ => {
                if depth == 0 {
                    word.push(ch);
                }
            }
        }
    }
    if depth != 0 || group_depth != 0 {
        return Err(SessionError::syntax(
            "syntax is (endogenous varlist = instrumental varlist)",
        ));
    }
    let (Some(s), Some(e)) = (start, end) else {
        let trimmed = main_raw.trim();
        if trimmed.is_empty() {
            return Err(SessionError::runtime(100, "varlist required"));
        }
        return Ok((trimmed.to_string(), String::new(), String::new()));
    };
    let inside: String = bytes[s + 1..e].iter().collect();
    let before: String = bytes[..s].iter().collect();
    let after: String = bytes[e + 1..].iter().collect();
    let before = before.trim();
    let (dep, exog_before) = match before.split_once(char::is_whitespace) {
        Some((d, r)) => (d.to_string(), r.trim().to_string()),
        None => (before.to_string(), String::new()),
    };
    if dep.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    if inside.trim().is_empty() {
        let rebuilt = format!("{dep} {exog_before} {}", after.trim())
            .trim()
            .to_string();
        return Ok((rebuilt, String::new(), String::new()));
    }
    let Some((lhs, rhs)) = inside.split_once('=') else {
        return Err(SessionError::syntax(
            "syntax is (endogenous varlist = instrumental varlist)",
        ));
    };
    let endog = lhs.trim().to_string();
    let inst = rhs.trim().to_string();
    if inst.is_empty() {
        return Err(SessionError::runtime(102, "too few variables specified"));
    }
    if endog.is_empty() {
        return Err(SessionError::runtime(
            498,
            "must specify at least one endogenous variable",
        ));
    }
    let rebuilt = format!("{dep} {endog} {exog_before} {}", after.trim());
    Ok((rebuilt, endog, inst))
}

/// Row-major `(r x c) * v`.
pub(crate) fn mat_vec_rect(a: &[f64], v: &[f64], r: usize, c: usize) -> Vec<f64> {
    (0..r)
        .map(|i| (0..c).map(|j| a[i * c + j] * v[j]).sum())
        .collect()
}

/// Lower Cholesky factor of a symmetric positive-definite `n x n` matrix.
pub(crate) fn cholesky(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if s <= 0.0 {
                    return None;
                }
                l[i * n + i] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    Some(l)
}

/// Kernel weight of lag `l` with `lags` truncation lags.
fn kernel_weight(kernel: &str, l: usize, lags: usize) -> f64 {
    let z = l as f64 / (lags as f64 + 1.0);
    match kernel {
        "parzen" => {
            if z <= 0.5 {
                1.0 - 6.0 * z * z + 6.0 * z * z * z
            } else {
                2.0 * (1.0 - z).powi(3)
            }
        }
        _ => 1.0 - z,
    }
}

/// Largest distance of `(t_i - t_j) / delta` from an integer that still counts as an exact lag
/// when either `times` or `delta` is fractional (stored doubles for a `delta(0.1)` grid are off
/// by a few ulps). Integer times with an integer `delta` (including `%tc` millisecond clocks up
/// to `2^53`) are compared exactly so a 1-millisecond offset on a biweekly grid never rounds into
/// a lag pair.
const LAG_STEP_TOL: f64 = 1e-12;
const EXACT_INT_MAX: f64 = 9_007_199_254_740_992.0; // 2^53

/// The within-panel lag partners of every row: `out[i]` lists `(l, j)` for each row `j` of the
/// same panel with `t_i - t_j = l * delta` exactly (exact equality for integer times and integer
/// `delta` up to `2^53`, else within [`LAG_STEP_TOL`] in units of `delta`), `1 <= l <= lags`, in
/// increasing `l`. A time difference that is not an integer multiple of `delta` is never a lag
/// (black-box Stata 19.5: on `t = 1, 6, 8, 11` with `delta(2)` only `(6, 8)` is a lag-1 pair,
/// since `5 / 2` and `3 / 2` are not integers, so `newey, lag(1) force` is `r(2001)`; on a
/// biweekly millisecond grid `delta(1209600000)`, a gap of `1209600001` is likewise not a lag-1
/// pair). The difference is taken pair by pair, so a grid crossing zero keeps its spacing
/// (`t = -1, 1, 3` with `delta(2)` has both lag-1 pairs).
pub(crate) fn ts_lag_partners(
    panel: &[i64],
    times: &[f64],
    delta: f64,
    lags: usize,
) -> Vec<Vec<(usize, usize)>> {
    let n = times.len();
    let mut out: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    if lags == 0 || delta.is_nan() || delta <= 0.0 {
        return out;
    }
    let mut by_panel: HashMap<i64, Vec<usize>> = HashMap::new();
    for (i, &p) in panel.iter().enumerate().take(n) {
        by_panel.entry(p).or_default().push(i);
    }
    let max_steps = lags as f64 + 0.5;
    let delta_is_int = delta.fract() == 0.0 && delta <= EXACT_INT_MAX;
    for rows in by_panel.values_mut() {
        rows.sort_by(|&a, &b| times[a].total_cmp(&times[b]));
        for (a, &j) in rows.iter().enumerate() {
            for &i in &rows[a + 1..] {
                let diff = times[i] - times[j];
                let q = diff / delta;
                if q > max_steps {
                    break;
                }
                let l = q.round();
                if l >= 1.0 && l <= lags as f64 {
                    let is_exact_int_grid = delta_is_int
                        && times[i].fract() == 0.0
                        && times[j].fract() == 0.0
                        && times[i].abs() <= EXACT_INT_MAX
                        && times[j].abs() <= EXACT_INT_MAX
                        && diff.abs() <= EXACT_INT_MAX;
                    let is_lag = if is_exact_int_grid {
                        diff == l * delta
                    } else {
                        (q - l).abs() <= LAG_STEP_TOL
                    };
                    if is_lag {
                        out[i].push((l as usize, j));
                    }
                }
            }
        }
    }
    for partners in &mut out {
        partners.sort_unstable();
    }
    out
}

/// Kernel-weighted long-run cross-product sum of the row scores `h` (`n x q`, row-major):
/// `sum_i h_i h_i' + sum_{l=1..lags} k(l) sum_t (h_t h_{t-l}' + h_{t-l} h_t')`, pairing rows of
/// one panel whose times differ by exactly `l * delta` ([`ts_lag_partners`]).
pub(crate) fn hac_meat(
    h: &[f64],
    q: usize,
    panel: &[i64],
    times: &[f64],
    delta: f64,
    kernel: &str,
    lags: usize,
) -> Vec<f64> {
    let partners = ts_lag_partners(panel, times, delta, lags);
    hac_meat_of(h, q, &partners, kernel, lags)
}

/// Black-box Stata 19.5: `ivregress` finds the row `l` periods earlier only among the `l` rows before
/// in the panel. So with times closer together than `delta` a pair can be missed.
fn near_lag_partners(
    panel: &[i64],
    times: &[f64],
    delta: f64,
    lags: usize,
) -> Vec<Vec<(usize, usize)>> {
    let mut partners = ts_lag_partners(panel, times, delta, lags);
    let mut order: Vec<usize> = (0..times.len()).collect();
    order.sort_by(|&a, &b| (panel[a].cmp(&panel[b])).then(times[a].total_cmp(&times[b])));
    let mut place = vec![0; order.len()];
    for (at, &row) in order.iter().enumerate() {
        place[row] = at;
    }
    for (row, partners) in partners.iter_mut().enumerate() {
        partners.retain(|&(l, j)| place[row] - place[j] <= l);
    }
    partners
}

fn hac_meat_of(
    h: &[f64],
    q: usize,
    partners: &[Vec<(usize, usize)>],
    kernel: &str,
    lags: usize,
) -> Vec<f64> {
    let n = partners.len();
    let mut out = vec![0.0; q * q];
    for i in 0..n {
        let hi = &h[i * q..(i + 1) * q];
        for a in 0..q {
            for b in 0..q {
                out[a * q + b] += hi[a] * hi[b];
            }
        }
    }
    if lags == 0 {
        return out;
    }
    for l in 1..=lags {
        let kw = kernel_weight(kernel, l, lags);
        if kw == 0.0 {
            continue;
        }
        for i in 0..n {
            let Some(&(_, j)) = partners[i].iter().find(|&&(pl, _)| pl == l) else {
                continue;
            };
            let hi = &h[i * q..(i + 1) * q];
            let hj = &h[j * q..(j + 1) * q];
            for a in 0..q {
                for b in 0..q {
                    out[a * q + b] += kw * (hi[a] * hj[b] + hj[a] * hi[b]);
                }
            }
        }
    }
    out
}

/// Time-series layout (panel ids and times) of the kept rows for HAC estimation.
pub(crate) fn ts_layout_for(
    session: &StataSession,
    sample: &crate::estimation::sample::SampleIndexMap,
) -> Result<(Vec<i64>, Vec<f64>, f64), SessionError> {
    let tvar = session
        .dataset()
        .ts_var()
        .map(str::to_string)
        .ok_or_else(|| {
            SessionError::runtime(111, "time variable not set, use tsset varname ...")
        })?;
    let times = crate::estimation::ml_common::kept_values(session, &tvar, sample)?;
    let panel = match session.dataset().ts_panel().map(str::to_string) {
        Some(p) => crate::estimation::ml_common::kept_values(session, &p, sample)?
            .into_iter()
            .map(|v| v as i64)
            .collect(),
        None => vec![0; times.len()],
    };
    let delta = crate::dataset::ts_ops::ts_delta(session.dataset());
    let delta = if delta.is_finite() && delta > 0.0 {
        delta
    } else {
        1.0
    };
    Ok((panel, times, delta))
}

/// A named square or rectangular matrix with plain `(eq "", name)` stripes.
pub(crate) fn named_matrix(rows: &[String], cols: &[String], vals: &[f64]) -> StataMatrix {
    StataMatrix::new(
        rows.len(),
        cols.len(),
        rows.iter().map(|r| (String::new(), r.clone())).collect(),
        cols.iter().map(|c| (String::new(), c.clone())).collect(),
        vals.iter()
            .map(|&v| {
                if v.is_finite() {
                    MatrixCell::Finite(v)
                } else {
                    MatrixCell::Missing(StataMissing::Dot)
                }
            })
            .collect(),
    )
}

/// Per-row moment scores `w_i u_i v_i` (`n x q`).
fn row_scores(v: &[f64], q: usize, u: &[f64], w: &[f64]) -> Vec<f64> {
    let n = u.len();
    let mut h = vec![0.0; n * q];
    for i in 0..n {
        let f = w[i] * u[i];
        for a in 0..q {
            h[i * q + a] = f * v[i * q + a];
        }
    }
    h
}

pub(crate) struct MomentContext<'a> {
    pub w: &'a [f64],
    pub kind: Option<WeightKind>,
    pub clusters: Option<(&'a [usize], usize)>,
    pub ts: Option<&'a (Vec<i64>, Vec<f64>, f64)>,
}

/// Unscaled moment cross-product `sum c_i u_i^2 v_i v_i'` (robust), the cluster / HAC
/// analogues, or `s^2 sum w_i v_i v_i'` (unadjusted, with weighted centered variance `s^2`).
pub(crate) fn moment_sum(
    spec: &MomentSpec,
    v: &[f64],
    q: usize,
    u: &[f64],
    ctx: &MomentContext<'_>,
    n_eff: f64,
) -> Vec<f64> {
    let n = u.len();
    match spec {
        MomentSpec::Unadjusted => {
            // Black-box Stata 19.5: GMM `wmatrix(unadjusted)` scales `Z'Z` by the weighted
            // variance of the residuals centered around their weighted mean (identical to
            // `rss / n_eff` when a constant is present, and strictly centered under `noconstant`).
            let sw: f64 = ctx.w.iter().take(n).sum();
            let is_iweight = ctx.kind == Some(WeightKind::Importance);
            let ubar = if sw > 0.0 {
                (0..n).map(|i| ctx.w[i] * u[i]).sum::<f64>() / sw
            } else {
                0.0
            };
            let s2 = if sw > 0.0 {
                (0..n)
                    .map(|i| {
                        let d = u[i] - ubar;
                        ctx.w[i] * d * d
                    })
                    .sum::<f64>()
                    / if is_iweight { n_eff } else { sw }
            } else {
                0.0
            };
            cross(v, v, ctx.w, n, q, q)
                .into_iter()
                .map(|x| x * s2)
                .collect()
        }
        MomentSpec::Robust => {
            let c: Vec<f64> = (0..n)
                .map(|i| {
                    let wi = ctx.w[i];
                    let cw = if ctx.kind == Some(WeightKind::Frequency) {
                        wi
                    } else {
                        wi * wi
                    };
                    cw * u[i] * u[i]
                })
                .collect();
            cross(v, v, &c, n, q, q)
        }
        MomentSpec::Cluster(_) => {
            let (ids, g) = ctx.clusters.expect("cluster ids");
            let h = row_scores(v, q, u, ctx.w);
            let mut sums = vec![0.0; g * q];
            for i in 0..n {
                for a in 0..q {
                    sums[ids[i] * q + a] += h[i * q + a];
                }
            }
            let ones = vec![1.0; g];
            cross(&sums, &sums, &ones, g, q, q)
        }
        MomentSpec::Hac { kernel, lags } => {
            let (panel, times, delta) = ctx.ts.expect("ts layout");
            let h = if ctx.kind == Some(WeightKind::Frequency) {
                // Frequency weights replicate the observation: c_i = w_i on the diagonal.
                let sw: Vec<f64> = ctx.w.iter().map(|x| x.sqrt()).collect();
                row_scores(v, q, u, &sw)
            } else {
                row_scores(v, q, u, ctx.w)
            };
            let partners = near_lag_partners(panel, times, *delta, *lags);
            hac_meat_of(&h, q, &partners, kernel, *lags)
        }
    }
}

/// Parse `estimator depvar [exog] (endog = excluded) ...` and build the IV design.
pub(crate) fn prepare_iv(session: &mut StataSession, rest: &str) -> Result<IvSetup, SessionError> {
    prepare_iv_as(session, rest, false)
}

#[allow(clippy::too_many_lines)]
fn prepare_iv_as(
    session: &mut StataSession,
    rest: &str,
    legacy_ivreg: bool,
) -> Result<IvSetup, SessionError> {
    let rest = rest.trim();
    let (est_tok, body) = match rest.split_once(char::is_whitespace) {
        Some((a, b)) => (a, b),
        None => (rest, ""),
    };
    let estimator = match est_tok.to_ascii_lowercase().as_str() {
        "2sls" => IvEstimator::Tsls,
        "liml" => IvEstimator::Liml,
        "gmm" => IvEstimator::Gmm,
        "" => return Err(SessionError::runtime(198, "estimator required")),
        other => {
            return Err(SessionError::runtime(
                198,
                format!("estimator {other} not allowed"),
            ));
        }
    };
    let (main_raw, opts_raw) = split_options(body);
    let mut opts = parse_iv_opts(estimator, opts_raw)?;
    let (rebuilt, endog_raw, inst_raw) = split_iv_clause(main_raw)?;
    let has_iv_block = !endog_raw.is_empty() || !inst_raw.is_empty();

    // Excluded instruments: wildcard / factor / time-series expansion (when present).
    let (parsed_inst, inst_vars, parsed_endog) = if has_iv_block {
        let inst_expanded = expand_plain_wildcards(session.dataset(), &inst_raw)?;
        let parsed_inst = parse_factor_varlist(&inst_expanded)?;
        let inst_vars = parsed_inst.referenced_variables();
        materialize_ts_columns(session, &inst_vars)?;
        let endog_expanded = expand_plain_wildcards(session.dataset(), &endog_raw)?;
        let parsed_endog = parse_factor_varlist(&endog_expanded)?;
        (Some(parsed_inst), inst_vars, Some(parsed_endog))
    } else {
        (None, Vec::new(), None)
    };

    let mut extra_any = Vec::new();
    for spec in [&opts.vce, &opts.wmatrix].into_iter().flatten() {
        if let MomentSpec::Cluster(cv) = spec {
            extra_any.push(cv.clone());
        }
    }
    let mut md = build_model_data(
        session,
        &rebuilt,
        &ModelDataSpec {
            eq_is_depvar: false,
            include_constant: !opts.noconstant,
            extra_numeric: &inst_vars,
            extra_any: &extra_any,
            allowed_weights: &[
                WeightKind::Analytic,
                WeightKind::Frequency,
                WeightKind::Probability,
                WeightKind::Importance,
            ],
            deferred_weights: &[],
            has_depvar: true,
        },
    )?;
    let weight_kind = md.sample.weight_kind();
    let n = md.sample.n_kept();
    // Black-box Stata 19.5: `ivreg` treats importance weights as sampling weights if the standard
    // errors are robust, where `ivregress` refuses them.
    let is_robust = !matches!(opts.vce, None | Some(MomentSpec::Unadjusted));
    let as_pweight = legacy_ivreg && is_robust && weight_kind == Some(WeightKind::Importance);
    if as_pweight
        || matches!(
            weight_kind,
            Some(WeightKind::Analytic | WeightKind::Probability)
        )
    {
        let s: f64 = md.w.iter().sum();
        let f = n as f64 / s;
        for w in &mut md.w {
            *w *= f;
        }
    }
    // Black-box Stata 19.5: `ivregress 2sls` divides by the sum of the importance weights and cuts it
    // only in `e(N)`, `liml` and `gmm` round it, and `ivreg` cuts it.
    let sum_w = || md.w.iter().sum::<f64>();
    let n_eff: f64 = match weight_kind {
        Some(WeightKind::Frequency) => sum_w(),
        Some(WeightKind::Importance) if !as_pweight => match estimator {
            IvEstimator::Tsls if !legacy_ivreg => sum_w(),
            IvEstimator::Tsls => trunc_iweight_sum(sum_w()),
            IvEstimator::Liml | IvEstimator::Gmm => match sum_w().round() {
                0.0 => return Err(SessionError::runtime(504, "matrix has missing values")),
                rounded => rounded,
            },
        },
        _ => n as f64,
    };
    let rows: Vec<usize> = (0..n).collect();
    resolve_hac_lags(&mut opts.vce, n)?;
    resolve_hac_lags(&mut opts.wmatrix, n)?;
    let any_hac = [&opts.vce, &opts.wmatrix]
        .into_iter()
        .flatten()
        .any(|s| matches!(s, MomentSpec::Hac { .. }));
    if any_hac
        && matches!(
            weight_kind,
            Some(WeightKind::Frequency | WeightKind::Probability | WeightKind::Importance)
        )
    {
        return Err(SessionError::runtime(
            498,
            "weights other than aweights not allowed with HAC",
        ));
    }
    // Black-box Stata 19.5: the panels of the whole dataset count, and rows without one do not.
    if any_hac {
        let [time, panel] = tsset_names(session);
        if session.dataset().variable(&time).is_none() {
            return Err(time_not_set());
        }
        let panels = panel_numbers(session, &panel)?;
        if kept_panels(&panels, &vec![true; panels.len()]).1 {
            return Err(not_one_panel());
        }
    }

    // Endogenous design columns lead the regressor design.
    let n_endog_cols = if let Some(ref pe) = parsed_endog {
        expand_design_matrix(session.dataset(), &md.sample, pe, "", false)?
            .spec
            .n_cols()
    } else {
        0
    };
    let mp_threads = session.mp_threads();
    let cols = screen_collinear_with_threads(&mut md.expanded, &rows, &md.w, false, mp_threads);
    let k = cols.len();
    if k == 0 {
        return Err(SessionError::runtime(498, "no regressors specified"));
    }
    let endog_pos: Vec<usize> = (0..k).filter(|&a| cols[a] < n_endog_cols).collect();
    let k_endog = endog_pos.len();
    let k_total = md.expanded.spec.n_cols();
    let cons_col = md.expanded.spec.include_constant.then(|| k_total - 1);
    let cons_pos = cols.iter().position(|&c| Some(c) == cons_col);
    let design = &md.expanded.full_columns;
    let x = by_rows(
        &cols.iter().map(|&c| &design[c][..]).collect::<Vec<_>>(),
        n,
        mp_threads,
    );

    // Instrument matrix: included exogenous (non-constant), `_cons`, excluded instruments.
    let inst_design = match &parsed_inst {
        Some(pi) => Some(expand_design_matrix(
            session.dataset(),
            &md.sample,
            pi,
            "",
            false,
        )?),
        None => None,
    };
    let ones = vec![1.0; n];
    let mut z_cols: Vec<&[f64]> = Vec::new();
    let mut z_names: Vec<String> = Vec::new();
    let design_stripes = md.expanded.spec.stripes();
    for &c in &cols {
        if c >= n_endog_cols && Some(c) != cons_col {
            z_cols.push(&design[c]);
            z_names.push(design_stripes[c].1.clone());
        }
    }
    let (excl_start, n_excl) = if let Some(inst_design) = &inst_design {
        // Excluded instruments with a sequential collinearity screen against the exogenous block
        // (Gram + condition-guarded TSQR fallback, preserving exact Stata order and 1e-13 tolerance).
        let mut active_inst_cols = inst_design.spec.active_col_indices();
        active_inst_cols.sort_by_key(|&c| screen_class(&inst_design.spec.columns[c]));
        let n_exog_z = z_cols.len();
        let mut screen_slices = z_cols.clone();
        for &c in &active_inst_cols {
            screen_slices.push(inst_design.full_columns[c].as_slice());
        }
        let all_unit_w = md.w.iter().all(|&wi| wi == 1.0);
        let screened_z = crate::estimation::gram::screen_collinear_sequential(
            &screen_slices,
            n,
            None,
            (!all_unit_w).then_some(md.w.as_slice()),
            cons_col.is_some(),
            false,
            1e-13,
            session.processors(),
            session.cancel_token(),
        )?;
        // Black-box Stata 19.5 instrument order (e(W), e(S)): included exogenous, `_cons`, excluded.
        if cons_col.is_some() {
            z_cols.push(&ones);
            z_names.push("_cons".into());
        }
        let excl_start = z_cols.len();
        let inst_stripes = inst_design.spec.stripes();
        let mut kept: Vec<usize> = (screened_z.kept_slots.iter())
            .filter_map(|&slot| Some(active_inst_cols[slot.checked_sub(n_exog_z)?]))
            .collect();
        kept.sort_unstable();
        for &c in &kept {
            z_cols.push(&inst_design.full_columns[c]);
            z_names.push(inst_stripes[c].1.clone());
        }
        (excl_start, kept.len())
    } else {
        if cons_col.is_some() {
            z_cols.push(&ones);
            z_names.push("_cons".into());
        }
        (z_cols.len(), 0)
    };
    if n_excl < k_endog {
        return Err(SessionError::runtime(
            481,
            "equation not identified; must have at least as many instruments not in the regression as there are instrumented variables",
        ));
    }
    let l = z_cols.len();
    let z = by_rows(&z_cols, n, mp_threads);
    let w = md.w.clone();
    let y = md.y.clone();

    // Clusters / time-series layout.
    let vce_spec = opts
        .vce
        .clone()
        .unwrap_or_else(|| match (&opts.wmatrix, estimator) {
            (Some(wm), IvEstimator::Gmm) => wm.clone(),
            (None, IvEstimator::Gmm) => MomentSpec::Robust,
            _ => {
                if weight_kind == Some(WeightKind::Probability) {
                    MomentSpec::Robust
                } else {
                    MomentSpec::Unadjusted
                }
            }
        });
    let is_iweight = weight_kind == Some(WeightKind::Importance);
    if is_iweight && !as_pweight && vce_spec != MomentSpec::Unadjusted {
        return Err(SessionError::runtime(
            101,
            "iweights not allowed with robust standard errors",
        ));
    }
    // Black-box Stata 19.5: without `wmatrix()`, GMM weights with the clustered (or HAC) moment
    // covariance of `vce()`, else heteroskedasticity-robust.
    let wm_spec = opts.wmatrix.clone().unwrap_or_else(|| match &opts.vce {
        Some(spec @ (MomentSpec::Cluster(_) | MomentSpec::Hac { .. })) => spec.clone(),
        _ => MomentSpec::Robust,
    });
    // The VCE and the GMM weight matrix cluster independently (black-box Stata 19.5:
    // `wmatrix(cluster a) vce(cluster b)` reports `b`'s clusters and standard errors).
    let cluster_info = match &vce_spec {
        MomentSpec::Cluster(cv) => {
            let (ids, g) = cluster_groups(session, cv, &md.sample, &rows)?;
            Some((ids, g, cv.clone()))
        }
        _ => None,
    };
    let wm_cluster_info = match &wm_spec {
        MomentSpec::Cluster(cv) => match &cluster_info {
            Some(c) if &c.2 == cv => Some(c.clone()),
            _ => {
                let (ids, g) = cluster_groups(session, cv, &md.sample, &rows)?;
                Some((ids, g, cv.clone()))
            }
        },
        _ => None,
    };
    let needs_ts = matches!(vce_spec, MomentSpec::Hac { .. })
        || (estimator == IvEstimator::Gmm && matches!(wm_spec, MomentSpec::Hac { .. }));
    let ts = if needs_ts {
        Some(ts_layout_for(session, &md.sample)?)
    } else {
        None
    };
    let stripes = md.expanded.spec.stripes();
    Ok(IvSetup {
        estimator,
        opts,
        md,
        n,
        n_eff,
        k,
        l,
        k_endog,
        n_excl,
        excl_start,
        k_total,
        n_endog_cols,
        cols,
        endog_pos,
        cons_col,
        cons_pos,
        x,
        z,
        y,
        w,
        z_names,
        stripes,
        weight_kind,
        vce_spec,
        wm_spec,
        cluster_info,
        wm_cluster_info,
        ts,
    })
}

/// Everything `ivregress` (and the IV `estat` subcommands) needs about the fitted design:
/// regressors `x` (`n x k`, endogenous first), instruments `z` (`n x l`: included exogenous,
/// `_cons`, excluded), normalised weights and the variance specifications.
pub(crate) struct IvSetup {
    pub estimator: IvEstimator,
    pub opts: IvOpts,
    pub md: crate::estimation::ml_common::ModelData,
    pub n: usize,
    pub n_eff: f64,
    pub k: usize,
    pub l: usize,
    pub k_endog: usize,
    pub n_excl: usize,
    pub excl_start: usize,
    pub k_total: usize,
    pub n_endog_cols: usize,
    pub cols: Vec<usize>,
    pub endog_pos: Vec<usize>,
    pub cons_col: Option<usize>,
    pub cons_pos: Option<usize>,
    pub x: Vec<f64>,
    pub z: Vec<f64>,
    pub y: Vec<f64>,
    pub w: Vec<f64>,
    pub z_names: Vec<String>,
    pub stripes: Vec<(String, String)>,
    pub weight_kind: Option<WeightKind>,
    pub vce_spec: MomentSpec,
    pub wm_spec: MomentSpec,
    /// Cluster groups of the VCE (`vce(cluster ...)`, or the GMM default copied from
    /// `wmatrix()`).
    pub cluster_info: Option<(Vec<usize>, usize, String)>,
    /// Cluster groups of the GMM weight matrix (`wmatrix(cluster ...)`).
    pub wm_cluster_info: Option<(Vec<usize>, usize, String)>,
    pub ts: Option<(Vec<i64>, Vec<f64>, f64)>,
}

impl IvSetup {
    pub(crate) fn ctx(&self) -> MomentContext<'_> {
        MomentContext {
            w: &self.w,
            kind: self.weight_kind,
            clusters: self
                .cluster_info
                .as_ref()
                .map(|(ids, g, _)| (ids.as_slice(), *g)),
            ts: self.ts.as_ref(),
        }
    }

    /// Moment context of the GMM weight matrix (its own cluster groups).
    pub(crate) fn wm_ctx(&self) -> MomentContext<'_> {
        MomentContext {
            w: &self.w,
            kind: self.weight_kind,
            clusters: self
                .wm_cluster_info
                .as_ref()
                .map(|(ids, g, _)| (ids.as_slice(), *g)),
            ts: self.ts.as_ref(),
        }
    }
}

#[allow(clippy::too_many_lines)]
fn exec_ivregress_with_mode(
    session: &mut StataSession,
    rest: &str,
    legacy_ivreg: bool,
) -> Result<(), SessionError> {
    let effective_rest = if legacy_ivreg {
        let (main, opts) = split_options(rest);
        if opts.trim().is_empty() {
            format!("2sls {}, small", main.trim())
        } else {
            format!("2sls {}, small {}", main.trim(), opts.trim())
        }
    } else {
        rest.to_string()
    };
    let setup = prepare_iv_as(session, &effective_rest, legacy_ivreg)?;
    let cmd_name = if legacy_ivreg { "ivreg" } else { "ivregress" };
    let rest = rest.trim();
    let ctx = setup.ctx();
    let wm_ctx = setup.wm_ctx();
    let IvSetup {
        estimator,
        ref opts,
        ref md,
        n,
        n_eff,
        k,
        l,
        k_endog,
        n_excl,
        excl_start,
        k_total,
        n_endog_cols,
        ref cols,
        ref endog_pos,
        cons_col,
        cons_pos,
        ref x,
        ref z,
        ref y,
        ref w,
        ref z_names,
        ref stripes,
        ref vce_spec,
        ref wm_spec,
        ..
    } = setup;
    let vce_spec = vce_spec.clone();
    let wm_spec = wm_spec.clone();
    let one_cluster = matches!(&setup.cluster_info, Some((_, 1, _)));
    if one_cluster && setup.opts.small && estimator == IvEstimator::Tsls && !legacy_ivreg {
        return Err(SessionError::runtime(504, "matrix has missing values"));
    }

    // Cross products.
    let mp_threads = session.mp_threads();
    let szz = cross_with_threads(z, z, w, n, l, l, mp_threads);
    let szz_inv = invert_sym(&szz, l)
        .ok_or_else(|| SessionError::runtime(481, "instrument cross-product matrix is singular"))?;
    // The regressors `x` are the endogenous columns and then the first `k1` instruments, so most
    // cells of `X'WZ` and `X'WX` are cells of `Z'WZ`: the same products added in the same order.
    // A few regressors are summed again faster than the endogenous columns are split off.
    let k1 = k - k_endog;
    let (sxz, sxx) = if k1 < 32 {
        (
            cross_with_threads(x, z, w, n, k, l, mp_threads),
            cross_with_threads(x, x, w, n, k, k, mp_threads),
        )
    } else {
        let endog = leading_block(x, k, n, k_endog);
        let mut sxz = cross(&endog, z, w, n, k_endog, l);
        sxz.extend_from_slice(&szz[..k1 * l]);
        let sxe = cross(x, &endog, w, n, k, k_endog);
        let mut sxx = vec![0.0; k * k];
        for (a, row) in sxx.chunks_exact_mut(k).enumerate() {
            row[..k_endog].copy_from_slice(&sxe[a * k_endog..][..k_endog]);
            row[k_endog..].copy_from_slice(&sxz[a * l..][..k1]);
        }
        (sxz, sxx)
    };
    let szx = transpose(&sxz, k, l);
    let szy = cross_vec(z, y, w, n, l);
    let sxy = cross_vec(x, y, w, n, k);
    let q_mat = matmul(&sxz, &szz_inv, k, l, l); // k x l
    let a_hat = matmul(&q_mat, &szx, k, l, k);
    let c_hat = mat_vec_rect(&q_mat, &szy, k, l);

    let kclass = |kappa: f64| -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let a: Vec<f64> = (0..k * k)
            .map(|i| (1.0 - kappa) * sxx[i] + kappa * a_hat[i])
            .collect();
        let c: Vec<f64> = (0..k)
            .map(|i| (1.0 - kappa) * sxy[i] + kappa * c_hat[i])
            .collect();
        let a_inv = invert_sym(&a, k)?;
        let b = mat_vec_rect(&a_inv, &c, k, k);
        Some((b, a_inv, a))
    };
    let residuals = |b: &[f64]| -> Vec<f64> {
        (0..n)
            .map(|i| y[i] - (0..k).map(|a| x[i * k + a] * b[a]).sum::<f64>())
            .collect()
    };
    let singular = || SessionError::runtime(481, "matrix is singular; model not identified");

    let mut kappa = 1.0;
    let mut extra: BTreeMap<String, StataMatrix> = BTreeMap::new();
    let mut j_stat = None;
    let (b, v, v_mb, u) = match estimator {
        IvEstimator::Tsls | IvEstimator::Liml => {
            if estimator == IvEstimator::Liml && k_endog > 0 {
                // kappa = smallest root of |Y'M_Z1 Y - k Y'M_Z Y| = 0 with Y = [y, endog].
                let ye = 1 + k_endog;
                let mut ymat = vec![0.0; n * ye];
                for i in 0..n {
                    ymat[i * ye] = y[i];
                    for (e, &pos) in endog_pos.iter().enumerate() {
                        ymat[i * ye + 1 + e] = x[i * k + pos];
                    }
                }
                let syy = cross(&ymat, &ymat, w, n, ye, ye);
                let syz_all = cross(&ymat, z, w, n, ye, l);
                // `Y'M Y` for the first `lz` instruments, given the inverse of their `Z'WZ`.
                let resid_cross = |lz: usize, inv: &[f64]| -> Vec<f64> {
                    if lz == 0 {
                        return syy.clone();
                    }
                    let syz = leading_block(&syz_all, l, ye, lz);
                    let t = matmul(&syz, inv, ye, lz, lz);
                    let p = matmul(&t, &transpose(&syz, ye, lz), ye, lz, ye);
                    syy.iter().zip(&p).map(|(a, b)| a - b).collect()
                };
                let e_full = resid_cross(l, &szz_inv);
                // Included instruments: exogenous regressors (and the constant).
                let l1 = excl_start;
                let szz1_inv =
                    invert_sym(&leading_block(&szz, l, l1, l1), l1).ok_or_else(singular)?;
                let e_incl = resid_cross(l1, &szz1_inv);
                let lc = cholesky(&e_full, ye).ok_or_else(singular)?;
                let lc_inv = crate::estimation::ml_common::invert(&lc, ye).ok_or_else(singular)?;
                let t = matmul(&lc_inv, &e_incl, ye, ye, ye);
                let mut c = matmul(&t, &transpose(&lc_inv, ye, ye), ye, ye, ye);
                crate::estimation::ml_common::symmetrize(&mut c, ye);
                let (vals, _) = sym_eigen(&c, ye);
                kappa = vals.iter().copied().fold(f64::INFINITY, f64::min);
            }
            let (b, a_inv, _) = kclass(kappa).ok_or_else(singular)?;
            let u = residuals(&b);
            let rss: f64 = (0..n).map(|i| w[i] * u[i] * u[i]).sum();
            let s2 = if opts.small {
                rss / (n_eff - k as f64)
            } else {
                rss / n_eff
            };
            // Black-box Stata 19.5: e(V_modelbased) is the unscaled bread A^{-1}.
            let v_mb = a_inv.clone();
            let v = if vce_spec == MomentSpec::Unadjusted {
                a_inv.iter().map(|x| x * s2).collect()
            } else {
                let xhat = fitted_rows(z, &q_mat, l, k);
                let meat = moment_sum(&vce_spec, &xhat, k, &u, &ctx, n_eff);
                let t = matmul(&a_inv, &meat, k, k, k);
                let mut v = matmul(&t, &a_inv, k, k, k);
                let factor = small_factor(&vce_spec, opts.small, n_eff, k, ctx.clusters);
                for x in &mut v {
                    *x *= factor;
                }
                v
            };
            (b, v, v_mb, u)
        }
        IvEstimator::Gmm => {
            // Step 1: 2SLS residuals; the optimal weight matrix from their moment covariance.
            let (b1, _, _) = kclass(1.0).ok_or_else(singular)?;
            let u1 = residuals(&b1);
            let s1: Vec<f64> = moment_sum(&wm_spec, z, l, &u1, &wm_ctx, n_eff)
                .into_iter()
                .map(|x| x / n_eff)
                .collect();
            let wmat = invert_sym(&s1, l).ok_or_else(|| {
                SessionError::runtime(498, "GMM weight matrix is singular; model not identified")
            })?;
            // Step 2.
            let t = matmul(&sxz, &wmat, k, l, l); // k x l
            let bmat = matmul(&t, &szx, k, l, k);
            let bmat_inv = invert_sym(&bmat, k).ok_or_else(singular)?;
            let b = mat_vec_rect(&bmat_inv, &mat_vec_rect(&t, &szy, k, l), k, k);
            let u = residuals(&b);
            // Variance: (G'WG)^{-1} G'W S W G (G'WG)^{-1} / N with G = Z'X / N.
            let s_hat: Vec<f64> = moment_sum(&vce_spec, z, l, &u, &ctx, n_eff)
                .into_iter()
                .map(|x| x / n_eff)
                .collect();
            let g: Vec<f64> = szx.iter().map(|x| x / n_eff).collect(); // l x k
            let gt = transpose(&g, l, k);
            let gtw = matmul(&gt, &wmat, k, l, l);
            let gwg = matmul(&gtw, &g, k, l, k);
            let gwg_inv = invert_sym(&gwg, k).ok_or_else(singular)?;
            // Black-box Stata 19.5: vce(unadjusted) treats the weight matrix as optimal.
            let mut v = if vce_spec == MomentSpec::Unadjusted {
                gwg_inv.clone()
            } else {
                let mid = matmul(
                    &matmul(&gtw, &s_hat, k, l, l),
                    &transpose(&gtw, k, l),
                    k,
                    l,
                    k,
                );
                matmul(&matmul(&gwg_inv, &mid, k, k, k), &gwg_inv, k, k, k)
            };
            let factor = if opts.small {
                small_factor(&vce_spec, true, n_eff, k, ctx.clusters)
            } else {
                1.0
            };
            for x in &mut v {
                *x *= factor / n_eff;
            }
            // Hansen J at the final estimates with the estimation weight matrix.
            let gbar: Vec<f64> = cross_vec(z, &u, w, n, l)
                .into_iter()
                .map(|x| x / n_eff)
                .collect();
            let wg = mat_vec_rect(&wmat, &gbar, l, l);
            j_stat = Some(n_eff * gbar.iter().zip(&wg).map(|(a, b)| a * b).sum::<f64>());
            // Black-box Stata 19.5: e(W) and e(S) have zeros for the omitted exogenous regressors.
            let mut names = Vec::new();
            let mut places = Vec::with_capacity(l);
            for c in (n_endog_cols..k_total).filter(|&c| Some(c) != cons_col) {
                if cols.contains(&c) {
                    places.push(names.len());
                }
                names.push(stripes[c].1.clone());
            }
            for name in &z_names[places.len()..] {
                places.push(names.len());
                names.push(name.clone());
            }
            let with_omitted = |m: &[f64]| {
                let mut full = vec![0.0; names.len() * names.len()];
                for (row, &i) in m.chunks_exact(l).zip(&places) {
                    for (&value, &j) in row.iter().zip(&places) {
                        full[i * names.len() + j] = value;
                    }
                }
                named_matrix(&names, &names, &full)
            };
            extra.insert("W".into(), with_omitted(&wmat));
            if vce_spec != MomentSpec::Unadjusted {
                // Black-box Stata 19.5: e(S) is the moment cross-product sum at the final
                // residuals.
                let s_sum: Vec<f64> = s_hat.iter().map(|x| x * n_eff).collect();
                extra.insert("S".into(), with_omitted(&s_sum));
            }
            (b, v.clone(), v, u)
        }
    };

    // Fit statistics.
    let rss: f64 = (0..n).map(|i| w[i] * u[i] * u[i]).sum();
    let sw: f64 = w.iter().sum();
    let ybar = (0..n).map(|i| w[i] * y[i]).sum::<f64>() / sw;
    let tss: f64 = if cons_col.is_some() {
        let tss: f64 = (0..n).map(|i| w[i] * (y[i] - ybar).powi(2)).sum();
        // Black-box Stata 19.5: `liml` and `gmm` take the variance of `depvar`, which knows the sum of
        // the importance weights, times the rounded sum less one. Weights that add up to 1 have none.
        match (estimator, md.sample.weight_kind()) {
            (IvEstimator::Tsls, _) => tss,
            (_, Some(WeightKind::Importance)) if (sw - 1.0).abs() < 1e-12 => f64::NAN,
            (_, Some(WeightKind::Importance)) if n_eff != sw => tss * (n_eff - 1.0) / (sw - 1.0),
            _ => tss,
        }
    } else {
        (0..n).map(|i| w[i] * y[i] * y[i]).sum()
    };
    let mss = tss - rss;
    let robust_like = vce_spec != MomentSpec::Unadjusted;
    let v_rank = if robust_like { sym_ginv(&v, k).1 } else { k };
    // `e(N_clust)` / `e(clustvar)` describe a clustered VCE only (not a clustered `wmatrix()`).
    let n_clust = if matches!(vce_spec, MomentSpec::Cluster(_)) {
        ctx.clusters.map(|(_, g)| g)
    } else {
        None
    };
    let df_r = match (opts.small, n_clust) {
        (true, Some(g)) => (g as f64 - 1.0).min(n_eff - k as f64),
        (true, None) => n_eff - k as f64,
        _ => f64::NAN,
    };
    let rmse = if opts.small {
        (rss / (n_eff - k as f64)).sqrt()
    } else {
        (rss / n_eff).sqrt()
    };
    let slope_idx: Vec<usize> = (0..k).filter(|&a| Some(a) != cons_pos).collect();
    let (chi2, df_m, test_rank) = if slope_idx.is_empty() {
        (f64::NAN, 0.0, 0)
    } else if v_rank < k && legacy_ivreg {
        let df_m = v_rank.saturating_sub(usize::from(cons_pos.is_some())) as f64;
        (f64::NAN, df_m, 0)
    } else if v_rank < k {
        // Black-box Stata 19.5: `ivregress` tests all slopes with the generalized inverse of
        // `invsym()`. `e(F)` divides by the rank of the test, but `e(df_m)` counts the slopes. The
        // old `ivreg` posts a missing test.
        let (c, r) = wald_invsym(&b, &v, k, &slope_idx);
        (c, slope_idx.len() as f64, r)
    } else {
        let (c, r) = wald(&b, &v, k, &slope_idx);
        (c, r as f64, r)
    };
    let r2 = if tss > 0.0 {
        1.0 - rss / tss
    } else if slope_idx.is_empty() {
        0.0
    } else {
        f64::NAN
    };
    let r2_a = if slope_idx.is_empty() && cons_col.is_some() {
        0.0
    } else {
        1.0 - (1.0 - r2) * (n_eff - 1.0) / (n_eff - k as f64)
    };

    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", trunc_iweight_sum(n_eff));
    put(&mut scalars, "rss", rss);
    put(&mut scalars, "mss", mss);
    put(&mut scalars, "rmse", rmse);
    if estimator != IvEstimator::Gmm {
        put(&mut scalars, "kappa", kappa);
    }
    if !legacy_ivreg && estimator == IvEstimator::Tsls {
        put(&mut scalars, "tss", tss);
    }
    if let Some(j) = j_stat {
        put(&mut scalars, "J", j);
    }
    put(&mut scalars, "rank", v_rank as f64);
    put(&mut scalars, "df_m", df_m);
    // Black-box StataNow/SE 19.5:
    // - `ivregress 2sls` omits `e(r2)` and `e(r2_a)` when `noconstant` or `r2 < 0` (`mss < 0`),
    //   and posts `e(r2_a) = .` whenever `r2 >= 0` but `r2_a < 0`.
    // - `ivregress liml|gmm` omit `e(r2)`/`e(r2_a)` under `noconstant`, post missing `.` when
    //   `r2 < 0`, and post finite `e(r2_a)` (even negative) when `r2 >= 0`.
    // - Legacy `ivreg` always posts `e(r2)`/`e(r2_a)` (missing `.` under `noconstant` or `r2 < 0`,
    //   finite even if `r2_a < 0` when `r2 >= 0`).
    let r2_nonneg = r2.is_finite() && r2 >= 0.0;
    if cons_col.is_some() {
        if !legacy_ivreg && estimator == IvEstimator::Tsls {
            if r2_nonneg {
                put(&mut scalars, "r2", r2);
                put(
                    &mut scalars,
                    "r2_a",
                    if r2_a >= 0.0 { r2_a } else { f64::NAN },
                );
            }
        } else if r2_nonneg {
            put(&mut scalars, "r2", r2);
            put(&mut scalars, "r2_a", r2_a);
        } else {
            put(&mut scalars, "r2", f64::NAN);
            put(&mut scalars, "r2_a", f64::NAN);
        }
    } else if legacy_ivreg {
        put(&mut scalars, "r2", f64::NAN);
        put(&mut scalars, "r2_a", f64::NAN);
    }
    // Black-box Stata 19.5: `2sls` posts the model F / chi2 both with and without a constant,
    // whereas `liml` and `gmm` leave both `e(F)` and `e(chi2)` missing under `noconstant`.
    if estimator == IvEstimator::Tsls || cons_col.is_some() {
        if opts.small {
            put(&mut scalars, "F", chi2 / test_rank as f64);
        } else {
            put(&mut scalars, "chi2", chi2);
        }
    }
    put(&mut scalars, "df_r", df_r);
    put(&mut scalars, "k_endog", k_endog as f64);
    put(
        &mut scalars,
        "iterations",
        if estimator == IvEstimator::Gmm {
            1.0
        } else {
            0.0
        },
    );
    if let Some(g) = n_clust {
        put(&mut scalars, "N_clust", g as f64);
    }
    if robust_like && estimator == IvEstimator::Tsls {
        put(&mut scalars, "rank_mb", sym_ginv(&v_mb, k).1 as f64);
    }
    let hac_spec = if estimator == IvEstimator::Gmm && opts.vce.is_none() {
        &wm_spec
    } else {
        &vce_spec
    };
    if let MomentSpec::Hac { lags, .. } = hac_spec {
        put(&mut scalars, "hac_lag", *lags as f64);
    }

    let mut macros = BTreeMap::new();
    let title = match estimator {
        IvEstimator::Tsls => "Instrumental-variables 2SLS regression",
        IvEstimator::Liml => "Instrumental-variables LIML regression",
        IvEstimator::Gmm => "Instrumental-variables GMM regression",
    };
    put_macros(
        &mut macros,
        &[
            ("cmd", cmd_name),
            ("estat_cmd", "ivregress_estat"),
            ("robust_epilog", "ivregress_epilog"),
            ("robust_prolog", "ivregress_prolog"),
            ("estimator", estimator.name()),
            ("footnote", "ivreg_footnote"),
            ("marginsprop", "nolinearize"),
            ("marginsok", "XB default"),
            ("predict", "ivregress_p"),
            ("title", title),
            ("properties", "b V"),
        ],
    );
    macros.insert(
        "marginsnotok".into(),
        if estimator == IvEstimator::Tsls {
            "Residuals SCores XBD D".into()
        } else {
            "Residuals SCores".into()
        },
    );
    let endog_names: Vec<String> = endog_pos
        .iter()
        .map(|&a| stripes[cols[a]].1.clone())
        .collect();
    // Black-box Stata 19.5: e(exogr) lists every included exogenous design column (factor base
    // levels too), never `_cons`.
    let exogr: Vec<String> = (n_endog_cols..k_total)
        .filter(|&c| Some(c) != cons_col)
        .map(|c| stripes[c].1.clone())
        .collect();
    let excl: Vec<String> = z_names[excl_start..excl_start + n_excl].to_vec();
    let insts: Vec<String> = exogr.iter().chain(&excl).cloned().collect();
    if !endog_names.is_empty() {
        macros.insert("instd".into(), endog_names.join(" "));
        macros.insert("endog".into(), endog_names.join(" "));
        macros.insert(
            "idtype".into(),
            if n_excl > k_endog {
                "overidentified".into()
            } else {
                "justidentified".into()
            },
        );
    }
    if !insts.is_empty() {
        macros.insert("insts".into(), insts.join(" "));
        macros.insert("exog".into(), insts.join(" "));
    }
    if !exogr.is_empty() {
        macros.insert("exogr".into(), exogr.join(" "));
    }
    macros.insert("vce".into(), vce_spec.macro_text());
    match &vce_spec {
        MomentSpec::Unadjusted => {}
        MomentSpec::Robust | MomentSpec::Cluster(_) => {
            macros.insert("vcetype".into(), "Robust".into());
        }
        MomentSpec::Hac { kernel, .. } => {
            macros.insert("vcetype".into(), "HAC".into());
            macros.insert("hac_kernel".into(), kernel_title(kernel).into());
        }
    }
    if let MomentSpec::Cluster(cv) = &vce_spec {
        macros.insert("clustvar".into(), cv.clone());
    }
    if estimator == IvEstimator::Gmm {
        let wm_text = match &wm_spec {
            MomentSpec::Cluster(cv) => format!("cluster {cv}"),
            other => other.macro_text(),
        };
        macros.insert("wmatrix".into(), wm_text);
    }
    if opts.small {
        put_macros(
            &mut macros,
            &[
                ("small", "small"),
                ("_r_z_abs__CL", "|t|"),
                ("_r_z__CL", "t"),
            ],
        );
    }
    if opts.noconstant {
        macros.insert("constant".into(), "noconstant".into());
    }
    macros.insert("depvar".into(), md.depvar.clone());
    macros.insert("cmdline".into(), format!("{cmd_name} {rest}"));
    put_weight_macros(&mut macros, md.weight.as_ref());

    let (b_full, v_full) = embed(&b, &v, cols, k_total);
    if robust_like && estimator != IvEstimator::Gmm {
        let (_, vmb_full) = embed(&b, &v_mb, cols, k_total);
        let names: Vec<String> = stripes.iter().map(|s| s.1.clone()).collect();
        extra.insert(
            "V_modelbased".into(),
            named_matrix(&names, &names, &vmb_full),
        );
    }
    let result = EstimationResult {
        cmd: cmd_name.to_string(),
        depvar: md.depvar.clone(),
        title: title.to_string(),
        stripes: md.expanded.spec.stripes(),
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices: extra,
        esample: md.sample.kept_mask(),
        design: md.expanded.spec.clone(),
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: opts.small,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    result.publish_to_session_at_level(session, opts.level)
}

fn kernel_title(kernel: &str) -> &'static str {
    match kernel {
        "parzen" => "Parzen",
        _ => "Bartlett",
    }
}

/// The row-major matrix with `n` rows and the columns `cols`, written in blocks of rows: one long
/// column at a time would miss the cache at every row.
fn by_rows(cols: &[&[f64]], n: usize, threads: usize) -> Vec<f64> {
    let width = cols.len();
    let mut out = vec![0.0; n * width];
    crate::parallel::for_each_output_block(&mut out, width, threads, |first, part| {
        for (block, rows) in part.chunks_mut(64 * width).enumerate() {
            for (j, col) in cols.iter().enumerate() {
                for (row, &v) in rows.chunks_exact_mut(width).zip(&col[first + block * 64..]) {
                    row[j] = v;
                }
            }
        }
    });
    out
}

/// The first `rows` rows and `cols` columns of the row-major matrix `m` with `width` columns.
fn leading_block(m: &[f64], width: usize, rows: usize, cols: usize) -> Vec<f64> {
    m.chunks_exact(width)
        .take(rows)
        .flat_map(|row| &row[..cols])
        .copied()
        .collect()
}

/// First-stage fitted values `xhat_i = Q z_i` (`Q` is `k x l`): every cell is the sum of
/// `q_aj z_ij` over `j` in order. Zero instruments, most cells of a set of dummies, are skipped:
/// adding a zero does not change a sum.
fn fitted_rows(z: &[f64], q_mat: &[f64], l: usize, k: usize) -> Vec<f64> {
    let q_cols = transpose(q_mat, k, l);
    let mut xhat = vec![0.0; z.len() / l * k];
    // `dispatch` only selects the instruction set.
    faer::traits::pulp::Arch::new().dispatch(
        #[inline(always)]
        || {
            for (out, zi) in xhat.chunks_exact_mut(k).zip(z.chunks_exact(l)) {
                for (q_col, &zij) in q_cols.chunks_exact(k).zip(zi) {
                    if zij != 0.0 {
                        for (cell, q) in out.iter_mut().zip(q_col) {
                            *cell += q * zij;
                        }
                    }
                }
            }
        },
    );
    xhat
}

/// Finite-sample factor of the sandwich variance.
pub(crate) fn small_factor(
    spec: &MomentSpec,
    small: bool,
    n_eff: f64,
    k: usize,
    clusters: Option<(&[usize], usize)>,
) -> f64 {
    match spec {
        // Black-box Stata 19.5: the cluster adjustment `G / (G - 1) * (N - 1) / (N - k)` applies
        // only with `small`.
        MomentSpec::Cluster(_) => {
            let g = clusters.map_or(1, |c| c.1) as f64;
            if !small {
                1.0
            } else if g > 1.0 {
                g / (g - 1.0) * (n_eff - 1.0) / (n_eff - k as f64)
            } else {
                0.0
            }
        }
        _ => {
            if small {
                n_eff / (n_eff - k as f64)
            } else {
                1.0
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// predict (ivregress, newey)
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
enum LinearStat {
    Xb,
    Residuals,
    Stdp,
    Stdf,
    /// `pr(a,b)`, `e(a,b)`, `ystar(a,b)` (`None` bound = missing / unbounded).
    Pr(Option<f64>, Option<f64>),
    Cond(Option<f64>, Option<f64>),
    Ystar(Option<f64>, Option<f64>),
}

fn parse_bounds(arg: Option<&str>) -> Result<(Option<f64>, Option<f64>), SessionError> {
    let raw = arg.unwrap_or("");
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    if parts.len() != 2 {
        return Err(SessionError::syntax(format!("({raw}) invalid")));
    }
    let one = |t: &str| -> Result<Option<f64>, SessionError> {
        if t == "." {
            return Ok(None);
        }
        t.parse::<f64>().map(Some).map_err(|_| {
            SessionError::not_implemented(format!(
                "predict bounds other than numbers or . ({t}) are not implemented"
            ))
        })
    };
    Ok((one(parts[0])?, one(parts[1])?))
}

/// `predict [type] newvar [if] [in] [, xb residuals stdp stdf pr(a,b) e(a,b) ystar(a,b)]` after
/// `ivregress` (all statistics) or `newey` (`xb`, `residuals`, `stdp`).
#[allow(clippy::too_many_lines)]
pub(crate) fn predict_linear_v2(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    let is_iv = est.cmd == "ivregress" || est.cmd == "ivreg";
    let (main_raw, opts_raw) = split_options(rest);
    let mut stat: Option<LinearStat> = None;
    for opt in split_option_tokens(opts_raw) {
        let lower = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref();
        let s = if lower == "xb" {
            LinearStat::Xb
        } else if abbrev(&lower, "residuals", 1) {
            LinearStat::Residuals
        } else if lower == "stdp" {
            LinearStat::Stdp
        } else if is_iv && lower == "stdf" {
            LinearStat::Stdf
        } else if is_iv && lower == "pr" && arg.is_some() {
            let (a, b) = parse_bounds(arg)?;
            LinearStat::Pr(a, b)
        } else if is_iv && lower == "e" && arg.is_some() {
            let (a, b) = parse_bounds(arg)?;
            LinearStat::Cond(a, b)
        } else if is_iv && lower == "ystar" && arg.is_some() {
            let (a, b) = parse_bounds(arg)?;
            LinearStat::Ystar(a, b)
        } else if is_iv && abbrev(&lower, "scores", 3) {
            return Err(SessionError::not_implemented(
                "predict, scores after ivregress is not implemented",
            ));
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        };
        if stat.is_some() {
            return Err(SessionError::runtime(
                198,
                "only one statistic may be specified",
            ));
        }
        stat = Some(s);
    }
    let stat = stat.unwrap_or(LinearStat::Xb);
    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let targets = parse_predict_targets(session, &head, 1, session.default_numeric_type())?;
    if targets.vars.len() > 1 {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    est.design.validate_variables_present(session.dataset())?;
    let k = est.stripes.len();
    let range: Vec<usize> = (0..k).collect();
    let sigma = match est.scalars.get("rmse") {
        Some(crate::session::StataScalar::Float(v)) => *v,
        _ => f64::NAN,
    };
    let normal = statrs::distribution::Normal::new(0.0, 1.0).expect("standard normal");
    let cdf = |z: f64| statrs::distribution::ContinuousCDF::cdf(&normal, z);
    let pdf = |z: f64| statrs::distribution::Continuous::pdf(&normal, z);
    let n_obs = session.dataset().n_obs();
    let mut values: Vec<Option<f64>> = vec![None; n_obs];
    for (row, &active) in mask.iter().enumerate() {
        if !active {
            continue;
        }
        let Some(xrow) =
            est.design
                .evaluate_row(session.dataset(), row, UnseenLevelPolicy::Zero)?
        else {
            continue;
        };
        let xb: f64 = xrow.iter().zip(&est.b).map(|(a, c)| a * c).sum();
        // Standardised bounds and their normal cdf / pdf (unbounded sides at 0 / 1).
        let bounds = |a: Option<f64>, b: Option<f64>| {
            let (fa, pa) = a.map_or((0.0, 0.0), |a| {
                let z = (a - xb) / sigma;
                (cdf(z), pdf(z))
            });
            let (fb, pb) = b.map_or((1.0, 0.0), |b| {
                let z = (b - xb) / sigma;
                (cdf(z), pdf(z))
            });
            (fa, pa, fb, pb)
        };
        let val = match stat {
            LinearStat::Xb => xb,
            LinearStat::Stdp => {
                crate::estimation::discrete::quad_form(&xrow, &est.v, k, &range).sqrt()
            }
            LinearStat::Stdf => (crate::estimation::discrete::quad_form(&xrow, &est.v, k, &range)
                + sigma * sigma)
                .sqrt(),
            LinearStat::Pr(a, b) => {
                let (fa, _, fb, _) = bounds(a, b);
                fb - fa
            }
            LinearStat::Cond(a, b) => {
                let (fa, pa, fb, pb) = bounds(a, b);
                xb + sigma * (pa - pb) / (fb - fa)
            }
            LinearStat::Ystar(a, b) => {
                let (fa, pa, fb, pb) = bounds(a, b);
                let mid = (fb - fa) * xb + sigma * (pa - pb);
                let lo = a.map_or(0.0, |a| fa * a);
                let hi = b.map_or(0.0, |b| (1.0 - fb) * b);
                lo + mid + hi
            }
            LinearStat::Residuals => {
                match session
                    .dataset()
                    .variable(&est.depvar)
                    .and_then(|v| v.data().get_num(row))
                {
                    Some(StataNum::Finite(yv)) => yv - xb,
                    _ => continue,
                }
            }
        };
        if val.is_finite() {
            values[row] = Some(val);
        }
    }
    let dv = &est.depvar;
    let fmt = crate::estimation::ml_common::fmt_value;
    let range_text = |a: Option<f64>, b: Option<f64>, var: &str| match (a, b) {
        (Some(a), Some(b)) => format!("{}<{var}<{}", fmt(a), fmt(b)),
        (None, Some(b)) => format!("{var}<{}", fmt(b)),
        (Some(a), None) => format!("{var}>{}", fmt(a)),
        (None, None) => var.to_string(),
    };
    let label = match stat {
        LinearStat::Xb if is_iv => "Linear prediction".to_string(),
        LinearStat::Xb => "Fitted values".to_string(),
        LinearStat::Residuals => "Residuals".to_string(),
        LinearStat::Stdp if is_iv => "S.E. of the prediction".to_string(),
        LinearStat::Stdp => format!("S.E. of prediction of {dv}"),
        LinearStat::Stdf => "S.E. of the forecast".to_string(),
        LinearStat::Pr(a, b) => format!("Pr({})", range_text(a, b, dv)),
        LinearStat::Cond(a, b) => format!("E({dv}|{})", range_text(a, b, dv)),
        LinearStat::Ystar(a, b) => format!("E({dv}*|{})", range_text(a, b, dv)),
    };
    let (name, ty) = &targets.vars[0];
    add_prediction_variable(session, name, *ty, &values, &label)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_iv_clause_moves_endogenous_block_after_depvar() {
        let (rebuilt, endog, inst) =
            split_iv_clause("y x1 (en en2 = z1 z2) x2 if x1 > 0 [pw=w]").unwrap();
        assert_eq!(endog, "en en2");
        assert_eq!(inst, "z1 z2");
        assert_eq!(rebuilt, "y en en2 x1 x2 if x1 > 0 [pw=w]");
    }

    #[test]
    fn by_rows_transposes_the_columns() {
        for n in [0, 1, 63, 64, 65, 200, 32_769] {
            let cols: Vec<Vec<f64>> = (0..3)
                .map(|j| (0..n).map(|i| (10 * i + j) as f64).collect())
                .collect();
            let cols: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
            let want: Vec<f64> = (0..n * 3)
                .map(|cell| (10 * (cell / 3) + cell % 3) as f64)
                .collect();
            for threads in [1, 3] {
                assert_eq!(by_rows(&cols, n, threads), want, "{n} rows");
                assert!(by_rows(&[], n, threads).is_empty());
            }
        }
    }

    /// The fitted values have the bits of the plain sums, whatever the instruments: dummies,
    /// zeros of both signs, and values whose sums round.
    #[test]
    fn fitted_rows_are_the_plain_sums() {
        for (n, k, l) in [(1, 1, 1), (3, 2, 5), (40, 9, 11), (25, 33, 34)] {
            let q_mat: Vec<f64> = (0..k * l)
                .map(|i| ((i * 37 % 101) as f64 - 50.0) / 7.0 * 10f64.powi(i as i32 % 9 - 4))
                .collect();
            let z: Vec<f64> = (0..n * l)
                .map(|i| match (i / l + 3 * (i % l)) % 7 {
                    0 => 1.0,
                    1 => -0.0,
                    2 => (i as f64 * 0.7).sin() * 1e3,
                    _ => 0.0,
                })
                .collect();
            let got = fitted_rows(&z, &q_mat, l, k);
            for (cell, got) in got.iter().enumerate() {
                let (i, a) = (cell / k, cell % k);
                let mut want = 0.0;
                for j in 0..l {
                    want += q_mat[a * l + j] * z[i * l + j];
                }
                assert_eq!(got.to_bits(), f64::to_bits(want), "{n} {k} {l}: {i} {a}");
            }
        }
    }

    #[test]
    fn bartlett_and_parzen_weights() {
        assert!((kernel_weight("bartlett", 1, 2) - 2.0 / 3.0).abs() < 1e-15);
        assert!((kernel_weight("parzen", 1, 3) - (1.0 - 6.0 / 16.0 + 6.0 / 64.0)).abs() < 1e-15);
        assert!((kernel_weight("parzen", 3, 3) - 2.0 / 64.0).abs() < 1e-15);
    }

    #[test]
    fn hac_meat_pairs_rows_by_time() {
        // Two rows one period apart, scalar scores 1 and 2, one Bartlett lag (weight 1/2).
        let h = [1.0, 2.0];
        let out = hac_meat(&h, 1, &[0, 0], &[1.0, 2.0], 1.0, "bartlett", 1);
        assert!((out[0] - (1.0 + 4.0 + 0.5 * 4.0)).abs() < 1e-12);
    }

    #[test]
    fn lag_partners_need_exact_multiples_of_delta() {
        // `t = 1, 6, 8, 11` with `delta(2)`: only `(6, 8)` is a lag-1 pair (5/2 and 3/2 are not
        // integers), and `(6, 11)`, `(1, 8)` are no lag-2 / lag-4 pairs either.
        let p = ts_lag_partners(&[0; 4], &[1.0, 6.0, 8.0, 11.0], 2.0, 4);
        assert_eq!(p, vec![vec![], vec![], vec![(1, 1)], vec![]]);
        // A grid crossing zero keeps every lag (data order is irrelevant).
        let p = ts_lag_partners(&[0; 3], &[3.0, -1.0, 1.0], 2.0, 2);
        assert_eq!(p, vec![vec![(1, 2), (2, 1)], vec![], vec![(1, 1)]]);
        // A decimal grid is exact to the tolerance; panels never pair across.
        let p = ts_lag_partners(&[0, 0, 1, 1], &[0.1, 0.3, 0.2, 0.3], 0.1, 2);
        assert_eq!(p, vec![vec![], vec![(2, 0)], vec![], vec![(1, 2)]]);
    }
}
