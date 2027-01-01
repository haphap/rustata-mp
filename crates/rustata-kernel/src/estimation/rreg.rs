//! Pure-Rust `rreg` (robust regression).
//!
//! Algorithm (black-box verified against StataNow/SE 19.5 to machine precision):
//! 1. OLS on the full estimation sample; observations with Cook's distance `D > 1` (or a
//!    missing `D`) are excluded from the robust fit (`e(sample) = 0`, `genwt()` missing).
//! 2. Huber IRLS: weights `min(1, c / |u|)` with `c = 1.349`, `u = r / s` and the scale
//!    `s = MAD(r) / 0.6745` (median absolute deviation about the median). Each iteration
//!    computes new weights from the current fit, refits, and stops once that largest absolute
//!    weight change was below `5 * tolerance()`.
//! 3. Biweight IRLS: weights `(1 - (u / c)^2)^2` for `|u| < c` (else `0`) with
//!    `c = 4.685 * tune() / 7`, stopping (after the refit) once the largest weight change was
//!    below `tolerance()`.
//! 4. Pseudovalue standard errors: with `s` the scale behind the final weights `w`, final
//!    residuals `e`, `u = e / s`, `psi = w u`, `m` the sample mean of the biweight
//!    `psi'(u)`, and `K = 1 + (p / #{w > 0}) (1 - m) / m`:
//!    `e(rss) = K^2 s^2 sum(psi^2) / m^2` and `e(V) = e(rss) / e(df_r) (X'X)^{-1}` over the
//!    retained observations. `e(mss)` is the sum of squared deviations of the fitted values.

use std::collections::BTreeMap;

use faer::Mat;

use crate::commands::{extract_if_in, parse_options, split_options};
use crate::dataset::ts_ops::{materialize_ts_columns, with_ts_columns};
use crate::dataset::{ColumnData, StataNum, StataStorageType, StataValue, StataVariable};
use crate::estimation::factor::{
    DesignColumnView, borrow_finite_column, expand_design_matrix_borrowed, parse_factor_varlist,
};
use crate::estimation::gram::{RegressScreen, invert_gram_or_tsqr, solve_wls_gram_or_tsqr};
use crate::estimation::ml_common::screen_class;
use crate::estimation::ols_direct::{
    collinearity_sweep, compute_unit_invariant_wald_f, has_factor_terms, split_first_var_token,
};
use crate::estimation::ordered_products::{Cells, Products, Table};
use crate::estimation::result::{EstimationResult, PredictionLink};
use crate::estimation::sample::{SampleRoleSpec, build_estimation_sample, extract_weight_clause};
use crate::session::{
    MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

/// Huber tuning constant on the `MAD / 0.6745` scale.
const HUBER_C: f64 = 1.349;
/// Biweight tuning constant at the default `tune(7)`.
const BIWEIGHT_C: f64 = 4.685;
/// Rows whose leverages are computed at once.
const LEVERAGE_ROWS: usize = 512;
/// Normal-consistency divisor of the median absolute deviation.
const MAD_NORMAL: f64 = 0.6745;

struct RregOptions {
    tune: f64,
    tolerance: f64,
    iterate: usize,
    genwt: Option<String>,
    level: f64,
}

fn parse_number(name: &str, arg: Option<&str>) -> Result<f64, SessionError> {
    let raw = arg.unwrap_or("").trim();
    raw.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| SessionError::syntax(format!("option {name}() incorrectly specified")))
}

fn parse_rreg_options(opts_raw: &str) -> Result<RregOptions, SessionError> {
    let mut out = RregOptions {
        tune: 7.0,
        tolerance: 0.01,
        iterate: 300,
        genwt: None,
        level: crate::estimation::result::DEFAULT_CONFIDENCE_LEVEL,
    };
    for opt in parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref();
        let is = |full: &str, min: usize| lower.len() >= min && full.starts_with(&lower);
        if is("tune", 2) {
            let v = parse_number("tune", arg)?;
            if v <= 0.0 {
                return Err(SessionError::runtime(198, "tune() must be positive"));
            }
            out.tune = v;
        } else if is("tolerance", 3) {
            let v = parse_number("tolerance", arg)?;
            if v < 0.0 {
                return Err(SessionError::runtime(
                    198,
                    "tolerance() must be nonnegative",
                ));
            }
            out.tolerance = v;
        } else if is("iterate", 4) {
            let v = parse_number("iterate", arg)?;
            // Stata 19.5 rejects `iterate(0)` and negative counts with r(198).
            if v < 1.0 || v.fract() != 0.0 {
                return Err(SessionError::runtime(198, "iterate() invalid"));
            }
            out.iterate = v as usize;
        } else if is("genwt", 3) {
            let name = arg.unwrap_or("").trim();
            if name.is_empty() || name.split_whitespace().count() != 1 {
                return Err(SessionError::syntax(
                    "genwt() requires one new variable name",
                ));
            }
            out.genwt = Some(name.to_string());
        } else if is("level", 1) {
            out.level = crate::estimation::result::parse_level_option(arg)?;
        } else if matches!(lower.as_str(), "nolo" | "nolog" | "lo" | "log") && opt.arg.is_none() {
            // Display-only options.
        } else if lower == "graph" {
            return Err(SessionError::not_implemented(
                "rreg, graph is not implemented",
            ));
        } else if is("noconstant", 3) {
            return Err(SessionError::runtime(198, "option noconstant not allowed"));
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    Ok(out)
}

/// O(N) median via `select_nth_unstable_by` (averaging the two middle order statistics for even counts).
fn median(values: &mut [f64]) -> f64 {
    let n = values.len();
    let mid = n / 2;
    let (lower, &mut hi, _) = values.select_nth_unstable_by(mid, f64::total_cmp);
    if n % 2 == 1 {
        hi
    } else {
        let lo = lower
            .iter()
            .copied()
            .max_by(f64::total_cmp)
            .expect("even n >= 2");
        f64::midpoint(lo, hi)
    }
}

/// Robust scale `MAD / 0.6745` of the residuals, reusing `work` scratch buffer.
fn mad_scale_buf(resid: &[f64], work: &mut Vec<f64>) -> f64 {
    work.clear();
    work.extend_from_slice(resid);
    let center = median(work);
    work.clear();
    work.extend(resid.iter().map(|&r| (r - center).abs()));
    median(work) / MAD_NORMAL
}

type OlsCenteredFit = (Vec<f64>, Mat<f64>, Vec<f64>);

/// Least-squares design over a fixed row set: `k` slope columns (row-major) plus an intercept.
pub(crate) struct Design {
    pub(crate) n: usize,
    pub(crate) k: usize,
    /// Row-major slope values (`n x k`).
    pub(crate) x: Vec<f64>,
    pub(crate) y: Vec<f64>,
    /// Threads that a pass over the rows may use.
    threads: usize,
}

impl Design {
    fn row(&self, i: usize) -> &[f64] {
        &self.x[i * self.k..(i + 1) * self.k]
    }

    fn extract_columns(&self) -> Vec<Vec<f64>> {
        let mut cols = vec![Vec::with_capacity(self.n); self.k];
        for i in 0..self.n {
            let r = self.row(i);
            for j in 0..self.k {
                cols[j].push(r[j]);
            }
        }
        cols
    }

    /// Weighted least squares with an intercept, solved via streaming centered Gram + TSQR
    /// fallback over pre-extracted column slices (avoids rebuilding `N × K` `Mat` every IRLS step).
    fn wls_cols(
        &self,
        cols: &[&[f64]],
        w: &[f64],
        cancel: &crate::session::CancelToken,
    ) -> Result<Vec<f64>, SessionError> {
        let sw: f64 = w.iter().take(self.n).sum();
        if sw <= 0.0 || !sw.is_finite() {
            return Err(SessionError::runtime(2001, "insufficient observations"));
        }
        let (b_slopes, _, xbar, ybar, _) = solve_wls_gram_or_tsqr(
            cols,
            &self.y,
            Some(&w[..self.n]),
            true,
            self.threads,
            cancel,
        )?;
        let mut b = Vec::with_capacity(self.k + 1);
        b.extend_from_slice(&b_slopes);
        let cons = ybar - xbar.iter().zip(&b_slopes).map(|(m, c)| m * c).sum::<f64>();
        b.push(cons);
        if b.iter().any(|v| !v.is_finite()) {
            return Err(SessionError::runtime(2001, "insufficient observations"));
        }
        Ok(b)
    }

    fn fitted(&self, b: &[f64], i: usize) -> f64 {
        b[self.k] + self.row(i).iter().zip(b).map(|(x, c)| x * c).sum::<f64>()
    }

    fn residuals(&self, b: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.n);
        self.residuals_into(b, &mut out);
        out
    }

    fn residuals_into(&self, b: &[f64], out: &mut Vec<f64>) {
        out.clear();
        out.reserve(self.n);
        for i in 0..self.n {
            out.push(self.y[i] - self.fitted(b, i));
        }
    }

    /// Unweighted OLS + `(S, xbar)` in ONE streaming centered Gram + TSQR fallback pass.
    fn ols_with_centered_inv(&self) -> Result<OlsCenteredFit, SessionError> {
        let cols_owned = self.extract_columns();
        let cols: Vec<&[f64]> = cols_owned.iter().map(Vec::as_slice).collect();
        let cancel = crate::session::CancelToken::new();
        let (b_slopes, s_inv, xbar, ybar, _) =
            solve_wls_gram_or_tsqr(&cols, &self.y, None, true, self.threads, &cancel)?;
        let mut b = Vec::with_capacity(self.k + 1);
        b.extend_from_slice(&b_slopes);
        b.push(ybar - xbar.iter().zip(&b_slopes).map(|(m, c)| m * c).sum::<f64>());
        if b.iter().any(|v| !v.is_finite()) {
            return Err(SessionError::runtime(2001, "insufficient observations"));
        }
        Ok((b, s_inv, xbar))
    }

    /// Unweighted `(X'X)^{-1}` (slopes then constant) via the centered block inverse, plus
    /// the centered slope inverse `S` and the column means for leverages.
    pub(crate) fn xtx_inverse(&self) -> (Mat<f64>, Mat<f64>, Vec<f64>) {
        let (n, k) = (self.n, self.k);
        let nf = n as f64;
        let cols_owned = self.extract_columns();
        let cols: Vec<&[f64]> = cols_owned.iter().map(Vec::as_slice).collect();
        let cancel = crate::session::CancelToken::new();
        let (s_inv, xbar, _) = invert_gram_or_tsqr(&cols, None, true, self.threads, &cancel)
            .expect("uncancellable xtx_inverse");
        let s_xbar: Vec<f64> = (0..k)
            .map(|a| (0..k).map(|b| s_inv[(a, b)] * xbar[b]).sum())
            .collect();
        let quad: f64 = xbar.iter().zip(&s_xbar).map(|(m, v)| m * v).sum();
        let mut inv = Mat::<f64>::zeros(k + 1, k + 1);
        for a in 0..k {
            for b in 0..k {
                inv[(a, b)] = s_inv[(a, b)];
            }
            inv[(a, k)] = -s_xbar[a];
            inv[(k, a)] = -s_xbar[a];
        }
        inv[(k, k)] = 1.0 / nf + quad;
        (inv, s_inv, xbar)
    }

    fn subset(&self, rows: &[usize]) -> Self {
        let mut x = Vec::with_capacity(rows.len() * self.k);
        let mut y = Vec::with_capacity(rows.len());
        for &i in rows {
            x.extend_from_slice(self.row(i));
            y.push(self.y[i]);
        }
        Self {
            n: rows.len(),
            k: self.k,
            x,
            y,
            threads: self.threads,
        }
    }
}

/// Indices (into the design rows) that survive the Cook's distance `D <= 1` screen.
fn cooks_screen(design: &Design) -> Result<Vec<usize>, SessionError> {
    let n = design.n;
    let p = design.k + 1;
    let (b, s_inv, xbar) = design.ols_with_centered_inv()?;
    let mut e = Vec::with_capacity(n);
    design.residuals_into(&b, &mut e);
    let rss: f64 = e.iter().map(|v| v * v).sum();
    let s2 = rss / (n as f64 - p as f64);
    let k = design.k;
    let mut keep = Vec::with_capacity(n);
    let inv_n = 1.0 / n as f64;
    // `S`, one column after the other.
    let s: Vec<f64> = (0..k * k).map(|at| s_inv[(at % k, at / k)]).collect();
    for start in (0..n).step_by(LEVERAGE_ROWS) {
        let rows = start..n.min(start + LEVERAGE_ROWS);
        // The rows `x_i - xbar`, and with them the rows `S (x_i - xbar)`.
        let mut xc = Vec::with_capacity(rows.len() * k);
        for i in rows.clone() {
            xc.extend(design.row(i).iter().zip(&xbar).map(|(x, mean)| x - mean));
        }
        let mut sx = vec![0.0; xc.len()];
        let products = Products {
            rows: k,
            x: Table::transposed(&xc, rows.len(), k),
            f: |_| 1.0,
            y: Table::rows(&s, k),
            cells: Cells::All,
        };
        products.add_to(&mut sx, k, design.threads);
        for (at, i) in rows.enumerate() {
            let cells = at * k..(at + 1) * k;
            let products = xc[cells.clone()].iter().zip(&sx[cells]);
            let h = products.fold(inv_n, |h, (x, sx)| h + x * sx);
            let d = e[i] * e[i] * h / (p as f64 * s2 * (1.0 - h) * (1.0 - h));
            if d <= 1.0 {
                keep.push(i);
            }
        }
    }
    Ok(keep)
}

struct RobustFit {
    b: Vec<f64>,
    weights: Vec<f64>,
    /// Scale behind the final (biweight) weights.
    scale: f64,
    /// How many scales were computed on the way.
    scales: usize,
}

fn irls(
    design: &Design,
    opts: &RregOptions,
    cancel: &crate::session::CancelToken,
) -> Result<RobustFit, SessionError> {
    let n = design.n;
    let mut w = vec![1.0; n];
    let mut nw = vec![0.0; n];
    let mut r = Vec::with_capacity(n);
    let mut work = Vec::with_capacity(n);
    let cols_owned = design.extract_columns();
    let cols_ref: Vec<&[f64]> = cols_owned.iter().map(Vec::as_slice).collect();
    let mut b = design.wls_cols(&cols_ref, &w, cancel)?;
    let mut scales = 1;
    for _ in 0..opts.iterate {
        cancel.check()?;
        design.residuals_into(&b, &mut r);
        let s = mad_scale_buf(&r, &mut work);
        scales += 1;
        let mut d = 0.0f64;
        for i in 0..n {
            let u = (r[i] / s).abs();
            let wi = if u <= HUBER_C { 1.0 } else { HUBER_C / u };
            nw[i] = wi;
            d = d.max((wi - w[i]).abs());
        }
        std::mem::swap(&mut w, &mut nw);
        b = design.wls_cols(&cols_ref, &w, cancel)?;
        if d < 5.0 * opts.tolerance {
            break;
        }
    }
    let c = BIWEIGHT_C * opts.tune / 7.0;
    design.residuals_into(&b, &mut r);
    let mut scale = mad_scale_buf(&r, &mut work);
    for iter in 0..opts.iterate {
        cancel.check()?;
        if iter > 0 {
            design.residuals_into(&b, &mut r);
        }
        let s = if iter == 0 {
            scale
        } else {
            scales += 1;
            mad_scale_buf(&r, &mut work)
        };
        let mut d = 0.0f64;
        for i in 0..n {
            let u = r[i] / s;
            let wi = if u.abs() < c {
                let v = u / c;
                let t = 1.0 - v * v;
                t * t
            } else {
                0.0
            };
            nw[i] = wi;
            d = d.max((wi - w[i]).abs());
        }
        std::mem::swap(&mut w, &mut nw);
        scale = s;
        b = design.wls_cols(&cols_ref, &w, cancel)?;
        if d < opts.tolerance {
            break;
        }
    }
    Ok(RobustFit {
        b,
        weights: w,
        scale,
        scales,
    })
}

/// Execute `rreg depvar [indepvars] [if] [in] [, tune(#) genwt(newvar) iterate(#)
/// tolerance(#) nolog level(#)]`.
pub fn exec_rreg(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    crate::estimation::fixreg_bridge::with_interrupt_rollback(session, |session| {
        with_ts_columns(session, true, |session| exec_rreg_inner(session, rest))
    })
}

#[allow(clippy::too_many_lines)]
fn exec_rreg_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let opts = parse_rreg_options(opts_raw)?;
    let (body, weight) = extract_weight_clause(main_raw)?;
    if weight.is_some() {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body)?;
    let (depvar, indep_raw) = split_first_var_token(varlist_raw.trim())?;
    let depvar =
        crate::estimation::factor::strip_depvar_continuous_ops(session.dataset(), &depvar)?;
    if let Some(name) = &opts.genwt
        && session.dataset().variable(name).is_some()
    {
        return Err(SessionError::runtime(
            110,
            format!("{name} already defined"),
        ));
    }
    let indep_expanded =
        crate::estimation::factor::expand_plain_wildcards(session.dataset(), indep_raw)?;
    let parsed_rhs = parse_factor_varlist(&indep_expanded)?;
    let mut ts_terms = vec![depvar.clone()];
    ts_terms.extend(parsed_rhs.referenced_variables());
    materialize_ts_columns(session, &ts_terms)?;

    let mut required_numeric_vars = vec![depvar.clone()];
    required_numeric_vars.extend(parsed_rhs.referenced_variables());
    let sample = build_estimation_sample(
        session,
        &SampleRoleSpec {
            if_expr,
            in_range,
            required_numeric_vars,
            required_any_type_vars: Vec::new(),
            weight: None,
        },
    )?;
    let n_all = sample.n_kept();
    if n_all == 0 {
        // Black-box Stata 19.5: an empty sample keeps the previous estimates.
        return Err(SessionError::runtime(2000, "no observations"));
    }
    session.clear_estimation();
    let threads = session.processors();
    let cancel = session.cancel_token().clone();
    let all_rows = n_all == session.dataset().n_obs();
    let mut expanded =
        expand_design_matrix_borrowed(session.dataset(), &sample, &parsed_rhs, "", true)?;
    let dep_col = session
        .dataset()
        .variable(&depvar)
        .expect("validated depvar")
        .data();
    let y_all = borrow_finite_column(dep_col, sample.kept_rows(), all_rows, &depvar)?.into_owned();
    let cons_idx = expanded.spec.n_cols() - 1;

    // Exact collinearity screen shared with `regress` (centered pivoted Gram + TSQR fallback).
    let mut candidates: Vec<usize> = expanded
        .spec
        .active_col_indices()
        .into_iter()
        .filter(|&c| c != cons_idx)
        .collect();
    let screen = if has_factor_terms(&parsed_rhs) {
        candidates.sort_by_key(|&c| screen_class(&expanded.spec.columns[c]));
        RegressScreen::ByClass
    } else {
        RegressScreen::BySize
    };
    let cand_slices: Vec<&[f64]> = candidates
        .iter()
        .map(|&c| {
            expanded.full_columns[c]
                .as_slice()
                .expect("active slope column slice")
        })
        .collect();
    let (mut slope_cols, dropped_cols) = collinearity_sweep(
        &candidates,
        &cand_slices,
        None,
        true,
        screen,
        threads,
        &cancel,
    )?;
    slope_cols.sort_unstable();
    for c in dropped_cols {
        expanded.spec.mark_collinear_omitted(c);
        expanded.full_columns[c] = DesignColumnView::Zero;
    }
    let k = slope_cols.len();
    let p = k + 1;
    if (n_all as f64) <= p as f64 {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }
    let slope_slices: Vec<&[f64]> = slope_cols
        .iter()
        .map(|&c| {
            expanded.full_columns[c]
                .as_slice()
                .expect("kept slope slice")
        })
        .collect();
    let mut x_all = Vec::with_capacity(n_all * k);
    for i in 0..n_all {
        for s in &slope_slices {
            x_all.push(s[i]);
        }
    }
    let design_spec = expanded.spec;
    drop(expanded.full_columns);
    let full = Design {
        n: n_all,
        k,
        x: x_all,
        y: y_all,
        threads,
    };

    let keep = cooks_screen(&full)?;
    let design = full.subset(&keep);
    let n = design.n;
    if n <= p {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }
    let fit = irls(&design, &opts, &cancel)?;
    // Two medians for each scale, and one more.
    session.skip_sort((2 * fit.scales + 1) * (design.n / 2));

    // Pseudovalue variance.
    let nf = n as f64;
    let c = BIWEIGHT_C * opts.tune / 7.0;
    let e = design.residuals(&fit.b);
    let mut sum_psi2 = 0.0;
    let mut sum_dpsi = 0.0;
    for (i, &ei) in e.iter().enumerate() {
        let u = ei / fit.scale;
        let psi = fit.weights[i] * u;
        sum_psi2 += psi * psi;
        let v = u / c;
        if v.abs() < 1.0 {
            sum_dpsi += (1.0 - v * v) * (1.0 - 5.0 * v * v);
        }
    }
    let m = sum_dpsi / nf;
    let nnz = fit.weights.iter().filter(|&&w| w > 0.0).count() as f64;
    let kk = 1.0 + (p as f64 / nnz) * (1.0 - m) / m;
    let rss = kk * kk * fit.scale * fit.scale * sum_psi2 / (m * m);
    let df_r = nf - p as f64;
    let sigma2 = rss / df_r;
    let (xtx_inv, _, _) = design.xtx_inverse();
    let v_kept = Mat::<f64>::from_fn(p, p, |a, b| sigma2 * xtx_inv[(a, b)]);

    let fitted: Vec<f64> = (0..n).map(|i| design.fitted(&fit.b, i)).collect();
    let fbar = fitted.iter().sum::<f64>() / nf;
    let mss: f64 = fitted.iter().map(|v| (v - fbar) * (v - fbar)).sum();
    let r2 = mss / (mss + rss);
    let r2_a = 1.0 - (1.0 - r2) * (nf - 1.0) / df_r;
    let test: Vec<usize> = (0..k).collect();
    let f_stat = if k == 0 {
        Some(0.0)
    } else {
        compute_unit_invariant_wald_f(&fit.b, &v_kept, &test)
    };

    // Embed into the full stripe layout (slopes in stripe order, then `_cons`).
    let mut kept_full: Vec<usize> = slope_cols.clone();
    kept_full.push(cons_idx);
    let k_total = design_spec.n_cols();
    let mut b_full = vec![0.0; k_total];
    let mut v_full = vec![0.0; k_total * k_total];
    for (a, &fa) in kept_full.iter().enumerate() {
        b_full[fa] = fit.b[a];
        for (bb, &fb) in kept_full.iter().enumerate() {
            v_full[fa * k_total + fb] = 0.5 * (v_kept[(a, bb)] + v_kept[(bb, a)]);
        }
    }

    // `e(beta)`: standardized slopes `b sd(x) / sqrt((mss + rss) / (N - 1))`.
    let sd_y = ((mss + rss) / (nf - 1.0)).sqrt();
    let stripes = design_spec.stripes();
    let mut beta = vec![MatrixCell::Finite(0.0); k_total - 1];
    for (a, &fa) in slope_cols.iter().enumerate() {
        let col: Vec<f64> = (0..n).map(|i| design.x[i * k + a]).collect();
        let mean = col.iter().sum::<f64>() / nf;
        let sd = (col.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (nf - 1.0)).sqrt();
        beta[fa] = MatrixCell::Finite(fit.b[a] * sd / sd_y);
    }
    let beta_matrix = StataMatrix::new(
        1,
        k_total - 1,
        vec![(String::new(), "r1".to_string())],
        stripes[..k_total - 1].to_vec(),
        beta,
    );

    let mut scalars = BTreeMap::new();
    let mut put = |key: &str, v: Option<f64>| {
        scalars.insert(
            key.to_string(),
            v.filter(|x| x.is_finite()).map_or(
                StataScalar::Missing(StataMissing::Dot),
                StataScalar::from_f64,
            ),
        );
    };
    put("N", Some(nf));
    put("sum_w", Some(nf));
    put("df_m", Some(k as f64));
    put("df_r", Some(df_r));
    put("F", f_stat);
    put("r2", Some(r2));
    put("rmse", Some(sigma2.sqrt()));
    put("mss", Some(mss));
    put("rss", Some(rss));
    put("r2_a", Some(r2_a));
    put("rank", Some(p as f64));

    let mut macros = BTreeMap::new();
    for (key, val) in [
        ("_r_z_abs__CL", "|t|"),
        ("_r_z__CL", "t"),
        ("cmd", "rreg"),
        ("title", "Robust regression"),
        ("marginsok", "XB default"),
        ("predict", "rreg_p"),
        ("properties", "b V"),
        ("model", "ols"),
    ] {
        macros.insert(key.to_string(), val.to_string());
    }
    macros.insert("cmdline".to_string(), format!("rreg {}", rest.trim()));
    macros.insert("depvar".to_string(), depvar.clone());
    if let Some(name) = &opts.genwt {
        macros.insert("genwt".to_string(), name.clone());
    }
    let mut extra_matrices = BTreeMap::new();
    // An intercept-only fit has no standardized slopes: Stata posts no `e(beta)`.
    if k > 0 {
        extra_matrices.insert("beta".to_string(), beta_matrix);
    }

    let mut kept = keep.iter().copied().peekable();
    // Both are in ascending order.
    let dropped_rows: Vec<usize> = (0..n_all)
        .filter(|&i| kept.next_if_eq(&i).is_none())
        .collect();
    let solver_map = sample.project_solver_drops(&dropped_rows)?;

    if let Some(name) = &opts.genwt {
        let n_obs = session.dataset().n_obs();
        let mut col = ColumnData::empty_of_type(StataStorageType::Double, n_obs);
        for (j, &i) in keep.iter().enumerate() {
            let row = sample.kept_rows()[i];
            col.set_value(row, StataValue::Numeric(StataNum::from_f64(fit.weights[j])))?;
        }
        let mut var = StataVariable::new(name, col);
        var.label = Some("Robust Regression Weight".to_string());
        session.dataset_mut().add_variable(var)?;
    }

    let result = EstimationResult {
        cmd: "rreg".to_string(),
        depvar,
        title: "Robust regression".to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices,
        esample: solver_map.esample_mask(),
        design: design_spec,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: true,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    result.publish_to_session_at_level(session, opts.level)
}
