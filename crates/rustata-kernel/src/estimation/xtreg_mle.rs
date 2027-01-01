//! Clean-room native Rust random-effects Gaussian panel maximum likelihood (`xtreg, mle`).
//!
//! Fits the random-effects linear panel model
//! `y_{it} = x_{it}' beta + u_i + e_{it}`, `u_i ~ N(0, sigma_u^2)`, `e_{it} ~ N(0, sigma_e^2)`
//! by Newton–Raphson in `(beta, sigma_u, sigma_e)` with closed-form analytical scores and
//! information matrix (`OIM`), plus the panel/cluster-robust sandwich VCE.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::ops::Range;

use crate::dataset::{StataNum, StataValue};
use crate::estimation::factor::{FittedComponent, expand_design_matrix};
use crate::estimation::fixreg_bridge::extract_numeric_cow;
use crate::estimation::gram::{
    screen_collinear_sequential, stream_centered_gram, stream_uncentered_gram,
};
use crate::estimation::group_numbers::number_groups;
use crate::estimation::heavy_math::DesignScale;
use crate::estimation::ml_common::{
    chi2_tail, cross, embed, gather_x, put, put_macros, put_weight_macros, screen_collinear,
    sym_invsym_pivoted, wald_invsym,
};
use crate::estimation::ordered_products::{Cells, FEW_COLS, Products, Table};
use crate::estimation::result::{DisplayOptions, EstimationResult, PredictionLink};
use crate::estimation::sample::{SampleRoleSpec, WeightSpec};
use crate::estimation::xtreg::{
    COLLINEAR_TOL, XtVarlist, XtVce, float_matrix, largest_norm_basis, number_clusters,
    panel_effects, panel_sample, parse_xt_varlist,
};
use crate::session::{SessionError, StataSession};

struct PanelGroup {
    key_val: f64,
    rows: Vec<usize>,
    weight: f64,
    t_f: f64,
    /// Whether `e(N_g)`, `e(g_*)` and the panel counts of the starting values include this panel.
    counted: bool,
}

/// The fitted `(beta, sigma_u, sigma_e)` and its panel scores, with the log likelihood and
/// `invsym(-H)`.
struct MleFit {
    b: Vec<f64>,
    sigma_u: f64,
    sigma_e: f64,
    ll: f64,
    bread: Vec<f64>,
    /// The sums of the panel scores.
    score: Vec<f64>,
    /// See [`PanelDesign::scores_by_panel`].
    panel_scores: Vec<f64>,
}

/// Solve symmetric linear system `A x = b` (`p x p`) via pivoted Gaussian elimination.
fn solve_sym_small(a: &[f64], b: &[f64], p: usize) -> Option<Vec<f64>> {
    if p == 0 {
        return Some(Vec::new());
    }
    let mut m = vec![0.0; p * (p + 1)];
    for i in 0..p {
        for j in 0..p {
            m[i * (p + 1) + j] = a[i * p + j];
        }
        m[i * (p + 1) + p] = b[i];
    }
    for col in 0..p {
        let mut piv = col;
        let mut best = m[col * (p + 1) + col].abs();
        for r in (col + 1)..p {
            let v = m[r * (p + 1) + col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if !best.is_finite() || best <= 1e-30 {
            return None;
        }
        if piv != col {
            for k in col..=p {
                m.swap(col * (p + 1) + k, piv * (p + 1) + k);
            }
        }
        let d = m[col * (p + 1) + col];
        for r in (col + 1)..p {
            let factor = m[r * (p + 1) + col] / d;
            if factor == 0.0 {
                continue;
            }
            for k in (col + 1)..=p {
                m[r * (p + 1) + k] -= factor * m[col * (p + 1) + k];
            }
        }
    }
    let mut x = vec![0.0; p];
    for i in (0..p).rev() {
        let mut s = m[i * (p + 1) + p];
        for j in (i + 1)..p {
            s -= m[i * (p + 1) + j] * x[j];
        }
        let val = s / m[i * (p + 1) + i];
        if !val.is_finite() {
            return None;
        }
        x[i] = val;
    }
    Some(x)
}

/// Weighted least squares on a row-major design.
struct PooledOls {
    b: Vec<f64>,
    resid: Vec<f64>,
    rss: f64,
    /// `rss / (sum(w) - px)`, and zero when the truncated weight total leaves no degree of freedom.
    s2: f64,
}

fn pooled_ols(x: &[f64], y: &[f64], w: &[f64], px: usize) -> Option<PooledOls> {
    let xtx = cross(x, x, w, y.len(), px, px);
    let mut xty = vec![0.0; px];
    for ((xr, wi), yi) in x.chunks_exact(px).zip(w).zip(y) {
        for (sum, x) in xty.iter_mut().zip(xr) {
            *sum += wi * x * yi;
        }
    }
    let b = solve_sym_small(&xtx, &xty, px)?;
    // The mean of a constant outcome is inexact, which would leave noise in place of an exact fit.
    if px == 1 && x.iter().all(|v| *v == x[0]) && y.iter().all(|v| *v == y[0]) {
        return Some(PooledOls {
            b: vec![y[0] / x[0]],
            resid: vec![0.0; y.len()],
            rss: 0.0,
            s2: 0.0,
        });
    }
    let resid: Vec<f64> = (y.iter().zip(fitted(x, &b)))
        .map(|(yi, xb)| yi - xb)
        .collect();
    let rss: f64 = resid.iter().zip(w).map(|(r, wi)| wi * r * r).sum();
    let total = total_weight(w);
    let s2 = if total.floor() > px as f64 {
        rss / (total - px as f64)
    } else {
        0.0
    };
    Some(PooledOls { b, resid, rss, s2 })
}

/// `x_i'b` for each row of `x`, with the products added in the order of the columns. Several rows go
/// side by side, so that none waits for its own last sum.
fn fitted(x: &[f64], b: &[f64]) -> Vec<f64> {
    const ROWS: usize = 8;
    let mut fit = vec![-0.0; x.len() / b.len()];
    for (fit, x) in fit.chunks_mut(ROWS).zip(x.chunks(ROWS * b.len())) {
        for (j, bj) in b.iter().enumerate() {
            for (sum, x) in fit.iter_mut().zip(x[j..].iter().step_by(b.len())) {
                *sum += x * bj;
            }
        }
    }
    fit
}

/// The weight total without accumulated rounding: iweights that add up to the number of
/// coefficients leave exactly zero residual degrees of freedom.
fn total_weight(w: &[f64]) -> f64 {
    let (sum, lost) = w.iter().fold((0.0_f64, 0.0), |(sum, lost), &x| {
        let next = sum + x;
        let error = if sum.abs() >= x.abs() {
            (sum - next) + x
        } else {
            (x - next) + sum
        };
        (next, lost + error)
    });
    sum + lost
}

/// Newton–Raphson fit in `(beta, sigma_u, sigma_e)` along Stata 19.5's own path (black-box
/// `iterate(#)` dumps of 220 synthetic panels, with intraclass correlations up to 0.999, agree to
/// rounding at every step).
///
/// It starts at pooled OLS with the moment estimates `sigma_e^2 = s^2 - sigma_u^2` and
/// `sigma_u^2 = max(0, (sum_i T_i rbar_i^2 - N_g s^2) / (N - N_g))`, whose sums ignore iweights. A
/// parameter that `invsym(-H)` drops, which happens whenever `-H` is not positive definite, gets a
/// zero step and a zero VCE row; so a start of `sigma_u = 0` stays there even when the likelihood
/// rises in `sigma_u`, and `sigma_e` can settle short of the maximum.
/// The pivot order depends on the units, so all of this works in the original coordinates. A step
/// that lowers the log likelihood is halved, and a sigma that crosses zero changes its sign. The
/// fit converges once every step is below `1e-4 (|theta| + 1e-3)`: the estimates still take that
/// last step, but `e(ll)` and `e(V)` follow it only when it gains more than `5e-6`.
fn fit_re_newton(
    design: &PanelDesign,
    ols: PooledOls,
    iterate: usize,
    threads: usize,
) -> Result<MleFit, SessionError> {
    let panels = design.panels;
    let PooledOls { b, resid, s2, .. } = ols;
    let px = b.len();
    let between: f64 = panels
        .iter()
        .map(|g| g.rows.iter().map(|&r| resid[r]).sum::<f64>().powi(2) / g.t_f)
        .sum();
    let (n_f, g_f) = (panels.iter().filter(|g| g.counted))
        .fold((0.0, 0.0), |(n_f, g_f), g| (n_f + g.t_f, g_f + 1.0));
    let v_u = if n_f > g_f {
        ((between - g_f * s2) / (n_f - g_f)).max(0.0)
    } else {
        0.0
    };
    let mut theta = b;
    theta.extend([v_u.sqrt(), (s2 - v_u).max(0.0).sqrt()]);
    let eval = |t: &[f64]| -> MleFit {
        let at = design.evaluate(&t[..px], t[px], t[px + 1], threads);
        MleFit {
            b: t[..px].to_vec(),
            sigma_u: t[px],
            sigma_e: t[px + 1],
            ll: at.ll,
            bread: sym_invsym_pivoted(&at.neg_h, px + 2).0,
            score: at.score,
            panel_scores: at.panel_scores,
        }
    };

    let mut cur = eval(&theta);
    let missing_ll = !cur.ll.is_finite();
    if missing_ll {
        cur.bread.fill(f64::NAN);
    }
    if missing_ll && iterate > 0 {
        // iweights can leave no residual degrees of freedom or start `sigma_e` at zero.
        return Err(SessionError::runtime(
            430,
            "convergence not achieved: the log likelihood is missing at the starting values",
        ));
    }
    for _ in 0..iterate {
        let score = &cur.score;
        let mut step: Vec<f64> = cur
            .bread
            .chunks_exact(px + 2)
            .map(|row| row.iter().zip(score).map(|(v, g)| v * g).sum())
            .collect();
        let mut halvings = 0;
        let (trial, mut next) = loop {
            let mut trial: Vec<f64> = theta.iter().zip(&step).map(|(t, d)| t + d).collect();
            trial[px..]
                .iter_mut()
                .for_each(|sigma| *sigma = sigma.abs());
            let next = eval(&trial);
            if next.ll >= cur.ll - 1e-11 * cur.ll.abs() || halvings == 100 {
                break (trial, next);
            }
            step.iter_mut().for_each(|d| *d *= 0.5);
            halvings += 1;
        };
        if !next.ll.is_finite() {
            break;
        }
        // The absolute part of the step test is met at once by outcomes scaled below 1e-5. Stata goes
        // on there while the likelihood still has something to gain.
        let gain: f64 = step.iter().zip(score).map(|(d, g)| d * g).sum();
        let mut moves = step.iter().zip(&theta);
        if gain < 0.0125 && moves.all(|(d, t)| d.abs() < 1e-4 * (t.abs() + 1e-3)) {
            if next.ll - cur.ll <= 5e-6 {
                next.ll = cur.ll;
                next.bread = cur.bread;
            }
            return Ok(next);
        }
        theta = trial;
        cur = next;
    }
    Ok(cur)
}

/// The regressors, by panels. A regressor that is zero in every row of a panel, as most of many
/// dummies are, is left out there: it would only add zeros to sums that start at `0.0`, which changes
/// none of their bits as long as all numbers are finite.
struct PanelDesign<'a> {
    x: &'a [f64],
    y: &'a [f64],
    px: usize,
    panels: &'a [PanelGroup],
    blocks: Vec<Block>,
}

/// Panels, one after the other, in which the same regressors are not left out.
struct Block {
    panels: Range<usize>,
    /// These regressors, ascending.
    columns: Vec<usize>,
    /// For each panel its rows without the panel means, and then the means.
    deviations: Vec<f64>,
}

/// The log likelihood, the negative observed Hessian (`(px + 2) x (px + 2)`) and the scores in
/// `(b, sigma_u, sigma_e)`.
struct Likelihood {
    ll: f64,
    neg_h: Vec<f64>,
    /// The sums of the panel scores.
    score: Vec<f64>,
    /// See [`PanelDesign::scores_by_panel`].
    panel_scores: Vec<f64>,
}

impl<'a> PanelDesign<'a> {
    fn new(x: &'a [f64], y: &'a [f64], panels: &'a [PanelGroup]) -> Self {
        // Few regressors are not worth the search.
        Self::with_columns(x, y, panels, x.len() / y.len() < FEW_COLS)
    }

    /// `all`: leave no regressor out.
    fn with_columns(x: &'a [f64], y: &'a [f64], panels: &'a [PanelGroup], all: bool) -> Self {
        let px = x.len() / y.len();
        let mut blocks: Vec<Block> = Vec::new();
        if all {
            blocks.push(Block {
                panels: 0..panels.len(),
                columns: (0..px).collect(),
                deviations: Vec::new(),
            });
        }
        let mut used = vec![false; px];
        for (i, g) in panels.iter().enumerate().filter(|_| !all) {
            used.fill(false);
            for &row in &g.rows {
                for (used, x) in used.iter_mut().zip(&x[row * px..]) {
                    *used |= *x != 0.0;
                }
            }
            let columns = (0..px).filter(|&j| used[j]);
            match blocks.last_mut() {
                Some(last) if columns.clone().eq(last.columns.iter().copied()) => {
                    last.panels.end = i + 1;
                }
                _ => blocks.push(Block {
                    panels: i..i + 1,
                    columns: columns.collect(),
                    deviations: Vec::new(),
                }),
            }
        }
        for block in &mut blocks {
            let columns = &block.columns;
            let panels = &panels[block.panels.clone()];
            let rows: usize = panels.iter().map(|g| g.rows.len() + 1).sum();
            block.deviations.reserve_exact(rows * columns.len());
            let mut means = vec![0.0; columns.len()];
            for g in panels {
                let row_of = |row: usize| {
                    let x = &x[row * px..(row + 1) * px];
                    columns.iter().map(|&j| x[j])
                };
                means.fill(0.0);
                for &row in &g.rows {
                    for (sum, x) in means.iter_mut().zip(row_of(row)) {
                        *sum += x;
                    }
                }
                let inv_t = 1.0 / g.t_f;
                means.iter_mut().for_each(|mean| *mean *= inv_t);
                for &row in &g.rows {
                    let deviations = row_of(row).zip(&means).map(|(x, mean)| x - mean);
                    block.deviations.extend(deviations);
                }
                block.deviations.extend_from_slice(&means);
            }
        }
        Self {
            x,
            y,
            px,
            panels,
            blocks,
        }
    }

    fn evaluate(&self, b: &[f64], sigma_u: f64, sigma_e: f64, threads: usize) -> Likelihood {
        let (new, finite) = self.sums(b, sigma_u, sigma_e, threads);
        let nothing_left_out = || {
            self.blocks
                .iter()
                .all(|block| block.columns.len() == self.px)
        };
        if finite || nothing_left_out() {
            return new;
        }
        // Zero times an infinite number is missing, so the zeros count.
        let all = Self::with_columns(self.x, self.y, self.panels, true);
        all.sums(b, sigma_u, sigma_e, threads).0
    }

    /// The log likelihood and its derivatives, and whether every number was finite.
    fn sums(&self, b: &[f64], sigma_u: f64, sigma_e: f64, threads: usize) -> (Likelihood, bool) {
        let px = self.px;
        let p_tot = px + 2;
        let idx_u = px;
        let idx_e = px + 1;
        let v_u = sigma_u * sigma_u;
        let v_e = sigma_e * sigma_e;
        let inv_ve = 1.0 / v_e;
        let (ln_ve, ln_2pi) = (v_e.ln(), (2.0 * PI).ln());
        // The last `d_i` and its logarithm: panels of the same length share them.
        let (mut last_d, mut ln_d) = (f64::NAN, 0.0);

        let mut ll = 0.0;
        let mut neg_h = vec![0.0; p_tot * p_tot];
        let mut score = vec![0.0; p_tot];
        let scores = |block: &Block| block.panels.len() * (block.columns.len() + 2);
        let mut panel_scores = vec![0.0; self.blocks.iter().map(scores).sum()];
        let mut scores_left = panel_scores.as_mut_slice();
        let mut finite = b.iter().all(|v| v.is_finite());
        // Then no regressor is left out, and the products are added row by row.
        let few = px < FEW_COLS;
        // The residuals of a panel, the factors of the rows of a block and some of its cells.
        let (mut resid, mut cells) = (Vec::new(), Vec::new());
        let factor_count = self.y.len() + self.panels.len();
        let mut factors = Vec::with_capacity(if few { 0 } else { factor_count });

        for block in &self.blocks {
            let (columns, m) = (&block.columns, block.columns.len());
            let mut deviations = block.deviations.as_slice();
            factors.clear();
            for g in &self.panels[block.panels.clone()] {
                let t = g.t_f;
                let inv_t = 1.0 / t;
                let d_i = v_e + t * v_u;
                let wg = g.weight;
                if d_i != last_d {
                    (last_d, ln_d) = (d_i, d_i.ln());
                }

                let (within, rest) = deviations.split_at(g.rows.len() * m);
                let (means, rest) = rest.split_at(m);
                deviations = rest;

                // `x'b` in the order of the columns, for all rows side by side.
                resid.clear();
                if few {
                    let x_row = |row: usize| &self.x[row * px..(row + 1) * px];
                    let xb = |row| (x_row(row).iter().zip(b)).fold(0.0, |sum, (x, b)| sum + x * b);
                    resid.extend(g.rows.iter().map(|&row| self.y[row] - xb(row)));
                } else {
                    resid.resize(g.rows.len(), 0.0);
                    for &j in columns {
                        for (xb, &row) in resid.iter_mut().zip(&g.rows) {
                            *xb += self.x[row * px + j] * b[j];
                        }
                    }
                    for (r, &row) in resid.iter_mut().zip(&g.rows) {
                        *r = self.y[row] - *r;
                    }
                }
                let mut rbar = 0.0_f64;
                resid.iter().for_each(|r| rbar += r);
                rbar *= inv_t;

                // The products of the regressors and the residuals within the panel, and then the
                // exact panel scores (unweighted by `wg`; `wg` applied below).
                let (sc, rest) = scores_left.split_at_mut(m + 2);
                scores_left = rest;
                let mut ssw = 0.0_f64;
                // `-d^2 ell / d beta d beta'` within the panel and between the panels: the factors of
                // the products of its rows.
                let (coeff_w, coeff_b) = (wg * inv_ve, wg * t / d_i);
                for (i, r) in resid.iter().enumerate() {
                    let rw = r - rbar;
                    ssw += rw * rw;
                    let within = &within[i * m..(i + 1) * m];
                    if few {
                        for (j, xw) in within.iter().enumerate() {
                            sc[j] += xw * rw;
                            add_products(&mut neg_h[j * p_tot..], coeff_w * xw, within, j);
                        }
                    } else {
                        for (sum, xw) in sc.iter_mut().zip(within) {
                            *sum += xw * rw;
                        }
                    }
                }
                if few {
                    for (j, mean) in means.iter().enumerate() {
                        add_products(&mut neg_h[j * p_tot..], coeff_b * mean, means, j);
                    }
                } else {
                    factors.resize(factors.len() + g.rows.len(), coeff_w);
                    factors.push(coeff_b);
                }

                let t_rbar2 = t * rbar * rbar;
                ll -= 0.5
                    * wg
                    * (ssw * inv_ve + t_rbar2 / d_i + ln_d + (t - 1.0) * ln_ve + t * ln_2pi);
                let g_u = 0.5 * (t / d_i) * (t_rbar2 / d_i - 1.0);
                let g_e = 0.5 * ((ssw * inv_ve - (t - 1.0)) * inv_ve + (t_rbar2 / d_i - 1.0) / d_i);

                // Cross-terms `-d^2 ell / d beta d sigma_u` and `-d^2 ell / d beta d sigma_e`.
                let c_bu = wg * 2.0 * sigma_u * t * t * rbar / (d_i * d_i);
                let c_be_w = wg * 2.0 * sigma_e * inv_ve * inv_ve;
                let c_be_b = wg * 2.0 * sigma_e * t * rbar / (d_i * d_i);
                let c_b = t * rbar / d_i;
                for ((&j, mean), sc) in columns.iter().zip(means).zip(&mut *sc) {
                    let xw_rw = *sc;
                    neg_h[idx_u * p_tot + j] += c_bu * mean;
                    neg_h[idx_e * p_tot + j] += c_be_w * xw_rw + c_be_b * mean;
                    *sc = xw_rw * inv_ve + c_b * mean;
                }
                sc[m] = 2.0 * sigma_u * g_u;
                sc[m + 1] = 2.0 * sigma_e * g_e;

                // Variance-component block `-(d^2 ell / d (s_u, s_e)^2)`.
                let h_uu_v = 0.5 * (t * t / (d_i * d_i)) * (1.0 - 2.0 * t_rbar2 / d_i);
                let h_ee_v = 0.5
                    * (((t - 1.0) - 2.0 * ssw * inv_ve) * inv_ve * inv_ve
                        + (1.0 - 2.0 * t_rbar2 / d_i) / (d_i * d_i));
                let h_ue_v = 0.5 * (t / (d_i * d_i)) * (1.0 - 2.0 * t_rbar2 / d_i);

                neg_h[idx_u * p_tot + idx_u] += -wg * (2.0 * g_u + 4.0 * v_u * h_uu_v);
                neg_h[idx_e * p_tot + idx_e] += -wg * (2.0 * g_e + 4.0 * v_e * h_ee_v);
                neg_h[idx_e * p_tot + idx_u] += -wg * (4.0 * sigma_u * sigma_e * h_ue_v);

                sc.iter_mut().for_each(|sc| *sc *= wg);
                for (&j, sc) in columns.iter().zip(&*sc) {
                    score[j] += sc;
                }
                score[idx_u] += sc[m];
                score[idx_e] += sc[m + 1];
                // At worst this is infinite for large numbers without need.
                let factors = coeff_w + coeff_b + inv_ve + c_b + c_bu + c_be_w + c_be_b;
                finite &= factors.is_finite();
            }
            if few {
                continue;
            }

            let factors = &factors;
            let products = Products {
                rows: factors.len(),
                x: Table::rows(&block.deviations, m),
                f: |row: usize| factors[row],
                y: Table::rows(&block.deviations, m),
                cells: Cells::Lower,
            };
            if m == px {
                products.add_to(&mut neg_h, p_tot, threads);
                continue;
            }
            cells.clear();
            cells.resize(m * m, 0.0);
            let pairs = || {
                (0..m).flat_map(move |a| {
                    (0..=a).map(move |c| (a * m + c, columns[a] * p_tot + columns[c]))
                })
            };
            pairs().for_each(|(cell, from)| cells[cell] = neg_h[from]);
            products.add_to(&mut cells, m, threads);
            pairs().for_each(|(cell, to)| neg_h[to] = cells[cell]);
        }

        for j in 0..p_tot {
            for k in 0..j {
                neg_h[k * p_tot + j] = neg_h[j * p_tot + k];
            }
        }
        finite &= ll.is_finite() && neg_h.iter().chain(&score).all(|v| v.is_finite());
        let new = Likelihood {
            ll,
            neg_h,
            score,
            panel_scores,
        };
        (new, finite)
    }

    /// Hands out the scores of each panel: its number, the regressors that are not left out in it, and
    /// their scores with those of `sigma_u` and `sigma_e` behind them.
    fn scores_by_panel<'s>(
        &'s self,
        mut scores: &'s [f64],
    ) -> impl Iterator<Item = (usize, &'s [usize], &'s [f64])> {
        let blocks = self.blocks.iter();
        let panels = blocks.flat_map(|block| (block.panels.clone()).map(move |g| (g, block)));
        panels.map(move |(g, block)| {
            let (own, rest) = scores.split_at(block.columns.len() + 2);
            scores = rest;
            (g, block.columns.as_slice(), own)
        })
    }
}

/// `cells[k] += f x[k]` for each `k` up to `last`: a plain loop, since there are few of them.
#[inline]
fn add_products(cells: &mut [f64], f: f64, x: &[f64], last: usize) {
    for k in 0..=last {
        cells[k] += f * x[k];
    }
}

/// Execute random-effects Gaussian panel ML (`xtreg depvar [indepvars] [if] [in] [iw], mle [...]`).
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
pub(crate) fn exec_xtreg_mle(
    session: &mut StataSession,
    rest: &str,
    varlist: &str,
    if_expr: Option<String>,
    in_range: Option<crate::commands::InRange>,
    weight: Option<WeightSpec>,
    panel: &str,
    vce: &XtVce,
    noconstant: bool,
    iterate: usize,
    level: f64,
    display: DisplayOptions,
) -> Result<(), SessionError> {
    if weight.is_some() && !matches!(vce, XtVce::Conventional) {
        return Err(SessionError::runtime(
            198,
            "vce(robust) and vce(cluster) not allowed with iweights",
        ));
    }
    let XtVarlist {
        depvar,
        rhs_raw,
        parsed_rhs,
        required_numeric_vars,
    } = parse_xt_varlist(session, varlist, panel)?;
    let mut role = SampleRoleSpec {
        if_expr,
        in_range,
        required_numeric_vars,
        weight: weight.clone(),
        ..SampleRoleSpec::default()
    };
    let sample = panel_sample(session, panel, &mut role, false)?;
    let n = sample.n_kept();
    if n < 2 {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }

    let kept_rows = sample.kept_rows();
    let ds = session.dataset();
    let y: Vec<f64> = extract_numeric_cow(ds, &depvar, kept_rows)?.into_owned();
    let panel_vals: Vec<f64> = extract_numeric_cow(ds, panel, kept_rows)?.into_owned();
    let obs_w: Vec<f64> = sample
        .weights()
        .map_or_else(|| vec![1.0; n], <[f64]>::to_vec);
    if obs_w.iter().any(|&w| !w.is_finite() || w <= 0.0) {
        return Err(SessionError::runtime(402, "negative or zero weights"));
    }

    // Group observations by panel and enforce constant `[iweight]` within panel (Stata 19.5 r(199)).
    let (panel_of_obs, first_row) = number_groups(&panel_vals);
    let mut panels: Vec<PanelGroup> = (first_row.iter())
        .map(|&i| PanelGroup {
            key_val: panel_vals[i],
            rows: Vec::new(),
            weight: obs_w[i],
            t_f: 0.0,
            counted: true,
        })
        .collect();
    for (i, &gi) in panel_of_obs.iter().enumerate() {
        if weight.is_some() {
            let pw = panels[gi].weight;
            if (obs_w[i] - pw).abs() > 1e-9 * pw.abs().max(1.0) {
                return Err(SessionError::runtime(
                    199,
                    format!("weight must be constant within {panel}"),
                ));
            }
        }
        panels[gi].rows.push(i);
    }
    for g in &mut panels {
        g.t_f = g.rows.len() as f64;
    }
    let n_g = panels.len();
    // Black-box Stata 19.5 counts panels in data sorted by sample status, then panel: when the last
    // panel among the excluded rows is also the first panel of the sample, the two run together and
    // that panel is missing from `e(N_g)` and `e(g_*)`. The fit still uses it, but the panel
    // and observation counts of its starting values leave it out too. That holds for a sample of a
    // single panel as well, which then reports no panel at all.
    let first_panel = panels
        .iter()
        .map(|g| g.key_val)
        .fold(f64::INFINITY, f64::min);
    let mut in_sample = kept_rows.iter().peekable();
    let last_excluded = (0..ds.n_obs())
        .filter(|row| in_sample.next_if_eq(&row).is_none())
        .map(
            |row| match ds.variable(panel).and_then(|v| v.data().get(row)) {
                Some(StataValue::Numeric(StataNum::Finite(v))) => v,
                _ => f64::INFINITY,
            },
        )
        .fold(f64::NEG_INFINITY, f64::max);
    for g in &mut panels {
        g.counted = g.key_val != first_panel || last_excluded != first_panel;
    }
    let sizes: Vec<f64> = (panels.iter().filter(|g| g.counted))
        .map(|g| g.rows.len() as f64)
        .collect();
    let g_min = sizes.iter().copied().fold(f64::NAN, f64::min);
    let g_max = sizes.iter().copied().fold(f64::NAN, f64::max);
    let g_avg = sizes.iter().sum::<f64>() / sizes.len() as f64;

    // Expand equation-1 design matrix (`depvar:` equation prefix matching Stata `xtreg, mle`).
    let include_constant = !noconstant;
    let mut x_exp = expand_design_matrix(ds, &sample, &parsed_rhs, &depvar, include_constant)?;
    let all_rows: Vec<usize> = (0..n).collect();
    // Two unweighted checks sweep the raw cross products in order. The first drops collinear
    // regressors; the second puts the outcome behind `_cons` and lets nothing drop out, not even a
    // regressor that only the outcome makes collinear.
    let mut kept_x = screen_collinear(&mut x_exp, &all_rows, &vec![1.0; n], false);
    let slopes = |kept: &[usize]| kept.len() - usize::from(include_constant);
    let (threads, cancel) = (session.processors(), session.cancel_token().clone());
    if !rhs_raw.is_empty() {
        let cols: Vec<&[f64]> = std::iter::once(y.as_slice())
            .chain(
                kept_x[..slopes(&kept_x)]
                    .iter()
                    .map(|&c| x_exp.full_columns[c].as_slice()),
            )
            .collect();
        let screen = screen_collinear_sequential(
            &cols,
            n,
            None,
            None,
            include_constant,
            false,
            COLLINEAR_TOL,
            threads,
            &cancel,
        )?;
        if screen.kept_slots.len() < cols.len() {
            return Err(SessionError::runtime(
                459,
                "the outcome and the independent variables are collinear",
            ));
        }
    }
    // Every expanded column counts here: base levels, empty cells and omitted terms too.
    if n < x_exp.spec.n_cols() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    // The pooled regression then takes the largest remaining (weighted) norm first.
    let typed = kept_x[..slopes(&kept_x)].to_vec();
    let cols: Vec<&[f64]> = typed
        .iter()
        .map(|&c| x_exp.full_columns[c].as_slice())
        .collect();
    let w_opt = weight.is_some().then_some(obs_w.as_slice());
    let gram = if include_constant {
        stream_centered_gram(&cols, None, w_opt, threads, &cancel)?.gram
    } else {
        stream_uncentered_gram(&cols, None, w_opt, threads, &cancel)?.gram
    };
    let basis = largest_norm_basis(&gram, cols.len());
    for (slot, &c) in typed.iter().enumerate() {
        if !basis.contains(&slot) {
            x_exp.spec.mark_collinear_omitted(c);
            kept_x.retain(|&k| k != c);
        }
    }
    let px = kept_x.len();
    if px == 0 {
        let rc = if rhs_raw.is_empty() { 503 } else { 2000 };
        return Err(SessionError::runtime(rc, "no estimable parameters"));
    }
    let x_orig = gather_x(&x_exp, &all_rows, &kept_x);
    let has_const = include_constant
        && kept_x.last().is_some_and(|&idx| {
            matches!(
                x_exp.spec.columns[idx].components.as_slice(),
                [FittedComponent::Constant]
            )
        });
    // Slopes that were typed and then all dropped still get the likelihood-ratio test.
    let const_only = has_const && px == 1 && rhs_raw.is_empty();

    // Pooled OLS, solved in standardized columns.
    let (x_scale, x_std) = DesignScale::fit(&x_orig, &obs_w, n, px, has_const);
    let no_baseline = || SessionError::runtime(430, "xtreg, mle: failed to evaluate OLS baseline");
    let mut ols = pooled_ols(&x_std, &y, &obs_w, px).ok_or_else(no_baseline)?;
    drop(x_std);
    ols.b = x_scale.beta_to_orig(&ols.b);
    let rss = ols.rss;
    let panel_design = PanelDesign::new(&x_orig, &y, &panels);
    let fit = fit_re_newton(&panel_design, ols, iterate, threads)?;

    // Its log likelihood (`e(ll_c)` under `vce(oim)`) truncates a fractional total of iweights.
    let n_ols = total_weight(&obs_w).floor();
    let ll_c_ols = -0.5 * n_ols * (1.0 + (2.0 * PI).ln() + (rss / n_ols).ln());

    // The constant-only model behind `e(ll_0)`: when it cannot be fitted, the command fails too.
    let ll_0_opt = if has_const && !const_only {
        let ones = vec![1.0; n];
        let ols = pooled_ols(&ones, &y, &obs_w, 1).ok_or_else(no_baseline)?;
        let design = PanelDesign::new(&ones, &y, &panels);
        Some(fit_re_newton(&design, ols, iterate, threads)?.ll)
    } else {
        None
    };

    // Observed information & panel/cluster sandwich VCE.
    let p_tot = px + 2;
    let bread = &fit.bread;

    let is_robust_vce = matches!(vce, XtVce::Cluster { .. });
    let (v_act, n_clust_opt, clust_var_opt) = match vce {
        XtVce::Conventional => (bread.clone(), None, None),
        XtVce::Cluster { var, .. } => {
            // Map each panel to its cluster key; for `vce(robust)` (`var == panel`), each panel
            // is its own cluster. For super-cluster `vce(cluster cl)`, verify panels are nested
            // within clusters (`r(498)` if a panel spans multiple clusters). Black-box Stata 19.5:
            // a missing cluster value keeps its panel in the likelihood but counts as no cluster
            // and contributes no score (a panel mixing missing and nonmissing values is r(498)).
            let mut panel_cluster: Vec<usize> = vec![0; n_g];
            let n_clust = if var == panel {
                for (gi, slot) in panel_cluster.iter_mut().enumerate() {
                    *slot = gi;
                }
                n_g
            } else {
                let cvar = ds.variable(var).ok_or_else(|| {
                    SessionError::runtime(111, format!("variable {var} not found"))
                })?;
                let (cluster_of, count) = number_clusters(cvar.data(), kept_rows);
                for (cluster, &gi) in cluster_of.iter().zip(&panel_of_obs) {
                    if *cluster != cluster_of[first_row[gi]] {
                        return Err(SessionError::runtime(
                            498,
                            format!("panels are not nested within clusters ({var})"),
                        ));
                    }
                }
                if count == 0 {
                    return Err(SessionError::runtime(2000, "no observations"));
                }
                for (slot, &row) in panel_cluster.iter_mut().zip(&first_row) {
                    *slot = cluster_of[row].unwrap_or(usize::MAX);
                }
                count
            };
            if !fit.ll.is_finite() {
                return Err(SessionError::runtime(504, "matrix has missing values"));
            }
            let mut cl_scores = vec![vec![0.0; p_tot]; n_clust];
            for (gi, columns, scores) in panel_design.scores_by_panel(&fit.panel_scores) {
                if let Some(dst) = cl_scores.get_mut(panel_cluster[gi]) {
                    for (&j, score) in columns.iter().chain(&[px, px + 1]).zip(scores) {
                        dst[j] += score;
                    }
                }
            }
            // A single cluster carries no between-cluster information: `e(V)` is zero.
            let scale = if n_clust > 1 {
                n_clust as f64 / (n_clust - 1) as f64
            } else {
                0.0
            };
            let mut meat = vec![0.0; p_tot * p_tot];
            for s in &cl_scores {
                for a in 0..p_tot {
                    let sa = scale * s[a];
                    for b in 0..=a {
                        meat[a * p_tot + b] += sa * s[b];
                    }
                }
            }
            for a in 0..p_tot {
                for b in 0..a {
                    meat[b * p_tot + a] = meat[a * p_tot + b];
                }
            }
            // Sandwich `bread * meat * bread`.
            let mut bm = vec![0.0; p_tot * p_tot];
            for r in 0..p_tot {
                for c in 0..p_tot {
                    let mut acc = 0.0;
                    for k in 0..p_tot {
                        acc += bread[r * p_tot + k] * meat[k * p_tot + c];
                    }
                    bm[r * p_tot + c] = acc;
                }
            }
            let mut v_rob = vec![0.0; p_tot * p_tot];
            for r in 0..p_tot {
                for c in 0..=r {
                    let mut acc = 0.0;
                    for k in 0..p_tot {
                        acc += bm[r * p_tot + k] * bread[k * p_tot + c];
                    }
                    v_rob[r * p_tot + c] = acc;
                    v_rob[c * p_tot + r] = acc;
                }
            }
            (v_rob, Some(n_clust), Some(var.clone()))
        }
    };

    // `iterate(0)` can post missing starting values; their parameters all count.
    let v_missing = v_act[0].is_nan();
    let rank_act = if v_missing {
        p_tot
    } else {
        sym_invsym_pivoted(&v_act, p_tot).1
    };

    let kx = x_exp.spec.n_cols();
    let k_total = kx + 2;
    let mut b_act = Vec::with_capacity(p_tot);
    b_act.extend_from_slice(&fit.b);
    b_act.push(fit.sigma_u);
    b_act.push(fit.sigma_e);
    let mut kept_all = kept_x.clone();
    kept_all.push(kx);
    kept_all.push(kx + 1);
    let (b_full, v_full) = embed(&b_act, &v_act, &kept_all, k_total);
    let v_modelbased = is_robust_vce.then(|| embed(&b_act, bread, &kept_all, k_total).1);

    let design = x_exp.spec;
    let mut stripes: Vec<(String, String)> =
        design.columns.iter().map(|c| c.stripe.clone()).collect();
    // Stata's omitted-term rule: a zero estimate with a zero model-based VCE row is `o._cons`.
    let su_omitted = fit.sigma_u == 0.0 && bread[px * p_tot + px] == 0.0;
    let su_name = if su_omitted { "o._cons" } else { "_cons" };
    stripes.push(("sigma_u".to_string(), su_name.to_string()));
    stripes.push(("sigma_e".to_string(), "_cons".to_string()));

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

    // Model test (`chi2`, `df_m`, `chi2type`) and panel-RE test (`chi2_c`, `chi2_ct`, `p`).
    // Black-box Stata 19.5: `e(p)` on `xtreg, mle` is `chi2tail(1, e(chi2_c))` (for both OIM LR
    // test and robust/cluster Wald test on `sigma_u`, returning `1.0` when `chi2_c == 0`).
    let (chi2, df_m, chi2type) = if const_only {
        (0.0, 0.0, "Wald")
    } else if !is_robust_vce && (v_missing || ll_0_opt.is_some()) {
        let df = if v_missing {
            non_cons.len()
        } else {
            wald_invsym(&b_full, &v_full, k_total, &non_cons).1
        };
        ll_0_opt.map_or((f64::NAN, df as f64, "Wald"), |ll_0| {
            (2.0 * (fit.ll - ll_0), df as f64, "LR")
        })
    } else {
        let (w_stat, w_df) = wald_invsym(&b_full, &v_full, k_total, &non_cons);
        // Fewer clusters than slopes leave the joint test undefined, and so does any omitted or
        // base-level column under `noconstant` with the conventional VCE.
        let omitted = design.columns.len() > kept_x.len();
        let w_stat = if w_df < non_cons.len() || (!is_robust_vce && omitted) {
            f64::NAN
        } else {
            w_stat
        };
        (w_stat, w_df as f64, "Wald")
    };

    let (chi2_c, chi2_ct, ll_c_post) = if is_robust_vce {
        let var_su = v_full[kx * k_total + kx];
        let wc = if var_su.is_finite() && var_su > 0.0 && fit.sigma_u > 0.0 {
            (fit.sigma_u * fit.sigma_u) / var_su
        } else {
            f64::NAN
        };
        (wc, "Wald", None)
    } else {
        let lrc = if fit.sigma_u < 1e-5 {
            0.0
        } else {
            // Stata posts the absolute value when the pooled fit is better (`iterate(0)`, or
            // iweights with a fractional total).
            (2.0 * (fit.ll - ll_c_ols)).abs()
        };
        (lrc, "LR", Some(ll_c_ols))
    };
    let p_val = if chi2_c <= 0.0 {
        1.0
    } else {
        chi2_tail(1.0, chi2_c)
    };
    let v_u = fit.sigma_u * fit.sigma_u;
    let v_e = fit.sigma_e * fit.sigma_e;
    let rho = v_u / (v_u + v_e);
    let r2_p = ll_0_opt.map_or(f64::NAN, |l0| 1.0 - fit.ll / l0);

    // `predict` takes the panel mean residual for the effect, without shrinkage.
    let (mut panel_ids, mut u_effects) = (Vec::new(), Vec::new());
    let xb = fitted(&x_orig, &fit.b);
    for g in &panels {
        let resid = |&row: &usize| y[row] - xb[row];
        panel_ids.push(g.key_val);
        u_effects.push(g.rows.iter().map(resid).sum::<f64>() / g.t_f);
    }
    let absorbed_fe = vec![panel_effects(panel, &panel_ids, &u_effects)];

    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n as f64);
    put(&mut scalars, "N_g", sizes.len() as f64);
    put(&mut scalars, "g_min", g_min);
    put(&mut scalars, "g_avg", g_avg);
    put(&mut scalars, "g_max", g_max);
    put(&mut scalars, "ll", fit.ll);
    // `iterate(0)` can leave either log likelihood missing.
    if let Some(l0) = ll_0_opt.filter(|l0| l0.is_finite()) {
        put(&mut scalars, "ll_0", l0);
    }
    if let Some(lc) = ll_c_post {
        put(&mut scalars, "ll_c", lc);
    }
    put(&mut scalars, "r2_p", r2_p);
    put(&mut scalars, "df_m", df_m);
    if !(const_only && is_robust_vce || chi2type == "LR" && chi2.is_nan()) {
        put(&mut scalars, "chi2", chi2);
    }
    put(&mut scalars, "chi2_c", chi2_c);
    put(&mut scalars, "p", p_val);
    put(&mut scalars, "sigma_u", fit.sigma_u);
    put(&mut scalars, "sigma_e", fit.sigma_e);
    put(&mut scalars, "rho", rho);
    put(&mut scalars, "rank", rank_act as f64);
    put(&mut scalars, "k_eq", 3.0);
    put(&mut scalars, "k_eq_skip", 2.0);
    if let Some(nc) = n_clust_opt {
        put(&mut scalars, "N_clust", nc as f64);
    }

    let vce_name = match vce {
        XtVce::Conventional => "oim",
        XtVce::Cluster {
            robust_kw: true, ..
        } => "robust",
        XtVce::Cluster {
            robust_kw: false, ..
        } => "cluster",
    };
    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "xtreg"),
            ("cmdline", &format!("xtreg {}", rest.trim())),
            ("depvar", &depvar),
            ("ivar", panel),
            ("model", "ml"),
            ("title", "Random-effects ML regression"),
            ("distrib", "Gaussian"),
            ("crittype", "log likelihood"),
            ("chi2type", chi2type),
            ("chi2_ct", chi2_ct),
            ("vce", vce_name),
            ("predict", "xtrefe_p"),
            ("estat_cmd", "xtreg_estat"),
            ("marginsprop", "nolinearize"),
            ("marginsnotok", "E U UE SCore STDP XBU"),
            ("_coef_table_props", "pushtitle"),
            ("diparm1", "sigma_u, ci(log) noprob"),
            ("diparm2", "sigma_e, ci(log) noprob"),
            (
                "diparm3",
                "sigma_u sigma_e, label(rho) func(@1^2/(@1^2+@2^2)) \
                 der( 2*@1*(@2/(@1^2+@2^2))^2 -2*@2*(@1/(@1^2+@2^2))^2 ) ci(probit)",
            ),
            ("properties", "b V"),
        ],
    );
    if is_robust_vce {
        macros.insert("vcetype".to_string(), "Robust".to_string());
    }
    if let Some(cv) = clust_var_opt {
        macros.insert("clustvar".to_string(), cv);
    }
    put_weight_macros(&mut macros, weight.as_ref());

    let mut extra_matrices = BTreeMap::new();
    if let Some(v_mb) = v_modelbased {
        extra_matrices.insert(
            "V_modelbased".to_string(),
            float_matrix(stripes.clone(), stripes.clone(), &v_mb),
        );
    }

    let result = EstimationResult {
        cmd: "xtreg".to_string(),
        depvar,
        title: "Random-effects ML regression".to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices,
        esample: sample.kept_mask(),
        design,
        absorbed_fe,
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    result.publish_owned_with_display(session, level, display)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The likelihood with a loop over the rows, over all regressors and over all pairs of them.
    fn plain(
        x: &[f64],
        y: &[f64],
        panels: &[PanelGroup],
        b: &[f64],
        (sigma_u, sigma_e): (f64, f64),
    ) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
        let (px, p_tot) = (b.len(), b.len() + 2);
        let (v_u, v_e) = (sigma_u * sigma_u, sigma_e * sigma_e);
        let inv_ve = 1.0 / v_e;
        let (mut ll, mut neg_h, mut scores) = (0.0, vec![0.0; p_tot * p_tot], Vec::new());
        for g in panels {
            let (t, wg) = (g.t_f, g.weight);
            let d_i = v_e + t * v_u;
            let mut mean = vec![0.0; px];
            let mut resid = Vec::new();
            for &row in &g.rows {
                let mut xb = 0.0;
                for j in 0..px {
                    xb += x[row * px + j] * b[j];
                    mean[j] += x[row * px + j];
                }
                resid.push(y[row] - xb);
            }
            mean.iter_mut().for_each(|mean| *mean *= 1.0 / t);
            let mut rbar = 0.0;
            resid.iter().for_each(|r| rbar += r);
            rbar *= 1.0 / t;

            let mut sc = vec![0.0; p_tot];
            let mut ssw = 0.0;
            for (r, &row) in resid.iter().zip(&g.rows) {
                let rw = r - rbar;
                ssw += rw * rw;
                for j in 0..px {
                    let xw = x[row * px + j] - mean[j];
                    sc[j] += xw * rw;
                    for k in 0..=j {
                        neg_h[j * p_tot + k] += wg * inv_ve * xw * (x[row * px + k] - mean[k]);
                    }
                }
            }
            for j in 0..px {
                for k in 0..=j {
                    neg_h[j * p_tot + k] += wg * t / d_i * mean[j] * mean[k];
                }
                neg_h[px * p_tot + j] += wg * 2.0 * sigma_u * t * t * rbar / (d_i * d_i) * mean[j];
                neg_h[(px + 1) * p_tot + j] += wg * 2.0 * sigma_e * inv_ve * inv_ve * sc[j]
                    + wg * 2.0 * sigma_e * t * rbar / (d_i * d_i) * mean[j];
                sc[j] = sc[j] * inv_ve + t * rbar / d_i * mean[j];
            }
            let between = t * rbar * rbar / d_i;
            let constants = d_i.ln() + (t - 1.0) * v_e.ln() + t * (2.0 * PI).ln();
            // Only the sums over regressors are of interest here; the rest is compared to 1e-12.
            ll -= 0.5 * wg * (ssw * inv_ve + between + constants);
            sc[px] = sigma_u * (t / d_i) * (between - 1.0);
            sc[px + 1] = sigma_e * ((ssw * inv_ve - (t - 1.0)) * inv_ve + (between - 1.0) / d_i);
            sc.iter_mut().for_each(|sc| *sc *= wg);
            scores.push(sc);
        }
        (ll, neg_h, scores)
    }

    /// Dummies that most panels do not have, sorted and unsorted rows, panels of one row, a regressor
    /// of zeros and one that is constant within the panels.
    fn design(n: usize, px: usize, panel: impl Fn(usize) -> usize) -> (Vec<f64>, Vec<PanelGroup>) {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let mut x = Vec::new();
        for i in 0..n {
            for j in 0..px {
                x.push(match j {
                    0 => 1e3 * draw(),
                    1 => 0.0,
                    2 => panel(i) as f64 * 0.1,
                    3 => -0.0 * draw().abs(),
                    _ if j == px - 1 => 1.0,
                    _ => f64::from(u8::from(i * 7 % (px - 4) == j - 4)),
                });
            }
        }
        let mut panels: Vec<PanelGroup> = Vec::new();
        for i in 0..n {
            let key_val = panel(i) as f64;
            let at = panels.iter().position(|g| g.key_val == key_val);
            let at = at.unwrap_or_else(|| {
                panels.push(PanelGroup {
                    key_val,
                    rows: Vec::new(),
                    weight: 1.0 + draw(),
                    t_f: 0.0,
                    counted: true,
                });
                panels.len() - 1
            });
            panels[at].rows.push(i);
            panels[at].t_f += 1.0;
        }
        (x, panels)
    }

    #[test]
    fn likelihood_has_the_bits_of_a_loop_over_all_pairs_of_regressors() {
        let close =
            |a: f64, b: f64| a == b || (a - b).abs() <= 1e-12 * b.abs() || a.is_nan() && b.is_nan();
        let (small, large) = ((60, 7), (600, 61));
        for ((n, px), panel) in [
            (small, (|i| i / 3) as fn(usize) -> usize),
            (small, |i| i % 9),
            (small, |i| if i < 20 { i } else { 20 + i / 11 }),
            (large, |i| i / 5),
            (large, |i| i * i % 97),
            (large, |_| 0),
        ] {
            let (x, panels) = design(n, px, panel);
            let y: Vec<f64> = (0..n).map(|i| x[i * px] * 0.3 + (i % 13) as f64).collect();
            let design = PanelDesign::new(&x, &y, &panels);
            let beta = |j: usize| (j as f64 * 0.7).sin();
            let b: Vec<f64> = (0..px).map(beta).collect();
            let mut missing = b.clone();
            missing[1] = f64::INFINITY;
            let mut large = b.clone();
            large[4] = 1e200;
            for (b, sigmas) in [
                (&b, (0.7, 1.3)),
                (&b, (0.0, 1.0)),
                (&b, (0.5, 0.0)),
                (&b, (f64::NAN, 1.0)),
                (&b, (1e-170, 1e-170)),
                (&large, (0.7, 1.3)),
                (&missing, (0.7, 1.3)),
            ] {
                let (ll, neg_h, scores) = plain(&x, &y, &panels, b, sigmas);
                for threads in [1, 4] {
                    let found = design.evaluate(b, sigmas.0, sigmas.1, threads);
                    let case = format!("{n} rows, {px} regressors, {sigmas:?}, {}", b[1]);
                    assert!(close(found.ll, ll), "{case}");
                    let p_tot = px + 2;
                    for j in 0..p_tot {
                        for k in 0..=j.min(px - 1) {
                            let (cell, wanted) = (found.neg_h[j * p_tot + k], neg_h[j * p_tot + k]);
                            let same = cell.to_bits() == wanted.to_bits();
                            assert!(same || cell.is_nan() && wanted.is_nan(), "{case}: {j}, {k}");
                            assert_eq!(cell.to_bits(), found.neg_h[k * p_tot + j].to_bits());
                        }
                    }
                    if !scores.iter().flatten().all(|v| v.is_finite()) {
                        continue;
                    }
                    let mut sums = vec![0.0; p_tot];
                    for (g, columns, own) in design.scores_by_panel(&found.panel_scores) {
                        let mut all = vec![0.0; p_tot];
                        for (&j, score) in columns.iter().chain(&[px, px + 1]).zip(own) {
                            all[j] = *score;
                            sums[j] += score;
                        }
                        assert_eq!(all[..px], scores[g][..px], "{case}: panel {g}");
                        assert!(
                            close(all[px], scores[g][px]) && close(all[px + 1], scores[g][px + 1])
                        );
                    }
                    assert_eq!(sums, found.score, "{case}");
                }
            }
        }
    }

    #[test]
    fn regressors_are_left_out_only_where_they_are_zero() {
        let (x, panels) = design(600, 61, |i| i / 5);
        let y = vec![1.0; 600];
        let design = PanelDesign::new(&x, &y, &panels);
        let blocks = &design.blocks;
        assert!(blocks.iter().all(|block| block.columns.len() <= 8));
        let last = blocks.iter().map(|block| block.panels.end).max();
        assert_eq!((blocks[0].panels.start, last), (0, Some(panels.len())));
        for block in blocks {
            for g in &panels[block.panels.clone()] {
                for (at, x) in g
                    .rows
                    .iter()
                    .flat_map(|&row| (row * 61..).zip(&x[row * 61..][..61]))
                {
                    assert!(*x == 0.0 || block.columns.contains(&(at % 61)));
                }
            }
        }
    }

    #[test]
    fn fitted_adds_the_products_in_the_order_of_the_columns() {
        let (x, _) = design(37, 9, |i| i);
        let b: Vec<f64> = (0..9).map(|j| (j as f64).cos() * 1e3).collect();
        let wanted: Vec<f64> = x
            .chunks_exact(9)
            .map(|x| x.iter().zip(&b).map(|(x, b)| x * b).sum())
            .collect();
        let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&fitted(&x, &b)), bits(&wanted));
    }
}
