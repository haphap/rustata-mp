//! The likelihood in which `glm, family(nbinomial ml)` finds its dispersion, a block of rows at a time.
//!
//! The functions that take long, `ln Γ` and its derivatives, depend on the dispersion and the outcome
//! alone, so they are computed once for each different outcome. The numbers have the bits of the
//! formula for one row, which the tests keep.

use std::ops::Range;

use faer::traits::pulp::{Arch, Simd, WithSimd};
use rustata_mata::vmath;

use super::{nb_digamma_diff, nb_ln_gamma_diff_scaled, nb_trigamma_diff};
use crate::estimation::count_rows::{Column, Counts};
use crate::estimation::design_rows::{DesignRows, no_products};
use crate::estimation::ml_common::{MlDerivs, MlProblem};
use crate::estimation::ordered_products::Cells;
use crate::estimation::row_blocks::{
    Block, ROWS, add_index, add_up, in_row_order, multiply_all, rows_before,
};

/// Joint NB2 (`nbreg`) ML problem over `(beta_scaled, theta = ln alpha)` used to estimate the
/// dispersion parameter `e(a)` for `glm, family(nbinomial ml)`.
pub(super) struct NbMlDispProblem<'a> {
    pub(super) x_scaled: DesignRows<'a>,
    pub(super) counts: Counts<'a>,
    pub(super) w: &'a [f64],
    pub(super) off: &'a [f64],
    pub(super) px: usize,
}

/// One row of a [`NbMlDispProblem`].
#[derive(Clone, Copy)]
struct NbMlRow {
    y: f64,
    eta: f64,
    mu: f64,
    alpha: f64,
    /// `ln(1 + alpha mu)`
    ln1p: f64,
}

/// What depends on the dispersion and the outcome alone: [`nb_ln_gamma_diff_scaled`] less `ln(y!)`,
/// [`nb_digamma_diff`] and [`nb_trigamma_diff`].
type NbMlConstants = [f64; 3];

impl NbMlRow {
    /// `alpha` for `theta`; not so small that the outcomes are as good as Poisson ones.
    fn alpha(theta: f64) -> f64 {
        theta.clamp(-25.0, 20.0).exp()
    }

    fn constants(y: f64, ln_factorial: f64, alpha: f64, derivs: bool) -> NbMlConstants {
        let m = 1.0 / alpha;
        let constant = nb_ln_gamma_diff_scaled(y, m) - ln_factorial;
        if derivs {
            [constant, nb_digamma_diff(y, m), nb_trigamma_diff(y, m)]
        } else {
            [constant, 0.0, 0.0]
        }
    }

    #[inline(always)]
    fn ll(self, constant: f64) -> f64 {
        let Self { y, eta, .. } = self;
        let m = 1.0 / self.alpha;
        constant + (if y > 0.0 { y * eta } else { 0.0 }) - (m + y) * self.ln1p
    }

    /// The derivatives by `eta` and `theta`, then the second ones by `eta`, by both and by `theta`.
    #[inline(always)]
    fn derivs(self, [_, dgd, tgd]: NbMlConstants) -> [f64; 5] {
        let Self {
            y, mu, alpha, ln1p, ..
        } = self;
        let m = 1.0 / alpha;
        let am = alpha * mu;
        let one_plus = 1.0 + am;
        let d_eta = (y - mu) / one_plus;
        let d2_eta = -mu * (1.0 + alpha * y) / (one_plus * one_plus);
        let is_tiny = (am < 1e-6) & (alpha * y.max(1.0) < 1e-6);
        let g_theta = if is_tiny {
            0.5 * alpha * ((y - mu) * (y - mu) - y)
        } else {
            -m * (dgd - ln1p + alpha * (mu - y) / one_plus)
        };
        let d2_eta_theta = -alpha * mu * (y - mu) / (one_plus * one_plus);
        let d2_theta = if is_tiny {
            g_theta
        } else {
            -g_theta + m * m * tgd + (alpha * mu * mu + y) / (one_plus * one_plus)
        };
        [d_eta, g_theta, d2_eta, d2_eta_theta, d2_theta]
    }
}

/// The numbers of a block of [`NbMlRow`]s, only the likelihoods if there is no space for more.
struct NbMlRows<'a> {
    rows: usize,
    y: Column,
    eta: &'a Column,
    alpha: f64,
    constants: [Column; 3],
    out: &'a mut [Column],
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for NbMlRows<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let Self {
            rows,
            y,
            eta,
            alpha,
            constants,
            out,
        } = self;
        let mut mu = *eta;
        vmath::exp(&mut mu[..rows]);
        let mut ln1p = mu.map(|mu| alpha * mu);
        vmath::ln_1p(&mut ln1p[..rows]);
        let row = |k: usize| NbMlRow {
            y: y[k],
            eta: eta[k],
            mu: mu[k],
            alpha,
            ln1p: ln1p[k],
        };
        for k in 0..rows {
            let ll = row(k).ll(constants[0][k]);
            // Not true for a missing value either.
            let has_likelihood = (eta[k] <= 500.0) & (mu[k] > 0.0);
            out[0][k] = if has_likelihood { ll } else { f64::NAN };
        }
        if let [_, by_eta, by_theta, eta_twice, by_both, theta_twice] = out {
            for k in 0..rows {
                [
                    by_eta[k],
                    by_theta[k],
                    eta_twice[k],
                    by_both[k],
                    theta_twice[k],
                ] = row(k).derivs(constants.map(|column| column[k]));
            }
        }
    }
}

impl NbMlDispProblem<'_> {
    /// Calls `take` with the numbers of each block of rows, times their weights: the log likelihood,
    /// and the derivatives of [`NbMlRow::derivs`] if `K` is 6. `false` if a row has no likelihood.
    fn for_each_block<const K: usize>(
        &self,
        params: &[f64],
        take: impl FnMut(Range<usize>, &Block<K>),
    ) -> bool {
        let theta = params[self.px];
        if !theta.is_finite() || !(-35.0..=25.0).contains(&theta) {
            return false;
        }
        let alpha = NbMlRow::alpha(theta);
        let outcomes = self
            .counts
            .different()
            .iter()
            .zip(self.counts.ln_factorials());
        let constants = outcomes.map(|(&y, &ln)| NbMlRow::constants(y, ln, alpha, K > 1));
        let constants: Vec<NbMlConstants> = constants.collect();
        let tables = [0, 1, 2].map(|j| constants.iter().map(|c| c[j]).collect::<Vec<_>>());
        let compute = |rows: Range<usize>, terms: &mut Block<K>| {
            let n = rows.len();
            let mut eta = [no_products(); ROWS];
            self.x_scaled
                .add_dots(rows.clone(), &params[..self.px], &mut eta[..n]);
            let off = &self.off[rows.clone()];
            eta.iter_mut().zip(off).for_each(|(eta, off)| *eta += off);
            Arch::new().dispatch(NbMlRows {
                rows: n,
                y: self.counts.outcomes(&rows),
                eta: &eta,
                alpha,
                // The likelihood takes the first one only.
                constants: std::array::from_fn(|j| match j {
                    0 => self.counts.look_up(&tables[0], &rows),
                    _ if K > 1 => self.counts.look_up(&tables[j], &rows),
                    _ => [0.0; ROWS],
                }),
                out: &mut terms[..],
            });
            let good = rows_before(n, |k| terms[0][k].is_finite());
            multiply_all(terms, &self.w[rows]);
            good
        };
        in_row_order(self.w.len(), self.x_scaled.threads(), compute, take)
    }
}

impl MlProblem for NbMlDispProblem<'_> {
    fn dim(&self) -> usize {
        self.px + 1
    }

    fn loglik(&self, params: &[f64]) -> f64 {
        let mut total = 0.0;
        let all = self.for_each_block(params, |rows, [ll]| {
            add_up(&mut total, &ll[..rows.len()]);
        });
        if all { total } else { f64::NEG_INFINITY }
    }

    fn derivs(&self, params: &[f64]) -> MlDerivs {
        let px = self.px;
        let dim = px + 1;
        let (mut ll, mut grad) = (0.0, vec![0.0; dim]);
        let mut neg_h = vec![0.0; dim * dim];
        let mut both = vec![0.0; px];
        let mut factors = Vec::with_capacity(self.w.len());
        let all = self.for_each_block(params, |rows, terms: &Block<6>| {
            let n = rows.len();
            let minus = |column: &Column| column.map(|v| -v);
            add_up(&mut ll, &terms[0][..n]);
            add_index(&self.x_scaled, px, &rows, &terms[1][..n], &mut grad);
            add_up(&mut grad[px], &terms[2][..n]);
            factors.extend_from_slice(&minus(&terms[3])[..n]);
            add_index(&self.x_scaled, px, &rows, &minus(&terms[4])[..n], &mut both);
            add_up(&mut neg_h[dim * dim - 1], &minus(&terms[5])[..n]);
        });
        if px > 0 {
            // The cells below the diagonal have other last digits than those above it.
            let x = &self.x_scaled;
            x.add_products(&factors, x, Cells::All, &mut neg_h, dim);
        }
        for (a, both) in both.into_iter().enumerate() {
            neg_h[a * dim + px] = both;
            neg_h[px * dim + a] = both;
        }
        MlDerivs {
            ll: if all { ll } else { f64::NEG_INFINITY },
            grad,
            neg_h,
        }
    }
}

#[cfg(test)]
mod tests {
    use statrs::function::gamma::ln_gamma;

    use super::*;

    /// Likelihood and derivatives of one row, before there were blocks.
    fn one_row(y: f64, eta: f64, theta: f64) -> (f64, f64, f64, f64, f64, f64) {
        let mu = eta.exp();
        if !mu.is_finite() || mu <= 0.0 {
            return (f64::NEG_INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0);
        }
        let theta_c = theta.clamp(-25.0, 20.0);
        let alpha = theta_c.exp();
        let am = alpha * mu;
        if alpha < 1e-11 && am < 1e-11 {
            let ll = (if y > 0.0 { y * eta } else { 0.0 }) - mu - ln_gamma(y + 1.0);
            let d_eta = y - mu;
            let d2_eta = -mu;
            let g_theta = 0.5 * alpha * ((y - mu) * (y - mu) - y);
            let d2_theta = g_theta;
            return (ll, d_eta, g_theta, d2_eta, 0.0, d2_theta);
        }
        let m = 1.0 / alpha;
        let one_plus = 1.0 + am;
        let ln1p = am.ln_1p();
        let lgd = nb_ln_gamma_diff_scaled(y, m);
        let ll = lgd - ln_gamma(y + 1.0) + (if y > 0.0 { y * eta } else { 0.0 }) - (m + y) * ln1p;

        let d_eta = (y - mu) / one_plus;
        let d2_eta = -mu * (1.0 + alpha * y) / (one_plus * one_plus);
        let dgd = nb_digamma_diff(y, m);
        let tgd = nb_trigamma_diff(y, m);
        let g_theta = if am < 1e-6 && alpha * y.max(1.0) < 1e-6 {
            0.5 * alpha * ((y - mu) * (y - mu) - y)
        } else {
            -m * (dgd - ln1p + alpha * (mu - y) / one_plus)
        };
        let d2_eta_theta = -alpha * mu * (y - mu) / (one_plus * one_plus);
        let d2_theta = if am < 1e-6 && alpha * y.max(1.0) < 1e-6 {
            g_theta
        } else {
            -g_theta + m * m * tgd + (alpha * mu * mu + y) / (one_plus * one_plus)
        };
        (ll, d_eta, g_theta, d2_eta, d2_eta_theta, d2_theta)
    }

    /// The sums over all rows, one after the other.
    fn row_by_row(x: &[f64], y: &[f64], w: &[f64], off: &[f64], b: &[f64]) -> MlDerivs {
        let px = b.len() - 1;
        let (dim, theta) = (px + 1, b[px]);
        let (mut ll, mut grad) = (0.0, vec![0.0; dim]);
        let mut neg_h = vec![0.0; dim * dim];
        for (i, &w) in w.iter().enumerate() {
            let x = &x[i * px..(i + 1) * px];
            let eta = x.iter().zip(b).map(|(x, b)| x * b).sum::<f64>() + off[i];
            let (l, d_eta, g_theta, d2_eta, d2_both, d2_theta) = one_row(y[i], eta, theta);
            if !eta.is_finite() || eta > 500.0 || !l.is_finite() {
                ll = f64::NEG_INFINITY;
                break;
            }
            ll += w * l;
            for a in 0..px {
                grad[a] += w * d_eta * x[a];
                for c in 0..px {
                    neg_h[a * dim + c] -= w * d2_eta * x[a] * x[c];
                }
                neg_h[a * dim + px] -= w * d2_both * x[a];
                neg_h[px * dim + a] -= w * d2_both * x[a];
            }
            grad[px] += w * g_theta;
            neg_h[px * dim + px] -= w * d2_theta;
        }
        MlDerivs { ll, grad, neg_h }
    }

    #[test]
    fn blocks_have_the_bits_of_the_rows() {
        let mut state = 7u64;
        let mut draw = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for case in 0..240 {
            let (n, px) = (
                [1, 40, 256, 700, 5_000][case % 5],
                [0, 1, 2, 3, 6, 12][case % 6],
            );
            let has_zeros = case % 4 == 1;
            let x: Vec<f64> = (0..n * px)
                .map(|k| match (k % px, draw()) {
                    (0, _) => 1.0,
                    (_, u) if has_zeros && u < 0.9 => 0.0,
                    (_, u) => 3.0 * u - 1.4,
                })
                .collect();
            let size = [4.0, 60.0, 900.0, 1e7][case / 6 % 4];
            let y: Vec<f64> = (0..n)
                .map(|_| match (case % 7, size * draw().powi(3)) {
                    (0, y) => y,
                    (1, y) => (2.0 * y).floor() / 2.0,
                    (_, y) => y.floor(),
                })
                .collect();
            let w: Vec<f64> = (0..n)
                .map(|_| if case % 3 == 0 { 1.0 } else { 2.0 * draw() })
                .collect();
            let mut off: Vec<f64> = (0..n)
                .map(|_| if case % 2 == 0 { 0.0 } else { draw() })
                .collect();
            let mut b: Vec<f64> = (0..px).map(|_| 2.0 * draw() - 1.0).collect();
            b.push([-30.0, -25.5, -16.0, -9.0, -2.0, 0.0, 1.5, 8.0, 21.0][case % 9]);
            // A row without a likelihood, in the middle of them.
            if case % 30 == 13 {
                off[n / 2] = 600.0;
            }
            let known = row_by_row(&x, &y, &w, &off, &b);
            for threads in [1, 3] {
                let problem = NbMlDispProblem {
                    x_scaled: DesignRows::of(&x[..], n, px, threads),
                    counts: Counts::new(&y, threads),
                    w: &w,
                    off: &off,
                    px,
                };
                let name = format!("case {case} n {n} px {px} threads {threads}");
                assert_eq!(problem.loglik(&b).to_bits(), known.ll.to_bits(), "{name}");
                let found = problem.derivs(&b);
                assert_eq!(found.ll.to_bits(), known.ll.to_bits(), "{name}");
                // Nobody reads the derivatives where there is no likelihood.
                if known.ll.is_finite() {
                    assert_eq!(bits(&found.grad), bits(&known.grad), "{name}");
                    assert_eq!(bits(&found.neg_h), bits(&known.neg_h), "{name}");
                }
            }
        }
    }
}
