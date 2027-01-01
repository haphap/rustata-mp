//! The rows of a generalized linear model, a block of them at a time.
//!
//! Every number has the bits of the function for one row in the parent module, by the same
//! operations in the same order. Only `exp`, `ln`, `ln_1p` and `exp_m1` are computed for many rows at
//! a time, and a loop never has to choose the family or the link. A row with anything unusual, such as
//! a mean at a limit or a slope that does not exist, gets the function for one row.

use std::ops::Range;
use std::sync::atomic::Ordering;

use faer::traits::pulp::{Arch, Simd, WithSimd};
use rustata_mata::linalg::QuadSum;
use rustata_mata::vmath;
use statrs::consts::SQRT_2PI;

use super::{
    Denom, Family, GlmProblem, Known, LIMIT, Link, clamp_irls_mu, limited_mean,
    nb_ln_gamma_diff_scaled,
};
use crate::estimation::count_rows::{Column, LnFactorials};
use crate::estimation::design_rows::no_products;
use crate::estimation::ml_common::MlDerivs;
use crate::estimation::ordered_products::{Cells, FEW_COLS};
use crate::estimation::row_blocks::{
    Block, FEW_SQUARES, ROWS, add_few_squares, add_index, add_up, in_row_order, index_of, multiply,
    no_derivs, rows_before,
};

/// Runs `$body` with the family `$f`, which the compiler knows in each of the copies.
macro_rules! each_family {
    ($family:expr, |$f:ident| $body:expr) => {
        match $family {
            Family::Gaussian => each_family!(@ $f, Family::Gaussian, $body),
            Family::Binomial(_) => {
                each_family!(@ $f, Family::Binomial(Denom::Const(1.0)), $body)
            }
            Family::Poisson => each_family!(@ $f, Family::Poisson, $body),
            Family::Gamma => each_family!(@ $f, Family::Gamma, $body),
            Family::IGaussian => each_family!(@ $f, Family::IGaussian, $body),
            &Family::Nbinomial { alpha, ml } => {
                each_family!(@ $f, Family::Nbinomial { alpha, ml }, $body)
            }
        }
    };
    (@ $f:ident, $family:expr, $body:expr) => {{
        let $f = $family;
        $body
    }};
}

/// Runs `$body` with the link `$l`, which the compiler knows in each of the copies.
macro_rules! each_link {
    ($link:expr, |$l:ident| $body:expr) => {
        match $link {
            Link::Identity => each_link!(@ $l, Link::Identity, $body),
            Link::Log => each_link!(@ $l, Link::Log, $body),
            Link::Logit => each_link!(@ $l, Link::Logit, $body),
            Link::Probit => each_link!(@ $l, Link::Probit, $body),
            Link::Cloglog => each_link!(@ $l, Link::Cloglog, $body),
            Link::Loglog => each_link!(@ $l, Link::Loglog, $body),
            Link::Power(a) => each_link!(@ $l, Link::Power(a), $body),
        }
    };
    (@ $l:ident, $link:expr, $body:expr) => {{
        let $l = $link;
        $body
    }};
}

/// Runs `$body` with `$m(k)`, the trials of row `k`. If there is one for each row, the compiler knows
/// it and leaves out the products and quotients.
macro_rules! with_trials {
    ($block:expr, |$m:ident| $body:expr) => {
        if $block.one_trial {
            let $m = |_: usize| 1.0_f64;
            $body
        } else {
            let trials = $block.m;
            let $m = |k: usize| trials[k];
            $body
        }
    };
}

/// A block of rows.
struct GlmBlock<'a> {
    family: &'a Family,
    link: Link,
    /// See [`GlmProblem::is_logit`], [`GlmProblem::is_gaussian_log`] and
    /// [`GlmProblem::is_free_share`].
    is_logit: bool,
    is_gaussian_log: bool,
    is_free_share: bool,
    y: &'a [f64],
    /// Trials.
    m: &'a [f64],
    /// Whether they are all 1.
    one_trial: bool,
    w: &'a [f64],
    off: &'a [f64],
    /// Linear predictor of the coefficients.
    index: Column,
    /// The one that belongs to `mu`.
    eta: Column,
    mu: Column,
    /// 1 for the rows that nothing speaks against so far, else 0.
    ok: [u64; ROWS],
}

/// The derivative of the likelihood of each row by the predictor, and the observed and the expected
/// weight.
struct Terms {
    score: Column,
    observed: Column,
    expected: Column,
}

/// Something to compute for each row of a block.
enum Step<'s> {
    /// `mu` at `eta`, for any `eta`.
    Means,
    /// The limits of [`limited_mean`].
    Limits,
    /// Whether [`GlmProblem::has_likelihood`]. With limits any mean that is a number has one.
    CheckMeans(bool),
    /// Whether the likelihood has a slope there.
    CheckSlopes,
    /// The [`Terms`], and whether there are any. With the second derivatives of Stata's `e(V)`? The
    /// scores are those over a dispersion of the family, if there is one.
    Terms(bool, Option<f64>, &'s mut Terms),
    /// Weight in the expected information.
    Expected(&'s mut Column),
    /// [`Family::quasi_ll`]
    QuasiLl(&'s mut Column),
    /// [`Family::deviance`]
    Deviance(&'s mut Column),
    /// Squares around the means, times the weight and over the variance.
    Squares(&'s mut Column),
    /// [`Family::variance`] at these means, without its derivative.
    Variances(&'s [f64], &'s mut Column),
    /// `eta` at `mu`, or NaN.
    Predictors,
    /// [`clamp_irls_mu`], or NaN.
    Clamp,
    /// The weights and the working response of `irls`, both 0 for a row that has none, and the weight
    /// of the row or 0.
    Working([&'s mut Column; 3]),
}

struct Run<'b, 'a, 's>(&'b mut GlmBlock<'a>, Step<'s>);

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for Run<'_, '_, '_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let Self(block, step) = self;
        match step {
            Step::Means => block.means(),
            Step::Limits => block.limits(),
            Step::CheckMeans(limits) => block.check_means(limits),
            Step::CheckSlopes => block.check_slopes(),
            Step::Terms(oim, phi, out) => block.terms(oim, phi, out),
            Step::Expected(out) => block.expected(out),
            Step::QuasiLl(out) => block.quasi_ll(out),
            Step::Deviance(out) => block.deviance(out),
            Step::Squares(out) => block.squares(out),
            Step::Variances(mu, out) => block.variances(mu, out),
            Step::Predictors => block.predictors(),
            Step::Clamp => block.clamp(),
            Step::Working(out) => block.working(out),
        }
    }
}

/// Fewer rows than this take less time one by one: a block costs about the same for any number of rows.
const FEW_ROWS: usize = 24;

/// Whether to divide by `v`.
#[inline(always)]
fn usable(v: f64) -> bool {
    v.is_finite() & (v != 0.0)
}

/// Whether the size of `v` is far from the largest and the smallest number.
#[inline(always)]
fn moderate(v: f64) -> bool {
    (v.abs() > 1e-60) & (v.abs() < 1e60)
}

impl<'a> GlmBlock<'a> {
    fn new(problem: &'a GlmProblem<'_>, rows: &Range<usize>) -> Self {
        Self {
            family: &problem.family,
            link: problem.link,
            is_logit: problem.is_logit(),
            is_gaussian_log: problem.is_gaussian_log(),
            is_free_share: problem.is_free_share(),
            y: &problem.y[rows.clone()],
            m: &problem.m[rows.clone()],
            one_trial: (problem.m[rows.clone()].iter()).fold(true, |all, m| all & (*m == 1.0)),
            w: &problem.w[rows.clone()],
            off: &problem.off[rows.clone()],
            index: [no_products(); ROWS],
            eta: [0.0; ROWS],
            mu: [0.0; ROWS],
            ok: [1; ROWS],
        }
    }

    /// The `rows` with the coefficients `b`, without their means.
    fn at(problem: &'a GlmProblem<'_>, rows: &Range<usize>, b: &[f64]) -> Self {
        let mut block = Self::new(problem, rows);
        let index = &mut block.index[..rows.len()];
        problem.x.add_dots(rows.clone(), b, index);
        // The offset is the last one.
        (index.iter_mut().zip(block.off)).for_each(|(index, off)| *index += off);
        block.eta = block.index;
        block
    }

    /// The rows at given means.
    fn given(problem: &'a GlmProblem<'_>, rows: &Range<usize>, mu: &[f64]) -> Self {
        let mut block = Self::new(problem, rows);
        block.mu[..rows.len()].copy_from_slice(&mu[rows.clone()]);
        block
    }

    fn run(&mut self, step: Step<'_>) {
        Arch::new().dispatch(Run(self, step));
    }

    fn rows(&self) -> usize {
        self.y.len()
    }

    fn all_good(&self) -> bool {
        rows_before(self.rows(), |k| self.ok[k] != 0) == self.rows()
    }

    #[inline(always)]
    fn means(&mut self) {
        let n = self.rows();
        let (eta, mu) = (&self.eta[..n], &mut self.mu[..n]);
        with_trials!(self, |m| match self.link {
            Link::Identity => (0..n).for_each(|k| mu[k] = m(k) * eta[k]),
            Link::Log => {
                mu.copy_from_slice(eta);
                vmath::exp(mu);
                (0..n).for_each(|k| mu[k] *= m(k));
            }
            Link::Logit => {
                for k in 0..n {
                    mu[k] = if eta[k] >= 0.0 { -eta[k] } else { eta[k] };
                }
                vmath::exp(mu);
                for k in 0..n {
                    let e = mu[k];
                    let above = if eta[k] >= 0.0 { m(k) } else { m(k) * e };
                    let mean = above / (1.0 + e);
                    mu[k] = if eta[k] < -709.0 { f64::NAN } else { mean };
                }
            }
            Link::Cloglog => {
                mu.copy_from_slice(eta);
                vmath::exp(mu);
                (0..n).for_each(|k| mu[k] = -mu[k]);
                vmath::exp_m1(mu);
                for k in 0..n {
                    let mean = m(k) * -mu[k];
                    mu[k] = if eta[k] > 709.0 { f64::NAN } else { mean };
                }
            }
            Link::Loglog => {
                (0..n).for_each(|k| mu[k] = -eta[k]);
                vmath::exp(mu);
                (0..n).for_each(|k| mu[k] = -mu[k]);
                vmath::exp(mu);
                for k in 0..n {
                    let mean = m(k) * mu[k];
                    mu[k] = if eta[k] < -709.0 { f64::NAN } else { mean };
                }
            }
            Link::Probit | Link::Power(_) => {
                (0..n).for_each(|k| mu[k] = self.link.mu(eta[k], m(k)));
            }
        });
    }

    #[inline(always)]
    fn limits(&mut self) {
        let n = self.rows();
        let is_binomial = match self.family {
            // This family has no limits.
            Family::Gaussian => return,
            family => matches!(family, Family::Binomial(_)),
        };
        let Self { eta, mu, m, .. } = self;
        let inside = |mu: f64, m: f64| {
            let top = if is_binomial {
                (m - LIMIT).max(LIMIT)
            } else {
                f64::INFINITY
            };
            (mu > LIMIT) & (mu < top)
        };
        if (0..n).fold(true, |all, k| all & inside(mu[k], m[k])) {
            return;
        }
        for k in 0..n {
            if !inside(mu[k], m[k]) {
                (mu[k], eta[k]) = limited_mean(self.family, self.link, eta[k], m[k]);
            }
        }
    }

    #[inline(always)]
    fn check_means(&mut self, limits: bool) {
        let n = self.rows();
        let (index, mu, ok) = (&self.index[..n], &self.mu[..n], &mut self.ok[..n]);
        for k in 0..n {
            ok[k] &= u64::from(index[k].is_finite() & mu[k].is_finite());
        }
        if !limits {
            with_trials!(self, |m| each_family!(self.family, |f| for k in 0..n {
                ok[k] &= u64::from(f.mu_valid(mu[k], m(k)));
            }));
        }
    }

    /// Whether every mean is of a usual size, and below the trials of its row. Then variance and
    /// slope lie between 1e-300 and 1e300.
    #[inline(always)]
    fn has_usual_means(&self) -> bool {
        let n = self.rows();
        let (eta, mu) = (&self.eta[..n], &self.mu[..n]);
        let any_mean = matches!((self.family, self.link), (Family::Gaussian, Link::Identity));
        let is_binomial = matches!(self.family, Family::Binomial(_));
        let known = match (self.family, self.link) {
            (Family::Nbinomial { alpha, .. }, _) if !(0.0..1e60).contains(alpha) => false,
            // `p^(a - 1)` is about `eta / p`.
            (_, Link::Power(a)) => (1e-3..1e3).contains(&a.abs()),
            // These have all trials as mean, and no slope there.
            (Family::Binomial(_), _) => true,
            (_, link) => !link.is_share(),
        };
        known
            && with_trials!(self, |m| {
                let surely = |k: usize| {
                    let share = (mu[k] > 0.0) & (mu[k] < m(k));
                    moderate(m(k)) & (any_mean | moderate(mu[k])) & (!is_binomial | share)
                };
                match self.link {
                    Link::Identity | Link::Log | Link::Logit => {
                        (0..n).fold(true, |all, k| all & surely(k))
                    }
                    Link::Cloglog | Link::Loglog => {
                        (0..n).fold(true, |all, k| all & surely(k) & moderate(mu[k] / m(k)))
                    }
                    Link::Probit => (0..n).fold(true, |all, k| {
                        all & surely(k) & moderate(mu[k] / m(k)) & (eta[k].abs() < 30.0)
                    }),
                    // Below zero a power need not exist.
                    Link::Power(_) => (0..n).fold(true, |all, k| {
                        let index = (eta[k] > 0.0) & moderate(eta[k]);
                        all & surely(k) & moderate(mu[k] / m(k)) & index
                    }),
                }
            })
    }

    #[inline(always)]
    fn check_slopes(&mut self) {
        if self.has_usual_means() {
            return;
        }
        let n = self.rows();
        let (eta, mu, m) = (&self.eta[..n], &self.mu[..n], &self.m[..n]);
        let ok = &mut self.ok[..n];
        each_family!(self.family, |f| for k in 0..n {
            ok[k] &= u64::from(usable(f.variance(mu[k], m[k]).0));
        });
        each_link!(self.link, |l| for k in 0..n {
            ok[k] &= u64::from(usable(l.derivs(mu[k], eta[k], m[k]).0));
        });
    }

    /// The first two derivatives of the link at `eta`, those of [`Link::derivs_oim`] with `oim`.
    #[inline(always)]
    fn slopes(&self, eta: &Column, oim: bool) -> [Column; 2] {
        let n = self.rows();
        let (eta, mu) = (&eta[..n], &self.mu[..n]);
        let [mut g1, mut g2] = [[0.0; ROWS]; 2];
        with_trials!(self, |m| match self.link {
            Link::Identity | Link::Log | Link::Logit => {
                each_link!(self.link, |l| for k in 0..n {
                    (g1[k], g2[k]) = l.derivs(mu[k], eta[k], m(k));
                });
            }
            Link::Probit => {
                (0..n).for_each(|k| g1[k] = -0.5 * eta[k] * eta[k]);
                vmath::exp(&mut g1[..n]);
                for k in 0..n {
                    let phi = g1[k] / SQRT_2PI;
                    g1[k] = 1.0 / (m(k) * phi);
                    g2[k] = eta[k] / (m(k) * m(k) * phi * phi);
                }
            }
            Link::Cloglog => {
                (0..n).for_each(|k| g1[k] = -mu[k] / m(k));
                vmath::ln_1p(&mut g1[..n]);
                for k in 0..n {
                    let u = -g1[k];
                    g1[k] = 1.0 / ((m(k) - mu[k]) * u);
                    g2[k] = (u - 1.0) * g1[k] * g1[k];
                }
            }
            Link::Loglog => {
                (0..n).for_each(|k| g1[k] = mu[k] / m(k));
                vmath::ln(&mut g1[..n]);
                for k in 0..n {
                    let u = -g1[k];
                    g1[k] = 1.0 / (mu[k] * u);
                    g2[k] = (1.0 - u) * g1[k] * g1[k];
                }
            }
            Link::Power(_) => {
                for k in 0..n {
                    (g1[k], g2[k]) = if oim {
                        self.link.derivs_oim(mu[k], eta[k], m(k))
                    } else {
                        self.link.derivs(mu[k], eta[k], m(k))
                    };
                }
            }
        });
        [g1, g2]
    }

    #[inline(always)]
    fn terms(&mut self, oim: bool, phi: Option<f64>, out: &mut Terms) {
        let n = self.rows();
        let Terms {
            score,
            observed,
            expected,
        } = out;
        if self.is_logit {
            // The general formulas cancel to the variance. They are numbers for these means.
            let usual = self.has_usual_means();
            let (mu, ok, y) = (&self.mu[..n], &mut self.ok[..n], &self.y[..n]);
            with_trials!(self, |m| for k in 0..n {
                let v = mu[k] * (1.0 - mu[k] / m(k));
                (score[k], observed[k], expected[k]) = (y[k] - mu[k], v, v);
            });
            if !usual {
                let share = |k: usize, m: f64| (mu[k] > 0.0) & (mu[k] < m);
                with_trials!(self, |m| for k in 0..n {
                    let usual = moderate(mu[k]) & moderate(m(k)) & share(k, m(k));
                    ok[k] &= u64::from(usual);
                });
            }
            debug_assert!(phi.is_none(), "this family has no dispersion");
            return;
        }
        let [g1, g2] = self.slopes(&self.eta, oim);
        // The score over a dispersion has the slope at the predictor of the coefficients, also where the
        // mean is at a limit. No other link computes it from the predictor.
        let is_limited = self.link == Link::Probit && self.index[..n] != self.eta[..n];
        let score_g1 = if phi.is_some() && is_limited {
            self.slopes(&self.index, false)[0]
        } else {
            g1
        };
        let (mu, ok, y) = (&self.mu[..n], &mut self.ok[..n], &self.y[..n]);
        if self.is_gaussian_log {
            for k in 0..n {
                let r = y[k] - mu[k];
                (score[k], observed[k], expected[k]) =
                    (r * mu[k], mu[k] * (mu[k] - r), mu[k] * mu[k]);
                ok[k] &= u64::from(usable(g1[k]));
            }
        } else {
            with_trials!(self, |m| each_family!(self.family, |f| for k in 0..n {
                let (v, dv) = f.variance(mu[k], m(k));
                let (g1, g2) = (g1[k], g2[k]);
                let r = y[k] - mu[k];
                let s = r / (v * g1);
                let w_eim = 1.0 / (v * g1 * g1);
                // A `g2` that is no number gives none here, either.
                let w_oim = w_eim + r * (dv * g1 + v * g2) / (v * v * g1 * g1 * g1);
                (score[k], observed[k], expected[k]) = (s, w_oim, w_eim);
                let finite = s.is_finite() & w_eim.is_finite() & w_oim.is_finite();
                ok[k] &= u64::from(usable(v) & usable(g1) & finite);
            }));
        }
        if self.is_free_share {
            with_trials!(self, |m| each_link!(self.link, |l| for k in 0..n {
                ok[k] &= u64::from(l.has_slope(mu[k], m(k)));
            }));
        }
        if let Some(phi) = phi {
            let is_log = self.link == Link::Log;
            with_trials!(self, |m| each_family!(self.family, |f| for k in 0..n {
                let (v, _) = f.variance(mu[k], m(k));
                let slope = if is_log { mu[k] } else { 1.0 / score_g1[k] };
                score[k] = (y[k] - mu[k]) / (phi * v) * slope;
            }));
        }
        for k in 0..n {
            ok[k] &= u64::from(score[k].is_finite());
        }
    }

    #[inline(always)]
    fn expected(&self, out: &mut Column) {
        let n = self.rows();
        let [g1, _] = self.slopes(&self.eta, false);
        let mu = &self.mu[..n];
        let is_logit = self.is_logit;
        with_trials!(self, |m| each_family!(self.family, |f| for k in 0..n {
            let (v, _) = f.variance(mu[k], m(k));
            let weight = 1.0 / (v * g1[k] * g1[k]);
            let own = if is_logit { v } else { weight };
            out[k] = if weight.is_finite() { own } else { 0.0 };
        }));
    }

    #[inline(always)]
    fn variances(&self, mu: &[f64], out: &mut Column) {
        let n = self.rows();
        let mu = &mu[..n];
        with_trials!(self, |m| each_family!(self.family, |f| for k in 0..n {
            out[k] = f.variance(mu[k], m(k)).0;
        }));
    }

    #[inline(always)]
    fn squares(&self, out: &mut Column) {
        let n = self.rows();
        let (y, mu, w) = (&self.y[..n], &self.mu[..n], &self.w[..n]);
        with_trials!(self, |m| each_family!(self.family, |f| for k in 0..n {
            let r = y[k] - mu[k];
            out[k] = w[k] * r * r / f.variance(mu[k], m(k)).0;
        }));
    }

    #[inline(always)]
    fn quasi_ll(&self, out: &mut Column) {
        let n = self.rows();
        let (y, mu, m) = (&self.y[..n], &self.mu[..n], &self.m[..n]);
        match self.family {
            Family::Gaussian => {
                (0..n).for_each(|k| out[k] = Family::Gaussian.quasi_ll(y[k], mu[k], m[k]));
            }
            Family::IGaussian => {
                (0..n).for_each(|k| out[k] = Family::IGaussian.quasi_ll(y[k], mu[k], m[k]));
            }
            Family::Binomial(_) => {
                let (mut one, mut other) = ([0.0; ROWS], [0.0; ROWS]);
                with_trials!(self, |m| {
                    for k in 0..n {
                        let p = mu[k] / m(k);
                        (one[k], other[k]) = (p, 1.0 - p);
                    }
                    two_products(
                        n,
                        |k| (y[k], y[k] > 0.0),
                        |k| (m(k) - y[k], m(k) - y[k] > 0.0),
                        [&mut one, &mut other],
                    );
                });
                (0..n).for_each(|k| out[k] = one[k] + other[k]);
            }
            Family::Poisson => {
                let mut ln_mu = self.mu;
                vmath::ln(&mut ln_mu[..n]);
                for k in 0..n {
                    let head = y[k] * ln_mu[k] - mu[k];
                    out[k] = if y[k] > 0.0 { head } else { -mu[k] };
                }
            }
            Family::Gamma => {
                let mut ln_mu = self.mu;
                vmath::ln(&mut ln_mu[..n]);
                (0..n).for_each(|k| out[k] = -y[k] / mu[k] - ln_mu[k]);
            }
            Family::Nbinomial { alpha, .. } => {
                let [t1, t2] = nb_parts(*alpha, y, mu);
                (0..n).for_each(|k| out[k] = t1[k] - t2[k]);
            }
        }
    }

    #[inline(always)]
    fn deviance(&self, out: &mut Column) {
        let n = self.rows();
        let (y, mu, m) = (&self.y[..n], &self.mu[..n], &self.m[..n]);
        // `y ln(y / mu)`, or 0.
        let logs = || {
            let mut logs = [0.0; ROWS];
            // The logarithm of 0 is not computed in vectors, and close to 1 it takes longer.
            (0..n).for_each(|k| logs[k] = if y[k] > 0.0 { y[k] / mu[k] } else { 2.0 });
            vmath::ln(&mut logs[..n]);
            for k in 0..n {
                logs[k] = if y[k] > 0.0 { y[k] * logs[k] } else { 0.0 };
            }
            logs
        };
        match self.family {
            Family::Gaussian => {
                (0..n).for_each(|k| out[k] = Family::Gaussian.deviance(y[k], mu[k], m[k]));
            }
            Family::IGaussian => {
                (0..n).for_each(|k| out[k] = Family::IGaussian.deviance(y[k], mu[k], m[k]));
            }
            Family::Binomial(_) => {
                let (mut one, mut other) = ([0.0; ROWS], [0.0; ROWS]);
                for k in 0..n {
                    one[k] = y[k] / mu[k];
                    other[k] = (m[k] - y[k]) / (m[k] - mu[k]);
                }
                two_products(
                    n,
                    |k| (y[k], y[k] != 0.0),
                    |k| (m[k] - y[k], (y[k] >= 0.0) & (y[k] < m[k])),
                    [&mut one, &mut other],
                );
                (0..n).for_each(|k| out[k] = 2.0 * (one[k] + other[k]));
            }
            Family::Poisson => {
                let logs = logs();
                for k in 0..n {
                    let d = 2.0 * (logs[k] - (y[k] - mu[k]));
                    out[k] = if y[k] < 0.0 { f64::NAN } else { d };
                }
            }
            Family::Gamma => {
                (0..n).for_each(|k| out[k] = y[k] / mu[k]);
                vmath::ln(&mut out[..n]);
                (0..n).for_each(|k| out[k] = 2.0 * (-out[k] + (y[k] - mu[k]) / mu[k]));
            }
            Family::Nbinomial { alpha, .. } => {
                let (a, logs) = (*alpha, logs());
                let mut ln_1p = [0.0; ROWS];
                (0..n).for_each(|k| ln_1p[k] = a * (y[k] - mu[k]) / (1.0 + a * mu[k]));
                let u = ln_1p;
                vmath::ln_1p(&mut ln_1p[..n]);
                for k in 0..n {
                    let (y, mu, u) = (y[k], mu[k], u[k]);
                    let ratio = (y - mu) / (1.0 + a * mu);
                    let series = 1.0 - u * (0.5 - u * (1.0 / 3.0 - 0.25 * u));
                    let near = y * ln_1p[k] + ratio * series;
                    let far = (y + 1.0 / a) * ln_1p[k];
                    let t2 = if u.abs() < 1e-8 { near } else { far };
                    let d = 2.0 * (logs[k] - t2);
                    out[k] = if y < 0.0 { f64::NAN } else { d };
                }
            }
        }
    }

    #[inline(always)]
    fn predictors(&mut self) {
        let n = self.rows();
        let Self { eta, mu, m, .. } = self;
        let (eta, mu, m) = (&mut eta[..n], &mu[..n], &m[..n]);
        // Where the link has an argument at all.
        let known = |k: usize| mu[k].is_finite() & m[k].is_finite() & (m[k] > 0.0);
        let share = |k: usize| mu[k] / m[k];
        let probability = |k: usize| known(k) & (share(k) > 0.0) & (share(k) < 1.0);
        match self.link {
            Link::Identity => {
                (0..n).for_each(|k| eta[k] = if known(k) { share(k) } else { f64::NAN });
            }
            Link::Log => {
                (0..n).for_each(|k| eta[k] = share(k));
                vmath::ln(eta);
                let has_log = |k: usize| known(k) & (share(k) > 0.0);
                (0..n).for_each(|k| eta[k] = if has_log(k) { eta[k] } else { f64::NAN });
            }
            Link::Logit => {
                (0..n).for_each(|k| eta[k] = share(k) / (1.0 - share(k)));
                vmath::ln(eta);
                (0..n).for_each(|k| eta[k] = if probability(k) { eta[k] } else { f64::NAN });
            }
            Link::Cloglog => {
                (0..n).for_each(|k| eta[k] = -share(k));
                vmath::ln_1p(eta);
                (0..n).for_each(|k| eta[k] = -eta[k]);
                vmath::ln(eta);
                (0..n).for_each(|k| eta[k] = if probability(k) { eta[k] } else { f64::NAN });
            }
            Link::Loglog => {
                (0..n).for_each(|k| eta[k] = share(k));
                vmath::ln(eta);
                (0..n).for_each(|k| eta[k] = -eta[k]);
                vmath::ln(eta);
                (0..n).for_each(|k| eta[k] = if probability(k) { -eta[k] } else { f64::NAN });
            }
            Link::Probit | Link::Power(_) => {
                (0..n).for_each(|k| eta[k] = self.link.eta(mu[k], m[k]));
            }
        }
    }

    #[inline(always)]
    fn clamp(&mut self) {
        let n = self.rows();
        let Self { mu, m, .. } = self;
        let (mu, m) = (&mut mu[..n], &m[..n]);
        each_family!(self.family, |f| for k in 0..n {
            mu[k] = clamp_irls_mu(&f, mu[k], m[k]).unwrap_or(f64::NAN);
        });
    }

    #[inline(always)]
    fn working(&mut self, [wt, z, own]: [&mut Column; 3]) {
        let n = self.rows();
        let eta = self.eta;
        if self.link == Link::Probit {
            // Black-box: the slope is that of the held mean, not of the linear predictor.
            self.predictors();
        }
        let [g1, _] = self.slopes(&self.eta, false);
        let (mu, eta) = (&self.mu[..n], &eta[..n]);
        let (y, m) = (&self.y[..n], &self.m[..n]);
        let (w, off) = (&self.w[..n], &self.off[..n]);
        each_family!(self.family, |f| for k in 0..n {
            let (v, _) = f.variance(mu[k], m[k]);
            let g1 = g1[k];
            let response = eta[k] - off[k] + (y[k] - mu[k]) * g1;
            let weight = w[k] / (v * g1 * g1);
            let finite = eta[k].is_finite() & response.is_finite() & weight.is_finite();
            let counts = usable(v) & usable(g1) & finite;
            z[k] = if counts { response } else { 0.0 };
            wt[k] = if counts { weight } else { 0.0 };
            own[k] = if counts { w[k] } else { 0.0 };
        });
    }
}

/// Replaces the numbers `x` of each of `n` rows in both columns by `f ln(x)`, or by 0 without a
/// product. `one` and `other` give `f` and whether there is a product.
#[inline(always)]
fn two_products(
    n: usize,
    one: impl Fn(usize) -> (f64, bool),
    other: impl Fn(usize) -> (f64, bool),
    [first, second]: [&mut Column; 2],
) {
    if (0..n).fold(false, |both, k| both | (one(k).1 & other(k).1)) {
        // The logarithm of 0 is not computed in vectors, and nobody needs it.
        for k in 0..n {
            first[k] = if one(k).1 { first[k] } else { 2.0 };
            second[k] = if other(k).1 { second[k] } else { 2.0 };
        }
        vmath::ln(&mut first[..n]);
        vmath::ln(&mut second[..n]);
    } else {
        // One logarithm for each row.
        for k in 0..n {
            first[k] = if one(k).1 { first[k] } else { second[k] };
        }
        vmath::ln(&mut first[..n]);
        second[..n].copy_from_slice(&first[..n]);
    }
    for k in 0..n {
        let ((f, has), (g, has_other)) = (one(k), other(k));
        first[k] = if has { f * first[k] } else { 0.0 };
        second[k] = if has_other { g * second[k] } else { 0.0 };
    }
}

/// `y ln(mu)`, and what the negative binomial likelihood takes from it.
#[inline(always)]
fn nb_parts(a: f64, y: &[f64], mu: &[f64]) -> [Column; 2] {
    let n = y.len();
    let mu = &mu[..n];
    let [mut t1, mut t2] = [[0.0; ROWS]; 2];
    t1[..n].copy_from_slice(mu);
    vmath::ln(&mut t1[..n]);
    (0..n).for_each(|k| t2[k] = a * mu[k]);
    vmath::ln_1p(&mut t2[..n]);
    for k in 0..n {
        let am = a * mu[k];
        t1[k] = if y[k] > 0.0 { y[k] * t1[k] } else { 0.0 };
        let series = 1.0 - am * (0.5 - am * (1.0 / 3.0 - 0.25 * am));
        let near = y[k] * t2[k] + mu[k] * series;
        let far = (y[k] + 1.0 / a) * t2[k];
        t2[k] = if am < 1e-8 { near } else { far };
    }
    [t1, t2]
}

/// The sum of the likelihood terms, as Stata adds them: in quad precision. With a variance they are
/// those of the gaussian density.
struct Total {
    sum: QuadSum,
    density: Option<(f64, f64)>,
}

impl Total {
    fn new(s2: Option<f64>) -> Self {
        Self {
            sum: QuadSum::default(),
            density: s2.map(|s2| (s2, 0.5 * (2.0 * std::f64::consts::PI * s2).ln())),
        }
    }

    /// Adds the `terms` of rows with the weights `w`.
    fn add(&mut self, terms: &[f64], w: &[f64]) {
        let Self { sum, density } = self;
        match *density {
            None => terms.iter().for_each(|&term| sum.add(term)),
            Some((s2, level)) => {
                (terms.iter().zip(w)).for_each(|(term, w)| sum.add(term / s2 - w * level));
            }
        }
    }
}

/// The derivatives at the coefficients of a step.
pub(super) struct GlmDerivs {
    pub(super) ml: MlDerivs,
    /// The Pearson statistic, if it was asked for.
    pub(super) pearson: f64,
}

impl GlmProblem<'_> {
    /// The block at `b` with the limits of the means, and whether each row has a likelihood there.
    fn block_at(&self, rows: &Range<usize>, b: &[f64]) -> GlmBlock<'_> {
        let mut block = GlmBlock::at(self, rows, b);
        block.run(Step::Means);
        if self.limits {
            block.run(Step::Limits);
        }
        block.run(Step::CheckMeans(self.limits));
        block
    }

    /// What `one` finds for the rows of the block that something speaks against, by their predictors,
    /// up to the first one that has nothing. So many rows come before that.
    fn odd_rows<T>(
        &self,
        block: &GlmBlock<'_>,
        rows: &Range<usize>,
        one: impl Fn(usize, f64) -> Option<T>,
    ) -> (usize, Vec<(usize, T)>) {
        let mut odd = Vec::new();
        if block.all_good() {
            return (rows.len(), odd);
        }
        for k in (0..rows.len()).filter(|&k| block.ok[k] == 0) {
            let i = rows.start + k;
            let Some(found) = one(i, block.index[k]) else {
                self.refused.store(i, Ordering::Relaxed);
                return (k, odd);
            };
            odd.push((k, found));
        }
        (rows.len(), odd)
    }

    /// The log likelihood at `b`, minus infinity if a row has none. With the variance `s2` it is that of
    /// the gaussian density.
    pub(super) fn scaled_loglik(&self, b: &[f64], s2: Option<f64>) -> f64 {
        if self.n() < FEW_ROWS {
            return self.loglik_one_by_one(b, s2);
        }
        // Where a step was too long, the next one often is as well, and for the same row. A fit that never
        // settles asks a million times.
        let row = self.refused.load(Ordering::Relaxed);
        if row < self.n() && self.loglik_term(row, self.eta(b)(row)).is_none() {
            return f64::NEG_INFINITY;
        }
        self.loglik_in_blocks(b, s2)
    }

    fn loglik_one_by_one(&self, b: &[f64], s2: Option<f64>) -> f64 {
        let (eta, mut total) = (self.eta(b), Total::new(s2));
        for i in 0..self.n() {
            let Some(term) = self.loglik_term(i, eta(i)) else {
                return f64::NEG_INFINITY;
            };
            total.add(&[term], &self.w[i..=i]);
        }
        total.sum.value()
    }

    fn loglik_in_blocks(&self, b: &[f64], s2: Option<f64>) -> f64 {
        let one = |i: usize, eta: f64| self.loglik_term(i, eta);
        let needs_slopes = !(self.is_free_share() || self.is_gaussian_log());
        let compute = |rows: Range<usize>, [term]: &mut Block<1>| {
            let mut block = self.block_at(&rows, b);
            // Without a likelihood nobody reads the rest: a step that is too long ends here often.
            let (good, _) = self.odd_rows(&block, &rows, one);
            if good < rows.len() {
                return good;
            }
            if needs_slopes {
                block.run(Step::CheckSlopes);
            }
            let (good, odd) = self.odd_rows(&block, &rows, one);
            if good < rows.len() {
                return good;
            }
            block.run(Step::QuasiLl(term));
            multiply(term, block.w);
            odd.into_iter().for_each(|(k, found)| term[k] = found);
            good
        };
        let mut total = Total::new(s2);
        let all = in_row_order(self.n(), self.threads, compute, |rows, [term]| {
            total.add(&term[..rows.len()], &self.w[rows]);
        });
        if all {
            total.sum.value()
        } else {
            f64::NEG_INFINITY
        }
    }

    /// [`Self::scaled_loglik`] with its derivatives, of which `phi` divides the gradient alone, and the
    /// Pearson statistic if `with_pearson`. Only a family with a dispersion has a `phi`.
    pub(super) fn scaled_derivs(
        &self,
        b: &[f64],
        phi: Option<f64>,
        s2: Option<f64>,
        with_pearson: bool,
    ) -> GlmDerivs {
        let found = if self.n() < FEW_ROWS {
            self.derivs_one_by_one(b, phi, s2, with_pearson)
        } else {
            self.derivs_in_blocks(b, phi, s2, with_pearson)
        };
        let Some(found) = found else {
            let (ml, pearson) = (no_derivs(self.p), 0.0);
            return GlmDerivs { ml, pearson };
        };
        // `e(V)` has the same second derivatives, but for some powers.
        let is_same = !matches!(self.link, Link::Power(_)) || self.m.iter().all(|m| *m == 1.0);
        if is_same {
            self.keep_information(b, &found.ml.neg_h);
        }
        found
    }

    /// [`Self::scaled_derivs`], or `None` if a row has none.
    fn derivs_one_by_one(
        &self,
        b: &[f64],
        phi: Option<f64>,
        s2: Option<f64>,
        with_pearson: bool,
    ) -> Option<GlmDerivs> {
        let (eta, mut total, mut pearson) = (self.eta(b), Total::new(s2), 0.0);
        let mut grad = vec![0.0; self.p];
        let mut row_w = Vec::with_capacity(self.n());
        for i in 0..self.n() {
            let [term, first, second] = self.derivs_terms(i, eta(i), phi)?;
            total.add(&[term], &self.w[i..=i]);
            self.x.add_row(i, first, 1.0, &mut grad);
            row_w.push(second);
            if with_pearson {
                let (mu, _) = self.limited_mean(i, eta(i));
                let (v, _) = self.family.variance(mu, self.m[i]);
                pearson += self.w[i] * (self.y[i] - mu) * (self.y[i] - mu) / v;
            }
        }
        let neg_h = self.x.weighted_xtx_again(row_w);
        let ll = total.sum.value();
        let ml = MlDerivs { ll, grad, neg_h };
        Some(GlmDerivs { ml, pearson })
    }

    /// See [`Self::derivs_one_by_one`].
    fn derivs_in_blocks(
        &self,
        b: &[f64],
        phi: Option<f64>,
        s2: Option<f64>,
        with_pearson: bool,
    ) -> Option<GlmDerivs> {
        let p = self.p;
        let (mut total, mut pearson) = (Total::new(s2), 0.0);
        let (mut grad, mut neg_h) = (vec![0.0; p], vec![0.0; p * p]);
        // For few columns the products are added up at once.
        let few = self.x.all_entries().filter(|_| p < FEW_SQUARES);
        let mut row_w = Vec::with_capacity(if few.is_some() { 0 } else { self.n() });
        let compute = |rows: Range<usize>, [term, first, second, square]: &mut Block<4>| {
            let mut block = self.block_at(&rows, b);
            let mut terms = Terms::none();
            block.run(Step::Terms(false, phi, &mut terms));
            let one = |i: usize, eta: f64| self.derivs_terms(i, eta, phi);
            let (good, odd) = self.odd_rows(&block, &rows, one);
            if good < rows.len() {
                return good;
            }
            block.run(Step::QuasiLl(term));
            (*first, *second) = (terms.score, terms.observed);
            [&mut *term, &mut *first, &mut *second]
                .into_iter()
                .for_each(|column| multiply(column, block.w));
            for (k, found) in odd {
                [term[k], first[k], second[k]] = found;
            }
            if with_pearson {
                block.run(Step::Squares(square));
            }
            good
        };
        let all = in_row_order(
            self.n(),
            self.threads,
            compute,
            |rows, [term, first, second, square]| {
                let n = rows.len();
                total.add(&term[..n], &self.w[rows.clone()]);
                add_index(&self.x, p, &rows, &first[..n], &mut grad);
                if with_pearson {
                    add_up(&mut pearson, &square[..n]);
                }
                match few {
                    Some(x) => {
                        let x = &x[rows.start * p..rows.end * p];
                        add_few_squares(x, p, &second[..n], &mut neg_h, p);
                    }
                    None => row_w.extend_from_slice(&second[..n]),
                }
            },
        );
        if !all {
            return None;
        }
        if few.is_none() {
            neg_h = self.x.weighted_xtx_again(row_w);
        }
        let ll = total.sum.value();
        let ml = MlDerivs { ll, grad, neg_h };
        Some(GlmDerivs { ml, pearson })
    }

    /// Keeps the observed information at `b` for [`Self::observed_information`].
    fn keep_information(&self, b: &[f64], cells: &[f64]) {
        // Not if that takes more memory than the rows.
        if cells.len() <= self.n() {
            let known = Known {
                b: b.to_vec(),
                information: cells.to_vec(),
            };
            *self.known.lock().unwrap_or_else(|e| e.into_inner()) = Some(known);
        }
    }

    /// The `K` numbers that `compute` puts out for each row.
    fn collect<const K: usize>(
        &self,
        compute: impl Fn(Range<usize>, &mut [Column; K]) + Sync,
    ) -> [Vec<f64>; K] {
        let mut out = std::array::from_fn(|_| Vec::with_capacity(self.n()));
        let compute = |rows: Range<usize>, columns: &mut _| {
            compute(rows.clone(), columns);
            rows.len()
        };
        in_row_order(self.n(), self.threads, compute, |rows, columns| {
            for (out, column) in out.iter_mut().zip(columns) {
                out.extend_from_slice(&column[..rows.len()]);
            }
        });
        out
    }

    /// The derivative of the likelihood of each row by the predictor at `b`, 0 where it has none.
    pub(super) fn row_scores(&self, b: &[f64]) -> Vec<f64> {
        let [scores] = self.collect(|rows, [out]| {
            let mut block = self.block_at(&rows, b);
            let mut terms = Terms::none();
            block.run(Step::Terms(false, None, &mut terms));
            *out = terms.score;
            for (k, i) in rows.enumerate().filter(|&(k, _)| block.ok[k] == 0) {
                out[k] = self.obs_terms(i, block.index[k]).map_or(0.0, |(s, ..)| s);
            }
        });
        scores
    }

    /// What each row counts in the observed information of `e(V)` at `b`, 0 where it has no weight.
    fn observed_weights(&self, b: &[f64]) -> Vec<f64> {
        let [row_w] = self.collect(|rows, [out]| {
            let mut block = self.block_at(&rows, b);
            let mut terms = Terms::none();
            block.run(Step::Terms(true, None, &mut terms));
            *out = terms.observed;
            for (k, i) in rows.enumerate().filter(|&(k, _)| block.ok[k] == 0) {
                let terms = self.obs_terms_inner(i, block.index[k], true);
                out[k] = terms.map_or(0.0, |(_, w_oim, ..)| w_oim);
            }
            multiply(out, block.w);
        });
        row_w
    }

    /// The observed information of `e(V)` at `b`.
    pub(super) fn observed_information(&self, b: &[f64]) -> Vec<f64> {
        let bits = |v: &f64| v.to_bits();
        if let Some(known) = &*self.known.lock().unwrap_or_else(|e| e.into_inner())
            && known.b.iter().map(bits).eq(b.iter().map(bits))
        {
            return known.information.clone();
        }
        let cells = self.x.weighted_xtx_again(self.observed_weights(b));
        self.keep_information(b, &cells);
        cells
    }

    /// Black-box Stata 19.5: the means have no limits here, so a weight can be negative. A row without a
    /// finite weight adds nothing.
    pub(super) fn expected_information(&self, b: &[f64]) -> Vec<f64> {
        let [row_w] = self.collect(|rows, [out]| {
            let mut block = GlmBlock::at(self, &rows, b);
            block.run(Step::Means);
            block.run(Step::Expected(out));
            multiply(out, block.w);
        });
        self.x.weighted_xtx(&row_w)
    }

    /// Deviance, Pearson statistic and means at `b`.
    pub(super) fn fit_statistics(&self, b: &[f64]) -> ([f64; 2], Vec<f64>) {
        let mut sums = [0.0; 2];
        let mut mus = Vec::with_capacity(self.n());
        let compute = |rows: Range<usize>, [mu, dev, pearson]: &mut Block<3>| {
            let mut block = GlmBlock::at(self, &rows, b);
            block.run(Step::Means);
            if self.limits {
                block.run(Step::Limits);
            }
            *mu = block.mu;
            block.run(Step::Deviance(dev));
            for (dev, (w, y)) in dev.iter_mut().zip(block.w.iter().zip(block.y)) {
                // Black-box: a gamma outcome of 0 or below has no deviance, and the sum leaves it out.
                let counts = dev.is_finite() | (*y > 0.0);
                // A sum from 0 on does not change by adding 0.
                *dev = if counts { w * *dev } else { 0.0 };
            }
            block.run(Step::Squares(pearson));
            rows.len()
        };
        in_row_order(
            self.n(),
            self.threads,
            compute,
            |rows, [mu, dev, pearson]| {
                let n = rows.len();
                add_up(&mut sums[0], &dev[..n]);
                add_up(&mut sums[1], &pearson[..n]);
                mus.extend_from_slice(&mu[..n]);
            },
        );
        (sums, mus)
    }

    /// The log likelihood of the steps at the means `mu`.
    pub(super) fn total_at(&self, mu: &[f64]) -> f64 {
        let mut total = Total::new(None);
        let compute = |rows: Range<usize>, [term]: &mut Block<1>| {
            let mut block = GlmBlock::given(self, &rows, mu);
            block.run(Step::QuasiLl(term));
            multiply(term, block.w);
            rows.len()
        };
        in_row_order(self.n(), self.threads, compute, |rows, [term]| {
            total.add(&term[..rows.len()], &self.w[rows]);
        });
        total.sum.value()
    }

    /// The scores or, with `information`, the weights of each row after `irls`, at the means `mu` and
    /// the predictors of `b`: 0 where it has none. A NaN is a row without a mean.
    fn irls_terms(&self, b: &[f64], mu: &[f64], information: Option<bool>) -> Vec<f64> {
        let [found] = self.collect(|rows, [out]| {
            let mut block = GlmBlock::at(self, &rows, b);
            block.mu[..rows.len()].copy_from_slice(&mu[rows.clone()]);
            if self.link == Link::Probit {
                block.run(Step::Predictors);
            }
            block.run(Step::CheckMeans(true));
            let mut terms = Terms::none();
            block.run(Step::Terms(true, None, &mut terms));
            let Terms {
                score,
                observed,
                expected,
            } = terms;
            *out = match information {
                None => score,
                Some(true) => expected,
                Some(false) => observed,
            };
            for (k, i) in rows.enumerate().filter(|&(k, _)| block.ok[k] == 0) {
                let mu = Some(mu[i]).filter(|mu| !mu.is_nan());
                let terms = mu.and_then(|mu| self.obs_terms_at(i, block.index[k], mu));
                out[k] = terms.map_or(0.0, |(s, w_oim, w_eim)| match information {
                    None => s,
                    Some(true) => w_eim,
                    Some(false) => w_oim,
                });
            }
            if information.is_some() {
                multiply(out, block.w);
            }
        });
        found
    }

    /// The scores of each row after `irls`; see [`Self::irls_terms`].
    pub(super) fn irls_scores(&self, b: &[f64], mu: &[f64]) -> Vec<f64> {
        self.irls_terms(b, mu, None)
    }

    /// The information after `irls`; see [`Self::irls_terms`].
    pub(super) fn irls_information(&self, b: &[f64], mu: &[f64], expected: bool) -> Vec<f64> {
        self.squares(&self.irls_terms(b, mu, Some(expected)))
    }

    /// `X'WX`, where each cell adds `(w_i x_ia) x_ic` over the rows in order.
    fn squares(&self, w: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.p * self.p];
        if self.p > 0 {
            (self.x).add_products(w, &self.x, Cells::All, &mut out, self.p);
        }
        out
    }

    /// The predictors that belong to the means `mu`: NaN where there is none.
    pub(super) fn predictors(&self, mu: &[f64]) -> Vec<f64> {
        let [eta] = self.collect(|rows, [eta]| {
            let mut block = GlmBlock::given(self, &rows, mu);
            block.run(Step::Predictors);
            *eta = block.eta;
        });
        eta
    }

    /// Of the least-squares step of `irls` at `eta` and `mu`: `X'WX`, `X'Wz`, and the sums of `W` and
    /// of the weights over the rows that have a `W` and a `z`. The others are left out, among them
    /// those with a NaN.
    pub(super) fn working_sums(&self, eta: &[f64], mu: &[f64]) -> (Vec<f64>, Vec<f64>, [f64; 2]) {
        let p = self.p;
        let (mut xtwz, mut sums) = (vec![0.0; p], [0.0; 2]);
        let mut row_w = Vec::with_capacity(self.n());
        let compute = |rows: Range<usize>, [wt, z, own]: &mut Block<3>| {
            let mut block = GlmBlock::given(self, &rows, mu);
            block.eta[..rows.len()].copy_from_slice(&eta[rows.clone()]);
            block.run(Step::Working([wt, z, own]));
            rows.len()
        };
        in_row_order(self.n(), self.threads, compute, |rows, [wt, z, own]| {
            let n = rows.len();
            add_up(&mut sums[0], &wt[..n]);
            add_up(&mut sums[1], &own[..n]);
            row_w.extend_from_slice(&wt[..n]);
            if let Some(x) = self.x.all_entries().filter(|_| p < FEW_COLS) {
                let x = &x[rows.start * p..rows.end * p];
                add_weighted(x, p, &wt[..n], &z[..n], &mut xtwz);
            } else {
                for (i, (&wt, &z)) in rows.zip(wt.iter().zip(z)) {
                    self.x.add_row(i, wt, z, &mut xtwz);
                }
            }
        });
        (self.squares(&row_w), xtwz, sums)
    }

    /// Predictors and means of `irls` at `b`, NaN where there are none, and the deviance and the
    /// Pearson statistic. This one has the variances at the means `before`.
    pub(super) fn irls_pass(&self, b: &[f64], before: &[f64]) -> (Vec<f64>, Vec<f64>, f64, f64) {
        let (mut dev, mut pearson) = (0.0, 0.0);
        let (mut etas, mut mus) = (Vec::with_capacity(self.n()), Vec::with_capacity(self.n()));
        let gaussian = matches!(self.family, Family::Gaussian);
        let compute = |rows: Range<usize>, [eta, mu, dev, pearson]: &mut Block<4>| {
            let mut block = GlmBlock::at(self, &rows, b);
            block.run(Step::Means);
            block.run(Step::Clamp);
            block.run(Step::Deviance(dev));
            let mut v = [1.0; ROWS];
            if !gaussian {
                block.run(Step::Variances(&before[rows.clone()], &mut v));
            }
            for k in 0..rows.len() {
                // Without a predictor there is no mean.
                let finite = block.eta[k].is_finite();
                eta[k] = if finite { block.eta[k] } else { f64::NAN };
                mu[k] = if finite { block.mu[k] } else { f64::NAN };
                let (w, r) = (block.w[k], block.y[k] - mu[k]);
                let square = if gaussian {
                    w * r * r
                } else {
                    w * r * r / v[k]
                };
                // A sum from 0 on does not change by adding 0.
                let has_mean = !mu[k].is_nan();
                let has_deviance = has_mean & dev[k].is_finite();
                dev[k] = if has_deviance { w * dev[k] } else { 0.0 };
                pearson[k] = if has_mean & usable(v[k]) { square } else { 0.0 };
            }
            rows.len()
        };
        in_row_order(self.n(), self.threads, compute, |rows, [eta, mu, d, r]| {
            let n = rows.len();
            etas.extend_from_slice(&eta[..n]);
            mus.extend_from_slice(&mu[..n]);
            add_up(&mut dev, &d[..n]);
            add_up(&mut pearson, &r[..n]);
        });
        (etas, mus, dev, pearson)
    }

    /// The squares around the means at `b`, which do not count the offset, over the variances at the
    /// means `before`: their weighted sum over the rows where that is a number.
    pub(super) fn squares_without_offset(&self, b: &[f64], before: &[f64]) -> f64 {
        let mut sum = 0.0;
        let compute = |rows: Range<usize>, [square]: &mut Block<1>| {
            let mut block = GlmBlock::at(self, &rows, b);
            (block.eta.iter_mut().zip(block.off)).for_each(|(eta, off)| *eta -= off);
            block.run(Step::Means);
            if self.limits {
                block.run(Step::Limits);
            }
            let mut v = [0.0; ROWS];
            block.run(Step::Variances(&before[rows.clone()], &mut v));
            for k in 0..rows.len() {
                let own = block.w[k] * ((block.y[k] - block.mu[k]).powi(2) / v[k]);
                square[k] = if own.is_finite() { own } else { 0.0 };
            }
            rows.len()
        };
        in_row_order(self.n(), self.threads, compute, |rows, [square]| {
            add_up(&mut sum, &square[..rows.len()]);
        });
        sum
    }

    /// Predictors at `b`, added up from the offset on, and their exponentials.
    pub(super) fn exponentials(&self, b: &[f64]) -> [Vec<f64>; 2] {
        self.collect(|rows, [eta, mu]| {
            *eta = index_of(&self.x, b, &self.off, &rows);
            *mu = *eta;
            vmath::exp(&mut mu[..rows.len()]);
        })
    }

    /// Log likelihood of the family with all constants at the means `mu`, with the variance `s2` for
    /// the gaussian one.
    pub(super) fn family_loglik(&self, mu: &[f64], s2: f64) -> f64 {
        let Self {
            family, y, m, w, ..
        } = self;
        let two_pi = 2.0 * std::f64::consts::PI;
        let ln_factorials = match family {
            Family::Binomial(_) => LnFactorials::up_to(m),
            Family::Poisson | Family::Nbinomial { .. } => LnFactorials::up_to(y),
            _ => LnFactorials::up_to(&[]),
        };
        let ln_scale = (two_pi * s2).ln();
        let compute = |rows: Range<usize>, [out]: &mut Block<1>| {
            let n = rows.len();
            let (y, mu) = (&y[rows.clone()], &mu[rows.clone()]);
            let mut found = [0.0; ROWS];
            match family {
                Family::Gaussian => {
                    for k in 0..n {
                        out[k] = (y[k] - mu[k]).powi(2) / s2 + ln_scale;
                    }
                }
                Family::Binomial(_) => {
                    let m = &m[rows.clone()];
                    let [mut all, mut hits, mut others] = [[0.0; ROWS]; 3];
                    let (mut one, mut other) = ([0.0; ROWS], [0.0; ROWS]);
                    for k in 0..n {
                        (all[k], hits[k], others[k]) = (m[k], y[k], m[k] - y[k]);
                        let p = mu[k] / m[k];
                        (one[k], other[k]) = (p, 1.0 - p);
                    }
                    ln_factorials.of(&mut all[..n]);
                    ln_factorials.of(&mut hits[..n]);
                    ln_factorials.of(&mut others[..n]);
                    two_products(
                        n,
                        |k| (y[k], y[k] > 0.0),
                        |k| (m[k] - y[k], m[k] - y[k] > 0.0),
                        [&mut one, &mut other],
                    );
                    for k in 0..n {
                        let comb = all[k] - hits[k] - others[k];
                        out[k] = comb + one[k] + other[k];
                    }
                }
                Family::Poisson => {
                    found[..n].copy_from_slice(y);
                    ln_factorials.of(&mut found[..n]);
                    out[..n].copy_from_slice(mu);
                    vmath::ln(&mut out[..n]);
                    for k in 0..n {
                        let head = if y[k] > 0.0 { y[k] * out[k] } else { 0.0 };
                        out[k] = head - mu[k] - found[k];
                    }
                }
                // Black-box Stata 19.5: the gamma and inverse Gaussian likelihoods are evaluated at
                // unit scale whatever the dispersion estimate.
                Family::Gamma => {
                    out[..n].copy_from_slice(mu);
                    vmath::ln(&mut out[..n]);
                    (0..n).for_each(|k| out[k] = -y[k] / mu[k] - out[k]);
                }
                Family::IGaussian => {
                    (0..n).for_each(|k| out[k] = y[k].powi(3));
                    vmath::ln(&mut out[..n]);
                    for k in 0..n {
                        let square = (y[k] - mu[k]).powi(2) / (y[k] * mu[k] * mu[k]);
                        out[k] = square + out[k] + two_pi.ln();
                    }
                }
                &Family::Nbinomial { alpha: a, .. } => {
                    found[..n].copy_from_slice(y);
                    ln_factorials.of(&mut found[..n]);
                    let [t1, t2] = nb_parts(a, y, mu);
                    for k in 0..n {
                        out[k] = if a < 1e-12 && a * mu[k] < 1e-12 {
                            t1[k] - mu[k] - found[k]
                        } else {
                            nb_ln_gamma_diff_scaled(y[k], 1.0 / a) - found[k] + t1[k] - t2[k]
                        };
                    }
                }
            }
            multiply(&mut out[..n], &w[rows]);
            n
        };
        let mut sum = no_products();
        in_row_order(self.n(), self.threads, compute, |rows, [term]| {
            add_up(&mut sum, &term[..rows.len()]);
        });
        match family {
            Family::Gaussian | Family::IGaussian => -0.5 * sum,
            _ => sum,
        }
    }
}

impl Terms {
    fn none() -> Self {
        Self {
            score: [0.0; ROWS],
            observed: [0.0; ROWS],
            expected: [0.0; ROWS],
        }
    }
}

/// `out[a] += (w_i x_ia) z_i` for the rows of `p < FEW_COLS` columns.
fn add_weighted(x: &[f64], p: usize, w: &[f64], z: &[f64], out: &mut [f64]) {
    match p {
        1 => Arch::new().dispatch(Weighted::<1> { x, w, z, out }),
        2 => Arch::new().dispatch(Weighted::<2> { x, w, z, out }),
        3 => Arch::new().dispatch(Weighted::<3> { x, w, z, out }),
        4 => Arch::new().dispatch(Weighted::<4> { x, w, z, out }),
        5 => Arch::new().dispatch(Weighted::<5> { x, w, z, out }),
        _ => (),
    }
}

/// See [`add_weighted`].
struct Weighted<'a, const P: usize> {
    x: &'a [f64],
    w: &'a [f64],
    z: &'a [f64],
    out: &'a mut [f64],
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl<const P: usize> WithSimd for Weighted<'_, P> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let Self { x, w, z, out } = self;
        let mut sums: [f64; P] = std::array::from_fn(|a| out[a]);
        for (x, (w, z)) in x.as_chunks::<P>().0.iter().zip(w.iter().zip(z)) {
            sums.iter_mut()
                .zip(x)
                .for_each(|(sum, x)| *sum += w * x * z);
        }
        out[..P].copy_from_slice(&sums);
    }
}

#[cfg(test)]
mod tests;
