//! The likelihood of parametric survival models for a block of records at a time.
//!
//! Every number has the bits of [`streg_obs_derivs`], the function for one record: the same
//! operations in the same order. Records at the limits of the formulas get that function.

use std::ops::Range;

use faer::traits::pulp::{Arch, Simd, WithSimd};
use rustata_mata::vmath;

use crate::estimation::count_rows::Column;
use crate::estimation::normal_rows::mills;
use crate::estimation::row_blocks::ROWS;
use crate::estimation::survival::{StregDist, StregMetric, streg_obs_derivs};

/// The records of a survival model.
#[derive(Clone, Copy)]
pub(crate) struct Records<'a> {
    pub(crate) dist: StregDist,
    pub(crate) metric: StregMetric,
    /// The start and the end of each record, and whether it ends with a failure.
    pub(crate) t0: &'a [f64],
    pub(crate) t: &'a [f64],
    pub(crate) d: &'a [bool],
    /// The time that a Weibull model divides the others by, or 0.
    pub(crate) t_ref: f64,
}

/// What the likelihood needs of the times of each record, the same for all coefficients.
pub(crate) struct Logs {
    /// `ln(t)`, less the logarithm of the time of reference if there is one.
    end: Vec<f64>,
    /// `ln(t0)`, or `ln(t / t0)` for a Weibull model; 0 where a record starts at 0. Empty if all do
    /// so.
    start: Vec<f64>,
    /// Whether a record has no length, or starts before 0.
    are_odd: bool,
}

impl Logs {
    pub(crate) fn new(records: &Records<'_>) -> Self {
        let Records { t0, t, t_ref, .. } = *records;
        let is_weibull = records.dist == StregDist::Weibull;
        let shifted = is_weibull && records.metric == StregMetric::Hazard && t_ref > 0.0;
        let end = if shifted {
            let log = |t: &f64| {
                let rel = (t - t_ref) / t_ref;
                if rel.abs() < 0.5 {
                    rel.ln_1p()
                } else {
                    (t / t_ref).ln()
                }
            };
            t.iter().map(log).collect()
        } else {
            let mut end = t.to_vec();
            vmath::ln(&mut end);
            end
        };
        let log = |(&t0, &t): (&f64, &f64)| {
            if t0 <= 0.0 {
                0.0
            } else if is_weibull {
                ((t - t0) / t0).ln_1p()
            } else {
                t0.ln()
            }
        };
        let late = t0.iter().any(|&t0| t0 > 0.0);
        Self {
            end,
            start: if late {
                t0.iter().zip(t).map(log).collect()
            } else {
                Vec::new()
            },
            are_odd: !t0.iter().zip(t).all(|(&t0, &t)| t0 >= 0.0 && t > t0),
        }
    }
}

impl Records<'_> {
    /// The log likelihood of the `rows` with the linear predictors `eta` and `theta` and, if there is
    /// space for them, its derivatives in the order of [`streg_obs_derivs`]; and how many rows come
    /// before the first one without a likelihood.
    pub(crate) fn rows(
        &self,
        logs: &Logs,
        rows: Range<usize>,
        eta: &Column,
        theta: &Column,
        out: &mut [Column],
    ) -> usize {
        let n = rows.len();
        let mut d = [0.0; ROWS];
        for (d, &failed) in d.iter_mut().zip(&self.d[rows.clone()]) {
            *d = f64::from(failed);
        }
        let mut alone = [logs.are_odd; ROWS];
        if !logs.are_odd {
            let start = if logs.start.is_empty() {
                &[]
            } else {
                &logs.start[rows.clone()]
            };
            Arch::new().dispatch(Kernel {
                records: self,
                t0: &self.t0[rows.clone()],
                t: &self.t[rows.clone()],
                d: &d,
                ln_t: &logs.end[rows.clone()],
                start,
                eta,
                theta,
                out: &mut *out,
                alone: &mut alone,
            });
        }
        if alone[..n].iter().any(|&alone| alone) {
            for k in (0..n).filter(|&k| alone[k]) {
                let i = rows.start + k;
                let (t0, t, d) = (self.t0[i], self.t[i], self.d[i]);
                let one = (eta[k], theta[k]);
                let row =
                    streg_obs_derivs(self.dist, self.metric, t0, t, d, one.0, one.1, self.t_ref);
                let Some((ll, g_eta, g_theta, ee, et, tt)) = row else {
                    return k;
                };
                let row = [ll, g_eta, g_theta, ee, et, tt];
                out.iter_mut().zip(row).for_each(|(out, v)| out[k] = v);
            }
        }
        n
    }
}

/// A block of records.
struct Kernel<'a> {
    records: &'a Records<'a>,
    t0: &'a [f64],
    t: &'a [f64],
    /// 1 for a failure and 0 without one.
    d: &'a Column,
    ln_t: &'a [f64],
    /// See [`Logs`]; empty if no record of the block starts late.
    start: &'a [f64],
    eta: &'a Column,
    theta: &'a Column,
    out: &'a mut [Column],
    /// Set for the records that need the function for one record.
    alone: &'a mut [bool; ROWS],
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for Kernel<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        match (self.records.dist, self.records.metric) {
            (StregDist::Exponential, metric) => self.exponential(metric == StregMetric::Hazard),
            (StregDist::Weibull, metric) => self.weibull(metric == StregMetric::Hazard),
            (StregDist::Lognormal, _) => self.lognormal(),
            (StregDist::Loglogistic, _) => self.loglogistic(),
            (StregDist::Gompertz, _) => self.gompertz(),
        }
    }
}

/// `value` if `condition`, else 0.
#[inline(always)]
fn only(condition: bool, value: f64) -> f64 {
    if condition { value } else { 0.0 }
}

/// Below these limits no product of a formula overflows, and no exponential is cut off.
const MOST_INDEX: f64 = 300.0;
const MOST_THETA: f64 = 100.0;
const MOST_LOG: f64 = 1e10;

impl Kernel<'_> {
    #[inline(always)]
    fn exponential(self, hazard: bool) {
        let n = self.t.len();
        let (eta, t, t0) = (&self.eta[..n], &self.t[..n], &self.t0[..n]);
        let (ln_t, d) = (&self.ln_t[..n], &self.d[..n]);
        let mut hazards = [0.0; ROWS];
        let hazards = &mut hazards[..n];
        for k in 0..n {
            hazards[k] = if hazard { eta[k] } else { -eta[k] };
        }
        vmath::exp(hazards);
        for k in 0..n {
            hazards[k] *= t[k] - t0[k];
        }
        for k in 0..n {
            self.alone[k] = !(eta[k].abs() <= MOST_INDEX && hazards[k].is_finite());
        }
        let ll = &mut self.out[0][..n];
        for k in 0..n {
            let log = if hazard {
                eta[k] + ln_t[k]
            } else {
                ln_t[k] - eta[k]
            };
            ll[k] = d[k] * log - hazards[k];
        }
        if let [_, g_eta, g_theta, ee, et, tt] = self.out {
            for k in 0..n {
                g_eta[k] = if hazard {
                    d[k] - hazards[k]
                } else {
                    -d[k] + hazards[k]
                };
            }
            ee[..n].copy_from_slice(hazards);
            for zero in [g_theta, et, tt] {
                zero[..n].fill(0.0);
            }
        }
    }

    #[inline(always)]
    fn weibull(self, hazard: bool) {
        let n = self.t.len();
        let (eta, theta) = (&self.eta[..n], &self.theta[..n]);
        let (ln_t, d) = (&self.ln_t[..n], &self.d[..n]);
        let alone = &mut self.alone[..n];
        // The shape, `p ln(t)` or `p (ln(t) - eta)`, and the logarithm of the cumulative hazard.
        let [mut p, mut log, mut s, mut h1] = [[0.0; ROWS]; 4];
        p[..n].copy_from_slice(theta);
        vmath::exp(&mut p[..n]);
        for k in 0..n {
            log[k] = p[k] * if hazard { ln_t[k] } else { ln_t[k] - eta[k] };
            s[k] = if hazard { eta[k] + log[k] } else { log[k] };
            alone[k] = !(theta[k].abs() <= MOST_THETA
                && s[k].abs() <= MOST_INDEX
                && log[k].abs() <= MOST_LOG
                && (hazard || eta[k].abs() <= MOST_INDEX));
        }
        h1[..n].copy_from_slice(&s[..n]);
        vmath::exp(&mut h1[..n]);
        // The cumulative hazard within the record, its derivatives by `theta`, and for `eta` in the
        // metric of time `1 + log` times it.
        let [mut dh, mut db, mut dc, mut de] = [[0.0; ROWS]; 4];
        for k in 0..n {
            let b1 = log[k] * h1[k];
            dh[k] = h1[k];
            db[k] = b1;
            dc[k] = b1 * (1.0 + log[k]);
            de[k] = (1.0 + log[k]) * h1[k];
        }
        if !self.start.is_empty() {
            let (start, t0) = (&self.start[..n], &self.t0[..n]);
            let [mut delta, mut within, mut before] = [[0.0; ROWS]; 3];
            for k in 0..n {
                delta[k] = p[k] * start[k];
                within[k] = -delta[k];
                before[k] = -delta[k];
                let usual = delta[k] > 0.0 && delta[k] <= MOST_INDEX;
                alone[k] |= t0[k] > 0.0 && !usual;
            }
            vmath::exp_m1(&mut within[..n]);
            vmath::exp(&mut before[..n]);
            for k in 0..n {
                let own = h1[k] * (-within[k]);
                let h0 = h1[k] * before[k];
                let (one, delta) = (log[k], delta[k]);
                let zero = one - delta;
                let late = t0[k] > 0.0;
                dh[k] = if late { own } else { dh[k] };
                db[k] = if late { one * own + delta * h0 } else { db[k] };
                dc[k] = if late {
                    one * (1.0 + one) * own + delta * (1.0 + one + zero) * h0
                } else {
                    dc[k]
                };
                de[k] = if late {
                    (1.0 + one) * own + delta * h0
                } else {
                    de[k]
                };
            }
        }
        let ll = &mut self.out[0][..n];
        for k in 0..n {
            ll[k] = only(d[k] > 0.0, theta[k] + s[k]) - dh[k];
        }
        let [_, g_eta, g_theta, ee, et, tt] = self.out else {
            return;
        };
        for k in 0..n {
            g_theta[k] = only(d[k] > 0.0, 1.0 + log[k]) - db[k];
            tt[k] = dc[k] - only(d[k] > 0.0, log[k]);
        }
        if hazard {
            for k in 0..n {
                g_eta[k] = d[k] - dh[k];
            }
            ee[..n].copy_from_slice(&dh[..n]);
            et[..n].copy_from_slice(&db[..n]);
            return;
        }
        for k in 0..n {
            let nothing = dh[k] == 0.0;
            g_eta[k] = only(!(nothing && d[k] == 0.0), p[k] * (dh[k] - d[k]));
            ee[k] = only(!nothing, p[k] * p[k] * dh[k]);
            let inner = d[k] - de[k];
            et[k] = only(inner != 0.0, p[k] * inner);
        }
    }

    /// The likelihoods of models for `z = (ln(t) - eta) / exp(theta)`, from the log likelihood, `z`
    /// and the first two derivatives by `z`, the second one times -1, at the end of each record and
    /// at its start.
    #[inline(always)]
    fn combine(self, scale: &Column, end: &[Column; 4], start: &[Column; 4]) {
        let n = self.t.len();
        let d = &self.d[..n];
        let ([ll1, z1, g1, h1], [ll0, z0, g0, h0]) = (end, start);
        let ll = &mut self.out[0][..n];
        for k in 0..n {
            ll[k] = ll1[k] - ll0[k];
        }
        let [_, g_eta, g_theta, ee, et, tt] = self.out else {
            return;
        };
        for k in 0..n {
            let (z1, g1, h1, z0, g0, h0) = (z1[k], g1[k], h1[k], z0[k], g0[k], h0[k]);
            let (g_sum, h_sum, scale) = (g1 + g0, h1 + h0, scale[k]);
            let inner = (z1 * h1 - g1) + (z0 * h0 - g0);
            g_eta[k] = only(g_sum != 0.0, -scale * g_sum);
            g_theta[k] = -d[k] - z1 * g1 - z0 * g0;
            ee[k] = only(h_sum != 0.0, scale * scale * h_sum);
            et[k] = only(inner != 0.0, scale * inner);
            tt[k] = (z1 * z1 * h1 - z1 * g1) + (z0 * z0 * h0 - z0 * g0);
        }
    }

    /// `exp(-theta)`, and `z` at the end of each record and at its start.
    #[inline(always)]
    fn residuals(&mut self, most: f64) -> [Column; 3] {
        let n = self.t.len();
        let (eta, theta) = (&self.eta[..n], &self.theta[..n]);
        let alone = &mut self.alone[..n];
        let [mut scale, mut z1, mut z0] = [[0.0; ROWS]; 3];
        for k in 0..n {
            scale[k] = -theta[k];
        }
        vmath::exp(&mut scale[..n]);
        for k in 0..n {
            z1[k] = (self.ln_t[k] - eta[k]) * scale[k];
            alone[k] = !(theta[k].abs() <= MOST_THETA
                && eta[k].abs() <= MOST_INDEX
                && z1[k].abs() <= most);
        }
        if !self.start.is_empty() {
            for k in 0..n {
                let late = self.t0[k] > 0.0;
                z0[k] = only(late, (self.start[k] - eta[k]) * scale[k]);
                // Also false for a missing number.
                let inside = z0[k].abs() <= most;
                alone[k] |= late && !inside;
            }
        }
        [scale, z1, z0]
    }

    #[inline(always)]
    fn lognormal(mut self) {
        let n = self.t.len();
        let derivs = self.out.len() > 1;
        // From 38 on the function for one record has other formulas.
        let [scale, z1, z0] = self.residuals(37.0);
        let half_ln2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
        let mut end = [[0.0; ROWS], z1, [0.0; ROWS], [0.0; ROWS]];
        let mut start = [[0.0; ROWS], z0, [0.0; ROWS], [0.0; ROWS]];
        // The ends without a failure, then the starts, need the normal distribution.
        let (mut at, mut z) = ([0; ROWS], [0.0; ROWS]);
        let mut parts = [[0.0; ROWS]; 3];
        let parts = &mut parts[..if derivs { 3 } else { 1 }];
        let mut found = 0;
        for k in 0..n {
            at[found] = k;
            z[found] = -z1[k];
            found += usize::from(self.d[k] == 0.0);
            end[0][k] = -self.theta[k] - half_ln2pi - 0.5 * z1[k] * z1[k];
            end[2][k] = -z1[k];
            end[3][k] = 1.0;
        }
        mills(&z[..found], parts);
        for (j, &k) in at[..found].iter().enumerate() {
            end[0][k] = parts[0][j];
            if let [_, lam, slope] = &*parts {
                (end[2][k], end[3][k]) = (-lam[j], -slope[j]);
            }
        }
        if !self.start.is_empty() {
            found = 0;
            for (k, z0) in z0[..n].iter().enumerate() {
                at[found] = k;
                z[found] = -z0;
                found += usize::from(self.t0[k] > 0.0);
            }
            mills(&z[..found], parts);
            for (j, &k) in at[..found].iter().enumerate() {
                start[0][k] = parts[0][j];
                if let [_, lam, slope] = &*parts {
                    (start[2][k], start[3][k]) = (lam[j], slope[j]);
                }
            }
        }
        self.combine(&scale, &end, &start);
    }

    #[inline(always)]
    fn loglogistic(mut self) {
        let n = self.t.len();
        // From 50 on the function for one record has other formulas.
        let [scale, u1, u0] = self.residuals(49.0);
        let mut end = [[0.0; ROWS], u1, [0.0; ROWS], [0.0; ROWS]];
        let mut start = [[0.0; ROWS], u0, [0.0; ROWS], [0.0; ROWS]];
        let [softplus, invlogit] = logistic(&u1, n);
        for k in 0..n {
            let (d, q) = (self.d[k], invlogit[k]);
            end[0][k] = only(d > 0.0, -self.theta[k] + u1[k]) - (1.0 + d) * softplus[k];
            end[2][k] = d - (1.0 + d) * q;
            end[3][k] = (1.0 + d) * q * (1.0 - q);
        }
        if !self.start.is_empty() {
            let [softplus, invlogit] = logistic(&u0, n);
            for k in 0..n {
                let (late, q) = (self.t0[k] > 0.0, invlogit[k]);
                start[0][k] = only(late, -softplus[k]);
                start[2][k] = only(late, q);
                start[3][k] = only(late, -q * (1.0 - q));
            }
        }
        self.combine(&scale, &end, &start);
    }

    #[inline(always)]
    fn gompertz(self) {
        let n = self.t.len();
        let (eta, theta) = (&self.eta[..n], &self.theta[..n]);
        let (t, t0, d) = (&self.t[..n], &self.t0[..n], &self.d[..n]);
        let alone = &mut self.alone[..n];
        // The logarithm of the hazard at the start, and the integrals of the hazard since then.
        let [mut hazard, mut x, mut exps, mut exps_m1] = [[0.0; ROWS]; 4];
        for k in 0..n {
            let late = t0[k] > 0.0;
            let at_start = eta[k] + theta[k] * t0[k];
            hazard[k] = if late { at_start } else { eta[k] };
            x[k] = theta[k] * (t[k] - t0[k]);
            alone[k] = !(hazard[k].abs() <= MOST_INDEX
                && eta[k].abs() <= MOST_INDEX
                && x[k].abs() <= MOST_INDEX
                && theta[k].is_finite());
        }
        exps[..n].copy_from_slice(&x[..n]);
        exps_m1[..n].copy_from_slice(&x[..n]);
        vmath::exp(&mut hazard[..n]);
        vmath::exp(&mut exps[..n]);
        vmath::exp_m1(&mut exps_m1[..n]);
        let [mut e0, mut e1, mut e2] = [[0.0; ROWS]; 3];
        for k in 0..n {
            let (g, x, exp, at) = (theta[k], x[k], exps[k], t0[k]);
            let late = at > 0.0;
            let t = t[k] - at;
            let ax = x.abs();
            // The first terms of the series where the differences would lose digits.
            let j0 = if ax < 1e-5 {
                t * (1.0 + x * (0.5 + x * (1.0 / 6.0 + x / 24.0)))
            } else {
                exps_m1[k] / g
            };
            let j1 = if ax < 1e-4 {
                t * t * (0.5 + x * (1.0 / 3.0 + x * (0.125 + x * (1.0 / 30.0 + x / 144.0))))
            } else {
                (t * exp - j0) / g
            };
            let j2 = if ax < 1e-3 {
                t * t
                    * t
                    * (1.0 / 3.0
                        + x * (0.25 + x * (0.1 + x * (1.0 / 36.0 + x * (1.0 / 168.0 + x / 960.0)))))
            } else {
                (t * t * exp - 2.0 * j1) / g
            };
            e0[k] = hazard[k] * j0;
            e1[k] = hazard[k] * if late { at * j0 + j1 } else { j1 };
            e2[k] = hazard[k]
                * if late {
                    at * at * j0 + 2.0 * at * j1 + j2
                } else {
                    j2
                };
            let finite = |v: f64| v.abs() < f64::INFINITY;
            let all = finite(j0) & finite(j1) & finite(j2);
            alone[k] |= !(all & finite(e0[k]) & finite(e1[k]) & finite(e2[k]));
        }
        let ll = &mut self.out[0][..n];
        for k in 0..n {
            let log = eta[k] + theta[k] * t[k] + self.ln_t[k];
            ll[k] = only(d[k] > 0.0, log) - e0[k];
        }
        if let [_, g_eta, g_theta, ee, et, tt] = self.out {
            for k in 0..n {
                g_eta[k] = d[k] - e0[k];
                g_theta[k] = only(d[k] > 0.0, t[k]) - e1[k];
            }
            ee[..n].copy_from_slice(&e0[..n]);
            et[..n].copy_from_slice(&e1[..n]);
            tt[..n].copy_from_slice(&e2[..n]);
        }
    }
}

/// `ln(1 + exp(u))` and `exp(u) / (1 + exp(u))` of the first `n` numbers.
#[inline(always)]
fn logistic(u: &Column, n: usize) -> [Column; 2] {
    let [mut softplus, mut invlogit] = [[0.0; ROWS]; 2];
    for k in 0..n {
        softplus[k] = -u[k].abs();
    }
    vmath::exp(&mut softplus[..n]);
    for k in 0..n {
        let e = softplus[k];
        invlogit[k] = if u[k] >= 0.0 { 1.0 } else { e } / (1.0 + e);
    }
    vmath::ln_1p(&mut softplus[..n]);
    for k in 0..n {
        softplus[k] = if u[k] > 0.0 {
            u[k] + softplus[k]
        } else {
            softplus[k]
        };
    }
    [softplus, invlogit]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers that look random, from 0 to 1.
    fn units(n: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(11);
                (state >> 33) as f64 / 2f64.powi(31)
            })
            .collect()
    }

    #[test]
    fn blocks_have_the_bits_of_single_records() {
        let n = 30 * ROWS;
        let (u, v, w) = (units(n, 5), units(n, 6), units(n, 7));
        let kinds = [
            (StregDist::Exponential, StregMetric::Hazard),
            (StregDist::Exponential, StregMetric::Time),
            (StregDist::Weibull, StregMetric::Hazard),
            (StregDist::Weibull, StregMetric::Time),
            (StregDist::Lognormal, StregMetric::Time),
            (StregDist::Loglogistic, StregMetric::Time),
            (StregDist::Gompertz, StregMetric::Hazard),
        ];
        let (mut refused, mut taken) = (0, 0);
        for (case, scale) in [1.0, 1e-3, 1e5, 1e200].into_iter().enumerate() {
            for late in [false, true] {
                for (dist, metric) in kinds {
                    let t: Vec<f64> = u.iter().map(|u| scale * (u + 1e-9)).collect();
                    let start = |i: usize| {
                        if late && i.is_multiple_of(3) {
                            t[i] * [v[i], 1e-9, 1.0 - 1e-12][i / 3 % 3]
                        } else {
                            0.0
                        }
                    };
                    let t0: Vec<f64> = (0..n).map(start).collect();
                    let d: Vec<bool> = w.iter().map(|w| *w > 0.4).collect();
                    let records = Records {
                        dist,
                        metric,
                        t0: &t0,
                        t: &t,
                        d: &d,
                        t_ref: if case == 2 { 0.7 * scale } else { 0.0 },
                    };
                    let logs = Logs::new(&records);
                    for first in (0..n).step_by(ROWS) {
                        let rows = first..(first + ROWS - first / ROWS).min(n);
                        let [mut eta, mut theta] = [[0.0; ROWS]; 2];
                        for k in 0..rows.len() {
                            // Now and then an index at or beyond a limit.
                            let i = first + k;
                            let wide = [1.0, 1.0, 1.0, 40.0, 1.0, 1000.0][first / ROWS % 6];
                            eta[k] = wide * (6.0 * v[i] - 3.0) - scale.ln() * f64::from(case < 3);
                            theta[k] = match i % 11 {
                                0 => 0.0,
                                1 => 1e-7 * w[i],
                                2 => -1e-4 * w[i],
                                _ => wide.min(150.0) * (2.0 * w[i] - 1.2),
                            };
                        }
                        let mut out = [[0.0; ROWS]; 6];
                        let good = records.rows(&logs, rows.clone(), &eta, &theta, &mut out);
                        let mut alone = [[0.0; ROWS]; 1];
                        let same = records.rows(&logs, rows.clone(), &eta, &theta, &mut alone);
                        assert_eq!(good, same);
                        for (k, i) in rows.clone().enumerate().take(good + 1) {
                            let (eta, theta) = (eta[k], theta[k]);
                            let t_ref = records.t_ref;
                            let own = streg_obs_derivs(
                                dist, metric, t0[i], t[i], d[i], eta, theta, t_ref,
                            );
                            let case =
                                format!("{dist:?} {metric:?} {} {} {eta} {theta}", t0[i], t[i]);
                            let Some((ll, g_eta, g_theta, ee, et, tt)) = own else {
                                assert_eq!(k, good, "{case}");
                                refused += 1;
                                continue;
                            };
                            assert!(k < good, "{case}");
                            taken += 1;
                            let own = [ll, g_eta, g_theta, ee, et, tt].map(f64::to_bits);
                            let found = out.each_ref().map(|out| out[k].to_bits());
                            assert_eq!(found, own, "{case}");
                            assert_eq!(alone[0][k].to_bits(), own[0], "{case}");
                        }
                    }
                }
            }
        }
        assert!(refused > 100 && taken > 100_000, "{refused} {taken}");
    }
}
