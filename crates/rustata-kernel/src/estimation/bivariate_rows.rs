//! The likelihood of two probit outcomes with correlated errors, for one row and for the rows of a
//! block.
//!
//! The block has the bits of the functions for one row: the same operations in the same order. Rows
//! at the limits of the formulas get those functions.

use std::f64::consts::PI;

use faer::traits::pulp::{Arch, Simd, WithSimd};
use rustata_mata::vmath;

use crate::estimation::count_rows::Column;
use crate::estimation::heavy_math::{
    BvnAtRho, GL10_W, INV_SQRT_2PI, bvn_cdf_derivs, bvn_cdf_derivs12,
};
use crate::estimation::normal_rows::norm_cdfs;
use crate::estimation::row_blocks::{ROWS, rows_before};

/// What a row adds to the sums of a bivariate probit likelihood: `h11` times the products of the
/// first equation's regressors with each other, and so on. The third elements are for `athrho`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BivariateTerms {
    pub(crate) ll: f64,
    pub(crate) g: [f64; 3],
    pub(crate) h11: f64,
    pub(crate) h12: f64,
    pub(crate) h22: f64,
    pub(crate) h_th: [f64; 3],
}

/// The numbers of [`BivariateTerms`].
pub(crate) const TERMS: usize = 10;

impl BivariateTerms {
    /// The numbers in the order of their columns.
    fn numbers(self) -> [f64; TERMS] {
        let ([g1, g2, g3], [t1, t2, t3]) = (self.g, self.h_th);
        [
            self.ll, g1, g2, g3, self.h11, self.h12, self.h22, t1, t2, t3,
        ]
    }

    /// The terms of row `k` of a block.
    pub(crate) fn of(block: &[Column; TERMS], k: usize) -> Self {
        let [ll, g1, g2, g3, h11, h12, h22, t1, t2, t3] = block.each_ref().map(|v| v[k]);
        Self {
            ll,
            g: [g1, g2, g3],
            h11,
            h12,
            h22,
            h_th: [t1, t2, t3],
        }
    }
}

/// The terms of a row with weight `w`, whose outcomes have the signs `q = 2y - 1`, the linear indexes
/// `e`, and the probability `prob`.
pub(crate) fn bivariate_terms(
    w: f64,
    q: [f64; 2],
    e: [f64; 2],
    rho: f64,
    prob: f64,
) -> BivariateTerms {
    let [q1, q2] = q;
    let q12 = q1 * q2;
    let r = q12 * rho;
    let d = bvn_cdf_derivs12(q1 * e[0], q2 * e[1], r);
    let inv_p = 1.0 / prob;
    let la = d.da * inv_p;
    let lb = d.db * inv_p;
    let lr = d.dr * inv_p;
    let laa = d.daa * inv_p - la * la;
    let lbb = d.dbb * inv_p - lb * lb;
    let lab = d.dab * inv_p - la * lb;
    let lar = d.dar * inv_p - la * lr;
    let lbr = d.dbr * inv_p - lb * lr;
    let lrr = d.drr * inv_p - lr * lr;

    // The derivatives of `r` in `athrho`.
    let omr2 = 1.0 - rho * rho;
    let dr_dt = q12 * omr2;
    let d2r_dt2 = -2.0 * r * omr2;
    BivariateTerms {
        ll: w * prob.ln(),
        g: [w * q1 * la, w * q2 * lb, w * lr * dr_dt],
        h11: -w * laa,
        h12: -w * q12 * lab,
        h22: -w * lbb,
        h_th: [
            -w * q1 * lar * dr_dt,
            -w * q2 * lbr * dr_dt,
            -w * (lrr * dr_dt * dr_dt + lr * d2r_dt2),
        ],
    }
}

/// The bivariate probit likelihood at one `athrho`.
pub(crate) struct BiprobitAt {
    rho: f64,
    /// `Phi_2` at `rho` and at `-rho`.
    cdf: [BvnAtRho; 2],
}

fn is_probability(prob: f64) -> bool {
    prob > 1e-300 && prob.is_finite()
}

/// Up to this size of both limits no part of a formula overflows.
const USUAL: f64 = 1e6;

impl BiprobitAt {
    pub(crate) fn new(athrho: f64) -> Self {
        let rho = athrho.tanh();
        Self {
            rho,
            cdf: [BvnAtRho::new(rho), BvnAtRho::new(-rho)],
        }
    }

    /// Probability of a row's two outcomes, with signs `q = 2y - 1` and linear indexes `e`.
    fn prob(&self, q: [f64; 2], e: [f64; 2]) -> Option<f64> {
        let prob = self.cdf[usize::from(q[0] != q[1])].cdf(q[0] * e[0], q[1] * e[1]);
        is_probability(prob).then_some(prob)
    }

    /// The derivatives of the logarithm of [`Self::prob`] in the two indexes and `athrho`.
    pub(crate) fn derivs(&self, q: [f64; 2], e: [f64; 2]) -> Option<[f64; 3]> {
        let omr2 = 1.0 - self.rho * self.rho;
        let prob = self.prob(q, e)?;
        let [q1, q2] = q;
        let (da, dc, dr) = bvn_cdf_derivs(q1 * e[0], q2 * e[1], q1 * q2 * self.rho);
        let d_athrho = q1 * q2 * omr2 * dr / prob;
        Some([q1 * da / prob, q2 * dc / prob, d_athrho])
    }

    /// The weighted log likelihood of rows with the weights `w`, the signs `q` and the linear indexes
    /// `e`, and the other [`BivariateTerms`] if there is space for them; and how many rows come before
    /// the first one without a probability.
    pub(crate) fn rows(
        &self,
        w: &[f64],
        q: [&[f64]; 2],
        e: [&Column; 2],
        out: &mut [Column],
    ) -> usize {
        let n = w.len();
        let mut good = [true; ROWS];
        // The correlation has the same sign for all outcomes of a group.
        for (group, cdf) in self.cdf.iter().enumerate() {
            let mut own = Group {
                rho: if group == 0 { self.rho } else { -self.rho },
                q12: if group == 0 { 1.0 } else { -1.0 },
                rows: 0,
                w: [0.0; ROWS],
                q: [[0.0; ROWS]; 2],
                limits: [[0.0; ROWS]; 2],
            };
            let mut places = [0; ROWS];
            for k in 0..n {
                let (at, q1, q2) = (own.rows, q[0][k], q[1][k]);
                places[at] = k;
                own.w[at] = w[k];
                own.q[0][at] = q1;
                own.q[1][at] = q2;
                own.limits[0][at] = q1 * e[0][k];
                own.limits[1][at] = q2 * e[1][k];
                own.rows += usize::from((q1 != q2) == (group == 1));
            }
            let places = &places[..own.rows];
            let [a, b] = &own.limits;
            let mut prob = [0.0; ROWS];
            cdfs(
                cdf,
                &a[..places.len()],
                &b[..places.len()],
                &mut prob[..places.len()],
            );
            let mut terms = [[0.0; ROWS]; TERMS];
            let terms = &mut terms[..out.len()];
            Arch::new().dispatch(Terms {
                group: &own,
                prob: &prob,
                out: terms,
            });
            for (j, &k) in places.iter().enumerate() {
                good[k] = is_probability(prob[j]);
                if a[j].abs() <= USUAL && b[j].abs() <= USUAL {
                    for (out, term) in out.iter_mut().zip(&*terms) {
                        out[k] = term[j];
                    }
                } else if good[k] {
                    let e = [e[0][k], e[1][k]];
                    let own = bivariate_terms(w[k], [q[0][k], q[1][k]], e, self.rho, prob[j]);
                    let own = own.numbers();
                    out.iter_mut().zip(own).for_each(|(out, v)| out[k] = v);
                }
            }
        }
        rows_before(n, |k| good[k])
    }
}

/// [`BvnAtRho::cdf`] of the limits `a` and `b` of each row.
fn cdfs(at: &BvnAtRho, a: &[f64], b: &[f64], out: &mut [f64]) {
    let r = at.r;
    if r != 0.0 && r.abs() < 0.925 {
        Arch::new().dispatch(Cdfs {
            at,
            a,
            b,
            out: &mut *out,
        });
    }
    for ((out, &a), &b) in out.iter_mut().zip(a).zip(b) {
        let is_done = r != 0.0 && r.abs() < 0.925 && a.abs() <= USUAL && b.abs() <= USUAL;
        if !is_done {
            *out = at.cdf(a, b);
        }
    }
}

/// The quadrature of [`BvnAtRho::cdf`] for a correlation below 0.925 that is not zero.
struct Cdfs<'a> {
    at: &'a BvnAtRho,
    a: &'a [f64],
    b: &'a [f64],
    out: &'a mut [f64],
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for Cdfs<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let n = self.out.len();
        let (a, b) = (&self.a[..n], &self.b[..n]);
        let [mut hk, mut hs, mut sum] = [[0.0; ROWS]; 3];
        for k in 0..n {
            let (dh, dk) = (-a[k], -b[k]);
            hk[k] = dh * dk;
            hs[k] = 0.5 * (dh * dh + dk * dk);
        }
        for (i, (sn, cos_sq)) in self.at.nodes.0.iter().zip(&self.at.nodes.1).enumerate() {
            let mut exps = [0.0; ROWS];
            for k in 0..n {
                exps[k] = (sn * hk[k] - hs[k]) / cos_sq;
            }
            vmath::exp(&mut exps[..n]);
            let weight = GL10_W[i / 2];
            for k in 0..n {
                sum[k] += weight * exps[k];
            }
        }
        let [mut first, mut second] = [[0.0; ROWS]; 2];
        first[..n].copy_from_slice(a);
        second[..n].copy_from_slice(b);
        norm_cdfs(&mut first[..n]);
        norm_cdfs(&mut second[..n]);
        for k in 0..n {
            let bvn = sum[k] * self.at.asin_r / (4.0 * PI) + first[k] * second[k];
            self.out[k] = bvn.clamp(0.0, 1.0);
        }
    }
}

/// Rows of a block for whose outcomes the errors have the correlation `rho`.
struct Group {
    rho: f64,
    /// The product of the two signs of each row.
    q12: f64,
    rows: usize,
    w: Column,
    q: [Column; 2],
    /// The signs times the linear indexes.
    limits: [Column; 2],
}

/// [`bivariate_terms`] of the rows of a group with the probabilities `prob`.
struct Terms<'a> {
    group: &'a Group,
    prob: &'a Column,
    out: &'a mut [Column],
}

impl WithSimd for Terms<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let Group {
            rho,
            q12,
            rows: n,
            w,
            q: [q1, q2],
            limits: [a, b],
        } = self.group;
        let (n, prob) = (*n, self.prob);
        let ll = &mut self.out[0];
        ll[..n].copy_from_slice(&prob[..n]);
        vmath::ln(&mut ll[..n]);
        for k in 0..n {
            ll[k] *= w[k];
        }
        let [_, g1, g2, g3, h11, h12, h22, t1, t2, t3] = self.out else {
            return;
        };
        // See `bvn_cdf_derivs12` and `bvn_pdf`.
        let r = rho.clamp(-1.0 + 1e-15, 1.0 - 1e-15);
        let omr2 = 1.0 - r * r;
        let s = omr2.sqrt();
        let inv_s = 1.0 / s;
        let by = 2.0 * PI * omr2.sqrt();
        let [mut u, mut v, mut pdf_a, mut pdf_b, mut joint, mut most] = [[0.0; ROWS]; 6];
        for k in 0..n {
            let (a, b) = (a[k], b[k]);
            u[k] = (b - r * a) * inv_s;
            v[k] = (a - r * b) * inv_s;
            pdf_a[k] = -0.5 * a * a;
            pdf_b[k] = -0.5 * b * b;
            let d = a - r * b;
            most[k] = 0.5 * (d * d / omr2 + b * b);
            joint[k] = if most[k] > 700.0 { 0.0 } else { -most[k] };
        }
        let (mut cdf_u, mut cdf_v) = (u, v);
        for values in [&mut pdf_a, &mut pdf_b, &mut joint] {
            vmath::exp(&mut values[..n]);
        }
        norm_cdfs(&mut cdf_u[..n]);
        norm_cdfs(&mut cdf_v[..n]);

        // The derivatives of `r` in `athrho`.
        let own_omr2 = 1.0 - rho * rho;
        let dr_dt = q12 * own_omr2;
        let d2r_dt2 = -2.0 * rho * own_omr2;
        for k in 0..n {
            let (a, b, w) = (a[k], b[k], w[k]);
            let da = INV_SQRT_2PI * pdf_a[k] * cdf_u[k];
            let db = INV_SQRT_2PI * pdf_b[k] * cdf_v[k];
            let dr = if most[k] > 700.0 { 0.0 } else { joint[k] / by };
            let none = dr == 0.0;
            let dar = if none { 0.0 } else { -(v[k] * inv_s) * dr };
            let dbr = if none { 0.0 } else { -(u[k] * inv_s) * dr };
            let drr = if none {
                0.0
            } else {
                ((r + u[k] * v[k]) / omr2) * dr
            };
            let daa = if da == 0.0 { -r * dr } else { -a * da - r * dr };
            let dbb = if db == 0.0 { -r * dr } else { -b * db - r * dr };

            let inv_p = 1.0 / prob[k];
            let (la, lb, lr) = (da * inv_p, db * inv_p, dr * inv_p);
            let laa = daa * inv_p - la * la;
            let lbb = dbb * inv_p - lb * lb;
            let lab = dr * inv_p - la * lb;
            let lar = dar * inv_p - la * lr;
            let lbr = dbr * inv_p - lb * lr;
            let lrr = drr * inv_p - lr * lr;
            g1[k] = w * q1[k] * la;
            g2[k] = w * q2[k] * lb;
            g3[k] = w * lr * dr_dt;
            h11[k] = -w * laa;
            h12[k] = -w * q12 * lab;
            h22[k] = -w * lbb;
            t1[k] = -w * q1[k] * lar * dr_dt;
            t2[k] = -w * q2[k] * lbr * dr_dt;
            t3[k] = -w * (lrr * dr_dt * dr_dt + lr * d2r_dt2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_have_the_bits_of_single_rows() {
        let mut state = 11_u64;
        let mut next = || {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(11);
            (state >> 33) as f64 / 2f64.powi(31)
        };
        let athrhos = [
            0.0, 1e-9, 0.3, -0.7, 1.5, -1.62, 1.63, 3.0, -9.0, 14.0, -13.0, 17.5, -40.0,
        ];
        let (mut refused, mut taken) = (0, 0);
        for (case, athrho) in athrhos.into_iter().cycle().take(600).enumerate() {
            let at = BiprobitAt::new(athrho);
            let n = ROWS - case % 7;
            let (mut w, mut signs) = (vec![1.0; n], [vec![1.0; n], vec![1.0; n]]);
            let mut e = [[0.0; ROWS]; 2];
            for k in 0..n {
                if case % 2 == 1 {
                    w[k] = 3.0 * next();
                }
                for (signs, e) in signs.iter_mut().zip(&mut e) {
                    signs[k] = if next() > 0.4 { 1.0 } else { -1.0 };
                    e[k] = match (next() * 40.0) as usize {
                        0 => 0.0,
                        1 if case % 5 == 0 => 60.0 * next() - 30.0,
                        2 if case % 5 == 1 => 1e7 * (next() - 0.2),
                        3 if case % 5 == 2 => f64::INFINITY,
                        4 if case % 50 == 3 => f64::NAN,
                        5 => 1e-9 * next(),
                        _ => 5.0 * next() - 2.5,
                    };
                }
            }
            let q = [&signs[0][..], &signs[1][..]];
            let mut terms = [[0.0; ROWS]; TERMS];
            let good = at.rows(&w, q, [&e[0], &e[1]], &mut terms);
            let mut alone = [[0.0; ROWS]; 1];
            assert_eq!(good, at.rows(&w, q, [&e[0], &e[1]], &mut alone));
            for k in 0..n.min(good + 1) {
                let (q, e) = ([q[0][k], q[1][k]], [e[0][k], e[1][k]]);
                let what = format!("{athrho} {q:?} {e:?}");
                let Some(prob) = at.prob(q, e) else {
                    assert_eq!(k, good, "{what}");
                    refused += 1;
                    continue;
                };
                assert!(k < good, "{what}");
                taken += 1;
                // Where a result is not a number, its bits say nothing.
                let bits = |v: f64| if v.is_nan() { 0 } else { v.to_bits() };
                let own = bivariate_terms(w[k], q, e, at.rho, prob).numbers();
                let found = BivariateTerms::of(&terms, k).numbers();
                assert_eq!(found.map(bits), own.map(bits), "{what}");
                assert_eq!(bits(alone[0][k]), bits(own[0]), "{what}");
            }
        }
        assert!(refused > 20 && taken > 40_000, "{refused} {taken}");
    }
}
