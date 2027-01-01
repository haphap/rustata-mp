//! The standard normal distribution for the rows of a block, and the likelihood of normal outcomes
//! that are known, bounded on one side or between two bounds.
//!
//! Every number has the bits of the functions for one number in `heavy_math`: the same operations in
//! the same order. The branches are computed side by side and each row takes the result of its own.
//! Rows at the limits of the formulas get the function for one number.

use std::f64::consts::FRAC_1_SQRT_2;

use faer::traits::pulp::{Arch, Simd, WithSimd};
use rustata_mata::vmath;

use crate::estimation::count_rows::Column;
use crate::estimation::heavy_math::{
    INV_SQRT_2PI, LN_SQRT_2PI, MILLS_FROM, SQRT_PI_2, erf_small_parts, erfcx_far, erfcx_mid,
    inv_mills, inv_mills_deriv, ln_norm_interval,
};
use crate::estimation::row_blocks::ROWS;
use crate::estimation::row_lls::{self, BinaryRows, Link};

/// Replaces up to [`ROWS`] numbers by their [`norm_cdf`](crate::estimation::heavy_math::norm_cdf).
pub(crate) fn norm_cdfs(z: &mut [f64]) {
    Arch::new().dispatch(NormCdfs(z));
}

struct NormCdfs<'a>(&'a mut [f64]);

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for NormCdfs<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let n = self.0.len();
        // `Phi(z)` near zero, and Mills' ratio of `|z|` elsewhere; the density at `z` as a product of
        // two exponentials, the second one 1 except far from zero.
        let [mut ratio, mut density, mut rest] = [[0.0; ROWS]; 3];
        let mut split = false;
        let z = &mut self.0[..n];
        for k in 0..n {
            let a = z[k].abs();
            let x = a * FRAC_1_SQRT_2;
            let near = a <= MILLS_FROM;
            let (small, small_by) = erf_small_parts(z[k] * FRAC_1_SQRT_2);
            let (mid, mid_by) = erfcx_mid(x);
            let quotient = if near { small } else { mid } / if near { small_by } else { mid_by };
            let far = erfcx_far(x);
            let quotient = if x > 4.0 { far } else { quotient };
            ratio[k] = if near {
                0.5 * (1.0 + quotient)
            } else {
                SQRT_PI_2 * quotient
            };
            let in_two = a > 6.0;
            let head = (a * 16.0).trunc() * (1.0 / 16.0);
            density[k] = if in_two {
                -0.5 * head * head
            } else {
                -0.5 * a * a
            };
            rest[k] = if in_two {
                -0.5 * (a - head) * (a + head)
            } else {
                0.0
            };
            split |= in_two;
        }
        vmath::exp(&mut density[..n]);
        if split {
            vmath::exp(&mut rest[..n]);
            for k in 0..n {
                density[k] *= rest[k];
            }
        }
        for k in 0..n {
            let at = z[k];
            let tail = density[k] * INV_SQRT_2PI * ratio[k];
            let cdf = if at > 0.0 { 1.0 - tail } else { tail };
            let cdf = if at.abs() <= MILLS_FROM {
                ratio[k]
            } else {
                cdf
            };
            let cdf = if at > 38.5 { 1.0 } else { cdf };
            let cdf = if at < -38.5 { 0.0 } else { cdf };
            z[k] = if at.is_nan() { f64::NAN } else { cdf };
        }
    }
}

/// `ln Phi(z)` of up to [`ROWS`] numbers, and `phi(z) / Phi(z)` with its derivative if there is
/// space for them.
pub(crate) fn mills(z: &[f64], out: &mut [Column]) {
    for start in (0..z.len()).step_by(row_lls::ROWS) {
        let z = &z[start..z.len().min(start + row_lls::ROWS)];
        let own = start..start + z.len();
        BinaryRows::with(|buffers| {
            buffers.z[..z.len()].copy_from_slice(z);
            Arch::new().dispatch(LnCdfs {
                buffers,
                n: z.len(),
                derivs: out.len() > 1,
            });
            out[0][own.clone()].copy_from_slice(&buffers.ll[..z.len()]);
            if let [_, lam, slope] = out {
                lam[own.clone()].copy_from_slice(&buffers.d1[..z.len()]);
                slope[own].copy_from_slice(&buffers.d2[..z.len()]);
                for (k, &z) in z.iter().enumerate() {
                    // From here on `inv_mills` has another formula for the density.
                    if z > 6.0 {
                        lam[start + k] = inv_mills(z);
                        slope[start + k] = inv_mills_deriv(z);
                    }
                }
            }
        });
    }
}

struct LnCdfs<'a> {
    buffers: &'a mut BinaryRows,
    n: usize,
    derivs: bool,
}

impl WithSimd for LnCdfs<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        if self.derivs {
            self.buffers.compute::<S, true>(simd, Link::Probit, self.n);
        } else {
            self.buffers.compute::<S, false>(simd, Link::Probit, self.n);
        }
    }
}

/// Tail-safe `ln(Phi(b) - Phi(a))` and `(r1, r2, r3, r4)`, the moments
/// `(b^k phi(b) - a^k phi(a)) / (Phi(b) - Phi(a))`, for finite `a < b`.
pub(crate) fn interval_moments(a: f64, b: f64) -> (f64, f64, f64, f64, f64) {
    let ln_p = ln_norm_interval(a, b);
    if !ln_p.is_finite() {
        return (f64::NEG_INFINITY, 0.0, 0.0, 0.0, 0.0);
    }
    // phi(z) / P = exp(-LN_SQRT_2PI - 0.5*z^2 - ln_p)
    let fb = (-LN_SQRT_2PI - 0.5 * b * b - ln_p).exp();
    let fa = (-LN_SQRT_2PI - 0.5 * a * a - ln_p).exp();
    let [r1, r2, r3, r4] = moments(a, b, fa, fb);
    (ln_p, r1, r2, r3, r4)
}

#[inline(always)]
fn moments(a: f64, b: f64, fa: f64, fb: f64) -> [f64; 4] {
    [
        fb - fa,
        b * fb - a * fa,
        b * b * fb - a * a * fa,
        b * b * b * fb - a * a * a * fa,
    ]
}

/// [`interval_moments`] of up to [`ROWS`] intervals: the logarithm, and the moments if there is space
/// for them.
fn intervals(a: &[f64], b: &[f64], out: &mut [Column]) {
    let n = a.len();
    let b = &b[..n];
    let usual = |k: usize| a[k] < b[k] && a[k] > f64::NEG_INFINITY && b[k] < f64::INFINITY;
    // Intervals around zero need `Phi` at both ends, those on one side of it `ln Phi` at the
    // ends turned below zero: first all that are nearer to zero, then the others.
    let (mut around, mut beside) = ([0; ROWS], [0; ROWS]);
    let (mut arounds, mut besides) = (0, 0);
    for k in 0..n {
        let is_beside = a[k] > 0.0 || b[k] < 0.0;
        around[arounds] = k;
        beside[besides] = k;
        arounds += usize::from(!is_beside);
        besides += usize::from(is_beside);
    }
    let (around, beside) = (&around[..arounds], &beside[..besides]);

    if !around.is_empty() {
        let [mut low, mut high] = [[0.0; ROWS]; 2];
        for (j, &k) in around.iter().enumerate() {
            (low[j], high[j]) = (a[k], b[k]);
        }
        norm_cdfs(&mut low[..arounds]);
        norm_cdfs(&mut high[..arounds]);
        for (low, high) in low[..arounds].iter_mut().zip(&high) {
            *low = (high - *low).max(0.0);
        }
        // The logarithm of 0 is negative infinity.
        vmath::ln(&mut low[..arounds]);
        for (ln_p, &k) in low.iter().zip(around) {
            out[0][k] = *ln_p;
        }
    }
    if !beside.is_empty() {
        let [mut near, mut far] = [[0.0; ROWS]; 2];
        for (j, &k) in beside.iter().enumerate() {
            (near[j], far[j]) = if a[k] > 0.0 {
                (-a[k], -b[k])
            } else {
                (b[k], a[k])
            };
        }
        let [mut ln_near, mut ln_far, mut rest] = [[0.0; ROWS]; 3];
        mills(&near[..besides], std::slice::from_mut(&mut ln_near));
        mills(&far[..besides], std::slice::from_mut(&mut ln_far));
        for j in 0..besides {
            rest[j] = ln_far[j] - ln_near[j];
        }
        vmath::exp(&mut rest[..besides]);
        rest[..besides].iter_mut().for_each(|v| *v = -*v);
        vmath::ln_1p(&mut rest[..besides]);
        for (j, &k) in beside.iter().enumerate() {
            out[0][k] = if ln_far[j] - ln_near[j] >= 0.0 {
                f64::NEG_INFINITY
            } else {
                ln_near[j] + rest[j]
            };
        }
    }
    let one = |k: usize| !(usual(k) && out[0][k].is_finite());
    let mut alone = [false; ROWS];
    (0..n).for_each(|k| alone[k] = one(k));

    if let [ln_p, r1, r2, r3, r4] = out {
        let [mut fa, mut fb] = [[0.0; ROWS]; 2];
        for k in 0..n {
            fb[k] = -LN_SQRT_2PI - 0.5 * b[k] * b[k] - ln_p[k];
            fa[k] = -LN_SQRT_2PI - 0.5 * a[k] * a[k] - ln_p[k];
        }
        vmath::exp(&mut fb[..n]);
        vmath::exp(&mut fa[..n]);
        for k in 0..n {
            [r1[k], r2[k], r3[k], r4[k]] = moments(a[k], b[k], fa[k], fb[k]);
        }
    }
    for k in (0..n).filter(|&k| alone[k]) {
        let (ln_p, r1, r2, r3, r4) = interval_moments(a[k], b[k]);
        let row = [ln_p, r1, r2, r3, r4];
        out.iter_mut().zip(row).for_each(|(out, v)| out[k] = v);
    }
}

/// What is known about a normal outcome.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Known {
    Nothing,
    Point(f64),
    /// It is at most this.
    Left(f64),
    /// It is at least this.
    Right(f64),
    Interval(f64, f64),
}

/// The means and standard deviations of the outcomes of a block.
pub(crate) struct Normals {
    pub(crate) mu: Column,
    /// The logarithm of the standard deviation.
    pub(crate) ln_s: Column,
    /// 1 divided by the standard deviation.
    pub(crate) inv_s: Column,
}

impl Normals {
    /// The log likelihood of what is `known` about each outcome, and if there is space for them its
    /// derivatives by the mean and by the logarithm of the standard deviation, then the second ones,
    /// times -1, by the mean, by both and by that logarithm.
    pub(crate) fn rows(&self, known: &[Known], out: &mut [Column]) {
        let Self { mu, ln_s, inv_s } = self;
        // The rows with one bound, and the sign of `z` in the mean; those with two.
        let (mut ones, mut twos) = ([0; ROWS], [0; ROWS]);
        let (mut one, mut two) = (0, 0);
        let [mut z, mut sign, mut a, mut b] = [[0.0; ROWS]; 4];
        for (k, known) in known.iter().enumerate() {
            match *known {
                Known::Nothing => out.iter_mut().for_each(|out| out[k] = 0.0),
                Known::Point(y) => {
                    let row = point(y, mu[k], ln_s[k], inv_s[k]);
                    out.iter_mut().zip(row).for_each(|(out, v)| out[k] = v);
                }
                Known::Left(u) => {
                    z[one] = (u - mu[k]) * inv_s[k];
                    sign[one] = -1.0;
                    ones[one] = k;
                    one += 1;
                }
                Known::Right(l) => {
                    z[one] = (mu[k] - l) * inv_s[k];
                    sign[one] = 1.0;
                    ones[one] = k;
                    one += 1;
                }
                Known::Interval(l, u) => {
                    a[two] = (l - mu[k]) * inv_s[k];
                    b[two] = (u - mu[k]) * inv_s[k];
                    twos[two] = k;
                    two += 1;
                }
            }
        }
        let mut parts = [[0.0; ROWS]; 5];
        let derivs = out.len() > 1;
        if one > 0 {
            mills(&z[..one], &mut parts[..if derivs { 3 } else { 1 }]);
            for (j, &k) in ones[..one].iter().enumerate() {
                out[0][k] = parts[0][j];
                if let [_, d_mu, d_ls, nh_mm, nh_ms, nh_ss] = &mut *out {
                    let (z, lam, d, inv_s) = (z[j], parts[1][j], -parts[2][j], inv_s[k]);
                    let above = sign[j] > 0.0;
                    let by_both = (d * z - lam) * inv_s;
                    d_mu[k] = if above { lam } else { -lam } * inv_s;
                    d_ls[k] = -lam * z;
                    nh_mm[k] = d * (inv_s * inv_s);
                    nh_ms[k] = if above { -by_both } else { by_both };
                    nh_ss[k] = d * z * z - lam * z;
                }
            }
        }
        if two > 0 {
            intervals(
                &a[..two],
                &b[..two],
                &mut parts[..if derivs { 5 } else { 1 }],
            );
            for (j, &k) in twos[..two].iter().enumerate() {
                out[0][k] = parts[0][j];
                if let [_, d_mu, d_ls, nh_mm, nh_ms, nh_ss] = &mut *out {
                    let [_, r1, r2, r3, r4] = parts.each_ref().map(|part| part[j]);
                    let inv_s = inv_s[k];
                    d_mu[k] = -r1 * inv_s;
                    d_ls[k] = -r2;
                    nh_mm[k] = (r2 + r1 * r1) * (inv_s * inv_s);
                    nh_ms[k] = (r3 + r1 * r2 - r1) * inv_s;
                    nh_ss[k] = r4 + r2 * r2 - r2;
                }
            }
        }
    }
}

/// The numbers of [`Normals::rows`] for the outcome `y`.
#[inline(always)]
pub(crate) fn point(y: f64, mu: f64, ln_s: f64, inv_s: f64) -> [f64; 6] {
    let z = (y - mu) * inv_s;
    [
        -LN_SQRT_2PI - ln_s - 0.5 * z * z,
        z * inv_s,
        z * z - 1.0,
        inv_s * inv_s,
        2.0 * z * inv_s,
        2.0 * z * z,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimation::heavy_math::{ln_norm_cdf, norm_cdf};

    /// Numbers of all sizes, and those where a formula ends.
    fn numbers(n: usize, seed: u64) -> Vec<f64> {
        const ENDS: [f64; 16] = [
            0.0,
            -0.0,
            MILLS_FROM,
            1.5,
            6.0,
            20.0,
            37.5,
            38.5,
            5.656_854_249_492_381,
            1e-300,
            1e200,
            1e6,
            8.3,
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
        ];
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(11);
            state >> 33
        };
        (0..n)
            .map(|_| {
                let sign = if next() % 2 == 0 { 1.0 } else { -1.0 };
                let end = ENDS[next() as usize % ENDS.len()];
                let unit = next() as f64 / 2f64.powi(31);
                sign * match next() % 12 {
                    0 => end,
                    1 => f64::from_bits(end.to_bits() ^ 1),
                    2 => 60.0 * unit,
                    3 => 1e-6 * unit,
                    4 => 9.0 * unit,
                    _ => 4.0 * unit,
                }
            })
            .collect()
    }

    /// Where a result is not a number, its bits say nothing.
    fn bits(v: f64) -> u64 {
        if v.is_nan() { 0 } else { v.to_bits() }
    }

    #[test]
    fn blocks_have_the_bits_of_the_functions_for_one_number() {
        for (part, z) in numbers(60_000, 5).chunks(251).enumerate() {
            let mut cdfs = z.to_vec();
            norm_cdfs(&mut cdfs);
            let mut parts = [[0.0; ROWS]; 3];
            mills(z, &mut parts);
            let mut alone = [[0.0; ROWS]; 1];
            mills(z, &mut alone);
            for (k, &z) in z.iter().enumerate() {
                assert_eq!(bits(cdfs[k]), bits(norm_cdf(z)), "{part} cdf {z}");
                let own = [ln_norm_cdf(z), inv_mills(z), inv_mills_deriv(z)];
                let found = parts.each_ref().map(|part| bits(part[k]));
                assert_eq!(found, own.map(bits), "{part} mills {z}");
                assert_eq!(bits(alone[0][k]), bits(own[0]), "{part} alone {z}");
            }
        }
    }

    #[test]
    fn intervals_have_the_bits_of_single_ones() {
        let (starts, widths) = (numbers(40_000, 77), numbers(40_000, 78));
        for (a, widths) in starts.chunks(ROWS).zip(widths.chunks(ROWS)) {
            // Now and then an interval ends before it starts.
            let b: Vec<f64> = a
                .iter()
                .zip(widths)
                .map(|(a, w)| if w.abs() > 5.0 { *w } else { a + w.abs() })
                .collect();
            let mut parts = [[0.0; ROWS]; 5];
            intervals(a, &b, &mut parts);
            let mut alone = [[0.0; ROWS]; 1];
            intervals(a, &b, &mut alone);
            for (k, (&a, &b)) in a.iter().zip(&b).enumerate() {
                let (ln_p, r1, r2, r3, r4) = interval_moments(a, b);
                let found = parts.each_ref().map(|part| bits(part[k]));
                assert_eq!(found, [ln_p, r1, r2, r3, r4].map(bits), "{a} {b}");
                assert_eq!(bits(alone[0][k]), bits(ln_p), "{a} {b}");
            }
        }
    }

    /// [`Normals::rows`] for one outcome.
    fn one(known: Known, mu: f64, ln_s: f64, inv_s: f64) -> [f64; 6] {
        let inv_s2 = inv_s * inv_s;
        match known {
            Known::Nothing => [0.0; 6],
            Known::Point(y) => {
                let z = (y - mu) * inv_s;
                let ll = -LN_SQRT_2PI - ln_s - 0.5 * z * z;
                let firsts = [ll, z * inv_s, z * z - 1.0];
                let [ll, d_mu, d_ls] = firsts;
                [ll, d_mu, d_ls, inv_s2, 2.0 * z * inv_s, 2.0 * z * z]
            }
            Known::Left(u) => {
                let z = (u - mu) * inv_s;
                let (ll, lam, d) = (ln_norm_cdf(z), inv_mills(z), -inv_mills_deriv(z));
                let (by_mu, by_both) = (-lam * inv_s, (d * z - lam) * inv_s);
                let last = d * z * z - lam * z;
                [ll, by_mu, -lam * z, d * inv_s2, by_both, last]
            }
            Known::Right(l) => {
                let z = (mu - l) * inv_s;
                let (ll, lam, d) = (ln_norm_cdf(z), inv_mills(z), -inv_mills_deriv(z));
                let (by_mu, by_both) = (lam * inv_s, -(d * z - lam) * inv_s);
                let last = d * z * z - lam * z;
                [ll, by_mu, -lam * z, d * inv_s2, by_both, last]
            }
            Known::Interval(l, u) => {
                let (a, b) = ((l - mu) * inv_s, (u - mu) * inv_s);
                let (ll, r1, r2, r3, r4) = interval_moments(a, b);
                let by_both = (r3 + r1 * r2 - r1) * inv_s;
                let last = r4 + r2 * r2 - r2;
                [ll, -r1 * inv_s, -r2, (r2 + r1 * r1) * inv_s2, by_both, last]
            }
        }
    }

    #[test]
    fn normal_outcomes_have_the_bits_of_single_ones() {
        let (ends, mus) = (numbers(30_000, 3), numbers(30_000, 4));
        for (part, (ends, mus)) in ends.chunks(253).zip(mus.chunks(253)).enumerate() {
            let known: Vec<Known> = (0..ends.len())
                .map(|k| match (k * 7 + part) % 5 {
                    0 => Known::Nothing,
                    1 => Known::Point(ends[k]),
                    2 => Known::Left(ends[k]),
                    3 => Known::Right(ends[k]),
                    _ => Known::Interval(ends[k], ends[k] + 1.0),
                })
                .collect();
            let mut normals = Normals {
                mu: [0.0; ROWS],
                ln_s: [0.0; ROWS],
                inv_s: [0.0; ROWS],
            };
            normals.mu[..mus.len()].copy_from_slice(mus);
            for k in 0..mus.len() {
                normals.ln_s[k] = (k % 9) as f64 / 3.0 - 1.0;
                normals.inv_s[k] = 1.0 / normals.ln_s[k].exp();
            }
            let mut out = [[0.0; ROWS]; 6];
            normals.rows(&known, &mut out);
            let mut alone = [[0.0; ROWS]; 1];
            normals.rows(&known, &mut alone);
            for (k, &known) in known.iter().enumerate() {
                let own = one(known, mus[k], normals.ln_s[k], normals.inv_s[k]);
                let found = out.each_ref().map(|out| bits(out[k]));
                assert_eq!(found, own.map(bits), "{known:?} {}", mus[k]);
                assert_eq!(bits(alone[0][k]), bits(own[0]), "{known:?} {}", mus[k]);
            }
        }
    }
}
