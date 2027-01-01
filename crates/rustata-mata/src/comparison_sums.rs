//! The sums over a normal variable in the distributions of many comparisons of means: the range of
//! several means (Tukey), and the largest of several differences from one control (Dunnett).
//!
//! Each sum has the same terms in the same order as a plain loop over the points, so it has the same
//! bits. [`LANES`] sums run side by side.

use std::f64::consts::{FRAC_1_SQRT_2, PI};
use std::sync::OnceLock;

use faer::traits::pulp::{Arch, NullaryFnOnce};

use crate::vmath;

/// How many sums are computed side by side.
pub const LANES: usize = 8;
/// Points between two looks at whether the rest of a sum can still change it.
const ROWS: usize = 8;
const POINTS: usize = 80;
/// The points are the middles of equal steps from `-END` to `END`.
const END: f64 = 8.0;
const STEP: f64 = (END + END) / POINTS as f64;

type Lanes = [f64; LANES];
type Block = [Lanes; ROWS];

/// Which comparisons have to stay within a limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Compared {
    /// All pairs of this many means.
    Pairs(usize),
    /// This many means with one control; all groups have the same size.
    WithControl(usize),
}

struct Points {
    z: [f64; POINTS],
    density: [f64; POINTS],
    below: [f64; POINTS],
}

fn points() -> &'static Points {
    static POINTS_OF_ALL: OnceLock<Points> = OnceLock::new();
    POINTS_OF_ALL.get_or_init(|| {
        let z: [f64; POINTS] = std::array::from_fn(|i| -END + (i as f64 + 0.5) * STEP);
        let mut below = z;
        let (values, rest) = below.as_chunks_mut::<LANES>();
        assert!(rest.is_empty(), "every point has its share");
        values.iter_mut().for_each(normal_shares);
        let density = z.map(|z| (-0.5 * z * z).exp() / (2.0 * PI).sqrt());
        Points { z, density, below }
    })
}

/// Replaces each limit by the probability that known standard errors give it: a limit of the range
/// of the means in standard errors of a mean, or of the largest difference from the control in
/// standard errors of a difference.
#[inline(never)]
pub fn probabilities(compared: Compared, limits: &mut Lanes) {
    let points = points();
    match compared {
        Compared::Pairs(means) => {
            let others = means as u32 - 1;
            *limits = Arch::new().dispatch(Range {
                points,
                limits,
                others,
            });
            *limits = limits.map(|sum| means as f64 * sum * STEP);
        }
        Compared::WithControl(pairs) => {
            *limits = Arch::new().dispatch(Largest {
                points,
                limits,
                pairs,
            });
            *limits = limits.map(|sum| sum * STEP);
        }
    }
}

struct Range<'a> {
    points: &'a Points,
    limits: &'a Lanes,
    others: u32,
}

impl NullaryFnOnce for Range<'_> {
    type Output = Lanes;

    #[inline(always)]
    fn call(self) -> Lanes {
        let points = self.points;
        sums_over_points(
            points,
            self.limits,
            #[inline(always)]
            |first, at| {
                let mut p = [[0.0; LANES]; ROWS];
                for (p, z) in p.iter_mut().zip(&points.z[first..]) {
                    *p = at.map(|at| z + at);
                }
                normal(&mut p);
                for (p, below) in p.iter_mut().zip(&points.below[first..]) {
                    *p = p.map(|p| (p - below).max(0.0));
                }
                p
            },
            #[inline(always)]
            |p| by_squares(p, self.others),
        )
    }
}

struct Largest<'a> {
    points: &'a Points,
    limits: &'a Lanes,
    pairs: usize,
}

impl NullaryFnOnce for Largest<'_> {
    type Output = Lanes;

    #[inline(always)]
    fn call(self) -> Lanes {
        let points = self.points;
        let share = 0.5_f64.sqrt();
        sums_over_points(
            points,
            self.limits,
            #[inline(always)]
            |first, at| {
                let (mut p, mut below) = ([[0.0; LANES]; ROWS], [[0.0; LANES]; ROWS]);
                for ((p, below), z) in p.iter_mut().zip(&mut below).zip(&points.z[first..]) {
                    *p = at.map(|at| (at + share * z) / share);
                    *below = at.map(|at| (-at + share * z) / share);
                }
                normal(&mut p);
                normal(&mut below);
                for (p, below) in p.as_flattened_mut().iter_mut().zip(below.as_flattened()) {
                    *p = (*p - below).max(0.0);
                }
                p
            },
            #[inline(always)]
            |p| one_by_one(p, self.pairs),
        )
    }
}

/// The sums of `density * power(within)` over the points.
#[inline(always)]
fn sums_over_points(
    points: &Points,
    at: &Lanes,
    within: impl Fn(usize, &Lanes) -> Block,
    power: impl Fn(Lanes) -> Lanes,
) -> Lanes {
    let mut sums = [0.0; LANES];
    for first in (0..POINTS).step_by(ROWS) {
        let within = within(first, at);
        for (within, density) in within.iter().zip(&points.density[first..]) {
            let powers = power(*within);
            for (sum, power) in sums.iter_mut().zip(&powers) {
                *sum += density * power;
            }
        }
        // Above zero the terms only become smaller: the density falls, and so does the probability
        // to be within the limit, which has an error below 1e-15. A term below half of the last
        // digit of a sum leaves it as it is, and so do all after it.
        let last = first + ROWS - 1;
        if points.z[last] > 0.0 {
            let most = power(within[ROWS - 1].map(|p| p + 1e-15));
            let mut terms = sums.iter().zip(&most);
            if terms.all(|(sum, most)| points.density[last] * most < sum * f64::EPSILON / 8.0) {
                break;
            }
        }
    }
    sums
}

/// `p ^ n` in the way of [`f64::powi`].
#[inline(always)]
fn by_squares(mut p: Lanes, mut n: u32) -> Lanes {
    let mut power = [1.0; LANES];
    loop {
        if n & 1 == 1 {
            for (power, p) in power.iter_mut().zip(&p) {
                *power *= p;
            }
        }
        n >>= 1;
        if n == 0 {
            return power;
        }
        p = p.map(|p| p * p);
    }
}

/// `p ^ n` as the product `p * p * p * ...` from the left.
#[inline(always)]
fn one_by_one(p: Lanes, n: usize) -> Lanes {
    let mut power = [1.0; LANES];
    for _ in 0..n {
        for (power, p) in power.iter_mut().zip(&p) {
            *power *= p;
        }
    }
    power
}

/// Replaces each value by the share of the standard normal distribution below it. The formulas are
/// those of Cody (1969), and each value gets the bits that the kernel's function for one value gives.
#[inline(always)]
fn normal(z: &mut Block) {
    /// Up to here the error function is used, and its complement beyond.
    const NEAR: f64 = 0.662_912_6;
    /// Beyond this, the square in the exponent is split into an exact part and a small rest.
    const SPLIT: f64 = 6.0;
    /// Beyond this, the result is 0 or 1.
    const END: f64 = 38.5;
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    const SQRT_PI_2: f64 = 1.253_314_137_315_500_3;

    let (mut exact, mut rest) = ([[0.0; LANES]; ROWS], [[0.0; LANES]; ROWS]);
    let mut is_split = false;
    for ((z, exact), rest) in z.iter().zip(&mut exact).zip(&mut rest) {
        for e in 0..LANES {
            let a = z[e].abs();
            let sixteenths = (a * 16.0).trunc() * (1.0 / 16.0);
            let (whole, split) = (-0.5 * a * a, -0.5 * sixteenths * sixteenths);
            let small = -0.5 * (a - sixteenths) * (a + sixteenths);
            let (far, is_known) = (a > SPLIT, a > END);
            exact[e] = if is_known {
                0.0
            } else if far {
                split
            } else {
                whole
            };
            rest[e] = if far && !is_known { small } else { 0.0 };
            is_split |= far;
        }
    }
    vmath::exp(exact.as_flattened_mut());
    if is_split {
        vmath::exp(rest.as_flattened_mut());
    } else {
        rest = [[1.0; LANES]; ROWS];
    }
    for ((z, exact), rest) in z.iter_mut().zip(&exact).zip(&rest) {
        let a = z.map(f64::abs);
        let x = a.map(|a| a * FRAC_1_SQRT_2);
        let any = |is: fn(f64) -> bool, of: &Lanes| of.iter().fold(false, |any, v| any | is(*v));
        let mut ratio = [0.0; LANES];
        if any(|x| x <= 4.0, &x) {
            ratio = complement_to_4(&x);
        }
        if any(|x| x > 4.0, &x) {
            let beyond = complement_from_4(&x);
            for e in 0..LANES {
                ratio[e] = if x[e] <= 4.0 { ratio[e] } else { beyond[e] };
            }
        }
        let mut near = [0.0; LANES];
        if any(|a| a <= NEAR, &a) {
            near = error_function(&z.map(|z| z * FRAC_1_SQRT_2));
        }
        for e in 0..LANES {
            let density = exact[e] * rest[e] * INV_SQRT_2PI;
            let tail = density * (SQRT_PI_2 * ratio[e]);
            let tail = if a[e] > END { 0.0 } else { tail };
            let beyond = if z[e] > 0.0 { 1.0 - tail } else { tail };
            z[e] = if a[e] <= NEAR {
                0.5 * (1.0 + near[e])
            } else {
                beyond
            };
        }
    }
}

/// `erf(x)` up to 0.46875.
#[inline(always)]
fn error_function(x: &Lanes) -> Lanes {
    const P: [f64; 5] = [
        3.161_123_743_870_565_6,
        1.138_641_541_510_501_6e2,
        3.774_852_376_853_02e2,
        3.209_377_589_138_469_5e3,
        1.857_777_061_846_031_5e-1,
    ];
    const Q: [f64; 4] = [
        2.360_129_095_234_412e1,
        2.440_246_379_344_441_7e2,
        1.282_616_526_077_372_3e3,
        2.844_236_833_439_171e3,
    ];
    std::array::from_fn(
        #[inline(always)]
        |e| {
            let y = x[e] * x[e];
            let (mut num, mut den) = (y * P[4], y);
            for i in 0..3 {
                num = (num + P[i]) * y;
                den = (den + Q[i]) * y;
            }
            x[e] * (num + P[3]) / (den + Q[3])
        },
    )
}

/// `exp(x^2) erfc(x)` from 0.46875 to 4.
#[inline(always)]
fn complement_to_4(x: &Lanes) -> Lanes {
    const P: [f64; 9] = [
        5.641_884_969_886_701e-1,
        8.883_149_794_388_376,
        6.611_919_063_714_163e1,
        2.986_351_381_974_001e2,
        8.819_522_212_417_69e2,
        1.712_047_612_634_070_6e3,
        2.051_078_377_826_071_5e3,
        1.230_339_354_797_997_2e3,
        2.153_115_354_744_038_5e-8,
    ];
    const Q: [f64; 8] = [
        1.574_492_611_070_983_5e1,
        1.176_939_508_913_125e2,
        5.371_811_018_620_099e2,
        1.621_389_574_566_690_2e3,
        3.290_799_235_733_459_6e3,
        4.362_619_090_143_247e3,
        3.439_367_674_143_721_6e3,
        1.230_339_354_803_749_4e3,
    ];
    std::array::from_fn(
        #[inline(always)]
        |e| {
            let (mut num, mut den) = (x[e] * P[8], x[e]);
            for i in 0..7 {
                num = (num + P[i]) * x[e];
                den = (den + Q[i]) * x[e];
            }
            (num + P[7]) / (den + Q[7])
        },
    )
}

/// `exp(x^2) erfc(x)` beyond 4.
#[inline(always)]
fn complement_from_4(x: &Lanes) -> Lanes {
    const INV_SQRT_PI: f64 = 0.564_189_583_547_756_3;
    const P: [f64; 6] = [
        3.053_266_349_612_323_4e-1,
        3.603_448_999_498_044_4e-1,
        1.257_817_261_112_292_5e-1,
        1.608_378_514_874_228e-2,
        6.587_491_615_298_378e-4,
        1.631_538_713_730_209_8e-2,
    ];
    const Q: [f64; 5] = [
        2.568_520_192_289_822,
        1.872_952_849_923_460_5,
        5.279_051_029_514_284e-1,
        6.051_834_131_244_132e-2,
        2.335_204_976_268_691_8e-3,
    ];
    std::array::from_fn(
        #[inline(always)]
        |e| {
            let y = 1.0 / (x[e] * x[e]);
            let (mut num, mut den) = (y * P[5], y);
            for i in 0..4 {
                num = (num + P[i]) * y;
                den = (den + Q[i]) * y;
            }
            let part = y * (num + P[4]) / (den + Q[4]);
            (INV_SQRT_PI - part) / x[e]
        },
    )
}

/// Replaces each value by the share of the standard normal distribution below it.
pub fn normal_shares(values: &mut Lanes) {
    let mut block = [*values; ROWS];
    normal(&mut block);
    *values = block[0];
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn powers_have_the_bits_of_powi() {
        for n in (0..70).chain([255, 256, 999, 5_000]) {
            let p: Lanes = std::array::from_fn(|e| 1.0 - (e as f64 + 0.3) / 9.0 / f64::from(n + 1));
            let powers = by_squares(p, n);
            for (p, power) in p.iter().zip(powers) {
                assert_eq!(p.powi(n as i32).to_bits(), power.to_bits(), "{p}^{n}");
            }
        }
    }
}
