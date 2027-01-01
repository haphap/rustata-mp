//! Distributions of many comparisons of means at once, for Tukey's, Dunnett's, Duncan's and the
//! Student-Newman-Keuls method: probabilities and critical values.
//!
//! Each probability is a sum over 160 values of the standard deviation times 80 values of a normal
//! variable. Critical values are searched by halving an interval 60 times. Most of these halvings are
//! decided without the sum, from the values that are known already.

use std::collections::HashMap;
use std::f64::consts::SQRT_2;
use std::sync::{Mutex, PoisonError};

pub(crate) use rustata_mata::comparison_sums::Compared;
use rustata_mata::comparison_sums::{self as sums, LANES};

use crate::parallel::for_each_task;

/// Fewer probabilities than this are not worth the start of another thread.
const PROBABILITIES_PER_TASK: usize = 8;

/// Critical values that are remembered, by the method, the probability and the degrees of freedom.
/// The same ones are asked for again and again in loops.
static CRITICAL_VALUES: Mutex<Option<Remembered>> = Mutex::new(None);
type Remembered = HashMap<(Compared, u64, u64), f64>;
const REMEMBERED: usize = 4096;

/// The largest of several comparisons with a common estimate of the standard deviation.
pub(crate) struct LargestDifference {
    df: f64,
    threads: usize,
    /// Values of the estimate relative to the true standard deviation, and their weights.
    scales: Vec<[f64; LANES]>,
    weights: Vec<[f64; LANES]>,
    step: f64,
}

impl LargestDifference {
    pub(crate) fn new(df: f64, threads: usize) -> Self {
        let mut new = Self {
            df,
            threads,
            scales: vec![[1.0; LANES]],
            weights: vec![[0.0; LANES]],
            step: 1.0,
        };
        if !df.is_finite() || df > 1e6 {
            new.weights[0][0] = 1.0;
            return new;
        }
        const STEPS: usize = 160;
        let log_c = (1.0 - 0.5 * df) * 2.0_f64.ln() + 0.5 * df * df.ln() - ln_gamma(0.5 * df);
        let from = (1.0 - 7.0 / df.sqrt()).max(1e-7);
        let to = 1.0 + 7.0 / df.sqrt() + 3.0 / df.max(1.0);
        new.step = (to - from) / (STEPS as f64);
        new.scales = vec![[0.0; LANES]; STEPS / LANES];
        new.weights = new.scales.clone();
        let cells = new.scales.as_flattened_mut().iter_mut();
        for (i, (s, weight)) in cells.zip(new.weights.as_flattened_mut()).enumerate() {
            *s = from + (i as f64 + 0.5) * new.step;
            let log = log_c + (df - 1.0) * s.ln() - 0.5 * df * *s * *s;
            *weight = if log > -700.0 { log.exp() } else { 0.0 };
        }
        new
    }

    /// The probability that no comparison has a larger `t` statistic than `t`.
    pub(crate) fn probability(&self, compared: Compared, t: f64) -> f64 {
        let (at, is_empty) = match compared {
            Compared::Pairs(means) => (t * SQRT_2, means < 2),
            Compared::WithControl(means) => (t, means == 0),
        };
        if is_empty || at.is_nan() || at <= 0.0 {
            return 0.0;
        }
        let mut sum = 0.0;
        for (scales, weights) in self.scales.iter().zip(&self.weights) {
            let mut shares = scales.map(|s| at * s);
            sums::probabilities(compared, &mut shares);
            for (weight, share) in weights.iter().zip(&shares) {
                sum += weight * share;
            }
        }
        (sum * self.step).clamp(0.0, 1.0)
    }

    /// [`Self::probability`] of each pair, on several threads.
    pub(crate) fn probabilities(&self, asked: &[(Compared, f64)]) -> Vec<f64> {
        let mut found = vec![0.0; asked.len()];
        let tasks = asked.chunks(PROBABILITIES_PER_TASK);
        let tasks = tasks.zip(found.chunks_mut(PROBABILITIES_PER_TASK));
        for_each_task(self.threads, tasks.collect(), |(asked, found)| {
            for ((compared, t), found) in asked.iter().zip(found) {
                *found = self.probability(*compared, *t);
            }
        });
        found
    }

    /// The `t` statistic below which all comparisons are with each of the probabilities.
    pub(crate) fn critical_values(&self, asked: &[(Compared, f64)]) -> Vec<f64> {
        let mut found = vec![0.0; asked.len()];
        let tasks = asked.iter().zip(&mut found);
        for_each_task(
            self.threads,
            tasks.collect(),
            |((compared, level), found)| {
                *found = self.critical_value(*compared, *level);
            },
        );
        found
    }

    pub(crate) fn critical_value(&self, compared: Compared, level: f64) -> f64 {
        let key = (compared, level.to_bits(), self.df.to_bits());
        let known = || {
            CRITICAL_VALUES
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
        };
        if let Some(value) = known().as_ref().and_then(|known| known.get(&key)) {
            return *value;
        }
        let others = match compared {
            Compared::Pairs(means) => means.saturating_sub(1),
            Compared::WithControl(means) => means,
        };
        let value = Search {
            probability: |t| self.probability(compared, t),
            level,
            tolerance: tolerance(level, others),
            below: 0.0,
            above: f64::INFINITY,
        }
        .run();
        let mut known = known();
        let known = known.get_or_insert_default();
        if known.len() >= REMEMBERED {
            known.clear();
        }
        known.insert(key, value);
        value
    }
}

/// A share of `level` that is far larger than the rounding errors of a probability close to it.
///
/// A probability is a weighted mean of `p ^ others`, where `p` has an error of a few units of
/// 1e-16. So its relative error is a few times `others / p` such units, and `p` is around
/// `level ^ (1 / others)`. The sums add a few units of their own.
fn tolerance(level: f64, others: usize) -> f64 {
    let others = others.max(1) as f64;
    2e-14 * (50.0 + others) / level.powf(1.0 / others).max(1e-6)
}

/// The search for a critical value.
///
/// It gives the bits of 60 plain halvings, each of which asks whether the probability in the middle
/// is below `level`. The exact probability never falls with `t`, and rounding changes it by far less
/// than `tolerance`. So once the probability at some `t` is below `level` by more than `tolerance`, it
/// is below `level` at all smaller ones, and above in the same way. Only values so close to the
/// result that rounding decides are left.
struct Search<P> {
    probability: P,
    level: f64,
    tolerance: f64,
    /// Up to here all probabilities are below `level`.
    below: f64,
    /// From here on none is.
    above: f64,
}

impl<P: Fn(f64) -> f64> Search<P> {
    fn run(mut self) -> f64 {
        let (mut lo, mut hi) = (0.0_f64, 40.0_f64);
        while self.is_below(hi) && hi < 1e4 {
            hi *= 2.0;
        }
        self.approach(hi);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if self.is_below(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }

    /// Whether the probability at `t` is below `level`.
    fn is_below(&mut self, t: f64) -> bool {
        if t <= self.below {
            true
        } else if t >= self.above {
            false
        } else {
            self.look_at(t) < self.level
        }
    }

    /// The probability at `t`, which may bring the two bounds closer to each other.
    fn look_at(&mut self, t: f64) -> f64 {
        let p = (self.probability)(t);
        if p < self.level * (1.0 - self.tolerance) {
            self.below = self.below.max(t);
        } else if p > self.level * (1.0 + self.tolerance) {
            self.above = self.above.min(t);
        }
        p
    }

    /// Brings the two bounds close to the result, which is below `hi`. What is found here saves
    /// time, but decides nothing.
    fn approach(&mut self, hi: f64) {
        // On this scale the distribution of a largest value is nearly a straight line.
        let height = |p: f64| -(-p.ln()).ln();
        let goal = height(self.level);
        let mut last: Option<(f64, f64)> = None;
        let mut t = 3.0_f64.min(0.5 * hi);
        for _ in 0..40 {
            let p = self.look_at(t);
            let gap = height(p) - goal;
            let slope = last.map(|(at, gap_there)| (gap - gap_there) / (t - at));
            if let Some(slope) = slope.filter(|_| (p / self.level - 1.0).abs() < 1e-8) {
                // One more step ends at the result up to rounding. The bounds go beside it, where
                // the distance from `level` is twice the tolerance.
                let end = t - gap / slope;
                let mut aside = 2.0 * self.tolerance / (slope * -self.level.ln());
                for _ in 0..3 {
                    if self.below < end - aside {
                        self.look_at(end - aside);
                    }
                    if self.above > end + aside {
                        self.look_at(end + aside);
                    }
                    aside *= 4.0;
                    if self.below > 0.0 && self.above - self.below < aside {
                        break;
                    }
                }
                return;
            }
            last = Some((t, gap)).filter(|_| gap.is_finite());
            let next = slope.map_or(if gap < 0.0 { t * 1.3 } else { t / 1.3 }, |s| t - gap / s);
            let top = self.above.min(hi);
            t = if next > self.below && next < top {
                next
            } else {
                0.5 * (self.below + top)
            };
        }
    }
}

fn ln_gamma(x: f64) -> f64 {
    // Lanczos approximation (g = 7, n = 9), accurate to ~1e-15 for x > 0.
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = x - 1.0;
    let mut acc = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        acc += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + acc.ln()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimation::heavy_math::norm_cdf;

    /// The sums, one term after the other.
    fn plain_probability(compared: Compared, t: f64, df: f64) -> f64 {
        if t <= 0.0 {
            return 0.0;
        }
        let inner = |at: f64| -> f64 {
            let h = 16.0 / 80.0;
            let mut sum = 0.0;
            for i in 0..80 {
                let z = -8.0 + (f64::from(i) + 0.5) * h;
                let density = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
                sum += density
                    * match compared {
                        Compared::Pairs(means) => {
                            let p = (norm_cdf(z + at) - norm_cdf(z)).max(0.0);
                            p.powi(means as i32 - 1)
                        }
                        Compared::WithControl(means) => {
                            let root = 0.5_f64.sqrt();
                            let above = norm_cdf((at + root * z) / root);
                            let p = (above - norm_cdf((-at + root * z) / root)).max(0.0);
                            (0..means).fold(1.0, |product, _| product * p)
                        }
                    };
            }
            match compared {
                Compared::Pairs(means) => means as f64 * sum * h,
                Compared::WithControl(_) => sum * h,
            }
        };
        let at = match compared {
            Compared::Pairs(_) => t * SQRT_2,
            Compared::WithControl(_) => t,
        };
        if df > 1e6 {
            return inner(at).clamp(0.0, 1.0);
        }
        let log_c = (1.0 - 0.5 * df) * 2.0_f64.ln() + 0.5 * df * df.ln() - ln_gamma(0.5 * df);
        let from = (1.0 - 7.0 / df.sqrt()).max(1e-7);
        let h = (1.0 + 7.0 / df.sqrt() + 3.0 / df.max(1.0) - from) / 160.0;
        let mut sum = 0.0;
        for i in 0..160 {
            let s = from + (f64::from(i) + 0.5) * h;
            let log = log_c + (df - 1.0) * s.ln() - 0.5 * df * s * s;
            if log > -700.0 {
                sum += log.exp() * inner(at * s);
            }
        }
        (sum * h).clamp(0.0, 1.0)
    }

    /// 60 halvings, each with its probability.
    fn plain_search(probability: impl Fn(f64) -> f64, level: f64) -> f64 {
        let (mut lo, mut hi) = (0.0_f64, 40.0_f64);
        while probability(hi) < level && hi < 1e4 {
            hi *= 2.0;
        }
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if probability(mid) < level {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }

    const MANY: [Compared; 9] = [
        Compared::Pairs(2),
        Compared::Pairs(3),
        Compared::Pairs(4),
        Compared::Pairs(10),
        Compared::Pairs(50),
        Compared::Pairs(700),
        Compared::WithControl(1),
        Compared::WithControl(3),
        Compared::WithControl(60),
    ];

    struct Numbers(u64);

    impl Numbers {
        /// From 0 up to 1.
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005);
            self.0 = self.0.wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 11) as f64 / (1_u64 << 53) as f64
        }
    }

    #[test]
    fn normal_shares_have_the_bits_of_the_function_for_one_value() {
        let mut numbers = Numbers(1);
        for round in 0..20_000 {
            let width = [1.0, 9.0, 60.0, 1e-9][round % 4];
            let middle = [0.0, 5.0, 6.0, -5.7, 38.5, -38.5, 0.66][round % 7];
            let mut z = [0.0; LANES];
            z.fill_with(|| middle + width * (numbers.next() - 0.5));
            if round % 50 == 0 {
                z[..4].copy_from_slice(&[f64::INFINITY, -f64::INFINITY, 0.0, 1e300]);
            }
            let expected = z.map(|z| norm_cdf(z).to_bits());
            let mut shares = z;
            sums::normal_shares(&mut shares);
            assert_eq!(shares.map(f64::to_bits), expected, "{z:?}");
        }
    }

    #[test]
    fn probabilities_have_the_bits_of_plain_sums() {
        let mut numbers = Numbers(2);
        for df in [
            1.0,
            2.0,
            3.0,
            7.5,
            24.0,
            196.0,
            99_950.0,
            1e6,
            2e6,
            f64::INFINITY,
        ] {
            let all = LargestDifference::new(df, 1);
            for compared in MANY {
                let mut limits = vec![0.0, -1.0, 1e-300, 1e-9, 60.0, 1e300, f64::MAX];
                limits.extend((0..6).map(|_| 8.0 * numbers.next()));
                for t in limits {
                    let (new, plain) = (
                        all.probability(compared, t),
                        plain_probability(compared, t, df),
                    );
                    assert_eq!(new.to_bits(), plain.to_bits(), "{compared:?} {t} df {df}");
                }
            }
        }
        let all = LargestDifference::new(5.0, 1);
        assert_eq!(all.probability(Compared::Pairs(3), f64::NAN), 0.0);
        assert_eq!(all.probability(Compared::Pairs(1), 2.0), 0.0);
        assert_eq!(all.probability(Compared::WithControl(0), 2.0), 0.0);
    }

    fn search(probability: impl Fn(f64) -> f64, level: f64, others: usize) -> f64 {
        Search {
            probability,
            level,
            tolerance: tolerance(level, others),
            below: 0.0,
            above: f64::INFINITY,
        }
        .run()
    }

    #[test]
    fn critical_values_have_the_bits_of_plain_halvings() {
        for df in [1.0, 2.0, 5.0, 46.0, 950.0, 2e6] {
            let all = LargestDifference::new(df, 2);
            let levels = [0.95, 0.9, 0.9999, 0.1];
            let asked: Vec<_> = MANY
                .into_iter()
                .flat_map(|c| levels.map(|l| (c, l)))
                .collect();
            let found = all.critical_values(&asked);
            for ((compared, level), found) in asked.into_iter().zip(found) {
                let plain = plain_search(|t| all.probability(compared, t), level);
                let what = format!("{compared:?} level {level} df {df}");
                assert_eq!(found.to_bits(), plain.to_bits(), "{what}");
                let again = all.critical_value(compared, level);
                assert_eq!(again.to_bits(), plain.to_bits(), "{what}, remembered");
            }
        }
        // Duncan's method, where the probability becomes very small.
        let all = LargestDifference::new(30.0, 1);
        for (means, level) in [(4, 0.95_f64), (40, 0.95), (40, 0.1), (400, 0.5)] {
            let level = level.powi(means as i32 - 1);
            let compared = Compared::Pairs(means);
            let plain = plain_search(|t| all.probability(compared, t), level);
            let found = all.critical_value(compared, level);
            assert_eq!(found.to_bits(), plain.to_bits(), "{means} means, {level}");
        }
    }

    /// Probabilities with errors of a third of the tolerance, of many shapes.
    #[test]
    fn the_search_takes_every_decision_as_plain_halvings_do() {
        let mut numbers = Numbers(3);
        for round in 0..4_000 {
            let others = 1 + (numbers.next() * 60.0) as usize;
            let level = [0.95, 0.9, 0.99, 0.5, 0.9999, 1e-30][round % 6];
            let size = [0.3, 1.0, 5.0, 40.0, 3e3, 1e6][round / 6 % 6] * (0.5 + numbers.next());
            let steepness = 0.2 + 5.0 * numbers.next();
            let error = tolerance(level, others) / 3.0;
            let seed = numbers.0;
            let probability = |t: f64| {
                let p = match round % 5 {
                    0 => 1.0 - (-(t / size).powf(steepness)).exp(),
                    1 => (t / size).atan() / std::f64::consts::FRAC_PI_2,
                    2 => f64::from(u8::from(t > size)),
                    3 => level * (0.5 + 0.5 * (t / size).min(1.0)),
                    _ => (-(size / t.max(1e-300)).powf(steepness)).exp(),
                };
                let mut noise = Numbers(seed ^ t.to_bits());
                noise.next();
                p * (1.0 + error * (2.0 * noise.next() - 1.0))
            };
            let (plain, found) = (
                plain_search(probability, level),
                search(probability, level, others),
            );
            assert_eq!(found.to_bits(), plain.to_bits(), "round {round}");
        }
    }

    /// The tolerance has to be far larger than what rounding does to a probability. Neighbouring
    /// limits show how much that is: the exact probabilities lie on a straight line there. The line
    /// is steep with many means, so it is taken off first.
    #[test]
    fn rounding_errors_are_far_below_the_tolerance() {
        for df in [1.0, 3.0, 40.0, 5e4, 2e6] {
            let all = LargestDifference::new(df, 1);
            for compared in MANY {
                let others = match compared {
                    Compared::Pairs(means) => means - 1,
                    Compared::WithControl(means) => means,
                };
                for share in [0.95_f64, 0.1, 0.9, 0.5] {
                    let level = match share {
                        0.95 | 0.1 => share,
                        _ => share.powi(others as i32),
                    };
                    let t = all.critical_value(compared, level);
                    let share_of_level = |t: f64| all.probability(compared, t) / level;
                    let aside = 1e-6;
                    let slope = (share_of_level(t * (1.0 + aside))
                        - share_of_level(t * (1.0 - aside)))
                        / (2.0 * aside);
                    let (mut least, mut most) = (f64::INFINITY, f64::NEG_INFINITY);
                    for i in 0..40 {
                        let near = f64::from_bits(t.to_bits() + i);
                        let off_the_line = share_of_level(near) - 1.0 - slope * (near / t - 1.0);
                        least = least.min(off_the_line);
                        most = most.max(off_the_line);
                    }
                    let (error, limit) = (most - least, tolerance(level, others) / 40.0);
                    assert!(error < limit, "{compared:?} {level} df {df}: {error:e}");
                }
            }
        }
    }
}
