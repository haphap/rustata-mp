//! Correlations within a panel whose inverse is known without computing one.
//!
//! The estimating equations of a population-averaged model need `R^-1` times the rows of every panel,
//! where `R` has as many rows as the panel. Taken as a matrix, that costs the square of the length of
//! the panel for each column, and the inverse itself its cube. If all pairs of observations have the
//! same correlation, or `rho^|s - t|`, one pass over the panel does the same.

/// Longest panel whose `R^-1` is computed as a matrix. That is as fast here, and it keeps the last
/// bits that such models always had.
pub(crate) const LONGEST_AS_MATRIX: usize = 48;

/// Correlation of the observations of a panel by their positions in it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum PanelCorrelation {
    Independent,
    /// The same for each pair.
    Exchangeable(f64),
    /// `rho^|s - t|`
    Ar1(f64),
}

impl PanelCorrelation {
    /// `R` for `m` observations, row by row.
    pub(crate) fn matrix(self, m: usize) -> Vec<f64> {
        let by_distance: Vec<f64> = match self {
            Self::Independent => (0..m).map(|d| f64::from(u8::from(d == 0))).collect(),
            Self::Exchangeable(alpha) => (0..m).map(|d| if d == 0 { 1.0 } else { alpha }).collect(),
            Self::Ar1(rho) => (0..m as i32).map(|d| rho.powi(d)).collect(),
        };
        let mut r = Vec::with_capacity(m * m);
        for a in 0..m {
            r.extend(by_distance[1..=a].iter().rev());
            r.extend(&by_distance[..m - a]);
        }
        r
    }

    /// Whether `R` for `m` observations is positive definite.
    pub(crate) fn is_positive_definite(self, m: usize) -> bool {
        // The smallest pivot that counts as positive, as in Stata.
        const LEAST: f64 = 1e-9;
        match self {
            Self::Independent => true,
            // What is left of the variance of an observation, given all the others
            Self::Exchangeable(alpha) => {
                let of_others = Self::of_mean(alpha, m.saturating_sub(1));
                let left = (1.0 - alpha) * (Self::of_mean(alpha, m) / of_others);
                m < 2 || (of_others > LEAST && left > LEAST)
            }
            // and given its neighbours.
            Self::Ar1(rho) => {
                let of_neighbours = if m == 2 { 1.0 } else { 1.0 + rho * rho };
                m < 2 || Self::news(rho) / of_neighbours > LEAST
            }
        }
    }

    /// Eigenvalue of an exchangeable `R` that belongs to the mean of `m` observations. The one of the
    /// deviations from the mean is `1 - alpha`.
    fn of_mean(alpha: f64, m: usize) -> f64 {
        1.0 + m.saturating_sub(1) as f64 * alpha
    }

    /// Variance of an observation, given the one before.
    fn news(rho: f64) -> f64 {
        (1.0 - rho) * (1.0 + rho)
    }

    /// Turns the rows `s` with `k` values each, one for each observation, into `L s`, where
    /// `L'L = R^-1`: the sum of the products of the rows of `L s` and `L z` is `s' R^-1 z`.
    ///
    /// Strong correlations take most of a value away, so that values which are alike have to be
    /// subtracted from each other first. Weak ones take little away, and there the same subtraction
    /// would lose the digits of a value beside a much larger one. Hence two forms of each `L`.
    pub(crate) fn whiten(self, s: &mut Vec<f64>, k: usize) {
        let m = s.len() / k;
        match self {
            Self::Independent => {}
            Self::Exchangeable(alpha) => {
                let mut mean = vec![0.0; k];
                for row in s.chunks_exact(k) {
                    mean.iter_mut().zip(row).for_each(|(mean, s)| *mean += s);
                }
                mean.iter_mut().for_each(|mean| *mean /= m as f64);
                let own = 1.0 / (1.0 - alpha).sqrt();
                // `L = own (I - part J / m)`, where `J` is all ones
                let of_mean = Self::of_mean(alpha, m);
                let part = (m as f64 * alpha / of_mean) / (1.0 + ((1.0 - alpha) / of_mean).sqrt());
                if part.abs() <= 0.5 {
                    for row in s.chunks_exact_mut(k) {
                        (row.iter_mut().zip(&mean))
                            .for_each(|(s, mean)| *s = (*s - part * mean) * own);
                    }
                    return;
                }
                for row in s.chunks_exact_mut(k) {
                    (row.iter_mut().zip(&mean)).for_each(|(s, mean)| *s = (*s - mean) * own);
                }
                // The mean gets a row of its own. With a correlation close to one, the deviations
                // count so much more that it would lose its digits in a sum with them.
                let of_mean = (m as f64 / of_mean).sqrt();
                s.extend(mean.iter().map(|mean| mean * of_mean));
            }
            Self::Ar1(rho) => {
                let scale = 1.0 / Self::news(rho).sqrt();
                // `now - rho * before`
                let whole = if rho.abs() > 0.5 {
                    1f64.copysign(rho)
                } else {
                    0.0
                };
                let rest = whole - rho;
                for t in (1..m).rev() {
                    let (before, row) = s[(t - 1) * k..][..2 * k].split_at_mut(k);
                    for (s, before) in row.iter_mut().zip(before) {
                        *s = ((*s - whole * *before) + rest * *before) * scale;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimation::ml_common::{invert_sym, matmul, sym_invsym_pivoted};

    const ALL: [PanelCorrelation; 8] = [
        PanelCorrelation::Independent,
        PanelCorrelation::Exchangeable(0.0),
        PanelCorrelation::Exchangeable(0.4),
        PanelCorrelation::Exchangeable(0.9999),
        PanelCorrelation::Exchangeable(-0.01),
        PanelCorrelation::Ar1(0.7),
        PanelCorrelation::Ar1(-0.95),
        PanelCorrelation::Ar1(0.9999),
    ];

    fn wave(i: usize, f: f64) -> f64 {
        (i as f64 * f).sin()
    }

    fn close(got: &[f64], want: &[f64], limit: f64, what: &str) {
        assert_eq!(got.len(), want.len());
        let size = want.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
        for (got, want) in got.iter().zip(want) {
            assert!((got - want).abs() <= limit * size, "{what}: {got} {want}");
        }
    }

    #[test]
    fn a_matrix_has_the_correlation_of_each_distance() {
        let ar1 = PanelCorrelation::Ar1(0.5).matrix(3);
        assert_eq!(ar1, [1.0, 0.5, 0.25, 0.5, 1.0, 0.5, 0.25, 0.5, 1.0]);
        let same = PanelCorrelation::Exchangeable(0.3).matrix(2);
        assert_eq!(same, [1.0, 0.3, 0.3, 1.0]);
        assert_eq!(PanelCorrelation::Independent.matrix(1), [1.0]);
        assert_eq!(PanelCorrelation::Ar1(0.5).matrix(0), [0.0; 0]);
    }

    /// `s' R^-1 z` for one column each
    fn product(corr: PanelCorrelation, s: &[f64], z: &[f64]) -> f64 {
        let (mut s, mut z) = (s.to_vec(), z.to_vec());
        corr.whiten(&mut s, 1);
        corr.whiten(&mut z, 1);
        s.iter().zip(&z).map(|(s, z)| s * z).sum()
    }

    #[test]
    fn one_pass_does_what_the_inverse_does() {
        for corr in ALL {
            for m in [1, 2, 3, 7, 60] {
                let what = format!("{corr:?}, {m} rows");
                let inverse = invert_sym(&corr.matrix(m), m).unwrap();
                let k = 3;
                let s: Vec<f64> = (0..m * k).map(|i| wave(i, 0.9) + 0.2).collect();
                let of_inverse = matmul(&inverse, &s, m, m, k);
                let mut whitened = s.clone();
                corr.whiten(&mut whitened, k);
                let squares = |a: &[f64], b: &[f64]| {
                    let mut out = [0.0; 9];
                    for (a, b) in a.chunks_exact(k).zip(b.chunks_exact(k)) {
                        (0..9).for_each(|at| out[at] += a[at / k] * b[at % k]);
                    }
                    out
                };
                let want = squares(&s, &of_inverse);
                close(&squares(&whitened, &whitened), &want, 1e-9, &what);
            }
        }
    }

    /// With correlations close to one, sums that are known keep their digits: those of a constant
    /// with itself, and with values that hardly differ.
    #[test]
    fn a_constant_column_keeps_its_digits() {
        for (m, left) in [(49_usize, 1e-8_f64), (1_000, 1e-4), (1_000, 1e-8)] {
            let near = |got: f64, want: f64| {
                assert!((got / want - 1.0).abs() < 1e-11, "{m} {left}: {got} {want}");
            };
            let ones = vec![1.0; m];
            // The deviations from 0.3 add up to zero.
            let deviation = |i: usize| left.sqrt() * (i as f64 - (m - 1) as f64 / 2.0) / m as f64;
            let z: Vec<f64> = (0..m).map(|i| 0.3 + deviation(i)).collect();

            let alpha = 1.0 - left;
            let same = PanelCorrelation::Exchangeable(alpha);
            let of_mean = m as f64 / (1.0 + (m - 1) as f64 * alpha);
            near(product(same, &ones, &ones), of_mean);
            near(product(same, &ones, &z), 0.3 * of_mean);

            let neighbours = PanelCorrelation::Ar1(alpha);
            // The first counts as it is, and `(1 - rho)^2 / (1 - rho^2)` of the others.
            let of_later = (1.0 - alpha) / (1.0 + alpha);
            near(
                product(neighbours, &ones, &ones),
                1.0 + (m - 1) as f64 * of_later,
            );
            let signs: Vec<f64> = (0..m).map(|i| [1.0, -1.0][i % 2]).collect();
            let opposite = PanelCorrelation::Ar1(-alpha);
            near(
                product(opposite, &signs, &signs),
                1.0 + (m - 1) as f64 * of_later,
            );
        }
    }

    /// Beside a value that is much larger, the others keep their digits as far as the correlation
    /// leaves them any weight.
    #[test]
    fn a_large_neighbour_leaves_the_digits_of_a_value() {
        for m in [49_usize, 200, 1_000] {
            for large in [1e6, 1e10, 1e12, 1e14, 1e16] {
                let mut z: Vec<f64> = (0..m).map(|i| wave(i, 0.7)).collect();
                (z[0], z[1]) = (large, 15.0);
                let mut second = vec![0.0; m];
                second[1] = 1.0;
                let sum: f64 = z.iter().sum();
                for size in [0.0, 1.0 / large, 100.0 / large, 1e-3, 0.02, 0.3, 0.6, 0.99] {
                    let mut all = vec![PanelCorrelation::Exchangeable(size)];
                    let not_below = -0.9 / (m - 1) as f64;
                    all.push(PanelCorrelation::Exchangeable((-size).max(not_below)));
                    all.extend([size, -size].map(PanelCorrelation::Ar1));
                    for corr in all {
                        let want = match corr {
                            PanelCorrelation::Exchangeable(alpha) => {
                                let of_sum = alpha / (1.0 + (m - 1) as f64 * alpha);
                                (z[1] - of_sum * sum) / (1.0 - alpha)
                            }
                            PanelCorrelation::Ar1(rho) => {
                                let own = (1.0 + rho * rho) * z[1];
                                (own - rho * (z[0] + z[2])) / ((1.0 - rho) * (1.0 + rho))
                            }
                            PanelCorrelation::Independent => z[1],
                        };
                        let got = product(corr, &second, &z);
                        assert!(
                            (got / want - 1.0).abs() < 1e-11,
                            "{corr:?}, {m} rows, {large:e}: {got} {want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn what_is_no_correlation_matrix_is_told() {
        use PanelCorrelation::{Ar1, Exchangeable, Independent};
        for corr in ALL {
            assert!(corr.is_positive_definite(60), "{corr:?}");
        }
        assert!(Independent.is_positive_definite(1_000));
        assert!(Exchangeable(-0.1).is_positive_definite(10));
        assert!(!Exchangeable(-0.1).is_positive_definite(11));
        for not in [
            Exchangeable(1.0),
            Exchangeable(f64::NAN),
            Ar1(1.0),
            Ar1(-1.0),
            Ar1(f64::NAN),
        ] {
            assert!(not.is_positive_definite(1), "{not:?}");
            assert!(!not.is_positive_definite(2), "{not:?}");
            assert!(!not.is_positive_definite(60), "{not:?}");
        }
    }

    /// Close to the limits, too, the formulas say what the pivots of the matrix say.
    #[test]
    fn the_limits_are_those_of_the_pivots() {
        use PanelCorrelation::{Ar1, Exchangeable};
        let mut told = [0, 0];
        for m in [2, 3, 5, 12, 49] {
            let lowest = -1.0 / (m - 1) as f64;
            for step in -20..=20 {
                // From 1e-11 to 1e-7
                let left = 10f64.powf(-9.0 + f64::from(step) / 10.0);
                for corr in [
                    Exchangeable(1.0 - left),
                    Exchangeable(lowest + left),
                    Ar1(1.0 - left),
                    Ar1(left - 1.0),
                ] {
                    let is_sound = sym_invsym_pivoted(&corr.matrix(m), m).1 == m;
                    // Rounding decides at the limit itself.
                    let nearly = [0.999, 1.001].map(|f| match corr {
                        Exchangeable(a) if a > 0.0 => Exchangeable(1.0 - left * f),
                        Exchangeable(_) => Exchangeable(lowest + left * f),
                        Ar1(r) => Ar1((1.0 - left * f).copysign(r)),
                        PanelCorrelation::Independent => corr,
                    });
                    if nearly.iter().all(|c| c.is_positive_definite(m) == is_sound) {
                        told[usize::from(is_sound)] += 1;
                    } else {
                        let sides = nearly.map(|c| c.is_positive_definite(m));
                        assert_eq!(sides, [false, true], "{corr:?}, {m} rows, {left:e} left");
                    }
                }
            }
        }
        assert!(told[0] > 200 && told[1] > 200, "{told:?}");
    }
}
