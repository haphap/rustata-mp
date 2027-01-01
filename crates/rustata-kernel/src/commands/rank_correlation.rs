//! The sums and the distribution behind `spearman`.
//!
//! A variable is put in order once. After that a row only needs the number of its level: the ranks
//! over the rows that a pair shares follow from the count of each level there. The sums take the rows
//! in the order of the data.

use statrs::distribution::{ContinuousCDF, Normal};
use statrs::function::beta::beta_reg;

use crate::commands::stats::UsedRows;
use crate::dataset::ColumnData;
use crate::parallel::for_each_task;

/// The rank correlation of two variables over the rows where both have a number.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct RankCorrelation {
    /// The number of these rows.
    pub(super) rows: usize,
    pub(super) rho: f64,
    pub(super) p: f64,
    pub(super) p_l: f64,
    pub(super) p_u: f64,
    pub(super) p_tdist: f64,
    pub(super) skewness: f64,
    pub(super) kurtosis: f64,
}

impl RankCorrelation {
    /// Nothing but a number of rows.
    fn missing(rows: usize) -> Self {
        let none = f64::NAN;
        Self {
            rows,
            rho: none,
            p: none,
            p_l: none,
            p_u: none,
            p_tdist: none,
            skewness: none,
            kurtosis: none,
        }
    }
}

/// The correlations of the columns 0 and 1, 0 and 2, …, 1 and 2, … over the `used` rows, and how
/// many of these rows have a number in each column.
pub(super) fn rank_correlations(
    threads: usize,
    columns: &[&ColumnData],
    used: &UsedRows,
) -> (Vec<RankCorrelation>, Vec<usize>) {
    let mut variables: Vec<Option<Variable>> = columns.iter().map(|_| None).collect();
    let tasks = columns.iter().zip(&mut variables).collect();
    for_each_task(threads, tasks, |(column, variable)| {
        *variable = Some(Variable::new(&used.values_or_nan(column)));
    });
    let variables: Vec<Variable> = variables.into_iter().flatten().collect();
    let later = |i: usize| variables[i + 1..].iter().map(move |y| (i, y));
    let pairs: Vec<(usize, &Variable)> = (0..variables.len()).flat_map(later).collect();
    let mut found = vec![RankCorrelation::missing(0); pairs.len()];
    let tasks = pairs.iter().zip(&mut found).collect();
    for_each_task(threads, tasks, |((i, y), found)| {
        *found = correlate(&variables[*i], y);
    });
    (found, variables.iter().map(|v| v.ranks.rows).collect())
}

/// The level of a row without a number.
const ABSENT: u32 = u32::MAX;

/// The place of the value of each row among the distinct values.
struct Variable {
    levels: Vec<u32>,
    n_levels: usize,
    /// The ranks if a partner has numbers on all rows of this variable.
    ranks: Ranks,
}

/// Ranks less their mean, with equal ranks for equal values.
struct Ranks {
    rows: usize,
    of_level: Vec<f64>,
    /// The sums of the second, third and fourth powers.
    powers: [f64; 3],
}

impl Variable {
    fn new(values: &[f64]) -> Self {
        let rows = values.iter().zip(0..);
        let mut sorted: Vec<(f64, u32)> = rows
            .filter(|(x, _)| !x.is_nan())
            .map(|(x, row)| (*x, row))
            .collect();
        sorted.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut levels = vec![ABSENT; values.len()];
        let mut n_levels = 0;
        for equal in sorted.chunk_by(|a, b| a.0 == b.0) {
            for (_, row) in equal {
                levels[*row as usize] = n_levels;
            }
            n_levels += 1;
        }
        let n_levels = n_levels as usize;
        let ranks = Ranks::new(n_levels, || levels.iter().filter(|&&a| a != ABSENT));
        Self {
            levels,
            n_levels,
            ranks,
        }
    }
}

impl Ranks {
    /// Of the rows with these `levels`.
    fn new<'a, I: Iterator<Item = &'a u32>>(n_levels: usize, levels: impl Fn() -> I) -> Self {
        let mut counts = vec![0_usize; n_levels];
        levels().for_each(|&level| counts[level as usize] += 1);
        let rows = counts.iter().sum::<usize>();
        let mean = 0.5 * (rows as f64 + 1.0);
        let mut before = 0;
        let mut centered = |count: usize| {
            let (first, last) = (before + 1, before + count);
            before = last;
            0.5 * (first as f64 + last as f64) - mean
        };
        let of_level: Vec<f64> = counts.into_iter().map(&mut centered).collect();
        let [mut squares, mut cubes, mut fourths] = [0.0; 3];
        for &level in levels() {
            let u = of_level[level as usize];
            squares += u * u;
            cubes += u * u * u;
            fourths += u.powi(4);
        }
        Self {
            rows,
            of_level,
            powers: [squares, cubes, fourths],
        }
    }
}

fn correlate(x: &Variable, y: &Variable) -> RankCorrelation {
    let shared = || {
        let rows = x.levels.iter().zip(&y.levels);
        rows.filter(|(a, b)| **a != ABSENT && **b != ABSENT)
    };
    let rows = shared().count();
    let (over_shared_x, over_shared_y);
    let ranks_x = if rows == x.ranks.rows {
        &x.ranks
    } else {
        over_shared_x = Ranks::new(x.n_levels, || shared().map(|(a, _)| a));
        &over_shared_x
    };
    let ranks_y = if rows == y.ranks.rows {
        &y.ranks
    } else {
        over_shared_y = Ranks::new(y.n_levels, || shared().map(|(_, b)| b));
        &over_shared_y
    };
    let mut products = 0.0;
    for (&a, &b) in shared() {
        products += ranks_x.of_level[a as usize] * ranks_y.of_level[b as usize];
    }
    distribution(rows, products, ranks_x.powers, ranks_y.powers)
}

/// The correlation of `n` centered ranks `u` and `v` with the sum `sxy` of their products, the exact
/// Pitman (1937) permutation skewness and kurtosis, and the Pearson Type II Beta p-value matching
/// Stata 19.5.
fn distribution(
    n: usize,
    sxy: f64,
    [s2_u, s3_u, s4_u]: [f64; 3],
    [s2_v, s3_v, s4_v]: [f64; 3],
) -> RankCorrelation {
    if n < 2 || s2_u <= 0.0 || s2_v <= 0.0 {
        return RankCorrelation::missing(n);
    }
    let nf = n as f64;
    let rho = (sxy / (s2_u * s2_v).sqrt()).clamp(-1.0, 1.0);
    let p_tdist = if n > 2 {
        let denom = (1.0 - rho * rho).max(0.0);
        if denom == 0.0 {
            0.0
        } else {
            let t = rho.abs() * ((nf - 2.0) / denom).sqrt();
            crate::estimation::result::two_sided_tail(t, Some(nf - 2.0))
        }
    } else {
        f64::NAN
    };

    // Exact Pitman permutation skewness & kurtosis of `r` under random pairing of `u` and `v`.
    let (skew, kurt) = if n >= 4 {
        let mu3 = (nf * s3_u * s3_v) / ((nf - 1.0) * (nf - 2.0)) / (s2_u * s2_v).powf(1.5);
        let skew = mu3 * (nf - 1.0).powf(1.5);
        let e4 = (s4_u * s4_v / nf
            + 3.0 * (s2_u * s2_u - s4_u) * (s2_v * s2_v - s4_v) / (nf * (nf - 1.0))
            + 4.0 * (s4_u * s4_v) / (nf * (nf - 1.0))
            + 6.0 * (2.0 * s4_u - s2_u * s2_u) * (2.0 * s4_v - s2_v * s2_v)
                / (nf * (nf - 1.0) * (nf - 2.0))
            + (3.0 * s2_u * s2_u - 6.0 * s4_u) * (3.0 * s2_v * s2_v - 6.0 * s4_v)
                / (nf * (nf - 1.0) * (nf - 2.0) * (nf - 3.0)))
            / (s2_u * s2_u * s2_v * s2_v);
        let kurt = e4 * (nf - 1.0).powi(2);
        (skew, kurt)
    } else {
        (0.0, f64::NAN)
    };

    // Pearson Type I (4-moment asymmetric Beta) p-value matching exact Pitman permutation
    // mean 0, variance 1/(n-1), skewness `skew`, and kurtosis `kurt` (reduces to symmetric
    // Pearson Type II Beta(a, a) when `skew == 0`).
    let normal_tails = || {
        let z = rho * (nf - 1.0).sqrt();
        let pl = Normal::standard().cdf(z);
        let pu = 1.0 - pl;
        ((2.0 * pl.min(pu)).min(1.0), pl, pu)
    };
    let b1 = skew * skew;
    let b2 = kurt;
    let denom = 6.0 + 3.0 * b1 - 2.0 * b2;
    let (p, p_l, p_u) =
        if skew.is_finite() && kurt.is_finite() && b2 > b1 + 1.0 + 1e-12 && denom > 1e-12 {
            let r = 6.0 * (b2 - b1 - 1.0) / denom;
            let rad = (b1 * (r + 2.0).powi(2) + 16.0 * (r + 1.0)).sqrt();
            let diff = r * (r + 2.0) * (-skew) / rad;
            let pa = 0.5 * (r + diff);
            let pb = 0.5 * (r - diff);
            if pa > 0.0 && pb > 0.0 && rad > 0.0 {
                let range = r * (r + 1.0).sqrt() / (pa * pb).sqrt();
                let z = rho * (nf - 1.0).sqrt();
                let x = (pa / r + z / range).clamp(0.0, 1.0);
                let pl = beta_reg(pa, pb, x);
                let pu = (1.0 - pl).clamp(0.0, 1.0);
                ((2.0 * pl.min(pu)).min(1.0), pl, pu)
            } else {
                normal_tails()
            }
        } else if (1.0 - rho * rho).abs() <= 1e-15 {
            normal_tails()
        } else {
            let half = 0.5 * p_tdist;
            let (pl, pu) = if rho >= 0.0 {
                (1.0 - half, half)
            } else {
                (half, 1.0 - half)
            };
            (p_tdist, pl, pu)
        };
    RankCorrelation {
        rows: n,
        rho,
        p,
        p_l,
        p_u,
        p_tdist,
        skewness: skew,
        kurtosis: kurt,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::RowSelection;
    use crate::dataset::PackedDouble;

    /// Without the shortcuts: the ranks of the shared rows, from their number of smaller values.
    fn plain_ranks(values: &[f64]) -> Vec<f64> {
        let rank = |x: &f64| {
            let smaller = values.iter().filter(|y| *y < x).count() as f64;
            let equal = values.iter().filter(|y| *y == x).count() as f64;
            0.5 * ((smaller + 1.0) + (smaller + equal))
        };
        values.iter().map(rank).collect()
    }

    #[test]
    fn sums_are_those_of_the_shared_rows() {
        let n = 300;
        let value = |row: usize, column: usize| match (row * 7 + column * 13) % 11 {
            // The last two columns have a number in every row.
            0 if column < 2 => f64::NAN,
            _ => ((row * (31 + column * 6)) % (17 + 90 * column)) as f64 - 8.0,
        };
        let values: Vec<Vec<f64>> = (0..4)
            .map(|column| (0..n).map(|row| value(row, column)).collect())
            .collect();
        let selected: Vec<bool> = (0..n).map(|row| row % 5 != 3).collect();
        let columns: Vec<ColumnData> = (values.iter())
            .map(|x| {
                ColumnData::Double(x.iter().map(|x| PackedDouble::from_f64_lossy(*x)).collect())
            })
            .collect();
        let columns: Vec<&ColumnData> = columns.iter().collect();
        let rows = RowSelection::Mask(selected.clone());
        let (found, counts) = rank_correlations(1, &columns, &UsedRows::new(rows, n));
        let mut found = found.iter();
        for a in 0..4 {
            let known = (0..n).filter(|&row| selected[row] && !values[a][row].is_nan());
            assert_eq!(counts[a], known.clone().count());
            for b in a + 1..4 {
                let shared: Vec<usize> = (known.clone())
                    .filter(|&row| !values[b][row].is_nan())
                    .collect();
                let ranks = |x: &[f64]| {
                    let x: Vec<f64> = shared.iter().map(|&row| x[row]).collect();
                    let mean = 0.5 * (x.len() as f64 + 1.0);
                    let u: Vec<f64> = plain_ranks(&x).iter().map(|rank| rank - mean).collect();
                    let sum = |power: i32| u.iter().map(|u| u.powi(power)).sum::<f64>();
                    let powers = [2, 3, 4].map(sum);
                    (u, powers)
                };
                let ((u, of_u), (v, of_v)) = (ranks(&values[a]), ranks(&values[b]));
                let products = u.iter().zip(&v).map(|(u, v)| u * v).sum();
                let plain = distribution(shared.len(), products, of_u, of_v);
                assert_eq!(found.next(), Some(&plain), "{a} {b}");
            }
        }
        assert!(found.next().is_none());
    }

    #[test]
    fn a_few_rows_of_many_have_the_numbers_of_these_rows_alone() {
        let n = 400;
        let cell = |row: usize, column: usize| match (row * 5 + column) % 9 {
            0 => f64::NAN,
            _ => ((row * (7 + column)) % 23) as f64,
        };
        let columns = |rows: &[usize]| -> Vec<ColumnData> {
            let column = |column| rows.iter().map(move |&row| cell(row, column));
            (0..3)
                .map(|j| ColumnData::Double(column(j).map(PackedDouble::from_f64_lossy).collect()))
                .collect()
        };
        let few: Vec<usize> = (0..n).filter(|row| row % 6 == 1).collect();
        let (all, alone) = (columns(&(0..n).collect::<Vec<_>>()), columns(&few));
        for complete in [false, true] {
            let found = |columns: &[ColumnData], rows: RowSelection, n: usize| {
                let columns: Vec<&ColumnData> = columns.iter().collect();
                let mut used = UsedRows::new(rows, n);
                for column in columns.iter().filter(|_| complete) {
                    used.unselect_missing(column);
                }
                rank_correlations(1, &columns, &used)
            };
            let picked = found(&all, RowSelection::Vec(few.clone()), n);
            assert_eq!(
                picked,
                found(&alone, RowSelection::All(few.len()), few.len())
            );
        }
    }

    #[test]
    fn too_few_rows_and_constant_ranks_have_no_correlation() {
        let one = Variable::new(&[f64::NAN, 2.0, 5.0]);
        let other = Variable::new(&[1.0, f64::NAN, 7.0]);
        let constant = Variable::new(&[3.0, 3.0, 3.0]);
        let found = correlate(&one, &other);
        assert!(found.rows == 1 && found.rho.is_nan() && found.p_tdist.is_nan());
        let found = correlate(&one, &constant);
        assert!(found.rows == 2 && found.rho.is_nan() && found.kurtosis.is_nan());
    }
}
