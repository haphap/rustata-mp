//! Columns without their group means, as the fixed-effects estimators need them.
//!
//! `x` becomes `(x - mean of its group) + mean of x`, minus the mean of that. Every mean is a sum of
//! distances from the first value and a second sum that corrects it: numbers that lie close together
//! have exact distances, so the means are good for `x + 1e8`, too, and a group of equal numbers gets
//! exactly that number.
//!
//! A sum over rows has to wait for the row before. Up to [`LANES`] columns go through the rows side by
//! side and wait together. Each has the sums of its own in the order of the rows, so it gets the same
//! bits as alone.

use faer::traits::pulp::{Arch, Simd, WithSimd};

/// The columns that are transformed at once.
pub const LANES: usize = 8;
/// Rows of a block: as many columns of that length fit the first-level cache.
const ROWS: usize = 128;

/// The groups of the rows, and their weights.
#[derive(Debug, Clone, Copy)]
pub struct Groups<'a> {
    /// The group of each row, counted from 0.
    pub of_row: &'a [usize],
    /// The first row of each group.
    pub first_row: &'a [usize],
    /// The weights of the rows, if there are any.
    pub weights: Option<&'a [f64]>,
    /// The sum of the weights in each group, or its number of rows.
    pub weight_of_group: &'a [f64],
    /// The sum of all weights, or the number of rows.
    pub weight: f64,
}

/// A transformed column.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Within {
    pub group_means: Vec<f64>,
    pub mean: f64,
    /// The values without the means of their groups, around zero.
    pub values: Vec<f64>,
    /// The mean of `(x - mean of its group) + mean of x` that is not in `values` any more.
    pub centre: f64,
}

/// A column as the distances from the means of its groups.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Distances {
    pub group_means: Vec<f64>,
    /// `(x - first of the group) - (mean of the group - first of the group)`, so exactly zero in a
    /// group of equal numbers.
    pub values: Vec<f64>,
}

impl Groups<'_> {
    /// The distances of the `columns`, at most [`LANES`], from their group means. The sum of all
    /// weights is not used.
    #[must_use]
    pub fn distances(&self, columns: &[&[f64]]) -> Vec<Distances> {
        assert!(columns.iter().all(|x| x.len() == self.of_row.len()));
        match columns.len() {
            0 => Vec::new(),
            1 => self.distances_side_by_side::<1>(columns),
            2 => self.distances_side_by_side::<2>(columns),
            3 | 4 => self.distances_side_by_side::<4>(columns),
            _ => self.distances_side_by_side::<LANES>(columns),
        }
    }

    #[inline(never)]
    fn distances_side_by_side<const K: usize>(&self, columns: &[&[f64]]) -> Vec<Distances> {
        Arch::new().dispatch(DistancesOnly(SideBySide::<K>::new(self, columns)))
    }

    /// Transforms the `columns`, at most [`LANES`]. There has to be a row.
    #[must_use]
    pub fn within(&self, columns: &[&[f64]]) -> Vec<Within> {
        assert!(columns.iter().all(|x| x.len() == self.of_row.len()));
        match columns.len() {
            0 => Vec::new(),
            1 => self.side_by_side::<1>(columns),
            2 => self.side_by_side::<2>(columns),
            3 | 4 => self.side_by_side::<4>(columns),
            _ => self.side_by_side::<LANES>(columns),
        }
    }

    #[inline(never)]
    fn side_by_side<const K: usize>(&self, columns: &[&[f64]]) -> Vec<Within> {
        Arch::new().dispatch(SideBySide::<K>::new(self, columns))
    }
}

struct SideBySide<'a, const K: usize> {
    groups: Groups<'a>,
    columns: [&'a [f64]; K],
    used: usize,
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl<const K: usize> WithSimd for SideBySide<'_, K> {
    type Output = Vec<Within>;

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) -> Self::Output {
        match self.groups.weights {
            Some(weights) => self.transform(|row| weights[row]),
            None => self.transform(|_| 1.0),
        }
    }
}

struct DistancesOnly<'a, const K: usize>(SideBySide<'a, K>);

impl<const K: usize> WithSimd for DistancesOnly<'_, K> {
    type Output = Vec<Distances>;

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) -> Self::Output {
        match self.0.groups.weights {
            Some(weights) => self.0.distances(|row| weights[row]),
            None => self.0.distances(|_| 1.0),
        }
    }
}

impl<'a, const K: usize> SideBySide<'a, K> {
    fn new(groups: &Groups<'a>, columns: &[&'a [f64]]) -> Self {
        Self {
            groups: *groups,
            // The lanes without a column repeat the last one.
            columns: std::array::from_fn(|k| columns[k.min(columns.len() - 1)]),
            used: columns.len(),
        }
    }

    #[inline(always)]
    fn distances(self, weight: impl Fn(usize) -> f64 + Copy) -> Vec<Distances> {
        let Self {
            groups,
            columns,
            used,
        } = self;
        let of_row = groups.of_row;
        let divided = |mut sums: Vec<[f64; K]>| {
            for (sum, w) in sums.iter_mut().zip(groups.weight_of_group) {
                sum.iter_mut().for_each(|sum| *sum /= w);
            }
            sums
        };
        let rows = groups.first_row.iter();
        let first_of: Vec<[f64; K]> = rows
            .map(|&row| std::array::from_fn(|k| columns[k][row]))
            .collect();

        let mut sums_of = vec![[0.0; K]; first_of.len()];
        for_each_row(&columns, |i, x: &[f64; K]| {
            let (w, g) = (weight(i), of_row[i]);
            let (first, sums) = (&first_of[g], &mut sums_of[g]);
            for k in 0..K {
                sums[k] += w * (x[k] - first[k]);
            }
        });
        let mut distance_of = divided(sums_of);
        let mut rest_of = vec![[0.0; K]; first_of.len()];
        for_each_row(&columns, |i, x: &[f64; K]| {
            let (w, g) = (weight(i), of_row[i]);
            let (first, distance, sums) = (&first_of[g], &distance_of[g], &mut rest_of[g]);
            for k in 0..K {
                sums[k] += w * ((x[k] - first[k]) - distance[k]);
            }
        });
        for (distance, rest) in distance_of.iter_mut().zip(divided(rest_of)) {
            for k in 0..K {
                distance[k] += rest[k];
            }
        }

        let mut values: [Vec<f64>; K] =
            std::array::from_fn(|k| vec![0.0; if k < used { of_row.len() } else { 0 }]);
        let mut block = [[0.0; K]; ROWS];
        for from in (0..of_row.len()).step_by(ROWS) {
            let block = &mut block[..ROWS.min(of_row.len() - from)];
            gather(&columns, from, block);
            for (x, &g) in block.iter_mut().zip(&of_row[from..]) {
                let (first, distance) = (&first_of[g], &distance_of[g]);
                for k in 0..K {
                    x[k] = (x[k] - first[k]) - distance[k];
                }
            }
            for (k, values) in values.iter_mut().enumerate().take(used) {
                for (value, x) in values[from..].iter_mut().zip(&*block) {
                    *value = x[k];
                }
            }
        }
        let columns = values.into_iter().enumerate().take(used);
        let columns = columns.map(|(k, values)| {
            let means = first_of.iter().zip(&distance_of);
            Distances {
                group_means: means
                    .map(|(first, distance)| first[k] + distance[k])
                    .collect(),
                values,
            }
        });
        columns.collect()
    }

    #[inline(always)]
    fn transform(self, weight: impl Fn(usize) -> f64 + Copy) -> Vec<Within> {
        let Self {
            groups,
            columns,
            used,
        } = self;
        let row = |row: usize| -> [f64; K] { std::array::from_fn(|k| columns[k][row]) };
        let (of_row, first) = (groups.of_row, row(0));
        let divide = |sums: &mut [[f64; K]]| {
            for (sum, w) in sums.iter_mut().zip(groups.weight_of_group) {
                sum.iter_mut().for_each(|sum| *sum /= w);
            }
        };

        let first_of: Vec<[f64; K]> = groups.first_row.iter().map(|&i| row(i)).collect();
        let mut distance_of = vec![[0.0; K]; first_of.len()];
        let mut distance = [0.0; K];
        for_each_row(&columns, |i, x: &[f64; K]| {
            let (w, g) = (weight(i), of_row[i]);
            let (group, sums) = (&first_of[g], &mut distance_of[g]);
            for k in 0..K {
                sums[k] += w * (x[k] - group[k]);
                distance[k] += w * (x[k] - first[k]);
            }
        });
        divide(&mut distance_of);
        distance.iter_mut().for_each(|sum| *sum /= groups.weight);

        let mut rest_of = vec![[0.0; K]; first_of.len()];
        let mut rest = [0.0; K];
        for_each_row(&columns, |i, x: &[f64; K]| {
            let (w, g) = (weight(i), of_row[i]);
            let (group, distance_of, sums) = (&first_of[g], &distance_of[g], &mut rest_of[g]);
            for k in 0..K {
                sums[k] += w * ((x[k] - group[k]) - distance_of[k]);
                rest[k] += w * ((x[k] - first[k]) - distance[k]);
            }
        });
        divide(&mut rest_of);
        let mut mean_of = distance_of;
        for ((mean, rest), first) in mean_of.iter_mut().zip(&rest_of).zip(&first_of) {
            for k in 0..K {
                mean[k] = first[k] + (mean[k] + rest[k]);
            }
        }
        let mean: [f64; K] =
            std::array::from_fn(|k| first[k] + (distance[k] + rest[k] / groups.weight));

        // The same two sums for the mean of the new values.
        let start: [f64; K] = std::array::from_fn(|k| (first[k] - mean_of[of_row[0]][k]) + mean[k]);
        let mut distance = [0.0; K];
        let mut values: [Vec<f64>; K] =
            std::array::from_fn(|k| vec![0.0; if k < used { of_row.len() } else { 0 }]);
        let mut block = [[0.0; K]; ROWS];
        for from in (0..of_row.len()).step_by(ROWS) {
            let block = &mut block[..ROWS.min(of_row.len() - from)];
            gather(&columns, from, block);
            for (i, x) in (from..).zip(block.iter_mut()) {
                let (w, mean_of) = (weight(i), &mean_of[of_row[i]]);
                for k in 0..K {
                    x[k] = (x[k] - mean_of[k]) + mean[k];
                    distance[k] += w * (x[k] - start[k]);
                }
            }
            for (k, values) in values.iter_mut().enumerate().take(used) {
                for (value, x) in values[from..].iter_mut().zip(&*block) {
                    *value = x[k];
                }
            }
        }
        distance.iter_mut().for_each(|sum| *sum /= groups.weight);
        let mut rest = [0.0; K];
        let new: [&[f64]; K] = std::array::from_fn(|k| values[k.min(used - 1)].as_slice());
        for_each_row(&new, |i, x: &[f64; K]| {
            let w = weight(i);
            for k in 0..K {
                rest[k] += w * ((x[k] - start[k]) - distance[k]);
            }
        });

        let columns = values.into_iter().enumerate().take(used);
        let columns = columns.map(|(k, mut values)| {
            let centre = start[k] + (distance[k] + rest[k] / groups.weight);
            let (start, shift) = (start[k], centre - start[k]);
            values.iter_mut().for_each(|x| *x = (*x - start) - shift);
            Within {
                group_means: mean_of.iter().map(|means| means[k]).collect(),
                mean: mean[k],
                values,
                centre,
            }
        });
        columns.collect()
    }
}

/// Copies the rows from `from` on into `block`.
#[inline(always)]
fn gather<const K: usize>(columns: &[&[f64]; K], from: usize, block: &mut [[f64; K]]) {
    let columns: [&[f64]; K] = std::array::from_fn(|k| &columns[k][from..][..block.len()]);
    for (i, x) in block.iter_mut().enumerate() {
        for (x, column) in x.iter_mut().zip(&columns) {
            *x = column[i];
        }
    }
}

#[inline(always)]
fn for_each_row<const K: usize>(columns: &[&[f64]; K], mut f: impl FnMut(usize, &[f64; K])) {
    let n = columns[0].len();
    let mut block = [[0.0; K]; ROWS];
    for from in (0..n).step_by(ROWS) {
        let block = &mut block[..ROWS.min(n - from)];
        gather(columns, from, block);
        for (i, x) in (from..).zip(&*block) {
            f(i, x);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One column after the other with a pass for every sum.
    fn plain(groups: &Groups<'_>, x: &[f64]) -> Within {
        let n = x.len();
        let w = |i: usize| groups.weights.map_or(1.0, |w| w[i]);
        let mean = |x: &[f64]| {
            let first = (0..n).map(|i| w(i) * (x[i] - x[0])).sum::<f64>() / groups.weight;
            let rest = (0..n).map(|i| w(i) * ((x[i] - x[0]) - first)).sum::<f64>();
            x[0] + (first + rest / groups.weight)
        };
        let group_means: Vec<f64> = (0..groups.first_row.len())
            .map(|g| {
                let first = x[groups.first_row[g]];
                let rows = || (0..n).filter(|&i| groups.of_row[i] == g);
                let weight = groups.weight_of_group[g];
                let mut sum = 0.0;
                rows().for_each(|i| sum += w(i) * (x[i] - first));
                let distance = sum / weight;
                let mut sum = 0.0;
                rows().for_each(|i| sum += w(i) * ((x[i] - first) - distance));
                first + (distance + sum / weight)
            })
            .collect();
        let all = mean(x);
        let new: Vec<f64> = (0..n)
            .map(|i| (x[i] - group_means[groups.of_row[i]]) + all)
            .collect();
        let centre = mean(&new);
        let shift = centre - new[0];
        Within {
            group_means,
            mean: all,
            values: new.iter().map(|v| (v - new[0]) - shift).collect(),
            centre,
        }
    }

    /// The bits of the group means and the distances of one column.
    fn plain_distances(groups: &Groups<'_>, x: &[f64]) -> Vec<u64> {
        let w = |i: usize| groups.weights.map_or(1.0, |w| w[i]);
        let mut values = vec![0.0; x.len()];
        let mut means = Vec::new();
        for (g, (&first, weight)) in (groups.first_row.iter())
            .zip(groups.weight_of_group)
            .enumerate()
        {
            let first = x[first];
            let rows = || (0..x.len()).filter(|&i| groups.of_row[i] == g);
            let mut sum = 0.0;
            rows().for_each(|i| sum += w(i) * (x[i] - first));
            let mut distance = sum / weight;
            let mut sum = 0.0;
            rows().for_each(|i| sum += w(i) * ((x[i] - first) - distance));
            distance += sum / weight;
            rows().for_each(|i| values[i] = (x[i] - first) - distance);
            means.push(first + distance);
        }
        bits_of(&means, &values)
    }

    fn bits_of(means: &[f64], values: &[f64]) -> Vec<u64> {
        means.iter().chain(values).map(|v| v.to_bits()).collect()
    }

    fn bits(within: &Within) -> Vec<u64> {
        let Within {
            group_means,
            mean,
            values,
            centre,
        } = within;
        let numbers = group_means.iter().chain(values).chain([mean, centre]);
        numbers.map(|v| v.to_bits()).collect()
    }

    #[test]
    fn columns_side_by_side_have_the_bits_of_one_alone() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        for (n, group_count, in_order) in [
            (1, 1, true),
            (2, 2, true),
            (127, 9, false),
            (128, 128, true),
            (129, 1, true),
            (1000, 37, false),
            (1000, 100, true),
        ] {
            let of_row: Vec<usize> = (0..n)
                .map(|i| match in_order {
                    true => i * group_count / n,
                    false => i % group_count,
                })
                .collect();
            let first_row: Vec<usize> = (0..group_count)
                .map(|g| of_row.iter().position(|&of| of == g).unwrap())
                .collect();
            let columns: Vec<Vec<f64>> = (0..LANES)
                .map(|k| {
                    let value = |i: usize| match k {
                        0 => draw() * 1e3,
                        1 => 1e8 + draw(),
                        2 => f64::from(u8::from(i % 5 == 3)),
                        3 => 0.0,
                        4 => -0.0,
                        5 => draw() * 1e-300,
                        6 => draw() * 1e150,
                        _ => (draw() * 7.0).round(),
                    };
                    (0..n).map(value).collect()
                })
                .collect();
            let columns: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
            let weights: Vec<f64> = (0..n).map(|_| 0.7 + draw()).collect();
            for weights in [None, Some(weights.as_slice())] {
                let w = |i: usize| weights.map_or(1.0, |w| w[i]);
                let mut weight_of_group = vec![0.0; group_count];
                (0..n).for_each(|i| weight_of_group[of_row[i]] += w(i));
                let groups = Groups {
                    of_row: &of_row,
                    first_row: &first_row,
                    weights,
                    weight_of_group: &weight_of_group,
                    weight: weights.map_or(n as f64, |w| w.iter().sum()),
                };
                let wanted: Vec<_> = columns.iter().map(|x| bits(&plain(&groups, x))).collect();
                let distances: Vec<_> = columns
                    .iter()
                    .map(|x| plain_distances(&groups, x))
                    .collect();
                for from in 0..LANES {
                    for to in from..=LANES {
                        let found = groups.within(&columns[from..to]);
                        let found: Vec<_> = found.iter().map(bits).collect();
                        assert_eq!(found, wanted[from..to], "{n} rows, columns {from}..{to}");
                        let found = groups.distances(&columns[from..to]);
                        let found = found.iter().map(|x| bits_of(&x.group_means, &x.values));
                        let found: Vec<_> = found.collect();
                        assert_eq!(found, distances[from..to], "{n} rows, {from}..{to}");
                    }
                }
            }
        }
    }
}
