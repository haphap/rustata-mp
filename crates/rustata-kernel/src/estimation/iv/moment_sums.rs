//! Sums over the rows of an instrumental-variables fit, each with the bits of a plain loop that adds
//! one row after the other.

use faer::traits::pulp::{Arch, Simd, WithSimd};
use fixreg_core::session::ClusterDim;

pub(super) use crate::estimation::ordered_products::{Cells, Table};
use crate::estimation::{design_rows::no_products, ordered_products::Products};

/// The column of a constant.
pub(super) const ONES: Table<'static> = Table::repeated(&[1.0]);

/// `x' diag(f) y` over the rows of `f`: the cell `(a, c)` adds up `(f_r x_ra) y_rc`.
pub(super) fn products(
    x: Table<'_>,
    f: &[f64],
    y: Table<'_>,
    cells: Cells,
    threads: usize,
) -> Vec<f64> {
    let mut out = vec![0.0; x.cols() * y.cols()];
    add_products(&mut out, x, f, y, cells, threads);
    out
}

/// Adds the [`products`] of further rows to `out`.
pub(super) fn add_products(
    out: &mut [f64],
    x: Table<'_>,
    f: &[f64],
    y: Table<'_>,
    cells: Cells,
    threads: usize,
) {
    let sums = Products {
        rows: f.len(),
        x,
        f: |r: usize| f[r],
        y,
        cells,
    };
    sums.add_to(out, y.cols(), threads);
}

/// [`products`] of matrices whose columns are the slices `x` and `y`. Without rows, or with only
/// `-0.0` to add, a cell is `-0.0`, as from `Iterator::sum`.
pub(super) fn column_products(x: &[&[f64]], f: &[f64], y: &[&[f64]]) -> Vec<f64> {
    // Few enough rows to stay in the second-level cache.
    const ROWS: usize = 256;
    let mut out = vec![no_products(); x.len() * y.len()];
    let (mut x_rows, mut y_rows) = (vec![0.0; ROWS * x.len()], vec![0.0; ROWS * y.len()]);
    let turn = |rows: &mut [f64], columns: &[&[f64]], start: usize, len: usize| {
        for (j, column) in columns.iter().enumerate() {
            let cells = rows.iter_mut().skip(j).step_by(columns.len());
            let values = &column[start..start + len];
            cells.zip(values).for_each(|(cell, v)| *cell = *v);
        }
    };
    for (block, f) in f.chunks(ROWS).enumerate() {
        turn(&mut x_rows, x, block * ROWS, f.len());
        turn(&mut y_rows, y, block * ROWS, f.len());
        let (x, y) = (Table::rows(&x_rows, x.len()), Table::rows(&y_rows, y.len()));
        add_products(&mut out, x, f, y, Cells::All, 1);
    }
    out
}

/// `b_1 x_r1 + b_2 x_r2 + ...` for each of `n` rows, where `x` has the columns.
pub(super) fn fitted_columns(n: usize, x: &[&[f64]], b: &[f64]) -> Vec<f64> {
    let mut out = vec![no_products(); n];
    for (block, out) in out.chunks_mut(1024).enumerate() {
        for (x, b) in x.iter().zip(b) {
            let x = &x[block * 1024..][..out.len()];
            out.iter_mut().zip(x).for_each(|(sum, x)| *sum += b * x);
        }
    }
    out
}

/// `w_r e_r` for each row.
pub(super) fn weighted(w: &[f64], e: &[f64]) -> Vec<f64> {
    w.iter().zip(e).map(|(w, e)| w * e).collect()
}

/// The sum of `w_r e_r^2 z_r z_r'`.
pub(super) fn robust_moments(w: &[f64], e: &[f64], z: Table<'_>, threads: usize) -> Vec<f64> {
    let squares: Vec<f64> = w.iter().zip(e).map(|(w, e)| w * e * e).collect();
    let mut sums = products(z, &squares, z, Cells::Upper, threads);
    mirror_upper(&mut sums, z.cols());
    sums
}

/// Copies the cells above the diagonal of `m` below it.
pub(super) fn mirror_upper(m: &mut [f64], p: usize) {
    for a in 0..p {
        for b in 0..a {
            m[a * p + b] = m[b * p + a];
        }
    }
}

/// The numbers of `rows` rows, one row after the other.
pub(super) fn copied(rows: usize, table: Table<'_>) -> Vec<f64> {
    (0..rows).flat_map(|r| table.row(r)).copied().collect()
}

/// A regressor list and its coefficients.
pub(super) type Part<'a> = (Table<'a>, &'a [f64]);

/// Fills `out` with `0 + x_r1 b_1 + x_r2 b_2 + ...` for each row, over the columns of all `parts`.
pub(super) fn fitted(out: &mut [f64], parts: &[Part<'_>]) {
    out.fill(0.0);
    for &(x, b) in parts {
        Arch::new().dispatch(AddFitted { x, b, out });
    }
}

struct AddFitted<'a> {
    x: Table<'a>,
    b: &'a [f64],
    out: &'a mut [f64],
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for AddFitted<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        // Several rows at a time: the next product of a row has to wait for the sum with this one.
        const ROWS: usize = 8;
        let (x, b) = (self.x, self.b);
        let (groups, rest) = self.out.as_chunks_mut::<ROWS>();
        let done = groups.len() * ROWS;
        for (g, sums) in groups.iter_mut().enumerate() {
            let mut rows: [&[f64]; ROWS] = [&[]; ROWS];
            for (k, row) in rows.iter_mut().enumerate() {
                *row = &x.row(g * ROWS + k)[..b.len()];
            }
            let mut now = *sums;
            for (j, b) in b.iter().enumerate() {
                for (sum, row) in now.iter_mut().zip(&rows) {
                    *sum += row[j] * b;
                }
            }
            *sums = now;
        }
        for (k, sum) in rest.iter_mut().enumerate() {
            for (x, b) in x.row(done + k).iter().zip(b) {
                *sum += x * b;
            }
        }
    }
}

/// The sum of `term(j, v)` over the numbers `v` of each column `j`.
fn column_sums(m: &[f64], cols: usize, term: impl Fn(usize, f64) -> f64) -> Vec<f64> {
    let mut sums = vec![no_products(); cols];
    for row in m.chunks_exact(cols) {
        for ((j, sum), &v) in sums.iter_mut().enumerate().zip(row) {
            *sum += term(j, v);
        }
    }
    sums
}

/// For each column of `m` one over its standard deviation, or over its root mean square if it does
/// not vary, or else 1.
pub(super) fn inverse_deviations(m: &[f64], cols: usize) -> Vec<f64> {
    let n = (m.len() / cols) as f64;
    let usable = |v: f64| v > 0.0 && v.is_finite();
    let mean = column_sums(m, cols, |_, v| v);
    let mean: Vec<f64> = mean.iter().map(|sum| sum / n).collect();
    let mut found = column_sums(m, cols, |j, v| (v - mean[j]) * (v - mean[j]));
    found.iter_mut().for_each(|sum| *sum /= n);
    if !found.iter().all(|&variance| usable(variance)) {
        let squares = column_sums(m, cols, |_, v| v * v);
        for (found, square) in found.iter_mut().zip(squares) {
            if !usable(*found) {
                *found = square / n;
            }
        }
    }
    let one_over = |v: f64| if usable(v) { 1.0 / v.sqrt() } else { 1.0 };
    found.into_iter().map(one_over).collect()
}

/// The cluster of each row. Clusters are numbered in the order of their codes.
struct Clusters {
    of_row: Vec<u32>,
    count: usize,
}

impl Clusters {
    fn new(dim: &ClusterDim, row_order: &[u32]) -> Self {
        let of_row = row_order.iter().map(|&row| dim.codes[row as usize]);
        let of_row: Vec<u32> = of_row.collect();
        let count = of_row.iter().max().map_or(0, |&code| code as usize + 1);
        Self { of_row, count }
    }

    /// `rows` by cluster. Those of one cluster stay in order.
    fn sorted(&self, rows: impl Iterator<Item = u32>) -> Vec<u32> {
        let mut next = vec![0u32; self.count + 1];
        for &cluster in &self.of_row {
            next[cluster as usize + 1] += 1;
        }
        for cluster in 0..self.count {
            next[cluster + 1] += next[cluster];
        }
        let mut sorted = vec![0; self.of_row.len()];
        for row in rows {
            let place = &mut next[self.of_row[row as usize] as usize];
            sorted[*place as usize] = row;
            *place += 1;
        }
        sorted
    }

    /// The clusters of both, ordered by those of `self` and then by those of `other`.
    fn crossed(&self, other: &Self) -> Self {
        let rows = self.sorted(other.sorted(0..self.of_row.len() as u32).into_iter());
        let mut of_row = vec![0; rows.len()];
        let (mut count, mut last) = (0, None);
        for row in rows {
            let row = row as usize;
            let here = Some((self.of_row[row], other.of_row[row]));
            count += usize::from(here != last);
            last = here;
            of_row[row] = count as u32 - 1;
        }
        Self { of_row, count }
    }
}

struct AddScores<'a> {
    of_row: &'a [u32],
    f: &'a [f64],
    z: Table<'a>,
    sums: &'a mut [f64],
    stride: usize,
    from: usize,
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for AddScores<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        for (r, (&cluster, &f)) in self.of_row.iter().zip(self.f).enumerate() {
            let z = self.z.row(r);
            let sums = &mut self.sums[cluster as usize * self.stride + self.from..][..z.len()];
            for (sum, z) in sums.iter_mut().zip(z) {
                *sum += f * z;
            }
        }
    }
}

/// The clusters of every variable of `vce(cluster ...)` and of all their combinations, with the sign
/// of their part in the variance.
pub(super) struct ClusterSets(Vec<(f64, Clusters)>);

impl ClusterSets {
    pub(super) fn new(dims: &[ClusterDim], row_order: &[u32]) -> Self {
        let mut sets: Vec<(f64, Clusters)> = Vec::with_capacity((1 << dims.len()) - 1);
        for (d, dim) in dims.iter().enumerate() {
            // `sets[mask - 1]` has the variables of `mask`. First this one, then those before it
            // with this one.
            sets.push((1.0, Clusters::new(dim, row_order)));
            for before in 0..(1 << d) - 1 {
                let (sign, clusters) = &sets[before];
                let both = clusters.crossed(&sets[(1 << d) - 1].1);
                sets.push((-sign, both));
            }
        }
        Self(sets)
    }

    /// For every set its sign, and per cluster the sums of `(f_r z_r1, f_r z_r2, ...)` for the first
    /// of `factors`, then for the next and so on.
    pub(super) fn scores<'s>(
        &'s self,
        factors: &'s [Vec<f64>],
        z: Table<'s>,
    ) -> impl Iterator<Item = (f64, Vec<f64>)> + 's {
        let stride = factors.len() * z.cols();
        self.0.iter().map(move |(sign, clusters)| {
            let mut sums = vec![0.0; clusters.count * stride];
            for (k, f) in factors.iter().enumerate() {
                Arch::new().dispatch(AddScores {
                    of_row: &clusters.of_row,
                    f,
                    z,
                    sums: &mut sums,
                    stride,
                    from: k * z.cols(),
                });
            }
            (*sign, sums)
        })
    }

    /// The middle of the variance: for each set, with its sign, the sum of `s s'` over the
    /// [`scores`](Self::scores) `s` of its clusters.
    pub(super) fn outer_products(
        &self,
        factors: &[Vec<f64>],
        z: Table<'_>,
        threads: usize,
    ) -> Vec<f64> {
        let p = factors.len() * z.cols();
        let mut total = vec![0.0; p * p];
        for (sign, sums) in self.scores(factors, z) {
            let of_cluster = Table::rows(&sums, p);
            let ones = vec![1.0; sums.len() / p];
            let part = products(of_cluster, &ones, of_cluster, Cells::Upper, threads);
            for (sum, part) in total.iter_mut().zip(part) {
                *sum += sign * part;
            }
        }
        mirror_upper(&mut total, p);
        total
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    fn value(i: usize) -> f64 {
        ((i * i % 9973) as f64 * 0.377).sin() * 10f64.powi(i as i32 % 5 - 2)
    }

    fn same_bits(old: &[f64], new: &[f64]) {
        let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(old), bits(new));
    }

    #[test]
    fn scores_match_a_map_with_one_key_per_cluster() {
        let n = 700;
        let codes = |a: usize, g: usize| -> Vec<u32> {
            // Some codes have no row.
            (0..n).map(|i| (i * a % 1009 % g) as u32).collect()
        };
        let dims: Vec<ClusterDim> = [(7, 40), (13, 5), (29, 300)]
            .into_iter()
            .map(|(a, g)| ClusterDim {
                factors: Vec::new(),
                codes: codes(a, g),
                g,
            })
            .collect();
        let row_order: Vec<u32> = (0..n as u32).map(|i| (i * 3 + 1) % n as u32).collect();
        let (l, stride) = (3, 5);
        let z: Vec<f64> = (0..n * stride).map(value).collect();
        let factors: Vec<Vec<f64>> = [1, 2]
            .iter()
            .map(|k| (0..n).map(|i| value(k * 1000 + i)).collect())
            .collect();
        for used in 1..=3 {
            let sets = ClusterSets::new(&dims[..used], &row_order);
            let table = Table::columns(&z, stride, 1..1 + l);
            let found: Vec<_> = sets.scores(&factors, table).collect();
            assert_eq!(found.len(), (1 << used) - 1);
            for mask in 1usize..1 << used {
                let mut old: BTreeMap<Vec<u32>, Vec<f64>> = BTreeMap::new();
                for i in 0..n {
                    let row = row_order[i] as usize;
                    let key = (0..used).filter(|d| mask & (1 << d) != 0);
                    let key = key.map(|d| dims[d].codes[row]).collect();
                    let sums = old.entry(key).or_insert_with(|| vec![0.0; 2 * l]);
                    for (k, f) in factors.iter().enumerate() {
                        for j in 0..l {
                            sums[k * l + j] += f[i] * z[i * stride + 1 + j];
                        }
                    }
                }
                let (sign, new) = &found[mask - 1];
                let odd = mask.count_ones() % 2 == 1;
                assert_eq!(*sign, if odd { 1.0 } else { -1.0 });
                // Codes without a row have sums of zero, and those change nothing.
                let new: Vec<f64> = new
                    .chunks(2 * l)
                    .filter(|sums| sums.iter().any(|v| *v != 0.0))
                    .flatten()
                    .copied()
                    .collect();
                same_bits(&old.into_values().flatten().collect::<Vec<_>>(), &new);
            }
        }
    }

    #[test]
    fn fitted_values_match_the_loop() {
        for n in [0, 1, 7, 8, 29] {
            let x: Vec<f64> = (0..n * 6).map(value).collect();
            let b: Vec<f64> = (0..5).map(|i| value(i + 77)).collect();
            let mut new = vec![5.0; n];
            // The last columns first, then the first ones and a constant.
            let parts: [Part<'_>; 3] = [
                (Table::columns(&x, 6, 4..6), &b[..2]),
                (Table::columns(&x, 6, 0..2), &b[2..4]),
                (ONES, &b[4..]),
            ];
            fitted(&mut new, &parts);
            let old: Vec<f64> = (0..n)
                .map(|i| {
                    let row = &x[i * 6..];
                    let row = [row[4], row[5], row[0], row[1], 1.0];
                    row.iter().zip(&b).fold(0.0, |sum, (x, b)| sum + x * b)
                })
                .collect();
            same_bits(&old, &new);
        }
    }

    #[test]
    fn products_of_columns_match_the_sums_of_pairs() {
        for n in [0, 3, 256, 600] {
            let columns: Vec<Vec<f64>> = (0..9)
                .map(|j| (0..n).map(|i| value(j * 1000 + i)).collect())
                .collect();
            let mut columns: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
            let zeros = vec![-0.0; n];
            columns.push(&zeros);
            let f: Vec<f64> = (0..n).map(|i| value(i + 5).abs()).collect();
            for (x, y) in [
                (&columns[..2], &columns[1..]),
                (&columns[..], &columns[4..5]),
            ] {
                let pair = |x: &[f64], y: &[f64]| -> f64 {
                    let cells = x.iter().zip(y).zip(&f);
                    cells.map(|((x, y), f)| f * x * y).sum()
                };
                let old = x.iter().flat_map(|x| y.iter().map(move |y| (*x, *y)));
                let old: Vec<f64> = old.map(|(x, y)| pair(x, y)).collect();
                same_bits(&old, &column_products(x, &f, y));
            }
            let b: Vec<f64> = (0..10).map(|j| value(j + 40)).collect();
            let old = (0..n).map(|i| (0..10).map(|j| b[j] * columns[j][i]).sum());
            let old: Vec<f64> = old.collect();
            same_bits(&old, &fitted_columns(n, &columns, &b));
        }
    }

    #[test]
    fn deviations_match_the_sums_of_each_column() {
        let n = 41;
        // A column that varies, one that does not, one of zeros, one with an infinite variance.
        let at = |i: usize| [value(i), 3.0, 0.0, value(i) * 1e200];
        let m: Vec<f64> = (0..n).flat_map(at).collect();
        let old: Vec<f64> = (0..4)
            .map(|j| {
                let mean = (0..n).map(|i| m[i * 4 + j]).sum::<f64>() / n as f64;
                let squares = |mean: f64| {
                    let v = (0..n).map(|i| (m[i * 4 + j] - mean) * (m[i * 4 + j] - mean));
                    v.sum::<f64>() / n as f64
                };
                let usable = |v: &f64| *v > 0.0 && v.is_finite();
                let v = Some(squares(mean)).filter(usable);
                v.or(Some(squares(0.0)).filter(usable))
                    .map_or(1.0, |v| 1.0 / v.sqrt())
            })
            .collect();
        same_bits(&old, &inverse_deviations(&m, 4));
    }

    #[test]
    fn products_of_columns_and_constants_match_the_loop() {
        let n = 90;
        let m: Vec<f64> = (0..n * 9).map(value).collect();
        let f: Vec<f64> = (0..n).map(|i| value(i + 5)).collect();
        let (x, y) = (Table::columns(&m, 9, 1..4), Table::columns(&m, 9, 2..9));
        let mut old = vec![0.0; 21];
        let mut constant = vec![0.0; 7];
        for i in 0..n {
            for c in 0..7 {
                for a in 0..3 {
                    old[a * 7 + c] += f[i] * m[i * 9 + 1 + a] * m[i * 9 + 2 + c];
                }
                constant[c] += f[i] * m[i * 9 + 2 + c];
            }
        }
        same_bits(&old, &products(x, &f, y, Cells::All, 1));
        same_bits(&constant, &products(ONES, &f, y, Cells::All, 1));
        let rows = copied(n, y);
        assert_eq!(rows.len(), n * 7);
        assert_eq!(rows[7..14], m[11..18]);
    }
}
