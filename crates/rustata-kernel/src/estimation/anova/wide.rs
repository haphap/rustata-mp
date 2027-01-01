//! `anova` with many columns: rows with an equal design are fitted as one row, and columns are
//! orthogonalised in panels, which the matrix products of `faer` do quickly.

use std::collections::HashMap;

use faer::linalg::matmul::matmul;
use faer::linalg::triangular_solve::solve_lower_triangular_in_place;
use faer::{Accum, Mat, MatMut, MatRef, Par, Side};

use super::{Basis, UnitColumn};
use crate::estimation::gram::clear_upper_avx_state;

/// How many columns are orthogonalised together.
const PANEL: usize = 32;

/// Rows with the same bits in all `columns` form a cell. Returns the first row of every cell and
/// the cell of every row.
pub(super) fn cells(columns: &[&[f64]], n: usize) -> (Vec<usize>, Vec<usize>) {
    let mut cell_of_row = vec![0; n];
    for column in columns {
        let mut places: HashMap<(usize, u64), usize> = HashMap::new();
        for (cell, value) in cell_of_row.iter_mut().zip(*column) {
            let next = places.len();
            *cell = *places.entry((*cell, value.to_bits())).or_insert(next);
        }
        if places.len() == n {
            // Every row is a cell of its own, whatever comes.
            break;
        }
    }
    let mut first_rows = Vec::new();
    for (row, &cell) in cell_of_row.iter().enumerate() {
        if cell == first_rows.len() {
            first_rows.push(row);
        }
    }
    (first_rows, cell_of_row)
}

/// Whether at least `many` cells are left when the rows of each cell also have to agree in `columns`.
pub(super) fn has_many_cells(mut cell_of_row: Vec<usize>, columns: &[&[f64]], many: usize) -> bool {
    columns.iter().any(|column| {
        let mut places: HashMap<(usize, u64), usize> = HashMap::new();
        for (cell, value) in cell_of_row.iter_mut().zip(*column) {
            let next = places.len();
            *cell = *places.entry((*cell, value.to_bits())).or_insert(next);
            if places.len() >= many {
                return true;
            }
        }
        false
    })
}

/// A dot product in eight sums, for the processor's wide registers.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut sums = [0.0; 8];
    for (a, b) in a.iter().zip(b) {
        for (sum, (a, b)) in sums.iter_mut().zip(a.iter().zip(b)) {
            *sum += a * b;
        }
    }
    let rest: f64 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f64>() + rest
}

/// Takes from the columns `x` their part in the span of the orthonormal columns `q`, all with `n`
/// rows, and returns its coordinates.
fn take_out(q: &[f64], x: &mut [f64], n: usize) -> Mat<f64> {
    let (k, b) = (q.len() / n, x.len() / n);
    let mut part = Mat::zeros(k, b);
    if k > 0 && b > 0 {
        let q = MatRef::from_column_major_slice(q, n, k);
        let mut x = MatMut::from_column_major_slice_mut(x, n, b);
        matmul(&mut part, Accum::Replace, q.transpose(), &x, 1.0, Par::Seq);
        matmul(&mut x, Accum::Add, q, &part, -1.0, Par::Seq);
        clear_upper_avx_state();
    }
    part
}

/// Orthonormalises the columns of `x` one after the other. A column that keeps a share of at most
/// `tol` of its unit length is removed from `x` and reported with that share. Returns the places
/// and the triangular factor of the columns that stay.
fn orthonormalize(
    x: &mut Vec<f64>,
    n: usize,
    tol: f64,
    mut removed: impl FnMut(usize, f64),
) -> (Vec<usize>, Vec<Vec<f64>>) {
    let (mut kept, mut factor) = (Vec::new(), Vec::new());
    for j in 0..x.len() / n {
        let (done, rest) = x.split_at_mut(j * n);
        let column = &mut rest[..n];
        let mut coords = vec![0.0; kept.len() + 1];
        for (q, coord) in done.chunks_exact(n).zip(&mut coords[..kept.len()]) {
            *coord = dot(column, q);
            for (v, q) in column.iter_mut().zip(q) {
                *v -= *coord * q;
            }
        }
        let length = dot(column, column).sqrt();
        if !length.is_finite() || length <= tol {
            removed(j, length);
            continue;
        }
        for v in &mut *column {
            *v /= length;
        }
        coords[kept.len()] = length;
        x.copy_within(j * n..(j + 1) * n, kept.len() * n);
        kept.push(j);
        factor.push(coords);
    }
    x.truncate(kept.len() * n);
    (kept, factor)
}

/// The same decisions, columns and factor as one twice repeated Gram-Schmidt step per column, up
/// to rounding.
pub(super) fn orthonormal_basis(
    candidates: &[usize],
    n: usize,
    tol: f64,
    noise_dropped: &mut [bool],
    column: impl Fn(usize) -> Option<UnitColumn>,
) -> Basis {
    let mut basis = Basis::default();
    for panel in candidates.chunks(PANEL) {
        let mut x: Vec<f64> = Vec::with_capacity(panel.len() * n);
        let mut columns = Vec::with_capacity(panel.len());
        for &raw_idx in panel {
            if let Some(unit) = column(raw_idx) {
                x.extend(&unit.values);
                columns.push((raw_idx, unit.mean, unit.norm));
            }
        }
        let first = take_out(&basis.q, &mut x, n);
        let (kept, inner) = orthonormalize(&mut x, n, tol, |j, length| {
            noise_dropped[columns[j].0] = length.is_finite() && length > 1e-11;
        });
        // The first pass leaves columns of unit length that are orthogonal up to rounding over
        // `tol`; the second one removes that.
        let second = take_out(&basis.q, &mut x, n);
        let (_, again) = orthonormalize(&mut x, n, 0.0, |_, _| {});
        for (at, (&j, inner)) in kept.iter().zip(&inner).enumerate() {
            let mut coords: Vec<f64> = first.col_as_slice(j).to_vec();
            for (l, &share) in inner.iter().enumerate() {
                for (coord, s) in coords.iter_mut().zip(second.col_as_slice(l)) {
                    *coord += s * share;
                }
            }
            coords.extend((0..=at).map(|i| (i..=at).map(|l| again[l][i] * inner[l]).sum::<f64>()));
            let (raw_idx, mean, norm) = columns[j];
            basis.kept.push(raw_idx);
            basis.means.push(mean);
            basis.norms.push(norm);
            basis.r_cols.push(coords);
        }
        basis.q.extend(&x);
    }
    basis
}

/// The coordinates of the columns `x` in the span of `q`, one vector per column.
pub(super) fn coordinates(q: &[f64], mut x: Vec<f64>, n: usize) -> Vec<Vec<f64>> {
    let (first, again) = (take_out(q, &mut x, n), take_out(q, &mut x, n));
    let column = |j| {
        let parts = first.col_as_slice(j).iter().zip(again.col_as_slice(j));
        parts.map(|(a, b)| a + b).collect()
    };
    (0..first.ncols()).map(column).collect()
}

/// `b' inv(V) b` of the symmetric `n x n` matrix `v`, by the Cholesky factor of its correlations.
/// `None` if `v` is singular or close to it.
pub(super) fn wald(b: &[f64], v: &[f64], n: usize) -> Option<f64> {
    let scale: Vec<f64> = (0..n).map(|i| v[i * n + i].sqrt()).collect();
    let correlations = Mat::from_fn(n, n, |i, j| v[i * n + j] / (scale[i] * scale[j]));
    let mut z = Mat::from_fn(n, 1, |i, _| b[i] / scale[i]);
    let factor = correlations.llt(Side::Lower);
    if let Ok(factor) = &factor {
        solve_lower_triangular_in_place(factor.L(), z.as_mut(), Par::Seq);
    }
    clear_upper_avx_state();
    let factor = factor.ok()?;
    let sound = (0..n).all(|i| factor.L()[(i, i)].powi(2) > 1e-12);
    let q: f64 = z.col_as_slice(0).iter().map(|z| z * z).sum();
    (sound && q.is_finite()).then_some(q)
}

#[cfg(test)]
mod tests {
    use super::super::{AnovaColMeta, build_scaled_qr_r0, solve_weighted_ols_qr, wald_statistic};
    use super::*;

    struct Numbers(u64);

    impl Numbers {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (self.0 >> 33) as f64 / 2_147_483_648.0
        }
    }

    fn assert_close(a: &[f64], b: &[f64], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}");
        let top = a.iter().fold(1e-300_f64, |top, v| top.max(v.abs()));
        for (i, (a, b)) in a.iter().zip(b).enumerate() {
            assert!((a - b).abs() <= 1e-9 * top, "{what}, cell {i}: {a} and {b}");
        }
    }

    /// Dummies of two factors and their empty cells, a constant, covariates of very different size,
    /// copies of a column that are exact and near, each with weights and with and without `_cons`.
    #[test]
    fn panels_fit_the_design_as_single_columns_do() {
        let n = 400;
        let mut numbers = Numbers(7);
        let k: Vec<usize> = (0..n)
            .map(|_| (numbers.next().powi(2) * 60.0) as usize)
            .collect();
        let h: Vec<usize> = (0..n).map(|i| (i * 7) % 5).collect();
        let x: Vec<f64> = (0..n).map(|_| numbers.next() - 0.5).collect();
        let is = |yes: bool| f64::from(u8::from(yes));
        let mut columns: Vec<Vec<f64>> = vec![vec![1.0; n]];
        columns.extend((0..60).map(|g| k.iter().map(|&v| is(v == g)).collect()));
        columns.push(x.iter().map(|x| 1e9 + x).collect());
        columns.push(x.iter().map(|x| 1e-7 * x * x).collect());
        columns.extend((0..5).map(|g| h.iter().map(|&v| is(v == g)).collect()));
        columns.push(x.iter().map(|x| 3.0 * x).collect());
        for size in [1e-2, 1e-5, 1e-8] {
            columns.push(x.iter().map(|x| x + size * numbers.next()).collect());
        }
        for g in 0..60 {
            columns.push((0..n).map(|i| is(k[i] == g && h[i] == 2)).collect());
        }
        let raw_cols: Vec<AnovaColMeta> = columns
            .into_iter()
            .map(|values| AnovaColMeta {
                term_idx: None,
                levels: vec![Some(1)],
                base_levels: Vec::new(),
                is_base_combo: false,
                components: Vec::new(),
                values,
                rounded_off: Vec::new(),
            })
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|i| k[i] as f64 + x[i] + numbers.next())
            .collect();
        for weighted in [false, true] {
            let w: Vec<f64> = (0..n)
                .map(|_| if weighted { 0.1 + numbers.next() } else { 1.0 })
                .collect();
            let sqrt_w: Vec<f64> = w.iter().map(|w| w.sqrt()).collect();
            let n_eff: f64 = w.iter().sum();
            let y_mean = w.iter().zip(&y).map(|(w, y)| w * y).sum::<f64>() / n_eff;
            let scales: Vec<f64> = (0..raw_cols.len()).map(|j| [1.0, 0.7][j % 2]).collect();
            for has_const in [true, false] {
                let center = if has_const { y_mean } else { 0.0 };
                let y: Vec<f64> = y.iter().map(|y| y - center).collect();
                let candidates: Vec<usize> = (0..raw_cols.len())
                    .filter(|&j| if has_const { j != 1 } else { j != 0 })
                    .collect();
                let fit = |is_wide: bool| {
                    let mut noise = vec![false; raw_cols.len()];
                    let (kept, b, v, basis) = solve_weighted_ols_qr(
                        &raw_cols,
                        &candidates,
                        has_const,
                        &y,
                        &w,
                        &sqrt_w,
                        n_eff,
                        y_mean,
                        is_wide,
                        &mut noise,
                    )
                    .unwrap();
                    let (r0, norms) = build_scaled_qr_r0(
                        &raw_cols, &scales, &w, &sqrt_w, n_eff, has_const, &basis, is_wide,
                    );
                    (kept, noise, b, v, r0, norms)
                };
                let (one, panels) = (fit(false), fit(true));
                let what = format!("weights {weighted}, constant {has_const}");
                assert_eq!(one.0, panels.0, "kept columns, {what}");
                assert_eq!(one.1, panels.1, "near copies, {what}");
                assert!(one.0.len() < candidates.len(), "some columns are dropped");
                // One coefficient at a time: their sizes differ by many orders.
                let k = one.0.len();
                for i in 0..k {
                    let se = one.3[i * k + i].sqrt();
                    assert!((one.2[i] - panels.2[i]).abs() <= 1e-7 * se, "b {i}, {what}");
                    let shares = |v: &[f64]| -> Vec<f64> {
                        (0..k)
                            .map(|j| v[i * k + j] / (se * v[j * k + j].sqrt()))
                            .collect()
                    };
                    assert_close(
                        &shares(&one.3),
                        &shares(&panels.3),
                        &format!("V {i}, {what}"),
                    );
                }
                assert_close(&one.5, &panels.5, &format!("norms, {what}"));
                for (row, (a, b)) in one.4.iter().zip(&panels.4).enumerate() {
                    for (j, (a, b)) in a.iter().zip(b).enumerate() {
                        assert!((a - b).abs() <= 1e-9 * one.5[j], "r0 {row} {j}, {what}");
                    }
                }
            }
        }
    }

    #[test]
    fn cells_are_the_distinct_rows_in_the_order_of_their_first_row() {
        let a = [1.0, 2.0, 1.0, 1.0, 2.0, 3.0];
        let b = [5.0, 5.0, 5.0, 6.0, 5.0, 5.0];
        assert_eq!(
            cells(&[&a, &b], 6),
            (vec![0, 1, 3, 5], vec![0, 1, 0, 2, 1, 3])
        );
        assert_eq!(cells(&[&a], 6), (vec![0, 1, 5], vec![0, 1, 0, 0, 1, 2]));
    }

    #[test]
    fn wald_statistics_without_an_inverse_agree_and_singular_matrices_are_refused() {
        let n = 40;
        let mut numbers = Numbers(3);
        let x: Vec<f64> = (0..n * 60).map(|_| numbers.next() - 0.4).collect();
        let v: Vec<f64> = (0..n * n)
            .map(|c| (0..60).map(|r| x[r * n + c / n] * x[r * n + c % n]).sum())
            .collect();
        let b: Vec<f64> = (0..n).map(|_| numbers.next()).collect();
        let (direct, inverse) = (wald(&b, &v, n).unwrap(), wald_statistic(&b, &v, n).unwrap());
        assert!((direct - inverse).abs() <= 1e-10 * inverse);
        let mut singular = v;
        for j in 0..n {
            singular[n + j] = singular[j];
        }
        for i in 0..n {
            singular[i * n + 1] = singular[i * n];
        }
        assert_eq!(wald(&b, &singular, n), None);
    }
}
