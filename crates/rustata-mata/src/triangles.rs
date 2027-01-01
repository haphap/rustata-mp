//! Sums of products of vectors in the upper triangle of a symmetric matrix, stored by rows.

use faer::traits::pulp::{Arch, Simd, WithSimd};

/// Adds `e (H_prev + x D_prev' + D_prev x' + b x x')` to `cur`. `H_prev` and `cur` hold the upper
/// triangle by rows.
pub fn add_hessian_step(
    mut cur: &mut [f64],
    mut prev: &[f64],
    d_prev: &[f64],
    x: &[f64],
    b_prev: f64,
    e: f64,
) {
    for a in 0..x.len() {
        let (xa, da, bxa) = (x[a], d_prev[a], b_prev * x[a]);
        let (row, cur_rest) = cur.split_at_mut(x.len() - a);
        let (h_row, prev_rest) = prev.split_at(x.len() - a);
        let terms = h_row.iter().zip(&d_prev[a..]).zip(&x[a..]);
        for (cell, ((h, dc), xc)) in row.iter_mut().zip(terms) {
            *cell += e * (h + xa * dc + xc * da + bxa * xc);
        }
        (cur, prev) = (cur_rest, prev_rest);
    }
}

/// Adds `x D' + D x' + b x x'` to `cells`, the upper triangle by rows.
pub fn add_shift(mut cells: &mut [f64], d: &[f64], x: &[f64], b: f64) {
    for (a, (xa, da)) in x.iter().zip(d).enumerate() {
        let (row, rest) = cells.split_at_mut(x.len() - a);
        let terms = row.iter_mut().zip(d[a..].iter().zip(&x[a..]));
        terms.for_each(|(cell, (dc, xc))| *cell += xa * dc + xc * da + b * xa * xc);
        cells = rest;
    }
}

/// Adds `e x x'` to `cells`, the upper triangle by rows.
pub fn add_outer_product(mut cells: &mut [f64], x: &[f64], e: f64) {
    for (a, xa) in x.iter().enumerate() {
        let (row, rest) = cells.split_at_mut(x.len() - a);
        if *xa != 0.0 {
            let row = row.iter_mut().zip(&x[a..]);
            row.for_each(|(cell, xc)| *cell += e * (xa * xc));
        }
        cells = rest;
    }
}

/// How many columns of a matrix lie side by side.
pub const SIDE: usize = 4;

/// The cells of row `a` and of the columns from `SIDE * tile` on, of a sum of `f_r x_r x_r'`.
#[derive(Clone, Copy)]
pub struct CrossCells {
    /// Which of the factors `f` belongs to these cells.
    pub f: usize,
    pub a: usize,
    pub tile: usize,
    pub sums: [f64; SIDE],
}

/// Adds `f_r (x_ra x_rc)` to all `cells`, one row `r` after the other. Each row of `x` has `width`
/// tiles of [`SIDE`] columns.
#[inline(never)]
pub fn add_cross_products(cells: &mut [CrossCells], x: &[[f64; SIDE]], width: usize, f: &[&[f64]]) {
    Arch::new().dispatch(CrossProducts { cells, x, width, f });
}

struct CrossProducts<'a> {
    cells: &'a mut [CrossCells],
    x: &'a [[f64; SIDE]],
    width: usize,
    f: &'a [&'a [f64]],
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for CrossProducts<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let (fours, rest) = self.cells.as_chunks_mut::<4>();
        for cells in fours {
            add_to_cells(cells, self.x, self.width, self.f);
        }
        for cell in rest {
            add_to_cells(std::array::from_mut(cell), self.x, self.width, self.f);
        }
    }
}

/// The sums of `T` groups of cells stay in registers. The processor would have to wait for the last
/// sum of the same cell if it had fewer of them.
#[inline(always)]
fn add_to_cells<const T: usize>(
    cells: &mut [CrossCells; T],
    x: &[[f64; SIDE]],
    width: usize,
    f: &[&[f64]],
) {
    let mut sums = cells.each_ref().map(|cell| cell.sums);
    let f = cells.each_ref().map(|cell| f[cell.f]);
    let a = cells.each_ref().map(|cell| (cell.a / SIDE, cell.a % SIDE));
    let tile = cells.each_ref().map(|cell| cell.tile);
    for (r, row) in x.chunks_exact(width).enumerate() {
        for t in 0..T {
            let (f, xa, xc) = (f[t][r], row[a[t].0][a[t].1], &row[tile[t]]);
            for (sum, xc) in sums[t].iter_mut().zip(xc) {
                *sum += f * (xa * xc);
            }
        }
    }
    for (cell, sums) in cells.iter_mut().zip(sums) {
        cell.sums = sums;
    }
}

/// Adds `weights[g] rows[g * stride + from + c]` to `sums[c]`, one row `g` after the other.
#[inline(never)]
pub fn add_weighted_rows(
    sums: &mut [f64],
    (rows, stride): (&[f64], usize),
    from: usize,
    weights: &[f64],
) {
    Arch::new().dispatch(WeightedRows {
        sums,
        rows,
        stride,
        from,
        weights,
    });
}

struct WeightedRows<'a> {
    sums: &'a mut [f64],
    rows: &'a [f64],
    stride: usize,
    from: usize,
    weights: &'a [f64],
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for WeightedRows<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let len = self.sums.len();
        let row = |g: usize| &self.rows[g * self.stride + self.from..][..len];
        let (fours, rest) = self.weights.as_chunks::<4>();
        for (at, w) in fours.iter().enumerate() {
            let rows: [&[f64]; 4] = std::array::from_fn(|k| row(4 * at + k));
            let rows = rows.map(|row| &row[..len]);
            for (c, sum) in self.sums.iter_mut().enumerate() {
                *sum = *sum
                    + w[0] * rows[0][c]
                    + w[1] * rows[1][c]
                    + w[2] * rows[2][c]
                    + w[3] * rows[3][c];
            }
        }
        for (k, w) in rest.iter().enumerate() {
            let row = row(4 * fours.len() + k);
            let cells = self.sums.iter_mut().zip(row);
            cells.for_each(|(sum, v)| *sum += w * v);
        }
    }
}

/// Copies the upper triangle by rows to a full symmetric matrix.
#[must_use]
pub fn unpack_upper(cells: &[f64], p: usize) -> Vec<f64> {
    let mut full = vec![0.0; p * p];
    let mut cells = cells.iter();
    for a in 0..p {
        for (c, v) in (a..p).zip(&mut cells) {
            full[a * p + c] = *v;
            full[c * p + a] = *v;
        }
    }
    full
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cells_are_those_of_the_formulas() {
        for p in [1_usize, 2, 5, 9] {
            let number = |k: usize| ((k * 37 + p) % 23) as f64 / 7.0 - 1.5;
            let x: Vec<f64> = (0..p).map(number).collect();
            let d: Vec<f64> = (0..p).map(|k| number(k + 50)).collect();
            let old: Vec<f64> = (0..p * (p + 1) / 2).map(|k| number(k + 90)).collect();
            let prev: Vec<f64> = old.iter().map(|h| h * 0.7 - 0.2).collect();
            let (mut outer, mut shift, mut step) = (old.clone(), old.clone(), old.clone());
            add_outer_product(&mut outer, &x, 0.3);
            add_shift(&mut shift, &d, &x, 0.3);
            add_hessian_step(&mut step, &prev, &d, &x, 0.3, 1.7);
            for (k, (a, c)) in (0..p).flat_map(|a| (a..p).map(move |c| (a, c))).enumerate() {
                let new = if x[a] == 0.0 {
                    old[k]
                } else {
                    old[k] + 0.3 * (x[a] * x[c])
                };
                assert_eq!(outer[k].to_bits(), new.to_bits());
                let new = old[k] + (x[a] * d[c] + x[c] * d[a] + 0.3 * x[a] * x[c]);
                assert_eq!(shift[k].to_bits(), new.to_bits());
                let new = prev[k] + x[a] * d[c] + x[c] * d[a] + 0.3 * x[a] * x[c];
                assert_eq!(step[k].to_bits(), (old[k] + 1.7 * new).to_bits());
            }
        }
    }

    #[test]
    fn many_rows_give_the_bits_of_one_after_the_other() {
        let number = |k: usize| ((k * 7919 + 13) % 1009) as f64 / 97.0 - 5.0;
        for (n, q) in [(0, 3_usize), (1, 1), (7, 4), (33, 5), (64, 11)] {
            let width = q.div_ceil(SIDE);
            let mut x = vec![[0.0; SIDE]; n * width];
            for r in 0..n {
                for c in 0..q {
                    x[r * width + c / SIDE][c % SIDE] = number(r * q + c);
                }
            }
            let f: Vec<Vec<f64>> = (0..2)
                .map(|k| (0..n).map(|r| number(r + 500 * k)).collect())
                .collect();
            let mut cells: Vec<CrossCells> = (0..q)
                .flat_map(|a| (a / SIDE..width).map(move |tile| (a, tile)))
                .map(|(a, tile)| CrossCells {
                    f: (a + tile) % 2,
                    a,
                    tile,
                    sums: [0.0; SIDE],
                })
                .collect();
            add_cross_products(&mut cells, &x, width, &[&f[0], &f[1]]);
            for cell in &cells {
                for (l, sum) in cell.sums.iter().enumerate() {
                    let at = |r: usize, c: usize| x[r * width + c / SIDE][c % SIDE];
                    let c = SIDE * cell.tile + l;
                    let plain = (0..n).fold(0.0, |sum, r| {
                        sum + f[cell.f][r] * (at(r, cell.a) * at(r, c))
                    });
                    assert_eq!(sum.to_bits(), plain.to_bits());
                }
            }

            let rows: Vec<f64> = (0..n * q).map(number).collect();
            for from in [0, q / 2] {
                let mut sums: Vec<f64> = (from..q).map(number).collect();
                let mut plain = sums.clone();
                add_weighted_rows(&mut sums, (&rows, q), from, &f[0]);
                for r in 0..n {
                    for (c, sum) in plain.iter_mut().enumerate() {
                        *sum += f[0][r] * rows[r * q + from + c];
                    }
                }
                assert_eq!(sums, plain);
            }
        }
    }
}
