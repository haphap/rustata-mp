//! Rotations of a symmetric matrix until nothing is left beside its diagonal, for the principal
//! components and factors of the kernel.
//!
//! Every rotation is a fixed list of operations on two rows and the same two columns. Rotations of
//! one row `p` with several rows `q` can be put together: only the cells where these rows and
//! columns meet decide about the angles, and all other cells follow in one pass. The vectors decide
//! nothing, so their rotations can wait even longer. Each cell gets the same operations in the same
//! order as with one rotation after the other, and so the same bits.

use std::ops::Range;

use faer::traits::pulp::{Arch, Simd, WithSimd};

/// Rotations that are put together, and cells that are changed side by side.
const TOGETHER: usize = 8;
/// Below this many rows, one rotation after the other is as fast.
const FEW_ROWS: usize = 20;
/// Rows `p` whose rotations of the vectors are put together.
const WAITING: usize = 16;
/// Columns of the vectors, times [`TOGETHER`], that are changed at once. They fit the second-level
/// cache for hundreds of rows.
const TILE: usize = 8;

type Cells = [f64; TOGETHER];

/// What a rotation does to a pair of cells.
#[derive(Clone, Copy)]
struct Turn {
    s: f64,
    tau: f64,
}

/// Turns the `n x n` matrix `m` until it is diagonal, at most 100 times through all pairs of rows.
/// `m` is stored by column; only rounding may make it asymmetric. Returns whether everything beside the
/// diagonal is zero, and the vectors, one after the other.
#[inline(never)]
#[must_use]
pub fn make_diagonal(m: &mut [f64], n: usize) -> (bool, Vec<f64>) {
    let is_symmetric = (0..n).all(|i| (0..i).all(|j| same_bits(m[i * n + j], m[j * n + i])));
    // Rows of whole blocks. The cells that fill them up are zero and stay zero.
    let width = n.div_ceil(TOGETHER);
    let mut rows = vec![[0.0; TOGETHER]; n * width];
    let mut vectors = rows.clone();
    for i in 0..n {
        rows[i * width..][..width].as_flattened_mut()[..n].copy_from_slice(&m[i * n..][..n]);
        vectors[i * width + i / TOGETHER][i % TOGETHER] = 1.0;
    }
    let mut is_done = false;
    for _ in 0..100 {
        // The cells above the diagonal: column `q`, row `p < q`.
        let mut columns = rows.chunks_exact(width.max(1)).enumerate();
        is_done = columns.all(|(q, row)| row.as_flattened()[..q].iter().all(|&cell| cell == 0.0));
        if is_done {
            break;
        }
        let (m, vectors) = (&mut rows[..], &mut vectors[..]);
        if n < FEW_ROWS || !is_symmetric {
            Arch::new().dispatch(AllPairs::<false> { m, vectors, n });
        } else {
            Arch::new().dispatch(AllPairs::<true> { m, vectors, n });
        }
    }
    let unpadded = |rows: &[Cells], to: &mut [f64]| {
        for i in 0..n {
            to[i * n..][..n].copy_from_slice(&rows[i * width..][..width].as_flattened()[..n]);
        }
    };
    unpadded(&rows, m);
    let mut found = vec![0.0; n * n];
    unpadded(&vectors, &mut found);
    (is_done, found)
}

/// Turns all pairs of rows once.
struct AllPairs<'a, const BLOCKS: bool> {
    m: &'a mut [Cells],
    vectors: &'a mut [Cells],
    n: usize,
}

/// Closures would be compiled without the instruction set, so there is none in what is called here.
impl<const BLOCKS: bool> WithSimd for AllPairs<'_, BLOCKS> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        if BLOCKS {
            in_blocks(simd, self.m, self.vectors, self.n);
        } else {
            one_by_one(simd, self.m, self.vectors, self.n);
        }
    }
}

fn same_bits(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

/// The rotation that makes the cell `apq` zero, and the changed cells `(p, p)` and `(q, q)`. `None` if
/// the cell is zero already or too small to matter, where it would underflow the rotation.
#[inline(always)]
fn turn_of(app: f64, aqq: f64, apq: f64) -> Option<(Turn, f64, f64)> {
    if apq == 0.0 || apq.abs() <= f64::EPSILON * 1e-3 * (app.abs() + aqq.abs()) {
        return None;
    }
    let theta = 0.5 * (aqq - app) / apq;
    let t = (1.0 / (theta.abs() + (1.0 + theta * theta).sqrt())).copysign(theta);
    let c = 1.0 / (1.0 + t * t).sqrt();
    let s = t * c;
    let tau = s / (1.0 + c);
    let h = t * apq;
    Some((Turn { s, tau }, app - h, aqq + h))
}

/// Turns some blocks of a row with those of `others`, which start at places in `rows`. Two vectors of
/// the row at a time stay in registers.
#[inline(always)]
fn turn_with_all<S: Simd>(
    simd: S,
    row: &mut [Cells],
    rows: &mut [Cells],
    others: &[(usize, Turn)],
) {
    let row = S::as_mut_simd_f64s(row.as_flattened_mut()).0;
    let rows = S::as_mut_simd_f64s(rows.as_flattened_mut()).0;
    // A block has a whole number of vectors for every `S`.
    let in_block = TOGETHER / S::F64_LANES;
    let mut column = 0;
    while column < row.len() {
        if let Some([g0, g1]) = row[column..].first_chunk_mut::<2>() {
            let (mut a0, mut a1) = (*g0, *g1);
            for (first, turn) in others {
                let (s, tau) = (simd.splat_f64s(turn.s), simd.splat_f64s(turn.tau));
                let at = first * in_block + column;
                let Some([h0, h1]) = rows[at..].first_chunk_mut::<2>() else {
                    unreachable!("rows have the same length");
                };
                (a0, *h0) = turned(simd, a0, *h0, s, tau);
                (a1, *h1) = turned(simd, a1, *h1, s, tau);
            }
            (*g0, *g1) = (a0, a1);
            column += 2;
        } else {
            for (first, turn) in others {
                let (s, tau) = (simd.splat_f64s(turn.s), simd.splat_f64s(turn.tau));
                let (g, h) = (&mut row[column], &mut rows[first * in_block + column]);
                (*g, *h) = turned(simd, *g, *h, s, tau);
            }
            column += 1;
        }
    }
}

/// `g - s (h + g tau)` and `h + s (g - h tau)`
#[inline(always)]
fn turned<S: Simd>(
    simd: S,
    g: S::f64s,
    h: S::f64s,
    s: S::f64s,
    tau: S::f64s,
) -> (S::f64s, S::f64s) {
    let of_g = simd.add_f64s(h, simd.mul_f64s(g, tau));
    let of_h = simd.sub_f64s(g, simd.mul_f64s(h, tau));
    let new_g = simd.sub_f64s(g, simd.mul_f64s(s, of_g));
    (new_g, simd.add_f64s(h, simd.mul_f64s(s, of_h)))
}

/// All pairs of rows, one rotation after the other.
#[inline(always)]
fn one_by_one<S: Simd>(simd: S, m: &mut [Cells], vectors: &mut [Cells], n: usize) {
    let width = n.div_ceil(TOGETHER);
    let stride = width * TOGETHER;
    for p in 0..n {
        for q in p + 1..n {
            let cells = m.as_flattened_mut();
            let (pp, pq) = (p * stride + p, p * stride + q);
            let (qp, qq) = (q * stride + p, q * stride + q);
            let turn = turn_of(cells[pp], cells[qq], cells[qp]);
            let Some((turn, app, aqq)) = turn else {
                if cells[qp] != 0.0 {
                    (cells[pq], cells[qp]) = (0.0, 0.0);
                }
                continue;
            };
            for rows in [&mut *m, &mut *vectors] {
                let (upper, lower) = rows.split_at_mut(q * width);
                turn_with_all(simd, &mut upper[p * width..][..width], lower, &[(0, turn)]);
            }
            let cells = m.as_flattened_mut();
            (cells[pp], cells[pq], cells[qp], cells[qq]) = (app, 0.0, 0.0, aqq);
            for j in 0..n {
                cells[j * stride + p] = cells[p * stride + j];
                cells[j * stride + q] = cells[q * stride + j];
            }
        }
    }
}

/// Rotations of row `p` with up to [`TOGETHER`] rows from `first` on.
struct Turns {
    p: usize,
    first: usize,
    turns: [Option<Turn>; TOGETHER],
}

impl Turns {
    /// Turns the `columns`, counted in blocks, of all these rows.
    #[inline(always)]
    fn apply<S: Simd>(&self, simd: S, rows: &mut [Cells], width: usize, columns: Range<usize>) {
        let mut used = [(0, Turn { s: 0.0, tau: 0.0 }); TOGETHER];
        let mut count = 0;
        for (i, turn) in self.turns.iter().enumerate() {
            if let Some(turn) = turn {
                used[count] = (i * width, *turn);
                count += 1;
            }
        }
        let (upper, lower) = rows.split_at_mut(self.first * width);
        let row = &mut upper[self.p * width..][columns.clone()];
        turn_with_all(simd, row, &mut lower[columns.start..], &used[..count]);
    }
}

/// All pairs of rows of a symmetric matrix, several rotations at once.
#[inline(always)]
fn in_blocks<S: Simd>(simd: S, m: &mut [Cells], vectors: &mut [Cells], n: usize) {
    let width = n.div_ceil(TOGETHER);
    let stride = width * TOGETHER;
    let mut waiting: Vec<Turns> = Vec::with_capacity(WAITING * (width + 1));
    for p in 0..n {
        let mut app = m.as_flattened()[p * stride + p];
        for first in (p + 1..n).step_by(TOGETHER) {
            let count = TOGETHER.min(n - first);
            // Where these rows and columns meet. Column `p` is brought up to date at the end, and until
            // then row `p` has its cells.
            let cells = m.as_flattened();
            let mut of_p = [0.0; TOGETHER];
            of_p[..count].copy_from_slice(&cells[p * stride + first..][..count]);
            let mut meeting = [[0.0; TOGETHER]; TOGETHER];
            for (i, row) in meeting[..count].iter_mut().enumerate() {
                row[..count].copy_from_slice(&cells[(first + i) * stride + first..][..count]);
            }
            let mut turns = [None; TOGETHER];
            for q in 0..count {
                let Some((turn, new_app, aqq)) = turn_of(app, meeting[q][q], of_p[q]) else {
                    if of_p[q] != 0.0 {
                        of_p[q] = 0.0;
                    }
                    continue;
                };
                turns[q] = Some(turn);
                app = new_app;
                let row = std::slice::from_mut(&mut of_p);
                turn_with_all(simd, row, &mut meeting[q..], &[(0, turn)]);
                (of_p[q], meeting[q][q]) = (0.0, aqq);
                let turned = meeting[q];
                for (row, cell) in meeting.iter_mut().zip(turned) {
                    row[q] = cell;
                }
            }
            if turns.iter().any(Option::is_some) {
                let turns = Turns { p, first, turns };
                turns.apply(simd, m, width, 0..width);
                waiting.push(turns);
                copy_to_columns(m.as_flattened_mut(), n, stride, first, count);
            }
            let cells = m.as_flattened_mut();
            cells[p * stride + first..][..count].copy_from_slice(&of_p[..count]);
            for (i, row) in meeting[..count].iter().enumerate() {
                cells[(first + i) * stride + first..][..count].copy_from_slice(&row[..count]);
            }
        }
        let cells = m.as_flattened_mut();
        cells[p * stride + p] = app;
        for j in 0..n {
            cells[j * stride + p] = cells[p * stride + j];
        }
        if p % WAITING == WAITING - 1 || p == n - 1 {
            for start in (0..width).step_by(TILE) {
                for turns in &waiting {
                    turns.apply(simd, vectors, width, start..width.min(start + TILE));
                }
            }
            waiting.clear();
        }
    }
}

/// Copies the `count` rows from `first` on to the columns with the same numbers.
#[inline(always)]
fn copy_to_columns(cells: &mut [f64], n: usize, stride: usize, first: usize, count: usize) {
    let (upper, rest) = cells.split_at_mut(first * stride);
    let (rows, lower) = rest.split_at_mut(count * stride);
    let others = [(0, upper), (first + count, lower)];
    for (from, cells) in others {
        for (to, j) in cells.chunks_exact_mut(stride).zip(from..n) {
            for (row, to) in rows.chunks_exact(stride).zip(&mut to[first..first + count]) {
                *to = row[j];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One cell after the other, by row, as it is written in books.
    fn plain(a: &[f64], n: usize) -> (bool, Vec<f64>, Vec<f64>) {
        let (mut m, mut v) = (a.to_vec(), vec![0.0; n * n]);
        (0..n).for_each(|i| v[i * n + i] = 1.0);
        for _ in 0..100 {
            let pairs = (0..n).flat_map(|p| (p + 1..n).map(move |q| (p, q)));
            if pairs.clone().map(|(p, q)| m[p * n + q].abs()).sum::<f64>() == 0.0 {
                return (true, m, v);
            }
            for (p, q) in pairs {
                let apq = m[p * n + q];
                if apq == 0.0 {
                    continue;
                }
                let (app, aqq) = (m[p * n + p], m[q * n + q]);
                if apq.abs() <= f64::EPSILON * 1e-3 * (app.abs() + aqq.abs()) {
                    (m[p * n + q], m[q * n + p]) = (0.0, 0.0);
                    continue;
                }
                let theta = 0.5 * (aqq - app) / apq;
                let t = (1.0 / (theta.abs() + (1.0 + theta * theta).sqrt())).copysign(theta);
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let tau = s / (1.0 + c);
                let h = t * apq;
                m[p * n + p] = app - h;
                m[q * n + q] = aqq + h;
                (m[p * n + q], m[q * n + p]) = (0.0, 0.0);
                for j in (0..n).filter(|j| *j != p && *j != q) {
                    let (g, h) = (m[j * n + p], m[j * n + q]);
                    let (new_p, new_q) = (g - s * (h + g * tau), h + s * (g - h * tau));
                    (m[j * n + p], m[p * n + j]) = (new_p, new_p);
                    (m[j * n + q], m[q * n + j]) = (new_q, new_q);
                }
                for j in 0..n {
                    let (g, h) = (v[j * n + p], v[j * n + q]);
                    v[j * n + p] = g - s * (h + g * tau);
                    v[j * n + q] = h + s * (g - h * tau);
                }
            }
        }
        (false, m, v)
    }

    #[test]
    fn rotations_together_have_the_bits_of_one_after_the_other() {
        let mut state = 7_u64;
        let mut number = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        };
        for n in (0..24).chain([25, 27, 28, 29, 33, 40, 57, 80]) {
            for kind in 0..10 {
                let mut a = vec![0.0; n * n];
                for (i, j) in (0..n).flat_map(|i| (i..n).map(move |j| (i, j))) {
                    let same = f64::from(u8::from(i == j));
                    let x = match kind {
                        0 => number() + 3.0 * same,
                        1 => (number() * 4.0).round(),
                        2 => 0.3 + 0.7 * same,
                        3 => number() * same,
                        4 => number() * 10_f64.powi((i + j) as i32 - 20),
                        5 => f64::from(u8::from(i % 5 == j % 5)) * number(),
                        6 => -0.0 + same * 2.0,
                        7 if i == 0 && j + 1 == n => f64::NAN,
                        8 if i == 1 => f64::INFINITY,
                        _ => number() * 1e-3 + same,
                    };
                    (a[i * n + j], a[j * n + i]) = (x, x);
                }
                if kind == 9 {
                    // Rounding made it asymmetric.
                    for (at, cell) in a.iter_mut().enumerate().filter(|(at, _)| at % 3 == 0) {
                        *cell *= 1.0 + f64::EPSILON * (at % 2) as f64;
                    }
                }
                let bits = |cells: &mut dyn Iterator<Item = f64>| -> Vec<u64> {
                    let cells = cells.map(|x| if x.is_nan() { 0 } else { x.to_bits() });
                    cells.collect()
                };
                let turned = |a: &[f64]| -> Vec<f64> {
                    (0..n * n).map(|at| a[at % n * n + at / n]).collect()
                };
                let mut m = turned(&a);
                let (is_done, vectors) = make_diagonal(&mut m, n);
                let expected = plain(&a, n);
                let what = format!("{n} rows, kind {kind}");
                assert_eq!(is_done, expected.0, "{what}");
                let expected_m = turned(&expected.1);
                assert_eq!(
                    bits(&mut m.into_iter()),
                    bits(&mut expected_m.into_iter()),
                    "matrix, {what}"
                );
                let expected_v = turned(&expected.2);
                assert_eq!(
                    bits(&mut vectors.into_iter()),
                    bits(&mut expected_v.into_iter()),
                    "vectors, {what}"
                );
            }
        }
    }
}
