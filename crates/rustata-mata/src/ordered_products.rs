//! Matrix products whose cells are the sums of a plain loop over the rows, bit for bit.
//!
//! `faer` adds with fused instructions and in blocks, so it rounds differently from the loops of the
//! estimators. Here every cell adds one rounded product after the other in the order of the rows.
//! Only the order of the cells changes: a group of cells that fits into the registers takes a block
//! of rows at once, so that a large matrix does not go through the cache for every row.

use std::ops::Range;

use faer::traits::pulp::bytemuck::{cast_slice, cast_slice_mut};
use faer::traits::pulp::{Arch, Simd, WithSimd};

/// Rows that a group of cells takes at once: as many as leave their part of `y` in the first cache.
const BLOCK_ROWS: usize = 32;

/// Vectors of cells that stay in registers at once. The processor starts two additions in a cycle
/// and needs four cycles for each, so with fewer it would wait for the last sum of the same cell.
const TILE: usize = 8;

/// A matrix in a slice: the entry of row `r` and column `c` is at `r * row + c * col`.
#[derive(Clone, Copy)]
pub struct Table<'a> {
    data: &'a [f64],
    cols: usize,
    row: usize,
    col: usize,
}

impl<'a> Table<'a> {
    /// Rows of `cols` entries, one after the other.
    #[must_use]
    pub fn rows(data: &'a [f64], cols: usize) -> Self {
        Self {
            data,
            cols,
            row: cols,
            col: 1,
        }
    }

    /// The columns `columns` of rows of `row` entries, one after the other.
    #[must_use]
    pub fn columns(data: &'a [f64], row: usize, columns: Range<usize>) -> Self {
        Self {
            data: data.get(columns.start..).unwrap_or_default(),
            cols: columns.len(),
            row,
            col: 1,
        }
    }

    /// `row` again and again.
    #[must_use]
    pub const fn repeated(row: &'a [f64]) -> Self {
        Self {
            data: row,
            cols: row.len(),
            row: 0,
            col: 1,
        }
    }

    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Some of the columns.
    #[must_use]
    pub fn part(&self, columns: Range<usize>) -> Self {
        Self {
            data: self
                .data
                .get(columns.start * self.col..)
                .unwrap_or_default(),
            cols: columns.len(),
            ..*self
        }
    }

    /// Row `r` of a table whose rows are in one piece, so of any but [`Self::transposed`].
    #[inline(always)]
    #[must_use]
    pub fn row(&self, r: usize) -> &'a [f64] {
        debug_assert_eq!(self.col, 1);
        &self.data[r * self.row..][..self.cols]
    }

    /// Row `r`, copied to `buffer` if it is not in one piece.
    #[inline(always)]
    pub fn at<'s>(&self, r: usize, buffer: &'s mut [f64]) -> &'s [f64]
    where
        'a: 's,
    {
        let row = &self.data[r * self.row..];
        if self.col == 1 {
            return &row[..self.cols];
        }
        let buffer = &mut buffer[..self.cols];
        for (to, from) in buffer.iter_mut().zip(row.iter().step_by(self.col)) {
            *to = *from;
        }
        buffer
    }

    /// The transpose of `rows` rows of `cols` entries.
    #[must_use]
    pub fn transposed(data: &'a [f64], rows: usize, cols: usize) -> Self {
        Self {
            data,
            cols: rows,
            row: 1,
            col: cols,
        }
    }
}

/// The cells of a product to compute, by row `a` and column `c`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cells {
    All,
    /// `c <= a`
    Lower,
    /// `c >= a`
    Upper,
}

impl Cells {
    /// The columns to compute in row `a`, of `cols`.
    #[must_use]
    pub fn columns(self, a: usize, cols: usize) -> Range<usize> {
        match self {
            Self::All => 0..cols,
            Self::Lower => 0..cols.min(a + 1),
            Self::Upper => a.min(cols)..cols,
        }
    }
}

/// Writes the factors of some rows, from the row of its first argument on.
pub type Factors<'a> = &'a (dyn Fn(usize, &mut [f64]) + Sync);

/// The rows `a` of the matrix `x' diag(f) y`, a sum over `rows` rows of `x` and `y`. They are added to
/// `out`, where each has `stride` numbers.
pub struct RowRange<'a> {
    pub rows: usize,
    pub x: Table<'a>,
    pub f: Factors<'a>,
    pub y: Table<'a>,
    pub cells: Cells,
    pub a: Range<usize>,
    pub out: &'a mut [f64],
    pub stride: usize,
    /// Whether a cell adds up `x_ra (f_r y_rc)` instead of `(f_r x_ra) y_rc`: for the transpose of a
    /// product.
    pub is_turned: bool,
}

impl RowRange<'_> {
    /// `out[a * stride + c] += (f_r x_ra) y_rc` for one row `r` after the other.
    #[inline(never)]
    pub fn add(self) {
        Arch::new().dispatch(self);
    }
}

/// Adds up `R` rows of the product at `C` vectors of cells, which stay in registers. A row of `sums`
/// and of `y` has `width` vectors, a row of `factors` has `tiled` numbers.
#[inline(always)]
fn add_tile<S: Simd, const R: usize, const C: usize>(
    simd: S,
    (factors, tiled): (&[f64], usize),
    y: &[S::f64s],
    sums: &mut [S::f64s],
    width: usize,
) {
    let mut now = [[simd.splat_f64s(0.0); C]; R];
    for (now, sums) in now.iter_mut().zip(sums.chunks(width)) {
        now.copy_from_slice(&sums[..C]);
    }
    for (f, y) in factors.chunks(tiled).zip(y.chunks(width)) {
        let f: &[f64; R] = f.first_chunk().expect("R rows are left");
        let y: &[S::f64s; C] = y.first_chunk().expect("C vectors are left");
        for (now, &f) in now.iter_mut().zip(f) {
            let f = simd.splat_f64s(f);
            for (now, &y) in now.iter_mut().zip(y) {
                *now = simd.add_f64s(*now, simd.mul_f64s(f, y));
            }
        }
    }
    for (now, sums) in now.iter().zip(sums.chunks_mut(width)) {
        sums[..C].copy_from_slice(now);
    }
}

/// `WithSimd` selects the instruction set that everything inlined here is compiled for.
impl WithSimd for RowRange<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let Self { x, y, cells, .. } = self;
        // The cells and a block of `y`. Their rows are filled up to whole vectors, and there are
        // rows of cells for whole tiles.
        let width = y.cols.div_ceil(S::F64_LANES);
        let filled = width * S::F64_LANES;
        let tiled = self.a.len().next_multiple_of(TILE);
        let mut sums = vec![simd.splat_f64s(0.0); tiled * width];
        let block_rows = BLOCK_ROWS.min(self.rows);
        let mut block = vec![simd.splat_f64s(0.0); block_rows * width];
        // `f_r x_ra` for a block of rows.
        let mut factors = vec![0.0; block_rows * tiled];
        let mut own = [0.0; BLOCK_ROWS];
        for (k, out) in self.out.chunks(self.stride).take(self.a.len()).enumerate() {
            let sums = &mut cast_slice_mut(&mut sums)[k * filled..];
            let columns = cells.columns(self.a.start + k, y.cols);
            sums[columns.clone()].copy_from_slice(&out[columns]);
        }

        for start in (0..self.rows).step_by(BLOCK_ROWS) {
            let rows = BLOCK_ROWS.min(self.rows - start);
            let values: &mut [f64] = cast_slice_mut(&mut block);
            for (k, row) in values.chunks_exact_mut(filled).take(rows).enumerate() {
                let from = &y.data[(start + k) * y.row..];
                if y.col == 1 {
                    row[..y.cols].copy_from_slice(&from[..y.cols]);
                } else {
                    for (v, from) in row[..y.cols].iter_mut().zip(from.iter().step_by(y.col)) {
                        *v = *from;
                    }
                }
            }
            let factors = &mut factors[..rows * tiled];
            (self.f)(start, &mut own[..rows]);
            if self.is_turned {
                for (row, f) in block.chunks_exact_mut(width).zip(&mut own[..rows]) {
                    let f = simd.splat_f64s(std::mem::replace(f, 1.0));
                    row.iter_mut().for_each(|v| *v = simd.mul_f64s(f, *v));
                }
            }
            for ((k, row), f) in factors.chunks_exact_mut(tiled).enumerate().zip(own) {
                let row = &mut row[..self.a.len()];
                let from = &x.data[(start + k) * x.row + self.a.start * x.col..];
                if x.col == 1 {
                    row.iter_mut().zip(from).for_each(|(to, x)| *to = f * x);
                } else {
                    let from = from.iter().step_by(x.col);
                    row.iter_mut().zip(from).for_each(|(to, x)| *to = f * x);
                }
            }

            let mut at = 0;
            while at < width {
                let vectors = match width - at {
                    8.. => 8,
                    4.. => 4,
                    2.. => 2,
                    _ => 1,
                };
                let here = at * S::F64_LANES..(at + vectors) * S::F64_LANES;
                for k in (0..self.a.len()).step_by(TILE / vectors) {
                    let first = self.a.start + k;
                    let last = self.a.end.min(first + TILE / vectors) - 1;
                    if cells.columns(first, y.cols).start >= here.end
                        || cells.columns(last, y.cols).end <= here.start
                    {
                        continue;
                    }
                    let factors = (&factors[k..], tiled);
                    let (y, sums) = (&block[at..], &mut sums[k * width + at..]);
                    match vectors {
                        8 => add_tile::<S, 1, 8>(simd, factors, y, sums, width),
                        4 => add_tile::<S, 2, 4>(simd, factors, y, sums, width),
                        2 => add_tile::<S, 4, 2>(simd, factors, y, sums, width),
                        _ => add_tile::<S, 8, 1>(simd, factors, y, sums, width),
                    }
                }
                at += vectors;
            }
        }

        let sums: &[f64] = cast_slice(&sums);
        let rows = self.out.chunks_mut(self.stride).zip(sums.chunks(filled));
        for (k, (out, sums)) in rows.take(self.a.len()).enumerate() {
            let columns = cells.columns(self.a.start + k, y.cols);
            out[columns.clone()].copy_from_slice(&sums[columns]);
        }
    }
}
