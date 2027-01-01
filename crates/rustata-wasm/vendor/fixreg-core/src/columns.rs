//! The columns of a regression, wherever they lie: in the row-major block of its own solve, or in
//! the blocks of regressions before it.

use std::ops::Range;

use crate::par::{dispatch_width, width};

/// Rows that [`Columns::tile`] puts together at once when the columns lie apart.
const TILE: usize = 128;

/// Columns that lie side by side in one row-major block.
#[derive(Clone, Copy)]
struct Run<'a> {
    block: &'a [f64],
    width: usize,
    /// Place of the first one in its block, and among all columns.
    at: usize,
    first: usize,
    len: usize,
}

/// Columns of `n` rows each, in the order of the regression.
#[derive(Clone)]
pub(crate) struct Columns<'a> {
    n: usize,
    len: usize,
    runs: Vec<Run<'a>>,
}

impl<'a> Columns<'a> {
    /// All `width` columns of a block.
    pub(crate) fn of_block(block: &'a [f64], width: usize) -> Columns<'a> {
        let n = block.len().checked_div(width).unwrap_or(0);
        Columns { n, len: width, runs: vec![Run { block, width, at: 0, first: 0, len: width }] }
    }

    /// `places`: the block of each column, the width of that block, and the column's place in it.
    pub(crate) fn new(n: usize, places: impl Iterator<Item = (&'a [f64], usize, usize)>) -> Columns<'a> {
        let mut all = Columns { n, len: 0, runs: Vec::new() };
        for (block, width, at) in places {
            debug_assert_eq!(block.len(), n * width);
            match all.runs.last_mut() {
                Some(run) if std::ptr::eq(run.block, block) && run.at + run.len == at => run.len += 1,
                _ => all.runs.push(Run { block, width, at, first: all.len, len: 1 }),
            }
            all.len += 1;
        }
        all
    }

    /// The columns `which` of these, in that order.
    pub(crate) fn select(&self, which: &[usize]) -> Columns<'a> {
        Columns::new(self.n, which.iter().map(|&j| self.place(j)))
    }

    fn place(&self, j: usize) -> (&'a [f64], usize, usize) {
        let run = self.runs.iter().find(|run| j < run.first + run.len).expect("a column of the regression");
        (run.block, run.width, run.at + j - run.first)
    }

    pub(crate) fn rows(&self) -> usize {
        self.n
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// The rows `range` of column `j`.
    pub(crate) fn column(&self, j: usize, range: Range<usize>) -> impl Iterator<Item = f64> + 'a {
        let (block, width, at) = self.place(j);
        block[range.start * width..range.end * width].iter().skip(at).step_by(width).copied()
    }

    /// Calls `f` with the values of row `i`, piece by piece, and the column that a piece starts at.
    #[inline(always)]
    pub(crate) fn pieces(&self, i: usize, mut f: impl FnMut(usize, &[f64])) {
        for run in &self.runs {
            let lo = i * run.width + run.at;
            f(run.first, &run.block[lo..lo + run.len]);
        }
    }

    /// The values of row `i`.
    pub(crate) fn row(&self, i: usize) -> impl Iterator<Item = f64> + '_ {
        self.runs.iter().flat_map(move |run| run.block[i * run.width + run.at..][..run.len].iter().copied())
    }

    /// How many rows to ask [`Columns::tile`] for at once.
    pub(crate) fn tile_rows(&self) -> usize {
        if self.is_block() { usize::MAX } else { TILE }
    }

    fn is_block(&self) -> bool {
        matches!(self.runs[..], [run] if run.len == run.width)
    }

    /// The rows `range` side by side, row-major. They are copied to `buffer` unless they lie so.
    pub(crate) fn tile<'t>(&self, range: Range<usize>, buffer: &'t mut Vec<f64>) -> &'t [f64]
    where
        'a: 't,
    {
        let r = self.len;
        if self.is_block() {
            return &self.runs[0].block[range.start * r..range.end * r];
        }
        buffer.resize(range.len() * r, 0.0);
        for run in &self.runs {
            dispatch_width!(run.len, false, copy(run, range.clone(), buffer, r));
        }
        buffer
    }

    /// Writes the rows `range`, every column `j` plus `shift[j]`, to the first places of rows of `r`
    /// values.
    pub(crate) fn shifted(&self, range: Range<usize>, shift: &[f64], to: &mut [f64], r: usize) {
        for run in &self.runs {
            dispatch_width!(run.len, false, copy_shifted(run, range.clone(), &shift[run.first..], to, r));
        }
    }

    /// Takes the fit of the coefficients `b` from the values `e` of the rows `range`, one column
    /// after the other.
    pub(crate) fn subtract_fit(&self, range: Range<usize>, b: &[f64], e: &mut [f64]) {
        for lo in range.clone().step_by(TILE) {
            let tile = lo..(lo + TILE).min(range.end);
            let e = &mut e[tile.start - range.start..tile.end - range.start];
            for run in &self.runs {
                dispatch_width!(run.len, false, subtract(run, tile.clone(), &b[run.first..run.first + run.len], e));
            }
        }
    }
}

impl Run<'_> {
    /// Its values, row by row.
    fn rows<const L: usize>(&self, range: Range<usize>) -> impl Iterator<Item = &[f64]> {
        let len = width::<L>(self.len);
        self.block[range.start * self.width..range.end * self.width].chunks_exact(self.width).map(move |row| &row[self.at..self.at + len])
    }
}

/// Copies the rows of `run` to their places in rows of `r` values.
fn copy<const L: usize, const _B: bool>(run: &Run, range: Range<usize>, to: &mut [f64], r: usize) {
    let len = width::<L>(run.len);
    for (to, from) in to.chunks_exact_mut(r).zip(run.rows::<L>(range)) {
        to[run.first..run.first + len].copy_from_slice(from);
    }
}

fn copy_shifted<const L: usize, const _B: bool>(run: &Run, range: Range<usize>, shift: &[f64], to: &mut [f64], r: usize) {
    let shift = &shift[..width::<L>(run.len)];
    for (to, from) in to.chunks_exact_mut(r).zip(run.rows::<L>(range)) {
        for ((to, x), m) in to[run.first..].iter_mut().zip(from).zip(shift) {
            *to = x + m;
        }
    }
}

fn subtract<const L: usize, const _B: bool>(run: &Run, range: Range<usize>, b: &[f64], e: &mut [f64]) {
    let b = &b[..width::<L>(run.len)];
    for (e, x) in e.iter_mut().zip(run.rows::<L>(range)) {
        let mut left = *e;
        for (b, x) in b.iter().zip(x) {
            left -= b * x;
        }
        *e = left;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn columns_from_several_blocks_read_as_one() {
        let (n, wide) = (TILE + 5, 4);
        let a: Vec<f64> = (0..n * wide).map(|v| v as f64).collect();
        let b: Vec<f64> = (0..n).map(|v| -(v as f64)).collect();
        // Two columns side by side, one from the other block, one alone, one twice.
        let places = [(&a[..], wide, 1), (&a, wide, 2), (&b, 1, 0), (&a, wide, 0), (&a, wide, 0)];
        let all = Columns::new(n, places.into_iter());
        assert_eq!((all.rows(), all.len(), all.runs.len()), (n, 5, 4));
        let want = |i: usize| places.map(|(block, width, at)| block[i * width + at]);
        let mut buffer = Vec::new();
        for i in 0..n {
            assert!(all.row(i).eq(want(i)));
            let mut seen = Vec::new();
            all.pieces(i, |first, values| {
                assert_eq!(first, seen.len());
                seen.extend_from_slice(values);
            });
            assert_eq!(seen, want(i));
        }
        assert_eq!(all.tile(7..9, &mut buffer), [want(7), want(8)].concat());
        assert!((0..5).all(|j| all.column(j, 4..9).eq((4..9).map(|i| want(i)[j]))));
        let b = [0.3, -1.7, 0.01, 2.9, 1e-9];
        let mut e: Vec<f64> = (3..n).map(|i| i as f64 / 7.0).collect();
        all.subtract_fit(3..n, &b, &mut e);
        for (e, i) in e.iter().zip(3..n) {
            assert_eq!(e.to_bits(), want(i).iter().zip(b).fold(i as f64 / 7.0, |e, (x, b)| e - b * x).to_bits());
        }
        let some = all.select(&[4, 2, 0, 1]);
        assert_eq!(some.row(3).collect::<Vec<_>>(), [4, 2, 0, 1].map(|j| want(3)[j]));
        // A whole block is read where it lies.
        let block = Columns::of_block(&a, wide);
        assert!(std::ptr::eq(block.tile(0..n, &mut buffer), &a[..]));
        assert_eq!((block.tile_rows(), some.tile_rows()), (usize::MAX, TILE));
        assert_eq!(block.select(&[1, 2]).runs.len(), 1);
        assert_eq!(block.select(&[1, 2]).tile(2..3, &mut buffer), &a[2 * wide + 1..2 * wide + 3]);
    }
}
