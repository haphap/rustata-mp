//! Sums of products of the rows of a table with rows some periods earlier, with the bits of a plain
//! loop over the pairs in their order.

use faer::traits::pulp::{Arch, Simd, WithSimd};

/// Numbers side by side in one vector.
const LANES: usize = 4;
/// Pairs that are added to a tile at once: their rows stay in the nearest cache.
const ROWS: usize = 128;
/// Fewer columns are added so quickly that a search for zeros does not pay.
const MANY: usize = 24;
/// The table is kept as lists of its cells if at most one column in this many is not zero.
const COLUMNS_PER_CELL: usize = 8;

/// The pairs of the rows `late + k` and `early + k` for `k < len`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PairRun {
    pub late: usize,
    pub early: usize,
    pub len: usize,
}

/// A symmetric matrix that sums products of the rows of a table.
pub struct LagSums {
    columns: usize,
    /// Vectors in a row.
    width: usize,
    table: Table,
    /// The upper triangle, by rows.
    sums: Vec<[f64; LANES]>,
}

enum Table {
    /// The rows, filled up with zeros.
    Full(Vec<[f64; LANES]>),
    Listed(Lists),
}

/// The cells of a table that are not zero, such as those of the levels of a factor: only they add
/// something to a sum.
struct Lists {
    /// The column and the value, by row.
    cells: Vec<(u32, f64)>,
    /// Where the cells of each row begin, and the end of the last one.
    starts: Vec<usize>,
}

impl Lists {
    /// `None` if that saves no time, or if a zero might meet an infinite or missing value.
    fn new(table: &[f64], columns: usize) -> Option<Self> {
        if columns < MANY {
            return None;
        }
        let mut lists = Self {
            cells: Vec::new(),
            starts: vec![0],
        };
        // The work for a row grows with the square of its cells.
        let square = |cells: usize| (cells as u64).pow(2);
        let mut spare = (table.len() / columns) as u64 * square(columns / COLUMNS_PER_CELL);
        for row in table.chunks_exact(columns) {
            let first = lists.cells.len();
            let known = (0..).zip(row).filter(|(_, x)| **x != 0.0);
            lists.cells.extend(known.map(|(column, x)| (column, *x)));
            let cells = &lists.cells[first..];
            spare = spare.checked_sub(square(cells.len()))?;
            if !cells.iter().all(|(_, x)| x.is_finite()) {
                return None;
            }
            lists.starts.push(lists.cells.len());
        }
        Some(lists)
    }

    fn row(&self, row: usize) -> &[(u32, f64)] {
        &self.cells[self.starts[row]..self.starts[row + 1]]
    }

    fn add_squares(&self, sums: &mut [f64], stride: usize) {
        for row in 0..self.starts.len() - 1 {
            let cells = self.row(row);
            for (nth, &(a, x)) in cells.iter().enumerate() {
                let sums = &mut sums[a as usize * stride..][..stride];
                for &(b, y) in &cells[nth..] {
                    sums[b as usize] += x * y;
                }
            }
        }
    }

    fn add_pairs(&self, weight: f64, pairs: &[PairRun], sums: &mut [f64], stride: usize) {
        // The columns where one of the rows has a cell, and both values.
        let mut both: Vec<(usize, f64, f64)> = Vec::new();
        let rows = pairs
            .iter()
            .flat_map(|run| (0..run.len).map(move |k| (run.late + k, run.early + k)));
        for (late, early) in rows {
            both.clear();
            let (mut x, mut y) = (self.row(late), self.row(early));
            while let Some(column) = x
                .first()
                .into_iter()
                .chain(y.first())
                .map(|cell| cell.0)
                .min()
            {
                let value = |cells: &mut &[(u32, f64)]| match cells.split_first() {
                    Some((&(at, value), rest)) if at == column => {
                        *cells = rest;
                        value
                    }
                    _ => 0.0,
                };
                both.push((column as usize, value(&mut x), value(&mut y)));
            }
            for (nth, &(a, xa, ya)) in both.iter().enumerate() {
                let sums = &mut sums[a * stride..][..stride];
                for &(b, xb, yb) in &both[nth..] {
                    sums[b] += weight * (xa * yb + ya * xb);
                }
            }
        }
    }
}

impl LagSums {
    /// `table` has `columns` numbers in each row, one row after the other. The sums begin at zero.
    #[must_use]
    pub fn new(table: &[f64], columns: usize) -> Self {
        let width = columns.div_ceil(LANES);
        let full = || {
            let rows = table.len().checked_div(columns).unwrap_or(0);
            let mut padded = vec![[0.0; LANES]; rows * width];
            let from = table.chunks_exact(columns.max(1));
            for (to, from) in padded.chunks_exact_mut(width.max(1)).zip(from) {
                to.as_flattened_mut()[..columns].copy_from_slice(from);
            }
            padded
        };
        Self {
            columns,
            width,
            table: match Lists::new(table, columns) {
                Some(lists) => Table::Listed(lists),
                None => Table::Full(full()),
            },
            sums: vec![[0.0; LANES]; width * width * LANES],
        }
    }

    /// Adds `x x'` for one row `x` after the other.
    pub fn add_squares(&mut self) {
        match &self.table {
            Table::Listed(lists) => {
                lists.add_squares(self.sums.as_flattened_mut(), self.width * LANES);
            }
            Table::Full(table) => {
                let all = PairRun {
                    late: 0,
                    early: 0,
                    len: table.len().checked_div(self.width).unwrap_or(0),
                };
                add::<true>(self.width, table, 1.0, &[all], &mut self.sums);
            }
        }
    }

    /// Adds `weight (x y' + y x')` for one pair of a row `x` and an earlier one `y` after the other.
    pub fn add_pairs(&mut self, weight: f64, pairs: &[PairRun]) {
        match &self.table {
            Table::Listed(lists) => {
                let sums = self.sums.as_flattened_mut();
                lists.add_pairs(weight, pairs, sums, self.width * LANES);
            }
            Table::Full(table) => add::<false>(self.width, table, weight, pairs, &mut self.sums),
        }
    }

    /// The whole matrix. A sum below the diagonal has the same terms as the one above it.
    #[must_use]
    pub fn finish(self) -> Vec<f64> {
        let (q, stride) = (self.columns, self.width * LANES);
        let sums = self.sums.as_flattened();
        let cell = |at: usize| {
            let (a, b) = (at / q, at % q);
            sums[a.min(b) * stride + a.max(b)]
        };
        (0..q * q).map(cell).collect()
    }
}

#[inline(never)]
fn add<const SQUARES: bool>(
    width: usize,
    table: &[[f64; LANES]],
    weight: f64,
    pairs: &[PairRun],
    sums: &mut [[f64; LANES]],
) {
    Arch::new().dispatch(AddPairs::<SQUARES> {
        width,
        table,
        weight,
        pairs,
        sums,
    });
}

struct AddPairs<'a, const SQUARES: bool> {
    width: usize,
    table: &'a [[f64; LANES]],
    weight: f64,
    pairs: &'a [PairRun],
    sums: &'a mut [[f64; LANES]],
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl<const SQUARES: bool> WithSimd for AddPairs<'_, SQUARES> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let mut block: Vec<PairRun> = Vec::with_capacity(self.pairs.len().min(ROWS));
        let mut room = ROWS;
        for &run in self.pairs {
            let mut left = run;
            while left.len > 0 {
                let len = left.len.min(room);
                block.push(PairRun { len, ..left });
                left.late += len;
                left.early += len;
                left.len -= len;
                room -= len;
                if room == 0 {
                    add_block::<SQUARES>(self.width, self.table, self.weight, &block, self.sums);
                    block.clear();
                    room = ROWS;
                }
            }
        }
        add_block::<SQUARES>(self.width, self.table, self.weight, &block, self.sums);
    }
}

#[inline(always)]
fn add_block<const SQUARES: bool>(
    width: usize,
    table: &[[f64; LANES]],
    weight: f64,
    pairs: &[PairRun],
    sums: &mut [[f64; LANES]],
) {
    for a in 0..width {
        let mut b = a;
        while b + 2 <= width {
            add_tile::<2, SQUARES>(width, table, weight, pairs, sums, [a, b]);
            b += 2;
        }
        if b < width {
            add_tile::<1, SQUARES>(width, table, weight, pairs, sums, [a, b]);
        }
    }
}

/// The sums of the columns in vector `a` with those in the `V` vectors from `b` on.
#[inline(always)]
fn add_tile<const V: usize, const SQUARES: bool>(
    width: usize,
    table: &[[f64; LANES]],
    weight: f64,
    pairs: &[PairRun],
    sums: &mut [[f64; LANES]],
    [a, b]: [usize; 2],
) {
    let mut tile = [[[0.0; LANES]; V]; LANES];
    for (line, cells) in tile.iter_mut().enumerate() {
        cells.copy_from_slice(&sums[(a * LANES + line) * width + b..][..V]);
    }
    for run in pairs {
        let rows = |first: usize| table[first * width..][..run.len * width].chunks_exact(width);
        for (x, y) in rows(run.late).zip(rows(run.early)) {
            let (xa, ya) = (&x[a], &y[a]);
            let (xb, yb): (&[_], &[_]) = (&x[b..][..V], &y[b..][..V]);
            for line in 0..LANES {
                for v in 0..V {
                    for lane in 0..LANES {
                        tile[line][v][lane] += if SQUARES {
                            xa[line] * xb[v][lane]
                        } else {
                            weight * (xa[line] * yb[v][lane] + ya[line] * xb[v][lane])
                        };
                    }
                }
            }
        }
    }
    for (line, cells) in tile.iter().enumerate() {
        sums[(a * LANES + line) * width + b..][..V].copy_from_slice(cells);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(at: usize) -> f64 {
        ((at * 7919) % 1_013) as f64 / 17.0 - 29.0
    }

    /// Two factors and a variable: three cells in each row.
    fn dummies(rows: usize) -> Vec<f64> {
        let cell = |at: usize| {
            let (row, column) = (at / 30, at % 30);
            let is_known = [row / 7 % 11, 11 + row % 7, 29].contains(&column);
            if is_known { value(at) } else { -0.0 }
        };
        (0..rows * 30).map(cell).collect()
    }

    fn assert_plain_sums(table: &[f64], q: usize) {
        let n = table.len().checked_div(q).unwrap_or(0);
        let mut pairs = vec![];
        for (late, early) in [(1, 0), (40, 7), (170, 169), (299, 0)] {
            if late < n {
                let len = (n - late).min(140);
                pairs.push(PairRun { late, early, len });
            }
        }
        pairs.push(PairRun {
            late: 0,
            early: 0,
            len: 0,
        });
        let mut expected = vec![0.0; q * q];
        let mut sums = LagSums::new(table, q);
        sums.add_squares();
        for x in table.chunks(q.max(1)) {
            for (at, cell) in expected.iter_mut().enumerate() {
                *cell += x[at / q] * x[at % q];
            }
        }
        for weight in [0.9, 0.3] {
            sums.add_pairs(weight, &pairs);
            for run in &pairs {
                for k in 0..run.len {
                    let (x, y) = (&table[(run.late + k) * q..], &table[(run.early + k) * q..]);
                    for (at, cell) in expected.iter_mut().enumerate() {
                        let (a, b) = (at / q, at % q);
                        *cell += weight * (x[a] * y[b] + y[a] * x[b]);
                    }
                }
            }
        }
        let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&sums.finish()),
            bits(&expected),
            "{n} rows, {q} columns"
        );
    }

    #[test]
    fn sums_have_the_bits_of_a_loop_over_the_pairs() {
        for n in [0, 1, 2, 127, 128, 300] {
            for q in [0, 1, 2, 3, 4, 5, 8, 9, 13, 30] {
                assert_plain_sums(&(0..n * q).map(value).collect::<Vec<_>>(), q);
            }
            assert_plain_sums(&dummies(n), 30);
        }
    }

    #[test]
    fn only_tables_with_many_zeros_are_listed() {
        let is_listed = |table: &[f64]| Lists::new(table, 30).is_some();
        let mut table = dummies(300);
        assert!(is_listed(&table));
        // A zero has no part in a sum, but next to these it has.
        for wrong in [f64::INFINITY, f64::NAN] {
            table[29] = wrong;
            assert!(!is_listed(&table));
        }
        assert!(!is_listed(&(0..9_000).map(value).collect::<Vec<_>>()));
        assert!(Lists::new(&dummies(300)[..20], 20).is_none());
    }
}
