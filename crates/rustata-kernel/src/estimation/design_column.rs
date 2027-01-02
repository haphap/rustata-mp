//! Columns of a design matrix that are zero on most rows.
//!
//! A factor term has one column per cell, and a row has a value in only one of them. Written out,
//! 50 dummies on 2 million rows are 800 MB that every pass over the design reads again. [`CellRows`]
//! holds a term as one list of rows per cell (4 bytes per row for the whole term). A reader gets the
//! rows `lo..hi` of a column in a small buffer that stays in the cache, so it computes with the same
//! values in the same order as with a stored column.

use super::design_scratch::Packed;
use super::ols_panel::{Column, Input};
use std::ops::Index;
use std::sync::{Arc, OnceLock};

/// The rows of every cell of a factor term, ascending, and the value of the column at each of them.
#[derive(Debug)]
pub(crate) struct CellRows {
    /// `rows[starts[c]..starts[c + 1]]` are the rows of cell `c`.
    starts: Vec<usize>,
    rows: Vec<u32>,
    /// Aligned with `rows`; empty if every value is 1.
    values: Vec<f64>,
    n_rows: usize,
}

impl CellRows {
    /// The cell of a row that no column of the term covers.
    pub(crate) const NO_CELL: u32 = u32::MAX;

    /// Groups the rows by `cell_of_row`. `value` gives the value of a row; without it, it is 1.
    pub(crate) fn new(
        cell_of_row: &[u32],
        n_cells: usize,
        value: Option<&dyn Fn(usize) -> f64>,
    ) -> Self {
        let mut starts = vec![0usize; n_cells + 1];
        for &cell in cell_of_row.iter().filter(|&&cell| cell != Self::NO_CELL) {
            starts[cell as usize + 1] += 1;
        }
        for cell in 0..n_cells {
            starts[cell + 1] += starts[cell];
        }
        let mut next = starts.clone();
        let mut rows = vec![0u32; starts[n_cells]];
        for (row, &cell) in cell_of_row.iter().enumerate() {
            if cell != Self::NO_CELL {
                let place = &mut next[cell as usize];
                rows[*place] = row as u32;
                *place += 1;
            }
        }
        let values = value.map_or_else(Vec::new, |value| {
            rows.iter().map(|&row| value(row as usize)).collect()
        });
        Self {
            starts,
            rows,
            values,
            n_rows: cell_of_row.len(),
        }
    }

    pub(crate) fn count(&self, cell: usize) -> usize {
        self.starts[cell + 1] - self.starts[cell]
    }
}

/// The column of one cell of a factor term: zero except on the rows of the cell.
#[derive(Debug, Clone)]
pub struct CellColumn {
    term: Arc<CellRows>,
    cell: usize,
    written_out: OnceLock<Vec<f64>>,
}

impl CellColumn {
    pub(crate) fn new(term: Arc<CellRows>, cell: usize) -> Self {
        Self {
            term,
            cell,
            written_out: OnceLock::new(),
        }
    }

    /// The rows of the cell and their values (empty if they are all 1).
    fn listed(&self) -> (&[u32], &[f64]) {
        let term = &*self.term;
        let range = term.starts[self.cell]..term.starts[self.cell + 1];
        let values = term.values.get(range.clone()).unwrap_or(&[]);
        (&term.rows[range], values)
    }

    /// The whole column, written out at the first call.
    pub(crate) fn whole(&self) -> &[f64] {
        self.written_out.get_or_init(|| {
            let mut out = vec![0.0; self.term.n_rows];
            let (rows, values) = self.listed();
            for_each_listed(rows, values, |row, value| out[row] = value);
            out
        })
    }

    pub(crate) fn into_whole(self) -> Vec<f64> {
        self.whole();
        self.written_out.into_inner().expect("just written")
    }

    #[cfg(test)]
    pub(crate) fn is_written_out(&self) -> bool {
        self.written_out.get().is_some()
    }
}

/// Calls `f(row, value)` for the listed rows; no `values` means that they are all 1.
#[inline]
pub(crate) fn for_each_listed(rows: &[u32], values: &[f64], mut f: impl FnMut(usize, f64)) {
    if values.is_empty() {
        for &row in rows {
            f(row as usize, 1.0);
        }
    } else {
        for (&row, &value) in rows.iter().zip(values) {
            f(row as usize, value);
        }
    }
}

/// A column that a pass over the design reads part by part.
pub(crate) trait DesignColumn<'a>: Copy + Sync + From<&'a [f64]> {
    fn n_rows(self) -> usize;

    fn panel(self) -> Option<Packed<'a>> {
        None
    }

    /// A slice that already exists, without expanding cells or packed columns.
    fn stored(self) -> Option<&'a [f64]> {
        None
    }

    /// The whole column as a slice; a [`CellColumn`] writes it out.
    fn whole(self) -> &'a [f64];

    /// The rows of `lo..hi` that are not zero with their values, if the column is kept as such a list.
    fn listed(self, lo: usize, hi: usize) -> Option<(&'a [u32], &'a [f64])>;

    /// The column for a pass over `lo..hi` only, where [`Self::listed`] then has less to search.
    fn within(self, lo: usize, hi: usize) -> Self;

    /// The values of the rows `lo..hi`, in `buffer` if they are not stored.
    #[inline]
    fn part<'b>(self, lo: usize, hi: usize, buffer: &'b mut Vec<f64>) -> &'b [f64]
    where
        'a: 'b,
    {
        if let Some(input) = self.panel() {
            return input.part(lo, hi, buffer);
        }
        let Some((rows, values)) = self.listed(lo, hi) else {
            return &self.whole()[lo..hi];
        };
        buffer.clear();
        buffer.resize(hi - lo, 0.0);
        for_each_listed(rows, values, |row, value| buffer[row - lo] = value);
        buffer
    }

    /// Calls `f(row, value)` for `rows`, which ascend, or for every row.
    #[inline]
    fn for_each_value(self, rows: Option<&[u32]>, mut f: impl FnMut(usize, f64)) {
        let n = self.n_rows();
        if let Some(input) = self.panel() {
            match rows {
                Some(rows) => rows
                    .iter()
                    .for_each(|&row| f(row as usize, input.at(row as usize))),
                None => (0..n).for_each(|i| f(i, input.at(i))),
            }
            return;
        }
        let Some((listed, values)) = self.listed(0, n) else {
            let all = self.whole();
            match rows {
                None => all.iter().enumerate().for_each(|(i, &v)| f(i, v)),
                Some(rows) => rows.iter().for_each(|&i| f(i as usize, all[i as usize])),
            }
            return;
        };
        let value = |place: usize| values.get(place).copied().unwrap_or(1.0);
        match rows {
            None => {
                let mut from = 0;
                for (place, &row) in listed.iter().enumerate() {
                    let row = row as usize;
                    (from..row).for_each(|i| f(i, 0.0));
                    f(row, value(place));
                    from = row + 1;
                }
                (from..n).for_each(|i| f(i, 0.0));
            }
            Some(rows) => {
                let mut place = 0;
                for &row in rows {
                    while listed.get(place).is_some_and(|&next| next < row) {
                        place += 1;
                    }
                    let is_listed = listed.get(place) == Some(&row);
                    f(row as usize, if is_listed { value(place) } else { 0.0 });
                }
            }
        }
    }

    #[inline]
    fn at(self, row: usize) -> f64 {
        if let Some(input) = self.panel() {
            return input.at(row);
        }
        match self.listed(row, row + 1) {
            None => self.whole()[row],
            Some(([], _)) => 0.0,
            Some((_, values)) => values.first().copied().unwrap_or(1.0),
        }
    }
}

impl<'a> DesignColumn<'a> for &'a [f64] {
    #[inline]
    fn stored(self) -> Option<&'a [f64]> {
        Some(self)
    }

    #[inline]
    fn n_rows(self) -> usize {
        self.len()
    }

    #[inline]
    fn whole(self) -> &'a [f64] {
        self
    }

    #[inline]
    fn listed(self, _: usize, _: usize) -> Option<(&'a [u32], &'a [f64])> {
        None
    }

    #[inline]
    fn within(self, _: usize, _: usize) -> Self {
        self
    }
}

/// A stored column or one cell of a factor term.
#[derive(Clone, Copy)]
pub(crate) enum ColumnRef<'a> {
    Stored(&'a [f64]),
    Stream(&'a Column<'a>),
    Cell {
        column: &'a CellColumn,
        rows: &'a [u32],
        values: &'a [f64],
    },
}

impl<'a> From<&'a [f64]> for ColumnRef<'a> {
    fn from(values: &'a [f64]) -> Self {
        Self::Stored(values)
    }
}

impl<'a> From<&'a CellColumn> for ColumnRef<'a> {
    fn from(column: &'a CellColumn) -> Self {
        let (rows, values) = column.listed();
        Self::Cell {
            column,
            rows,
            values,
        }
    }
}

impl<'a> DesignColumn<'a> for ColumnRef<'a> {
    #[inline]
    fn stored(self) -> Option<&'a [f64]> {
        match self {
            Self::Stored(s) => Some(s),
            _ => None,
        }
    }

    #[inline]
    fn panel(self) -> Option<Packed<'a>> {
        if let Self::Stream(column) = self {
            Some(column.input)
        } else {
            None
        }
    }

    #[inline]
    fn n_rows(self) -> usize {
        match self {
            Self::Stored(values) => values.len(),
            Self::Stream(column) => column.input.len(),
            Self::Cell { column, .. } => column.term.n_rows,
        }
    }

    #[inline]
    fn whole(self) -> &'a [f64] {
        match self {
            Self::Stored(values) => values,
            Self::Stream(column) => column.whole(),
            Self::Cell { column, .. } => column.whole(),
        }
    }

    #[inline]
    fn listed(self, lo: usize, hi: usize) -> Option<(&'a [u32], &'a [f64])> {
        match self {
            Self::Stored(_) | Self::Stream(_) => None,
            Self::Cell { rows, values, .. } => {
                let from = rows.partition_point(|&row| (row as usize) < lo);
                let rows = &rows[from..];
                let past = rows.iter().position(|&row| row as usize >= hi);
                let len = past.unwrap_or(rows.len());
                let values = values.get(from..from + len).unwrap_or(&[]);
                Some((&rows[..len], values))
            }
        }
    }

    #[inline]
    fn within(self, lo: usize, hi: usize) -> Self {
        match (self, self.listed(lo, hi)) {
            (Self::Cell { column, .. }, Some((rows, values))) => Self::Cell {
                column,
                rows,
                values,
            },
            _ => self,
        }
    }
}

impl Index<usize> for ColumnRef<'_> {
    type Output = f64;

    #[inline]
    fn index(&self, row: usize) -> &f64 {
        match self {
            Self::Stored(values) => &values[row],
            Self::Stream(column) => &column.whole()[row],
            Self::Cell { column, .. } => &column.whole()[row],
        }
    }
}

/// `out[i] = (column[lo + i] - pivot) - mean`.
#[inline]
pub(crate) fn write_centered<'a, C: DesignColumn<'a>>(
    column: C,
    lo: usize,
    pivot: f64,
    mean: f64,
    out: &mut [f64],
) {
    if let Some(input) = column.panel() {
        return Input::Packed(input).center(lo, pivot, mean, out);
    }
    let hi = lo + out.len();
    match column.listed(lo, hi) {
        None => Input::Double(column.whole()).center(lo, pivot, mean, out),
        Some((rows, values)) => {
            out.fill((0.0 - pivot) - mean);
            for_each_listed(rows, values, |row, v| out[row - lo] = (v - pivot) - mean);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic cells: some rows have none, one cell is empty, one has every row of a stretch.
    fn cells(n: usize) -> Vec<u32> {
        (0..n)
            .map(|row| match row % 11 {
                _ if (700..1300).contains(&row) => 2,
                0 => CellRows::NO_CELL,
                r => (r * row % 7) as u32,
            })
            .collect()
    }

    #[test]
    fn a_cell_reads_like_the_column_written_out() {
        let n = 3000;
        let cell_of_row = cells(n);
        let x: Vec<f64> = (0..n).map(|row| (row as f64).sin()).collect();
        for value in [None, Some(&(|row: usize| x[row]) as &dyn Fn(usize) -> f64)] {
            let term = Arc::new(CellRows::new(&cell_of_row, 9, value));
            for cell in 0..9 {
                let plain: Vec<f64> = (0..n)
                    .map(|row| match value {
                        _ if cell_of_row[row] != cell as u32 => 0.0,
                        Some(value) => value(row),
                        None => 1.0,
                    })
                    .collect();
                let column = CellColumn::new(term.clone(), cell);
                let read = ColumnRef::from(&column);
                let stored = ColumnRef::from(plain.as_slice());
                assert_eq!(term.count(cell), column.listed().0.len());
                assert_eq!(read.n_rows(), n);
                let mut buffer = vec![5.0; 3];
                for (lo, hi) in [(0, n), (0, 0), (0, 1), (n - 1, n), (690, 1310), (800, 900)] {
                    assert_eq!(read.part(lo, hi, &mut buffer), &plain[lo..hi]);
                    let mut got = vec![7.0; hi - lo];
                    let mut want = got.clone();
                    write_centered(read.within(lo, hi), lo, 0.3, 0.1, &mut got);
                    write_centered(stored, lo, 0.3, 0.1, &mut want);
                    assert_eq!(got, want);
                }
                let some: Vec<u32> = (0..n as u32).filter(|row| row % 5 != 2).collect();
                for rows in [None, Some(some.as_slice())] {
                    let (mut got, mut want) = (Vec::new(), Vec::new());
                    read.for_each_value(rows, |row, v| got.push((row, v)));
                    stored.for_each_value(rows, |row, v| want.push((row, v)));
                    assert_eq!(got, want);
                }
                for row in [0, 1, 699, 700, 1299, 1300, n - 1] {
                    assert_eq!(read.at(row), plain[row]);
                }
                assert!(!column.is_written_out());
                assert_eq!(read.whole(), plain);
                assert_eq!(column.into_whole(), plain);
            }
        }
    }
}
