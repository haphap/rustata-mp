//! The groups of a `by` prefix.
//!
//! One bit marks each row that starts a group; the group a block of 64 rows begins in and the one
//! it ends in are written down next to the bits. That is all it takes to find the group of a row,
//! and it is a fortieth of two row numbers for each row.

use std::cell::RefCell;
use std::ops::Range;
use std::sync::Arc;

use crate::dataset::{ColumnData, PackedDouble, PackedFloat};

const BLOCK: usize = 64;

/// Runs of neighbouring rows.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Groups {
    n_obs: usize,
    count: usize,
    blocks: Vec<Block>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Block {
    /// Bit `k` is set if the row `k` of the block is the first of a group.
    starts: u64,
    /// The first row of the group of the row before the block.
    before: usize,
    /// The first row behind the block that starts a group, or the number of rows.
    after: usize,
}

/// The rows of a block that are in the same group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Piece {
    pub(super) group: Range<usize>,
    pub(super) rows: Range<usize>,
}

impl Groups {
    /// The runs of rows with equal values in all `columns`. Missing values of one kind are equal.
    pub(super) fn of_columns(columns: &[&ColumnData], n_obs: usize) -> Self {
        let mut starts = vec![0u64; n_obs.div_ceil(BLOCK)];
        if let Some(first) = starts.first_mut() {
            *first = 1;
        }
        // Texts last: only the rows that no number tells apart have to be compared.
        for column in columns {
            mark_numbers(column, &mut starts);
        }
        for column in columns {
            mark_texts(column, &mut starts, n_obs);
        }
        Self::from_marks(starts, n_obs)
    }

    /// Groups that start in the rows `starts`, in ascending order and with row 0 among them.
    pub(super) fn from_starts(starts: &[usize], n_obs: usize) -> Self {
        let mut marks = vec![0u64; n_obs.div_ceil(BLOCK)];
        for &row in starts {
            marks[row / BLOCK] |= 1 << (row % BLOCK);
        }
        Self::from_marks(marks, n_obs)
    }

    fn from_marks(marks: Vec<u64>, n_obs: usize) -> Self {
        let (mut count, mut before) = (0, 0);
        let mut blocks: Vec<Block> = marks
            .into_iter()
            .enumerate()
            .map(|(k, starts)| {
                let block = Block {
                    starts,
                    before,
                    after: n_obs,
                };
                count += starts.count_ones() as usize;
                if starts != 0 {
                    before = k * BLOCK + last_bit(starts);
                }
                block
            })
            .collect();
        let mut after = n_obs;
        for (k, block) in blocks.iter_mut().enumerate().rev() {
            block.after = after;
            if block.starts != 0 {
                after = k * BLOCK + block.starts.trailing_zeros() as usize;
            }
        }
        Self {
            n_obs,
            count,
            blocks,
        }
    }

    pub(super) fn n_obs(&self) -> usize {
        self.n_obs
    }

    pub(super) fn count(&self) -> usize {
        self.count
    }

    /// The first row of the group of `row` and the first row behind it.
    #[inline]
    pub(super) fn bounds(&self, row: usize) -> Option<(usize, usize)> {
        if row >= self.n_obs {
            return None;
        }
        let block = self.blocks[row / BLOCK];
        let (first, k) = (row - row % BLOCK, row % BLOCK);
        let until = block.starts & (u64::MAX >> (BLOCK - 1 - k));
        // The bit of the row itself is shifted out in two steps: a shift by 64 is none.
        let behind = (block.starts >> k) >> 1;
        let start = if until == 0 {
            block.before
        } else {
            first + last_bit(until)
        };
        let end = if behind == 0 {
            block.after
        } else {
            row + 1 + behind.trailing_zeros() as usize
        };
        Some((start, end))
    }

    /// The rows `first..first + len`, which must be there, group by group.
    #[inline]
    pub(super) fn pieces(&self, first: usize, len: usize) -> impl Iterator<Item = Piece> + '_ {
        let last = first + len;
        let mut row = first;
        std::iter::from_fn(move || {
            if row >= last {
                return None;
            }
            let (start, end) = self.bounds(row)?;
            let rows = row..end.min(last);
            row = rows.end;
            Some(Piece {
                group: start..end,
                rows,
            })
        })
    }

    /// Writes `_n` of the rows from `first` on.
    pub(super) fn row_numbers(&self, first: usize, out: &mut [f64]) {
        for Piece { group, rows } in self.pieces(first, out.len()) {
            let from = rows.start - group.start + 1;
            for (k, n) in out[rows.start - first..rows.end - first]
                .iter_mut()
                .enumerate()
            {
                *n = (from + k) as f64;
            }
        }
    }

    /// Writes `_N` of the rows from `first` on.
    pub(super) fn sizes(&self, first: usize, out: &mut [f64]) {
        for Piece { group, rows } in self.pieces(first, out.len()) {
            out[rows.start - first..rows.end - first].fill(group.len() as f64);
        }
    }
}

/// The place of the highest bit of `bits`, which has one.
#[inline]
fn last_bit(bits: u64) -> usize {
    BLOCK - 1 - bits.leading_zeros() as usize
}

/// Marks the rows whose number differs from the one before.
fn mark_numbers(column: &ColumnData, starts: &mut [u64]) {
    match column {
        ColumnData::Byte(v) => mark(v.as_slice(), starts, |a, b| a != b),
        ColumnData::Int(v) => mark(v.as_slice(), starts, |a, b| a != b),
        ColumnData::Long(v) => mark(v.as_slice(), starts, |a, b| a != b),
        ColumnData::Float(v) => mark(v.as_slice(), starts, |a: PackedFloat, b: PackedFloat| {
            (a.to_bits() != b.to_bits()) & !((a.raw() == 0.0) & (b.raw() == 0.0))
        }),
        ColumnData::Double(v) => mark(v.as_slice(), starts, |a: PackedDouble, b: PackedDouble| {
            (a.to_bits() != b.to_bits()) & !((a.raw() == 0.0) & (b.raw() == 0.0))
        }),
        ColumnData::Str(_) | ColumnData::StrL(_) => {}
    }
}

fn mark<T: Copy>(values: &[T], starts: &mut [u64], differ: impl Fn(T, T) -> bool) {
    let mut before = match values.first() {
        Some(&first) => first,
        None => return,
    };
    for (values, starts) in values.chunks(BLOCK).zip(starts) {
        let mut differs = [0u8; BLOCK];
        differs[0] = u8::from(differ(before, values[0]));
        for (flag, pair) in differs[1..].iter_mut().zip(values.windows(2)) {
            *flag = u8::from(differ(pair[0], pair[1]));
        }
        before = values[values.len() - 1];
        for (k, flags) in differs.as_chunks::<8>().0.iter().enumerate() {
            // Moves the lowest bit of each of the eight bytes into the highest byte.
            let bits = u64::from_le_bytes(*flags).wrapping_mul(0x0102_0408_1020_4080) >> 56;
            *starts |= bits << (8 * k);
        }
    }
}

/// Marks the rows whose text differs from the one before, where no bit is set yet.
fn mark_texts(column: &ColumnData, starts: &mut [u64], n_obs: usize) {
    if !matches!(column, ColumnData::Str(_) | ColumnData::StrL(_)) {
        return;
    }
    for (k, starts) in starts.iter_mut().enumerate() {
        let first = k * BLOCK;
        let rows = BLOCK.min(n_obs - first);
        let mut open = !*starts & (u64::MAX >> (BLOCK - rows));
        while open != 0 {
            let bit = open.trailing_zeros() as usize;
            open &= open - 1;
            // Row 0 always starts a group.
            let row = first + bit;
            if column.cmp_rows(row - 1, row).is_ne() {
                *starts |= 1 << bit;
            }
        }
    }
}

/// Fewer rows are looked at again.
const MANY_ROWS: usize = 1024;
const MOST_KNOWN: usize = 4;

struct Known {
    /// The tokens of the exact cells of the columns, see `StataVariable::cells_epoch`.
    cells: Vec<u64>,
    groups: Arc<Groups>,
}

thread_local! {
    /// The groups that were asked for last, the last one in front. Statements with the same `by`
    /// prefix follow each other. Groups are found by the tokens of the cells alone: every change of
    /// a cell and every move of a row renews them, and no other data have them.
    static KNOWN: RefCell<Vec<Known>> = const { RefCell::new(Vec::new()) };
}

/// The groups of the columns with the tokens `cells`, from `find` only if they are not known.
pub(super) fn remembered(
    cells: Vec<u64>,
    n_obs: usize,
    find: impl FnOnce() -> Groups,
) -> Arc<Groups> {
    if n_obs < MANY_ROWS || cells.is_empty() {
        return Arc::new(find());
    }
    KNOWN.with_borrow_mut(|known| {
        let is_it = |k: &Known| k.cells == cells && k.groups.n_obs == n_obs;
        if let Some(place) = known.iter().position(is_it) {
            known[..=place].rotate_right(1);
        } else {
            known.truncate(MOST_KNOWN - 1);
            let groups = Arc::new(find());
            known.insert(0, Known { cells, groups });
        }
        Arc::clone(&known[0].groups)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{PackedByte, PackedLong};
    use crate::session::StataMissing;

    /// Row by row: the first row of each group and the first behind it.
    fn slow(columns: &[&ColumnData], n_obs: usize) -> Vec<(usize, usize)> {
        let mut starts: Vec<usize> = (0..n_obs)
            .filter(|&row| row == 0 || columns.iter().any(|c| c.cmp_rows(row - 1, row).is_ne()))
            .collect();
        starts.push(n_obs);
        let bounds = starts.windows(2);
        bounds
            .flat_map(|w| std::iter::repeat_n((w[0], w[1]), w[1] - w[0]))
            .collect()
    }

    fn check(columns: &[&ColumnData], n_obs: usize) {
        let expected = slow(columns, n_obs);
        let groups = Groups::of_columns(columns, n_obs);
        let found: Vec<_> = (0..n_obs).filter_map(|row| groups.bounds(row)).collect();
        assert_eq!(found, expected, "{n_obs} rows");
        assert_eq!(groups.bounds(n_obs), None);
        let mut starts: Vec<usize> = expected.iter().map(|&(start, _)| start).collect();
        starts.dedup();
        assert_eq!(groups.count(), starts.len());
        assert_eq!(groups, Groups::from_starts(&starts, n_obs));
        for first in [0, 1, 63, 64, 100] {
            let len = n_obs.saturating_sub(first).min(BLOCK);
            let (mut numbers, mut sizes) = (vec![0.0; len], vec![0.0; len]);
            groups.row_numbers(first, &mut numbers);
            groups.sizes(first, &mut sizes);
            for (k, (n, size)) in numbers.into_iter().zip(sizes).enumerate() {
                let (start, end) = expected[first + k];
                assert_eq!(
                    (n, size),
                    ((first + k - start + 1) as f64, (end - start) as f64)
                );
            }
        }
    }

    #[test]
    fn groups_of_all_sizes_and_types_are_found() {
        for n_obs in [0, 1, 2, 63, 64, 65, 128, 129, 1000] {
            for size in [1, 2, 3, 7, 64, 65, 200, 5000] {
                let long: Vec<_> = (0..n_obs)
                    .map(|row| PackedLong::finite((row / size) as i32))
                    .collect();
                let long = ColumnData::Long(long.into());
                check(&[&long], n_obs);
                let texts: Vec<String> = (0..n_obs).map(|row| format!("t{}", row / 5)).collect();
                let texts =
                    ColumnData::Str(crate::dataset::FixedStrColumn::from_bytes_iter(4, &texts));
                check(&[&texts], n_obs);
                check(&[&texts, &long], n_obs);
            }
            check(&[], n_obs);
        }
    }

    #[test]
    fn zeros_are_equal_and_missing_values_are_told_apart() {
        let missing = [StataMissing::Dot, StataMissing::Dot, StataMissing::A];
        let mut doubles: Vec<_> = [0.0, -0.0, 0.0, 1.0, 1.0, -1.0]
            .into_iter()
            .map(PackedDouble::from_raw)
            .collect();
        doubles.extend(missing.map(PackedDouble::missing));
        let doubles = ColumnData::Double(doubles.into());
        check(&[&doubles], 9);
        assert_eq!(Groups::of_columns(&[&doubles], 9).count(), 5);
        let bytes = missing.map(PackedByte::missing).to_vec();
        assert_eq!(
            Groups::of_columns(&[&ColumnData::Byte(bytes.into())], 3).count(),
            2
        );
    }
}
