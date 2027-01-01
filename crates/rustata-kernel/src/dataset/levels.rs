//! Numbers the distinct values ("levels") of one column without sorting its rows.
//!
//! Commands that list or count the levels of a column need each row's level and the ascending
//! order of the levels. A column usually has few levels, so only these are sorted, not the rows.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::ops::Range;

use super::{ColumnData, FxBuildHasher, PackedCol, PackedNum, StataDataset, StataNum};
use crate::session::StataMissing;

/// Beyond this many levels a hash table is slower than grouping the rows by sorting.
const MAX_HASHED_LEVELS: usize = 1 << 16;

/// The distinct values of a column among the selected rows, in ascending Stata order.
pub(crate) struct ColumnLevels {
    /// Level of each row, counted from 0; [`Self::NONE`] for a row that is not selected.
    pub(crate) codes: Vec<u32>,
    /// The first selected row of each level.
    pub(crate) first_rows: Vec<usize>,
}

impl ColumnLevels {
    pub(crate) const NONE: u32 = u32::MAX;

    /// The `values`, one for each row, that belong to each level, in the order of the rows.
    pub(crate) fn parted<T: Copy>(&self, values: &[T]) -> Vec<Vec<T>> {
        let mut counts = vec![0; self.first_rows.len()];
        for &code in self.codes.iter().filter(|&&code| code != Self::NONE) {
            counts[code as usize] += 1;
        }
        let mut parts: Vec<Vec<T>> = counts.into_iter().map(Vec::with_capacity).collect();
        for (&code, &value) in self.codes.iter().zip(values) {
            if code != Self::NONE {
                parts[code as usize].push(value);
            }
        }
        parts
    }
}

/// The levels of a column when only their values matter.
pub(crate) struct LevelRows {
    /// The first selected row of each level, in the ascending order of the levels.
    pub(crate) first_rows: Vec<usize>,
}

/// The rows from the first to the last selected one, so that a command on `in 501/550` reads the cells
/// of these rows only.
fn selected_span(selected: &[bool]) -> Range<usize> {
    const BLOCK: usize = 256;
    // Without a branch per row, so that the compiler checks many rows at once.
    let any = |rows: &[bool]| rows.iter().fold(false, |any, &on| any | on);
    let Some(before) = selected.chunks(BLOCK).position(any) else {
        return 0..0;
    };
    let mut rows = before * BLOCK..selected.len();
    let behind = selected.rchunks(BLOCK).take_while(|&rows| !any(rows));
    rows.end -= behind.count() * BLOCK;
    while !selected[rows.start] {
        rows.start += 1;
    }
    while !selected[rows.end - 1] {
        rows.end -= 1;
    }
    rows
}

impl StataDataset {
    /// The levels of variable number `column` among the rows with `selected[row]`.
    pub(crate) fn column_levels(
        &self,
        column: usize,
        selected: &[bool],
        threads: usize,
    ) -> ColumnLevels {
        let mut codes = Vec::new();
        let few = self.variables[column]
            .data()
            .first_rows(selected, Some(&mut codes));
        let first_rows = few.unwrap_or_else(|| {
            let rows: Vec<usize> = selected_span(selected).filter(|&r| selected[r]).collect();
            let groups = self.group_rows_sorted_with_threads(&[column], &rows, threads);
            codes.clear();
            codes.resize(selected.len(), ColumnLevels::NONE);
            for (level, group) in (0..).zip(&groups) {
                for &row in group {
                    codes[row] = level;
                }
            }
            groups.iter().map(|group| group[0]).collect()
        });
        ColumnLevels { codes, first_rows }
    }
}

impl ColumnData {
    /// The levels in some `rows`, of which those with `used` count. The codes stand in the order of
    /// `rows`.
    pub(crate) fn levels_in(&self, rows: &[usize], used: &[bool]) -> ColumnLevels {
        let cells = self.gather_rows(rows);
        let mut codes = Vec::new();
        let mut first_rows = cells.first_rows(used, Some(&mut codes)).unwrap_or_else(|| {
            let mut places: Vec<usize> = (0..rows.len()).filter(|&at| used[at]).collect();
            places.sort_by(|&a, &b| cells.cmp_rows(a, b));
            codes.clear();
            codes.resize(rows.len(), ColumnLevels::NONE);
            let same = |a: &usize, b: &usize| cells.cmp_rows(*a, *b).is_eq();
            let levels = (0..).zip(places.chunk_by(same));
            let first = |(level, equal): (u32, &[usize])| {
                equal.iter().for_each(|&place| codes[place] = level);
                equal[0]
            };
            levels.map(first).collect()
        });
        for row in &mut first_rows {
            *row = rows[*row];
        }
        ColumnLevels { codes, first_rows }
    }

    /// How many rows are missing (`""` for a string).
    pub(crate) fn count_missing(&self) -> usize {
        fn numeric<P: PackedNum>(cells: &PackedCol<P>) -> usize {
            let missing = cells.as_slice().iter().filter(|cell| cell.is_missing());
            missing.count()
        }
        match self {
            Self::Byte(cells) => numeric(cells),
            Self::Int(cells) => numeric(cells),
            Self::Long(cells) => numeric(cells),
            Self::Float(cells) => numeric(cells),
            Self::Double(cells) => numeric(cells),
            Self::Str(cells) => (0..self.len())
                .filter(|&row| cells.is_row_empty(row))
                .count(),
            Self::StrL(cells) => {
                let missing = cells.iter().filter(|cell| cell.as_bytes().is_empty());
                missing.count()
            }
        }
    }
}

impl ColumnData {
    /// The levels among the selected rows, or `None` when there are so many that sorting the rows
    /// is as fast.
    pub(crate) fn few_levels(&self, selected: &[bool]) -> Option<LevelRows> {
        let first_rows = self.first_rows(selected, None)?;
        Some(LevelRows { first_rows })
    }

    /// The first row of each level, and in `codes`, which is empty, the level of each row.
    fn first_rows(
        &self,
        selected: &[bool],
        mut codes: Option<&mut Vec<u32>>,
    ) -> Option<Vec<usize>> {
        let span = selected_span(selected);
        let n_rows = selected.len();
        let selected = &selected[span.clone()];
        if let Some(codes) = &mut codes {
            codes.reserve_exact(n_rows);
            codes.resize(span.start, ColumnLevels::NONE);
        }
        let given = codes.as_deref_mut();
        let start = span.start;
        let mut first_rows = match self {
            Self::Byte(cells) => numeric_levels(&cells[span], selected, n_rows, given),
            Self::Int(cells) => numeric_levels(&cells[span], selected, n_rows, given),
            Self::Long(cells) => numeric_levels(&cells[span], selected, n_rows, given),
            Self::Float(cells) => numeric_levels(&cells[span], selected, n_rows, given),
            Self::Double(cells) => numeric_levels(&cells[span], selected, n_rows, given),
            Self::Str(cells) => hashed_levels(selected, |row| cells.bytes_at(start + row), given),
            Self::StrL(cells) => {
                hashed_levels(selected, |row| cells[start + row].as_bytes(), given)
            }
        }?;
        for row in &mut first_rows {
            *row += start;
        }
        if let Some(codes) = codes {
            codes.resize(n_rows, ColumnLevels::NONE);
        }
        Some(first_rows)
    }

    /// Unselect the rows whose value is missing (`""` for a string).
    pub(crate) fn unselect_missing(&self, selected: &mut [bool]) {
        fn numeric<P: PackedNum>(cells: &[P], selected: &mut [bool]) {
            for (on, cell) in selected.iter_mut().zip(cells) {
                *on &= !cell.is_missing();
            }
        }
        let span = selected_span(selected);
        let start = span.start;
        let selected = &mut selected[span.clone()];
        match self {
            Self::Byte(cells) => numeric(&cells[span], selected),
            Self::Int(cells) => numeric(&cells[span], selected),
            Self::Long(cells) => numeric(&cells[span], selected),
            Self::Float(cells) => numeric(&cells[span], selected),
            Self::Double(cells) => numeric(&cells[span], selected),
            Self::Str(cells) => {
                for (row, on) in (start..).zip(selected) {
                    *on = *on && !cells.is_row_empty(row);
                }
            }
            Self::StrL(cells) => {
                for (on, cell) in selected.iter_mut().zip(&cells[span]) {
                    *on = *on && !cell.as_bytes().is_empty();
                }
            }
        }
    }
}

/// What `misstable` tells about the selected rows of a numeric column.
pub(crate) struct MissingCounts {
    /// Rows with `.`, and with `.a` to `.z`.
    pub(crate) dot: usize,
    pub(crate) extended: usize,
    /// Rows with a number, and the lowest and the highest one.
    pub(crate) finite: usize,
    pub(crate) lowest: f64,
    pub(crate) highest: f64,
}

/// Calls a function that works on the cells of any numeric column; another value for text.
macro_rules! of_numeric_cells {
    ($column:expr, $cells:ident => $work:expr, $otherwise:expr) => {
        match $column {
            ColumnData::Byte($cells) => $work,
            ColumnData::Int($cells) => $work,
            ColumnData::Long($cells) => $work,
            ColumnData::Float($cells) => $work,
            ColumnData::Double($cells) => $work,
            ColumnData::Str(_) | ColumnData::StrL(_) => $otherwise,
        }
    };
}

impl ColumnData {
    /// Whether a selected row of a numeric column has a missing value.
    pub(crate) fn any_missing(&self, selected: &[bool]) -> bool {
        fn numeric<P: PackedNum>(cells: &[P], selected: &[bool]) -> bool {
            let blocks = cells.chunks(256).zip(selected.chunks(256));
            // Without a branch per row, so that the compiler checks many rows at once.
            blocks.into_iter().any(|(cells, selected)| {
                let rows = cells.iter().zip(selected);
                rows.fold(false, |any, (cell, &on)| any | (on & cell.is_missing()))
            })
        }
        of_numeric_cells!(self, cells => numeric(cells.as_slice(), selected), false)
    }

    pub(crate) fn missing_counts(&self, selected: &[bool]) -> MissingCounts {
        fn numeric<P: PackedNum>(cells: &[P], selected: &[bool], counts: &mut MissingCounts) {
            for (cell, _) in cells.iter().zip(selected).filter(|(_, on)| **on) {
                match cell.to_stata_num() {
                    StataNum::Finite(v) => {
                        counts.finite += 1;
                        counts.lowest = if v < counts.lowest { v } else { counts.lowest };
                        counts.highest = if v > counts.highest {
                            v
                        } else {
                            counts.highest
                        };
                    }
                    StataNum::Missing(StataMissing::Dot) => counts.dot += 1,
                    StataNum::Missing(_) => counts.extended += 1,
                }
            }
        }
        let mut counts = MissingCounts {
            dot: 0,
            extended: 0,
            finite: 0,
            lowest: f64::INFINITY,
            highest: f64::NEG_INFINITY,
        };
        of_numeric_cells!(self, cells => numeric(cells.as_slice(), selected, &mut counts), ());
        counts
    }

    /// The number of different numbers in the selected rows of a numeric column, `None` if there are
    /// more than `limit`.
    pub(crate) fn count_distinct_numbers(&self, selected: &[bool], limit: usize) -> Option<usize> {
        fn numeric<P: PackedNum>(cells: &[P], selected: &[bool], limit: usize) -> Option<usize> {
            let mut seen: HashSet<u64, FxBuildHasher> = HashSet::default();
            let mut last = None;
            let used = cells.iter().zip(selected).filter(|(_, on)| **on);
            for (cell, _) in used.filter(|(cell, _)| !cell.is_missing()) {
                let key = cell.sort_key();
                if last.replace(key) != Some(key) && seen.insert(key) && seen.len() > limit {
                    return None;
                }
            }
            Some(seen.len())
        }
        of_numeric_cells!(self, cells => numeric(cells.as_slice(), selected, limit), Some(0))
    }

    /// One bit for each of `rows`, 1 for a missing value: any, or only `.`. None in a text column.
    pub(crate) fn missing_bits(&self, rows: &[usize], only_dot: bool) -> Vec<u64> {
        fn numeric<P: PackedNum>(cells: &[P], rows: &[usize], only_dot: bool) -> Vec<u64> {
            let is_missing = |cell: P| match only_dot {
                true => cell.missing_tag() == Some(StataMissing::Dot),
                false => cell.is_missing(),
            };
            let word = |rows: &[usize]| {
                let bits = rows.iter().zip(0..);
                bits.fold(0, |word, (&row, at)| {
                    word | u64::from(is_missing(cells[row])) << at
                })
            };
            rows.chunks(64).map(word).collect()
        }
        let none = || vec![0; rows.len().div_ceil(64)];
        of_numeric_cells!(self, cells => numeric(cells.as_slice(), rows, only_dot), none())
    }

    /// The cells of the rows in `kept`, `.` in all others. `None` for text.
    pub(crate) fn numbers_where(&self, kept: impl Fn(usize) -> bool) -> Option<Self> {
        fn numeric<P: PackedNum>(
            cells: &PackedCol<P>,
            kept: impl Fn(usize) -> bool,
        ) -> PackedCol<P> {
            let mut out = PackedCol::with_capacity(cells.len());
            for (row, &cell) in cells.as_slice().iter().enumerate() {
                out.push(if kept(row) { cell } else { P::MISSING_DOT });
            }
            out
        }
        Some(match self {
            Self::Byte(cells) => Self::Byte(numeric(cells, kept)),
            Self::Int(cells) => Self::Int(numeric(cells, kept)),
            Self::Long(cells) => Self::Long(numeric(cells, kept)),
            Self::Float(cells) => Self::Float(numeric(cells, kept)),
            Self::Double(cells) => Self::Double(numeric(cells, kept)),
            Self::Str(_) | Self::StrL(_) => return None,
        })
    }

    /// The lowest and the highest number of a numeric column, `Some(None)` without any number, `None`
    /// if a number is not whole or does not fit in a `long`.
    pub(crate) fn whole_range(&self) -> Option<Option<(i64, i64)>> {
        fn numeric<P: PackedNum>(cells: &[P]) -> Option<Option<(i64, i64)>> {
            let mut range: Option<(i64, i64)> = None;
            for v in cells.iter().filter_map(|cell| cell.to_stata_num().finite()) {
                if v.fract() != 0.0 || !(-2_147_483_647.0..=2_147_483_620.0).contains(&v) {
                    return None;
                }
                let v = v as i64;
                let (low, high) = range.unwrap_or((v, v));
                range = Some((low.min(v), high.max(v)));
            }
            Some(range)
        }
        of_numeric_cells!(self, cells => numeric(cells.as_slice()), Some(None))
    }

    /// Whether every number of the column is whole.
    pub(crate) fn has_whole_numbers(&self) -> bool {
        fn numeric<P: PackedNum>(cells: &[P]) -> bool {
            let number = |cell: &P| cell.to_stata_num().finite();
            cells.iter().filter_map(number).all(|v| v.fract() == 0.0)
        }
        match self {
            Self::Float(cells) => numeric(cells.as_slice()),
            Self::Double(cells) => numeric(cells.as_slice()),
            _ => true,
        }
    }
}

impl ColumnData {
    /// The values of a numeric column; NaN where they are missing or the row is not selected.
    pub(crate) fn values_or_nan(&self, selected: &[bool]) -> Vec<f64> {
        fn numeric<P: PackedNum>(cells: &PackedCol<P>, selected: &[bool]) -> Vec<f64> {
            let value = |(cell, &on): (&P, &bool)| match cell.finite_f64() {
                // Adding 0 makes 0 of a stored -0, like `to_stata_num`.
                Some(v) if on => v + 0.0,
                _ => f64::NAN,
            };
            cells.as_slice().iter().zip(selected).map(value).collect()
        }
        match self {
            Self::Byte(cells) => numeric(cells, selected),
            Self::Int(cells) => numeric(cells, selected),
            Self::Long(cells) => numeric(cells, selected),
            Self::Float(cells) => numeric(cells, selected),
            Self::Double(cells) => numeric(cells, selected),
            Self::Str(_) | Self::StrL(_) => vec![f64::NAN; selected.len()],
        }
    }
}

/// The first row of each level of numeric `cells`, some neighbouring rows of the `n_rows` of a column,
/// and the levels behind `codes`: by position when the values lie close together (`byte`, `int` and
/// `long` codes, years), else by hashing.
fn numeric_levels<P: PackedNum>(
    cells: &[P],
    selected: &[bool],
    n_rows: usize,
    codes: Option<&mut Vec<u32>>,
) -> Option<Vec<usize>> {
    let chosen = || cells.iter().zip(selected).filter(|(_, on)| **on);
    let (low, high) = chosen().fold((u64::MAX, 0), |(low, high), (cell, _)| {
        let key = cell.sort_key();
        (low.min(key), high.max(key))
    });
    // A table much longer than the rows read would take most of the time.
    let longest_table = n_rows.min(16 * cells.len()).max(256);
    if high.saturating_sub(low) >= longest_table as u64 {
        return hashed_levels(selected, |row| cells[row].sort_key(), codes);
    }
    let place = |cell: &P| (cell.sort_key() - low) as usize;
    // The first row of each value, then its level.
    let mut table = vec![usize::MAX; high.saturating_sub(low) as usize + 1];
    for (row, (cell, _)) in cells
        .iter()
        .zip(selected)
        .enumerate()
        .filter(|(_, (_, on))| **on)
    {
        let first = &mut table[place(cell)];
        *first = row.min(*first);
    }
    let mut first_rows = Vec::new();
    for entry in table.iter_mut().filter(|first| **first != usize::MAX) {
        first_rows.push(std::mem::replace(entry, first_rows.len()));
    }
    if let Some(codes) = codes {
        codes.extend(cells.iter().zip(selected).map(|(cell, &on)| {
            if on {
                table[place(cell)] as u32
            } else {
                ColumnLevels::NONE
            }
        }));
    }
    Some(first_rows)
}

/// The first row of each level, by the key of each row, and the levels behind `codes`; `None` when
/// there are too many levels.
fn hashed_levels<K: Copy + Hash + Ord>(
    selected: &[bool],
    key_at: impl Fn(usize) -> K,
    codes: Option<&mut Vec<u32>>,
) -> Option<Vec<usize>> {
    let mut codes = codes.map(|codes| {
        let start = codes.len();
        codes.resize(start + selected.len(), ColumnLevels::NONE);
        &mut codes[start..]
    });
    let mut numbers: HashMap<K, u32, FxBuildHasher> = HashMap::default();
    // Key and first row of each level, in the order of their first rows.
    let mut found: Vec<(K, usize)> = Vec::new();
    for (row, _) in selected.iter().enumerate().filter(|(_, on)| **on) {
        let key = key_at(row);
        let number = match numbers.entry(key) {
            Entry::Occupied(number) => *number.get(),
            Entry::Vacant(_) if found.len() == MAX_HASHED_LEVELS => return None,
            Entry::Vacant(slot) => {
                found.push((key, row));
                *slot.insert(found.len() as u32 - 1)
            }
        };
        if let Some(codes) = &mut codes {
            codes[row] = number;
        }
    }
    let mut order: Vec<usize> = (0..found.len()).collect();
    order.sort_unstable_by_key(|&number| found[number].0);
    if let Some(codes) = codes {
        let mut levels = vec![0; found.len()];
        for (level, &number) in (0..).zip(&order) {
            levels[number] = level;
        }
        for code in codes.iter_mut().filter(|code| **code != ColumnLevels::NONE) {
            *code = levels[*code as usize];
        }
    }
    Some(order.iter().map(|&number| found[number].1).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{
        PackedDouble, StataNum, StataStorageType, StataValue, StataVariable, StrLValue,
    };
    use crate::session::StataMissing;

    /// The levels by sorting all rows, as a check.
    fn by_sorting(data: &ColumnData, selected: &[bool]) -> (Vec<u32>, Vec<usize>) {
        let mut rows: Vec<usize> = (0..selected.len()).filter(|&row| selected[row]).collect();
        rows.sort_by(|&a, &b| data.cmp_rows(a, b).then(a.cmp(&b)));
        let mut codes = vec![ColumnLevels::NONE; selected.len()];
        let mut first_rows: Vec<usize> = Vec::new();
        for row in rows {
            if first_rows
                .last()
                .is_none_or(|&first| data.cmp_rows(first, row).is_ne())
            {
                first_rows.push(row);
            }
            codes[row] = first_rows.len() as u32 - 1;
        }
        (codes, first_rows)
    }

    fn check(name: &str, values: Vec<StataValue>, storage: StataStorageType) {
        let mut data = ColumnData::empty_of_type(storage, values.len());
        for (row, value) in values.into_iter().enumerate() {
            data.set_value(row, value).unwrap();
        }
        check_column(name, data);
    }

    fn check_column(name: &str, data: ColumnData) {
        let n = data.len();
        let mut dataset = StataDataset::with_obs(n);
        dataset.add_variable(StataVariable::new("x", data)).unwrap();
        let data = dataset.variables()[0].data();
        let mut present = vec![true; n];
        data.unselect_missing(&mut present);
        for (row, &on) in present.iter().enumerate() {
            let missing = crate::commands::vars_egen::value_is_missing(&data.get(row).unwrap());
            assert_eq!(on, !missing, "{name}: missing in row {row}");
        }
        let some: Vec<bool> = (0..n).map(|row| row % 3 != 0).collect();
        for (row, value) in data.values_or_nan(&some).into_iter().enumerate() {
            let expected = match data.get_num(row) {
                Some(StataNum::Finite(v)) if some[row] => v,
                _ => f64::NAN,
            };
            assert_eq!(value.to_bits(), expected.to_bits(), "{name}: row {row}");
        }
        let within = |from: usize, to: usize| -> Vec<bool> {
            (0..n)
                .map(|row| (from..to).contains(&row) && row % 4 != 1)
                .collect()
        };
        let narrow = [
            within(n / 3, n / 2),
            within(n / 3, n / 3 + 9),
            within(n.saturating_sub(2), n),
        ];
        let wide = [present.clone(), vec![true; n], some, vec![false; n]];
        for selected in wide.into_iter().chain(narrow) {
            let mut used = selected.clone();
            data.unselect_missing(&mut used);
            let both = selected.iter().zip(&present).map(|(&a, &b)| a && b);
            assert!(used.iter().copied().eq(both), "{name}: missing values");
            let expected = by_sorting(data, &selected);
            if let Some(few) = data.few_levels(&selected) {
                assert!(few.first_rows == expected.1, "{name}: rows without codes");
            }
            for threads in [1, 4] {
                let levels = dataset.column_levels(0, &selected, threads);
                assert!(levels.codes == expected.0, "{name}: codes");
                assert!(levels.first_rows == expected.1, "{name}: first rows");
                let rows: Vec<usize> = (0..n).collect();
                let parts = expected.1.iter().map(|first| {
                    let code = expected.0[*first];
                    let of_level = |row: &usize| expected.0[*row] == code;
                    rows.iter().copied().filter(of_level).collect()
                });
                let parts: Vec<Vec<usize>> = if n < 1_000 { parts.collect() } else { continue };
                assert_eq!(levels.parted(&rows), parts, "{name}: parts");
            }
            check_chosen_rows(name, data, &selected, &expected);
            check_numbers(name, data, &selected);
        }
    }

    /// The levels in some rows are those of the same rows in the whole column.
    fn check_chosen_rows(
        name: &str,
        data: &ColumnData,
        selected: &[bool],
        (codes, first_rows): &(Vec<u32>, Vec<usize>),
    ) {
        let is_used = |row: &usize| selected[*row];
        let chosen = (0..data.len()).filter(|row| is_used(row) || row % 5 == 0);
        let rows: Vec<usize> = chosen.collect();
        let used: Vec<bool> = rows.iter().map(is_used).collect();
        let levels = data.levels_in(&rows, &used);
        let expected: Vec<u32> = rows.iter().map(|&row| codes[row]).collect();
        assert!(levels.codes == expected, "{name}: codes of chosen rows");
        assert!(levels.first_rows == *first_rows, "{name}: chosen rows");
    }

    /// What the typed loops find in a numeric column, cell by cell.
    fn check_numbers(name: &str, data: &ColumnData, selected: &[bool]) {
        if data.get_num(0).is_none() {
            return;
        }
        let rows: Vec<usize> = (0..data.len()).filter(|&row| selected[row]).collect();
        let cells: Vec<StataNum> = rows.iter().filter_map(|&row| data.get_num(row)).collect();
        let numbers: Vec<f64> = cells.iter().filter_map(|cell| cell.finite()).collect();
        let dot = StataNum::Missing(StataMissing::Dot);
        let dots = cells.iter().filter(|cell| **cell == dot).count();
        let missing = cells.len() - numbers.len();
        assert_eq!(
            data.any_missing(selected),
            missing > 0,
            "{name}: any missing"
        );
        let counts = data.missing_counts(selected);
        let found = (counts.dot, counts.extended, counts.finite);
        assert_eq!(
            found,
            (dots, missing - dots, numbers.len()),
            "{name}: counts"
        );
        let lowest = numbers.iter().copied().fold(f64::INFINITY, f64::min);
        let highest = numbers.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let found = [counts.lowest, counts.highest].map(f64::to_bits);
        assert_eq!(found, [lowest, highest].map(f64::to_bits), "{name}: range");
        let mut distinct = numbers.clone();
        distinct.sort_by(f64::total_cmp);
        distinct.dedup();
        let n = distinct.len();
        assert_eq!(data.count_distinct_numbers(selected, n), Some(n), "{name}");
        if n > 0 {
            assert_eq!(data.count_distinct_numbers(selected, n - 1), None, "{name}");
        }
        for only_dot in [false, true] {
            let bits = data.missing_bits(&rows, only_dot);
            for (place, cell) in cells.iter().enumerate() {
                let bit = bits[place / 64] >> (place % 64) & 1 == 1;
                let expected = cell.finite().is_none() && (!only_dot || *cell == dot);
                assert_eq!(bit, expected, "{name}: bit {place}");
            }
        }
        let kept = data.numbers_where(|row| selected[row]).unwrap();
        for (row, &on) in selected.iter().enumerate() {
            let expected = if on { data.get_num(row) } else { Some(dot) };
            assert_eq!(kept.get_num(row), expected, "{name}: kept row {row}");
        }
        let is_whole = numbers.iter().all(|x| x.fract() == 0.0);
        assert_eq!(kept.has_whole_numbers(), is_whole, "{name}: whole numbers");
        let fits = numbers.iter().all(|x| x.abs() <= 2_147_483_620.0);
        let range = (n > 0).then(|| (distinct[0] as i64, distinct[n - 1] as i64));
        let expected = (is_whole && fits).then_some(range);
        assert_eq!(
            kept.whole_range(),
            expected,
            "{name}: range of whole numbers"
        );
    }

    #[test]
    fn the_span_goes_from_the_first_to_the_last_selected_row() {
        for n in [0, 1, 255, 256, 257, 700, 1_024] {
            let mut selected = vec![false; n];
            assert_eq!(selected_span(&selected), 0..0);
            for (first, last) in [
                (0, 0),
                (0, n),
                (n / 2, n / 2),
                (3, n),
                (255, 256),
                (300, 600),
            ] {
                let (first, last) = (
                    first.min(n.saturating_sub(1)),
                    last.min(n.saturating_sub(1)),
                );
                if n > 0 && first <= last {
                    selected.fill(false);
                    selected[first] = true;
                    selected[last] = true;
                    assert_eq!(selected_span(&selected), first..last + 1);
                }
            }
        }
    }

    /// More rows with different values than are hashed.
    const MANY: usize = 75_000;

    #[test]
    fn number_levels_equal_those_of_a_sort() {
        use StataStorageType::{Byte, Double, Float, Int, Long};
        let numbers = |n: usize, value: fn(usize) -> f64| -> Vec<StataValue> {
            let cell = |row: usize| match row % 11 {
                7 => StataNum::Missing(StataMissing::ALL[row % 27]),
                _ => StataNum::Finite(value(row)),
            };
            (0..n).map(|row| StataValue::Numeric(cell(row))).collect()
        };
        for storage in [Byte, Int, Long, Float, Double] {
            for n in [0, 1, 2, 300] {
                let values = numbers(n, |row| (row * 7 % 5) as f64 - 2.0);
                check("few levels", values, storage);
            }
        }
        let halves = numbers(300, |row| (row % 9) as f64 / 2.0);
        check("halves", halves, Float);
        let zeros = (0..50).map(|row| PackedDouble::from_raw([-0.0, 0.0, 1.5][row % 3]));
        let zeros = PackedCol::from_vec_with_hint(zeros.collect(), None);
        check_column("signed zeros", ColumnData::Double(zeros));
        let far_apart = numbers(900, |row| (row % 40) as f64 * 5e7);
        check("far apart", far_apart, Long);
        let dense = numbers(3_000, |row| (row * 7 % 2_003) as f64);
        check("a dense range", dense, Long);
        let many = numbers(MANY, |row| (row * 977 % 90_001) as f64 * 20.0);
        check("many levels", many, Double);
    }

    #[test]
    fn text_levels_equal_those_of_a_sort() {
        use StataStorageType::{Str, StrL};
        let texts = |n: usize, levels: usize| -> Vec<Vec<u8>> {
            let text = |row: usize| match row * 31 % levels {
                0 => Vec::new(),
                1 => vec![0xff, b'a'],
                2 => "é".into(),
                k => format!("{k:width$}", width = k % 13).into_bytes(),
            };
            (0..n).map(text).collect()
        };
        for (n, levels) in [(0, 9), (1, 9), (400, 40), (MANY, 90_001)] {
            let long = |text| StataValue::StrL(StrLValue::Binary(text));
            check(
                "strL",
                texts(n, levels).into_iter().map(long).collect(),
                StrL,
            );
            for width in [5, 40] {
                if n < MANY || width == 40 {
                    let values = texts(n, levels)
                        .into_iter()
                        .map(StataValue::StrBytes)
                        .collect();
                    check("fixed strings", values, Str(width));
                }
            }
        }
    }

    #[test]
    fn missing_cells_of_all_types_are_counted() {
        use StataStorageType::{Byte, Double, Float, Int, Long, Str, StrL};
        for storage in [Byte, Int, Long, Float, Double, Str(5), Str(40), StrL] {
            let mut data = ColumnData::empty_of_type(storage, 100);
            for row in (0..100).step_by(3) {
                let value = match (storage.is_string(), row % 2) {
                    (true, 0) => StataValue::StrBytes(b"a".to_vec()),
                    (true, _) => StataValue::StrBytes(Vec::new()),
                    (false, 0) => StataValue::Numeric(StataNum::Finite(0.0)),
                    (false, _) => StataValue::Numeric(StataNum::Missing(StataMissing::B)),
                };
                data.set_value(row, value).unwrap();
            }
            assert_eq!(data.count_missing(), 100 - 17, "{storage:?}");
        }
    }
}
