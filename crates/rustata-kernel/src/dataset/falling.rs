//! Keys that rise where a variable falls. With them one sort by digits serves both directions of
//! `gsort`.

use super::types::{BYTE_MISSING_BASE, INT_MISSING_BASE, LONG_MISSING_BASE};
use super::{
    ColumnData, PackedByte, PackedDouble, PackedFloat, PackedInt, PackedLong, StataDataset,
};
use crate::session::StataMissing;

/// A whole number of a storage type whose missing values begin at `missing_base` and end at the
/// highest number of the type. Numbers and missing values change places among themselves.
fn turned_whole(raw: i64, missing_base: i64, missing_first: bool) -> i64 {
    const KINDS: i64 = StataMissing::ALL.len() as i64;
    if missing_first {
        // Below all numbers, because missing values are above them.
        -raw
    } else if raw < missing_base {
        -raw - KINDS
    } else {
        2 * missing_base + KINDS - 1 - raw
    }
}

/// `.` for `.z` and `.z` for `.`.
fn turned_missing(missing: StataMissing) -> StataMissing {
    StataMissing::ALL[StataMissing::ALL.len() - 1 - missing.index()]
}

impl StataDataset {
    /// Numbers that rise from row to row where the variable falls and that are equal where it is.
    /// Missing values come last, `.z` before `.a` before `.`, or first with `missing_first`, which
    /// means nothing for texts. The result is only good for sorting.
    pub(crate) fn falling_key(
        &self,
        column: usize,
        missing_first: bool,
        threads: usize,
    ) -> ColumnData {
        let whole = |raw: i64, base: i64| turned_whole(raw, base, missing_first);
        match self.variables()[column].data() {
            ColumnData::Byte(cells) => {
                let turned = |cell: &PackedByte| {
                    let raw = whole(cell.raw().into(), BYTE_MISSING_BASE.into());
                    PackedByte::from_raw(raw as i8)
                };
                ColumnData::Byte(cells.iter().map(turned).collect())
            }
            ColumnData::Int(cells) => {
                let turned = |cell: &PackedInt| {
                    let raw = whole(cell.raw().into(), INT_MISSING_BASE.into());
                    PackedInt::from_raw(raw as i16)
                };
                ColumnData::Int(cells.iter().map(turned).collect())
            }
            ColumnData::Long(cells) => {
                let turned = |cell: &PackedLong| {
                    let raw = whole(cell.raw().into(), LONG_MISSING_BASE.into());
                    PackedLong::from_raw(raw as i32)
                };
                ColumnData::Long(cells.iter().map(turned).collect())
            }
            ColumnData::Float(cells) => {
                let turned = |cell: &PackedFloat| match cell.missing_tag() {
                    Some(missing) if !missing_first => {
                        PackedFloat::missing(turned_missing(missing))
                    }
                    _ => PackedFloat::from_raw(0.0 - cell.raw()),
                };
                ColumnData::Float(cells.iter().map(turned).collect())
            }
            ColumnData::Double(cells) => {
                let turned = |cell: &PackedDouble| match cell.missing_tag() {
                    Some(missing) if !missing_first => {
                        PackedDouble::missing(turned_missing(missing))
                    }
                    _ => PackedDouble::from_raw(0.0 - cell.raw()),
                };
                ColumnData::Double(cells.iter().map(turned).collect())
            }
            // The numbers of the texts, counted from the last one.
            ColumnData::Str(_) | ColumnData::StrL(_) => {
                let groups = self.group_all_rows_sorted_with_threads(&[column], threads);
                let mut numbers = vec![PackedDouble::from_raw(0.0); self.n_obs()];
                for (group, rows) in groups.iter().enumerate() {
                    for &row in rows {
                        numbers[row] = PackedDouble::from_raw(-(group as f64));
                    }
                }
                ColumnData::Double(numbers.into())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{StataNum, StataStorageType, StataValue, StataVariable};
    use std::cmp::Ordering;

    /// The order of `gsort -x` for two values of `x`.
    fn falling(a: StataNum, b: StataNum, missing_first: bool) -> Ordering {
        match (a, b) {
            (StataNum::Missing(_), StataNum::Finite(_)) if missing_first => Ordering::Less,
            (StataNum::Missing(_), StataNum::Finite(_)) => Ordering::Greater,
            (StataNum::Finite(_), StataNum::Missing(_)) if missing_first => Ordering::Greater,
            (StataNum::Finite(_), StataNum::Missing(_)) => Ordering::Less,
            _ => b.cmp_stata(a),
        }
    }

    #[test]
    fn keys_of_numbers_rise_where_these_fall() {
        let types: [(StataStorageType, f64, f64); 5] = [
            (StataStorageType::Byte, -127.0, 100.0),
            (StataStorageType::Int, -32_767.0, 32_740.0),
            (StataStorageType::Long, -2_147_483_647.0, 2_147_483_620.0),
            (
                StataStorageType::Float,
                -f64::from(super::super::types::MAX_STATA_FLOAT),
                f64::from(super::super::types::MAX_STATA_FLOAT),
            ),
            (
                StataStorageType::Double,
                -super::super::types::MAX_STATA_DOUBLE,
                super::super::types::MAX_STATA_DOUBLE,
            ),
        ];
        for (kind, lowest, highest) in types {
            let numbers = [
                lowest, highest, 0.0, -0.0, 1.0, -1.0, 99.0, 26.0, -27.0, 7.0,
            ];
            let numbers = numbers.into_iter().map(StataNum::Finite);
            let values: Vec<StataNum> = numbers
                .chain(StataMissing::ALL.into_iter().map(StataNum::Missing))
                .collect();
            let mut data = StataDataset::with_obs(values.len());
            let mut column = ColumnData::empty_of_type(kind, values.len());
            for (row, value) in values.iter().enumerate() {
                column.set_value(row, StataValue::Numeric(*value)).unwrap();
            }
            data.add_variable(StataVariable::new("x", column)).unwrap();
            for missing_first in [false, true] {
                let key = data.falling_key(0, missing_first, 1);
                assert_eq!(key.storage_type(), kind);
                for (a, x) in values.iter().enumerate() {
                    for (b, y) in values.iter().enumerate() {
                        let wanted = falling(*x, *y, missing_first);
                        assert_eq!(key.cmp_rows(a, b), wanted, "{kind:?} {x:?} {y:?}");
                        let digits = |row| key.native_num_sort_key(row);
                        assert_eq!(digits(a).cmp(&digits(b)), wanted, "{kind:?} {x:?} {y:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn keys_of_texts_rise_where_these_fall() {
        let texts = [
            "b",
            "",
            "a",
            "ab",
            "b",
            "\u{e9}",
            "",
            "a much longer text",
            "a",
        ];
        for kind in [StataStorageType::Str(20), StataStorageType::StrL] {
            let mut data = StataDataset::with_obs(texts.len());
            let mut column = ColumnData::empty_of_type(kind, texts.len());
            for (row, text) in texts.iter().enumerate() {
                let text = StataValue::Str((*text).to_string());
                column.set_value(row, text).unwrap();
            }
            data.add_variable(StataVariable::new("s", column)).unwrap();
            let key = data.falling_key(0, false, 1);
            for a in 0..texts.len() {
                for b in 0..texts.len() {
                    assert_eq!(key.cmp_rows(a, b), texts[b].cmp(texts[a]));
                }
            }
        }
    }
}
