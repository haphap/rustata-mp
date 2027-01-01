//! Numbers for the panels and clusters of the rows of a sample, counted by first appearance.

use std::collections::HashMap;
use std::hash::Hash;

use crate::dataset::{ColumnData, FxBuildHasher, StrLValue};
use crate::estimation::ml_common::whole_number_groups;
use crate::estimation::result::FeKeyAtom;

/// The group of each value and the first place of each group. Zero has no sign here.
pub(crate) fn number_groups(values: &[f64]) -> (Vec<usize>, Vec<usize>) {
    let groups = whole_number_groups(values).map_or_else(
        || number_keys(values.iter().map(|v| (v + 0.0).to_bits())),
        |(groups, _)| groups,
    );
    let mut first = Vec::new();
    for (at, &group) in groups.iter().enumerate() {
        if group == first.len() {
            first.push(at);
        }
    }
    (groups, first)
}

/// The group of each of the `rows` of a column, and how many there are. Every kind of missing value
/// is a group of its own, and so is a `strL` that is not a text.
pub(crate) fn number_cells(column: &ColumnData, rows: &[usize]) -> (Vec<usize>, usize) {
    let groups = match column {
        ColumnData::StrL(texts) => number_keys(rows.iter().map(|&row| {
            let text = &texts[row];
            (matches!(text, StrLValue::Text(_)), text.as_bytes())
        })),
        _ => {
            let (groups, count) = number_rows(column, rows);
            return (
                groups.into_iter().map(|group| group as usize).collect(),
                count,
            );
        }
    };
    let count = groups.iter().max().map_or(0, |last| last + 1);
    (groups, count)
}

/// The group of each of the `rows` of a column, and how many there are. Every kind of missing value
/// is a group of its own, and texts are the same if their bytes are.
pub(crate) fn number_rows(column: &ColumnData, rows: &[usize]) -> (Vec<u32>, usize) {
    match column {
        ColumnData::Byte(cells) => number_whole(rows, |row| i64::from(cells[row].raw())),
        ColumnData::Int(cells) => number_whole(rows, |row| i64::from(cells[row].raw())),
        ColumnData::Long(cells) => number_whole(rows, |row| i64::from(cells[row].raw())),
        ColumnData::Float(cells) => number_floating(rows, |row| f64::from(cells[row].raw())),
        ColumnData::Double(cells) => number_floating(rows, |row| cells[row].raw()),
        ColumnData::Str(texts) => count_keys(rows.iter().map(|&row| texts.bytes_at(row))),
        ColumnData::StrL(texts) => count_keys(rows.iter().map(|&row| texts[row].as_bytes())),
    }
}

/// The rows of each key in the order of the keys, as places in `rows` that ascend. The rows without
/// a key, which are missing, come first.
pub(crate) fn places_by_key(
    column: &ColumnData,
    rows: &[usize],
) -> Vec<(Option<FeKeyAtom>, Vec<usize>)> {
    let (groups, count) = number_rows(column, rows);
    let mut sizes = vec![0; count];
    for &group in &groups {
        sizes[group as usize] += 1;
    }
    let mut places: Vec<Vec<usize>> = sizes.into_iter().map(Vec::with_capacity).collect();
    for (place, group) in groups.into_iter().enumerate() {
        places[group as usize].push(place);
    }
    let keyed = |places: Vec<usize>| (FeKeyAtom::from_cell(column, rows[places[0]]), places);
    let mut by_key: Vec<_> = places.into_iter().map(keyed).collect();
    by_key.sort_by(|a, b| a.0.cmp(&b.0));
    // Several values can have one key: the kinds of missing values, and texts that look alike.
    by_key.dedup_by(|next, group| {
        let same = next.0 == group.0;
        if same {
            group.1.append(&mut next.1);
            group.1.sort_unstable();
        }
        same
    });
    by_key
}

/// Groups of floating numbers. Many a variable of this type has whole numbers.
fn number_floating(rows: &[usize], value: impl Fn(usize) -> f64) -> (Vec<u32>, usize) {
    // A missing value is far beyond the whole numbers of 64 bits.
    let is_whole = |row: usize| value(row) as i64 as f64 == value(row);
    if rows.iter().all(|&row| is_whole(row)) {
        number_whole(rows, |row| value(row) as i64)
    } else {
        // Zero has no sign here.
        count_keys(rows.iter().map(|&row| (value(row) + 0.0).to_bits()))
    }
}

/// Groups of whole numbers: with a table if they lie close together.
fn number_whole(rows: &[usize], value: impl Fn(usize) -> i64) -> (Vec<u32>, usize) {
    let values = || rows.iter().map(|&row| value(row));
    let (low, high) = values().fold((i64::MAX, i64::MIN), |(low, high), v| {
        (low.min(v), high.max(v))
    });
    let span = high
        .checked_sub(low)
        .and_then(|span| usize::try_from(span).ok());
    let Some(span) = span.filter(|&span| span / 4 <= rows.len()) else {
        return count_keys(values());
    };
    // The group plus one, 0 for a number that has not appeared yet.
    let mut table = vec![0_u32; span + 1];
    let mut count = 0;
    let groups = values().map(|v| {
        let group = &mut table[(v - low) as usize];
        if *group == 0 {
            count += 1;
            *group = count;
        }
        *group - 1
    });
    (groups.collect(), count as usize)
}

/// The number of each key, and how many different ones there are.
fn count_keys<K: Hash + Eq + Copy>(keys: impl Iterator<Item = K>) -> (Vec<u32>, usize) {
    let mut numbers: HashMap<K, u32, FxBuildHasher> = HashMap::default();
    let numbered = keys_with_numbers(keys, &mut numbers, |count| count as u32).collect();
    (numbered, numbers.len())
}

fn number_keys<K: Hash + Eq + Copy>(keys: impl Iterator<Item = K>) -> Vec<usize> {
    keys_with_numbers(keys, &mut HashMap::default(), |count| count).collect()
}

/// Rows of a group mostly follow each other, so the last key is compared first.
fn keys_with_numbers<K: Hash + Eq + Copy, N: Copy>(
    keys: impl Iterator<Item = K>,
    numbers: &mut HashMap<K, N, FxBuildHasher>,
    number: impl Fn(usize) -> N,
) -> impl Iterator<Item = N> {
    let mut last: Option<(K, N)> = None;
    keys.map(move |key| match last {
        Some((same, number)) if same == key => number,
        _ => {
            let next = number(numbers.len());
            let number = *numbers.entry(key).or_insert(next);
            last = Some((key, number));
            number
        }
    })
}

/// The group of each text and how many there are, as the text says that Stata shows for these
/// bytes. `None` if one of them is no UTF-8: several texts can look alike then.
pub(crate) fn number_texts<'a>(
    texts: impl Iterator<Item = &'a [u8]>,
) -> Option<(Vec<usize>, usize)> {
    let mut numbers: HashMap<&[u8], usize, FxBuildHasher> = HashMap::default();
    let groups = keys_with_numbers(texts, &mut numbers, |count| count).collect();
    let readable = numbers.keys().all(|text| std::str::from_utf8(text).is_ok());
    readable.then_some((groups, numbers.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{StataNum, StataStorageType, StataValue};
    use crate::session::StataMissing;

    #[test]
    fn groups_count_by_first_appearance() {
        let groups = |values: &[f64]| number_groups(values);
        assert_eq!(groups(&[]), (vec![], vec![]));
        assert_eq!(groups(&[7.0, 7.0]), (vec![0, 0], vec![0]));
        let whole = [3.0, -2.0, 3.0, 0.0, -0.0, -2.0, 1.0];
        assert_eq!(
            groups(&whole),
            (vec![0, 1, 0, 2, 2, 1, 3], vec![0, 1, 3, 6])
        );
        let halves = whole.map(|v| v / 2.0);
        assert_eq!(groups(&halves), groups(&whole));
        let far = whole.map(|v| v * 1e12);
        assert_eq!(groups(&far), groups(&whole));
    }

    #[test]
    fn cells_of_every_type_are_numbered() {
        let rows = [4, 0, 1, 2, 3, 0];
        let texts = ["b", "", "a", "b", "a "];
        let mut column = ColumnData::empty_of_type(StataStorageType::Str(2), texts.len());
        let mut long = ColumnData::empty_of_type(StataStorageType::StrL, texts.len());
        for (row, text) in texts.iter().enumerate() {
            let value = StataValue::Str((*text).to_string());
            column.set_value(row, value.clone()).unwrap();
            long.set_value(row, value).unwrap();
        }
        let wanted = (vec![0, 1, 2, 3, 1, 1], 4);
        assert_eq!(number_cells(&column, &rows), wanted);
        assert_eq!(number_cells(&long, &rows), wanted);
        if let ColumnData::StrL(cells) = &mut long {
            cells[3] = StrLValue::Binary(b"b".to_vec());
        }
        assert_eq!(number_cells(&long, &rows), (vec![0, 1, 2, 3, 4, 1], 5));
        assert_eq!(number_cells(&column, &[]), (vec![], 0));
        assert_eq!(number_rows(&long, &rows), (vec![0, 1, 2, 3, 1, 1], 4));
    }

    /// Against a table of all values that were seen before.
    #[test]
    fn numbers_of_every_type_are_numbered_by_first_appearance() {
        let mut state = 7_u64;
        let mut draw = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            state >> 33
        };
        for kind in [
            StataStorageType::Byte,
            StataStorageType::Int,
            StataStorageType::Long,
            StataStorageType::Float,
            StataStorageType::Double,
        ] {
            for (spread, unit) in [(3, 1.0), (90, 1.0), (1 << 30, 1.0), (40, 0.25), (9, 1e30)] {
                let n = 500;
                let mut column = ColumnData::empty_of_type(kind, n);
                for row in 0..n {
                    let value = match draw() % 9 {
                        0 => StataNum::Missing(StataMissing::ALL[(draw() % 3) as usize]),
                        1 => StataNum::Finite(-0.0),
                        _ => StataNum::Finite(((draw() % spread) as f64 - 1.0) * unit),
                    };
                    column.set_value(row, StataValue::Numeric(value)).unwrap();
                }
                let some: Vec<usize> = (0..n).filter(|_| draw() % 4 > 0).collect();
                let finite =
                    |row: &usize| matches!(column.get_num(*row), Some(StataNum::Finite(_)));
                let known: Vec<usize> = some.iter().copied().filter(finite).collect();
                for rows in [some, known] {
                    let mut seen = Vec::new();
                    let wanted: Vec<u32> = (rows.iter())
                        .map(|&row| {
                            let key = column.native_num_sort_key(row);
                            let at = seen.iter().position(|old| *old == key);
                            at.unwrap_or_else(|| {
                                seen.push(key);
                                seen.len() - 1
                            }) as u32
                        })
                        .collect();
                    assert_eq!(number_rows(&column, &rows), (wanted, seen.len()));
                }
            }
        }
    }

    #[test]
    fn places_come_in_the_order_of_their_keys() {
        let values = [2.5, 7.0, -1.0, 2.5, 7.0, -3.5, 0.0];
        let mut column = ColumnData::empty_of_type(StataStorageType::Double, 9);
        for (row, value) in values.into_iter().enumerate() {
            let value = StataValue::Numeric(StataNum::Finite(value));
            column.set_value(row, value).unwrap();
        }
        let tag = StataValue::Numeric(StataNum::Missing(StataMissing::ALL[2]));
        column.set_value(8, tag).unwrap();
        let rows = [8, 0, 1, 2, 3, 7, 4, 5, 6];
        // A map from the keys, row by row, gives the same.
        let mut wanted = std::collections::BTreeMap::<_, Vec<usize>>::new();
        for (place, &row) in rows.iter().enumerate() {
            let key = FeKeyAtom::from_cell(&column, row);
            wanted.entry(key).or_default().push(place);
        }
        let got = places_by_key(&column, &rows);
        assert_eq!(got, wanted.into_iter().collect::<Vec<_>>());
        assert_eq!(got[0], (None, vec![0, 5]));
        assert_eq!(places_by_key(&column, &[]), vec![]);
    }

    #[test]
    fn texts_that_are_no_utf8_are_left_to_the_caller() {
        let texts = |texts: &[&'static [u8]]| number_texts(texts.iter().copied());
        assert_eq!(texts(&[b"b", b"", b"b", b"a"]), Some((vec![0, 1, 0, 2], 3)));
        assert_eq!(texts(&[b"b", b"\xff"]), None);
        assert_eq!(texts(&[]), Some((vec![], 0)));
    }
}
