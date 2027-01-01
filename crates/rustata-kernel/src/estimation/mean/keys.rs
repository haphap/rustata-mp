//! The distinct values of variables, and which of them each row has.

use std::collections::BTreeMap;

use crate::dataset::ColumnData;
use crate::estimation::group_numbers::number_rows;
use crate::session::SessionError;

/// The distinct `keys` in ascending order, and the place of every key among them.
fn number_keys<K: Ord>(keys: Vec<K>) -> (Vec<K>, Vec<usize>) {
    let mut seen: BTreeMap<K, usize> = BTreeMap::new();
    let ids: Vec<usize> = keys
        .into_iter()
        .map(|key| {
            let next = seen.len();
            *seen.entry(key).or_insert(next)
        })
        .collect();
    let mut places = vec![0; seen.len()];
    let mut distinct = Vec::with_capacity(seen.len());
    for (place, (key, id)) in seen.into_iter().enumerate() {
        places[id] = place;
        distinct.push(key);
    }
    (distinct, ids.into_iter().map(|id| places[id]).collect())
}

/// The distinct keys that the `rows` of a column have, in ascending order, and the place of the
/// key of every row among them. Rows with equal cells need to have equal keys. The error is that
/// of the first row without a key.
pub(super) fn number_cells_by<K: Ord>(
    column: &ColumnData,
    rows: &[usize],
    key: impl Fn(usize) -> Result<K, SessionError>,
) -> Result<(Vec<K>, Vec<usize>), SessionError> {
    // The groups count by first appearance.
    let (groups, count) = number_rows(column, rows);
    let mut keys = Vec::with_capacity(count);
    for (&group, &row) in groups.iter().zip(rows) {
        if group as usize == keys.len() {
            keys.push(key(row)?);
        }
    }
    let (distinct, places) = number_keys(keys);
    let places = groups.into_iter().map(|group| places[group as usize]);
    Ok((distinct, places.collect()))
}

/// The distinct combinations of levels in ascending order, and the place of every row's among them.
/// Each variable comes with its levels and the place of every row's level.
pub(super) fn combine_levels(
    n_rows: usize,
    variables: Vec<(Vec<i64>, Vec<usize>)>,
) -> (Vec<Vec<i64>>, Vec<usize>) {
    let mut variables = variables.into_iter();
    let Some((levels, mut places)) = variables.next() else {
        return (vec![Vec::new()], vec![0; n_rows]);
    };
    let mut combined: Vec<Vec<i64>> = levels.into_iter().map(|level| vec![level]).collect();
    for (levels, of_row) in variables {
        let codes = places
            .iter()
            .zip(&of_row)
            .map(|(before, level)| before * levels.len() + level);
        let (codes, of_row) = number_codes(codes.collect(), combined.len() * levels.len());
        let with_level = |code: usize| {
            let mut key = combined[code / levels.len()].clone();
            key.push(levels[code % levels.len()]);
            key
        };
        combined = codes.into_iter().map(with_level).collect();
        places = of_row;
    }
    (combined, places)
}

/// [`number_keys`] of numbers below `end`: with a table if there are not many more than rows.
fn number_codes(codes: Vec<usize>, end: usize) -> (Vec<usize>, Vec<usize>) {
    if end / 4 > codes.len() + 16_384 {
        return number_keys(codes);
    }
    let mut places = vec![None; end];
    for &code in &codes {
        places[code] = Some(0);
    }
    let mut distinct = Vec::new();
    for (code, place) in places.iter_mut().enumerate() {
        if let Some(place) = place {
            *place = distinct.len();
            distinct.push(code);
        }
    }
    let of_code = codes.into_iter().map(|code| places[code].unwrap_or(0));
    let of_code = of_code.collect();
    (distinct, of_code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combinations_of_levels_stand_in_order() {
        assert_eq!(combine_levels(2, Vec::new()), (vec![vec![]], vec![0, 0]));
        let first = (vec![2, 5, 9], vec![2, 0, 0, 2, 1]);
        let second = (vec![1, 3], vec![0, 1, 0, 1, 1]);
        let wanted = vec![vec![2, 1], vec![2, 3], vec![5, 3], vec![9, 1], vec![9, 3]];
        let both = combine_levels(5, vec![first.clone(), second.clone()]);
        assert_eq!(both, (wanted, vec![3, 1, 0, 4, 2]));
        let (all, places) = combine_levels(5, vec![first.clone(), second, first]);
        assert_eq!(all[places[4]], [5, 3, 5]);
        assert_eq!(all.len(), 5);
    }

    #[test]
    fn a_table_numbers_codes_like_a_tree() {
        let codes: Vec<usize> = (0..500).map(|i| i * 7_919 % 1_000 / 3).collect();
        assert_eq!(number_codes(codes.clone(), 334), number_keys(codes.clone()));
        assert_eq!(number_codes(codes.clone(), 900_000), number_keys(codes));
        assert_eq!(number_codes(Vec::new(), 0), (Vec::new(), Vec::new()));
    }
}
