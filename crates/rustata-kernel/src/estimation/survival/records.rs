//! The records of `stset` data: their columns read once, their groups numbered once, and their order
//! by time.

use std::cmp::Ordering;
use std::collections::HashMap;

use crate::byte_text::bytes_to_text;
use crate::dataset::{ColumnData, FxBuildHasher, PackedDouble, StataDataset, StataNum, StataValue};
use crate::estimation::group_numbers::number_rows;
use crate::estimation::ml_common::fmt_value;
use crate::runtime::expr::{Expr, eval_expr, parse_expr};
use crate::session::{SessionError, StataSession};

/// The records that `_st` selects in some rows, in the order of the data.
#[derive(Default)]
pub(in crate::estimation) struct Records {
    pub(in crate::estimation) rows: Vec<usize>,
    pub(in crate::estimation) start: Vec<f64>,
    pub(in crate::estimation) end: Vec<f64>,
    pub(in crate::estimation) failed: Vec<bool>,
    /// `None` if every record counts once.
    pub(super) weights: Option<Vec<f64>>,
}

impl Records {
    /// The records in the rows of `mask`. Those without a weight do not count.
    pub(in crate::estimation) fn read(
        session: &StataSession,
        mask: &[bool],
    ) -> Result<Self, SessionError> {
        let data = session.dataset();
        let column = |name: &str| data.variable(name).expect("stset").data();
        let used = column("_st").values_or_nan(mask);
        let end = column("_t").values_or_nan(mask);
        let start = column("_t0").values_or_nan(mask);
        let failed = column("_d").values_or_nan(mask);
        let is_used =
            |row: &usize| !used[*row].is_nan() && used[*row] != 0.0 && !end[*row].is_nan();
        let mut rows: Vec<usize> = (0..mask.len()).filter(is_used).collect();
        let weights = match data.characteristic("_dta", "st_wv").map(str::trim) {
            Some(text) if !text.is_empty() => {
                let expression = parse_expr(text)?;
                Some(weights_in_rows(session, &expression, &mut rows)?)
            }
            _ => None,
        };
        let or_zero = |value: f64| if value.is_nan() { 0.0 } else { value };
        let pick = |values: Vec<f64>| match rows.len() == values.len() {
            true => values,
            false => rows.iter().map(|&row| values[row]).collect(),
        };
        let mut start = pick(start);
        start.iter_mut().for_each(|start| *start = or_zero(*start));
        let failed = pick(failed);
        Ok(Self {
            start,
            end: pick(end),
            failed: failed.into_iter().map(|d| or_zero(d) != 0.0).collect(),
            weights,
            rows,
        })
    }

    pub(in crate::estimation) fn len(&self) -> usize {
        self.rows.len()
    }

    pub(in crate::estimation) fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub(in crate::estimation) fn weight(&self, record: usize) -> f64 {
        self.weights.as_ref().map_or(1.0, |weights| weights[record])
    }

    pub(super) fn weights(&self) -> Option<&[f64]> {
        self.weights.as_deref()
    }

    /// Drops the records that miss a value of one of the variables `names`.
    pub(in crate::estimation) fn keep_complete(&mut self, data: &StataDataset, names: &[String]) {
        let columns = columns(data, names);
        if !columns.iter().any(|column| column.has_any_missing()) {
            return;
        }
        let keep: Vec<bool> = (self.rows.iter())
            .map(|&row| !columns.iter().any(|column| is_missing(column, row)))
            .collect();
        fn retain<T>(cells: &mut Vec<T>, keep: &[bool]) {
            let mut keep = keep.iter();
            cells.retain(|_| *keep.next().expect("one mark per record"));
        }
        retain(&mut self.rows, &keep);
        retain(&mut self.start, &keep);
        retain(&mut self.end, &keep);
        retain(&mut self.failed, &keep);
        if let Some(weights) = &mut self.weights {
            retain(weights, &keep);
        }
    }

    #[cfg(test)]
    pub(super) fn of(records: &[(f64, f64, bool, f64)]) -> Self {
        Self {
            rows: (0..records.len()).collect(),
            start: records.iter().map(|r| r.0).collect(),
            end: records.iter().map(|r| r.1).collect(),
            failed: records.iter().map(|r| r.2).collect(),
            weights: Some(records.iter().map(|r| r.3).collect()),
        }
    }
}

/// The weights in `rows`, which lose the rows without a positive one.
fn weights_in_rows(
    session: &StataSession,
    expression: &Expr,
    rows: &mut Vec<usize>,
) -> Result<Vec<f64>, SessionError> {
    // `stset` leaves the name of a variable here.
    let column = match expression {
        Expr::Ident(name) => session.dataset().variable(name),
        _ => None,
    };
    let column = column.filter(|var| var.data().is_numeric());
    let mut weights = Vec::with_capacity(rows.len());
    let mut kept = Vec::with_capacity(rows.len());
    for &row in rows.iter() {
        let value = match column {
            Some(var) => var.data().get_num(row),
            None => match eval_expr(expression, session, Some(row))? {
                StataValue::Numeric(value) => Some(value),
                _ => None,
            },
        };
        match value {
            Some(StataNum::Finite(weight)) if weight < 0.0 => {
                return Err(SessionError::not_implemented("sts with negative weights"));
            }
            Some(StataNum::Finite(weight)) if weight > 0.0 => {
                weights.push(weight);
                kept.push(row);
            }
            _ => {}
        }
    }
    *rows = kept;
    Ok(weights)
}

pub(super) fn columns<'a>(data: &'a StataDataset, names: &[String]) -> Vec<&'a ColumnData> {
    let columns = names.iter().filter_map(|name| data.variable(name));
    columns.map(|var| var.data()).collect()
}

/// Whether the cell is a missing number or an empty text.
pub(in crate::estimation) fn is_missing(column: &ColumnData, row: usize) -> bool {
    match column.str_bytes_at(row) {
        Some(text) => text.is_empty(),
        None => column.get_num(row).is_none_or(StataNum::is_missing),
    }
}

/// Groups of records.
pub(in crate::estimation) struct Groups {
    /// The group of each record.
    pub(in crate::estimation) of: Vec<u32>,
    /// The first record of each group.
    pub(in crate::estimation) first: Vec<usize>,
}

impl Groups {
    /// The records with equal values in all of the `columns`, which miss none, by first appearance.
    pub(super) fn by_appearance(columns: &[&ColumnData], records: &Records) -> Self {
        let mut groups = Self {
            of: vec![0; records.len()],
            first: Vec::new(),
        };
        for (i, column) in columns.iter().enumerate() {
            let (next, _) = number_rows(column, &records.rows);
            if i == 0 {
                groups.of = next;
                continue;
            }
            let mut numbers: HashMap<(u32, u32), u32, FxBuildHasher> = HashMap::default();
            for (group, next) in groups.of.iter_mut().zip(next) {
                let number = numbers.len() as u32;
                *group = *numbers.entry((*group, next)).or_insert(number);
            }
        }
        for (record, &group) in groups.of.iter().enumerate() {
            if group as usize == groups.first.len() {
                groups.first.push(record);
            }
        }
        groups
    }

    /// The groups in the order of `sort` by the variables `names`, of which the records miss none.
    pub(in crate::estimation) fn sorted(
        data: &StataDataset,
        names: &[String],
        records: &Records,
    ) -> Self {
        let columns = columns(data, names);
        let mut groups = Self::by_appearance(&columns, records);
        groups.reorder(|&a, &b| {
            let (a, b) = (records.rows[a], records.rows[b]);
            let by_column = columns.iter().map(|column| column.cmp_rows(a, b));
            by_column.fold(Ordering::Equal, Ordering::then)
        });
        groups
    }

    /// Puts the groups in the order in which `compare` puts their first records.
    pub(super) fn reorder(&mut self, compare: impl Fn(&usize, &usize) -> Ordering) {
        let in_order = |pair: &[usize]| compare(&pair[0], &pair[1]).is_le();
        if self.first.windows(2).all(in_order) {
            return;
        }
        let mut order: Vec<usize> = (0..self.len()).collect();
        order.sort_by(|&a, &b| compare(&self.first[a], &self.first[b]));
        let mut place = vec![0; order.len()];
        for (new, &old) in order.iter().enumerate() {
            place[old] = new as u32;
        }
        self.renumber(&place, order.len());
    }

    /// The groups in the order of the texts of their values, and these texts: 10 comes before 9.
    pub(super) fn by_text(
        data: &StataDataset,
        names: &[String],
        records: &Records,
    ) -> (Self, Vec<Vec<String>>) {
        let columns = columns(data, names);
        let mut groups = Self::by_appearance(&columns, records);
        let text_of = |&record: &usize| -> Vec<String> {
            let cells = columns
                .iter()
                .map(|column| column.get(records.rows[record]));
            cells.flatten().map(cell_text).collect()
        };
        let texts: Vec<Vec<String>> = groups.first.iter().map(text_of).collect();
        let mut order: Vec<usize> = (0..texts.len()).collect();
        // This keeps groups with the same texts by first appearance.
        order.sort_by(|&a, &b| texts[a].cmp(&texts[b]));
        let mut place = vec![0; order.len()];
        let mut names: Vec<Vec<String>> = Vec::with_capacity(order.len());
        for old in order {
            // Different bytes that look alike are one group.
            if names.last() != Some(&texts[old]) {
                names.push(texts[old].clone());
            }
            place[old] = names.len() as u32 - 1;
        }
        groups.renumber(&place, names.len());
        (groups, names)
    }

    /// Gives the group `i` the number `place[i]`. Of several with the same number the first counts.
    fn renumber(&mut self, place: &[u32], count: usize) {
        for group in &mut self.of {
            *group = place[*group as usize];
        }
        let mut first = vec![usize::MAX; count];
        for (&new, &record) in place.iter().zip(&self.first) {
            let first = &mut first[new as usize];
            *first = record.min(*first);
        }
        self.first = first;
    }

    pub(in crate::estimation) fn len(&self) -> usize {
        self.first.len()
    }

    /// `items` with those of a group together and in their order, and where each group begins.
    pub(in crate::estimation) fn split<T: Copy + Default>(
        &self,
        items: &[T],
        record: impl Fn(T) -> usize,
    ) -> (Vec<T>, Vec<usize>) {
        let mut offsets = vec![0; self.len() + 1];
        for &item in items {
            offsets[self.of[record(item)] as usize + 1] += 1;
        }
        for group in 0..self.len() {
            offsets[group + 1] += offsets[group];
        }
        let mut next = offsets.clone();
        let mut out = vec![T::default(); items.len()];
        for &item in items {
            let next = &mut next[self.of[record(item)] as usize];
            out[*next] = item;
            *next += 1;
        }
        (out, offsets)
    }
}

/// The text that names a group by one of its values.
fn cell_text(value: StataValue) -> String {
    match value {
        StataValue::Numeric(StataNum::Finite(x)) => fmt_value(x),
        StataValue::Numeric(_) => String::new(),
        StataValue::Str(text) => text,
        StataValue::StrBytes(bytes) => bytes_to_text(&bytes).into_owned(),
        StataValue::StrL(text) => bytes_to_text(text.as_bytes()).into_owned(),
    }
}

/// A time as a number with the same order, and a record.
pub(in crate::estimation) type TimedRecord = (u64, u32);

pub(super) fn time_key(time: f64) -> u64 {
    PackedDouble::from_raw(time).sort_key()
}

/// The time of a key.
pub(super) fn time_of(key: u64) -> f64 {
    const POSITIVE: u64 = 1 << 63;
    f64::from_bits(if key >= POSITIVE {
        key ^ POSITIVE
    } else {
        !key
    })
}

/// Records in the order of their times, those with the same time in the order of the data.
#[derive(Clone)]
pub(in crate::estimation) struct ByTime {
    records: Vec<TimedRecord>,
    /// Where each group begins.
    offsets: Vec<usize>,
}

impl ByTime {
    /// The records and their `times` as one group.
    pub(in crate::estimation) fn new(
        times: impl Iterator<Item = (usize, f64)>,
        threads: usize,
    ) -> Self {
        let mut records: Vec<TimedRecord> = times
            .map(|(record, time)| (time_key(time), record as u32))
            .collect();
        if !records.is_sorted() {
            sort(&mut records, threads);
        }
        Self {
            offsets: vec![0, records.len()],
            records,
        }
    }

    pub(in crate::estimation) fn split(&self, groups: &Groups) -> Self {
        let (records, offsets) = groups.split(&self.records, |(_, record)| record as usize);
        Self { records, offsets }
    }

    pub(super) fn group(&self, group: usize) -> &[TimedRecord] {
        &self.records[self.offsets[group]..self.offsets[group + 1]]
    }
}

fn sort(records: &mut [TimedRecord], threads: usize) {
    use crate::dataset::sort_key_row_pairs_with_threads as sort;
    #[cfg(not(target_arch = "wasm32"))]
    if threads > 1
        && crate::parallel::is_worth_threads(
            records.len(),
            crate::parallel::PARALLEL_SORT_THRESHOLD,
        )
    {
        let sorted = crate::parallel::try_run_in_pool(threads, || sort(records, true, threads));
        if sorted.is_some() {
            return;
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = threads;
    sort(records, false, 1);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_keep_their_order_and_come_back() {
        let times = [
            -8.9e307,
            -2.5,
            -1e-300,
            0.0,
            5e-324,
            1.0,
            1.0 + f64::EPSILON,
            8.9e307,
        ];
        assert!(times.map(time_key).is_sorted());
        assert_eq!(times.map(|time| time_of(time_key(time))), times);
        assert_eq!(time_of(time_key(-0.0)).to_bits(), 0);
        let order = ByTime::new([3.0, -1.0, 3.0, 0.0].into_iter().enumerate(), 1);
        let records: Vec<u32> = order.group(0).iter().map(|r| r.1).collect();
        assert_eq!(records, [1, 3, 0, 2]);
    }

    /// Numbers of different size have different texts.
    #[test]
    fn groups_come_in_the_order_of_sort_or_of_their_texts() {
        let mut session = StataSession::new(std::env::temp_dir());
        let text = "
            clear
            set obs 7
            gen double x = .1
            replace x = 10 in 2/3
            replace x = 9 in 4
            replace x = .1 + 2^-55 in 5
            replace x = -1 in 7
            gen str2 s = cond(_n == 4, \"\", \"b\")
            replace s = \"a\" in 3
            gen byte used = 1
        ";
        crate::runtime::execute_source(&mut session, "groups.do", text, None).expect("setup");
        let data = session.dataset();
        let mut records = Records::of(&[(0.0, 1.0, true, 1.0); 7]);
        let x = vec!["x".to_string()];
        let groups = Groups::sorted(data, &x, &records);
        assert_eq!(groups.of, [1, 4, 4, 3, 2, 1, 0]);
        assert_eq!(groups.first, [6, 0, 4, 3, 1]);
        let (groups, texts) = Groups::by_text(data, &x, &records);
        assert_eq!(groups.of, [1, 3, 3, 4, 2, 1, 0]);
        assert_eq!(texts[3], ["10"]);
        assert_eq!(groups.first, [6, 0, 4, 1, 3]);
        let (members, offsets) = groups.split(&[6, 5, 4, 3, 2, 1, 0], |record| record);
        assert_eq!(members, [6, 5, 0, 4, 2, 1, 3]);
        assert_eq!(offsets, [0, 1, 3, 4, 6, 7]);
        let both = vec!["x".to_string(), "s".to_string()];
        records.keep_complete(data, &both);
        assert_eq!(records.rows, [0, 1, 2, 4, 5, 6]);
        let groups = Groups::sorted(data, &both, &records);
        assert_eq!(groups.of, [1, 4, 3, 2, 1, 0]);
        let none = Groups::sorted(data, &x, &Records::default());
        assert_eq!((none.of.len(), none.len()), (0, 0));
    }
}
