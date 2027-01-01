//! The analysis times that `stset` gives to the rows: each row by itself, or with `id()` all rows
//! of a subject together.

use super::records::is_missing;
use super::{combine_exit_time, combine_start_time};
use crate::dataset::{ColumnData, RowGroups};

/// What `origin()`, `enter()` or `exit()` say about the rows.
pub(super) struct Moments {
    /// The rows with the event.
    pub(super) event: Option<Vec<bool>>,
    pub(super) time: TimeValues,
}

pub(super) enum TimeValues {
    Same(Option<f64>),
    /// Not a number where the time is missing.
    Each(Vec<f64>),
}

impl Moments {
    fn time(&self, row: usize) -> Option<f64> {
        match &self.time {
            TimeValues::Same(time) => *time,
            TimeValues::Each(times) => Some(times[row]).filter(|time| !time.is_nan()),
        }
    }

    fn is_event(&self, row: usize) -> bool {
        self.event.as_ref().is_some_and(|event| event[row])
    }
}

/// What `stset` knows about each row before it puts the rows of a subject together.
pub(super) struct Rows {
    /// The rows of `if` with a time and, with `id()`, a subject. The events and times of all of
    /// them count.
    pub(super) usable: Vec<bool>,
    /// The rows with a weight and a start. `None`: all.
    pub(super) complete: Option<Vec<bool>>,
    pub(super) time: Vec<f64>,
    pub(super) time0: Option<Vec<f64>>,
    pub(super) failed: Vec<bool>,
    pub(super) origin: Option<Moments>,
    pub(super) enter: Option<Moments>,
    pub(super) exit: Option<Moments>,
    /// `origin(min)`: the origin of all rows.
    pub(super) least_origin: Option<Option<f64>>,
    /// Whether a subject leaves at its first failure.
    pub(super) leaves_at_failure: bool,
    /// `None` for a scale of zero or a missing one.
    pub(super) scale: Option<f64>,
}

/// The analysis times of every row; not a number where a row is not used.
pub(super) struct Spells {
    pub(super) used: Vec<bool>,
    pub(super) start: Vec<f64>,
    pub(super) end: Vec<f64>,
    pub(super) failed: Vec<bool>,
    /// The origin of every usable row, with `origin()`.
    pub(super) origins: Vec<Option<f64>>,
}

/// The rows of the data by subject and time, and where each subject begins.
pub(super) struct Subjects {
    pub(super) rows: RowGroups,
    offsets: Vec<usize>,
}

impl Subjects {
    /// `rows` are the rows of the data in the order of `id` and the time.
    pub(super) fn new(rows: RowGroups, id: &ColumnData) -> Self {
        // Rows with the same subject and time are in one group.
        fn starts<K: PartialEq>(rows: &RowGroups, key: impl Fn(usize) -> K) -> Vec<usize> {
            let order = rows.row_order();
            let is_first =
                |&at: &usize| at == 0 || at == order.len() || key(order[at - 1]) != key(order[at]);
            rows.offsets().iter().copied().filter(is_first).collect()
        }
        let offsets = match id {
            ColumnData::Byte(cells) => starts(&rows, |row| cells[row].raw()),
            ColumnData::Int(cells) => starts(&rows, |row| cells[row].raw()),
            ColumnData::Long(cells) => starts(&rows, |row| cells[row].raw()),
            ColumnData::Float(cells) => starts(&rows, |row| cells[row].sort_key()),
            ColumnData::Double(cells) => starts(&rows, |row| cells[row].sort_key()),
            ColumnData::Str(_) | ColumnData::StrL(_) => starts(&rows, |row| id.str_bytes_at(row)),
        };
        Self { rows, offsets }
    }

    /// The rows of each subject by time, those with the same time in the order of the data.
    pub(super) fn iter(&self) -> impl Iterator<Item = &[usize]> {
        let order = self.rows.row_order();
        self.offsets.windows(2).map(|at| &order[at[0]..at[1]])
    }
}

fn earliest(times: impl Iterator<Item = f64>) -> Option<f64> {
    times.min_by(f64::total_cmp)
}

/// An origin, an entry and an exit.
type Limits = (Option<f64>, Option<f64>, Option<f64>);

impl Rows {
    /// The rows that can be used by their time and their `id`.
    pub(super) fn usable(time: &[f64], id: Option<&ColumnData>) -> Vec<bool> {
        let id = id.filter(|id| id.has_any_missing());
        let has_id = |row: usize| id.is_none_or(|id| !is_missing(id, row));
        let rows = time.iter().enumerate();
        rows.map(|(row, time)| !time.is_nan() && has_id(row))
            .collect()
    }

    /// The first time with an event of `moments` in `rows`.
    fn event(&self, moments: Option<&Moments>, rows: impl Iterator<Item = usize>) -> Option<f64> {
        let moments = moments.filter(|moments| moments.event.is_some())?;
        let rows = rows.filter(|&row| moments.is_event(row));
        earliest(rows.map(|row| self.time[row]))
    }

    /// The start, the end and the exit of a row, measured from the origin in `limits`. A missing
    /// origin (with `origin()`) or entry (with `enter()`) excludes the row, as does no weight or
    /// start; a missing exit, which is not a number here, never censors.
    fn resolve(&self, row: usize, (origin, enter, exit): Limits) -> Option<(f64, f64, f64)> {
        let origin = match self.origin {
            Some(_) => origin?,
            None => 0.0,
        };
        if self
            .complete
            .as_ref()
            .is_some_and(|complete| !complete[row])
        {
            return None;
        }
        let Some(scale) = self.scale else {
            let is_known = self.enter.is_some() || self.time0.is_some();
            return (!is_known).then_some((0.0, f64::NAN, f64::NAN));
        };
        let measured = |time: f64| (time - origin) / scale;
        let mut start = match &self.time0 {
            Some(time0) => 0.0f64.max(measured(time0[row])),
            None => 0.0,
        };
        if self.enter.is_some() {
            start = start.max(measured(enter?));
        }
        let exit = exit.map_or(f64::NAN, measured);
        Some((start, measured(self.time[row]), exit))
    }

    pub(super) fn spells(self, subjects: Option<&Subjects>) -> Spells {
        let n = self.time.len();
        let mut spells = Spells {
            used: vec![false; n],
            start: vec![f64::NAN; n],
            end: vec![f64::NAN; n],
            failed: vec![false; n],
            origins: vec![None; if self.origin.is_some() { n } else { 0 }],
        };
        // The exit of each row, if any has one.
        let mut exits = Vec::new();
        match subjects {
            None => self.each_row(&mut spells, &mut exits),
            Some(subjects) => {
                let has_limits = [&self.origin, &self.enter, &self.exit].map(Option::is_some);
                let has_limits =
                    has_limits.contains(&true) || self.time0.is_some() && self.leaves_at_failure;
                let mut rows = Vec::new();
                for subject in subjects.iter() {
                    rows.clear();
                    rows.extend(subject.iter().copied().filter(|&row| self.usable[row]));
                    let limits = match has_limits {
                        true => self.limits(&rows),
                        false => (None, None, None),
                    };
                    for &row in &rows {
                        self.put(row, limits, &mut spells, &mut exits);
                    }
                    if rows.len() > 1 || self.time0.is_some() {
                        self.join(&mut rows, &mut spells);
                    }
                }
            }
        }
        // A record that ends after the exit of its subject ends there, censored.
        for (row, exit) in exits.into_iter().enumerate() {
            if spells.end[row] > exit {
                spells.end[row] = exit;
                spells.failed[row] = false;
            }
        }
        let has_no_scale = self.scale.is_none();
        for row in 0..n {
            // Black-box Stata 19.5: `scale(0)` / `scale(.)` gives `_t = .` with `_st = 1`,
            // `_t0 = 0` and `_d` as it is.
            let is_kept = spells.end[row] > spells.start[row]
                || has_no_scale && spells.end[row].is_nan() && spells.used[row];
            if !is_kept {
                spells.start[row] = f64::NAN;
                spells.end[row] = f64::NAN;
            }
            spells.used[row] = is_kept;
            spells.failed[row] &= is_kept;
        }
        spells
    }

    /// Puts the times of a row into `spells`, measured from `limits`.
    fn put(&self, row: usize, limits: Limits, spells: &mut Spells, exits: &mut Vec<f64>) {
        if let Some(origin) = spells.origins.get_mut(row) {
            *origin = limits.0;
        }
        if let Some((start, end, exit)) = self.resolve(row, limits) {
            spells.used[row] = true;
            spells.start[row] = start;
            spells.end[row] = end;
            spells.failed[row] = self.failed[row];
            if !exit.is_nan() {
                exits.resize(self.time.len(), f64::NAN);
                exits[row] = exit;
            }
        }
    }

    fn each_row(&self, spells: &mut Spells, exits: &mut Vec<f64>) {
        let usable = || (0..self.time.len()).filter(|&row| self.usable[row]);
        let first = |moments: &Option<Moments>| self.event(moments.as_ref(), usable());
        let events = [&self.origin, &self.enter, &self.exit].map(first);
        let time = |moments: &Option<Moments>, row| moments.as_ref().and_then(|m| m.time(row));
        for row in usable() {
            let origin = combine_start_time(events[0], time(&self.origin, row));
            let limits = (
                self.least_origin.unwrap_or(origin),
                combine_start_time(events[1], time(&self.enter, row)),
                combine_exit_time(events[2], time(&self.exit, row)),
            );
            self.put(row, limits, spells, exits);
        }
    }

    /// The origin, entry and exit of a subject with these usable `rows`.
    ///
    /// Black-box Stata 19.5: the event of a subject is at the earliest time of its rows with the
    /// event, and its time is the earliest one of all its rows. With both, `origin()` and `enter()`
    /// take the later one, `exit()` the earlier one.
    fn limits(&self, rows: &[usize]) -> Limits {
        let event = |moments| self.event(moments, rows.iter().copied());
        let time = |moments: Option<&Moments>| {
            let moments = moments?;
            earliest(rows.iter().filter_map(|&row| moments.time(row)))
        };
        let [origin, enter, exit] = [&self.origin, &self.enter, &self.exit].map(Option::as_ref);
        (
            self.least_origin
                .unwrap_or_else(|| combine_start_time(event(origin), time(origin))),
            combine_start_time(event(enter), time(enter)),
            if self.time0.is_some() && self.leaves_at_failure {
                let failed = rows.iter().filter(|&&row| self.failed[row]);
                earliest(failed.map(|&row| self.time[row]))
            } else {
                combine_exit_time(event(exit), time(exit))
            },
        )
    }

    /// Puts the records of a subject after each other. Its usable `rows` are in the order of their
    /// times.
    fn join(&self, rows: &mut Vec<usize>, spells: &mut Spells) {
        rows.retain(|&row| spells.used[row]);
        let rise = |two: &[usize]| spells.end[two[0]] < spells.end[two[1]];
        if !rows.windows(2).all(rise) {
            // Rounding can give several times the same end, and a negative scale turns them around.
            rows.sort_unstable();
            rows.sort_by(|&a, &b| spells.end[a].total_cmp(&spells.end[b]));
        }
        match &self.time0 {
            Some(time0) => self.drop_overlaps(time0, rows, spells),
            None => self.link(rows, spells),
        }
    }

    /// Black-box Stata 19.5: a record that starts before the end of the last one, used or not, is
    /// not used. Of records with the same end Stata takes any one first, here it is the first one of
    /// the data.
    fn drop_overlaps(&self, time0: &[f64], rows: &[usize], spells: &mut Spells) {
        let mut last_end = f64::NEG_INFINITY;
        for &row in rows {
            let (start, end) = (time0[row], self.time[row]);
            if start < last_end || start >= end {
                spells.drop_row(row);
            }
            if start < end {
                last_end = end;
            }
        }
    }

    /// Each record starts where the last one of its subject ended.
    ///
    /// Black-box Stata 19.5: without `exit()` (or with `exit(failure)`), a subject leaves at its first
    /// failure, so later records are excluded (`_st = 0`); any `exit(time ...)` or `exit(var==numlist
    /// ...)` keeps it at risk after a failure. Links and ties use the end times before `exit()`
    /// censors.
    fn link(&self, rows: &[usize], spells: &mut Spells) {
        let mut last_end: Option<f64> = None;
        let mut failed = false;
        let mut rest = rows;
        while let Some((&first, later)) = rest.split_first() {
            let end = spells.end[first];
            let same = later.iter().take_while(|&&row| spells.end[row] == end);
            let (tied, later) = rest.split_at(1 + same.count());
            rest = later;
            let is_failure = self.leaves_at_failure && tied.iter().any(|&row| spells.failed[row]);
            if failed || tied.len() > 1 {
                if !failed {
                    last_end = Some(end);
                }
                for &row in tied {
                    spells.drop_row(row);
                }
            } else {
                let start = spells.start[first];
                spells.start[first] = last_end.map_or(start, |last_end| last_end.max(start));
                last_end = Some(end);
            }
            failed |= is_failure;
        }
    }
}

impl Spells {
    fn drop_row(&mut self, row: usize) {
        self.used[row] = false;
        self.start[row] = f64::NAN;
        self.end[row] = f64::NAN;
        self.failed[row] = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{PackedByte, PackedDouble, StataDataset, StataVariable};

    const IDS: u64 = 3;

    /// What the rows of one subject become, each looked up by itself among all others.
    fn one_by_one(rows: &Rows, id: &[i8]) -> Vec<Option<(f64, f64, bool)>> {
        let n = rows.time.len();
        let of_subject = |row: usize| (0..n).filter(move |&i| rows.usable[i] && id[i] == id[row]);
        let limits = |row: usize| {
            let first = |moments: &Option<Moments>| {
                let moments = moments.as_ref()?;
                let event = of_subject(row).filter(|&i| moments.is_event(i));
                let event = event.map(|i| rows.time[i]).reduce(f64::min);
                let time = of_subject(row).filter_map(|i| moments.time(i));
                Some((event, time.reduce(f64::min)))
            };
            let later = |both: Option<(Option<f64>, Option<f64>)>| {
                both.and_then(|(a, b)| a.into_iter().chain(b).reduce(f64::max))
            };
            let exit = match rows.time0.is_some() && rows.leaves_at_failure {
                true => of_subject(row)
                    .filter(|&i| rows.failed[i])
                    .map(|i| rows.time[i]),
                false => {
                    let (a, b) = first(&rows.exit).unwrap_or_default();
                    return (
                        later(first(&rows.origin)),
                        later(first(&rows.enter)),
                        a.into_iter().chain(b).reduce(f64::min),
                    );
                }
            };
            let exit = exit.reduce(f64::min);
            (later(first(&rows.origin)), later(first(&rows.enter)), exit)
        };
        let resolved = |row: usize| {
            let known = rows.usable[row].then(|| rows.resolve(row, limits(row)));
            known.flatten()
        };
        let spell = |row: usize| {
            let (mut start, mut end, exit) = resolved(row)?;
            let others = of_subject(row).filter(|&i| i != row);
            let others: Vec<_> = others.filter_map(|i| Some((i, resolved(i)?))).collect();
            let mut failed = rows.failed[row];
            if let Some(time0) = &rows.time0 {
                let before = others
                    .iter()
                    .filter(|(i, other)| (other.1, *i) < (end, row));
                let before = before.filter(|(i, _)| time0[*i] < rows.time[*i]);
                let last = before.map(|(i, _)| rows.time[*i]).reduce(f64::max);
                if time0[row] >= rows.time[row] || last.is_some_and(|last| time0[row] < last) {
                    return None;
                }
            } else {
                let before = || others.iter().filter(|(_, other)| other.1 < end);
                let has_failed = rows.leaves_at_failure && before().any(|(i, _)| rows.failed[*i]);
                if has_failed || others.iter().any(|(_, other)| other.1 == end) {
                    return None;
                }
                start = before().map(|(_, other)| other.1).fold(start, f64::max);
            }
            if end > exit {
                (end, failed) = (exit, false);
            }
            (end > start).then_some((start, end, failed))
        };
        (0..n).map(spell).collect()
    }

    #[test]
    fn records_of_a_subject_are_linked_as_if_looked_up_one_by_one() {
        let mut state = 12_u64;
        let mut draw = move |below: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % below
        };
        let mut kept = 0;
        for case in 0..3000 {
            let n = 1 + draw(12) as usize;
            let mut times = |missing: u64| -> Vec<f64> {
                let time = |draw: &mut dyn FnMut(u64) -> u64| match draw(missing) {
                    0 => f64::NAN,
                    _ => draw(9) as f64 / 2.0,
                };
                (0..n).map(|_| time(&mut draw)).collect()
            };
            let (time, time0, given) = (times(12), times(12), [times(3), times(3), times(3)]);
            let id: Vec<i8> = (0..n).map(|_| draw(IDS) as i8).collect();
            let mut marks =
                |share: u64| -> Vec<bool> { (0..n).map(|_| draw(share) == 0).collect() };
            let events = [marks(4), marks(4), marks(4)];
            let failed = marks(3);
            let mut options = events.into_iter().zip(given).map(|(event, time)| {
                let time = match draw(3) {
                    0 => TimeValues::Same((draw(2) == 0).then_some(1.5)),
                    _ => TimeValues::Each(time),
                };
                let event = (draw(2) == 0).then_some(event);
                (draw(3) == 0).then_some(Moments { event, time })
            });
            let [origin, enter, exit] = std::array::from_fn(|_| options.next().flatten());
            drop(options);
            let time0 = (draw(3) == 0).then_some(time0);
            let mut data = StataDataset::new();
            data.set_obs(n).unwrap();
            let ids = ColumnData::Byte(id.iter().map(|&id| PackedByte::finite(id)).collect());
            let cells = time.iter().map(|&time| PackedDouble::from_f64_lossy(time));
            let cells = ColumnData::Double(cells.collect());
            data.add_variable(StataVariable::new("id", ids)).unwrap();
            data.add_variable(StataVariable::new("t", cells)).unwrap();
            let id_column = data.variable("id").unwrap().data();
            let rows = Rows {
                usable: Rows::usable(&time, Some(id_column)),
                complete: (time0.as_ref())
                    .map(|time0| time0.iter().map(|time| !time.is_nan()).collect()),
                time,
                time0,
                failed,
                origin,
                enter,
                exit,
                least_origin: None,
                leaves_at_failure: draw(2) == 0,
                scale: Some([1.0, 3.0][draw(2) as usize]),
            };
            let wanted = one_by_one(&rows, &id);
            let subjects = data.group_all_rows_sorted_with_threads(&[0, 1], 1);
            let spells = rows.spells(Some(&Subjects::new(subjects, id_column)));
            for (row, wanted) in wanted.into_iter().enumerate() {
                let found = (spells.start[row], spells.end[row], spells.failed[row]);
                assert_eq!(
                    spells.used[row].then_some(found),
                    wanted,
                    "case {case}, row {row}"
                );
                assert_eq!(spells.used[row], !spells.end[row].is_nan());
                kept += usize::from(spells.used[row]);
            }
        }
        assert!(kept > 3000, "{kept}");
    }
}
