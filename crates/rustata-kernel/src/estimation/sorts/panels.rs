//! The commands for panel data, and `clogit`.

use std::cell::OnceCell;
use std::cmp::Ordering;

use super::{After, has_option};
use crate::commands::wrangle::cell_is_missing_at;
use crate::commands::{RowSelection, eval_row_selection, extract_if_in, split_options};
use crate::dataset::{ColumnData, EqualRows};
use crate::estimation::bootstrap::may_change;
use crate::session::inner_sorts::{Question, remembered};

/// The rows of the data as a model with panels sees them.
struct Panels<'a> {
    done: &'a After<'a>,
    /// The variable with the panels.
    panel: usize,
    /// What orders the rows of a panel, if they do not stand in that order.
    time: Option<usize>,
    sizes: OnceCell<Vec<usize>>,
    all: OnceCell<AllRows>,
}

/// What a look at all rows tells. One group of many has few of them, and in a loop over groups this
/// would take most of the time, so [`Panels`] does without where the rows of the sample and of their
/// panels tell enough.
struct AllRows {
    /// Whether each row is in the sample.
    kept: Vec<bool>,
    /// The number of the panel of each row.
    number: Vec<usize>,
    /// The rows in the order of their panels.
    by_panel: Vec<usize>,
}

/// A panel with rows that a model with fixed effects uses or could use.
struct Touched {
    /// One of its rows.
    row: usize,
    /// Whether it is in the sample.
    used: bool,
    /// How many of its rows have an outcome.
    outcomes: usize,
    /// How many of its rows are not left out.
    stays: usize,
}

/// Whether each of the sorts of a model with fixed effects finds work, and how many parts of panels
/// are left out in the end.
type Dropped = ([bool; 4], usize);

impl AllRows {
    /// Whether the rows are in order by `key`, as they stand or sorted by their panels.
    fn rises<K: PartialOrd>(&self, sorted: bool, key: impl Fn(usize) -> K) -> bool {
        if sorted {
            self.by_panel.iter().map(|&row| key(row)).is_sorted()
        } else {
            (0..self.kept.len()).map(key).is_sorted()
        }
    }
}

impl<'a> Panels<'a> {
    /// `time`: what orders the rows of a panel, if they do not stand in that order.
    fn new(done: &'a After<'a>, panel: usize, time: Option<usize>) -> Self {
        Self {
            done,
            panel,
            time,
            sizes: OnceCell::new(),
            all: OnceCell::new(),
        }
    }

    fn column(&self) -> &'a ColumnData {
        self.done.data().variables()[self.panel].data()
    }

    fn all(&self) -> &AllRows {
        self.all.get_or_init(|| {
            let rows = self.done.rows();
            let mut kept = vec![false; rows];
            self.done.sample().iter().for_each(|&row| kept[row] = true);
            let data = self.done.data();
            let threads = self.done.session.processors();
            let groups = data.group_all_rows_sorted_with_threads(&[self.panel], threads);
            let time = self.time.map(|at| data.variables()[at].data());
            let mut number = vec![0; rows];
            let mut by_panel = Vec::with_capacity(rows);
            for (at, group) in groups.iter().enumerate() {
                let first = by_panel.len();
                by_panel.extend_from_slice(group);
                if let Some(time) = time {
                    by_panel[first..].sort_by(|&a, &b| time.cmp_rows(a, b));
                }
                group.iter().for_each(|&row| number[row] = at);
            }
            AllRows {
                kept,
                number,
                by_panel,
            }
        })
    }

    /// How many rows of the sample each panel has that has some.
    fn sizes(&self) -> &[usize] {
        self.sizes.get_or_init(|| {
            let (data, threads) = (self.done.data(), self.done.session.processors());
            let sample = self.done.sample();
            if let Some(AllRows { number, .. }) = self.all.get() {
                let mut sizes = vec![0; number.iter().max().map_or(0, |last| last + 1)];
                sample.iter().for_each(|&row| sizes[number[row]] += 1);
                sizes.retain(|&size| size > 0);
                return sizes;
            }
            let groups = if sample.len() == self.done.rows() {
                data.group_all_rows_sorted_with_threads(&[self.panel], threads)
            } else {
                data.group_rows_sorted_with_threads(&[self.panel], sample, threads)
            };
            groups.iter().map(<[usize]>::len).collect()
        })
    }

    fn are_balanced(&self) -> bool {
        let sizes = self.sizes();
        let size = sizes.first().copied().unwrap_or(0);
        sizes.len() > 1 && size > 1 && sizes.iter().all(|&other| other == size)
    }

    /// Whether the rows, sorted by their panels, come in another order than they stand.
    fn moves(&self, sorted: bool) -> bool {
        sorted && self.time.is_some()
    }

    /// The row that is last when the rows are sorted by their panels.
    fn last_row(&self) -> Option<usize> {
        let data = self.done.data();
        let mut keys = vec![self.panel];
        keys.extend(self.time);
        let look = || {
            let by_key = |a: &usize, b: &usize| {
                let by_key = keys.iter().map(|&k| data.variables()[k].data());
                by_key.fold(Ordering::Equal, |order, key| {
                    order.then_with(|| key.cmp_rows(*a, *b))
                })
            };
            // Of equal rows the last one.
            (0..data.n_obs()).max_by(by_key).unwrap_or(0)
        };
        (data.n_obs() > 0).then(|| remembered(data, Question::Last, &keys, look))
    }

    /// Whether the rows are in order by whether they are among `picked`, and by their panels: as they
    /// stand, or `sorted` by their panels. `None`: only a look at all rows tells.
    fn picked_are_last(&self, picked: &[usize], sorted: bool) -> Option<bool> {
        let rows = self.done.rows();
        let moves = self.moves(sorted);
        if picked.is_empty() || picked.len() == rows {
            return Some(moves || self.done.session.rows_rise(&[self.panel]));
        }
        if moves {
            let last = self.last_row()?;
            return picked.binary_search(&last).is_err().then_some(false);
        }
        let first = rows - picked.len();
        if picked[0] != first {
            return Some(false);
        }
        let column = self.column();
        let rises = |mut rows: std::ops::Range<usize>| {
            rows.next();
            rows.all(|row| column.cmp_rows(row - 1, row).is_le())
        };
        Some(rises(0..first) && rises(first..rows))
    }

    /// Whether the rows are in order by whether they are in the sample, and by their panels.
    fn kept_rise(&self, sorted: bool) -> bool {
        let known = self.picked_are_last(self.done.sample(), sorted);
        known.unwrap_or_else(|| {
            let AllRows { kept, number, .. } = self.all();
            self.all().rises(sorted, |row| (kept[row], number[row]))
        })
    }

    /// Whether a sort by the panels, and in them by the sample, finds work.
    fn sorts_within(&self, sorted: bool) -> bool {
        let sample = self.done.sample();
        let rows = self.done.rows();
        let moves = self.moves(sorted);
        if !moves && !self.done.session.rows_rise(&[self.panel]) {
            return true;
        }
        if sample.is_empty() || sample.len() == rows {
            return false;
        }
        if !moves {
            // Behind a row of the sample comes another one, or another panel.
            let column = self.column();
            return !sample.iter().enumerate().all(|(at, &row)| {
                let next = row + 1;
                next == rows
                    || sample.get(at + 1) == Some(&next)
                    || column.cmp_rows(row, next).is_ne()
            });
        }
        self.sorts_within_moved(sample).unwrap_or_else(|| {
            let AllRows { kept, number, .. } = self.all();
            !self.all().rises(true, |row| (number[row], kept[row]))
        })
    }

    /// [`Self::sorts_within`] of rows that are sorted by panel and time, for a small sample.
    fn sorts_within_moved(&self, sample: &[usize]) -> Option<bool> {
        if !self.done.are_few(sample.len()) {
            return None;
        }
        let data = self.done.data();
        let time = data.variables()[self.time?].data();
        let by_time = |a: &usize, b: &usize| time.cmp_rows(*a, *b).then(a.cmp(b));
        for kept in data.group_rows_sorted(&[self.panel], sample).iter() {
            let members = RowSelection::from(self.rows_of_panel(*kept.first()?)?);
            if members.count() == kept.len() {
                continue;
            }
            let left_out = members
                .rows()
                .filter(|row| sample.binary_search(row).is_err());
            let first = kept.iter().copied().min_by(by_time);
            if left_out
                .max_by(by_time)
                .zip(first)
                .is_some_and(|(a, b)| by_time(&a, &b).is_gt())
            {
                return Some(true);
            }
        }
        Some(false)
    }

    /// All rows of the panel of `row`, if the data find them without a look at every row.
    fn rows_of_panel(&self, row: usize) -> Option<EqualRows> {
        let value = self.column().get_num(row)?;
        Some(self.done.data().search_column(self.panel)?.number(value))
    }

    /// Whether a sort by the panels finds work after one that put the rows that are left out in
    /// front.
    fn mixed_by_sample(&self) -> bool {
        let sample = self.done.sample();
        if sample.is_empty() || sample.len() == self.done.rows() {
            return sample.len() < self.done.rows();
        }
        let column = self.column();
        let first = sample.iter().min_by(|&&a, &&b| column.cmp_rows(a, b));
        match (self.last_row(), first) {
            (Some(last), Some(&first)) if sample.binary_search(&last).is_err() => {
                column.cmp_rows(last, first).is_gt()
            }
            _ => {
                let all = self.all();
                let number = |kept: bool| {
                    let rows = (0..all.kept.len()).filter(move |&row| all.kept[row] == kept);
                    rows.map(|row| all.number[row])
                };
                number(false).max() > number(true).min()
            }
        }
    }

    /// Models with fixed effects sort by their panels when they know the rows without missing
    /// values, again when they have dropped the panels with one row (only with `singles` is that a
    /// step of its own) and those without variation, and once more by the panels alone. The rows
    /// that are left out go in front. `picked`: the rows that the condition picks, if known.
    fn dropped(&self, sorted: bool, singles: bool, picked: Option<&RowSelection>) -> Dropped {
        let few = picked.and_then(|picked| self.dropped_of_few(sorted, singles, picked));
        few.unwrap_or_else(|| self.dropped_of_all(sorted, singles, picked))
    }

    /// [`Self::dropped`] for few rows. All others are left out from the beginning, and what matters
    /// of them is the last panel that has some. The parts that are left out are not counted beyond
    /// the first two.
    fn dropped_of_few(
        &self,
        sorted: bool,
        singles: bool,
        picked: &RowSelection,
    ) -> Option<Dropped> {
        let sample = self.done.sample();
        if !self.done.are_few(sample.len()) {
            return None;
        }
        let data = self.done.data();
        let outcome = self.done.outcome();
        let mut known = picked.few_rows(self.done.rows())?;
        known.retain(|&row| outcome.is_none_or(|y| !cell_is_missing_at(y, row)));
        let mut rows = [&known, sample].concat();
        rows.sort_unstable();
        rows.dedup();

        let is_in = |rows: &[usize], row: &usize| rows.binary_search(row).is_ok();
        let mut stay = Vec::with_capacity(rows.len());
        let mut touched = Vec::new();
        for panel in data.group_rows_sorted(&[self.panel], &rows).iter() {
            let used = panel.iter().any(|row| is_in(sample, row));
            let stays = panel.iter().filter(|row| !used || is_in(sample, row));
            let before = stay.len();
            stay.extend(stays);
            touched.push(Touched {
                row: *panel.first()?,
                used,
                outcomes: panel.iter().filter(|row| is_in(&known, row)).count(),
                stays: stay.len() - before,
            });
        }
        stay.sort_unstable();
        let mut whole = 0;
        for panel in &touched {
            let size = RowSelection::from(self.rows_of_panel(panel.row)?).count();
            whole += usize::from(size == panel.stays);
        }

        // The parts of the panels: those that are left out, of which the last one has to be known,
        // and those of which some rows stay.
        let last = self.last_row()?;
        let before = |a: usize, b: usize| self.column().cmp_rows(a, b).is_lt();
        let last_stays = touched.last().is_some_and(|panel| !before(panel.row, last));
        if last_stays && whole > 0 {
            return None;
        }
        let threads = self.done.session.processors();
        let look = || {
            data.group_all_rows_sorted_with_threads(&[self.panel], threads)
                .len()
        };
        let panels = remembered(data, Question::Levels, &[self.panel], look);
        let first = !self.picked_are_last(&stay, sorted)?;
        let mut parts = touched.iter().filter(|panel| panel.stays > 0);
        // Each step moves some of these parts to the others in front. That is no work if they come
        // after all of those and before all that stay.
        let (mut second, mut third, mut fourth) = (false, false, false);
        let (mut others, mut used) = (false, false);
        let mut left_out = panels - whole;
        for panel in parts.by_ref() {
            let in_front = before(panel.row, last);
            if panel.used {
                (others, used) = (true, true);
                fourth |= in_front;
            } else {
                left_out += 1;
                if singles && panel.outcomes < 2 {
                    second |= in_front || others;
                } else {
                    third |= in_front || used;
                    others = true;
                }
            }
        }
        Some(([first, second, third, fourth], left_out))
    }

    fn dropped_of_all(
        &self,
        sorted: bool,
        singles: bool,
        picked: Option<&RowSelection>,
    ) -> Dropped {
        let outcome = self.done.outcome();
        let panels = self.all();
        let mut known: Vec<bool> = match picked {
            Some(picked) => picked.to_mask(panels.kept.len()),
            None => vec![true; panels.kept.len()],
        };
        if let Some(outcome) = outcome {
            for (row, known) in known.iter_mut().enumerate() {
                *known = *known && !cell_is_missing_at(outcome, row);
            }
        }
        // Of each panel: whether it is in the sample, and how many rows have an outcome.
        let count = panels.number.iter().max().map_or(0, |last| last + 1);
        let mut used = vec![false; count];
        let mut outcomes = vec![0; count];
        for (row, &number) in panels.number.iter().enumerate() {
            used[number] |= panels.kept[row];
            outcomes[number] += usize::from(known[row]);
        }
        let stays = |row: usize| {
            let number = panels.number[row];
            if used[number] {
                panels.kept[row]
            } else {
                known[row]
            }
        };
        let place = |row: usize| (stays(row), panels.number[row]);
        let first = !panels.rises(sorted, place);
        // The parts of the panels after the first step.
        let mut has = [vec![false; count], vec![false; count]];
        for (row, &number) in panels.number.iter().enumerate() {
            has[usize::from(stays(row))][number] = true;
        }
        let mut parts: Vec<(bool, usize)> = Vec::new();
        for (part, has) in [false, true].into_iter().zip(&has) {
            parts.extend((0..count).filter(|&at| has[at]).map(|at| (part, at)));
        }
        let alone = |number: usize| singles && !used[number] && outcomes[number] < 2;
        let by_size = |&(stays, number): &(bool, usize)| (stays && !alone(number), number);
        let second = !parts.is_sorted_by_key(by_size);
        parts.sort_by_key(by_size);
        let by_sample = |&(stays, number): &(bool, usize)| (stays && used[number], number);
        let third = !parts.is_sorted_by_key(by_sample);
        parts.sort_by_key(by_sample);
        let fourth = !parts.is_sorted_by_key(|&(_, number)| number);
        let left_out = parts.iter().filter(|part| !by_sample(part).0).count();
        ([first, second, third, fourth], left_out)
    }
}

impl After<'_> {
    /// Whether so many rows are few of all. Then it pays to look at them and their panels alone.
    fn are_few(&self, rows: usize) -> bool {
        rows <= self.rows() / 4
    }

    fn outcome(&self) -> Option<&ColumnData> {
        let outcome = self.column("depvar")?;
        Some(self.data().variables()[outcome].data())
    }

    /// The commands for panel data. Most of them sort by the panels and put the rows that are left
    /// out in front, of all or of their panel.
    pub(super) fn panel_model(&self, command: &str, rest: &str) {
        let Some(panel) = self.column("ivar") else {
            return;
        };
        let declared: Vec<usize> = [Some(panel), self.time()].into_iter().flatten().collect();
        let has_time = declared.len() > 1;
        let rows = self.rows();
        let model = self.text("model").unwrap_or_default();
        let stands_sorted = self.session.rows_rise(&declared);
        let asked = has_option(rest, "i");
        if asked {
            // The panels are declared for the time of the command.
            let twice = matches!(model, "be" | "pa") && command != "xtivreg";
            if has_time {
                self.declare_again();
                if twice && self.panels_are_balanced(panel) {
                    self.skip(rows);
                }
            } else {
                (0..if twice { 2 } else { 1 }).for_each(|_| self.session.inner_sort(&declared));
            }
        }
        // With a time they are in order after that.
        let random_effects = matches!(command, "xtlogit" | "xtprobit") && model == "re";
        let sorted = stands_sorted || asked && has_time && !random_effects;
        let by_panel = || self.skip_if(!sorted, rows);
        let panels = Panels::new(self, panel, self.time().filter(|_| !stands_sorted));
        let sample_last = || self.skip_if(!sorted && has_time || !panels.kept_rise(sorted), rows);
        let has_effects = (self.number("sigma_u")).is_none_or(|sigma| sigma > 0.0);
        match (command, model) {
            ("xtreg", "re") => {
                if has_time {
                    by_panel();
                }
                self.skip_if(panels.sorts_within(sorted || has_time), rows);
                self.skip(self.sample_size() + panels.sizes().len());
                if has_effects {
                    self.session
                        .inner_value_sort(panels.sizes().iter().copied());
                }
            }
            ("xtreg", "be") => {
                let within = panels.sorts_within(sorted);
                self.skip_if(!sorted || within && !has_time, rows);
                self.skip_if(!sorted && has_time || within, rows);
            }
            ("xtreg", "ml") => {
                if has_time {
                    by_panel();
                }
                self.skip_if(!panels.kept_rise(sorted || has_time), rows);
                self.skip(rows);
                self.session.skip_search();
            }
            ("xtlogit", "fe") => {
                let sorted = sorted || self.session.rows_rise(&[panel]);
                self.skip_if(!sorted, rows);
                let last = self.conditional_logit(&panels, asked && has_time, rest);
                self.session
                    .inner_value_sort(panels.sizes().iter().copied());
                self.skip_if(last && sorted, rows);
            }
            ("xtpoisson" | "xtnbreg", "fe") => {
                let picked = self.picked(rest);
                let (sorts, _) = panels.dropped(sorted, true, picked.as_ref());
                let [known, alone, constant, by_panel] = sorts;
                for sort in [known, alone, constant, by_panel && self.is_robust()] {
                    self.skip_if(sort, rows);
                }
            }
            ("xtlogit" | "xtprobit" | "xtpoisson" | "xtnbreg", "re") => {
                sample_last();
                self.session.skip_search();
            }
            ("xttobit" | "xtintreg", _) => {
                // By the sample, the panels and the kind of row, and by the panels alone.
                let kinds = self.number("N_unc");
                let kinds = kinds.is_some_and(|n| n < self.sample_size() as f64);
                let moved = kinds || !stands_sorted && has_time || !panels.kept_rise(stands_sorted);
                self.skip_if(moved, rows);
                self.skip_if(panels.mixed_by_sample(), rows);
                if has_time {
                    self.skip_if(moved, rows);
                    self.skip_if(self.panels_are_balanced(panel), rows);
                }
                self.skip(rows);
                self.session.skip_search();
            }
            ("xtgls", _) => self.skip(if sorted { 1 } else { 3 } * self.sample_size()),
            ("xtpcse", _) => {
                by_panel();
                self.skip(3 * rows);
            }
            ("xtabond" | "xtdpdsys", _) => {
                self.declare_again();
                self.skip(2 * rows);
            }
            ("xtivreg", "fe") => {
                by_panel();
                if !sorted {
                    self.skip(if has_time { 4 } else { 7 } * self.sample_size());
                }
                if has_time && panels.are_balanced() {
                    self.skip(3 * self.sample_size());
                }
            }
            ("xtivreg", "fd") => by_panel(),
            ("xtivreg", _) => {
                by_panel();
                self.skip_if(!sorted, self.sample_size());
                let random = model != "be" && has_effects;
                self.skip_if(random && !panels.are_balanced(), self.sample_size() / 2);
            }
            (_, "pa") => sample_last(),
            ("xtreg", "fe") => by_panel(),
            _ => {}
        }
    }

    fn is_robust(&self) -> bool {
        self.cluster().is_some() || self.text("vcetype") == Some("Robust")
    }

    fn skip_if(&self, sorts: bool, rows: usize) {
        self.skip(if sorts { rows } else { 0 });
    }

    pub(super) fn clogit(&self, rest: &str) {
        if let Some(group) = self.column("group") {
            self.conditional_logit(&Panels::new(self, group, None), false, rest);
        }
    }

    /// The rows that the condition of the command picks, unless it may pick others now.
    fn picked(&self, rest: &str) -> Option<RowSelection> {
        let (_, condition, range) = extract_if_in(split_options(rest).0).ok()?;
        let condition = condition.as_deref();
        // Only a function or a stored result makes a difference, and has one of these.
        let may_differ = |text: &str| text.contains(['(', '_']) && may_change(text, false);
        if condition.is_some_and(may_differ) {
            return None;
        }
        eval_row_selection(self.session, condition, range.as_ref()).ok()
    }

    /// `clogit`, also inside `xtlogit, fe`. Whether the rows are not in the order of their panels
    /// then.
    fn conditional_logit(&self, panels: &Panels<'_>, sorted: bool, rest: &str) -> bool {
        let rows = self.rows();
        let (sorts, parts) = panels.dropped(sorted, false, self.picked(rest).as_ref());
        sorts.iter().for_each(|&sort| self.skip_if(sort, rows));
        // One of the other three is by the panels and the outcome. It finds no work if the rows stand
        // so and those that are left out are one part of one panel.
        let stands = parts < 2 && !sorts.contains(&true) && {
            let outcome = self.outcome();
            let value = |row| outcome.and_then(|y| y.get_num(row)?.finite());
            let all = panels.all();
            all.rises(sorted, |row| {
                let kept = all.kept[row];
                (kept, if kept { all.number[row] } else { 0 }, value(row))
            })
        };
        self.skip(if stands { 2 } else { 3 } * rows);
        self.skip_if(self.is_robust(), self.sample_size());
        sorts[3]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{StataDataset, StataNum, StataStorageType, StataValue, StataVariable};
    use crate::session::{StataMissing, StataSession};

    fn column(cells: &[Option<f64>]) -> ColumnData {
        let mut column = ColumnData::empty_of_type(StataStorageType::Double, cells.len());
        for (row, cell) in cells.iter().enumerate() {
            let cell = cell.map_or(StataNum::Missing(StataMissing::Dot), StataNum::Finite);
            column.set_value(row, StataValue::Numeric(cell)).unwrap();
        }
        column
    }

    /// The short way without a look at all rows has to say the same as the long one, for data in any
    /// order and a sample of any form.
    #[test]
    fn few_rows_tell_the_same_as_all() {
        let mut state = 7_u64;
        let mut below = move |n: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) as usize % n
        };
        let (mut short, mut long) = (0, 0);
        for case in 0..6000 {
            let rows = 64 + below(80);
            let most = [3, 12, 40][below(3)];
            let panels = 1 + below(most);
            let mut cells: Vec<[Option<f64>; 3]> = (0..rows)
                .map(|_| {
                    let panel = (below(30) > 0).then(|| below(panels) as f64);
                    let time = (below(40) > 0).then(|| below(rows) as f64);
                    [panel, time, (below(6) > 0).then(|| below(2) as f64)]
                })
                .collect();
            let place = |cell: Option<f64>| cell.unwrap_or(f64::MAX);
            let form = below(4);
            if form > 0 {
                cells.sort_by(|a, b| {
                    let by_time = place(a[1]).total_cmp(&place(b[1]));
                    let by_panel = place(a[0]).total_cmp(&place(b[0]));
                    by_panel.then(if form > 1 { by_time } else { Ordering::Equal })
                });
            }
            let mut data = StataDataset::with_obs(rows);
            for (k, name) in ["panel", "time", "y"].into_iter().enumerate() {
                let cells: Vec<_> = cells.iter().map(|cells| cells[k]).collect();
                data.add_variable(StataVariable::new(name, column(&cells)))
                    .unwrap();
            }
            // One panel, some rows in a part of the data, or its end; and not all of them are used.
            let (start, len, panel) =
                (below(rows), 1 + below(rows / 4), Some(below(panels) as f64));
            let start = if below(5) == 0 { rows - len } else { start };
            let form = below(3);
            let mut picked: Vec<usize> = (0..rows)
                .filter(|&row| match form {
                    0 => cells[row][0] == panel,
                    1 => (start..start + len).contains(&row),
                    _ => below(rows) < len,
                })
                .collect();
            picked.truncate(rows / 4);
            let (part, all) = (below(4), below(3) == 0);
            let sample: Vec<usize> = (picked.iter().copied())
                .filter(|&row| all || cells[row][2].is_some() && below(4) >= part)
                .collect();

            let mut session = StataSession::new(".");
            session.set_dataset(data);
            let mut kept = vec![false; rows];
            sample.iter().for_each(|&row| kept[row] = true);
            session.set_e_sample(Some(kept.clone())).unwrap();
            session.e_returns_mut().set_macro("depvar", "y");
            while session.dataset().search_column(0).is_none() {}

            let done = After::new(&session);
            let stands = session.rows_rise(&[0, 1]);
            let picked = RowSelection::Vec(picked);
            for time in [None, Some(1)] {
                for sorted in [false, true] {
                    if sorted && time.is_none() && !stands {
                        continue;
                    }
                    let what = format!("case {case}, time {time:?}, sorted {sorted}, {sample:?}");
                    let by_few = Panels::new(&done, 0, time);
                    let by_all = Panels::new(&done, 0, time);
                    let all = by_all.all();
                    let number = &all.number;
                    let expected = all.rises(sorted, |row| (kept[row], number[row]));
                    assert_eq!(by_few.kept_rise(sorted), expected, "{what}");
                    let expected = !all.rises(sorted, |row| (number[row], kept[row]));
                    assert_eq!(by_few.sorts_within(sorted), expected, "{what}");
                    let flags = &kept;
                    let of = |on: bool| (0..rows).filter(move |&row| flags[row] == on);
                    let left = of(false).map(|row| number[row]).max();
                    let expected = left > of(true).map(|row| number[row]).min();
                    assert_eq!(by_few.mixed_by_sample(), expected, "{what}");
                    let fresh = Panels::new(&done, 0, time);
                    assert_eq!(fresh.sizes(), by_all.sizes(), "{what}");
                    for singles in [false, true] {
                        let (sorts, parts) = by_all.dropped_of_all(sorted, singles, Some(&picked));
                        match fresh.dropped_of_few(sorted, singles, &picked) {
                            Some((few, few_parts)) => {
                                short += 1;
                                assert_eq!(
                                    (few, few_parts.min(2)),
                                    (sorts, parts.min(2)),
                                    "{what}"
                                );
                            }
                            None => long += 1,
                        }
                    }
                }
            }
        }
        assert!(short > 2 * long, "{short} short, {long} long");
    }
}
