//! Lags, leads and differences of whole blocks of rows.
//!
//! In a panel without gaps `L.x` stands in the row before. The times and the panels of both rows
//! prove it, and to compare 64 of them side by side takes about as long as to look for one. Only
//! rows behind a gap or at the start of a panel have to be looked for.

use std::ops::Range;

use super::{BoundTsRef, ColumnData, PackedDouble, TsReader, num_at, shift_target};
use crate::dataset::types::MAX_STATA_DOUBLE;
use crate::runtime::expr::col_fill_packed_block;

/// Rows of a block.
const ROWS: usize = 64;
/// Rows that a chain of shifts may span.
const REACH: usize = 64;
/// A block, the rows its shifts lead to, and one row before all of them.
const WINDOW: usize = ROWS + REACH + 1;
/// Differences of a higher order are taken row by row.
const MAX_DIFF: usize = 3;
const MISSING: f64 = PackedDouble::MISSING_DOT.raw();

/// Where a shift leads from a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Link {
    /// To the row that is as many rows away as the shift has periods.
    Regular,
    /// To this place of the window.
    Place(usize),
    Nowhere,
    /// The window does not tell.
    Unknown,
}

/// A chain of shifts in rows.
#[derive(Debug, Clone, Copy)]
struct Steps {
    shift: i64,
    diff: usize,
    /// The periods of the seasonal difference, 0 without one.
    season: usize,
}

impl Steps {
    /// The first row that the chain needs for a row, relative to it, and how many from there on:
    /// the rows of all its links, and one more before them.
    fn span(self) -> (i64, usize) {
        let last = -self.shift;
        let first = (last - (self.diff + self.season) as i64).min(0) - 1;
        (first, (last.max(0) + 1 - first) as usize)
    }
}

impl BoundTsRef {
    /// Whether the rows of a block are computed side by side.
    pub(crate) fn takes_blocks(&self) -> bool {
        self.steps().is_some()
    }

    /// The steps of the reference if blocks can take them.
    fn steps(&self) -> Option<Steps> {
        let season = match self.seasonal[..] {
            [] => 0,
            [season] => season as usize,
            _ => return None,
        };
        let (shift, diff) = (self.chain.shift, self.chain.diff as usize);
        if shift.unsigned_abs() > REACH as u64 || season > REACH || diff > MAX_DIFF {
            return None;
        }
        let steps = Steps {
            shift,
            diff,
            season,
        };
        (ROWS - 1 + steps.span().1 <= WINDOW).then_some(steps)
    }
}

impl TsReader<'_> {
    fn steps(&self) -> Option<Steps> {
        let mut columns = [self.value, self.time].into_iter().chain(self.panel);
        let steps = self.term.steps()?;
        columns.all(ColumnData::is_numeric).then_some(steps)
    }

    /// [`Self::eval`] in the rows from `first` on, as packed numbers.
    pub(crate) fn fill(&self, first: usize, out: &mut [f64]) {
        if let Some(steps) = self.steps() {
            for (block, out) in out.chunks_mut(ROWS).enumerate() {
                self.fill_block(steps, first + block * ROWS, out);
            }
        } else {
            for (row, cell) in (first..).zip(out) {
                *cell = self.eval_packed(row);
            }
        }
    }

    fn eval_packed(&self, row: usize) -> f64 {
        self.eval(row).to_packed_double().raw()
    }

    fn fill_block(&self, steps: Steps, first: usize, out: &mut [f64]) {
        let Steps {
            shift,
            diff,
            season,
        } = steps;
        let len = out.len();
        let (before, span) = steps.span();
        let low = first as i64 + before;
        let window = Window::of(self, low, len - 1 + span);
        // The places of the first row and of the row its shift leads to.
        let here = -before as usize;
        let start = (here as i64 - shift) as usize;

        let mut links = [Link::Regular; ROWS];
        let links = &mut links[..len];
        let mut regular = shift == 0 || window.follow(here, shift, links);
        for back in 0..diff {
            regular &= window.follow(start - back, 1, links);
        }
        if season > 0 {
            regular &= window.follow(start, season as i64, links);
            for back in 0..diff {
                regular &= window.follow(start - season - back, 1, links);
            }
        }

        let only_shifted = diff == 0 && season == 0;
        if only_shifted {
            window.values(self, start, out);
        } else {
            // The largest of the values that a row needs tells whether one is missing.
            let mut largest = [f64::NEG_INFINITY; ROWS];
            let mut result = [0.0; ROWS];
            window.differences(self, start, diff, &mut result[..len], &mut largest);
            if season > 0 {
                let mut earlier = [0.0; ROWS];
                let from = start - season;
                window.differences(self, from, diff, &mut earlier[..len], &mut largest);
                for (now, earlier) in result.iter_mut().zip(earlier) {
                    *now -= earlier;
                }
            }
            for ((cell, result), largest) in out.iter_mut().zip(result).zip(largest) {
                let is_number = (largest <= MAX_STATA_DOUBLE) & (result.abs() <= MAX_STATA_DOUBLE);
                // Zero has no sign.
                *cell = if is_number { result + 0.0 } else { MISSING };
            }
        }
        if regular {
            return;
        }
        for (k, link) in links.iter().enumerate() {
            match *link {
                Link::Regular => {}
                Link::Nowhere => out[k] = MISSING,
                Link::Place(place) if only_shifted => {
                    let row = (low + place as i64) as usize;
                    out[k] = num_at(self.value, row).to_packed_double().raw();
                }
                Link::Place(_) | Link::Unknown => out[k] = self.eval_packed(first + k),
            }
        }
    }
}

/// The times and the panels of neighbouring rows. Rows outside of the data belong to no panel.
struct Window {
    /// The row at place 0.
    low: i64,
    delta: f64,
    time: [f64; WINDOW],
    panel: [f64; WINDOW],
}

impl Window {
    fn of(reader: &TsReader<'_>, low: i64, len: usize) -> Self {
        let mut window = Self {
            low,
            delta: reader.term.layout.delta,
            time: [MISSING; WINDOW],
            panel: [f64::NAN; WINDOW],
        };
        let (first, places) = window.rows(reader, 0, len);
        col_fill_packed_block(reader.time, first, &mut window.time[places.clone()]);
        let panels = &mut window.panel[places];
        match reader.panel {
            Some(panel) => col_fill_packed_block(panel, first, panels),
            None => panels.fill(0.0),
        }
        window
    }

    /// Of `len` rows from the place `at` on: the first one in the data, and which ones are.
    fn rows(&self, reader: &TsReader<'_>, at: usize, len: usize) -> (usize, Range<usize>) {
        let row = self.low + at as i64;
        let skipped = (-row).clamp(0, len as i64) as usize;
        let first = (row + skipped as i64) as usize;
        let count = (len - skipped).min(reader.n_obs.saturating_sub(first));
        (first, skipped..skipped + count)
    }

    /// The values of the variable from the place `at` on.
    fn values(&self, reader: &TsReader<'_>, at: usize, out: &mut [f64]) {
        let (first, places) = self.rows(reader, at, out.len());
        out[..places.start].fill(MISSING);
        out[places.end..].fill(MISSING);
        if !places.is_empty() {
            col_fill_packed_block(reader.value, first, &mut out[places]);
        }
    }

    /// `D^diff` of the variable from the place `at` on, if all links are regular. `largest` keeps
    /// the largest value that each row took.
    fn differences(
        &self,
        reader: &TsReader<'_>,
        at: usize,
        diff: usize,
        out: &mut [f64],
        largest: &mut [f64; ROWS],
    ) {
        let len = out.len();
        let mut layers = [[0.0; ROWS]; MAX_DIFF + 1];
        for (back, layer) in layers[..=diff].iter_mut().enumerate() {
            self.values(reader, at - back, &mut layer[..len]);
            for (largest, &value) in largest.iter_mut().zip(&layer[..len]) {
                *largest = if value > *largest { value } else { *largest };
            }
        }
        for level in 1..=diff {
            for back in 0..=diff - level {
                let (now, before) = layers.split_at_mut(back + 1);
                for (now, before) in now[back].iter_mut().zip(&before[0]) {
                    *now -= before;
                }
            }
        }
        out.copy_from_slice(&layers[0][..len]);
    }

    /// Follows a shift by `periods` from the place `from` on, for the rows whose links are regular
    /// so far. True if all these rows are as many rows away as periods.
    fn follow(&self, from: usize, periods: i64, links: &mut [Link]) -> bool {
        let len = links.len();
        let to = (from as i64 - periods) as usize;
        let shift = periods as f64 * self.delta;
        let (now, panel) = (&self.time[from..][..len], &self.panel[from..][..len]);
        let (then, its_panel) = (&self.time[to..][..len], &self.panel[to..][..len]);
        let (before, panel_before) = (&self.time[to - 1..][..len], &self.panel[to - 1..][..len]);
        // The row of this time in the same panel, and the first one of it.
        let is_regular = |k: usize| {
            let target = now[k] - shift;
            (now[k] <= MAX_STATA_DOUBLE)
                & (target <= MAX_STATA_DOUBLE)
                & (then[k] == target)
                & (its_panel[k] == panel[k])
                & !((before[k] == target) & (panel_before[k] == panel[k]))
        };
        if (0..len).map(|k| u64::from(!is_regular(k))).sum::<u64>() == 0 {
            return true;
        }
        for (k, link) in links.iter_mut().enumerate() {
            if *link == Link::Regular && !is_regular(k) {
                *link = self.search(from + k, periods);
            }
        }
        false
    }

    /// Where a shift by `periods` leads from a place, as [`TsReader::link`] finds it.
    fn search(&self, place: usize, periods: i64) -> Link {
        let (now, panel) = (self.time[place], self.panel[place]);
        if now > MAX_STATA_DOUBLE {
            return Link::Nowhere;
        }
        let target = shift_target(now, periods, self.delta);
        let is_before = |at: usize| {
            if self.panel[at] == panel {
                self.time[at] < target
            } else {
                at < place
            }
        };
        let expected = (place as i64 - periods) as usize;
        let (mut before, mut behind) = if periods > 0 {
            (expected - 1, place)
        } else {
            (place, expected)
        };
        if target == now || target > MAX_STATA_DOUBLE || !is_before(before) || is_before(behind) {
            return Link::Unknown;
        }
        while behind - before > 1 {
            let middle = before.midpoint(behind);
            if is_before(middle) {
                before = middle;
            } else {
                behind = middle;
            }
        }
        if self.panel[behind] == panel && self.time[behind] == target {
            Link::Place(behind)
        } else {
            Link::Nowhere
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{BoundTsRef, parse_ts_varname};
    use crate::session::StataSession;

    fn session_with(text: &str) -> StataSession {
        let mut session = StataSession::new(std::env::temp_dir());
        crate::runtime::execute_source(&mut session, "lags.do", text, None).unwrap();
        session
    }

    /// Every chain in every row against the reader of one row, and starts of blocks anywhere.
    fn compare(session: &StataSession, chains: &[&str]) {
        let dataset = session.dataset();
        let n = dataset.n_obs();
        for name in chains {
            let term = parse_ts_varname(name).unwrap();
            let bound = BoundTsRef::bind(dataset, &term.chain, &term.var).unwrap();
            let reader = bound.reader(n, |at| dataset.variables()[at].data());
            let wanted: Vec<u64> = (0..n)
                .map(|row| reader.eval_packed(row).to_bits())
                .collect();
            for first in [0, 1, 7, 63, 64, 100] {
                let mut got = vec![0.0; n.saturating_sub(first)];
                reader.fill(first, &mut got);
                let got: Vec<u64> = got.into_iter().map(f64::to_bits).collect();
                assert_eq!(
                    got,
                    wanted[first.min(n)..],
                    "{name} from row {first} of {n}"
                );
            }
        }
    }

    const CHAINS: [&str; 24] = [
        "L.x", "L2.x", "L3.x", "L12.x", "L60.x", "L64.x", "L65.x", "F.x", "F2.x", "F13.x", "F61.x",
        "D.x", "D2.x", "D3.x", "D4.x", "LD.x", "FD.x", "L4D2.x", "F2D.x", "S4.x", "S12D.x",
        "LS3.x", "F2S2D.x", "S2S3.x",
    ];

    #[test]
    fn blocks_of_lags_give_what_single_rows_give() {
        for (types, gaps, delta) in [
            ("int", "runiform() < 0", 1),
            ("byte", "runiform() < .1", 1),
            ("float", "runiform() < .4", 1),
            ("long", "runiform() < .2", 2),
            ("double", "runiform() < .2", 3),
        ] {
            for length in [1, 2, 9, 70, 400] {
                let session = session_with(&format!(
                    "set seed 7\nset obs 400\n\
                     gen {types} id = ceil(_n/{length}/4)\n\
                     bysort id: gen {types} t = _n * {delta}\n\
                     gen x = rnormal()\nreplace x = . if runiform() < .05\n\
                     replace x = .b if runiform() < .05\nreplace x = -0 if runiform() < .05\n\
                     replace t = .a if runiform() < .02\n\
                     drop if {gaps}\nduplicates drop id t, force\n\
                     xtset id t, delta({delta})\n"
                ));
                compare(&session, &CHAINS);
            }
        }
    }

    #[test]
    fn blocks_of_lags_know_times_that_round_and_texts() {
        let session = session_with(
            "set obs 200\ngen double t = 2^53 - 100 + cond(_n > 100, 2*_n - 100, _n)\n\
             gen double x = _n^2\ntsset t\n",
        );
        compare(&session, &CHAINS);
        let session = session_with(
            "set obs 90\ngen t = _n\ngen str2 s = \"a\"\ngen double x = 8e307 * cond(mod(_n, 2), 1, -1)\n\
             tsset t\n",
        );
        compare(
            &session,
            &["L.s", "D.s", "D.x", "D2.x", "D3.x", "S2D.x", "LD2.x"],
        );
        // A panel variable that is missing in some rows, and no panel at all.
        let session = session_with(
            "set obs 130\ngen id = cond(_n > 100, ., ceil(_n/30))\nbysort id: gen t = _n\n\
             gen byte x = mod(_n, 7)\nxtset id t\n",
        );
        compare(&session, &CHAINS);
    }
}
