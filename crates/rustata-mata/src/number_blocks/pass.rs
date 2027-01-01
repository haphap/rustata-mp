//! What the passes of a loop have in common: which steps they reach, and which variables are
//! counters, running values and sums in cells.

use std::collections::{BTreeMap, BTreeSet};

use super::{Arithmetic, Lane, Value};
use crate::ast::BinaryOp;
use crate::number_loops::{Do, Holds, Place};

/// The steps of a pass, from the start of the loop to the one that leads back there.
pub(super) struct Pass<'a> {
    pub(super) code: &'a [Do],
    pub(super) numbers: &'a [Holds],
    pub(super) first: usize,
    pub(super) last: usize,
    /// Steps of a condition that end the block.
    pub(super) stops: BTreeSet<usize>,
    /// The steps of each running value, by its place.
    pub(super) running: BTreeMap<Place, Vec<usize>>,
    /// `None` for steps that no pass of a block reaches; else whether all passes reach it.
    pub(super) reach: Vec<Option<bool>>,
    /// Whether a jump leads to the step.
    pub(super) is_entry: Vec<bool>,
    /// The steps that change a place.
    pub(super) written: BTreeMap<Place, Vec<usize>>,
    pub(super) counters: BTreeMap<Place, Counter>,
    pub(super) sums: Vec<CellSum>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Counter {
    pub(super) by: Value,
    pub(super) is_minus: bool,
    pub(super) before: Lane,
    pub(super) after: Lane,
}

/// `m[i] = m[i - 1] * e`, if the loop uses the matrix nowhere else.
#[derive(Debug, Clone)]
pub(super) struct CellSum {
    pub(super) reads: usize,
    pub(super) links: Vec<usize>,
    pub(super) writes: usize,
}

impl Pass<'_> {
    pub(super) fn is_inside(&self, to: u32) -> bool {
        (self.first..=self.last).contains(&(to as usize))
    }

    pub(super) fn reach(&self, step: usize) -> Option<bool> {
        self.reach[step - self.first]
    }

    /// The steps that passes of a block reach.
    pub(super) fn steps(&self) -> impl Iterator<Item = (usize, Do)> {
        (self.first..=self.last)
            .filter(|&at| self.reach(at).is_some())
            .map(|at| (at, self.code[at]))
    }

    /// Find out which steps the passes of a block reach, and what they change.
    pub(super) fn look(&mut self) -> Option<()> {
        let count = self.last - self.first + 1;
        self.reach = vec![None; count];
        self.is_entry = vec![false; count];
        // Every pass is either here or on its way to one of these steps.
        let mut waiting = BTreeSet::new();
        let mut is_here = true;
        for at in self.first..=self.last {
            is_here |= waiting.remove(&at);
            if !is_here {
                continue;
            }
            let is_all = waiting.is_empty();
            let mut go_to = |to: u32, is_entry: &mut Vec<bool>| {
                if (at + 1..=self.last).contains(&(to as usize)) {
                    waiting.insert(to as usize);
                    is_entry[to as usize - self.first] = true;
                    return Some(true);
                }
                // Forward only, within the pass.
                (!(self.first..=at).contains(&(to as usize))).then_some(false)
            };
            let goes_on = match self.code[at] {
                _ if self.stops.contains(&at) => false,
                Do::Unless { to, .. } | Do::UnlessCompare { to, .. } => {
                    go_to(to, &mut self.is_entry)?;
                    true
                }
                Do::Jump { to } => {
                    if go_to(to, &mut self.is_entry)? {
                        is_here = false;
                        self.reach[at - self.first] = Some(is_all);
                        continue;
                    }
                    false
                }
                Do::Leave { .. } => false,
                Do::Back { to, .. } => {
                    if at != self.last || to as usize != self.first {
                        return None;
                    }
                    true
                }
                _ => true,
            };
            if goes_on {
                self.reach[at - self.first] = Some(is_all);
                continue;
            }
            // Every pass would end the block.
            if is_all {
                return None;
            }
            // The step stays reached: it is where the block ends.
            self.reach[at - self.first] = Some(false);
            is_here = false;
        }
        if self.reach[count - 1] != Some(true) {
            return None;
        }

        let mut written: BTreeMap<Place, Vec<usize>> = BTreeMap::new();
        for (at, step) in self.steps() {
            if !self.stops.contains(&at)
                && let Some(place) = step.changes()
            {
                written.entry(place).or_default().push(at);
            }
        }
        self.written = written;
        self.counters = self.find_counters();
        self.sums = self.find_sums();
        Some(())
    }

    /// The variables that all passes change by the same number in the same step.
    fn find_counters(&self) -> BTreeMap<Place, Counter> {
        let mut found = BTreeMap::new();
        for (&place, steps) in &self.written {
            let &[step] = steps.as_slice() else {
                continue;
            };
            if self.reach(step) != Some(true) {
                continue;
            }
            let is_same = |by: Place| !self.written.contains_key(&by);
            let (by, is_minus) = match self.code[step] {
                Do::AddOne { .. } => (Value::Exactly(1.0), false),
                Do::SubtractOne { .. } => (Value::Exactly(1.0), true),
                Do::Add { a, b, .. } if a == place && is_same(b) => (Value::At(b), false),
                Do::Add { a, b, .. } if b == place && is_same(a) => (Value::At(a), false),
                Do::Subtract { a, b, .. } if a == place && is_same(b) => (Value::At(b), true),
                _ => continue,
            };
            let number = 2 * found.len() as Lane;
            found.insert(
                place,
                Counter {
                    by,
                    is_minus,
                    before: number,
                    after: number + 1,
                },
            );
        }
        found
    }

    /// Matrices that one step reads and one writes, with only a sum or product between them.
    fn find_sums(&self) -> Vec<CellSum> {
        let mut uses: BTreeMap<u16, Vec<usize>> = BTreeMap::new();
        for (at, step) in self.steps() {
            if let Do::OwnCell { matrix, .. }
            | Do::OwnItem { matrix, .. }
            | Do::SetCell { matrix, .. }
            | Do::SetItem { matrix, .. } = step
            {
                uses.entry(matrix).or_default().push(at);
            }
        }
        let sum = |uses: Vec<usize>| {
            let [reads, writes] = uses[..] else {
                return None;
            };
            let (Do::OwnItem { dst, .. } | Do::OwnCell { dst, .. }) = self.code[reads] else {
                return None;
            };
            if !self.is_for_one_step(dst) {
                return None;
            }
            let mut tip = dst;
            let mut links = Vec::new();
            for at in reads + 1..=writes {
                let step = self.code[at];
                if self.is_entry[at - self.first] || step.is_jump() || self.stops.contains(&at) {
                    return None;
                }
                let count = step.reads().filter(|&place| place == tip).count();
                if at == writes {
                    let (Do::SetItem { from, .. } | Do::SetCell { from, .. }) = step else {
                        return None;
                    };
                    return (from == tip && count == 1).then_some(CellSum {
                        reads,
                        links,
                        writes,
                    });
                }
                match (count, step.changes()) {
                    (0, _) => {}
                    (1, Some(place)) if step.is_link() && self.is_for_one_step(place) => {
                        links.push(at);
                        tip = place;
                    }
                    _ => return None,
                }
            }
            None
        };
        uses.into_values().filter_map(sum).collect()
    }

    /// Whether one step gives the number at `place`, and one other step is all that reads it.
    fn is_for_one_step(&self, place: Place) -> bool {
        let reads = (self.steps()).flat_map(|(_, step)| step.reads().filter(|&read| read == place));
        self.numbers[place as usize] == Holds::Temporary
            && self
                .written
                .get(&place)
                .is_some_and(|steps| steps.len() == 1)
            && reads.count() == 1
    }

    /// Whether a later step of the pass may read what `place` holds at step `at`.
    pub(super) fn is_read_after(&self, at: usize, place: Place) -> bool {
        // Until the next jump, the steps follow each other. A step behind that which reads the
        // place may mean this value, or not.
        let mut is_straight = true;
        for (_, step) in self.steps().skip_while(|&(step, _)| step <= at) {
            if step.reads().any(|read| read == place) {
                return true;
            }
            is_straight &= !step.is_jump();
            if is_straight && step.changes() == Some(place) {
                return false;
            }
        }
        false
    }

    /// The value of `place` comes from the pass before. Either it is a running value, or the steps
    /// that change it under a condition end the block.
    pub(super) fn learn(&mut self, place: Place) -> Option<()> {
        if !self.running.contains_key(&place)
            && let Some(links) = self.links_of(place)
        {
            let others = self.running.values().flatten();
            let sums = self.sums.iter().flat_map(|sum| &sum.links);
            if others.chain(sums).any(|step| links.contains(step)) {
                return None;
            }
            self.running.insert(place, links);
            return Some(());
        }
        self.running.remove(&place);
        let conditional: Vec<usize> = (self.written.get(&place)?.iter().copied())
            .filter(|&step| self.reach(step) == Some(false))
            .collect();
        if conditional.is_empty() {
            return None;
        }
        self.stops.extend(conditional);
        // The other values may be different ones without these steps.
        self.running.clear();
        Some(())
    }

    /// The steps that lead from the old value of `place` to the new one, if nothing else needs a
    /// value between them.
    fn links_of(&self, place: Place) -> Option<Vec<usize>> {
        let &last = self.written.get(&place)?.last()?;
        let mut links = Vec::new();
        // Where the running value is.
        let mut tip = place;
        for (at, step) in self.steps() {
            if at > last {
                break;
            }
            if self.stops.contains(&at) {
                continue;
            }
            if tip != place
                && (self.is_entry[at - self.first]
                    || step.is_jump()
                    || step.reads().any(|read| read == place))
            {
                return None;
            }
            let count = step.reads().filter(|&read| read == tip).count();
            let changes = step.changes();
            match count {
                0 if changes == Some(place) => {
                    if tip != place {
                        return None;
                    }
                    links.push(at);
                }
                0 => {}
                1 if step.is_link() => {
                    let to = changes?;
                    if to != place && !self.is_for_one_step(to) {
                        return None;
                    }
                    links.push(at);
                    tip = to;
                }
                _ => return None,
            }
        }
        (tip == place).then_some(links)
    }
}

impl Do {
    /// The step as `a` and `b` with an operator between them.
    pub(super) fn arithmetic(&self) -> Option<(Arithmetic, Place, Place)> {
        Some(match *self {
            Self::Add { a, b, .. } => (Arithmetic::Add, a, b),
            Self::Subtract { a, b, .. } => (Arithmetic::Subtract, a, b),
            Self::Multiply { a, b, .. } => (Arithmetic::Multiply, a, b),
            Self::Divide { a, b, .. } => (Arithmetic::Divide, a, b),
            Self::Other { op, a, b, .. } => match op {
                BinaryOp::Pow | BinaryOp::ColonPow => (Arithmetic::Power, a, b),
                BinaryOp::Kron => (Arithmetic::Multiply, a, b),
                _ => return None,
            },
            _ => return None,
        })
    }

    /// Whether the step can change a running value.
    fn is_link(&self) -> bool {
        self.arithmetic().is_some()
            || matches!(
                self,
                Self::AddOne { .. } | Self::SubtractOne { .. } | Self::Copy { .. }
            )
    }

    fn is_jump(&self) -> bool {
        matches!(
            self,
            Self::Jump { .. }
                | Self::Back { .. }
                | Self::Unless { .. }
                | Self::UnlessCompare { .. }
                | Self::Leave { .. }
        )
    }
}
