//! The donors of `mi impute pmm`: the observations with a value, by their predictions.

use crate::session::StataSession;

/// A range of predictions with more donors than this is sorted by comparing them.
const MANY: usize = 24;

/// Equal ranges of predictions, one for each donor on average.
#[derive(Default, Clone, Copy)]
struct Ranges {
    least: f64,
    per_unit: f64,
    last: usize,
}

impl Ranges {
    /// The range of a prediction. It never falls when the prediction rises: neither a rounded
    /// difference nor a rounded product does, and the conversion stops at both ends, where a value
    /// that is not a number counts as 0.
    fn of(&self, x: f64) -> usize {
        (((x - self.least) * self.per_unit) as usize).min(self.last)
    }
}

/// The donors in the order of their predictions, and room for the choice of one of them.
#[derive(Default)]
pub(super) struct Donors {
    predictions: Vec<f64>,
    /// Their places in the data. They rise among donors with the same prediction.
    rows: Vec<usize>,
    ranges: Ranges,
    /// The first donor of each range, and the end.
    starts: Vec<usize>,
    pairs: Vec<(f64, usize)>,
    near: Vec<(f64, usize)>,
    /// The tied ones with the smallest random numbers, and all of these numbers.
    chosen: Vec<(f64, (f64, usize))>,
    numbers: Vec<f64>,
}

impl Donors {
    pub(super) fn len(&self) -> usize {
        self.rows.len()
    }

    /// Takes the predictions of these rows, which are in the order of the data. A missing one makes
    /// no donor.
    pub(super) fn sort(&mut self, predictions: &[f64], rows: &[usize]) {
        let known = || predictions.iter().copied().zip(rows.iter().copied());
        let known = || known().filter(|(x, _)| !x.is_nan());
        let (mut least, mut most, mut count) = (f64::INFINITY, f64::NEG_INFINITY, 0);
        for (x, _) in known() {
            (least, most, count) = (least.min(x), most.max(x), count + 1);
        }
        self.ranges = Ranges {
            least,
            per_unit: count as f64 / (most - least),
            last: count.max(1) - 1,
        };
        // How many there are in each range, and so where it starts.
        self.starts.clear();
        self.starts.resize(count.max(1) + 1, 0);
        for (x, _) in known() {
            self.starts[self.ranges.of(x) + 1] += 1;
        }
        for at in 1..self.starts.len() {
            self.starts[at] += self.starts[at - 1];
        }
        self.predictions.clear();
        self.predictions.resize(count, 0.0);
        self.rows.clear();
        self.rows.resize(count, 0);
        // Each start moves to the end of its range, which is the start of the next one.
        for (x, row) in known() {
            let place = &mut self.starts[self.ranges.of(x)];
            (self.predictions[*place], self.rows[*place]) = (x, row);
            *place += 1;
        }
        self.starts.rotate_right(1);
        self.starts[0] = 0;
        for ends in self
            .starts
            .windows(2)
            .filter(|ends| ends[1] - ends[0] > MANY)
        {
            let range = ends[0]..ends[1];
            let (predictions, rows) = (
                &mut self.predictions[range.clone()],
                &mut self.rows[range.clone()],
            );
            self.pairs.clear();
            self.pairs
                .extend(predictions.iter().copied().zip(rows.iter().copied()));
            self.pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
            for ((x, row), pair) in predictions.iter_mut().zip(rows).zip(&self.pairs) {
                (*x, *row) = *pair;
            }
        }
        // The rest is close to its place. No donor passes one with the same prediction.
        for at in 1..count {
            let (x, row, mut to) = (self.predictions[at], self.rows[at], at);
            while to > 0 && self.predictions[to - 1] > x {
                self.predictions[to] = self.predictions[to - 1];
                self.rows[to] = self.rows[to - 1];
                to -= 1;
            }
            if to < at {
                (self.predictions[to], self.rows[to]) = (x, row);
            }
        }
    }

    /// The first donor whose prediction is not below `x`.
    fn first_from(&self, x: f64) -> usize {
        // Those of the ranges before are below `x`, those of the ranges behind above.
        let range = self.ranges.of(x);
        let (start, end) = (self.starts[range], self.starts[range + 1]);
        start + self.predictions[start..end].partition_point(|own| *own < x)
    }

    /// The row of one of the `count` donors with the predictions nearest to `x`. The smallest uniform
    /// decides, first among those that are tied at the largest distance, and then among all.
    pub(super) fn draw(&mut self, session: &StataSession, x: f64, count: usize) -> usize {
        let predictions = &*self.predictions;
        let far = |at: usize| predictions.get(at).map_or(f64::INFINITY, |d| (d - x).abs());
        let count = count.min(predictions.len());
        let mut low = self.first_from(x);
        let (mut high, mut edge) = (low, 0.0);
        let (mut left, mut right) = (far(low.wrapping_sub(1)), far(high));
        while high - low < count || left.min(right) <= edge {
            edge = left.min(right);
            if left <= right {
                low -= 1;
                left = far(low.wrapping_sub(1));
            } else {
                high += 1;
                right = far(high);
            }
        }
        self.near.clear();
        let own = predictions[low..high].iter().zip(&self.rows[low..high]);
        self.near.extend(own.map(|(d, row)| ((d - x).abs(), *row)));
        self.near
            .sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        if self.near.len() > count {
            // Of the tied ones those with the smallest numbers fill the places that are left.
            let inner = self.near.partition_point(|d| d.0 < edge);
            let places = count - inner;
            self.numbers.clear();
            self.numbers.resize(self.near.len() - inner, 0.0);
            session.rng_fill_uniform(&mut self.numbers);
            self.chosen.clear();
            for (&number, &donor) in self.numbers.iter().zip(&self.near[inner..]) {
                let is_full = self.chosen.len() == places;
                if is_full && self.chosen.last().is_none_or(|last| number >= last.0) {
                    continue;
                }
                if is_full {
                    self.chosen.pop();
                }
                let at = self.chosen.partition_point(|old| old.0 <= number);
                self.chosen.insert(at, (number, donor));
            }
            self.near.truncate(inner);
            self.near
                .extend(self.chosen.iter().map(|(_, donor)| *donor));
            if count == 1 {
                return self.near[0].1;
            }
        }
        self.numbers.clear();
        self.numbers.resize(self.near.len(), 0.0);
        session.rng_fill_uniform(&mut self.numbers);
        let mut best = 0;
        for (at, number) in self.numbers.iter().enumerate() {
            if *number < self.numbers[best] {
                best = at;
            }
        }
        self.near[best].1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The choice as the rules say it: sorted donors, and a new list for every step.
    fn plain(session: &StataSession, donors: &[(f64, usize)], x: f64, count: usize) -> usize {
        let far = |at: usize| donors.get(at).map_or(f64::INFINITY, |d| (d.0 - x).abs());
        let count = count.min(donors.len());
        let mut low = donors.partition_point(|donor| donor.0 < x);
        let (mut high, mut edge) = (low, 0.0);
        loop {
            let (left, right) = (far(low.wrapping_sub(1)), far(high));
            if high - low >= count && left.min(right) > edge {
                break;
            }
            edge = left.min(right);
            match left <= right {
                true => low -= 1,
                false => high += 1,
            }
        }
        let gap = |d: &(f64, usize)| ((d.0 - x).abs(), d.1);
        let mut near: Vec<_> = donors[low..high].iter().map(gap).collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let shuffled = |of: &[(f64, usize)]| {
            let mut drawn: Vec<_> = of.iter().map(|d| (session.rng_uniform(), *d)).collect();
            drawn.sort_by(|a, b| a.0.total_cmp(&b.0));
            drawn.into_iter().map(|(_, d)| d).collect::<Vec<_>>()
        };
        if near.len() > count {
            let tied = near.split_off(near.partition_point(|d| d.0 < edge));
            near.extend(shuffled(&tied));
            near.truncate(count);
            if count == 1 {
                return near[0].1;
            }
        }
        shuffled(&near)[0].1
    }

    #[test]
    fn donors_are_sorted_and_chosen_by_the_plain_rules() {
        let sessions = [(); 2].map(|()| {
            let mut session = StataSession::new(std::env::temp_dir());
            session.run_script("set seed 11").unwrap();
            session
        });
        let shapes: [fn(f64, usize) -> f64; 9] = [
            |u, _| u,
            |u, _| (u * 10.0).floor(),
            |u, _| (u * 300.0).floor() / 7.0,
            |u, _| (u * 40.0 - 20.0).exp(),
            |u, row| if row == 3 { 1e300 } else { u * 1e-8 },
            |_, _| 4.5,
            |u, row| if row % 5 == 0 { f64::NAN } else { u - 0.5 },
            |u, row| if row % 2 == 0 { -8e307 } else { u * 8e307 },
            |_, row| row as f64,
        ];
        let mut donors = Donors::default();
        for size in [1, 2, 7, 100, 3000] {
            for shape in shapes {
                let rows: Vec<usize> = (0..size).map(|at| 3 * at + 1).collect();
                let predictions = rows.iter().map(|row| {
                    let u = ((row * row * 7919 + row) % 10_007) as f64 / 10_007.0;
                    shape(u, *row)
                });
                let predictions: Vec<f64> = predictions.collect();
                let mut sorted: Vec<_> = predictions.iter().copied().zip(rows.clone()).collect();
                sorted.retain(|donor| !donor.0.is_nan());
                sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
                donors.sort(&predictions, &rows);
                assert_eq!(donors.len(), sorted.len());
                let own = donors.predictions.iter().copied().zip(donors.rows.clone());
                assert!(own.eq(sorted.iter().copied()), "{size} donors");
                if sorted.is_empty() {
                    continue;
                }
                let ends = [f64::MIN / 4.0, -1.0, 0.0, 0.3, 4.5, 1e10, f64::MAX / 4.0];
                let some = sorted.iter().step_by(size / 20 + 1).map(|donor| donor.0);
                let near = some.clone().map(|x| x * (1.0 + 1e-9) + 1e-12);
                for x in ends.into_iter().chain(some).chain(near) {
                    for count in [1, 2, 5, 17, size, size + 3] {
                        let expected = plain(&sessions[0], &sorted, x, count);
                        assert_eq!(donors.draw(&sessions[1], x, count), expected, "{x} {count}");
                    }
                }
                let states = [0, 1].map(|at: usize| sessions[at].rng_uniform().to_bits());
                assert_eq!(states[0], states[1], "the numbers drawn for {size} donors");
            }
        }
    }
}
