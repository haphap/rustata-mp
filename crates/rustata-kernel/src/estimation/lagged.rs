//! Lags of series that are stored in the order of time, for the time series commands.

use std::borrow::Cow;

use rustata_mata::pair_sums::{PairSums, WeightOrder};

use crate::estimation::ml_common::invert_sym;
use crate::estimation::timeseries::SeriesKey;

/// The periods in which a series is known, ascending. A lag is a number of steps, which may be
/// longer than one, so that times between two periods are possible.
pub(crate) struct Periods(Vec<SeriesKey>);

impl Periods {
    /// The periods of `observations`, pairs of a period and a row, and the row of each. Of rows with
    /// the same period the last one counts.
    pub(crate) fn new(mut observations: Vec<(SeriesKey, usize)>) -> (Self, Vec<usize>) {
        if observations.windows(2).any(|w| w[0].0 >= w[1].0) {
            observations.reverse();
            observations.sort_by_key(|&(period, _)| period);
            observations.dedup_by_key(|&mut (period, _)| period);
        }
        let (periods, rows) = observations.into_iter().unzip();
        (Self(periods), rows)
    }

    pub(crate) fn at(&self, place: usize) -> SeriesKey {
        self.0[place]
    }

    pub(crate) fn place(&self, period: SeriesKey) -> Option<usize> {
        self.0.binary_search(&period).ok()
    }

    /// The place of the period that is `lag` steps before the one at `place`.
    pub(crate) fn earlier(&self, place: usize, lag: usize, step: SeriesKey) -> Option<usize> {
        let period = self.0[place] - lag as SeriesKey * step;
        // Without a gap it is at this place.
        match place.checked_sub(lag) {
            Some(earlier) if self.0[earlier] == period => Some(earlier),
            _ => self.0[..place].binary_search(&period).ok(),
        }
    }

    /// Which of `places` have all of the `lags`: their numbers in that list.
    pub(crate) fn with_lags(
        &self,
        places: &[usize],
        lags: impl Iterator<Item = usize> + Clone,
        step: SeriesKey,
    ) -> Vec<usize> {
        let has_lags = |&nth: &usize| {
            let mut lags = lags.clone();
            lags.all(|lag| self.earlier(places[nth], lag, step).is_some())
        };
        (0..places.len()).filter(has_lags).collect()
    }

    /// The places that are `lag` steps before `places`, all of which have that lag.
    pub(crate) fn lagged(&self, places: &[usize], lag: usize, step: SeriesKey) -> Vec<usize> {
        let earlier = |&place: &usize| self.earlier(place, lag, step);
        places.iter().filter_map(earlier).collect()
    }
}

/// `values` at `places`, which ascend. Without a gap between them nothing is copied.
pub(crate) fn values_at<'a>(values: &'a [f64], places: &[usize]) -> Cow<'a, [f64]> {
    match places {
        [first, .., last] if last - first + 1 == places.len() => {
            Cow::Borrowed(&values[*first..=*last])
        }
        _ => places.iter().map(|&place| values[place]).collect(),
    }
}

/// The sums of products of all pairs of `columns` with `n` rows. Each starts at `start`.
pub(crate) fn pair_sums(columns: &[Cow<'_, [f64]>], n: usize, start: f64) -> PairSums {
    let column = |j: usize| columns[j].iter().copied();
    PairSums::new(
        columns.len(),
        &vec![1.0; n],
        WeightOrder::Last,
        start,
        column,
    )
}

/// Solve `X'X b = X'y` for the columns `x` and each of the columns `y` in `sums`: the coefficients
/// for each `y`, and the inverse of `X'X`. `None` if `X'X` is singular.
pub(crate) fn solve_each(
    sums: &PairSums,
    x: &[usize],
    y: &[usize],
) -> Option<(Vec<Vec<f64>>, Vec<f64>)> {
    let sum = |a: usize, b: usize| sums.get(a.max(b), a.min(b));
    let pairs = x.iter().flat_map(|&a| x.iter().map(move |&b| (a, b)));
    let xx: Vec<f64> = pairs.map(|(a, b)| sum(a, b)).collect();
    let inverse = invert_sym(&xx, x.len())?;
    let coefficients = |&y: &usize| {
        let xy: Vec<f64> = x.iter().map(|&a| sum(a, y)).collect();
        let row = |a: usize| &inverse[a * x.len()..][..x.len()];
        (0..x.len())
            .map(|a| row(a).iter().zip(&xy).fold(0.0, |s, (v, xy)| s + v * xy))
            .collect()
    };
    Some((y.iter().map(coefficients).collect(), inverse))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn lags_are_found_as_in_a_map() {
        for (step, keep) in [(1, 1), (1, 3), (2, 1), (7, 5)] {
            // Some periods are missing, some come twice, and they are not in order.
            let period = |row: usize| ((row * 37) % 101) as SeriesKey * step - 40;
            let rows = (0..120).filter(|row| row % 11 >= keep);
            let observations: Vec<(SeriesKey, usize)> =
                rows.map(|row| (period(row), row)).collect();
            let map: BTreeMap<SeriesKey, usize> = observations.iter().copied().collect();
            let (periods, rows) = Periods::new(observations);
            assert_eq!(rows, map.values().copied().collect::<Vec<_>>());
            for (place, (period, _)) in map.iter().enumerate() {
                assert_eq!(
                    (periods.at(place), periods.place(*period)),
                    (*period, Some(place))
                );
                for lag in 0..130 {
                    let row = periods.earlier(place, lag, step).map(|place| rows[place]);
                    let expected = map.get(&(period - lag as SeriesKey * step)).copied();
                    assert_eq!(row, expected, "{step} {place} {lag}");
                }
            }
            let places: Vec<usize> = (0..rows.len()).collect();
            let kept = periods.with_lags(&places, 1..=3, step);
            for lag in 1..=3 {
                assert_eq!(periods.lagged(&kept, lag, step).len(), kept.len());
            }
        }
    }
}
