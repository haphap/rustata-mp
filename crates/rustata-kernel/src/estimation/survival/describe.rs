//! The numbers of `stdescribe`: records, times, gaps and failures by subject.

use std::cmp::Ordering;

use super::records::{Groups, Records, is_missing};
use crate::dataset::{ColumnData, StataDataset};

/// The least value, the mean, the median and the largest value.
pub(super) type Spread = (f64, f64, f64, f64);

/// The totals and spreads over all subjects, which count with the weight of their first record.
#[derive(Default)]
pub(super) struct Description {
    pub(super) subjects: f64,
    pub(super) records: f64,
    pub(super) with_gap: f64,
    pub(super) gap: f64,
    pub(super) at_risk: f64,
    pub(super) failures: f64,
    pub(super) record_spread: Option<Spread>,
    pub(super) start_spread: Option<Spread>,
    pub(super) end_spread: Option<Spread>,
    pub(super) gap_spread: Option<Spread>,
    pub(super) at_risk_spread: Option<Spread>,
    pub(super) failure_spread: Option<Spread>,
}

/// The records that `stdescribe` counts, with their `weights` by row of the data.
///
/// Black-box Stata 19.5: it takes `_st != 0`, a missing `_st` too, and counts `_d != 0`, a missing
/// `_d` too, as a failure.
pub(super) fn described_records(
    data: &StataDataset,
    mask: &[bool],
    id: Option<&ColumnData>,
    weights: Option<&[f64]>,
) -> Records {
    let column = |name: &str| data.variable(name).expect("checked before").data();
    let [used, start, end, failed] =
        ["_st", "_t0", "_t", "_d"].map(|name| column(name).values_or_nan(mask));
    let id = id.filter(|id| id.has_any_missing());
    let counts = |&row: &usize| {
        mask[row]
            && used[row] != 0.0
            && !end[row].is_nan()
            && !start[row].is_nan()
            && weights.is_none_or(|weights| weights[row] > 0.0)
            && id.is_none_or(|id| !is_missing(id, row))
    };
    let rows: Vec<usize> = (0..mask.len()).filter(counts).collect();
    let pick = |values: &[f64]| rows.iter().map(|&row| values[row]).collect::<Vec<f64>>();
    Records {
        start: pick(&start),
        end: pick(&end),
        failed: rows.iter().map(|&row| failed[row] != 0.0).collect(),
        weights: weights.map(pick),
        rows,
    }
}

/// The subjects in ascending order, in which they are added up.
fn subjects(id: &ColumnData, records: &Records) -> Groups {
    let mut subjects = Groups::by_appearance(&[id], records);
    subjects.reorder(|&a, &b| id.cmp_rows(records.rows[a], records.rows[b]));
    subjects
}

pub(super) fn describe(records: &Records, id: Option<&ColumnData>) -> Description {
    let all: Vec<u32> = (0..records.len() as u32).collect();
    let (mut members, offsets) = match id {
        Some(id) => subjects(id, records).split(&all, |record| record as usize),
        None => (all, (0..=records.len()).collect()),
    };
    let count = offsets.len() - 1;
    let new = || Vec::with_capacity(count);
    let (mut sizes, mut starts, mut ends, mut at_risks, mut failures) =
        (new(), new(), new(), new(), new());
    let (mut weights, mut gaps, mut gap_weights) = (new(), Vec::new(), Vec::new());
    let mut sum = Description::default();
    let by_time = |a: &u32, b: &u32| -> Ordering {
        let (a, b) = (*a as usize, *b as usize);
        let by_end = records.end[a].total_cmp(&records.end[b]);
        by_end.then_with(|| records.start[a].total_cmp(&records.start[b]))
    };
    for at in offsets.windows(2) {
        let subject = &mut members[at[0]..at[1]];
        if !subject.is_sorted_by(|a, b| by_time(a, b).is_le()) {
            subject.sort_by(by_time);
        }
        let weight = records.weight(subject[0] as usize);
        let (mut at_risk, mut failed, mut has_gap) = (0.0, 0.0, false);
        let mut last_end = None;
        for &record in subject.iter() {
            let record = record as usize;
            let (start, end) = (records.start[record], records.end[record]);
            at_risk += end - start;
            failed += f64::from(u8::from(records.failed[record]));
            let gap = last_end.map_or(0.0, |last_end| start - last_end);
            if gap != 0.0 {
                has_gap |= gap > 0.0;
                gaps.push(gap);
                gap_weights.push(weight);
                sum.gap += weight * gap;
            }
            last_end = Some(end);
        }
        let size = subject.len() as f64;
        sum.subjects += weight;
        sum.records += weight * size;
        sum.with_gap += if has_gap { weight } else { 0.0 };
        sum.at_risk += weight * at_risk;
        sum.failures += weight * failed;
        sizes.push(size);
        starts.push(records.start[subject[0] as usize]);
        ends.push(records.end[subject[subject.len() - 1] as usize]);
        at_risks.push(at_risk);
        failures.push(failed);
        weights.push(weight);
    }
    let is_weighted = records.weights().is_some();
    let spread = |values: Vec<f64>, weights: &[f64]| match is_weighted {
        true => weighted_spread(&values, weights),
        false => plain_spread(values),
    };
    // Without gaps and late entries the time at risk is the last time.
    let same = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    let ends_are_at_risk = same(&ends, &at_risks);
    sum.end_spread = spread(ends, &weights);
    sum.at_risk_spread = match ends_are_at_risk {
        true => sum.end_spread,
        false => spread(at_risks, &weights),
    };
    sum.record_spread = spread(sizes, &weights);
    sum.start_spread = spread(starts, &weights);
    sum.failure_spread = spread(failures, &weights);
    sum.gap_spread = spread(gaps, &gap_weights);
    sum
}

/// [`weighted_spread`] if every value counts once. The values are added up as they rise, which only
/// matters for sums that are not exact.
fn plain_spread(mut values: Vec<f64>) -> Option<Spread> {
    const EXACT: f64 = 9_007_199_254_740_992.0; // 2^53
    let n = values.len();
    if n == 0 {
        return None;
    }
    let middle = n / 2;
    let is_whole = values.iter().all(|&v| v as i64 as f64 == v);
    let (least, below, at, most);
    let mut total = 0.0;
    if is_whole && values.iter().map(|v| v.abs()).sum::<f64>() < EXACT {
        total += values.iter().sum::<f64>();
        least = values.iter().copied().fold(f64::INFINITY, f64::min);
        most = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let (left, median, _) = values.select_nth_unstable_by(middle, f64::total_cmp);
        below = left.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        at = *median;
    } else {
        if !values.is_sorted_by(|a, b| a.total_cmp(b).is_le()) {
            values.sort_unstable_by(f64::total_cmp);
        }
        for value in &values {
            total += value;
        }
        (least, most) = (values[0], values[n - 1]);
        below = if middle > 0 {
            values[middle - 1]
        } else {
            least
        };
        at = values[middle];
    }
    let median = if n.is_multiple_of(2) && below != at {
        0.5 * (below + at)
    } else {
        at
    };
    Some((least, total / n as f64, median, most))
}

/// As `summarize [aw=w], detail` has them. The weights of equal values are added up first.
fn weighted_spread(values: &[f64], weights: &[f64]) -> Option<Spread> {
    let mut sorted: Vec<(f64, f64)> = (values.iter().copied())
        .zip(weights.iter().copied())
        .collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (least, most) = (sorted.first()?.0, sorted.last()?.0);
    let mut collapsed: Vec<(f64, f64)> = Vec::with_capacity(sorted.len());
    let mut total_w = 0.0;
    let mut weighted_sum = 0.0;
    for (x, w) in sorted {
        total_w += w;
        weighted_sum += x * w;
        if let Some(last) = collapsed.last_mut()
            && last.0 == x
        {
            last.1 += w;
        } else {
            collapsed.push((x, w));
        }
    }
    if total_w <= 0.0 || !total_w.is_finite() {
        return None;
    }
    let target = total_w * 0.5;
    let mut cum = 0.0;
    let mut median = most;
    for (i, &(x, w)) in collapsed.iter().enumerate() {
        let next = cum + w;
        if next == target {
            let following = collapsed.get(i + 1).map_or(x, |&(y, _)| y);
            median = 0.5 * (x + following);
            break;
        }
        if next > target {
            median = x;
            break;
        }
        cum = next;
    }
    Some((least, weighted_sum / total_w, median, most))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shortcuts for values that count once against the general way.
    #[test]
    fn plain_values_have_the_spread_of_values_with_weight_one() {
        let mut state = 9_u64;
        let mut draw = move |below: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % below
        };
        let bits = |s: Option<Spread>| s.map(|s| [s.0, s.1, s.2, s.3].map(f64::to_bits));
        for case in 0..2000 {
            let n = draw(12) as usize + if case % 20 == 0 { 300 } else { 0 };
            let kind = draw(5);
            let values: Vec<f64> = (0..n)
                .map(|_| match kind {
                    0 => 1.0,
                    1 => draw(5) as f64,
                    2 => draw(1000) as f64 - 500.0,
                    3 => draw(1 << 30) as f64 / 7.0,
                    _ => draw(1 << 30) as f64 * 2_f64.powi(24),
                })
                .collect();
            let general = weighted_spread(&values, &vec![1.0; n]);
            assert_eq!(bits(plain_spread(values)), bits(general), "case {case}");
        }
    }

    #[test]
    fn subjects_are_added_up_as_their_numbers_rise() {
        let weights = [0.8, 1.7, 1.2, 1.9, 2.0, 0.3];
        let records = Records::of(&weights.map(|weight| (0.0, 1.0, true, weight)));
        let numbers = [3, -2, 0, -70, 12, 1];
        let id = ColumnData::Int(
            numbers
                .map(crate::dataset::PackedInt::finite)
                .into_iter()
                .collect(),
        );
        let mut order: Vec<usize> = (0..weights.len()).collect();
        order.sort_by_key(|&i| numbers[i]);
        let total = order.iter().fold(0.0, |sum, &i| sum + weights[i]);
        let subjects = describe(&records, Some(&id)).subjects;
        assert_eq!(subjects.to_bits(), total.to_bits());
        let bits_order = [2, 5, 0, 4, 1, 3];
        let other = bits_order.iter().fold(0.0, |sum, &i| sum + weights[i]);
        assert_ne!(total.to_bits(), other.to_bits());
    }

    #[test]
    fn records_are_put_together_by_subject() {
        let mut records = Records::of(&[
            (3.0, 5.0, true, 1.0),
            (0.0, 4.0, false, 1.0),
            (0.0, 2.0, false, 1.0),
            (2.0, 2.5, true, 1.0),
        ]);
        records.weights = None;
        let alone = describe(&records, None);
        assert_eq!(
            (alone.subjects, alone.records, alone.failures),
            (4.0, 4.0, 2.0)
        );
        assert_eq!(alone.at_risk_spread, Some((0.5, 2.125, 2.0, 4.0)));
        let id = ColumnData::Byte(
            [-1, 7, -1, -1]
                .map(crate::dataset::PackedByte::finite)
                .into_iter()
                .collect(),
        );
        let by_id = describe(&records, Some(&id));
        assert_eq!(
            (by_id.subjects, by_id.records, by_id.with_gap),
            (2.0, 4.0, 1.0)
        );
        assert_eq!(by_id.gap, 0.5);
        assert_eq!(by_id.gap_spread, Some((0.5, 0.5, 0.5, 0.5)));
        assert_eq!(by_id.record_spread, Some((1.0, 2.0, 2.0, 3.0)));
        assert_eq!(by_id.end_spread, Some((4.0, 4.5, 4.5, 5.0)));
        assert_eq!(by_id.failure_spread, Some((0.0, 1.0, 1.0, 2.0)));
    }
}
