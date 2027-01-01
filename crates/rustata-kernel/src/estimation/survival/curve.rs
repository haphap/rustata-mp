//! Who is at risk when a time of `stset` data ends, and the Kaplan-Meier curve.

use std::cell::OnceCell;

use super::ordered_sum::OrderedSum;
use super::records::{ByTime, Groups, Records, TimedRecord, time_of};
use crate::session::SessionError;

/// The records of some strata in the order of their times, and the groups in every stratum.
pub(in crate::estimation) struct RiskSets<'a> {
    records: &'a Records,
    /// By the end of the record.
    ends: ByTime,
    /// By its start. `None` if all are at risk before the first time ends.
    starts: Option<ByTime>,
    groups: Option<&'a Groups>,
    /// Whether every sum of weights is exact, so that it does not depend on the order.
    exact: bool,
    /// Whether every record counts once and is at risk when it ends.
    simple: bool,
    /// The place of each record among those of its group in its stratum, unless `exact`.
    places: Vec<u32>,
}

/// Who is at risk at one time.
struct AtRisk {
    /// The weight of each group.
    weights: Vec<f64>,
    count: usize,
    /// The sum for each group, unless all sums are exact.
    sums: Vec<OrderedSum>,
    /// The groups whose sum was not asked for since it changed.
    changed: Vec<usize>,
}

impl AtRisk {
    /// Takes in the `records` of `risk` that ever are at risk, or lets them go.
    fn change(&mut self, risk: &RiskSets, records: &[TimedRecord], enter: bool) {
        if risk.simple && risk.groups.is_none() {
            let count = records.len();
            self.weights[0] += if enter { count as f64 } else { -(count as f64) };
            self.count = if enter {
                self.count + count
            } else {
                self.count - count
            };
            return;
        }
        let all = risk.records;
        for &(_, record) in records {
            let at = record as usize;
            if !risk.simple && all.start[at] >= all.end[at] {
                continue;
            }
            let group = risk.group(record);
            let weight = if enter {
                all.weight(at)
            } else {
                -all.weight(at)
            };
            self.count = if enter {
                self.count + 1
            } else {
                self.count - 1
            };
            if self.sums.is_empty() {
                self.weights[group] += weight;
            } else {
                self.sums[group].set(risk.places[at] as usize, weight.max(0.0));
                self.changed.push(group);
            }
        }
    }

    fn weights(&mut self) -> &[f64] {
        for group in self.changed.drain(..) {
            self.weights[group] = self.sums[group].total();
        }
        &self.weights
    }
}

/// Whether all sums of some of these positive weights are exact: they are multiples of one power of
/// two, and all of them together are less than 2^53 times this power.
fn add_up_exactly(weights: &[f64]) -> bool {
    let unit = |weight: f64| {
        let bits = weight.to_bits();
        let (power, digits) = ((bits >> 52) as i32, bits & ((1 << 52) - 1));
        match digits {
            // A subnormal number.
            _ if power == 0 => -1074 + digits.trailing_zeros() as i32,
            0 => power - 1023,
            _ => power - 1075 + digits.trailing_zeros() as i32,
        }
    };
    let Some(unit) = weights.iter().map(|&weight| unit(weight)).min() else {
        return true;
    };
    let most = 2_f64.powi(unit.saturating_add(53).min(1023));
    unit > -1000 && weights.iter().sum::<f64>() < most
}

impl<'a> RiskSets<'a> {
    /// `ends` has all records by the end of their time, without strata.
    pub(in crate::estimation) fn new(
        records: &'a Records,
        ends: ByTime,
        strata: Option<&Groups>,
        groups: Option<&'a Groups>,
        threads: usize,
    ) -> Self {
        let strata = strata.filter(|strata| strata.len() > 1);
        let at_risk = |record: usize| records.start[record] < records.end[record];
        let all_at_risk = (0..records.len()).all(at_risk);
        let first_end = ends.group(0).first().map_or(0.0, |first| time_of(first.0));
        // A record that starts later than the first one ends has to wait for its time.
        let late = |record: usize| records.start[record] >= first_end && at_risk(record);
        let starts = (0..records.len()).any(late).then(|| {
            let starts = (0..records.len()).filter(|&record| at_risk(record));
            let starts = ByTime::new(
                starts.map(|record| (record, records.start[record])),
                threads,
            );
            strata.map_or_else(|| starts.clone(), |strata| starts.split(strata))
        });
        let exact = records.weights().is_none_or(add_up_exactly);
        Self {
            records,
            ends: strata.map_or_else(|| ends.clone(), |strata| ends.split(strata)),
            starts,
            groups,
            exact,
            simple: records.weights().is_none() && all_at_risk,
            places: vec![0; if exact { 0 } else { records.len() }],
        }
    }

    fn group(&self, record: u32) -> usize {
        self.groups
            .map_or(0, |groups| groups.of[record as usize] as usize)
    }

    /// All records of a stratum by the end of their time.
    pub(super) fn stratum(&self, stratum: usize) -> &[TimedRecord] {
        self.ends.group(stratum)
    }

    /// Calls `each` for the ascending times at which records of a stratum end and which `wanted`
    /// accepts, with the time, the weight at risk in each group, how many records are at risk and
    /// which ones end, in the order of the data.
    pub(super) fn each_time(
        &mut self,
        stratum: usize,
        wanted: impl Fn(&[TimedRecord]) -> bool,
        mut each: impl FnMut(f64, &[f64], usize, &[TimedRecord]) -> Result<(), SessionError>,
    ) -> Result<(), SessionError> {
        let groups = self.groups.map_or(1, Groups::len);
        let sums = match self.exact {
            true => Vec::new(),
            false => self.ordered_sums(stratum, groups),
        };
        let mut now = AtRisk {
            weights: vec![0.0; groups],
            count: 0,
            sums,
            changed: Vec::new(),
        };
        let this = &*self;
        let mut rest = this.ends.group(stratum);
        let mut starts = match &this.starts {
            Some(starts) => starts.group(stratum),
            None => {
                now.change(this, rest, true);
                &[]
            }
        };
        while let Some(&(key, _)) = rest.first() {
            let same = rest.iter().take_while(|record| record.0 == key).count();
            let (ending, later) = rest.split_at(same);
            rest = later;
            let waiting = starts.iter().take_while(|start| start.0 < key).count();
            let (starting, later) = starts.split_at(waiting);
            starts = later;
            now.change(this, starting, true);
            if wanted(ending) {
                let count = now.count;
                each(time_of(key), now.weights(), count, ending)?;
            }
            now.change(this, ending, false);
        }
        Ok(())
    }

    /// What the records that enter at a failure time of a stratum add to its weight in
    /// `sts test, fh(p q)`, for each of these times. Black-box Stata 19.5: they have the weight of
    /// the last failure time up to their own end already, and the largest weight at a time counts.
    /// Empty if no record enters at such a time.
    pub(super) fn entering_weights(
        &mut self,
        stratum: usize,
        [p, q]: [f64; 2],
    ) -> Result<Vec<f64>, SessionError> {
        if self.starts.is_none() {
            return Ok(Vec::new());
        }
        let records = self.records;
        let fails = |record: &TimedRecord| records.failed[record.1 as usize];
        let of_stratum = self.ends.group(stratum);
        let failing = of_stratum.iter().filter(|record| fails(record));
        let mut times: Vec<f64> = failing.map(|record| time_of(record.0)).collect();
        times.dedup();
        let up_to = |t: f64| times.partition_point(|time| *time <= t);
        let entry = |record: &TimedRecord| {
            let [start, end] = [&records.start, &records.end].map(|times| times[record.1 as usize]);
            let at = up_to(start).checked_sub(1)?;
            (start < end && times[at] == start).then(|| (at, up_to(end) - 1))
        };
        let entries: Vec<(usize, usize)> = of_stratum.iter().filter_map(entry).collect();
        if entries.is_empty() {
            return Ok(Vec::new());
        }
        // The curve of all groups together.
        let groups = self.groups.take();
        let (mut survivor, mut before) = (1.0_f64, 1.0_f64);
        let mut weights = Vec::with_capacity(times.len());
        let curve = self.each_time(
            stratum,
            |ending| ending.iter().any(fails),
            |_, at_risk, _, ending| {
                weights.push(before.powf(p) * (1.0 - before).powf(q));
                let failing = ending.iter().filter(|record| fails(record));
                let fail: f64 = failing.map(|r| records.weight(r.1 as usize)).sum();
                survivor *= 1.0 - fail / at_risk[0];
                if survivor > 0.0 {
                    before = survivor;
                }
                Ok(())
            },
        );
        self.groups = groups;
        curve?;
        let mut largest = vec![0.0_f64; times.len()];
        for (at, last) in entries {
            largest[at] = largest[at].max(weights[last]);
        }
        Ok(largest)
    }

    /// The sum of the weights at risk for each group of a stratum, before anybody is at risk.
    fn ordered_sums(&mut self, stratum: usize, groups: usize) -> Vec<OrderedSum> {
        let mut records: Vec<u32> = self.ends.group(stratum).iter().map(|r| r.1).collect();
        records.sort_unstable();
        let mut counts = vec![0; groups];
        for record in records {
            let count = &mut counts[self.group(record)];
            self.places[record as usize] = *count;
            *count += 1;
        }
        let sum = |count: u32| OrderedSum::new(count as usize);
        counts.into_iter().map(sum).collect()
    }
}

/// The weights of the records of a stratum that enter before a time.
pub(super) struct EnteredWeights<'a> {
    records: &'a Records,
    stratum: &'a [TimedRecord],
    /// The weight of all records.
    all: f64,
    /// Whether all weights are short binary fractions.
    short: bool,
    /// The ascending starts, each with the weight up to there.
    sums: OnceCell<Vec<(f64, f64)>>,
}

impl<'a> EnteredWeights<'a> {
    pub(super) fn new(records: &'a Records, stratum: &'a [TimedRecord]) -> Self {
        let weights = || stratum.iter().map(|r| records.weight(r.1 as usize));
        let is_plain = records.weights().is_none();
        Self {
            records,
            stratum,
            all: if is_plain {
                stratum.len() as f64
            } else {
                weights().sum()
            },
            short: is_plain || weights().all(|weight| is_binary_fraction(weight, 20)),
            sums: OnceCell::new(),
        }
    }

    /// Whether `left`, the weight that is still at risk after the failures at `t`, may be nothing
    /// but the rounding of a running sum over the weights that entered before.
    pub(super) fn hide(&self, left: f64, t: f64) -> bool {
        left < 2e-11 * self.all && left < 1e-11 * self.before(t)
    }

    fn before(&self, t: f64) -> f64 {
        let sums = self.sums.get_or_init(|| {
            let records = self.stratum.iter().map(|r| r.1 as usize);
            let start = |record| (self.records.start[record], self.records.weight(record));
            let mut sums: Vec<(f64, f64)> = records.map(start).collect();
            sums.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut sum = 0.0;
            for (_, weight) in &mut sums {
                sum += *weight;
                *weight = sum;
            }
            sums
        });
        let entered = sums.partition_point(|(start, _)| *start < t);
        entered.checked_sub(1).map_or(0.0, |last| sums[last].1)
    }

    /// Whether the running sum of the weights that enter before `t` is exact: they are binary
    /// fractions, and short ones at risk if all of these fail.
    pub(super) fn are_exact(&self, t: f64, all_fail: bool) -> bool {
        let is_exact = |record: usize| {
            let is_short = all_fail && self.records.end[record] >= t;
            is_binary_fraction(self.records.weight(record), if is_short { 20 } else { 40 })
        };
        let records = || self.stratum.iter().map(|r| r.1 as usize);
        self.short
            || records()
                .filter(|&record| self.records.start[record] < t)
                .all(is_exact)
    }
}

fn is_binary_fraction(x: f64, digits: i32) -> bool {
    (x * 2_f64.powi(digits)).fract() == 0.0
}

#[derive(Debug, Clone)]
pub(in crate::estimation) struct KmPoint {
    pub(in crate::estimation) time: f64,
    pub(super) at_risk: f64,
    pub(super) fail: f64,
    pub(super) lost: f64,
    pub(in crate::estimation) survivor: f64,
    pub(super) has_fail: bool,
    pub(super) hazard: f64,
    pub(super) na_cumhaz: f64,
    /// The variance of `na_cumhaz`.
    na_variance: f64,
    /// The survivor function and the sum in Greenwood's formula that its standard error comes from.
    ///
    /// Black-box Stata 19.5: `se(s)`, `lb(s)`, `ub(s)` are missing (`.`) before the first failure
    /// event, and carry forward the previous finite values if `s` reaches `0`.
    greenwood: (f64, f64),
}

impl KmPoint {
    /// A point without records and errors.
    pub(super) fn bare(time: f64, survivor: f64, na_cumhaz: f64) -> Self {
        Self {
            time,
            at_risk: 0.0,
            fail: 0.0,
            lost: 0.0,
            survivor,
            has_fail: false,
            hazard: f64::NAN,
            na_cumhaz,
            na_variance: f64::NAN,
            greenwood: (f64::NAN, f64::NAN),
        }
    }

    /// The standard error of `survivor`, not a number if it is missing.
    pub(super) fn std_err(&self) -> f64 {
        let (survivor, sum) = self.greenwood;
        survivor * sum.sqrt()
    }

    /// A limit of the confidence interval: the lower one for a normal quantile `z`, the upper one
    /// for `-z`.
    pub(super) fn limit(&self, z: f64) -> f64 {
        let (survivor, sum) = self.greenwood;
        let error = sum.sqrt() / survivor.ln().abs();
        survivor.powf((z * error).exp()).clamp(0.0, 1.0)
    }

    /// The standard error of `na_cumhaz`.
    pub(super) fn na_se(&self) -> f64 {
        match self.na_variance > 0.0 {
            true => self.na_variance.sqrt(),
            false => f64::NAN,
        }
    }
}

/// The normal quantile of a confidence interval.
pub(super) fn critical_value(level: f64) -> f64 {
    let alpha = (1.0 - level / 100.0) / 2.0;
    statrs::distribution::Normal::new(0.0, 1.0)
        .map(|n| statrs::distribution::ContinuousCDF::inverse_cdf(&n, 1.0 - alpha))
        .unwrap_or(1.959_963_984_540_054)
}

/// Calls `each` for every point of the Kaplan-Meier curve of one stratum, which has one group, with
/// the records that end there.
pub(in crate::estimation) fn each_point(
    risk: &mut RiskSets,
    stratum: usize,
    mut each: impl FnMut(&KmPoint, &[TimedRecord]),
) {
    let records = risk.records;
    let mut point = KmPoint::bare(0.0, 1.0, 0.0);
    point.na_variance = 0.0;
    let mut sum = 0.0_f64;
    let mut last = point.greenwood;
    let done = risk.each_time(
        stratum,
        |_| true,
        |time, at_risk, _, ending| {
            let at_risk = at_risk[0];
            let (mut fail, mut lost) = (0.0, 0.0);
            for &(_, record) in ending {
                let weight = records.weight(record as usize);
                let failed = records.failed[record as usize];
                fail += if failed { weight } else { 0.0 };
                lost += if failed { 0.0 } else { weight };
            }
            (point.time, point.at_risk, point.fail, point.lost) = (time, at_risk, fail, lost);
            point.has_fail = at_risk > 0.0 && fail > 0.0;
            point.hazard = f64::NAN;
            if point.has_fail {
                point.hazard = fail / at_risk;
                point.survivor *= 1.0 - point.hazard;
                if at_risk > fail {
                    sum += fail / (at_risk * (at_risk - fail));
                }
                point.na_cumhaz += point.hazard;
                point.na_variance += fail / (at_risk * at_risk);
                // Records that fail without ever being at risk can take the curve below zero.
                let is_inside = point.survivor > 0.0 && point.survivor < 1.0 && sum > 0.0;
                if is_inside {
                    last = (point.survivor, sum);
                }
                point.greenwood = match is_inside || point.survivor == 0.0 {
                    true => last,
                    false => (f64::NAN, f64::NAN),
                };
            }
            each(&point, ending);
            Ok(())
        },
    );
    debug_assert!(done.is_ok());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draws(mut state: u64) -> impl FnMut(u64) -> u64 {
        move |below| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % below
        }
    }

    #[test]
    fn weights_add_up_exactly_if_they_share_a_unit() {
        assert!(add_up_exactly(&[]));
        assert!(add_up_exactly(&[1.0, 2.0, 3.0]));
        assert!(add_up_exactly(&[0.5, 0.75, 1e6]));
        assert!(add_up_exactly(&[f64::from(0.1_f32), 7.0]));
        assert!(!add_up_exactly(&[0.1, 1.0]));
        assert!(!add_up_exactly(&[2_f64.powi(-53), 1.0]));
        assert!(!add_up_exactly(&[9_007_199_254_740_992.0, 1.0]));
        assert!(!add_up_exactly(&[f64::MIN_POSITIVE / 2.0]));
        assert!(!add_up_exactly(&[8.9e307, 8.9e307, 8.9e307]));
    }

    /// Against sums over all records at every time.
    #[test]
    fn risk_sets_match_a_scan_of_every_record() {
        let mut draw = draws(20_261_225);
        for case in 0..900 {
            let n = [1, 2, 5, 40, 40, 40, 700][draw(7) as usize];
            let grid = 1 + draw(25);
            let kind = draw(5);
            // Ties, delayed entry, records that are never at risk, negative times.
            let list: Vec<(f64, f64, bool, f64)> = (0..n)
                .map(|_| {
                    let weight = match kind {
                        0 | 1 => 1.0 + draw(4) as f64,
                        2 => 0.25 * (1 + draw(9)) as f64,
                        3 => 0.1 * (1 + draw(9)) as f64,
                        _ => (1 + draw(1 << 30)) as f64 / 3e8,
                    };
                    let start = match draw(4) {
                        0 if case % 2 == 0 => draw(grid) as f64 - 2.0,
                        _ => 0.0,
                    };
                    (start, draw(grid) as f64 - 2.0, draw(2) == 0, weight)
                })
                .collect();
            let records = Records::of(&list);
            let mut numbered = |count: u64| {
                let mut groups = Groups {
                    of: (0..n).map(|_| draw(count) as u32).collect(),
                    first: vec![0; count as usize],
                };
                groups.of[0] = 0;
                groups
            };
            let (groups, strata) = (numbered(3), numbered(2));
            let ends = ByTime::new(list.iter().map(|r| r.1).enumerate(), 1);
            let mut risk = RiskSets::new(&records, ends, Some(&strata), Some(&groups), 1);
            for stratum in 0..2 {
                let of_stratum = |i: &usize| strata.of[*i] == stratum;
                let mut seen = Vec::new();
                let each = |time: f64, at_risk: &[f64], count, ending: &[TimedRecord]| {
                    let mut wanted = [0.0; 3];
                    let mut wanted_count = 0;
                    for i in (0..n).filter(of_stratum) {
                        if list[i].0 < time && list[i].1 >= time {
                            wanted[groups.of[i] as usize] += list[i].3;
                            wanted_count += 1;
                        }
                    }
                    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(at_risk), bits(&wanted), "case {case}, time {time}");
                    assert_eq!(count, wanted_count);
                    let ending: Vec<usize> = ending.iter().map(|r| r.1 as usize).collect();
                    let wanted = (0..n).filter(of_stratum).filter(|&i| list[i].1 == time);
                    assert_eq!(ending, wanted.collect::<Vec<_>>());
                    seen.push(time);
                    Ok(())
                };
                risk.each_time(stratum as usize, |_| true, each).unwrap();
                let mut times: Vec<f64> = (0..n).filter(of_stratum).map(|i| list[i].1).collect();
                times.sort_by(f64::total_cmp);
                times.dedup();
                assert_eq!(seen, times);
            }
        }
    }

    /// The weight that every record which enters at a failure time asks for, found one by one.
    #[test]
    fn records_that_enter_at_a_failure_time_raise_its_weight() {
        let mut draw = draws(31);
        let mut raised = 0;
        for _ in 0..600 {
            let n = 1 + draw(25) as usize;
            let record = |_| {
                let start = draw(6) as f64;
                (
                    start,
                    start + draw(4) as f64,
                    draw(3) > 0,
                    0.3 * (1 + draw(5)) as f64,
                )
            };
            let list: Vec<(f64, f64, bool, f64)> = (0..n).map(record).collect();
            let records = Records::of(&list);
            let groups = Groups {
                of: (0..n as u32).map(|i| i % 2).collect(),
                first: vec![0; 2.min(n)],
            };
            let ends = ByTime::new(list.iter().map(|r| r.1).enumerate(), 1);
            let mut risk = RiskSets::new(&records, ends, None, Some(&groups), 1);
            let found = risk.entering_weights(0, [1.0, 0.5]).unwrap();
            assert!(risk.groups.is_some());
            let mut times: Vec<f64> = list.iter().filter(|r| r.2).map(|r| r.1).collect();
            times.sort_by(f64::total_cmp);
            times.dedup();
            let (mut survivor, mut before) = (1.0_f64, 1.0_f64);
            let mut weights = Vec::new();
            for &t in &times {
                let at_risk = list.iter().filter(|r| r.0 < t && r.1 >= t);
                let at_risk = at_risk.fold(0.0, |sum, r| sum + r.3);
                let fail = list.iter().filter(|r| r.1 == t && r.2);
                let fail = fail.fold(0.0, |sum, r| sum + r.3);
                weights.push(before * (1.0 - before).powf(0.5));
                survivor *= 1.0 - fail / at_risk;
                before = if survivor > 0.0 { survivor } else { before };
            }
            let mut wanted = vec![0.0_f64; times.len()];
            for &(start, end, _, _) in list.iter().filter(|r| r.0 < r.1) {
                for (at, _) in times.iter().enumerate().filter(|(_, time)| **time == start) {
                    let last = times.iter().rposition(|time| *time <= end).unwrap();
                    wanted[at] = wanted[at].max(weights[last]);
                }
            }
            if found.is_empty() {
                assert!(wanted.iter().all(|weight| *weight == 0.0));
            } else {
                assert_eq!(found, wanted);
                raised += 1;
            }
        }
        assert!(raised > 300);
    }

    #[test]
    fn what_is_left_may_be_rounding() {
        let list = [
            (0.0, 5.0, true, 0.1),
            (2.0, 5.0, true, 0.25),
            (4.0, 9.0, false, 3.0),
        ];
        let records = Records::of(&list);
        let ends = ByTime::new(list.iter().map(|r| r.1).enumerate(), 1);
        let entered = EnteredWeights::new(&records, ends.group(0));
        assert_eq!(
            [0.0, 1.0, 2.0, 3.0, 9.0].map(|t| entered.before(t)),
            [0.0, 0.1, 0.1, 0.35, 3.35]
        );
        assert!(entered.hide(1e-17, 1.0) && !entered.hide(1e-17, 0.0) && !entered.hide(0.1, 9.0));
        assert!(entered.are_exact(0.0, true) && !entered.are_exact(1.0, true));
    }

    /// One is lost, three of ten fail, one is lost, four of six fail, and the last two fail.
    #[test]
    fn a_curve_has_the_errors_of_greenwood() {
        let times = [2.0, 2.0, 2.0, 3.0, 5.0, 5.0, 5.0, 5.0, 7.0, 7.0];
        let record = |&time: &f64| (0.0, time, time != 3.0, 1.0);
        let mut list: Vec<_> = [1.0].iter().chain(&times).map(record).collect();
        list[0].2 = false;
        let records = Records::of(&list);
        let ends = ByTime::new(records.end.iter().copied().enumerate(), 1);
        let mut points = Vec::new();
        let mut risk = RiskSets::new(&records, ends, None, None, 1);
        each_point(&mut risk, 0, |point, ending| {
            points.push((point.clone(), ending.len()))
        });
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-14, "{a} {b}");
        let of = |i: usize| (points[i].0.time, points[i].0.at_risk, points[i].1);
        assert_eq!(
            [0, 1, 2, 3, 4].map(of),
            [
                (1.0, 11.0, 1),
                (2.0, 10.0, 3),
                (3.0, 7.0, 1),
                (5.0, 6.0, 4),
                (7.0, 2.0, 2),
            ]
        );
        let first = &points[0].0;
        assert!(first.std_err().is_nan() && first.na_se().is_nan() && !first.has_fail);
        let sum = 3.0 / 70.0 + 4.0 / 12.0;
        let (late, last) = (&points[3].0, &points[4].0);
        near(late.survivor, 0.7 / 3.0);
        near(late.std_err(), late.survivor * f64::sqrt(sum));
        near(late.na_se(), f64::sqrt(3.0 / 100.0 + 4.0 / 36.0));
        let z = critical_value(95.0);
        near(z, 1.959_963_984_540_054);
        let shift = z * f64::sqrt(sum) / late.survivor.ln();
        near(late.limit(z), late.survivor.powf((-shift).exp()));
        assert!(late.limit(z) < late.survivor && late.survivor < late.limit(-z));
        // At zero the last errors stay.
        assert_eq!((last.survivor, last.std_err()), (0.0, late.std_err()));
        assert_eq!(last.limit(z), late.limit(z));
    }
}
