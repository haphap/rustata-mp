//! The statistics of `gcollapse`, `gegen` and `gstats winsor` for groups of rows.

use super::{GStat, MISSING, by_value, gini, num_of, percentile, select_value};
use crate::commands::data_glue::detail_percentile;
use crate::dataset::{ColumnData, RowGroups, StataNum, StataStorageType};
use crate::estimation::sample::WeightKind;

/// Where the numbers of the rows are.
#[derive(Clone, Copy)]
pub(super) enum Cells<'a> {
    Column(&'a ColumnData),
    /// One number for each row of the data.
    Numbers(&'a [StataNum]),
}

/// One statistic of some cells, for any group of rows.
#[derive(Clone, Copy)]
pub(super) struct GroupStat<'a> {
    stat: GStat,
    cells: Cells<'a>,
    weights: Option<(&'a [f64], WeightKind)>,
    /// The weight of all rows of the sample that are not missing, for `percent`.
    sample_weight: f64,
}

impl<'a> GroupStat<'a> {
    /// `sample` has a mark for each row of the data.
    pub(super) fn new(
        stat: GStat,
        cells: Cells<'a>,
        weights: Option<(&'a [f64], WeightKind)>,
        sample: &[bool],
    ) -> Self {
        let sample_weight = if stat == GStat::Percent {
            let rows = (0..sample.len()).filter(|&row| sample[row]);
            let number = |row: usize| match cells {
                Cells::Column(column) => column.get_num(row).unwrap_or(MISSING),
                Cells::Numbers(numbers) => numbers[row],
            };
            rows.filter(|&row| !number(row).is_missing())
                .map(|row| weights.map_or(1.0, |(weights, _)| weights[row]))
                .sum()
        } else {
            0.0
        };
        let raw = matches!(stat, GStat::RawSum | GStat::RawNanSum | GStat::RawSelect(_));
        // Black-box gtools: in an unweighted call `rawselect#` / `rawselect-#` pick one position
        // further from the requested end (`rawselect1` is the 2nd smallest); weighted calls pick
        // the unweighted `#`-th value.
        let stat = match (stat, weights) {
            (GStat::RawSelect(k), None) => GStat::RawSelect(k + k.signum()),
            _ => stat,
        };
        Self {
            stat,
            cells,
            weights: if raw { None } else { weights },
            sample_weight,
        }
    }

    /// The statistic of each group.
    pub(super) fn of_groups(&self, groups: &RowGroups, threads: usize) -> Vec<StataNum> {
        #[cfg(not(target_arch = "wasm32"))]
        if threads > 1
            && groups.len() > 1
            && crate::parallel::is_worth_threads(
                groups.total_rows(),
                crate::parallel::PARALLEL_COLLAPSE_THRESHOLD,
            )
        {
            use rayon::prelude::*;
            let side_by_side = crate::parallel::try_run_in_pool(threads, || {
                groups.par_iter().map(|group| self.of(group)).collect()
            });
            if let Some(numbers) = side_by_side {
                return numbers;
            }
        }
        let _ = threads;
        groups.iter().map(|group| self.of(group)).collect()
    }

    fn of(&self, group: &[usize]) -> StataNum {
        macro_rules! of_numbers {
            ($number:expr) => {
                match self.weights {
                    None => self.of_cells(group, $number, |_| 1.0),
                    Some((weights, _)) => self.of_cells(group, $number, |row| weights[row]),
                }
            };
        }
        match self.cells {
            Cells::Numbers(numbers) => of_numbers!(|row: usize| numbers[row]),
            Cells::Column(column) => match column {
                ColumnData::Byte(cells) => of_numbers!(|row: usize| cells[row].to_stata_num()),
                ColumnData::Int(cells) => of_numbers!(|row: usize| cells[row].to_stata_num()),
                ColumnData::Long(cells) => of_numbers!(|row: usize| cells[row].to_stata_num()),
                ColumnData::Float(cells) => of_numbers!(|row: usize| cells[row].to_stata_num()),
                ColumnData::Double(cells) => of_numbers!(|row: usize| cells[row].to_stata_num()),
                ColumnData::Str(_) | ColumnData::StrL(_) => of_numbers!(|_: usize| MISSING),
            },
        }
    }

    /// The statistic of the rows `group` (in the order of the data), with their numbers and
    /// weights. Only statistics that need an order keep the numbers.
    fn of_cells(
        &self,
        group: &[usize],
        number: impl Fn(usize) -> StataNum,
        weight: impl Fn(usize) -> f64,
    ) -> StataNum {
        let kind = self.weights.map(|(_, kind)| kind);
        let numbers = || group.iter().map(|&row| number(row));
        let there = || {
            group
                .iter()
                .filter_map(|&row| Some((number(row).finite()?, weight(row))))
        };
        let values = || there().map(|(x, _)| x);
        let pairs = || there().collect::<Vec<_>>();
        let totals = || Totals::of(there());
        let size = |of: &Totals| match kind {
            Some(WeightKind::Frequency) => of.weight,
            _ => of.count,
        };
        let variance = |of: &Totals| -> Option<f64> {
            let mean = of.mean()?;
            let squares: f64 = there().map(|(x, w)| w * (x - mean) * (x - mean)).sum();
            let (n, weight) = (of.count, of.weight);
            let var = match kind {
                None => (n >= 2.0).then(|| squares / (n - 1.0))?,
                Some(WeightKind::Analytic) => {
                    (n >= 2.0).then(|| n / (n - 1.0) * squares / weight)?
                }
                Some(_) => (weight > 1.0).then(|| squares / (weight - 1.0))?,
            };
            (var >= 0.0).then_some(var)
        };
        let sd = |of: &Totals| variance(of).map(f64::sqrt);
        let moment = |k: i32| -> Option<f64> {
            let of = totals();
            let mean = of.mean()?;
            let power = |k: i32| -> f64 {
                let powers = there().map(|(x, w)| w * (x - mean).powi(k));
                powers.sum::<f64>() / of.weight
            };
            let second = power(2);
            if second == 0.0 {
                return None;
            }
            Some(if k == 3 {
                power(3) / second.powf(1.5)
            } else {
                power(4) / (second * second)
            })
        };
        let value = match self.stat {
            GStat::First => return numbers().next().unwrap_or(MISSING),
            GStat::Last => return numbers().next_back().unwrap_or(MISSING),
            GStat::FirstNm => {
                return numbers().find(|n| !n.is_missing()).unwrap_or(MISSING);
            }
            GStat::LastNm => {
                return numbers().rfind(|n| !n.is_missing()).unwrap_or(MISSING);
            }
            GStat::Min => values().reduce(f64::min),
            GStat::Max => values().reduce(f64::max),
            GStat::Range => {
                let lo = values().reduce(f64::min);
                let hi = values().reduce(f64::max);
                lo.zip(hi).map(|(lo, hi)| hi - lo)
            }
            GStat::NUnique => Some(different(numbers()) as f64),
            GStat::NMissing => {
                let missing = group.iter().filter(|&&row| number(row).is_missing());
                Some(match kind {
                    None | Some(WeightKind::Analytic) => missing.count() as f64,
                    Some(_) => missing.map(|&row| weight(row)).sum(),
                })
            }
            GStat::Count => Some(match kind {
                None | Some(WeightKind::Analytic) => totals().count,
                Some(_) => totals().weight,
            }),
            GStat::Sum | GStat::NanSum | GStat::RawSum | GStat::RawNanSum => {
                let of = totals();
                if of.count == 0.0 {
                    matches!(self.stat, GStat::Sum | GStat::RawSum).then_some(0.0)
                } else {
                    Some(match kind {
                        Some(WeightKind::Analytic) => of.count * of.mean().unwrap_or(0.0),
                        _ => of.product,
                    })
                }
            }
            GStat::Mean => totals().mean(),
            GStat::Sd => sd(&totals()),
            GStat::Variance => variance(&totals()),
            GStat::Cv => {
                let of = totals();
                sd(&of).zip(of.mean()).map(|(sd, mean)| sd / mean)
            }
            GStat::SeMean => {
                let of = totals();
                sd(&of).map(|sd| sd / size(&of).sqrt())
            }
            GStat::SeBinomial => {
                let of = totals();
                of.mean().and_then(|p| root(p * (1.0 - p) / size(&of)))
            }
            GStat::SePoisson => {
                let of = totals();
                of.mean().and_then(|mean| root(mean / size(&of)))
            }
            GStat::Median => Ordered::of(there(), kind.is_some()).percentile(50.0),
            GStat::Pct(p) => Ordered::of(there(), kind.is_some()).percentile(p),
            GStat::Iqr => {
                let ordered = Ordered::of(there(), kind.is_some());
                let (hi, lo) = (ordered.percentile(75.0), ordered.percentile(25.0));
                hi.zip(lo).map(|(hi, lo)| hi - lo)
            }
            GStat::Percent => {
                let of = totals();
                (of.count > 0.0 && self.sample_weight > 0.0)
                    .then(|| 100.0 * of.weight / self.sample_weight)
            }
            GStat::Skewness => moment(3),
            GStat::Kurtosis => moment(4),
            GStat::GeoMean => {
                let of = totals();
                if of.count == 0.0 || values().any(|x| x < 0.0) {
                    None
                } else {
                    let logs: f64 = there().map(|(x, w)| w * x.ln()).sum();
                    Some((logs / of.weight).exp())
                }
            }
            GStat::Gini(mode) => gini(&pairs(), mode),
            GStat::Select(k) | GStat::RawSelect(k) => select_value(&pairs(), k),
        };
        num_of(value.filter(|v| v.is_finite()))
    }
}

fn root(variance: f64) -> Option<f64> {
    (variance >= 0.0).then(|| variance.sqrt())
}

/// The number of different values, each kind of missing counted as one.
fn different(numbers: impl Iterator<Item = StataNum>) -> usize {
    let mut keys: Vec<u64> = numbers
        .map(|number| match number {
            // Both zeros are one value.
            StataNum::Finite(x) => (x + 0.0).to_bits(),
            // No finite number has these bits.
            StataNum::Missing(tag) => f64::INFINITY.to_bits() + tag.index() as u64,
        })
        .collect();
    keys.sort_unstable();
    keys.dedup();
    keys.len()
}

/// Sums over the numbers of a group that are not missing.
struct Totals {
    count: f64,
    weight: f64,
    /// The sum of the numbers times their weights.
    product: f64,
}

impl Totals {
    fn of(cells: impl Iterator<Item = (f64, f64)>) -> Self {
        // -0.0 is where `Iterator::sum` starts, too: it leaves the first number as it is.
        let (mut count, mut weight, mut product) = (0_usize, -0.0, -0.0);
        for (x, w) in cells {
            count += 1;
            weight += w;
            product += x * w;
        }
        Self {
            count: count as f64,
            weight,
            product,
        }
    }

    fn mean(&self) -> Option<f64> {
        (self.count > 0.0 && self.weight != 0.0).then(|| self.product / self.weight)
    }
}

/// The numbers of a group in order.
pub(super) enum Ordered {
    Plain(Vec<f64>),
    Weighted(Vec<(f64, f64)>),
}

impl Ordered {
    pub(super) fn of(cells: impl Iterator<Item = (f64, f64)>, weighted: bool) -> Self {
        if weighted {
            let mut pairs: Vec<(f64, f64)> = cells.collect();
            pairs.sort_by(by_value);
            Self::Weighted(pairs)
        } else {
            let mut values: Vec<f64> = cells.map(|(x, _)| x).collect();
            values.sort_unstable_by(f64::total_cmp);
            Self::Plain(values)
        }
    }

    /// By the rule of [`percentile`].
    pub(super) fn percentile(&self, p: f64) -> Option<f64> {
        match self {
            Self::Plain(values) => (!values.is_empty()).then(|| detail_percentile(values, p)),
            Self::Weighted(pairs) => percentile(pairs, p, true),
        }
    }
}

/// A column of `rows` cells: for each row of a group the number `of` this group, coerced as Stata
/// stores it into `storage`; missing in the other rows.
pub(super) fn column_of_groups(
    storage: StataStorageType,
    rows: usize,
    groups: &RowGroups,
    of: impl Fn(usize) -> StataNum,
) -> ColumnData {
    macro_rules! column {
        ($type:ident, $packed:ident) => {{
            let mut cells = vec![MISSING.$packed(); rows];
            for (i, group) in groups.iter().enumerate() {
                let cell = of(i).$packed();
                for &row in group {
                    cells[row] = cell;
                }
            }
            ColumnData::$type(cells.into())
        }};
    }
    match storage {
        StataStorageType::Byte => column!(Byte, to_packed_byte),
        StataStorageType::Int => column!(Int, to_packed_int),
        StataStorageType::Long => column!(Long, to_packed_long),
        StataStorageType::Float => column!(Float, to_packed_float),
        _ => column!(Double, to_packed_double),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::gtools::GiniNeg;
    use crate::session::StataMissing;

    /// Numbers with missing values, zeros, repetitions and different sizes. Those of every 97th row
    /// are shares, as only a mean between 0 and 1 has a binomial error.
    fn number(row: usize) -> StataNum {
        match row % 13 {
            0 => StataNum::Missing(StataMissing::Dot),
            1 => StataNum::Missing(StataMissing::C),
            _ if row.is_multiple_of(97) => StataNum::Finite((row % 5) as f64 * 0.25),
            2 | 3 => StataNum::Finite(0.0),
            k => {
                StataNum::Finite(((row * 7919 % 1009) as f64 - 300.0) * 0.1_f64.powi(k as i32 % 4))
            }
        }
    }

    const STATS: [GStat; 33] = [
        GStat::Mean,
        GStat::Median,
        GStat::Pct(12.5),
        GStat::Sum,
        GStat::NanSum,
        GStat::RawSum,
        GStat::RawNanSum,
        GStat::Count,
        GStat::NMissing,
        GStat::NUnique,
        GStat::Sd,
        GStat::Variance,
        GStat::Cv,
        GStat::SeMean,
        GStat::SeBinomial,
        GStat::SePoisson,
        GStat::Min,
        GStat::Max,
        GStat::Range,
        GStat::First,
        GStat::Last,
        GStat::FirstNm,
        GStat::LastNm,
        GStat::Iqr,
        GStat::Percent,
        GStat::Skewness,
        GStat::Kurtosis,
        GStat::GeoMean,
        GStat::Gini(GiniNeg::Truncate),
        GStat::Gini(GiniNeg::Drop),
        GStat::Gini(GiniNeg::Keep),
        GStat::Select(2),
        GStat::RawSelect(-1),
    ];

    /// Every type of a column and every number of threads give the same bits, with groups of one
    /// row, of missing values only and of many rows.
    #[test]
    fn columns_and_threads_give_the_same_bits() {
        let rows = 40_000;
        let numbers: Vec<StataNum> = (0..rows).map(number).collect();
        let column = ColumnData::Double(numbers.iter().map(|n| n.to_packed_double()).collect());
        let weights: Vec<f64> = (0..rows).map(|row| (row % 5 + 1) as f64 * 0.7).collect();
        let sample: Vec<bool> = (0..rows).map(|row| row % 11 != 4).collect();
        let mut order: Vec<usize> = (0..rows).filter(|&row| sample[row]).collect();
        order.sort_by_key(|&row| (row % 13 == 0, row * 31 % 97, row));
        let mut offsets = vec![0, 1, 2, 9];
        while *offsets.last().unwrap() + 700 < order.len() {
            offsets.push(offsets.last().unwrap() + 137 + offsets.len() * 13 % 500);
        }
        offsets.push(order.len());
        let groups = RowGroups::from_raw_parts(order, offsets);
        for stat in STATS {
            for weights in [
                None,
                Some((&weights[..], WeightKind::Analytic)),
                Some((&weights[..], WeightKind::Frequency)),
            ] {
                let bits = |cells: Cells<'_>, threads: usize| -> Vec<u64> {
                    let numbers =
                        GroupStat::new(stat, cells, weights, &sample).of_groups(&groups, threads);
                    let bits = numbers.iter().map(|n| match n {
                        StataNum::Finite(x) => x.to_bits(),
                        StataNum::Missing(tag) => !(tag.index() as u64),
                    });
                    bits.collect()
                };
                let plain = bits(Cells::Numbers(&numbers), 1);
                assert!(plain.iter().any(|&b| b < !30), "{stat:?} is always missing");
                assert_eq!(plain, bits(Cells::Column(&column), 1), "{stat:?}");
                assert_eq!(plain, bits(Cells::Numbers(&numbers), 4), "{stat:?}");
                assert_eq!(plain, bits(Cells::Column(&column), 3), "{stat:?}");
            }
        }
    }

    #[test]
    fn different_values() {
        let dot = StataNum::Missing(StataMissing::Dot);
        let numbers = [
            StataNum::Finite(0.0),
            StataNum::Finite(-0.0),
            StataNum::Finite(-1.5),
            dot,
            StataNum::Missing(StataMissing::Z),
            StataNum::Finite(-1.5),
            dot,
        ];
        assert_eq!(different(numbers.into_iter()), 4);
        assert_eq!(different(std::iter::empty()), 0);
    }

    #[test]
    fn sums_start_as_those_of_an_iterator() {
        let none = Totals::of(std::iter::empty());
        let sum: f64 = std::iter::empty::<f64>().sum();
        assert_eq!(none.weight.to_bits(), sum.to_bits());
        assert_eq!(none.product.to_bits(), sum.to_bits());
        assert_eq!(none.mean(), None);
    }

    #[test]
    fn rows_of_groups() {
        let groups = RowGroups::from_raw_parts(vec![1, 4, 0], vec![0, 2, 3]);
        let column = column_of_groups(StataStorageType::Byte, 5, &groups, |i| {
            StataNum::Finite(i as f64 + 7.0)
        });
        let cells: Vec<Option<f64>> = (0..5)
            .map(|row| column.get_num(row).and_then(StataNum::finite))
            .collect();
        assert_eq!(cells, [Some(8.0), Some(7.0), None, None, Some(7.0)]);
    }
}
