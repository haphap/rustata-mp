//! Per-column dataset summaries ([`ColumnSummary`]) for data-browser headers.
//!
//! [`StataSession::column_summaries`](super::StataSession::column_summaries) builds them in one
//! columnar scan and caches them keyed on the session's `dataset_revision`: they are rebuilt only
//! when the dataset (values, structure, or variable metadata) changed since the last build, and
//! [`StataSession::histogram_build_count`](super::StataSession::histogram_build_count) counts the
//! rebuilds so callers can prove that repeated reads trigger no rescan. A rebuild scans only the
//! variables whose cells changed (see `SummaryCache`).

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::dataset::{
    ColumnData, FxBuildHasher, PackedNum, StataDataset, StataVariable, StrLValue,
};
use crate::session::StataMissing;

/// Number of equal-width bins of a numeric column histogram (fewer for a constant column).
pub const HISTOGRAM_BINS: usize = 20;
/// Number of most frequent values reported for a string column.
pub const TOP_VALUES: usize = 5;
/// Distinct string values tracked per column before new values stop being counted.
const MAX_TRACKED_DISTINCT: usize = 10_000;
/// Below this many cells the scan runs on the calling thread.
#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_CELL_THRESHOLD: usize = 200_000;

/// Fixed-bin histogram of a numeric column's non-missing values over `[min, max]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnHistogram {
    /// Lower edge of the first bin (the column minimum).
    pub min: f64,
    /// Upper edge of the last bin (the column maximum).
    pub max: f64,
    /// Width of each bin (`0` for a constant column, which has one bin).
    pub bin_width: f64,
    /// Non-missing values per bin; the last bin is closed on the right.
    pub counts: Vec<u64>,
}

/// One frequent value of a string column.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValueCount {
    pub value: String,
    pub count: u64,
}

/// Count of one Stata numeric missing tag (`.` or `.a`..`.z`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MissingTagCount {
    pub tag: String,
    pub count: u64,
}

/// Summary of one dataset variable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnSummary {
    /// 0-based variable position.
    pub index: usize,
    pub name: String,
    /// Stata storage type (`byte`, `int`, `long`, `float`, `double`, `str#`, `strL`).
    pub storage_type: String,
    pub is_numeric: bool,
    /// Display format (`%9.0g`, ...).
    pub format: String,
    /// Variable label.
    pub label: Option<String>,
    /// Attached value-label set.
    pub value_label: Option<String>,
    /// Observations scanned (`_N`).
    pub n_obs: u64,
    /// Non-missing observations (a non-empty string for string columns).
    pub non_missing_count: u64,
    /// System-missing (`.`) observations, or empty strings for string columns.
    pub missing_count: u64,
    /// Extended-missing (`.a`-`.z`) observations (always `0` for string columns).
    pub extended_missing_count: u64,
    /// Observed numeric missing tags in Stata order (`.` then `.a`-`.z`); empty for strings.
    #[serde(default)]
    pub missing_tags: Vec<MissingTagCount>,
    /// Minimum non-missing value (numeric columns).
    pub min: Option<f64>,
    /// Maximum non-missing value (numeric columns).
    pub max: Option<f64>,
    /// Mean of the non-missing values (numeric columns).
    pub mean: Option<f64>,
    /// Sample standard deviation of the non-missing values (`n - 1` divisor, as `summarize`).
    pub sd: Option<f64>,
    /// Histogram of the non-missing values (numeric columns with at least one).
    pub histogram: Option<ColumnHistogram>,
    /// Most frequent non-empty values, by descending count then value (string columns).
    pub top_values: Vec<ValueCount>,
}

impl ColumnSummary {
    /// Everything that can change without a change of the variable's cells.
    fn set_metadata(&mut self, index: usize, var: &StataVariable) {
        self.index = index;
        self.name.clone_from(&var.name);
        self.format.clone_from(&var.display_format);
        self.label = var.label.clone().filter(|l| !l.is_empty());
        self.value_label.clone_from(&var.value_label_name);
    }
}

/// The summaries of one dataset state, each with the cells token it was scanned at.
#[derive(Debug, Clone)]
pub(super) struct SummaryCache {
    pub(super) revision: u64,
    pub(super) summaries: Vec<ColumnSummary>,
    cells: Vec<u64>,
    /// See [`StataSession::named_column_summaries`](super::StataSession::named_column_summaries).
    pub(super) name: Option<String>,
}

impl SummaryCache {
    /// Summaries of `dataset`, taking from `old` those of variables whose cells did not change.
    pub(super) fn build(
        old: Option<Self>,
        revision: u64,
        dataset: &StataDataset,
        threads: usize,
    ) -> Self {
        let mut known: HashMap<u64, ColumnSummary> = old
            .map(|old| old.cells.into_iter().zip(old.summaries).collect())
            .unwrap_or_default();
        let variables = dataset.variables();
        let cells: Vec<u64> = variables.iter().map(StataVariable::cells_epoch).collect();
        let mut summaries: Vec<Option<ColumnSummary>> = cells
            .iter()
            .enumerate()
            .map(|(index, token)| {
                let mut summary = known.remove(token)?;
                summary.set_metadata(index, &variables[index]);
                Some(summary)
            })
            .collect();
        let changed: Vec<usize> = (0..summaries.len())
            .filter(|&index| summaries[index].is_none())
            .collect();
        for summary in summarize_columns(dataset, &changed, threads) {
            let index = summary.index;
            summaries[index] = Some(summary);
        }
        Self {
            revision,
            summaries: summaries.into_iter().flatten().collect(),
            cells,
            name: None,
        }
    }
}

/// Summaries of every variable of `dataset`, scanning columns in parallel using available CPUs
/// when large.
#[must_use]
pub fn summarize_dataset(dataset: &StataDataset) -> Vec<ColumnSummary> {
    summarize_dataset_with_threads(dataset, crate::parallel::host_processors_max())
}

/// Summaries of every variable of `dataset` using at most `threads` worker threads.
///
/// Honors `threads == 1` strictly (running on the calling thread with zero pool usage) and
/// parallelizes both across columns (when many columns exist) and within individual 262k+ row
/// numeric columns (using fixed-chunk deterministic reductions).
#[must_use]
pub fn summarize_dataset_with_threads(
    dataset: &StataDataset,
    threads: usize,
) -> Vec<ColumnSummary> {
    let all: Vec<usize> = (0..dataset.variables().len()).collect();
    summarize_columns(dataset, &all, threads)
}

/// Summaries of the variables at positions `columns`, in that order.
fn summarize_columns(
    dataset: &StataDataset,
    columns: &[usize],
    threads: usize,
) -> Vec<ColumnSummary> {
    let variables = dataset.variables();
    #[cfg(target_arch = "wasm32")]
    {
        let _ = threads;
        return columns
            .iter()
            .map(|&index| summarize_variable_with_threads(index, &variables[index], 1))
            .collect();
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;

        let threads = threads.max(1);
        // The numbers are strictly identical for every processor count, and without a pool: how a
        // column is added up depends only on its length. A tall numeric column
        // (`PARALLEL_SUMMARY_ROW_THRESHOLD`) goes through the same fixed chunks (`CHUNK_SIZE`) of a
        // Neumaier-compensated scan, whether several workers share them or one takes them all.
        let summarize =
            |&index: &usize| summarize_variable_with_threads(index, &variables[index], threads);
        let cells = dataset.n_obs().saturating_mul(columns.len());
        if threads >= 2
            && columns.len() >= 2
            && crate::parallel::is_worth_threads(cells, PARALLEL_CELL_THRESHOLD)
            && let Some(out) = crate::parallel::try_run_in_pool(threads, || {
                // Tall columns share their chunks with the same workers. A string column has none,
                // so it takes one worker, beside the other columns.
                columns.par_iter().map(summarize).collect()
            })
        {
            return out;
        }
        columns.iter().map(summarize).collect()
    }
}

/// Summary of one variable.
#[must_use]
pub fn summarize_variable(index: usize, var: &StataVariable) -> ColumnSummary {
    summarize_variable_with_threads(index, var, 1)
}

#[must_use]
fn summarize_variable_with_threads(
    index: usize,
    var: &StataVariable,
    threads: usize,
) -> ColumnSummary {
    let mut summary = ColumnSummary {
        index,
        name: String::new(),
        storage_type: var.storage_type().to_string(),
        is_numeric: var.storage_type().is_numeric(),
        format: String::new(),
        label: None,
        value_label: None,
        n_obs: var.len() as u64,
        non_missing_count: 0,
        missing_count: 0,
        extended_missing_count: 0,
        missing_tags: Vec::new(),
        min: None,
        max: None,
        mean: None,
        sd: None,
        histogram: None,
        top_values: Vec::new(),
    };
    summary.set_metadata(index, var);
    let numeric = match var.data() {
        ColumnData::Byte(v) => Some(numeric_stats_with_threads(v, threads)),
        ColumnData::Int(v) => Some(numeric_stats_with_threads(v, threads)),
        ColumnData::Long(v) => Some(numeric_stats_with_threads(v, threads)),
        ColumnData::Float(v) => Some(numeric_stats_with_threads(v, threads)),
        ColumnData::Double(v) => Some(numeric_stats_with_threads(v, threads)),
        ColumnData::Str(col) => {
            string_stats(&mut summary, col.iter());
            None
        }
        ColumnData::StrL(values) => {
            string_stats(
                &mut summary,
                values.iter().map(|v| match v {
                    StrLValue::Text(s) => s.as_bytes(),
                    StrLValue::Binary(b) => b.as_slice(),
                }),
            );
            None
        }
    };
    if let Some(stats) = numeric {
        summary.non_missing_count = stats.count;
        summary.missing_count = stats.sysmiss;
        summary.extended_missing_count = stats.extmiss;
        summary.missing_tags = stats.missing_tags;
        if stats.count > 0 {
            summary.min = Some(stats.min);
            summary.max = Some(stats.max);
            summary.mean = Some(stats.mean);
            summary.sd = (stats.count > 1).then(|| (stats.ssd / (stats.count - 1) as f64).sqrt());
            summary.histogram = Some(ColumnHistogram {
                min: stats.min,
                max: stats.max,
                bin_width: stats.bin_width,
                counts: stats.bins,
            });
        }
    }
    summary
}

struct NumericStats {
    count: u64,
    sysmiss: u64,
    extmiss: u64,
    missing_tags: Vec<MissingTagCount>,
    min: f64,
    max: f64,
    mean: f64,
    /// Sum of squared deviations from the mean.
    ssd: f64,
    bin_width: f64,
    bins: Vec<u64>,
}

/// Two tight passes over the typed column: (count, missing tags, min, max, sum), then (squared
/// deviations, histogram bins). Columns at or above `PARALLEL_SUMMARY_ROW_THRESHOLD` always use
/// the deterministic fixed-chunk (`CHUNK_SIZE`) Neumaier-compensated scan regardless of thread
/// count or pool availability so `threads == 1`, `threads > 1`, and pool fallback are bit-identical.
fn numeric_stats_with_threads<P: PackedNum>(values: &[P], threads: usize) -> NumericStats {
    if values.len() >= crate::parallel::PARALLEL_SUMMARY_ROW_THRESHOLD {
        return numeric_stats_chunked(values, threads);
    }
    let _ = threads;
    numeric_stats(values)
}

struct ChunkPass1 {
    count: u64,
    sysmiss: u64,
    extmiss: u64,
    missing_by_tag: [u64; 27],
    min: f64,
    max: f64,
    sum: f64,
    comp: f64,
}

/// Add `x` to the compensated sum `sum + comp`.
#[inline]
fn neumaier_add(sum: &mut f64, comp: &mut f64, x: f64) {
    let t = *sum + x;
    if sum.abs() >= x.abs() {
        *comp += (*sum - t) + x;
    } else {
        *comp += (x - t) + *sum;
    }
    *sum = t;
}

/// Several sums at once, each as [`compensated_sum`] gives it. They do not wait for each other, so
/// three take about as long as one.
pub(crate) fn compensated_sums<const N: usize>(
    values: impl IntoIterator<Item = [f64; N]>,
) -> [f64; N] {
    let (mut sums, mut comps) = ([0.0; N], [0.0; N]);
    for terms in values {
        for ((sum, comp), x) in sums.iter_mut().zip(&mut comps).zip(terms) {
            neumaier_add(sum, comp, x);
        }
    }
    std::array::from_fn(|k| sums[k] + comps[k])
}

/// The sum of `values`, rounded once.
pub(crate) fn compensated_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let (mut sum, mut comp) = (0.0, 0.0);
    for x in values {
        neumaier_add(&mut sum, &mut comp, x);
    }
    sum + comp
}

fn scan_chunk_pass1<P: PackedNum>(chunk: &[P]) -> ChunkPass1 {
    let (mut count, mut sysmiss, mut extmiss) = (0u64, 0u64, 0u64);
    let mut missing_by_tag = [0u64; 27];
    let (mut min, mut max, mut sum, mut comp) = (f64::INFINITY, f64::NEG_INFINITY, 0.0f64, 0.0f64);
    for &cell in chunk {
        if let Some(v) = cell.finite_f64() {
            count += 1;
            neumaier_add(&mut sum, &mut comp, v);
            if v < min {
                min = v;
            }
            if v > max {
                max = v;
            }
        } else if let Some(tag) = cell.missing_tag() {
            missing_by_tag[tag.index()] += 1;
            if matches!(tag, StataMissing::Dot) {
                sysmiss += 1;
            } else {
                extmiss += 1;
            }
        }
    }
    ChunkPass1 {
        count,
        sysmiss,
        extmiss,
        missing_by_tag,
        min,
        max,
        sum,
        comp,
    }
}

fn scan_chunk_pass2<P: PackedNum>(
    chunk: &[P],
    mean: f64,
    min: f64,
    scale: f64,
    n_bins: usize,
    last: usize,
) -> (f64, f64, Vec<u64>) {
    let mut local_bins = vec![0u64; n_bins];
    let (mut local_ssd, mut local_comp) = (0.0f64, 0.0f64);
    for &cell in chunk {
        if let Some(v) = cell.finite_f64() {
            let d = v - mean;
            neumaier_add(&mut local_ssd, &mut local_comp, d * d);
            let slot = (((v - min) * scale) as usize).min(last);
            local_bins[slot] += 1;
        }
    }
    (local_ssd, local_comp, local_bins)
}

fn numeric_stats_chunked<P: PackedNum>(values: &[P], threads: usize) -> NumericStats {
    let chunk_size = crate::parallel::CHUNK_SIZE;
    #[cfg(not(target_arch = "wasm32"))]
    let pass1: Vec<ChunkPass1> = if threads > 1 {
        use rayon::prelude::*;
        crate::parallel::try_run_in_pool(threads, || {
            values
                .par_chunks(chunk_size)
                .map(scan_chunk_pass1)
                .collect()
        })
        .unwrap_or_else(|| values.chunks(chunk_size).map(scan_chunk_pass1).collect())
    } else {
        values.chunks(chunk_size).map(scan_chunk_pass1).collect()
    };
    #[cfg(target_arch = "wasm32")]
    let pass1: Vec<ChunkPass1> = {
        let _ = threads;
        values.chunks(chunk_size).map(scan_chunk_pass1).collect()
    };

    let (mut count, mut sysmiss, mut extmiss) = (0u64, 0u64, 0u64);
    let mut missing_by_tag = [0u64; 27];
    let (mut min, mut max, mut sum, mut comp) = (f64::INFINITY, f64::NEG_INFINITY, 0.0f64, 0.0f64);
    for p in pass1 {
        count += p.count;
        sysmiss += p.sysmiss;
        extmiss += p.extmiss;
        for (dst, src) in missing_by_tag.iter_mut().zip(p.missing_by_tag.iter()) {
            *dst += *src;
        }
        if p.count > 0 {
            if p.min < min {
                min = p.min;
            }
            if p.max > max {
                max = p.max;
            }
            neumaier_add(&mut sum, &mut comp, p.sum);
            neumaier_add(&mut sum, &mut comp, p.comp);
        }
    }
    let total_sum = sum + comp;

    let missing_tags: Vec<MissingTagCount> = StataMissing::ALL
        .iter()
        .enumerate()
        .filter_map(|(idx, tag)| {
            let tag_count = missing_by_tag[idx];
            (tag_count > 0).then(|| MissingTagCount {
                tag: tag.as_str().to_string(),
                count: tag_count,
            })
        })
        .collect();
    if count == 0 {
        return NumericStats {
            count,
            sysmiss,
            extmiss,
            missing_tags,
            min: 0.0,
            max: 0.0,
            mean: 0.0,
            ssd: 0.0,
            bin_width: 0.0,
            bins: Vec::new(),
        };
    }

    let mean = total_sum / count as f64;
    let constant = max <= min;
    let n_bins = if constant { 1 } else { HISTOGRAM_BINS };
    let bin_width = if constant {
        0.0
    } else {
        (max - min) / n_bins as f64
    };
    let scale = if constant { 0.0 } else { 1.0 / bin_width };
    let last = n_bins - 1;

    #[cfg(not(target_arch = "wasm32"))]
    let pass2: Vec<(f64, f64, Vec<u64>)> = if threads > 1 {
        use rayon::prelude::*;
        crate::parallel::try_run_in_pool(threads, || {
            values
                .par_chunks(chunk_size)
                .map(|chunk| scan_chunk_pass2(chunk, mean, min, scale, n_bins, last))
                .collect()
        })
        .unwrap_or_else(|| {
            values
                .chunks(chunk_size)
                .map(|chunk| scan_chunk_pass2(chunk, mean, min, scale, n_bins, last))
                .collect()
        })
    } else {
        values
            .chunks(chunk_size)
            .map(|chunk| scan_chunk_pass2(chunk, mean, min, scale, n_bins, last))
            .collect()
    };
    #[cfg(target_arch = "wasm32")]
    let pass2: Vec<(f64, f64, Vec<u64>)> = values
        .chunks(chunk_size)
        .map(|chunk| scan_chunk_pass2(chunk, mean, min, scale, n_bins, last))
        .collect();

    let mut bins = vec![0u64; n_bins];
    let (mut ssd, mut ssd_comp) = (0.0f64, 0.0f64);
    for (local_ssd, local_comp, local_bins) in pass2 {
        neumaier_add(&mut ssd, &mut ssd_comp, local_ssd);
        neumaier_add(&mut ssd, &mut ssd_comp, local_comp);
        for (dst, src) in bins.iter_mut().zip(local_bins.iter()) {
            *dst += *src;
        }
    }
    NumericStats {
        count,
        sysmiss,
        extmiss,
        missing_tags,
        min,
        max,
        mean,
        ssd: ssd + ssd_comp,
        bin_width,
        bins,
    }
}

fn numeric_stats<P: PackedNum>(values: &[P]) -> NumericStats {
    let (mut count, mut sysmiss, mut extmiss) = (0u64, 0u64, 0u64);
    let mut missing_by_tag = [0u64; 27];
    let (mut min, mut max, mut sum) = (f64::INFINITY, f64::NEG_INFINITY, 0.0f64);
    for &cell in values {
        if let Some(v) = cell.finite_f64() {
            count += 1;
            sum += v;
            if v < min {
                min = v;
            }
            if v > max {
                max = v;
            }
        } else if let Some(tag) = cell.missing_tag() {
            missing_by_tag[tag.index()] += 1;
            if matches!(tag, StataMissing::Dot) {
                sysmiss += 1;
            } else {
                extmiss += 1;
            }
        }
    }
    let missing_tags: Vec<MissingTagCount> = StataMissing::ALL
        .iter()
        .enumerate()
        .filter_map(|(idx, tag)| {
            let tag_count = missing_by_tag[idx];
            (tag_count > 0).then(|| MissingTagCount {
                tag: tag.as_str().to_string(),
                count: tag_count,
            })
        })
        .collect();
    if count == 0 {
        return NumericStats {
            count,
            sysmiss,
            extmiss,
            missing_tags,
            min: 0.0,
            max: 0.0,
            mean: 0.0,
            ssd: 0.0,
            bin_width: 0.0,
            bins: Vec::new(),
        };
    }
    let mean = sum / count as f64;
    let constant = max <= min;
    let n_bins = if constant { 1 } else { HISTOGRAM_BINS };
    let bin_width = if constant {
        0.0
    } else {
        (max - min) / n_bins as f64
    };
    let scale = if constant { 0.0 } else { 1.0 / bin_width };
    let last = n_bins - 1;
    let mut bins = vec![0u64; n_bins];
    let mut ssd = 0.0f64;
    for &cell in values {
        if let Some(v) = cell.finite_f64() {
            let d = v - mean;
            ssd += d * d;
            // `as usize` saturates (negative -> 0); the maximum lands in the last bin.
            let slot = (((v - min) * scale) as usize).min(last);
            bins[slot] += 1;
        }
    }
    NumericStats {
        count,
        sysmiss,
        extmiss,
        missing_tags,
        min,
        max,
        mean,
        ssd,
        bin_width,
        bins,
    }
}

fn string_stats<'a>(summary: &mut ColumnSummary, values: impl Iterator<Item = &'a [u8]>) {
    let mut counts: HashMap<&'a [u8], u64, FxBuildHasher> = HashMap::default();
    for bytes in values {
        if bytes.is_empty() {
            summary.missing_count += 1;
            continue;
        }
        summary.non_missing_count += 1;
        if let Some(slot) = counts.get_mut(bytes) {
            *slot += 1;
        } else if counts.len() < MAX_TRACKED_DISTINCT {
            counts.insert(bytes, 1);
        }
    }
    let mut ranked: Vec<(&[u8], u64)> = counts.into_iter().collect();
    ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    summary.top_values = ranked
        .into_iter()
        .take(TOP_VALUES)
        .map(|(bytes, count)| ValueCount {
            value: crate::byte_text::bytes_to_text(bytes).into_owned(),
            count,
        })
        .collect();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{
        ColumnData, FixedStrColumn, PackedByte, PackedCol, PackedDouble, PackedInt,
    };
    use crate::parallel::PARALLEL_SUMMARY_ROW_THRESHOLD;

    /// The most frequent values, counted in the plainest way: of the first
    /// [`MAX_TRACKED_DISTINCT`] different ones.
    fn plain_top_values(texts: &[String]) -> Vec<ValueCount> {
        let mut counts = std::collections::BTreeMap::new();
        for text in texts.iter().filter(|text| !text.is_empty()) {
            if counts.contains_key(text) || counts.len() < MAX_TRACKED_DISTINCT {
                *counts.entry(text).or_insert(0) += 1;
            }
        }
        let mut ranked: Vec<_> = counts.into_iter().collect();
        ranked.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
        let top = ranked.into_iter().take(TOP_VALUES);
        top.map(|(value, count)| ValueCount {
            value: value.clone(),
            count,
        })
        .collect()
    }

    #[test]
    fn sums_side_by_side_are_the_single_sums() {
        let values: Vec<f64> = (0..1000)
            .map(|k: i32| f64::from(k * 7919 % 1000 - 499) * 10_f64.powi(k % 23 - 11))
            .collect();
        let three = compensated_sums(values.iter().map(|&x| [x, x * x, 1.0]));
        let one = |f: fn(f64) -> f64| compensated_sum(values.iter().map(|&x| f(x)));
        assert_eq!(three, [one(|x| x), one(|x| x * x), 1000.0]);
        assert_eq!(compensated_sums(std::iter::empty::<[f64; 2]>()), [0.0; 2]);
    }

    /// Text columns beside numeric ones, on both sides of the number of rows from which numeric
    /// columns are read in chunks, and with more different values than are tracked.
    #[test]
    fn columns_are_the_same_for_every_number_of_threads() {
        for rows in [
            0,
            1,
            50_000,
            PARALLEL_SUMMARY_ROW_THRESHOLD - 1,
            PARALLEL_SUMMARY_ROW_THRESHOLD,
        ] {
            let mut data = StataDataset::with_obs(rows);
            let mut texts = Vec::new();
            for distinct in [1, 7, 9_999, 10_000, 10_001, 200_000] {
                let column: Vec<String> = (0..rows)
                    .map(|row| match row * 7_919 % distinct {
                        3 => String::new(),
                        value => format!("é{value}"),
                    })
                    .collect();
                let cells =
                    FixedStrColumn::from_bytes_iter(12, column.iter().map(String::as_bytes));
                let var = StataVariable::new(format!("s{distinct}"), ColumnData::Str(cells));
                data.add_variable(var).unwrap();
                texts.push(column);
                let numbers: PackedCol<PackedDouble> = (0..rows)
                    .map(|row| PackedDouble::finite((row * 31 % distinct) as f64 / 7.0))
                    .collect();
                let var = StataVariable::new(format!("x{distinct}"), ColumnData::Double(numbers));
                data.add_variable(var).unwrap();
            }
            let one = summarize_dataset_with_threads(&data, 1);
            for (column, summary) in texts.iter().zip(one.iter().step_by(2)) {
                let empty = column.iter().filter(|text| text.is_empty()).count() as u64;
                assert_eq!(summary.missing_count, empty);
                assert_eq!(summary.non_missing_count, rows as u64 - empty);
                assert_eq!(summary.top_values, plain_top_values(column));
            }
            for threads in [2, 4, 9] {
                let several = summarize_dataset_with_threads(&data, threads);
                assert_eq!(one, several, "{rows} rows, {threads} threads");
            }
        }
    }

    #[test]
    fn numeric_summary_counts_missing_tags_and_bins_every_value() {
        let values = PackedCol::from(vec![
            PackedDouble::finite(1.0),
            PackedDouble::finite(2.0),
            PackedDouble::finite(3.0),
            PackedDouble::finite(5.0),
            PackedDouble::MISSING_DOT,
            PackedDouble::missing(StataMissing::A),
            PackedDouble::missing(StataMissing::Z),
        ]);
        let var = StataVariable::new("x", ColumnData::Double(values));
        let s = summarize_variable(0, &var);
        assert_eq!(s.storage_type, "double");
        assert_eq!(
            (
                s.non_missing_count,
                s.missing_count,
                s.extended_missing_count
            ),
            (4, 1, 2)
        );
        assert_eq!(
            s.missing_tags,
            vec![
                MissingTagCount {
                    tag: ".".to_string(),
                    count: 1
                },
                MissingTagCount {
                    tag: ".a".to_string(),
                    count: 1
                },
                MissingTagCount {
                    tag: ".z".to_string(),
                    count: 1
                },
            ]
        );
        assert_eq!(
            s.missing_tags.iter().map(|t| t.count).sum::<u64>(),
            s.missing_count + s.extended_missing_count
        );
        assert_eq!((s.min, s.max, s.mean), (Some(1.0), Some(5.0), Some(2.75)));
        let sd = s.sd.unwrap();
        assert!((sd - (8.75f64 / 3.0).sqrt()).abs() < 1e-12);
        let h = s.histogram.unwrap();
        assert_eq!(h.counts.len(), HISTOGRAM_BINS);
        assert_eq!(h.counts.iter().sum::<u64>(), 4);
        assert_eq!(h.counts[0], 1);
        assert_eq!(
            h.counts[HISTOGRAM_BINS - 1],
            1,
            "the maximum is in the last bin"
        );
        assert!((h.bin_width - 0.2).abs() < 1e-12);
    }

    #[test]
    fn constant_and_empty_columns_and_strings() {
        let constant = StataVariable::new(
            "c",
            ColumnData::Byte(vec![PackedByte::finite(4), PackedByte::finite(4)].into()),
        );
        let s = summarize_variable(1, &constant);
        let h = s.histogram.unwrap();
        assert_eq!((h.counts, h.bin_width), (vec![2], 0.0));
        assert_eq!(s.sd, Some(0.0));

        let empty = StataVariable::new(
            "e",
            ColumnData::Int(
                vec![
                    PackedInt::missing(StataMissing::B),
                    PackedInt::MISSING_DOT,
                    PackedInt::missing(StataMissing::A),
                    PackedInt::missing(StataMissing::B),
                ]
                .into(),
            ),
        );
        let s = summarize_variable(2, &empty);
        assert!(s.histogram.is_none() && s.min.is_none() && s.sd.is_none());
        assert_eq!(
            s.missing_tags,
            vec![
                MissingTagCount {
                    tag: ".".to_string(),
                    count: 1
                },
                MissingTagCount {
                    tag: ".a".to_string(),
                    count: 1
                },
                MissingTagCount {
                    tag: ".b".to_string(),
                    count: 2
                },
            ]
        );

        let strings = StataVariable::new(
            "s",
            ColumnData::fixed_strings(3, ["b", "a", "b", "", "c", "a", "b"]),
        );
        let s = summarize_variable(3, &strings);
        assert!(!s.is_numeric);
        assert_eq!((s.non_missing_count, s.missing_count), (6, 1));
        assert!(s.missing_tags.is_empty());
        let top: Vec<(&str, u64)> = s
            .top_values
            .iter()
            .map(|v| (v.value.as_str(), v.count))
            .collect();
        assert_eq!(top, vec![("b", 3), ("a", 2), ("c", 1)]);
    }

    #[test]
    fn parallel_and_serial_scans_agree() {
        let mut ds = StataDataset::with_obs(50_000);
        for k in 0..6 {
            let col: PackedCol<PackedDouble> = (0..50_000)
                .map(|i| {
                    if i % 97 == 0 {
                        PackedDouble::missing(StataMissing::B)
                    } else {
                        PackedDouble::finite(((i * (k + 3)) % 1_000) as f64 / 7.0)
                    }
                })
                .collect();
            ds.add_variable(StataVariable::new(format!("v{k}"), ColumnData::Double(col)))
                .unwrap();
        }
        let parallel = summarize_dataset(&ds);
        let serial: Vec<ColumnSummary> = ds
            .variables()
            .iter()
            .enumerate()
            .map(|(i, v)| summarize_variable(i, v))
            .collect();
        assert_eq!(parallel, serial);
        assert_eq!(parallel[5].index, 5);
    }

    /// The variables that the next call scans after `command`: the others keep a mark.
    fn scanned_after(command: &str) -> Vec<String> {
        const MARK: u64 = u64::MAX;
        let mut session = crate::session::StataSession::new(std::path::Path::new("."));
        session
            .run_script("set obs 9\ngen x = _n\ngen y = mod(_n, 2)\ngen s = \"a\"")
            .unwrap();
        session.column_summaries();
        for summary in &mut session.column_summary_cache.as_mut().unwrap().summaries {
            summary.n_obs = MARK;
        }
        session.run_script(command).unwrap();
        session
            .column_summaries()
            .iter()
            .filter(|summary| summary.n_obs != MARK)
            .map(|summary| summary.name.clone())
            .collect()
    }

    #[test]
    fn only_variables_with_changed_cells_are_scanned() {
        for command in [
            "display 1",
            "label variable x \"a label\"\nformat x %12.4f",
            "label define l 1 \"one\"\nlabel values y l",
            "label data \"d\"\nnote: n\nchar x[a] 1",
            "quietly regress y x",
            "rename x z\ndrop y",
            "sort x",
            "drop if 0",
            "preserve\ndrop in 1\nrestore",
            "frame create other\nframe change other\nframe change default",
        ] {
            assert_eq!(scanned_after(command), [""; 0], "{command}");
        }
        for (command, scanned) in [
            ("replace x = 0 in 1", &["x"][..]),
            ("gen w = 1\ndrop s", &["w"]),
            ("mata: st_store(2, 1, 5)", &["x"]),
            ("sort y", &["x", "y", "s"]),
            ("drop in 1", &["x", "y", "s"]),
            ("set obs 10", &["x", "y", "s"]),
        ] {
            assert_eq!(scanned_after(command), scanned, "{command}");
        }
    }
}
