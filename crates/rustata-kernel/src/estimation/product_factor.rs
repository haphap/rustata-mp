//! The triangular factor `R` of `R'R = X'WX` from the cross products, as exact as a regression needs.
//!
//! Cross products are several times faster than a QR, but plain sums over many rows round so much that
//! the condition of the design, which they square, soon shows in the results.
//!
//! A column that is zero on most rows is a list of its rows here. A design with 500 dummies then costs
//! about as much as one with the few of them that a row has, and that leaves time to compute all products
//! of such a design in double-double, twice the digits of a number. Without lists only the sums of 16
//! products are collected in double-double. The factorization always works in double-double.
//!
//! [`exact_factor`] gives up where rounding could still show, and the caller takes the QR.
//!
//! The loops need the fused instructions of the processor. In the browser, which has none, [`fused`]
//! gives the same bits with other instructions.

use std::borrow::Cow;
use std::ops::Range;

use faer::traits::pulp::bytemuck::{cast_slice, cast_slice_mut};
use faer::traits::pulp::{Arch, Simd, WithSimd};
use faer::{Mat, MatMut, MatRef};
use rustata_mata::dense;
use rustata_mata::fused::{self, ROWS};

use crate::estimation::design_column::DesignColumn;
use crate::estimation::gram::{
    add_scaled, clear_upper_avx_state, invert_upper_triangular_row_major,
};
use crate::parallel::{CHUNK_SIZE, for_each_task};
use crate::session::{CancelToken, SessionError};

mod blocks;
mod information;

pub(super) use blocks::MIN_LISTED;
#[cfg(test)]
pub(crate) use information::SECOND_RUNS;
pub(crate) use information::{
    Decisions, Drift, SparseInverse, all_cells, doubt, has_used_blocks, is_in_doubt,
    note_variance_rounding, reject_blocks, settle, settled, small_model, variance_rounding,
};

use blocks::BlockFactor;

/// Every sum of a block goes over eight lanes, whatever the processor has, so that all give the same
/// bits.
const LANES: usize = 8;
/// Columns whose sums stay in the cache together.
const PANEL: usize = 48;
/// Blocks that a pair of panels takes at once, if there is more than one panel.
const DEPTH: usize = 8;

/// A column with a value in at most one of so many rows is kept as a list of them.
const FEW: usize = 10;
/// Rows whose lists are sorted by row at once.
const STRIPE: usize = 8_192;

const MIN_ROWS: usize = 256;

/// How exact the products are, and what that allows.
struct Precision {
    /// How far a product of two columns can be off, as a part of the product of their lengths.
    error: f64,
    /// The largest growth of an error of the products (see [`growth`]).
    max_growth: f64,
    /// A regressor that leaves less than this part of its square is omitted or a case for the QR.
    least_left: f64,
}

/// 16 products after each other, the lanes, the weight and the difference to the pivot in both columns.
/// The growth times the machine precision is the 5.5e-13 that `gram::GRAM_MAX_COND` allows for products
/// that are added up plainly.
const PLAIN: Precision = Precision {
    error: 12.0 * f64::EPSILON,
    max_growth: 2_500.0,
    least_left: 4e-4,
};

/// With plain sums, a column is a combination of those before it if they leave less than this part of
/// its square.
const NOTHING_LEFT: f64 = 1e-14;

/// All of it in double-double. What is left of a regressor is known far beyond any limit, and the results
/// are as exact as the factor, rounded to a number, makes them. The error is a few hundred units of the
/// last place of a double-double: the errors of the rows have no direction in common.
const DOUBLE: Precision = Precision {
    error: 1e-29,
    max_growth: 1e12,
    least_left: 2e-12,
};

/// With this `limit` of [`exact_factor`] only a regressor that is a combination of others, up to
/// rounding, may be left out. The caller chooses from the [`ExactFactor::triangle`] which one it is.
pub(crate) const ONLY_COMBINATIONS: f64 = 1e-26;

pub(crate) struct ExactFactor {
    /// The regressors that are not combinations of those before them.
    pub(crate) kept: Vec<usize>,
    form: Form,
    /// The means are `pivots + shifted_means`; both are zero without a constant.
    pub(crate) pivots: Vec<f64>,
    pub(crate) shifted_means: Vec<f64>,
    /// The diagonal of `R'R`.
    pub(crate) squares: Vec<f64>,
    /// The sum of the weights; zero without a constant.
    pub(crate) weight: f64,
    /// The largest growth that the products allow.
    max_growth: f64,
}

enum Form {
    Triangle {
        /// Upper triangular, `p x p`. The row of a column that is a combination of others is zero.
        r: Mat<f64>,
        /// The inverse of the factor of the regressors that are kept, row by row.
        inverse: Vec<f64>,
    },
    Blocks(BlockFactor),
}

impl ExactFactor {
    /// The factor, if it was computed in the order of the columns.
    pub(crate) fn triangle(&self) -> Option<&Mat<f64>> {
        match &self.form {
            Form::Triangle { r, .. } => Some(r),
            Form::Blocks(_) => None,
        }
    }

    /// At least so much of its square do the regressors before it leave of each one that is kept.
    pub(crate) fn left(&self) -> Vec<f64> {
        match &self.form {
            Form::Triangle { r, .. } => {
                let left = |&j: &usize| r[(j, j)] * r[(j, j)];
                self.kept.iter().map(left).collect()
            }
            Form::Blocks(blocks) => blocks.left.clone(),
        }
    }

    /// Zeros without a constant.
    pub(crate) fn means(&self) -> Vec<f64> {
        let parts = self.pivots.iter().zip(&self.shifted_means);
        parts.map(|(pivot, shifted)| pivot + shifted).collect()
    }

    /// Whether the products are double-double.
    pub(crate) fn is_double(&self) -> bool {
        self.max_growth > PLAIN.max_growth
    }

    /// Whether the products are exact enough for other `kept` regressors with this `(X'WX)^-1`.
    pub(crate) fn also_allows(&self, kept: &[usize], inverse: &Mat<f64>) -> bool {
        let lengths: Vec<f64> = kept.iter().map(|&j| self.squares[j].sqrt()).collect();
        let mut sums = (inverse.col_iter().zip(&lengths)).map(|(column, own)| {
            let values = column.iter().zip(&lengths);
            values.map(|(v, length)| v.abs() * length).sum::<f64>() * own
        });
        // The largest sum is at least the growth.
        kept.len() == self.kept.len() && sums.all(|sum| sum <= self.max_growth)
    }

    /// The sum of squares that the regressors leave of the outcome in column `outcome`, if the products
    /// are exact enough for it.
    pub(crate) fn rest(&self, outcome: usize) -> Option<f64> {
        let rest = match &self.form {
            Form::Triangle { r, .. } => r[(outcome, outcome)] * r[(outcome, outcome)],
            Form::Blocks(blocks) => blocks.rest,
        };
        let least = if self.is_double() { 1e-12 } else { 0.05 };
        (rest >= least * self.squares[outcome]).then_some(rest)
    }

    /// `(X'WX)^-1` for the regressors that are kept.
    pub(crate) fn inverse_products(&self) -> Mat<f64> {
        let k = self.kept.len();
        let inverse = match &self.form {
            Form::Triangle { inverse, .. } => inverse,
            Form::Blocks(blocks) => return blocks.inverse_products(),
        };
        let across = Mat::from_fn(k, k, |i, j| inverse[j * k + i]);
        let mut upper = Mat::zeros(k, k);
        add_products_of_rows(upper.as_mut(), across.as_ref());
        Mat::from_fn(k, k, |i, j| upper[(i.min(j), i.max(j))])
    }

    /// The coefficients of the regressors that are kept, for the outcome in column `outcome`.
    pub(crate) fn coefficients(&self, outcome: usize) -> Vec<f64> {
        let k = self.kept.len();
        let r = match &self.form {
            Form::Triangle { r, .. } => r,
            Form::Blocks(blocks) => return blocks.coefficients.clone(),
        };
        let mut b = vec![0.0; k];
        for i in (0..k).rev() {
            let row = self.kept[i];
            let known: f64 = (i + 1..k).map(|j| r[(row, self.kept[j])] * b[j]).sum();
            b[i] = (r[(row, outcome)] - known) / r[(row, row)];
        }
        b
    }
}

/// The factor for `cols`, with their means taken off if `centered`. The first `regressors` columns are
/// those that a regression solves for; any others only need their products.
///
/// `limit` is the part of its square down to which the caller keeps a regressor. The factor then has a
/// zero row for one that certainly has less left. Without a `limit` there may be no such regressor.
///
/// `None` if the products are not exact enough for the condition of the design, if a regressor is close
/// to the `limit`, or if the processor has no fused instructions.
///
/// `plain` are the plain products of `cols`, less their means if `centered`, for a caller that has them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exact_factor<'a, C: DesignColumn<'a>>(
    cols: &[C],
    regressors: usize,
    weights: Option<&[f64]>,
    centered: bool,
    limit: Option<f64>,
    plain: Option<&[f64]>,
    threads: usize,
    cancel: &CancelToken,
) -> Result<Option<ExactFactor>, SessionError> {
    // The QR of a few rows takes no time.
    if cols.first().is_none_or(|column| column.n_rows() < MIN_ROWS) || !has_fused_instructions() {
        return Ok(None);
    }
    let design = Design::new(cols, weights, centered, threads);
    // Where an instruction takes this long, it pays to know before that `factor` will give up.
    if stands_in()
        && !design.double
        && no_weight_is_negative(weights)
        && plain.is_some_and(|plain| is_beyond_plain(plain, regressors))
    {
        return Ok(None);
    }
    let Some(sums) = design.products(threads, cancel)? else {
        return Ok(None);
    };
    Ok(design.factor(sums, regressors, limit, MIN_LISTED))
}

/// Of a negative weight, the plain products and those here make something else.
pub(super) fn no_weight_is_negative(weights: Option<&[f64]>) -> bool {
    weights.is_none_or(|weights| weights.iter().all(|&weight| weight >= 0.0))
}

/// Whether the condition of the regressors is certainly too large for [`PLAIN`] products. `products` are
/// those of all columns, a square. Their own rounding is far below the factor of two that is asked for.
pub(super) fn is_beyond_plain(products: &[f64], regressors: usize) -> bool {
    let p = products.len().isqrt();
    // A product is off by less than this part of the lengths of its columns.
    let rounding = 1e-13 * p as f64;
    // At most so much does the rounding grow in what is left of a column.
    let mut most_growth = std::f64::consts::E;
    let mut rows: Vec<Vec<f64>> = Vec::new();
    let (mut kept, mut squares) = (Vec::new(), Vec::new());
    for (i, row) in products.chunks_exact(p).take(regressors).enumerate() {
        let square = row[i];
        squares.push(square);
        if square == 0.0 {
            continue;
        }
        let mut row = row[i..].to_vec();
        for above in &rows {
            let above = &above[above.len() - row.len()..];
            add_scaled(&mut row, -above[0], above);
        }
        let left = row[0] / square;
        let error = 10.0 * most_growth * rounding;
        // Also true for a missing value, and for a column that may be a combination of others.
        if !(left > error && error < 1e-4) {
            return false;
        }
        if left < 0.5 * PLAIN.least_left {
            return true;
        }
        most_growth /= left.min(1.0);
        let root = row[0].sqrt();
        row.iter_mut().for_each(|v| *v /= root);
        rows.push(row);
        kept.push(i);
    }
    let k = kept.len();
    let mut factor = vec![0.0; k * k];
    for (a, row) in rows.iter().enumerate() {
        for (b, &j) in kept.iter().enumerate().skip(a) {
            factor[a * k + b] = row[j - kept[a]];
        }
    }
    invert_upper_triangular_row_major(&factor, k)
        .is_some_and(|inverse| growth(&inverse, &kept, &squares) > 2.0 * PLAIN.max_growth)
}

/// Whether at least half of the columns are zero on most rows, judged by 256 rows of each.
pub(crate) fn mostly_zero<'a, C: DesignColumn<'a>>(cols: &[C]) -> bool {
    let few = |column: &&C| {
        column.listed(0, 0).is_some() || {
            let n = column.n_rows();
            let sample = (0..n).step_by((n / 256).max(1));
            sample.clone().filter(|&i| column.at(i) != 0.0).count() * FEW <= sample.len()
        }
    };
    2 * cols.iter().filter(few).count() >= cols.len()
}

/// Whether the processor has fused instructions, or [`fused`] stands in for them.
pub(super) fn has_fused_instructions() -> bool {
    #[cfg(target_arch = "x86_64")]
    return std::arch::is_x86_feature_detected!("fma") && Arch::new().dispatch(HasVectors);
    #[cfg(all(not(target_arch = "x86_64"), not(target_arch = "wasm32")))]
    return Arch::new().dispatch(HasVectors);
    #[cfg(target_arch = "wasm32")]
    return true;
}

#[cfg(test)]
thread_local! {
    /// Whether [`fused`] stands in here as well.
    pub(super) static STANDS_IN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether [`fused`] takes the place of the loops here. Where it cannot, for numbers of extreme sizes,
/// they run with a function instead of the instruction.
#[inline(always)]
pub(super) fn stands_in() -> bool {
    #[cfg(test)]
    if STANDS_IN.get() {
        return true;
    }
    cfg!(target_arch = "wasm32")
}

/// `a b - product`
#[inline(always)]
fn lost(a: f64, b: f64, product: f64) -> f64 {
    if stands_in() {
        return fused::lost(a, b, product);
    }
    a.mul_add(b, -product)
}

/// Adds `rows' rows` to the upper triangle.
fn add_products_of_rows(upper: MatMut<'_, f64>, rows: MatRef<'_, f64>) {
    if stands_in() {
        return fused::add_cross_products(upper, rows);
    }
    dense::add_cross_products(upper, rows);
    clear_upper_avx_state();
}

#[cfg(not(target_arch = "wasm32"))]
struct HasVectors;

#[cfg(not(target_arch = "wasm32"))]
impl WithSimd for HasVectors {
    type Output = bool;

    fn with_simd<S: Simd>(self, _: S) -> bool {
        !S::IS_SCALAR
    }
}

/// `(hi, lo) += v`, where `lo` collects what `hi` loses.
#[inline(always)]
fn add(hi: &mut f64, lo: &mut f64, v: f64) {
    let s = *hi + v;
    let b = s - *hi;
    *lo += (*hi - (s - b)) + (v - b);
    *hi = s;
}

/// A sum of two parts, the second below the last digit of the first.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Double(pub(super) f64, pub(super) f64);

impl Double {
    #[inline(always)]
    fn of(hi: f64, lo: f64) -> Self {
        let s = hi + lo;
        let b = s - hi;
        Self(s, (hi - (s - b)) + (lo - b))
    }

    #[inline(always)]
    pub(super) fn minus(self, other: Self) -> Self {
        let first = Self::of(self.0, -other.0);
        Self::of(first.0, first.1 + (self.1 - other.1))
    }

    #[inline(always)]
    pub(super) fn times(self, other: Self) -> Self {
        let p = self.0 * other.0;
        let e = lost(self.0, other.0, p);
        Self::of(p, e + (self.0 * other.1 + self.1 * other.0))
    }

    #[inline(always)]
    fn inverse(self) -> Self {
        let first = 1.0 / self.0;
        let rest = Self(1.0, 0.0).minus(self.times(Self(first, 0.0)));
        Self::of(first, rest.0 / self.0)
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        let first = self.0.sqrt();
        let rest = self.minus(Self(first, 0.0).times(Self(first, 0.0)));
        Self::of(first, rest.0 / (2.0 * first))
    }
}

/// The upper triangle of the products, row by row, in double-double.
struct Sums {
    p: usize,
    hi: Vec<f64>,
    lo: Vec<f64>,
}

impl Sums {
    fn new(p: usize) -> Self {
        Self {
            p,
            hi: vec![0.0; p * p],
            lo: vec![0.0; p * p],
        }
    }

    /// Adds `v` and the much smaller `rest`.
    #[inline(always)]
    fn add(&mut self, i: usize, j: usize, v: f64, rest: f64) {
        let at = i * self.p + j;
        add(&mut self.hi[at], &mut self.lo[at], v);
        self.lo[at] += rest;
    }

    fn at(&self, i: usize, j: usize) -> Double {
        Double::of(self.hi[i * self.p + j], self.lo[i * self.p + j])
    }

    fn in_parts(&mut self) -> fused::Sums<'_> {
        fused::Sums {
            width: self.p,
            hi: &mut self.hi,
            lo: &mut self.lo,
        }
    }

    fn merge(&mut self, more: &Self) {
        let own = self.hi.iter_mut().zip(&mut self.lo);
        for ((hi, lo), (&more_hi, &more_lo)) in own.zip(more.hi.iter().zip(&more.lo)) {
            add(hi, lo, more_hi);
            *lo += more_lo;
        }
    }
}

/// The rows (ascending) where a column is not zero, and its values there, empty if they are all 1.
struct Listed<'a> {
    rows: Cow<'a, [u32]>,
    values: Cow<'a, [f64]>,
}

impl<'a> Listed<'a> {
    /// `None` if the column has a value in more than one of [`FEW`] rows.
    fn new<C: DesignColumn<'a>>(column: C) -> Option<Self> {
        let n = column.n_rows();
        if let Some((rows, values)) = column.listed(0, n) {
            let (rows, values) = (Cow::Borrowed(rows), Cow::Borrowed(values));
            return (rows.len() <= n / FEW).then_some(Self { rows, values });
        }
        let (mut rows, mut values) = (Vec::new(), Vec::new());
        // Read a panel at a time when a mostly-sparse design triggers the
        // exact factor. Hold no fully widened columns in the sparse scan.
        let mut buffer = Vec::new();
        for start in (0..n).step_by(4096) {
            let part = column.part(start, (start + 4096).min(n), &mut buffer);
            for (offset, part) in part.chunks(16).enumerate() {
                let from = (start + offset * 16) as u32;
                // Most parts of such a column are zero.
                if part.iter().fold(0, |bits, v| bits | v.to_bits()) << 1 == 0 {
                    continue;
                }
                for (&v, row) in part.iter().zip(from..) {
                    if v != 0.0 {
                        rows.push(row);
                        values.push(v);
                    }
                }
                if rows.len() > n / FEW {
                    return None;
                }
            }
        }
        if values.iter().all(|&v| v == 1.0) {
            values = Vec::new();
        }
        let (rows, values) = (Cow::Owned(rows), Cow::Owned(values));
        Some(Self { rows, values })
    }

    /// The places in the list of the rows `lo..hi`.
    fn places(&self, lo: usize, hi: usize) -> Range<usize> {
        let place = |row: usize| self.rows.partition_point(|&r| (r as usize) < row);
        place(lo)..place(hi)
    }

    fn value(&self, place: usize) -> f64 {
        self.values.get(place).copied().unwrap_or(1.0)
    }
}

struct Design<'d, 'a, C> {
    cols: &'d [C],
    n_rows: usize,
    weights: Option<&'d [f64]>,
    centered: bool,
    /// The columns with few values, and all others. Last of these, after all columns, is the constant.
    few: Vec<(usize, Listed<'a>)>,
    dense: Vec<usize>,
    /// What is taken off the values of a column: a round number near its mean, so that differences and
    /// products of whole numbers stay exact. Nothing for a list, where the zeros stay zeros.
    pivots: Vec<f64>,
    /// Whether all products are in double-double, not only those of the lists.
    double: bool,
}

impl<'d, 'a, C: DesignColumn<'a>> Design<'d, 'a, C> {
    fn new(cols: &'d [C], weights: Option<&'d [f64]>, centered: bool, threads: usize) -> Self {
        let n_rows = cols[0].n_rows();
        let mut listed: Vec<Option<Listed>> = cols.iter().map(|_| None).collect();
        let tasks = listed.iter_mut().zip(cols).collect();
        for_each_task(threads, tasks, |(listed, &column)| {
            *listed = Listed::new(column)
        });
        let mut pivots = vec![0.0; cols.len()];
        let (mut few, mut dense) = (Vec::new(), Vec::new());
        for (j, listed) in listed.into_iter().enumerate() {
            if let Some(listed) = listed {
                few.push((j, listed));
                continue;
            }
            dense.push(j);
            if centered {
                pivots[j] = pivot(cols[j]);
            }
        }
        if centered {
            dense.push(cols.len());
        }
        // For dense columns that takes several times longer than plain sums, so only if they are few.
        let double = few.len() >= dense.len() && dense.len() <= PANEL;
        Self {
            cols,
            n_rows,
            weights,
            centered,
            few,
            dense,
            pivots,
            double,
        }
    }

    fn precision(&self) -> &'static Precision {
        if self.double { &DOUBLE } else { &PLAIN }
    }

    /// The values of a dense column in the rows `lo..hi`.
    fn values<'b>(&self, j: usize, lo: usize, hi: usize, buffer: &'b mut Vec<f64>) -> &'b [f64]
    where
        'a: 'b,
    {
        if let Some(column) = self.cols.get(j) {
            if let Some(values) = column.stored() {
                return &values[lo..hi];
            }
            return column.part(lo, hi, buffer);
        }
        buffer.clear();
        buffer.resize(hi - lo, 1.0);
        buffer
    }

    fn pivot(&self, j: usize) -> f64 {
        self.pivots.get(j).copied().unwrap_or(0.0)
    }

    /// The weight of a row. The QR also takes a negative one as zero.
    #[inline(always)]
    fn weight(&self, row: usize) -> f64 {
        self.weights
            .map_or(1.0, |w| if w[row] > 0.0 { w[row] } else { 0.0 })
    }

    /// The products of the columns less their pivots.
    fn products(&self, threads: usize, cancel: &CancelToken) -> Result<Option<Sums>, SessionError> {
        let p = self.cols.len() + usize::from(self.centered);
        // Few parts, as each has sums of its own: at most 16, and at most 64 MB for all.
        let most = ((64 << 20) / (16 * p * p)).clamp(1, 16);
        let part = (self.n_rows.div_ceil(most)).max(CHUNK_SIZE);
        let part = part.next_multiple_of(ROWS * DEPTH);
        let starts = (0..self.n_rows).step_by(part);
        let mut parts: Vec<Option<Sums>> = starts.clone().map(|_| None).collect();
        let tasks = parts.iter_mut().zip(starts).collect();
        for_each_task(threads, tasks, |(sums, lo)| {
            let hi = (lo + part).min(self.n_rows);
            *sums = self.products_of_part(lo, hi, cancel);
        });
        if cancel.is_cancelled() {
            return Err(SessionError::interrupted());
        }
        let mut parts = parts.into_iter().flatten();
        let mut sums = parts.next();
        if let Some(sums) = &mut sums {
            parts.for_each(|part| sums.merge(&part));
        }
        Ok(sums)
    }

    fn products_of_part(&self, lo: usize, hi: usize, cancel: &CancelToken) -> Option<Sums> {
        let mut sums = Sums::new(self.cols.len() + usize::from(self.centered));
        let mut side = (
            vec![0.0; self.few.len() * self.dense.len()],
            vec![0.0; self.few.len() * self.dense.len()],
        );
        // One private window per part. Every stripe overwrites the inputs, including its tail.
        let mut storage = Vec::new();
        for from in (lo..hi).step_by(STRIPE) {
            if cancel.is_cancelled() {
                return None;
            }
            let to = (from + STRIPE).min(hi);
            self.add_dense(&mut sums, from, to, &mut storage);
            if !self.few.is_empty() {
                Arch::new().dispatch(AddListed(self, &mut sums, &mut side, from, to));
            }
        }
        let places = (self.few.iter()).flat_map(|&(i, _)| self.dense.iter().map(move |&j| (i, j)));
        for ((i, j), (&hi, &lo)) in places.zip(side.0.iter().zip(&side.1)) {
            sums.add(i.min(j), i.max(j), hi, lo);
        }
        Some(sums)
    }

    /// The products of the dense columns with each other.
    fn add_dense(&self, sums: &mut Sums, lo: usize, hi: usize, storage: &mut Vec<f64>) {
        let arch = Arch::new();
        let q = self.dense.len();
        let depth = if q <= PANEL { 1 } else { DEPTH };
        let weighted = self.weights.is_some();
        let count = q * depth;
        let rhs = if weighted { count } else { 0 };
        let extra = if self.double { rhs } else { 0 };
        let blocks = aligned_blocks(storage, count + rhs + extra);
        let (left, more) = blocks.split_at_mut(count);
        let (right, rest) = more.split_at_mut(rhs);
        let mut weights = [0.0; ROWS * DEPTH];
        let mut buffer = Vec::new();
        for from in (lo..hi).step_by(ROWS * depth) {
            let to = (from + ROWS * depth).min(hi);
            let len = to - from;
            for (a, &j) in self.dense.iter().enumerate() {
                let out = left[a * depth..(a + 1) * depth].as_flattened_mut();
                out[len..].fill(0.0);
                let (pivot, values) = (self.pivot(j), self.values(j, from, to, &mut buffer));
                let shifted = out.iter_mut().zip(values);
                shifted.for_each(|(out, &v)| *out = v - pivot);
            }
            if weighted {
                let weights = &mut weights[..ROWS * depth];
                weights[len..].fill(0.0);
                let rows = weights.iter_mut().zip(from..to);
                rows.for_each(|(weight, row)| *weight = self.weight(row));
                arch.dispatch(Weigh {
                    left: left.as_flattened(),
                    weights,
                    right: right.as_flattened_mut(),
                    rest: rest.as_flattened_mut(),
                });
            }
            arch.dispatch(AddBlocks {
                left,
                right: if weighted { right } else { left },
                rest,
                double: self.double,
                depth,
                blocks: len.div_ceil(ROWS),
                columns: &self.dense,
                sums,
            });
        }
    }

    /// The products of the listed columns with each other in the rows `lo..hi`, and in `side` those with
    /// the dense columns, one row of it for each listed column.
    #[inline(always)]
    fn add_listed(&self, sums: &mut Sums, side: &mut (Vec<f64>, Vec<f64>), lo: usize, hi: usize) {
        let q = self.dense.len();
        let mut by_row = vec![0.0; q * (hi - lo)];
        let mut buffer = Vec::new();
        for (d, &j) in self.dense.iter().enumerate() {
            let (pivot, values) = (self.pivot(j), self.values(j, lo, hi, &mut buffer));
            for (cell, &v) in by_row.iter_mut().skip(d).step_by(q).zip(values) {
                *cell = v - pivot;
            }
        }
        let mut entries: Vec<Entry> = Vec::new();
        let mut ends = vec![0u32; hi - lo + 1];
        for (c, (_, column)) in self.few.iter().enumerate() {
            let first = entries.len();
            for place in column.places(lo, hi) {
                let (row, v) = (column.rows[place] as usize, column.value(place));
                let (mut weighted, mut rest) = (v, 0.0);
                if self.weights.is_some() {
                    let weight = self.weight(row);
                    weighted = v * weight;
                    rest = lost(v, weight, weighted);
                }
                entries.push(Entry {
                    row: (row - lo) as u32,
                    column: c as u32,
                    v,
                    weighted,
                    rest,
                });
                ends[row - lo + 1] += 1;
            }
            let (hi, lo) = (&mut side.0[c * q..][..q], &mut side.1[c * q..][..q]);
            for entry in &entries[first..] {
                let row = &by_row[entry.row as usize * q..][..q];
                if entry.weighted == 1.0 && entry.rest == 0.0 {
                    for ((hi, lo), &x) in hi.iter_mut().zip(&mut *lo).zip(row) {
                        add(hi, lo, x);
                    }
                } else {
                    for ((hi, lo), &x) in hi.iter_mut().zip(&mut *lo).zip(row) {
                        let product = entry.weighted * x;
                        *lo += lost(entry.weighted, x, product) + entry.rest * x;
                        add(hi, lo, product);
                    }
                }
            }
        }
        // The same row by row, the columns ascending.
        for row in 1..ends.len() {
            ends[row] += ends[row - 1];
        }
        let mut next = ends.clone();
        let mut sorted = vec![Entry::default(); entries.len()];
        for entry in entries {
            let place = &mut next[entry.row as usize];
            sorted[*place as usize] = entry;
            *place += 1;
        }
        for ends in ends.windows(2) {
            let row = &sorted[ends[0] as usize..ends[1] as usize];
            for (a, one) in row.iter().enumerate() {
                for other in &row[a..] {
                    let product = one.weighted * other.v;
                    let rest = lost(one.weighted, other.v, product) + one.rest * other.v;
                    let (i, j) = (one.column as usize, other.column as usize);
                    sums.add(self.few[i].0, self.few[j].0, product, rest);
                }
            }
        }
    }

    /// With `min_listed` listed columns or more, those in blocks go first if that is possible.
    fn factor(
        &self,
        mut sums: Sums,
        regressors: usize,
        limit: Option<f64>,
        min_listed: usize,
    ) -> Option<ExactFactor> {
        let p = self.cols.len();
        let precision = self.precision();
        // Before the means are taken off: this is what the rounding of the products depends on.
        let lengths: Vec<f64> = (0..p).map(|j| sums.at(j, j).0.sqrt()).collect();
        // What the constant explains: the first row of a factor that has it as its first column.
        let (mut by_constant, mut by_constant_lo) = (vec![0.0; p], vec![0.0; p]);
        let (mut shifted_means, mut weight) = (vec![0.0; p], 0.0);
        if self.centered {
            let sum = sums.at(p, p);
            weight = sum.0;
            let (per_weight, per_root) = (sum.inverse(), sum.sqrt().inverse());
            for j in 0..p {
                let sum = sums.at(j, p);
                shifted_means[j] = sum.times(per_weight).0;
                let explained = sum.times(per_root);
                (by_constant[j], by_constant_lo[j]) = (explained.0, explained.1);
            }
        }
        let squares: Vec<f64> = (0..p)
            .map(|j| {
                let explained = Double(by_constant[j], by_constant_lo[j]);
                sums.at(j, j).minus(explained.times(explained)).0
            })
            .collect();
        // A regressor without any variation, like the dummy of an empty cell.
        let empty = |j: usize| j < regressors && squares[j] == 0.0 && limit.is_some();
        for (j, (square, length)) in squares.iter().zip(&lengths).enumerate() {
            // Also false for a missing value. A mean far from the pivot would cost digits.
            let fine = (1e-200..1e200).contains(square) && length * length <= 16.0 * square;
            if !fine && !empty(j) {
                return None;
            }
        }

        let factor = |kept: Vec<usize>, form: Form| ExactFactor {
            kept,
            form,
            pivots: self.pivots.clone(),
            shifted_means: shifted_means.clone(),
            squares: squares.clone(),
            weight,
            max_growth: precision.max_growth,
        };
        if self.double && self.few.len() >= min_listed && p <= regressors + 1 {
            let means = self.pivots.iter().zip(&shifted_means).map(|(a, b)| a + b);
            let raw = squares
                .iter()
                .zip(means)
                .map(|(s, mean)| s + weight * mean * mean);
            let solver = blocks::Solver {
                products: &sums,
                listed: self.few.iter().map(|&(j, _)| j).collect(),
                full: self.dense.clone(),
                regressors,
                squares: &squares,
                raw_squares: &raw.collect::<Vec<f64>>(),
                limit,
                may_omit: limit.is_some_and(|limit| limit > ONLY_COMBINATIONS),
                error: precision.error,
                max_growth: precision.max_growth,
            };
            if let Some(blocks) = solver.solve() {
                return Some(factor(blocks.kept.clone(), Form::Blocks(blocks)));
            }
        }

        // A regressor with less than the first part left is omitted, one with more than the second is kept.
        let limit = limit.unwrap_or(0.0);
        let nothing = if self.double {
            0.5 * limit
        } else {
            NOTHING_LEFT
        };
        let least_left = precision.least_left.max(2.0 * limit);
        let stride = sums.p;
        let mut kept = Vec::with_capacity(p);
        let mut omitted = Vec::new();
        for i in 0..p {
            let (above_hi, row_hi) = sums.hi.split_at_mut(i * stride);
            let (above_lo, row_lo) = sums.lo.split_at_mut(i * stride);
            let above = (above_hi.chunks_exact(stride)).zip(above_lo.chunks_exact(stride));
            // Each of them times its value in this column.
            let above: Vec<(Double, &[f64], &[f64])> =
                std::iter::once((&*by_constant, &*by_constant_lo))
                    .chain(above)
                    .map(|(hi, lo)| (Double(hi[i], lo[i]), &hi[i..p], &lo[i..p]))
                    .filter(|(factor, ..)| factor.0 != 0.0)
                    .collect();
            let (row_hi, row_lo) = (&mut row_hi[i..p], &mut row_lo[i..p]);
            Arch::new().dispatch(Subtract {
                hi: &mut *row_hi,
                lo: &mut *row_lo,
                rows: &above,
            });
            let left = (row_hi[0] / squares[i]).max(0.0);
            if empty(i) {
                row_hi.fill(0.0);
                row_lo.fill(0.0);
            } else if left > nothing {
                if i < regressors && left < least_left {
                    // Close to the limit, or its growth is too large.
                    return None;
                }
                Arch::new().dispatch(Normalize(row_hi, row_lo));
                kept.push(i);
            } else {
                row_hi.fill(0.0);
                row_lo.fill(0.0);
                if i < regressors {
                    omitted.push((i, left));
                }
            }
        }

        let hi = &sums.hi;
        let solved = &kept[..kept.partition_point(|&j| j < regressors)];
        let k = solved.len();
        let packed: Vec<f64> = (0..k * k)
            .map(|at| hi[solved[at / k] * stride + solved[at % k]])
            .collect();
        let inverse = invert_upper_triangular_row_major(&packed, k)?;
        // Not true for a missing value either.
        let exact_enough = growth(&inverse, solved, &squares) <= precision.max_growth;
        if !exact_enough {
            return None;
        }
        for (j, left) in omitted {
            let limit = 0.5 * limit;
            if limit == 0.0 {
                return None;
            }
            let before = &solved[..solved.partition_point(|&slot| slot < j)];
            // The column as a combination of those before it.
            let factors: Vec<f64> = (0..before.len())
                .map(|a| {
                    let row = inverse[a * k..][..before.len()].iter().zip(before);
                    row.skip(a)
                        .map(|(v, &slot)| v * hi[slot * stride + j])
                        .sum()
                })
                .collect();
            let length: f64 = (before.iter().zip(&factors))
                .map(|(&slot, factor)| factor.abs() * lengths[slot])
                .sum();
            let error = precision.error * (lengths[j] + length).powi(2) / squares[j];
            // Not true for a missing value either.
            let nothing_left =
                left + error <= limit || self.rest(j, before, &factors) <= 0.5 * limit * squares[j];
            if !nothing_left {
                return None;
            }
        }
        let value = |i, j| if i <= j { hi[i * stride + j] } else { 0.0 };
        let r = Mat::from_fn(p, p, value);
        Some(factor(solved.to_vec(), Form::Triangle { r, inverse }))
    }

    /// The square of what column `j` has left without the other columns times their factors.
    fn rest(&self, j: usize, others: &[usize], factors: &[f64]) -> f64 {
        let mut left = vec![0.0; self.n_rows];
        let others = others.iter().copied().zip(factors.iter().map(|f| -f));
        for (slot, factor) in others.chain([(j, 1.0)]) {
            match self.few.binary_search_by_key(&slot, |&(few, _)| few) {
                Ok(place) => {
                    let column = &self.few[place].1;
                    for (place, &row) in column.rows.iter().enumerate() {
                        left[row as usize] += factor * column.value(place);
                    }
                }
                Err(_) => {
                    let pivot = self.pivots[slot];
                    self.cols[slot]
                        .for_each_value(None, |row, v| left[row] += factor * (v - pivot));
                }
            }
        }
        let sum = |f: &dyn Fn(f64) -> f64| -> f64 {
            (left.iter().enumerate())
                .map(|(row, &v)| self.weight(row) * f(v))
                .sum()
        };
        let mean = if self.centered {
            sum(&|v| v) / sum(&|_| 1.0)
        } else {
            0.0
        };
        sum(&|v| (v - mean) * (v - mean))
    }
}

/// A multiple of a power of two that is not larger than the spread of the values, near their mean.
/// About 500 of the values are enough to find one.
fn pivot<'a, C: DesignColumn<'a>>(values: C) -> f64 {
    if let Some(slice) = values.stored() {
        sampled_pivot(slice.len(), |i| slice[i])
    } else {
        sampled_pivot(values.n_rows(), |i| values.at(i))
    }
}

fn sampled_pivot(n: usize, at: impl Fn(usize) -> f64) -> f64 {
    let sample = || (0..n).step_by((n / 512).max(1)).map(&at);
    let count = sample().count() as f64;
    let mean = sample().sum::<f64>() / count;
    let spread = (sample().map(|v| (v - mean) * (v - mean)).sum::<f64>() / count).sqrt();
    if !mean.is_finite() || !spread.is_finite() {
        return 0.0;
    }
    if spread <= 1e-14 * mean.abs() {
        return at(0);
    }
    let unit = 2f64.powi(spread.log2().floor() as i32);
    (mean / unit).round() * unit
}

/// How much an error of the products grows in the results: the largest eigenvalue of the inverse of the
/// products, with every column scaled to length 1. `inverse` is that of the factor of the `kept` columns.
fn growth(inverse: &[f64], kept: &[usize], squares: &[f64]) -> f64 {
    let k = kept.len();
    let rows = || inverse.chunks_exact(k.max(1)).enumerate();
    let lengths: Vec<f64> = kept.iter().map(|&slot| squares[slot].sqrt()).collect();
    // Without a pattern: a start at right angles to the vector that grows most would never find it.
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut v: Vec<f64> = (0..k)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let size = 0.5 + (state >> 12) as f64 / (1u64 << 52) as f64;
            if state & 1 == 0 { size } else { -size }
        })
        .collect();
    // No diagonal element is larger than the eigenvalue.
    let largest = rows().map(|(i, row)| {
        let square: f64 = row[i..].iter().map(|r| r * r).sum();
        square * lengths[i] * lengths[i]
    });
    let largest = largest.fold(0.0, f64::max);
    let mut size = 0.0;
    for _ in 0..12 {
        let mut across = vec![0.0; k];
        for (i, row) in rows() {
            add_scaled(&mut across[i..], v[i] * lengths[i], &row[i..]);
        }
        for (i, row) in rows() {
            let sum: f64 = row[i..].iter().zip(&across[i..]).map(|(a, b)| a * b).sum();
            v[i] = sum * lengths[i];
        }
        size = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.iter_mut().for_each(|x| *x /= size);
    }
    // Keeps a missing value.
    if size < largest { largest } else { size }
}

/// A value of a listed column: `weighted + rest` is the value times the weight.
#[derive(Debug, Clone, Copy, Default)]
struct Entry {
    row: u32,
    column: u32,
    v: f64,
    weighted: f64,
    rest: f64,
}

/// [`Design::add_listed`] with the instructions of the processor.
struct AddListed<'s, 'd, 'a, C>(
    &'s Design<'d, 'a, C>,
    &'s mut Sums,
    &'s mut (Vec<f64>, Vec<f64>),
    usize,
    usize,
);

impl<'a, C: DesignColumn<'a>> WithSimd for AddListed<'_, '_, 'a, C> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _: S) {
        self.0.add_listed(self.1, self.2, self.3, self.4);
    }
}

/// `right + rest = left weights`; the rest only if there is a place for it.
struct Weigh<'a> {
    left: &'a [f64],
    /// Repeated for every column.
    weights: &'a [f64],
    right: &'a mut [f64],
    rest: &'a mut [f64],
}

impl WithSimd for Weigh<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _: S) {
        if stands_in() && fused::weigh(self.left, self.weights, self.right, self.rest) {
            return;
        }
        let rows = self.weights.len();
        let columns = self
            .right
            .chunks_exact_mut(rows)
            .zip(self.left.chunks_exact(rows));
        for (right, left) in columns {
            for ((right, &v), &w) in right.iter_mut().zip(left).zip(self.weights) {
                *right = v * w;
            }
        }
        let columns = self
            .rest
            .chunks_exact_mut(rows)
            .zip(self.left.chunks_exact(rows));
        for ((rest, left), right) in columns.zip(self.right.chunks_exact(rows)) {
            let values = left.iter().zip(self.weights).zip(right);
            for (rest, ((&v, &w), &right)) in rest.iter_mut().zip(values) {
                *rest = v.mul_add(w, -right);
            }
        }
    }
}

/// Keep paired 32-byte loads inside cache lines. All subsequent rows and
/// panels have the same alignment. The Vec still owns its original allocation.
fn aligned_blocks(storage: &mut Vec<f64>, count: usize) -> &mut [[f64; ROWS]] {
    const LINE: usize = 64;
    const PAD: usize = LINE / size_of::<f64>() - 1;
    const { assert!(size_of::<[f64; ROWS]>().is_multiple_of(LINE)) };
    if count == 0 {
        return &mut [];
    }
    let len = count.checked_mul(ROWS).expect("dense block size overflow");
    storage.resize(len + PAD, 0.0);
    let start = storage.as_ptr().align_offset(LINE);
    storage[start..start + len].as_chunks_mut::<ROWS>().0
}

/// Adds the products of all pairs of `columns` in some blocks of rows.
struct AddBlocks<'a> {
    /// `[column * depth + block]`
    left: &'a [[f64; ROWS]],
    /// The same times the weights, and what that lost: empty without weights or if not `double`.
    right: &'a [[f64; ROWS]],
    rest: &'a [[f64; ROWS]],
    /// Whether the sums are in double-double.
    double: bool,
    depth: usize,
    blocks: usize,
    /// Where the columns are in the sums.
    columns: &'a [usize],
    sums: &'a mut Sums,
}

const PLAIN_SUMS: u8 = 0;
const DOUBLE_SUMS: u8 = 1;
const DOUBLE_SUMS_WITH_REST: u8 = 2;

impl WithSimd for AddBlocks<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        if stands_in() {
            let blocks = fused::Blocks {
                left: self.left,
                right: self.right,
                rest: self.rest,
                double: self.double,
                depth: self.depth,
                blocks: self.blocks,
                columns: self.columns,
                panel: PANEL,
            };
            if blocks.add_to(&mut self.sums.in_parts()) {
                return;
            }
        }
        match (self.double, self.rest.is_empty()) {
            (false, _) => self.add::<S, PLAIN_SUMS>(simd),
            (true, true) => self.add::<S, DOUBLE_SUMS>(simd),
            (true, false) => self.add::<S, DOUBLE_SUMS_WITH_REST>(simd),
        }
    }
}

impl AddBlocks<'_> {
    #[inline(always)]
    fn add<S: Simd, const MODE: u8>(self, simd: S) {
        let q = self.columns.len();
        let rest = if MODE == DOUBLE_SUMS_WITH_REST {
            self.rest
        } else {
            self.right
        };
        for top in (0..q).step_by(PANEL) {
            let bottom = (top + PANEL).min(q);
            for from in (top..q).step_by(PANEL) {
                let to = (from + PANEL).min(q);
                for block in 0..self.blocks {
                    let place = |a: usize| a * self.depth + block;
                    let l = |a: usize| &self.left[place(a)];
                    let r = |a: usize| (&self.right[place(a)], &rest[place(a)]);
                    for i in (top..bottom).step_by(2) {
                        for j in (from.max(i)..to).step_by(3) {
                            let at = (self.columns, i, j);
                            let sums = &mut *self.sums;
                            match ((bottom - i).min(2), (to - j).min(3)) {
                                (2, 3) => {
                                    let right = [r(j), r(j + 1), r(j + 2)];
                                    add_tile::<S, 2, 3, MODE>(
                                        simd,
                                        [l(i), l(i + 1)],
                                        right,
                                        at,
                                        sums,
                                    );
                                }
                                (2, 2) => {
                                    let right = [r(j), r(j + 1)];
                                    add_tile::<S, 2, 2, MODE>(
                                        simd,
                                        [l(i), l(i + 1)],
                                        right,
                                        at,
                                        sums,
                                    );
                                }
                                (2, _) => {
                                    let left = [l(i), l(i + 1)];
                                    add_tile::<S, 2, 1, MODE>(simd, left, [r(j)], at, sums);
                                }
                                (_, 3) => {
                                    let right = [r(j), r(j + 1), r(j + 2)];
                                    add_tile::<S, 1, 3, MODE>(simd, [l(i)], right, at, sums);
                                }
                                (_, 2) => {
                                    let right = [r(j), r(j + 1)];
                                    add_tile::<S, 1, 2, MODE>(simd, [l(i)], right, at, sums);
                                }
                                _ => add_tile::<S, 1, 1, MODE>(simd, [l(i)], [r(j)], at, sums),
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Adds the products of `H` columns with `W` others in one block. The first of them are `i` and `j`.
/// A column of `right` comes with what its weights lost.
#[inline(always)]
fn add_tile<S: Simd, const H: usize, const W: usize, const MODE: u8>(
    simd: S,
    left: [&[f64; ROWS]; H],
    right: [(&[f64; ROWS], &[f64; ROWS]); W],
    (columns, i, j): (&[usize], usize, usize),
    out: &mut Sums,
) {
    let vectors = const { ROWS / S::F64_LANES };
    let left = left.map(|c| &cast_slice::<f64, S::f64s>(c)[..vectors]);
    let rest = right.map(|c| &cast_slice::<f64, S::f64s>(c.1)[..vectors]);
    let right = right.map(|c| &cast_slice::<f64, S::f64s>(c.0)[..vectors]);
    // The vectors that make up the lanes. The rest of the array is not used.
    let parts = const { LANES / S::F64_LANES };
    let mut sums = [[[simd.splat_f64s(0.0); LANES]; W]; H];
    let mut lost = sums;
    for at in (0..vectors).step_by(parts) {
        for part in 0..parts {
            for h in 0..H {
                let l = left[h][at + part];
                for w in 0..W {
                    let r = right[w][at + part];
                    let sum = &mut sums[h][w][part];
                    if MODE == PLAIN_SUMS {
                        *sum = simd.mul_add_f64s(l, r, *sum);
                        continue;
                    }
                    let product = simd.mul_f64s(l, r);
                    let mut rounding = simd.mul_add_f64s(l, r, simd.neg_f64s(product));
                    if MODE == DOUBLE_SUMS_WITH_REST {
                        rounding = simd.mul_add_f64s(l, rest[w][at + part], rounding);
                    }
                    let s = simd.add_f64s(*sum, product);
                    let b = simd.sub_f64s(s, *sum);
                    let own = simd.sub_f64s(*sum, simd.sub_f64s(s, b));
                    rounding = simd.add_f64s(rounding, simd.sub_f64s(product, b));
                    let lost = &mut lost[h][w][part];
                    *lost = simd.add_f64s(*lost, simd.add_f64s(own, rounding));
                    *sum = s;
                }
            }
        }
    }
    for h in 0..H {
        for w in 0..W {
            let (i, j) = (columns[i + h], columns[j + w]);
            let sums = &sums[h][w];
            if MODE != PLAIN_SUMS {
                let sums: &[f64] = cast_slice(&sums[..parts]);
                let lost: &[f64] = cast_slice(&lost[h][w][..parts]);
                for (&sum, &lost) in sums.iter().zip(lost) {
                    out.add(i, j, sum, lost);
                }
                continue;
            }
            // The lanes 4..8 go to the lanes 0..4 first.
            let mut four = [0.0; 4];
            if const { S::F64_LANES == 4 } {
                four.copy_from_slice(cast_slice(&[simd.add_f64s(sums[0], sums[1])]));
            } else {
                let lanes: &[f64] = cast_slice(&sums[..parts]);
                four = std::array::from_fn(|lane| lanes[lane] + lanes[lane + 4]);
            }
            let sum = (four[0] + four[2]) + (four[1] + four[3]);
            out.add(i, j, sum, 0.0);
        }
    }
}

/// The sum of vectors, each a pair of parts, times their factors. It has twice the digits of a number:
/// its two parts go to `hi` and `lo`. Needs [`has_fused_instructions`].
pub(super) fn combine(hi: &mut [f64], lo: &mut [f64], terms: &[(Double, &[f64], &[f64])]) {
    hi.fill(0.0);
    lo.fill(0.0);
    let less = |&(Double(f_hi, f_lo), hi, lo): &(Double, _, _)| (Double(-f_hi, -f_lo), hi, lo);
    let rows: Vec<_> = terms.iter().map(less).collect();
    Arch::new().dispatch(Subtract {
        hi,
        lo,
        rows: &rows,
    });
}

/// Takes other rows, each times its factor, off a row.
struct Subtract<'a> {
    hi: &'a mut [f64],
    lo: &'a mut [f64],
    rows: &'a [(Double, &'a [f64], &'a [f64])],
}

impl WithSimd for Subtract<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        // The values after the last vector are computed in another way: as many as with four lanes.
        let lanes = if stands_in() {
            S::F64_LANES.max(4)
        } else {
            S::F64_LANES
        };
        let whole = self.hi.len() - self.hi.len() % lanes;
        for &(factor, row_hi, row_lo) in self.rows {
            let done = stands_in() && {
                let own = (&mut self.hi[..whole], &mut self.lo[..whole]);
                let other = (&row_hi[..whole], &row_lo[..whole]);
                fused::subtract(own, (factor.0, factor.1), other)
            };
            let vectors = if done { 0 } else { whole };
            let (f_hi, f_lo) = (simd.splat_f64s(factor.0), simd.splat_f64s(factor.1));
            let hi: &mut [S::f64s] = cast_slice_mut(&mut self.hi[..vectors]);
            let lo: &mut [S::f64s] = cast_slice_mut(&mut self.lo[..vectors]);
            let a_hi: &[S::f64s] = cast_slice(&row_hi[..vectors]);
            let a_lo: &[S::f64s] = cast_slice(&row_lo[..vectors]);
            for ((hi, lo), (&a_hi, &a_lo)) in hi.iter_mut().zip(lo).zip(a_hi.iter().zip(a_lo)) {
                let product = simd.mul_f64s(f_hi, a_hi);
                let mut rest = simd.mul_add_f64s(f_hi, a_hi, simd.neg_f64s(product));
                rest = simd.mul_add_f64s(f_hi, a_lo, rest);
                rest = simd.mul_add_f64s(f_lo, a_hi, rest);
                let s = simd.sub_f64s(*hi, product);
                let b = simd.sub_f64s(s, *hi);
                let own = simd.sub_f64s(*hi, simd.sub_f64s(s, b));
                let lost = simd.sub_f64s(own, simd.add_f64s(product, b));
                *lo = simd.add_f64s(*lo, simd.sub_f64s(lost, rest));
                *hi = s;
            }
            for j in whole..self.hi.len() {
                let product = factor.times(Double(row_hi[j], row_lo[j]));
                let value = Double(self.hi[j], self.lo[j]).minus(product);
                (self.hi[j], self.lo[j]) = (value.0, value.1);
            }
        }
        for (hi, lo) in self.hi.iter_mut().zip(self.lo) {
            let value = Double::of(*hi, *lo);
            (*hi, *lo) = (value.0, value.1);
        }
    }
}

/// Divides a row by the square root of its first value.
struct Normalize<'a>(&'a mut [f64], &'a mut [f64]);

impl WithSimd for Normalize<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let root = Double(self.0[0], self.1[0]).sqrt();
        Scale(&mut *self.0, &mut *self.1, root.inverse()).with_simd(simd);
        (self.0[0], self.1[0]) = (root.0, root.1);
    }
}

/// Multiplies a row by a number.
struct Scale<'a>(&'a mut [f64], &'a mut [f64], Double);

impl WithSimd for Scale<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _: S) {
        for (hi, lo) in self.0.iter_mut().zip(self.1) {
            let value = Double(*hi, *lo).times(self.2);
            (*hi, *lo) = (value.0, value.1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn product_panels_share_an_aligned_window_across_stripes() {
        let mut storage = Vec::new();
        assert!(aligned_blocks(&mut storage, 0).is_empty());
        for count in [1, PANEL, 102 * DEPTH, 3 * 102 * DEPTH] {
            let blocks = aligned_blocks(&mut storage, count);
            assert_eq!(blocks.len(), count);
            assert!(blocks.iter().all(|b| b.as_ptr().align_offset(64) == 0));
            let ptr = blocks.as_ptr();
            assert_eq!(aligned_blocks(&mut storage, count).as_ptr(), ptr);
        }
    }

    /// Uneven groups, some with one or two rows, with a dummy and a slope each, a second factor, and
    /// regressors that are constant within groups or almost collinear.
    fn grouped_design(seed: u64) -> (Vec<Vec<f64>>, Option<Vec<f64>>, String) {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut uniform = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let n = [300, 700, 1_500][(uniform() * 3.0) as usize];
        let groups = 24 + (uniform() * 40.0) as usize;
        let skew = 1.0 + 3.0 * uniform();
        let group: Vec<usize> = (0..n)
            .map(|_| (uniform().powf(skew) * groups as f64) as usize)
            .collect();
        let periods = 12 + (uniform() * 8.0) as usize;
        let period: Vec<usize> = (0..n)
            .map(|_| (uniform() * periods as f64) as usize)
            .collect();
        let level = [0.0, 0.0, 2_000.0][(uniform() * 3.0) as usize];
        let x: Vec<f64> = (0..n).map(|_| level + uniform() * 8.0 - 4.0).collect();
        let of_group = |f: &dyn Fn(usize) -> f64| group.iter().map(|&g| f(g)).collect::<Vec<f64>>();
        let dummies = |of: &[usize], levels: usize, first: usize, value: Option<&[f64]>| {
            let column = |level: usize| {
                let values = of.iter().enumerate().map(|(row, &own)| {
                    let value = value.map_or(1.0, |value| value[row]);
                    if own == level { value } else { 0.0 }
                });
                values.collect::<Vec<f64>>()
            };
            (first..levels).map(column).collect::<Vec<_>>()
        };
        let mut terms: Vec<Vec<Vec<f64>>> = Vec::new();
        let mut label = format!("seed {seed}, {n} rows, {groups} groups");
        let first = usize::from(uniform() < 0.8);
        terms.push(dummies(&group, groups, first, None));
        for kind in 0..9 {
            if uniform() < 0.7 {
                continue;
            }
            label += &format!(" {kind}");
            terms.push(match kind {
                0 => dummies(&group, groups, first, Some(&x)),
                1 | 2 => dummies(&period, periods, 1, None),
                3 => vec![x.clone()],
                4 => vec![of_group(&|g| (g % 7) as f64)],
                5 => vec![
                    of_group(&|g| (g as f64).sin()),
                    of_group(&|g| (g * g) as f64),
                ],
                6 => {
                    let size = 10f64.powf(-5.0 * uniform());
                    vec![x.iter().map(|x| 2.0 * x + size * uniform()).collect()]
                }
                7 => dummies(
                    &of_group(&|g| (g / 5) as f64)
                        .iter()
                        .map(|&s| s as usize)
                        .collect::<Vec<_>>(),
                    groups / 5,
                    0,
                    None,
                ),
                _ => vec![(0..n).map(|_| uniform()).collect(), vec![0.0; n]],
            });
        }
        if uniform() < 0.5 {
            let last = terms.pop().expect("a term");
            terms.insert(0, last);
        }
        let weights = match (uniform() * 3.0) as usize {
            0 => Some((0..n).map(|_| (uniform() * 4.0).floor()).collect()),
            1 => Some((0..n).map(|_| uniform() + 1e-3).collect()),
            _ => None,
        };
        let mut cols = terms.concat();
        cols.push(
            (0..n)
                .map(|row| x[row] / 9.0 + (group[row] % 5) as f64 + uniform())
                .collect(),
        );
        (cols, weights, label)
    }

    /// Columns that go first in blocks must give the regression, and omit the regressors, of columns in
    /// their order.
    #[test]
    fn blocks_give_the_factor_of_columns_in_their_order() {
        faer::set_global_parallelism(faer::Par::Seq);
        let cancel = CancelToken::new();
        let designs = std::env::var("SCREEN_DESIGNS").map_or(300, |n| n.parse().expect("a number"));
        let (mut taken, mut with_omitted, mut in_order_only) = (0_u64, 0_u64, 0);
        for seed in 0..designs {
            let (stored, weights, label) = grouped_design(seed);
            let cols: Vec<&[f64]> = stored.iter().map(Vec::as_slice).collect();
            let m = cols.len() - 1;
            for setting in 0..4 {
                let centered = setting & 1 == 0;
                let weights = weights.as_deref().filter(|_| setting & 2 == 0);
                let label = format!("{label}, setting {setting}");
                let design = Design::new(&cols, weights, centered, 1);
                let factor = |min_listed: usize| {
                    let sums = design.products(1, &cancel).expect("not cancelled");
                    design.factor(sums.expect("products"), m, Some(1e-8), min_listed)
                };
                let (Some(blocks), in_order) = (factor(0), factor(usize::MAX)) else {
                    continue;
                };
                if blocks.triangle().is_some() {
                    in_order_only += 1;
                    continue;
                }
                let in_order = in_order.unwrap_or_else(|| panic!("{label}: only in blocks"));
                assert_eq!(blocks.kept, in_order.kept, "{label}");
                taken += 1;
                with_omitted += u64::from(blocks.kept.len() < m);

                let (one, other) = (blocks.inverse_products(), in_order.inverse_products());
                let k = blocks.kept.len();
                let growth = (0..k).map(|i| other[(i, i)] * in_order.squares[in_order.kept[i]]);
                let near = 1e-14 * growth.fold(1e2, f64::max);
                for i in 0..k {
                    for j in 0..k {
                        let size = (other[(i, i)] * other[(j, j)]).sqrt();
                        let off = (one[(i, j)] - other[(i, j)]).abs() / size;
                        assert!(off < near, "{label}: element {i}, {j} is off by {off:e}");
                    }
                    let left = blocks.left()[i] * other[(i, i)];
                    assert!((left - 1.0).abs() < near, "{label}: {left} is left of {i}");
                }
                let rest = (
                    blocks.rest(m).expect("a rest"),
                    in_order.rest(m).expect("a rest"),
                );
                assert!((rest.0 / rest.1 - 1.0).abs() < near, "{label}: {rest:?}");
                let (b, other_b) = (blocks.coefficients(m), in_order.coefficients(m));
                for (i, (b, other_b)) in b.iter().zip(&other_b).enumerate() {
                    let off = (b - other_b).abs() / (other[(i, i)] * rest.1).sqrt();
                    assert!(off < near, "{label}: coefficient {i} is off by {off:e}");
                }
            }
        }
        println!("{taken} in blocks, {with_omitted} omit, {in_order_only} only in order");
        assert!(
            taken > designs && with_omitted > designs / 3,
            "{taken}, {with_omitted}"
        );
    }

    /// The browser must give the numbers of the other programs: with columns in lists or not, with
    /// weights that are whole numbers or not, and for sizes that [`fused`] does not take.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_stand_in_gives_the_same_bits() {
        if !has_fused_instructions() {
            return;
        }
        faer::set_global_parallelism(faer::Par::Seq);
        let cancel = CancelToken::new();
        let designs = std::env::var("SCREEN_DESIGNS").map_or(60, |n| n.parse().expect("a number"));
        let (mut factors, mut in_blocks, mut plain) = (0_u64, 0, 0);
        for seed in 0..designs {
            let (mut cols, weights, label) = grouped_design(seed);
            // Without lists, the sums are not in double-double.
            if seed % 4 == 1 {
                cols.retain(|column| {
                    column.iter().filter(|v| **v != 0.0).count() * 2 > column.len()
                });
                let squares = cols.concat().iter().map(|v| v * v).collect::<Vec<_>>();
                cols.extend(squares.chunks_exact(cols[0].len()).map(<[f64]>::to_vec));
                let last = cols.len() / 2 - 1;
                cols.rotate_left(last + 1);
            }
            let sizes = [1.0, 1e-40, 1e-90, 1e95];
            for (j, column) in cols.iter_mut().enumerate().filter(|_| seed % 4 == 2) {
                column.iter_mut().for_each(|v| *v *= sizes[j % sizes.len()]);
            }
            // Single rows that `fused` does not take, among others that it does.
            for column in cols.iter_mut().filter(|_| seed % 4 == 3) {
                column
                    .iter_mut()
                    .skip(300)
                    .step_by(997)
                    .for_each(|v| *v *= 1e-140);
            }
            let cols: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
            let m = cols.len() - 1;
            for setting in 0..8 {
                let label = format!("{label}, setting {setting}");
                let weights = weights.as_deref().filter(|_| setting & 2 == 0);
                let design = Design::new(&cols, weights, setting & 1 == 0, 1);
                type Numbers = (Vec<f64>, Option<(Vec<usize>, Vec<f64>)>);
                let mut numbers = |stands_in: bool| -> Numbers {
                    STANDS_IN.set(stands_in);
                    let sums = design.products(1, &cancel).expect("not cancelled");
                    let sums = sums.expect("products");
                    // The loops here also fill some places below the diagonal.
                    let above = |at: &usize| at / sums.p <= at % sums.p;
                    let products = (0..sums.p * sums.p).filter(above);
                    let products: Vec<f64> =
                        products.flat_map(|at| [sums.hi[at], sums.lo[at]]).collect();
                    let min_listed = if setting & 4 == 0 { 0 } else { usize::MAX };
                    let factor = design
                        .factor(sums, m, Some(1e-8), min_listed)
                        .map(|factor| {
                            in_blocks += u64::from(factor.triangle().is_none());
                            let inverse = factor.inverse_products();
                            let mut all: Vec<f64> =
                                inverse.col_iter().flat_map(|c| c.iter()).copied().collect();
                            all.extend(factor.coefficients(m));
                            all.extend(factor.left());
                            all.extend(factor.means());
                            all.extend(factor.rest(m));
                            (factor.kept, all)
                        });
                    STANDS_IN.set(false);
                    (products, factor)
                };
                let (want, got) = (numbers(false), numbers(true));
                let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert!(bits(&want.0) == bits(&got.0), "{label}: other products");
                factors += u64::from(want.1.is_some());
                plain += u64::from(want.1.is_some() && !design.double);
                let bits = |(kept, all): (Vec<usize>, Vec<f64>)| (kept, bits(&all));
                assert!(
                    want.1.map(bits) == got.1.map(bits),
                    "{label}: another factor"
                );
            }
        }
        println!("{factors} factors, {in_blocks} in blocks, {plain} with plain sums");
        assert!(
            in_blocks > designs && plain > designs / 4,
            "{in_blocks}, {plain}"
        );
    }

    /// Two columns with the correlation `c` have the eigenvalues `1 + c` and `1 - c`, with the vectors
    /// `(1, 1)` and `(1, -1)`. Of two such pairs, the one that grows more is at right angles to
    /// `(1, 1, 1, 1)`.
    #[test]
    fn the_growth_is_found_in_every_direction() {
        for (first, second, want) in [
            (-0.999, 0.9999, 1e4),
            (0.9999, -0.999, 1e4),
            (0.0, 0.5, 2.0),
        ] {
            let mut inverse = [0.0; 16];
            for (at, c) in [(0, first), (2, second)] {
                let rest = (1.0_f64 - c * c).sqrt();
                inverse[at * 5] = 1.0 / 4.0;
                inverse[at * 5 + 1] = -c / rest / 4.0;
                inverse[at * 5 + 5] = 1.0 / rest / 9.0;
            }
            let found = growth(&inverse, &[0, 1, 2, 3], &[16.0, 81.0, 16.0, 81.0]);
            assert!(
                (found / want - 1.0).abs() < 1e-3,
                "{first} {second}: {found}"
            );
        }
        assert!(growth(&[f64::NAN], &[0], &[1.0]).is_nan());
        assert_eq!(growth(&[], &[], &[]), 0.0);
    }
}
