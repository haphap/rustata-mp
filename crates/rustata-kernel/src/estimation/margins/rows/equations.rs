//! The sums of margins after models with several outcomes or equations.
//!
//! The coefficients enter such a prediction through a few numbers of each row: the linear predictions
//! of the equations, and the parameters beside them ([`Equations`]). Its derivatives in the
//! coefficients are those in these numbers, times the columns of the design. The margins of all
//! outcomes at the same values of the covariates have the same rows of the design, so a [`Bundle`]
//! goes over them once.
//!
//! As in [`super`], every sum adds up its rows in their order, and only columns that can differ from
//! zero are looked at. Whatever is not finite is left to the loops over all columns.
//!
//! The predictions of a block of rows are made side by side, one number of them after the other
//! ([`Predicted`]). The sums need the numbers of one row side by side ([`Points::set_rows`]).

use std::collections::HashMap;
use std::ops::Range;

use faer::traits::pulp::{Arch, Simd, WithSimd};

use super::super::{DerivKind, DesignPlan, LogCheck, PlanTerm};
use super::{
    BLOCK, Block, Columns, Group, Part, Quantity, SHARED_WORK, Sample, ShortRows, Summand,
    place_known,
};

/// Rows times coefficients from which it pays to group the columns.
const SMALLEST_TABLE: usize = 256;
/// The time that a row of a bundle takes, compared with a pass over a row in [`SHARED_WORK`].
const PASSES: usize = 8;

/// One linear prediction.
#[derive(Clone)]
pub(in super::super) struct Equation {
    /// Its columns of the design.
    pub columns: Range<usize>,
    /// Where its coefficients start in `e(b)`.
    pub start: usize,
}

/// The same number of each row of a block.
pub(in super::super) type OfRows = [f64; BLOCK];

/// What the predictions of a block of rows are made from, beside the coefficients.
pub(in super::super) struct Indices<'a> {
    /// The linear predictions without the offsets.
    pub linear: &'a [OfRows],
    /// Their slopes along the variable of `dydx()`.
    pub along: Option<&'a [OfRows]>,
    pub offsets: &'a [OfRows; 2],
}

/// `n` predictions of a block of rows.
pub(in super::super) struct Predicted {
    pub y: Vec<OfRows>,
    /// The derivatives of prediction `a`: `i * n + a` is that in the linear prediction `i` or, behind
    /// those, in a parameter.
    pub first: Vec<OfRows>,
    /// The slopes along the variable of `dydx()`, and their derivatives. Empty without slopes.
    pub slope: Vec<OfRows>,
    pub second: Vec<OfRows>,
}

/// What `eyex()` and `eydx()` do at a row whose prediction is not positive.
#[derive(Clone, Copy, PartialEq)]
pub(in super::super) enum NoLogarithm {
    /// Notes it and leaves out the row, if the prediction is 0 or missing.
    LeavesOut,
    /// Only notes it.
    Notes,
    /// Something else: that is left to the loop over all columns.
    IsOdd,
}

/// Predictions that depend on the coefficients through a few numbers.
pub(in super::super) trait Equations: Send + Sync {
    /// Whether a slope is multiplied by the weight first and then by `x`, or the other way around.
    const WEIGHT_FIRST: bool;

    /// `e(b)`.
    fn coefficients(&self) -> &[f64];
    /// The linear predictions. All of them have the same columns, or each has columns of its own.
    fn equations(&self) -> Vec<Equation>;
    /// Where the parameters start in `e(b)`: they are the rest of it.
    fn parameters(&self) -> usize;
    fn n_predictions(&self) -> usize;
    fn offsets(&self, row: usize) -> [f64; 2];
    fn no_logarithm(&self) -> NoLogarithm;
    /// Whether a prediction depends on the linear prediction `equation`.
    fn uses(&self, _equation: usize) -> bool {
        true
    }
    /// Whether it predicts the same as `other` at the same linear predictions of the same rows.
    fn is_same(&self, other: &Self) -> bool;
    /// The first `n` rows of a block. What `out` does not get stays 0, so that has to be the same in
    /// each call. `scratch` is for whatever it needs, and keeps its memory.
    fn evaluate(&self, n: usize, at: &Indices, out: &mut Predicted, scratch: &mut Vec<OfRows>);
}

impl<M: Equations> Equations for &M {
    const WEIGHT_FIRST: bool = M::WEIGHT_FIRST;

    fn coefficients(&self) -> &[f64] {
        (*self).coefficients()
    }

    fn equations(&self) -> Vec<Equation> {
        (*self).equations()
    }

    fn parameters(&self) -> usize {
        (*self).parameters()
    }

    fn n_predictions(&self) -> usize {
        (*self).n_predictions()
    }

    fn offsets(&self, row: usize) -> [f64; 2] {
        (*self).offsets(row)
    }

    fn no_logarithm(&self) -> NoLogarithm {
        (*self).no_logarithm()
    }

    fn uses(&self, equation: usize) -> bool {
        (*self).uses(equation)
    }

    fn is_same(&self, other: &Self) -> bool {
        std::ptr::eq(*self, *other)
    }

    #[inline(always)]
    fn evaluate(&self, n: usize, at: &Indices, out: &mut Predicted, scratch: &mut Vec<OfRows>) {
        (*self).evaluate(n, at, out, scratch);
    }
}

/// The sums of a [`Bundle`], named as in the loops over all columns.
pub(in super::super) struct BundleSums {
    /// One for each prediction.
    pub sum: Vec<f64>,
    pub jsum: Vec<Vec<f64>>,
    pub wsum: f64,
    pub z1: Vec<f64>,
    pub z0: Vec<f64>,
}

/// Margins that differ only in the prediction, to be added up over `rows`.
pub(in super::super) struct Bundle<'a, M> {
    short: ShortRows<'a>,
    x_term: PlanTerm,
    model: M,
    equations: Vec<Equation>,
    /// Of each group of columns: the equations that have it, and their coefficients at each place.
    of_groups: Vec<(Range<usize>, Vec<f64>)>,
    /// Where the sums of each group are.
    found: Vec<Found>,
    rows: &'a [usize],
    group: usize,
    /// One for each prediction.
    pub log_checks: Vec<LogCheck>,
    /// The value of each row, if somebody wants them. For a single prediction.
    pub recorded: Option<Vec<(usize, f64)>>,
    /// The result of [`super::add_up`]. `None` leaves the margins to the loop over all columns.
    pub sums: Option<BundleSums>,
}

/// Where the sums of a group of columns are.
#[derive(Clone, Copy, PartialEq)]
enum Found {
    Here,
    /// A constant has the sums of an earlier group with the same values.
    In(usize),
    /// They are 0: all of its columns are omitted, or no prediction depends on their equations.
    Nowhere,
}

impl<'a, M: Equations> Bundle<'a, M> {
    /// `None` if the loop over all columns is needed. The plans are new, without a loaded row; `base`
    /// is the base plan of a contrast.
    pub fn new(
        sample: &mut Sample,
        (plan, base): (&DesignPlan, Option<&DesignPlan>),
        model: M,
        b_of_design: &'a [f64],
        (group, rows): (usize, &'a [usize]),
        quantity: Quantity,
        log_checks: Vec<LogCheck>,
    ) -> Option<Self> {
        let b = model.coefficients();
        let is_small = rows.len().saturating_mul(b.len()) < SMALLEST_TABLE;
        if is_small || b.iter().any(|v| !v.is_finite()) {
            return None;
        }
        #[cfg(test)]
        if super::tests::LEAVES_ALL.get() {
            return None;
        }
        let equations = model.equations();
        let starts: Vec<usize> = equations.iter().map(|e| e.columns.start).collect();
        let short = ShortRows::grouped(sample, (plan, base), b_of_design, quantity, &starts)?;
        let mut of_groups = Vec::with_capacity(short.groups.len());
        for group in &short.groups {
            let has_group = |e: &Equation| e.columns.contains(&group.index[0]);
            let from = equations.iter().position(has_group)?;
            let to = equations.iter().rposition(has_group)? + 1;
            let is_omitted = |index: usize| short.is_omitted.get(index).is_none_or(|v| *v);
            let coefficient = |index: usize, e: &Equation| match is_omitted(index) {
                true => 0.0,
                false => b[e.start + index - e.columns.start],
            };
            let of_group = &equations[from..to];
            let places = group.index.iter();
            let coefficients =
                places.flat_map(|&i| of_group.iter().map(move |e| coefficient(i, e)));
            of_groups.push((from..to, coefficients.collect()));
        }
        let mut found: Vec<Found> = Vec::with_capacity(short.groups.len());
        for (g, group) in short.groups.iter().enumerate() {
            let columns = &group.index[..group.index.len() - 1];
            let is_twin = |other: usize| {
                let twin = &short.groups[other];
                found[other] == Found::Here
                    && twin.is_constant()
                    && of_groups[other].0 == of_groups[g].0
                    && twin.constants().eq(group.constants())
            };
            let is_unused = !of_groups[g].0.clone().any(|e| model.uses(e));
            let place = if is_unused || columns.iter().all(|&index| short.is_omitted[index]) {
                Found::Nowhere
            } else if let Some(twin) = (0..g).filter(|_| group.is_constant()).find(|&g| is_twin(g))
            {
                Found::In(twin)
            } else {
                Found::Here
            };
            found.push(place);
        }
        // Its sums tell whether something is not finite.
        let has_sums = |e: usize| {
            let mut groups = of_groups.iter().zip(&found);
            groups.any(|((of, _), found)| of.contains(&e) && *found == Found::Here)
        };
        if !(0..equations.len()).all(|e| has_sums(e) || !model.uses(e)) {
            return None;
        }
        #[cfg(test)]
        super::tests::USED.set(super::tests::USED.get() + 1);
        Some(Self {
            log_checks,
            short,
            x_term: plan.x_term,
            model,
            equations,
            of_groups,
            found,
            rows,
            group,
            recorded: None,
            sums: None,
        })
    }

    /// The linear predictions of the first `n` rows of a block, or their slopes.
    #[inline(always)]
    fn linear(&self, block: &Block, n: usize, values: &[OfRows], out: &mut [OfRows]) {
        out.iter_mut().for_each(|out| out[..n].fill(0.0));
        for (g, (equations, b)) in self.of_groups.iter().enumerate() {
            let (values, size) = (&values[g][..n], equations.len());
            for (at, out) in out[equations.clone()].iter_mut().enumerate() {
                let rows = out[..n].iter_mut().zip(values);
                if self.short.groups[g].factors.is_empty() {
                    let b = b[at];
                    rows.for_each(|(out, value)| *out += value * b);
                } else {
                    for ((out, value), place) in rows.zip(&block.place[g]) {
                        *out += value * b[*place as usize * size + at];
                    }
                }
            }
        }
    }

    /// Put the sums over the rows in their places. `None` if they are not finite.
    fn collect(&self, partial: Partial) -> Option<BundleSums> {
        let Partial {
            sum,
            of_groups,
            of_parameters,
            is_odd,
            ..
        } = partial;
        let (n, width) = (sum.len(), self.model.coefficients().len());
        let mut all = of_groups.iter().flatten().chain(&of_parameters);
        if is_odd || !all.all(|sum| sum.is_finite()) {
            return None;
        }
        let mut jsum = vec![vec![0.0; width]; n];
        for (g, group) in self.short.groups.iter().enumerate() {
            let sums = match self.found[g] {
                Found::Here => &of_groups[g],
                Found::In(twin) => &of_groups[twin],
                Found::Nowhere => continue,
            };
            let equations = &self.equations[self.of_groups[g].0.clone()];
            let places = group
                .index
                .iter()
                .zip(sums.chunks_exact(equations.len() * n));
            for (&index, sums) in places {
                if self.short.is_omitted.get(index).is_none_or(|v| *v) {
                    continue;
                }
                for (equation, sums) in equations.iter().zip(sums.chunks_exact(n)) {
                    let at = equation.start + index - equation.columns.start;
                    for (jsum, sum) in jsum.iter_mut().zip(sums) {
                        jsum[at] = *sum;
                    }
                }
            }
        }
        let parameters = self.model.parameters()..width;
        for (at, sums) in parameters.zip(of_parameters.chunks_exact(n)) {
            for (jsum, sum) in jsum.iter_mut().zip(sums) {
                jsum[at] = *sum;
            }
        }
        let zeros = || vec![0.0; self.short.b.len()];
        Some(BundleSums {
            sum,
            jsum,
            wsum: 0.0,
            z1: zeros(),
            z0: zeros(),
        })
    }
}

/// The predictions of a block of rows.
struct Points {
    linear: Vec<OfRows>,
    offsets: [OfRows; 2],
    columns: Predicted,
    scratch: Vec<OfRows>,
    /// The numbers in `columns`, one row after the other.
    y: Vec<f64>,
    first: Vec<f64>,
    slope: Vec<f64>,
    second: Vec<f64>,
}

impl Points {
    fn new<M: Equations>(model: &M, has_slopes: bool) -> Self {
        let (n_equations, n) = (model.equations().len(), model.n_predictions());
        let n_parameters = model.coefficients().len() - model.parameters();
        let of_slopes = usize::from(has_slopes);
        let width = (n_equations + n_parameters) * n;
        let columns = |size: usize| vec![[0.0; BLOCK]; size];
        let rows = |size: usize| vec![0.0; BLOCK * size];
        Self {
            linear: columns(n_equations),
            offsets: [[0.0; BLOCK]; 2],
            columns: Predicted {
                y: columns(n),
                first: columns(width),
                slope: columns(of_slopes * n),
                second: columns(of_slopes * width),
            },
            scratch: Vec::new(),
            y: rows(n),
            first: rows(width),
            slope: rows(of_slopes * n),
            second: rows(of_slopes * width),
        }
    }

    /// Put the numbers of each of the first `n` rows side by side, the predictions themselves only
    /// if they are needed.
    fn set_rows(&mut self, n: usize, needs_y: bool) {
        let needed: &mut [(&Vec<OfRows>, &mut Vec<f64>)] = &mut [
            (&self.columns.first, &mut self.first),
            (&self.columns.second, &mut self.second),
            (&self.columns.y, &mut self.y),
            (&self.columns.slope, &mut self.slope),
        ];
        for (columns, rows) in &mut needed[..if needs_y { 4 } else { 2 }] {
            let width = columns.len();
            for (k, column) in columns.iter().enumerate() {
                let of_column = rows[k..].iter_mut().step_by(width);
                of_column.zip(&column[..n]).for_each(|(v, of)| *v = *of);
            }
        }
    }

    /// Let prediction `a` of row `i` add nothing to any sum of derivatives. Only its row, not its
    /// column, is for these.
    fn leave_out(&mut self, i: usize, a: usize) {
        let n = self.columns.y.len();
        self.y[i * n + a] = 1.0;
        for rows in [&mut self.first, &mut self.slope, &mut self.second] {
            let width = rows.len() / BLOCK;
            let of_prediction = rows[i * width..][..width].iter_mut().skip(a).step_by(n);
            of_prediction.for_each(|v| *v = 0.0);
        }
    }
}

/// Make the predictions of a loaded block, and those of the base unless they are known.
struct Evaluate<'t, 'a, M> {
    bundle: &'t Bundle<'a, M>,
    block: &'t Block,
    rows: &'t [usize],
    points: &'t mut Points,
    /// For a slope, only its `linear` is used: the slopes of the linear predictions.
    base: &'t mut Points,
    needs_base: bool,
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl<M: Equations> WithSimd for Evaluate<'_, '_, M> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let (bundle, block, n) = (self.bundle, self.block, self.rows.len());
        let is_slope = matches!(bundle.short.quantity, Quantity::Slope(_));
        let is_contrast = matches!(bundle.short.quantity, Quantity::Contrast { .. });
        let needs_base = is_contrast && self.needs_base;
        bundle.linear(block, n, &block.first, &mut self.points.linear);
        if is_slope || needs_base {
            bundle.linear(block, n, &block.second, &mut self.base.linear);
        }
        let along = is_slope.then_some(self.base.linear.as_slice());
        bundle.predict(self.rows, along, self.points);
        if needs_base {
            bundle.predict(self.rows, None, self.base);
        }
    }
}

/// What a row adds to the sums of derivatives.
trait Terms {
    /// Whether a term depends on the prediction itself.
    const NEEDS_Y: bool;

    /// Add what row `i` has for a column with the values `c`: those of the design and of the base
    /// design of a contrast, or of the derivative of the design. The sums `out` are those of the
    /// derivatives in [`Predicted`] from number `k` on, where `a` is the prediction of the first.
    fn add<const L: usize>(&self, i: usize, k: usize, a: usize, c: [f64; 2], out: &mut [f64; L]);
}

/// The numbers of row `i` from number `k` on.
#[inline(always)]
fn lanes<const L: usize>(rows: &[f64], i: usize, k: usize) -> &[f64; L] {
    let width = rows.len() / BLOCK;
    rows[i * width + k..]
        .first_chunk()
        .expect("the numbers of a row")
}

struct OfPredictions<'a> {
    w: &'a OfRows,
    at: &'a Points,
}

impl Terms for OfPredictions<'_> {
    const NEEDS_Y: bool = false;

    #[inline(always)]
    fn add<const L: usize>(
        &self,
        i: usize,
        k: usize,
        _: usize,
        [c, _]: [f64; 2],
        out: &mut [f64; L],
    ) {
        let (w, first) = (self.w[i], lanes::<L>(&self.at.first, i, k));
        for l in 0..L {
            out[l] += w * (first[l] * c);
        }
    }
}

struct OfChanges<'a> {
    w: &'a OfRows,
    at: &'a Points,
    base: &'a Points,
}

impl Terms for OfChanges<'_> {
    const NEEDS_Y: bool = false;

    #[inline(always)]
    fn add<const L: usize>(
        &self,
        i: usize,
        k: usize,
        _: usize,
        [c1, c0]: [f64; 2],
        out: &mut [f64; L],
    ) {
        let first1 = lanes::<L>(&self.at.first, i, k);
        let first0 = lanes::<L>(&self.base.first, i, k);
        let w = self.w[i];
        for l in 0..L {
            out[l] += w * (first1[l] * c1 - first0[l] * c0);
        }
    }
}

/// Of the changes of the logarithm.
struct OfLogChanges<'a>(OfChanges<'a>);

impl Terms for OfLogChanges<'_> {
    const NEEDS_Y: bool = true;

    #[inline(always)]
    fn add<const L: usize>(
        &self,
        i: usize,
        k: usize,
        a: usize,
        [c1, c0]: [f64; 2],
        out: &mut [f64; L],
    ) {
        let Self(OfChanges { w, at, base }) = self;
        let (first1, y1) = (lanes::<L>(&at.first, i, k), lanes::<L>(&at.y, i, a));
        let (first0, y0) = (lanes::<L>(&base.first, i, k), lanes::<L>(&base.y, i, a));
        for l in 0..L {
            out[l] += w[i] * (first1[l] * c1 / y1[l] - first0[l] * c0 / y0[l]);
        }
    }
}

struct OfSlopes<'a> {
    /// What each term is multiplied by, on the left and on the right.
    before: &'a OfRows,
    after: &'a OfRows,
    at: &'a Points,
}

impl Terms for OfSlopes<'_> {
    const NEEDS_Y: bool = false;

    #[inline(always)]
    fn add<const L: usize>(
        &self,
        i: usize,
        k: usize,
        _: usize,
        [c, d]: [f64; 2],
        out: &mut [f64; L],
    ) {
        let first = lanes::<L>(&self.at.first, i, k);
        let second = lanes::<L>(&self.at.second, i, k);
        let (before, after) = (self.before[i], self.after[i]);
        for l in 0..L {
            out[l] += before * (second[l] * c + first[l] * d) * after;
        }
    }
}

/// Of slopes divided by the prediction.
struct OfElasticities<'a> {
    before: &'a OfRows,
    at: &'a Points,
}

impl Terms for OfElasticities<'_> {
    const NEEDS_Y: bool = true;

    #[inline(always)]
    fn add<const L: usize>(
        &self,
        i: usize,
        k: usize,
        a: usize,
        [c, d]: [f64; 2],
        out: &mut [f64; L],
    ) {
        let first = lanes::<L>(&self.at.first, i, k);
        let second = lanes::<L>(&self.at.second, i, k);
        let (y, slope) = (
            lanes::<L>(&self.at.y, i, a),
            lanes::<L>(&self.at.slope, i, a),
        );
        let before = self.before[i];
        for l in 0..L {
            let of_slope = second[l] * c + first[l] * d;
            out[l] += before * (of_slope * y[l] - slope[l] * (first[l] * c)) / (y[l] * y[l]);
        }
    }
}

/// The sums of a [`Bundle`] on the way.
struct Partial {
    block: Block,
    sum: Vec<f64>,
    /// Of each group of columns: for each place, each equation and each prediction.
    of_groups: Vec<Vec<f64>>,
    /// For each parameter and each prediction.
    of_parameters: Vec<f64>,
    /// Something is left to the loop over all columns, and so are all sums.
    is_odd: bool,
}

/// Add the terms of the first `n` rows of a block to all sums of derivatives.
struct AddTerms<'t, T> {
    short: &'t ShortRows<'t>,
    found: &'t [Found],
    of_groups: &'t [(Range<usize>, Vec<f64>)],
    n_equations: usize,
    n: usize,
    terms: T,
    partial: &'t mut Partial,
}

impl<T: Terms> AddTerms<'_, T> {
    /// The terms of columns with the `values`, whose sums are those from number `from` on. `places`
    /// tells the column of each row, unless there is only one.
    #[inline(always)]
    fn columns(
        &self,
        from: usize,
        size: usize,
        (values, places): ([&OfRows; 2], Option<&[u32; BLOCK]>),
        sums: &mut [f64],
    ) {
        let n_predictions = self.partial.sum.len();
        // Sums next to each other are of predictions next to each other, or it does not matter.
        let run = if T::NEEDS_Y { n_predictions } else { size };
        for start in (0..size).step_by(run) {
            let mut a = 0;
            macro_rules! widths {
                ($($lanes:literal)*) => {$(
                    while run - a >= $lanes {
                        let at = [from + start + a, a, start + a];
                        self.lanes::<$lanes>(at, size, (values, places), sums);
                        a += $lanes;
                    }
                )*};
            }
            widths!(16 8 4 2 1);
        }
    }

    /// `L` sums side by side: from number `k` of [`Predicted`] on, of the predictions from `a` on,
    /// and from `at` on among the sums of a column.
    #[inline(always)]
    fn lanes<const L: usize>(
        &self,
        [k, a, at]: [usize; 3],
        size: usize,
        ([first, second], places): ([&OfRows; 2], Option<&[u32; BLOCK]>),
        sums: &mut [f64],
    ) {
        let n = self.n.min(BLOCK);
        if let Some(places) = places {
            for i in 0..n {
                let of_column = &mut sums[places[i] as usize * size + at..];
                let sums = of_column.first_chunk_mut().expect("the sums of a column");
                self.terms.add::<L>(i, k, a, [first[i], second[i]], sums);
            }
        } else {
            let sums = sums[at..].first_chunk_mut().expect("the sums of a column");
            // In registers.
            let mut now = *sums;
            for i in 0..n {
                self.terms
                    .add::<L>(i, k, a, [first[i], second[i]], &mut now);
            }
            *sums = now;
        }
    }
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl<T: Terms> WithSimd for AddTerms<'_, T> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let n_predictions = self.partial.sum.len();
        let mut sums = std::mem::take(&mut self.partial.of_groups);
        for (g, group) in self.short.groups.iter().enumerate() {
            if self.found[g] != Found::Here {
                continue;
            }
            let equations = &self.of_groups[g].0;
            let from = equations.start * n_predictions;
            let block = &self.partial.block;
            let places = (!group.factors.is_empty()).then_some(&block.place[g]);
            let values = ([&block.first[g], &block.second[g]], places);
            self.columns(from, equations.len() * n_predictions, values, &mut sums[g]);
        }
        self.partial.of_groups = sums;
        let mut sums = std::mem::take(&mut self.partial.of_parameters);
        if !sums.is_empty() {
            // A parameter is a constant of the design, and none of its derivative.
            let is_contrast = matches!(self.short.quantity, Quantity::Contrast { .. });
            let (one, other) = ([1.0; BLOCK], [f64::from(u8::from(is_contrast)); BLOCK]);
            let from = self.n_equations * n_predictions;
            self.columns(from, sums.len(), ([&one, &other], None), &mut sums);
        }
        self.partial.of_parameters = sums;
    }
}

/// `sums += terms` for the first `n` rows of a block.
fn add_rows(terms: &[OfRows], n: usize, sums: &mut [f64]) {
    let (of_four, others) = terms.as_chunks::<4>();
    let (sums_of_four, other_sums) = sums.as_chunks_mut::<4>();
    for ([a, b, c, d], sums) in of_four.iter().zip(sums_of_four) {
        let mut now = *sums;
        for i in 0..n.min(BLOCK) {
            now = [now[0] + a[i], now[1] + b[i], now[2] + c[i], now[3] + d[i]];
        }
        *sums = now;
    }
    for (terms, sum) in others.iter().zip(other_sums) {
        terms[..n].iter().for_each(|term| *sum += term);
    }
}

/// Bundles over the same rows. If there are several, they are contrasts with the same base, whose
/// predictions are made once.
pub(in super::super) struct Together<'t, 'a, M>(Vec<&'t mut Bundle<'a, M>>);

/// The base of a contrast: its `over()` group, and the columns with their numbers in the design.
type Base = (usize, Vec<(Vec<usize>, Columns)>);

/// All `bundles`, those with the same base together. No thread waits for another one, so there are
/// as many parts of a large group as `threads`.
pub(in super::super) fn together<'t, 'a, M: Equations>(
    bundles: impl IntoIterator<Item = &'t mut Bundle<'a, M>>,
    threads: usize,
) -> Vec<Together<'t, 'a, M>> {
    let mut all: Vec<Together<M>> = Vec::new();
    let mut by_base: HashMap<Base, usize> = HashMap::new();
    for bundle in bundles {
        if !matches!(bundle.short.quantity, Quantity::Contrast { .. }) {
            all.push(Together(vec![bundle]));
            continue;
        }
        let columns = |g: &Group| (g.index.clone(), Columns::of(bundle.group, g, Part::Second));
        let mut base: Vec<(Vec<usize>, Columns)> =
            bundle.short.groups.iter().map(columns).collect();
        base.retain(|(_, columns)| !columns.is_zero());
        let at = *by_base.entry((bundle.group, base)).or_insert(all.len());
        match all.get_mut(at) {
            Some(Together(others)) if others[0].model.is_same(&bundle.model) => {
                others.push(bundle);
            }
            _ => all.push(Together(vec![bundle])),
        }
    }
    let mut parts = Vec::with_capacity(all.len());
    for Together(mut bundles) in all {
        let is_much = PASSES * bundles.len() * bundles[0].rows.len() >= SHARED_WORK;
        let n_parts = if is_much { threads.max(1) } else { 1 };
        let size = bundles.len().div_ceil(n_parts);
        while bundles.len() > size {
            let rest = bundles.split_off(size);
            parts.push(Together(std::mem::replace(&mut bundles, rest)));
        }
        parts.push(Together(bundles));
    }
    parts
}

impl<'a, M: Equations> Summand<'a> for Together<'_, 'a, M> {
    fn rows(&self) -> (usize, &'a [usize]) {
        (self.0[0].group, self.0[0].rows)
    }

    fn work(&self) -> usize {
        let of_bundles = self.0.iter().map(|bundle| bundle.rows.len());
        PASSES.saturating_mul(of_bundles.sum())
    }

    fn all_columns(&self) -> Vec<Columns> {
        self.0.iter().flat_map(|bundle| bundle.columns()).collect()
    }

    fn take_known(&mut self, known: &HashMap<Columns, Vec<f64>>) {
        for bundle in &mut self.0 {
            bundle.take_known(known);
        }
    }

    fn add_up_rows(&mut self, sample: &Sample) {
        let Self(bundles) = self;
        let quantity = bundles[0].short.quantity;
        let is_slope = matches!(quantity, Quantity::Slope(_));
        let has_second = quantity != Quantity::Prediction;
        let mut points = Points::new(&bundles[0].model, is_slope);
        let mut base = Points::new(&bundles[0].model, false);
        let mut partials: Vec<Partial> = bundles.iter().map(|bundle| bundle.partial()).collect();
        let mut terms = vec![[0.0; BLOCK]; points.columns.y.len()];
        for rows in bundles[0].rows.chunks(BLOCK) {
            if partials.iter().all(|partial| partial.is_odd) {
                break;
            }
            let mut w = [0.0; BLOCK];
            sample.weights(rows, &mut w);
            for (at, (bundle, partial)) in bundles.iter_mut().zip(&mut partials).enumerate() {
                let needed = [true, has_second];
                bundle.short.load(sample, rows, needed, &mut partial.block);
                Arch::new().dispatch(Evaluate {
                    bundle,
                    block: &partial.block,
                    rows,
                    points: &mut points,
                    base: &mut base,
                    needs_base: at == 0,
                });
                if at == 0 {
                    base.set_rows(rows.len(), true);
                }
                bundle.add_block(
                    sample,
                    (rows, &w),
                    [&mut points, &mut base],
                    partial,
                    &mut terms,
                );
            }
        }
        for (bundle, partial) in bundles.iter_mut().zip(partials) {
            bundle.sums = bundle.collect(partial);
        }
    }
}

impl<M: Equations> Bundle<'_, M> {
    /// The parts of the design whose sums are `z1` and, for a contrast, `z0`.
    fn parts(&self) -> impl Iterator<Item = Part> + use<M> {
        let is_contrast = matches!(self.short.quantity, Quantity::Contrast { .. });
        [Some(Part::First), is_contrast.then_some(Part::Second)]
            .into_iter()
            .flatten()
    }

    fn columns(&self) -> Vec<Columns> {
        let mut all = vec![Columns::ones(self.group)];
        for part in self.parts() {
            let groups = self.short.groups.iter();
            all.extend(groups.map(|g| Columns::of(self.group, g, part)));
        }
        all.retain(|columns| !columns.is_zero());
        all
    }

    fn take_known(&mut self, known: &HashMap<Columns, Vec<f64>>) {
        let Some(mut sums) = self.sums.take() else {
            return;
        };
        sums.wsum = known[&Columns::ones(self.group)][0];
        for (part, out) in self.parts().zip([&mut sums.z1, &mut sums.z0]) {
            place_known(known, (self.group, &self.short, part), out);
        }
        self.sums = Some(sums);
    }

    fn partial(&self) -> Partial {
        let n = self.log_checks.len();
        let sums_of = |((equations, _), group): (&(Range<usize>, _), &Group)| {
            vec![0.0; group.index.len() * equations.len() * n]
        };
        let groups = self.of_groups.iter().zip(&self.short.groups);
        let n_parameters = self.model.coefficients().len() - self.model.parameters();
        Partial {
            block: self.short.block(),
            sum: vec![0.0; n],
            of_groups: groups.map(sums_of).collect(),
            of_parameters: vec![0.0; n_parameters * n],
            is_odd: false,
        }
    }

    /// Make the predictions of `rows` at their linear predictions.
    #[inline(always)]
    fn predict(&self, rows: &[usize], along: Option<&[OfRows]>, points: &mut Points) {
        let [first, second] = &mut points.offsets;
        for ((first, second), &row) in first.iter_mut().zip(second).zip(rows) {
            [*first, *second] = self.model.offsets(row);
        }
        let is_same = |offsets: &OfRows| {
            let mut of_rows = offsets[..rows.len()].iter();
            of_rows.all(|v| v.to_bits() == offsets[0].to_bits())
        };
        // At fixed values of the covariates, all rows are the same.
        let is_fixed = self.short.groups.iter().all(Group::is_constant);
        let is_one = is_fixed && points.offsets.iter().all(is_same);
        let at = Indices {
            linear: &points.linear,
            along,
            offsets: &points.offsets,
        };
        let n = if is_one { 1 } else { rows.len() };
        let out = &mut points.columns;
        self.model.evaluate(n, &at, out, &mut points.scratch);
        if is_one {
            for columns in [&mut out.y, &mut out.first, &mut out.slope, &mut out.second] {
                columns
                    .iter_mut()
                    .for_each(|column| *column = [column[0]; BLOCK]);
            }
        }
    }

    /// Add up the predictions of a block.
    fn add_block(
        &mut self,
        sample: &Sample,
        (rows, w): (&[usize], &OfRows),
        [at, base]: [&mut Points; 2],
        partial: &mut Partial,
        terms: &mut [OfRows],
    ) {
        let n = rows.len();
        // Rows and predictions without a logarithm. They add nothing.
        let mut left_out: Vec<(usize, usize)> = Vec::new();
        macro_rules! add {
            ($terms:expr) => {{
                let terms = $terms;
                Arch::new().dispatch(AddTerms {
                    short: &self.short,
                    found: &self.found,
                    of_groups: &self.of_groups,
                    n_equations: self.equations.len(),
                    n,
                    terms,
                    partial,
                })
            }};
        }
        match self.short.quantity {
            Quantity::Prediction => {
                for (terms, y) in terms.iter_mut().zip(&at.columns.y) {
                    for (term, (w, y)) in terms[..n].iter_mut().zip(w.iter().zip(y)) {
                        *term = w * y;
                    }
                }
                if let Some(recorded) = &mut self.recorded {
                    recorded.extend(rows.iter().copied().zip(at.columns.y[0]));
                }
                add_rows(terms, n, &mut partial.sum);
                at.set_rows(n, false);
                add!(OfPredictions { w, at });
            }
            Quantity::Contrast { of_log } => {
                for (a, terms) in terms.iter_mut().enumerate() {
                    for (i, &row) in rows.iter().enumerate() {
                        let (y1, y0) = (at.columns.y[a][i], base.columns.y[a][i]);
                        let value = if !of_log {
                            y1 - y0
                        } else if self.log_checks[a].contrast(y1, y0) {
                            y1.ln() - y0.ln()
                        } else {
                            terms[i] = 0.0;
                            left_out.push((i, a));
                            continue;
                        };
                        terms[i] = w[i] * value;
                        if let Some(recorded) = &mut self.recorded {
                            recorded.push((row, value));
                        }
                    }
                }
                add_rows(terms, n, &mut partial.sum);
                at.set_rows(n, of_log);
                for &(i, a) in &left_out {
                    at.leave_out(i, a);
                    base.leave_out(i, a);
                }
                let changes = OfChanges { w, at, base };
                if of_log {
                    add!(OfLogChanges(changes));
                } else {
                    add!(changes);
                }
                if !left_out.is_empty() {
                    // Other contrasts have the same base.
                    base.set_rows(n, true);
                }
            }
            Quantity::Slope(kind) => {
                let mut x = [1.0; BLOCK];
                match self.x_term {
                    _ if kind == DerivKind::Eydx => {}
                    PlanTerm::Cell(slot) => sample.read(slot, rows, &mut x[..n], |x, v| *x = v),
                    PlanTerm::Const(v) => x = [v; BLOCK],
                    PlanTerm::Level { .. } => unreachable!("not in short rows"),
                }
                let is_log = matches!(kind, DerivKind::Eydx | DerivKind::Eyex);
                let (mut before, mut after) = ([0.0; BLOCK], [1.0; BLOCK]);
                for (i, w) in w[..n].iter().enumerate() {
                    (before[i], after[i]) = match kind {
                        DerivKind::Dydx => (*w, 1.0),
                        DerivKind::Dyex if !M::WEIGHT_FIRST => (*w, x[i]),
                        _ => (w * x[i], 1.0),
                    };
                }
                for (a, terms) in terms.iter_mut().enumerate() {
                    for (i, &row) in rows.iter().enumerate() {
                        let (y, slope) = (at.columns.y[a][i], at.columns.slope[a][i]);
                        if is_log {
                            match self.model.no_logarithm() {
                                NoLogarithm::LeavesOut => {
                                    self.log_checks[a].slope(y);
                                    if !(y * y > 0.0 && y.is_finite()) {
                                        terms[i] = 0.0;
                                        left_out.push((i, a));
                                        continue;
                                    }
                                }
                                NoLogarithm::Notes => self.log_checks[a].slope(y),
                                NoLogarithm::IsOdd => {
                                    partial.is_odd |= !(y > 0.0 && y.is_finite());
                                }
                            }
                        }
                        terms[i] = match (kind, M::WEIGHT_FIRST) {
                            (DerivKind::Dydx, _) => w[i] * slope,
                            (DerivKind::Dyex, true) => before[i] * slope,
                            (DerivKind::Dyex, false) => w[i] * (slope * x[i]),
                            (_, true) => before[i] * slope / y,
                            (_, false) => w[i] * (x[i] * slope / y),
                        };
                        if let Some(recorded) = &mut self.recorded {
                            let value = match kind {
                                DerivKind::Dydx => slope,
                                DerivKind::Dyex => slope * x[i],
                                DerivKind::Eydx | DerivKind::Eyex => x[i] * slope / y,
                            };
                            recorded.push((row, value));
                        }
                    }
                }
                add_rows(terms, n, &mut partial.sum);
                at.set_rows(n, is_log);
                left_out.iter().for_each(|&(i, a)| at.leave_out(i, a));
                let (before, after) = (&before, &after);
                if is_log {
                    add!(OfElasticities { before, at });
                } else {
                    add!(OfSlopes { before, after, at });
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{USED, results, session_of};

    const DATA: &str = "
gen double z = rnormal()
gen byte o = 1 + (y > 3) + (y > 4) + (y > 6.2)
gen byte m = 1 + int(3 * runiform()) + (y > 6.2)
gen byte b2 = x + z + rnormal() > .5
gen byte sel = z + rnormal() > -.8
";

    const ALL: &str = "margins g
margins, dydx(*)
margins, dydx(x g) at(z = (0 1) x = 1)
margins h, over(b2) atmeans
margins r.h, dydx(x)
margins, eyex(x)
margins, dyex(x)
margins, eydx(x h)
margins, dydx(x g h) vce(unconditional)
margins h if z > 0 [aw = w]";

    /// After every model with several outcomes or equations, on one thread and on four.
    #[test]
    fn bundles_have_the_bits_of_the_loops_over_all_columns() {
        let fits = [
            (
                "ologit o x z i.g i.h [pw = w], offset(off)",
                "outcome(4)",
                "xb",
            ),
            ("oprobit o c.x##i.h i.g z", "outcome(1)", "xb"),
            (
                "mlogit m c.x##i.h i.g z, vce(cluster id)",
                "outcome(4)",
                "xb outcome(3)",
            ),
            ("mlogit m x z i.g ib2.h, baseoutcome(2)", "", "outcome(1)"),
            (
                "mprobit m x z i.h, intpoints(5) iterate(3)",
                "outcome(2)",
                "xb outcome(3)",
            ),
            (
                "zinb c x i.g i.h, inflate(z i.h, offset(off)) iterate(8)",
                "pr(1, 2)",
                "equation(inflate)",
            ),
            ("biprobit d b2 x z i.g i.h, iterate(5)", "p10", "pcond1"),
            (
                "biprobit (d = x i.h z) (b2 = x i.g), iterate(5)",
                "p11",
                "xb2",
            ),
            (
                "heckman y x i.g i.h, select(sel = z x i.h) iterate(5)",
                "ycond",
                "psel",
            ),
            (
                "heckprobit d x i.g i.h, select(sel = z x) iterate(5)",
                "pmargin",
                "psel",
            ),
            (
                "etregress y x z i.h i.g, treat(b2 = z i.h) iterate(5)",
                "yctrt",
                "xbtrt",
            ),
        ];
        let mut session = session_of(500);
        session.run_script(DATA).expect("the outcomes");
        let (mut n_used, mut n_all, mut left) = (0, 0, Vec::new());
        for (fit, one, other) in fits {
            session.run_script(fit).expect(fit);
            let of_two = format!("margins h, predict({one}) predict({other})");
            let of_slope = format!("margins, dydx(x h) predict({other})");
            for command in ALL.lines().chain([&of_two[..], &of_slope]) {
                let used = USED.get();
                let threads = |n: usize| format!("quietly set processors {n}");
                session.run_script(&threads(4)).expect("4 processors");
                let four = results(&mut session, command, false);
                let is_used = USED.get() > used;
                session.run_script(&threads(1)).expect("1 processor");
                let single = results(&mut session, command, false);
                let all_columns = results(&mut session, command, true);
                assert_eq!(four, all_columns, "{fit}: {command}");
                assert_eq!(single, all_columns, "{fit}: {command}");
                n_all += 1;
                n_used += usize::from(is_used);
                if !is_used {
                    left.push(format!("{fit}: {command}: {}", &four[..four.len().min(90)]));
                }
            }
        }
        assert!(n_used > 100, "{n_used} of {n_all}, not {left:#?}");
    }
}
