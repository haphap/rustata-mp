//! Numbers that a likelihood needs for each row, computed for a block of rows at a time and by
//! several threads.
//!
//! Sums over rows depend on their order. So one thread adds up what the others computed, row after
//! row, and every number of threads gives the same bits.

use std::ops::Range;
use std::sync::{Mutex, MutexGuard};

use faer::traits::pulp::{Arch, Simd, WithSimd};

use crate::estimation::design_rows::DesignRows;
use crate::estimation::ml_common::{MlDerivs, MlProblem, VceSpec};
use crate::estimation::ordered_products::{Cells, FEW_COLS};
use crate::parallel::for_each_task;

/// Rows of a block, so few that all their numbers stay in the first cache.
pub(crate) const ROWS: usize = 256;

/// `K` numbers for each row of a block.
pub(crate) type Block<const K: usize> = [[f64; ROWS]; K];

/// Blocks that one thread takes at a time.
const BLOCKS: usize = 16;

/// Calls `compute` for each block of `0..rows`, and `take` with the results, on this thread and in
/// row order.
///
/// `compute` tells how many rows come before the first one without a likelihood. `take` gets only
/// these, nothing comes after them, and the result is `false`.
pub(crate) fn in_row_order<const K: usize>(
    rows: usize,
    threads: usize,
    compute: impl Fn(Range<usize>, &mut Block<K>) -> usize + Sync,
    mut take: impl FnMut(Range<usize>, &Block<K>),
) -> bool {
    let block_at = |start: usize| start..rows.min(start + ROWS);
    if threads <= 1 || rows <= ROWS * BLOCKS {
        let mut block = [[0.0; ROWS]; K];
        for start in (0..rows).step_by(ROWS) {
            let own = block_at(start);
            let good = compute(own.clone(), &mut block);
            take(start..start + good, &block);
            if good < own.len() {
                return false;
            }
        }
        return true;
    }
    // So few blocks at a time that they stay in the caches.
    let at_once = (2 * threads * BLOCKS).min(rows.div_ceil(ROWS));
    let mut blocks = vec![(0, [[0.0; ROWS]; K]); at_once];
    for start in (0..rows).step_by(at_once * ROWS) {
        let blocks = &mut blocks[..at_once.min((rows - start).div_ceil(ROWS))];
        let tasks = blocks.chunks_mut(BLOCKS).enumerate().collect();
        for_each_task(threads, tasks, |(task, blocks): (usize, &mut [_])| {
            for (k, (good, block)) in blocks.iter_mut().enumerate() {
                *good = compute(block_at(start + (task * BLOCKS + k) * ROWS), block);
            }
        });
        for (k, (good, block)) in blocks.iter().enumerate() {
            let own = block_at(start + k * ROWS);
            take(own.start..own.start + good, block);
            if *good < own.len() {
                return false;
            }
        }
    }
    true
}

/// The derivatives `D` at the end of a step.
///
/// An optimizer asks for the likelihood there, and nearly always for the derivatives right after it: the
/// first likelihood after some derivatives comes from both together. Where the step before was cut, this
/// one is likely to be cut, too. Then the likelihood is computed alone, so that a fit that never
/// settles does not pay for derivatives that nobody reads.
///
/// The likelihood found with the derivatives must have the bits of the one without them.
pub(crate) struct Ahead<D> {
    /// The coefficients of the first likelihood since the last derivatives.
    first: Option<Vec<f64>>,
    /// The likelihood and the derivatives at `first`, if they are known already.
    known: Option<(f64, D)>,
    /// Whether the last derivatives were those at `first`.
    whole_step: bool,
}

impl<D> Default for Ahead<D> {
    fn default() -> Self {
        Self {
            first: None,
            known: None,
            whole_step: true,
        }
    }
}

impl<D> Ahead<D> {
    /// The likelihood at `b`: `alone`, or the one with the `derivs`.
    pub(crate) fn loglik(
        &mut self,
        b: &[f64],
        derivs: impl FnOnce() -> (f64, D),
        alone: impl FnOnce() -> f64,
    ) -> f64 {
        if self.first.is_none() {
            self.first = Some(b.to_vec());
            if self.whole_step {
                let found = derivs();
                let ll = found.0;
                // A row can have a likelihood without derivatives.
                if ll.is_finite() {
                    self.known = Some(found);
                    return ll;
                }
            }
        }
        alone()
    }

    /// Likelihood and derivatives at `b`.
    pub(crate) fn derivs(&mut self, b: &[f64], derivs: impl FnOnce() -> (f64, D)) -> (f64, D) {
        let known = self.known.take();
        if let Some(first) = self.first.take() {
            let bits = |b: &f64| b.to_bits();
            self.whole_step = first.iter().map(bits).eq(b.iter().map(bits));
            if let Some(found) = known.filter(|_| self.whole_step) {
                return found;
            }
        }
        derivs()
    }
}

/// A likelihood that computes the derivatives [`Ahead`].
pub(crate) struct LookAhead<'a, P: ?Sized> {
    problem: &'a P,
    ahead: Mutex<Ahead<MlDerivs>>,
}

impl<'a, P: MlProblem + ?Sized> LookAhead<'a, P> {
    pub(crate) fn new(problem: &'a P) -> Self {
        let ahead = Mutex::default();
        Self { problem, ahead }
    }

    /// Nobody waits here: an optimizer asks for one thing after the other.
    fn ahead(&self) -> MutexGuard<'_, Ahead<MlDerivs>> {
        self.ahead.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn both(&self, b: &[f64]) -> (f64, MlDerivs) {
        let derivs = self.problem.derivs(b);
        (derivs.ll, derivs)
    }
}

impl<P: MlProblem + ?Sized> MlProblem for LookAhead<'_, P> {
    fn dim(&self) -> usize {
        self.problem.dim()
    }

    fn has_probabilities(&self) -> bool {
        self.problem.has_probabilities()
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        (self.ahead()).loglik(b, || self.both(b), || self.problem.loglik(b))
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        self.ahead().derivs(b, || self.both(b)).1
    }
}

/// `off_i + x_i b` for the `rows`.
pub(crate) fn index_of(
    x: &DesignRows<'_>,
    b: &[f64],
    off: &[f64],
    rows: &Range<usize>,
) -> [f64; ROWS] {
    let mut eta = [0.0; ROWS];
    let own = &mut eta[..rows.len()];
    own.copy_from_slice(&off[rows.clone()]);
    x.add_dots(rows.clone(), b, own);
    eta
}

/// The rows before the first one that is not `good`, of `rows`.
#[inline(always)]
pub(crate) fn rows_before(rows: usize, good: impl Fn(usize) -> bool) -> usize {
    // Nearly always all of them.
    if (0..rows).fold(true, |all, k| all & good(k)) {
        return rows;
    }
    (0..rows).position(|k| !good(k)).unwrap_or(rows)
}

/// The sum of what `compute` puts out for each row (see [`in_row_order`]), or minus infinity if there
/// is a row without a likelihood.
pub(crate) fn sum_in_order(
    rows: usize,
    threads: usize,
    compute: impl Fn(Range<usize>, &mut Block<1>) -> usize + Sync,
) -> f64 {
    let mut sum = 0.0;
    let all = in_row_order(rows, threads, compute, |own, [values]| {
        add_up(&mut sum, &values[..own.len()]);
    });
    if all { sum } else { f64::NEG_INFINITY }
}

/// `sum += value` for the `values`, one after the other.
#[inline(always)]
pub(crate) fn add_up(sum: &mut f64, values: &[f64]) {
    values.iter().for_each(|v| *sum += v);
}

/// `v_k *= w_k`
#[inline]
pub(crate) fn multiply(v: &mut [f64], w: &[f64]) {
    v.iter_mut().zip(w).for_each(|(v, w)| *v *= w);
}

/// [`multiply`] of each column.
#[inline]
pub(crate) fn multiply_all<const K: usize>(terms: &mut Block<K>, w: &[f64]) {
    terms.iter_mut().for_each(|v| multiply(v, w));
}

/// Multiplies a log likelihood and `firsts` first derivatives in `terms` with the weights `w`, and
/// the second derivatives after them with `-w`. A block of one column has no derivatives.
#[inline]
pub(crate) fn weigh<const K: usize>(w: &[f64], firsts: usize, terms: &mut Block<K>) {
    let (first, second) = terms.split_at_mut(K.min(1 + firsts));
    first.iter_mut().for_each(|v| multiply(v, w));
    for column in second {
        column.iter_mut().zip(w).for_each(|(v, w)| *v *= -w);
    }
}

/// Log likelihood, gradient and information of a model with an index `x_i b` and up to one more
/// parameter, `theta`.
pub(crate) struct IndexSums<'a> {
    x: &'a DesignRows<'a>,
    px: usize,
    sums: MlDerivs,
    /// What the products of each row are multiplied with, if they are all added up at the end.
    factors: Option<Vec<f64>>,
}

impl<'a> IndexSums<'a> {
    /// For `n` rows of `px` columns.
    pub(crate) fn new(x: &'a DesignRows<'a>, n: usize, px: usize, has_theta: bool) -> Self {
        let p = px + usize::from(has_theta);
        let at_the_end = px >= FEW_COLS && x.all_entries().is_some();
        Self {
            x,
            px,
            sums: MlDerivs {
                ll: 0.0,
                grad: vec![0.0; p],
                neg_h: vec![0.0; p * p],
            },
            factors: at_the_end.then(|| Vec::with_capacity(n)),
        }
    }

    /// Adds the rows that come next. For each of them, `terms` has the log likelihood, its
    /// derivatives by the index and `theta`, and the negative second ones by the index, by both and
    /// by `theta`.
    pub(crate) fn add(&mut self, rows: Range<usize>, terms: [&[f64]; 6]) {
        let [ll, by_index, by_theta, index_twice, by_both, theta_twice] =
            terms.map(|v| v.get(..rows.len()).unwrap_or(&[]));
        let (px, p) = (self.px, self.sums.grad.len());
        let MlDerivs {
            ll: sum,
            grad,
            neg_h,
        } = &mut self.sums;
        add_up(sum, ll);
        if p > px {
            add_up(&mut grad[px], by_theta);
            add_up(&mut neg_h[p * p - 1], theta_twice);
        }
        if let Some(x) = self.x.all_entries().filter(|_| px < FEW_COLS) {
            let few = Few {
                x: &x[rows.start * px..rows.end * px],
                factors: [by_index, index_twice, by_both],
                grad,
                neg_h,
            };
            return few.add(px);
        }
        for (i, &f) in rows.clone().zip(by_index) {
            self.x.add_row(i, f, 1.0, &mut grad[..px]);
        }
        for (i, &f) in rows.clone().zip(by_both) {
            self.x.add_column(i, f, &mut neg_h[px..], p);
        }
        match &mut self.factors {
            Some(factors) => factors.extend_from_slice(index_twice),
            None => {
                for (i, &f) in rows.zip(index_twice) {
                    self.x.add_upper(i, f, neg_h, p);
                }
            }
        }
    }

    /// The result where a row has no likelihood.
    pub(crate) fn refused(self) -> MlDerivs {
        MlDerivs {
            ll: f64::NEG_INFINITY,
            ..self.upper_cells()
        }
    }

    /// The sums, without the cells of the information below the diagonal.
    fn upper_cells(mut self) -> MlDerivs {
        let p = self.sums.grad.len();
        if let Some(factors) = &self.factors {
            let neg_h = &mut self.sums.neg_h;
            (self.x).add_products(factors, self.x, Cells::Upper, neg_h, p);
        }
        self.sums
    }

    /// The sums with all cells of the information.
    pub(crate) fn finish(self) -> MlDerivs {
        let mut sums = self.upper_cells();
        let p = sums.grad.len();
        for a in 0..p {
            for c in a + 1..p {
                sums.neg_h[c * p + a] = sums.neg_h[a * p + c];
            }
        }
        sums
    }
}

/// The result for `p` parameters without a likelihood.
pub(crate) fn no_derivs(p: usize) -> MlDerivs {
    MlDerivs {
        ll: f64::NEG_INFINITY,
        grad: vec![0.0; p],
        neg_h: vec![0.0; p * p],
    }
}

/// Whether a variance uses the scores of each row.
pub(crate) fn needs_scores(vce: &VceSpec) -> bool {
    !matches!(vce, VceSpec::Oim | VceSpec::Unadjusted)
}

/// The [`IndexSums`] of the terms that `compute` puts out for `rows` rows (see [`in_row_order`]).
pub(crate) fn index_derivs(
    x: &DesignRows<'_>,
    rows: usize,
    px: usize,
    compute: impl Fn(Range<usize>, &mut Block<6>) -> usize + Sync,
) -> MlDerivs {
    let mut sums = IndexSums::new(x, rows, px, true);
    let all = in_row_order(rows, x.threads(), compute, |own, terms| {
        sums.add(own, terms.each_ref().map(|v| &v[..]));
    });
    if all { sums.finish() } else { sums.refused() }
}

/// The scores of each row, for the `px` columns and `theta`, from the terms that `compute` puts out:
/// the second and the third one are the derivatives by the index and by `theta`. Rows without a
/// likelihood have scores all the same.
pub(crate) fn index_scores<const K: usize>(
    x: &DesignRows<'_>,
    rows: usize,
    px: usize,
    compute: impl Fn(Range<usize>, &mut Block<K>) -> usize + Sync,
) -> Vec<f64> {
    let mut scores = Vec::with_capacity(rows * (px + 1));
    let compute = |own: Range<usize>, terms: &mut _| {
        compute(own.clone(), terms);
        own.len()
    };
    in_row_order(rows, x.threads(), compute, |own, terms| {
        for (k, i) in own.enumerate() {
            let (d_index, d_theta) = (terms[1][k], terms[2][k]);
            scores.extend(x.row(i).iter().map(|x| d_index * x));
            scores.push(d_theta);
        }
    });
    scores
}

/// `out[a] += f_i x_ia` for the `rows` of `p` columns, one after the other.
pub(crate) fn add_index(
    x: &DesignRows<'_>,
    p: usize,
    rows: &Range<usize>,
    f: &[f64],
    out: &mut [f64],
) {
    if let Some(x) = x.all_entries().filter(|_| p < FEW_COLS) {
        let few = Few {
            x: &x[rows.start * p..rows.end * p],
            factors: [f, &[], &[]],
            grad: &mut out[..p],
            neg_h: &mut [],
        };
        return few.add(p);
    }
    for (i, &f) in rows.clone().zip(f) {
        x.add_row(i, f, 1.0, &mut out[..p]);
    }
}

/// Rows of few columns for [`IndexSums::add`]: all entries, the factors by the index, by the index
/// twice and by both, and the sums.
struct Few<'a> {
    x: &'a [f64],
    factors: [&'a [f64]; 3],
    grad: &'a mut [f64],
    neg_h: &'a mut [f64],
}

impl Few<'_> {
    /// Adds rows of `p` columns.
    fn add(self, p: usize) {
        match p {
            0 => (),
            1 => Arch::new().dispatch(FewColumns::<1>(self)),
            2 => Arch::new().dispatch(FewColumns::<2>(self)),
            3 => Arch::new().dispatch(FewColumns::<3>(self)),
            4 => Arch::new().dispatch(FewColumns::<4>(self)),
            _ => Arch::new().dispatch(FewColumns::<{ FEW_COLS - 1 }>(self)),
        }
    }
}

/// [`Few`] rows of `P` columns.
struct FewColumns<'a, const P: usize>(Few<'a>);

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl<const P: usize> WithSimd for FewColumns<'_, P> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let Few {
            x,
            factors: [by_index, index_twice, by_both],
            grad,
            neg_h,
        } = self.0;
        let rows = x.as_chunks::<P>().0.iter();
        let mut first: [f64; P] = std::array::from_fn(|a| grad[a]);
        for (x, d) in rows.clone().zip(by_index) {
            first.iter_mut().zip(x).for_each(|(sum, x)| *sum += d * x);
        }
        grad[..P].copy_from_slice(&first);
        if index_twice.is_empty() {
            return;
        }
        let p = grad.len();
        // The cells below the diagonal only fill the vectors.
        let mut cells: [[f64; P]; P] =
            std::array::from_fn(|a| std::array::from_fn(|c| neg_h[a * p + c]));
        for (x, h) in rows.clone().zip(index_twice) {
            for (cells, &xa) in cells.iter_mut().zip(x) {
                let f = h * xa;
                cells.iter_mut().zip(x).for_each(|(cell, x)| *cell += f * x);
            }
        }
        for (a, cells) in cells.iter().enumerate() {
            neg_h[a * p + a..][..P - a].copy_from_slice(&cells[a..]);
        }
        if p > P {
            let mut both: [f64; P] = std::array::from_fn(|a| neg_h[a * p + P]);
            for (x, f) in rows.zip(by_both) {
                both.iter_mut().zip(x).for_each(|(sum, x)| *sum += f * x);
            }
            (0..P).for_each(|a| neg_h[a * p + P] = both[a]);
        }
    }
}

/// So few columns that [`add_few_squares`] can add up their products.
pub(crate) const FEW_SQUARES: usize = 8;

/// Adds `(w_i x_ia) x_ic` to cell `a * stride + c` of the symmetric `out`, row after row, for
/// `p < FEW_SQUARES` columns `x`.
pub(crate) fn add_few_squares(x: &[f64], p: usize, w: &[f64], out: &mut [f64], stride: usize) {
    let arch = Arch::new();
    match p {
        0 => (),
        1 => arch.dispatch(Squares::<1> { x, w, out, stride }),
        2 => arch.dispatch(Squares::<2> { x, w, out, stride }),
        3 => arch.dispatch(Squares::<3> { x, w, out, stride }),
        4 => arch.dispatch(Squares::<4> { x, w, out, stride }),
        5 => arch.dispatch(Squares::<5> { x, w, out, stride }),
        6 => arch.dispatch(Squares::<6> { x, w, out, stride }),
        _ => arch.dispatch(Squares::<{ FEW_SQUARES - 1 }> { x, w, out, stride }),
    }
}

/// See [`add_few_squares`].
struct Squares<'a, const P: usize> {
    x: &'a [f64],
    w: &'a [f64],
    out: &'a mut [f64],
    stride: usize,
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl<const P: usize> WithSimd for Squares<'_, P> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let Self { x, w, out, stride } = self;
        // The cells below the diagonal only fill the vectors.
        let mut cells: [[f64; P]; P] =
            std::array::from_fn(|a| std::array::from_fn(|c| out[a * stride + c]));
        for (x, &w) in x.as_chunks::<P>().0.iter().zip(w) {
            if w == 0.0 {
                continue;
            }
            for (cells, &xa) in cells.iter_mut().zip(x) {
                let f = w * xa;
                cells.iter_mut().zip(x).for_each(|(cell, x)| *cell += f * x);
            }
        }
        for a in 0..P {
            for c in a..P {
                out[a * stride + c] = cells[a][c];
                out[c * stride + a] = cells[a][c];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_change_the_sign_of_second_derivatives_only() {
        let w = [2.0, 0.5];
        let mut ll = [[3.0; ROWS]; 1];
        weigh(&w, 2, &mut ll);
        assert_eq!(ll[0][..3], [6.0, 1.5, 3.0]);
        let mut terms = [[3.0; ROWS]; 4];
        weigh(&w, 2, &mut terms);
        let first = terms.map(|v| [v[0], v[1], v[2]]);
        assert_eq!(first[..3], [[6.0, 1.5, 3.0]; 3]);
        assert_eq!(first[3], [-6.0, -1.5, 3.0]);
    }

    #[test]
    fn few_squares_are_the_sums_of_single_rows() {
        const N: usize = 300;
        for p in 1..FEW_SQUARES {
            let mut x: Vec<f64> = (0..N * p)
                .map(|i| ((i * 7919) % 1009) as f64 / 97.0 - 5.0)
                .collect();
            let w: Vec<f64> = (0..N).map(|i| [0.3, 0.0, -1.7, 2e5][i % 4]).collect();
            // A row without a weight adds nothing, whatever it holds.
            x[p] = f64::INFINITY;
            let stride = p + 2;
            let mut known = vec![0.0; p * stride];
            for (x, w) in x.chunks(p).zip(&w).filter(|(_, w)| **w != 0.0) {
                for a in 0..p {
                    for c in 0..p {
                        known[a * stride + c] += w * x[a.min(c)] * x[a.max(c)];
                    }
                }
            }
            let mut found = vec![0.0; p * stride];
            for (x, w) in x.chunks(100 * p).zip(w.chunks(100)) {
                add_few_squares(x, p, w, &mut found, stride);
            }
            let bits = |cells: &[f64]| cells.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&found), bits(&known), "{p} columns");
        }
    }

    #[test]
    fn rows_come_in_order_up_to_the_first_without_a_likelihood() {
        for rows in [0, 1, ROWS, ROWS + 1, ROWS * BLOCKS + 1, 60_001] {
            for threads in [1, 3] {
                for bad in [None, Some(0), Some(rows / 2), rows.checked_sub(1)] {
                    let bad = bad.filter(|&bad| bad < rows);
                    let mut seen = Vec::new();
                    let compute = |own: Range<usize>, [a, b]: &mut Block<2>| {
                        for (k, i) in own.clone().enumerate() {
                            (a[k], b[k]) = (i as f64, -(i as f64));
                        }
                        rows_before(own.len(), |k| Some(own.start + k) != bad)
                    };
                    let all = in_row_order(rows, threads, compute, |own, [a, b]| {
                        for (k, i) in own.enumerate() {
                            assert_eq!((a[k], b[k]), (i as f64, -(i as f64)));
                            seen.push(i);
                        }
                    });
                    assert_eq!(all, bad.is_none());
                    assert!(seen.into_iter().eq(0..bad.unwrap_or(rows)));
                }
            }
        }
    }

    #[test]
    fn a_likelihood_ahead_is_the_one_of_the_problem() {
        /// `-b^2`, without derivatives above 5, and the calls.
        struct Square(Mutex<String>);
        impl MlProblem for Square {
            fn dim(&self) -> usize {
                1
            }
            fn loglik(&self, b: &[f64]) -> f64 {
                self.0.lock().unwrap().push('l');
                -b[0] * b[0]
            }
            fn derivs(&self, b: &[f64]) -> MlDerivs {
                self.0.lock().unwrap().push('d');
                let known = b[0] <= 5.0;
                MlDerivs {
                    ll: if known {
                        -b[0] * b[0]
                    } else {
                        f64::NEG_INFINITY
                    },
                    grad: vec![-2.0 * b[0]],
                    neg_h: vec![2.0],
                }
            }
        }
        let square = Square(Mutex::default());
        let ahead = LookAhead::new(&square);
        let calls = |expected: &str| {
            assert_eq!(std::mem::take(&mut *square.0.lock().unwrap()), expected);
        };
        assert_eq!(ahead.derivs(&[1.0]).grad, [-2.0]);
        // The full step and one that goes too far, then the derivatives at the first one.
        assert_eq!([ahead.loglik(&[2.0]), ahead.loglik(&[3.0])], [-4.0, -9.0]);
        assert_eq!(ahead.derivs(&[2.0]).grad, [-4.0]);
        calls("ddl");
        // The derivatives elsewhere: the next step computes the likelihood alone, the one after it not.
        assert_eq!([ahead.loglik(&[4.0]), ahead.loglik(&[2.0])], [-16.0, -4.0]);
        assert_eq!(ahead.derivs(&[2.0]).grad, [-4.0]);
        calls("dld");
        let whole_step = |b: f64, expected: &str| {
            assert_eq!(ahead.loglik(&[b]), -b * b);
            assert_eq!(ahead.derivs(&[b]).grad, [-2.0 * b]);
            calls(expected);
        };
        whole_step(3.0, "ld");
        whole_step(2.0, "d");
        // Zeros of both signs are not the same.
        ahead.loglik(&[0.0]);
        assert!(ahead.derivs(&[-0.0]).grad[0].is_sign_positive());
        calls("dd");
        whole_step(1.0, "ld");
        // Without derivatives at the first try there is no second attempt before the next step.
        assert_eq!(
            [ahead.loglik(&[6.0]), ahead.loglik(&[5.5])],
            [-36.0, -30.25]
        );
        assert_eq!(ahead.loglik(&[4.0]), -16.0);
        calls("dlll");
    }
}
