//! Sums over all ways to choose some rows of a group, for conditional logit.
//!
//! [`Choices::sums`] does one group. [`Evaluation::write_parts`] does several of them side by side, each
//! with the same operations in the same order, so it gives the same bits.

use std::ops::RangeInclusive;

use faer::traits::pulp::{Arch, Simd, WithSimd};

use crate::triangles::{add_hessian_step, add_outer_product, add_shift, unpack_upper};
use crate::vmath;

/// The highest derivative of `ln B_g(d)` that [`Choices`] forms.
#[derive(Clone, Copy, PartialEq, PartialOrd)]
pub enum DpOrder {
    Value,
    Gradient,
    Hessian,
}

/// The logarithm of half the smallest positive `f64`. A smaller product rounds to zero.
const LN_UNDERFLOW: f64 = -745.133_219_101_941_1;

/// `ln B_g(d)`, the score and the information.
pub type Sums = (f64, Vec<f64>, Vec<f64>);

/// A group of `rows`, of which `d` are chosen. `y` marks the chosen rows in the data, and `off` has
/// the offsets.
pub struct Choices<'a> {
    pub rows: &'a [usize],
    pub d: usize,
    pub y: &'a [bool],
    pub off: &'a [f64],
}

impl Choices<'_> {
    /// Exact Krailo-Pike (1984) / Howard (1972) differentiated DP for the group: returns the sum of
    /// the indices of the chosen rows, and with it `ln B_g(d)`, the score
    /// `sum_{i in g} y_i x_i - d(ln B)/db`, and `d^2(ln B)/(db db')`, with dynamic scaling so even
    /// large groups (`n_g = 200+`) never overflow or underflow. Derivatives above `order` are left
    /// empty.
    ///
    /// Stata does not scale. With several choices per group it calls coefficients infeasible where
    /// `B_g(d)`, with the indices measured from the largest one, underflows (observed black-box with
    /// `from()` and `iterate(0)`; factors below `e^-709` count as zero). `ln B_g(d)` is infinite
    /// there, because where `clogit` starts and which steps it halves depend on it.
    ///
    /// The derivatives compare each set of `d` rows with the likeliest one, the `d` largest indices:
    /// one of those rows counts, negatively, where it is left out, and any other where it is
    /// chosen. This changes neither the score nor the information. Where a regressor predicts the
    /// choice almost perfectly, both are tiny. As differences of sums over whole sets they would
    /// be rounding errors, and variances could be negative.
    ///
    /// `x` has the regressors of all rows of the data, `b.len()` for each.
    #[inline(never)]
    #[must_use]
    pub fn sums(&self, x: &[f64], b: &[f64], order: DpOrder) -> (f64, Sums) {
        let row = |at: usize| &x[self.rows[at] * b.len()..][..b.len()];
        self.sums_of(row, b, order)
    }

    /// As [`Self::sums`], where `x` has the regressors of the rows of this group only.
    #[inline(never)]
    #[must_use]
    pub fn sums_of_panel(&self, x: &[f64], b: &[f64], order: DpOrder) -> (f64, Sums) {
        let row = |at: usize| &x[at * b.len()..][..b.len()];
        self.sums_of(row, b, order)
    }

    /// `row(at)` has the regressors of the row `rows[at]`. This is generic, but only used here, so
    /// that this crate compiles it.
    fn sums_of<'x>(
        &self,
        row: impl Fn(usize) -> &'x [f64],
        b: &[f64],
        order: DpOrder,
    ) -> (f64, Sums) {
        let (rows, d) = (self.rows, self.d);
        let (ng, p) = (rows.len(), b.len());
        let mut etas = Vec::with_capacity(ng);
        let (mut max_eta, mut origin, mut chosen) = (f64::NEG_INFINITY, 0, 0.0);
        for (at, &i) in rows.iter().enumerate() {
            let terms = row(at).iter().zip(b);
            let eta = terms.fold(self.off[i], |e, (x, b)| e + x * b);
            if eta > max_eta {
                (max_eta, origin) = (eta, at);
            }
            if self.y[i] {
                chosen += eta;
            }
            etas.push(eta);
        }

        // Entries per `k`: the value, its gradient, and the upper triangle of its Hessian by rows.
        let n_grad = if order >= DpOrder::Gradient { p } else { 0 };
        let n_hess = if order == DpOrder::Hessian {
            p * (p + 1) / 2
        } else {
            0
        };
        let mut b_dp = vec![0.0; d + 1];
        let mut d_dp = vec![0.0; (d + 1) * n_grad];
        let mut h_dp = vec![0.0; (d + 1) * n_hess];
        b_dp[0] = 1.0;
        let mut log_scale = 0.0;
        let mut z = vec![0.0; n_grad];
        let mut score = vec![0.0; n_grad];
        // With one choice, that set is the row `origin`, and `z` is zero there.
        let compares = d > 1 && order > DpOrder::Value;
        let mut likeliest = vec![false; if compares { ng } else { 0 }];
        if !likeliest.is_empty() {
            let mut by_eta: Vec<usize> = (0..ng).collect();
            by_eta
                .select_nth_unstable_by(d - 1, |a, b| etas[*b].total_cmp(&etas[*a]).then(a.cmp(b)));
            by_eta[..d].iter().for_each(|&idx| likeliest[idx] = true);
        }

        for (idx, (&i, eta)) in rows.iter().zip(&etas).enumerate() {
            let e = match eta - max_eta {
                far if far < -709.0 && d > 1 => 0.0,
                near => near.exp(),
            };
            let likely = likeliest.get(idx) == Some(&true);
            for (z, (x, x0)) in z.iter_mut().zip(row(idx).iter().zip(row(origin))) {
                *z = if likely { x0 - x } else { x - x0 };
            }
            if self.y[i] != likely {
                score.iter_mut().zip(&z).for_each(|(sum, z)| *sum += z);
            }
            if d == 1 {
                // One choice per group: `B = sum e`, and its derivatives are the weighted sums of
                // `z` and `z z'`. The other terms of the recursion are zero, and `B <= n_g` needs
                // no rescaling.
                b_dp[1] += e;
                let grad = d_dp[n_grad..].iter_mut();
                grad.zip(&z).for_each(|(cell, z)| *cell += e * z);
                if order < DpOrder::Hessian {
                    continue;
                }
                add_outer_product(&mut h_dp[n_hess..], &z, e);
                continue;
            }
            let k_hi = (idx + 1).min(d);
            let k_lo = (idx + 1 + d).saturating_sub(ng);
            for k in (k_lo..=k_hi).rev() {
                if likely && b_dp[k] != 0.0 {
                    // The sets without this row
                    let d_cur = &mut d_dp[k * n_grad..(k + 1) * n_grad];
                    if order == DpOrder::Hessian {
                        let h_cur = &mut h_dp[k * n_hess..(k + 1) * n_hess];
                        add_shift(h_cur, d_cur, &z, b_dp[k]);
                    }
                    let cells = d_cur.iter_mut().zip(&z);
                    cells.for_each(|(cell, z)| *cell += b_dp[k] * z);
                }
                let b_prev = if k == 0 { 0.0 } else { b_dp[k - 1] };
                if b_prev == 0.0 {
                    continue;
                }
                b_dp[k] += e * b_prev;
                if order == DpOrder::Value {
                    continue;
                }
                if likely {
                    for (cells, width) in [(&mut d_dp, n_grad), (&mut h_dp, n_hess)] {
                        let (prev, cur) =
                            cells[(k - 1) * width..(k + 1) * width].split_at_mut(width);
                        let cells = cur.iter_mut().zip(prev);
                        cells.for_each(|(cell, prev)| *cell += e * *prev);
                    }
                    continue;
                }
                let (d_prev, d_cur) = d_dp[(k - 1) * p..(k + 1) * p].split_at_mut(p);
                if order == DpOrder::Hessian {
                    let steps = &mut h_dp[(k - 1) * n_hess..(k + 1) * n_hess];
                    let (h_prev, h_cur) = steps.split_at_mut(n_hess);
                    add_hessian_step(h_cur, h_prev, d_prev, &z, b_prev, e);
                }
                for (cell, (d_prev, z)) in d_cur.iter_mut().zip(d_prev.iter().zip(&z)) {
                    *cell += e * (d_prev + b_prev * z);
                }
            }
            // Periodic dynamic rescaling to keep B_dp well inside finite f64 range
            let max_b = b_dp.iter().copied().fold(0.0f64, f64::max);
            if max_b > 1e100 || (max_b > 0.0 && max_b < 1e-100) {
                let inv = 1.0 / max_b;
                log_scale += max_b.ln();
                for v in b_dp.iter_mut().chain(&mut d_dp).chain(&mut h_dp) {
                    *v *= inv;
                }
            }
        }

        let bd = b_dp[d];
        let ln_bd = bd.ln() + log_scale;
        if !(bd > 0.0 && bd.is_finite()) || (d > 1 && ln_bd < LN_UNDERFLOW) {
            return (chosen, (f64::INFINITY, vec![0.0; p], vec![0.0; p * p]));
        }
        let ln_b = ln_bd + (d as f64) * max_eta;
        let mu: Vec<f64> = d_dp[d * n_grad..].iter().map(|v| v / bd).collect();
        score.iter_mut().zip(&mu).for_each(|(sum, mu)| *sum -= mu);
        let mut cov = Vec::new();
        if order == DpOrder::Hessian {
            cov = unpack_upper(&h_dp[d * n_hess..], p);
            for (a, row) in cov.chunks_exact_mut(p.max(1)).enumerate() {
                let row = row.iter_mut().zip(&mu);
                row.for_each(|(cell, mu_c)| *cell = *cell / bd - mu[a] * mu_c);
            }
        }
        (chosen, (ln_b, score, cov))
    }
}

/// How many groups [`Evaluation::write_parts`] takes at most. A processor with vectors of two numbers
/// does two of them at a time.
pub const LANES: usize = 4;

/// More numbers than any vector has.
const MOST: usize = 8;

/// In groups of up to so many rows, no sum over sets leaves the range that needs no rescaling:
/// there are at most `2^300` sets, and none has a larger product than 1.
const UNSCALED_ROWS: usize = 300;

/// A group for [`Evaluation::write_parts`].
#[derive(Clone, Copy)]
pub struct Member<'a> {
    /// The rows of the group in the data, of which `d` are chosen.
    pub rows: &'a [usize],
    pub d: usize,
    /// The columns that `x` has, for the rows of this group only. `None`: `x` has all columns, for
    /// all rows of the data.
    pub cols: Option<&'a [u32]>,
    pub x: &'a [f64],
}

impl Member<'_> {
    /// Whether the two can be in the same batch.
    #[must_use]
    pub fn joins(&self, other: &Self) -> bool {
        // Rescaling looks at the sums over sets of all sizes up to `d`, also at those that are of no
        // use any more. A smaller group beside a larger one would have others of them.
        let unscaled = |group: &Self| group.d == 1 || group.rows.len() <= UNSCALED_ROWS;
        (self.rows.len(), self.d) == (other.rows.len(), other.d)
            || (self.d == 1) == (other.d == 1) && unscaled(self) && unscaled(other)
    }

    /// How many sums over sets of some size the recursion updates, over all rows.
    #[must_use]
    pub fn steps(&self) -> u64 {
        match self.d {
            1 => self.rows.len() as u64,
            d => (d as u64 + 1) * (self.rows.len() - d + 1) as u64,
        }
    }
}

/// How many numbers [`Evaluation::write_parts`] writes for a group with `p` columns.
#[must_use]
pub fn part_width(p: usize, order: DpOrder) -> usize {
    match order {
        DpOrder::Value => 1,
        DpOrder::Gradient => 1 + p,
        DpOrder::Hessian => 1 + p + p * (p + 1) / 2,
    }
}

/// Memory that one batch after the other uses. Each number stands for one vector, with a lane for
/// each group.
#[derive(Default)]
pub struct Work {
    /// The regressors of each row, those of the likeliest one, and their differences.
    x: Vec<f64>,
    origin: Vec<f64>,
    z: Vec<f64>,
    /// The index of each row, and its odds against the likeliest one.
    eta: Vec<f64>,
    odds: Vec<f64>,
    /// 1 for a chosen row, and for one of the `d` likeliest; otherwise 0.
    chosen: Vec<f64>,
    likely: Vec<f64>,
    ranks: Vec<f64>,
    by_eta: Vec<(i64, usize)>,
    /// `B(k - 1)` at `k`, so that there is a zero below the first one.
    b: Vec<f64>,
    /// The derivatives of `B(k - 1)` at `k`: the gradient, then the upper triangle by rows.
    levels: Vec<f64>,
    from: Vec<f64>,
    score: Vec<f64>,
    result: Vec<f64>,
}

/// The sums of many groups at the coefficients `b`.
#[derive(Clone, Copy)]
pub struct Evaluation<'a> {
    pub y: &'a [bool],
    pub off: &'a [f64],
    pub b: &'a [f64],
    pub order: DpOrder,
}

impl Evaluation<'_> {
    /// Writes the parts of up to [`LANES`] groups to `out`, each from its place in `at` on: the log
    /// likelihood, or minus infinity, then as `order` asks the score and the upper triangle of the
    /// information by rows. All have the bits of [`Choices::sums`]. Returns how many groups had to be
    /// computed again on their own, because a number was not finite or rounded to zero.
    #[inline(never)]
    pub fn write_parts(
        &self,
        groups: &[Member<'_>],
        work: &mut Work,
        out: &mut [f64],
        at: &[usize],
    ) -> usize {
        let mut found = [false; LANES];
        if groups.len() > 1 {
            found = Arch::new().dispatch(Batch {
                all: self,
                groups,
                at,
                work,
                out,
            });
        }
        let mut again = 0;
        for ((group, &at), found) in groups.iter().zip(at).zip(found) {
            if !found {
                self.write_part(group, &mut out[at..]);
                again += usize::from(groups.len() > 1);
            }
        }
        again
    }

    /// The part of one group, from [`Choices::sums`].
    fn write_part(&self, group: &Member<'_>, out: &mut [f64]) {
        let choices = Choices {
            rows: group.rows,
            d: group.d,
            y: self.y,
            off: self.off,
        };
        let (chosen, (ln_b, score, cov)) = match group.cols {
            Some(cols) => {
                let b: Vec<f64> = cols.iter().map(|&c| self.b[c as usize]).collect();
                choices.sums_of_panel(group.x, &b, self.order)
            }
            None => choices.sums(group.x, self.b, self.order),
        };
        out[0] = log_likelihood(chosen, ln_b);
        if self.order == DpOrder::Value {
            return;
        }
        let p = score.len();
        out[1..=p].copy_from_slice(&score);
        if self.order == DpOrder::Hessian {
            let mut out = out[1 + p..].iter_mut();
            for (a, row) in cov.chunks_exact(p.max(1)).enumerate() {
                out.by_ref().zip(&row[a..]).for_each(|(o, v)| *o = *v);
            }
        }
    }
}

fn log_likelihood(chosen: f64, ln_b: f64) -> f64 {
    if ln_b.is_finite() {
        chosen - ln_b
    } else {
        f64::NEG_INFINITY
    }
}

/// The groups of [`Evaluation::write_parts`].
struct Batch<'a, 'b> {
    all: &'a Evaluation<'a>,
    groups: &'a [Member<'b>],
    at: &'a [usize],
    work: &'a mut Work,
    out: &'a mut [f64],
}

impl WithSimd for Batch<'_, '_> {
    type Output = [bool; LANES];

    /// Whether the part of each group is written. If not, a number was not finite or rounded to
    /// zero, where [`Choices::sums`] decides what to skip.
    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let mut found = [false; LANES];
        let lanes = S::F64_LANES;
        if lanes == 1 || lanes > MOST {
            return found;
        }
        let batches = self.groups.chunks(lanes).zip(self.at.chunks(lanes));
        for ((groups, at), found) in batches.zip(found.chunks_mut(lanes)) {
            if groups.len() > 1 {
                SideBySide::new(simd, self.all, groups).write(self.work, self.out, at, found);
            }
        }
        found
    }
}

/// The operations on vectors. A product and a sum are rounded one after the other, as in a loop over
/// numbers.
#[derive(Clone, Copy)]
struct Vectors<S>(S);

#[inline(always)]
fn vectors<S: Simd>(numbers: &[f64]) -> &[S::f64s] {
    S::as_simd_f64s(numbers).0
}

#[inline(always)]
fn vectors_mut<S: Simd>(numbers: &mut [f64]) -> &mut [S::f64s] {
    S::as_mut_simd_f64s(numbers).0
}

impl<S: Simd> Vectors<S> {
    #[inline(always)]
    fn all(self, v: f64) -> S::f64s {
        self.0.splat_f64s(v)
    }

    #[inline(always)]
    fn of(self, v: [f64; MOST]) -> S::f64s {
        vectors::<S>(&v)[0]
    }

    #[inline(always)]
    fn numbers(self, v: S::f64s) -> [f64; MOST] {
        let mut numbers = [0.0; MOST];
        vectors_mut::<S>(&mut numbers)[0] = v;
        numbers
    }

    #[inline(always)]
    fn add(self, a: S::f64s, b: S::f64s) -> S::f64s {
        self.0.add_f64s(a, b)
    }

    #[inline(always)]
    fn sub(self, a: S::f64s, b: S::f64s) -> S::f64s {
        self.0.sub_f64s(a, b)
    }

    #[inline(always)]
    fn mul(self, a: S::f64s, b: S::f64s) -> S::f64s {
        self.0.mul_f64s(a, b)
    }

    /// `sum + a b`
    #[inline(always)]
    fn plus(self, sum: S::f64s, a: S::f64s, b: S::f64s) -> S::f64s {
        self.add(sum, self.mul(a, b))
    }

    /// `yes` where `a > b`, otherwise `no`
    #[inline(always)]
    fn if_above(self, a: S::f64s, b: S::f64s, yes: S::f64s, no: S::f64s) -> S::f64s {
        self.0.select_f64s(self.0.greater_than_f64s(a, b), yes, no)
    }
}

/// The shape that all groups of a batch fit into.
struct Shape {
    ng: usize,
    p: usize,
    /// The most chosen rows of a group, and the most others.
    d: usize,
    others: usize,
    /// Whether all groups have as many rows and columns.
    even: bool,
}

/// A group in each lane of a vector. A smaller one gets rows without odds, which add nothing, and
/// columns of zeros. The first group stands for those that the batch lacks.
struct SideBySide<'a, 'b, S> {
    v: Vectors<S>,
    all: &'a Evaluation<'a>,
    groups: [Member<'b>; MOST],
    cols: [usize; MOST],
    ds: [usize; MOST],
    shape: Shape,
}

impl<'a, 'b, S: Simd> SideBySide<'a, 'b, S> {
    #[inline(always)]
    fn new(simd: S, all: &'a Evaluation<'a>, groups: &[Member<'b>]) -> Self {
        // Loops, because the compiler does not always inline what `map` does to an array.
        let mut filled = [groups[0]; MOST];
        filled[..groups.len()].copy_from_slice(groups);
        let (mut cols, mut ds) = ([0; MOST], [0; MOST]);
        let mut shape = Shape {
            ng: 0,
            p: 0,
            d: 0,
            others: 0,
            even: true,
        };
        for (l, group) in filled.iter().enumerate() {
            let (ng, d) = (group.rows.len(), group.d);
            (cols[l], ds[l]) = (group.cols.map_or(all.b.len(), <[u32]>::len), d);
            shape.even &= (ng, cols[l]) == (filled[0].rows.len(), cols[0]);
            (shape.ng, shape.p) = (shape.ng.max(ng), shape.p.max(cols[l]));
            (shape.d, shape.others) = (shape.d.max(d), shape.others.max(ng - d));
        }
        Self {
            v: Vectors(simd),
            all,
            groups: filled,
            cols,
            ds,
            shape,
        }
    }

    #[inline(always)]
    fn write(&self, work: &mut Work, out: &mut [f64], at: &[usize], found: &mut [bool]) {
        let (shape, ds) = (&self.shape, self.ds);
        let lanes = S::F64_LANES;
        let mut good = self.fill_indexes(work);
        let (max_eta, chosen) = self.fill_odds(work);
        let mut log_scale = [0.0; MOST];
        let lost = match (self.all.order, shape.d) {
            (DpOrder::Value, _) => {
                self.sum_values(work, &mut log_scale);
                [false; MOST]
            }
            (DpOrder::Gradient, 1) => self.sum_single::<false>(work),
            (DpOrder::Hessian, 1) => self.sum_single::<true>(work),
            (DpOrder::Gradient, _) => self.sum_levels::<false>(work, &mut log_scale),
            (DpOrder::Hessian, _) => self.sum_levels::<true>(work, &mut log_scale),
        };

        let mut bd = [1.0; MOST];
        for l in 0..lanes {
            bd[l] = work.b[(ds[l] + 1) * lanes + l];
        }
        let mut ln_bd = bd;
        vmath::ln(&mut ln_bd[..lanes]);
        let (mut part, mut feasible) = ([0.0; MOST], [false; MOST]);
        for l in 0..lanes {
            let ln_bd = ln_bd[l] + log_scale[l];
            let small = ds[l] > 1 && ln_bd < LN_UNDERFLOW;
            feasible[l] = bd[l] > 0.0 && bd[l].is_finite() && !small;
            part[l] = if feasible[l] {
                log_likelihood(chosen[l], ln_bd + (ds[l] as f64) * max_eta[l])
            } else {
                f64::NEG_INFINITY
            };
        }
        if self.all.order > DpOrder::Value {
            let sums = self.finish_derivatives(work, bd);
            for l in 0..lanes {
                good[l] &= !lost[l] && (sums[l].is_finite() || !feasible[l]);
            }
        }
        for (l, (&at, found)) in at.iter().zip(found).enumerate() {
            *found = good[l];
            if good[l] {
                let out = &mut out[at..][..part_width(self.cols[l], self.all.order)];
                self.write_lane(l, part[l], feasible[l], &work.result, out);
            }
        }
    }

    /// Copies the regressors and computes the indexes. Tells for each group whether all of these
    /// are finite.
    #[inline(always)]
    fn fill_indexes(&self, work: &mut Work) -> [bool; MOST] {
        let (v, lanes) = (self.v, S::F64_LANES);
        let Shape { ng, p, even, .. } = self.shape;
        let Work {
            x, eta, chosen, z, ..
        } = work;
        x.resize(ng * p * lanes, 0.0);
        eta.resize(ng * lanes, 0.0);
        chosen.resize(ng * lanes, 0.0);
        z.resize(p * lanes, 0.0);
        if !even {
            for cells in [&mut *x, &mut *eta, &mut *chosen, &mut *z] {
                cells.fill(0.0);
            }
        }
        // The regressors of a row
        let row = |l: usize, at: usize| {
            let group = &self.groups[l];
            let first = if group.cols.is_some() {
                at
            } else {
                group.rows[at]
            };
            &group.x[first * self.cols[l]..][..self.cols[l]]
        };
        if even {
            let mut rows: [&[f64]; MOST] = [&[]; MOST];
            for (at, x) in x.chunks_exact_mut((p * lanes).max(1)).enumerate() {
                for (l, to) in rows[..lanes].iter_mut().enumerate() {
                    *to = row(l, at);
                }
                for (j, cells) in x.chunks_exact_mut(lanes).enumerate() {
                    for (cell, row) in cells.iter_mut().zip(&rows) {
                        *cell = row[j];
                    }
                }
            }
        } else {
            for l in 0..lanes {
                let rows = x.chunks_exact_mut((p * lanes).max(1)).enumerate();
                for (at, x) in rows.take(self.groups[l].rows.len()) {
                    let cells = x.chunks_exact_mut(lanes).zip(row(l, at));
                    cells.for_each(|(cells, v)| cells[l] = *v);
                }
            }
        }
        for (l, group) in self.groups[..lanes].iter().enumerate() {
            let cells = eta
                .chunks_exact_mut(lanes)
                .zip(chosen.chunks_exact_mut(lanes));
            for ((eta, chosen), &i) in cells.zip(group.rows) {
                eta[l] = self.all.off[i];
                chosen[l] = f64::from(u8::from(self.all.y[i]));
            }
            let cells = z.chunks_exact_mut(lanes);
            match group.cols {
                None => cells.zip(self.all.b).for_each(|(z, b)| z[l] = *b),
                Some(cols) => {
                    let own = cells.zip(cols);
                    own.for_each(|(z, &c)| z[l] = self.all.b[c as usize]);
                }
            }
        }
        // No product of a number that is not finite with zero is zero.
        let mut finite = v.all(0.0);
        let (eta, x, b) = (vectors_mut::<S>(eta), vectors::<S>(x), vectors::<S>(z));
        for (at, eta) in eta.iter_mut().enumerate() {
            let products = x[at * p..][..p].iter().zip(b);
            *eta = products.fold(*eta, |sum, (&x, &b)| v.plus(sum, x, b));
            finite = v.plus(finite, *eta, v.all(0.0));
        }
        v.numbers(finite).map(|sum| sum == 0.0)
    }

    /// Finds the likeliest rows, and the odds of each row against the first of them. Returns the
    /// index of that one, and the sum over the chosen rows.
    #[inline(always)]
    fn fill_odds(&self, work: &mut Work) -> ([f64; MOST], [f64; MOST]) {
        let (v, lanes) = (self.v, S::F64_LANES);
        let Shape { ng, p, even, .. } = self.shape;
        let missing = |cells: &mut [f64], v: f64| {
            for (l, group) in self.groups[..lanes].iter().enumerate() {
                let cells = cells.chunks_exact_mut(lanes).skip(group.rows.len());
                cells.for_each(|cells| cells[l] = v);
            }
        };
        if !even {
            missing(&mut work.eta, f64::NEG_INFINITY);
        }
        if self.shape.d > 1 && self.all.order > DpOrder::Value {
            self.find_likely(work);
        }
        let zero = v.all(0.0);
        let (mut max_eta, mut first, mut sum) = (v.all(f64::NEG_INFINITY), zero, zero);
        let rows = vectors::<S>(&work.eta).iter();
        for (at, (&eta, &chosen)) in rows.zip(vectors::<S>(&work.chosen)).enumerate() {
            first = v.if_above(eta, max_eta, v.all(at as f64), first);
            max_eta = v.if_above(eta, max_eta, eta, max_eta);
            sum = v.add(sum, v.if_above(chosen, zero, eta, zero));
        }
        let first = v.numbers(first).map(|at| at as usize);
        work.origin.resize(p * lanes, 0.0);
        for (j, cells) in work.origin.chunks_exact_mut(lanes).enumerate() {
            for (l, cell) in cells.iter_mut().enumerate() {
                *cell = work.x[(first[l] * p + j) * lanes + l];
            }
        }

        // With several choices, odds that are so small count as zero.
        let mut least = [f64::NEG_INFINITY; MOST];
        for (least, _) in least.iter_mut().zip(&self.ds).filter(|(_, d)| **d > 1) {
            *least = -709.0;
        }
        let least = v.of(least);
        work.odds.resize(ng * lanes, 0.0);
        let odds = vectors_mut::<S>(&mut work.odds).iter_mut();
        for (odds, &eta) in odds.zip(vectors::<S>(&work.eta)) {
            let far = v.sub(eta, max_eta);
            *odds = v.if_above(least, far, v.all(f64::NEG_INFINITY), far);
        }
        if !even {
            // `exp` is faster without infinite numbers.
            missing(&mut work.odds, 0.0);
        }
        vmath::exp(&mut work.odds);
        if !even {
            missing(&mut work.odds, 0.0);
        }
        (v.numbers(max_eta), v.numbers(sum))
    }

    /// Marks the `d` rows of each group with the largest indexes, of equal ones the first.
    #[inline(always)]
    fn find_likely(&self, work: &mut Work) {
        /// Up to so many rows, it is faster to compare all pairs of rows.
        const PAIRS: usize = 24;
        let (v, lanes) = (self.v, S::F64_LANES);
        let Work {
            eta,
            likely,
            ranks,
            by_eta,
            ..
        } = work;
        // With one choice, `z` is zero in the likeliest row.
        let mut ds = self.ds;
        ds.iter_mut().filter(|d| **d == 1).for_each(|d| *d = 0);
        likely.clear();
        likely.resize(eta.len(), 0.0);
        // Which rows are the first does depend on the sign of a zero.
        let negative_zero = (-0.0_f64).to_bits();
        let signed = eta
            .iter()
            .fold(false, |any, eta| any | (eta.to_bits() == negative_zero));
        if self.shape.ng <= PAIRS && !signed {
            ranks.clear();
            ranks.resize(eta.len(), 0.0);
            let (eta, ranks) = (vectors::<S>(eta), vectors_mut::<S>(ranks));
            let (zero, one) = (v.all(0.0), v.all(1.0));
            for (at, &own) in eta.iter().enumerate() {
                let mut rank = ranks[at];
                for (&eta, other) in eta[at + 1..].iter().zip(&mut ranks[at + 1..]) {
                    let later_first = v.if_above(eta, own, one, zero);
                    rank = v.add(rank, later_first);
                    *other = v.add(*other, v.sub(one, later_first));
                }
                ranks[at] = rank;
            }
            let ds = v.of(ds.map(|d| d as f64));
            for (likely, &rank) in vectors_mut::<S>(likely).iter_mut().zip(&*ranks) {
                *likely = v.if_above(ds, rank, one, zero);
            }
            return;
        }
        for (l, &d) in ds[..lanes].iter().enumerate().filter(|(_, d)| **d > 0) {
            let own = eta[l..].iter().step_by(lanes);
            let own = own.take(self.groups[l].rows.len()).enumerate();
            by_eta.clear();
            // The order of `f64::total_cmp`, the largest first
            by_eta.extend(own.map(|(at, eta)| {
                let bits = eta.to_bits() as i64;
                (!(bits ^ (((bits >> 63) as u64) >> 1) as i64), at)
            }));
            by_eta.select_nth_unstable(d - 1);
            for &(_, at) in &by_eta[..d] {
                likely[at * lanes + l] = 1.0;
            }
        }
    }

    /// `B(k)` for the sets of all rows, without the logarithms of the factors taken out.
    #[inline(always)]
    fn sum_values(&self, work: &mut Work, log_scale: &mut [f64; MOST]) {
        let v = self.v;
        self.start_levels(work, 0);
        if self.shape.d == 1 {
            let mut sum = v.all(0.0);
            for &odds in vectors::<S>(&work.odds) {
                sum = v.add(sum, odds);
            }
            vectors_mut::<S>(&mut work.b)[2] = sum;
            return;
        }
        for at in 0..self.shape.ng {
            let e = vectors::<S>(&work.odds)[at];
            self.add_row_to_values(vectors_mut::<S>(&mut work.b), e, self.shape.sizes(at));
            if self.shape.ng > UNSCALED_ROWS {
                self.rescale(work, log_scale);
            }
        }
    }

    /// Room for the sums, with `width` derivatives each, and for what they start from.
    #[inline(always)]
    fn start_levels(&self, work: &mut Work, width: usize) {
        let (p, levels, lanes) = (self.shape.p, self.shape.d + 2, S::F64_LANES);
        for (cells, len) in [
            (&mut work.b, levels),
            (&mut work.levels, levels * width),
            (&mut work.score, p),
        ] {
            cells.clear();
            cells.resize(len * lanes, 0.0);
        }
        work.from.resize(p * lanes, 0.0);
        work.b[lanes..2 * lanes].fill(1.0);
    }

    /// The sums where each group has one choice: `B`, and the weighted sums of `z` and `z z'`.
    #[inline(always)]
    fn sum_single<const HESSIAN: bool>(&self, work: &mut Work) -> [bool; MOST] {
        let (v, p) = (self.v, self.shape.p);
        let width = part_width(p, self.all.order) - 1;
        self.start_levels(work, width);
        let (x, origin) = (vectors::<S>(&work.x), vectors::<S>(&work.origin));
        let (odds, chosen) = (vectors::<S>(&work.odds), vectors::<S>(&work.chosen));
        let z = vectors_mut::<S>(&mut work.z);
        let score = vectors_mut::<S>(&mut work.score);
        let level = &mut vectors_mut::<S>(&mut work.levels)[2 * width..];
        let (gradient, triangle) = level.split_at_mut(p);
        let mut sum = v.all(0.0);
        for (at, (&e, &chosen)) in odds.iter().zip(chosen).enumerate() {
            sum = v.add(sum, e);
            let cells = z.iter_mut().zip(&x[at * p..][..p]).zip(origin);
            let sums = score.iter_mut().zip(&mut *gradient);
            for (((z, &x), &x0), (score, cell)) in cells.zip(sums) {
                *z = v.sub(x, x0);
                *score = v.plus(*score, chosen, *z);
                *cell = v.plus(*cell, e, *z);
            }
            if !HESSIAN {
                continue;
            }
            let mut cells = &mut *triangle;
            for a in 0..p {
                let (row, rest) = cells.split_at_mut(p - a);
                let za = z[a];
                for (cell, &zc) in row.iter_mut().zip(&z[a..]) {
                    *cell = v.plus(*cell, e, v.mul(za, zc));
                }
                cells = rest;
            }
        }
        vectors_mut::<S>(&mut work.b)[2] = sum;
        [false; MOST]
    }

    /// The recursion of [`Choices::sums`]. Tells where a sum over sets has rounded to zero.
    #[inline(always)]
    fn sum_levels<const HESSIAN: bool>(
        &self,
        work: &mut Work,
        log_scale: &mut [f64; MOST],
    ) -> [bool; MOST] {
        let (v, p, lanes) = (self.v, self.shape.p, S::F64_LANES);
        let width = part_width(p, self.all.order) - 1;
        self.start_levels(work, width);
        let one = v.all(1.0);
        let mut lost = [false; MOST];
        // Rows with odds so far
        let mut possible = [0; MOST];
        for at in 0..self.shape.ng {
            let e = vectors::<S>(&work.odds)[at];
            let likely = vectors::<S>(&work.likely)[at];
            let chosen = vectors::<S>(&work.chosen)[at];
            let row = Row {
                v,
                e,
                likely,
                other: v.sub(one, likely),
            };
            let z = vectors_mut::<S>(&mut work.z);
            let origin = vectors::<S>(&work.origin);
            let score = vectors_mut::<S>(&mut work.score);
            let sign = v.sub(row.other, likely);
            let counts = v.0.abs_f64s(v.sub(chosen, likely));
            let cells = z.iter_mut().zip(&vectors::<S>(&work.x)[at * p..][..p]);
            for (((z, &x), &x0), score) in cells.zip(origin).zip(score) {
                *z = v.mul(sign, v.sub(x, x0));
                *score = v.plus(*score, counts, *z);
            }

            let likely = &work.likely[at * lanes..][..lanes];
            let mixed = likely.iter().any(|likely| *likely != 0.0);
            let sizes = self.shape.sizes(at);
            let b = vectors_mut::<S>(&mut work.b);
            let levels = vectors_mut::<S>(&mut work.levels);
            let from = vectors_mut::<S>(&mut work.from);
            for k in sizes.clone().rev() {
                let (below, own) = levels[k * width..(k + 2) * width].split_at_mut(width);
                let b = [b[k], b[k + 1]];
                if mixed {
                    row.step::<true, HESSIAN>(below, own, z, b, from);
                } else if k > 0 {
                    row.step::<false, HESSIAN>(below, own, z, b, from);
                }
            }
            self.add_row_to_values(b, e, sizes);
            for l in 0..lanes {
                let odds = work.odds[at * lanes + l];
                possible[l] = (possible[l] + usize::from(odds != 0.0)).min(self.shape.d);
                lost[l] |= work.b[(possible[l] + 1) * lanes + l] == 0.0;
            }
            if self.shape.ng > UNSCALED_ROWS {
                let gone = self.rescale(work, log_scale);
                lost.iter_mut()
                    .zip(gone)
                    .for_each(|(lost, gone)| *lost |= gone);
            }
        }
        lost
    }

    /// The sets with this row are those one smaller without it, times its odds.
    #[inline(always)]
    fn add_row_to_values(&self, b: &mut [S::f64s], e: S::f64s, sizes: RangeInclusive<usize>) {
        let b = &mut b[*sizes.start()..=*sizes.end() + 1];
        for k in (1..b.len()).rev() {
            b[k] = self.v.plus(b[k], e, b[k - 1]);
        }
    }

    /// Takes a factor out of all sums of a group if the largest is far from 1. Tells where that
    /// rounds one of them to zero.
    #[inline(always)]
    fn rescale(&self, work: &mut Work, log_scale: &mut [f64; MOST]) -> [bool; MOST] {
        let (v, lanes) = (self.v, S::F64_LANES);
        let sums = vectors::<S>(&work.b).iter();
        let max = sums.fold(v.all(0.0), |max, &b| v.if_above(b, max, b, max));
        let max = v.numbers(max);
        let far = max.map(|max| max > 1e100 || (max > 0.0 && max < 1e-100));
        let mut gone = [false; MOST];
        if far == [false; MOST] {
            return gone;
        }
        let mut inv = [1.0; MOST];
        for l in 0..lanes {
            if far[l] {
                inv[l] = 1.0 / max[l];
                log_scale[l] += max[l].ln();
            }
        }
        for b in work.b.chunks_exact_mut(lanes) {
            for l in 0..lanes {
                let old = b[l];
                b[l] *= inv[l];
                gone[l] |= old != 0.0 && b[l] == 0.0;
            }
        }
        for cell in vectors_mut::<S>(&mut work.levels) {
            *cell = v.mul(*cell, v.of(inv));
        }
        gone
    }

    /// Turns the sums into the score and the information. Returns a sum over all of these numbers,
    /// which is not finite if one of them is not.
    #[inline(always)]
    fn finish_derivatives(&self, work: &mut Work, bd: [f64; MOST]) -> [f64; MOST] {
        let (v, p, lanes) = (self.v, self.shape.p, S::F64_LANES);
        let width = (part_width(p, self.all.order) - 1) * lanes;
        let ds = self.ds;
        let (levels, result) = (&work.levels, &mut work.result);
        result.clear();
        if ds == [self.shape.d; MOST] {
            result.extend_from_slice(&levels[(self.shape.d + 1) * width..]);
        } else {
            let cells = (0..width).map(|at| levels[(ds[at % lanes] + 1) * width + at]);
            result.extend(cells);
        }
        let (mut sums, bd) = (v.all(0.0), v.of(bd));
        let (mu, mut cells) = vectors_mut::<S>(result).split_at_mut(p);
        for mu in &mut *mu {
            *mu = v.0.div_f64s(*mu, bd);
        }
        for a in 0..if cells.is_empty() { 0 } else { p } {
            let (row, rest) = cells.split_at_mut(p - a);
            let mu_a = mu[a];
            for (cell, &mu_c) in row.iter_mut().zip(&mu[a..]) {
                *cell = v.sub(v.0.div_f64s(*cell, bd), v.mul(mu_a, mu_c));
                sums = v.add(sums, *cell);
            }
            cells = rest;
        }
        for (mu, &score) in mu.iter_mut().zip(vectors::<S>(&work.score)) {
            *mu = v.sub(score, *mu);
            sums = v.add(sums, *mu);
        }
        v.numbers(sums)
    }

    /// Writes the part of the group `l`, which has the first `cols[l]` of the columns.
    #[inline(always)]
    fn write_lane(&self, l: usize, part: f64, feasible: bool, result: &[f64], out: &mut [f64]) {
        let (p, own, lanes) = (self.shape.p, self.cols[l], S::F64_LANES);
        if !feasible {
            out.fill(0.0);
        }
        out[0] = part;
        if !feasible || self.all.order == DpOrder::Value || own == 0 {
            return;
        }
        let copy = |out: &mut [f64], first: usize| {
            let cells = result[first * lanes + l..].iter().step_by(lanes);
            out.iter_mut().zip(cells).for_each(|(out, v)| *out = *v);
        };
        let out = &mut out[1..];
        if own == p {
            copy(out, 0);
            return;
        }
        let (score, mut out) = out.split_at_mut(own);
        copy(score, 0);
        let mut first = p;
        for a in 0..if out.is_empty() { 0 } else { own } {
            let (row, rest) = out.split_at_mut(own - a);
            copy(row, first);
            (out, first) = (rest, first + p - a);
        }
    }
}

impl Shape {
    /// The sizes of the sets that the row `at` changes, and that the rows behind it can still fill
    /// up to `d` rows.
    #[inline(always)]
    fn sizes(&self, at: usize) -> RangeInclusive<usize> {
        (at + 1).saturating_sub(self.others)..=(at + 1).min(self.d)
    }
}

/// A row of each group.
struct Row<S: Simd> {
    v: Vectors<S>,
    /// The odds.
    e: S::f64s,
    /// 1 for one of the likeliest rows, and 1 for any other.
    likely: S::f64s,
    other: S::f64s,
}

impl<S: Simd> Row<S> {
    /// Adds this row to the derivatives of `B(k)`, `own`, from those of `B(k - 1)`, `below`. `b` has
    /// these two sums before the row, the second one first.
    ///
    /// A group whose row is not one of the likeliest adds `e (H' + z D'' + D' z' + b' z z')`, where
    /// the dashes stand for `below`. If it is, the sets without it change by `z D' + D z' + b z z'`,
    /// all from `own`, and those with it are `e H'`. Both are the same formula if one of its two
    /// parts gets zeros: these change nothing but the sign of a zero, which no result shows. `MIXED`
    /// tells that there is a group of the second kind.
    #[inline(always)]
    fn step<const MIXED: bool, const HESSIAN: bool>(
        &self,
        below: &[S::f64s],
        own: &mut [S::f64s],
        z: &[S::f64s],
        [b_below, b_own]: [S::f64s; 2],
        from: &mut [S::f64s],
    ) {
        let Self {
            v,
            e,
            likely,
            other,
        } = *self;
        let p = z.len();
        let (d_below, h_below) = below.split_at(p);
        let (d_own, h_own) = own.split_at_mut(p);
        let one_of = |own, below| v.plus(v.mul(likely, own), other, below);
        let mut b_from = b_below;
        // The factor of the sum of products, and that of `below` alone
        let (mut e_sum, mut e_below) = (e, v.all(0.0));
        if MIXED {
            b_from = one_of(b_own, b_below);
            e_sum = v.plus(likely, other, e);
            e_below = v.mul(likely, e);
            for ((from, &own), &below) in from.iter_mut().zip(&*d_own).zip(d_below) {
                *from = one_of(own, below);
            }
        }
        let from: &[S::f64s] = if MIXED { &from[..p] } else { d_below };
        if HESSIAN {
            let (mut cells, mut h_below) = (h_own, h_below);
            for a in 0..p {
                let (row, rest) = cells.split_at_mut(p - a);
                let (h_row, h_rest) = h_below.split_at(p - a);
                let (za, da) = (z[a], from[a]);
                let bza = v.mul(b_from, za);
                let terms = h_row.iter().zip(&from[a..]).zip(&z[a..]);
                for (cell, ((&h, &dc), &zc)) in row.iter_mut().zip(terms) {
                    let start = if MIXED { v.mul(other, h) } else { h };
                    let sum = v.plus(v.plus(v.plus(start, za, dc), zc, da), bza, zc);
                    *cell = v.plus(*cell, e_sum, sum);
                    if MIXED {
                        *cell = v.plus(*cell, e_below, h);
                    }
                }
                (cells, h_below) = (rest, h_rest);
            }
        }
        for ((cell, &d), &z) in d_own.iter_mut().zip(d_below).zip(z) {
            let start = if MIXED { v.mul(other, d) } else { d };
            *cell = v.plus(*cell, e_sum, v.plus(start, b_from, z));
            if MIXED {
                *cell = v.plus(*cell, e_below, d);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers that look random, from -1 to 1.
    struct Numbers(u64);

    impl Numbers {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(11);
            ((self.0 >> 11) as f64 / (1u64 << 52) as f64) - 1.0
        }

        fn below(&mut self, n: usize) -> usize {
            (((self.next() + 1.0) / 2.0 * n as f64) as usize).min(n - 1)
        }
    }

    /// Groups in one set of data, whose rows are not in one piece.
    struct Data {
        x: Vec<f64>,
        y: Vec<bool>,
        off: Vec<f64>,
        groups: Vec<(Vec<usize>, usize)>,
    }

    fn data(
        numbers: &mut Numbers,
        p: usize,
        shapes: &[(usize, usize)],
        mut x: impl FnMut(&mut Numbers, usize) -> f64,
        mut off: impl FnMut(&mut Numbers) -> f64,
    ) -> Data {
        let n = shapes.iter().map(|(ng, _)| ng).sum::<usize>();
        let mut places: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            places.swap(i, numbers.below(i + 1));
        }
        let (mut y, mut groups) = (vec![false; n], Vec::new());
        for &(ng, d) in shapes {
            let rows = places.split_off(places.len() - ng);
            let mut chosen = rows.clone();
            for i in (1..ng).rev() {
                chosen.swap(i, numbers.below(i + 1));
            }
            chosen[..d].iter().for_each(|&i| y[i] = true);
            groups.push((rows, d));
        }
        Data {
            x: (0..n * p).map(|at| x(numbers, at % p.max(1))).collect(),
            y,
            off: (0..n).map(|_| off(numbers)).collect(),
            groups,
        }
    }

    /// How many numbers a vector has, in browsers and on other processors. 0: as on this one.
    const VECTORS: [usize; 4] = [0, 2, 4, 8];

    /// [`Evaluation::write_parts`] with vectors of so many numbers. Tells which groups are written,
    /// and how many of them the lanes have done.
    fn write_in_vectors(
        numbers: usize,
        all: &Evaluation<'_>,
        groups: &[Member<'_>],
        work: &mut Work,
        out: &mut [f64],
        at: &[usize],
    ) -> ([bool; LANES], usize) {
        if numbers == 0 {
            let again = all.write_parts(groups, work, out, at);
            let alone = usize::from(groups.len() == 1);
            return ([true; LANES], groups.len() - again - alone);
        }
        let batch = Batch {
            all,
            groups,
            at,
            work,
            out,
        };
        let found = match numbers {
            2 => pulp::Scalar128b.vectorize(batch),
            4 => pulp::Scalar256b.vectorize(batch),
            _ => pulp::Scalar512b.vectorize(batch),
        };
        (found, found.iter().filter(|found| **found).count())
    }

    /// All parts of `data` in batches of up to `size` groups, against one group at a time. Returns
    /// how many groups the lanes have done themselves, for the vectors where these are the fewest.
    fn compare(data: &Data, b: &[f64], size: usize, what: &str) -> usize {
        let p = b.len();
        let mut work = Work::default();
        let mut done = [0; VECTORS.len()];
        for order in [DpOrder::Value, DpOrder::Gradient, DpOrder::Hessian] {
            let all = Evaluation {
                y: &data.y,
                off: &data.off,
                b,
                order,
            };
            let members: Vec<Member<'_>> = data
                .groups
                .iter()
                .map(|(rows, d)| Member {
                    rows,
                    d: *d,
                    cols: None,
                    x: &data.x,
                })
                .collect();
            let width = part_width(p, order);
            for members in members.chunks(size) {
                assert!(members.iter().all(|m| m.joins(&members[0])), "{what}");
                let at: Vec<usize> = (0..members.len()).map(|l| l * width).collect();
                let mut old = vec![f64::NAN; width * members.len()];
                for (member, old) in members.iter().zip(old.chunks_mut(width)) {
                    all.write_part(member, old);
                }
                for (vector, done) in VECTORS.into_iter().zip(&mut done) {
                    let mut new = vec![f64::NAN; width * members.len()];
                    let (found, own) =
                        write_in_vectors(vector, &all, members, &mut work, &mut new, &at);
                    *done += own;
                    for (at, (old, new)) in old.iter().zip(&new).enumerate() {
                        let (group, cell) = (at / width, at % width);
                        let shape = (members[group].rows.len(), members[group].d);
                        // Nothing adds a part to a sum that is -0.0.
                        let same = old + 0.0 == new + 0.0 || old.is_nan() && new.is_nan();
                        assert!(
                            same || !found[group],
                            "{what} {shape:?} p={p} [{cell}] in vectors of {vector}: {old:e} vs {new:e}"
                        );
                    }
                }
            }
        }
        done.into_iter().fold(usize::MAX, usize::min)
    }

    #[test]
    fn all_small_shapes_side_by_side() {
        let mut numbers = Numbers(7);
        for ng in 2..=40 {
            let p = ng % 13;
            let shapes: Vec<_> = (1..ng).flat_map(|d| [(ng, d); LANES]).collect();
            let data = data(
                &mut numbers,
                p,
                &shapes,
                |r, _| r.next() * 2.0,
                |r| r.next() * 0.3,
            );
            let b: Vec<f64> = (0..p).map(|_| numbers.next()).collect();
            assert!(compare(&data, &b, LANES, "all shapes") > 0);
        }
    }

    /// Groups of other sizes, with other numbers of choices, and batches that are not full.
    #[test]
    fn uneven_groups_side_by_side() {
        let mut numbers = Numbers(19);
        for round in 0..60 {
            let p = round % 8;
            let single = round % 5 == 0;
            let shapes: Vec<_> = (0..23)
                .map(|_| {
                    let ng = 2 + numbers.below(if single { 9 } else { 60 });
                    let d = 1 + numbers.below(ng - 1);
                    (ng.max(3), if single { 1 } else { d.max(2) })
                })
                .collect();
            let scale = [0.0, 0.7, 4.0, 60.0][round % 4];
            let data = data(
                &mut numbers,
                p,
                &shapes,
                |r, j| match j % 3 {
                    0 => r.next() * 3.0,
                    1 => f64::from(u8::from(r.next() > 0.3)),
                    _ => (r.next() * 2.0).round(),
                },
                |r| [0.0, r.next()][round % 2],
            );
            let b: Vec<f64> = (0..p).map(|_| numbers.next() * scale).collect();
            for size in 1..=LANES {
                compare(&data, &b, size, &format!("round {round} by {size}"));
            }
        }
    }

    /// Ties, both zeros, perfect prediction, odds below `e^-709`, sums that round to zero, and
    /// indexes that are not finite.
    #[test]
    fn extreme_indexes_side_by_side() {
        let mut numbers = Numbers(3);
        let shapes = [
            (6, 3),
            (6, 3),
            (6, 3),
            (6, 3),
            (9, 2),
            (9, 7),
            (8, 2),
            (12, 11),
        ];
        let single = [(6, 1), (3, 1), (2, 1), (7, 1), (6, 1)];
        for (round, scale) in [
            0.0, -0.0, 1.0, 100.0, 300.0, 720.0, 5e3, 1e155, 1e200, 1e308,
        ]
        .into_iter()
        .cycle()
        .take(400)
        .enumerate()
        {
            for shapes in [&shapes[..], &single] {
                let p = [1, 3, 5][round % 3];
                let data = data(
                    &mut numbers,
                    p,
                    shapes,
                    |r, j| match (round + j) % 4 {
                        0 => (r.next() * 2.0).round(),
                        1 => r.next(),
                        2 => [0.0, -0.0, 1.0][r.below(3)],
                        _ => r.next() * scale,
                    },
                    |r| [0.0, -0.0, r.next() * scale][r.below(3)],
                );
                let b: Vec<f64> = (0..p)
                    .map(|j| [scale, numbers.next(), -0.0][(round + j) % 3])
                    .collect();
                compare(&data, &b, LANES, &format!("round {round} scale {scale:e}"));
            }
        }
    }

    /// Groups that need rescaling, up to the point where some sums round to zero.
    #[test]
    fn large_groups_side_by_side() {
        let mut numbers = Numbers(23);
        for (ng, d, scale) in [
            (301, 150, 0.4),
            (400, 200, 1.0),
            (400, 13, 9.0),
            (400, 390, 30.0),
            (1000, 500, 1.0),
            (1000, 480, 40.0),
            (1000, 1, 3.0),
        ] {
            let data = data(
                &mut numbers,
                2,
                &[(ng, d); 5],
                |r, _| r.next() * scale,
                |_| 0.0,
            );
            let own = compare(&data, &[1.0, -0.5], LANES, "large");
            assert!(own > 0 || scale > 9.0, "ng={ng} d={d}");
        }
    }

    /// Groups with columns of their own, as many as each needs.
    #[test]
    fn own_columns_side_by_side() {
        let mut numbers = Numbers(41);
        let b: Vec<f64> = (0..9).map(|_| numbers.next()).collect();
        let shapes = [(5, 2), (7, 3), (5, 4), (4, 2), (9, 5)];
        let data = data(&mut numbers, 0, &shapes, |_, _| 0.0, |r| r.next());
        let cols: [&[u32]; 5] = [&[0, 3], &[1, 2, 8], &[], &[4], &[0, 1, 5, 6, 7]];
        let own: Vec<Vec<f64>> = (cols.iter().zip(shapes))
            .map(|(cols, (ng, _))| (0..cols.len() * ng).map(|_| numbers.next()).collect())
            .collect();
        let members: Vec<Member<'_>> = (0..5)
            .map(|g| Member {
                rows: &data.groups[g].0,
                d: shapes[g].1,
                cols: Some(cols[g]),
                x: &own[g],
            })
            .collect();
        for order in [DpOrder::Value, DpOrder::Gradient, DpOrder::Hessian] {
            let all = Evaluation {
                y: &data.y,
                off: &data.off,
                b: &b,
                order,
            };
            for members in members.windows(LANES) {
                let widths = members
                    .iter()
                    .map(|m| part_width(m.cols.unwrap().len(), order));
                let mut at = vec![0];
                at.extend(widths.scan(0, |sum, width| {
                    *sum += width;
                    Some(*sum)
                }));
                let mut old = vec![f64::NAN; at[LANES]];
                for (member, at) in members.iter().zip(&at) {
                    all.write_part(member, &mut old[*at..]);
                }
                for vector in VECTORS {
                    let mut new = vec![f64::NAN; at[LANES]];
                    let (work, at) = (&mut Work::default(), &at[..LANES]);
                    let (_, own) = write_in_vectors(vector, &all, members, work, &mut new, at);
                    assert_eq!(own, LANES, "in vectors of {vector}");
                    for (old, new) in old.iter().zip(&new) {
                        assert_eq!((old + 0.0).to_bits(), (new + 0.0).to_bits());
                    }
                }
            }
        }
    }

    /// `cargo test --profile release-parity -p rustata-mata --lib choice_sets -- --ignored --nocapture`
    #[test]
    #[ignore = "prints times"]
    fn times() {
        let mut numbers = Numbers(1);
        for (ng, d, p) in [
            (3, 1, 4),
            (10, 1, 4),
            (10, 1, 10),
            (10, 5, 4),
            (10, 5, 10),
            (30, 15, 4),
            (30, 15, 10),
            (100, 50, 4),
            (100, 50, 10),
            (3, 1, 30),
            (10, 1, 40),
            (10, 5, 40),
            (40, 4, 4),
            (40, 4, 30),
            (40, 36, 4),
            (40, 36, 30),
            (200, 20, 3),
            (200, 180, 3),
            (200, 180, 30),
        ] {
            let count = (3000_usize / ng).next_multiple_of(LANES);
            let data = data(
                &mut numbers,
                p,
                &vec![(ng, d); count],
                |r, _| r.next() * 2.0,
                |_| 0.0,
            );
            let b: Vec<f64> = (0..p).map(|_| numbers.next()).collect();
            let mut text = format!("ng={ng} d={d} p={p}:");
            for order in [DpOrder::Value, DpOrder::Hessian] {
                let all = Evaluation {
                    y: &data.y,
                    off: &data.off,
                    b: &b,
                    order,
                };
                let members: Vec<Member<'_>> = data
                    .groups
                    .iter()
                    .map(|(rows, d)| Member {
                        rows,
                        d: *d,
                        cols: None,
                        x: &data.x,
                    })
                    .collect();
                let width = part_width(p, order);
                let mut out = vec![0.0; width * LANES];
                let at: Vec<usize> = (0..LANES).map(|l| l * width).collect();
                let mut work = Work::default();
                let (mut old, mut new) = (f64::MAX, f64::MAX);
                for _ in 0..25 {
                    let start = std::time::Instant::now();
                    for member in &members {
                        all.write_part(member, &mut out);
                    }
                    old = old.min(start.elapsed().as_secs_f64());
                    let start = std::time::Instant::now();
                    for members in members.chunks(LANES) {
                        all.write_parts(members, &mut work, &mut out, &at);
                    }
                    new = new.min(start.elapsed().as_secs_f64());
                }
                let per_row = 1e9 / (count * ng) as f64;
                text += &format!("  {:7.1} -> {:6.1} ns", old * per_row, new * per_row);
                // How many groups one after the other take as long as a batch
                text += &format!(" ({:.2})", new / old * LANES as f64);
            }
            println!("{text}");
        }
    }
}
