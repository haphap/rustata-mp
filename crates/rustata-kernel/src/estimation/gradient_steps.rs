//! The gradients that a numerical Hessian needs: at a parameter vector with each coefficient moved
//! up and down by a step.
//!
//! The points are computed in groups, and all groups for one block of rows before the next block,
//! while its regressors are in the cache. The points of a group differ in few coefficients: they
//! share the sum of the products before those, and each of the products behind them. Every sum adds
//! the terms of the gradient at a single point in the same order, so it has the same bits.

use std::ops::Range;

use faer::traits::pulp::{Arch, Simd, WithSimd};

use crate::estimation::design_rows::add_dots;
use crate::parallel::for_each_task;

/// Coefficients that a group moves, and the points at which that needs the gradient.
pub(crate) const MOVED: usize = 4;
pub(crate) const POINTS: usize = 2 * MOVED;

/// Rows whose terms are added up together.
pub(crate) const ROW_BLOCK: usize = 64;

/// A number for each row of a block at each point of a group.
pub(crate) type Block = [[f64; POINTS]; ROW_BLOCK];

/// A linear index `start_i + x_i b[first..first + k]`, summed from left to right.
pub(crate) struct Equation<'a> {
    pub first: usize,
    pub k: usize,
    pub x: &'a [f64],
    /// `None` stands for the start of `Iterator::sum`.
    pub start: Option<&'a [f64]>,
}

/// A log likelihood of linear indexes and further parameters, which are the last ones.
pub(crate) trait StepModel: Sync {
    /// What the points of a group need besides the linear indexes.
    type Points: Send;

    fn weights(&self) -> &[f64];
    fn equations(&self) -> Vec<Equation<'_>>;

    /// The derivatives of the log likelihood of each of the `rows` in the linear indexes, given
    /// in `index`, and in the further parameters.
    fn derivatives(
        &self,
        points: &mut Self::Points,
        rows: Range<usize>,
        index: &[Block],
        d: &mut [Block],
    );
}

/// The gradient with coefficient `first + c` moved up (point `2c`) and down (point `2c + 1`).
pub(crate) struct StepGroup<P> {
    pub first: usize,
    pub points: P,
    /// Element `j` of the gradient at each point.
    pub grad: Vec<[f64; POINTS]>,
}

impl<P> StepGroup<P> {
    /// Writes column `first + c` of the negative Hessian, the central difference for a step of `h`.
    /// Where a point does not `exist`, its gradient counts as zero.
    pub(crate) fn write_column(&self, c: usize, h: f64, exist: [bool; 2], neg_h: &mut [f64]) {
        let inv2h = 0.5 / h;
        let p = self.grad.len();
        for (row, grad) in neg_h.chunks_exact_mut(p).zip(&self.grad) {
            let up = if exist[0] { grad[2 * c] } else { 0.0 };
            let down = if exist[1] { grad[2 * c + 1] } else { 0.0 };
            row[self.first + c] = -(up - down) * inv2h;
        }
    }
}

/// The gradients of `model` at `b` with each coefficient `j` moved up and down by `h[j]`, where
/// `points` gives what the points of the group need that starts at a coefficient.
pub(crate) fn gradients_at_steps<M: StepModel>(
    model: &M,
    b: &[f64],
    h: &[f64],
    threads: usize,
    points: impl Fn(usize) -> M::Points,
) -> Vec<StepGroup<M::Points>> {
    let dim = b.len();
    let mut groups: Vec<_> = (0..dim)
        .step_by(MOVED)
        .map(|first| StepGroup {
            first,
            points: points(first),
            grad: vec![[0.0; POINTS]; dim],
        })
        .collect();
    // A thread is worth its start from some milliseconds of work on.
    let work = model
        .weights()
        .len()
        .saturating_mul(dim.saturating_mul(dim));
    let threads = if work < 1_000_000 { 1 } else { threads };
    let per_task = groups.len().div_ceil(threads).max(1);
    let tasks = groups.chunks_mut(per_task).map(|groups| StepTask {
        model,
        b,
        h,
        groups,
    });
    for_each_task(threads, tasks.collect(), |task| Arch::new().dispatch(task));
    groups
}

/// Consecutive groups of [`gradients_at_steps`].
struct StepTask<'a, M: StepModel> {
    model: &'a M,
    b: &'a [f64],
    h: &'a [f64],
    groups: &'a mut [StepGroup<M::Points>],
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl<M: StepModel> WithSimd for StepTask<'_, M> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let equations = self.model.equations();
        let weights = self.model.weights();
        let first = self.groups.first().map_or(0, |group| group.first);
        let indexed = equations.iter().map(|eq| eq.k).sum::<usize>();
        // Per equation: its whole sum, the part before the group, and the index at each point.
        let mut whole = vec![[0.0; ROW_BLOCK]; equations.len()];
        let mut before = whole.clone();
        let mut index = vec![[[0.0; POINTS]; ROW_BLOCK]; equations.len()];
        let mut d = vec![[[0.0; POINTS]; ROW_BLOCK]; equations.len() + self.b.len() - indexed];
        let mut tiles: Vec<_> = equations.iter().map(|eq| Tiles::new(eq.k)).collect();
        for start in (0..weights.len()).step_by(ROW_BLOCK) {
            let rows = start..(start + ROW_BLOCK).min(weights.len());
            let n = rows.len();
            let mut w = [1.0; ROW_BLOCK];
            w[..n].copy_from_slice(&weights[rows.clone()]);
            for ((eq, before), whole) in equations.iter().zip(&mut before).zip(&mut whole) {
                let x = &eq.x[rows.start * eq.k..rows.end * eq.k];
                let b = &self.b[eq.first..eq.first + eq.k];
                let done = first.saturating_sub(eq.first).min(eq.k);
                match eq.start {
                    Some(start) => before[..n].copy_from_slice(&start[rows.clone()]),
                    None => before.fill(std::iter::empty::<f64>().sum()),
                }
                add_dots(x, eq.k, &b[..done], 0, &mut before[..n]);
                *whole = *before;
                add_dots(x, eq.k, b, done, &mut whole[..n]);
            }
            for (eq, tiles) in equations.iter().zip(&mut tiles) {
                tiles.fill(&eq.x[rows.start * eq.k..rows.end * eq.k], eq.k);
            }
            for group in &mut *self.groups {
                for (e, eq) in equations.iter().enumerate() {
                    let x = &eq.x[rows.start * eq.k..rows.end * eq.k];
                    let from = group.first.saturating_sub(eq.first).min(eq.k);
                    let to = (group.first + MOVED).saturating_sub(eq.first).min(eq.k);
                    let out = &mut index[e][..n];
                    if from == to {
                        for (out, whole) in out.iter_mut().zip(&whole[e]) {
                            *out = [*whole; POINTS];
                        }
                        continue;
                    }
                    let all = eq.first..eq.first + eq.k;
                    let (b, h) = (&self.b[all.clone()], &self.h[all]);
                    let point = 2 * (eq.first + from - group.first);
                    let before = &mut before[e][..n];
                    dots_at_steps(x, b, h, from..to, point, before, out);
                    add_dots(x, eq.k, &b[..to], from, before);
                }
                self.model
                    .derivatives(&mut group.points, rows.clone(), &index, &mut d);
                let (in_index, further) = d.split_at(equations.len());
                for ((eq, tiles), d) in equations.iter().zip(&tiles).zip(in_index) {
                    let cells = &mut group.grad[eq.first..eq.first + eq.k];
                    tiles.add_products(d, &w, n, cells);
                }
                for (cells, d) in group.grad[indexed..].iter_mut().zip(further) {
                    for (d, w) in d[..n].iter().zip(&w) {
                        for (cell, d) in cells.iter_mut().zip(d) {
                            *cell += w * d;
                        }
                    }
                }
            }
        }
    }
}

/// Writes `sums[i] + sum_j x_ij b_j` over the columns from `moved.start` on to `out[i]`, where
/// the points from `point` on move the coefficients `moved` by `h`, up and down in turn.
#[inline(always)]
fn dots_at_steps(
    x: &[f64],
    b: &[f64],
    h: &[f64],
    moved: Range<usize>,
    point: usize,
    sums: &[f64],
    out: &mut [[f64; POINTS]],
) {
    let k = b.len();
    let mut coefs = [[0.0; POINTS]; MOVED];
    for (c, (coefs, j)) in coefs.iter_mut().zip(moved.clone()).enumerate() {
        *coefs = [b[j]; POINTS];
        coefs[point + 2 * c] = b[j] + h[j];
        coefs[point + 2 * c + 1] = b[j] - h[j];
    }
    // Several rows at a time: the next product of a row has to wait for the sum with this one.
    const ROWS: usize = 4;
    let n = sums.len();
    for start in (0..n).step_by(ROWS) {
        let rows = ROWS.min(n - start);
        let (all, mut x, mut acc) = (x, [&x[..0]; ROWS], [[0.0; POINTS]; ROWS]);
        for (r, (x, acc)) in x.iter_mut().zip(&mut acc).enumerate() {
            // The last row stands for those that the last group lacks.
            let row = start + r.min(rows - 1);
            (*x, *acc) = (&all[row * k..][..k], [sums[row]; POINTS]);
        }
        for (coefs, j) in coefs.iter().zip(moved.clone()) {
            for (acc, x) in acc.iter_mut().zip(&x) {
                for (sum, b) in acc.iter_mut().zip(coefs) {
                    *sum += x[j] * b;
                }
            }
        }
        for j in moved.end..k {
            for (acc, x) in acc.iter_mut().zip(&x) {
                let term = x[j] * b[j];
                for sum in acc {
                    *sum += term;
                }
            }
        }
        out[start..start + rows].copy_from_slice(&acc[..rows]);
    }
}

/// The regressors of an equation in a block of rows, four columns side by side. Each group passes
/// over them once per four columns, and would otherwise take one cache line of each row for that.
struct Tiles(Vec<[[f64; 4]; ROW_BLOCK]>);

impl Tiles {
    fn new(k: usize) -> Self {
        Self(vec![[[0.0; 4]; ROW_BLOCK]; k.div_ceil(4)])
    }

    #[inline(always)]
    fn fill(&mut self, x: &[f64], k: usize) {
        for (r, row) in x.chunks_exact(k.max(1)).enumerate() {
            let (whole, rest) = row.as_chunks::<4>();
            for (tile, x) in self.0.iter_mut().zip(whole) {
                tile[r] = *x;
            }
            if !rest.is_empty() {
                self.0[whole.len()][r][..rest.len()].copy_from_slice(rest);
            }
        }
    }

    /// Adds `w_i (d_i x_ij)` over the first `n` rows `i` to `cells[j]`, for each of the factors `d_i`.
    #[inline(always)]
    fn add_products(&self, d: &Block, w: &[f64; ROW_BLOCK], n: usize, cells: &mut [[f64; POINTS]]) {
        // Rows whose factors are all zero add nothing.
        let mut rows = [0; ROW_BLOCK];
        let mut kept = 0;
        for (r, d) in d[..n].iter().enumerate() {
            rows[kept] = r;
            kept += usize::from(d.iter().fold(false, |any, d| any | (*d != 0.0)));
        }
        let rows = &rows[..kept];
        if w.iter().all(|w| *w == 1.0) {
            self.add_weighted_products::<true>(rows, d, w, cells);
        } else {
            self.add_weighted_products::<false>(rows, d, w, cells);
        }
    }

    /// [`Self::add_products`] of these rows; `UNIT` tells that the weights are 1.
    #[inline(always)]
    fn add_weighted_products<const UNIT: bool>(
        &self,
        rows: &[usize],
        d: &Block,
        w: &[f64; ROW_BLOCK],
        cells: &mut [[f64; POINTS]],
    ) {
        for (x, cells) in self.0.iter().zip(cells.chunks_mut(4)) {
            // The sums stay in registers.
            let mut sums = [[0.0; POINTS]; 4];
            sums[..cells.len()].copy_from_slice(cells);
            for r in rows {
                // The remainder changes nothing; it spares the loop all bounds checks.
                let r = r % ROW_BLOCK;
                for (sums, x) in sums.iter_mut().zip(&x[r]) {
                    for (sum, d) in sums.iter_mut().zip(&d[r]) {
                        *sum += if UNIT { d * x } else { w[r] * (d * x) };
                    }
                }
            }
            cells.copy_from_slice(&sums[..cells.len()]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Row `i` adds `w_i sum_e sin(index_e + i) exp(a_e)`, with one further parameter per equation.
    struct Model {
        n: usize,
        k: Vec<usize>,
        x: Vec<Vec<f64>>,
        starts: Vec<Option<Vec<f64>>>,
        w: Vec<f64>,
    }

    impl StepModel for Model {
        /// The further parameters at each point.
        type Points = Vec<[f64; POINTS]>;

        fn weights(&self) -> &[f64] {
            &self.w
        }

        fn equations(&self) -> Vec<Equation<'_>> {
            let mut first = 0;
            (self.k.iter().zip(&self.x).zip(&self.starts))
                .map(|((&k, x), start)| {
                    first += k;
                    let start = start.as_deref();
                    Equation {
                        first: first - k,
                        k,
                        x,
                        start,
                    }
                })
                .collect()
        }

        fn derivatives(
            &self,
            points: &mut Self::Points,
            rows: Range<usize>,
            index: &[Block],
            d: &mut [Block],
        ) {
            for (e, a) in points.iter().enumerate() {
                for (r, i) in rows.clone().enumerate() {
                    for (point, a) in a.iter().enumerate() {
                        let [first, second] = derivatives(i, index[e][r][point], *a);
                        d[e][r][point] = first;
                        d[self.k.len() + e][r][point] = second;
                    }
                }
            }
        }
    }

    /// In the index and in the further parameter. Whole rows have a zero first one.
    fn derivatives(i: usize, index: f64, a: f64) -> [f64; 2] {
        let at = index + i as f64;
        let first = if i.is_multiple_of(5) {
            0.0
        } else {
            at.cos() * a.exp()
        };
        [first, at.sin() * a.exp()]
    }

    /// The gradient at one point, row by row.
    fn gradient(model: &Model, b: &[f64]) -> Vec<f64> {
        let mut grad = vec![0.0; b.len()];
        let indexed: usize = model.k.iter().sum();
        for i in 0..model.n {
            for (e, eq) in model.equations().iter().enumerate() {
                let row = &eq.x[i * eq.k..(i + 1) * eq.k];
                let products = row.iter().zip(&b[eq.first..]).map(|(x, b)| x * b);
                let index = match eq.start {
                    Some(start) => products.fold(start[i], |sum, product| sum + product),
                    None => products.sum(),
                };
                let [d, further] = derivatives(i, index, b[indexed + e]);
                for (cell, x) in grad[eq.first..].iter_mut().zip(row) {
                    *cell += model.w[i] * (d * x);
                }
                grad[indexed + e] += model.w[i] * further;
            }
        }
        grad
    }

    #[test]
    fn gradients_at_steps_match_the_gradient_at_each_point() {
        let wave = |i: usize, f: f64| (i as f64 * f).sin();
        let block = ROW_BLOCK;
        let sizes = [
            (1, vec![1]),
            (block - 1, vec![3, 0]),
            (block, vec![2, 5]),
            (30, vec![9, 3, 4]),
        ];
        // Large enough for the threads.
        let large = (2_200, vec![40, 27]);
        for (n, k) in sizes
            .into_iter()
            .chain([(2 * block + 1, vec![4, 4]), large])
        {
            for unit in [true, false] {
                let x = |k: &usize| (0..n * k).map(|i| wave(i, 0.7)).collect();
                let start = |e: usize| {
                    e.is_multiple_of(2)
                        .then(|| (0..n).map(|i| wave(i, 0.4)).collect())
                };
                let model = Model {
                    n,
                    x: k.iter().map(x).collect(),
                    starts: (0..k.len()).map(start).collect(),
                    w: (0..n)
                        .map(|i| if unit { 1.0 } else { [0.0, 0.7, 3.0][i % 3] })
                        .collect(),
                    k: k.clone(),
                };
                let dim = k.iter().sum::<usize>() + k.len();
                let b: Vec<f64> = (0..dim).map(|j| wave(j + 1, 1.1)).collect();
                let h: Vec<f64> = (0..dim).map(|j| 1e-6 * (1 + j) as f64).collect();
                // The gradients with coefficient `j` moved; there is no coefficient `dim`.
                let old: Vec<[Vec<f64>; 2]> = (0..dim.next_multiple_of(MOVED))
                    .map(|j| {
                        [1.0, -1.0].map(|sign| {
                            let mut b = b.clone();
                            (b.get_mut(j).into_iter()).for_each(|b| *b += sign * h[j]);
                            gradient(&model, &b)
                        })
                    })
                    .collect();
                let points = |first: usize| {
                    let at = |j: usize, point: usize| match point {
                        _ if first + point / 2 != j => b[j],
                        _ if point.is_multiple_of(2) => b[j] + h[j],
                        _ => b[j] - h[j],
                    };
                    let further = dim - k.len()..dim;
                    further
                        .map(|j| std::array::from_fn(|point| at(j, point)))
                        .collect()
                };
                for threads in [1, 3] {
                    let groups = gradients_at_steps(&model, &b, &h, threads, points);
                    assert_eq!(groups.len(), dim.div_ceil(MOVED));
                    for (old, new) in old.chunks_exact(MOVED).zip(&groups) {
                        for (point, old) in old.iter().flatten().enumerate() {
                            for (old, new) in old.iter().zip(&new.grad) {
                                let what = format!("n={n} k={k:?} {threads} threads {point}");
                                assert_eq!(old.to_bits(), new[point].to_bits(), "{what}");
                            }
                        }
                    }
                }
            }
        }
    }
}
