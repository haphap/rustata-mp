//! The factor of a design with many dummies, for the cost of the products that are not zero.
//!
//! Two dummies of a factor never share a row, so their product is zero, and with 3,000 firms almost
//! all products are. But a column that is eliminated leaves products between all columns that it has
//! products with, and the constant has some with every dummy. So the columns that have products with few
//! others go first here, in blocks that have none with each other, like the dummy of a firm and its
//! slope. The rest is the border: the constant, full columns, and the levels of small factors.
//!
//! ```text
//!     R = | B  C |     R^-1 = | B^-1  -B^-1 C T |     B: blocks along the diagonal
//!         | 0  D |            | 0         T     |     T = D^-1
//! ```
//!
//! So the inverse of the products is `M M'` for the few columns `M` on the right of `R^-1`, and the
//! small `B^-1 B^-T` along the diagonal. All of it is computed in double-double and rounded once.
//!
//! Which of the regressors that depend on each other is omitted does not depend on the order here: see
//! [`omitted_in_order`] for how they are found, and [`Solver::is_certain`] for the proof.

use faer::linalg::matmul::matmul;
use faer::traits::pulp::Arch;
use faer::{Accum, Mat, MatMut, MatRef, Par};
use rustata_mata::dense;

use super::{Double, Normalize, Scale, Subtract, Sums, add, add_products_of_rows};
use crate::estimation::gram::clear_upper_avx_state;

/// With fewer listed columns than this the other way takes a few milliseconds at most.
pub(in crate::estimation) const MIN_LISTED: usize = 256;

/// A regressor that has less than this part of its square left beside all others is a case for the
/// other way. It is twice the largest `limit` of a caller.
const LEAST_LEFT: f64 = 2e-8;

/// `(X'WX)^-1` and what follows from it, for the regressors that are kept.
pub(super) struct BlockFactor {
    pub(super) kept: Vec<usize>,
    /// One row for every column of the border, one column for every regressor.
    across: Mat<f64>,
    /// The elements `(i, j, value)`, `i <= j`, of the blocks.
    within: Vec<(usize, usize, f64)>,
    /// The square that all other regressors leave of each one.
    pub(super) left: Vec<f64>,
    /// At least the growth of an error of the products.
    growth: f64,
    /// Those of the outcome, and the square that is left of it, if there is an outcome.
    pub(super) coefficients: Vec<f64>,
    pub(super) rest: f64,
}

impl BlockFactor {
    pub(super) fn inverse_products(&self) -> Mat<f64> {
        let k = self.kept.len();
        let mut products = Mat::zeros(k, k);
        self.add_inverse_to(products.as_mut());
        products
    }

    /// Writes the inverse to a matrix of zeros.
    pub(super) fn add_inverse_to(&self, mut upper: MatMut<'_, f64>) {
        if self.across.nrows() > 0 {
            add_products_of_rows(upper.as_mut(), self.across.as_ref());
        }
        for &(i, j, value) in &self.within {
            upper[(i, j)] += value;
        }
        copy_upper_to_lower(upper);
    }

    /// Writes `factor A^-1 M A^-1` to a matrix of zeros, for a symmetric `M`.
    ///
    /// The inverse is `D + W'W` for the blocks `D` and a few rows `W`. So the result is `D M D`, which is as
    /// empty as `M`, and `Z'W + W'Z` for `Z = W M D + W M W'W / 2`.
    pub(super) fn add_sandwich_to(
        &self,
        meat: MatRef<'_, f64>,
        factor: f64,
        mut upper: MatMut<'_, f64>,
    ) {
        let (q, k) = (self.across.nrows(), self.across.ncols());
        let w = self.across.as_ref();
        let mut with_meat = Mat::<f64>::zeros(q, k);
        matmul(with_meat.as_mut(), Accum::Add, w, meat, 1.0, Par::Seq);
        let mut inner = Mat::<f64>::zeros(q, q);
        let half = 0.5 * factor;
        let transposed = w.transpose();
        matmul(
            inner.as_mut(),
            Accum::Add,
            with_meat.as_ref(),
            transposed,
            half,
            Par::Seq,
        );
        let mut z = Mat::<f64>::zeros(q, k);
        matmul(z.as_mut(), Accum::Add, inner.as_ref(), w, 1.0, Par::Seq);
        let mut blocks: Vec<Vec<(usize, f64)>> = vec![Vec::new(); k];
        for (i, j, value) in self.within_both_ways() {
            blocks[i].push((j, value));
            for (z, v) in z
                .col_as_slice_mut(i)
                .iter_mut()
                .zip(with_meat.col_as_slice(j))
            {
                *z += factor * value * v;
            }
        }
        if q > 0 {
            for (left, right) in [(z.as_ref(), w), (w, z.as_ref())] {
                dense::add_upper_products(upper.as_mut(), left, right);
            }
        }
        clear_upper_avx_state();
        for (j, of_j) in blocks
            .iter()
            .enumerate()
            .filter(|(_, block)| !block.is_empty())
        {
            for (i, of_i) in blocks.iter().enumerate() {
                let cell = meat[(i, j)];
                if cell == 0.0 {
                    continue;
                }
                for &(b, right) in of_j {
                    for &(a, left) in of_i.iter().filter(|&&(a, _)| a <= b) {
                        upper[(a, b)] += factor * left * cell * right;
                    }
                }
            }
        }
        copy_upper_to_lower(upper);
    }

    /// The elements `(i, j, value)` of the blocks above and below the diagonal.
    fn within_both_ways(&self) -> impl Iterator<Item = (usize, usize, f64)> {
        let below = |&&(i, j, _): &&(usize, usize, f64)| i != j;
        let below = (self.within.iter().filter(below)).map(|&(i, j, value)| (j, i, value));
        self.within.iter().copied().chain(below)
    }

    /// `A^-1 v`. The sums over all columns are in double-double.
    pub(super) fn inverse_times(&self, v: &[f64]) -> Vec<f64> {
        let q = self.across.nrows();
        let (mut hi, mut lo) = (vec![0.0; q], vec![0.0; q]);
        for (j, v) in v.iter().enumerate() {
            let sums = hi.iter_mut().zip(&mut lo);
            for ((hi, lo), &across) in sums.zip(self.across.col_as_slice(j)) {
                add(hi, lo, across * v);
            }
        }
        let sums: Vec<f64> = hi.iter().zip(&lo).map(|(hi, lo)| hi + lo).collect();
        let across = |j: usize| self.across.col_as_slice(j).iter().zip(&sums);
        let mut out: Vec<f64> = (0..v.len())
            .map(|j| across(j).map(|(a, b)| a * b).sum())
            .collect();
        for (i, j, value) in self.within_both_ways() {
            out[i] += value * v[j];
        }
        out
    }
}

/// In tiles, which saves waiting for memory.
fn copy_upper_to_lower(mut matrix: MatMut<'_, f64>) {
    const TILE: usize = 32;
    let k = matrix.ncols();
    for to in (0..k).step_by(TILE) {
        for from in (0..=to).step_by(TILE) {
            for j in to..k.min(to + TILE) {
                for i in from..j.min(from + TILE) {
                    matrix[(j, i)] = matrix[(i, j)];
                }
            }
        }
    }
}

/// The products of columns with each other.
pub(super) trait Products {
    /// The product of the columns `i <= j`.
    fn at(&self, i: usize, j: usize) -> Double;

    fn is_zero(&self, i: usize, j: usize) -> bool;
}

impl Products for Sums {
    fn at(&self, i: usize, j: usize) -> Double {
        self.at(i, j)
    }

    #[inline(always)]
    fn is_zero(&self, i: usize, j: usize) -> bool {
        let at = i * self.p + j;
        self.hi[at] == 0.0 && self.lo[at] == 0.0
    }
}

/// The products and what the caller knows about them. The constant, if there is one, is the column
/// after all others.
pub(super) struct Solver<'s, P> {
    pub(super) products: &'s P,
    /// The columns with few values, ascending, and the others with the constant.
    pub(super) listed: Vec<usize>,
    pub(super) full: Vec<usize>,
    pub(super) regressors: usize,
    /// The squares of the columns without what the constant explains, and with it.
    pub(super) squares: &'s [f64],
    pub(super) raw_squares: &'s [f64],
    /// As for `exact_factor`.
    pub(super) limit: Option<f64>,
    /// Whether the caller can do with omitted regressors.
    pub(super) may_omit: bool,
    /// How far a product can be off, as a part of the lengths of its columns.
    pub(super) error: f64,
    pub(super) max_growth: f64,
}

/// What is eliminated when.
pub(super) struct Order {
    /// Ascending columns; no product between two blocks.
    pub(super) blocks: Vec<Vec<usize>>,
    /// The constant first, then ascending.
    pub(super) border: Vec<usize>,
    /// Columns that are only explained: omitted ones and the outcome.
    explained: Vec<usize>,
}

/// Some rows of the factor: the products of `cols` with each other and with the columns behind them.
struct Rows {
    cols: Vec<usize>,
    width: usize,
    hi: Vec<f64>,
    lo: Vec<f64>,
    /// The square that the rows above leave of each column.
    left: Vec<f64>,
    /// A column that is not kept has a row of zeros.
    kept: Vec<bool>,
}

impl Rows {
    fn at(&self, row: usize, column: usize) -> Double {
        let at = row * self.width + column;
        Double(self.hi[at], self.lo[at])
    }

    /// A row as the kernels take it: its value in column `by`, and its values in `from..to`.
    fn part(&self, row: usize, by: usize, from: usize, to: usize) -> (Double, &[f64], &[f64]) {
        let own = row * self.width;
        let range = own + from..own + to;
        (self.at(row, by), &self.hi[range.clone()], &self.lo[range])
    }

    fn kept_rows(&self) -> impl DoubleEndedIterator<Item = usize> {
        (0..self.cols.len()).filter(|&row| self.kept[row])
    }

    /// The factors that make up column `at` from the kept columns `0..end`, if those behind them
    /// already have the factors `behind`, which start at column `cols.len()`.
    fn factors(&self, at: usize, end: usize, behind: &[Double]) -> Vec<Double> {
        let mut own = vec![Double::default(); end];
        for row in self.kept_rows().rev().filter(|&row| row < end) {
            let mut left = self.at(row, at);
            let known =
                (own.iter().enumerate().skip(row + 1)).chain((self.cols.len()..).zip(behind));
            for (j, &factor) in known.filter(|(_, factor)| factor.0 != 0.0) {
                left = left.minus(self.at(row, j).times(factor));
            }
            own[row] = left.times(self.at(row, row).inverse());
        }
        own
    }

    fn by_column(&self, factors: &[Double]) -> Vec<(usize, f64)> {
        let factors = self.cols.iter().zip(factors);
        factors
            .map(|(&column, factor)| (column, factor.0))
            .collect()
    }
}

impl<P: Products> Solver<'_, P> {
    /// `None` if the other way takes about as long or has to decide.
    pub(super) fn solve(&self) -> Option<BlockFactor> {
        self.solve_in(self.order()?)
    }

    /// [`Self::solve`] in the order that [`Self::order`] found.
    pub(super) fn solve_in(&self, order: Order) -> Option<BlockFactor> {
        let (blocks, border) = self.eliminate(&order);
        let omits = |rows: &Rows, end: usize| rows.kept[..end].contains(&false);
        let of_border = omits(&border, order.border.len());
        let of_blocks = blocks.iter().any(|rows| omits(rows, rows.cols.len()));
        if (of_border || of_blocks) && !self.may_omit {
            return None;
        }
        if !of_border {
            // In a block the columns are in their order.
            return self.finish(&order, &blocks, &border);
        }
        // In the border, a column that depends on others may come before one of them.
        let omitted = self.omitted_in_order(&blocks, &border, order.border.len())?;
        let order = without(order, &blocks, omitted);
        let (blocks, border) = self.eliminate(&order);
        if omits(&border, order.border.len()) {
            return None;
        }
        self.finish(&order, &blocks, &border)
    }

    fn constant(&self) -> usize {
        self.squares.len()
    }

    /// The place of a column in the order in which regressors are omitted.
    fn place(&self, column: usize) -> usize {
        if column == self.constant() {
            0
        } else {
            column + 1
        }
    }

    fn length(&self, column: usize) -> f64 {
        self.products.at(column, column).0.sqrt()
    }

    fn product(&self, i: usize, j: usize) -> Double {
        self.products.at(i.min(j), i.max(j))
    }

    /// Blocks of the listed columns that have products with few others. How few is what takes least
    /// time by a rough count of operations.
    pub(super) fn order(&self) -> Option<Order> {
        // A column without variation is neither solved for nor explained.
        let solved = |j: &usize| *j < self.regressors && self.squares[*j] > 0.0;
        let listed: Vec<usize> = self.listed.iter().copied().filter(solved).collect();
        let is_full = |j: &usize| *j == self.constant() || solved(j);
        let mut full: Vec<usize> = self.full.iter().copied().filter(is_full).collect();
        full.sort_unstable_by_key(|&j| self.place(j));
        let explained: Vec<usize> = (self.regressors..self.constant()).collect();

        let mut neighbors: Vec<Vec<u32>> = vec![Vec::new(); listed.len()];
        for (a, &i) in listed.iter().enumerate() {
            for (b, &j) in listed.iter().enumerate().skip(a + 1) {
                if !self.products.is_zero(i, j) {
                    neighbors[a].push(b as u32);
                    neighbors[b].push(a as u32);
                }
            }
        }
        let most = neighbors.iter().map(Vec::len).max()?;
        let columns = (listed.len() + full.len()) as f64;
        // The other way, and half of its time.
        let (mut best, mut least) = (None, columns.powi(3) / 8.0);
        let mut few = 0;
        loop {
            let in_block = |a: usize| neighbors[a].len() <= few;
            let blocks = connected(&neighbors, in_block);
            let of_border = (0..listed.len()).filter(|&a| !in_block(a)).count();
            let always = (full.len() + explained.len()) as f64;
            let q = of_border as f64 + always;
            let mut work = q.powi(3) / 3.0 + columns * columns * q / 16.0;
            for block in &blocks {
                let others = block.iter().map(|&a| {
                    let others = neighbors[a].iter().filter(|&&b| !in_block(b as usize));
                    others.count()
                });
                let filled = others.sum::<usize>().min(of_border) as f64 + always;
                let c = block.len() as f64;
                work += c * (c * c / 3.0 + c * q + filled * q);
            }
            if work < least {
                least = work;
                best = Some((few, blocks));
            }
            if few >= most {
                break;
            }
            few = 2 * few + 1;
        }
        let (few, blocks) = best?;
        let names = |block: Vec<usize>| block.into_iter().map(|a| listed[a]).collect();
        let mut border = full;
        border.extend(
            (0..listed.len())
                .filter(|&a| neighbors[a].len() > few)
                .map(|a| listed[a]),
        );
        border.sort_unstable_by_key(|&j| self.place(j));
        Some(Order {
            blocks: blocks.into_iter().map(names).collect(),
            border,
            explained,
        })
    }

    /// The rows of the blocks, then those of the border with the explained columns.
    fn eliminate(&self, order: &Order) -> (Vec<Rows>, Rows) {
        let behind = [&order.border[..], &order.explained].concat();
        let blocks = order.blocks.iter().map(|cols| {
            let mut rows = self.rows(cols.clone(), &behind);
            self.eliminate_rows(&mut rows, cols.len(), &[]);
            rows
        });
        let blocks: Vec<Rows> = blocks.collect();
        let mut border = self.rows(behind, &[]);
        self.eliminate_rows(&mut border, order.border.len(), &blocks);
        (blocks, border)
    }

    fn rows(&self, cols: Vec<usize>, behind: &[usize]) -> Rows {
        let (n, width) = (cols.len(), cols.len() + behind.len());
        let mut rows = Rows {
            width,
            hi: vec![0.0; n * width],
            lo: vec![0.0; n * width],
            left: vec![0.0; n],
            kept: vec![false; n],
            cols,
        };
        for a in 0..n {
            for (b, &j) in rows.cols.iter().chain(behind).enumerate().skip(a) {
                let product = self.product(rows.cols[a], j);
                (rows.hi[a * width + b], rows.lo[a * width + b]) = (product.0, product.1);
            }
        }
        rows
    }

    /// The first `solved` of the rows become those of the factor. Of the others only the square that is
    /// left is computed.
    fn eliminate_rows(&self, rows: &mut Rows, solved: usize, before: &[Rows]) {
        let width = rows.width;
        for a in 0..rows.cols.len() {
            let to = if a < solved { width } else { a + 1 };
            let (above_hi, hi) = rows.hi.split_at_mut(a * width);
            let (above_lo, lo) = rows.lo.split_at_mut(a * width);
            let own = above_hi
                .chunks_exact(width)
                .zip(above_lo.chunks_exact(width));
            let own = own.map(|(hi, lo)| (Double(hi[a], lo[a]), &hi[a..to], &lo[a..to]));
            let others = before.iter().flat_map(|block| {
                let (c, end) = (block.cols.len(), block.cols.len() + to);
                (0..c).map(move |row| block.part(row, c + a, c + a, end))
            });
            let above = others.chain(own.take(solved));
            let above: Vec<_> = above.filter(|(factor, ..)| factor.0 != 0.0).collect();
            let (row_hi, row_lo) = (&mut hi[a..to], &mut lo[a..to]);
            Arch::new().dispatch(Subtract {
                hi: &mut *row_hi,
                lo: &mut *row_lo,
                rows: &above,
            });
            // Not `max`, which would make a zero of a missing value.
            rows.left[a] = if row_hi[0] < 0.0 { 0.0 } else { row_hi[0] };
            let square = self.squares.get(rows.cols[a]).copied();
            let square = square.unwrap_or_else(|| self.product(self.constant(), self.constant()).0);
            let nothing = 0.5 * self.limit.unwrap_or(LEAST_LEFT);
            rows.kept[a] = a < solved && rows.left[a] > nothing * square;
            if rows.kept[a] {
                Arch::new().dispatch(Normalize(row_hi, row_lo));
            } else {
                hi[..width].fill(0.0);
                lo[..width].fill(0.0);
            }
        }
    }

    /// The factors that make up the column `at` of the border from the kept columns of all blocks and
    /// from those before it among the first `solved` of the border.
    fn factors(
        &self,
        blocks: &[Rows],
        border: &Rows,
        at: usize,
        solved: usize,
    ) -> Vec<(usize, f64)> {
        let of_border = border.factors(at, at.min(solved), &[]);
        let mut all = border.by_column(&of_border);
        for rows in blocks {
            let c = rows.cols.len();
            all.append(&mut rows.by_column(&rows.factors(c + at, c, &of_border)));
        }
        all
    }

    /// The columns that are omitted if they are taken in their order, given those that this order
    /// omits: `None` if that is not clear.
    ///
    /// An omitted column and its factors are a sum of columns that is zero. Of the columns in such a sum
    /// the last one is omitted. If two sums have the same last column, one is taken off the other.
    fn omitted_in_order(
        &self,
        blocks: &[Rows],
        border: &Rows,
        solved: usize,
    ) -> Option<Vec<usize>> {
        // Below this part of the length of the omitted column, a factor is rounding.
        const NOTHING: f64 = 1e-6;
        let mut sums: Vec<Vec<f64>> = Vec::new();
        for at in (0..solved).filter(|&at| !border.kept[at]) {
            let own = border.cols[at];
            // By the place of the column, in its length.
            let mut sum = vec![0.0; self.constant() + 1];
            for (j, factor) in self.factors(blocks, border, at, solved) {
                sum[self.place(j)] = -factor * self.length(j) / self.length(own);
            }
            sum[self.place(own)] = 1.0;
            sums.push(sum);
        }
        let mut omitted = Vec::new();
        for place in (1..=self.constant()).rev() {
            let Some(largest) = (0..sums.len())
                .max_by(|&a, &b| sums[a][place].abs().total_cmp(&sums[b][place].abs()))
            else {
                break;
            };
            let part = sums[largest][place].abs();
            if part > NOTHING || part.is_nan() {
                let taken = sums.swap_remove(largest);
                for sum in &mut sums {
                    let factor = sum[place] / taken[place];
                    let values = sum.iter_mut().zip(&taken);
                    values.for_each(|(value, taken)| *value -= factor * taken);
                    sum[place] = 0.0;
                }
                omitted.push(place - 1);
            }
        }
        sums.is_empty().then_some(omitted)
    }

    fn finish(&self, order: &Order, blocks: &[Rows], border: &Rows) -> Option<BlockFactor> {
        let solved = order.border.len();
        let mut kept: Vec<usize> = (blocks.iter())
            .flat_map(|rows| rows.kept_rows().map(|row| rows.cols[row]))
            .chain(border.kept_rows().map(|row| border.cols[row]))
            .filter(|&j| j != self.constant())
            .collect();
        kept.sort_unstable();
        let mut factor = self.invert(blocks, border, solved, kept);
        if !self.is_certain(blocks, border, solved, &factor) {
            return None;
        }
        if self.regressors < self.constant() {
            // The outcome is the last column.
            let at = border.cols.len() - 1;
            let mut by_column = vec![0.0; self.constant() + 1];
            for (j, factor) in self.factors(blocks, border, at, solved) {
                by_column[j] = factor;
            }
            factor.coefficients = factor.kept.iter().map(|&j| by_column[j]).collect();
            factor.rest = border.left[at];
        }
        Some(factor)
    }

    /// The inverse, without coefficients.
    fn invert(
        &self,
        blocks: &[Rows],
        border: &Rows,
        solved: usize,
        kept: Vec<usize>,
    ) -> BlockFactor {
        let mut place = vec![usize::MAX; self.constant() + 1];
        kept.iter().enumerate().for_each(|(at, &j)| place[j] = at);
        let arch = Arch::new();
        let mut across = Mat::zeros(solved, kept.len());
        let (mut within, mut diagonal) = (Vec::new(), vec![0.0; kept.len()]);
        let mut growth = 0.0;

        // T, from its last row up.
        let (mut t_hi, mut t_lo) = (vec![0.0; solved * solved], vec![0.0; solved * solved]);
        for i in border.kept_rows().rev() {
            let (head_hi, below_hi) = t_hi.split_at_mut((i + 1) * solved);
            let (head_lo, below_lo) = t_lo.split_at_mut((i + 1) * solved);
            let below = below_hi
                .chunks_exact(solved)
                .zip(below_lo.chunks_exact(solved));
            let below: Vec<_> = (i + 1..)
                .zip(below)
                .map(|(t, (hi, lo))| (border.at(i, t), &hi[i..], &lo[i..]))
                .filter(|(factor, ..)| factor.0 != 0.0)
                .collect();
            let (hi, lo) = (
                &mut head_hi[i * solved + i..],
                &mut head_lo[i * solved + i..],
            );
            hi[0] = 1.0;
            arch.dispatch(Subtract {
                hi: &mut *hi,
                lo: &mut *lo,
                rows: &below,
            });
            arch.dispatch(Scale(&mut *hi, &mut *lo, border.at(i, i).inverse()));
            let square = hi.iter().map(|v| v * v).sum::<f64>();
            let column = border.cols[i];
            growth += square * self.product(column, column).0;
            if column == self.constant() {
                continue;
            }
            diagonal[place[column]] = square;
            for (t, &v) in (i..).zip(&*hi) {
                across[(t, place[column])] = v;
            }
        }

        for rows in blocks {
            let c = rows.cols.len();
            let width = c + solved;
            let (mut hi, mut lo) = (vec![0.0; c * width], vec![0.0; c * width]);
            for a in rows.kept_rows().rev() {
                let (head_hi, below_hi) = hi.split_at_mut((a + 1) * width);
                let (head_lo, below_lo) = lo.split_at_mut((a + 1) * width);
                let (row_hi, row_lo) = (&mut head_hi[a * width..], &mut head_lo[a * width..]);
                row_hi[a] = 1.0;
                let of_border: Vec<_> = (0..solved)
                    .map(|t| {
                        let range = t * solved..(t + 1) * solved;
                        (rows.at(a, c + t), &t_hi[range.clone()], &t_lo[range])
                    })
                    .filter(|(factor, ..)| factor.0 != 0.0)
                    .collect();
                arch.dispatch(Subtract {
                    hi: &mut row_hi[c..],
                    lo: &mut row_lo[c..],
                    rows: &of_border,
                });
                let below = below_hi
                    .chunks_exact(width)
                    .zip(below_lo.chunks_exact(width));
                let below: Vec<_> = (a + 1..)
                    .zip(below)
                    .map(|(b, (hi, lo))| (rows.at(a, b), hi, lo))
                    .filter(|(factor, ..)| factor.0 != 0.0)
                    .collect();
                arch.dispatch(Subtract {
                    hi: &mut *row_hi,
                    lo: &mut *row_lo,
                    rows: &below,
                });
                arch.dispatch(Scale(&mut *row_hi, &mut *row_lo, rows.at(a, a).inverse()));
            }
            let inverse = |row: usize, t: usize| Double(hi[row * width + t], lo[row * width + t]);
            for a in rows.kept_rows() {
                let i = place[rows.cols[a]];
                for b in rows.kept_rows().filter(|&b| b >= a) {
                    let products = (b..c).map(|t| inverse(a, t).times(inverse(b, t)));
                    let sum = products.fold(Double::default(), |sum, v| sum.minus(v));
                    within.push((i, place[rows.cols[b]], -sum.0));
                    if a == b {
                        diagonal[i] -= sum.0;
                    }
                }
                for t in 0..solved {
                    let v = hi[a * width + c + t];
                    across[(t, i)] = v;
                    diagonal[i] += v * v;
                }
                growth += diagonal[i] * self.product(kept[i], kept[i]).0;
            }
        }
        BlockFactor {
            kept,
            across,
            within,
            left: diagonal.iter().map(|inverse| 1.0 / inverse).collect(),
            growth,
            coefficients: Vec::new(),
            rest: 0.0,
        }
    }

    /// Whether the regressors are those that are kept in their order, and the products exact enough.
    ///
    /// A regressor leaves at least as much beside those before it as beside all others, so one with more
    /// than the limit left beside all others is kept. An omitted one is almost a sum of kept ones, and
    /// what is left of it does not change if those after it have next to no part in that sum. By
    /// induction from the first regressor on, taking them in their order then keeps the same ones.
    ///
    /// An error of the products grows by at most the largest eigenvalue of the inverse of the products
    /// with every column scaled to length 1, and that is at most the sum of its diagonal.
    fn is_certain(
        &self,
        blocks: &[Rows],
        border: &Rows,
        solved: usize,
        factor: &BlockFactor,
    ) -> bool {
        let least = LEAST_LEFT.max(2.0 * self.limit.unwrap_or(0.0));
        let mut left = factor.kept.iter().zip(&factor.left);
        // Both are also false for a missing value.
        if !left.all(|(&j, &left)| left > least * self.raw_squares[j])
            || factor.growth.is_nan()
            || factor.growth > self.max_growth
        {
            return false;
        }
        let of_blocks = blocks.iter().flat_map(|rows| {
            let omitted = (0..rows.cols.len()).filter(|&a| !rows.kept[a]);
            omitted.map(move |a| (rows, a, rows.by_column(&rows.factors(a, a, &[]))))
        });
        let of_border = (solved..border.cols.len())
            .filter(|&at| border.cols[at] < self.regressors)
            .map(|at| (border, at, self.factors(blocks, border, at, solved)));
        of_blocks
            .chain(of_border)
            .all(|(rows, at, factors)| self.is_nothing(rows.cols[at], rows.left[at], &factors))
    }

    /// Whether a `column` that is a sum of others up to the square `left` is one of those before it.
    fn is_nothing(&self, column: usize, left: f64, factors: &[(usize, f64)]) -> bool {
        let (mut length, mut later) = (self.length(column), 0.0);
        for &(j, factor) in factors {
            let part = factor.abs() * self.length(j);
            length += part;
            if self.place(j) > self.place(column) {
                later += part;
            }
        }
        let rest = ((left + self.error * length * length).sqrt() + later).powi(2);
        rest <= 0.5 * self.limit.unwrap_or(0.0) * self.squares[column]
    }
}

/// The order without the `omitted` columns, which are only explained in the end. So are those that
/// are omitted already and may depend on them.
fn without(mut order: Order, blocks: &[Rows], omitted: Vec<usize>) -> Order {
    order.border.retain(|j| !omitted.contains(j));
    let mut explained = omitted;
    for (cols, rows) in order.blocks.iter_mut().zip(blocks) {
        if cols.iter().any(|j| explained.contains(j)) {
            let dependent = cols.iter().zip(&rows.kept).filter(|(_, kept)| !**kept);
            explained.extend(dependent.map(|(&j, _)| j));
            cols.retain(|j| !explained.contains(j));
        }
    }
    order.blocks.retain(|cols| !cols.is_empty());
    explained.sort_unstable();
    // The outcome stays last.
    explained.append(&mut order.explained);
    order.explained = explained;
    order
}

/// The groups of the chosen nodes that are connected over chosen nodes, all ascending.
fn connected(neighbors: &[Vec<u32>], chosen: impl Fn(usize) -> bool) -> Vec<Vec<usize>> {
    let mut seen = vec![false; neighbors.len()];
    let mut groups = Vec::new();
    for first in 0..neighbors.len() {
        if seen[first] || !chosen(first) {
            continue;
        }
        seen[first] = true;
        let mut group = vec![first];
        let mut next = 0;
        while let Some(&node) = group.get(next) {
            next += 1;
            for &other in &neighbors[node] {
                let other = other as usize;
                if !seen[other] && chosen(other) {
                    seen[other] = true;
                    group.push(other);
                }
            }
        }
        group.sort_unstable();
        groups.push(group);
    }
    groups
}
