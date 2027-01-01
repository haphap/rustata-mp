//! The model of `mi impute mvn`: several variables with one covariance matrix, each on the same
//! covariates.
//!
//! Every sum runs over the observations in their order, since the draws depend on the last bits of
//! it. Only sums of different cells run side by side.

use std::collections::BTreeMap;

use faer::traits::pulp::{Arch, Simd, WithSimd};

use crate::estimation::ivregress::cholesky;
use crate::estimation::ml_common::{invert_sym, matmul, sym_eigen, transpose};
use crate::estimation::ordered_products::{Cells, FEW_COLS, Products, Table};
use crate::session::StataSession;

/// Observations at once, so that what is made of them stays in the first cache.
const BLOCK: usize = 512;
/// So many covariates are added up faster in the order of the memory.
const MANY_COLS: usize = 20;

pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// `out = x b`, for `p` columns in `x` and `q` in `b`. All of them lie row by row.
struct Mix<'a> {
    x: &'a [f64],
    p: usize,
    b: &'a [f64],
    q: usize,
    out: &'a mut [f64],
}

impl Mix<'_> {
    /// For `Q` columns, a number that the compiler knows.
    #[inline(always)]
    fn few<const Q: usize>(self) {
        // Each sum waits for its last addition, so there are eight rows at once.
        const ROWS: usize = 8;
        let blocks = self.x.chunks(ROWS * self.p);
        for (x, out) in blocks.zip(self.out.chunks_mut(ROWS * Q)) {
            let mut sums = [[0.0; Q]; ROWS];
            for (a, b) in self.b.chunks_exact(Q).enumerate() {
                let b: &[f64; Q] = b.first_chunk().expect("a whole row");
                for (sums, x) in sums.iter_mut().zip(x.iter().skip(a).step_by(self.p)) {
                    sums.iter_mut().zip(b).for_each(|(sum, b)| *sum += b * x);
                }
            }
            out.copy_from_slice(&sums.as_flattened()[..out.len()]);
        }
    }

    /// Many covariates do not fit into the first cache for eight rows that lie apart. So these come
    /// in the order of the memory, each one in its own lane.
    #[inline(always)]
    fn many(self) {
        const LANES: usize = 16;
        let (p, q) = (self.p, self.q);
        let mut lanes = vec![[0.0; LANES]; p];
        for (x, out) in self.x.chunks(LANES * p).zip(self.out.chunks_mut(LANES * q)) {
            for (lane, x) in x.chunks_exact(p).enumerate() {
                (lanes.iter_mut().zip(x)).for_each(|(lanes, x)| lanes[lane] = *x);
            }
            for j in 0..q {
                let mut sums = [0.0; LANES];
                for (x, b) in lanes.iter().zip(self.b.iter().skip(j).step_by(q)) {
                    sums.iter_mut().zip(x).for_each(|(sum, x)| *sum += b * x);
                }
                (out.iter_mut().skip(j).step_by(q).zip(sums)).for_each(|(out, sum)| *out = sum);
            }
        }
    }
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for Mix<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        match self.q {
            _ if self.p > 5 => self.many(),
            1 => self.few::<1>(),
            2 => self.few::<2>(),
            3 => self.few::<3>(),
            4 => self.few::<4>(),
            5 => self.few::<5>(),
            _ => self.many(),
        }
    }
}

fn mix(x: &[f64], p: usize, b: &[f64], q: usize, out: &mut [f64]) {
    Arch::new().dispatch(Mix { x, p, b, q, out });
}

/// Adds `x' y` for `p` columns in `x` and `q` in `y` to `sums`.
struct Sums<'a> {
    x: &'a [f64],
    p: usize,
    y: &'a [f64],
    q: usize,
    sums: &'a mut [f64],
}

impl Sums<'_> {
    /// The cells of `A` columns of `x` from `a` on. They stay in the registers, so that no row waits
    /// for what the row before it has written.
    #[inline(always)]
    fn tile<const A: usize, const Q: usize>(&mut self, a: usize) {
        let out = &mut self.sums[a * Q..][..A * Q];
        let mut sums = [[0.0; Q]; A];
        sums.as_flattened_mut().copy_from_slice(out);
        for (x, y) in (self.x.chunks_exact(self.p)).zip(self.y.chunks_exact(Q)) {
            let x: &[f64; A] = x[a..].first_chunk().expect("all columns of the tile");
            let y: &[f64; Q] = y.first_chunk().expect("a whole row");
            for i in 0..A {
                for j in 0..Q {
                    sums[i][j] += x[i] * y[j];
                }
            }
        }
        out.copy_from_slice(sums.as_flattened());
    }

    #[inline(always)]
    fn few<const Q: usize>(mut self) {
        let whole = self.p - self.p % 4;
        for tile in 0..whole / 4 {
            self.tile::<4, Q>(4 * tile);
        }
        match self.p - whole {
            1 => self.tile::<1, Q>(whole),
            2 => self.tile::<2, Q>(whole),
            3 => self.tile::<3, Q>(whole),
            _ => {}
        }
    }

    /// Many covariates in the order of the memory, for four rows at once.
    #[inline(always)]
    fn many(self) {
        let (p, q) = (self.p, self.q);
        // One variable after the other.
        let mut turned: Vec<f64> = (0..q)
            .flat_map(|j| self.sums.iter().skip(j).step_by(q).copied())
            .collect();
        let rows = self.x.len() / p;
        let whole = rows - rows % 4;
        let (x, last_x) = self.x.split_at(whole * p);
        let (y, last_y) = self.y.split_at(whole * q);
        for (x, y) in x.chunks_exact(4 * p).zip(y.chunks_exact(4 * q)) {
            let (x_0, x) = x.split_at(p);
            let (x_1, x) = x.split_at(p);
            let (x_2, x_3) = x.split_at(p);
            for (j, sums) in turned.chunks_exact_mut(p).enumerate() {
                let [y_0, y_1, y_2, y_3] = [0, 1, 2, 3].map(|row| y[row * q + j]);
                let x = x_0.iter().zip(x_1).zip(x_2.iter().zip(x_3));
                for (sum, ((x_0, x_1), (x_2, x_3))) in sums.iter_mut().zip(x) {
                    *sum = *sum + x_0 * y_0 + x_1 * y_1 + x_2 * y_2 + x_3 * y_3;
                }
            }
        }
        for (x, y) in last_x.chunks_exact(p).zip(last_y.chunks_exact(q)) {
            for (sums, y) in turned.chunks_exact_mut(p).zip(y) {
                (sums.iter_mut().zip(x)).for_each(|(sum, x)| *sum += x * y);
            }
        }
        for (j, turned) in turned.chunks_exact(p).enumerate() {
            let sums = self.sums.iter_mut().skip(j).step_by(q);
            sums.zip(turned).for_each(|(sum, turned)| *sum = *turned);
        }
    }
}

impl WithSimd for Sums<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        match self.q {
            _ if self.p >= MANY_COLS => self.many(),
            1 => self.few::<1>(),
            2 => self.few::<2>(),
            3 => self.few::<3>(),
            4 => self.few::<4>(),
            5 => self.few::<5>(),
            _ => self.many(),
        }
    }
}

/// Adds `x' y` for some rows of `x` and `y`, which have `p` and `q` columns, to `sums`. Of a matrix
/// that is symmetric the upper `cells` are enough.
fn add_products((x, p): (&[f64], usize), (y, q): (&[f64], usize), cells: Cells, sums: &mut [f64]) {
    if q < FEW_COLS {
        let arch = Arch::new();
        // Every tile reads them again.
        let rows = if p < MANY_COLS {
            BLOCK.min(3000 / p)
        } else {
            x.len() / p
        };
        for (x, y) in x.chunks(rows * p).zip(y.chunks(rows * q)) {
            let sums = &mut *sums;
            arch.dispatch(Sums { x, p, y, q, sums });
        }
        return;
    }
    let products = Products {
        rows: x.len() / p,
        x: Table::rows(x, p),
        f: |_| 1.0,
        y: Table::rows(y, q),
        cells,
    };
    products.add_to(sums, q, 1);
}

/// Copies the upper triangle to the lower one.
fn mirror(cells: &mut [f64], q: usize) {
    for i in 0..q {
        for j in 0..i {
            cells[i * q + j] = cells[j * q + i];
        }
    }
}

/// `rows` of these columns, row by row.
fn by_rows(columns: &[Vec<f64>], rows: impl Iterator<Item = usize>) -> Vec<f64> {
    rows.flat_map(|row| columns.iter().map(move |x| x[row]))
        .collect()
}

/// The Cholesky factor of a covariance matrix. None if a variable is close to a sum of the others,
/// or if a sum of them has a variance below 1e-10.
fn spread(sigma: &[f64], q: usize) -> Option<Vec<f64>> {
    let inverse = invert_sym(sigma, q)?;
    distinct(&inverse, q)?;
    let (values, _) = sym_eigen(&inverse, q);
    cholesky(sigma, q).filter(|_| values.iter().all(|value| *value <= 1e10))
}

/// The Cholesky factor. None if a variable is close to a sum of those before it.
pub(super) fn distinct(cross: &[f64], q: usize) -> Option<Vec<f64>> {
    let own = |root: &Vec<f64>, i: usize| root[i].powi(2) > 1e-9 * cross[i];
    cholesky(cross, q).filter(|root| (0..q).all(|i| own(root, i * (q + 1))))
}

/// Orthonormal covariates for the `rows` of the columns `x`, and the matrix that turns `x` into
/// them, both row by row. None if the columns are collinear there.
fn orthonormal(x: &[Vec<f64>], rows: &[usize]) -> Option<(Vec<f64>, Vec<f64>)> {
    let (n, p) = (rows.len(), x.len());
    let mut z: Vec<Vec<f64>> = Vec::with_capacity(p);
    for (j, x) in x.iter().enumerate() {
        // Below the columns stands the identity, which becomes `turn`.
        let mut z_j = Vec::with_capacity(n + p);
        z_j.extend(rows.iter().map(|row| x[*row]));
        z_j.extend((0..p).map(|i| f64::from(u8::from(i == j))));
        z.push(z_j);
    }
    for j in (0..p).rev() {
        let (left, right) = z.split_at_mut(j + 1);
        let own = &mut left[j];
        let least = 1e-9 * dot(&own[..n], &own[..n]).sqrt();
        // Twice, because rounding leaves a rest.
        for other in right.iter().chain(right.iter()) {
            let along = dot(&own[..n], &other[..n]);
            (own.iter_mut().zip(other)).for_each(|(own, other)| *own -= along * other);
        }
        let length = dot(&own[..n], &own[..n]).sqrt();
        if length <= least || n <= p {
            return None;
        }
        own.iter_mut().for_each(|own| *own /= length);
    }
    Some((by_rows(&z, 0..n), by_rows(&z, n..n + p)))
}

/// The observations in which the same variables are missing.
struct Pattern {
    gone: Vec<usize>,
    seen: Vec<usize>,
    /// Their places in the model. Those behind its last one have a missing covariate: they take
    /// draws too, which are lost.
    rows: Vec<usize>,
}

/// The regressions of `mvn`. Orthonormal covariates change no draw, if they are made from the last
/// one, the constant, to the first. The matrices with observations lie row by row.
pub(super) struct Normal {
    /// The numbers of observations, of covariates and of variables.
    n: usize,
    p: usize,
    q: usize,
    /// The covariates, for the first `fits`.
    x: Vec<f64>,
    /// The orthonormal covariates, which are `x` times `turn`.
    z: Vec<f64>,
    turn: Vec<f64>,
    y: Vec<f64>,
    patterns: Vec<Pattern>,
    /// What the covariates predict for the rows of the patterns, one pattern after the other.
    fits: Vec<f64>,
    /// The drawn coefficients of `z`.
    b: Vec<f64>,
    sigma: Vec<f64>,
}

impl Normal {
    /// `rows` of the columns `x` and `y`, and the [`orthonormal`] covariates for them. The others of
    /// `all`, without covariates, take draws too, which are lost.
    fn new(
        x: &[Vec<f64>],
        y: &[Vec<f64>],
        (rows, all): (&[usize], &[usize]),
        (z, turn): (Vec<f64>, Vec<f64>),
    ) -> Self {
        let (n, p, q) = (rows.len(), x.len(), y.len());
        let mut patterns: BTreeMap<Vec<bool>, Vec<usize>> = BTreeMap::new();
        let mut flags = Vec::with_capacity(q);
        for row in all {
            flags.clear();
            flags.extend(y.iter().map(|y| y[*row].is_nan()));
            let place = rows.binary_search(row).unwrap_or(n);
            match patterns.get_mut(&flags) {
                Some(rows) => rows.push(place),
                None => _ = patterns.insert(flags.clone(), vec![place]),
            }
        }
        let pattern = |(flags, rows): (Vec<bool>, Vec<usize>)| {
            let (gone, seen) = (0..q).partition(|j| flags[*j]);
            Pattern { gone, seen, rows }
        };
        let patterns = patterns.into_iter().map(pattern);
        let patterns = patterns.filter(|pattern| !pattern.gone.is_empty());
        Self {
            n,
            p,
            q,
            x: by_rows(x, rows.iter().copied()),
            turn,
            z,
            y: by_rows(y, rows.iter().copied()),
            patterns: patterns.collect(),
            fits: Vec::new(),
            b: Vec::new(),
            sigma: Vec::new(),
        }
    }

    /// The model with the covariates and the `rows` of another imputation, unless they are the `same`.
    /// As in Stata, the inverse of `x'x`, which `turn` has, stays that of the original data.
    pub(super) fn next(
        self,
        x: &[Vec<f64>],
        y: &[Vec<f64>],
        (rows, all): (&[usize], &[usize]),
        same: bool,
    ) -> Option<Self> {
        if !same {
            // Only to see that they are not collinear.
            orthonormal(x, rows)?;
        }
        let z = vec![0.0; rows.len() * x.len()];
        let mut new = Self::new(x, y, (rows, all), (z, self.turn));
        let x = std::mem::take(&mut new.x);
        mix(&x, new.p, &new.turn, new.p, &mut new.z);
        new.sigma = self.sigma;
        new.fits = new.predict(&new.z, &self.b);
        Some(new)
    }

    /// `x b` for the rows of the patterns, where `x` is one of the two matrices of covariates.
    fn predict(&self, x: &[f64], b: &[f64]) -> Vec<f64> {
        let (n, p, q) = (self.n, self.p, self.q);
        let rows = || self.patterns.iter().flat_map(|pattern| &pattern.rows);
        let mut fits = vec![0.0; rows().count() * q];
        let mut block = Vec::with_capacity(BLOCK * p);
        let mut rows = rows();
        for fits in fits.chunks_mut(BLOCK * q) {
            block.clear();
            for row in rows.by_ref().take(fits.len() / q) {
                // Nobody asks for the rows without covariates.
                let row = if *row == n { 0 } else { *row };
                block.extend_from_slice(&x[row * p..][..p]);
            }
            mix(&block, p, b, q, fits);
        }
        fits
    }

    /// The imputation step with random numbers. Without them the expectation step, which gives the sum
    /// of the variances that it leaves out.
    pub(super) fn fill(&mut self, random: Option<&StataSession>) -> Option<Vec<f64>> {
        let (n, q) = (self.n, self.q);
        let mut left_out = vec![0.0; q * q];
        let mut fits = self.fits.chunks_exact(q);
        let (mut normals, mut gaps) = (Vec::new(), vec![0.0; q]);
        for Pattern { gone, seen, rows } in &self.patterns {
            let part = |a: &[usize], b: &[usize]| -> Vec<f64> {
                let cells = a.iter().flat_map(|i| b.iter().map(move |j| i * q + j));
                cells.map(|at| self.sigma[at]).collect()
            };
            let (g, s) = (gone.len(), seen.len());
            let inverse = invert_sym(&part(seen, seen), s)?;
            let slope = matmul(&part(gone, seen), &inverse, g, s, s);
            let known = matmul(&slope, &part(seen, gone), g, s, g);
            let mut rest = part(gone, gone);
            (rest.iter_mut().zip(known)).for_each(|(rest, known)| *rest -= known);
            let root = cholesky(&rest, g)?;
            let gaps = &mut gaps[..s];
            for rows in rows.chunks(BLOCK) {
                normals.clear();
                normals.resize(rows.len() * g, 0.0);
                if let Some(session) = random {
                    session.rng_fill_normal(&mut normals);
                }
                let own = rows.iter().zip(fits.by_ref()).zip(normals.chunks_exact(g));
                for ((row, fits), normals) in own.filter(|((row, _), _)| **row != n) {
                    let y = &mut self.y[row * q..][..q];
                    for (gap, j) in gaps.iter_mut().zip(seen) {
                        *gap = y[*j] - fits[*j];
                    }
                    for (i, j) in gone.iter().enumerate() {
                        let known = dot(&slope[i * s..(i + 1) * s], gaps);
                        let new = dot(&root[i * g..(i + 1) * g], normals);
                        y[*j] = fits[*j] + known + new;
                    }
                }
            }
            for (at, rest) in rest.iter().enumerate() {
                left_out[gone[at / g] * q + gone[at % g]] += rows.len() as f64 * rest;
            }
        }
        Some(left_out)
    }

    /// The regressions of the variables: the coefficients of `z`, and the cross products of the
    /// residuals.
    fn fit(&self) -> (Vec<f64>, Vec<f64>) {
        let (n, p, q) = (self.n, self.p, self.q);
        // `sum()` starts from this zero too.
        let (mut b, mut cross) = (vec![-0.0; p * q], vec![-0.0; q * q]);
        add_products((&self.z, p), (&self.y, q), Cells::All, &mut b);
        let mut gaps = vec![0.0; BLOCK.min(n) * q];
        for (z, y) in (self.z.chunks(BLOCK * p)).zip(self.y.chunks(BLOCK * q)) {
            let gaps = &mut gaps[..y.len()];
            mix(z, p, &b, q, gaps);
            (gaps.iter_mut().zip(y)).for_each(|(gap, y)| *gap = y - *gap);
            add_products((gaps, q), (gaps, q), Cells::Upper, &mut cross);
        }
        mirror(&mut cross, q);
        (b, cross)
    }

    /// The parameter step: a draw of the variance and of the coefficients, given all values.
    pub(super) fn draw(&mut self, session: &StataSession) -> Option<()> {
        let (p, q) = (self.p, self.q);
        let (b, rest) = self.fit();
        let root = cholesky(&invert_sym(&rest, q)?, q)?;
        let draws = self.n - p - q - 1;
        let mut squares = vec![0.0; q * q];
        let mut normals = vec![0.0; BLOCK.min(draws) * q];
        for start in (0..draws).step_by(BLOCK) {
            let normals = &mut normals[..BLOCK.min(draws - start) * q];
            session.rng_fill_normal(normals);
            add_products((normals, q), (normals, q), Cells::Upper, &mut squares);
        }
        mirror(&mut squares, q);
        let half = matmul(&root, &squares, q, q, q);
        self.sigma = invert_sym(&matmul(&half, &transpose(&root, q, q), q, q, q), q)?;
        // Stata stops at a drawn variance above 1e19.
        if (0..q).any(|i| self.sigma[i * (q + 1)] > 1e19) {
            return None;
        }
        // One equation after the other.
        let mut normals = vec![0.0; p * q];
        session.rng_fill_normal(&mut normals);
        let root = transpose(&spread(&self.sigma, q)?, q, q);
        let moved = matmul(&transpose(&normals, q, p), &root, p, q, q);
        self.b = b.iter().zip(moved).map(|(b, moved)| b + moved).collect();
        self.fits = self.predict(&self.z, &self.b);
        Some(())
    }

    /// The model for `rows` with the maximum of the likelihood, which the EM algorithm finds from
    /// separate regressions as closely as in Stata.
    pub(super) fn start(
        x: &[Vec<f64>],
        y: &[Vec<f64>],
        rows: &[usize],
        all: &[usize],
    ) -> Option<Self> {
        let (p, q) = (x.len(), y.len());
        let (mut b, mut sigma) = (vec![0.0; p * q], vec![0.0; q * q]);
        let known = |y: &[Vec<f64>]| -> Vec<usize> {
            let any = |row: &usize| y.iter().any(|y| y[*row].is_finite());
            rows.iter().copied().filter(any).collect()
        };
        for j in 0..q {
            let own = &y[j..=j];
            let rows = known(own);
            let one = Self::new(x, own, (&rows, &[]), orthonormal(x, &rows)?);
            let (raw, rest) = one.fit();
            for (i, plain) in matmul(&one.turn, &raw, p, p, 1).into_iter().enumerate() {
                b[i * q + j] = plain;
            }
            sigma[j * (q + 1)] = rest[0] / (one.n - p) as f64;
        }
        let known = known(y);
        let mut model = Self::new(x, y, (&known, &known), orthonormal(x, &known)?);
        (model.fits, model.sigma) = (model.predict(&model.x, &b), sigma);
        for _ in 0..=100 {
            let left_out = model.fill(None)?;
            let (raw, mut sigma) = model.fit();
            model.fits = model.predict(&model.z, &raw);
            let new = matmul(&model.turn, &raw, p, p, q);
            for (sigma, more) in sigma.iter_mut().zip(left_out) {
                *sigma = (*sigma + more) / model.n as f64;
            }
            let mut pairs = new.iter().zip(&b).chain(sigma.iter().zip(&model.sigma));
            // Like Stata, without a look at what is close to 0.
            let near = |new: &f64, old: &f64| (new - old).abs() <= 1e-5 * old.abs();
            let done = pairs.all(|(new, old)| old.abs() <= 1e-4 || near(new, old));
            (b, model.sigma) = (new, sigma);
            if done {
                break;
            }
        }
        spread(&model.sigma, q)?;
        let made = match known == rows {
            true => (model.z, model.turn),
            false => orthonormal(x, rows)?,
        };
        let mut all = Self::new(x, y, (rows, all), made);
        let x = std::mem::take(&mut all.x);
        (all.fits, all.sigma) = (all.predict(&x, &b), model.sigma);
        Some(all)
    }

    /// The values of variable `j`, in the order of the rows.
    pub(super) fn values(&self, j: usize) -> impl Iterator<Item = f64> {
        self.y.iter().skip(j).step_by(self.q).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same model with one loop after the other, column by column.
    struct Plain {
        z: Vec<Vec<f64>>,
        y: Vec<Vec<f64>>,
        patterns: BTreeMap<Vec<bool>, Vec<usize>>,
        fits: Vec<Vec<f64>>,
        sigma: Vec<f64>,
    }

    fn plain_mix(x: &[Vec<f64>], b: &[f64]) -> Vec<Vec<f64>> {
        let q = b.len() / x.len();
        let mut out = vec![vec![0.0; x[0].len()]; q];
        for (x, b) in x.iter().zip(b.chunks(q)) {
            for (out, b) in out.iter_mut().zip(b) {
                (out.iter_mut().zip(x)).for_each(|(out, x)| *out += b * x);
            }
        }
        out
    }

    impl Plain {
        fn step(&mut self, session: &StataSession) {
            let (p, q, n) = (self.z.len(), self.y.len(), self.y[0].len());
            for (flags, rows) in &self.patterns {
                let of = |missing| (0..q).filter(|j| flags[*j] == missing).collect::<Vec<_>>();
                let (gone, seen) = (of(true), of(false));
                if gone.is_empty() {
                    continue;
                }
                let part = |a: &[usize], b: &[usize]| -> Vec<f64> {
                    let cells = a.iter().flat_map(|i| b.iter().map(move |j| i * q + j));
                    cells.map(|at| self.sigma[at]).collect()
                };
                let (g, s) = (gone.len(), seen.len());
                let inverse = invert_sym(&part(&seen, &seen), s).unwrap();
                let slope = matmul(&part(&gone, &seen), &inverse, g, s, s);
                let known = matmul(&slope, &part(&seen, &gone), g, s, g);
                let mut rest = part(&gone, &gone);
                (rest.iter_mut().zip(known)).for_each(|(rest, known)| *rest -= known);
                let root = cholesky(&rest, g).unwrap();
                for row in rows {
                    let normals: Vec<f64> = gone.iter().map(|_| session.rng_normal()).collect();
                    if *row == n {
                        continue;
                    }
                    let gap = |j: &usize| self.y[*j][*row] - self.fits[*j][*row];
                    let gaps: Vec<f64> = seen.iter().map(gap).collect();
                    for (i, j) in gone.iter().enumerate() {
                        let known = dot(&slope[i * s..(i + 1) * s], &gaps);
                        let new = dot(&root[i * g..(i + 1) * g], &normals);
                        self.y[*j][*row] = self.fits[*j][*row] + known + new;
                    }
                }
            }
            let b = self.z.iter().flat_map(|z| self.y.iter().map(|y| dot(z, y)));
            let b: Vec<f64> = b.collect();
            let mut gaps = self.y.clone();
            for (gaps, fits) in gaps.iter_mut().zip(plain_mix(&self.z, &b)) {
                (gaps.iter_mut().zip(fits)).for_each(|(gap, fit)| *gap -= fit);
            }
            let rest = gaps.iter().flat_map(|a| gaps.iter().map(|b| dot(a, b)));
            let rest: Vec<f64> = rest.collect();
            let root = cholesky(&invert_sym(&rest, q).unwrap(), q).unwrap();
            let mut squares = vec![0.0; q * q];
            for _ in 0..n - p - q - 1 {
                let normals: Vec<f64> = (0..q).map(|_| session.rng_normal()).collect();
                for (at, square) in squares.iter_mut().enumerate() {
                    *square += normals[at / q] * normals[at % q];
                }
            }
            let half = matmul(&root, &squares, q, q, q);
            let sigma = matmul(&half, &transpose(&root, q, q), q, q, q);
            self.sigma = invert_sym(&sigma, q).unwrap();
            let normals: Vec<f64> = (0..p * q).map(|_| session.rng_normal()).collect();
            let root = transpose(&spread(&self.sigma, q).unwrap(), q, q);
            let moved = matmul(&transpose(&normals, q, p), &root, p, q, q);
            let b: Vec<f64> = b.iter().zip(moved).map(|(b, moved)| b + moved).collect();
            self.fits = plain_mix(&self.z, &b);
        }
    }

    #[test]
    fn blocks_of_rows_draw_the_bits_of_plain_loops() {
        let sessions = [(); 2].map(|()| {
            let mut session = StataSession::new(std::env::temp_dir());
            session.run_script("set seed 3").unwrap();
            session
        });
        let columns = |count: usize, n: usize| -> Vec<Vec<f64>> {
            let column = |_| (0..n).map(|_| sessions[0].rng_normal()).collect();
            (0..count).map(column).collect()
        };
        for (n, p, q) in [
            (40, 1, 1),
            (40, 3, 2),
            (511, 2, 3),
            (1025, 5, 4),
            (700, 14, 2),
            (1300, 4, 7),
            (600, 13, 6),
            (530, 23, 2),
            (301, 21, 5),
            (300, 22, 7),
        ] {
            let (mut x, mut y) = (columns(p, n), columns(q, n));
            x[p - 1].fill(1.0);
            for (j, y) in y.iter_mut().enumerate() {
                let is_gone = |row: usize| (row * 31 + j * 17).is_multiple_of(7 + 2 * j);
                (0..n).for_each(|row| y[row] += 0.5 * x[0][row]);
                (0..n)
                    .filter(|row| is_gone(*row))
                    .for_each(|row| y[row] = f64::NAN);
            }
            // The last rows have no covariates.
            let (rows, all): (Vec<usize>, Vec<usize>) = ((0..n - 9).collect(), (0..n).collect());
            let mut model = Normal::start(&x, &y, &rows, &all).unwrap();
            let split = |of: &[f64], q: usize| -> Vec<Vec<f64>> {
                let column = |j| of.iter().skip(j).step_by(q).copied().collect();
                (0..q).map(column).collect()
            };
            let mut patterns: BTreeMap<Vec<bool>, Vec<usize>> = BTreeMap::new();
            for row in &all {
                let flags = y.iter().map(|y| y[*row].is_nan()).collect();
                patterns.entry(flags).or_default().push((*row).min(n - 9));
            }
            // The plain model starts with the values and coefficients of the first step.
            model.fill(Some(&sessions[0])).unwrap();
            model.draw(&sessions[0]).unwrap();
            let mut other = Plain {
                fits: plain_mix(&split(&model.z, p), &model.b),
                z: split(&model.z, p),
                y: split(&model.y, q),
                patterns,
                sigma: model.sigma.clone(),
            };
            let seed = format!("set seed {n}");
            let sessions = [(); 2].map(|()| {
                let mut session = StataSession::new(std::env::temp_dir());
                session.run_script(&seed).unwrap();
                session
            });
            for _ in 0..4 {
                model.fill(Some(&sessions[0])).unwrap();
                model.draw(&sessions[0]).unwrap();
                other.step(&sessions[1]);
            }
            let bits = |of: &[f64]| of.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            for (j, y) in other.y.iter().enumerate() {
                let own: Vec<f64> = model.values(j).collect();
                assert!(bits(&own) == bits(y), "{n} rows, {p} on {q}, variable {j}");
            }
            assert_eq!(bits(&model.sigma), bits(&other.sigma));
            let states = [0, 1].map(|at: usize| sessions[at].rng_uniform().to_bits());
            assert_eq!(states[0], states[1]);
        }
    }

    /// Covariates that stay the same are not made orthonormal again, and the draws are the same.
    #[test]
    fn the_same_covariates_give_the_same_model() {
        let value = |i: usize| ((i * i % 9973) as f64 * 0.377).sin();
        let n = 90;
        let x: Vec<Vec<f64>> = (0..3)
            .map(|j| (0..n).map(|i| value(i * 5 + j)).collect())
            .collect();
        let mut y: Vec<Vec<f64>> = (0..2)
            .map(|j| (0..n).map(|i| value(i * 7 + j)).collect())
            .collect();
        (0..n).step_by(8).for_each(|row| y[0][row] = f64::NAN);
        (0..n).step_by(9).for_each(|row| y[1][row] = f64::NAN);
        // One row has no value at all, and one no covariates.
        y[1][8] = f64::NAN;
        let (rows, all): (Vec<usize>, Vec<usize>) = ((0..n - 1).collect(), (0..n).collect());
        let drawn = [true, false].map(|same| {
            let mut session = StataSession::new(std::env::temp_dir());
            session.run_script("set seed 6").unwrap();
            let mut model = Normal::start(&x, &y, &rows, &all).unwrap();
            for _ in 0..3 {
                model.fill(Some(&session)).unwrap();
                model.draw(&session).unwrap();
                model = model.next(&x, &y, (&rows, &all), same).unwrap();
            }
            model.fill(Some(&session)).unwrap();
            let values = model.y.iter().chain(&model.sigma).map(|x| x.to_bits());
            values.collect::<Vec<_>>()
        });
        assert!(drawn[0] == drawn[1]);
    }
}
