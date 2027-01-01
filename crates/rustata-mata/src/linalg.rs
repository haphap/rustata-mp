//! Dense linear algebra for Mata on `faer` 0.24.
//!
//! Factorizations (LU, QR, SVD, symmetric eigen) run on `faer`; the sweep
//! inverse [`invsym`], [`cholesky`], and the `cross` family are implemented here because their
//! Mata-specific rules (dynamic pivoting with column dropping, missing-row exclusion, constant
//! columns) have no `faer` equivalent.
//!
//! # Semantics established by black-box probes of StataNow/SE 19.5
//!
//! - `invsym(A)` sweeps, at each step, the unswept column with the largest *current* diagonal
//!   (ties to the lowest index). A column whose current pivot is `<= 0`, below `1e-19`, or not
//!   above `1e-9` times its original diagonal is dropped: its row and column of the result are
//!   zero and `diag0cnt()` counts it. `invsym((1, 1 \ 1, 1 + 7e-10))` drops column 1 while
//!   `1 + 1e-9` keeps it; `invsym(diag((1, 1e-17)))` keeps both columns while
//!   `diag((1, 5e-20))` drops the second. Any missing element makes the result all missing.
//! - `cholesky()` of a matrix that is not positive definite is a lower triangle of `.` (upper
//!   triangle zero); `luinv()` and `cholinv()` of singular matrices are all missing.
//! - `cross(X, Z)` excludes every row in which `X`, `Z`, or the weight is missing.
//! - `symeigenvalues()` is a row vector in descending order.

use faer::linalg::solvers::{DenseSolveCore, Solve};
use faer::{Mat, MatRef, Side, c64 as Complex64};

use crate::error::{MataError, MataResult};
use crate::row_loops::{
    lanes_dot, reflect, reflect_first_row_last, solve_lower, solve_upper, sweep_symmetric,
    transposed,
};
use crate::value::{ComplexMatrix, MataComplex, MataReal, Matrix, RealMatrix};

/// Relative pivot tolerance of [`invsym`]: a pivot must exceed this times its column's
/// original diagonal.
pub const INVSYM_REL_TOL: f64 = 1e-9;
/// Absolute pivot floor of [`invsym`].
pub const INVSYM_ABS_TOL: f64 = 1e-19;

/// Copy `m` into a `faer` matrix, or `None` when any element is missing (callers decide how
/// missing values propagate for each function).
#[must_use]
pub fn to_faer(m: &RealMatrix) -> Option<Mat<f64>> {
    if m.as_slice().iter().any(|v| v.is_missing()) {
        return None;
    }
    // Reclaim pooled `MataReal` scratch before `faer` allocates infallible O(n^2) workspaces on
    // non-tiny dense inputs (>= 32 KiB) so tight OS/WASM memory limits never abort.
    if m.len() >= 4_096 {
        crate::scratch_pool::evict_thread_scratch_pools();
    }
    let cols = m.cols();
    let data = m.as_slice();
    Some(Mat::<f64>::from_fn(m.rows(), cols, |i, j| {
        data[i * cols + j].to_stata_double()
    }))
}

/// Copy a `faer` matrix into a [`RealMatrix`]; NaN, infinite, and out-of-range results become
/// system missing `.`. Returns `r(3900)` on OOM.
pub fn from_faer(m: MatRef<'_, f64>) -> MataResult<RealMatrix> {
    let (rows, cols) = (m.nrows(), m.ncols());
    let mut data = crate::value::alloc_elements(rows, cols)?;
    for i in 0..rows {
        for j in 0..cols {
            data.push(MataReal::new(m[(i, j)]));
        }
    }
    Matrix::from_vec(rows, cols, data)
}

/// `rows × cols` matrix of system missing (`r(3900)` on OOM).
pub fn missing_matrix(rows: usize, cols: usize) -> MataResult<RealMatrix> {
    Matrix::filled(rows, cols, MataReal::MISSING)
}

fn require_square(a: &RealMatrix, what: &str) -> MataResult<usize> {
    if a.rows() != a.cols() {
        return Err(MataError::runtime(
            3205,
            format!(
                "{what}: square matrix required ({} x {})",
                a.rows(),
                a.cols()
            ),
        ));
    }
    Ok(a.rows())
}

fn dense(a: &RealMatrix) -> MataResult<Vec<f64>> {
    let mut out = crate::value::alloc_elements(a.rows(), a.cols())?;
    for v in a.as_slice() {
        out.push(v.to_stata_double());
    }
    Ok(out)
}

fn from_dense(rows: usize, cols: usize, data: &[f64]) -> MataResult<RealMatrix> {
    let mut out = crate::value::alloc_elements(rows, cols)?;
    for &v in data {
        out.push(MataReal::new(v));
    }
    Matrix::from_vec(rows, cols, out)
}

pub(crate) fn invsym_tracked(
    a: &RealMatrix,
    order: Option<&[usize]>,
) -> MataResult<(RealMatrix, bool)> {
    let n = require_square(a, "invsym()")?;
    // Of a matrix that is not symmetric, Stata uses the upper triangle, and the code below the lower.
    let cell = |i: usize, j: usize| a.as_slice()[i * n + j];
    if (0..n).any(|i| (0..i).any(|j| cell(i, j) != cell(j, i))) {
        return Ok((invsym(&a.try_transpose_tracked()?.0, order)?, false));
    }
    if order.is_none() {
        if n == 2 {
            return Ok((crate::tiny_linalg::invsym_tiny::<2>(a)?, true));
        }
        if n == 3 {
            return Ok((crate::tiny_linalg::invsym_tiny::<3>(a)?, true));
        }
    }
    Ok((invsym(a, order)?, false))
}

/// Mata `invsym(A [, order])`: generalized inverse of a symmetric matrix by sweeping, dropping
/// (zeroing) columns whose pivots are not positive enough. `order` lists 0-based columns to
/// sweep first, in that order.
///
/// The arithmetic reproduces Stata's exact tie behavior: each sweep updates only the lower
/// triangle (`a[i,j] -= a[i,k] * (a[j,k] / d)` for `i >= j`) and mirrors it, and the pivot is
/// the unswept column with the strictly largest current diagonal (exact ties go to the lowest
/// index). The swept block holds `-inverse`, so the result is its negation.
pub fn invsym(a: &RealMatrix, order: Option<&[usize]>) -> MataResult<RealMatrix> {
    let n = require_square(a, "invsym()")?;
    if a.as_slice().iter().any(|v| v.is_missing()) {
        return missing_matrix(n, n);
    }
    // Symmetric input: use the lower triangle.
    let mut m = dense(a)?;
    // For each column its first diagonal, and whether it is swept or dropped.
    let mut orig = crate::value::alloc_elements(1, n)?;
    orig.extend((0..n).map(|k| m[k * n + k]));
    let mut state = crate::value::alloc_filled(1, n, Column::Left)?;
    let pivot_ok = |k: usize, cur: f64| cur >= INVSYM_ABS_TOL && cur > INVSYM_REL_TOL * orig[k];
    let mut forced = order.unwrap_or(&[]).iter().copied();
    sweep_symmetric(&mut m, n, |diagonal| {
        loop {
            let k = if let Some(k) = forced.next() {
                if state.get(k) != Some(&Column::Left) {
                    continue;
                }
                k
            } else {
                let left = (0..n).filter(|&k| state[k] == Column::Left);
                left.reduce(|best, k| {
                    if diagonal[k] > diagonal[best] {
                        k
                    } else {
                        best
                    }
                })?
            };
            if pivot_ok(k, diagonal[k]) {
                state[k] = Column::Swept;
                return Some(k);
            }
            state[k] = Column::Dropped;
        }
    })?;
    // The rows and columns that were dropped are zero.
    let swept = |i: usize| state[i] == Column::Swept;
    for_each_below_diagonal(n, |i, j| {
        let v = if swept(i) && swept(j) {
            -m[i * n + j]
        } else {
            0.0
        };
        m[i * n + j] = v;
        m[j * n + i] = v;
    });
    for k in 0..n {
        m[k * n + k] = if swept(k) { -m[k * n + k] } else { 0.0 };
    }
    from_dense(n, n, &m)
}

/// What [`invsym`] has done with a column.
#[derive(Clone, Copy, PartialEq)]
enum Column {
    Left,
    Swept,
    Dropped,
}

/// Number of zero diagonal elements (`diag0cnt()`).
pub fn diag0cnt(a: &RealMatrix) -> MataResult<usize> {
    let n = require_square(a, "diag0cnt()")?;
    Ok((0..n)
        .filter(|&k| a.as_slice()[k * n + k].to_stata_double() == 0.0)
        .count())
}

/// Calls `f(i, j)` for every element `j < i` below the diagonal of an `n x n` matrix, one small
/// block after the other. A loop that reads along rows and writes down columns, or the other way
/// round, then stays in the cache.
pub(crate) fn for_each_below_diagonal(n: usize, mut f: impl FnMut(usize, usize)) {
    const BLOCK: usize = 8;
    for first_row in (0..n).step_by(BLOCK) {
        for first_col in (0..=first_row).step_by(BLOCK) {
            for i in first_row..(first_row + BLOCK).min(n) {
                for j in first_col..(first_col + BLOCK).min(i) {
                    f(i, j);
                }
            }
        }
    }
}

/// Lower Cholesky factor of `a` (row by row, only its lower triangle is read) in the memory of
/// `a`, or `None` when `a` is not positive definite.
fn cholesky_factor(mut a: Vec<f64>, n: usize) -> Option<Vec<f64>> {
    if n < 24 {
        return cholesky_elements(&mut a, n).then_some(a);
    }
    // The transposed factor has each column of `L` in one piece of memory, so that a whole column
    // is reduced at once. Wide registers give the same bits.
    for_each_below_diagonal(n, |i, j| a[j * n + i] = a[i * n + j]);
    let positive_definite = crate::wide::wide(
        #[inline(always)]
        || cholesky_columns(&mut a, n),
    );
    if !positive_definite {
        return None;
    }
    for_each_below_diagonal(n, |i, j| {
        a[i * n + j] = a[j * n + i];
        a[j * n + i] = 0.0;
    });
    Some(a)
}

/// Turns `a` into its Cholesky factor, one element after the other: the quicker way for few
/// columns. `false` at the first pivot that is not positive and finite.
fn cholesky_elements(a: &mut [f64], n: usize) -> bool {
    for j in 0..n {
        for i in j..n {
            let mut t = a[i * n + j];
            for p in 0..j {
                t -= a[i * n + p] * a[j * n + p];
            }
            if i > j {
                a[i * n + j] = t / a[j * n + j];
            } else if t.is_nan() || t <= 0.0 || !t.is_finite() {
                return false;
            } else {
                a[j * n + j] = t.sqrt();
            }
        }
        a[j * n + j + 1..(j + 1) * n].fill(0.0);
    }
    true
}

/// Turns the upper triangle of `u` into the transposed Cholesky factor; `false` at the first
/// pivot that is not positive and finite.
///
/// Each element is `a[i,j] - l[i,1]*l[j,1] - l[i,2]*l[j,2] - ...`, as in [`cholesky_elements`], and
/// rounded after every product and every difference. Another order of the products, or a fused
/// multiply-add, changes the last bits of the result.
#[inline(always)]
fn cholesky_columns(u: &mut [f64], n: usize) -> bool {
    for j in 0..n {
        let (done, rest) = u.split_at_mut(j * n);
        let column = &mut rest[j..n];
        let earlier = |p: usize| &done[p * n + j..(p + 1) * n];
        let mut p = 0;
        while p + 4 <= j {
            let (c0, c1, c2, c3) = (earlier(p), earlier(p + 1), earlier(p + 2), earlier(p + 3));
            let (f0, f1, f2, f3) = (c0[0], c1[0], c2[0], c3[0]);
            for ((((x, a0), a1), a2), a3) in column.iter_mut().zip(c0).zip(c1).zip(c2).zip(c3) {
                *x = *x - a0 * f0 - a1 * f1 - a2 * f2 - a3 * f3;
            }
            p += 4;
        }
        for p in p..j {
            let c0 = earlier(p);
            let f0 = c0[0];
            for (x, a0) in column.iter_mut().zip(c0) {
                *x -= a0 * f0;
            }
        }
        let pivot = column[0];
        if pivot.is_nan() || pivot <= 0.0 || !pivot.is_finite() {
            return false;
        }
        let d = pivot.sqrt();
        column[0] = d;
        for x in &mut column[1..] {
            *x /= d;
        }
    }
    true
}

/// Mata `cholesky(A)`: the lower-triangular `L` with `A = LL'`; a lower triangle of missing
/// values when `A` is not positive definite (or has missing values).
pub fn cholesky(a: &RealMatrix) -> MataResult<RealMatrix> {
    let n = require_square(a, "cholesky()")?;
    let factor = if a.as_slice().iter().any(|v| v.is_missing()) {
        None
    } else {
        cholesky_factor(dense(a)?, n)
    };
    match factor {
        Some(l) => from_dense(n, n, &l),
        None => {
            let mut data = crate::value::alloc_filled(n, n, MataReal::ZERO)?;
            for i in 0..n {
                for j in 0..=i {
                    data[i * n + j] = MataReal::MISSING;
                }
            }
            Matrix::from_vec(n, n, data)
        }
    }
}

/// Effective tolerance `eta` from a solver's default and the optional user `tol` (Mata's signed
/// convention): a positive `tol` scales the default, a negative `tol` is the absolute tolerance
/// `|tol|`, and `0` means no tolerance. Values `<= eta` count as zero.
#[must_use]
pub fn effective_tol(default: f64, tol: Option<f64>) -> f64 {
    match tol {
        None => default,
        Some(t) if t > 0.0 => default * t,
        Some(t) if t < 0.0 => -t,
        Some(_) => 0.0,
    }
}

/// Relative tolerance of the triangular-factor solvers (LU, Cholesky, QR): the default `eta`
/// is this times the mean absolute diagonal of the factor.
pub(crate) const FACTOR_TOL: f64 = 1e-13;

/// Whether a triangular factor with diagonal `diag` of an `n`-column matrix is singular under
/// `tol`: some `|d| <= eta` with `eta` from `1e-13 * trace(|diag|) / n`.
fn factor_singular(diag: &[f64], n: usize, tol: Option<f64>) -> bool {
    factor_rank(diag, n, tol) < diag.len()
}

/// Leading diagonal elements of a triangular factor above `eta` (see [`factor_singular`]).
fn factor_rank(diag: &[f64], n: usize, tol: Option<f64>) -> usize {
    if n == 0 {
        return 0;
    }
    let mean = diag.iter().map(|d| d.abs()).sum::<f64>() / n as f64;
    let eta = effective_tol(FACTOR_TOL * mean, tol);
    diag.iter()
        .take_while(|d| d.is_finite() && d.abs() > eta)
        .count()
}

fn lu_diag(u: MatRef<'_, f64>) -> MataResult<Vec<f64>> {
    let len = u.nrows().min(u.ncols());
    let mut diag = crate::value::alloc_elements(1, len)?;
    for k in 0..len {
        diag.push(u[(k, k)]);
    }
    Ok(diag)
}

/// Mata `luinv(A [, tol])`: inverse by LU decomposition; all missing when `A` is singular.
pub fn luinv(a: &RealMatrix, tol: Option<f64>) -> MataResult<RealMatrix> {
    let n = require_square(a, "luinv()")?;
    let Some(f) = to_faer(a) else {
        return missing_matrix(n, n);
    };
    if n == 0 {
        return Matrix::empty(0, 0);
    }
    let lu = f.partial_piv_lu();
    if factor_singular(&lu_diag(lu.U())?, n, tol) {
        return missing_matrix(n, n);
    }
    from_faer(lu.inverse().as_ref())
}

/// Cholesky factor of a positive-definite `A` that is nonsingular under `tol`.
fn cholesky_checked(a: &RealMatrix, n: usize, tol: Option<f64>) -> MataResult<Option<Vec<f64>>> {
    if a.as_slice().iter().any(|v| v.is_missing()) {
        return Ok(None);
    }
    let Some(l) = cholesky_factor(dense(a)?, n) else {
        return Ok(None);
    };
    let mut diag = crate::value::alloc_elements(1, n)?;
    for k in 0..n {
        diag.push(l[k * n + k]);
    }
    Ok((!factor_singular(&diag, n, tol)).then_some(l))
}

pub(crate) fn cholinv_tracked(a: &RealMatrix, tol: Option<f64>) -> MataResult<(RealMatrix, bool)> {
    let n = require_square(a, "cholinv()")?;
    if n == 2 {
        return Ok((crate::tiny_linalg::cholinv_tiny::<2>(a, tol)?, true));
    }
    if n == 3 {
        return Ok((crate::tiny_linalg::cholinv_tiny::<3>(a, tol)?, true));
    }
    Ok((cholinv(a, tol)?, false))
}

/// Mata `cholinv(A [, tol])`: inverse of a positive-definite matrix; all missing otherwise.
pub fn cholinv(a: &RealMatrix, tol: Option<f64>) -> MataResult<RealMatrix> {
    let n = require_square(a, "cholinv()")?;
    let Some(l) = cholesky_checked(a, n, tol)? else {
        return missing_matrix(n, n);
    };
    let mut inv = crate::value::alloc_filled(n, n, 0.0f64)?;
    inv.iter_mut().step_by(n + 1).for_each(|cell| *cell = 1.0);
    solve_cholesky(&l, n, &mut inv, n, true);
    from_dense(n, n, &inv)
}

/// Solves `LL' X = B`, where `x` has the rows of `B` and then those of `X`, of `cols` cells each.
fn solve_cholesky(l: &[f64], n: usize, x: &mut [f64], cols: usize, is_identity: bool) {
    solve_lower(x, cols, is_identity, |i, p| l[i * n + p]);
    solve_upper(x, cols, |i, p| l[p * n + i]);
}

/// Householder QR with column pivoting in the exact floating-point arithmetic of Stata 19.5's
/// `hqrdp()` (LAPACK `dgeqp3` / `dlaqp2`, whose licence is in LICENSE-LAPACK), fitted bit for bit by black-box probes of `hqrdp()`'s
/// `R`, `tau`, `H`, and permutation on 620 random integer designs.
///
/// On exactly collinear designs the remaining columns' partial norms tie in exact arithmetic,
/// so the pivot order (and therefore which coefficients `qrsolve()` zeroes) is decided by
/// rounding. Reproducing Stata's choice needs every piece below:
///
/// - column norms are the reference BLAS `dnrm2` (scaled sum of squares, with `ssq * q * q`
///   associated left to right);
/// - reflectors are LAPACK `dlarfg` (`beta = -sign(dlapy2(alpha, xnorm), alpha)`, `v = x * (1 /
///   (alpha - beta))`, `tau = (beta - alpha) / beta`);
/// - a reflector is applied by `dlarf`: `v` is trimmed to its last nonzero row and the
///   trailing block to its last nonzero column, `w = C'v`, then `C -= v (tau w)'`. The dot
///   products `C'v` follow Stata's BLAS kernel bit for bit (see [`reflect`]): exact-norm
///   ties such as `(a, b, a + b)` are broken by the last bit of the downdated norms, so any other
///   summation order keeps a different basis column;
/// - partial norms are downdated as `dlaqp2` does (`vn1 * sqrt(1 - (|r| / vn1)^2)`,
///   recomputed with `dnrm2` after heavy cancellation, `tol3z = sqrt(2^-53)`), and the pivot is
///   the first column with the largest partial norm (`idamax`).
struct PivotedQr {
    m: usize,
    n: usize,
    /// `m x n` column by column; `R` on and above the diagonal.
    r: Vec<f64>,
    /// Householder reflectors `(first row, v (v[0] = 1), tau)` in application order.
    reflectors: Vec<(usize, Vec<f64>, f64)>,
    /// `perm[j]`: the original column at pivoted position `j`.
    perm: Vec<usize>,
}

/// Reference BLAS `dnrm2`: the scaled sum of squares, associated exactly as Stata's BLAS
/// computes it (`ssq = 1 + ssq * q * q` evaluates `(ssq * q) * q`).
fn dnrm2(x: impl Iterator<Item = f64>) -> f64 {
    let (mut scale, mut ssq) = (0.0f64, 1.0f64);
    for v in x {
        if v != 0.0 {
            let a = v.abs();
            if scale < a {
                let q = scale / a;
                ssq = 1.0 + ssq * q * q;
                scale = a;
            } else {
                let q = a / scale;
                ssq += q * q;
            }
        }
    }
    scale * ssq.sqrt()
}

/// LAPACK `dlapy2`: `sqrt(x^2 + y^2)` without destructive underflow or overflow.
fn lapy2(x: f64, y: f64) -> f64 {
    let (x, y) = (x.abs(), y.abs());
    let (w, z) = (x.max(y), x.min(y));
    if z == 0.0 {
        w
    } else {
        w * (1.0 + (z / w) * (z / w)).sqrt()
    }
}

impl PivotedQr {
    fn new(rows: &[f64], m: usize, n: usize) -> MataResult<Self> {
        let mut r = crate::value::alloc_filled(n, m, 0.0f64)?;
        transposed(rows, n, &mut r);
        let mut perm = crate::value::alloc_elements(1, n)?;
        perm.extend(0..n);
        let k = m.min(n);
        let mut reflectors = crate::value::alloc_elements(1, k)?;
        let mut vn1 = crate::value::alloc_elements(1, n)?;
        for j in 0..n {
            vn1.push(dnrm2(r[j * m..][..m].iter().copied()));
        }
        let mut vn2 = crate::value::alloc_elements(1, n)?;
        vn2.extend_from_slice(&vn1);
        // LAPACK `sqrt(dlamch('Epsilon'))` with `dlamch('Epsilon') = 2^-53`.
        let tol3z = (f64::EPSILON / 2.0).sqrt();
        for i in 0..k {
            let mut best = i;
            for j in i + 1..n {
                if vn1[j].abs() > vn1[best].abs() {
                    best = j;
                }
            }
            if best != i {
                swap_col_major(&mut r, m, i, best);
                perm.swap(i, best);
                vn1[best] = vn1[i];
                vn2[best] = vn2[i];
            }
            // dlarfg on A[i.., i].
            let (done, after) = r.split_at_mut((i + 1) * m);
            let own = &mut done[i * m + i..];
            let alpha = own[0];
            let xnorm = dnrm2(own[1..].iter().copied());
            let mut v = crate::value::alloc_filled(1, m - i, 0.0f64)?;
            v[0] = 1.0;
            let tau = if xnorm == 0.0 {
                0.0
            } else {
                let beta = -lapy2(alpha, xnorm).copysign(alpha);
                let scale = 1.0 / (alpha - beta);
                for (v, x) in v.iter_mut().zip(&*own).skip(1) {
                    *v = x * scale;
                }
                own[0] = beta;
                (beta - alpha) / beta
            };
            own[1..].fill(0.0);
            reflect(after, m, i, &v, tau);
            // dlaqp2: downdate the partial column norms (recompute after heavy cancellation).
            for (j, column) in (i + 1..n).zip(after.chunks_exact(m)) {
                if vn1[j] == 0.0 {
                    continue;
                }
                let ratio = column[i].abs() / vn1[j];
                let temp = (1.0 - ratio * ratio).max(0.0);
                let scaled = vn1[j] / vn2[j];
                if temp * (scaled * scaled) <= tol3z {
                    if i + 1 < m {
                        vn1[j] = dnrm2(column[i + 1..].iter().copied());
                        vn2[j] = vn1[j];
                    } else {
                        vn1[j] = 0.0;
                        vn2[j] = 0.0;
                    }
                } else {
                    vn1[j] *= temp.sqrt();
                }
            }
            reflectors.push((i, v, tau));
        }
        Ok(Self {
            m,
            n,
            r,
            reflectors,
            perm,
        })
    }

    fn diag(&self) -> MataResult<Vec<f64>> {
        let k = self.m.min(self.n);
        let mut out = crate::value::alloc_elements(1, k)?;
        for i in 0..k {
            out.push(self.r[i * self.m + i]);
        }
        Ok(out)
    }

    /// Numerical rank: leading `|R[k,k]| > eta`, `eta` from `1e-13 * trace(|diag R|) / n`.
    fn rank(&self, tol: Option<f64>) -> MataResult<usize> {
        Ok(factor_rank(&self.diag()?, self.n, tol))
    }

    /// `R11^-1 Y` for the leading `rank` rows of `y`, of `cols` cells each, put into the rows of the
    /// `n` columns of `A`. The other rows are zero.
    fn back_substitute(&self, y: &mut [f64], cols: usize, rank: usize) -> MataResult<Vec<f64>> {
        let mut x = crate::value::alloc_filled(self.n, cols, 0.0f64)?;
        if cols > 0 {
            solve_upper(y, cols, |i, j| self.r[j * self.m + i]);
            for (z, &column) in y.chunks_exact(cols).zip(&self.perm[..rank]) {
                x[column * cols..][..cols].copy_from_slice(z);
            }
        }
        Ok(x)
    }

    /// Basic solution of `AX = B` (`B` row-major with `cols` columns) on the leading `rank`
    /// pivoted columns; the other coefficients are zero.
    fn solve(&self, b: &[f64], cols: usize, rank: usize) -> MataResult<Vec<f64>> {
        // `Q'B`, applying the reflectors as `dlarf` does.
        let mut y = crate::value::alloc_filled(cols, self.m, 0.0f64)?;
        transposed(b, cols, &mut y);
        for (k, v, tau) in &self.reflectors {
            reflect(&mut y, self.m, *k, v, *tau);
        }
        let mut leading = crate::value::alloc_filled(rank, cols, 0.0f64)?;
        for (i, row) in leading.chunks_exact_mut(cols.max(1)).enumerate() {
            for (cell, column) in row.iter_mut().zip(y.chunks_exact(self.m)) {
                *cell = column[i];
            }
        }
        self.back_substitute(&mut leading, cols, rank)
    }
}

fn require_not_wide(a: &RealMatrix, what: &str) -> MataResult<()> {
    if a.rows() < a.cols() {
        return Err(MataError::Conformability(format!(
            "{what}: rows(A) < cols(A) ({} x {})",
            a.rows(),
            a.cols()
        )));
    }
    Ok(())
}

/// Mata `qrinv(A [, rank [, tol]])`: generalized inverse by column-pivoted QR and the numerical
/// rank (`None` with missing input). Equal to `qrsolve(A, I(rows(A)))`, but computed from the
/// thin factor (`P R11^-1 Q1'`) so a tall `m x n` input needs `O(m n)` memory, not `O(m^2)`:
/// `qrinv(J(35000, 1, 1))` is a `1 x 35000` row of `1/35000`.
pub fn qrinv(a: &RealMatrix, tol: Option<f64>) -> MataResult<(RealMatrix, Option<usize>)> {
    require_not_wide(a, "qrinv()")?;
    let (m, n) = a.shape();
    if a.as_slice().iter().any(|v| v.is_missing()) {
        return Ok((missing_matrix(n, m)?, None));
    }
    let qr = PivotedQr::new(&dense(a)?, m, n)?;
    let rank = qr.rank(tol)?;
    // Q1 = H_1 ... H_k E (first `rank` columns of Q), m x rank, column by column.
    let mut q1 = crate::value::alloc_filled(rank, m, 0.0f64)?;
    q1.iter_mut().step_by(m + 1).for_each(|cell| *cell = 1.0);
    for (k, v, tau) in qr.reflectors.iter().rev() {
        reflect(&mut q1, m, *k, v, *tau);
    }
    // X[perm[i], .] = (R11^-1 Q1')[i, .], where the columns of Q1 are the rows of Q1'.
    let x = qr.back_substitute(&mut q1, m, rank)?;
    Ok((from_dense(n, m, &x)?, Some(rank)))
}

fn solve_shape(a: &RealMatrix, b: &RealMatrix, what: &str) -> MataResult<()> {
    if a.rows() != b.rows() {
        return Err(MataError::Conformability(format!(
            "{what}: {} x {} and {} x {}",
            a.rows(),
            a.cols(),
            b.rows(),
            b.cols()
        )));
    }
    Ok(())
}

/// Mata `lusolve(A, B [, tol])`: `X` with `AX = B`; all missing when `A` is singular.
pub fn lusolve(a: &RealMatrix, b: &RealMatrix, tol: Option<f64>) -> MataResult<RealMatrix> {
    let n = require_square(a, "lusolve()")?;
    solve_shape(a, b, "lusolve()")?;
    let (Some(fa), Some(fb)) = (to_faer(a), to_faer(b)) else {
        return missing_matrix(n, b.cols());
    };
    if n == 0 {
        return Matrix::empty(0, b.cols());
    }
    let lu = fa.partial_piv_lu();
    if factor_singular(&lu_diag(lu.U())?, n, tol) {
        return missing_matrix(n, b.cols());
    }
    from_faer(lu.solve(&fb).as_ref())
}

/// The complex matrix `a`; `None` when a cell is missing.
fn complex_to_faer(a: &ComplexMatrix) -> Option<Mat<Complex64>> {
    let missing = a.as_slice().iter().any(|z| z.is_missing());
    let cell = |i: usize, j: usize| {
        let z = a.as_slice()[i * a.cols() + j];
        Complex64::new(z.re.to_stata_double(), z.im.to_stata_double())
    };
    (!missing).then(|| Mat::from_fn(a.rows(), a.cols(), cell))
}

/// Mata `lusolve(A, B [, tol])` of complex numbers, and `luinv(A [, tol])` without `b`.
pub(crate) fn complex_lusolve(
    a: &ComplexMatrix,
    b: Option<&ComplexMatrix>,
    tol: Option<f64>,
) -> MataResult<ComplexMatrix> {
    let (n, k) = (a.rows(), b.map_or(a.rows(), Matrix::cols));
    let b = match b {
        Some(b) => complex_to_faer(b),
        None => Some(Mat::<Complex64>::identity(n, n)),
    };
    let missing = || Matrix::filled(n, k, MataComplex::MISSING);
    let (Some(a), Some(b)) = (complex_to_faer(a), b) else {
        return missing();
    };
    let lu = a.partial_piv_lu();
    let diagonal: Vec<f64> = (0..n).map(|i| lu.U()[(i, i)].norm()).collect();
    if factor_singular(&diagonal, n, tol) {
        return missing();
    }
    let x = lu.solve(&b);
    let cells = (0..n * k).map(|i| x[(i / k, i % k)]);
    Matrix::from_vec(n, k, cells.map(|z| MataComplex::new(z.re, z.im)).collect())
}

/// Mata `det(A)` of a square complex matrix.
pub(crate) fn complex_det(a: &ComplexMatrix) -> MataComplex {
    let Some(a) = complex_to_faer(a) else {
        return MataComplex::MISSING;
    };
    let det = a.determinant();
    MataComplex::new(det.re, det.im)
}

/// Mata `cholsolve(A, B [, tol])`: `X` with `AX = B` for positive-definite `A`; all missing
/// otherwise. Each column of `B` is solved on its own: a column with a missing value gives a
/// missing column of `X` (Stata 19.5).
pub fn cholsolve(a: &RealMatrix, b: &RealMatrix, tol: Option<f64>) -> MataResult<RealMatrix> {
    let n = require_square(a, "cholsolve()")?;
    solve_shape(a, b, "cholsolve()")?;
    let Some(l) = cholesky_checked(a, n, tol)? else {
        return missing_matrix(n, b.cols());
    };
    let k = b.cols();
    let bv = b.as_slice();
    let mut x = dense(b)?;
    solve_cholesky(&l, n, &mut x, k, false);
    for c in 0..k {
        if bv.iter().skip(c).step_by(k).any(|v| v.is_missing()) {
            x.iter_mut().skip(c).step_by(k).for_each(|v| *v = f64::NAN);
        }
    }
    from_dense(n, k, &x)
}

/// Mata `qrsolve(A, B [, rank [, tol]])`: least-squares `X` by column-pivoted QR. Columns
/// beyond the numerical rank get zero coefficients (the basic solution). Returns the rank too:
/// `None` when `A` has missing values. The rank comes from `A` alone; when `B` has any missing
/// value the coefficients of the retained columns are all missing and the dropped columns' rows
/// stay zero (Stata 19.5).
pub fn qrsolve(
    a: &RealMatrix,
    b: &RealMatrix,
    tol: Option<f64>,
) -> MataResult<(RealMatrix, Option<usize>)> {
    solve_shape(a, b, "qrsolve()")?;
    require_not_wide(a, "qrsolve()")?;
    let (m, n) = a.shape();
    let k = b.cols();
    if a.as_slice().iter().any(|v| v.is_missing()) {
        return Ok((missing_matrix(n, k)?, None));
    }
    let qr = PivotedQr::new(&dense(a)?, m, n)?;
    let rank = qr.rank(tol)?;
    if b.as_slice().iter().any(|v| v.is_missing()) {
        let mut out = crate::value::alloc_filled(n, k, MataReal::ZERO)?;
        for &col in &qr.perm[..rank] {
            for c in 0..k {
                out[col * k + c] = MataReal::MISSING;
            }
        }
        return Ok((Matrix::from_vec(n, k, out)?, Some(rank)));
    }
    let x = qr.solve(&dense(b)?, k, rank)?;
    Ok((from_dense(n, k, &x)?, Some(rank)))
}

/// Mata `svsolve(A, B [, rank [, tol]])`: minimum-norm least-squares solution via the SVD
/// pseudoinverse (default `eta = rows(A) * max(s) * epsilon(1)`), returning `(X, rank)`.
/// A missing `A` yields an all-missing matrix of rank `0`; each column of `B` is solved on its
/// own so a column of `B` with a missing value yields a missing column of `X`, except when the
/// rank of `A` is `0` (a zero `A` or a tolerance above every singular value), where the whole
/// solution is zero (Stata 19.5).
pub fn svsolve(
    a: &RealMatrix,
    b: &RealMatrix,
    tol: Option<f64>,
) -> MataResult<(RealMatrix, Option<usize>)> {
    let (x, r, _, _) = svsolve_tracked(a, b, tol)?;
    Ok((x, r))
}

/// Counter-tracked [`svsolve`] returning `(X, rank, used_quick_win, used_simd)` so nested
/// `matmul` counters propagate accurately.
pub(crate) fn svsolve_tracked(
    a: &RealMatrix,
    b: &RealMatrix,
    tol: Option<f64>,
) -> MataResult<(RealMatrix, Option<usize>, bool, bool)> {
    solve_shape(a, b, "svsolve()")?;
    let (n, k) = (a.cols(), b.cols());
    if a.as_slice().iter().any(|v| v.is_missing()) {
        return Ok((missing_matrix(n, k)?, Some(0), false, false));
    }
    let rows = a.rows();
    let (p, r) = pinv_with(a, |smax| {
        effective_tol(rows as f64 * smax * f64::EPSILON, tol)
    })?;
    if r == Some(0) {
        // Rank 0 (an all-zero `A`, or a tolerance that zeroes every singular value): Stata 19.5
        // returns `J(cols(A), cols(B), 0)` even where `B` holds missing values.
        return Ok((
            Matrix::from_vec(n, k, crate::value::alloc_filled(n, k, MataReal::ZERO)?)?,
            r,
            false,
            false,
        ));
    }
    let bv = b.as_slice();
    let mut missing_col = crate::value::alloc_elements(1, k)?;
    for c in 0..k {
        missing_col.push((0..b.rows()).any(|i| bv[i * k + c].is_missing()));
    }
    if !missing_col.iter().any(|&m| m) {
        let (x, used_qw, used_simd) = crate::vm::matmul_tracked(&p, b)?;
        return Ok((x, r, used_qw, used_simd));
    }
    let mut clean_data = crate::value::alloc_elements(b.rows(), k)?;
    for (idx, v) in bv.iter().enumerate() {
        clean_data.push(if missing_col[idx % k.max(1)] {
            MataReal::ZERO
        } else {
            *v
        });
    }
    let clean = Matrix::from_vec(b.rows(), k, clean_data)?;
    let (mut x, used_qw, used_simd) = crate::vm::matmul_tracked(&p, &clean)?;
    for i in 0..n {
        for (c, &miss) in missing_col.iter().enumerate() {
            if miss {
                x.set(i, c, MataReal::MISSING)?;
            }
        }
    }
    Ok((x, r, used_qw, used_simd))
}

/// An SVD `(U, s, V)` with `A = U diag(s) V'` and `s` in descending order.
pub type Svd = (Mat<f64>, Vec<f64>, Mat<f64>);

/// Thin SVD `A = U diag(s) V'` with singular values in descending order (`s` as a vector).
pub fn svd_thin(a: &RealMatrix) -> MataResult<Option<Svd>> {
    let Some(f) = to_faer(a) else { return Ok(None) };
    let (m, n) = a.shape();
    let k = m.min(n);
    if k == 0 {
        return Ok(Some((Mat::zeros(m, 0), Vec::new(), Mat::zeros(n, 0))));
    }
    if let Some(diagonal) = diagonal_svd(a)? {
        return Ok(Some(diagonal));
    }
    let svd = f
        .thin_svd()
        .map_err(|_| MataError::runtime(3352, "svd(): failed to converge"))?;
    let mut s = crate::value::alloc_elements(1, k)?;
    let mut idx = crate::value::alloc_elements(1, k)?;
    for i in 0..k {
        s.push(svd.S().column_vector()[i]);
        idx.push(i);
    }
    idx.sort_unstable_by(|&x, &y| {
        s[y].partial_cmp(&s[x])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| x.cmp(&y))
    });
    let u = Mat::<f64>::from_fn(m, k, |i, j| svd.U()[(i, idx[j])]);
    let v = Mat::<f64>::from_fn(n, k, |i, j| svd.V()[(i, idx[j])]);
    let mut sorted_s = crate::value::alloc_elements(1, k)?;
    for &i in &idx {
        sorted_s.push(s[i]);
    }
    Ok(Some((u, sorted_s, v)))
}

/// Thin SVD of a matrix whose off-diagonal elements are all zero: the singular values are
/// exactly the absolute diagonal (as LAPACK's bidiagonal reduction leaves such a matrix
/// unchanged), so boundary comparisons against a tolerance match Stata bit for bit.
fn diagonal_svd(a: &RealMatrix) -> MataResult<Option<Svd>> {
    let (m, n) = a.shape();
    let k = m.min(n);
    let x = |i: usize, j: usize| a.as_slice()[i * n + j].to_stata_double();
    if (0..m).any(|i| (0..n).any(|j| i != j && x(i, j) != 0.0)) {
        return Ok(None);
    }
    let mut idx = crate::value::alloc_elements(1, k)?;
    for i in 0..k {
        idx.push(i);
    }
    idx.sort_unstable_by(|&p, &q| {
        x(q, q)
            .abs()
            .partial_cmp(&x(p, p).abs())
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| p.cmp(&q))
    });
    let mut s = crate::value::alloc_elements(1, k)?;
    for &i in &idx {
        s.push(x(i, i).abs());
    }
    let u = Mat::<f64>::from_fn(m, k, |i, j| if i == idx[j] { 1.0 } else { 0.0 });
    let v = Mat::<f64>::from_fn(n, k, |i, j| {
        if i == idx[j] {
            if x(i, i) < 0.0 { -1.0 } else { 1.0 }
        } else {
            0.0
        }
    });
    Ok(Some((u, s, v)))
}

/// Full SVD: `U` is `m × m`, `V` is `n × n`, singular values descending.
pub fn svd_full(a: &RealMatrix) -> MataResult<Option<Svd>> {
    let (m, n) = a.shape();
    // `U` is `m x m` and `V` is `n x n`: refuse impossible sizes with `r(3900)` up front.
    crate::value::ensure_allocatable(m, m)?;
    crate::value::ensure_allocatable(n, n)?;
    let Some(f) = to_faer(a) else { return Ok(None) };
    let k = m.min(n);
    if m == 0 || n == 0 {
        return Ok(Some((Mat::identity(m, m), Vec::new(), Mat::identity(n, n))));
    }
    let svd = f
        .svd()
        .map_err(|_| MataError::runtime(3352, "fullsvd(): failed to converge"))?;
    let mut s = crate::value::alloc_elements(1, k)?;
    let mut idx = crate::value::alloc_elements(1, k)?;
    for i in 0..k {
        s.push(svd.S().column_vector()[i]);
        idx.push(i);
    }
    idx.sort_unstable_by(|&x, &y| {
        s[y].partial_cmp(&s[x])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| x.cmp(&y))
    });
    let col = |j: usize| if j < k { idx[j] } else { j };
    let u = Mat::<f64>::from_fn(m, m, |i, j| svd.U()[(i, col(j))]);
    let v = Mat::<f64>::from_fn(n, n, |i, j| svd.V()[(i, col(j))]);
    let mut sorted_s = crate::value::alloc_elements(1, k)?;
    for &i in &idx {
        sorted_s.push(s[i]);
    }
    Ok(Some((u, sorted_s, v)))
}

/// Singular values in descending order, or `None` with missing input.
pub fn singular_values(a: &RealMatrix) -> MataResult<Option<Vec<f64>>> {
    Ok(svd_thin(a)?.map(|(_, s, _)| s))
}

/// Default `eta` of `rank()` and `pinv()`: `min(rows, cols) * max(s) * epsilon(1)`.
fn default_rank_tol(smax: f64, m: usize, n: usize) -> f64 {
    (m.min(n) as f64) * smax * f64::EPSILON
}

/// Mata `rank(A [, tol])`; missing input gives `None` (rank `.`).
pub fn rank(a: &RealMatrix, tol: Option<f64>) -> MataResult<Option<usize>> {
    let (m, n) = a.shape();
    let Some(s) = singular_values(a)? else {
        return Ok(None);
    };
    let eta = effective_tol(
        default_rank_tol(s.first().copied().unwrap_or(0.0), m, n),
        tol,
    );
    Ok(Some(s.iter().filter(|&&v| v > eta).count()))
}

/// Mata `pinv(A [, rank [, tol]])`: Moore-Penrose inverse and its rank.
pub fn pinv(a: &RealMatrix, tol: Option<f64>) -> MataResult<(RealMatrix, Option<usize>)> {
    let (m, n) = a.shape();
    pinv_with(a, |smax| effective_tol(default_rank_tol(smax, m, n), tol))
}

/// Moore-Penrose inverse dropping singular values `<= eta(max(s))`.
fn pinv_with(
    a: &RealMatrix,
    eta: impl FnOnce(f64) -> f64,
) -> MataResult<(RealMatrix, Option<usize>)> {
    let (m, n) = a.shape();
    let Some((u, s, v)) = svd_thin(a)? else {
        return Ok((missing_matrix(n, m)?, None));
    };
    let tol = eta(s.first().copied().unwrap_or(0.0));
    let k = s.len();
    let mut out = crate::value::alloc_filled(n, m, 0.0f64)?;
    let mut r = 0;
    for p in 0..k {
        if s[p] <= tol {
            continue;
        }
        r += 1;
        let inv = 1.0 / s[p];
        for i in 0..n {
            let vi = v[(i, p)] * inv;
            for j in 0..m {
                out[i * m + j] += vi * u[(j, p)];
            }
        }
    }
    Ok((from_dense(n, m, &out)?, Some(r)))
}

/// Mata `det(A)` by LU decomposition; missing input gives missing.
pub fn det(a: &RealMatrix) -> MataResult<MataReal> {
    let n = require_square(a, "det()")?;
    if n == 0 {
        return Ok(MataReal::ONE);
    }
    let Some(f) = to_faer(a) else {
        return Ok(MataReal::MISSING);
    };
    Ok(MataReal::new(f.determinant()))
}

/// Symmetric eigendecomposition: eigenvectors (columns) and eigenvalues, descending.
pub fn symeigen(a: &RealMatrix) -> MataResult<Option<(RealMatrix, RealMatrix)>> {
    let n = require_square(a, "symeigensystem()")?;
    let Some(f) = to_faer(a) else { return Ok(None) };
    if n == 0 {
        return Ok(Some((Matrix::empty(0, 0)?, Matrix::empty(1, 0)?)));
    }
    let evd = f
        .self_adjoint_eigen(Side::Lower)
        .map_err(|_| MataError::runtime(3352, "symeigensystem(): failed to converge"))?;
    // faer sorts ascending; Mata reports descending.
    let mut vals = crate::value::alloc_elements(1, n)?;
    for i in (0..n).rev() {
        vals.push(MataReal::new(evd.S().column_vector()[i]));
    }
    let mut vecs = crate::value::alloc_elements(n, n)?;
    for i in 0..n {
        for j in 0..n {
            vecs.push(MataReal::new(evd.U()[(i, n - 1 - j)]));
        }
    }
    Ok(Some((
        Matrix::from_vec(n, n, vecs)?,
        Matrix::row_vector(vals),
    )))
}

/// One eigenpair: the eigenvalue and its (unit-norm) eigenvector.
pub type EigenPair = (Complex64, Vec<Complex64>);

/// General (nonsymmetric) eigendecomposition: `(eigenvalue, unit-norm eigenvector)` pairs in
/// Mata's order, descending modulus (black-box Stata 19.5: eigenvalues `3, -5, 1` come back
/// `-5, 3, 1`; of a conjugate pair `+i` comes first). `None` when `A` holds a missing value.
pub fn general_eigen(a: &RealMatrix, what: &str) -> MataResult<Option<Vec<EigenPair>>> {
    let n = require_square(a, what)?;
    let Some(f) = to_faer(a) else { return Ok(None) };
    if n == 0 {
        return Ok(Some(Vec::new()));
    }
    let evd = f
        .eigen()
        .map_err(|_| MataError::runtime(3352, format!("{what}: failed to converge")))?;
    let mut indexed = crate::value::alloc_elements(1, n)?;
    for j in 0..n {
        let mut v = crate::value::alloc_elements(1, n)?;
        for i in 0..n {
            v.push(evd.U()[(i, j)]);
        }
        let norm = v
            .iter()
            .map(|z| z.re * z.re + z.im * z.im)
            .sum::<f64>()
            .sqrt();
        if norm > 0.0 {
            for z in &mut v {
                *z = Complex64::new(z.re / norm, z.im / norm);
            }
        }
        indexed.push((j, evd.S().column_vector()[j], v));
    }
    indexed.sort_unstable_by(|(ia, a, _), (ib, b, _)| {
        let (ma, mb) = (a.re.hypot(a.im), b.re.hypot(b.im));
        mb.total_cmp(&ma)
            .then(b.re.total_cmp(&a.re))
            .then(b.im.total_cmp(&a.im))
            .then_with(|| ia.cmp(ib))
    });
    let mut pairs = crate::value::alloc_elements(1, n)?;
    for (_, val, vec) in indexed {
        pairs.push((val, vec));
    }
    Ok(Some(pairs))
}

/// LU decomposition with partial pivoting: `(L, U, p)` with `A[p, .] = LU` and `p` a column
/// vector of 1-based row numbers. Missing input gives Stata's missing factors: `L` (`m x k`)
/// with a unit diagonal, zeros above and `.` below; `U` (`k x n`) with `.` on and above the
/// diagonal and zeros below; `p = (1::m)`.
pub fn lud(a: &RealMatrix) -> MataResult<(RealMatrix, RealMatrix, RealMatrix)> {
    let (m, n) = a.shape();
    let k = m.min(n);
    let identity_perm = || -> MataResult<RealMatrix> {
        let mut p = crate::value::alloc_elements(m, 1)?;
        for i in 1..=m {
            p.push(MataReal::new(i as f64));
        }
        Matrix::from_vec(m, 1, p)
    };
    let Some(f) = to_faer(a) else {
        let mut l_data = crate::value::alloc_elements(m, k)?;
        for i in 0..m {
            for j in 0..k {
                l_data.push(match i.cmp(&j) {
                    std::cmp::Ordering::Equal => MataReal::ONE,
                    std::cmp::Ordering::Less => MataReal::ZERO,
                    std::cmp::Ordering::Greater => MataReal::MISSING,
                });
            }
        }
        let l = Matrix::from_vec(m, k, l_data)?;
        let u = upper_missing(k, n)?;
        return Ok((l, u, identity_perm()?));
    };
    if m == 0 || n == 0 {
        return Ok((Matrix::empty(m, k)?, Matrix::empty(k, n)?, identity_perm()?));
    }
    let lu = f.partial_piv_lu();
    let (fwd, _) = lu.P().arrays();
    let mut p_data = crate::value::alloc_elements(fwd.len(), 1)?;
    for &i in fwd {
        p_data.push(MataReal::new((i + 1) as f64));
    }
    let p = Matrix::from_vec(fwd.len(), 1, p_data)?;
    Ok((from_faer(lu.L())?, from_faer(lu.U())?, p))
}

/// `rows x cols` with `.` on and above the diagonal and zeros below.
fn upper_missing(rows: usize, cols: usize) -> MataResult<RealMatrix> {
    upper_missing_scalar::<f64>(rows, cols)
}

/// Owned numeric matrix returned by the `[M-5] qrd()` Householder QR family.
pub enum QrMatrix {
    Real(RealMatrix),
    Complex(ComplexMatrix),
}

/// Borrowed numeric matrix input to the `[M-5] qrd()` Householder QR family.
#[derive(Clone, Copy)]
pub enum QrMatrixRef<'a> {
    Real(&'a RealMatrix),
    Complex(&'a ComplexMatrix),
}

/// Input permutation / pinned-column specification for `hqrdp`, `_hqrdp`, and `qrdp`.
pub enum QrPinInput<'a> {
    /// Input `p` was scalar missing (`.` .. `.z`): no pinned columns.
    Free,
    /// Input `p` was a `1 x n` real rowvector (validated as 0/1 on non-empty finite `A`).
    Explicit(&'a RealMatrix),
}

trait QrScalar: Copy {
    type Elem: Copy;
    const ZERO: Self;
    const ONE: Self;
    const ELEM_ZERO: Self::Elem;
    const ELEM_MISSING: Self::Elem;

    fn is_missing(e: Self::Elem) -> bool;
    fn to_scalar(e: Self::Elem) -> Self;
    fn into_elem(self) -> Self::Elem;
    fn abs_val(self) -> f64;
    fn conj(self) -> Self;
    fn nrm2(iter: impl Iterator<Item = Self>) -> f64;
    fn householder_step_col(col: &mut [Self], v: &mut Vec<Self>) -> MataResult<Self>;
    fn apply_left_row_major(
        a: &mut [Self],
        ld: usize,
        origin: (usize, usize),
        ncols: usize,
        v: &[Self],
        tau: Self,
        work: &mut [Self],
    );
    fn apply_left_col_major(
        h_col: &mut [Self],
        m: usize,
        row0: usize,
        col0: usize,
        ncols: usize,
        v: &[Self],
        tau: Self,
    );
    /// The step of `hqrdp()` for its only pinned column, which is the first of the `n` columns.
    fn only_pinned_step(h: &mut [Self], m: usize, n: usize, v: &mut Vec<Self>) -> MataResult<Self> {
        let tau = Self::householder_step_col(&mut h[..m], v)?;
        Self::apply_left_col_major(h, m, 0, 1, n - 1, v, tau.conj());
        Ok(tau)
    }
    fn wrap(m: Matrix<Self::Elem>) -> QrMatrix;
}

/// Contiguous row-major `dlarf` from the left: `C = (I - tau v v') C` on the block of `a` (row
/// stride `ld`) at `(row0, col0)` with `ncols` columns. Reuses caller `work` (`len >= ncols`).
fn apply_reflector_row_major_f64(
    a: &mut [f64],
    ld: usize,
    (row0, col0): (usize, usize),
    ncols: usize,
    v: &[f64],
    tau: f64,
    work: &mut [f64],
) {
    if tau == 0.0 || ncols == 0 {
        return;
    }
    let Some(last) = v.iter().rposition(|&x| x != 0.0) else {
        return;
    };
    let v = &v[..=last];
    let w = &mut work[..ncols];
    let r0_start = row0 * ld + col0;
    let v0 = v[0];
    if v0 == 1.0 {
        w.copy_from_slice(&a[r0_start..r0_start + ncols]);
    } else {
        for (wj, &aj) in w.iter_mut().zip(&a[r0_start..r0_start + ncols]) {
            *wj = v0 * aj;
        }
    }
    for (t, &vt) in v.iter().enumerate().skip(1) {
        if vt == 0.0 {
            continue;
        }
        let rs = (row0 + t) * ld + col0;
        for (wj, &aj) in w.iter_mut().zip(&a[rs..rs + ncols]) {
            *wj += vt * aj;
        }
    }
    for (t, &vt) in v.iter().enumerate() {
        let tv = tau * vt;
        if tv == 0.0 {
            continue;
        }
        let rs = (row0 + t) * ld + col0;
        for (aj, &wj) in a[rs..rs + ncols].iter_mut().zip(w.iter()) {
            *aj -= tv * wj;
        }
    }
}

/// LAPACK `dlarfg`: the reflector `v` (`v[0] = 1`) of `col`, whose cells below the first have the
/// norm `xnorm`. It leaves `beta` and `v[1..]` in `col` and returns `tau`.
fn householder_step_f64(
    col: &mut [f64],
    v: &mut Vec<f64>,
    xnorm: f64,
    divide: bool,
) -> MataResult<f64> {
    let len = col.len();
    v.clear();
    if v.capacity() < len {
        v.try_reserve(len - v.capacity())
            .map_err(|_| MataError::runtime(3900, "out of memory"))?;
    }
    v.push(1.0);
    let alpha = col[0];
    if xnorm == 0.0 {
        v.resize(len, 0.0);
        return Ok(0.0);
    }
    let norm = lapy2(alpha, xnorm);
    let beta = if alpha < 0.0 { norm } else { -norm };
    let denom = alpha - beta;
    let scale = 1.0 / denom;
    for cell in &mut col[1..] {
        let vi = if scale.is_finite() && !divide {
            *cell * scale
        } else {
            *cell / denom
        };
        *cell = vi;
        v.push(vi);
    }
    col[0] = beta;
    Ok((beta - alpha) / beta)
}

impl QrScalar for f64 {
    type Elem = MataReal;
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const ELEM_ZERO: MataReal = MataReal::ZERO;
    const ELEM_MISSING: MataReal = MataReal::MISSING;

    #[inline]
    fn is_missing(e: MataReal) -> bool {
        e.is_missing()
    }
    #[inline]
    fn to_scalar(e: MataReal) -> f64 {
        e.to_stata_double()
    }
    #[inline]
    fn into_elem(self) -> MataReal {
        MataReal::new(self)
    }
    #[inline]
    fn abs_val(self) -> f64 {
        self.abs()
    }
    #[inline]
    fn conj(self) -> f64 {
        self
    }
    fn nrm2(iter: impl Iterator<Item = f64>) -> f64 {
        dnrm2(iter)
    }
    fn householder_step_col(col: &mut [f64], v: &mut Vec<f64>) -> MataResult<f64> {
        let xnorm = dnrm2(col[1..].iter().copied());
        householder_step_f64(col, v, xnorm, false)
    }
    fn apply_left_row_major(
        a: &mut [f64],
        ld: usize,
        origin: (usize, usize),
        ncols: usize,
        v: &[f64],
        tau: f64,
        work: &mut [f64],
    ) {
        apply_reflector_row_major_f64(a, ld, origin, ncols, v, tau, work);
    }
    fn apply_left_col_major(
        h_col: &mut [f64],
        m: usize,
        row0: usize,
        col0: usize,
        ncols: usize,
        v: &[f64],
        tau: f64,
    ) {
        reflect(&mut h_col[col0 * m..][..ncols * m], m, row0, v, tau);
    }
    /// LAPACK takes the pinned columns as a block, whose arithmetic differs a little from that of
    /// the free ones (fitted black-box from the outputs of `hqrdp()` with one pinned column in
    /// Stata 19.5): the norm of more than 64 rows is a plain dot product, up to 20 rows are
    /// divided, and the first row is added last to the dot products with the other columns.
    fn only_pinned_step(h: &mut [f64], m: usize, n: usize, v: &mut Vec<f64>) -> MataResult<f64> {
        let (first, others) = h.split_at_mut(m);
        let x = &first[1..];
        // Where no square can have lost bits or overflowed.
        let safe = 2.0 * f64::MIN_POSITIVE / f64::EPSILON..f64::INFINITY;
        let xnorm = match lanes_dot::<8>(x, x) {
            squares if m > 64 && safe.contains(&squares) => squares.sqrt(),
            _ => dnrm2(x.iter().copied()),
        };
        let tau = householder_step_f64(first, v, xnorm, m <= 20)?;
        reflect_first_row_last(&mut others[..(n - 1) * m], m, v, tau);
        Ok(tau)
    }
    fn wrap(m: RealMatrix) -> QrMatrix {
        QrMatrix::Real(m)
    }
}

/// Reference BLAS `dznrm2`: scaled Euclidean norm of a complex sequence.
fn dznrm2(x: impl Iterator<Item = Complex64>) -> f64 {
    let (mut scale, mut ssq) = (0.0f64, 1.0f64);
    for z in x {
        for v in [z.re, z.im] {
            if v != 0.0 {
                let a = v.abs();
                if scale < a {
                    let q = scale / a;
                    ssq = 1.0 + ssq * q * q;
                    scale = a;
                } else {
                    let q = a / scale;
                    ssq += q * q;
                }
            }
        }
    }
    scale * ssq.sqrt()
}

/// LAPACK `dlapy3`: `sqrt(x^2 + y^2 + z^2)` without destructive underflow or overflow.
fn lapy3(x: f64, y: f64, z: f64) -> f64 {
    let (x, y, z) = (x.abs(), y.abs(), z.abs());
    let w = x.max(y).max(z);
    if w == 0.0 {
        0.0
    } else {
        let (rx, ry, rz) = (x / w, y / w, z / w);
        w * (rx * rx + ry * ry + rz * rz).sqrt()
    }
}

/// Smith's overflow-safe complex division (`a / b`).
#[inline]
fn c_div(a: Complex64, b: Complex64) -> Complex64 {
    if b.im.abs() <= b.re.abs() {
        let r = b.im / b.re;
        let d = b.re + b.im * r;
        Complex64::new((a.re + a.im * r) / d, (a.im - a.re * r) / d)
    } else {
        let r = b.re / b.im;
        let d = b.im + b.re * r;
        Complex64::new((a.re * r + a.im) / d, (a.im * r - a.re) / d)
    }
}

/// Contiguous row-major LAPACK `zlarf` from the left: `C = (I - tau * v * v^H) C`.
fn apply_complex_reflector_row_major(
    a: &mut [Complex64],
    ld: usize,
    (row0, col0): (usize, usize),
    ncols: usize,
    v: &[Complex64],
    tau: Complex64,
    work: &mut [Complex64],
) {
    if (tau.re == 0.0 && tau.im == 0.0) || ncols == 0 {
        return;
    }
    let Some(last) = v.iter().rposition(|z| z.re != 0.0 || z.im != 0.0) else {
        return;
    };
    let v = &v[..=last];
    let w = &mut work[..ncols];
    let r0_start = row0 * ld + col0;
    let v0 = v[0];
    if v0.re == 1.0 && v0.im == 0.0 {
        w.copy_from_slice(&a[r0_start..r0_start + ncols]);
    } else {
        for (wj, &aj) in w.iter_mut().zip(&a[r0_start..r0_start + ncols]) {
            *wj = Complex64::new(v0.re * aj.re + v0.im * aj.im, v0.re * aj.im - v0.im * aj.re);
        }
    }
    for (t, &vt) in v.iter().enumerate().skip(1) {
        if vt.re == 0.0 && vt.im == 0.0 {
            continue;
        }
        let rs = (row0 + t) * ld + col0;
        for (wj, &aj) in w.iter_mut().zip(&a[rs..rs + ncols]) {
            wj.re += vt.re * aj.re + vt.im * aj.im;
            wj.im += vt.re * aj.im - vt.im * aj.re;
        }
    }
    for (t, &vt) in v.iter().enumerate() {
        let tv = Complex64::new(
            tau.re * vt.re - tau.im * vt.im,
            tau.re * vt.im + tau.im * vt.re,
        );
        if tv.re == 0.0 && tv.im == 0.0 {
            continue;
        }
        let rs = (row0 + t) * ld + col0;
        for (aj, &wj) in a[rs..rs + ncols].iter_mut().zip(w.iter()) {
            aj.re -= tv.re * wj.re - tv.im * wj.im;
            aj.im -= tv.re * wj.im + tv.im * wj.re;
        }
    }
}

/// Column-major LAPACK `zlarf` from the left: `C = (I - tau * v * v^H) C`.
fn apply_complex_reflector_col_major(
    h_col: &mut [Complex64],
    m: usize,
    row0: usize,
    col0: usize,
    ncols: usize,
    v: &[Complex64],
    tau: Complex64,
) {
    if (tau.re == 0.0 && tau.im == 0.0) || ncols == 0 {
        return;
    }
    let Some(last) = v.iter().rposition(|z| z.re != 0.0 || z.im != 0.0) else {
        return;
    };
    let v = &v[..=last];
    let vlen = v.len();
    let Some(lastc) = (0..ncols).rev().find(|&jj| {
        let base = (col0 + jj) * m + row0;
        h_col[base..base + vlen]
            .iter()
            .any(|z| z.re != 0.0 || z.im != 0.0)
    }) else {
        return;
    };
    let lastc = lastc + 1;
    for jj in 0..lastc {
        let base = (col0 + jj) * m + row0;
        let col_slice = &mut h_col[base..base + vlen];
        let mut w = Complex64::new(0.0, 0.0);
        for (&vt, &c) in v.iter().zip(col_slice.iter()) {
            w.re += vt.re * c.re + vt.im * c.im;
            w.im += vt.re * c.im - vt.im * c.re;
        }
        if w.re == 0.0 && w.im == 0.0 {
            continue;
        }
        let tw = Complex64::new(tau.re * w.re - tau.im * w.im, tau.re * w.im + tau.im * w.re);
        for (cell, &vt) in col_slice.iter_mut().zip(v.iter()) {
            cell.re -= vt.re * tw.re - vt.im * tw.im;
            cell.im -= vt.re * tw.im + vt.im * tw.re;
        }
    }
}

impl QrScalar for Complex64 {
    type Elem = MataComplex;
    const ZERO: Self = Complex64::new(0.0, 0.0);
    const ONE: Self = Complex64::new(1.0, 0.0);
    const ELEM_ZERO: MataComplex = MataComplex {
        re: MataReal::ZERO,
        im: MataReal::ZERO,
    };
    const ELEM_MISSING: MataComplex = MataComplex::MISSING;

    #[inline]
    fn is_missing(e: MataComplex) -> bool {
        e.is_missing()
    }
    #[inline]
    fn to_scalar(e: MataComplex) -> Complex64 {
        Complex64::new(e.re.to_stata_double(), e.im.to_stata_double())
    }
    #[inline]
    fn into_elem(self) -> MataComplex {
        MataComplex::new(self.re, self.im)
    }
    #[inline]
    fn abs_val(self) -> f64 {
        lapy2(self.re, self.im)
    }
    #[inline]
    fn conj(self) -> Complex64 {
        Complex64::new(self.re, -self.im)
    }
    fn nrm2(iter: impl Iterator<Item = Complex64>) -> f64 {
        dznrm2(iter)
    }
    fn householder_step_col(
        col: &mut [Complex64],
        v: &mut Vec<Complex64>,
    ) -> MataResult<Complex64> {
        let len = col.len();
        v.clear();
        if v.capacity() < len {
            v.try_reserve(len - v.capacity())
                .map_err(|_| MataError::runtime(3900, "out of memory"))?;
        }
        v.push(Self::ONE);
        let alpha = col[0];
        let xnorm = dznrm2(col[1..].iter().copied());
        if xnorm == 0.0 && alpha.im == 0.0 {
            v.resize(len, Self::ZERO);
            return Ok(Self::ZERO);
        }
        let norm = lapy3(alpha.re, alpha.im, xnorm);
        let beta = if alpha.re < 0.0 { norm } else { -norm };
        let denom = Complex64::new(alpha.re - beta, alpha.im);
        for cell in &mut col[1..] {
            let vi = c_div(*cell, denom);
            *cell = vi;
            v.push(vi);
        }
        col[0] = Complex64::new(beta, 0.0);
        Ok(Complex64::new((beta - alpha.re) / beta, -alpha.im / beta))
    }
    fn apply_left_row_major(
        a: &mut [Complex64],
        ld: usize,
        origin: (usize, usize),
        ncols: usize,
        v: &[Complex64],
        tau: Complex64,
        work: &mut [Complex64],
    ) {
        apply_complex_reflector_row_major(a, ld, origin, ncols, v, tau, work);
    }
    fn apply_left_col_major(
        h_col: &mut [Complex64],
        m: usize,
        row0: usize,
        col0: usize,
        ncols: usize,
        v: &[Complex64],
        tau: Complex64,
    ) {
        apply_complex_reflector_col_major(h_col, m, row0, col0, ncols, v, tau);
    }
    fn wrap(m: ComplexMatrix) -> QrMatrix {
        QrMatrix::Complex(m)
    }
}

fn dense_scalar<T: QrScalar>(a: &Matrix<T::Elem>) -> MataResult<Vec<T>> {
    let mut out = crate::value::alloc_elements(a.rows(), a.cols())?;
    for &v in a.as_slice() {
        out.push(T::to_scalar(v));
    }
    Ok(out)
}

fn from_dense_scalar<T: QrScalar>(
    rows: usize,
    cols: usize,
    data: &[T],
) -> MataResult<Matrix<T::Elem>> {
    let mut out = crate::value::alloc_elements(rows, cols)?;
    for &v in data {
        out.push(v.into_elem());
    }
    Matrix::from_vec(rows, cols, out)
}

fn upper_missing_scalar<T: QrScalar>(rows: usize, cols: usize) -> MataResult<Matrix<T::Elem>> {
    let mut data = crate::value::alloc_elements(rows, cols)?;
    for i in 0..rows {
        for j in 0..cols {
            data.push(if i <= j {
                T::ELEM_MISSING
            } else {
                T::ELEM_ZERO
            });
        }
    }
    Matrix::from_vec(rows, cols, data)
}

fn identity_perm_row(n: usize) -> MataResult<RealMatrix> {
    let mut data = crate::value::alloc_elements(1, n)?;
    for j in 1..=n {
        data.push(MataReal::new(j as f64));
    }
    Matrix::from_vec(1, n, data)
}

fn decode_pin_flags(pin: &QrPinInput<'_>, n: usize, what: &str) -> MataResult<Vec<bool>> {
    match pin {
        QrPinInput::Free => crate::value::alloc_filled(1, n, false),
        QrPinInput::Explicit(p) => {
            let mut flags = crate::value::alloc_elements(1, n)?;
            for v in p.as_slice() {
                match v.value() {
                    Some(0.0) => flags.push(false),
                    Some(1.0) => flags.push(true),
                    _ => {
                        return Err(MataError::runtime(
                            3300,
                            format!("{what}: argument out of range"),
                        ));
                    }
                }
            }
            Ok(flags)
        }
    }
}

fn hqrdr_scalar<T: QrScalar>(h: &Matrix<T::Elem>, rows_out: usize) -> MataResult<Matrix<T::Elem>> {
    let n = h.cols();
    let src = h.as_slice();
    let mut out = crate::value::alloc_elements(rows_out, n)?;
    for i in 0..rows_out {
        for j in 0..n {
            out.push(if i <= j { src[i * n + j] } else { T::ELEM_ZERO });
        }
    }
    Matrix::from_vec(rows_out, n, out)
}

type QrPair<E> = (Matrix<E>, Matrix<E>);
type QrTriple<E> = (Matrix<E>, Matrix<E>, Matrix<E>);
type QrPivotedPair<E> = (Matrix<E>, Matrix<E>, RealMatrix);
type QrPivotedTriple<E> = (Matrix<E>, Matrix<E>, Matrix<E>, RealMatrix);

fn dense_col_major<T: QrScalar>(a: &Matrix<T::Elem>) -> MataResult<Vec<T>> {
    let (m, n) = a.shape();
    let src = a.as_slice();
    let mut out = crate::value::alloc_filled(m, n, T::ZERO)?;
    for row in 0..m {
        let rs = row * n;
        for col in 0..n {
            out[col * m + row] = T::to_scalar(src[rs + col]);
        }
    }
    Ok(out)
}

fn from_col_major<T: QrScalar>(
    rows: usize,
    cols: usize,
    data: &[T],
) -> MataResult<Matrix<T::Elem>> {
    let mut out = crate::value::alloc_elements(rows, cols)?;
    for row in 0..rows {
        for col in 0..cols {
            out.push(data[col * rows + row].into_elem());
        }
    }
    Matrix::from_vec(rows, cols, out)
}

fn swap_col_major<T>(h_col: &mut [T], m: usize, c1: usize, c2: usize) {
    if c1 == c2 || m == 0 {
        return;
    }
    let (lo, hi) = if c1 < c2 { (c1, c2) } else { (c2, c1) };
    let (left, right) = h_col.split_at_mut(hi * m);
    left[lo * m..(lo + 1) * m].swap_with_slice(&mut right[..m]);
}

fn hqrd_scalar<T: QrScalar>(a: &Matrix<T::Elem>) -> MataResult<QrTriple<T::Elem>> {
    let (m, n) = a.shape();
    let k = m.min(n);
    if m == 0 || n == 0 {
        return Ok((
            Matrix::empty(m, n)?,
            Matrix::empty(1, 0)?,
            Matrix::empty(k, n)?,
        ));
    }
    if a.as_slice().iter().any(|&v| T::is_missing(v)) {
        return Ok((
            Matrix::filled(m, n, T::ELEM_MISSING)?,
            Matrix::filled(1, k, T::ELEM_MISSING)?,
            upper_missing_scalar::<T>(k, n)?,
        ));
    }
    // Use column-major storage with `apply_left_col_major` ([`reflect`] on f64) so unpivoted
    // `hqrd()` stays bit-exact with Stata's BLAS kernel on rank-deficient designs while eliminating
    // row-major stride cache misses.
    let mut h = dense_col_major::<T>(a)?;
    let mut taus = crate::value::alloc_filled(1, k, T::ZERO)?;
    let mut v = crate::value::alloc_elements(1, m)?;
    for (i, tau_slot) in taus.iter_mut().enumerate().take(k) {
        let tau = T::householder_step_col(&mut h[i * m + i..(i + 1) * m], &mut v)?;
        *tau_slot = tau;
        if i + 1 < n {
            T::apply_left_col_major(&mut h, m, i, i + 1, n - i - 1, &v, tau.conj());
        }
    }
    let h_mat = from_col_major::<T>(m, n, &h)?;
    let r_mat = hqrdr_scalar::<T>(&h_mat, k)?;
    Ok((h_mat, from_dense_scalar::<T>(1, k, &taus)?, r_mat))
}

fn hqrdp_scalar<T: QrScalar>(
    a: &Matrix<T::Elem>,
    pin: &QrPinInput<'_>,
    what: &str,
) -> MataResult<QrPivotedTriple<T::Elem>> {
    let (m, n) = a.shape();
    let k = m.min(n);
    if m == 0 || n == 0 {
        let p_out = if n == 0 {
            Matrix::empty(1, 0)?
        } else {
            match pin {
                QrPinInput::Free => Matrix::filled(1, n, MataReal::ZERO)?,
                QrPinInput::Explicit(p) => (*p).clone(),
            }
        };
        return Ok((
            Matrix::empty(m, n)?,
            Matrix::empty(1, 0)?,
            Matrix::empty(k, n)?,
            p_out,
        ));
    }
    if a.as_slice().iter().any(|&v| T::is_missing(v)) {
        return Ok((
            Matrix::filled(m, n, T::ELEM_MISSING)?,
            Matrix::filled(1, k, T::ELEM_MISSING)?,
            upper_missing_scalar::<T>(k, n)?,
            identity_perm_row(n)?,
        ));
    }
    let pinned = decode_pin_flags(pin, n, what)?;
    let mut h = dense_col_major::<T>(a)?;
    let mut perm = crate::value::alloc_elements(1, n)?;
    perm.extend(0..n);
    // LAPACK `dgeqp3`/`zgeqp3` pinned-column front-packing: swap each pinned column `j` with `nfxd`.
    let mut nfxd = 0usize;
    for (j, &is_pinned) in pinned.iter().enumerate() {
        if is_pinned {
            if j != nfxd {
                swap_col_major(&mut h, m, j, nfxd);
                perm.swap(j, nfxd);
            }
            nfxd += 1;
        }
    }
    let mut taus = crate::value::alloc_filled(1, k, T::ZERO)?;
    let mut v = crate::value::alloc_elements(1, m)?;
    let pinned_steps = nfxd.min(k);
    for (i, tau_slot) in taus.iter_mut().enumerate().take(pinned_steps) {
        if nfxd == 1 {
            *tau_slot = T::only_pinned_step(&mut h, m, n, &mut v)?;
            break;
        }
        let tau = T::householder_step_col(&mut h[i * m + i..(i + 1) * m], &mut v)?;
        *tau_slot = tau;
        if i + 1 < n {
            T::apply_left_col_major(&mut h, m, i, i + 1, n - i - 1, &v, tau.conj());
        }
    }
    if pinned_steps < k {
        let mut vn1 = crate::value::alloc_filled(1, n, 0.0f64)?;
        for (j, slot) in vn1.iter_mut().enumerate().skip(pinned_steps) {
            *slot = T::nrm2(h[j * m + pinned_steps..(j + 1) * m].iter().copied());
        }
        let mut vn2 = crate::value::alloc_elements(1, n)?;
        vn2.extend_from_slice(&vn1);
        let tol3z = (f64::EPSILON / 2.0).sqrt();
        for i in pinned_steps..k {
            let mut best = i;
            for j in i + 1..n {
                if vn1[j].abs() > vn1[best].abs() {
                    best = j;
                }
            }
            if best != i {
                swap_col_major(&mut h, m, i, best);
                perm.swap(i, best);
                vn1[best] = vn1[i];
                vn2[best] = vn2[i];
            }
            let tau = T::householder_step_col(&mut h[i * m + i..(i + 1) * m], &mut v)?;
            taus[i] = tau;
            if i + 1 < n {
                T::apply_left_col_major(&mut h, m, i, i + 1, n - i - 1, &v, tau.conj());
            }
            for j in i + 1..n {
                if vn1[j] == 0.0 {
                    continue;
                }
                let ratio = h[j * m + i].abs_val() / vn1[j];
                let temp = (1.0 - ratio * ratio).max(0.0);
                let scaled = vn1[j] / vn2[j];
                if temp * (scaled * scaled) <= tol3z {
                    if i + 1 < m {
                        vn1[j] = T::nrm2(h[j * m + i + 1..(j + 1) * m].iter().copied());
                        vn2[j] = vn1[j];
                    } else {
                        vn1[j] = 0.0;
                        vn2[j] = 0.0;
                    }
                } else {
                    vn1[j] *= temp.sqrt();
                }
            }
        }
    }
    let h_mat = from_col_major::<T>(m, n, &h)?;
    let r_mat = hqrdr_scalar::<T>(&h_mat, k)?;
    let mut p_data = crate::value::alloc_elements(1, n)?;
    for &col in &perm {
        p_data.push(MataReal::new((col + 1) as f64));
    }
    Ok((
        h_mat,
        from_dense_scalar::<T>(1, k, &taus)?,
        r_mat,
        Matrix::from_vec(1, n, p_data)?,
    ))
}

#[allow(clippy::too_many_arguments)]
fn apply_packed_q<T: QrScalar>(
    h: &[T],
    m: usize,
    n: usize,
    tau: &[T],
    target: &mut [T],
    cols: usize,
    transpose: bool,
    identity_q: bool,
) -> MataResult<()> {
    let k = m.min(n);
    if k == 0 || cols == 0 {
        return Ok(());
    }
    let mut v = crate::value::alloc_filled(1, m, T::ZERO)?;
    let mut work = crate::value::alloc_filled(1, cols, T::ZERO)?;
    let apply_one = |i: usize, v: &mut [T], work: &mut [T], target: &mut [T], t_val: T| {
        let col0 = if identity_q { i } else { 0 };
        if col0 >= cols {
            return;
        }
        let len = m - i;
        v[0] = T::ONE;
        for idx in 1..len {
            v[idx] = h[(i + idx) * n + i];
        }
        T::apply_left_row_major(target, cols, (i, col0), cols - col0, &v[..len], t_val, work);
    };
    if transpose {
        for (i, &t_val) in tau.iter().enumerate().take(k) {
            apply_one(i, &mut v, &mut work, target, t_val.conj());
        }
    } else {
        for (i, &t_val) in tau.iter().enumerate().take(k).rev() {
            apply_one(i, &mut v, &mut work, target, t_val);
        }
    }
    Ok(())
}

fn hqrdq_scalar<T: QrScalar>(
    h: &Matrix<T::Elem>,
    tau: &Matrix<T::Elem>,
    thin: bool,
) -> MataResult<Matrix<T::Elem>> {
    let (m, n) = h.shape();
    let q_cols = if thin {
        if m < n {
            return Err(MataError::Conformability(format!(
                "hqrdq1(): rows(H) < cols(H) ({m} x {n})"
            )));
        }
        n
    } else {
        m
    };
    crate::value::ensure_allocatable(m, q_cols)?;
    if h.as_slice().iter().any(|&v| T::is_missing(v))
        || tau.as_slice().iter().any(|&v| T::is_missing(v))
    {
        return Matrix::filled(m, q_cols, T::ELEM_MISSING);
    }
    if m == 0 || q_cols == 0 {
        return Matrix::empty(m, q_cols);
    }
    let mut q = crate::value::alloc_filled(m, q_cols, T::ZERO)?;
    for i in 0..q_cols {
        q[i * q_cols + i] = T::ONE;
    }
    if n > 0 {
        apply_packed_q::<T>(
            &dense_scalar::<T>(h)?,
            m,
            n,
            &dense_scalar::<T>(tau)?,
            &mut q,
            q_cols,
            false,
            true,
        )?;
    }
    from_dense_scalar::<T>(m, q_cols, &q)
}

fn hqrdmultq_scalar<T: QrScalar>(
    h: &Matrix<T::Elem>,
    tau: &Matrix<T::Elem>,
    x: &Matrix<T::Elem>,
    transpose: bool,
) -> MataResult<Matrix<T::Elem>> {
    let (m, n) = h.shape();
    let xc = x.cols();
    if x.rows() != m {
        return Err(MataError::Conformability(format!(
            "hqrdmultq(): rows(X) ({}) != rows(H) ({m})",
            x.rows()
        )));
    }
    if h.as_slice().iter().any(|&v| T::is_missing(v))
        || tau.as_slice().iter().any(|&v| T::is_missing(v))
        || x.as_slice().iter().any(|&v| T::is_missing(v))
    {
        return Matrix::filled(m, xc, T::ELEM_MISSING);
    }
    if m == 0 || xc == 0 || n == 0 {
        return Ok(x.clone());
    }
    let mut out = dense_scalar::<T>(x)?;
    apply_packed_q::<T>(
        &dense_scalar::<T>(h)?,
        m,
        n,
        &dense_scalar::<T>(tau)?,
        &mut out,
        xc,
        transpose,
        false,
    )?;
    from_dense_scalar::<T>(m, xc, &out)
}

fn qrd_scalar<T: QrScalar>(a: &Matrix<T::Elem>) -> MataResult<QrPair<T::Elem>> {
    let (m, n) = a.shape();
    crate::value::ensure_allocatable(m, m)?;
    let (h, tau, _) = hqrd_scalar::<T>(a)?;
    if m > 0 && n > 0 && a.as_slice().iter().any(|&v| T::is_missing(v)) {
        return Ok((
            Matrix::filled(m, m, T::ELEM_MISSING)?,
            upper_missing_scalar::<T>(m, n)?,
        ));
    }
    Ok((
        hqrdq_scalar::<T>(&h, &tau, false)?,
        hqrdr_scalar::<T>(&h, m)?,
    ))
}

fn qrdp_scalar<T: QrScalar>(
    a: &Matrix<T::Elem>,
    pin: &QrPinInput<'_>,
) -> MataResult<QrPivotedPair<T::Elem>> {
    let (m, n) = a.shape();
    crate::value::ensure_allocatable(m, m)?;
    let (h, tau, _, p) = hqrdp_scalar::<T>(a, pin, "qrdp()")?;
    if m > 0 && n > 0 && a.as_slice().iter().any(|&v| T::is_missing(v)) {
        return Ok((
            Matrix::filled(m, m, T::ELEM_MISSING)?,
            upper_missing_scalar::<T>(m, n)?,
            p,
        ));
    }
    Ok((
        hqrdq_scalar::<T>(&h, &tau, false)?,
        hqrdr_scalar::<T>(&h, m)?,
        p,
    ))
}

/// Mata `hqrd(A, H, tau, R)` / `_hqrd(H, tau, R)` (real or complex, any shape).
pub fn hqrd(a: QrMatrixRef<'_>) -> MataResult<(QrMatrix, QrMatrix, QrMatrix)> {
    match a {
        QrMatrixRef::Real(m) => {
            let (h, t, r) = hqrd_scalar::<f64>(m)?;
            Ok((f64::wrap(h), f64::wrap(t), f64::wrap(r)))
        }
        QrMatrixRef::Complex(m) => {
            let (h, t, r) = hqrd_scalar::<Complex64>(m)?;
            Ok((Complex64::wrap(h), Complex64::wrap(t), Complex64::wrap(r)))
        }
    }
}

/// Mata `hqrdp(A, H, tau, R, p)` / `_hqrdp(H, tau, R, p)` (real or complex, any shape).
pub fn hqrdp(
    a: QrMatrixRef<'_>,
    pin: &QrPinInput<'_>,
    what: &str,
) -> MataResult<(QrMatrix, QrMatrix, QrMatrix, RealMatrix)> {
    match a {
        QrMatrixRef::Real(m) => {
            let (h, t, r, p) = hqrdp_scalar::<f64>(m, pin, what)?;
            Ok((f64::wrap(h), f64::wrap(t), f64::wrap(r), p))
        }
        QrMatrixRef::Complex(m) => {
            let (h, t, r, p) = hqrdp_scalar::<Complex64>(m, pin, what)?;
            Ok((
                Complex64::wrap(h),
                Complex64::wrap(t),
                Complex64::wrap(r),
                p,
            ))
        }
    }
}

/// Mata `hqrdr(H)` (`m x n`) and `hqrdr1(H)` (`min(m, n) x n`).
pub fn hqrdr(h: QrMatrixRef<'_>, thin: bool) -> MataResult<QrMatrix> {
    match h {
        QrMatrixRef::Real(m) => {
            let r_out = if thin {
                m.rows().min(m.cols())
            } else {
                m.rows()
            };
            Ok(f64::wrap(hqrdr_scalar::<f64>(m, r_out)?))
        }
        QrMatrixRef::Complex(m) => {
            let r_out = if thin {
                m.rows().min(m.cols())
            } else {
                m.rows()
            };
            Ok(Complex64::wrap(hqrdr_scalar::<Complex64>(m, r_out)?))
        }
    }
}

/// Mata `hqrdq(H, tau)` (`thin = false`, `m x m`) and `hqrdq1(H, tau)` / `_hqrdq1` (`thin = true`, `m x n`).
pub fn hqrdq(h: QrMatrixRef<'_>, tau: QrMatrixRef<'_>, thin: bool) -> MataResult<QrMatrix> {
    match (h, tau) {
        (QrMatrixRef::Real(hm), QrMatrixRef::Real(tm)) => {
            Ok(f64::wrap(hqrdq_scalar::<f64>(hm, tm, thin)?))
        }
        (QrMatrixRef::Complex(hm), QrMatrixRef::Complex(tm)) => {
            Ok(Complex64::wrap(hqrdq_scalar::<Complex64>(hm, tm, thin)?))
        }
        _ => Err(MataError::type_mismatch(
            "hqrdq(): H and tau must have the same eltype",
        )),
    }
}

/// Mata `hqrdmultq(H, tau, X, transpose)` (real or complex).
pub fn hqrdmultq(
    h: QrMatrixRef<'_>,
    tau: QrMatrixRef<'_>,
    x: QrMatrixRef<'_>,
    transpose: bool,
) -> MataResult<QrMatrix> {
    match (h, tau, x) {
        (QrMatrixRef::Real(hm), QrMatrixRef::Real(tm), QrMatrixRef::Real(xm)) => {
            Ok(f64::wrap(hqrdmultq_scalar::<f64>(hm, tm, xm, transpose)?))
        }
        (QrMatrixRef::Complex(hm), QrMatrixRef::Complex(tm), QrMatrixRef::Complex(xm)) => Ok(
            Complex64::wrap(hqrdmultq_scalar::<Complex64>(hm, tm, xm, transpose)?),
        ),
        _ => Err(MataError::type_mismatch(
            "hqrdmultq(): H, tau, and X must have the same eltype",
        )),
    }
}

/// Real QR decomposition `(Q, R)` matching Stata 19.5's LAPACK `dlarfg` sign convention.
pub fn qrd(a: &RealMatrix) -> MataResult<(RealMatrix, RealMatrix)> {
    qrd_scalar::<f64>(a)
}

/// Real or complex QR decomposition `(Q, R)` (`m x m` and `m x n`).
pub fn qrd_any(a: QrMatrixRef<'_>) -> MataResult<(QrMatrix, QrMatrix)> {
    match a {
        QrMatrixRef::Real(m) => {
            let (q, r) = qrd_scalar::<f64>(m)?;
            Ok((f64::wrap(q), f64::wrap(r)))
        }
        QrMatrixRef::Complex(m) => {
            let (q, r) = qrd_scalar::<Complex64>(m)?;
            Ok((Complex64::wrap(q), Complex64::wrap(r)))
        }
    }
}

/// Real or complex column-pivoted QR decomposition `(Q, R, p)` (`m x m`, `m x n`, `1 x n`).
pub fn qrdp(
    a: QrMatrixRef<'_>,
    pin: &QrPinInput<'_>,
) -> MataResult<(QrMatrix, QrMatrix, RealMatrix)> {
    match a {
        QrMatrixRef::Real(m) => {
            let (q, r, p) = qrdp_scalar::<f64>(m, pin)?;
            Ok((f64::wrap(q), f64::wrap(r), p))
        }
        QrMatrixRef::Complex(m) => {
            let (q, r, p) = qrdp_scalar::<Complex64>(m, pin)?;
            Ok((Complex64::wrap(q), Complex64::wrap(r), p))
        }
    }
}

// ---------------------------------------------------------------------------------------------
// cross products
// ---------------------------------------------------------------------------------------------

/// Compensated (Neumaier) accumulator for `quad*` functions.
#[derive(Debug, Clone, Copy, Default)]
pub struct QuadSum {
    sum: f64,
    comp: f64,
}

impl QuadSum {
    #[inline]
    pub fn add(&mut self, x: f64) {
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.comp += (self.sum - t) + x;
        } else {
            self.comp += (x - t) + self.sum;
        }
        self.sum = t;
    }

    #[inline]
    #[must_use]
    pub fn value(self) -> f64 {
        self.sum + self.comp
    }
}

/// Compensated likelihood score `sum_i g_i x_i` and information `sum_i h_i x_i x_i'` over a dense
/// row-major design, fed in ascending row blocks. Each cell is `to_bits()`-identical to a
/// [`QuadSum`] fed `g_i * x_ia`, respectively `(h_i * x_ia) * x_ic` for `c <= a`.
#[derive(Debug)]
pub struct QuadScoreInfo {
    p: usize,
    /// `(sum, comp)` rows of `stride` cells: the score first, then information rows `0..p`.
    sum: Vec<f64>,
    comp: Vec<f64>,
}

impl QuadScoreInfo {
    /// Cells per padded design row for `p` regressors: whole 4-lane vectors.
    #[must_use]
    pub fn stride(p: usize) -> usize {
        p.next_multiple_of(4)
    }

    #[must_use]
    pub fn new(p: usize) -> Self {
        let len = (p + 1) * Self::stride(p);
        Self {
            p,
            sum: vec![0.0; len],
            comp: vec![0.0; len],
        }
    }

    /// How many 4-lane vectors a row of the data adds to in the score (first) and in each row of
    /// the information.
    #[must_use]
    pub fn row_costs(&self) -> Vec<usize> {
        let info = (1..=self.p).map(|cells| cells.div_ceil(4));
        std::iter::once(self.p.div_ceil(4)).chain(info).collect()
    }

    /// The cells split into the ranges `rows` of the score (row 0) and the rows of the information
    /// (from 1 on). The ranges cover all of them one after the other. All parts need all rows of
    /// the data; several threads can add to one part each.
    ///
    /// # Panics
    ///
    /// Panics if the ranges go beyond row `p`.
    pub fn parts(&mut self, rows: Vec<std::ops::Range<usize>>) -> Vec<QuadScoreInfoPart<'_>> {
        let stride = Self::stride(self.p);
        let (mut sums, mut comps) = (&mut self.sum[..], &mut self.comp[..]);
        let mut parts = Vec::with_capacity(rows.len());
        for rows in rows {
            let (sum, comp);
            (sum, sums) = sums.split_at_mut(rows.len() * stride);
            (comp, comps) = comps.split_at_mut(rows.len() * stride);
            parts.push(QuadScoreInfoPart {
                first: rows.start,
                stride,
                sum,
                comp,
            });
        }
        parts
    }

    /// The `p`-vector score and the full symmetric row-major `p x p` information matrix.
    #[must_use]
    pub fn finish(self) -> (Vec<f64>, Vec<f64>) {
        let (p, stride) = (self.p, Self::stride(self.p));
        let cell = |row: usize, c: usize| self.sum[row * stride + c] + self.comp[row * stride + c];
        let mut info = vec![0.0; p * p];
        for a in 0..p {
            for c in 0..=a {
                let v = cell(a + 1, c);
                info[a * p + c] = v;
                info[c * p + a] = v;
            }
        }
        ((0..p).map(|a| cell(0, a)).collect(), info)
    }
}

/// Some rows of the cells of [`QuadScoreInfo`].
#[derive(Debug)]
pub struct QuadScoreInfoPart<'a> {
    first: usize,
    stride: usize,
    sum: &'a mut [f64],
    comp: &'a mut [f64],
}

impl QuadScoreInfoPart<'_> {
    /// Add the rows of `x` (`g.len()` rows of [`QuadScoreInfo::stride`] finite cells, zero beyond
    /// column `p`) with score weights `g` and information weights `h`.
    ///
    /// # Panics
    ///
    /// Panics if `x`, `g` and `h` disagree on the number of rows.
    pub fn add_rows(&mut self, x: &[f64], g: &[f64], h: &[f64]) {
        assert!(x.len() == g.len() * self.stride && g.len() == h.len());
        crate::simd_kernels::quad_score_info(x, self.stride, g, h, self.first, self.sum, self.comp);
    }

    /// Same inputs and ordered compensation as [`Self::add_rows`], for dense
    /// likelihood panels that will be reused by multiple workers.
    ///
    /// # Panics
    ///
    /// Panics if the input row counts disagree.
    pub fn add_rows_blocked(&mut self, x: &[f64], g: &[f64], h: &[f64]) {
        assert!(x.len() == g.len() * self.stride && g.len() == h.len());
        crate::simd_kernels::quad_score_info_blocked(
            x,
            self.stride,
            g,
            h,
            self.first,
            self.sum,
            self.comp,
        );
    }
}

/// One side of a cross product: data, optional constant column, optional means to subtract.
#[derive(Debug, Clone, Copy)]
pub struct CrossSide<'a> {
    pub data: &'a RealMatrix,
    pub constant: bool,
    pub mean: Option<&'a RealMatrix>,
}

impl CrossSide<'_> {
    pub(crate) fn checked_width(&self) -> MataResult<usize> {
        self.data
            .cols()
            .checked_add(usize::from(self.constant))
            .ok_or_else(|| MataError::runtime(3900, "cross(): dimension overflow"))
    }

    /// The mean that centers column `j` (`k` is the appended constant). Positions past the end
    /// of the means vector do not center (Stata 19.5 reads them as zero), and extra means are
    /// ignored.
    fn mean_at(&self, j: usize) -> f64 {
        self.mean
            .and_then(|m| m.as_slice().get(j))
            .map_or(0.0, |v| v.to_stata_double())
    }

    fn value(&self, i: usize, j: usize) -> f64 {
        if j == self.data.cols() {
            // The appended constant; a `k + 1`-th mean also centers it.
            return 1.0 - self.mean_at(j);
        }
        let x = self.data.as_slice()[i * self.data.cols() + j].to_stata_double();
        if self.mean.is_some() {
            x - self.mean_at(j)
        } else {
            x
        }
    }

    fn row_missing(&self, i: usize) -> bool {
        self.data
            .row(i)
            .is_some_and(|r| r.iter().any(|v| v.is_missing()))
    }
}

/// Mata `cross()` / `crossdev()` / `quadcross()` / `quadcrossdev()`: `X'diag(w)Z` over the
/// rows where no element of `X`, `Z`, or `w` is missing.
pub fn cross(
    x: CrossSide<'_>,
    w: Option<&RealMatrix>,
    z: CrossSide<'_>,
    quad: bool,
) -> MataResult<RealMatrix> {
    cross_tracked(x, w, z, quad, true).map(|(m, _)| m)
}

/// Counter-tracked [`cross`] returning `(result, used_simd)`. `use_simd = false` forces the
/// scalar path (used by `#[cfg(test)]` reference oracle comparisons).
pub(crate) fn cross_tracked(
    x: CrossSide<'_>,
    w: Option<&RealMatrix>,
    z: CrossSide<'_>,
    quad: bool,
    use_simd: bool,
) -> MataResult<(RealMatrix, bool)> {
    // Black-box Stata 19.5: a `1 x 1` scalar `X` broadcasts across all `rows(Z)` rows
    // (`cross(1, Z)` = column sums of `Z`, `cross(1, w, Z)` = weighted column sums of `Z`);
    // a scalar `Z` with multi-row `X` is still conformability error r(3200).
    let x_broadcast = x.data.is_scalar() && z.data.rows() != 1;
    let n = if x_broadcast {
        z.data.rows()
    } else {
        x.data.rows()
    };
    if !x_broadcast && z.data.rows() != n {
        return Err(MataError::Conformability(format!(
            "cross(): {} and {} rows",
            n,
            z.data.rows()
        )));
    }
    for side in [&x, &z] {
        if let Some(m) = side.mean
            && m.rows() != 1
        {
            return Err(MataError::runtime(
                crate::vm::RC_ROWVECTOR_REQUIRED,
                "crossdev(): means must be a row vector",
            ));
        }
    }
    let (kx, kz) = (x.checked_width()?, z.checked_width()?);
    // Stata 19.5's joint conformability rule (fitted from a 484-case black-box sweep): `x`
    // needs `cols(X)` means, or `cols(X) + 1` with a constant (the last centers it); `z` needs
    // `cols(Z)` means unless `cols(x) == cols(Z) + zc`, in which case any length passes.
    let x_len = x.mean.map(Matrix::len);
    if let Some(lx) = x_len {
        let kx_data = x.data.cols();
        if lx != kx_data && lx != kx {
            return Err(MataError::Conformability(
                "crossdev(): x must have one mean per column of X".into(),
            ));
        }
    }
    if let Some(m) = z.mean {
        let kz_data = z.data.cols();
        if m.len() != kz_data && x_len != Some(kz) {
            return Err(MataError::Conformability(
                "crossdev(): z must have one mean per column of Z".into(),
            ));
        }
    }
    if let Some(w) = w
        && !(w.is_scalar() || w.len() == n)
    {
        return Err(MataError::Conformability(
            "cross(): weight must be n x 1".into(),
        ));
    }
    if kx == 0 || kz == 0 {
        return Ok((Matrix::empty(kx, kz)?, false));
    }
    let weight = |i: usize| -> MataReal {
        match w {
            None => MataReal::ONE,
            Some(w) if w.is_scalar() => w.as_slice()[0],
            Some(w) => w.as_slice()[i],
        }
    };
    if n == 0 {
        return Ok((Matrix::filled(kx, kz, MataReal::ZERO)?, false));
    }
    // Output-vectorized SIMD path for both `cross`/`crossdev` and bit-exact non-reassociating
    // `quadcross`/`quadcrossdev` (handles both missing-free and partial-missing inputs; excludes
    // 1×1 scalar-`X` broadcast and missing means).
    if use_simd
        && !x_broadcast
        && x.data.rows() == n
        && z.data.rows() == n
        && !x.data.is_scalar()
        && !z.data.is_scalar()
        && x.mean.is_none_or(|m| !m.has_missing())
        && z.mean.is_none_or(|m| !m.has_missing())
    {
        return if quad {
            crate::simd_kernels::quad_cross_simd(x, w, z)
        } else {
            crate::simd_kernels::cross_finite_simd(x, w, z)
        };
    }
    let x_row = |i: usize| if x_broadcast { 0 } else { i };
    if quad {
        let mut acc = crate::value::alloc_filled(kx, kz, QuadSum::default())?;
        for i in 0..n {
            let xi = x_row(i);
            let w_raw = weight(i);
            if x.row_missing(xi) || z.row_missing(i) || w_raw.is_missing() {
                continue;
            }
            let wi = w_raw.to_stata_double();
            for a in 0..kx {
                let xa = x.value(xi, a) * wi;
                for b in 0..kz {
                    acc[a * kz + b].add(xa * z.value(i, b));
                }
            }
        }
        let mut builder = crate::value::RealMatrixBuilder::new(kx, kz)?;
        for a in acc {
            builder.push(MataReal::new(a.value()));
        }
        return Ok((builder.finish()?, false));
    }
    let mut out = crate::value::alloc_filled(kx, kz, 0.0f64)?;
    for i in 0..n {
        let xi = x_row(i);
        let w_raw = weight(i);
        if x.row_missing(xi) || z.row_missing(i) || w_raw.is_missing() {
            continue;
        }
        let wi = w_raw.to_stata_double();
        for a in 0..kx {
            let xa = x.value(xi, a) * wi;
            for b in 0..kz {
                out[a * kz + b] += xa * z.value(i, b);
            }
        }
    }
    let mut builder = crate::value::RealMatrixBuilder::new(kx, kz)?;
    for &v in &out {
        builder.push(MataReal::new(v));
    }
    Ok((builder.finish()?, false))
}

/// Column means over complete rows, optionally weighted (`mean()` / `quadmean()`); `.` without data.
pub fn mean(x: &RealMatrix, w: Option<&RealMatrix>) -> MataResult<RealMatrix> {
    mean_with_quad(x, w, true)
}

/// Column means over complete rows, optionally weighted; `quad = false` uses fast IEEE-754
/// double accumulation, `quad = true` uses scalar Neumaier compensated accumulation (`QuadSum`).
/// Always stays strictly scalar; callers opting into output-vectorized SIMD must use
/// [`mean_with_quad_tracked`] and record `used_simd`.
pub fn mean_with_quad(
    x: &RealMatrix,
    w: Option<&RealMatrix>,
    quad: bool,
) -> MataResult<RealMatrix> {
    mean_with_quad_tracked(x, w, quad, false).map(|(m, _)| m)
}

/// Counter-tracked [`mean_with_quad`] returning `(result, used_simd)`. `use_simd = false`
/// keeps `quadmean()` and `#[cfg(test)]` reference checks on the untouched scalar `QuadSum` path.
pub(crate) fn mean_with_quad_tracked(
    x: &RealMatrix,
    w: Option<&RealMatrix>,
    quad: bool,
    use_simd: bool,
) -> MataResult<(RealMatrix, bool)> {
    let (n, k) = x.shape();
    check_weight(w, n)?;
    if k == 0 {
        return Ok((Matrix::empty(1, 0)?, false));
    }
    let xs = x.as_slice();
    // Scalar weight missing -> no complete rows.
    let scalar_w = match w {
        None => Some(1.0),
        Some(wm) if wm.is_scalar() => {
            let wv = wm.as_slice()[0];
            if wv.is_missing() {
                return Ok((Matrix::filled(1, k, MataReal::MISSING)?, false));
            }
            Some(wv.to_stata_double())
        }
        Some(_) => None,
    };
    if use_simd && quad && !x.has_missing() && w.is_none_or(|wm| !wm.has_missing()) {
        return crate::simd_kernels::mean_finite_simd(x, w);
    }
    let ws = w.map(Matrix::as_slice);
    // Fast unweighted double-precision path when `x` has no missing values.
    if !quad && w.is_none() && xs.iter().all(|v| !v.is_missing()) {
        if n == 0 {
            return Ok((Matrix::filled(1, k, MataReal::MISSING)?, false));
        }
        let denom = n as f64;
        if k == 1 {
            let mut sum = 0.0f64;
            for &v in xs {
                sum += v.to_stata_double();
            }
            return Ok((Matrix::scalar(MataReal::new(sum / denom)), false));
        }
        const TILE: usize = 256;
        let mut builder = crate::value::RealMatrixBuilder::new(1, k)?;
        let mut sums = [0.0f64; TILE];
        let mut j0 = 0;
        while j0 < k {
            let len = (k - j0).min(TILE);
            sums[..len].fill(0.0);
            for row in xs.chunks_exact(k) {
                for (s, &v) in sums[..len].iter_mut().zip(&row[j0..j0 + len]) {
                    *s += v.to_stata_double();
                }
            }
            for &s in &sums[..len] {
                builder.push(MataReal::new(s / denom));
            }
            j0 += len;
        }
        return Ok((builder.finish()?, false));
    }
    // Single-column vector fast path: zero heap allocations.
    if k == 1
        && let Some(sw) = scalar_w
    {
        if !quad {
            let mut sum = 0.0f64;
            let mut total = 0.0f64;
            let mut count = 0usize;
            for &v in xs {
                if !v.is_missing() {
                    count += 1;
                    total += sw;
                    sum += sw * v.to_stata_double();
                }
            }
            let res = if count == 0 || total == 0.0 {
                MataReal::MISSING
            } else {
                MataReal::new(sum / total)
            };
            return Ok((Matrix::scalar(res), false));
        }
        let mut sum = QuadSum::default();
        let mut total = QuadSum::default();
        let mut count = 0usize;
        for &v in xs {
            if !v.is_missing() {
                count += 1;
                total.add(sw);
                sum.add(sw * v.to_stata_double());
            }
        }
        let t = total.value();
        let res = if count == 0 || t == 0.0 {
            MataReal::MISSING
        } else {
            MataReal::new(sum.value() / t)
        };
        return Ok((Matrix::scalar(res), false));
    }
    const TILE: usize = 256;
    // When `k > TILE`, compute row completeness and total weight once (using a compact 1-bit/row
    // mask only if `x` has missing values) so every column tile accumulates in L1 stack storage
    // with zero duplicate `O(k)` heap buffers and linear `O(n*k)` scan cost. Check `MissingState`
    // directly without redundant scanning.
    let x_has_missing = match x.missing_state() {
        crate::value::MissingState::None => false,
        crate::value::MissingState::Any => true,
        crate::value::MissingState::Unknown => xs.iter().any(|v| v.is_missing()),
    };
    if !quad {
        if k <= TILE {
            let mut sums = [0.0f64; TILE];
            let mut total = 0.0f64;
            let mut complete = 0usize;
            for i in 0..n {
                let wi = match scalar_w {
                    Some(sw) => sw,
                    None => {
                        let wv = ws.expect("non-scalar weight slice")[i];
                        if wv.is_missing() {
                            continue;
                        }
                        wv.to_stata_double()
                    }
                };
                let row = &xs[i * k..(i + 1) * k];
                if x_has_missing && row.iter().any(|v| v.is_missing()) {
                    continue;
                }
                complete += 1;
                total += wi;
                for (sum, &val) in sums[..k].iter_mut().zip(row) {
                    *sum += wi * val.to_stata_double();
                }
            }
            let mut builder = crate::value::RealMatrixBuilder::new(1, k)?;
            for &s in &sums[..k] {
                builder.push(if complete == 0 || total == 0.0 {
                    MataReal::MISSING
                } else {
                    MataReal::new(s / total)
                });
            }
            return Ok((builder.finish()?, false));
        }
        let mut valid_bits: Vec<u64> = if x_has_missing {
            crate::value::alloc_filled(1, n.div_ceil(64), 0u64)?
        } else {
            Vec::new()
        };
        let mut total = 0.0f64;
        let mut complete = 0usize;
        for i in 0..n {
            let wi = match scalar_w {
                Some(sw) => sw,
                None => {
                    let wv = ws.expect("non-scalar weight slice")[i];
                    if wv.is_missing() {
                        continue;
                    }
                    wv.to_stata_double()
                }
            };
            if x_has_missing {
                let row = &xs[i * k..(i + 1) * k];
                if row.iter().any(|v| v.is_missing()) {
                    continue;
                }
                valid_bits[i / 64] |= 1u64 << (i % 64);
            }
            complete += 1;
            total += wi;
        }
        if complete == 0 || total == 0.0 {
            return Ok((Matrix::filled(1, k, MataReal::MISSING)?, false));
        }
        let mut builder = crate::value::RealMatrixBuilder::new(1, k)?;
        let mut sums = [0.0f64; TILE];
        let mut j0 = 0;
        while j0 < k {
            let len = (k - j0).min(TILE);
            sums[..len].fill(0.0);
            for i in 0..n {
                if x_has_missing && (valid_bits[i / 64] & (1u64 << (i % 64))) == 0 {
                    continue;
                }
                let wi = match scalar_w {
                    Some(sw) => sw,
                    None => {
                        let wv = ws.expect("non-scalar weight slice")[i];
                        if wv.is_missing() {
                            continue;
                        }
                        wv.to_stata_double()
                    }
                };
                let tile = &xs[i * k + j0..i * k + j0 + len];
                for (sum, &val) in sums[..len].iter_mut().zip(tile) {
                    *sum += wi * val.to_stata_double();
                }
            }
            for &s in &sums[..len] {
                builder.push(MataReal::new(s / total));
            }
            j0 += len;
        }
        return Ok((builder.finish()?, false));
    }
    if k <= TILE {
        let mut sums = [QuadSum::default(); TILE];
        let mut total = QuadSum::default();
        let mut complete = 0usize;
        for i in 0..n {
            let wi = match scalar_w {
                Some(sw) => sw,
                None => {
                    let wv = ws.expect("non-scalar weight slice")[i];
                    if wv.is_missing() {
                        continue;
                    }
                    wv.to_stata_double()
                }
            };
            let row = &xs[i * k..(i + 1) * k];
            if x_has_missing && row.iter().any(|v| v.is_missing()) {
                continue;
            }
            complete += 1;
            total.add(wi);
            for (sum, &val) in sums[..k].iter_mut().zip(row) {
                sum.add(wi * val.to_stata_double());
            }
        }
        let t = total.value();
        let mut builder = crate::value::RealMatrixBuilder::new(1, k)?;
        for s in &sums[..k] {
            builder.push(if complete == 0 || t == 0.0 {
                MataReal::MISSING
            } else {
                MataReal::new(s.value() / t)
            });
        }
        return Ok((builder.finish()?, false));
    }
    let mut valid_bits: Vec<u64> = if x_has_missing {
        crate::value::alloc_filled(1, n.div_ceil(64), 0u64)?
    } else {
        Vec::new()
    };
    let mut total = QuadSum::default();
    let mut complete = 0usize;
    for i in 0..n {
        let wi = match scalar_w {
            Some(sw) => sw,
            None => {
                let wv = ws.expect("non-scalar weight slice")[i];
                if wv.is_missing() {
                    continue;
                }
                wv.to_stata_double()
            }
        };
        if x_has_missing {
            let row = &xs[i * k..(i + 1) * k];
            if row.iter().any(|v| v.is_missing()) {
                continue;
            }
            valid_bits[i / 64] |= 1u64 << (i % 64);
        }
        complete += 1;
        total.add(wi);
    }
    let t = total.value();
    if complete == 0 || t == 0.0 {
        return Ok((Matrix::filled(1, k, MataReal::MISSING)?, false));
    }
    let mut builder = crate::value::RealMatrixBuilder::new(1, k)?;
    let mut sums = [QuadSum::default(); TILE];
    let mut j0 = 0;
    while j0 < k {
        let len = (k - j0).min(TILE);
        sums[..len].fill(QuadSum::default());
        for i in 0..n {
            if x_has_missing && (valid_bits[i / 64] & (1u64 << (i % 64))) == 0 {
                continue;
            }
            let wi = match scalar_w {
                Some(sw) => sw,
                None => {
                    let wv = ws.expect("non-scalar weight slice")[i];
                    if wv.is_missing() {
                        continue;
                    }
                    wv.to_stata_double()
                }
            };
            let tile = &xs[i * k + j0..i * k + j0 + len];
            for (sum, &val) in sums[..len].iter_mut().zip(tile) {
                sum.add(wi * val.to_stata_double());
            }
        }
        for s in &sums[..len] {
            builder.push(MataReal::new(s.value() / t));
        }
        j0 += len;
    }
    Ok((builder.finish()?, false))
}

fn weight_at(w: Option<&RealMatrix>, i: usize) -> f64 {
    match w {
        None => 1.0,
        Some(w) if w.is_scalar() => w.as_slice()[0].to_stata_double(),
        Some(w) => w.as_slice()[i].to_stata_double(),
    }
}

/// Check a `mean()`/`variance()` weight: a scalar, or a column vector with one row per
/// observation (any other shape is `r(3203)`, a row-count mismatch `r(3200)`).
fn check_weight(w: Option<&RealMatrix>, n: usize) -> MataResult<()> {
    let Some(w) = w else { return Ok(()) };
    if w.is_scalar() {
        return Ok(());
    }
    if w.cols() != 1 {
        return Err(MataError::runtime(
            crate::vm::RC_COLVECTOR_REQUIRED,
            "weight must be a column vector",
        ));
    }
    if w.rows() != n {
        return Err(MataError::Conformability("weight must be n x 1".into()));
    }
    Ok(())
}

/// Covariance matrix over complete rows (`variance()` / `quadvariance()`), denominator `sum(w) - 1`.
/// Always stays strictly scalar; callers opting into SIMD mean computation must use
/// [`variance_tracked`].
pub fn variance(x: &RealMatrix, w: Option<&RealMatrix>) -> MataResult<RealMatrix> {
    variance_tracked(x, w, false).map(|(v, _)| v)
}

/// Counter-tracked [`variance`] returning `(result, used_simd)`. `use_simd = false` keeps
/// `quadvariance()` / `quadmeanvariance()` / `quadcorrelation()` on the untouched scalar `QuadSum`
/// path per `docs/adr/2026-12-12-mata-numerical-parity-contract.md`.
pub(crate) fn variance_tracked(
    x: &RealMatrix,
    w: Option<&RealMatrix>,
    use_simd: bool,
) -> MataResult<(RealMatrix, bool)> {
    let n = x.rows();
    let k = x.cols();
    check_weight(w, n)?;
    let (m, used_simd) = mean_with_quad_tracked(x, w, true, use_simd)?;
    let mut total = QuadSum::default();
    let mut complete = 0usize;
    let is_complete = |i: usize| {
        let w_missing = w.is_some_and(|wm| {
            let wv = if wm.is_scalar() {
                wm.as_slice()[0]
            } else {
                wm.as_slice()[i]
            };
            wv.is_missing()
        });
        !w_missing
            && !x.as_slice()[i * k..(i + 1) * k]
                .iter()
                .any(|v| v.is_missing())
    };
    for i in (0..n).filter(|&i| is_complete(i)) {
        complete += 1;
        total.add(weight_at(w, i));
    }
    // Stata's denominator is `sum(w) - 1`; only an exactly zero denominator (or no
    // observations / a zero weight total) gives missing. Negative denominators are kept.
    let t = total.value();
    let denom = t - 1.0;
    if k == 0 || complete == 0 || t == 0.0 || denom == 0.0 {
        return Ok((Matrix::filled(k, k, MataReal::MISSING)?, used_simd));
    }
    let mut builder = crate::value::RealMatrixBuilder::new(k, k)?;
    // `quadcrossdev()` makes the same sums. A sum outside the range of Mata's numbers can still
    // give a variance inside it, but is missing there.
    // Below 64 products per call the plain loop is faster.
    if complete * k * k >= 64 && !m.has_missing() {
        let side = CrossSide {
            data: x,
            constant: false,
            mean: Some(&m),
        };
        let (sums, _) = crate::simd_kernels::quad_cross_simd(side, w, side)?;
        if !sums.has_missing() {
            for s in sums.as_slice() {
                builder.push(MataReal::new(s.to_stata_double() / denom));
            }
            return Ok((builder.finish()?, used_simd));
        }
    }
    let mut acc = crate::value::alloc_filled(k, k, QuadSum::default())?;
    for i in (0..n).filter(|&i| is_complete(i)) {
        let wi = weight_at(w, i);
        for a in 0..k {
            let da = x.as_slice()[i * k + a].to_stata_double() - m.as_slice()[a].to_stata_double();
            for b in 0..k {
                let db =
                    x.as_slice()[i * k + b].to_stata_double() - m.as_slice()[b].to_stata_double();
                acc[a * k + b].add(wi * da * db);
            }
        }
    }
    for s in acc {
        builder.push(MataReal::new(s.value() / denom));
    }
    Ok((builder.finish()?, used_simd))
}

/// Correlation matrix over complete rows (`correlation()` / `quadcorrelation()`).
/// Always stays strictly scalar; callers opting into SIMD mean computation must use
/// [`correlation_tracked`].
pub fn correlation(x: &RealMatrix, w: Option<&RealMatrix>) -> MataResult<RealMatrix> {
    correlation_tracked(x, w, false).map(|(r, _)| r)
}

/// Counter-tracked [`correlation`] returning `(result, used_simd)`. `use_simd = false` keeps
/// `quadcorrelation()` on the untouched scalar `QuadSum` path.
pub(crate) fn correlation_tracked(
    x: &RealMatrix,
    w: Option<&RealMatrix>,
    use_simd: bool,
) -> MataResult<(RealMatrix, bool)> {
    let (v, used_simd) = variance_tracked(x, w, use_simd)?;
    let k = v.rows();
    let mut d = crate::value::alloc_elements(1, k)?;
    for i in 0..k {
        d.push(v.as_slice()[i * k + i].to_stata_double());
    }
    let mut data = crate::value::alloc_elements(k, k)?;
    for a in 0..k {
        for b in 0..k {
            let idx = a * k + b;
            data.push(match v.as_slice()[idx].value() {
                // Even without any variance.
                _ if a == b => MataReal::ONE,
                // The variances share one denominator; when it is negative (weights summing
                // to less than 1) Stata still reports the correlation of the deviations.
                Some(cov) => {
                    let sign = if d[a] < 0.0 { -1.0 } else { 1.0 };
                    MataReal::new(sign * cov / (d[a] * d[b]).sqrt())
                }
                _ => MataReal::MISSING,
            });
        }
    }
    Ok((Matrix::from_vec(k, k, data)?, used_simd))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::value::MissingTag;

    fn m(rows: &[&[f64]]) -> RealMatrix {
        RealMatrix::from_rows(
            rows.iter()
                .map(|r| r.iter().map(|&v| MataReal::new(v)).collect())
                .collect(),
        )
        .unwrap()
    }

    fn vals(x: &RealMatrix) -> Vec<f64> {
        x.as_slice()
            .iter()
            .map(|v| v.value().unwrap_or(f64::NAN))
            .collect()
    }

    fn close(a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-12, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn every_element_below_the_diagonal_is_visited_once() {
        for n in 0..40 {
            let mut seen = vec![0; n * n];
            for_each_below_diagonal(n, |i, j| seen[i * n + j] += 1);
            for (at, &count) in seen.iter().enumerate() {
                assert_eq!(count, usize::from(at % n < at / n), "{n}: {at}");
            }
        }
    }

    /// The factor by its definition, one element after the other.
    fn plain_cholesky(a: &[f64], n: usize) -> Option<Vec<f64>> {
        let mut l = vec![0.0; n * n];
        for j in 0..n {
            for i in j..n {
                let mut t = a[i * n + j];
                for p in 0..j {
                    t -= l[i * n + p] * l[j * n + p];
                }
                if i == j {
                    if t.is_nan() || t <= 0.0 || t.is_infinite() {
                        return None;
                    }
                    l[j * n + j] = t.sqrt();
                } else {
                    l[i * n + j] = t / l[j * n + j];
                }
            }
        }
        Some(l)
    }

    #[test]
    fn cholesky_has_the_bits_of_the_plain_loop() {
        let mut state = 7u64;
        let mut draw = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        };
        let bits =
            |l: Option<Vec<f64>>| l.map(|l| l.into_iter().map(f64::to_bits).collect::<Vec<_>>());
        for n in (0..24).chain([31, 32, 33, 64, 65, 100, 131]) {
            // Clearly positive definite, nearly singular, singular, and with a huge spread
            for (rows, ridge, spread) in [
                (n + 5, 0.1, 0),
                (n, 0.0, 0),
                (n / 2, 0.0, 0),
                (n, 1e-9, 200),
            ] {
                let x: Vec<f64> = (0..rows * n).map(|_| draw()).collect();
                let scale: Vec<f64> = (0..n)
                    .map(|_| (f64::from(spread) * draw()).exp2())
                    .collect();
                let mut a = vec![0.0; n * n];
                for i in 0..n {
                    for j in 0..n {
                        let sum: f64 = (0..rows).map(|r| x[r * n + i] * x[r * n + j]).sum();
                        let ridge = if i == j { ridge } else { 0.0 };
                        a[i * n + j] = (sum + ridge) * scale[i] * scale[j];
                        // Only the lower triangle counts
                        if i < j && n % 3 == 0 {
                            a[i * n + j] = 1e300;
                        }
                    }
                }
                let want = bits(plain_cholesky(&a, n));
                assert_eq!(
                    bits(cholesky_factor(a, n)),
                    want,
                    "{n} {rows} {ridge} {spread}"
                );
            }
        }
    }

    /// `variance()` against compensated sums over the complete rows, cell by cell.
    #[test]
    fn variance_matches_compensated_sums_bit_for_bit() {
        let mut state = 99u64;
        let mut draw = |scale: f64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            ((state >> 11) as f64 / (1u64 << 52) as f64 - 1.0) * scale
        };
        for n in [1usize, 2, 3, 9, 130, 300] {
            for k in [1usize, 2, 3, 4, 7, 8, 13] {
                // The last one: sums that are out of range while a variance may be in it.
                for (scale, holes) in [(3.0, 0), (1e9, 7), (1e-160, 0), (2e153, 0)] {
                    let mut cells: Vec<MataReal> =
                        (0..n * k).map(|_| MataReal::new(draw(scale))).collect();
                    for hole in (0..cells.len()).step_by(11).take(holes) {
                        cells[hole] = MataReal::missing(MissingTag::B);
                    }
                    let x = Matrix::from_vec(n, k, cells).unwrap();
                    let vector = Matrix::col_vector(
                        (0..n)
                            .map(|i| {
                                if i == 5 && holes > 0 {
                                    MataReal::MISSING
                                } else {
                                    MataReal::new(draw(2.0) + 1.0)
                                }
                            })
                            .collect(),
                    );
                    let scalar = Matrix::scalar(MataReal::new(0.3));
                    for w in [None, Some(&scalar), Some(&vector)] {
                        let got = variance_tracked(&x, w, true).unwrap().0;
                        let mean = mean_with_quad_tracked(&x, w, true, true).unwrap().0;
                        let mut total = QuadSum::default();
                        let mut sums = vec![QuadSum::default(); k * k];
                        for i in 0..n {
                            let row = &x.as_slice()[i * k..(i + 1) * k];
                            let wi = weight_at(w, i);
                            if row.iter().any(|v| v.is_missing()) || wi.abs() > 1e300 {
                                continue;
                            }
                            total.add(wi);
                            let dev = |a: usize| {
                                row[a].to_stata_double() - mean.as_slice()[a].to_stata_double()
                            };
                            for a in 0..k {
                                for b in 0..k {
                                    sums[a * k + b].add(wi * dev(a) * dev(b));
                                }
                            }
                        }
                        let denom = total.value() - 1.0;
                        for (v, s) in got.as_slice().iter().zip(sums) {
                            let expected = if total.value() == 0.0 || denom == 0.0 {
                                MataReal::MISSING
                            } else {
                                MataReal::new(s.value() / denom)
                            };
                            assert_eq!(
                                v.to_stata_double().to_bits(),
                                expected.to_stata_double().to_bits(),
                                "n={n} k={k} scale={scale}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn faer_round_trip_keeps_shape_and_values_including_empty_shapes() {
        let x = m(&[&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.5]]);
        let f = to_faer(&x).unwrap();
        assert_eq!((f.nrows(), f.ncols()), (2, 3));
        assert_eq!(f[(1, 2)], 6.5);
        assert_eq!(from_faer(f.as_ref()).unwrap(), x);

        for (rows, cols) in [(0, 3), (4, 0), (0, 0)] {
            let empty = RealMatrix::empty(rows, cols).unwrap();
            let f = to_faer(&empty).unwrap();
            assert_eq!((f.nrows(), f.ncols()), (rows, cols));
            assert_eq!(from_faer(f.as_ref()).unwrap().shape(), (rows, cols));
        }
    }

    #[test]
    fn missing_values_stay_out_of_faer_and_non_finite_results_become_missing() {
        let x = RealMatrix::row_vector(vec![MataReal::new(1.0), MataReal::missing(MissingTag::B)]);
        assert!(to_faer(&x).is_none());
        let f = Mat::<f64>::from_fn(1, 2, |_, j| if j == 0 { f64::NAN } else { f64::INFINITY });
        let back = from_faer(f.as_ref()).unwrap();
        assert!(
            back.as_slice()
                .iter()
                .all(|v| v.missing_tag() == Some(MissingTag::Dot))
        );
    }

    #[test]
    fn invsym_pivots_dynamically_and_drops_columns_like_stata() {
        close(
            &vals(&invsym(&m(&[&[2.0, 1.0], &[1.0, 2.0]]), None).unwrap()),
            &[2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0],
        );
        // (2, 1 \ 1, -3): column 2's pivot turns negative and is dropped.
        close(
            &vals(&invsym(&m(&[&[2.0, 1.0], &[1.0, -3.0]]), None).unwrap()),
            &[0.5, 0.0, 0.0, 0.0],
        );
        let near = |d: f64| diag0cnt(&invsym(&m(&[&[1.0, 1.0], &[1.0, 1.0 + d]]), None).unwrap());
        assert_eq!(near(7e-10).unwrap(), 1);
        assert_eq!(near(1e-9).unwrap(), 0);
        let small = |d: f64| diag0cnt(&invsym(&m(&[&[1.0, 0.0], &[0.0, d]]), None).unwrap());
        assert_eq!(small(1e-17).unwrap(), 0);
        assert_eq!(small(5e-20).unwrap(), 1);
        // A singular 3x3: the largest diagonal goes first, so column 1 is the one dropped.
        let s = invsym(
            &m(&[&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0], &[3.0, 6.0, 10.0]]),
            None,
        )
        .unwrap();
        assert_eq!(s.as_slice()[0].value(), Some(0.0));
        assert_eq!(diag0cnt(&s).unwrap(), 1);
    }

    #[test]
    fn factorizations_and_solvers() {
        let a = m(&[&[4.0, 2.0], &[2.0, 3.0]]);
        let inv = [0.375, -0.25, -0.25, 0.5];
        close(&vals(&luinv(&a, None).unwrap()), &inv);
        close(&vals(&cholinv(&a, None).unwrap()), &inv);
        close(&vals(&qrinv(&a, None).unwrap().0), &inv);
        close(&vals(&invsym(&a, None).unwrap()), &inv);
        let b = m(&[&[1.0], &[2.0]]);
        close(&vals(&lusolve(&a, &b, None).unwrap()), &[-0.125, 0.75]);
        close(&vals(&cholsolve(&a, &b, None).unwrap()), &[-0.125, 0.75]);
        close(&vals(&qrsolve(&a, &b, None).unwrap().0), &[-0.125, 0.75]);
        close(&vals(&svsolve(&a, &b, None).unwrap().0), &[-0.125, 0.75]);
        assert!((det(&a).unwrap().value().unwrap() - 8.0).abs() < 1e-12);
        let sing = m(&[&[1.0, 2.0], &[2.0, 4.0]]);
        assert!(
            luinv(&sing, None)
                .unwrap()
                .as_slice()
                .iter()
                .all(|v| v.is_missing())
        );
        assert_eq!(rank(&sing, None).unwrap(), Some(1));
        let ch = cholesky(&m(&[&[1.0, 2.0], &[2.0, 1.0]])).unwrap();
        assert!(ch.as_slice()[0].is_missing() && ch.as_slice()[1].value() == Some(0.0));
        let (vecs, evals) = symeigen(&a).unwrap().unwrap();
        assert!(evals.as_slice()[0].value().unwrap() > evals.as_slice()[1].value().unwrap());
        assert_eq!(vecs.shape(), (2, 2));
    }

    /// Diagonal mask of `invsym(cross(X, X))` (1 = kept).
    fn invsym_mask(x: &RealMatrix) -> Vec<u8> {
        let side = CrossSide {
            data: x,
            constant: false,
            mean: None,
        };
        let xx = cross(side, None, side, false).unwrap();
        let s = invsym(&xx, None).unwrap();
        let n = s.rows();
        (0..n)
            .map(|k| u8::from(s.as_slice()[k * n + k].value() != Some(0.0)))
            .collect()
    }

    #[test]
    fn invsym_omits_the_same_collinear_column_as_stata() {
        // P1 #1 (live Stata masks).
        let x = m(&[
            &[-3.0, -4.0, -4.0, 3.0],
            &[3.0, -1.0, 5.0, 3.0],
            &[4.0, -4.0, 5.0, 5.0],
        ]);
        assert_eq!(invsym_mask(&x), [1, 1, 1, 0]);
        let t = m(&[
            &[1.0, 2.0, 1.0, 3.0],
            &[2.0, 1.0, 0.0, 3.0],
            &[3.0, 5.0, 2.0, 8.0],
            &[1.0, 1.0, 1.0, 2.0],
        ]);
        assert_eq!(invsym_mask(&t), [0, 1, 1, 1]);
        // The kept block is the exact inverse of the kept submatrix.
        let s = invsym(
            &m(&[&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0], &[3.0, 6.0, 10.0]]),
            None,
        )
        .unwrap();
        close(&vals(&s), &[0.0, 0.0, 0.0, 0.0, 2.5, -1.5, 0.0, -1.5, 1.0]);
        // A failing best pivot is dropped and the search continues.
        let s = invsym(
            &m(&[&[1e6, 1e6, 0.0], &[1e6, 1e6 + 5e-4, 0.0], &[0.0, 0.0, 1e-4]]),
            None,
        )
        .unwrap();
        let kept: Vec<bool> = (0..3)
            .map(|k| s.as_slice()[k * 3 + k].value() != Some(0.0))
            .collect();
        assert_eq!(kept, [false, true, true]);
    }

    #[test]
    fn pivoted_qr_zeros_dependent_columns_and_reports_rank() {
        // P1 #2 (live Stata values).
        let a = m(&[&[1.0, 2.0], &[2.0, 4.0]]);
        let (x, r) = qrsolve(&a, &m(&[&[2.0], &[4.0]]), None).unwrap();
        close(&vals(&x), &[0.0, 1.0]);
        assert_eq!(r, Some(1));
        let (inv, r) = qrinv(&a, None).unwrap();
        close(&vals(&inv), &[0.0, 0.0, 0.1, 0.2]);
        assert_eq!(r, Some(1));
        let (x, _) = qrsolve(
            &m(&[
                &[1.0, 2.0, 3.0],
                &[2.0, 4.0, 6.0],
                &[1.0, 0.0, 1.0],
                &[0.0, 1.0, 1.0],
            ]),
            &m(&[&[1.0], &[2.0], &[3.0], &[4.0]]),
            None,
        )
        .unwrap();
        close(&vals(&x), &[12.0 / 13.0, 0.0, 2.0 / 13.0]);
        let (x, r) = qrsolve(
            &m(&[
                &[1.0, 1.0, 2.0],
                &[1.0, 2.0, 3.0],
                &[1.0, 3.0, 4.0],
                &[1.0, 4.0, 5.0],
            ]),
            &m(&[&[1.0], &[3.0], &[2.0], &[5.0]]),
            None,
        )
        .unwrap();
        close(&vals(&x), &[0.0, 1.1, 0.0]);
        assert_eq!(r, Some(2));
        let (x, r) = qrsolve(
            &m(&[&[1.0, 0.0], &[0.0, 0.1]]),
            &m(&[&[2.0], &[3.0]]),
            Some(-0.5),
        )
        .unwrap();
        close(&vals(&x), &[2.0, 0.0]);
        assert_eq!(r, Some(1));
        let zero = m(&[&[0.0, 0.0], &[0.0, 0.0]]);
        let (x, r) = qrsolve(&zero, &m(&[&[1.0], &[1.0]]), None).unwrap();
        close(&vals(&x), &[0.0, 0.0]);
        assert_eq!(r, Some(0));
        let empty = RealMatrix::empty(0, 0).unwrap();
        assert_eq!(qrinv(&empty, None).unwrap().1, Some(0));
        let wide = m(&[&[1.0, 2.0]]);
        assert_eq!(qrinv(&wide, None).unwrap_err().stata_rc(), 3200);
        // qrd: Q is m x m and R is m x n.
        let (q, r) = qrd(&m(&[&[1.0, 2.0], &[3.0, 4.0], &[5.0, 6.0]])).unwrap();
        assert_eq!((q.shape(), r.shape()), ((3, 3), (3, 2)));
        assert_eq!(r.as_slice()[4].value(), Some(0.0));
    }

    #[test]
    fn signed_tolerances_follow_stata() {
        // tol > 0 scales the default, tol < 0 is absolute, 0 is none.
        assert_eq!(effective_tol(2.0, None), 2.0);
        assert_eq!(effective_tol(2.0, Some(3.0)), 6.0);
        assert_eq!(effective_tol(2.0, Some(-0.5)), 0.5);
        assert_eq!(effective_tol(2.0, Some(0.0)), 0.0);
        let a = m(&[&[10.0, 0.0], &[0.0, 0.1]]);
        assert_eq!(rank(&a, Some(1.0)).unwrap(), Some(2));
        assert_eq!(rank(&a, Some(-1.0)).unwrap(), Some(1));
        let d = m(&[&[1.0, 0.0], &[0.0, 0.1]]);
        let b = m(&[&[2.0], &[3.0]]);
        for x in [
            lusolve(&d, &b, Some(-0.5)).unwrap(),
            cholsolve(&d, &b, Some(-0.5)).unwrap(),
            luinv(&d, Some(-0.5)).unwrap(),
            cholinv(&d, Some(-0.5)).unwrap(),
        ] {
            assert!(x.as_slice().iter().all(|v| v.is_missing()));
        }
        close(&vals(&lusolve(&d, &b, Some(-0.05)).unwrap()), &[2.0, 30.0]);
        assert_eq!(pinv(&d, Some(-0.5)).unwrap().1, Some(1));
        assert_eq!(svsolve(&d, &b, Some(-0.5)).unwrap().1, Some(1));
    }

    #[test]
    fn decompositions_of_missing_input_have_stata_shapes() {
        // P1 #4.
        let a = m(&[&[1.0, 2.0], &[f64::NAN, 3.0], &[4.0, 5.0]]);
        let (l, u, p) = lud(&a).unwrap();
        assert_eq!((l.shape(), u.shape(), p.shape()), ((3, 2), (2, 2), (3, 1)));
        assert_eq!(l.as_slice()[0].value(), Some(1.0));
        assert_eq!(l.as_slice()[1].value(), Some(0.0));
        assert!(l.as_slice()[2].is_missing());
        assert!(u.as_slice()[1].is_missing() && u.as_slice()[2].value() == Some(0.0));
        close(&vals(&p), &[1.0, 2.0, 3.0]);
        let (q, r) = qrd(&a).unwrap();
        assert!(q.shape() == (3, 3) && q.as_slice().iter().all(|v| v.is_missing()));
        assert_eq!(r.shape(), (3, 2));
        assert!(r.as_slice()[1].is_missing() && r.as_slice()[2].value() == Some(0.0));
    }

    #[test]
    fn crossdev_accepts_a_mean_for_the_constant() {
        // P1 #5.
        let x = m(&[&[1.0], &[2.0]]);
        let z = m(&[&[3.0], &[4.0]]);
        let mean = m(&[&[0.0, 1.0]]);
        let xs = CrossSide {
            data: &x,
            constant: true,
            mean: Some(&mean),
        };
        let zs = CrossSide {
            data: &z,
            constant: true,
            mean: Some(&mean),
        };
        close(
            &vals(&cross(xs, None, zs, false).unwrap()),
            &[11.0, 0.0, 0.0, 0.0],
        );
        let no_const = CrossSide {
            data: &x,
            constant: false,
            mean: Some(&mean),
        };
        assert_eq!(
            cross(no_const, None, no_const, false)
                .unwrap_err()
                .stata_rc(),
            3200
        );
        let col = m(&[&[0.0], &[1.0]]);
        let bad = CrossSide {
            data: &x,
            constant: true,
            mean: Some(&col),
        };
        assert_eq!(cross(bad, None, bad, false).unwrap_err().stata_rc(), 3202);
    }

    #[test]
    fn weighted_statistics_check_shape_and_keep_negative_denominators() {
        // P1 #6.
        let x = m(&[&[1.0], &[3.0]]);
        let quarter = m(&[&[0.25], &[0.25]]);
        close(&vals(&variance(&x, Some(&quarter)).unwrap()), &[-1.0]);
        let w = m(&[&[0.3], &[0.2]]);
        close(&vals(&variance(&x, Some(&w)).unwrap()), &[-0.96]);
        let half = m(&[&[0.5], &[0.5]]);
        assert!(variance(&x, Some(&half)).unwrap().as_slice()[0].is_missing());
        let x4 = m(&[&[1.0], &[4.0]]);
        let row = m(&[&[1.0, 3.0]]);
        assert_eq!(mean(&x4, Some(&row)).unwrap_err().stata_rc(), 3203);
        let long = m(&[&[1.0], &[2.0], &[3.0]]);
        assert_eq!(mean(&x4, Some(&long)).unwrap_err().stata_rc(), 3200);
        let zero_total = m(&[&[1.0], &[-1.0]]);
        assert!(mean(&x4, Some(&zero_total)).unwrap().as_slice()[0].is_missing());
    }

    #[test]
    fn cross_skips_missing_rows_and_appends_constants() {
        let x = m(&[&[1.0, 2.0], &[3.0, 4.0], &[5.0, 6.0]]);
        let side = |c| CrossSide {
            data: &x,
            constant: c,
            mean: None,
        };
        close(
            &vals(&cross(side(true), None, side(true), false).unwrap()),
            &[35.0, 44.0, 9.0, 44.0, 56.0, 12.0, 9.0, 12.0, 3.0],
        );
        let mut y = x.clone();
        y.set(1, 0, MataReal::MISSING).unwrap();
        let ys = CrossSide {
            data: &y,
            constant: false,
            mean: None,
        };
        close(
            &vals(&cross(ys, None, ys, false).unwrap()),
            &[26.0, 32.0, 32.0, 40.0],
        );
        let mut q = QuadSum::default();
        for v in [1e16, 1.0, -1e16] {
            q.add(v);
        }
        assert_eq!(q.value(), 1.0);
    }
}
