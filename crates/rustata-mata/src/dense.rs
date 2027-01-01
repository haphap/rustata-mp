//! `faer`'s products and decompositions of real matrices, for the estimators of the kernel.
//!
//! `faer` is generic, so a crate that calls it compiles the numeric loops again, with its own
//! settings. The browser build compiles most crates for size, and there these loops take three to
//! nine times as long as in this crate, which it compiles for speed. The functions below are not
//! generic: their loops exist only here. The numbers are those of a direct call.

use faer::linalg::matmul::matmul;
use faer::linalg::matmul::triangular::{BlockStructure, matmul as triangular_matmul};
use faer::linalg::solvers::{EvdError, SelfAdjointEigen, Solve, SolveLstsq, Svd, SvdError};
use faer::{Accum, Mat, MatMut, MatRef, Par, Side};

/// `to = a b`
#[inline(never)]
pub fn set_product(to: MatMut<'_, f64>, a: MatRef<'_, f64>, b: MatRef<'_, f64>) {
    matmul(to, Accum::Replace, a, b, 1.0, Par::Seq);
}

/// `sums += rows' rows` on the upper triangle.
pub fn add_cross_products(sums: MatMut<'_, f64>, rows: MatRef<'_, f64>) {
    add_upper_products(sums, rows, rows);
}

/// `sums += left' right` on the upper triangle.
#[inline(never)]
pub fn add_upper_products(sums: MatMut<'_, f64>, left: MatRef<'_, f64>, right: MatRef<'_, f64>) {
    triangular_matmul(
        sums,
        BlockStructure::TriangularUpper,
        Accum::Add,
        left.transpose(),
        BlockStructure::Rectangular,
        right,
        BlockStructure::Rectangular,
        1.0,
        Par::Seq,
    );
}

/// The upper triangular factor of `a = Q R`, without its rows of zeros.
#[inline(never)]
#[must_use]
pub fn qr_factor(a: MatRef<'_, f64>) -> Mat<f64> {
    a.qr().thin_R().to_owned()
}

/// The `b` with the least squares `y - a b`, and [`qr_factor`] of `a`.
#[inline(never)]
#[must_use]
pub fn least_squares(a: MatRef<'_, f64>, y: MatRef<'_, f64>) -> (Mat<f64>, Mat<f64>) {
    let qr = a.qr();
    (qr.solve_lstsq(y), qr.thin_R().to_owned())
}

/// The inverse of `r' r` for a square `r`.
#[inline(never)]
#[must_use]
pub fn inverse_of_cross_product(r: MatRef<'_, f64>) -> Mat<f64> {
    let identity = Mat::<f64>::identity(r.nrows(), r.nrows());
    let inverse = r.full_piv_lu().solve(&identity);
    &inverse * inverse.transpose()
}

/// The solution of `a x = b` by elimination with full pivoting.
#[inline(never)]
#[must_use]
pub fn solve(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    a.full_piv_lu().solve(b)
}

/// The solution of `a x = b` for a positive definite `a`, of which the lower triangle is read. None
/// if `a` is not positive definite.
#[inline(never)]
#[must_use]
pub fn solve_positive_definite(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Option<Mat<f64>> {
    Some(a.llt(Side::Lower).ok()?.solve(b))
}

/// The singular values, the largest first.
#[inline(never)]
pub fn singular_values(a: MatRef<'_, f64>) -> Result<Vec<f64>, SvdError> {
    a.singular_values()
}

/// The singular value decomposition.
#[inline(never)]
pub fn svd(a: MatRef<'_, f64>) -> Result<Svd<f64>, SvdError> {
    a.svd()
}

/// Eigenvalues and eigenvectors of the symmetric matrix with the lower triangle of `a`.
#[inline(never)]
pub fn symmetric_eigen(a: MatRef<'_, f64>) -> Result<SelfAdjointEigen<f64>, EvdError> {
    a.self_adjoint_eigen(Side::Lower)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_numbers_are_those_of_a_direct_call() {
        for (rows, cols) in [(1, 1), (5, 3), (40, 7), (90, 33)] {
            let cell = |i: usize, j: usize| ((i * 7 + j * 13) % 11) as f64 / 3.0 - 1.4;
            let a = Mat::from_fn(rows, cols, |i, j| cell(i, j) + f64::from(u8::from(i == j)));
            let y = Mat::from_fn(rows, 1, |i, _| cell(i, 5));
            let (b, r) = least_squares(a.as_ref(), y.as_ref());
            assert_eq!(b, a.qr().solve_lstsq(&y));
            assert_eq!(r, qr_factor(a.as_ref()));
            assert_eq!(r, a.qr().thin_R());

            let inverse = r.full_piv_lu().solve(Mat::<f64>::identity(cols, cols));
            let expected = &inverse * inverse.transpose();
            assert_eq!(inverse_of_cross_product(r.as_ref()), expected);
            let rhs = Mat::from_fn(cols, 1, |i, _| cell(i, 2));
            assert_eq!(solve(r.as_ref(), rhs.as_ref()), r.full_piv_lu().solve(&rhs));

            let v = r.transpose() * &r;
            let solution = solve_positive_definite(v.as_ref(), rhs.as_ref());
            assert_eq!(solution, Some(v.llt(Side::Lower).unwrap().solve(&rhs)));
            let refused = solve_positive_definite((-&v).as_ref(), rhs.as_ref());
            assert_eq!(refused, None);

            let mut product = Mat::zeros(rows, cols);
            set_product(product.as_mut(), a.as_ref(), r.as_ref());
            assert_eq!(product, &a * &r);
            let mut sums = Mat::zeros(cols, cols);
            add_cross_products(sums.as_mut(), a.as_ref());
            let full = a.transpose() * &a;
            for (i, j) in (0..cols).flat_map(|j| (0..=j).map(move |i| (i, j))) {
                assert!((sums[(i, j)] - full[(i, j)]).abs() <= 1e-12 * full[(j, j)]);
            }
        }
    }
}
