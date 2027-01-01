//! Eigenvalues by rotations of two rows and columns at a time.

use crate::wide::wide;

/// Sweeps over all cells before the search ends in any case. A matrix with finite cells needs 5 to
/// 20 of them.
const MOST_SWEEPS: usize = 60;

/// Cyclic Jacobi eigendecomposition of the symmetric `n x n` row-major matrix `a`: returns
/// `(eigenvalues, eigenvectors)` with the eigenvectors as the columns of a row-major matrix.
///
/// A cell counts as zero once it is far below the geometric mean of its two diagonal cells. So the
/// small values of a matrix with rows of very different sizes come out with all their digits, which
/// a way over a tridiagonal matrix does not give. (Stata loses some of them.)
#[must_use]
pub fn jacobi_symmetric(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut m = a.to_vec();
    // Row `k` is eigenvector `k` until the end, so that a rotation works on rows.
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..MOST_SWEEPS {
        let mut turned = false;
        for p in 0..n {
            turned |= wide(
                #[inline(always)]
                || turn_row_with_the_later_ones(&mut m, &mut v, n, p),
            );
        }
        if !turned {
            break;
        }
        // The rotations have kept what is left of the diagonal.
        for (i, j) in (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))) {
            m[i * n + j] = m[j * n + i];
        }
    }
    let values: Vec<f64> = (0..n).map(|i| m[i * n + i]).collect();
    let vectors = (0..n * n).map(|k| v[k % n * n + k / n]).collect();
    (values, vectors)
}

/// The rotations that make the cells `(p, q)` zero for every `q > p`, one after the other. Returns
/// whether there was any.
///
/// Such a rotation changes rows `p` and `q`, and columns `p` and `q` in the same way. Only the rows
/// are computed: the next row `q` gets the cells that the rotations before have changed in it from
/// the rows where they were computed.
#[inline(always)]
fn turn_row_with_the_later_ones(m: &mut [f64], v: &mut [f64], n: usize, p: usize) -> bool {
    let mut turned = false;
    for q in p + 1..n {
        let (upper, lower) = m.split_at_mut(q * n);
        let row_q = &mut lower[..n];
        for (cell, row) in row_q[p + 1..q]
            .iter_mut()
            .zip(upper[(p + 1) * n..].chunks_exact(n))
        {
            *cell = row[q];
        }
        let row_p = &mut upper[p * n..][..n];
        let (pp, pq, qq) = (row_p[p], row_p[q], row_q[q]);
        let small = f64::EPSILON / 2.0 * pp.abs().sqrt() * qq.abs().sqrt();
        if pq == 0.0 || pq.abs() <= small {
            (row_p[q], row_q[p]) = (0.0, 0.0);
            continue;
        }
        turned = true;
        let theta = (qq - pp) / (2.0 * pq);
        // The square may be too large for a number; the root is `theta` itself long before.
        let root = if theta.abs() < 1e150 {
            (theta * theta + 1.0).sqrt()
        } else {
            theta.abs()
        };
        let t = 1.0 / (theta.abs() + root);
        let t = if theta < 0.0 { -t } else { t };
        let c = 1.0 / (t * t + 1.0).sqrt();
        let s = t * c;
        rotate(row_p, row_q, c, s);
        (row_p[p], row_q[q]) = (pp - t * pq, qq + t * pq);
        (row_p[q], row_q[p]) = (0.0, 0.0);
        let (upper, lower) = v.split_at_mut(q * n);
        rotate(&mut upper[p * n..][..n], &mut lower[..n], c, s);
    }
    // What the rotations of the later rows changed in the ones before them, and in column `p`.
    for q in p + 1..n {
        let (upper, lower) = m.split_at_mut((q + 1) * n);
        let row_q = &mut upper[q * n..];
        for (cell, row) in row_q[q + 1..].iter_mut().zip(lower.chunks_exact(n)) {
            *cell = row[q];
        }
    }
    for q in p + 1..n {
        m[q * n + p] = m[p * n + q];
    }
    turned
}

/// `x` and `y` become `c x - s y` and `s x + c y`.
#[inline(always)]
fn rotate(x: &mut [f64], y: &mut [f64], c: f64, s: f64) {
    for (x, y) in x.iter_mut().zip(y) {
        (*x, *y) = (c * *x - s * *y, s * *x + c * *y);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_and_vectors_belong_to_the_matrix() {
        let n = 6;
        let cell = |i: usize, j: usize| ((i.min(j) * 5 + i.max(j) * 3) % 7) as f64 - 2.0;
        let a: Vec<f64> = (0..n * n).map(|k| cell(k / n, k % n)).collect();
        let (values, vectors) = jacobi_symmetric(&a, n);
        for (i, j) in (0..n * n).map(|k| (k / n, k % n)) {
            let product: f64 = (0..n).map(|k| a[i * n + k] * vectors[k * n + j]).sum();
            assert!((product - values[j] * vectors[i * n + j]).abs() < 1e-12);
        }
    }

    /// The same rotations, with every cell of the whole matrix.
    fn every_cell(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
        let (mut m, mut v) = (a.to_vec(), vec![0.0; n * n]);
        (0..n).for_each(|i| v[i * n + i] = 1.0);
        for _ in 0..MOST_SWEEPS {
            let mut turned = false;
            for (p, q) in (0..n).flat_map(|p| (p + 1..n).map(move |q| (p, q))) {
                let (pp, pq, qq) = (m[p * n + p], m[p * n + q], m[q * n + q]);
                let small = f64::EPSILON / 2.0 * pp.abs().sqrt() * qq.abs().sqrt();
                let is_zero = pq == 0.0 || pq.abs() <= small;
                if !is_zero {
                    turned = true;
                    let theta = (qq - pp) / (2.0 * pq);
                    let t = 1.0 / (theta.abs() + (theta * theta + 1.0).sqrt());
                    let t = if theta < 0.0 { -t } else { t };
                    let c = 1.0 / (t * t + 1.0).sqrt();
                    let s = t * c;
                    let turn = |table: &mut [f64], i: usize, j: usize| {
                        let (x, y) = (table[i], table[j]);
                        (table[i], table[j]) = (c * x - s * y, s * x + c * y);
                    };
                    for k in (0..n).filter(|&k| k != p && k != q) {
                        turn(&mut m, k * n + p, k * n + q);
                        turn(&mut m, p * n + k, q * n + k);
                    }
                    (0..n).for_each(|k| turn(&mut v, k * n + p, k * n + q));
                    (m[p * n + p], m[q * n + q]) = (pp - t * pq, qq + t * pq);
                }
                (m[p * n + q], m[q * n + p]) = (0.0, 0.0);
            }
            if !turned {
                break;
            }
        }
        ((0..n).map(|i| m[i * n + i]).collect(), v)
    }

    /// Matrices of many kinds and sizes, with their names.
    fn matrices() -> Vec<(String, usize, Vec<f64>)> {
        let mut state = 12345_u64;
        let mut number = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        };
        let mut all = Vec::new();
        for (n, kind) in (0..14)
            .chain([33, 40])
            .flat_map(|n| (0..9).map(move |k| (n, k)))
        {
            let columns: Vec<f64> = (0..n * n).map(|_| number()).collect();
            let mut a = vec![0.0; n * n];
            for (i, j) in (0..n).flat_map(|i| (i..n).map(move |j| (i, j))) {
                let products = |of: usize| -> f64 {
                    (0..of)
                        .map(|k| columns[k * n + i] * columns[k * n + j])
                        .sum()
                };
                let x = match kind {
                    0 => number(),
                    1 => (number() * 6.0).round(),
                    2 => 1.0 + 5.0 * f64::from(u8::from(i == j)),
                    3 => number() * f64::from(u8::from(i == j)),
                    4 => products(n) * 10_f64.powi(-((i + j) as i32)),
                    5 => 1.0,
                    6 => products(n.div_ceil(3)),
                    7 => products(n) * 1e200,
                    _ => products(n) * 1e-200,
                };
                (a[i * n + j], a[j * n + i]) = (x, x);
            }
            all.push((format!("n = {n}, kind {kind}"), n, a));
        }
        all
    }

    #[test]
    fn rows_alone_give_the_bits_of_rows_and_columns() {
        // A zero may have another sign, which nobody can see in Stata.
        let bits = |x: Vec<f64>| -> Vec<u64> { x.iter().map(|x| (x + 0.0).to_bits()).collect() };
        for (name, n, a) in matrices() {
            let (values, vectors) = jacobi_symmetric(&a, n);
            let (plain_values, plain_vectors) = every_cell(&a, n);
            assert_eq!(bits(values), bits(plain_values), "values, {name}");
            assert_eq!(bits(vectors), bits(plain_vectors), "vectors, {name}");
        }
    }

    #[test]
    fn values_and_vectors_of_every_kind_are_exact() {
        for (name, n, a) in matrices() {
            let (values, vectors) = jacobi_symmetric(&a, n);
            let size = values.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
            // Every rotation rounds the length of two vectors.
            let limit = 1e-15 * n.max(10) as f64;
            for (i, j) in (0..n * n).map(|k| (k / n, k % n)) {
                let product: f64 = (0..n).map(|k| a[i * n + k] * vectors[k * n + j]).sum();
                let wrong = (product - values[j] * vectors[i * n + j]).abs();
                assert!(wrong <= limit * size, "{name}: {wrong} of {size}");
                let cross: f64 = (0..n)
                    .map(|k| vectors[k * n + i] * vectors[k * n + j])
                    .sum();
                let right = f64::from(u8::from(i == j));
                assert!((cross - right).abs() < limit, "{name}: {cross}");
            }
        }
    }

    /// The small values of rows of very different sizes do not drown in the large ones.
    #[test]
    fn small_values_keep_their_digits() {
        let n = 12;
        let cell = |i: usize, j: usize| {
            let same = if i == j { 2.0 } else { 0.0 };
            let size = 2_f64.powi(-6 * (i + j) as i32);
            (same + 1.0 / (1 + i.max(j)) as f64) * size
        };
        let forth: Vec<f64> = (0..n * n).map(|k| cell(k / n, k % n)).collect();
        let back: Vec<f64> = forth.iter().rev().copied().collect();
        let sorted = |a: &[f64]| {
            let mut values = jacobi_symmetric(a, n).0;
            values.sort_by(f64::total_cmp);
            values
        };
        let (forth, back) = (sorted(&forth), sorted(&back));
        assert!(forth[0] < 1e-38 && forth[n - 1] > 1.0, "{forth:?}");
        for (x, y) in forth.iter().zip(&back) {
            assert!((x - y).abs() <= 1e-14 * x, "{x} and {y}");
        }
    }

    #[test]
    fn cells_far_apart_still_turn() {
        // The small values are `-cell^2 / large` more than they would be without the large row.
        for (small, cell, large) in [
            (0.0, 2e153, 6e307),
            (1e-5, 2e153, 6e307),
            (0.0, 1e-85, 1e70),
            (0.0, 1e-3, 1e2),
        ] {
            let (values, _) = jacobi_symmetric(&[small, cell, cell, large], 2);
            let want = small - cell / large * cell;
            assert!((values[1] - large).abs() <= 1e-9 * large, "{values:?}");
            assert!(
                (values[0] - want).abs() <= 1e-9 * want.abs(),
                "{values:?} {want}"
            );
        }
    }

    #[test]
    fn cells_without_a_number_do_not_keep_it_busy() {
        for bad in [f64::NAN, f64::INFINITY] {
            let a = [2.0, bad, 1.0, bad, 3.0, 0.5, 1.0, 0.5, 4.0];
            let (values, _) = jacobi_symmetric(&a, 3);
            assert!(values.iter().any(|v| !v.is_finite()), "{values:?}");
        }
    }
}
