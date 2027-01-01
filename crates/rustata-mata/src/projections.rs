//! Passes over the rows of vectors for least squares: the steps of Gram-Schmidt and the residuals of
//! a fit. Every sum has the bits of a plain loop over the rows.

use faer::traits::pulp::{Arch, Simd, WithSimd};

/// The number of vectors that a pass can take side by side.
pub const SIDE: usize = 8;
/// Rows whose fitted values are computed together.
const ROWS: usize = 512;

/// `v -= f q` for `last = (f, q)`, and then the sum of `next v`. Without `next` the sum is that of no
/// rows. One pass for both, because the sum cannot be faster than one addition after the other.
#[inline(never)]
pub fn step(v: &mut [f64], last: Option<(f64, &[f64])>, next: Option<&[f64]>) -> f64 {
    let mut sum = -0.0;
    match (last, next) {
        (Some((f, q)), Some(next)) => {
            for ((v, q), next) in v.iter_mut().zip(q).zip(next) {
                *v -= f * q;
                sum += next * *v;
            }
        }
        (Some((f, q)), None) => {
            v.iter_mut().zip(q).for_each(|(v, q)| *v -= f * q);
        }
        (None, Some(next)) => {
            v.iter().zip(next).for_each(|(v, next)| sum += next * v);
        }
        (None, None) => {}
    }
    sum
}

/// [`step`] of [`SIDE`] vectors, each with a factor of its own.
#[inline(never)]
pub fn step_each(
    v: &mut [[f64; SIDE]],
    last: Option<(&[f64; SIDE], &[f64])>,
    next: Option<&[f64]>,
) -> [f64; SIDE] {
    Arch::new().dispatch(StepEach { v, last, next })
}

struct StepEach<'a> {
    v: &'a mut [[f64; SIDE]],
    last: Option<(&'a [f64; SIDE], &'a [f64])>,
    next: Option<&'a [f64]>,
}

/// With vector types, because the compiler takes plain loops over the [`SIDE`] numbers apart for some
/// instruction sets. No product is fused with a sum, which would change the last bit.
impl WithSimd for StepEach<'_> {
    type Output = [f64; SIDE];

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        match S::F64_LANES {
            2 => self.pass::<S, 4>(simd),
            4 => self.pass::<S, 2>(simd),
            8 => self.pass::<S, 1>(simd),
            _ => self.pass::<S, SIDE>(simd),
        }
    }
}

impl StepEach<'_> {
    /// One row is `N` vectors. As their number is fixed, the sums stay in registers.
    #[inline(always)]
    fn pass<S: Simd, const N: usize>(self, simd: S) -> [f64; SIDE] {
        let mut sums = [simd.splat_f64s(-0.0); N];
        match (self.last, self.next) {
            (Some((f, q)), Some(next)) => {
                let (f, _) = S::as_simd_f64s(f);
                let f: [S::f64s; N] = std::array::from_fn(|j| f[j]);
                for ((v, q), next) in self.v.iter_mut().zip(q).zip(next) {
                    let (q, next) = (simd.splat_f64s(*q), simd.splat_f64s(*next));
                    let (v, _) = S::as_mut_simd_f64s(v);
                    for j in 0..N {
                        v[j] = simd.sub_f64s(v[j], simd.mul_f64s(f[j], q));
                        sums[j] = simd.add_f64s(sums[j], simd.mul_f64s(next, v[j]));
                    }
                }
            }
            (Some((f, q)), None) => {
                let (f, _) = S::as_simd_f64s(f);
                let f: [S::f64s; N] = std::array::from_fn(|j| f[j]);
                for (v, q) in self.v.iter_mut().zip(q) {
                    let q = simd.splat_f64s(*q);
                    let (v, _) = S::as_mut_simd_f64s(v);
                    for j in 0..N {
                        v[j] = simd.sub_f64s(v[j], simd.mul_f64s(f[j], q));
                    }
                }
            }
            (None, Some(next)) => {
                for (v, next) in self.v.iter().zip(next) {
                    let next = simd.splat_f64s(*next);
                    let (v, _) = S::as_simd_f64s(v);
                    for j in 0..N {
                        sums[j] = simd.add_f64s(sums[j], simd.mul_f64s(next, v[j]));
                    }
                }
            }
            (None, None) => {}
        }
        let mut out = [0.0; SIDE];
        S::as_mut_simd_f64s(&mut out).0.copy_from_slice(&sums);
        out
    }
}

/// The sum of squares of each of the vectors.
#[inline(never)]
#[must_use]
pub fn squares_of_each(v: &[[f64; SIDE]]) -> [f64; SIDE] {
    let mut sums = [-0.0; SIDE];
    for v in v {
        for (sum, v) in sums.iter_mut().zip(v) {
            *sum += v * v;
        }
    }
    sums
}

/// `y` less the products of the rows of `columns` with `b`, which add their terms in the order of the
/// columns, and the sum of squares of that.
#[inline(never)]
#[must_use]
pub fn residuals(columns: &[&[f64]], b: &[f64], y: &[f64]) -> (Vec<f64>, f64) {
    let mut out = Vec::with_capacity(y.len());
    let mut square = 0.0;
    let mut fitted = [0.0; ROWS];
    for (start, y) in (0..).step_by(ROWS).zip(y.chunks(ROWS)) {
        let fitted = &mut fitted[..y.len()];
        // `-0.0` is the sum of no terms.
        fitted.fill(-0.0);
        for (column, b) in columns.iter().zip(b) {
            for (sum, x) in fitted.iter_mut().zip(&column[start..]) {
                *sum += x * b;
            }
        }
        out.extend(y.iter().zip(&*fitted).map(|(y, fitted)| y - fitted));
        for r in &out[start..] {
            square += r * r;
        }
    }
    (out, square)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell(at: usize) -> f64 {
        ((at * 7919) % 1_013) as f64 / 17.0 - 29.0
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn steps_have_the_bits_of_plain_loops() {
        for n in [0, 1, 7, 300] {
            let q: Vec<f64> = (0..n).map(|i| cell(i + 3) / 300.0).collect();
            let next: Vec<f64> = (0..n).map(|i| cell(5 * i + 1) / 300.0).collect();
            let f: [f64; SIDE] = std::array::from_fn(cell);
            for (has_last, has_next) in [(false, true), (true, true), (true, false), (false, false)]
            {
                let next = has_next.then_some(&next[..]);
                let mut each: Vec<[f64; SIDE]> = (0..n)
                    .map(|i| std::array::from_fn(|j| cell(i * SIDE + j)))
                    .collect();
                let vectors: Vec<Vec<f64>> = (0..SIDE)
                    .map(|j| each.iter().map(|v| v[j]).collect())
                    .collect();
                let sums = step_each(&mut each, has_last.then_some((&f, &q[..])), next);
                let squares = squares_of_each(&each);
                for (j, mut v) in vectors.into_iter().enumerate() {
                    let mut expected = v.clone();
                    if has_last {
                        expected
                            .iter_mut()
                            .zip(&q)
                            .for_each(|(v, q)| *v -= f[j] * q);
                    }
                    let rows = expected.iter().zip(next.unwrap_or(&[]));
                    let sum: f64 = rows.map(|(v, next)| next * v).sum();
                    let square: f64 = expected.iter().map(|v| v * v).sum();
                    let one = step(&mut v, has_last.then_some((f[j], &q[..])), next);
                    let own: Vec<f64> = each.iter().map(|v| v[j]).collect();
                    assert_eq!(bits(&v), bits(&expected));
                    assert_eq!(bits(&own), bits(&expected));
                    assert_eq!(bits(&[one, sums[j], squares[j]]), bits(&[sum, sum, square]));
                }
            }
        }
    }

    #[test]
    fn residuals_are_those_of_each_row() {
        for (n, k) in [(0, 2), (5, 0), (511, 3), (1_300, 9)] {
            let columns: Vec<Vec<f64>> = (0..k)
                .map(|j| (0..n).map(|i| cell(i * k + j)).collect())
                .collect();
            let columns: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
            let (b, y): (Vec<f64>, Vec<f64>) = (
                (0..k).map(|j| cell(j + 11)).collect(),
                (0..n).map(|i| cell(3 * i)).collect(),
            );
            let (mut expected, mut square) = (Vec::new(), 0.0);
            for i in 0..n {
                let fitted: f64 = columns.iter().zip(&b).map(|(x, b)| x[i] * b).sum();
                let r = y[i] - fitted;
                expected.push(r);
                square += r * r;
            }
            let (found, found_square) = residuals(&columns, &b, &y);
            assert_eq!(bits(&found), bits(&expected));
            assert_eq!(found_square.to_bits(), f64::to_bits(square));
        }
    }
}
