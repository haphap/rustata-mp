//! The variance `J V J'` of margins by the delta method.

use faer::traits::pulp::{Arch, Simd, WithSimd};

use crate::parallel::for_each_task;

/// Margins whose products are added up side by side.
const LANES: usize = 8;
/// Multiplications from which other threads help.
const SHARED_WORK: usize = 4_000_000;
/// Rows and columns that are copied across the diagonal together.
const TILE: usize = 32;

/// [`LANES`] rows of `J`: the columns in which one of them is not zero, and their values.
struct Lanes {
    columns: Vec<u32>,
    values: Vec<[f64; LANES]>,
}

impl Lanes {
    fn new(rows: &[Vec<f64>], p: usize) -> Self {
        let mut this = Self {
            columns: Vec::new(),
            values: Vec::new(),
        };
        for k in 0..p {
            let mut values = [0.0; LANES];
            for (value, row) in values.iter_mut().zip(rows) {
                *value = row[k];
            }
            if values.iter().any(|v| *v != 0.0) {
                this.columns.push(k as u32);
                this.values.push(values);
            }
        }
        this
    }
}

/// Some rows of the lower triangle of `J V J'`.
struct Rows<'a> {
    jac: &'a [Vec<f64>],
    lanes: &'a [Lanes],
    v: &'a [f64],
    /// The first of the rows, and their cells.
    from: usize,
    out: &'a mut [f64],
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for Rows<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let (m, p) = (self.jac.len(), self.jac[0].len());
        let mut jv = vec![0.0; p];
        for (r, out) in (self.from..).zip(self.out.chunks_exact_mut(m)) {
            jv.fill(0.0);
            for (j, v) in self.jac[r].iter().zip(self.v.chunks_exact(p)) {
                if *j == 0.0 {
                    continue;
                }
                for (jv, v) in jv.iter_mut().zip(v) {
                    *jv += j * v;
                }
            }
            for (lanes, out) in self.lanes.iter().zip(out[..=r].chunks_mut(LANES)) {
                let mut sums = [0.0; LANES];
                for (k, values) in lanes.columns.iter().zip(&lanes.values) {
                    let jv = jv[*k as usize];
                    for (sum, value) in sums.iter_mut().zip(values) {
                        *sum += jv * value;
                    }
                }
                out.copy_from_slice(&sums[..out.len()]);
            }
        }
    }
}

/// `J V J'` with the rows `jac` of `J`, on several of the `threads` if that pays. Each cell of `J V`
/// and of the result adds up its products in the order of the coefficients. A product with a zero of
/// `J` adds nothing, unless the other factor is not finite.
pub(super) fn delta_variance(threads: usize, jac: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    let m = jac.len();
    let p = jac.first().map_or(0, Vec::len);
    let mut out = vec![0.0; m * m];
    if p == 0 {
        return out;
    }
    let size = |values: &[f64]| values.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
    let is_finite = |values: &[f64]| values.iter().all(|v| v.is_finite());
    // No sum of `J V` can overflow then.
    let largest = jac.iter().map(|row| size(row)).fold(0.0, f64::max) * size(v) * p as f64;
    if !(largest.is_finite() && is_finite(v) && jac.iter().all(|row| is_finite(row))) {
        return plain(jac, v, p);
    }
    let lanes: Vec<Lanes> = jac.chunks(LANES).map(|rows| Lanes::new(rows, p)).collect();
    let by_row: usize = lanes.iter().map(|lanes| lanes.columns.len()).sum();
    let work = m * (by_row * LANES / 2 + p);
    let is_shared = threads > 1 && work >= SHARED_WORK;
    // The later rows are longer, and all of them stay apart.
    let step = if is_shared {
        m.div_ceil(8 * threads).max(1)
    } else {
        m
    };
    let tasks = out.chunks_mut(step * m).enumerate().map(|(i, out)| Rows {
        jac,
        lanes: &lanes,
        v,
        from: i * step,
        out,
    });
    let threads = if is_shared { threads } else { 1 };
    for_each_task(threads, tasks.collect(), |rows| Arch::new().dispatch(rows));
    mirror(&mut out, m);
    out
}

/// Copy the lower triangle to the upper one.
fn mirror(out: &mut [f64], m: usize) {
    for from in (0..m).step_by(TILE) {
        for left in (0..=from).step_by(TILE) {
            for r in from..m.min(from + TILE) {
                for c in left..r.min(left + TILE) {
                    out[c * m + r] = out[r * m + c];
                }
            }
        }
    }
}

/// The same, where a zero can matter.
fn plain(jac: &[Vec<f64>], v: &[f64], p: usize) -> Vec<f64> {
    let m = jac.len();
    let mut out = vec![0.0; m * m];
    let mut jv = vec![0.0; m * p];
    for (jv, row) in jv.chunks_exact_mut(p).zip(jac) {
        for (j, v) in row.iter().zip(v.chunks_exact(p)) {
            for (jv, v) in jv.iter_mut().zip(v) {
                *jv += j * v;
            }
        }
    }
    for (r, jv) in jv.chunks_exact(p).enumerate() {
        for c in 0..=r {
            let mut sum = 0.0;
            for (jv, j) in jv.iter().zip(&jac[c]) {
                sum += jv * j;
            }
            out[r * m + c] = sum;
        }
    }
    mirror(&mut out, m);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One cell after the other, as `J V J'` is written.
    fn by_cell(jac: &[Vec<f64>], v: &[f64], p: usize) -> Vec<f64> {
        let m = jac.len();
        let of_row = |row: &Vec<f64>, c: usize| -> f64 {
            row.iter().enumerate().map(|(k, j)| j * v[k * p + c]).sum()
        };
        let jv: Vec<Vec<f64>> = jac
            .iter()
            .map(|row| (0..p).map(|c| of_row(row, c)).collect())
            .collect();
        let mut out = vec![0.0; m * m];
        for r in 0..m {
            for c in 0..=r {
                let mut sum = 0.0;
                for k in 0..p {
                    sum += jv[r][k] * jac[c][k];
                }
                (out[r * m + c], out[c * m + r]) = (sum, sum);
            }
        }
        out
    }

    #[test]
    fn the_variance_has_the_bits_of_one_sum_per_cell() {
        let mut state = 7_u64;
        let mut draw = |n: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % n
        };
        let odd = [f64::INFINITY, f64::NAN, 1e300, -1e200, -0.0, 5e-324];
        for case in 0..400 {
            let (m, p) = (1 + draw(40) as usize, 1 + draw(20) as usize);
            let share = [1, 4, 20][draw(3) as usize];
            let has_odd = case % 4 == 0;
            let mut value = |zeros: u64| match draw(60) {
                n if has_odd && n < 6 => odd[n as usize],
                _ if draw(zeros) > 0 => 0.0,
                n => (n as f64 - 30.5) / 7.0,
            };
            let jac: Vec<Vec<f64>> = (0..m)
                .map(|_| (0..p).map(|_| value(share)).collect())
                .collect();
            let v: Vec<f64> = (0..p * p).map(|_| value(2)).collect();
            let expected = by_cell(&jac, &v, p);
            for threads in [1, 4] {
                let found = delta_variance(threads, &jac, &v);
                for (a, b) in found.iter().zip(&expected) {
                    let is_same = a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan();
                    assert!(is_same, "case {case}: {a:e} and {b:e}");
                }
            }
        }
    }
}
