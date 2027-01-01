//! Sums of outer products and of rows, with the bits of a plain loop over the terms in their order.

use std::ops::Range;

use faer::traits::pulp::{Arch, Simd, WithSimd};

/// `out += f1 v1 + f2 v2 + ...`, one after the other.
#[inline(always)]
fn add_four(out: &mut [f64], terms: [(f64, &[f64]); 4]) {
    let len = out.len();
    let [(f0, v0), (f1, v1), (f2, v2), (f3, v3)] = terms.map(|(f, v)| (f, &v[..len]));
    for (i, out) in out.iter_mut().enumerate() {
        *out = *out + f0 * v0[i] + f1 * v1[i] + f2 * v2[i] + f3 * v3[i];
    }
}

/// Adds `factors[node * rows.len() + k] * x[rows[k]]` to row `node` of `out`, `rows` in order. The
/// rows of `x` have `px` entries, those of `out` at least as many.
#[inline(never)]
pub fn add_rows_by_node(
    out: &mut [f64],
    p: usize,
    factors: &[f64],
    (x, px): (&[f64], usize),
    rows: &[usize],
) {
    Arch::new().dispatch(RowsByNode {
        out,
        p,
        factors,
        x,
        px,
        rows,
    });
}

struct RowsByNode<'a> {
    out: &'a mut [f64],
    p: usize,
    factors: &'a [f64],
    x: &'a [f64],
    px: usize,
    rows: &'a [usize],
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for RowsByNode<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let (px, len) = (self.px, self.rows.len());
        let (fours, rest) = self.rows.as_chunks::<4>();
        for (at, rows) in fours.iter().enumerate() {
            let row = |r: usize| &self.x[rows[r] * px..][..px];
            let rows = [row(0), row(1), row(2), row(3)];
            for (out, f) in self
                .out
                .chunks_exact_mut(self.p)
                .zip(self.factors.chunks_exact(len))
            {
                let f = &f[4 * at..][..4];
                let terms = [
                    (f[0], rows[0]),
                    (f[1], rows[1]),
                    (f[2], rows[2]),
                    (f[3], rows[3]),
                ];
                add_four(&mut out[..px], terms);
            }
        }
        for (k, &row) in rest.iter().enumerate() {
            let row = &self.x[row * px..][..px];
            for (out, f) in self
                .out
                .chunks_exact_mut(self.p)
                .zip(self.factors.chunks_exact(len))
            {
                let f = f[4 * fours.len() + k];
                out[..px]
                    .iter_mut()
                    .zip(row)
                    .for_each(|(out, x)| *out += f * x);
            }
        }
    }
}

/// Which cells [`OuterRows::add`] adds to.
#[derive(Clone, Copy, PartialEq)]
pub enum Cells {
    /// `a <= c`, and nothing where `v[a]` is zero.
    Upper,
    All,
}

/// The matrix `f v v'`.
pub struct Outer<'a> {
    pub f: f64,
    pub v: &'a [f64],
}

/// Some rows of the sum of `terms`, in the first `k` columns of a matrix with rows of `stride` cells.
pub struct OuterRows<'a> {
    pub terms: &'a [Outer<'a>],
    /// Rows of the matrix, which `h` starts at.
    pub a: Range<usize>,
    pub k: usize,
    pub h: &'a mut [f64],
    pub stride: usize,
    pub cells: Cells,
}

impl OuterRows<'_> {
    /// Adds one term after the other to `h`.
    #[inline(never)]
    pub fn add(self) {
        Arch::new().dispatch(self);
    }
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for OuterRows<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        // So many vectors stay in the cache while the rows of the matrix pass by.
        for terms in self.terms.chunks(64) {
            for (a, row) in self.a.clone().zip(self.h.chunks_mut(self.stride)) {
                let from = if self.cells == Cells::All { 0 } else { a };
                let out = &mut row[from..self.k];
                let mut four: [(f64, &[f64]); 4] = [(0.0, &[]); 4];
                let mut found = 0;
                for term in terms {
                    let v = term.v[a];
                    if v == 0.0 && self.cells == Cells::Upper {
                        continue;
                    }
                    four[found] = (term.f * v, &term.v[from..self.k]);
                    found += 1;
                    if found == 4 {
                        add_four(out, four);
                        found = 0;
                    }
                }
                for (f, v) in &four[..found] {
                    out.iter_mut().zip(*v).for_each(|(out, v)| *out += f * v);
                }
            }
        }
    }
}
