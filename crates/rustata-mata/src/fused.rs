//! Sums of products as on a processor with fused instructions, for the browser, which has none.
//!
//! Such an instruction gives `a b + c` with one rounding, and so `a b - p`, what the product `p` of
//! two numbers has lost. Here both are made of ordinary sums and products, with the same bits. A
//! number is split into two halves of 26 digits, whose products are exact (Veltkamp and Dekker). In
//! `a b + c` the small parts are then added with a rounding to an odd last digit, after which the last
//! sum rounds as if it were the only one (Boldo and Melquiond).
//!
//! This is only true if no product of two halves is too small or too large for a number. The functions
//! look at their numbers first and answer `false` if one of them does not [`fit`](fits): then nothing
//! has been added, and the caller takes [`f64::mul_add`], which calls a slow function in a browser.
//!
//! Two things differ from the instruction, and no caller meets them: a sum that is zero is `+0.0` also
//! where the instruction gives `-0.0`, and an infinite `c` gives a missing value.
//!
//! Nothing outside of the browser build calls this. It is compiled everywhere so that the tests can
//! compare it with the real instructions.

use std::hint::black_box;

use faer::{MatMut, MatRef};

use self::two::{Bits, Two};

mod two;

/// Every sum of a block goes over eight lanes.
const LANES: usize = 8;
/// Rows of a block.
pub const ROWS: usize = 16 * LANES;
/// The values of a column in a block.
pub type Block = [f64; ROWS];

/// Rows after which `faer` adds the sum of an entry to the result.
const DEPTH: usize = 512;

/// Two numbers with their halves.
#[derive(Clone, Copy)]
struct Halves {
    whole: Two,
    high: Two,
    low: Two,
}

/// The constants. The browser would build them again in every step of a loop if it knew them.
#[derive(Clone, Copy)]
struct Fused {
    half: Bits,
    high: Bits,
    one: Bits,
}

impl Fused {
    #[inline(always)]
    fn new() -> Self {
        Self {
            half: Bits::splat(black_box(1 << 26)),
            high: Bits::splat(black_box(!((1 << 27) - 1))),
            one: Bits::splat(black_box(1)),
        }
    }

    #[inline(always)]
    fn halves(self, whole: Two) -> Halves {
        let high = whole.rounded(self.half, self.high);
        let low = whole - high;
        Halves { whole, high, low }
    }

    /// `a b - product`
    #[inline(always)]
    fn lost(self, a: Halves, b: Halves, product: Two) -> Two {
        let rest = (a.high * b.high - product) + a.high * b.low + a.low * b.high;
        rest + a.low * b.low
    }

    #[inline(always)]
    fn lost_by_one(self, a: f64, b: f64, product: f64) -> f64 {
        if !fits(&[a, b]) {
            return a.mul_add(b, -product);
        }
        let [a, b] = [a, b].map(|v| self.halves(Two::splat(v)));
        self.lost(a, b, Two::splat(product)).numbers()[0]
    }

    /// `a b + c`
    #[inline(always)]
    fn mul_add(self, a: Halves, b: Halves, c: Two) -> Two {
        let product = a.whole * b.whole;
        self.sum(c, product, self.lost(a, b, product))
    }

    /// `short b + c`, where `short` has 26 digits, so that its products with the halves are exact.
    #[inline(always)]
    fn short_mul_add(self, short: Two, b: Halves, c: Two) -> Two {
        self.sum(c, short * b.high, short * b.low)
    }

    /// `a + b + c` with one rounding, for a `c` of at most the size that `b` loses with 26 digits.
    #[inline(always)]
    fn sum(self, a: Two, b: Two, c: Two) -> Two {
        let (sum, rest) = both_parts(a, b);
        let (rest, lost) = both_parts(rest, c);
        sum + rest.odd(lost, self.one)
    }
}

/// `a + b`, and what it has lost.
#[inline(always)]
fn both_parts(a: Two, b: Two) -> (Two, Two) {
    let sum = a + b;
    let of_b = sum - a;
    (sum, (a - (sum - of_b)) + (b - of_b))
}

/// Whether every value is zero or of a size that leaves room for products of two values and for what
/// they lose.
fn fits(values: &[f64]) -> bool {
    /// 2^-450 and 2^450.
    const SIZES: [f64; 2] = [
        f64::from_bits((1023 - 450) << 52),
        f64::from_bits((1023 + 450) << 52),
    ];
    let [least, most] = SIZES.map(|size| Two::splat(black_box(size)));
    let (pairs, last) = values.as_chunks::<2>();
    let last = last
        .first()
        .is_none_or(|&v| !Two::splat(v).is_outside(least, most).any());
    last && pairs.chunks(ROWS).all(|pairs| {
        let outside = pairs.iter().map(|v| Two::load(v).is_outside(least, most));
        !outside.fold(Bits::splat(0), Bits::or).any()
    })
}

/// `a b - product`
#[inline]
#[must_use]
pub fn lost(a: f64, b: f64, product: f64) -> f64 {
    Fused::new().lost_by_one(a, b, product)
}

/// `right = left weights` and, if there is a place for it, `rest = left weights - right`. The weights
/// start again after their end; the numbers of values must be even. `false` if the rest is still
/// missing.
#[inline(never)]
#[must_use]
pub fn weigh(left: &[f64], weights: &[f64], right: &mut [f64], rest: &mut [f64]) -> bool {
    let [left_pairs, weight_pairs] = [left, weights].map(|values| values.as_chunks::<2>().0);
    let columns = right.as_chunks_mut::<2>().0.chunks_mut(weight_pairs.len());
    for (right, left) in columns.zip(left_pairs.chunks(weight_pairs.len())) {
        for ((right, v), weight) in right.iter_mut().zip(left).zip(weight_pairs) {
            *right = (Two::load(v) * Two::load(weight)).numbers();
        }
    }
    if rest.is_empty() {
        return true;
    }
    if !fits(left) || !fits(weights) {
        return false;
    }
    let fused = Fused::new();
    let values = left_pairs.iter().zip(right.as_chunks::<2>().0);
    let values = values.zip(weight_pairs.iter().cycle());
    for (rest, ((v, product), weight)) in rest.as_chunks_mut::<2>().0.iter_mut().zip(values) {
        let [v, weight] = [v, weight].map(|v| fused.halves(Two::load(v)));
        *rest = fused.lost(v, weight, Two::load(product)).numbers();
    }
    true
}

/// A square of sums in double-double, row by row.
pub struct Sums<'a> {
    pub width: usize,
    pub hi: &'a mut [f64],
    pub lo: &'a mut [f64],
}

impl Sums<'_> {
    /// Adds `v` and the much smaller `rest`.
    #[inline(always)]
    fn add(&mut self, i: usize, j: usize, v: f64, rest: f64) {
        let at = i * self.width + j;
        let (hi, lo) = (&mut self.hi[at], &mut self.lo[at]);
        let sum = *hi + v;
        let of_v = sum - *hi;
        *lo += (*hi - (sum - of_v)) + (v - of_v);
        *lo += rest;
        *hi = sum;
    }
}

/// How the products of a block are added up.
type Mode = u8;
/// In numbers, each step with one rounding.
const PLAIN: Mode = 0;
/// In double-double.
const DOUBLE: Mode = 1;
/// In double-double, and one of the columns comes with what its weights have lost.
const DOUBLE_WITH_REST: Mode = 2;

/// The products of all pairs of columns in some blocks of rows.
pub struct Blocks<'a> {
    /// `[column * depth + block]`
    pub left: &'a [Block],
    /// The same times the weights, and what that has lost: empty for sums in numbers or without weights.
    pub right: &'a [Block],
    pub rest: &'a [Block],
    /// Whether the sums are in double-double.
    pub double: bool,
    pub depth: usize,
    pub blocks: usize,
    /// Where the columns are in the sums, and how many of them are taken at once.
    pub columns: &'a [usize],
    pub panel: usize,
}

impl<'a> Blocks<'a> {
    #[inline(never)]
    #[must_use]
    pub fn add_to(&self, sums: &mut Sums<'_>) -> bool {
        let without_weights = std::ptr::eq(self.left, self.right);
        let mut tiles = Tiles {
            blocks: self,
            left_short: Vec::with_capacity(self.left.len()),
            right_short: Vec::with_capacity(self.right.len()),
            sums,
        };
        let fit = |blocks: &[Block], short: &mut Vec<bool>| {
            blocks.iter().all(|block| {
                short.push(is_short(block));
                fits(block)
            })
        };
        if !fit(self.left, &mut tiles.left_short) || !fits(self.rest.as_flattened()) {
            return false;
        }
        if without_weights {
            tiles.right_short.clone_from(&tiles.left_short);
        } else if !fit(self.right, &mut tiles.right_short) {
            return false;
        }
        // Weights that are whole numbers often lose nothing.
        let nothing_lost = self.rest.as_flattened().iter().all(|&v| v == 0.0);
        match (self.double, nothing_lost) {
            (false, _) => tiles.add::<PLAIN>(),
            (true, true) => tiles.add::<DOUBLE>(),
            (true, false) => tiles.add::<DOUBLE_WITH_REST>(),
        }
        true
    }
}

/// Whether no value has more than 26 digits. Then the products of two such blocks lose nothing. Whole
/// numbers and floats are like that, also without the pivot of their column.
fn is_short(block: &Block) -> bool {
    let low = Bits::splat(black_box((1 << 27) - 1));
    block.as_chunks::<16>().0.iter().all(|rows| {
        let pairs = rows.as_chunks::<2>().0.iter();
        let bits = pairs.fold(Bits::splat(0), |all, v| all.or(Two::load(v).bits()));
        !bits.and(low).any()
    })
}

/// Which columns of a tile are short.
type Short = u8;
const NONE: Short = 0;
const LEFT: Short = 1;
const BOTH: Short = 2;

struct Tiles<'a, 's, 't> {
    blocks: &'s Blocks<'a>,
    /// Which blocks are [`short`](is_short).
    left_short: Vec<bool>,
    right_short: Vec<bool>,
    sums: &'s mut Sums<'t>,
}

impl<'a> Tiles<'a, '_, '_> {
    fn add<const MODE: Mode>(&mut self) {
        let Blocks { panel, blocks, .. } = *self.blocks;
        let q = self.blocks.columns.len();
        for top in (0..q).step_by(panel) {
            for from in (top..q).step_by(panel) {
                let to = (from + panel).min(q);
                for block in 0..blocks {
                    for i in top..(top + panel).min(q) {
                        for j in (from.max(i)..to).step_by(3) {
                            match to - j {
                                1 => self.add_some::<1, MODE>(block, i, j),
                                2 => self.add_some::<2, MODE>(block, i, j),
                                _ => self.add_some::<3, MODE>(block, i, j),
                            }
                        }
                    }
                }
            }
        }
    }

    /// The products of column `i` with `W` others, of which `j` is the first, in one block.
    #[inline(always)]
    fn add_some<const W: usize, const MODE: Mode>(&mut self, block: usize, i: usize, j: usize) {
        let depth = self.blocks.depth;
        let left = self.left_short[i * depth + block];
        let both = left && (j..j + W).all(|j| self.right_short[j * depth + block]);
        if both && MODE != DOUBLE_WITH_REST {
            self.add_tile::<W, MODE, BOTH>(block, i, j);
        } else if left {
            self.add_tile::<W, MODE, LEFT>(block, i, j);
        } else {
            self.add_tile::<W, MODE, NONE>(block, i, j);
        }
    }

    fn add_tile<const W: usize, const MODE: Mode, const SHORT: Short>(
        &mut self,
        block: usize,
        i: usize,
        j: usize,
    ) {
        const PARTS: usize = LANES / 2;
        let fused = Fused::new();
        let Blocks {
            left,
            right,
            rest,
            depth,
            columns,
            ..
        } = *self.blocks;
        let pairs = |blocks: &'a [Block], column: usize| -> &'a [[f64; 2]; ROWS / 2] {
            let pairs = blocks[column * depth + block].as_chunks().0;
            pairs.first_chunk().expect("half as many pairs as rows")
        };
        let left = pairs(left, i);
        let rest = if MODE == DOUBLE_WITH_REST {
            rest
        } else {
            right
        };
        let right: [_; W] = std::array::from_fn(|w| pairs(right, j + w));
        let rest: [_; W] = std::array::from_fn(|w| pairs(rest, j + w));

        let mut sums = [[0.0; LANES]; W];
        let mut lost = sums;
        for part in 0..PARTS {
            let mut own_sums = [Two::splat(0.0); W];
            let mut own_lost = own_sums;
            for at in (part..ROWS / 2).step_by(PARTS) {
                let halves = |column: &[[f64; 2]; ROWS / 2]| fused.halves(Two::load(&column[at]));
                let left = halves(left);
                for w in 0..W {
                    let right = halves(right[w]);
                    let mul_add = |b: Halves, c: Two| match SHORT {
                        BOTH => left.whole * b.whole + c,
                        LEFT => fused.short_mul_add(left.whole, b, c),
                        _ => fused.mul_add(left, b, c),
                    };
                    let sum = &mut own_sums[w];
                    if MODE == PLAIN {
                        *sum = mul_add(right, *sum);
                        continue;
                    }
                    let product = left.whole * right.whole;
                    let mut rounding = match SHORT {
                        BOTH => Two::splat(0.0),
                        LEFT => (left.whole * right.high - product) + left.whole * right.low,
                        _ => fused.lost(left, right, product),
                    };
                    if MODE == DOUBLE_WITH_REST {
                        rounding = mul_add(halves(rest[w]), rounding);
                    }
                    let next = *sum + product;
                    let of_product = next - *sum;
                    let own = *sum - (next - of_product);
                    own_lost[w] = own_lost[w] + (own + (rounding + (product - of_product)));
                    *sum = next;
                }
            }
            for w in 0..W {
                sums[w][2 * part..][..2].copy_from_slice(&own_sums[w].numbers());
                lost[w][2 * part..][..2].copy_from_slice(&own_lost[w].numbers());
            }
        }
        for (w, (sums, lost)) in sums.iter().zip(&lost).enumerate() {
            let (i, j) = (columns[i], columns[j + w]);
            if MODE != PLAIN {
                for (&sum, &lost) in sums.iter().zip(lost) {
                    self.sums.add(i, j, sum, lost);
                }
                continue;
            }
            let four: [f64; 4] = std::array::from_fn(|lane| sums[lane] + sums[lane + 4]);
            let sum = (four[0] + four[2]) + (four[1] + four[3]);
            self.sums.add(i, j, sum, 0.0);
        }
    }
}

/// `row -= factor other`, all of them in double-double. The number of values must be even. The parts
/// of the result are not yet those of a double-double.
#[inline(never)]
#[must_use]
pub fn subtract(
    (hi, lo): (&mut [f64], &mut [f64]),
    factor: (f64, f64),
    (other_hi, other_lo): (&[f64], &[f64]),
) -> bool {
    if !fits(&[factor.0, factor.1]) || !fits(other_hi) || !fits(other_lo) {
        return false;
    }
    let fused = Fused::new();
    let factor_hi = fused.halves(Two::splat(black_box(factor.0)));
    let factor_lo = fused.halves(Two::splat(black_box(factor.1)));
    let own = (hi.as_chunks_mut::<2>().0.iter_mut()).zip(lo.as_chunks_mut::<2>().0);
    let other = (other_hi.as_chunks::<2>().0.iter()).zip(other_lo.as_chunks::<2>().0);
    for ((hi, lo), (other_hi, other_lo)) in own.zip(other) {
        let a = Two::load(hi);
        let b_hi = fused.halves(Two::load(other_hi));
        let b_lo = fused.halves(Two::load(other_lo));
        let product = factor_hi.whole * b_hi.whole;
        let rest = fused.lost(factor_hi, b_hi, product);
        let rest = fused.mul_add(factor_hi, b_lo, rest);
        let rest = fused.mul_add(factor_lo, b_hi, rest);
        let next = a - product;
        let of_product = next - a;
        let own = a - (next - of_product);
        let lost = own - (product + of_product);
        *lo = (Two::load(lo) + (lost - rest)).numbers();
        *hi = next.numbers();
    }
    true
}

/// [`crate::dense::add_cross_products`] with the bits that `faer` gives on a processor with fused
/// instructions. The rows must be finite and no sum may be `-0.0`: zeros in front of a column are
/// skipped.
#[inline(never)]
pub fn add_cross_products(mut sums: MatMut<'_, f64>, rows: MatRef<'_, f64>) {
    const PANEL: usize = 4;
    let (n_rows, n_cols) = rows.shape();
    // Four columns side by side; the last ones are filled up with zeros.
    let panels: Vec<Vec<[[f64; 2]; 2]>> = (0..n_cols)
        .step_by(PANEL)
        .map(|from| {
            let value = |row: usize, j: usize| if j < n_cols { rows[(row, j)] } else { 0.0 };
            let row = |row: usize| {
                std::array::from_fn(|k| std::array::from_fn(|l| value(row, from + 2 * k + l)))
            };
            (0..n_rows).map(row).collect()
        })
        .collect();
    // A row of zeros adds nothing to a sum that is still zero.
    let first = |panel: &Vec<[[f64; 2]; 2]>| {
        let used = |row: &[[f64; 2]; 2]| row.as_flattened().iter().any(|&v| v != 0.0);
        panel.iter().position(used).unwrap_or(n_rows)
    };
    let starts: Vec<usize> = panels.iter().map(first).collect();
    let fit = panels
        .iter()
        .all(|panel| fits(panel.as_flattened().as_flattened()));
    let fused = Fused::new();
    for (q, right) in panels.iter().enumerate() {
        for i in (0..n_cols.min(PANEL * (q + 1))).step_by(2) {
            let left = &panels[i / PANEL];
            let start = starts[q].max(starts[i / PANEL]);
            for from in (0..n_rows).step_by(DEPTH) {
                let depth = from.max(start)..n_rows.min(from + DEPTH);
                if depth.is_empty() {
                    continue;
                }
                let pairs = left[depth.clone()].iter().zip(&right[depth]);
                let pairs = pairs.map(|(left, right)| (&left[i % PANEL / 2], right));
                let mut added = [[[0.0; 2]; 2]; 2];
                if fit {
                    let mut own = [[Two::splat(0.0); 2]; 2];
                    for (left, right) in pairs {
                        let right = right.each_ref().map(|v| fused.halves(Two::load(v)));
                        for h in 0..2 {
                            let left = fused.halves(Two::splat(left[h]));
                            for w in 0..2 {
                                own[h][w] = fused.mul_add(left, right[w], own[h][w]);
                            }
                        }
                    }
                    added = own.map(|own| own.map(Two::numbers));
                } else {
                    for (left, right) in pairs {
                        for (h, w, l) in (0..8).map(|k| (k / 4, k / 2 % 2, k % 2)) {
                            let sum = &mut added[h][w][l];
                            *sum = left[h].mul_add(right[w][l], *sum);
                        }
                    }
                }
                for (h, added) in added.iter().enumerate() {
                    for (j, added) in (q * PANEL..n_cols).zip(added.as_flattened()) {
                        if i + h <= j {
                            sums[(i + h, j)] += added;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs `f` with the fused instructions of the processor. Without them, it calls a slow function
    /// that gives the same.
    fn with_instructions<T>(f: impl FnOnce() -> T) -> T {
        use faer::traits::pulp::{Arch, Simd, WithSimd};
        struct Call<F>(F);
        impl<T, F: FnOnce() -> T> WithSimd for Call<F> {
            type Output = T;
            #[inline(always)]
            fn with_simd<S: Simd>(self, _: S) -> T {
                (self.0)()
            }
        }
        Arch::new().dispatch(Call(f))
    }

    struct Draws(u64);

    impl Draws {
        fn bits(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// A number with so many digits, and a size between `2^-spread` and `2^spread`.
        fn number(&mut self, digits: u32, spread: u64) -> f64 {
            let bits = self.bits();
            let mantissa = (bits & ((1 << 52) - 1)) & !((1u64 << (53 - digits)) - 1);
            let exponent = 1023 + self.bits() % (2 * spread + 1) - spread;
            f64::from_bits((bits & (1 << 63)) | (exponent << 52) | mantissa)
        }

        /// Like the values of a variable: whole numbers, floats, or numbers with all their digits; some
        /// of them zero.
        fn column(&mut self, n: usize, kind: usize) -> Vec<f64> {
            let value = |draws: &mut Self| match kind % 4 {
                0 => (draws.bits() % 9) as f64,
                1 => f64::from(draws.number(53, 2) as f32),
                2 if draws.bits().is_multiple_of(3) => 0.0,
                _ => draws.number(53, 2),
            };
            (0..n).map(|_| value(self)).collect()
        }
    }

    fn assert_bits(got: &[f64], want: &[f64], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (at, (got, want)) in got.iter().zip(want).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{what}, {at}: {got:e} {want:e}"
            );
        }
    }

    /// Numbers with few and with all digits, sums that cancel, and sums half way between two numbers.
    #[test]
    fn one_rounding_like_the_instruction() {
        let count: usize = std::env::var("FUSED_CASES").map_or(1 << 18, |n| n.parse().expect("n"));
        let mut draws = Draws(0x1234_5678_9abc_def1);
        let (mut other_for_two_roundings, fused) = (0, Fused::new());
        let cases: Vec<[[f64; 2]; 3]> = (0..count)
            .map(|k| {
                let digits = |factor: usize| match k % 4 {
                    0 => 53,
                    1 => 1 + (k / 4 * factor % 53) as u32,
                    2 => 24 + (k / 4 * factor % 8) as u32,
                    _ => 50 + (k / 4 * factor % 4) as u32,
                };
                let far = if k % 1000 < 100 { 440 } else { 3 };
                let one = |draws: &mut Draws, kind: usize| {
                    let (a, b) = (draws.number(digits(3), far), draws.number(digits(5), far));
                    let c = match kind % 5 {
                        0 => -a * b,
                        1 => -a * b * (1.0 + 2f64.powi(-((k % 60) as i32))),
                        2 => draws.number(digits(7), 60),
                        3 => draws.number(digits(7), 3),
                        _ => a * b * 2f64.powi((k % 110) as i32 - 55),
                    };
                    [a, b, c]
                };
                let (one, other) = (one(&mut draws, k / 7), one(&mut draws, k / 11));
                std::array::from_fn(|part| [one[part], other[part]])
            })
            .collect();
        let want = with_instructions(|| {
            let both = |[a, b, c]: &[[f64; 2]; 3]| {
                let sum = |l: usize| a[l].mul_add(b[l], c[l]);
                let rest = |l: usize| a[l].mul_add(b[l], -(a[l] * b[l]));
                [[sum(0), sum(1)], [rest(0), rest(1)]]
            };
            cases.iter().map(both).collect::<Vec<_>>()
        });
        for (case, want) in cases.iter().zip(want) {
            assert!(fits(&case[0]) && fits(&case[1]));
            let [a, b, c] = case.map(|v| Two::load(&v));
            let halves = [a, b].map(|v| fused.halves(v));
            let sum = fused.mul_add(halves[0], halves[1], c).numbers();
            assert_bits(&sum, &want[0], "sum");
            let rest = fused.lost(halves[0], halves[1], a * b).numbers();
            assert_bits(&rest, &want[1], "rest");
            other_for_two_roundings += usize::from((a * b + c).numbers() != want[0]);
        }
        assert!(
            other_for_two_roundings > count / 10,
            "{other_for_two_roundings}"
        );
    }

    #[test]
    fn sizes_that_fit() {
        let inside = [0.0, -0.0, 1.0, -1e135, 1e-135, 5.0];
        assert!((0..=inside.len()).all(|n| fits(&inside[..n])));
        let outside = [
            1e136,
            -1e136,
            1e-136,
            5e-324,
            f64::INFINITY,
            f64::NAN,
            -f64::MAX,
        ];
        for v in outside {
            for n in 1..9 {
                for at in 0..n {
                    let mut values = vec![1.0; n];
                    values[at] = v;
                    assert!(!fits(&values), "{v} at {at} of {n}");
                }
            }
        }
        for (a, b) in [
            (1e-160, 1e-160),
            (1e-170, 3.0),
            (1e300, 1e300),
            (1.1, 1.3),
            (0.0, 3.0),
        ] {
            let want = f64::mul_add(a, b, -(a * b));
            assert_eq!(lost(a, b, a * b).to_bits(), want.to_bits(), "{a} {b}");
        }
        assert!(lost(f64::NAN, 1.0, f64::NAN).is_nan());
    }

    /// The steps of `faer`'s kernels: one sum for every entry over at most 512 rows.
    #[test]
    fn cross_products_like_faer() {
        use faer::Mat;
        let mut draws = Draws(77);
        let has_kernels = cfg!(target_arch = "x86_64")
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");
        for (case, &(n, k)) in [
            (1, 1),
            (3, 2),
            (40, 17),
            (17, 40),
            (64, 64),
            (600, 9),
            (1100, 6),
            (130, 131),
        ]
        .iter()
        .cycle()
        .take(24)
        .enumerate()
        {
            let scale = if case % 8 == 5 { 1e-140 } else { 1.0 };
            let values: Vec<Vec<f64>> = (0..k).map(|j| draws.column(n, case + j)).collect();
            // A triangle in every third case.
            let value = |i: usize, j: usize| {
                if case % 3 == 0 && i < j {
                    0.0
                } else {
                    values[j][i] * scale
                }
            };
            let rows = Mat::from_fn(n, k, value);
            let start = |i: usize, j: usize| {
                if case % 2 == 0 {
                    0.0
                } else {
                    (i + j) as f64 / 7.0
                }
            };
            let mut got = Mat::from_fn(k, k, start);
            add_cross_products(got.as_mut(), rows.as_ref());
            let mut chains = Mat::from_fn(k, k, start);
            with_instructions(|| {
                for (i, j) in (0..k).flat_map(|j| (0..=j).map(move |i| (i, j))) {
                    for from in (0..n).step_by(DEPTH) {
                        let rows =
                            (from..n.min(from + DEPTH)).map(|r| (rows[(r, i)], rows[(r, j)]));
                        chains[(i, j)] += rows.fold(0.0, |sum, (a, b)| a.mul_add(b, sum));
                    }
                }
            });
            let mut native = Mat::from_fn(k, k, start);
            crate::dense::add_cross_products(native.as_mut(), rows.as_ref());
            for (i, j) in (0..k).flat_map(|j| (0..=j).map(move |i| (i, j))) {
                let place = format!("{n} x {k}, {i} {j}");
                assert_bits(&[got[(i, j)]], &[chains[(i, j)]], &place);
                if has_kernels {
                    assert_bits(&[got[(i, j)]], &[native[(i, j)]], &place);
                }
            }
        }
    }
}
