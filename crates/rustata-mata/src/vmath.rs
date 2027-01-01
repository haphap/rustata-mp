//! `exp`, `ln`, `ln_1p` and `exp_m1` of whole slices, four values at a time, with the bits of the C library.
//!
//! The formulas and tables of `exp` and `ln` are those of Arm's optimized routines, which glibc
//! has used since 2.28; `ln_1p` and `exp_m1` follow fdlibm. A product and a sum are fused exactly where they
//! are in glibc's own build for processors with FMA, so both give the same bits; glibc 2.35 has no
//! such build of the last two, so there is a second form that fuses nothing. Which of the two, if any,
//! has the bits of this machine's library is found out once, on first use. If none has, or the
//! processor has no AVX2 and FMA, the functions here call the library for each value. So no result
//! depends on which of these happened.
//!
//! `exp` and `ln`: Copyright (c) 2018-2023, Arm Limited.
//! SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception
//!
//! `ln_1p` and `exp_m1`: Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved. Developed at
//! SunPro, a Sun Microsystems, Inc. business. Permission to use, copy, modify, and distribute
//! this software is freely granted, provided that this notice is preserved.
//!
//! The full terms of both are in LICENSE-VMATH.

/// `x ^ y` of finite numbers, in Stata as in Mata; no number (infinite or NaN) where the result is
/// missing.
///
/// Black-box Stata 19.5, every bit of 60,000 powers: a whole `y` up to 64 is the product `x * x * ...`
/// from the left, a negative one the product of `1 / x`. Every other power is `exp(y * ln(x))`, so
/// that `25 ^ .5` is a little less than 5. It is 0 below `exp(-709)` and missing above `exp(709)`.
#[must_use]
pub fn power(x: f64, y: f64) -> f64 {
    if is_product(y) {
        let factor = if y < 0.0 { 1.0 / x } else { x };
        return (0..y.abs() as u32).fold(1.0, |product, _| product * factor);
    }
    with_sign(exponent(y * x.abs().ln()).exp(), x, y)
}

/// Replaces every value `v` by [`power`] of `pair(i, v)`, where `i` is its place.
pub fn powers(values: &mut [f64], pair: impl Fn(usize, f64) -> (f64, f64)) {
    const BLOCK: usize = 64;
    let (mut pairs, mut sizes) = ([(0.0, 0.0); BLOCK], [0.0; BLOCK]);
    for (block, values) in values.chunks_mut(BLOCK).enumerate() {
        let (pairs, sizes) = (&mut pairs[..values.len()], &mut sizes[..values.len()]);
        for (i, (p, &v)) in pairs.iter_mut().zip(&*values).enumerate() {
            *p = pair(block * BLOCK + i, v);
        }
        if !pairs.iter().all(|&(_, y)| is_product(y)) {
            for (size, (x, _)) in sizes.iter_mut().zip(&*pairs) {
                *size = x.abs();
            }
            ln(sizes);
            for (size, (_, y)) in sizes.iter_mut().zip(&*pairs) {
                *size = exponent(y * *size);
            }
            exp(sizes);
        }
        for ((v, &(x, y)), &size) in values.iter_mut().zip(&*pairs).zip(&*sizes) {
            *v = if is_product(y) {
                power(x, y)
            } else {
                with_sign(size, x, y)
            };
        }
    }
}

fn is_product(y: f64) -> bool {
    y.abs() <= 64.0 && y.fract() == 0.0
}

/// The exponent whose `exp()` is the size of a power.
fn exponent(e: f64) -> f64 {
    if e.abs() > 709.0 {
        e.signum() * f64::INFINITY
    } else {
        e
    }
}

/// `size` with the sign of `x ^ y`; a fraction as power of a negative `x` gives no number.
fn with_sign(size: f64, x: f64, y: f64) -> f64 {
    if x >= 0.0 || y % 2.0 == 0.0 {
        size
    } else if y.fract() == 0.0 {
        -size
    } else {
        f64::NAN
    }
}

/// Replaces every value by [`f64::exp`] of it.
pub fn exp(values: &mut [f64]) {
    Function::Exp.apply(values);
}

/// Replaces every value by [`f64::ln`] of it.
pub fn ln(values: &mut [f64]) {
    Function::Ln.apply(values);
}

/// Replaces every value by [`f64::ln_1p`] of it.
pub fn ln_1p(values: &mut [f64]) {
    Function::Ln1p.apply(values);
}

/// Replaces every value by [`f64::exp_m1`] of it.
pub fn exp_m1(values: &mut [f64]) {
    Function::ExpM1.apply(values);
}

#[derive(Clone, Copy)]
enum Function {
    Exp,
    Ln,
    Ln1p,
    ExpM1,
}

impl Function {
    fn apply(self, values: &mut [f64]) {
        #[cfg(target_arch = "x86_64")]
        if let Some(lanes) = lanes::Lanes::with_bits_of_library(self) {
            return lanes.apply(self, values);
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        return wasm_lanes::apply(self, values);
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        self.apply_library(values);
    }

    fn apply_library(self, values: &mut [f64]) {
        let library = match self {
            Self::Exp => f64::exp,
            Self::Ln => f64::ln,
            Self::Ln1p => f64::ln_1p,
            Self::ExpM1 => f64::exp_m1,
        };
        values.iter_mut().for_each(|v| *v = library(*v));
    }
}

/// Two values at a time in the browser, with the bits of the library that is compiled in there: the
/// `libm` crate, which follows FreeBSD's msun. Every step below is the same operation on the same
/// numbers as there; only the choices between its branches are made for both lanes at once.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_lanes {
    use super::Function;
    use std::arch::wasm32::{
        f64x2, f64x2_abs as abs, f64x2_add as add, f64x2_div as div, f64x2_extract_lane as lane,
        f64x2_ge as ge, f64x2_lt as lt, f64x2_mul as mul, f64x2_splat, f64x2_sub as sub,
        f64x2_trunc as trunc, i64x2_add as add_bits, i64x2_all_true as both, i64x2_shl as left,
        u64x2_shr as right, v128, v128_and as and, v128_bitselect as select, v128_or as or,
    };
    use std::hint::black_box;

    pub(super) fn apply(function: Function, values: &mut [f64]) {
        if values.len() < 8 {
            // Not worth preparing the constants.
            return function.apply_library(values);
        }
        match function {
            Function::Exp => {
                let c = Exp::new();
                in_twos(values, |x| c.exp(x), f64::exp);
            }
            Function::Ln => {
                let c = Ln::new();
                in_twos(values, |x| c.ln(x), f64::ln);
            }
            Function::Ln1p => {
                let (c, near) = (Ln::new(), Near::new());
                in_twos(values, |x| c.ln_1p(&near, x), f64::ln_1p);
            }
            // Rare in the browser, which has the library's function for it.
            Function::ExpM1 => function.apply_library(values),
        }
    }

    /// `lanes` gives two results and whether both count; else `library` computes them, and the
    /// last value of an odd number.
    #[inline(always)]
    fn in_twos(
        values: &mut [f64],
        lanes: impl Fn(v128) -> (v128, bool),
        library: impl Fn(f64) -> f64,
    ) {
        let (twos, last) = pulp::as_arrays_mut::<2, f64>(values);
        for two in twos {
            let (y, ok) = lanes(f64x2(two[0], two[1]));
            *two = if ok {
                [lane::<0>(y), lane::<1>(y)]
            } else {
                two.map(&library)
            };
        }
        for v in last {
            *v = library(*v);
        }
    }

    /// A constant for both lanes. Browsers build a vector constant anew wherever it is used, also
    /// inside a loop, which took more time than the arithmetic. The compiler does not know the
    /// value of this one, so it is made once and kept.
    #[inline(always)]
    fn all(value: f64) -> v128 {
        f64x2_splat(black_box(value))
    }

    #[inline(always)]
    fn all_bits(bits: u64) -> v128 {
        all(f64::from_bits(bits))
    }

    /// The number whose upper half is `upper` and whose lower half is 0: the library tells ranges
    /// apart by the upper half.
    #[inline(always)]
    fn upper(upper: u64) -> v128 {
        all_bits(upper << 32)
    }

    /// `x * (a + b)`, one step of the library's nested products.
    #[inline(always)]
    fn step(x: v128, a: v128, b: v128) -> v128 {
        mul(x, add(a, b))
    }

    const LN2_HI: u64 = 0x3fe6_2e42_fee0_0000;
    const LN2_LO: u64 = 0x3dea_39ef_3579_3c76;
    /// 2^52, whose last bits count ones.
    const ONES: f64 = 4_503_599_627_370_496.0;

    struct Exp {
        /// From here on the library checks for results that are too large or too small.
        far: v128,
        sign: v128,
        half: v128,
        one: v128,
        two: v128,
        inv_ln2: v128,
        ln2_hi: v128,
        ln2_lo: v128,
        /// From here on `k` is not 0, and not 1 or -1.
        k_is_one: v128,
        k_is_more: v128,
        p: [v128; 5],
        bias: v128,
        tiny: v128,
    }

    impl Exp {
        #[inline(always)]
        fn new() -> Self {
            Self {
                far: upper(0x4086_232b),
                sign: all(-0.0),
                half: all(0.5),
                one: all(1.0),
                two: all(2.0),
                inv_ln2: all_bits(0x3ff7_1547_652b_82fe),
                ln2_hi: all_bits(LN2_HI),
                ln2_lo: all_bits(LN2_LO),
                k_is_one: upper(0x3fd6_2e43),
                k_is_more: upper(0x3ff0_a2b2),
                p: [
                    all_bits(0x3fc5_5555_5555_553e),
                    all_bits(0xbf66_c16c_16be_bd93),
                    all_bits(0x3f11_566a_af25_de2c),
                    all_bits(0xbebb_bd41_c5d2_6bf1),
                    all_bits(0x3e66_3769_72be_a4d0),
                ],
                bias: all(ONES + 1023.0),
                tiny: upper(0x3e30_0001),
            }
        }

        /// All but `x` beyond 708.39 on either side and a NaN.
        #[inline(always)]
        fn exp(&self, x: v128) -> (v128, bool) {
            let size = abs(x);
            let ok = both(lt(size, self.far));
            // x = k ln2 + r, with k = 0 up to ln2 / 2 and k = 1 or -1 up to 3 ln2 / 2
            let sign = and(x, self.sign);
            let k = trunc(add(mul(self.inv_ln2, x), or(self.half, sign)));
            let k = select(k, or(self.one, sign), ge(size, self.k_is_more));
            let k = and(k, ge(size, self.k_is_one));
            let hi = sub(x, mul(k, self.ln2_hi));
            let lo = mul(k, self.ln2_lo);
            let r = sub(hi, lo);
            let rr = mul(r, r);
            let [p1, p2, p3, p4, p5] = self.p;
            let p = step(rr, p3, step(rr, p4, mul(rr, p5)));
            let c = sub(r, step(rr, p1, step(rr, p2, p)));
            let y = sub(div(mul(r, c), sub(self.two, c)), lo);
            let y = add(self.one, add(y, hi));
            // 2^k from the last bits of k + 1023 + 2^52
            let y = mul(y, left(add(k, self.bias), 52));
            let tiny = lt(size, self.tiny);
            (select(add(self.one, x), y, tiny), ok)
        }
    }

    struct Ln {
        smallest: v128,
        infinity: v128,
        /// `1.0` and the upper half of `sqrt(1/2)`, and the difference of their bits.
        one: v128,
        root: v128,
        to_root: v128,
        fraction: v128,
        ones: v128,
        bias: v128,
        half: v128,
        two: v128,
        l: [v128; 7],
        ln2_hi: v128,
        ln2_lo: v128,
    }

    impl Ln {
        #[inline(always)]
        fn new() -> Self {
            Self {
                smallest: all(f64::MIN_POSITIVE),
                infinity: all(f64::INFINITY),
                one: all(1.0),
                root: upper(0x3fe6_a09e),
                to_root: upper(0x3ff0_0000 - 0x3fe6_a09e),
                fraction: all_bits((1 << 52) - 1),
                ones: all(ONES),
                bias: all(ONES + 1023.0),
                half: all(0.5),
                two: all(2.0),
                l: [
                    all_bits(0x3fe5_5555_5555_5593),
                    all_bits(0x3fd9_9999_9997_fa04),
                    all_bits(0x3fd2_4924_9422_9359),
                    all_bits(0x3fcc_71c5_1d8e_78af),
                    all_bits(0x3fc7_4664_96cb_03de),
                    all_bits(0x3fc3_9a09_d078_c69f),
                    all_bits(0x3fc2_f112_df3e_5244),
                ],
                ln2_hi: all_bits(LN2_HI),
                ln2_lo: all_bits(LN2_LO),
            }
        }

        /// The part that `ln` and `ln_1p` share: `ln(1 + f) + k ln2 + lost`.
        #[inline(always)]
        fn sum(&self, f: v128, k: v128, lost: Option<v128>) -> v128 {
            let [l1, l2, l3, l4, l5, l6, l7] = self.l;
            let half_square = mul(mul(self.half, f), f);
            let s = div(f, add(self.two, f));
            let z = mul(s, s);
            let w = mul(z, z);
            let even = step(w, l2, step(w, l4, mul(w, l6)));
            let odd = step(w, l3, step(w, l5, mul(w, l7)));
            let r = add(step(z, l1, odd), even);
            let low = mul(k, self.ln2_lo);
            let low = lost.map_or(low, |lost| add(low, lost));
            let sum = add(mul(s, add(half_square, r)), low);
            add(add(sub(sum, half_square), f), mul(k, self.ln2_hi))
        }

        /// `x = 2^k m` with `m` from `sqrt(1/2)` to `sqrt(2)`: `k` and `m`, for a normal `x`.
        #[inline(always)]
        fn split(&self, x: v128) -> (v128, v128) {
            let shifted = add_bits(x, self.to_root);
            let k = sub(or(right(shifted, 52), self.ones), self.bias);
            (k, add_bits(and(shifted, self.fraction), self.root))
        }

        /// All but zero, negative, subnormal, infinite and NaN.
        #[inline(always)]
        fn ln(&self, x: v128) -> (v128, bool) {
            let ok = both(and(ge(x, self.smallest), lt(x, self.infinity)));
            let (k, m) = self.split(x);
            (self.sum(sub(m, self.one), k, None), ok)
        }

        /// All but `x <= -1`, infinite and NaN.
        #[inline(always)]
        fn ln_1p(&self, near: &Near, x: v128) -> (v128, bool) {
            let ok = both(and(ge(x, near.lowest), lt(x, self.infinity)));
            let u = add(self.one, x);
            let (k, m) = self.split(u);
            // What rounding took from 1 + x, for k below 54.
            let lost = select(
                sub(self.one, sub(u, x)),
                sub(x, sub(u, self.one)),
                ge(k, self.two),
            );
            let lost = and(div(lost, u), lt(k, near.bits));
            // Near 0: k = 0 and f = x.
            let is_near = and(lt(x, near.high), ge(x, near.low));
            let f = select(x, sub(m, self.one), is_near);
            let k = select(near.zero, k, is_near);
            let lost = select(near.zero, lost, is_near);
            let y = self.sum(f, k, Some(lost));
            (select(x, y, lt(abs(x), near.tiny)), ok)
        }
    }

    /// What `ln_1p` needs besides [`Ln`].
    struct Near {
        /// The number after -1.
        lowest: v128,
        low: v128,
        high: v128,
        tiny: v128,
        bits: v128,
        zero: v128,
    }

    impl Near {
        #[inline(always)]
        fn new() -> Self {
            Self {
                lowest: all_bits(0xbfef_ffff_ffff_ffff),
                low: all_bits(0xbfd2_bec4_ffff_ffff),
                high: upper(0x3fda_827a),
                tiny: upper(0x3ca0_0000),
                bits: all(54.0),
                zero: all(0.0),
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod lanes {
    use super::{EXP_TABLE, Function, LN_TABLE, TELLING};
    use pulp::x86::V3;
    use pulp::{NullaryFnOnce, cast};
    use std::arch::x86_64::{
        __m128i, __m256d, __m256i, _CMP_EQ_OQ, _CMP_GE_OQ, _CMP_GT_OQ, _CMP_LE_OQ, _CMP_LT_OQ,
        _CMP_NEQ_OQ, _MM_FROUND_NO_EXC, _MM_FROUND_TO_ZERO,
    };
    use std::sync::OnceLock;

    /// Four values at a time on a processor with AVX2 and FMA.
    #[derive(Clone, Copy)]
    pub(super) struct Lanes {
        v3: V3,
        /// Whether products and sums are fused, as in most builds of the C library, or not.
        fused: bool,
    }

    impl Lanes {
        /// The lanes that give the bits of the C library for `function`, if any do.
        #[inline]
        pub(super) fn with_bits_of_library(function: Function) -> Option<Self> {
            static LANES: [OnceLock<Option<Lanes>>; 4] = [const { OnceLock::new() }; 4];
            *LANES[function as usize].get_or_init(|| {
                let v3 = V3::try_new()?;
                let forms = [true, false].map(|fused| Self { v3, fused });
                forms
                    .into_iter()
                    .find(|lanes| lanes.agrees_with_library(function))
            })
        }

        /// Compares 3,072 values of every size the formulas tell apart, and those of [`TELLING`].
        fn agrees_with_library(self, function: Function) -> bool {
            let same = |values: &mut [f64]| {
                let mut library = values.to_vec();
                function.apply_library(&mut library);
                self.apply(function, values);
                let same =
                    |(a, b): (&f64, &f64)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
                values.iter().zip(&library).all(same)
            };
            let mut state = 0_u64;
            let mut sizes = 0..6;
            let telling = TELLING[function as usize]
                .iter()
                .map(|&v| f64::from_bits(v));
            same(&mut telling.collect::<Vec<_>>())
                && sizes.all(|size| {
                    same(&mut std::array::from_fn::<f64, 512, _>(|_| {
                        // splitmix64
                        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                        let z = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                        let unit = ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64;
                        match size {
                            0 => unit,
                            1 => -unit,
                            2 => 0.9 + 0.2 * unit,
                            3 => 40.0 * unit - 20.0,
                            4 => 700.0 * unit,
                            _ => unit * unit * 1e-6,
                        }
                    }))
                })
        }

        pub(super) fn apply(self, function: Function, values: &mut [f64]) {
            if self.fused {
                self.v3
                    .vectorize(Apply(Formulas::<true>(self.v3), function, values));
            } else {
                self.v3
                    .vectorize(Apply(Formulas::<false>(self.v3), function, values));
            }
        }
    }

    #[derive(Clone, Copy)]
    struct Formulas<const FUSED: bool>(V3);

    struct Apply<'a, const FUSED: bool>(Formulas<FUSED>, Function, &'a mut [f64]);

    impl<const FUSED: bool> NullaryFnOnce for Apply<'_, FUSED> {
        type Output = ();

        #[inline(always)]
        fn call(self) {
            let Self(lanes, function, values) = self;
            match function {
                Function::Exp => in_fours(values, |x| lanes.exp(x), f64::exp),
                Function::Ln => in_fours(values, |x| lanes.ln(x), f64::ln),
                Function::Ln1p => in_fours(values, |x| lanes.ln_1p(x), f64::ln_1p),
                Function::ExpM1 => in_fours(values, |x| lanes.exp_m1(x), f64::exp_m1),
            }
        }
    }

    /// `lanes` gives four results and the bits of those it has no answer for; `library` computes
    /// these and the last values.
    #[inline(always)]
    fn in_fours(
        values: &mut [f64],
        lanes: impl Fn(__m256d) -> (__m256d, i32),
        library: impl Fn(f64) -> f64,
    ) {
        let (fours, last) = pulp::as_arrays_mut::<4, f64>(values);
        for four in fours {
            let (y, left) = lanes(cast(*four));
            let y: [f64; 4] = cast(y);
            if left == 0 {
                *four = y;
                continue;
            }
            for (i, v) in four.iter_mut().enumerate() {
                *v = if left >> i & 1 == 1 {
                    library(*v)
                } else {
                    y[i]
                };
            }
        }
        for v in last {
            *v = library(*v);
        }
    }

    #[inline(always)]
    fn bits(v: u64) -> f64 {
        f64::from_bits(v)
    }

    impl<const FUSED: bool> Formulas<FUSED> {
        #[inline(always)]
        fn all(self, v: f64) -> __m256d {
            self.0.avx._mm256_set1_pd(v)
        }
        #[inline(always)]
        fn all_bits(self, v: u64) -> __m256i {
            self.0.avx._mm256_set1_epi64x(v.cast_signed())
        }
        #[inline(always)]
        fn add(self, a: __m256d, b: __m256d) -> __m256d {
            self.0.avx._mm256_add_pd(a, b)
        }
        #[inline(always)]
        fn sub(self, a: __m256d, b: __m256d) -> __m256d {
            self.0.avx._mm256_sub_pd(a, b)
        }
        #[inline(always)]
        fn mul(self, a: __m256d, b: __m256d) -> __m256d {
            self.0.avx._mm256_mul_pd(a, b)
        }
        #[inline(always)]
        fn div(self, a: __m256d, b: __m256d) -> __m256d {
            self.0.avx._mm256_div_pd(a, b)
        }
        #[inline(always)]
        fn negate(self, a: __m256d) -> __m256d {
            self.0.avx._mm256_xor_pd(a, self.all(-0.0))
        }
        /// `a * b + c`, rounded once if fused.
        #[inline(always)]
        fn mul_add(self, a: __m256d, b: __m256d, c: __m256d) -> __m256d {
            if FUSED {
                self.0.fma._mm256_fmadd_pd(a, b, c)
            } else {
                self.add(self.mul(a, b), c)
            }
        }
        #[inline(always)]
        fn and(self, a: __m256d, b: __m256d) -> __m256d {
            self.0.avx._mm256_and_pd(a, b)
        }
        #[inline(always)]
        fn and_bits(self, a: __m256i, b: u64) -> __m256i {
            self.0.avx2._mm256_and_si256(a, self.all_bits(b))
        }
        /// `a` where `mask` is not set, else 0.
        #[inline(always)]
        fn unless(self, mask: __m256d, a: __m256d) -> __m256d {
            self.0.avx._mm256_andnot_pd(mask, a)
        }
        #[inline(always)]
        fn abs(self, a: __m256d) -> __m256d {
            self.unless(self.all(-0.0), a)
        }
        #[inline(always)]
        fn compare<const HOW: i32>(self, a: __m256d, b: f64) -> __m256d {
            self.0.avx._mm256_cmp_pd::<HOW>(a, self.all(b))
        }
        /// The lanes with `low <= x < high`; none for a NaN.
        #[inline(always)]
        fn within(self, x: __m256d, low: f64, high: f64) -> __m256d {
            self.and(
                self.compare::<_CMP_GE_OQ>(x, low),
                self.compare::<_CMP_LT_OQ>(x, high),
            )
        }
        #[inline(always)]
        fn select(self, mask: __m256d, yes: __m256d, no: __m256d) -> __m256d {
            self.0.avx._mm256_blendv_pd(no, yes, mask)
        }
        /// One bit for each lane that is set in `mask`.
        #[inline(always)]
        fn lanes_of(self, mask: __m256d) -> i32 {
            self.0.avx._mm256_movemask_pd(mask)
        }
        /// The exponent field and sign of each lane, less `bias`, as a number.
        #[inline(always)]
        fn exponent(self, v: __m256i, bias: __m256i) -> __m256d {
            let v = self.0.avx2._mm256_srai_epi32::<20>(v);
            let v = self.0.avx2._mm256_sub_epi32(v, bias);
            let upper_halves = self.0.avx._mm256_setr_epi32(1, 3, 5, 7, 1, 3, 5, 7);
            let v = self.0.avx2._mm256_permutevar8x32_epi32(v, upper_halves);
            self.0
                .avx
                ._mm256_cvtepi32_pd(self.0.avx._mm256_castsi256_si128(v))
        }
        /// Both columns of the rows that the lowest 7 bits of each lane name.
        #[inline(always)]
        fn rows(self, table: &[[u64; 2]; 128], at: __m256i) -> (__m256i, __m256i) {
            let at: [u64; 4] = cast(at);
            let row = |lane: usize| -> __m128i { cast(table[(at[lane] & 127) as usize]) };
            let (avx, avx2) = (self.0.avx, self.0.avx2);
            let even = avx._mm256_setr_m128i(row(0), row(2));
            let odd = avx._mm256_setr_m128i(row(1), row(3));
            let first = avx2._mm256_unpacklo_epi64(even, odd);
            (first, avx2._mm256_unpackhi_epi64(even, odd))
        }

        /// `e^x`, and the lanes left to the library: 512 and more on either side, where it rounds in
        /// another way, up to the numbers whose result is exactly 0.
        #[inline(always)]
        fn exp(self, x: __m256d) -> (__m256d, i32) {
            const INV_LN2_N: u64 = 0x4067_1547_652b_82fe;
            const NEG_LN2_HI_N: u64 = 0xbf76_2e42_fefa_0000;
            const NEG_LN2_LO_N: u64 = 0xbd0c_f79a_bc9e_3b3a;
            const C2: u64 = 0x3fdf_ffff_ffff_fdbd;
            const C3: u64 = 0x3fc5_5555_5555_543c;
            const C4: u64 = 0x3fa5_5555_cf17_2b91;
            const C5: u64 = 0x3f81_1111_67a4_d017;
            const SHIFT: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52
            let c = |v: u64| self.all(bits(v));
            // x = k ln2 / 128 + r
            let shifted = self.mul_add(c(INV_LN2_N), x, self.all(SHIFT));
            let k: __m256i = cast(shifted);
            let kd = self.sub(shifted, self.all(SHIFT));
            let r = self.mul_add(kd, c(NEG_LN2_HI_N), x);
            let r = self.mul_add(kd, c(NEG_LN2_LO_N), r);
            let (tail, scale) = self.rows(&EXP_TABLE, k);
            let k = self.0.avx2._mm256_slli_epi64::<45>(k);
            let scale: __m256d = cast(self.0.avx2._mm256_add_epi64(scale, k));
            let r2 = self.mul(r, r);
            let low = self.mul_add(r, c(C3), c(C2));
            let high = self.mul_add(r, c(C5), c(C4));
            let t = self.mul_add(r2, low, self.add(cast(tail), r));
            let t = self.mul_add(self.mul(r2, r2), high, t);
            let y = self.mul_add(scale, t, scale);
            let zero = self.compare::<_CMP_LE_OQ>(x, -746.0);
            let ok = self.0.avx._mm256_or_pd(self.within(x, -511.0, 512.0), zero);
            (self.unless(zero, y), self.lanes_of(ok) ^ 15)
        }

        /// `ln x`, and the lanes left to the library (zero, negative, subnormal, infinite).
        #[inline(always)]
        fn ln(self, x: __m256d) -> (__m256d, i32) {
            const LN2_HI: u64 = 0x3fe6_2e42_fefa_3800;
            const LN2_LO: u64 = 0x3d2e_f357_93c7_6730;
            const A0: u64 = 0xbfe0_0000_0000_0001;
            const A1: u64 = 0x3fd5_5555_5551_305b;
            const A2: u64 = 0xbfcf_ffff_ffeb_4590;
            const A3: u64 = 0x3fc9_99b3_24f1_0111;
            const A4: u64 = 0xbfc5_5575_e506_c89f;
            const NEAR_ONE_TO: u64 = 0x3ff1_0900_0000_0000;
            let c = |v: u64| self.all(bits(v));
            // x = 2^k z and z = (1 + r) / invc
            let ix: __m256i = cast(x);
            let from = self
                .0
                .avx2
                ._mm256_sub_epi64(ix, self.all_bits(0x3fe6_0000_0000_0000));
            let at = self.0.avx2._mm256_srli_epi64::<45>(from);
            let (invc, logc) = self.rows(&LN_TABLE, at);
            let k = self.exponent(from, self.all_bits(0));
            let z = self
                .0
                .avx2
                ._mm256_sub_epi64(ix, self.and_bits(from, 0xfff0_0000_0000_0000));
            let r = self.mul_add(cast(z), cast(invc), self.all(-1.0));
            let w = self.mul_add(k, c(LN2_HI), cast(logc));
            let hi = self.add(w, r);
            let lo = self.mul_add(k, c(LN2_LO), self.add(self.sub(w, hi), r));
            let r2 = self.mul(r, r);
            let low = self.mul_add(r, c(A2), c(A1));
            let high = self.mul_add(r, c(A4), c(A3));
            let y = self.mul_add(r2, c(A0), lo);
            let y = self.mul_add(self.mul(r, r2), self.mul_add(r2, high, low), y);
            let mut y = self.add(y, hi);
            let near = self.within(x, 0.9375, bits(NEAR_ONE_TO));
            if self.lanes_of(near) != 0 {
                y = self.select(near, self.ln_near_one(x), y);
            }
            let ok = self.within(x, f64::MIN_POSITIVE, f64::INFINITY);
            (y, self.lanes_of(ok) ^ 15)
        }

        #[inline(always)]
        fn ln_near_one(self, x: __m256d) -> __m256d {
            const B: [u64; 11] = [
                0xbfe0_0000_0000_0000,
                0x3fd5_5555_5555_5577,
                0xbfcf_ffff_ffff_fdcb,
                0x3fc9_9999_9995_dd0c,
                0xbfc5_5555_5567_45a7,
                0x3fc2_4924_a344_de30,
                0xbfbf_ffff_a442_3d65,
                0x3fbc_7184_282a_d6ca,
                0xbfb9_99eb_43b0_68ff,
                0x3fb7_8182_f7af_d085,
                0xbfb5_5213_75d1_45cd,
            ];
            let b = |i: usize| self.all(bits(B[i]));
            let r = self.sub(x, self.all(1.0));
            let r2 = self.mul(r, r);
            let r3 = self.mul(r, r2);
            let three = |i| self.mul_add(r2, b(i + 2), self.mul_add(r, b(i + 1), b(i)));
            let y = self.mul_add(r3, b(10), three(7));
            let y = self.mul_add(r3, y, three(4));
            let y = self.mul_add(r3, y, three(1));
            // r - r^2 / 2 in two parts
            let w = self.mul(r, self.all(134_217_728.0)); // 2^27
            let r_hi = self.sub(self.add(r, w), w);
            let r_lo = self.sub(r, r_hi);
            let w = self.mul(self.mul(r_hi, r_hi), b(0));
            let hi = self.add(r, w);
            let lo = self.add(self.sub(r, hi), w);
            let lo = self.mul_add(self.mul(b(0), r_lo), self.add(r_hi, r), lo);
            self.add(self.mul_add(r3, y, lo), hi)
        }

        /// `ln(1 + x)`, and the lanes left to the library: `x <= -1`, `x >= 2^53`, and those where
        /// `1 + x` is within a few millionths of a power of two, `x` close to 0 excepted.
        #[inline(always)]
        fn ln_1p(self, x: __m256d) -> (__m256d, i32) {
            const LN2_HI: u64 = 0x3fe6_2e42_fee0_0000;
            const LN2_LO: u64 = 0x3dea_39ef_3579_3c76;
            const L1: u64 = 0x3fe5_5555_5555_5593;
            const L2: u64 = 0x3fd9_9999_9997_fa04;
            const L3: u64 = 0x3fd2_4924_9422_9359;
            const L4: u64 = 0x3fcc_71c5_1d8e_78af;
            const L5: u64 = 0x3fc7_4664_96cb_03de;
            const L6: u64 = 0x3fc3_9a09_d078_c69f;
            const L7: u64 = 0x3fc2_f112_df3e_5244;
            // The library tells ranges apart by the upper half of a value.
            const CLOSE_FROM: u64 = 0xbfd2_bec3_ffff_ffff; // -0.2929
            const CLOSE_TO: u64 = 0x3fda_827a_0000_0000; // 0.4142
            const BELOW_SQRT_2: u64 = 0x0006_a09d_ffff_ffff;
            const ONE: u64 = 0x3ff0_0000_0000_0000;
            const EXPONENT_STEP: u64 = 1 << 52;
            let c = |v: u64| self.all(bits(v));
            let (one, half) = (self.all(1.0), self.all(0.5));
            let avx2 = self.0.avx2;

            // 1 + x = 2^k (1 + f), with 1 + f from sqrt(1/2) to sqrt(2). `lost` puts back what
            // rounding took from 1 + x; the library does without it if k = 0.
            let u = self.add(one, x);
            let fraction = self.and_bits(cast(u), EXPONENT_STEP - 1);
            let upper = avx2._mm256_cmpgt_epi64(fraction, self.all_bits(BELOW_SQRT_2));
            let bias = avx2._mm256_add_epi32(self.0.avx._mm256_set1_epi32(1023), upper);
            let k = self.exponent(cast(u), bias);
            let one_or_half = self.and_bits(upper, EXPONENT_STEP);
            let one_or_half = avx2._mm256_sub_epi64(self.all_bits(ONE), one_or_half);
            let f = self.sub(cast(avx2._mm256_or_si256(fraction, one_or_half)), one);
            let lost = self.select(
                self.compare::<_CMP_GE_OQ>(u, 2.0),
                self.sub(one, self.sub(u, x)),
                self.sub(x, self.sub(u, one)),
            );
            let lost = self.and(self.div(lost, u), self.compare::<_CMP_NEQ_OQ>(k, 0.0));
            // For so small an f the library has another formula.
            let short = self.compare::<_CMP_LT_OQ>(self.abs(f), 1.0 / 524_288.0);

            // Close to 0: f = x, k = 0.
            let close = self.within(x, bits(CLOSE_FROM), bits(CLOSE_TO));
            let short = self.unless(close, short);
            let f = self.select(close, x, f);
            let k = self.unless(close, k);
            let lost = self.unless(close, lost);

            let half_square = self.mul(self.mul(half, f), f);
            let s = self.div(f, self.add(self.all(2.0), f));
            let z = self.mul(s, s);
            let z2 = self.mul(z, z);
            let z4 = self.mul(z2, z2);
            let z6 = self.mul(z2, z4);
            let r2 = self.mul_add(c(L3), z, c(L2));
            let r3 = self.mul_add(c(L5), z, c(L4));
            let r4 = self.mul_add(c(L7), z, c(L6));
            let r = self.mul_add(z, c(L1), self.mul(z2, r2));
            let r = self.mul_add(z6, r4, self.mul_add(z4, r3, r));
            let p = self.mul(s, self.add(half_square, r));
            // With k = 0 and lost = 0 this is f - (half_square - p), bit for bit.
            let low = self.add(self.mul_add(k, c(LN2_LO), lost), p);
            let rest = self.sub(self.sub(half_square, low), f);
            let y = self.mul_add(k, c(LN2_HI), self.negate(rest));

            // Below 2^-29: x - x^2 / 2.
            let tiny = self.compare::<_CMP_LT_OQ>(self.abs(x), 1.0 / 536_870_912.0);
            let y_tiny = self.mul_add(self.negate(self.mul(x, x)), half, x);
            let y = self.select(tiny, y_tiny, y);
            let ok = self.and(
                self.compare::<_CMP_GT_OQ>(x, -1.0),
                self.compare::<_CMP_LT_OQ>(x, 9_007_199_254_740_992.0), // 2^53
            );
            (y, (self.lanes_of(ok) ^ 15) | self.lanes_of(short))
        }

        /// `e^x - 1`, and the lanes left to the library: `|x|` below `2^-54` and from 38.8 on.
        #[inline(always)]
        fn exp_m1(self, x: __m256d) -> (__m256d, i32) {
            const LN2_HI: u64 = 0x3fe6_2e42_fee0_0000;
            const LN2_LO: u64 = 0x3dea_39ef_3579_3c76;
            const INV_LN2: u64 = 0x3ff7_1547_652b_82fe;
            const Q1: u64 = 0xbfa1_1111_1111_10f4;
            const Q2: u64 = 0x3f5a_01a0_19fe_5585;
            const Q3: u64 = 0xbf14_ce19_9eaa_dbb7;
            const Q4: u64 = 0x3ed0_cfca_86e6_5239;
            const Q5: u64 = 0xbe8a_fdb7_6e09_c32d;
            // The library tells ranges apart by the upper half of a value: this is ln(2) / 2.
            const UP_TO_HALF: u64 = 0x3fd6_2e43_0000_0000;
            const FROM: u64 = 0x3c90_0000_0000_0000;
            const SHIFT: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52
            let c = |v: u64| self.all(bits(v));
            let (one, half) = (self.all(1.0), self.all(0.5));
            let (avx, avx2) = (self.0.avx, self.0.avx2);
            let size = self.abs(x);

            // x = k ln2 + r, and `lost` is what rounding took from r
            let signed_half = avx._mm256_or_pd(half, self.and(x, self.all(-0.0)));
            let k = self.mul_add(c(INV_LN2), x, signed_half);
            let k = avx._mm256_round_pd::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(k);
            let k = self.unless(self.compare::<_CMP_LT_OQ>(size, bits(UP_TO_HALF)), k);
            let hi = self.sub(x, self.mul(k, c(LN2_HI)));
            let lo = self.mul(k, c(LN2_LO));
            let r = self.sub(hi, lo);
            let lost = self.sub(self.sub(hi, r), lo);

            let half_r = self.mul(half, r);
            let square = self.mul(r, half_r);
            let square2 = self.mul(square, square);
            let square4 = self.mul(square2, square2);
            let r1 = self.mul_add(square, c(Q1), one);
            let r2 = self.mul_add(square, c(Q3), c(Q2));
            let r3 = self.mul_add(square, c(Q5), c(Q4));
            let r1 = self.mul_add(square4, r3, self.mul_add(square2, r2, r1));
            let t = self.mul_add(self.negate(r1), half_r, self.all(3.0));
            let below = self.mul_add(self.negate(r), t, self.all(6.0));
            let e = self.mul(square, self.div(self.sub(r1, t), below));

            // k = 0
            let y_0 = self.sub(r, self.mul_add(r, e, self.negate(square)));
            let e = self.mul_add(r, self.sub(e, lost), self.negate(lost));
            let e = self.sub(e, square);
            let rest = self.sub(r, e);
            // 2^k and 2^-k
            let power = |k: __m256d| -> __m256d {
                let k: __m256i = cast(self.add(k, self.all(SHIFT)));
                let k = avx2._mm256_add_epi64(k, self.all_bits(1023));
                cast(avx2._mm256_slli_epi64::<52>(k))
            };
            let (up, down) = (power(k), power(self.negate(k)));
            let e_less_r = self.sub(e, r);
            // k <= -2, then 2 <= k < 20 and 20 <= k
            let y = self.sub(self.mul(self.sub(one, e_less_r), up), one);
            let middle = self.mul(self.sub(self.sub(one, down), e_less_r), up);
            let y = self.select(self.compare::<_CMP_GE_OQ>(k, 2.0), middle, y);
            let high = self.mul(self.add(self.sub(r, self.add(e, down)), one), up);
            let y = self.select(self.compare::<_CMP_GE_OQ>(k, 20.0), high, y);
            // k = 1
            let above = self.add(one, self.mul(self.all(2.0), rest));
            let under = self.mul(self.all(-2.0), self.sub(e, self.add(r, half)));
            let y_1 = self.select(self.compare::<_CMP_LT_OQ>(r, -0.25), under, above);
            let y = self.select(self.compare::<_CMP_EQ_OQ>(k, 1.0), y_1, y);
            // k = -1
            let y_minus_1 = self.sub(self.mul(half, rest), half);
            let y = self.select(self.compare::<_CMP_EQ_OQ>(k, -1.0), y_minus_1, y);
            let y = self.select(self.compare::<_CMP_EQ_OQ>(k, 0.0), y_0, y);
            (y, self.lanes_of(self.within(size, bits(FROM), 38.8)) ^ 15)
        }
    }
}

/// For `i` in `0..128` the bits of `2^(i / 128)`: what rounding took from it, and itself less `i << 45`.
#[cfg(target_arch = "x86_64")]
#[rustfmt::skip]
static EXP_TABLE: [[u64; 2]; 128] = [
    [0x0000_0000_0000_0000, 0x3ff0_0000_0000_0000], [0x3c9b_3b4f_1a88_bf6e, 0x3fef_f63d_a9fb_3335],
    [0xbc71_6013_9cd8_dc5d, 0x3fef_ec9a_3e77_8061], [0xbc90_5e7a_1087_66d1, 0x3fef_e315_e86e_7f85],
    [0x3c8c_d252_3567_f613, 0x3fef_d9b0_d315_8574], [0xbc8b_ce80_23f9_8efa, 0x3fef_d06b_29dd_f6de],
    [0x3c60_f74e_61e6_c861, 0x3fef_c745_1875_9bc8], [0x3c90_a3e4_5b33_d399, 0x3fef_be3e_cac6_f383],
    [0x3c97_9aa6_5d83_7b6d, 0x3fef_b558_6cf9_890f], [0x3c8e_b51a_92fd_effc, 0x3fef_ac92_2b72_47f7],
    [0x3c3e_be3d_702f_9cd1, 0x3fef_a3ec_32d3_d1a2], [0xbc6a_0334_8990_6e0b, 0x3fef_9b66_affe_d31b],
    [0xbc95_5652_2a2f_bd0e, 0x3fef_9301_d012_5b51], [0xbc50_80ef_8c4e_ea55, 0x3fef_8abd_c06c_31cc],
    [0xbc91_c923_b9d5_f416, 0x3fef_829a_aea9_2de0], [0x3c80_d3e3_e95c_55af, 0x3fef_7a98_c8a5_8e51],
    [0xbc80_1b15_eaa5_9348, 0x3fef_72b8_3c7d_517b], [0xbc8f_1ff0_55de_323d, 0x3fef_6af9_388c_8dea],
    [0x3c8b_898c_3f13_53bf, 0x3fef_635b_eb6f_cb75], [0xbc96_d99c_7611_eb26, 0x3fef_5be0_8404_5cd4],
    [0x3c9a_ecf7_3e3a_2f60, 0x3fef_5487_3168_b9aa], [0xbc8f_e782_cb86_389d, 0x3fef_4d50_22fc_d91d],
    [0x3c8a_6f41_44a6_c38d, 0x3fef_463b_8862_8cd6], [0x3c80_7a05_b0e4_047d, 0x3fef_3f49_917d_dc96],
    [0x3c96_8efd_e3a8_a894, 0x3fef_387a_6e75_6238], [0x3c87_5e18_f274_487d, 0x3fef_31ce_4fb2_a63f],
    [0x3c80_472b_981f_e7f2, 0x3fef_2b45_65e2_7cdd], [0xbc96_b87b_3f71_085e, 0x3fef_24df_e1f5_6381],
    [0x3c82_f7e1_6d09_ab31, 0x3fef_1e9d_f51f_dee1], [0xbc3d_219b_1a6f_bffa, 0x3fef_187f_d0da_d990],
    [0x3c8b_3782_720c_0ab4, 0x3fef_1285_a6e4_030b], [0x3c6e_1492_89ce_cb8f, 0x3fef_0caf_a93e_2f56],
    [0x3c83_4d75_4db0_abb6, 0x3fef_06fe_0a31_b715], [0x3c86_4201_e2ac_744c, 0x3fef_0170_fc4c_d831],
    [0x3c8f_dd39_5dd3_f84a, 0x3fee_fc08_b264_16ff], [0xbc86_a380_3b8e_5b04, 0x3fee_f6c5_5f92_9ff1],
    [0xbc92_4aed_cc4b_5068, 0x3fee_f1a7_373a_a9cb], [0xbc99_07f8_1b51_2d8e, 0x3fee_ecae_6d05_d866],
    [0xbc71_d1e8_3e94_36d2, 0x3fee_e7db_34e5_9ff7], [0xbc99_1919_b3ce_1b15, 0x3fee_e32d_c313_a8e5],
    [0x3c85_9f48_a72a_4c6d, 0x3fee_dea6_4c12_3422], [0xbc93_1260_7a28_698a, 0x3fee_da45_04ac_801c],
    [0xbc58_a78f_4817_895b, 0x3fee_d60a_21f7_2e2a], [0xbc7c_2c9b_6749_9a1b, 0x3fee_d1f5_d950_a897],
    [0x3c43_63ed_60c2_ac11, 0x3fee_ce08_6061_892d], [0x3c96_6609_3b06_64ef, 0x3fee_ca41_ed1d_0057],
    [0x3c6e_cce1_daa1_0379, 0x3fee_c6a2_b5c1_3cd0], [0x3c93_ff8e_3f0f_1230, 0x3fee_c32a_f0d7_d3de],
    [0x3c76_90ce_bb7a_afb0, 0x3fee_bfda_d536_2a27], [0x3c93_1dbd_eb54_e077, 0x3fee_bcb2_99fd_dd0d],
    [0xbc8f_9434_0071_a38e, 0x3fee_b9b2_769d_2ca7], [0xbc87_decc_dc93_a349, 0x3fee_b6da_a2cf_6642],
    [0xbc78_dec6_bd0f_385f, 0x3fee_b42b_569d_4f82], [0xbc86_1246_ec7b_5cf6, 0x3fee_b1a4_ca5d_920f],
    [0x3c93_3505_18fd_d78e, 0x3fee_af47_36b5_27da], [0x3c7b_98b7_2f8a_9b05, 0x3fee_ad12_d497_c7fd],
    [0x3c90_63e1_e21c_5409, 0x3fee_ab07_dd48_5429], [0x3c34_c785_5019_c6ea, 0x3fee_a926_8a59_46b7],
    [0x3c94_32e6_2b64_c035, 0x3fee_a76f_15ad_2148], [0xbc8c_e44a_6199_769f, 0x3fee_a5e1_b976_dc09],
    [0xbc8c_33c5_3bef_4da8, 0x3fee_a47e_b03a_5585], [0xbc84_5378_892b_e9ae, 0x3fee_a346_34cc_c320],
    [0xbc93_cedd_7856_5858, 0x3fee_a238_8255_2225], [0x3c57_10aa_807e_1964, 0x3fee_a155_d44c_a973],
    [0xbc93_b3ef_bf5e_2228, 0x3fee_a09e_667f_3bcd], [0xbc6a_12ad_8734_b982, 0x3fee_a012_750b_dabf],
    [0xbc63_67ef_b86d_a9ee, 0x3fee_9fb2_3c65_1a2f], [0xbc80_dc3d_54e0_8851, 0x3fee_9f7d_f951_9484],
    [0xbc78_1f64_7e5a_3ecf, 0x3fee_9f75_e8ec_5f74], [0xbc86_ee4a_c08b_7db0, 0x3fee_9f9a_48a5_8174],
    [0xbc86_1932_1e55_e68a, 0x3fee_9feb_5642_67c9], [0x3c90_9ccb_5e09_d4d3, 0x3fee_a069_4fde_5d3f],
    [0xbc7b_32dc_b94d_a51d, 0x3fee_a114_73eb_0187], [0x3c94_ecfd_5467_c06b, 0x3fee_a1ed_0130_c132],
    [0x3c65_ebe1_abd6_6c55, 0x3fee_a2f3_36cf_4e62], [0xbc88_a1c5_2fb3_cf42, 0x3fee_a427_543e_1a12],
    [0xbc93_69b6_f13b_3734, 0x3fee_a589_994c_ce13], [0xbc80_5e84_3a19_ff1e, 0x3fee_a71a_4623_c7ad],
    [0xbc94_d450_d872_576e, 0x3fee_a8d9_9b44_92ed], [0x3c90_ad67_5b0e_8a00, 0x3fee_aac7_d98a_6699],
    [0x3c8d_b72f_c1f0_eab4, 0x3fee_ace5_422a_a0db], [0xbc65_b660_9cc5_e7ff, 0x3fee_af32_16b5_448c],
    [0x3c7b_f683_59f3_5f44, 0x3fee_b1ae_9915_7736], [0xbc93_091f_a71e_3d83, 0x3fee_b45b_0b91_ffc6],
    [0xbc5d_a9b8_8b6c_1e29, 0x3fee_b737_b0cd_c5e5], [0xbc6c_23f9_7c90_b959, 0x3fee_ba44_cbc8_520f],
    [0xbc92_4343_22f4_f9aa, 0x3fee_bd82_9fde_4e50], [0xbc85_ca6c_d766_8e4b, 0x3fee_c0f1_70ca_07ba],
    [0x3c71_affc_2b91_ce27, 0x3fee_c491_82a3_f090], [0x3c6d_d235_e10a_73bb, 0x3fee_c863_19e3_2323],
    [0xbc87_c504_2262_2263, 0x3fee_cc66_7b5d_e565], [0x3c8b_1c86_e3e2_31d5, 0x3fee_d09b_ec4a_2d33],
    [0xbc91_bbd1_d3bc_bb15, 0x3fee_d503_b23e_255d], [0x3c90_cc31_9cee_31d2, 0x3fee_d99e_1330_b358],
    [0x3c84_6984_6e73_5ab3, 0x3fee_de6b_5579_fdbf], [0xbc82_dfcd_978e_9db4, 0x3fee_e36b_bfd3_f37a],
    [0x3c8c_1a77_92cb_3387, 0x3fee_e89f_995a_d3ad], [0xbc90_7b8f_4ad1_d9fa, 0x3fee_ee07_298d_b666],
    [0xbc55_c3d9_56dc_aeba, 0x3fee_f3a2_b84f_15fb], [0xbc90_a40e_3da6_f640, 0x3fee_f972_8de5_593a],
    [0xbc68_d6f4_38ad_9334, 0x3fee_ff76_f2fb_5e47], [0xbc91_eee2_6b58_8a35, 0x3fef_05b0_30a1_064a],
    [0x3c74_ffd7_0a5f_ddcd, 0x3fef_0c1e_904b_c1d2], [0xbc91_bdfb_fa92_98ac, 0x3fef_12c2_5bd7_1e09],
    [0x3c73_6eae_30af_0cb3, 0x3fef_199b_dd85_529c], [0x3c8e_e332_5c9f_fd94, 0x3fef_20ab_5fff_d07a],
    [0x3c84_e08f_d109_59ac, 0x3fef_27f1_2e57_d14b], [0x3c63_cdaf_384e_1a67, 0x3fef_2f6d_9406_e7b5],
    [0x3c67_6b2c_6c92_1968, 0x3fef_3720_dcef_9069], [0xbc80_8a18_83cc_b5d2, 0x3fef_3f0b_555d_c3fa],
    [0xbc8f_ad5d_3fff_fa6f, 0x3fef_472d_4a07_897c], [0xbc90_0dae_3875_a949, 0x3fef_4f87_080d_89f2],
    [0x3c74_a385_a63d_07a7, 0x3fef_5818_dcfb_a487], [0xbc82_919e_2040_220f, 0x3fef_60e3_16c9_8398],
    [0x3c8e_5a50_d5c1_92ac, 0x3fef_69e6_03db_3285], [0x3c84_3a59_ac01_6b4b, 0x3fef_7321_f301_b460],
    [0xbc82_d521_07b4_3e1f, 0x3fef_7c97_337b_9b5f], [0xbc89_2ab9_3b47_0dc9, 0x3fef_8646_14f5_a129],
    [0x3c74_b604_603a_88d3, 0x3fef_902e_e78b_3ff6], [0x3c83_c5ec_519d_7271, 0x3fef_9a51_fbc7_4c83],
    [0xbc8f_f712_8fd3_91f0, 0x3fef_a4af_a2a4_90da], [0xbc8d_ae98_e223_747d, 0x3fef_af48_2d8e_67f1],
    [0x3c8e_c3bc_41aa_2008, 0x3fef_ba1b_ee61_5a27], [0x3c84_2b94_c3a9_eb32, 0x3fef_c52b_376b_ba97],
    [0x3c8a_64a9_31d1_85ee, 0x3fef_d076_5b6e_4540], [0xbc8e_37ba_e43b_e3ed, 0x3fef_dbfd_ad9c_be14],
    [0x3c77_893b_4d91_cd9d, 0x3fef_e7c1_819e_90d8], [0x3c53_05c1_4160_cc89, 0x3fef_f3c2_2b8f_71f1],
];

/// The bits of `1 / c` and `ln c` for a `c` in the middle of each of 128 intervals.
#[cfg(target_arch = "x86_64")]
#[rustfmt::skip]
static LN_TABLE: [[u64; 2]; 128] = [
    [0x3ff7_34f0_c3e0_de9f, 0xbfd7_cc7f_79e6_9000], [0x3ff7_1378_6a2c_e91f, 0xbfd7_6fee_c20d_0000],
    [0x3ff6_f260_08fa_b5a0, 0xbfd7_13e3_1351_e000], [0x3ff6_d1a6_1f13_8c7d, 0xbfd6_b85b_3828_7800],
    [0x3ff6_b149_0bc5_b4d1, 0xbfd6_5d55_9080_7800], [0x3ff6_9147_332f_0cba, 0xbfd6_02d0_7618_0000],
    [0x3ff6_719f_1822_4223, 0xbfd5_a8ca_8690_9000], [0x3ff6_524f_99a5_1ed9, 0xbfd5_4f43_5603_5000],
    [0x3ff6_3356_aa8f_24c4, 0xbfd4_f637_c36b_4000], [0x3ff6_14b3_6b9d_dc14, 0xbfd4_9da7_fda8_5000],
    [0x3ff5_f664_52c6_5c4c, 0xbfd4_4592_3989_a800], [0x3ff5_d867_b591_2c4f, 0xbfd3_edf4_39b0_b800],
    [0x3ff5_babc_cb5b_90de, 0xbfd3_96ce_448f_7000], [0x3ff5_9d61_f2d9_1a78, 0xbfd3_401e_17bd_a000],
    [0x3ff5_8056_1246_5687, 0xbfd2_e9e2_ef46_8000], [0x3ff5_6397_cee7_6bd3, 0xbfd2_941b_3830_e000],
    [0x3ff5_4725_e2a7_7f93, 0xbfd2_3ec5_8cda_8800], [0x3ff5_2aff_4206_4583, 0xbfd1_e9e1_2927_9000],
    [0x3ff5_0f22_dbb2_bddf, 0xbfd1_956d_2b48_f800], [0x3ff4_f38f_4734_ded7, 0xbfd1_4167_9ab9_f800],
    [0x3ff4_d843_cfde_2840, 0xbfd0_edd0_94ef_9800], [0x3ff4_bd3e_c078_a3c8, 0xbfd0_9aa5_18db_1000],
    [0x3ff4_a27f_c3e0_258a, 0xbfd0_47e6_5263_b800], [0x3ff4_8805_24d4_8434, 0xbfcf_eb22_4586_f000],
    [0x3ff4_6dce_1b19_2d0b, 0xbfcf_474a_7517_b000], [0x3ff4_53d9_d339_1854, 0xbfce_a444_3d10_3000],
    [0x3ff4_3a27_44b4_845a, 0xbfce_020d_44e9_b000], [0x3ff4_20b5_4115_f8fb, 0xbfcd_60a2_2977_f000],
    [0x3ff4_0782_da3e_f4b1, 0xbfcc_c001_0495_9000], [0x3ff3_ee8f_5d57_fe8f, 0xbfcc_2029_5689_1000],
    [0x3ff3_d5d9_a00b_4ce9, 0xbfcb_8117_8d81_1000], [0x3ff3_bd60_c010_c12b, 0xbfca_e2c9_ccd3_d000],
    [0x3ff3_a524_2b75_dab8, 0xbfca_4540_2e12_9000], [0x3ff3_8d22_cd9f_d002, 0xbfc9_a877_681d_f000],
    [0x3ff3_755b_c584_7a1c, 0xbfc9_0c6d_6948_3000], [0x3ff3_5dce_49ad_36e2, 0xbfc8_7120_a645_c000],
    [0x3ff3_4679_984d_d440, 0xbfc7_d68f_b414_3000], [0x3ff3_2f5c_ceff_cb24, 0xbfc7_3cb8_3c62_7000],
    [0x3ff3_1877_75a1_0d49, 0xbfc6_a39a_9b37_6000], [0x3ff3_01c8_373e_3990, 0xbfc6_0b31_54b7_a000],
    [0x3ff2_eb4e_bb95_f841, 0xbfc5_737d_7624_3000], [0x3ff2_d50a_0219_a9d1, 0xbfc4_dc7b_8fc2_3000],
    [0x3ff2_bef9_a8b7_fd2a, 0xbfc4_462c_51d2_0000], [0x3ff2_a91c_7a0c_1bab, 0xbfc3_b08a_bc83_0000],
    [0x3ff2_9372_6014_b530, 0xbfc3_1b99_6b49_0000], [0x3ff2_7dfa_5757_a1f5, 0xbfc2_8754_90a4_4000],
    [0x3ff2_68b3_9b1d_3bbf, 0xbfc1_f3b9_f879_a000], [0x3ff2_539d_838f_f5bd, 0xbfc1_60c8_252c_a000],
    [0x3ff2_3eb7_aac9_083b, 0xbfc0_ce7f_57f7_2000], [0x3ff2_2a01_2ba9_40b6, 0xbfc0_3cdc_49fe_a000],
    [0x3ff2_1579_96cc_4132, 0xbfbf_57bd_bc4b_8000], [0x3ff2_0120_1dd2_fc9b, 0xbfbe_3708_9640_4000],
    [0x3ff1_ecf4_494d_480b, 0xbfbd_1798_3ef9_4000], [0x3ff1_d8f5_528f_6569, 0xbfbb_f967_4ed8_a000],
    [0x3ff1_c523_1157_7e7c, 0xbfba_dc79_202f_6000], [0x3ff1_b17c_74cb_26e9, 0xbfb9_c0c3_e728_8000],
    [0x3ff1_9e01_0c2c_1ab6, 0xbfb8_a646_b372_c000], [0x3ff1_8ab0_7bb6_70bd, 0xbfb7_8d01_b3ac_0000],
    [0x3ff1_778a_25ef_bcb6, 0xbfb6_74f1_4538_0000], [0x3ff1_648d_354c_31da, 0xbfb5_5e0e_6d87_8000],
    [0x3ff1_51b9_9027_5fdd, 0xbfb4_485c_dea1_e000], [0x3ff1_3f0e_a432_d24c, 0xbfb3_33d9_4d6a_a000],
    [0x3ff1_2c8b_7210_f9da, 0xbfb2_2079_f8c5_6000], [0x3ff1_1a30_28ec_b531, 0xbfb1_0e46_9862_2000],
    [0x3ff1_07fb_da84_34af, 0xbfaf_fa6c_6ad2_0000], [0x3ff0_f5ee_0f4e_6bb3, 0xbfad_da8d_4a77_4000],
    [0x3ff0_e406_5d2a_9fce, 0xbfab_bcec_e485_0000], [0x3ff0_d244_632c_a521, 0xbfa9_a189_4012_c000],
    [0x3ff0_c0a7_7ce2_981a, 0xbfa7_8858_3302_c000], [0x3ff0_af2f_83c6_36d1, 0xbfa5_715e_67d6_8000],
    [0x3ff0_9ddb_98a0_1339, 0xbfa3_5c8a_4965_8000], [0x3ff0_8cab_af52_e7df, 0xbfa1_49e3_6415_4000],
    [0x3ff0_7b9f_2f4e_28fb, 0xbf9e_72c0_82eb_8000], [0x3ff0_6ab5_8c35_8f19, 0xbf9a_55f1_5252_8000],
    [0x3ff0_59ee_a5ec_f92c, 0xbf96_3d62_cf81_8000], [0x3ff0_4949_cdd1_2c90, 0xbf92_28fb_8caa_0000],
    [0x3ff0_38c6_c6f0_ada9, 0xbf8c_317b_20f9_0000], [0x3ff0_2865_1379_32a9, 0xbf84_1935_5daa_0000],
    [0x3ff0_1824_27ea_7348, 0xbf78_1203_c2ec_0000], [0x3ff0_0804_0614_b195, 0xbf60_0409_7924_0000],
    [0x3fef_e01f_f726_fa1a, 0x3f6f_eff3_8490_0000], [0x3fef_a11c_c261_ea74, 0x3f87_dc41_353d_0000],
    [0x3fef_6310_b081_992e, 0x3f93_cea3_c4c2_8000], [0x3fef_25f6_3cee_adcd, 0x3f9b_9fc1_1489_0000],
    [0x3fee_e9c8_0391_13e7, 0x3fa1_b0d8_ce11_0000], [0x3fee_ae80_78cb_b1ab, 0x3fa5_8a5b_d001_c000],
    [0x3fee_741a_a29d_0c9b, 0x3fa9_5c83_40d8_8000], [0x3fee_3a91_830a_99b5, 0x3fad_276a_ef57_8000],
    [0x3fee_01e0_0960_9a56, 0x3fb0_7598_e598_c000], [0x3fed_ca01_e577_bb98, 0x3fb2_53f5_e30d_2000],
    [0x3fed_92f2_0b7c_9103, 0x3fb4_2edd_8b38_0000], [0x3fed_5cac_66fb_5cce, 0x3fb6_0659_8757_c000],
    [0x3fed_272c_aa5e_de9d, 0x3fb7_da76_356a_0000], [0x3fec_f26e_3e6b_2ccd, 0x3fb9_ab43_4e1c_6000],
    [0x3fec_be6d_a2a7_7902, 0x3fbb_78c7_bb0d_6000], [0x3fec_8b26_6d37_086d, 0x3fbd_4313_32e7_2000],
    [0x3fec_5894_bd5d_5804, 0x3fbf_0a31_71de_6000], [0x3fec_26b5_33bb_9f8c, 0x3fc0_6715_2b91_4000],
    [0x3feb_f583_eeec_e73f, 0x3fc1_4785_8292_b000], [0x3feb_c4fd_75db_96c1, 0x3fc2_266e_cdca_3000],
    [0x3feb_951e_0c86_4a28, 0x3fc3_03d7_a6c5_5000], [0x3feb_65e2_c5ef_3e2c, 0x3fc3_dfc3_3c33_1000],
    [0x3feb_3748_67c9_888b, 0x3fc4_ba36_6b7a_8000], [0x3feb_094b_211d_304a, 0x3fc5_9339_28d1_f000],
    [0x3fea_dbe8_85f2_ef7e, 0x3fc6_6acd_2418_f000], [0x3fea_af1d_3160_3da2, 0x3fc7_40f8_ec66_9000],
    [0x3fea_82e6_3fd3_58a7, 0x3fc8_15c0_f51a_f000], [0x3fea_5740_ef09_738b, 0x3fc8_e929_54f6_8000],
    [0x3fea_2c2a_90ab_4b27, 0x3fc9_bb36_02f8_4000], [0x3fea_01a0_1393_f2d1, 0x3fca_8bed_1c2c_0000],
    [0x3fe9_d79f_24db_3c1b, 0x3fcb_5b51_5c01_d000], [0x3fe9_ae25_05c7_b190, 0x3fcc_2967_ccbc_c000],
    [0x3fe9_852e_f297_ce2f, 0x3fcc_f635_d548_6000], [0x3fe9_5cba_eea4_4b75, 0x3fcd_c1bd_3446_c000],
    [0x3fe9_34c6_9de7_4838, 0x3fce_8c01_b8cf_e000], [0x3fe9_0d4f_2f67_52e6, 0x3fcf_5509_c017_9000],
    [0x3fe8_e652_8eff_d79d, 0x3fd0_0e6c_121f_b800], [0x3fe8_bfce_9fcc_007c, 0x3fd0_71b8_0e93_d000],
    [0x3fe8_99c0_dabe_c30e, 0x3fd0_d46b_9e86_7000], [0x3fe8_7427_aa23_17fb, 0x3fd1_3687_334b_d000],
    [0x3fe8_4f00_acb3_9a08, 0x3fd1_980d_6723_4800], [0x3fe8_2a49_e865_3e55, 0x3fd1_f8ff_e0cc_8000],
    [0x3fe8_0601_95f4_0260, 0x3fd2_595f_d763_6800], [0x3fe7_e225_63e0_a329, 0x3fd2_b930_0914_a800],
    [0x3fe7_beb3_77dc_b5ad, 0x3fd3_1872_1043_6000], [0x3fe7_9baa_6797_25c2, 0x3fd3_7726_6dec_1800],
    [0x3fe7_7907_f217_0657, 0x3fd3_d54f_fbaf_3000], [0x3fe7_56ca_dbd6_130c, 0x3fd4_32ee_e32f_e000],
];

/// For `exp`, `ln` and `ln_1p` the bits of values that tell builds of one formula apart: each
/// gives another result if one certain product and sum, or all of them, are not fused, or others are.
/// Among random values that can take millions of tries.
#[cfg(target_arch = "x86_64")]
#[rustfmt::skip]
static TELLING: [&[u64]; 4] = [
    &[
        0xbff6_61bd_b387_dcc0, 0xc06f_6e29_cd57_f042, 0x4050_704e_f891_72e0, 0x3fc2_566a_31ce_23d0,
        0xc07b_ceed_f934_a634, 0xc04e_6ea0_ad6e_6170, 0xc069_b54f_2652_51a0, 0x4068_9403_33b7_09d8,
        0x407e_5133_cb99_ef5a, 0x402f_0b06_750b_a340, 0xbfc9_50dc_ebf0_3fc8, 0x4014_a08c_6761_7c98,
        0x402c_c8ae_84e0_f1c0, 0x3fea_12e3_d641_c202, 0xc074_e52b_81c1_2ce4, 0x3fdf_1e9a_59cc_bc78,
        0x407a_022a_771a_7b96, 0xc07b_a6be_ae20_3a5b,
    ],
    &[
        0x3fea_b479_8d5e_ea43, 0x3fe9_ba86_d86f_c418, 0x4050_a914_6410_11d7, 0x3fd6_7c99_3eb3_bc0a,
        0x3fc9_6982_6686_45e8, 0x3fe7_3323_f6c2_2d46, 0x4031_8895_67fd_404e, 0x3fe3_9f5c_62e5_3edd,
        0x4052_1ec9_3fdf_0095, 0x3fe5_807d_2561_b0ed, 0x4053_9914_26a6_68a1, 0x3fc2_7839_06c7_dc04,
        0x3ff0_9c03_9e9e_c7f5, 0x3fef_45d2_070a_a1b9, 0x3ff0_8001_eff7_da0a, 0x3ff0_c2d7_1859_00c6,
        0x3ff0_e65d_19c8_8f7f, 0x3fee_5824_33da_4b80, 0x3ff0_c395_e004_2faf, 0x3fee_5b6e_c419_3d4e,
        0x3fee_1339_df26_a7e7, 0x3fef_095f_e9cb_6826, 0x3ff0_fd90_0716_f9a7, 0x3fee_132e_35f1_f2cf,
        0x3fee_15de_10db_c240, 0x3ff0_d80b_bf33_2e6f, 0x3ff1_069b_c59d_2719, 0x3ff0_cd96_8aaf_62b5,
        0x3ff0_941d_8b7b_d24b, 0x3fee_3044_ed02_8c3f, 0x3fee_33c4_7bcd_fa59, 0x3eec_bf5b_b0d6_5937,
        0x3fd9_8fa9_dcdd_94dc, 0x4052_3a8b_f134_2815, 0x3fe8_3d78_bfbd_699b, 0x3fcf_a9e4_0585_f7ec,
        0x3fec_9c40_7423_7e74,
    ],
    &[
        0xbfe9_f4f9_9d68_c1a2, 0xbfd4_0a69_a680_13f8, 0xbfe3_59a3_b0db_e782, 0x4046_162b_56c8_fc23,
        0xbfd2_9dde_9472_6884, 0x3fd2_3a53_06ab_7718, 0xbfc5_e36b_882e_c831, 0xbfb1_3712_5bf2_2163,
        0x3fd8_bef6_b20f_6422, 0xbfcb_5aee_2c87_dfa1, 0x3fcf_d48c_4222_179c, 0x3fcd_6acd_ae43_b24c,
        0x3fdd_09e5_8b65_4fc2, 0x3fe2_b1b9_a838_f0fb, 0x3fdc_5f56_1c69_2220, 0x4186_9324_2650_e09d,
        0xbfd7_8850_8292_7e39, 0xbfd1_4f34_03b5_0481, 0x3fe2_eaf5_c7b7_cb8e, 0xbfd5_6c05_aa5b_db8d,
        0x3fdb_0deb_9886_0902, 0xbfd5_76e0_8c99_de25, 0xbfd8_fec2_aac0_2d7c, 0x3fdd_e4e2_3f31_dcd8,
        0xbfd1_4413_e9b0_11fd, 0xbfbd_03bb_7d5b_886b, 0xbfd2_6ddb_7431_ad96, 0x3fcc_c0cb_bdcd_5e3c,
        0xbfd2_69c2_a527_4467, 0xbfd1_d576_1a77_729a, 0xbfd5_2983_11c4_f601, 0xbfc6_e481_6f14_c62f,
        0x3fe2_469d_ed5b_071d, 0xbfca_a8e2_d07f_5dfe, 0x3fda_5222_4ada_2a94, 0xbfd0_042e_0143_8c94,
    ],
    &[
        0x3ff0_8e52_9e9d_79bd, 0x4042_9312_e701_cbdd, 0x4036_9272_b5e0_c871, 0x3fd8_2783_3a51_51dd,
        0x3fd9_5b9e_8951_be2e, 0x3ff0_4942_1900_0264, 0x4024_1de0_eca1_0452, 0x403c_c88a_e59a_e503,
        0x3fcb_ef80_f6ba_a2b9, 0x3fcd_eae9_7342_67f0, 0xbfd7_c653_0295_171b, 0x3ff0_a6aa_5dc4_a91e,
    ],
];

#[cfg(test)]
mod tests {
    use super::Function;

    /// Values on both sides of every border of the formulas, and of every size between them.
    fn values() -> Vec<f64> {
        let borders = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            2.0,
            0.5,
            0.9375,
            1.064_697_265_625,
            0.414_213_1,
            -0.292_890_5,
            512.0,
            -511.0,
            709.79,
            -745.2,
            -746.0,
            -708.4,
            9_007_199_254_740_992.0,
            1.862_645_149_230_957e-9,
            2.775_557_561_562_891_4e-17,
            f64::MIN_POSITIVE,
            5e-324,
            f64::MAX,
            f64::MIN,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            std::f64::consts::SQRT_2,
            8.988_465_674_311_579e307,
            // Where `exp_m1` changes its formula.
            5.551_115_123_125_783e-17,
            0.346_573_829_650_878_9,
            -0.346_573_829_650_878_9,
            1.039_720_770_839_917_9,
            -1.039_720_770_839_917_9,
            std::f64::consts::LN_2 - 0.25,
            13.516_370_020_918_433,
            55.5 * std::f64::consts::LN_2,
            38.8,
            -38.8,
        ];
        let around = borders.iter().flat_map(|&v: &f64| {
            (-3_i64..=3).map(move |step| f64::from_bits(v.to_bits().wrapping_add_signed(step)))
        });
        let many = (0..20_000).map(|i| {
            let u = (f64::from(i) * 0.618_033_988_749_895).fract();
            match i % 5 {
                0 => 60.0 * u - 30.0,
                1 => 1_500.0 * u - 750.0,
                2 => 0.8 + 0.4 * u,
                3 => u * (-f64::from(i % 97)).exp2(),
                _ => (f64::from(i % 60) - 1.0).exp2() * (1.0 + 1e-6 * (u - 0.5)) - 1.0,
            }
        });
        around.chain(many).collect()
    }

    #[test]
    fn powers_of_blocks_have_the_bits_of_single_powers() {
        let x = values();
        let y: Vec<f64> = (0..x.len())
            .map(|i| match i % 5 {
                0 => (i % 300) as f64 - 150.0,
                1 => 0.5,
                2 => (i % 40) as f64 - 20.0,
                3 => ((i * 37 % 1000) as f64 - 500.0) / 64.0,
                _ => f64::NAN,
            })
            .collect();
        for from in [0, 1, 70] {
            let mut ours = x[from..].to_vec();
            super::powers(&mut ours, |i, v| (v, y[from + i]));
            for ((&x, &y), ours) in x[from..].iter().zip(&y[from..]).zip(ours) {
                let single = super::power(x, y);
                let same = ours.to_bits() == single.to_bits() || ours.is_nan() && single.is_nan();
                assert!(same, "{x:e} ^ {y}: {ours:e}, single {single:e}");
            }
        }
    }

    #[test]
    fn slices_have_the_bits_of_the_library() {
        for function in [Function::Exp, Function::Ln, Function::Ln1p, Function::ExpM1] {
            let given = values();
            // Lengths that leave no, one, two and three values for the end.
            for length in given.len() - 3..=given.len() {
                let (mut ours, mut library) = (given[..length].to_vec(), given[..length].to_vec());
                function.apply(&mut ours);
                function.apply_library(&mut library);
                for ((given, ours), library) in given.iter().zip(&ours).zip(&library) {
                    let same = ours.to_bits() == library.to_bits();
                    assert!(
                        same || (ours.is_nan() && library.is_nan()),
                        "{given:e}: {ours:e}, {library:e}"
                    );
                }
            }
        }
    }
}
