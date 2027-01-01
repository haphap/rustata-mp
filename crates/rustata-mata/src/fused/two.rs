//! Two numbers side by side: one register in the browser, an array elsewhere.

use std::ops::{Add, Mul, Sub};

pub(super) use lanes::{Bits, Two};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod lanes {
    use std::arch::wasm32::{
        f64x2, f64x2_abs, f64x2_add, f64x2_eq, f64x2_extract_lane, f64x2_ge, f64x2_le, f64x2_mul,
        f64x2_ne, f64x2_splat, f64x2_sub, i64x2_add, i64x2_sub, u64x2_shr, u64x2_splat, v128,
        v128_and, v128_any_true, v128_not, v128_or, v128_xor,
    };

    #[derive(Clone, Copy)]
    pub(in super::super) struct Two(v128);

    #[derive(Clone, Copy)]
    pub(in super::super) struct Bits(v128);

    impl Bits {
        #[inline(always)]
        pub(in super::super) fn splat(bits: u64) -> Self {
            Self(u64x2_splat(bits))
        }

        #[inline(always)]
        pub(in super::super) fn or(self, other: Self) -> Self {
            Self(v128_or(self.0, other.0))
        }

        #[inline(always)]
        pub(in super::super) fn and(self, other: Self) -> Self {
            Self(v128_and(self.0, other.0))
        }

        /// Whether a bit is set.
        #[inline(always)]
        pub(in super::super) fn any(self) -> bool {
            v128_any_true(self.0)
        }
    }

    impl Two {
        #[inline(always)]
        pub(in super::super) fn splat(v: f64) -> Self {
            Self(f64x2_splat(v))
        }

        #[inline(always)]
        pub(in super::super) fn load(v: &[f64; 2]) -> Self {
            Self(f64x2(v[0], v[1]))
        }

        #[inline(always)]
        pub(in super::super) fn numbers(self) -> [f64; 2] {
            [
                f64x2_extract_lane::<0>(self.0),
                f64x2_extract_lane::<1>(self.0),
            ]
        }

        /// With only the bits `high`, rounded by `half` of the last of them.
        #[inline(always)]
        pub(in super::super) fn rounded(self, half: Bits, high: Bits) -> Self {
            Self(v128_and(i64x2_add(self.0, half.0), high.0))
        }

        #[inline(always)]
        pub(in super::super) fn bits(self) -> Bits {
            Bits(self.0)
        }

        /// If `self` has `lost` something, the neighbour on that side or `self`, whichever ends in 1.
        #[inline(always)]
        pub(in super::super) fn odd(self, lost: Self, one: Bits) -> Self {
            let any = f64x2_ne(lost.0, f64x2_splat(0.0));
            let toward_zero = u64x2_shr(v128_xor(self.0, lost.0), 63);
            let cut = i64x2_sub(self.0, v128_and(toward_zero, any));
            Self(v128_or(cut, v128_and(any, one.0)))
        }

        /// The bits of a value that is not zero and not of a size between these two.
        #[inline(always)]
        pub(in super::super) fn is_outside(self, least: Self, most: Self) -> Bits {
            let size = f64x2_abs(self.0);
            let inside = v128_and(f64x2_ge(size, least.0), f64x2_le(size, most.0));
            Bits(v128_not(v128_or(inside, f64x2_eq(size, f64x2_splat(0.0)))))
        }
    }

    impl super::Lanes for Two {
        #[inline(always)]
        fn plus(self, other: Self) -> Self {
            Self(f64x2_add(self.0, other.0))
        }

        #[inline(always)]
        fn minus(self, other: Self) -> Self {
            Self(f64x2_sub(self.0, other.0))
        }

        #[inline(always)]
        fn times(self, other: Self) -> Self {
            Self(f64x2_mul(self.0, other.0))
        }
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
mod lanes {
    #[derive(Clone, Copy)]
    pub(in super::super) struct Two([f64; 2]);

    #[derive(Clone, Copy)]
    pub(in super::super) struct Bits([u64; 2]);

    impl Bits {
        #[inline(always)]
        pub(in super::super) fn splat(bits: u64) -> Self {
            Self([bits; 2])
        }

        #[inline(always)]
        pub(in super::super) fn or(self, other: Self) -> Self {
            Self([self.0[0] | other.0[0], self.0[1] | other.0[1]])
        }

        #[inline(always)]
        pub(in super::super) fn and(self, other: Self) -> Self {
            Self([self.0[0] & other.0[0], self.0[1] & other.0[1]])
        }

        #[inline(always)]
        pub(in super::super) fn any(self) -> bool {
            self.0[0] | self.0[1] != 0
        }
    }

    impl Two {
        #[inline(always)]
        fn with(self, other: Self, f: impl Fn(f64, f64) -> f64) -> Self {
            Self([f(self.0[0], other.0[0]), f(self.0[1], other.0[1])])
        }

        #[inline(always)]
        pub(in super::super) fn splat(v: f64) -> Self {
            Self([v; 2])
        }

        #[inline(always)]
        pub(in super::super) fn load(v: &[f64; 2]) -> Self {
            Self(*v)
        }

        #[inline(always)]
        pub(in super::super) fn numbers(self) -> [f64; 2] {
            self.0
        }

        #[inline(always)]
        pub(in super::super) fn rounded(self, half: Bits, high: Bits) -> Self {
            let bits = |k: usize| self.0[k].to_bits().wrapping_add(half.0[k]) & high.0[k];
            Self([f64::from_bits(bits(0)), f64::from_bits(bits(1))])
        }

        #[inline(always)]
        pub(in super::super) fn bits(self) -> Bits {
            Bits(self.0.map(f64::to_bits))
        }

        #[inline(always)]
        pub(in super::super) fn odd(self, lost: Self, one: Bits) -> Self {
            self.with(lost, |v, lost| {
                let any = if lost != 0.0 { u64::MAX } else { 0 };
                let toward_zero = (v.to_bits() ^ lost.to_bits()) >> 63;
                f64::from_bits(v.to_bits().wrapping_sub(toward_zero & any) | (any & one.0[0]))
            })
        }

        #[inline(always)]
        pub(in super::super) fn is_outside(self, least: Self, most: Self) -> Bits {
            let outside = |k: usize| {
                let size = self.0[k].abs();
                let inside = (size >= least.0[k]) & (size <= most.0[k]);
                if inside | (size == 0.0) { 0 } else { u64::MAX }
            };
            Bits([outside(0), outside(1)])
        }
    }

    impl super::Lanes for Two {
        #[inline(always)]
        fn plus(self, other: Self) -> Self {
            self.with(other, |a, b| a + b)
        }

        #[inline(always)]
        fn minus(self, other: Self) -> Self {
            self.with(other, |a, b| a - b)
        }

        #[inline(always)]
        fn times(self, other: Self) -> Self {
            self.with(other, |a, b| a * b)
        }
    }
}

/// What the operators below do.
trait Lanes {
    fn plus(self, other: Self) -> Self;
    fn minus(self, other: Self) -> Self;
    fn times(self, other: Self) -> Self;
}

impl Add for Two {
    type Output = Self;

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        self.plus(other)
    }
}

impl Sub for Two {
    type Output = Self;

    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        self.minus(other)
    }
}

impl Mul for Two {
    type Output = Self;

    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        self.times(other)
    }
}
