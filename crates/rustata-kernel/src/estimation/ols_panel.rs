//! Transient views of complete OLS columns. A fallback that really needs a
//! whole slice can still request one. No values are cached between fits.
use super::design_scratch::Packed;
use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub(crate) struct Column<'a> {
    pub(crate) input: Packed<'a>,
    full: OnceLock<Vec<f64>>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Input<'a> {
    Double(&'a [f64]),
    Packed(Packed<'a>),
}

impl<'a> Column<'a> {
    pub(super) fn new(input: Packed<'a>) -> Self {
        Self {
            input,
            full: OnceLock::new(),
        }
    }

    pub(super) fn whole(&self) -> &[f64] {
        self.full.get_or_init(|| {
            let mut v = Vec::new();
            self.input.write(&mut v);
            v
        })
    }
}

impl<'a> Packed<'a> {
    pub(super) fn len(self) -> usize {
        match self {
            Self::Byte(s) => s.len(),
            Self::Int(s) => s.len(),
            Self::Long(s) => s.len(),
            Self::Float(s) => s.len(),
        }
    }

    #[inline]
    pub(super) fn at(self, i: usize) -> f64 {
        match self {
            Self::Byte(s) => f64::from(s[i].raw()),
            Self::Int(s) => f64::from(s[i].raw()),
            Self::Long(s) => f64::from(s[i].raw()),
            Self::Float(s) => f64::from(s[i].raw()),
        }
    }

    pub(super) fn part<'b>(self, lo: usize, hi: usize, dst: &'b mut Vec<f64>) -> &'b [f64]
    where
        'a: 'b,
    {
        let sub = match self {
            Self::Byte(s) => Packed::Byte(&s[lo..hi]),
            Self::Int(s) => Packed::Int(&s[lo..hi]),
            Self::Long(s) => Packed::Long(&s[lo..hi]),
            Self::Float(s) => Packed::Float(&s[lo..hi]),
        };
        sub.write(dst);
        dst
    }
}

// A double slice only needs a temporary view for SIMD centering. It
// never goes through the packed-column cache or the conversion pass.
impl Input<'_> {
    #[inline]
    fn at(self, i: usize) -> f64 {
        match self {
            Self::Double(s) => s[i],
            Self::Packed(src) => src.at(i),
        }
    }

    #[inline]
    pub(super) fn center(self, lo: usize, pivot: f64, mean: f64, dst: &mut [f64]) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the host supports AVX2.
            return unsafe { self.center_avx2(lo, pivot, mean, dst) };
        }
        for (i, x) in dst.iter_mut().enumerate() {
            *x = (self.at(lo + i) - pivot) - mean;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn center_avx2(self, lo: usize, pivot: f64, mean: f64, dst: &mut [f64]) {
        use std::arch::x86_64::*;
        let a = _mm256_set1_pd(pivot);
        let b = _mm256_set1_pd(mean);
        let hi = lo + dst.len();
        macro_rules! convert {
            ($src:expr, $ptr:ident, $load:expr) => {{
                let src = &$src[lo..hi];
                for (from, to) in src.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
                    let $ptr = from.as_ptr().cast();
                    // SAFETY: four transparent packed cells (or doubles) and
                    // four disjoint output doubles. No alignment is assumed.
                    unsafe {
                        let v = _mm256_sub_pd(_mm256_sub_pd($load, a), b);
                        _mm256_storeu_pd(to.as_mut_ptr(), v);
                    }
                }
            }};
        }
        match self {
            Self::Double(s) => convert!(s, p, _mm256_loadu_pd(p)),
            Self::Packed(Packed::Byte(s)) => convert!(
                s,
                p,
                _mm256_cvtepi32_pd(_mm_cvtepi8_epi32(_mm_loadu_si32(p)))
            ),
            Self::Packed(Packed::Int(s)) => convert!(
                s,
                p,
                _mm256_cvtepi32_pd(_mm_cvtepi16_epi32(_mm_loadu_si64(p)))
            ),
            Self::Packed(Packed::Long(s)) => convert!(s, p, _mm256_cvtepi32_pd(_mm_loadu_si128(p))),
            Self::Packed(Packed::Float(s)) => convert!(s, p, _mm256_cvtps_pd(_mm_loadu_ps(p))),
        }
        for (i, x) in dst.iter_mut().enumerate().skip((hi - lo) / 4 * 4) {
            *x = (self.at(lo + i) - pivot) - mean;
        }
    }
}
