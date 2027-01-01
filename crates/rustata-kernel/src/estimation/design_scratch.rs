//! One bounded pool of dense regressor buffers per session, shared across estimators.
//! A fit owns the pool until it returns empty vectors. Errors drop the buffers naturally.
//! All observations are converted again, even when the variable name is unchanged.
use super::factor::DesignColumnView;
use crate::dataset::ColumnData;
use crate::dataset::types::{PackedByte, PackedFloat, PackedInt, PackedLong};
use crate::session::{SessionError, StataSession};

// Bound retained capacity per session. A wider design can still be fitted.
const MAX_SPARE_BYTES: usize = 1 << 30;

#[derive(Debug, Default)]
pub(crate) struct Scratch(Vec<Vec<f64>>);

// Cloning a session must neither copy nor share a pool of writable buffers.
impl Clone for Scratch {
    fn clone(&self) -> Self {
        Self::default()
    }
}

pub(super) struct Work {
    pool: usize,
    limit: usize,
    spare: Scratch,
    slots: Vec<usize>,
}

impl Work {
    pub(super) fn take(session: &mut StataSession, rows: usize) -> Option<Self> {
        // Take first: a smaller or incomplete sample must not strand an entire
        // previous design in the session while building a different one.
        let spare = std::mem::take(&mut session.design_scratch);
        let limit = session.mp_threads();
        if cfg!(target_arch = "wasm32")
            || limit <= 1
            || rows < crate::parallel::PARALLEL_OLS_ROW_THRESHOLD
            || rows != session.dataset().n_obs()
        {
            return None;
        }
        Some(Self {
            pool: session.processors(),
            limit,
            spare,
            slots: Vec::new(),
        })
    }

    /// Consumers with their own working matrices may drain an existing pool
    /// without starting a new one or retaining columns after the fit.
    pub(super) fn take_existing(session: &mut StataSession, rows: usize) -> Option<Self> {
        if session.design_scratch.0.is_empty() {
            return None;
        }
        Self::take(session, rows)
    }

    pub(super) fn discard(&mut self) {
        self.spare = Scratch::default();
    }

    pub(super) fn fill(
        &mut self,
        columns: &mut [DesignColumnView<'_>],
        pending: Vec<(usize, Packed<'_>)>,
        rows: usize,
    ) -> Result<(), SessionError> {
        // Do not keep a large old matrix alive alongside a smaller or wider fit.
        let mut spare = std::mem::take(&mut self.spare.0);
        spare.retain(|v| (rows..=rows.saturating_mul(2)).contains(&v.capacity()));
        spare.truncate(pending.len());
        let mut jobs = Vec::with_capacity(pending.len());
        for (slot, input) in pending {
            let mut dst = spare.pop().unwrap_or_default();
            dst.try_reserve_exact(rows).map_err(|_| {
                SessionError::runtime(3900, "insufficient memory for regression columns")
            })?;
            jobs.push((slot, input, dst));
        }
        drop(spare);
        // Keep the session's existing pool. A smaller MP cap bounds the number
        // of independently runnable tasks, without changing the solver's limit.
        let group = if self.limit < self.pool {
            jobs.len().div_ceil(self.limit).max(1)
        } else {
            1
        };
        let tasks = jobs.chunks_mut(group).collect();
        crate::parallel::for_each_task(self.pool, tasks, |batch| {
            for (_, input, dst) in batch {
                input.write(dst);
            }
        });
        for (slot, _, values) in jobs {
            self.slots.push(slot);
            columns[slot] = DesignColumnView::Owned(values);
        }
        Ok(())
    }

    pub(super) fn recycle(self, columns: &mut [DesignColumnView<'_>]) -> Scratch {
        self.collect(|slot| match &mut columns[slot] {
            DesignColumnView::Owned(v) => std::mem::take(v),
            _ => Vec::new(),
        })
    }

    /// IV materializes a fully owned design. Reclaim only columns we filled,
    /// never an omitted term, the intercept or a copy of a borrowed double.
    pub(super) fn recycle_owned(self, columns: &mut [Vec<f64>]) -> Scratch {
        self.collect(|slot| std::mem::take(&mut columns[slot]))
    }

    fn collect(self, mut take: impl FnMut(usize) -> Vec<f64>) -> Scratch {
        let mut left = MAX_SPARE_BYTES / size_of::<f64>();
        let mut spare = Vec::new();
        for slot in self.slots {
            let mut v = take(slot);
            if v.capacity() != 0 && v.capacity() <= left {
                left -= v.capacity();
                v.clear();
                spare.push(v);
            }
        }
        Scratch(spare)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Packed<'a> {
    Byte(&'a [PackedByte]),
    Int(&'a [PackedInt]),
    Long(&'a [PackedLong]),
    Float(&'a [PackedFloat]),
}

impl<'a> Packed<'a> {
    pub(super) fn finite(column: &'a ColumnData) -> Option<Self> {
        // Never widen the reserved encodings for . or .a through .z.
        match column {
            ColumnData::Byte(v) if !v.has_missing() => Some(Self::Byte(v.as_slice())),
            ColumnData::Int(v) if !v.has_missing() => Some(Self::Int(v.as_slice())),
            ColumnData::Long(v) if !v.has_missing() => Some(Self::Long(v.as_slice())),
            ColumnData::Float(v) if !v.has_missing() => Some(Self::Float(v.as_slice())),
            _ => None,
        }
    }

    pub(super) fn write(self, out: &mut Vec<f64>) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the runtime check includes support for AVX register state.
            unsafe { self.write_avx2(out) };
            return;
        }
        self.write_scalar(out);
    }

    fn write_scalar(self, out: &mut Vec<f64>) {
        out.clear();
        match self {
            Self::Byte(s) => out.extend(s.iter().map(|x| f64::from(x.raw()))),
            Self::Int(s) => out.extend(s.iter().map(|x| f64::from(x.raw()))),
            Self::Long(s) => out.extend(s.iter().map(|x| f64::from(x.raw()))),
            Self::Float(s) => out.extend(s.iter().map(|x| f64::from(x.raw()))),
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn write_avx2(self, out: &mut Vec<f64>) {
        use std::arch::x86_64::*;

        // Four signed integers or floats widen exactly to four doubles. Write
        // directly into spare capacity to avoid zeroing and a second memory pass.
        macro_rules! widen {
            ($src:expr, $ptr:ident, $convert:expr) => {{
                let (groups, tail) = $src.as_chunks::<4>();
                let n = groups.len() * 4;
                out.clear();
                out.reserve_exact($src.len());
                let dst = &mut out.spare_capacity_mut()[..n];
                for (from, to) in groups.iter().zip(dst.chunks_exact_mut(4)) {
                    let $ptr = from.as_ptr().cast();
                    // SAFETY: packed cells are repr(transparent). Each load reads
                    // exactly four cells, and each unaligned store writes four
                    // f64s to a disjoint chunk of the reserved output.
                    unsafe { _mm256_storeu_pd(to.as_mut_ptr().cast(), $convert) };
                }
                // SAFETY: both iterators cover exactly n / 4 groups.
                unsafe { out.set_len(n) };
                out.extend(tail.iter().map(|x| f64::from(x.raw())));
            }};
        }
        match self {
            Self::Byte(s) => widen!(
                s,
                p,
                _mm256_cvtepi32_pd(_mm_cvtepi8_epi32(_mm_loadu_si32(p)))
            ),
            Self::Int(s) => widen!(
                s,
                p,
                _mm256_cvtepi32_pd(_mm_cvtepi16_epi32(_mm_loadu_si64(p)))
            ),
            Self::Long(s) => widen!(s, p, _mm256_cvtepi32_pd(_mm_loadu_si128(p))),
            Self::Float(s) => widen!(s, p, _mm256_cvtps_pd(_mm_loadu_ps(p))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::types::PackedCol;
    use crate::session::MatrixCell;

    #[test]
    fn widening_matches_scalar_for_unaligned_groups_and_every_tail() {
        let mut dst = vec![f64::NAN; 300];
        let bytes: Vec<_> = (-127..=100).map(PackedByte::finite).collect();
        let ints = [-32767, 32740, -9, 0, 10, 23, -77, 32, -1].map(PackedInt::finite);
        let longs =
            [-2147483647, 2147483620, -1, 1, 0, 23, 0, -8, 33554433].map(PackedLong::finite);
        let floats = [
            -0.0,
            0.0,
            -1.25,
            1.1,
            f32::from_bits(1),
            -9.0,
            1e20,
            4.5,
            3.0,
        ]
        .map(PackedFloat::from_raw);
        let mut compare = |src: Packed<'_>| {
            let mut expected = Vec::new();
            src.write_scalar(&mut expected);
            src.write(&mut dst);
            assert_eq!(dst.len(), expected.len());
            assert!(
                dst.iter()
                    .zip(expected)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            );
        };
        compare(Packed::Byte(&bytes));
        for start in 0..=9 {
            compare(Packed::Byte(&bytes[start..]));
            compare(Packed::Int(&ints[start..]));
            compare(Packed::Long(&longs[start..]));
            compare(Packed::Float(&floats[start..]));
        }
    }

    #[test]
    fn missing_sentinels_do_not_enter_the_vector_loop() {
        for col in [
            ColumnData::Byte(PackedCol::filled_missing(7)),
            ColumnData::Int(PackedCol::filled_missing(7)),
            ColumnData::Long(PackedCol::filled_missing(7)),
            ColumnData::Float(PackedCol::filled_missing(7)),
        ] {
            assert!(Packed::finite(&col).is_none());
        }
    }

    fn bits(s: &StataSession) -> Vec<u64> {
        ["b", "V"]
            .into_iter()
            .flat_map(|name| {
                s.e_returns()
                    .get_matrix(name)
                    .unwrap()
                    .values
                    .iter()
                    .map(|v| match v {
                        MatrixCell::Finite(x) => x.to_bits(),
                        MatrixCell::Missing(_) => u64::MAX,
                    })
            })
            .collect()
    }

    #[test]
    fn repeated_regressions_reuse_capacity_and_refresh_every_cell() {
        let mut s = StataSession::new(".");
        let threads = s.set_processors(4).unwrap();
        s.eval("set obs 32771\ngen byte a = mod(_n, 29)-14\ngen int b = mod(_n, 997)-400\ngen long c = mod(_n, 2039)*10000\ngen float d = mod(_n, 53)/7\ngen double z = mod(_n, 17)\ngen int g = mod(_n, 100)\ngen double y = a+b/10+d+mod(_n, 41)").unwrap();
        let mut original = s.clone();
        original.set_mp_threads("1".parse().unwrap());
        let mut last = Vec::new();
        for command in [
            "regress y a b c d z",
            "replace a = 5 in 1/27\nregress y d c b a z, vce(cluster g)",
            "regress y a a b c d z, robust",
        ] {
            original.eval(command).unwrap();
            s.eval(command).unwrap();
            assert_eq!(bits(&s), bits(&original));
            assert!(original.design_scratch.0.is_empty());
            if threads > 1 {
                assert_eq!(s.design_scratch.0.len(), 4);
                assert!(s.design_scratch.0.iter().all(Vec::is_empty));
                let mut ptrs: Vec<_> = s.design_scratch.0.iter().map(Vec::as_ptr).collect();
                ptrs.sort_unstable();
                if !last.is_empty() {
                    assert_eq!(ptrs, last);
                }
                last = ptrs;
                assert!(s.clone().design_scratch.0.is_empty());
            }
        }
        s.set_mp_threads("1".parse().unwrap());
        assert!(s.design_scratch.0.is_empty());
        s.set_mp_threads("auto".parse().unwrap());
        for command in [
            "regress y a b c d if a > 0",
            "regress y i.g b c",
            "replace a = .a in 1\nregress y a b c d",
        ] {
            s.eval(command).unwrap();
            original.eval(command).unwrap();
            assert_eq!(bits(&s), bits(&original));
            assert!(s.design_scratch.0.is_empty());
        }
        s.eval("regress y b c d\nclear").unwrap();
        assert!(s.design_scratch.0.is_empty());
    }
}
