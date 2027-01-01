//! Loops in the widest registers of the processor.

use pulp::{Arch, Simd, WithSimd};

struct Work<F>(F);

impl<R, F: FnMut() -> R> WithSimd for Work<F> {
    type Output = R;

    #[inline(always)]
    fn with_simd<S: Simd>(mut self, _: S) -> R {
        (self.0)()
    }
}

/// Runs `work` in code for the widest registers of this processor. Every operation is rounded as it
/// is written, so the results have the same bits on every machine.
///
/// The closure needs `#[inline(always)]`, and so do the functions that it calls: what the compiler
/// keeps apart is code for any processor. That is why a closure should not go to [`Arch::dispatch`]
/// itself. It would be called as `FnOnce`, and if it could run more than once, this goes through a
/// function between the two that nothing marks.
#[inline(always)]
pub fn wide<R>(work: impl FnMut() -> R) -> R {
    Arch::new().dispatch(Work(work))
}
