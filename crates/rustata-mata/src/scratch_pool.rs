//! VM-wide bounded size-classed scratch buffer pool.
//!
//! # Hard invariants
//! - Single `ScratchPool` owned by `MataVm` (NEVER per-frame, so call depth 200 cannot multiply
//!   memory retention by 200x).
//! - Hard ceilings: `total_bytes <= 32 MiB` (`MAX_SCRATCH_BYTES`) AND `total_bufs <= 32`
//!   (`MAX_SCRATCH_BUFFERS`), enforced strictly on capacity (`v.capacity() * size_of::<MataReal>()`).
//! - O(1) power-of-2 size-classed buckets (`NUM_BUCKETS = 20`, covering `8..=4_194_304` reals) with
//!   a `u32` occupancy bitmask so lookups, recycles, and evictions never scan unrelated size classes
//!   and never perform `Vec::remove(0)` memmoves.
//! - Bounded waste factor on reuse: `take_reals(rows, cols)` only returns a pooled buffer whose
//!   `cap >= len && cap <= len + (len / 4).max(64)` (never pinning a 16 MiB buffer for a tiny
//!   request, and bounding slack to `<= 25%` on large matrices).
//! - Allocation-layer OOM eviction: every non-empty pool registers a `Weak` handle in the active
//!   thread's eviction registry so ANY fallible allocation (`alloc_elements`, `alloc_filled`,
//!   `MataString::try_from_slice`/`try_push_bytes`, `minindex`, `st_data`, `st_sdata`, etc.) that
//!   hits an OS/WASM memory cap evicts retained scratch memory and retries once transparently with
//!   zero double execution and zero hot-path overhead.
//! - `Clone` starts EMPTY (`impl Clone for ScratchPool { fn clone(&self) -> Self { Self::default() } }`),
//!   so `MataVm::Clone` never duplicates retained scratch memory.
//! - `mata clear` calls `self.scratch_pool.clear()`, dropping retained bytes and buffers to `0`.
//! - Every `RealMatrix` built from a recycled `Vec<MataReal>` starts with `MissingState::Unknown`
//!   (via `Matrix::from_vec`) or explicit certified state (`RealMatrix::from_certified_vec`),
//!   never inheriting stale `MissingState`.
//! - Only uniquely-owned (`Arc::try_unwrap`) buffers from proven-dead values are recycled, and
//!   ONLY after the destination operation has already succeeded (preserving rollback safety on
//!   `r(3200)` / `r(3900)` / `r(1)` under `capture`).

use std::sync::{Arc, Mutex, Weak};

use crate::error::MataResult;
use crate::value::{MataReal, RealMatrix, alloc_elements, alloc_filled, checked_len};

pub(crate) const MAX_SCRATCH_BYTES: usize = 32 * 1024 * 1024;
pub(crate) const MAX_SCRATCH_BUFFERS: usize = 32;
/// Minimum element count worth pooling (covers `#25 sdid` 12-element matvecs while skipping tiny
/// 2–7 element vectors).
const MIN_POOL_ELEMS: usize = 8;
/// Power-of-2 buckets for `floor(log2(cap)) - 3` covering `8..=4_194_304` reals (`32 MiB`).
const NUM_BUCKETS: usize = 20;
const MAX_PER_BUCKET: usize = 8;

#[inline]
fn bucket_idx(n: usize) -> usize {
    debug_assert!(n >= MIN_POOL_ELEMS);
    let floor_log2 = (usize::BITS - 1 - n.leading_zeros()) as usize;
    (floor_log2 - 3).min(NUM_BUCKETS - 1)
}

#[derive(Debug, Default)]
struct ScratchPoolInner {
    buckets: [Vec<Vec<MataReal>>; NUM_BUCKETS],
    nonempty_mask: u32,
    evict_cursor: u8,
    total_bufs: usize,
    total_bytes: usize,
    hits: u64,
    recycles: u64,
}

impl ScratchPoolInner {
    #[inline]
    fn clear(&mut self) {
        let mut mask = self.nonempty_mask;
        while mask != 0 {
            let b = mask.trailing_zeros() as usize;
            self.buckets[b].clear();
            mask &= mask - 1;
        }
        self.nonempty_mask = 0;
        self.total_bufs = 0;
        self.total_bytes = 0;
    }

    /// The returned buffer still holds the stale cells it was recycled with.
    #[inline]
    fn pop_matching(&mut self, len: usize) -> Option<Vec<MataReal>> {
        if len < MIN_POOL_ELEMS || self.nonempty_mask == 0 {
            return None;
        }
        let max_cap = len.saturating_add((len / 4).max(64));
        let b_lo = bucket_idx(len);
        let b_hi = bucket_idx(max_cap);
        let range_mask = ((1u32 << (b_hi - b_lo + 1)) - 1) << b_lo;
        let mut candidates = self.nonempty_mask & range_mask;
        while candidates != 0 {
            let b = candidates.trailing_zeros() as usize;
            let bucket = &mut self.buckets[b];
            // Scan from the LIFO end so hot, cache-resident buffers are reused first.
            for i in (0..bucket.len()).rev() {
                let cap = bucket[i].capacity();
                if cap >= len && cap <= max_cap {
                    let v = bucket.swap_remove(i);
                    if bucket.is_empty() {
                        self.nonempty_mask &= !(1u32 << b);
                    }
                    let cap_bytes = cap.saturating_mul(std::mem::size_of::<MataReal>());
                    self.total_bufs -= 1;
                    self.total_bytes = self.total_bytes.saturating_sub(cap_bytes);
                    self.hits += 1;
                    debug_assert!(v.capacity() >= len);
                    return Some(v);
                }
            }
            candidates &= candidates - 1;
        }
        None
    }

    #[inline]
    fn evict_one(&mut self) -> bool {
        if self.nonempty_mask == 0 {
            return false;
        }
        let cur = (self.evict_cursor as usize) % NUM_BUCKETS;
        let high = self.nonempty_mask & !((1u32 << cur) - 1);
        let b = if high != 0 {
            high.trailing_zeros() as usize
        } else {
            self.nonempty_mask.trailing_zeros() as usize
        };
        let bucket = &mut self.buckets[b];
        let old = bucket.swap_remove(0);
        if bucket.is_empty() {
            self.nonempty_mask &= !(1u32 << b);
        }
        let old_bytes = old
            .capacity()
            .saturating_mul(std::mem::size_of::<MataReal>());
        self.total_bufs -= 1;
        self.total_bytes = self.total_bytes.saturating_sub(old_bytes);
        self.evict_cursor = ((b + 1) % NUM_BUCKETS) as u8;
        true
    }

    #[inline]
    fn recycle_vec(&mut self, v: Vec<MataReal>) -> bool {
        let cap = v.capacity();
        if cap < MIN_POOL_ELEMS {
            return false;
        }
        let Some(cap_bytes) = cap.checked_mul(std::mem::size_of::<MataReal>()) else {
            return false;
        };
        if cap_bytes > MAX_SCRATCH_BYTES {
            return false;
        }
        let b = bucket_idx(cap);
        if self.buckets[b].len() >= MAX_PER_BUCKET {
            let old = self.buckets[b].swap_remove(0);
            let old_bytes = old
                .capacity()
                .saturating_mul(std::mem::size_of::<MataReal>());
            self.total_bufs -= 1;
            self.total_bytes = self.total_bytes.saturating_sub(old_bytes);
        }
        while self.total_bufs >= MAX_SCRATCH_BUFFERS
            || self.total_bytes.saturating_add(cap_bytes) > MAX_SCRATCH_BYTES
        {
            if !self.evict_one() {
                break;
            }
        }
        if self.buckets[b].try_reserve(1).is_err() {
            return false;
        }
        self.buckets[b].push(v);
        self.nonempty_mask |= 1u32 << b;
        self.total_bufs += 1;
        self.total_bytes += cap_bytes;
        self.recycles += 1;
        debug_assert!(self.total_bytes <= MAX_SCRATCH_BYTES);
        debug_assert!(self.total_bufs <= MAX_SCRATCH_BUFFERS);
        true
    }
}

struct PoolEntry {
    #[cfg(test)]
    thread: std::thread::ThreadId,
    weak: Weak<Mutex<ScratchPoolInner>>,
}

/// Process-wide OOM eviction registry (zero TLS destructors, safe on native & wasm32).
static GLOBAL_SCRATCH_POOLS: Mutex<Vec<PoolEntry>> = Mutex::new(Vec::new());

/// Evict retained scratch buffers owned by live `MataVm` pools (scoped to the current thread under
/// `#[cfg(test)]` so parallel unit tests stay isolated, and process-wide in production).
/// Returns `true` iff at least one retained byte was freed (signaling that the caller's failed
/// allocation is worth retrying once).
#[cold]
#[inline(never)]
pub(crate) fn evict_thread_scratch_pools() -> bool {
    let Ok(mut list) = GLOBAL_SCRATCH_POOLS.try_lock() else {
        return false;
    };
    #[cfg(test)]
    let cur = std::thread::current().id();
    let mut freed = false;
    list.retain(|entry| {
        let Some(arc) = entry.weak.upgrade() else {
            return false;
        };
        #[cfg(test)]
        if entry.thread != cur {
            return true;
        }
        if let Ok(mut guard) = arc.try_lock()
            && guard.total_bytes > 0
        {
            guard.clear();
            freed = true;
        }
        true
    });
    freed
}

#[derive(Debug)]
pub(crate) struct ScratchPool {
    // Execution context shared by the tree and bytecode product paths.
    // Cloning for a worker clears this along with the scratch buffers.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) product_rows: Option<(usize, usize, crate::host::ProductRows)>,
    inner: Arc<Mutex<ScratchPoolInner>>,
    registered: bool,
}

impl Default for ScratchPool {
    #[inline]
    fn default() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            product_rows: None,
            inner: Arc::new(Mutex::new(ScratchPoolInner::default())),
            registered: false,
        }
    }
}

impl Clone for ScratchPool {
    #[inline]
    fn clone(&self) -> Self {
        // Contract: cloned `MataVm` instances start with an empty ScratchPool.
        Self::default()
    }
}

impl ScratchPool {
    /// Lazily register this pool in `GLOBAL_SCRATCH_POOLS` the first time it retains a buffer.
    #[cold]
    #[inline(never)]
    fn register_slow(&mut self) {
        let weak = Arc::downgrade(&self.inner);
        let Ok(mut list) = GLOBAL_SCRATCH_POOLS.lock() else {
            return;
        };
        let mut present = false;
        list.retain(|entry| {
            if entry.weak.strong_count() == 0 {
                return false;
            }
            if Weak::ptr_eq(&entry.weak, &weak) {
                present = true;
            }
            true
        });
        if !present {
            if list.try_reserve(1).is_err() {
                return;
            }
            list.push(PoolEntry {
                #[cfg(test)]
                thread: std::thread::current().id(),
                weak,
            });
        }
        self.registered = true;
    }

    #[inline]
    #[must_use]
    pub(crate) fn retained_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .total_bytes
    }

    #[inline]
    #[must_use]
    pub(crate) fn retained_buffers(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .total_bufs
    }

    #[inline]
    #[must_use]
    pub(crate) fn stats(&self) -> (u64, u64) {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (g.hits, g.recycles)
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }

    /// Take an empty `Vec<MataReal>` with capacity for `rows * cols` elements from the pool if a
    /// suitably sized buffer exists (`len <= cap <= len + max(len / 4, 64)`), or fallibly allocate
    /// via [`alloc_elements`] (`r(3900)` on overflow/OOM, self-evicting retained buffers first).
    #[inline]
    pub(crate) fn take_reals(
        &mut self,
        rows: usize,
        cols: usize,
    ) -> MataResult<(Vec<MataReal>, bool)> {
        let len = checked_len(rows, cols)?;
        let had_any = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(mut v) = inner.pop_matching(len) {
                v.clear();
                return Ok((v, true));
            }
            inner.nonempty_mask != 0
        };
        // Mutex is unlocked before `alloc_elements` so `evict_thread_scratch_pools` can evict this
        // pool without contention if the OS/WASM allocator hits a memory limit.
        if had_any && !self.registered {
            self.register_slow();
        }
        Ok((alloc_elements::<MataReal>(rows, cols)?, false))
    }

    /// Take a `Vec<MataReal>` of exact length `rows * cols` filled with `fill`, reusing a pooled
    /// buffer when available (zero heap allocation on pool hit) or fallibly allocating via
    /// [`alloc_filled`].
    #[inline]
    pub(crate) fn take_filled_reals(
        &mut self,
        rows: usize,
        cols: usize,
        fill: MataReal,
    ) -> MataResult<Vec<MataReal>> {
        let len = checked_len(rows, cols)?;
        let had_any = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(mut v) = inner.pop_matching(len) {
                v.clear();
                v.resize(len, fill);
                return Ok(v);
            }
            inner.nonempty_mask != 0
        };
        if had_any && !self.registered {
            self.register_slow();
        }
        alloc_filled(rows, cols, fill)
    }

    /// Take a `Vec<MataReal>` of exact length `rows * cols` whose contents are unspecified (stale
    /// cells of a recycled buffer, else zeros) for a caller that writes every cell. Skips the
    /// redundant fill of [`Self::take_filled_reals`]; debug builds poison it with missings so a
    /// skipped cell cannot go unnoticed.
    #[inline]
    pub(crate) fn take_overwritten_reals(
        &mut self,
        rows: usize,
        cols: usize,
    ) -> MataResult<Vec<MataReal>> {
        let len = checked_len(rows, cols)?;
        let had_any = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(mut v) = inner.pop_matching(len) {
                v.truncate(len);
                v.resize(len, MataReal::ZERO);
                if cfg!(debug_assertions) {
                    v.fill(MataReal::MISSING);
                }
                return Ok(v);
            }
            inner.nonempty_mask != 0
        };
        if had_any && !self.registered {
            self.register_slow();
        }
        let fill = if cfg!(debug_assertions) {
            MataReal::MISSING
        } else {
            MataReal::ZERO
        };
        alloc_filled(rows, cols, fill)
    }

    /// Attempt to recycle a uniquely-owned `Vec<MataReal>` into the pool without exceeding
    /// [`MAX_SCRATCH_BYTES`] or [`MAX_SCRATCH_BUFFERS`]. Returns `true` iff retained.
    #[inline]
    pub(crate) fn recycle_vec(&mut self, v: Vec<MataReal>) -> bool {
        if !self.registered {
            self.register_slow();
        }
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .recycle_vec(v)
    }

    /// Attempt to recover and recycle a uniquely-owned dense [`RealMatrix`]'s backing buffer.
    /// Shared (`Arc::strong_count > 1`), scalar, and empty matrices are ignored with zero clone.
    #[inline]
    pub(crate) fn recycle_real_matrix(&mut self, m: RealMatrix) -> bool {
        if let Some(v) = m.try_into_unique_vec() {
            self.recycle_vec(v)
        } else {
            false
        }
    }
}
