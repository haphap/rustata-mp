//! Multi-core CPU parallelism runtime (free Stata/MP scaling).
//!
//! Design invariants:
//! - **Single-owner processor control:** Every session carries `processors` in `1..=processors_max`
//!   (initialized from `RUSTATA_THREADS` -> `RAYON_NUM_THREADS` -> `available_parallelism()`, or
//!   explicit `--threads` / `set processors`).
//! - **Zero global pool pollution & bounded worker count:** Parallel kernels execute ONLY inside a
//!   bounded single-slot cached `rayon::ThreadPool` via [`try_run_in_pool`]. If `threads <= 1` or
//!   thread-pool creation fails (e.g. under tight `RLIMIT_NPROC`), [`try_run_in_pool`] returns
//!   `None` and callers fall back to genuine serial code — never touching Rayon's global pool or
//!   mutating `faer`'s global parallelism (which stays pinned to `Par::Seq`).
//! - **Deterministic reductions & tie-breaking:** Every parallel sorting, grouping, wrangling, and
//!   column-summary reduction either preserves exact tie order (`(key, row_idx)` / stable merge) or
//!   combines fixed-size [`CHUNK_SIZE`] chunks in ascending chunk order so results are bit-identical
//!   across `threads = 2, 4, 8, ...` (except wide `faer` QR, which can vary at ~1e-14 across core
//!   counts).
//! - **WASM cleanliness:** Under `target_arch = "wasm32"`, all entrypoints compile with zero `rayon`
//!   dependency and execute synchronously on the single thread.

#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, Mutex, OnceLock};

#[cfg(not(target_arch = "wasm32"))]
mod busy;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use busy::{is_worth_threads, leaves_room_for};

/// The browser has one thread.
#[cfg(target_arch = "wasm32")]
pub(crate) fn is_worth_threads(_amount: usize, _limit: usize) -> bool {
    false
}

/// Limit only work added by Rustata/MP. Resolve against the current session
/// ceiling at dispatch time, so changes to `set processors` remain reversible.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MpThreads {
    #[default]
    Auto,
    Limit(std::num::NonZeroUsize),
}

impl std::str::FromStr for MpThreads {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        if value.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if value.bytes().all(|b| b.is_ascii_digit())
            && let Ok(n) = value.parse()
        {
            return Ok(Self::Limit(n));
        }
        Err("expected auto or a positive integer")
    }
}

impl std::fmt::Display for MpThreads {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Limit(n) => n.fmt(f),
        }
    }
}

/// Fixed chunk size for deterministic chunk-ordered reductions (aligned with `fixreg-core`).
pub(crate) const CHUNK_SIZE: usize = 16_384;

// The limits of light work are asked with [`is_worth_threads`], which raises them while other
// programs use the processors.

/// Row threshold above which parallel sorting activates when `threads > 1`.
pub(crate) const PARALLEL_SORT_THRESHOLD: usize = 32_768;

/// Cell (`n_obs * n_vars`) threshold above which parallel row permutation activates.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const PARALLEL_PERMUTE_CELL_THRESHOLD: usize = 200_000;

/// Row threshold above which parallel `group_rows_sorted` activates.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const PARALLEL_GROUP_THRESHOLD: usize = 32_768;

/// Row threshold above which parallel `collapse` group reductions activate.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const PARALLEL_COLLAPSE_THRESHOLD: usize = 32_768;

/// Cell threshold above which parallel `merge` column gathers activate.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const PARALLEL_MERGE_CELL_THRESHOLD: usize = 200_000;

/// Row threshold above which parallel `egen` group reductions activate.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const PARALLEL_EGEN_THRESHOLD: usize = 32_768;

/// Row threshold above which within-column chunked summary/histogram scans activate.
pub(crate) const PARALLEL_SUMMARY_ROW_THRESHOLD: usize = 262_144;

/// Row threshold for tall regression designs, including centering, screening and fitted values.
pub(crate) const PARALLEL_OLS_ROW_THRESHOLD: usize = 32_768;

/// Row threshold above which pure `BoundNumExpr` evaluations (`generate`, `replace`, `egen`, `if`)
/// parallelize across fixed chunks via `try_run_in_pool`.
pub(crate) const PARALLEL_EXPR_THRESHOLD: usize = 32_768;

/// Maximum logical CPUs available on this host (`1` on `wasm32`).
#[must_use]
pub fn host_processors_max() -> usize {
    #[cfg(target_arch = "wasm32")]
    {
        1
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .max(1)
    }
}

/// Count distinct cores represented in this thread's allowed CPU set. On
/// systems without topology information, keep the session's logical limit.
pub(crate) fn physical_limit(limit: usize) -> usize {
    #[cfg(target_os = "linux")]
    if limit > 1
        && let Some(cores) = allowed_cores()
    {
        return limit.min(cores);
    }
    limit
}

#[cfg(target_os = "linux")]
fn allowed_cores() -> Option<usize> {
    use std::collections::BTreeSet;
    // Read affinity for this fit. It may change between commands in a session.
    let status = std::fs::read_to_string("/proc/thread-self/status").ok()?;
    let list = status
        .lines()
        .find_map(|s| s.strip_prefix("Cpus_allowed_list:"))?;
    let mut siblings = BTreeSet::new();
    for group in list.trim().split(',') {
        let (lo, hi) = group.split_once('-').unwrap_or((group, group));
        let (lo, hi) = (lo.parse::<usize>().ok()?, hi.parse::<usize>().ok()?);
        for cpu in lo..=hi {
            let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
            let set = std::fs::read_to_string(path).ok()?;
            if set.trim().is_empty() {
                return None;
            }
            siblings.insert(set);
        }
    }
    (!siblings.is_empty()).then_some(siblings.len())
}

/// Resolve the default session processor count from environment variables:
/// `RUSTATA_THREADS` takes precedence over `RAYON_NUM_THREADS`, falling back to `max`.
#[must_use]
pub fn default_processors_from_env(max: usize) -> usize {
    let max = max.max(1);
    #[cfg(target_arch = "wasm32")]
    {
        let _ = max;
        1
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        for key in ["RUSTATA_THREADS", "RAYON_NUM_THREADS"] {
            if let Ok(raw) = std::env::var(key)
                && let Ok(n) = raw.trim().parse::<usize>()
                && n >= 1
            {
                return n.clamp(1, max);
            }
        }
        max
    }
}

#[cfg(not(target_arch = "wasm32"))]
type CachedPoolSlot = Mutex<Option<(usize, Arc<rayon::ThreadPool>)>>;

#[cfg(not(target_arch = "wasm32"))]
static CACHED_POOL: OnceLock<CachedPoolSlot> = OnceLock::new();

/// The pool of `threads` workers, which lasts until another size is asked for.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn cached_pool(threads: usize) -> Option<Arc<rayon::ThreadPool>> {
    if threads <= 1 {
        return None;
    }
    let slot = CACHED_POOL.get_or_init(|| Mutex::new(None));
    let mut guard = slot
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let cached = |size: usize| guard.as_ref().filter(|(cached, _)| *cached == size);
    if let Some((_, pool)) = cached(threads) {
        return Some(Arc::clone(pool));
    }
    // This reads several files, so only when the pool of the last call does not fit.
    let max = host_processors_max();
    if max <= 1 {
        return None;
    }
    let clamped = threads.clamp(2, max);
    if let Some((_, pool)) = cached(clamped) {
        return Some(Arc::clone(pool));
    }
    // Drop any previous pool before building a new size so OS worker counts never accumulate
    // quadratically across `set processors` changes.
    *guard = None;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(clamped)
        .thread_name(move |idx| format!("rustata-mp-{clamped}-{idx}"))
        // They also run whole commands (`runtime::repetitions`), which need more than the usual 2 MB.
        .stack_size(16 << 20)
        .exit_handler(|_| crate::heap::release_heap_of_ending_thread())
        .build()
        .ok()
        .map(Arc::new)?;
    *guard = Some((clamped, Arc::clone(&pool)));
    Some(pool)
}

/// Runs `f` once on every thread of the cached pool, as soon as it has nothing else to do. Does not
/// wait for them.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub(crate) fn on_every_worker(f: fn()) {
    if let Some(slot) = CACHED_POOL.get() {
        let guard = slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((_, pool)) = guard.as_ref() {
            pool.spawn_broadcast(move |_| f());
        }
    }
}

/// Drop any cached worker pool (called when resetting a session to `set processors 1`).
pub(crate) fn clear_cached_pool() {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(slot) = CACHED_POOL.get() {
        let mut guard = slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = None;
    }
}

/// Execute `f` inside a bounded cached `rayon::ThreadPool` of `threads` workers.
///
/// Returns `None` if `threads <= 1`, the host has only 1 CPU, or thread-pool creation fails
/// (for instance under a strict `RLIMIT_NPROC`). Callers MUST run a genuinely serial fallback
/// when `None` is returned rather than invoking Rayon parallel iterators on the global pool.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn try_run_in_pool<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> Option<R> {
    // A thread of the pool that runs a whole command shares the work with the others.
    if threads > 1 && rayon::current_thread_index().is_some() {
        return Some(f());
    }
    let pool = cached_pool(threads)?;
    Some(pool.install(f))
}

/// `len` cells that several threads fill in blocks of up to `N`: `fill` gets the place of its first
/// cell and the cells, which are all `empty`. Also returns the sum of what `fill` returns. `None`
/// like [`try_run_in_pool`].
///
/// The threads that fill the new memory are the first to touch it. One thread that cleared it
/// before would take longer than several need for cheap cells.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn collect_blocks<T: Copy + Send + Sync, S, const N: usize>(
    threads: usize,
    len: usize,
    empty: T,
    state: impl Fn() -> S + Send + Sync,
    fill: impl Fn(&mut S, usize, &mut [T]) -> usize + Send + Sync,
) -> Option<(Vec<T>, usize)> {
    use rayon::prelude::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Adds what one thread has counted to the total when the thread is done.
    struct Tally<'a> {
        total: &'a AtomicUsize,
        count: usize,
    }
    impl Drop for Tally<'_> {
        fn drop(&mut self) {
            self.total.fetch_add(self.count, Ordering::Relaxed);
        }
    }

    let total = AtomicUsize::new(0);
    let mut cells = try_run_in_pool(threads, || {
        let blocks: Vec<[T; N]> = (0..len.div_ceil(N))
            .into_par_iter()
            .with_min_len((CHUNK_SIZE / N).max(1))
            .map_init(
                || {
                    let total = &total;
                    (Tally { total, count: 0 }, state())
                },
                |(tally, state), block| {
                    let mut cells = [empty; N];
                    let start = block * N;
                    tally.count += fill(state, start, &mut cells[..(len - start).min(N)]);
                    cells
                },
            )
            .collect();
        blocks.into_flattened()
    })?;
    cells.truncate(len);
    Some((cells, total.into_inner()))
}

/// Calls `f` for every task, on several of the `threads` workers if there is more than one task.
/// The tasks run in any order and at the same time, so none may need the result of another.
/// Without a pool (see [`try_run_in_pool`]) and in the browser they run one after the other.
#[cfg_attr(target_arch = "wasm32", allow(unused_mut, unused_variables))]
pub(crate) fn for_each_task<T: Send>(threads: usize, mut tasks: Vec<T>, f: impl Fn(T) + Sync) {
    #[cfg(not(target_arch = "wasm32"))]
    if tasks.len() > 1 {
        use rayon::prelude::*;
        try_run_in_pool(threads, || {
            let tasks = std::mem::take(&mut tasks);
            tasks.into_par_iter().with_max_len(1).for_each(&f);
        });
    }
    // What the pool did not take.
    tasks.into_iter().for_each(f);
}

/// Split a row-major output into disjoint ranges. The callback receives the
/// first row index and must compute each row independently of all other rows.
pub(crate) fn for_each_output_block(
    out: &mut [f64],
    width: usize,
    threads: usize,
    fill: impl Fn(usize, &mut [f64]) + Sync,
) {
    if out.is_empty() {
        return;
    }
    if threads <= 1 || out.len() / width < PARALLEL_OLS_ROW_THRESHOLD {
        fill(0, out);
        return;
    }
    const ROWS: usize = 4096;
    let tasks = out.chunks_mut(width * ROWS).enumerate().collect();
    for_each_task(threads, tasks, |(i, block)| fill(i * ROWS, block));
}
