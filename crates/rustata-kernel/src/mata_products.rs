//! Bounded parallelism for ordinary real Mata products. Split the output by
//! complete rows only. The single-threaded SIMD kernel owns each dot product.
use rayon::prelude::*;
use rustata_mata::MataReal;

// One unit is one scalar multiply and add. Require enough work to amortize
// dispatch and synchronization, including waking workers of a large pool.
const MIN_WORK: usize = 512 * 1024;
const WORK_PER_WORKER: usize = 64 * 1024;
const ROW_TILE: usize = 4;

fn block_rows(threads: usize, n: usize, k: usize, m: usize) -> Option<usize> {
    if threads <= 1 || n < 2 * ROW_TILE || k < 2 || m < 2 {
        return None;
    }
    let work = n.saturating_mul(k).saturating_mul(m);
    if work < MIN_WORK.max(threads.saturating_mul(WORK_PER_WORKER)) {
        return None;
    }
    // One task per useful worker on medium problems. Large products get
    // more tiles to keep the last slow worker from holding up the rest.
    let tasks = if work < 4 * 1024 * 1024 {
        threads.min(8)
    } else if work < 32 * 1024 * 1024 {
        threads.min(16)
    } else {
        threads.saturating_mul(4)
    };
    let tiles = n.div_ceil(ROW_TILE);
    let rows = tiles.div_ceil(tasks).saturating_mul(ROW_TILE);
    (rows < n).then_some(rows)
}

pub(crate) fn dispatch(
    pool_threads: usize,
    threads: usize,
    k: usize,
    m: usize,
    out: &mut [MataReal],
    fill: &(dyn Fn(usize, &mut [MataReal]) -> bool + Sync),
) -> Option<bool> {
    let n = out.len().checked_div(m)?;
    let mut rows = block_rows(threads, n, k, m)?;
    // A smaller MP cap must not evict the session's pool. Submit at most
    // one row block per permitted worker when the pool is larger.
    if threads < pool_threads {
        rows = rows.max(n.div_ceil(threads).next_multiple_of(ROW_TILE));
    }
    crate::parallel::try_run_in_pool(pool_threads, || {
        out.par_chunks_mut(rows * m)
            .enumerate()
            .map(|(i, dst)| fill(i * rows, dst))
            // Never short circuit on an overflow: other tiles must be filled.
            .reduce(|| false, |a, b| a | b)
    })
}
