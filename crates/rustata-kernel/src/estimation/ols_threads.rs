//! Scheduling for ordinary least squares. The solver still owns all chunk boundaries.

use crate::parallel::{CHUNK_SIZE, PARALLEL_OLS_ROW_THRESHOLD};

/// One worker per substantial Gram block. With one to three slopes, let
/// each worker handle two blocks once four workers are busy. A few tail
/// rows still get processed, but do not justify starting another worker.
fn workers(rows: usize, slopes: usize, limit: usize) -> usize {
    if limit <= 1 || rows < PARALLEL_OLS_ROW_THRESHOLD {
        return 1;
    }
    let blocks = rows / CHUNK_SIZE + usize::from(rows % CHUNK_SIZE >= CHUNK_SIZE / 2);
    let budget = if slopes <= 3 {
        blocks.div_ceil(2).max(4)
    } else {
        blocks
    };
    limit.min(blocks).min(budget).max(1)
}

/// A topology lookup on Linux reads one file per logical CPU. Amortize it
/// over nearby fits on the calling thread. This is only a scheduling hint:
/// the live session limit is applied on every call, even on a cache hit.
#[cfg(target_os = "linux")]
fn physical_budget(limit: usize) -> usize {
    use std::cell::Cell;
    use std::time::{Duration, Instant};
    thread_local! {
        static CORES: Cell<Option<(Instant, usize)>> = const { Cell::new(None) };
    }
    CORES.with(|cache| {
        if let Some((since, cores)) = cache.get()
            && since.elapsed() < Duration::from_secs(1)
        {
            return limit.min(cores);
        }
        let cores = crate::parallel::physical_limit(usize::MAX);
        cache.set(Some((Instant::now(), cores)));
        limit.min(cores)
    })
}

pub(super) fn for_fit(rows: usize, slopes: usize, limit: usize, packed: bool) -> usize {
    // Converting a short packed design adds work but no longer needs a
    // separate parallel pass. Keep two adjacent row blocks per worker
    // for narrow designs. Wider products have enough work per block.
    let count = if packed && slopes <= 12 {
        workers(rows, 3, limit)
    } else {
        workers(rows, slopes, limit)
    };
    #[cfg(target_os = "linux")]
    if count > 1 {
        return physical_budget(count);
    }
    count
}

#[cfg(test)]
mod tests {
    use super::workers;
    use crate::parallel::CHUNK_SIZE as C;

    #[test]
    fn narrow_fits_amortize_dispatch_without_counting_a_tiny_tail() {
        assert_eq!(workers(2 * C - 1, 2, 32), 1);
        assert_eq!(workers(2 * C, 2, 32), 2);
        assert_eq!(workers(4 * C + 3, 2, 32), 4);
        assert_eq!(workers(16 * C + 3, 2, 32), 8);
        assert_eq!(workers(16 * C + 3, 8, 32), 16);
        assert_eq!(workers(16 * C + C / 2, 8, 32), 17);
    }

    #[test]
    fn respect_the_current_ceiling_even_with_uneven_chunks() {
        for limit in [1, 3, 8, 16, 32] {
            for k in [0, 1, 2, 8, 100] {
                for rows in [0, C, 2 * C, 3 * C + 1, 64 * C, usize::MAX] {
                    let n = workers(rows, k, limit);
                    assert!((1..=limit).contains(&n));
                    assert!(n <= rows.div_ceil(C).max(1));
                }
            }
        }
    }
}
