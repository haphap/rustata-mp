//! Row-major data blocks in solver row order (plan sec. 1.5).

use std::mem::MaybeUninit;

use rayon::prelude::*;

use crate::error::RfError;
use crate::par::{CHUNK, Pool, alloc_uninit, alloc_vec, assume_init, dispatch_width, width};

/// Bytes of the rows that [`by_blocks`] turns at once: they stay in the cache of one core.
const BLOCK_BYTES: usize = 1 << 20;

/// `out[k*R + j] = cols[j][order[k]]`. The columns may have more values than `order` asks for.
///
/// Two ways lead there. Where rows that follow each other in `order` lie together in the data, or
/// everything fits in the cache, the columns are read directly. Otherwise nearly every value would
/// be a read of its own from main memory, and [`by_blocks`] goes over the data in their own order.
pub fn gather_rows(order: &[u32], cols: &[&[f64]], pool: &Pool) -> Result<Vec<f64>, RfError> {
    let (n, r) = (order.len(), cols.len());
    if r > 1 && n * r * size_of::<f64>() > BLOCK_BYTES && !reads_stay_close(order) {
        return by_blocks(order, cols, pool);
    }
    new_block(n, r, |out| {
        let read = |(o, places): (&mut [MaybeUninit<f64>], &[u32])| dispatch_width!(r, false, read_rows(cols, places, o, r));
        if n <= CHUNK || pool.threads() <= 1 {
            read((out, order));
        } else {
            pool.install(|| out.par_chunks_mut(CHUNK * r).zip(order.par_chunks(CHUNK)).for_each(read));
        }
        Ok(())
    })
}

/// The columns with only the values `kept`, whose order is that of the columns.
pub(crate) fn pack(kept: &[u32], cols: &[&[f64]], pool: &Pool) -> Result<Vec<Vec<f64>>, RfError> {
    cols.iter().map(|col| gather_rows(kept, &[col], pool)).collect()
}

/// An n x r row-major block that `write` fills, without a zeroing pass. `write` has to write every
/// value.
fn new_block(n: usize, r: usize, write: impl FnOnce(&mut [MaybeUninit<f64>]) -> Result<(), RfError>) -> Result<Vec<f64>, RfError> {
    if r == 0 || n == 0 {
        return Ok(Vec::new());
    }
    let mut out = alloc_uninit::<f64>(n * r)?;
    write(&mut out)?;
    // SAFETY: `write` wrote every value of every row.
    Ok(unsafe { assume_init(out) })
}

/// The rows `places` of the columns.
fn read_rows<const R: usize, const _B: bool>(cols: &[&[f64]], places: &[u32], out: &mut [MaybeUninit<f64>], r: usize) {
    let r = width::<R>(r);
    for (row, &k) in out.chunks_exact_mut(r).zip(places) {
        for (v, col) in row.iter_mut().zip(cols) {
            v.write(col[k as usize]);
        }
    }
}

/// Whether most reads of a column in this order find their value beside one that was read a short
/// while ago: data sorted by the solver's order, and panels sorted by time, where the rows of one
/// level come from as many places as there are periods. Looks at a few stretches of the order.
fn reads_stay_close(order: &[u32]) -> bool {
    const STRETCH: usize = 2048;
    /// Values in a cache line.
    const LINE: u32 = 8;
    const SLOT_BITS: u32 = 12;
    let n = order.len();
    let stretches = n.div_ceil(STRETCH).min(8);
    let (mut read, mut far) = (0usize, 0usize);
    let mut recent = [u32::MAX; 1 << SLOT_BITS];
    for s in 0..stretches {
        let lo = (n - STRETCH.min(n)) / (stretches - 1).max(1) * s;
        for &k in &order[lo..(lo + STRETCH).min(n)] {
            let line = k / LINE;
            // Mixed, or the periods of a balanced panel would take each other's slots.
            let slot = &mut recent[(line.wrapping_mul(0x9E37_79B1) >> (32 - SLOT_BITS)) as usize];
            far += usize::from(*slot != line);
            *slot = line;
            read += 1;
        }
    }
    far * 10 <= read * 3
}

/// [`gather_rows`] over the data in their own order, a block at a time: its rows go into a buffer
/// that stays in the cache, and from there to their places. So the columns are read from front to
/// back, a row costs one jump in memory, and there is no second block of the size of the data,
/// whose fresh pages cost more than the copying.
fn by_blocks(order: &[u32], cols: &[&[f64]], pool: &Pool) -> Result<Vec<f64>, RfError> {
    let (n, r) = (order.len(), cols.len());
    // Few enough rows for the 16 bits of `Move`.
    let shift = (BLOCK_BYTES / (r * size_of::<f64>())).max(1).ilog2().clamp(8, 16);
    let size = 1usize << shift;
    let data = cols[0].len();
    let blocks = data.div_ceil(size);
    let parallel = pool.threads() > 1 && n > CHUNK;

    // For each chunk of the result its moves, block by block of the data.
    let sort_moves = |places: &[u32]| -> Result<Moves, RfError> {
        let mut starts = alloc_vec(blocks + 1, 0u32)?;
        for &k in places {
            starts[(k >> shift) as usize + 1] += 1;
        }
        for b in 0..blocks {
            starts[b + 1] += starts[b];
        }
        let mut next = alloc_vec(blocks + 1, 0u32)?;
        next.copy_from_slice(&starts);
        let mut moves = alloc_vec(places.len(), Move::default())?;
        for (to, &k) in places.iter().enumerate() {
            let at = &mut next[(k >> shift) as usize];
            moves[*at as usize] = Move { from: (k as usize & (size - 1)) as u16, to: to as u16 };
            *at += 1;
        }
        Ok(Moves { starts, moves })
    };
    let moves: Vec<Moves> = if parallel {
        pool.install(|| order.par_chunks(CHUNK).map(sort_moves).collect::<Result<_, RfError>>())?
    } else {
        order.chunks(CHUNK).map(sort_moves).collect::<Result<_, RfError>>()?
    };

    let together = if parallel { pool.threads().min(blocks) } else { 1 };
    let len = size.min(data) * r;
    let mut buffers = alloc_vec(together * len, 0.0f64)?;
    new_block(n, r, |out| {
        for first in (0..blocks).step_by(together) {
            let turn = |(i, buffer): (usize, &mut [f64])| {
                let lo = (first + i) * size;
                if lo < data {
                    let rows = size.min(data - lo);
                    dispatch_width!(r, false, turn_rows(cols, lo, &mut buffer[..rows * r], r));
                }
            };
            let put = |out: &mut [MaybeUninit<f64>], moves: &Moves, buffers: &[f64]| {
                for (block, buffer) in (first..blocks).zip(buffers.chunks(len)) {
                    dispatch_width!(r, false, put_rows(moves.of(block), buffer, out, r));
                }
            };
            if parallel {
                pool.install(|| {
                    buffers.par_chunks_mut(len).enumerate().for_each(turn);
                    out.par_chunks_mut(CHUNK * r).zip(&moves).for_each(|(o, m)| put(o, m, &buffers));
                });
            } else {
                turn((0, &mut buffers));
                out.chunks_mut(CHUNK * r).zip(&moves).for_each(|(o, m)| put(o, m, &buffers));
            }
        }
        Ok(())
    })
}

/// One row on its way from a block of the data to a chunk of the result.
#[derive(Clone, Copy, Default)]
struct Move {
    from: u16,
    to: u16,
}

/// The moves into one chunk of the result, sorted by the block of the data they start from.
struct Moves {
    starts: Vec<u32>,
    moves: Vec<Move>,
}

impl Moves {
    fn of(&self, block: usize) -> &[Move] {
        &self.moves[self.starts[block] as usize..self.starts[block + 1] as usize]
    }
}

/// The columns from row `lo` on as rows.
fn turn_rows<const R: usize, const _B: bool>(cols: &[&[f64]], lo: usize, out: &mut [f64], r: usize) {
    let r = width::<R>(r);
    for (k, row) in (lo..).zip(out.chunks_exact_mut(r)) {
        for (v, col) in row.iter_mut().zip(cols) {
            *v = col[k];
        }
    }
}

fn put_rows<const R: usize, const _B: bool>(moves: &[Move], from: &[f64], to: &mut [MaybeUninit<f64>], r: usize) {
    let r = width::<R>(r);
    for m in moves {
        let (a, b) = (usize::from(m.from) * r, usize::from(m.to) * r);
        for (v, &x) in to[b..b + r].iter_mut().zip(&from[a..a + r]) {
            v.write(x);
        }
    }
}

/// Row-order values -> kept order: `out[order[k]] = v[k]`.
pub fn to_kept_order(order: &[u32], v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; v.len()];
    for (k, &o) in order.iter().enumerate() {
        out[o as usize] = v[k];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::par::with_pool;
    use crate::rng::SplitMix64;

    #[test]
    fn every_value_arrives_at_its_place() {
        let mut g = SplitMix64::new(11);
        for n in [0usize, 1, 7, 33, 4000, CHUNK + 1, 70_001] {
            let mut random: Vec<u32> = (0..n as u32).collect();
            for i in (1..n).rev() {
                random.swap(i, (g.next_u64() % (i as u64 + 1)) as usize);
            }
            let periods = (n / 20).max(1);
            let mut panel: Vec<u32> = (0..n as u32).collect();
            panel.sort_by_key(|&k| k as usize % periods);
            if n > 4 * CHUNK {
                assert!(reads_stay_close(&panel) && !reads_stay_close(&random), "{n}");
            }
            for r in [0usize, 1, 2, 5, 12, 13, 29] {
                let cols: Vec<Vec<f64>> = (0..r).map(|_| (0..n).map(|_| f64::from_bits(g.next_u64())).collect()).collect();
                let views: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
                // Without some rows, as after singletons: the last of the data among those that stay.
                let fewer: Vec<u32> = random.iter().copied().filter(|k| k % 3 != 0 || *k as usize + 9 > n).collect();
                for order in [&(0..n as u32).collect(), &panel, &random, &fewer] {
                    let want: Vec<u64> = order.iter().flat_map(|&k| views.iter().map(move |c| c[k as usize].to_bits())).collect();
                    for threads in [1, 3] {
                        with_pool(threads, |pool| {
                            let bits = |v: Vec<f64>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                            assert!(bits(gather_rows(order, &views, pool).unwrap()) == want, "{n} rows, {r} columns, {threads} threads");
                            if r > 0 {
                                assert!(bits(by_blocks(order, &views, pool).unwrap()) == want, "{n} rows, {r} columns, {threads} threads, by blocks");
                            }
                        })
                        .unwrap();
                    }
                }
            }
        }
    }
}
