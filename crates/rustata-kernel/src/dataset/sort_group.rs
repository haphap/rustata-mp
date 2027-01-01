//! Parallel partitioned radix sorting, prefix-key string/multi-key packing,
//! parallel partitioned FxHash CSR grouping, and L2-blocked bijection permutation.
//!
//! Design invariants:
//! - **100% bit-identical determinism:** Every parallel path produces the exact same row order
//!   and group boundaries as `threads == 1`, including exact Stata missing order
//!   (`finite < . < .a < ... < .z`), `-0.0 == +0.0` canonicalization, byte-lexicographic string
//!   order (including raw non-UTF-8 bytes and binary `strL` with embedded NULs), and stable
//!   tie-breaking.
//! - **Bounded worker pool & clean `wasm32` build:** All parallelism executes strictly inside
//!   `crate::parallel::try_run_in_pool` under `#[cfg(not(target_arch = "wasm32"))]`, with a
//!   genuine serial fallback when `try_run_in_pool` returns `None` (e.g., `RLIMIT_NPROC=1`).
//! - **Zero `unsafe`:** Disjoint parallel scatters use borrow-checker-verified `split_at_mut`.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

#[cfg(not(target_arch = "wasm32"))]
use super::FxHasher;
use super::types::{ColumnData, FixedStrColumn, StrLValue};
use super::{FxBuildHasher, RowGroups, RowSource, StataVariable, hash_row_cols};

#[inline]
fn should_child_par(use_par: bool, len: usize) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use_par && len >= crate::parallel::PARALLEL_SORT_THRESHOLD
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (use_par, len);
        false
    }
}

/// Row count below which a radix bucket finishes via in-cache `sort_unstable`.
const RADIX_BASE_THRESHOLD: usize = 128;

/// Row count below which a 1-2 active-byte serial bucket uses direct L2-cache LSD passes.
const RADIX_SERIAL_LSD_MAX: usize = 16_384;

/// Number of hash partitions for parallel partitioned FxHash CSR grouping.
#[cfg(not(target_arch = "wasm32"))]
const CSR_HASH_PARTITIONS: usize = 64;

/// Minimum row count to activate 2-pass L2-blocked permutation (below this, an 8 B column fits
/// comfortably in L2/L3 cache and direct gather avoids plan setup overhead).
pub(crate) const L2_PERM_MIN_ROWS: usize = 131_072;

/// Number of coarse buckets for L2-blocked permutation (`<= 64` sequential write streams fit
/// cleanly in L1 cache and L1 dTLB).
const L2_PERM_MAX_BUCKETS: usize = 64;

// ===========================================================================
// Bit-mixing & String Prefix Packing
// ===========================================================================

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn hash_partition_idx(hash: u64) -> usize {
    // Finalize with an invertible avalanche mix so structured sequential keys spread evenly
    // across all 64 hash partitions.
    let mut z = hash.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z ^= z >> 27;
    (z >> 58) as usize
}

/// Pack up to 8 bytes starting at `offset` into a big-endian `u64` (zero-padded on the right).
///
/// For NUL-free Stata fixed-width `str#` strings:
/// - `pack(a) < pack(b)` implies `a < b`,
/// - for `str1..str8` (`offset == 0`), this is an exact order-preserving bijection,
/// - for `str9+`, if `(pack & 0xFF) == 0`, the string has length `< offset + 8` and no suffix
///   tie-breaking is needed.
///
/// For binary `strL` payloads (which may contain embedded `0x00` bytes), `pack(a) < pack(b)`
/// still strictly implies `a < b`; equal-prefix runs simply always tie-break on full bytes.
#[inline]
pub(crate) fn pack_str_bytes_prefix_u64(bytes: &[u8], offset: usize) -> u64 {
    if offset >= bytes.len() {
        return 0;
    }
    let slice = &bytes[offset..];
    let len = slice.len().min(8);
    let mut buf = [0u8; 8];
    buf[..len].copy_from_slice(&slice[..len]);
    u64::from_be_bytes(buf)
}

/// Pack a NUL-free `str1..str8` string of fixed `width` (`1..=8`) into its exact `width * 8`-bit
/// LSB-aligned order-preserving integer key (`0 .. 2^(width * 8)`).
#[inline]
pub(crate) fn pack_short_str_bits(bytes: &[u8], width: u16) -> u64 {
    debug_assert!((1..=8).contains(&width));
    let shift = 64 - u32::from(width) * 8;
    pack_str_bytes_prefix_u64(bytes, 0) >> shift
}

/// Return the exact order-preserving bit width of a column if it packs losslessly into an integer
/// sort key (`byte`=8, `int`=16, `long`/`float`=32, `double`=64, `str1..str8`=`width * 8`).
#[inline]
pub(crate) fn packable_key_bits(col: &ColumnData) -> Option<u32> {
    match col {
        ColumnData::Byte(_) => Some(8),
        ColumnData::Int(_) => Some(16),
        ColumnData::Long(_) | ColumnData::Float(_) => Some(32),
        ColumnData::Double(_) => Some(64),
        ColumnData::Str(s) if s.width() <= 8 => Some(u32::from(s.width()) * 8),
        ColumnData::Str(_) | ColumnData::StrL(_) => None,
    }
}

/// Total packed bit width for `key_indices` when every column packs losslessly into an integer
/// key (`Some(total_bits)` where `total_bits <= 128`).
pub(crate) fn multi_key_packed_bits(
    vars: &[StataVariable],
    key_indices: &[usize],
) -> Option<(u32, Vec<u32>)> {
    if key_indices.is_empty() {
        return None;
    }
    let mut widths = Vec::with_capacity(key_indices.len());
    let mut total = 0u32;
    for &idx in key_indices {
        let w = packable_key_bits(vars[idx].data())?;
        total = total.checked_add(w)?;
        if total > 128 {
            return None;
        }
        widths.push(w);
    }
    Some((total, widths))
}

#[inline]
fn key_value_for_packable_col(col: &ColumnData, row: usize) -> u64 {
    match col {
        ColumnData::Byte(v) => v[row].sort_key(),
        ColumnData::Int(v) => v[row].sort_key(),
        ColumnData::Long(v) => v[row].sort_key(),
        ColumnData::Float(v) => v[row].sort_key(),
        ColumnData::Double(v) => v[row].sort_key(),
        ColumnData::Str(s) => pack_short_str_bits(s.bytes_at(row), s.width()),
        ColumnData::StrL(_) => unreachable!("StrL is not packable"),
    }
}

/// OR a single packable column's shifted key bits into a chunk of `u64` entries with zero per-row
/// enum dispatch.
fn or_col_into_u64_chunk(
    col: &ColumnData,
    rows: RowSource<'_>,
    pos_start: usize,
    shift: u32,
    out: &mut [u64],
) {
    let pos_end = pos_start + out.len();
    match col {
        ColumnData::Byte(v) => match rows {
            RowSource::All(_) => {
                for (dst, &cell) in out.iter_mut().zip(&v[pos_start..pos_end]) {
                    *dst |= cell.sort_key() << shift;
                }
            }
            RowSource::Slice(s) => {
                for (dst, &r) in out.iter_mut().zip(&s[pos_start..pos_end]) {
                    *dst |= v[r].sort_key() << shift;
                }
            }
        },
        ColumnData::Int(v) => match rows {
            RowSource::All(_) => {
                for (dst, &cell) in out.iter_mut().zip(&v[pos_start..pos_end]) {
                    *dst |= cell.sort_key() << shift;
                }
            }
            RowSource::Slice(s) => {
                for (dst, &r) in out.iter_mut().zip(&s[pos_start..pos_end]) {
                    *dst |= v[r].sort_key() << shift;
                }
            }
        },
        ColumnData::Long(v) => match rows {
            RowSource::All(_) => {
                for (dst, &cell) in out.iter_mut().zip(&v[pos_start..pos_end]) {
                    *dst |= cell.sort_key() << shift;
                }
            }
            RowSource::Slice(s) => {
                for (dst, &r) in out.iter_mut().zip(&s[pos_start..pos_end]) {
                    *dst |= v[r].sort_key() << shift;
                }
            }
        },
        ColumnData::Float(v) => match rows {
            RowSource::All(_) => {
                for (dst, &cell) in out.iter_mut().zip(&v[pos_start..pos_end]) {
                    *dst |= cell.sort_key() << shift;
                }
            }
            RowSource::Slice(s) => {
                for (dst, &r) in out.iter_mut().zip(&s[pos_start..pos_end]) {
                    *dst |= v[r].sort_key() << shift;
                }
            }
        },
        ColumnData::Double(v) => match rows {
            RowSource::All(_) => {
                for (dst, &cell) in out.iter_mut().zip(&v[pos_start..pos_end]) {
                    *dst |= cell.sort_key() << shift;
                }
            }
            RowSource::Slice(s) => {
                for (dst, &r) in out.iter_mut().zip(&s[pos_start..pos_end]) {
                    *dst |= v[r].sort_key() << shift;
                }
            }
        },
        ColumnData::Str(s_col) => {
            let w = s_col.width();
            let rshift = 64 - u32::from(w) * 8;
            match rows {
                RowSource::All(_) => {
                    for (offset, dst) in out.iter_mut().enumerate() {
                        let k = pack_str_bytes_prefix_u64(s_col.bytes_at(pos_start + offset), 0)
                            >> rshift;
                        *dst |= k << shift;
                    }
                }
                RowSource::Slice(s) => {
                    for (dst, &r) in out.iter_mut().zip(&s[pos_start..pos_end]) {
                        let k = pack_str_bytes_prefix_u64(s_col.bytes_at(r), 0) >> rshift;
                        *dst |= k << shift;
                    }
                }
            }
        }
        ColumnData::StrL(_) => unreachable!("StrL is not packable"),
    }
}

/// OR a single packable column's shifted key bits into a chunk of `(u64, u32)` pairs with zero
/// per-row enum dispatch.
fn or_col_into_pair_chunk(
    col: &ColumnData,
    rows: RowSource<'_>,
    pos_start: usize,
    shift: u32,
    out: &mut [(u64, u32)],
) {
    let pos_end = pos_start + out.len();
    match col {
        ColumnData::Byte(v) => match rows {
            RowSource::All(_) => {
                for (dst, &cell) in out.iter_mut().zip(&v[pos_start..pos_end]) {
                    dst.0 |= cell.sort_key() << shift;
                }
            }
            RowSource::Slice(s) => {
                for (dst, &r) in out.iter_mut().zip(&s[pos_start..pos_end]) {
                    dst.0 |= v[r].sort_key() << shift;
                }
            }
        },
        ColumnData::Int(v) => match rows {
            RowSource::All(_) => {
                for (dst, &cell) in out.iter_mut().zip(&v[pos_start..pos_end]) {
                    dst.0 |= cell.sort_key() << shift;
                }
            }
            RowSource::Slice(s) => {
                for (dst, &r) in out.iter_mut().zip(&s[pos_start..pos_end]) {
                    dst.0 |= v[r].sort_key() << shift;
                }
            }
        },
        ColumnData::Long(v) => match rows {
            RowSource::All(_) => {
                for (dst, &cell) in out.iter_mut().zip(&v[pos_start..pos_end]) {
                    dst.0 |= cell.sort_key() << shift;
                }
            }
            RowSource::Slice(s) => {
                for (dst, &r) in out.iter_mut().zip(&s[pos_start..pos_end]) {
                    dst.0 |= v[r].sort_key() << shift;
                }
            }
        },
        ColumnData::Float(v) => match rows {
            RowSource::All(_) => {
                for (dst, &cell) in out.iter_mut().zip(&v[pos_start..pos_end]) {
                    dst.0 |= cell.sort_key() << shift;
                }
            }
            RowSource::Slice(s) => {
                for (dst, &r) in out.iter_mut().zip(&s[pos_start..pos_end]) {
                    dst.0 |= v[r].sort_key() << shift;
                }
            }
        },
        ColumnData::Double(v) => match rows {
            RowSource::All(_) => {
                for (dst, &cell) in out.iter_mut().zip(&v[pos_start..pos_end]) {
                    dst.0 |= cell.sort_key() << shift;
                }
            }
            RowSource::Slice(s) => {
                for (dst, &r) in out.iter_mut().zip(&s[pos_start..pos_end]) {
                    dst.0 |= v[r].sort_key() << shift;
                }
            }
        },
        ColumnData::Str(s_col) => {
            let w = s_col.width();
            let rshift = 64 - u32::from(w) * 8;
            match rows {
                RowSource::All(_) => {
                    for (offset, dst) in out.iter_mut().enumerate() {
                        let k = pack_str_bytes_prefix_u64(s_col.bytes_at(pos_start + offset), 0)
                            >> rshift;
                        dst.0 |= k << shift;
                    }
                }
                RowSource::Slice(s) => {
                    for (dst, &r) in out.iter_mut().zip(&s[pos_start..pos_end]) {
                        let k = pack_str_bytes_prefix_u64(s_col.bytes_at(r), 0) >> rshift;
                        dst.0 |= k << shift;
                    }
                }
            }
        }
        ColumnData::StrL(_) => unreachable!("StrL is not packable"),
    }
}

/// OR a single packable column's shifted key bits into a chunk of `(u64, u64, u32)` 128-bit key
/// triples (`(hi, lo, row)`) with zero per-row enum dispatch.
fn or_col_into_triple_chunk(
    col: &ColumnData,
    rows: RowSource<'_>,
    pos_start: usize,
    shift_128: u32,
    out: &mut [(u64, u64, u32)],
) {
    #[inline]
    fn or_128(dst: &mut (u64, u64, u32), val: u64, shift: u32) {
        let wide = u128::from(val) << shift;
        dst.0 |= (wide >> 64) as u64;
        dst.1 |= wide as u64;
    }
    let pos_end = pos_start + out.len();
    match col {
        ColumnData::Byte(v) => match rows {
            RowSource::All(_) => {
                for (dst, &cell) in out.iter_mut().zip(&v[pos_start..pos_end]) {
                    or_128(dst, cell.sort_key(), shift_128);
                }
            }
            RowSource::Slice(s) => {
                for (dst, &r) in out.iter_mut().zip(&s[pos_start..pos_end]) {
                    or_128(dst, v[r].sort_key(), shift_128);
                }
            }
        },
        ColumnData::Int(v) => match rows {
            RowSource::All(_) => {
                for (dst, &cell) in out.iter_mut().zip(&v[pos_start..pos_end]) {
                    or_128(dst, cell.sort_key(), shift_128);
                }
            }
            RowSource::Slice(s) => {
                for (dst, &r) in out.iter_mut().zip(&s[pos_start..pos_end]) {
                    or_128(dst, v[r].sort_key(), shift_128);
                }
            }
        },
        ColumnData::Long(v) => match rows {
            RowSource::All(_) => {
                for (dst, &cell) in out.iter_mut().zip(&v[pos_start..pos_end]) {
                    or_128(dst, cell.sort_key(), shift_128);
                }
            }
            RowSource::Slice(s) => {
                for (dst, &r) in out.iter_mut().zip(&s[pos_start..pos_end]) {
                    or_128(dst, v[r].sort_key(), shift_128);
                }
            }
        },
        ColumnData::Float(v) => match rows {
            RowSource::All(_) => {
                for (dst, &cell) in out.iter_mut().zip(&v[pos_start..pos_end]) {
                    or_128(dst, cell.sort_key(), shift_128);
                }
            }
            RowSource::Slice(s) => {
                for (dst, &r) in out.iter_mut().zip(&s[pos_start..pos_end]) {
                    or_128(dst, v[r].sort_key(), shift_128);
                }
            }
        },
        ColumnData::Double(v) => match rows {
            RowSource::All(_) => {
                for (dst, &cell) in out.iter_mut().zip(&v[pos_start..pos_end]) {
                    or_128(dst, cell.sort_key(), shift_128);
                }
            }
            RowSource::Slice(s) => {
                for (dst, &r) in out.iter_mut().zip(&s[pos_start..pos_end]) {
                    or_128(dst, v[r].sort_key(), shift_128);
                }
            }
        },
        ColumnData::Str(s_col) => {
            let w = s_col.width();
            let rshift = 64 - u32::from(w) * 8;
            match rows {
                RowSource::All(_) => {
                    for (offset, dst) in out.iter_mut().enumerate() {
                        let k = pack_str_bytes_prefix_u64(s_col.bytes_at(pos_start + offset), 0)
                            >> rshift;
                        or_128(dst, k, shift_128);
                    }
                }
                RowSource::Slice(s) => {
                    for (dst, &r) in out.iter_mut().zip(&s[pos_start..pos_end]) {
                        let k = pack_str_bytes_prefix_u64(s_col.bytes_at(r), 0) >> rshift;
                        or_128(dst, k, shift_128);
                    }
                }
            }
        }
        ColumnData::StrL(_) => unreachable!("StrL is not packable"),
    }
}

/// Pack `rows` across `cols` whose total bit width `total_bits <= 32` into
/// `((packed_u32 << 32) | payload_u32)` entries. Must be called inside `try_run_in_pool` when
/// `use_par` is true.
#[allow(clippy::too_many_arguments)]
fn pack_u32_keys(
    cols: &[&ColumnData],
    widths: &[u32],
    total_bits: u32,
    rows: RowSource<'_>,
    pos_start: usize,
    n: usize,
    payload_base: u32,
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] use_par: bool,
) -> Vec<u64> {
    let mut shifts = Vec::with_capacity(widths.len());
    let mut rem = total_bits;
    for &w in widths {
        rem -= w;
        shifts.push(32 + rem);
    }
    let mut out = vec![0u64; n];
    let fill_chunk = |chunk_idx: usize, chunk: &mut [u64]| {
        let base_off = chunk_idx * crate::parallel::CHUNK_SIZE;
        let base_payload = payload_base + base_off as u32;
        for (j, slot) in chunk.iter_mut().enumerate() {
            *slot = u64::from(base_payload + j as u32);
        }
        for (&col, &shift) in cols.iter().zip(&shifts) {
            or_col_into_u64_chunk(col, rows, pos_start + base_off, shift, chunk);
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    if use_par {
        use rayon::prelude::*;
        out.par_chunks_mut(crate::parallel::CHUNK_SIZE)
            .enumerate()
            .for_each(|(ci, chunk)| fill_chunk(ci, chunk));
        return out;
    }
    for (ci, chunk) in out.chunks_mut(crate::parallel::CHUNK_SIZE).enumerate() {
        fill_chunk(ci, chunk);
    }
    out
}

/// Pack `rows` across `cols` whose total bit width `total_bits <= 64` into `(key_u64, payload_u32)`.
#[allow(clippy::too_many_arguments)]
fn pack_u64_keys(
    cols: &[&ColumnData],
    widths: &[u32],
    total_bits: u32,
    rows: RowSource<'_>,
    pos_start: usize,
    n: usize,
    payload_base: u32,
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] use_par: bool,
) -> Vec<(u64, u32)> {
    let mut shifts = Vec::with_capacity(widths.len());
    let mut rem = total_bits;
    for &w in widths {
        rem -= w;
        shifts.push(rem);
    }
    let mut out = vec![(0u64, 0u32); n];
    let fill_chunk = |chunk_idx: usize, chunk: &mut [(u64, u32)]| {
        let base_off = chunk_idx * crate::parallel::CHUNK_SIZE;
        let base_payload = payload_base + base_off as u32;
        for (j, slot) in chunk.iter_mut().enumerate() {
            *slot = (0u64, base_payload + j as u32);
        }
        for (&col, &shift) in cols.iter().zip(&shifts) {
            or_col_into_pair_chunk(col, rows, pos_start + base_off, shift, chunk);
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    if use_par {
        use rayon::prelude::*;
        out.par_chunks_mut(crate::parallel::CHUNK_SIZE)
            .enumerate()
            .for_each(|(ci, chunk)| fill_chunk(ci, chunk));
        return out;
    }
    for (ci, chunk) in out.chunks_mut(crate::parallel::CHUNK_SIZE).enumerate() {
        fill_chunk(ci, chunk);
    }
    out
}

/// Pack `rows` across `cols` whose total bit width `64 < total_bits <= 128` into
/// `(hi_u64, lo_u64, payload_u32)`.
#[allow(clippy::too_many_arguments)]
fn pack_u128_keys(
    cols: &[&ColumnData],
    widths: &[u32],
    total_bits: u32,
    rows: RowSource<'_>,
    pos_start: usize,
    n: usize,
    payload_base: u32,
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] use_par: bool,
) -> Vec<(u64, u64, u32)> {
    let mut shifts = Vec::with_capacity(widths.len());
    let mut rem = total_bits;
    for &w in widths {
        rem -= w;
        shifts.push(rem);
    }
    let mut out = vec![(0u64, 0u64, 0u32); n];
    let fill_chunk = |chunk_idx: usize, chunk: &mut [(u64, u64, u32)]| {
        let base_off = chunk_idx * crate::parallel::CHUNK_SIZE;
        let base_payload = payload_base + base_off as u32;
        for (j, slot) in chunk.iter_mut().enumerate() {
            *slot = (0u64, 0u64, base_payload + j as u32);
        }
        for (&col, &shift) in cols.iter().zip(&shifts) {
            or_col_into_triple_chunk(col, rows, pos_start + base_off, shift, chunk);
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    if use_par {
        use rayon::prelude::*;
        out.par_chunks_mut(crate::parallel::CHUNK_SIZE)
            .enumerate()
            .for_each(|(ci, chunk)| fill_chunk(ci, chunk));
        return out;
    }
    for (ci, chunk) in out.chunks_mut(crate::parallel::CHUNK_SIZE).enumerate() {
        fill_chunk(ci, chunk);
    }
    out
}

// ===========================================================================
// Stable Parallel / Serial Recursive MSD-to-L1/L2 Radix Sort (zero `unsafe`)
// ===========================================================================

#[inline]
fn xor_diff_serial<T: Copy>(data: &[T], key_of: impl Fn(T) -> u64) -> u64 {
    if data.len() <= 1 {
        return 0;
    }
    let first = key_of(data[0]);
    let mut diff = 0u64;
    for &item in &data[1..] {
        diff |= key_of(item) ^ first;
    }
    diff
}

#[cfg(not(target_arch = "wasm32"))]
fn xor_diff_par<T: Copy + Sync>(data: &[T], key_of: impl Fn(T) -> u64 + Sync) -> u64 {
    use rayon::prelude::*;
    if data.len() <= 1 {
        return 0;
    }
    let first = key_of(data[0]);
    data.par_chunks(crate::parallel::CHUNK_SIZE)
        .map(|chunk| {
            let mut d = 0u64;
            for &item in chunk {
                d |= key_of(item) ^ first;
            }
            d
        })
        .reduce(|| 0u64, |a, b| a | b)
}

/// Fast serial LSD radix sort on `src`/`buf` for up to `max_byte + 1` bytes when `diff` has few
/// active bytes and `src` fits in L2 cache. Places final sorted output in `src` if `into_src`,
/// otherwise in `buf`.
fn serial_lsd_into<T: Copy>(
    src: &mut [T],
    buf: &mut [T],
    into_src: bool,
    diff: u64,
    max_byte: u32,
    key_of: impl Fn(T) -> u64,
) {
    let mut from_src = true;
    for byte_idx in 0..=max_byte {
        let shift = byte_idx * 8;
        if ((diff >> shift) & 0xFF) == 0 {
            continue;
        }
        let (r, w): (&[T], &mut [T]) = if from_src {
            (&*src, &mut *buf)
        } else {
            (&*buf, &mut *src)
        };
        let mut counts = [0usize; 256];
        for &item in r {
            counts[((key_of(item) >> shift) & 0xFF) as usize] += 1;
        }
        let mut prefix = 0usize;
        for c in &mut counts {
            let n = *c;
            *c = prefix;
            prefix += n;
        }
        for &item in r {
            let b = ((key_of(item) >> shift) & 0xFF) as usize;
            w[counts[b]] = item;
            counts[b] += 1;
        }
        from_src = !from_src;
    }
    if from_src != into_src {
        if into_src {
            src.copy_from_slice(buf);
        } else {
            buf.copy_from_slice(src);
        }
    }
}

/// Recursive ping-pong MSD-to-L1/L2 radix sort.
///
/// Precondition: `src` is in ascending tie-breaker order and `src.len() == buf.len()`.
/// Postcondition: if `into_src`, `src` holds the exact stably sorted elements; else `buf` does.
#[allow(clippy::too_many_arguments)]
fn radix_msd_rec<T: Copy + Ord + Send + Sync>(
    src: &mut [T],
    buf: &mut [T],
    into_src: bool,
    max_byte: u32,
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] allow_par: bool,
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] threads: usize,
    key_of: impl Fn(T) -> u64 + Copy + Sync,
) {
    let n = src.len();
    if n <= 1 {
        if !into_src && n == 1 {
            buf[0] = src[0];
        }
        return;
    }
    if n <= RADIX_BASE_THRESHOLD {
        src.sort_unstable();
        if !into_src {
            buf.copy_from_slice(src);
        }
        return;
    }

    let mask = if max_byte >= 7 {
        u64::MAX
    } else {
        (1u64 << ((max_byte + 1) * 8)) - 1
    };
    #[cfg(not(target_arch = "wasm32"))]
    let do_par = allow_par && n >= crate::parallel::PARALLEL_SORT_THRESHOLD;
    #[cfg(target_arch = "wasm32")]
    let do_par = false;

    let diff = {
        #[cfg(not(target_arch = "wasm32"))]
        let raw = if do_par {
            xor_diff_par(src, key_of)
        } else {
            xor_diff_serial(src, key_of)
        };
        #[cfg(target_arch = "wasm32")]
        let raw = xor_diff_serial(src, key_of);
        raw & mask
    };

    if diff == 0 {
        if !into_src {
            buf.copy_from_slice(src);
        }
        return;
    }

    // Highest byte within `0..=max_byte` that actually varies across `src`.
    let top_byte = (63 - diff.leading_zeros()) / 8;
    debug_assert!(top_byte <= max_byte);

    // Count varying bytes; for L2-sized serial slices with <= 2 active bytes, direct LSD avoids
    // recursion and slice splitting overhead.
    let mut active_bytes = 0u32;
    for b in 0..=top_byte {
        if ((diff >> (b * 8)) & 0xFF) != 0 {
            active_bytes += 1;
        }
    }
    if !do_par && n <= RADIX_SERIAL_LSD_MAX && active_bytes <= 2 {
        serial_lsd_into(src, buf, into_src, diff, top_byte, key_of);
        return;
    }

    let shift = top_byte * 8;
    let mut bucket_counts = [0usize; 256];

    #[cfg(not(target_arch = "wasm32"))]
    if do_par {
        use rayon::prelude::*;
        let n_chunks = threads.clamp(2, 32).min(n / 4096).max(2);
        let chunk_len = n.div_ceil(n_chunks);
        let hist: Vec<[usize; 256]> = src
            .par_chunks(chunk_len)
            .map(|chunk| {
                let mut local = [0usize; 256];
                for &item in chunk {
                    local[((key_of(item) >> shift) & 0xFF) as usize] += 1;
                }
                local
            })
            .collect();
        let actual_chunks = hist.len();
        for local in &hist {
            for b in 0..256 {
                bucket_counts[b] += local[b];
            }
        }
        // Safe borrow-checker-verified disjoint partition of `buf` into (chunk, bucket) slices.
        let mut per_chunk: Vec<Vec<&mut [T]>> = (0..actual_chunks)
            .map(|_| Vec::with_capacity(256))
            .collect();
        {
            let mut rem = &mut *buf;
            for b in 0..256 {
                for (chunk_hist, chunk_out) in hist.iter().zip(per_chunk.iter_mut()) {
                    let (slot, rest) = rem.split_at_mut(chunk_hist[b]);
                    rem = rest;
                    chunk_out.push(slot);
                }
            }
        }
        src.par_chunks(chunk_len)
            .zip(per_chunk.into_par_iter())
            .for_each(|(src_chunk, mut dst_buckets)| {
                let mut pos = [0usize; 256];
                for &item in src_chunk {
                    let b = ((key_of(item) >> shift) & 0xFF) as usize;
                    let idx = pos[b];
                    dst_buckets[b][idx] = item;
                    pos[b] = idx + 1;
                }
            });
    } else {
        for &item in src.iter() {
            bucket_counts[((key_of(item) >> shift) & 0xFF) as usize] += 1;
        }
        let mut offsets = [0usize; 256];
        let mut acc = 0usize;
        for b in 0..256 {
            offsets[b] = acc;
            acc += bucket_counts[b];
        }
        for &item in src.iter() {
            let b = ((key_of(item) >> shift) & 0xFF) as usize;
            buf[offsets[b]] = item;
            offsets[b] += 1;
        }
    }

    #[cfg(target_arch = "wasm32")]
    {
        for &item in src.iter() {
            bucket_counts[((key_of(item) >> shift) & 0xFF) as usize] += 1;
        }
        let mut offsets = [0usize; 256];
        let mut acc = 0usize;
        for b in 0..256 {
            offsets[b] = acc;
            acc += bucket_counts[b];
        }
        for &item in src.iter() {
            let b = ((key_of(item) >> shift) & 0xFF) as usize;
            buf[offsets[b]] = item;
            offsets[b] += 1;
        }
    }

    if top_byte == 0 || active_bytes == 1 {
        // Every remaining lower byte is already uniform; `buf` holds the final sorted order.
        if into_src {
            #[cfg(not(target_arch = "wasm32"))]
            if do_par {
                use rayon::prelude::*;
                src.par_chunks_mut(crate::parallel::CHUNK_SIZE)
                    .zip(buf.par_chunks(crate::parallel::CHUNK_SIZE))
                    .for_each(|(d, s)| d.copy_from_slice(s));
                return;
            }
            src.copy_from_slice(buf);
        }
        return;
    }

    // Split `buf` (now holding partitioned data) and `src` (now scratch) into paired buckets.
    let next_max_byte = top_byte - 1;
    let mut pairs: Vec<(&mut [T], &mut [T])> = Vec::with_capacity(256);
    let mut rem_buf = buf;
    let mut rem_src = src;
    for &cnt in &bucket_counts {
        let (bb, rb) = rem_buf.split_at_mut(cnt);
        let (bs, rs) = rem_src.split_at_mut(cnt);
        rem_buf = rb;
        rem_src = rs;
        if cnt > 0 {
            pairs.push((bb, bs));
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    if do_par {
        use rayon::prelude::*;
        pairs.into_par_iter().for_each(|(b_buf, b_src)| {
            let child_par = b_buf.len() >= crate::parallel::PARALLEL_SORT_THRESHOLD;
            radix_msd_rec(
                b_buf,
                b_src,
                !into_src,
                next_max_byte,
                child_par,
                threads,
                key_of,
            );
        });
        return;
    }

    for (b_buf, b_src) in pairs {
        radix_msd_rec(
            b_buf,
            b_src,
            !into_src,
            next_max_byte,
            false,
            threads,
            key_of,
        );
    }
}

/// Top-level parallel/serial radix sort wrapper. Must be invoked inside `try_run_in_pool` when
/// `use_par` is true.
fn radix_sort_slice<T: Copy + Ord + Send + Sync>(
    data: &mut [T],
    default_val: T,
    max_byte: u32,
    use_par: bool,
    threads: usize,
    key_of: impl Fn(T) -> u64 + Copy + Sync,
) {
    if data.len() <= 1 {
        return;
    }
    if data.len() <= RADIX_BASE_THRESHOLD {
        data.sort_unstable();
        return;
    }
    let mask = if max_byte >= 7 {
        u64::MAX
    } else {
        (1u64 << ((max_byte + 1) * 8)) - 1
    };
    #[cfg(not(target_arch = "wasm32"))]
    let diff = if use_par && data.len() >= crate::parallel::PARALLEL_SORT_THRESHOLD {
        xor_diff_par(data, key_of) & mask
    } else {
        xor_diff_serial(data, key_of) & mask
    };
    #[cfg(target_arch = "wasm32")]
    let diff = xor_diff_serial(data, key_of) & mask;
    if diff == 0 {
        return;
    }
    let mut scratch = vec![default_val; data.len()];
    let top_byte = (63 - diff.leading_zeros()) / 8;
    radix_msd_rec(data, &mut scratch, true, top_byte, use_par, threads, key_of);
}

/// Sort `packed: &mut [u64]` holding `((u32_key as u64) << 32) | (payload as u64)` stably by key.
pub(crate) fn sort_packed_u32_key_rows_with_threads(
    packed: &mut [u64],
    use_par: bool,
    threads: usize,
) {
    radix_sort_slice(packed, 0u64, 3, use_par, threads, |p| p >> 32);
}

/// Sorts numbers in the order of [`f64::total_cmp`]. A comparison of whole numbers takes less time
/// than one of `f64`.
pub(crate) fn sort_numbers(values: &mut [f64]) {
    const SIGN: u64 = 1 << 63;
    // Too few to be worth a second vector.
    if values.len() <= 64 {
        return values.sort_unstable_by(f64::total_cmp);
    }
    let flipped = |bits: u64, is_negative: bool| if is_negative { !bits } else { bits ^ SIGN };
    let mut keys: Vec<u64> = (values.iter())
        .map(|value| flipped(value.to_bits(), value.is_sign_negative()))
        .collect();
    keys.sort_unstable();
    for (value, key) in values.iter_mut().zip(keys) {
        *value = f64::from_bits(flipped(key, key & SIGN == 0));
    }
}

/// Sort `pairs: &mut [(u64, u32)]` stably by `pair.0`.
pub(crate) fn sort_key_row_pairs_with_threads(
    pairs: &mut [(u64, u32)],
    use_par: bool,
    threads: usize,
) {
    radix_sort_slice(pairs, (0u64, 0u32), 7, use_par, threads, |p| p.0);
}

/// Sort `triples: &mut [(u64, u64, u32)]` stably by `(triple.0, triple.1)`.
fn sort_u128_key_triples(triples: &mut [(u64, u64, u32)], use_par: bool, threads: usize) {
    if triples.len() <= 1 {
        return;
    }
    radix_sort_slice(triples, (0u64, 0u64, 0u32), 7, use_par, threads, |t| t.0);
    // Refine any equal-`hi` runs of length > 1 by `lo` (parallel across runs when `use_par`).
    let mut runs: Vec<&mut [(u64, u64, u32)]> = Vec::new();
    let mut rem = triples;
    while !rem.is_empty() {
        let hi = rem[0].0;
        let mut len = 1usize;
        while len < rem.len() && rem[len].0 == hi {
            len += 1;
        }
        let (run, rest) = rem.split_at_mut(len);
        rem = rest;
        if len > 1 {
            runs.push(run);
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    if use_par && runs.len() >= 2 {
        use rayon::prelude::*;
        runs.into_par_iter().for_each(|run| {
            let child_par = run.len() >= crate::parallel::PARALLEL_SORT_THRESHOLD;
            radix_sort_slice(run, (0u64, 0u64, 0u32), 7, child_par, threads, |t| t.1);
        });
        return;
    }
    for run in runs {
        let child_par = should_child_par(use_par, run.len());
        radix_sort_slice(run, (0u64, 0u64, 0u32), 7, child_par, threads, |t| t.1);
    }
}

// ===========================================================================
// Prefix-Packed String Radix Sort (`str1..str8`, `str9+`, `StrL`)
// ===========================================================================

/// Maximum number of 8-byte prefix radix refinement levels before switching to an LCP-skipping
/// suffix comparison sort. Strictly bounds call-stack depth (16 levels = 128 bytes of prefix)
/// so arbitrarily long shared `strL` or `str2045` prefixes can never overflow 2 MiB worker stacks.
const MAX_STR_PREFIX_LEVELS: usize = 16;

/// Compute `(lcp_len, all_equal)` for all rows in `run` starting at byte `offset`.
/// Stops immediately once `lcp_len == 0 && !all_equal`; compares 8 bytes per step so multi-hundred-
/// KB shared `strL` prefixes skip straight to the first differing byte in one linear scan.
#[inline]
fn common_suffix_prefix_len<'a>(
    run: &[(u64, u32)],
    offset: usize,
    bytes_of: impl Fn(usize) -> &'a [u8],
) -> (usize, bool) {
    let first_full = bytes_of(run[0].1 as usize);
    let first = if offset < first_full.len() {
        &first_full[offset..]
    } else {
        &[]
    };
    let mut lcp = first.len();
    let mut all_equal = true;
    for &(_, row) in &run[1..] {
        let cur_full = bytes_of(row as usize);
        let cur = if offset < cur_full.len() {
            &cur_full[offset..]
        } else {
            &[]
        };
        if cur.len() != first.len() {
            all_equal = false;
        }
        let max_cmp = lcp.min(cur.len());
        let mut eq = 0usize;
        while eq + 8 <= max_cmp && first[eq..eq + 8] == cur[eq..eq + 8] {
            eq += 8;
        }
        while eq < max_cmp && first[eq] == cur[eq] {
            eq += 1;
        }
        if eq < first.len() {
            all_equal = false;
        }
        lcp = eq;
        if lcp == 0 && !all_equal {
            break;
        }
    }
    (lcp, all_equal)
}

/// Sort an equal-prefix `run` by its remaining byte suffix starting at `offset` (with stable
/// row-index tie-breaking), skipping any further shared prefix in one linear pass.
fn sort_suffix_run_with_lcp<'a>(
    run: &mut [(u64, u32)],
    offset: usize,
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] use_par: bool,
    bytes_of: impl Fn(usize) -> &'a [u8] + Copy + Sync,
) {
    if run.len() <= 1 {
        return;
    }
    let (lcp, all_equal) = common_suffix_prefix_len(run, offset, bytes_of);
    if all_equal {
        if !run.is_sorted_by_key(|p| p.1) {
            run.sort_unstable_by_key(|p| p.1);
        }
        return;
    }
    let cmp_off = offset + lcp;
    let cmp = |a: &(u64, u32), b: &(u64, u32)| {
        let sa = bytes_of(a.1 as usize);
        let sb = bytes_of(b.1 as usize);
        let ta = if cmp_off < sa.len() {
            &sa[cmp_off..]
        } else {
            &[]
        };
        let tb = if cmp_off < sb.len() {
            &sb[cmp_off..]
        } else {
            &[]
        };
        ta.cmp(tb).then_with(|| a.1.cmp(&b.1))
    };
    #[cfg(not(target_arch = "wasm32"))]
    if use_par && run.len() >= crate::parallel::PARALLEL_SORT_THRESHOLD {
        use rayon::prelude::*;
        run.par_sort_unstable_by(cmp);
        return;
    }
    run.sort_unstable_by(cmp);
}

/// Recursively sort `(prefix_u64, index_u32)` pairs of `str#` cells starting at byte `offset`,
/// bounded to at most [`MAX_STR_PREFIX_LEVELS`] radix levels. `bytes_of` gives the text of an index.
fn sort_fixed_str_pairs_rec<'a>(
    width: usize,
    bytes_of: impl Fn(usize) -> &'a [u8] + Copy + Sync,
    pairs: &mut [(u64, u32)],
    offset: usize,
    depth: usize,
    use_par: bool,
    threads: usize,
) {
    if pairs.len() <= 1 {
        return;
    }
    sort_key_row_pairs_with_threads(pairs, use_par, threads);
    sort_behind_equal_prefixes(width, bytes_of, pairs, offset, depth, use_par, threads);
}

/// The rest of [`sort_fixed_str_pairs_rec`] for `pairs` sorted by the 8 bytes from `offset` on.
fn sort_behind_equal_prefixes<'a>(
    width: usize,
    bytes_of: impl Fn(usize) -> &'a [u8] + Copy + Sync,
    pairs: &mut [(u64, u32)],
    offset: usize,
    depth: usize,
    use_par: bool,
    threads: usize,
) {
    let next_offset = offset + 8;
    if next_offset >= width {
        return;
    }
    // Collect equal-prefix runs where the 8th byte is non-zero (meaning strings have length >=
    // next_offset and may still differ in bytes `next_offset..`).
    let mut runs: Vec<&mut [(u64, u32)]> = Vec::new();
    let mut rem = pairs;
    while !rem.is_empty() {
        let p = rem[0].0;
        let mut len = 1usize;
        while len < rem.len() && rem[len].0 == p {
            len += 1;
        }
        let (run, rest) = rem.split_at_mut(len);
        rem = rest;
        if len > 1 && (p & 0xFF) != 0 {
            runs.push(run);
        }
    }
    if runs.is_empty() {
        return;
    }
    let refine_run = |run: &mut [(u64, u32)], child_par: bool| {
        if run.len() <= RADIX_BASE_THRESHOLD || depth + 1 >= MAX_STR_PREFIX_LEVELS {
            sort_suffix_run_with_lcp(run, next_offset, child_par, bytes_of);
            return;
        }
        // Re-pack next 8-byte window and recurse (bounded to `MAX_STR_PREFIX_LEVELS`).
        #[cfg(not(target_arch = "wasm32"))]
        if child_par {
            use rayon::prelude::*;
            run.par_iter_mut().for_each(|slot| {
                slot.0 = pack_str_bytes_prefix_u64(bytes_of(slot.1 as usize), next_offset);
            });
        } else {
            for slot in run.iter_mut() {
                slot.0 = pack_str_bytes_prefix_u64(bytes_of(slot.1 as usize), next_offset);
            }
        }
        #[cfg(target_arch = "wasm32")]
        for slot in run.iter_mut() {
            slot.0 = pack_str_bytes_prefix_u64(bytes_of(slot.1 as usize), next_offset);
        }
        sort_fixed_str_pairs_rec(
            width,
            bytes_of,
            run,
            next_offset,
            depth + 1,
            child_par,
            threads,
        );
    };

    #[cfg(not(target_arch = "wasm32"))]
    if use_par && runs.len() >= 2 {
        use rayon::prelude::*;
        runs.into_par_iter().for_each(|run| {
            let child_par = run.len() >= crate::parallel::PARALLEL_SORT_THRESHOLD;
            refine_run(run, child_par);
        });
        return;
    }
    for run in runs {
        let child_par = should_child_par(use_par, run.len());
        refine_run(run, child_par);
    }
}

/// Recursively sort `(prefix_u64, row_u32)` pairs for a `StrL` column starting at byte `offset`,
/// bounded to at most [`MAX_STR_PREFIX_LEVELS`] radix levels before switching to an LCP-skipping
/// suffix sort. When `any_binary` is true, equal-prefix runs always tie-break from `offset`
/// because embedded `0x00` bytes can collide with zero-padding.
fn sort_strl_pairs_rec(
    values: &[StrLValue],
    pairs: &mut [(u64, u32)],
    offset: usize,
    depth: usize,
    any_binary: bool,
    use_par: bool,
    threads: usize,
) {
    if pairs.len() <= 1 {
        return;
    }
    sort_key_row_pairs_with_threads(pairs, use_par, threads);
    let next_offset = offset + 8;
    let mut runs: Vec<&mut [(u64, u32)]> = Vec::new();
    let mut rem = pairs;
    while !rem.is_empty() {
        let p = rem[0].0;
        let mut len = 1usize;
        while len < rem.len() && rem[len].0 == p {
            len += 1;
        }
        let (run, rest) = rem.split_at_mut(len);
        rem = rest;
        if len > 1 && (any_binary || (p & 0xFF) != 0) {
            runs.push(run);
        }
    }
    if runs.is_empty() {
        return;
    }
    let refine_run = |run: &mut [(u64, u32)], child_par: bool| {
        if any_binary || run.len() <= RADIX_BASE_THRESHOLD || depth + 1 >= MAX_STR_PREFIX_LEVELS {
            let cmp_off = if any_binary { offset } else { next_offset };
            sort_suffix_run_with_lcp(run, cmp_off, child_par, |r| values[r].as_bytes());
            return;
        }
        let mut any_longer = false;
        for slot in run.iter_mut() {
            let bytes = values[slot.1 as usize].as_bytes();
            if bytes.len() > next_offset {
                any_longer = true;
            }
            slot.0 = pack_str_bytes_prefix_u64(bytes, next_offset);
        }
        if any_longer {
            sort_strl_pairs_rec(
                values,
                run,
                next_offset,
                depth + 1,
                false,
                child_par,
                threads,
            );
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    if use_par && runs.len() >= 2 {
        use rayon::prelude::*;
        runs.into_par_iter().for_each(|run| {
            let child_par = run.len() >= crate::parallel::PARALLEL_SORT_THRESHOLD;
            refine_run(run, child_par);
        });
        return;
    }
    for run in runs {
        let child_par = should_child_par(use_par, run.len());
        refine_run(run, child_par);
    }
}

/// Prefix-packed sort for an arbitrary slice of string-column row indices `indices` (used to sort
/// `G` distinct group representatives in `O(G)` radix passes instead of indirect `O(G log G)`
/// string comparisons).
fn sort_string_group_indices_by_col<T: Copy + Send + Sync>(
    col: &ColumnData,
    items: &mut [T],
    row_of: impl Fn(&T) -> usize + Copy + Sync,
    use_par: bool,
    threads: usize,
) {
    let g = items.len();
    if g <= 1 {
        return;
    }
    if g <= RADIX_BASE_THRESHOLD || g > u32::MAX as usize {
        items.sort_unstable_by(|a, b| col.cmp_rows(row_of(a), row_of(b)));
        return;
    }
    match col {
        ColumnData::Str(s_col) => {
            // Pair `(prefix_u64, orig_idx_u32)` where `orig_idx` indexes into `items`.
            // Wait: `sort_fixed_str_pairs_rec` indexes `col.bytes_at(pair.1)`, so we pack
            // `(prefix_u64, orig_idx_u32)` and sort via a tiny closure adapter.
            let mut pairs: Vec<(u64, u32)> = {
                #[cfg(not(target_arch = "wasm32"))]
                if use_par && g >= crate::parallel::PARALLEL_SORT_THRESHOLD {
                    use rayon::prelude::*;
                    items
                        .par_iter()
                        .enumerate()
                        .map(|(i, it)| {
                            (
                                pack_str_bytes_prefix_u64(s_col.bytes_at(row_of(it)), 0),
                                i as u32,
                            )
                        })
                        .collect()
                } else {
                    items
                        .iter()
                        .enumerate()
                        .map(|(i, it)| {
                            (
                                pack_str_bytes_prefix_u64(s_col.bytes_at(row_of(it)), 0),
                                i as u32,
                            )
                        })
                        .collect()
                }
                #[cfg(target_arch = "wasm32")]
                items
                    .iter()
                    .enumerate()
                    .map(|(i, it)| {
                        (
                            pack_str_bytes_prefix_u64(s_col.bytes_at(row_of(it)), 0),
                            i as u32,
                        )
                    })
                    .collect()
            };
            let items_ref = &*items;
            let bytes_of = |i: usize| s_col.bytes_at(row_of(&items_ref[i]));
            let width = usize::from(s_col.width());
            sort_fixed_str_pairs_rec(width, bytes_of, &mut pairs, 0, 0, use_par, threads);
            #[cfg(not(target_arch = "wasm32"))]
            if use_par && g >= crate::parallel::PARALLEL_SORT_THRESHOLD {
                use rayon::prelude::*;
                let sorted: Vec<T> = pairs
                    .par_iter()
                    .map(|&(_, idx)| items[idx as usize])
                    .collect();
                items.copy_from_slice(&sorted);
                return;
            }
            let sorted: Vec<T> = pairs.iter().map(|&(_, idx)| items[idx as usize]).collect();
            items.copy_from_slice(&sorted);
        }
        _ => {
            #[cfg(not(target_arch = "wasm32"))]
            if use_par && g >= crate::parallel::PARALLEL_SORT_THRESHOLD {
                use rayon::prelude::*;
                items.par_sort_unstable_by(|a, b| col.cmp_rows(row_of(a), row_of(b)));
                return;
            }
            items.sort_unstable_by(|a, b| col.cmp_rows(row_of(a), row_of(b)));
        }
    }
}

// ===========================================================================
// Pre-sortedness Check Helpers
// ===========================================================================

fn is_sorted_single_col_par(
    col: &ColumnData,
    start: usize,
    end_excl: usize,
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] use_par: bool,
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] threads: usize,
) -> bool {
    let n = end_excl.saturating_sub(start);
    if n <= 1 {
        return true;
    }
    // Check 64-element prefix serially so unsorted inputs bail in nanoseconds.
    let prefix_end = (start + 64).min(end_excl);
    if !col.is_sorted_range(start, prefix_end) {
        return false;
    }
    if prefix_end == end_excl {
        return true;
    }
    #[cfg(not(target_arch = "wasm32"))]
    if use_par {
        use rayon::prelude::*;
        let chunk_size = crate::parallel::CHUNK_SIZE;
        let rem = end_excl - start;
        let n_chunks = rem.div_ceil(chunk_size);
        if let Some(sorted) = crate::parallel::try_run_in_pool(threads, || {
            (0..n_chunks).into_par_iter().all(|ci| {
                let c_start = start + ci * chunk_size;
                let c_end = (c_start + chunk_size).min(end_excl);
                // Overlap by 1 element with previous chunk to verify boundary order.
                let check_start = if ci == 0 { c_start } else { c_start - 1 };
                col.is_sorted_range(check_start, c_end)
            })
        }) {
            return sorted;
        }
    }
    col.is_sorted_range(prefix_end - 1, end_excl)
}

/// Whether the rows are in ascending order by `cols`.
pub(crate) fn rows_in_order(cols: &[&ColumnData], n_obs: usize, threads: usize) -> bool {
    let parallel = threads > 1
        && crate::parallel::is_worth_threads(n_obs, crate::parallel::PARALLEL_SORT_THRESHOLD);
    match cols {
        [] => true,
        [col] => is_sorted_single_col_par(col, 0, n_obs, parallel, threads),
        _ => is_sorted_multi_col(cols, 0, n_obs, parallel, threads),
    }
}

fn is_sorted_multi_col(
    cols: &[&ColumnData],
    start: usize,
    end_excl: usize,
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] use_par: bool,
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] threads: usize,
) -> bool {
    let n = end_excl.saturating_sub(start);
    if n <= 1 {
        return true;
    }
    let cmp_adj = |r: usize| -> bool {
        for col in cols {
            match col.cmp_rows(r - 1, r) {
                Ordering::Less => return true,
                Ordering::Greater => return false,
                Ordering::Equal => {}
            }
        }
        true
    };
    let prefix_end = (start + 64).min(end_excl);
    for r in start + 1..prefix_end {
        if !cmp_adj(r) {
            return false;
        }
    }
    if prefix_end == end_excl {
        return true;
    }
    #[cfg(not(target_arch = "wasm32"))]
    if use_par {
        use rayon::prelude::*;
        let chunk_size = crate::parallel::CHUNK_SIZE;
        let rem = end_excl - (start + 1);
        let n_chunks = rem.div_ceil(chunk_size);
        if let Some(sorted) = crate::parallel::try_run_in_pool(threads, || {
            (0..n_chunks).into_par_iter().all(|ci| {
                let c_start = start + 1 + ci * chunk_size;
                let c_end = (c_start + chunk_size).min(end_excl);
                (c_start..c_end).all(cmp_adj)
            })
        }) {
            return sorted;
        }
    }
    (prefix_end..end_excl).all(cmp_adj)
}

// ===========================================================================
// Main Entrypoint: `sort_order_for_keys_impl`
// ===========================================================================

fn extract_perm_from_u64_packed(
    packed: &[u64],
    n_obs: usize,
    start: usize,
    end_excl: usize,
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] use_par: bool,
) -> Vec<usize> {
    #[cfg(not(target_arch = "wasm32"))]
    if use_par && start == 0 && end_excl == n_obs {
        use rayon::prelude::*;
        return packed.par_iter().map(|&p| (p as u32) as usize).collect();
    }
    let mut perm = Vec::with_capacity(n_obs);
    perm.extend(0..start);
    perm.extend(packed.iter().map(|&p| (p as u32) as usize));
    perm.extend(end_excl..n_obs);
    perm
}

fn extract_perm_from_pairs(
    pairs: &[(u64, u32)],
    n_obs: usize,
    start: usize,
    end_excl: usize,
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] use_par: bool,
) -> Vec<usize> {
    #[cfg(not(target_arch = "wasm32"))]
    if use_par && start == 0 && end_excl == n_obs {
        use rayon::prelude::*;
        return pairs.par_iter().map(|&(_, r)| r as usize).collect();
    }
    let mut perm = Vec::with_capacity(n_obs);
    perm.extend(0..start);
    perm.extend(pairs.iter().map(|&(_, r)| r as usize));
    perm.extend(end_excl..n_obs);
    perm
}

fn extract_perm_from_triples(
    triples: &[(u64, u64, u32)],
    n_obs: usize,
    start: usize,
    end_excl: usize,
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] use_par: bool,
) -> Vec<usize> {
    #[cfg(not(target_arch = "wasm32"))]
    if use_par && start == 0 && end_excl == n_obs {
        use rayon::prelude::*;
        return triples.par_iter().map(|&(_, _, r)| r as usize).collect();
    }
    let mut perm = Vec::with_capacity(n_obs);
    perm.extend(0..start);
    perm.extend(triples.iter().map(|&(_, _, r)| r as usize));
    perm.extend(end_excl..n_obs);
    perm
}

/// Fills `changes` for `n` sorted rows, whose keys have these `widths` in bits: the first key that
/// differs from the row before, or the number of keys if there is none. `equal_bits` says in how
/// many bits the packed keys at a place agree with those before it, from the first bit on.
fn note_changes(
    changes: &mut Vec<u16>,
    n: usize,
    widths: &[u32],
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] use_par: bool,
    equal_bits: impl Fn(usize) -> u32 + Sync,
) {
    let of_key = |(key, &width): (u16, &u32)| std::iter::repeat_n(key, width as usize);
    let mut key_of_bit: Vec<u16> = (0..).zip(widths).flat_map(of_key).collect();
    key_of_bit.push(widths.len() as u16);
    changes.clear();
    changes.resize(n, 0);
    let fill = |(first, part): (usize, &mut [u16])| {
        for (place, change) in (first..).zip(part) {
            *change = key_of_bit[equal_bits(place) as usize];
        }
    };
    let parts = changes[1..].chunks_mut(crate::parallel::CHUNK_SIZE);
    let parts = (1..).step_by(crate::parallel::CHUNK_SIZE).zip(parts);
    #[cfg(not(target_arch = "wasm32"))]
    if use_par {
        use rayon::prelude::*;
        let parts: Vec<_> = parts.collect();
        parts.into_par_iter().for_each(fill);
        return;
    }
    parts.for_each(fill);
}

/// Parallel-capable stable ascending Stata sort permutation for `key_indices` over `rows`.
///
/// Keys that are packed for the sort also tell which rows are equal: then `changes` gets what
/// [`note_changes`] finds, and else it stays as it is.
pub(crate) fn sort_order_for_keys_impl(
    vars: &[StataVariable],
    n_obs: usize,
    key_indices: &[usize],
    rows: std::ops::Range<usize>,
    threads: usize,
    changes: Option<&mut Vec<u16>>,
) -> Option<Vec<usize>> {
    let (start, end_excl) = (rows.start, rows.end);
    let n_sort = end_excl.saturating_sub(start);
    if n_sort <= 1 || key_indices.is_empty() {
        return None;
    }
    #[cfg(not(target_arch = "wasm32"))]
    let use_par = threads > 1
        && crate::parallel::is_worth_threads(n_sort, crate::parallel::PARALLEL_SORT_THRESHOLD);
    #[cfg(target_arch = "wasm32")]
    let use_par = {
        let _ = threads;
        false
    };

    // Fast path 0: single `Byte` column -> O(N) counting sort.
    if key_indices.len() == 1 {
        let col = vars[key_indices[0]].data();
        if is_sorted_single_col_par(col, start, end_excl, use_par, threads) {
            return None;
        }
        if let Some(sorted_sub) = col.counting_sort_byte_range(start, end_excl) {
            return Some(super::splice_subrange_perm(n_obs, start, &sorted_sub));
        }
    }

    // Fast path 1: any 1..=K packable columns (`byte`, `int`, `long`, `float`, `double`,
    // `str1..str8`) whose combined key bits fit in `<= 128` bits!
    // Covers single numeric, single `str1..str8`, 2-key numeric (`id t`, `id firm`), 3-key
    // numeric (`firm id t` = 64 bits!), `(double, double)`, `(long, long, long)`, etc.
    if n_obs <= u32::MAX as usize
        && let Some((total_bits, widths)) = multi_key_packed_bits(vars, key_indices)
    {
        let cols: Vec<&ColumnData> = key_indices.iter().map(|&i| vars[i].data()).collect();
        if key_indices.len() > 1 && is_sorted_multi_col(&cols, start, end_excl, use_par, threads) {
            return None;
        }
        let src = RowSource::All(n_obs);
        let run_packed = |par: bool, changes: Option<&mut Vec<u16>>| -> Vec<usize> {
            if total_bits <= 32 {
                let mut packed = pack_u32_keys(
                    &cols,
                    &widths,
                    total_bits,
                    src,
                    start,
                    n_sort,
                    start as u32,
                    par,
                );
                sort_packed_u32_key_rows_with_threads(&mut packed, par, threads);
                if let Some(changes) = changes {
                    note_changes(changes, n_sort, &widths, par, |place| {
                        let different = (packed[place] ^ packed[place - 1]) >> 32;
                        (different as u32).leading_zeros() - (32 - total_bits)
                    });
                }
                extract_perm_from_u64_packed(&packed, n_obs, start, end_excl, par)
            } else if total_bits <= 64 {
                let mut pairs = pack_u64_keys(
                    &cols,
                    &widths,
                    total_bits,
                    src,
                    start,
                    n_sort,
                    start as u32,
                    par,
                );
                sort_key_row_pairs_with_threads(&mut pairs, par, threads);
                if let Some(changes) = changes {
                    note_changes(changes, n_sort, &widths, par, |place| {
                        let different = pairs[place].0 ^ pairs[place - 1].0;
                        different.leading_zeros() - (64 - total_bits)
                    });
                }
                extract_perm_from_pairs(&pairs, n_obs, start, end_excl, par)
            } else {
                let mut triples = pack_u128_keys(
                    &cols,
                    &widths,
                    total_bits,
                    src,
                    start,
                    n_sort,
                    start as u32,
                    par,
                );
                sort_u128_key_triples(&mut triples, par, threads);
                if let Some(changes) = changes {
                    note_changes(changes, n_sort, &widths, par, |place| {
                        let (row, before) = (triples[place], triples[place - 1]);
                        let equal = match row.0 ^ before.0 {
                            0 => 64 + (row.1 ^ before.1).leading_zeros(),
                            different => different.leading_zeros(),
                        };
                        equal - (128 - total_bits)
                    });
                }
                extract_perm_from_triples(&triples, n_obs, start, end_excl, par)
            }
        };
        let mut changes = changes;
        #[cfg(not(target_arch = "wasm32"))]
        if use_par {
            let changes = changes.as_deref_mut();
            let run = || run_packed(true, changes);
            if let Some(perm) = crate::parallel::try_run_in_pool(threads, run) {
                return Some(perm);
            }
        }
        return Some(run_packed(false, changes.take()));
    }

    // Fast path 2: single `str9+` or `StrL` column -> `u64` prefix-key radix sort with exact
    // suffix refinement (eliminates indirect random-access `cmp_rows` cache misses!).
    if key_indices.len() == 1 && n_obs <= u32::MAX as usize {
        let col = vars[key_indices[0]].data();
        match col {
            ColumnData::Str(s_col) => {
                let run_str = |par: bool, changes: Option<&mut Vec<u16>>| -> Vec<usize> {
                    let mut pairs: Vec<(u64, u32)> = {
                        #[cfg(not(target_arch = "wasm32"))]
                        if par {
                            use rayon::prelude::*;
                            (start..end_excl)
                                .into_par_iter()
                                .map(|row| {
                                    (
                                        pack_str_bytes_prefix_u64(s_col.bytes_at(row), 0),
                                        row as u32,
                                    )
                                })
                                .collect()
                        } else {
                            (start..end_excl)
                                .map(|row| {
                                    (
                                        pack_str_bytes_prefix_u64(s_col.bytes_at(row), 0),
                                        row as u32,
                                    )
                                })
                                .collect()
                        }
                        #[cfg(target_arch = "wasm32")]
                        (start..end_excl)
                            .map(|row| {
                                (
                                    pack_str_bytes_prefix_u64(s_col.bytes_at(row), 0),
                                    row as u32,
                                )
                            })
                            .collect()
                    };
                    let width = usize::from(s_col.width());
                    let bytes_of = |row: usize| s_col.bytes_at(row);
                    sort_key_row_pairs_with_threads(&mut pairs, par, threads);
                    let mut changes = changes;
                    if let Some(changes) = &mut changes {
                        // Equal prefixes are equal texts if they end before their last byte.
                        note_changes(changes, n_sort, &[64, 1], par, |place| {
                            let different = pairs[place].0 ^ pairs[place - 1].0;
                            let is_longer = pairs[place].0 & 0xFF != 0;
                            different.leading_zeros() + u32::from(different == 0 && !is_longer)
                        });
                    }
                    sort_behind_equal_prefixes(width, bytes_of, &mut pairs, 0, 0, par, threads);
                    if let Some(changes) = changes {
                        let text = |place: usize| bytes_of(pairs[place].1 as usize);
                        for (place, change) in changes.iter_mut().enumerate() {
                            *change = match *change {
                                0 => 0,
                                1 => u16::from(text(place) == text(place - 1)),
                                _ => 1,
                            };
                        }
                    }
                    extract_perm_from_pairs(&pairs, n_obs, start, end_excl, par)
                };
                let mut changes = changes;
                #[cfg(not(target_arch = "wasm32"))]
                if use_par {
                    let changes = changes.as_deref_mut();
                    let run = || run_str(true, changes);
                    if let Some(perm) = crate::parallel::try_run_in_pool(threads, run) {
                        return Some(perm);
                    }
                }
                return Some(run_str(false, changes.take()));
            }
            ColumnData::StrL(values) => {
                let run_strl = |par: bool| -> Vec<usize> {
                    let mut any_binary = false;
                    let mut pairs: Vec<(u64, u32)> = {
                        #[cfg(not(target_arch = "wasm32"))]
                        if par {
                            use rayon::prelude::*;
                            any_binary =
                                values[start..end_excl].par_iter().any(StrLValue::is_binary);
                            (start..end_excl)
                                .into_par_iter()
                                .map(|row| {
                                    (
                                        pack_str_bytes_prefix_u64(values[row].as_bytes(), 0),
                                        row as u32,
                                    )
                                })
                                .collect()
                        } else {
                            let mut v = Vec::with_capacity(n_sort);
                            for (off, val) in values[start..end_excl].iter().enumerate() {
                                any_binary |= val.is_binary();
                                v.push((
                                    pack_str_bytes_prefix_u64(val.as_bytes(), 0),
                                    (start + off) as u32,
                                ));
                            }
                            v
                        }
                        #[cfg(target_arch = "wasm32")]
                        {
                            let mut v = Vec::with_capacity(n_sort);
                            for (off, val) in values[start..end_excl].iter().enumerate() {
                                any_binary |= val.is_binary();
                                v.push((
                                    pack_str_bytes_prefix_u64(val.as_bytes(), 0),
                                    (start + off) as u32,
                                ));
                            }
                            v
                        }
                    };
                    sort_strl_pairs_rec(values, &mut pairs, 0, 0, any_binary, par, threads);
                    extract_perm_from_pairs(&pairs, n_obs, start, end_excl, par)
                };
                #[cfg(not(target_arch = "wasm32"))]
                if use_par
                    && let Some(perm) = crate::parallel::try_run_in_pool(threads, || run_strl(true))
                {
                    return Some(perm);
                }
                return Some(run_strl(false));
            }
            _ => {}
        }
    }

    // General multi-key path (>128-bit keys, str9+/StrL inside multi-key, or >4B rows):
    // First check pre-sortedness, then pack leading column prefix for radix partitioning when
    // `n_obs <= u32::MAX` to eliminate primary-key random cache misses, tie-breaking equal runs.
    let cols: Vec<&ColumnData> = key_indices.iter().map(|&i| vars[i].data()).collect();
    if is_sorted_multi_col(&cols, start, end_excl, use_par, threads) {
        return None;
    }
    if n_obs <= u32::MAX as usize {
        let lead = cols[0];
        let run_general_prefix = |par: bool| -> Vec<usize> {
            let lead_key = |row: usize| -> u64 {
                if let Some(k) = lead.native_num_sort_key(row) {
                    k
                } else {
                    pack_str_bytes_prefix_u64(lead.str_bytes_at(row).unwrap_or(&[]), 0)
                }
            };
            let mut pairs: Vec<(u64, u32)> = {
                #[cfg(not(target_arch = "wasm32"))]
                if par {
                    use rayon::prelude::*;
                    (start..end_excl)
                        .into_par_iter()
                        .map(|r| (lead_key(r), r as u32))
                        .collect()
                } else {
                    (start..end_excl).map(|r| (lead_key(r), r as u32)).collect()
                }
                #[cfg(target_arch = "wasm32")]
                (start..end_excl).map(|r| (lead_key(r), r as u32)).collect()
            };
            sort_key_row_pairs_with_threads(&mut pairs, par, threads);
            let mut runs: Vec<&mut [(u64, u32)]> = Vec::new();
            let mut rem = pairs.as_mut_slice();
            while !rem.is_empty() {
                let k = rem[0].0;
                let mut len = 1usize;
                while len < rem.len() && rem[len].0 == k {
                    len += 1;
                }
                let (run, rest) = rem.split_at_mut(len);
                rem = rest;
                if len > 1 {
                    runs.push(run);
                }
            }
            let cmp_tie = |a: &(u64, u32), b: &(u64, u32)| -> Ordering {
                let ra = a.1 as usize;
                let rb = b.1 as usize;
                for col in &cols {
                    let ord = col.cmp_rows(ra, rb);
                    if ord != Ordering::Equal {
                        return ord;
                    }
                }
                a.1.cmp(&b.1)
            };
            #[cfg(not(target_arch = "wasm32"))]
            if par {
                use rayon::prelude::*;
                runs.into_par_iter().for_each(|run| {
                    if run.len() >= crate::parallel::PARALLEL_SORT_THRESHOLD {
                        run.par_sort_unstable_by(cmp_tie);
                    } else {
                        run.sort_unstable_by(cmp_tie);
                    }
                });
            } else {
                for run in runs {
                    run.sort_unstable_by(cmp_tie);
                }
            }
            #[cfg(target_arch = "wasm32")]
            for run in runs {
                run.sort_unstable_by(cmp_tie);
            }
            extract_perm_from_pairs(&pairs, n_obs, start, end_excl, par)
        };
        #[cfg(not(target_arch = "wasm32"))]
        if use_par
            && let Some(perm) =
                crate::parallel::try_run_in_pool(threads, || run_general_prefix(true))
        {
            return Some(perm);
        }
        return Some(run_general_prefix(false));
    }

    let mut perm: Vec<usize> = (0..n_obs).collect();
    #[cfg(not(target_arch = "wasm32"))]
    if use_par {
        use rayon::prelude::*;
        if crate::parallel::try_run_in_pool(threads, || {
            perm[start..end_excl].par_sort_by(|&a, &b| {
                for col in &cols {
                    let ord = col.cmp_rows(a, b);
                    if ord != Ordering::Equal {
                        return ord;
                    }
                }
                Ordering::Equal
            });
        })
        .is_some()
        {
            return Some(perm);
        }
    }
    perm[start..end_excl].sort_by(|&a, &b| {
        for col in &cols {
            let ord = col.cmp_rows(a, b);
            if ord != Ordering::Equal {
                return ord;
            }
        }
        Ordering::Equal
    });
    Some(perm)
}

// ===========================================================================
// Parallel Partitioned FxHash CSR Grouping & Radix CSR Grouping
// ===========================================================================

fn build_sorted_offsets_serial(n: usize, is_boundary: impl Fn(usize) -> bool) -> Vec<usize> {
    if n == 0 {
        return vec![0];
    }
    if n == 1 {
        return vec![0, 1];
    }
    let mut offsets = Vec::with_capacity(n.min(1024) + 1);
    offsets.push(0);
    for pos in 1..n {
        if is_boundary(pos) {
            offsets.push(pos);
        }
    }
    offsets.push(n);
    offsets
}

/// Fused pre-sortedness verification + zero-`row_order`-allocation CSR offset construction.
/// When `rows` is `RowSource::All(n)`, returns `RowGroups::from_identity(n, offsets)` without
/// allocating an `8N`-byte `(0..n)` vector!
fn try_group_presorted_by_key<K: Ord + Copy + Sync>(
    rows: RowSource<'_>,
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] use_par: bool,
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] threads: usize,
    key_at: impl Fn(usize) -> K + Sync,
) -> Option<RowGroups> {
    let n = rows.len();
    if n == 0 {
        return Some(RowGroups::empty());
    }
    if n == 1 {
        return Some(match rows {
            RowSource::All(_) => RowGroups::from_identity(1, vec![0, 1]),
            RowSource::Slice(s) => RowGroups::from_single(vec![s[0]]),
        });
    }
    let prefix_end = n.min(64);
    let mut prev = key_at(0);
    for pos in 1..prefix_end {
        let k = key_at(pos);
        if k < prev {
            return None;
        }
        prev = k;
    }

    #[cfg(not(target_arch = "wasm32"))]
    if use_par {
        use rayon::prelude::*;
        let chunk_size = crate::parallel::CHUNK_SIZE;
        let n_chunks = (n - 1).div_ceil(chunk_size);
        if let Some(par_result) = crate::parallel::try_run_in_pool(threads, || {
            let chunks: Option<Vec<Vec<usize>>> = (0..n_chunks)
                .into_par_iter()
                .map(|chunk_idx| {
                    let start = 1 + chunk_idx * chunk_size;
                    let end = (start + chunk_size).min(n);
                    let mut prev = key_at(start - 1);
                    let mut local = Vec::new();
                    for pos in start..end {
                        let k = key_at(pos);
                        if k < prev {
                            return None;
                        }
                        if k != prev {
                            local.push(pos);
                            prev = k;
                        }
                    }
                    Some(local)
                })
                .collect();
            chunks.map(|chunks| {
                let total_bounds: usize = chunks.iter().map(Vec::len).sum();
                let mut offsets = Vec::with_capacity(total_bounds + 2);
                offsets.push(0);
                for c in chunks {
                    offsets.extend_from_slice(&c);
                }
                offsets.push(n);
                match rows {
                    RowSource::All(_) => RowGroups::from_identity(n, offsets),
                    RowSource::Slice(s) => RowGroups::from_raw_parts(s.to_vec(), offsets),
                }
            })
        }) {
            return par_result;
        }
    }

    let mut offsets = Vec::with_capacity(n.min(1024) + 1);
    offsets.push(0);
    let mut prev = key_at(0);
    for pos in 1..n {
        let k = key_at(pos);
        if k < prev {
            return None;
        }
        if k != prev {
            offsets.push(pos);
            prev = k;
        }
    }
    offsets.push(n);
    Some(match rows {
        RowSource::All(_) => RowGroups::from_identity(n, offsets),
        RowSource::Slice(s) => RowGroups::from_raw_parts(s.to_vec(), offsets),
    })
}

fn try_group_presorted_by_cmp(
    rows: RowSource<'_>,
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] use_par: bool,
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] threads: usize,
    cmp_pos: impl Fn(usize, usize) -> Ordering + Sync,
) -> Option<RowGroups> {
    let n = rows.len();
    if n == 0 {
        return Some(RowGroups::empty());
    }
    if n == 1 {
        return Some(match rows {
            RowSource::All(_) => RowGroups::from_identity(1, vec![0, 1]),
            RowSource::Slice(s) => RowGroups::from_single(vec![s[0]]),
        });
    }
    let prefix_end = n.min(64);
    for pos in 1..prefix_end {
        if cmp_pos(pos - 1, pos) == Ordering::Greater {
            return None;
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    if use_par {
        use rayon::prelude::*;
        let chunk_size = crate::parallel::CHUNK_SIZE;
        let n_chunks = (n - 1).div_ceil(chunk_size);
        if let Some(par_result) = crate::parallel::try_run_in_pool(threads, || {
            let chunks: Option<Vec<Vec<usize>>> = (0..n_chunks)
                .into_par_iter()
                .map(|chunk_idx| {
                    let start = 1 + chunk_idx * chunk_size;
                    let end = (start + chunk_size).min(n);
                    let mut local = Vec::new();
                    for pos in start..end {
                        match cmp_pos(pos - 1, pos) {
                            Ordering::Greater => return None,
                            Ordering::Less => local.push(pos),
                            Ordering::Equal => {}
                        }
                    }
                    Some(local)
                })
                .collect();
            chunks.map(|chunks| {
                let total_bounds: usize = chunks.iter().map(Vec::len).sum();
                let mut offsets = Vec::with_capacity(total_bounds + 2);
                offsets.push(0);
                for c in chunks {
                    offsets.extend_from_slice(&c);
                }
                offsets.push(n);
                match rows {
                    RowSource::All(_) => RowGroups::from_identity(n, offsets),
                    RowSource::Slice(s) => RowGroups::from_raw_parts(s.to_vec(), offsets),
                }
            })
        }) {
            return par_result;
        }
    }

    let mut offsets = Vec::with_capacity(n.min(1024) + 1);
    offsets.push(0);
    for pos in 1..n {
        match cmp_pos(pos - 1, pos) {
            Ordering::Greater => return None,
            Ordering::Less => offsets.push(pos),
            Ordering::Equal => {}
        }
    }
    offsets.push(n);
    Some(match rows {
        RowSource::All(_) => RowGroups::from_identity(n, offsets),
        RowSource::Slice(s) => RowGroups::from_raw_parts(s.to_vec(), offsets),
    })
}

/// Parallel partitioned FxHash CSR grouper (`O(N / T + (G / T) log G)`, 100% safe Rust, zero
/// cross-thread hash-table contention, exact ascending `pos` order preserved inside every group).
///
/// Must be called inside `crate::parallel::try_run_in_pool`.
#[cfg(not(target_arch = "wasm32"))]
fn par_group_partitioned_fxhash_csr(
    rows: RowSource<'_>,
    threads: usize,
    single_str_col: Option<&ColumnData>,
    hash_row: impl Fn(usize) -> u64 + Sync,
    eq_rows: impl Fn(usize, usize) -> bool + Sync,
    cmp_rows: impl Fn(usize, usize) -> Ordering + Sync,
) -> RowGroups {
    use rayon::prelude::*;

    let n = rows.len();
    debug_assert!(n > 0 && n <= u32::MAX as usize);

    let n_chunks = threads.clamp(2, 32).min(n / 4096).max(2);
    let chunk_len = n.div_ceil(n_chunks);

    // Phase 1a: parallel hash + per-chunk 64-partition histogram.
    let mut hashes = vec![0u64; n];
    let hist: Vec<[usize; CSR_HASH_PARTITIONS]> = hashes
        .par_chunks_mut(chunk_len)
        .enumerate()
        .map(|(ci, h_chunk)| {
            let base = ci * chunk_len;
            let mut local = [0usize; CSR_HASH_PARTITIONS];
            for (j, slot) in h_chunk.iter_mut().enumerate() {
                let h = hash_row(rows.get(base + j));
                *slot = h;
                local[hash_partition_idx(h)] += 1;
            }
            local
        })
        .collect();
    let actual_chunks = hist.len();
    let mut part_counts = [0usize; CSR_HASH_PARTITIONS];
    for local in &hist {
        for p in 0..CSR_HASH_PARTITIONS {
            part_counts[p] += local[p];
        }
    }

    // Phase 1b: parallel stable scatter of `(hash, pos_u32)` into 64 hash-disjoint partitions.
    // Chunk `0` lands before chunk `1` before chunk `2` inside every partition, preserving exact
    // ascending `pos` order!
    let mut part_buf = vec![(0u64, 0u32); n];
    {
        let mut per_chunk: Vec<Vec<&mut [(u64, u32)]>> = (0..actual_chunks)
            .map(|_| Vec::with_capacity(CSR_HASH_PARTITIONS))
            .collect();
        let mut rem = part_buf.as_mut_slice();
        for p in 0..CSR_HASH_PARTITIONS {
            for (chunk_hist, chunk_out) in hist.iter().zip(per_chunk.iter_mut()) {
                let (slot, rest) = rem.split_at_mut(chunk_hist[p]);
                rem = rest;
                chunk_out.push(slot);
            }
        }
        hashes
            .par_chunks(chunk_len)
            .enumerate()
            .zip(per_chunk.into_par_iter())
            .for_each(|((ci, h_chunk), mut dst_parts)| {
                let base = ci * chunk_len;
                let mut pos_in_part = [0usize; CSR_HASH_PARTITIONS];
                for (j, &h) in h_chunk.iter().enumerate() {
                    let p = hash_partition_idx(h);
                    let idx = pos_in_part[p];
                    dst_parts[p][idx] = (h, (base + j) as u32);
                    pos_in_part[p] = idx + 1;
                }
            });
    }
    drop(hashes);

    // Phase 2: independent parallel per-partition intrusive-bucket FxHash CSR (L2-resident).
    let mut part_slices: Vec<&[(u64, u32)]> = Vec::with_capacity(CSR_HASH_PARTITIONS);
    {
        let mut rem = part_buf.as_slice();
        for &cnt in &part_counts {
            let (slice, rest) = rem.split_at(cnt);
            rem = rest;
            part_slices.push(slice);
        }
    }

    struct PartResult {
        /// `(rep_row, local_start, count)` for each distinct group discovered in this partition.
        groups: Vec<(usize, u32, u32)>,
        /// Contiguous row indices grouped by local gid (each group in strictly ascending `pos`).
        local_rows: Vec<usize>,
    }

    let part_results: Vec<PartResult> = part_slices
        .into_par_iter()
        .map(|slice| {
            let m = slice.len();
            if m == 0 {
                return PartResult {
                    groups: Vec::new(),
                    local_rows: Vec::new(),
                };
            }
            let mut buckets: HashMap<u64, u32, FxBuildHasher> = HashMap::default();
            let mut rep_and_count: Vec<(usize, u32)> = Vec::new();
            let mut next_in_bucket: Vec<u32> = Vec::new();
            let mut pos_to_gid: Vec<u32> = Vec::with_capacity(m);

            for &(h, pos_u32) in slice {
                let row = rows.get(pos_u32 as usize);
                let head = buckets.get(&h).copied().unwrap_or(u32::MAX);
                let mut cur = head;
                let mut found = None;
                while cur != u32::MAX {
                    if eq_rows(rep_and_count[cur as usize].0, row) {
                        found = Some(cur);
                        break;
                    }
                    cur = next_in_bucket[cur as usize];
                }
                let gid = if let Some(g) = found {
                    rep_and_count[g as usize].1 += 1;
                    g
                } else {
                    let g = rep_and_count.len() as u32;
                    rep_and_count.push((row, 1));
                    next_in_bucket.push(head);
                    buckets.insert(h, g);
                    g
                };
                pos_to_gid.push(gid);
            }

            let g_cnt = rep_and_count.len();
            let mut groups = Vec::with_capacity(g_cnt);
            let mut cursor = vec![0usize; g_cnt];
            let mut acc = 0u32;
            for (gid, &(rep_row, cnt)) in rep_and_count.iter().enumerate() {
                cursor[gid] = acc as usize;
                groups.push((rep_row, acc, cnt));
                acc += cnt;
            }
            let mut local_rows = vec![0usize; m];
            for (&(_, pos_u32), &gid) in slice.iter().zip(pos_to_gid.iter()) {
                let slot = &mut cursor[gid as usize];
                local_rows[*slot] = rows.get(pos_u32 as usize);
                *slot += 1;
            }
            PartResult { groups, local_rows }
        })
        .collect();
    drop(part_buf);

    // Phase 3: sort ONLY the `G` distinct group representatives in exact Stata order.
    let total_groups: usize = part_results.iter().map(|p| p.groups.len()).sum();
    let mut all_groups: Vec<(u8, u32, u32, usize)> = Vec::with_capacity(total_groups);
    for (pid, pr) in part_results.iter().enumerate() {
        for &(rep_row, local_start, cnt) in &pr.groups {
            all_groups.push((pid as u8, local_start, cnt, rep_row));
        }
    }
    if let Some(str_col) = single_str_col {
        sort_string_group_indices_by_col(str_col, &mut all_groups, |g| g.3, true, threads);
    } else if total_groups >= crate::parallel::PARALLEL_SORT_THRESHOLD {
        all_groups.par_sort_unstable_by(|a, b| cmp_rows(a.3, b.3));
    } else {
        all_groups.sort_unstable_by(|a, b| cmp_rows(a.3, b.3));
    }

    // Phase 4: build CSR offsets and copy each group's contiguous row slice in parallel.
    let mut offsets = Vec::with_capacity(total_groups + 1);
    offsets.push(0);
    let mut acc = 0usize;
    for g in &all_groups {
        acc += g.2 as usize;
        offsets.push(acc);
    }
    debug_assert_eq!(acc, n);

    let mut row_order = vec![0usize; n];
    // Chunk groups into ~`min(threads, 64) * 4` contiguous output spans for low-overhead parallel copy.
    let n_copy_tasks = threads.min(64).saturating_mul(4).min(total_groups).max(1);
    let groups_per_task = total_groups.div_ceil(n_copy_tasks);
    let mut out_spans: Vec<(usize, usize, &mut [usize])> = Vec::with_capacity(n_copy_tasks);
    {
        let mut rem = row_order.as_mut_slice();
        let mut g_start = 0usize;
        while g_start < total_groups {
            let g_end = (g_start + groups_per_task).min(total_groups);
            let span_len = offsets[g_end] - offsets[g_start];
            let (span, rest) = rem.split_at_mut(span_len);
            rem = rest;
            out_spans.push((g_start, g_end, span));
            g_start = g_end;
        }
    }
    out_spans
        .into_par_iter()
        .for_each(|(g_start, g_end, dst_span)| {
            let mut cursor = 0usize;
            for &(pid, local_start, cnt, _) in &all_groups[g_start..g_end] {
                let len = cnt as usize;
                let ls = local_start as usize;
                let src = &part_results[pid as usize].local_rows[ls..ls + len];
                dst_span[cursor..cursor + len].copy_from_slice(src);
                cursor += len;
            }
        });

    RowGroups::from_raw_parts(row_order, offsets)
}

/// Main entrypoint for `group_variables_source_sorted_with_threads`.
pub(crate) fn group_variables_source_sorted_impl(
    vars: &[StataVariable],
    col_indices: &[usize],
    rows: RowSource<'_>,
    threads: usize,
) -> RowGroups {
    let n = rows.len();
    if n == 0 {
        return RowGroups::empty();
    }
    if col_indices.is_empty() {
        return match rows {
            RowSource::All(_) => RowGroups::from_identity(n, vec![0, n]),
            RowSource::Slice(s) => RowGroups::from_single(s.to_vec()),
        };
    }
    #[cfg(not(target_arch = "wasm32"))]
    let use_par = threads > 1
        && crate::parallel::is_worth_threads(n, crate::parallel::PARALLEL_GROUP_THRESHOLD);
    #[cfg(target_arch = "wasm32")]
    let use_par = {
        let _ = threads;
        false
    };

    // Fast path 1: any 1..=K packable columns (`byte`, `int`, `long`, `float`, `double`,
    // `str1..str8`) whose combined key bits fit in `<= 128` bits!
    if let Some((total_bits, widths)) = multi_key_packed_bits(vars, col_indices) {
        let cols: Vec<&ColumnData> = key_indices_to_cols(vars, col_indices);
        // Presorted check (typed zero-dispatch for 1-col numeric, packed key for multi-col).
        if col_indices.len() == 1 {
            let col = cols[0];
            if let Some(groups) = try_group_presorted_single_packable(col, rows, use_par, threads) {
                return groups;
            }
        } else if let Some(groups) = try_group_presorted_by_cmp(rows, use_par, threads, |a, b| {
            let ra = rows.get(a);
            let rb = rows.get(b);
            for col in &cols {
                let ord = col.cmp_rows(ra, rb);
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            Ordering::Equal
        }) {
            return groups;
        }

        if n <= u32::MAX as usize {
            let run_radix_group = |par: bool| -> RowGroups {
                if total_bits <= 32 {
                    let mut packed = pack_u32_keys(&cols, &widths, total_bits, rows, 0, n, 0, par);
                    sort_packed_u32_key_rows_with_threads(&mut packed, par, threads);
                    #[cfg(not(target_arch = "wasm32"))]
                    let offsets = if par {
                        super::build_sorted_offsets_par(n, |pos| {
                            (packed[pos] >> 32) != (packed[pos - 1] >> 32)
                        })
                    } else {
                        build_sorted_offsets_serial(n, |pos| {
                            (packed[pos] >> 32) != (packed[pos - 1] >> 32)
                        })
                    };
                    #[cfg(target_arch = "wasm32")]
                    let offsets = build_sorted_offsets_serial(n, |pos| {
                        (packed[pos] >> 32) != (packed[pos - 1] >> 32)
                    });
                    #[cfg(not(target_arch = "wasm32"))]
                    let row_order: Vec<usize> = if par {
                        use rayon::prelude::*;
                        packed
                            .into_par_iter()
                            .map(|p| rows.get((p as u32) as usize))
                            .collect()
                    } else {
                        packed
                            .into_iter()
                            .map(|p| rows.get((p as u32) as usize))
                            .collect()
                    };
                    #[cfg(target_arch = "wasm32")]
                    let row_order: Vec<usize> = packed
                        .into_iter()
                        .map(|p| rows.get((p as u32) as usize))
                        .collect();
                    RowGroups::from_raw_parts(row_order, offsets)
                } else if total_bits <= 64 {
                    let mut pairs = pack_u64_keys(&cols, &widths, total_bits, rows, 0, n, 0, par);
                    sort_key_row_pairs_with_threads(&mut pairs, par, threads);
                    #[cfg(not(target_arch = "wasm32"))]
                    let offsets = if par {
                        super::build_sorted_offsets_par(n, |pos| pairs[pos].0 != pairs[pos - 1].0)
                    } else {
                        build_sorted_offsets_serial(n, |pos| pairs[pos].0 != pairs[pos - 1].0)
                    };
                    #[cfg(target_arch = "wasm32")]
                    let offsets =
                        build_sorted_offsets_serial(n, |pos| pairs[pos].0 != pairs[pos - 1].0);
                    #[cfg(not(target_arch = "wasm32"))]
                    let row_order: Vec<usize> = if par {
                        use rayon::prelude::*;
                        pairs
                            .into_par_iter()
                            .map(|(_, pos)| rows.get(pos as usize))
                            .collect()
                    } else {
                        pairs
                            .into_iter()
                            .map(|(_, pos)| rows.get(pos as usize))
                            .collect()
                    };
                    #[cfg(target_arch = "wasm32")]
                    let row_order: Vec<usize> = pairs
                        .into_iter()
                        .map(|(_, pos)| rows.get(pos as usize))
                        .collect();
                    RowGroups::from_raw_parts(row_order, offsets)
                } else {
                    let mut triples =
                        pack_u128_keys(&cols, &widths, total_bits, rows, 0, n, 0, par);
                    sort_u128_key_triples(&mut triples, par, threads);
                    #[cfg(not(target_arch = "wasm32"))]
                    let offsets = if par {
                        super::build_sorted_offsets_par(n, |pos| {
                            triples[pos].0 != triples[pos - 1].0
                                || triples[pos].1 != triples[pos - 1].1
                        })
                    } else {
                        build_sorted_offsets_serial(n, |pos| {
                            triples[pos].0 != triples[pos - 1].0
                                || triples[pos].1 != triples[pos - 1].1
                        })
                    };
                    #[cfg(target_arch = "wasm32")]
                    let offsets = build_sorted_offsets_serial(n, |pos| {
                        triples[pos].0 != triples[pos - 1].0 || triples[pos].1 != triples[pos - 1].1
                    });
                    #[cfg(not(target_arch = "wasm32"))]
                    let row_order: Vec<usize> = if par {
                        use rayon::prelude::*;
                        triples
                            .into_par_iter()
                            .map(|(_, _, pos)| rows.get(pos as usize))
                            .collect()
                    } else {
                        triples
                            .into_iter()
                            .map(|(_, _, pos)| rows.get(pos as usize))
                            .collect()
                    };
                    #[cfg(target_arch = "wasm32")]
                    let row_order: Vec<usize> = triples
                        .into_iter()
                        .map(|(_, _, pos)| rows.get(pos as usize))
                        .collect();
                    RowGroups::from_raw_parts(row_order, offsets)
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            if use_par
                && let Some(groups) =
                    crate::parallel::try_run_in_pool(threads, || run_radix_group(true))
            {
                return groups;
            }
            return run_radix_group(false);
        }

        // > 4B rows fallback (u64/u128 serial CSR hash).
        if col_indices.len() == 1 {
            let col = cols[0];
            return super::group_unsorted_serial_by_key(rows, |pos| {
                key_value_for_packable_col(col, rows.get(pos))
            });
        }
    }

    // Fast path 2: single `str9+` or `StrL` column.
    if col_indices.len() == 1 {
        let col = vars[col_indices[0]].data();
        if let Some(groups) = try_group_presorted_by_cmp(rows, use_par, threads, |a, b| {
            col.str_bytes_at(rows.get(a))
                .unwrap_or(&[])
                .cmp(col.str_bytes_at(rows.get(b)).unwrap_or(&[]))
        }) {
            return groups;
        }
        if let ColumnData::Str(s_col) = col
            && n <= u32::MAX as usize
            && has_groups_below(2.0, rows, &[col])
        {
            #[cfg(not(target_arch = "wasm32"))]
            if use_par
                && let Some(groups) = crate::parallel::try_run_in_pool(threads, || {
                    group_by_sorting_str(rows, s_col, true, threads)
                })
            {
                return groups;
            }
            return group_by_sorting_str(rows, s_col, false, 1);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if use_par && n <= u32::MAX as usize {
            use std::hash::Hasher as _;
            let hash_str_row = |row: usize| -> u64 {
                let bytes = col.str_bytes_at(row).unwrap_or(&[]);
                let mut h = FxHasher::default();
                h.write_u64(bytes.len() as u64);
                h.write(bytes);
                h.finish()
            };
            let eq_str_rows = |a: usize, b: usize| -> bool {
                col.str_bytes_at(a).unwrap_or(&[]) == col.str_bytes_at(b).unwrap_or(&[])
            };
            let cmp_str_rows = |a: usize, b: usize| -> Ordering {
                col.str_bytes_at(a)
                    .unwrap_or(&[])
                    .cmp(col.str_bytes_at(b).unwrap_or(&[]))
            };
            if let Some(groups) = crate::parallel::try_run_in_pool(threads, || {
                par_group_partitioned_fxhash_csr(
                    rows,
                    threads,
                    Some(col),
                    hash_str_row,
                    eq_str_rows,
                    cmp_str_rows,
                )
            }) {
                return groups;
            }
        }
        return group_unsorted_serial_str(rows, col);
    }

    // General multi-column path: pre-sorted check, then parallel partitioned FxHash CSR or serial
    // intrusive-bucket FxHash CSR.
    let cols: Vec<&ColumnData> = key_indices_to_cols(vars, col_indices);
    let cmp_rows_cols = |a: usize, b: usize| -> Ordering {
        for col in &cols {
            let ord = col.cmp_rows(a, b);
            if ord != Ordering::Equal {
                return ord;
            }
        }
        Ordering::Equal
    };
    let eq_rows_cols = |a: usize, b: usize| -> bool {
        for col in &cols {
            if col.cmp_rows(a, b) != Ordering::Equal {
                return false;
            }
        }
        true
    };

    if let Some(groups) = try_group_presorted_by_cmp(rows, use_par, threads, |a, b| {
        cmp_rows_cols(rows.get(a), rows.get(b))
    }) {
        return groups;
    }

    // With larger groups, one hash pass that reads every column in row order is cheaper than reading
    // the later keys group by group.
    if has_groups_below(16.0, rows, &cols) {
        return group_by_refining(vars, col_indices, rows, threads);
    }

    #[cfg(not(target_arch = "wasm32"))]
    if use_par
        && n <= u32::MAX as usize
        && let Some(groups) = crate::parallel::try_run_in_pool(threads, || {
            par_group_partitioned_fxhash_csr(
                rows,
                threads,
                None,
                |r| hash_row_cols(&cols, r),
                eq_rows_cols,
                cmp_rows_cols,
            )
        })
    {
        return groups;
    }

    // Serial intrusive-bucket FxHash CSR fallback.
    let use_u32 = n <= u32::MAX as usize;
    let mut buckets: HashMap<u64, usize, FxBuildHasher> = HashMap::default();
    let mut rep_and_count: Vec<(usize, usize)> = Vec::new();
    let mut next_in_bucket: Vec<usize> = Vec::new();
    let mut pos_to_raw_gid_u32: Vec<u32> = Vec::with_capacity(if use_u32 { n } else { 0 });
    let mut pos_to_raw_gid_wide: Vec<usize> = Vec::with_capacity(if use_u32 { 0 } else { n });

    for pos in 0..n {
        let row = rows.get(pos);
        let h = hash_row_cols(&cols, row);
        let mut found = None;
        let head = buckets.get(&h).copied().unwrap_or(usize::MAX);
        let mut cur = head;
        while cur != usize::MAX {
            if eq_rows_cols(rep_and_count[cur].0, row) {
                found = Some(cur);
                break;
            }
            cur = next_in_bucket[cur];
        }
        let gid = if let Some(g) = found {
            rep_and_count[g].1 += 1;
            g
        } else {
            let g = rep_and_count.len();
            rep_and_count.push((row, 1));
            next_in_bucket.push(head);
            buckets.insert(h, g);
            g
        };
        if use_u32 {
            pos_to_raw_gid_u32.push(gid as u32);
        } else {
            pos_to_raw_gid_wide.push(gid);
        }
    }

    let n_groups = rep_and_count.len();
    let mut sorted_raw_gids: Vec<usize> = (0..n_groups).collect();
    sorted_raw_gids
        .sort_unstable_by(|&a, &b| cmp_rows_cols(rep_and_count[a].0, rep_and_count[b].0));

    let mut offsets = Vec::with_capacity(n_groups + 1);
    let mut cursor = vec![0usize; n_groups];
    let mut acc = 0usize;
    offsets.push(0);
    for &raw_gid in &sorted_raw_gids {
        cursor[raw_gid] = acc;
        acc += rep_and_count[raw_gid].1;
        offsets.push(acc);
    }

    let mut row_order = vec![0usize; n];
    if use_u32 {
        for (pos, &raw_gid) in pos_to_raw_gid_u32.iter().enumerate() {
            let slot = &mut cursor[raw_gid as usize];
            row_order[*slot] = rows.get(pos);
            *slot += 1;
        }
    } else {
        for (pos, &raw_gid) in pos_to_raw_gid_wide.iter().enumerate() {
            let slot = &mut cursor[raw_gid];
            row_order[*slot] = rows.get(pos);
            *slot += 1;
        }
    }
    RowGroups::from_raw_parts(row_order, offsets)
}

/// Whether the rows seem to form more than one group per `size` rows, judged by the different keys
/// in a sample of evenly spaced rows. It chooses between two ways to the same groups.
///
/// The step is odd, and 37 on long data, so that few periods of panel data divide it. A sample of
/// every `step`-th row of groups with `size` rows holds `(1 - exp(-x)) / x` different keys per
/// sampled row, `x = size / step`.
fn has_groups_below(size: f64, rows: RowSource<'_>, cols: &[&ColumnData]) -> bool {
    let n = rows.len();
    if n < 2000 {
        return false;
    }
    let step = (n / 100).min(37) | 1;
    let sample = n / step;
    let mut seen: HashSet<u64, FxBuildHasher> =
        HashSet::with_capacity_and_hasher(sample, FxBuildHasher::default());
    seen.extend((0..sample).map(|i| hash_row_cols(cols, rows.get(i * step))));
    let x = size / step as f64;
    seen.len() as f64 > sample as f64 * (1.0 - (-x).exp()) / x
}

/// Groups by one `str#` column by sorting `(eight bytes, position)` pairs: cheaper than a hash table
/// with one entry per group when most rows open a new group.
fn group_by_sorting_str(
    rows: RowSource<'_>,
    col: &FixedStrColumn,
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] par: bool,
    threads: usize,
) -> RowGroups {
    let n = rows.len();
    let bytes_of = |pos: usize| col.bytes_at(rows.get(pos));
    let pair = |pos: usize| (pack_str_bytes_prefix_u64(bytes_of(pos), 0), pos as u32);
    let width = usize::from(col.width());
    #[cfg(not(target_arch = "wasm32"))]
    if par {
        use rayon::prelude::*;
        let mut pairs: Vec<(u64, u32)> = (0..n).into_par_iter().map(pair).collect();
        sort_fixed_str_pairs_rec(width, bytes_of, &mut pairs, 0, 0, true, threads);
        let offsets = super::build_sorted_offsets_par(n, |i| {
            pairs[i].0 != pairs[i - 1].0
                || bytes_of(pairs[i].1 as usize) != bytes_of(pairs[i - 1].1 as usize)
        });
        let order = pairs.par_iter().map(|p| rows.get(p.1 as usize)).collect();
        return RowGroups::from_raw_parts(order, offsets);
    }
    let mut pairs: Vec<(u64, u32)> = (0..n).map(pair).collect();
    sort_fixed_str_pairs_rec(width, bytes_of, &mut pairs, 0, 0, false, threads);
    let offsets = build_sorted_offsets_serial(n, |i| {
        pairs[i].0 != pairs[i - 1].0
            || bytes_of(pairs[i].1 as usize) != bytes_of(pairs[i - 1].1 as usize)
    });
    let order = pairs.iter().map(|p| rows.get(p.1 as usize)).collect();
    RowGroups::from_raw_parts(order, offsets)
}

/// Rows that agree so far up to which [`refine_runs`] compares the remaining keys row by row.
const REFINE_COMPARE_MAX: usize = 64;

/// How many of the leading keys [`group_variables_source_sorted_impl`] can group in one pass: as
/// many as pack into 128 bits, or a single text column.
fn one_pass_keys(vars: &[StataVariable], col_indices: &[usize], n: usize) -> usize {
    let mut bits = 0u32;
    let packable = col_indices.iter().take_while(|&&i| {
        packable_key_bits(vars[i].data()).is_some_and(|w| {
            bits += w;
            bits <= 128
        })
    });
    match packable.count() {
        k if n <= u32::MAX as usize => k.max(1),
        _ => 1,
    }
}

/// Groups by keys that do not fit one pass: by the leading keys first, then every group with more
/// than one row by the keys after them, until no key or no such group is left. A long run of rows
/// that agree so far takes the one-pass grouping again, a short one a stable comparison sort.
fn group_by_refining(
    vars: &[StataVariable],
    col_indices: &[usize],
    rows: RowSource<'_>,
    threads: usize,
) -> RowGroups {
    let n = rows.len();
    let first = one_pass_keys(vars, col_indices, n);
    let groups = group_variables_source_sorted_impl(vars, &col_indices[..first], rows, threads);
    if groups.len() == n {
        return groups;
    }
    let offsets = groups.offsets;
    let mut order = match groups.order {
        super::RowOrderStorage::Explicit(v) => v,
        super::RowOrderStorage::Identity { n, .. } => (0..n).collect(),
    };
    let mut starts = vec![false; n];
    // `(first position, end, number of keys the rows agree in)`.
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    for w in offsets.windows(2) {
        starts[w[0]] = true;
        if w[1] - w[0] > 1 {
            runs.push((w[0], w[1], first));
        }
    }
    drop(offsets);
    refine_runs(vars, col_indices, &mut order, &mut starts, runs, threads);
    let offsets = build_sorted_offsets_serial(n, |pos| starts[pos]);
    RowGroups::from_raw_parts(order, offsets)
}

fn refine_runs(
    vars: &[StataVariable],
    col_indices: &[usize],
    order: &mut [usize],
    starts: &mut [bool],
    mut runs: Vec<(usize, usize, usize)>,
    threads: usize,
) {
    while let Some((start, end, done)) = runs.pop() {
        let rest = &col_indices[done..];
        let run = &mut order[start..end];
        if run.len() <= REFINE_COMPARE_MAX {
            let mut cols = key_indices_to_cols(vars, rest);
            // A key in which all these rows agree needs no sorting.
            let agree =
                |col: &&ColumnData| run.windows(2).all(|w| col.cmp_rows(w[0], w[1]).is_eq());
            cols.drain(..cols.iter().take_while(|col| agree(col)).count());
            let cmp = |a: usize, b: usize| {
                cols.iter()
                    .map(|col| col.cmp_rows(a, b))
                    .find(|ord| ord.is_ne())
                    .unwrap_or(Ordering::Equal)
            };
            // Marks the groups up to the first descent.
            let mut mark = |run: &[usize]| {
                (1..run.len()).all(|i| {
                    let ord = cmp(run[i - 1], run[i]);
                    starts[start + i] = ord.is_ne();
                    ord.is_le()
                })
            };
            if !mark(run) {
                run.sort_by(|&a, &b| cmp(a, b));
                mark(run);
            }
            continue;
        }
        let k = one_pass_keys(vars, rest, run.len());
        let groups =
            group_variables_source_sorted_impl(vars, &rest[..k], RowSource::Slice(run), threads);
        run.copy_from_slice(groups.row_order());
        for w in groups.offsets.windows(2) {
            starts[start + w[0]] = true;
            if w[1] - w[0] > 1 && k < rest.len() {
                runs.push((start + w[0], start + w[1], done + k));
            }
        }
    }
}

#[inline]
fn key_indices_to_cols<'a>(
    vars: &'a [StataVariable],
    col_indices: &[usize],
) -> Vec<&'a ColumnData> {
    col_indices.iter().map(|&i| vars[i].data()).collect()
}

/// Typed zero-dispatch presorted check for a single packable column.
fn try_group_presorted_single_packable(
    col: &ColumnData,
    rows: RowSource<'_>,
    use_par: bool,
    threads: usize,
) -> Option<RowGroups> {
    match col {
        ColumnData::Byte(v) => {
            try_group_presorted_by_key(rows, use_par, threads, |pos| v[rows.get(pos)].raw())
        }
        ColumnData::Int(v) => {
            try_group_presorted_by_key(rows, use_par, threads, |pos| v[rows.get(pos)].raw())
        }
        ColumnData::Long(v) => {
            try_group_presorted_by_key(rows, use_par, threads, |pos| v[rows.get(pos)].raw())
        }
        ColumnData::Float(v) => {
            try_group_presorted_by_key(rows, use_par, threads, |pos| v[rows.get(pos)].sort_key())
        }
        ColumnData::Double(v) => {
            try_group_presorted_by_key(rows, use_par, threads, |pos| v[rows.get(pos)].sort_key())
        }
        ColumnData::Str(s) => {
            let w = s.width();
            try_group_presorted_by_key(rows, use_par, threads, |pos| {
                pack_short_str_bits(s.bytes_at(rows.get(pos)), w)
            })
        }
        ColumnData::StrL(_) => None,
    }
}

/// Serial FxHash CSR grouper for `str9+`/`StrL` that uses prefix-packed radix sort for the `G`
/// distinct group representatives instead of indirect `O(G log G)` comparisons.
fn group_unsorted_serial_str(rows: RowSource<'_>, col: &ColumnData) -> RowGroups {
    let n = rows.len();
    let use_u32 = n <= u32::MAX as usize;
    let mut index: HashMap<&[u8], usize, FxBuildHasher> = HashMap::default();
    let mut rep_and_count: Vec<(usize, usize)> = Vec::new();
    let mut pos_to_raw_gid_u32: Vec<u32> = Vec::with_capacity(if use_u32 { n } else { 0 });
    let mut pos_to_raw_gid_wide: Vec<usize> = Vec::with_capacity(if use_u32 { 0 } else { n });

    for pos in 0..n {
        let row = rows.get(pos);
        let bytes = col.str_bytes_at(row).unwrap_or(&[]);
        let gid = if let Some(&g) = index.get(bytes) {
            rep_and_count[g].1 += 1;
            g
        } else {
            let g = rep_and_count.len();
            index.insert(bytes, g);
            rep_and_count.push((row, 1));
            g
        };
        if use_u32 {
            pos_to_raw_gid_u32.push(gid as u32);
        } else {
            pos_to_raw_gid_wide.push(gid);
        }
    }

    let n_groups = rep_and_count.len();
    let mut sorted_raw_gids: Vec<usize> = (0..n_groups).collect();
    sort_string_group_indices_by_col(col, &mut sorted_raw_gids, |&g| rep_and_count[g].0, false, 1);

    let mut offsets = Vec::with_capacity(n_groups + 1);
    let mut cursor = vec![0usize; n_groups];
    let mut acc = 0usize;
    offsets.push(0);
    for &raw_gid in &sorted_raw_gids {
        cursor[raw_gid] = acc;
        acc += rep_and_count[raw_gid].1;
        offsets.push(acc);
    }

    let mut row_order = vec![0usize; n];
    if use_u32 {
        for (pos, &raw_gid) in pos_to_raw_gid_u32.iter().enumerate() {
            let slot = &mut cursor[raw_gid as usize];
            row_order[*slot] = rows.get(pos);
            *slot += 1;
        }
    } else {
        for (pos, &raw_gid) in pos_to_raw_gid_wide.iter().enumerate() {
            let slot = &mut cursor[raw_gid];
            row_order[*slot] = rows.get(pos);
            *slot += 1;
        }
    }
    RowGroups::from_raw_parts(row_order, offsets)
}

// ===========================================================================
// 2-Pass L2-Blocked Bijection Permutation Plan (zero `unsafe`)
// ===========================================================================

/// Precomputed 2-pass cache-blocked permutation schedule shared read-only across all eligible
/// columns in `permute_rows_unchecked_with_threads`.
///
/// For `N >= 131_072` (e.g., `1M` rows across 22 columns), direct `dst[i] = src[perm[i]]` causes
/// `V * N` random DRAM cache-line & L2 dTLB misses (8x DRAM bandwidth amplification on 1T,
/// explaining the 25.99x `100K -> 1M` `sort_num_1m` cliff). Partitioning destinations into at most
/// `L2_PERM_MAX_BUCKETS` (64) contiguous destination blocks turns every column into:
///   - Pass 1: sequential read of `src` -> `<= 64` sequential write streams into `tmp`
///     (fits L1 dTLB write streams with full hardware prefetcher & write-combining bandwidth),
///   - Pass 2: sequential read of `tmp` -> random scatter restricted to `block_size` destination
///     rows (e.g., `16K` rows = `128 KiB` for `double` or `64 KiB` for `long` at `N = 1M`,
///     scaling proportionally for larger `N` or wider fixed strings).
pub(crate) struct L2PermPlan {
    n_obs: usize,
    n_buckets: usize,
    /// `bucket_starts[b]..bucket_starts[b+1]` is the contiguous range for bucket `b`.
    bucket_starts: [usize; L2_PERM_MAX_BUCKETS + 1],
    /// For each source row `r in 0..n_obs`, destination coarse bucket `0..n_buckets`.
    bucket_of_src: Vec<u8>,
    /// In bucket-partitioned Pass-1 order, destination offset within bucket `b`.
    local_dsts: LocalDsts,
}

enum LocalDsts {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl L2PermPlan {
    /// Build an L2-blocked permutation schedule for bijection `perm` (`perm.len() >= L2_PERM_MIN_ROWS`).
    /// Returns `None` if `perm.len() < L2_PERM_MIN_ROWS` or exceeds `u32::MAX`.
    pub(crate) fn build(perm: &[usize]) -> Option<Self> {
        let n = perm.len();
        if n < L2_PERM_MIN_ROWS || n > u32::MAX as usize {
            return None;
        }
        let block_size = n.div_ceil(L2_PERM_MAX_BUCKETS).next_power_of_two();
        let block_shift = block_size.trailing_zeros();
        let local_mask = (block_size - 1) as u32;
        let n_buckets = n.div_ceil(block_size);
        debug_assert!((1..=L2_PERM_MAX_BUCKETS).contains(&n_buckets));

        let mut bucket_starts = [0usize; L2_PERM_MAX_BUCKETS + 1];
        for (b, slot) in bucket_starts.iter_mut().enumerate().take(n_buckets) {
            *slot = b * block_size;
        }
        bucket_starts[n_buckets] = n;

        // Compute inverse permutation `inv[src] = dst` once for all columns.
        let mut inv = vec![0u32; n];
        for (dst, &src) in perm.iter().enumerate() {
            inv[src] = dst as u32;
        }

        let mut bucket_of_src = Vec::with_capacity(n);
        let mut write_pos = [0usize; L2_PERM_MAX_BUCKETS];
        write_pos[..n_buckets].copy_from_slice(&bucket_starts[..n_buckets]);

        let local_dsts = if block_size <= usize::from(u16::MAX) + 1 {
            let mut locals = vec![0u16; n];
            for &dst in &inv {
                let b = (dst >> block_shift) as usize;
                bucket_of_src.push(b as u8);
                let p = write_pos[b];
                locals[p] = (dst & local_mask) as u16;
                write_pos[b] = p + 1;
            }
            LocalDsts::U16(locals)
        } else {
            let mut locals = vec![0u32; n];
            for &dst in &inv {
                let b = (dst >> block_shift) as usize;
                bucket_of_src.push(b as u8);
                let p = write_pos[b];
                locals[p] = dst & local_mask;
                write_pos[b] = p + 1;
            }
            LocalDsts::U32(locals)
        };

        Some(Self {
            n_obs: n,
            n_buckets,
            bucket_starts,
            bucket_of_src,
            local_dsts,
        })
    }

    /// Permute `src` into `dst` (where `dst` may be `src` itself after Pass 1 copies into `tmp`).
    /// `tmp` is resized to `self.n_obs` and reused across calls on the same thread.
    pub(crate) fn permute_slice_in_place<T: Copy>(&self, data: &mut [T], tmp: &mut Vec<T>) {
        if self.n_obs == 0 {
            return;
        }
        tmp.resize(self.n_obs, data[0]);
        self.permute_slice_by_way_of(data, tmp);
    }

    /// [`Self::permute_slice_in_place`] with a buffer of the right length.
    pub(crate) fn permute_slice_by_way_of<T: Copy>(&self, data: &mut [T], tmp: &mut [T]) {
        debug_assert_eq!((data.len(), tmp.len()), (self.n_obs, self.n_obs));
        let mut write_pos = [0usize; L2_PERM_MAX_BUCKETS];
        write_pos[..self.n_buckets].copy_from_slice(&self.bucket_starts[..self.n_buckets]);

        // Pass 1: sequential read of `data` + `bucket_of_src`, `<= 64` sequential write streams.
        for (&val, &b) in data.iter().zip(self.bucket_of_src.iter()) {
            let bi = usize::from(b);
            let p = write_pos[bi];
            tmp[p] = val;
            write_pos[bi] = p + 1;
        }

        // Pass 2: scatter each L2-resident block back into `data` in place.
        match &self.local_dsts {
            LocalDsts::U16(locals) => {
                for b in 0..self.n_buckets {
                    let start = self.bucket_starts[b];
                    let end = self.bucket_starts[b + 1];
                    let dst_block = &mut data[start..end];
                    let tmp_block = &tmp[start..end];
                    let loc_block = &locals[start..end];
                    for (&val, &ld) in tmp_block.iter().zip(loc_block.iter()) {
                        dst_block[usize::from(ld)] = val;
                    }
                }
            }
            LocalDsts::U32(locals) => {
                for b in 0..self.n_buckets {
                    let start = self.bucket_starts[b];
                    let end = self.bucket_starts[b + 1];
                    let dst_block = &mut data[start..end];
                    let tmp_block = &tmp[start..end];
                    let loc_block = &locals[start..end];
                    for (&val, &ld) in tmp_block.iter().zip(loc_block.iter()) {
                        dst_block[ld as usize] = val;
                    }
                }
            }
        }
    }

    /// Permute read-only `src` into a fresh `Vec<T>` (for shared CoW `Arc<ColumnData>` columns).
    pub(crate) fn permute_slice_copy<T: Copy>(&self, src: &[T]) -> Vec<T> {
        debug_assert_eq!(src.len(), self.n_obs);
        if self.n_obs == 0 {
            return Vec::new();
        }
        let mut tmp = vec![src[0]; self.n_obs];
        let mut write_pos = [0usize; L2_PERM_MAX_BUCKETS];
        write_pos[..self.n_buckets].copy_from_slice(&self.bucket_starts[..self.n_buckets]);
        for (&val, &b) in src.iter().zip(self.bucket_of_src.iter()) {
            let bi = usize::from(b);
            let p = write_pos[bi];
            tmp[p] = val;
            write_pos[bi] = p + 1;
        }
        let mut dst = vec![src[0]; self.n_obs];
        match &self.local_dsts {
            LocalDsts::U16(locals) => {
                for b in 0..self.n_buckets {
                    let start = self.bucket_starts[b];
                    let end = self.bucket_starts[b + 1];
                    let dst_block = &mut dst[start..end];
                    let tmp_block = &tmp[start..end];
                    let loc_block = &locals[start..end];
                    for (&val, &ld) in tmp_block.iter().zip(loc_block.iter()) {
                        dst_block[usize::from(ld)] = val;
                    }
                }
            }
            LocalDsts::U32(locals) => {
                for b in 0..self.n_buckets {
                    let start = self.bucket_starts[b];
                    let end = self.bucket_starts[b + 1];
                    let dst_block = &mut dst[start..end];
                    let tmp_block = &tmp[start..end];
                    let loc_block = &locals[start..end];
                    for (&val, &ld) in tmp_block.iter().zip(loc_block.iter()) {
                        dst_block[ld as usize] = val;
                    }
                }
            }
        }
        dst
    }
}

#[cfg(test)]
mod tests {
    use super::sort_numbers;

    #[test]
    fn numbers_are_sorted_like_total_cmp() {
        // The codes of `.`, `.a` and `.z` in a `double`, and NaN with either sign.
        let codes =
            [0, 1, 26].map(|code: u64| f64::from_bits(0x7fe0_0000_0000_0000 + (code << 40)));
        let [dot, dot_a, dot_z] = codes;
        let (high, low, nan) = (f64::INFINITY, f64::NEG_INFINITY, f64::NAN);
        let ends = [
            0.0, -0.0, 1e307, -1e307, high, low, 5e-324, -5e-324, dot_z, dot, dot_a, nan, -nan,
        ];
        let mixed = |i: usize| match i % 7 {
            0 => ends[i / 7 % ends.len()],
            k => ((i * 7919 % 1009) as f64 - 500.0) / k as f64,
        };
        for n in [0, 1, 2, 64, 65, 3_000] {
            let mut values: Vec<f64> = (0..n).map(mixed).collect();
            let mut expected = values.clone();
            expected.sort_by(f64::total_cmp);
            sort_numbers(&mut values);
            let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&values), bits(&expected), "{n} numbers");
        }
    }
}
