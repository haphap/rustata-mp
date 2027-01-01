//! Streaming Stata `.dta` (releases 117, 118, 119) reader and V118 writer.
//!
//! Eliminates full-file double-buffering (`fs::read` / full `Cursor<Vec<u8>>`), per-row `Vec<Value>`
//! heap allocations, and geometric column reallocations while preserving:
//! - Exact Stata native-sentinel bit fidelity across all 5 numeric types and all 27 missing codes
//!   (including legacy `-128`/`-32768`/`-2147483648`/sub-min float promotions and `-0.0 -> +0.0`).
//! - V117 Windows-1252 transcoding (with auto-width widening) and V118/V119 raw non-UTF-8 bytes in
//!   `<header><label>`, `<variable_labels>`, `<characteristics>`, `<value_labels>`, and `str#`.
//! - Text (`0x82`) and binary (`0x81`) `strL` GSO sections, `sortlist`, value labels, and formats.
//! - Spoofed-header OOM safety: every `<map>` offset and `n_obs * row_width` byte span is proven
//!   against the real file length BEFORE reserving column buffers.
//! - Atomic `write_dta_checked` (`O_CREAT | O_EXCL` sibling temp file + `rename` / `hard_link` for
//!   atomic `r(602)`), zero global Rayon pool escape (`parallel::try_run_in_pool`), and `wasm32`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use dta::stata::dta::byte_order::ByteOrder;

use crate::dataset::dta_io::{
    DtaSelector, DtaSubset, decode_cp1252, decode_label_lenient,
    encode_v118_characteristics_body_raw, encode_v118_value_labels_body_raw,
};
use crate::dataset::dta_text::{nul_clipped, push_texts, put_texts};
use crate::dataset::types::{
    ColumnData, DOUBLE_MISSING_BASE_BITS, DOUBLE_MISSING_MAX_BITS, FIXED_STR_INLINE_MAX_WIDTH,
    FLOAT_MISSING_BASE_BITS, FLOAT_MISSING_MAX_BITS, FLOAT_MISSING_STEP_BITS, FixedStrColumn,
    MAX_FIXED_STR_WIDTH, MAX_STATA_BYTE, MAX_STATA_INT, MAX_STATA_LONG, MIN_STATA_BYTE,
    MIN_STATA_INT, MIN_STATA_LONG, PackedByte, PackedCol, PackedDouble, PackedFloat, PackedInt,
    PackedLong, PackedNum, StataStorageType, StrLValue,
};
use crate::dataset::{FxBuildHasher, StataDataset, StataVariable};
use crate::session::kept_files::KeptRead;
use crate::session::{SessionError, StataMissing};

pub(super) mod records;
use records::{Description, FileText, Records};

/// Target sliding chunk buffer size (4 MiB) for streaming `<data>` reads: fits comfortably in
/// L3 cache across worker threads while preventing full-file double-buffering on large `.dta` files.
const READ_CHUNK_TARGET_BYTES: usize = 4 * 1024 * 1024;
/// Observations decoded together: few enough that they stay in the cache while one variable after
/// the other is picked out of them.
const READ_TILE_ROWS: usize = 256;
/// Adjacent `byte` variables decoded together.
const BYTE_BLOCK: usize = 16;
/// Whether numbers are decoded tile by tile. The browser version is compiled for size, which makes
/// the loops over a tile slower than those over single cells.
const TILED_NUMBERS: bool = cfg!(not(target_arch = "wasm32"));
/// Target chunk buffer size (4 MiB) for streaming `<data>` writes.
const WRITE_CHUNK_TARGET_BYTES: usize = 4 * 1024 * 1024;
/// L1-friendly tile height (rows) inside each write stripe so multi-column row interleaving stays
/// hot in L1d/L2 cache instead of traversing the full stripe once per column.
const WRITE_TILE_ROWS: usize = 512;

/// The bytes of a tile: `rows` observations of `row_width` bytes each. An observation can have 64
/// MB, and the product then does not fit into the 32 bits that a browser has for it: a tile without
/// an end is one with all the rows there are.
fn tile_len(rows: usize, row_width: usize) -> usize {
    rows.saturating_mul(row_width)
}
/// Initial `<header><map>` probe window (dynamically extended if a custom `<label>` is larger).
const HEADER_PROBE_INITIAL_BYTES: usize = 4096;
/// Minimum rows in a chunk before fanning out across columns / stripes in `try_run_in_pool`.
#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_DTA_CHUNK_MIN_ROWS: usize = 4_096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum XmlRelease {
    V117,
    V118,
    V119,
}

impl XmlRelease {
    const fn varname_slot(self) -> usize {
        match self {
            Self::V117 => 33,
            Self::V118 | Self::V119 => 129,
        }
    }

    const fn format_slot(self) -> usize {
        match self {
            Self::V117 => 49,
            Self::V118 | Self::V119 => 57,
        }
    }

    const fn varlabel_slot(self) -> usize {
        match self {
            Self::V117 => 81,
            Self::V118 | Self::V119 => 321,
        }
    }

    const fn sort_entry_bytes(self) -> usize {
        match self {
            Self::V117 | Self::V118 => 2,
            Self::V119 => 4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DtaVarKind {
    Byte,
    Int,
    Long,
    Float,
    Double,
    FixedStr(u16),
    StrL,
}

impl DtaVarKind {
    pub(super) const fn byte_width(self) -> usize {
        match self {
            Self::Byte => 1,
            Self::Int => 2,
            Self::Long | Self::Float => 4,
            Self::Double | Self::StrL => 8,
            Self::FixedStr(w) => w as usize,
        }
    }

    const fn storage_type(self) -> StataStorageType {
        match self {
            Self::Byte => StataStorageType::Byte,
            Self::Int => StataStorageType::Int,
            Self::Long => StataStorageType::Long,
            Self::Float => StataStorageType::Float,
            Self::Double => StataStorageType::Double,
            Self::FixedStr(w) => StataStorageType::Str(w),
            Self::StrL => StataStorageType::StrL,
        }
    }

    fn from_code(code: u16) -> Option<Self> {
        match code {
            1..=2045 => Some(Self::FixedStr(code)),
            32768 => Some(Self::StrL),
            65526 => Some(Self::Double),
            65527 => Some(Self::Float),
            65528 => Some(Self::Long),
            65529 => Some(Self::Int),
            65530 => Some(Self::Byte),
            _ => None,
        }
    }
}

#[inline]
fn read_u16_bo(buf: &[u8], bo: ByteOrder) -> u16 {
    let arr: [u8; 2] = buf[..2].try_into().expect("2 bytes");
    match bo {
        ByteOrder::LittleEndian => u16::from_le_bytes(arr),
        ByteOrder::BigEndian => u16::from_be_bytes(arr),
    }
}

#[inline]
fn read_i16_bo(buf: &[u8], bo: ByteOrder) -> i16 {
    let arr: [u8; 2] = buf[..2].try_into().expect("2 bytes");
    match bo {
        ByteOrder::LittleEndian => i16::from_le_bytes(arr),
        ByteOrder::BigEndian => i16::from_be_bytes(arr),
    }
}

#[inline]
fn read_u32_bo(buf: &[u8], bo: ByteOrder) -> u32 {
    let arr: [u8; 4] = buf[..4].try_into().expect("4 bytes");
    match bo {
        ByteOrder::LittleEndian => u32::from_le_bytes(arr),
        ByteOrder::BigEndian => u32::from_be_bytes(arr),
    }
}

#[inline]
fn read_i32_bo(buf: &[u8], bo: ByteOrder) -> i32 {
    let arr: [u8; 4] = buf[..4].try_into().expect("4 bytes");
    match bo {
        ByteOrder::LittleEndian => i32::from_le_bytes(arr),
        ByteOrder::BigEndian => i32::from_be_bytes(arr),
    }
}

#[inline]
fn read_u64_bo(buf: &[u8], bo: ByteOrder) -> u64 {
    let arr: [u8; 8] = buf[..8].try_into().expect("8 bytes");
    match bo {
        ByteOrder::LittleEndian => u64::from_le_bytes(arr),
        ByteOrder::BigEndian => u64::from_be_bytes(arr),
    }
}

#[inline]
fn read_strl_ref(buf: &[u8], release: XmlRelease, bo: ByteOrder) -> (u32, u64) {
    match release {
        XmlRelease::V117 => (
            read_u32_bo(&buf[0..4], bo),
            u64::from(read_u32_bo(&buf[4..8], bo)),
        ),
        XmlRelease::V118 => match bo {
            ByteOrder::LittleEndian => {
                let v = u32::from(u16::from_le_bytes([buf[0], buf[1]]));
                let o = u64::from_le_bytes([buf[2], buf[3], buf[4], buf[5], buf[6], buf[7], 0, 0]);
                (v, o)
            }
            ByteOrder::BigEndian => {
                let v = u32::from(u16::from_be_bytes([buf[0], buf[1]]));
                let o = u64::from_be_bytes([0, 0, buf[2], buf[3], buf[4], buf[5], buf[6], buf[7]]);
                (v, o)
            }
        },
        XmlRelease::V119 => match bo {
            ByteOrder::LittleEndian => {
                let v = u32::from_le_bytes([buf[0], buf[1], buf[2], 0]);
                let o = u64::from_le_bytes([buf[3], buf[4], buf[5], buf[6], buf[7], 0, 0, 0]);
                (v, o)
            }
            ByteOrder::BigEndian => {
                let v = u32::from_be_bytes([0, buf[0], buf[1], buf[2]]);
                let o = u64::from_be_bytes([0, 0, 0, buf[3], buf[4], buf[5], buf[6], buf[7]]);
                (v, o)
            }
        },
    }
}

fn dta_read_err(path: &Path, msg: impl std::fmt::Display) -> SessionError {
    SessionError::IoError {
        message: format!("{}: {msg}", path.display()),
        rc: 610,
    }
}

fn dta_write_err(path: &Path, msg: impl std::fmt::Display) -> SessionError {
    SessionError::IoError {
        message: format!("{}: {msg}", path.display()),
        rc: 603,
    }
}

/// Decode one Stata 117+ IEEE-754 `float` word into a canonical [`PackedFloat`], or return
/// `Ok(None)` when the finite value lies below `MIN_STATA_FLOAT` (triggering lossless promotion to
/// `double`). Matches Stata 19.5 and `dta 0.6` on all 27 missing codes, `+Inf`/`-Inf`/`NaN` -> `.`.
#[inline]
pub(super) fn decode_stata_f32_bits(bits: u32) -> Option<(PackedFloat, bool)> {
    let abs_bits = bits & 0x7FFF_FFFF;
    if abs_bits < FLOAT_MISSING_BASE_BITS {
        let clean = if bits == 0x8000_0000 { 0 } else { bits };
        return Some((PackedFloat::finite(f32::from_bits(clean)), false));
    }
    if (FLOAT_MISSING_BASE_BITS..0x7F80_0000).contains(&bits) {
        let idx = ((bits - FLOAT_MISSING_BASE_BITS) / FLOAT_MISSING_STEP_BITS) as usize;
        let tag = if idx < StataMissing::ALL.len() {
            StataMissing::ALL[idx]
        } else {
            StataMissing::Dot
        };
        return Some((PackedFloat::missing(tag), true));
    }
    if abs_bits >= 0x7F80_0000 {
        // `+Inf`, `-Inf`, and `NaN` all decode as system missing `.` in Stata 19.5.
        return Some((PackedFloat::MISSING_DOT, true));
    }
    // Finite negative float below `MIN_STATA_FLOAT`: promote losslessly to `double`.
    None
}

/// Decode one Stata 117+ IEEE-754 `double` word into a canonical [`PackedDouble`].
/// Matches Stata 19.5 and `dta 0.6` on all 27 missing codes, `+Inf`/`-Inf`/`NaN` -> `.`,
/// and rejects finite doubles below `MIN_STATA_DOUBLE` (matching `dta_io::push_dta_value`).
#[inline]
pub(super) fn decode_stata_f64_bits(bits: u64) -> Result<(PackedDouble, bool), &'static str> {
    let abs_bits = bits & 0x7FFF_FFFF_FFFF_FFFF;
    if abs_bits < DOUBLE_MISSING_BASE_BITS {
        let clean = if bits == 0x8000_0000_0000_0000 {
            0
        } else {
            bits
        };
        return Ok((PackedDouble::finite(f64::from_bits(clean)), false));
    }
    if (DOUBLE_MISSING_BASE_BITS..0x7FF0_0000_0000_0000).contains(&bits) {
        let idx = ((bits - DOUBLE_MISSING_BASE_BITS) >> 40) as usize;
        let tag = if idx < StataMissing::ALL.len() {
            StataMissing::ALL[idx]
        } else {
            StataMissing::Dot
        };
        return Ok((PackedDouble::missing(tag), true));
    }
    if abs_bits >= 0x7FF0_0000_0000_0000 {
        return Ok((PackedDouble::MISSING_DOT, true));
    }
    Err("double value below Stata minimum")
}

/// The cells of one variable in whole observations: `offset` bytes into each `row_width` bytes.
#[derive(Clone, Copy)]
struct Cells<'a> {
    rows: &'a [u8],
    row_width: usize,
    offset: usize,
}

/// Append `cells` to a column. `is_finite` tells cells with a finite value from the rest, which in
/// nearly every file are missing. If the column cannot hold one of the rest as it is, leave the
/// column alone and return `false`.
#[inline(always)]
fn push_numbers<const W: usize, P: PackedNum>(
    data: &mut Vec<P>,
    has_missing: &mut bool,
    cells: Cells<'_>,
    decode: impl Fn([u8; W]) -> P,
    is_finite: impl Fn(P) -> bool,
) -> bool {
    let Cells {
        rows,
        row_width,
        offset,
    } = cells;
    let start = data.len();
    if row_width == W {
        data.extend(rows.as_chunks::<W>().0.iter().map(|cell| decode(*cell)));
    } else {
        data.extend(rows.chunks_exact(row_width).map(|row| {
            let cell = row[offset..].first_chunk::<W>();
            decode(*cell.expect("the cell lies inside the row"))
        }));
    }
    let tile = &data[start..];
    // Neither loop ends early or branches, so that the compiler can use vector instructions.
    if tile.iter().fold(true, |all, &cell| all & is_finite(cell)) {
        return true;
    }
    let is_held = |cell: P| is_finite(cell) | cell.missing_tag().is_some();
    let all_held = tile.iter().fold(true, |all, &cell| all & is_held(cell));
    if all_held {
        *has_missing = true;
    } else {
        data.truncate(start);
    }
    all_held
}

/// Turn `BYTE_BLOCK` adjacent `byte` variables, `offset` bytes into each row, into one run of
/// `READ_TILE_ROWS` bytes each. The number of rows is a multiple of `BYTE_BLOCK`.
fn transpose_bytes(
    rows: &[u8],
    row_width: usize,
    offset: usize,
    out: &mut [u8; BYTE_BLOCK * READ_TILE_ROWS],
) {
    const HALF: usize = BYTE_BLOCK / 2;
    let mut rows = rows.chunks_exact(row_width);
    for at in (0..rows.len()).step_by(BYTE_BLOCK) {
        let mut block = [[0u8; BYTE_BLOCK]; BYTE_BLOCK];
        for (line, row) in block.iter_mut().zip(&mut rows) {
            line.copy_from_slice(&row[offset..offset + BYTE_BLOCK]);
        }
        // Interleaving the lines of the upper half with those of the lower half, four times,
        // swaps rows and columns; the compiler has a vector instruction for it.
        for _ in 0..BYTE_BLOCK.ilog2() {
            let mut next = [[0u8; BYTE_BLOCK]; BYTE_BLOCK];
            for i in 0..HALF {
                for j in 0..HALF {
                    next[2 * i][2 * j] = block[i][j];
                    next[2 * i][2 * j + 1] = block[i + HALF][j];
                    next[2 * i + 1][2 * j] = block[i][j + HALF];
                    next[2 * i + 1][2 * j + 1] = block[i + HALF][j + HALF];
                }
            }
            block = next;
        }
        for (run, line) in out
            .as_chunks_mut::<READ_TILE_ROWS>()
            .0
            .iter_mut()
            .zip(&block)
        {
            run[at..at + BYTE_BLOCK].copy_from_slice(line);
        }
    }
}

/// Column decoding accumulator pre-allocated to exact `n_obs` after validating file bounds.
enum StreamColBuffer {
    Byte {
        data: Vec<PackedByte>,
        has_missing: bool,
    },
    BytePromotedToInt {
        data: Vec<PackedInt>,
        has_missing: bool,
    },
    Int {
        data: Vec<PackedInt>,
        has_missing: bool,
    },
    IntPromotedToLong {
        data: Vec<PackedLong>,
        has_missing: bool,
    },
    Long {
        data: Vec<PackedLong>,
        has_missing: bool,
    },
    LongPromotedToDouble {
        data: Vec<PackedDouble>,
        has_missing: bool,
    },
    Float {
        data: Vec<PackedFloat>,
        has_missing: bool,
    },
    FloatPromotedToDouble {
        data: Vec<PackedDouble>,
        has_missing: bool,
    },
    Double {
        data: Vec<PackedDouble>,
        has_missing: bool,
    },
    /// Inline fixed-width string (`width <= 32`): pre-allocated final storage. In V117 only as
    /// long as every string is valid UTF-8.
    StrInline {
        width: u16,
        bytes: Vec<u8>,
        lens: Vec<u8>,
    },
    /// Wide fixed-width string (`width > 32`): streaming arena storage. In V117 only as long as
    /// every string is valid UTF-8.
    StrArena { col: FixedStrColumn },
    /// V117 fixed-width string (Windows-1252 -> UTF-8 transcoding with auto-widening).
    StrV117 {
        width: u16,
        bytes: Vec<u8>,
        lens: Vec<usize>,
        max_len: usize,
    },
    /// `strL` `(v, o)` references resolved against `<strls>` after `<data>`.
    StrL(Vec<(u32, u64)>),
}

impl StreamColBuffer {
    /// Reserve exact final capacity without eagerly faulting/zero-filling pages on one thread;
    /// pages are touched once in parallel as `<data>` chunks decode.
    fn preallocate(kind: DtaVarKind, n_obs: usize) -> Self {
        match kind {
            DtaVarKind::Byte => Self::Byte {
                data: Vec::with_capacity(n_obs),
                has_missing: false,
            },
            DtaVarKind::Int => Self::Int {
                data: Vec::with_capacity(n_obs),
                has_missing: false,
            },
            DtaVarKind::Long => Self::Long {
                data: Vec::with_capacity(n_obs),
                has_missing: false,
            },
            DtaVarKind::Float => Self::Float {
                data: Vec::with_capacity(n_obs),
                has_missing: false,
            },
            DtaVarKind::Double => Self::Double {
                data: Vec::with_capacity(n_obs),
                has_missing: false,
            },
            DtaVarKind::FixedStr(width) => {
                if width <= FIXED_STR_INLINE_MAX_WIDTH {
                    let w = width.max(1);
                    Self::StrInline {
                        width: w,
                        bytes: Vec::with_capacity(n_obs.saturating_mul(usize::from(w))),
                        lens: Vec::with_capacity(n_obs),
                    }
                } else {
                    Self::StrArena {
                        col: FixedStrColumn::with_capacity(width, n_obs),
                    }
                }
            }
            DtaVarKind::StrL => Self::StrL(Vec::with_capacity(n_obs)),
        }
    }

    fn texts_that_may_widen(width: u16, texts: &FixedStrColumn) -> Self {
        let mut bytes = Vec::new();
        let mut lens = Vec::with_capacity(texts.len());
        for text in texts.iter() {
            bytes.extend_from_slice(text);
            lens.push(text.len());
        }
        Self::StrV117 {
            width,
            bytes,
            max_len: lens.iter().copied().max().unwrap_or(0),
            lens,
        }
    }

    /// Make room for `extra` more observations when their final number is unknown: at least
    /// double the column, but never beyond the `max` it can come to.
    fn grow(&mut self, extra: usize, max: usize) {
        fn grow<T>(cells: &mut Vec<T>, extra: usize, max: usize) {
            if cells.capacity() - cells.len() < extra {
                cells.reserve_exact(cells.len().max(extra).min(max - cells.len()));
            }
        }
        match self {
            Self::Byte { data, .. } => grow(data, extra, max),
            Self::BytePromotedToInt { data, .. } | Self::Int { data, .. } => grow(data, extra, max),
            Self::IntPromotedToLong { data, .. } | Self::Long { data, .. } => {
                grow(data, extra, max);
            }
            Self::Float { data, .. } => grow(data, extra, max),
            Self::LongPromotedToDouble { data, .. }
            | Self::FloatPromotedToDouble { data, .. }
            | Self::Double { data, .. } => grow(data, extra, max),
            Self::StrInline { width, bytes, lens } => {
                let width = usize::from(*width);
                grow(bytes, extra * width, max.saturating_mul(width));
                grow(lens, extra, max);
            }
            Self::StrL(refs) => grow(refs, extra, max),
            // Their size depends on the text.
            Self::StrArena { .. } | Self::StrV117 { .. } => {}
        }
    }

    /// Append a tile of cells if the column can hold them all as they are, which is nearly always
    /// so. Otherwise leave the column alone and return `false`: `decode_chunk` takes every tile.
    fn push_tile(&mut self, cells: Cells<'_>, release: XmlRelease, bo: ByteOrder) -> bool {
        if !TILED_NUMBERS && !matches!(self, Self::StrInline { .. }) {
            return false;
        }
        match bo {
            ByteOrder::LittleEndian => self.push_tile_in::<true>(cells, release),
            ByteOrder::BigEndian => self.push_tile_in::<false>(cells, release),
        }
    }

    fn push_tile_in<const LITTLE_ENDIAN: bool>(
        &mut self,
        cells: Cells<'_>,
        release: XmlRelease,
    ) -> bool {
        let bo = if LITTLE_ENDIAN {
            ByteOrder::LittleEndian
        } else {
            ByteOrder::BigEndian
        };
        match self {
            Self::Byte { data, has_missing } => push_numbers(
                data,
                has_missing,
                cells,
                |cell: [u8; 1]| PackedByte::from_raw(cell[0] as i8),
                |cell| (MIN_STATA_BYTE..=MAX_STATA_BYTE).contains(&cell.raw()),
            ),
            Self::Int { data, has_missing } => push_numbers(
                data,
                has_missing,
                cells,
                |cell: [u8; 2]| PackedInt::from_raw(read_i16_bo(&cell, bo)),
                |cell| (MIN_STATA_INT..=MAX_STATA_INT).contains(&cell.raw()),
            ),
            Self::Long { data, has_missing } => push_numbers(
                data,
                has_missing,
                cells,
                |cell: [u8; 4]| PackedLong::from_raw(read_i32_bo(&cell, bo)),
                |cell| (MIN_STATA_LONG..=MAX_STATA_LONG).contains(&cell.raw()),
            ),
            Self::Float { data, has_missing } => push_numbers(
                data,
                has_missing,
                cells,
                |cell: [u8; 4]| {
                    let bits = read_u32_bo(&cell, bo);
                    let bits = if bits == 0x8000_0000 { 0 } else { bits };
                    PackedFloat::from_raw(f32::from_bits(bits))
                },
                |cell| cell.to_bits() & 0x7FFF_FFFF < FLOAT_MISSING_BASE_BITS,
            ),
            Self::Double { data, has_missing } => push_numbers(
                data,
                has_missing,
                cells,
                |cell: [u8; 8]| {
                    let bits = read_u64_bo(&cell, bo);
                    let bits = if bits == 0x8000_0000_0000_0000 {
                        0
                    } else {
                        bits
                    };
                    PackedDouble::from_raw(f64::from_bits(bits))
                },
                // The upper half decides, since the lower half of the smallest missing value is 0.
                |cell| {
                    (cell.to_bits() >> 32) as u32 & 0x7FFF_FFFF
                        < (DOUBLE_MISSING_BASE_BITS >> 32) as u32
                },
            ),
            Self::StrInline {
                width: w,
                bytes,
                lens,
            } => {
                let width = usize::from(*w);
                let start = lens.len();
                push_texts(
                    cells.rows,
                    cells.row_width,
                    cells.offset,
                    width,
                    bytes,
                    lens,
                );
                let tile = &bytes[start * width..];
                let is_utf8 = |slot: &[u8]| std::str::from_utf8(nul_clipped(slot)).is_ok();
                if release != XmlRelease::V117
                    || tile.is_ascii()
                    || tile.chunks_exact(width).all(is_utf8)
                {
                    return true;
                }
                // Windows-1252 text, which may need more bytes than the column has.
                lens.truncate(start);
                let mut text = Vec::with_capacity(bytes.capacity());
                for (slot, &len) in bytes.chunks_exact(width).zip(lens.iter()) {
                    text.extend_from_slice(&slot[..usize::from(len)]);
                }
                *self = Self::StrV117 {
                    width: *w,
                    bytes: text,
                    max_len: lens.iter().copied().max().map_or(0, usize::from),
                    lens: lens.iter().copied().map(usize::from).collect(),
                };
                false
            }
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_chunk(
        &mut self,
        chunk: &[u8],
        n_obs: usize,
        take: usize,
        row_width: usize,
        col_off: usize,
        kind: DtaVarKind,
        release: XmlRelease,
        bo: ByteOrder,
    ) -> Result<(), String> {
        let mut cursor = col_off;
        match self {
            Self::Byte { data, has_missing } => {
                for r in 0..take {
                    let raw = chunk[cursor] as i8;
                    cursor += row_width;
                    if raw >= MIN_STATA_BYTE {
                        if raw > 100 {
                            *has_missing = true;
                        }
                        data.push(PackedByte::from_raw(raw));
                    } else {
                        // Promote `-128` losslessly to `int` (preserving all prior rows).
                        let mut promoted = Vec::with_capacity(n_obs);
                        for &cell in data.iter() {
                            promoted.push(match cell.missing_tag() {
                                Some(tag) => PackedInt::missing(tag),
                                None => PackedInt::finite(i16::from(cell.raw())),
                            });
                        }
                        promoted.push(PackedInt::finite(i16::from(raw)));
                        let mut hm = *has_missing;
                        for _ in (r + 1)..take {
                            let b2 = chunk[cursor] as i8;
                            cursor += row_width;
                            if b2 > 100 {
                                hm = true;
                                promoted.push(PackedInt::missing(
                                    StataMissing::ALL[(b2 - 101) as usize],
                                ));
                            } else {
                                promoted.push(PackedInt::finite(i16::from(b2)));
                            }
                        }
                        *self = Self::BytePromotedToInt {
                            data: promoted,
                            has_missing: hm,
                        };
                        return Ok(());
                    }
                }
            }
            Self::BytePromotedToInt { data, has_missing } => {
                for _ in 0..take {
                    let raw = chunk[cursor] as i8;
                    cursor += row_width;
                    if raw > 100 {
                        *has_missing = true;
                        data.push(PackedInt::missing(StataMissing::ALL[(raw - 101) as usize]));
                    } else {
                        data.push(PackedInt::finite(i16::from(raw)));
                    }
                }
            }
            Self::Int { data, has_missing } => {
                for r in 0..take {
                    let raw = read_i16_bo(&chunk[cursor..cursor + 2], bo);
                    cursor += row_width;
                    if raw >= MIN_STATA_INT {
                        if raw > 32740 {
                            *has_missing = true;
                        }
                        data.push(PackedInt::from_raw(raw));
                    } else {
                        let mut promoted = Vec::with_capacity(n_obs);
                        for &cell in data.iter() {
                            promoted.push(match cell.missing_tag() {
                                Some(tag) => PackedLong::missing(tag),
                                None => PackedLong::finite(i32::from(cell.raw())),
                            });
                        }
                        promoted.push(PackedLong::finite(i32::from(raw)));
                        let mut hm = *has_missing;
                        for _ in (r + 1)..take {
                            let v2 = read_i16_bo(&chunk[cursor..cursor + 2], bo);
                            cursor += row_width;
                            if v2 > 32740 {
                                hm = true;
                                promoted.push(PackedLong::missing(
                                    StataMissing::ALL[(v2 - 32741) as usize],
                                ));
                            } else {
                                promoted.push(PackedLong::finite(i32::from(v2)));
                            }
                        }
                        *self = Self::IntPromotedToLong {
                            data: promoted,
                            has_missing: hm,
                        };
                        return Ok(());
                    }
                }
            }
            Self::IntPromotedToLong { data, has_missing } => {
                for _ in 0..take {
                    let raw = read_i16_bo(&chunk[cursor..cursor + 2], bo);
                    cursor += row_width;
                    if raw > 32740 {
                        *has_missing = true;
                        data.push(PackedLong::missing(
                            StataMissing::ALL[(raw - 32741) as usize],
                        ));
                    } else {
                        data.push(PackedLong::finite(i32::from(raw)));
                    }
                }
            }
            Self::Long { data, has_missing } => {
                for r in 0..take {
                    let raw = read_i32_bo(&chunk[cursor..cursor + 4], bo);
                    cursor += row_width;
                    if raw >= MIN_STATA_LONG {
                        if raw > 2_147_483_620 {
                            *has_missing = true;
                        }
                        data.push(PackedLong::from_raw(raw));
                    } else {
                        let mut promoted = Vec::with_capacity(n_obs);
                        for &cell in data.iter() {
                            promoted.push(match cell.missing_tag() {
                                Some(tag) => PackedDouble::missing(tag),
                                None => PackedDouble::finite(f64::from(cell.raw())),
                            });
                        }
                        promoted.push(PackedDouble::finite(f64::from(raw)));
                        let mut hm = *has_missing;
                        for _ in (r + 1)..take {
                            let v2 = read_i32_bo(&chunk[cursor..cursor + 4], bo);
                            cursor += row_width;
                            if v2 > 2_147_483_620 {
                                hm = true;
                                promoted.push(PackedDouble::missing(
                                    StataMissing::ALL[(v2 - 2_147_483_621) as usize],
                                ));
                            } else {
                                promoted.push(PackedDouble::finite(f64::from(v2)));
                            }
                        }
                        *self = Self::LongPromotedToDouble {
                            data: promoted,
                            has_missing: hm,
                        };
                        return Ok(());
                    }
                }
            }
            Self::LongPromotedToDouble { data, has_missing } => {
                for _ in 0..take {
                    let raw = read_i32_bo(&chunk[cursor..cursor + 4], bo);
                    cursor += row_width;
                    if raw > 2_147_483_620 {
                        *has_missing = true;
                        data.push(PackedDouble::missing(
                            StataMissing::ALL[(raw - 2_147_483_621) as usize],
                        ));
                    } else {
                        data.push(PackedDouble::finite(f64::from(raw)));
                    }
                }
            }
            Self::Float { data, has_missing } => {
                for r in 0..take {
                    let bits = read_u32_bo(&chunk[cursor..cursor + 4], bo);
                    cursor += row_width;
                    match decode_stata_f32_bits(bits) {
                        Some((cell, is_miss)) => {
                            if is_miss {
                                *has_missing = true;
                            }
                            data.push(cell);
                        }
                        None => {
                            let mut promoted = Vec::with_capacity(n_obs);
                            for &cell in data.iter() {
                                promoted.push(match cell.missing_tag() {
                                    Some(tag) => PackedDouble::missing(tag),
                                    None => PackedDouble::finite(f64::from(cell.raw())),
                                });
                            }
                            promoted.push(PackedDouble::finite(f64::from(f32::from_bits(bits))));
                            let mut hm = *has_missing;
                            for _ in (r + 1)..take {
                                let b2 = read_u32_bo(&chunk[cursor..cursor + 4], bo);
                                cursor += row_width;
                                match decode_stata_f32_bits(b2) {
                                    Some((c2, is_m)) => {
                                        if is_m {
                                            hm = true;
                                        }
                                        promoted.push(match c2.missing_tag() {
                                            Some(tag) => PackedDouble::missing(tag),
                                            None => PackedDouble::finite(f64::from(c2.raw())),
                                        });
                                    }
                                    None => {
                                        promoted.push(PackedDouble::finite(f64::from(
                                            f32::from_bits(b2),
                                        )));
                                    }
                                }
                            }
                            *self = Self::FloatPromotedToDouble {
                                data: promoted,
                                has_missing: hm,
                            };
                            return Ok(());
                        }
                    }
                }
            }
            Self::FloatPromotedToDouble { data, has_missing } => {
                for _ in 0..take {
                    let bits = read_u32_bo(&chunk[cursor..cursor + 4], bo);
                    cursor += row_width;
                    match decode_stata_f32_bits(bits) {
                        Some((cell, is_miss)) => {
                            if is_miss {
                                *has_missing = true;
                            }
                            data.push(match cell.missing_tag() {
                                Some(tag) => PackedDouble::missing(tag),
                                None => PackedDouble::finite(f64::from(cell.raw())),
                            });
                        }
                        None => {
                            data.push(PackedDouble::finite(f64::from(f32::from_bits(bits))));
                        }
                    }
                }
            }
            Self::Double { data, has_missing } => {
                let mut hm = *has_missing;
                let mut err: Option<&'static str> = None;
                data.extend((0..take).map(|_| {
                    let bits = read_u64_bo(&chunk[cursor..cursor + 8], bo);
                    cursor += row_width;
                    match decode_stata_f64_bits(bits) {
                        Ok((cell, is_miss)) => {
                            if is_miss {
                                hm = true;
                            }
                            cell
                        }
                        Err(e) => {
                            if err.is_none() {
                                err = Some(e);
                            }
                            PackedDouble::MISSING_DOT
                        }
                    }
                }));
                *has_missing = hm;
                if let Some(e) = err {
                    return Err(e.to_string());
                }
            }
            Self::StrInline { .. } => unreachable!("`push_tile` takes every string"),
            Self::StrArena { col } => {
                let DtaVarKind::FixedStr(w_u16) = kind else {
                    unreachable!()
                };
                let w = usize::from(w_u16);
                for row in 0..take {
                    let raw = nul_clipped(&chunk[cursor..cursor + w]);
                    if release == XmlRelease::V117
                        && !raw.is_ascii()
                        && std::str::from_utf8(raw).is_err()
                    {
                        // Windows-1252 text, which may need more bytes than the column has.
                        let texts = Self::texts_that_may_widen(w_u16, col);
                        *self = texts;
                        let rest = &chunk[row * row_width..];
                        let left = take - row;
                        return self.decode_chunk(
                            rest, n_obs, left, row_width, col_off, kind, release, bo,
                        );
                    }
                    cursor += row_width;
                    col.push_clipped_bytes(raw);
                }
            }
            Self::StrV117 {
                bytes,
                lens,
                max_len,
                ..
            } => {
                let DtaVarKind::FixedStr(w_u16) = kind else {
                    unreachable!()
                };
                let w = usize::from(w_u16);
                for _ in 0..take {
                    let src = &chunk[cursor..cursor + w];
                    cursor += row_width;
                    let raw = nul_clipped(src);
                    if raw.is_ascii() || std::str::from_utf8(raw).is_ok() {
                        // Black-box Stata 19.5: Stata 14+ `saveold, version(13)` writes exact
                        // UTF-8 bytes into V117; preserve valid UTF-8 verbatim and widen only
                        // invalid-UTF-8 legacy Windows-1252 bytes (e.g. raw `0xE9`).
                        bytes.extend_from_slice(raw);
                        lens.push(raw.len());
                        if raw.len() > *max_len {
                            *max_len = raw.len();
                        }
                    } else {
                        let decoded = decode_cp1252(raw);
                        let db = decoded.as_bytes();
                        bytes.extend_from_slice(db);
                        lens.push(db.len());
                        if db.len() > *max_len {
                            *max_len = db.len();
                        }
                    }
                }
            }
            Self::StrL(refs) => {
                refs.extend((0..take).map(|_| {
                    let key = read_strl_ref(&chunk[cursor..cursor + 8], release, bo);
                    cursor += row_width;
                    key
                }));
            }
        }
        Ok(())
    }

    fn into_column_data(
        self,
        var_name: &str,
        strls: &mut LongTexts,
        path: &Path,
    ) -> Result<ColumnData, SessionError> {
        Ok(match self {
            Self::Byte { data, has_missing } => {
                ColumnData::Byte(PackedCol::from_vec_with_hint(data, Some(has_missing)))
            }
            Self::BytePromotedToInt { data, has_missing } | Self::Int { data, has_missing } => {
                ColumnData::Int(PackedCol::from_vec_with_hint(data, Some(has_missing)))
            }
            Self::IntPromotedToLong { data, has_missing } | Self::Long { data, has_missing } => {
                ColumnData::Long(PackedCol::from_vec_with_hint(data, Some(has_missing)))
            }
            Self::Float { data, has_missing } => {
                ColumnData::Float(PackedCol::from_vec_with_hint(data, Some(has_missing)))
            }
            Self::LongPromotedToDouble { data, has_missing }
            | Self::FloatPromotedToDouble { data, has_missing }
            | Self::Double { data, has_missing } => {
                ColumnData::Double(PackedCol::from_vec_with_hint(data, Some(has_missing)))
            }
            Self::StrInline { width, bytes, lens } => {
                ColumnData::Str(FixedStrColumn::from_fixed_raw_parts(width, bytes, lens))
            }
            Self::StrArena { col } => ColumnData::Str(col),
            Self::StrV117 {
                width,
                bytes,
                lens,
                max_len,
            } => {
                if max_len > usize::from(MAX_FIXED_STR_WIDTH) {
                    let mut out = Vec::with_capacity(lens.len());
                    let mut cursor = 0usize;
                    for len in lens {
                        let slice = &bytes[cursor..cursor + len];
                        cursor += len;
                        out.push(match std::str::from_utf8(slice) {
                            Ok(s) => StrLValue::Text(s.to_string()),
                            Err(_) => StrLValue::Binary(slice.to_vec()),
                        });
                    }
                    ColumnData::StrL(out)
                } else {
                    let effective_width = width.max(max_len as u16).max(1);
                    let mut col = FixedStrColumn::with_capacity(effective_width, lens.len());
                    let mut cursor = 0usize;
                    for len in lens {
                        let slice = &bytes[cursor..cursor + len];
                        cursor += len;
                        col.push_clipped_bytes(slice);
                    }
                    ColumnData::Str(col)
                }
            }
            Self::StrL(refs) => {
                let mut resolved = Vec::with_capacity(refs.len());
                for (row_idx, key) in refs.into_iter().enumerate() {
                    if key == (0, 0) {
                        resolved.push(StrLValue::Text(String::new()));
                    } else if let Some(value) = strls.take(key) {
                        resolved.push(value);
                    } else {
                        return Err(dta_read_err(
                            path,
                            format!(
                                "dangling strL reference ({}, {}) in variable {var_name:?} row {row_idx}",
                                key.0, key.1
                            ),
                        ));
                    }
                }
                ColumnData::StrL(resolved)
            }
        })
    }
}

/// The values of the `strL` variables of a file by their references.
#[derive(Default)]
pub(super) struct LongTexts {
    index: HashMap<(u32, u64), usize, FxBuildHasher>,
    /// Each value and how many observations have yet to get it.
    values: Vec<(StrLValue, usize)>,
}

impl LongTexts {
    fn insert(&mut self, key: (u32, u64), value: StrLValue) {
        let at = *self.index.entry(key).or_insert(self.values.len());
        if at == self.values.len() {
            self.values.push((value, 0));
        } else {
            self.values[at].0 = value;
        }
    }

    fn len(&self) -> usize {
        self.values.len()
    }

    /// Announce the reference of an observation.
    fn expect(&mut self, key: (u32, u64)) {
        if let Some(&at) = self.index.get(&key) {
            self.values[at].1 += 1;
        }
    }

    /// The value for one of the expected references. The last one gets the value itself, so that
    /// a file whose values all differ is read without copying them.
    fn take(&mut self, key: (u32, u64)) -> Option<StrLValue> {
        let (value, expected) = &mut self.values[*self.index.get(&key)?];
        *expected -= 1;
        Some(if *expected == 0 {
            std::mem::replace(value, StrLValue::Text(String::new()))
        } else {
            value.clone()
        })
    }
}

/// How an observation lies in the file.
pub(super) struct RowLayout {
    release: XmlRelease,
    bo: ByteOrder,
    row_width: usize,
    kinds: Vec<DtaVarKind>,
    offsets: Vec<usize>,
}

impl RowLayout {
    /// `None`: an observation has more bytes than can be counted.
    fn new(release: XmlRelease, bo: ByteOrder, kinds: Vec<DtaVarKind>) -> Option<Self> {
        let mut row_width = 0usize;
        let mut offsets = Vec::with_capacity(kinds.len());
        for kind in &kinds {
            offsets.push(row_width);
            row_width = row_width.checked_add(kind.byte_width())?;
        }
        Some(Self {
            release,
            bo,
            row_width,
            kinds,
            offsets,
        })
    }

    /// The same for a file of the release 113, 114 or 115, whose numbers are those of the newer
    /// ones. Texts that are not UTF-8 stay as they are up to release 114; after that they are read
    /// as in release 117.
    pub(super) fn of_binary_file(
        release: u8,
        bo: ByteOrder,
        kinds: Vec<DtaVarKind>,
    ) -> Option<Self> {
        let texts_as_in = if release == 115 {
            XmlRelease::V117
        } else {
            XmlRelease::V118
        };
        Self::new(texts_as_in, bo, kinds)
    }

    pub(super) const fn row_width(&self) -> usize {
        self.row_width
    }

    pub(super) fn kinds(&self) -> &[DtaVarKind] {
        &self.kinds
    }

    /// Append the observations of `chunk` to `cols`, the columns of the variables `vars`; `n_obs`
    /// is what to reserve for a column that needs a wider type. The error is that of the first
    /// column that has one, with its position in `vars`.
    fn decode(
        &self,
        cols: &mut [StreamColBuffer],
        vars: &[usize],
        chunk: &[u8],
        n_obs: usize,
    ) -> Result<(), (usize, String)> {
        let row_width = self.row_width;
        let mut failed: Option<(usize, String)> = None;
        let mut runs = [0u8; BYTE_BLOCK * READ_TILE_ROWS];
        for rows in chunk.chunks(tile_len(READ_TILE_ROWS, row_width)) {
            let take = rows.len() / row_width;
            let mut i = 0;
            while i < cols.len() {
                let offset = self.offsets[vars[i]];
                if TILED_NUMBERS
                    && take.is_multiple_of(BYTE_BLOCK)
                    && let Some(block) = cols[i..].first_chunk_mut::<BYTE_BLOCK>()
                    && vars[i + BYTE_BLOCK - 1] == vars[i] + BYTE_BLOCK - 1
                    && (block.iter()).all(|col| matches!(col, StreamColBuffer::Byte { .. }))
                {
                    transpose_bytes(rows, row_width, offset, &mut runs);
                    for (k, col) in block.iter_mut().enumerate() {
                        let cells = Cells {
                            rows: &runs[k * READ_TILE_ROWS..][..take],
                            row_width: 1,
                            offset: 0,
                        };
                        if !col.push_tile(cells, self.release, self.bo) {
                            self.decode_slow(col, vars[i + k], rows, n_obs)
                                .expect("every byte has a value");
                        }
                    }
                    i += BYTE_BLOCK;
                    continue;
                }
                let cells = Cells {
                    rows,
                    row_width,
                    offset,
                };
                if !cols[i].push_tile(cells, self.release, self.bo)
                    && let Err(e) = self.decode_slow(&mut cols[i], vars[i], rows, n_obs)
                    && failed.as_ref().is_none_or(|(first, _)| i < *first)
                {
                    failed = Some((i, e));
                }
                i += 1;
            }
        }
        failed.map_or(Ok(()), Err)
    }

    fn decode_slow(
        &self,
        col: &mut StreamColBuffer,
        var: usize,
        rows: &[u8],
        n_obs: usize,
    ) -> Result<(), String> {
        col.decode_chunk(
            rows,
            n_obs,
            rows.len() / self.row_width,
            self.row_width,
            self.offsets[var],
            self.kinds[var],
            self.release,
            self.bo,
        )
    }
}

/// Stream-decode a V117/V118/V119 XML `.dta` file from any `Read + Seek` source, or only the part
/// `select` chooses. The columns that `kept` still has are not decoded; everything else of the file
/// is read and checked all the same.
pub(crate) fn read_dta_v117_plus<R: Read + Seek>(
    mut reader: R,
    file_len: u64,
    path: &Path,
    threads: usize,
    mut select: Option<&mut dyn DtaSelector>,
    mut kept: Option<&mut KeptRead>,
) -> Result<StataDataset, SessionError> {
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|e| dta_read_err(path, format!("seek failed: {e}")))?;

    let probe_len = usize::try_from(file_len.min(HEADER_PROBE_INITIAL_BYTES as u64))
        .unwrap_or(HEADER_PROBE_INITIAL_BYTES);
    let mut head_buf = vec![0u8; probe_len];
    reader
        .read_exact(&mut head_buf)
        .map_err(|e| dta_read_err(path, format!("failed reading header: {e}")))?;

    if !head_buf.starts_with(b"<stata_dta><header>") {
        return Err(dta_read_err(path, "missing <stata_dta><header> preamble"));
    }

    // Parse `<header>` sequentially so user dataset labels containing `</header>` can never spoof
    // tag boundaries. Dynamically extend `head_buf` if a custom `<label>` pushes past 4 KiB.
    let ensure_head_bytes =
        |r: &mut R, buf: &mut Vec<u8>, needed: usize| -> Result<(), SessionError> {
            if needed <= buf.len() {
                return Ok(());
            }
            let target = (needed + 512).min(usize::try_from(file_len).unwrap_or(usize::MAX));
            if target < needed {
                return Err(dta_read_err(path, "truncated <header>/<map>"));
            }
            let old_len = buf.len();
            buf.resize(target, 0);
            r.read_exact(&mut buf[old_len..target])
                .map_err(|e| dta_read_err(path, format!("failed reading extended header: {e}")))?;
            Ok(())
        };
    let mut pos = b"<stata_dta><header>".len();
    let consume_tag = |buf: &[u8], p: &mut usize, tag: &[u8]| -> Result<(), SessionError> {
        if buf.get(*p..*p + tag.len()) != Some(tag) {
            return Err(dta_read_err(
                path,
                format!("expected {}", String::from_utf8_lossy(tag)),
            ));
        }
        *p += tag.len();
        Ok(())
    };

    consume_tag(&head_buf, &mut pos, b"<release>")?;
    let rel_bytes = head_buf
        .get(pos..pos + 3)
        .ok_or_else(|| dta_read_err(path, "truncated <release>"))?;
    let release = match rel_bytes {
        b"117" => XmlRelease::V117,
        b"118" => XmlRelease::V118,
        b"119" => XmlRelease::V119,
        other => {
            return Err(dta_read_err(
                path,
                format!(
                    "unsupported XML DTA release {:?}",
                    String::from_utf8_lossy(other)
                ),
            ));
        }
    };
    pos += 3;
    consume_tag(&head_buf, &mut pos, b"</release>")?;

    consume_tag(&head_buf, &mut pos, b"<byteorder>")?;
    let bo_bytes = head_buf
        .get(pos..pos + 3)
        .ok_or_else(|| dta_read_err(path, "truncated <byteorder>"))?;
    let bo = match bo_bytes {
        b"LSF" => ByteOrder::LittleEndian,
        b"MSF" => ByteOrder::BigEndian,
        other => {
            return Err(dta_read_err(
                path,
                format!("invalid <byteorder> {:?}", String::from_utf8_lossy(other)),
            ));
        }
    };
    pos += 3;
    consume_tag(&head_buf, &mut pos, b"</byteorder>")?;

    consume_tag(&head_buf, &mut pos, b"<K>")?;
    let n_vars: usize = match release {
        XmlRelease::V117 | XmlRelease::V118 => {
            if pos + 2 > head_buf.len() {
                return Err(dta_read_err(path, "truncated <K>"));
            }
            let k = usize::from(read_u16_bo(&head_buf[pos..pos + 2], bo));
            pos += 2;
            k
        }
        XmlRelease::V119 => {
            if pos + 4 > head_buf.len() {
                return Err(dta_read_err(path, "truncated <K>"));
            }
            let k = usize::try_from(read_u32_bo(&head_buf[pos..pos + 4], bo))
                .map_err(|_| dta_read_err(path, "variable count K overflows usize"))?;
            pos += 4;
            k
        }
    };
    consume_tag(&head_buf, &mut pos, b"</K>")?;

    consume_tag(&head_buf, &mut pos, b"<N>")?;
    let n_obs_u64: u64 = match release {
        XmlRelease::V117 => {
            if pos + 4 > head_buf.len() {
                return Err(dta_read_err(path, "truncated <N>"));
            }
            let n = u64::from(read_u32_bo(&head_buf[pos..pos + 4], bo));
            pos += 4;
            n
        }
        XmlRelease::V118 | XmlRelease::V119 => {
            if pos + 8 > head_buf.len() {
                return Err(dta_read_err(path, "truncated <N>"));
            }
            let n = read_u64_bo(&head_buf[pos..pos + 8], bo);
            pos += 8;
            n
        }
    };
    consume_tag(&head_buf, &mut pos, b"</N>")?;

    consume_tag(&head_buf, &mut pos, b"<label>")?;
    ensure_head_bytes(&mut reader, &mut head_buf, pos + 2)?;
    let label_len: usize = match release {
        XmlRelease::V117 => {
            if pos + 1 > head_buf.len() {
                return Err(dta_read_err(path, "truncated <label> length"));
            }
            let l = usize::from(head_buf[pos]);
            pos += 1;
            l
        }
        XmlRelease::V118 | XmlRelease::V119 => {
            if pos + 2 > head_buf.len() {
                return Err(dta_read_err(path, "truncated <label> length"));
            }
            let l = usize::from(read_u16_bo(&head_buf[pos..pos + 2], bo));
            pos += 2;
            l
        }
    };
    ensure_head_bytes(
        &mut reader,
        &mut head_buf,
        pos + label_len + b"</label><timestamp>".len() + 1,
    )?;
    let raw_ds_label = nul_clipped(&head_buf[pos..pos + label_len]).to_vec();
    pos += label_len;
    consume_tag(&head_buf, &mut pos, b"</label>")?;

    consume_tag(&head_buf, &mut pos, b"<timestamp>")?;
    if pos + 1 > head_buf.len() {
        return Err(dta_read_err(path, "truncated <timestamp> length"));
    }
    let ts_len = usize::from(head_buf[pos]);
    pos += 1;
    ensure_head_bytes(
        &mut reader,
        &mut head_buf,
        pos + ts_len + b"</timestamp></header><map>".len() + 14 * 8 + b"</map>".len(),
    )?;
    pos += ts_len;
    consume_tag(&head_buf, &mut pos, b"</timestamp>")?;
    consume_tag(&head_buf, &mut pos, b"</header>")?;

    // Parse `<map>` (14 × u64 offsets).
    let map_tag_pos = pos as u64;
    consume_tag(&head_buf, &mut pos, b"<map>")?;
    if pos + 14 * 8 > head_buf.len() {
        return Err(dta_read_err(path, "truncated <map> table"));
    }
    let mut slots = [0u64; 14];
    for (i, slot) in slots.iter_mut().enumerate() {
        *slot = read_u64_bo(&head_buf[pos + i * 8..pos + (i + 1) * 8], bo);
    }
    pos += 14 * 8;
    consume_tag(&head_buf, &mut pos, b"</map>")?;
    if let Some(select) = select.as_deref_mut() {
        select.head_is_sound();
    }

    // Strict `<map>` structural + spoofed-header bounds verification BEFORE any large allocation.
    if slots[0] != 0 || slots[1] != map_tag_pos || slots[2] != pos as u64 {
        return Err(dta_read_err(path, "invalid <map> preamble offsets"));
    }
    // Some DTA 117 writers (early Stata 13 / third-party exporters) leave `<map>` slot 7
    // (`<variable_labels>`) as 0 even though `<variable_labels>...</variable_labels>` is present
    // immediately after `</value_label_names>` and ends at `slots[8]`. Recover slot 7 ONLY when
    // the exact byte lengths of both fixed-width sections sum to `slots[8] - slots[6]`.
    if release == XmlRelease::V117 && slots[7] == 0 {
        let vln_expected = (b"<value_label_names>".len() + b"</value_label_names>".len()) as u64
            + (n_vars as u64)
                .checked_mul(release.varname_slot() as u64)
                .ok_or_else(|| dta_read_err(path, "variable count K overflow"))?;
        let vlab_expected = (b"<variable_labels>".len() + b"</variable_labels>".len()) as u64
            + (n_vars as u64)
                .checked_mul(release.varlabel_slot() as u64)
                .ok_or_else(|| dta_read_err(path, "variable count K overflow"))?;
        if let Some(inferred) = slots[6].checked_add(vln_expected)
            && inferred.checked_add(vlab_expected) == Some(slots[8])
        {
            slots[7] = inferred;
        }
    }
    if slots[13] > file_len {
        return Err(dta_read_err(
            path,
            format!(
                "<map> EOF offset {} exceeds actual file length {file_len}",
                slots[13]
            ),
        ));
    }
    for i in 0..13 {
        if slots[i] > slots[i + 1] {
            return Err(dta_read_err(path, "non-monotonic <map> section offsets"));
        }
    }

    // Validate `<variable_types>` byte length matches header `K` before allocating `K` entries.
    let vtypes_expected = (b"<variable_types>".len() + b"</variable_types>".len()) as u64
        + (n_vars as u64)
            .checked_mul(2)
            .ok_or_else(|| dta_read_err(path, "variable count K overflow"))?;
    if slots[3] - slots[2] != vtypes_expected {
        return Err(dta_read_err(
            path,
            "<variable_types> length does not match header K",
        ));
    }

    // Read metadata sections `[slots[2] .. slots[9]]` (`<variable_types>` .. `</characteristics>`).
    let meta_len = usize::try_from(slots[9] - slots[2])
        .map_err(|_| dta_read_err(path, "metadata section size overflows usize"))?;
    reader
        .seek(SeekFrom::Start(slots[2]))
        .map_err(|e| dta_read_err(path, format!("seek to metadata failed: {e}")))?;
    let mut meta_buf = vec![0u8; meta_len];
    reader
        .read_exact(&mut meta_buf)
        .map_err(|e| dta_read_err(path, format!("failed reading metadata: {e}")))?;

    let meta_slice = |slot_idx: usize, open: &[u8], close: &[u8]| -> Result<&[u8], SessionError> {
        let start = (slots[slot_idx] - slots[2]) as usize;
        let end = (slots[slot_idx + 1] - slots[2]) as usize;
        let sec = meta_buf
            .get(start..end)
            .ok_or_else(|| dta_read_err(path, "metadata section out of range"))?;
        if !sec.starts_with(open) || !sec.ends_with(close) || sec.len() < open.len() + close.len() {
            return Err(dta_read_err(
                path,
                format!(
                    "malformed metadata section {}",
                    String::from_utf8_lossy(open)
                ),
            ));
        }
        Ok(&sec[open.len()..sec.len() - close.len()])
    };

    // 1. `<variable_types>`
    let vtypes_body = meta_slice(2, b"<variable_types>", b"</variable_types>")?;
    let mut kinds = Vec::with_capacity(n_vars);
    for j in 0..n_vars {
        let code = read_u16_bo(&vtypes_body[j * 2..j * 2 + 2], bo);
        let kind = DtaVarKind::from_code(code)
            .ok_or_else(|| dta_read_err(path, format!("unknown DTA variable type code {code}")))?;
        kinds.push(kind);
    }
    let layout = RowLayout::new(release, bo, kinds)
        .ok_or_else(|| dta_read_err(path, "row width overflow"))?;

    // SPOOFED-HEADER OOM SAFETY: prove `n_obs * row_width` fits inside `<data>...</data>` on disk!
    let n_obs = usize::try_from(n_obs_u64)
        .map_err(|_| dta_read_err(path, "observation count overflows usize"))?;
    let expected_data_bytes = (n_obs as u64)
        .checked_mul(layout.row_width as u64)
        .ok_or_else(|| dta_read_err(path, "data section byte size overflow"))?;
    let data_section_len = slots[10] - slots[9];
    let required_data_section = expected_data_bytes
        .checked_add((b"<data>".len() + b"</data>".len()) as u64)
        .ok_or_else(|| dta_read_err(path, "data section size overflow"))?;
    if data_section_len < required_data_section {
        return Err(dta_read_err(
            path,
            format!(
                "truncated <data> section: header declares {n_obs} rows ({expected_data_bytes} bytes) but section has {} payload bytes",
                data_section_len.saturating_sub(13)
            ),
        ));
    }

    // 2. `<varnames>`
    let name_slot = release.varname_slot();
    let varnames_body = meta_slice(3, b"<varnames>", b"</varnames>")?;
    if n_vars.checked_mul(name_slot) != Some(varnames_body.len()) {
        return Err(dta_read_err(path, "<varnames> length mismatch"));
    }
    let mut var_names = Vec::with_capacity(n_vars);
    for j in 0..n_vars {
        let raw = nul_clipped(&varnames_body[j * name_slot..(j + 1) * name_slot]);
        let name = if release == XmlRelease::V117 {
            std::str::from_utf8(raw)
                .map(str::to_string)
                .unwrap_or_else(|_| decode_cp1252(raw))
        } else {
            std::str::from_utf8(raw)
                .map(str::to_string)
                .unwrap_or_else(|_| decode_label_lenient(raw))
        };
        var_names.push(name);
    }

    // 3. `<sortlist>`
    let sort_body = meta_slice(4, b"<sortlist>", b"</sortlist>")?;
    let sort_w = release.sort_entry_bytes();
    let min_sort_bytes = n_vars
        .checked_add(1)
        .and_then(|v| v.checked_mul(sort_w))
        .ok_or_else(|| dta_read_err(path, "<sortlist> size overflow"))?;
    if sort_body.len() < min_sort_bytes {
        return Err(dta_read_err(path, "<sortlist> truncated"));
    }
    let mut sort_keys = Vec::new();
    for j in 0..=n_vars {
        let one_based = if sort_w == 2 {
            usize::from(read_u16_bo(&sort_body[j * 2..j * 2 + 2], bo))
        } else {
            usize::try_from(read_u32_bo(&sort_body[j * 4..j * 4 + 4], bo))
                .map_err(|_| dta_read_err(path, "sortlist index overflows usize"))?
        };
        if one_based == 0 {
            break;
        }
        let idx = one_based - 1;
        let name = var_names.get(idx).ok_or_else(|| {
            dta_read_err(
                path,
                format!("sortlist index {one_based} out of bounds for {n_vars} variables"),
            )
        })?;
        sort_keys.push(name.clone());
    }

    // 4. `<formats>`
    let fmt_slot = release.format_slot();
    let fmts_body = meta_slice(5, b"<formats>", b"</formats>")?;
    if n_vars.checked_mul(fmt_slot) != Some(fmts_body.len()) {
        return Err(dta_read_err(path, "<formats> length mismatch"));
    }
    let mut var_formats = Vec::with_capacity(n_vars);
    for j in 0..n_vars {
        let raw = nul_clipped(&fmts_body[j * fmt_slot..(j + 1) * fmt_slot]);
        let fmt = if release == XmlRelease::V117 {
            std::str::from_utf8(raw)
                .map(str::to_string)
                .unwrap_or_else(|_| decode_cp1252(raw))
        } else {
            std::str::from_utf8(raw)
                .map(str::to_string)
                .unwrap_or_else(|_| decode_label_lenient(raw))
        };
        var_formats.push(fmt);
    }

    // 5. `<value_label_names>`
    let vln_body = meta_slice(6, b"<value_label_names>", b"</value_label_names>")?;
    if n_vars.checked_mul(name_slot) != Some(vln_body.len()) {
        return Err(dta_read_err(path, "<value_label_names> length mismatch"));
    }
    let mut var_vlab_names = Vec::with_capacity(n_vars);
    for j in 0..n_vars {
        let raw = nul_clipped(&vln_body[j * name_slot..(j + 1) * name_slot]);
        let vln = if raw.is_empty() {
            None
        } else if release == XmlRelease::V117 {
            Some(
                std::str::from_utf8(raw)
                    .map(str::to_string)
                    .unwrap_or_else(|_| decode_cp1252(raw)),
            )
        } else {
            Some(
                std::str::from_utf8(raw)
                    .map(str::to_string)
                    .unwrap_or_else(|_| decode_label_lenient(raw)),
            )
        };
        var_vlab_names.push(vln);
    }

    // 6. `<variable_labels>` (preserving raw non-UTF-8 bytes natively)
    let vlab_slot = release.varlabel_slot();
    let vlabs_body = meta_slice(7, b"<variable_labels>", b"</variable_labels>")?;
    if n_vars.checked_mul(vlab_slot) != Some(vlabs_body.len()) {
        return Err(dta_read_err(path, "<variable_labels> length mismatch"));
    }
    let mut var_labels = Vec::with_capacity(n_vars);
    for j in 0..n_vars {
        let raw = nul_clipped(&vlabs_body[j * vlab_slot..(j + 1) * vlab_slot]);
        if raw.is_empty() {
            var_labels.push((None, None));
        } else if let Ok(s) = std::str::from_utf8(raw) {
            var_labels.push((Some(s.to_string()), None));
        } else if release == XmlRelease::V117 {
            var_labels.push((Some(decode_cp1252(raw)), Some(raw.to_vec())));
        } else {
            var_labels.push((Some(decode_label_lenient(raw)), Some(raw.to_vec())));
        }
    }

    // 7. `<characteristics>` (preserving raw non-UTF-8 bytes natively)
    let chars_body = meta_slice(8, b"<characteristics>", b"</characteristics>")?;
    let mut parsed_chars = Vec::new();
    {
        let mut cur = 0usize;
        while cur < chars_body.len() {
            if chars_body.get(cur..cur + 4) != Some(b"<ch>") {
                return Err(dta_read_err(path, "expected <ch> in <characteristics>"));
            }
            cur += 4;
            if cur + 4 > chars_body.len() {
                return Err(dta_read_err(path, "truncated <ch> length"));
            }
            let payload_len = usize::try_from(read_u32_bo(&chars_body[cur..cur + 4], bo))
                .map_err(|_| dta_read_err(path, "<ch> payload length overflows usize"))?;
            cur += 4;
            if payload_len < name_slot * 2
                || cur
                    .checked_add(payload_len)
                    .and_then(|v| v.checked_add(5))
                    .is_none_or(|end| end > chars_body.len())
            {
                return Err(dta_read_err(path, "truncated <ch> payload"));
            }
            let target_raw = nul_clipped(&chars_body[cur..cur + name_slot]);
            let cname_raw = nul_clipped(&chars_body[cur + name_slot..cur + name_slot * 2]);
            let val_raw = nul_clipped(&chars_body[cur + name_slot * 2..cur + payload_len]);
            cur += payload_len;
            if chars_body.get(cur..cur + 5) != Some(b"</ch>") {
                return Err(dta_read_err(path, "expected </ch> in <characteristics>"));
            }
            cur += 5;
            let (target, cname) = if release == XmlRelease::V117 {
                (
                    std::str::from_utf8(target_raw)
                        .map(str::to_string)
                        .unwrap_or_else(|_| decode_cp1252(target_raw)),
                    std::str::from_utf8(cname_raw)
                        .map(str::to_string)
                        .unwrap_or_else(|_| decode_cp1252(cname_raw)),
                )
            } else {
                (
                    decode_label_lenient(target_raw),
                    decode_label_lenient(cname_raw),
                )
            };
            if let Ok(s) = std::str::from_utf8(val_raw) {
                parsed_chars.push((target, cname, FileText::Utf8(s.to_string())));
            } else {
                parsed_chars.push((target, cname, FileText::Raw(val_raw.to_vec())));
            }
        }
    }
    drop(meta_buf);

    let records = Records {
        names: &var_names,
        layout: &layout,
        n_obs,
        start: slots[9] + b"<data>".len() as u64,
        path,
        threads,
    };
    let mut taken = records.choose(select.as_deref_mut(), kept.as_deref_mut())?;

    // 8. Stream `<data>` in fixed L3-resident chunks directly into pre-allocated column buffers.
    let buffer_bytes = if taken.decodes() {
        1024 * 1024
    } else {
        8 * 1024
    };
    let mut buf_reader = BufReader::with_capacity(buffer_bytes, reader);
    let mut tag_open = [0u8; 6];
    buf_reader
        .read_exact(&mut tag_open)
        .map_err(|e| dta_read_err(path, format!("failed reading <data> tag: {e}")))?;
    if &tag_open != b"<data>" {
        return Err(dta_read_err(path, "<map> slot 9 does not point to <data>"));
    }

    records.read(&mut taken, &mut buf_reader, select.as_deref_mut())?;

    let mut tag_close = [0u8; 7];
    buf_reader
        .read_exact(&mut tag_close)
        .map_err(|e| dta_read_err(path, format!("failed reading </data> tag: {e}")))?;
    if &tag_close != b"</data>" {
        return Err(dta_read_err(path, "missing </data> closing tag"));
    }

    // 9. Stream `<strls>` directly without buffering the whole section; validate tags even when
    // no `strL` columns are present.
    let strl_sec_len = slots[11] - slots[10];
    if strl_sec_len < (b"<strls>".len() + b"</strls>".len()) as u64 {
        return Err(dta_read_err(path, "malformed <strls> section"));
    }
    let mut strls = LongTexts::default();
    buf_reader
        .seek(SeekFrom::Start(slots[10]))
        .map_err(|e| dta_read_err(path, format!("seek to <strls> failed: {e}")))?;
    let mut strl_open = [0u8; 7];
    buf_reader
        .read_exact(&mut strl_open)
        .map_err(|e| dta_read_err(path, format!("failed reading <strls> tag: {e}")))?;
    if &strl_open != b"<strls>" {
        return Err(dta_read_err(path, "malformed <strls> opening tag"));
    }
    let strl_refs = taken.cols.iter().filter_map(|col| match col {
        StreamColBuffer::StrL(refs) => Some(refs),
        _ => None,
    });
    let has_strl = strl_refs.clone().next().is_some();
    // The values to load, sorted; `None`: all.
    let wanted: Option<Vec<(u32, u64)>> = select.is_some().then(|| {
        let refs = strl_refs.flatten().copied();
        let mut wanted: Vec<_> = refs.filter(|&key| key != (0, 0)).collect();
        wanted.sort_unstable();
        wanted.dedup();
        wanted
    });
    if has_strl {
        let mut remaining = strl_sec_len - 15;
        let o_bytes = if release == XmlRelease::V117 { 4 } else { 8 };
        let hdr_len = 3 + 4 + o_bytes + 1 + 4;
        let mut hdr = [0u8; 20];
        while remaining > 0 && wanted.as_ref().is_none_or(|w| strls.len() < w.len()) {
            if remaining < hdr_len as u64 {
                return Err(dta_read_err(path, "truncated GSO header in <strls>"));
            }
            buf_reader
                .read_exact(&mut hdr[..hdr_len])
                .map_err(|e| dta_read_err(path, format!("failed reading GSO header: {e}")))?;
            if &hdr[0..3] != b"GSO" {
                return Err(dta_read_err(path, "expected GSO marker in <strls>"));
            }
            let v = read_u32_bo(&hdr[3..7], bo);
            let o = if o_bytes == 4 {
                u64::from(read_u32_bo(&hdr[7..11], bo))
            } else {
                read_u64_bo(&hdr[7..15], bo)
            };
            let t = hdr[7 + o_bytes];
            let payload_len_u32 = read_u32_bo(&hdr[8 + o_bytes..12 + o_bytes], bo);
            remaining -= hdr_len as u64;
            if u64::from(payload_len_u32) > remaining {
                return Err(dta_read_err(path, "truncated GSO payload in <strls>"));
            }
            if (wanted.as_ref()).is_some_and(|w| w.binary_search(&(v, o)).is_err()) {
                buf_reader
                    .seek_relative(i64::from(payload_len_u32))
                    .map_err(|e| dta_read_err(path, format!("seek in <strls> failed: {e}")))?;
                remaining -= u64::from(payload_len_u32);
                continue;
            }
            let payload_len = usize::try_from(payload_len_u32)
                .map_err(|_| dta_read_err(path, "GSO payload length overflows usize"))?;
            let mut payload = vec![0u8; payload_len];
            buf_reader
                .read_exact(&mut payload)
                .map_err(|e| dta_read_err(path, format!("failed reading GSO payload: {e}")))?;
            remaining -= u64::from(payload_len_u32);
            let val = match t {
                0x81 => StrLValue::Binary(payload),
                0x82 => {
                    if let Some(nul_pos) = payload.iter().position(|&b| b == 0) {
                        payload.truncate(nul_pos);
                    }
                    if release == XmlRelease::V117 {
                        match String::from_utf8(payload) {
                            Ok(valid) => StrLValue::Text(valid),
                            Err(err) => StrLValue::Text(decode_cp1252(&err.into_bytes())),
                        }
                    } else {
                        // Black-box Stata 19.5: V118/V119 text GSO (`0x82`) may carry raw non-UTF-8
                        // bytes migrated from Stata 13 without failing `use`, and Stata preserves
                        // those raw bytes untouched (exact `strlen`, no UTF-8 rewriting). Keep
                        // valid UTF-8 as `StrLValue::Text` and preserve raw non-UTF-8 byte slices
                        // verbatim via `StrLValue::Binary` (matching `StrV117` promotion above).
                        match String::from_utf8(payload) {
                            Ok(valid) => StrLValue::Text(valid),
                            Err(err) => StrLValue::Binary(err.into_bytes()),
                        }
                    }
                }
                other => {
                    return Err(dta_read_err(
                        path,
                        format!("unknown GSO type byte 0x{other:02x}"),
                    ));
                }
            };
            strls.insert((v, o), val);
        }
    }
    buf_reader
        .seek(SeekFrom::Start(slots[11] - 8))
        .map_err(|e| dta_read_err(path, format!("seek to </strls> failed: {e}")))?;
    let mut strl_close = [0u8; 8];
    buf_reader
        .read_exact(&mut strl_close)
        .map_err(|e| dta_read_err(path, format!("failed reading </strls> tag: {e}")))?;
    if &strl_close != b"</strls>" {
        return Err(dta_read_err(path, "malformed </strls> closing tag"));
    }

    // 10. Parse `<value_labels>` and verify `</stata_dta>`.
    let tail_len = usize::try_from(slots[13] - slots[11])
        .map_err(|_| dta_read_err(path, "<value_labels> section size overflows usize"))?;
    buf_reader
        .seek(SeekFrom::Start(slots[11]))
        .map_err(|e| dta_read_err(path, format!("seek to <value_labels> failed: {e}")))?;
    let mut tail_buf = vec![0u8; tail_len];
    buf_reader
        .read_exact(&mut tail_buf)
        .map_err(|e| dta_read_err(path, format!("failed reading <value_labels>: {e}")))?;
    let vlab_end_rel = (slots[12] - slots[11]) as usize;
    let vlab_sec = tail_buf
        .get(..vlab_end_rel)
        .ok_or_else(|| dta_read_err(path, "<value_labels> bounds invalid"))?;
    if !vlab_sec.starts_with(b"<value_labels>") || !vlab_sec.ends_with(b"</value_labels>") {
        return Err(dta_read_err(path, "malformed <value_labels> section"));
    }
    if tail_buf.get(vlab_end_rel..) != Some(b"</stata_dta>") {
        return Err(dta_read_err(path, "missing </stata_dta> trailer"));
    }

    let description = Description {
        label: raw_ds_label,
        characteristics: parsed_chars,
        formats: var_formats,
        value_label_names: var_vlab_names,
        labels: var_labels,
        sort_keys,
    };
    let is_checked = select.is_none();
    let mut dataset = records.dataset(taken, description, strls, is_checked, kept)?;

    // Decode `<lbl>` blocks from `<value_labels>`.
    {
        let body = &vlab_sec[14..vlab_sec.len() - 15];
        let mut cur = 0usize;
        while cur < body.len() {
            if body.get(cur..cur + 5) != Some(b"<lbl>") {
                return Err(dta_read_err(path, "expected <lbl> in <value_labels>"));
            }
            cur += 5;
            if cur + 4 + name_slot + 3 > body.len() {
                return Err(dta_read_err(path, "truncated <lbl> header"));
            }
            let tbl_len = usize::try_from(read_i32_bo(&body[cur..cur + 4], bo))
                .map_err(|_| dta_read_err(path, "negative <lbl> length"))?;
            cur += 4;
            let lname_raw = nul_clipped(&body[cur..cur + name_slot]);
            let lname = if release == XmlRelease::V117 {
                std::str::from_utf8(lname_raw)
                    .map(str::to_string)
                    .unwrap_or_else(|_| decode_cp1252(lname_raw))
            } else {
                decode_label_lenient(lname_raw)
            };
            cur += name_slot + 3;
            if cur
                .checked_add(tbl_len)
                .and_then(|v| v.checked_add(6))
                .is_none_or(|end| end > body.len())
            {
                return Err(dta_read_err(path, "truncated <lbl> table"));
            }
            let table = &body[cur..cur + tbl_len];
            cur += tbl_len;
            if body.get(cur..cur + 6) != Some(b"</lbl>") {
                return Err(dta_read_err(path, "expected </lbl> in <value_labels>"));
            }
            cur += 6;
            if table.len() < 8 {
                return Err(dta_read_err(path, "truncated <lbl> counts"));
            }
            let n_entries = usize::try_from(read_i32_bo(&table[0..4], bo))
                .map_err(|_| dta_read_err(path, "negative <lbl> entry count"))?;
            let txt_len = usize::try_from(read_i32_bo(&table[4..8], bo))
                .map_err(|_| dta_read_err(path, "negative <lbl> text length"))?;
            let txt_at = n_entries
                .checked_mul(8)
                .and_then(|v| v.checked_add(8))
                .ok_or_else(|| dta_read_err(path, "<lbl> table size overflow"))?;
            let txt_end = txt_at
                .checked_add(txt_len)
                .ok_or_else(|| dta_read_err(path, "<lbl> text end overflow"))?;
            if txt_end > table.len() {
                return Err(dta_read_err(path, "<lbl> text exceeds table bounds"));
            }
            let txt = &table[txt_at..txt_end];
            let mut entries = BTreeMap::new();
            let mut raw_entries = BTreeMap::new();
            for i in 0..n_entries {
                let off = usize::try_from(read_i32_bo(&table[8 + 4 * i..12 + 4 * i], bo))
                    .map_err(|_| dta_read_err(path, "negative <lbl> offset"))?;
                let val = read_i32_bo(
                    &table[8 + 4 * n_entries + 4 * i..12 + 4 * n_entries + 4 * i],
                    bo,
                );
                let rest = txt
                    .get(off..)
                    .ok_or_else(|| dta_read_err(path, "<lbl> offset out of text bounds"))?;
                let raw = nul_clipped(rest);
                if let Ok(s) = std::str::from_utf8(raw) {
                    entries.insert(val, s.to_string());
                } else if release == XmlRelease::V117 {
                    entries.insert(val, decode_cp1252(raw));
                    raw_entries.insert(val, raw.to_vec());
                } else {
                    entries.insert(val, decode_label_lenient(raw));
                    raw_entries.insert(val, raw.to_vec());
                }
            }
            if raw_entries.is_empty() {
                dataset.define_value_label(lname, entries);
            } else {
                dataset.define_value_label_with_bytes(lname, entries, raw_entries);
            }
        }
    }

    dataset.mark_clean();
    Ok(dataset)
}

/// Leaves of the columns `read_vars` the observations `rows` that pass the test of the selector,
/// if there is one, which sees the variables that come with it. Returns their number.
fn select_in_memory(
    columns: &mut [Option<Arc<ColumnData>>],
    var_names: &[String],
    read_vars: &[usize],
    test: Option<(&[usize], &mut (dyn DtaSelector + '_))>,
    rows: &Range<usize>,
    threads: usize,
) -> Result<usize, SessionError> {
    let column = |j: usize| columns[j].as_ref().expect("all columns or none");
    let mut selected: Vec<usize> = rows.clone().collect();
    if let Some((test_vars, select)) = test
        && !rows.is_empty()
    {
        let is_whole = test_vars.iter().all(|&j| column(j).len() == rows.len());
        let mut tested = StataDataset::with_obs(rows.len());
        for &j in test_vars {
            let data = if is_whole {
                Arc::clone(column(j))
            } else {
                Arc::new(column(j).gather_rows(&selected))
            };
            let name = var_names[j].clone();
            tested.add_variable_unchecked_valid(StataVariable::with_arc(name, data))?;
        }
        let keep = select.test_rows(tested).unwrap_or_default();
        selected = (selected.into_iter().zip(keep))
            .filter_map(|(row, keep)| keep.then_some(row))
            .collect();
    }
    let gather = |&j: &usize| Some(Arc::new(column(j).gather_rows(&selected)));
    #[cfg(not(target_arch = "wasm32"))]
    let gathered: Option<Vec<_>> = (threads > 1
        && read_vars.len() >= 2
        && crate::parallel::is_worth_threads(
            selected.len().saturating_mul(read_vars.len()),
            crate::parallel::PARALLEL_PERMUTE_CELL_THRESHOLD,
        ))
    .then(|| {
        use rayon::prelude::*;
        crate::parallel::try_run_in_pool(threads, || read_vars.par_iter().map(gather).collect())
    })
    .flatten();
    #[cfg(target_arch = "wasm32")]
    let gathered: Option<Vec<_>> = {
        let _ = threads;
        None
    };
    let gathered = gathered.unwrap_or_else(|| read_vars.iter().map(gather).collect());
    for (&j, data) in read_vars.iter().zip(gathered) {
        columns[j] = data;
    }
    Ok(selected.len())
}

// ===========================================================================
// Streaming Stata 118 `.dta` Writer
// ===========================================================================

enum WriteColRef<'a> {
    Byte(&'a [PackedByte]),
    Int(&'a [PackedInt]),
    Long(&'a [PackedLong]),
    Float(&'a [PackedFloat]),
    Double(&'a [PackedDouble]),
    Str(&'a FixedStrColumn),
    /// The next of [`RowEncoder::strl_refs`].
    StrL,
}

/// Writes observations as rows of a `.dta` file. The releases differ in the references of `strL`
/// variables only.
pub(super) struct RowEncoder<'a> {
    row_width: usize,
    /// Where the cells of each variable lie in a row.
    cols: Vec<(usize, WriteColRef<'a>)>,
    pub(super) strl_refs: LongTextRefs,
}

/// Write one cell of every row, `offset` bytes into it.
#[inline(always)]
fn put_cells<const W: usize>(
    rows: &mut [u8],
    row_width: usize,
    offset: usize,
    cells: impl Iterator<Item = [u8; W]>,
) {
    for (row, cell) in rows.chunks_exact_mut(row_width).zip(cells) {
        let to = row[offset..].first_chunk_mut();
        *to.expect("the cell lies inside the row") = cell;
    }
}

/// The first cell that is not `is_valid`. In nearly every column all cells are `is_common`, which
/// takes few vector instructions to find out.
#[inline(always)]
fn first_invalid<P: Copy>(
    cells: &[P],
    is_common: impl Fn(P) -> bool,
    is_valid: impl Fn(P) -> bool,
) -> Option<usize> {
    if cells.iter().fold(true, |all, &cell| all & is_common(cell)) {
        return None;
    }
    cells.iter().position(|&cell| !is_valid(cell))
}

impl<'a> RowEncoder<'a> {
    pub(super) fn new(dataset: &'a StataDataset) -> Self {
        let mut row_width = 0;
        let mut cols = Vec::with_capacity(dataset.n_vars());
        for var in dataset.variables() {
            let (width, col) = match var.data() {
                ColumnData::Byte(c) => (1, WriteColRef::Byte(c.as_slice())),
                ColumnData::Int(c) => (2, WriteColRef::Int(c.as_slice())),
                ColumnData::Long(c) => (4, WriteColRef::Long(c.as_slice())),
                ColumnData::Float(c) => (4, WriteColRef::Float(c.as_slice())),
                ColumnData::Double(c) => (8, WriteColRef::Double(c.as_slice())),
                ColumnData::Str(c) => (usize::from(c.width()), WriteColRef::Str(c)),
                ColumnData::StrL(_) => (8, WriteColRef::StrL),
            };
            cols.push((row_width, col));
            row_width += width;
        }
        Self {
            row_width,
            cols,
            strl_refs: Vec::new(),
        }
    }

    /// Write the first `n_obs` observations, whatever values they have.
    pub(super) fn write_rows(&self, w: &mut impl Write, n_obs: usize) -> std::io::Result<()> {
        if self.row_width == 0 || n_obs == 0 {
            return Ok(());
        }
        let chunk_rows = (WRITE_CHUNK_TARGET_BYTES / self.row_width).clamp(1, n_obs);
        let mut chunk = vec![0; chunk_rows * self.row_width];
        for first in (0..n_obs).step_by(chunk_rows) {
            let n_rows = chunk_rows.min(n_obs - first);
            let rows = &mut chunk[..n_rows * self.row_width];
            let tiles = rows.chunks_mut(tile_len(WRITE_TILE_ROWS, self.row_width));
            for (tile, first) in tiles.zip((first..).step_by(WRITE_TILE_ROWS)) {
                self.encode_tile(tile, first, tile.len() / self.row_width);
            }
            w.write_all(rows)?;
        }
        Ok(())
    }

    /// Fill `rows` with the observations from `first` on, if Stata knows all of their values.
    fn encode_checked(&self, rows: &mut [u8], mut first: usize) -> Result<(), String> {
        for tile in rows.chunks_mut(tile_len(WRITE_TILE_ROWS, self.row_width)) {
            let n_rows = tile.len() / self.row_width;
            self.check(first, n_rows)?;
            self.encode_tile(tile, first, n_rows);
            first += n_rows;
        }
        Ok(())
    }

    fn check(&self, first: usize, n_rows: usize) -> Result<(), String> {
        let outside = |kind: &str, raw: i32, at: usize| {
            let row = first + at;
            Err(format!(
                "{kind} value {raw} at row {row} outside Stata range"
            ))
        };
        let wanted = first..first + n_rows;
        for (_, col) in &self.cols {
            match col {
                WriteColRef::Byte(cells) => {
                    let cells = &cells[wanted.clone()];
                    let is_valid = |cell: PackedByte| cell.raw() >= MIN_STATA_BYTE;
                    if let Some(at) = first_invalid(cells, is_valid, is_valid) {
                        return outside("byte", cells[at].raw().into(), at);
                    }
                }
                WriteColRef::Int(cells) => {
                    let cells = &cells[wanted.clone()];
                    let is_valid = |cell: PackedInt| cell.raw() >= MIN_STATA_INT;
                    if let Some(at) = first_invalid(cells, is_valid, is_valid) {
                        return outside("int", cells[at].raw().into(), at);
                    }
                }
                WriteColRef::Long(cells) => {
                    let cells = &cells[wanted.clone()];
                    let is_valid = |cell: PackedLong| cell.raw() >= MIN_STATA_LONG;
                    if let Some(at) = first_invalid(cells, is_valid, is_valid) {
                        return outside("long", cells[at].raw(), at);
                    }
                }
                WriteColRef::Float(cells) => {
                    let cells = &cells[wanted.clone()];
                    let bad = first_invalid(cells, PackedNum::is_number, is_stata_float);
                    if let Some(at) = bad {
                        let row = first + at;
                        return Err(format!(
                            "float value outside Stata float range at row {row}"
                        ));
                    }
                }
                WriteColRef::Double(cells) => {
                    let cells = &cells[wanted.clone()];
                    let bad = first_invalid(cells, PackedNum::is_number, is_stata_double);
                    if let Some(at) = bad {
                        let row = first + at;
                        return Err(format!(
                            "double value outside Stata double range at row {row}"
                        ));
                    }
                }
                WriteColRef::Str(_) | WriteColRef::StrL => {}
            }
        }
        Ok(())
    }

    fn encode_tile(&self, rows: &mut [u8], first: usize, n_rows: usize) {
        let row_width = self.row_width;
        let wanted = first..first + n_rows;
        let mut strl_refs = self.strl_refs.iter();
        for &(offset, ref col) in &self.cols {
            match col {
                WriteColRef::Byte(cells) => {
                    let cells = cells[wanted.clone()].iter();
                    let cells = cells.map(|cell| cell.raw().to_le_bytes());
                    put_cells(rows, row_width, offset, cells);
                }
                WriteColRef::Int(cells) => {
                    let cells = cells[wanted.clone()].iter();
                    let cells = cells.map(|cell| cell.raw().to_le_bytes());
                    put_cells(rows, row_width, offset, cells);
                }
                WriteColRef::Long(cells) => {
                    let cells = cells[wanted.clone()].iter();
                    let cells = cells.map(|cell| cell.raw().to_le_bytes());
                    put_cells(rows, row_width, offset, cells);
                }
                WriteColRef::Float(cells) => {
                    let cells = cells[wanted.clone()].iter().map(|cell| {
                        let bits = cell.to_bits();
                        let bits = if bits == 0x8000_0000 { 0 } else { bits };
                        bits.to_le_bytes()
                    });
                    put_cells(rows, row_width, offset, cells);
                }
                WriteColRef::Double(cells) => {
                    let cells = cells[wanted.clone()].iter().map(|cell| {
                        let bits = cell.to_bits();
                        let bits = if bits == 0x8000_0000_0000_0000 {
                            0
                        } else {
                            bits
                        };
                        bits.to_le_bytes()
                    });
                    put_cells(rows, row_width, offset, cells);
                }
                WriteColRef::Str(column) => put_texts(rows, row_width, offset, column, first),
                WriteColRef::StrL => {
                    let refs = strl_refs.next().expect("one list for each variable");
                    let refs = refs[wanted.clone()].iter().copied();
                    put_cells(rows, row_width, offset, refs);
                }
            }
        }
    }
}

fn is_stata_float(cell: PackedFloat) -> bool {
    let bits = cell.to_bits();
    bits & 0x7FFF_FFFF < FLOAT_MISSING_BASE_BITS
        || (FLOAT_MISSING_BASE_BITS..=FLOAT_MISSING_MAX_BITS).contains(&bits)
            && (bits - FLOAT_MISSING_BASE_BITS) & (FLOAT_MISSING_STEP_BITS - 1) == 0
}

fn is_stata_double(cell: PackedDouble) -> bool {
    let bits = cell.to_bits();
    bits & 0x7FFF_FFFF_FFFF_FFFF < DOUBLE_MISSING_BASE_BITS
        || (DOUBLE_MISSING_BASE_BITS..=DOUBLE_MISSING_MAX_BITS).contains(&bits)
            && (bits - DOUBLE_MISSING_BASE_BITS) & ((1 << 40) - 1) == 0
}

/// The different values of the `strL` variables, each with the variable and the observation
/// (both from 1) that has it first. They are in the order of the observations, as Stata needs
/// them if there are several variables.
pub(super) type LongTextRecords<'a> = Vec<(u32, u64, &'a StrLValue)>;

/// For each `strL` variable the references of all observations.
pub(super) type LongTextRefs = Vec<Vec<[u8; 8]>>;

/// The references of every `strL` variable and the values they stand for. All equal values share
/// one record; an empty text has none and the reference `(0, 0)`. `encode` gives the bytes of a
/// reference. `check` sees every text with its variable and observation (both from 0).
pub(super) fn plan_long_texts<'a>(
    dataset: &'a StataDataset,
    encode: impl Fn(u32, u64) -> [u8; 8],
    check: impl Fn(&str, usize, usize) -> Result<(), SessionError>,
) -> Result<(LongTextRefs, LongTextRecords<'a>), SessionError> {
    let columns: Vec<(usize, &[StrLValue])> = (dataset.variables().iter().enumerate())
        .filter_map(|(var, column)| match column.data() {
            ColumnData::StrL(values) => Some((var, values.as_slice())),
            _ => None,
        })
        .collect();
    let mut records = LongTextRecords::new();
    if columns.is_empty() {
        return Ok((Vec::new(), records));
    }
    let n_obs = dataset.n_obs();
    let mut refs: LongTextRefs = vec![Vec::with_capacity(n_obs); columns.len()];
    let mut seen: HashMap<(bool, &[u8]), [u8; 8], FxBuildHasher> = HashMap::default();
    for row in 0..n_obs {
        for (&(var, values), refs) in columns.iter().zip(&mut refs) {
            let value = &values[row];
            let key = match value {
                StrLValue::Text(text) => {
                    check(text, var, row)?;
                    (false, text.as_bytes())
                }
                StrLValue::Binary(bytes) => (true, bytes.as_slice()),
            };
            refs.push(if key.1.is_empty() {
                [0; 8]
            } else {
                *seen.entry(key).or_insert_with(|| {
                    let (v, o) = (var as u32 + 1, row as u64 + 1);
                    records.push((v, o, value));
                    encode(v, o)
                })
            });
        }
    }
    Ok((refs, records))
}

fn write_fixed_slot<W: Write>(
    w: &mut W,
    bytes: &[u8],
    slot_len: usize,
    path: &Path,
    kind: &str,
) -> Result<(), SessionError> {
    if bytes.len() >= slot_len {
        return Err(dta_write_err(
            path,
            format!("{kind} exceeds DTA 118 {}-byte limit", slot_len - 1),
        ));
    }
    let mut slot = [0u8; 321];
    slot[..bytes.len()].copy_from_slice(bytes);
    w.write_all(&slot[..slot_len])
        .map_err(|e| dta_write_err(path, format!("write failed: {e}")))
}

/// Stream a [`StataDataset`] directly into any `Write + Seek` target in Stata 118 (LSF) format
/// with zero full-file intermediate buffering and zero per-row `Vec<Value>` allocations, returning
/// the total byte length written.
pub(crate) fn write_dta_v118_to_writer<W: Write + Seek>(
    dataset: &StataDataset,
    writer: W,
    path: &Path,
    threads: usize,
) -> Result<u64, SessionError> {
    let n_obs = dataset.n_obs();
    let n_vars = dataset.n_vars();
    let k_u16 = u16::try_from(n_vars)
        .map_err(|_| dta_write_err(path, format!("variable count {n_vars} exceeds DTA 118 u16")))?;

    for var in dataset.variables() {
        if var.len() != n_obs {
            return Err(dta_write_err(
                path,
                format!(
                    "variable {:?} length {} != dataset n_obs {n_obs}",
                    var.name,
                    var.len()
                ),
            ));
        }
    }

    let mut w = BufWriter::with_capacity(1024 * 1024, writer);
    let mut slots = [0u64; 14];
    let werr = |e: std::io::Error| dta_write_err(path, format!("write failed: {e}"));

    // 0. `<stata_dta><header>...</header>`
    slots[0] = 0;
    w.write_all(b"<stata_dta><header><release>118</release><byteorder>LSF</byteorder><K>")
        .map_err(werr)?;
    w.write_all(&k_u16.to_le_bytes()).map_err(werr)?;
    w.write_all(b"</K><N>").map_err(werr)?;
    w.write_all(&(n_obs as u64).to_le_bytes()).map_err(werr)?;
    w.write_all(b"</N><label>").map_err(werr)?;
    if let Some(raw) = dataset.dataset_label_raw_bytes() {
        let clean = nul_clipped(raw);
        let capped = &clean[..clean.len().min(320)];
        w.write_all(&(capped.len() as u16).to_le_bytes())
            .map_err(werr)?;
        w.write_all(capped).map_err(werr)?;
    } else {
        w.write_all(&0u16.to_le_bytes()).map_err(werr)?;
    }
    w.write_all(b"</label><timestamp>\x00</timestamp></header>")
        .map_err(werr)?;

    // 1. `<map>` (placeholder 14 × u64, patched at the end)
    slots[1] = w.stream_position().map_err(werr)?;
    let map_table_offset = slots[1] + 5;
    w.write_all(b"<map>").map_err(werr)?;
    w.write_all(&[0u8; 14 * 8]).map_err(werr)?;
    w.write_all(b"</map>").map_err(werr)?;

    // 2. `<variable_types>`
    slots[2] = w.stream_position().map_err(werr)?;
    w.write_all(b"<variable_types>").map_err(werr)?;
    let mut encoder = RowEncoder::new(dataset);
    let row_width = encoder.row_width;
    let mut has_str = false;
    for var in dataset.variables() {
        let code = match var.data() {
            ColumnData::Byte(_) => 65530u16,
            ColumnData::Int(_) => 65529,
            ColumnData::Long(_) => 65528,
            ColumnData::Float(_) => 65527,
            ColumnData::Double(_) => 65526,
            ColumnData::Str(c) => {
                has_str = true;
                let width = c.width();
                if !(1..=MAX_FIXED_STR_WIDTH).contains(&width) {
                    return Err(dta_write_err(
                        path,
                        format!(
                            "str width {width} in variable {:?} outside Stata range 1..={MAX_FIXED_STR_WIDTH}",
                            var.name
                        ),
                    ));
                }
                width
            }
            ColumnData::StrL(_) => {
                if (n_obs as u64) >= (1u64 << 48) {
                    return Err(dta_write_err(
                        path,
                        format!("strL observation count {n_obs} exceeds DTA 118 48-bit offset"),
                    ));
                }
                32768
            }
        };
        w.write_all(&code.to_le_bytes()).map_err(werr)?;
    }
    w.write_all(b"</variable_types>").map_err(werr)?;

    // 3. `<varnames>` (129 B each)
    slots[3] = w.stream_position().map_err(werr)?;
    w.write_all(b"<varnames>").map_err(werr)?;
    for var in dataset.variables() {
        let raw_name = crate::byte_text::text_to_bytes(&var.name);
        write_fixed_slot(&mut w, &raw_name, 129, path, "variable name")?;
    }
    w.write_all(b"</varnames>").map_err(werr)?;

    // 4. `<sortlist>` ((K + 1) × u16, 1-based, 0-terminated)
    slots[4] = w.stream_position().map_err(werr)?;
    w.write_all(b"<sortlist>").map_err(werr)?;
    let mut sort_written = 0usize;
    for key in dataset.sort_keys() {
        if sort_written >= n_vars {
            break;
        }
        if let Some(idx) = dataset.variable_index(key) {
            w.write_all(&((idx + 1) as u16).to_le_bytes())
                .map_err(werr)?;
            sort_written += 1;
        }
    }
    for _ in sort_written..=n_vars {
        w.write_all(&0u16.to_le_bytes()).map_err(werr)?;
    }
    w.write_all(b"</sortlist>").map_err(werr)?;

    // 5. `<formats>` (57 B each)
    slots[5] = w.stream_position().map_err(werr)?;
    w.write_all(b"<formats>").map_err(werr)?;
    for var in dataset.variables() {
        write_fixed_slot(
            &mut w,
            var.display_format.as_bytes(),
            57,
            path,
            "display format",
        )?;
    }
    w.write_all(b"</formats>").map_err(werr)?;

    // 6. `<value_label_names>` (129 B each)
    slots[6] = w.stream_position().map_err(werr)?;
    w.write_all(b"<value_label_names>").map_err(werr)?;
    for var in dataset.variables() {
        let raw = var
            .value_label_name
            .as_deref()
            .map(crate::byte_text::text_to_bytes);
        write_fixed_slot(
            &mut w,
            raw.as_deref().unwrap_or(&[]),
            129,
            path,
            "value label name",
        )?;
    }
    w.write_all(b"</value_label_names>").map_err(werr)?;

    // 7. `<variable_labels>` (321 B each, raw bytes preserved natively)
    slots[7] = w.stream_position().map_err(werr)?;
    w.write_all(b"<variable_labels>").map_err(werr)?;
    for var in dataset.variables() {
        let raw = var.label_raw_bytes().map(nul_clipped).unwrap_or(&[]);
        let capped = &raw[..raw.len().min(320)];
        write_fixed_slot(&mut w, capped, 321, path, "variable label")?;
    }
    w.write_all(b"</variable_labels>").map_err(werr)?;

    // 8. `<characteristics>` (NUL-terminated raw bytes preserved natively)
    slots[8] = w.stream_position().map_err(werr)?;
    w.write_all(b"<characteristics>").map_err(werr)?;
    if !dataset.characteristics().is_empty() {
        let ch_body = encode_v118_characteristics_body_raw(dataset, path)?;
        w.write_all(&ch_body).map_err(werr)?;
    }
    w.write_all(b"</characteristics>").map_err(werr)?;

    // 9. `<data>` (streaming 4 MiB chunks; optional parallel row-stripe encoding)
    let encode_ref = |v: u32, o: u64| {
        let mut cell = [0; 8];
        cell[..2].copy_from_slice(&(v as u16).to_le_bytes());
        cell[2..].copy_from_slice(&o.to_le_bytes()[..6]);
        cell
    };
    let (strl_refs, strl_records) = plan_long_texts(dataset, encode_ref, |text, var, row| {
        if !text.as_bytes().contains(&0) {
            return Ok(());
        }
        let name = &dataset.variables()[var].name;
        Err(dta_write_err(
            path,
            format!("strL text in variable {name:?} contains embedded NUL at row {row}"),
        ))
    })?;
    encoder.strl_refs = strl_refs;
    slots[9] = w.stream_position().map_err(werr)?;
    w.write_all(b"<data>").map_err(werr)?;
    if n_obs > 0 && row_width > 0 {
        let chunk_rows = (WRITE_CHUNK_TARGET_BYTES / row_width)
            .clamp(1, 65_536)
            .min(n_obs);
        let mut chunk_buf = vec![0u8; chunk_rows * row_width];
        let mut row_base = 0usize;

        // The blocks are too small for threads that have to wait for a processor.
        #[cfg(not(target_arch = "wasm32"))]
        let threads = if crate::parallel::leaves_room_for(
            n_obs.saturating_mul(dataset.n_vars()),
            crate::parallel::PARALLEL_PERMUTE_CELL_THRESHOLD,
        ) {
            threads
        } else {
            1
        };
        while row_base < n_obs {
            let take = (n_obs - row_base).min(chunk_rows);
            let active = &mut chunk_buf[..take * row_width];

            // Parallel stripe encoding pays off for string-heavy datasets, while pure fixed-width
            // numeric encoding stays L2-hot on the writing thread right before `write_all`
            // (avoiding cross-CCX dirty cacheline transfers).
            #[cfg(not(target_arch = "wasm32"))]
            let done = if threads > 1 && has_str && take >= PARALLEL_DTA_CHUNK_MIN_ROWS {
                use rayon::prelude::*;
                let stripe_rows = take.div_ceil(threads).max(1024);
                crate::parallel::try_run_in_pool(threads, || {
                    active
                        .par_chunks_mut(stripe_rows * row_width)
                        .enumerate()
                        .try_for_each(|(idx, stripe)| {
                            encoder.encode_checked(stripe, row_base + idx * stripe_rows)
                        })
                })
            } else {
                None
            };
            #[cfg(target_arch = "wasm32")]
            let done = {
                let _ = (threads, has_str);
                None
            };
            done.unwrap_or_else(|| encoder.encode_checked(active, row_base))
                .map_err(|e| dta_write_err(path, e))?;

            w.write_all(active).map_err(werr)?;
            row_base += take;
        }
    }
    w.write_all(b"</data>").map_err(werr)?;

    // 10. `<strls>` (emit deduplicated GSO records in ascending observation-major `(o, v)` order
    // required by Stata when two or more `strL` variables are present).
    slots[10] = w.stream_position().map_err(werr)?;
    w.write_all(b"<strls>").map_err(werr)?;
    for (v, o, value) in strl_records {
        match value {
            StrLValue::Text(s) => {
                let len = u32::try_from(s.len() + 1)
                    .map_err(|_| dta_write_err(path, "strL text exceeds u32"))?;
                w.write_all(b"GSO").map_err(werr)?;
                w.write_all(&v.to_le_bytes()).map_err(werr)?;
                w.write_all(&o.to_le_bytes()).map_err(werr)?;
                w.write_all(&[0x82u8]).map_err(werr)?;
                w.write_all(&len.to_le_bytes()).map_err(werr)?;
                w.write_all(s.as_bytes()).map_err(werr)?;
                w.write_all(&[0u8]).map_err(werr)?;
            }
            StrLValue::Binary(b) => {
                let len = u32::try_from(b.len())
                    .map_err(|_| dta_write_err(path, "strL binary exceeds u32"))?;
                w.write_all(b"GSO").map_err(werr)?;
                w.write_all(&v.to_le_bytes()).map_err(werr)?;
                w.write_all(&o.to_le_bytes()).map_err(werr)?;
                w.write_all(&[0x81u8]).map_err(werr)?;
                w.write_all(&len.to_le_bytes()).map_err(werr)?;
                w.write_all(b).map_err(werr)?;
            }
        }
    }
    w.write_all(b"</strls>").map_err(werr)?;

    // 11. `<value_labels>` (raw non-UTF-8 bytes preserved natively)
    slots[11] = w.stream_position().map_err(werr)?;
    w.write_all(b"<value_labels>").map_err(werr)?;
    if !dataset.value_labels().is_empty() {
        let vl_body = encode_v118_value_labels_body_raw(dataset, path)?;
        w.write_all(&vl_body).map_err(werr)?;
    }
    w.write_all(b"</value_labels>").map_err(werr)?;

    // 12..13. `</stata_dta>` & EOF
    slots[12] = w.stream_position().map_err(werr)?;
    w.write_all(b"</stata_dta>").map_err(werr)?;
    slots[13] = w.stream_position().map_err(werr)?;

    // Patch `<map>` table in place and flush.
    w.seek(SeekFrom::Start(map_table_offset)).map_err(werr)?;
    for &slot in &slots {
        w.write_all(&slot.to_le_bytes()).map_err(werr)?;
    }
    w.flush().map_err(werr)?;
    Ok(slots[13])
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::io::Cursor;

    use super::*;
    use crate::dataset::dta_io::{encode_dta_release_with_threads, read_dta_from_reader};
    use dta::stata::dta::release::Release;

    struct CountedFile<'a> {
        file: Cursor<&'a [u8]>,
        read: &'a Cell<usize>,
    }

    impl Read for CountedFile<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = self.file.read(buf)?;
            self.read.set(self.read.get() + n);
            Ok(n)
        }
    }

    impl Seek for CountedFile<'_> {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            self.file.seek(pos)
        }
    }

    #[test]
    fn every_reference_to_a_long_text_gets_it() {
        let text = |text: &str| StrLValue::Text(text.to_string());
        let mut texts = LongTexts::default();
        texts.insert((1, 1), text("replaced by the next one"));
        texts.insert((1, 1), text("twice"));
        texts.insert((2, 1), text("once"));
        texts.insert((1, 7), text("never"));
        assert_eq!(texts.len(), 3);
        for key in [(1, 1), (2, 1), (1, 1), (9, 9)] {
            texts.expect(key);
        }
        assert_eq!(texts.take((1, 1)), Some(text("twice")));
        assert_eq!(texts.take((2, 1)), Some(text("once")));
        assert_eq!(texts.take((1, 1)), Some(text("twice")));
        assert_eq!(texts.take((9, 9)), None);
    }

    #[test]
    fn values_that_stata_does_not_know_are_not_saved() {
        let mut floats = vec![PackedFloat::from_raw(-1.5); 700];
        floats[3] = PackedFloat::missing(StataMissing::ALL[26]);
        floats[600] = PackedFloat::from_raw(f32::from_bits(FLOAT_MISSING_BASE_BITS + 1));
        let mut doubles = vec![PackedDouble::from_raw(-0.0); 700];
        doubles[3] = PackedDouble::missing(StataMissing::ALL[26]);
        doubles[600] = PackedDouble::from_raw(f64::NAN);
        let mut bytes = vec![PackedByte::from_raw(127); 700];
        bytes[600] = PackedByte::from_raw(-128);
        let fine = vec![PackedByte::from_raw(1); 700];
        for (width, bad, message) in [
            (
                4,
                WriteColRef::Float(&floats),
                "float value outside Stata float range at row 600",
            ),
            (
                8,
                WriteColRef::Double(&doubles),
                "double value outside Stata double range at row 600",
            ),
            (
                1,
                WriteColRef::Byte(&bytes),
                "byte value -128 at row 600 outside Stata range",
            ),
        ] {
            let encoder = RowEncoder {
                row_width: 1 + width,
                cols: vec![(0, WriteColRef::Byte(&fine)), (1, bad)],
                strl_refs: Vec::new(),
            };
            let mut rows = vec![0; 700 * encoder.row_width];
            let refused = encoder.encode_checked(&mut rows, 0);
            assert_eq!(refused, Err(message.to_string()));
            let before = &mut rows[..600 * encoder.row_width];
            assert_eq!(encoder.encode_checked(before, 0), Ok(()));
        }
    }

    struct Select {
        rows: Range<usize>,
        tested: Vec<usize>,
        stop_after: usize,
    }

    impl DtaSelector for Select {
        fn choose(&mut self, _file: &StataDataset, _n_obs: usize) -> DtaSubset {
            DtaSubset {
                vars: Some(["x3".to_string()].into()),
                rows: self.rows.clone(),
                test_vars: (self.stop_after > 0).then(|| ["x1".to_string()].into()),
            }
        }

        fn test_rows(&mut self, chunk: StataDataset) -> Option<Vec<bool>> {
            assert_eq!(chunk.n_vars(), 1);
            self.tested.push(chunk.n_obs());
            (self.tested.len() <= self.stop_after)
                .then(|| (0..chunk.n_obs()).map(|row| row % 1000 == 7).collect())
        }
    }

    /// `n` observations of variables of the given kinds. With `odd`, some cells need a wider type or
    /// hold what no writer makes; without, every column holds its cells as they are.
    fn rows_of(kinds: Vec<DtaVarKind>, n: usize, bo: ByteOrder, odd: bool) -> (RowLayout, Vec<u8>) {
        let mut seed = n as u64;
        let mut random = move |below: usize| {
            seed = (seed.wrapping_mul(6_364_136_223_846_793_005)).wrapping_add(1);
            (seed >> 33) as usize % below
        };
        let mut rows = Vec::new();
        for _ in 0..n {
            for &kind in &kinds {
                let odd = odd && random(200) == 0;
                let code = random(27) as u64;
                let word = match kind {
                    DtaVarKind::Byte if odd => 0x80,
                    DtaVarKind::Int if odd => 0x8000,
                    DtaVarKind::Long if odd => 0x8000_0000,
                    DtaVarKind::Byte => (random(255) as u64).wrapping_sub(127),
                    DtaVarKind::Int => (random(65_535) as u64).wrapping_sub(32_767),
                    DtaVarKind::Long => (random(65_535) as u64).wrapping_sub(2_147_483_647),
                    DtaVarKind::Float if odd => {
                        [0xFF00_0000, 0x7F80_0000, 0xFFC0_0000, 0x7F00_0801][random(4)]
                    }
                    DtaVarKind::Float => [
                        u64::from((random(999) as f32 / 7.0).to_bits()),
                        u64::from(FLOAT_MISSING_BASE_BITS) + 0x800 * code,
                        0x8000_0000,
                        0xFEFF_FFFF,
                    ][random(4)],
                    DtaVarKind::Double if odd => {
                        [0x7FF0 << 48, 0xFFF8 << 48, (0x7FE0 << 48) + 1][random(3)]
                    }
                    DtaVarKind::Double => [
                        (random(999) as f64 / 7.0).to_bits(),
                        DOUBLE_MISSING_BASE_BITS + (code << 40),
                        0x8000 << 48,
                        0xFFDF_FFFF_FFFF_FFFF,
                    ][random(4)],
                    DtaVarKind::FixedStr(width) => {
                        let width = usize::from(width);
                        let mut cell = vec![b'a'; width];
                        let len = random(width + 1);
                        cell[len..].fill(0);
                        if odd {
                            cell[random(width)] = 0xE9;
                        }
                        rows.extend(cell);
                        continue;
                    }
                    DtaVarKind::StrL => unreachable!(),
                };
                let cell = &mut word.to_le_bytes()[..kind.byte_width()];
                if bo == ByteOrder::BigEndian {
                    cell.reverse();
                }
                rows.extend_from_slice(cell);
            }
        }
        let mut offsets = Vec::new();
        let mut row_width = 0;
        for kind in &kinds {
            offsets.push(row_width);
            row_width += kind.byte_width();
        }
        let layout = RowLayout {
            release: XmlRelease::V118,
            bo,
            row_width,
            kinds,
            offsets,
        };
        (layout, rows)
    }

    fn kinds_of_every_width() -> Vec<DtaVarKind> {
        let mut kinds = vec![DtaVarKind::Byte; BYTE_BLOCK + 1];
        kinds.extend([DtaVarKind::Int, DtaVarKind::Long]);
        kinds.extend([DtaVarKind::Float, DtaVarKind::Double]);
        kinds.extend([1, 5, 16, 20, 32, 40].map(DtaVarKind::FixedStr));
        kinds
    }

    #[test]
    fn tiles_and_single_cells_decode_alike() {
        for (n, bo, release) in [
            (1, ByteOrder::LittleEndian, XmlRelease::V118),
            (15, ByteOrder::BigEndian, XmlRelease::V117),
            (READ_TILE_ROWS, ByteOrder::BigEndian, XmlRelease::V118),
            (
                READ_TILE_ROWS + 1,
                ByteOrder::LittleEndian,
                XmlRelease::V117,
            ),
            (
                READ_TILE_ROWS + 16,
                ByteOrder::LittleEndian,
                XmlRelease::V117,
            ),
            (
                3 * READ_TILE_ROWS + 9,
                ByteOrder::BigEndian,
                XmlRelease::V117,
            ),
            (
                5 * READ_TILE_ROWS,
                ByteOrder::LittleEndian,
                XmlRelease::V118,
            ),
        ] {
            let (mut layout, rows) = rows_of(kinds_of_every_width(), n, bo, true);
            layout.release = release;
            let vars: Vec<usize> = (0..layout.kinds.len()).collect();
            let mut cols: Vec<_> = (layout.kinds.iter())
                .map(|&kind| StreamColBuffer::preallocate(kind, n))
                .collect();
            layout.decode(&mut cols, &vars, &rows, n).unwrap();
            for (col, var) in cols.into_iter().zip(vars) {
                let mut cells = match layout.kinds[var] {
                    DtaVarKind::FixedStr(width) if release == XmlRelease::V117 => {
                        StreamColBuffer::StrV117 {
                            width,
                            bytes: Vec::new(),
                            lens: Vec::new(),
                            max_len: 0,
                        }
                    }
                    DtaVarKind::FixedStr(width) => StreamColBuffer::StrArena {
                        col: FixedStrColumn::with_capacity(width, n),
                    },
                    kind => StreamColBuffer::preallocate(kind, n),
                };
                layout.decode_slow(&mut cells, var, &rows, n).unwrap();
                let [tiles, cells] = [col, cells].map(|col| {
                    let data =
                        col.into_column_data("x", &mut LongTexts::default(), Path::new("f.dta"));
                    format!("{:?}", data.unwrap())
                });
                assert_eq!(tiles, cells, "{n} {bo:?} {release:?} {var}");
            }
        }
    }

    /// Decoding them cell by cell took ten times as long.
    #[test]
    fn ordinary_values_are_never_decoded_cell_by_cell() {
        for bo in [ByteOrder::LittleEndian, ByteOrder::BigEndian] {
            let (layout, rows) = rows_of(kinds_of_every_width(), READ_TILE_ROWS, bo, false);
            for (&kind, &offset) in layout.kinds.iter().zip(&layout.offsets) {
                if kind == DtaVarKind::FixedStr(40) {
                    continue;
                }
                let cells = Cells {
                    rows: &rows,
                    row_width: layout.row_width,
                    offset,
                };
                let mut col = StreamColBuffer::preallocate(kind, READ_TILE_ROWS);
                assert!(col.push_tile(cells, layout.release, bo), "{kind:?} {bo:?}");
            }
        }
    }

    #[test]
    fn the_first_variable_with_an_error_is_named() {
        let kinds = vec![DtaVarKind::Double; 3];
        let (layout, mut rows) = rows_of(kinds, 1000, ByteOrder::LittleEndian, false);
        for (row, var) in [(3, 2), (700, 1), (900, 2)] {
            let at = row * layout.row_width + layout.offsets[var];
            rows[at..at + 8].copy_from_slice(&(0xFFE0_u64 << 48).to_le_bytes());
        }
        let mut cols: Vec<_> = (0..3)
            .map(|_| StreamColBuffer::preallocate(DtaVarKind::Double, 1000))
            .collect();
        let error = layout.decode(&mut cols, &[0, 1, 2], &rows, 1000);
        assert_eq!(
            error,
            Err((1, "double value below Stata minimum".to_string()))
        );
    }

    /// 40 MB: reading what is not kept shows in the byte count.
    #[test]
    fn only_the_chosen_observations_are_read() {
        let n = 500_000;
        let mut data = StataDataset::with_obs(n);
        for j in 0..10 {
            let col = (0..n).map(|i| PackedDouble::finite((i * 10 + j) as f64));
            let var = StataVariable::new(format!("x{j}"), ColumnData::Double(col.collect()));
            data.add_variable(var).unwrap();
        }
        let path = Path::new("big.dta");
        // Today's format, those of Stata 13, 12 and 11.
        for release in [Release::V118, Release::V117, Release::V115, Release::V114] {
            let bytes = encode_dta_release_with_threads(&data, path, release, 1).unwrap();
            the_chosen_observations_of(&bytes, path, n);
        }
    }

    fn the_chosen_observations_of(bytes: &[u8], path: &Path, n: usize) {
        let read = |rows: Range<usize>, stop_after: usize| {
            let count = Cell::new(0);
            let file = CountedFile {
                file: Cursor::new(bytes),
                read: &count,
            };
            let mut select = Select {
                rows,
                tested: Vec::new(),
                stop_after,
            };
            let kept = read_dta_from_reader(file, path, 1, Some(&mut select), None).unwrap();
            let values: Vec<f64> = (0..kept.n_obs())
                .filter_map(|row| kept.variables()[0].data().get_num(row)?.finite())
                .collect();
            (values, count.get(), select.tested)
        };

        let (values, bytes_read, _) = read(400_000..400_003, 0);
        assert_eq!(values, [4_000_003.0, 4_000_013.0, 4_000_023.0]);
        assert!(bytes_read < 8 << 20, "read {bytes_read} bytes");

        // Tested in chunks; a selector that stops ends the reading.
        let (values, bytes_read, tested) = read(1000..n, 1);
        assert_eq!(values[..2], [10_073.0, 20_073.0]);
        assert_eq!(values.len(), tested[0].div_ceil(1000));
        assert_eq!(tested.len(), 2);
        assert!(bytes_read < 16 << 20, "read {bytes_read} bytes");
    }
}
