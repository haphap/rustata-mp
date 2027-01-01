//! The text of `export delimited`, made a few blocks of rows at a time.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

use super::WriteBytes;
use crate::commands::SelectedRows;
use crate::commands::vars_egen::label_key;
use crate::dataset::{
    ColumnData, StataDataset, StataNum, StataStorageType, StataVariable, StrLValue,
};
use crate::parallel::for_each_task;
use crate::runtime::exact_digits::nineteen_digits;
use crate::runtime::expr_ext::{DisplayFormat, format_parsed, parse_display_format};
use crate::session::{CancelToken, SessionError, StataMissing};

/// About as many cells and bytes one thread writes in one go.
const BLOCK_CELLS: usize = 32 * 1024;
const BLOCK_BYTES: usize = 512 * 1024;

/// Fewer cells than this are written by one thread.
const THREADED_CELLS: usize = 64 * 1024;

/// The powers of ten that fit into 64 bits.
const POWERS: [u64; 20] = {
    let mut powers = [1; 20];
    let mut i = 1;
    while i < 20 {
        powers[i] = 10 * powers[i - 1];
        i += 1;
    }
    powers
};

pub(super) struct ExportOptions {
    pub(super) delimiter: u8,
    /// `quote`: put quotes around all strings and value labels.
    pub(super) quote: bool,
    pub(super) nolabel: bool,
    /// `datafmt`: write numbers in their display formats.
    pub(super) datafmt: bool,
}

/// The variables to export.
pub(super) struct ExportTable<'a> {
    columns: Vec<ExportColumn<'a>>,
    options: ExportOptions,
}

struct ExportColumn<'a> {
    cells: &'a ColumnData,
    storage: StataStorageType,
    /// The value label's texts, and those that are not UTF-8.
    labels: Option<&'a BTreeMap<i32, String>>,
    raw_labels: Option<&'a BTreeMap<i32, Vec<u8>>>,
    /// The display format, if numbers are written with it.
    format: Option<DisplayFormat>,
}

impl<'a> ExportTable<'a> {
    pub(super) fn new(
        dataset: &'a StataDataset,
        vars: &[&'a StataVariable],
        options: ExportOptions,
    ) -> Self {
        let columns = vars.iter().map(|var| {
            let label = (var.value_label_name.as_deref()).filter(|_| !options.nolabel);
            let format = parse_display_format(&var.display_format).map(|f| f.in_data_file());
            ExportColumn {
                cells: var.data(),
                storage: var.storage_type(),
                labels: label.and_then(|name| dataset.value_labels().get(name)),
                raw_labels: label.and_then(|name| dataset.value_label_raw_bytes_map(name)),
                format: format
                    .filter(|f| options.datafmt || matches!(f, DisplayFormat::Time { .. })),
            }
        });
        Self {
            columns: columns.collect(),
            options,
        }
    }

    /// The first line of the file.
    pub(super) fn header(&self, names: &[String]) -> Vec<u8> {
        let mut line = Vec::with_capacity(names.len() * 10);
        for (i, name) in names.iter().enumerate() {
            if i > 0 {
                line.push(self.options.delimiter);
            }
            line.extend_from_slice(&crate::byte_text::text_to_bytes(name));
        }
        line.push(b'\n');
        line
    }

    /// Hands `header` and the lines of the rows in `mask` to `write`, in order. Each thread makes the
    /// next block or writes one that is ready, and no more than a few blocks per thread are in
    /// memory.
    pub(super) fn write_rows(
        &self,
        header: &[u8],
        mask: &[bool],
        threads: usize,
        cancel: &CancelToken,
        write: &mut WriteBytes<'_>,
    ) -> Result<(), SessionError> {
        let n_rows = mask.iter().filter(|&&keep| keep).count();
        let is_small = n_rows.saturating_mul(self.columns.len()) < THREADED_CELLS;
        let threads = if is_small { 1 } else { threads };
        let rows_per_block = self.rows_per_block(mask.len());
        let n_blocks = mask.len().div_ceil(rows_per_block).max(1);
        let blocks = Blocks::new(n_blocks, threads * 4, write);
        for_each_task(threads, vec![(); threads], |()| {
            blocks.work(cancel, |block, out| {
                if block == 0 {
                    out.extend_from_slice(header);
                }
                let start = block * rows_per_block;
                let end = mask.len().min(start + rows_per_block);
                self.push_rows(mask, start..end, out);
            });
        });
        let progress = blocks.progress.into_inner();
        progress.unwrap_or_else(PoisonError::into_inner).result
    }

    fn rows_per_block(&self, n_rows: usize) -> usize {
        let text_bytes = self.columns.iter().map(|column| match column.cells {
            ColumnData::Str(strings) => strings.live_byte_len(),
            ColumnData::StrL(strings) => strings.iter().map(|s| strl_bytes(s).len()).sum(),
            _ => 0,
        });
        let bytes_per_row = text_bytes.sum::<usize>() / n_rows.max(1) + self.columns.len();
        let rows =
            (BLOCK_CELLS / self.columns.len().max(1)).min(BLOCK_BYTES / bytes_per_row.max(1));
        rows.max(1)
    }

    fn push_rows(&self, mask: &[bool], rows: Range<usize>, out: &mut Vec<u8>) {
        for row in SelectedRows::Flags(&mask[..rows.end], rows.start) {
            for (i, column) in self.columns.iter().enumerate() {
                if i > 0 {
                    out.push(self.options.delimiter);
                }
                match column.cells {
                    ColumnData::Str(strings) => self.push_text(strings.bytes_at(row), out),
                    ColumnData::StrL(strings) => self.push_text(strl_bytes(&strings[row]), out),
                    numbers => {
                        let number = numbers.get_num(row).expect("valid numeric row");
                        self.push_number(column, number, out);
                    }
                }
            }
            out.push(b'\n');
        }
    }

    /// A string or a value label, in quotes where the text would otherwise end a cell.
    fn push_text(&self, text: &[u8], out: &mut Vec<u8>) {
        let delimiter = self.options.delimiter;
        let needs_quotes = |&b: &u8| b == delimiter || b == b'"' || b == b'\n' || b == b'\r';
        if !self.options.quote && !text.iter().any(needs_quotes) {
            out.extend_from_slice(text);
            return;
        }
        out.push(b'"');
        for &b in text {
            if b == b'"' {
                out.push(b'"');
            }
            out.push(b);
        }
        out.push(b'"');
    }

    fn push_number(&self, column: &ExportColumn<'_>, number: StataNum, out: &mut Vec<u8>) {
        let has_labels = column.labels.is_some() || column.raw_labels.is_some();
        match number {
            StataNum::Missing(StataMissing::Dot) => {}
            StataNum::Missing(tag) => {
                match label_key(number)
                    .filter(|_| has_labels)
                    .and_then(|k| column.label(k))
                {
                    Some(label) => self.push_text(label, out),
                    None => out.extend_from_slice(tag.as_str().as_bytes()),
                }
            }
            StataNum::Finite(v) => {
                let key = v as i32;
                if has_labels
                    && f64::from(key) == v
                    && let Some(label) = column.label(key)
                {
                    self.push_text(label, out);
                    return;
                }
                let shown = (column.format.as_ref()).and_then(|f| format_parsed(number, f));
                match shown {
                    Some(text) => out.extend_from_slice(text.trim().as_bytes()),
                    None => push_plain_number(v, column.storage, out),
                }
            }
        }
    }
}

/// Blocks of text that several threads make while one of them at a time writes those that are ready.
struct Blocks<'a, 'w> {
    n_blocks: usize,
    /// How many blocks may be made or wait to be written at once.
    at_once: usize,
    progress: Mutex<Progress<'a, 'w>>,
    changed: Condvar,
}

struct Progress<'a, 'w> {
    /// The next block to make.
    next: usize,
    /// The blocks written so far.
    written: usize,
    made: BTreeMap<usize, Vec<u8>>,
    /// Memory of blocks that were written.
    unused: Vec<Vec<u8>>,
    /// `None` while a thread writes.
    write: Option<&'a mut WriteBytes<'w>>,
    result: Result<(), SessionError>,
}

impl<'a, 'w> Blocks<'a, 'w> {
    fn new(n_blocks: usize, at_once: usize, write: &'a mut WriteBytes<'w>) -> Self {
        Self {
            n_blocks,
            at_once,
            progress: Mutex::new(Progress {
                next: 0,
                written: 0,
                made: BTreeMap::new(),
                unused: Vec::new(),
                write: Some(write),
                result: Ok(()),
            }),
            changed: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Progress<'a, 'w>> {
        (self.progress.lock()).unwrap_or_else(PoisonError::into_inner)
    }

    /// What each thread does until all blocks are written or one of the threads fails.
    fn work(&self, cancel: &CancelToken, make: impl Fn(usize, &mut Vec<u8>)) {
        let _stop = StopOnPanic(self);
        let mut progress = self.lock();
        while progress.result.is_ok() && progress.written < self.n_blocks {
            let block = progress.written;
            if progress.made.contains_key(&block)
                && let Some(write) = progress.write.take()
            {
                let text = progress.made.remove(&block).unwrap_or_default();
                drop(progress);
                let result = write(&text);
                progress = self.lock();
                progress.write = Some(write);
                progress.written += 1;
                progress.unused.push(text);
                if result.is_err() {
                    progress.result = result;
                }
            } else if progress.next < self.n_blocks.min(block + self.at_once) {
                let block = progress.next;
                progress.next += 1;
                let mut text = progress.unused.pop().unwrap_or_default();
                drop(progress);
                let result = cancel.check();
                if result.is_ok() {
                    text.clear();
                    make(block, &mut text);
                }
                progress = self.lock();
                progress.made.insert(block, text);
                if result.is_err() {
                    progress.result = result;
                }
            } else {
                let waited = self.changed.wait(progress);
                progress = waited.unwrap_or_else(PoisonError::into_inner);
                continue;
            }
            self.changed.notify_all();
        }
    }
}

/// Without this the other threads would wait forever for the block of a thread that panics.
struct StopOnPanic<'b, 'a, 'w>(&'b Blocks<'a, 'w>);

impl Drop for StopOnPanic<'_, '_, '_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.lock().result = Err(SessionError::runtime(9, "export delimited failed"));
            self.0.changed.notify_all();
        }
    }
}

impl ExportColumn<'_> {
    fn label(&self, key: i32) -> Option<&[u8]> {
        let raw = self.raw_labels.and_then(|labels| labels.get(&key));
        raw.map(Vec::as_slice)
            .or_else(|| Some(self.labels?.get(&key)?.as_bytes()))
    }
}

fn strl_bytes(value: &StrLValue) -> &[u8] {
    match value {
        StrLValue::Text(text) => text.as_bytes(),
        StrLValue::Binary(bytes) => bytes,
    }
}

/// A finite number without `datafmt`, by the storage-type precision rules of live StataNow/SE 19.5:
/// - `byte` / `int` / `long`: exact integer (`-4`, `1000`, `1000000`).
/// - `float`: `f32` precision — scientific `%.7e` outside `[1e-5, 1e16)`, exact integer for
///   `[1e7, 1e16)` (every `f32 >= 2^23` is an exact integer), and 8 significant digits rounded
///   half-away-from-zero otherwise with leading `0.` stripped (`.1`, `.33333334`, `.00024414063`).
/// - `double`: Stata's `%18.0g` trimmed — scientific `%.11e` (or `%.10e` when `|v| >= 1e100` or
///   `|v| < 1e-99`, chosen from the unrounded magnitude just like Stata 19.5) outside `[1e-5, 1e16)`,
///   and `%18.0g` fixed notation (exact half-away-from-zero, 16 decimals in `[1e-5, 1)`, 17-char
///   width in `[1, 1e16)`) inside `[1e-5, 1e16)`.
fn push_plain_number(v: f64, storage: StataStorageType, out: &mut Vec<u8>) {
    let is_float = storage == StataStorageType::Float;
    let v = if is_float { f64::from(v as f32) } else { v };
    let abs = v.abs();
    // Whole numbers of up to 16 digits. A `float` below 1e7 is one of at most 7 digits.
    if abs < 9_007_199_254_740_992.0 && v as i64 as f64 == v {
        push_integer(v as i64, out);
        return;
    }
    if v < 0.0 {
        out.push(b'-');
    }
    let is_fixed = (1e-5..1e16).contains(&abs);
    if is_float && !(is_fixed && abs >= 1e7) {
        let (digits, exp) = round_half_away(abs, 8);
        if is_fixed {
            push_decimal(digits, (7 - exp) as usize, out);
        } else {
            push_scientific(digits, 8, exp, out);
        }
    } else if !is_fixed {
        let sig = if (1e-99..1e100).contains(&abs) {
            12
        } else {
            11
        };
        let (digits, exp) = round_half_away(abs, sig);
        push_scientific(digits, sig, exp, out);
    } else if let Some((number, exp)) = nineteen_digits(abs).filter(|_| abs < 1e15) {
        // 16 digits, or below 1 as many as 16 decimals have room for. Rounded from the 19 digits, as
        // `%18.0g` does it.
        let digits = if exp < 0 { 17 + exp } else { 16 };
        let unit = POWERS[(19 - digits) as usize];
        let kept = number / unit + u64::from(number % unit >= unit / 2);
        push_decimal(kept, (digits - 1 - exp) as usize, out);
    } else {
        push_general_18(abs, out);
    }
}

/// `%18.0g` of a positive number.
fn push_general_18(abs: f64, out: &mut Vec<u8>) {
    use crate::runtime::expr_ext::{NumericKind, write_display_trimmed};
    const GENERAL_18: DisplayFormat = DisplayFormat::Numeric {
        kind: NumericKind::General,
        width: 18,
        decimals: 0,
        comma: false,
        euro_comma: false,
        left: false,
        zero_pad: false,
    };
    let mut text = String::with_capacity(24);
    write_display_trimmed(&mut text, &GENERAL_18, abs);
    out.extend_from_slice(text.as_bytes());
}

fn push_integer(v: i64, out: &mut Vec<u8>) {
    if v < 0 {
        out.push(b'-');
    }
    push_digits(v.unsigned_abs(), 1, out);
}

/// `number` with zeros in front if it has fewer than `width` digits.
#[inline]
fn push_digits(mut number: u64, width: usize, out: &mut Vec<u8>) {
    const LEN: usize = 20;
    const PAIRS: [[u8; 2]; 100] = {
        let mut pairs = [[0; 2]; 100];
        let mut i = 0;
        while i < 100 {
            pairs[i] = [b'0' + (i / 10) as u8, b'0' + (i % 10) as u8];
            i += 1;
        }
        pairs
    };
    // The digits end in the middle.
    let mut text = [b'0'; 2 * LEN];
    let mut at = LEN;
    while number >= 10 {
        at -= 2;
        text[at..at + 2].copy_from_slice(&PAIRS[(number % 100) as usize]);
        number /= 100;
    }
    if number > 0 {
        at -= 1;
        text[at] = b'0' + number as u8;
    }
    at = at.min(LEN - width);
    // To copy a fixed number of bytes takes less time than to copy only the digits.
    out.extend_from_slice(&text[at..at + LEN]);
    out.truncate(out.len() - at);
}

/// `digits / 10^decimals` without zeros at the end and without a `0` before the point.
#[inline]
fn push_decimal(digits: u64, mut decimals: usize, out: &mut Vec<u8>) {
    let scale = POWERS[decimals];
    let (whole, mut fraction) = (digits / scale, digits % scale);
    if whole > 0 {
        push_digits(whole, 1, out);
    }
    if fraction == 0 {
        return;
    }
    for (zeros, power) in [(8, 100_000_000), (4, 10_000), (2, 100), (1, 10)] {
        if fraction.is_multiple_of(power) {
            fraction /= power;
            decimals -= zeros;
        }
    }
    out.push(b'.');
    push_digits(fraction, decimals, out);
}

/// `d.ddde+XX` from `sig` digits.
fn push_scientific(digits: u64, sig: usize, exp: i32, out: &mut Vec<u8>) {
    let first = POWERS[sig - 1];
    push_digits(digits / first, 1, out);
    out.push(b'.');
    push_digits(digits % first, sig - 1, out);
    out.extend_from_slice(if exp < 0 { b"e-" } else { b"e+" });
    push_digits(u64::from(exp.unsigned_abs()), 2, out);
}

/// `abs > 0` rounded to `sig <= 12` significant digits by Stata's round-half-away-from-zero rule: the
/// digits as one number, and the power of ten of the first one.
fn round_half_away(abs: f64, sig: usize) -> (u64, i32) {
    let limit = POWERS[sig];
    let carry = |digits: u64, exp: i32| match digits == limit {
        true => (digits / 10, exp + 1),
        false => (digits, exp),
    };
    if let Some((number, exp)) = nineteen_digits(abs) {
        let unit = POWERS[19 - sig];
        let (digits, rest) = (number / unit, number % unit);
        // 19 digits on the midpoint may stand for a number beside it.
        if rest != unit / 2 {
            return carry(digits + u64::from(rest > unit / 2), exp);
        }
    }
    let (digits, exp) = round_by_text(abs, sig);
    carry(digits, exp)
}

/// [`round_half_away`] from 25 significant decimal digits, well past `f64`'s 53-bit precision, which
/// avoid any binary-to-decimal double-rounding at the half-way midpoint. The digits may be `10^sig`.
fn round_by_text(abs: f64, sig: usize) -> (u64, i32) {
    let text = format!("{abs:.24e}");
    let (mantissa, exp) = text.split_once('e').unwrap_or((&text, "0"));
    let mut numerals = mantissa.bytes().filter(u8::is_ascii_digit);
    let digits = (numerals.by_ref().take(sig)).fold(0, |n, b| n * 10 + u64::from(b - b'0'));
    let round_up = numerals.next().is_some_and(|b| b >= b'5');
    (digits + u64::from(round_up), exp.parse().unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers of every size, with few digits and with many.
    fn numbers() -> impl Iterator<Item = f64> {
        let mut state = 7_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let random = (0..8_000).flat_map(move |i| {
            let (a, b) = (next(), next());
            let whole = (a % 10_u64.pow((b % 17) as u32 + 1)) as f64;
            let ulps = f64::from_bits((whole / 100.0).to_bits() + b % 3);
            [
                f64::from_bits(a),
                whole / 10_f64.powi((b >> 8) as i32 % 24),
                (whole + 0.5) / 2_f64.powi(i % 50),
                ulps,
                f64::from(whole as f32 / 1e3),
            ]
        });
        let edges = [
            1e-5,
            9.999_999_999_999_999e-6,
            1e15,
            1e16,
            1e100,
            1e-99,
            0.999_999_95,
            9_999_999.5,
            9_007_199_254_740_991.0,
        ];
        edges
            .into_iter()
            .chain(random)
            .filter(|v| v.is_finite() && *v != 0.0)
            .map(f64::abs)
    }

    fn plain(v: f64, storage: StataStorageType) -> String {
        let mut out = Vec::new();
        push_plain_number(v, storage, &mut out);
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn fast_doubles_are_the_general_format() {
        for v in numbers().filter(|v| (1e-5..1e16).contains(v)) {
            let mut general = Vec::new();
            push_general_18(v, &mut general);
            let general = String::from_utf8(general).unwrap();
            assert_eq!(plain(v, StataStorageType::Double), general, "{v:e}");
            assert_eq!(plain(-v, StataStorageType::Double), format!("-{general}"));
        }
    }

    #[test]
    fn rounding_from_nineteen_digits_is_exact() {
        for v in numbers() {
            for sig in [8, 11, 12] {
                let (digits, exp) = round_half_away(v, sig);
                let (exact, exact_exp) = round_by_text(v, sig);
                let whole = exact == 10_u64.pow(sig as u32);
                let exact = if whole {
                    (exact / 10, exact_exp + 1)
                } else {
                    (exact, exact_exp)
                };
                assert_eq!((digits, exp), exact, "{v:e} to {sig} digits");
            }
        }
    }

    #[test]
    fn plain_numbers_by_type() {
        for (v, storage, text) in [
            (-4.0, StataStorageType::Byte, "-4"),
            (0.1, StataStorageType::Float, ".1"),
            (1.0 / 3.0, StataStorageType::Float, ".33333334"),
            (0.000_244_140_625, StataStorageType::Float, ".00024414063"),
            (1.234_567_8e-7, StataStorageType::Float, "1.2345679e-07"),
            (123_456_789.0, StataStorageType::Float, "123456792"),
            (1e20, StataStorageType::Float, "1.0000000e+20"),
            (0.1, StataStorageType::Double, ".1"),
            (1.0 / 3.0, StataStorageType::Double, ".3333333333333333"),
            (-1234.5, StataStorageType::Double, "-1234.5"),
            (1e16, StataStorageType::Double, "1.00000000000e+16"),
            (1e-6, StataStorageType::Double, "1.00000000000e-06"),
            (1.5e100, StataStorageType::Double, "1.5000000000e+100"),
        ] {
            assert_eq!(plain(v, storage), text);
        }
    }

    fn table_of(n: usize) -> StataDataset {
        let mut data = StataDataset::with_obs(n);
        let numbers = ColumnData::from_finite_doubles((0..n).map(|i| i as f64 / 7.0));
        data.add_variable(StataVariable::new("x", numbers)).unwrap();
        data
    }

    fn export(
        data: &StataDataset,
        threads: usize,
        cancel: &CancelToken,
    ) -> Result<Vec<u8>, SessionError> {
        let options = ExportOptions {
            delimiter: b',',
            quote: false,
            nolabel: false,
            datafmt: false,
        };
        let vars: Vec<_> = data.variables().iter().collect();
        let mask: Vec<bool> = (0..data.n_obs()).map(|row| row % 5 != 1).collect();
        let mut bytes = Vec::new();
        ExportTable::new(data, &vars, options).write_rows(
            b"x\n",
            &mask,
            threads,
            cancel,
            &mut |block| {
                bytes.extend_from_slice(block);
                Ok(())
            },
        )?;
        Ok(bytes)
    }

    #[test]
    fn blocks_are_written_in_order_and_stop_at_a_break() {
        let data = table_of(70_000);
        let rows: String = (0..70_000)
            .filter(|row| row % 5 != 1)
            .map(|row| plain(f64::from(row) / 7.0, StataStorageType::Double) + "\n")
            .collect();
        let expected = format!("x\n{rows}");
        let cancel = CancelToken::new();
        assert_eq!(export(&table_of(0), 2, &cancel).unwrap(), b"x\n");
        for threads in [1, 2, 8] {
            assert!(export(&data, threads, &cancel).unwrap() == expected.as_bytes());
        }
        cancel.cancel();
        assert!(export(&data, 4, &cancel).is_err());
    }
}
