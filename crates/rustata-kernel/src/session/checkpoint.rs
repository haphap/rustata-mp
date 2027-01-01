//! The parts of a [`SessionCheckpoint`](super::SessionCheckpoint).
//!
//! The browser engine exports a checkpoint after every command, so nothing large must be in it
//! that the command left alone: a checkpoint names the data it covers and the large results
//! ([`large`]), and the bytes behind a name are exported once.
//!
//! Small data are one part. In larger ones most commands change a label, the estimation sample or
//! a single variable, so the cells have parts of their own there, a bundle of variables in each.

mod digest;
mod large;

use std::collections::BTreeMap;
use std::io::{self, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::SessionError;
use crate::dataset::{ColumnData, StataDataset, StataStorageType, StataVariable, dta_io};
use digest::digest;
pub use large::LargeValues;
pub(super) use large::small_matrices;

/// One dataset of a [`SessionCheckpoint`](super::SessionCheckpoint).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetCheckpoint {
    /// Names the contents: the session's incarnation and the
    /// [`DatasetEpochs::data`](crate::dataset::DatasetEpochs::data) token. Every mutator renews
    /// that token and it is unique in the process, so one name never stands for two contents.
    pub part: String,
    /// Not in the part: `mark_clean` and `mark_dirty` do not renew the token.
    pub dirty: bool,
    /// The parts with the cells, in the order of the variables. Empty: they are in `part` as well.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cells: Vec<String>,
}

impl DatasetCheckpoint {
    /// The names for `dataset` in the session `incarnation`.
    pub(super) fn new(incarnation: &str, dataset: &StataDataset) -> Self {
        let name = |bundle| bundle_name(incarnation, bundle);
        Self {
            part: dataset_name(incarnation, dataset),
            dirty: dataset.is_dirty(),
            cells: bundles(dataset).into_iter().map(name).collect(),
        }
    }

    pub(super) fn parts(&self) -> impl Iterator<Item = &String> {
        std::iter::once(&self.part).chain(&self.cells)
    }
}

fn dataset_name(incarnation: &str, dataset: &StataDataset) -> String {
    format!("{incarnation}/{}", dataset.epochs().data())
}

/// Tokens of the exact cells: unique in the process, like those of a dataset.
fn bundle_name(incarnation: &str, bundle: &[StataVariable]) -> String {
    let cells = |var: &StataVariable| (var.cells_epoch(), var.storage_type());
    let cells: Vec<_> = bundle.iter().map(cells).collect();
    let digest = digest(&cells).expect("numbers and types have a serialized form");
    format!("{incarnation}/cells/{digest}")
}

/// The bytes of `part`, if it is one of `dataset`.
pub(super) fn export_part(
    incarnation: &str,
    dataset: &StataDataset,
    part: &str,
) -> Option<Result<Vec<u8>, SessionError>> {
    let bundles = bundles(dataset);
    if part == dataset_name(incarnation, dataset) {
        return Some(if bundles.is_empty() {
            encode_part(dataset)
        } else {
            encode_outline(part, dataset)
        });
    }
    let bundle = bundles.into_iter();
    let bundle = { bundle }.find(|bundle| bundle_name(incarnation, bundle) == part)?;
    Some(encode_cells(part, bundle, dataset.n_obs()))
}

/// Parts of large data and large results say their own name, so that contents kept under another
/// name are rejected. To make the digest of a large value again would take a tenth to a quarter of
/// the time it takes to load.
fn named(expected: &str, found: &str) -> Result<(), SessionError> {
    if found == expected {
        Ok(())
    } else {
        Err(damaged())
    }
}

/// Cells of this size and more have parts of their own.
const LARGE_CELLS: usize = 1 << 20;

/// `cells` never has many more parts than this.
const MOST_BUNDLES: usize = 32;

/// The variables, a part for each slice. None if the data are small enough for a single part.
fn bundles(dataset: &StataDataset) -> Vec<&[StataVariable]> {
    let total = cell_bytes(dataset);
    if total < LARGE_CELLS {
        return Vec::new();
    }
    // A power of two: a new variable seldom moves the limits, and so the other parts stay.
    let least = (total / MOST_BUNDLES).next_power_of_two().max(LARGE_CELLS);
    let size = |var| cell_width(var).saturating_mul(dataset.n_obs());
    let mut bundles = Vec::new();
    let mut rest = dataset.variables();
    while !rest.is_empty() {
        let (bundle, others) = rest.split_at(first_bundle(rest.iter().map(size), least));
        bundles.push(bundle);
        rest = others;
    }
    bundles
}

/// How many of `sizes` come to `least` together, or all.
fn first_bundle(sizes: impl ExactSizeIterator<Item = usize>, least: usize) -> usize {
    let all = sizes.len();
    let mut total = 0_usize;
    let last = { sizes }.position(|size| {
        total = total.saturating_add(size);
        total >= least
    });
    last.map_or(all, |last| last + 1)
}

/// What a part holds that a `.dta` image cannot: `e(sample)` and the tri-state stored `_est_*`
/// masks.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PartTail {
    active_sample: Option<Vec<bool>>,
    stored_samples: BTreeMap<String, Vec<Option<bool>>>,
}

/// What the part of a dataset without its cells holds beside a `.dta` image without rows.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct OutlineTail {
    /// The name of the part: see [`named`].
    part: String,
    n_obs: usize,
    active_sample: Option<Mask>,
    stored_samples: BTreeMap<String, StoredMask>,
}

#[derive(Serialize, Deserialize)]
struct StoredMask {
    ones: Mask,
    missing: Option<Mask>,
}

/// One hexadecimal digit for four rows: JSON takes five bytes for each `true`.
#[derive(Serialize, Deserialize)]
struct Mask(String);

impl Mask {
    fn new(rows: &[bool]) -> Self {
        let digit = |four: &[bool]| {
            let bits = four
                .iter()
                .rfold(0, |bits, &row| bits << 1 | u32::from(row));
            char::from_digit(bits, 16).expect("four bits")
        };
        Self(rows.chunks(4).map(digit).collect())
    }

    fn rows(&self, n_obs: usize) -> Option<Vec<bool>> {
        let digits: Option<Vec<u32>> = self.0.chars().map(|digit| digit.to_digit(16)).collect();
        let digits = digits.filter(|digits| digits.len() == n_obs.div_ceil(4))?;
        Some(
            (0..n_obs)
                .map(|row| digits[row / 4] >> (row % 4) & 1 == 1)
                .collect(),
        )
    }
}

/// A growing byte buffer that reports exhausted memory as an error. `Vec` aborts instead, and in
/// a browser that ends the engine together with the session the checkpoint is there to protect.
#[derive(Default)]
struct PartBuffer {
    bytes: Vec<u8>,
    pos: usize,
}

impl PartBuffer {
    fn try_reserve(&mut self, additional: usize) -> io::Result<()> {
        self.bytes
            .try_reserve_exact(additional)
            .map_err(|_| io::ErrorKind::OutOfMemory.into())
    }
}

impl Write for PartBuffer {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let (over, rest) = buf.split_at(buf.len().min(self.bytes.len() - self.pos));
        self.bytes[self.pos..self.pos + over.len()].copy_from_slice(over);
        if rest.len() > self.bytes.capacity() - self.bytes.len() {
            self.try_reserve(rest.len().max(self.bytes.len() / 2))?;
        }
        self.bytes.extend_from_slice(rest);
        self.pos += buf.len();
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Seek for PartBuffer {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let target = match to {
            SeekFrom::Start(at) => i128::from(at),
            SeekFrom::End(by) => self.bytes.len() as i128 + i128::from(by),
            SeekFrom::Current(by) => self.pos as i128 + i128::from(by),
        };
        self.pos = usize::try_from(target)
            .ok()
            .filter(|&at| at <= self.bytes.len())
            .ok_or(io::ErrorKind::InvalidInput)?;
        Ok(self.pos as u64)
    }
}

/// Bytes a cell of `var` takes in a `.dta` file, the contents of a `strL` aside.
fn cell_width(var: &StataVariable) -> usize {
    match var.storage_type() {
        StataStorageType::Byte => 1,
        StataStorageType::Int => 2,
        StataStorageType::Long | StataStorageType::Float => 4,
        StataStorageType::Double | StataStorageType::StrL => 8,
        StataStorageType::Str(width) => usize::from(width),
    }
}

fn cell_bytes(dataset: &StataDataset) -> usize {
    let row: usize = dataset.variables().iter().map(cell_width).sum();
    row.saturating_mul(dataset.n_obs())
}

fn dta_name() -> &'static Path {
    Path::new("__checkpoint.dta")
}

fn failed(err: io::Error) -> SessionError {
    SessionError::IoError {
        message: format!("cannot save the session: {err}"),
        rc: 603,
    }
}

fn damaged() -> SessionError {
    SessionError::IoError {
        message: "the saved session is damaged".to_string(),
        rc: 603,
    }
}

/// Encode data that are a single part.
fn encode_part(dataset: &StataDataset) -> Result<Vec<u8>, SessionError> {
    let tail = PartTail {
        active_sample: dataset.active_sample().map(<[bool]>::to_vec),
        stored_samples: dataset
            .stored_samples()
            .keys()
            .filter_map(|name| Some((name.clone(), dataset.stored_sample_tristate(name)?)))
            .collect(),
    };
    encode(dataset, &tail)
}

/// Encode all of `dataset` but its cells.
fn encode_outline(part: &str, dataset: &StataDataset) -> Result<Vec<u8>, SessionError> {
    let stored = |(name, ones): (&String, &Vec<bool>)| {
        let missing = dataset.stored_sample_missing(name).map(Mask::new);
        let ones = Mask::new(ones);
        (name.clone(), StoredMask { ones, missing })
    };
    let tail = OutlineTail {
        part: part.to_string(),
        n_obs: dataset.n_obs(),
        active_sample: dataset.active_sample().map(Mask::new),
        stored_samples: dataset.stored_samples().iter().map(stored).collect(),
    };
    encode(&dataset.without_rows(), &tail)
}

/// Encode the cells of some variables. The names of these are not in the part: `rename` leaves the
/// cells alone.
fn encode_cells(
    part: &str,
    bundle: &[StataVariable],
    n_obs: usize,
) -> Result<Vec<u8>, SessionError> {
    let mut cells = StataDataset::with_obs(n_obs);
    for (i, var) in bundle.iter().enumerate() {
        cells.add_variable(StataVariable::with_arc(format!("v{i}"), var.data_arc()))?;
    }
    encode(&cells, &part)
}

/// The `.dta` image, `tail` as JSON, and the length of that JSON (`u64`, little endian).
fn encode(dataset: &StataDataset, tail: &impl Serialize) -> Result<Vec<u8>, SessionError> {
    let tail = serde_json::to_vec(tail).map_err(|err| failed(err.into()))?;
    let mut out = PartBuffer::default();
    // One allocation for the cells and the usual metadata: a buffer that doubles as it grows holds
    // the data three times at its last step.
    let expected = cell_bytes(dataset).saturating_add(tail.len() + 64 * 1024);
    out.try_reserve(expected).map_err(failed)?;
    dta_io::write_dta_v118_to_writer(dataset, &mut out, dta_name(), 1)?;
    out.pos = out.bytes.len();
    out.write_all(&tail).map_err(failed)?;
    out.write_all(&(tail.len() as u64).to_le_bytes())
        .map_err(failed)?;
    Ok(out.bytes)
}

/// Loads datasets, each part once: after `preserve`, the current and the preserved data have the
/// same parts until a change.
#[derive(Default)]
pub(super) struct Datasets {
    /// By their `part` and `cells`.
    whole: BTreeMap<(String, Vec<String>), StataDataset>,
    cells: BTreeMap<String, Vec<Arc<ColumnData>>>,
}

impl Datasets {
    pub(super) fn load(
        &mut self,
        saved: DatasetCheckpoint,
        load_part: &mut impl FnMut(&str) -> Result<Vec<u8>, SessionError>,
    ) -> Result<StataDataset, SessionError> {
        let names = (saved.part, saved.cells);
        let mut dataset = match self.whole.get(&names) {
            Some(dataset) => dataset.clone(),
            None => {
                let (part, cells) = &names;
                let bytes = load_part(part)?;
                let dataset = if cells.is_empty() {
                    decode_part(&bytes)?
                } else {
                    let mut columns = Vec::new();
                    for part in cells {
                        if !self.cells.contains_key(part) {
                            let cells = decode_cells(part, &load_part(part)?)?;
                            self.cells.insert(part.clone(), cells);
                        }
                        columns.extend_from_slice(&self.cells[part]);
                    }
                    decode_outline(part, &bytes, columns)?
                };
                self.whole.insert(names, dataset.clone());
                dataset
            }
        };
        if saved.dirty {
            dataset.mark_dirty();
        } else {
            dataset.mark_clean();
        }
        Ok(dataset)
    }
}

fn decode_cells(part: &str, bytes: &[u8]) -> Result<Vec<Arc<ColumnData>>, SessionError> {
    let (cells, name): (_, String) = decode(bytes)?;
    named(part, &name)?;
    Ok(cells
        .variables()
        .iter()
        .map(StataVariable::data_arc)
        .collect())
}

/// Rebuild the dataset [`encode_outline`] encoded.
fn decode_outline(
    part: &str,
    bytes: &[u8],
    columns: Vec<Arc<ColumnData>>,
) -> Result<StataDataset, SessionError> {
    let (outline, tail): (_, OutlineTail) = decode(bytes)?;
    named(part, &tail.part)?;
    let n_obs = tail.n_obs;
    let mut dataset = outline.with_cells(n_obs, columns).ok_or_else(damaged)?;
    let rows = |mask: &Mask| mask.rows(n_obs).ok_or_else(damaged);
    if let Some(sample) = &tail.active_sample {
        dataset.set_active_sample(Some(rows(sample)?))?;
    }
    for (name, mask) in &tail.stored_samples {
        let mut stored: Vec<_> = rows(&mask.ones)?.into_iter().map(Some).collect();
        if let Some(missing) = &mask.missing {
            let missing = rows(missing)?;
            let cells = stored
                .iter_mut()
                .zip(missing)
                .filter(|(_, missing)| *missing);
            cells.for_each(|(cell, _)| *cell = None);
        }
        dataset.set_stored_sample_tristate(name, &stored)?;
    }
    Ok(dataset)
}

/// Rebuild the dataset [`encode_part`] encoded.
fn decode_part(bytes: &[u8]) -> Result<StataDataset, SessionError> {
    let (mut dataset, tail): (_, PartTail) = decode(bytes)?;
    if let Some(sample) = tail.active_sample {
        dataset.set_active_sample(Some(sample))?;
    }
    for (name, mask) in tail.stored_samples {
        dataset.set_stored_sample_tristate(name, &mask)?;
    }
    Ok(dataset)
}

/// What [`encode`] got, but for what a `.dta` file cannot hold.
fn decode<T: for<'de> Deserialize<'de>>(bytes: &[u8]) -> Result<(StataDataset, T), SessionError> {
    let (rest, tail_len) = bytes.split_last_chunk::<8>().ok_or_else(damaged)?;
    let dta_len = usize::try_from(u64::from_le_bytes(*tail_len))
        .ok()
        .and_then(|len| rest.len().checked_sub(len))
        .ok_or_else(damaged)?;
    let (dta, tail) = rest.split_at(dta_len);
    let tail = serde_json::from_slice(tail).map_err(|_| damaged())?;
    Ok((dta_io::read_dta_bytes(dta, dta_name())?, tail))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::dataset::{StataNum, StataValue};
    use crate::session::incarnation_id;

    #[test]
    fn the_buffer_overwrites_and_grows_like_a_file() {
        let mut out = PartBuffer::default();
        out.write_all(b"<map>0000</map>").unwrap();
        out.seek(SeekFrom::Start(5)).unwrap();
        out.write_all(b"1234").unwrap();
        assert_eq!(out.stream_position().unwrap(), 9);
        out.seek(SeekFrom::End(-2)).unwrap();
        out.write_all(b"p>tail").unwrap();
        assert_eq!(out.bytes, b"<map>1234</map>tail");
        assert!(out.seek(SeekFrom::Current(1)).is_err());
        assert!(out.seek(SeekFrom::Start(20)).is_err());
    }

    /// Data with `n` rows and variables of all types.
    fn data(n: usize) -> StataDataset {
        let mut ds = StataDataset::with_obs(n);
        for (i, storage_type) in [
            StataStorageType::Byte,
            StataStorageType::Int,
            StataStorageType::Long,
            StataStorageType::Float,
            StataStorageType::Double,
            StataStorageType::Str(300),
            StataStorageType::StrL,
        ]
        .into_iter()
        .enumerate()
        {
            let cells = ColumnData::empty_of_type(storage_type, n);
            ds.add_variable(StataVariable::new(format!("x{i}"), cells))
                .unwrap();
        }
        ds.set_sort_keys(vec!["x4".to_string(), "x0".to_string()]);
        ds.set_active_sample(Some((0..n).map(|row| row % 3 == 0).collect()))
            .unwrap();
        let states = [None, Some(true), Some(false), Some(true), Some(true)];
        let mask: Vec<_> = (0..n).map(|row| states[row % 5]).collect();
        ds.set_stored_sample_tristate("_est_a", &mask).unwrap();
        ds.set_stored_sample("_est_b", vec![true; n]).unwrap();
        ds
    }

    fn save(ds: &StataDataset) -> (DatasetCheckpoint, BTreeMap<String, Vec<u8>>) {
        let saved = DatasetCheckpoint::new("s", ds);
        let bytes = |part: &String| (part.clone(), export_part("s", ds, part).unwrap().unwrap());
        let parts = saved.parts().map(bytes).collect();
        (saved, parts)
    }

    #[test]
    fn data_of_all_sizes_come_back() {
        for n in [0, 1, 2, 3, 3_290, 3_291, 3_292, 3_293, 20_001] {
            let ds = data(n);
            let (saved, parts) = save(&ds);
            assert_eq!(saved.cells.is_empty(), n * 327 < LARGE_CELLS, "{n}");
            let mut asked = Vec::new();
            let load = &mut |part: &str| {
                asked.push(part.to_string());
                Ok(parts[part].clone())
            };
            let back = Datasets::default().load(saved, load).unwrap();
            assert_eq!(back, ds, "{n}");
            assert_eq!(asked.len(), parts.len());
            // As earlier versions kept data of any size.
            let mut whole = decode_part(&encode_part(&ds).unwrap()).unwrap();
            whole.mark_dirty();
            assert_eq!(whole, ds, "{n}");
        }
    }

    #[test]
    fn a_new_variable_leaves_the_other_cells_alone() {
        let mut ds = StataDataset::with_obs(20_000);
        let mut before: Vec<String> = Vec::new();
        for i in 0..400 {
            let cells = ColumnData::empty_of_type(StataStorageType::Double, 20_000);
            ds.add_variable(StataVariable::new(format!("x{i}"), cells))
                .unwrap();
            let now = DatasetCheckpoint::new("s", &ds).cells;
            assert!(now.len() <= 2 * MOST_BUNDLES, "{i}: {}", now.len());
            let new = now.iter().filter(|part| !before.contains(part)).count();
            assert!(new <= 1 || i == 6 || new == now.len(), "{i}: {new}");
            before = now;
        }
    }

    /// In a browser, 32 bits hold the sizes.
    #[test]
    fn sizes_of_bundles_do_not_wrap() {
        let huge = usize::MAX - 7;
        for (sizes, least, bundle) in [
            (&[8, 8, 8][..], 16, 2),
            (&[8, 8, 8], 100, 3),
            (&[8, huge, 8], 100, 2),
            (&[huge, huge, 8], usize::MAX, 2),
            (&[], 1, 0),
        ] {
            assert_eq!(first_bundle(sizes.iter().copied(), least), bundle);
        }
    }

    /// A copy whose list of cells is lost must not become data without rows.
    #[test]
    fn an_outline_does_not_pass_for_small_data() {
        // Without samples, whose form differs as well.
        let mut ds = data(3_300);
        ds.set_active_sample(None).unwrap();
        ds.clear_stored_samples();
        let (mut saved, parts) = save(&ds);
        let mut load = |part: &str| Ok(parts[part].clone());
        let loaded = Datasets::default().load(saved.clone(), &mut load).unwrap();
        assert_eq!(loaded, ds);
        saved.cells.clear();
        assert!(Datasets::default().load(saved, &mut load).is_err());
    }

    /// Two datasets of a copy with one name: only with the same cells are they the same.
    #[test]
    fn datasets_are_the_same_only_with_their_cells() {
        let (saved, parts) = save(&data(3_300));
        let mut datasets = Datasets::default();
        let mut asked = 0;
        let mut load = |part: &str| {
            asked += 1;
            parts.get(part).cloned().ok_or_else(damaged)
        };
        datasets.load(saved.clone(), &mut load).unwrap();
        datasets.load(saved.clone(), &mut load).unwrap();
        let mut other = saved.clone();
        other.cells[0] = "s/cells/lost".to_string();
        assert!(datasets.load(other, &mut load).is_err());
        let mut fewer = saved;
        fewer.cells.clear();
        assert!(datasets.load(fewer, &mut load).is_err());
        assert_eq!(asked, parts.len() + 3, "the first two are asked for once");
    }

    #[test]
    fn contents_under_another_name_are_rejected() {
        // Two bundles, and two datasets, of the same types.
        let alike = |seed: f64| {
            let mut ds = StataDataset::with_obs(70_000);
            for i in 0..5 {
                let mut cells = ColumnData::empty_of_type(StataStorageType::Double, 70_000);
                let value = StataValue::Numeric(StataNum::Finite(seed + f64::from(i)));
                cells.set_value(0, value).unwrap();
                ds.add_variable(StataVariable::new(format!("x{i}"), cells))
                    .unwrap();
            }
            ds
        };
        let (saved, parts) = save(&alike(1.0));
        let (others, other_parts) = save(&alike(100.0));
        assert_eq!(saved.cells.len(), 3);
        let load = |parts: &BTreeMap<String, Vec<u8>>| {
            Datasets::default().load(saved.clone(), &mut |part| Ok(parts[part].clone()))
        };
        assert!(load(&parts).is_ok());
        let mut swapped = parts.clone();
        swapped.insert(saved.cells[0].clone(), parts[&saved.cells[1]].clone());
        assert!(load(&swapped).is_err());
        let mut mixed = parts.clone();
        mixed.insert(saved.part.clone(), other_parts[&others.part].clone());
        assert!(load(&mixed).is_err());
    }

    /// The counter starts again in every worker, and the clock may stand still.
    #[test]
    fn sessions_of_one_moment_have_names_of_their_own() {
        let names: BTreeSet<_> = (0..100).map(|_| incarnation_id("s", 1, 0)).collect();
        assert_eq!(names.len(), 100);
    }

    /// The outline says how many rows there are, and the cells must agree.
    #[test]
    fn an_outline_without_variables_is_rejected() {
        for n_obs in [0, 3, usize::MAX] {
            let empty = StataDataset::with_obs(0);
            assert!(empty.with_cells(n_obs, Vec::new()).is_none(), "{n_obs}");
        }
    }

    #[test]
    fn masks_come_back() {
        for n in 0..40 {
            for step in 1..6 {
                let rows: Vec<bool> = (0..n).map(|row| row % step == 0).collect();
                let mask = Mask::new(&rows);
                assert_eq!(mask.rows(n), Some(rows));
                assert_eq!(mask.rows(n + 4), None);
            }
        }
        assert!(Mask("0g".to_string()).rows(8).is_none());
    }

    #[test]
    fn damaged_parts_of_large_data_are_rejected() {
        let ds = data(3_300);
        let (saved, parts) = save(&ds);
        let load = |parts: &BTreeMap<String, Vec<u8>>| {
            Datasets::default().load(saved.clone(), &mut |part| Ok(parts[part].clone()))
        };
        assert_eq!(load(&parts).unwrap(), ds);
        for name in parts.keys() {
            for cut in [0, 1, 7, 8, 9, 100, 1_000] {
                let mut fewer = parts.clone();
                let bytes = fewer.get_mut(name).unwrap();
                bytes.truncate(bytes.len() - cut - 1);
                assert!(load(&fewer).is_err(), "{name} without {cut}");
            }
        }
        // The cells of other data.
        let (others, other_parts) = save(&data(3_301));
        let mut mixed = parts.clone();
        mixed.insert(
            saved.cells[0].clone(),
            other_parts[&others.cells[0]].clone(),
        );
        assert!(load(&mixed).is_err());
    }

    #[test]
    fn damaged_parts_are_rejected() {
        let mut ds = StataDataset::with_obs(3);
        ds.set_active_sample(Some(vec![true, false, true])).unwrap();
        let bytes = encode_part(&ds).unwrap();
        assert_eq!(
            decode_part(&bytes).unwrap().active_sample().unwrap().len(),
            3
        );
        for cut in 0..bytes.len() {
            assert!(decode_part(&bytes[..cut]).is_err(), "cut at {cut}");
        }
        let mut long = bytes.clone();
        *long.last_mut().unwrap() = 0xff;
        assert!(decode_part(&long).is_err());
        assert!(decode_part(&[&b"no .dta image"[..], &bytes].concat()).is_err());
    }
}
