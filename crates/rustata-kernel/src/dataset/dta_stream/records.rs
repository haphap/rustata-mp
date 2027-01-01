//! What the readers of all formats since Stata 8 share once they know the variables of a file:
//! which of them and which observations a command needs, which columns are still in memory, and the
//! decoding of all others in parts that stay in the cache of the processor.

#[cfg(not(target_arch = "wasm32"))]
use super::PARALLEL_DTA_CHUNK_MIN_ROWS;
use super::READ_CHUNK_TARGET_BYTES;
use super::{
    Arc, BufReader, ColumnData, DtaSelector, DtaSubset, HashSet, KeptRead, LongTexts, Path, Range,
    Read, RowLayout, Seek, SeekFrom, SessionError, StataDataset, StataVariable, StreamColBuffer,
    dta_read_err, select_in_memory,
};

/// A text of a file.
pub(in crate::dataset) enum FileText {
    Utf8(String),
    Raw(Vec<u8>),
}

/// What a file says about its data beside the cells and the value labels.
pub(in crate::dataset) struct Description {
    pub(in crate::dataset) label: Vec<u8>,
    /// Whose it is, its name and its text.
    pub(in crate::dataset) characteristics: Vec<(String, String, FileText)>,
    pub(in crate::dataset) formats: Vec<String>,
    pub(in crate::dataset) value_label_names: Vec<Option<String>>,
    /// As text, with the bytes of the file where these are not UTF-8.
    pub(in crate::dataset) labels: Vec<(Option<String>, Option<Vec<u8>>)>,
    pub(in crate::dataset) sort_keys: Vec<String>,
}

/// The observations of a file: the names of its variables, and where their cells are. Whoever makes
/// this has checked that the file is long enough for all of them.
pub(in crate::dataset) struct Records<'a> {
    pub(in crate::dataset) names: &'a [String],
    pub(in crate::dataset) layout: &'a RowLayout,
    pub(in crate::dataset) n_obs: usize,
    /// Where the first observation starts in the file.
    pub(in crate::dataset) start: u64,
    pub(in crate::dataset) path: &'a Path,
    pub(in crate::dataset) threads: usize,
}

/// What a read takes of the observations, and the columns for it.
pub(in crate::dataset) struct Taken {
    /// The variables by their place in the file.
    read_vars: Vec<usize>,
    /// Those that the selector tests.
    test_vars: Option<Vec<usize>>,
    rows: Range<usize>,
    reads_all_rows: bool,
    /// The columns that are in memory, by their place in the file; of a part of the observations
    /// all columns or none.
    in_memory: Vec<Option<Arc<ColumnData>>>,
    /// The variables of `cols`.
    decoded_vars: Vec<usize>,
    pub(super) cols: Vec<StreamColBuffer>,
    /// The number of observations taken so far.
    n_read: usize,
}

impl Taken {
    /// Whether anything has to be decoded.
    pub(super) fn decodes(&self) -> bool {
        self.in_memory.is_empty() || !self.decoded_vars.is_empty()
    }
}

impl Records<'_> {
    /// Asks `select` what to read, and `kept` for the columns that are in memory.
    pub(in crate::dataset) fn choose(
        &self,
        mut select: Option<&mut (dyn DtaSelector + '_)>,
        kept: Option<&mut KeptRead>,
    ) -> Result<Taken, SessionError> {
        let (names, n_obs) = (self.names, self.n_obs);
        let kinds = &self.layout.kinds;
        let mut subset = DtaSubset {
            rows: 0..n_obs,
            ..DtaSubset::default()
        };
        if let Some(select) = select.as_deref_mut() {
            let mut file = StataDataset::new();
            for (name, kind) in names.iter().zip(kinds) {
                file.add_variable_unchecked_valid(StataVariable::new(
                    name.clone(),
                    ColumnData::empty_of_type(kind.storage_type(), 0),
                ))?;
            }
            subset = select.choose(&file, n_obs);
        }
        let places = |vars: &HashSet<String>| -> Vec<usize> {
            (0..names.len())
                .filter(|&j| vars.contains(&names[j]))
                .collect()
        };
        let all = || (0..names.len()).collect();
        let read_vars: Vec<usize> = subset.vars.as_ref().map_or_else(all, places);
        let test_vars = subset.test_vars.as_ref().map(places);
        let rows = subset.rows;
        let reads_all_rows = test_vars.is_none() && rows == (0..n_obs);

        let mut in_memory: Vec<Option<Arc<ColumnData>>> = Vec::new();
        if let Some(kept) = kept {
            let types: Vec<_> = kinds.iter().map(|kind| kind.storage_type()).collect();
            let tested = test_vars.iter().flatten().copied();
            // Of no observation nothing is wanted.
            let wanted: Vec<usize> = (read_vars.iter().copied().chain(tested))
                .filter(|_| !rows.is_empty())
                .collect();
            in_memory = kept.take(&types, n_obs, &wanted, !reads_all_rows);
        }
        let mut n_selected = rows.len();
        if !in_memory.is_empty() && !reads_all_rows {
            let test = test_vars.as_deref().zip(select);
            n_selected =
                select_in_memory(&mut in_memory, names, &read_vars, test, &rows, self.threads)?;
        }
        let is_in_memory = |j: usize| in_memory.get(j).is_some_and(Option::is_some);
        let decoded_vars: Vec<usize> = (read_vars.iter().copied())
            .filter(|&j| !is_in_memory(j))
            .collect();
        // How many observations pass a test is unknown: their columns grow as they fill.
        let capacity = if test_vars.is_some() { 0 } else { rows.len() };
        let cols = decoded_vars
            .iter()
            .map(|&j| StreamColBuffer::preallocate(kinds[j], capacity))
            .collect();
        let mut taken = Taken {
            read_vars,
            test_vars,
            rows,
            reads_all_rows,
            in_memory,
            decoded_vars,
            cols,
            n_read: 0,
        };
        if self.layout.row_width == 0 || !taken.decodes() {
            taken.n_read = n_selected;
        }
        Ok(taken)
    }

    /// All observations of all variables, which somebody else has decoded.
    pub(in crate::dataset) fn whole(&self, columns: impl Iterator<Item = ColumnData>) -> Taken {
        Taken {
            read_vars: (0..self.names.len()).collect(),
            test_vars: None,
            rows: 0..self.n_obs,
            reads_all_rows: true,
            in_memory: columns.map(|column| Some(Arc::new(column))).collect(),
            decoded_vars: Vec::new(),
            cols: Vec::new(),
            n_read: self.n_obs,
        }
    }

    /// Decodes what is to be read, from where the observations start, and leaves the reader behind
    /// the last one of the file.
    pub(in crate::dataset) fn read<R: Read + Seek>(
        &self,
        taken: &mut Taken,
        reader: &mut BufReader<R>,
        mut select: Option<&mut (dyn DtaSelector + '_)>,
    ) -> Result<(), SessionError> {
        let (names, layout, path) = (self.names, self.layout, self.path);
        let row_width = layout.row_width;
        let decodes = taken.decodes();
        let Taken {
            test_vars,
            rows,
            decoded_vars,
            cols,
            n_read,
            ..
        } = taken;
        let rows = rows.clone();
        let capacity = if test_vars.is_some() { 0 } else { rows.len() };
        let decode_err = |vars: &[usize], (at, e): (usize, String)| {
            dta_read_err(path, format!("variable {:?}: {e}", names[vars[at]]))
        };
        let row_pos = |row: usize| self.start + row as u64 * row_width as u64;
        let mut row_base = rows.start;
        if row_base > 0 {
            reader
                .seek(SeekFrom::Start(row_pos(row_base)))
                .map_err(|e| dta_read_err(path, format!("seek in <data> failed: {e}")))?;
        }

        if !rows.is_empty() && row_width > 0 && decodes {
            let chunk_rows = (READ_CHUNK_TARGET_BYTES / row_width)
                .clamp(1, 131_072)
                .min(rows.len());
            let mut chunk_buf = vec![0u8; chunk_rows * row_width];

            // The blocks are too small for threads that have to wait for a processor.
            #[cfg(not(target_arch = "wasm32"))]
            let threads = if crate::parallel::leaves_room_for(
                rows.len().saturating_mul(decoded_vars.len()),
                crate::parallel::PARALLEL_PERMUTE_CELL_THRESHOLD,
            ) {
                self.threads
            } else {
                1
            };
            while row_base < rows.end {
                let mut take = (rows.end - row_base).min(chunk_rows);
                let byte_len = take * row_width;
                let chunk_slice = &mut chunk_buf[..byte_len];
                reader
                    .read_exact(chunk_slice)
                    .map_err(|e| dta_read_err(path, format!("truncated <data> records: {e}")))?;
                row_base += take;

                if let (Some(test_vars), Some(select)) = (&*test_vars, select.as_deref_mut()) {
                    let mut chunk = StataDataset::with_obs(take);
                    let mut cols: Vec<_> = (test_vars.iter())
                        .map(|&j| StreamColBuffer::preallocate(layout.kinds[j], take))
                        .collect();
                    layout
                        .decode(&mut cols, test_vars, chunk_slice, take)
                        .map_err(|e| decode_err(test_vars, e))?;
                    for (col, &j) in cols.into_iter().zip(test_vars) {
                        let data =
                            col.into_column_data(&names[j], &mut LongTexts::default(), path)?;
                        chunk.add_variable_unchecked_valid(StataVariable::new(
                            names[j].clone(),
                            data,
                        ))?;
                    }
                    let Some(keep) = select.test_rows(chunk) else {
                        break;
                    };
                    // Move the observations to keep to the front of the chunk.
                    take = 0;
                    for (row, _) in keep.iter().enumerate().filter(|&(_, &keep)| keep) {
                        if row != take {
                            let from = row * row_width;
                            chunk_slice.copy_within(from..from + row_width, take * row_width);
                        }
                        take += 1;
                    }
                }
                let chunk_slice = &chunk_slice[..take * row_width];
                *n_read += take;
                if test_vars.is_some() {
                    for col in cols.iter_mut() {
                        col.grow(take, rows.len());
                    }
                }

                let decode = |(cols, vars): (&mut [StreamColBuffer], &[usize])| {
                    layout
                        .decode(cols, vars, chunk_slice, capacity)
                        .map_err(|e| decode_err(vars, e))
                };

                #[cfg(not(target_arch = "wasm32"))]
                let done = if threads > 1 && take >= PARALLEL_DTA_CHUNK_MIN_ROWS && cols.len() >= 2
                {
                    use rayon::prelude::*;
                    let share = cols.len().div_ceil(threads);
                    crate::parallel::try_run_in_pool(threads, || {
                        cols.par_chunks_mut(share)
                            .zip(decoded_vars.par_chunks(share))
                            .try_for_each(decode)
                    })
                } else {
                    None
                };
                #[cfg(target_arch = "wasm32")]
                let done = None;
                done.unwrap_or_else(|| decode((cols, decoded_vars)))?;
            }
        }
        if row_base < self.n_obs {
            reader
                .seek(SeekFrom::Start(row_pos(self.n_obs)))
                .map_err(|e| dta_read_err(path, format!("seek in <data> failed: {e}")))?;
        }
        Ok(())
    }

    /// The data that were read, without their value labels. `are_texts_checked`: whether all of
    /// `strls` were read, or only those that an observation refers to.
    pub(in crate::dataset) fn dataset(
        &self,
        taken: Taken,
        description: Description,
        mut strls: LongTexts,
        are_texts_checked: bool,
        mut kept: Option<&mut KeptRead>,
    ) -> Result<StataDataset, SessionError> {
        let names = self.names;
        let Description {
            label,
            characteristics,
            formats,
            value_label_names,
            mut labels,
            sort_keys,
        } = description;
        // As after `drop`: an unread variable takes its characteristics with it, and the data stay
        // sorted by the keys before it.
        let unread: HashSet<&str> = (0..names.len())
            .filter(|j| taken.read_vars.binary_search(j).is_err())
            .map(|j| names[j].as_str())
            .collect();
        let mut dataset = StataDataset::with_obs(taken.n_read);
        if !label.is_empty() {
            if let Ok(s) = std::str::from_utf8(&label) {
                dataset.set_dataset_label(Some(s.to_string()));
            } else {
                dataset.set_dataset_label_bytes(Some(label));
            }
        }
        for (target, name, text) in characteristics {
            if unread.contains(target.as_str()) {
                continue;
            }
            match text {
                FileText::Raw(raw) => dataset.set_characteristic_bytes(target, name, raw),
                FileText::Utf8(s) => dataset.set_characteristic(target, name, s),
            }
        }

        for col in &taken.cols {
            if let StreamColBuffer::StrL(refs) = col {
                refs.iter().for_each(|&key| strls.expect(key));
            }
        }
        let mut in_memory = taken.in_memory;
        let mut cols = taken.cols.into_iter();
        for &j in &taken.read_vars {
            let data = match in_memory.get_mut(j).and_then(Option::take) {
                Some(data) => data,
                None => {
                    let col = cols.next().expect("a buffer for each decoded variable");
                    let data = Arc::new(col.into_column_data(&names[j], &mut strls, self.path)?);
                    let is_checked = are_texts_checked || !matches!(*data, ColumnData::StrL(_));
                    if taken.reads_all_rows
                        && is_checked
                        && let Some(kept) = kept.as_deref_mut()
                    {
                        kept.add_decoded(j, &data);
                    }
                    data
                }
            };
            let (label, raw_label) = std::mem::take(&mut labels[j]);
            let mut var = StataVariable::with_metadata_arc(
                names[j].clone(),
                label,
                formats[j].clone(),
                value_label_names[j].clone(),
                data,
            );
            // Black-box Stata 19.5: an empty display format stays empty in memory and on re-save
            // rather than becoming a default `%10.0g`.
            if formats[j].is_empty() {
                var.display_format.clear();
            }
            // Every cell was checked when it was decoded; this still checks that names are unique.
            dataset.add_variable_unchecked_valid(var)?;
            if raw_label.is_some() {
                dataset.set_variable_label_bytes(&names[j], raw_label)?;
            }
        }

        let sorted_by = sort_keys
            .iter()
            .take_while(|key| !unread.contains(key.as_str()));
        dataset.set_sort_keys(sorted_by.cloned().collect());
        Ok(dataset)
    }
}
