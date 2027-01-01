//! Writes the data set to a new `.xlsx` file, some rows at a time.
//!
//! `rust_xlsxwriter` keeps every cell until it saves the workbook, which takes several hundred
//! bytes for each. So it only writes a small workbook here, with the sheet name, the number
//! formats and one text. All parts of that file are used as they are, except the cells of the
//! sheet and the shared strings: their XML text is made here from the columns, exactly as the
//! library writes it (see the tests), and is compressed at once.
//!
//! Every block of rows is compressed on its own. The blocks do not depend on the number of
//! threads, so the file does not either.

use std::hash::{BuildHasher, RandomState};
use std::io::{Cursor, Read as _, Write};
use std::ops::Range;

use flate2::write::DeflateEncoder;
use flate2::{Compression, Crc};
use rust_xlsxwriter::XlsxError;
use zip::ZipArchive;

use super::{
    ExportCell, ExportColumn, ExportOptions, NumFmt, OutCell, SheetCells, cell_ref, column_letters,
    export_column, export_header, io_error, kept_rows, write_workbook, xlsx_error,
};
use crate::parallel::for_each_task;
use crate::session::{SessionError, StataSession};

const SHEET_PART: &str = "xl/worksheets/sheet1.xml";
const STRINGS_PART: &str = "xl/sharedStrings.xml";
const MAX_ROWS: usize = 1_048_576;
/// The limit of a part and of the whole file, with some space for the end of the file.
const MAX_FILE_SIZE: u64 = 0xFFFF_0000;
/// Rows whose `<row>` elements name the same range of columns.
const SPAN_ROWS: usize = 16;
/// About as many cells go into one block, which are 1 to 2 MB of XML text.
const BLOCK_CELLS: usize = if cfg!(test) { 2048 } else { 32_768 };
/// The same limit for the shared strings.
const BLOCK_STRING_BYTES: usize = if cfg!(test) { 4096 } else { 1 << 20 };
/// The usual level 6 needs up to twice the time for files that are at most 0.3 % smaller.
const LEVEL: u32 = 5;
/// The number of an empty text, which is not a shared string.
const EMPTY_TEXT: u32 = u32::MAX;
/// What the zip file says about each part: version 2.0, checksum and sizes after the data,
/// deflate, 1 January 1980.
const PART_KIND: [u8; 10] = [20, 0, 8, 0, 8, 0, 0, 0, 0x21, 0];
const UNEXPECTED_PART: &str = "Excel write error: unexpected text in a new workbook";

/// The file of `export excel` that does not change an existing workbook.
pub(super) fn export_new_workbook(
    session: &StataSession,
    sheet_name: String,
    var_names: &[String],
    mask: &[bool],
    opts: &ExportOptions,
) -> Result<Vec<u8>, SessionError> {
    let sheet = Sheet::new(session, var_names, mask, opts)?;
    let pattern = write_workbook(&[(sheet_name, sheet.pattern_cells())])?;
    let Some(last_row) = sheet.last_row() else {
        return Ok(pattern);
    };
    if last_row >= MAX_ROWS {
        return Err(xlsx_error(XlsxError::RowColumnLimitError));
    }
    let mut file = XlsxFile::new(session.processors());
    let mut parts = ZipArchive::new(Cursor::new(&pattern)).map_err(xlsx_error)?;
    let mut strings = SharedStrings::default();
    for index in 0..parts.len() {
        let mut part = parts.by_index(index).map_err(xlsx_error)?;
        let mut xml = String::new();
        part.read_to_string(&mut xml).map_err(xlsx_error)?;
        let name = part.name().map_err(xlsx_error)?;
        file.start_part(&name);
        match &*name {
            SHEET_PART => sheet.write(session, &xml, last_row, &mut strings, &mut file)?,
            // This part comes after the sheet.
            STRINGS_PART => strings.write(session, &xml, &mut file)?,
            _ => file.text(&xml)?,
        }
        file.end_part();
    }
    Ok(file.finish())
}

/// A column and what one look at all of its cells has shown.
struct Column<'a> {
    source: ExportColumn<'a>,
    /// The number of rows.
    rows: usize,
    /// The row of the first number that has the number format of the column.
    first_formatted: Option<usize>,
    /// Its place among the columns with texts.
    text_slot: Option<usize>,
    has_shared_text: bool,
    /// `<c r="` and the letters of the column.
    start: String,
    /// What stands between the row and the value of a number, with and without the format.
    formatted: String,
}

impl<'a> Column<'a> {
    fn new(
        source: ExportColumn<'a>,
        kept: impl Iterator<Item = usize>,
        text_columns: &mut usize,
    ) -> Result<Self, SessionError> {
        let (mut rows, mut first_formatted) = (0, None);
        let (mut has_text, mut has_shared_text) = (false, false);
        for (row, obs) in kept.enumerate() {
            match source.cell(obs)? {
                ExportCell::Blank => {}
                ExportCell::Number { formatted, .. } => {
                    if formatted && first_formatted.is_none() {
                        first_formatted = Some(row);
                    }
                }
                ExportCell::Text(text) => {
                    has_text = true;
                    has_shared_text |= !text.is_empty();
                }
            }
            rows = row + 1;
        }
        let text_slot = has_text.then_some(*text_columns);
        *text_columns += usize::from(has_text);
        Ok(Self {
            start: format!("<c r=\"{}", column_letters(u32::from(source.col))),
            source,
            rows,
            first_formatted,
            text_slot,
            has_shared_text,
            formatted: String::new(),
        })
    }
}

struct Sheet<'a> {
    origin_row: usize,
    mask: &'a [bool],
    header: Option<Vec<String>>,
    columns: Vec<Column<'a>>,
    text_columns: usize,
    /// The number formats in the order in which the cells of the sheet use them.
    formats: Vec<NumFmt>,
}

/// The rows of one block, and what does not come from the columns alone.
struct Block<'a> {
    first_row: usize,
    /// The numbers of the texts in the header, if the block starts with it.
    header: Option<&'a [u32]>,
    observations: Vec<usize>,
    /// The numbers of the texts, row by row, for all columns with a `text_slot`.
    texts: Vec<u32>,
}

#[derive(Clone, Copy)]
enum Cell {
    Blank,
    Number(f64, bool),
    Text(u32),
}

impl<'a> Sheet<'a> {
    fn new(
        session: &'a StataSession,
        var_names: &'a [String],
        mask: &'a [bool],
        opts: &'a ExportOptions,
    ) -> Result<Self, SessionError> {
        let dataset = session.dataset();
        let header = export_header(dataset, var_names, opts)?;
        let mut text_columns = 0;
        let mut columns = Vec::with_capacity(var_names.len());
        for index in 0..var_names.len() {
            session.check_cancelled()?;
            let column = export_column(dataset, var_names, index, opts, false)?;
            columns.push(Column::new(column, kept_rows(mask), &mut text_columns)?);
        }
        let mut sheet = Self {
            origin_row: opts.cell.map_or(0, |(row, _)| row as usize),
            mask,
            header,
            columns,
            text_columns,
            formats: Vec::new(),
        };
        sheet.number_the_formats();
        Ok(sheet)
    }

    /// The library numbers the formats from 1 in the order of their first cells.
    fn number_the_formats(&mut self) {
        let mut users: Vec<(usize, usize)> = (self.columns.iter().enumerate())
            .filter_map(|(index, column)| Some((column.first_formatted?, index)))
            .collect();
        users.sort_unstable();
        for (_, index) in users {
            let column = &mut self.columns[index];
            let Some(format) = &column.source.num_fmt else {
                continue;
            };
            let known = self.formats.iter().position(|known| known == format);
            let number = known.unwrap_or_else(|| {
                self.formats.push(format.clone());
                self.formats.len() - 1
            });
            column.formatted = format!("\" s=\"{}\"><v>", number + 1);
        }
    }

    /// The cells of a small sheet with the same number formats, and a shared string if there is
    /// one.
    fn pattern_cells(&self) -> SheetCells {
        let mut cells = SheetCells::new();
        for (column, format) in (0..).zip(&self.formats) {
            cells.insert(
                (0, column),
                OutCell::Number {
                    value: 0.0,
                    num_fmt: Some(format.clone()),
                },
            );
        }
        if self.header.iter().flatten().any(|text| !text.is_empty())
            || self.columns.iter().any(|column| column.has_shared_text)
        {
            cells.insert((1, 0), OutCell::Text("text".to_string()));
        }
        cells
    }

    fn first_data_row(&self) -> usize {
        self.origin_row + usize::from(self.header.is_some())
    }

    fn last_row(&self) -> Option<usize> {
        let rows = self.columns.first().map_or(0, |column| column.rows);
        (self.first_data_row() + rows)
            .checked_sub(1)
            .filter(|&last| last >= self.origin_row)
    }

    /// The range of the cells.
    fn dimension(&self, last_row: usize) -> String {
        let column = |column: Option<&Column>| column.map_or(0, |c| u32::from(c.source.col));
        let first = cell_ref(self.origin_row as u32, column(self.columns.first()));
        let last = cell_ref(last_row as u32, column(self.columns.last()));
        if first == last {
            first
        } else {
            format!("{first}:{last}")
        }
    }

    /// Writes the sheet around the cells of `pattern`, which is the same part of the small
    /// workbook.
    fn write(
        &self,
        session: &StataSession,
        pattern: &str,
        last_row: usize,
        strings: &mut SharedStrings,
        file: &mut XlsxFile,
    ) -> Result<(), SessionError> {
        let unexpected = || io_error(603, UNEXPECTED_PART);
        let (head, rest) = pattern
            .split_once("<dimension ref=\"")
            .ok_or_else(unexpected)?;
        let (_, rest) = rest.split_once('"').ok_or_else(unexpected)?;
        let (middle, rest) = rest.split_once("<sheetData").ok_or_else(unexpected)?;
        let tail = match rest.strip_prefix("/>") {
            Some(tail) => tail,
            None => rest.split_once("</sheetData>").ok_or_else(unexpected)?.1,
        };
        let dimension = self.dimension(last_row);
        let head = format!("{head}<dimension ref=\"{dimension}\"{middle}<sheetData>");

        let mut header_texts = Vec::new();
        for text in self.header.iter().flatten() {
            header_texts.push(strings.number(text)?);
        }
        let rows_per_block = (BLOCK_CELLS / self.columns.len()).next_multiple_of(SPAN_ROWS);
        let rows_per_block = rows_per_block.max(SPAN_ROWS);
        let mut observations = kept_rows(self.mask);
        let mut row = self.origin_row;
        file.text(&head)?;
        while row <= last_row {
            session.check_cancelled()?;
            let mut blocks = Vec::new();
            while row <= last_row && blocks.len() < file.blocks_at_once() {
                let end = ((row / rows_per_block + 1) * rows_per_block).min(last_row + 1);
                let is_header = self.header.is_some() && row == self.origin_row;
                let count = end - row - usize::from(is_header);
                let observations: Vec<usize> = observations.by_ref().take(count).collect();
                blocks.push(Block {
                    first_row: row,
                    header: is_header.then_some(&header_texts),
                    texts: self.number_texts(&observations, strings)?,
                    observations,
                });
                row = end;
            }
            file.blocks(blocks, |block, xml| self.write_block(&block, xml))?;
        }
        file.text(&format!("</sheetData>{tail}"))
    }

    fn number_texts(
        &self,
        observations: &[usize],
        strings: &mut SharedStrings,
    ) -> Result<Vec<u32>, SessionError> {
        let columns: Vec<_> = (self.columns.iter())
            .filter(|column| column.text_slot.is_some())
            .collect();
        let mut texts = Vec::with_capacity(columns.len() * observations.len());
        for &obs in observations {
            for column in &columns {
                texts.push(match column.source.cell(obs)? {
                    ExportCell::Text(text) => strings.number(&text)?,
                    _ => EMPTY_TEXT,
                });
            }
        }
        Ok(texts)
    }

    fn write_block(&self, block: &Block, xml: &mut Vec<u8>) {
        let width = self.columns.len();
        let header_rows = usize::from(block.header.is_some());
        let rows = header_rows + block.observations.len();
        xml.reserve(rows * width * 40);
        let mut cells = vec![Cell::Blank; SPAN_ROWS * width];
        let mut row_text = Vec::new();
        let number = |column: Option<&Column>| column.map_or(0, |c| u32::from(c.source.col) + 1);
        let (first, last) = (number(self.columns.first()), number(self.columns.last()));
        let spans = format!("\" spans=\"{first}:{last}\">");
        let mut start = 0;
        while start < rows {
            let end = rows.min(start + SPAN_ROWS - (block.first_row + start) % SPAN_ROWS);
            for (index, column) in self.columns.iter().enumerate() {
                for row in start..end {
                    cells[(row - start) * width + index] = match block.header {
                        Some(header) if row == 0 => Cell::Text(header[index]),
                        _ => self.cell(column, block, row - header_rows),
                    };
                }
            }
            let cells = &cells[..(end - start) * width];
            for (row, cells) in (block.first_row + start + 1..).zip(cells.chunks_exact(width)) {
                row_text.clear();
                push_number(&mut row_text, row as f64);
                xml.extend_from_slice(b"<row r=\"");
                xml.extend_from_slice(&row_text);
                xml.extend_from_slice(spans.as_bytes());
                for (column, cell) in self.columns.iter().zip(cells) {
                    write_cell(xml, column, &row_text, *cell);
                }
                xml.extend_from_slice(b"</row>");
            }
            start = end;
        }
    }

    /// The cell of `column` in one observation of the block.
    fn cell(&self, column: &Column, block: &Block, index: usize) -> Cell {
        let text = |slot| Cell::Text(block.texts[index * self.text_columns + slot]);
        match (column.text_slot, column.source.is_text()) {
            (Some(slot), true) => text(slot),
            (slot, _) => match column.source.cell(block.observations[index]) {
                Ok(ExportCell::Number { value, formatted }) => Cell::Number(value, formatted),
                Ok(ExportCell::Text(_)) => slot.map_or(Cell::Blank, text),
                // `Column::new` has seen every cell, so there is no error here.
                Ok(ExportCell::Blank) | Err(_) => Cell::Blank,
            },
        }
    }
}

fn write_cell(xml: &mut Vec<u8>, column: &Column, row: &[u8], cell: Cell) {
    let middle = match cell {
        Cell::Blank => "\"/>",
        Cell::Number(_, true) => &column.formatted,
        Cell::Number(_, false) => "\"><v>",
        Cell::Text(EMPTY_TEXT) => "\" t=\"str\"><f>\"\"</f><v>",
        Cell::Text(_) => "\" t=\"s\"><v>",
    };
    xml.extend_from_slice(column.start.as_bytes());
    xml.extend_from_slice(row);
    xml.extend_from_slice(middle.as_bytes());
    match cell {
        Cell::Number(value, _) => push_number(xml, value),
        Cell::Text(number) if number != EMPTY_TEXT => push_number(xml, f64::from(number)),
        Cell::Blank => return,
        _ => {}
    }
    xml.extend_from_slice(b"</v></c>");
}

/// Appends `value` as `{value}` writes it; whole numbers take a shorter way to the same digits.
fn push_number(out: &mut Vec<u8>, value: f64) {
    let whole = value as i64;
    let result = if whole as f64 == value && whole.unsigned_abs() < 1 << 53 && whole != 0 {
        write!(out, "{whole}")
    } else {
        write!(out, "{value}")
    };
    result.expect("a Vec takes every byte");
}

/// The different texts of the sheet, numbered in the order of their first cells.
#[derive(Default)]
struct SharedStrings {
    text: String,
    /// Where each text ends.
    ends: Vec<usize>,
    /// The numbers of the texts at the places that their hashes give.
    table: Vec<u32>,
    hasher: RandomState,
    /// Cells with a text that is not empty.
    cells: u64,
}

impl SharedStrings {
    fn get(&self, number: usize) -> &str {
        let start = number.checked_sub(1).map_or(0, |before| self.ends[before]);
        &self.text[start..self.ends[number]]
    }

    /// The number of `text`, cut to the length that a cell can have.
    fn number(&mut self, text: &str) -> Result<u32, SessionError> {
        const MAX_LEN: usize = 32_767;
        if text.is_empty() {
            return Ok(EMPTY_TEXT);
        }
        let mut text = text;
        if text.len() > MAX_LEN {
            if let Some((end, _)) = text.char_indices().nth(MAX_LEN) {
                text = &text[..end];
            }
            if text.encode_utf16().count() > MAX_LEN {
                return Err(xlsx_error(XlsxError::MaxStringLengthExceeded));
            }
        }
        self.cells += 1;
        if self.ends.len() * 4 >= self.table.len() * 3 {
            self.table = vec![EMPTY_TEXT; (self.table.len() * 2).max(1024)];
            for number in 0..self.ends.len() {
                let place = self.place(self.get(number));
                self.table[place] = number as u32;
            }
        }
        let place = self.place(text);
        if self.table[place] == EMPTY_TEXT {
            self.table[place] = self.ends.len() as u32;
            self.text.push_str(text);
            self.ends.push(self.text.len());
        }
        Ok(self.table[place])
    }

    /// The place of `text` in the table, or the free one for it.
    fn place(&self, text: &str) -> usize {
        let last = self.table.len() - 1;
        let mut place = self.hasher.hash_one(text) as usize & last;
        while self.table[place] != EMPTY_TEXT && self.get(self.table[place] as usize) != text {
            place = (place + 1) & last;
        }
        place
    }

    /// Writes all texts after the first tag of `pattern`, the same part of the small workbook.
    fn write(
        &self,
        session: &StataSession,
        pattern: &str,
        file: &mut XlsxFile,
    ) -> Result<(), SessionError> {
        let (head, _) = pattern
            .split_once(" count=\"")
            .ok_or_else(|| io_error(603, UNEXPECTED_PART))?;
        let (cells, texts) = (self.cells, self.ends.len());
        file.text(&format!(
            "{head} count=\"{cells}\" uniqueCount=\"{texts}\">"
        ))?;
        let mut next = 0;
        while next < texts {
            session.check_cancelled()?;
            let mut blocks = Vec::new();
            while next < texts && blocks.len() < file.blocks_at_once() {
                let first = next;
                let limit = self.ends[first] + BLOCK_STRING_BYTES;
                while next < texts && next - first < BLOCK_CELLS && self.ends[next] <= limit {
                    next += 1;
                }
                blocks.push(first..next);
            }
            file.blocks(blocks, |block: Range<usize>, xml| {
                for number in block {
                    write_shared_string(xml, self.get(number));
                }
            })?;
        }
        file.text("</sst>")
    }
}

fn write_shared_string(xml: &mut Vec<u8>, text: &str) {
    let outer_space = ['\t', '\n', ' '];
    if text.starts_with(outer_space) || text.ends_with(outer_space) {
        xml.extend_from_slice(b"<si><t xml:space=\"preserve\">");
    } else {
        xml.extend_from_slice(b"<si><t>");
    }
    let bytes = text.as_bytes();
    for (index, &byte) in bytes.iter().enumerate() {
        match byte {
            b'&' => xml.extend_from_slice(b"&amp;"),
            b'<' => xml.extend_from_slice(b"&lt;"),
            b'>' => xml.extend_from_slice(b"&gt;"),
            b'\t' | b'\n' => xml.push(byte),
            // Excel writes a control character as `_x000D_`, and the first character of a text
            // that already looks so as `_x005F_`.
            0..b' ' => xml.extend_from_slice(format!("_x{byte:04X}_").as_bytes()),
            b'_' if is_escape(&bytes[index..]) => xml.extend_from_slice(b"_x005F_"),
            // The last bytes of U+FFFE and U+FFFF, which XML does not allow.
            0xBE | 0xBF if bytes[..index].ends_with(&[0xEF, 0xBF]) => {
                xml.truncate(xml.len() - 2);
                xml.extend_from_slice(format!("_xFF{:02X}_", byte + 0x40).as_bytes());
            }
            _ => xml.push(byte),
        }
    }
    xml.extend_from_slice(b"</t></si>");
}

/// Whether `text` starts with `_xHHHH_`.
fn is_escape(text: &[u8]) -> bool {
    text.len() >= 7
        && text[1] == b'x'
        && text[2..6].iter().all(u8::is_ascii_hexdigit)
        && text[6] == b'_'
}

/// The zip file, with the same entries that the library writes.
struct XlsxFile {
    bytes: Vec<u8>,
    threads: usize,
    parts: Vec<Part>,
}

/// One file in the zip file.
struct Part {
    name: String,
    offset: usize,
    crc: Crc,
    size: u64,
    packed_size: usize,
}

impl XlsxFile {
    fn new(threads: usize) -> Self {
        Self {
            bytes: Vec::new(),
            threads,
            parts: Vec::new(),
        }
    }

    fn start_part(&mut self, name: &str) {
        self.parts.push(Part {
            name: name.to_string(),
            offset: self.bytes.len(),
            crc: Crc::new(),
            size: 0,
            packed_size: 0,
        });
        self.bytes.extend_from_slice(b"PK\x03\x04");
        self.bytes.extend_from_slice(&PART_KIND);
        // The checksum and the sizes follow the data.
        self.bytes.extend_from_slice(&[0; 12]);
        let name_len = name.len() as u32;
        self.bytes.extend_from_slice(&name_len.to_le_bytes());
        self.bytes.extend_from_slice(name.as_bytes());
    }

    /// How many blocks to prepare for one call of `blocks`.
    fn blocks_at_once(&self) -> usize {
        if self.threads > 1 {
            2 * self.threads
        } else {
            1
        }
    }

    /// Adds the text that `text_of` makes of each block, in their order.
    fn blocks<T: Send>(
        &mut self,
        blocks: Vec<T>,
        text_of: impl Fn(T, &mut Vec<u8>) + Sync,
    ) -> Result<(), SessionError> {
        let mut packed: Vec<_> = blocks.iter().map(|_| (Crc::new(), Vec::new())).collect();
        let tasks = blocks.into_iter().zip(&mut packed).collect();
        for_each_task(self.threads, tasks, |(block, (crc, packed))| {
            let mut text = Vec::new();
            text_of(block, &mut text);
            crc.update(&text);
            let mut encoder = DeflateEncoder::new(Vec::new(), Compression::new(LEVEL));
            let result = encoder.write_all(&text).and_then(|()| encoder.flush());
            result.expect("a Vec takes every byte");
            // After `flush` the next block can follow.
            *packed = std::mem::take(encoder.get_mut());
        });
        let part = self.parts.last_mut().expect("a part has started");
        for (crc, packed) in &packed {
            part.crc.combine(crc);
            part.size += u64::from(crc.amount());
            part.packed_size += packed.len();
            self.bytes.extend_from_slice(packed);
        }
        if part.size.max(self.bytes.len() as u64) > MAX_FILE_SIZE {
            return Err(io_error(603, "Excel write error: more than 4 GB"));
        }
        Ok(())
    }

    fn text(&mut self, text: &str) -> Result<(), SessionError> {
        self.blocks(vec![text], |text, xml| {
            xml.extend_from_slice(text.as_bytes())
        })
    }

    fn end_part(&mut self) {
        let part = self.parts.last_mut().expect("a part has started");
        // An empty last block ends the data.
        self.bytes.extend_from_slice(b"\x03\x00");
        part.packed_size += 2;
        self.bytes.extend_from_slice(b"PK\x07\x08");
        self.bytes.extend_from_slice(&part.checksum_and_sizes());
    }

    /// Adds the list of the parts.
    fn finish(self) -> Vec<u8> {
        let mut bytes = self.bytes;
        let list = bytes.len();
        for part in &self.parts {
            // Made on Unix; a file that its owner may read and write.
            bytes.extend_from_slice(b"PK\x01\x02\x14\x03");
            bytes.extend_from_slice(&PART_KIND);
            bytes.extend_from_slice(&part.checksum_and_sizes());
            bytes.extend_from_slice(&(part.name.len() as u16).to_le_bytes());
            bytes.extend_from_slice(&[0; 8]);
            bytes.extend_from_slice(&0x8180_0000_u32.to_le_bytes());
            bytes.extend_from_slice(&(part.offset as u32).to_le_bytes());
            bytes.extend_from_slice(part.name.as_bytes());
        }
        let list_size = (bytes.len() - list) as u32;
        let count = (self.parts.len() as u16).to_le_bytes();
        bytes.extend_from_slice(b"PK\x05\x06\0\0\0\0");
        bytes.extend_from_slice(&count);
        bytes.extend_from_slice(&count);
        bytes.extend_from_slice(&list_size.to_le_bytes());
        bytes.extend_from_slice(&(list as u32).to_le_bytes());
        bytes.extend_from_slice(&[0; 2]);
        bytes
    }
}

impl Part {
    fn checksum_and_sizes(&self) -> [u8; 12] {
        let [a, b, c, d] = self.crc.sum().to_le_bytes();
        let [e, f, g, h] = (self.packed_size as u32).to_le_bytes();
        let [i, j, k, l] = (self.size as u32).to_le_bytes();
        [a, b, c, d, e, f, g, h, i, j, k, l]
    }
}

#[cfg(test)]
mod tests {
    use super::super::{export_cells, parse_export_options};
    use super::*;
    use crate::session::MemoryFs;

    fn session(script: &str) -> StataSession {
        let mut session = StataSession::with_memory_fs("excel", MemoryFs::new());
        session.run_script(script).unwrap();
        session
    }

    /// The names and the texts of all parts, except the one with the time of the export.
    fn parts(file: &[u8]) -> Vec<(String, String)> {
        let mut zip = ZipArchive::new(Cursor::new(file)).unwrap();
        let mut parts = Vec::new();
        for index in 0..zip.len() {
            let mut part = zip.by_index(index).unwrap();
            let name = part.name().unwrap().into_owned();
            let mut text = String::new();
            part.read_to_string(&mut text).unwrap();
            if name == "docProps/core.xml" {
                text.clear();
            }
            parts.push((name, text));
        }
        parts
    }

    /// The parts of a new file are those that the library writes for the same cells, for any
    /// number of threads.
    fn check(session: &mut StataSession, keep: impl Fn(usize) -> bool, options: &str) {
        let opts = parse_export_options(options).unwrap();
        let names = session.dataset().variables().iter();
        let names: Vec<_> = names.map(|var| var.name.clone()).collect();
        let mask: Vec<bool> = (0..session.dataset().n_obs()).map(keep).collect();
        let mut cells = export_cells(session, &names, &mask, &opts, false).unwrap();
        // The library leaves out cells without a value, so it gets a number for them.
        for cell in cells.values_mut() {
            if matches!(cell, OutCell::Empty) {
                *cell = OutCell::Number {
                    value: 987_654_321.0,
                    num_fmt: None,
                };
            }
        }
        let mut expected = parts(&write_workbook(&[("A & b".to_string(), cells)]).unwrap());
        for (_, text) in &mut expected {
            *text = text.replace("><v>987654321</v></c>", "/>");
        }
        let mut export = |threads| {
            session.set_processors(threads).unwrap();
            let name = "A & b".to_string();
            parts(&export_new_workbook(session, name, &names, &mask, &opts).unwrap())
        };
        let found = export(1);
        for (found, expected) in found.iter().zip(&expected) {
            assert!(found == expected, "{options}: {} differs", expected.0);
        }
        assert_eq!(found.len(), expected.len(), "{options}");
        assert!(export(4) == found, "{options}");
    }

    #[test]
    fn a_new_file_has_the_parts_that_the_library_writes() {
        let mut session = session(
            r#"
set seed 1
set obs 1000
gen double x = rnormal() * exp(rnormal() * 20)
gen byte sparse = _n if inlist(_n, 40, 41, 97)
gen int day = 18000 + _n if mod(_n, 5)
replace day = .a in 7
gen float month = _n - 1000
replace month = 1e9 in 1/3
gen double money = -_n / 7
gen byte answer = mod(_n, 4) - 1
replace answer = . in 9
gen str5 short = substr("  a_b", 1 + mod(_n, 6), .)
gen strL text = "<" + string(_n) + "> & " + char(13) + char(1) + uchar(233) + uchar(65535)
replace text = "_x0041_x0042_ _x00zz_" in 2
replace text = char(9) + "tab" in 3
replace text = 32768 * "a" in 4
replace text = "" if mod(_n, 11) == 0
format day %td
format month %tm
format money %12.3fc
format sparse %9.0f
label define yn 0 "no" 1 " yes <&>"
label values answer yn
label variable x "a & b"
"#,
        );
        for options in [
            "firstrow(variables)",
            "firstrow(varlabels) cell(C15) nolabel",
            "missing(\"NA\") cell(B2)",
            "missing(\"\")",
            "",
        ] {
            check(&mut session, |_| true, options);
            check(&mut session, |obs| obs % 7 == 3 && obs > 50, options);
        }
        session.run_script("keep sparse x\nreplace x = .").unwrap();
        check(&mut session, |_| true, "");
        check(&mut session, |obs| obs < 20, "");
        check(&mut session, |obs| obs < 20, "firstrow(variables)");
        check(&mut session, |obs| obs == 40, "cell(XFC1)");
    }

    #[test]
    fn a_sheet_has_a_last_row() {
        let session = session("set obs 3\ngen x = _n\ngen y = .");
        let export = |names: &[&str], options: &str| {
            let opts = parse_export_options(options).unwrap();
            let names: Vec<_> = names.iter().map(|name| (*name).to_string()).collect();
            export_new_workbook(&session, "S".into(), &names, &[true; 3], &opts)
        };
        export(&["x"], "cell(A1048574)").unwrap();
        // So do cells without a value.
        for name in ["x", "y"] {
            assert_eq!(export(&[name], "cell(A1048575)").unwrap_err().rc(), 603);
        }
    }

    #[test]
    fn a_cancel_stops_the_export() {
        let session = session("set obs 3\ngen x = _n");
        session.cancel_token().cancel();
        let opts = parse_export_options("").unwrap();
        let result = export_new_workbook(&session, "S".into(), &["x".into()], &[true; 3], &opts);
        assert!(result.unwrap_err().is_interrupted());
    }
}
