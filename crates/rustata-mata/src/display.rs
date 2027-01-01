//! What an expression statement prints: a scalar after two blanks, a matrix as a table with numbered
//! rows and columns. The layout is that of black-box Stata 19.5.

use std::fmt::Write as _;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::ptr;

use crate::ast::{Expr, ExprKind, UnaryOp};
use crate::error::MataResult;
use crate::host::MataHost;
use crate::stdlib::display_columns;
use crate::value::{MataComplex, MataReal, MataValue, Matrix};
use crate::vm::{MataVm, format_real_plain};

/// The cells of a matrix as text, its size, and what stands above a symmetric one.
struct Table {
    cells: Vec<String>,
    rows: usize,
    cols: usize,
    symmetry: Option<&'static str>,
}

/// Whether the expression statement `e` prints its value: not an assignment, `x++` or `(void) x`.
pub(crate) const fn is_displayed(e: &Expr) -> bool {
    !matches!(
        e.kind,
        ExprKind::Assign { .. }
            | ExprKind::IncDec { .. }
            | ExprKind::Unary {
                op: UnaryOp::Void,
                ..
            }
    )
}

/// Prints `value`, unless output is off. Nothing (`void`) and a matrix without elements print nothing.
pub(crate) fn display(host: &mut dyn MataHost, value: &MataValue) -> MataResult<()> {
    if matches!(value, MataValue::Void) {
        return Ok(());
    }
    let Some(line_size) = host.display_line_size()? else {
        return Ok(());
    };
    let value = MataVm::materialize(host, value)?;
    let table = match value.as_ref() {
        MataValue::RealMatrix(m) => {
            let symmetry = mirrors(m, |a, b| a == b).then_some("[symmetric]");
            Table::new(m, |x| real(host, *x, "%12.0g"), symmetry)
        }
        MataValue::StringMatrix(m) => {
            let is_scalar = m.is_scalar();
            let symmetry = mirrors(m, |a, b| a == b).then_some("[symmetric]");
            let table = Table::new(m, |x| escaped(x.as_bytes(), is_scalar), symmetry);
            if is_scalar {
                host.write_output(&wrapped(&format!("  {}", table.cells[0]), line_size));
                return Ok(());
            }
            table
        }
        MataValue::ComplexMatrix(m) => {
            let conjugate = |a: &MataComplex, b: &MataComplex| {
                a.re == b.re && a.im.value().map(|x| -x) == b.im.value()
            };
            let hermitian = mirrors(m, conjugate).then_some("[Hermitian]");
            let symmetry = hermitian.or(mirrors(m, |a, b| a == b).then_some("[symmetriconly]"));
            Table::new(m, |z| complex(host, *z), symmetry)
        }
        MataValue::Pointer(m) => Table::new(m, |p| address((!p.is_null()).then_some(p)), None),
        MataValue::Struct(m) => Table::new(m, |s| address(Some(s.place())), None),
        MataValue::AssocArray(a) => Table::new(
            &Matrix::scalar(()),
            |()| address(Some(ptr::from_ref(&**a))),
            None,
        ),
        MataValue::View(_) | MataValue::Void => return Ok(()),
    };
    let (text, is_list) = table.text(line_size);
    host.write_smcl(&text, is_list);
    Ok(())
}

/// Whether a square matrix with more than one element agrees with its transpose.
fn mirrors<T>(m: &Matrix<T>, agrees: impl Fn(&T, &T) -> bool) -> bool {
    let (n, cells) = (m.rows(), m.as_slice());
    n > 1
        && n == m.cols()
        && (0..n).all(|i| (0..=i).all(|j| agrees(&cells[i * n + j], &cells[j * n + i])))
}

fn real(host: &dyn MataHost, x: MataReal, format: &str) -> String {
    if x.value() == Some(0.0) {
        return "0".to_string();
    }
    host.format_real(x, format)
        .unwrap_or_else(|| format_real_plain(x))
}

fn complex(host: &dyn MataHost, z: MataComplex) -> String {
    let part = |x: f64| real(host, MataReal::new(x), "%11.0g");
    match (z.re.value(), z.im.value()) {
        (Some(re), Some(0.0)) => part(re),
        (Some(0.0), Some(im)) => format!("{}i", part(im)),
        (Some(re), Some(im)) if im < 0.0 => format!("{} - {}i", part(re), part(-im)),
        (Some(re), Some(im)) => format!("{} + {}i", part(re), part(im)),
        _ => real(
            host,
            if z.re.value().is_none() { z.re } else { z.im },
            "%11.0g",
        ),
    }
}

/// `0x0`, or a number that is the same for the same `place`.
fn address(place: Option<impl Hash>) -> String {
    let number = place.map_or(0, |place| {
        let mut hasher = DefaultHasher::new();
        place.hash(&mut hasher);
        hasher.finish() >> 32 | 1
    });
    format!("{number:#x}")
}

/// `text` with its control characters, and the bytes that are no UTF-8, written out.
fn escaped(text: &[u8], is_scalar: bool) -> String {
    let mut out = String::with_capacity(text.len());
    for chunk in text.utf8_chunks() {
        for c in chunk.valid().chars() {
            let _ = match u32::from(c) {
                code @ 0..=31 if is_scalar => write!(out, "\\x{code:02x}"),
                code @ 0..=31 => write!(out, "\\u{code:x}"),
                _ => out.write_char(c),
            };
        }
        for byte in chunk.invalid() {
            let _ = write!(out, "\\x{byte:02x}");
        }
    }
    out
}

/// `text` on lines of at most `size` columns, of which all but the first begin with `> `.
fn wrapped(text: &str, size: usize) -> String {
    let mut out = String::with_capacity(text.len() + 8);
    let mut used = 0;
    for c in text.chars() {
        let width = display_columns(c.encode_utf8(&mut [0; 4]));
        if used + width > size {
            out.push_str("\n> ");
            used = 2;
        }
        out.push(c);
        used += width;
    }
    out.push('\n');
    out
}

impl Table {
    fn new<T>(
        m: &Matrix<T>,
        text: impl FnMut(&T) -> String,
        symmetry: Option<&'static str>,
    ) -> Self {
        Self {
            cells: m.as_slice().iter().map(text).collect(),
            rows: m.rows(),
            cols: m.cols(),
            symmetry,
        }
    }

    /// The lines to print, and whether they are a list of cells because one is wider than a line.
    fn text(&self, line_size: usize) -> (String, bool) {
        let (rows, cols) = (self.rows, self.cols);
        if let [cell] = &self.cells[..] {
            return (format!("  {cell}\n"), false);
        }
        if self.cells.is_empty() {
            return (String::new(), false);
        }
        let digits = |n: usize| n.to_string().len();
        let widths = self.cells.iter().map(|cell| display_columns(cell));
        let width = widths.max().unwrap_or(0).max(digits(cols));
        let label = digits(rows);
        let is_blank = |row: usize, col: usize| self.symmetry.is_some() && col > row;
        let mut out = String::new();
        if let Some(symmetry) = self.symmetry {
            let _ = writeln!(out, "{symmetry}");
        }
        let per_panel = line_size.saturating_sub(label + 6) / (width + 3);
        if per_panel == 0 {
            for (at, cell) in self.cells.iter().enumerate() {
                let (row, col) = (at / cols, at % cols);
                if !is_blank(row, col) {
                    let line = format!("  [{}, {}] = {cell}", row + 1, col + 1);
                    out.push_str(&wrapped(&line, line_size));
                }
            }
            return (out, true);
        }
        for from in (0..cols).step_by(per_panel) {
            let to = cols.min(from + per_panel);
            let (corner, side) = if from == 0 { ('+', '|') } else { (' ', ' ') };
            let (end_corner, end_side) = if to == cols { ("+", "  |") } else { ("", "") };
            let _ = write!(out, "{:label$}   ", "");
            for col in from + 1..=to {
                let _ = write!(out, "   {col:>width$}");
            }
            let dashes = "-".repeat((to - from) * (width + 3) + 1);
            let border = format!("\n{:label$}   {corner}{dashes}{end_corner}\n", "");
            out.push_str(&border);
            let first_row = if self.symmetry.is_some() { from } else { 0 };
            for row in first_row..rows {
                let _ = write!(out, "  {:>label$} {side}", row + 1);
                for col in from..to {
                    let cell = &self.cells[row * cols + col];
                    let cell = if is_blank(row, col) { "" } else { cell };
                    let blanks = width - display_columns(cell) + 2 + usize::from(col > from);
                    let _ = write!(out, "{:blanks$}{cell}", "");
                }
                let _ = writeln!(out, "{end_side}");
            }
            out.push_str(&border[1..]);
        }
        (out, false)
    }
}
