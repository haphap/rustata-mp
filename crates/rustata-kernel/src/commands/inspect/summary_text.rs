//! The printed tables of `summarize`. Their layout is black-box StataNow/SE 19.5.

use super::{CellRow, abbreviated_name};
use crate::commands::ParsedOption;
use crate::commands::stats::table_format;
use crate::commands::tabdisp::{centered, title, wrapped};
use crate::commands::vars_egen::DetailStats;
use crate::dataset::StataNum;
use crate::runtime::expr_ext::{DisplayFormat, format_display, format_parsed};
use crate::session::{SessionError, StataSession};

/// What the options of `summarize` say about its tables.
#[derive(Clone, Copy)]
pub(crate) struct SummaryStyle {
    /// Rows between two rules, 0 for no rules.
    separator: usize,
    /// Whether numbers are shown in the format of their variable.
    formats: bool,
    /// Whether `separator()` was read.
    separates: bool,
}

impl Default for SummaryStyle {
    fn default() -> Self {
        Self {
            separator: 5,
            formats: false,
            separates: false,
        }
    }
}

impl SummaryStyle {
    /// Read `separator(#)` or `format`, each in small letters and once; `false` for any other
    /// option. Stata 19.5 takes a negative number like the positive one.
    pub(crate) fn read(&mut self, option: &ParsedOption) -> Result<bool, SessionError> {
        let name = option.raw_name.as_str();
        let is = |full: &str, least| name.len() >= least && full.starts_with(name);
        if is("separator", 3) && !self.separates {
            let rows = option
                .arg
                .as_deref()
                .and_then(|arg| arg.trim().parse::<i32>().ok());
            let rows = rows.ok_or_else(|| {
                SessionError::syntax(format!("option {name}() incorrectly specified"))
            })?;
            self.separator = rows.unsigned_abs() as usize;
            self.separates = true;
        } else if is("format", 1) && option.arg.is_none() && !self.formats {
            self.formats = true;
        } else {
            return Ok(false);
        }
        Ok(true)
    }

    /// The format of the numbers of a variable, and that of its moments: a date has none. `L.x`
    /// has the format of `x`.
    fn formats_of(self, session: &StataSession, name: &str) -> [DisplayFormat; 2] {
        let lagged = name.split_once('.').filter(|(operators, _)| {
            let is_lag = |c: char| c.is_ascii_digit() || "LFDSlfds".contains(c);
            operators.starts_with(char::is_alphabetic) && operators.chars().all(is_lag)
        });
        let variable = session
            .dataset()
            .variable(lagged.map_or(name, |(_, name)| name));
        let own = variable
            .filter(|_| self.formats)
            .map(|v| &*v.display_format);
        let general = table_format("%9.0g", 9);
        match table_format(own.unwrap_or("%9.0g"), 9) {
            date @ DisplayFormat::Time { .. } => [date, general],
            format => [format.clone(), format],
        }
    }
}

/// A number in at least nine columns.
fn number(value: Option<f64>, format: &DisplayFormat) -> String {
    let text = value.and_then(|value| format_parsed(StataNum::from_f64(value), format));
    format!("{:>9}", text.as_deref().unwrap_or(".").trim())
}

/// A count or a sum of weights in `width` columns: every digit of a whole number that fits, with
/// commas if those fit as well and it is `grouped`.
fn count(value: f64, width: usize, grouped: bool) -> String {
    let text = |format: &str| {
        let text = format_display(StataNum::from_f64(value), format);
        text.unwrap_or_default().trim().to_string()
    };
    let is_whole = value.fract() == 0.0;
    let text = [(grouped, "%24.0fc"), (true, "%24.0f")]
        .into_iter()
        .filter(|(is_allowed, _)| *is_allowed && is_whole)
        .map(|(_, format)| text(format))
        .find(|text| text.len() <= width)
        .unwrap_or_else(|| text(&format!("%{width}.0g")));
    format!("{text:>width$}")
}

/// The table with a row for each variable, printed row by row.
pub(crate) struct SummaryTable {
    style: SummaryStyle,
    /// Whether it has a column for the sum of the weights. Frequency weights are counts.
    weighted: bool,
    rows: usize,
}

impl SummaryTable {
    /// Print the heading.
    pub(crate) fn new(session: &mut StataSession, style: SummaryStyle, weighted: bool) -> Self {
        session.write_output_line("");
        session.write_output_line(if weighted {
            "    Variable |     Obs      Weight        Mean   Std. dev.       Min        Max"
        } else {
            "    Variable |        Obs        Mean    Std. dev.       Min        Max"
        });
        let table = Self {
            style,
            weighted,
            rows: 0,
        };
        table.rule(session);
        table
    }

    fn rule(&self, session: &mut StataSession) {
        let width = if self.weighted { 65 } else { 57 };
        session.write_output_line(&format!("{}+{}", "-".repeat(13), "-".repeat(width)));
    }

    /// Print a row: the number of observations, the sum of the weights, and the mean, standard
    /// deviation, minimum and maximum.
    pub(crate) fn row(
        &mut self,
        session: &mut StataSession,
        name: &str,
        cell: CellRow,
        [n, weight]: [f64; 2],
        [mean, sd, min, max]: [Option<f64>; 4],
    ) {
        let separator = self.style.separator;
        if separator > 0 && self.rows > 0 && self.rows.is_multiple_of(separator) {
            self.rule(session);
        }
        self.rows += 1;
        let mut line = format!("{:>12} |", abbreviated_name(name, 12));
        line += &if self.weighted {
            format!("{} {}", count(n, 8, true), count(weight, 11, false))
        } else {
            count(n, 11, true)
        };
        if let Some(note) = cell.note().filter(|_| n > 0.0) {
            line = line + "   " + note;
        } else if n > 0.0 {
            let [own, spread] = &self.style.formats_of(session, name);
            let gap = if self.weighted { "  " } else { "   " };
            line = line + "   " + &number(mean, own) + gap + &number(sd, spread);
            line = line + "  " + &number(min, own) + "  " + &number(max, own);
        }
        session.write_output_line(&line);
    }
}

/// Print the table of `summarize, detail` for one variable or factor term.
pub(crate) fn print_detail(
    session: &mut StataSession,
    style: SummaryStyle,
    name: &str,
    stats: &DetailStats,
) {
    // The title is the label. `L.x` and `1.g` stand above that of the variable.
    let variable = session.dataset().variable(match name.rsplit_once('.') {
        Some((_, variable)) if !name.contains('#') => variable,
        _ => name,
    });
    let label = variable.filter(|v| v.label.as_ref().is_some_and(|label| !label.is_empty()));
    let label = label.map(title);
    let mut titles = Vec::new();
    if name.contains('.') || label.is_none() {
        titles.push(name.to_owned());
    }
    titles.extend(label.iter().flat_map(|label| wrapped(label, 50)));
    session.write_output_line("");
    for line in titles {
        session.write_output_line(centered(&line, 60).trim_end());
    }
    session.write_output_line(&"-".repeat(61));
    if stats.n == 0.0 {
        session.write_output_line("no observations");
        return;
    }
    session.write_output_line("      Percentiles      Smallest");
    let [own, spread] = style.formats_of(session, name);
    let total = |value| format!("{:>12}", count(value, 11, true));
    // A sum of analytic weights is not a count.
    let sum_w = if stats.sum_w == stats.n {
        total(stats.n)
    } else {
        let text = format_display(StataNum::from_f64(stats.sum_w), "%11.0gc");
        format!("{:>12}", text.unwrap_or_default().trim())
    };
    let moment = |value| format!("   {}", number(value, &spread));
    let values = &stats.ends;
    for (at, (p, value)) in stats.pctiles.iter().enumerate() {
        // The four smallest values stand beside the first percentiles, the largest beside the last.
        let extreme = match at {
            0..=3 => values.get(at),
            _ => values.len().checked_sub(9 - at).map(|at| &values[at]),
        };
        let mut line = format!("{p:>2}%    {}", number(*value, &own));
        if at != 4 {
            line = line + "      " + &number(extreme.copied(), &own);
        }
        let (label, text) = match at {
            2 => ("Obs", total(stats.n)),
            3 => ("Sum of wgt.", sum_w.clone()),
            4 => ("Mean", format!("   {}", number(stats.mean, &own))),
            6 => ("Variance", moment(stats.var)),
            7 => ("Skewness", moment(stats.skewness)),
            8 => ("Kurtosis", moment(stats.kurtosis)),
            _ => ("", String::new()),
        };
        if !label.is_empty() {
            let gap = if at == 4 { 22 } else { 7 };
            line = format!("{line}{}{label:<11}{text}", " ".repeat(gap));
        }
        session.write_output_line(&line);
        if at == 3 {
            session.write_output_line("");
        } else if at == 4 {
            let sd = moment(stats.var.map(f64::sqrt));
            session.write_output_line(&format!("{:>31}       Std. dev.  {sd}", "Largest"));
        }
    }
}
