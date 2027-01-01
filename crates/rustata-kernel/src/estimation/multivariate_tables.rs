//! What `factor`, `pca`, `rotate`, `alpha` and `varsoc` print. The layouts are those that Stata 19.5
//! prints for made-up data.

use crate::commands::inspect::abbreviated_name;
use crate::dataset::StataNum;
use crate::estimation::result::{is_level_option, parse_level_option};
use crate::runtime::ado_loader::{OptionToken, scan_syntax_options};
use crate::runtime::expr_ext::format_display_padded;
use crate::session::{
    MatrixCell, ReturnStore, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

/// `x` in the display format `format`; NaN is a missing value.
pub(crate) fn number(x: f64, format: &str) -> String {
    format_display_padded(StataNum::from_f64(x), format).unwrap_or_default()
}

/// A whole number with commas.
pub(crate) fn count(n: f64) -> String {
    number(n, "%20.0fc").trim().to_string()
}

fn print(session: &mut StataSession, lines: &[String]) {
    if session.output_enabled() {
        for line in lines {
            session.write_output_line(line);
        }
    }
}

fn scalar(e: &ReturnStore, name: &str) -> f64 {
    match e.get_scalar(name) {
        Some(StataScalar::Float(x)) => *x,
        _ => f64::NAN,
    }
}

fn values(matrix: &StataMatrix) -> Vec<f64> {
    let value = |cell: &MatrixCell| match cell {
        MatrixCell::Finite(x) => *x,
        MatrixCell::Missing(_) => f64::NAN,
    };
    matrix.values.iter().map(value).collect()
}

fn names(stripes: &[(String, String)]) -> Vec<String> {
    stripes.iter().map(|(_, name)| name.clone()).collect()
}

/// Lines of at most `width` characters, broken at blanks where there are some.
fn wrapped(text: &str, width: usize) -> Vec<String> {
    let mut lines = Vec::new();
    let mut rest: Vec<char> = text.trim_end().chars().collect();
    while rest.len() > width.max(1) {
        let blank = (1..=width).rev().find(|&at| rest[at] == ' ');
        let line: String = rest[..blank.unwrap_or(width.max(1))].iter().collect();
        lines.push(line.trim_end().to_string());
        rest.drain(..blank.map_or(width.max(1), |at| at + 1));
    }
    lines.push(rest.into_iter().collect());
    lines
}

/// The lines of a note; those after the first are indented.
pub(crate) fn note(text: &str, line_size: usize) -> Vec<String> {
    let mut lines = wrapped(text, line_size.saturating_sub(1));
    for line in lines.iter_mut().skip(1) {
        line.insert_str(0, "      ");
    }
    lines
}

// ---------------------------------------------------------------------------------------------
// factor, pca and rotate
// ---------------------------------------------------------------------------------------------

/// A column of a table of loadings. The head and all cells have the same width.
struct Column {
    head: String,
    cells: Vec<String>,
    /// Whether a line separates it from the columns before.
    after_bar: bool,
}

impl Column {
    fn width(&self) -> usize {
        self.head.chars().count()
    }
}

/// The table in as many blocks as the line size asks for.
fn blocks(corner: &str, rows: &[String], columns: &[Column], line_size: usize) -> Vec<String> {
    const LABEL: usize = 18;
    let mut lines = Vec::new();
    let mut from = 0;
    while from < columns.len() {
        let (mut to, mut width) = (from, LABEL);
        while let Some(column) = columns.get(to) {
            let bar = usize::from(column.after_bar && to > from);
            if to > from && width + bar + column.width() >= line_size {
                break;
            }
            width += bar + column.width();
            to += 1;
        }
        let bar = |at: usize, mark: &'static str| {
            if columns[at].after_bar && at > from {
                mark
            } else {
                ""
            }
        };
        let row = |label: &str, cell: &dyn Fn(&Column) -> String| {
            let cells = (from..to).map(|at| format!("{}{}", bar(at, "|"), cell(&columns[at])));
            format!("    {label:>12} |{}", cells.collect::<String>())
        };
        let outer = format!("    {}", "-".repeat(width - 4));
        if from > 0 {
            lines.push(String::new());
        }
        lines.push(outer.clone());
        lines.push(row(corner, &|column| column.head.clone()));
        let rule = (from..to)
            .map(|at| format!("{}{}", bar(at, "+"), "-".repeat(columns[at].width())))
            .collect::<String>();
        lines.push(format!("    -------------+{rule}"));
        for (i, name) in rows.iter().enumerate() {
            lines.push(row(&abbreviated_name(name, 12), &|column| {
                column.cells[i].clone()
            }));
        }
        lines.push(outer);
        from = to;
    }
    lines
}

/// The columns of a matrix, `width` characters wide with one blank at the end.
fn matrix_columns(
    matrix: &StataMatrix,
    width: usize,
    is_shown: &dyn Fn(usize, usize, f64) -> bool,
) -> Vec<Column> {
    let x = values(matrix);
    let format = format!("%{}.4f", width - 1);
    let cell = |i: usize, j: usize| {
        let x = x[i * matrix.cols + j];
        if is_shown(i, j, x) {
            number(x, &format) + " "
        } else {
            " ".repeat(width)
        }
    };
    let heads = names(&matrix.col_stripes).into_iter().enumerate();
    heads
        .map(|(j, name)| Column {
            head: format!("{name:>0$} ", width - 1),
            cells: (0..matrix.rows).map(|i| cell(i, j)).collect(),
            after_bar: false,
        })
        .collect()
}

/// The options of the tables of `factor` and `pca`.
#[derive(Default)]
pub(crate) struct Shown {
    /// `blanks(#)`: loadings below it are left out.
    pub(crate) blanks: f64,
    /// `norotated`
    pub(crate) unrotated: bool,
    /// `altdivisor`: proportions of the number of variables.
    pub(crate) by_variables: bool,
}

pub(crate) fn blanks_option(arg: Option<&str>) -> Result<f64, SessionError> {
    let value = arg.unwrap_or("").trim().parse::<f64>().ok();
    value.filter(|x| x.is_finite() && *x >= 0.0).ok_or_else(|| {
        SessionError::runtime(
            125,
            "blanks() invalid -- invalid number, outside of allowed range",
        )
    })
}

/// `factor` or `pca` without variables: the tables of the last results again.
pub(crate) fn replay(
    session: &mut StataSession,
    cmd: &str,
    options: &str,
) -> Result<(), SessionError> {
    if session.e_returns().get_macro("cmd") != Some(cmd) {
        return Err(SessionError::runtime(301, "last estimates not found"));
    }
    let mut shown = Shown::default();
    for OptionToken { name, arg, .. } in scan_syntax_options(options)? {
        let is = |full: &str, least: usize| name.len() >= least && full.starts_with(&name);
        if is("blanks", if cmd == "pca" { 1 } else { 2 }) {
            shown.blanks = blanks_option(arg.as_deref())?;
        } else if is("norotated", 5) && arg.is_none() {
            shown.unrotated = true;
        } else if cmd == "factor" && is("altdivisor", 6) && arg.is_none() {
            shown.by_variables = true;
        } else if cmd == "pca" && name.len() >= 3 && is_level_option(&name) {
            parse_level_option(arg.as_deref())?;
        } else if cmd == "pca" && name == "novce" && arg.is_none() {
            // There are no standard errors to leave out.
        } else if is("means", 3) && arg.is_none() {
            return Err(SessionError::not_implemented(format!(
                "{cmd} option {name}"
            )));
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }
    if cmd == "pca" && shown.unrotated && session.e_returns().get_macro("r_class").is_none() {
        return Err(SessionError::runtime(301, "rotated pca results not found"));
    }
    show(session, &shown)
}

/// The tables of the results of `factor` or `pca` in `e()`.
pub(crate) fn show(session: &mut StataSession, shown: &Shown) -> Result<(), SessionError> {
    if !session.output_enabled() {
        return Ok(());
    }
    let e = session.e_returns();
    let line_size = session.linesize();
    let lines = if e.get_macro("cmd") == Some("pca") {
        pca_lines(e, shown, line_size)
    } else {
        factor_lines(e, shown, line_size)
    };
    let lines = lines.ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
    print(session, &lines);
    Ok(())
}

/// `orthogonal varimax (Kaiser off)`, `None` without a rotation.
fn rotation(e: &ReturnStore, shown: &Shown) -> Option<String> {
    let class = e.get_macro("r_class").filter(|_| !shown.unrotated)?;
    let kaiser = match e.get_macro("r_normalization") {
        Some("kaiser") => "on",
        _ => "off",
    };
    let title = match e.get_macro("r_criterion").unwrap_or_default() {
        "vgpf" => "varimax",
        criterion => criterion,
    };
    Some(format!("{class} {title} (Kaiser {kaiser})"))
}

/// The table of eigenvalues, or of the variances of rotated factors, as shares of `total`.
struct Variances<'a> {
    x: &'a [f64],
    total: f64,
    is_rotated: bool,
    is_oblique: bool,
    is_pca: bool,
}

impl Variances<'_> {
    fn lines(&self) -> Vec<String> {
        // `pca` has its line one place further left, and wider gaps.
        let (corner, name, format) = if self.is_pca {
            ("   Component |", "Comp", "%13.6g")
        } else {
            ("     Factor  |", "Factor", "%13.5f")
        };
        let gap = if self.is_pca { " " } else { "" };
        let of = if self.is_rotated {
            "Variance"
        } else {
            "Eigenvalue"
        };
        let head = if self.is_oblique {
            let what = if self.is_pca { "comp." } else { "factors" };
            format!("{of:>13}   Proportion    {gap}Rotated {what} are correlated")
        } else {
            format!("{of:>13}   Difference        {gap}Proportion   Cumulative")
        };
        let rule = format!("    {}", "-".repeat(74));
        let mut lines = vec![rule.clone(), format!("    {corner}{head}")];
        lines.push(format!("    -------------+{}", "-".repeat(60)));
        let mut sum = 0.0;
        for (j, &x) in self.x.iter().enumerate() {
            let label = format!("{name}{}", j + 1);
            let label = if self.is_pca {
                format!("    {label:>12} |")
            } else {
                format!("    {label:>11}  |")
            };
            let share = x / self.total;
            sum += share;
            let rest = if self.is_oblique {
                number(share, "%13.4f")
            } else {
                let next = self.x.get(j + 1).copied().unwrap_or(f64::NAN);
                let share = number(share, if self.is_pca { "%19.4f" } else { "%18.4f" });
                number(x - next, format) + &share + &number(sum, "%13.4f")
            };
            lines.push(label + &number(x, format) + &rest);
        }
        lines.push(rule);
        lines
    }
}

/// Two parts of a line of the header.
fn header(left: &str, right: &str, value: &str) -> String {
    format!("{left:<49}{right:<17}= {value:>10}")
}

fn factor_lines(e: &ReturnStore, shown: &Shown, line_size: usize) -> Option<Vec<String>> {
    let is_ml = e.get_macro("method") == Some("ml");
    let is_heywood = e.get_macro("heywood").is_some();
    let psi = e.get_matrix("Psi")?;
    let variables = names(&psi.col_stripes);
    let rotation = rotation(e, shown);
    let retained = scalar(e, "f");
    let mut lines = vec![
        String::new(),
        header(
            "Factor analysis/correlation",
            "Number of obs",
            &count(scalar(e, "N")),
        ),
        header(
            &format!("    Method: {}", e.get_macro("mtitle").unwrap_or_default()),
            "Retained factors",
            &count(retained),
        ),
        header(
            &format!(
                "    Rotation: {}",
                rotation.as_deref().unwrap_or("(unrotated)")
            ),
            "Number of params",
            &count(scalar(e, "df_m")),
        ),
    ];
    if is_ml {
        lines.push(header(
            "",
            "Schwarz's BIC",
            &number(scalar(e, "bic"), "%10.6g"),
        ));
        let likelihood = number(scalar(e, "ll"), "%9.0g");
        lines.push(header(
            &format!("    Log likelihood = {likelihood}"),
            "(Akaike's) AIC",
            &number(scalar(e, "aic"), "%10.6g"),
        ));
    }
    lines.push(String::new());
    if is_heywood {
        lines.extend(
            [
                "    ",
                "Warning: Solution is a Heywood case; that is, invalid or boundary values of",
                "         uniqueness.",
                "",
            ]
            .map(String::from),
        );
    }

    let eigenvalues = values(e.get_matrix("Ev")?);
    let known = |x: &&f64| x.is_finite();
    let total = if shown.by_variables {
        variables.len() as f64
    } else {
        eigenvalues.iter().filter(known).sum()
    };
    let variances = match &rotation {
        Some(_) => values(e.get_matrix("r_Ev")?),
        None => eigenvalues.iter().filter(known).copied().collect(),
    };
    let is_oblique = rotation.is_some() && e.get_macro("r_class") == Some("oblique");
    let table = Variances {
        x: &variances,
        total,
        is_rotated: rotation.is_some(),
        is_oblique,
        is_pca: false,
    };
    lines.extend(table.lines());

    let test = |model: &str, df: f64, chi2: f64, p: f64| {
        let chi2_of = format!("chi2({df})");
        let (chi2, p) = (number(chi2, "%8.2f"), number(p, "%7.4f"));
        format!("    LR test: {model:>11} vs. saturated:  {chi2_of:<8} ={chi2} Prob>chi2 ={p}")
    };
    let pairs = (variables.len() * (variables.len() - 1) / 2) as f64;
    let independent = test("independent", pairs, scalar(e, "chi2_i"), scalar(e, "p_i"));
    lines.push(independent);
    if is_ml {
        let (df, chi2) = (scalar(e, "df_1"), scalar(e, "chi2_1"));
        if df > 0.0 {
            let model = format!(
                "{retained} factor{}",
                if retained == 1.0 { "" } else { "s" }
            );
            let p = crate::estimation::ml_common::chi2_tail(df, chi2);
            lines.push(test(&model, df, chi2, p));
        } else {
            lines.push(format!(
                "    (the model with {retained} factors is saturated)"
            ));
        }
        if is_heywood && df > 0.0 {
            lines.push(
                "    (tests formally not valid because a Heywood case was encountered)".into(),
            );
        }
    }
    lines.push(String::new());

    if retained == 0.0 {
        lines.push("Unique variances are 1 since no factors retained".into());
        lines.push(String::new());
        lines.push("        Variable | Uniqueness ".into());
        lines.push(format!("    -------------+{}", "-".repeat(12)));
        for (name, x) in variables.iter().zip(values(psi)) {
            let name = abbreviated_name(name, 12);
            lines.push(format!("    {name:>12} |{} ", number(x, "%11.0g")));
        }
        lines.push(format!("    {}", "-".repeat(26)));
        return Some(lines);
    }
    let loadings = e.get_matrix(if rotation.is_some() { "r_L" } else { "L" })?;
    lines.push(format!(
        "{} (pattern matrix) and unique variances",
        if rotation.is_some() {
            "Rotated factor loadings"
        } else if shown.unrotated {
            "Unrotated factor loadings"
        } else {
            "Factor loadings"
        }
    ));
    lines.push(String::new());
    let mut columns = matrix_columns(loadings, 10, &|_, _, x| x.abs() >= shown.blanks);
    columns.push(Column {
        head: "   Uniqueness ".into(),
        cells: (values(psi).iter())
            .map(|&x| number(x, "%12.4f") + "  ")
            .collect(),
        after_bar: true,
    });
    lines.extend(blocks("Variable", &variables, &columns, line_size));
    if shown.blanks > 0.0 {
        let limit = number(shown.blanks, "%9.0g");
        lines.push(format!(
            "    (blanks represent abs(loading)<{})",
            limit.trim()
        ));
    }
    if rotation.is_some() {
        lines.extend(rotation_matrix(e, "Factor", 9, line_size)?);
    }
    Some(lines)
}

/// The matrix of the rotation. Of a symmetric one, only the part below the diagonal is shown.
fn rotation_matrix(
    e: &ReturnStore,
    what: &str,
    width: usize,
    line_size: usize,
) -> Option<Vec<String>> {
    let matrix = e.get_matrix("r_T")?;
    let (x, f) = (values(matrix), matrix.cols);
    let is_same = |i: usize, j: usize| (x[i * f + j] - x[j * f + i]).abs() < 1e-14;
    let is_symmetric = (0..f).all(|i| (0..i).all(|j| is_same(i, j)));
    let columns = matrix_columns(matrix, width, &|i, j, _| !is_symmetric || j <= i);
    let mut lines = vec![
        String::new(),
        format!("{what} rotation matrix"),
        String::new(),
    ];
    lines.extend(blocks("", &names(&matrix.row_stripes), &columns, line_size));
    Some(lines)
}

fn pca_lines(e: &ReturnStore, shown: &Shown, line_size: usize) -> Option<Vec<String>> {
    let retained = scalar(e, "f");
    let metric = e.get_macro("Ctype").unwrap_or_default();
    let rotation = rotation(e, shown);
    let mut lines = Vec::new();
    let mut title = format!("Principal components/{metric}");
    if retained == 0.0 {
        lines.push("(no components retained)".to_string());
        title = format!("{title}/{metric}");
    }
    let rotated = rotation.as_deref().unwrap_or("(unrotated = principal)");
    lines.extend([
        String::new(),
        header(&title, "Number of obs", &count(scalar(e, "N"))),
        header("", "Number of comp.", &count(retained)),
        header("", "Trace", &number(scalar(e, "trace"), "%9.0g")),
        header(
            &format!("    Rotation: {rotated}"),
            "Rho",
            &number(scalar(e, "rho"), "%10.4f"),
        ),
        String::new(),
    ]);
    let variances = e.get_matrix(if rotation.is_some() { "r_Ev" } else { "Ev" })?;
    let table = Variances {
        x: &values(variances),
        total: scalar(e, "trace"),
        is_rotated: rotation.is_some(),
        is_oblique: rotation.is_some() && e.get_macro("r_class") == Some("oblique"),
        is_pca: true,
    };
    lines.extend(table.lines());
    if retained == 0.0 {
        return Some(lines);
    }

    let loadings = e.get_matrix(if rotation.is_some() { "r_L" } else { "L" })?;
    let title = if rotation.is_some() {
        "Rotated components "
    } else if shown.unrotated {
        "Unrotated principal components (eigenvectors) "
    } else {
        "Principal components (eigenvectors) "
    };
    let note = if shown.blanks > 0.0 {
        let limit = number(shown.blanks, "%9.0g");
        format!(" (blanks are abs(loading)<{})", limit.trim())
    } else {
        String::new()
    };
    lines.extend([String::new(), format!("{title}{note}"), String::new()]);
    let mut columns = matrix_columns(loadings, 10, &|_, _, x| x.abs() >= shown.blanks);
    let unexplained = values(e.get_matrix("Psi")?);
    columns.push(Column {
        head: " Unexplained ".into(),
        cells: (unexplained.iter())
            .map(|&x| number(x, "%12.4g") + " ")
            .collect(),
        after_bar: true,
    });
    let variables = names(&loadings.row_stripes);
    lines.extend(blocks("Variable", &variables, &columns, line_size));
    if rotation.is_some() {
        lines.extend(rotation_matrix(e, "Component", 10, line_size)?);
    }
    Some(lines)
}

// ---------------------------------------------------------------------------------------------
// alpha
// ---------------------------------------------------------------------------------------------

/// An item of `alpha`: its correlations with the scale and with the other items, and the mean of
/// the covariances and alpha of the scale without it. NaN is a missing value.
pub(crate) struct Item {
    pub(crate) rows: usize,
    pub(crate) is_reversed: bool,
    pub(crate) with_scale: f64,
    pub(crate) with_others: f64,
    pub(crate) between_others: f64,
    pub(crate) alpha_of_others: f64,
}

/// What `alpha` prints.
pub(crate) struct ScaleReport<'a> {
    pub(crate) names: &'a [String],
    pub(crate) reversed: &'a [bool],
    pub(crate) standardized: bool,
    pub(crate) between_items: f64,
    pub(crate) alpha: f64,
    /// `item`; empty without it.
    pub(crate) items: &'a [Item],
    /// `label`, per item.
    pub(crate) labels: Option<Vec<String>>,
    /// `detail`: the matrix of covariances or correlations, and of the numbers of rows.
    pub(crate) detail: Option<(&'a [f64], &'a [usize])>,
}

impl ScaleReport<'_> {
    pub(crate) fn print(&self, session: &mut StataSession) {
        let scale = if self.standardized {
            "mean(standardized items)"
        } else {
            "mean(unstandardized items)"
        };
        let line_size = session.linesize();
        let mut lines = vec![String::new(), format!("Test scale = {scale}")];
        if self.items.is_empty() {
            self.summary(&mut lines);
        } else {
            lines.push(String::new());
            match &self.labels {
                Some(labels) => self.labelled_items(&mut lines, labels, scale, line_size),
                None => self.items(&mut lines),
            }
        }
        if let Some((between, rows)) = self.detail {
            self.matrices(&mut lines, between, rows, line_size);
        }
        print(session, &lines);
    }

    fn summary(&self, lines: &mut Vec<String>) {
        let names = self.names.iter().zip(self.reversed);
        let reversed: Vec<&str> = names
            .filter_map(|(name, &is_reversed)| is_reversed.then_some(name.as_str()))
            .collect();
        if !reversed.is_empty() {
            let many = if reversed.len() > 1 { "s" } else { "" };
            lines.push(format!("Reversed item{many}:  {}", reversed.join(" ")));
        }
        let (what, format) = if self.standardized {
            ("correlation", "%10.4f")
        } else {
            ("covariance", "%9.0g")
        };
        let average = number(self.between_items, format);
        lines.push(String::new());
        let mut line = |label: &str, value: String| lines.push(format!("{label:<32}{value:>10}"));
        line(&format!("Average interitem {what}:"), average);
        line(
            "Number of items in the scale:",
            self.names.len().to_string(),
        );
        line(
            "Scale reliability coefficient:",
            number(self.alpha, "%10.4f"),
        );
    }

    fn items(&self, lines: &mut Vec<String>) {
        let (what, format) = if self.standardized {
            ("correlation     alpha", "%16.4f")
        } else {
            ("covariance      alpha", "%16.0g")
        };
        let rule = format!("-------------+{}", "-".repeat(65));
        lines.push(format!("{}Average", " ".repeat(60)));
        lines.push(format!(
            "{}Item-test     Item-rest       interitem",
            " ".repeat(29)
        ));
        lines.push(format!(
            "Item         |  Obs  Sign   correlation   correlation     {what}"
        ));
        lines.push(rule.clone());
        // Nine places at most, whatever the width of the column.
        let between = |x: f64| match self.standardized {
            true => number(x, format),
            false => format!("{:>16}", number(x, "%9.0g")),
        };
        for (name, item) in self.names.iter().zip(self.items) {
            lines.push(format!(
                "{:<13}|{:>5}    {}{}{}{}{}",
                abbreviated_name(name, 12),
                item.rows,
                if item.is_reversed { '-' } else { '+' },
                number(item.with_scale, "%13.4f"),
                number(item.with_others, "%14.4f"),
                between(item.between_others),
                number(item.alpha_of_others, "%12.4f"),
            ));
        }
        lines.push(rule);
        lines.push(format!(
            "Test scale   |{}{}{}",
            " ".repeat(37),
            between(self.between_items),
            number(self.alpha, "%12.4f"),
        ));
        lines.push("-".repeat(79));
    }

    /// The items with their labels, in the short form where the lines are below 100 places.
    fn labelled_items(
        &self,
        lines: &mut Vec<String>,
        labels: &[String],
        scale: &str,
        line_size: usize,
    ) {
        let is_short = line_size < 100;
        let std = self.standardized;
        // The mean of the covariances and alpha share their places.
        let pair = |between: f64, alpha: f64| {
            let (width, between, alpha) = match (is_short, std) {
                (true, true) => (17, number(between, "%9.3f"), number(alpha, "%8.3f")),
                (true, false) => {
                    let between = format!("   {:>6}", number(between, "%7.0g").trim_start());
                    (17, between, number(alpha, "%8.3f"))
                }
                (false, true) => (21, number(between, "%11.4f"), number(alpha, "%8.4f")),
                (false, false) => {
                    let between = format!("   {}", number(between, "%9.0g"));
                    (21, between, number(alpha, "%8.4f"))
                }
            };
            format!("{between}{:>1$}", alpha.trim(), width - between.len())
        };
        let before = if is_short { 18 } else { 31 };
        let start = 14 + before + if is_short { 17 } else { 21 } + 3;
        let longest = labels.iter().map(|label| label.chars().count()).max();
        let width = longest.unwrap_or(0).max(scale.len());
        let width = width.min(line_size.saturating_sub(start)).max(1);
        let rule = format!("-------------+{}", "-".repeat(start + width - 14));
        if is_short {
            let what = if std { "ii-cor" } else { "ii-cov" };
            lines.push(format!(
                "Items        | S  it-cor  ir-cor   {what}   alpha   Label"
            ));
        } else {
            let what = if std {
                " corr.     alpha"
            } else {
                " cov.      alpha"
            };
            lines.push(format!("{}Item-test  Item-rest  Interitem", " ".repeat(26)));
            lines.push(format!(
                "Item         |  Obs  Sign   corr.      corr.      {what}   Label"
            ));
        }
        lines.push(rule.clone());
        for ((name, item), label) in self.names.iter().zip(self.items).zip(labels) {
            let sign = if item.is_reversed { '-' } else { '+' };
            let (scale, others) = (item.with_scale, item.with_others);
            let first = if is_short {
                format!(
                    " {sign}{}{}",
                    number(scale, "%8.3f"),
                    number(others, "%8.3f")
                )
            } else {
                let (scale, others) = (number(scale, "%10.4f"), number(others, "%11.4f"));
                format!("{:>5}    {sign}{scale}{others}", item.rows)
            };
            let mut label = wrapped(label, width).into_iter();
            lines.push(format!(
                "{:<13}|{first}{}   {}",
                abbreviated_name(name, 12),
                pair(item.between_others, item.alpha_of_others),
                label.next().unwrap_or_default()
            ));
            let indent = " ".repeat(start + 2 - 14);
            lines.extend(label.map(|more| format!("             |{indent}{more}")));
        }
        lines.push(rule);
        let all = pair(self.between_items, self.alpha);
        lines.push(format!(
            "Test scale   |{}{all}   {scale}",
            " ".repeat(before)
        ));
        lines.push("-".repeat(start + width));
    }

    fn matrices(&self, lines: &mut Vec<String>, between: &[f64], rows: &[usize], line_size: usize) {
        let what = if self.standardized {
            "correlations"
        } else {
            "covariances"
        };
        let reversed = if self.reversed.contains(&true) {
            " (reverse applied)"
        } else {
            ""
        };
        let is_same = rows.iter().all(|&n| n == rows[0]);
        let obs = if is_same {
            format!("{} in all pairs", rows[0])
        } else {
            "pairwise, see below".to_string()
        };
        lines.extend([
            String::new(),
            format!("Interitem {what}{reversed} (obs={obs})"),
            String::new(),
        ]);
        let cell = |x: &f64| number(*x, "%9.4f").trim().to_string();
        lines.extend(triangle(
            self.names,
            &between.iter().map(cell).collect::<Vec<_>>(),
            line_size,
        ));
        if !is_same {
            lines.extend(["", "Pairwise number of observations", ""].map(String::from));
            let cells: Vec<String> = rows.iter().map(usize::to_string).collect();
            lines.extend(triangle(self.names, &cells, line_size));
        }
    }
}

/// The part of a symmetric matrix on and below its diagonal, without lines around it.
fn triangle(names: &[String], cells: &[String], line_size: usize) -> Vec<String> {
    let k = names.len();
    let longest = |texts: &[String]| texts.iter().map(|t| t.chars().count()).max().unwrap_or(0);
    let label = longest(names);
    let width = longest(cells).max(label) + 2;
    let per_block = (line_size.saturating_sub(label + 1) / width).max(1);
    let mut lines = Vec::new();
    for from in (0..k).step_by(per_block) {
        let to = (from + per_block).min(k);
        if from > 0 {
            lines.push(String::new());
        }
        let heads = names[from..to].iter().map(|name| format!("{name:>width$}"));
        lines.push(" ".repeat(label) + &heads.collect::<String>());
        for i in from..k {
            let row = (from..to.min(i + 1)).map(|j| format!("{:>width$}", cells[i * k + j]));
            lines.push(format!("{:>label$}{}", names[i], row.collect::<String>()));
        }
    }
    lines
}

// ---------------------------------------------------------------------------------------------
// varsoc
// ---------------------------------------------------------------------------------------------

/// What `varsoc` prints.
pub(crate) struct LagOrders<'a> {
    pub(crate) lutkepohl: bool,
    /// First and last time, in the format of the time variable.
    pub(crate) times: (String, String),
    pub(crate) gaps: usize,
    pub(crate) rows: usize,
    /// Per lag order: the lag, the log likelihood, the test against the order before (statistic,
    /// degrees of freedom, p-value) and the criteria FPE, AIC, HQIC and SBIC.
    pub(crate) orders: &'a [[MatrixCell; 9]],
    /// A line after so many orders; none for 0.
    pub(crate) separator: usize,
    pub(crate) level: f64,
    pub(crate) endogenous: &'a [String],
    pub(crate) exogenous: &'a [String],
    pub(crate) constant: bool,
}

impl LagOrders<'_> {
    pub(crate) fn print(&self, session: &mut StataSession) {
        let cell = |order: &[MatrixCell; 9], column: usize| match order[column] {
            MatrixCell::Finite(x) => Some(x),
            MatrixCell::Missing(_) => None,
        };
        // The highest order that adds to the one before, and the lowest value of each criterion.
        let best = |column: usize| {
            let known = self.orders.iter().enumerate();
            let known = known.filter_map(|(i, order)| Some((i, cell(order, column)?)));
            match column {
                2 => {
                    let adds = |i: &usize| {
                        cell(&self.orders[*i], 4).is_some_and(|p| p < 1.0 - self.level / 100.0)
                    };
                    (0..self.orders.len()).rev().find(adds)
                }
                _ => known.min_by(|a, b| a.1.total_cmp(&b.1)).map(|(i, _)| i),
            }
        };
        let best = [2, 5, 6, 7, 8].map(|column| (column, best(column)));

        let sample = format!(
            "   Sample: {} thru {}{}",
            self.times.0,
            self.times.1,
            match self.gaps {
                0 => "",
                1 => ", but with a gap",
                _ => ", but with gaps",
            }
        );
        let rows = format!("Number of obs = {}", count(self.rows as f64));
        let gap = 78_usize
            .saturating_sub(sample.chars().count())
            .max(rows.len() + 1);
        let edge = format!("  +{}+", "-".repeat(75));
        let rule = format!("  |-----+{}|", "-".repeat(69));
        let title = if self.lutkepohl {
            "Lutkepohl's lag"
        } else {
            "Lag"
        };
        let mut lines = vec![
            String::new(),
            format!("{title}-order selection criteria"),
            String::new(),
            format!("{sample}{rows:>gap$}"),
            edge.clone(),
            "  | Lag |    LL      LR      df    p     FPE       AIC      HQIC      SBIC    |"
                .into(),
            rule.clone(),
        ];
        for (i, order) in self.orders.iter().enumerate() {
            if i > 0 && self.separator > 0 && i % self.separator == 0 {
                lines.push(rule.clone());
            }
            let show = |column: usize, format: &str| match order[column] {
                MatrixCell::Missing(StataMissing::Dot) => number(f64::NAN, format),
                MatrixCell::Missing(_) => " ".repeat(number(0.0, format).len()),
                MatrixCell::Finite(x) => number(x, format),
            };
            let starred = |column: usize, format: &str| {
                let is_best = best.contains(&(column, Some(i)));
                show(column, format) + if is_best { "*" } else { " " }
            };
            lines.push(format!(
                "  |{} | {} {}{}{}{} {} {} {} |",
                show(0, "%4.0f"),
                show(1, "%8.0g"),
                starred(2, "%7.0g"),
                show(3, "%4.0f"),
                show(4, "%7.3f"),
                starred(5, "%8.0g"),
                starred(6, "%8.0g"),
                starred(7, "%8.0g"),
                starred(8, "%8.0g"),
            ));
        }
        lines.push(edge);
        lines.push("   * optimal lag".into());
        let line_size = session.linesize();
        let mut list = |label: &str, names: &[String]| {
            let mut line = label.to_string();
            for name in names {
                if line.len() > label.len() && line.len() + 1 + name.trim().len() >= line_size {
                    lines.push(std::mem::replace(&mut line, " ".repeat(15)));
                }
                line.push(' ');
                line.push_str(if line.trim().is_empty() {
                    name.trim()
                } else {
                    name
                });
            }
            if names.is_empty() {
                line.push(' ');
            }
            lines.push(line);
        };
        list("   Endogenous:", self.endogenous);
        let mut exogenous = self.exogenous.to_vec();
        if self.constant {
            let gap = if exogenous.is_empty() { "" } else { " " };
            exogenous.push(format!("{gap}_cons"));
        }
        list("    Exogenous:", &exogenous);
        print(session, &lines);
    }
}
