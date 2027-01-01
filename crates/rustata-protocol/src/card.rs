//! Estimation cards: a transport-ready view of the active `e()` results with deterministic
//! LaTeX, Markdown and CSV exports.

use rustata_kernel::estimation::postest::invttail;
use rustata_kernel::{MatrixCell, StataMatrix, StataScalar, StataSession};
use serde::{Deserialize, Serialize};
use statrs::distribution::{ContinuousCDF, Normal, StudentsT};

/// Default confidence level when neither the request nor `e(level)` names one.
pub const DEFAULT_LEVEL: f64 = 95.0;

/// `e()` scalars surfaced as card statistics, in display order, with their labels.
const CARD_STATS: [(&str, &str); 10] = [
    ("N", "Observations"),
    ("N_clust", "Clusters"),
    ("r2", "R-squared"),
    ("r2_a", "Adj. R-squared"),
    ("r2_within", "Within R-squared"),
    ("r2_p", "Pseudo R-squared"),
    ("F", "F statistic"),
    ("chi2", "Chi-squared"),
    ("ll", "Log likelihood"),
    ("rmse", "Root MSE"),
];

/// One coefficient row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CardCoefficient {
    pub equation: Option<String>,
    pub term: String,
    pub estimate: f64,
    pub std_error: Option<f64>,
    pub statistic: Option<f64>,
    pub p_value: Option<f64>,
    pub ci_low: Option<f64>,
    pub ci_high: Option<f64>,
    /// Omitted or base-level term (zero coefficient with zero variance).
    pub omitted: bool,
}

/// One model statistic.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CardStat {
    pub name: String,
    pub label: String,
    pub value: f64,
}

/// Summary of the active estimation results.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EstimationCard {
    pub cmd: String,
    pub cmdline: Option<String>,
    pub title: Option<String>,
    pub depvar: Option<String>,
    pub vce: Option<String>,
    pub n_obs: Option<f64>,
    /// `"t"` when `e(df_r)` is present, otherwise `"z"`.
    pub statistic: String,
    pub df_r: Option<f64>,
    pub level: f64,
    pub coefficients: Vec<CardCoefficient>,
    pub stats: Vec<CardStat>,
    pub estimation_generation: u64,
}

/// Export formats of [`EstimationCard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportFormat {
    Latex,
    Markdown,
    Csv,
}

impl ExportFormat {
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "latex" | "tex" => Some(Self::Latex),
            "markdown" | "md" => Some(Self::Markdown),
            "csv" => Some(Self::Csv),
            _ => None,
        }
    }
}

fn scalar_value(value: Option<&StataScalar>) -> Option<f64> {
    match value {
        Some(StataScalar::Float(v)) if v.is_finite() => Some(*v),
        _ => None,
    }
}

fn nonempty(value: Option<&String>) -> Option<String> {
    value.filter(|text| !text.trim().is_empty()).cloned()
}

fn cell(matrix: &StataMatrix, row: usize, col: usize) -> Option<f64> {
    match matrix.values.get(row * matrix.cols + col) {
        Some(MatrixCell::Finite(v)) => Some(*v),
        _ => None,
    }
}

fn equation_name(raw: &str) -> Option<String> {
    (!raw.is_empty() && raw != "_").then(|| raw.to_string())
}

impl EstimationCard {
    /// The card for the session's active `e()` results, or `None` when there is no `e(b)`.
    #[must_use]
    pub fn from_session(session: &StataSession, level: Option<f64>) -> Option<Self> {
        let e = session.e_returns();
        let cmd = nonempty(e.macros.get("cmd"))?;
        let b = e.matrices.get("b")?;
        if b.rows != 1 || b.cols == 0 {
            return None;
        }
        let v = e
            .matrices
            .get("V")
            .filter(|v| v.rows == b.cols && v.cols == b.cols);
        let df_r = scalar_value(e.scalars.get("df_r")).filter(|df| *df > 0.0);
        let level = level
            .or_else(|| scalar_value(e.scalars.get("level")))
            .filter(|level| (1.0..100.0).contains(level))
            .unwrap_or(DEFAULT_LEVEL);
        let critical = critical_value(df_r, level);
        let coefficients = (0..b.cols)
            .map(|col| {
                let (eq, term) = b
                    .col_stripes
                    .get(col)
                    .cloned()
                    .unwrap_or_else(|| (String::new(), format!("c{}", col + 1)));
                let estimate = cell(b, 0, col).unwrap_or(f64::NAN);
                let variance = v.and_then(|v| cell(v, col, col));
                let std_error = variance.filter(|var| *var >= 0.0).map(f64::sqrt);
                let usable_se = std_error.filter(|se| *se > 0.0 && se.is_finite());
                let statistic = usable_se.map(|se| estimate / se);
                let p_value = statistic.map(|stat| two_sided_p(df_r, stat));
                let (ci_low, ci_high) = match (usable_se, critical) {
                    (Some(se), Some(crit)) => {
                        (Some(estimate - crit * se), Some(estimate + crit * se))
                    }
                    _ => (None, None),
                };
                CardCoefficient {
                    equation: equation_name(&eq),
                    term,
                    estimate,
                    std_error,
                    statistic,
                    p_value,
                    ci_low,
                    ci_high,
                    omitted: estimate == 0.0 && std_error.is_none_or(|se| se == 0.0),
                }
            })
            .collect();
        let stats = CARD_STATS
            .iter()
            .filter_map(|(name, label)| {
                scalar_value(e.scalars.get(name)).map(|value| CardStat {
                    name: (*name).to_string(),
                    label: (*label).to_string(),
                    value,
                })
            })
            .collect();
        Some(Self {
            cmd,
            cmdline: nonempty(e.macros.get("cmdline")),
            title: nonempty(e.macros.get("title")),
            depvar: nonempty(e.macros.get("depvar")),
            vce: nonempty(e.macros.get("vce")),
            n_obs: scalar_value(e.scalars.get("N")),
            statistic: if df_r.is_some() { "t" } else { "z" }.to_string(),
            df_r,
            level,
            coefficients,
            stats,
            estimation_generation: session.estimation_generation(),
        })
    }

    /// Render in `format`.
    #[must_use]
    pub fn export(&self, format: ExportFormat) -> String {
        match format {
            ExportFormat::Latex => self.to_latex(),
            ExportFormat::Markdown => self.to_markdown(),
            ExportFormat::Csv => self.to_csv(),
        }
    }

    fn term_label(coef: &CardCoefficient) -> String {
        match &coef.equation {
            Some(eq) => format!("{eq}:{}", coef.term),
            None => coef.term.clone(),
        }
    }

    fn header_model(&self) -> String {
        self.depvar.clone().unwrap_or_else(|| self.cmd.clone())
    }

    /// A self-contained `tabular` (no package or macro dependencies).
    #[must_use]
    pub fn to_latex(&self) -> String {
        let mut out = String::new();
        out.push_str("\\begin{tabular}{lc}\n\\hline\\hline\n");
        out.push_str(" & (1) \\\\\n");
        out.push_str(&format!(" & {} \\\\\n", latex_escape(&self.header_model())));
        out.push_str("\\hline\n");
        for coef in &self.coefficients {
            let stars = coef.p_value.map(stars).unwrap_or_default();
            let star_tex = if stars.is_empty() {
                String::new()
            } else {
                format!("$^{{{stars}}}$")
            };
            out.push_str(&format!(
                "{} & {}{star_tex} \\\\\n",
                latex_escape(&Self::term_label(coef)),
                fmt_fixed(coef.estimate, 3)
            ));
            if let Some(se) = coef.std_error.filter(|_| !coef.omitted) {
                out.push_str(&format!(" & ({}) \\\\\n", fmt_fixed(se, 3)));
            }
        }
        out.push_str("\\hline\n");
        for stat in &self.stats {
            out.push_str(&format!(
                "{} & {} \\\\\n",
                latex_escape(&stat.label),
                fmt_stat(stat)
            ));
        }
        out.push_str("\\hline\\hline\n");
        out.push_str(&format!(
            "\\multicolumn{{2}}{{l}}{{\\footnotesize {} in parentheses}} \\\\\n",
            self.se_label()
        ));
        out.push_str("\\multicolumn{2}{l}{\\footnotesize $^{*}$ $p<0.1$, $^{**}$ $p<0.05$, $^{***}$ $p<0.01$} \\\\\n");
        out.push_str("\\end{tabular}\n");
        out
    }

    /// A GitHub-flavored Markdown coefficient table plus a statistics table.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "**{}** — dependent variable: {}\n\n",
            markdown_escape(&self.cmd),
            markdown_escape(&self.header_model())
        ));
        out.push_str(&format!(
            "| Term | Estimate | Std. err. | {} | p | {}% CI |\n",
            self.statistic,
            fmt_level(self.level)
        ));
        out.push_str("|:---|---:|---:|---:|---:|:---:|\n");
        for coef in &self.coefficients {
            let stars = coef.p_value.map(stars).unwrap_or_default();
            let ci = match (coef.ci_low, coef.ci_high) {
                (Some(lo), Some(hi)) => format!("[{}, {}]", fmt_fixed(lo, 3), fmt_fixed(hi, 3)),
                _ => String::new(),
            };
            out.push_str(&format!(
                "| {} | {}{} | {} | {} | {} | {} |\n",
                markdown_escape(&Self::term_label(coef)),
                fmt_fixed(coef.estimate, 3),
                markdown_escape(stars),
                coef.std_error.map(|v| fmt_fixed(v, 3)).unwrap_or_default(),
                coef.statistic.map(|v| fmt_fixed(v, 2)).unwrap_or_default(),
                coef.p_value.map(|v| fmt_fixed(v, 3)).unwrap_or_default(),
                ci
            ));
        }
        if !self.stats.is_empty() {
            out.push_str("\n| Statistic | Value |\n|:---|---:|\n");
            for stat in &self.stats {
                out.push_str(&format!(
                    "| {} | {} |\n",
                    markdown_escape(&stat.label),
                    fmt_stat(stat)
                ));
            }
        }
        out.push_str("\n\\* p<0.1, \\*\\* p<0.05, \\*\\*\\* p<0.01\n");
        out
    }

    /// RFC 4180 CSV of the coefficient rows at full (round-trip) precision.
    #[must_use]
    pub fn to_csv(&self) -> String {
        let mut out =
            String::from("equation,term,estimate,std_error,statistic,p_value,ci_low,ci_high\r\n");
        for coef in &self.coefficients {
            let fields = [
                csv_field(coef.equation.as_deref().unwrap_or("")),
                csv_field(&coef.term),
                fmt_full(Some(coef.estimate)),
                fmt_full(coef.std_error),
                fmt_full(coef.statistic),
                fmt_full(coef.p_value),
                fmt_full(coef.ci_low),
                fmt_full(coef.ci_high),
            ];
            out.push_str(&fields.join(","));
            out.push_str("\r\n");
        }
        out
    }

    fn se_label(&self) -> &'static str {
        match self.vce.as_deref() {
            Some("robust") => "Robust standard errors",
            Some("cluster") => "Clustered standard errors",
            _ => "Standard errors",
        }
    }
}

fn critical_value(df_r: Option<f64>, level: f64) -> Option<f64> {
    let tail = (1.0 - level / 100.0) / 2.0;
    let value = match df_r {
        Some(df) => invttail(df, tail),
        None => Normal::new(0.0, 1.0).ok()?.inverse_cdf(1.0 - tail),
    };
    value.is_finite().then_some(value)
}

fn two_sided_p(df_r: Option<f64>, statistic: f64) -> f64 {
    let tail = match df_r {
        Some(df) => StudentsT::new(0.0, 1.0, df)
            .ok()
            .map(|dist| dist.sf(statistic.abs())),
        None => Normal::new(0.0, 1.0)
            .ok()
            .map(|dist| dist.sf(statistic.abs())),
    };
    tail.map_or(f64::NAN, |tail| (2.0 * tail).min(1.0))
}

fn stars(p: f64) -> &'static str {
    if p < 0.01 {
        "***"
    } else if p < 0.05 {
        "**"
    } else if p < 0.1 {
        "*"
    } else {
        ""
    }
}

/// Fixed-decimal rendering with `-0.000` normalized to `0.000`.
fn fmt_fixed(value: f64, decimals: usize) -> String {
    if !value.is_finite() {
        return ".".to_string();
    }
    let text = format!("{value:.decimals$}");
    if text.starts_with('-') && text[1..].chars().all(|c| c == '0' || c == '.') {
        text[1..].to_string()
    } else {
        text
    }
}

fn fmt_stat(stat: &CardStat) -> String {
    if matches!(stat.name.as_str(), "N" | "N_clust") && stat.value.fract() == 0.0 {
        format!("{}", stat.value as i64)
    } else {
        fmt_fixed(stat.value, 3)
    }
}

fn fmt_level(level: f64) -> String {
    if level.fract() == 0.0 {
        format!("{}", level as i64)
    } else {
        format!("{level}")
    }
}

fn fmt_full(value: Option<f64>) -> String {
    match value {
        Some(v) if v.is_finite() => format!("{v}"),
        _ => String::new(),
    }
}

fn csv_field(text: &str) -> String {
    if text.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text.to_string()
    }
}

fn latex_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\textbackslash{}"),
            '&' | '%' | '$' | '#' | '_' | '{' | '}' => {
                out.push('\\');
                out.push(ch);
            }
            '~' => out.push_str("\\textasciitilde{}"),
            '^' => out.push_str("\\textasciicircum{}"),
            _ => out.push(ch),
        }
    }
    out
}

fn markdown_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if matches!(ch, '|' | '*' | '_' | '`' | '\\' | '[' | ']' | '<' | '>') {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formatting_helpers_are_deterministic() {
        assert_eq!(fmt_fixed(-0.0001, 3), "0.000");
        assert_eq!(fmt_fixed(1.23456, 3), "1.235");
        assert_eq!(stars(0.001), "***");
        assert_eq!(stars(0.03), "**");
        assert_eq!(stars(0.07), "*");
        assert_eq!(stars(0.5), "");
        assert_eq!(latex_escape("a_b&c"), "a\\_b\\&c");
        assert_eq!(markdown_escape("_cons|x"), "\\_cons\\|x");
        assert_eq!(csv_field("a,b"), "\"a,b\"");
    }

    #[test]
    fn critical_values_match_known_quantiles() {
        let z = critical_value(None, 95.0).unwrap();
        assert!((z - 1.959_963_984_540_054).abs() < 1e-9);
        let t = critical_value(Some(10.0), 95.0).unwrap();
        assert!((t - 2.228_138_851_986_274).abs() < 1e-6);
        for df in [1e5, 1e7, 1e9] {
            let t = critical_value(Some(df), 95.0).unwrap();
            let expected = z + (z.powi(3) + z) / (4.0 * df);
            assert!((t - expected).abs() < 1e-8, "df {df}: {t}");
        }
        let p = two_sided_p(None, 1.959_963_984_540_054);
        assert!((p - 0.05).abs() < 1e-9);
    }
}
