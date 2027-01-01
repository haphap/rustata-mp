//! `stsum [if] [in] [, by(varlist) noshow]`: time at risk, incidence rate, number of subjects and
//! quartiles of the survival time of `stset` data.
//!
//! Black-box Stata 19.5: `r()` holds the results of all groups together, without the rows that miss
//! a value in `by()`; an error leaves it empty. The `stset` weights count in all of them. A quartile
//! is the first time at which the Kaplan-Meier estimate, rounded to `float`, is not above 0.75, 0.5
//! or 0.25. A sample of one record has none.

use crate::commands::vars_egen::lookup_value_label;
use crate::commands::{
    eval_row_mask, extract_if_in, parse_options, resolve_varlist, split_options,
};
use crate::dataset::{StataNum, StataValue};
use crate::estimation::group_numbers::number_rows;
use crate::estimation::ml_common::abbrev;
use crate::estimation::sample::extract_weight_clause;
use crate::estimation::survival::{
    ByTime, Groups, Records, RiskSets, each_point, is_missing, require_stset,
};
use crate::runtime::expr_ext::format_display_padded;
use crate::session::{SessionError, StataScalar, StataSession};

struct Summary {
    risk: f64,
    rate: f64,
    subjects: f64,
    /// The times by which 25%, 50% and 75% have failed; not a number if that never happens.
    quartiles: [f64; 3],
}

/// The subject of each record, and how many numbers these have. Records without an id are one subject,
/// and so are all if the variable is gone.
fn number_subjects(session: &StataSession, records: &Records, id: &str) -> (Vec<u32>, usize) {
    let Some(id) = session.dataset().variable(id) else {
        return (vec![0; records.len()], 1);
    };
    let (mut subjects, count) = number_rows(id.data(), &records.rows);
    if id.data().has_any_missing() {
        for (subject, &row) in subjects.iter_mut().zip(&records.rows) {
            if is_missing(id.data(), row) {
                *subject = count as u32;
            }
        }
    }
    (subjects, count + 1)
}

/// The sums over some records, in the order of the data. A subject counts in it with its first one.
struct Sums<'a> {
    records: &'a Records,
    subjects: Option<Vec<u32>>,
    /// The last sum in which a subject was seen.
    seen: Vec<u32>,
    sums: u32,
}

impl<'a> Sums<'a> {
    fn new(session: &StataSession, records: &'a Records, id: Option<&str>) -> Self {
        let numbered = id.map(|id| number_subjects(session, records, id));
        let (subjects, count) = numbered.map_or((None, 0), |(all, count)| (Some(all), count));
        Self {
            records,
            subjects,
            seen: vec![0; count],
            sums: 0,
        }
    }

    /// The summary of `members`, which are the records of a stratum of `risk`.
    fn summarize(&mut self, members: &[u32], risk: &mut RiskSets, stratum: usize) -> Summary {
        let records = self.records;
        self.sums += 1;
        let members = || members.iter().map(|&record| record as usize);
        let at_risk = |i: usize| records.weight(i) * (records.end[i] - records.start[i]);
        let risk_sum: f64 = members().map(at_risk).sum();
        let failed = members().filter(|&i| records.failed[i]);
        let failures: f64 = failed.map(|i| records.weight(i)).sum();
        let is_new = |i: &usize| match &self.subjects {
            None => true,
            Some(subjects) => {
                let seen = &mut self.seen[subjects[*i] as usize];
                std::mem::replace(seen, self.sums) != self.sums
            }
        };
        let subjects = members().filter(is_new).map(|i| records.weight(i)).sum();
        let mut quartiles = [f64::NAN; 3];
        if members().nth(1).is_some() {
            each_point(risk, stratum, |point, _| {
                for (quartile, left) in quartiles.iter_mut().zip([0.75, 0.5, 0.25]) {
                    if quartile.is_nan() && point.survivor as f32 <= left {
                        *quartile = point.time;
                    }
                }
            });
        }
        Summary {
            risk: risk_sum,
            rate: failures / risk_sum,
            subjects,
            quartiles,
        }
    }
}

/// The value of `var` in `row` as the table shows it.
fn cell_text(session: &StataSession, var: &str, row: usize) -> Option<String> {
    let ds = session.dataset();
    let var = ds.variable(var)?;
    Some(match var.data().get(row)? {
        StataValue::Numeric(number) => match lookup_value_label(ds, var, number) {
            Some(label) => label.to_string(),
            None => format_display_padded(number, &var.display_format)?
                .trim()
                .to_string(),
        },
        text => crate::byte_text::bytes_to_text(text.as_bytes_if_string()?).into_owned(),
    })
}

/// Execute `stsum`.
pub fn exec_stsum(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    session.r_returns_mut().clear();
    require_stset(session)?;
    let (main, opts_raw) = split_options(rest);
    let (mut by, mut show) = (None, None);
    for opt in parse_options(opts_raw)? {
        let name = opt.raw_name.as_str();
        let slot = match opt.arg {
            Some(_) if name == "by" => &mut by,
            None if abbrev(name, "noshow", 4) || abbrev(name, "show", 2) => &mut show,
            _ => return Err(SessionError::option_not_allowed(name)),
        };
        if slot.replace(opt.arg.unwrap_or_default()).is_some() {
            return Err(SessionError::option_not_allowed(name));
        }
    }
    let (head, weight) = extract_weight_clause(main)?;
    let (head, if_expr, in_range) = extract_if_in(&head)?;
    if weight.is_some() || !head.trim().is_empty() {
        return Err(SessionError::runtime(101, "varlist or weights not allowed"));
    }
    let by = match by.as_deref().map(str::trim) {
        Some(list) if !list.is_empty() => resolve_varlist(session.dataset(), list, false)?,
        _ => Vec::new(),
    };
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let mut records = Records::read(session, &mask)?;
    records.keep_complete(session.dataset(), &by);
    if records.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let st_id = session.dataset().characteristic("_dta", "st_id");
    let id = st_id.filter(|id| !id.is_empty());
    let threads = session.processors();
    let ends = ByTime::new(records.end.iter().copied().enumerate(), threads);
    let all: Vec<u32> = (0..records.len() as u32).collect();
    let mut sums = Sums::new(session, &records, id);

    let mut lines = Vec::new();
    if !by.is_empty() && session.output_enabled() {
        let groups = Groups::sorted(session.dataset(), &by, &records);
        let (members, offsets) = groups.split(&all, |record| record as usize);
        let mut risk = RiskSets::new(&records, ends.clone(), Some(&groups), None, threads);
        for (group, at) in offsets.windows(2).enumerate() {
            let row = records.rows[groups.first[group]];
            let cell = |var: &String| cell_text(session, var, row);
            let label = by.iter().filter_map(cell).collect::<Vec<_>>().join(" ");
            let members = &members[at[0]..at[1]];
            lines.push((label, sums.summarize(members, &mut risk, group)));
        }
    }
    let mut risk = RiskSets::new(&records, ends, None, None, threads);
    let total = sums.summarize(&all, &mut risk, 0);
    post(session, &total);
    if session.output_enabled() {
        show_table(session, &by.join(" "), lines, total);
    }
    Ok(())
}

/// `r()` as `by ...: stsum` leaves it if its last group has no observations.
pub(crate) fn post_empty(session: &mut StataSession) {
    let none = Summary {
        risk: -0.0,
        rate: f64::NAN,
        subjects: -0.0,
        quartiles: [f64::NAN; 3],
    };
    post(session, &none);
}

fn post(session: &mut StataSession, total: &Summary) {
    let [p25, p50, p75] = total.quartiles;
    let names = ["p75", "p50", "p25", "risk", "ir", "N_sub"];
    let values = [p75, p50, p25, total.risk, total.rate, total.subjects];
    for (name, value) in names.into_iter().zip(values) {
        let value = StataScalar::from_f64(value);
        session.r_returns_mut().set_scalar(name, value);
    }
}

fn show_table(
    session: &mut StataSession,
    title: &str,
    mut lines: Vec<(String, Summary)>,
    total: Summary,
) {
    let grouped = !lines.is_empty();
    lines.push(("Total".to_string(), total));
    let width = lines.iter().map(|(label, _)| label.chars().count());
    let width = width.chain([title.chars().count(), 8]).max().unwrap_or(8);
    let rule = format!("{}-+-{}", "-".repeat(width), "-".repeat(66));
    let above = "                Incidence     Number of  |------ Survival time -----|";
    let below = " Time at risk        rate      subjects      25%        50%        75%";
    for (title, columns) in [("", above), (title, below)] {
        session.write_output_line(&format!("{title:width$} |{columns}"));
    }
    session.write_output_line(&rule);
    let last = lines.len() - 1;
    for (i, (label, s)) in lines.iter().enumerate() {
        if grouped && i == last {
            session.write_output_line(&rule);
        }
        let [p25, p50, p75] = s.quartiles;
        let values = [s.risk, s.rate, s.subjects, p25, p50, p75];
        let widths = [12, 10, 12, 9, 9, 9];
        let cells = values.into_iter().zip(widths).map(|(value, width)| {
            format_display_padded(StataNum::from_f64(value), &format!("%{width}.0g"))
        });
        let cells: Vec<_> = cells.flatten().collect();
        session.write_output_line(&format!("{label:>width$} | {}", cells.join("  ")));
    }
}
