mod summary_text;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::byte_text::{display_text, is_escape};
use crate::commands::column_numbers::{MaskRows, Rows, Work, in_turn};
use crate::commands::stats::resolve_varlist_as_listed;
use crate::commands::vars_egen::label_key;
use crate::commands::{
    RowSelection, eval_row_selection, extract_if_in, parse_options, resolve_varlist,
    resolve_varlist_repeats, split_options,
};
use crate::dataset::dta_io::{DtaSelector, DtaSubset};
use crate::dataset::ts_ops::{materialize_ts_columns, with_ts_columns};
use crate::dataset::{
    ColumnData, StataDataset, StataNum, StataStorageType, StataValue, StataVariable, StrLValue,
};
use crate::estimation::factor::{
    BaseSpec, FactorAtom, InteractionTerm, expand_plain_wildcards, parse_factor_varlist,
    split_varlist_tokens,
};
use crate::runtime::expr_ext::{
    DisplayFormat, display_width, parse_display_format, write_display_trimmed,
};
use crate::session::{
    ReturnStore, SessionError, StataMissing, StataScalar, StataSession, format_stata_number,
};

pub(crate) use summary_text::{SummaryStyle, SummaryTable, print_detail};

/// Execute `count [if] [in]`, storing `r(N)` and printing the count.
pub fn exec_count(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    if !opts_raw.trim().is_empty() {
        return Err(SessionError::syntax("options not allowed on count"));
    }
    let (prefix, if_expr, in_range) = extract_if_in(main)?;
    if !prefix.is_empty() {
        return Err(SessionError::runtime(101, "varlist not allowed"));
    }
    let selection = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    let count = selection.count();

    session.r_returns_mut().clear();
    session
        .r_returns_mut()
        .set_scalar("N", StataScalar::Float(count as f64));
    if session.output_enabled() {
        session.write_output_line(&format!("  {count}"));
    }
    Ok(())
}

/// Execute `summarize [varlist] [if] [in] [, meanonly detail]`.
///
/// Default summary statistics set `r(N)`, `r(sum_w)`, `r(mean)`, `r(Var)`, `r(sd)`, `r(min)`,
/// `r(max)`, and `r(sum)` for the last variable in `varlist` (matching Stata).
/// `summarize, detail` is refused here and returns `_rc = 199`.
pub fn exec_summarize(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    // The columns of `L.g` in `i.L.g` or `L(1/2)g#h` last as long as the command.
    with_ts_columns(session, true, |session| summarize(session, rest))
}

fn summarize(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let opts = parse_options(opts_raw)?;

    let mut meanonly = false;
    let mut style = SummaryStyle::default();
    for opt in opts {
        let lower = opt.name.to_ascii_lowercase();
        if style.read(&opt)? {
            continue;
        }
        if opt.arg.is_some() {
            return Err(SessionError::syntax(format!(
                "option {}() not allowed on summarize",
                opt.name
            )));
        }
        if matches!(
            lower.as_str(),
            "d" | "de" | "det" | "deta" | "detai" | "detail"
        ) {
            return Err(SessionError::not_implemented("summarize, detail"));
        }
        if matches!(
            lower.as_str(),
            "mean" | "meano" | "meanon" | "meanonl" | "meanonly"
        ) {
            meanonly = true;
            continue;
        }
        return Err(SessionError::syntax(format!(
            "option {} not allowed on summarize",
            opt.name
        )));
    }

    let (varlist_raw, if_expr, in_range) = extract_if_in(main)?;
    let selection = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    let cols = resolve_summarize_columns(session, &varlist_raw, &selection, None)?;
    let emit_output = !meanonly && session.output_enabled();
    let mut table =
        (emit_output && !cols.is_empty()).then(|| SummaryTable::new(session, style, false));

    // Store r() from the last summarized variable (matching Stata).
    let mut last_stats: Option<SummaryStats> = None;

    // When output is suppressed (`quietly` or `meanonly`), only the last variable's stats
    // are needed for `r()`.
    let cols = if emit_output {
        &cols[..]
    } else {
        &cols[cols.len().saturating_sub(1)..]
    };
    let data = session.dataset();
    let columns: Vec<Option<&ColumnData>> = cols.iter().map(|item| item.column(data)).collect();
    let rows = selection.count();
    let work = Work {
        numbers: cols.len() * rows,
        shared_from: 1 << 20,
        held: 0,
    };
    let summaries = in_turn(session.processors(), cols.len(), &work, |_, k| {
        match (&cols[k], columns[k]) {
            (SummarizeCol::Virtual { values, .. }, _) => {
                compute_summary_stats_virtual(values, !meanonly)
            }
            (SummarizeCol::Var(_), column) => compute_summary_stats_selection(
                column.expect("resolved variable"),
                &selection,
                !meanonly,
            ),
        }
    });

    for (item, stats) in cols.iter().zip(summaries) {
        let row = item.row();
        if let Some(table) = table
            .as_mut()
            .filter(|_| row != CellRow::Hidden || stats.n == 0)
        {
            let counts = [stats.n as f64; 2];
            table.row(session, item.name(), row, counts, stats.shown());
        }
        last_stats = Some(stats);
    }

    session.r_returns_mut().clear();
    if let Some(stats) = last_stats {
        session
            .r_returns_mut()
            .set_scalar("N", StataScalar::Float(stats.n as f64));
        session
            .r_returns_mut()
            .set_scalar("sum_w", StataScalar::Float(stats.n as f64));
        if stats.n > 0 {
            session
                .r_returns_mut()
                .set_scalar("mean", StataScalar::from_f64(stats.mean.unwrap()));
            session
                .r_returns_mut()
                .set_scalar("min", StataScalar::from_f64(stats.min.unwrap()));
            session
                .r_returns_mut()
                .set_scalar("max", StataScalar::from_f64(stats.max.unwrap()));
            session
                .r_returns_mut()
                .set_scalar("sum", StataScalar::from_f64(stats.sum));
            if !meanonly {
                session.r_returns_mut().set_scalar(
                    "Var",
                    match stats.var {
                        Some(v) => StataScalar::from_f64(v),
                        None => StataScalar::Missing(StataMissing::Dot),
                    },
                );
                session.r_returns_mut().set_scalar(
                    "sd",
                    match stats.sd {
                        Some(v) => StataScalar::from_f64(v),
                        None => StataScalar::Missing(StataMissing::Dot),
                    },
                );
            }
        } else {
            session
                .r_returns_mut()
                .set_scalar("sum", StataScalar::Float(0.0));
        }
    } else {
        session
            .r_returns_mut()
            .set_scalar("N", StataScalar::Float(0.0));
    }

    Ok(())
}

/// What `summarize` prints for a factor cell.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum CellRow {
    Numbers,
    /// No row has these levels.
    Empty,
    /// `1o.g`, `o.x`: zeros in `r()`.
    Omitted,
    /// The base the list names, `2` in `ib2.g`: no line, and zeros in `r()`.
    Hidden,
}

impl CellRow {
    pub(crate) fn note(self) -> Option<&'static str> {
        match self {
            Self::Empty => Some("(empty)"),
            Self::Omitted => Some("(omitted)"),
            Self::Numbers | Self::Hidden => None,
        }
    }
}

/// Column resolved for `summarize`: either a real dataset variable or a virtual factor/interaction
/// indicator evaluated over the selected rows.
pub(crate) enum SummarizeCol {
    Var(String),
    Virtual {
        label: String,
        values: Vec<(usize, Option<f64>)>,
        row: CellRow,
    },
}

impl SummarizeCol {
    /// The name or the term, as it is shown.
    pub(crate) fn name(&self) -> &str {
        match self {
            Self::Var(name) => name,
            Self::Virtual { label, .. } => label,
        }
    }

    /// The variable that it is, if it is one.
    pub(crate) fn column<'a>(&self, data: &'a StataDataset) -> Option<&'a ColumnData> {
        match self {
            Self::Var(name) => Some(data.variable(name)?.data()),
            Self::Virtual { .. } => None,
        }
    }

    /// What its line shows.
    pub(crate) fn row(&self) -> CellRow {
        match self {
            Self::Var(_) => CellRow::Numbers,
            Self::Virtual { row, .. } => *row,
        }
    }
}

/// A factor variable of a term.
#[derive(Clone, Copy)]
struct ListFactor<'a> {
    var: &'a str,
    /// The level the term names: 2 in `2.g`, and also the base of `ib2.g`.
    level: Option<i64>,
    /// `i.g` and `ib2.g`, not `2.g`.
    open: bool,
}

/// A term of a `summarize` list, its variables in the order of the term.
#[derive(Clone, Default)]
struct ListTerm<'a> {
    factors: Vec<ListFactor<'a>>,
    continuous: Vec<&'a str>,
    /// Every part has the mark `o.` or `b.`, as in `1o.g#co.x`.
    omitted: bool,
}

impl<'a> ListTerm<'a> {
    /// `1.g#2.g` stands for the two terms `1.g` and `2.g`.
    fn read(term: &'a InteractionTerm) -> Vec<Self> {
        let marked = |atom: &FactorAtom| match atom {
            FactorAtom::Continuous { omitted, .. } | FactorAtom::Factor { omitted, .. } => *omitted,
            FactorAtom::SingleLevel { omitted, base, .. } => *omitted || *base,
        };
        let mut out = vec![Self {
            omitted: term.atoms.iter().all(marked),
            ..Self::default()
        }];
        for atom in &term.atoms {
            let var = atom.var_name();
            if !atom.is_factor() {
                out.iter_mut().for_each(|t| t.continuous.push(var));
                continue;
            }
            if out[0].factors.iter().any(|f| f.var == var) {
                continue;
            }
            // `io1.g` is `i.g` with a note on level 1.
            let own = || {
                let factors = term.atoms.iter().filter(|a| a.is_factor());
                factors.filter(|a| a.var_name() == var)
            };
            let open = !own().all(|a| matches!(a, FactorAtom::SingleLevel { .. }));
            let level = |atom: &FactorAtom| match atom {
                FactorAtom::SingleLevel { level, .. } if !open => Some(*level),
                FactorAtom::Factor {
                    base: BaseSpec::Level(level),
                    ..
                } => Some(*level),
                _ => None,
            };
            let mut levels: Vec<Option<i64>> = own().filter_map(level).map(Some).collect();
            if levels.is_empty() {
                levels.push(None);
            }
            let with = |t: &Self, level| {
                let mut t = t.clone();
                t.factors.push(ListFactor { var, level, open });
                t
            };
            let split = |t| levels.iter().map(move |&level| with(t, level));
            out = out.iter().flat_map(split).collect();
        }
        out
    }

    /// The variables, whatever their order.
    fn key(&self) -> (Vec<&'a str>, Vec<&'a str>) {
        let mut key: (Vec<_>, _) = (
            self.factors.iter().map(|f| f.var).collect(),
            self.continuous.clone(),
        );
        key.0.sort_unstable();
        key.1.sort_unstable();
        key
    }
}

/// The terms of the same variables, and the atoms they were written with.
struct TermBlock<'a> {
    key: (Vec<&'a str>, Vec<&'a str>),
    terms: Vec<ListTerm<'a>>,
    atoms: Vec<&'a FactorAtom>,
}

impl TermBlock<'_> {
    /// Whether this is the main effect of a factor variable.
    fn is_main(&self) -> bool {
        self.key.0.len() == 1 && self.key.1.is_empty()
    }

    /// [`block_cells`]. The main effect also has the level 3 of `io3.g`.
    fn cells(
        &self,
        levels_of: impl Fn(&str) -> Result<BTreeMap<i64, f64>, SessionError>,
    ) -> Result<BTreeMap<Vec<i64>, bool>, SessionError> {
        let mut cells = block_cells(&self.terms, levels_of)?;
        for atom in self.atoms.iter().filter(|_| self.is_main()) {
            if let FactorAtom::SingleLevel { level, omitted, .. } = atom {
                *cells.entry(vec![*level]).or_default() |= *omitted;
            }
        }
        Ok(cells)
    }
}

/// The factor cells of a block, sorted, and whether the first term with the cell omits it.
/// Black-box Stata 19.5, `summarize` as well as `fvexpand`:
///
/// - A term that names no level adds nothing beside a term that names one. The base of `ib2.g`
///   is a level that the term names.
/// - A variable that every term leaves open runs through its levels. Elsewhere an open variable
///   stands for level 0: `1.a#i.b i.a#0.b` is `0.a#0.b 1.a#0.b`.
/// - Whether a variable is open goes by its place in the term as written, its level by its name:
///   `i.a#i.b 0.b#i.a` is `0.a#i.b`.
fn block_cells(
    terms: &[ListTerm],
    levels_of: impl Fn(&str) -> Result<BTreeMap<i64, f64>, SessionError>,
) -> Result<BTreeMap<Vec<i64>, bool>, SessionError> {
    let names_level = |t: &&ListTerm| t.factors.iter().any(|f| f.level.is_some());
    let mut used: Vec<&ListTerm> = terms.iter().filter(names_level).collect();
    if used.is_empty() {
        used = terms.iter().collect();
    }
    let mut cells = BTreeMap::new();
    for term in &used {
        let mut rows = vec![Vec::new()];
        for (at, ListFactor { var, .. }) in terms[0].factors.iter().enumerate() {
            let levels: Vec<i64> = if used.iter().all(|t| t.factors[at].open) {
                levels_of(var)?.into_keys().collect()
            } else {
                let own = term.factors.iter().find(|f| f.var == *var);
                vec![own.and_then(|f| f.level).unwrap_or(0)]
            };
            let longer = |row: &Vec<i64>| {
                let row = row.clone();
                levels.iter().map(move |l| [&row[..], &[*l]].concat())
            };
            rows = rows.iter().flat_map(longer).collect();
        }
        for row in rows {
            cells.entry(row).or_insert(term.omitted);
        }
    }
    Ok(cells)
}

/// Resolve a `summarize` varlist that may include Stata factor-variable terms (`i.g`, `ibn.g`,
/// `1.g`, `c.x`, `i.a#i.b`, `i.a##c.x`, `i.L.g`). Plain varlists take the zero-allocation fast path.
/// `weights`: the weight of each selected row, zero and missing ones included.
pub(crate) fn resolve_summarize_columns(
    session: &mut StataSession,
    varlist_raw: &str,
    selection: &RowSelection,
    weights: Option<&[(usize, f64)]>,
) -> Result<Vec<SummarizeCol>, SessionError> {
    let trimmed = varlist_raw.trim();
    if trimmed.is_empty() || (!trimmed.contains('.') && !trimmed.contains('#')) {
        // Stata 19.5: the groups of `by` after the first go through each variable once.
        let resolve = if session.in_later_by_group {
            resolve_varlist
        } else {
            resolve_varlist_as_listed
        };
        return Ok(resolve(session.dataset(), trimmed, true)?
            .into_iter()
            .map(SummarizeCol::Var)
            .collect());
    }
    let expanded_str = expand_plain_wildcards(session.dataset(), trimmed)?;
    let mut terms = Vec::new();
    // The level 4 of `ib4.g`, if that is the first term with `g`. It is a level of `g` then, also
    // when no row has it. Not so after `i.g`, and not in `ib4.g#i.h`.
    let mut named_base: BTreeMap<String, Option<i64>> = BTreeMap::new();
    for token in split_varlist_tokens(&expanded_str)? {
        // Stata 19.5 reads `o.(x y)`, `c.(x o.y)` and `L.(x o.y)` without the `o.`, but not
        // `(x o.y)` or `1.(g o.h)`.
        let marks = token.split_once(".(").filter(|_| !token.contains('#'));
        let is_level = |mark: &str| {
            let mark = mark.trim_start_matches(['c', 'C', 'o', 'O']);
            mark.starts_with(|c: char| c.is_ascii_digit())
        };
        let group = marks.is_some_and(|(marks, _)| !marks.split('.').any(is_level));
        for mut term in parse_factor_varlist(&token)?.terms {
            for atom in term.atoms.iter_mut().filter(|_| group) {
                if let FactorAtom::Continuous { omitted, .. } = atom {
                    *omitted = false;
                }
            }
            for atom in term.atoms.iter().filter(|a| a.is_factor()) {
                let level = match atom {
                    FactorAtom::Factor {
                        base: BaseSpec::Level(level),
                        ..
                    } if !token.contains('#') => Some(*level),
                    _ => None,
                };
                let var = atom.var_name().to_owned();
                named_base.entry(var).or_insert(level);
            }
            terms.push(term);
        }
    }
    let atoms = terms.iter().flat_map(|term| &term.atoms);
    let names: Vec<String> = atoms.map(|atom| atom.var_name().to_owned()).collect();
    materialize_ts_columns(session, &names)?;
    let ds = session.dataset();
    let mut selected_rows = weights.unwrap_or_default().to_vec();
    if weights.is_none() {
        selection.for_each_row(|r| selected_rows.push((r, 1.0)));
    }

    let plain = |term: &InteractionTerm| {
        matches!(
            term.atoms.as_slice(),
            [FactorAtom::Continuous { omitted: false, .. }]
        )
    };
    let once = session.in_later_by_group && terms.iter().all(plain);
    // A continuous variable stays where it is, as often as it is named. The factor terms of the
    // same variables are one block at the place of the first.
    let mut blocks: Vec<TermBlock> = Vec::new();
    for term in &terms {
        for read in ListTerm::read(term) {
            let key = read.key();
            let single = key.0.is_empty() && key.1.len() == 1;
            match blocks.iter_mut().find(|b| b.key == key) {
                Some(_) if single && once => {}
                Some(block) if !single => {
                    block.terms.push(read);
                    block.atoms.extend(&term.atoms);
                }
                _ => blocks.push(TermBlock {
                    key,
                    terms: vec![read],
                    atoms: term.atoms.iter().collect(),
                }),
            }
        }
    }
    let column = |name: &str| {
        let var = ds
            .variable(name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?;
        if !var.storage_type().is_numeric() {
            return Err(SessionError::type_mismatch(format!(
                "factor-variable operator not allowed on string variable {name}"
            )));
        }
        Ok(var.data())
    };
    // The levels of a variable in the selected rows, and the sum of the weights of each.
    let levels_of = |var: &str| {
        let col = column(var)?;
        let mut levels = BTreeMap::new();
        for &(r, weight) in &selected_rows {
            if let Some(StataNum::Finite(v)) = col.get_num(r) {
                if v < 0.0 || v.fract() != 0.0 {
                    return Err(SessionError::runtime(
                        452,
                        format!(
                            "factor variables may not contain noninteger or negative values ({var})"
                        ),
                    ));
                }
                *levels.entry(v.round() as i64).or_insert(0.0) += weight;
            }
        }
        if levels.is_empty() {
            levels.insert(0, 0.0);
        }
        Ok(levels)
    };

    // `ib3.g` after another term with `g` names no level.
    for block in blocks.iter_mut().filter(|b| b.is_main()) {
        for f in block.terms.iter_mut().flat_map(|t| &mut t.factors) {
            if f.open && named_base[f.var] != f.level {
                f.level = None;
            }
        }
    }
    let levels_and_base = |var: &str| {
        let mut levels = levels_of(var)?;
        if let Some(Some(level)) = named_base.get(var) {
            levels.entry(*level).or_insert(0.0);
        }
        Ok(levels)
    };

    // The base levels that the list names. One of an interaction counts for `i.g` too.
    let mut bases: BTreeMap<&str, (BaseSpec, Option<i64>)> = BTreeMap::new();
    for atom in terms.iter().flat_map(|term| &term.atoms) {
        let spec = match atom {
            FactorAtom::Factor { base, .. } if *base != BaseSpec::Default => *base,
            FactorAtom::SingleLevel {
                level, base: true, ..
            } => BaseSpec::Level(*level),
            _ => continue,
        };
        let var = atom.var_name();
        // `ib(last).g` chooses among the levels of the main effect, which `1.g 2.g` limits. One
        // level alone is no base.
        let mut levels = levels_of(var)?;
        let main = |b: &&TermBlock| b.is_main() && b.key.0 == [var];
        if let Some(block) = blocks.iter().find(main) {
            let cells = block.cells(levels_of)?;
            let weight = |level| levels.get(&level).copied().unwrap_or(0.0);
            levels = cells.into_keys().map(|c| (c[0], weight(c[0]))).collect();
        }
        let level = match spec {
            BaseSpec::Level(level) => Some(level),
            _ if levels.len() < 2 => None,
            BaseSpec::Default | BaseSpec::None => None,
            BaseSpec::First => levels.into_keys().next(),
            BaseSpec::Last => levels.into_keys().next_back(),
            BaseSpec::Freq => {
                let most = levels.into_iter().rev();
                most.max_by(|a, b| a.1.total_cmp(&b.1)).map(|l| l.0)
            }
        };
        if bases.entry(var).or_insert((spec, level)).0 != spec {
            return Err(SessionError::syntax("conflicting base levels specified"));
        }
    }

    let mut out = Vec::new();
    for block in &blocks {
        let (factors, continuous) = &block.key;
        // `o.s` of a string variable is that variable.
        let text = |name| {
            ds.variable(name)
                .is_some_and(|v| !v.storage_type().is_numeric())
        };
        let single = factors.is_empty() && continuous.len() == 1;
        if single && (!block.terms[0].omitted || text(continuous[0])) {
            let resolved = resolve_varlist(ds, continuous[0], false)?;
            out.extend(resolved.into_iter().map(SummarizeCol::Var));
            continue;
        }
        let order: Vec<&str> = block.terms[0].factors.iter().map(|f| f.var).collect();
        let main = block.is_main();
        // `1.x` is an error as well when `x` has noninteger values.
        for var in &order {
            levels_of(var)?;
        }
        let cells = block.cells(levels_and_base)?;
        // The variables whose bases the terms of the block name.
        let mut own_base = BTreeSet::new();
        for atom in &block.atoms {
            let var = atom.var_name();
            let has_base = match atom {
                FactorAtom::SingleLevel { base, .. } => *base,
                FactorAtom::Factor { base, .. } => matches!(base, BaseSpec::Level(_)),
                FactorAtom::Continuous { .. } => false,
            };
            if has_base {
                own_base.insert(var);
            }
        }
        let varies: Vec<bool> = (0..order.len())
            .map(|at| {
                let mut levels = cells.keys().map(|cell| cell[at]);
                let first = levels.next();
                levels.any(|level| Some(level) != first)
            })
            .collect();
        let columns: Vec<&ColumnData> =
            order.iter().map(|v| column(v)).collect::<Result<_, _>>()?;
        let products: Vec<&ColumnData> = continuous
            .iter()
            .map(|v| column(v))
            .collect::<Result<_, _>>()?;
        for (cell, mut omitted) in cells {
            let base = |at: usize| bases.get(order[at]).and_then(|base| base.1);
            let is_base = |at| base(at) == Some(cell[at]);
            // A cell of `ib2.g#i.h` at the base of `g` is not in the model beside `i.h`.
            let varying_base = |at| is_base(at) && varies[at];
            let lower = |other: &TermBlock| {
                let vars = &other.key.0;
                other.key.1 == *continuous
                    && vars.len() < order.len()
                    && vars.iter().all(|var| order.contains(var))
                    && (0..order.len()).all(|at| vars.contains(&order[at]) || varying_base(at))
            };
            let hidden = match main {
                true => is_base(0),
                false if continuous.is_empty() && (0..order.len()).all(varying_base) => true,
                false => blocks.iter().any(lower),
            };
            omitted |= continuous.is_empty()
                && (0..order.len()).all(|at| is_base(at) && own_base.contains(order[at]));
            let mut filled = false;
            let mut values = Vec::with_capacity(selected_rows.len());
            for &(r, weight) in &selected_rows {
                let number = |col: &ColumnData| col.get_num(r).and_then(StataNum::finite);
                let (mut value, mut here) = (Some(1.0), true);
                for (col, level) in columns.iter().zip(&cell) {
                    match number(col) {
                        Some(v) => here &= v.round() as i64 == *level,
                        None => value = None,
                    }
                }
                for col in &products {
                    value = value.zip(number(col)).map(|(so_far, v)| so_far * v);
                }
                // A base level without weight prints `(empty)`, any other level zeros.
                filled |= here && value.is_some() && (weight > 0.0 || !hidden);
                let shown = here && !hidden && !omitted;
                values.push((r, value.map(|v| if shown { v } else { 0.0 })));
            }
            let row = match (hidden, omitted) {
                _ if !filled => CellRow::Empty,
                (true, _) => CellRow::Hidden,
                (_, true) => CellRow::Omitted,
                _ => CellRow::Numbers,
            };
            let label = match (order.is_empty(), continuous.as_slice()) {
                (true, [name]) => (*name).to_string(),
                _ => {
                    let factors = order.iter().zip(&cell).map(|(v, l)| format!("{l}.{v}"));
                    let continuous = block.terms[0].continuous.iter().map(|v| format!("c.{v}"));
                    factors.chain(continuous).collect::<Vec<_>>().join("#")
                }
            };
            out.push(SummarizeCol::Virtual { label, values, row });
        }
    }
    Ok(out)
}

fn compute_summary_stats_virtual(
    values: &[(usize, Option<f64>)],
    need_variance: bool,
) -> SummaryStats {
    let mut n = 0usize;
    let mut sum = 0.0_f64;
    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for &(_, val_opt) in values {
        let Some(v) = val_opt else {
            continue;
        };
        n += 1;
        sum += v;
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
        if need_variance {
            let delta = v - mean;
            mean += delta / n as f64;
            let delta2 = v - mean;
            m2 += delta * delta2;
        }
    }
    if n == 0 {
        return SummaryStats {
            n: 0,
            sum: 0.0,
            mean: None,
            var: None,
            sd: None,
            min: None,
            max: None,
        };
    }
    let mean_val = sum / n as f64;
    let (var, sd) = if need_variance {
        if n > 1 {
            let v = m2 / (n - 1) as f64;
            (Some(v), Some(v.sqrt()))
        } else {
            (Some(0.0), Some(0.0))
        }
    } else {
        (None, None)
    };
    SummaryStats {
        n,
        sum,
        mean: Some(mean_val),
        var,
        sd,
        min: Some(min),
        max: Some(max),
    }
}

/// Fast single-variable unweighted non-detail summarize directly over a pre-resolved column and
/// [`RowSelection`] (used by cached loop templates in `stmt_cache.rs`, `OPT-23`).
pub(crate) fn exec_summarize_single_unweighted(
    session: &mut StataSession,
    var_idx: usize,
    selection: &RowSelection,
    meanonly: bool,
) {
    let emit_output = !meanonly && session.output_enabled();
    let stats = compute_summary_stats_selection(
        session.dataset().variables()[var_idx].data(),
        selection,
        !meanonly,
    );
    if emit_output {
        let name = session.dataset().variables()[var_idx].name.clone();
        let mut table = SummaryTable::new(session, SummaryStyle::default(), false);
        let counts = [stats.n as f64; 2];
        table.row(session, &name, CellRow::Numbers, counts, stats.shown());
    }

    let rr = session.r_returns_mut();
    rr.clear();
    rr.set_scalar("N", StataScalar::Float(stats.n as f64));
    rr.set_scalar("sum_w", StataScalar::Float(stats.n as f64));
    if stats.n > 0 {
        rr.set_scalar("mean", StataScalar::from_f64(stats.mean.unwrap()));
        rr.set_scalar("min", StataScalar::from_f64(stats.min.unwrap()));
        rr.set_scalar("max", StataScalar::from_f64(stats.max.unwrap()));
        rr.set_scalar("sum", StataScalar::from_f64(stats.sum));
        if !meanonly {
            rr.set_scalar(
                "Var",
                match stats.var {
                    Some(v) => StataScalar::from_f64(v),
                    None => StataScalar::Missing(StataMissing::Dot),
                },
            );
            rr.set_scalar(
                "sd",
                match stats.sd {
                    Some(v) => StataScalar::from_f64(v),
                    None => StataScalar::Missing(StataMissing::Dot),
                },
            );
        }
    } else {
        rr.set_scalar("sum", StataScalar::Float(0.0));
    }
}

pub(crate) struct SummaryStats {
    pub(crate) n: usize,
    pub(crate) sum: f64,
    pub(crate) mean: Option<f64>,
    pub(crate) var: Option<f64>,
    pub(crate) sd: Option<f64>,
    pub(crate) min: Option<f64>,
    pub(crate) max: Option<f64>,
}

impl SummaryStats {
    /// The numbers of a row of the table.
    fn shown(&self) -> [Option<f64>; 4] {
        [self.mean, self.sd, self.min, self.max]
    }
}

/// `summarize` moments of `col` over the `mask` rows (shared with `outreg2 ..., sum(log)`).
pub(crate) fn compute_summary_stats(col: &ColumnData, mask: &[bool]) -> SummaryStats {
    compute_summary_stats_inner(col, true, &MaskRows(mask))
}

/// Allocation-free streaming `summarize` moments over a [`RowSelection`], preserving exact
/// left-to-right summation and corrected two-pass variance.
pub(crate) fn compute_summary_stats_selection(
    col: &ColumnData,
    selection: &RowSelection,
    need_var: bool,
) -> SummaryStats {
    compute_summary_stats_inner(col, need_var, selection)
}

fn compute_summary_stats_inner(
    col: &ColumnData,
    need_var: bool,
    rows: &impl Rows<Weight = ()>,
) -> SummaryStats {
    let empty = || SummaryStats {
        n: 0,
        sum: 0.0,
        mean: None,
        var: None,
        sd: None,
        min: None,
        max: None,
    };

    macro_rules! stream_typed {
        ($cells:expr) => {{
            let cells = $cells;
            let mut n = 0usize;
            let mut sum = 0.0_f64;
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            rows.each(|row, ()| {
                if let Some(v) = cells[row].finite_f64() {
                    n += 1;
                    sum += v;
                    min_v = min_v.min(v);
                    max_v = max_v.max(v);
                }
            });
            if n == 0 {
                return empty();
            }
            let mean = sum / (n as f64);
            let (var, sd) = if need_var && n >= 2 {
                let mut ss = 0.0_f64;
                let mut corr = 0.0_f64;
                rows.each(|row, ()| {
                    if let Some(v) = cells[row].finite_f64() {
                        let d = v - mean;
                        ss += d * d;
                        corr += d;
                    }
                });
                let s2 = ((ss - (corr * corr) / (n as f64)) / ((n - 1) as f64)).max(0.0);
                (Some(s2), Some(s2.sqrt()))
            } else {
                (None, None)
            };
            SummaryStats {
                n,
                sum,
                mean: Some(mean),
                var,
                sd,
                min: Some(min_v),
                max: Some(max_v),
            }
        }};
    }

    match col {
        ColumnData::Byte(v) => stream_typed!(v),
        ColumnData::Int(v) => stream_typed!(v),
        ColumnData::Long(v) => stream_typed!(v),
        ColumnData::Float(v) => stream_typed!(v),
        ColumnData::Double(v) => stream_typed!(v),
        ColumnData::Str(_) | ColumnData::StrL(_) => empty(),
    }
}

/// Reads what a file says about its variables, and none of its observations.
struct OnlyVariables {
    /// How many observations the file has; `None`: they were all read, or nothing was.
    n_obs: Option<usize>,
}

impl DtaSelector for OnlyVariables {
    fn choose(&mut self, _file: &StataDataset, n_obs: usize) -> DtaSubset {
        self.n_obs = Some(n_obs);
        DtaSubset::default()
    }
}

/// Execute `describe [varlist] [, simple short]`, setting `r(N)` and `r(k)`.
pub fn exec_describe(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let opts = parse_options(opts_raw)?;
    let (list, using) = crate::commands::wrangle::split_using(main)?;
    let mut simple = false;
    let mut short = false;
    let mut post_varlist = false;
    for opt in opts {
        if opt.arg.is_some() {
            return Err(SessionError::syntax(format!(
                "option {}() not allowed on describe",
                opt.name
            )));
        }
        match opt.name.as_str() {
            "si" | "sim" | "simp" | "simpl" | "simple" => simple = true,
            "s" | "sh" | "sho" | "shor" | "short" => short = true,
            "f" | "fu" | "ful" | "full" | "fulln" | "fullna" | "fullnam" | "fullname"
            | "fullnames"
                if using.is_none() => {}
            "varl" | "varli" | "varlis" | "varlist" => post_varlist = true,
            "n" | "nu" | "num" | "numb" | "numbe" | "number" | "numbers" if using.is_none() => {}
            other => {
                return Err(SessionError::syntax(format!(
                    "option {other} not allowed on describe"
                )));
            }
        }
    }

    // `describe [varlist] using file` leaves the data in memory alone, changed or not.
    let mut variables = OnlyVariables { n_obs: None };
    let file = using.map(|file| {
        crate::commands::wrangle::load_using_part(session, &file, Some(&mut variables))
    });
    let file = file.transpose()?;
    let data = file.as_ref().unwrap_or(session.dataset());
    let var_names = resolve_varlist(data, list.trim(), true)?;
    let n_obs = variables.n_obs.unwrap_or(data.n_obs());
    let n_vars = data.n_vars();
    let mut results = ReturnStore::default();
    let width = data.variables().iter().map(|var| match var.storage_type() {
        StataStorageType::Byte => 1,
        StataStorageType::Int => 2,
        StataStorageType::Long | StataStorageType::Float => 4,
        StataStorageType::Double | StataStorageType::StrL => 8,
        StataStorageType::Str(n) => usize::from(n),
    });
    for (name, value) in [("N", n_obs), ("k", n_vars), ("width", width.sum())] {
        results.set_scalar(name, StataScalar::Float(value as f64));
    }
    if file.is_none() {
        let changed = f64::from(u8::from(data.is_dirty()));
        results.set_scalar("changed", StataScalar::Float(changed));
    }
    // Black-box Stata 19.5: both lists come only with `varlist`.
    if post_varlist {
        let sortlist = data.sort_keys().join(" ");
        // Of a file, all variables.
        let shown = if file.is_some() { "" } else { list.trim() };
        let names = resolve_varlist(data, shown, true)?;
        for (name, list) in [("varlist", names.join(" ")), ("sortlist", sortlist)] {
            if !list.is_empty() {
                results.set_macro(name, list);
            }
        }
    }
    let describe_line = |name: &String| {
        let var = data.variable(name).expect("resolved variable");
        // Runs of blanks are shown as one.
        let mut label = var.label.clone().unwrap_or_default();
        while label.contains("  ") {
            label = label.replace("  ", " ");
        }
        format!(
            "{:<15} {:<7} {:<10} {:<10} {label}",
            abbreviated_name(&var.name, 15),
            var.storage_type().to_string(),
            var.display_format,
            var.value_label_name.as_deref().unwrap_or(""),
        )
    };
    let table: Vec<String> = var_names.iter().map(describe_line).collect();
    *session.r_returns_mut() = results;

    if simple {
        session.write_output_line(&var_names.join(" "));
        return Ok(());
    }

    // With a list of variables Stata 19.5 shows only the table, also with `short` for data in memory.
    let is_list = !list.trim().is_empty();
    if !is_list {
        session.write_output_line(&format!("Observations: {n_obs}"));
        session.write_output_line(&format!("   Variables: {n_vars}"));
    }
    if !(short && (!is_list || file.is_some())) && !var_names.is_empty() {
        if is_list {
            session.write_output_line("");
        }
        session.write_output_line("Variable      Storage   Display    Value");
        session.write_output_line("    name         type    format    label      Variable label");
        session.write_output_line(&"-".repeat(session.linesize()));
        for line in &table {
            session.write_output_line(line);
        }
    }
    Ok(())
}

/// The options of `list`: name, shortest abbreviation, whether it can have an argument and
/// whether it needs one. Black-box Stata 19.5: `clean` is not abbreviated, `notrim` prints like it.
const LIST_OPTIONS: [(&str, usize, bool, bool); 24] = [
    ("table", 1, false, false),
    ("display", 1, false, false),
    ("header", 1, true, false),
    ("compress", 1, false, false),
    ("fast", 1, false, false),
    ("obs", 1, false, false),
    ("label", 1, false, false),
    ("clean", 5, false, false),
    ("trim", 2, false, false),
    ("divider", 3, false, false),
    ("ds", 2, false, false),
    ("dotz", 4, false, false),
    ("fvall", 5, false, false),
    ("subvarname", 6, false, false),
    ("constant", 3, true, false),
    ("mean", 4, true, false),
    ("sum", 3, true, false),
    ("N", 1, true, false),
    ("abbreviate", 2, true, true),
    ("string", 3, true, true),
    ("separator", 3, true, true),
    ("sepby", 5, true, true),
    ("linesize", 4, true, true),
    ("labvar", 4, true, true),
];

/// The options of one `list` command: name, `false` for a `no` in front, argument.
struct ListOptions(Vec<(&'static str, bool, Option<String>)>);

impl ListOptions {
    fn parse(raw: &str) -> Result<Self, SessionError> {
        let find = |word: &str| {
            let is = |o: &&(&str, usize, bool, bool)| word.len() >= o.1 && o.0.starts_with(word);
            LIST_OPTIONS.iter().find(is)
        };
        let mut options = Self(Vec::new());
        for opt in parse_options(raw)? {
            let word = opt.raw_name.as_str();
            let refused = |why: &str| {
                let argument = if opt.arg.is_some() { "()" } else { "" };
                let what = format!("option {word}{argument} {why}");
                Err(SessionError::syntax(what))
            };
            let negated = word.strip_prefix("no").and_then(find).filter(|o| !o.3);
            let Some((name, _, may, must)) = find(word).or(negated) else {
                return refused("not allowed");
            };
            if options.find(name).is_some() {
                return refused("not allowed");
            }
            if (opt.arg.is_some() && !may) || (opt.arg.is_none() && *must) {
                return refused("incorrectly specified");
            }
            options.0.push((name, find(word).is_some(), opt.arg));
        }
        // `notable` clashes with `display` too.
        let pairs = [
            ("clean", "display", false),
            ("table", "display", true),
            ("fast", "compress", false),
        ];
        for (one, other, off) in pairs {
            let given = |name| options.find(name).is_some_and(|o| o.1 || off);
            if given(one) && given(other) {
                let what = format!("may not specify both -{one}- and -{other}- options");
                return Err(SessionError::syntax(what));
            }
        }
        if options.argument("sepby").is_some() && options.find("separator").is_some() {
            let what = "options separator() and sepby() may not be combined";
            return Err(SessionError::syntax(what));
        }
        Ok(options)
    }

    fn find(&self, name: &str) -> Option<&(&'static str, bool, Option<String>)> {
        self.0.iter().find(|o| o.0 == name)
    }

    fn on(&self, name: &str) -> bool {
        self.find(name).is_some_and(|o| o.1)
    }

    fn off(&self, name: &str) -> bool {
        self.find(name).is_some_and(|o| !o.1)
    }

    /// The argument of option `name`, unless it is empty.
    fn argument(&self, name: &str) -> Option<&str> {
        let argument = self.find(name)?.2.as_deref()?;
        Some(argument).filter(|a| !a.is_empty())
    }

    /// The number in option `name`, `default` without it.
    fn number(&self, name: &str, default: i64, low: i64, high: i64) -> Result<i64, SessionError> {
        let Some(argument) = self.find(name).and_then(|o| o.2.as_deref()) else {
            return Ok(default);
        };
        let what = match argument.parse::<i64>() {
            Ok(number) if number == default || (low..=high).contains(&number) => {
                return Ok(number);
            }
            Ok(_) => format!("{name}() must be between {low} and {high}"),
            Err(_) => format!("option {name}() incorrectly specified"),
        };
        Err(SessionError::syntax(what))
    }
}

/// The columns `text` takes on the screen (`udstrlen()`).
pub(crate) fn screen_width(text: &str) -> usize {
    if text.is_ascii() {
        return text.len();
    }
    let is_wide = |c: char| c >= '\u{2E80}' && c != '\u{FFFD}' && !is_escape(c);
    let width = |c: char| 1 + usize::from(is_wide(c));
    text.chars().map(width).sum()
}

/// The first characters of `text` that fit in `width` columns.
pub(crate) fn first_columns(text: &str, width: usize) -> &str {
    let mut end = text.len();
    while screen_width(&text[..end]) > width {
        end = text[..end].char_indices().next_back().map_or(0, |c| c.0);
    }
    &text[..end]
}

/// `abbrev(name, width)`, with the width on the screen: the last character stays with the digits
/// directly before it where they fit, else alone.
pub(crate) fn abbreviated_name(name: &str, width: usize) -> String {
    let width = width.max(5);
    if screen_width(name) <= width {
        return name.to_string();
    }
    let last = name.char_indices().next_back().map_or(0, |c| c.0);
    let digits = last
        - name[..last]
            .trim_end_matches(|c: char| c.is_ascii_digit())
            .len();
    let last_width = screen_width(&name[last..]);
    let digits = if digits + last_width + 2 <= width {
        digits
    } else {
        0
    };
    let start = first_columns(name, width - 1 - digits - last_width);
    format!("{start}~{}", &name[last - digits..])
}

/// `text` in `width` columns; what is longer ends in `..`.
pub(crate) fn fit_cell(text: &str, width: usize, left: bool) -> String {
    if screen_width(text) > width {
        return format!("{}..", first_columns(text, width.saturating_sub(2)));
    }
    let blanks = width - screen_width(text);
    match left {
        true => format!("{text}{:blanks$}", ""),
        false => format!("{:blanks$}{text}", ""),
    }
}

/// One variable of `list`.
struct ListColumn {
    var: StataVariable,
    format: Option<DisplayFormat>,
    labels: Option<BTreeMap<i32, String>>,
    cuts: bool,
    /// Time-series operators with their point, printed above the name.
    operators: String,
    name: String,
    /// `name` is `x[varname]` under `subvarname`, which is cut instead of abbreviated.
    is_title: bool,
    /// The cells below the rows: `mean`, `sum` and `N`.
    summary: [Option<String>; 3],
    width: usize,
    /// Whether numbers, the cells of the rows and the name stand at the left.
    left: bool,
    cells_left: bool,
    name_left: bool,
}

impl ListColumn {
    fn new(session: &StataSession, name: &str, options: &ListOptions) -> Self {
        let dataset = session.dataset();
        let var = dataset.variable(name).expect("resolved variable").clone();
        let (operators, base) = match name.rsplit_once('.') {
            Some((operators, base)) => (format!("{operators}."), base),
            None => (String::new(), name),
        };
        // `L.x` and `D.x` have the format and the value label of `x`.
        let source = dataset.variable(base).unwrap_or(&var);
        let format = parse_display_format(&source.display_format);
        let left = source.display_format.starts_with("%-");
        let whole = |f: &&str| source.display_format.starts_with(*f);
        let cuts = !["%-", "%t", "%d"].iter().any(whole);
        let labels = (source.value_label_name.as_ref()).filter(|_| !options.off("label"));
        let labels = labels.and_then(|l| dataset.value_labels().get(l)).cloned();
        let title = (dataset.characteristic(name, "varname"))
            .filter(|title| options.on("subvarname") && !title.is_empty());
        Self {
            var,
            format,
            labels,
            cuts,
            operators,
            name: display_text(title.unwrap_or(base)).into_owned(),
            is_title: title.is_some(),
            summary: [None, None, None],
            width: 0,
            left,
            cells_left: left,
            name_left: left,
        }
    }

    fn format_width(&self) -> usize {
        self.format.as_ref().map_or(9, display_width)
    }

    fn is_string(&self) -> bool {
        !self.var.storage_type().is_numeric()
    }

    /// The whole text of a cell. Black-box Stata 19.5: numbers and labels are trimmed, strings
    /// are not. A right-aligned number format cuts labels to as many bytes as it is wide.
    fn cell(&self, row: usize, dotz: bool) -> String {
        let number = match self.var.data().get(row).expect("valid row") {
            StataValue::Numeric(number) => number,
            StataValue::Str(s) | StataValue::StrL(StrLValue::Text(s)) => {
                return s.replace('\0', "\\0");
            }
            StataValue::StrBytes(b) | StataValue::StrL(StrLValue::Binary(b)) => {
                return String::from_utf8_lossy(&b).replace('\0', "\\0");
            }
        };
        if !dotz && matches!(number, StataNum::Missing(m) if m.as_str() == ".z") {
            return String::new();
        }
        match (self.labels.as_ref()).and_then(|labels| labels.get(&label_key(number)?)) {
            Some(label) => {
                let label = display_text(label);
                let cut = label.floor_char_boundary(self.format_width());
                let end = if self.cuts { cut } else { label.len() };
                label[..end].trim().to_string()
            }
            None => self.number(number),
        }
    }

    fn number(&self, number: StataNum) -> String {
        let mut text = String::new();
        match (number, &self.format) {
            (StataNum::Finite(x), Some(f)) if write_display_trimmed(&mut text, f, x) => text,
            (StataNum::Finite(x), _) => format_stata_number(x),
            (StataNum::Missing(m), _) => m.as_str().to_string(),
        }
    }

    /// `mean` (0), `sum` (1) or `N` (2) of a numeric variable over `rows`.
    fn summarize(&self, kind: usize, rows: &[usize]) -> Option<String> {
        if self.is_string() {
            return None;
        }
        let number = |&row: &usize| match self.var.data().get(row)? {
            StataValue::Numeric(StataNum::Finite(x)) => Some(x),
            _ => None,
        };
        let n = rows.iter().filter_map(number).count();
        let sum: f64 = rows.iter().filter_map(number).sum();
        Some(match kind {
            0 if n == 0 => ".".to_string(),
            0 => self.number(StataNum::Finite(sum / n as f64)),
            1 => self.number(StataNum::Finite(sum + 0.0)),
            _ => n.to_string(),
        })
    }

    /// The name in at most `width` columns.
    fn heading(&self, width: usize) -> String {
        match self.is_title {
            true => first_columns(&self.name, width).to_string(),
            false => abbreviated_name(&self.name, width),
        }
    }

    /// Set the width: the format's under `fast`, else that of the longest cell. Longer strings
    /// and labeled numbers are cut to `limit`; then the name starts at the left, and the cells
    /// of a string do so too.
    fn measure(&mut self, rows: &[usize], style: &ListStyle, limit: usize) {
        let mut width = self.format_width();
        if !style.fast {
            let cells = rows.iter().map(|&row| screen_width(&self.cell(row, true)));
            let summary = self.summary.iter().flatten().map(|cell| screen_width(cell));
            width = cells.chain(summary).max().unwrap_or(0);
        }
        if width > limit && (self.is_string() || (self.labels.is_some() && !style.fast)) {
            width = limit.max(screen_width(&self.heading(style.abbreviate)));
            self.name_left = true;
            self.cells_left |= self.is_string();
        }
        let abbreviated = style.fast && !self.is_title;
        let room = if abbreviated { 0 } else { width };
        self.name = self.heading(style.abbreviate.max(room));
        self.width = width
            .max(screen_width(&self.name))
            .max(self.operators.len());
    }
}

/// How `list` prints, whatever the rows are.
struct ListStyle {
    abbreviate: usize,
    string: usize,
    linesize: usize,
    fast: bool,
    dotz: bool,
    clean: bool,
    divider: bool,
    /// `ds`: blank lines in the place of the separating ones.
    blank: bool,
    /// Rows between separating lines, 0 for none.
    separator: usize,
    sepby: Vec<StataVariable>,
    /// `Some(true)` for records, `Some(false)` for a table, `None` for the one that fits.
    records: Option<bool>,
    /// The number of the column `labvar()` names.
    labvar: Option<usize>,
}

/// A cell of a printed line: its column and the blanks added before and after it.
type ListCell = (usize, usize, usize);

/// One table, or one sequence of records.
struct Listing<'a> {
    style: &'a ListStyle,
    columns: Vec<ListColumn>,
    /// The lines of a record; a table has one.
    lines: Vec<Vec<ListCell>>,
    records: bool,
    /// Width of the text before the frame, and of what the frame holds.
    gutter: usize,
    inside: usize,
    out: String,
}

impl<'a> Listing<'a> {
    fn new(
        style: &'a ListStyle,
        mut columns: Vec<ListColumn>,
        rows: &[usize],
        gutter: usize,
    ) -> Self {
        let mut limit = usize::MAX;
        if !style.clean {
            limit = style.linesize.saturating_sub(gutter + 4);
        }
        if style.string > 0 {
            limit = limit.min(style.string + 2);
        }
        for column in &mut columns {
            column.measure(rows, style, limit);
        }
        let inside = |line: &[ListCell]| {
            let width = |(c, before, after): &ListCell| columns[*c].width + 2 + before + after;
            line.iter().map(width).sum::<usize>() + line.len().saturating_sub(1)
        };
        let room = style.linesize.saturating_sub(gutter + 2);
        let table: Vec<ListCell> = (0..columns.len()).map(|c| (c, 0, 0)).collect();
        let records = !style.clean && style.records.unwrap_or_else(|| inside(&table) > room);
        let mut lines = vec![Vec::new()];
        for cell in table {
            let line = lines.last_mut().expect("a line");
            if records && !line.is_empty() && inside(line) + columns[cell.0].width + 3 > room {
                lines.push(vec![cell]);
            } else {
                line.push(cell);
            }
        }
        // Every line of a record gets the width of the longest one: equal parts for its cells,
        // and one blank more for the last ones when that does not come out even.
        let widest = lines.iter().map(|line| inside(line)).max().unwrap_or(0);
        for line in &mut lines {
            let (extra, cells) = (widest - inside(line), line.len());
            for (i, cell) in line.iter_mut().enumerate() {
                let extra = extra / cells + usize::from(i + extra % cells >= cells);
                (cell.1, cell.2) = (extra / 2, extra - extra / 2);
            }
        }
        Self {
            style,
            columns,
            lines,
            records,
            gutter,
            inside: widest,
            out: String::new(),
        }
    }

    fn border(&mut self) {
        if !self.style.clean {
            let (gutter, inside) = (self.gutter, self.inside);
            let _ = writeln!(self.out, "{:gutter$}+{:-<inside$}+", "", "");
        }
    }

    /// The line between lines `above` and `below`, with a `+` where a divider goes through.
    fn rule(&mut self, above: usize, below: usize, blank: bool) {
        if self.style.clean {
            self.out.push_str(if blank { "\n" } else { "" });
            return;
        }
        let bars = |line: usize| {
            let mut at = 0;
            let ends = self.lines[line].iter().map(|&(c, before, after)| {
                at += self.columns[c].width + 3 + before + after;
                at - 1
            });
            ends.collect::<Vec<usize>>()
        };
        let (above, below) = (bars(above), bars(below));
        let divided = self.records || self.style.divider;
        let mark = |at: usize| match blank {
            true => ' ',
            false if divided && above.contains(&at) && below.contains(&at) => '+',
            false => '-',
        };
        let text: String = (0..self.inside).map(mark).collect();
        let gutter = self.gutter;
        let _ = writeln!(self.out, "{:gutter$}|{text}|", "");
    }

    /// One printed line with the text `cell` gives for a column. `further` is 1 for the operators
    /// of a table, which are one longer than the column.
    fn line(
        &mut self,
        line: usize,
        label: &str,
        further: usize,
        cell: impl Fn(usize, &ListColumn) -> String,
    ) {
        let bar = if self.style.clean { ' ' } else { '|' };
        let divided = !self.style.clean && (self.records || self.style.divider);
        let gutter = self.gutter;
        let _ = write!(self.out, "{label:>gutter$}{bar}");
        for (i, &(c, before, after)) in self.lines[line].iter().enumerate() {
            if i > 0 {
                self.out.push(if divided { '|' } else { ' ' });
            }
            let cell = cell(c, &self.columns[c]);
            let (before, after) = (before + 1, after + 1 - further);
            let _ = write!(self.out, "{:before$}{cell}{:after$}", "", "");
        }
        self.out.push(bar);
        self.out.push('\n');
    }

    /// The names of the columns, without that of column `hidden`.
    fn names(&mut self, line: usize, mut label: &str, hidden: Option<usize>) {
        if self.columns.iter().any(|c| !c.operators.is_empty()) {
            let further = usize::from(!self.records);
            let operators = |_, c: &ListColumn| fit_cell(&c.operators, c.width + further, false);
            self.line(line, label, further, operators);
            label = "";
        }
        self.line(line, label, 0, |i, c| {
            let name = if hidden == Some(i) { "" } else { &c.name };
            fit_cell(name, c.width, c.name_left)
        });
    }

    /// The cells of observation `row`, or of summary `kind`.
    fn values(&mut self, line: usize, label: &str, row: usize, kind: Option<usize>) {
        let (dotz, labvar) = (self.style.dotz, self.style.labvar);
        self.line(line, label, 0, |i, c| match kind {
            Some(kind) => {
                let text = c.summary[kind].as_deref().unwrap_or_default();
                let width = c.width.max(screen_width(text));
                fit_cell(text, width, c.left && labvar != Some(i))
            }
            None => fit_cell(&c.cell(row, dotz), c.width, c.cells_left),
        });
    }

    /// One framed record: its names, its values, or both.
    fn record(&mut self, label: &str, names: bool, values: Option<(usize, Option<usize>)>) {
        self.out.push('\n');
        self.border();
        let mut label = label;
        for line in 0..self.lines.len() {
            if line > 0 {
                self.rule(line - 1, line, false);
            }
            if names {
                let hidden = values.and_then(|v| v.1).and(self.style.labvar);
                self.names(line, label, hidden);
                label = "";
            }
            if let Some((row, kind)) = values {
                self.values(line, label, row, kind);
                label = "";
            }
        }
        self.border();
    }

    /// Print the observations `rows` and then the summaries `kinds`, each with its label.
    /// `header` is `None` for no names, else the rows after which they come again: 0 for a table
    /// that has them once and records that all have them, -1 for once.
    fn print(
        mut self,
        session: &mut StataSession,
        rows: &[usize],
        obs: bool,
        kinds: &[(&str, usize)],
        header: Option<i64>,
    ) -> Result<(), SessionError> {
        let style = self.style;
        let differs = |a: usize, b: usize| {
            let differs = |v: &StataVariable| v.data().get(a) != v.data().get(b);
            style.sepby.iter().any(differs)
        };
        let mut since = 0;
        let observations = rows.iter().map(|&row| (row, None));
        let summaries = kinds.iter().map(|&(label, kind)| (0, Some((label, kind))));
        for (i, (row, kind)) in observations.chain(summaries).enumerate() {
            let label = match kind {
                Some((label, _)) => label.to_string(),
                None if obs => format!("{}. ", row + 1),
                None => String::new(),
            };
            let page = i == 0 || header.is_some_and(|h| h > 0 && i % h as usize == 0);
            let page = page && kind.is_none();
            let kind = kind.map(|k| k.1);
            if self.records {
                if page && header.is_some_and(|h| h != 0) {
                    if i > 0 {
                        self.out.push('\n');
                    }
                    self.record("", true, None);
                }
                self.record(&label, header == Some(0), Some((row, kind)));
            } else {
                if page {
                    if i > 0 {
                        self.border();
                    }
                    if header.is_some() {
                        self.out.push('\n');
                    }
                    self.border();
                    if header.is_some() {
                        self.names(0, "", None);
                        self.rule(0, 0, false);
                    }
                    since = 0;
                }
                let full = style.separator > 0 && since == style.separator;
                if match kind {
                    Some(_) => i == rows.len(),
                    None => full || (i > 0 && differs(rows[i - 1], row)),
                } {
                    self.rule(0, 0, style.blank);
                    since = 0;
                }
                self.values(0, &label, row, kind);
                since += 1;
            }
            if self.out.len() > 1 << 16 {
                session.check_cancelled()?;
                self.flush(session);
            }
        }
        if !self.records {
            self.border();
        }
        self.flush(session);
        Ok(())
    }

    fn flush(&mut self, session: &mut StataSession) {
        if let Some(lines) = self.out.strip_suffix('\n') {
            session.write_output_line(lines);
        }
        self.out.clear();
    }
}

/// Execute `list [varlist] [if] [in] [, options]`.
///
/// Black-box Stata 19.5: labeled values print as their labels unless `nolabel`; a table when it
/// fits in the line, else (and with `display`) one framed record per observation. `r()` stays.
pub fn exec_list(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let options = ListOptions::parse(opts_raw)?;
    let (varlist, if_expr, in_range) = extract_if_in(main)?;
    let names = match varlist.trim() {
        "" => resolve_varlist(session.dataset(), "", true)?,
        varlist => resolve_varlist_repeats(session.dataset(), varlist)?,
    };
    let selection = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    let mut rows = Vec::with_capacity(selection.count());
    selection.for_each_row(|row| rows.push(row));
    let dataset = session.dataset();
    let variables = |option: &str| match options.argument(option) {
        Some(varlist) => resolve_varlist(dataset, varlist, false).map_err(|err| {
            SessionError::syntax(format!("{err}\noption {option}() incorrectly specified"))
        }),
        None => Ok(Vec::new()),
    };
    let labvar = match variables("labvar")?.as_slice() {
        [] => None,
        [name] => Some(names.iter().position(|n| n == name)),
        _ => {
            let what = "option labvar() incorrectly specified";
            return Err(SessionError::syntax(what));
        }
    };
    let blank = options.on("ds");
    let shortest = if options.on("compress") { 1 } else { 8 };
    let sepby = variables("sepby")?;
    let sepby = (sepby.iter().filter_map(|name| dataset.variable(name))).cloned();
    let sepby: Vec<StataVariable> = sepby.collect();
    let style = ListStyle {
        abbreviate: options.number("abbreviate", shortest, 1, 129)? as usize,
        string: options.number("string", 0, 1, 100_000)? as usize,
        linesize: options.number("linesize", session.linesize() as i64, 30, 255)? as usize,
        fast: options.on("fast") || options.off("compress"),
        dotz: !options.off("dotz"),
        clean: options.on("clean") || options.off("trim"),
        divider: options.on("divider"),
        blank,
        separator: match options.number("separator", -1, 0, 100_000)? {
            _ if !sepby.is_empty() => 0,
            -1 if blank => 1,
            -1 => 5,
            separator => separator as usize,
        },
        sepby,
        records: match options.find("table") {
            Some(table) => Some(!table.1),
            None => options.on("display").then_some(true),
        },
        labvar: labvar.flatten(),
    };
    let header = match options.find("header") {
        Some((_, false, _)) => None,
        Some((_, true, None)) => Some(-1),
        Some(_) if options.argument("header") == Some("-1") => Some(-1),
        _ => Some(options.number("header", 0, 0, 100_000)?),
    };

    let column = |name: &String| ListColumn::new(session, name, &options);
    let mut columns: Vec<ListColumn> = names.iter().map(column).collect();
    let mut kinds = Vec::new();
    let summaries = [("mean", "Mean "), ("sum", "Sum "), ("N", "N ")];
    for (kind, (option, label)) in summaries.into_iter().enumerate() {
        let chosen = match options.find(option) {
            Some((_, true, None)) => names.clone(),
            _ => variables(option)?,
        };
        let named = options.argument(option).is_some();
        for name in chosen.iter().filter(|_| named) {
            let Some(column) = names.iter().position(|n| n == name) else {
                let what = format!("{option}() variable {name} not in varlist");
                return Err(SessionError::runtime(111, what));
            };
            if columns[column].is_string() {
                let what = format!("may not specify {option}() for string variable {name}");
                return Err(SessionError::type_mismatch(what));
            }
        }
        if chosen.is_empty() {
            continue;
        }
        for (i, column) in columns.iter_mut().enumerate() {
            if style.labvar == Some(i) {
                column.summary[kind] = Some(label.trim().to_string());
            } else if chosen.contains(&names[i]) {
                column.summary[kind] = column.summarize(kind, &rows);
            }
        }
        kinds.push((if labvar.is_some() { "" } else { label }, kind));
    }
    if labvar == Some(None) && !kinds.is_empty() && !rows.is_empty() {
        return Err(SessionError::runtime(111, "labvar() not found in varlist"));
    }
    let is_constant = |column: &ListColumn| {
        let value = |row: &usize| column.var.data().get(*row);
        rows.iter().all(|row| value(row) == value(&rows[0]))
    };
    let mut constant: Vec<ListColumn> = variables("constant")?.iter().map(column).collect();
    if let Some(column) = constant.iter().find(|column| !is_constant(column)) {
        let what = format!("{} not constant", column.name);
        return Err(SessionError::runtime(459, what));
    }
    if rows.is_empty() || names.is_empty() || !session.output_enabled() {
        return Ok(());
    }
    let obs = !options.off("obs");
    let labeled = !kinds.is_empty() && labvar.is_none();
    // Room for the last observation of `in`, whatever `if` leaves of them.
    let last = match in_range {
        Some(range) => range.resolve(dataset.n_obs())?.end() + 1,
        None => dataset.n_obs(),
    };
    let digits = last.to_string().len();
    let gutter = match (obs, labeled) {
        (_, true) => digits.max(4) + 2,
        (true, false) => digits.max(3) + 2,
        (false, false) => 2,
    };
    if options.on("constant") && constant.is_empty() && kinds.is_empty() {
        (constant, columns) = columns.into_iter().partition(is_constant);
    }
    if !constant.is_empty() {
        let gutter = if labeled { gutter } else { 2 };
        let listing = Listing::new(&style, constant, &rows[..1], gutter);
        let header = header.filter(|h| !listing.records || *h != 0);
        listing.print(session, &rows[..1], false, &kinds, header)?;
    }
    if columns.is_empty() {
        let (n, s) = (rows.len(), if rows.len() == 1 { "" } else { "s" });
        session.write_output_line(&format!("  (no variables vary in {n} observation{s})"));
        return Ok(());
    }
    Listing::new(&style, columns, &rows, gutter).print(session, &rows, obs, &kinds, header)
}

/// Execute `levelsof varname [if] [in] [, local(macname) clean missing separate(str)]`.
///
/// Numeric levels are rendered with `%18.0g` (in Stata sort order, extended missing values
/// last); string levels are compound-double-quoted unless `clean`. Returns `r(levels)`,
/// `r(N)` (observations used) and `r(r)` (number of distinct levels).
pub fn exec_levelsof(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    use crate::dataset::ColumnData;
    /// Up to so many rows a sort is faster than a table of the values of the whole column.
    const FEW_TO_SORT: usize = 1000;
    let (main, opts_raw) = split_options(rest);
    let opts = parse_options(opts_raw)?;
    let mut local_name: Option<String> = None;
    let mut clean = false;
    let mut include_missing = false;
    let mut separator = " ".to_string();
    for opt in &opts {
        let lower = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref().map(str::trim);
        match lower.as_str() {
            "l" | "lo" | "loc" | "loca" | "local" => {
                let name = arg
                    .filter(|a| !a.is_empty())
                    .ok_or_else(|| SessionError::syntax("local() requires a macro name"))?;
                local_name = Some(name.to_string());
            }
            "c" | "cl" | "cle" | "clea" | "clean" if arg.is_none() => clean = true,
            "m" | "mi" | "mis" | "miss" | "missi" | "missin" | "missing" if arg.is_none() => {
                include_missing = true;
            }
            "s" | "se" | "sep" | "sepa" | "separ" | "separa" | "separat" | "separate" => {
                let raw = opt.arg.as_deref().unwrap_or("");
                separator = if raw.trim_start().starts_with('"') {
                    crate::commands::unquote_stata_string(raw.trim())?
                } else {
                    raw.to_string()
                };
            }
            _ => {
                return Err(SessionError::option_not_allowed(&opt.name));
            }
        }
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(main)?;
    let names = resolve_varlist(session.dataset(), &varlist_raw, true)?;
    if names.len() != 1 {
        return Err(SessionError::syntax(if names.is_empty() {
            "varname required"
        } else {
            "too many variables specified"
        }));
    }
    let selection = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    let ds = session.dataset();
    let column = ds.variable_index(&names[0]).expect("resolved variable");
    let data = ds.variables()[column].data();
    let is_string = matches!(data, ColumnData::Str(_) | ColumnData::StrL(_));
    let sorted_levels = |mut levels: Vec<StataNum>| {
        levels.sort_by(|a, b| a.cmp_stata(*b));
        levels.dedup_by(|a, b| a.cmp_stata(*b) == std::cmp::Ordering::Equal);
        levels
    };
    // A few numbers of many are put in order at once. Everything else needs a flag for each row.
    let is_few = !is_string && selection.count() <= FEW_TO_SORT;
    let few = is_few.then(|| selection.few_rows(ds.n_obs())).flatten();
    let few: Option<Vec<StataNum>> = few.map(|rows| {
        let cells = rows.into_iter().filter_map(|row| data.get_num(row));
        cells
            .filter(|x| include_missing || x.finite().is_some())
            .collect()
    });
    let mut mask = match few {
        Some(_) => Vec::new(),
        None => selection.to_mask(ds.n_obs()),
    };
    if few.is_none() && !include_missing {
        data.unselect_missing(&mut mask);
    }
    let used = match &few {
        Some(cells) => cells.len(),
        None => mask.iter().filter(|&&on| on).count(),
    };
    let (display_rendered, macro_rendered): (Vec<String>, Vec<String>) = if is_string {
        ds.column_levels(column, &mask, session.processors())
            .first_rows
            .into_iter()
            .map(|row| {
                let b = data.str_bytes_at(row).unwrap_or_default();
                let disp = String::from_utf8_lossy(b).into_owned();
                let mac = crate::byte_text::bytes_to_text(b).into_owned();
                if clean {
                    (disp, mac)
                } else {
                    (format!("`\"{disp}\"'"), format!("`\"{mac}\"'"))
                }
            })
            .unzip()
    } else {
        let levels: Vec<StataNum> = if let Some(cells) = few {
            sorted_levels(cells)
        } else if let Some(levels) = data.few_levels(&mask) {
            let firsts = levels.first_rows.iter();
            firsts.filter_map(|&row| data.get_num(row)).collect()
        } else {
            let selected = (0..mask.len()).filter(|&row| mask[row]);
            sorted_levels(selected.filter_map(|row| data.get_num(row)).collect())
        };
        let nums: Vec<String> = levels
            .into_iter()
            .map(|v| {
                crate::runtime::expr_ext::format_display(v, "%18.0g")
                    .map(|s| s.trim().to_string())
                    .unwrap_or_default()
            })
            .collect();
        (nums.clone(), nums)
    };
    let n_levels = display_rendered.len();
    let display_sep = crate::byte_text::display_text(&separator);
    let display_joined = display_rendered.join(&display_sep);
    let macro_joined = macro_rendered.join(&separator);
    if used == 0 {
        session.r_returns_mut().clear();
        session
            .r_returns_mut()
            .set_scalar("N", StataScalar::Float(0.0));
        session
            .r_returns_mut()
            .set_scalar("r", StataScalar::Float(0.0));
        if let Some(name) = local_name {
            session.set_local_macro(name, String::new());
        }
        // Black-box Stata 19.5: no nonmissing values (or no selected observations) is not
        // an error: `_rc = 0`, `r(N) = r(r) = 0` and an empty `r(levels)`.
        return Ok(());
    }
    session.write_output_line(&display_joined);
    session.r_returns_mut().clear();
    session
        .r_returns_mut()
        .set_scalar("N", StataScalar::Float(used as f64));
    session
        .r_returns_mut()
        .set_scalar("r", StataScalar::Float(n_levels as f64));
    session
        .r_returns_mut()
        .set_macro("levels", macro_joined.clone());
    if let Some(name) = local_name {
        session.set_local_macro(name, macro_joined);
    }
    Ok(())
}

/// Execute `inspect [varlist] [if] [in]` (min abbreviation `ins`).
///
/// Summarizes sign, signed-32-bit integrality (`|v| <= 2_147_483_647`), unique count keyed at
/// single precision (`f32`, up to 99, `.` if >99), and unlabeled values (`N_undoc`, `.` when
/// no value label is attached or variable is string) into `r()` for the last variable in
/// `varlist`. Black-box verified against StataNow/SE 19.5: options (including a trailing `,`)
/// are `r(101)`; an empty dataset with no variables succeeds without altering `r()`.
pub fn exec_inspect(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, _opts) = split_options(rest);
    if main.len() < rest.len() {
        return Err(SessionError::runtime(101, "options not allowed"));
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(main)?;
    let var_names = resolve_varlist_as_listed(session.dataset(), &varlist_raw, true)?;
    let sample = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    if var_names.is_empty() {
        return Ok(());
    }

    struct InspectStats {
        n: usize,
        neg: usize,
        negint: usize,
        zero: usize,
        pos: usize,
        posint: usize,
        uniq: Option<usize>,
        undoc: Option<usize>,
    }

    let mut last_stats: Option<InspectStats> = None;
    for name in &var_names {
        let var = session
            .dataset()
            .variable(name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?;
        if var.storage_type().is_string() {
            if session.output_enabled() {
                session.write_output_line(&format!("{name}:  string variable"));
            }
            last_stats = Some(InspectStats {
                n: 0,
                neg: 0,
                negint: 0,
                zero: 0,
                pos: 0,
                posint: 0,
                uniq: Some(0),
                undoc: None,
            });
            continue;
        }

        let val_label = var
            .value_label_name
            .as_deref()
            .and_then(|lname| session.dataset().value_labels().get(lname));
        let data = var.data();
        let mut n_nonmiss = 0usize;
        let mut n_neg = 0usize;
        let mut n_negint = 0usize;
        let mut n_zero = 0usize;
        let mut n_pos = 0usize;
        let mut n_posint = 0usize;
        let mut n_undoc = 0usize;
        let mut unique: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
        let mut too_many_unique = false;

        sample.for_each_row(|row| {
            let Some(StataNum::Finite(v)) = data.get_num(row) else {
                return;
            };
            n_nonmiss += 1;
            if v < 0.0 {
                n_neg += 1;
                if v.fract() == 0.0 && v.abs() <= i32::MAX as f64 {
                    n_negint += 1;
                }
            } else if v == 0.0 {
                n_zero += 1;
            } else {
                n_pos += 1;
                if v.fract() == 0.0 && v.abs() <= i32::MAX as f64 {
                    n_posint += 1;
                }
            }
            if !too_many_unique {
                // Black-box Stata 19.5: `inspect` buckets distinct values at single precision
                // (`f32`), collapsing ±0.0 (including underflowed subnormals) to +0.0.
                let f = v as f32;
                let canon = if f == 0.0 { 0.0f32 } else { f };
                unique.insert(canon.to_bits());
                if unique.len() > 99 {
                    too_many_unique = true;
                }
            }
            if let Some(vl) = val_label {
                let documented = v.fract() == 0.0
                    && v >= i32::MIN as f64
                    && v <= i32::MAX as f64
                    && vl.contains_key(&(v as i32));
                if !documented {
                    n_undoc += 1;
                }
            }
        });

        let unique_opt = (!too_many_unique).then_some(unique.len());
        let undoc_opt = val_label.map(|_| n_undoc);
        if session.output_enabled() {
            let uniq_s = unique_opt.map_or_else(|| ">99".to_string(), |u| u.to_string());
            session.write_output_line(&format!(
                "{name}:  N={n_nonmiss}  unique={uniq_s}  neg={n_neg}  zero={n_zero}  pos={n_pos}"
            ));
        }
        last_stats = Some(InspectStats {
            n: n_nonmiss,
            neg: n_neg,
            negint: n_negint,
            zero: n_zero,
            pos: n_pos,
            posint: n_posint,
            uniq: unique_opt,
            undoc: undoc_opt,
        });
    }

    if let Some(stats) = last_stats {
        let r = session.r_returns_mut();
        r.clear();
        r.set_scalar("N", StataScalar::Float(stats.n as f64));
        r.set_scalar("N_neg", StataScalar::Float(stats.neg as f64));
        r.set_scalar("N_negint", StataScalar::Float(stats.negint as f64));
        r.set_scalar("N_0", StataScalar::Float(stats.zero as f64));
        r.set_scalar("N_pos", StataScalar::Float(stats.pos as f64));
        r.set_scalar("N_posint", StataScalar::Float(stats.posint as f64));
        r.set_scalar(
            "N_unique",
            stats
                .uniq
                .map_or(StataScalar::Missing(StataMissing::Dot), |u| {
                    StataScalar::Float(u as f64)
                }),
        );
        r.set_scalar(
            "N_undoc",
            stats
                .undoc
                .map_or(StataScalar::Missing(StataMissing::Dot), |u| {
                    StataScalar::Float(u as f64)
                }),
        );
    }
    Ok(())
}
