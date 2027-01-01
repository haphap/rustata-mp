//! Base levels beside terms that list single levels (`2.g`, `2.g##i.h`), measured in Stata 19.5.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::{BaseSpec, LogicalAtom, ParsedTermList, resolve_fvset_base_spec};
use crate::dataset::StataDataset;
use crate::session::SessionError;

std::thread_local! {
    pub(super) static SHARED_LEVELS: Cell<bool> = const { Cell::new(false) };
    pub(super) static SKIPS_BASE: Cell<bool> = const { Cell::new(false) };
}

/// While it lives, fits do not get the base of `fvset base #`: `3.g` stays alone.
pub(crate) struct WithoutFvsetBase(bool);

impl WithoutFvsetBase {
    pub(crate) fn new() -> Self {
        Self(SKIPS_BASE.replace(true))
    }
}

impl Drop for WithoutFvsetBase {
    fn drop(&mut self) {
        SKIPS_BASE.set(self.0);
    }
}

/// Below version 15 of the user (`c(userversion)`), all terms share the levels that any of them
/// lists. The version of a program does not count.
pub(crate) fn set_thread_user_version(version: f64) {
    SHARED_LEVELS.set(version < 15.0);
}

/// What the terms say about one variable.
#[derive(Default)]
struct Listed {
    /// The levels of its main effect.
    main: BTreeSet<i64>,
    /// The levels of all terms.
    all: BTreeSet<i64>,
    /// The levels of `o#.g`.
    omitted: BTreeSet<i64>,
    /// The base of `ib#.g`, `2b.g` or `ibn.g`.
    explicit: Option<BaseSpec>,
    /// A term names the variable twice (`1.g#2.g`).
    repeated: bool,
    /// A level stands in a token that crosses one with `ib#.` of its variable (`2.g#ib3.g`).
    crossed: bool,
    /// The first term with the variable is a single level before `##`.
    from_double: bool,
    /// `ib#.g` stands after other terms, and none of them names a base.
    late_base: bool,
}

fn survey(
    parsed: &ParsedTermList,
    terms: &[Vec<LogicalAtom>],
) -> Result<BTreeMap<String, Listed>, SessionError> {
    let mut found: BTreeMap<String, Listed> = BTreeMap::new();
    for (term, typed) in terms.iter().zip(&parsed.terms) {
        let mut seen: Vec<&str> = Vec::new();
        for atom in term {
            let (LogicalAtom::SingleLevel { var, .. } | LogicalAtom::Factor { var, .. }) = atom
            else {
                continue;
            };
            let is_single = matches!(atom, LogicalAtom::SingleLevel { .. });
            let is_later = found.contains_key(var);
            let entry = found.entry(var.clone()).or_insert_with(|| Listed {
                from_double: typed.from_double && is_single,
                ..Listed::default()
            });
            entry.repeated |= seen.contains(&var.as_str());
            entry.crossed |= typed.names_base && is_single;
            seen.push(var);
            let base = match atom {
                LogicalAtom::SingleLevel {
                    level,
                    base,
                    base_none,
                    ..
                } => {
                    entry.all.insert(*level);
                    if term.len() == 1 {
                        entry.main.insert(*level);
                    }
                    match (base, base_none) {
                        (true, _) => BaseSpec::Level(*level),
                        (_, true) => BaseSpec::None,
                        _ => BaseSpec::Default,
                    }
                }
                LogicalAtom::Factor {
                    base,
                    omitted_levels,
                    ..
                } => {
                    let names_level = matches!(base, BaseSpec::Level(_));
                    entry.late_base |= names_level && is_later && entry.explicit.is_none();
                    entry.omitted.extend(omitted_levels);
                    *base
                }
                LogicalAtom::Continuous { .. } => BaseSpec::Default,
            };
            if base != BaseSpec::Default && *entry.explicit.get_or_insert(base) != base {
                return Err(SessionError::syntax(format!(
                    "conflicting base levels specified for factor variable {var}"
                )));
            }
        }
    }
    found.retain(|_, listed| !listed.all.is_empty());
    Ok(found)
}

/// The base that `spec` names among `levels`. A level that stands alone is no base by its place.
fn base_in(
    spec: BaseSpec,
    levels: &BTreeSet<i64>,
    counts: Option<&BTreeMap<i64, f64>>,
) -> Option<i64> {
    let count = |level: &i64| counts.and_then(|c| c.get(level)).copied().unwrap_or(0.0);
    match spec {
        BaseSpec::None => None,
        BaseSpec::Level(level) => Some(level),
        _ if levels.len() < 2 => None,
        BaseSpec::Default | BaseSpec::First => levels.first().copied(),
        BaseSpec::Last => levels.last().copied(),
        BaseSpec::Freq => {
            (levels.iter().rev().copied()).max_by(|a, b| count(a).total_cmp(&count(b)))
        }
    }
}

/// The variables with something special in their interactions.
#[derive(Default)]
pub(super) struct Settled {
    /// The first term with the variable is a single level before `##`. The base is omitted in interactions with other
    /// factors (`2b.g##i.h`), but not in those after `2b.g` as a term of its own.
    pub(super) from_double: HashSet<String>,
    /// The sample lacks the base that `ib(last).g` chose. It has no cells in interactions.
    pub(super) without_cells: HashSet<String>,
}

/// Settle the bases of the variables with listed levels:
///
/// - The level of `fvset base #` joins a main effect that lists levels, as if `#b.g` were typed
///   (`2.g` is `2.g 3b.g`), unless a term names a base.
/// - `ib(first).g`, `ib(last).g` and `ib(freq).g` choose among the levels of such a main effect.
///   With one level there is no base.
/// - Below version 15 every term of the variable runs through all levels that are listed anywhere
///   (`2.g i.g#c.x` is `2.g 2.g#c.x`), and `fvset base #` joins them. The levels and counts of the
///   sample are cut to these.
///
/// `adds_base` is false if the terms have the base of `fvset` already.
pub(super) fn settle(
    dataset: &StataDataset,
    parsed: &ParsedTermList,
    terms: &mut Vec<Vec<LogicalAtom>>,
    factor_levels: &mut BTreeMap<String, Vec<i64>>,
    factor_counts: &mut HashMap<String, BTreeMap<i64, f64>>,
    adds_base: bool,
) -> Result<Settled, SessionError> {
    let mut settled = Settled::default();
    let shared = SHARED_LEVELS.get();
    let adds_base = adds_base && !SKIPS_BASE.get();
    for (name, listed) in survey(parsed, terms)? {
        if listed.from_double {
            settled.from_double.insert(name.clone());
        }
        let set = resolve_fvset_base_spec(dataset, &name);
        if listed.crossed && matches!(set, BaseSpec::Level(_)) {
            let what = format!("fvset base of {name} with a level crossed with ib#.{name}");
            return Err(SessionError::not_implemented(what));
        }
        let counts = factor_counts.get(&name);
        if shared && !listed.repeated {
            let spec = listed.explicit.unwrap_or(set);
            let mut levels = listed.all;
            levels.extend(listed.omitted);
            if let BaseSpec::Level(level) = spec
                && levels.insert(level)
                && listed.late_base
            {
                return Err(SessionError::runtime(175, "factor level out of range"));
            }
            let base = base_in(spec, &levels, counts).map_or(BaseSpec::None, BaseSpec::Level);
            share_levels(terms, &name, base);
            if let Some(counts) = factor_counts.get_mut(&name) {
                counts.retain(|level, _| levels.contains(level));
            }
            factor_levels.insert(name, levels.into_iter().collect());
            continue;
        }
        if listed.main.len() == 1 {
            drop_repeated(terms, &name);
        }
        if listed.main.is_empty() {
            continue;
        }
        match (listed.explicit, set) {
            (None, BaseSpec::Level(level)) if adds_base => add_base(terms, &name, level),
            // With `o2.g` in the list, `merge_omitted_levels` settles the base.
            (Some(spec @ (BaseSpec::First | BaseSpec::Last | BaseSpec::Freq)), _)
                if listed.omitted.is_empty() =>
            {
                let base = base_in(spec, &listed.main, counts);
                let in_sample = factor_levels.get(&name);
                if base.is_some_and(|base| in_sample.is_none_or(|all| !all.contains(&base))) {
                    settled.without_cells.insert(name.clone());
                }
                let base = base.map_or(BaseSpec::None, BaseSpec::Level);
                for atom in terms.iter_mut().flatten() {
                    if let LogicalAtom::Factor { var, base: own, .. } = atom
                        && *var == name
                        && *own == spec
                    {
                        *own = base;
                    }
                }
            }
            _ => {}
        }
    }
    Ok(settled)
}

/// Keep the first `2.g` only. With more levels, the list of the main effect does that.
fn drop_repeated(terms: &mut Vec<Vec<LogicalAtom>>, name: &str) {
    let is_plain = |term: &Vec<LogicalAtom>| matches!(&term[..], [LogicalAtom::SingleLevel { var, base: false, omitted: false, .. }] if var == name);
    if terms.iter().filter(|term| is_plain(term)).count() < 2 {
        return;
    }
    let mut is_first = true;
    terms.retain_mut(|term| {
        if !is_plain(term) || std::mem::take(&mut is_first) {
            if is_plain(term)
                && let LogicalAtom::SingleLevel { base_none, .. } = &mut term[0]
            {
                *base_none = false;
            }
            return true;
        }
        false
    });
}

/// Mark `level` as the base of the main effect of `name`, and add it if it is not listed.
fn add_base(terms: &mut Vec<Vec<LogicalAtom>>, name: &str, level: i64) {
    let mut last = 0;
    for (at, term) in terms.iter_mut().enumerate() {
        if let [
            LogicalAtom::SingleLevel {
                var,
                level: own,
                base,
                ..
            },
        ] = term.as_mut_slice()
            && var == name
        {
            if *own == level {
                *base = true;
                return;
            }
            last = at;
        }
    }
    let base = LogicalAtom::SingleLevel {
        var: name.to_string(),
        level,
        base: true,
        base_none: false,
        omitted: false,
    };
    terms.insert(last + 1, vec![base]);
}

/// Let every term of `name` run through all of its levels.
fn share_levels(terms: &mut [Vec<LogicalAtom>], name: &str, spec: BaseSpec) {
    for atom in terms.iter_mut().flatten() {
        match atom {
            LogicalAtom::SingleLevel {
                var,
                level,
                base,
                omitted,
                ..
            } if var == name => {
                let omitted_levels = (*omitted && !*base).then_some(*level);
                *atom = LogicalAtom::Factor {
                    var: var.clone(),
                    base: spec,
                    omitted_all: false,
                    omitted_levels: omitted_levels.into_iter().collect(),
                };
            }
            LogicalAtom::Factor { var, base, .. } if var == name => *base = spec,
            _ => {}
        }
    }
}
