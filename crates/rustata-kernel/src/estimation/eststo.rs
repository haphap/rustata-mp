//! Pure-Rust `eststo` and `estadd` (the `estout` package's estimation-set bookkeeping).
//!
//! `eststo` keeps its ordered list of stored sets in the global macro `$eststo` and its running
//! counter in `$eststo_counter` (both visible to user code exactly like the package's own
//! globals). Each call first prunes `$eststo` of sets that are no longer stored (`estimates drop`
//! / `estimates clear`); an empty list resets the counter. Unnamed sets are `est<counter>`.
//!
//! `estadd` adds `e()` scalars, macros, or matrices to the active results and, when the active
//! results are a stored set (`e(_estimates_name)`), refreshes that stored copy as well.

use crate::commands::{parse_options, split_options};
use crate::dataset::StataNum;
use crate::estimation::estpost::tabstat_stats;
use crate::estimation::sample::WeightKind;
use crate::session::{
    MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
    StoredEstimateSlot,
};

/// Global macro holding the ordered `eststo` set names.
pub const ESTSTO_LIST_GLOBAL: &str = "eststo";
/// Global macro holding the `eststo` running counter.
pub const ESTSTO_COUNTER_GLOBAL: &str = "eststo_counter";

/// Split `eststo [name] [, options] [: command]` behind its top-level colon.
#[must_use]
pub fn split_eststo_colon(rest: &str) -> (&str, Option<&str>) {
    let bytes = rest.as_bytes();
    let mut in_quotes = false;
    let mut depth = 0usize;
    let mut idx = 0usize;
    while idx < bytes.len() {
        match bytes[idx] {
            b'"' => in_quotes = !in_quotes,
            b'(' if !in_quotes => depth += 1,
            b')' if !in_quotes => depth = depth.saturating_sub(1),
            b':' if !in_quotes && depth == 0 => {
                return (&rest[..=idx], Some(&rest[idx + 1..]));
            }
            _ => {}
        }
        idx += 1;
    }
    (rest, None)
}

/// Current `$eststo` names, pruned of sets that are no longer stored and of repeats (first
/// occurrence kept).
#[must_use]
pub fn eststo_names(session: &StataSession) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for name in session
        .global_macro(ESTSTO_LIST_GLOBAL)
        .unwrap_or("")
        .split_whitespace()
    {
        if session.stored_estimates().contains_key(name) && !names.iter().any(|n| n == name) {
            names.push(name.to_string());
        }
    }
    names
}

/// Parsed `eststo` head (`[name] [, title(string) addscalars(list) noesample|esample]`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EststoSpec {
    pub name: Option<String>,
    pub title: Option<String>,
    pub noesample: bool,
    /// The text of `addscalars()`, read once the command behind the colon has run.
    scalars: Option<String>,
    /// `eststo dir`: list the stored sets.
    dir: bool,
    /// `eststo drop namelist`: the sets to drop, by name, wildcard or number.
    drop: Vec<String>,
}

/// Parse the head of `eststo`, with the colon if a command follows.
pub fn parse_eststo_head(head: &str) -> Result<EststoSpec, SessionError> {
    let (head, stores) = match head.strip_suffix(':') {
        Some(head) => (head, true),
        None => (head, false),
    };
    let (main, opts_raw) = split_options(head);
    let mut spec = EststoSpec::default();
    let words: Vec<&str> = main.split_whitespace().collect();
    match words.as_slice() {
        [] => {}
        ["dir"] if !stores && opts_raw.is_empty() => spec.dir = true,
        ["drop", names @ ..] if !stores && opts_raw.is_empty() && !names.is_empty() => {
            spec.drop = names.iter().map(ToString::to_string).collect();
        }
        ["dir" | "drop" | "clear", ..] if !stores || words.len() > 1 => {
            return Err(SessionError::syntax(format!("eststo {main} invalid")));
        }
        [name] => spec.name = Some((*name).to_string()),
        _ => {
            return Err(SessionError::runtime(
                103,
                "eststo: too many names specified",
            ));
        }
    }
    let mut seen_esample = false;
    for opt in parse_options(opts_raw)? {
        // Black-box Stata 19.5 (`eststo`): option names are case-sensitive (`NOESAMPLE` -> r(198))
        // and `esample` abbreviates to `e`..`esample` while `noesample` requires `noe`..`noesample`.
        match opt.raw_name.as_str() {
            "ti" | "tit" | "titl" | "title" => {
                let arg = opt.arg.as_deref().unwrap_or("").trim();
                spec.title = Some(
                    if let Some(inner) = arg.strip_prefix("`\"").and_then(|s| s.strip_suffix("\"'"))
                    {
                        inner.to_string()
                    } else if arg.starts_with('"') {
                        crate::commands::unquote_stata_string(arg)?
                    } else {
                        arg.to_string()
                    },
                );
            }
            s if s.len() >= 3 && "noesample".starts_with(s) => {
                if opt.arg.is_some() {
                    return Err(SessionError::syntax(format!(
                        "option {}() not allowed",
                        opt.name
                    )));
                }
                if seen_esample {
                    return Err(SessionError::option_not_allowed(&opt.name));
                }
                seen_esample = true;
                spec.noesample = true;
            }
            s if !s.is_empty() && "esample".starts_with(s) => {
                if opt.arg.is_some() {
                    return Err(SessionError::syntax(format!(
                        "option {}() not allowed",
                        opt.name
                    )));
                }
                if seen_esample {
                    return Err(SessionError::option_not_allowed(&opt.name));
                }
                seen_esample = true;
                spec.noesample = false;
            }
            "no" => {
                return Err(SessionError::syntax("option no not allowed"));
            }
            s if s.len() >= 3 && "addscalars".starts_with(s) => {
                let Some(list) = opt.arg.filter(|_| spec.scalars.is_none()) else {
                    return Err(SessionError::option_not_allowed(s));
                };
                spec.scalars = Some(list);
            }
            // Valid Stata `eststo` options not yet implemented report r(199) rather than r(198)
            // so Crater clusters keep unimplemented feature gaps visible.
            s if (!s.is_empty() && "refresh".starts_with(s))
                || (!s.is_empty() && "missing".starts_with(s))
                || (s.len() >= 3 && "nocopy".starts_with(s))
                || (!s.is_empty() && "prefix".starts_with(s)) =>
            {
                return Err(SessionError::not_implemented(format!(
                    "option {} on eststo",
                    opt.raw_name
                )));
            }
            _ => {
                return Err(SessionError::option_not_allowed(&opt.raw_name));
            }
        }
    }
    Ok(spec)
}

/// `addscalars(name exp [name exp ...] [, replace])`: black-box, each scalar joins `e()` in its
/// turn, so those before one that fails stay there. A name counts as taken only if it was in `e()`
/// before the call, and `replace` does not let a scalar take the place of a matrix.
fn add_listed_scalars(session: &mut StataSession, text: &str) -> Result<(), SessionError> {
    let (list, options) = split_options(text);
    let replace = match parse_options(options)?.as_slice() {
        [] => false,
        [opt]
            if opt.arg.is_none()
                && opt.raw_name.len() >= 3
                && "replace".starts_with(&opt.raw_name) =>
        {
            true
        }
        _ => return Err(SessionError::syntax(format!("{options} invalid"))),
    };
    let mut words: Vec<String> = vec![String::new()];
    let mut depth = 0usize;
    for c in list.chars() {
        depth = match c {
            '(' => depth + 1,
            ')' => depth.saturating_sub(1),
            _ => depth,
        };
        match words.last_mut() {
            Some(word) if depth > 0 || !c.is_whitespace() => word.push(c),
            Some(word) if !word.is_empty() => words.push(String::new()),
            _ => {}
        }
    }
    words.retain(|word| !word.is_empty());
    let before = session.e_returns();
    let texts = before.scalars.keys().chain(before.macros.keys());
    let texts: Vec<String> = texts.cloned().collect();
    let matrices: Vec<String> = before.matrices.keys().cloned().collect();
    for pair in words.chunks(2) {
        let invalid = || SessionError::syntax(format!("{} invalid", pair.join(" ")));
        let [name, exp] = pair else {
            return Err(invalid());
        };
        validate_name(name)?;
        if !replace && texts.contains(name) {
            return Err(SessionError::runtime(
                110,
                format!("e({name}) already defined"),
            ));
        }
        let value = eval_scalar_expr(session, exp).map_err(|_| invalid())?;
        if matrices.contains(name) {
            return Err(invalid());
        }
        session.e_returns_mut().scalars.remove(name);
        add_e_scalar(session, name, value);
    }
    Ok(())
}

/// Store the active results as an `eststo` set (after any `: command` has run), or carry out
/// `eststo dir` and `eststo drop`.
pub fn eststo_store(session: &mut StataSession, spec: &EststoSpec) -> Result<String, SessionError> {
    let mut names = eststo_names(session);
    if spec.dir || !spec.drop.is_empty() {
        // Black-box: a number is that of an `est#`, and names that match no set do nothing. The
        // counter starts again at a call that finds no sets, not at the one that drops the last.
        let patterns = spec.drop.iter().map(|name| match name.parse::<u64>() {
            Ok(number) => format!("est{number}"),
            Err(_) => name.clone(),
        });
        let patterns: Vec<String> = patterns.collect();
        let (gone, left): (Vec<String>, Vec<String>) = names.iter().cloned().partition(|name| {
            patterns
                .iter()
                .any(|pattern| crate::commands::wildcard_match(pattern, name))
        });
        if names.is_empty() {
            session.set_global_macro(ESTSTO_COUNTER_GLOBAL, "");
        }
        session.set_global_macro(ESTSTO_LIST_GLOBAL, left.join(" "));
        for (action, sets) in [
            ("dir", if spec.dir { left } else { Vec::new() }),
            ("drop", gone),
        ] {
            if !sets.is_empty() {
                let command = format!("{action} {}", sets.join(" "));
                crate::estimation::estimates::exec_estimates(session, &command)?;
            }
        }
        return Ok(String::new());
    }
    let mut counter: u64 = if names.is_empty() {
        0
    } else {
        session
            .global_macro(ESTSTO_COUNTER_GLOBAL)
            .and_then(|c| c.trim().parse().ok())
            .unwrap_or(names.len() as u64)
    };
    // Black-box Stata 19.5: an unnamed store always advances the counter and stores
    // `est<counter>`, even over an existing set of that name, and lists the name again
    // (`eststo est2; eststo; eststo` stores `est2`, then `est2` again, then `est3`, leaving
    // `$eststo = "est2 est3"`); a named store advances it only for a new name
    // (`eststo a; eststo a; eststo` -> `a est2`).
    let name = match &spec.name {
        Some(name) => {
            if !names.contains(name) {
                counter += 1;
            }
            name.clone()
        }
        None => {
            counter += 1;
            format!("est{counter}")
        }
    };
    let append = spec.name.is_none() || !names.contains(&name);
    // `eststo` stores results that lack `e(cmd)` (e.g. after a bare `ereturn post b`) by
    // setting `e(cmd)` to ".".
    let e = session.e_returns();
    let has_results = !e.matrices.is_empty() || !e.scalars.is_empty() || !e.macros.is_empty();
    if let Some(list) = &spec.scalars {
        add_listed_scalars(session, list)?;
        if !has_results {
            return Err(SessionError::runtime(301, "last estimates not found"));
        }
    }
    let e = session.e_returns();
    if has_results && e.macros.get("cmd").is_none_or(String::is_empty) {
        session.e_returns_mut().set_macro("cmd", ".".to_string());
        if let Some(mut est) = session.active_estimation().cloned() {
            est.macros.insert("cmd".to_string(), ".".to_string());
            session.set_active_estimation(Some(est));
        }
    }
    let mut store_cmd = format!("store {name}");
    if let Some(title) = &spec.title {
        store_cmd.push_str(&format!(", title(`\"{title}\"')"));
    }
    if spec.noesample {
        // Black-box Stata 19.5 (`eststo, noesample`): omit `_est_<name>` and clear the stored
        // estimation's `esample` while keeping the active `e(sample)` intact after `eststo` returns.
        let saved_sample = session.e_sample().map(ToOwned::to_owned);
        let saved_est = session.active_estimation().cloned();
        let _ = session.set_e_sample(None);
        if let Some(mut est) = saved_est.clone() {
            est.esample.clear();
            session.set_active_estimation(Some(est));
        }
        let store_res = crate::estimation::estimates::exec_estimates(session, &store_cmd);
        session.set_active_estimation(saved_est);
        let _ = session.set_e_sample(saved_sample);
        store_res?;
    } else {
        crate::estimation::estimates::exec_estimates(session, &store_cmd)?;
    }
    if append {
        // The repeat an unnamed collision adds stays in `$eststo` until the next prune.
        names.push(name.clone());
    }
    session.set_global_macro(ESTSTO_LIST_GLOBAL, names.join(" "));
    session.set_global_macro(ESTSTO_COUNTER_GLOBAL, counter.to_string());
    Ok(name)
}

/// `eststo clear`: drop every stored `eststo` set and reset the bookkeeping globals.
pub fn eststo_clear(session: &mut StataSession) -> Result<(), SessionError> {
    let names = eststo_names(session);
    if !names.is_empty() {
        crate::estimation::estimates::exec_estimates(
            session,
            &format!("drop {}", names.join(" ")),
        )?;
    }
    session.set_global_macro(ESTSTO_LIST_GLOBAL, "");
    session.set_global_macro(ESTSTO_COUNTER_GLOBAL, "");
    Ok(())
}

/// Execute `estadd scalar|local|matrix ... [, replace] [: namelist]`.
pub fn exec_estadd(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (head, targets) = split_eststo_colon(rest);
    let head = head.strip_suffix(':').unwrap_or(head);
    // The stored set the active results came from (`estimates store` tags them): additions
    // to it also show up in the active `e()`, as in Stata.
    let active_name = session
        .e_returns()
        .get_macro("_estimates_name")
        .filter(|name| crate::estimation::outreg::active_is_stored(session, name))
        .map(str::to_string);
    let Some(targets) = targets else {
        // Black-box: stored results take their sample from `_est_<name>`, which the user may have
        // changed.
        if let Some(name) = active_name {
            take_stored_sample(session, &name, true)?;
        }
        return exec_estadd_active(session, rest);
    };
    let mut names: Vec<String> = Vec::new();
    for pat in targets.split_whitespace() {
        let matched: Vec<String> = session
            .stored_estimate_names()
            .iter()
            .filter(|n| crate::commands::wildcard_match(pat, n))
            .cloned()
            .collect();
        if matched.is_empty() {
            return Err(SessionError::runtime(
                111,
                format!("estimation result {pat} not found"),
            ));
        }
        // Black-box: a name given twice counts once.
        let new = matched.into_iter().filter(|name| !names.contains(name));
        names.extend(new.collect::<Vec<_>>());
    }
    // Apply to each stored set by temporarily making it the active `e()` (dataset untouched).
    let mut saved_e = session.e_returns().clone();
    let mut saved_est = session.active_estimation().cloned();
    let mut saved_sample = session.e_sample().map(ToOwned::to_owned);
    let generation_constraints = session.test_constraints().cloned();
    let mut outcome = Ok(());
    for (at, name) in names.iter().enumerate() {
        let Some(slot) = session.stored_estimates().get(name).cloned() else {
            continue;
        };
        *session.e_returns_mut() = slot.e_returns;
        session.set_active_estimation(slot.estimation);
        let is_active = active_name.as_ref() == Some(name);
        take_stored_sample(session, name, is_active)?;
        let added = exec_estadd_active(session, head);
        // Black-box Stata 19.5: `estimates restore` reverses the scalar lists on the way, but not
        // those of results that are active already. A call that fails restores the active ones if
        // it was still to get to them.
        if !is_active && let Some(slot) = session.stored_estimates_mut().get_mut(name) {
            crate::estimation::outreg::reverse_e_scalar_list(&mut slot.e_returns);
        }
        if let Err(err) = added {
            let active = active_name.filter(|active| names[at..].contains(active));
            if let Some(active) = &active {
                take_stored_sample(session, active, true)?;
                saved_sample = session.e_sample().map(ToOwned::to_owned);
            }
            if let Some(active) = active
                && let Some(slot) = session.stored_estimates_mut().get_mut(&active)
            {
                if !is_active {
                    crate::estimation::outreg::reverse_e_scalar_list(&mut slot.e_returns);
                }
                saved_e
                    .scalar_order
                    .clone_from(&slot.e_returns.scalar_order);
            }
            outcome = Err(err);
            break;
        }
        if is_active {
            saved_e = session.e_returns().clone();
            saved_est = session.active_estimation().cloned();
            saved_sample = session.e_sample().map(ToOwned::to_owned);
        }
    }
    *session.e_returns_mut() = saved_e;
    session.set_active_estimation(saved_est);
    let _ = session.set_e_sample(saved_sample);
    if let Some(mut tc) = generation_constraints {
        tc.generation = session.estimation_generation();
        session.set_test_constraints(Some(tc));
    }
    outcome
}

/// Make `_est_<name>` the sample of the active results and of the stored ones. Black-box: for the
/// results that were active already it becomes the last variable of the dataset.
fn take_stored_sample(
    session: &mut StataSession,
    name: &str,
    was_active: bool,
) -> Result<(), SessionError> {
    let slot = session.stored_estimates().get(name);
    let sample = slot.and_then(|slot| stored_slot_sample_mask(session, slot));
    if let Some(sample) = &sample {
        let _ = session.set_stored_estimate_sample(name, sample.clone());
    }
    let _ = session.set_e_sample(sample);
    if was_active {
        crate::estimation::outreg::move_stored_sample_last(session, name)?;
    }
    Ok(())
}

fn stored_slot_sample_mask(session: &StataSession, slot: &StoredEstimateSlot) -> Option<Vec<bool>> {
    let n_obs = session.dataset().n_obs();
    let var_name = slot.effective_sample_var();
    let var = session.dataset().variable(&var_name)?;
    if !var.storage_type().is_numeric() {
        return None;
    }
    let mut mask = Vec::with_capacity(n_obs);
    for row in 0..n_obs {
        mask.push(matches!(var.data().get_num(row), Some(StataNum::Finite(v)) if v != 0.0));
    }
    Some(mask)
}

fn exec_estadd_active(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let is_stored = crate::estimation::outreg::reverse_stored_scalar_list(session);
    let (main, opts_raw) = split_options(rest);
    let parsed_opts = parse_options(opts_raw)?;
    let trimmed = main.trim_start();
    let (sub, tail) = match trimmed.find(char::is_whitespace) {
        Some(idx) => (&trimmed[..idx], trimmed[idx..].trim_start()),
        None => (trimmed, ""),
    };
    let sub_lower = sub.to_ascii_lowercase();
    let is_direct_return_add = matches!(
        sub_lower.as_str(),
        "sca"
            | "scal"
            | "scala"
            | "scalar"
            | "loc"
            | "loca"
            | "local"
            | "mat"
            | "matr"
            | "matri"
            | "matrix"
    );
    let has_active = session.active_estimation().is_some()
        || !session.e_returns().matrices.is_empty()
        || !session.e_returns().scalars.is_empty()
        || !session.e_returns().macros.is_empty();
    // Black-box SSC `estadd`: `estadd matrix|scalar|local` succeeds even when no prior `e()`
    // estimation is active (creating/populating `e()` directly).
    if !has_active && !is_direct_return_add {
        return Err(SessionError::runtime(301, "last estimates not found"));
    }
    if is_direct_return_add {
        let mut replace = false;
        for opt in &parsed_opts {
            match opt.name.to_ascii_lowercase().as_str() {
                "replace" => replace = true,
                "quietly" | "q" => {}
                _ => {
                    return Err(SessionError::not_implemented(format!(
                        "option {} on estadd",
                        opt.name
                    )));
                }
            }
        }
        match sub_lower.as_str() {
            "sca" | "scal" | "scala" | "scalar" => {
                let (name, expr) = split_name_assignment(tail)?;
                ensure_new(session, &name, replace)?;
                let value = match expr {
                    Some(expr) => eval_scalar_expr(session, &expr)?,
                    None => match session.scalar(&name) {
                        Some(s) if s.is_numeric() => s.clone(),
                        _ => {
                            return Err(SessionError::runtime(
                                111,
                                format!("scalar {name} not found"),
                            ));
                        }
                    },
                };
                // Black-box: a replaced scalar is posted anew.
                session.e_returns_mut().scalars.remove(&name);
                add_e_scalar(session, &name, value);
            }
            "loc" | "loca" | "local" => {
                let (name, value) = match tail.find(|c: char| c.is_whitespace() || c == '=') {
                    Some(idx) => (&tail[..idx], tail[idx..].trim_start()),
                    None => (tail, ""),
                };
                validate_name(name)?;
                ensure_new(session, name, replace)?;
                // Black-box Stata 19.5 (estout `estadd local`): `name = exp` stores the evaluated
                // expression like `local name = exp` (`= "0.245"` -> `0.245`, `= 1050` -> `1050`).
                let text = match value.strip_prefix('=') {
                    Some(expr) => crate::runtime::expr::eval_scalar_expr(session, expr.trim())?
                        .to_macro_string(),
                    None => strip_outer_quotes(value),
                };
                session.e_returns_mut().set_macro(name, text.clone());
                if let Some(mut est) = session.active_estimation().cloned() {
                    est.macros.insert(name.to_string(), text);
                    replace_active_keep_identity(session, est);
                }
            }
            "mat" | "matr" | "matri" | "matrix" => {
                let (name, expr) = split_name_assignment(tail)?;
                ensure_new(session, &name, replace)?;
                let source = expr.unwrap_or_else(|| name.clone());
                let matrix = crate::estimation::postest::eval_matrix_expr(session, &source)?;
                session
                    .e_returns_mut()
                    .set_matrix(name.clone(), matrix.clone());
                if let Some(mut est) = session.active_estimation().cloned() {
                    est.extra_matrices.insert(name, matrix);
                    replace_active_keep_identity(session, est);
                }
            }
            _ => unreachable!(),
        }
        if is_stored {
            refresh_stored_copy(session);
        }
        return Ok(());
    }

    match sub_lower.as_str() {
        s if s.len() >= 5 && "ysummarize".starts_with(s) => {
            exec_estadd_ysumm(session, &parsed_opts)?;
        }
        s if s.len() >= 4 && "summarize".starts_with(s) => {
            exec_estadd_summ(session, &parsed_opts, None)?;
        }
        "mean" | "sd" => {
            exec_estadd_summ(session, &parsed_opts, Some(sub_lower.as_str()))?;
        }
        other => {
            return Err(SessionError::not_implemented(format!("estadd {other}")));
        }
    }
    if is_stored {
        refresh_stored_copy(session);
    }
    Ok(())
}

struct EstaddSampleWeights {
    mask: Vec<bool>,
    weights: Vec<f64>,
    kind: Option<WeightKind>,
}

struct EstaddSummOpts {
    prefix: String,
    replace: bool,
    stats: Vec<(&'static str, &'static str)>,
}

/// Evaluate active `e(sample)` mask and active `e(wtype)`/`e(wexp)` weights for `estadd`.
fn estadd_sample_and_weights(session: &StataSession) -> Result<EstaddSampleWeights, SessionError> {
    let n_obs = session.dataset().n_obs();
    let Some(raw_mask) = session.e_sample() else {
        return Err(SessionError::runtime(
            498,
            "e(sample) information not available",
        ));
    };
    let mut mask = raw_mask.to_owned();
    if mask.len() != n_obs {
        mask.resize(n_obs, false);
    }
    let wtype_raw = session
        .e_returns()
        .get_macro("wtype")
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let wexp_raw = session
        .e_returns()
        .get_macro("wexp")
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let kind = wtype_raw.and_then(|wt| match wt.to_ascii_lowercase().as_str() {
        "fweight" | "fw" => Some(WeightKind::Frequency),
        "aweight" | "aw" => Some(WeightKind::Analytic),
        "pweight" | "pw" => Some(WeightKind::Probability),
        "iweight" | "iw" => Some(WeightKind::Importance),
        _ => None,
    });
    let mut weights = vec![1.0; n_obs];
    if let (Some(_), Some(wexp)) = (kind, wexp_raw) {
        let expr_str = wexp.strip_prefix('=').unwrap_or(wexp).trim();
        let ast = crate::runtime::expr::parse_expr(expr_str)?;
        for row in 0..n_obs {
            if !mask[row] {
                continue;
            }
            match crate::runtime::expr::eval_expr(&ast, session, Some(row))?.as_num()? {
                StataNum::Finite(w) if w > 0.0 => weights[row] = w,
                _ => mask[row] = false,
            }
        }
    }
    Ok(EstaddSampleWeights {
        mask,
        weights,
        kind,
    })
}

fn parse_estadd_summ_opts(
    parsed_opts: &[crate::commands::ParsedOption],
    default_prefix: &str,
    forced_stat: Option<&str>,
) -> Result<EstaddSummOpts, SessionError> {
    let mut replace = false;
    let mut prefix = default_prefix.to_string();
    let mut explicit_stats: Vec<(&'static str, &'static str)> = Vec::new();
    let mut push_stat = |out_name: &'static str, calc_name: &'static str| {
        if !explicit_stats.iter().any(|(n, _)| *n == out_name) {
            explicit_stats.push((out_name, calc_name));
        }
    };
    if let Some(s) = forced_stat {
        match s {
            "mean" => push_stat("mean", "mean"),
            "sd" => push_stat("sd", "sd"),
            _ => {}
        }
    }
    for opt in parsed_opts {
        let lower = opt.name.to_ascii_lowercase();
        match lower.as_str() {
            "replace" => replace = true,
            "quietly" | "q" | "stats" | "nostats" => {}
            "meanonly" => {
                return Err(SessionError::syntax("option meanonly not allowed"));
            }
            "prefix" | "p" | "pr" | "pre" | "pref" | "prefi" => {
                prefix = opt
                    .arg
                    .as_deref()
                    .map(strip_outer_quotes)
                    .unwrap_or_default();
            }
            "mean" => push_stat("mean", "mean"),
            "sd" => push_stat("sd", "sd"),
            "min" => push_stat("min", "min"),
            "max" => push_stat("max", "max"),
            "sum" => push_stat("sum", "sum"),
            // Black-box Stata 19.5 (`estadd ysumm, median` / `estadd summ, median`): stores
            // `e(yp50)` / `e(p50)`, NOT `e(ymedian)` / `e(median)`.
            "median" => push_stat("p50", "p50"),
            "var" | "variance" => push_stat("Var", "variance"),
            "semean" => push_stat("semean", "semean"),
            "cv" => push_stat("cv", "cv"),
            "skewness" => push_stat("skewness", "skewness"),
            "kurtosis" => push_stat("kurtosis", "kurtosis"),
            "iqr" => push_stat("iqr", "iqr"),
            "range" => push_stat("range", "range"),
            "p1" => push_stat("p1", "p1"),
            "p5" => push_stat("p5", "p5"),
            "p10" => push_stat("p10", "p10"),
            "p25" => push_stat("p25", "p25"),
            "p50" => push_stat("p50", "p50"),
            "p75" => push_stat("p75", "p75"),
            "p90" => push_stat("p90", "p90"),
            "p95" => push_stat("p95", "p95"),
            "p99" => push_stat("p99", "p99"),
            _ => {
                return Err(SessionError::option_not_allowed(&opt.name));
            }
        }
    }
    let stats = if !explicit_stats.is_empty() {
        explicit_stats
    } else {
        vec![
            ("mean", "mean"),
            ("sd", "sd"),
            ("min", "min"),
            ("max", "max"),
        ]
    };
    Ok(EstaddSummOpts {
        prefix,
        replace,
        stats,
    })
}

/// Evaluate a variable name or time-series expression (e.g. `y`, `D.y`, `L2.x`) over `mask`.
fn eval_estadd_numeric_expr_pairs(
    session: &StataSession,
    expr_str: &str,
    mask: &[bool],
    weights: &[f64],
) -> Result<Vec<(f64, f64)>, SessionError> {
    let n_obs = session.dataset().n_obs();
    if let Some(var) = session.dataset().variable(expr_str) {
        if !var.storage_type().is_numeric() {
            return Err(SessionError::type_mismatch(format!(
                "variable {expr_str} is string; numeric variable required"
            )));
        }
        let mut pairs = Vec::new();
        for row in 0..n_obs {
            if mask[row]
                && let Some(StataNum::Finite(v)) = var.data().get_num(row)
            {
                pairs.push((v, weights[row]));
            }
        }
        return Ok(pairs);
    }
    let ast = crate::runtime::expr::parse_expr(expr_str)
        .map_err(|_| SessionError::runtime(111, format!("variable {expr_str} not found")))?;
    let mut pairs = Vec::new();
    for row in 0..n_obs {
        if !mask[row] {
            continue;
        }
        let val = crate::runtime::expr::eval_expr(&ast, session, Some(row))?;
        if let StataNum::Finite(v) = val.as_num()? {
            pairs.push((v, weights[row]));
        }
    }
    Ok(pairs)
}

fn exec_estadd_ysumm(
    session: &mut StataSession,
    parsed_opts: &[crate::commands::ParsedOption],
) -> Result<(), SessionError> {
    let EstaddSummOpts {
        prefix,
        replace,
        stats,
    } = parse_estadd_summ_opts(parsed_opts, "y", None)?;
    let depvar = session
        .e_returns()
        .get_macro("depvar")
        .and_then(|s| s.split_whitespace().next())
        .map(str::to_string)
        .ok_or_else(|| SessionError::runtime(111, "e(depvar) not found"))?;
    let EstaddSampleWeights {
        mask,
        weights,
        kind,
    } = estadd_sample_and_weights(session)?;
    let pairs = eval_estadd_numeric_expr_pairs(session, &depvar, &mask, &weights)?;
    for &(out_name, _) in &stats {
        ensure_new(session, &format!("{prefix}{out_name}"), replace)?;
    }
    let names: Vec<&str> = stats.iter().map(|stat| stat.1).collect();
    let values = tabstat_stats(&names, &pairs, kind);
    for (&(out_name, _), value) in stats.iter().zip(values) {
        let full_name = format!("{prefix}{out_name}");
        let val = match value {
            Some(v) if v.is_finite() => StataScalar::from_f64(v),
            _ => StataScalar::Missing(StataMissing::Dot),
        };
        add_e_scalar(session, &full_name, val);
    }
    Ok(())
}

fn is_ts_op_token(token: &str) -> bool {
    let lower = token.to_ascii_lowercase();
    let Some(first) = lower.chars().next() else {
        return false;
    };
    if !matches!(first, 'l' | 'f' | 'd' | 's') {
        return false;
    }
    let rest = &lower[1..];
    rest.is_empty() || rest.chars().all(|c| c.is_ascii_digit())
}

/// Evaluate one column of `e(b)` over `mask` for `estadd summ` / `estadd mean`:
/// - `_cons` or `#` interactions -> `None` (becomes `.z`);
/// - omitted/base terms (`o.x`, `0b.g`, `1b.g`, `oL.x`, `o.L.x`) -> constant `0.0` over `mask`;
/// - single factor indicator (`1.g`) -> `1.0` where `g == 1`, `0.0` otherwise;
/// - time-series operators (`L.x`, `D.x`, `L2.D.x`, ...) -> evaluated via expression engine;
/// - plain or `c.` variable -> numeric values over `mask`.
fn eval_estadd_term_pairs(
    session: &StataSession,
    col_name: &str,
    mask: &[bool],
    weights: &[f64],
) -> Option<Vec<(f64, f64)>> {
    if col_name == "_cons" || col_name.contains('#') {
        return None;
    }
    let n_obs = session.dataset().n_obs();
    if let Some((prefix_all, var_name)) = col_name.rsplit_once('.') {
        let ops: Vec<&str> = prefix_all.split('.').collect();
        let is_omitted = ops.iter().any(|op| {
            let pl = op.to_ascii_lowercase();
            pl == "o"
                || pl.ends_with('o')
                || pl.ends_with('b')
                || pl.contains("bo")
                || pl.contains("ob")
                || (pl.starts_with('o') && is_ts_op_token(&pl[1..]))
        });
        if is_omitted {
            let var = session.dataset().variable(var_name)?;
            if !var.storage_type().is_numeric() {
                return None;
            }
            let mut pairs = Vec::new();
            for row in 0..n_obs {
                if mask[row] && matches!(var.data().get_num(row), Some(StataNum::Finite(_))) {
                    pairs.push((0.0, weights[row]));
                }
            }
            return Some(pairs);
        }
        if ops.len() == 1 && ops[0].eq_ignore_ascii_case("c") {
            return eval_estadd_numeric_expr_pairs(session, var_name, mask, weights).ok();
        }
        if ops.len() == 1 {
            let pl = ops[0].to_ascii_lowercase();
            let digits = pl.trim_end_matches("bn");
            if let Ok(level) = digits.parse::<f64>() {
                let var = session.dataset().variable(var_name)?;
                if !var.storage_type().is_numeric() {
                    return None;
                }
                let mut pairs = Vec::new();
                for row in 0..n_obs {
                    if mask[row]
                        && let Some(StataNum::Finite(v)) = var.data().get_num(row)
                    {
                        let ind = if (v - level).abs() == 0.0 { 1.0 } else { 0.0 };
                        pairs.push((ind, weights[row]));
                    }
                }
                return Some(pairs);
            }
        }
        if ops.iter().all(|op| is_ts_op_token(op)) {
            return eval_estadd_numeric_expr_pairs(session, col_name, mask, weights).ok();
        }
        return None;
    }
    eval_estadd_numeric_expr_pairs(session, col_name, mask, weights).ok()
}

fn exec_estadd_summ(
    session: &mut StataSession,
    parsed_opts: &[crate::commands::ParsedOption],
    forced_stat: Option<&str>,
) -> Result<(), SessionError> {
    let EstaddSummOpts {
        prefix,
        replace,
        stats,
    } = parse_estadd_summ_opts(parsed_opts, "", forced_stat)?;
    let b = session
        .e_returns()
        .get_matrix("b")
        .cloned()
        .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
    let EstaddSampleWeights {
        mask,
        weights,
        kind,
    } = estadd_sample_and_weights(session)?;
    let per_col_pairs: Vec<Option<Vec<(f64, f64)>>> = b
        .col_stripes
        .iter()
        .map(|(_, col)| eval_estadd_term_pairs(session, col, &mask, &weights))
        .collect();
    for &(out_name, _) in &stats {
        ensure_new(session, &format!("{prefix}{out_name}"), replace)?;
    }
    let y1_name: Option<&str> = if stats.iter().any(|&(n, _)| n == "sd") {
        Some("sd")
    } else {
        stats.last().map(|&(n, _)| n)
    };
    let non_y1_names: Vec<&str> = stats
        .iter()
        .rev()
        .map(|&(n, _)| n)
        .filter(|&n| stats.len() > 1 && Some(n) != y1_name)
        .collect();
    let names: Vec<&str> = stats.iter().map(|stat| stat.1).collect();
    let per_col: Vec<Option<Vec<Option<f64>>>> = per_col_pairs
        .into_iter()
        .map(|pairs| pairs.map(|pairs| tabstat_stats(&names, &pairs, kind)))
        .collect();
    for (at, &(out_name, _)) in stats.iter().enumerate() {
        let full_name = format!("{prefix}{out_name}");
        let values: Vec<MatrixCell> = per_col
            .iter()
            .map(|values| match values {
                None => MatrixCell::Missing(StataMissing::Z),
                Some(values) => match values[at] {
                    Some(v) if v.is_finite() => MatrixCell::Finite(v),
                    _ => MatrixCell::Missing(StataMissing::Dot),
                },
            })
            .collect();
        let row_stripe = if stats.len() == 1 || Some(out_name) == y1_name {
            "y1".to_string()
        } else {
            let pos = non_y1_names
                .iter()
                .position(|&n| n == out_name)
                .unwrap_or(0);
            format!("r{}", pos + 1)
        };
        let matrix = StataMatrix {
            rows: 1,
            cols: b.col_stripes.len(),
            row_stripes: vec![(String::new(), row_stripe)],
            col_stripes: b.col_stripes.clone(),
            values,
            notes: Default::default(),
        };
        session
            .e_returns_mut()
            .set_matrix(full_name.clone(), matrix.clone());
        if let Some(mut est) = session.active_estimation().cloned() {
            est.extra_matrices.insert(full_name, matrix);
            replace_active_keep_identity(session, est);
        }
    }
    Ok(())
}

fn validate_name(name: &str) -> Result<(), SessionError> {
    if !crate::commands::is_valid_stata_name_syntax(name) {
        return Err(SessionError::syntax(format!("{name} invalid name")));
    }
    Ok(())
}

fn split_name_assignment(tail: &str) -> Result<(String, Option<String>), SessionError> {
    if let Some(eq) = tail.find('=') {
        let name = tail[..eq].trim().to_string();
        validate_name(&name)?;
        Ok((name, Some(tail[eq + 1..].trim().to_string())))
    } else {
        let mut words = tail.split_whitespace();
        let name = words
            .next()
            .ok_or_else(|| SessionError::syntax("estadd: name required"))?
            .to_string();
        validate_name(&name)?;
        let rest: Vec<&str> = words.collect();
        Ok((name, (!rest.is_empty()).then(|| rest.join(" "))))
    }
}

fn strip_outer_quotes(value: &str) -> String {
    let v = value.trim();
    if let Some(inner) = v.strip_prefix("`\"").and_then(|s| s.strip_suffix("\"'")) {
        return inner.to_string();
    }
    if v.len() >= 2 && v.starts_with('"') && v.ends_with('"') {
        return v[1..v.len() - 1].to_string();
    }
    v.to_string()
}

fn ensure_new(session: &StataSession, name: &str, replace: bool) -> Result<(), SessionError> {
    if replace {
        return Ok(());
    }
    let e = session.e_returns();
    if e.scalars.contains_key(name) || e.macros.contains_key(name) || e.matrices.contains_key(name)
    {
        return Err(SessionError::runtime(
            110,
            format!("e({name}) already defined"),
        ));
    }
    Ok(())
}

fn eval_scalar_expr(session: &StataSession, expr: &str) -> Result<StataScalar, SessionError> {
    let ast = crate::runtime::expr::parse_expr(expr)?;
    let value = crate::runtime::expr::eval_expr(&ast, session, None)?;
    let num = value.as_num()?;
    Ok(match num {
        crate::dataset::StataNum::Finite(v) => StataScalar::from_f64(v),
        crate::dataset::StataNum::Missing(tag) => StataScalar::Missing(tag),
    })
}

fn add_e_scalar(session: &mut StataSession, name: &str, value: StataScalar) {
    session.e_returns_mut().set_scalar(name, value.clone());
    // A same-named macro/matrix is replaced by the scalar.
    session.e_returns_mut().macros.remove(name);
    if let Some(mut est) = session.active_estimation().cloned() {
        est.scalars.insert(name.to_string(), value);
        est.macros.remove(name);
        replace_active_keep_identity(session, est);
    }
}

/// Replace the active `EstimationResult` without starting a new estimation identity semantics
/// visible to users (`test ..., accumulate` constraints survive, as in Stata).
fn replace_active_keep_identity(
    session: &mut StataSession,
    est: crate::estimation::EstimationResult,
) {
    let generation = session.estimation_generation();
    let preserved = session
        .test_constraints()
        .filter(|tc| tc.generation == generation)
        .cloned();
    session.set_active_estimation(Some(est));
    if let Some(mut tc) = preserved {
        tc.generation = session.estimation_generation();
        session.set_test_constraints(Some(tc));
    }
}

/// When the active results are a stored set, mirror `estadd` changes into the stored copy.
fn refresh_stored_copy(session: &mut StataSession) {
    let Some(name) = session
        .e_returns()
        .get_macro("_estimates_name")
        .map(str::to_string)
    else {
        return;
    };
    let Some((existing_title, existing_sample_var)) =
        session.stored_estimates().get(&name).map(|slot| {
            (
                slot.e_returns
                    .get_macro("_estimates_title")
                    .map(str::to_string),
                slot.sample_var.clone(),
            )
        })
    else {
        return;
    };
    let mut e_returns = session.e_returns().clone();
    let mut estimation = session.active_estimation().cloned();
    // Black-box Stata 19.5: stored model titles (`estimates store ..., title(...)` /
    // `eststo ..., title(...)`) live on the stored slot rather than active `e()`, so
    // `estadd` on active results must preserve the stored slot's `_estimates_title`.
    if e_returns.get_macro("_estimates_title").is_none()
        && let Some(title) = existing_title
    {
        e_returns.set_macro("_estimates_title", title.clone());
        if let Some(est) = estimation.as_mut() {
            est.macros.insert("_estimates_title".to_string(), title);
        }
    }
    e_returns.is_from_file = false;
    let slot = StoredEstimateSlot {
        name: name.clone(),
        e_returns,
        estimation,
        sample_var: existing_sample_var,
    };
    session.stored_estimates_mut().insert(name, slot);
}
