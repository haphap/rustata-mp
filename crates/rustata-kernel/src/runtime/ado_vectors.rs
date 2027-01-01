//! `_mkvec`: the vector of starting values behind the option `from()` of maximum likelihood
//! commands.

use super::ado_support::bound;
use super::expr_ext::stata_number;
use crate::commands::varabbrev_enabled;
use crate::dataset::StataNum;
use crate::estimation::postest::{canon_coef_name, exec_matrix};
use crate::session::{MatrixCell, SessionError, StataMatrix, StataSession};

/// A value with the `(equation, name)` it is for.
type Entry = ((String, String), MatrixCell);
/// The equation of a parameter, and the parts of its name between `#`, in a fixed order: each
/// without marks, whether it is marked as omitted (`o`) or as base (`b`), and whether its level is
/// a base anywhere in the list.
type Parameter = (String, Vec<(String, [bool; 3])>);

/// `_mkvec name [, from(spec [, copy skip]) update colnames(names) first error(text)]`, where `spec`
/// lists matrices and `name=#`, or numbers with `copy`. The rules are those of black-box Stata 19.5.
pub(super) fn exec_mkvec(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    if rest.trim_start().starts_with(',') {
        return Err(SessionError::syntax("a name is required"));
    }
    let spec = "name(name=target) [, from(string) UPDATE COLnames(string) first error(string)]";
    let line = super::ado_loader::bind_command_line(session, spec, rest)?;
    let target = bound(&line, "target").to_string();
    let (from, names) = (bound(&line, "from"), bound(&line, "colnames").trim());
    let is_update = !bound(&line, "update").is_empty();
    if is_update && !names.is_empty() || !is_update && names.is_empty() && from.trim().is_empty() {
        return Err(SessionError::syntax(
            "one of update and colnames() required",
        ));
    }
    let start = match (is_update, names.is_empty()) {
        (true, _) => Some(matrix_named(session, &target)?),
        (false, true) => None,
        (false, false) => Some(zeros(session, names)?),
    };
    session.s_returns_mut().clear();
    if start.as_ref().is_some_and(|vector| vector.rows != 1) {
        return Err(SessionError::runtime(503, "a row vector is required"));
    }
    let (values, options) = crate::commands::split_options(from);
    let values = values.trim().trim_matches('"').to_string();
    if values.is_empty() && !options.trim().is_empty() {
        return Err(SessionError::runtime(101, "from() without values"));
    }
    let filled = fill(session, start, &values, options);
    if filled.is_err() {
        session.s_returns_mut().set_macro("from", values);
        let text = bound(&line, "error");
        if !text.is_empty() {
            session.write_output_line(text);
        }
    }
    let (vector, k_fill) = filled?;
    let s = session.s_returns_mut();
    s.set_macro("k", vector.cols.to_string());
    s.set_macro("k_fill", k_fill.to_string());
    session.set_matrix(target, vector);
    Ok(())
}

fn matrix_named(session: &StataSession, name: &str) -> Result<StataMatrix, SessionError> {
    let within = |space: &str| name.strip_prefix(space)?.strip_suffix(')');
    let found = match (within("e("), within("r(")) {
        (Some(name), _) => session.e_returns().get_matrix(name),
        (_, Some(name)) => session.r_returns().get_matrix(name),
        _ => session.matrix(name),
    };
    let found = found.cloned();
    found.ok_or_else(|| SessionError::runtime(111, format!("matrix {name} not found")))
}

fn row_vector(stripes: Vec<(String, String)>, values: Vec<MatrixCell>) -> StataMatrix {
    let row = vec![(String::new(), "r1".to_string())];
    StataMatrix::new(1, values.len(), row, stripes, values)
}

/// A vector of zeros whose columns are named as `matrix colnames` names them.
fn zeros(session: &mut StataSession, names: &str) -> Result<StataMatrix, SessionError> {
    const NAME: &str = "__mkvec";
    let own = session.matrix(NAME).cloned();
    let k = names.split_whitespace().count();
    let stripes = vec![(String::new(), "c1".to_string()); k];
    session.set_matrix(NAME, row_vector(stripes, vec![MatrixCell::Finite(0.0); k]));
    let named = exec_matrix(session, &format!("colnames {NAME} = {names}"));
    let vector = matrix_named(session, NAME);
    exec_matrix(session, &format!("drop {NAME}"))?;
    own.into_iter()
        .for_each(|own| session.set_matrix(NAME, own));
    named.and(vector)
}

/// `start` with the values put in, and their number. Without `start`, the values are the vector.
fn fill(
    session: &mut StataSession,
    start: Option<StataMatrix>,
    values: &str,
    options: &str,
) -> Result<(StataMatrix, usize), SessionError> {
    let (mut copy, mut skip) = (false, false);
    for option in options.split_whitespace() {
        match option {
            "copy" => copy = true,
            "skip" => skip = true,
            other => return Err(SessionError::option_not_allowed(other)),
        }
        session.s_returns_mut().set_macro(option, option);
    }
    let entries = entries(session, values, copy)?;
    let Some(mut vector) = start else {
        let k = entries.len();
        let (stripes, cells) = entries.into_iter().unzip();
        return Ok((row_vector(stripes, cells), k));
    };
    if copy {
        if entries.len() != vector.values.len() {
            let message = "initial vector: copy option requires as many values as parameters";
            return Err(SessionError::runtime(503, message));
        }
        let k = entries.len();
        vector.values = entries.into_iter().map(|(_, value)| value).collect();
        return Ok((vector, k));
    }
    let (columns, _) = parameters(vector.col_stripes.iter());
    let (names, has_two_bases) = parameters(entries.iter().map(|(stripe, _)| stripe));
    if has_two_bases {
        return Err(SessionError::syntax("initial vector: more than one base"));
    }
    let abbreviates = varabbrev_enabled() && session.version_num() >= 16.0;
    let mut filled = vec![false; columns.len()];
    for ((stripe, value), wanted) in entries.into_iter().zip(names) {
        match find_column(&columns, &wanted, abbreviates) {
            None if skip => {}
            None => {
                let ((eq, name), colon) = (&stripe, if stripe.0.is_empty() { "" } else { ":" });
                let message = format!("initial vector: extra parameter {eq}{colon}{name} found");
                return Err(SessionError::runtime(111, message));
            }
            // A second value of an omitted parameter is ignored.
            Some(at) if filled[at] && is_omitted(&wanted) => {}
            Some(at) if filled[at] => {
                let message = format!("initial vector: {} is given twice", stripe.1);
                return Err(SessionError::runtime(507, message));
            }
            Some(at) => (filled[at], vector.values[at]) = (true, value),
        }
    }
    let k_fill = filled.iter().filter(|&&is_filled| is_filled).count();
    Ok((vector, k_fill))
}

/// The parameters of a list of names, and whether a variable has two bases in it. A base mark
/// counts for the same level in the whole list.
fn parameters<'a>(stripes: impl Iterator<Item = &'a (String, String)>) -> (Vec<Parameter>, bool) {
    let mut found: Vec<Parameter> = Vec::new();
    let mut bases: Vec<String> = Vec::new();
    let mut has_two_bases = false;
    for (eq, name) in stripes {
        let mut parts: Vec<_> = (name.split('#').map(str::to_lowercase))
            .zip(canonical_parts(name))
            .map(|(part, canon)| {
                let mark = part.rsplit_once('.').map_or("", |(mark, _)| mark);
                let is_base = mark.contains('b') && !mark.contains("bn");
                (canon, [mark.contains('o'), is_base, is_base])
            })
            .collect();
        for (canon, [is_omitted, is_base, _]) in &parts {
            if *is_base {
                let variable = |name: &str| name.trim_start_matches(char::is_numeric).to_string();
                let is_other = |base: &String| base != canon && variable(base) == variable(canon);
                has_two_bases |= *is_omitted || bases.iter().any(is_other);
                bases.push(canon.clone());
            }
        }
        parts.sort_by_key(|(canon, _)| (canon.starts_with("c."), canon.clone()));
        found.push((if eq == "_" { String::new() } else { eq.clone() }, parts));
    }
    for (canon, [.., is_base]) in found.iter_mut().flat_map(|(_, parts)| parts) {
        *is_base = bases.contains(canon);
    }
    (found, has_two_bases)
}

/// The parts of a name between `#` as [`canon_coef_name`] writes them, in the order of `name`.
fn canonical_parts(name: &str) -> Vec<String> {
    let parts: Vec<&str> = name.split('#').collect();
    if parts.len() == 1 {
        return vec![canon_coef_name(name)];
    }
    let twice = |part: &&str| canon_coef_name(&format!("{part}#{part}"));
    let one = |part: &&str| {
        twice(part)
            .split('#')
            .next()
            .unwrap_or_default()
            .to_string()
    };
    parts.iter().map(one).collect()
}

fn is_omitted((_, parts): &Parameter) -> bool {
    parts.iter().all(|(_, marks)| marks[0] || marks[2])
}

/// The column of a parameter. One with a base or omitted level looks for a column with such marks,
/// and only if all its parts are marked for another one after that. Without an equation the first
/// column of that name counts, and `/name` can be the constant of the equation `name`. If it
/// `abbreviates`, a short name or equation counts where only one column fits.
fn find_column(columns: &[Parameter], wanted: &Parameter, abbreviates: bool) -> Option<usize> {
    let (eq, parts) = wanted;
    let has_base = parts.iter().any(|(_, marks)| marks[2]);
    // A short interaction with only marked parts, and `o.` alone, go by the marks as written.
    let as_written = |is_short| is_omitted(wanted) && (!has_base || is_short && parts.len() > 1);
    let find = |eq: &str, parts: &[(String, [bool; 3])], by_mark: bool, is_short: bool| {
        let base = if as_written(is_short) { 1 } else { 2 };
        let is_short_for = |short: &str, full: &str| {
            let part = |part| str::rsplit_once(part, '.').unwrap_or(("", part));
            let ((op, name), (own_op, own)) = (part(short), part(full));
            op == own_op && !name.is_empty() && own.starts_with(name)
        };
        let fits = |(own_eq, own): &Parameter| {
            (eq.is_empty() || own_eq == eq || is_short && eq != "/" && own_eq.starts_with(eq))
                && own.len() == parts.len()
                && parts
                    .iter()
                    .zip(own)
                    .all(|((name, marks), (own, own_marks))| {
                        (own == name || is_short && is_short_for(name, own))
                            && (!by_mark
                                || own_marks[base]
                                || !marks[2] && (own_marks[0] || !marks[0]))
                    })
        };
        let mut fits = (0..columns.len()).filter(|&at| fits(&columns[at]));
        let first = fits.next();
        first.filter(|_| !is_short || fits.next().is_none())
    };
    let ways: &[_] = match (is_omitted(wanted), has_base) {
        (true, _) => &[(true, false), (true, true), (false, false), (false, true)],
        (false, true) => &[(true, false), (true, true)],
        (false, false) => &[(false, false), (false, true)],
    };
    let constant = [("_cons".to_string(), [false; 3])];
    let mut ways = ways.iter().filter(|way| !way.1 || abbreviates);
    ways.find_map(|&(by_mark, is_short)| {
        let as_constant = || find(&parts[0].0, &constant, by_mark, is_short);
        find(eq, parts, by_mark, is_short).or_else(|| as_constant().filter(|_| eq == "/"))
    })
}

/// The values that `from()` lists.
fn entries(session: &StataSession, values: &str, copy: bool) -> Result<Vec<Entry>, SessionError> {
    let number = |text: &str| match stata_number(text.as_bytes()) {
        Some(StataNum::Finite(x)) => Some(MatrixCell::Finite(x)),
        _ => None,
    };
    let spaced = values.replace('=', " = ");
    let words: Vec<&str> = spaced.split_whitespace().collect();
    let mut entries = Vec::new();
    let mut at = 0;
    while let Some(&word) = words.get(at) {
        at += 1;
        if words.get(at) == Some(&"=") {
            if copy {
                return Err(SessionError::syntax("copy takes values without names"));
            }
            let text = words.get(at + 1).copied().unwrap_or_default();
            let value = number(text).ok_or_else(|| {
                SessionError::runtime(7, format!("'{text}' found where number expected"))
            })?;
            let stripe = match (word.split_once(':'), word.strip_prefix('/')) {
                (Some((eq, "")), _) if eq.len() > 1 && eq.starts_with('/') => {
                    (eq.to_string(), "c1".to_string())
                }
                // What follows a second colon does not count.
                (Some((eq, name)), _) => {
                    let first = name.split(':').next().filter(|name| !name.is_empty());
                    (eq.to_string(), first.unwrap_or(name).to_string())
                }
                (None, Some(name)) => ("/".to_string(), name.to_string()),
                (None, None) => (String::new(), word.to_string()),
            };
            let (eq, name) = &stripe;
            let rc = match (word.starts_with(':'), name.as_str()) {
                (true, _) => 101,
                (_, "") if word.is_empty() => 198,
                (_, "") if word == "/" => 111,
                (_, "") => 102,
                (_, name) if name.contains(':') => 101,
                (_, name) => {
                    let mut parts = name.split('#');
                    // Marks of factor variables need a level and a name in every part.
                    let is_half = |part: &str| {
                        part.is_empty() || part.starts_with('.') || part.ends_with('.')
                    };
                    let has_marks = name.contains('#') && name.contains('.');
                    let is_invalid = has_marks && parts.clone().any(is_half)
                        || parts.any(|part| part.starts_with("i."));
                    if is_invalid { 198 } else { 0 }
                }
            };
            if rc != 0 {
                return Err(SessionError::runtime(
                    rc,
                    format!("{eq}:{name} invalid name"),
                ));
            }
            entries.push((stripe, value));
            at += 2;
        } else if let Some(value) = number(word) {
            if !copy {
                let message = "initial vector: numbers without names require the copy option";
                return Err(SessionError::syntax(message));
            }
            entries.push(((String::new(), "c1".to_string()), value));
        } else if copy && matches!(word.as_bytes()[0], b'0'..=b'9' | b'.' | b'-' | b'+') {
            return Err(SessionError::syntax(format!("'{word}' is no number")));
        } else {
            let matrix = matrix_named(session, word)?;
            if matrix.rows > 1 && matrix.cols > 1 {
                let message = format!("initial vector: {word} is not a vector");
                return Err(SessionError::runtime(503, message));
            }
            let is_column = matrix.rows > 1;
            let stripes = [matrix.col_stripes, matrix.row_stripes];
            let stripes = stripes.into_iter().nth(usize::from(is_column));
            entries.extend(stripes.into_iter().flatten().zip(matrix.values));
        }
    }
    Ok(entries)
}
