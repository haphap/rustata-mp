//! `marginsplot`: the margins of the last `margins` (its `r()` results, or `e()` after
//! `margins, post`) with their confidence intervals.
//!
//! Every column of `r(b)` is one plotted margin; its stripe (`2._at#1.h`, equation = the
//! `dydx()` variable) names its dimensions: the `at()` point (whose values are read from
//! `r(at)`), the levels of the marginlist factors, and the derivative variable. Black-box
//! Stata 19.5: the x dimension is the first `at()` variable whose value varies across the
//! `at()` points, else the first marginlist factor; every other varying dimension becomes the
//! plot dimension (one connected series with its intervals per level). The intervals are the
//! `ll` / `ul` rows of `r(table)`. Without margins results `marginsplot` is `r(301)`.

use super::*;

/// One dimension value of a margin.
/// `(x, margin, (ci_lb, ci_ub))` of one plotted margin.
type PlotPoint = (f64, f64, Option<(f64, f64)>);

#[derive(Debug, Clone, PartialEq)]
struct DimValue {
    value: f64,
    label: String,
}

/// One margin (a column of `r(b)`).
#[derive(Debug, Clone)]
struct Margin {
    estimate: f64,
    low: Option<f64>,
    high: Option<f64>,
    se: Option<f64>,
    /// Dimension name -> value (`at` variables, factor variables, `_deriv`).
    dims: BTreeMap<String, DimValue>,
}

fn scalar_f64(s: &StataScalar) -> Option<f64> {
    match s {
        StataScalar::Float(v) if v.is_finite() => Some(*v),
        _ => None,
    }
}

fn cell(m: &StataMatrix, r: usize, c: usize) -> Option<f64> {
    match m.values.get(r * m.cols + c)? {
        MatrixCell::Finite(v) if v.is_finite() => Some(*v),
        _ => None,
    }
}

/// `(level, var)` of a factor-level stripe element `3bn.h` / `1.h` / `0b.h`.
fn factor_part(part: &str) -> Option<(f64, String)> {
    let (lvl, var) = part.split_once('.')?;
    let digits = lvl.trim_end_matches(|c: char| c.is_ascii_alphabetic());
    let level: f64 = digits.parse().ok()?;
    let suffix = &lvl[digits.len()..];
    if !matches!(suffix, "" | "b" | "bn" | "bno" | "o" | "ob" | "bo") || var.is_empty() {
        return None;
    }
    Some((level, var.to_string()))
}

/// The value label of `level` of `var`, else `var=level`.
fn level_label(session: &StataSession, var: &str, level: f64) -> String {
    let (raw, label) = atom_text(session, var, &KeyAtom::Num(StataNum::Finite(level)));
    label.unwrap_or_else(|| format!("{var}={raw}"))
}

/// The `at()` variables' value at each row of `r(at)`: `var -> [value per at point]`, those with a
/// list of values (`r(atstats#)` word `values`) first, and in the order of the text of `at()`. The
/// others tell several `at()` apart when they differ. Without any list the axis is `_at`.
fn at_values(
    session: &StataSession,
    at: &StataMatrix,
    atstats: &[Vec<String>],
    command: &str,
) -> Vec<(String, Vec<Option<f64>>)> {
    let mut out: Vec<(String, Vec<Option<f64>>)> = Vec::new();
    let mut listed: Vec<String> = Vec::new();
    for c in 0..at.cols {
        let name = &at.col_stripes[c].1;
        let is_values = |words: &Vec<String>| words.get(c).is_none_or(|w| w == "values");
        if atstats.is_empty() || atstats.iter().any(is_values) {
            listed.push(factor_part(name).map_or_else(|| name.clone(), |(_, var)| var));
        }
        match factor_part(name) {
            Some((level, var)) => {
                // Indicator columns: the at point's level is the one set to 1.
                let idx = match out.iter().position(|(v, _)| *v == var) {
                    Some(i) => i,
                    None => {
                        out.push((var.clone(), vec![None; at.rows]));
                        out.len() - 1
                    }
                };
                for r in 0..at.rows {
                    if cell(at, r, c) == Some(1.0) {
                        out[idx].1[r] = Some(level);
                    }
                }
            }
            None => {
                if session.dataset().variable(name).is_none() && name != "_cons" {
                    // Not a covariate (`c1` placeholder of an empty r(at)).
                    if !name.starts_with('c') || name[1..].parse::<usize>().is_err() {
                        out.push((name.clone(), (0..at.rows).map(|r| cell(at, r, c)).collect()));
                    }
                    continue;
                }
                out.push((name.clone(), (0..at.rows).map(|r| cell(at, r, c)).collect()));
            }
        }
    }
    let varies = |values: &[Option<f64>]| values.windows(2).any(|w| w[0] != w[1]);
    out.retain(|(name, values)| {
        !listed.is_empty() && (listed.contains(name) || varies(values.as_slice()))
    });
    // A variable may be called `at` too.
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    let list = command.match_indices("at").find_map(|(i, at)| {
        let list = command[i + at.len()..].trim_start().strip_prefix('(')?;
        (!command[..i].ends_with(is_word)).then_some(list)
    });
    let words = list.unwrap_or("").split(|c| !is_word(c));
    let words: Vec<&str> = words.collect();
    out.sort_by_key(|(name, _)| {
        let short = |w: &&str| !w.is_empty() && name.starts_with(w);
        let place = words.iter().position(|w| w == name);
        let place = place.or_else(|| words.iter().position(short));
        (!listed.contains(name), place.unwrap_or(words.len()))
    });
    out
}

/// `(contrast_lhs, var)` of a contrast/pairwise stripe element such as `r2vs1.g`, `2vs1.g`,
/// `ar3vs2.g`, `2vs1._at`, or non-`vs` contrast operators (`g1.g`, `h1.g`, `p1.g`, `q1.g`)
/// produced by `margins, contrast` / `margins, pwcompare`.
fn contrast_part(part: &str, is_contrast_cmd: bool) -> Option<(&str, &str)> {
    let (lhs, var) = part.split_once('.')?;
    if lhs.is_empty() || var.is_empty() {
        return None;
    }
    if lhs.contains("vs") || (is_contrast_cmd && !matches!(lhs, "c" | "co" | "o")) {
        Some((lhs, var))
    } else {
        None
    }
}

/// True if `store` holds results from `margins` (including `margins, contrast` / `margins r.`
/// where `cmd = "contrast", cmd2 = "margins"`, and `margins, pwcompare` where `cmd = "pwcompare",
/// cmd2 = "margins"`).
fn is_margins_store(store: &ReturnStore) -> bool {
    (store.get_macro("cmd") == Some("margins") || store.get_macro("cmd2") == Some("margins"))
        && store.get_matrix("b").is_some()
}

/// Read the margins results (`r()` after `margins`, `e()` after `margins, post`).
fn margins_results(session: &StataSession) -> Result<&ReturnStore, SessionError> {
    if is_margins_store(session.r_returns()) {
        return Ok(session.r_returns());
    }
    if is_margins_store(session.e_returns()) {
        return Ok(session.e_returns());
    }
    Err(SessionError::runtime(
        301,
        "previous command was not margins",
    ))
}

/// Parse every column of `b` into a [`Margin`].
fn read_margins(
    session: &StataSession,
    store: &ReturnStore,
) -> Result<(Vec<Margin>, Vec<String>), SessionError> {
    let b = store
        .get_matrix("b")
        .ok_or_else(|| SessionError::runtime(301, "previous command was not margins"))?;
    let table = store.get_matrix("table");
    let row_of = |name: &str| table.and_then(|t| t.row_stripes.iter().position(|(_, n)| n == name));
    let (ll, ul, se_row) = (row_of("ll"), row_of("ul"), row_of("se"));
    let at = store.get_matrix("at");
    let atstats: Vec<Vec<String>> = (1..=at.map_or(0, |m| m.rows))
        .map_while(|k| store.get_macro(&format!("atstats{k}")))
        .map(|words| words.split_whitespace().map(str::to_string).collect())
        .collect();
    let cmdline = store.get_macro("cmdline").unwrap_or("");
    let at_vars = at.map(|m| at_values(session, m, &atstats, cmdline));
    let at_vars = at_vars.unwrap_or_default();
    let mut out = Vec::new();
    // `dydx()` variables in order of appearance: one dimension value per variable.
    let mut derivs: Vec<String> = Vec::new();
    // Contrast/pairwise labels per variable in order of appearance (`r2vs1.g` -> 1, `r3vs1.g` -> 2).
    let mut contrast_levels: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let is_contrast_cmd = matches!(store.get_macro("cmd"), Some("contrast" | "pwcompare"));
    let is_derivative = store.get_macro("derivatives").is_some();
    for c in 0..b.cols {
        let Some(estimate) = cell(b, 0, c) else {
            continue;
        };
        let (eq, name) = &b.col_stripes[c];
        let (mut eq, mut name) = (eq.as_str(), name.as_str());
        // Black-box Stata 19.5: the base level of a factor variable has no effect to draw.
        if is_derivative {
            if matches!(eq, "" | "_") {
                (eq, name) = (name, eq);
            }
            let level = eq
                .split_once('.')
                .and_then(|(level, _)| level.strip_suffix('b'));
            if level.is_some_and(|level| level.parse::<f64>().is_ok()) {
                continue;
            }
        }
        let mut dims = BTreeMap::new();
        for part in name.split(['#', '@']) {
            if matches!(part, "" | "_" | "_cons") {
                continue;
            }
            if let Some((k, var)) = factor_part(part) {
                if var == "_at" {
                    // When `r(at)` has per-over rows (e.g. `1bn._at#0bn.g`, `1bn._at#1.g`,
                    // `2._at#0bn.g`, `2._at#1.g`), match the row whose `_at` level equals `k`
                    // rather than indexing directly by `k - 1`.
                    let row = at
                        .and_then(|m| {
                            m.row_stripes.iter().position(|(_, rn)| {
                                rn.split('#').any(|p| {
                                    factor_part(p)
                                        .is_some_and(|(lv, v)| v == "_at" && (lv - k).abs() < 1e-9)
                                })
                            })
                        })
                        .unwrap_or_else(|| (k as usize).saturating_sub(1));
                    for (v, values) in &at_vars {
                        if let Some(Some(x)) = values.get(row) {
                            let label = if session
                                .dataset()
                                .variable(v)
                                .and_then(|var| var.value_label_name.clone())
                                .is_some()
                            {
                                level_label(session, v, *x)
                            } else {
                                format!("{v}={}", fmt_plain(*x))
                            };
                            dims.insert(v.clone(), DimValue { value: *x, label });
                        }
                    }
                    dims.insert(
                        "_at".into(),
                        DimValue {
                            value: k,
                            label: format!("{}._at", fmt_plain(k)),
                        },
                    );
                } else {
                    dims.insert(
                        var.clone(),
                        DimValue {
                            value: k,
                            label: level_label(session, &var, k),
                        },
                    );
                }
            } else if let Some((lhs, var)) = contrast_part(part, is_contrast_cmd) {
                let seen = contrast_levels.entry(var.to_string()).or_default();
                let idx = match seen.iter().position(|s| s == lhs) {
                    Some(i) => (i + 1) as f64,
                    None => {
                        seen.push(lhs.to_string());
                        seen.len() as f64
                    }
                };
                // Black-box Stata 19.5: `r3vs1.g` is drawn at 3, and effects at 1, 2 and so on.
                let level = lhs.trim_start_matches(|c: char| c.is_ascii_alphabetic());
                let level = level.split(|c: char| !c.is_ascii_digit()).next();
                let level = level.filter(|_| !lhs.starts_with(|c: char| c.is_ascii_digit()));
                dims.insert(
                    var.to_string(),
                    DimValue {
                        value: level.and_then(|level| level.parse().ok()).unwrap_or(idx),
                        label: format!("{lhs}.{var}"),
                    },
                );
            } else if eq.is_empty() {
                dims.insert(
                    "_deriv".into(),
                    DimValue {
                        value: deriv_index(&mut derivs, part),
                        label: part.to_string(),
                    },
                );
            }
        }
        if !eq.is_empty() && eq != "_" {
            dims.insert(
                "_deriv".into(),
                DimValue {
                    value: deriv_index(&mut derivs, eq),
                    label: eq.to_string(),
                },
            );
        }
        let pick = |row: Option<usize>| row.and_then(|r| table.and_then(|t| cell(t, r, c)));
        out.push(Margin {
            estimate,
            low: pick(ll),
            high: pick(ul),
            se: pick(se_row),
            dims,
        });
    }
    if out.is_empty() {
        return Err(SessionError::runtime(
            301,
            "previous command was not margins",
        ));
    }
    Ok((out, at_vars.into_iter().map(|(v, _)| v).collect()))
}

/// Dimension names with more than one distinct value: the `at()` variables (or `"_at"` when it
/// varies without unpacked `at()` values), then the marginlist factors and the `over()` variables
/// as `listed`, then the derivative variable.
fn varying_dims(margins: &[Margin], at_names: &[String], listed: &str) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for m in margins {
        for k in m.dims.keys() {
            if !names.contains(k) {
                names.push(k.clone());
            }
        }
    }
    let listed: Vec<&str> = listed.split([' ', '#', '@', '.']).collect();
    names.sort_by_key(|n| listed.iter().position(|l| l == n).unwrap_or(listed.len()));
    let varies = |k: &String| {
        let vals: Vec<f64> = margins
            .iter()
            .filter_map(|m| m.dims.get(k).map(|d| d.value))
            .collect();
        vals.windows(2).any(|w| w[0] != w[1])
    };
    let mut out: Vec<String> = at_names
        .iter()
        .filter(|k| names.contains(k))
        .filter(|k| varies(k))
        .cloned()
        .collect();
    if out.is_empty() && names.iter().any(|k| k == "_at") && varies(&"_at".to_string()) {
        out.push("_at".into());
    }
    for k in &names {
        if k != "_at" && k != "_deriv" && !at_names.contains(k) && varies(k) {
            out.push(k.clone());
        }
    }
    if names.iter().any(|k| k == "_deriv") && varies(&"_deriv".to_string()) {
        out.push("_deriv".into());
    }
    out
}

/// Every dimension name present in `margins` (including `"_at"` and single-level dimensions such
/// as a binary factor `1.h` under `margins r.g#i.h`), used to resolve explicit `xdimension()`,
/// `plotdimension()`, `bydimension()`, and `by()` requests.
fn all_present_dims(margins: &[Margin], at_names: &[String]) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for m in margins {
        for k in m.dims.keys() {
            if !names.contains(k) {
                names.push(k.clone());
            }
        }
    }
    let mut out: Vec<String> = at_names
        .iter()
        .filter(|k| names.contains(k))
        .cloned()
        .collect();
    for k in &names {
        if !out.contains(k) {
            out.push(k.clone());
        }
    }
    out
}

/// The first variable of a `xdimension()`-style argument (also unwrapping `at(var)`).
fn dim_arg(arg: Option<&str>) -> String {
    let (main, _) = split_options(arg.unwrap_or(""));
    let trimmed = main.trim();
    if let Some(rest) = trimmed
        .strip_prefix("at(")
        .or_else(|| trimmed.strip_prefix("AT("))
        && let Some(close) = rest.find(')')
    {
        return rest[..close]
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_string();
    }
    trimmed.split_whitespace().next().unwrap_or("").to_string()
}

/// `marginsplot [, recast() recastci() noci horizontal xdimension() plotdimension()
/// bydimension() level(#) plotopts() ciopts() title() xtitle() ytitle() xline() yline()
/// legend() saving() name()]`.
#[allow(clippy::too_many_lines)]
pub fn exec_marginsplot(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let command = format!("marginsplot {}", rest.trim());
    let (main, opts_raw) = split_options(rest);
    if !main.trim().is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("{} invalid", main.trim()),
        ));
    }
    let store = margins_results(session)?.clone();
    let (margins, at_names) = read_margins(session, &store)?;
    let mut gopts = GraphOptions::default();
    let mut view: Option<TwKind> = None;
    let mut ci_plot = CiPlot::Rcap;
    let mut noci = false;
    let mut horizontal = false;
    let mut xdim: Option<String> = None;
    let mut plotdim: Option<String> = None;
    let mut bydim: Option<String> = None;
    let mut level: Option<f64> = None;
    let mut has_base = false;
    for opt in graph_options(opts_raw)? {
        let n = opt.name.as_str();
        let arg = opt.arg.as_deref();
        if n == "recast" {
            // Black-box Stata 19.5: only the full lowercase names of these plot types, once.
            let plot_type = match arg.map(|a| strip_enclosing_quotes(a.trim()).trim()) {
                Some("" | "connected") => TwKind::Connected,
                Some("scatter") => TwKind::Scatter,
                Some("line") => TwKind::Line,
                Some("area") => TwKind::Area,
                Some("bar") => TwKind::Bar,
                Some("spike") => TwKind::Spike,
                Some("dropline") => TwKind::Dropline,
                Some("dot") => TwKind::Dot,
                _ => return Err(SessionError::runtime(198, "option recast() invalid")),
            };
            if view.replace(plot_type).is_some() {
                return Err(SessionError::runtime(198, "option recast() invalid"));
            }
        } else if n == "recastci" {
            ci_plot = match arg.map(|a| strip_enclosing_quotes(a.trim()).trim()) {
                Some("" | "rcap" | "rspike" | "rbar" | "rscatter" | "rconnected") => CiPlot::Rcap,
                Some("rarea") => CiPlot::Rarea,
                Some("rline") => CiPlot::Rline,
                _ => return Err(SessionError::runtime(198, "option recastci() invalid")),
            };
        } else if n.len() > 2 && "recastci".starts_with(n) {
            return Err(SessionError::option_not_allowed(n));
        } else if n == "noci" {
            noci = true;
        } else if opt_is(n, "horizontal", 3) {
            horizontal = true;
        } else if opt_is(n, "vertical", 4) {
            horizontal = false;
        } else if opt_is(n, "xdimension", 4) {
            let d = dim_arg(arg);
            if !d.is_empty() {
                xdim = Some(d);
            }
        } else if opt_is(n, "plotdimension", 4) {
            let d = dim_arg(arg);
            if !d.is_empty() {
                plotdim = Some(d);
            }
        } else if opt_is(n, "bydimension", 5) {
            let d = dim_arg(arg);
            if !d.is_empty() {
                bydim = Some(d);
            }
        } else if crate::estimation::result::is_level_option(n) {
            level = Some(crate::estimation::result::parse_level_option(arg)?);
        } else if gopts.take_addplot(&opt)? {
        } else if n == "by" {
            // Black-box Stata 19.5: `marginsplot, by(dimvar)` facets by that dimension
            // (suboptions like `by(dimvar, cols(1))` are r(198); use `byopts()` for layout).
            let raw = arg.unwrap_or("");
            if raw.contains(',') {
                return Err(SessionError::runtime(
                    198,
                    "suboptions not allowed in by(); use byopts()",
                ));
            }
            let d = dim_arg(arg);
            if !d.is_empty() {
                bydim = Some(d);
            }
        } else if opt_is(n, "byopts", 4) {
            for opt in graph_options(arg.unwrap_or(""))? {
                gopts.take_rescale(&opt);
            }
            gopts.ignored.push(opt.name.clone());
        } else if gopts.take(&opt, false)? {
        } else {
            // plotopts(), ciopts(), plot#opts(), ci#opts(), allxlabels, nolabels, ... style.
            let of_plot = arg.filter(|_| n.starts_with("plot"));
            for opt in graph_options(of_plot.unwrap_or(""))? {
                if opt.name == "base" && opt.arg.is_none() {
                    return Err(SessionError::option_not_allowed("base"));
                }
                has_base |= opt.name == "base";
            }
            gopts.ignored.push(opt.name.clone());
        }
    }

    // Without panels, `byopts(yrescale)` counts for nothing.
    gopts.rescale = gopts.rescale.map(|is_set| is_set && bydim.is_some());

    // Dimensions: resolve explicit `bydimension()`/`by()`, `plotdimension()`, and `xdimension()`
    // before defaulting unspecified dimensions to remaining varying dimensions (black-box Stata
    // 19.5: `margins a#b; marginsplot, by(a)` facets by `a` and puts `b` on the x-axis; a single
    // dimension `margins a; marginsplot, by(a)` facets by `a` with no x-axis dimension; `_at`
    // and single-level dimensions such as `1.h` in `margins r.g#i.h` are valid explicit dims).
    let listed = ["margins", "over"].map(|name| store.get_macro(name).unwrap_or(""));
    let mut dims = varying_dims(&margins, &at_names, &listed.join(" "));
    let all_dims = all_present_dims(&margins, &at_names);
    let has_at = all_dims.iter().any(|d| d == "_at");
    let resolve = |name: &str, dims: &[String]| -> Result<String, SessionError> {
        if name == "_deriv" || all_dims.iter().any(|d| d == name) {
            return Ok(name.to_string());
        }
        // Contrasted `_at` (`margins, at(x=(1 2 3)) contrast(atcontrast(r))`) allows referencing
        // either `_at` or the underlying `at()` variable name (`xdimension(x)`).
        if has_at && at_names.iter().any(|a| a == name) {
            return Ok("_at".to_string());
        }
        // Prefix abbreviation: prefer varying dimensions, then any present dimension, then `at()`.
        if let Some(d) = dims.iter().find(|d| d.starts_with(name)) {
            return Ok(d.clone());
        }
        if let Some(d) = all_dims.iter().find(|d| d.starts_with(name)) {
            return Ok(d.clone());
        }
        if has_at && at_names.iter().any(|a| a.starts_with(name)) {
            return Ok("_at".to_string());
        }
        Err(SessionError::runtime(
            198,
            format!("{name} is not a margins dimension"),
        ))
    };
    let drop_dim = |dims: &mut Vec<String>, chosen: &str| {
        if chosen == "_at" {
            dims.retain(|d| d != "_at" && !at_names.iter().any(|a| a == d));
        } else if at_names.iter().any(|a| a == chosen) {
            dims.retain(|d| d != chosen && d != "_at");
        } else {
            dims.retain(|d| d != chosen);
        }
    };
    let explicit_x = match &xdim {
        Some(n) => {
            let r = resolve(n, &dims)?;
            drop_dim(&mut dims, &r);
            Some(r)
        }
        None => None,
    };
    let by_name = match &bydim {
        Some(n) => {
            let r = resolve(n, &dims)?;
            drop_dim(&mut dims, &r);
            Some(r)
        }
        None => None,
    };
    let explicit_plot = match &plotdim {
        Some(n) => {
            let r = resolve(n, &dims)?;
            drop_dim(&mut dims, &r);
            Some(r)
        }
        None => None,
    };
    let x_name = match explicit_x {
        Some(r) => Some(r),
        None => {
            let first = dims.first().cloned();
            if let Some(ref f) = first {
                dims.retain(|d| d != f);
            }
            first
        }
    };
    let plot_names: Vec<String> = match explicit_plot {
        Some(r) => vec![r],
        None => dims.clone(),
    };

    // Recomputed intervals at another level().
    let store_level = store
        .get_scalar("level")
        .and_then(scalar_f64)
        .unwrap_or(crate::estimation::result::DEFAULT_CONFIDENCE_LEVEL);
    let level_used = level.unwrap_or(store_level);
    let crit = if (level_used - store_level).abs() > 1e-12 {
        match store.get_scalar("df_r").and_then(scalar_f64) {
            Some(df) => Some(smooth::t_critical(level_used, df)),
            None => Some(smooth::z_critical(level_used)),
        }
    } else {
        None
    };
    let interval = |m: &Margin| -> Option<(f64, f64)> {
        match crit {
            Some(k) => m.se.map(|s| (m.estimate - k * s, m.estimate + k * s)),
            None => Some((m.low?, m.high?)),
        }
    };

    // Group margins: panel -> series -> points.
    let key_of = |m: &Margin, names: &[String]| -> (Vec<f64>, String) {
        let vals: Vec<f64> = names
            .iter()
            .map(|n| m.dims.get(n).map_or(f64::NAN, |d| d.value))
            .collect();
        let label = names
            .iter()
            .filter_map(|n| m.dims.get(n).map(|d| d.label.clone()))
            .collect::<Vec<_>>()
            .join(", ");
        (vals, label)
    };
    let mut panels: Vec<(Vec<f64>, String)> = Vec::new();
    let mut series: Vec<(Vec<f64>, String)> = Vec::new();
    for m in &margins {
        let p = key_of(m, by_name.as_slice());
        if !panels.iter().any(|q| same_key(&q.0, &p.0)) {
            panels.push(p);
        }
        let s = key_of(m, &plot_names);
        if !series.iter().any(|q| same_key(&q.0, &s.0)) {
            series.push(s);
        }
    }
    // Black-box Stata 19.5: by value, the first dimension slowest, whatever the order in `r(b)`.
    for keys in [&mut panels, &mut series] {
        keys.sort_by(|a, b| {
            let mut order = a.0.iter().zip(&b.0).map(|(x, y)| x.total_cmp(y));
            order.find(|o| o.is_ne()).unwrap_or(Ordering::Equal)
        });
    }
    let x_of = |m: &Margin, idx: usize| -> f64 {
        match &x_name {
            Some(n) => m.dims.get(n).map_or(idx as f64 + 1.0, |d| d.value),
            None => 1.0,
        }
    };

    let mut spec = PlotSpec::new("", PlotKind::Twoway);
    spec.command = Some(command);
    let n_series = series.len();
    let draw_ci = !noci && margins.iter().any(|m| interval(m).is_some());
    let mut defaults: Vec<String> = Vec::new();
    let mut line_layers: Vec<usize> = Vec::new();
    let mut points_meta: Vec<serde_json::Value> = Vec::new();
    for (pi, (pkey, plabel)) in panels.iter().enumerate() {
        let panel_id = by_name.as_ref().map(|_| format!("by-{}", pi + 1));
        if let (Some(id), Some(by)) = (&panel_id, &by_name) {
            spec.panels.push(PlotPanel {
                id: id.clone(),
                label: plabel.clone(),
                by_values: vec![format!("{by}")],
            });
        }
        let in_panel = |m: &Margin| same_key(&key_of(m, by_name.as_slice()).0, pkey);
        let mut ci_layers = Vec::new();
        let mut lines = Vec::new();
        for (si, (skey, slabel)) in series.iter().enumerate() {
            let mut pts: Vec<PlotPoint> = margins
                .iter()
                .enumerate()
                .filter(|(_, m)| in_panel(m) && same_key(&key_of(m, &plot_names).0, skey))
                .map(|(i, m)| (x_of(m, i), m.estimate, interval(m)))
                .collect();
            pts.sort_by(|a, b| a.0.total_cmp(&b.0));
            for p in &pts {
                points_meta.push(json!({
                    "panel": panel_id, "series": si, "x": p.0, "margin": p.1,
                    "ci_lb": p.2.map(|c| c.0), "ci_ub": p.2.map(|c| c.1),
                }));
            }
            let slot = (si % SERIES_PALETTE.len()) as u8;
            let label = if slabel.is_empty() {
                "Margin".to_string()
            } else {
                slabel.clone()
            };
            if draw_ci {
                let intervals: Vec<(f64, f64, f64)> = pts
                    .iter()
                    .filter_map(|&(x, _, ci)| ci.map(|(lo, hi)| (x, lo.min(hi), lo.max(hi))))
                    .collect();
                let mut style = LayerStyle::default();
                if horizontal {
                    style.marker = Some("horizontal".into());
                }
                let layer = if horizontal {
                    PlotLayer::Rcap {
                        label: Some(format!("{label} CI")),
                        intervals,
                        panel: panel_id.clone(),
                        style,
                        palette_slot: Some(slot),
                    }
                } else {
                    ci_layer(
                        ci_plot,
                        intervals,
                        Some(format!("{label} CI")),
                        panel_id.clone(),
                        style,
                        Some(slot),
                    )
                };
                ci_layers.push(layer);
            }
            let points: Vec<(f64, f64)> = pts
                .iter()
                .map(|&(x, y, _)| if horizontal { (y, x) } else { (x, y) })
                .collect();
            let view = view.unwrap_or(TwKind::Connected);
            let shown = if horizontal && view == TwKind::Bar {
                TwKind::Scatter
            } else {
                view
            };
            let dummy = PlotCmd {
                kind: shown,
                vars: Vec::new(),
                if_expr: None,
                in_range: None,
                weight: None,
                markers: Default::default(),
                is_ts: false,
                qualifier: String::new(),
                sort_by: None,
                bar_width: (shown == TwKind::Bar).then_some(0.8 / n_series.max(1) as f64),
                is_spanning: false,
                base: 0.0,
                has_base,
                fit: FitOptions::default(),
                function: None,
                scatteri_points: Vec::new(),
                scatteri_labels: Vec::new(),
                view: None,
                smooth: SmoothOptions::default(),
                yaxis: vec![1],
                xaxis: vec![1],
                // marginsplot draws its own sideways layers.
                horizontal: false,
                vertical: false,
                nodropbase: false,
                line_width: None,
                line_pattern: None,
            };
            lines.push(yx_layer(
                shown,
                &dummy,
                points,
                Some(label),
                panel_id.clone(),
                LayerStyle::default(),
                Some(slot),
            ));
        }
        if pi == 0 {
            defaults.extend(ci_layers.iter().map(layer_label));
            let base = defaults.len();
            defaults.extend(lines.iter().map(layer_label));
            line_layers = (base..base + lines.len()).collect();
        }
        spec.layers.extend(ci_layers);
        for line in lines {
            // Not yet done: a start from `plotopts(base())` other than 0.
            if let Some(view) = view.filter(|_| !has_base && !horizontal) {
                let n = spec.layers.len();
                mark_loose(&mut spec, n, view);
            }
            spec.layers.push(line);
        }
    }

    // Titles.
    let title_word = store.get_macro("title").unwrap_or("Margins").to_string();
    let derivs: Vec<String> = margins
        .iter()
        .filter_map(|m| m.dims.get("_deriv").map(|d| d.label.clone()))
        .fold(Vec::new(), |mut acc, d| {
            if !acc.contains(&d) {
                acc.push(d);
            }
            acc
        });
    let of = if derivs.is_empty() {
        store
            .get_macro("margins")
            .filter(|s| !s.trim().is_empty())
            .map(|s| format!(" of {}", s.trim()))
            .unwrap_or_default()
    } else {
        derivs
            .first()
            .filter(|_| derivs.len() == 1)
            .map(|d| format!(" of {d}"))
            .unwrap_or_default()
    };
    let default_title = if draw_ci {
        format!("{title_word}{of} with {}% CIs", fmt_level(level_used))
    } else {
        format!("{title_word}{of}")
    };
    let predict = store
        .get_macro("predict_label")
        .map(|s| s.split(',').next().unwrap_or("").trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Linear prediction".to_string());
    let what = match title_word.starts_with("Contrasts") {
        true => "Contrasts of ",
        false if derivs.is_empty() => "",
        false => "Effects on ",
    };
    let value_title = match predict.chars().next() {
        Some(first) if !what.is_empty() && !predict.contains('(') => {
            let rest = &predict[first.len_utf8()..];
            format!("{what}{}{rest}", first.to_lowercase())
        }
        _ => format!("{what}{predict}"),
    };
    let dim_title = x_name.as_ref().map(|n| {
        if n == "_deriv" && derivs.len() > 1 {
            "Effects with respect to".to_string()
        } else if n == "_deriv" {
            String::new()
        } else {
            var_label(session, n)
        }
    });
    // Black-box Stata 19.5: these are the names of the plots for `addplot`.
    let names = (0..spec.layers.len()).map(|i| (i.to_string(), json!(value_title)));
    let names: serde_json::Map<_, _> = names.collect();
    spec.metadata.insert(OWN_NAMES.into(), names.into());
    let (default_x, default_y) = if horizontal {
        (Some(value_title), dim_title)
    } else {
        (dim_title, Some(value_title))
    };
    let shown: Vec<usize> = line_layers.iter().map(|i| i + 1).collect();
    let quiet = shown.len() < 2;
    finish_layers(
        session, &mut spec, &mut gopts, defaults, shown, quiet, false,
    )?;
    // Factor and derivative x dimensions get one labelled tick per value.
    let axis = u8::from(horizontal);
    gopts.axis_vars.insert(axis, x_name.clone());
    if by_name.is_some() {
        gopts
            .labels
            .values_mut()
            .for_each(|labels| labels.is_hidden = false);
    }
    let own = &mut gopts.labels.entry(axis).or_default().own;
    if x_name.is_none() {
        // Black-box Stata 19.5: the one tick of a margin that has no factor.
        let all = derivs.is_empty() && store.get_macro("margins").is_none_or(str::is_empty);
        let label = if all { "Overall" } else { "" }.to_string();
        own.push(AxisTick { value: 1.0, label });
    } else if let Some(n) = &x_name {
        // Black-box Stata 19.5: a date axis has labels at the dates of the margins only.
        let is_factor = n == "_deriv"
            || axis_format(session, Some(n)).is_some()
            || margins
                .iter()
                .all(|m| m.dims.get(n).is_none_or(|d| !d.label.contains('=')))
            || session
                .dataset()
                .variable(n)
                .is_some_and(|v| v.value_label_name.is_some());
        let mut ticks: Vec<AxisTick> = Vec::new();
        for (i, m) in margins.iter().enumerate() {
            if let Some(d) = m.dims.get(n) {
                let v = x_of(m, i);
                if !ticks.iter().any(|t| t.value == v) {
                    let label = if n == "_deriv" || !d.label.contains('=') {
                        d.label.clone()
                    } else {
                        atom_text(session, n, &KeyAtom::Num(StataNum::Finite(v))).0
                    };
                    ticks.push(AxisTick { value: v, label });
                }
            }
        }
        ticks.sort_by(|a, b| a.value.total_cmp(&b.value));
        if is_factor && ticks.len() <= 25 {
            *own = ticks;
        }
    }
    apply_graph_options(session, &mut spec, &gopts, default_x, default_y)?;
    if gopts.title.is_none() {
        spec.title = Some(default_title);
    }

    if horizontal {
        spec.metadata.insert(KERNEL_DRAWN.into(), json!(true));
    }
    spec.metadata.insert(
        "marginsplot".into(),
        json!({
            "xdimension": x_name,
            "plotdimension": plot_names,
            "bydimension": by_name,
            "level": level_used,
            "series": series.iter().map(|s| s.1.clone()).collect::<Vec<_>>(),
            "points": points_meta,
        }),
    );
    record_plot(session, spec, gopts.target())
}

/// The position of `name` among the derivative variables seen so far (appended when new).
fn deriv_index(derivs: &mut Vec<String>, name: &str) -> f64 {
    let i = derivs.iter().position(|d| d == name).unwrap_or_else(|| {
        derivs.push(name.to_string());
        derivs.len() - 1
    });
    (i + 1) as f64
}

/// Two dimension keys are equal (missing dimensions compare equal).
fn same_key(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x == y || (x.is_nan() && y.is_nan()))
}

pub(super) fn layer_label(layer: &PlotLayer) -> String {
    match layer {
        PlotLayer::Scatter { label, .. }
        | PlotLayer::Line { label, .. }
        | PlotLayer::Connected { label, .. }
        | PlotLayer::Bar { label, .. }
        | PlotLayer::Rcap { label, .. }
        | PlotLayer::Rarea { label, .. }
        | PlotLayer::Rline { label, .. }
        | PlotLayer::Area { label, .. }
        | PlotLayer::Lfit { label, .. }
        | PlotLayer::Histogram { label, .. }
        | PlotLayer::Binscatter { label, .. }
        | PlotLayer::Coefplot { label, .. } => label.clone().unwrap_or_default(),
    }
}
