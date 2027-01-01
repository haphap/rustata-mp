//! `gr_edit` — recorded Stata Graph Editor compatibility.
//!
//! Recognizes recorded Graph Editor commands without aborting script execution, translates common
//! annotations (`.AddLine`, `.AddTextBox` / `.AddText`, line/text styles, title/subtitle/note/axis
//! text overrides, and legend show/label edits) onto the active [`PlotSpec`], and emits a clear
//! non-fatal `note: gr_edit: ...` warning for unrecognized internal Stata GUI widget-tree paths so
//! subsequent `graph export` calls succeed.

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use serde_json::json;

use super::{
    COMPOSITE, INK, KERNEL_DRAWN, KERNEL_LAYERS, Layout, c, drawable, esc, finalize_plot, is_flag,
    resolve_stata_color,
};
use crate::plot::{AxisTick, PlotSpec};
use crate::session::{SessionError, StataSession};

/// Metadata key storing `gr_edit` `.AddLine` annotations on a [`PlotSpec`].
pub(super) const GR_EDIT_LINES_KEY: &str = "gr_edit_lines";
/// Metadata key storing `gr_edit` `.AddText` / `.AddTextBox` annotations on a [`PlotSpec`].
pub(super) const GR_EDIT_TEXTS_KEY: &str = "gr_edit_texts";
/// Non-fatal warning prefix emitted for unsupported Graph Editor widget-tree paths.
pub const GR_EDIT_WARN_PREFIX: &str = "note: gr_edit:";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct GrEditLine {
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
    #[serde(default)]
    pub color: Option<String>,
    #[serde(default)]
    pub pattern: Option<String>,
    #[serde(default)]
    pub width: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct GrEditText {
    pub x: f64,
    pub y: f64,
    pub text: String,
    #[serde(default)]
    pub color: Option<String>,
    #[serde(default)]
    pub size: Option<f64>,
    #[serde(default)]
    pub anchor: Option<String>,
}

/// Execute `gr_edit [graphname] .<editor_command>`.
pub fn exec_gr_edit(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let trimmed = rest.trim();
    if trimmed.is_empty() {
        return Ok(());
    }

    // Resolve target graph: leading `.` targets the active (latest) graph; otherwise a leading
    // graph name followed by `.` targets the latest retained graph with that name.
    let (target_idx, edit_cmd) = resolve_target_graph(session, trimmed)?;

    let mut plot = session.plots()[target_idx].clone();
    let is_composite = is_flag(&plot, COMPOSITE);
    let was_kernel_drawn = is_flag(&plot, KERNEL_DRAWN);
    let mut working = if is_composite {
        plot.clone()
    } else {
        drawable(&plot)
    };

    let outcome = apply_gr_edit(&mut working, edit_cmd);
    match outcome {
        EditOutcome::Applied => {
            if is_composite {
                splice_composite_gr_edit_svg(&mut working);
                plot = working;
            } else {
                finalize_plot(&mut working);
                if was_kernel_drawn && !working.layers.is_empty() {
                    let layers = std::mem::take(&mut working.layers);
                    working.metadata.insert(
                        KERNEL_LAYERS.into(),
                        serde_json::to_value(layers).unwrap_or_default(),
                    );
                }
                plot = working;
            }
            plot.validate()
                .map_err(|err| SessionError::runtime(459, format!("invalid plot: {err}")))?;
            // Black-box StataNow/SE 19.5: bare `gr_edit .<cmd>` targets the current memory graph
            // (including one created with `nodraw` or renamed via `graph rename`) and displays it
            // in the active window; named `gr_edit <name> .<cmd>` updates `<name>` in memory (and
            // refreshes the displayed window if `<name>` is already displayed).
            let is_bare_dot = targets_current_graph(trimmed);
            let update_displayed = is_bare_dot
                || session
                    .displayed_plot()
                    .is_some_and(|d| d.name == plot.name);
            session.plots_mut()[target_idx] = plot.clone();
            if is_bare_dot {
                session.set_current_plot_name(plot.name.clone());
            }
            if update_displayed {
                session.set_displayed_plot(Some(plot));
            }
            Ok(())
        }
        EditOutcome::BookkeepingNoOp => Ok(()),
        EditOutcome::Unsupported => {
            session.write_output_line(&format!(
                "{GR_EDIT_WARN_PREFIX} unsupported graph editor command ignored: {edit_cmd}"
            ));
            Ok(())
        }
    }
}

/// An editor command (`.yaxis1.add_ticks ...`, with or without the first dot) and not the name
/// of a graph.
fn targets_current_graph(trimmed: &str) -> bool {
    let first = trimmed.split_whitespace().next();
    first.is_some_and(|word| word.contains('.'))
}

fn resolve_target_graph<'a>(
    session: &StataSession,
    trimmed: &'a str,
) -> Result<(usize, &'a str), SessionError> {
    let plots = session.plots();
    if plots.is_empty() {
        return Err(SessionError::runtime(111, "graph not found"));
    }
    if targets_current_graph(trimmed) {
        // Black-box StataNow/SE 19.5: bare `gr_edit .<cmd>` targets the current memory graph
        // (`session.current_plot_name()` — e.g. a `nodraw` or renamed graph), falling back to
        // `"Graph"` when no current graph is set (e.g. after `graph close` on an unnamed graph),
        // and returning r(111) when neither exists.
        if let Some(cur) = session.current_plot_name() {
            if let Some(idx) = plots.iter().rposition(|p| p.name.as_deref() == Some(cur)) {
                return Ok((idx, trimmed));
            }
            return Err(SessionError::runtime(111, format!("graph {cur} not found")));
        }
        if let Some(idx) = plots
            .iter()
            .rposition(|p| p.name.as_deref() == Some("Graph"))
        {
            return Ok((idx, trimmed));
        }
        return Err(SessionError::runtime(111, "graph not found"));
    }
    if let Some(ws) = trimmed.find(char::is_whitespace) {
        let candidate = &trimmed[..ws];
        let tail = trimmed[ws..].trim_start();
        if tail.starts_with('.') {
            if let Some(idx) = plots
                .iter()
                .rposition(|p| p.name.as_deref() == Some(candidate))
            {
                return Ok((idx, tail));
            }
            return Err(SessionError::runtime(
                111,
                format!("graph {candidate} not found"),
            ));
        }
    }
    Ok((plots.len() - 1, trimmed))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EditOutcome {
    Applied,
    BookkeepingNoOp,
    Unsupported,
}

/// Strip leading `.graph1.` / `.plotregion1.` / `.plotregion<k>.` container prefixes.
fn strip_region_prefixes(raw: &str) -> &str {
    let mut s = raw.trim();
    loop {
        let stripped = s.strip_prefix('.').unwrap_or(s);
        let lower = stripped.to_ascii_lowercase();
        if let Some(dot) = stripped.find('.') {
            let head = &lower[..dot];
            let is_container = (head.starts_with("plotregion")
                && head["plotregion".len()..]
                    .chars()
                    .all(|c| c.is_ascii_digit()))
                || (head.starts_with("graph")
                    && head["graph".len()..].chars().all(|c| c.is_ascii_digit()))
                || head == "graphregion1";
            if is_container {
                s = &stripped[dot..];
                continue;
            }
        }
        return s;
    }
}

fn apply_gr_edit(spec: &mut PlotSpec, edit_cmd: &str) -> EditOutcome {
    let normalized = strip_region_prefixes(edit_cmd);
    let body = normalized.strip_prefix('.').unwrap_or(normalized).trim();
    if body.is_empty() {
        return EditOutcome::BookkeepingNoOp;
    }

    // 1. Companion Graph Editor recorder bookkeeping assignments (`.added_lines_new = ...`,
    //    `.added_lines_rec = ...`, `.added_text_new = ...`, `.added_text_rec = ...`).
    if is_recorder_bookkeeping(body) {
        return EditOutcome::BookkeepingNoOp;
    }

    // 2. `.AddLine [added_lines editor] x1 y1 x2 y2 [style...]`
    if let Some(args) = strip_method_prefix(body, "AddLine") {
        return handle_add_line(spec, args);
    }

    // 3. `.AddTextBox [added_text editor] y x [text...]` (Stata's native `y x` order)
    if let Some(args) = strip_method_prefix(body, "AddTextBox") {
        return handle_add_text(spec, args, true);
    }

    // 4. `.AddText [added_text editor] x y "text"`
    if let Some(args) = strip_method_prefix(body, "AddText") {
        return handle_add_text(spec, args, false);
    }

    // 5. `.added_text[k].text = {...}` / `.added_text_new.text = {...}` / `.Arrpush ...`
    if let Some(outcome) = try_handle_added_text_mutation(spec, body) {
        return outcome;
    }

    // 6. `.added_lines[k].style.editstyle ...` / `.added_lines_new.style.editstyle ...`
    if let Some(outcome) = try_handle_added_line_style(spec, body) {
        return outcome;
    }

    // 7. Title / subtitle / note / caption / axis titles / legend overrides.
    if let Some(outcome) = try_handle_text_or_legend_override(spec, body) {
        return outcome;
    }

    // 8. `.yaxis1.add_ticks # ["text"] [# ["text"] ...], tickset(major|minor)`
    for (method, ticks, axis) in [
        ("xaxis1.add_ticks", &mut spec.x_ticks, &spec.x_axis),
        ("yaxis1.add_ticks", &mut spec.y_ticks, &spec.y_axis),
    ] {
        if let (Some(args), Some(axis)) = (strip_method_prefix(body, method), axis) {
            let drawn = if ticks.is_empty() {
                &axis.ticks
            } else {
                &*ticks
            };
            if let Some(all) = with_added_ticks(drawn, args) {
                *ticks = all;
                return EditOutcome::Applied;
            }
        }
    }

    EditOutcome::Unsupported
}

/// Black-box Stata 19.5: a new tick takes the place of one at the same value, but a minor one
/// does not hide the text there. A major tick without a text shows its value. `None` when `args`
/// has another form.
fn with_added_ticks(drawn: &[AxisTick], args: &str) -> Option<Vec<AxisTick>> {
    let (list, options) = split_gr_edit_options(args);
    let minor = match extract_paren_arg(options, "tickset")? {
        "major" => false,
        "minor" => true,
        _ => return None,
    };
    let mut ticks = drawn.to_vec();
    let mut words = tokenize_gr_edit(list).into_iter().peekable();
    while let Some(word) = words.next() {
        let value = word.parse().ok().filter(|v: &f64| v.is_finite())?;
        let text = words.next_if(|next| next.starts_with(['"', '`']));
        let label = match text {
            Some(text) => strip_quotes_and_braces(&text),
            None if minor => String::new(),
            None => word,
        };
        let is_labelled = |tick: &AxisTick| tick.value == value && !tick.label.is_empty();
        let hides = minor && ticks.iter().any(is_labelled);
        // Two texts at one value and a text of several lines are not drawn yet.
        if label.contains('"') || hides && !label.is_empty() {
            return None;
        }
        if hides {
            continue;
        }
        ticks.retain(|tick| tick.value != value);
        ticks.push(AxisTick { value, label });
    }
    ticks.sort_by(|a, b| a.value.total_cmp(&b.value));
    Some(ticks)
}

fn is_recorder_bookkeeping(body: &str) -> bool {
    let head = body
        .split(|c: char| c.is_whitespace() || c == '=')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(
        head.as_str(),
        "added_lines_new" | "added_lines_rec" | "added_text_new" | "added_text_rec"
    )
}

fn strip_method_prefix<'a>(body: &'a str, method: &str) -> Option<&'a str> {
    let head_len = body
        .find(|c: char| c.is_whitespace() || c == ',')
        .unwrap_or(body.len());
    if body[..head_len].eq_ignore_ascii_case(method) {
        Some(body[head_len..].trim())
    } else {
        None
    }
}

fn read_lines_meta(spec: &PlotSpec) -> Vec<GrEditLine> {
    spec.metadata
        .get(GR_EDIT_LINES_KEY)
        .and_then(|v| serde_json::from_value::<Vec<GrEditLine>>(v.clone()).ok())
        .unwrap_or_default()
}

fn write_lines_meta(spec: &mut PlotSpec, lines: &[GrEditLine]) {
    spec.metadata.insert(
        GR_EDIT_LINES_KEY.into(),
        serde_json::to_value(lines).unwrap_or_else(|_| json!([])),
    );
}

fn read_texts_meta(spec: &PlotSpec) -> Vec<GrEditText> {
    spec.metadata
        .get(GR_EDIT_TEXTS_KEY)
        .and_then(|v| serde_json::from_value::<Vec<GrEditText>>(v.clone()).ok())
        .unwrap_or_default()
}

fn write_texts_meta(spec: &mut PlotSpec, texts: &[GrEditText]) {
    spec.metadata.insert(
        GR_EDIT_TEXTS_KEY.into(),
        serde_json::to_value(texts).unwrap_or_else(|_| json!([])),
    );
}

fn handle_add_line(spec: &mut PlotSpec, args: &str) -> EditOutcome {
    let (main, opts) = split_gr_edit_options(args);
    let tokens: Vec<&str> = main.split_whitespace().collect();
    // Skip optional `added_lines editor` (or `added_lines` / `editor`) prefix tokens.
    let mut start = 0;
    while start < tokens.len() && tokens[start].parse::<f64>().is_err() {
        start += 1;
    }
    if tokens.len().saturating_sub(start) < 4 {
        return EditOutcome::Unsupported;
    }
    let coords: Vec<f64> = tokens[start..start + 4]
        .iter()
        .filter_map(|t| t.parse::<f64>().ok().filter(|v| v.is_finite()))
        .collect();
    if coords.len() != 4 {
        return EditOutcome::Unsupported;
    }
    let mut line = GrEditLine {
        x1: coords[0],
        y1: coords[1],
        x2: coords[2],
        y2: coords[3],
        color: None,
        pattern: None,
        width: None,
    };
    let tail_style = format!("{} {opts}", tokens[start + 4..].join(" "));
    apply_line_style_tokens(&mut line, &tail_style);

    let mut lines = read_lines_meta(spec);
    lines.push(line);
    write_lines_meta(spec, &lines);
    EditOutcome::Applied
}

fn handle_add_text(spec: &mut PlotSpec, args: &str, y_first: bool) -> EditOutcome {
    let (main, opts) = split_gr_edit_options(args);
    let tokens = tokenize_gr_edit(main);
    let mut start = 0;
    while start < tokens.len() && tokens[start].parse::<f64>().is_err() {
        start += 1;
    }
    if tokens.len().saturating_sub(start) < 2 {
        return EditOutcome::Unsupported;
    }
    let Ok(a) = tokens[start].parse::<f64>() else {
        return EditOutcome::Unsupported;
    };
    let Ok(b) = tokens[start + 1].parse::<f64>() else {
        return EditOutcome::Unsupported;
    };
    if !a.is_finite() || !b.is_finite() {
        return EditOutcome::Unsupported;
    }
    let (x, y) = if y_first { (b, a) } else { (a, b) };
    let text = if start + 2 < tokens.len() {
        let rest_tokens = &tokens[start + 2..];
        let joined = rest_tokens
            .iter()
            .map(|t| strip_quotes_and_braces(t))
            .collect::<Vec<_>>()
            .join(" ");
        joined.trim().to_string()
    } else {
        String::new()
    };
    let mut item = GrEditText {
        x,
        y,
        text,
        color: None,
        size: None,
        anchor: None,
    };
    apply_text_style_tokens(&mut item, opts);

    let mut texts = read_texts_meta(spec);
    texts.push(item);
    write_texts_meta(spec, &texts);
    EditOutcome::Applied
}

fn parse_indexed_target<'a>(body: &'a str, prefix: &str) -> Option<(Option<usize>, &'a str)> {
    let lower = body.to_ascii_lowercase();
    let new_prefix = format!("{prefix}_new.");
    if lower.starts_with(&new_prefix) {
        return Some((None, &body[new_prefix.len()..]));
    }
    let idx_prefix = format!("{prefix}[");
    if lower.starts_with(&idx_prefix) {
        let after = &body[idx_prefix.len()..];
        let close = after.find(']')?;
        let idx: usize = after[..close].trim().parse().ok()?;
        let rest = after[close + 1..].strip_prefix('.')?;
        return Some((Some(idx), rest));
    }
    None
}

fn resolve_1based_slot(len: usize, idx: Option<usize>) -> Option<usize> {
    if len == 0 {
        return None;
    }
    match idx {
        None => Some(len - 1),
        Some(k) if k >= 1 && k <= len => Some(k - 1),
        Some(_) => None,
    }
}

fn try_handle_added_text_mutation(spec: &mut PlotSpec, body: &str) -> Option<EditOutcome> {
    let (idx_opt, rest) = parse_indexed_target(body, "added_text")?;
    let mut texts = read_texts_meta(spec);
    let slot = resolve_1based_slot(texts.len(), idx_opt)?;
    let lower_rest = rest.to_ascii_lowercase();
    if let Some((is_append, text_val)) = parse_text_assignment(rest) {
        if is_append {
            if let Some(t) = text_val {
                if texts[slot].text.is_empty() {
                    texts[slot].text = t;
                } else {
                    texts[slot].text.push('\n');
                    texts[slot].text.push_str(&t);
                }
            }
        } else {
            texts[slot].text = text_val.unwrap_or_default();
        }
        write_texts_meta(spec, &texts);
        return Some(EditOutcome::Applied);
    }
    if lower_rest.starts_with("style.editstyle") {
        let applied = apply_text_style_tokens(&mut texts[slot], rest);
        if applied {
            write_texts_meta(spec, &texts);
            return Some(EditOutcome::Applied);
        }
        return Some(EditOutcome::Unsupported);
    }
    Some(EditOutcome::Unsupported)
}

fn try_handle_added_line_style(spec: &mut PlotSpec, body: &str) -> Option<EditOutcome> {
    let (idx_opt, rest) = parse_indexed_target(body, "added_lines")?;
    let mut lines = read_lines_meta(spec);
    let slot = resolve_1based_slot(lines.len(), idx_opt)?;
    if rest.to_ascii_lowercase().starts_with("style.editstyle") {
        let applied = apply_line_style_tokens(&mut lines[slot], rest);
        if applied {
            write_lines_meta(spec, &lines);
            return Some(EditOutcome::Applied);
        }
    }
    Some(EditOutcome::Unsupported)
}

fn try_handle_text_or_legend_override(spec: &mut PlotSpec, body: &str) -> Option<EditOutcome> {
    let lower = body.to_ascii_lowercase();
    // Title, subtitle, note, caption.
    for (prefix, slot) in [
        ("title.", 0usize),
        ("subtitle.", 1),
        ("note.", 2),
        ("caption.", 2),
        ("xaxis1.title.", 3),
        ("yaxis1.title.", 4),
        ("yaxis2.title.", 5),
        ("b1title.", 3),
        ("l1title.", 4),
        ("r1title.", 5),
    ] {
        if lower.starts_with(prefix) {
            let rest = &body[prefix.len()..];
            if let Some((is_append, text_val)) = parse_text_assignment(rest) {
                let apply_to = |field: &mut Option<String>| {
                    if is_append {
                        if let Some(t) = text_val.clone() {
                            match field {
                                Some(existing) if !existing.is_empty() => {
                                    existing.push('\n');
                                    existing.push_str(&t);
                                }
                                _ => *field = Some(t),
                            }
                        }
                    } else {
                        *field = text_val.clone();
                    }
                };
                match slot {
                    0 => apply_to(&mut spec.title),
                    1 => apply_to(&mut spec.subtitle),
                    2 => apply_to(&mut spec.note),
                    3 => apply_to(&mut spec.x_title),
                    4 => apply_to(&mut spec.y_title),
                    5 => {
                        let mut y2 = spec
                            .metadata
                            .get("y2_title")
                            .and_then(|v| v.as_str())
                            .map(str::to_string);
                        apply_to(&mut y2);
                        match y2 {
                            Some(t) => {
                                spec.metadata.insert("y2_title".into(), json!(t));
                            }
                            None => {
                                spec.metadata.remove("y2_title");
                            }
                        }
                    }
                    _ => unreachable!(),
                }
                return Some(EditOutcome::Applied);
            }
        }
    }

    // Legend visibility: `.legend.draw_view.setstyle, style(no|yes)`
    if lower.starts_with("legend.draw_view.setstyle")
        && let Some(style) = extract_paren_arg(&lower, "style")
    {
        let s = style.trim();
        if s == "no" || s == "off" {
            spec.legend.show = false;
            return Some(EditOutcome::Applied);
        }
        if s == "yes" || s == "on" {
            spec.legend.show = true;
            return Some(EditOutcome::Applied);
        }
    }

    // Legend entry text: `.legend.plotregion1.label[k].text = {...}` or `.legend.label[k].text = {...}`
    let legend_rest = if lower.starts_with("legend.plotregion1.") {
        Some(&body["legend.plotregion1.".len()..])
    } else if lower.starts_with("legend.") {
        Some(&body["legend.".len()..])
    } else {
        None
    };
    if let Some(lrest) = legend_rest
        && let Some((Some(k), after)) = parse_indexed_target(lrest, "label")
        && (1..=64).contains(&k)
        && let Some((is_append, text_val)) = parse_text_assignment(after)
    {
        if spec.legend.labels.len() < k {
            spec.legend.labels.resize(k, String::new());
        }
        let target = &mut spec.legend.labels[k - 1];
        if is_append {
            if let Some(t) = text_val {
                if !target.is_empty() {
                    target.push(' ');
                }
                target.push_str(&t);
            }
        } else {
            *target = text_val.unwrap_or_default();
        }
        return Some(EditOutcome::Applied);
    }

    None
}

/// Parse `text = {"line 1" "line 2"}` or `text.Arrpush "line"`.
/// Returns `Some((is_append, Option<String>))` (`None` string = cleared/empty).
fn parse_text_assignment(rest: &str) -> Option<(bool, Option<String>)> {
    let trimmed = rest.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("text.arrpush") {
        let val = trimmed["text.arrpush".len()..].trim();
        let parsed = parse_text_value(val);
        return Some((true, parsed));
    }
    if lower.starts_with("text") {
        let after = trimmed[4..].trim_start();
        if let Some(rhs) = after.strip_prefix('=') {
            return Some((false, parse_text_value(rhs.trim())));
        }
    }
    None
}

fn parse_text_value(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let inner = trimmed
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .map(str::trim)
        .unwrap_or(trimmed);
    if inner.is_empty() {
        return None;
    }
    let parts = tokenize_gr_edit(inner);
    let cleaned: Vec<String> = parts
        .iter()
        .map(|p| strip_quotes_and_braces(p))
        .filter(|s| !s.is_empty())
        .collect();
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned.join("\n"))
    }
}

fn strip_quotes_and_braces(tok: &str) -> String {
    let mut s = tok.trim();
    loop {
        if let Some(inner) = s.strip_prefix("`\"").and_then(|t| t.strip_suffix("\"'")) {
            s = inner;
        } else if let Some(inner) = s.strip_prefix('"').and_then(|t| t.strip_suffix('"')) {
            s = inner;
        } else if let Some(inner) = s.strip_prefix('{').and_then(|t| t.strip_suffix('}')) {
            s = inner.trim();
        } else {
            break;
        }
    }
    s.to_string()
}

fn tokenize_gr_edit(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = input.char_indices().peekable();
    while let Some(&(start, ch)) = chars.peek() {
        if ch.is_whitespace() {
            chars.next();
            continue;
        }
        if ch == '`' {
            let mut look = chars.clone();
            look.next();
            if look.peek().is_some_and(|&(_, c)| c == '"') {
                chars.next();
                chars.next();
                let mut depth = 1usize;
                let mut end = input.len();
                while let Some((idx, c)) = chars.next() {
                    if c == '`' && chars.peek().is_some_and(|&(_, n)| n == '"') {
                        chars.next();
                        depth += 1;
                    } else if c == '"' && chars.peek().is_some_and(|&(_, n)| n == '\'') {
                        chars.next();
                        depth -= 1;
                        if depth == 0 {
                            end = idx + 2;
                            break;
                        }
                    }
                }
                out.push(input[start..end].to_string());
                continue;
            }
        }
        if ch == '"' {
            chars.next();
            let mut end = input.len();
            for (idx, c) in chars.by_ref() {
                if c == '"' {
                    end = idx + 1;
                    break;
                }
            }
            out.push(input[start..end].to_string());
            continue;
        }
        let mut end = start;
        while let Some(&(idx, c)) = chars.peek() {
            if c.is_whitespace() {
                break;
            }
            end = idx + c.len_utf8();
            chars.next();
        }
        out.push(input[start..end].to_string());
    }
    out
}

fn split_gr_edit_options(input: &str) -> (&str, &str) {
    let mut in_double = false;
    let mut compound = 0usize;
    let mut paren = 0usize;
    let mut chars = input.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        if compound > 0 {
            if ch == '`' && chars.peek().is_some_and(|&(_, n)| n == '"') {
                chars.next();
                compound += 1;
            } else if ch == '"' && chars.peek().is_some_and(|&(_, n)| n == '\'') {
                chars.next();
                compound -= 1;
            }
            continue;
        }
        if in_double {
            if ch == '"' {
                in_double = false;
            }
            continue;
        }
        if ch == '`' && chars.peek().is_some_and(|&(_, n)| n == '"') {
            chars.next();
            compound = 1;
        } else if ch == '"' {
            in_double = true;
        } else if ch == '(' {
            paren += 1;
        } else if ch == ')' {
            paren = paren.saturating_sub(1);
        } else if ch == ',' && paren == 0 {
            return (input[..idx].trim(), input[idx + 1..].trim());
        }
    }
    (input.trim(), "")
}

/// Extract balanced `key(...)` content from a case-folded style string.
fn extract_paren_arg<'a>(haystack: &'a str, key: &str) -> Option<&'a str> {
    let lower = haystack.to_ascii_lowercase();
    let needle = format!("{key}(");
    let mut search_from = 0;
    while let Some(rel) = lower[search_from..].find(&needle) {
        let pos = search_from + rel;
        let boundary_ok = pos == 0
            || !lower[..pos]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        if boundary_ok {
            let start = pos + needle.len();
            let mut depth = 1usize;
            for (i, ch) in haystack[start..].char_indices() {
                if ch == '(' {
                    depth += 1;
                } else if ch == ')' {
                    depth -= 1;
                    if depth == 0 {
                        return Some(haystack[start..start + i].trim());
                    }
                }
            }
            return None;
        }
        search_from = pos + 1;
    }
    None
}

fn apply_line_style_tokens(line: &mut GrEditLine, style: &str) -> bool {
    let mut changed = false;
    if let Some(col) = extract_paren_arg(style, "color")
        .or_else(|| extract_paren_arg(style, "lcolor"))
        .and_then(resolve_stata_color)
    {
        line.color = Some(col);
        changed = true;
    }
    if let Some(pat) = extract_paren_arg(style, "pattern")
        .or_else(|| extract_paren_arg(style, "lpattern"))
        .map(|p| p.trim().to_ascii_lowercase())
        .filter(|p| !p.is_empty())
    {
        line.pattern = Some(pat);
        changed = true;
    }
    if let Some(w) = extract_paren_arg(style, "width")
        .or_else(|| extract_paren_arg(style, "lwidth"))
        .and_then(parse_stata_width)
    {
        line.width = Some(w);
        changed = true;
    }
    changed
}

fn apply_text_style_tokens(item: &mut GrEditText, style: &str) -> bool {
    let mut changed = false;
    if let Some(col) = extract_paren_arg(style, "color")
        .or_else(|| extract_paren_arg(style, "tcolor"))
        .and_then(resolve_stata_color)
    {
        item.color = Some(col);
        changed = true;
    }
    if let Some(sz) = extract_paren_arg(style, "size").and_then(parse_stata_text_size) {
        item.size = Some(sz);
        changed = true;
    }
    if let Some(j) =
        extract_paren_arg(style, "justification").or_else(|| extract_paren_arg(style, "horizontal"))
    {
        let anchor = match j.trim().to_ascii_lowercase().as_str() {
            "left" => Some("start"),
            "center" | "centre" => Some("middle"),
            "right" => Some("end"),
            _ => None,
        };
        if let Some(a) = anchor {
            item.anchor = Some(a.to_string());
            changed = true;
        }
    }
    changed
}

pub(crate) fn parse_stata_width(raw: &str) -> Option<f64> {
    let s = raw.trim().to_ascii_lowercase();
    if let Ok(v) = s.parse::<f64>()
        && v.is_finite()
        && v > 0.0
    {
        return Some((v * 1.5).clamp(0.5, 10.0));
    }
    Some(match s.as_str() {
        "vvthin" | "vthin" => 0.75,
        "thin" => 1.0,
        "medthin" => 1.25,
        "medium" => 1.5,
        "medthick" => 2.0,
        "thick" => 2.5,
        "vthick" => 3.5,
        "vvthick" | "vvvthick" => 4.5,
        _ => return None,
    })
}

fn parse_stata_text_size(raw: &str) -> Option<f64> {
    let s = raw.trim().to_ascii_lowercase();
    if let Ok(v) = s.parse::<f64>()
        && v.is_finite()
        && v > 0.0
    {
        return Some(v.clamp(6.0, 36.0));
    }
    Some(match s.as_str() {
        "tiny" | "vsmall" => 8.0,
        "small" => 9.5,
        "medsmall" => 10.5,
        "medium" => 11.5,
        "medlarge" => 13.0,
        "large" => 15.0,
        "vlarge" => 18.0,
        "huge" | "vhuge" => 22.0,
        _ => return None,
    })
}

fn line_dasharray(pattern: Option<&str>) -> &'static str {
    match pattern {
        Some("dash" | "longdash") => " stroke-dasharray=\"6 3\"",
        Some("shortdash") => " stroke-dasharray=\"3 2\"",
        Some("dot") => " stroke-dasharray=\"1.5 2.5\"",
        Some("dash_dot" | "longdash_dot") => " stroke-dasharray=\"6 2.5 1.5 2.5\"",
        _ => "",
    }
}

/// Emit `<g class="rs-gr-edit">...</g>` for `gr_edit` `.AddLine` and `.AddText` / `.AddTextBox`
/// annotations inside `render_with_layout`.
pub(super) fn write_gr_edit_annotations(out: &mut String, spec: &PlotSpec, layout: &Layout) {
    let lines = read_lines_meta(spec);
    let texts = read_texts_meta(spec);
    if lines.is_empty() && texts.iter().all(|t| t.text.is_empty()) {
        return;
    }
    let Some(f) = layout.frames.first() else {
        return;
    };
    let mut s = String::new();
    for line in &lines {
        let x1 = layout.xs(line.x1, f);
        let y1 = layout.ys(line.y1, f);
        let x2 = layout.xs(line.x2, f);
        let y2 = layout.ys(line.y2, f);
        if !(x1.is_finite() && y1.is_finite() && x2.is_finite() && y2.is_finite()) {
            continue;
        }
        let stroke = line.color.as_deref().unwrap_or(INK);
        let width = line.width.unwrap_or(1.5);
        let dash = line_dasharray(line.pattern.as_deref());
        let _ = write!(
            s,
            "<line class=\"rs-gr-edit-line\" x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" \
             stroke=\"{stroke}\" stroke-width=\"{}\"{dash}/>",
            c(x1),
            c(y1),
            c(x2),
            c(y2),
            c(width)
        );
    }
    for item in &texts {
        if item.text.is_empty() {
            continue;
        }
        let x = layout.xs(item.x, f);
        let y = layout.ys(item.y, f);
        if !(x.is_finite() && y.is_finite()) {
            continue;
        }
        let fill = item.color.as_deref().unwrap_or(INK);
        let size = item.size.unwrap_or(11.0);
        let anchor = item.anchor.as_deref().unwrap_or("start");
        for (li, text_line) in item.text.lines().enumerate() {
            let ly = y + (li as f64) * (size + 3.0);
            let _ = write!(
                s,
                "<text class=\"rs-gr-edit-text\" x=\"{}\" y=\"{}\" text-anchor=\"{anchor}\" \
                 font-size=\"{}\" fill=\"{fill}\">{}</text>",
                c(x),
                c(ly),
                c(size),
                esc(text_line)
            );
        }
    }
    if !s.is_empty() {
        let _ = writeln!(out, "<g class=\"rs-gr-edit\">{s}</g>");
    }
}

/// For `COMPOSITE` (`graph combine` / `grc1leg`) graphs whose SVG is pre-assembled, update any
/// top-level title/subtitle/note edits and splice `gr_edit` lines/text right before `</svg>` using
/// `0..100` canvas coordinates (leaving child subplots' `<g class="rs-gr-edit">` intact).
fn splice_composite_gr_edit_svg(spec: &mut PlotSpec) {
    let lines = read_lines_meta(spec);
    let texts = read_texts_meta(spec);
    let new_title = spec.title.clone();
    let new_subtitle = spec.subtitle.clone();
    let new_note = spec.note.clone();
    let Some(svg) = spec.svg.as_mut() else {
        return;
    };

    // Update composite-level `<title>...</title>` and outer `<g class="rs-text">...</g>`
    // title/subtitle/note elements without touching child subplots.
    if let Some(t) = &new_title
        && let Some(ts) = svg.find("<title>")
        && let Some(te_rel) = svg[ts..].find("</title>")
    {
        let flat = t.replace('\n', " ");
        svg.replace_range(
            ts..ts + te_rel + "</title>".len(),
            &format!("<title>{}</title>", esc(&flat)),
        );
    }
    if let Some(outer_start) = svg.rfind("<g class=\"rs-text\">")
        && let Some(outer_end_rel) = svg[outer_start..].find("</g>")
    {
        let outer_end = outer_start + outer_end_rel + "</g>".len();
        let inner = &svg[outer_start + "<g class=\"rs-text\">".len()..outer_start + outer_end_rel];
        // Preserve any non-title/subtitle/note text elements if present, then re-emit current
        // composite title/subtitle/note cleanly.
        let mut rebuilt = String::new();
        let mut y = 16.0f64;
        if let Some(t) = &new_title {
            for line in t.split('\n') {
                let _ = write!(
                    rebuilt,
                    "<text x=\"16\" y=\"{}\" font-size=\"15\" font-weight=\"700\" fill=\"{INK}\" \
                     class=\"rs-title\">{}</text>",
                    c(y + 15.0),
                    esc(line)
                );
                y += 19.0;
            }
        }
        if let Some(st) = &new_subtitle {
            if y > 16.0 {
                y += 4.0;
            }
            for line in st.split('\n') {
                let _ = write!(
                    rebuilt,
                    "<text x=\"16\" y=\"{}\" font-size=\"12\" fill=\"#4b5563\" \
                     class=\"rs-subtitle\">{}</text>",
                    c(y + 12.0),
                    esc(line)
                );
                y += 16.0;
            }
        }
        if let Some(nt) = &new_note {
            let h = extract_svg_height(svg).unwrap_or(super::CANVAS_H);
            let mut ny = (h - 14.0).max(y + 16.0);
            for line in nt.split('\n') {
                let _ = write!(
                    rebuilt,
                    "<text x=\"16\" y=\"{}\" font-size=\"11\" fill=\"#6b7280\" \
                     class=\"rs-note\">{}</text>",
                    c(ny),
                    esc(line)
                );
                ny += 15.0;
            }
        }
        // Only replace the outer `<g class="rs-text">` when it already had title/subtitle/note
        // tags or we now have one to emit.
        if inner.contains("class=\"rs-title\"")
            || inner.contains("class=\"rs-subtitle\"")
            || inner.contains("class=\"rs-note\"")
            || !rebuilt.is_empty()
        {
            svg.replace_range(
                outer_start..outer_end,
                &format!("<g class=\"rs-text\">{rebuilt}</g>"),
            );
        }
    }

    // Strip ONLY previously spliced composite-level `<g class="rs-gr-edit-composite">...</g>`,
    // preserving every child subplot's `<g class="rs-gr-edit">...</g>`.
    if let Some(start) = svg.find("<g class=\"rs-gr-edit-composite\">")
        && let Some(rel_end) = svg[start..].find("</g>")
    {
        let end = start + rel_end + "</g>".len();
        svg.replace_range(start..end, "");
    }
    if lines.is_empty() && texts.iter().all(|t| t.text.is_empty()) {
        return;
    }
    let w = super::CANVAS_W;
    let h = extract_svg_height(svg).unwrap_or(super::CANVAS_H);
    let map_x = |vx: f64| (vx / 100.0).clamp(0.0, 1.0) * w;
    let map_y = |vy: f64| (1.0 - (vy / 100.0).clamp(0.0, 1.0)) * h;
    let mut s = String::new();
    for line in &lines {
        let stroke = line.color.as_deref().unwrap_or(INK);
        let width = line.width.unwrap_or(1.5);
        let dash = line_dasharray(line.pattern.as_deref());
        let _ = write!(
            s,
            "<line class=\"rs-gr-edit-line\" x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" \
             stroke=\"{stroke}\" stroke-width=\"{}\"{dash}/>",
            c(map_x(line.x1)),
            c(map_y(line.y1)),
            c(map_x(line.x2)),
            c(map_y(line.y2)),
            c(width)
        );
    }
    for item in &texts {
        if item.text.is_empty() {
            continue;
        }
        let fill = item.color.as_deref().unwrap_or(INK);
        let size = item.size.unwrap_or(11.0);
        let anchor = item.anchor.as_deref().unwrap_or("start");
        let x = map_x(item.x);
        let y = map_y(item.y);
        for (li, text_line) in item.text.lines().enumerate() {
            let ly = y + (li as f64) * (size + 3.0);
            let _ = write!(
                s,
                "<text class=\"rs-gr-edit-text\" x=\"{}\" y=\"{}\" text-anchor=\"{anchor}\" \
                 font-size=\"{}\" fill=\"{fill}\">{}</text>",
                c(x),
                c(ly),
                c(size),
                esc(text_line)
            );
        }
    }
    if !s.is_empty()
        && let Some(pos) = svg.rfind("</svg>")
    {
        svg.insert_str(pos, &format!("<g class=\"rs-gr-edit-composite\">{s}</g>\n"));
    }
}

fn extract_svg_height(svg: &str) -> Option<f64> {
    let needle = "height=\"";
    let start = svg.find(needle)? + needle.len();
    let end = svg[start..].find('"')?;
    svg[start..start + end]
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
}
