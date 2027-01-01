//! Pure-Rust `stepwise` prefix command (`stepwise [, pr(#) pe(#) lockterm1 forward hierarchical lr]: cmd ...`),
//! black-box verified against StataNow/SE 19.5.

use crate::commands::{extract_if_in, parse_options, split_options};
use crate::estimation::bootstrap::find_top_level;
use crate::estimation::sample::{WeightKind, WeightSpec, extract_weight_clause_with_default};
use crate::session::{SessionError, StataScalar, StataSession};

/// Expand a single unparenthesized predictor token in `stepwise` on the exact estimation sample:
/// - Plain varlist ranges/wildcards (`x1-x3`, `x?`) expand into separate single-variable terms.
/// - Factor / interaction specifications (`i.g`, `ib2.g`, `i.g#c.x1`, `i.g##c.x3`) expand via
///   Rustata's canonical design-matrix expander into separate non-base, non-omitted column terms
///   using the exact `depvar`, `if`, `in`, and weight sample, matching black-box StataNow/SE 19.5.
fn expand_unparenthesized_token(
    session: &StataSession,
    tok: &str,
    depvar: &str,
    if_expr: Option<&str>,
    in_range: Option<&crate::commands::InRange>,
    weight: Option<&crate::estimation::sample::WeightSpec>,
) -> Result<Vec<Vec<String>>, SessionError> {
    let ds = session.dataset();
    if !tok.contains('.') && !tok.contains('#') {
        let resolved = crate::commands::resolve_varlist(ds, tok, false)?;
        return Ok(resolved.into_iter().map(|v| vec![v]).collect());
    }
    if !crate::estimation::factor::has_timeseries_operator(tok) {
        let expanded_wc = crate::estimation::factor::expand_plain_wildcards(ds, tok)
            .unwrap_or_else(|_| tok.to_string());
        if let Ok(parsed) = crate::estimation::factor::parse_factor_varlist(&expanded_wc) {
            let mut req_vars = parsed.referenced_variables();
            if let Ok(dep_res) = crate::commands::resolve_varlist(ds, depvar, false) {
                for dv in dep_res {
                    if !req_vars.contains(&dv) {
                        req_vars.push(dv);
                    }
                }
            }
            let role_spec = crate::estimation::sample::SampleRoleSpec {
                required_numeric_vars: req_vars,
                if_expr: if_expr.map(str::to_string),
                in_range: in_range.cloned(),
                weight: weight.cloned(),
                ..Default::default()
            };
            if let Ok(sample) =
                crate::estimation::sample::build_estimation_sample(session, &role_spec)
                && let Ok(expanded) = crate::estimation::factor::expand_design_matrix_of_regress(
                    ds, &sample, &parsed, false,
                )
            {
                let mut out = Vec::new();
                for col in &expanded.spec.columns {
                    if !col.is_base && !col.is_omitted && col.stripe.1 != "_cons" {
                        out.push(vec![col.stripe.1.clone()]);
                    }
                }
                if !out.is_empty() {
                    return Ok(out);
                }
            }
        }
    }
    Ok(vec![vec![tok.to_string()]])
}

type ColIdentityKey = Vec<(Option<i64>, String)>;

/// Build a canonical sorted `(Option<level>, varname)` identity key from `FittedComponent`s.
fn components_key(components: &[crate::estimation::factor::FittedComponent]) -> ColIdentityKey {
    let mut parts: Vec<(Option<i64>, String)> = Vec::with_capacity(components.len());
    for comp in components {
        match comp {
            crate::estimation::factor::FittedComponent::Continuous { var, .. } => {
                parts.push((None, var.clone()));
            }
            crate::estimation::factor::FittedComponent::FactorLevel { var, level, .. } => {
                parts.push((Some(*level), var.clone()));
            }
            crate::estimation::factor::FittedComponent::Constant => {}
        }
    }
    parts.sort();
    parts
}

/// Inspect raw tokens of one stepwise item to identify factor variables with wildcard factor
/// interactions (`i.g#...`, `ib2.g#...`), explicit `bn.`/`ibn.` markers, or explicit `b.` inside
/// an interaction (`1b.g#...`).
fn scan_item_raw_factor_flags(
    ds: &crate::dataset::StataDataset,
    toks: &[String],
) -> (
    std::collections::HashSet<String>,
    std::collections::HashSet<String>,
    std::collections::HashSet<String>,
) {
    let mut wildcard_int_vars = std::collections::HashSet::new();
    let mut explicit_bn_vars = std::collections::HashSet::new();
    let mut explicit_b_int_vars = std::collections::HashSet::new();
    for tok in toks {
        let is_int = tok.contains('#');
        for piece in tok.split('#') {
            let piece = piece.trim();
            if piece.is_empty() {
                continue;
            }
            let Some((pref, vraw)) = piece.rsplit_once('.') else {
                continue;
            };
            let pl = pref.to_ascii_lowercase();
            let vclean = vraw.trim_matches(|c| c == '(' || c == ')');
            let resolved_list = crate::commands::resolve_varlist(ds, vclean, false)
                .unwrap_or_else(|_| vec![vclean.to_string()]);
            for var in resolved_list {
                if pl.ends_with("bn") || pl == "ibn" {
                    explicit_bn_vars.insert(var.clone());
                }
                if is_int {
                    let is_cont = pl == "c" || pl == "co";
                    let is_concrete_num = pl
                        .strip_suffix("bno")
                        .or_else(|| pl.strip_suffix("bn"))
                        .or_else(|| pl.strip_suffix("bo"))
                        .or_else(|| pl.strip_suffix('b'))
                        .or_else(|| pl.strip_suffix('o'))
                        .unwrap_or(&pl)
                        .parse::<i64>()
                        .is_ok();
                    if !is_cont && !is_concrete_num {
                        wildcard_int_vars.insert(var.clone());
                    }
                    if pl.ends_with('b') || pl.starts_with("ib") || pl.starts_with('b') {
                        explicit_b_int_vars.insert(var);
                    }
                }
            }
        }
    }
    (wildcard_int_vars, explicit_bn_vars, explicit_b_int_vars)
}

/// Format a Stage-1 column stripe for downstream `stepwise` Stage-2 / `regress` consumption,
/// mirroring `fvexpand`: keep explicit/wildcard base and `bn.` markers while stripping synthetic
/// auto-`b.` / auto-`bn.` from pure concrete single-level interactions (`1.g#c.z 2.g#c.z`,
/// `1.g 2.g 1.g##c.z`).
fn format_stage1_stripe(
    col: &crate::estimation::factor::FittedColumnSpec,
    wildcard_int_vars: &std::collections::HashSet<String>,
    explicit_bn_vars: &std::collections::HashSet<String>,
    explicit_b_int_vars: &std::collections::HashSet<String>,
) -> String {
    if col.components.len() <= 1 {
        return col.stripe.1.clone();
    }
    let mut pieces = Vec::with_capacity(col.components.len());
    for comp in &col.components {
        match comp {
            crate::estimation::factor::FittedComponent::Continuous { var, omitted_tag } => {
                if *omitted_tag {
                    pieces.push(format!("co.{var}"));
                } else {
                    pieces.push(format!("c.{var}"));
                }
            }
            crate::estimation::factor::FittedComponent::FactorLevel { var, level, tag } => {
                let suffix = match tag {
                    crate::estimation::factor::LevelTag::Base => {
                        if wildcard_int_vars.contains(var) || explicit_b_int_vars.contains(var) {
                            "b"
                        } else {
                            ""
                        }
                    }
                    crate::estimation::factor::LevelTag::BaseNone => {
                        if explicit_bn_vars.contains(var) {
                            "bn"
                        } else {
                            ""
                        }
                    }
                    crate::estimation::factor::LevelTag::Omitted => "o",
                    crate::estimation::factor::LevelTag::Normal => "",
                };
                pieces.push(format!("{level}{suffix}.{var}"));
            }
            crate::estimation::factor::FittedComponent::Constant => {}
        }
    }
    pieces.join("#")
}

/// Parse RHS predictor list into Stata `stepwise` terms, preserving parenthesized grouped terms
/// like `(arm rcode2 rcode3 rcode4)` or `(i.g)` as single atomic terms while expanding every
/// item through Rustata's canonical `factor::expand_design_matrix` in two stages:
/// 1. Per-item expansion (mirroring Stata's per-term `fvexpand` so `(1.g 2.g)` establishes `1b.g`
///    and drops `1.g`, whereas unparenthesized `1.g 2.g` or `(1.g) (2.g)` stay separate).
/// 2. Full-model expansion over all Stage-1 stripes so cross-term base conflicts (`(1.h 2.h)`
///    with `(0.h 3.h)` or `(1.g 2.g)` with `(i.g#c.z)`) return `r(198)`, duplicate continuous
///    predictors (`x (x z)`, `x (i.g##c.x)`, `(1.g##c.z 2.g##c.z)`) are removed, and cross-term
///    structural base omissions (`(1.g 2.g) 1.g`, `x (c.x#i.g)`) are stripped before stepwise
///    selection, matching black-box StataNow/SE 19.5.
#[allow(clippy::too_many_lines)]
fn parse_stepwise_terms(
    session: &StataSession,
    rhs: &str,
    depvar: &str,
    if_expr: Option<&str>,
    in_range: Option<&crate::commands::InRange>,
    weight: Option<&crate::estimation::sample::WeightSpec>,
) -> Result<Vec<Vec<String>>, SessionError> {
    let mut raw_items: Vec<(bool, Vec<String>)> = Vec::new();
    let bytes = rhs.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'(' {
            let start = i + 1;
            let mut depth = 1usize;
            i += 1;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'(' {
                    depth += 1;
                } else if bytes[i] == b')' {
                    depth -= 1;
                }
                i += 1;
            }
            if depth != 0 {
                return Err(SessionError::syntax("stepwise: unmatched `(` in term list"));
            }
            let inside = rhs[start..i - 1].trim();
            let toks: Vec<String> = inside.split_whitespace().map(str::to_string).collect();
            if !toks.is_empty() {
                raw_items.push((true, toks));
            }
        } else {
            let start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'(' {
                i += 1;
            }
            let tok = rhs[start..i].trim();
            if !tok.is_empty() {
                raw_items.push((false, vec![tok.to_string()]));
            }
        }
    }

    let ds = session.dataset();
    let had_raw_items = !raw_items.is_empty();

    // Build a common estimation sample covering depvar and all referenced non-timeseries vars.
    let mut all_req_vars: Vec<String> = Vec::new();
    if let Ok(dep_res) = crate::commands::resolve_varlist(ds, depvar, false) {
        for dv in dep_res {
            if !all_req_vars.contains(&dv) {
                all_req_vars.push(dv);
            }
        }
    }
    for (_, toks) in &raw_items {
        for t in toks {
            if !crate::estimation::factor::has_timeseries_operator(t) {
                let expanded = crate::estimation::factor::expand_plain_wildcards(ds, t)
                    .unwrap_or_else(|_| t.clone());
                if let Ok(parsed) = crate::estimation::factor::parse_factor_varlist(&expanded) {
                    for rv in parsed.referenced_variables() {
                        if !all_req_vars.contains(&rv) {
                            all_req_vars.push(rv);
                        }
                    }
                }
            }
        }
    }
    let common_sample = {
        let role_spec = crate::estimation::sample::SampleRoleSpec {
            required_numeric_vars: all_req_vars,
            if_expr: if_expr.map(str::to_string),
            in_range: in_range.cloned(),
            weight: weight.cloned(),
            ..Default::default()
        };
        crate::estimation::sample::build_estimation_sample(session, &role_spec).ok()
    };

    struct Stage1Col {
        key: Option<Vec<(Option<i64>, String)>>,
        stripe: String,
        active: bool,
    }
    struct Stage1Item {
        is_grouped: bool,
        cols: Vec<Stage1Col>,
    }

    let mut stage1_items: Vec<Stage1Item> = Vec::new();
    let mut dup_cont_vars: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut vars_with_stage1_base: std::collections::HashSet<String> =
        std::collections::HashSet::new();

    for (is_grouped, toks) in raw_items {
        if !is_grouped && toks.len() == 1 && !toks[0].contains('.') && !toks[0].contains('#') {
            let resolved = crate::commands::resolve_varlist(ds, &toks[0], false)?;
            for v in resolved {
                stage1_items.push(Stage1Item {
                    is_grouped: false,
                    cols: vec![Stage1Col {
                        key: Some(vec![(None, v.clone())]),
                        stripe: v,
                        active: true,
                    }],
                });
            }
            continue;
        }
        let has_ts = toks
            .iter()
            .any(|t| crate::estimation::factor::has_timeseries_operator(t));
        if has_ts || common_sample.is_none() {
            if is_grouped {
                let mut cols = Vec::new();
                for tok in &toks {
                    for exp in expand_unparenthesized_token(
                        session, tok, depvar, if_expr, in_range, weight,
                    )? {
                        for c in exp {
                            cols.push(Stage1Col {
                                key: None,
                                stripe: c,
                                active: true,
                            });
                        }
                    }
                }
                stage1_items.push(Stage1Item {
                    is_grouped: true,
                    cols,
                });
            } else {
                for tok in &toks {
                    for exp in expand_unparenthesized_token(
                        session, tok, depvar, if_expr, in_range, weight,
                    )? {
                        stage1_items.push(Stage1Item {
                            is_grouped: false,
                            cols: exp
                                .into_iter()
                                .map(|c| Stage1Col {
                                    key: None,
                                    stripe: c,
                                    active: true,
                                })
                                .collect(),
                        });
                    }
                }
            }
            continue;
        }

        let sample = common_sample.as_ref().expect("checked above");
        let (wc_int_vars, exp_bn_vars, exp_b_int_vars) = scan_item_raw_factor_flags(ds, &toks);
        let item_rhs = toks
            .iter()
            .map(|t| {
                crate::estimation::factor::expand_plain_wildcards(ds, t)
                    .unwrap_or_else(|_| t.clone())
            })
            .collect::<Vec<_>>()
            .join(" ");
        let parsed = crate::estimation::factor::parse_factor_varlist(&item_rhs)?;
        let expanded =
            crate::estimation::factor::expand_design_matrix_of_regress(ds, sample, &parsed, false)?;

        for col in &expanded.spec.columns {
            if col.is_duplicate
                && col.components.len() == 1
                && let crate::estimation::factor::FittedComponent::Continuous { var, .. } =
                    &col.components[0]
            {
                dup_cont_vars.insert(var.clone());
            }
        }

        let mut cols: Vec<Stage1Col> = Vec::new();
        for col in &expanded.spec.columns {
            if col.is_duplicate || col.stripe.1 == "_cons" {
                continue;
            }
            for comp in &col.components {
                if let crate::estimation::factor::FittedComponent::FactorLevel {
                    var,
                    tag: crate::estimation::factor::LevelTag::Base,
                    ..
                } = comp
                {
                    // Record any factor var whose Stage-1 expansion declared a base level
                    // (standalone `1b.g` or wildcard/explicit interaction `0b.g#c.z`).
                    if col.components.len() == 1
                        || wc_int_vars.contains(var)
                        || exp_b_int_vars.contains(var)
                    {
                        vars_with_stage1_base.insert(var.clone());
                    }
                }
            }
            let stripe = format_stage1_stripe(col, &wc_int_vars, &exp_bn_vars, &exp_b_int_vars);
            let active = !col.is_base && !col.is_omitted;
            cols.push(Stage1Col {
                key: Some(components_key(&col.components)),
                stripe,
                active,
            });
        }
        stage1_items.push(Stage1Item { is_grouped, cols });
    }

    // Stage 2: expand all non-timeseries Stage-1 stripes together as one full model so:
    // - Cross-term conflicting bases (`(1.h 2.h) (0.h 3.h)`, `(1.g 2.g) (i.g#c.z)`) return r(198).
    // - Duplicate plain continuous predictors across terms (`x (x z)`, `x (i.g##c.x)`) are flagged.
    // - Cross-term base/omitted cells (`(1.g 2.g) 1.g`, `x (c.x#i.g)`) are excluded.
    // Standalone single-level factors that had NO Stage-1 base in any item (e.g. `1.g 2.g` or
    // `(1.g) (2.g)`) receive `bn.` on their first Stage-2 token so Stage 2 does not synthesize a
    // spurious implicit base across separate items.
    let mut stage2_active_keys: Option<std::collections::HashSet<ColIdentityKey>> = None;
    if let Some(sample) = &common_sample {
        let mut stage2_toks: Vec<String> = Vec::new();
        let mut emitted_stage2_bn: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        for item in &stage1_items {
            for col in &item.cols {
                let Some(ref key) = col.key else {
                    continue;
                };
                if !col.active && col.stripe.contains('#') {
                    // Skip already-omitted interaction columns like `1b.g#co.z` from Stage 2.
                    continue;
                }
                if key.len() == 1
                    && let (Some(lvl), var) = &key[0]
                    && col.active
                    && !vars_with_stage1_base.contains(var)
                    && !col.stripe.contains("bn.")
                    && emitted_stage2_bn.insert(var.clone())
                {
                    stage2_toks.push(format!("{lvl}bn.{var}"));
                } else {
                    stage2_toks.push(col.stripe.clone());
                }
            }
        }
        let stage2_rhs = stage2_toks.join(" ");
        if !stage2_rhs.is_empty() {
            let parsed = crate::estimation::factor::parse_factor_varlist(&stage2_rhs)?;
            let expanded = crate::estimation::factor::expand_design_matrix_of_regress(
                ds, sample, &parsed, true,
            )?;
            for col in &expanded.spec.columns {
                if col.is_duplicate
                    && col.components.len() == 1
                    && let crate::estimation::factor::FittedComponent::Continuous { var, .. } =
                        &col.components[0]
                {
                    dup_cont_vars.insert(var.clone());
                }
            }
            let mut active_set = std::collections::HashSet::new();
            for col in &expanded.spec.columns {
                if !col.is_base && !col.is_omitted && !col.is_duplicate && col.stripe.1 != "_cons" {
                    if col.components.len() == 1
                        && let crate::estimation::factor::FittedComponent::Continuous {
                            var, ..
                        } = &col.components[0]
                        && dup_cont_vars.contains(var)
                    {
                        continue;
                    }
                    active_set.insert(components_key(&col.components));
                }
            }
            stage2_active_keys = Some(active_set);
        }
    }

    let mut terms: Vec<Vec<String>> = Vec::new();
    let mut claimed_keys: std::collections::HashSet<Vec<(Option<i64>, String)>> =
        std::collections::HashSet::new();
    for item in stage1_items {
        let mut kept: Vec<String> = Vec::new();
        for col in item.cols {
            if !col.active {
                continue;
            }
            if let Some(key) = col.key {
                if key.len() == 1 && key[0].0.is_none() && dup_cont_vars.contains(&key[0].1) {
                    continue;
                }
                if let Some(ref allowed) = stage2_active_keys
                    && !allowed.contains(&key)
                {
                    continue;
                }
                if !claimed_keys.insert(key) {
                    continue;
                }
            }
            kept.push(col.stripe);
        }
        if item.is_grouped {
            if !kept.is_empty() {
                terms.push(kept);
            }
        } else {
            for col in kept {
                terms.push(vec![col]);
            }
        }
    }

    if had_raw_items && terms.is_empty() && !dup_cont_vars.is_empty() {
        return Err(SessionError::runtime(
            302,
            "all predictors dropped due to collinearity",
        ));
    }
    Ok(terms)
}

/// Check whether `cmd_word` (allowing standard Stata abbreviations) is an estimation command
/// supported by `stepwise` (black-box StataNow/SE 19.5 rejects non-estimators such as `drop`
/// with `r(199)` before executing them).
fn is_stepwise_supported_estimator(cmd_word: &str) -> bool {
    let l = cmd_word.to_ascii_lowercase();
    let is_abbrev = |full: &str, min_len: usize| l.len() >= min_len && full.starts_with(&l);
    is_abbrev("regress", 3)
        || is_abbrev("logit", 4)
        || l == "logistic"
        || is_abbrev("probit", 4)
        || l == "cloglog"
        || is_abbrev("poisson", 4)
        || l == "nbreg"
        || l == "gnbreg"
        || l == "glm"
        || l == "ologit"
        || l == "oprobit"
        || l == "qreg"
        || l == "iqreg"
        || l == "sqreg"
        || l == "bsqreg"
        || l == "rreg"
        || l == "tobit"
        || l == "cnreg"
        || l == "intreg"
        || l == "truncreg"
        || l == "cnsreg"
        || l == "stcox"
        || l == "streg"
        || l == "stcrreg"
        || l == "clogit"
        || l == "scobit"
        || l == "betareg"
        || l == "fracreg"
        || l == "tpoisson"
        || l == "tnbreg"
        || l == "zip"
        || l == "zinb"
}

/// Extract the normalized variable-name signature of a factor/continuous term (e.g. `i.g` ->
/// `["g"]`, `c.x#i.g` -> `["g", "x"]`, `2.g#c.x` -> `["g", "x"]`), plus whether any piece marks a
/// base (`b.`) or omitted (`o.`) column.
fn term_var_signature(dataset: &crate::dataset::StataDataset, raw: &str) -> (Vec<String>, bool) {
    let mut vars = Vec::new();
    let mut is_base_or_omitted = false;
    for piece in raw.split('#') {
        let piece = piece.trim();
        if piece.is_empty() {
            continue;
        }
        let (pref_opt, vraw) = match piece.rsplit_once('.') {
            Some((p, v)) => (Some(p), v),
            None => (None, piece),
        };
        if let Some(p) = pref_opt {
            let pl = p.to_ascii_lowercase();
            // Detect Stata base/omitted markers (`1b.g`, `o.x`, `2o.g`, `1bno.g`, `b.g`),
            // while keeping `1bn.g` active (explicit no-base).
            if pl == "o" || pl == "b" || pl.ends_with('o') || pl.ends_with('b') {
                is_base_or_omitted = true;
            }
        }
        let resolved = crate::commands::resolve_varlist(dataset, vraw, false)
            .ok()
            .and_then(|mut v| v.pop())
            .unwrap_or_else(|| vraw.to_string());
        vars.push(resolved);
    }
    vars.sort();
    (vars, is_base_or_omitted)
}

/// Parse a concrete (non-wildcard) factor/interaction stripe such as `0bn.g#c.z`, `0.g#c.z`,
/// `1.g`, or `c.x#c.x` into a normalized sorted list of `(Option<i64>, varname)` components.
/// Returns `None` for wildcard operators (`i.g`, `ib2.g`, `i.g##c.z`) or base/omitted stripes.
fn normalize_concrete_stripe(
    dataset: &crate::dataset::StataDataset,
    raw: &str,
) -> Option<Vec<(Option<i64>, String)>> {
    if raw.contains("##") {
        return None;
    }
    let mut parts: Vec<(Option<i64>, String)> = Vec::new();
    for piece in raw.split('#') {
        let piece = piece.trim();
        if piece.is_empty() {
            return None;
        }
        let (lvl_opt, vraw) = match piece.rsplit_once('.') {
            Some((pref, v)) => {
                let pl = pref.to_ascii_lowercase();
                if pl == "c" {
                    (None, v)
                } else if pl == "o"
                    || pl.ends_with('o')
                    || (!raw.contains('#') && (pl == "b" || pl.ends_with('b')))
                {
                    return None;
                } else {
                    let digits = pl
                        .strip_suffix("bn")
                        .or_else(|| pl.strip_suffix('b'))
                        .unwrap_or(&pl);
                    let lvl = digits.parse::<i64>().ok()?;
                    (Some(lvl), v)
                }
            }
            None => (None, piece),
        };
        let resolved = crate::commands::resolve_varlist(dataset, vraw, false)
            .ok()
            .and_then(|mut v| v.pop())
            .unwrap_or_else(|| vraw.to_string());
        parts.push((lvl_opt, resolved));
    }
    parts.sort();
    Some(parts)
}

/// Expand a stepwise term's tokens into the concrete active (non-base, non-omitted) column names
/// from the currently active `e(b)` matrix so joint Wald tests handle `i.g`, `ib2.g`, `fvset`,
/// and interactions accurately.
fn expand_term_test_cols(session: &StataSession, vars: &[String]) -> Vec<String> {
    let Some(b_mat) = session.e_returns().get_matrix("b") else {
        return vars.to_vec();
    };
    let ds = session.dataset();
    let first_eq = b_mat
        .col_stripes
        .first()
        .map(|(eq, _)| eq.as_str())
        .unwrap_or("");
    let mut matched = Vec::new();
    for tok in vars {
        let is_fv_or_int = tok.contains('.') || tok.contains('#');
        if !is_fv_or_int {
            let resolved_list = crate::commands::resolve_varlist(ds, tok, false)
                .unwrap_or_else(|_| vec![tok.clone()]);
            for resolved in resolved_list {
                for (eq, col) in &b_mat.col_stripes {
                    if eq != first_eq {
                        continue;
                    }
                    if col == &resolved {
                        matched.push(col.clone());
                    }
                }
            }
        } else if let Some(want_norm) = normalize_concrete_stripe(ds, tok) {
            // Concrete single-cell factor or interaction token (e.g. `0.g#c.z`, `0bn.g#c.z`,
            // `1.g`, `c.x1#c.x1`): match ONLY the exact corresponding active column in `e(b)`
            // (never fall through to wildcard variable-signature matching!).
            for (eq, col) in &b_mat.col_stripes {
                if eq != first_eq || col == "_cons" {
                    continue;
                }
                if normalize_concrete_stripe(ds, col).as_ref() == Some(&want_norm) {
                    matched.push(col.clone());
                }
            }
        } else {
            // Wildcard `##`, `#`, or `i.var` matches all active columns with its variable signature.
            let sub_specs: Vec<Vec<String>> = if tok.contains("##") {
                let parts: Vec<&str> = tok.split("##").collect();
                let mut sigs = Vec::new();
                for p in &parts {
                    sigs.push(term_var_signature(ds, p).0);
                }
                sigs.push(term_var_signature(ds, &tok.replace("##", "#")).0);
                sigs
            } else {
                vec![term_var_signature(ds, tok).0]
            };
            for (eq, col) in &b_mat.col_stripes {
                if eq != first_eq || col == "_cons" {
                    continue;
                }
                let (col_sig, base_or_omit) = term_var_signature(ds, col);
                if !base_or_omit && sub_specs.iter().any(|s| s == &col_sig) {
                    matched.push(col.clone());
                }
            }
        }
    }
    matched
}

/// Evaluate the joint Wald p-value of a term's variables against the currently active estimation.
fn term_wald_pvalue(
    session: &mut StataSession,
    vars: &[String],
) -> Result<Option<f64>, SessionError> {
    let cols = expand_term_test_cols(session, vars);
    if cols.is_empty() {
        // Every column of this term was omitted due to collinearity -> eligible for removal (p = 1.0).
        return Ok(Some(1.0));
    }
    let prev_out = session.output_enabled();
    session.set_output_enabled(false);
    let expr = cols.join(" ");
    let res = crate::estimation::postest::exec_test(session, &expr);
    session.set_output_enabled(prev_out);
    res?;
    Ok(match session.r_returns().get_scalar("p") {
        Some(StataScalar::Float(v)) if v.is_finite() => Some(*v),
        _ => None,
    })
}

fn collect_interaction_base_vars<'a>(
    terms: &'a [Vec<String>],
    selected: &[usize],
) -> std::collections::HashSet<&'a str> {
    let mut out = std::collections::HashSet::new();
    for &idx in selected {
        for v in &terms[idx] {
            if v.contains('#') {
                for atom in v.split('#') {
                    if let Some((lhs, var)) = atom.rsplit_once('.')
                        && !var.is_empty()
                    {
                        let ll = lhs.to_ascii_lowercase();
                        if (ll.ends_with('b') && !ll.ends_with("bn"))
                            || (ll.starts_with("ib") && !ll.starts_with("ibn"))
                        {
                            out.insert(var);
                        }
                    }
                }
            }
        }
    }
    out
}

/// Run the inner estimation command quietly with `selected_terms`, returning whether it succeeded.
#[allow(clippy::too_many_arguments)]
fn run_stepwise_fit(
    session: &mut StataSession,
    cmd_word: &str,
    depvar: &str,
    terms: &[Vec<String>],
    selected: &[usize],
    weight_clause: Option<&str>,
    if_expr: Option<&str>,
    in_clause: Option<&str>,
    cmd_opts: &str,
    quiet: bool,
) -> Result<(), SessionError> {
    // Black-box Stata 19.5: when stepwise splits `i.g` into individual level terms (`1.g`, `2.g`)
    // and 2+ levels of the same variable are active in a fit, mark the first as `1bn.g` so all
    // selected levels stay active against the dropped reference level (`x1 x2 1bn.g 2.g _cons`),
    // while a single surviving level remains plain `1.g`.
    fn plain_level_var(tok: &str) -> Option<(&str, &str)> {
        if tok.contains('#') {
            return None;
        }
        let (lvl, var) = tok.split_once('.')?;
        if !lvl.is_empty() && lvl.bytes().all(|b| b.is_ascii_digit()) && !var.is_empty() {
            Some((lvl, var))
        } else {
            None
        }
    }
    fn bn_level_var(tok: &str) -> Option<(&str, &str)> {
        if tok.contains('#') {
            return None;
        }
        let (lhs, var) = tok.split_once('.')?;
        let lvl = lhs.strip_suffix("bn")?;
        if !lvl.is_empty() && lvl.bytes().all(|b| b.is_ascii_digit()) && !var.is_empty() {
            Some((lvl, var))
        } else {
            None
        }
    }
    let mut single_level_counts: std::collections::HashMap<&str, usize> =
        std::collections::HashMap::new();
    let mut emitted_bn: std::collections::HashSet<&str> = std::collections::HashSet::new();
    // Black-box Stata 19.5: when a selected interaction term already supplies an explicit base
    // for factor variable `var` (e.g. `(i.g4) (c.z#i.g4)` expanding to `2.g4 3.g4 4.g4` and
    // `1b.g4#c.z ...`), do NOT emit `bn.` on the standalone levels — `1b.g4#c.z` supplies the
    // base `1` (absent from `{2, 3, 4}`) so all three standalone levels stay active without
    // triggering a conflicting-base `r(198)`.
    let interaction_base_vars = collect_interaction_base_vars(terms, selected);
    for &idx in selected {
        for v in &terms[idx] {
            if v.contains('#') {
                continue;
            }
            if let Some((_, var)) = plain_level_var(v) {
                *single_level_counts.entry(var).or_insert(0) += 1;
            } else if let Some((lhs, var)) = v.split_once('.')
                && (lhs.ends_with("bn") || lhs.ends_with('b'))
                && !var.is_empty()
            {
                // Parenthesized groups like `(i.g4)` already carry `2bn.g4`; do not re-tag `3.g4`.
                emitted_bn.insert(var);
            }
        }
    }
    let mut stmt = format!("{cmd_word} {depvar}");
    for &idx in selected {
        for v in &terms[idx] {
            stmt.push(' ');
            if let Some((lvl, var)) = bn_level_var(v)
                && interaction_base_vars.contains(var)
            {
                stmt.push_str(lvl);
                stmt.push('.');
                stmt.push_str(var);
            } else if let Some((lvl, var)) = plain_level_var(v)
                && !interaction_base_vars.contains(var)
                && single_level_counts.get(var).copied().unwrap_or(0) >= 2
                && emitted_bn.insert(var)
            {
                stmt.push_str(lvl);
                stmt.push_str("bn.");
                stmt.push_str(var);
            } else {
                stmt.push_str(v);
            }
        }
    }
    if let Some(w) = weight_clause {
        stmt.push(' ');
        stmt.push_str(w);
    }
    if let Some(cond) = if_expr {
        stmt.push_str(" if ");
        stmt.push_str(cond);
    }
    if let Some(inr) = in_clause {
        stmt.push_str(" in ");
        stmt.push_str(inr);
    }
    if !cmd_opts.trim().is_empty() {
        stmt.push_str(", ");
        stmt.push_str(cmd_opts.trim());
    }
    let prev_out = session.output_enabled();
    if quiet {
        session.set_output_enabled(false);
    }
    let res = session.run_script(&stmt).map(|_| ());
    session.set_output_enabled(prev_out);
    res
}

/// Execute `stepwise [weight] [if] [in] [, pr(#) pe(#) forward hierarchical lockterm1 lr]: cmd depvar terms ...`.
#[allow(clippy::too_many_lines)]
pub fn exec_stepwise(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let _rule = crate::estimation::factor::OmittedTermsSkipped::start();
    let Some(colon) = find_top_level(rest, ':') else {
        return Err(SessionError::syntax("stepwise requires `:` before command"));
    };
    let prefix_part = rest[..colon].trim();
    let cmd_part = rest[colon + 1..].trim();
    let (prefix_main, prefix_opts) = split_options(prefix_part);
    // Black-box Stata 19.5: `[w=...]` is a frequency weight, whatever the command.
    let weight_of = |text: &str| extract_weight_clause_with_default(text, WeightKind::Frequency);
    let (prefix_main, prefix_weight) = weight_of(prefix_main)?;
    let (other, prefix_if, prefix_in) = extract_if_in(&prefix_main)?;
    if !other.trim().is_empty() {
        let message = format!("'{}' not allowed in front of the options", other.trim());
        return Err(SessionError::runtime(101, message));
    }

    let mut pr: Option<f64> = None;
    let mut pe: Option<f64> = None;
    let mut forward = false;
    let mut hierarchical = false;
    let mut lockterm1 = false;
    let mut use_lr = false;
    for opt in parse_options(prefix_opts)? {
        let l = opt.name.to_ascii_lowercase();
        match l.as_str() {
            "pr" => {
                if pr.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "option pr() specified more than once",
                    ));
                }
                let v: f64 = opt
                    .arg
                    .as_deref()
                    .unwrap_or("")
                    .trim()
                    .parse()
                    .map_err(|_| SessionError::syntax("pr() requires a probability"))?;
                if !(0.0 < v && v < 1.0) {
                    return Err(SessionError::runtime(125, "pr() must be between 0 and 1"));
                }
                pr = Some(v);
            }
            "pe" => {
                if pe.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "option pe() specified more than once",
                    ));
                }
                let v: f64 = opt
                    .arg
                    .as_deref()
                    .unwrap_or("")
                    .trim()
                    .parse()
                    .map_err(|_| SessionError::syntax("pe() requires a probability"))?;
                if !(0.0 < v && v < 1.0) {
                    return Err(SessionError::runtime(125, "pe() must be between 0 and 1"));
                }
                pe = Some(v);
            }
            "f" | "fo" | "for" | "forw" | "forwa" | "forwar" | "forward" => {
                opt.no_arg()?;
                if forward {
                    return Err(SessionError::runtime(
                        198,
                        "option forward specified more than once",
                    ));
                }
                forward = true;
            }
            "h" | "hi" | "hie" | "hier" | "hiera" | "hierar" | "hierarc" | "hierarch"
            | "hierarchi" | "hierarchic" | "hierarchica" | "hierarchical" => {
                opt.no_arg()?;
                if hierarchical {
                    return Err(SessionError::runtime(
                        198,
                        "option hierarchical specified more than once",
                    ));
                }
                hierarchical = true;
            }
            "l" | "lo" | "loc" | "lock" | "lockt" | "lockte" | "lockter" | "lockterm"
            | "lockterm1" => {
                opt.no_arg()?;
                if lockterm1 {
                    return Err(SessionError::runtime(
                        198,
                        "option lockterm1 specified more than once",
                    ));
                }
                lockterm1 = true;
            }
            "lr" => {
                opt.no_arg()?;
                if use_lr {
                    return Err(SessionError::runtime(
                        198,
                        "option lr specified more than once",
                    ));
                }
                use_lr = true;
            }
            other => {
                return Err(SessionError::option_not_allowed(other));
            }
        }
    }
    if pr.is_none() && pe.is_none() {
        return Err(SessionError::runtime(
            198,
            "must specify at least one of pr() or pe()",
        ));
    }
    if let (Some(p_r), Some(p_e)) = (pr, pe)
        && p_e >= p_r
    {
        return Err(SessionError::runtime(198, "pe() must be less than pr()"));
    }

    // Parse inner command: `cmd depvar terms [weight] [if] [in] [, opts]`
    let (cmd_main, cmd_opts) = split_options(cmd_part);
    let (cmd_no_w, cmd_weight) = weight_of(cmd_main)?;
    let (cmd_body, if_expr, in_range) = extract_if_in(&cmd_no_w)?;
    // Black-box Stata 19.5: the condition and the weight of the prefix are those of the command. Only a
    // weight may stand there twice, in the same words.
    let same = |weight: &WeightSpec, other: &WeightSpec| {
        weight.kind == other.kind && weight.expr == other.expr
    };
    let twice = (prefix_if.is_some() && if_expr.is_some())
        || (prefix_in.is_some() && in_range.is_some())
        || prefix_weight
            .as_ref()
            .zip(cmd_weight.as_ref())
            .is_some_and(|(a, b)| !same(a, b));
    if twice {
        return Err(SessionError::syntax(
            "if, in and weights may not be specified on both the prefix and the command",
        ));
    }
    let weight_spec = cmd_weight.or(prefix_weight);
    let weight_clause = weight_spec.as_ref();
    let weight_clause = weight_clause.map(|w| format!("[{}= {}]", w.kind.stata_name(), w.expr));
    let (if_expr, in_range) = (if_expr.or(prefix_if), in_range.or(prefix_in));
    let fmt_bound = |b: crate::commands::InBound| match b {
        crate::commands::InBound::First => "f".to_string(),
        crate::commands::InBound::Last => "l".to_string(),
        crate::commands::InBound::Index(i) => i.to_string(),
    };
    let in_clause = in_range
        .as_ref()
        .map(|ir| format!("{}/{}", fmt_bound(ir.start), fmt_bound(ir.end)));
    let trimmed_body = cmd_body.trim();
    let (cmd_word, after_cmd) = trimmed_body
        .split_once(char::is_whitespace)
        .ok_or_else(|| SessionError::runtime(102, "too few variables specified"))?;
    if !is_stepwise_supported_estimator(cmd_word) {
        return Err(SessionError::runtime(
            199,
            format!("{cmd_word} is not supported by stepwise"),
        ));
    }
    let after_cmd = after_cmd.trim();
    let (depvar, rhs_raw) = after_cmd
        .split_once(char::is_whitespace)
        .ok_or_else(|| SessionError::runtime(102, "too few variables specified"))?;
    let before = session.rng_state();
    let mut terms = parse_stepwise_terms(
        session,
        rhs_raw,
        depvar,
        if_expr.as_deref(),
        in_range.as_ref(),
        weight_spec.as_ref(),
    )?;
    if terms.is_empty() {
        return Err(SessionError::runtime(102, "too few variables specified"));
    }

    // Black-box Stata 19.5: the fits do not get the base of `fvset base #`. The terms lost its level.
    let _guard = crate::estimation::factor::WithoutFvsetBase::new();

    // Fix the estimation sample once on the full model (matching Stata's common-sample rule for
    // stepwise selection: all variables in the full model must be non-missing).
    let all_idx: Vec<usize> = (0..terms.len()).collect();
    // Random numbers in `if` are drawn once.
    session.set_rng_state(before);
    run_stepwise_fit(
        session,
        cmd_word,
        depvar,
        &terms,
        &all_idx,
        weight_clause.as_deref(),
        if_expr.as_deref(),
        in_clause.as_deref(),
        cmd_opts,
        true,
    )?;
    // Black-box Stata 19.5: remove predictors omitted due to collinearity in the initial full-model
    // fit (e.g. `2o.g` in `(1.g 2.g 0bn.g)` or `0.g 1.g 2.g`) from their stepwise terms up front so
    // they do not linger as `2o.g` in the final model.
    if let Some(b_mat) = session.e_returns().get_matrix("b").cloned() {
        let ds = session.dataset();
        let is_active_in_b = |tok: &str| -> bool {
            let is_fv_or_int = tok.contains('.') || tok.contains('#');
            if !is_fv_or_int {
                let resolved_list = crate::commands::resolve_varlist(ds, tok, false)
                    .unwrap_or_else(|_| vec![tok.to_string()]);
                resolved_list
                    .iter()
                    .any(|r| b_mat.col_stripes.iter().any(|(_, c)| c == r))
            } else if let Some(want_norm) = normalize_concrete_stripe(ds, tok) {
                b_mat.col_stripes.iter().any(|(_, c)| {
                    c != "_cons" && normalize_concrete_stripe(ds, c).as_ref() == Some(&want_norm)
                })
            } else {
                true
            }
        };
        for term in &mut terms {
            term.retain(|col| is_active_in_b(col));
        }
        terms.retain(|t| !t.is_empty());
    }
    let sample_mask = session
        .e_sample()
        .map(|s| s.to_vec())
        .unwrap_or_else(|| vec![true; session.dataset().n_obs()]);
    // Create a temporary byte marker variable to freeze the common sample across candidate fits.
    let tmp_sample = format!("__sw_smp_{}", session.next_plot_id().replace('-', "_"));
    let sample_col = crate::dataset::ColumnData::Byte(crate::dataset::PackedCol::from(
        sample_mask
            .iter()
            .map(|&on| crate::dataset::PackedByte::finite(i8::from(on)))
            .collect::<Vec<_>>(),
    ));
    session
        .dataset_mut()
        .add_variable(crate::dataset::StataVariable::new(
            tmp_sample.clone(),
            sample_col,
        ))?;

    let sample_if = Some(tmp_sample.as_str());
    let start_empty = pe.is_some() && (pr.is_none() || forward);
    let mut selected: Vec<usize> = if start_empty {
        if lockterm1 { vec![0] } else { Vec::new() }
    } else {
        (0..terms.len()).collect()
    };

    let run_result: Result<(), SessionError> = (|| {
        let mut iter_guard = 0usize;
        let max_iters = terms.len() * 4 + 10;
        loop {
            iter_guard += 1;
            if iter_guard > max_iters {
                break;
            }
            if start_empty {
                // Forward entry step: find unselected term with smallest p < pe.
                let mut best_add: Option<(usize, f64)> = None;
                let base_ll = if use_lr {
                    run_stepwise_fit(
                        session,
                        cmd_word,
                        depvar,
                        &terms,
                        &selected,
                        weight_clause.as_deref(),
                        sample_if,
                        None,
                        cmd_opts,
                        true,
                    )?;
                    match session.e_returns().get_scalar("ll") {
                        Some(StataScalar::Float(v)) if v.is_finite() => Some(*v),
                        _ => None,
                    }
                } else {
                    None
                };
                let candidates: Vec<usize> = if hierarchical {
                    (0..terms.len())
                        .find(|idx| !selected.contains(idx))
                        .into_iter()
                        .collect()
                } else {
                    (0..terms.len())
                        .filter(|idx| !selected.contains(idx))
                        .collect()
                };
                for cand in candidates {
                    let mut trial = selected.clone();
                    trial.push(cand);
                    if run_stepwise_fit(
                        session,
                        cmd_word,
                        depvar,
                        &terms,
                        &trial,
                        weight_clause.as_deref(),
                        sample_if,
                        None,
                        cmd_opts,
                        true,
                    )
                    .is_err()
                    {
                        continue;
                    }
                    let pval = if use_lr
                        && let Some(ll0) = base_ll
                        && let Some(StataScalar::Float(ll1)) = session.e_returns().get_scalar("ll")
                    {
                        let lr = (2.0 * (*ll1 - ll0)).max(0.0);
                        Some(crate::estimation::ml_common::chi2_tail(
                            terms[cand].len() as f64,
                            lr,
                        ))
                    } else {
                        term_wald_pvalue(session, &terms[cand])?
                    };
                    if let Some(p) = pval
                        && best_add.is_none_or(|(_, bp)| p < bp)
                    {
                        best_add = Some((cand, p));
                    }
                }
                let mut changed = false;
                if let (Some(pe_thr), Some((cand, p))) = (pe, best_add)
                    && p < pe_thr
                {
                    selected.push(cand);
                    changed = true;
                }
                if let Some(pr_thr) = pr
                    && changed
                {
                    // Backward check after forward addition.
                    loop {
                        run_stepwise_fit(
                            session,
                            cmd_word,
                            depvar,
                            &terms,
                            &selected,
                            weight_clause.as_deref(),
                            sample_if,
                            None,
                            cmd_opts,
                            true,
                        )?;
                        let mut worst: Option<(usize, f64)> = None;
                        for (pos, &t_idx) in selected.iter().enumerate() {
                            if lockterm1 && t_idx == 0 {
                                continue;
                            }
                            if let Some(p) = term_wald_pvalue(session, &terms[t_idx])?
                                && p >= pr_thr
                                && worst.is_none_or(|(_, wp)| p > wp)
                            {
                                worst = Some((pos, p));
                            }
                        }
                        if let Some((pos, _)) = worst {
                            selected.remove(pos);
                        } else {
                            break;
                        }
                    }
                }
                if !changed {
                    break;
                }
            } else {
                // Backward elimination step: fit current model, drop term with largest p >= pr.
                run_stepwise_fit(
                    session,
                    cmd_word,
                    depvar,
                    &terms,
                    &selected,
                    weight_clause.as_deref(),
                    sample_if,
                    None,
                    cmd_opts,
                    true,
                )?;
                let full_ll = match session.e_returns().get_scalar("ll") {
                    Some(StataScalar::Float(v)) if v.is_finite() => Some(*v),
                    _ => None,
                };
                let pr_thr = pr.unwrap_or(1.0);
                let check_positions: Vec<usize> = if hierarchical {
                    selected
                        .len()
                        .checked_sub(1)
                        .into_iter()
                        .filter(|&pos| !(lockterm1 && selected[pos] == 0))
                        .collect()
                } else {
                    (0..selected.len())
                        .filter(|&pos| !(lockterm1 && selected[pos] == 0))
                        .collect()
                };
                let mut worst: Option<(usize, f64)> = None;
                for pos in check_positions {
                    let t_idx = selected[pos];
                    let pval = if use_lr && let Some(ll_full) = full_ll {
                        let mut sub = selected.clone();
                        sub.remove(pos);
                        if run_stepwise_fit(
                            session,
                            cmd_word,
                            depvar,
                            &terms,
                            &sub,
                            weight_clause.as_deref(),
                            sample_if,
                            None,
                            cmd_opts,
                            true,
                        )
                        .is_ok()
                            && let Some(StataScalar::Float(ll_sub)) =
                                session.e_returns().get_scalar("ll")
                        {
                            let lr = (2.0 * (ll_full - *ll_sub)).max(0.0);
                            Some(crate::estimation::ml_common::chi2_tail(
                                terms[t_idx].len() as f64,
                                lr,
                            ))
                        } else {
                            None
                        }
                    } else {
                        term_wald_pvalue(session, &terms[t_idx])?
                    };
                    if let Some(p) = pval
                        && p >= pr_thr
                        && worst.is_none_or(|(_, wp)| p > wp)
                    {
                        worst = Some((pos, p));
                    }
                }
                if let Some((pos, _)) = worst {
                    selected.remove(pos);
                } else if let Some(pe_thr) = pe {
                    // Optional forward re-entry after backward elimination.
                    let mut best_add: Option<(usize, f64)> = None;
                    for cand in 0..terms.len() {
                        if selected.contains(&cand) {
                            continue;
                        }
                        let mut trial = selected.clone();
                        trial.push(cand);
                        if run_stepwise_fit(
                            session,
                            cmd_word,
                            depvar,
                            &terms,
                            &trial,
                            weight_clause.as_deref(),
                            sample_if,
                            None,
                            cmd_opts,
                            true,
                        )
                        .is_ok()
                            && let Some(p) = term_wald_pvalue(session, &terms[cand])?
                            && p < pe_thr
                            && best_add.is_none_or(|(_, bp)| p < bp)
                        {
                            best_add = Some((cand, p));
                        }
                    }
                    if let Some((cand, _)) = best_add {
                        selected.push(cand);
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        // Final visible estimation on the selected terms.
        run_stepwise_fit(
            session,
            cmd_word,
            depvar,
            &terms,
            &selected,
            weight_clause.as_deref(),
            sample_if,
            None,
            cmd_opts,
            false,
        )?;
        // Preserve explicit `bn.` tags on grouped factor terms (e.g. `(i.g)` -> `1bn.g 2.g`) in
        // `e(b)`, `e(V)`, and active estimation stripes to match StataNow/SE 19.5.
        let final_interaction_base_vars = collect_interaction_base_vars(&terms, &selected);
        let bn_renames: Vec<(String, String)> = selected
            .iter()
            .flat_map(|&idx| terms[idx].iter())
            .filter_map(|tok| {
                let (pref, var) = tok.split_once('.')?;
                if final_interaction_base_vars.contains(var) {
                    return None;
                }
                let lvl = pref.strip_suffix("bn")?;
                lvl.parse::<i64>().ok()?;
                Some((format!("{lvl}.{var}"), tok.clone()))
            })
            .collect();
        if !bn_renames.is_empty() {
            let rename_stripe = |col: &mut String| {
                if let Some((_, dst)) = bn_renames.iter().find(|(src, _)| src == col) {
                    *col = dst.clone();
                }
            };
            if let Some(b_mat) = session.e_returns_mut().matrices.get_mut("b") {
                for (_, col) in &mut b_mat.col_stripes {
                    rename_stripe(col);
                }
            }
            if let Some(v_mat) = session.e_returns_mut().matrices.get_mut("V") {
                for (_, col) in &mut v_mat.row_stripes {
                    rename_stripe(col);
                }
                for (_, col) in &mut v_mat.col_stripes {
                    rename_stripe(col);
                }
            }
            if let Some(mut est) = session.active_estimation().cloned() {
                for (_, col) in &mut est.stripes {
                    rename_stripe(col);
                }
                session.set_active_estimation(Some(est));
            }
        }
        session
            .e_returns_mut()
            .set_macro("stepwise", "stepwise".to_string());
        session
            .e_returns_mut()
            .set_macro("cmdline", format!("stepwise {}", rest.trim()));
        Ok(())
    })();

    // Always clean up temporary sample marker without dirtying the dataset.
    let was_dirty = session.dataset().is_dirty();
    let _ = session.dataset_mut().remove_variable(&tmp_sample);
    if !was_dirty {
        session.dataset_mut().mark_clean();
    }
    run_result
}
