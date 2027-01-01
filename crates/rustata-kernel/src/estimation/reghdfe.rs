//! Pure-Rust `reghdfe` via `fixreg-core`'s Stata-oriented [`fixreg_core::Session::ols`] API.
//!
//! Supports 1/2/3+ multiway fixed effects, interacted FEs (`id#year`), varying slopes
//! (`id#c.t`, `id##c.t`), iterative singleton dropping with exact original-row `e(sample)`
//! mapping, `savefe` / `absorb(fe1=id fe2=year)`, `residuals[(varname)]`, `[fw|aw|pw]`
//! weights (`[iw]` -> `_rc = 199`), `vce(unadjusted|robust|cluster cl1 [cl2 ...]|dkraay [#])`,
//! `noabsorb`, `noconstant`, and `predict` (`xb`, `d`, `xbd`, `residuals`).

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};

use fixreg_core::api::{AbsorbTerm, DofOptions, Family, Prep, Spec, TimeVars, Vce};

use crate::commands::{extract_if_in, is_valid_stata_varname, parse_options, split_options};
use crate::dataset::ts_ops::{materialize_ts_columns, with_ts_columns};
use crate::dataset::{ColumnData, StataNum, StataStorageType, StataValue, StataVariable};
use crate::estimation::factor::{
    borrow_finite_column, expand_design_matrix_borrowed, has_timeseries_operator,
    parse_factor_varlist,
};
use crate::estimation::fixreg_bridge::{
    BorrowedFactorValues, embed_fixreg_b_v, extract_factor_values_borrowed, make_ctx,
    map_fixreg_error, to_fixreg_weight_kind, with_interrupt_rollback,
};
use crate::estimation::result::{DisplayOptions, EstimationResult, PredictionLink};
use crate::estimation::sample::{
    SampleRoleSpec, WeightKind, build_estimation_sample, extract_weight_clause_with_default,
};
use crate::session::{SessionError, StataMissing, StataScalar, StataSession};

pub(crate) mod known;
mod steps;

/// One parsed absorbed fixed-effect term from `absorb(...)` (shared by `reghdfe`, `ivreghdfe`,
/// `ppmlhdfe`, and FE `logit`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedAbsorbTerm {
    /// Original display expression (without `target=` prefix), e.g. `firm`, `firm#year`, `firm#c.t`.
    pub raw_expr: String,
    /// Categorical FE factor variable names (1 for simple FE, 2+ for `a#b`).
    pub factor_vars: Vec<String>,
    /// Whether this term includes a group intercept (`true` for `firm`, `firm#year`, `firm##c.t`;
    /// `false` for pure varying slope `firm#c.t`).
    pub intercept: bool,
    /// Continuous slope variables (e.g. `["t"]` for `firm#c.t` / `firm##c.t`).
    pub slope_vars: Vec<String>,
    /// Optional saved FE variable prefix/name (`fe1=firm` or auto `__hdfe1__` under `savefe`).
    pub save_name: Option<String>,
    /// True when `save_name` was auto-generated via `, savefe` (overwritten on repeat fits),
    /// false when explicitly named by the user (`fe1=firm`, rejected with `_rc = 110` if defined).
    pub auto_generated_save: bool,
}

/// Resolve variable abbreviations and varlist wildcards/ranges (`*`, `?`, `a-b`) in an
/// `absorb(...)` argument (each `[target=]term` before the suboptions), emitting each
/// expanded variable as its own fixed-effect term (with `target=` attached only to the
/// first match, matching Stata `reghdfe`) and leaving non-matching tokens as written.
#[must_use]
pub fn resolve_absorb_abbrevs(dataset: &crate::dataset::StataDataset, raw: &str) -> String {
    let (terms, options) = match raw.split_once(',') {
        Some((terms, options)) => (terms, Some(options)),
        None => (raw, None),
    };
    let mut resolved = Vec::new();
    for tok in terms.split_whitespace() {
        let (target, term) = match tok.split_once('=') {
            Some((target, term)) => (Some(target), term),
            None => (None, tok),
        };
        if !term.contains('#') && !term.contains(['(', ')']) {
            let (prefix, body) = match strip_ci_prefix(term, "i.") {
                Some(b) => (Some(&term[..2]), b),
                None => (None, term),
            };
            let is_wild_or_range = body.contains('*')
                || body.contains('?')
                || (body.contains('-') && !body.starts_with('-') && !body.ends_with('-'));
            if is_wild_or_range
                && let Ok(vars) = crate::commands::resolve_varlist(dataset, body, false)
                && !vars.is_empty()
            {
                for (i, v) in vars.into_iter().enumerate() {
                    let expanded = match prefix {
                        Some(p) => format!("{p}{v}"),
                        None => v,
                    };
                    if i == 0
                        && let Some(t) = target
                    {
                        resolved.push(format!("{t}={expanded}"));
                    } else {
                        resolved.push(expanded);
                    }
                }
                continue;
            }
        }
        let single = crate::estimation::factor::resolve_term_abbrevs(dataset, term);
        match target {
            Some(t) => resolved.push(format!("{t}={single}")),
            None => resolved.push(single),
        }
    }
    let mut text = resolved.join(" ");
    if let Some(options) = options {
        text.push(',');
        text.push_str(options);
    }
    text
}

/// Parse the inner argument of `absorb(absvars [, savefe])`.
///
/// Supports:
/// - Simple FEs: `firm`, `i.firm`, `firm year region`
/// - Interacted FEs: `firm#year`, `i.firm#i.year`
/// - Varying slopes: `firm#c.t` (no intercept), `firm##c.t` (intercept + slope)
/// - Named targets: `fe1=firm fe2=year`
/// - Suboption `, savefe` auto-naming unnamed terms `__hdfe1__`, `__hdfe2__`, ...
pub fn parse_absorb_clause(raw: &str) -> Result<(Vec<ParsedAbsorbTerm>, bool), SessionError> {
    let (terms_part, subopts_raw) = split_options(raw);
    let mut savefe = false;
    if !subopts_raw.trim().is_empty() {
        for opt in parse_options(subopts_raw)? {
            let lower = opt.name.to_ascii_lowercase();
            if lower == "savefe" && opt.arg.is_none() {
                savefe = true;
            } else {
                return Err(SessionError::syntax(format!(
                    "suboption {} not allowed inside absorb()",
                    opt.name
                )));
            }
        }
    }

    let tokens: Vec<&str> = terms_part.split_whitespace().collect();
    if tokens.is_empty() {
        return Err(SessionError::syntax(
            "absorb() requires at least one fixed effect",
        ));
    }

    let mut parsed = Vec::with_capacity(tokens.len());
    for (idx, tok) in tokens.into_iter().enumerate() {
        let (explicit_save, expr) = if let Some((lhs, rhs)) = tok.split_once('=') {
            let name = lhs.trim();
            if !is_valid_stata_varname(name) {
                return Err(SessionError::syntax(format!(
                    "invalid saved FE variable name `{name}` in absorb()"
                )));
            }
            (Some(name.to_string()), rhs.trim())
        } else {
            (None, tok.trim())
        };
        if expr.is_empty() {
            return Err(SessionError::syntax("empty fixed-effect term in absorb()"));
        }

        // Handle `##c.` (intercept + slope) vs `#` (interacted FE and/or slope-only).
        let (has_double_hash, parts): (bool, Vec<&str>) = if expr.contains("##") {
            (true, expr.split("##").collect())
        } else {
            (false, expr.split('#').collect())
        };

        let mut factor_vars = Vec::new();
        let mut slope_vars = Vec::new();
        for piece in parts {
            let p = piece.trim();
            if p.is_empty() {
                return Err(SessionError::syntax(format!(
                    "empty operand in absorb term `{expr}`"
                )));
            }
            if has_timeseries_operator(p) {
                return Err(SessionError::not_implemented(format!(
                    "time-series operator `{p}` is not supported"
                )));
            }
            if let Some(var) = strip_ci_prefix(p, "c.") {
                validate_plain_var(var, expr)?;
                slope_vars.push(var.to_string());
            } else if let Some(var) = strip_ci_prefix(p, "i.") {
                validate_plain_var(var, expr)?;
                factor_vars.push(var.to_string());
            } else {
                validate_plain_var(p, expr)?;
                factor_vars.push(p.to_string());
            }
        }

        if factor_vars.is_empty() {
            return Err(SessionError::syntax(format!(
                "absorb term `{expr}` must include a categorical fixed-effect variable"
            )));
        }

        let intercept = slope_vars.is_empty() || has_double_hash;
        let auto_generated_save = explicit_save.is_none() && savefe;
        let save_name = explicit_save.or_else(|| {
            if savefe {
                Some(format!("__hdfe{}__", idx + 1))
            } else {
                None
            }
        });

        parsed.push(ParsedAbsorbTerm {
            raw_expr: expr.to_string(),
            factor_vars,
            intercept,
            slope_vars,
            save_name,
            auto_generated_save,
        });
    }

    Ok((parsed, savefe))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ReghdfeVce {
    Unadjusted,
    Robust,
    Cluster(Vec<String>),
    Dkraay(Option<usize>),
}

/// Execute `reghdfe depvar [indepvars] [if] [in] [fw|aw|pw], absorb(...) [vce(...) nocons resid[(var)]]`.
pub fn exec_reghdfe(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_interrupt_rollback(session, |session| {
        with_ts_columns(session, true, |session| exec_reghdfe_inner(session, rest))
    })
}

fn exec_reghdfe_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let opts = parse_options(opts_raw)?;

    let mut absorb_raw: Option<String> = None;
    let mut noabsorb = false;
    let mut noconstant = false;
    let mut vce_builder = crate::estimation::VceOptionBuilder::<ReghdfeVce, Vec<String>>::default();
    let mut saw_robust = false;
    let mut saw_cluster = false;
    let mut resid_var: Option<String> = None;
    let mut resid_is_auto = false;
    let mut tol = 1e-8f64;
    let maxiter = 16_000usize;
    let mut drop_singletons = true;
    let mut level = crate::estimation::result::DEFAULT_CONFIDENCE_LEVEL;
    let mut display = DisplayOptions::default();

    for opt in opts {
        let lower = opt.name.to_ascii_lowercase();
        if "absorb".starts_with(&lower) && !lower.is_empty() {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("absorb() requires fixed-effect variables"))?;
            if absorb_raw.is_some() {
                return Err(SessionError::syntax(
                    "multiple absorb() options not allowed",
                ));
            }
            absorb_raw = Some(arg.to_string());
        } else if lower == "noabsorb" || lower == "noa" {
            opt.no_arg()?;
            noabsorb = true;
        } else if "noconstant".starts_with(&lower) && lower.len() >= 3 {
            opt.no_arg()?;
            noconstant = true;
        } else if lower == "vce" {
            let arg = opt
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("vce() requires an argument"))?;
            if arg.trim().is_empty() {
                continue;
            }
            let parsed_vce = parse_reghdfe_vce(arg)?;
            vce_builder.set_vce(parsed_vce)?;
        } else if "robust".starts_with(&lower) && !lower.is_empty() {
            opt.no_arg()?;
            if saw_cluster {
                return Err(SessionError::syntax(
                    "multiple vce specifications not allowed",
                ));
            }
            saw_robust = true;
            vce_builder.set_robust()?;
        } else if "cluster".starts_with(&lower) && lower.len() >= 2 {
            // `cluster()` with an empty argument is no clustering (reghdfe's `CLuster(string)`
            // option: wrappers such as `did_imputation` always pass `cluster(`cluster'')`).
            if opt.arg.as_deref().is_some_and(|a| a.trim().is_empty()) {
                continue;
            }
            if saw_robust {
                return Err(SessionError::syntax(
                    "multiple vce specifications not allowed",
                ));
            }
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("cluster() requires cluster variable(s)"))?;
            let cl_vars: Vec<String> = arg.split_whitespace().map(str::to_string).collect();
            saw_cluster = true;
            vce_builder.set_cluster(cl_vars)?;
        } else if "residuals".starts_with(&lower) && lower.len() >= 3 {
            let (target, is_auto) =
                match opt.arg.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    Some(name) => {
                        if !is_valid_stata_varname(name) {
                            return Err(SessionError::syntax(format!(
                                "invalid residual variable name `{name}`"
                            )));
                        }
                        (name.to_string(), false)
                    }
                    None => ("_reghdfe_resid".to_string(), true),
                };
            resid_var = Some(target);
            resid_is_auto = is_auto;
        } else if "tolerance".starts_with(&lower) && lower.len() >= 3 {
            let arg = opt
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("tolerance() requires a numeric value"))?;
            tol = arg
                .trim()
                .parse::<f64>()
                .map_err(|_| SessionError::syntax(format!("invalid tolerance({arg})")))?;
        } else if lower.len() >= 7 && "keepsingletons".starts_with(&lower) {
            // Black-box Stata 19.5 (`reghdfe` 6): minimum abbreviation `keepsin`.
            opt.no_arg()?;
            drop_singletons = false;
        } else if "verbose".starts_with(&lower) && !lower.is_empty() {
            // Any number is accepted (`verbose(-2)`, `verbose(1.5)`); the bare word is `r(198)`.
            let arg = opt.arg.as_deref().map(str::trim).unwrap_or_default();
            if arg.parse::<f64>().is_err() {
                return Err(SessionError::syntax("verbose() requires a number"));
            }
        } else if lower.len() >= 5 && "acceleration".starts_with(&lower) {
            // Conjugate gradient (the default) is what the solver and `e(ic)` follow; the
            // other accelerations reach the same fixed point but in a different `e(ic)`.
            let Some(arg) = opt.arg.as_deref() else {
                return Err(SessionError::syntax("accel() requires an argument"));
            };
            let value = arg.trim().to_ascii_lowercase();
            let is_cg = value.is_empty()
                || ["conjugate_gradient", "cg"]
                    .iter()
                    .any(|k| k.starts_with(value.as_str()));
            if !is_cg {
                let other = ["steepest_descent", "sd", "aitken", "none"];
                if other.iter().any(|k| k.starts_with(value.as_str())) {
                    return Err(SessionError::not_implemented(format!(
                        "reghdfe option accel({value}) is not implemented"
                    )));
                }
                return Err(SessionError::runtime(
                    9,
                    format!("invalid acceleration: {}", arg.trim()),
                ));
            }
        } else if (lower.len() >= 6 && "noomitted".starts_with(&lower))
            || (lower.len() >= 7 && "noemptycells".starts_with(&lower))
        {
            opt.no_arg()?;
        } else if crate::estimation::result::is_level_option(&lower) {
            level = crate::estimation::result::parse_level_option(opt.arg.as_deref())?;
        } else if let Some(which) = crate::estimation::result::abbreviated_display_option(&lower) {
            opt.no_arg()?;
            display.set(which);
        } else if lower.len() >= 6 && "nofootnote".starts_with(&lower) {
            opt.no_arg()?;
        } else if lower.len() >= 4 && "technique".starts_with(&lower) {
            let value = opt
                .arg
                .as_deref()
                .map(|a| a.trim().to_ascii_lowercase())
                .unwrap_or_default();
            match value.as_str() {
                "map" => {}
                "lsmr" | "lsqr" => {
                    return Err(SessionError::not_implemented(format!(
                        "reghdfe option technique({value}) is not implemented"
                    )));
                }
                _ => {
                    return Err(SessionError::runtime(
                        9,
                        format!("invalid technique: {value}"),
                    ));
                }
            }
        } else if let Some(name) = reghdfe_unimplemented_option(&lower) {
            return Err(SessionError::not_implemented(format!(
                "reghdfe option {name} is not implemented"
            )));
        } else {
            return Err(SessionError::syntax(format!(
                "option {} not allowed on reghdfe",
                opt.name
            )));
        }
    }
    let mut vce = vce_builder.finish(|| ReghdfeVce::Robust, ReghdfeVce::Cluster);

    if absorb_raw.is_some() && noabsorb {
        return Err(SessionError::runtime(
            198,
            "options absorb() and noabsorb may not be combined",
        ));
    }
    if absorb_raw.is_none() && !noabsorb {
        return Err(SessionError::runtime(
            198,
            "option absorb() or noabsorb required",
        ));
    }

    let absorb_terms = match absorb_raw.as_deref() {
        Some(raw) => parse_absorb_clause(&resolve_absorb_abbrevs(session.dataset(), raw))?.0,
        None => Vec::new(),
    };

    let (body_no_weight, weight) =
        extract_weight_clause_with_default(main_raw, WeightKind::Frequency)?;
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body_no_weight)?;
    let varlist_trimmed = varlist_raw.trim();
    if varlist_trimmed.is_empty() {
        return Err(SessionError::syntax(
            "reghdfe requires a dependent variable",
        ));
    }

    // Weight compatibility: `[iw]` -> `_rc = 199`; `[pw]` implies `vce(robust)`.
    if let Some(w) = &weight {
        match w.kind {
            WeightKind::Importance => {
                return Err(SessionError::not_implemented(
                    "iweight is not supported for reghdfe",
                ));
            }
            WeightKind::Probability => match &vce {
                None => vce = Some(ReghdfeVce::Robust),
                Some(ReghdfeVce::Unadjusted) => {
                    return Err(SessionError::runtime(
                        198,
                        "pweight not allowed with vce(unadjusted)",
                    ));
                }
                _ => {}
            },
            WeightKind::Frequency | WeightKind::Analytic => {}
        }
    }
    let effective_vce = vce.unwrap_or(ReghdfeVce::Unadjusted);

    // Check `tsset`/`xtset` time declaration up front for `vce(dkraay ...)`.
    // The panel is not read: Stata keeps the rows without one, and it may be lost.
    let dkraay_time: Option<String> = match &effective_vce {
        ReghdfeVce::Dkraay(_) => {
            let time = session.dataset().ts_var().map(str::to_string);
            Some(time.ok_or_else(|| SessionError::runtime(111, "time variable not set"))?)
        }
        _ => None,
    };

    let (depvar, indepvars_raw) = split_first_var_token(varlist_trimmed)?;
    let depvar =
        crate::estimation::factor::strip_depvar_continuous_ops(session.dataset(), &depvar)?;
    let indepvars_expanded =
        crate::estimation::factor::expand_plain_wildcards(session.dataset(), indepvars_raw)?;
    let parsed_rhs = parse_factor_varlist(&indepvars_expanded)?;
    let mut ts_terms = vec![depvar.clone()];
    ts_terms.extend(parsed_rhs.referenced_variables());
    materialize_ts_columns(session, &ts_terms)?;

    // Check explicitly user-named output variables do not already exist (`_rc = 110`).
    // Auto-generated `savefe` (`__hdfe#__`) and bare `resid` (`_reghdfe_resid`) variables are
    // overwritten on repeat fits, matching Stata `reghdfe`.
    let mut user_named_vars = Vec::new();
    for term in &absorb_terms {
        if let Some(base_name) = &term.save_name
            && !term.auto_generated_save
        {
            if term.intercept && term.slope_vars.is_empty() {
                user_named_vars.push(base_name.clone());
            } else {
                let mut slot = 0usize;
                if term.intercept {
                    user_named_vars.push(base_name.clone());
                    slot += 1;
                }
                for s_idx in 0..term.slope_vars.len() {
                    let sname = if slot == 0 && term.slope_vars.len() == 1 {
                        base_name.clone()
                    } else {
                        format!("{base_name}_slope{}", s_idx + 1)
                    };
                    user_named_vars.push(sname);
                    slot += 1;
                }
            }
        }
    }
    if let Some(rv) = &resid_var
        && !resid_is_auto
    {
        user_named_vars.push(rv.clone());
    }
    for vname in &user_named_vars {
        if session.dataset().variable_index(vname).is_some() {
            return Err(SessionError::runtime(
                110,
                format!("variable {vname} already defined"),
            ));
        }
    }

    // Assemble sample variable roles across depvar, indepvars, absorb factors/slopes, clusters, dkraay time/panel.
    let mut required_numeric_vars = vec![depvar.clone()];
    required_numeric_vars.extend(parsed_rhs.referenced_variables());
    let mut required_any_type_vars = Vec::new();
    for term in &absorb_terms {
        for fv in &term.factor_vars {
            required_any_type_vars.push(fv.clone());
        }
        for sv in &term.slope_vars {
            required_numeric_vars.push(sv.clone());
        }
    }
    if let ReghdfeVce::Cluster(cl_vars) = &effective_vce {
        for cl in cl_vars {
            for part in cl.split('#') {
                required_any_type_vars.push(part.trim().to_string());
            }
        }
    }
    required_numeric_vars.extend(dkraay_time.clone());

    let sample = build_estimation_sample(
        session,
        &SampleRoleSpec {
            if_expr,
            in_range,
            required_numeric_vars,
            required_any_type_vars,
            weight: weight.clone(),
        },
    )?;

    let n_kept = sample.n_kept();
    if n_kept == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    if n_kept < 2 {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }

    let has_intercept_space = absorb_terms.is_empty() || absorb_terms.iter().any(|t| t.intercept);
    let report_constant = has_intercept_space && !noconstant;

    let all_rows = n_kept == session.dataset().n_obs();
    let threads = session.processors();
    let cancel = session.cancel_token().clone();

    let mut expanded = expand_design_matrix_borrowed(
        session.dataset(),
        &sample,
        &parsed_rhs,
        "",
        report_constant,
    )?;
    let cons_full_idx = report_constant.then(|| expanded.spec.n_cols() - 1);
    let active_x_full_indices: Vec<usize> = expanded
        .spec
        .active_col_indices()
        .into_iter()
        .filter(|&i| Some(i) != cons_full_idx)
        .collect();

    let dep_col = session
        .dataset()
        .variable(&depvar)
        .expect("validated depvar")
        .data();
    let y_vals = borrow_finite_column(dep_col, sample.kept_rows(), all_rows, &depvar)?;

    // Deduplicate factor and slope columns passed into `Prep` (borrowing zero-copy where possible).
    let mut factor_index_map: HashMap<String, usize> = HashMap::new();
    let mut owned_factors: Vec<BorrowedFactorValues<'_>> = Vec::new();
    let mut get_or_add_factor = |name: &str| -> Result<usize, SessionError> {
        if let Some(&idx) = factor_index_map.get(name) {
            return Ok(idx);
        }
        let fv = extract_factor_values_borrowed(session.dataset(), name, sample.kept_rows())?;
        let idx = owned_factors.len();
        owned_factors.push(fv);
        factor_index_map.insert(name.to_string(), idx);
        Ok(idx)
    };

    let mut slope_index_map: HashMap<String, usize> = HashMap::new();
    let mut owned_slopes: Vec<Cow<'_, [f64]>> = Vec::new();
    let mut get_or_add_slope = |name: &str| -> Result<usize, SessionError> {
        if let Some(&idx) = slope_index_map.get(name) {
            return Ok(idx);
        }
        let var = session
            .dataset()
            .variable(name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?;
        if !var.storage_type().is_numeric() {
            return Err(SessionError::type_mismatch(format!(
                "variable {name} is string; numeric variable required"
            )));
        }
        let sv = borrow_finite_column(var.data(), sample.kept_rows(), all_rows, name)?;
        let idx = owned_slopes.len();
        owned_slopes.push(sv);
        slope_index_map.insert(name.to_string(), idx);
        Ok(idx)
    };

    let mut fr_absorb = Vec::with_capacity(absorb_terms.len());
    let mut term_factor_indices: Vec<Vec<usize>> = Vec::with_capacity(absorb_terms.len());
    for term in &absorb_terms {
        let mut f_indices = Vec::with_capacity(term.factor_vars.len());
        for fv in &term.factor_vars {
            f_indices.push(get_or_add_factor(fv)?);
        }
        let mut s_indices = Vec::with_capacity(term.slope_vars.len());
        for sv in &term.slope_vars {
            s_indices.push(get_or_add_slope(sv)?);
        }
        term_factor_indices.push(f_indices.clone());
        fr_absorb.push(AbsorbTerm {
            factors: f_indices,
            intercept: term.intercept,
            slopes: s_indices,
            save: term.save_name.is_some(),
        });
    }

    let fr_vce = match &effective_vce {
        ReghdfeVce::Unadjusted => Vce::Unadjusted,
        ReghdfeVce::Robust => Vce::Robust,
        ReghdfeVce::Cluster(cl_vars) => {
            let mut dims = Vec::with_capacity(cl_vars.len());
            for cl in cl_vars {
                let mut dim = Vec::new();
                for part in cl.split('#') {
                    dim.push(get_or_add_factor(part.trim())?);
                }
                dims.push(dim);
            }
            Vce::Cluster(dims)
        }
        ReghdfeVce::Dkraay(bw) => {
            let time_idx = get_or_add_factor(dkraay_time.as_ref().expect("validated above"))?;
            Vce::Dkraay {
                time: TimeVars {
                    time: time_idx,
                    panel: None,
                    delta: 1.0,
                },
                bw: *bw,
            }
        }
    };

    let want_any_fe = absorb_terms.iter().any(|t| t.save_name.is_some());
    let factor_views: Vec<_> = owned_factors.iter().map(|f| f.as_factor_values()).collect();
    let slope_views: Vec<&[f64]> = owned_slopes.iter().map(Cow::as_ref).collect();

    let prep = Prep {
        n: n_kept,
        factors: factor_views,
        absorb: fr_absorb,
        slope_vars: slope_views,
        weights: sample.weights(),
        weight_kind: to_fixreg_weight_kind(sample.weight_kind()),
        vce: fr_vce,
        // Stata `reghdfe` iteratively drops singletons unless `keepsingletons`.
        drop_singletons,
        family: Family::Gaussian,
        y_for_sep: None,
        sep_fe: false,
    };

    // `[y, x_1..x_nx]` over the rows of the sample, singletons included.
    let columns: Vec<&[f64]> = std::iter::once(y_vals.as_ref())
        .chain(active_x_full_indices.iter().map(|&full_idx| {
            expanded.full_columns[full_idx]
                .as_slice()
                .expect("active regressor slice")
        }))
        .collect();
    let spec = Spec {
        tol,
        maxiter,
        dof: DofOptions::default(),
        noconstant,
        want_resid: resid_var.is_some(),
        want_d: false,
        want_fe: want_any_fe,
        want_groupvar: false,
        ..Spec::default()
    };

    // `Ctx.interrupt` polls the session's cancellation token between kernels/iterations.
    let ctx = make_ctx(&cancel, threads);
    let fit = (session.known_design)
        .regress(prep, &columns, &spec, &ctx)
        .map_err(map_fixreg_error)?;
    let fr_res = fit.est;

    // Map `fixreg-core` singleton drops back to exact original dataset rows via `project_solver_drops`.
    let dropped_kept = fit.dropped;
    let solver_map = sample.project_solver_drops(&dropped_kept)?;

    let b_mat = fr_res
        .matrix("b")
        .ok_or_else(|| SessionError::runtime(198, "fixreg-core missing e(b)"))?;
    let v_mat = fr_res
        .matrix("V")
        .ok_or_else(|| SessionError::runtime(198, "fixreg-core missing e(V)"))?;

    let (b_full, v_full) = embed_fixreg_b_v(
        &mut expanded.spec,
        &active_x_full_indices,
        cons_full_idx,
        &fr_res.status,
        &b_mat.data,
        &v_mat.data,
    )?;

    // `e(ic)`, before `write_solver_double_var` changes the data. With several fixed effects it is
    // worked out when somebody reads it.
    let mut steps_later = None;
    let ic_override: Option<usize> = if !absorb_terms.is_empty()
        && sample.weights().is_none()
        && absorb_terms
            .iter()
            .all(|t| t.intercept && t.slope_vars.is_empty())
    {
        let fit = steps::Fit {
            depvar: &depvar,
            rhs: &parsed_rhs,
            absorb: &absorb_terms,
            has_constant: report_constant,
            sample: &sample,
            singletons: dropped_kept.clone(),
            tol,
            maxiter,
            threads,
        };
        if absorb_terms.len() <= 1 {
            Some(1)
        } else if let Some(number) = steps::later(session.dataset(), fit) {
            steps_later = Some(number);
            None
        } else {
            let solver_rows = solver_map.solver_to_kept();
            let all_solver_kept = dropped_kept.is_empty();
            let groups = code_reghdfe_ic_groups(
                &term_factor_indices,
                &owned_factors,
                solver_rows,
                all_solver_kept,
                threads,
            );
            let copies: Vec<Vec<f64>>;
            let of_solver: &[&[f64]] = if all_solver_kept {
                &columns
            } else {
                let of_solver =
                    |column: &&[f64]| solver_rows.iter().map(|&row| column[row]).collect();
                copies = columns.iter().map(of_solver).collect();
                &copies.iter().map(Vec::as_slice).collect::<Vec<_>>()
            };
            Some(map_cg_iteration_count(
                &groups, of_solver, tol, maxiter, threads,
            ))
        }
    } else {
        None
    };

    let design_spec = expanded.spec;
    drop(columns);
    drop(expanded.full_columns);
    drop(y_vals);
    drop(owned_factors);
    drop(owned_slopes);

    // Save residual variable (`resid` / `resid(name)`) FIRST, then recovered FE variables
    // (`savefe` / `fe1=firm`), matching Stata `reghdfe 6.13.1`'s exact variable creation order.
    let n_obs = session.dataset().n_obs();
    if let Some(rv) = &resid_var {
        let resid_vals = fr_res.resid.as_deref().ok_or_else(|| {
            SessionError::runtime(198, "fixreg-core did not return requested residuals")
        })?;
        write_solver_double_var(session, rv, "Residuals", &solver_map, resid_vals, n_obs)?;
    }

    if want_any_fe {
        let mut fe_iter = fr_res.fe.iter();
        for term in &absorb_terms {
            let Some(base_name) = &term.save_name else {
                continue;
            };
            if term.intercept {
                let fe_vals = fe_iter.next().ok_or_else(|| {
                    SessionError::runtime(
                        198,
                        "fixreg-core returned fewer FE vectors than expected",
                    )
                })?;
                let label = format!("[FE] 1.{}", term.raw_expr);
                write_solver_double_var(session, base_name, &label, &solver_map, fe_vals, n_obs)?;
            }
            for (s_idx, sv) in term.slope_vars.iter().enumerate() {
                let fe_vals = fe_iter.next().ok_or_else(|| {
                    SessionError::runtime(198, "fixreg-core returned fewer FE slope vectors")
                })?;
                let vname = if !term.intercept && term.slope_vars.len() == 1 {
                    base_name.clone()
                } else {
                    format!("{base_name}_slope{}", s_idx + 1)
                };
                let label = format!("[FE] 1.{}#c.{sv}", term.factor_vars.join("#"));
                write_solver_double_var(session, &vname, &label, &solver_map, fe_vals, n_obs)?;
            }
        }
    }

    // Populate exact `reghdfe` `e()` scalars and macros.
    let mut scalars = BTreeMap::new();
    for (k, v) in &fr_res.scalars {
        if v.is_finite() {
            scalars.insert(k.clone(), StataScalar::from_f64(*v));
        } else if matches!(
            k.as_str(),
            "F" | "r2" | "r2_a" | "r2_within" | "r2_a_within"
        ) {
            scalars.insert(k.clone(), StataScalar::Missing(StataMissing::Dot));
        }
    }

    if let Some(ic) = ic_override {
        scalars.insert("ic".to_string(), StataScalar::from_f64(ic as f64));
    } else if steps_later.is_some() {
        scalars.remove("ic");
    }

    // Black-box Stata 19.5 (`reghdfe` 6): `e(N_hdfe)` counts the absorbed terms and
    // `e(N_hdfe_extended)` their intercepts plus slopes (`a(g h##c.z)`: 2 and 3; `noabsorb`:
    // 1 and 1); `e(drop_singletons)` is 1; there is no `e(y_absorbed)`.
    scalars.remove("y_absorbed");
    let (n_hdfe, n_hdfe_extended) = if absorb_terms.is_empty() {
        (1, 1)
    } else {
        (
            absorb_terms.len(),
            absorb_terms
                .iter()
                .map(|t| usize::from(t.intercept) + t.slope_vars.len())
                .sum(),
        )
    };
    scalars.insert("N_hdfe".to_string(), StataScalar::from_f64(n_hdfe as f64));
    scalars.insert(
        "N_hdfe_extended".to_string(),
        StataScalar::from_f64(n_hdfe_extended as f64),
    );
    scalars.insert(
        "drop_singletons".to_string(),
        StataScalar::from_f64(if drop_singletons { 1.0 } else { 0.0 }),
    );

    let absvars_macro = if absorb_terms.is_empty() {
        "_cons".to_string()
    } else {
        absorb_terms
            .iter()
            .map(|t| t.raw_expr.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    };

    let mut macros = BTreeMap::new();
    macros.insert("cmd".to_string(), "reghdfe".to_string());
    macros.insert("depvar".to_string(), depvar.clone());
    macros.insert("absvars".to_string(), absvars_macro);
    macros.insert("predict".to_string(), "reghdfe_p".to_string());
    macros.insert("properties".to_string(), "b V".to_string());
    macros.insert("title".to_string(), "HDFE Linear regression".to_string());
    if let Some(rv) = &resid_var {
        macros.insert("resid".to_string(), rv.clone());
    }
    match &effective_vce {
        ReghdfeVce::Unadjusted => {
            macros.insert("vce".to_string(), "ols".to_string());
        }
        ReghdfeVce::Robust => {
            macros.insert("vce".to_string(), "robust".to_string());
            macros.insert("vcetype".to_string(), "Robust".to_string());
        }
        ReghdfeVce::Cluster(cl_vars) => {
            macros.insert("vce".to_string(), "cluster".to_string());
            macros.insert("vcetype".to_string(), "Robust".to_string());
            macros.insert("clustvar".to_string(), cl_vars.join(" "));
        }
        ReghdfeVce::Dkraay(_) => {
            macros.insert("vce".to_string(), "dkraay".to_string());
            macros.insert("vcetype".to_string(), "Robust".to_string());
            macros.insert(
                "clustvar".to_string(),
                dkraay_time.clone().expect("validated"),
            );
        }
    }
    if let Some(w) = &weight {
        macros.insert("wtype".to_string(), w.kind.stata_name().to_string());
        macros.insert("wexp".to_string(), w.stata_wexp());
    }

    let stripes = design_spec.stripes();
    let result = EstimationResult {
        cmd: "reghdfe".to_string(),
        depvar,
        title: "HDFE Linear regression".to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices: BTreeMap::new(),
        esample: solver_map.esample_mask(),
        design: design_spec,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: true,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };

    // Not that of the fit before
    session.e_returns_mut().scalars.forget_later();
    result.publish_owned_with_display(session, level, display)?;
    if let Some(number) = steps_later {
        session.let_go_of_old_data();
        session.e_returns_mut().set_later_scalar("ic", number);
    }
    Ok(())
}

/// Options Stata 19.5 `reghdfe` accepts (black-box `r(0)`) that Rustata does not implement:
/// the canonical name for a named `r(199)`.
fn reghdfe_unimplemented_option(lower: &str) -> Option<&'static str> {
    const NAMES: &[(&str, usize)] = &[
        ("iterate", 7),
        ("prune", 5),
        ("transform", 5),
        ("dofadjustments", 3),
        ("groupvar", 5),
        ("compact", 7),
        ("poolsize", 4),
        ("nosample", 8),
        ("timeit", 6),
        ("baselevels", 10),
        ("allbaselevels", 13),
        ("emptycells", 10),
        ("vsquish", 7),
        ("cformat", 7),
        ("pformat", 7),
        ("sformat", 7),
        ("nolstretch", 10),
        ("fastregress", 11),
        ("keepmata", 8),
        ("parallel", 8),
        ("nofvlabel", 9),
        ("fvwrap", 6),
        ("fvwrapon", 8),
        ("noci", 4),
        ("nopvalues", 9),
        ("coeflegend", 10),
        ("selegend", 8),
        ("noabsorb2", 9),
        ("precondition", 12),
        ("preconditioner", 14),
        ("abort", 5),
        ("nowarn", 6),
    ];
    NAMES
        .iter()
        .find(|(name, min)| lower.len() >= *min && name.starts_with(lower))
        .map(|(name, _)| *name)
}

fn write_solver_double_var(
    session: &mut StataSession,
    name: &str,
    label: &str,
    solver_map: &crate::estimation::sample::SolverSampleMap,
    solver_values: &[f64],
    n_obs: usize,
) -> Result<(), SessionError> {
    let projected = solver_map.project_vector_to_original(solver_values)?;
    let mut col = ColumnData::empty_of_type(StataStorageType::Double, n_obs);
    for (row, opt_v) in projected.into_iter().enumerate() {
        if let Some(v) = opt_v
            && v.is_finite()
        {
            col.set_value(row, StataValue::Numeric(StataNum::from_f64(v)))?;
        }
    }
    if session.dataset().variable_index(name).is_some() {
        session.dataset_mut().replace_variable_data(name, col)?;
        session
            .dataset_mut()
            .set_variable_label(name, Some(label.to_string()))?;
        Ok(())
    } else {
        let mut var = StataVariable::new(name, col);
        var.label = Some(label.to_string());
        session.dataset_mut().add_variable(var)
    }
}

/// One observation's value of a fixed-effect factor variable (hashable group key).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum FactorKey<'a> {
    Num(u64),
    Str(&'a [u8]),
}

fn factor_key<'a>(values: &'a BorrowedFactorValues<'_>, row: usize) -> FactorKey<'a> {
    match values {
        BorrowedFactorValues::Num(v) => {
            let x = v[row];
            // `-0.0` and `0.0` are one level.
            FactorKey::Num(if x == 0.0 { 0 } else { x.to_bits() })
        }
        BorrowedFactorValues::Str { bytes, offsets } => {
            let start = offsets[row] as usize;
            let end = offsets[row + 1] as usize;
            FactorKey::Str(&bytes[start..end])
        }
    }
}

/// Code one intercept-only absorb term into dense `u32` levels (`0..n_levels`) with zero per-row
/// heap allocations for single-factor terms (the common `absorb(fe1 fe2)` case).
fn code_one_ic_group(
    factors: &[usize],
    owned_factors: &[BorrowedFactorValues<'_>],
    solver_rows: &[usize],
    all_solver_kept: bool,
) -> (Vec<u32>, usize) {
    let n = solver_rows.len();
    if factors.len() == 1 {
        match &owned_factors[factors[0]] {
            BorrowedFactorValues::Num(v) => {
                let slice = v.as_ref();
                // Fast direct-mapped table for dense integer FE codes (e.g. `1..50_000`).
                let mut min_i = i64::MAX;
                let mut max_i = i64::MIN;
                let mut all_dense_int = n > 0;
                if all_solver_kept {
                    for &x in slice {
                        let xi = x as i64;
                        if (xi as f64) != x {
                            all_dense_int = false;
                            break;
                        }
                        if xi < min_i {
                            min_i = xi;
                        }
                        if xi > max_i {
                            max_i = xi;
                        }
                    }
                } else {
                    for &ki in solver_rows {
                        let x = slice[ki];
                        let xi = x as i64;
                        if (xi as f64) != x {
                            all_dense_int = false;
                            break;
                        }
                        if xi < min_i {
                            min_i = xi;
                        }
                        if xi > max_i {
                            max_i = xi;
                        }
                    }
                }
                if all_dense_int
                    && let Some(span) = max_i.checked_sub(min_i).and_then(|d| d.checked_add(1))
                    && (1..=2_000_000).contains(&span)
                {
                    let mut lut = vec![u32::MAX; span as usize];
                    let mut levels = Vec::with_capacity(n);
                    let mut next = 0u32;
                    if all_solver_kept {
                        for &x in slice {
                            let idx = (x as i64 - min_i) as usize;
                            let code = lut[idx];
                            if code == u32::MAX {
                                lut[idx] = next;
                                levels.push(next);
                                next += 1;
                            } else {
                                levels.push(code);
                            }
                        }
                    } else {
                        for &ki in solver_rows {
                            let idx = (slice[ki] as i64 - min_i) as usize;
                            let code = lut[idx];
                            if code == u32::MAX {
                                lut[idx] = next;
                                levels.push(next);
                                next += 1;
                            } else {
                                levels.push(code);
                            }
                        }
                    }
                    return (levels, next as usize);
                }
                let mut codes: HashMap<u64, u32> = HashMap::new();
                let mut levels = Vec::with_capacity(n);
                if all_solver_kept {
                    for &x in slice {
                        let key = if x == 0.0 { 0 } else { x.to_bits() };
                        let next = codes.len() as u32;
                        levels.push(*codes.entry(key).or_insert(next));
                    }
                } else {
                    for &ki in solver_rows {
                        let x = slice[ki];
                        let key = if x == 0.0 { 0 } else { x.to_bits() };
                        let next = codes.len() as u32;
                        levels.push(*codes.entry(key).or_insert(next));
                    }
                }
                return (levels, codes.len());
            }
            BorrowedFactorValues::Str { bytes, offsets } => {
                let mut codes: HashMap<&[u8], u32> = HashMap::new();
                let mut levels = Vec::with_capacity(n);
                for &ki in solver_rows {
                    let s = &bytes[offsets[ki] as usize..offsets[ki + 1] as usize];
                    let next = codes.len() as u32;
                    levels.push(*codes.entry(s).or_insert(next));
                }
                return (levels, codes.len());
            }
        }
    }
    let mut codes: HashMap<Vec<FactorKey<'_>>, u32> = HashMap::new();
    let levels: Vec<u32> = solver_rows
        .iter()
        .map(|&ki| {
            let key: Vec<FactorKey<'_>> = factors
                .iter()
                .map(|&f| factor_key(&owned_factors[f], ki))
                .collect();
            let next = codes.len() as u32;
            *codes.entry(key).or_insert(next)
        })
        .collect();
    (levels, codes.len())
}

fn code_reghdfe_ic_groups(
    term_factor_indices: &[Vec<usize>],
    owned_factors: &[BorrowedFactorValues<'_>],
    solver_rows: &[usize],
    all_solver_kept: bool,
    threads: usize,
) -> Vec<(Vec<u32>, usize)> {
    #[cfg(not(target_arch = "wasm32"))]
    if threads > 1
        && term_factor_indices.len() > 1
        && solver_rows.len() >= crate::parallel::PARALLEL_OLS_ROW_THRESHOLD
    {
        use rayon::prelude::*;
        if let Some(groups) = crate::parallel::try_run_in_pool(threads, || {
            term_factor_indices
                .par_iter()
                .map(|factors| {
                    code_one_ic_group(factors, owned_factors, solver_rows, all_solver_kept)
                })
                .collect()
        }) {
            return groups;
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = threads;
    term_factor_indices
        .iter()
        .map(|factors| code_one_ic_group(factors, owned_factors, solver_rows, all_solver_kept))
        .collect()
}

/// Compensated (Neumaier) sum of `x[i] * y[i]`, standing in for Mata's quad-precision sums.
fn quad_dot(x: &[f64], y: &[f64]) -> f64 {
    let (mut sum, mut comp) = (0.0f64, 0.0f64);
    for (a, b) in x.iter().zip(y) {
        let term = a * b;
        let t = sum + term;
        if sum.abs() >= term.abs() {
            comp += (sum - t) + term;
        } else {
            comp += (term - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

/// Two-pass sample standard deviation (`n - 1`); `0` for fewer than two values.
fn sample_sd(x: &[f64]) -> f64 {
    if x.len() < 2 {
        return 0.0;
    }
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let ss: f64 = x.iter().map(|v| (v - mean) * (v - mean)).sum();
    let sd = (ss / (n - 1.0)).sqrt();
    if sd.is_finite() { sd } else { 0.0 }
}

/// `e(ic)` of reghdfe 6's default solver (`technique(map)`, `transform(symmetric_kaczmarz)`,
/// `acceleration(conjugate_gradient)`, `poolsize(10)`), reproduced from its MIT-licensed
/// algorithm for unweighted intercept-only fixed effects: one FE converges at iteration 1;
/// otherwise every column runs conjugate gradient on the symmetric-Kaczmarz projection
/// (project FE 1..G then G-1..1 by group means) and stops at the first iteration whose
/// Hestenes error `sqrt(max(alpha * ssr / improvement_potential))` is `<= tol`. Up to
/// `poolsize` columns iterate jointly (the maximum error decides); wider designs take the
/// largest per-column count. `groups[g] = (level of each row, number of levels)`.
///
/// Every column is first divided by `max(sd, 1e-3)` (sample standard deviation), and an
/// iteration's `alpha * ssr` counts as zero below `1e-15` in those standardized units. That
/// makes `e(ic)` invariant to unit changes, which black-box Stata 19.5 confirms. Scaling a
/// 320-row two-FE design by `s` gives `e(ic)` 11/12/12 at `tolerance()` 1e-8/1e-10/1e-14
/// for every `s >= 1e-3` up to 1e8. Below the floor the count falls (`s = 1e-6`: 9,
/// `1e-9`: 4, `1e-12`: 1), and constant offsets on `y` leave it unchanged. With
/// `max(sd, 1e-3)` and the `1e-15` cut-off this rule reproduces all 66 probed
/// (scale, offset, tolerance) counts.
fn map_cg_iteration_count(
    groups: &[(Vec<u32>, usize)],
    columns: &[&[f64]],
    tol: f64,
    maxiter: usize,
    threads: usize,
) -> usize {
    const POOLSIZE: usize = 10;
    if groups.len() <= 1 {
        return 1;
    }
    let inv_counts: Vec<Vec<f64>> = groups
        .iter()
        .map(|(levels, n_levels)| {
            let mut c = vec![0.0f64; *n_levels];
            for &l in levels {
                c[l as usize] += 1.0;
            }
            for v in &mut c {
                if *v > 0.0 {
                    *v = 1.0 / *v;
                }
            }
            c
        })
        .collect();
    let max_levels = groups.iter().map(|(_, nl)| *nl).max().unwrap_or(0);

    let project_out = |g: usize, ans: &mut [f64], sums: &mut [f64]| {
        let (levels, n_levels) = &groups[g];
        let s = &mut sums[..*n_levels];
        s.fill(0.0);
        for (&v, &l) in ans.iter().zip(levels) {
            s[l as usize] += v;
        }
        for (sv, &inv_c) in s.iter_mut().zip(&inv_counts[g]) {
            *sv *= inv_c;
        }
        for (v, &l) in ans.iter_mut().zip(levels) {
            *v -= s[l as usize];
        }
    };

    // Symmetric-Kaczmarz projection `out = y - T(y)` reusing `ans` and `sums` scratch buffers.
    let projection_into = |y: &[f64], ans: &mut [f64], out: &mut [f64], sums: &mut [f64]| {
        ans.copy_from_slice(y);
        let last = groups.len() - 1;
        for g in 0..=last {
            project_out(g, ans, sums);
        }
        for g in (0..last).rev() {
            project_out(g, ans, sums);
        }
        for ((dst, &yi), &ai) in out.iter_mut().zip(y).zip(ans.iter()) {
            *dst = yi - ai;
        }
    };

    struct ColCgState {
        r: Vec<f64>,
        u: Vec<f64>,
        v: Vec<f64>,
        ans: Vec<f64>,
        sums: Vec<f64>,
        ssr: f64,
        improvement: f64,
    }

    let step_state = |st: &mut ColCgState| -> f64 {
        projection_into(&st.u, &mut st.ans, &mut st.v, &mut st.sums);
        let alpha = st.ssr / quad_dot(&st.u, &st.v).max(f64::EPSILON);
        let recent = alpha * st.ssr;
        st.improvement -= recent;
        for (ri, &vi) in st.r.iter_mut().zip(&st.v) {
            *ri -= alpha * vi;
        }
        let ssr_old = st.ssr;
        st.ssr = quad_dot(&st.r, &st.r);
        let beta = st.ssr / ssr_old.max(f64::EPSILON);
        for (ui, &ri) in st.u.iter_mut().zip(&st.r) {
            *ui = ri + beta * *ui;
        }
        let numerator = if recent.abs() < 1e-15 { 0.0 } else { recent };
        let denominator = if st.improvement.is_nan() {
            f64::EPSILON
        } else {
            st.improvement
        };
        numerator / denominator.max(f64::EPSILON)
    };

    let init_state = |y: &[f64]| -> ColCgState {
        let n = y.len();
        let improvement = quad_dot(y, y);
        let mut r = vec![0.0f64; n];
        let mut ans = vec![0.0f64; n];
        let mut sums = vec![0.0f64; max_levels];
        projection_into(y, &mut ans, &mut r, &mut sums);
        let ssr = quad_dot(&r, &r);
        let u = r.clone();
        let v = vec![0.0f64; n];
        ColCgState {
            r,
            u,
            v,
            ans,
            sums,
            ssr,
            improvement,
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    let n_obs = columns.first().map_or(0, |c| c.len());
    let run = |pool: &[&[f64]]| -> usize {
        #[cfg(not(target_arch = "wasm32"))]
        let use_par =
            threads > 1 && pool.len() > 1 && n_obs >= crate::parallel::PARALLEL_OLS_ROW_THRESHOLD;
        #[cfg(not(target_arch = "wasm32"))]
        if use_par {
            use rayon::prelude::*;
            if let Some(iters) = crate::parallel::try_run_in_pool(threads, || {
                let mut states: Vec<ColCgState> = pool.par_iter().map(|&y| init_state(y)).collect();
                for iter in 1..=maxiter {
                    let worst = states
                        .par_iter_mut()
                        .map(&step_state)
                        .reduce(|| 0.0f64, f64::max);
                    if worst.sqrt() <= tol {
                        return iter;
                    }
                }
                maxiter
            }) {
                return iters;
            }
        }
        let mut states: Vec<ColCgState> = pool.iter().map(|&y| init_state(y)).collect();
        for iter in 1..=maxiter {
            let mut worst = 0.0f64;
            for st in &mut states {
                worst = worst.max(step_state(st));
            }
            if worst.sqrt() <= tol {
                return iter;
            }
        }
        maxiter
    };

    let standardize_one = |col: &[f64]| -> Vec<f64> {
        let scale = sample_sd(col).max(1e-3);
        col.iter().map(|&v| v / scale).collect()
    };
    #[cfg(not(target_arch = "wasm32"))]
    let standardized: Vec<Vec<f64>> =
        if threads > 1 && columns.len() > 1 && n_obs >= crate::parallel::PARALLEL_OLS_ROW_THRESHOLD
        {
            use rayon::prelude::*;
            crate::parallel::try_run_in_pool(threads, || {
                columns.par_iter().map(|&c| standardize_one(c)).collect()
            })
            .unwrap_or_else(|| columns.iter().map(|&c| standardize_one(c)).collect())
        } else {
            columns.iter().map(|&c| standardize_one(c)).collect()
        };
    #[cfg(target_arch = "wasm32")]
    let standardized: Vec<Vec<f64>> = {
        let _ = threads;
        columns.iter().map(|&c| standardize_one(c)).collect()
    };

    let std_slices: Vec<&[f64]> = standardized.iter().map(Vec::as_slice).collect();
    if std_slices.len() <= POOLSIZE {
        run(&std_slices)
    } else {
        std_slices
            .iter()
            .map(|c| run(std::slice::from_ref(c)))
            .max()
            .unwrap_or(0)
    }
}

fn parse_reghdfe_vce(arg: &str) -> Result<ReghdfeVce, SessionError> {
    let tokens: Vec<&str> = arg.split_whitespace().collect();
    if tokens.is_empty() {
        return Err(SessionError::syntax("vce() requires a variance type"));
    }
    let kind = tokens[0].to_ascii_lowercase();
    if kind == "ols" || ("unadjusted".starts_with(&kind) && kind.len() >= 2) {
        if tokens.len() != 1 {
            return Err(SessionError::syntax("vce(unadjusted) takes no arguments"));
        }
        return Ok(ReghdfeVce::Unadjusted);
    }
    if "robust".starts_with(&kind) && !kind.is_empty() {
        if tokens.len() != 1 {
            return Err(SessionError::syntax("vce(robust) takes no arguments"));
        }
        return Ok(ReghdfeVce::Robust);
    }
    if "cluster".starts_with(&kind) && kind.len() >= 2 {
        if tokens.len() < 2 {
            return Err(SessionError::syntax(
                "vce(cluster ...) requires at least one cluster variable",
            ));
        }
        return Ok(ReghdfeVce::Cluster(
            tokens[1..].iter().map(|s| (*s).to_string()).collect(),
        ));
    }
    if kind == "dkraay" {
        if tokens.len() > 2 {
            return Err(SessionError::syntax(
                "vce(dkraay [#]) accepts at most one bandwidth",
            ));
        }
        let bw = if tokens.len() == 2 {
            let v: usize = tokens[1].parse().map_err(|_| {
                SessionError::syntax(format!("invalid dkraay bandwidth `{}`", tokens[1]))
            })?;
            if v == 0 {
                return Err(SessionError::syntax("dkraay bandwidth must be positive"));
            }
            Some(v)
        } else {
            None
        };
        return Ok(ReghdfeVce::Dkraay(bw));
    }
    if kind == "conley" {
        return Err(SessionError::not_implemented("Conley VCE is not supported"));
    }
    Err(SessionError::syntax(format!(
        "vce({arg}) is not supported on reghdfe"
    )))
}

fn strip_ci_prefix<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    s.get(..prefix.len())
        .filter(|head| head.eq_ignore_ascii_case(prefix))
        .map(|_| &s[prefix.len()..])
}

fn validate_plain_var(name: &str, context: &str) -> Result<(), SessionError> {
    if !is_valid_stata_varname(name) {
        return Err(SessionError::syntax(format!(
            "invalid variable `{name}` in absorb term `{context}`"
        )));
    }
    Ok(())
}

fn split_first_var_token(raw: &str) -> Result<(String, &str), SessionError> {
    crate::estimation::factor::split_first_var_token(raw)
}
