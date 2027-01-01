//! Postestimation specification & binary-classification diagnostics (`lroc`, `linktest`).
//!
//! Black-box verified against StataNow/SE 19.5:
//! - [`exec_lroc`]: ROC curve and area under the curve after `logit` / `logistic` / `probit` /
//!   `dprobit` / `ivprobit` (including `svy:`), or directly from a `1 x k` coefficient vector
//!   via `beta(matname)` (first contiguous equation only). In graph mode (`!nograph`), renders
//!   the ROC curve and diagonal reference line through the native `twoway` engine so `graph export`,
//!   `name()`, and `saving()` work identically to Stata.
//! - [`exec_linktest`]: Pregibon's specification link test (`_hat`, `_hatsq`), including `svy:`,
//!   preserving active estimation results `e()`, `e(sample)`, and dataset cleanliness `c(changed)`.

use crate::commands::{abbreviated_variable_index, eval_row_mask, extract_if_in, split_options};
use crate::dataset::ts_ops::{materialize_ts_columns, parse_ts_varname, with_ts_columns};
use crate::dataset::{
    ColumnData, PackedCol, StataDataset, StataNum, StataStorageType, StataValue, StataVariable,
};
use crate::estimation::factor::{eval_factor_expr, factor_expr_var_refs};
use crate::estimation::ml_common::abbrev;
use crate::estimation::predict::add_prediction_variable;
use crate::estimation::result::PredictionLink;
use crate::estimation::sample::{
    WeightKind, extract_weight_clause, extract_weight_clause_with_default,
};
use crate::runtime::ado_loader::{OptionToken, split_option_tokens};
use crate::runtime::expr::{eval_expr, parse_expr};
use crate::session::{MatrixCell, SessionError, StataMissing, StataScalar, StataSession};

// ---------------------------------------------------------------------------------------------
// lroc
// ---------------------------------------------------------------------------------------------

struct LrocGraphSpec {
    rlopts: Option<String>,
    curve_opts: Vec<OptionToken>,
    global_opts: Vec<OptionToken>,
    addplot: Option<String>,
}

/// Execute `lroc [depvar] [if] [in] [weight] [, all nograph beta(matname) <twoway_options>]`.
#[allow(clippy::too_many_lines)]
pub fn exec_lroc(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut use_all = false;
    let mut nograph = false;
    let mut beta_mat: Option<String> = None;
    let mut rlopts: Option<String> = None;
    let mut other_opts: Vec<OptionToken> = Vec::new();

    for opt in split_option_tokens(opts_raw) {
        let name = opt.name.as_str();
        if name == "all" {
            opt.no_arg()?;
            use_all = true;
        } else if abbrev(name, "nograph", 3) {
            opt.no_arg()?;
            nograph = true;
        } else if name == "beta" {
            let mat = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    SessionError::runtime(198, "option beta() requires a matrix name")
                })?;
            if beta_mat.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option beta() specified more than once",
                ));
            }
            beta_mat = Some(mat.to_string());
        } else if abbrev(name, "rlopts", 4) {
            let arg = opt
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::runtime(198, "option rlopts() requires ()"))?;
            rlopts = Some(arg.trim().to_string());
        } else {
            other_opts.push(opt);
        }
    }

    // Active-estimation mode validates active estimator before unknown-option errors (Stata r(301)).
    if beta_mat.is_none() {
        let e_cmd = session
            .e_returns()
            .get_macro("cmd")
            .unwrap_or("")
            .to_string();
        if !matches!(
            e_cmd.as_str(),
            "logit" | "logistic" | "probit" | "dprobit" | "ivprobit"
        ) {
            return Err(SessionError::runtime(301, "last estimates not found"));
        }
    }

    // Validate graph options: disallowed with `nograph` (r(198)); `by()` is r(191); `play()` is
    // r(601); otherwise classify into curve vs global twoway options or reject with r(198).
    let graph_spec = if nograph {
        if rlopts.is_some() {
            return Err(SessionError::runtime(
                198,
                "option rlopts() not allowed with nograph",
            ));
        }
        if let Some(first) = other_opts.first() {
            return Err(SessionError::option_not_allowed(&first.name));
        }
        None
    } else {
        let mut curve_opts = Vec::new();
        let mut global_opts = Vec::new();
        let mut addplot = None;
        for opt in other_opts {
            let name = opt.name.as_str();
            if name == "by" {
                return Err(SessionError::runtime(191, "option by() not allowed"));
            }
            if name == "play" {
                let target = opt.arg.as_deref().unwrap_or("").trim();
                return Err(SessionError::runtime(
                    601,
                    format!("file {target} not found"),
                ));
            }
            if abbrev(name, "addplot", 5) {
                let arg = opt
                    .arg
                    .as_deref()
                    .ok_or_else(|| SessionError::runtime(198, "option addplot() requires ()"))?;
                addplot = Some(arg.trim().to_string());
            } else if is_lroc_curve_option(name, opt.arg.as_deref()) {
                curve_opts.push(opt);
            } else if is_lroc_global_graph_option(name, opt.arg.is_some()) {
                global_opts.push(opt);
            } else {
                return Err(SessionError::option_not_allowed(&opt.name));
            }
        }
        Some(LrocGraphSpec {
            rlopts,
            curve_opts,
            global_opts,
            addplot,
        })
    };

    let (body_no_wt, wt_spec) =
        extract_weight_clause_with_default(main_raw, WeightKind::Frequency)?;
    let (varlist_raw, if_expr, in_range) = extract_if_in(body_no_wt.trim())?;
    let var_tokens: Vec<&str> = varlist_raw.split_whitespace().collect();
    if var_tokens.len() > 1 {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    let explicit_dep = var_tokens.first().copied();

    let (depvar, r_n, area, roc_pts) = if let Some(ref mat_name) = beta_mat {
        exec_lroc_beta(
            session,
            explicit_dep,
            mat_name,
            if_expr.as_deref(),
            in_range.as_ref(),
            wt_spec.as_ref(),
        )?
    } else {
        if use_all && (if_expr.is_some() || in_range.is_some()) {
            return Err(SessionError::runtime(
                198,
                "option all not allowed with if or in",
            ));
        }
        exec_lroc_active(
            session,
            explicit_dep,
            if_expr.as_deref(),
            in_range.as_ref(),
            wt_spec.as_ref(),
            use_all,
        )?
    };

    if let Some(gspec) = graph_spec {
        render_lroc_graph(session, area, &roc_pts, &gspec)?;
    }

    publish_lroc_results(session, &depvar, r_n, area);
    Ok(())
}

type LrocOutcome = (String, f64, f64, Vec<(f64, f64)>);

#[allow(clippy::too_many_lines)]
fn exec_lroc_active(
    session: &mut StataSession,
    explicit_dep: Option<&str>,
    if_expr: Option<&str>,
    in_range: Option<&crate::commands::InRange>,
    wt_spec: Option<&crate::estimation::WeightSpec>,
    use_all: bool,
) -> Result<LrocOutcome, SessionError> {
    let e_cmd = session
        .e_returns()
        .get_macro("cmd")
        .unwrap_or("")
        .to_string();
    if !matches!(
        e_cmd.as_str(),
        "logit" | "logistic" | "probit" | "dprobit" | "ivprobit"
    ) {
        return Err(SessionError::runtime(301, "last estimates not found"));
    }
    session.materialize_deferred_esample();
    let model = session
        .active_estimation()
        .cloned()
        .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;

    if let Some(dep_tok) = explicit_dep {
        let resolved_dep = resolve_numeric_depvar(session, dep_tok)?;
        if resolved_dep != model.depvar {
            return Err(SessionError::runtime(
                198,
                format!("depvar {dep_tok} does not match e(depvar) {}", model.depvar),
            ));
        }
    }

    // Weight resolution: explicit [fw=...] overrides model weight; other explicit weights are
    // r(101). Inherited fweight or iweight are allowed; inherited pweight/aweight are r(101).
    let wt = resolve_lroc_weights(session, wt_spec, true)?;

    // Special path for `ivprobit` (MLE conditional `pr`; `twostep` returns r(321) via predict).
    if e_cmd == "ivprobit" {
        return exec_lroc_ivprobit(session, &model, if_expr, in_range, &wt, use_all);
    }

    // Offset / exposure from active model.
    let offset_spec: Option<(String, bool)> = session
        .e_returns()
        .get_macro("offset")
        .or_else(|| session.e_returns().get_macro("offset1"))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|raw| {
            if let Some(inner) = raw.strip_prefix("ln(").and_then(|s| s.strip_suffix(')')) {
                (inner.trim().to_string(), true)
            } else {
                (raw.to_string(), false)
            }
        });

    if model.design.columns.len() != model.b.len() {
        return Err(SessionError::runtime(
            459,
            "estimation design does not match e(b)",
        ));
    }

    // Collect any TS terms needed for design / depvar / offset so TS-operated models (`L.x`) work.
    let mut ts_terms = collect_design_ts_terms(&model.design, &model.depvar, offset_spec.as_ref());
    if let Some(w_raw) = &wt.raw_expr {
        collect_expr_ts_terms(w_raw, &mut ts_terms);
    }
    if let Some(if_s) = if_expr {
        collect_expr_ts_terms(if_s, &mut ts_terms);
    }

    let is_probit = matches!(model.prediction_link, PredictionLink::Probit);
    let norm = statrs::distribution::Normal::new(0.0, 1.0).expect("standard normal");
    let link_fn = |eta: f64| -> f64 {
        if is_probit {
            statrs::distribution::ContinuousCDF::cdf(&norm, eta)
        } else {
            logistic_cdf(eta)
        }
    };

    let (r_n, area, roc_pts) = with_ts_columns(session, true, |session| {
        if !ts_terms.is_empty() {
            materialize_ts_columns(session, &ts_terms)?;
        }
        let if_in_mask = eval_row_mask(session, if_expr, in_range)?;
        let n_obs = session.dataset().n_obs();
        let live_esample: Vec<bool> = match session.e_sample() {
            Some(live) if live.len() == n_obs => live.to_vec(),
            _ => vec![false; n_obs],
        };
        let restrict_esample = !use_all && if_expr.is_none() && in_range.is_none();

        let dep_idx = session
            .dataset()
            .variable_index(&model.depvar)
            .ok_or_else(|| {
                SessionError::runtime(111, format!("variable {} not found", model.depvar))
            })?;
        if !session.dataset().variables()[dep_idx].data().is_numeric() {
            return Err(SessionError::runtime(198, "depvar must be numeric"));
        }

        let mut pairs: Vec<(f64, bool, f64)> = Vec::new();
        let mut design_rows = model.design.rows(session.dataset());
        for (row, &in_esample) in live_esample.iter().enumerate().take(n_obs) {
            if !if_in_mask.get(row).copied().unwrap_or(false) {
                continue;
            }
            if restrict_esample && !in_esample {
                continue;
            }
            let Some(yv) = numeric_at(session, dep_idx, row) else {
                continue;
            };
            let Some(w) = eval_lroc_weight(session, &wt, row)? else {
                continue;
            };
            let off = match &offset_spec {
                Some((ov, is_log)) => {
                    let ov_idx = session.dataset().variable_index(ov).ok_or_else(|| {
                        SessionError::runtime(111, format!("variable {ov} not found"))
                    })?;
                    match numeric_at(session, ov_idx, row) {
                        Some(v) if !*is_log || v > 0.0 => {
                            if *is_log {
                                v.ln()
                            } else {
                                v
                            }
                        }
                        _ => continue,
                    }
                }
                None => 0.0,
            };
            let Some(xrow) = design_rows.get(row)? else {
                continue;
            };
            let mut eta = off;
            for (j, col) in model.design.columns.iter().enumerate() {
                if !col.is_omitted {
                    eta += xrow[j] * model.b[j];
                }
            }
            if !eta.is_finite() {
                continue;
            }
            pairs.push((link_fn(eta), yv != 0.0, w));
        }

        let RocStats { n, area, pts } =
            compute_roc_stats(&mut pairs, wt.kind == Some(WeightKind::Frequency))?;
        Ok((n, area, pts))
    })?;

    Ok((model.depvar, r_n, area, roc_pts))
}

fn exec_lroc_ivprobit(
    session: &mut StataSession,
    model: &crate::estimation::EstimationResult,
    if_expr: Option<&str>,
    in_range: Option<&crate::commands::InRange>,
    wt: &LrocWeight,
    use_all: bool,
) -> Result<LrocOutcome, SessionError> {
    if model.macros.get("method").map(String::as_str) == Some("twostep") {
        return Err(SessionError::runtime(
            321,
            "lroc is not valid after ivprobit, twostep",
        ));
    }
    let was_dirty = session.dataset().is_dirty();
    let tmp_pr = unique_temp_varname(session, "__rustata_lroc_ivp");
    let mut ts_terms = collect_design_ts_terms(&model.design, &model.depvar, None);
    if let Some(w_raw) = &wt.raw_expr {
        collect_expr_ts_terms(w_raw, &mut ts_terms);
    }
    if let Some(if_s) = if_expr {
        collect_expr_ts_terms(if_s, &mut ts_terms);
    }

    let res = with_ts_columns(session, true, |session| {
        if !ts_terms.is_empty() {
            materialize_ts_columns(session, &ts_terms)?;
        }
        let pred_res = crate::estimation::ivprobit::predict_ivprobit(
            session,
            model,
            &format!("double {tmp_pr}, pr"),
        );
        if let Err(e) = pred_res {
            let _ = session.dataset_mut().remove_variable(&tmp_pr);
            return Err(e);
        }
        let compute = (|| {
            let if_in_mask = eval_row_mask(session, if_expr, in_range)?;
            let n_obs = session.dataset().n_obs();
            let live_esample: Vec<bool> = match session.e_sample() {
                Some(live) if live.len() == n_obs => live.to_vec(),
                _ => vec![false; n_obs],
            };
            let restrict_esample = !use_all && if_expr.is_none() && in_range.is_none();
            let dep_idx = session
                .dataset()
                .variable_index(&model.depvar)
                .ok_or_else(|| {
                    SessionError::runtime(111, format!("variable {} not found", model.depvar))
                })?;
            let pr_idx = session.dataset().variable_index(&tmp_pr).ok_or_else(|| {
                SessionError::runtime(111, format!("variable {tmp_pr} not found"))
            })?;
            let mut pairs: Vec<(f64, bool, f64)> = Vec::new();
            for (row, &in_esample) in live_esample.iter().enumerate().take(n_obs) {
                if !if_in_mask.get(row).copied().unwrap_or(false) {
                    continue;
                }
                if restrict_esample && !in_esample {
                    continue;
                }
                let Some(yv) = numeric_at(session, dep_idx, row) else {
                    continue;
                };
                let Some(pv) = numeric_at(session, pr_idx, row) else {
                    continue;
                };
                let Some(w) = eval_lroc_weight(session, wt, row)? else {
                    continue;
                };
                pairs.push((pv, yv != 0.0, w));
            }
            let RocStats { n, area, pts } =
                compute_roc_stats(&mut pairs, wt.kind == Some(WeightKind::Frequency))?;
            Ok((n, area, pts))
        })();
        let _ = session.dataset_mut().remove_variable(&tmp_pr);
        compute
    });
    if !was_dirty {
        session.dataset_mut().mark_clean();
    }
    let (r_n, area, roc_pts) = res?;
    Ok((model.depvar.clone(), r_n, area, roc_pts))
}

#[allow(clippy::too_many_lines)]
fn exec_lroc_beta(
    session: &mut StataSession,
    explicit_dep: Option<&str>,
    mat_name: &str,
    if_expr: Option<&str>,
    in_range: Option<&crate::commands::InRange>,
    wt_spec: Option<&crate::estimation::WeightSpec>,
) -> Result<LrocOutcome, SessionError> {
    let dep_tok = explicit_dep
        .ok_or_else(|| SessionError::runtime(198, "depvar required when beta() is specified"))?;
    let dep_name = resolve_numeric_depvar(session, dep_tok)?;

    let mat = session
        .matrix(mat_name)
        .cloned()
        .ok_or_else(|| SessionError::runtime(111, format!("matrix {mat_name} not found")))?;
    if mat.rows != 1 || mat.cols == 0 {
        return Err(SessionError::runtime(503, "conformability error"));
    }

    let wt = resolve_lroc_weights(session, wt_spec, false)?;

    // Pre-parse only the first contiguous equation of `mat.col_stripes` (Stata black-box parity
    // for multi-equation coefficient vectors such as `biprobit`, `mlogit`, `ologit`, `tobit`).
    enum BetaTerm {
        Constant(f64),
        PlainVar(usize, f64),
        FactorExpr(String, f64),
    }

    let mut ts_terms: Vec<String> = Vec::new();
    if let Some(w_raw) = &wt.raw_expr {
        collect_expr_ts_terms(w_raw, &mut ts_terms);
    }
    if let Some(if_s) = if_expr {
        collect_expr_ts_terms(if_s, &mut ts_terms);
    }

    let first_eq = mat
        .col_stripes
        .first()
        .map(|(eq, _)| eq.as_str())
        .unwrap_or("");

    let (r_n, area, roc_pts) = with_ts_columns(session, true, |session| {
        if !ts_terms.is_empty() {
            materialize_ts_columns(session, &ts_terms)?;
        }
        let mut terms: Vec<BetaTerm> = Vec::new();
        for (j, (eq, col_name)) in mat.col_stripes.iter().enumerate() {
            if eq.as_str() != first_eq {
                break;
            }
            let coef = match mat.values[j] {
                MatrixCell::Finite(v) if v.is_finite() => v,
                _ => {
                    // Black-box Stata 19.5: a missing coefficient in `beta()` yields missing
                    // linear predictor for every observation -> r(2000).
                    return Err(SessionError::runtime(2000, "no observations"));
                }
            };
            let name = col_name.trim();
            if name == "_cons" {
                terms.push(BetaTerm::Constant(coef));
            } else if !name.contains('.') && !name.contains('#') {
                if let Some(idx) = session.dataset().variable_index(name) {
                    terms.push(BetaTerm::PlainVar(idx, coef));
                } else if let Ok(idx) = abbreviated_variable_index(session.dataset(), name) {
                    terms.push(BetaTerm::PlainVar(idx, coef));
                } else {
                    return Err(SessionError::runtime(
                        111,
                        format!("variable {name} not found"),
                    ));
                }
            } else {
                let refs = factor_expr_var_refs(name);
                for (_, base_var) in &refs {
                    if session.dataset().variable_index(base_var).is_none()
                        && abbreviated_variable_index(session.dataset(), base_var).is_err()
                    {
                        return Err(SessionError::runtime(
                            111,
                            format!("variable {base_var} not found"),
                        ));
                    }
                }
                terms.push(BetaTerm::FactorExpr(name.to_string(), coef));
            }
        }

        let if_in_mask = eval_row_mask(session, if_expr, in_range)?;
        let n_obs = session.dataset().n_obs();
        let dep_idx = session
            .dataset()
            .variable_index(&dep_name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {dep_name} not found")))?;

        let mut pairs: Vec<(f64, bool, f64)> = Vec::new();
        for (row, &in_mask) in if_in_mask.iter().enumerate().take(n_obs) {
            if !in_mask {
                continue;
            }
            let Some(yv) = numeric_at(session, dep_idx, row) else {
                continue;
            };
            let Some(w) = eval_lroc_weight(session, &wt, row)? else {
                continue;
            };
            let mut eta = 0.0_f64;
            let mut ok = true;
            for term in &terms {
                match term {
                    BetaTerm::Constant(c) => eta += c,
                    BetaTerm::PlainVar(idx, c) => {
                        let Some(v) = numeric_at(session, *idx, row) else {
                            ok = false;
                            break;
                        };
                        eta += c * v;
                    }
                    BetaTerm::FactorExpr(raw, c) => {
                        match eval_factor_expr(session, raw, Some(row))? {
                            StataNum::Finite(v) => eta += c * v,
                            StataNum::Missing(_) => {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
            }
            if !ok || !eta.is_finite() {
                continue;
            }
            pairs.push((logistic_cdf(eta), yv != 0.0, w));
        }

        let RocStats { n, area, pts } =
            compute_roc_stats(&mut pairs, wt.kind == Some(WeightKind::Frequency))?;
        Ok((n, area, pts))
    })?;

    Ok((dep_name, r_n, area, roc_pts))
}

fn render_lroc_graph(
    session: &mut StataSession,
    area: f64,
    roc_pts: &[(f64, f64)],
    gspec: &LrocGraphSpec,
) -> Result<(), SessionError> {
    if let Some(ref ap) = gspec.addplot
        && !ap.is_empty()
    {
        crate::commands::graphics::validate_twoway_addplot_segment(session, ap)?;
    }

    let n_pts = roc_pts.len().max(2);
    let mut sens_vals: Vec<Option<f64>> = Vec::with_capacity(n_pts);
    let mut fpr_vals: Vec<Option<f64>> = Vec::with_capacity(n_pts);
    if roc_pts.is_empty() {
        sens_vals.extend([Some(0.0), Some(1.0)]);
        fpr_vals.extend([Some(0.0), Some(1.0)]);
    } else {
        for &(fpr, sens) in roc_pts {
            fpr_vals.push(Some(fpr));
            sens_vals.push(Some(sens));
        }
        while sens_vals.len() < 2 {
            fpr_vals.push(Some(1.0));
            sens_vals.push(Some(1.0));
        }
    }
    let mut ref_vals: Vec<Option<f64>> = vec![None; sens_vals.len()];
    ref_vals[0] = Some(0.0);
    ref_vals[1] = Some(1.0);

    let mk_col = |vals: &[Option<f64>]| {
        ColumnData::Double(PackedCol::from(
            vals.iter()
                .map(|opt| match opt {
                    Some(v) if v.is_finite() => StataNum::Finite(*v).to_packed_double(),
                    _ => StataNum::Missing(StataMissing::Dot).to_packed_double(),
                })
                .collect::<Vec<_>>(),
        ))
    };

    let mut plot_ds = StataDataset::new();
    plot_ds.set_obs(sens_vals.len())?;
    let mut v_sens = StataVariable::new("__lroc_sens", mk_col(&sens_vals));
    v_sens.label = Some("Sensitivity".to_string());
    let mut v_fpr = StataVariable::new("__lroc_fpr", mk_col(&fpr_vals));
    v_fpr.label = Some("1 - Specificity".to_string());
    let v_ref = StataVariable::new("__lroc_ref", mk_col(&ref_vals));
    plot_ds.add_variable(v_sens)?;
    plot_ds.add_variable(v_fpr)?;
    plot_ds.add_variable(v_ref)?;

    let fmt_opt = |opt: &OptionToken| -> String {
        match &opt.arg {
            Some(a) => format!("{}({a})", opt.name),
            None => opt.name.clone(),
        }
    };

    let curve_str = if gspec.curve_opts.is_empty() {
        String::new()
    } else {
        let joined: Vec<String> = gspec.curve_opts.iter().map(fmt_opt).collect();
        format!(", {}", joined.join(" "))
    };
    let ref_str = match &gspec.rlopts {
        Some(r) if !r.is_empty() => format!(", {r}"),
        _ => String::new(),
    };

    let has_ytitle = gspec
        .global_opts
        .iter()
        .any(|o| abbrev(o.name.as_str(), "ytitle", 2));
    let has_xtitle = gspec
        .global_opts
        .iter()
        .any(|o| abbrev(o.name.as_str(), "xtitle", 2));
    let has_note = gspec
        .global_opts
        .iter()
        .any(|o| o.name == "note" || abbrev(o.name.as_str(), "caption", 3));
    let has_legend = gspec
        .global_opts
        .iter()
        .any(|o| abbrev(o.name.as_str(), "legend", 3));

    let mut tail_parts: Vec<String> = Vec::new();
    if !has_ytitle {
        tail_parts.push("ytitle(\"Sensitivity\")".to_string());
    }
    if !has_xtitle {
        tail_parts.push("xtitle(\"1 - Specificity\")".to_string());
    }
    if !has_note {
        tail_parts.push(format!("note(\"Area under ROC curve = {area:.4}\")"));
    }
    if !has_legend {
        tail_parts.push("legend(off)".to_string());
    }
    for opt in &gspec.global_opts {
        tail_parts.push(fmt_opt(opt));
    }

    let twoway_cmd = format!(
        "(connected __lroc_sens __lroc_fpr{curve_str}) (line __lroc_ref __lroc_ref{ref_str}), {}",
        tail_parts.join(" ")
    );

    // Swap in the temporary plotting dataset, run native `twoway`, and always restore user data.
    std::mem::swap(session.dataset_mut(), &mut plot_ds);
    let draw_res = crate::commands::graphics::exec_twoway(session, &twoway_cmd);
    std::mem::swap(session.dataset_mut(), &mut plot_ds);
    draw_res
}

fn resolve_numeric_depvar(session: &StataSession, token: &str) -> Result<String, SessionError> {
    if parse_ts_varname(token).is_some() {
        return Ok(token.to_string());
    }
    let ds = session.dataset();
    let idx = if let Some(i) = ds.variable_index(token) {
        i
    } else {
        abbreviated_variable_index(ds, token)?
    };
    let var = &ds.variables()[idx];
    if !var.data().is_numeric() {
        return Err(SessionError::runtime(
            198,
            format!("depvar {} must be numeric", var.name),
        ));
    }
    Ok(var.name.clone())
}

struct LrocWeight {
    kind: Option<WeightKind>,
    ast: Option<crate::runtime::expr::Expr>,
    raw_expr: Option<String>,
}

fn resolve_lroc_weights(
    session: &StataSession,
    wt_spec: Option<&crate::estimation::WeightSpec>,
    inherit_from_est: bool,
) -> Result<LrocWeight, SessionError> {
    if let Some(ws) = wt_spec {
        match ws.kind {
            WeightKind::Frequency => {
                let ast = parse_expr(&ws.expr)?;
                Ok(LrocWeight {
                    kind: Some(WeightKind::Frequency),
                    ast: Some(ast),
                    raw_expr: Some(ws.expr.clone()),
                })
            }
            _ => Err(SessionError::runtime(
                101,
                format!("{} not allowed", ws.kind.stata_name()),
            )),
        }
    } else if inherit_from_est {
        let model_wtype = session
            .e_returns()
            .get_macro("wtype")
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let wexp = session
            .e_returns()
            .get_macro("wexp")
            .unwrap_or("")
            .trim()
            .strip_prefix('=')
            .unwrap_or("")
            .trim()
            .to_string();
        match model_wtype.as_str() {
            "" => Ok(LrocWeight {
                kind: None,
                ast: None,
                raw_expr: None,
            }),
            "fweight" => {
                if wexp.is_empty() {
                    Ok(LrocWeight {
                        kind: None,
                        ast: None,
                        raw_expr: None,
                    })
                } else {
                    let ast = parse_expr(&wexp)?;
                    Ok(LrocWeight {
                        kind: Some(WeightKind::Frequency),
                        ast: Some(ast),
                        raw_expr: Some(wexp),
                    })
                }
            }
            "iweight" => {
                if wexp.is_empty() {
                    Ok(LrocWeight {
                        kind: None,
                        ast: None,
                        raw_expr: None,
                    })
                } else {
                    let ast = parse_expr(&wexp)?;
                    Ok(LrocWeight {
                        kind: Some(WeightKind::Importance),
                        ast: Some(ast),
                        raw_expr: Some(wexp),
                    })
                }
            }
            other => Err(SessionError::runtime(101, format!("{other} not allowed"))),
        }
    } else {
        Ok(LrocWeight {
            kind: None,
            ast: None,
            raw_expr: None,
        })
    }
}

fn eval_lroc_weight(
    session: &StataSession,
    wt: &LrocWeight,
    row: usize,
) -> Result<Option<f64>, SessionError> {
    let Some(ast) = wt.ast.as_ref() else {
        return Ok(Some(1.0));
    };
    let val = match eval_expr(ast, session, Some(row))? {
        StataValue::Numeric(StataNum::Finite(v)) if v.is_finite() => v,
        StataValue::Numeric(_) => return Ok(None),
        StataValue::Str(_) | StataValue::StrBytes(_) | StataValue::StrL(_) => {
            return Err(SessionError::runtime(109, "type mismatch in weight"));
        }
    };
    match wt.kind {
        Some(WeightKind::Frequency) => {
            if val < 0.0 {
                return Err(SessionError::runtime(402, "negative weights encountered"));
            }
            if val == 0.0 {
                return Ok(None);
            }
            if (val - val.round()).abs() > 1e-12 {
                return Err(SessionError::runtime(
                    401,
                    "may not use noninteger frequency weights",
                ));
            }
            Ok(Some(val.round()))
        }
        Some(WeightKind::Importance) => {
            if val <= 0.0 {
                Ok(None)
            } else {
                Ok(Some(val))
            }
        }
        _ => Ok(Some(1.0)),
    }
}

struct RocStats {
    n: f64,
    area: f64,
    pts: Vec<(f64, f64)>,
}

fn compute_roc_stats(
    pairs: &mut [(f64, bool, f64)],
    is_fweight: bool,
) -> Result<RocStats, SessionError> {
    if pairs.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let r_n: f64 = if is_fweight {
        pairs.iter().map(|(_, _, w)| *w).sum()
    } else {
        pairs.len() as f64
    };
    let pos_w: f64 = pairs
        .iter()
        .filter(|(_, y, _)| *y)
        .map(|(_, _, w)| *w)
        .sum();
    let neg_w: f64 = pairs
        .iter()
        .filter(|(_, y, _)| !*y)
        .map(|(_, _, w)| *w)
        .sum();
    if pos_w <= 0.0 || neg_w <= 0.0 {
        return Ok(RocStats {
            n: r_n,
            area: 0.0,
            pts: vec![(0.0, 0.0), (1.0, 1.0)],
        });
    }

    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut tp = 0.0_f64;
    let mut fp = 0.0_f64;
    let mut prev_sens = 0.0_f64;
    let mut prev_fpr = 0.0_f64;
    let mut area = 0.0_f64;
    let mut pts = Vec::with_capacity(pairs.len() + 2);
    pts.push((0.0, 0.0));
    let mut i = 0;
    while i < pairs.len() {
        let score = pairs[i].0;
        while i < pairs.len() && pairs[i].0 == score {
            if pairs[i].1 {
                tp += pairs[i].2;
            } else {
                fp += pairs[i].2;
            }
            i += 1;
        }
        let sens = tp / pos_w;
        let fpr = fp / neg_w;
        pts.push((fpr, sens));
        area += 0.5 * (prev_sens + sens) * (fpr - prev_fpr);
        prev_sens = sens;
        prev_fpr = fpr;
    }
    Ok(RocStats { n: r_n, area, pts })
}

fn publish_lroc_results(session: &mut StataSession, depvar: &str, r_n: f64, area: f64) {
    if session.output_enabled() {
        session.write_output_line("");
        session.write_output_line(&format!("Logistic model for {depvar}"));
        session.write_output_line("");
        session.write_output_line(&format!("number of observations = {:>8}", r_n as i64));
        session.write_output_line(&format!("area under ROC curve   = {:>8.4}", area));
    }
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", StataScalar::from_f64(r_n));
    r.set_scalar("area", StataScalar::from_f64(area));
}

fn logistic_cdf(eta: f64) -> f64 {
    if eta >= 0.0 {
        1.0 / (1.0 + (-eta).exp())
    } else {
        let e = eta.exp();
        e / (1.0 + e)
    }
}

fn numeric_at(session: &StataSession, var_idx: usize, row: usize) -> Option<f64> {
    match session
        .dataset()
        .variables()
        .get(var_idx)?
        .data()
        .get_num(row)
    {
        Some(StataNum::Finite(v)) if v.is_finite() => Some(v),
        _ => None,
    }
}

fn collect_design_ts_terms(
    design: &crate::estimation::FittedDesignSpec,
    depvar: &str,
    offset_spec: Option<&(String, bool)>,
) -> Vec<String> {
    let mut out = Vec::new();
    let mut push_if_ts = |tok: &str| {
        if parse_ts_varname(tok).is_some() && !out.iter().any(|s| s == tok) {
            out.push(tok.to_string());
        }
    };
    push_if_ts(depvar);
    if let Some((ov, _)) = offset_spec {
        push_if_ts(ov);
    }
    for col in &design.columns {
        for comp in &col.components {
            match comp {
                crate::estimation::FittedComponent::Constant => {}
                crate::estimation::FittedComponent::Continuous { var, .. }
                | crate::estimation::FittedComponent::FactorLevel { var, .. } => push_if_ts(var),
            }
        }
    }
    out
}

fn collect_expr_ts_terms(raw_expr: &str, out: &mut Vec<String>) {
    for tok in raw_expr.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.')) {
        if !tok.is_empty() && parse_ts_varname(tok).is_some() && !out.iter().any(|s| s == tok) {
            out.push(tok.to_string());
        }
    }
}

/// Twoway marker/line style options applied to the ROC connected curve segment.
pub(crate) fn is_lroc_curve_option(name: &str, arg: Option<&str>) -> bool {
    if abbrev(name, "connect", 1) {
        return arg.is_some();
    }
    const CURVE_OPTS: &[(&str, usize)] = &[
        ("msymbol", 1),
        ("mcolor", 2),
        ("msize", 4),
        ("mstyle", 3),
        ("mlabel", 4),
        ("mlabposition", 5),
        ("mlabvposition", 5),
        ("mlabsize", 5),
        ("mlabcolor", 5),
        ("mlabgap", 5),
        ("mlabangle", 5),
        ("mlabformat", 5),
        ("mfcolor", 3),
        ("mlcolor", 3),
        ("mlwidth", 3),
        ("mlalign", 3),
        ("color", 3),
        ("fcolor", 2),
        ("lpattern", 2),
        ("lwidth", 2),
        ("lcolor", 2),
        ("lstyle", 2),
        ("lalign", 3),
        ("clpattern", 3),
        ("clwidth", 3),
        ("clcolor", 3),
        ("clstyle", 3),
        ("pstyle", 4),
        ("recast", 6),
        ("xaxis", 3),
        ("yaxis", 3),
        ("jitter", 6),
        ("jitterseed", 7),
    ];
    CURVE_OPTS
        .iter()
        .any(|(full, min_len)| abbrev(name, full, *min_len))
}

/// Graph-level twoway options accepted by `lroc` (matching Stata 19.5 black-box abbreviations).
pub(crate) fn is_lroc_global_graph_option(name: &str, has_arg: bool) -> bool {
    if name == "s" {
        return has_arg;
    }
    const GLOBAL_OPTS: &[(&str, usize)] = &[
        ("title", 1),
        ("subtitle", 3),
        ("note", 4),
        ("caption", 3),
        ("t1title", 2),
        ("t2title", 2),
        ("b1title", 2),
        ("b2title", 2),
        ("l1title", 2),
        ("l2title", 2),
        ("r1title", 2),
        ("r2title", 2),
        ("xtitle", 2),
        ("ytitle", 2),
        ("ttitle", 2),
        ("ztitle", 2),
        ("xlabel", 2),
        ("ylabel", 2),
        ("tlabel", 2),
        ("zlabel", 2),
        ("xtick", 4),
        ("ytick", 4),
        ("ttick", 4),
        ("ztick", 4),
        ("xmtick", 3),
        ("ymtick", 3),
        ("tmtick", 3),
        ("zmtick", 3),
        ("xmlabel", 3),
        ("ymlabel", 3),
        ("tmlabel", 3),
        ("zmlabel", 3),
        ("xscale", 3),
        ("yscale", 3),
        ("tscale", 3),
        ("zscale", 3),
        ("xline", 3),
        ("yline", 3),
        ("tline", 3),
        ("legend", 3),
        ("scheme", 3),
        ("bgcolor", 3),
        ("name", 4),
        ("saving", 6),
        ("nodraw", 6),
        ("draw", 4),
        ("fxsize", 5),
        ("fysize", 5),
        ("xsize", 4),
        ("ysize", 4),
        ("graphregion", 6),
        ("plotregion", 5),
        ("aspectratio", 6),
        ("scale", 5),
        ("text", 4),
        ("ttext", 5),
        ("clegend", 4),
        ("plegend", 4),
    ];
    GLOBAL_OPTS
        .iter()
        .any(|(full, min_len)| abbrev(name, full, *min_len))
}

// ---------------------------------------------------------------------------------------------
// linktest
// ---------------------------------------------------------------------------------------------

/// Execute `linktest [if] [in] [, <model_options>]`.
///
/// Black-box Stata 19.5 semantics:
/// - Validates active single-equation estimation exists (`r(301)` if none; `r(131)` for
///   multi-equation / panel / IV / `rreg` / `fracreg` / `xtmixed` / `xtmelogit`; `r(111)` for
///   `factor` / `pca`).
/// - Rejects varlists and weights with `r(101)`, and pre-existing `_hat` or `_hatsq` with `r(110)`.
/// - Supports `svy:` prefix (preserving `subpop()` and design df).
/// - Computes `_hat` via `predict _hat, xb` (in `session.default_numeric_type()`) and `_hatsq = _hat^2`,
///   refits `[svy:] <e(cmd)> [depvar] _hat _hatsq [inherited weight] [if/in or e(sample)], <opts>`,
///   and returns `r(t) = _b[_hatsq] / _se[_hatsq]` and `r(df) = e(df_r)`.
/// - Restores original `e()`, `e(sample)`, removes `_hat`/`_hatsq`, and preserves `c(changed)`.
#[allow(clippy::too_many_lines)]
pub fn exec_linktest(
    session: &mut StataSession,
    rest: &str,
    depth: usize,
) -> Result<(), SessionError> {
    let e_cmd = session
        .e_returns()
        .get_macro("cmd")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
    let e_cmd2 = session
        .e_returns()
        .get_macro("cmd2")
        .unwrap_or("")
        .trim()
        .to_string();
    let e_prefix = session
        .e_returns()
        .get_macro("prefix")
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let e_subpop = session
        .e_returns()
        .get_macro("subpop")
        .unwrap_or("")
        .trim()
        .to_string();

    let (main_raw, opts_raw) = split_options(rest);
    let (body_no_wt, wt_spec) = extract_weight_clause(main_raw)?;
    if wt_spec.is_some() {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(body_no_wt.trim())?;
    if !varlist_raw.trim().is_empty() {
        return Err(SessionError::runtime(101, "varlist not allowed"));
    }

    if is_linktest_disallowed_r131(&e_cmd) {
        return Err(SessionError::runtime(
            131,
            format!("linktest not allowed after {e_cmd}"),
        ));
    }
    if is_linktest_disallowed_r111(&e_cmd) {
        return Err(SessionError::runtime(
            111,
            format!("linktest not valid after {e_cmd}"),
        ));
    }

    if session.dataset().variable("_hat").is_some() {
        return Err(SessionError::runtime(110, "variable _hat already defined"));
    }
    if session.dataset().variable("_hatsq").is_some() {
        return Err(SessionError::runtime(
            110,
            "variable _hatsq already defined",
        ));
    }

    let refit_cmd = if e_cmd2 == "stcox" || e_cmd == "cox" {
        "stcox".to_string()
    } else if e_cmd2 == "streg" {
        "streg".to_string()
    } else {
        e_cmd.clone()
    };
    let no_depvar_cmd = matches!(refit_cmd.as_str(), "stcox" | "streg" | "var");
    let depvar = if no_depvar_cmd {
        String::new()
    } else {
        let d = session
            .e_returns()
            .get_macro("depvar")
            .unwrap_or("")
            .trim()
            .to_string();
        if d.is_empty() {
            return Err(SessionError::runtime(
                131,
                format!("linktest not allowed after {e_cmd}"),
            ));
        }
        // Multiple dependent variables indicate a multi-equation estimator (`intreg` / `etregress`
        // / `heckman` / `heckprobit` fall through to r(198) in Stata).
        if d.split_whitespace().count() > 1
            && !matches!(
                e_cmd.as_str(),
                "heckman" | "heckprobit" | "etregress" | "intreg"
            )
        {
            return Err(SessionError::runtime(
                131,
                format!("linktest not allowed after {e_cmd}"),
            ));
        }
        d.split_whitespace().next().unwrap_or("").to_string()
    };

    let is_svy = e_prefix == "svy";
    let svy_prefix = if is_svy {
        if e_subpop.is_empty() {
            "svy: ".to_string()
        } else {
            format!("svy, subpop({e_subpop}): ")
        }
    } else {
        String::new()
    };

    // Inherit weights from e(wtype) / e(wexp) for non-svy commands (`svy:` applies `svyset`
    // design weights automatically and rejects inner weight clauses).
    let wt_clause = if is_svy {
        String::new()
    } else {
        let wt = session
            .e_returns()
            .get_macro("wtype")
            .unwrap_or("")
            .trim()
            .to_string();
        let we = session
            .e_returns()
            .get_macro("wexp")
            .unwrap_or("")
            .trim()
            .to_string();
        if !wt.is_empty() && !we.is_empty() {
            if we.starts_with('=') {
                format!(" [{wt}{we}]")
            } else {
                format!(" [{wt}= {we}]")
            }
        } else {
            String::new()
        }
    };

    let was_dirty = session.dataset().is_dirty();
    session.materialize_deferred_esample();
    let orig_snapshot = session.estimation_snapshot();
    let n_obs = session.dataset().n_obs();
    let orig_esample: Vec<bool> = match session.e_sample() {
        Some(live) if live.len() == n_obs => live.to_vec(),
        _ => vec![false; n_obs],
    };

    // Evaluate sample mask cleanly (supporting TS operators inside `if` if any).
    let sample_mask: Vec<bool> = {
        let mut if_ts = Vec::new();
        if let Some(ref s) = if_expr {
            collect_expr_ts_terms(s, &mut if_ts);
        }
        let raw_mask = with_ts_columns(session, true, |session| {
            if !if_ts.is_empty() {
                materialize_ts_columns(session, &if_ts)?;
            }
            eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())
        })?;
        if if_expr.is_none() && in_range.is_none() {
            raw_mask
                .into_iter()
                .zip(orig_esample.iter())
                .map(|(m, &es)| m && es)
                .collect()
        } else {
            raw_mask
        }
    };

    // Black-box Stata 19.5: empty estimation sample (`if 0` or stale `e(sample)`) is r(2001).
    if !sample_mask.iter().any(|&m| m) {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }

    let samp_var = unique_temp_varname(session, "__rustata_lt_samp");
    let mut created_vars: Vec<String> = Vec::new();

    let run_result: Result<(f64, f64), SessionError> = (|| {
        // 1. Compute `_hat` via `quietly predict _hat, xb` (honors default storage type `float`
        //    vs `double`, offsets, factor variables, and TS-operated active estimators).
        crate::runtime::execute_source_at_depth(
            session,
            "<linktest>",
            "quietly predict _hat, xb",
            None,
            depth + 1,
            false,
        )?;
        created_vars.push("_hat".to_string());

        // 2. Compute `_hatsq = _hat^2` in the same numeric storage type as `_hat`.
        let storage = session.default_numeric_type();
        let hat_idx = session
            .dataset()
            .variable_index("_hat")
            .ok_or_else(|| SessionError::runtime(111, "variable _hat not found"))?;
        let mut hatsq_vals: Vec<Option<f64>> = Vec::with_capacity(n_obs);
        for row in 0..n_obs {
            let v = numeric_at(session, hat_idx, row).map(|x| {
                let sq = x * x;
                if storage == StataStorageType::Float {
                    f64::from(sq as f32)
                } else {
                    sq
                }
            });
            hatsq_vals.push(v);
        }
        add_prediction_variable(session, "_hatsq", storage, &hatsq_vals, "")?;
        created_vars.push("_hatsq".to_string());

        // 3. Materialize temporary byte sample mask column so `if`/`in`/original `e(sample)`
        //    are passed safely without re-evaluating macros or colliding with auxiliary `e(sample)`.
        let samp_vals: Vec<Option<f64>> = sample_mask
            .iter()
            .map(|&m| Some(if m { 1.0 } else { 0.0 }))
            .collect();
        add_prediction_variable(session, &samp_var, StataStorageType::Byte, &samp_vals, "")?;
        created_vars.push(samp_var.clone());

        // 4. Execute auxiliary estimation `[svy:] <cmd> [depvar] _hat _hatsq [weights] if samp==1 [, opts]`.
        let aux_cmd = build_linktest_aux_cmd(
            &svy_prefix,
            &refit_cmd,
            &depvar,
            no_depvar_cmd,
            &wt_clause,
            &samp_var,
            opts_raw,
        )?;
        crate::runtime::execute_source_at_depth(
            session,
            "<linktest>",
            &aux_cmd,
            None,
            depth + 1,
            false,
        )?;

        // 5. Extract `r(t) = _b[_hatsq] / _se[_hatsq]` and `r(df) = e(df_r)`.
        let t_val = extract_hatsq_t_stat(session);
        let df_val = match session.e_returns().get_scalar("df_r") {
            Some(StataScalar::Float(v)) if v.is_finite() => *v,
            _ => f64::NAN,
        };
        Ok((t_val, df_val))
    })();

    // Always clean up temporary variables, restore original `e()`, and preserve `c(changed)`.
    for vname in created_vars.into_iter().rev() {
        let _ = session.dataset_mut().remove_variable(&vname);
    }
    session.restore_estimation_snapshot(orig_snapshot);
    if !was_dirty {
        session.dataset_mut().mark_clean();
    }

    let (t_val, df_val) = run_result?;
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("t", StataScalar::from_f64(t_val));
    r.set_scalar("df", StataScalar::from_f64(df_val));
    Ok(())
}

fn extract_hatsq_t_stat(session: &StataSession) -> f64 {
    let Some(b_mat) = session.e_returns().get_matrix("b") else {
        return f64::NAN;
    };
    let Some(v_mat) = session.e_returns().get_matrix("V") else {
        return f64::NAN;
    };
    let Some(idx) = b_mat
        .col_stripes
        .iter()
        .position(|(_, n)| n == "_hatsq" || n == "c._hatsq")
    else {
        return f64::NAN;
    };
    let k = b_mat.cols;
    let b = match b_mat.values.get(idx) {
        Some(MatrixCell::Finite(v)) if v.is_finite() => *v,
        _ => return f64::NAN,
    };
    let var = match v_mat.values.get(idx * k + idx) {
        Some(MatrixCell::Finite(v)) if v.is_finite() && *v > 0.0 => *v,
        _ => return f64::NAN,
    };
    b / var.sqrt()
}

fn unique_temp_varname(session: &StataSession, base: &str) -> String {
    if session.dataset().variable(base).is_none() {
        return base.to_string();
    }
    let mut i = 1usize;
    loop {
        let cand = format!("{base}_{i}");
        if session.dataset().variable(&cand).is_none() {
            return cand;
        }
        i += 1;
    }
}

fn build_linktest_aux_cmd(
    svy_prefix: &str,
    refit_cmd: &str,
    depvar: &str,
    no_depvar_cmd: bool,
    wt_clause: &str,
    samp_var: &str,
    opts_raw: &str,
) -> Result<String, SessionError> {
    let opts_trimmed = opts_raw.trim();
    if refit_cmd == "meglm" {
        // Black-box Stata 19.5: `linktest` after `melogit` (`e(cmd) == "meglm"`) runs
        // `meglm <depvar> _hat _hatsq [, opts]` with no random effects (default: Gaussian/identity
        // MLE, which equals `mixed <depvar> _hat _hatsq, mle` when unweighted/fweight and
        // `glm <depvar> _hat _hatsq [pw=...], family(gaussian) link(identity) ml` under pweights).
        let mut family: Option<String> = None;
        let mut link: Option<String> = None;
        let mut passthrough: Vec<String> = Vec::new();
        for opt in split_option_tokens(opts_trimmed) {
            let l = opt.name.to_ascii_lowercase();
            if abbrev(&l, "family", 1) {
                family = opt.arg.map(|a| a.trim().to_ascii_lowercase());
            } else if abbrev(&l, "link", 1) {
                link = opt.arg.map(|a| a.trim().to_ascii_lowercase());
            } else if let Some(a) = opt.arg {
                passthrough.push(format!("{}({a})", opt.name));
            } else {
                passthrough.push(opt.name);
            }
        }
        let pass_str = passthrough.join(" ");
        let is_pweight = wt_clause.trim_start().starts_with("[pweight");
        let (target_cmd, extra_opts) = match (family.as_deref(), link.as_deref()) {
            (None, None) | (Some("gaussian"), None | Some("identity")) if is_pweight => {
                ("glm", "family(gaussian) link(identity) ml")
            }
            (None, None) | (Some("gaussian"), None | Some("identity")) => ("mixed", "mle"),
            (Some("bernoulli" | "binomial"), None | Some("logit")) => ("logit", ""),
            (Some("bernoulli" | "binomial"), Some("probit")) => ("probit", ""),
            (Some("poisson"), None | Some("log")) => ("poisson", ""),
            (Some("nbinomial"), None | Some("log")) => ("nbreg", ""),
            _ => {
                let mut glm_opts = Vec::new();
                if let Some(f) = family {
                    glm_opts.push(format!("family({f})"));
                }
                if let Some(lk) = link {
                    glm_opts.push(format!("link({lk})"));
                }
                if !pass_str.is_empty() {
                    glm_opts.push(pass_str);
                }
                let joined = glm_opts.join(" ");
                return Ok(format!(
                    "{svy_prefix}glm {depvar} _hat _hatsq{wt_clause} if {samp_var} == 1, {joined}"
                ));
            }
        };
        let mut all_opts = Vec::new();
        if !extra_opts.is_empty() {
            all_opts.push(extra_opts.to_string());
        }
        if !pass_str.is_empty() {
            all_opts.push(pass_str);
        }
        let opts_clause = if all_opts.is_empty() {
            String::new()
        } else {
            format!(", {}", all_opts.join(" "))
        };
        return Ok(format!(
            "{svy_prefix}{target_cmd} {depvar} _hat _hatsq{wt_clause} if {samp_var} == 1{opts_clause}"
        ));
    }

    // Black-box Stata 19.5: `reghdfe` and `ppmlhdfe` allow bare `linktest` with no `absorb()`
    // (defaulting to `noabsorb`), whereas Rustata's `reghdfe` requires explicit `noabsorb`.
    let effective_opts = if matches!(refit_cmd, "reghdfe" | "ppmlhdfe") {
        let has_absorb_or_noa = split_option_tokens(opts_trimmed).iter().any(|o| {
            let l = o.name.to_ascii_lowercase();
            abbrev(&l, "absorb", 1) || abbrev(&l, "noabsorb", 3)
        });
        if has_absorb_or_noa {
            opts_trimmed.to_string()
        } else if opts_trimmed.is_empty() {
            "noabsorb".to_string()
        } else {
            format!("noabsorb {opts_trimmed}")
        }
    } else {
        opts_trimmed.to_string()
    };

    let opts_clause = if effective_opts.is_empty() {
        String::new()
    } else {
        format!(", {effective_opts}")
    };
    if no_depvar_cmd {
        Ok(format!(
            "{svy_prefix}{refit_cmd} _hat _hatsq{wt_clause} if {samp_var} == 1{opts_clause}"
        ))
    } else if refit_cmd == "anova" {
        Ok(format!(
            "{svy_prefix}anova {depvar} c._hat c._hatsq{wt_clause} if {samp_var} == 1{opts_clause}"
        ))
    } else {
        Ok(format!(
            "{svy_prefix}{refit_cmd} {depvar} _hat _hatsq{wt_clause} if {samp_var} == 1{opts_clause}"
        ))
    }
}

fn is_linktest_disallowed_r131(cmd: &str) -> bool {
    matches!(
        cmd,
        "mlogit"
            | "sureg"
            | "reg3"
            | "biprobit"
            | "mvreg"
            | "ivregress"
            | "ivreg"
            | "ivreg2"
            | "ivreghdfe"
            | "eivreg"
            | "xtreg"
            | "xtlogit"
            | "xtprobit"
            | "xtpoisson"
            | "xtnbreg"
            | "xttobit"
            | "xtgee"
            | "xtpcse"
            | "xtabond"
            | "xtabond2"
            | "xtregar"
            | "xtivreg"
            | "rreg"
            | "fracreg"
            | "xtmixed"
            | "xtmelogit"
            | "sem"
            | "gsem"
            | "svar"
            | "vec"
            | "manova"
            | "suest"
            | "gmm"
            | "nl"
            | "nlsur"
            | "asclogit"
            | "rologit"
    )
}

fn is_linktest_disallowed_r111(cmd: &str) -> bool {
    matches!(
        cmd,
        "factor"
            | "factormat"
            | "pca"
            | "pcamat"
            | "canon"
            | "mca"
            | "ca"
            | "mds"
            | "correlate"
            | "mean"
            | "proportion"
            | "ratio"
            | "total"
    )
}
