//! Pure-Rust `areg` via `fixreg-core`'s Stata-oriented [`fixreg_core::Session::ols`] API.
//!
//! Preserves Stata `areg`'s exact semantics:
//! - Keeps singleton absorbed groups (`drop_singletons = false`) and absorbs them into `e(df_a) = G - 1`.
//! - Uses `dof.clusters = false` so nested-cluster VCE matches Stata `areg` (unlike `reghdfe`).
//! - Publishes canonical `e()` scalars, macros (`cmd="areg"`, `absvar`, `predict="areg_p"`),
//!   ordered `(equation, term)` striped `e(b)` and `e(V)` (with `_cons`), and `e(sample)`.
//! - Stores per-group absorbed FE estimates `d[absvar]` so `predict` supports `xb`, `d`, `xbd`,
//!   and `residuals` accurately even after `sort`.

use std::collections::BTreeMap;

use statrs::distribution::{ContinuousCDF, FisherSnedecor};

use fixreg_core::Session as FrSession;
use fixreg_core::api::{AbsorbTerm, DofOptions, EstResult, Family, Layout, Prep, Spec, Vce};

use crate::commands::{extract_if_in, parse_options, split_options};
use crate::dataset::ts_ops::{materialize_ts_columns, with_ts_columns};
use crate::estimation::factor::{
    borrow_finite_column, expand_design_matrix_borrowed, parse_factor_varlist,
};
use crate::estimation::fixreg_bridge::{
    absorbed_group_effects, embed_fixreg_b_v, extract_factor_values_borrowed, make_ctx,
    map_fixreg_error, scale_invariant_rank_row_major, to_fixreg_weight_kind,
    with_interrupt_rollback,
};
use crate::estimation::gram::{
    LargestFirst, invert_gram_or_tsqr, pooled_centered_rss_share, screen_collinear_sequential,
    sweep_largest_first,
};
use crate::estimation::group_numbers::number_rows;
use crate::estimation::ml_common::{screen_class, sym_invsym_pivoted};
use crate::estimation::ols_direct::is_exact_fit;
use crate::estimation::result::{
    AregSampleSignature, EstimationResult, PredictionLink, UNSCALED_INVERSE, replay_table,
};
use crate::estimation::sample::{
    SampleRoleSpec, WeightKind, build_estimation_sample, extract_weight_clause,
};
use crate::estimation::xtreg::{choose_among_ties, eigenvalue_rank};
use crate::parallel::for_each_task;
use crate::session::{
    MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

#[derive(Debug, Clone, PartialEq, Eq)]
enum AregVce {
    Ols,
    Robust,
    Cluster(String),
}

/// Execute `areg depvar [indepvars] [if] [in] [fw|aw|pw], absorb(varname) [vce(ols|robust|cluster var) robust cluster(var)]`.
pub fn exec_areg(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    session.typed_fit = format!("areg {rest}");
    let result = with_interrupt_rollback(session, |session| {
        with_ts_columns(session, true, |session| exec_areg_inner(session, rest))
    });
    session.typed_fit.clear();
    result?;
    // A replay (`areg`, `areg, level(90)`) keeps the command of the fit.
    let line = rest.trim();
    if !line.is_empty() && !line.starts_with(',') {
        let e = session.e_returns_mut();
        e.set_macro("cmdline", format!("areg {line}"));
    }
    Ok(())
}

fn exec_areg_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    if let Some(done) = replay_table(session, "areg", main_raw, opts_raw) {
        return done;
    }
    let opts = parse_options(opts_raw)?;

    let mut absvar: Option<String> = None;
    let mut vce_builder = crate::estimation::VceOptionBuilder::<AregVce, String>::default();
    let mut level = crate::estimation::result::DEFAULT_CONFIDENCE_LEVEL;
    let mut display = crate::estimation::result::DisplayOptions::default();

    for opt in opts {
        let lower = opt.name.to_ascii_lowercase();
        if "absorb".starts_with(&lower) && !lower.is_empty() {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("absorb() requires a variable name"))?;
            if arg.split_whitespace().count() != 1 {
                return Err(SessionError::syntax(
                    "areg absorb() accepts a single variable (use reghdfe for multiple FEs)",
                ));
            }
            if absvar.is_some() {
                return Err(SessionError::syntax(
                    "multiple absorb() options not allowed",
                ));
            }
            absvar = Some(arg.to_string());
        } else if lower == "vce" {
            let arg = opt
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("vce() requires an argument"))?;
            if arg.trim().is_empty() {
                continue;
            }
            let parsed_vce = parse_areg_vce(arg)?;
            vce_builder.set_vce(parsed_vce)?;
        } else if "robust".starts_with(&lower) && !lower.is_empty() {
            opt.no_arg()?;
            vce_builder.set_robust()?;
        } else if "cluster".starts_with(&lower) && lower.len() >= 2 {
            let cvar = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("cluster() requires a cluster variable"))?;
            if cvar.split_whitespace().count() != 1 {
                return Err(SessionError::syntax(
                    "areg cluster() accepts a single cluster variable",
                ));
            }
            vce_builder.set_cluster(cvar.to_string())?;
        } else if crate::estimation::result::is_level_option(&lower) {
            level = crate::estimation::result::parse_level_option(opt.arg.as_deref())?;
        } else if let Some(d) = crate::estimation::result::abbreviated_display_option(&lower)
            && opt.arg.is_none()
        {
            display.set(d);
        } else if crate::estimation::result::is_table_option(&lower, opt.arg.is_some())
            || (matches!(lower.as_str(), "nolo" | "nolog") && opt.arg.is_none())
        {
        } else {
            return Err(SessionError::syntax(format!(
                "option {} not allowed on areg",
                opt.name
            )));
        }
    }
    let mut vce = vce_builder.finish(|| AregVce::Robust, AregVce::Cluster);

    let absvar = absvar.ok_or_else(|| SessionError::runtime(198, "option absorb() required"))?;
    let absvar = crate::estimation::factor::resolve_term_abbrevs(session.dataset(), &absvar);

    let (body_no_weight, weight) = extract_weight_clause(main_raw)?;
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body_no_weight)?;
    let varlist_trimmed = varlist_raw.trim();
    if varlist_trimmed.is_empty() {
        return Err(SessionError::syntax("areg requires a dependent variable"));
    }

    // Weight compatibility: `[iw]` -> `_rc = 199` (deferred), `[pw]` implies `vce(robust)` and
    // rejects explicit `vce(ols)`.
    if let Some(w) = &weight {
        match w.kind {
            WeightKind::Importance => {
                return Err(SessionError::not_implemented(
                    "iweight is not supported for areg",
                ));
            }
            WeightKind::Probability => match &vce {
                None => vce = Some(AregVce::Robust),
                Some(AregVce::Robust | AregVce::Cluster(_)) => {}
                Some(AregVce::Ols) => {
                    return Err(SessionError::runtime(
                        198,
                        "pweight not allowed with vce(ols)",
                    ));
                }
            },
            WeightKind::Frequency | WeightKind::Analytic => {}
        }
    }
    let effective_vce = match vce.unwrap_or(AregVce::Ols) {
        AregVce::Cluster(cvar) => AregVce::Cluster(
            crate::estimation::factor::resolve_term_abbrevs(session.dataset(), &cvar),
        ),
        other => other,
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

    let mut required_numeric_vars = vec![depvar.clone()];
    required_numeric_vars.extend(parsed_rhs.referenced_variables());
    let mut required_any_type_vars = vec![absvar.clone()];
    if let AregVce::Cluster(cvar) = &effective_vce {
        required_any_type_vars.push(cvar.clone());
    }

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

    // Expand factor variables with `_cons` appended at the end (borrowing missing-free `Double`
    // slices zero-copy and keeping `_cons` implicit).
    let all_rows = n_kept == session.dataset().n_obs();
    let threads = session.processors();
    let cancel = session.cancel_token().clone();
    let mut expanded =
        expand_design_matrix_borrowed(session.dataset(), &sample, &parsed_rhs, "", true)?;
    let cons_full_idx = expanded.spec.n_cols() - 1;
    let active_x_full_indices: Vec<usize> = expanded
        .spec
        .active_col_indices()
        .into_iter()
        .filter(|&i| i != cons_full_idx)
        .collect();

    let dep_col = session
        .dataset()
        .variable(&depvar)
        .expect("validated depvar")
        .data();
    let y_vals = borrow_finite_column(dep_col, sample.kept_rows(), all_rows, &depvar)?;
    let abs_factor =
        extract_factor_values_borrowed(session.dataset(), &absvar, sample.kept_rows())?;

    let mut owned_factors = vec![abs_factor];
    let fr_vce = match &effective_vce {
        AregVce::Ols => Vce::Unadjusted,
        AregVce::Robust => Vce::Robust,
        AregVce::Cluster(cvar) => {
            let cl_idx = if cvar == &absvar {
                0usize
            } else {
                owned_factors.push(extract_factor_values_borrowed(
                    session.dataset(),
                    cvar,
                    sample.kept_rows(),
                )?);
                1usize
            };
            Vce::Cluster(vec![vec![cl_idx]])
        }
    };

    let factor_views: Vec<_> = owned_factors.iter().map(|f| f.as_factor_values()).collect();
    let prep = Prep {
        n: n_kept,
        factors: factor_views,
        absorb: vec![AbsorbTerm {
            factors: vec![0],
            intercept: true,
            slopes: Vec::new(),
            save: false,
        }],
        slope_vars: Vec::new(),
        weights: sample.weights(),
        weight_kind: to_fixreg_weight_kind(sample.weight_kind()),
        vce: fr_vce,
        // Critical Stata `areg` contract: do NOT drop singletons!
        drop_singletons: false,
        family: Family::Gaussian,
        y_for_sep: None,
        sep_fe: false,
    };

    // `Ctx.interrupt` polls the session's cancellation token between kernels/iterations.
    let ctx = make_ctx(&cancel, threads);
    let mut fr_session = FrSession::prepare(prep, &ctx).map_err(map_fixreg_error)?;

    let spec = Spec {
        // `areg` does NOT apply reghdfe's nested-cluster DoF reduction: `e(df_a) = G - 1`,
        // and `N - 1 - df_m - df_a` enters the cluster VCE multiplier directly.
        dof: DofOptions {
            firstpair: false,
            pairwise: false,
            clusters: false,
            continuous: false,
        },
        noconstant: false,
        want_resid: false,
        want_d: true,
        want_fe: false,
        want_groupvar: false,
        ..Spec::default()
    };
    // Gathers `[y, x_1..x_nx]` in `fixreg-core` solver row order directly from borrowed slices.
    let mut fit = |cols: &[&[f64]]| {
        let rows_block = fr_session.gather(cols, &ctx).map_err(map_fixreg_error)?;
        let layout = Layout::ols(cols.len() - 1);
        (fr_session.ols(rows_block, &layout, &spec, &ctx)).map_err(map_fixreg_error)
    };
    let mut cols: Vec<&[f64]> = Vec::with_capacity(1 + active_x_full_indices.len());
    cols.push(y_vals.as_ref());
    for &full_idx in &active_x_full_indices {
        cols.push(
            expanded.full_columns[full_idx]
                .as_slice()
                .expect("active regressor slice"),
        );
    }
    let mut fr_res = fit(&cols)?;

    let absorbed = (session.dataset().variable(&absvar))
        .ok_or_else(|| SessionError::runtime(111, format!("variable {absvar} not found")))?;
    let (group_ids, n_groups) = number_rows(absorbed.data(), sample.kept_rows());
    let group_ids: Vec<usize> = group_ids.into_iter().map(|group| group as usize).collect();
    let clusters_other_var = matches!(&effective_vce, AregVce::Cluster(cvar) if cvar != &absvar);
    let weights = sample.weights();
    let is_ols = matches!(effective_vce, AregVce::Ols);
    let normalize_w = (is_ols || clusters_other_var)
        && matches!(
            sample.weight_kind(),
            Some(WeightKind::Analytic | WeightKind::Probability)
        );
    // Black-box Stata 19.5: non-OLS `areg` (`robust`, `cluster`, `[pw]`) posts
    // `e(V_modelbased) = (X_tilde' W X_tilde)^{-1}` with `_cons` block. With `cluster(other)`
    // and `[aw]`/`[pw]`, Stata normalizes `W` to sum to `N`; with `robust` or `cluster(absvar)`
    // it uses raw weights `w_i` (matching `regress`).
    let modelbased = |xs: &[&[f64]]| {
        areg_v_modelbased(
            xs,
            &group_ids,
            n_groups,
            weights,
            normalize_w,
            threads,
            &cancel,
        )
    };
    let within_y = within_groups(&y_vals, weights, &group_ids, n_groups);
    let mut kept: Vec<usize> = (0..active_x_full_indices.len())
        .filter(|&j| fr_res.status[j] == 0)
        .collect();
    let kept_cols = |kept: &[usize]| -> Vec<&[f64]> { kept.iter().map(|&j| cols[j + 1]).collect() };
    // The solver compares what the groups leave of a column with the column's raw sum of squares,
    // so a level or group means that dwarf the variation within the groups look like collinearity.
    // Whether that can matter shows in the inverse cross-products of the first fit.
    let y_is_level =
        within_y.ss > ROUNDING * within_y.raw_ss && within_y.ss < 1e-8 * within_y.raw_ss;
    // Stata scales `[aw]` and `[pw]` to sum to `N` before it compares with the floor.
    let to_n = match sample.weight_kind() {
        Some(WeightKind::Analytic | WeightKind::Probability) => n_kept as f64 / sample.weight_sum(),
        _ => 1.0,
    };
    let floor = SWEEP_FLOOR / to_n;
    let w_scale = if normalize_w { to_n } else { 1.0 };
    let w_sum = weights.map_or(n_kept as f64, |w| w.iter().sum());
    let doubtful = |v_fr: &[f64], v_mb: Option<&Vec<f64>>, width: usize| {
        let mse = fr_res.scalar("rmse").unwrap_or(0.0).powi(2);
        let raw_ss: Vec<f64> = (kept_cols(&kept).into_iter())
            .map(|col| match weights {
                None => col.iter().map(|x| x * x).sum(),
                Some(w) => (col.iter().zip(w)).map(|(x, w)| w * x * x).sum(),
            })
            .collect();
        let least = if clusters_other_var {
            floor.max(10.0 * SWEEP_SHARE * raw_ss.iter().copied().fold(w_sum, f64::max))
        } else {
            floor
        };
        w_sum <= least
            || kept.iter().enumerate().any(|(a, &j)| {
                let inverse = match v_mb {
                    Some(v) => v[a * (kept.len() + 1) + a],
                    None => v_fr[j * width + j] / mse,
                };
                let clear = 1.0 / inverse > w_scale * (2e-8 * raw_ss[a]).max(least);
                !clear
            })
    };
    let first_v = fr_res
        .matrix("V")
        .ok_or_else(|| SessionError::runtime(198, "fixreg-core missing e(V)"))?;
    // The means that the second fit takes out of the columns, by position in `kept`, and out of `y`.
    let mut taken_out: Option<(Vec<f64>, f64)> = None;
    // Set if the second fit is one on a basis of the columns.
    let mut basis: Option<LargestFirst> = None;
    let mut order: Vec<usize> = (0..active_x_full_indices.len()).collect();
    order.sort_by_key(|&j| screen_class(&expanded.spec.columns[active_x_full_indices[j]]));
    // The solver goes by the list, and Stata by `order` or by size.
    let other_pick = kept.len() < order.len() && (clusters_other_var || !order.is_sorted());
    let again = y_is_level || other_pick || fr_res.status.contains(&STATUS_ABSORBED);
    // Black-box Stata 19.5: clusters of another variable keep the residuals of an exact fit.
    let total_ss = within_y.total_ss * to_n;
    let is_exact = |fit: &EstResult| {
        !clusters_other_var
            && fit
                .scalar("rss")
                .is_some_and(|rss| is_exact_fit(rss, total_ss))
    };
    let mut v_mb = ((!is_ols || is_exact(&fr_res)) && !again)
        .then(|| modelbased(&kept_cols(&kept)))
        .transpose()?;
    if again || doubtful(&first_v.data, v_mb.as_ref(), order.len() + 1) {
        let mut within: Vec<_> = cols[1..].iter().map(|col| (col, None)).collect();
        for_each_task(threads, within.iter_mut().collect(), |(col, found)| {
            *found = Some(within_groups(col, weights, &group_ids, n_groups));
        });
        let mut within: Vec<Within> = within.into_iter().filter_map(|(_, found)| found).collect();
        let screened = areg_kept_slopes(
            &cols[1..],
            &within,
            order,
            weights,
            w_sum,
            floor,
            clusters_other_var.then_some((&group_ids, n_groups, normalize_w)),
            threads,
            &cancel,
        )?;
        basis = screened.1;
        if y_is_level || basis.is_some() || screened.0 != kept {
            kept = screened.0;
            let fitted = basis.as_ref().map_or(&kept, |basis| &basis.order);
            let mut devs: Vec<Vec<f64>> = (fitted.iter())
                .map(|&j| std::mem::take(&mut within[j].dev))
                .collect();
            if let Some(basis) = &basis {
                basis.to_basis(&mut devs);
            }
            let mut within_cols: Vec<&[f64]> =
                vec![if y_is_level { &within_y.dev } else { cols[0] }];
            within_cols.extend(devs.iter().map(Vec::as_slice));
            fr_res = fit(&within_cols)?;
            if !is_ols || is_exact(&fr_res) {
                let mut v = modelbased(&within_cols[1..])?;
                if let Some(basis) = &basis {
                    basis.undo_covariance(&mut v);
                }
                v_mb = Some(v);
            }
            let y_mean = if y_is_level { within_y.mean } else { 0.0 };
            taken_out = Some((kept.iter().map(|&j| within[j].mean).collect(), y_mean));
        }
    }
    let exact = is_exact(&fr_res);
    if (!is_ols || exact) && v_mb.is_none() {
        v_mb = Some(modelbased(&kept_cols(&kept))?);
    }

    // Map `fixreg-core`'s kept indices back to original dataset rows (no drops for `areg`,
    // verified cleanly via `project_solver_drops`).
    let dropped_kept: Vec<usize> = fr_session
        .keep()
        .iter()
        .enumerate()
        .filter_map(|(idx, &kept)| (!kept).then_some(idx))
        .collect();
    let solver_map = sample.project_solver_drops(&dropped_kept)?;

    let mut b_fit = fr_res
        .matrix("b")
        .ok_or_else(|| SessionError::runtime(198, "fixreg-core missing e(b)"))?
        .data
        .clone();
    let mut v_fit = fr_res
        .matrix("V")
        .ok_or_else(|| SessionError::runtime(198, "fixreg-core missing e(V)"))?
        .data
        .clone();
    if let Some(basis) = &basis {
        basis.undo(&mut b_fit, 1);
        basis.undo_covariance(&mut v_fit);
    }

    let kept_full: Vec<usize> = kept.iter().map(|&j| active_x_full_indices[j]).collect();
    let fitted = if taken_out.is_some() {
        for full_idx in &active_x_full_indices {
            if !kept_full.contains(full_idx) {
                expanded.spec.mark_collinear_omitted(*full_idx);
            }
        }
        &kept_full
    } else {
        &active_x_full_indices
    };
    let (mut b_full, mut v_full) = embed_fixreg_b_v(
        &mut expanded.spec,
        fitted,
        Some(cons_full_idx),
        &fr_res.status,
        &b_fit,
        &v_fit,
    )?;
    let n_cols = expanded.spec.n_cols();
    if let Some((x_means, y_mean)) = &taken_out {
        b_full[cons_full_idx] += y_mean;
        for (&full_idx, mean) in kept_full.iter().zip(x_means) {
            b_full[cons_full_idx] -= b_full[full_idx] * mean;
        }
        restore_level(&mut v_full, &kept_full, cons_full_idx, x_means);
        if let Some(v) = &mut v_mb {
            let slopes: Vec<usize> = (0..kept.len()).collect();
            restore_level(v, &slopes, kept.len(), x_means);
        }
    }

    // Compute absorbed FE vector `d` directly from `y_i - xb_i` per absorbed group using exact
    // stripe-order summation over the pre-expanded borrowed slices (identical summation order to
    // `evaluate_xb` without per-row variable-name HashMap lookups!).
    let mut g_count = vec![0usize; n_groups];
    let mut g_wsum = vec![0.0f64; n_groups];
    let mut g_wrsum = vec![0.0f64; n_groups];
    let mut g_first_r = vec![0.0f64; n_groups];
    // The groups are numbered in the order of their first rows.
    let mut g_first_row: Vec<usize> = Vec::with_capacity(n_groups);
    let solver_orig = solver_map.solver_to_original();
    let solver_kept = solver_map.solver_to_kept();
    let active_b_slopes: Vec<(&[f64], f64)> = active_x_full_indices
        .iter()
        .filter(|&&idx| !expanded.spec.columns[idx].is_omitted)
        .map(|&idx| {
            (
                expanded.full_columns[idx]
                    .as_slice()
                    .expect("active slope slice"),
                b_full[idx],
            )
        })
        .collect();
    let b_cons = if expanded.spec.columns[cons_full_idx].is_omitted {
        0.0
    } else {
        b_full[cons_full_idx]
    };
    let mut fitted_rows = vec![0.0f64; solver_kept.len()];
    for &(col, coef) in &active_b_slopes {
        for (xb, &kept_idx) in fitted_rows.iter_mut().zip(solver_kept) {
            *xb += col[kept_idx] * coef;
        }
    }
    for (solver_idx, &kept_idx) in solver_kept.iter().enumerate() {
        let g = group_ids[solver_idx];
        let xb = fitted_rows[solver_idx] + b_cons;
        let r = y_vals[kept_idx] - xb;
        let wi = weights.map_or(1.0, |ws| ws[solver_idx]);
        if g_count[g] == 0 {
            g_first_r[g] = r;
            g_first_row.push(solver_orig[solver_idx]);
        }
        g_count[g] += 1;
        g_wsum[g] += wi;
        g_wrsum[g] += wi * r;
    }
    let d_exact: Vec<f64> = (0..n_groups)
        .map(|g| {
            if g_count[g] == 1 {
                g_first_r[g]
            } else if g_wsum[g] > 0.0 {
                g_wrsum[g] / g_wsum[g]
            } else {
                0.0
            }
        })
        .collect();
    let absorbed_fe = vec![absorbed_group_effects(
        session.dataset(),
        absvar.clone(),
        &g_first_row,
        &d_exact,
    )?];

    // Translate `fixreg-core` scalars to exact Stata `areg` conventions:
    // - `fixreg-core` `df_a` counts all `G` absorbed groups (constant inside FE); Stata `areg`
    //   counts `_cons` separately so `e(df_a) = G - 1`.
    // - `e(rank)` = scale-invariant rank of `e(V)` (matches Stata `areg`: 3 for ols/robust/non-nested
    //   cluster, 2 for nested cluster where `_cons` variance lies in the slope span).
    let fr_n = fr_res.scalar("N").unwrap_or(solver_map.n_solver() as f64);
    let fr_df_a = fr_res.scalar("df_a").unwrap_or(1.0);
    let areg_df_a = (fr_df_a - 1.0).max(0.0);
    let model_df_m = fr_res.scalar("df_m").unwrap_or(0.0);
    let slopes: Vec<usize> = (0..n_cols)
        .filter(|&j| j != cons_full_idx && !expanded.spec.columns[j].is_omitted)
        .collect();
    let k = slopes.len();
    // Black-box Stata 19.5: with a robust VCE, a coefficient counts for the test of all slopes only if
    // the others leave more than 1e-9 of its variance, and more than 1e-19. Of nearly collinear
    // regressors some do not, nor does GDP in dollars, and then there is no e(F).
    let block: Vec<f64> = (0..k * k)
        .map(|at| v_full[slopes[at / k] * n_cols + slopes[at % k]])
        .collect();
    let tested = if is_ols {
        k
    } else {
        sym_invsym_pivoted(&block, k).1
    };
    // Black-box Stata 19.5: with a cluster VCE, e(df_m) is the rank of the slopes' block of
    // e(V), which the cluster count caps at G - 1 (2 slopes, 2 clusters -> 1).
    let df_m = if tested < k {
        model_df_m.min(tested as f64)
    } else if matches!(effective_vce, AregVce::Cluster(_)) {
        // The rank is the same on the basis, and rounding cannot hide it there.
        let on_basis = fr_res.matrix("V").filter(|_| basis.is_some());
        let block = on_basis.map_or(block, |v| {
            let cells = (0..k * k).map(|at| v.data[at / k * (k + 1) + at % k]);
            cells.collect()
        });
        model_df_m.min(scale_invariant_rank_row_major(&block, k) as f64)
    } else {
        model_df_m
    };
    // Black-box Stata 19.5: with clusters, e(df_r) is their number less one, also where fewer
    // residual degrees of freedom are left. The solver takes the smaller one, as `reghdfe` does.
    let clusters = fr_res
        .scalar("N_clust")
        .filter(|_| matches!(effective_vce, AregVce::Cluster(_)));
    let df_r = clusters
        .map(|clusters| clusters - 1.0)
        .or_else(|| fr_res.scalar("df_r"))
        .unwrap_or(0.0);
    // Black-box Stata 19.5: clusters of the absorbed variable (by name) make e(rmse) use e(df_m).
    let clusters_absorbed = matches!(&effective_vce, AregVce::Cluster(c) if *c == absvar);
    // Other clusters scale e(V) by the residual degrees of freedom, and without any left it stops.
    if clusters.is_some_and(|clusters| clusters > 1.0)
        && !clusters_absorbed
        && fr_n - 1.0 - areg_df_a - model_df_m <= 0.0
    {
        return Err(SessionError::runtime(504, "matrix has missing values"));
    }
    let mut rss = fr_res.scalar("rss").unwrap_or(0.0);
    let mut mss = fr_res.scalar("mss").unwrap_or(0.0);
    let mut r2 = fr_res.scalar("r2").unwrap_or(f64::NAN);
    let mut r2_a = fr_res.scalar("r2_a").unwrap_or(f64::NAN);
    let within_share = within_y.ss / within_y.total_ss;
    if y_is_level {
        // The second fit saw only what is left of `y` within the groups.
        r2 = 1.0 - (1.0 - r2) * within_share;
        r2_a = 1.0 - (1.0 - r2_a) * within_share;
        mss = (mss + rss) / within_share - rss;
    }
    if exact {
        (mss, rss) = (mss + rss, 0.0);
        if mss > 0.0 {
            r2 = 1.0;
            // A saturated fit has none.
            let has_df = fr_n - 1.0 - areg_df_a - model_df_m > 0.0;
            r2_a = if has_df { 1.0 } else { f64::NAN };
        }
        if is_ols {
            v_full.fill(0.0);
        }
    }
    let rmse = if clusters_absorbed {
        (rss / (fr_n - 1.0 - areg_df_a - df_m)).sqrt()
    } else {
        fr_res.scalar("rmse").filter(|_| !exact).unwrap_or(0.0)
    };
    let f_stat = match fr_res.scalar("F") {
        Some(f) if tested == k && !(exact && is_ols) => f,
        _ => f64::NAN,
    };
    // Under analytic weights Stata's Gaussian log likelihoods carry the Jacobian of the
    // normalised weights: `+ 0.5 * sum(ln(w_i * N / sum(w)))`.
    let aweight_ll_shift = match (sample.weight_kind(), sample.weights()) {
        (Some(WeightKind::Analytic), Some(ws)) => {
            let total: f64 = ws.iter().sum();
            let n = ws.len() as f64;
            0.5 * ws.iter().map(|w| (w * n / total).ln()).sum::<f64>()
        }
        _ => 0.0,
    };
    let ll = fr_res.scalar("ll").unwrap_or(f64::NAN) + aweight_ll_shift;
    let ll_0 = fr_res.scalar("ll_0").unwrap_or(f64::NAN) + aweight_ll_shift;
    // Black-box Stata 19.5: clusters of another variable count eigenvalues, as in `xtreg, fe`.
    let v_rank = if clusters_other_var {
        eigenvalue_rank(&v_full, n_cols, 1e-9)
    } else {
        sym_invsym_pivoted(&v_full, n_cols).1
    };

    let mut scalars = BTreeMap::new();
    scalars.insert("N".to_string(), StataScalar::from_f64(fr_n));
    scalars.insert("df_a".to_string(), StataScalar::from_f64(areg_df_a));
    scalars.insert("df_m".to_string(), StataScalar::from_f64(df_m));
    scalars.insert("df_r".to_string(), StataScalar::from_f64(df_r));
    scalars.insert("rank".to_string(), StataScalar::from_f64(v_rank as f64));
    scalars.insert("F".to_string(), to_stata_scalar(f_stat));
    scalars.insert("r2".to_string(), to_stata_scalar(r2));
    scalars.insert("r2_a".to_string(), to_stata_scalar(r2_a));
    scalars.insert("rmse".to_string(), to_stata_scalar(rmse));
    scalars.insert("rss".to_string(), to_stata_scalar(rss));
    scalars.insert("mss".to_string(), to_stata_scalar(mss));
    if ll.is_finite() && !exact {
        scalars.insert("ll".to_string(), StataScalar::from_f64(ll));
    }
    if ll_0.is_finite() {
        scalars.insert("ll_0".to_string(), StataScalar::from_f64(ll_0));
    }
    if let Some(n_cl) = fr_res.scalar("N_clust")
        && n_cl.is_finite()
    {
        scalars.insert("N_clust".to_string(), StataScalar::from_f64(n_cl));
    }

    // Fit summaries Stata `areg` posts beyond the regression table: `e(tss)`, `e(ar2)`,
    // `e(p)`, `e(k_absorb)` and `e(rc)` always; clustering on a variable other than the absorbed
    // one adds the within-group fit and model-based degrees of freedom (and drops `e(sum_w)`);
    // otherwise `e(sum_w)`, plus, for the conventional VCE, the F test of the absorbed groups.
    let k_absorb = fr_df_a;
    // `y` on a constant and the regressors, without the absorbed groups.
    let pooled = if is_ols {
        pooled_centered_rss_share(&y_vals, &kept_cols(&kept), weights, threads, &cancel)?
    } else {
        None
    };
    let pooled_share = pooled.map_or(f64::NAN, |(rss, tss)| rss / tss);
    let tss = mss + rss;
    scalars.insert("tss".to_string(), to_stata_scalar(tss));
    scalars.insert("ar2".to_string(), to_stata_scalar(r2_a));
    scalars.insert("p".to_string(), to_stata_scalar(ftail(df_m, df_r, f_stat)));
    scalars.insert("k_absorb".to_string(), StataScalar::from_f64(k_absorb));
    scalars.insert("rc".to_string(), StataScalar::from_f64(0.0));
    if clusters_other_var {
        let tss_w = within_share * tss;
        let mss_w = tss_w - rss;
        // The model-based rank: every estimated (non-omitted) column, `_cons` included.
        let rank_mb = (0..n_cols)
            .filter(|&j| !expanded.spec.columns[j].is_omitted)
            .count();
        scalars.insert("adjdf".to_string(), StataScalar::from_f64(0.0));
        scalars.insert(
            "df_r_mb".to_string(),
            to_stata_scalar(fr_n - areg_df_a - model_df_m - 1.0),
        );
        scalars.insert("rank_mb".to_string(), StataScalar::from_f64(rank_mb as f64));
        scalars.insert("tss_w".to_string(), to_stata_scalar(tss_w));
        scalars.insert("mss_w".to_string(), to_stata_scalar(mss_w));
        scalars.insert("r2_w".to_string(), to_stata_scalar(mss_w / tss_w));
    } else {
        scalars.insert("sum_w".to_string(), to_stata_scalar(sample.weight_sum()));
        if matches!(effective_vce, AregVce::Ols) {
            let rss_c = pooled_share * tss;
            let f_absorb = ((rss_c - rss) / areg_df_a) / (rss / df_r);
            scalars.insert("F_absorb".to_string(), to_stata_scalar(f_absorb));
            scalars.insert(
                "p_absorb".to_string(),
                to_stata_scalar(ftail(areg_df_a, df_r, f_absorb)),
            );
            scalars.insert("r2_c".to_string(), to_stata_scalar(1.0 - pooled_share));
        }
    }

    let mut macros = BTreeMap::new();
    macros.insert("cmd".to_string(), "areg".to_string());
    macros.insert("depvar".to_string(), depvar.clone());
    macros.insert("absvar".to_string(), absvar.clone());
    macros.insert("predict".to_string(), "areg_p".to_string());
    macros.insert("properties".to_string(), "b V".to_string());
    macros.insert(
        "title".to_string(),
        "Linear regression, absorbing indicators".to_string(),
    );
    match &effective_vce {
        AregVce::Ols => {
            macros.insert("vce".to_string(), "ols".to_string());
        }
        AregVce::Robust => {
            macros.insert("vce".to_string(), "robust".to_string());
            macros.insert("vcetype".to_string(), "Robust".to_string());
        }
        AregVce::Cluster(cvar) => {
            macros.insert("vce".to_string(), "cluster".to_string());
            macros.insert("vcetype".to_string(), "Robust".to_string());
            macros.insert("clustvar".to_string(), cvar.clone());
        }
    }
    if let Some(w) = &weight {
        macros.insert("wtype".to_string(), w.kind.stata_name().to_string());
        macros.insert("wexp".to_string(), w.stata_wexp());
    }

    let areg_sample_signature = AregSampleSignature::compute(
        session,
        &depvar,
        &expanded.spec,
        &absvar,
        weight.as_ref().map(|w| w.expr.as_str()),
        solver_map.solver_to_original(),
    )?;

    let stripes = expanded.spec.stripes();
    let mut extra_matrices = BTreeMap::new();
    if let Some(v) = v_mb.filter(|_| exact || !is_ols) {
        let name = if is_ols {
            UNSCALED_INVERSE
        } else {
            "V_modelbased"
        };
        let mut values = vec![MatrixCell::Finite(0.0); n_cols * n_cols];
        let width = kept.len() + 1;
        let full = |a: usize| kept_full.get(a).copied().unwrap_or(cons_full_idx);
        for (at, v) in v.into_iter().enumerate() {
            values[full(at / width) * n_cols + full(at % width)] = MatrixCell::Finite(v);
        }
        extra_matrices.insert(
            name.to_string(),
            StataMatrix {
                rows: n_cols,
                cols: n_cols,
                row_stripes: stripes.clone(),
                col_stripes: stripes.clone(),
                values,
                notes: Default::default(),
            },
        );
    }

    let design_spec = expanded.spec;
    drop(expanded.full_columns);
    drop(y_vals);
    drop(owned_factors);

    let result = EstimationResult {
        cmd: "areg".to_string(),
        depvar,
        title: "Linear regression, absorbing indicators".to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices,
        esample: solver_map.esample_mask(),
        design: design_spec,
        absorbed_fe,
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: true,
        areg_sample_signature,
        ml_model: None,
        anova_state: None,
    };

    result.publish_owned_with_display(session, level, display)
}

fn ftail(df1: f64, df2: f64, f: f64) -> f64 {
    if !(f.is_finite() && df1 > 0.0 && df2 > 0.0) {
        return f64::NAN;
    }
    FisherSnedecor::new(df1, df2).map_or(f64::NAN, |d| d.sf(f))
}

/// Below this sum of squares, Stata's sweep sees nothing.
const SWEEP_FLOOR: f64 = 1e-19;
/// The share of the largest sum of squares at which `areg` with clusters of another variable stops.
const SWEEP_SHARE: f64 = 1e-20;
/// A share of the raw sum of squares that rounding alone can leave within the groups.
const ROUNDING: f64 = 1e-30;
/// `fixreg-core`'s status of a column that it takes for a combination of the absorbed groups.
const STATUS_ABSORBED: u8 = 2;

/// A column without its group means. Those are taken as differences from the first value of each
/// group, so they lose nothing to the level, and a constant group leaves exact zeros.
struct Within {
    dev: Vec<f64>,
    /// The overall mean.
    mean: f64,
    /// Sums of squares around the group means, the overall mean and zero.
    ss: f64,
    total_ss: f64,
    raw_ss: f64,
}

fn within_groups(
    col: &[f64],
    weights: Option<&[f64]>,
    groups: &[usize],
    n_groups: usize,
) -> Within {
    let w = |i: usize| weights.map_or(1.0, |ws| ws[i]);
    let mut first = vec![f64::NAN; n_groups];
    let mut sums = vec![(0.0f64, 0.0f64); n_groups];
    let mut all = (0.0f64, 0.0f64);
    let level = col.first().copied().unwrap_or(0.0);
    for (i, &g) in groups.iter().enumerate() {
        if first[g].is_nan() {
            first[g] = col[i];
        }
        sums[g].0 += w(i);
        sums[g].1 += w(i) * (col[i] - first[g]);
        all.0 += w(i);
        all.1 += w(i) * (col[i] - level);
    }
    let shift = all.1 / all.0;
    let (mut ss, mut total_ss, mut raw_ss) = (0.0f64, 0.0f64, 0.0f64);
    let dev = (groups.iter().enumerate())
        .map(|(i, &g)| {
            let d = (col[i] - first[g]) - sums[g].1 / sums[g].0;
            ss += w(i) * d * d;
            total_ss += w(i) * (col[i] - level - shift).powi(2);
            raw_ss += w(i) * col[i] * col[i];
            d
        })
        .collect();
    Within {
        dev,
        mean: level + shift,
        ss,
        total_ss,
        raw_ss,
    }
}

/// The regressors that `areg` keeps, tested in the given `order`. Black-box Stata 19.5: it omits one
/// when at most 1e-8 of its variation within the groups is left after the earlier ones, whatever its
/// level and group means.
///
/// With clusters of another variable it tests twice. First it looks at the raw columns beside
/// `_cons`, and omits one when at most 1e-9 of its sum of squares is left. Then it sweeps the
/// deviations from the group means, the largest first, until at most [`SWEEP_SHARE`] of the largest
/// sum of squares is left, with that of the constant (`w_sum`) among them. So regressors stay that
/// hardly differ within the groups. Of regressors that are equal within the groups
/// [`choose_among_ties`] takes one. It gets the groups, `clusters`.
///
/// The second result is a basis for the solver, if the regressors themselves are too nearly collinear
/// for it.
#[allow(clippy::too_many_arguments)]
fn areg_kept_slopes(
    xs: &[&[f64]],
    within: &[Within],
    order: Vec<usize>,
    weights: Option<&[f64]>,
    w_sum: f64,
    floor: f64,
    clusters: Option<(&[usize], usize, bool)>,
    threads: usize,
    cancel: &crate::session::CancelToken,
) -> Result<(Vec<usize>, Option<LargestFirst>), SessionError> {
    let clusters_other_var = clusters.is_some();
    let n = xs.first().map_or(0, |x| x.len());
    let screen = |slots: Vec<usize>, cols: &[&[f64]], constant: bool, tol: f64| {
        screen_collinear_sequential(
            cols, n, None, weights, constant, false, tol, threads, cancel,
        )
        .map(|screened| {
            let mut kept: Vec<usize> = screened.kept_slots.iter().map(|&a| slots[a]).collect();
            kept.sort_unstable();
            kept
        })
    };
    let devs = |slots: &[usize]| -> Vec<&[f64]> {
        slots.iter().map(|&j| within[j].dev.as_slice()).collect()
    };
    let (mut kept, mut largest) = (order, w_sum);
    if clusters_other_var {
        kept.retain(|&j| within[j].total_ss > floor);
        let raw: Vec<&[f64]> = kept.iter().map(|&j| xs[j]).collect();
        kept = screen(kept, &raw, true, 1e-9)?;
        largest = kept.iter().map(|&j| within[j].ss).fold(w_sum, f64::max);
    }
    let before = kept.clone();
    let least = if clusters_other_var {
        SWEEP_SHARE * largest
    } else {
        floor
    };
    kept.retain(|&j| within[j].ss > (ROUNDING * within[j].raw_ss).max(least));
    if !clusters_other_var {
        let cols = devs(&kept);
        kept = screen(kept, &cols, false, 1e-8)?;
    }

    let share = if clusters_other_var { SWEEP_SHARE } else { 0.0 };
    let mut basis = sweep_largest_first(&devs(&kept), weights, w_sum, share, threads, cancel)?;
    if let Some((groups, n_groups, to_n)) = clusters
        && basis.tied
        && basis.order.len() < kept.len()
    {
        let raw: Vec<&[f64]> = before.iter().map(|&j| xs[j]).collect();
        let rows = 0..n;
        let chosen = choose_among_ties(&raw, groups, n_groups, weights, to_n, rows);
        let chosen: Vec<usize> = chosen.iter().map(|&at| before[at]).collect();
        if chosen.len() == basis.order.len() && chosen.iter().all(|j| kept.contains(j)) {
            basis = sweep_largest_first(&devs(&chosen), weights, w_sum, 0.0, threads, cancel)?;
            kept = chosen;
        }
    }
    for slot in &mut basis.order {
        *slot = kept[*slot];
    }
    if clusters_other_var {
        kept.clone_from(&basis.order);
        kept.sort_unstable();
    }
    let of_use = basis.order.len() == kept.len() && basis.least_share < 1e-6;
    Ok((kept, of_use.then_some(basis)))
}

/// Turns the covariance of a fit on regressors without their means into that of the fit on the
/// regressors themselves: only `_cons` changes, by the means times the slopes.
fn restore_level(v: &mut [f64], slopes: &[usize], cons: usize, means: &[f64]) {
    let p = v.len().isqrt();
    for _ in 0..2 {
        for m in 0..p {
            let moved: f64 = (slopes.iter().zip(means))
                .map(|(&j, mean)| mean * v[j * p + m])
                .sum();
            v[cons * p + m] -= moved;
        }
        // The same for the columns.
        for a in 0..p {
            for b in 0..a {
                v.swap(a * p + b, b * p + a);
            }
        }
    }
}

/// `(X_tilde' W X_tilde)^{-1}` of the columns `xs`, with `_cons` last.
fn areg_v_modelbased(
    xs: &[&[f64]],
    groups: &[usize],
    n_groups: usize,
    raw_weights: Option<&[f64]>,
    normalize_w: bool,
    threads: usize,
    cancel: &crate::session::CancelToken,
) -> Result<Vec<f64>, SessionError> {
    let n = groups.len();
    let k = xs.len();
    let (n_cols, cons) = (k + 1, k);
    let mut v_full = vec![0.0f64; n_cols * n_cols];
    if n == 0 {
        return Ok(v_full);
    }
    let w_norm: Option<Vec<f64>> = match raw_weights {
        None => None,
        Some(ws) => {
            if normalize_w {
                let sum_w: f64 = ws.iter().sum();
                if sum_w > 0.0 {
                    let scale = (n as f64) / sum_w;
                    Some(ws.iter().map(|&w| w * scale).collect())
                } else {
                    None
                }
            } else {
                Some(ws.to_vec())
            }
        }
    };
    let w_tot: f64 = match &w_norm {
        None => n as f64,
        Some(ws) => ws.iter().sum(),
    };
    if w_tot <= 0.0 {
        return Ok(v_full);
    }
    if k == 0 {
        v_full[0] = 1.0 / w_tot;
        return Ok(v_full);
    }
    let mut g_wsum = vec![0.0f64; n_groups];
    match &w_norm {
        None => {
            for &g in groups {
                g_wsum[g] += 1.0;
            }
        }
        Some(ws) => {
            for (i, &g) in groups.iter().enumerate() {
                g_wsum[g] += ws[i];
            }
        }
    }
    let mut x_bar = vec![0.0f64; k];
    let mut x_demeaned: Vec<Vec<f64>> = Vec::with_capacity(k);
    let mut g_wx = vec![0.0f64; n_groups];
    for (j, col) in xs.iter().enumerate() {
        g_wx.fill(0.0);
        let mut tot_wx = 0.0f64;
        match &w_norm {
            None => {
                for (i, &g) in groups.iter().enumerate() {
                    let v = col[i];
                    g_wx[g] += v;
                    tot_wx += v;
                }
            }
            Some(ws) => {
                for (i, &g) in groups.iter().enumerate() {
                    let wx = ws[i] * col[i];
                    g_wx[g] += wx;
                    tot_wx += wx;
                }
            }
        }
        x_bar[j] = tot_wx / w_tot;
        for g in 0..n_groups {
            if g_wsum[g] > 0.0 {
                g_wx[g] /= g_wsum[g];
            } else {
                g_wx[g] = 0.0;
            }
        }
        let demeaned: Vec<f64> = (0..n).map(|i| col[i] - g_wx[groups[i]]).collect();
        x_demeaned.push(demeaned);
    }
    let demeaned_slices: Vec<&[f64]> = x_demeaned.iter().map(Vec::as_slice).collect();
    let (s_inv, _, _) =
        invert_gram_or_tsqr(&demeaned_slices, w_norm.as_deref(), false, threads, cancel)?;
    let mut s_xbar = vec![0.0f64; k];
    for a in 0..k {
        let mut acc = 0.0f64;
        for b in 0..k {
            acc += s_inv[(a, b)] * x_bar[b];
        }
        s_xbar[a] = acc;
    }
    let xbar_s_xbar: f64 = x_bar.iter().zip(s_xbar.iter()).map(|(&m, &v)| m * v).sum();
    for a in 0..k {
        for b in 0..k {
            v_full[a * n_cols + b] = s_inv[(a, b)];
        }
        v_full[a * n_cols + cons] = -s_xbar[a];
        v_full[cons * n_cols + a] = -s_xbar[a];
    }
    v_full[cons * n_cols + cons] = (1.0 / w_tot) + xbar_s_xbar;
    for i in 0..n_cols {
        for j in (i + 1)..n_cols {
            let avg = 0.5 * (v_full[i * n_cols + j] + v_full[j * n_cols + i]);
            v_full[i * n_cols + j] = avg;
            v_full[j * n_cols + i] = avg;
        }
    }
    Ok(v_full)
}

fn to_stata_scalar(v: f64) -> StataScalar {
    if v.is_finite() {
        StataScalar::from_f64(v)
    } else {
        StataScalar::Missing(StataMissing::Dot)
    }
}

fn parse_areg_vce(arg: &str) -> Result<AregVce, SessionError> {
    let tokens: Vec<&str> = arg.split_whitespace().collect();
    if tokens.is_empty() {
        return Err(SessionError::syntax("vce() requires a variance type"));
    }
    let kind = tokens[0].to_ascii_lowercase();
    if kind == "ols" {
        if tokens.len() != 1 {
            return Err(SessionError::syntax("vce(ols) takes no arguments"));
        }
        return Ok(AregVce::Ols);
    }
    if "robust".starts_with(&kind) && !kind.is_empty() {
        if tokens.len() != 1 {
            return Err(SessionError::syntax("vce(robust) takes no arguments"));
        }
        return Ok(AregVce::Robust);
    }
    if "cluster".starts_with(&kind) && kind.len() >= 2 {
        if tokens.len() != 2 {
            return Err(SessionError::syntax(
                "vce(cluster clustvar) expects exactly one cluster variable",
            ));
        }
        return Ok(AregVce::Cluster(tokens[1].to_string()));
    }
    if kind == "conley" {
        return Err(SessionError::not_implemented("Conley VCE is not supported"));
    }
    Err(SessionError::syntax(format!(
        "vce({arg}) is not supported on areg"
    )))
}

fn split_first_var_token(raw: &str) -> Result<(String, &str), SessionError> {
    crate::estimation::factor::split_first_var_token(raw)
}

#[cfg(test)]
mod tests {
    use super::{restore_level, within_groups};

    #[test]
    fn group_means_come_out_exactly_at_any_level() {
        let y = [1.0, 2.0, 4.0, 7.0];
        let groups = [0, 0, 1, 1];
        let plain = within_groups(&y, None, &groups, 2);
        // Around the overall mean: 21; within the groups: 0.5 + 4.5.
        assert_eq!((plain.total_ss, plain.ss), (21.0, 5.0));
        let shifted: Vec<f64> = y.iter().map(|y| y + 1e12).collect();
        let shifted = within_groups(&shifted, None, &groups, 2);
        assert_eq!(shifted.dev, plain.dev);
        assert_eq!(shifted.mean, plain.mean + 1e12);
        let weighted = within_groups(&y, Some(&[2.0; 4]), &groups, 2);
        assert_eq!((weighted.total_ss, weighted.ss), (42.0, 10.0));
        // A constant group leaves nothing, not even rounding noise.
        let constant = within_groups(&[0.1, 0.1, 0.1, 0.7, 0.7], None, &[0, 0, 0, 1, 1], 2);
        assert_eq!(constant.ss, 0.0);
    }

    #[test]
    fn the_covariance_of_the_constant_follows_the_level() {
        // Var(cons - 3 b1 - 2 b2) and Cov(cons - 3 b1 - 2 b2, b), the constant last.
        let mut v = [4.0, 1.0, 0.5, 1.0, 9.0, 0.25, 0.5, 0.25, 2.0];
        restore_level(&mut v, &[0, 1], 2, &[3.0, 2.0]);
        assert_eq!(v, [4.0, 1.0, -13.5, 1.0, 9.0, -20.75, -13.5, -20.75, 82.0]);
    }
}
