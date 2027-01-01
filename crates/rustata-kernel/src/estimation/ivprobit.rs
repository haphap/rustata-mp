//! Pure-Rust clean-room `ivprobit` (probit model with continuous endogenous regressors),
//! black-box verified against StataNow/SE 19.5.
//!
//! - Full-information maximum likelihood (default, arbitrary `p >= 1` continuous endogenous
//!   regressors) parameterized with Stata 19.5 `/athrho{i}_{j}` correlations and `/lnsigma{i}`
//!   log standard deviations, supporting `vce(oim|opg|robust|cluster var)`, `[fw|pw|iw]`,
//!   `asis`, `first`/`nofirst`, `iterate(#)`, `level(#)`, replay, and exact affine coordinate
//!   standardization for scale invariance.
//! - Newey (1987) minimum chi-squared / Amemiya GLS two-step estimator (`twostep`), supporting
//!   arbitrary `p >= 1` endogenous regressors, `[fw]`, `asis`, `first`/`nofirst`, `vce(twostep)`,
//!   and exact Wald test of exogeneity (`e(chi2_exog)`, `e(df_exog)`, `e(p_exog)`).
//! - Postestimation `predict` (`xb` default, `stdp`, `equation()`, and for MLE: `pr`/`p`,
//!   `pr asf`, `pr fixedasf`, `pr structural`, `pr asif`, `pr rules`, `scores`) and ASF context
//!   helper for `margins, predict(pr)`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;

use crate::commands::{InRange, extract_if_in, split_options};
use crate::dataset::ts_ops::{canonical_term, materialize_ts_columns, with_ts_columns};
use crate::dataset::{StataNum, StataStorageType};
use crate::estimation::VceOptionBuilder;
use crate::estimation::design_rows::{add_outer_products, no_products, row_dots};
use crate::estimation::factor::{
    ExpandedDesignMatrix, FittedColumnSpec, FittedComponent, FittedDesignSpec, LevelTag,
    ParsedTermList, expand_design_matrix, expand_plain_wildcards, parse_factor_varlist,
};
use crate::estimation::fixreg_bridge::{
    extract_numeric_vec, scale_invariant_rank_row_major, with_interrupt_rollback,
};
use crate::estimation::gradient_steps::{
    Block, Equation, MOVED, POINTS, ROW_BLOCK, StepModel, gradients_at_steps,
};
use crate::estimation::heavy_math::{
    aux_column_spec, continuous_column_spec, equation_subdesign, inv_mills, inv_mills_each,
    invert_oim_psd, invert_opg_psd, ln_norm_cdf, maximize_bfgs_then_newton, maximize_damped,
    norm_cdf, norm_pdf,
};
use crate::estimation::ivregress::cholesky;
use crate::estimation::ml_common::{
    MlDerivs, MlFit, MlProblem, VceSpec, abbrev, chi2_tail, cluster_groups, effective_n, embed,
    invert_sym, mat_vec, matmul, parse_iterate, parse_vce, put, put_macros, put_weight_macros,
    sandwich, screen_class, sym_ginv, symmetrize, wald,
};
use crate::estimation::predict::{
    add_prediction_variable, parse_predict_targets, predict_head_and_mask,
};
use crate::estimation::result::{
    DEFAULT_CONFIDENCE_LEVEL, DisplayOptions, EstimationResult, PredictionLink, is_level_option,
    parse_level_option,
};
use crate::estimation::sample::{
    SampleRoleSpec, WeightKind, WeightSpec, build_estimation_sample,
    extract_weight_clause_with_default,
};
use crate::estimation::selection_multi::temporary_outcome_name;
use crate::estimation::xb_rows::EquationRows;
use crate::runtime::ado_loader::split_option_tokens;
use crate::session::{MatrixCell, SessionError, StataMatrix, StataSession};

const LN_2PI: f64 = 1.837_877_066_409_345_3;

// ---------------------------------------------------------------------------------------------
// Option & syntax parsing
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IvprobitMethod {
    Ml,
    TwoStep,
}

#[derive(Debug, Clone)]
struct IvprobitOpts {
    method: IvprobitMethod,
    vce: Option<VceSpec>,
    asis: bool,
    max_iter: usize,
    level: f64,
    saw_est_only_opt: bool,
    saw_first_opt: bool,
}

fn parse_ivprobit_opts(opts_raw: &str, legacy_v14: bool) -> Result<IvprobitOpts, SessionError> {
    let mut saw_mle = false;
    let mut saw_twostep = false;
    let mut vce_twostep_explicit = false;
    let mut vce_builder = VceOptionBuilder::<VceSpec, String>::default();
    let mut asis = false;
    let mut max_iter = 16_000usize;
    let mut level = DEFAULT_CONFIDENCE_LEVEL;
    let mut saw_noci = false;
    let mut saw_nopvalues = false;
    let mut saw_est_only_opt = false;
    let mut saw_first_opt = false;

    for opt in split_option_tokens(opts_raw) {
        let lower = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref();
        if lower == "mle" && arg.is_none() {
            saw_mle = true;
            saw_est_only_opt = true;
        } else if abbrev(&lower, "twostep", 3) && arg.is_none() {
            saw_twostep = true;
            saw_est_only_opt = true;
        } else if lower == "vce" {
            saw_est_only_opt = true;
            let raw = arg
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("vce() requires an argument"))?;
            let rl = raw.to_ascii_lowercase();
            if rl == "twostep" {
                if vce_twostep_explicit {
                    return Err(SessionError::syntax(
                        "multiple vce specifications not allowed",
                    ));
                }
                vce_twostep_explicit = true;
            } else {
                let v = parse_vce(raw)?;
                match v {
                    VceSpec::Oim | VceSpec::Opg | VceSpec::Robust | VceSpec::Cluster(_) => {
                        vce_builder.set_vce(v)?;
                    }
                    _ => {
                        return Err(SessionError::runtime(
                            198,
                            format!("vce({raw}) not allowed on ivprobit"),
                        ));
                    }
                }
            }
        } else if legacy_v14 && abbrev(&lower, "robust", 1) && arg.is_none() {
            saw_est_only_opt = true;
            vce_builder.set_robust()?;
        } else if legacy_v14 && abbrev(&lower, "cluster", 2) && arg.is_some() {
            saw_est_only_opt = true;
            let cv = arg.unwrap_or("").trim().to_string();
            if cv.is_empty() || cv.split_whitespace().count() != 1 {
                return Err(SessionError::syntax("cluster() requires one variable"));
            }
            vce_builder.set_cluster(cv)?;
        } else if lower == "asis" && arg.is_none() {
            asis = true;
            saw_est_only_opt = true;
        } else if (lower == "first" || lower == "nofirst") && arg.is_none() {
            saw_first_opt = true;
        } else if abbrev(&lower, "iterate", 4) && arg.is_some() {
            max_iter = parse_iterate(arg)?;
            saw_est_only_opt = true;
        } else if is_level_option(&lower) {
            level = parse_level_option(arg)?;
        } else if lower == "noci" && arg.is_none() {
            saw_noci = true;
        } else if abbrev(&lower, "nopvalues", 4) && arg.is_none() {
            saw_nopvalues = true;
        } else if abbrev(&lower, "constraints", 1) && arg.is_some() {
            return Err(SessionError::not_implemented(
                "ivprobit with constraints() is not implemented",
            ));
        } else if lower == "from" && arg.is_some() {
            return Err(SessionError::not_implemented(
                "ivprobit with from() is not implemented",
            ));
        } else if lower == "collinear" && arg.is_none() {
            return Err(SessionError::not_implemented(
                "ivprobit with collinear is not implemented",
            ));
        } else if matches!(
            lower.as_str(),
            "nolog"
                | "log"
                | "nocnsreport"
                | "noomitted"
                | "noemptycells"
                | "baselevels"
                | "allbaselevels"
                | "nofvlabel"
                | "coeflegend"
                | "selegend"
                | "trace"
                | "gradient"
                | "showstep"
                | "hessian"
                | "showtolerance"
                | "difficult"
                | "nonrtolerance"
        ) || lower.starts_with("cformat")
            || lower.starts_with("pformat")
            || lower.starts_with("sformat")
            || lower.starts_with("fvwrap")
            || abbrev(&lower, "tolerance", 3)
            || abbrev(&lower, "ltolerance", 4)
            || abbrev(&lower, "nrtolerance", 5)
            || abbrev(&lower, "technique", 4)
        {
            // Accepted maximization / display formatting options.
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    if saw_mle && saw_twostep {
        return Err(SessionError::runtime(
            184,
            "options mle and twostep may not be combined",
        ));
    }
    if saw_noci && saw_nopvalues {
        return Err(SessionError::runtime(
            198,
            "options noci and nopvalues may not be combined",
        ));
    }
    let method = if saw_twostep {
        IvprobitMethod::TwoStep
    } else {
        IvprobitMethod::Ml
    };
    let vce = vce_builder.finish(|| VceSpec::Robust, VceSpec::Cluster);
    if vce_twostep_explicit && vce.is_some() {
        return Err(SessionError::syntax(
            "multiple vce specifications not allowed",
        ));
    }
    if method == IvprobitMethod::TwoStep && vce.is_some() {
        return Err(SessionError::runtime(
            198,
            "vce() type not allowed with twostep",
        ));
    }
    if method == IvprobitMethod::Ml && vce_twostep_explicit {
        return Err(SessionError::runtime(
            198,
            "vce(twostep) not allowed with mle",
        ));
    }
    Ok(IvprobitOpts {
        method,
        vce,
        asis,
        max_iter,
        level,
        saw_est_only_opt,
        saw_first_opt,
    })
}

struct ParsedIvprobitSyntax {
    dep: String,
    exog: String,
    endog: String,
    excl: String,
    if_expr: Option<String>,
    in_range: Option<InRange>,
    weight: Option<WeightSpec>,
}

/// Split `depvar [exog_before] (endog = excl) [exog_after] [if] [in] [weight]`.
fn split_ivprobit_clause(main_raw: &str) -> Result<ParsedIvprobitSyntax, SessionError> {
    let chars: Vec<char> = main_raw.chars().collect();
    let (mut depth, mut start, mut end) = (0usize, None, None);
    let mut word = String::new();
    for (i, &ch) in chars.iter().enumerate() {
        if depth == 0 && (ch.is_whitespace() || ch == '[') {
            let wl = word.to_ascii_lowercase();
            if wl == "if" || wl == "in" || ch == '[' {
                break;
            }
            word.clear();
            continue;
        }
        match ch {
            '(' => {
                if depth == 0 {
                    start = Some(i);
                }
                depth += 1;
            }
            ')' => {
                if depth == 0 {
                    return Err(SessionError::syntax("unmatched closing parenthesis"));
                }
                depth -= 1;
                if depth == 0 {
                    end = Some(i);
                    break;
                }
            }
            _ if depth == 0 => word.push(ch),
            _ => {}
        }
    }
    let (Some(s), Some(e)) = (start, end) else {
        return Err(SessionError::syntax(
            "syntax is (endogenous varlist = instrumental varlist)",
        ));
    };
    let inside: String = chars[s + 1..e].iter().collect();
    let Some((lhs, rhs)) = inside.split_once('=') else {
        return Err(SessionError::syntax(
            "syntax is (endogenous varlist = instrumental varlist)",
        ));
    };
    let (endog, excl) = (lhs.trim().to_string(), rhs.trim().to_string());
    if endog.is_empty() || excl.is_empty() {
        return Err(SessionError::syntax(
            "syntax is (endogenous varlist = instrumental varlist)",
        ));
    }
    let before: String = chars[..s].iter().collect();
    let after: String = chars[e + 1..].iter().collect();
    let before = before.trim();
    let (dep, exog_before) = match before.split_once(char::is_whitespace) {
        Some((d, r)) => (d.to_string(), r.trim().to_string()),
        None => (before.to_string(), String::new()),
    };
    if dep.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let (after_no_wt, weight) =
        extract_weight_clause_with_default(after.trim(), WeightKind::Frequency)?;
    let (exog_after, if_expr, in_range) = extract_if_in(&after_no_wt)?;
    let exog = [exog_before.as_str(), exog_after.trim()]
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    Ok(ParsedIvprobitSyntax {
        dep,
        exog,
        endog,
        excl,
        if_expr,
        in_range,
        weight,
    })
}

fn rf_eq_name(var_display: &str) -> String {
    var_display.replace('.', "_")
}

// ---------------------------------------------------------------------------------------------
// Separation pre-screening (`e(rules)`)
// ---------------------------------------------------------------------------------------------

fn build_rules_matrix(rules: &[(String, [f64; 4])]) -> StataMatrix {
    let cols: Vec<(String, String)> = (1..=4).map(|i| (String::new(), format!("c{i}"))).collect();
    if rules.is_empty() {
        return StataMatrix::new(
            1,
            4,
            vec![(String::new(), "r1".to_string())],
            cols,
            vec![MatrixCell::Finite(0.0); 4],
        );
    }
    let rnames = rules
        .iter()
        .map(|(n, _)| (String::new(), n.clone()))
        .collect();
    let vals = rules
        .iter()
        .flat_map(|(_, v)| v.iter().copied().map(MatrixCell::Finite))
        .collect();
    StataMatrix::new(rules.len(), 4, rnames, cols, vals)
}

fn eval_single_col_value(
    ds: &crate::dataset::StataDataset,
    col: &FittedColumnSpec,
    row: usize,
) -> Option<f64> {
    let mut prod = 1.0;
    for comp in &col.components {
        match comp {
            FittedComponent::Constant => {}
            FittedComponent::Continuous { var, .. } => {
                match ds.variable(var)?.data().get_num(row)? {
                    StataNum::Finite(v) => prod *= v,
                    _ => return None,
                }
            }
            FittedComponent::FactorLevel { var, level, .. } => {
                match ds.variable(var)?.data().get_num(row)? {
                    StataNum::Finite(v) if (v - *level as f64).abs() <= 1e-12 => {}
                    StataNum::Finite(_) => return Some(0.0),
                    _ => return None,
                }
            }
        }
    }
    Some(prod)
}

/// Interaction cell structurally omitted only because one of its factors sits at its base level.
fn is_partial_base_cell(c: &FittedColumnSpec) -> bool {
    c.is_omitted
        && !c.is_base
        && !c.is_empty
        && !c.is_duplicate
        && c.components.len() > 1
        && c.components
            .iter()
            .all(|x| matches!(x, FittedComponent::FactorLevel { .. }))
        && c.components.iter().any(|x| {
            matches!(
                x,
                FittedComponent::FactorLevel {
                    tag: LevelTag::Base,
                    ..
                }
            )
        })
}

/// Stata's `e(rules)` row name for a column (`o` markers removed, `b`/`bn` kept).
fn rule_row_name(c: &FittedColumnSpec) -> String {
    let comps: Vec<FittedComponent> = c
        .components
        .iter()
        .cloned()
        .map(|x| match x {
            FittedComponent::FactorLevel {
                var,
                level,
                tag: LevelTag::Omitted,
            } => FittedComponent::FactorLevel {
                var,
                level,
                tag: LevelTag::Normal,
            },
            FittedComponent::Continuous { var, .. } => FittedComponent::Continuous {
                var,
                omitted_tag: false,
            },
            other => other,
        })
        .collect();
    FittedColumnSpec::format_stripe_term(&comps, false)
}

type SeparationRuleRow = (String, [f64; 4]);

fn screen_ivprobit_separation(
    session: &StataSession,
    sample_kept_rows: &[usize],
    y_bin: &[bool],
    endog_vars: &[String],
    y2_all: &[Vec<f64>],
    exp: &mut ExpandedDesignMatrix,
    alive: &mut [bool],
) -> Result<(Vec<SeparationRuleRow>, Option<String>), SessionError> {
    let ds = session.dataset();
    let mut base_cols: HashMap<usize, Vec<f64>> = HashMap::new();
    for (j, c) in exp.spec.columns.iter().enumerate() {
        if (c.is_base || is_partial_base_cell(c))
            && !c.is_empty
            && !c.is_duplicate
            && !c.components.is_empty()
            && !matches!(c.components.as_slice(), [FittedComponent::Constant])
        {
            let vals = sample_kept_rows
                .iter()
                .map(|&row| eval_single_col_value(ds, c, row).unwrap_or(0.0))
                .collect();
            base_cols.insert(j, vals);
        }
    }

    let mut rules: Vec<(String, [f64; 4])> = Vec::new();
    let mut checked_endog: HashSet<usize> = HashSet::new();
    let mut checked_x: HashSet<usize> = HashSet::new();
    let mut endog_separated: Option<String> = None;
    loop {
        let (mut n_alive, mut n_pos) = (0usize, 0usize);
        for (i, &is_alive) in alive.iter().enumerate() {
            if is_alive {
                n_alive += 1;
                if y_bin[i] {
                    n_pos += 1;
                }
            }
        }
        if n_alive == 0 || n_pos == 0 || n_pos == n_alive {
            return Err(SessionError::runtime(
                2000,
                "outcome does not vary; remember: 0 = negative outcome, all other nonmissing values = positive outcome",
            ));
        }

        let mut changed = false;
        for m in 0..y2_all.len() {
            if checked_endog.contains(&m) {
                continue;
            }
            if let Some((kept_val, _rule)) =
                crate::estimation::probit::screen_column_float32(&y2_all[m], y_bin, alive)?
            {
                if endog_separated.is_none() {
                    endog_separated = Some(endog_vars[m].clone());
                }
                for (i, is_alive) in alive.iter_mut().enumerate() {
                    if *is_alive && ((y2_all[m][i] as f32) as f64) != kept_val {
                        *is_alive = false;
                    }
                }
                checked_endog.insert(m);
                changed = true;
                break;
            }
        }
        if changed {
            continue;
        }

        for j in 0..exp.spec.columns.len() {
            if checked_x.contains(&j) {
                continue;
            }
            let cs = &exp.spec.columns[j];
            if cs.is_empty
                || cs.is_duplicate
                || (cs.is_omitted && !cs.is_base && !is_partial_base_cell(cs))
                || matches!(cs.components.as_slice(), [FittedComponent::Constant])
            {
                continue;
            }
            let is_base = cs.is_base || is_partial_base_cell(cs);
            let col: &[f64] = if is_base {
                let Some(v) = base_cols.get(&j) else {
                    continue;
                };
                v.as_slice()
            } else {
                exp.full_columns[j].as_slice()
            };
            if let Some((kept_val, rule)) =
                crate::estimation::probit::screen_column_float32(col, y_bin, alive)?
            {
                for (i, is_alive) in alive.iter_mut().enumerate() {
                    if *is_alive && ((col[i] as f32) as f64) != kept_val {
                        *is_alive = false;
                    }
                }
                rules.push((rule_row_name(&exp.spec.columns[j]), rule));
                if !is_base {
                    exp.spec.mark_collinear_omitted(j);
                }
                checked_x.insert(j);
                changed = true;
                break;
            }
        }
        if !changed {
            break;
        }
    }
    Ok((rules, endog_separated))
}

// ---------------------------------------------------------------------------------------------
// Scale-invariant weighted OLS & binary Probit helpers
// ---------------------------------------------------------------------------------------------

fn mirror_upper_to_lower(a: &mut [f64], n: usize) {
    for r in 0..n {
        for c in (r + 1)..n {
            a[c * n + r] = a[r * n + c];
        }
    }
}

fn unscale_sym(jt: &[f64], v_s: &[f64], d: usize) -> Vec<f64> {
    let tmp = matmul(jt, v_s, d, d, d);
    let mut out = vec![0.0; d * d];
    for r in 0..d {
        for c in r..d {
            let mut acc = 0.0;
            for k in 0..d {
                acc += tmp[r * d + k] * jt[c * d + k];
            }
            out[r * d + c] = acc;
            out[c * d + r] = acc;
        }
    }
    out
}

/// Weighted mean of each of the `k` columns of `x`, and the standard deviation or 1.
fn means_and_scales(x: &[f64], k: usize, w: &[f64], wsum: f64) -> (Vec<f64>, Vec<f64>) {
    let mut means = vec![no_products(); k];
    for (row, w) in x.chunks_exact(k).zip(w) {
        for (sum, x) in means.iter_mut().zip(row) {
            *sum += w * x;
        }
    }
    for mean in &mut means {
        *mean /= wsum;
    }
    let mut scales = vec![no_products(); k];
    for (row, w) in x.chunks_exact(k).zip(w) {
        for ((sum, x), mean) in scales.iter_mut().zip(row).zip(&means) {
            *sum += w * (x - mean).powi(2);
        }
    }
    for scale in &mut scales {
        let var = *scale / wsum;
        *scale = if var > 0.0 && var.is_finite() {
            var.sqrt()
        } else {
            1.0
        };
    }
    (means, scales)
}

/// Column-standardize `x` (`n x k`, column `const_col` fixed at `1.0`).
/// Returns `(x_std, jt)` where `b_orig = jt * b_std`.
fn standardize_columns(
    x: &[f64],
    n: usize,
    k: usize,
    const_col: usize,
    w: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let wsum: f64 = w.iter().sum();
    let (mut means, mut scales) = means_and_scales(x, k, w, wsum);
    (means[const_col], scales[const_col]) = (0.0, 1.0);
    let mut xs = Vec::with_capacity(n * k);
    for row in x.chunks_exact(k) {
        let columns = row.iter().zip(&means).zip(&scales);
        xs.extend(columns.map(|((x, mean), scale)| (x - mean) / scale));
        let last = xs.len() - k;
        xs[last + const_col] = 1.0;
    }
    let mut jt = vec![0.0; k * k];
    for j in 0..k {
        if j == const_col {
            jt[const_col * k + const_col] = 1.0;
        } else {
            jt[j * k + j] = 1.0 / scales[j];
            jt[const_col * k + j] = -means[j] / scales[j];
        }
    }
    (xs, jt)
}

type WolsFit = (Vec<f64>, Vec<f64>, Vec<f64>);

/// Weighted OLS `beta = (X'WX)^{-1} X'Wy` in standardized coordinates (`X`: `n x q`, last col = 1).
fn standardized_wols(
    x: &[f64],
    q: usize,
    y: &[f64],
    w: &[f64],
    threads: usize,
) -> Result<WolsFit, SessionError> {
    let n = y.len();
    let (xs, jt) = standardize_columns(x, n, q, q - 1, w);
    let mut xtwy = vec![0.0; q];
    for ((xi, yi), wi) in xs.chunks_exact(q).zip(y).zip(w) {
        let wy = wi * yi;
        for (cell, x) in xtwy.iter_mut().zip(xi) {
            *cell += x * wy;
        }
    }
    let mut xtwx = vec![0.0; q * q];
    add_outer_products(&xs, q, w, &mut xtwx, q, threads);
    mirror_upper_to_lower(&mut xtwx, q);
    let inv_s = invert_sym(&xtwx, q)
        .ok_or_else(|| SessionError::runtime(498, "first-stage instrument matrix is singular"))?;
    let b_s = mat_vec(&inv_s, &xtwy, q);
    let b_orig = mat_vec(&jt, &b_s, q);
    let xtwx_inv = unscale_sym(&jt, &inv_s, q);
    let mut resid = row_dots(x, &b_orig);
    for (r, y) in resid.iter_mut().zip(y) {
        *r = y - *r;
    }
    Ok((b_orig, resid, xtwx_inv))
}

/// Scale-invariant weighted binary Probit MLE on `x` (`n x k`, column `const_col` = 1).
fn fit_binary_probit_std(
    y_bin: &[bool],
    x: &[f64],
    k: usize,
    const_col: usize,
    w: &[f64],
    threads: usize,
) -> Result<(Vec<f64>, Vec<f64>), SessionError> {
    let n = y_bin.len();
    let wsum: f64 = w.iter().sum();
    let (xs, jt) = standardize_columns(x, n, k, const_col, w);

    let eval_ll = |b: &[f64]| -> f64 {
        (row_dots(&xs, b).iter().zip(y_bin).zip(w))
            .map(|((eta, y), wi)| wi * ln_norm_cdf(if *y { 1.0 } else { -1.0 } * eta))
            .sum()
    };
    let eval_derivs = |b: &[f64]| -> (f64, Vec<f64>, Vec<f64>) {
        let (mut ll, mut g, mut h_rows) = (0.0, vec![0.0; k], Vec::with_capacity(n));
        for (i, eta) in row_dots(&xs, b).into_iter().enumerate() {
            let xi = &xs[i * k..(i + 1) * k];
            let q = if y_bin[i] { 1.0 } else { -1.0 };
            let z = q * eta;
            let wi = w[i];
            ll += wi * ln_norm_cdf(z);
            let lam = inv_mills(z);
            let s = wi * q * lam;
            h_rows.push(wi * (lam * (lam + z)).clamp(0.0, 1.0));
            for (cell, x) in g.iter_mut().zip(xi) {
                *cell += s * x;
            }
        }
        let mut neg_h = vec![0.0; k * k];
        add_outer_products(&xs, k, &h_rows, &mut neg_h, k, threads);
        mirror_upper_to_lower(&mut neg_h, k);
        (ll, g, neg_h)
    };

    let mut b = vec![0.0; k];
    let p_bar =
        ((0..n).filter(|&i| y_bin[i]).map(|i| w[i]).sum::<f64>() / wsum).clamp(1e-6, 1.0 - 1e-6);
    b[const_col] = statrs::distribution::ContinuousCDF::inverse_cdf(
        &statrs::distribution::Normal::new(0.0, 1.0).expect("std normal"),
        p_bar,
    );
    let (mut ll, mut g, mut neg_h) = eval_derivs(&b);
    let no_bnd = vec![false; k];
    for _ in 0..60 {
        let g_inf = g.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let (inv_h, rk) = invert_oim_psd(&neg_h, k, &no_bnd, k);
        if rk == 0 || g_inf < 1e-11 {
            break;
        }
        let step = mat_vec(&inv_h, &g, k);
        let mut alpha = 1.0;
        let mut b_new = b.clone();
        let mut accepted = false;
        for _ in 0..45 {
            for j in 0..k {
                b_new[j] = b[j] + alpha * step[j];
            }
            let ll_new = eval_ll(&b_new);
            if ll_new.is_finite() && ll_new >= ll - 1e-12 * ll.abs().max(1.0) {
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
        let (nll, ng, nnh) = eval_derivs(&b_new);
        let rel = b_new
            .iter()
            .zip(&b)
            .map(|(a, c)| (a - c).abs() / (c.abs() + 1.0))
            .fold(0.0_f64, f64::max);
        (b, ll, g, neg_h) = (b_new, nll, ng, nnh);
        if rel < 1e-11 && g.iter().map(|v| v.abs()).fold(0.0_f64, f64::max) < 1e-9 {
            break;
        }
    }
    let (v_s, _) = invert_oim_psd(&neg_h, k, &no_bnd, k);
    Ok((mat_vec(&jt, &b, k), unscale_sym(&jt, &v_s, k)))
}

// ---------------------------------------------------------------------------------------------
// Multivariate ivprobit MLE parameterization & exact analytic scores
// ---------------------------------------------------------------------------------------------

fn athrho_pairs(p: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(p * (p + 1) / 2);
    for j in 0..p {
        for i in (j + 1)..=p {
            out.push((i, j));
        }
    }
    out
}

struct ErrorCov {
    r: Vec<f64>,       // (p+1) x (p+1)
    sig: Vec<f64>,     // p+1, sig[0] = 1
    c: Vec<f64>,       // p
    s22: Vec<f64>,     // p x p
    s22_inv: Vec<f64>, // p x p
    logdet_s22: f64,
    gain: Vec<f64>, // S22^{-1} c
    sc: f64,        // sqrt(1 - c' S22^{-1} c)
}

fn decode_error_cov(p: usize, athrho: &[f64], lnsig: &[f64]) -> Option<ErrorCov> {
    let m1 = p + 1;
    let pairs = athrho_pairs(p);
    if athrho.len() != pairs.len() || lnsig.len() != p {
        return None;
    }
    let mut r = vec![0.0; m1 * m1];
    for i in 0..m1 {
        r[i * m1 + i] = 1.0;
    }
    for (&val, &(i, j)) in athrho.iter().zip(&pairs) {
        if !val.is_finite() || val.abs() > 18.0 {
            return None;
        }
        let rho = val.tanh();
        r[i * m1 + j] = rho;
        r[j * m1 + i] = rho;
    }
    let mut sig = Vec::with_capacity(m1);
    sig.push(1.0);
    for &ls in lnsig {
        if !ls.is_finite() || !(-30.0..=30.0).contains(&ls) {
            return None;
        }
        let s = ls.exp();
        if !(s > 0.0 && s.is_finite()) {
            return None;
        }
        sig.push(s);
    }
    let c: Vec<f64> = (0..p).map(|m| sig[m + 1] * r[(m + 1) * m1]).collect();
    let mut s22 = vec![0.0; p * p];
    for a in 0..p {
        for b in 0..p {
            s22[a * p + b] = sig[a + 1] * sig[b + 1] * r[(a + 1) * m1 + (b + 1)];
        }
    }
    let l22 = cholesky(&s22, p)?;
    let mut logdet_s22 = 0.0;
    for a in 0..p {
        let d = l22[a * p + a];
        if !(d > 1e-14 && d.is_finite()) {
            return None;
        }
        logdet_s22 += 2.0 * d.ln();
    }
    let s22_inv = invert_sym(&s22, p)?;
    let gain = mat_vec(&s22_inv, &c, p);
    let sc2 = 1.0 - c.iter().zip(&gain).map(|(a, b)| a * b).sum::<f64>();
    if !(sc2 > 1e-13 && sc2.is_finite()) {
        return None;
    }
    Some(ErrorCov {
        r,
        sig,
        c,
        s22,
        s22_inv,
        logdet_s22,
        gain,
        sc: sc2.sqrt(),
    })
}

fn sigma_stripe(dep: &str) -> String {
    match dep.split_once('.') {
        Some((op, base)) => format!("{op}e.{base}"),
        None => format!("e.{dep}"),
    }
}

fn build_sigma_matrix(dep_names: &[String], athrho: &[f64], lnsig: &[f64]) -> Option<StataMatrix> {
    let p = lnsig.len();
    let m1 = p + 1;
    let cov = decode_error_cov(p, athrho, lnsig)?;
    let mut cells = Vec::with_capacity(m1 * m1);
    for i in 0..m1 {
        for j in 0..m1 {
            let v = match (i, j) {
                (0, 0) => 1.0,
                (0, j) => cov.c[j - 1],
                (i, 0) => cov.c[i - 1],
                (i, j) => cov.s22[(i - 1) * p + (j - 1)],
            };
            cells.push(MatrixCell::Finite(v));
        }
    }
    let stripes: Vec<(String, String)> = dep_names
        .iter()
        .map(|s| (String::new(), sigma_stripe(s)))
        .collect();
    Some(StataMatrix::new(m1, m1, stripes.clone(), stripes, cells))
}

struct IvprobitMlProblem {
    n: usize,
    p: usize,
    k_eq1: usize,
    q_rf: usize,
    n_ath: usize,
    dim: usize,
    y_bin: Vec<bool>,
    y2: Vec<f64>,
    x_eq1: Vec<f64>,
    x_rf: Vec<f64>,
    w: Vec<f64>,
    pairs: Vec<(usize, usize)>,
    threads: usize,
}

/// What a row of [`IvprobitMlProblem`] needs at `L` points, and its derivatives.
struct RowTerms<const L: usize> {
    /// Residuals of the reduced forms.
    v: Vec<[f64; L]>,
    uinv: Vec<[f64; L]>,
    dc: Vec<[f64; L]>,
    gs: Vec<[f64; L]>,
    /// Derivatives in the linear index of each equation.
    index: Vec<[f64; L]>,
    /// Derivatives in the `/athrho`s and `/lnsigma`s.
    aux: Vec<[f64; L]>,
}

impl<const L: usize> RowTerms<L> {
    fn new(p: usize, n_ath: usize) -> Self {
        Self {
            v: vec![[0.0; L]; p],
            uinv: vec![[0.0; L]; p],
            dc: vec![[0.0; L]; p],
            gs: vec![[0.0; L]; p * p],
            index: vec![[0.0; L]; p + 1],
            aux: vec![[0.0; L]; n_ath + p],
        }
    }
}

/// The points of a [`StepGroup`] in the parameters of the error covariance.
struct IvprobitPoints {
    /// The covariance at each point, if the group moves one of its parameters.
    cov: Vec<Option<ErrorCov>>,
    /// Whether the log likelihood exists at the point.
    exist: [bool; POINTS],
}

/// [`IvprobitMlProblem`] at a parameter vector with the error covariance `cov`.
struct IvprobitSteps<'a> {
    problem: &'a IvprobitMlProblem,
    cov: &'a ErrorCov,
}

impl StepModel for IvprobitSteps<'_> {
    type Points = IvprobitPoints;

    fn weights(&self) -> &[f64] {
        &self.problem.w
    }

    fn equations(&self) -> Vec<Equation<'_>> {
        self.problem.equations().collect()
    }

    #[inline(always)]
    fn derivatives(
        &self,
        points: &mut IvprobitPoints,
        rows: Range<usize>,
        index: &[Block],
        d: &mut [Block],
    ) {
        let problem = self.problem;
        let mut t = RowTerms::<POINTS>::new(problem.p, problem.n_ath);
        let mut t1 = RowTerms::<1>::new(problem.p, problem.n_ath);
        for (r, i) in rows.enumerate() {
            if points.cov.is_empty() {
                let fits = |m: usize| index[m + 1][r];
                let exist = problem.row_at_points(self.cov, i, &index[0][r], fits, &mut t);
                for (all, exist) in points.exist.iter_mut().zip(exist) {
                    *all &= exist;
                }
                for (d, t) in d.iter_mut().zip(t.index.iter().chain(&t.aux)) {
                    d[r] = *t;
                }
            }
            for (e, own) in points.cov.iter().enumerate() {
                let fits = |m: usize| [index[m + 1][r][e]];
                let (eta1, cov) = ([index[0][r][e]], own.as_ref().unwrap_or(self.cov));
                let [exists] = problem.row_at_points(cov, i, &eta1, fits, &mut t1);
                points.exist[e] &= exists;
                for (d, t) in d.iter_mut().zip(t1.index.iter().chain(&t1.aux)) {
                    d[r][e] = t[0];
                }
            }
        }
    }
}

impl IvprobitMlProblem {
    fn equations(&self) -> impl Iterator<Item = Equation<'_>> {
        let equation = |first: usize, k: usize, x| Equation {
            first,
            k,
            x,
            start: None,
        };
        let forms = (0..self.p).map(move |m| (self.k_eq1 + m * self.q_rf, self.q_rf, &self.x_rf));
        std::iter::once((0, self.k_eq1, &self.x_eq1))
            .chain(forms)
            .map(move |(first, k, x)| equation(first, k, &x[..]))
    }

    /// The standardized index of a row and the quadratic form of its residuals `t.v`.
    #[inline(always)]
    fn index_and_quad<const L: usize>(
        &self,
        cov: &ErrorCov,
        eta1: &[f64; L],
        t: &mut RowTerms<L>,
    ) -> ([f64; L], [f64; L]) {
        let p = self.p;
        let inv_sc = 1.0 / cov.sc;
        let (mut quad, mut gv) = ([0.0; L], [0.0; L]);
        for (a, uinv) in t.uinv.iter_mut().enumerate() {
            *uinv = [no_products(); L];
            for (s, v) in cov.s22_inv[a * p..(a + 1) * p].iter().zip(&t.v) {
                for (u, v) in uinv.iter_mut().zip(v) {
                    *u += s * v;
                }
            }
            for e in 0..L {
                quad[e] += t.v[a][e] * uinv[e];
                gv[e] += cov.gain[a] * t.v[a][e];
            }
        }
        (std::array::from_fn(|e| (eta1[e] + gv[e]) * inv_sc), quad)
    }

    /// Log likelihood of a row at [`Self::index_and_quad`], where `qi` is its sign.
    #[inline(always)]
    fn row_ll(&self, cov: &ErrorCov, qi: f64, mi: f64, quad: f64) -> f64 {
        let const_term = -0.5 * (self.p as f64) * LN_2PI - 0.5 * cov.logdet_s22;
        ln_norm_cdf(qi * mi) + const_term - 0.5 * quad
    }

    /// The derivatives of a row after [`Self::index_and_quad`].
    #[inline(always)]
    fn row_derivs<const L: usize>(
        &self,
        cov: &ErrorCov,
        qi: f64,
        mi: &[f64; L],
        t: &mut RowTerms<L>,
    ) {
        let (p, m1) = (self.p, self.p + 1);
        let inv_sc = 1.0 / cov.sc;
        let RowTerms { uinv, dc, gs, .. } = t;
        let lam = inv_mills_each(&mi.map(|mi| qi * mi));
        let ai: [f64; L] = std::array::from_fn(|e| qi * lam[e] * inv_sc);
        let bi: [f64; L] = std::array::from_fn(|e| ai[e] * mi[e] * inv_sc);
        t.index[0] = ai;
        for m in 0..p {
            let (gain, uinv) = (cov.gain[m], &uinv[m]);
            t.index[m + 1] = std::array::from_fn(|e| uinv[e] - ai[e] * gain);
            dc[m] = std::array::from_fn(|e| ai[e] * uinv[e] + bi[e] * gain);
        }
        for a in 0..p {
            for b in 0..p {
                let (ua, ub, ga, gb) = (&uinv[a], &uinv[b], cov.gain[a], cov.gain[b]);
                let s22_inv = cov.s22_inv[a * p + b];
                gs[a * p + b] = std::array::from_fn(|e| {
                    0.5 * (ua[e] * ub[e] - s22_inv)
                        - 0.5 * ai[e] * (ga * ub[e] + ua[e] * gb)
                        - 0.5 * bi[e] * ga * gb
                });
            }
        }
        for (aux, &(ri, rj)) in t.aux.iter_mut().zip(&self.pairs) {
            let rho = cov.r[ri * m1 + rj];
            let dr = 1.0 - rho * rho;
            *aux = if rj == 0 {
                let (dc, sig) = (&dc[ri - 1], cov.sig[ri]);
                std::array::from_fn(|e| dc[e] * sig * dr)
            } else {
                let (gs, si, sj) = (&gs[(ri - 1) * p + (rj - 1)], cov.sig[ri], cov.sig[rj]);
                std::array::from_fn(|e| 2.0 * gs[e] * si * sj * dr)
            };
        }
        for (m, aux) in t.aux[self.n_ath..].iter_mut().enumerate() {
            let mut sum_gs = [no_products(); L];
            for (gs, s22) in gs[m * p..(m + 1) * p].iter().zip(&cov.s22[m * p..]) {
                for (sum, gs) in sum_gs.iter_mut().zip(gs) {
                    *sum += gs * s22;
                }
            }
            let (dc, c) = (&dc[m], cov.c[m]);
            *aux = std::array::from_fn(|e| dc[e] * c + 2.0 * sum_gs[e]);
        }
    }

    /// The terms of row `i` with index `eta1` and reduced forms `fits`: `false` at points where its
    /// log likelihood is not finite.
    #[inline(always)]
    fn row_at_points<const L: usize>(
        &self,
        cov: &ErrorCov,
        i: usize,
        eta1: &[f64; L],
        fits: impl Fn(usize) -> [f64; L],
        t: &mut RowTerms<L>,
    ) -> [bool; L] {
        let qi = if self.y_bin[i] { 1.0 } else { -1.0 };
        for (m, v) in t.v.iter_mut().enumerate() {
            let y2 = self.y2[i * self.p + m];
            *v = fits(m).map(|fit| y2 - fit);
        }
        let (mi, quad) = self.index_and_quad(cov, eta1, t);
        self.row_derivs(cov, qi, &mi, t);
        // The logarithm is finite unless these are out of all bounds.
        let mut finite = [true; L];
        for e in 0..L {
            finite[e] = (mi[e].abs() < 1e100 && quad[e].abs() < 1e100)
                || self.row_ll(cov, qi, mi[e], quad[e]).is_finite();
        }
        finite
    }

    /// The points of the group of coefficients that starts at `first`, moved by `h` from `theta`.
    fn points(&self, first: usize, theta: &[f64], h: &[f64]) -> IvprobitPoints {
        let ath_base = self.k_eq1 + self.p * self.q_rf;
        let mut points = IvprobitPoints {
            cov: Vec::new(),
            exist: [true; POINTS],
        };
        if first + MOVED > ath_base {
            for (e, exists) in points.exist.iter_mut().enumerate() {
                let j = first + e / 2;
                let own = (ath_base..self.dim).contains(&j).then(|| {
                    let mut moved = theta[ath_base..].to_vec();
                    moved[j - ath_base] = theta[j] + if e % 2 == 0 { h[j] } else { -h[j] };
                    let (athrho, lnsigma) = moved.split_at(self.n_ath);
                    decode_error_cov(self.p, athrho, lnsigma)
                });
                *exists = !matches!(own, Some(None));
                points.cov.push(own.flatten());
            }
        }
        points
    }

    fn eval_core(
        &self,
        theta: &[f64],
        want_grad: bool,
        want_scores: bool,
    ) -> Option<(f64, Vec<f64>, Vec<f64>)> {
        let ath_base = self.k_eq1 + self.p * self.q_rf;
        let ls_base = ath_base + self.n_ath;
        let cov = decode_error_cov(self.p, &theta[ath_base..ls_base], &theta[ls_base..])?;
        let mut ll = 0.0;
        let mut grad = vec![0.0; if want_grad { self.dim } else { 0 }];
        let mut scores = vec![0.0; if want_scores { self.n * self.dim } else { 0 }];
        let mut t = RowTerms::<1>::new(self.p, self.n_ath);
        let equations: Vec<_> = self.equations().collect();
        let mut indexes = vec![Vec::new(); equations.len()];
        for start in (0..self.n).step_by(ROW_BLOCK) {
            let rows = start..(start + ROW_BLOCK).min(self.n);
            for (eq, out) in equations.iter().zip(&mut indexes) {
                let x = &eq.x[rows.start * eq.k..rows.end * eq.k];
                *out = row_dots(x, &theta[eq.first..eq.first + eq.k]);
            }
            for (r, i) in rows.enumerate() {
                let wi = self.w[i];
                for m in 0..self.p {
                    t.v[m] = [self.y2[i * self.p + m] - indexes[m + 1][r]];
                }
                let qi = if self.y_bin[i] { 1.0 } else { -1.0 };
                let ([mi], [quad]) = self.index_and_quad(&cov, &[indexes[0][r]], &mut t);
                let ll_i = self.row_ll(&cov, qi, mi, quad);
                if !ll_i.is_finite() {
                    return None;
                }
                ll += wi * ll_i;
                if !want_grad && !want_scores {
                    continue;
                }
                self.row_derivs(&cov, qi, &[mi], &mut t);
                for (eq, [d]) in equations.iter().zip(&t.index) {
                    let x = &eq.x[i * eq.k..(i + 1) * eq.k];
                    if want_grad {
                        for (cell, x) in grad[eq.first..].iter_mut().zip(x) {
                            *cell += wi * (d * x);
                        }
                    }
                    if want_scores {
                        for (cell, x) in scores[i * self.dim + eq.first..].iter_mut().zip(x) {
                            *cell = d * x;
                        }
                    }
                }
                if want_grad {
                    for (cell, [s]) in grad[ath_base..].iter_mut().zip(&t.aux) {
                        *cell += wi * s;
                    }
                }
                if want_scores {
                    scores[i * self.dim + ath_base..][..t.aux.len()]
                        .copy_from_slice(t.aux.as_flattened());
                }
            }
        }
        Some((ll, grad, scores))
    }

    fn ll_and_grad(&self, theta: &[f64]) -> Option<(f64, Vec<f64>)> {
        self.eval_core(theta, true, false).map(|(ll, g, _)| (ll, g))
    }

    fn scores(&self, theta: &[f64]) -> Vec<f64> {
        self.eval_core(theta, false, true)
            .map(|(_, _, sc)| sc)
            .unwrap_or_else(|| vec![0.0; self.n * self.dim])
    }

    /// The negative Hessian from central differences of the gradient at `theta`, where the
    /// covariance is `cov`; `interior` tells that it is far from singular.
    fn neg_hessian(&self, theta: &[f64], cov: &ErrorCov, interior: bool) -> Vec<f64> {
        let p = self.dim;
        let h: Vec<f64> = theta.iter().map(|v| 1e-6 * v.abs().max(1.0)).collect();
        let mut neg_h = vec![0.0; p * p];
        let mut missing = Vec::new();
        let model = IvprobitSteps { problem: self, cov };
        let points = |first| self.points(first, theta, &h);
        for group in gradients_at_steps(&model, theta, &h, self.threads, points) {
            for (c, h) in h[group.first..].iter().take(MOVED).enumerate() {
                let exist = [2 * c, 2 * c + 1].map(|e| group.points.exist[e]);
                if interior || exist == [true; 2] {
                    group.write_column(c, *h, exist, &mut neg_h);
                } else {
                    missing.push(group.first + c);
                }
            }
        }
        if !missing.is_empty() {
            self.shorten_steps(theta, &missing, &mut neg_h);
        }
        symmetrize(&mut neg_h, p);
        neg_h
    }

    /// Fills the columns `columns` of the negative Hessian with steps that stay in the parameter
    /// space.
    fn shorten_steps(&self, theta: &[f64], columns: &[usize], neg_h: &mut [f64]) {
        let p = self.dim;
        let base_g = self
            .ll_and_grad(theta)
            .map(|(_, g)| g)
            .unwrap_or_else(|| vec![0.0; p]);
        let (mut bp, mut bm) = (theta.to_vec(), theta.to_vec());
        for &j in columns {
            let mut h = 1e-6 * theta[j].abs().max(1.0);
            let mut filled = false;
            for _ in 0..10 {
                bp[j] = theta[j] + h;
                bm[j] = theta[j] - h;
                let (gp, gm) = (self.ll_and_grad(&bp), self.ll_and_grad(&bm));
                bp[j] = theta[j];
                bm[j] = theta[j];
                if let (Some((_, gp)), Some((_, gm))) = (gp, gm) {
                    let inv2h = 0.5 / h;
                    for i in 0..p {
                        neg_h[i * p + j] = -(gp[i] - gm[i]) * inv2h;
                    }
                    filled = true;
                    break;
                }
                h *= 0.25;
            }
            if !filled {
                let mut h1 = 1e-6 * theta[j].abs().max(1.0);
                'outer: for _ in 0..10 {
                    for dir in [1.0, -1.0] {
                        bp[j] = theta[j] + dir * h1;
                        if let Some((_, g1)) = self.ll_and_grad(&bp) {
                            bp[j] = theta[j];
                            let inv_h = dir / h1;
                            for i in 0..p {
                                neg_h[i * p + j] = -(g1[i] - base_g[i]) * inv_h;
                            }
                            break 'outer;
                        }
                        bp[j] = theta[j];
                    }
                    h1 *= 0.25;
                }
            }
        }
    }
}

impl MlProblem for IvprobitMlProblem {
    fn dim(&self) -> usize {
        self.dim
    }
    fn loglik(&self, b: &[f64]) -> f64 {
        self.eval_core(b, false, false)
            .map_or(f64::NEG_INFINITY, |(ll, _, _)| ll)
    }
    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let Some((ll, grad)) = self.ll_and_grad(b) else {
            return MlDerivs {
                ll: f64::NEG_INFINITY,
                grad: vec![0.0; self.dim],
                neg_h: vec![0.0; self.dim * self.dim],
            };
        };
        let ath_base = self.k_eq1 + self.p * self.q_rf;
        let ls_base = ath_base + self.n_ath;
        let cov = decode_error_cov(self.p, &b[ath_base..ls_base], &b[ls_base..])
            .expect("the log likelihood exists");
        let neg_h = self.neg_hessian(b, &cov, cov.sc > 0.05);
        MlDerivs { ll, grad, neg_h }
    }
}

// ---------------------------------------------------------------------------------------------
// Command execution: MLE & Newey two-step
// ---------------------------------------------------------------------------------------------

/// Execute `ivprobit depvar [varlist1] (varlist2 = varlist_iv) [if] [in] [weight] [, options]`.
pub fn exec_ivprobit(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_interrupt_rollback(session, |session| {
        with_ts_columns(session, true, |session| exec_ivprobit_inner(session, rest))
    })
}

fn replay_ivprobit(session: &mut StataSession, opts: &IvprobitOpts) -> Result<(), SessionError> {
    if opts.saw_est_only_opt {
        return Err(SessionError::runtime(
            198,
            "estimation option not allowed on replay",
        ));
    }
    let est = session
        .active_estimation()
        .filter(|e| e.cmd == "ivprobit")
        .cloned()
        .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
    if opts.saw_first_opt && est.macros.get("method").map(String::as_str) == Some("twostep") {
        return Err(SessionError::runtime(
            198,
            "option first/nofirst not allowed on twostep replay",
        ));
    }
    est.publish_owned_with_display(session, opts.level, DisplayOptions::default())
}

#[allow(clippy::too_many_lines)]
fn exec_ivprobit_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let opts = parse_ivprobit_opts(opts_raw, session.version_num() < 15.0)?;
    if main_raw.trim().is_empty() {
        return replay_ivprobit(session, &opts);
    }

    let syn = split_ivprobit_clause(main_raw)?;
    if let Some(ws) = &syn.weight {
        if ws.kind == WeightKind::Analytic {
            return Err(SessionError::runtime(101, "aweights not allowed"));
        }
        if opts.method == IvprobitMethod::TwoStep
            && matches!(ws.kind, WeightKind::Probability | WeightKind::Importance)
        {
            return Err(SessionError::runtime(
                498,
                format!("{}s not allowed with twostep", ws.kind.stata_name()),
            ));
        }
        if ws.kind == WeightKind::Probability
            && matches!(opts.vce, Some(VceSpec::Oim | VceSpec::Opg))
        {
            return Err(SessionError::runtime(
                198,
                "vce(oim/opg) not allowed with pweights",
            ));
        }
    }
    let vce = match (&opts.method, &opts.vce, syn.weight.as_ref().map(|w| w.kind)) {
        (IvprobitMethod::TwoStep, _, _) => VceSpec::Oim,
        (IvprobitMethod::Ml, Some(v), _) => v.clone(),
        (IvprobitMethod::Ml, None, Some(WeightKind::Probability)) => VceSpec::Robust,
        (IvprobitMethod::Ml, None, _) => VceSpec::Oim,
    };

    // Materialize depvar, endogenous vars, exogenous vars, excluded instruments, and cluster var.
    let dep_var = canonical_term(syn.dep.trim());
    materialize_ts_columns(session, std::slice::from_ref(&dep_var))?;
    if session.dataset().variable(&dep_var).is_none() {
        return Err(SessionError::runtime(
            111,
            format!("variable {dep_var} not found"),
        ));
    }

    let endog_toks: Vec<String> = expand_plain_wildcards(session.dataset(), &syn.endog)?
        .split_whitespace()
        .map(str::to_string)
        .collect();
    if endog_toks.is_empty() {
        return Err(SessionError::syntax("endogenous varlist required"));
    }
    let mut endog_vars: Vec<String> = Vec::with_capacity(endog_toks.len());
    let mut seen_endog: HashSet<String> = HashSet::new();
    for tok in &endog_toks {
        if tok.contains('#') {
            return Err(SessionError::runtime(
                198,
                format!("factor-variable interactions not allowed in endogenous list: {tok}"),
            ));
        }
        if let Some((prefix, _)) = tok.split_once('.')
            && !prefix
                .to_ascii_lowercase()
                .chars()
                .all(|c| matches!(c, 'l' | 'f' | 'd' | 's' | '0'..='9'))
        {
            return Err(SessionError::runtime(
                198,
                format!("factor variables not allowed in endogenous list: {tok}"),
            ));
        }
        let canon = canonical_term(tok);
        if !seen_endog.insert(canon.clone()) {
            return Err(SessionError::runtime(
                498,
                format!("duplicate endogenous variable {canon}"),
            ));
        }
        if canon == dep_var {
            return Err(SessionError::runtime(
                498,
                format!("dependent variable {canon} may not also be endogenous"),
            ));
        }
        endog_vars.push(canon);
    }
    materialize_ts_columns(session, &endog_vars)?;
    for ev in &endog_vars {
        if session.dataset().variable(ev).is_none() {
            return Err(SessionError::runtime(
                111,
                format!("variable {ev} not found"),
            ));
        }
    }
    let p_endog = endog_vars.len();

    let exog_parsed = if syn.exog.trim().is_empty() {
        ParsedTermList::default()
    } else {
        let exp = expand_plain_wildcards(session.dataset(), &syn.exog)?;
        let parsed = parse_factor_varlist(&exp)?;
        materialize_ts_columns(session, &parsed.referenced_variables())?;
        parsed
    };
    let exog_ref_vars = exog_parsed.referenced_variables();
    for rv in &exog_ref_vars {
        if seen_endog.contains(rv) {
            return Err(SessionError::runtime(
                498,
                format!("variable {rv} cannot be both endogenous and exogenous"),
            ));
        }
    }

    let excl_exp_str = expand_plain_wildcards(session.dataset(), &syn.excl)?;
    let excl_parsed_all = parse_factor_varlist(&excl_exp_str)?;
    materialize_ts_columns(session, &excl_parsed_all.referenced_variables())?;
    for rv in &excl_parsed_all.referenced_variables() {
        if seen_endog.contains(rv) {
            return Err(SessionError::runtime(
                498,
                format!("endogenous variable {rv} cannot be an instrument"),
            ));
        }
    }
    let exog_term_keys: HashSet<String> =
        exog_parsed.terms.iter().map(|t| format!("{t:?}")).collect();
    let excl_parsed = ParsedTermList {
        terms: excl_parsed_all
            .terms
            .into_iter()
            .filter(|t| !exog_term_keys.contains(&format!("{t:?}")))
            .collect(),
    };
    let excl_ref_vars = excl_parsed.referenced_variables();

    let cluster_var = match &vce {
        VceSpec::Cluster(cv) => {
            let canon = canonical_term(cv);
            materialize_ts_columns(session, std::slice::from_ref(&canon))?;
            if session.dataset().variable(&canon).is_none() {
                return Err(SessionError::runtime(
                    111,
                    format!("variable {cv} not found"),
                ));
            }
            Some((cv.clone(), canon))
        }
        _ => None,
    };

    let mut required_numeric_vars = vec![dep_var.clone()];
    required_numeric_vars.extend(endog_vars.iter().cloned());
    required_numeric_vars.extend(exog_ref_vars.iter().cloned());
    required_numeric_vars.extend(excl_ref_vars.iter().cloned());
    let required_any_type_vars: Vec<String> = cluster_var
        .as_ref()
        .map(|(_, c)| vec![c.clone()])
        .unwrap_or_default();

    let sample = build_estimation_sample(
        session,
        &SampleRoleSpec {
            if_expr: syn.if_expr,
            in_range: syn.in_range,
            required_numeric_vars,
            required_any_type_vars,
            weight: syn.weight.clone(),
        },
    )?;
    if sample.n_kept() == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }

    let n_init = sample.n_kept();
    let w_kind = syn.weight.as_ref().map(|w| w.kind);
    let w_all: Vec<f64> = sample
        .weights()
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| vec![1.0; n_init]);

    let y1_all = extract_numeric_vec(session.dataset(), &dep_var, sample.kept_rows())?;
    let y_bin_all: Vec<bool> = y1_all.iter().map(|&v| v != 0.0).collect();
    if y_bin_all.iter().all(|&b| b) || y_bin_all.iter().all(|&b| !b) {
        return Err(SessionError::runtime(
            2000,
            "outcome does not vary; remember: 0 = negative outcome, all other nonmissing values = positive outcome",
        ));
    }
    let y2_all: Vec<Vec<f64>> = endog_vars
        .iter()
        .map(|ev| extract_numeric_vec(session.dataset(), ev, sample.kept_rows()))
        .collect::<Result<_, _>>()?;

    let mut x1_exp =
        expand_design_matrix(session.dataset(), &sample, &exog_parsed, &dep_var, false)?;
    let mut x2_exp = expand_design_matrix(session.dataset(), &sample, &excl_parsed, "", false)?;

    let mut alive = vec![true; n_init];
    let (mut rules_rows, mut rules_x2) = if opts.asis {
        // Accept `asis` cleanly when no perfect separation exists; fail closed (`r(199)`)
        // when separation is actually present rather than diverging or emulating Stata's
        // internal `asis` omission quirks silently.
        let mut probe_x1 = x1_exp.clone();
        let mut probe_alive = alive.clone();
        let sep_x1 = match screen_ivprobit_separation(
            session,
            sample.kept_rows(),
            &y_bin_all,
            &endog_vars,
            &y2_all,
            &mut probe_x1,
            &mut probe_alive,
        ) {
            Ok((ref r, None)) if r.is_empty() => false,
            Ok(_) | Err(_) => true,
        };
        let sep_x2 = if !sep_x1 && opts.method == IvprobitMethod::TwoStep {
            let mut probe_x2 = x2_exp.clone();
            match screen_ivprobit_separation(
                session,
                sample.kept_rows(),
                &y_bin_all,
                &endog_vars,
                &y2_all,
                &mut probe_x2,
                &mut probe_alive,
            ) {
                Ok((ref r, None)) if r.is_empty() => false,
                Ok(_) | Err(_) => true,
            }
        } else {
            false
        };
        if sep_x1 || sep_x2 {
            return Err(SessionError::not_implemented(
                "ivprobit with asis on perfectly separated data is not implemented",
            ));
        }
        (Vec::new(), Vec::new())
    } else {
        let (r1, endog_sep1) = screen_ivprobit_separation(
            session,
            sample.kept_rows(),
            &y_bin_all,
            &endog_vars,
            &y2_all,
            &mut x1_exp,
            &mut alive,
        )?;
        if let Some(ev) = endog_sep1 {
            return Err(SessionError::runtime(
                498,
                format!("endogenous variable {ev} predicts the outcome perfectly"),
            ));
        }
        let r2 = if opts.method == IvprobitMethod::TwoStep {
            let (mut r2, endog_sep2) = screen_ivprobit_separation(
                session,
                sample.kept_rows(),
                &y_bin_all,
                &endog_vars,
                &y2_all,
                &mut x2_exp,
                &mut alive,
            )?;
            if let Some(ev) = endog_sep2 {
                return Err(SessionError::runtime(
                    498,
                    format!("endogenous variable {ev} predicts the outcome perfectly"),
                ));
            }
            if !r2.is_empty() {
                let (r1_post, endog_sep_post) = screen_ivprobit_separation(
                    session,
                    sample.kept_rows(),
                    &y_bin_all,
                    &endog_vars,
                    &y2_all,
                    &mut x1_exp,
                    &mut alive,
                )?;
                if let Some(ev) = endog_sep_post {
                    return Err(SessionError::runtime(
                        498,
                        format!("endogenous variable {ev} predicts the outcome perfectly"),
                    ));
                }
                r2.extend(r1_post);
            }
            r2
        } else {
            Vec::new()
        };
        (r1, r2)
    };
    let alive_rows: Vec<usize> = (0..n_init).filter(|&i| alive[i]).collect();
    let n = alive_rows.len();
    if n == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }

    let y_bin: Vec<bool> = alive_rows.iter().map(|&r| y_bin_all[r]).collect();
    let w: Vec<f64> = alive_rows.iter().map(|&r| w_all[r]).collect();
    let wsum: f64 = w.iter().sum();
    let threads = session.processors();
    let n_eff = effective_n(&w_all, &alive_rows, w_kind);

    let mut y2_cols: Vec<Vec<f64>> = Vec::with_capacity(p_endog);
    for (m, col) in y2_all.iter().enumerate() {
        let v: Vec<f64> = alive_rows.iter().map(|&r| col[r]).collect();
        let mu = (0..n).map(|i| w[i] * v[i]).sum::<f64>() / wsum;
        let var = (0..n).map(|i| w[i] * (v[i] - mu).powi(2)).sum::<f64>() / wsum;
        if !(var > 0.0 && var.is_finite()) {
            return Err(SessionError::runtime(
                498,
                format!("endogenous variable {} has zero variance", endog_vars[m]),
            ));
        }
        y2_cols.push(v);
    }

    // Screen `X1` alone first only to distinguish intra-`X1` collinearity (reported in eq1
    // `e(rules)`) from cross-list `[X2, X1]` collinearity (reported in `twostep`'s RF block).
    let candidates = |exp: &ExpandedDesignMatrix, in_x1: bool| -> Vec<(bool, usize)> {
        let active = (0..exp.spec.n_cols()).filter(|&j| !exp.spec.columns[j].is_omitted);
        active.map(|j| (in_x1, j)).collect()
    };
    let (x1_cand, x2_cand) = (candidates(&x1_exp, true), candidates(&x2_exp, false));
    // What is kept of a list, tested behind an implicit `_cons` in the order of `screen_class`.
    let screen = |mut list: Vec<(bool, usize)>| -> Result<HashSet<(bool, usize)>, SessionError> {
        let design = |in_x1: bool| if in_x1 { &x1_exp } else { &x2_exp };
        list.sort_by_key(|&(in_x1, j)| screen_class(&design(in_x1).spec.columns[j]));
        let columns: Vec<&[f64]> = (list.iter())
            .map(|&(in_x1, j)| design(in_x1).full_columns[j].as_slice())
            .collect();
        if columns.is_empty() {
            return Ok(HashSet::new());
        }
        let screened = crate::estimation::gram::screen_collinear_sequential(
            &columns,
            n,
            Some(&alive_rows),
            Some(&w_all),
            true,
            false,
            1e-12,
            1,
            session.cancel_token(),
        )?;
        Ok(screened.kept_slots.into_iter().map(|at| list[at]).collect())
    };
    let x1_only_kept = screen(x1_cand.clone())?;
    // Both lists together: of two terms in the same place Stata 19.5 keeps the excluded instrument.
    let kept_set = screen([&x2_cand[..], &x1_cand].concat())?;
    let mut kept_x2 = Vec::new();
    for candidate @ (_, j) in x2_cand {
        if kept_set.contains(&candidate) {
            kept_x2.push(j);
        } else {
            let rname = rule_row_name(&x2_exp.spec.columns[j]);
            rules_x2.push((rname, [4.0, 0.0, 0.0, 0.0]));
            x2_exp.spec.mark_collinear_omitted(j);
        }
    }
    let mut kept_x1 = Vec::new();
    for candidate @ (_, j) in x1_cand {
        if kept_set.contains(&candidate) {
            kept_x1.push(j);
        } else {
            let rname = rule_row_name(&x1_exp.spec.columns[j]);
            if x1_only_kept.contains(&candidate) {
                rules_x2.push((rname, [4.0, 0.0, 0.0, 0.0]));
            } else {
                rules_rows.push((rname, [4.0, 0.0, 0.0, 0.0]));
            }
            x1_exp.spec.mark_collinear_omitted(j);
        }
    }
    if kept_x2.len() < p_endog {
        return Err(SessionError::runtime(
            481,
            "equation not identified; must have at least as many instruments not in the regression as there are instrumented variables",
        ));
    }

    // Verify endogenous regressors are not collinear with `[X1_active, _cons]` or each other.
    {
        let mut eq1_refs: Vec<&[f64]> = Vec::with_capacity(kept_x1.len() + p_endog);
        let x1_alive_vecs: Vec<Vec<f64>> = kept_x1
            .iter()
            .map(|&j| {
                alive_rows
                    .iter()
                    .map(|&r| x1_exp.full_columns[j][r])
                    .collect()
            })
            .collect();
        for v in &x1_alive_vecs {
            eq1_refs.push(v.as_slice());
        }
        for v in &y2_cols {
            eq1_refs.push(v.as_slice());
        }
        let endog_screen = crate::estimation::gram::screen_collinear_sequential(
            &eq1_refs,
            n,
            None,
            Some(&w),
            true,
            false,
            1e-12,
            1,
            session.cancel_token(),
        )?;
        if endog_screen.kept_slots.len() < kept_x1.len() + p_endog {
            return Err(SessionError::runtime(
                498,
                "endogenous regressors are collinear with exogenous variables or each other",
            ));
        }
    }

    let (k1_act, k2_act) = (kept_x1.len(), kept_x2.len());
    let q_rf = k1_act + k2_act + 1;
    let k_eq1 = p_endog + k1_act + 1;
    let mut x_rf_raw = vec![0.0; n * q_rf];
    let mut x_eq1_raw = vec![0.0; n * k_eq1];
    for (i, &r) in alive_rows.iter().enumerate() {
        for m in 0..p_endog {
            x_eq1_raw[i * k_eq1 + m] = y2_cols[m][i];
        }
        for (c, &j) in kept_x1.iter().enumerate() {
            let v = x1_exp.full_columns[j][r];
            x_eq1_raw[i * k_eq1 + p_endog + c] = v;
            x_rf_raw[i * q_rf + c] = v;
        }
        for (c, &j) in kept_x2.iter().enumerate() {
            x_rf_raw[i * q_rf + k1_act + c] = x2_exp.full_columns[j][r];
        }
        x_eq1_raw[i * k_eq1 + p_endog + k1_act] = 1.0;
        x_rf_raw[i * q_rf + k1_act + k2_act] = 1.0;
    }

    let mut esample = vec![false; session.dataset().n_obs()];
    let sample_kept = sample.kept_rows();
    for &r in &alive_rows {
        esample[sample_kept[r]] = true;
    }
    let mut depvar_list = vec![dep_var.clone()];
    depvar_list.extend(endog_vars.iter().cloned());
    let depvar_macro = depvar_list.join(" ");
    let endog_macro = endog_vars.join(" ");
    let exogvars_macro = exog_ref_vars.join(" ");
    let covariates_macro = endog_vars
        .iter()
        .cloned()
        .chain(x1_exp.spec.columns.iter().map(|c| c.stripe.1.clone()))
        .collect::<Vec<_>>()
        .join(" ");
    let insts_macro = x1_exp
        .spec
        .columns
        .iter()
        .chain(x2_exp.spec.columns.iter())
        .map(|c| c.stripe.1.clone())
        .collect::<Vec<_>>()
        .join(" ");
    let rules_mat = if opts.method == IvprobitMethod::TwoStep {
        let mut stacked = if rules_rows.is_empty() {
            vec![("r1".to_string(), [0.0; 4])]
        } else {
            rules_rows.clone()
        };
        let mut block2: Vec<(String, [f64; 4])> = rules_rows
            .iter()
            .filter(|(name, v)| {
                (v[0] - 1.0).abs() <= 1e-12
                    && x1_exp.spec.columns.iter().any(|c| {
                        rule_row_name(c) == *name
                            && !c.components.is_empty()
                            && c.components
                                .iter()
                                .all(|x| matches!(x, FittedComponent::FactorLevel { .. }))
                    })
            })
            .map(|(name, _)| (name.clone(), [7.0, 0.0, 0.0, 0.0]))
            .collect();
        block2.extend(rules_x2);
        if block2.is_empty() {
            stacked.push(("r1".to_string(), [0.0; 4]));
        } else {
            stacked.extend(block2);
        }
        build_rules_matrix(&stacked)
    } else {
        build_rules_matrix(&rules_rows)
    };

    let build_eq1_spec = |eq_label: &str| -> FittedDesignSpec {
        let mut cols = Vec::with_capacity(p_endog + x1_exp.spec.n_cols() + 1);
        for ev in &endog_vars {
            cols.push(continuous_column_spec(eq_label, ev, ev));
        }
        for c in &x1_exp.spec.columns {
            let mut cc = c.clone();
            cc.stripe.0 = eq_label.to_string();
            cols.push(cc);
        }
        cols.push(aux_column_spec(eq_label, "_cons"));
        FittedDesignSpec {
            equation: eq_label.to_string(),
            columns: cols,
            factor_levels: x1_exp.spec.factor_levels.clone(),
            include_constant: true,
            aliases: None,
            alias_snapshot: None,
        }
    };

    if opts.method == IvprobitMethod::TwoStep {
        // Newey (1987) two-step minimum chi-squared / Amemiya GLS.
        let (mut pi_cols, mut v_hat_cols, mut xtwx_inv) = (Vec::new(), Vec::new(), Vec::new());
        for (m, y2_col) in y2_cols.iter().enumerate().take(p_endog) {
            let (pi_m, v_m, inv_m) = standardized_wols(&x_rf_raw, q_rf, y2_col, &w, threads)?;
            pi_cols.push(pi_m);
            v_hat_cols.push(v_m);
            if m == 0 {
                xtwx_inv = inv_m;
            }
        }
        let k_rv = k_eq1 + p_endog;
        let mut z_rv = vec![0.0; n * k_rv];
        for i in 0..n {
            z_rv[i * k_rv..i * k_rv + k_eq1]
                .copy_from_slice(&x_eq1_raw[i * k_eq1..(i + 1) * k_eq1]);
            for m in 0..p_endog {
                z_rv[i * k_rv + k_eq1 + m] = v_hat_cols[m][i];
            }
        }
        let (b_rv, v_rv) =
            fit_binary_probit_std(&y_bin, &z_rv, k_rv, p_endog + k1_act, &w, threads)?;
        let beta_rv = &b_rv[..p_endog];
        let lam_rv = &b_rv[k_eq1..k_rv];
        let mut v_lam = vec![0.0; p_endog * p_endog];
        for a in 0..p_endog {
            for b in 0..p_endog {
                v_lam[a * p_endog + b] = v_rv[(k_eq1 + a) * k_rv + (k_eq1 + b)];
            }
        }
        let (v_lam_inv, df_exog) = sym_ginv(&v_lam, p_endog);
        let chi2_exog = lam_rv
            .iter()
            .zip(mat_vec(&v_lam_inv, lam_rv, p_endog))
            .map(|(a, b)| a * b)
            .sum::<f64>()
            .max(0.0);
        let p_exog = if df_exog > 0 {
            chi2_tail(df_exog as f64, chi2_exog)
        } else {
            f64::NAN
        };

        let k_rf_tot = q_rf + p_endog;
        let mut z_rf = vec![0.0; n * k_rf_tot];
        for i in 0..n {
            z_rf[i * k_rf_tot..i * k_rf_tot + q_rf]
                .copy_from_slice(&x_rf_raw[i * q_rf..(i + 1) * q_rf]);
            for m in 0..p_endog {
                z_rf[i * k_rf_tot + q_rf + m] = v_hat_cols[m][i];
            }
        }
        let (b_rf, v_rf) =
            fit_binary_probit_std(&y_bin, &z_rf, k_rf_tot, k1_act + k2_act, &w, threads)?;
        let (alpha, lam_rf) = (&b_rf[..q_rf], &b_rf[q_rf..k_rf_tot]);
        let mut j_inv = vec![0.0; q_rf * q_rf];
        for a in 0..q_rf {
            for b in 0..q_rf {
                j_inv[a * q_rf + b] = v_rf[a * k_rf_tot + b];
            }
        }
        let c_vec: Vec<f64> = (0..p_endog).map(|m| lam_rf[m] - beta_rv[m]).collect();
        let rss_eta: f64 = (0..n)
            .map(|i| {
                let ei: f64 = (0..p_endog).map(|m| v_hat_cols[m][i] * c_vec[m]).sum();
                w[i] * ei * ei
            })
            .sum();
        let s2 = rss_eta / (n_eff - q_rf as f64).max(1.0);
        let mut omega: Vec<f64> = j_inv
            .iter()
            .zip(&xtwx_inv)
            .map(|(a, b)| a + s2 * b)
            .collect();
        symmetrize(&mut omega, q_rf);
        let omega_inv = invert_sym(&omega, q_rf)
            .ok_or_else(|| SessionError::runtime(498, "two-step weight matrix is singular"))?;

        let mut d_mat = vec![0.0; q_rf * k_eq1];
        for a in 0..q_rf {
            for m in 0..p_endog {
                d_mat[a * k_eq1 + m] = pi_cols[m][a];
            }
        }
        for c in 0..k1_act {
            d_mat[c * k_eq1 + p_endog + c] = 1.0;
        }
        d_mat[(k1_act + k2_act) * k_eq1 + p_endog + k1_act] = 1.0;
        let mut dt = vec![0.0; k_eq1 * q_rf];
        for r in 0..q_rf {
            for c in 0..k_eq1 {
                dt[c * q_rf + r] = d_mat[r * k_eq1 + c];
            }
        }
        let dt_oinv = matmul(&dt, &omega_inv, k_eq1, q_rf, q_rf);
        let mut gram = matmul(&dt_oinv, &d_mat, k_eq1, q_rf, k_eq1);
        symmetrize(&mut gram, k_eq1);
        let (v_act, rank_act) = match invert_sym(&gram, k_eq1) {
            Some(inv) => (inv, k_eq1),
            None => sym_ginv(&gram, k_eq1),
        };
        let dt_oinv_alpha = matmul(&dt_oinv, alpha, k_eq1, q_rf, 1);
        let b_act = mat_vec(&v_act, &dt_oinv_alpha, k_eq1);

        let design = build_eq1_spec("");
        let k_total = design.n_cols();
        let mut act_cols: Vec<usize> = (0..p_endog).collect();
        act_cols.extend(kept_x1.iter().map(|&j| p_endog + j));
        act_cols.push(p_endog + x1_exp.spec.n_cols());
        let (b_full, v_full) = embed(&b_act, &v_act, &act_cols, k_total);
        let stripes: Vec<(String, String)> =
            design.columns.iter().map(|c| c.stripe.clone()).collect();

        let (chi2, df_m) = wald(&b_full, &v_full, k_total, &act_cols[..p_endog + k1_act]);
        let p_val = if df_m > 0 {
            chi2_tail(df_m as f64, chi2)
        } else {
            f64::NAN
        };

        let mut scalars = BTreeMap::new();
        for (k, v) in [
            ("N", n_eff),
            ("N_cdf", 0.0),
            ("N_cds", 0.0),
            ("chi2", chi2),
            ("df_m", df_m as f64),
            ("p", p_val),
            ("chi2_exog", chi2_exog),
            ("df_exog", df_exog as f64),
            ("p_exog", p_exog),
            ("rank", rank_act as f64),
        ] {
            put(&mut scalars, k, v);
        }
        let depvar_macro = if dep_var.contains('.') {
            // Black-box: the weights take a name in front of the outcome's.
            let earlier = 3 + usize::from(syn.weight.is_some());
            let name = temporary_outcome_name(session, earlier);
            format!("{name} {endog_macro}")
        } else {
            depvar_macro
        };
        let mut macros = BTreeMap::new();
        put_macros(
            &mut macros,
            &[
                ("cmd", "ivprobit"),
                ("cmdline", &format!("ivprobit {}", rest.trim())),
                ("depvar", &depvar_macro),
                ("endog", &endog_macro),
                ("instd", &endog_macro),
                ("exog", &insts_macro),
                ("insts", &insts_macro),
                ("covariates", &covariates_macro),
                ("method", "twostep"),
                ("vce", "twostep"),
                ("chi2type", "Wald"),
                ("predict", "ivprobit_p"),
                ("estat_cmd", "ivprobit_estat"),
                ("marginsprop", "nochainrule"),
                ("marginsok", "asf fixedasf Pr XB default STRuctural"),
                ("properties", "b V"),
            ],
        );
        if !exogvars_macro.is_empty() {
            macros.insert("exogvars".to_string(), exogvars_macro);
        }
        put_weight_macros(&mut macros, syn.weight.as_ref());
        let mut extra_matrices = BTreeMap::new();
        extra_matrices.insert("rules".to_string(), rules_mat);

        return EstimationResult {
            cmd: "ivprobit".to_string(),
            title: "Two-step probit with endogenous regressors".to_string(),
            depvar: dep_var,
            stripes,
            b: b_full,
            v: v_full,
            scalars,
            macros,
            extra_matrices,
            esample,
            design,
            prediction_link: PredictionLink::Linear,
            absorbed_fe: Vec::new(),
            absorbed_constant_shift: 0.0,
            use_t_dist: false,
            areg_sample_signature: None,
            ml_model: None,
            anova_state: None,
        }
        .publish_owned_with_display(session, opts.level, DisplayOptions::default());
    }

    // -----------------------------------------------------------------------------------------
    // Full-Information Maximum Likelihood (`method = ml`) in affine-standardized coordinates
    // -----------------------------------------------------------------------------------------
    let n_x_nc = k1_act + k2_act;
    let (x_mu, x_sd) = means_and_scales(&x_rf_raw, q_rf, &w, wsum);
    let (mut y2_mu, mut y2_sd) = (vec![0.0; p_endog], vec![1.0; p_endog]);
    for m in 0..p_endog {
        let mu = (0..n).map(|i| w[i] * y2_cols[m][i]).sum::<f64>() / wsum;
        let var = (0..n)
            .map(|i| w[i] * (y2_cols[m][i] - mu).powi(2))
            .sum::<f64>()
            / wsum;
        y2_mu[m] = mu;
        y2_sd[m] = var.sqrt();
    }
    let (mut y2_std, mut x_eq1_std, mut x_rf_std) = (
        vec![0.0; n * p_endog],
        vec![0.0; n * k_eq1],
        vec![0.0; n * q_rf],
    );
    for i in 0..n {
        for m in 0..p_endog {
            let ys = (y2_cols[m][i] - y2_mu[m]) / y2_sd[m];
            y2_std[i * p_endog + m] = ys;
            x_eq1_std[i * k_eq1 + m] = ys;
        }
        for c in 0..k1_act {
            let xs = (x_rf_raw[i * q_rf + c] - x_mu[c]) / x_sd[c];
            x_eq1_std[i * k_eq1 + p_endog + c] = xs;
            x_rf_std[i * q_rf + c] = xs;
        }
        for c in 0..k2_act {
            let j = k1_act + c;
            x_rf_std[i * q_rf + j] = (x_rf_raw[i * q_rf + j] - x_mu[j]) / x_sd[j];
        }
        x_eq1_std[i * k_eq1 + p_endog + k1_act] = 1.0;
        x_rf_std[i * q_rf + n_x_nc] = 1.0;
    }

    let n_ath = p_endog * (p_endog + 1) / 2;
    let dim = k_eq1 + p_endog * q_rf + n_ath + p_endog;
    let pairs = athrho_pairs(p_endog);
    let (mut pi_std_init, mut v_std_init) =
        (Vec::with_capacity(p_endog), Vec::with_capacity(p_endog));
    for m in 0..p_endog {
        let ym: Vec<f64> = (0..n).map(|i| y2_std[i * p_endog + m]).collect();
        let (pi_m, v_m, _) = standardized_wols(&x_rf_std, q_rf, &ym, &w, threads)?;
        pi_std_init.push(pi_m);
        v_std_init.push(v_m);
    }
    let mut s22_init = vec![0.0; p_endog * p_endog];
    for a in 0..p_endog {
        for b in a..p_endog {
            let cov = (0..n)
                .map(|i| w[i] * v_std_init[a][i] * v_std_init[b][i])
                .sum::<f64>()
                / wsum;
            s22_init[a * p_endog + b] = cov;
            s22_init[b * p_endog + a] = cov;
        }
    }
    let Some(l22_init) = cholesky(&s22_init, p_endog) else {
        return Err(SessionError::runtime(
            430,
            "could not calculate numerical derivatives -- flat or discontinuous region encountered",
        ));
    };
    if (0..p_endog).any(|a| l22_init[a * p_endog + a] <= 1e-8) {
        return Err(SessionError::runtime(
            430,
            "could not calculate numerical derivatives -- flat or discontinuous region encountered",
        ));
    }

    let ath_base = k_eq1 + p_endog * q_rf;
    let ls_base = ath_base + n_ath;
    let mut b0 = vec![0.0; dim];
    let sig_init: Vec<f64> = (0..p_endog)
        .map(|m| s22_init[m * p_endog + m].sqrt())
        .collect();
    for m in 0..p_endog {
        b0[k_eq1 + m * q_rf..k_eq1 + (m + 1) * q_rf].copy_from_slice(&pi_std_init[m]);
        b0[ls_base + m] = sig_init[m].ln();
    }
    for (idx, &(ri, rj)) in pairs.iter().enumerate() {
        if rj > 0 {
            let r_ab = (s22_init[(ri - 1) * p_endog + (rj - 1)]
                / (sig_init[ri - 1] * sig_init[rj - 1]))
                .clamp(-0.92, 0.92);
            b0[ath_base + idx] = r_ab.atanh();
        }
    }

    // Rivers-Vuong warm start for eq1 and `/athrho*_1`.
    let k_rv = k_eq1 + p_endog;
    let mut z_rv = vec![0.0; n * k_rv];
    for i in 0..n {
        z_rv[i * k_rv..i * k_rv + k_eq1].copy_from_slice(&x_eq1_std[i * k_eq1..(i + 1) * k_eq1]);
        for m in 0..p_endog {
            z_rv[i * k_rv + k_eq1 + m] = v_std_init[m][i];
        }
    }
    if let Ok((b_rv, _)) = fit_binary_probit_std(&y_bin, &z_rv, k_rv, p_endog + k1_act, &w, threads)
    {
        let lam_rv = &b_rv[k_eq1..k_rv];
        let s22_lam = mat_vec(&s22_init, lam_rv, p_endog);
        let quad_lam: f64 = lam_rv.iter().zip(&s22_lam).map(|(a, b)| a * b).sum();
        let sc_init = (1.0 / (1.0 + quad_lam.max(0.0))).sqrt().clamp(0.15, 1.0);
        for j in 0..k_eq1 {
            b0[j] = sc_init * b_rv[j];
        }
        let mut scale_c = 1.0;
        for _ in 0..12 {
            for m in 0..p_endog {
                b0[ath_base + m] = (scale_c * sc_init * s22_lam[m] / sig_init[m])
                    .clamp(-0.92, 0.92)
                    .atanh();
            }
            if decode_error_cov(p_endog, &b0[ath_base..ls_base], &b0[ls_base..])
                .is_some_and(|c| c.sc > 0.1)
            {
                break;
            }
            scale_c *= 0.5;
        }
    }
    if decode_error_cov(p_endog, &b0[ath_base..ls_base], &b0[ls_base..]).is_none() {
        b0[ath_base..ls_base].fill(0.0);
    }

    let prob = IvprobitMlProblem {
        n,
        p: p_endog,
        k_eq1,
        q_rf,
        n_ath,
        dim,
        y_bin,
        y2: y2_std,
        x_eq1: x_eq1_std,
        x_rf: x_rf_std,
        w: w.clone(),
        pairs,
        threads,
    };
    let cancel = session.cancel_token().clone();
    let fit = if opts.max_iter == 0 {
        let derivs = prob.derivs(&b0);
        MlFit {
            b: b0,
            derivs,
            converged: false,
            iterations: 0,
        }
    } else if dim > 40 {
        maximize_bfgs_then_newton(&prob, |x| prob.ll_and_grad(x), b0, opts.max_iter, &cancel)?
    } else {
        maximize_damped(&prob, b0, opts.max_iter, &cancel)?
    };

    let clusters = match &vce {
        VceSpec::Cluster(_) => {
            let (_, cm) = cluster_var.as_ref().expect("cluster var");
            Some(cluster_groups(session, cm, &sample, &alive_rows)?)
        }
        _ => None,
    };
    let boundary = vec![false; dim];
    let (v_oim_std, rank_oim) = invert_oim_psd(&fit.derivs.neg_h, dim, &boundary, dim);
    let (v_std, rank_act, v_mb_std) = match &vce {
        VceSpec::Oim => (v_oim_std, rank_oim, None),
        VceSpec::Opg => {
            let scores = prob.scores(&fit.b);
            let mut meat = vec![0.0; dim * dim];
            let linear_w = w_kind == Some(WeightKind::Frequency);
            for i in 0..n {
                let ci = if linear_w { w[i] } else { w[i] * w[i] };
                let s = &scores[i * dim..(i + 1) * dim];
                for a in 0..dim {
                    let f = ci * s[a];
                    for c in a..dim {
                        meat[a * dim + c] += f * s[c];
                    }
                }
            }
            mirror_upper_to_lower(&mut meat, dim);
            let (v_opg, rk) = invert_opg_psd(&meat, dim, &boundary, n, dim);
            (v_opg, rk, None)
        }
        VceSpec::Robust => {
            let scores = prob.scores(&fit.b);
            let v_rob = sandwich(&v_oim_std, dim, &scores, &w, w_kind, None, n_eff);
            let rk = scale_invariant_rank_row_major(&v_rob, dim);
            (v_rob, rk, Some(v_oim_std))
        }
        VceSpec::Cluster(_) => {
            let scores = prob.scores(&fit.b);
            let cl_ref = clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g));
            let v_cl = sandwich(&v_oim_std, dim, &scores, &w, w_kind, cl_ref, n_eff);
            let rk = scale_invariant_rank_row_major(&v_cl, dim);
            (v_cl, rk, Some(v_oim_std))
        }
        _ => unreachable!(),
    };

    // Unscale `(b, V, ll)` from standardized coordinates back to original units.
    let (mut jt, mut shift) = (vec![0.0; dim * dim], vec![0.0; dim]);
    let eq1_cons = p_endog + k1_act;
    for m in 0..p_endog {
        jt[m * dim + m] = 1.0 / y2_sd[m];
        jt[eq1_cons * dim + m] = -y2_mu[m] / y2_sd[m];
    }
    for c in 0..k1_act {
        jt[(p_endog + c) * dim + (p_endog + c)] = 1.0 / x_sd[c];
        jt[eq1_cons * dim + (p_endog + c)] = -x_mu[c] / x_sd[c];
    }
    jt[eq1_cons * dim + eq1_cons] = 1.0;
    for m in 0..p_endog {
        let base = k_eq1 + m * q_rf;
        let cons = base + n_x_nc;
        for j in 0..n_x_nc {
            jt[(base + j) * dim + (base + j)] = y2_sd[m] / x_sd[j];
            jt[cons * dim + (base + j)] = -y2_sd[m] * x_mu[j] / x_sd[j];
        }
        jt[cons * dim + cons] = y2_sd[m];
        shift[cons] = y2_mu[m];
    }
    for idx in 0..n_ath {
        jt[(ath_base + idx) * dim + (ath_base + idx)] = 1.0;
    }
    for m in 0..p_endog {
        jt[(ls_base + m) * dim + (ls_base + m)] = 1.0;
        shift[ls_base + m] = y2_sd[m].ln();
    }
    let b_act: Vec<f64> = mat_vec(&jt, &fit.b, dim)
        .into_iter()
        .zip(&shift)
        .map(|(a, s)| a + s)
        .collect();
    let v_act = unscale_sym(&jt, &v_std, dim);
    let v_mb_act = v_mb_std.as_deref().map(|vs| unscale_sym(&jt, vs, dim));
    let ll_orig = fit.derivs.ll - wsum * y2_sd.iter().map(|s| s.ln()).sum::<f64>();

    // Assemble combined multi-equation `FittedDesignSpec`.
    let eq1_spec = build_eq1_spec(&dep_var);
    let k_eq1_full = eq1_spec.n_cols();
    let mut all_cols = eq1_spec.columns;
    let mut factor_levels = x1_exp.spec.factor_levels.clone();
    for (k, v) in &x2_exp.spec.factor_levels {
        factor_levels.entry(k.clone()).or_insert_with(|| v.clone());
    }
    let q_rf_full = x1_exp.spec.n_cols() + x2_exp.spec.n_cols() + 1;
    for ev in &endog_vars {
        let eq_name = rf_eq_name(ev);
        for c in x1_exp.spec.columns.iter().chain(&x2_exp.spec.columns) {
            let mut cc = c.clone();
            cc.stripe.0 = eq_name.clone();
            all_cols.push(cc);
        }
        all_cols.push(aux_column_spec(&eq_name, "_cons"));
    }
    for &(ri, rj) in &prob.pairs {
        all_cols.push(aux_column_spec(
            "/",
            &format!("athrho{}_{}", ri + 1, rj + 1),
        ));
    }
    for m in 0..p_endog {
        all_cols.push(aux_column_spec("/", &format!("lnsigma{}", m + 2)));
    }
    let k_total = all_cols.len();
    let design = FittedDesignSpec {
        equation: dep_var.clone(),
        columns: all_cols,
        factor_levels,
        include_constant: true,
        aliases: None,
        alias_snapshot: None,
    };

    let mut act_cols = Vec::with_capacity(dim);
    act_cols.extend(0..p_endog);
    act_cols.extend(kept_x1.iter().map(|&j| p_endog + j));
    act_cols.push(p_endog + x1_exp.spec.n_cols());
    for m in 0..p_endog {
        let base = k_eq1_full + m * q_rf_full;
        act_cols.extend(kept_x1.iter().map(|&j| base + j));
        act_cols.extend(kept_x2.iter().map(|&j| base + x1_exp.spec.n_cols() + j));
        act_cols.push(base + x1_exp.spec.n_cols() + x2_exp.spec.n_cols());
    }
    let aux_full_base = k_eq1_full + p_endog * q_rf_full;
    act_cols.extend(aux_full_base..aux_full_base + n_ath + p_endog);
    let (b_full, v_full) = embed(&b_act, &v_act, &act_cols, k_total);
    let stripes: Vec<(String, String)> = design.columns.iter().map(|c| c.stripe.clone()).collect();

    let (chi2, df_m) = wald(&b_full, &v_full, k_total, &act_cols[..p_endog + k1_act]);
    let p_val = if df_m > 0 {
        chi2_tail(df_m as f64, chi2)
    } else {
        f64::NAN
    };
    let exog_idx: Vec<usize> = (0..p_endog).map(|m| aux_full_base + m).collect();
    let (chi2_exog, df_exog_w) = wald(&b_full, &v_full, k_total, &exog_idx);
    let p_exog = if df_exog_w > 0 {
        chi2_tail(df_exog_w as f64, chi2_exog)
    } else {
        f64::NAN
    };

    let mut scalars = BTreeMap::new();
    for (k, v) in [
        ("N", n_eff),
        ("N_cdf", 0.0),
        ("N_cds", 0.0),
        ("k", k_total as f64),
        ("k_eq", (1 + p_endog + n_ath + p_endog) as f64),
        ("k_eq_model", 1.0),
        ("k_dv", (1 + p_endog) as f64),
        ("k_autoCns", 0.0),
        ("noconstant", 0.0),
        ("consonly", 0.0),
        ("ll", ll_orig),
        ("chi2", chi2),
        ("df_m", df_m as f64),
        ("p", p_val),
        ("chi2_exog", chi2_exog),
        ("p_exog", p_exog),
        ("endog_ct", p_endog as f64),
        ("rank", rank_act as f64),
        ("ic", fit.iterations as f64),
        ("converged", if fit.converged { 1.0 } else { 0.0 }),
        ("rc", 0.0),
    ] {
        put(&mut scalars, k, v);
    }
    if let Some((_, g)) = clusters {
        put(&mut scalars, "N_clust", g as f64);
    }

    let is_pseudo = matches!(vce, VceSpec::Robust | VceSpec::Cluster(_))
        || w_kind == Some(WeightKind::Probability);
    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "ivprobit"),
            ("cmdline", &format!("ivprobit {}", rest.trim())),
            ("depvar", &depvar_macro),
            ("endog", &endog_macro),
            ("instd", &endog_macro),
            ("exog", &insts_macro),
            ("insts", &insts_macro),
            ("covariates", &covariates_macro),
            ("method", "ml"),
            ("vce", vce.stata_name()),
            ("chi2type", "Wald"),
            (
                "crittype",
                if is_pseudo {
                    "log pseudolikelihood"
                } else {
                    "log likelihood"
                },
            ),
            ("title", "Probit model with endogenous regressors"),
            ("predict", "ivprobit_p"),
            ("estat_cmd", "ivprobit_estat"),
            ("marginsprop", "nochainrule"),
            ("marginsok", "asf fixedasf Pr XB default STRuctural"),
            ("opt", "moptimize"),
            ("ml_method", "lf1"),
            ("technique", "nr"),
            ("which", "max"),
            ("properties", "b V"),
        ],
    );
    if !exogvars_macro.is_empty() {
        macros.insert("exogvars".to_string(), exogvars_macro);
    }
    match &vce {
        VceSpec::Robust => {
            macros.insert("vcetype".to_string(), "Robust".to_string());
        }
        VceSpec::Cluster(cv) => {
            macros.insert("vcetype".to_string(), "Robust".to_string());
            macros.insert("clustvar".to_string(), cv.clone());
        }
        VceSpec::Opg => {
            macros.insert("vcetype".to_string(), "OPG".to_string());
        }
        _ => {}
    }
    put_weight_macros(&mut macros, syn.weight.as_ref());

    let mut extra_matrices = BTreeMap::new();
    extra_matrices.insert("rules".to_string(), rules_mat);
    if let Some(sig_mat) =
        build_sigma_matrix(&depvar_list, &b_act[ath_base..ls_base], &b_act[ls_base..])
    {
        extra_matrices.insert("Sigma".to_string(), sig_mat);
    }
    if let Some(v_mb) = v_mb_act {
        let (_, v_mb_full) = embed(&b_act, &v_mb, &act_cols, k_total);
        extra_matrices.insert(
            "V_modelbased".to_string(),
            StataMatrix::new(
                k_total,
                k_total,
                stripes.clone(),
                stripes.clone(),
                v_mb_full.into_iter().map(MatrixCell::Finite).collect(),
            ),
        );
    }

    EstimationResult {
        cmd: "ivprobit".to_string(),
        title: "Probit model with endogenous regressors".to_string(),
        depvar: dep_var,
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices,
        esample,
        design,
        prediction_link: PredictionLink::Linear,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    }
    .publish_owned_with_display(session, opts.level, DisplayOptions::default())
}

// ---------------------------------------------------------------------------------------------
// Postestimation `predict` after `ivprobit`
// ---------------------------------------------------------------------------------------------

type IvprobitMlLayout<'a> = (Vec<String>, Vec<String>, usize, &'a [f64], &'a [f64]);

fn parse_ivprobit_ml_layout(est: &EstimationResult) -> Result<IvprobitMlLayout<'_>, SessionError> {
    let endog_str = est
        .macros
        .get("endog")
        .or_else(|| est.macros.get("instd"))
        .map(String::as_str)
        .unwrap_or("");
    let endog_vars: Vec<String> = endog_str.split_whitespace().map(str::to_string).collect();
    let p = endog_vars.len();
    let n_ath = p * (p + 1) / 2;
    let n_aux = n_ath + p;
    if p == 0 || est.b.len() < n_aux {
        return Err(SessionError::runtime(
            459,
            "ivprobit estimation results are incomplete",
        ));
    }
    let aux_start = est.b.len() - n_aux;
    let eq_names = endog_vars.iter().map(|s| rf_eq_name(s)).collect();
    Ok((
        endog_vars,
        eq_names,
        p,
        &est.b[aux_start..aux_start + n_ath],
        &est.b[aux_start + n_ath..],
    ))
}

fn materialize_design_ts_vars(
    session: &mut StataSession,
    spec: &FittedDesignSpec,
) -> Result<(), SessionError> {
    let mut vars: Vec<String> = Vec::new();
    for col in &spec.columns {
        for comp in &col.components {
            match comp {
                FittedComponent::Continuous { var, .. }
                | FittedComponent::FactorLevel { var, .. } => {
                    if !vars.contains(var) {
                        vars.push(var.clone());
                    }
                }
                FittedComponent::Constant => {}
            }
        }
    }
    materialize_ts_columns(session, &vars)
}

fn eval_eq_xb_asif(
    sub: &FittedDesignSpec,
    idx: &[usize],
    b: &[f64],
    ds: &crate::dataset::StataDataset,
    row: usize,
) -> Option<f64> {
    let mut acc = 0.0;
    for (col, &bi) in sub.columns.iter().zip(idx) {
        if col.is_omitted {
            continue;
        }
        acc += b[bi] * eval_single_col_value(ds, col, row)?;
    }
    Some(acc)
}

fn check_separation_rule_row(
    session: &StataSession,
    eq1_sub: &FittedDesignSpec,
    rules_mat: Option<&StataMatrix>,
    row: usize,
) -> Option<f64> {
    let rm = rules_mat?;
    if rm.rows == 0 || rm.cols < 4 {
        return None;
    }
    let ds = session.dataset();
    let mut matched: Option<f64> = None;
    for r in 0..rm.rows {
        let (MatrixCell::Finite(code), MatrixCell::Finite(kept_val), MatrixCell::Finite(pred_out)) = (
            rm.values.get(r * rm.cols)?,
            rm.values.get(r * rm.cols + 1)?,
            rm.values.get(r * rm.cols + 2)?,
        ) else {
            continue;
        };
        let code_i = *code as i64;
        if !(1..=3).contains(&code_i) || (*code - (code_i as f64)).abs() > 1e-12 {
            continue;
        }
        let rname = &rm.row_stripes[r].1;
        let Some(c) = eq1_sub.columns.iter().find(|c| rule_row_name(c) == *rname) else {
            continue;
        };
        // Stata's `ivprobit` predict reads pure-base rule columns (`c.is_base`) as 0,
        // while partial-base interaction cells (`!c.is_base`, e.g. `0b.treat#1.post`)
        // and non-base regressors evaluate normally. Comparisons use stored double precision
        // against the float-rounded `e(rules)` threshold, and when multiple rules fire on one
        // observation the last firing rule in `e(rules)` takes precedence.
        let Some(val) = (if c.is_base {
            Some(0.0)
        } else {
            eval_single_col_value(ds, c, row)
        }) else {
            continue;
        };
        let kf = *kept_val;
        match code_i {
            1 => {
                if val != kf {
                    matched = Some(*pred_out);
                }
            }
            2 => {
                if val < kf {
                    matched = Some(0.0);
                } else if val > kf {
                    matched = Some(1.0);
                }
            }
            3 => {
                if val < kf {
                    matched = Some(1.0);
                } else if val > kf {
                    matched = Some(0.0);
                }
            }
            _ => {}
        }
    }
    matched
}

/// Returns `true` if any row in `rows` triggers an `ivprobit` separation rule (`e(rules)` code
/// 1, 2, or 3), causing `predict, pr` / `pr fixedasf` / `pr structural` to yield missing values.
pub(crate) fn any_row_ruled_out(
    session: &StataSession,
    est: &EstimationResult,
    rows: &[usize],
) -> bool {
    let Some(rm) = est.extra_matrices.get("rules") else {
        return false;
    };
    if rm.rows == 0 || rm.cols < 4 {
        return false;
    }
    let has_sep_rule = (0..rm.rows).any(|r| {
        matches!(
            rm.values.get(r * rm.cols),
            Some(MatrixCell::Finite(c))
                if (1..=3).contains(&(*c as i64)) && (*c - (*c as i64 as f64)).abs() <= 1e-12
        )
    });
    if !has_sep_rule {
        return false;
    }
    let (eq1_sub, _) = equation_subdesign(&est.design, &est.depvar);
    rows.iter()
        .any(|&row| check_separation_rule_row(session, &eq1_sub, Some(rm), row).is_some())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IvprobitRulesMode {
    MissingOnRule,
    UseRules,
    IgnoreRules,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IvprobitPredStat {
    DefaultXb,
    Xb,
    Stdp,
    PrAsf(IvprobitRulesMode),
    PrFixedAsf(IvprobitRulesMode),
    PrStructural(IvprobitRulesMode),
    Scores,
}

#[allow(clippy::too_many_lines)]
pub(crate) fn predict_ivprobit(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let is_twostep = est.macros.get("method").map(String::as_str) == Some("twostep");

    let (
        mut saw_xb,
        mut saw_stdp,
        mut saw_pr,
        mut saw_asf,
        mut saw_fixedasf,
        mut saw_structural,
        mut saw_asif,
        mut saw_rules,
        mut saw_scores,
    ) = (
        false, false, false, false, false, false, false, false, false,
    );
    let mut eq_arg: Option<String> = None;

    for opt in split_option_tokens(opts_raw) {
        let lower = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref();
        if lower == "xb" && arg.is_none() {
            saw_xb = true;
        } else if lower == "stdp" && arg.is_none() {
            saw_stdp = true;
        } else if (lower == "pr" || lower == "p") && arg.is_none() {
            saw_pr = true;
        } else if lower == "asf" && arg.is_none() {
            saw_asf = true;
        } else if lower == "fixedasf" && arg.is_none() {
            saw_fixedasf = true;
        } else if abbrev(&lower, "structural", 3) && arg.is_none() {
            saw_structural = true;
        } else if lower == "asif" && arg.is_none() {
            saw_asif = true;
        } else if lower == "rules" && arg.is_none() {
            saw_rules = true;
        } else if abbrev(&lower, "scores", 2) && arg.is_none() {
            saw_scores = true;
        } else if abbrev(&lower, "equation", 2) && arg.is_some() {
            eq_arg = Some(arg.unwrap_or("").trim().to_string());
        } else if abbrev(&lower, "nooffset", 5) && arg.is_none() {
            // Accepted no-op.
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    if is_twostep {
        if saw_scores {
            return Err(SessionError::runtime(
                322,
                "scores not allowed after ivprobit, twostep",
            ));
        }
        if saw_pr || saw_asf || saw_fixedasf || saw_structural || saw_asif || saw_rules {
            return Err(SessionError::runtime(
                198,
                "option pr not allowed after ivprobit, twostep",
            ));
        }
    }
    if (saw_asf || saw_fixedasf || saw_structural || saw_asif || saw_rules) && !saw_pr {
        return Err(SessionError::runtime(
            198,
            "asf/fixedasf/structural/asif/rules require pr",
        ));
    }
    if saw_asif && saw_rules {
        return Err(SessionError::runtime(
            198,
            "options asif and rules may not be combined",
        ));
    }
    if saw_structural && saw_rules {
        return Err(SessionError::runtime(
            198,
            "options structural and rules may not be combined",
        ));
    }
    if eq_arg.is_some() && (saw_pr || saw_scores) {
        return Err(SessionError::runtime(
            198,
            "option equation() not allowed with pr or scores",
        ));
    }
    if usize::from(saw_asf) + usize::from(saw_fixedasf) + usize::from(saw_structural) > 1 {
        return Err(SessionError::runtime(
            198,
            "options asf, fixedasf, and structural may not be combined",
        ));
    }
    if usize::from(saw_xb) + usize::from(saw_stdp) + usize::from(saw_pr) + usize::from(saw_scores)
        > 1
    {
        return Err(SessionError::runtime(
            198,
            "only one statistic may be specified",
        ));
    }

    let rules_mode = if saw_asif {
        IvprobitRulesMode::IgnoreRules
    } else if saw_rules {
        IvprobitRulesMode::UseRules
    } else {
        IvprobitRulesMode::MissingOnRule
    };
    let stat = if saw_scores {
        IvprobitPredStat::Scores
    } else if saw_stdp {
        IvprobitPredStat::Stdp
    } else if saw_xb {
        IvprobitPredStat::Xb
    } else if saw_pr {
        if saw_fixedasf {
            IvprobitPredStat::PrFixedAsf(rules_mode)
        } else if saw_structural {
            IvprobitPredStat::PrStructural(rules_mode)
        } else {
            IvprobitPredStat::PrAsf(rules_mode)
        }
    } else {
        IvprobitPredStat::DefaultXb
    };

    let n_obs = session.dataset().n_obs();
    materialize_design_ts_vars(session, &est.design)?;

    if stat == IvprobitPredStat::Scores {
        let (endog_vars, eq_names, p_endog, athrho, lnsig) = parse_ivprobit_ml_layout(est)?;
        let n_ath = p_endog * (p_endog + 1) / 2;
        let k_eq = 1 + p_endog + n_ath + p_endog;
        let targets = parse_predict_targets(session, &head, k_eq, StataStorageType::Float)?;
        if targets.vars.len() != k_eq {
            return Err(SessionError::runtime(
                102,
                format!("scores requires {k_eq} variables"),
            ));
        }
        let cov = decode_error_cov(p_endog, athrho, lnsig)
            .ok_or_else(|| SessionError::runtime(459, "invalid ivprobit covariance"))?;
        let pairs = athrho_pairs(p_endog);
        let m1 = p_endog + 1;
        materialize_ts_columns(session, std::slice::from_ref(&est.depvar))?;
        materialize_ts_columns(session, &endog_vars)?;

        let mut out_cols: Vec<Vec<Option<f64>>> = vec![vec![None; n_obs]; k_eq];
        let inv_sc = 1.0 / cov.sc;
        let rows = EquationRows::new(est, session.dataset());
        for row in 0..n_obs {
            if !mask[row] {
                continue;
            }
            let Some(StataNum::Finite(y1v)) = session
                .dataset()
                .variable(&est.depvar)
                .and_then(|v| v.data().get_num(row))
            else {
                continue;
            };
            let Some(eta1) = rows.xb(&est.depvar, row)? else {
                continue;
            };
            let mut v = vec![0.0; p_endog];
            let mut ok = true;
            for m in 0..p_endog {
                let Some(StataNum::Finite(y2v)) = session
                    .dataset()
                    .variable(&endog_vars[m])
                    .and_then(|c| c.data().get_num(row))
                else {
                    ok = false;
                    break;
                };
                let Some(eta_m) = rows.xb(&eq_names[m], row)? else {
                    ok = false;
                    break;
                };
                v[m] = y2v - eta_m;
            }
            if !ok {
                continue;
            }
            let uinv: Vec<f64> = (0..p_endog)
                .map(|a| {
                    (0..p_endog)
                        .map(|b| cov.s22_inv[a * p_endog + b] * v[b])
                        .sum()
                })
                .collect();
            let gv: f64 = cov.gain.iter().zip(&v).map(|(a, b)| a * b).sum();
            let mi = (eta1 + gv) * inv_sc;
            let qi = if y1v != 0.0 { 1.0 } else { -1.0 };
            let ai = qi * inv_mills(qi * mi) * inv_sc;
            let bi = ai * mi * inv_sc;
            out_cols[0][row] = Some(ai);
            let mut dc = vec![0.0; p_endog];
            for m in 0..p_endog {
                out_cols[1 + m][row] = Some(uinv[m] - ai * cov.gain[m]);
                dc[m] = ai * uinv[m] + bi * cov.gain[m];
            }
            let mut gs = vec![0.0; p_endog * p_endog];
            for a in 0..p_endog {
                for b in 0..p_endog {
                    gs[a * p_endog + b] = 0.5 * (uinv[a] * uinv[b] - cov.s22_inv[a * p_endog + b])
                        - 0.5 * ai * (cov.gain[a] * uinv[b] + uinv[a] * cov.gain[b])
                        - 0.5 * bi * cov.gain[a] * cov.gain[b];
                }
            }
            for (idx, &(ri, rj)) in pairs.iter().enumerate() {
                let rho = cov.r[ri * m1 + rj];
                let dr = 1.0 - rho * rho;
                let s = if rj == 0 {
                    dc[ri - 1] * cov.sig[ri] * dr
                } else {
                    2.0 * gs[(ri - 1) * p_endog + (rj - 1)] * cov.sig[ri] * cov.sig[rj] * dr
                };
                out_cols[1 + p_endog + idx][row] = Some(s);
            }
            for m in 0..p_endog {
                let sum_gs: f64 = (0..p_endog)
                    .map(|k| gs[m * p_endog + k] * cov.s22[m * p_endog + k])
                    .sum();
                out_cols[1 + p_endog + n_ath + m][row] = Some(dc[m] * cov.c[m] + 2.0 * sum_gs);
            }
        }
        drop(rows);
        let mut labels = vec![format!("Scores for equation {}", est.depvar)];
        labels.extend(
            eq_names
                .iter()
                .map(|en| format!("Scores for equation {en}")),
        );
        labels.extend((0..n_ath).map(|_| "Scores for equation /".to_string()));
        labels.extend((0..p_endog).map(|_| "Scores for equation ".to_string()));
        for (((name, storage), vals), lbl) in targets.vars.into_iter().zip(out_cols).zip(labels) {
            add_prediction_variable(session, &name, storage, &vals, &lbl)?;
        }
        session.r_returns_mut().clear();
        return Ok(());
    }

    let targets = parse_predict_targets(session, &head, 1, StataStorageType::Float)?;
    let (name, storage) = targets
        .vars
        .into_iter()
        .next()
        .ok_or_else(|| SessionError::runtime(100, "newvar required"))?;

    let primary_eq = if is_twostep {
        String::new()
    } else {
        est.depvar.clone()
    };
    let target_eq = if let Some(ref req) = eq_arg {
        let trimmed = req.trim();
        if let Some(num_str) = trimmed.strip_prefix('#') {
            let idx = num_str
                .parse::<usize>()
                .map_err(|_| SessionError::runtime(303, format!("equation {trimmed} not found")))?
                .saturating_sub(1);
            let mut eqs: Vec<String> = Vec::new();
            for (eq, _) in &est.stripes {
                if eq != "/" && !eqs.contains(eq) {
                    eqs.push(eq.clone());
                }
            }
            eqs.get(idx).cloned().ok_or_else(|| {
                SessionError::runtime(303, format!("equation {trimmed} not found"))
            })?
        } else if est.stripes.iter().any(|(eq, _)| eq == trimmed) {
            trimmed.to_string()
        } else {
            return Err(SessionError::runtime(
                303,
                format!("equation {trimmed} not found"),
            ));
        }
    } else {
        primary_eq
    };

    match stat {
        IvprobitPredStat::DefaultXb | IvprobitPredStat::Xb => {
            let mut vals = vec![None; n_obs];
            let rows = EquationRows::new(est, session.dataset());
            for row in 0..n_obs {
                if mask[row] {
                    vals[row] = rows.xb(&target_eq, row)?;
                }
            }
            drop(rows);
            let lbl = if stat == IvprobitPredStat::DefaultXb {
                "Fitted values"
            } else {
                "Linear prediction"
            };
            add_prediction_variable(session, &name, storage, &vals, lbl)?;
            Ok(())
        }
        IvprobitPredStat::Stdp => {
            let mut vals = vec![None; n_obs];
            let rows = EquationRows::new(est, session.dataset());
            for row in 0..n_obs {
                if mask[row] {
                    vals[row] = rows.stdp(&target_eq, row)?;
                }
            }
            drop(rows);
            add_prediction_variable(session, &name, storage, &vals, "S.E. of the prediction")?;
            Ok(())
        }
        IvprobitPredStat::PrFixedAsf(rmode) | IvprobitPredStat::PrStructural(rmode) => {
            let (eq1_sub, eq1_idx) = equation_subdesign(&est.design, &est.depvar);
            let rules_mat = (rmode != IvprobitRulesMode::IgnoreRules)
                .then(|| est.extra_matrices.get("rules"))
                .flatten();
            let mut vals = vec![None; n_obs];
            let rows = EquationRows::new(est, session.dataset());
            for row in 0..n_obs {
                if !mask[row] {
                    continue;
                }
                if let Some(rp) = check_separation_rule_row(session, &eq1_sub, rules_mat, row) {
                    if rmode == IvprobitRulesMode::UseRules {
                        vals[row] = Some(rp);
                    }
                    continue;
                }
                let eta1 = if rmode == IvprobitRulesMode::IgnoreRules {
                    eval_eq_xb_asif(&eq1_sub, &eq1_idx, &est.b, session.dataset(), row)
                } else {
                    rows.xb(&est.depvar, row)?
                };
                if let Some(e1) = eta1 {
                    vals[row] = Some(norm_cdf(e1));
                }
            }
            drop(rows);
            let lbl = if rmode == IvprobitRulesMode::IgnoreRules {
                "Probability of positive outcome"
            } else if matches!(stat, IvprobitPredStat::PrFixedAsf(_)) {
                "Fixed structural function probabilities"
            } else {
                "Average structural function probabilities"
            };
            add_prediction_variable(session, &name, storage, &vals, lbl)?;
            session.r_returns_mut().clear();
            Ok(())
        }
        IvprobitPredStat::PrAsf(rmode) => {
            let (endog_vars, eq_names, p_endog, athrho, lnsig) = parse_ivprobit_ml_layout(est)?;
            let cov = decode_error_cov(p_endog, athrho, lnsig)
                .ok_or_else(|| SessionError::runtime(459, "invalid ivprobit covariance"))?;
            materialize_ts_columns(session, &endog_vars)?;
            let (eq1_sub, eq1_idx) = equation_subdesign(&est.design, &est.depvar);
            let rf_subs: Vec<(FittedDesignSpec, Vec<usize>)> = eq_names
                .iter()
                .map(|en| equation_subdesign(&est.design, en))
                .collect();
            let rules_mat = (rmode != IvprobitRulesMode::IgnoreRules)
                .then(|| est.extra_matrices.get("rules"))
                .flatten();
            let inv_sc = 1.0 / cov.sc;
            let mut vals = vec![None; n_obs];
            let rows = EquationRows::new(est, session.dataset());
            for row in 0..n_obs {
                if !mask[row] {
                    continue;
                }
                if let Some(rp) = check_separation_rule_row(session, &eq1_sub, rules_mat, row) {
                    if rmode == IvprobitRulesMode::UseRules {
                        vals[row] = Some(rp);
                    }
                    continue;
                }
                let Some(eta1) = (if rmode == IvprobitRulesMode::IgnoreRules {
                    eval_eq_xb_asif(&eq1_sub, &eq1_idx, &est.b, session.dataset(), row)
                } else {
                    rows.xb(&est.depvar, row)?
                }) else {
                    continue;
                };
                let mut gv = 0.0;
                let mut ok = true;
                for m in 0..p_endog {
                    let Some(StataNum::Finite(y2v)) = session
                        .dataset()
                        .variable(&endog_vars[m])
                        .and_then(|c| c.data().get_num(row))
                    else {
                        ok = false;
                        break;
                    };
                    let Some(eta_m) = (if rmode == IvprobitRulesMode::IgnoreRules {
                        eval_eq_xb_asif(
                            &rf_subs[m].0,
                            &rf_subs[m].1,
                            &est.b,
                            session.dataset(),
                            row,
                        )
                    } else {
                        rows.xb(&eq_names[m], row)?
                    }) else {
                        ok = false;
                        break;
                    };
                    gv += cov.gain[m] * (y2v - eta_m);
                }
                if ok {
                    vals[row] = Some(norm_cdf((eta1 + gv) * inv_sc));
                }
            }
            drop(rows);
            let lbl = if rmode == IvprobitRulesMode::IgnoreRules {
                "Probability of positive outcome"
            } else {
                "Average structural function probabilities"
            };
            add_prediction_variable(session, &name, storage, &vals, lbl)?;
            session.r_returns_mut().clear();
            Ok(())
        }
        IvprobitPredStat::Scores => unreachable!(),
    }
}

// ---------------------------------------------------------------------------------------------
// Precomputed ASF context for `margins, predict(pr)` after `ivprobit` MLE
// ---------------------------------------------------------------------------------------------

pub(crate) struct IvprobitAsfContext {
    p_full: usize,
    p_eq1: usize,
    p_endog: usize,
    sc: f64,
    gain: Vec<f64>,
    rf_eq_indices: Vec<Vec<usize>>,
    obs_v: Vec<Vec<f64>>,
    obs_x_rf: Vec<Vec<f64>>,
    aux_start: usize,
    dg_daux: Vec<Vec<f64>>,
    dsc_daux: Vec<f64>,
}

impl IvprobitAsfContext {
    pub(crate) fn build(
        session: &mut StataSession,
        est: &EstimationResult,
        sample_rows: &[usize],
    ) -> Result<Self, SessionError> {
        let (endog_vars, eq_names, p_endog, athrho, lnsig) = parse_ivprobit_ml_layout(est)?;
        let n_ath = p_endog * (p_endog + 1) / 2;
        let n_aux = n_ath + p_endog;
        let p_full = est.b.len();
        let aux_start = p_full - n_aux;
        let cov = decode_error_cov(p_endog, athrho, lnsig)
            .ok_or_else(|| SessionError::runtime(459, "invalid ivprobit covariance"))?;
        let (_, eq1_idx) = equation_subdesign(&est.design, &est.depvar);
        let p_eq1 = eq1_idx.len();
        let rf_subs: Vec<(FittedDesignSpec, Vec<usize>)> = eq_names
            .iter()
            .map(|en| equation_subdesign(&est.design, en))
            .collect();
        let rf_eq_indices: Vec<Vec<usize>> = rf_subs.iter().map(|(_, idx)| idx.clone()).collect();
        let q_rf = rf_subs.first().map_or(0, |(s, _)| s.columns.len());

        materialize_ts_columns(session, &endog_vars)?;
        if let Some((rf0, _)) = rf_subs.first() {
            materialize_design_ts_vars(session, rf0)?;
        }
        let mut obs_v = Vec::with_capacity(sample_rows.len());
        let mut obs_x_rf = Vec::with_capacity(sample_rows.len());
        for &row in sample_rows {
            let mut x_rf_row = vec![0.0; q_rf];
            if let Some((rf0, _)) = rf_subs.first() {
                for (j, col) in rf0.columns.iter().enumerate() {
                    if !col.is_omitted {
                        x_rf_row[j] =
                            eval_single_col_value(session.dataset(), col, row).unwrap_or(0.0);
                    }
                }
            }
            let mut v_row = vec![0.0; p_endog];
            for m in 0..p_endog {
                let y2v = session
                    .dataset()
                    .variable(&endog_vars[m])
                    .and_then(|c| c.data().get_num(row))
                    .and_then(|v| match v {
                        StataNum::Finite(f) => Some(f),
                        _ => None,
                    })
                    .ok_or_else(|| {
                        SessionError::runtime(459, "missing endogenous variable in margins sample")
                    })?;
                let eta_m: f64 = rf_eq_indices[m]
                    .iter()
                    .enumerate()
                    .map(|(j, &bi)| est.b[bi] * x_rf_row[j])
                    .sum();
                v_row[m] = y2v - eta_m;
            }
            obs_v.push(v_row);
            obs_x_rf.push(x_rf_row);
        }

        let mut dg_daux = vec![vec![0.0; p_endog]; n_aux];
        let mut dsc_daux = vec![0.0; n_aux];
        let (mut aux_p, mut aux_m) = (est.b[aux_start..].to_vec(), est.b[aux_start..].to_vec());
        for a in 0..n_aux {
            let h = 1e-6 * aux_p[a].abs().max(1.0);
            aux_p[a] = est.b[aux_start + a] + h;
            aux_m[a] = est.b[aux_start + a] - h;
            if let (Some(cp), Some(cm)) = (
                decode_error_cov(p_endog, &aux_p[..n_ath], &aux_p[n_ath..]),
                decode_error_cov(p_endog, &aux_m[..n_ath], &aux_m[n_ath..]),
            ) {
                let inv2h = 0.5 / h;
                for (dst, (&gp, &gm)) in dg_daux[a]
                    .iter_mut()
                    .zip(cp.gain.iter().zip(&cm.gain))
                    .take(p_endog)
                {
                    *dst = (gp - gm) * inv2h;
                }
                dsc_daux[a] = (cp.sc - cm.sc) * inv2h;
            }
            aux_p[a] = est.b[aux_start + a];
            aux_m[a] = est.b[aux_start + a];
        }
        Ok(Self {
            p_full,
            p_eq1,
            p_endog,
            sc: cov.sc,
            gain: cov.gain,
            rf_eq_indices,
            obs_v,
            obs_x_rf,
            aux_start,
            dg_daux,
            dsc_daux,
        })
    }

    pub(crate) fn val_and_grad(&self, obs_idx: usize, c_eq1: &[f64], eta1: f64) -> (f64, Vec<f64>) {
        let (v, x_rf) = (&self.obs_v[obs_idx], &self.obs_x_rf[obs_idx]);
        let inv_sc = 1.0 / self.sc;
        let gv: f64 = self.gain.iter().zip(v).map(|(a, b)| a * b).sum();
        let m = (eta1 + gv) * inv_sc;
        let (yhat, phi) = (norm_cdf(m), norm_pdf(m));
        let dm_y = phi * inv_sc;
        let mut g = vec![0.0; self.p_full];
        for (k, &ck) in c_eq1.iter().enumerate().take(self.p_eq1) {
            g[k] = dm_y * ck;
        }
        for eq in 0..self.p_endog {
            let f = -dm_y * self.gain[eq];
            for (j, &bi) in self.rf_eq_indices[eq].iter().enumerate() {
                g[bi] = f * x_rf[j];
            }
        }
        for a in 0..(self.p_full - self.aux_start) {
            let dgv: f64 = self.dg_daux[a].iter().zip(v).map(|(d, vi)| d * vi).sum();
            g[self.aux_start + a] = phi * (dgv - m * self.dsc_daux[a]) * inv_sc;
        }
        (yhat, g)
    }

    pub(crate) fn deriv_and_grad(
        &self,
        obs_idx: usize,
        c_eq1: &[f64],
        d_eq1: &[f64],
        eta1: f64,
        eta_w: f64,
    ) -> (f64, Vec<f64>, f64, Vec<f64>) {
        let (v, x_rf) = (&self.obs_v[obs_idx], &self.obs_x_rf[obs_idx]);
        let inv_sc = 1.0 / self.sc;
        let gv: f64 = self.gain.iter().zip(v).map(|(a, b)| a * b).sum();
        let m = (eta1 + gv) * inv_sc;
        let (yhat, phi) = (norm_cdf(m), norm_pdf(m));
        let slope = phi * eta_w * inv_sc;
        let (dm_y, dm_s) = (phi * inv_sc, -m * slope * inv_sc);
        let (mut dy, mut ds) = (vec![0.0; self.p_full], vec![0.0; self.p_full]);
        for k in 0..self.p_eq1 {
            dy[k] = dm_y * c_eq1[k];
            ds[k] = phi * inv_sc * d_eq1[k] + dm_s * c_eq1[k];
        }
        for eq in 0..self.p_endog {
            let (fy, fs) = (-dm_y * self.gain[eq], -dm_s * self.gain[eq]);
            for (j, &bi) in self.rf_eq_indices[eq].iter().enumerate() {
                dy[bi] = fy * x_rf[j];
                ds[bi] = fs * x_rf[j];
            }
        }
        for a in 0..(self.p_full - self.aux_start) {
            let dgv: f64 = self.dg_daux[a].iter().zip(v).map(|(d, vi)| d * vi).sum();
            let dm = (dgv - m * self.dsc_daux[a]) * inv_sc;
            dy[self.aux_start + a] = phi * dm;
            ds[self.aux_start + a] = -m * slope * dm - slope * self.dsc_daux[a] * inv_sc;
        }
        (yhat, dy, slope, ds)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimation::heavy_math::neg_hessian_from_grad;

    /// The Hessian shares work between the points of its central differences. It has the bits of
    /// differences of whole gradients.
    #[test]
    fn hessian_matches_differences_of_gradients_bit_for_bit() {
        let n = 2 * ROW_BLOCK + 7;
        let wave = |i: usize, f: f64| (i as f64 * f).sin();
        for (p, k1, k2) in [(1, 0, 1), (1, 3, 1), (2, 2, 3), (3, 1, 4)] {
            let (k_eq1, q_rf) = (p + k1 + 1, k1 + k2 + 1);
            let pairs = athrho_pairs(p);
            let n_ath = pairs.len();
            let regressor = |i: usize, j: usize| wave(i * 31 + j, 1.7);
            let y2: Vec<f64> = (0..n * p).map(|i| wave(i, 0.9) * 1.5).collect();
            let x_eq1 = (0..n).flat_map(|i| {
                let exogenous = (0..k1).map(move |j| regressor(i, j));
                let y2 = y2[i * p..(i + 1) * p].iter().copied();
                y2.chain(exogenous).chain([1.0])
            });
            let x_rf = (0..n).flat_map(|i| (0..k1 + k2).map(move |j| regressor(i, j)).chain([1.0]));
            for (threads, weights) in [(1, [1.0; 3]), (3, [0.0, 0.7, 3.0])] {
                let problem = IvprobitMlProblem {
                    n,
                    p,
                    k_eq1,
                    q_rf,
                    n_ath,
                    dim: k_eq1 + p * q_rf + n_ath + p,
                    y_bin: (0..n).map(|i| wave(i, 2.1) > 0.1).collect(),
                    x_eq1: x_eq1.clone().collect(),
                    x_rf: x_rf.clone().collect(),
                    y2: y2.clone(),
                    w: (0..n).map(|i| weights[i % 3]).collect(),
                    pairs: pairs.clone(),
                    threads,
                };
                let mut b: Vec<f64> = (0..problem.dim).map(|j| wave(j + 1, 1.1) * 0.3).collect();
                let new = problem.derivs(&b);
                let (ll, grad) = problem.ll_and_grad(&b).expect("a finite log likelihood");
                let at = |b: &[f64]| problem.ll_and_grad(b).expect("a finite log likelihood").1;
                let old = neg_hessian_from_grad(&b, at);
                let same = |old: &[f64], new: &[f64]| {
                    old.len() == new.len()
                        && old
                            .iter()
                            .zip(new)
                            .all(|(old, new)| old.to_bits() == new.to_bits())
                };
                let what = format!("p={p} k1={k1} k2={k2} threads={threads}");
                assert!(same(&[ll, ll], &[new.ll, problem.loglik(&b)]), "{what}");
                assert!(same(&grad, &new.grad), "gradient {what}");
                assert!(same(&old, &new.neg_h), "Hessian {what}");

                // The scores of the rows add up to the gradient.
                let mut sums = vec![0.0; problem.dim];
                for (row, w) in problem.scores(&b).chunks_exact(problem.dim).zip(&problem.w) {
                    sums.iter_mut().zip(row).for_each(|(sum, s)| *sum += w * s);
                }
                assert!(same(&grad, &sums), "scores {what}");

                // Outside the parameter space there is no log likelihood.
                b[problem.dim - p - n_ath] = f64::NAN;
                assert_eq!(problem.derivs(&b).ll, f64::NEG_INFINITY, "{what}");
            }
        }
    }
}
