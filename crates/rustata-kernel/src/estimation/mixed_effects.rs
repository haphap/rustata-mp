//! Linear and generalized linear mixed-effects estimators:
//! - Linear mixed-effects: `mixed` / `xtmixed` (ML and REML, single and nested multi-level
//!   random intercepts & slopes, `cov(independent|exchangeable|identity|unstructured)`,
//!   Woodbury/Sylvester block-Cholesky profile likelihood, `vce(oim|robust|cluster)`).
//! - Generalized linear mixed-effects: `melogit` (& `xtmelogit`), `meologit`, `meoprobit`,
//!   `metobit`, `mepoisson` (mean-variance adaptive Gauss-Hermite quadrature `mvaghermite`
//!   with Laplace fallback for high-dimensional random effects, exact Stata 19.5 variance
//!   parameterization via delta method, `vce(oim|robust|cluster)`).
//!
//! Clean-room Rust implementation verified strictly via black-box differential execution
//! against StataNow/SE 19.5.

mod group_products;
mod random_slopes;

use super::coefficient_table::{RandomEffect, fit_lines, random_effects_lines, show_stored_table};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::{Arc, Mutex};

use group_products::GroupProducts;
use random_slopes::{Parameters, RandomSlopes};

type BlupResult = (Vec<Vec<f64>>, Vec<Vec<f64>>);
/// Predicted effects of a group, and their standard errors.
type Effects = (Vec<f64>, Vec<f64>);
type MeClusterEval = (f64, Vec<f64>, Option<(f64, f64)>);
type ClusterLlsAdapts = (Vec<f64>, Vec<Option<TreeAdapt>>);
type McaghEval = (f64, Vec<f64>, Vec<f64>, Vec<(f64, f64)>);

/// Preorder node in a cluster's active random-effects hierarchy tree (used for exact recursive
/// Gauss-Hermite, mode-curvature `mcaghermite`, and mean-variance `mvaghermite` quadrature).
struct TreeNode {
    level: usize,
    col_off: usize,
    q: usize,
    depth: usize,
    ancestors: Vec<usize>,
    obs_local: Vec<usize>,
    children: Vec<usize>,
    descendants: Vec<usize>,
}

/// Adaptive centering `(mu)` and block-lower-triangular Cholesky scaling `(c_self, c_anc)`
/// along every root-to-node chain of a cluster's random-effects tree (Pinheiro & Chao 2006).
#[derive(Clone)]
struct TreeAdapt {
    mu: Vec<Vec<f64>>,
    c_self: Vec<Vec<f64>>,
    c_anc: Vec<Vec<Vec<f64>>>,
    logdet_self: Vec<f64>,
}

struct SubtreeEval {
    ll: f64,
    mean: Vec<Vec<f64>>,
    sec_diag: Vec<Vec<f64>>,
    sec_anc: Vec<Vec<Vec<f64>>>,
}

type ClusterCholeskyEval = (f64, Vec<f64>, Vec<f64>, Option<TreeAdapt>);
type UnpackedMeGlmParams<'a> = (&'a [f64], &'a [f64], Vec<Vec<f64>>, f64);
pub(crate) type MeGlmEbColumns = (Vec<Vec<Option<f64>>>, Vec<Vec<Option<f64>>>);

#[allow(clippy::too_many_arguments)]
fn build_tree_nodes(
    al: &[usize],
    depth: usize,
    obs_slice: &[usize],
    ancestors: &[usize],
    lvl_offsets: &[usize],
    level_designs: &[MixedLevelDesign],
    cl: &TopCluster,
    nodes: &mut Vec<TreeNode>,
) -> Vec<usize> {
    let l = al[depth];
    let ql = level_designs[l].q;
    let mut grouped: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &k in obs_slice {
        grouped.entry(cl.local_ids[l][k]).or_default().push(k);
    }
    let mut roots = Vec::with_capacity(grouped.len());
    for (lid, sub_obs) in grouped {
        let nid = nodes.len();
        let col_off = lvl_offsets[l] + lid * ql;
        nodes.push(TreeNode {
            level: l,
            col_off,
            q: ql,
            depth,
            ancestors: ancestors.to_vec(),
            obs_local: sub_obs.clone(),
            children: Vec::new(),
            descendants: Vec::new(),
        });
        if depth + 1 < al.len() {
            let mut next_anc = ancestors.to_vec();
            next_anc.push(nid);
            let ch = build_tree_nodes(
                al,
                depth + 1,
                &sub_obs,
                &next_anc,
                lvl_offsets,
                level_designs,
                cl,
                nodes,
            );
            let desc: Vec<usize> = ((nid + 1)..nodes.len()).collect();
            nodes[nid].children = ch;
            nodes[nid].descendants = desc;
        }
        roots.push(nid);
    }
    roots
}

/// Cholesky factor of the symmetric `s`, with the smallest addition to the diagonal that makes it
/// positive definite.
fn cholesky_shifted(s: &mut [f64], q: usize) -> Option<Vec<f64>> {
    symmetrize(s, q);
    cholesky_lower(s, q).or_else(|| {
        let mut reg = s.to_vec();
        let diag_max = (0..q).map(|k| reg[k * q + k].abs()).fold(1.0_f64, f64::max);
        [1e-10, 1e-8, 1e-6, 1e-4].into_iter().find_map(|shift| {
            for k in 0..q {
                reg[k * q + k] = s[k * q + k].max(0.0) + shift * diag_max;
            }
            cholesky_lower(&reg, q)
        })
    })
}

/// Construct `TreeAdapt` from per-node means `mu`, self-covariances `cov_uu`, and ancestor
/// cross-covariances `cov_ua[u][anc_depth]` (`q_u x q_a`) using block lower-triangular Cholesky
/// along each ancestor chain.
fn build_tree_adapt_from_covs(
    nodes: &[TreeNode],
    mu: Vec<Vec<f64>>,
    cov_uu: &[Vec<f64>],
    cov_ua: &[Vec<Vec<f64>>],
) -> Option<TreeAdapt> {
    let n_nodes = nodes.len();
    let mut c_self: Vec<Vec<f64>> = vec![Vec::new(); n_nodes];
    let mut c_anc: Vec<Vec<Vec<f64>>> = vec![Vec::new(); n_nodes];
    let mut logdet_self = vec![0.0; n_nodes];

    for (u, node) in nodes.iter().enumerate() {
        let qu = node.q;
        let depth = node.ancestors.len();
        let mut s_cond = cov_uu[u].clone();
        if depth > 0 {
            let mut qa_offsets = Vec::with_capacity(depth);
            let mut qa_tot = 0usize;
            for &anc_id in &node.ancestors {
                qa_offsets.push(qa_tot);
                qa_tot += nodes[anc_id].q;
            }
            // Assemble lower-triangular ancestor chain factor `C_AA` (`qa_tot x qa_tot`)
            let mut c_aa = vec![0.0; qa_tot * qa_tot];
            for (d, &anc_id) in node.ancestors.iter().enumerate() {
                let qd = nodes[anc_id].q;
                let od = qa_offsets[d];
                for r in 0..qd {
                    for c in 0..=r {
                        c_aa[(od + r) * qa_tot + (od + c)] = c_self[anc_id][r * qd + c];
                    }
                }
                for dp in 0..d {
                    let qdp = nodes[node.ancestors[dp]].q;
                    let odp = qa_offsets[dp];
                    let blk = &c_anc[anc_id][dp];
                    for r in 0..qd {
                        for c in 0..qdp {
                            c_aa[(od + r) * qa_tot + (odp + c)] = blk[r * qdp + c];
                        }
                    }
                }
            }
            // Solve `C_uA * C_AA' = S_uA` row by row: `C_AA * x = S_uA[r, :]'`
            let mut c_ua_flat = vec![0.0; qu * qa_tot];
            let mut rhs = vec![0.0; qa_tot];
            for r in 0..qu {
                for d in 0..depth {
                    let qd = nodes[node.ancestors[d]].q;
                    let od = qa_offsets[d];
                    let blk = &cov_ua[u][d];
                    for c in 0..qd {
                        rhs[od + c] = blk[r * qd + c];
                    }
                }
                let sol = cholesky_solve_lower(&c_aa, &rhs, qa_tot);
                c_ua_flat[r * qa_tot..(r + 1) * qa_tot].copy_from_slice(&sol);
            }
            // Split `c_ua_flat` back into per-ancestor blocks
            let mut anc_blocks = Vec::with_capacity(depth);
            for d in 0..depth {
                let qd = nodes[node.ancestors[d]].q;
                let od = qa_offsets[d];
                let mut blk = vec![0.0; qu * qd];
                for r in 0..qu {
                    for c in 0..qd {
                        blk[r * qd + c] = c_ua_flat[r * qa_tot + od + c];
                    }
                }
                anc_blocks.push(blk);
            }
            c_anc[u] = anc_blocks;
            // Residual conditional covariance `S_cond = cov_uu - C_uA * C_uA'`
            for r in 0..qu {
                for c in 0..=r {
                    let mut dot = 0.0;
                    for k in 0..qa_tot {
                        dot += c_ua_flat[r * qa_tot + k] * c_ua_flat[c * qa_tot + k];
                    }
                    s_cond[r * qu + c] -= dot;
                    s_cond[c * qu + r] = s_cond[r * qu + c];
                }
            }
        }
        let chol = cholesky_shifted(&mut s_cond, qu)?;
        let mut ld = 0.0;
        for k in 0..qu {
            ld += chol[k * qu + k].ln();
        }
        c_self[u] = chol;
        logdet_self[u] = ld;
    }

    Some(TreeAdapt {
        mu,
        c_self,
        c_anc,
        logdet_self,
    })
}

/// Initialize `TreeAdapt` from joint Laplace mode `v_hat` and inverse Hessian `h_inv` (`q_c x q_c`).
fn init_tree_adapt_from_laplace(
    nodes: &[TreeNode],
    v_hat: &[f64],
    h_inv: &[f64],
    q_c: usize,
) -> Option<TreeAdapt> {
    let n_nodes = nodes.len();
    let mut mu = Vec::with_capacity(n_nodes);
    let mut cov_uu = Vec::with_capacity(n_nodes);
    let mut cov_ua = Vec::with_capacity(n_nodes);
    for node in nodes {
        let qu = node.q;
        let ou = node.col_off;
        mu.push(v_hat[ou..ou + qu].to_vec());
        let mut suu = vec![0.0; qu * qu];
        for r in 0..qu {
            for c in 0..qu {
                suu[r * qu + c] = h_inv[(ou + r) * q_c + (ou + c)];
            }
        }
        cov_uu.push(suu);
        let mut sua_list = Vec::with_capacity(node.ancestors.len());
        for &anc_id in &node.ancestors {
            let qa = nodes[anc_id].q;
            let oa = nodes[anc_id].col_off;
            let mut blk = vec![0.0; qu * qa];
            for r in 0..qu {
                for c in 0..qa {
                    blk[r * qa + c] = h_inv[(ou + r) * q_c + (oa + c)];
                }
            }
            sua_list.push(blk);
        }
        cov_ua.push(sua_list);
    }
    build_tree_adapt_from_covs(nodes, mu, &cov_uu, &cov_ua)
}

use rustata_mata::vectors::add_scaled;

use crate::commands::{InRange, extract_if_in, split_options};
use crate::dataset::ts_ops::{materialize_ts_columns, with_ts_columns};
use crate::dataset::{StataDataset, StataNum};
use crate::estimation::VceOptionBuilder;
use crate::estimation::censor_limits::{
    CensorLimits, LimitOption, TobitCensor, infeasible, outcome_range,
};
use crate::estimation::count_censored::{resolve_ml_vce, validate_ml_vce, wald_model_test};
use crate::estimation::count_rows::{nb1_obs_derivs, nb2_obs_derivs};
use crate::estimation::factor::{
    FactorAtom, FittedColumnSpec, FittedComponent, FittedDesignSpec, InteractionTerm, LevelTag,
    ParsedTermList, UnseenLevelPolicy, expand_design_matrix, expand_plain_wildcards,
    parse_factor_varlist,
};
use crate::estimation::fixreg_bridge::extract_numeric_vec;
use crate::estimation::heavy_math::{
    DesignScale, QrDesignScale, aux_column_spec, damped_ascent_step, eval_equation_xb,
    gauss_hermite_normal_log, invert_oim_psd, invert_opg_psd, ln_norm_cdf_inv_mills_and_deriv,
    maximize_bfgs_then_newton, maximize_damped, norm_pdf_and_cdf, norm_pdf_and_upper_tail,
    screen_binary_separation, weighted_ols,
};
use crate::estimation::ml_common::{
    MlDerivs, MlFit, MlProblem, Technique, VceSpec, abbrev, chi2_tail, cluster_groups, effective_n,
    embed, gather_x, invert_sym, is_ignorable_ml_option, kept_values, mat_vec, matmul,
    parse_iterate, put, put_macros, put_weight_macros, sandwich, screen_collinear,
    sym_invsym_pivoted, symmetrize,
};
use crate::estimation::panel_sums::{Cells, Outers, PanelShares, add_rows_by_node, same_bits};
use crate::estimation::result::{
    AbsorbedFeEstimate, DisplayOptions, EstimationResult, FeGroupKey, FeKeyAtom, PredictionLink,
    abbreviated_display_option, is_level_option, parse_level_option,
};
use crate::estimation::row_lls::{EtaRows, ROWS};
use crate::estimation::sample::{
    SampleIndexMap, SampleRoleSpec, WeightKind, WeightSpec, build_estimation_sample,
    extract_weight_clause_with_default,
};
use crate::estimation::selection_multi::MlTolerances;
use crate::estimation::zero_inflated::{main_levels, named_base};
use crate::runtime::ado_loader::{OptionToken, split_option_tokens};
use crate::session::{
    MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_7;

// =============================================================================================
// Shared mixed-effects syntax parsing (`|| level: re_varlist [, cov(...) noconstant]`)
// =============================================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReCovType {
    Independent,
    Exchangeable,
    Identity,
    Unstructured,
}

impl ReCovType {
    fn parse(raw: &str) -> Result<Self, SessionError> {
        let name = raw.trim();
        if abbrev(name, "independent", 3) {
            Ok(Self::Independent)
        } else if abbrev(name, "exchangeable", 2) {
            Ok(Self::Exchangeable)
        } else if abbrev(name, "identity", 2) {
            Ok(Self::Identity)
        } else if abbrev(name, "unstructured", 2) {
            Ok(Self::Unstructured)
        } else {
            Err(SessionError::runtime(
                198,
                format!("covariance({raw}) not allowed"),
            ))
        }
    }

    pub(crate) fn n_params(self, q: usize) -> usize {
        if q == 0 {
            return 0;
        }
        match self {
            Self::Independent => q,
            Self::Identity => 1,
            Self::Exchangeable => {
                if q > 1 {
                    2
                } else {
                    1
                }
            }
            Self::Unstructured => q + q * q.saturating_sub(1) / 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MixedPwScale {
    Size,
    Effective,
    Gk,
}

fn parse_pwscale(raw: &str) -> Result<(MixedPwScale, String), SessionError> {
    let trimmed = raw.trim();
    if trimmed == "size" {
        Ok((MixedPwScale::Size, trimmed.to_string()))
    } else if abbrev(trimmed, "effective", 3) {
        Ok((MixedPwScale::Effective, trimmed.to_string()))
    } else if trimmed == "gk" {
        Ok((MixedPwScale::Gk, trimmed.to_string()))
    } else {
        Err(SessionError::runtime(
            198,
            format!("pwscale({raw}) not allowed"),
        ))
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ParsedReLevel {
    pub(crate) level_var: String,
    pub(crate) re_rhs_raw: String,
    pub(crate) noconstant: bool,
    pub(crate) cov: ReCovType,
    /// Whether `covariance()` was given.
    cov_given: bool,
    pub(crate) pweight_expr: Option<String>,
    /// Variable of an `R.varname` equation: one effect per value of it within the level's groups.
    factor_var: Option<String>,
}

impl ParsedReLevel {
    fn named(level_var: &str) -> Self {
        Self {
            level_var: level_var.to_string(),
            re_rhs_raw: String::new(),
            noconstant: false,
            cov: ReCovType::Independent,
            cov_given: false,
            pweight_expr: None,
            factor_var: None,
        }
    }

    /// Names in `e(revars)` and the labels of predicted effects when they are not `names`.
    fn re_var_names(&self, names: Vec<String>) -> Vec<String> {
        match &self.factor_var {
            Some(var) => vec![format!("R.{var}")],
            None => names,
        }
    }
}

/// Turn every random-effects equation that is one `R.varname` term into a constant for each value
/// of the variable (`factor_var`), and check that no level or equation comes back later.  `R.` next
/// to other terms or operators is left in place, where the factor-variable parser refuses it like
/// Stata does.
fn resolve_factor_levels(
    session: &StataSession,
    levels: &mut [ParsedReLevel],
) -> Result<(), SessionError> {
    for lvl in levels.iter_mut() {
        let Some(("r" | "R", raw)) = lvl.re_rhs_raw.split_once('.') else {
            continue;
        };
        if raw.is_empty()
            || raw.contains(|c: char| {
                c != '_' && c.is_ascii_punctuation() && !"*~".contains(c) || c.is_whitespace()
            })
        {
            continue;
        }
        // The only pattern allowed is a stub with one match.
        let stub = raw.strip_suffix('*').unwrap_or(raw);
        let found =
            crate::commands::resolve_varlist(session.dataset(), raw, false).unwrap_or_default();
        let (false, [var]) = (raw == "_all" || stub.contains(['*', '~']), &found[..]) else {
            return Err(SessionError::runtime(
                111,
                format!("variable {raw} not found"),
            ));
        };
        lvl.factor_var = Some(var.clone());
        lvl.re_rhs_raw.clear();
        lvl.noconstant = false;
    }
    for (l, lvl) in levels.iter().enumerate() {
        let run = levels[..l].iter().rev();
        let run = run.take_while(|e| e.level_var == lvl.level_var).count();
        let (earlier, same_level) = levels[..l].split_at(l - run);
        if earlier.iter().any(|e| e.level_var == lvl.level_var) {
            return Err(SessionError::runtime(
                198,
                format!(
                    "equations of level {} must follow each other",
                    lvl.level_var
                ),
            ));
        }
        if lvl.factor_var.is_some() && same_level.iter().any(|e| e.factor_var == lvl.factor_var) {
            return Err(SessionError::runtime(
                198,
                "random-effects equation specified more than once",
            ));
        }
    }
    Ok(())
}

/// `covariance()` of the `R.varname` equations of `mixed` and `xtmelogit`.
fn resolve_factor_covariances(cmd: &str, levels: &mut [ParsedReLevel]) -> Result<(), SessionError> {
    for lvl in levels.iter_mut().filter(|l| l.factor_var.is_some()) {
        match lvl.cov {
            ReCovType::Exchangeable => {
                return Err(SessionError::not_implemented(format!(
                    "{cmd}: covariance(exchangeable) with R.varname is not yet implemented"
                )));
            }
            ReCovType::Independent | ReCovType::Unstructured if lvl.cov_given => {
                return Err(SessionError::runtime(
                    198,
                    "only covariance(identity) and covariance(exchangeable) are allowed with R.varname",
                ));
            }
            _ => lvl.cov = ReCovType::Identity,
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct ParsedMixedSyntax {
    fixed_main: String,
    fixed_opts: String,
    levels: Vec<ParsedReLevel>,
    global_opts: String,
}

/// Split a `mixed` / `me*` command argument string on top-level `||` delimiters (respecting
/// parentheses and quotes). Options on the final `||` segment are partitioned into RE-local
/// options (`noconstant`, `covariance()`) vs global estimation options.
fn parse_mixed_syntax(
    session: &StataSession,
    rest: &str,
    allow_mixed_global_anywhere: bool,
) -> Result<ParsedMixedSyntax, SessionError> {
    let bytes = rest.as_bytes();
    let mut parts: Vec<String> = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    let mut depth = 0usize;
    let mut in_quote = false;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            in_quote = !in_quote;
            i += 1;
            continue;
        }
        if !in_quote {
            if b == b'(' {
                depth += 1;
            } else if b == b')' {
                depth = depth.saturating_sub(1);
            } else if depth == 0 && b == b'|' && i + 1 < bytes.len() && bytes[i + 1] == b'|' {
                parts.push(rest[start..i].trim().to_string());
                i += 2;
                start = i;
                continue;
            }
        }
        i += 1;
    }
    parts.push(rest[start..].trim().to_string());

    // Stata reads option names in lowercase only.
    for part in &parts {
        let options = split_option_tokens(split_options(part).1);
        let capital = |o: &&OptionToken| o.name.contains(|c: char| c.is_ascii_uppercase());
        if let Some(OptionToken { name, .. }) = options.iter().find(capital) {
            let message = format!("option {name} not allowed");
            return Err(SessionError::runtime(198, message));
        }
    }
    let (fixed_main, fixed_opts_raw) = split_options(&parts[0]);
    let mut levels = Vec::new();
    let mut global_tokens: Vec<String> = Vec::new();

    if parts.len() == 1 {
        // No `||`: fixed-only model or replay
        return Ok(ParsedMixedSyntax {
            fixed_main: fixed_main.to_string(),
            fixed_opts: String::new(),
            levels,
            global_opts: fixed_opts_raw.to_string(),
        });
    }

    // For `mixed`/`xtmixed`, fixed-equation-local options (`noconstant`, `offset()`, `exposure()`)
    // stay in `fixed_opts` and all other options on the fixed segment or any `||` segment are
    // model-level global options (matching Stata 19.5). For `me*`, preserve strict per-segment
    // option placement (`fixed_opts` on segment 0, global options on the final segment only).
    let fixed_opts_out = if allow_mixed_global_anywhere {
        let mut fixed_tokens: Vec<String> = Vec::new();
        for OptionToken { name, raw, .. } in split_option_tokens(fixed_opts_raw) {
            let lower = name.to_ascii_lowercase();
            if abbrev(&lower, "noconstant", 3)
                || abbrev(&lower, "offset", 3)
                || abbrev(&lower, "exposure", 3)
            {
                fixed_tokens.push(raw.to_string());
            } else {
                global_tokens.push(raw.to_string());
            }
        }
        fixed_tokens.join(" ")
    } else {
        fixed_opts_raw.to_string()
    };

    let last_idx = parts.len() - 1;
    for (idx, seg) in parts.iter().enumerate().skip(1) {
        let (body, opts_raw) = split_options(seg);
        if allow_mixed_global_anywhere && idx == last_idx && body.trim().is_empty() {
            for OptionToken { raw, .. } in split_option_tokens(opts_raw) {
                global_tokens.push(raw.to_string());
            }
            continue;
        }
        let Some((lvl_raw, re_rhs_raw)) = body.split_once(':') else {
            return Err(SessionError::runtime(
                198,
                format!("invalid random-effects specification `{body}`: missing `:`"),
            ));
        };
        let lvl_trimmed = lvl_raw.trim();
        if lvl_trimmed.is_empty() {
            return Err(SessionError::runtime(
                198,
                "level variable required before `:`",
            ));
        }
        let level_var = if lvl_trimmed.eq_ignore_ascii_case("_all") {
            "_all".to_string()
        } else {
            crate::estimation::heavy_math::resolve_single_var(session, lvl_trimmed)
        };
        let mut noconstant = false;
        let mut cov = None;
        let mut pweight_expr: Option<String> = None;
        let mut saw_pweight = false;
        for OptionToken { name, arg, raw } in split_option_tokens(opts_raw) {
            let lower = name.to_ascii_lowercase();
            if abbrev(&lower, "noconstant", 3) && arg.is_none() {
                noconstant = true;
            } else if abbrev(&lower, "covariance", 3) {
                cov = Some(ReCovType::parse(arg.as_deref().unwrap_or(""))?);
            } else if abbrev(&lower, "pweight", 2) {
                let Some(raw_arg) = arg.as_deref() else {
                    return Err(SessionError::runtime(
                        198,
                        "option pweight() requires parentheses",
                    ));
                };
                if saw_pweight {
                    return Err(SessionError::runtime(
                        198,
                        "option pweight() may only be specified once per level",
                    ));
                }
                saw_pweight = true;
                let trimmed_expr = raw_arg.trim();
                if !trimmed_expr.is_empty() {
                    pweight_expr = Some(trimmed_expr.to_string());
                }
            } else if allow_mixed_global_anywhere || idx == last_idx {
                global_tokens.push(raw.to_string());
            } else {
                return Err(SessionError::runtime(
                    198,
                    format!("option {name} not allowed in random-effects equation"),
                ));
            }
        }
        levels.push(ParsedReLevel {
            level_var,
            re_rhs_raw: re_rhs_raw.trim().to_string(),
            noconstant,
            cov: cov.unwrap_or(ReCovType::Independent),
            cov_given: cov.is_some(),
            pweight_expr,
            factor_var: None,
        });
    }

    Ok(ParsedMixedSyntax {
        fixed_main: fixed_main.to_string(),
        fixed_opts: fixed_opts_out,
        levels,
        global_opts: global_tokens.join(" "),
    })
}

struct ExtractedMixedClauses {
    varlist_raw: String,
    weight: Option<WeightSpec>,
    if_expr: Option<String>,
    in_range: Option<InRange>,
}

/// Extract `[weight]`, `if <expr>`, and `in <range>` clauses that may appear either on the
/// fixed-effects equation or after any `|| level:` random-effects specification (Stata syntax:
/// `mixed y x || id: z if cond [pw=w]`), rejecting duplicate `if`, `in`, or `[weight]` clauses
/// with `r(198)` and stripping extracted clauses from each level's `re_rhs_raw`.
fn extract_mixed_clauses(
    fixed_main: &str,
    levels: &mut [ParsedReLevel],
) -> Result<ExtractedMixedClauses, SessionError> {
    let (body_no_wt, mut weight) =
        extract_weight_clause_with_default(fixed_main, WeightKind::Frequency)?;
    let (varlist_raw, mut if_expr, mut in_range) = extract_if_in(&body_no_wt)?;
    for lvl in levels.iter_mut() {
        let (re_no_wt, lvl_wt) =
            extract_weight_clause_with_default(&lvl.re_rhs_raw, WeightKind::Frequency)?;
        if lvl_wt.is_some() {
            if weight.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "weights may only be specified once",
                ));
            }
            weight = lvl_wt;
        }
        let (re_clean, lvl_if, lvl_in) = extract_if_in(&re_no_wt)?;
        if lvl_if.is_some() {
            if if_expr.is_some() {
                return Err(SessionError::runtime(198, "if may only be specified once"));
            }
            if_expr = lvl_if;
        }
        if lvl_in.is_some() {
            if in_range.is_some() {
                return Err(SessionError::runtime(198, "in may only be specified once"));
            }
            in_range = lvl_in;
        }
        lvl.re_rhs_raw = re_clean.trim().to_string();
    }
    Ok(ExtractedMixedClauses {
        varlist_raw,
        weight,
        if_expr,
        in_range,
    })
}

/// Group observations hierarchically along nested levels `0..L`.
/// Level 0 is the coarsest (top) cluster level; each subsequent level `l > 0` nests inside
/// `(level_0, ..., level_l)`.
#[derive(Debug, Clone)]
struct Hierarchy {
    /// For each level `l`, number of distinct nested groups.
    n_groups: Vec<usize>,
    /// For each level `l`, `(min_size, avg_size, max_size)`.
    group_stats: Vec<(f64, f64, f64)>,
    /// Top-level clusters: each holds observation indices `0..n` belonging to it, plus for each
    /// level `l`, the local sub-group index `0..m_{c,l}` for each obs in the cluster.
    top_clusters: Vec<TopCluster>,
    /// Whether the groups of a level may cut across those of the levels after it (`R.varname`).
    crossed: bool,
}

impl Hierarchy {
    /// Split the groups of every `R.varname` equation by the values of its variable on the kept
    /// rows `rows` (`orig_of_exp` maps expanded observations to them).  Group counts and sizes
    /// stay those of the level variables, as in `e(N_g)`.
    fn split_factor_levels(
        &mut self,
        session: &StataSession,
        levels: &[ParsedReLevel],
        rows: &[usize],
        orig_of_exp: Option<&[usize]>,
    ) -> Result<(), SessionError> {
        for (l, lvl) in levels.iter().enumerate() {
            let Some(var) = &lvl.factor_var else {
                continue;
            };
            let keys = level_keys_for_var_rows(session, var, rows)?;
            for cl in &mut self.top_clusters {
                let mut cells: BTreeMap<(usize, &str), usize> = BTreeMap::new();
                for (id, &obs_i) in cl.local_ids[l].iter_mut().zip(&cl.obs) {
                    let next = cells.len();
                    let row = orig_of_exp.map_or(obs_i, |map| map[obs_i]);
                    *id = *cells.entry((*id, keys[row].as_str())).or_insert(next);
                }
                cl.local_counts[l] = cells.len();
            }
            self.crossed = true;
        }
        Ok(())
    }

    /// Make every cell of the first level a top-level cluster (independent of the others when no
    /// further level crosses them).
    fn split_top_clusters(&mut self) {
        let clusters = std::mem::take(&mut self.top_clusters);
        for cl in clusters {
            let mut cells = vec![Vec::new(); cl.local_counts[0]];
            for (&obs_i, &cell) in cl.obs.iter().zip(&cl.local_ids[0]) {
                cells[cell].push(obs_i);
            }
            self.top_clusters
                .extend(cells.into_iter().map(|obs| TopCluster {
                    local_counts: vec![1],
                    local_ids: vec![vec![0; obs.len()]],
                    obs,
                }));
        }
    }
}

/// Whether an `R.varname` equation is followed by another one, so that its cells cross the groups
/// of the later level instead of nesting in them.
fn levels_are_crossed(levels: &[ParsedReLevel]) -> bool {
    let earlier = levels.split_last().map_or(levels, |(_, earlier)| earlier);
    earlier.iter().any(|lvl| lvl.factor_var.is_some())
}

/// Variables that identify the random effects of equation `l`: the level variables down to it and
/// the variable of an `R.varname` equation.  In models with such an equation each level counts
/// once, and `_all` only when nothing else names the level, as in Stata's `_all>a` and `b>c`.
fn re_group_vars(levels: &[ParsedReLevel], l: usize) -> Vec<String> {
    let mut vars: Vec<String> = levels[..=l].iter().map(|v| v.level_var.clone()).collect();
    vars.dedup();
    if levels.iter().any(|lvl| lvl.factor_var.is_some()) {
        if vars.len() > 1 && vars[0] == "_all" {
            vars.remove(0);
        }
        vars.extend(levels[l].factor_var.clone());
    }
    vars
}

/// One-based level and equation-within-level numbers of every random-effects equation in
/// `lns{level}_{equation}_*`: consecutive equations of one level variable share the level.
fn level_equation_numbers(levels: &[ParsedReLevel]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(levels.len());
    for (l, lvl) in levels.iter().enumerate() {
        out.push(match out.last() {
            Some(&(run, eq)) if levels[l - 1].level_var == lvl.level_var => (run, eq + 1),
            last => (last.map_or(1, |&(run, _)| run + 1), 1),
        });
    }
    out
}

/// `e(N_g)`, `e(g_min)`, `e(g_avg)` and `e(g_max)`: one column for every equation, or for every level
/// when consecutive equations of a level share it (`by_level`).
fn put_group_matrices(
    matrices: &mut BTreeMap<String, StataMatrix>,
    hierarchy: &Hierarchy,
    ivars: &[String],
    by_level: bool,
) {
    let columns: Vec<usize> = (0..ivars.len())
        .filter(|&l| !by_level || l == 0 || ivars[l - 1] != ivars[l])
        .collect();
    let names: Vec<String> = columns.iter().map(|&l| ivars[l].clone()).collect();
    let stats = &hierarchy.group_stats;
    let mut put_row = |name: &str, value: &dyn Fn(usize) -> f64| {
        let values: Vec<f64> = columns.iter().map(|&l| value(l)).collect();
        matrices.insert(name.to_string(), row_matrix(&values, &names));
    };
    put_row("N_g", &|l| hierarchy.n_groups[l] as f64);
    put_row("g_min", &|l| stats[l].0);
    put_row("g_avg", &|l| stats[l].1);
    put_row("g_max", &|l| stats[l].2);
}

/// Build the hierarchy of a `me*` model on `rows`, with group sizes in terms of the frequency
/// weights `fw` if given.  The cells of a single `R.varname` equation are the independent clusters
/// themselves, and those of a last one nest in the groups before it; others cross the later levels.
fn build_me_hierarchy(
    session: &StataSession,
    levels: &[ParsedReLevel],
    rows: &[usize],
    fw: Option<&[f64]>,
) -> Result<Hierarchy, SessionError> {
    let mut h = build_hierarchy_rows(session, levels, rows)?;
    if let Some(w) = fw {
        h.group_stats = weighted_hierarchy_group_stats(&h, w);
    }
    h.split_factor_levels(session, levels, rows, None)?;
    if h.crossed && !levels_are_crossed(levels) {
        h.crossed = false;
        if levels.len() == 1 {
            h.split_top_clusters();
        }
    }
    Ok(h)
}

#[derive(Debug, Clone)]
struct TopCluster {
    /// Kept-sample observation indices (`0..n`) in this top-level cluster.
    obs: Vec<usize>,
    /// For each level `l in 0..L`, number of distinct local sub-groups inside this top cluster.
    local_counts: Vec<usize>,
    /// `local_ids[l][k]` = local sub-group index `0..local_counts[l]` for `obs[k]`.
    local_ids: Vec<Vec<usize>>,
}

/// Extract canonical comparable keys for a level variable on kept rows (supports both numeric
/// and string group variables, plus `_all`).
fn level_keys_for_var_rows(
    session: &StataSession,
    var_name: &str,
    rows: &[usize],
) -> Result<Vec<String>, SessionError> {
    let n = rows.len();
    if var_name == "_all" {
        return Ok(vec!["_all".to_string(); n]);
    }
    let var = session
        .dataset()
        .variable(var_name)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {var_name} not found")))?;
    let mut keys = Vec::with_capacity(n);
    for &orig_row in rows {
        if var.storage_type().is_numeric() {
            match var.data().get_num(orig_row) {
                Some(StataNum::Finite(v)) => {
                    let norm = if v == 0.0 { 0.0 } else { v };
                    keys.push(format!("{:016x}", norm.to_bits()));
                }
                _ => {
                    return Err(SessionError::runtime(
                        459,
                        format!("missing value in level variable {var_name}"),
                    ));
                }
            }
        } else {
            let s = match var
                .data()
                .get(orig_row)
                .and_then(|v| FeKeyAtom::from_stata_value(&v))
            {
                Some(FeKeyAtom::Str(s)) => s,
                _ => String::new(),
            };
            keys.push(format!("s:{s}"));
        }
    }
    Ok(keys)
}

fn build_hierarchy(
    session: &StataSession,
    levels: &[ParsedReLevel],
    sample: &SampleIndexMap,
) -> Result<Hierarchy, SessionError> {
    build_hierarchy_rows(session, levels, sample.kept_rows())
}

fn build_hierarchy_rows(
    session: &StataSession,
    levels: &[ParsedReLevel],
    rows: &[usize],
) -> Result<Hierarchy, SessionError> {
    let n = rows.len();
    let n_lvl = levels.len();
    let mut raw_keys: Vec<Vec<String>> = Vec::with_capacity(n_lvl);
    for lvl in levels {
        raw_keys.push(level_keys_for_var_rows(session, &lvl.level_var, rows)?);
    }

    // Build nested cumulative keys for each level `l`: tuple `(raw_keys[0][i], ..., raw_keys[l][i])`
    let mut global_gid: Vec<Vec<usize>> = vec![vec![0; n]; n_lvl];
    let mut n_groups = Vec::with_capacity(n_lvl);
    let mut group_stats = Vec::with_capacity(n_lvl);
    for (l, gid_row) in global_gid.iter_mut().enumerate().take(n_lvl) {
        let mut map: BTreeMap<Vec<String>, usize> = BTreeMap::new();
        let mut counts: Vec<usize> = Vec::new();
        for (i, gid_cell) in gid_row.iter_mut().enumerate().take(n) {
            let key: Vec<String> = (0..=l).map(|k| raw_keys[k][i].clone()).collect();
            let id = if let Some(&existing) = map.get(&key) {
                existing
            } else {
                let next = counts.len();
                map.insert(key, next);
                counts.push(0);
                next
            };
            *gid_cell = id;
            counts[id] += 1;
        }
        let g = counts.len();
        let g_min = counts.iter().copied().min().unwrap_or(0) as f64;
        let g_max = counts.iter().copied().max().unwrap_or(0) as f64;
        let g_avg = if g > 0 { (n as f64) / (g as f64) } else { 0.0 };
        n_groups.push(g);
        group_stats.push((g_min, g_avg, g_max));
    }

    // Partition observations by top-level cluster (level 0)
    let g0 = n_groups[0];
    let mut cluster_obs: Vec<Vec<usize>> = vec![Vec::new(); g0];
    for (i, &cid) in global_gid[0].iter().enumerate() {
        cluster_obs[cid].push(i);
    }

    let mut top_clusters = Vec::with_capacity(g0);
    for obs in cluster_obs {
        let mut local_counts = Vec::with_capacity(n_lvl);
        let mut local_ids = Vec::with_capacity(n_lvl);
        for gid_l in &global_gid {
            let mut lmap: BTreeMap<usize, usize> = BTreeMap::new();
            let mut lids = Vec::with_capacity(obs.len());
            for &oi in &obs {
                let g = gid_l[oi];
                let lid = if let Some(&ex) = lmap.get(&g) {
                    ex
                } else {
                    let next = lmap.len();
                    lmap.insert(g, next);
                    next
                };
                lids.push(lid);
            }
            local_counts.push(lmap.len());
            local_ids.push(lids);
        }
        top_clusters.push(TopCluster {
            obs,
            local_counts,
            local_ids,
        });
    }

    Ok(Hierarchy {
        n_groups,
        group_stats,
        top_clusters,
        crossed: false,
    })
}

/// Expand a hierarchy by integer observation-level frequency weights `fw`, returning the expanded
/// `Hierarchy` and `orig_of_exp` mapping each expanded row index back to its kept-sample index.
fn expand_hierarchy_by_fw(h: &Hierarchy, fw: &[usize]) -> (Hierarchy, Vec<usize>) {
    let n_levels = h.n_groups.len();
    let n_orig = fw.len();
    let mut orig_start = vec![0usize; n_orig];
    let mut orig_of_exp = Vec::new();
    for (i, &wi) in fw.iter().enumerate() {
        orig_start[i] = orig_of_exp.len();
        for _ in 0..wi {
            orig_of_exp.push(i);
        }
    }
    let mut top_clusters = Vec::with_capacity(h.top_clusters.len());
    let mut lvl_counts_all: Vec<Vec<usize>> = vec![Vec::new(); n_levels];
    for cl in &h.top_clusters {
        let mut obs = Vec::new();
        let mut local_ids: Vec<Vec<usize>> = vec![Vec::new(); n_levels];
        let mut local_cnts: Vec<Vec<usize>> = (0..n_levels)
            .map(|l| vec![0usize; cl.local_counts[l]])
            .collect();
        for (k, &orig_i) in cl.obs.iter().enumerate() {
            let wi = fw[orig_i];
            let base = orig_start[orig_i];
            for rep in 0..wi {
                obs.push(base + rep);
                for l in 0..n_levels {
                    let lid = cl.local_ids[l][k];
                    local_ids[l].push(lid);
                    local_cnts[l][lid] += 1;
                }
            }
        }
        for l in 0..n_levels {
            lvl_counts_all[l].extend(local_cnts[l].iter().copied());
        }
        top_clusters.push(TopCluster {
            obs,
            local_counts: cl.local_counts.clone(),
            local_ids,
        });
    }
    let mut group_stats = Vec::with_capacity(n_levels);
    for counts in &lvl_counts_all {
        let ng = counts.len().max(1);
        let mn = counts.iter().copied().min().unwrap_or(0) as f64;
        let mx = counts.iter().copied().max().unwrap_or(0) as f64;
        let avg = (counts.iter().sum::<usize>() as f64) / (ng as f64);
        group_stats.push((mn, avg, mx));
    }
    (
        Hierarchy {
            n_groups: h.n_groups.clone(),
            group_stats,
            top_clusters,
            crossed: h.crossed,
        },
        orig_of_exp,
    )
}

/// Compute weighted `(min, avg, max)` group sizes per hierarchy level (used for `[fw]` in `meglm`).
fn weighted_hierarchy_group_stats(h: &Hierarchy, w: &[f64]) -> Vec<(f64, f64, f64)> {
    let n_levels = h.n_groups.len();
    let mut lvl_sums: Vec<Vec<f64>> = vec![Vec::new(); n_levels];
    for cl in &h.top_clusters {
        let mut local_sums: Vec<Vec<f64>> = (0..n_levels)
            .map(|l| vec![0.0; cl.local_counts[l]])
            .collect();
        for (k, &obs_i) in cl.obs.iter().enumerate() {
            let wi = w[obs_i];
            for l in 0..n_levels {
                local_sums[l][cl.local_ids[l][k]] += wi;
            }
        }
        for l in 0..n_levels {
            lvl_sums[l].extend(local_sums[l].iter().copied());
        }
    }
    let mut out = Vec::with_capacity(n_levels);
    for sums in &lvl_sums {
        if sums.is_empty() {
            out.push((0.0, 0.0, 0.0));
        } else {
            let mn = sums.iter().copied().fold(f64::INFINITY, f64::min);
            let mx = sums.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let avg = sums.iter().sum::<f64>() / (sums.len() as f64);
            out.push((mn, avg, mx));
        }
    }
    out
}

/// Validate AR(1) residual time values: every value must be integer-valued and unique within each
/// lowest-level AR(1) group (`r(459)` otherwise, matching Stata `mixed, residuals(ar 1, t())`).
fn validate_ar1_times(
    h: &Hierarchy,
    ar1_time: &[f64],
    ar1_lvl: Option<usize>,
) -> Result<(), SessionError> {
    for cl in &h.top_clusters {
        let n_sub = ar1_lvl.map_or(1, |ll| cl.local_counts[ll]);
        let mut seen: Vec<BTreeSet<i64>> = vec![BTreeSet::new(); n_sub];
        for (k, &obs_i) in cl.obs.iter().enumerate() {
            let tv = ar1_time[obs_i];
            let tr = tv.round();
            if !tv.is_finite() || (tv - tr).abs() > 1e-9 {
                return Err(SessionError::runtime(
                    459,
                    "time variable in residuals(ar 1, t()) must contain integer values",
                ));
            }
            let sub_id = ar1_lvl.map_or(0, |ll| cl.local_ids[ll][k]);
            if !seen[sub_id].insert(tr as i64) {
                return Err(SessionError::runtime(
                    459,
                    "repeated time values within panel",
                ));
            }
        }
    }
    Ok(())
}

/// Standardization transform applied to a single random-effects level's design matrix `Z_l`.
///
/// For `Unstructured` levels containing `_cons`, slopes are centered and scaled so
/// `Z_std = Z_orig * A` where `A = inv_matrix()`, giving exact reparameterization
/// `u_orig = A * u_std` and `Sigma_orig = A * Sigma_std * A'` (making e.g. `|| id: year, cov(un)`
/// numerically identical to centered `age`). All other structures use pure diagonal scaling.
#[derive(Clone)]
struct ReLevelTransform {
    scales: Vec<f64>,
    cons_col: Option<usize>,
    means: Vec<f64>,
}

impl ReLevelTransform {
    /// Return row-major `q x q` matrix `A` such that `Z_orig * A = Z_std`, `u_orig = A * u_std`,
    /// and `Sigma_orig = A * Sigma_std * A'`.
    fn inv_matrix(&self) -> Vec<f64> {
        let q = self.scales.len();
        let mut a = vec![0.0; q * q];
        for d in 0..q {
            a[d * q + d] = 1.0 / self.scales[d];
        }
        if let Some(c) = self.cons_col {
            for d in 0..q {
                if d != c {
                    a[c * q + d] = -self.means[d] / self.scales[d];
                }
            }
        }
        a
    }
}

/// Scale (and, for `Unstructured` with `_cons`, center) random-effect design matrices `Z_l`
/// so random slopes on large or uncentered scales (e.g. `1000 * x1` or `year = 2001..2008`)
/// stay well-conditioned O(1) during optimization.
fn scale_re_levels(
    level_designs: &mut [MixedLevelDesign],
    w: &[f64],
    n: usize,
) -> Vec<ReLevelTransform> {
    let w_sum: f64 = w.iter().copied().sum::<f64>().max(1e-30);
    let mut all_transforms = Vec::with_capacity(level_designs.len());
    for ld in level_designs.iter_mut() {
        let q = ld.q;
        if q == 0 || n == 0 {
            all_transforms.push(ReLevelTransform {
                scales: Vec::new(),
                cons_col: None,
                means: Vec::new(),
            });
            continue;
        }
        let mut scales = vec![1.0; q];
        let mut means = vec![0.0; q];
        let mut cons_col = None;
        match ld.cov {
            ReCovType::Unstructured => {
                let c_opt = if q >= 2 {
                    ld.re_var_names.iter().position(|s| s == "_cons")
                } else {
                    None
                };
                cons_col = c_opt;
                for d in 0..q {
                    if Some(d) == c_opt || ld.re_var_names[d] == "_cons" {
                        continue;
                    }
                    if c_opt.is_some() {
                        let mut sum_z = 0.0;
                        for (i, &wi) in w.iter().enumerate().take(n) {
                            sum_z += wi * ld.z_mat[i * q + d];
                        }
                        let mean_d = sum_z / w_sum;
                        let mut ss_c = 0.0;
                        for (i, &wi) in w.iter().enumerate().take(n) {
                            let dv = ld.z_mat[i * q + d] - mean_d;
                            ss_c += wi * dv * dv;
                        }
                        let sd_d = (ss_c / w_sum).sqrt();
                        if mean_d.is_finite() && sd_d.is_finite() && sd_d > 1e-12 {
                            means[d] = mean_d;
                            scales[d] = sd_d;
                            continue;
                        }
                    }
                    let mut ss = 0.0;
                    for (i, &wi) in w.iter().enumerate().take(n) {
                        let v = ld.z_mat[i * q + d];
                        ss += wi * v * v;
                    }
                    let rms = (ss / w_sum).sqrt();
                    if rms.is_finite() && rms > 1e-12 {
                        scales[d] = rms;
                    }
                }
            }
            ReCovType::Independent => {
                for (d, scale_d) in scales.iter_mut().enumerate().take(q) {
                    if ld.re_var_names[d] == "_cons" {
                        continue;
                    }
                    let mut ss = 0.0;
                    for (i, &wi) in w.iter().enumerate().take(n) {
                        let v = ld.z_mat[i * q + d];
                        ss += wi * v * v;
                    }
                    let rms = (ss / w_sum).sqrt();
                    if rms.is_finite() && rms > 1e-12 {
                        *scale_d = rms;
                    }
                }
            }
            ReCovType::Identity | ReCovType::Exchangeable => {
                let all_cons = ld.re_var_names.iter().all(|s| s == "_cons");
                if !all_cons {
                    let mut ss = 0.0;
                    for (i, &wi) in w.iter().enumerate().take(n) {
                        for d in 0..q {
                            let v = ld.z_mat[i * q + d];
                            ss += wi * v * v;
                        }
                    }
                    let rms = (ss / (w_sum * q as f64)).sqrt();
                    if rms.is_finite() && rms > 1e-12 {
                        scales.fill(rms);
                    }
                }
            }
        }
        for i in 0..n {
            for d in 0..q {
                ld.z_mat[i * q + d] = (ld.z_mat[i * q + d] - means[d]) / scales[d];
            }
        }
        all_transforms.push(ReLevelTransform {
            scales,
            cons_col,
            means,
        });
    }
    all_transforms
}

/// Convert one level's optimization RE parameters `phi_std` (using log-Cholesky for
/// `Unstructured`) back to original `(Z, y)`-coordinate Stata `(lns, atr)` parameters.
/// Uses the Cauchy-Binet identity `atanh(rho) = asinh(Sigma_ij / sqrt(sum_{a<b} (B_ia B_jb - B_ib B_ja)^2))`
/// so extreme correlations (e.g. `year = 2001..2008`, `rho ~ -0.9999998`) keep full `f64` precision.
fn unscale_re_level_to_stata(
    cov: ReCovType,
    q: usize,
    transform: &ReLevelTransform,
    phi_std: &[f64],
    y_scale: f64,
) -> Vec<f64> {
    let np = cov.n_params(q);
    if np == 0 {
        return Vec::new();
    }
    let ln_y = y_scale.ln();
    match cov {
        ReCovType::Independent => (0..q)
            .map(|d| phi_std[d] - transform.scales[d].ln() + ln_y)
            .collect(),
        ReCovType::Identity => vec![phi_std[0] - transform.scales[0].ln() + ln_y],
        ReCovType::Exchangeable => {
            let mut out = phi_std.to_vec();
            out[0] = phi_std[0] - transform.scales[0].ln() + ln_y;
            out
        }
        ReCovType::Unstructured => {
            let l_std = build_re_cholesky_opt(ReCovType::Unstructured, q, phi_std)
                .unwrap_or_else(|| vec![0.0; q * q]);
            let a_mat = transform.inv_matrix();
            // Compute covariance and `atr` at `y_scale = 1.0`, then add `ln(y_scale)` to log-SDs
            // so arbitrary outcome magnitudes (`1e-100 .. 1e+100`) never overflow or underflow.
            let b_mat = matmul(&a_mat, &l_std, q, q, q);
            let mut sig = vec![0.0; q * q];
            for i in 0..q {
                for j in i..q {
                    let mut acc = 0.0;
                    for k in 0..q {
                        acc += b_mat[i * q + k] * b_mat[j * q + k];
                    }
                    sig[i * q + j] = acc;
                    sig[j * q + i] = acc;
                }
            }
            let mut out = vec![0.0; np];
            for i in 0..q {
                out[i] = 0.5 * sig[i * q + i].max(1e-300).ln() + ln_y;
            }
            let mut idx = q;
            for i in 0..q {
                for j in (i + 1)..q {
                    let mut det_sq = 0.0;
                    for a in 0..q {
                        for b in (a + 1)..q {
                            let minor = b_mat[i * q + a] * b_mat[j * q + b]
                                - b_mat[i * q + b] * b_mat[j * q + a];
                            det_sq += minor * minor;
                        }
                    }
                    let d_ij = det_sq.sqrt();
                    let atr = if d_ij > 0.0 && d_ij.is_finite() {
                        (sig[i * q + j] / d_ij).asinh()
                    } else {
                        let denom = (sig[i * q + i] * sig[j * q + j]).max(1e-300).sqrt();
                        (sig[i * q + j] / denom)
                            .clamp(-1.0 + 1e-15, 1.0 - 1e-15)
                            .atanh()
                    };
                    out[idx] = atr;
                    idx += 1;
                }
            }
            out
        }
    }
}

/// Apply `V <- J V J'` in-place for a disjoint square parameter block `start..start+blk` of a
/// `p x p` symmetric covariance matrix `V`, where `j_mat` is `blk x blk` row-major.
fn transform_vce_block(v: &mut [f64], p: usize, start: usize, j_mat: &[f64], blk: usize) {
    if blk == 0 {
        return;
    }
    // Left multiply rows `start..start+blk` by `J`: `tmp[a, col] = sum_k J[a, k] * V[start+k, col]`
    let mut tmp = vec![0.0; blk * p];
    for a in 0..blk {
        for col in 0..p {
            let mut acc = 0.0;
            for k in 0..blk {
                acc += j_mat[a * blk + k] * v[(start + k) * p + col];
            }
            tmp[a * p + col] = acc;
        }
    }
    for a in 0..blk {
        for col in 0..p {
            v[(start + a) * p + col] = tmp[a * p + col];
        }
    }
    // Right multiply cols `start..start+blk` by `J'`: `new[row, b] = sum_k V[row, start+k] * J[b, k]`
    let mut tmp_c = vec![0.0; p * blk];
    for row in 0..p {
        for b in 0..blk {
            let mut acc = 0.0;
            for k in 0..blk {
                acc += v[row * p + (start + k)] * j_mat[b * blk + k];
            }
            tmp_c[row * blk + b] = acc;
        }
    }
    for row in 0..p {
        for b in 0..blk {
            v[row * p + (start + b)] = tmp_c[row * blk + b];
        }
    }
    symmetrize(v, p);
}

/// Convert all levels' optimization RE parameters `phi_re` to original `(Z, y)`-coordinate Stata
/// `(lns, atr)` parameters AND apply the exact block Jacobian to covariance matrix `v` (at offset
/// `re_start` inside a `p x p` VCE).
#[allow(clippy::too_many_arguments)]
fn unscale_re_params_and_vce(
    level_designs: &[MixedLevelDesign],
    transforms: &[ReLevelTransform],
    phi_re: &[f64],
    v: &mut [f64],
    p: usize,
    re_start: usize,
    y_scale: f64,
    lns_ref_std: f64,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(phi_re.len());
    let mut off = 0usize;
    for (ld, tr) in level_designs.iter().zip(transforms.iter()) {
        let np = ld.cov.n_params(ld.q);
        let slice = &phi_re[off..off + np];
        let theta_orig = unscale_re_level_to_stata(ld.cov, ld.q, tr, slice, y_scale);
        out.extend_from_slice(&theta_orig);
        if ld.cov == ReCovType::Unstructured && np > 0 {
            let chol_diag_zero: Vec<bool> = (0..ld.q)
                .map(|k| v[(re_start + off + k) * p + (re_start + off + k)] == 0.0)
                .collect();
            let tr_id = ReLevelTransform {
                scales: vec![1.0; ld.q],
                cons_col: None,
                means: vec![0.0; ld.q],
            };
            let theta_std = unscale_re_level_to_stata(ld.cov, ld.q, &tr_id, slice, 1.0);
            let ln_y = y_scale.ln();
            let sd_orig_zero: Vec<bool> = (0..ld.q)
                .map(|i| theta_orig[i] - (lns_ref_std + ln_y) + tr.scales[i].ln() <= -6.0)
                .collect();
            let mut j_mat = vec![0.0; np * np];
            let mut pp = slice.to_vec();
            let mut pm = slice.to_vec();
            let sd_scale = slice
                .iter()
                .take(ld.q)
                .map(|v| v.clamp(-300.0, 300.0).exp())
                .fold(0.0_f64, f64::max)
                .max(1e-30);
            for k in 0..np {
                let base = if k < ld.q { 1.0 } else { sd_scale };
                let h = 1e-6 * slice[k].abs().max(base);
                pp[k] = slice[k] + h;
                pm[k] = slice[k] - h;
                let fp = unscale_re_level_to_stata(ld.cov, ld.q, tr, &pp, y_scale);
                let fm = unscale_re_level_to_stata(ld.cov, ld.q, tr, &pm, y_scale);
                pp[k] = slice[k];
                pm[k] = slice[k];
                let inv2h = 0.5 / h;
                for r in 0..np {
                    j_mat[r * np + k] = (fp[r] - fm[r]) * inv2h;
                }
            }
            transform_vce_block(v, p, re_start + off, &j_mat, np);
            // When a correlation reaches the |rho| -> 1 boundary in standardized (centered)
            // coordinates (or an attached marginal SD collapsed), the Cholesky diagonal carrying
            // the 1/L_jj variance term is singular/zeroed. Zero that `atr` row & column so it
            // displays `.` instead of spurious finite precision, while keeping interior uncentered
            // fits (e.g. calendar `year` where |atr_orig| > 6 despite interior |atr_std|) intact.
            let mut pair_idx = ld.q;
            for i in 0..ld.q {
                for j in (i + 1)..ld.q {
                    let atr_std_abs = theta_std[pair_idx].abs();
                    let masked_diag_affects_atr = (0..ld.q)
                        .any(|k| chol_diag_zero[k] && j_mat[pair_idx * np + k].abs() >= 1e-2);
                    let lns_i_zero = v[(re_start + off + i) * p + (re_start + off + i)] == 0.0;
                    let lns_j_zero = v[(re_start + off + j) * p + (re_start + off + j)] == 0.0;
                    if atr_std_abs >= 6.0
                        || masked_diag_affects_atr
                        || sd_orig_zero[i]
                        || sd_orig_zero[j]
                        || lns_i_zero
                        || lns_j_zero
                    {
                        let col = re_start + off + pair_idx;
                        for r in 0..p {
                            v[col * p + r] = 0.0;
                            v[r * p + col] = 0.0;
                        }
                    }
                    pair_idx += 1;
                }
            }
        }
        off += np;
    }
    out
}

/// Parse `residuals(independent)` or `residuals(ar 1, t(varname))` of `mixed` and `xtmixed`.
/// Returns `Ok(None)` for independent, `Ok(Some(time_var))` for `ar 1`.
fn parse_mixed_residuals(
    session: &StataSession,
    cmd: &str,
    raw: &str,
) -> Result<Option<String>, SessionError> {
    let raw = raw.trim();
    let invalid = |rc| SessionError::runtime(rc, format!("invalid residuals({raw})"));
    let not_implemented =
        || SessionError::not_implemented(format!("{cmd}: residuals({raw}) is not yet implemented"));
    let (head, options) = split_options(raw);
    // An `if`, an `in`, a `using`, a weight or a `= exp` comes before all other errors.
    let mut words = head.split(|c: char| c.is_whitespace() || c == '(');
    if words.any(|word| matches!(word, "if" | "in" | "using"))
        || head.contains('[')
        || head.find('=').is_some_and(|at| at > 0)
    {
        return Err(invalid(101));
    }
    // Only a last comma without anything behind it may follow the options.
    let options = options.trim_end();
    let options = options.strip_suffix(',').unwrap_or(options);
    if options.contains(',') {
        return Err(invalid(198));
    }
    let letters = head.find(|c: char| !c.is_ascii_alphabetic());
    let (name, order) = head.split_at(letters.unwrap_or(head.len()));
    if order.starts_with(|c: char| !c.is_ascii_digit() && !c.is_whitespace()) {
        return Err(invalid(198));
    }
    let order = order.trim();
    let mut lags = 1;
    if name == "ar" {
        // The order is 1 by default, and a whole number.
        let whole = order.bytes().all(|b| b.is_ascii_digit());
        lags = match order.parse::<usize>() {
            _ if order.contains(char::is_whitespace) => return Err(invalid(198)),
            Ok(0) => return Err(invalid(198)),
            Ok(k) => k,
            Err(_) if order.parse::<i64>().is_ok() => return Err(invalid(198)),
            Err(_) if order.is_empty() => 1,
            Err(_) if whole => usize::MAX,
            Err(_) => return Err(invalid(7)),
        };
    } else if !name.is_empty() && !abbrev(name, "independent", 3) {
        let others = "banded exchangeable exponential ma toeplitz unstructured";
        let known = others.split(' ').any(|other| abbrev(name, other, 2));
        return Err(if known {
            not_implemented()
        } else {
            invalid(198)
        });
    } else if !order.is_empty() {
        return Err(invalid(198));
    }
    let mut time = None;
    let tokens = split_option_tokens(options);
    for (i, token) in tokens.iter().enumerate() {
        let repeated = tokens[i + 1..].iter().any(|t| t.name == token.name);
        match (token.name.as_str(), token.arg.as_deref().map(str::trim)) {
            _ if repeated => return Err(invalid(if cmd == "mixed" { 184 } else { 198 })),
            ("by", Some("")) => {}
            ("t", Some("")) if name != "ar" => {}
            ("t", Some("")) => {
                return Err(SessionError::syntax("t() requires a time variable"));
            }
            ("t", Some(arg)) => {
                let mut names = crate::commands::resolve_varlist(session.dataset(), arg, false)?;
                if names.len() != 1 {
                    return Err(SessionError::runtime(
                        103,
                        "t(): too many variables specified",
                    ));
                }
                time = names.pop();
            }
            ("by", Some(_)) => return Err(not_implemented()),
            _ => return Err(invalid(if cmd == "mixed" { 184 } else { 198 })),
        }
    }
    if name != "ar" {
        return Ok(None);
    }
    let missing = || SessionError::runtime(198, "residuals(ar 1) requires option t(varname)");
    let time = time.ok_or_else(missing)?;
    match lags {
        1 => Ok(Some(time)),
        k if k >= session.dataset().n_obs() => Err(SessionError::runtime(
            459,
            "insufficient observations for the order of residuals(ar)",
        )),
        _ => Err(not_implemented()),
    }
}

/// Build lower-triangular Cholesky factor `L` (`q x q`, row-major) from optimization parameters
/// `phi`: identical to [`build_re_cholesky`] except `Unstructured` uses an unconstrained
/// log-Cholesky parameterization (`phi[0..q] = ln(L_ii)`, `phi[q..] = L_ij` for `i > j`) which
/// maps `R^{q(q+1)/2}` diffeomorphically onto all SPD covariance matrices with zero non-PSD walls.
fn build_re_cholesky_opt(cov: ReCovType, q: usize, phi: &[f64]) -> Option<Vec<f64>> {
    if q == 0 {
        return Some(Vec::new());
    }
    if cov == ReCovType::Unstructured {
        let mut l_mat = vec![0.0; q * q];
        for i in 0..q {
            l_mat[i * q + i] = phi[i].clamp(-300.0, 300.0).exp();
        }
        let mut idx = q;
        for i in 1..q {
            for j in 0..i {
                l_mat[i * q + j] = phi[idx].clamp(-1e100, 1e100);
                idx += 1;
            }
        }
        return Some(l_mat);
    }
    build_re_cholesky(cov, q, phi)
}

/// Build lower-triangular Cholesky factor `L` (`q x q`, row-major) from Stata unconstrained RE
/// parameters `theta` (`lns`, `atr`) for covariance structure `cov`. Returns `None` if `Sigma`
/// is not strictly positive definite.
fn build_re_cholesky(cov: ReCovType, q: usize, theta: &[f64]) -> Option<Vec<f64>> {
    if q == 0 {
        return Some(Vec::new());
    }
    let mut l_mat = vec![0.0; q * q];
    match cov {
        ReCovType::Independent => {
            for k in 0..q {
                let s = theta[k].clamp(-300.0, 300.0).exp();
                l_mat[k * q + k] = s;
            }
            Some(l_mat)
        }
        ReCovType::Identity => {
            let s = theta[0].clamp(-300.0, 300.0).exp();
            for k in 0..q {
                l_mat[k * q + k] = s;
            }
            Some(l_mat)
        }
        ReCovType::Exchangeable => {
            let s = theta[0].clamp(-300.0, 300.0).exp();
            let var = s * s;
            if q == 1 {
                l_mat[0] = s;
                return Some(l_mat);
            }
            let rho = theta[1].clamp(-10.0, 10.0).tanh();
            let min_rho = -1.0 / ((q - 1) as f64) + 1e-9;
            if rho <= min_rho || rho >= 1.0 - 1e-12 {
                return None;
            }
            let mut sig = vec![var * rho; q * q];
            for k in 0..q {
                sig[k * q + k] = var;
            }
            cholesky_lower(&sig, q)
        }
        ReCovType::Unstructured => {
            let sds: Vec<f64> = theta
                .iter()
                .take(q)
                .map(|t| t.clamp(-300.0, 300.0).exp())
                .collect();
            let mut sig = vec![0.0; q * q];
            for k in 0..q {
                sig[k * q + k] = sds[k] * sds[k];
            }
            let mut idx = q;
            for i in 0..q {
                for j in (i + 1)..q {
                    let rho = theta[idx].clamp(-12.0, 12.0).tanh();
                    idx += 1;
                    let c = sds[i] * sds[j] * rho;
                    sig[i * q + j] = c;
                    sig[j * q + i] = c;
                }
            }
            cholesky_lower(&sig, q)
        }
    }
}

/// Matrices from this order on are factored and inverted row by row ([`factor_upper`],
/// [`solve_identity`]), smaller ones element by element. The bits are the same.
const WIDE_MIN: usize = 16;

/// Subtract `factor(r) * rows[r * stride..]` from `dst` for `r` in `range`, one row after the other.
#[inline(always)]
fn subtract_rows(
    dst: &mut [f64],
    range: std::ops::Range<usize>,
    rows: &[f64],
    stride: usize,
    factor: impl Fn(usize) -> f64,
) {
    let len = dst.len();
    let row = |r: usize| &rows[r * stride..r * stride + len];
    let mut next = range.start;
    // Eight rows per pass over `dst`: it is read and written once, and the order stays.
    while next + 8 <= range.end {
        let block: [&[f64]; 8] = std::array::from_fn(|r| row(next + r));
        let f: [f64; 8] = std::array::from_fn(|r| factor(next + r));
        for (j, d) in dst.iter_mut().enumerate() {
            let mut left = *d;
            for r in 0..8 {
                left -= f[r] * block[r][j];
            }
            *d = left;
        }
        next += 8;
    }
    for r in next..range.end {
        let f = factor(r);
        for (d, &v) in dst.iter_mut().zip(row(r)) {
            *d -= f * v;
        }
    }
}

/// Cholesky factorization `M = U'U` of the symmetric matrix in the upper triangle of `m`, which has
/// `n` rows of `width >= n` elements: `U` replaces `M`, and the columns `C` behind it become
/// `U'^{-1} C`. False if `M` is not positive definite.
///
/// Element `(i, j)` subtracts `u[k][i] * u[k][j]` for ascending `k`, like the loop of dot products in
/// [`cholesky_lower`], so the bits are the same. Whole rows at a time, they need no waiting for the
/// last sum, and the compiler vectorizes them.
fn factor_upper(m: &mut [f64], n: usize, width: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    if n >= WIDE_MIN && std::is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        fn wide(m: &mut [f64], n: usize, width: usize) -> bool {
            factor_upper_rows(m, n, width)
        }
        // SAFETY: the processor has AVX2.
        return unsafe { wide(m, n, width) };
    }
    factor_upper_rows(m, n, width)
}

#[inline(always)]
fn factor_upper_rows(m: &mut [f64], n: usize, width: usize) -> bool {
    // The rows of a block and the row they are subtracted from stay in the cache.
    const BLOCK: usize = 32;
    for first in (0..n).step_by(BLOCK) {
        let end = (first + BLOCK).min(n);
        for i in first..n {
            let (above, rest) = m.split_at_mut(i * width);
            let row = &mut rest[i..width];
            if first < i {
                let above = &above[i..];
                subtract_rows(row, first..end.min(i), above, width, |k| above[k * width]);
            }
            if i < end {
                if !row[0].is_finite() || row[0] <= 0.0 {
                    return false;
                }
                let pivot = row[0].sqrt();
                row[0] = pivot;
                for v in &mut row[1..] {
                    *v /= pivot;
                }
            }
        }
    }
    true
}

/// Factor `M = U'U`, the symmetric matrix of order `n` in the upper triangle of `m`: `c` becomes
/// `U'^{-1} c`, and the result is `log|M|`.  `None` if `M` is not positive definite.
fn factor_and_solve(m: &[f64], n: usize, c: &mut [f64], wide: &mut Vec<f64>) -> Option<f64> {
    let p = c.len() / n;
    wide.clear();
    for (m_row, c_row) in m.chunks_exact(n).zip(c.chunks_exact(p)) {
        wide.extend_from_slice(m_row);
        wide.extend_from_slice(c_row);
    }
    if !factor_upper(wide, n, n + p) {
        return None;
    }
    let mut log_sum = 0.0;
    let rows = wide.chunks_exact(n + p).zip(c.chunks_exact_mut(p));
    for (i, (row, c_row)) in rows.enumerate() {
        log_sum += row[i].ln();
        c_row.copy_from_slice(&row[n..]);
    }
    Some(2.0 * log_sum)
}

/// `x = (L L')^{-1}` for a lower-triangular `L`, with the bits of one [`cholesky_solve`] per column.
fn solve_identity(l: &[f64], dim: usize, x: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        fn wide(l: &[f64], dim: usize, x: &mut [f64]) {
            solve_identity_rows(l, dim, x);
        }
        // SAFETY: the processor has AVX2.
        return unsafe { wide(l, dim, x) };
    }
    solve_identity_rows(l, dim, x);
}

#[inline(always)]
fn solve_identity_rows(l: &[f64], dim: usize, x: &mut [f64]) {
    for i in 0..dim {
        let (above, rest) = x.split_at_mut(i * dim);
        // The solution of column `c` is zero above row `c`.
        let row = &mut rest[..=i];
        row[i] = 1.0;
        subtract_rows(row, 0..i, above, dim, |j| l[i * dim + j]);
        for v in row {
            *v /= l[i * dim + i];
        }
    }
    for i in (0..dim).rev() {
        let (rest, below) = x.split_at_mut((i + 1) * dim);
        let row = &mut rest[i * dim..];
        let rows = 0..dim - 1 - i;
        subtract_rows(row, rows, below, dim, |r| l[(i + 1 + r) * dim + i]);
        for v in row {
            *v /= l[i * dim + i];
        }
    }
}

/// Exact lower-triangular Cholesky factorization `A = L L'` (`dim x dim`), returning `None` if not SPD.
pub(super) fn cholesky_lower(a: &[f64], dim: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; dim * dim];
    if dim >= WIDE_MIN {
        let mut u = vec![0.0; dim * dim];
        for i in 0..dim {
            for j in 0..=i {
                u[j * dim + i] = a[i * dim + j];
            }
        }
        if !factor_upper(&mut u, dim, dim) {
            return None;
        }
        for i in 0..dim {
            for j in 0..=i {
                l[i * dim + j] = u[j * dim + i];
            }
        }
        return Some(l);
    }
    for i in 0..dim {
        for j in 0..=i {
            let mut sum = a[i * dim + j];
            for k in 0..j {
                sum -= l[i * dim + k] * l[j * dim + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return None;
                }
                l[i * dim + j] = sum.sqrt();
            } else {
                l[i * dim + j] = sum / l[j * dim + j];
            }
        }
    }
    Some(l)
}

/// Forward + backward Cholesky solve `L L' x = rhs` for `dim x dim` lower-triangular `L`.
fn cholesky_solve(l: &[f64], rhs: &[f64], dim: usize) -> Vec<f64> {
    let mut y = vec![0.0; dim];
    for i in 0..dim {
        let mut s = rhs[i];
        for j in 0..i {
            s -= l[i * dim + j] * y[j];
        }
        y[i] = s / l[i * dim + i];
    }
    let mut x = vec![0.0; dim];
    for i in (0..dim).rev() {
        let mut s = y[i];
        for j in (i + 1)..dim {
            s -= l[j * dim + i] * x[j];
        }
        x[i] = s / l[i * dim + i];
    }
    x
}

/// Forward Cholesky solve `L y = rhs`.
fn cholesky_solve_lower(l: &[f64], rhs: &[f64], dim: usize) -> Vec<f64> {
    let mut y = vec![0.0; dim];
    for i in 0..dim {
        let mut s = rhs[i];
        for j in 0..i {
            s -= l[i * dim + j] * y[j];
        }
        y[i] = s / l[i * dim + i];
    }
    y
}

/// Log-determinant `2 * sum_i ln(L[i,i])` of SPD matrix `A = L L'`.
fn cholesky_logdet(l: &[f64], dim: usize) -> f64 {
    let mut acc = 0.0;
    for i in 0..dim {
        acc += l[i * dim + i].ln();
    }
    2.0 * acc
}

/// Invert SPD matrix `A = L L'` given its Cholesky factor `L`.
fn cholesky_inv(l: &[f64], dim: usize) -> Vec<f64> {
    let mut inv = vec![0.0; dim * dim];
    if dim >= WIDE_MIN {
        solve_identity(l, dim, &mut inv);
        return inv;
    }
    let mut e = vec![0.0; dim];
    for c in 0..dim {
        e[c] = 1.0;
        let col = cholesky_solve(l, &e, dim);
        e[c] = 0.0;
        for r in 0..dim {
            inv[r * dim + c] = col[r];
        }
    }
    inv
}

/// Build a `1 x k` [`StataMatrix`] row vector for Stata `e(N_g)` / `e(g_min)` / `e(g_avg)` / `e(g_max)`.
/// Stata labels columns `c1`, `c2`, ...
fn row_matrix(vals: &[f64], _col_names: &[String]) -> StataMatrix {
    StataMatrix {
        rows: 1,
        cols: vals.len(),
        row_stripes: vec![(String::new(), "r1".to_string())],
        col_stripes: (1..=vals.len())
            .map(|k| (String::new(), format!("c{k}")))
            .collect(),
        values: vals
            .iter()
            .map(|&v| {
                if v.is_finite() {
                    MatrixCell::Finite(v)
                } else {
                    MatrixCell::Missing(StataMissing::Dot)
                }
            })
            .collect(),
        notes: Default::default(),
    }
}

fn try_replay_me(
    session: &mut StataSession,
    cmd: &str,
    cmd2_expected: Option<&str>,
    level: f64,
    display: DisplayOptions,
    variances: bool,
    tables: [bool; 2],
) -> Result<(), SessionError> {
    let Some(est) = session.active_estimation().cloned() else {
        return Err(SessionError::runtime(301, "last estimates not found"));
    };
    if est.cmd != cmd {
        return Err(SessionError::runtime(301, "last estimates not found"));
    }
    if let Some(expected_cmd2) = cmd2_expected
        && est.macros.get("cmd2").map(String::as_str) != Some(expected_cmd2)
    {
        return Err(SessionError::runtime(301, "last estimates not found"));
    }
    let table_cmd = cmd2_expected.unwrap_or(cmd);
    session.r_returns_mut().clear();
    est.replay_display_as(session, table_cmd, level, display)?;
    if !display.notable && session.r_returns().get_matrix("table").is_none() {
        if matches!(cmd, "mixed" | "xtmixed") {
            post_mixed_r_table(session, level, variances, tables);
        } else {
            post_meglm_r_table(session, est, level, display);
        }
    }
    Ok(())
}

fn post_meglm_r_table(
    session: &mut StataSession,
    mut synced: EstimationResult,
    level: f64,
    display: DisplayOptions,
) {
    if display.notable {
        session.r_returns_mut().clear();
        return;
    }
    if let (Some(b_mat), Some(v_mat)) = (
        session.e_returns().get_matrix("b"),
        session.e_returns().get_matrix("V"),
    ) && b_mat.rows == 1
        && b_mat.values.len() == b_mat.cols
        && v_mat.rows == b_mat.cols
        && v_mat.cols == b_mat.cols
    {
        synced.b = b_mat
            .values
            .iter()
            .map(|c| match c {
                MatrixCell::Finite(v) => *v,
                MatrixCell::Missing(_) => f64::NAN,
            })
            .collect();
        synced.v = v_mat
            .values
            .iter()
            .map(|c| match c {
                MatrixCell::Finite(v) => *v,
                MatrixCell::Missing(_) => f64::NAN,
            })
            .collect();
        synced.stripes = b_mat.col_stripes.clone();
    }
    let mut table = synced.coefficient_table_with_eform(level, display.eform);
    // Stata blanks z and p-values (`.b`) on `/` variance and cutpoint columns in `meglm`
    // `r(table)`, and uses log-scale CIs `[v * exp(-z * se / v), v * exp(+z * se / v)]`
    // for `/:var(...)` components so variance CIs stay strictly positive.
    let k = table.cols;
    if table.rows >= 8 {
        for j in 0..k {
            if let Some((eq, cname)) = table.col_stripes.get(j)
                && eq == "/"
            {
                if cname.starts_with("var(") {
                    table.values[2 * k + j] = MatrixCell::Missing(crate::session::StataMissing::B);
                    table.values[3 * k + j] = MatrixCell::Missing(crate::session::StataMissing::B);
                    let b = synced.b.get(j).copied().unwrap_or(f64::NAN);
                    let v_jj = synced.v.get(j * k + j).copied().unwrap_or(f64::NAN);
                    let crit = match table.values[7 * k + j] {
                        MatrixCell::Finite(c) if c.is_finite() => Some(c),
                        _ => None,
                    };
                    if b > 0.0
                        && b.is_finite()
                        && v_jj > 0.0
                        && v_jj.is_finite()
                        && let Some(c) = crit
                    {
                        let step = c * v_jj.sqrt() / b;
                        table.values[4 * k + j] = MatrixCell::Finite(b * (-step).exp());
                        table.values[5 * k + j] = MatrixCell::Finite(b * step.exp());
                    } else {
                        table.values[4 * k + j] =
                            MatrixCell::Missing(crate::session::StataMissing::Dot);
                        table.values[5 * k + j] =
                            MatrixCell::Missing(crate::session::StataMissing::Dot);
                    }
                } else if cname.starts_with("cut") || is_dispersion(cname) {
                    table.values[2 * k + j] = MatrixCell::Missing(crate::session::StataMissing::B);
                    table.values[3 * k + j] = MatrixCell::Missing(crate::session::StataMissing::B);
                }
            }
        }
    }
    if synced.cmd == "xtmelogit" {
        table = keep_estimation_metric(table, &synced.coefficient_table(level));
    }
    let layout = session.output_enabled().then(|| has_robust_banner(session));
    let r = session.r_returns_mut();
    r.clear();
    set_shown_table(r, table, level, layout);
    show_stored_table(session, level, Default::default());
}

/// Whether `menbreg` calls the parameter of its overdispersion `name`.
fn is_dispersion(name: &str) -> bool {
    matches!(name, "lnalpha" | "lndelta")
}

/// What a displayed parameter of a mixed model is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ShownKind {
    /// A coefficient, as it is in `e(b)`.
    Fixed,
    /// A cutpoint or a dispersion, as it is in `e(b)` and without a test.
    Cutpoint,
    /// A standard deviation or a variance.
    Scale,
    /// Tested like a coefficient, with an interval in its own metric.
    Tested,
    /// Tested like a coefficient, with an interval on the scale of its hyperbolic arctangent.
    Correlation,
}

/// One displayed parameter of a mixed model and its derivatives by elements of `e(b)`.
struct ShownParam {
    stripe: (String, String),
    kind: ShownKind,
    value: f64,
    by: Vec<(usize, f64)>,
}

impl ShownParam {
    fn new(eq: &str, name: &str, kind: ShownKind, value: f64, by: Vec<(usize, f64)>) -> Self {
        let stripe = (eq.to_string(), name.to_string());
        Self {
            stripe,
            kind,
            value,
            by,
        }
    }

    fn is_random_effect(&self) -> bool {
        !matches!(self.kind, ShownKind::Fixed | ShownKind::Cutpoint)
    }
}

/// Whose rules the displayed parameters follow.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ShownFor {
    /// The table of `mixed` itself.
    Fit,
    /// `estat sd` after `mixed` and `xtmelogit`.
    Mixed,
    /// `estat sd` after `meglm` and its family.
    Meglm,
}

/// How `mixed` names the effects that share the parameter `word` (`var`, `sd`) in its own table.
/// Two effects go by their full names if the label is a valid column name: at most 32 characters
/// after its last time-series or factor operator, any number with an interaction. With longer names
/// `mixed` itself ends in r(198) in Stata, with the first name alone in `r(table)`. More effects
/// are shortened to eight characters that no other variable of the dataset is shortened to.
fn shared_effects_label(session: &StataSession, word: &str, effects: &[&str]) -> String {
    if let [first, second] = effects {
        let both = format!("{first} {second})");
        let label = format!("{word}({both}");
        let name = label.rsplit('.').next().unwrap_or(&label);
        return if name.len() <= 32 || label.contains('#') {
            both
        } else {
            format!("{first})")
        };
    }
    let variables = session.dataset().variables().iter();
    let variables: Vec<String> = variables.map(|v| v.name.clone()).collect();
    let short = |name: &&str| super::estout::abbrev_row_label(name, 8, true, &variables);
    let short: Vec<String> = effects.iter().map(short).collect();
    let all = short.join(" ");
    if all.len() <= 20 {
        return format!("{all})");
    }
    format!("{}..{})(1)", short[0], short[short.len() - 1])
}

/// A random effect as `mixed` names it in the results: `0b.d#c.x` is `0.d#x`.
fn shown_effect_name(effect: &str) -> String {
    let part = |term: &str| {
        let term = term
            .strip_prefix("c.")
            .or_else(|| term.strip_prefix('c').filter(|t| t.contains('.')))
            .unwrap_or(term);
        match term.split_once('.') {
            Some((level, var)) if level.starts_with(|c: char| c.is_ascii_digit()) => {
                format!("{}.{var}", level.trim_end_matches(['b', 'n']))
            }
            _ => term.to_string(),
        }
    };
    effect.split('#').map(part).collect::<Vec<_>>().join("#")
}

/// The parameters of the mixed model in `e()` as Stata displays them: fixed effects as they are,
/// random-effects parameters as standard deviations and correlations, or as `variances` and
/// covariances.
fn shown_params(
    session: &StataSession,
    variances: bool,
    shown_for: ShownFor,
) -> Option<Vec<ShownParam>> {
    let e = session.e_returns();
    let b = e.get_matrix("b")?;
    let value = |j: usize| match b.values.get(j) {
        Some(MatrixCell::Finite(v)) => *v,
        _ => f64::NAN,
    };
    let find = |eq: &str, name: &str| b.col_stripes.iter().position(|(q, n)| q == eq && n == name);
    let words = |name: &str| e.get_macro(name).unwrap_or("").split_whitespace();
    let fit = shown_for == ShownFor::Fit;

    // The random-effects equations by their number `<level>_<equation>`: group variable,
    // whether the effects share one variance, and the effects.
    let groups: Vec<&str> = words("ivars").collect();
    let types: Vec<&str> = words("vartypes").collect();
    let effects: Vec<&str> = words("revars").collect();
    let mut equations: BTreeMap<String, (&str, bool, &[&str])> = BTreeMap::new();
    let (mut level, mut equation, mut start) = (0, 0, 0);
    for (i, (group, dim)) in groups.iter().zip(words("redim")).enumerate() {
        if i > 0 && groups[i - 1] == *group {
            equation += 1;
        } else {
            (level, equation) = (level + 1, 1);
        }
        let end = start + dim.parse::<usize>().ok()?;
        let shared = matches!(types.get(i), Some(&("Identity" | "Exchangeable")));
        let named = effects.get(start..end)?;
        equations.insert(format!("{level}_{equation}"), (group, shared, named));
        start = end;
    }
    let effect_name = |effect: &str| match shown_effect_name(effect) {
        name if fit => name,
        name => name.replace("R.", "R_"),
    };
    let scale = |j: usize, group: &str, label: &str, kind: ShownKind| {
        let sd = value(j).exp();
        let (word, value, slope) = if variances {
            ("var", sd * sd, 2.0 * sd * sd)
        } else {
            ("sd", sd, sd)
        };
        let name = format!("{word}({label}");
        ShownParam::new(group, &name, kind, value, vec![(j, slope)])
    };
    let correlation = if shown_for == ShownFor::Mixed {
        ShownKind::Tested
    } else {
        ShownKind::Correlation
    };
    // The residuals of a structure other than `independent` are tested like coefficients.
    let structured = e
        .get_macro("rstructure")
        .is_some_and(|s| !s.is_empty() && s != "independent");

    let mut out = Vec::with_capacity(b.cols);
    for (j, (eq, name)) in b.col_stripes.iter().enumerate() {
        let numbered = |prefix: &str| {
            let rest = eq.strip_prefix(prefix)?;
            let (at, _) = rest.match_indices('_').nth(1)?;
            let (group, shared, named) = equations.get(&rest[..at])?;
            Some((&rest[..at], &rest[at + 1..], *group, *shared, *named))
        };
        let shown = if eq == "lnsig_e" {
            let kind = if structured && !fit {
                ShownKind::Tested
            } else {
                ShownKind::Scale
            };
            scale(j, "Residual", "e)", kind)
        } else if eq == "r_atr1" {
            let rho = value(j).tanh();
            let by = vec![(j, 1.0 - rho * rho)];
            ShownParam::new("Residual", "rho", correlation, rho, by)
        } else if let Some((_, k, group, shared, named)) = numbered("lns") {
            let label = if shared && named.len() > 1 && fit {
                let word = if variances { "var" } else { "sd" };
                shared_effects_label(session, word, named)
            } else {
                let k = k.parse::<usize>().ok()?.checked_sub(1)?;
                format!("{})", effect_name(named.get(k)?))
            };
            scale(j, group, &label, ShownKind::Scale)
        } else if let Some((number, pair, group, shared, named)) = numbered("atr") {
            let (first, second) = pair.split_once('_')?;
            let (r, c) = (first.parse::<usize>().ok()?, second.parse::<usize>().ok()?);
            let (a, b) = if shared { (1, 1) } else { (r, c) };
            let sd_a = find(&format!("lns{number}_{a}"), "_cons")?;
            let sd_b = find(&format!("lns{number}_{b}"), "_cons")?;
            let rho = value(j).tanh();
            let slope = 1.0 - rho * rho;
            let label = if shared && named.len() > 2 && fit {
                shared_effects_label(session, "corr", named)
            } else {
                let second = if shared { r + 1 } else { c };
                let (x, y) = (named.get(r - 1)?, named.get(second - 1)?);
                format!("{},{})", effect_name(x), effect_name(y))
            };
            if variances {
                let sds = (value(sd_a) + value(sd_b)).exp();
                let cov = rho * sds;
                // Two inexact derivatives of Stata's `estat sd`: beside a residual autocorrelation
                // the one of the correlation is used, and a shared log SD counts once.
                let by = match shown_for {
                    ShownFor::Mixed if find("r_atr1", "_cons").is_some() => vec![(j, slope)],
                    ShownFor::Mixed if shared => vec![(j, slope * sds), (sd_a, cov)],
                    _ => vec![(j, slope * sds), (sd_a, cov), (sd_b, cov)],
                };
                ShownParam::new(group, &format!("cov({label}"), ShownKind::Tested, cov, by)
            } else {
                let name = format!("corr({label}");
                ShownParam::new(group, &name, correlation, rho, vec![(j, slope)])
            }
        } else if let Some(inner) = name.strip_prefix("var(").filter(|_| eq == "/") {
            let sd = value(j).max(0.0).sqrt();
            let slope = if sd > 0.0 { 0.5 / sd } else { 0.0 };
            let name = format!("sd({inner}");
            ShownParam::new(eq, &name, ShownKind::Scale, sd, vec![(j, slope)])
        } else if let Some(inner) = name.strip_prefix("cov(").filter(|_| eq == "/") {
            let (x, y) = inner.strip_suffix(')')?.split_once(',')?;
            let var_x = find("/", &format!("var({x})"))?;
            let var_y = find("/", &format!("var({y})"))?;
            let sds = (value(var_x) * value(var_y)).sqrt();
            let (mut rho, mut by) = (0.0, Vec::new());
            if sds > 0.0 {
                rho = value(j) / sds;
                let slope = |v: usize| (v, -0.5 * rho / value(v));
                by = vec![(j, 1.0 / sds), slope(var_x), slope(var_y)];
            }
            let name = format!("corr({inner}");
            ShownParam::new(eq, &name, ShownKind::Correlation, rho, by)
        } else {
            let kind = if eq == "/" && (name.starts_with("cut") || is_dispersion(name)) {
                ShownKind::Cutpoint
            } else {
                ShownKind::Fixed
            };
            ShownParam::new(eq, name, kind, value(j), vec![(j, 1.0)])
        };
        out.push(shown);
    }
    // The table of `mixed` puts the residual autocorrelation before the residual variance.
    if fit
        && let [.., scale, rho] = out.as_mut_slice()
        && rho.stripe.1 == "rho"
    {
        std::mem::swap(scale, rho);
    }
    Some(out)
}

/// The displayed parameters with their delta-method variances, as `estat sd, post` posts them.
fn shown_result(session: &StataSession, params: &[ShownParam]) -> EstimationResult {
    let e = session.e_returns();
    let v = e.get_matrix("V");
    let cov = |i: usize, j: usize| match v.and_then(|v| v.values.get(i * v.cols + j)) {
        Some(MatrixCell::Finite(x)) => *x,
        _ => 0.0,
    };
    let k = params.len();
    let mut out = vec![0.0; k * k];
    for (r, p) in params.iter().enumerate() {
        for (c, q) in params.iter().enumerate() {
            let terms = p.by.iter().flat_map(|&(i, di)| {
                let cov = &cov;
                q.by.iter().map(move |&(j, dj)| di * cov(i, j) * dj)
            });
            out[r * k + c] = terms.sum();
        }
    }
    let family = e.get_macro("family").unwrap_or(".");
    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "estat sd"),
            ("cmd2", "meglm"),
            ("family", family),
            ("properties", "b V"),
        ],
    );
    let mut scalars = BTreeMap::new();
    put(&mut scalars, "mecmd", 1.0);
    put(&mut scalars, "gsem_vers", 3.0);
    EstimationResult {
        cmd: "estat sd".to_string(),
        depvar: String::new(),
        title: String::new(),
        stripes: params.iter().map(|p| p.stripe.clone()).collect(),
        b: params.iter().map(|p| p.value).collect(),
        v: out,
        scalars,
        macros,
        extra_matrices: BTreeMap::new(),
        esample: vec![false; session.dataset().n_obs()],
        design: crate::estimation::factor::FittedDesignSpec {
            equation: String::new(),
            columns: Vec::new(),
            factor_levels: BTreeMap::new(),
            include_constant: false,
            aliases: None,
            alias_snapshot: None,
        },
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    }
}

/// The name of the third row of `r(table)` after `mixed` without fixed effects, which displays no
/// table of coefficients and leaves no other results.
const UNDISPLAYED_TEST: &str = "t";

/// `r(table)` of the displayed parameters: standard deviations and variances have no test and an
/// interval on the log scale. `mixed` tests none of its random-effects parameters.
fn shown_table(
    result: &EstimationResult,
    params: &[ShownParam],
    level: f64,
    eform: bool,
    shown_for: ShownFor,
) -> StataMatrix {
    let mut table = result.coefficient_table_with_eform(level, eform);
    let k = params.len();
    for (j, param) in params.iter().enumerate() {
        if param.kind == ShownKind::Fixed {
            continue;
        }
        let untested = matches!(param.kind, ShownKind::Scale | ShownKind::Cutpoint);
        if untested || shown_for == ShownFor::Fit {
            table.values[2 * k + j] = MatrixCell::Missing(StataMissing::B);
            table.values[3 * k + j] = MatrixCell::Missing(StataMissing::B);
        }
        set_interval(&mut table, j, param.kind);
    }
    if shown_for == ShownFor::Fit && !params.iter().any(|p| p.kind == ShownKind::Fixed) {
        table.row_stripes[2].1 = UNDISPLAYED_TEST.to_string();
    }
    table
}

/// The interval of a scale from that of its logarithm, or of a correlation from that of its
/// arctangent. A scale that is not positive has none.
fn set_interval(table: &mut StataMatrix, j: usize, kind: ShownKind) {
    let k = table.cols;
    let [b, se, crit] = [0, 1, 7].map(|row| match table.values[row * k + j] {
        MatrixCell::Finite(v) => v,
        MatrixCell::Missing(_) => f64::NAN,
    });
    let half = crit * se;
    let bounds = match kind {
        ShownKind::Scale if b <= 0.0 => [f64::NAN; 2],
        ShownKind::Scale => [-half, half].map(|h| b * (h / b).exp()),
        ShownKind::Correlation => [-half, half].map(|h| (b.atanh() + h / (1.0 - b * b)).tanh()),
        _ => return,
    };
    let known = bounds.iter().all(|x| x.is_finite());
    for (row, bound) in [4, 5].into_iter().zip(bounds) {
        table.values[row * k + j] = if known {
            MatrixCell::Finite(bound)
        } else {
            MatrixCell::Missing(StataMissing::Dot)
        };
    }
}

/// Leave a displayed table in `r()`, with the `layout` results (whether the standard errors are
/// robust) when it is on screen.
fn set_shown_table(
    r: &mut crate::session::ReturnStore,
    table: StataMatrix,
    level: f64,
    layout: Option<bool>,
) {
    let displayed = table.row_stripes[2].1 != UNDISPLAYED_TEST;
    r.set_matrix("table", table);
    if !displayed {
        return;
    }
    r.set_scalar("level", StataScalar::from_f64(level));
    r.set_scalar("k_eform", StataScalar::from_f64(1.0));
    r.set_macro("citype", "normal");
    if let Some(robust) = layout {
        r.set_scalar("PT_has_legend", StataScalar::from_f64(0.0));
        r.set_scalar("PT_has_cnotes", StataScalar::from_f64(0.0));
        let titles = if robust { 2.0 } else { 1.0 };
        r.set_scalar("PT_k_ctitles", StataScalar::from_f64(titles));
    }
}

/// The `r()` results of `mixed` and `xtmixed`, and their `tables`: whether that of the fixed effects
/// and that of the random effects are on screen.
fn post_mixed_r_table(session: &mut StataSession, level: f64, variances: bool, tables: [bool; 2]) {
    let shown_for = ShownFor::Fit;
    let Some(params) = shown_params(session, variances, shown_for) else {
        return;
    };
    let result = shown_result(session, &params);
    let table = shown_table(&result, &params, level, false, shown_for);
    let layout = session.output_enabled().then(|| has_robust_banner(session));
    let r = session.r_returns_mut();
    r.clear();
    set_shown_table(r, table.clone(), level, layout);
    let is_fixed = |&j: &usize| params[j].kind == ShownKind::Fixed;
    let fixed: Vec<usize> = (0..params.len()).filter(is_fixed).collect();
    if fixed.is_empty() {
        session.clear_displayed_etable();
    }
    if !session.output_enabled() {
        return;
    }
    let mut lines = Vec::new();
    let tables = [tables[0] && !fixed.is_empty(), tables[1]];
    if let Some(fit) = session.active_estimation().filter(|_| tables[0]) {
        let fixed = columns_of(&table, &fixed);
        lines.push(String::new());
        lines.extend(fit_lines(session, fit, &fixed, level, Default::default()));
    }
    if tables[1] {
        lines.push(String::new());
        let rows = random_effects_rows(session, &params);
        let variance = session
            .e_returns()
            .get_macro("vcetype")
            .unwrap_or("")
            .trim();
        lines.extend(random_effects_lines(&table, &rows, variance, level));
    }
    (lines.iter()).for_each(|line| session.write_output_line(line));
}

/// The rows of the random-effects table of `mixed`.
fn random_effects_rows(session: &StataSession, params: &[ShownParam]) -> Vec<RandomEffect> {
    let e = session.e_returns();
    let types = e.get_macro("vartypes").unwrap_or("");
    let types: Vec<&str> = types.split_whitespace().collect();
    let names = e.get_matrix("b").map_or(&[][..], |b| &b.col_stripes);
    let mut equations: Vec<&str> = Vec::new();
    let mut rows = Vec::new();
    let structured = params.iter().any(|p| p.stripe.1 == "rho");
    for j in random_effects_of(params) {
        let (group, name) = &params[j].stripe;
        if group == "Residual" {
            let whole = name.replace("(e)", "(Residual)");
            rows.push(RandomEffect {
                equation: usize::MAX,
                heading: if structured { "Residual: AR(1)" } else { "" }.to_string(),
                name: if structured { name.clone() } else { whole },
                column: j,
            });
            continue;
        }
        // `lns2_1_1` and `atr2_1_1_2` belong to equation `2_1`.
        let own = names.get(j).and_then(|stripe| stripe.0.get(3..));
        let own = own.unwrap_or("");
        let end = own
            .match_indices('_')
            .nth(1)
            .map_or(own.len(), |(at, _)| at);
        let own = &own[..end];
        if equations.last() != Some(&own) {
            equations.push(own);
        }
        let kind = types.get(equations.len() - 1).unwrap_or(&"");
        rows.push(RandomEffect {
            equation: equations.len(),
            heading: format!("{group}: {kind}"),
            name: name.clone(),
            column: j,
        });
    }
    rows
}

fn has_robust_banner(session: &StataSession) -> bool {
    session
        .e_returns()
        .get_macro("vcetype")
        .is_some_and(|v| !v.trim().is_empty())
}

/// `xtmelogit` displays its random-effects parameters as they are in `e(b)`, those of `raw`, but
/// treats a log standard deviation like a scale: without a test and with a scale's interval.
fn keep_estimation_metric(mut table: StataMatrix, raw: &StataMatrix) -> StataMatrix {
    let k = table.cols;
    for j in 0..k {
        let log_sd = table.col_stripes[j].0.starts_with("lns");
        if !log_sd && !table.col_stripes[j].0.starts_with("atr") {
            continue;
        }
        for row in 0..table.rows {
            table.values[row * k + j] = match row {
                2 | 3 if log_sd => MatrixCell::Missing(StataMissing::B),
                _ => raw.values[row * k + j],
            };
        }
        if log_sd {
            set_interval(&mut table, j, ShownKind::Scale);
        }
    }
    table
}

/// The options `variance` and `stddeviations` of a fit or a replay, each as given: with or without
/// `no`, and not both.
#[derive(Default)]
struct MetricOptions([Option<bool>; 2]);

impl MetricOptions {
    /// Take the option if it is one of the two and valid.
    fn take(&mut self, name: &str, arg: Option<&str>) -> bool {
        let (word, on) = name.strip_prefix("no").map_or((name, true), |w| (w, false));
        let which = usize::from(abbrev(word, "stddeviations", 6));
        let known = which == 1 || abbrev(word, "variance", 3);
        let valid = arg.is_none() && self.0[which].is_none();
        if !known || !valid || on && self.0[1 - which] == Some(true) {
            return false;
        }
        self.0[which] = Some(on);
        true
    }

    /// Whether variances are displayed, by `default` or as an option asks for.
    fn variances(&self, default: bool) -> bool {
        self.0[0] == Some(true) || default && self.0[1] != Some(true)
    }
}

/// The arguments of the `level()` options of a command. The first one counts, and an empty one is
/// the default level.
#[derive(Default)]
struct LevelOptions(Vec<Option<String>>);

impl LevelOptions {
    /// The level. Black-box Stata 19.5: a `me*` command takes two options, the others three, and
    /// the last of these only the `default` level, up to a relative difference of 0.001.
    fn resolve(&self, default: f64, meglm: bool) -> Result<f64, SessionError> {
        let last = if meglm { 1 } else { 2 };
        let mut levels = Vec::new();
        // The first one comes last because it is the one the display takes as given.
        for (i, arg) in self.0.iter().enumerate().rev() {
            let level = match arg.as_deref() {
                Some("") => default,
                arg => parse_level_option(arg)?,
            };
            let differs = (level - default).abs() / (default + 1.0) > 1e-3;
            if i > last || i == last && differs {
                return Err(SessionError::runtime(198, "option level() not allowed"));
            }
            levels.push(level);
        }
        Ok(levels.pop().unwrap_or(default))
    }
}

/// Options of `estat sd`; the capitals are the shortest form.
const SD_OPTIONS: &str = "Level() POST NOPOST VERBOSE NOVERBOSE VARiance NOVARiance EFORM NOTABLE
    COEFLegend VSQUISH NOCI NOPValues CNSReport NOCNSReport OMITted NOOMITted EMPTYcells
    NOEMPTYcells BASElevels ALLBASElevels FVLABel NOFVLABel FVWRAP() FVWRAPON() CFORMAT() PFORMAT()
    SFORMAT() LSTRETCH NOLSTRETCH";

/// The options of `estat sd` after `cmd`, by their full names, and the level.
fn parse_sd_options(
    cmd: &str,
    options: &str,
    default_level: f64,
) -> Result<(Vec<String>, f64), SessionError> {
    let refuse = |name: &str| SessionError::option_not_allowed(name);
    let meglm = cmd == "meglm";
    let options = split_option_tokens(options.trim());
    // After `mixed`, `post` drops every other option but `variance`.
    let post_only = !meglm && options.iter().any(|o| o.name == "post" && o.arg.is_none());
    let (mut given, mut families, mut levels) = (Vec::new(), Vec::new(), LevelOptions::default());
    for OptionToken { name, arg, .. } in &options {
        let known = SD_OPTIONS.split_whitespace().find_map(|spec| {
            let full = spec.trim_end_matches("()").to_ascii_lowercase();
            let min = spec.chars().take_while(char::is_ascii_uppercase).count();
            let fits = name.len() >= min && full.starts_with(name.as_str());
            (fits && spec.ends_with("()") == arg.is_some()).then_some(full)
        });
        let Some(full) = known else {
            if post_only && !name.contains(',') {
                continue;
            }
            return Err(refuse(name));
        };
        let allowed = match full.as_str() {
            "variance" => matches!(cmd, "mixed" | "xtmixed"),
            _ if post_only => true,
            "novariance" | "nocnsreport" => !meglm,
            "eform" | "notable" | "coeflegend" => meglm,
            _ => true,
        };
        if !allowed {
            return Err(refuse(name));
        }
        if post_only {
            if matches!(full.as_str(), "post" | "variance") {
                given.push(full);
            }
            continue;
        }
        // Options that exclude each other, such as `post` and `nopost`.
        let family = match full.strip_prefix("no") {
            Some("pvalues") => "ci".to_string(),
            positive => positive.unwrap_or(&full).to_string(),
        };
        if families.contains(&family) && full != "level" {
            return Err(refuse(name));
        }
        families.push(family);
        if full == "level" {
            levels.0.push(arg.clone());
            given.push(full);
            continue;
        }
        // An empty argument is the default, but `fvwrap()` takes no blank one.
        let blank = arg.as_deref().is_some_and(|a| !a.is_empty());
        let arg = arg.as_deref().unwrap_or("").trim();
        match full.as_str() {
            "fvwrap" if arg.is_empty() && blank => return Err(refuse(name)),
            _ if arg.is_empty() => {}
            "cformat" | "pformat" | "sformat"
                if !crate::runtime::ado_spine::is_numeric_display_format(arg) =>
            {
                return Err(SessionError::runtime(7, format!("invalid format {arg}")));
            }
            "fvwrap" if arg.parse::<u32>().is_err() => return Err(refuse(name)),
            "fvwrapon" if !abbrev(arg, "word", 2) && !abbrev(arg, "width", 2) => {
                return Err(refuse(name));
            }
            _ => {}
        }
        given.push(full);
    }
    let has = |name: &str| given.iter().any(|g| g == name);
    if has("coeflegend") && !has("post") {
        return Err(refuse("coeflegend"));
    }
    Ok((given, levels.resolve(default_level, meglm)?))
}

/// `estat sd` (postestimation of `mixed`, `xtmixed`, `xtmelogit` and the `me*` commands):
/// random-effects parameters as standard deviations and correlations, after `mixed` also as
/// variances and covariances. With `post` they become the estimation results.
pub(crate) fn estat_sd(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let e = session.e_returns();
    let cmd = e.get_macro("cmd").unwrap_or("").to_string();
    let shown_for = match cmd.as_str() {
        "mixed" | "xtmixed" | "xtmelogit" => ShownFor::Mixed,
        "meglm" => ShownFor::Meglm,
        _ => return Err(SessionError::runtime(321, "invalid subcommand sd")),
    };
    let meglm = shown_for == ShownFor::Meglm;
    let (positional, options) = split_options(args);
    if !positional.trim().is_empty() {
        return Err(SessionError::runtime(101, "varlist not allowed"));
    }
    let depvar = e.get_macro("depvar").unwrap_or("").to_string();
    let vcetype = e.get_macro("vcetype").unwrap_or("").to_string();
    let default_level = crate::runtime::ado_spine::confidence_level(session);
    let (given, level) = parse_sd_options(&cmd, options, default_level)?;
    let has = |name: &str| given.iter().any(|g| g == name);
    let (post, variances, eform) = (has("post"), has("variance"), has("eform"));
    let all = post || has("verbose");

    let unknown = || SessionError::not_implemented("estat sd after this model");
    let mut params = shown_params(session, variances, shown_for).ok_or_else(unknown)?;
    if meglm && !all && !params.iter().any(ShownParam::is_random_effect) {
        return Err(SessionError::runtime(322, "model has no random effects"));
    }
    if post && !meglm {
        // The table of the posted results goes by the names of its parameters.
        for param in params.iter_mut().filter(|p| p.kind == ShownKind::Tested) {
            match param.stripe.1.as_str() {
                "var(e)" => param.kind = ShownKind::Scale,
                name if name.starts_with("corr(") || name == "rho" && !variances => {
                    param.kind = ShownKind::Correlation;
                }
                _ => {}
            }
        }
    }
    let result = shown_result(session, &params);
    let mut table = if meglm || post || !all {
        shown_table(&result, &params, level, eform && all, shown_for)
    } else if cmd == "xtmelogit" {
        // `verbose` shows the table of the command itself.
        let raw = session.active_estimation().ok_or_else(unknown)?;
        let raw = raw.coefficient_table(level);
        keep_estimation_metric(raw.clone(), &raw)
    } else {
        params = shown_params(session, variances, ShownFor::Fit).ok_or_else(unknown)?;
        let fit = shown_result(session, &params);
        shown_table(&fit, &params, level, false, ShownFor::Fit)
    };
    // Without fixed effects on display, `eform` exponentiates the first column: a random-effects
    // parameter, or a cutpoint.
    let first = if all {
        Some(0)
    } else {
        random_effects_of(&params).first().copied()
    };
    let free = |j: &usize| {
        !all || params
            .get(*j)
            .is_some_and(|p| p.kind == ShownKind::Cutpoint)
    };
    let exponentiated = first.filter(|j| eform && free(j));
    if let Some(j) = exponentiated {
        exponentiate_column(&mut table, j, params[j].value);
    }
    let lines = shown_lines(&table, &params, level, all);
    if meglm && !all {
        table = columns_of(&table, &random_effects_of(&params));
    }
    let robust = has_robust_banner(session) && (meglm || !post);
    let (mut b, v) = (result.b_matrix(), result.v_matrix());
    let shown = session.output_enabled();
    let on_screen = shown && !has("notable");
    // The table of coefficients that `putdocx table ... = etable` takes. The one with a legend is
    // not supported, and `mixed` has none without fixed effects.
    let coefficients = meglm || post || all && params.iter().any(|p| p.kind == ShownKind::Fixed);
    let available = on_screen && coefficients && !has("coeflegend");
    let marks = &table.values[8 * table.cols..];
    let eform = marks.contains(&MatrixCell::Finite(1.0));
    let etable = {
        let mut est = (available && (meglm || post)).then(|| Box::new(result.clone()));
        if let Some(est) = est.as_mut().filter(|_| meglm) {
            est.depvar = depvar;
            if !vcetype.is_empty() {
                est.macros.insert("vcetype".to_string(), vcetype);
            }
            let k = result.b.len();
            if let Some(j) = exponentiated {
                // The columns of `r(table)`, with the free parameter as shown.
                let x = result.b[j].exp();
                est.b[j] = x;
                for i in 0..k {
                    est.v[j * k + i] *= x;
                    est.v[i * k + j] *= x;
                }
            }
            if !all {
                let keep = random_effects_of(&params);
                est.stripes = keep.iter().map(|&j| est.stripes[j].clone()).collect();
                est.b = keep.iter().map(|&j| est.b[j]).collect();
                let cells = keep
                    .iter()
                    .flat_map(|&i| keep.iter().map(move |&j| i * k + j));
                est.v = cells.map(|at| est.v[at]).collect();
            }
        }
        crate::session::DisplayedEtable::Estimation {
            cmd: if post { "estat sd" } else { &cmd }.to_string(),
            level,
            eform,
            eform_title: Some("exp(b)".to_string()),
            vsquish: false,
            beta: false,
            shown: available,
            replayed_est: est,
        }
    };
    if post {
        session.set_output_enabled(false);
        let display = DisplayOptions::default();
        let posted = result.publish_owned_with_display(session, default_level, display);
        session.set_output_enabled(shown);
        posted?;
    }
    if on_screen {
        for line in lines {
            session.write_output_line(&line);
        }
    }
    let r = session.r_returns_mut();
    r.clear();
    if !post {
        if meglm {
            b.row_stripes = vec![(String::new(), "r1".to_string())];
        }
        r.set_matrix("b", b);
        r.set_matrix("V", v);
    }
    if has("notable") {
        r.set_scalar("is_svysum", StataScalar::from_f64(0.0));
    } else {
        set_shown_table(r, table, level, (shown && (meglm || all)).then_some(robust));
    }
    if has("coeflegend") && on_screen {
        r.set_scalar("PT_has_legend", StataScalar::from_f64(1.0));
        r.set_scalar("PT_k_ctitles", StataScalar::from_f64(1.0));
    }
    // The `etable` command shows the estimates by the display of their own command, whose level
    // `estat sd` changes after `mixed`. After `xtmelogit` only `verbose` replaces that display.
    // Results posted after a `me*` command take the level of the time they are shown.
    let mut estimates = std::mem::take(session.e_returns_mut());
    if post && meglm {
        let posted = std::mem::take(&mut estimates);
        estimates.scalars = posted.scalars;
        estimates.scalar_order = posted.scalar_order;
        estimates.macros = posted.macros;
        estimates.matrices = posted.matrices;
        estimates.set_etable_display_eform(false);
    } else if !post && !meglm && (all || cmd != "xtmelogit") {
        estimates.set_etable_display_meta(level, false);
    }
    session.set_displayed_etable((!has("notable")).then_some(etable));
    *session.e_returns_mut() = estimates;
    Ok(())
}

/// The positions of the random-effects parameters.
fn random_effects_of(params: &[ShownParam]) -> Vec<usize> {
    let random = |&j: &usize| params[j].is_random_effect();
    (0..params.len()).filter(random).collect()
}

/// These columns of a table.
fn columns_of(table: &StataMatrix, columns: &[usize]) -> StataMatrix {
    let rows = table.values.chunks(table.cols);
    let values = rows.flat_map(|cells| columns.iter().map(|&j| cells[j]));
    let values = values.collect();
    let stripe = |&j: &usize| table.col_stripes[j].clone();
    StataMatrix {
        cols: columns.len(),
        col_stripes: columns.iter().map(stripe).collect(),
        values,
        ..table.clone()
    }
}

/// Show the parameter in column `j`, estimated as `value`, exponentiated.
fn exponentiate_column(table: &mut StataMatrix, j: usize, value: f64) {
    for row in [0, 1, 4, 5, 8] {
        if let MatrixCell::Finite(x) = &mut table.values[row * table.cols + j] {
            *x = match row {
                1 => *x * value.exp(),
                8 => 1.0,
                _ => x.exp(),
            };
        }
    }
}

/// The table on screen: the random-effects parameters, or all of them.
fn shown_lines(table: &StataMatrix, params: &[ShownParam], level: f64, all: bool) -> Vec<String> {
    let mut lines = vec![
        String::new(),
        format!(
            "{:<32} | {:>11} {:>11}   [{level}% conf. interval]",
            "Parameter", "Estimate", "Std. err."
        ),
    ];
    for (j, _) in params
        .iter()
        .enumerate()
        .filter(|(_, p)| all || p.is_random_effect())
    {
        let [b, se, lower, upper] =
            [0, 1, 4, 5].map(|row| match table.values[row * table.cols + j] {
                MatrixCell::Finite(v) => format!("{v:>11.7}"),
                MatrixCell::Missing(_) => format!("{:>11}", "."),
            });
        let (eq, name) = &table.col_stripes[j];
        let label = format!("{eq}:{name}");
        let label = label.trim_start_matches("/:");
        lines.push(format!("{label:<32} | {b} {se}   {lower} {upper}"));
    }
    lines
}

/// Mark random-effect log-SD parameters that have collapsed onto the zero-variance boundary
/// (`lns_rel <= -6.0`, i.e. `sigma / sigma_ref < 2.5e-3`) — plus any covariance/correlation
/// parameter attached to a collapsed SD (or `Exchangeable` `|atanh(rho)| >= 6.0`) — inside a
/// `p`-element parameter vector.
///
/// Note: `Unstructured` off-diagonal optimization entries are raw Cholesky elements `L_{ij}`
/// (in outcome units for `mixed`, standardized units for `me*`), so they are masked ONLY when an
/// attached diagonal SD has collapsed (`sd_zero[i] || sd_zero[j]`), never by parameter magnitude.
fn mark_re_boundary_params(
    level_designs: &[MixedLevelDesign],
    params: &[f64],
    re_start: usize,
    lns_ref: f64,
    p: usize,
) -> Vec<bool> {
    let mut mask = vec![false; p];
    let mut off = 0usize;
    for ld in level_designs {
        match ld.cov {
            ReCovType::Independent => {
                for k in 0..ld.q {
                    let idx = re_start + off + k;
                    if idx < p && params[idx] - lns_ref <= -6.0 {
                        mask[idx] = true;
                    }
                }
            }
            ReCovType::Identity => {
                if ld.q > 0 {
                    let idx = re_start + off;
                    if idx < p && params[idx] - lns_ref <= -6.0 {
                        mask[idx] = true;
                    }
                }
            }
            ReCovType::Exchangeable => {
                if ld.q > 0 {
                    let idx_sd = re_start + off;
                    let sd_zero = idx_sd < p && params[idx_sd] - lns_ref <= -6.0;
                    if sd_zero {
                        mask[idx_sd] = true;
                    }
                    if ld.q >= 2 {
                        let idx_rho = re_start + off + 1;
                        if idx_rho < p && (sd_zero || params[idx_rho].abs() >= 6.0) {
                            mask[idx_rho] = true;
                        }
                    }
                }
            }
            ReCovType::Unstructured => {
                let mut sd_zero = vec![false; ld.q];
                for (k, flag) in sd_zero.iter_mut().enumerate() {
                    let idx = re_start + off + k;
                    if idx < p && params[idx] - lns_ref <= -6.0 {
                        mask[idx] = true;
                        *flag = true;
                    }
                }
                let mut c_idx = re_start + off + ld.q;
                for i in 1..ld.q {
                    for j in 0..i {
                        if c_idx < p && (sd_zero[i] || sd_zero[j]) {
                            mask[c_idx] = true;
                        }
                        c_idx += 1;
                    }
                }
            }
        }
        off += ld.cov.n_params(ld.q);
    }
    mask
}

fn compute_me_sandwich_vce(
    neg_h: &[f64],
    scores: &[f64],
    clusters: Option<(&[usize], usize)>,
    n_groups: usize,
    p: usize,
    boundary_mask: Option<&[bool]>,
    fe_end: usize,
) -> (Vec<f64>, usize) {
    let (bread, rank) = if let Some(mask) = boundary_mask {
        invert_oim_psd(neg_h, p, mask, fe_end)
    } else {
        match invert_sym(neg_h, p) {
            Some(inv) => (inv, p),
            None => sym_invsym_pivoted(neg_h, p),
        }
    };
    let ones_g = vec![1.0; n_groups];
    let v = sandwich(&bread, p, scores, &ones_g, None, clusters, n_groups as f64);
    let rk = if let Some((_, n_cl)) = clusters {
        rank.min(n_cl.saturating_sub(1))
    } else {
        rank.min(n_groups.saturating_sub(1))
    };
    (v, rk)
}

fn fe_key_for_levels(
    session: &StataSession,
    ivars: &[String],
    orig_row: usize,
) -> Option<FeGroupKey> {
    let ds = session.dataset();
    let mut atoms = Vec::with_capacity(ivars.len());
    for vname in ivars {
        if vname == "_all" {
            atoms.push(FeKeyAtom::Str("_all".to_string()));
        } else {
            let col = ds.variable(vname)?;
            let cell = col.data().get(orig_row)?;
            atoms.push(FeKeyAtom::from_stata_value(&cell)?);
        }
    }
    Some(FeGroupKey::Tuple(atoms))
}

/// Build `mixed` variance-component parameter stripes matching Stata 19.5 for 1-based
/// `(distinct_level, equation_within_level)` indices `(lvl, eq)`:
/// - `Independent`: `lns{lvl}_{eq}_1:_cons .. lns{lvl}_{eq}_q:_cons`
/// - `Identity`: `lns{lvl}_{eq}_1:_cons`
/// - `Exchangeable`: `lns{lvl}_{eq}_1:_cons`, (if `q > 1`) `atr{lvl}_{eq}_1_1:_cons`
/// - `Unstructured`: `lns{lvl}_{eq}_1:_cons .. lns{lvl}_{eq}_q:_cons`, then `atr{lvl}_{eq}_i_j:_cons` for `1 <= i < j <= q`
fn mixed_re_param_stripes(levels: &[(ReCovType, usize, usize, usize)]) -> Vec<FittedColumnSpec> {
    let mut cols = Vec::new();
    for &(cov, q, lvl, eq) in levels {
        match cov {
            ReCovType::Independent => {
                for k in 1..=q {
                    cols.push(aux_column_spec(&format!("lns{lvl}_{eq}_{k}"), "_cons"));
                }
            }
            ReCovType::Identity => {
                if q > 0 {
                    cols.push(aux_column_spec(&format!("lns{lvl}_{eq}_1"), "_cons"));
                }
            }
            ReCovType::Exchangeable => {
                if q > 0 {
                    cols.push(aux_column_spec(&format!("lns{lvl}_{eq}_1"), "_cons"));
                    if q > 1 {
                        cols.push(aux_column_spec(&format!("atr{lvl}_{eq}_1_1"), "_cons"));
                    }
                }
            }
            ReCovType::Unstructured => {
                for k in 1..=q {
                    cols.push(aux_column_spec(&format!("lns{lvl}_{eq}_{k}"), "_cons"));
                }
                for i in 1..=q {
                    for j in (i + 1)..=q {
                        cols.push(aux_column_spec(&format!("atr{lvl}_{eq}_{i}_{j}"), "_cons"));
                    }
                }
            }
        }
    }
    cols
}

// =============================================================================================
// 1. `mixed` / `xtmixed` — Linear mixed-effects models (ML and REML)
// =============================================================================================

#[derive(Clone)]
struct MixedLevelDesign {
    cov: ReCovType,
    /// `n x q_l` row-major random-effect design matrix on kept rows.
    z_mat: Vec<f64>,
    q: usize,
    re_var_names: Vec<String>,
}

impl MixedLevelDesign {
    /// Covariance structure as `e(vartypes)` names it.
    fn stata_vartype(&self) -> &'static str {
        match self.cov {
            _ if self.q <= 1 => "Identity",
            ReCovType::Independent => "Independent",
            ReCovType::Exchangeable => "Exchangeable",
            ReCovType::Identity => "Identity",
            ReCovType::Unstructured => "Unstructured",
        }
    }
}

type LevelWeightTree = Vec<Vec<Vec<f64>>>;

/// Sum of products in four interleaved partial sums, which the compiler vectorizes.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (a4, b4) = (a.chunks_exact(4), b.chunks_exact(4));
    let rest: f64 = a4
        .remainder()
        .iter()
        .zip(b4.remainder())
        .map(|(&u, &v)| u * v)
        .sum();
    let mut lanes = [0.0; 4];
    for (x, y) in a4.zip(b4) {
        for (sum, (&u, &v)) in lanes.iter_mut().zip(x.iter().zip(y)) {
            *sum += u * v;
        }
    }
    lanes.iter().sum::<f64>() + rest
}

/// Most elements of a [`CrossedCluster`] factor (1 GiB).
const CROSSED_MAX: usize = 1 << 27;

/// Standardized random effects of a top-level cluster whose levels are crossed, or of a nested one
/// with very many of them, and the Cholesky factor `L` of `M = I + B'WB`, with `B` their design
/// matrix and `W` observation weights.
///
/// Each row of `L` is stored from its first column that can be non-zero.  With crossed levels the
/// one with the most columns comes first: its diagonal block is block diagonal, so thousands of
/// groups crossed with a few take neither a square matrix nor cubic time.  With nested levels every
/// group comes right after the groups inside it, and the cost grows with the number of groups.
struct CrossedCluster<'a> {
    cl: &'a TopCluster,
    designs: &'a [MixedLevelDesign],
    l_mats: &'a [Vec<f64>],
    /// First column of every group of every level.
    first: Vec<Vec<usize>>,
    /// Number of random effects.
    q_c: usize,
    /// First stored column of every row, and the position of that element in `chol`.
    start: Vec<usize>,
    at: Vec<usize>,
    chol: Vec<f64>,
}

/// Number the columns of a cluster with nested levels so that every group comes right after the
/// groups inside it; `first` gets the first column of every group.
fn number_nested_groups(cl: &TopCluster, designs: &[MixedLevelDesign], first: &mut [Vec<usize>]) {
    // One observation of every group of the last level: its groups at all levels are the path from
    // the top to that group.
    let Some(ids) = cl.local_ids.last() else {
        return;
    };
    let mut leaves = vec![0; first[first.len() - 1].len()];
    for (k, &group) in ids.iter().enumerate() {
        leaves[group] = k;
    }
    let path = |k: usize| cl.local_ids.iter().map(move |ids| ids[k]);
    leaves.sort_by(|&a, &b| path(a).cmp(path(b)));
    let mut column = 0;
    for (i, &leaf) in leaves.iter().enumerate() {
        let shared = leaves.get(i + 1).map_or(0, |&next| {
            let levels = path(leaf).zip(path(next));
            levels.take_while(|(a, b)| a == b).count()
        });
        // The groups that this leaf is the last one of, the innermost first.
        for l in (shared..designs.len()).rev() {
            first[l][cl.local_ids[l][leaf]] = column;
            column += designs[l].q;
        }
    }
}

impl<'a> CrossedCluster<'a> {
    /// `None` when the factor would have more than [`CROSSED_MAX`] elements.
    fn new(
        cl: &'a TopCluster,
        designs: &'a [MixedLevelDesign],
        l_mats: &'a [Vec<f64>],
        nested: bool,
    ) -> Option<Self> {
        let size = |l: usize| designs[l].q * cl.local_counts[l];
        let mut order: Vec<usize> = (0..designs.len()).collect();
        order.sort_by_key(|&l| std::cmp::Reverse(size(l)));
        let mut first = vec![Vec::new(); designs.len()];
        let mut q_c = 0;
        for l in order {
            let columns = (0..cl.local_counts[l]).map(|group| q_c + group * designs[l].q);
            first[l] = columns.collect();
            q_c += size(l);
        }
        if nested {
            number_nested_groups(cl, designs, &mut first);
        }
        let mut start: Vec<usize> = (0..q_c).collect();
        for k in 0..cl.obs.len() {
            let cells = || {
                designs.iter().enumerate().filter_map(|(l, ld)| {
                    let from = first[l][cl.local_ids[l][k]];
                    (ld.q > 0).then_some(from..from + ld.q)
                })
            };
            let low = cells().map(|c| c.start).min().unwrap_or(0);
            for col in cells().flatten() {
                start[col] = start[col].min(low);
            }
        }
        let mut len = 0;
        let mut at = Vec::with_capacity(q_c);
        for (i, &from) in start.iter().enumerate() {
            at.push(len);
            len += i - from + 1;
        }
        (len <= CROSSED_MAX).then(|| Self {
            cl,
            designs,
            l_mats,
            first,
            q_c,
            start,
            at,
            chol: vec![0.0; len],
        })
    }

    /// Position of element `(a, b)` of a symmetric matrix stored like the factor.
    fn pos(&self, a: usize, b: usize) -> usize {
        let (row, col) = (a.max(b), a.min(b));
        self.at[row] + col - self.start[row]
    }

    /// Stored elements of row `i`: columns `start[i]..=i`.
    fn row(&self, i: usize) -> &[f64] {
        &self.chol[self.at[i]..=self.at[i] + i - self.start[i]]
    }

    /// Row of `B` for observation `k` of the cluster: columns and entries.
    fn basis(&self, k: usize, out: &mut Vec<(usize, f64)>) {
        out.clear();
        let obs_i = self.cl.obs[k];
        for (l, (ld, l_mat)) in self.designs.iter().zip(self.l_mats).enumerate() {
            let q = ld.q;
            let first = self.first[l][self.cl.local_ids[l][k]];
            let zrow = &ld.z_mat[obs_i * q..(obs_i + 1) * q];
            for c in 0..q {
                let entry = (c..q).map(|r| zrow[r] * l_mat[r * q + c]).sum();
                out.push((first + c, entry));
            }
        }
    }

    /// Factor `M` for weights `w` (one per observation of the cluster) and return `log|M|`, or
    /// `None` when it is not positive definite.
    fn factor(&mut self, w: Option<&[f64]>) -> Option<f64> {
        self.chol.fill(0.0);
        for i in 0..self.q_c {
            let diag = self.pos(i, i);
            self.chol[diag] = 1.0;
        }
        let mut basis = Vec::new();
        for k in 0..self.cl.obs.len() {
            self.basis(k, &mut basis);
            let wk = w.map_or(1.0, |w| w[k]);
            for (e, &(a, ba)) in basis.iter().enumerate() {
                for &(c, bc) in &basis[e..] {
                    let pos = self.pos(a, c);
                    self.chol[pos] += wk * ba * bc;
                }
            }
        }
        let mut logdet = 0.0;
        for i in 0..self.q_c {
            let (done, rest) = self.chol.split_at_mut(self.at[i]);
            let si = self.start[i];
            for j in si..i {
                let sj = self.start[j];
                let from = si.max(sj);
                let other = &done[self.at[j]..=self.at[j] + j - sj];
                let sum = dot(&rest[from - si..j - si], &other[from - sj..j - sj]);
                rest[j - si] = (rest[j - si] - sum) / other[j - sj];
            }
            let pivot = rest[i - si] - dot(&rest[..i - si], &rest[..i - si]);
            if !pivot.is_finite() || pivot <= 0.0 {
                return None;
            }
            rest[i - si] = pivot.sqrt();
            logdet += pivot.ln();
        }
        Some(logdet)
    }

    /// `U = L^{-1} B' [X y]`, with `x_mat` (`px` columns) and `y` indexed by observation.
    fn half_products(
        &self,
        x_mat: &[f64],
        px: usize,
        y: impl Fn(usize) -> f64,
        u_mat: &mut Vec<f64>,
    ) {
        let width = px + 1;
        u_mat.clear();
        u_mat.resize(self.q_c * width, 0.0);
        let mut basis = Vec::new();
        for (k, &obs_i) in self.cl.obs.iter().enumerate() {
            self.basis(k, &mut basis);
            let (xrow, yi) = (&x_mat[obs_i * px..(obs_i + 1) * px], y(obs_i));
            for &(a, ba) in &basis {
                let urow = &mut u_mat[a * width..(a + 1) * width];
                add_scaled(&mut urow[..px], ba, xrow);
                urow[px] += ba * yi;
            }
        }
        self.solve_lower(u_mat, width);
    }

    /// `L^{-1} m` in place, `m` having `width` columns.
    fn solve_lower(&self, m: &mut [f64], width: usize) {
        for i in 0..self.q_c {
            let (solved, rest) = m.split_at_mut(i * width);
            let (out, row) = (&mut rest[..width], self.row(i));
            let above = solved[self.start[i] * width..].chunks_exact(width);
            for (src, &l) in above.zip(row) {
                add_scaled(out, -l, src);
            }
            for v in out {
                *v /= row[row.len() - 1];
            }
        }
    }

    /// `L'^{-1} m` in place, `m` having `width` columns.
    fn solve_upper(&self, m: &mut [f64], width: usize) {
        for i in (0..self.q_c).rev() {
            let (above, rest) = m.split_at_mut(i * width);
            let (own, row) = (&mut rest[..width], self.row(i));
            for v in &mut *own {
                *v /= row[row.len() - 1];
            }
            let above = above[self.start[i] * width..].chunks_exact_mut(width);
            for (dst, &l) in above.zip(row) {
                add_scaled(dst, -l, own);
            }
        }
    }

    /// Elements of `M^{-1}` at the stored positions, which include every pair of effects that
    /// some observation shares.
    fn inverse(&self) -> Vec<f64> {
        let mut inv = vec![0.0; self.chol.len()];
        let mut below: Vec<Vec<usize>> = vec![Vec::new(); self.q_c];
        for (i, &first) in self.start.iter().enumerate() {
            for rows in &mut below[first..i] {
                rows.push(i);
            }
        }
        for j in (0..self.q_c).rev() {
            let diag = self.chol[self.pos(j, j)];
            let rows = &below[j];
            let col: Vec<f64> = rows.iter().map(|&i| self.chol[self.pos(i, j)]).collect();
            let mut own = 1.0 / diag;
            for (&i, &l_ij) in rows.iter().zip(&col) {
                let known = rows.iter().zip(&col);
                let sum: f64 = known.map(|(&k, &l_kj)| l_kj * inv[self.pos(k, i)]).sum();
                inv[self.pos(i, j)] = -sum / diag;
                own += l_ij * sum / diag;
            }
            inv[self.pos(j, j)] = own / diag;
        }
        inv
    }
}

struct SchurElimOut {
    q_red: Vec<f64>,
    chol_m: Vec<f64>,
    q_tail_head: Vec<f64>,
    logdet: f64,
}

struct MixedModelData {
    x_mat: Vec<f64>,
    y: Vec<f64>,
    n: usize,
    px: usize,
    hierarchy: Hierarchy,
    level_designs: Vec<MixedLevelDesign>,
    ar1_time: Option<Vec<f64>>,
    reml: bool,
    /// Optional observation-level sampling weights (after `pwscale`), aligned to `0..n`.
    obs_weights: Option<Vec<f64>>,
    /// Optional higher-level sampling weights indexed `[top_cluster][level][local_gid]`.
    level_weights: Option<LevelWeightTree>,
    /// Whether the random effects go through [`CrossedCluster`]: always with crossed levels.  It adds
    /// in another order than the dense matrix, which changes the last bits, so nested models keep
    /// the dense matrix up to [`DENSE_WORK_MAX`].
    sparse: bool,
    /// `[X_c y_c]' [X_c y_c]` of every top-level cluster (packed upper triangles, one after the
    /// other), or empty when [`MixedModelData::cache_moments`] did not store them.
    moments: Vec<f64>,
    /// The products of a model that would take long with the matrices of each cluster.
    products: Option<GroupProducts>,
}

/// Nested models whose dense factorizations take more multiplications than this for one evaluation
/// of the likelihood go through [`CrossedCluster`].
const DENSE_WORK_MAX: f64 = 1e8;

/// Multiplications of the dense Cholesky factorizations of all top-level clusters.
fn dense_work(clusters: &[TopCluster], designs: &[MixedLevelDesign]) -> f64 {
    let effects = |cl: &TopCluster| -> usize {
        let sizes = designs.iter().zip(&cl.local_counts);
        sizes.map(|(ld, &count)| ld.q * count).sum()
    };
    clusters
        .iter()
        .map(|cl| (effects(cl) as f64).powi(3) / 6.0)
        .sum()
}

/// Most values [`MixedModelData::cache_moments`] stores (64 MiB).
const MOMENT_CACHE_MAX: usize = 1 << 23;

struct ClusterEval {
    xvx: Vec<f64>,
    xvy: Vec<f64>,
    yvy: f64,
    logdet_v: f64,
    eff_n: f64,
}

impl ClusterEval {
    fn zeroed(px: usize) -> Self {
        Self {
            xvx: vec![0.0; px * px],
            xvy: vec![0.0; px],
            yvy: 0.0,
            logdet_v: 0.0,
            eff_n: 0.0,
        }
    }

    /// Set the cross products from the packed upper triangle of `[X y]' V^{-1} [X y]`.
    fn set_moments(&mut self, packed: &[f64]) {
        let px = self.xvy.len();
        let mut rest = packed;
        for j in 0..px {
            let (row, tail) = rest.split_at(px + 1 - j);
            for (m, &v) in (j..px).zip(row) {
                self.xvx[j * px + m] = v;
                self.xvx[m * px + j] = v;
            }
            self.xvy[j] = row[px - j];
            rest = tail;
        }
        self.yvy = rest[0];
    }

    /// Log-likelihood of the cluster at coefficients `beta`, residual log-SD `lnsig_e` and
    /// `inv_sig2 = exp(-2 lnsig_e)`.
    fn loglik(&self, beta: &[f64], lnsig_e: f64, inv_sig2: f64) -> f64 {
        let px = beta.len();
        let two_pi_ln = (2.0 * std::f64::consts::PI).ln();
        // r' V_unit^{-1} r = y' V_unit^{-1} y - 2 beta' X' V_unit^{-1} y + beta' X' V_unit^{-1} X beta
        let mut qf = self.yvy;
        for j in 0..px {
            qf -= 2.0 * beta[j] * self.xvy[j];
            let acc: f64 = self.xvx[j * px..(j + 1) * px]
                .iter()
                .zip(beta.iter())
                .map(|(&a, &b)| a * b)
                .sum();
            qf += beta[j] * acc;
        }
        -0.5 * (self.eff_n * (two_pi_ln + 2.0 * lnsig_e) + self.logdet_v + qf * inv_sig2)
    }
}

/// Log-likelihood of every top-level cluster at one parameter vector, `None` when not finite.
type ClusterLls = Option<Vec<f64>>;

/// Buffers reused from cluster to cluster by [`MixedModelData::add_plain_cluster`].
#[derive(Default)]
struct ClusterWork {
    /// One observation's row of `B = Z_c L_rel`, restricted to the random effects that apply to it:
    /// column in `B` and entry.
    b_row: Vec<(usize, f64)>,
    /// `M = I + B'B` in the upper triangle, replaced by its Cholesky factor in the lower one.
    m_mat: Vec<f64>,
    /// `B' [X_c y_c]`, then `L_M^{-1} B' [X_c y_c]` (`q_c x (px + 1)`).
    u_mat: Vec<f64>,
    /// `M` and `B' [X_c y_c]` side by side, for [`factor_and_solve`].
    wide: Vec<f64>,
    /// `[X_c y_c]' [X_c y_c]` when it is not cached.
    moments: Vec<f64>,
    dot: Vec<f64>,
}

impl MixedModelData {
    /// Whether clusters have `V_c = I + B B'`: no sampling weights and no residual correlation.
    fn is_plain(&self) -> bool {
        self.obs_weights.is_none() && self.level_weights.is_none() && self.ar1_time.is_none()
    }

    fn sparse_effects<'a>(
        &'a self,
        cl: &'a TopCluster,
        l_rel: &'a [Vec<f64>],
    ) -> Option<CrossedCluster<'a>> {
        CrossedCluster::new(cl, &self.level_designs, l_rel, !self.hierarchy.crossed)
    }

    /// What the number of evaluations of a fit is roughly proportional to: second differences take
    /// one for each pair of variance parameters, and unstructured covariances have more starting
    /// points.
    fn evaluations(&self) -> f64 {
        let unstructured = |ld: &MixedLevelDesign| ld.cov == ReCovType::Unstructured && ld.q > 1;
        let starts = if self.level_designs.iter().any(unstructured) {
            4.0
        } else {
            1.0
        };
        starts * (self.k_re() as f64).powi(2)
    }

    /// Length of the packed upper triangle of `[X y]' [X y]`.
    fn moments_len(&self) -> usize {
        (self.px + 1) * (self.px + 2) / 2
    }

    /// Store the clusters' cross products, which no parameter changes, unless they are too large.
    fn cache_moments(&mut self) {
        let len = self.moments_len();
        let total = len.saturating_mul(self.hierarchy.top_clusters.len());
        if !self.is_plain() || total == 0 || total > MOMENT_CACHE_MAX {
            return;
        }
        let mut moments = vec![0.0; total];
        for (cl, out) in self
            .hierarchy
            .top_clusters
            .iter()
            .zip(moments.chunks_exact_mut(len))
        {
            self.add_moments(&cl.obs, out);
        }
        self.moments = moments;
    }

    /// Add the packed upper triangle of `[X y]' [X y]` over observations `obs` to `out`.
    fn add_moments(&self, obs: &[usize], out: &mut [f64]) {
        let px = self.px;
        for &obs_i in obs {
            let xrow = &self.x_mat[obs_i * px..(obs_i + 1) * px];
            let yi = self.y[obs_i];
            let mut rest = &mut *out;
            for (j, &xj) in xrow.iter().enumerate() {
                let (row, tail) = rest.split_at_mut(px + 1 - j);
                add_scaled(&mut row[..px - j], xj, &xrow[j..]);
                row[px - j] += xj * yi;
                rest = tail;
            }
            rest[0] += yi * yi;
        }
    }

    /// Add the packed upper triangle of `[X_c y_c]' V_c^{-1} [X_c y_c]` for cluster `c_idx` of an
    /// [`Self::is_plain`] model to `sink` and return `log|V_c|`, or `None` when `V_c` is not
    /// positive definite.
    ///
    /// Woodbury: `V_c^{-1} = I - B M^{-1} B'` with `M = I + B'B = L L'`, so the result is
    /// `[X y]'[X y] - U'U` with `U = L^{-1} B' [X y]`. Every sum runs over the observations (or
    /// random effects) in order, so results do not depend on whether the first term is cached.
    fn add_plain_cluster(
        &self,
        c_idx: usize,
        l_rel: &[Vec<f64>],
        work: &mut ClusterWork,
        sink: &mut [f64],
    ) -> Option<f64> {
        let cl = &self.hierarchy.top_clusters[c_idx];
        if self.sparse {
            let mut effects = self.sparse_effects(cl, l_rel)?;
            let logdet = effects.factor(None)?;
            effects.half_products(&self.x_mat, self.px, |i| self.y[i], &mut work.u_mat);
            self.add_cross_products(c_idx, work, sink);
            return Some(logdet);
        }
        let (px, p1) = (self.px, self.px + 1);
        let q_c: usize = self
            .level_designs
            .iter()
            .zip(&cl.local_counts)
            .map(|(ld, &count)| count * ld.q)
            .sum();
        let ClusterWork {
            b_row,
            m_mat,
            u_mat,
            wide,
            ..
        } = work;
        m_mat.clear();
        m_mat.resize(q_c * q_c, 0.0);
        for a in 0..q_c {
            m_mat[a * q_c + a] = 1.0;
        }
        u_mat.clear();
        u_mat.resize(q_c * p1, 0.0);
        for (k, &obs_i) in cl.obs.iter().enumerate() {
            b_row.clear();
            let mut lvl_off = 0usize;
            for (l, ld) in self.level_designs.iter().enumerate() {
                let ql = ld.q;
                if ql == 0 {
                    continue;
                }
                let col_off = lvl_off + cl.local_ids[l][k] * ql;
                lvl_off += cl.local_counts[l] * ql;
                let zrow = &ld.z_mat[obs_i * ql..(obs_i + 1) * ql];
                let ll = &l_rel[l];
                // (zrow * L_l)[c] = sum_{r >= c} zrow[r] * L_l[r, c]
                for c in 0..ql {
                    let mut acc = 0.0;
                    for r in c..ql {
                        acc += zrow[r] * ll[r * ql + c];
                    }
                    b_row.push((col_off + c, acc));
                }
            }
            let xrow = &self.x_mat[obs_i * px..(obs_i + 1) * px];
            for (e, &(a, ba)) in b_row.iter().enumerate() {
                if ba == 0.0 {
                    continue;
                }
                for &(c, bc) in &b_row[e..] {
                    m_mat[a * q_c + c] += ba * bc;
                }
                let urow = &mut u_mat[a * p1..(a + 1) * p1];
                add_scaled(&mut urow[..px], ba, xrow);
                urow[px] += ba * self.y[obs_i];
            }
        }

        if q_c >= WIDE_MIN {
            let logdet = factor_and_solve(m_mat, q_c, u_mat, wide)?;
            self.add_cross_products(c_idx, work, sink);
            return Some(logdet);
        }
        // `M = L L'` in place, then `U = L^{-1} B' [X y]` one row at a time.
        for i in 0..q_c {
            for j in 0..=i {
                let mut sum = m_mat[j * q_c + i];
                for k in 0..j {
                    sum -= m_mat[i * q_c + k] * m_mat[j * q_c + k];
                }
                if i == j {
                    if !sum.is_finite() || sum <= 0.0 {
                        return None;
                    }
                    m_mat[i * q_c + i] = sum.sqrt();
                } else {
                    m_mat[i * q_c + j] = sum / m_mat[j * q_c + j];
                }
            }
            let (solved, rest) = u_mat.split_at_mut(i * p1);
            let urow = &mut rest[..p1];
            for (srow, &l_ik) in solved.chunks_exact(p1).zip(&m_mat[i * q_c..]) {
                for (d, &s) in urow.iter_mut().zip(srow) {
                    *d -= l_ik * s;
                }
            }
            let pivot = m_mat[i * q_c + i];
            for d in urow {
                *d /= pivot;
            }
        }
        let logdet = cholesky_logdet(m_mat, q_c);
        self.add_cross_products(c_idx, work, sink);
        Some(logdet)
    }

    /// Add the packed upper triangle of `[X_c y_c]' [X_c y_c] - U'U` to `sink`, with `U` in
    /// `work.u_mat`.
    fn add_cross_products(&self, c_idx: usize, work: &mut ClusterWork, sink: &mut [f64]) {
        let cl = &self.hierarchy.top_clusters[c_idx];
        let p1 = self.px + 1;
        let ClusterWork {
            u_mat,
            moments,
            dot,
            ..
        } = work;
        let q_c = u_mat.len() / p1;
        let len = self.moments_len();
        let cross: &[f64] = if self.moments.is_empty() {
            moments.clear();
            moments.resize(len, 0.0);
            self.add_moments(&cl.obs, moments);
            moments
        } else {
            &self.moments[c_idx * len..(c_idx + 1) * len]
        };
        let (mut sink, mut cross) = (sink, cross);
        for j in 0..p1 {
            let (out, sink_tail) = sink.split_at_mut(p1 - j);
            let (own, cross_tail) = cross.split_at(p1 - j);
            if q_c == 1 {
                let uj = u_mat[j];
                for ((s, &v), &um) in out.iter_mut().zip(own).zip(&u_mat[j..]) {
                    *s += v - uj * um;
                }
            } else {
                dot.clear();
                dot.resize(p1 - j, 0.0);
                for urow in u_mat.chunks_exact(p1) {
                    add_scaled(dot, urow[j], &urow[j..]);
                }
                for ((s, &v), &d) in out.iter_mut().zip(own).zip(dot.iter()) {
                    *s += v - d;
                }
            }
            (sink, cross) = (sink_tail, cross_tail);
        }
    }

    /// [`ClusterEval`] of cluster `c_idx`, written over `out`.
    fn eval_cluster(
        &self,
        c_idx: usize,
        l_rel: &[Vec<f64>],
        ar1_rho: Option<f64>,
        work: &mut ClusterWork,
        packed: &mut Vec<f64>,
        out: &mut ClusterEval,
    ) -> Option<()> {
        if self.is_plain() {
            packed.clear();
            packed.resize(self.moments_len(), 0.0);
            out.logdet_v = self.add_plain_cluster(c_idx, l_rel, work, packed)?;
            out.eff_n = self.hierarchy.top_clusters[c_idx].obs.len() as f64;
            out.set_moments(packed);
        } else {
            *out = self.eval_cluster_unit(c_idx, l_rel, ar1_rho)?;
        }
        Some(())
    }

    /// Sum of the [`ClusterEval`]s of all top-level clusters.
    fn eval_all_clusters(&self, l_rel: &[Vec<f64>], ar1_rho: Option<f64>) -> Option<ClusterEval> {
        if let Some(products) = &self.products {
            return products.eval(self, l_rel);
        }
        let mut total = ClusterEval::zeroed(self.px);
        if self.is_plain() {
            let mut work = ClusterWork::default();
            let mut packed = vec![0.0; self.moments_len()];
            for (c, cl) in self.hierarchy.top_clusters.iter().enumerate() {
                total.logdet_v += self.add_plain_cluster(c, l_rel, &mut work, &mut packed)?;
                total.eff_n += cl.obs.len() as f64;
            }
            total.set_moments(&packed);
            return Some(total);
        }
        for c in 0..self.hierarchy.top_clusters.len() {
            let ev = self.eval_cluster_unit(c, l_rel, ar1_rho)?;
            for (dst, &src) in total.xvx.iter_mut().zip(ev.xvx.iter()) {
                *dst += src;
            }
            for (dst, &src) in total.xvy.iter_mut().zip(ev.xvy.iter()) {
                *dst += src;
            }
            total.yvy += ev.yvy;
            total.logdet_v += ev.logdet_v;
            total.eff_n += ev.eff_n;
        }
        Some(total)
    }

    fn k_re_levels(&self) -> usize {
        self.level_designs
            .iter()
            .map(|ld| ld.cov.n_params(ld.q))
            .sum()
    }

    fn has_ar1(&self) -> bool {
        self.ar1_time.is_some()
    }

    fn k_re(&self) -> usize {
        self.k_re_levels() + usize::from(self.has_ar1())
    }

    fn ar1_rho(&self, theta: &[f64]) -> Option<f64> {
        if self.has_ar1() {
            let atr = theta[self.k_re_levels()].clamp(-10.0, 10.0);
            Some(atr.tanh())
        } else {
            None
        }
    }

    /// Build `L_l` per level from relative or absolute optimization parameters `phi_re`.
    fn level_choleskys(&self, phi_re: &[f64]) -> Option<Vec<Vec<f64>>> {
        let mut out = Vec::with_capacity(self.level_designs.len());
        let mut off = 0usize;
        for ld in &self.level_designs {
            let np = ld.cov.n_params(ld.q);
            let l_mat = build_re_cholesky_opt(ld.cov, ld.q, &phi_re[off..off + np])?;
            out.push(l_mat);
            off += np;
        }
        Some(out)
    }

    /// Fill random-effects transformed basis row `b_a = z_a' L_rel[a]` across all levels into `dst`.
    fn fill_re_basis_row(
        &self,
        l_rel: &[Vec<f64>],
        re_prefix: &[usize],
        obs_i: usize,
        dst: &mut [f64],
    ) {
        for (a, ld) in self.level_designs.iter().enumerate() {
            let qa = ld.q;
            if qa == 0 {
                continue;
            }
            let off = re_prefix[a];
            let zrow = &ld.z_mat[obs_i * qa..(obs_i + 1) * qa];
            let la = &l_rel[a];
            for c in 0..qa {
                let mut acc = 0.0;
                for r in c..qa {
                    acc += zrow[r] * la[r * qa + c];
                }
                dst[off + c] = acc;
            }
        }
    }

    /// Integrate out the trailing `q_l` standard-normal coordinates from symmetric PSD `q_mat`
    /// (`s_in x s_in`, `s_out = s_in - q_l`).
    fn schur_elim_tail(q_mat: &[f64], s_in: usize, q_l: usize) -> Option<SchurElimOut> {
        if q_l == 0 {
            return Some(SchurElimOut {
                q_red: q_mat.to_vec(),
                chol_m: Vec::new(),
                q_tail_head: Vec::new(),
                logdet: 0.0,
            });
        }
        let s_out = s_in - q_l;
        let mut m_mat = vec![0.0; q_l * q_l];
        for a in 0..q_l {
            for b in 0..q_l {
                m_mat[a * q_l + b] =
                    q_mat[(s_out + a) * s_in + (s_out + b)] + if a == b { 1.0 } else { 0.0 };
            }
        }
        let chol_m = cholesky_lower(&m_mat, q_l)?;
        let logdet = cholesky_logdet(&chol_m, q_l);
        let mut q_tail_head = vec![0.0; q_l * s_out];
        let mut u_mat = vec![0.0; q_l * s_out];
        let mut col_buf = vec![0.0; q_l];
        for col in 0..s_out {
            for a in 0..q_l {
                let v = q_mat[(s_out + a) * s_in + col];
                q_tail_head[a * s_out + col] = v;
                col_buf[a] = v;
            }
            let sol = cholesky_solve_lower(&chol_m, &col_buf, q_l);
            for a in 0..q_l {
                u_mat[a * s_out + col] = sol[a];
            }
        }
        let mut q_red = vec![0.0; s_out * s_out];
        for r in 0..s_out {
            for c in r..s_out {
                let mut dot = 0.0;
                for a in 0..q_l {
                    dot += u_mat[a * s_out + r] * u_mat[a * s_out + c];
                }
                let val = q_mat[r * s_in + c] - dot;
                q_red[r * s_out + c] = val;
                q_red[c * s_out + r] = val;
            }
        }
        Some(SchurElimOut {
            q_red,
            chol_m,
            q_tail_head,
            logdet,
        })
    }

    /// Exact recursive Schur-complement tree integration for a single top-level cluster under
    /// arbitrary multilevel sampling weights (`obs_weights` at observation level and `level_weights`
    /// at every nested hierarchy level).
    fn eval_weighted_cluster_unit(&self, c_idx: usize, l_rel: &[Vec<f64>]) -> Option<ClusterEval> {
        let cl = &self.hierarchy.top_clusters[c_idx];
        let n_levels = self.level_designs.len();
        let px = self.px;
        let obs_w = self.obs_weights.as_deref();
        let lvl_w = self.level_weights.as_deref().map(|lw| &lw[c_idx]);
        let mut re_prefix = Vec::with_capacity(n_levels + 1);
        re_prefix.push(0usize);
        for ld in &self.level_designs {
            re_prefix.push(re_prefix.last().copied().unwrap_or(0) + ld.q);
        }

        #[allow(clippy::too_many_arguments)]
        fn eval_node(
            data: &MixedModelData,
            cl: &TopCluster,
            l_rel: &[Vec<f64>],
            obs_w: Option<&[f64]>,
            lvl_w: Option<&Vec<Vec<f64>>>,
            re_prefix: &[usize],
            level: usize,
            lid: usize,
            obs_slice: &[usize],
        ) -> Option<(Vec<f64>, f64, f64)> {
            let n_levels = data.level_designs.len();
            let px = data.px;
            let q_l = data.level_designs[level].q;
            let s_in = px + 1 + re_prefix[level] + q_l;
            let mut q_mat = vec![0.0; s_in * s_in];
            let mut eff_n = 0.0;
            let mut logdet = 0.0;

            if level + 1 == n_levels {
                let mut g = vec![0.0; s_in];
                for &k in obs_slice {
                    let obs_i = cl.obs[k];
                    let wi = obs_w.map_or(1.0, |w| w[obs_i]);
                    if wi == 0.0 {
                        continue;
                    }
                    eff_n += wi;
                    g[..px].copy_from_slice(&data.x_mat[obs_i * px..(obs_i + 1) * px]);
                    g[px] = -data.y[obs_i];
                    data.fill_re_basis_row(l_rel, re_prefix, obs_i, &mut g[px + 1..]);
                    for r in 0..s_in {
                        let wgr = wi * g[r];
                        if wgr != 0.0 {
                            for c in r..s_in {
                                q_mat[r * s_in + c] += wgr * g[c];
                            }
                        }
                    }
                }
                for r in 0..s_in {
                    for c in (r + 1)..s_in {
                        q_mat[c * s_in + r] = q_mat[r * s_in + c];
                    }
                }
            } else {
                let mut children: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
                for &k in obs_slice {
                    children
                        .entry(cl.local_ids[level + 1][k])
                        .or_default()
                        .push(k);
                }
                for (child_lid, child_obs) in children {
                    let (cq, cn, cld) = eval_node(
                        data,
                        cl,
                        l_rel,
                        obs_w,
                        lvl_w,
                        re_prefix,
                        level + 1,
                        child_lid,
                        &child_obs,
                    )?;
                    eff_n += cn;
                    logdet += cld;
                    for (dst, &src) in q_mat.iter_mut().zip(cq.iter()) {
                        *dst += src;
                    }
                }
            }

            let mut schur = MixedModelData::schur_elim_tail(&q_mat, s_in, q_l)?;
            logdet += schur.logdet;
            let w_lvl = lvl_w.map_or(1.0, |lw| lw[level][lid]);
            if w_lvl != 1.0 {
                eff_n *= w_lvl;
                logdet *= w_lvl;
                for v in &mut schur.q_red {
                    *v *= w_lvl;
                }
            }
            Some((schur.q_red, eff_n, logdet))
        }

        let all_local: Vec<usize> = (0..cl.obs.len()).collect();
        let (q_root, eff_n, logdet_v) =
            eval_node(self, cl, l_rel, obs_w, lvl_w, &re_prefix, 0, 0, &all_local)?;
        let dim = px + 1;
        let mut xvx = vec![0.0; px * px];
        let mut xvy = vec![0.0; px];
        for r in 0..px {
            xvy[r] = -q_root[r * dim + px];
            for c in 0..px {
                xvx[r * px + c] = q_root[r * dim + c];
            }
        }
        Some(ClusterEval {
            xvx,
            xvy,
            yvy: q_root[px * dim + px],
            logdet_v,
            eff_n,
        })
    }

    /// Evaluate cluster `c` under `V_c = sig2_e * (R_c + Z_c L_rel L_rel' Z_c')`, returning
    /// `(X_c' V_c^{-1} X_c, X_c' V_c^{-1} y_c, y_c' V_c^{-1} y_c, log|V_c|, eff_n)` where `V_c` has
    /// `sig2_e = 1.0` (scaled relative factor `L_rel = L / sig_e`). Covers sampling weights and
    /// AR(1) residuals; other models go through [`Self::add_plain_cluster`].
    fn eval_cluster_unit(
        &self,
        c_idx: usize,
        l_rel: &[Vec<f64>],
        ar1_rho: Option<f64>,
    ) -> Option<ClusterEval> {
        if (self.obs_weights.is_some() || self.level_weights.is_some())
            && !(ar1_rho.is_some() && self.ar1_time.is_some())
        {
            return self.eval_weighted_cluster_unit(c_idx, l_rel);
        }
        let cl = &self.hierarchy.top_clusters[c_idx];
        let ni = cl.obs.len();
        let px = self.px;

        // Total local random effects `q_c = sum_l local_counts[l] * q_l`
        let mut lvl_offsets = Vec::with_capacity(self.level_designs.len());
        let mut q_c = 0usize;
        for (l, ld) in self.level_designs.iter().enumerate() {
            lvl_offsets.push(q_c);
            q_c += cl.local_counts[l] * ld.q;
        }

        // Build `B = Z_c L_rel` (`ni x q_c`)
        let mut b_mat = vec![0.0; ni * q_c];
        for (k, &obs_i) in cl.obs.iter().enumerate() {
            for (l, ld) in self.level_designs.iter().enumerate() {
                let ql = ld.q;
                if ql == 0 {
                    continue;
                }
                let lid = cl.local_ids[l][k];
                let col_off = lvl_offsets[l] + lid * ql;
                let zrow = &ld.z_mat[obs_i * ql..(obs_i + 1) * ql];
                let ll = &l_rel[l];
                // (zrow * L_l)[c] = sum_{r >= c} zrow[r] * L_l[r, c]
                for c in 0..ql {
                    let mut acc = 0.0;
                    for r in c..ql {
                        acc += zrow[r] * ll[r * ql + c];
                    }
                    b_mat[k * q_c + col_off + c] = acc;
                }
            }
        }

        // General AR(1) residual correlation path: `V_c = R_c + B B'` (`ni x ni`), scoped to the
        // lowest-level group in nested models (`ar1_lvl`) so distinct nested sub-groups are independent.
        if let (Some(rho), Some(t_vec)) = (ar1_rho, self.ar1_time.as_deref()) {
            let ar1_lvl = self.level_designs.len().checked_sub(1);
            let mut v_mat = vec![0.0; ni * ni];
            for a in 0..ni {
                let ta = t_vec[cl.obs[a]];
                let ga = ar1_lvl.map_or(0, |ll| cl.local_ids[ll][a]);
                let ba = &b_mat[a * q_c..(a + 1) * q_c];
                for b in a..ni {
                    let gb = ar1_lvl.map_or(0, |ll| cl.local_ids[ll][b]);
                    let r_ab = if ga != gb {
                        0.0
                    } else if a == b {
                        1.0
                    } else {
                        let tb = t_vec[cl.obs[b]];
                        let dt = (ta - tb).abs();
                        if dt == 0.0 {
                            1.0
                        } else if rho == 0.0 {
                            0.0
                        } else {
                            let d_int = dt.round() as i32;
                            if (dt - (d_int as f64)).abs() < 1e-9 {
                                rho.powi(d_int)
                            } else if rho > 0.0 {
                                rho.powf(dt)
                            } else {
                                return None;
                            }
                        }
                    };
                    let bb = &b_mat[b * q_c..(b + 1) * q_c];
                    // A row of `B` is zero outside the columns of its own groups.
                    let mut bbt = 0.0;
                    for (l, ld) in self.level_designs.iter().enumerate() {
                        let group = cl.local_ids[l][a];
                        if cl.local_ids[l][b] == group {
                            let first = lvl_offsets[l] + group * ld.q;
                            for (u, v) in ba[first..first + ld.q].iter().zip(&bb[first..]) {
                                bbt += u * v;
                            }
                        }
                    }
                    let val = r_ab + bbt;
                    v_mat[a * ni + b] = val;
                    v_mat[b * ni + a] = val;
                }
            }
            let chol_v = cholesky_lower(&v_mat, ni)?;
            let logdet_v = cholesky_logdet(&chol_v, ni);
            let y_c: Vec<f64> = cl.obs.iter().map(|&obs_i| self.y[obs_i]).collect();
            let uy = cholesky_solve_lower(&chol_v, &y_c, ni);
            let mut ux = vec![0.0; ni * px];
            let mut col_buf = vec![0.0; ni];
            for j in 0..px {
                for (k, &obs_i) in cl.obs.iter().enumerate() {
                    col_buf[k] = self.x_mat[obs_i * px + j];
                }
                let sol = cholesky_solve_lower(&chol_v, &col_buf, ni);
                for k in 0..ni {
                    ux[k * px + j] = sol[k];
                }
            }
            let yvy: f64 = uy.iter().map(|v| v * v).sum();
            let mut xvy = vec![0.0; px];
            let mut xvx = vec![0.0; px * px];
            for k in 0..ni {
                let uyk = uy[k];
                let uxk = &ux[k * px..(k + 1) * px];
                for j in 0..px {
                    xvy[j] += uxk[j] * uyk;
                    for m in j..px {
                        xvx[j * px + m] += uxk[j] * uxk[m];
                    }
                }
            }
            for j in 0..px {
                for m in (j + 1)..px {
                    xvx[m * px + j] = xvx[j * px + m];
                }
            }
            let w_top = self
                .level_weights
                .as_deref()
                .and_then(|lw| lw.get(c_idx))
                .and_then(|lvls| lvls.first())
                .and_then(|v| v.first())
                .copied()
                .unwrap_or(1.0);
            if w_top != 1.0 {
                for v in &mut xvx {
                    *v *= w_top;
                }
                for v in &mut xvy {
                    *v *= w_top;
                }
            }
            return Some(ClusterEval {
                xvx,
                xvy,
                yvy: yvy * w_top,
                logdet_v: logdet_v * w_top,
                eff_n: (ni as f64) * w_top,
            });
        }
        None
    }

    /// Profile log-likelihood (ML or REML) as a function of relative RE parameters `theta_rel`
    /// (`lns_rel = ln(sd / sig_e)`, `atr` unchanged). Returns `(ll, beta_hat, lnsig_e_hat)`.
    fn profile_ll(&self, theta_rel: &[f64]) -> Option<(f64, Vec<f64>, f64)> {
        let l_rel = self.level_choleskys(theta_rel)?;
        let (ll, beta, lnsig_e, _) = self.profile_at(theta_rel, &l_rel)?;
        Some((ll, beta, lnsig_e))
    }

    /// [`Self::profile_ll`] and its derivatives, `None` if differences are as fast.
    #[allow(clippy::option_option)]
    fn profile_ll_and_grad(&self, theta_rel: &[f64]) -> Option<Option<(f64, Vec<f64>)>> {
        let products = self.products.as_ref().filter(|p| p.has_slopes())?;
        let found = || {
            let l_rel = self.level_choleskys(theta_rel)?;
            let (ll, beta, lnsig_e, chol_xvx) = self.profile_at(theta_rel, &l_rel)?;
            let inv_sig2 = (-2.0 * lnsig_e).exp();
            let chol = chol_xvx.as_deref().filter(|_| self.reml);
            let slopes = products.variance_slopes(self, &l_rel, &beta, inv_sig2, chol)?;
            // The sum over the levels of `slopes` times `T T'`.
            let along = |at: &[f64]| -> Option<f64> {
                let levels = self.level_choleskys(at)?;
                let mut sum = 0.0;
                for ((ld, l), slopes) in self.level_designs.iter().zip(&levels).zip(&slopes) {
                    let rows = || l.chunks_exact(ld.q.max(1));
                    for (a, slopes) in rows().zip(slopes.chunks_exact(ld.q.max(1))) {
                        sum += rows().zip(slopes).map(|(b, s)| s * dot(a, b)).sum::<f64>();
                    }
                }
                Some(sum)
            };
            // It is smooth and costs nothing, so four points give all digits.
            let slope = |j: usize| {
                let h = 1e-3 * theta_rel[j].abs().max(1.0);
                let at = |steps: f64| {
                    let mut moved = theta_rel.to_vec();
                    moved[j] += steps * h;
                    along(&moved)
                };
                let near = at(1.0)? - at(-1.0)?;
                let far = at(2.0)? - at(-2.0)?;
                Some((8.0 * near - far) / (12.0 * h))
            };
            let grad = (0..theta_rel.len())
                .map(slope)
                .collect::<Option<Vec<f64>>>()?;
            Some((ll, grad))
        };
        Some(found())
    }

    /// [`Self::profile_ll`] for the Cholesky factors `l_rel` of `theta_rel`, and the Cholesky factor
    /// of `X' V_unit^{-1} X`.
    #[allow(clippy::type_complexity)]
    fn profile_at(
        &self,
        theta_rel: &[f64],
        l_rel: &[Vec<f64>],
    ) -> Option<(f64, Vec<f64>, f64, Option<Vec<f64>>)> {
        let rho = self.ar1_rho(theta_rel);
        let px = self.px;
        let ClusterEval {
            xvx,
            xvy,
            yvy,
            logdet_v: logdet_sum,
            eff_n: eff_n_sum,
        } = self.eval_all_clusters(l_rel, rho)?;
        let chol_xvx = if px > 0 {
            Some(cholesky_lower(&xvx, px)?)
        } else {
            None
        };
        let beta = if let Some(ref cx) = chol_xvx {
            cholesky_solve(cx, &xvy, px)
        } else {
            Vec::new()
        };
        // Residual quadratic form `r' V_unit^{-1} r = y' V_unit^{-1} y - beta' X' V_unit^{-1} y`
        let mut qform = yvy;
        for j in 0..px {
            qform -= beta[j] * xvy[j];
        }
        if !qform.is_finite() || qform <= 1e-30 || eff_n_sum <= 0.0 {
            return None;
        }
        let df = if self.reml {
            (self.n.saturating_sub(px)).max(1) as f64
        } else {
            eff_n_sum
        };
        let sig2_e = qform / df;
        let lnsig_e = 0.5 * sig2_e.ln();
        let two_pi = 2.0 * std::f64::consts::PI;
        let ll = if self.reml {
            let logdet_xvx = chol_xvx.as_ref().map_or(0.0, |cx| cholesky_logdet(cx, px));
            -0.5 * (df * (two_pi.ln() + sig2_e.ln() + 1.0) + logdet_sum + logdet_xvx)
        } else {
            -0.5 * (df * (two_pi.ln() + sig2_e.ln() + 1.0) + logdet_sum)
        };
        if ll.is_finite() {
            Some((ll, beta, lnsig_e, chol_xvx))
        } else {
            None
        }
    }

    /// Profile (concentrated) ML/REML log-likelihood as a function of absolute variance parameters
    /// `(theta_abs, lnsig_e)` with `beta = beta_gls(theta_abs, lnsig_e)` profiled out.
    ///
    /// Matches Stata `mixed`'s variance-component Hessian block `-d^2 ell_prof / d(theta_abs, lnsig_e)^2`.
    fn profile_ll_abs(&self, theta_abs: &[f64], lnsig_e: f64) -> Option<f64> {
        if !lnsig_e.is_finite() || lnsig_e.abs() > 300.0 {
            return None;
        }
        let theta_rel = self.abs_to_rel(theta_abs, lnsig_e);
        let l_rel = self.level_choleskys(&theta_rel)?;
        let rho = self.ar1_rho(&theta_rel);
        let sig2_e = (2.0 * lnsig_e).exp();
        let inv_sig2 = 1.0 / sig2_e;
        let two_pi_ln = (2.0 * std::f64::consts::PI).ln();
        let px = self.px;

        let ClusterEval {
            xvx,
            xvy,
            yvy,
            logdet_v: logdet_sum,
            eff_n: eff_n_sum,
        } = self.eval_all_clusters(&l_rel, rho)?;
        let chol_xvx = if px > 0 {
            Some(cholesky_lower(&xvx, px)?)
        } else {
            None
        };
        let beta = if let Some(ref cx) = chol_xvx {
            cholesky_solve(cx, &xvy, px)
        } else {
            Vec::new()
        };
        let mut qform = yvy;
        for j in 0..px {
            qform -= beta[j] * xvy[j];
        }
        if !qform.is_finite() || qform < 0.0 {
            return None;
        }
        let nf = eff_n_sum;
        let ml = -0.5 * (nf * (two_pi_ln + 2.0 * lnsig_e) + logdet_sum + qform * inv_sig2);
        let total = if self.reml {
            let logdet_xvx_scaled = chol_xvx.as_ref().map_or(0.0, |cx| {
                cholesky_logdet(cx, px) - (px as f64) * 2.0 * lnsig_e
            });
            ml - 0.5 * logdet_xvx_scaled + 0.5 * (px as f64) * two_pi_ln
        } else {
            ml
        };
        total.is_finite().then_some(total)
    }

    /// Evaluate per-cluster log-likelihoods `ll_c(beta, theta_abs, lnsig_e)` under full ML (for
    /// exact full Hessian and cluster-robust sandwich scores) at each of `betas`, and the scaled
    /// `X' V^{-1} X`. Under REML, the joint log-likelihood adds `-0.5 * log|X' V^{-1} X|`; a
    /// coefficient vector whose joint log-likelihood is not finite yields `None`.
    ///
    /// The clusters are evaluated once, because their cross products do not depend on `beta`.
    fn cluster_lls_at(
        &self,
        betas: &[Vec<f64>],
        theta_abs: &[f64],
        lnsig_e: f64,
    ) -> Option<(Vec<ClusterLls>, Vec<f64>)> {
        if !lnsig_e.is_finite() || lnsig_e.abs() > 300.0 {
            return None;
        }
        // Convert absolute `theta_abs` to relative `theta_rel` (subtract `lnsig_e` from log-SDs)
        let theta_rel = self.abs_to_rel(theta_abs, lnsig_e);
        let l_rel = self.level_choleskys(&theta_rel)?;
        let rho = self.ar1_rho(&theta_rel);
        let inv_sig2 = 1.0 / (2.0 * lnsig_e).exp();
        let two_pi_ln = (2.0 * std::f64::consts::PI).ln();
        let px = self.px;

        let g0 = self.hierarchy.top_clusters.len();
        let mut lls: Vec<ClusterLls> = vec![Some(Vec::new()); betas.len()];
        let mut xvx_total = vec![0.0; px * px];
        if let Some(products) = &self.products {
            let ev = products.eval(self, &l_rel)?;
            for (dst, &src) in xvx_total.iter_mut().zip(&ev.xvx) {
                *dst = src * inv_sig2;
            }
            for (beta, slot) in betas.iter().zip(&mut lls) {
                let cluster_lls = products.group_lls(self, &l_rel, beta, lnsig_e)?;
                let finite = cluster_lls.iter().all(|ll| ll.is_finite());
                *slot = finite.then_some(cluster_lls);
            }
        } else {
            let (mut work, mut packed) = (ClusterWork::default(), Vec::new());
            let mut ev = ClusterEval::zeroed(px);
            for c in 0..g0 {
                self.eval_cluster(c, &l_rel, rho, &mut work, &mut packed, &mut ev)?;
                for (dst, &src) in xvx_total.iter_mut().zip(&ev.xvx) {
                    *dst += src * inv_sig2;
                }
                for (beta, slot) in betas.iter().zip(&mut lls) {
                    if let Some(cluster_lls) = slot {
                        let ll_c = ev.loglik(beta, lnsig_e, inv_sig2);
                        if ll_c.is_finite() {
                            cluster_lls.push(ll_c);
                        } else {
                            *slot = None;
                        }
                    }
                }
            }
        }
        let logdet_xvx = if self.reml && px > 0 {
            cholesky_logdet(&cholesky_lower(&xvx_total, px)?, px)
        } else {
            0.0
        };
        for slot in &mut lls {
            *slot = slot.take().filter(|cluster_lls| {
                let total_ml = cluster_lls.iter().fold(0.0, |acc, ll| acc + ll);
                let total_ll = if self.reml {
                    total_ml - 0.5 * logdet_xvx + 0.5 * (px as f64) * two_pi_ln
                } else {
                    total_ml
                };
                total_ll.is_finite()
            });
        }
        Some((lls, xvx_total))
    }

    fn abs_to_rel(&self, theta_abs: &[f64], lnsig_e: f64) -> Vec<f64> {
        let mut rel = theta_abs.to_vec();
        let inv_sig = (-lnsig_e).exp();
        let mut off = 0usize;
        for ld in &self.level_designs {
            let np = ld.cov.n_params(ld.q);
            match ld.cov {
                ReCovType::Independent => {
                    for k in 0..ld.q {
                        rel[off + k] -= lnsig_e;
                    }
                }
                ReCovType::Identity | ReCovType::Exchangeable => {
                    if ld.q > 0 {
                        rel[off] -= lnsig_e;
                    }
                }
                ReCovType::Unstructured => {
                    for k in 0..ld.q {
                        rel[off + k] -= lnsig_e;
                    }
                    for k in ld.q..np {
                        rel[off + k] *= inv_sig;
                    }
                }
            }
            off += np;
        }
        rel
    }

    fn rel_to_abs(&self, theta_rel: &[f64], lnsig_e: f64) -> Vec<f64> {
        let mut abs = theta_rel.to_vec();
        let sig_e = lnsig_e.exp();
        let mut off = 0usize;
        for ld in &self.level_designs {
            let np = ld.cov.n_params(ld.q);
            match ld.cov {
                ReCovType::Independent => {
                    for k in 0..ld.q {
                        abs[off + k] += lnsig_e;
                    }
                }
                ReCovType::Identity | ReCovType::Exchangeable => {
                    if ld.q > 0 {
                        abs[off] += lnsig_e;
                    }
                }
                ReCovType::Unstructured => {
                    for k in 0..ld.q {
                        abs[off + k] += lnsig_e;
                    }
                    for k in ld.q..np {
                        abs[off + k] *= sig_e;
                    }
                }
            }
            off += np;
        }
        abs
    }

    /// Total effective weighted observation count (`sum_c ev_c.eff_n`, equal to `self.n` when
    /// unweighted).
    fn eff_n_total(&self) -> f64 {
        if self.obs_weights.is_none() && self.level_weights.is_none() {
            return self.n as f64;
        }
        let obs_w = self.obs_weights.as_deref();
        let lvl_w = self.level_weights.as_deref();
        let mut total = 0.0;
        for (c_idx, cl) in self.hierarchy.top_clusters.iter().enumerate() {
            for (k, &obs_i) in cl.obs.iter().enumerate() {
                let mut w = obs_w.map_or(1.0, |ow| ow[obs_i]);
                if let Some(lw) = lvl_w {
                    for (l, l_vec) in lw[c_idx].iter().enumerate() {
                        w *= l_vec[cl.local_ids[l][k]];
                    }
                }
                total += w;
            }
        }
        total
    }

    /// Exact weighted posterior-mode BLUP random effects via upward Schur-complement reduction and
    /// downward back-substitution along each top-level cluster tree (including exact conditional
    /// posterior SEs `reses` propagated top-down via `Sigma_node = sig2_e * H^{-1} + A Sigma_anc A'`).
    fn compute_blups_weighted(
        &self,
        beta: &[f64],
        l_rel: &[Vec<f64>],
        lnsig_e: f64,
        z_transforms: &[ReLevelTransform],
    ) -> Option<BlupResult> {
        let n_levels = self.level_designs.len();
        let px = self.px;
        let sig2_e = (2.0 * lnsig_e).exp();
        let obs_w = self.obs_weights.as_deref();
        let lvl_w = self.level_weights.as_deref();
        let mut re_prefix = Vec::with_capacity(n_levels + 1);
        re_prefix.push(0usize);
        for ld in &self.level_designs {
            re_prefix.push(re_prefix.last().copied().unwrap_or(0) + ld.q);
        }
        let total_re = *re_prefix.last().unwrap_or(&0);
        let mut re_cols = vec![vec![0.0; self.n]; total_re];
        let mut se_cols = vec![vec![0.0; self.n]; total_re];
        let mut al_ll_all: Vec<Vec<f64>> = Vec::with_capacity(n_levels);
        for (l, ld) in self.level_designs.iter().enumerate() {
            let ql = ld.q;
            let a_mat = z_transforms[l].inv_matrix();
            al_ll_all.push(matmul(&a_mat, &l_rel[l], ql, ql, ql));
        }

        struct BlupNode {
            level: usize,
            obs_local: Vec<usize>,
            chol_m: Vec<f64>,
            q_tail_head: Vec<f64>,
            s_out: usize,
            q_l: usize,
            children: Vec<BlupNode>,
        }

        #[allow(clippy::too_many_arguments)]
        fn build_blup_tree(
            data: &MixedModelData,
            cl: &TopCluster,
            resids: &[f64],
            l_rel: &[Vec<f64>],
            obs_w: Option<&[f64]>,
            lvl_w: Option<&Vec<Vec<f64>>>,
            re_prefix: &[usize],
            level: usize,
            lid: usize,
            obs_slice: &[usize],
        ) -> Option<(Vec<f64>, BlupNode)> {
            let n_levels = data.level_designs.len();
            let q_l = data.level_designs[level].q;
            let s_out = 1 + re_prefix[level];
            let s_in = s_out + q_l;
            let mut q_mat = vec![0.0; s_in * s_in];
            let mut child_nodes = Vec::new();

            if level + 1 == n_levels {
                let mut g = vec![0.0; s_in];
                for &k in obs_slice {
                    let obs_i = cl.obs[k];
                    let wi = obs_w.map_or(1.0, |w| w[obs_i]);
                    if wi == 0.0 {
                        continue;
                    }
                    g[0] = -resids[k];
                    data.fill_re_basis_row(l_rel, re_prefix, obs_i, &mut g[1..]);
                    for r in 0..s_in {
                        let wgr = wi * g[r];
                        if wgr != 0.0 {
                            for c in r..s_in {
                                q_mat[r * s_in + c] += wgr * g[c];
                            }
                        }
                    }
                }
                for r in 0..s_in {
                    for c in (r + 1)..s_in {
                        q_mat[c * s_in + r] = q_mat[r * s_in + c];
                    }
                }
            } else {
                let mut grouped: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
                for &k in obs_slice {
                    grouped
                        .entry(cl.local_ids[level + 1][k])
                        .or_default()
                        .push(k);
                }
                for (child_lid, child_obs) in grouped {
                    let (cq, cnode) = build_blup_tree(
                        data,
                        cl,
                        resids,
                        l_rel,
                        obs_w,
                        lvl_w,
                        re_prefix,
                        level + 1,
                        child_lid,
                        &child_obs,
                    )?;
                    for (dst, &src) in q_mat.iter_mut().zip(cq.iter()) {
                        *dst += src;
                    }
                    child_nodes.push(cnode);
                }
            }

            let SchurElimOut {
                mut q_red,
                chol_m,
                q_tail_head,
                ..
            } = MixedModelData::schur_elim_tail(&q_mat, s_in, q_l)?;
            let w_lvl = lvl_w.map_or(1.0, |lw| lw[level][lid]);
            if w_lvl != 1.0 {
                for v in &mut q_red {
                    *v *= w_lvl;
                }
            }
            Some((
                q_red,
                BlupNode {
                    level,
                    obs_local: obs_slice.to_vec(),
                    chol_m,
                    q_tail_head,
                    s_out,
                    q_l,
                    children: child_nodes,
                },
            ))
        }

        #[allow(clippy::too_many_arguments)]
        fn solve_blup_down(
            cl: &TopCluster,
            node: &BlupNode,
            state: &[f64],
            anc_cov: &[f64],
            sig2_e: f64,
            al_ll_all: &[Vec<f64>],
            re_prefix: &[usize],
            re_cols: &mut [Vec<f64>],
            se_cols: &mut [Vec<f64>],
        ) {
            let l = node.level;
            let ql = node.q_l;
            let p_anc = state.len().saturating_sub(1);
            let mut v_hat = Vec::new();
            let mut sigma_node = Vec::new();
            let mut a_sig_anc = Vec::new();
            if ql > 0 {
                let mut rhs = vec![0.0; ql];
                for (a, rhs_a) in rhs.iter_mut().enumerate().take(ql) {
                    let row = &node.q_tail_head[a * node.s_out..(a + 1) * node.s_out];
                    let acc: f64 = row
                        .iter()
                        .zip(state.iter().take(node.s_out))
                        .map(|(&q, &s)| q * s)
                        .sum();
                    *rhs_a = -acc;
                }
                v_hat = cholesky_solve(&node.chol_m, &rhs, ql);
                let h_inv = cholesky_inv(&node.chol_m, ql);
                sigma_node = h_inv.iter().map(|&v| sig2_e * v).collect();
                if p_anc > 0 {
                    // `A = -H^{-1} K_anc` (`ql x p_anc`), where `K_anc` is cols `1..s_out` of `q_tail_head`.
                    let mut k_anc = vec![0.0; ql * p_anc];
                    for r in 0..ql {
                        let src = &node.q_tail_head[r * node.s_out + 1..r * node.s_out + 1 + p_anc];
                        k_anc[r * p_anc..(r + 1) * p_anc].copy_from_slice(src);
                    }
                    let mut a_mat = matmul(&h_inv, &k_anc, ql, ql, p_anc);
                    for v in &mut a_mat {
                        *v = -*v;
                    }
                    a_sig_anc = matmul(&a_mat, anc_cov, ql, p_anc, p_anc);
                    for r in 0..ql {
                        for c in r..ql {
                            let mut add = 0.0;
                            for j in 0..p_anc {
                                add += a_sig_anc[r * p_anc + j] * a_mat[c * p_anc + j];
                            }
                            sigma_node[r * ql + c] += add;
                            if r != c {
                                sigma_node[c * ql + r] += add;
                            }
                        }
                    }
                }
            }

            let out_base = re_prefix[l];
            if ql > 0 {
                let al_ll = &al_ll_all[l];
                let mut se_node = vec![0.0; ql];
                for r in 0..ql {
                    let mut var_r = 0.0;
                    for a in 0..ql {
                        let lra = al_ll[r * ql + a];
                        if lra == 0.0 {
                            continue;
                        }
                        for c in 0..ql {
                            var_r += lra * sigma_node[a * ql + c] * al_ll[r * ql + c];
                        }
                    }
                    se_node[r] = var_r.max(0.0).sqrt();
                }
                for &k in &node.obs_local {
                    let obs_i = cl.obs[k];
                    for r in 0..ql {
                        let mut u_orig_r = 0.0;
                        for c in 0..ql {
                            u_orig_r += al_ll[r * ql + c] * v_hat[c];
                        }
                        re_cols[out_base + r][obs_i] = u_orig_r;
                        se_cols[out_base + r][obs_i] = se_node[r];
                    }
                }
            }

            if !node.children.is_empty() {
                let mut next_state = Vec::with_capacity(state.len() + v_hat.len());
                next_state.extend_from_slice(state);
                next_state.extend_from_slice(&v_hat);
                let next_p = p_anc + ql;
                let mut next_cov = vec![0.0; next_p * next_p];
                for r in 0..p_anc {
                    for c in 0..p_anc {
                        next_cov[r * next_p + c] = anc_cov[r * p_anc + c];
                    }
                }
                for r in 0..ql {
                    for c in 0..p_anc {
                        let v = a_sig_anc[r * p_anc + c];
                        next_cov[(p_anc + r) * next_p + c] = v;
                        next_cov[c * next_p + (p_anc + r)] = v;
                    }
                    for c in 0..ql {
                        next_cov[(p_anc + r) * next_p + (p_anc + c)] = sigma_node[r * ql + c];
                    }
                }
                for ch in &node.children {
                    solve_blup_down(
                        cl,
                        ch,
                        &next_state,
                        &next_cov,
                        sig2_e,
                        al_ll_all,
                        re_prefix,
                        re_cols,
                        se_cols,
                    );
                }
            }
        }

        for (c_idx, cl) in self.hierarchy.top_clusters.iter().enumerate() {
            let resids: Vec<f64> = cl
                .obs
                .iter()
                .map(|&obs_i| {
                    let xb: f64 = self.x_mat[obs_i * px..(obs_i + 1) * px]
                        .iter()
                        .zip(beta.iter())
                        .map(|(&x, &bj)| x * bj)
                        .sum();
                    self.y[obs_i] - xb
                })
                .collect();
            let all_local: Vec<usize> = (0..cl.obs.len()).collect();
            let (_, root) = build_blup_tree(
                self,
                cl,
                &resids,
                l_rel,
                obs_w,
                lvl_w.map(|lw| &lw[c_idx]),
                &re_prefix,
                0,
                0,
                &all_local,
            )?;
            solve_blup_down(
                cl,
                &root,
                &[1.0],
                &[],
                sig2_e,
                &al_ll_all,
                &re_prefix,
                &mut re_cols,
                &mut se_cols,
            );
        }
        Some((re_cols, se_cols))
    }

    /// Compute BLUP random effects `u_hat` (`n x total_q`) and conditional SEs `reses` (`n x total_q`)
    /// in original `Z` coordinates across all levels for `predict, fitted | reffects | reses | residuals | rstandard`.
    /// Under REML, includes Henderson's MME fixed-effects uncertainty term
    /// `K (X' V^{-1} X)^{-1} K'` (`K = L M^{-1} B_c' X_c`).
    fn compute_blups(
        &self,
        beta: &[f64],
        theta_abs: &[f64],
        lnsig_e: f64,
        xvx_opt: &[f64],
        z_transforms: &[ReLevelTransform],
    ) -> Option<BlupResult> {
        let theta_rel = self.abs_to_rel(theta_abs, lnsig_e);
        let l_rel = self.level_choleskys(&theta_rel)?;
        if (self.obs_weights.is_some() || self.level_weights.is_some()) && self.ar1_time.is_none() {
            return self.compute_blups_weighted(beta, &l_rel, lnsig_e, z_transforms);
        }
        let rho_opt = self.ar1_rho(&theta_rel);
        let sig_e = lnsig_e.exp();
        let sig2_e = sig_e * sig_e;
        let px = self.px;
        let v_beta = if self.reml && px > 0 {
            invert_sym(xvx_opt, px)
        } else {
            None
        };
        if self.sparse {
            return self.compute_blups_sparse(
                beta,
                &l_rel,
                sig2_e,
                v_beta.as_deref(),
                z_transforms,
            );
        }
        let total_re: usize = self.level_designs.iter().map(|ld| ld.q).sum();
        let mut re_cols = vec![vec![0.0; self.n]; total_re];
        let mut se_cols = vec![vec![0.0; self.n]; total_re];

        for cl in &self.hierarchy.top_clusters {
            let ni = cl.obs.len();
            let mut lvl_offsets = Vec::with_capacity(self.level_designs.len());
            let mut q_c = 0usize;
            for (l, ld) in self.level_designs.iter().enumerate() {
                lvl_offsets.push(q_c);
                q_c += cl.local_counts[l] * ld.q;
            }
            let mut b_mat = vec![0.0; ni * q_c];
            let mut r_vec = vec![0.0; ni];
            for (k, &obs_i) in cl.obs.iter().enumerate() {
                let xb: f64 = self.x_mat[obs_i * px..(obs_i + 1) * px]
                    .iter()
                    .zip(beta.iter())
                    .map(|(&x, &bj)| x * bj)
                    .sum();
                r_vec[k] = self.y[obs_i] - xb;
                for (l, ld) in self.level_designs.iter().enumerate() {
                    let ql = ld.q;
                    if ql == 0 {
                        continue;
                    }
                    let lid = cl.local_ids[l][k];
                    let col_off = lvl_offsets[l] + lid * ql;
                    let zrow = &ld.z_mat[obs_i * ql..(obs_i + 1) * ql];
                    let ll = &l_rel[l];
                    for c in 0..ql {
                        let mut acc = 0.0;
                        for r in c..ql {
                            acc += zrow[r] * ll[r * ql + c];
                        }
                        b_mat[k * q_c + col_off + c] = acc;
                    }
                }
            }
            // Whiten `B_c` and `r_vec` by `R_c^{-1/2}` when AR(1) residuals are active (scoped to
            // the lowest-level group in nested models).
            let mut b_eff = b_mat;
            let mut r_eff = r_vec;
            if let (Some(rho), Some(t_vec)) = (rho_opt, self.ar1_time.as_deref()) {
                let ar1_lvl = self.level_designs.len().checked_sub(1);
                let mut r_mat = vec![0.0; ni * ni];
                for a in 0..ni {
                    let ta = t_vec[cl.obs[a]];
                    let ga = ar1_lvl.map_or(0, |ll| cl.local_ids[ll][a]);
                    for b in a..ni {
                        let gb = ar1_lvl.map_or(0, |ll| cl.local_ids[ll][b]);
                        let rab = if ga != gb {
                            0.0
                        } else if a == b {
                            1.0
                        } else {
                            let dt = (ta - t_vec[cl.obs[b]]).abs();
                            if dt == 0.0 {
                                1.0
                            } else if rho == 0.0 {
                                0.0
                            } else {
                                rho.powi(dt.round() as i32)
                            }
                        };
                        r_mat[a * ni + b] = rab;
                        r_mat[b * ni + a] = rab;
                    }
                }
                let chol_r = cholesky_lower(&r_mat, ni)?;
                r_eff = cholesky_solve_lower(&chol_r, &r_eff, ni);
                let mut col_buf = vec![0.0; ni];
                for col in 0..q_c {
                    for k in 0..ni {
                        col_buf[k] = b_eff[k * q_c + col];
                    }
                    let sol = cholesky_solve_lower(&chol_r, &col_buf, ni);
                    for k in 0..ni {
                        b_eff[k * q_c + col] = sol[k];
                    }
                }
            }
            let b_mat = b_eff;
            let r_vec = r_eff;
            let mut m_mat = vec![0.0; q_c * q_c];
            for a in 0..q_c {
                m_mat[a * q_c + a] = 1.0;
            }
            for k in 0..ni {
                let brow = &b_mat[k * q_c..(k + 1) * q_c];
                for a in 0..q_c {
                    let ba = brow[a];
                    if ba == 0.0 {
                        continue;
                    }
                    for c in a..q_c {
                        m_mat[a * q_c + c] += ba * brow[c];
                    }
                }
            }
            for a in 0..q_c {
                for c in (a + 1)..q_c {
                    m_mat[c * q_c + a] = m_mat[a * q_c + c];
                }
            }
            let chol_m = cholesky_lower(&m_mat, q_c)?;
            let m_inv = cholesky_inv(&chol_m, q_c);

            // Under REML, compute `extra_v = (M^{-1} B_c' X_c) (X' V^{-1} X)^{-1} (X_c' B_c M^{-1})`
            // so `Cov(u_hat - u) = L_rel * (sig2_e * M^{-1} + extra_v) * L_rel'`!
            let mut v_cov_scaled = vec![0.0; q_c * q_c];
            for idx in 0..(q_c * q_c) {
                v_cov_scaled[idx] = sig2_e * m_inv[idx];
            }
            if let Some(ref vb) = v_beta {
                // `btx = B_c' X_c` (`q_c x px`)
                let mut btx = vec![0.0; q_c * px];
                for (k, &obs_i) in cl.obs.iter().enumerate() {
                    let brow = &b_mat[k * q_c..(k + 1) * q_c];
                    let xrow = &self.x_mat[obs_i * px..(obs_i + 1) * px];
                    for a in 0..q_c {
                        let ba = brow[a];
                        if ba == 0.0 {
                            continue;
                        }
                        for j in 0..px {
                            btx[a * px + j] += ba * xrow[j];
                        }
                    }
                }
                let k_mat = matmul(&m_inv, &btx, q_c, q_c, px); // q_c x px
                let k_vb = matmul(&k_mat, vb, q_c, px, px); // q_c x px
                for a in 0..q_c {
                    for c in a..q_c {
                        let mut acc = 0.0;
                        for j in 0..px {
                            acc += k_vb[a * px + j] * k_mat[c * px + j];
                        }
                        v_cov_scaled[a * q_c + c] += acc;
                        if a != c {
                            v_cov_scaled[c * q_c + a] += acc;
                        }
                    }
                }
            }

            let mut btr = vec![0.0; q_c];
            for k in 0..ni {
                for a in 0..q_c {
                    btr[a] += b_mat[k * q_c + a] * r_vec[k];
                }
            }
            let v_hat = cholesky_solve(&chol_m, &btr, q_c);

            // Map back to each level & observation (transforming `u_orig = A_l * L_rel * v_hat`
            // so centered+scaled `Unstructured` random slopes & intercepts have exact BLUPs and SEs)
            let mut out_col_base = 0usize;
            for (l, ld) in self.level_designs.iter().enumerate() {
                let ql = ld.q;
                let ll = &l_rel[l];
                let a_mat = z_transforms[l].inv_matrix();
                let al_ll = matmul(&a_mat, ll, ql, ql, ql);
                for (k, &obs_i) in cl.obs.iter().enumerate() {
                    let lid = cl.local_ids[l][k];
                    let col_off = lvl_offsets[l] + lid * ql;
                    for r in 0..ql {
                        let mut u_orig_r = 0.0;
                        for c in 0..ql {
                            u_orig_r += al_ll[r * ql + c] * v_hat[col_off + c];
                        }
                        re_cols[out_col_base + r][obs_i] = u_orig_r;

                        let mut var_r = 0.0;
                        for a in 0..ql {
                            let lra = al_ll[r * ql + a];
                            if lra == 0.0 {
                                continue;
                            }
                            for c in 0..ql {
                                var_r += lra
                                    * v_cov_scaled[(col_off + a) * q_c + (col_off + c)]
                                    * al_ll[r * ql + c];
                            }
                        }
                        se_cols[out_col_base + r][obs_i] = var_r.max(0.0).sqrt();
                    }
                }
                out_col_base += ql;
            }
        }
        Some((re_cols, se_cols))
    }
}

/// Estimates and standard errors of the random effects of a level's cells, in the coordinates of
/// the effects' own variables.
struct CellEffects {
    est: Vec<f64>,
    se: Vec<f64>,
}

impl CellEffects {
    /// Map the standardized effects `v` of level `l` and their covariances to the level's own
    /// coordinates by `a_mat` (`q x q`).  `cov` gives covariances of two columns of `effects`.
    fn new(
        effects: &CrossedCluster<'_>,
        l: usize,
        a_mat: &[f64],
        v: &[f64],
        cov: impl Fn(usize, usize) -> f64,
    ) -> Self {
        let q = effects.designs[l].q;
        let (mut est, mut se) = (Vec::new(), Vec::new());
        for cell in 0..effects.cl.local_counts[l] {
            let first = effects.first[l][cell];
            for row in a_mat.chunks_exact(q) {
                est.push(dot(row, &v[first..first + q]));
                let mut var = 0.0;
                for (a, &fa) in row.iter().enumerate() {
                    for (c, &fc) in row.iter().enumerate() {
                        var += fa * fc * cov(first + a, first + c);
                    }
                }
                se.push(var.max(0.0).sqrt());
            }
        }
        Self { est, se }
    }
}

impl MixedModelData {
    /// [`Self::compute_blups`] for [`Self::sparse`] models.  `v_beta` is the scaled covariance
    /// matrix of the coefficients under REML.
    fn compute_blups_sparse(
        &self,
        beta: &[f64],
        l_rel: &[Vec<f64>],
        sig2_e: f64,
        v_beta: Option<&[f64]>,
        z_transforms: &[ReLevelTransform],
    ) -> Option<BlupResult> {
        let (px, p1) = (self.px, self.px + 1);
        let total_re: usize = self.level_designs.iter().map(|ld| ld.q).sum();
        let mut re_cols = vec![vec![0.0; self.n]; total_re];
        let mut se_cols = vec![vec![0.0; self.n]; total_re];
        let resid = |i: usize| self.y[i] - dot(&self.x_mat[i * px..(i + 1) * px], beta);
        for cl in &self.hierarchy.top_clusters {
            let mut effects = self.sparse_effects(cl, l_rel)?;
            effects.factor(None)?;
            // `M^{-1} B' [X r]`
            let mut k_mat = Vec::new();
            effects.half_products(&self.x_mat, px, resid, &mut k_mat);
            effects.solve_upper(&mut k_mat, p1);
            let v: Vec<f64> = k_mat.chunks_exact(p1).map(|row| row[px]).collect();
            let inv = effects.inverse();
            let k_vb = v_beta.map(|vb| {
                let k_x: Vec<f64> = k_mat
                    .chunks_exact(p1)
                    .flat_map(|row| &row[..px])
                    .copied()
                    .collect();
                matmul(&k_x, vb, effects.q_c, px, px)
            });
            let cov = |a: usize, c: usize| {
                let from_beta = k_vb.as_ref().map_or(0.0, |kv| {
                    dot(&kv[a * px..(a + 1) * px], &k_mat[c * p1..c * p1 + px])
                });
                sig2_e * inv[effects.pos(a, c)] + from_beta
            };
            let mut col = 0;
            for (l, ld) in self.level_designs.iter().enumerate() {
                let q = ld.q;
                if q == 0 {
                    continue;
                }
                let a_mat = matmul(&z_transforms[l].inv_matrix(), &l_rel[l], q, q, q);
                let cells = CellEffects::new(&effects, l, &a_mat, &v, cov);
                for (&obs_i, &cell) in cl.obs.iter().zip(&cl.local_ids[l]) {
                    for r in 0..q {
                        re_cols[col + r][obs_i] = cells.est[cell * q + r];
                        se_cols[col + r][obs_i] = cells.se[cell * q + r];
                    }
                }
                col += q;
            }
        }
        Some((re_cols, se_cols))
    }
}

/// Numerical profile-likelihood wrapper implementing `MlProblem` for `maximize_damped` over
/// unconstrained relative variance parameters `theta_rel`.
struct MixedProfileProblem<'a> {
    data: &'a MixedModelData,
    dim: usize,
}

impl MixedProfileProblem<'_> {
    /// Differences of the exact derivatives. `None` if the log likelihood ends next to `b`.
    fn neg_hessian_from_slopes(&self, b: &[f64], h_step: impl Fn(f64) -> f64) -> Option<Vec<f64>> {
        let p = self.dim;
        let mut neg_h = vec![0.0; p * p];
        for j in 0..p {
            let h = h_step(b[j]);
            let at = |b_j: f64| {
                let mut moved = b.to_vec();
                moved[j] = b_j;
                self.data.profile_ll_and_grad(&moved)?
            };
            let ((_, up), (_, down)) = (at(b[j] + h)?, at(b[j] - h)?);
            for (i, (up, down)) in up.iter().zip(&down).enumerate() {
                neg_h[i * p + j] = -(up - down) / (2.0 * h);
            }
        }
        symmetrize(&mut neg_h, p);
        Some(neg_h)
    }
}

impl MlProblem for MixedProfileProblem<'_> {
    fn dim(&self) -> usize {
        self.dim
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        self.data.profile_ll(b).map_or(f64::NEG_INFINITY, |t| t.0)
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let p = self.dim;
        let h_step = |x: f64| 1e-5 * x.abs().max(1.0);
        if let Some(Some((ll, grad))) = self.data.profile_ll_and_grad(b)
            && let Some(neg_h) = self.neg_hessian_from_slopes(b, h_step)
        {
            return MlDerivs { ll, grad, neg_h };
        }
        let ll = self.loglik(b);
        if !ll.is_finite() {
            return MlDerivs {
                ll: f64::NEG_INFINITY,
                grad: vec![0.0; p],
                neg_h: vec![0.0; p * p],
            };
        }
        let mut grad = vec![0.0; p];
        let mut neg_h = vec![0.0; p * p];
        let mut bp = b.to_vec();
        let mut bm = b.to_vec();
        for j in 0..p {
            let h = h_step(b[j]);
            bp[j] = b[j] + h;
            bm[j] = b[j] - h;
            let lp = self.loglik(&bp);
            let lm = self.loglik(&bm);
            bp[j] = b[j];
            bm[j] = b[j];
            if lp.is_finite() && lm.is_finite() {
                grad[j] = (lp - lm) / (2.0 * h);
                neg_h[j * p + j] = -(lp - 2.0 * ll + lm) / (h * h);
            }
        }
        for i in 0..p {
            let hi = h_step(b[i]);
            for j in (i + 1)..p {
                let hj = h_step(b[j]);
                let mut bpp = b.to_vec();
                bpp[i] += hi;
                bpp[j] += hj;
                let mut bpm = b.to_vec();
                bpm[i] += hi;
                bpm[j] -= hj;
                let mut bmp = b.to_vec();
                bmp[i] -= hi;
                bmp[j] += hj;
                let mut bmm = b.to_vec();
                bmm[i] -= hi;
                bmm[j] -= hj;
                let lpp = self.loglik(&bpp);
                let lpm = self.loglik(&bpm);
                let lmp = self.loglik(&bmp);
                let lmm = self.loglik(&bmm);
                if lpp.is_finite() && lpm.is_finite() && lmp.is_finite() && lmm.is_finite() {
                    let h_ij = (lpp - lpm - lmp + lmm) / (4.0 * hi * hj);
                    neg_h[i * p + j] = -h_ij;
                    neg_h[j * p + i] = -h_ij;
                }
            }
        }
        MlDerivs { ll, grad, neg_h }
    }
}

/// Pack `(theta_abs, lnsig_e)` into Stata's variance parameter order `[level_re..., lnsig_e, (r_atr1)]`.
fn pack_mixed_vparam(data: &MixedModelData, theta_abs: &[f64], lnsig_e: f64) -> Vec<f64> {
    let kr = theta_abs.len() + 1;
    let mut vp = Vec::with_capacity(kr);
    let n_lvl = data.k_re_levels();
    vp.extend_from_slice(&theta_abs[..n_lvl]);
    vp.push(lnsig_e);
    if data.has_ar1() {
        vp.push(theta_abs[n_lvl]);
    }
    vp
}

/// Unpack Stata-ordered variance parameters `[level_re..., lnsig_e, (r_atr1)]` back to `(theta_abs, lnsig_e)`.
fn unpack_mixed_vparam(data: &MixedModelData, vp: &[f64]) -> (Vec<f64>, f64) {
    let n_lvl = data.k_re_levels();
    if data.has_ar1() {
        let mut th = Vec::with_capacity(n_lvl + 1);
        th.extend_from_slice(&vp[..n_lvl]);
        th.push(vp[n_lvl + 1]);
        (th, vp[n_lvl])
    } else {
        (vp[..n_lvl].to_vec(), vp[n_lvl])
    }
}

/// Compute exact observed negative Hessian of `full_ll(beta, theta_abs, lnsig_e)` in Stata's
/// full parameter vector `psi = [beta, level_re..., lnsig_e, (r_atr1)]`.
fn mixed_full_neg_hessian(
    data: &MixedModelData,
    beta: &[f64],
    theta_abs: &[f64],
    lnsig_e: f64,
    xvx_opt: &[f64],
) -> Vec<f64> {
    let px = data.px;
    let kr = theta_abs.len() + 1;
    let p_all = px + kr;
    let mut neg_h = vec![0.0; p_all * p_all];

    // Exact fixed-effects block `X' V^{-1} X`
    for r in 0..px {
        for c in 0..px {
            neg_h[r * p_all + c] = xvx_opt[r * px + c];
        }
    }

    // Variance-component block via central finite differences of the concentrated (profile)
    // log-likelihood `ell(beta_gls(theta), theta)` (Stata `mixed` sets `Cov(beta, theta) = 0`
    // identically under OIM and uses `-d^2 ell_prof / d(theta_abs, lnsig_e)^2` for `V_{theta,theta}`).
    let _ = beta;
    let vparam = pack_mixed_vparam(data, theta_abs, lnsig_e);
    let eval_v = |vp: &[f64]| -> f64 {
        let (th, ls) = unpack_mixed_vparam(data, vp);
        data.profile_ll_abs(&th, ls).unwrap_or(f64::NEG_INFINITY)
    };
    let ll0 = eval_v(&vparam);
    let sig_e = lnsig_e.clamp(-40.0, 40.0).exp().max(1e-30);
    let mut v_base = vec![1.0; kr];
    let mut v_off = 0usize;
    for ld in &data.level_designs {
        let np = ld.cov.n_params(ld.q);
        if ld.cov == ReCovType::Unstructured && ld.q > 1 {
            for s in &mut v_base[v_off + ld.q..v_off + np] {
                *s = sig_e;
            }
        }
        v_off += np;
    }
    let h_step = |idx: usize| 1e-4 * vparam[idx].abs().max(v_base[idx]);
    for i in 0..kr {
        let hi = h_step(i);
        let mut vp = vparam.clone();
        vp[i] += hi;
        let mut vm = vparam.clone();
        vm[i] -= hi;
        let lp = eval_v(&vp);
        let lm = eval_v(&vm);
        if lp.is_finite() && lm.is_finite() {
            neg_h[(px + i) * p_all + (px + i)] = -(lp - 2.0 * ll0 + lm) / (hi * hi);
        }
        for j in (i + 1)..kr {
            let hj = h_step(j);
            let mut vpp = vparam.clone();
            vpp[i] += hi;
            vpp[j] += hj;
            let mut vpm = vparam.clone();
            vpm[i] += hi;
            vpm[j] -= hj;
            let mut vmp = vparam.clone();
            vmp[i] -= hi;
            vmp[j] += hj;
            let mut vmm = vparam.clone();
            vmm[i] -= hi;
            vmm[j] -= hj;
            let (lpp, lpm, lmp, lmm) = (eval_v(&vpp), eval_v(&vpm), eval_v(&vmp), eval_v(&vmm));
            if lpp.is_finite() && lpm.is_finite() && lmp.is_finite() && lmm.is_finite() {
                let val = -(lpp - lpm - lmp + lmm) / (4.0 * hi * hj);
                neg_h[(px + i) * p_all + (px + j)] = val;
                neg_h[(px + j) * p_all + (px + i)] = val;
            }
        }
    }
    symmetrize(&mut neg_h, p_all);
    neg_h
}

/// Compute per-top-level-cluster score matrix (`G x p_all`) for `mixed, vce(robust|cluster)`.
fn mixed_cluster_scores(
    data: &MixedModelData,
    beta: &[f64],
    theta_abs: &[f64],
    lnsig_e: f64,
) -> Vec<f64> {
    let g0 = data.hierarchy.top_clusters.len();
    let px = data.px;
    let kr = theta_abs.len() + 1;
    let p_all = px + kr;
    let mut scores = vec![0.0; g0 * p_all];

    let mut psi = Vec::with_capacity(p_all);
    psi.extend_from_slice(beta);
    psi.extend(pack_mixed_vparam(data, theta_abs, lnsig_e));

    let sig_e = lnsig_e.clamp(-40.0, 40.0).exp().max(1e-30);
    let mut psi_base = vec![1.0; p_all];
    for s in &mut psi_base[..px] {
        *s = sig_e;
    }
    let mut v_off = px;
    for ld in &data.level_designs {
        let np = ld.cov.n_params(ld.q);
        if ld.cov == ReCovType::Unstructured && ld.q > 1 {
            for s in &mut psi_base[v_off + ld.q..v_off + np] {
                *s = sig_e;
            }
        }
        v_off += np;
    }
    let step = |j: usize| 1e-6 * psi[j].abs().max(psi_base[j]);
    let shifted = |j: usize, h: f64| {
        let mut p = psi.clone();
        p[j] += h;
        p
    };
    if let Some(products) = &data.products {
        let l_rel = data.level_choleskys(&data.abs_to_rel(theta_abs, lnsig_e));
        if let Some(l_rel) = l_rel {
            let _ = products.beta_scores(data, &l_rel, beta, lnsig_e, (&mut scores, p_all));
        }
    }
    let mut set_column = |j: usize, up: Option<&Vec<f64>>, down: Option<&Vec<f64>>| {
        if let (Some(up), Some(down)) = (up, down) {
            for c in 0..g0 {
                scores[c * p_all + j] = (up[c] - down[c]) / (2.0 * step(j));
            }
        }
    };
    // The coefficient columns share one set of variance parameters.
    let by_steps = if data.products.is_none() { px } else { 0 };
    let betas: Vec<Vec<f64>> = (0..by_steps)
        .flat_map(|j| [shifted(j, step(j)), shifted(j, -step(j))])
        .map(|mut p| {
            p.truncate(px);
            p
        })
        .collect();
    if by_steps > 0
        && let Some((lls, _)) = data.cluster_lls_at(&betas, theta_abs, lnsig_e)
    {
        for (j, pair) in lls.chunks_exact(2).enumerate() {
            set_column(j, pair[0].as_ref(), pair[1].as_ref());
        }
    }
    for j in px..p_all {
        let lls_at = |h: f64| {
            let (th, ls) = unpack_mixed_vparam(data, &shifted(j, h)[px..]);
            let (mut lls, _) = data.cluster_lls_at(&[beta.to_vec()], &th, ls)?;
            lls.swap_remove(0)
        };
        let (up, down) = (lls_at(step(j)), lls_at(-step(j)));
        set_column(j, up.as_ref(), down.as_ref());
    }
    scores
}

/// Execute `mixed` or `xtmixed`.
pub fn exec_mixed(session: &mut StataSession, cmd: &str, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| {
        exec_mixed_inner(session, cmd, rest, DENSE_WORK_MAX, group_products::WORK_MIN)
    })
}

/// Evaluate a numeric Stata weight expression on `rows`, returning `Ok(vec)` where `None` means
/// missing/non-finite (row excluded from sample).
fn eval_mixed_weight_expr(
    session: &StataSession,
    expr: &str,
    rows: &[usize],
) -> Result<Vec<Option<f64>>, SessionError> {
    let ast = crate::runtime::expr::parse_expr(expr)?;
    let bound = crate::runtime::expr::BoundNumExpr::compile(&ast, session, None, false);
    let bound_ctx = bound
        .as_ref()
        .map(|_| crate::runtime::expr::BoundEvalCtx::from_session(session));
    let mut out = Vec::with_capacity(rows.len());
    for &row in rows {
        let num = if let (Some(b), Some(ctx)) = (&bound, &bound_ctx) {
            b.eval_pure(ctx, row)
        } else {
            crate::runtime::expr::eval_expr(&ast, session, Some(row))?.as_num()?
        };
        match num {
            StataNum::Finite(v) if v.is_finite() => out.push(Some(v)),
            _ => out.push(None),
        }
    }
    Ok(out)
}

fn exec_mixed_inner(
    session: &mut StataSession,
    cmd: &str,
    rest: &str,
    dense_work_max: f64,
    group_work_min: f64,
) -> Result<(), SessionError> {
    let rng = session.rng_state();
    let mut parsed = parse_mixed_syntax(session, rest, true)?;
    let mut include_constant = true;
    let mut reml_opt: Option<bool> = None;
    let mut ar1_tvar: Option<String> = None;
    let mut dfmethod_opt: Option<String> = None;
    let mut pwscale_opt: Option<(MixedPwScale, String)> = None;
    let mut has_emonly = false;
    let mut metric = MetricOptions::default();
    let mut vce_builder = VceOptionBuilder::default();
    let mut technique = Technique::default();
    let mut max_iter = 300usize;
    let mut explicit_iterate = false;
    let mut levels = LevelOptions::default();
    let mut display = DisplayOptions::default();

    // Parse fixed-equation options
    for OptionToken { name, arg, .. } in split_option_tokens(&parsed.fixed_opts) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "noconstant", 3) && arg.is_none() {
            include_constant = false;
        } else if abbrev(&lower, "technique", 4) {
            technique.set(arg.as_deref())?;
        } else if is_ignorable_ml_option(&lower) {
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    // Whether the tables of the fixed and the random effects are on screen.
    let mut tables = [true; 2];
    // Parse global options
    for OptionToken { name, arg, .. } in split_option_tokens(&parsed.global_opts) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "mle", 2) && arg.is_none() {
            if reml_opt == Some(true) {
                return Err(SessionError::runtime(
                    198,
                    "options ml and reml may not be combined",
                ));
            }
            reml_opt = Some(false);
        } else if abbrev(&lower, "reml", 3) && arg.is_none() {
            if reml_opt == Some(false) {
                return Err(SessionError::runtime(
                    198,
                    "options ml and reml may not be combined",
                ));
            }
            reml_opt = Some(true);
        } else if abbrev(&lower, "noconstant", 3) && arg.is_none() && parsed.levels.is_empty() {
            include_constant = false;
        } else if lower == "pwscale" {
            if pwscale_opt.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option pwscale() may only be specified once",
                ));
            }
            pwscale_opt = Some(parse_pwscale(arg.as_deref().unwrap_or(""))?);
        } else if lower == "vce" {
            vce_builder.set_vce(crate::estimation::ml_common::parse_vce(
                arg.as_deref().unwrap_or(""),
            )?)?;
        } else if abbrev(&lower, "robust", 1) && arg.is_none() {
            vce_builder.set_robust()?;
        } else if abbrev(&lower, "cluster", 2) {
            let c = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("cluster() requires a variable"))?;
            vce_builder.set_cluster(crate::estimation::heavy_math::resolve_single_var(
                session, c,
            ))?;
        } else if abbrev(&lower, "iterate", 4) {
            max_iter = parse_iterate(arg.as_deref())?;
            explicit_iterate = true;
        } else if is_level_option(&lower) {
            levels.0.push(arg);
        } else if let Some(dopt) = abbreviated_display_option(&lower) {
            display.set(dopt);
        } else if abbrev(&lower, "residuals", 3) {
            ar1_tvar = parse_mixed_residuals(session, cmd, arg.as_deref().unwrap_or(""))?;
        } else if abbrev(&lower, "constraints", 1) {
            return Err(SessionError::not_implemented(format!(
                "{cmd}: constraints() is not yet implemented"
            )));
        } else if abbrev(&lower, "dfmethod", 3) {
            let raw_m = arg.as_deref().unwrap_or("").trim().to_ascii_lowercase();
            let valid = !raw_m.is_empty()
                && (abbrev(&raw_m, "residual", 3)
                    || abbrev(&raw_m, "repeated", 3)
                    || abbrev(&raw_m, "anova", 3)
                    || abbrev(&raw_m, "satterthwaite", 3)
                    || abbrev(&raw_m, "kroger", 3));
            if !valid {
                return Err(SessionError::runtime(
                    198,
                    format!("dfmethod({raw_m}) not allowed"),
                ));
            }
            dfmethod_opt = Some(raw_m);
        } else if lower == "emonly" && arg.is_none() {
            has_emonly = true;
        } else if abbrev(&lower, "technique", 4) {
            technique.set(arg.as_deref())?;
        } else if lower == "nofetable" {
            tables[0] = false;
        } else if lower == "noretable" {
            tables[1] = false;
        } else if metric.take(&name, arg.as_deref())
            || lower == "std"
            || is_ignorable_ml_option(&lower)
            || lower == "nostderr"
            || lower == "nolrtest"
            || lower == "noheader"
            || lower == "notable"
            || lower == "nogroup"
            || lower == "matlog"
            || abbrev(&lower, "emiterate", 3)
            || abbrev(&lower, "emtolerance", 3)
            || abbrev(&lower, "emlog", 3)
            || abbrev(&lower, "emdots", 3)
            || lower == "from"
        {
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }
    MlTolerances::from_options(&format!("{} {}", parsed.fixed_opts, parsed.global_opts))?;
    if technique.name().contains("bhhh") {
        return Err(SessionError::runtime(198, "technique(bhhh) not allowed"));
    }
    let level = crate::runtime::ado_spine::confidence_level(session);
    let level = levels.resolve(level, false)?;
    let variances = metric.variances(cmd == "mixed");
    let reml = reml_opt.unwrap_or(false);
    if let Some(ref dfm) = dfmethod_opt {
        if !reml && (abbrev(dfm, "satterthwaite", 3) || abbrev(dfm, "kroger", 3)) {
            return Err(SessionError::runtime(
                198,
                format!("option dfmethod({dfm}) only allowed with option reml"),
            ));
        }
        return Err(SessionError::not_implemented(format!(
            "{cmd}: dfmethod({dfm}) is not yet implemented"
        )));
    }

    if parsed.fixed_main.trim().is_empty() && parsed.levels.is_empty() {
        return try_replay_me(session, cmd, None, level, display, variances, tables);
    }

    let vce_opt = vce_builder.finish(|| VceSpec::Robust, VceSpec::Cluster);
    if let Some(ref v) = vce_opt {
        validate_ml_vce(v)?;
        if reml && matches!(v, VceSpec::Robust | VceSpec::Cluster(_)) {
            return Err(SessionError::runtime(
                198,
                "vce(robust) and vce(cluster) not allowed with REML",
            ));
        }
    }

    let ExtractedMixedClauses {
        varlist_raw,
        weight,
        if_expr,
        in_range,
    } = extract_mixed_clauses(&parsed.fixed_main, &mut parsed.levels)?;
    resolve_factor_levels(session, &mut parsed.levels)?;
    resolve_factor_covariances(cmd, &mut parsed.levels)?;
    let has_factor_level = parsed.levels.iter().any(|l| l.factor_var.is_some());
    let has_obs_pw = weight
        .as_ref()
        .is_some_and(|w| w.kind == WeightKind::Probability);
    let has_obs_fw = weight
        .as_ref()
        .is_some_and(|w| w.kind == WeightKind::Frequency);
    let has_lvl_pw = parsed.levels.iter().any(|l| l.pweight_expr.is_some());
    let has_pweight = has_obs_pw || has_lvl_pw;

    if let Some(ref w_clause) = weight {
        if reml {
            return Err(SessionError::runtime(101, "weights not allowed with REML"));
        }
        match w_clause.kind {
            WeightKind::Frequency | WeightKind::Probability => {}
            WeightKind::Analytic => {
                return Err(SessionError::runtime(101, "aweight not allowed"));
            }
            WeightKind::Importance => {
                return Err(SessionError::runtime(101, "iweight not allowed"));
            }
        }
    }
    // Group contiguous equations sharing the same level variable into distinct hierarchical levels
    // (e.g. `|| g3: x1 || g3: x2, nocons pweight(w3) || g2:, pweight(w2)` has 2 distinct levels,
    // with `w3` owned by run 0 starting at eq 0 and `w2` owned by run 1 starting at eq 2).
    let level_numbers = level_equation_numbers(&parsed.levels);
    let n_distinct_levels = level_numbers.last().map_or(0, |&(run, _)| run);
    let level_run_of_eq: Vec<(usize, usize)> = level_numbers
        .iter()
        .enumerate()
        .map(|(l, &(run, eq))| (run - 1, l + 1 - eq))
        .collect();

    if has_lvl_pw && reml {
        return Err(SessionError::runtime(101, "weights not allowed with REML"));
    }
    if has_emonly && (has_pweight || has_obs_fw) {
        return Err(SessionError::runtime(
            198,
            "option emonly not allowed with weights",
        ));
    }
    if has_obs_fw && has_lvl_pw {
        return Err(SessionError::runtime(
            198,
            "cannot combine frequency weights and sampling weights",
        ));
    }
    if has_factor_level && (has_pweight || ar1_tvar.is_some()) {
        return Err(SessionError::not_implemented(format!(
            "{cmd}: R.varname with sampling weights or AR(1) residuals is not yet implemented"
        )));
    }
    if pwscale_opt.is_some() {
        if !has_pweight {
            return Err(SessionError::runtime(
                198,
                "option pwscale() requires sampling weights",
            ));
        }
        if n_distinct_levels != 1 {
            return Err(SessionError::runtime(
                198,
                "option pwscale() only allowed with two-level models",
            ));
        }
    }
    if has_obs_pw && ar1_tvar.is_some() {
        return Err(SessionError::runtime(
            101,
            "sampling weights not allowed with non-independent residual structure",
        ));
    }
    if has_lvl_pw && ar1_tvar.is_some() && n_distinct_levels > 1 {
        return Err(SessionError::not_implemented(format!(
            "{cmd}: sampling weights with AR(1) residuals in 3+ level models is not yet implemented"
        )));
    }
    let mut distinct_lvl_pw_expr: Vec<Option<String>> = vec![None; n_distinct_levels];
    let mut effective_lvl_pw_expr: Vec<Option<String>> = vec![None; parsed.levels.len()];
    if has_lvl_pw {
        for (l, lvl) in parsed.levels.iter().enumerate() {
            if let Some(ref expr) = lvl.pweight_expr {
                let (run_idx, run_start) = level_run_of_eq[l];
                if distinct_lvl_pw_expr[run_idx].is_some() {
                    return Err(SessionError::runtime(
                        198,
                        format!(
                            "pweight() specified more than once for level {}",
                            lvl.level_var
                        ),
                    ));
                }
                distinct_lvl_pw_expr[run_idx] = Some(expr.clone());
                effective_lvl_pw_expr[run_start] = Some(expr.clone());
            }
        }
    }
    let vce = if has_pweight {
        match vce_opt {
            None => VceSpec::Robust,
            Some(v) if matches!(v, VceSpec::Oim | VceSpec::Robust | VceSpec::Cluster(_)) => v,
            Some(v) => {
                return Err(SessionError::runtime(
                    198,
                    format!("vce({}) not allowed with pweights", v.stata_name()),
                ));
            }
        }
    } else {
        resolve_ml_vce(vce_opt, weight.as_ref().map(|w| w.kind))?
    };
    if parsed.levels.is_empty()
        && has_obs_fw
        && matches!(vce, VceSpec::Robust | VceSpec::Cluster(_))
    {
        return Err(SessionError::runtime(
            198,
            "vce(robust) and vce(cluster) not allowed with fweight in fixed-only mixed",
        ));
    }
    let varlist = varlist_raw.trim();
    if varlist.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let (dep_raw, fe_rhs_raw) = match varlist.split_once(char::is_whitespace) {
        Some((d, r)) => (d, r.trim()),
        None => (varlist, ""),
    };
    let depvar = crate::estimation::heavy_math::resolve_single_var(session, dep_raw);
    let fe_exp_str = expand_plain_wildcards(session.dataset(), fe_rhs_raw)?;
    let parsed_fe = parse_factor_varlist(&fe_exp_str)?;

    let mut parsed_res = Vec::with_capacity(parsed.levels.len());
    let mut req_num = vec![depvar.clone()];
    req_num.extend(parsed_fe.referenced_variables());
    if let Some(ref tv) = ar1_tvar {
        req_num.push(tv.clone());
    }
    let mut req_any = Vec::new();
    for lvl in &parsed.levels {
        if lvl.level_var != "_all" {
            req_any.push(lvl.level_var.clone());
        }
        req_any.extend(lvl.factor_var.clone());
        let re_str = expand_plain_wildcards(session.dataset(), &lvl.re_rhs_raw)?;
        let pr = parse_factor_varlist(&re_str)?;
        req_num.extend(pr.referenced_variables());
        parsed_res.push(pr);
    }
    if let VceSpec::Cluster(ref cv) = vce {
        req_any.push(cv.clone());
    }

    materialize_ts_columns(session, &req_num)?;
    let base_sample = build_estimation_sample(
        session,
        &SampleRoleSpec {
            if_expr,
            in_range,
            required_numeric_vars: req_num,
            required_any_type_vars: req_any,
            weight: if has_obs_fw { weight.clone() } else { None },
        },
    )?;

    // For sampling weights (`[pw=exp]` and/or level-specific `pweight(exp)`), evaluate all weight
    // expressions directly so zero obs-level weights remain in `e(N)` while missing weights drop
    // observations cleanly and negative / non-positive higher-level weights match Stata's rcs.
    let (sample, pw_obs_raw, pw_lvl_raw) = if has_pweight {
        let base_rows = base_sample.kept_rows();
        let base_n = base_rows.len();
        let obs_eval = if let Some(ref w_clause) = weight
            && w_clause.kind == WeightKind::Probability
        {
            Some(eval_mixed_weight_expr(session, &w_clause.expr, base_rows)?)
        } else {
            None
        };
        let mut lvl_evals: Vec<Option<Vec<Option<f64>>>> = Vec::with_capacity(parsed.levels.len());
        for expr_opt in &effective_lvl_pw_expr {
            if let Some(expr) = expr_opt {
                lvl_evals.push(Some(eval_mixed_weight_expr(session, expr, base_rows)?));
            } else {
                lvl_evals.push(None);
            }
        }
        let mut dropped = Vec::new();
        for ki in 0..base_n {
            let mut drop_row = false;
            if let Some(ref ov) = obs_eval {
                match ov[ki] {
                    None => drop_row = true,
                    Some(w) if w < 0.0 => {
                        return Err(SessionError::runtime(
                            430,
                            "negative sampling weights encountered",
                        ));
                    }
                    Some(_) => {}
                }
            }
            if !drop_row {
                for lv in lvl_evals.iter().flatten() {
                    match lv[ki] {
                        None => {
                            drop_row = true;
                            break;
                        }
                        Some(w) if w <= 0.0 => {
                            return Err(SessionError::runtime(
                                111,
                                "sampling weights must be strictly positive",
                            ));
                        }
                        Some(_) => {}
                    }
                }
            }
            if drop_row {
                dropped.push(ki);
            }
        }
        let solver_map = base_sample.project_solver_drops(&dropped)?;
        let kept_idx = solver_map.solver_to_kept();
        let filtered_sample = SampleIndexMap::from_kept_rows(
            base_sample.original_n_obs(),
            solver_map.solver_to_original().to_vec(),
        );
        let obs_kept = obs_eval.map(|ov| {
            kept_idx
                .iter()
                .map(|&ki| ov[ki].unwrap_or(1.0))
                .collect::<Vec<f64>>()
        });
        let lvl_kept = lvl_evals
            .into_iter()
            .map(|opt_lv| {
                opt_lv.map(|lv| {
                    kept_idx
                        .iter()
                        .map(|&ki| lv[ki].unwrap_or(1.0))
                        .collect::<Vec<f64>>()
                })
            })
            .collect();
        (filtered_sample, obs_kept, lvl_kept)
    } else {
        (base_sample, None, Vec::new())
    };

    let n_orig = sample.n_kept();
    if n_orig == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let fw_counts: Vec<usize> = if has_obs_fw {
        let mut counts = Vec::with_capacity(n_orig);
        let mut total_exp = 0usize;
        for &wv in sample.weights().unwrap_or(&[]) {
            if wv < 1.0 || (wv - wv.round()).abs() > 1e-9 {
                return Err(SessionError::runtime(
                    401,
                    "may not use noninteger frequency weights",
                ));
            }
            let c = wv.round() as usize;
            total_exp = total_exp.saturating_add(c);
            if total_exp > 2_000_000 {
                return Err(SessionError::not_implemented(
                    "mixed: expanded frequency weights exceed 2,000,000 rows",
                ));
            }
            counts.push(c);
        }
        counts
    } else {
        vec![1usize; n_orig]
    };
    let y_orig = extract_numeric_vec(session.dataset(), &depvar, sample.kept_rows())?;
    let all_rows_orig: Vec<usize> = (0..n_orig).collect();
    let w_orig_f64: Vec<f64> = if has_obs_fw {
        fw_counts.iter().map(|&c| c as f64).collect()
    } else if let Some(ref ov) = pw_obs_raw {
        ov.clone()
    } else {
        vec![1.0; n_orig]
    };

    let mut fe_exp = expand_design_matrix(
        session.dataset(),
        &sample,
        &parsed_fe,
        &depvar,
        include_constant,
    )?;
    let kept_fe = screen_collinear(&mut fe_exp, &all_rows_orig, &w_orig_f64, false);
    let x_mat_orig = gather_x(&fe_exp, &all_rows_orig, &kept_fe);
    let px = kept_fe.len();

    // Expand `(x_mat, y)` by observation-level frequency weights (no-op when unweighted or pweight)
    let (x_mat, y, n, orig_of_exp): (Vec<f64>, Vec<f64>, usize, Vec<usize>) = if has_obs_fw {
        let n_exp: usize = fw_counts.iter().sum();
        let mut xe = Vec::with_capacity(n_exp * px);
        let mut ye = Vec::with_capacity(n_exp);
        let mut map = Vec::with_capacity(n_exp);
        for (i, &c) in fw_counts.iter().enumerate() {
            for _ in 0..c {
                ye.push(y_orig[i]);
                xe.extend_from_slice(&x_mat_orig[i * px..(i + 1) * px]);
                map.push(i);
            }
        }
        (xe, ye, n_exp, map)
    } else {
        (x_mat_orig, y_orig, n_orig, (0..n_orig).collect())
    };
    let ones_n = vec![1.0; n];
    let x_has_const = kept_fe.last().is_some_and(|&c| {
        matches!(
            fe_exp.spec.columns[c].components.as_slice(),
            [FittedComponent::Constant]
        )
    });
    let (x_scale, x_std) = DesignScale::fit(&x_mat, &ones_n, n, px, x_has_const);

    // Check whether the constant vector `1` lies in `span(X)` (always true when `_cons` is
    // included; also true under `noconstant` when factor/indicator regressors sum to 1).
    let const_span_orig: Option<Vec<f64>> = if x_has_const && px > 0 {
        let mut c = vec![0.0; px];
        c[px - 1] = 1.0;
        Some(c)
    } else if px > 0 {
        weighted_ols(&x_std, &ones_n, &ones_n, n, px).and_then(|c_std| {
            let max_err = (0..n)
                .map(|i| {
                    let pr: f64 = (0..px).map(|j| x_std[i * px + j] * c_std[j]).sum();
                    (pr - 1.0).abs()
                })
                .fold(0.0_f64, f64::max);
            (max_err.is_finite() && max_err < 1e-10).then(|| x_scale.beta_to_orig(&c_std))
        })
    } else {
        None
    };

    // Standardize `y` by `(y_shift, y_scale)` (computed via max-norm scaling so squaring never
    // overflows or underflows, and centering `y` whenever `1` lies in `span(X)` removes
    // cancellation in variance-parameter Hessians under large mean/SD ratios) so linear
    // mixed-effects estimation is exact across arbitrary outcome locations and units.
    let y_max_abs = y.iter().map(|&yi| yi.abs()).fold(0.0_f64, f64::max);
    let (y_shift, y_scale) = if y_max_abs.is_finite() && y_max_abs > 0.0 {
        let nf = n.max(1) as f64;
        let inv_m = 1.0 / y_max_abs;
        let y_mean = y_max_abs * (y.iter().map(|&yi| yi * inv_m).sum::<f64>() / nf);
        let dev_max = y
            .iter()
            .map(|&yi| (yi - y_mean).abs())
            .fold(0.0_f64, f64::max);
        let sd_y = if dev_max.is_finite() && dev_max > 0.0 {
            let inv_d = 1.0 / dev_max;
            dev_max
                * (y.iter()
                    .map(|&yi| ((yi - y_mean) * inv_d).powi(2))
                    .sum::<f64>()
                    / nf)
                    .sqrt()
        } else {
            0.0
        };
        let rms_y = y_max_abs * (y.iter().map(|&yi| (yi * inv_m).powi(2)).sum::<f64>() / nf).sqrt();
        let sc = if sd_y.is_finite() && sd_y > 0.0 {
            sd_y
        } else if rms_y.is_finite() && rms_y > 0.0 {
            rms_y
        } else {
            y_max_abs
        };
        let sh = if const_span_orig.is_some() && y_mean.is_finite() {
            y_mean
        } else {
            0.0
        };
        (sh, sc)
    } else {
        (0.0, 1.0)
    };
    let ln_y_scale = y_scale.ln();
    let y_std: Vec<f64> = y.iter().map(|&yi| (yi - y_shift) / y_scale).collect();

    // OLS comparison log-likelihood (ML or REML) computed in standardized `(X, y)` coordinates
    let ols_w: &[f64] = pw_obs_raw.as_deref().unwrap_or(&ones_n);
    let ols_w_sum: f64 = ols_w.iter().sum();
    let b_ols_std = weighted_ols(&x_std, &y_std, ols_w, n, px).unwrap_or_else(|| vec![0.0; px]);
    let mut b_ols: Vec<f64> = x_scale
        .beta_to_orig(&b_ols_std)
        .into_iter()
        .map(|v| v * y_scale)
        .collect();
    if let Some(ref c_orig) = const_span_orig {
        for j in 0..px {
            b_ols[j] += y_shift * c_orig[j];
        }
    }
    let mut rss_ols = 0.0;
    for i in 0..n {
        let mut pr = 0.0;
        for j in 0..px {
            pr += x_std[i * px + j] * b_ols_std[j];
        }
        rss_ols += ols_w[i] * (y_std[i] - pr).powi(2);
    }
    let df_ols = if reml {
        (n.saturating_sub(px)).max(1) as f64
    } else if has_obs_pw {
        ols_w_sum.max(1e-30)
    } else {
        n as f64
    };
    let sig2_ols = (rss_ols / df_ols).max(1e-30);
    let two_pi = 2.0 * std::f64::consts::PI;
    let ll_c = if reml {
        let xtx = crate::estimation::ml_common::cross(&x_std, &x_std, &ones_n, n, px, px);
        let logdet_xtx = if px > 0 {
            cholesky_lower(&xtx, px).map_or(0.0, |c| cholesky_logdet(&c, px))
        } else {
            0.0
        };
        -0.5 * (df_ols * (two_pi.ln() + sig2_ols.ln() + 1.0) + logdet_xtx)
            - x_scale.log_det_scale()
            - (n.saturating_sub(px) as f64) * ln_y_scale
    } else {
        -0.5 * df_ols * (two_pi.ln() + sig2_ols.ln() + 1.0) - df_ols * ln_y_scale
    };

    // Fixed-only fallback when no `||` random-effects equations AND no AR(1) residuals are specified
    if parsed.levels.is_empty() && ar1_tvar.is_none() {
        if has_obs_pw && ols_w_sum <= 0.0 {
            return Err(SessionError::runtime(430, "sum of weights is zero"));
        }
        let lnsig_e = 0.5 * sig2_ols.ln() + ln_y_scale;
        let xtx = crate::estimation::ml_common::cross(&x_std, &x_std, ols_w, n, px, px);
        let xtx_inv = invert_sym(&xtx, px).unwrap_or_else(|| sym_invsym_pivoted(&xtx, px).0);
        let p_act = px + 1;
        let mut b_act = b_ols.clone();
        b_act.push(lnsig_e);
        let mut v_oim_std = vec![0.0; p_act * p_act];
        for r in 0..px {
            for c in 0..px {
                v_oim_std[r * p_act + c] = sig2_ols * xtx_inv[r * px + c];
            }
        }
        v_oim_std[px * p_act + px] = 1.0 / (2.0 * df_ols);
        let fix_wkind = has_obs_pw.then_some(WeightKind::Probability);
        let (v_act_std, rank_fix, n_clust_fix) = match &vce {
            VceSpec::Oim | VceSpec::Unadjusted => (v_oim_std, p_act, None),
            VceSpec::Robust | VceSpec::Cluster(_) => {
                // Per-observation normal ML scores for `[beta_std..., lnsig_e]`
                let mut obs_scores = vec![0.0; n * p_act];
                for i in 0..n {
                    let mut pr = 0.0;
                    for j in 0..px {
                        pr += x_std[i * px + j] * b_ols_std[j];
                    }
                    let resid = y_std[i] - pr;
                    for j in 0..px {
                        obs_scores[i * p_act + j] = (resid / sig2_ols) * x_std[i * px + j];
                    }
                    obs_scores[i * p_act + px] = -1.0 + (resid * resid) / sig2_ols;
                }
                if let VceSpec::Cluster(ref cv) = vce {
                    let (orig_cids, n_cl) = cluster_groups(session, cv, &sample, &all_rows_orig)?;
                    let cids: Vec<usize> = orig_of_exp.iter().map(|&ki| orig_cids[ki]).collect();
                    let v = crate::estimation::ml_common::sandwich(
                        &v_oim_std,
                        p_act,
                        &obs_scores,
                        ols_w,
                        fix_wkind,
                        Some((&cids, n_cl)),
                        n as f64,
                    );
                    (v, p_act, Some(n_cl))
                } else {
                    let v = crate::estimation::ml_common::sandwich(
                        &v_oim_std,
                        p_act,
                        &obs_scores,
                        ols_w,
                        fix_wkind,
                        None,
                        n as f64,
                    );
                    (v, p_act, None)
                }
            }
            _ => {
                return Err(SessionError::runtime(
                    198,
                    format!("vce({}) not allowed", vce.stata_name()),
                ));
            }
        };
        let mut v_act = x_scale.unscale_vce(&v_act_std, p_act);
        for r in 0..px {
            for c in 0..p_act {
                v_act[r * p_act + c] *= y_scale;
            }
        }
        for r in 0..p_act {
            for c in 0..px {
                v_act[r * p_act + c] *= y_scale;
            }
        }
        let kx = fe_exp.spec.n_cols();
        let k_total = kx + 1;
        let mut act_cols = kept_fe.clone();
        act_cols.push(kx);
        let (b_full, v_full) = embed(&b_act, &v_act, &act_cols, k_total);
        let mut design = fe_exp.spec;
        design.columns.push(aux_column_spec("lnsig_e", "_cons"));
        let stripes: Vec<(String, String)> =
            design.columns.iter().map(|c| c.stripe.clone()).collect();
        let non_cons: Vec<usize> = kept_fe
            .iter()
            .copied()
            .filter(|&c| {
                !matches!(
                    design.columns[c].components.as_slice(),
                    [FittedComponent::Constant]
                )
            })
            .collect();
        let cl_arg = n_clust_fix.map(|g| (&[][..], g));
        let (chi2, df_m, p_val) =
            wald_model_test(&b_full, &v_full, k_total, &non_cons, non_cons.len(), cl_arg);
        let mut scalars = BTreeMap::new();
        put(&mut scalars, "N", n as f64);
        put(&mut scalars, "ll", ll_c);
        put(&mut scalars, "df_m", df_m);
        put(&mut scalars, "chi2", chi2);
        put(&mut scalars, "p", p_val);
        put(&mut scalars, "k", k_total as f64);
        put(&mut scalars, "k_f", px as f64);
        put(&mut scalars, "k_r", 1.0);
        put(&mut scalars, "k_rs", 1.0);
        put(&mut scalars, "k_rc", 0.0);
        put(&mut scalars, "rank", rank_fix as f64);
        put(&mut scalars, "converged", 1.0);
        put(&mut scalars, "rc", 0.0);
        let mut macros = BTreeMap::new();
        put_macros(
            &mut macros,
            &[
                ("cmd", "mixed"),
                ("cmdline", &format!("{cmd} {}", rest.trim())),
                ("depvar", &depvar),
                ("predict", "mixed_p"),
                ("method", if reml { "REML" } else { "ML" }),
                ("rstructure", "independent"),
                ("chi2type", "Wald"),
                ("properties", "b V"),
            ],
        );
        if !(has_obs_pw && matches!(vce, VceSpec::Oim)) {
            macros.insert("vce".to_string(), vce.stata_name().to_string());
        }
        match &vce {
            VceSpec::Robust => {
                macros.insert("vcetype".to_string(), "Robust".to_string());
            }
            VceSpec::Cluster(cv) => {
                macros.insert("vcetype".to_string(), "Robust".to_string());
                macros.insert("clustvar".to_string(), cv.clone());
                if let Some(g) = n_clust_fix {
                    put(&mut scalars, "N_clust", g as f64);
                }
            }
            _ => {}
        }
        put_weight_macros(&mut macros, weight.as_ref());
        if has_obs_pw && let Some(ref w_clause) = weight {
            macros.insert("marginswtype".to_string(), "pweight".to_string());
            macros.insert(
                "marginswexp".to_string(),
                format!("= ({})", w_clause.expr.trim()),
            );
        }
        let res = EstimationResult {
            cmd: "mixed".to_string(),
            depvar,
            title: "Mixed-effects regression".to_string(),
            stripes,
            b: b_full,
            v: v_full,
            scalars,
            macros,
            extra_matrices: BTreeMap::new(),
            esample: sample.kept_mask(),
            design,
            absorbed_fe: Vec::new(),
            absorbed_constant_shift: 0.0,
            prediction_link: PredictionLink::Linear,
            use_t_dist: false,
            areg_sample_signature: None,
            ml_model: None,
            anova_state: None,
        };
        res.publish_owned_with_display(session, level, display)?;
        if !display.notable {
            post_mixed_r_table(session, level, variances, tables);
        }
        return Ok(());
    }

    // Build random-effects hierarchy & per-level Z matrices (expanded by `[fw]` if present).
    // When `parsed.levels` is empty but `residuals(ar 1, t())` is active, treat the whole sample
    // as a single `_all` AR(1) cluster with zero random-effects levels.
    let hierarchy = if parsed.levels.is_empty() {
        Hierarchy {
            n_groups: Vec::new(),
            group_stats: Vec::new(),
            top_clusters: vec![TopCluster {
                obs: (0..n).collect(),
                local_counts: Vec::new(),
                local_ids: Vec::new(),
            }],
            crossed: false,
        }
    } else {
        let mut hierarchy = build_hierarchy(session, &parsed.levels, &sample)?;
        if has_obs_fw {
            hierarchy = expand_hierarchy_by_fw(&hierarchy, &fw_counts).0;
        }
        hierarchy.split_factor_levels(
            session,
            &parsed.levels,
            sample.kept_rows(),
            Some(&orig_of_exp),
        )?;
        hierarchy
    };
    let one_cluster = parsed.levels.first().is_some_and(|l| l.level_var == "_all");
    let robust_with_all =
        || SessionError::runtime(498, "robust variances are not allowed with the _all level");
    if one_cluster && matches!(vce, VceSpec::Robust) {
        return Err(robust_with_all());
    }

    // Validate higher-level sampling weight constancy, reject `_all` under pweights, and apply
    // 2-level `pwscale(size | effective | gk)` transformations.
    let (obs_weights_opt, level_weights_opt): (Option<Vec<f64>>, Option<LevelWeightTree>) =
        if has_pweight {
            let n_lvl = parsed.levels.len();
            let g0 = hierarchy.top_clusters.len();
            let mut lvl_weights: Vec<Vec<Vec<f64>>> = Vec::with_capacity(g0);
            for cl in &hierarchy.top_clusters {
                let mut cl_lvls = Vec::with_capacity(n_lvl);
                for (l, lvl_spec) in parsed.levels.iter().enumerate() {
                    let m_l = cl.local_counts[l];
                    if let Some(ref w_vec) = pw_lvl_raw[l] {
                        let mut first_val: Vec<Option<f64>> = vec![None; m_l];
                        for (k, &obs_i) in cl.obs.iter().enumerate() {
                            let lid = cl.local_ids[l][k];
                            let wv = w_vec[obs_i];
                            match first_val[lid] {
                                None => first_val[lid] = Some(wv),
                                Some(prev) => {
                                    if (wv - prev).abs() > 1e-12 * prev.abs().max(1.0) {
                                        return Err(SessionError::runtime(
                                            459,
                                            format!(
                                                "weight variable must be constant within {}",
                                                lvl_spec.level_var
                                            ),
                                        ));
                                    }
                                }
                            }
                        }
                        cl_lvls.push(first_val.into_iter().map(|v| v.unwrap_or(1.0)).collect());
                    } else {
                        cl_lvls.push(vec![1.0; m_l]);
                    }
                }
                lvl_weights.push(cl_lvls);
            }
            if parsed.levels.iter().any(|l| l.level_var == "_all") {
                return Err(SessionError::runtime(
                    498,
                    "sampling weights not allowed with _all level",
                ));
            }
            let mut obs_w = pw_obs_raw.unwrap_or_else(|| vec![1.0; n]);
            if let Some((scale_mode, _)) = pwscale_opt {
                for (c_idx, cl) in hierarchy.top_clusters.iter().enumerate() {
                    let nj = cl.obs.len() as f64;
                    let s1: f64 = cl.obs.iter().map(|&i| obs_w[i]).sum();
                    match scale_mode {
                        MixedPwScale::Size => {
                            if s1 <= 0.0 {
                                return Err(SessionError::runtime(
                                    430,
                                    "pwscale(size): zero weight sum within group",
                                ));
                            }
                            let factor = nj / s1;
                            for &i in &cl.obs {
                                obs_w[i] *= factor;
                            }
                        }
                        MixedPwScale::Effective => {
                            let s2: f64 = cl.obs.iter().map(|&i| obs_w[i] * obs_w[i]).sum();
                            if s1 <= 0.0 || s2 <= 0.0 {
                                return Err(SessionError::runtime(
                                    430,
                                    "pwscale(effective): zero weight sum within group",
                                ));
                            }
                            let factor = s1 / s2;
                            for &i in &cl.obs {
                                obs_w[i] *= factor;
                            }
                        }
                        MixedPwScale::Gk => {
                            let mean_w1 = if nj > 0.0 { s1 / nj } else { 0.0 };
                            lvl_weights[c_idx][0][0] *= mean_w1;
                            for &i in &cl.obs {
                                obs_w[i] = 1.0;
                            }
                        }
                    }
                }
            }
            (
                if has_obs_pw { Some(obs_w) } else { None },
                Some(lvl_weights),
            )
        } else {
            (None, None)
        };

    let mut level_designs = Vec::with_capacity(parsed.levels.len());
    for (l, lvl) in parsed.levels.iter().enumerate() {
        let mut re_exp = expand_design_matrix(
            session.dataset(),
            &sample,
            &parsed_res[l],
            &lvl.level_var,
            !lvl.noconstant,
        )?;
        let kept_re = screen_collinear(&mut re_exp, &all_rows_orig, &w_orig_f64, false);
        let z_orig = gather_x(&re_exp, &all_rows_orig, &kept_re);
        let ql = kept_re.len();
        let z_mat = if has_obs_fw {
            let mut ze = Vec::with_capacity(n * ql);
            for (i, &c) in fw_counts.iter().enumerate() {
                for _ in 0..c {
                    ze.extend_from_slice(&z_orig[i * ql..(i + 1) * ql]);
                }
            }
            ze
        } else {
            z_orig
        };
        let re_var_names: Vec<String> = kept_re
            .iter()
            .map(|&c| re_exp.spec.columns[c].stripe.1.clone())
            .collect();
        level_designs.push(MixedLevelDesign {
            cov: lvl.cov,
            z_mat,
            q: ql,
            re_var_names: lvl.re_var_names(re_var_names),
        });
    }
    let too_large = |cl| CrossedCluster::new(cl, &level_designs, &[], false).is_none();
    if hierarchy.crossed && hierarchy.top_clusters.iter().any(too_large) {
        return Err(SessionError::runtime(
            950,
            "insufficient memory for the crossed random effects",
        ));
    }
    let z_transforms = scale_re_levels(&mut level_designs, &ones_n, n);
    let ar1_time: Option<Vec<f64>> = if let Some(ref tv) = ar1_tvar {
        let t_orig = extract_numeric_vec(session.dataset(), tv, sample.kept_rows())?;
        let t_exp: Vec<f64> = orig_of_exp.iter().map(|&ki| t_orig[ki]).collect();
        validate_ar1_times(&hierarchy, &t_exp, level_designs.len().checked_sub(1))?;
        Some(t_exp)
    } else {
        None
    };

    let mut model_data = MixedModelData {
        x_mat: x_std,
        y: y_std,
        n,
        px,
        hierarchy,
        level_designs,
        ar1_time,
        reml,
        obs_weights: obs_weights_opt,
        level_weights: level_weights_opt,
        sparse: false,
        moments: Vec::new(),
        products: None,
    };
    let crossed = model_data.hierarchy.crossed;
    let work = dense_work(
        &model_data.hierarchy.top_clusters,
        &model_data.level_designs,
    );
    let nested_sparse = !crossed && model_data.is_plain() && work > dense_work_max;
    model_data.sparse = crossed || nested_sparse;
    if group_work_min.is_finite() {
        let least = group_work_min / model_data.evaluations();
        model_data.products = GroupProducts::of(&model_data, session.processors(), least);
    }
    if model_data.products.is_none() {
        model_data.cache_moments();
    }

    let k_re = model_data.k_re();
    let cancel = session.cancel_token().clone();

    let has_unstructured = model_data
        .level_designs
        .iter()
        .any(|ld| ld.cov == ReCovType::Unstructured && ld.q > 1);
    let build_start_for = |designs: &[MixedLevelDesign],
                           dim: usize,
                           has_ar1: bool,
                           init_lns: f64,
                           init_atr: f64|
     -> Vec<f64> {
        let mut start = vec![0.0; dim];
        let mut off = 0usize;
        for ld in designs {
            let n_sd = match ld.cov {
                ReCovType::Independent | ReCovType::Unstructured => ld.q,
                ReCovType::Identity | ReCovType::Exchangeable => usize::from(ld.q > 0),
            };
            for k in 0..n_sd {
                start[off + k] = init_lns;
            }
            off += ld.cov.n_params(ld.q);
        }
        if has_ar1 {
            start[dim - 1] = init_atr;
        }
        start
    };
    fn eval_prof_ll_and_grad(
        prob: &MixedProfileProblem<'_>,
        bv: &[f64],
    ) -> Option<(f64, Vec<f64>)> {
        if let Some(found) = prob.data.profile_ll_and_grad(bv) {
            return found;
        }
        let ll = prob.loglik(bv);
        if !ll.is_finite() {
            return None;
        }
        let p = bv.len();
        let mut g = vec![0.0; p];
        let mut bp = bv.to_vec();
        let mut bm = bv.to_vec();
        for j in 0..p {
            let h = 1e-5 * bv[j].abs().max(1.0);
            bp[j] = bv[j] + h;
            bm[j] = bv[j] - h;
            let lp = prob.loglik(&bp);
            let lm = prob.loglik(&bm);
            bp[j] = bv[j];
            bm[j] = bv[j];
            if lp.is_finite() && lm.is_finite() {
                g[j] = (lp - lm) / (2.0 * h);
            } else {
                return None;
            }
        }
        Some((ll, g))
    }

    // For `cov(un)` models, first fit the strictly nested `cov(ind)` model on the same standardized
    // `Z` design so `cov(un)` warm-starts from the nested optimum and can never stop below it.
    let nested_ind: Option<(f64, Vec<f64>)> = if has_unstructured && max_iter >= 10 {
        let orig_covs: Vec<ReCovType> = model_data.level_designs.iter().map(|ld| ld.cov).collect();
        for ld in &mut model_data.level_designs {
            if ld.cov == ReCovType::Unstructured && ld.q > 1 {
                ld.cov = ReCovType::Independent;
            }
        }
        let k_ind = model_data.k_re();
        let ind_prob = MixedProfileProblem {
            data: &model_data,
            dim: k_ind,
        };
        let ind_inits: Vec<(f64, f64)> = if model_data.has_ar1() {
            vec![(-0.7, 0.0), (-2.3, 0.0), (-0.7, 0.5)]
        } else {
            vec![(-0.7, 0.0), (-2.3, 0.0)]
        };
        let mut ind_best_ll = f64::NEG_INFINITY;
        let mut ind_best_b = vec![0.0; k_ind];
        for (lns0, atr0) in ind_inits {
            let st = build_start_for(
                &model_data.level_designs,
                k_ind,
                model_data.has_ar1(),
                lns0,
                atr0,
            );
            if let Ok(f) = maximize_bfgs_then_newton(
                &ind_prob,
                |bv| eval_prof_ll_and_grad(&ind_prob, bv),
                st,
                max_iter.min(80),
                &cancel,
            ) && f.derivs.ll > ind_best_ll
            {
                ind_best_ll = f.derivs.ll;
                ind_best_b = f.b;
            }
        }
        for (ld, cov) in model_data.level_designs.iter_mut().zip(orig_covs) {
            ld.cov = cov;
        }
        ind_best_ll.is_finite().then_some((ind_best_ll, ind_best_b))
    } else {
        None
    };

    // Optimize profile log-likelihood over unconstrained relative variance parameters `phi_rel`
    // (using unconstrained log-Cholesky for `Unstructured` levels on centered+scaled `Z`).
    let prof_prob = MixedProfileProblem {
        data: &model_data,
        dim: k_re,
    };
    let mut best_theta_rel = vec![0.0; k_re];
    let mut best_ll = f64::NEG_INFINITY;
    let mut best_converged = false;
    let mut best_iters = 0usize;

    let mut starts: Vec<Vec<f64>> = Vec::new();
    let mut nested_un_exact: Option<(f64, Vec<f64>)> = None;
    if let Some((ll_ind, ref b_ind)) = nested_ind {
        let embed_ind = |kick: f64| -> Vec<f64> {
            let mut out = vec![0.0; k_re];
            let mut src_off = 0usize;
            let mut dst_off = 0usize;
            for ld in &model_data.level_designs {
                let np_un = ld.cov.n_params(ld.q);
                if ld.cov == ReCovType::Unstructured && ld.q > 1 {
                    let mut sds = Vec::with_capacity(ld.q);
                    for k in 0..ld.q {
                        let lns = if kick != 0.0 {
                            b_ind[src_off + k].max(-2.5)
                        } else {
                            b_ind[src_off + k]
                        };
                        out[dst_off + k] = lns;
                        sds.push(lns.exp());
                    }
                    if kick != 0.0 {
                        let mut c_idx = dst_off + ld.q;
                        for (i, &sd_i) in sds.iter().enumerate().take(ld.q).skip(1) {
                            for _j in 0..i {
                                out[c_idx] = kick * 0.25 * sd_i.clamp(0.05, 1.0);
                                c_idx += 1;
                            }
                        }
                    }
                    src_off += ld.q;
                } else {
                    out[dst_off..dst_off + np_un].copy_from_slice(&b_ind[src_off..src_off + np_un]);
                    src_off += np_un;
                }
                dst_off += np_un;
            }
            if model_data.has_ar1() {
                out[k_re - 1] = b_ind[b_ind.len() - 1];
            }
            out
        };
        let exact_start = embed_ind(0.0);
        nested_un_exact = Some((ll_ind, exact_start.clone()));
        starts.push(exact_start);
        starts.push(embed_ind(1.0));
        starts.push(embed_ind(-1.0));
    }

    // Try sensible starting points (moderate and small RE SD ratios; plus positive AR(1) rho)
    let init_pairs: Vec<(f64, f64)> = if model_data.has_ar1() {
        vec![(-0.7, 0.0), (-2.3, 0.0), (-0.7, 0.5), (-2.3, 0.5)]
    } else {
        vec![(-0.7, 0.0), (-2.3, 0.0)]
    };
    for (init_lns, init_atr) in init_pairs {
        starts.push(build_start_for(
            &model_data.level_designs,
            k_re,
            model_data.has_ar1(),
            init_lns,
            init_atr,
        ));
    }
    for start in starts {
        if let Ok(fit) = maximize_bfgs_then_newton(
            &prof_prob,
            |bv| eval_prof_ll_and_grad(&prof_prob, bv),
            start,
            max_iter,
            &cancel,
        ) && fit.derivs.ll > best_ll
        {
            best_ll = fit.derivs.ll;
            best_theta_rel = fit.b;
            best_converged = fit.converged;
            best_iters = fit.iterations;
        }
    }
    if let Some((ll_ind, ref exact_start)) = nested_un_exact {
        if best_ll < ll_ind - 1e-6
            && let Ok(fit) = maximize_damped(&prof_prob, exact_start.clone(), max_iter, &cancel)
            && fit.derivs.ll > best_ll
        {
            best_ll = fit.derivs.ll;
            best_theta_rel = fit.b;
            best_converged = fit.converged;
            best_iters = fit.iterations;
        }
        if best_ll < ll_ind - 1e-5 {
            best_converged = false;
        }
    }
    if !best_converged && max_iter > 0 {
        for (init_lns, init_atr) in [(-1.5, 0.0), (-3.5, 0.0)] {
            let start = build_start_for(
                &model_data.level_designs,
                k_re,
                model_data.has_ar1(),
                init_lns,
                init_atr,
            );
            if let Ok(fit) = maximize_damped(&prof_prob, start, max_iter, &cancel)
                && fit.derivs.ll > best_ll
            {
                best_ll = fit.derivs.ll;
                best_theta_rel = fit.b;
                best_converged = fit.converged;
                best_iters = fit.iterations;
            }
        }
        if let Some((ll_ind, _)) = nested_un_exact
            && best_ll < ll_ind - 1e-5
        {
            best_converged = false;
        }
    }

    // Next to a variance of zero the last bits can decide whether the steps converge.  A model that
    // converges with the dense matrix still does.
    if (nested_sparse || model_data.products.is_some()) && !best_converged {
        cancel.check()?;
        session.set_rng_state(rng);
        return exec_mixed_inner(session, cmd, rest, f64::INFINITY, f64::INFINITY);
    }

    let (ll_opt_std, beta_std, lnsig_e_opt) =
        model_data.profile_ll(&best_theta_rel).ok_or_else(|| {
            SessionError::runtime(430, "mixed: failed to evaluate profile likelihood")
        })?;
    let eff_n_total = model_data.eff_n_total();
    let ll_opt = if reml {
        ll_opt_std - x_scale.log_det_scale() - (n.saturating_sub(px) as f64) * ln_y_scale
    } else {
        ll_opt_std - eff_n_total * ln_y_scale
    };
    let theta_abs_std = model_data.rel_to_abs(&best_theta_rel, lnsig_e_opt);

    let (_, xvx_std) = model_data
        .cluster_lls_at(std::slice::from_ref(&beta_std), &theta_abs_std, lnsig_e_opt)
        .filter(|(lls, _)| lls[0].is_some())
        .ok_or_else(|| SessionError::runtime(430, "mixed: singular variance matrix at optimum"))?;

    let mut beta_opt: Vec<f64> = x_scale
        .beta_to_orig(&beta_std)
        .into_iter()
        .map(|v| v * y_scale)
        .collect();
    if let Some(ref c_orig) = const_span_orig {
        for j in 0..px {
            beta_opt[j] += y_shift * c_orig[j];
        }
    }
    let lnsig_e_orig = lnsig_e_opt + ln_y_scale;
    let k_r = k_re + 1;
    let p_act = px + k_r;

    let neg_h_std = mixed_full_neg_hessian(
        &model_data,
        &beta_std,
        &theta_abs_std,
        lnsig_e_opt,
        &xvx_std,
    );
    let mut mixed_params_std = Vec::with_capacity(p_act);
    mixed_params_std.extend_from_slice(&beta_std);
    mixed_params_std.extend(pack_mixed_vparam(&model_data, &theta_abs_std, lnsig_e_opt));
    let mixed_bnd = mark_re_boundary_params(
        &model_data.level_designs,
        &mixed_params_std,
        px,
        lnsig_e_opt,
        p_act,
    );
    let g0 = model_data.hierarchy.top_clusters.len();
    let (v_act_std, rank_act, n_clust_out) = match &vce {
        VceSpec::Oim | VceSpec::Unadjusted => {
            let (inv, _) = invert_oim_psd(&neg_h_std, p_act, &mixed_bnd, 0);
            // Stata `mixed` counts all active fixed + variance parameters in `e(rank)` so
            // `estat ic` (AIC/BIC) and `lrtest` remain consistent on boundary fits.
            (inv, p_act, None)
        }
        VceSpec::Robust => {
            let scores = mixed_cluster_scores(&model_data, &beta_std, &theta_abs_std, lnsig_e_opt);
            // Under `pwscale(gk)`, top-level groups whose obs weights sum to zero receive a zero
            // group weight and are excluded from `N_clust` and the `G / (G - 1)` sandwich factor.
            let mut active_scores = Vec::with_capacity(scores.len());
            let mut g_active = 0usize;
            for c_idx in 0..g0 {
                let w_top = model_data
                    .level_weights
                    .as_ref()
                    .and_then(|lw| lw.get(c_idx))
                    .and_then(|cl| cl.first())
                    .and_then(|l0| l0.first())
                    .copied()
                    .unwrap_or(1.0);
                if w_top > 0.0 {
                    active_scores.extend_from_slice(&scores[c_idx * p_act..(c_idx + 1) * p_act]);
                    g_active += 1;
                }
            }
            if g_active == 0 {
                (vec![0.0; p_act * p_act], 0, Some(0))
            } else {
                let (v, _) = compute_me_sandwich_vce(
                    &neg_h_std,
                    &active_scores,
                    None,
                    g_active,
                    p_act,
                    Some(&mixed_bnd),
                    0,
                );
                (v, p_act, Some(g_active))
            }
        }
        VceSpec::Cluster(cv) => {
            // Map each top-level cluster to its cluster ID (validating nesting within `cv`)
            let (orig_cids, n_cl) = cluster_groups(session, cv, &sample, &all_rows_orig)?;
            let obs_cids: Vec<usize> = orig_of_exp.iter().map(|&ki| orig_cids[ki]).collect();
            let mut top_cids = Vec::with_capacity(g0);
            for cl in &model_data.hierarchy.top_clusters {
                let c0 = obs_cids[cl.obs[0]];
                if cl.obs.iter().any(|&oi| obs_cids[oi] != c0) {
                    return Err(SessionError::runtime(
                        459,
                        format!("highest-level groups are not nested within {cv}"),
                    ));
                }
                top_cids.push(c0);
            }
            if one_cluster {
                return Err(robust_with_all());
            }
            let scores = mixed_cluster_scores(&model_data, &beta_std, &theta_abs_std, lnsig_e_opt);
            let (v, _) = compute_me_sandwich_vce(
                &neg_h_std,
                &scores,
                Some((&top_cids, n_cl)),
                g0,
                p_act,
                Some(&mixed_bnd),
                0,
            );
            (v, p_act, Some(n_cl))
        }
        _ => {
            return Err(SessionError::runtime(
                198,
                format!("vce({}) not allowed", vce.stata_name()),
            ));
        }
    };
    let mut v_act = x_scale.unscale_vce(&v_act_std, p_act);
    for r in 0..px {
        for c in 0..p_act {
            v_act[r * p_act + c] *= y_scale;
        }
    }
    for r in 0..p_act {
        for c in 0..px {
            v_act[r * p_act + c] *= y_scale;
        }
    }
    let mut theta_abs_opt = theta_abs_std.clone();
    let n_lvl_re = model_data.k_re_levels();
    let re_orig = unscale_re_params_and_vce(
        &model_data.level_designs,
        &z_transforms,
        &theta_abs_std[..n_lvl_re],
        &mut v_act,
        p_act,
        px,
        y_scale,
        lnsig_e_opt,
    );
    theta_abs_opt[..n_lvl_re].copy_from_slice(&re_orig);

    let mut b_act = Vec::with_capacity(p_act);
    b_act.extend_from_slice(&beta_opt);
    b_act.extend(pack_mixed_vparam(&model_data, &theta_abs_opt, lnsig_e_orig));

    // Assemble stripes matching Stata 19.5 (`lns{lvl}_{eq}_{k}`, `atr{lvl}_{eq}_{i}_{j}`).
    let re_level_specs: Vec<(ReCovType, usize, usize, usize)> = model_data
        .level_designs
        .iter()
        .enumerate()
        .map(|(l, ld)| {
            let (run_idx, run_start) = level_run_of_eq[l];
            (ld.cov, ld.q, run_idx + 1, (l - run_start) + 1)
        })
        .collect();
    let mut re_cols = mixed_re_param_stripes(&re_level_specs);
    re_cols.push(aux_column_spec("lnsig_e", "_cons"));
    if model_data.has_ar1() {
        re_cols.push(aux_column_spec("r_atr1", "_cons"));
    }

    let kx = fe_exp.spec.n_cols();
    let k_total = kx + k_r;
    let mut act_cols = kept_fe.clone();
    for j in 0..k_r {
        act_cols.push(kx + j);
    }
    let (b_full, v_full) = embed(&b_act, &v_act, &act_cols, k_total);
    let mut design = fe_exp.spec;
    design.columns.extend(re_cols);
    let stripes: Vec<(String, String)> = design.columns.iter().map(|c| c.stripe.clone()).collect();

    let non_cons: Vec<usize> = kept_fe
        .iter()
        .copied()
        .filter(|&c| {
            !matches!(
                design.columns[c].components.as_slice(),
                [FittedComponent::Constant]
            )
        })
        .collect();
    let cl_arg = n_clust_out.map(|g| (&[][..], g));
    let (chi2, df_m, p_val) =
        wald_model_test(&b_full, &v_full, k_total, &non_cons, non_cons.len(), cl_arg);

    let k_rs: usize = model_data
        .level_designs
        .iter()
        .map(|ld| match ld.cov {
            ReCovType::Independent | ReCovType::Unstructured => ld.q,
            ReCovType::Identity | ReCovType::Exchangeable => usize::from(ld.q > 0),
        })
        .sum::<usize>()
        + 1;
    let k_rc = k_r.saturating_sub(k_rs);
    let chi2_c = (2.0 * (ll_opt - ll_c)).max(0.0);
    let df_c = k_re as f64;
    let p_c = if k_re == 1 && !model_data.has_ar1() {
        0.5 * chi2_tail(1.0, chi2_c)
    } else {
        chi2_tail(df_c, chi2_c)
    };

    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n as f64);
    put(&mut scalars, "ll", ll_opt);
    put(&mut scalars, "df_m", df_m);
    put(&mut scalars, "chi2", chi2);
    put(&mut scalars, "p", p_val);
    // `|| id:, noconstant` alone leaves a linear regression, reported without its levels.
    let has_effects = model_data.level_designs.iter().any(|ld| ld.q > 0) || model_data.has_ar1();
    if has_effects && matches!(vce, VceSpec::Oim | VceSpec::Unadjusted) && !has_pweight {
        put(&mut scalars, "ll_c", ll_c);
        put(&mut scalars, "chi2_c", chi2_c);
        put(&mut scalars, "df_c", df_c);
        put(&mut scalars, "p_c", p_c);
    }
    put(&mut scalars, "k", k_total as f64);
    put(&mut scalars, "k_f", px as f64);
    put(&mut scalars, "k_r", k_r as f64);
    put(&mut scalars, "k_rs", k_rs as f64);
    put(&mut scalars, "k_rc", k_rc as f64);
    put(&mut scalars, "k_eq", (1 + k_r) as f64);
    put(&mut scalars, "rank", rank_act as f64);
    put(&mut scalars, "ic", best_iters as f64);
    put(
        &mut scalars,
        "converged",
        if best_converged { 1.0 } else { 0.0 },
    );
    put(&mut scalars, "rc", if best_converged { 0.0 } else { 430.0 });

    let ivars: Vec<String> = parsed.levels.iter().map(|l| l.level_var.clone()).collect();
    let revars: Vec<String> = model_data
        .level_designs
        .iter()
        .flat_map(|ld| ld.re_var_names.iter().cloned())
        .collect();
    let mixed_title = if has_pweight {
        "Mixed-effects regression"
    } else if reml {
        "Mixed-effects REML regression"
    } else {
        "Mixed-effects ML regression"
    };
    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", cmd),
            ("cmdline", &format!("{cmd} {}", rest.trim())),
            ("depvar", &depvar),
            ("predict", "mixed_p"),
            ("title", mixed_title),
            ("method", if reml { "REML" } else { "ML" }),
            ("chi2type", "Wald"),
            ("opt", "ml"),
            ("properties", "b V"),
        ],
    );
    if has_effects {
        let designs = &model_data.level_designs;
        let dims: Vec<String> = designs.iter().map(|ld| ld.q.to_string()).collect();
        let types: Vec<&str> = designs
            .iter()
            .map(MixedLevelDesign::stata_vartype)
            .collect();
        put_macros(
            &mut macros,
            &[
                ("ivars", &ivars.join(" ")),
                ("revars", &revars.join(" ")),
                ("redim", &dims.join(" ")),
                ("vartypes", &types.join(" ")),
            ],
        );
    }
    match &vce {
        VceSpec::Robust => {
            macros.insert("vce".to_string(), "cluster".to_string());
            macros.insert("vcetype".to_string(), "Robust".to_string());
            put(&mut scalars, "N_clust", n_clust_out.unwrap_or(g0) as f64);
            if let Some(top_iv) = ivars.first() {
                macros.insert("clustvar".to_string(), top_iv.clone());
            }
        }
        VceSpec::Cluster(cv) => {
            macros.insert("vce".to_string(), "cluster".to_string());
            macros.insert("vcetype".to_string(), "Robust".to_string());
            macros.insert("clustvar".to_string(), cv.clone());
            if let Some(g) = n_clust_out {
                put(&mut scalars, "N_clust", g as f64);
            }
        }
        _ => {}
    }
    if let Some(ref tv) = ar1_tvar {
        macros.insert("rstructure".to_string(), "ar".to_string());
        macros.insert("resopt".to_string(), format!("ar 1, t({tv})"));
    } else {
        macros.insert("rstructure".to_string(), "independent".to_string());
    }
    put_weight_macros(&mut macros, weight.as_ref());
    for (run_idx, expr_opt) in distinct_lvl_pw_expr.iter().enumerate() {
        if let Some(expr) = expr_opt {
            macros.insert(format!("pweight{}", run_idx + 1), expr.clone());
        }
    }
    if has_pweight {
        let mut mw_factors: Vec<String> = Vec::new();
        if has_obs_pw && let Some(ref w_clause) = weight {
            mw_factors.push(format!("({})", w_clause.expr.trim()));
        }
        for expr in distinct_lvl_pw_expr.iter().flatten() {
            mw_factors.push(format!("({})", expr.trim()));
        }
        if !mw_factors.is_empty() {
            macros.insert("marginswtype".to_string(), "pweight".to_string());
            macros.insert(
                "marginswexp".to_string(),
                format!("= {}", mw_factors.join("*")),
            );
        }
    }
    if let Some((_, ref raw_pws)) = pwscale_opt {
        macros.insert("pwscale".to_string(), raw_pws.clone());
    }

    let mut extra_matrices = BTreeMap::new();
    if has_effects {
        put_group_matrices(&mut extra_matrices, &model_data.hierarchy, &ivars, true);
    }

    // Precompute BLUPs & conditional SEs keyed by cumulative level tuple inside `absorbed_fe`
    // (zero synthetic `_aie_*` matrices/macros in `e()`, and invariant to post-fit `sort`/`drop`).
    let mut absorbed_fe: Vec<AbsorbedFeEstimate> = Vec::new();
    if !model_data.level_designs.is_empty()
        && let Some((re_cols_vals, se_cols_vals)) = model_data.compute_blups(
            &beta_std,
            &theta_abs_std,
            lnsig_e_opt,
            &xvx_std,
            &z_transforms,
        )
    {
        let mut flat_r = 0usize;
        for (l, ld) in model_data.level_designs.iter().enumerate() {
            let factor_var = &parsed.levels[l].factor_var;
            let cum_ivars = re_group_vars(&parsed.levels, l);
            let lvl_name = &ivars[l];
            for (r, re_name) in ld.re_var_names.iter().enumerate() {
                let slope_var = if re_name == "_cons" || factor_var.is_some() {
                    None
                } else {
                    Some(re_name.clone())
                };
                let mut blup_map = BTreeMap::new();
                let mut se_map = BTreeMap::new();
                for (ei, &ki) in orig_of_exp.iter().enumerate() {
                    let orig_row = sample.kept_rows()[ki];
                    if let Some(key) = fe_key_for_levels(session, &cum_ivars, orig_row) {
                        blup_map
                            .entry(key.clone())
                            .or_insert(re_cols_vals[flat_r][ei] * y_scale);
                        se_map
                            .entry(key)
                            .or_insert(se_cols_vals[flat_r][ei] * y_scale);
                    }
                }
                absorbed_fe.push(AbsorbedFeEstimate {
                    group_vars: cum_ivars.clone(),
                    slope_var: slope_var.clone(),
                    saved_var: Some(format!("re:{l}:{r}:{lvl_name}:{re_name}")),
                    group_values: blup_map.into(),
                });
                // Stata disallows `predict, reses` under robust/cluster VCE after sampling weights;
                // under `vce(oim)` we post exact conditional posterior SEs computed above.
                if !has_pweight || matches!(vce, VceSpec::Oim) {
                    absorbed_fe.push(AbsorbedFeEstimate {
                        group_vars: cum_ivars.clone(),
                        slope_var,
                        saved_var: Some(format!("reses:{l}:{r}:{lvl_name}:{re_name}")),
                        group_values: se_map.into(),
                    });
                }
                flat_r += 1;
            }
        }
    }

    let res = EstimationResult {
        cmd: cmd.to_string(),
        depvar,
        title: mixed_title.to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices,
        esample: sample.kept_mask(),
        design,
        absorbed_fe,
        absorbed_constant_shift: 0.0,
        // `margins` currently reads `e(wexp)` rather than `e(marginswexp)`, so fail closed when
        // level-specific `pweight()` is active (`predict` routes to `heavy_predict` directly).
        prediction_link: if has_lvl_pw {
            PredictionLink::Unsupported
        } else {
            PredictionLink::Linear
        },
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    res.publish_owned_with_display(session, level, display)?;
    if !display.notable {
        post_mixed_r_table(session, level, variances, tables);
    }
    if !best_converged && !explicit_iterate {
        return Err(SessionError::runtime(430, "convergence not achieved"));
    }
    Ok(())
}

// =============================================================================================
// 2. Generalized linear mixed-effects (`melogit`, `meologit`, `meoprobit`, `metobit`, `mepoisson`,
// `menbreg`)
// =============================================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeFamily {
    Logit,
    OLogit,
    OProbit,
    Tobit,
    Poisson,
    /// Negative binomial with a variance of `mu + alpha * mu^2`.
    NbMean,
    /// Negative binomial with a variance of `mu + delta * mu`.
    NbConstant,
}

impl MeFamily {
    fn cmd_name(self) -> &'static str {
        match self {
            Self::Logit => "melogit",
            Self::OLogit => "meologit",
            Self::OProbit => "meoprobit",
            Self::Tobit => "metobit",
            Self::Poisson => "mepoisson",
            Self::NbMean | Self::NbConstant => "menbreg",
        }
    }

    /// `e(dispersion)` of a negative binomial model and the name of its parameter.
    fn dispersion(self) -> Option<[&'static str; 2]> {
        match self {
            Self::NbMean => Some(["mean", "lnalpha"]),
            Self::NbConstant => Some(["constant", "lndelta"]),
            _ => None,
        }
    }

    /// Whether the outcome is a count, with a logarithmic link.
    fn counts(self) -> bool {
        self == Self::Poisson || self.dispersion().is_some()
    }

    fn title(self) -> &'static str {
        match self {
            Self::Logit => "Mixed-effects logistic regression",
            Self::OLogit => "Mixed-effects ordered logistic regression",
            Self::OProbit => "Mixed-effects ordered probit regression",
            Self::Tobit => "Mixed-effects tobit regression",
            Self::Poisson => "Mixed-effects Poisson regression",
            Self::NbMean | Self::NbConstant => "Mixed-effects nbinomial regression",
        }
    }

    /// `e(family)` and `e(link)`.
    fn family_and_link(self) -> [&'static str; 2] {
        match self {
            Self::Logit => ["bernoulli", "logit"],
            Self::OLogit => ["ordinal", "logit"],
            Self::OProbit => ["ordinal", "probit"],
            Self::Tobit => ["gaussian", "identity"],
            Self::Poisson => ["poisson", "log"],
            Self::NbMean | Self::NbConstant => ["nbinomial", "log"],
        }
    }
}

/// Below this logarithm of its dispersion a negative binomial model is the Poisson model. Without
/// overdispersion in the data the estimate would otherwise go down without end. With
/// `dispersion(mean)` the variance is `mu (1 + alpha mu)`: large counts need a lower limit.
fn least_ln_dispersion(family: MeFamily, y: &[f64]) -> f64 {
    let largest = match family {
        MeFamily::NbMean => y.iter().fold(1e3, |m: f64, &v| m.max(v)),
        _ => 1e3,
    };
    (-18.0 - (largest / 1e3).ln()).max(-35.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MeIntMethod {
    Mvaghermite,
    Mcaghermite,
    Ghermite,
    Laplace,
}

impl MeIntMethod {
    fn stata_name(self) -> &'static str {
        match self {
            Self::Mvaghermite => "mvaghermite",
            Self::Mcaghermite => "mcaghermite",
            Self::Ghermite => "ghermite",
            Self::Laplace => "laplace",
        }
    }
}

#[derive(Clone, Copy)]
struct ObsFullDerivs2 {
    ll: f64,
    d_eta: f64,
    h_eta_eta: f64,
    c_hi: usize,
    d_hi: f64,
    h_hihi: f64,
    h_hi_eta: f64,
    c_lo: usize,
    d_lo: f64,
    h_lolo: f64,
    h_lo_eta: f64,
    h_hilo: f64,
    d_ls: f64,
    h_eta_ls: f64,
    h_lsls: f64,
}

impl ObsFullDerivs2 {
    const ZERO: Self = Self {
        ll: 0.0,
        d_eta: 0.0,
        h_eta_eta: 0.0,
        c_hi: usize::MAX,
        d_hi: 0.0,
        h_hihi: 0.0,
        h_hi_eta: 0.0,
        c_lo: usize::MAX,
        d_lo: 0.0,
        h_lolo: 0.0,
        h_lo_eta: 0.0,
        h_hilo: 0.0,
        d_ls: 0.0,
        h_eta_ls: 0.0,
        h_lsls: 0.0,
    };
}

struct MeGlmData {
    family: MeFamily,
    x_mat: Vec<f64>,
    y: Vec<f64>,
    y_cat: Vec<usize>,
    n_cats: usize,
    censor: Vec<TobitCensor>,
    off: Vec<f64>,
    w: Vec<f64>,
    n: usize,
    px: usize,
    hierarchy: Hierarchy,
    level_designs: Vec<MixedLevelDesign>,
    n_quad: usize,
    gh_z: Vec<f64>,
    gh_lnw: Vec<f64>,
    intmethod: MeIntMethod,
    /// `ln(y!)` for a Poisson model.
    ln_factorials: Vec<f64>,
    /// [`least_ln_dispersion`] of a fit. A prediction takes the estimate as it is.
    least_ln_dispersion: f64,
    /// Of the clusters.
    shares: PanelShares,
    /// The parameters of the last log likelihood, and the clusters there.
    last: Mutex<Option<(Vec<f64>, Arc<ClusterLlsAdapts>)>>,
}

/// What [`MeGlmData::eval_1d_ll_grad_neg_h`] adds up, for the clusters of a share.
#[derive(Default)]
struct Me1dParts {
    adapts: Vec<(f64, f64)>,
    ll: Vec<f64>,
    /// `p` for each cluster.
    grad: Vec<f64>,
    /// The standard deviations of effect and error by themselves and with each other.
    h_sd: Vec<[f64; 3]>,
    /// For each row its coefficients by themselves, and with the standard deviation of the effect,
    /// the cutpoints above and below and the standard deviation of the error.
    h_row: Vec<[f64; 5]>,
    /// What to take from which cell of a cutpoint, and how many of these there are after each
    /// cluster.
    h_cuts: Vec<(usize, f64)>,
    cuts_end: Vec<usize>,
    /// For each node its weight, negative, and its deviation from the mean gradient.
    node: Vec<f64>,
    dev: Vec<f64>,
}

/// Standardized effects `v` of a cluster with crossed levels, the joint log-density there, and each
/// observation's linear predictor, weighted score and weighted curvature.
struct CrossedPoint {
    v: Vec<f64>,
    ll: f64,
    eta: Vec<f64>,
    score: Vec<f64>,
    curv: Vec<f64>,
}

/// Result of [`MeGlmData::crossed_laplace`].
struct CrossedMode<'a> {
    ll: f64,
    at: CrossedPoint,
    /// Factored at the mode.
    effects: CrossedCluster<'a>,
    /// Rows of `B`, `width` entries each.
    rows: Vec<(usize, f64)>,
    width: usize,
}

impl MeGlmData {
    /// The clusters in shares for `threads`, with `n_quad` nodes for each effect. A cluster may keep
    /// `numbers` numbers for each node until they are added up.
    fn cluster_shares(
        threads: usize,
        hierarchy: &Hierarchy,
        levels: &[MixedLevelDesign],
        n_quad: usize,
        numbers: usize,
    ) -> PanelShares {
        let effects: usize = levels.iter().map(|level| level.q).sum();
        // The steps to the mode take less than the last pass over the nodes does.
        let points = n_quad.saturating_pow(effects as u32).clamp(1, 1 << 12);
        let sizes = hierarchy.top_clusters.iter().map(|cl| cl.obs.len());
        PanelShares::new(threads, sizes, points, |rows| 5 * rows + n_quad * numbers)
    }

    /// For [`Self::ln_factorials`].
    fn ln_factorials(family: MeFamily, y: &[f64]) -> Vec<f64> {
        if family != MeFamily::Poisson {
            return Vec::new();
        }
        let ln_factorial = |y: &f64| statrs::function::gamma::ln_gamma(y + 1.0);
        y.iter().map(ln_factorial).collect()
    }

    fn n_cuts(&self) -> usize {
        match self.family {
            MeFamily::OLogit | MeFamily::OProbit => self.n_cats.saturating_sub(1),
            _ => 0,
        }
    }

    fn k_re(&self) -> usize {
        self.level_designs
            .iter()
            .map(|ld| ld.cov.n_params(ld.q))
            .sum()
    }

    /// Whether the last parameter is the logarithm of the errors' standard deviation, or of the
    /// overdispersion.
    fn has_lnsig_e(&self) -> bool {
        self.family == MeFamily::Tobit || self.family.dispersion().is_some()
    }

    fn dim(&self) -> usize {
        self.px + self.n_cuts() + self.k_re() + usize::from(self.has_lnsig_e())
    }

    /// Observation log-likelihood, `d(ll)/d(eta)`, and [`Self::curvature`] at the linear
    /// predictor `eta` (including offset and random effects), cutpoints `cuts`, and `lnsig_e`.
    fn obs_eta_derivs(&self, i: usize, eta: f64, cuts: &[f64], lnsig_e: f64) -> (f64, f64, f64) {
        let od = self.obs_full_derivs2(i, eta, cuts, lnsig_e, false);
        if !od.ll.is_finite() {
            return (f64::NEG_INFINITY, 0.0, 1.0);
        }
        (od.ll, od.d_eta, self.curvature(i, od.h_eta_eta))
    }

    /// The second derivative `h` by `eta` with the other sign, and away from 0 where the log
    /// likelihood is concave. With `dispersion(constant)` a count far above its mean is not.
    fn curvature(&self, i: usize, h: f64) -> f64 {
        match self.family {
            MeFamily::Logit | MeFamily::Poisson | MeFamily::NbMean => (-h).max(1e-12),
            MeFamily::NbConstant => -h,
            MeFamily::OLogit | MeFamily::OProbit => (-h).max(1e-10),
            MeFamily::Tobit => match self.censor[i] {
                TobitCensor::Uncensored => -h,
                TobitCensor::Left(_) | TobitCensor::Right(_) => (-h).max(1e-10),
            },
        }
    }

    /// Whether an observation has no parameters but `eta`, and [`EtaRows`] knows the model.
    fn has_eta_rows(&self) -> bool {
        matches!(self.family, MeFamily::Logit | MeFamily::Poisson)
    }

    /// Hands log likelihood, first and second derivative by `eta` at each of `etas` to `take`: at
    /// the first ones for each of `obs`, then again from the first of `obs`. `ln(y!)` is left out if
    /// `skip_ln_factorial`.
    #[inline]
    fn each_eta(
        &self,
        obs: &[usize],
        etas: &[f64],
        (cuts, lnsig_e): (&[f64], f64),
        skip_ln_factorial: bool,
        mut take: impl FnMut(usize, [f64; 3]),
    ) {
        if !self.has_eta_rows() || etas.len() < 5 {
            for (j, (&eta, &i)) in etas.iter().zip(obs.iter().cycle()).enumerate() {
                let od = self.obs_full_derivs2(i, eta, cuts, lnsig_e, skip_ln_factorial);
                take(j, [od.ll, od.d_eta, od.h_eta_eta]);
            }
            return;
        }
        let counts = self.family == MeFamily::Poisson;
        // All of `obs` some times over, so that the outcomes stay where they are.
        let few = obs.len() <= ROWS;
        let at_a_time = if few {
            ROWS / obs.len() * obs.len()
        } else {
            ROWS
        };
        EtaRows::with(|rows| {
            for (part, etas) in etas.chunks(at_a_time).enumerate() {
                let first = part * at_a_time;
                if part == 0 || !few {
                    let from = first % obs.len();
                    for j in 0..etas.len() {
                        let i = obs[(from + j) % obs.len()];
                        rows.y[j] = self.y[i];
                        rows.ln_factorial[j] = match counts && !skip_ln_factorial {
                            true => self.ln_factorials[i],
                            false => 0.0,
                        };
                    }
                }
                rows.eta[..etas.len()].copy_from_slice(etas);
                rows.compute(counts, etas.len());
                for j in 0..etas.len() {
                    take(first + j, [rows.ll[j], rows.d1[j], rows.d2[j]]);
                }
            }
        });
    }

    /// Adds the weighted log likelihoods of all `obs` to each of `sums`, the first ones at the first
    /// of `etas` and so on. The sum is minus infinity where one of them is not a number.
    fn add_lls(&self, obs: &[usize], etas: &[f64], others: (&[f64], f64), sums: &mut [f64]) {
        let (mut at, mut left) = (0, obs.len());
        self.each_eta(obs, etas, others, false, |j, [ll, ..]| {
            if left == 0 {
                (at, left) = (at + 1, obs.len());
            }
            let i = obs[obs.len() - left];
            debug_assert_eq!(at * obs.len() + obs.len() - left, j);
            left -= 1;
            sums[at] = if ll.is_finite() {
                sums[at] + self.w[i] * ll
            } else {
                f64::NEG_INFINITY
            };
        });
    }

    /// Exact unclamped 1st and 2nd observation derivatives wrt `(eta, cuts, lnsig_e)` for
    /// 1-pass analytic Hessians (`MeGlmFixedProb` and 1D `mcaghermite`/`mvaghermite`/`ghermite`).
    fn obs_full_derivs2(
        &self,
        i: usize,
        eta: f64,
        cuts: &[f64],
        lnsig_e: f64,
        skip_poisson_ln_gamma: bool,
    ) -> ObsFullDerivs2 {
        let mut out = ObsFullDerivs2::ZERO;
        match self.family {
            MeFamily::Logit => {
                let y = self.y[i];
                let (ll, p, omf) = if eta >= 0.0 {
                    let e = (-eta).exp();
                    let inv = 1.0 / (1.0 + e);
                    (y * eta - eta - e.ln_1p(), inv, e * inv)
                } else {
                    let e = eta.exp();
                    let inv = 1.0 / (1.0 + e);
                    (y * eta - e.ln_1p(), e * inv, inv)
                };
                out.ll = ll;
                out.d_eta = y - p;
                out.h_eta_eta = -p * omf;
            }
            MeFamily::Poisson => {
                let eta_c = eta.clamp(-30.0, 30.0);
                let mu = eta_c.exp();
                let y = self.y[i];
                let lg = if skip_poisson_ln_gamma {
                    0.0
                } else {
                    self.ln_factorials[i]
                };
                out.ll = y * eta_c - mu - lg;
                out.d_eta = y - mu;
                out.h_eta_eta = if eta.abs() < 30.0 { -mu } else { 0.0 };
            }
            MeFamily::NbMean | MeFamily::NbConstant => {
                let derivs = if self.family == MeFamily::NbMean {
                    nb2_obs_derivs
                } else {
                    nb1_obs_derivs
                };
                let (ll, d_eta, d_ls, h_eta_eta, h_eta_ls, h_lsls) =
                    derivs(self.y[i], eta, lnsig_e.max(self.least_ln_dispersion));
                (out.ll, out.d_eta, out.h_eta_eta) = (ll, d_eta, h_eta_eta);
                if lnsig_e > self.least_ln_dispersion {
                    (out.d_ls, out.h_eta_ls, out.h_lsls) = (d_ls, h_eta_ls, h_lsls);
                }
            }
            MeFamily::OLogit => {
                let k = self.y_cat[i];
                let m = cuts.len();
                let logis_pair = |z: f64| -> (f64, f64, f64, f64) {
                    if z >= 0.0 {
                        let e = (-z).exp();
                        let inv = 1.0 / (1.0 + e);
                        let lnp = -e.ln_1p();
                        (inv, e * inv, lnp, -z + lnp)
                    } else {
                        let e = z.exp();
                        let inv = 1.0 / (1.0 + e);
                        let ln1mp = -e.ln_1p();
                        (e * inv, inv, z + ln1mp, ln1mp)
                    }
                };
                if k == 0 {
                    let (f, omf, lnf, _) = logis_pair(cuts[0] - eta);
                    let h = -f * omf;
                    out.ll = lnf;
                    out.d_eta = -omf;
                    out.h_eta_eta = h;
                    out.c_hi = 0;
                    out.d_hi = omf;
                    out.h_hihi = h;
                    out.h_hi_eta = -h;
                } else if k == m {
                    let (f, omf, _, lnomf) = logis_pair(cuts[m - 1] - eta);
                    let h = -f * omf;
                    out.ll = lnomf;
                    out.d_eta = f;
                    out.h_eta_eta = h;
                    out.c_lo = m - 1;
                    out.d_lo = -f;
                    out.h_lolo = h;
                    out.h_lo_eta = -h;
                } else {
                    let z_hi = cuts[k] - eta;
                    let z_lo = cuts[k - 1] - eta;
                    let (f_hi, omf_hi, _, _) = logis_pair(z_hi);
                    let (f_lo, omf_lo, _, _) = logis_pair(z_lo);
                    let p = if z_lo > 0.0 && z_hi > 0.0 {
                        omf_lo - omf_hi
                    } else {
                        f_hi - f_lo
                    };
                    if p <= 1e-300 {
                        out.ll = f64::NEG_INFINITY;
                        return out;
                    }
                    let inv_p = 1.0 / p;
                    let pdf_hi = f_hi * omf_hi;
                    let pdf_lo = f_lo * omf_lo;
                    let pdfp_hi = pdf_hi * (omf_hi - f_hi);
                    let pdfp_lo = pdf_lo * (omf_lo - f_lo);
                    let r_hi = pdf_hi * inv_p;
                    let r_lo = pdf_lo * inv_p;
                    let h_hihi = pdfp_hi * inv_p - r_hi * r_hi;
                    let h_lolo = -pdfp_lo * inv_p - r_lo * r_lo;
                    let h_hilo = r_hi * r_lo;
                    out.ll = p.ln();
                    out.d_eta = r_lo - r_hi;
                    out.h_eta_eta = h_hihi + 2.0 * h_hilo + h_lolo;
                    out.c_hi = k;
                    out.d_hi = r_hi;
                    out.h_hihi = h_hihi;
                    out.h_hi_eta = -(h_hihi + h_hilo);
                    out.c_lo = k - 1;
                    out.d_lo = -r_lo;
                    out.h_lolo = h_lolo;
                    out.h_lo_eta = -(h_lolo + h_hilo);
                    out.h_hilo = h_hilo;
                }
            }
            MeFamily::OProbit => {
                let k = self.y_cat[i];
                let m = cuts.len();
                if k == 0 {
                    let z = cuts[0] - eta;
                    let (ll, lam, dlam) = ln_norm_cdf_inv_mills_and_deriv(z);
                    out.ll = ll;
                    out.d_eta = -lam;
                    out.h_eta_eta = dlam;
                    out.c_hi = 0;
                    out.d_hi = lam;
                    out.h_hihi = dlam;
                    out.h_hi_eta = -dlam;
                } else if k == m {
                    let z = cuts[m - 1] - eta;
                    let (ll, lam, dlam) = ln_norm_cdf_inv_mills_and_deriv(-z);
                    out.ll = ll;
                    out.d_eta = lam;
                    out.h_eta_eta = dlam;
                    out.c_lo = m - 1;
                    out.d_lo = -lam;
                    out.h_lolo = dlam;
                    out.h_lo_eta = -dlam;
                } else {
                    let z_hi = cuts[k] - eta;
                    let z_lo = cuts[k - 1] - eta;
                    let (phi_hi, phi_lo, p) = if z_lo > 4.0 {
                        let (ph, th) = norm_pdf_and_upper_tail(z_hi);
                        let (pl, tl) = norm_pdf_and_upper_tail(z_lo);
                        (ph, pl, tl - th)
                    } else {
                        let (ph, ch) = norm_pdf_and_cdf(z_hi);
                        let (pl, cl) = norm_pdf_and_cdf(z_lo);
                        (ph, pl, ch - cl)
                    };
                    if p <= 1e-300 {
                        out.ll = f64::NEG_INFINITY;
                        return out;
                    }
                    let inv_p = 1.0 / p;
                    let pdfp_hi = -z_hi * phi_hi;
                    let pdfp_lo = -z_lo * phi_lo;
                    let r_hi = phi_hi * inv_p;
                    let r_lo = phi_lo * inv_p;
                    let h_hihi = pdfp_hi * inv_p - r_hi * r_hi;
                    let h_lolo = -pdfp_lo * inv_p - r_lo * r_lo;
                    let h_hilo = r_hi * r_lo;
                    out.ll = p.ln();
                    out.d_eta = r_lo - r_hi;
                    out.h_eta_eta = h_hihi + 2.0 * h_hilo + h_lolo;
                    out.c_hi = k;
                    out.d_hi = r_hi;
                    out.h_hihi = h_hihi;
                    out.h_hi_eta = -(h_hihi + h_hilo);
                    out.c_lo = k - 1;
                    out.d_lo = -r_lo;
                    out.h_lolo = h_lolo;
                    out.h_lo_eta = -(h_lolo + h_hilo);
                    out.h_hilo = h_hilo;
                }
            }
            MeFamily::Tobit => {
                let inv_s = (-lnsig_e).exp();
                let inv_s2 = inv_s * inv_s;
                match self.censor[i] {
                    TobitCensor::Uncensored => {
                        let u = (self.y[i] - eta) * inv_s;
                        out.ll = -LN_SQRT_2PI - lnsig_e - 0.5 * u * u;
                        out.d_eta = u * inv_s;
                        out.h_eta_eta = -inv_s2;
                        out.d_ls = -1.0 + u * u;
                        out.h_eta_ls = -2.0 * u * inv_s;
                        out.h_lsls = -2.0 * u * u;
                    }
                    TobitCensor::Left(ll_v) => {
                        let z = (ll_v - eta) * inv_s;
                        let (ll, lam, lam_p) = ln_norm_cdf_inv_mills_and_deriv(z);
                        let t = lam + z * lam_p;
                        out.ll = ll;
                        out.d_eta = -lam * inv_s;
                        out.h_eta_eta = lam_p * inv_s2;
                        out.d_ls = -lam * z;
                        out.h_eta_ls = t * inv_s;
                        out.h_lsls = z * t;
                    }
                    TobitCensor::Right(ul_v) => {
                        let z = (eta - ul_v) * inv_s;
                        let (ll, lam, lam_p) = ln_norm_cdf_inv_mills_and_deriv(z);
                        let t = lam + z * lam_p;
                        out.ll = ll;
                        out.d_eta = lam * inv_s;
                        out.h_eta_eta = lam_p * inv_s2;
                        out.d_ls = -lam * z;
                        out.h_eta_ls = -t * inv_s;
                        out.h_lsls = z * t;
                    }
                }
            }
        }
        out
    }

    /// Observation log-likelihood plus exact first derivatives wrt `eta`, `cuts`, and `lnsig_e`.
    fn obs_all_derivs(
        &self,
        i: usize,
        eta: f64,
        cuts: &[f64],
        lnsig_e: f64,
        weight: f64,
        d_cuts: &mut [f64],
    ) -> (f64, f64, f64) {
        let od = self.obs_full_derivs2(i, eta, cuts, lnsig_e, false);
        if !od.ll.is_finite() {
            return (f64::NEG_INFINITY, 0.0, 0.0);
        }
        if od.c_hi != usize::MAX {
            d_cuts[od.c_hi] += weight * od.d_hi;
        }
        if od.c_lo != usize::MAX {
            d_cuts[od.c_lo] += weight * od.d_lo;
        }
        (od.ll, od.d_eta, od.d_ls)
    }

    fn is_1d_mvagh(&self) -> bool {
        matches!(
            self.intmethod,
            MeIntMethod::Mvaghermite | MeIntMethod::Ghermite
        ) && self.level_designs.len() == 1
            && self.level_designs[0].q == 1
    }

    fn is_1d_mcagh(&self) -> bool {
        self.intmethod == MeIntMethod::Mcaghermite
            && self.level_designs.len() == 1
            && self.level_designs[0].q == 1
    }

    /// The nodes of a cluster with one effect, and the joint log-density at each.
    fn lls_1d(
        &self,
        cl: &TopCluster,
        [xb, slope]: [&[f64]; 2],
        (mean, sd): (f64, f64),
        others: (&[f64], f64),
    ) -> (Vec<f64>, Vec<f64>) {
        let v: Vec<f64> = self.gh_z.iter().map(|z| mean + sd * z).collect();
        let mut sums: Vec<f64> = v.iter().map(|v| -0.5 * v * v).collect();
        let line = |&v: &f64| xb.iter().zip(slope).map(move |(xb, s)| xb + s * v);
        let etas: Vec<f64> = v.iter().flat_map(line).collect();
        self.add_lls(&cl.obs, &etas, others, &mut sums);
        (v, sums)
    }

    /// Direct 1D frozen-grid marginal log-likelihood for a single cluster (avoids `TreeNode`
    /// construction during `mcaghermite` line-search backtracking).
    fn eval_cluster_1d_ll_frozen(&self, c_idx: usize, b: &[f64], adapt: (f64, f64)) -> Option<f64> {
        let px = self.px;
        let nc = self.n_cuts();
        let cuts = &b[px..px + nc];
        for k in 1..nc {
            if cuts[k] <= cuts[k - 1] {
                return None;
            }
        }
        let theta0 = b[px + nc];
        if !theta0.is_finite() || theta0.abs() > 25.0 {
            return None;
        }
        let l0 = theta0.clamp(-20.0, 20.0).exp();
        let lnsig_e = if self.has_lnsig_e() {
            let v = b[px + nc + 1];
            if !v.is_finite() || v.abs() > 25.0 {
                return None;
            }
            v
        } else {
            0.0
        };
        let (_, sd_a) = adapt;
        let cl = &self.hierarchy.top_clusters[c_idx];
        let ld = &self.level_designs[0];
        let ni = cl.obs.len();
        let mut xb_c = Vec::with_capacity(ni);
        let mut b_col = Vec::with_capacity(ni);
        for &obs_i in &cl.obs {
            let xrow = &self.x_mat[obs_i * px..(obs_i + 1) * px];
            let mut xb = self.off[obs_i];
            for j in 0..px {
                xb += xrow[j] * b[j];
            }
            xb_c.push(xb);
            b_col.push(ld.z_mat[obs_i] * l0);
        }
        let kq = self.n_quad;
        let mut log_terms = Vec::with_capacity(kq);
        let mut max_lt = f64::NEG_INFINITY;
        let (_, g_nodes) = self.lls_1d(cl, [&xb_c, &b_col], adapt, (cuts, lnsig_e));
        for (m, g_m) in g_nodes.into_iter().enumerate() {
            let zm = self.gh_z[m];
            let lt = self.gh_lnw[m] + g_m + 0.5 * zm * zm;
            if lt > max_lt {
                max_lt = lt;
            }
            log_terms.push(lt);
        }
        if !max_lt.is_finite() {
            return None;
        }
        let sum_e: f64 = log_terms.iter().map(|&lt| (lt - max_lt).exp()).sum();
        if !(sum_e > 0.0 && sum_e.is_finite()) {
            return None;
        }
        let ll = sd_a.ln() + max_lt + sum_e.ln();
        ll.is_finite().then_some(ll)
    }

    /// Evaluate 1D single-level total log-likelihood, exact analytic frozen-grid gradient, AND
    /// exact analytic frozen-grid negative Hessian (`-H = -E_pi[H_m] - Cov_pi(g_m)` via Louis's
    /// identity) in a single pass across all clusters and all 5 `MeFamily` variants.
    fn eval_1d_ll_grad_neg_h(&self, b: &[f64]) -> Option<McaghEval> {
        let px = self.px;
        let nc = self.n_cuts();
        let has_ls = self.has_lnsig_e();
        let p = self.dim();
        let th_idx = px + nc;
        let ls_idx = px + nc + 1;
        let g0 = self.hierarchy.top_clusters.len();

        let cuts = &b[px..px + nc];
        for k in 1..nc {
            if cuts[k] <= cuts[k - 1] {
                return None;
            }
        }
        let theta0 = b[th_idx];
        if !theta0.is_finite() || theta0.abs() > 25.0 {
            return None;
        }
        let lnsig_e = if has_ls {
            let v = b[ls_idx];
            if !v.is_finite() || v.abs() > 25.0 {
                return None;
            }
            v
        } else {
            0.0
        };
        // Near the `theta0.clamp(-20.0, 20.0)` edge, preserve exact FD behavior.
        if theta0.abs() >= 19.99 {
            let mut ll = 0.0;
            let mut grad = vec![0.0; p];
            let mut adapts = Vec::with_capacity(g0);
            self.shares.for_each(
                |c| self.eval_cluster_1d_ll_and_grad(c, b, None),
                |(li, gi, ad)| {
                    ll += li;
                    for (dst, &src) in grad.iter_mut().zip(&gi) {
                        *dst += src;
                    }
                    adapts.push(ad);
                },
            )?;
            let grad_fn = |x: &[f64]| -> Vec<f64> {
                self.total_1d_grad_with_adapts(x, &adapts)
                    .unwrap_or_else(|| vec![0.0; p])
            };
            let neg_h = self.shares.neg_hessian(b, grad_fn);
            return Some((ll, grad, neg_h, adapts));
        }

        let mut ll_tot = 0.0;
        let mut grad = vec![0.0; p];
        let mut neg_h = vec![0.0; p * p];
        let mut adapts = Vec::with_capacity(g0);
        self.shares.for_each_group(
            |share| self.eval_1d_share(share, b, lnsig_e),
            |parts| {
                for part in &parts {
                    part.ll.iter().for_each(|ll| ll_tot += ll);
                    for own in part.grad.chunks_exact(p) {
                        grad.iter_mut().zip(own).for_each(|(sum, g)| *sum += g);
                    }
                    adapts.extend(&part.adapts);
                }
                self.add_1d_neg_h(&parts, &mut neg_h, adapts.len());
            },
        )?;
        for a in 0..p {
            for j in (a + 1)..p {
                neg_h[j * p + a] = neg_h[a * p + j];
            }
        }
        Some((ll_tot, grad, neg_h, adapts))
    }

    /// The parts of the clusters `share`.
    fn eval_1d_share(&self, share: Range<usize>, b: &[f64], lnsig_e: f64) -> Option<Me1dParts> {
        let px = self.px;
        let nc = self.n_cuts();
        let has_ls = self.has_lnsig_e();
        let p = self.dim();
        let th_idx = px + nc;
        let ls_idx = px + nc + 1;
        let cuts = &b[px..px + nc];
        let l0 = b[th_idx].exp();
        let ld = &self.level_designs[0];
        let kq = self.n_quad;
        let is_poisson = self.family == MeFamily::Poisson;
        let mut parts = Me1dParts::default();

        // Reusable cluster scratch buffers (zero per-cluster/per-node heap churn).
        let mut xb_c = Vec::new();
        let mut b_col = Vec::new();
        let mut log_terms = vec![0.0; kq];
        let mut exps = vec![0.0; kq];
        let mut v_nodes = vec![0.0; kq];
        let mut score = Vec::new();
        let mut obs_d: Vec<ObsFullDerivs2> = Vec::new();
        let mut etas = Vec::new();
        let mut g_cl = vec![0.0; p];

        for c_idx in share {
            let adapt = if self.intmethod == MeIntMethod::Ghermite {
                (0.0, 1.0)
            } else {
                self.eval_cluster_inner(c_idx, b, None)?.2?
            };
            let (mu_a, sd_a) = adapt;
            let cl = &self.hierarchy.top_clusters[c_idx];
            let ni = cl.obs.len();

            xb_c.clear();
            b_col.clear();
            let mut poisson_const = 0.0;
            for &obs_i in &cl.obs {
                let xrow = &self.x_mat[obs_i * px..(obs_i + 1) * px];
                let mut xb = self.off[obs_i];
                for j in 0..px {
                    xb += xrow[j] * b[j];
                }
                xb_c.push(xb);
                b_col.push(ld.z_mat[obs_i] * l0);
                if is_poisson {
                    poisson_const += self.w[obs_i] * self.ln_factorials[obs_i];
                }
            }

            obs_d.resize(kq * ni, ObsFullDerivs2::ZERO);
            score.resize(kq * ni, 0.0);
            let start = parts.dev.len();
            parts.dev.resize(start + kq * p, 0.0);
            let g_nodes = &mut parts.dev[start..];
            for (v, z) in v_nodes.iter_mut().zip(&self.gh_z) {
                *v = mu_a + sd_a * z;
            }
            let has_rows = self.has_eta_rows();
            if has_rows {
                etas.clear();
                for vm in &v_nodes {
                    etas.extend(xb_c.iter().zip(&b_col).map(|(xb, b)| xb + b * vm));
                }
                let others = (cuts, lnsig_e);
                self.each_eta(&cl.obs, &etas, others, true, |j, [ll, d, h]| {
                    let od = &mut obs_d[j];
                    (od.ll, od.d_eta, od.h_eta_eta) = (ll, d, h);
                });
            }
            let mut max_lt = f64::NEG_INFINITY;
            for m in 0..kq {
                let zm = self.gh_z[m];
                let vm = v_nodes[m];
                let g_m_vec = &mut g_nodes[m * p..(m + 1) * p];
                let d_slice = &mut obs_d[m * ni..(m + 1) * ni];
                let score = &mut score[m * ni..(m + 1) * ni];
                let mut g_m = -0.5 * vm * vm;
                let mut ok = true;
                for (k, &obs_i) in cl.obs.iter().enumerate() {
                    let od = if has_rows {
                        d_slice[k]
                    } else {
                        let eta = xb_c[k] + b_col[k] * vm;
                        self.obs_full_derivs2(obs_i, eta, cuts, lnsig_e, true)
                    };
                    if !od.ll.is_finite() {
                        ok = false;
                        break;
                    }
                    d_slice[k] = od;
                    let wi = self.w[obs_i];
                    g_m += wi * od.ll;
                    let ge = wi * od.d_eta;
                    score[k] = ge;
                    if od.c_hi != usize::MAX {
                        g_m_vec[px + od.c_hi] += wi * od.d_hi;
                    }
                    if od.c_lo != usize::MAX {
                        g_m_vec[px + od.c_lo] += wi * od.d_lo;
                    }
                    g_m_vec[th_idx] += ge * b_col[k] * vm;
                    if has_ls {
                        g_m_vec[ls_idx] += wi * od.d_ls;
                    }
                }
                let lt = if ok {
                    self.gh_lnw[m] + g_m + 0.5 * zm * zm
                } else {
                    f64::NEG_INFINITY
                };
                if lt > max_lt {
                    max_lt = lt;
                }
                log_terms[m] = lt;
            }
            if !max_lt.is_finite() {
                return None;
            }
            let mut sum_e = 0.0;
            for m in 0..kq {
                let em = (log_terms[m] - max_lt).exp();
                exps[m] = em;
                sum_e += em;
            }
            if !(sum_e > 0.0 && sum_e.is_finite()) {
                return None;
            }
            let ll_c = sd_a.ln() + max_lt + sum_e.ln() - poisson_const;
            if !ll_c.is_finite() {
                return None;
            }
            parts.ll.push(ll_c);
            parts.adapts.push(adapt);
            add_rows_by_node(g_nodes, p, &score, (&self.x_mat, px), &cl.obs);

            let inv_sum = 1.0 / sum_e;
            g_cl.fill(0.0);
            let row_start = parts.h_row.len();
            parts.h_row.resize(row_start + ni, [0.0; 5]);
            let w_h = &mut parts.h_row[row_start..];
            let mut h_tt_acc = 0.0;
            let mut h_tl_acc = 0.0;
            let mut h_ll_acc = 0.0;

            for m in 0..kq {
                let pi_m = exps[m] * inv_sum;
                parts.node.push(-pi_m);
                if pi_m == 0.0 {
                    continue;
                }
                let vm = v_nodes[m];
                let g_m_vec = &g_nodes[m * p..(m + 1) * p];
                for j in 0..p {
                    g_cl[j] += pi_m * g_m_vec[j];
                }
                let d_slice = &obs_d[m * ni..(m + 1) * ni];
                for (k, &obs_i) in cl.obs.iter().enumerate() {
                    let od = &d_slice[k];
                    let [w_h_ee, w_h_et, w_h_ec_hi, w_h_ec_lo, w_h_el] = &mut w_h[k];
                    let pw = pi_m * self.w[obs_i];
                    let bv = b_col[k] * vm;
                    *w_h_ee += pw * od.h_eta_eta;
                    *w_h_et += pw * od.h_eta_eta * bv;
                    h_tt_acc += pw * (od.h_eta_eta * bv * bv + od.d_eta * bv);
                    if nc > 0 {
                        let mut take = |a: usize, c: usize, h: f64| {
                            parts.h_cuts.push((a * p + c, h));
                        };
                        if od.c_hi != usize::MAX {
                            let ci = px + od.c_hi;
                            *w_h_ec_hi += pw * od.h_hi_eta;
                            take(ci, ci, pw * od.h_hihi);
                            take(ci, th_idx, pw * od.h_hi_eta * bv);
                        }
                        if od.c_lo != usize::MAX {
                            let ci = px + od.c_lo;
                            *w_h_ec_lo += pw * od.h_lo_eta;
                            take(ci, ci, pw * od.h_lolo);
                            take(ci, th_idx, pw * od.h_lo_eta * bv);
                        }
                        if od.c_hi != usize::MAX && od.c_lo != usize::MAX {
                            // `c_lo == c_hi - 1 < c_hi`, so `(px + c_lo, px + c_hi)` is upper triangle.
                            take(px + od.c_lo, px + od.c_hi, pw * od.h_hilo);
                        }
                    }
                    if has_ls {
                        *w_h_el += pw * od.h_eta_ls;
                        h_tl_acc += pw * od.h_eta_ls * bv;
                        h_ll_acc += pw * od.h_lsls;
                    }
                }
            }
            parts.cuts_end.push(parts.h_cuts.len());
            parts.h_sd.push([h_tt_acc, h_tl_acc, h_ll_acc]);
            parts.grad.extend(&g_cl);
            for g_m_vec in g_nodes.chunks_exact_mut(p) {
                g_m_vec
                    .iter_mut()
                    .zip(&g_cl)
                    .for_each(|(g, mean)| *g -= mean);
            }
        }
        Some(parts)
    }

    /// Adds the clusters up to `end` to the upper triangle of the negative Hessian: for each its
    /// complete-data part `-E_pi[H_m]`, then the missing information `-Cov_pi(g_m)`.
    fn add_1d_neg_h(&self, parts: &[Me1dParts], neg_h: &mut [f64], end: usize) {
        let (px, nc, p, kq) = (self.px, self.n_cuts(), self.dim(), self.n_quad);
        let has_ls = self.has_lnsig_e();
        let (th_idx, ls_idx) = (px + nc, px + nc + 1);
        let start = end - parts.iter().map(|part| part.ll.len()).sum::<usize>();
        let mut clusters = &self.hierarchy.top_clusters[start..end];
        let mut terms = Outers::new(self.shares.threads(), px, p, Cells::Upper);
        for part in parts {
            let own;
            (own, clusters) = clusters.split_at(part.ll.len());
            let (mut cuts_from, mut rows_from) = (0, 0);
            for (c, cl) in own.iter().enumerate() {
                let cuts_end = part.cuts_end[c];
                for &(cell, h) in &part.h_cuts[cuts_from..cuts_end] {
                    neg_h[cell] -= h;
                }
                cuts_from = cuts_end;

                // The `beta` cross-blocks (1 pass per obs).
                for (&obs_i, w_h) in cl.obs.iter().zip(&part.h_row[rows_from..]) {
                    let xrow = &self.x_mat[obs_i * px..(obs_i + 1) * px];
                    let [nh_ee, nh_et, nh_ech, nh_ecl, nh_el] = w_h.map(|h| -h);
                    terms.push(neg_h, nh_ee, xrow);
                    let (c_hi_idx, c_lo_idx) = if nc > 0 {
                        let yk = self.y_cat[obs_i];
                        let ch = if yk < nc { px + yk } else { usize::MAX };
                        let cl_i = if yk > 0 { px + yk - 1 } else { usize::MAX };
                        (ch, cl_i)
                    } else {
                        (usize::MAX, usize::MAX)
                    };
                    for (row, &xa) in neg_h.chunks_exact_mut(p).zip(xrow) {
                        if xa == 0.0 {
                            continue;
                        }
                        if c_hi_idx != usize::MAX {
                            row[c_hi_idx] += nh_ech * xa;
                        }
                        if c_lo_idx != usize::MAX {
                            row[c_lo_idx] += nh_ecl * xa;
                        }
                        row[th_idx] += nh_et * xa;
                        if has_ls {
                            row[ls_idx] += nh_el * xa;
                        }
                    }
                }
                rows_from += cl.obs.len();
                let [h_tt, h_tl, h_ll] = part.h_sd[c];
                neg_h[th_idx * p + th_idx] -= h_tt;
                if has_ls {
                    neg_h[th_idx * p + ls_idx] -= h_tl;
                    neg_h[ls_idx * p + ls_idx] -= h_ll;
                }

                let nodes = part.dev[c * kq * p..].chunks_exact(p);
                for (&neg_pi, dev) in part.node[c * kq..][..kq].iter().zip(nodes) {
                    if neg_pi == 0.0 {
                        continue;
                    }
                    terms.push(neg_h, neg_pi, dev);
                    for (a, (row, &da)) in neg_h.chunks_exact_mut(p).zip(dev).enumerate() {
                        if da == 0.0 {
                            continue;
                        }
                        let fda = neg_pi * da;
                        for j in a.max(px)..p {
                            row[j] += fda * dev[j];
                        }
                    }
                }
            }
        }
        terms.finish(neg_h);
    }

    /// Outer fixed-point adaptive-GH Newton for 1D `mcaghermite` (matches Stata 19.5's
    /// mode-curvature adaptive GH stationary condition where `(mu_a, sd_a)` are held fixed
    /// within each Newton iteration and re-centered at the start of the next iteration).
    fn maximize_1d_mcagh(
        &self,
        b0: Vec<f64>,
        max_iter: usize,
        cancel: &crate::session::CancelToken,
    ) -> Result<MlFit, SessionError> {
        let p = self.dim();
        let mut b = b0;
        let eval_at = |bv: &[f64]| -> Option<McaghEval> { self.eval_1d_ll_grad_neg_h(bv) };

        let mut converged = false;
        let mut iters = 0usize;
        let (mut ll, mut grad, mut neg_h, mut adapts) = eval_at(&b)
            .ok_or_else(|| SessionError::runtime(430, "meglm: invalid starting values"))?;

        for it in 0..max_iter {
            if cancel.is_cancelled() {
                return Err(SessionError::runtime(1, "break"));
            }
            let gnorm: f64 = grad.iter().map(|x| x.abs()).fold(0.0, f64::max);
            if gnorm < 1e-8 {
                converged = true;
                break;
            }
            iters = it + 1;
            // Regularize negative Hessian if needed so direction is strictly ascent on frozen ll
            let mut h_reg = neg_h.clone();
            let mut step = vec![0.0; p];
            let mut got_step = false;
            for damp in [
                0.0_f64, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0,
            ] {
                if damp > 0.0 {
                    h_reg = neg_h.clone();
                    for j in 0..p {
                        h_reg[j * p + j] += damp;
                    }
                }
                if let Some(inv) = invert_sym(&h_reg, p) {
                    let s = mat_vec(&inv, &grad, p);
                    let dir: f64 = grad.iter().zip(&s).map(|(a, b)| a * b).sum();
                    if dir > 0.0 && dir.is_finite() && s.iter().all(|v| v.is_finite()) {
                        step = s;
                        got_step = true;
                        break;
                    }
                }
            }
            if !got_step {
                step = grad.clone();
            }
            let step_norm: f64 = step.iter().map(|x| x.abs()).fold(0.0, f64::max);
            if step_norm > 5.0 {
                let sc = 5.0 / step_norm;
                for x in &mut step {
                    *x *= sc;
                }
            }
            // Backtrack using frozen-adapt log-likelihood
            let mut alpha = 1.0;
            let mut moved = false;
            for _ in 0..20 {
                let cand: Vec<f64> = b
                    .iter()
                    .zip(&step)
                    .map(|(&bi, &si)| bi + alpha * si)
                    .collect();
                let mut ll_f = 0.0;
                let all = self.shares.for_each(
                    |c| self.eval_cluster_1d_ll_frozen(c, &cand, adapts[c]),
                    |lc| ll_f += lc,
                );
                if all.is_some() && ll_f.is_finite() && ll_f >= ll - 1e-10 {
                    b = cand;
                    moved = true;
                    break;
                }
                alpha *= 0.5;
            }
            let re_idx = self.px + self.n_cuts();
            if !moved {
                let g_nonre = grad
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != re_idx)
                    .map(|(_, g)| g.abs())
                    .fold(0.0_f64, f64::max);
                if gnorm < 1e-6
                    || (re_idx < p && b[re_idx] <= -8.0 && g_nonre < 1e-5 && grad[re_idx] <= 1e-5)
                {
                    converged = true;
                }
                break;
            }
            let prev_ll = ll;
            let Some((nll, ngrad, nnh, nad)) = eval_at(&b) else {
                break;
            };
            ll = nll;
            grad = ngrad;
            neg_h = nnh;
            adapts = nad;
            let new_gnorm: f64 = grad.iter().map(|x| x.abs()).fold(0.0, f64::max);
            let g_nonre = grad
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != re_idx)
                .map(|(_, g)| g.abs())
                .fold(0.0_f64, f64::max);
            let rel_ll = (ll - prev_ll).abs() / (prev_ll.abs() + 1.0);
            let at_zero_re = re_idx < p
                && b[re_idx] <= -10.0
                && rel_ll < 1e-8
                && g_nonre < 1e-5
                && grad[re_idx] <= 1e-5;
            // On separated asymptotes (e.g. ordered models with a separated factor level or dummy),
            // Newton step norm stays ~1 while log-likelihood and gradient have fully converged.
            // Stop cleanly once gradient, relative LL change, and Newton decrement satisfy Stata's
            // convergence tolerances so parameters do not march out to Hessian underflow, unless
            // the RE log-SD is still actively descending into the zero-variance boundary (`<= -10`).
            let re_descending = re_idx < p
                && b[re_idx] <= -6.0
                && b[re_idx] > -10.0
                && grad[re_idx] < 0.0
                && alpha * step[re_idx] < -0.05;
            let at_flat_opt = !re_descending
                && new_gnorm < 1e-6
                && rel_ll < 1e-11
                && invert_sym(&neg_h, p).is_some_and(|inv| {
                    let v = mat_vec(&inv, &grad, p);
                    let q: f64 = grad.iter().zip(&v).map(|(a, c)| a * c).sum();
                    q.is_finite() && q.abs() < 1e-5
                });
            if (new_gnorm < 1e-7 && alpha * step_norm < 1e-7) || at_zero_re || at_flat_opt {
                converged = true;
                break;
            }
        }
        Ok(MlFit {
            b,
            derivs: MlDerivs { ll, grad, neg_h },
            converged,
            iterations: iters,
        })
    }

    /// Evaluate 1D single-level cluster log-likelihood AND exact analytic gradient in one pass
    /// (at frozen `(mu_a, sd_a)` if given, otherwise adapting `(mu_a, sd_a)` first).
    fn eval_cluster_1d_ll_and_grad(
        &self,
        c_idx: usize,
        b: &[f64],
        fixed_adapt: Option<(f64, f64)>,
    ) -> Option<(f64, Vec<f64>, (f64, f64))> {
        let px = self.px;
        let nc = self.n_cuts();
        let p = self.dim();
        let cuts = &b[px..px + nc];
        for k in 1..nc {
            if cuts[k] <= cuts[k - 1] {
                return None;
            }
        }
        let theta0 = b[px + nc];
        if !theta0.is_finite() || theta0.abs() > 25.0 {
            return None;
        }
        let l0 = theta0.clamp(-20.0, 20.0).exp();
        let lnsig_e = if self.has_lnsig_e() {
            let v = b[px + nc + 1];
            if !v.is_finite() || v.abs() > 25.0 {
                return None;
            }
            v
        } else {
            0.0
        };

        let adapt = if self.intmethod == MeIntMethod::Ghermite {
            (0.0, 1.0)
        } else {
            match fixed_adapt {
                Some(ad) => ad,
                None => self.eval_cluster_inner(c_idx, b, None)?.2?,
            }
        };
        let (_, sd_a) = adapt;
        let cl = &self.hierarchy.top_clusters[c_idx];
        let ld = &self.level_designs[0];
        let ni = cl.obs.len();
        let mut xb_c = Vec::with_capacity(ni);
        let mut b_col = Vec::with_capacity(ni);
        for &obs_i in &cl.obs {
            let xb: f64 = self.off[obs_i]
                + self.x_mat[obs_i * px..(obs_i + 1) * px]
                    .iter()
                    .zip(b[..px].iter())
                    .map(|(&x, &bj)| x * bj)
                    .sum::<f64>();
            xb_c.push(xb);
            b_col.push(ld.z_mat[obs_i] * l0);
        }

        let kq = self.n_quad;
        let mut log_terms = Vec::with_capacity(kq);
        let mut max_lt = f64::NEG_INFINITY;
        let (v_nodes, g_nodes) = self.lls_1d(cl, [&xb_c, &b_col], adapt, (cuts, lnsig_e));
        for (m, g_m) in g_nodes.into_iter().enumerate() {
            let zm = self.gh_z[m];
            let lt = self.gh_lnw[m] + g_m + 0.5 * zm * zm;
            if lt > max_lt {
                max_lt = lt;
            }
            log_terms.push(lt);
        }
        if !max_lt.is_finite() {
            return None;
        }
        let exps: Vec<f64> = log_terms.iter().map(|&lt| (lt - max_lt).exp()).collect();
        let sum_e: f64 = exps.iter().sum();
        if !(sum_e > 0.0 && sum_e.is_finite()) {
            return None;
        }
        let ll_marg = sd_a.ln() + max_lt + sum_e.ln();
        if !ll_marg.is_finite() {
            return None;
        }

        let mut grad = vec![0.0; p];
        let mut d_eta_obs = vec![0.0; ni];
        let mut d_theta = 0.0;
        let mut d_lnsig = 0.0;
        let mut d_cuts = vec![0.0; nc];
        for m in 0..kq {
            let pi_m = exps[m] / sum_e;
            if pi_m == 0.0 {
                continue;
            }
            let vm = v_nodes[m];
            for (k, &obs_i) in cl.obs.iter().enumerate() {
                let eta = xb_c[k] + b_col[k] * vm;
                let pw = pi_m * self.w[obs_i];
                let (_, d_eta, d_ls) =
                    self.obs_all_derivs(obs_i, eta, cuts, lnsig_e, pw, &mut d_cuts);
                let g_eta = pw * d_eta;
                d_eta_obs[k] += g_eta;
                d_theta += g_eta * b_col[k] * vm;
                d_lnsig += pw * d_ls;
            }
        }
        for (k, &obs_i) in cl.obs.iter().enumerate() {
            let g_eta = d_eta_obs[k];
            for (gj, &xij) in grad[..px]
                .iter_mut()
                .zip(&self.x_mat[obs_i * px..(obs_i + 1) * px])
            {
                *gj += g_eta * xij;
            }
        }
        grad[px..px + nc].copy_from_slice(&d_cuts);
        grad[px + nc] = d_theta;
        if self.has_lnsig_e() {
            grad[px + nc + 1] = d_lnsig;
        }
        Some((ll_marg, grad, adapt))
    }

    fn total_1d_grad_with_adapts(&self, b: &[f64], adapts: &[(f64, f64)]) -> Option<Vec<f64>> {
        let sum = self.shares.sum(self.dim(), |c| {
            let own = self.eval_cluster_1d_ll_and_grad(c, b, Some(adapts[c]))?;
            Some((own.0, own.1))
        })?;
        Some(sum.1)
    }

    /// Transform standardized `v` (`q_c`) into `u = L v` across all active levels without assuming
    /// level 0 is non-empty.
    fn transform_v_to_u(
        &self,
        cl: &TopCluster,
        lvl_offsets: &[usize],
        l_mats: &[Vec<f64>],
        v: &[f64],
    ) -> Vec<f64> {
        let q_c = v.len();
        let mut u = vec![0.0; q_c];
        for (l, ld) in self.level_designs.iter().enumerate() {
            let ql = ld.q;
            if ql == 0 {
                continue;
            }
            let ll = &l_mats[l];
            for lid in 0..cl.local_counts[l] {
                let off_c = lvl_offsets[l] + lid * ql;
                for r in 0..ql {
                    let mut acc = 0.0;
                    for c in 0..=r {
                        acc += ll[r * ql + c] * v[off_c + c];
                    }
                    u[off_c + r] = acc;
                }
            }
        }
        u
    }

    /// Recursively evaluate one node `u` of a cluster's active random-effects tree under
    /// `Ghermite` (`adapt == None`) or adaptive `Mcaghermite`/`Mvaghermite` (`adapt == Some`).
    #[allow(clippy::too_many_arguments)]
    fn eval_subtree(
        &self,
        u: usize,
        nodes: &[TreeNode],
        cl: &TopCluster,
        b_mat: &[f64],
        q_c: usize,
        cuts: &[f64],
        lnsig_e: f64,
        z_anc: &mut Vec<Vec<f64>>,
        eta_buf: &mut [f64],
        adapt: Option<&TreeAdapt>,
        want_moments: bool,
    ) -> Option<SubtreeEval> {
        let node = &nodes[u];
        let qu = node.q;
        let kq = self.n_quad;
        let n_pts = kq.checked_pow(qu as u32)?;
        let depth_u = node.depth;
        let col_off = node.col_off;

        let mut log_terms = Vec::with_capacity(n_pts);
        let mut v_points: Vec<Vec<f64>> = if want_moments {
            Vec::with_capacity(n_pts)
        } else {
            Vec::new()
        };
        let mut child_evals_per_pt: Vec<Vec<(usize, SubtreeEval)>> = if want_moments {
            Vec::with_capacity(n_pts)
        } else {
            Vec::new()
        };
        let mut max_lt = f64::NEG_INFINITY;
        // Without children the observations of several points are computed together.
        let leaf = node.children.is_empty();
        let obs: Vec<usize> = match leaf {
            true => node.obs_local.iter().map(|&k| cl.obs[k]).collect(),
            false => Vec::new(),
        };
        let (mut etas, mut lls) = (Vec::new(), Vec::new());

        let mut z_u = vec![0.0; qu];
        let mut v_u = vec![0.0; qu];
        let mut delta_eta = vec![0.0; node.obs_local.len()];

        for m in 0..n_pts {
            let mut rem = m;
            let mut sum_lnw = 0.0;
            let mut sum_z2 = 0.0;
            for zu_slot in z_u.iter_mut().take(qu) {
                let idx = rem % kq;
                rem /= kq;
                let zd = self.gh_z[idx];
                *zu_slot = zd;
                sum_lnw += self.gh_lnw[idx];
                sum_z2 += zd * zd;
            }
            let base_lw = if let Some(ad) = adapt {
                let mu_u = &ad.mu[u];
                let c_self = &ad.c_self[u];
                let c_anc = &ad.c_anc[u];
                let mut sum_v2 = 0.0;
                for r in 0..qu {
                    let mut val = mu_u[r];
                    for (d, anc_z) in z_anc.iter().enumerate() {
                        let qa = anc_z.len();
                        let blk = &c_anc[d];
                        for c in 0..qa {
                            val += blk[r * qa + c] * anc_z[c];
                        }
                    }
                    for c in 0..=r {
                        val += c_self[r * qu + c] * z_u[c];
                    }
                    v_u[r] = val;
                    sum_v2 += val * val;
                }
                sum_lnw + 0.5 * sum_z2 - 0.5 * sum_v2
            } else {
                v_u.copy_from_slice(&z_u);
                sum_lnw
            };

            // Add `B_u[k] · v_u` to `eta_buf`
            for (loc_i, &k) in node.obs_local.iter().enumerate() {
                let mut de = 0.0;
                let row_off = k * q_c + col_off;
                for d in 0..qu {
                    de += b_mat[row_off + d] * v_u[d];
                }
                delta_eta[loc_i] = de;
                eta_buf[k] += de;
            }

            let mut sub_ll = 0.0;
            let mut ok = true;
            let mut pt_children = if want_moments && !node.children.is_empty() {
                Vec::with_capacity(node.children.len())
            } else {
                Vec::new()
            };
            if leaf {
                etas.extend(node.obs_local.iter().map(|&k| eta_buf[k]));
                lls.push(0.0);
                if etas.len() >= 8 * ROWS || m + 1 == n_pts {
                    let done = lls.len() - etas.len() / obs.len().max(1);
                    self.add_lls(&obs, &etas, (cuts, lnsig_e), &mut lls[done..]);
                    etas.clear();
                }
            } else {
                z_anc.push(z_u.clone());
                for &ch in &node.children {
                    if let Some(ch_ev) = self.eval_subtree(
                        ch,
                        nodes,
                        cl,
                        b_mat,
                        q_c,
                        cuts,
                        lnsig_e,
                        z_anc,
                        eta_buf,
                        adapt,
                        want_moments,
                    ) {
                        sub_ll += ch_ev.ll;
                        if want_moments {
                            pt_children.push((ch, ch_ev));
                        }
                    } else {
                        ok = false;
                        break;
                    }
                }
                z_anc.pop();
            }

            // Restore `eta_buf`
            for (loc_i, &k) in node.obs_local.iter().enumerate() {
                eta_buf[k] -= delta_eta[loc_i];
            }

            let lt = if ok {
                base_lw + sub_ll
            } else {
                f64::NEG_INFINITY
            };
            log_terms.push(lt);
            if want_moments {
                v_points.push(v_u.clone());
                child_evals_per_pt.push(pt_children);
            }
        }
        for (lt, ll) in log_terms.iter_mut().zip(lls) {
            *lt += ll;
        }
        for &lt in &log_terms {
            if lt > max_lt {
                max_lt = lt;
            }
        }

        if !max_lt.is_finite() {
            return None;
        }
        let mut sum_e = 0.0;
        let mut exps = Vec::with_capacity(n_pts);
        for &lt in &log_terms {
            let em = (lt - max_lt).exp();
            sum_e += em;
            exps.push(em);
        }
        if !(sum_e > 0.0 && sum_e.is_finite()) {
            return None;
        }
        let logdet_u = adapt.map_or(0.0, |ad| ad.logdet_self[u]);
        let ll = logdet_u + max_lt + sum_e.ln();
        if !ll.is_finite() {
            return None;
        }
        if !want_moments {
            return Some(SubtreeEval {
                ll,
                mean: Vec::new(),
                sec_diag: Vec::new(),
                sec_anc: Vec::new(),
            });
        }

        let sub_len = 1 + node.descendants.len();
        let mut mean: Vec<Vec<f64>> = (0..sub_len)
            .map(|rel| vec![0.0; nodes[u + rel].q])
            .collect();
        let mut sec_diag: Vec<Vec<f64>> = (0..sub_len)
            .map(|rel| {
                let q = nodes[u + rel].q;
                vec![0.0; q * q]
            })
            .collect();
        let mut sec_anc: Vec<Vec<Vec<f64>>> = (0..sub_len)
            .map(|rel| {
                let id = u + rel;
                let qid = nodes[id].q;
                nodes[id]
                    .ancestors
                    .iter()
                    .enumerate()
                    .map(|(d, &anc_id)| {
                        if d >= depth_u {
                            vec![0.0; qid * nodes[anc_id].q]
                        } else {
                            Vec::new()
                        }
                    })
                    .collect()
            })
            .collect();

        for m in 0..n_pts {
            let wm = exps[m] / sum_e;
            if wm == 0.0 {
                continue;
            }
            let vm = &v_points[m];
            for r in 0..qu {
                mean[0][r] += wm * vm[r];
                for c in 0..qu {
                    sec_diag[0][r * qu + c] += wm * vm[r] * vm[c];
                }
            }
            for (ch, ch_ev) in &child_evals_per_pt[m] {
                let ch_len = ch_ev.mean.len();
                for local_idx in 0..ch_len {
                    let id = ch + local_idx;
                    let my_idx = id - u;
                    let qid = nodes[id].q;
                    let ch_m = &ch_ev.mean[local_idx];
                    let ch_s = &ch_ev.sec_diag[local_idx];
                    for r in 0..qid {
                        mean[my_idx][r] += wm * ch_m[r];
                    }
                    for k in 0..(qid * qid) {
                        sec_diag[my_idx][k] += wm * ch_s[k];
                    }
                    // Cross second moment `E[v_id v_u']`
                    let dst_cross = &mut sec_anc[my_idx][depth_u];
                    for r in 0..qid {
                        for c in 0..qu {
                            dst_cross[r * qu + c] += wm * ch_m[r] * vm[c];
                        }
                    }
                    // Propagate deeper cross moments `E[v_id v_{anc_d}']` for `d > depth_u`
                    for (dst_blk, src_blk) in sec_anc[my_idx][..nodes[id].depth]
                        .iter_mut()
                        .zip(ch_ev.sec_anc[local_idx].iter())
                        .skip(depth_u + 1)
                    {
                        for (dst, &src) in dst_blk.iter_mut().zip(src_blk.iter()) {
                            *dst += wm * src;
                        }
                    }
                }
            }
        }

        Some(SubtreeEval {
            ll,
            mean,
            sec_diag,
            sec_anc,
        })
    }

    /// General cluster evaluator using exact precomputed Cholesky factors `l_mats` (`eval_cluster`
    /// and out-of-sample / prediction-sample EB calculations both funnel through this).
    ///
    /// Returns `(ll_marg, u_mean_or_mode, u_se_opt, used_tree_adapt_opt)`.
    #[allow(clippy::too_many_arguments)]
    fn eval_cluster_with_choleskys(
        &self,
        c_idx: usize,
        beta: &[f64],
        cuts: &[f64],
        l_mats: &[Vec<f64>],
        lnsig_e: f64,
        fixed_tree_adapt: Option<&TreeAdapt>,
        want_eb: bool,
        force_modes: bool,
    ) -> Option<ClusterCholeskyEval> {
        if self.hierarchy.crossed {
            let mode = self.crossed_laplace(c_idx, beta, cuts, l_mats, lnsig_e)?;
            let (mut u_est, mut u_se) = (Vec::new(), Vec::new());
            if want_eb {
                let (effects, inv) = (&mode.effects, mode.effects.inverse());
                for (l, l_mat) in l_mats.iter().enumerate().filter(|(_, m)| !m.is_empty()) {
                    let cov = |a: usize, c: usize| inv[effects.pos(a, c)];
                    let cells = CellEffects::new(effects, l, l_mat, &mode.at.v, cov);
                    u_est.extend(cells.est);
                    u_se.extend(cells.se);
                }
            }
            return Some((mode.ll, u_est, u_se, None));
        }
        let px = self.px;
        let cl = &self.hierarchy.top_clusters[c_idx];
        let ni = cl.obs.len();
        let mut lvl_offsets = Vec::with_capacity(self.level_designs.len());
        let mut q_c = 0usize;
        let mut active_levels = Vec::new();
        for (l, ld) in self.level_designs.iter().enumerate() {
            lvl_offsets.push(q_c);
            q_c += cl.local_counts[l] * ld.q;
            if ld.q > 0 {
                active_levels.push(l);
            }
        }

        let mut xb_c = Vec::with_capacity(ni);
        let mut b_mat = vec![0.0; ni * q_c];
        for (k, &obs_i) in cl.obs.iter().enumerate() {
            let xb: f64 = self.off[obs_i]
                + self.x_mat[obs_i * px..(obs_i + 1) * px]
                    .iter()
                    .zip(beta.iter())
                    .map(|(&x, &bj)| x * bj)
                    .sum::<f64>();
            xb_c.push(xb);
            for (l, ld) in self.level_designs.iter().enumerate() {
                let ql = ld.q;
                if ql == 0 {
                    continue;
                }
                let lid = cl.local_ids[l][k];
                let col_off = lvl_offsets[l] + lid * ql;
                let zrow = &ld.z_mat[obs_i * ql..(obs_i + 1) * ql];
                let ll = &l_mats[l];
                for c in 0..ql {
                    let mut acc = 0.0;
                    for r in c..ql {
                        acc += zrow[r] * ll[r * ql + c];
                    }
                    b_mat[k * q_c + col_off + c] = acc;
                }
            }
        }

        // Degenerate zero-RE cluster (all RE variables screened out as collinear)
        if q_c == 0 || active_levels.is_empty() {
            let mut ll_sum = 0.0;
            for (k, &obs_i) in cl.obs.iter().enumerate() {
                let (li, _, _) = self.obs_eta_derivs(obs_i, xb_c[k], cuts, lnsig_e);
                if !li.is_finite() {
                    return None;
                }
                ll_sum += self.w[obs_i] * li;
            }
            return Some((ll_sum, Vec::new(), Vec::new(), None));
        }

        let all_local_obs: Vec<usize> = (0..ni).collect();
        let mut nodes = Vec::new();
        let roots = build_tree_nodes(
            &active_levels,
            0,
            &all_local_obs,
            &[],
            &lvl_offsets,
            &self.level_designs,
            cl,
            &mut nodes,
        );
        let n_nodes = nodes.len();

        let use_laplace_only = force_modes || self.intmethod == MeIntMethod::Laplace;

        // Non-adaptive Gauss-Hermite (`ghermite`) skips Laplace mode finding completely
        if !use_laplace_only && self.intmethod == MeIntMethod::Ghermite {
            let mut eta_buf = xb_c.clone();
            let mut z_anc = Vec::new();
            let mut ll_tot = 0.0;
            let mut v_mean = vec![0.0; q_c];
            let mut node_covs: Vec<Vec<f64>> = vec![Vec::new(); n_nodes];
            for &root in &roots {
                let ev = self.eval_subtree(
                    root,
                    &nodes,
                    cl,
                    &b_mat,
                    q_c,
                    cuts,
                    lnsig_e,
                    &mut z_anc,
                    &mut eta_buf,
                    None,
                    want_eb,
                )?;
                ll_tot += ev.ll;
                if want_eb {
                    for local_idx in 0..ev.mean.len() {
                        let id = root + local_idx;
                        let qid = nodes[id].q;
                        let off = nodes[id].col_off;
                        let mu = &ev.mean[local_idx];
                        v_mean[off..off + qid].copy_from_slice(mu);
                        let mut cov = vec![0.0; qid * qid];
                        for r in 0..qid {
                            for c in 0..qid {
                                cov[r * qid + c] =
                                    ev.sec_diag[local_idx][r * qid + c] - mu[r] * mu[c];
                            }
                        }
                        node_covs[id] = cov;
                    }
                }
            }
            let (u_mean, u_se) = if want_eb {
                let um = self.transform_v_to_u(cl, &lvl_offsets, l_mats, &v_mean);
                let mut use_vec = vec![0.0; q_c];
                for (id, node) in nodes.iter().enumerate() {
                    let ql = node.q;
                    let ll = &l_mats[node.level];
                    let cov = &node_covs[id];
                    for r in 0..ql {
                        let mut vr = 0.0;
                        for a in 0..=r {
                            for c in 0..=r {
                                vr += ll[r * ql + a] * cov[a * ql + c] * ll[r * ql + c];
                            }
                        }
                        use_vec[node.col_off + r] = vr.max(0.0).sqrt();
                    }
                }
                (um, use_vec)
            } else {
                (Vec::new(), Vec::new())
            };
            return Some((ll_tot, u_mean, u_se, None));
        }

        // Frozen-adapt fast path for derivative perturbations in `mvaghermite`
        if !use_laplace_only
            && let Some(ad) = fixed_tree_adapt
            && !want_eb
        {
            let mut eta_buf = xb_c.clone();
            let mut z_anc = Vec::new();
            let mut ll_tot = 0.0;
            for &root in &roots {
                let ev = self.eval_subtree(
                    root,
                    &nodes,
                    cl,
                    &b_mat,
                    q_c,
                    cuts,
                    lnsig_e,
                    &mut z_anc,
                    &mut eta_buf,
                    Some(ad),
                    false,
                )?;
                ll_tot += ev.ll;
            }
            return Some((ll_tot, Vec::new(), Vec::new(), None));
        }

        // Column and entry of every row of `B`, without the columns of other groups: they are zero.
        let width: usize = self.level_designs.iter().map(|ld| ld.q).sum();
        let mut b_rows = Vec::with_capacity(ni * width);
        for k in 0..ni {
            for (l, ld) in self.level_designs.iter().enumerate() {
                let first = lvl_offsets[l] + cl.local_ids[l][k] * ld.q;
                b_rows.extend((first..first + ld.q).map(|a| (a, b_mat[k * q_c + a])));
            }
        }
        // Joint posterior mode `v_hat` and Hessian `H` of `g(v) = sum w_k ll_k - 0.5 ||v||^2`
        let mut etas = vec![0.0; ni];
        let mut eval_g = |v: &[f64], least_curvature: f64| -> (f64, Vec<f64>, Vec<f64>) {
            let mut val = -0.5 * v.iter().map(|x| x * x).sum::<f64>();
            let mut grad: Vec<f64> = v.iter().map(|&x| -x).collect();
            let mut neg_h = vec![0.0; q_c * q_c];
            for a in 0..q_c {
                neg_h[a * q_c + a] = 1.0;
            }
            for (k, eta) in etas.iter_mut().enumerate() {
                *eta = xb_c[k];
                for &(a, ba) in &b_rows[k * width..(k + 1) * width] {
                    *eta += ba * v[a];
                }
            }
            let mut ok = true;
            let others = (cuts, lnsig_e);
            self.each_eta(&cl.obs, &etas, others, false, |k, [li, d1, h]| {
                ok &= li.is_finite();
                if !ok {
                    return;
                }
                let brow = &b_rows[k * width..(k + 1) * width];
                let nh = self.curvature(cl.obs[k], h).max(least_curvature);
                let wi = self.w[cl.obs[k]];
                val += wi * li;
                for (e, &(a, ba)) in brow.iter().enumerate() {
                    if ba == 0.0 {
                        continue;
                    }
                    grad[a] += wi * d1 * ba;
                    for &(c, bc) in &brow[e..] {
                        neg_h[a * q_c + c] += wi * nh * ba * bc;
                    }
                }
            });
            if !ok {
                return (f64::NEG_INFINITY, grad, neg_h);
            }
            for a in 0..q_c {
                for c in (a + 1)..q_c {
                    neg_h[c * q_c + a] = neg_h[a * q_c + c];
                }
            }
            (val, grad, neg_h)
        };

        let mut v_hat = vec![0.0; q_c];
        let exact = f64::NEG_INFINITY;
        let (mut g_val, mut g_grad, mut g_nh) = eval_g(&v_hat, exact);
        // Counts far above their mean curve the other way with `dispersion(constant)`. Where the
        // two kinds cancel, the exact step is far too long: go uphill without the negative ones.
        let mut is_far = false;
        for (round, least_curvature) in [exact, 0.0, exact].into_iter().enumerate() {
            if round > 0 {
                g_nh = eval_g(&v_hat, least_curvature).2;
            }
            for _ in 0..30 {
                let gnorm: f64 = g_grad.iter().map(|x| x.abs()).fold(0.0, f64::max);
                if gnorm < 1e-13 {
                    break;
                }
                let step = if let Some(chol) = cholesky_lower(&g_nh, q_c) {
                    cholesky_solve(&chol, &g_grad, q_c)
                } else {
                    (0..q_c)
                        .map(|a| g_grad[a] / g_nh[a * q_c + a].abs().max(1.0))
                        .collect()
                };
                let mut alpha = 1.0;
                let mut accepted = false;
                for _ in 0..15 {
                    let cand: Vec<f64> = v_hat
                        .iter()
                        .zip(&step)
                        .map(|(&vi, &si)| (vi + alpha * si).clamp(-30.0, 30.0))
                        .collect();
                    let (cv, cg, cnh) = eval_g(&cand, least_curvature);
                    if cv.is_finite() && cv >= g_val - 1e-12 {
                        v_hat = cand;
                        g_val = cv;
                        g_grad = cg;
                        g_nh = cnh;
                        accepted = true;
                        break;
                    }
                    alpha *= 0.5;
                }
                if !accepted {
                    break;
                }
            }
            is_far = self.family == MeFamily::NbConstant
                && cholesky_lower(&g_nh, q_c).is_none_or(|chol| {
                    // What one more step gains: below this it drowns in the rounding of the sum.
                    let step = cholesky_solve(&chol, &g_grad, q_c);
                    let gain: f64 = step.iter().zip(&g_grad).map(|(d, g)| d * g / 2.0).sum();
                    gain > 1e-9 * (1.0 + g_val.abs())
                });
            if round == 0 && !is_far {
                break;
            }
        }
        if is_far && want_eb {
            return None;
        }
        let chol_h = cholesky_lower(&g_nh, q_c)?;
        let logdet_h = cholesky_logdet(&chol_h, q_c);
        let h_inv = if use_laplace_only && !want_eb {
            Vec::new()
        } else {
            cholesky_inv(&chol_h, q_c)
        };

        if use_laplace_only {
            let ll_lap = g_val - 0.5 * logdet_h;
            if !ll_lap.is_finite() {
                return None;
            }
            let (u_mode, u_se) = if want_eb {
                let um = self.transform_v_to_u(cl, &lvl_offsets, l_mats, &v_hat);
                let mut use_vec = vec![0.0; q_c];
                for node in &nodes {
                    let ql = node.q;
                    let ll = &l_mats[node.level];
                    let off = node.col_off;
                    for r in 0..ql {
                        let mut vr = 0.0;
                        for a in 0..=r {
                            for c in 0..=r {
                                vr += ll[r * ql + a]
                                    * h_inv[(off + a) * q_c + (off + c)]
                                    * ll[r * ql + c];
                            }
                        }
                        use_vec[off + r] = vr.max(0.0).sqrt();
                    }
                }
                (um, use_vec)
            } else {
                (Vec::new(), Vec::new())
            };
            return Some((ll_lap, u_mode, u_se, None));
        }

        // Adaptive tree quadrature: 1 pass for `mcaghermite`, iterated mean-variance for `mvaghermite`
        let mut adapt = init_tree_adapt_from_laplace(&nodes, &v_hat, &h_inv, q_c)?;
        let max_passes = if self.intmethod == MeIntMethod::Mcaghermite {
            1usize
        } else {
            10usize
        };
        let need_moments = want_eb || self.intmethod == MeIntMethod::Mvaghermite;
        let mut ll_out = f64::NEG_INFINITY;
        let mut v_mean = v_hat.clone();
        let mut node_covs: Vec<Vec<f64>> = vec![Vec::new(); n_nodes];
        let mut used_adapt = adapt.clone();

        for pass in 0..max_passes {
            used_adapt = adapt.clone();
            let mut eta_buf = xb_c.clone();
            let mut z_anc = Vec::new();
            let mut ll_tot = 0.0;
            let mut mu_new: Vec<Vec<f64>> = vec![Vec::new(); n_nodes];
            let mut cov_uu_new: Vec<Vec<f64>> = vec![Vec::new(); n_nodes];
            let mut cov_ua_new: Vec<Vec<Vec<f64>>> = vec![Vec::new(); n_nodes];

            for &root in &roots {
                let ev = self.eval_subtree(
                    root,
                    &nodes,
                    cl,
                    &b_mat,
                    q_c,
                    cuts,
                    lnsig_e,
                    &mut z_anc,
                    &mut eta_buf,
                    Some(&adapt),
                    need_moments,
                )?;
                ll_tot += ev.ll;
                if need_moments {
                    for local_idx in 0..ev.mean.len() {
                        let id = root + local_idx;
                        let qid = nodes[id].q;
                        let m_id = &ev.mean[local_idx];
                        mu_new[id] = m_id.clone();
                        let mut suu = vec![0.0; qid * qid];
                        for r in 0..qid {
                            for c in 0..qid {
                                suu[r * qid + c] =
                                    ev.sec_diag[local_idx][r * qid + c] - m_id[r] * m_id[c];
                            }
                        }
                        cov_uu_new[id] = suu;
                        let mut sua_list = Vec::with_capacity(nodes[id].ancestors.len());
                        for (d, &anc_id) in nodes[id].ancestors.iter().enumerate() {
                            let qa = nodes[anc_id].q;
                            let m_anc = &ev.mean[anc_id - root];
                            let s_blk = &ev.sec_anc[local_idx][d];
                            let mut blk = vec![0.0; qid * qa];
                            for r in 0..qid {
                                for c in 0..qa {
                                    blk[r * qa + c] = s_blk[r * qa + c] - m_id[r] * m_anc[c];
                                }
                            }
                            sua_list.push(blk);
                        }
                        cov_ua_new[id] = sua_list;
                    }
                }
            }

            ll_out = ll_tot;
            if need_moments {
                for (id, node) in nodes.iter().enumerate() {
                    v_mean[node.col_off..node.col_off + node.q].copy_from_slice(&mu_new[id]);
                }
                node_covs = cov_uu_new.clone();
            }
            if self.intmethod == MeIntMethod::Mcaghermite || pass + 1 == max_passes {
                break;
            }
            let Some(next_adapt) =
                build_tree_adapt_from_covs(&nodes, mu_new, &cov_uu_new, &cov_ua_new)
            else {
                break;
            };
            let mut max_diff = 0.0_f64;
            for u in 0..n_nodes {
                for (a, b) in adapt.mu[u].iter().zip(&next_adapt.mu[u]) {
                    max_diff = max_diff.max((a - b).abs());
                }
                for (a, b) in adapt.c_self[u].iter().zip(&next_adapt.c_self[u]) {
                    max_diff = max_diff.max((a - b).abs());
                }
            }
            adapt = next_adapt;
            if max_diff < 1e-8 {
                break;
            }
        }

        if !ll_out.is_finite() {
            return None;
        }
        let (u_mean, u_se) = if want_eb {
            let um = self.transform_v_to_u(cl, &lvl_offsets, l_mats, &v_mean);
            let mut use_vec = vec![0.0; q_c];
            for (id, node) in nodes.iter().enumerate() {
                let ql = node.q;
                let ll = &l_mats[node.level];
                let cov = &node_covs[id];
                for r in 0..ql {
                    let mut vr = 0.0;
                    for a in 0..=r {
                        for c in 0..=r {
                            vr += ll[r * ql + a] * cov[a * ql + c] * ll[r * ql + c];
                        }
                    }
                    use_vec[node.col_off + r] = vr.max(0.0).sqrt();
                }
            }
            (um, use_vec)
        } else {
            (Vec::new(), Vec::new())
        };
        Some((ll_out, u_mean, u_se, Some(used_adapt)))
    }

    fn unpack_params<'a>(&self, b: &'a [f64]) -> Option<UnpackedMeGlmParams<'a>> {
        let px = self.px;
        let nc = self.n_cuts();
        let cuts = &b[px..px + nc];
        for k in 1..nc {
            if cuts[k] <= cuts[k - 1] {
                return None;
            }
        }
        let k_re = self.k_re();
        let theta_re = &b[px + nc..px + nc + k_re];
        let lnsig_e = if self.has_lnsig_e() {
            let v = b[px + nc + k_re];
            if !v.is_finite() || v.abs() > 25.0 {
                return None;
            }
            v
        } else {
            0.0
        };
        let mut l_mats = Vec::with_capacity(self.level_designs.len());
        let mut off = 0usize;
        for ld in &self.level_designs {
            let np = ld.cov.n_params(ld.q);
            l_mats.push(build_re_cholesky_opt(
                ld.cov,
                ld.q,
                &theta_re[off..off + np],
            )?);
            off += np;
        }
        Some((&b[..px], cuts, l_mats, lnsig_e))
    }

    /// Every cluster's empirical Bayes posterior means and conditional SDs (or posterior modes when
    /// `use_modes == true`, used for legacy `xtmelogit` / `ebmodes`).
    fn effects(
        &self,
        beta: &[f64],
        cuts: &[f64],
        l_mats: &[Vec<f64>],
        lnsig_e: f64,
        use_modes: bool,
    ) -> Vec<Option<Effects>> {
        if !use_modes && let (Some(model), [factor]) = (RandomSlopes::new(self), l_mats) {
            return model.effects(&Parameters {
                beta,
                cuts,
                lnsig_e,
                factor: factor.clone(),
            });
        }
        let one = |c| {
            let (_, u_est, u_se, _) = self.eval_cluster_with_choleskys(
                c, beta, cuts, l_mats, lnsig_e, None, true, use_modes,
            )?;
            Some((u_est, u_se))
        };
        self.shares.map(|c| Some(one(c))).unwrap_or_default()
    }

    /// Evaluate cluster `c`'s marginal log-likelihood AND optional 1D adaptive grid `(mu_a, sd_a)`.
    fn eval_cluster_inner(
        &self,
        c_idx: usize,
        b: &[f64],
        fixed_adapt: Option<(f64, f64)>,
    ) -> Option<MeClusterEval> {
        let (beta, cuts, l_mats, lnsig_e) = self.unpack_params(b)?;
        let cl = &self.hierarchy.top_clusters[c_idx];
        let q_c: usize = self
            .level_designs
            .iter()
            .enumerate()
            .map(|(l, ld)| cl.local_counts[l] * ld.q)
            .sum();
        if let Some((mu_a, sd_a)) = fixed_adapt
            && q_c == 1
        {
            let tree_ad = TreeAdapt {
                mu: vec![vec![mu_a]],
                c_self: vec![vec![sd_a]],
                c_anc: vec![Vec::new()],
                logdet_self: vec![sd_a.ln()],
            };
            let (ll, u, _, _) = self.eval_cluster_with_choleskys(
                c_idx,
                beta,
                cuts,
                &l_mats,
                lnsig_e,
                Some(&tree_ad),
                false,
                false,
            )?;
            return Some((ll, u, Some((mu_a, sd_a))));
        }
        let (ll, u, _, ad_opt) = self
            .eval_cluster_with_choleskys(c_idx, beta, cuts, &l_mats, lnsig_e, None, false, false)?;
        let ad_1d = if q_c == 1 {
            ad_opt.and_then(|ta| {
                Some((
                    ta.mu.first()?.first().copied()?,
                    ta.c_self.first()?.first().copied()?,
                ))
            })
        } else {
            None
        };
        Some((ll, u, ad_1d))
    }

    /// Joint Laplace approximation for a cluster with crossed levels: Newton steps to the mode of
    /// the standardized effects, then `h(mode) - log|I + B'WB| / 2`.
    fn crossed_laplace<'a>(
        &'a self,
        c_idx: usize,
        beta: &[f64],
        cuts: &[f64],
        l_mats: &'a [Vec<f64>],
        lnsig_e: f64,
    ) -> Option<CrossedMode<'a>> {
        let cl = &self.hierarchy.top_clusters[c_idx];
        let px = self.px;
        let mut effects = CrossedCluster::new(cl, &self.level_designs, l_mats, false)?;
        let width: usize = self.level_designs.iter().map(|ld| ld.q).sum();
        let mut rows = Vec::with_capacity(cl.obs.len() * width);
        let mut basis = Vec::new();
        let mut xb = Vec::with_capacity(cl.obs.len());
        for (k, &i) in cl.obs.iter().enumerate() {
            effects.basis(k, &mut basis);
            rows.extend_from_slice(&basis);
            xb.push(self.off[i] + dot(&self.x_mat[i * px..(i + 1) * px], beta));
        }
        let eval = |v: Vec<f64>| -> Option<CrossedPoint> {
            let mut at = CrossedPoint {
                ll: -0.5 * dot(&v, &v),
                eta: xb.clone(),
                score: Vec::with_capacity(xb.len()),
                curv: Vec::with_capacity(xb.len()),
                v,
            };
            for ((eta, row), &i) in at.eta.iter_mut().zip(rows.chunks_exact(width)).zip(&cl.obs) {
                *eta += row.iter().map(|&(a, ba)| ba * at.v[a]).sum::<f64>();
                let (ll, score, curv) = self.obs_eta_derivs(i, *eta, cuts, lnsig_e);
                at.ll += self.w[i] * ll;
                at.score.push(self.w[i] * score);
                at.curv.push(self.w[i] * curv);
            }
            at.ll.is_finite().then_some(at)
        };
        let mut at = eval(vec![0.0; effects.q_c])?;
        for _ in 0..200 {
            if effects.factor(Some(&at.curv)).is_none() {
                // Away from the mode: a step uphill needs no more than a positive curvature.
                let positive: Vec<f64> = at.curv.iter().map(|c| c.max(0.0)).collect();
                effects.factor(Some(&positive))?;
            }
            let mut step: Vec<f64> = at.v.iter().map(|x| -x).collect();
            for (row, &d) in rows.chunks_exact(width).zip(&at.score) {
                for &(a, ba) in row {
                    step[a] += d * ba;
                }
            }
            effects.solve_lower(&mut step, 1);
            effects.solve_upper(&mut step, 1);
            let size = step.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            // Near the mode the objective is flat to rounding: take the last steps as they are.
            let last = size < 1e-7;
            let mut f = 1.0;
            at = loop {
                let v = at.v.iter().zip(&step).map(|(x, d)| x + f * d).collect();
                match eval(v) {
                    Some(next) if size < 1e-4 || next.ll >= at.ll => break next,
                    _ if f < 1e-10 => return None,
                    _ => f *= 0.5,
                }
            };
            if last {
                let logdet = effects.factor(Some(&at.curv))?;
                let ll = at.ll - 0.5 * logdet;
                return Some(CrossedMode {
                    ll,
                    at,
                    effects,
                    rows,
                    width,
                });
            }
        }
        None
    }

    /// Log-likelihood and its gradient for crossed levels: the gradient of the Laplace
    /// approximation includes how the mode and the curvature move with the parameters.
    fn crossed_ll_and_grad(&self, b: &[f64]) -> Option<(f64, Vec<f64>)> {
        // Third derivatives of an observation's log-likelihood, by differences of its curvature.
        const STEP: f64 = 5e-3;
        let slope = |curv: &mut dyn FnMut(f64) -> f64| {
            (8.0 * (curv(STEP) - curv(-STEP)) - (curv(2.0 * STEP) - curv(-2.0 * STEP)))
                / (12.0 * STEP)
        };
        let (beta, cuts, l_mats, lnsig_e) = self.unpack_params(b)?;
        let (px, nc) = (self.px, cuts.len());
        let mut dl_offsets = Vec::with_capacity(self.level_designs.len());
        let mut dl_total = 0;
        for ld in &self.level_designs {
            dl_offsets.push(dl_total);
            dl_total += ld.q * ld.q;
        }
        let mut raw = vec![0.0; px + nc + dl_total + usize::from(self.has_lnsig_e())];
        let mut total = 0.0;
        let mut cut_buf = cuts.to_vec();
        for (c_idx, cl) in self.hierarchy.top_clusters.iter().enumerate() {
            let mode = self.crossed_laplace(c_idx, beta, cuts, &l_mats, lnsig_e)?;
            total += mode.ll;
            let (at, effects) = (&mode.at, &mode.effects);
            let inv = effects.inverse();
            // `M^{-1} b_i` at the observation's own effects, `b_i' M^{-1} b_i`, `dW_i / d eta_i`.
            let mut own = Vec::with_capacity(mode.rows.len());
            let mut leverage = Vec::with_capacity(cl.obs.len());
            let mut curv_slope = Vec::with_capacity(cl.obs.len());
            let mut shift = vec![0.0; effects.q_c];
            for ((row, &i), &eta) in mode.rows.chunks_exact(mode.width).zip(&cl.obs).zip(&at.eta) {
                let mut q = 0.0;
                for &(a, ba) in row {
                    let at_a: f64 = row.iter().map(|&(c, bc)| bc * inv[effects.pos(a, c)]).sum();
                    own.push(at_a);
                    q += ba * at_a;
                }
                let dw =
                    self.w[i] * slope(&mut |h| self.obs_eta_derivs(i, eta + h, cuts, lnsig_e).2);
                for &(a, ba) in row {
                    shift[a] += ba * dw * q;
                }
                leverage.push(q);
                curv_slope.push(dw);
            }
            effects.solve_lower(&mut shift, 1);
            effects.solve_upper(&mut shift, 1);
            for (k, &i) in cl.obs.iter().enumerate() {
                let row = &mode.rows[k * mode.width..(k + 1) * mode.width];
                let own = &own[k * mode.width..(k + 1) * mode.width];
                let (eta, d, w, q, wi) =
                    (at.eta[k], at.score[k], at.curv[k], leverage[k], self.w[i]);
                let t: f64 = row.iter().map(|&(a, ba)| ba * shift[a]).sum();
                let e = d - 0.5 * curv_slope[k] * q + 0.5 * w * t;
                add_scaled(&mut raw[..px], e, &self.x_mat[i * px..(i + 1) * px]);
                let od = self.obs_full_derivs2(i, eta, cuts, lnsig_e, true);
                for (j, first, cross) in [
                    (od.c_hi, od.d_hi, od.h_hi_eta),
                    (od.c_lo, od.d_lo, od.h_lo_eta),
                ] {
                    if j < nc {
                        let dw = slope(&mut |h| {
                            cut_buf[j] = cuts[j] + h;
                            let curv = self.obs_eta_derivs(i, eta, &cut_buf, lnsig_e).2;
                            cut_buf[j] = cuts[j];
                            curv
                        });
                        raw[px + j] += wi * (first - 0.5 * cross * t - 0.5 * dw * q);
                    }
                }
                if self.has_lnsig_e() {
                    let dw = slope(&mut |h| self.obs_eta_derivs(i, eta, cuts, lnsig_e + h).2);
                    raw[px + nc + dl_total] +=
                        wi * (od.d_ls - 0.5 * od.h_eta_ls * t - 0.5 * dw * q);
                }
                let mut cols = row.iter().zip(own);
                for (ld, &dl_at) in self.level_designs.iter().zip(&dl_offsets) {
                    let ql = ld.q;
                    let zrow = &ld.z_mat[i * ql..(i + 1) * ql];
                    for (c, (&(a, _), &own_a)) in cols.by_ref().take(ql).enumerate() {
                        let per_z = e * at.v[a] - w * own_a - 0.5 * d * shift[a];
                        for r in c..ql {
                            raw[px + nc + dl_at + r * ql + c] += zrow[r] * per_z;
                        }
                    }
                }
            }
        }
        let grad = self.chain_choleskys(b, &l_mats, &raw, &dl_offsets);
        (total.is_finite() && grad.iter().all(|g| g.is_finite())).then_some((total, grad))
    }

    /// Log likelihood and nodes of each cluster. The optimizer asks for the same parameters again
    /// when it goes on from the end of a step.
    fn cluster_lls_and_adapts(&self, b: &[f64]) -> Option<Arc<ClusterLlsAdapts>> {
        if let Ok(last) = self.last.lock()
            && let Some((at, found)) = last.as_ref()
            && same_bits(at, b)
        {
            return Some(Arc::clone(found));
        }
        let (beta, cuts, l_mats, lnsig_e) = self.unpack_params(b)?;
        let own = |c| {
            let (ll_c, _, _, ad) = self
                .eval_cluster_with_choleskys(c, beta, cuts, &l_mats, lnsig_e, None, false, false)?;
            Some((ll_c, ad))
        };
        let found: Arc<ClusterLlsAdapts> = Arc::new(self.shares.map(own)?.into_iter().unzip());
        if let Ok(mut last) = self.last.lock() {
            *last = Some((b.to_vec(), Arc::clone(&found)));
        }
        Some(found)
    }

    fn cluster_lls(&self, b: &[f64]) -> Option<Vec<f64>> {
        Some(self.cluster_lls_and_adapts(b)?.0.clone())
    }

    /// Evaluate total log-likelihood and gradient for BFGS quasi-Newton steps on multi-D / nested
    /// models. Uses exact analytic tree-quadrature gradients (with frozen converged `TreeAdapt`
    /// grids for `mvaghermite` or non-adaptive grids for `ghermite`), falling back to central
    /// finite differences for `mcaghermite` (where 1-pass mode-curvature adaptation varies with
    /// `b`, matching Stata `xtmelogit`) and `laplace`.
    fn total_ll_and_fd_grad(&self, b: &[f64]) -> Option<(f64, Vec<f64>)> {
        if self.hierarchy.crossed {
            return self.crossed_ll_and_grad(b);
        }
        let p = self.dim();
        if matches!(
            self.intmethod,
            MeIntMethod::Mvaghermite | MeIntMethod::Ghermite
        ) {
            if self.intmethod == MeIntMethod::Ghermite {
                let g0 = self.hierarchy.top_clusters.len();
                return self.total_tree_ll_and_grad_with_adapts(b, &vec![None; g0]);
            }
            let found = self.cluster_lls_and_adapts(b)?;
            return self.total_tree_ll_and_grad_with_adapts(b, &found.1);
        }
        let ll: f64 = self.cluster_lls(b)?.iter().sum();
        if !ll.is_finite() {
            return None;
        }
        let step = |j: usize| 1e-5 * b[j].abs().max(1.0);
        let shifted = self.shares.side_by_side(2 * p, |at| {
            let (j, mut b) = (at / 2, b.to_vec());
            b[j] += if at % 2 == 0 { step(j) } else { -step(j) };
            let ll: f64 = self.cluster_lls(&b)?.iter().sum();
            ll.is_finite().then_some(ll)
        })?;
        let slopes = shifted.chunks_exact(2).enumerate();
        let grad = slopes.map(|(j, lls)| (lls[0] - lls[1]) / (2.0 * step(j)));
        Some((ll, grad.collect()))
    }

    /// Maximizes the log likelihood of a model that is not left to [`Self::maximize_1d_mcagh`].
    fn maximize(
        &self,
        b0: Vec<f64>,
        max_iter: usize,
        cancel: &crate::session::CancelToken,
    ) -> Result<MlFit, SessionError> {
        if let Some(model) = RandomSlopes::new(self) {
            return model.maximize(b0, max_iter, cancel);
        }
        let ll_and_grad = |b: &[f64]| self.total_ll_and_fd_grad(b);
        maximize_bfgs_then_newton(&MeGlmMl { data: self }, ll_and_grad, b0, max_iter, cancel)
    }

    /// Recursively evaluate one node `u` of a cluster's active random-effects tree AND its exact
    /// analytic gradient wrt `(beta, cuts, L_mats, lnsig_e)` under frozen `adapt` (`None` for
    /// `Ghermite`, `Some` for `Mvaghermite`/`Mcaghermite`).
    #[allow(clippy::too_many_arguments)]
    fn eval_subtree_with_grad(
        &self,
        u: usize,
        nodes: &[TreeNode],
        cl: &TopCluster,
        b_mat: &[f64],
        q_c: usize,
        cuts: &[f64],
        lnsig_e: f64,
        z_anc: &mut Vec<Vec<f64>>,
        v_anc: &mut Vec<(usize, Vec<f64>)>,
        eta_buf: &mut [f64],
        adapt: Option<&TreeAdapt>,
        dl_offsets: &[usize],
        dl_total: usize,
    ) -> Option<(f64, Vec<f64>)> {
        let node = &nodes[u];
        let qu = node.q;
        let kq = self.n_quad;
        let n_pts = kq.checked_pow(qu as u32)?;
        let col_off = node.col_off;
        let px = self.px;
        let nc = cuts.len();
        let has_ls = self.has_lnsig_e();
        let g_len = px + nc + dl_total + usize::from(has_ls);

        let mut log_terms = Vec::with_capacity(n_pts);
        let mut grad_terms: Vec<Vec<f64>> = Vec::with_capacity(n_pts);
        let mut max_lt = f64::NEG_INFINITY;
        let obs: Vec<usize> = node.obs_local.iter().map(|&k| cl.obs[k]).collect();
        let mut etas = Vec::new();

        let mut z_u = vec![0.0; qu];
        let mut v_u = vec![0.0; qu];
        let mut delta_eta = vec![0.0; node.obs_local.len()];

        for m in 0..n_pts {
            let mut rem = m;
            let mut sum_lnw = 0.0;
            let mut sum_z2 = 0.0;
            for zu_slot in z_u.iter_mut().take(qu) {
                let idx = rem % kq;
                rem /= kq;
                let zd = self.gh_z[idx];
                *zu_slot = zd;
                sum_lnw += self.gh_lnw[idx];
                sum_z2 += zd * zd;
            }
            let base_lw = if let Some(ad) = adapt {
                let mu_u = &ad.mu[u];
                let c_self = &ad.c_self[u];
                let c_anc = &ad.c_anc[u];
                let mut sum_v2 = 0.0;
                for r in 0..qu {
                    let mut val = mu_u[r];
                    for (d, anc_z) in z_anc.iter().enumerate() {
                        let qa = anc_z.len();
                        let blk = &c_anc[d];
                        for c in 0..qa {
                            val += blk[r * qa + c] * anc_z[c];
                        }
                    }
                    for c in 0..=r {
                        val += c_self[r * qu + c] * z_u[c];
                    }
                    v_u[r] = val;
                    sum_v2 += val * val;
                }
                sum_lnw + 0.5 * sum_z2 - 0.5 * sum_v2
            } else {
                v_u.copy_from_slice(&z_u);
                sum_lnw
            };

            for (loc_i, &k) in node.obs_local.iter().enumerate() {
                let mut de = 0.0;
                let row_off = k * q_c + col_off;
                for d in 0..qu {
                    de += b_mat[row_off + d] * v_u[d];
                }
                delta_eta[loc_i] = de;
                eta_buf[k] += de;
            }

            let mut sub_ll = 0.0;
            let mut g_m = vec![0.0; g_len];
            let mut ok = true;
            v_anc.push((node.level, v_u.clone()));
            if node.children.is_empty() {
                let mut add = |obs_i: usize, [li, d_eta, d_ls]: [f64; 3], g_m: &mut [f64]| {
                    if !li.is_finite() {
                        ok = false;
                    }
                    if !ok {
                        return;
                    }
                    let wi = self.w[obs_i];
                    sub_ll += wi * li;
                    let g_eta = wi * d_eta;
                    let xrow = &self.x_mat[obs_i * px..(obs_i + 1) * px];
                    for (gj, &xij) in g_m[..px].iter_mut().zip(xrow.iter()) {
                        *gj += g_eta * xij;
                    }
                    for &(lvl, ref vl) in v_anc.iter() {
                        let ql = self.level_designs[lvl].q;
                        let zrow = &self.level_designs[lvl].z_mat[obs_i * ql..(obs_i + 1) * ql];
                        let off = px + nc + dl_offsets[lvl];
                        for (r, &zr) in zrow.iter().enumerate() {
                            let gz = g_eta * zr;
                            let row_base = off + r * ql;
                            for (c, &vc) in vl.iter().enumerate().take(r + 1) {
                                g_m[row_base + c] += gz * vc;
                            }
                        }
                    }
                    if has_ls {
                        g_m[px + nc + dl_total] += wi * d_ls;
                    }
                };
                if self.has_eta_rows() {
                    etas.clear();
                    etas.extend(node.obs_local.iter().map(|&k| eta_buf[k]));
                    let others = (cuts, lnsig_e);
                    self.each_eta(&obs, &etas, others, false, |j, [ll, d_eta, _]| {
                        add(obs[j], [ll, d_eta, 0.0], &mut g_m);
                    });
                } else {
                    for (&k, &i) in node.obs_local.iter().zip(&obs) {
                        let d_cuts = &mut g_m[px..px + nc];
                        let own =
                            self.obs_all_derivs(i, eta_buf[k], cuts, lnsig_e, self.w[i], d_cuts);
                        add(i, own.into(), &mut g_m);
                    }
                }
            } else {
                z_anc.push(z_u.clone());
                for &ch in &node.children {
                    if let Some((ch_ll, ch_g)) = self.eval_subtree_with_grad(
                        ch, nodes, cl, b_mat, q_c, cuts, lnsig_e, z_anc, v_anc, eta_buf, adapt,
                        dl_offsets, dl_total,
                    ) {
                        sub_ll += ch_ll;
                        for (dst, &src) in g_m.iter_mut().zip(&ch_g) {
                            *dst += src;
                        }
                    } else {
                        ok = false;
                        break;
                    }
                }
                z_anc.pop();
            }
            v_anc.pop();

            for (loc_i, &k) in node.obs_local.iter().enumerate() {
                eta_buf[k] -= delta_eta[loc_i];
            }

            let lt = if ok {
                base_lw + sub_ll
            } else {
                f64::NEG_INFINITY
            };
            if lt > max_lt {
                max_lt = lt;
            }
            log_terms.push(lt);
            grad_terms.push(g_m);
        }

        if !max_lt.is_finite() {
            return None;
        }
        let mut sum_e = 0.0;
        let mut exps = Vec::with_capacity(n_pts);
        for &lt in &log_terms {
            let em = (lt - max_lt).exp();
            sum_e += em;
            exps.push(em);
        }
        if !(sum_e > 0.0 && sum_e.is_finite()) {
            return None;
        }
        let logdet_u = adapt.map_or(0.0, |ad| ad.logdet_self[u]);
        let ll = logdet_u + max_lt + sum_e.ln();
        if !ll.is_finite() {
            return None;
        }
        let inv_sum = 1.0 / sum_e;
        let mut g_out = vec![0.0; g_len];
        for (m, gm) in grad_terms.iter().enumerate() {
            let wm = exps[m] * inv_sum;
            if wm == 0.0 {
                continue;
            }
            for (dst, &src) in g_out.iter_mut().zip(gm.iter()) {
                *dst += wm * src;
            }
        }
        Some((ll, g_out))
    }

    /// Evaluate one top-level cluster's exact marginal log-likelihood AND exact analytic gradient
    /// under frozen tree quadrature (`Mvaghermite`/`Mcaghermite` with `fixed_tree_adapt`, or
    /// `Ghermite` with `None`).
    fn eval_cluster_tree_ll_and_grad(
        &self,
        c_idx: usize,
        b: &[f64],
        fixed_tree_adapt: Option<&TreeAdapt>,
    ) -> Option<(f64, Vec<f64>)> {
        let (beta, cuts, l_mats, lnsig_e) = self.unpack_params(b)?;
        let px = self.px;
        let nc = cuts.len();
        let p = self.dim();
        let has_ls = self.has_lnsig_e();
        let cl = &self.hierarchy.top_clusters[c_idx];
        let ni = cl.obs.len();

        let mut lvl_offsets = Vec::with_capacity(self.level_designs.len());
        let mut dl_offsets = Vec::with_capacity(self.level_designs.len());
        let mut q_c = 0usize;
        let mut dl_total = 0usize;
        let mut active_levels = Vec::new();
        for (l, ld) in self.level_designs.iter().enumerate() {
            lvl_offsets.push(q_c);
            dl_offsets.push(dl_total);
            q_c += cl.local_counts[l] * ld.q;
            dl_total += ld.q * ld.q;
            if ld.q > 0 {
                active_levels.push(l);
            }
        }

        let mut xb_c = Vec::with_capacity(ni);
        let mut b_mat = vec![0.0; ni * q_c];
        for (k, &obs_i) in cl.obs.iter().enumerate() {
            let xb: f64 = self.off[obs_i]
                + self.x_mat[obs_i * px..(obs_i + 1) * px]
                    .iter()
                    .zip(beta.iter())
                    .map(|(&x, &bj)| x * bj)
                    .sum::<f64>();
            xb_c.push(xb);
            for (l, ld) in self.level_designs.iter().enumerate() {
                let ql = ld.q;
                if ql == 0 {
                    continue;
                }
                let lid = cl.local_ids[l][k];
                let col_off = lvl_offsets[l] + lid * ql;
                let zrow = &ld.z_mat[obs_i * ql..(obs_i + 1) * ql];
                let ll = &l_mats[l];
                for c in 0..ql {
                    let mut acc = 0.0;
                    for r in c..ql {
                        acc += zrow[r] * ll[r * ql + c];
                    }
                    b_mat[k * q_c + col_off + c] = acc;
                }
            }
        }

        if q_c == 0 || active_levels.is_empty() {
            let mut ll_sum = 0.0;
            let mut grad = vec![0.0; p];
            for (k, &obs_i) in cl.obs.iter().enumerate() {
                let wi = self.w[obs_i];
                let (li, d_eta, d_ls) =
                    self.obs_all_derivs(obs_i, xb_c[k], cuts, lnsig_e, wi, &mut grad[px..px + nc]);
                if !li.is_finite() {
                    return None;
                }
                ll_sum += wi * li;
                let g_eta = wi * d_eta;
                for (gj, &xij) in grad[..px]
                    .iter_mut()
                    .zip(&self.x_mat[obs_i * px..(obs_i + 1) * px])
                {
                    *gj += g_eta * xij;
                }
                if has_ls {
                    grad[p - 1] += wi * d_ls;
                }
            }
            return Some((ll_sum, grad));
        }

        let all_local_obs: Vec<usize> = (0..ni).collect();
        let mut nodes = Vec::new();
        let roots = build_tree_nodes(
            &active_levels,
            0,
            &all_local_obs,
            &[],
            &lvl_offsets,
            &self.level_designs,
            cl,
            &mut nodes,
        );

        let g_len = px + nc + dl_total + usize::from(has_ls);
        let mut eta_buf = xb_c;
        let mut z_anc = Vec::new();
        let mut v_anc = Vec::new();
        let mut ll_tot = 0.0;
        let mut g_raw = vec![0.0; g_len];
        for &root in &roots {
            let (r_ll, r_g) = self.eval_subtree_with_grad(
                root,
                &nodes,
                cl,
                &b_mat,
                q_c,
                cuts,
                lnsig_e,
                &mut z_anc,
                &mut v_anc,
                &mut eta_buf,
                fixed_tree_adapt,
                &dl_offsets,
                dl_total,
            )?;
            ll_tot += r_ll;
            for (dst, &src) in g_raw.iter_mut().zip(&r_g) {
                *dst += src;
            }
        }

        Some((
            ll_tot,
            self.chain_choleskys(b, &l_mats, &g_raw, &dl_offsets),
        ))
    }

    /// Contract `d ll / d L_l` with exact `d L_l / d phi_l` into the optimization gradient.  `g_raw`
    /// holds the derivatives for the coefficients, the cutpoints, the elements of the `L_l` (from
    /// `dl_offsets`) and `lnsig_e`.
    fn chain_choleskys(
        &self,
        b: &[f64],
        l_mats: &[Vec<f64>],
        g_raw: &[f64],
        dl_offsets: &[usize],
    ) -> Vec<f64> {
        let (px, nc, k_re, p) = (self.px, self.n_cuts(), self.k_re(), self.dim());
        let mut grad = vec![0.0; p];
        grad[..px + nc].copy_from_slice(&g_raw[..px + nc]);
        let theta_re = &b[px + nc..px + nc + k_re];
        let mut re_off = 0usize;
        for (l, ld) in self.level_designs.iter().enumerate() {
            let ql = ld.q;
            let np = ld.cov.n_params(ql);
            if ql == 0 || np == 0 {
                continue;
            }
            let phi_l = &theta_re[re_off..re_off + np];
            let l_mat = &l_mats[l];
            let dl_slice = &g_raw[px + nc + dl_offsets[l]..px + nc + dl_offsets[l] + ql * ql];
            match ld.cov {
                ReCovType::Independent => {
                    for k in 0..ql {
                        let d_diag = if phi_l[k].abs() < 300.0 {
                            l_mat[k * ql + k]
                        } else {
                            0.0
                        };
                        grad[px + nc + re_off + k] = dl_slice[k * ql + k] * d_diag;
                    }
                }
                ReCovType::Identity => {
                    let mut acc = 0.0;
                    if phi_l[0].abs() < 300.0 {
                        for k in 0..ql {
                            acc += dl_slice[k * ql + k] * l_mat[k * ql + k];
                        }
                    }
                    grad[px + nc + re_off] = acc;
                }
                ReCovType::Unstructured => {
                    for i in 0..ql {
                        let d_diag = if phi_l[i].abs() < 300.0 {
                            l_mat[i * ql + i]
                        } else {
                            0.0
                        };
                        grad[px + nc + re_off + i] = dl_slice[i * ql + i] * d_diag;
                    }
                    let mut idx = ql;
                    for i in 1..ql {
                        for j in 0..i {
                            grad[px + nc + re_off + idx] = dl_slice[i * ql + j];
                            idx += 1;
                        }
                    }
                }
                ReCovType::Exchangeable => {
                    let mut acc0 = 0.0;
                    if phi_l[0].abs() < 300.0 {
                        for r in 0..ql {
                            for c in 0..=r {
                                acc0 += dl_slice[r * ql + c] * l_mat[r * ql + c];
                            }
                        }
                    }
                    grad[px + nc + re_off] = acc0;
                    if ql >= 2 {
                        let h = 1e-6;
                        let lp = build_re_cholesky(
                            ReCovType::Exchangeable,
                            ql,
                            &[phi_l[0], phi_l[1] + h],
                        );
                        let lm = build_re_cholesky(
                            ReCovType::Exchangeable,
                            ql,
                            &[phi_l[0], phi_l[1] - h],
                        );
                        let mut acc1 = 0.0;
                        if let (Some(p_mat), Some(m_mat)) = (lp, lm) {
                            let inv2h = 0.5 / h;
                            for r in 0..ql {
                                for c in 0..=r {
                                    let idx = r * ql + c;
                                    acc1 += dl_slice[idx] * (p_mat[idx] - m_mat[idx]) * inv2h;
                                }
                            }
                        }
                        grad[px + nc + re_off + 1] = acc1;
                    }
                }
            }
            re_off += np;
        }
        if self.has_lnsig_e() {
            grad[p - 1] = g_raw[g_raw.len() - 1];
        }
        grad
    }

    fn total_tree_ll_and_grad_with_adapts(
        &self,
        b: &[f64],
        adapts: &[Option<TreeAdapt>],
    ) -> Option<(f64, Vec<f64>)> {
        let (ll, grad) = self.shares.sum(self.dim(), |c| {
            self.eval_cluster_tree_ll_and_grad(c, b, adapts[c].as_ref())
        })?;
        if !ll.is_finite() || !grad.iter().all(|v| v.is_finite()) {
            return None;
        }
        Some((ll, grad))
    }

    /// Evaluate fixed-only comparison log-likelihood (all random effects set to zero).
    fn fixed_only_ll(&self, b_fix: &[f64]) -> f64 {
        let px = self.px;
        let nc = self.n_cuts();
        let cuts = &b_fix[px..px + nc];
        for k in 1..nc {
            if cuts[k] <= cuts[k - 1] {
                return f64::NEG_INFINITY;
            }
        }
        let lnsig_e = if self.has_lnsig_e() {
            let v = b_fix[px + nc];
            if !v.is_finite() || v.abs() > 25.0 {
                return f64::NEG_INFINITY;
            }
            v
        } else {
            0.0
        };
        let own = |i: usize| {
            let eta: f64 = self.off[i]
                + self.x_mat[i * px..(i + 1) * px]
                    .iter()
                    .zip(b_fix[..px].iter())
                    .map(|(&x, &bj)| x * bj)
                    .sum::<f64>();
            let (li, _, _) = self.obs_eta_derivs(i, eta, cuts, lnsig_e);
            li.is_finite().then(|| self.w[i] * li)
        };
        let mut ll = 0.0;
        let all = PanelShares::rows(self.shares.threads(), self.n).for_each(own, |li| ll += li);
        all.map_or(f64::NEG_INFINITY, |()| ll)
    }

    /// Exact analytic log-likelihood and gradient for fixed-only comparison / 0-RE models.
    #[cfg(test)]
    fn fixed_only_ll_and_grad(&self, b_fix: &[f64]) -> Option<(f64, Vec<f64>)> {
        let px = self.px;
        let nc = self.n_cuts();
        let p = px + nc + usize::from(self.has_lnsig_e());
        let cuts = &b_fix[px..px + nc];
        for k in 1..nc {
            if cuts[k] <= cuts[k - 1] {
                return None;
            }
        }
        let lnsig_e = if self.has_lnsig_e() {
            let v = b_fix[px + nc];
            if !v.is_finite() || v.abs() > 25.0 {
                return None;
            }
            v
        } else {
            0.0
        };
        let mut ll = 0.0;
        let mut grad = vec![0.0; p];
        let mut d_cuts = vec![0.0; nc];
        let mut d_lnsig = 0.0;
        for i in 0..self.n {
            let xrow = &self.x_mat[i * px..(i + 1) * px];
            let eta: f64 = self.off[i]
                + xrow
                    .iter()
                    .zip(b_fix[..px].iter())
                    .map(|(&x, &bj)| x * bj)
                    .sum::<f64>();
            let wi = self.w[i];
            let (li, d_eta, d_ls) = self.obs_all_derivs(i, eta, cuts, lnsig_e, wi, &mut d_cuts);
            if !li.is_finite() {
                return None;
            }
            ll += wi * li;
            let g_eta = wi * d_eta;
            for (gj, &xij) in grad[..px].iter_mut().zip(xrow.iter()) {
                *gj += g_eta * xij;
            }
            d_lnsig += wi * d_ls;
        }
        grad[px..px + nc].copy_from_slice(&d_cuts);
        if self.has_lnsig_e() {
            grad[px + nc] = d_lnsig;
        }
        Some((ll, grad))
    }
}

struct MeGlmFixedProb<'a> {
    data: &'a MeGlmData,
}

impl MlProblem for MeGlmFixedProb<'_> {
    fn dim(&self) -> usize {
        self.data.px + self.data.n_cuts() + usize::from(self.data.has_lnsig_e())
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        self.data.fixed_only_ll(b)
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let px = self.data.px;
        let nc = self.data.n_cuts();
        let has_ls = self.data.has_lnsig_e();
        let p = self.dim();
        let ls_idx = px + nc;
        let cuts = &b[px..px + nc];
        for k in 1..nc {
            if cuts[k] <= cuts[k - 1] {
                return MlDerivs {
                    ll: f64::NEG_INFINITY,
                    grad: vec![0.0; p],
                    neg_h: vec![0.0; p * p],
                };
            }
        }
        let lnsig_e = if has_ls {
            let v = b[ls_idx];
            if !v.is_finite() || v.abs() > 25.0 {
                return MlDerivs {
                    ll: f64::NEG_INFINITY,
                    grad: vec![0.0; p],
                    neg_h: vec![0.0; p * p],
                };
            }
            v
        } else {
            0.0
        };
        let mut ll = 0.0;
        let mut grad = vec![0.0; p];
        let mut neg_h = vec![0.0; p * p];
        let threads = self.data.shares.threads();
        let own = |i: usize| {
            let xrow = &self.data.x_mat[i * px..(i + 1) * px];
            let mut eta = self.data.off[i];
            for j in 0..px {
                eta += xrow[j] * b[j];
            }
            let od = self.data.obs_full_derivs2(i, eta, cuts, lnsig_e, false);
            od.ll.is_finite().then_some(od)
        };
        let mut add = |i: usize, od: ObsFullDerivs2, neg_h: &mut [f64]| {
            let xrow = &self.data.x_mat[i * px..(i + 1) * px];
            let wi = self.data.w[i];
            ll += wi * od.ll;
            let ge = wi * od.d_eta;
            let nh_ee = -wi * od.h_eta_eta;
            let c_hi_idx = if od.c_hi != usize::MAX {
                let ci = px + od.c_hi;
                grad[ci] += wi * od.d_hi;
                neg_h[ci * p + ci] -= wi * od.h_hihi;
                ci
            } else {
                usize::MAX
            };
            let c_lo_idx = if od.c_lo != usize::MAX {
                let ci = px + od.c_lo;
                grad[ci] += wi * od.d_lo;
                neg_h[ci * p + ci] -= wi * od.h_lolo;
                ci
            } else {
                usize::MAX
            };
            if c_hi_idx != usize::MAX && c_lo_idx != usize::MAX {
                neg_h[c_lo_idx * p + c_hi_idx] -= wi * od.h_hilo;
            }
            let nh_ech = -wi * od.h_hi_eta;
            let nh_ecl = -wi * od.h_lo_eta;
            let nh_el = if has_ls {
                grad[ls_idx] += wi * od.d_ls;
                neg_h[ls_idx * p + ls_idx] -= wi * od.h_lsls;
                -wi * od.h_eta_ls
            } else {
                0.0
            };
            for a in 0..px {
                let xa = xrow[a];
                if xa == 0.0 {
                    continue;
                }
                grad[a] += ge * xa;
                let row_off = a * p;
                if c_hi_idx != usize::MAX {
                    neg_h[row_off + c_hi_idx] += nh_ech * xa;
                }
                if c_lo_idx != usize::MAX {
                    neg_h[row_off + c_lo_idx] += nh_ecl * xa;
                }
                if has_ls {
                    neg_h[row_off + ls_idx] += nh_el * xa;
                }
            }
            (nh_ee, xrow)
        };
        let mut done = 0;
        let all = PanelShares::rows(threads, self.data.n).for_each_group(
            |share| share.map(own).collect::<Option<Vec<_>>>(),
            |rows| {
                let mut terms = Outers::new(threads, px, p, Cells::Upper);
                for od in rows.into_iter().flatten() {
                    let (f, xrow) = add(done, od, &mut neg_h);
                    terms.push(&mut neg_h, f, xrow);
                    done += 1;
                }
                terms.finish(&mut neg_h);
            },
        );
        if all.is_none() {
            return MlDerivs {
                ll: f64::NEG_INFINITY,
                grad: vec![0.0; p],
                neg_h: vec![0.0; p * p],
            };
        }
        for a in 0..p {
            for j in (a + 1)..p {
                neg_h[j * p + a] = neg_h[a * p + j];
            }
        }
        MlDerivs { ll, grad, neg_h }
    }
}

/// Direct symmetric central 2nd-difference `(grad, neg_h)` from a scalar log-likelihood callback
/// (2p^2 evaluations instead of 4p^2 nested FD-of-FD, with clean 2nd-order step `h2`).
fn fd_grad_and_neg_hessian(
    b: &[f64],
    ll0: f64,
    eval_ll: impl Fn(&[f64]) -> f64,
) -> (Vec<f64>, Vec<f64>) {
    let p = b.len();
    let mut grad = vec![0.0; p];
    let mut neg_h = vec![0.0; p * p];
    let h_g = |x: f64| 1e-5 * x.abs().max(1.0);
    let h_h = |x: f64| 1e-4 * x.abs().max(1.0);
    let mut bp = b.to_vec();
    let mut bm = b.to_vec();
    for j in 0..p {
        let hg = h_g(b[j]);
        bp[j] = b[j] + hg;
        bm[j] = b[j] - hg;
        let lp = eval_ll(&bp);
        let lm = eval_ll(&bm);
        bp[j] = b[j];
        bm[j] = b[j];
        if lp.is_finite() && lm.is_finite() {
            grad[j] = (lp - lm) / (2.0 * hg);
        }
        let hh = h_h(b[j]);
        bp[j] = b[j] + hh;
        bm[j] = b[j] - hh;
        let lp2 = eval_ll(&bp);
        let lm2 = eval_ll(&bm);
        bp[j] = b[j];
        bm[j] = b[j];
        if lp2.is_finite() && lm2.is_finite() {
            neg_h[j * p + j] = -(lp2 - 2.0 * ll0 + lm2) / (hh * hh);
        }
    }
    for i in 0..p {
        let hi = h_h(b[i]);
        for j in (i + 1)..p {
            let hj = h_h(b[j]);
            let mut bpp = b.to_vec();
            bpp[i] += hi;
            bpp[j] += hj;
            let mut bpm = b.to_vec();
            bpm[i] += hi;
            bpm[j] -= hj;
            let mut bmp = b.to_vec();
            bmp[i] -= hi;
            bmp[j] += hj;
            let mut bmm = b.to_vec();
            bmm[i] -= hi;
            bmm[j] -= hj;
            let (lpp, lpm, lmp, lmm) = (eval_ll(&bpp), eval_ll(&bpm), eval_ll(&bmp), eval_ll(&bmm));
            if lpp.is_finite() && lpm.is_finite() && lmp.is_finite() && lmm.is_finite() {
                let val = -(lpp - lpm - lmp + lmm) / (4.0 * hi * hj);
                neg_h[i * p + j] = val;
                neg_h[j * p + i] = val;
            }
        }
    }
    symmetrize(&mut neg_h, p);
    (grad, neg_h)
}

struct MeGlmMl<'a> {
    data: &'a MeGlmData,
}

impl MlProblem for MeGlmMl<'_> {
    fn dim(&self) -> usize {
        self.data.dim()
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        self.data
            .cluster_lls(b)
            .map_or(f64::NEG_INFINITY, |v| v.iter().sum())
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let p = self.dim();
        let ll = self.loglik(b);
        if !ll.is_finite() {
            return MlDerivs {
                ll: f64::NEG_INFINITY,
                grad: vec![0.0; p],
                neg_h: vec![0.0; p * p],
            };
        }
        if self.data.hierarchy.crossed
            && let Some((ll, grad)) = self.data.crossed_ll_and_grad(b)
        {
            let neg_h = self.data.shares.neg_hessian(b, |x| {
                self.data
                    .crossed_ll_and_grad(x)
                    .map_or_else(|| vec![0.0; p], |t| t.1)
            });
            return MlDerivs { ll, grad, neg_h };
        }
        // Fast exact 1-pass analytic gradient + Hessian for 1D `mvaghermite` / `ghermite`
        if self.data.is_1d_mvagh()
            && let Some((ll_a, grad, neg_h, _)) = self.data.eval_1d_ll_grad_neg_h(b)
            && ll_a.is_finite()
        {
            return MlDerivs {
                ll: ll_a,
                grad,
                neg_h,
            };
        }
        // For multi-D / nested `mvaghermite` / `ghermite`, compute the exact analytic tree
        // gradient (holding converged `TreeAdapt` grids frozen for `mvaghermite`) and differentiate
        // the analytic gradient once (`2p` evaluations instead of `2p^2`, ~6 orders of magnitude
        // lower Hessian noise on separated groups). `mcaghermite` (`xtmelogit`) and `laplace`
        // keep full objective finite differences since their 1-pass mode adaptation varies with `b`.
        if matches!(
            self.data.intmethod,
            MeIntMethod::Mvaghermite | MeIntMethod::Ghermite
        ) {
            let g0 = self.data.hierarchy.top_clusters.len();
            let adapts_opt = if self.data.intmethod == MeIntMethod::Ghermite {
                Some(Arc::new((Vec::new(), vec![None; g0])))
            } else {
                self.data.cluster_lls_and_adapts(b)
            };
            if let Some(found) = adapts_opt
                && let Some((ll0, grad)) = self.data.total_tree_ll_and_grad_with_adapts(b, &found.1)
            {
                let grad_fn = |x: &[f64]| -> Vec<f64> {
                    self.data
                        .total_tree_ll_and_grad_with_adapts(x, &found.1)
                        .map_or_else(|| vec![0.0; p], |t| t.1)
                };
                let neg_h = self.data.shares.neg_hessian(b, grad_fn);
                return MlDerivs {
                    ll: ll0,
                    grad,
                    neg_h,
                };
            }
        }
        let (grad, neg_h) = fd_grad_and_neg_hessian(b, ll, |x| self.loglik(x));
        MlDerivs { ll, grad, neg_h }
    }
}

/// Format Stata's nested random-effects level label (`gid` at level 0, `gid>sid` at level 1, ...).
fn meglm_level_label(levels: &[ParsedReLevel], l: usize) -> String {
    re_group_vars(levels, l).join(">")
}

/// Transform unconstrained `(beta, cuts, theta_re, [lnsig_e])` into Stata 19.5 `meglm` variance
/// parameterization (`var(x[grp])`, `cov(x[grp],y[grp])`, `var(e.dep)`) and return
/// `(b_stata, jacobian_row_major (p_out x p_unc), p_out, aux_stripes)`.
///
/// For constrained `cov(identity)` and `cov(exchangeable)`, Stata publishes all `q` variance
/// columns (and all `q*(q-1)/2` covariance columns for exchangeable), producing a rectangular
/// Jacobian `p_out >= p_unc` whose delta-method covariance `J V_unc J'` has exact Stata shape.
fn meglm_transform_to_stata(
    data: &MeGlmData,
    levels: &[ParsedReLevel],
    depvar: &str,
    b_unc: &[f64],
) -> (Vec<f64>, Vec<f64>, usize, Vec<FittedColumnSpec>) {
    let p_unc = b_unc.len();
    let px = data.px;
    let nc = data.n_cuts();

    let mut b_st: Vec<f64> = Vec::with_capacity(p_unc + 4);
    let mut jac_rows: Vec<Vec<f64>> = Vec::with_capacity(p_unc + 4);
    for i in 0..(px + nc) {
        b_st.push(b_unc[i]);
        let mut row = vec![0.0; p_unc];
        row[i] = 1.0;
        jac_rows.push(row);
    }

    let mut aux_stripes = Vec::new();
    for k in 1..=nc {
        aux_stripes.push(aux_column_spec("/", &format!("cut{k}")));
    }

    if let Some([_, name]) = data.family.dispersion() {
        b_st.push(b_unc[p_unc - 1]);
        let mut row = vec![0.0; p_unc];
        row[p_unc - 1] = 1.0;
        jac_rows.push(row);
        aux_stripes.push(aux_column_spec("/", name));
    }

    let mut off = px + nc;
    for (l, ld) in data.level_designs.iter().enumerate() {
        let lvl_label = meglm_level_label(levels, l);
        let names: Vec<String> = ld
            .re_var_names
            .iter()
            .map(|n| shown_effect_name(n))
            .collect();
        let q = ld.q;
        match ld.cov {
            ReCovType::Independent => {
                for k in 0..q {
                    let var = (2.0 * b_unc[off + k]).exp();
                    b_st.push(var);
                    let mut row = vec![0.0; p_unc];
                    row[off + k] = 2.0 * var;
                    jac_rows.push(row);
                    aux_stripes.push(aux_column_spec(
                        "/",
                        &format!("var({}[{lvl_label}])", names[k]),
                    ));
                }
                off += q;
            }
            ReCovType::Identity => {
                if q > 0 {
                    let var = (2.0 * b_unc[off]).exp();
                    for name in names.iter().take(q) {
                        b_st.push(var);
                        let mut row = vec![0.0; p_unc];
                        row[off] = 2.0 * var;
                        jac_rows.push(row);
                        let column = format!("var({name}[{lvl_label}])");
                        aux_stripes.push(aux_column_spec("/", &column));
                    }
                    off += 1;
                }
            }
            ReCovType::Exchangeable => {
                if q > 0 {
                    let var = (2.0 * b_unc[off]).exp();
                    for name in names.iter().take(q) {
                        b_st.push(var);
                        let mut row = vec![0.0; p_unc];
                        row[off] = 2.0 * var;
                        jac_rows.push(row);
                        let column = format!("var({name}[{lvl_label}])");
                        aux_stripes.push(aux_column_spec("/", &column));
                    }
                    if q > 1 {
                        let rho = b_unc[off + 1].tanh();
                        let cov = var * rho;
                        let d_off = 2.0 * cov;
                        let d_atr = var * (1.0 - rho * rho);
                        for i in 0..q {
                            for j in (i + 1)..q {
                                b_st.push(cov);
                                let mut row = vec![0.0; p_unc];
                                row[off] = d_off;
                                row[off + 1] = d_atr;
                                jac_rows.push(row);
                                aux_stripes.push(aux_column_spec(
                                    "/",
                                    &format!(
                                        "cov({}[{lvl_label}],{}[{lvl_label}])",
                                        names[i], names[j]
                                    ),
                                ));
                            }
                        }
                        off += 2;
                    } else {
                        off += 1;
                    }
                }
            }
            ReCovType::Unstructured => {
                let mut sds = Vec::with_capacity(q);
                for k in 0..q {
                    let s = b_unc[off + k].exp();
                    let var = s * s;
                    sds.push(s);
                    b_st.push(var);
                    let mut row = vec![0.0; p_unc];
                    row[off + k] = 2.0 * var;
                    jac_rows.push(row);
                    aux_stripes.push(aux_column_spec(
                        "/",
                        &format!("var({}[{lvl_label}])", names[k]),
                    ));
                }
                let mut c_idx = off + q;
                for i in 0..q {
                    for j in (i + 1)..q {
                        let rho = b_unc[c_idx].tanh();
                        let cov = sds[i] * sds[j] * rho;
                        b_st.push(cov);
                        let mut row = vec![0.0; p_unc];
                        row[off + i] = cov;
                        row[off + j] = cov;
                        row[c_idx] = sds[i] * sds[j] * (1.0 - rho * rho);
                        jac_rows.push(row);
                        aux_stripes.push(aux_column_spec(
                            "/",
                            &format!("cov({}[{lvl_label}],{}[{lvl_label}])", names[i], names[j]),
                        ));
                        c_idx += 1;
                    }
                }
                off += ld.cov.n_params(q);
            }
        }
    }

    if data.family == MeFamily::Tobit {
        let var_e = (2.0 * b_unc[off]).exp();
        b_st.push(var_e);
        let mut row = vec![0.0; p_unc];
        row[off] = 2.0 * var_e;
        jac_rows.push(row);
        aux_stripes.push(aux_column_spec("/", &format!("var(e.{depvar})")));
    }

    let p_out = b_st.len();
    let mut jac = Vec::with_capacity(p_out * p_unc);
    for row in jac_rows {
        jac.extend_from_slice(&row);
    }
    (b_st, jac, p_out, aux_stripes)
}

/// The fixed part with the base levels that `melogit` and its relatives add to single levels.
///
/// Black-box Stata 19.5: `2.f 3.f` without a mark has the lowest level in the sample that it does
/// not name as the base, so that each named level has its coefficient. (`logit` and `mixed` make
/// the lowest named level the base, and so does a list that names every level in the sample.)
/// `i.f` in the same list changes nothing. If an interaction has `f` in any form (`L.f`), or an
/// `i.` term in another form, the base is the lowest level in the sample, named or not. Without
/// one, `2.L.f 3.L.f` gets no base; single levels of `f` and `L.f` in one list have no rule that is
/// known, and get none here. A level that `fvset base` names is the base of every form, beside a
/// single `2.f` too. One `2o.f` omits the level however often the list names it.
pub(super) fn with_own_bases(
    dataset: &StataDataset,
    fixed: &ParsedTermList,
    spec: &FittedDesignSpec,
) -> Option<ParsedTermList> {
    let single = |term: &InteractionTerm| match &term.atoms[..] {
        [FactorAtom::SingleLevel { var, level, .. }] => Some((var.clone(), *level)),
        _ => None,
    };
    let has_mark =
        |atom: &FactorAtom| matches!(atom, FactorAtom::SingleLevel { omitted, .. } if *omitted);
    let marked = fixed
        .terms
        .iter()
        .filter(|term| term.atoms.iter().all(has_mark));
    let marked: Vec<_> = marked.filter_map(single).collect();
    let mut terms = fixed.clone();
    for term in &mut terms.terms {
        if single(term).is_some_and(|level| marked.contains(&level))
            && let FactorAtom::SingleLevel {
                base: false,
                omitted,
                ..
            } = &mut term.atoms[0]
        {
            *omitted = true;
        }
    }
    for (var, listed) in main_levels(fixed) {
        let bare = |name: &str| name.rsplit('.').next().unwrap_or_default().to_owned();
        let mut has_all_levels = false;
        let mut has_other_form = var.contains('.');
        for term in &fixed.terms {
            let mut atoms = term.atoms.iter().filter(|atom| atom.is_factor());
            let is_main = single(term).is_some();
            if let Some(atom) = atoms.find(|atom| bare(atom.var_name()) == bare(var)) {
                let is_other = atom.var_name() != var;
                has_all_levels |= !is_main && (is_other || term.atoms.len() > 1);
                has_other_form |= is_other;
            }
        }
        let set = dataset.characteristic(&bare(var), "_fv_base");
        let mut levels = spec.factor_levels[var].iter();
        let base = match set {
            Some(set) => set.parse().ok(),
            None if listed.len() < 2 => None,
            None if has_all_levels => levels.next().copied(),
            None if has_other_form => None,
            None => levels.find(|level| !listed.contains(level)).copied(),
        };
        if let Some(level) = base
            && named_base(&fixed.terms, var).is_none()
        {
            let is_main = |term: &InteractionTerm, only: Option<i64>| {
                single(term).is_some_and(|(v, l)| v == var && only.is_none_or(|only| only == l))
            };
            let base = InteractionTerm::new(vec![FactorAtom::SingleLevel {
                var: var.to_owned(),
                level,
                base: true,
                base_none: false,
                omitted: false,
            }]);
            let mut mains = terms.terms.iter();
            if let Some(named) = mains.position(|term| is_main(term, Some(level))) {
                terms.terms[named] = base;
            } else {
                let first = terms.terms.iter().position(|term| is_main(term, None));
                terms.terms.insert(first?, base);
            }
        }
    }
    (terms != *fixed).then_some(terms)
}

/// Execute `melogit` (`xtmelogit`), `meologit`, `meoprobit`, `metobit`, or `mepoisson`.
pub fn exec_meglm(
    session: &mut StataSession,
    family: MeFamily,
    invoked_cmd: &str,
    rest: &str,
) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| {
        exec_meglm_inner(session, family, invoked_cmd, rest)
    })
}

fn exec_meglm_inner(
    session: &mut StataSession,
    mut family: MeFamily,
    invoked_cmd: &str,
    rest: &str,
) -> Result<(), SessionError> {
    let mut parsed = parse_mixed_syntax(session, rest, true)?;
    if parsed.levels.iter().any(|l| l.pweight_expr.is_some()) {
        return Err(SessionError::not_implemented(format!(
            "{invoked_cmd}: level-specific pweight() is not yet implemented"
        )));
    }
    resolve_factor_levels(session, &mut parsed.levels)?;
    let is_xtmelogit = invoked_cmd == "xtmelogit";
    let mut metric = MetricOptions::default();
    if is_xtmelogit {
        resolve_factor_covariances(invoked_cmd, &mut parsed.levels)?;
    }
    for lvl in parsed.levels.iter_mut().filter(|l| l.factor_var.is_some()) {
        lvl.cov = ReCovType::Identity;
    }
    let has_factor_level = parsed.levels.iter().any(|l| l.factor_var.is_some());
    let crossed = levels_are_crossed(&parsed.levels);
    let mut include_constant = !matches!(family, MeFamily::OLogit | MeFamily::OProbit);
    let mut intpoints_opt: Option<usize> = None;
    let mut intmethod_opt: Option<MeIntMethod> = None;
    let mut laplace_flag = false;
    let mut offset_var: Option<String> = None;
    let mut exposure_var: Option<String> = None;
    let mut ll_opt = LimitOption::None;
    let mut ul_opt = LimitOption::None;
    let mut vce_builder = VceOptionBuilder::default();
    let mut technique = Technique::default();
    let mut max_iter = 300usize;
    let mut explicit_iterate = false;
    let mut levels = LevelOptions::default();
    let mut display = DisplayOptions::default();
    let mut has_dispersion = false;

    for OptionToken { name, arg, .. } in split_option_tokens(&parsed.fixed_opts) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "noconstant", 3) && arg.is_none() {
            include_constant = false;
        } else if abbrev(&lower, "offset", 3) {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("offset() requires a variable"))?;
            offset_var = Some(crate::estimation::heavy_math::resolve_single_var(
                session, v,
            ));
        } else if abbrev(&lower, "exposure", 3) && family.counts() {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("exposure() requires a variable"))?;
            exposure_var = Some(crate::estimation::heavy_math::resolve_single_var(
                session, v,
            ));
        } else if abbrev(&lower, "technique", 4) {
            technique.set(arg.as_deref())?;
        } else if is_ignorable_ml_option(&lower) {
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    for OptionToken { name, arg, .. } in split_option_tokens(&parsed.global_opts) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "intpoints", 4) {
            let raw = arg.as_deref().unwrap_or("").trim();
            let v: usize = raw
                .parse()
                .map_err(|_| SessionError::runtime(198, format!("intpoints({raw}) invalid")))?;
            if !(1..=195).contains(&v) {
                return Err(SessionError::runtime(
                    198,
                    format!("intpoints({raw}) out of range"),
                ));
            }
            intpoints_opt = Some(v);
        } else if abbrev(&lower, "intmethod", 4) {
            let m = arg.as_deref().unwrap_or("").trim().to_ascii_lowercase();
            if abbrev(&m, "laplace", 3) {
                intmethod_opt = Some(MeIntMethod::Laplace);
            } else if abbrev(&m, "mvaghermite", 4) {
                intmethod_opt = Some(MeIntMethod::Mvaghermite);
            } else if abbrev(&m, "mcaghermite", 4) {
                intmethod_opt = Some(MeIntMethod::Mcaghermite);
            } else if abbrev(&m, "ghermite", 4) {
                intmethod_opt = Some(MeIntMethod::Ghermite);
            } else {
                return Err(SessionError::runtime(
                    198,
                    format!("intmethod({m}) not allowed"),
                ));
            }
        } else if abbrev(&lower, "laplace", 3) && arg.is_none() {
            laplace_flag = true;
        } else if abbrev(&lower, "noconstant", 3)
            && arg.is_none()
            && parsed.levels.is_empty()
            && !matches!(family, MeFamily::OLogit | MeFamily::OProbit)
        {
            include_constant = false;
        } else if arg.is_none()
            && ((lower == "or" && matches!(family, MeFamily::Logit | MeFamily::OLogit))
                || (lower == "irr" && family.counts()))
        {
            display.eform = true;
        } else if abbrev(&lower, "dispersion", 1) && family.dispersion().is_some() {
            if std::mem::replace(&mut has_dispersion, true) {
                let message = "option dispersion() not allowed twice";
                return Err(SessionError::runtime(198, message));
            }
            family = match arg.as_deref().map(str::trim) {
                Some(mean) if "mean".starts_with(mean) => MeFamily::NbMean,
                Some(constant) if "constant".starts_with(constant) => MeFamily::NbConstant,
                _ => return Err(SessionError::runtime(198, "option dispersion() invalid")),
            };
        } else if lower == "ll" && family == MeFamily::Tobit {
            ll_opt.read(session, "ll", arg.as_deref())?;
        } else if lower == "ul" && family == MeFamily::Tobit {
            ul_opt.read(session, "ul", arg.as_deref())?;
        } else if abbrev(&lower, "offset", 3) {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("offset() requires a variable"))?;
            offset_var = Some(crate::estimation::heavy_math::resolve_single_var(
                session, v,
            ));
        } else if abbrev(&lower, "exposure", 3) && family.counts() {
            let v = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("exposure() requires a variable"))?;
            exposure_var = Some(crate::estimation::heavy_math::resolve_single_var(
                session, v,
            ));
        } else if lower == "vce" {
            vce_builder.set_vce(crate::estimation::ml_common::parse_vce(
                arg.as_deref().unwrap_or(""),
            )?)?;
        } else if abbrev(&lower, "robust", 1) && arg.is_none() {
            vce_builder.set_robust()?;
        } else if abbrev(&lower, "cluster", 2) {
            let c = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("cluster() requires a variable"))?;
            vce_builder.set_cluster(crate::estimation::heavy_math::resolve_single_var(
                session, c,
            ))?;
        } else if abbrev(&lower, "iterate", 4) {
            max_iter = parse_iterate(arg.as_deref())?;
            explicit_iterate = true;
        } else if is_level_option(&lower) {
            levels.0.push(arg);
        } else if let Some(dopt) = abbreviated_display_option(&lower) {
            display.set(dopt);
        } else if abbrev(&lower, "constraints", 1) {
            return Err(SessionError::not_implemented(format!(
                "{invoked_cmd}: constraints() is not yet implemented"
            )));
        } else if abbrev(&lower, "technique", 4) {
            technique.set(arg.as_deref())?;
        } else if is_ignorable_ml_option(&lower)
            || lower == "nolrtest"
            || lower == "noheader"
            || lower == "notable"
            || lower == "nogroup"
            || lower == "eform"
            || lower == "from"
            || abbrev(&lower, "startvalues", 6)
            || abbrev(&lower, "startgrid", 6)
            || is_xtmelogit && metric.take(&name, arg.as_deref())
        {
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    MlTolerances::from_options(&format!("{} {}", parsed.fixed_opts, parsed.global_opts))?;
    if offset_var.is_some() && exposure_var.is_some() {
        return Err(SessionError::runtime(
            198,
            "options offset() and exposure() may not be combined",
        ));
    }

    if laplace_flag && !is_xtmelogit {
        return Err(SessionError::runtime(198, "option laplace not allowed"));
    }
    let level = crate::runtime::ado_spine::confidence_level(session);
    let level = levels.resolve(level, !is_xtmelogit)?;
    if is_xtmelogit && intmethod_opt.is_some() {
        return Err(SessionError::runtime(198, "option intmethod() not allowed"));
    }
    let (intmethod, n_quad) = if is_xtmelogit {
        if laplace_flag {
            if let Some(k) = intpoints_opt
                && k != 1
            {
                return Err(SessionError::runtime(
                    198,
                    "intpoints() not allowed with laplace",
                ));
            }
            (MeIntMethod::Laplace, 1)
        } else if intpoints_opt == Some(1) || (has_factor_level && intpoints_opt.is_none()) {
            (MeIntMethod::Laplace, 1)
        } else {
            (MeIntMethod::Mcaghermite, intpoints_opt.unwrap_or(7))
        }
    } else {
        match (intmethod_opt, intpoints_opt) {
            (Some(MeIntMethod::Laplace), Some(k)) if k != 1 => {
                return Err(SessionError::runtime(
                    198,
                    "intpoints() not allowed with intmethod(laplace)",
                ));
            }
            (Some(MeIntMethod::Laplace), _) => (MeIntMethod::Laplace, 1),
            (None, None) if crossed => (MeIntMethod::Laplace, 1),
            (_, Some(1)) => {
                return Err(SessionError::runtime(
                    198,
                    "intpoints(1) not allowed; use intmethod(laplace)",
                ));
            }
            (m, k) => (m.unwrap_or(MeIntMethod::Mvaghermite), k.unwrap_or(7)),
        }
    };

    if crossed && intmethod != MeIntMethod::Laplace {
        return Err(SessionError::not_implemented(format!(
            "{invoked_cmd}: crossed random effects need the Laplace approximation"
        )));
    }
    if has_factor_level && !is_xtmelogit {
        let levels = &parsed.levels;
        let is_level = |var: &String| levels.iter().any(|lvl| lvl.level_var == *var);
        if levels.iter().skip(1).any(|lvl| lvl.level_var == "_all") && levels[0].level_var != "_all"
        {
            return Err(SessionError::runtime(
                198,
                "level _all must come before the other levels",
            ));
        }
        if levels
            .iter()
            .filter_map(|lvl| lvl.factor_var.as_ref())
            .any(is_level)
        {
            return Err(SessionError::runtime(
                198,
                "variable specified both as a level and in R.varname",
            ));
        }
    }

    if parsed.fixed_main.trim().is_empty() && parsed.levels.is_empty() {
        let (exp_cmd, exp_cmd2) = if is_xtmelogit {
            ("xtmelogit", None)
        } else if invoked_cmd == "meglm" {
            ("meglm", None)
        } else {
            ("meglm", Some(invoked_cmd))
        };
        return try_replay_me(session, exp_cmd, exp_cmd2, level, display, false, [true; 2]);
    }

    // Reject explicitly empty random-effects equations (`|| grp:, noconstant`), matching Stata r(198),
    // and reject `if` / `in` / `[weight]` placed inside `me*` random-effects equations with r(101).
    for lvl in &parsed.levels {
        if lvl.re_rhs_raw.trim().is_empty() && lvl.noconstant {
            return Err(SessionError::runtime(
                198,
                format!(
                    "random-effects equation for {} has no variables",
                    lvl.level_var
                ),
            ));
        }
        let (re_no_wt, re_wt) =
            extract_weight_clause_with_default(&lvl.re_rhs_raw, WeightKind::Frequency)?;
        let (_, re_if, re_in) = extract_if_in(&re_no_wt)?;
        if re_wt.is_some() || re_if.is_some() || re_in.is_some() {
            return Err(SessionError::runtime(
                101,
                "if, in, and weights not allowed in random-effects equation",
            ));
        }
    }

    let vce_opt = vce_builder.finish(|| VceSpec::Robust, VceSpec::Cluster);
    if let Some(ref v) = vce_opt {
        validate_ml_vce(v)?;
        if is_xtmelogit && !matches!(v, VceSpec::Oim | VceSpec::Unadjusted) {
            return Err(SessionError::runtime(
                198,
                format!("vce({}) not allowed", v.stata_name()),
            ));
        }
    }
    let (body, weight) =
        extract_weight_clause_with_default(&parsed.fixed_main, WeightKind::Frequency)?;
    if let Some(ref w_clause) = weight
        && w_clause.kind == WeightKind::Analytic
    {
        return Err(SessionError::runtime(101, "aweight not allowed"));
    }
    let w_kind = weight.as_ref().map(|w| w.kind);
    if technique.name().contains("bhhh") {
        if is_xtmelogit {
            return Err(SessionError::runtime(198, "technique(bhhh) not allowed"));
        }
        // Black-box Stata 19.5: `bhhh` fails with frequency weights and random effects.
        if w_kind == Some(WeightKind::Frequency) && !parsed.levels.is_empty() {
            return Err(SessionError::runtime(3200, "technique(bhhh) with fweights"));
        }
    }
    if matches!(family, MeFamily::OLogit | MeFamily::OProbit) && technique.vce(None, None).is_some()
    {
        // Black-box Stata 19.5: `bhhh` stops here before the maximum.
        return Err(SessionError::not_implemented(format!(
            "{invoked_cmd}, technique(bhhh)"
        )));
    }
    let vce = resolve_ml_vce(technique.vce(vce_opt, w_kind), w_kind)?;
    if crossed && (w_kind.is_some() || !matches!(vce, VceSpec::Oim | VceSpec::Unadjusted)) {
        return Err(SessionError::runtime(
            198,
            "weights and robust variances not allowed with crossed random effects",
        ));
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body)?;
    let varlist = varlist_raw.trim();
    if varlist.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let (dep_raw, fe_rhs_raw) = match varlist.split_once(char::is_whitespace) {
        Some((d, r)) => (d, r.trim()),
        None => (varlist, ""),
    };
    let depvar = crate::estimation::heavy_math::resolve_single_var(session, dep_raw);
    let fe_exp_str = expand_plain_wildcards(session.dataset(), fe_rhs_raw)?;
    let parsed_fe = parse_factor_varlist(&fe_exp_str)?;

    let mut parsed_res = Vec::with_capacity(parsed.levels.len());
    let mut req_num = vec![depvar.clone()];
    req_num.extend(parsed_fe.referenced_variables());
    if let Some(ref ov) = offset_var {
        req_num.push(ov.clone());
    }
    if let Some(ref ev) = exposure_var {
        req_num.push(ev.clone());
    }
    let mut req_any = Vec::new();
    for lvl in &parsed.levels {
        if lvl.level_var != "_all" {
            req_any.push(lvl.level_var.clone());
        }
        req_any.extend(lvl.factor_var.clone());
        let re_str = expand_plain_wildcards(session.dataset(), &lvl.re_rhs_raw)?;
        let pr = parse_factor_varlist(&re_str)?;
        req_num.extend(pr.referenced_variables());
        parsed_res.push(pr);
    }
    if let VceSpec::Cluster(ref cv) = vce {
        req_any.push(cv.clone());
    }

    materialize_ts_columns(session, &req_num)?;
    let sample = build_estimation_sample(
        session,
        &SampleRoleSpec {
            if_expr: if_expr.clone(),
            in_range: in_range.clone(),
            required_numeric_vars: req_num,
            required_any_type_vars: req_any,
            weight: weight.clone(),
        },
    )?;
    let n_init = sample.n_kept();
    if n_init == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let w_init = sample
        .weights()
        .map_or_else(|| vec![1.0; n_init], <[f64]>::to_vec);
    let y_init_raw = extract_numeric_vec(session.dataset(), &depvar, sample.kept_rows())?;
    let off_init = if let Some(ref ov) = offset_var {
        kept_values(session, ov, &sample)?
    } else if let Some(ref ev) = exposure_var {
        let vals = kept_values(session, ev, &sample)?;
        if vals.iter().any(|&v| v <= 0.0) {
            return Err(SessionError::runtime(
                459,
                format!("exposure variable {ev} must be strictly positive"),
            ));
        }
        vals.into_iter().map(f64::ln).collect()
    } else {
        vec![0.0; n_init]
    };

    let expand = |terms: &ParsedTermList| {
        expand_design_matrix(session.dataset(), &sample, terms, &depvar, include_constant)
    };
    let mut fe_exp = expand(&parsed_fe)?;
    if !is_xtmelogit
        && let Some(terms) = with_own_bases(session.dataset(), &parsed_fe, &fe_exp.spec)
    {
        fe_exp = expand(&terms)?;
    }

    // For `melogit`, screen perfect predictors (including factor base levels) and complete
    // separation before collinearity screening and hierarchy construction. Stata's legacy
    // `xtmelogit` does NOT drop perfectly predicted rows.
    let mut kept_sample_idx: Vec<usize> = (0..n_init).collect();
    if family == MeFamily::Logit && !is_xtmelogit {
        let y01_init: Vec<f64> = y_init_raw
            .iter()
            .map(|&v| if v != 0.0 { 1.0 } else { 0.0 })
            .collect();
        screen_binary_separation(
            session.dataset(),
            sample.kept_rows(),
            &y01_init,
            &mut fe_exp,
            &mut kept_sample_idx,
        )?;
    }

    let is_ordered = matches!(family, MeFamily::OLogit | MeFamily::OProbit);
    let kept_fe = screen_collinear(&mut fe_exp, &kept_sample_idx, &w_init, is_ordered);
    let x_mat_orig = gather_x(&fe_exp, &kept_sample_idx, &kept_fe);
    let px = kept_fe.len();

    let n = kept_sample_idx.len();
    let kept_orig_rows: Vec<usize> = kept_sample_idx
        .iter()
        .map(|&si| sample.kept_rows()[si])
        .collect();
    let mut esample_mask = vec![false; session.dataset().n_obs()];
    for &orig_r in &kept_orig_rows {
        esample_mask[orig_r] = true;
    }
    let w: Vec<f64> = kept_sample_idx.iter().map(|&si| w_init[si]).collect();
    let mut off: Vec<f64> = kept_sample_idx.iter().map(|&si| off_init[si]).collect();
    let y_raw: Vec<f64> = kept_sample_idx.iter().map(|&si| y_init_raw[si]).collect();
    let all_rows: Vec<usize> = (0..n).collect();

    // Prepare family-specific outcomes on the surviving estimation sample
    let mut y = y_raw.clone();
    let mut y_cat = Vec::new();
    let mut cat_vals = Vec::new();
    let mut n_cats = 0usize;
    let mut censor = Vec::new();
    let mut n_unc = 0.0;
    let mut n_lc = 0.0;
    let mut n_rc = 0.0;
    let mut y_scale = 1.0_f64;
    let mut unc_w_sum = 0.0_f64;
    let mut censor_limits = None;

    match family {
        MeFamily::Logit => {
            for yi in &mut y {
                *yi = if *yi != 0.0 { 1.0 } else { 0.0 };
            }
        }
        MeFamily::Poisson | MeFamily::NbMean | MeFamily::NbConstant => {
            if y.iter().any(|&v| v < 0.0) {
                return Err(SessionError::runtime(
                    if family == MeFamily::Poisson {
                        459
                    } else {
                        198
                    },
                    format!("{depvar} must be greater than or equal to zero"),
                ));
            }
        }
        MeFamily::OLogit | MeFamily::OProbit => {
            let mut uniq: BTreeSet<u64> = BTreeSet::new();
            let mut vals: Vec<f64> = Vec::new();
            for &v in &y {
                let norm = if v == 0.0 { 0.0 } else { v };
                if uniq.insert(norm.to_bits()) {
                    vals.push(norm);
                }
            }
            vals.sort_by(|a, b| a.total_cmp(b));
            if vals.len() < 2 {
                return Err(SessionError::runtime(
                    148,
                    "outcome does not vary; remember: 0 = negative outcome, all other nonmissing values = positive outcome",
                ));
            }
            n_cats = vals.len();
            y_cat = y
                .iter()
                .map(|&v| {
                    let norm = if v == 0.0 { 0.0 } else { v };
                    vals.iter()
                        .position(|&u| u.to_bits() == norm.to_bits())
                        .unwrap_or(0)
                })
                .collect();
            cat_vals = vals;
        }
        MeFamily::Tobit => {
            let limits = CensorLimits::new(session, [&ll_opt, &ul_opt], &sample, || {
                // Black-box: rows without a regressor or a group are not in the fit, but they
                // count here.
                let spec = SampleRoleSpec {
                    if_expr: if_expr.clone(),
                    in_range: in_range.clone(),
                    required_numeric_vars: vec![depvar.clone()],
                    required_any_type_vars: Vec::new(),
                    weight: weight.clone(),
                };
                outcome_range(session, &depvar, &spec)
            })?;
            // Standardize Tobit outcome scale so `y`, `sigma_e`, and RE SDs stay O(1) even for
            // dollar-scale outcomes (`y ~ 2e4 .. 1e6+`). Exact log-likelihood Jacobian adjustment
            // `-unc_w_sum * ln(y_scale)` and parameter/VCE rescaling restore exact original units.
            let w_sum_y: f64 = w.iter().copied().sum::<f64>().max(1e-30);
            let mean_y: f64 = y.iter().zip(&w).map(|(&yi, &wi)| wi * yi).sum::<f64>() / w_sum_y;
            let var_y: f64 = y
                .iter()
                .zip(&w)
                .map(|(&yi, &wi)| wi * (yi - mean_y).powi(2))
                .sum::<f64>()
                / w_sum_y;
            let sd_y = var_y.sqrt();
            let rms_y =
                (y.iter().zip(&w).map(|(&yi, &wi)| wi * yi * yi).sum::<f64>() / w_sum_y).sqrt();
            y_scale = if sd_y.is_finite() && sd_y > 1e-12 {
                sd_y
            } else if rms_y.is_finite() && rms_y > 1e-12 {
                rms_y
            } else {
                1.0
            };

            censor.reserve(n);
            for (i, &yi) in y.iter().enumerate() {
                let wi = if w_kind == Some(WeightKind::Frequency) {
                    w[i]
                } else {
                    1.0
                };
                censor.push(match limits.side(i, yi).ok_or_else(infeasible)? {
                    TobitCensor::Left(l) => {
                        n_lc += wi;
                        TobitCensor::Left(l / y_scale)
                    }
                    TobitCensor::Right(u) => {
                        n_rc += wi;
                        TobitCensor::Right(u / y_scale)
                    }
                    TobitCensor::Uncensored => {
                        n_unc += wi;
                        unc_w_sum += w[i];
                        TobitCensor::Uncensored
                    }
                });
            }
            if n_unc == 0.0 && (n_lc == 0.0 || n_rc == 0.0) {
                return Err(infeasible());
            }
            censor_limits = Some(limits);
            if (y_scale - 1.0).abs() > 0.0 {
                for yi in &mut y {
                    *yi /= y_scale;
                }
                for oi in &mut off {
                    *oi /= y_scale;
                }
            }
        }
    }

    let x_has_const = kept_fe.last().is_some_and(|&c| {
        matches!(
            fe_exp.spec.columns[c].components.as_slice(),
            [FittedComponent::Constant]
        )
    });
    let (x_scale, x_mat) = QrDesignScale::fit(&x_mat_orig, &w, n, px, x_has_const, is_ordered);

    let hierarchy = if parsed.levels.is_empty() {
        if invoked_cmd == "xtmelogit" {
            return Err(SessionError::runtime(
                198,
                "xtmelogit: at least one random-effects level (`|| group:`) is required",
            ));
        }
        Hierarchy {
            top_clusters: Vec::new(),
            n_groups: Vec::new(),
            group_stats: Vec::new(),
            crossed: false,
        }
    } else {
        let fw = (w_kind == Some(WeightKind::Frequency)).then_some(w.as_slice());
        build_me_hierarchy(session, &parsed.levels, &kept_orig_rows, fw)?
    };
    let mut level_designs = Vec::with_capacity(parsed.levels.len());
    for (l, lvl) in parsed.levels.iter().enumerate() {
        let mut re_exp = expand_design_matrix(
            session.dataset(),
            &sample,
            &parsed_res[l],
            &lvl.level_var,
            !lvl.noconstant,
        )?;
        let kept_re = screen_collinear(&mut re_exp, &kept_sample_idx, &w_init, false);
        let z_mat = gather_x(&re_exp, &kept_sample_idx, &kept_re);
        let re_var_names: Vec<String> = kept_re
            .iter()
            .map(|&c| re_exp.spec.columns[c].stripe.1.clone())
            .collect();
        level_designs.push(MixedLevelDesign {
            cov: lvl.cov,
            z_mat,
            q: kept_re.len(),
            re_var_names,
        });
    }
    let z_transforms = scale_re_levels(&mut level_designs, &w, n);

    // Fail loudly (r(199)) rather than silently falling back to Laplace when a level's per-node
    // quadrature tensor product exceeds the supported grid cap (4096 points).
    if intmethod != MeIntMethod::Laplace {
        for ld in &level_designs {
            if ld.q > 0 && n_quad.checked_pow(ld.q as u32).is_none_or(|p| p > 4096) {
                return Err(SessionError::not_implemented(format!(
                    "{invoked_cmd}: quadrature grid {n_quad}^{} exceeds limit 4096; specify intmethod(laplace) or fewer intpoints()",
                    ld.q
                )));
            }
        }
    }

    let (gh_z, gh_lnw) = gauss_hermite_normal_log(n_quad);

    let threads = session.processors();
    // The gradient at a node has the coefficients, and for all else some more.
    let shares =
        MeGlmData::cluster_shares(threads, &hierarchy, &level_designs, n_quad, px + n_cats + 4);
    let mut me_data = MeGlmData {
        ln_factorials: MeGlmData::ln_factorials(family, &y),
        least_ln_dispersion: least_ln_dispersion(family, &y),
        shares,
        last: Mutex::default(),
        family,
        x_mat,
        y,
        y_cat,
        n_cats,
        censor,
        off,
        w,
        n,
        px,
        hierarchy,
        level_designs,
        n_quad,
        gh_z,
        gh_lnw,
        intmethod,
    };

    let cancel = session.cancel_token().clone();

    // Step 1: Fit fixed-only comparison model in standardized X coordinates
    let nc = me_data.n_cuts();
    let p_fix = px + nc + usize::from(me_data.has_lnsig_e());
    let mut b_fix0 = vec![0.0; p_fix];
    if matches!(family, MeFamily::OLogit | MeFamily::OProbit) {
        let mut cum = 0.0;
        let nf = n as f64;
        for c in 0..nc {
            let cnt = me_data.y_cat.iter().filter(|&&k| k == c).count() as f64;
            cum = (cum + cnt / nf).clamp(0.02, 0.98);
            b_fix0[px + c] = if family == MeFamily::OLogit {
                (cum / (1.0 - cum)).ln()
            } else {
                statrs::distribution::ContinuousCDF::inverse_cdf(
                    &statrs::distribution::Normal::new(0.0, 1.0).unwrap(),
                    cum,
                )
            };
        }
    } else if family == MeFamily::Tobit {
        if let Some(b_ols) = weighted_ols(&me_data.x_mat, &me_data.y, &me_data.w, n, px) {
            b_fix0[..px].copy_from_slice(&b_ols);
            let mut rss = 0.0;
            for i in 0..n {
                let pr: f64 = me_data.x_mat[i * px..(i + 1) * px]
                    .iter()
                    .zip(b_ols.iter())
                    .map(|(&x, &bj)| x * bj)
                    .sum();
                rss += (me_data.y[i] - pr).powi(2);
            }
            b_fix0[px] = 0.5 * (rss / (n as f64)).max(1e-4).ln();
        }
    } else if family.counts() {
        let mean_y = (me_data.y.iter().sum::<f64>() / (n as f64)).max(0.1);
        if x_has_const && px > 0 {
            b_fix0[px - 1] = mean_y.ln();
        }
    }

    let fix_prob = MeGlmFixedProb { data: &me_data };
    let fix_fit = maximize_damped(
        &fix_prob,
        b_fix0,
        if parsed.levels.is_empty() {
            max_iter
        } else {
            100
        },
        &cancel,
    )?;
    let ll_y_adj = if family == MeFamily::Tobit {
        unc_w_sum * y_scale.ln()
    } else {
        0.0
    };
    let ll_c = fix_fit.derivs.ll - ll_y_adj;

    // Step 2: Fit full mixed-effects model (or use fixed-only fit when 0 random-effects levels)
    let p_act = me_data.dim();
    let k_re = me_data.k_re();
    let mut below_nested_ind = false;
    let mut fit = if parsed.levels.is_empty() || k_re == 0 {
        fix_fit
    } else {
        let has_unstructured = me_data
            .level_designs
            .iter()
            .any(|ld| ld.cov == ReCovType::Unstructured && ld.q > 1);
        let build_me_b0 = |data: &MeGlmData| -> Vec<f64> {
            let dim = data.dim();
            let mut b0 = vec![0.0; dim];
            b0[..px + nc].copy_from_slice(&fix_fit.b[..px + nc]);
            let mut re_off = px + nc;
            for ld in &data.level_designs {
                let n_sd = match ld.cov {
                    ReCovType::Independent | ReCovType::Unstructured => ld.q,
                    ReCovType::Identity | ReCovType::Exchangeable => usize::from(ld.q > 0),
                };
                for k in 0..n_sd {
                    b0[re_off + k] = -0.5;
                }
                re_off += ld.cov.n_params(ld.q);
            }
            if data.has_lnsig_e() {
                b0[dim - 1] = fix_fit.b[px + nc];
            }
            b0
        };
        // For `cov(un)` models, warm-start from the strictly nested `cov(ind)` optimum on the same
        // standardized `Z` design so BFGS/Newton cannot land on a false optimum below `cov(ind)`.
        let nested_ind: Option<(f64, Vec<f64>)> = if has_unstructured && max_iter >= 10 {
            let orig_covs: Vec<ReCovType> = me_data.level_designs.iter().map(|ld| ld.cov).collect();
            for ld in &mut me_data.level_designs {
                if ld.cov == ReCovType::Unstructured && ld.q > 1 {
                    ld.cov = ReCovType::Independent;
                }
            }
            me_data.last = Mutex::default();
            let b_ind0 = build_me_b0(&me_data);
            let ind_res = me_data.maximize(b_ind0, max_iter.min(80), &cancel);
            for (ld, cov) in me_data.level_designs.iter_mut().zip(orig_covs) {
                ld.cov = cov;
            }
            me_data.last = Mutex::default();
            ind_res
                .ok()
                .filter(|f| f.derivs.ll.is_finite())
                .map(|f| (f.derivs.ll, f.b))
        } else {
            None
        };

        if me_data.is_1d_mvagh() || (!is_xtmelogit && me_data.is_1d_mcagh()) {
            let b0 = build_me_b0(&me_data);
            me_data.maximize_1d_mcagh(b0, max_iter, &cancel)?
        } else if let Some((ll_ind, ref b_ind)) = nested_ind {
            let embed_ind = |kick: f64| -> Vec<f64> {
                let mut out = vec![0.0; p_act];
                out[..px + nc].copy_from_slice(&b_ind[..px + nc]);
                let mut src_off = px + nc;
                let mut dst_off = px + nc;
                for ld in &me_data.level_designs {
                    let np_un = ld.cov.n_params(ld.q);
                    if ld.cov == ReCovType::Unstructured && ld.q > 1 {
                        let mut sds = Vec::with_capacity(ld.q);
                        for k in 0..ld.q {
                            let lns = if kick != 0.0 {
                                b_ind[src_off + k].max(-2.5)
                            } else {
                                b_ind[src_off + k]
                            };
                            out[dst_off + k] = lns;
                            sds.push(lns.exp());
                        }
                        if kick != 0.0 {
                            let mut c_idx = dst_off + ld.q;
                            for (i, &sd_i) in sds.iter().enumerate().take(ld.q).skip(1) {
                                for _j in 0..i {
                                    out[c_idx] = kick * 0.25 * sd_i.clamp(0.05, 1.0);
                                    c_idx += 1;
                                }
                            }
                        }
                        src_off += ld.q;
                    } else {
                        out[dst_off..dst_off + np_un]
                            .copy_from_slice(&b_ind[src_off..src_off + np_un]);
                        src_off += np_un;
                    }
                    dst_off += np_un;
                }
                if me_data.has_lnsig_e() {
                    out[p_act - 1] = b_ind[b_ind.len() - 1];
                }
                out
            };
            let b_un0 = embed_ind(0.0);
            let mut best = me_data.maximize(b_un0.clone(), max_iter, &cancel)?;
            if !best.converged || best.derivs.ll <= ll_ind + 1e-4 {
                for kick in [1.0, -1.0] {
                    if let Ok(cand) = me_data.maximize(embed_ind(kick), max_iter, &cancel)
                        && cand.derivs.ll > best.derivs.ll
                    {
                        best = cand;
                    }
                }
            }
            let ml_prob = MeGlmMl { data: &me_data };
            if best.derivs.ll < ll_ind - 1e-6
                && let Ok(cand) = maximize_damped(&ml_prob, b_un0, max_iter, &cancel)
                && cand.derivs.ll > best.derivs.ll
            {
                best = cand;
            }
            if best.derivs.ll < ll_ind - 1e-5 {
                best.converged = false;
                below_nested_ind = true;
            }
            best
        } else {
            me_data.maximize(build_me_b0(&me_data), max_iter, &cancel)?
        }
    };

    let me_lns_ref = if family == MeFamily::Tobit {
        fit.b[p_act - 1]
    } else {
        0.0
    };
    let me_bnd =
        mark_re_boundary_params(&me_data.level_designs, &fit.b, px + nc, me_lns_ref, p_act);
    // Treat zero-variance boundary optimum (all active and boundary gradients tiny) as converged.
    if !fit.converged
        && !below_nested_ind
        && max_iter >= 10
        && me_bnd.iter().any(|&f| f)
        && fit.derivs.grad.iter().all(|g| g.abs() < 1e-4)
    {
        fit.converged = true;
    }

    // Black-box Stata 19.5: the dispersion grows without end if all counts are 0.
    if family.dispersion().is_some() && me_data.y.iter().all(|&y| y == 0.0) {
        fit.converged = false;
    }

    // Compute VCE in orthogonalized unconstrained parameterization, then map back via `QrDesignScale`
    let fe_end = px + nc;
    let g0 = me_data.hierarchy.top_clusters.len();
    let (v_unc_std, rank_act, n_clust_out) = match &vce {
        VceSpec::Oim | VceSpec::Unadjusted => {
            let (inv, rk) = invert_oim_psd(&fit.derivs.neg_h, p_act, &me_bnd, fe_end);
            (inv, rk, None)
        }
        VceSpec::Robust | VceSpec::Cluster(_) | VceSpec::Opg
            if parsed.levels.is_empty() || k_re == 0 =>
        {
            let mut obs_scores = vec![0.0; n * p_act];
            let cuts_hat = &fit.b[px..px + nc];
            let ls_hat = if me_data.has_lnsig_e() {
                fit.b[px + nc]
            } else {
                0.0
            };
            for i in 0..n {
                let eta: f64 = me_data.off[i]
                    + me_data.x_mat[i * px..(i + 1) * px]
                        .iter()
                        .zip(fit.b[..px].iter())
                        .map(|(&x, &bj)| x * bj)
                        .sum::<f64>();
                let mut dc = vec![0.0; nc];
                let (_, d_eta, d_ls) =
                    me_data.obs_all_derivs(i, eta, cuts_hat, ls_hat, 1.0, &mut dc);
                for j in 0..px {
                    obs_scores[i * p_act + j] = d_eta * me_data.x_mat[i * px + j];
                }
                for k in 0..nc {
                    obs_scores[i * p_act + px + k] = dc[k];
                }
                if me_data.has_lnsig_e() {
                    obs_scores[i * p_act + px + nc] = d_ls;
                }
            }
            if matches!(vce, VceSpec::Opg) {
                let mut opg = vec![0.0; p_act * p_act];
                for i in 0..n {
                    let wi = me_data.w[i];
                    let row = &obs_scores[i * p_act..(i + 1) * p_act];
                    for a in 0..p_act {
                        for b in a..p_act {
                            let v = wi * row[a] * row[b];
                            opg[a * p_act + b] += v;
                            if a != b {
                                opg[b * p_act + a] += v;
                            }
                        }
                    }
                }
                let (inv, rk) = invert_opg_psd(&opg, p_act, &me_bnd, n, fe_end);
                (inv, rk, None)
            } else {
                let (bread, rk) = invert_oim_psd(&fit.derivs.neg_h, p_act, &me_bnd, fe_end);
                let n_eff_s = effective_n(&me_data.w, &all_rows, w_kind);
                if let VceSpec::Cluster(ref cv) = vce {
                    let (cids, n_cl) = cluster_groups(session, cv, &sample, &kept_sample_idx)?;
                    let v = sandwich(
                        &bread,
                        p_act,
                        &obs_scores,
                        &me_data.w,
                        w_kind,
                        Some((&cids, n_cl)),
                        n_eff_s,
                    );
                    (v, rk.min(n_cl.saturating_sub(1)), Some(n_cl))
                } else {
                    let v = sandwich(
                        &bread,
                        p_act,
                        &obs_scores,
                        &me_data.w,
                        w_kind,
                        None,
                        n_eff_s,
                    );
                    (v, rk, None)
                }
            }
        }
        VceSpec::Robust | VceSpec::Cluster(_) | VceSpec::Opg => {
            let mut scores = vec![0.0; g0 * p_act];
            if me_data.is_1d_mvagh() || (!is_xtmelogit && me_data.is_1d_mcagh()) {
                let mut own = scores.chunks_exact_mut(p_act);
                let _ = me_data.shares.for_each(
                    |c| Some(me_data.eval_cluster_1d_ll_and_grad(c, &fit.b, None)),
                    |found| {
                        if let (Some(row), Some((_, gi, _))) = (own.next(), found) {
                            row.copy_from_slice(&gi);
                        }
                    },
                );
            } else if matches!(
                me_data.intmethod,
                MeIntMethod::Mvaghermite | MeIntMethod::Ghermite
            ) {
                let adapts_opt = if me_data.intmethod == MeIntMethod::Ghermite {
                    Some(Arc::new((Vec::new(), vec![None; g0])))
                } else {
                    me_data.cluster_lls_and_adapts(&fit.b)
                };
                if let Some(found) = adapts_opt {
                    let mut own = scores.chunks_exact_mut(p_act);
                    let _ = me_data.shares.for_each(
                        |c| {
                            let ad = found.1[c].as_ref();
                            Some(me_data.eval_cluster_tree_ll_and_grad(c, &fit.b, ad))
                        },
                        |found| {
                            if let (Some(row), Some((_, gi))) = (own.next(), found) {
                                row.copy_from_slice(&gi);
                            }
                        },
                    );
                }
            } else {
                for j in 0..p_act {
                    let h = 1e-5 * fit.b[j].abs().max(1.0);
                    let mut bp = fit.b.clone();
                    bp[j] += h;
                    let mut bm = fit.b.clone();
                    bm[j] -= h;
                    if let (Some(lp), Some(lm)) =
                        (me_data.cluster_lls(&bp), me_data.cluster_lls(&bm))
                    {
                        for c in 0..g0 {
                            scores[c * p_act + j] = (lp[c] - lm[c]) / (2.0 * h);
                        }
                    }
                }
            }
            if matches!(vce, VceSpec::Opg) {
                let mut opg = vec![0.0; p_act * p_act];
                for c in 0..g0 {
                    let row = &scores[c * p_act..(c + 1) * p_act];
                    for a in 0..p_act {
                        for b in a..p_act {
                            let v = row[a] * row[b];
                            opg[a * p_act + b] += v;
                            if a != b {
                                opg[b * p_act + a] += v;
                            }
                        }
                    }
                }
                let (inv, rk) = invert_opg_psd(&opg, p_act, &me_bnd, g0, fe_end);
                (inv, rk, None)
            } else if let VceSpec::Cluster(ref cv) = vce {
                let (obs_cids, n_cl) = cluster_groups(session, cv, &sample, &kept_sample_idx)?;
                let mut top_cids = Vec::with_capacity(g0);
                for cl in &me_data.hierarchy.top_clusters {
                    let c0 = obs_cids[cl.obs[0]];
                    if cl.obs.iter().any(|&oi| obs_cids[oi] != c0) {
                        return Err(SessionError::runtime(
                            459,
                            format!("highest-level groups are not nested within {cv}"),
                        ));
                    }
                    top_cids.push(c0);
                }
                let (v, rk) = compute_me_sandwich_vce(
                    &fit.derivs.neg_h,
                    &scores,
                    Some((&top_cids, n_cl)),
                    g0,
                    p_act,
                    Some(&me_bnd),
                    fe_end,
                );
                (v, rk, Some(n_cl))
            } else {
                let (v, rk) = compute_me_sandwich_vce(
                    &fit.derivs.neg_h,
                    &scores,
                    None,
                    g0,
                    p_act,
                    Some(&me_bnd),
                    fe_end,
                );
                (v, rk, Some(g0))
            }
        }
        _ => {
            return Err(SessionError::runtime(
                198,
                format!("vce({}) not allowed", vce.stata_name()),
            ));
        }
    };

    // Unscale orthogonalized unconstrained estimates & covariance back to original `(X, Z, y)` coordinates
    let mut b_unc_orig = fit.b.clone();
    let beta_orig_unscaled = x_scale.beta_to_orig(&fit.b[..px]);
    for j in 0..px {
        b_unc_orig[j] = beta_orig_unscaled[j] * y_scale;
    }
    if is_ordered && nc > 0 {
        let cut_shift = x_scale.cut_shift_from_orig(&b_unc_orig[..px]);
        for c in 0..nc {
            b_unc_orig[px + c] += cut_shift;
        }
    }
    let mut v_unc = x_scale.unscale_vce(&v_unc_std, p_act, if is_ordered { nc } else { 0 });
    if (y_scale - 1.0).abs() > 0.0 {
        for r in 0..px {
            for c in 0..p_act {
                v_unc[r * p_act + c] *= y_scale;
            }
        }
        for r in 0..p_act {
            for c in 0..px {
                v_unc[r * p_act + c] *= y_scale;
            }
        }
        if me_data.has_lnsig_e() {
            b_unc_orig[p_act - 1] += y_scale.ln();
        }
    }
    let re_orig = unscale_re_params_and_vce(
        &me_data.level_designs,
        &z_transforms,
        &fit.b[px + nc..px + nc + k_re],
        &mut v_unc,
        p_act,
        px + nc,
        y_scale,
        me_lns_ref,
    );
    b_unc_orig[px + nc..px + nc + k_re].copy_from_slice(&re_orig);

    let (b_st, v_st, aux_stripes) = if is_xtmelogit {
        let re_specs: Vec<(ReCovType, usize, usize, usize)> = me_data
            .level_designs
            .iter()
            .zip(level_equation_numbers(&parsed.levels))
            .map(|(ld, (run, eq))| (ld.cov, ld.q, run, eq))
            .collect();
        let re_cols = mixed_re_param_stripes(&re_specs);
        (b_unc_orig, v_unc, re_cols)
    } else {
        let (bs, jac, p_out, ast) =
            meglm_transform_to_stata(&me_data, &parsed.levels, &depvar, &b_unc_orig);
        let jv = matmul(&jac, &v_unc, p_out, p_act, p_act);
        let mut vs = vec![0.0; p_out * p_out];
        for r in 0..p_out {
            for c in r..p_out {
                let mut acc = 0.0;
                for k in 0..p_act {
                    acc += jv[r * p_act + k] * jac[c * p_act + k];
                }
                vs[r * p_out + c] = acc;
                vs[c * p_out + r] = acc;
            }
        }
        (bs, vs, ast)
    };

    let kx = fe_exp.spec.n_cols();
    let n_aux_total = aux_stripes.len();
    let k_total = kx + n_aux_total;
    let mut act_cols = kept_fe.clone();
    for j in 0..n_aux_total {
        act_cols.push(kx + j);
    }
    let (b_full, v_full) = embed(&b_st, &v_st, &act_cols, k_total);
    let mut design = fe_exp.spec;
    if is_xtmelogit {
        design.equation = "eq1".to_string();
        for col in &mut design.columns {
            col.stripe.0 = "eq1".to_string();
        }
    }
    design.columns.extend(aux_stripes);
    let stripes: Vec<(String, String)> = design.columns.iter().map(|c| c.stripe.clone()).collect();

    let non_cons: Vec<usize> = kept_fe
        .iter()
        .copied()
        .filter(|&c| {
            !matches!(
                design.columns[c].components.as_slice(),
                [FittedComponent::Constant]
            )
        })
        .collect();
    let cl_arg = n_clust_out.map(|g| (&[][..], g));
    let (chi2, df_m, p_val) =
        wald_model_test(&b_full, &v_full, k_total, &non_cons, non_cons.len(), cl_arg);

    let ll_fit = fit.derivs.ll - ll_y_adj;
    let chi2_c = (2.0 * (ll_fit - ll_c)).max(0.0);
    let df_c = k_re as f64;
    let p_c = if k_re == 1 {
        0.5 * chi2_tail(1.0, chi2_c)
    } else {
        chi2_tail(df_c, chi2_c)
    };
    let n_eff = effective_n(&me_data.w, &all_rows, w_kind);

    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n_eff);
    put(&mut scalars, "ll", ll_fit);
    put(&mut scalars, "df_m", df_m);
    put(&mut scalars, "chi2", chi2);
    put(&mut scalars, "p", p_val);
    if !parsed.levels.is_empty() {
        put(&mut scalars, "ll_c", ll_c);
        put(&mut scalars, "chi2_c", chi2_c);
        put(&mut scalars, "df_c", df_c);
        put(&mut scalars, "p_c", p_c);
    }
    if family == MeFamily::Tobit {
        put(&mut scalars, "N_unc", n_unc);
        put(&mut scalars, "N_lc", n_lc);
        put(&mut scalars, "N_rc", n_rc);
    }
    if matches!(family, MeFamily::OLogit | MeFamily::OProbit) {
        put(&mut scalars, "k_cat", n_cats as f64);
    }
    put(&mut scalars, "k", k_total as f64);
    put(&mut scalars, "k_f", px as f64);
    put(&mut scalars, "k_r", k_re as f64);
    put(&mut scalars, "k_aux", n_aux_total as f64);
    // Stata counts a dispersion that went down to its limit, with a huge standard error.
    let no_overdispersion =
        family.dispersion().is_some() && fit.b[p_act - 1] <= me_data.least_ln_dispersion;
    let rank = rank_act + usize::from(no_overdispersion);
    put(&mut scalars, "rank", rank as f64);
    put(&mut scalars, "ic", fit.iterations as f64);
    put(
        &mut scalars,
        "converged",
        if fit.converged { 1.0 } else { 0.0 },
    );
    put(
        &mut scalars,
        "rc",
        if fit.converged || explicit_iterate {
            0.0
        } else {
            430.0
        },
    );

    let ivars: Vec<String> = parsed.levels.iter().map(|l| l.level_var.clone()).collect();
    let title = match family.dispersion() {
        Some(_) if ivars.is_empty() => "Negative binomial regression",
        _ => family.title(),
    };
    let mut macros = BTreeMap::new();
    let cmd_out = if is_xtmelogit { "xtmelogit" } else { "meglm" };
    put_macros(
        &mut macros,
        &[
            ("cmd", cmd_out),
            ("cmdline", &format!("{invoked_cmd} {}", rest.trim())),
            ("depvar", &depvar),
            (
                "predict",
                if is_xtmelogit {
                    "xtmelogit_p"
                } else {
                    "meglm_p"
                },
            ),
            ("title", title),
            ("chi2type", "Wald"),
            ("opt", "moptimize"),
            ("properties", "b V"),
        ],
    );
    if !ivars.is_empty() {
        macros.insert("ivars".to_string(), ivars.join(" "));
        let designs = parsed.levels.iter().zip(&me_data.level_designs);
        let revars: Vec<String> = designs
            .flat_map(|(lvl, ld)| lvl.re_var_names(ld.re_var_names.clone()))
            .collect();
        macros.insert("revars".to_string(), revars.join(" "));
        let designs = &me_data.level_designs;
        let dims: Vec<String> = designs.iter().map(|ld| ld.q.to_string()).collect();
        macros.insert("redim".to_string(), dims.join(" "));
        if is_xtmelogit {
            let types: Vec<&str> = designs
                .iter()
                .map(MixedLevelDesign::stata_vartype)
                .collect();
            macros.insert("vartypes".to_string(), types.join(" "));
        }
        if is_xtmelogit || intmethod != MeIntMethod::Laplace {
            let n_levels = level_equation_numbers(&parsed.levels)
                .last()
                .map_or(1, |e| e.0);
            let nq_str =
                vec![n_quad.to_string(); if is_xtmelogit { n_levels } else { 1 }].join(" ");
            macros.insert("n_quad".to_string(), nq_str);
        }
        if !is_xtmelogit {
            macros.insert("intmethod".to_string(), intmethod.stata_name().to_string());
        }
    }
    if !is_xtmelogit {
        let [name, link] = family.family_and_link();
        let cmd2 = family.cmd_name();
        put_macros(
            &mut macros,
            &[("cmd2", cmd2), ("family", name), ("link", link)],
        );
        if let Some([dispersion, _]) = family.dispersion() {
            macros.insert("dispersion".to_string(), dispersion.to_string());
        }
        macros.insert("vce".to_string(), vce.stata_name().to_string());
    } else if !matches!(vce, VceSpec::Oim | VceSpec::Unadjusted) {
        macros.insert("vce".to_string(), vce.stata_name().to_string());
    }
    if let Some(ref ov) = offset_var {
        macros.insert("offset".to_string(), ov.clone());
    } else if let Some(ref ev) = exposure_var {
        macros.insert("offset".to_string(), format!("ln({ev})"));
    }
    if let Some(limits) = &censor_limits {
        limits.put_macros(&mut macros);
    }
    put_weight_macros(&mut macros, weight.as_ref());
    match &vce {
        VceSpec::Opg => {
            macros.insert("vcetype".to_string(), "OPG".to_string());
        }
        VceSpec::Robust => {
            macros.insert("vcetype".to_string(), "Robust".to_string());
            if !ivars.is_empty() {
                put(&mut scalars, "N_clust", g0 as f64);
                let top = re_group_vars(&parsed.levels, 0).join(" ");
                macros.insert("clustvar".to_string(), top);
            }
        }
        VceSpec::Cluster(cv) => {
            macros.insert("vcetype".to_string(), "Robust".to_string());
            macros.insert("clustvar".to_string(), cv.clone());
            if let Some(g) = n_clust_out {
                put(&mut scalars, "N_clust", g as f64);
            }
        }
        _ => {}
    }

    let mut extra_matrices = BTreeMap::new();
    if !ivars.is_empty() {
        put_group_matrices(
            &mut extra_matrices,
            &me_data.hierarchy,
            &ivars,
            is_xtmelogit,
        );
    }
    if !cat_vals.is_empty() {
        let cat_cols: Vec<String> = (1..=cat_vals.len()).map(|k| format!("c{k}")).collect();
        extra_matrices.insert("cat".to_string(), row_matrix(&cat_vals, &cat_cols));
    }

    // Store estimation-sample EB estimates & RE level metadata inside `absorbed_fe`.
    // Note: `predict_meglm` recomputes EBs dynamically on the active prediction sample via
    // `compute_meglm_eb_on_mask` (using posterior modes for `xtmelogit` and posterior means for
    // modern `me*`), while these entries preserve level/variable metadata without modifying `EstimationResult`.
    let (eb_intmethod, eb_n_quad, eb_gh_z, eb_gh_lnw) = if is_xtmelogit || crossed {
        (MeIntMethod::Laplace, 1, vec![0.0], vec![0.0])
    } else if matches!(
        me_data.intmethod,
        MeIntMethod::Ghermite | MeIntMethod::Laplace | MeIntMethod::Mcaghermite
    ) {
        let nq = if me_data.intmethod == MeIntMethod::Laplace {
            7
        } else {
            n_quad
        };
        let (gz, glw) = gauss_hermite_normal_log(nq);
        (MeIntMethod::Mvaghermite, nq, gz, glw)
    } else {
        (
            me_data.intmethod,
            n_quad,
            me_data.gh_z.clone(),
            me_data.gh_lnw.clone(),
        )
    };
    let eb_data_override = if eb_intmethod != me_data.intmethod || eb_n_quad != me_data.n_quad {
        Some(MeGlmData {
            ln_factorials: me_data.ln_factorials.clone(),
            least_ln_dispersion: me_data.least_ln_dispersion,
            shares: MeGlmData::cluster_shares(
                session.processors(),
                &me_data.hierarchy,
                &me_data.level_designs,
                eb_n_quad,
                0,
            ),
            last: Mutex::default(),
            family: me_data.family,
            x_mat: me_data.x_mat.clone(),
            y: me_data.y.clone(),
            y_cat: me_data.y_cat.clone(),
            n_cats: me_data.n_cats,
            censor: me_data.censor.clone(),
            off: me_data.off.clone(),
            w: me_data.w.clone(),
            n: me_data.n,
            px: me_data.px,
            hierarchy: me_data.hierarchy.clone(),
            level_designs: me_data.level_designs.clone(),
            n_quad: eb_n_quad,
            gh_z: eb_gh_z,
            gh_lnw: eb_gh_lnw,
            intmethod: eb_intmethod,
        })
    } else {
        None
    };
    let eb_eval_ref: &MeGlmData = eb_data_override.as_ref().unwrap_or(&me_data);
    let mut eb_maps: Vec<Vec<BTreeMap<FeGroupKey, f64>>> = me_data
        .level_designs
        .iter()
        .map(|ld| vec![BTreeMap::new(); ld.q])
        .collect();
    let mut ebse_maps: Vec<Vec<BTreeMap<FeGroupKey, f64>>> = me_data
        .level_designs
        .iter()
        .map(|ld| vec![BTreeMap::new(); ld.q])
        .collect();
    let effects = eb_eval_ref.unpack_params(&fit.b).map(|at| {
        let (beta, cuts, l_mats, lnsig_e) = at;
        eb_eval_ref.effects(beta, cuts, &l_mats, lnsig_e, is_xtmelogit)
    });
    for (c_idx, effects) in effects.into_iter().flatten().enumerate() {
        if let Some((u_est, u_se)) = effects {
            let cl = &me_data.hierarchy.top_clusters[c_idx];
            let mut lvl_offsets = Vec::with_capacity(me_data.level_designs.len());
            let mut q_acc = 0usize;
            for (l, ld) in me_data.level_designs.iter().enumerate() {
                lvl_offsets.push(q_acc);
                q_acc += cl.local_counts[l] * ld.q;
            }
            for (k, &obs_i) in cl.obs.iter().enumerate() {
                let orig_row = kept_orig_rows[obs_i];
                for (l, ld) in me_data.level_designs.iter().enumerate() {
                    let ql = ld.q;
                    let lid = cl.local_ids[l][k];
                    let off_c = lvl_offsets[l] + lid * ql;
                    let group_vars = re_group_vars(&parsed.levels, l);
                    if let Some(key) = fe_key_for_levels(session, &group_vars, orig_row) {
                        let a_mat = z_transforms[l].inv_matrix();
                        for r in 0..ql {
                            let mut u_orig_r = 0.0;
                            for c in 0..ql {
                                u_orig_r += a_mat[r * ql + c] * u_est[off_c + c];
                            }
                            let zs = z_transforms[l].scales[r];
                            eb_maps[l][r]
                                .entry(key.clone())
                                .or_insert(u_orig_r * y_scale);
                            ebse_maps[l][r]
                                .entry(key.clone())
                                .or_insert((u_se[off_c + r] / zs) * y_scale);
                        }
                    }
                }
            }
        }
    }
    let mut absorbed_fe: Vec<AbsorbedFeEstimate> = Vec::new();
    for (l, ld) in me_data.level_designs.iter().enumerate() {
        let cum_ivars = re_group_vars(&parsed.levels, l);
        let lvl_name = &ivars[l];
        for (r, re_name) in ld.re_var_names.iter().enumerate() {
            let slope_var = if re_name == "_cons" {
                None
            } else {
                Some(re_name.clone())
            };
            // The label of a predicted effect: `xtmelogit` calls the cells of an R.varname
            // equation `R.varname`.
            let shown = match &parsed.levels[l].factor_var {
                Some(var) if is_xtmelogit => format!("R.{var}"),
                _ => re_name.replace("bn.", "."),
            };
            absorbed_fe.push(AbsorbedFeEstimate {
                group_vars: cum_ivars.clone(),
                slope_var: slope_var.clone(),
                saved_var: Some(format!("eb:{l}:{r}:{lvl_name}:{shown}")),
                group_values: std::mem::take(&mut eb_maps[l][r]).into(),
            });
            absorbed_fe.push(AbsorbedFeEstimate {
                group_vars: cum_ivars.clone(),
                slope_var,
                saved_var: Some(format!("ebse:{l}:{r}:{lvl_name}:{shown}")),
                group_values: std::mem::take(&mut ebse_maps[l][r]).into(),
            });
        }
    }

    let pred_link = match family {
        MeFamily::Logit | MeFamily::OLogit => PredictionLink::Logistic,
        MeFamily::OProbit => PredictionLink::Probit,
        MeFamily::Poisson | MeFamily::NbMean | MeFamily::NbConstant => PredictionLink::PoissonExp,
        MeFamily::Tobit => PredictionLink::Linear,
    };

    let res = EstimationResult {
        cmd: cmd_out.to_string(),
        depvar,
        title: title.to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices,
        esample: esample_mask,
        design,
        absorbed_fe,
        absorbed_constant_shift: 0.0,
        prediction_link: pred_link,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    let res_for_r = res.clone();
    res.publish_owned_with_display(session, level, display)?;
    post_meglm_r_table(session, res_for_r, level, display);
    if !fit.converged && !explicit_iterate {
        return Err(SessionError::runtime(430, "convergence not achieved"));
    }
    Ok(())
}

/// The design behind random-effect names such as `_cons`, `x`, `1bn.g#c.x` or `cL.x#c.z`.
pub(super) fn re_design(names: &[String]) -> FittedDesignSpec {
    let component = |part: &str| {
        let level = part
            .split_once('.')
            .and_then(|(level, var)| Some((level.parse().ok()?, var)));
        match level {
            _ if part == "_cons" => FittedComponent::Constant,
            Some((level, var)) => FittedComponent::FactorLevel {
                var: var.to_string(),
                level,
                tag: LevelTag::Normal,
            },
            None => FittedComponent::Continuous {
                var: part.to_string(),
                omitted_tag: false,
            },
        }
    };
    let columns = names.iter().map(|name| FittedColumnSpec {
        stripe: (String::new(), name.clone()),
        components: shown_effect_name(name).split('#').map(component).collect(),
        is_base: false,
        is_empty: false,
        is_duplicate: false,
        is_omitted: false,
        drops_predicted_obs: false,
        perfect_pred_kept_value: 0.0,
    });
    FittedDesignSpec {
        equation: String::new(),
        columns: columns.collect(),
        factor_levels: BTreeMap::new(),
        include_constant: false,
        aliases: None,
        alias_snapshot: None,
    }
}

/// Recompute empirical Bayes random-effects estimates (`u_est`) and posterior conditional SDs
/// (`u_se`) on the exact prediction sample `mask` (matching Stata `meglm_p` / `xtmelogit_p`).
///
/// - Uses all valid `(y, X, Z, off, ivars)` observations inside `mask` to compute cluster
///   posteriors, rather than reusing estimation-sample-only posteriors.
/// - Groups inside `mask` with no valid `y` receive prior mean `0.0` and prior marginal SD.
/// - `xtmelogit` instead uses the estimation sample wherever it predicts, and has no prediction
///   for groups outside of it.
/// - Uses Laplace posterior modes & mode SEs when `use_modes == true` (`xtmelogit` / `ebmodes`),
///   and adaptive Gauss-Hermite posterior means & posterior SDs (`mvaghermite`) when `use_modes == false`.
pub(crate) fn compute_meglm_eb_on_mask(
    session: &StataSession,
    est: &EstimationResult,
    mask: &[bool],
    use_modes: bool,
) -> Result<MeGlmEbColumns, SessionError> {
    let eb_entries: Vec<&AbsorbedFeEstimate> = est
        .absorbed_fe
        .iter()
        .filter(|e| e.saved_var.as_deref().is_some_and(|s| s.starts_with("eb:")))
        .collect();
    let n_entries = eb_entries.len();
    let n_obs = session.dataset().n_obs();
    if n_entries == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let is_xtmelogit = est.cmd == "xtmelogit";
    let family = if is_xtmelogit {
        MeFamily::Logit
    } else {
        match est.macros.get("cmd2").map(String::as_str) {
            Some("meologit") => MeFamily::OLogit,
            Some("meoprobit") => MeFamily::OProbit,
            Some("metobit") => MeFamily::Tobit,
            Some("mepoisson") => MeFamily::Poisson,
            Some("menbreg") => match est.macros.get("dispersion").map(String::as_str) {
                Some("constant") => MeFamily::NbConstant,
                _ => MeFamily::NbMean,
            },
            _ => MeFamily::Logit,
        }
    };
    let fixed_eq = if is_xtmelogit {
        "eq1"
    } else {
        est.depvar.as_str()
    };
    let ivars: Vec<&str> = (est.macros.get("ivars").map_or("", String::as_str))
        .split_whitespace()
        .collect();
    let n_lvl = ivars.len();
    if n_lvl == 0 {
        return Ok((
            vec![vec![None; n_obs]; n_entries],
            vec![vec![None; n_obs]; n_entries],
        ));
    }

    // Parse active RE names per level from `eb:{l}:{r}:{lvl}:{re_name}` entries
    let mut re_names_per_lvl: Vec<Vec<String>> = vec![Vec::new(); n_lvl];
    let mut entry_map_idx: Vec<(usize, usize)> = Vec::with_capacity(n_entries);
    for entry in &eb_entries {
        let tag = entry.saved_var.as_deref().unwrap_or("");
        let mut parts = tag.splitn(5, ':');
        let _prefix = parts.next();
        let l: usize = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
        let _r = parts.next();
        let _lvl = parts.next();
        // `R.varname` stands for a constant in each cell.
        let re_name = parts.next().filter(|s| !s.starts_with("R."));
        let r_idx = re_names_per_lvl[l].len();
        re_names_per_lvl[l].push(re_name.unwrap_or("_cons").to_string());
        entry_map_idx.push((l, r_idx));
    }

    // Parse command line to recover RE covariance types and metobit `ll`/`ul` limits if present
    let cmdline = est.macros.get("cmdline").map(String::as_str).unwrap_or("");
    let cmd_rest = cmdline
        .trim()
        .split_once(char::is_whitespace)
        .map_or("", |(_, r)| r);
    let mut parsed_cmd = parse_mixed_syntax(session, cmd_rest, true).ok();
    if let Some(cmd) = &mut parsed_cmd {
        cmd.levels.truncate(n_lvl);
        // Names from the fit: an abbreviation in the command may be ambiguous by now.
        for (l, lvl) in cmd.levels.iter_mut().enumerate() {
            lvl.level_var = ivars[l].to_string();
            if matches!(lvl.re_rhs_raw.split_once('.'), Some(("r" | "R", _))) {
                lvl.factor_var = (eb_entries.iter().zip(&entry_map_idx))
                    .find(|(_, (level, _))| *level == l)
                    .and_then(|(entry, _)| entry.group_vars.last().cloned());
            }
        }
    }
    let mut lvl_specs: Vec<ParsedReLevel> = match &parsed_cmd {
        Some(cmd) if cmd.levels.len() == n_lvl => cmd.levels.clone(),
        _ => ivars.iter().copied().map(ParsedReLevel::named).collect(),
    };
    let crossed = levels_are_crossed(&lvl_specs);
    if crossed && !use_modes {
        return Err(SessionError::not_implemented(
            "predictions from the means of crossed random effects are not yet implemented; specify ebmodes or fixedonly",
        ));
    }
    let lvl_numbers = level_equation_numbers(&lvl_specs);
    let lvl_labels: Vec<String> = (0..n_lvl)
        .map(|l| re_group_vars(&lvl_specs, l).join(">"))
        .collect();
    // From here on, the names in the current data, where an old name may abbreviate a new one.
    for lvl in &mut lvl_specs {
        for name in std::iter::once(&mut lvl.level_var).chain(&mut lvl.factor_var) {
            if name != "_all" {
                *name = crate::commands::resolve_varlist(session.dataset(), name, false)?
                    .swap_remove(0);
            }
        }
    }
    let ivars: Vec<String> = lvl_specs.iter().map(|lvl| lvl.level_var.clone()).collect();
    let lvl_group_vars: Vec<Vec<String>> =
        (0..n_lvl).map(|l| re_group_vars(&lvl_specs, l)).collect();
    let mut covs_per_lvl: Vec<ReCovType> = vec![ReCovType::Independent; n_lvl];
    if let Some(ref pc) = parsed_cmd {
        for (l, lvl) in pc.levels.iter().enumerate().take(n_lvl) {
            covs_per_lvl[l] = lvl.cov;
        }
    }
    let limits = match family {
        MeFamily::Tobit => Some(CensorLimits::of_fit(session, est)?),
        _ => None,
    };

    // Reconstruct Cholesky factors `l_mats[l]` and prior marginal SDs from `est.b` & `est.stripes`
    let mut l_mats: Vec<Vec<f64>> = Vec::with_capacity(n_lvl);
    let mut prior_sds: Vec<Vec<f64>> = Vec::with_capacity(n_lvl);
    let find_b = |eq: &str, term: &str| -> Option<f64> {
        est.stripes
            .iter()
            .position(|(e, t)| e == eq && t == term)
            .map(|idx| est.b[idx])
    };
    for l in 0..n_lvl {
        let q = re_names_per_lvl[l].len();
        if q == 0 {
            l_mats.push(Vec::new());
            prior_sds.push(Vec::new());
            continue;
        }
        let chol = if is_xtmelogit {
            let (run, eq) = lvl_numbers[l];
            let cov = covs_per_lvl[l];
            let mut th = Vec::new();
            match cov {
                ReCovType::Independent => {
                    for k in 1..=q {
                        th.push(find_b(&format!("lns{run}_{eq}_{k}"), "_cons").unwrap_or(-10.0));
                    }
                }
                ReCovType::Identity => {
                    th.push(find_b(&format!("lns{run}_{eq}_1"), "_cons").unwrap_or(-10.0));
                }
                ReCovType::Exchangeable => {
                    th.push(find_b(&format!("lns{run}_{eq}_1"), "_cons").unwrap_or(-10.0));
                    if q > 1 {
                        th.push(find_b(&format!("atr{run}_{eq}_1_1"), "_cons").unwrap_or(0.0));
                    }
                }
                ReCovType::Unstructured => {
                    for k in 1..=q {
                        th.push(find_b(&format!("lns{run}_{eq}_{k}"), "_cons").unwrap_or(-10.0));
                    }
                    for i in 1..=q {
                        for j in (i + 1)..=q {
                            th.push(
                                find_b(&format!("atr{run}_{eq}_{i}_{j}"), "_cons").unwrap_or(0.0),
                            );
                        }
                    }
                }
            }
            build_re_cholesky(cov, q, &th).unwrap_or_else(|| vec![0.0; q * q])
        } else {
            let lvl_label = &lvl_labels[l];
            let names: Vec<String> = re_names_per_lvl[l]
                .iter()
                .map(|n| shown_effect_name(n))
                .collect();
            let mut g_mat = vec![0.0; q * q];
            for i in 0..q {
                let term = format!("var({}[{lvl_label}])", names[i]);
                let v = find_b("/", &term).unwrap_or(0.0).max(0.0);
                g_mat[i * q + i] = v;
            }
            for i in 0..q {
                for j in (i + 1)..q {
                    let term = format!("cov({}[{lvl_label}],{}[{lvl_label}])", names[i], names[j]);
                    let cv = find_b("/", &term).unwrap_or(0.0);
                    g_mat[i * q + j] = cv;
                    g_mat[j * q + i] = cv;
                }
            }
            cholesky_lower(&g_mat, q).unwrap_or_else(|| {
                let mut reg = g_mat.clone();
                for shift in [1e-12, 1e-9, 1e-6] {
                    for k in 0..q {
                        reg[k * q + k] = g_mat[k * q + k].max(0.0) + shift;
                    }
                    if let Some(ch) = cholesky_lower(&reg, q) {
                        return ch;
                    }
                }
                let mut diag_l = vec![0.0; q * q];
                for k in 0..q {
                    diag_l[k * q + k] = g_mat[k * q + k].max(0.0).sqrt();
                }
                diag_l
            })
        };
        let sds: Vec<f64> = (0..q)
            .map(|r| (0..=r).map(|c| chol[r * q + c].powi(2)).sum::<f64>().sqrt())
            .collect();
        l_mats.push(chol);
        prior_sds.push(sds);
    }

    let mut cuts = Vec::new();
    for (idx, (eq, term)) in est.stripes.iter().enumerate() {
        if eq == "/" && term.starts_with("cut") {
            cuts.push(est.b[idx]);
        }
    }
    let cat_vals: Vec<f64> = est
        .extra_matrices
        .get("cat")
        .map(|m| {
            m.values
                .iter()
                .map(|c| match c {
                    MatrixCell::Finite(v) => *v,
                    MatrixCell::Missing(_) => f64::NAN,
                })
                .collect()
        })
        .unwrap_or_else(|| (1..=(cuts.len() + 1)).map(|k| k as f64).collect());
    let lnsig_e = if family == MeFamily::Tobit {
        let var_e = find_b("/", &format!("var(e.{})", est.depvar))
            .unwrap_or(1.0)
            .max(1e-30);
        0.5 * var_e.ln()
    } else if let Some([_, name]) = family.dispersion() {
        find_b("/", name).unwrap_or(0.0)
    } else {
        0.0
    };

    // The weights of the fit count in the posterior means too, whatever their type.
    let weight_expr = match est.macros.get("wexp") {
        Some(text) if !text.trim().is_empty() => {
            let text = text.trim().trim_start_matches('=');
            Some(crate::runtime::expr::parse_expr(text)?)
        }
        _ => None,
    };

    let offset_macro = est.macros.get("offset").map(String::as_str);

    // Gather all valid likelihood rows inside `mask`
    let ds = session.dataset();
    let mut pred_rows: Vec<usize> = Vec::new();
    let mut pred_xb: Vec<f64> = Vec::new();
    let mut pred_y: Vec<f64> = Vec::new();
    let mut pred_y_cat: Vec<usize> = Vec::new();
    let mut pred_censor: Vec<TobitCensor> = Vec::new();
    let mut pred_w: Vec<f64> = Vec::new();
    let mut pred_zs: Vec<Vec<f64>> = vec![Vec::new(); n_lvl];

    let re_designs: Vec<FittedDesignSpec> = re_names_per_lvl.iter().map(|n| re_design(n)).collect();
    let estimation_rows = session.e_sample().filter(|live| live.len() == n_obs);
    let posterior_rows = if is_xtmelogit {
        estimation_rows.unwrap_or(&est.esample)
    } else {
        mask
    };
    for (orig_row, &keep) in posterior_rows.iter().enumerate().take(n_obs) {
        if !keep {
            continue;
        }
        if lvl_group_vars
            .iter()
            .any(|vars| fe_key_for_levels(session, vars, orig_row).is_none())
        {
            continue;
        }
        // A missing weight is an error even where the outcome or a regressor is missing too.
        let weight = match &weight_expr {
            Some(expr) => {
                match crate::runtime::expr::eval_expr(expr, session, Some(orig_row))?.as_num()? {
                    StataNum::Finite(v) => v,
                    StataNum::Missing(_) => {
                        let text = "missing values not allowed in weights";
                        return Err(SessionError::runtime(3498, text));
                    }
                }
            }
            None => 1.0,
        };
        // Black-box Stata 19.5: the modes do not use the weights.
        let w_val = if use_modes { 1.0 } else { weight };
        if w_val < 0.0 {
            return Err(SessionError::runtime(402, "negative weights encountered"));
        }
        let Some(StataNum::Finite(yv_raw)) = ds
            .variable(&est.depvar)
            .and_then(|v| v.data().get_num(orig_row))
        else {
            continue;
        };
        let Ok(Some(xb_val)) = eval_equation_xb(&est.design, &est.b, fixed_eq, session, orig_row)
        else {
            continue;
        };
        let off_val = if let Some(om) = offset_macro {
            if let Some(inner) = om.strip_prefix("ln(").and_then(|s| s.strip_suffix(')')) {
                match ds.variable(inner).and_then(|v| v.data().get_num(orig_row)) {
                    Some(StataNum::Finite(v)) if v > 0.0 => v.ln(),
                    _ => continue,
                }
            } else {
                match ds.variable(om).and_then(|v| v.data().get_num(orig_row)) {
                    Some(StataNum::Finite(v)) => v,
                    _ => continue,
                }
            }
        } else {
            0.0
        };
        let z_row_per_lvl: Option<Vec<Vec<f64>>> = re_designs
            .iter()
            .map(|re| re.evaluate_row(ds, orig_row, UnseenLevelPolicy::Zero))
            .collect::<Result<_, _>>()?;
        let Some(z_row_per_lvl) = z_row_per_lvl else {
            continue;
        };
        let mut yv = yv_raw;
        match family {
            MeFamily::Logit => {
                yv = if yv != 0.0 { 1.0 } else { 0.0 };
            }
            MeFamily::Poisson | MeFamily::NbMean | MeFamily::NbConstant => {
                if yv < 0.0 {
                    continue;
                }
            }
            MeFamily::OLogit | MeFamily::OProbit => {
                let norm = if yv == 0.0 { 0.0 } else { yv };
                let Some(cat_i) = cat_vals.iter().position(|&u| u.to_bits() == norm.to_bits())
                else {
                    continue;
                };
                pred_y_cat.push(cat_i);
            }
            MeFamily::Tobit => {
                let side = match &limits {
                    Some(limits) => limits.side(orig_row, yv),
                    None => Some(TobitCensor::Uncensored),
                };
                // Black-box: the effects of such a group cannot be worked out.
                pred_censor.push(side.ok_or_else(|| {
                    let text = "the lower censoring limit is missing in a row that is used";
                    SessionError::runtime(322, text)
                })?);
            }
        }
        pred_rows.push(orig_row);
        pred_xb.push(xb_val + off_val);
        pred_y.push(yv);
        pred_w.push(w_val);
        for (l, zr) in z_row_per_lvl.into_iter().enumerate() {
            pred_zs[l].extend_from_slice(&zr);
        }
    }

    let mut eb_maps: Vec<Vec<BTreeMap<FeGroupKey, f64>>> = re_names_per_lvl
        .iter()
        .map(|rn| vec![BTreeMap::new(); rn.len()])
        .collect();
    let mut ebse_maps: Vec<Vec<BTreeMap<FeGroupKey, f64>>> = re_names_per_lvl
        .iter()
        .map(|rn| vec![BTreeMap::new(); rn.len()])
        .collect();

    if !pred_rows.is_empty() {
        let pred_hier = build_me_hierarchy(session, &lvl_specs, &pred_rows, None)?;
        let pred_level_designs: Vec<MixedLevelDesign> = (0..n_lvl)
            .map(|l| MixedLevelDesign {
                cov: covs_per_lvl[l],
                z_mat: std::mem::take(&mut pred_zs[l]),
                q: re_names_per_lvl[l].len(),
                re_var_names: re_names_per_lvl[l].clone(),
            })
            .collect();
        let n_quad = if use_modes {
            1
        } else {
            est.macros
                .get("n_quad")
                .and_then(|s| s.split_whitespace().next())
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&k| k >= 2)
                .unwrap_or(7)
        };
        let (gh_z, gh_lnw) = gauss_hermite_normal_log(n_quad);
        let pred_n = pred_rows.len();
        let threads = session.processors();
        let levels = &pred_level_designs;
        let pred_data = MeGlmData {
            ln_factorials: MeGlmData::ln_factorials(family, &pred_y),
            least_ln_dispersion: f64::NEG_INFINITY,
            shares: MeGlmData::cluster_shares(threads, &pred_hier, levels, n_quad, 0),
            last: Mutex::default(),
            family,
            x_mat: Vec::new(),
            y: pred_y,
            y_cat: pred_y_cat,
            n_cats: cat_vals.len(),
            censor: pred_censor,
            off: pred_xb,
            w: pred_w,
            n: pred_n,
            px: 0,
            hierarchy: pred_hier,
            level_designs: pred_level_designs,
            n_quad,
            gh_z,
            gh_lnw,
            intmethod: if use_modes {
                MeIntMethod::Laplace
            } else {
                MeIntMethod::Mvaghermite
            },
        };
        let effects = pred_data.effects(&[], &cuts, &l_mats, lnsig_e, use_modes);
        for (c_idx, effects) in effects.into_iter().enumerate() {
            if effects.is_none() && !is_xtmelogit {
                return Err(SessionError::runtime(
                    498,
                    "the random effects of a group could not be computed",
                ));
            }
            if let Some((u_est, u_se)) = effects {
                let cl = &pred_data.hierarchy.top_clusters[c_idx];
                let mut lvl_offsets = Vec::with_capacity(n_lvl);
                let mut q_acc = 0usize;
                for (l, ld) in pred_data.level_designs.iter().enumerate() {
                    lvl_offsets.push(q_acc);
                    q_acc += cl.local_counts[l] * ld.q;
                }
                for (k, &obs_i) in cl.obs.iter().enumerate() {
                    let orig_row = pred_rows[obs_i];
                    for (l, ld) in pred_data.level_designs.iter().enumerate() {
                        let ql = ld.q;
                        let lid = cl.local_ids[l][k];
                        let off_c = lvl_offsets[l] + lid * ql;
                        if let Some(key) = fe_key_for_levels(session, &lvl_group_vars[l], orig_row)
                        {
                            for r in 0..ql {
                                eb_maps[l][r].entry(key.clone()).or_insert(u_est[off_c + r]);
                                ebse_maps[l][r]
                                    .entry(key.clone())
                                    .or_insert(u_se[off_c + r]);
                            }
                        }
                    }
                }
            }
        }
    }

    let known_groups: BTreeSet<FeGroupKey> = pred_rows
        .iter()
        .filter_map(|&row| fe_key_for_levels(session, &ivars, row))
        .collect();
    // Map per-group EBs (with prior `(0.0, prior_sd)` fallback for groups in `mask` lacking valid `y`)
    // back to each observation row in `0..n_obs`.
    let mut eb_cols = vec![vec![None; n_obs]; n_entries];
    let mut ebse_cols = vec![vec![None; n_obs]; n_entries];
    for (row, &keep) in mask.iter().enumerate().take(n_obs) {
        if !keep {
            continue;
        }
        let known = |key: FeGroupKey| known_groups.contains(&key);
        if is_xtmelogit && !fe_key_for_levels(session, &ivars, row).is_some_and(known) {
            continue;
        }
        for (e_idx, &(l, r)) in entry_map_idx.iter().enumerate() {
            if let Some(key) = fe_key_for_levels(session, &lvl_group_vars[l], row) {
                if is_xtmelogit && !eb_maps[l][r].contains_key(&key) {
                    continue;
                }
                let val = eb_maps[l][r].get(&key).copied().unwrap_or(0.0);
                let se = ebse_maps[l][r]
                    .get(&key)
                    .copied()
                    .unwrap_or(prior_sds[l][r]);
                eb_cols[e_idx][row] = Some(val);
                ebse_cols[e_idx][row] = Some(se);
            }
        }
    }
    Ok((eb_cols, ebse_cols))
}

#[cfg(test)]
mod aie279_meglm_hessian_tests {
    use super::*;
    use crate::estimation::heavy_math::neg_hessian_from_grad;

    fn make_1d_data(family: MeFamily, intmethod: MeIntMethod) -> (MeGlmData, Vec<f64>, Vec<f64>) {
        let n = 12usize;
        let px = 3usize;
        let x_mat: Vec<f64> = (0..n)
            .flat_map(|i| {
                let f = i as f64;
                [1.0, (f - 5.5) * 0.25, (f * 1.3).sin() * 0.6]
            })
            .collect();
        let (y, y_cat, n_cats, censor, b_fix, b_full) = match family {
            MeFamily::Logit => (
                vec![0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                vec![0; n],
                0,
                vec![TobitCensor::Uncensored; n],
                vec![-0.2, 0.45, -0.35],
                vec![-0.2, 0.45, -0.35, 0.2],
            ),
            MeFamily::Poisson => (
                vec![0.0, 1.0, 3.0, 2.0, 0.0, 4.0, 1.0, 2.0, 5.0, 1.0, 0.0, 3.0],
                vec![0; n],
                0,
                vec![TobitCensor::Uncensored; n],
                vec![0.3, 0.25, -0.2],
                vec![0.3, 0.25, -0.2, -0.15],
            ),
            MeFamily::NbMean | MeFamily::NbConstant => (
                vec![0.0, 1.0, 3.0, 2.0, 0.0, 9.0, 1.0, 2.0, 5.0, 1.0, 0.0, 3.0],
                vec![0; n],
                0,
                vec![TobitCensor::Uncensored; n],
                vec![0.3, 0.25, -0.2, -0.4],
                vec![0.3, 0.25, -0.2, -0.15, -0.4],
            ),
            MeFamily::OLogit | MeFamily::OProbit => (
                vec![0.0; n],
                vec![0, 1, 2, 3, 1, 2, 0, 3, 2, 1, 3, 0],
                4,
                vec![TobitCensor::Uncensored; n],
                vec![0.4, -0.3, 0.25, -0.9, 0.1, 1.1],
                vec![0.4, -0.3, 0.25, -0.9, 0.1, 1.1, 0.15],
            ),
            MeFamily::Tobit => (
                vec![0.0, 0.8, 1.4, 2.0, 0.0, 1.1, 0.5, 2.0, 1.3, 0.0, 0.9, 1.7],
                vec![0; n],
                0,
                vec![
                    TobitCensor::Left(0.0),
                    TobitCensor::Uncensored,
                    TobitCensor::Uncensored,
                    TobitCensor::Right(2.0),
                    TobitCensor::Left(0.0),
                    TobitCensor::Uncensored,
                    TobitCensor::Uncensored,
                    TobitCensor::Right(2.0),
                    TobitCensor::Uncensored,
                    TobitCensor::Left(0.0),
                    TobitCensor::Uncensored,
                    TobitCensor::Uncensored,
                ],
                vec![0.6, 0.35, -0.2, -0.1],
                vec![0.6, 0.35, -0.2, 0.1, -0.1],
            ),
        };
        let top_clusters = vec![
            TopCluster {
                obs: vec![0, 1, 2, 3],
                local_ids: vec![vec![0, 0, 0, 0]],
                local_counts: vec![1],
            },
            TopCluster {
                obs: vec![4, 5, 6, 7],
                local_ids: vec![vec![0, 0, 0, 0]],
                local_counts: vec![1],
            },
            TopCluster {
                obs: vec![8, 9, 10, 11],
                local_ids: vec![vec![0, 0, 0, 0]],
                local_counts: vec![1],
            },
        ];
        let (gh_z, gh_lnw) = gauss_hermite_normal_log(7);
        let data = MeGlmData {
            ln_factorials: MeGlmData::ln_factorials(family, &y),
            least_ln_dispersion: least_ln_dispersion(family, &y),
            shares: PanelShares::new(1, [4; 3].into_iter(), 7, |_| 0),
            last: Mutex::default(),
            family,
            x_mat,
            y,
            y_cat,
            n_cats,
            censor,
            off: vec![0.05; n],
            w: vec![1.0, 1.5, 1.0, 2.0, 1.0, 1.2, 1.0, 0.8, 1.0, 1.3, 1.0, 1.1],
            n,
            px,
            hierarchy: Hierarchy {
                n_groups: vec![3],
                group_stats: vec![(4.0, 4.0, 4.0)],
                top_clusters,
                crossed: false,
            },
            level_designs: vec![MixedLevelDesign {
                q: 1,
                cov: ReCovType::Independent,
                z_mat: vec![1.0; n],
                re_var_names: vec!["_cons".to_string()],
            }],
            n_quad: 7,
            gh_z,
            gh_lnw,
            intmethod,
        };
        (data, b_fix, b_full)
    }

    #[test]
    fn meglm_1d_and_fixed_analytic_hessians_match_fd_across_all_families() {
        for family in [
            MeFamily::Logit,
            MeFamily::Poisson,
            MeFamily::OLogit,
            MeFamily::OProbit,
            MeFamily::Tobit,
            MeFamily::NbMean,
            MeFamily::NbConstant,
        ] {
            for intmethod in [
                MeIntMethod::Ghermite,
                MeIntMethod::Mcaghermite,
                MeIntMethod::Mvaghermite,
            ] {
                let (data, b_fix, b_full) = make_1d_data(family, intmethod);
                // 1. Fixed-only analytical Hessian vs FD
                let fix_prob = MeGlmFixedProb { data: &data };
                let fix_d = fix_prob.derivs(&b_fix);
                let (fix_ll_ref, fix_g_ref) =
                    data.fixed_only_ll_and_grad(&b_fix).expect("fix grad");
                let fix_nh_fd = neg_hessian_from_grad(&b_fix, |x| {
                    data.fixed_only_ll_and_grad(x).expect("fix fd").1
                });
                assert!((fix_d.ll - fix_ll_ref).abs() < 1e-12, "{family:?} fix ll");
                for (j, (&got, &want)) in fix_d.grad.iter().zip(&fix_g_ref).enumerate() {
                    assert!((got - want).abs() < 1e-11, "{family:?} fix grad[{j}]");
                }
                for (idx, (&got, &want)) in fix_d.neg_h.iter().zip(&fix_nh_fd).enumerate() {
                    assert!(
                        (got - want).abs() < 1e-5,
                        "{family:?} fix neg_h[{idx}]: {got} vs {want}",
                    );
                }

                // 2. 1D quadrature analytical Hessian vs FD
                let (ll, grad, neg_h, adapts) =
                    data.eval_1d_ll_grad_neg_h(&b_full).expect("1d eval");
                let grad_ref = data
                    .total_1d_grad_with_adapts(&b_full, &adapts)
                    .expect("1d grad_ref");
                let nh_fd = neg_hessian_from_grad(&b_full, |x| {
                    data.total_1d_grad_with_adapts(x, &adapts).expect("1d fd")
                });
                let ll_frozen: f64 = adapts
                    .iter()
                    .enumerate()
                    .map(|(c, &ad)| {
                        data.eval_cluster_1d_ll_frozen(c, &b_full, ad)
                            .expect("ll_f")
                    })
                    .sum();
                assert!(
                    (ll - ll_frozen).abs() < 1e-11,
                    "{family:?} {intmethod:?} ll: {ll} vs {ll_frozen}"
                );
                for j in 0..b_full.len() {
                    assert!(
                        (grad[j] - grad_ref[j]).abs() < 1e-10,
                        "{family:?} {intmethod:?} grad[{j}]: {} vs {}",
                        grad[j],
                        grad_ref[j]
                    );
                }
                for idx in 0..neg_h.len() {
                    assert!(
                        (neg_h[idx] - nh_fd[idx]).abs() < 1e-5,
                        "{family:?} {intmethod:?} neg_h[{idx}]: {} vs {}",
                        neg_h[idx],
                        nh_fd[idx]
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod plain_cluster_tests {
    use super::*;

    /// The dense evaluation [`MixedModelData::add_plain_cluster`] replaced: every random-effects
    /// column of every row, a fresh allocation per matrix, one solve per regressor.
    fn dense_cluster(
        data: &MixedModelData,
        c_idx: usize,
        l_rel: &[Vec<f64>],
    ) -> Option<ClusterEval> {
        let cl = &data.hierarchy.top_clusters[c_idx];
        let ni = cl.obs.len();
        let px = data.px;
        let mut lvl_offsets = Vec::new();
        let mut q_c = 0usize;
        for (l, ld) in data.level_designs.iter().enumerate() {
            lvl_offsets.push(q_c);
            q_c += cl.local_counts[l] * ld.q;
        }
        let mut b_mat = vec![0.0; ni * q_c];
        for (k, &obs_i) in cl.obs.iter().enumerate() {
            for (l, ld) in data.level_designs.iter().enumerate() {
                let ql = ld.q;
                let col_off = lvl_offsets[l] + cl.local_ids[l][k] * ql;
                let zrow = &ld.z_mat[obs_i * ql..(obs_i + 1) * ql];
                for c in 0..ql {
                    let mut acc = 0.0;
                    for r in c..ql {
                        acc += zrow[r] * l_rel[l][r * ql + c];
                    }
                    b_mat[k * q_c + col_off + c] = acc;
                }
            }
        }
        // `M = I_{q_c} + B' B` (`q_c x q_c`), symmetric SPD
        let mut m_mat = vec![0.0; q_c * q_c];
        for a in 0..q_c {
            m_mat[a * q_c + a] = 1.0;
        }
        for k in 0..ni {
            let brow = &b_mat[k * q_c..(k + 1) * q_c];
            for a in 0..q_c {
                let ba = brow[a];
                if ba == 0.0 {
                    continue;
                }
                for c in a..q_c {
                    m_mat[a * q_c + c] += ba * brow[c];
                }
            }
        }
        for a in 0..q_c {
            for c in (a + 1)..q_c {
                m_mat[c * q_c + a] = m_mat[a * q_c + c];
            }
        }
        let chol_m = cholesky_lower(&m_mat, q_c)?;
        let logdet_v = cholesky_logdet(&chol_m, q_c);

        // Compute `B' X_c` (`q_c x px`) and `B' y_c` (`q_c`)
        let mut btx = vec![0.0; q_c * px];
        let mut bty = vec![0.0; q_c];
        let mut xvx = vec![0.0; px * px];
        let mut xvy = vec![0.0; px];
        let mut yvy = 0.0;
        for (k, &obs_i) in cl.obs.iter().enumerate() {
            let xrow = &data.x_mat[obs_i * px..(obs_i + 1) * px];
            let yi = data.y[obs_i];
            let brow = &b_mat[k * q_c..(k + 1) * q_c];
            yvy += yi * yi;
            for j in 0..px {
                let xj = xrow[j];
                xvy[j] += xj * yi;
                for m in j..px {
                    xvx[j * px + m] += xj * xrow[m];
                }
            }
            for a in 0..q_c {
                let ba = brow[a];
                if ba == 0.0 {
                    continue;
                }
                bty[a] += ba * yi;
                for j in 0..px {
                    btx[a * px + j] += ba * xrow[j];
                }
            }
        }
        for j in 0..px {
            for m in (j + 1)..px {
                xvx[m * px + j] = xvx[j * px + m];
            }
        }

        // Solve `L_M * u_y = B' y_c` and `L_M * U_X = B' X_c`
        let uy = cholesky_solve_lower(&chol_m, &bty, q_c);
        let mut ux = vec![0.0; q_c * px];
        let mut col_buf = vec![0.0; q_c];
        for j in 0..px {
            for a in 0..q_c {
                col_buf[a] = btx[a * px + j];
            }
            let sol = cholesky_solve_lower(&chol_m, &col_buf, q_c);
            for a in 0..q_c {
                ux[a * px + j] = sol[a];
            }
        }

        // Woodbury update: `V^{-1} = I - B M^{-1} B'`, so:
        // `y' V^{-1} y = y'y - ||u_y||^2`, `X' V^{-1} y = X'y - U_X' u_y`, `X' V^{-1} X = X'X - U_X' U_X`
        let uy_norm2: f64 = uy.iter().map(|v| v * v).sum();
        yvy -= uy_norm2;
        for j in 0..px {
            let mut dot_y = 0.0;
            for a in 0..q_c {
                dot_y += ux[a * px + j] * uy[a];
            }
            xvy[j] -= dot_y;
            for m in j..px {
                let mut dot_x = 0.0;
                for a in 0..q_c {
                    dot_x += ux[a * px + j] * ux[a * px + m];
                }
                xvx[j * px + m] -= dot_x;
            }
        }
        for j in 0..px {
            for m in (j + 1)..px {
                xvx[m * px + j] = xvx[j * px + m];
            }
        }

        Some(ClusterEval {
            xvx,
            xvy,
            yvy,
            logdet_v,
            eff_n: ni as f64,
        })
    }

    /// Small deterministic generator; one draw in eight is exactly zero.
    pub(super) struct Draws(pub(super) u64);

    impl Draws {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 >> 11
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }

        pub(super) fn value(&mut self) -> f64 {
            if self.below(8) == 0 {
                return 0.0;
            }
            (self.next() as f64 / (1u64 << 53) as f64 - 0.5) * 3.7
        }
    }

    /// Nested model with `clusters` top-level groups, up to three subgroups per nested level, rows
    /// of the clusters interleaved, and `qs[l]` random effects at level `l`.
    pub(super) fn model(
        seed: u64,
        clusters: usize,
        px: usize,
        qs: &[usize],
        reml: bool,
    ) -> MixedModelData {
        let mut rng = Draws(seed);
        let sizes: Vec<usize> = (0..clusters).map(|_| 1 + rng.below(9)).collect();
        let n: usize = sizes.iter().sum();
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            order.swap(i, rng.below(i + 1));
        }
        let mut taken = order.into_iter();
        let top_clusters: Vec<TopCluster> = sizes
            .iter()
            .map(|&ni| {
                let mut obs: Vec<usize> = taken.by_ref().take(ni).collect();
                obs.sort_unstable();
                let (mut local_counts, mut local_ids) = (Vec::new(), Vec::new());
                for l in 0..qs.len() {
                    let groups = if l == 0 { 1 } else { 1 + rng.below(3) };
                    local_counts.push(groups);
                    local_ids.push((0..ni).map(|_| rng.below(groups)).collect());
                }
                TopCluster {
                    obs,
                    local_counts,
                    local_ids,
                }
            })
            .collect();
        let level_designs = qs
            .iter()
            .map(|&q| MixedLevelDesign {
                cov: ReCovType::Unstructured,
                z_mat: (0..n * q)
                    .map(|i| if i % q == 0 { 1.0 } else { rng.value() })
                    .collect(),
                q,
                re_var_names: Vec::new(),
            })
            .collect();
        MixedModelData {
            x_mat: (0..n * px).map(|_| rng.value()).collect(),
            y: (0..n).map(|_| rng.value()).collect(),
            n,
            px,
            hierarchy: Hierarchy {
                n_groups: Vec::new(),
                group_stats: Vec::new(),
                top_clusters,
                crossed: false,
            },
            level_designs,
            ar1_time: None,
            reml,
            obs_weights: None,
            level_weights: None,
            sparse: false,
            moments: Vec::new(),
            products: None,
        }
    }

    pub(super) fn theta(data: &MixedModelData, rng: &mut Draws) -> Vec<f64> {
        (0..data.k_re()).map(|_| rng.value()).collect()
    }

    pub(super) fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    fn eval_bits(ev: &ClusterEval) -> Vec<u64> {
        let mut out = bits(&ev.xvx);
        out.extend(bits(&ev.xvy));
        out.extend(bits(&[ev.yvy, ev.logdet_v, ev.eff_n]));
        out
    }

    const SHAPES: [&[usize]; 7] = [&[], &[0], &[1], &[2], &[1, 1], &[3, 2], &[0, 2, 1]];

    #[test]
    fn plain_clusters_match_the_dense_evaluation() {
        for (s, qs) in SHAPES.iter().enumerate() {
            for px in [0usize, 1, 2, 7, 18] {
                let mut data = model(977 + s as u64 * 31 + px as u64, 6, px, qs, false);
                let mut rng = Draws(5 + px as u64);
                let l_rel = data.level_choleskys(&theta(&data, &mut rng)).unwrap();
                for cached in [false, true] {
                    if cached {
                        data.cache_moments();
                    }
                    assert_eq!(cached, !data.moments.is_empty());
                    let (mut work, mut packed) = (ClusterWork::default(), Vec::new());
                    let mut ev = ClusterEval::zeroed(px);
                    let mut total = ClusterEval::zeroed(px);
                    for c in 0..data.hierarchy.top_clusters.len() {
                        let want = dense_cluster(&data, c, &l_rel).unwrap();
                        data.eval_cluster(c, &l_rel, None, &mut work, &mut packed, &mut ev)
                            .unwrap();
                        assert_eq!(eval_bits(&ev), eval_bits(&want), "{qs:?} px={px} c={c}");
                        for (t, v) in total.xvx.iter_mut().zip(&want.xvx) {
                            *t += v;
                        }
                        for (t, v) in total.xvy.iter_mut().zip(&want.xvy) {
                            *t += v;
                        }
                        total.yvy += want.yvy;
                        total.logdet_v += want.logdet_v;
                        total.eff_n += want.eff_n;
                    }
                    let all = data.eval_all_clusters(&l_rel, None).unwrap();
                    assert_eq!(eval_bits(&all), eval_bits(&total), "{qs:?} px={px}");
                }
            }
        }
    }

    #[test]
    fn overflowing_random_effects_are_refused_like_the_dense_evaluation() {
        let mut data = model(41, 4, 3, &[2, 1], false);
        data.cache_moments();
        for bad in [f64::INFINITY, f64::NAN, 1e200] {
            for at in 0..data.level_designs[0].z_mat.len() {
                let kept = data.level_designs[0].z_mat[at];
                data.level_designs[0].z_mat[at] = bad;
                let l_rel = data.level_choleskys(&[0.1, 0.2, 0.3, 0.4]).unwrap();
                let dense: Vec<bool> = (0..4)
                    .map(|c| dense_cluster(&data, c, &l_rel).is_some())
                    .collect();
                assert!(dense.contains(&false), "{bad} at {at}");
                let (mut work, mut packed) = (ClusterWork::default(), Vec::new());
                let mut ev = ClusterEval::zeroed(3);
                for (c, &ok) in dense.iter().enumerate() {
                    let got = data.eval_cluster(c, &l_rel, None, &mut work, &mut packed, &mut ev);
                    assert_eq!(got.is_some(), ok, "{bad} at {at} c={c}");
                }
                assert!(data.eval_all_clusters(&l_rel, None).is_none());
                data.level_designs[0].z_mat[at] = kept;
            }
        }
    }

    /// Per-cluster log-likelihoods as one full evaluation per parameter vector computes them.
    fn dense_lls(data: &MixedModelData, beta: &[f64], theta_abs: &[f64], ls: f64) -> Vec<f64> {
        let l_rel = data
            .level_choleskys(&data.abs_to_rel(theta_abs, ls))
            .unwrap();
        let inv_sig2 = 1.0 / (2.0 * ls).exp();
        let two_pi_ln = (2.0 * std::f64::consts::PI).ln();
        (0..data.hierarchy.top_clusters.len())
            .map(|c| {
                let ev = dense_cluster(data, c, &l_rel).unwrap();
                let mut qf = ev.yvy;
                for j in 0..data.px {
                    qf -= 2.0 * beta[j] * ev.xvy[j];
                    let row = &ev.xvx[j * data.px..(j + 1) * data.px];
                    qf += beta[j] * row.iter().zip(beta).map(|(a, b)| a * b).sum::<f64>();
                }
                -0.5 * (ev.eff_n * (two_pi_ln + 2.0 * ls) + ev.logdet_v + qf * inv_sig2)
            })
            .collect()
    }

    #[test]
    fn scores_match_one_evaluation_per_shifted_parameter() {
        for (reml, qs) in [(false, &[2usize][..]), (true, &[1, 2]), (true, &[1])] {
            let mut data = model(7 + qs.len() as u64, 25, 5, qs, reml);
            data.cache_moments();
            let mut rng = Draws(99);
            let (beta, th, ls) = (
                (0..5).map(|_| rng.value()).collect::<Vec<_>>(),
                theta(&data, &mut rng),
                -0.37,
            );
            let scores = mixed_cluster_scores(&data, &beta, &th, ls);
            let (kr, g0) = (th.len(), data.hierarchy.top_clusters.len());
            let p_all = 5 + kr + 1;
            let psi: Vec<f64> = beta.iter().chain(&th).copied().chain([ls]).collect();
            let sig_e = ls.exp();
            for j in 0..p_all {
                // Coefficients and unstructured correlations step relative to the residual SD.
                let mut base = if j < 5 { sig_e } else { 1.0 };
                let mut off = 5;
                for ld in &data.level_designs {
                    let np = ld.cov.n_params(ld.q);
                    if (off + ld.q..off + np).contains(&j) {
                        base = sig_e;
                    }
                    off += np;
                }
                let h = 1e-6 * psi[j].abs().max(base);
                let at = |h: f64| {
                    let mut p = psi.clone();
                    p[j] += h;
                    dense_lls(&data, &p[..5], &p[5..5 + kr], p[5 + kr])
                };
                let (up, down) = (at(h), at(-h));
                for c in 0..g0 {
                    let want = (up[c] - down[c]) / (2.0 * h);
                    assert_eq!(
                        scores[c * p_all + j].to_bits(),
                        want.to_bits(),
                        "c={c} j={j}"
                    );
                }
            }
        }
    }

    /// The factorization [`cholesky_lower`] computes for small matrices, for any order.
    fn cholesky_by_dot_products(a: &[f64], dim: usize) -> Option<Vec<f64>> {
        let mut l = vec![0.0; dim * dim];
        for i in 0..dim {
            for j in 0..=i {
                let mut sum = a[i * dim + j];
                for k in 0..j {
                    sum -= l[i * dim + k] * l[j * dim + k];
                }
                if i == j {
                    if !sum.is_finite() || sum <= 0.0 {
                        return None;
                    }
                    l[i * dim + i] = sum.sqrt();
                } else {
                    l[i * dim + j] = sum / l[j * dim + j];
                }
            }
        }
        Some(l)
    }

    #[test]
    fn wide_factorizations_have_the_bits_of_one_element_at_a_time() {
        let mut rng = Draws(4242);
        for dim in [1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 64, 65, 100] {
            let root: Vec<f64> = (0..dim * dim).map(|_| rng.value()).collect();
            let mut a = vec![0.0; dim * dim];
            for i in 0..dim {
                for j in 0..dim {
                    let (ri, rj) = (&root[i * dim..(i + 1) * dim], &root[j * dim..(j + 1) * dim]);
                    a[i * dim + j] = dot(ri, rj) + if i == j { 1.0 } else { 0.0 };
                }
            }
            let l = cholesky_by_dot_products(&a, dim).unwrap();
            assert_eq!(bits(&cholesky_lower(&a, dim).unwrap()), bits(&l), "{dim}");

            // Columns behind the matrix become `L^{-1} C`.
            let extra = 3;
            let width = dim + extra;
            let c: Vec<f64> = (0..dim * extra).map(|_| rng.value()).collect();
            let mut m = Vec::new();
            for i in 0..dim {
                m.extend_from_slice(&a[i * dim..(i + 1) * dim]);
                m.extend_from_slice(&c[i * extra..(i + 1) * extra]);
            }
            assert!(factor_upper(&mut m, dim, width));
            for e in 0..extra {
                let col: Vec<f64> = (0..dim).map(|i| c[i * extra + e]).collect();
                let got: Vec<f64> = (0..dim).map(|i| m[i * width + dim + e]).collect();
                let want = cholesky_solve_lower(&l, &col, dim);
                assert_eq!(bits(&got), bits(&want), "{dim}");
            }

            let inv = cholesky_inv(&l, dim);
            for j in 0..dim {
                let mut unit = vec![0.0; dim];
                unit[j] = 1.0;
                let got: Vec<f64> = (0..dim).map(|i| inv[i * dim + j]).collect();
                let want = cholesky_solve(&l, &unit, dim);
                assert_eq!(bits(&got), bits(&want), "{dim} {j}");
            }

            for (at, bad) in [(0, f64::NAN), (dim / 2, -1.0), (dim - 1, f64::INFINITY)] {
                let mut refused = a.clone();
                refused[at * dim + at] = bad;
                assert!(cholesky_by_dot_products(&refused, dim).is_none());
                assert!(cholesky_lower(&refused, dim).is_none(), "{dim} {at} {bad}");
            }
        }
    }

    /// [`model`] with `per` observations in every top-level group, whose levels are nested: every
    /// group has up to three groups of the next level inside it.
    fn nested_model(seed: u64, per: usize, qs: &[usize], reml: bool) -> MixedModelData {
        let mut data = model(seed, 1, 3, qs, reml);
        let mut rng = Draws(seed + 1);
        let n = 3 * per;
        data.n = n;
        data.x_mat = (0..n * data.px).map(|_| rng.value()).collect();
        data.y = (0..n).map(|_| rng.value()).collect();
        for ld in &mut data.level_designs {
            let entry = |i: usize| {
                if i.is_multiple_of(ld.q) {
                    1.0
                } else {
                    rng.value()
                }
            };
            ld.z_mat = (0..n * ld.q).map(entry).collect();
        }
        data.hierarchy.top_clusters = (0..3)
            .map(|top| {
                let mut local_ids = vec![vec![0; per]];
                let mut local_counts = vec![1];
                for l in 1..qs.len() {
                    let mut seen: Vec<usize> = Vec::new();
                    let ids = (0..per).map(|k| {
                        let key = local_ids[l - 1][k] * 3 + rng.below(3);
                        let at = seen.iter().position(|&s| s == key);
                        at.unwrap_or_else(|| {
                            seen.push(key);
                            seen.len() - 1
                        })
                    });
                    let ids = ids.collect();
                    local_ids.push(ids);
                    local_counts.push(seen.len());
                }
                TopCluster {
                    obs: (0..per).map(|k| 3 * k + top).collect(),
                    local_counts,
                    local_ids,
                }
            })
            .collect();
        data
    }

    fn assert_close(got: &[f64], want: &[f64], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-10 * w.abs().max(1.0), "{what}: {g} {w}");
        }
    }

    #[test]
    fn nested_groups_in_sparse_order_match_the_dense_matrix() {
        let shapes: [&[usize]; 7] = [
            &[1],
            &[1, 1],
            &[2, 1],
            &[1, 2],
            &[0, 2, 1],
            &[1, 0, 1],
            &[1, 2, 1, 1],
        ];
        for (s, qs) in shapes.iter().enumerate() {
            for (per, reml) in [(1, false), (6, true), (60, false), (90, true)] {
                let mut data = nested_model(31 + s as u64, per, qs, reml);
                let what = format!("{qs:?} {per}");
                let mut rng = Draws(17);
                let th = theta(&data, &mut rng);
                let l_rel = data.level_choleskys(&th).unwrap();
                let dense = data.eval_all_clusters(&l_rel, None).unwrap();
                // These clusters have up to 43 effects, so some are factored in blocks of rows.
                let (mut work, mut packed) = (ClusterWork::default(), Vec::new());
                let mut ev = ClusterEval::zeroed(data.px);
                for c in 0..3 {
                    data.eval_cluster(c, &l_rel, None, &mut work, &mut packed, &mut ev)
                        .unwrap();
                    let want = dense_cluster(&data, c, &l_rel).unwrap();
                    assert_eq!(eval_bits(&ev), eval_bits(&want), "{what}");
                }
                let scales = |ld: &MixedLevelDesign| ReLevelTransform {
                    scales: (0..ld.q).map(|c| 1.0 + c as f64).collect(),
                    cons_col: None,
                    means: vec![0.0; ld.q],
                };
                let transforms: Vec<_> = data.level_designs.iter().map(scales).collect();
                let blups = |data: &MixedModelData| {
                    let beta = [0.2, -0.4, 0.7];
                    let (est, se) = data
                        .compute_blups(&beta, &th, 0.0, &dense.xvx, &transforms)
                        .unwrap();
                    [est.concat(), se.concat()].concat()
                };
                let dense_blups = blups(&data);
                data.sparse = true;
                let sparse = data.eval_all_clusters(&l_rel, None).unwrap();
                assert_close(&sparse.xvx, &dense.xvx, &what);
                assert_close(&sparse.xvy, &dense.xvy, &what);
                let ends = |ev: &ClusterEval| [ev.yvy, ev.logdet_v, ev.eff_n];
                assert_close(&ends(&sparse), &ends(&dense), &what);
                assert_close(&blups(&data), &dense_blups, &what);
            }
        }
    }

    /// The cost of a nested cluster grows with its number of groups, not with its cube.
    #[test]
    fn the_sparse_order_of_nested_groups_stores_a_few_elements_per_group() {
        let qs = [1, 1, 1];
        let data = nested_model(5, 4000, &qs, false);
        let l_rel = data.level_choleskys(&[0.1, 0.2, 0.3]).unwrap();
        let mut one = nested_model(5, 1, &qs, false);
        // One group at the top, 700 inside it and 1,400 inside those.
        one.hierarchy.top_clusters.truncate(1);
        let cl = &mut one.hierarchy.top_clusters[0];
        cl.obs = (0..2800).collect();
        cl.local_counts = vec![1, 700, 1400];
        // The groups are not in order in the data.
        let sub: Vec<usize> = (0..2800).map(|k| (k * 611) % 1400).collect();
        cl.local_ids = vec![vec![0; 2800], sub.iter().map(|g| g / 2).collect(), sub];
        let cl = &one.hierarchy.top_clusters[0];
        let effects = CrossedCluster::new(cl, &data.level_designs, &l_rel, true).unwrap();
        // Diagonal, the two groups inside every group in the middle, and the row of the top.
        assert_eq!(effects.chol.len(), 2101 + 1400 + 2100);
        assert!(dense_work(&one.hierarchy.top_clusters, &data.level_designs) > DENSE_WORK_MAX);
        assert!(dense_work(&data.hierarchy.top_clusters, &data.level_designs) < DENSE_WORK_MAX);
    }

    /// A fit that does not converge in the sparse order starts again with the dense matrix, on the
    /// same random numbers.
    #[test]
    fn a_fit_that_does_not_converge_in_sparse_order_gets_the_dense_result() {
        let mut s = StataSession::new(std::env::temp_dir());
        s.run_script(
            "
            clear
            set obs 240
            gen mid = mod(_n * 7, 30)
            gen top = mod(mid, 3)
            gen double x = mod(_n * 37, 101) / 50
            gen double y = x / 2 + top + mod(mid * 17, 13) / 6 + mod(_n * 53, 97) / 60
            ",
        )
        .unwrap();
        let model = "y x if runiform() < .9 || top: || mid:";
        for (options, same_bits) in [(", iterate(1)", true), ("", false)] {
            let rest = format!("{model}{options}");
            s.run_script("set seed 5").unwrap();
            let dense = exec_mixed_inner(&mut s, "mixed", &rest, f64::INFINITY, f64::INFINITY);
            s.run_script("matrix b = e(b)\nmatrix V = e(V)\nscalar conv = e(converged)")
                .unwrap();
            s.run_script("scalar next = runiform()\nset seed 5")
                .unwrap();
            let sparse = exec_mixed_inner(&mut s, "mixed", &rest, 0.0, f64::INFINITY);
            assert_eq!(sparse.is_ok(), dense.is_ok(), "{options}");
            let most = if same_bits { 0.0 } else { 1e-4 };
            s.run_script(&format!(
                "assert e(converged) == conv & conv == {}
                assert runiform() == next
                assert mreldif(e(b), b) <= {most} & mreldif(e(V), V) <= {most}",
                u8::from(!same_bits)
            ))
            .unwrap_or_else(|e| panic!("{options}: {e}"));
        }
    }

    #[test]
    fn a_coefficient_vector_that_overflows_does_not_affect_the_others() {
        let mut data = model(3, 8, 2, &[1], true);
        data.cache_moments();
        let betas = [vec![0.3, -0.2], vec![1e200, 0.0], vec![0.1, 0.4]];
        let (lls, _) = data.cluster_lls_at(&betas, &[-0.4], 0.2).unwrap();
        assert!(lls[1].is_none());
        for k in [0, 2] {
            let want = dense_lls(&data, &betas[k], &[-0.4], 0.2);
            assert_eq!(bits(lls[k].as_ref().unwrap()), bits(&want));
        }
    }
}
