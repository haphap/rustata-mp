//! `xtgls` — Cross-sectional time-series Feasible Generalized Least Squares (FGLS / IGLS).
//!
//! Clean-room Rust implementation verified strictly via black-box differential execution
//! against StataNow/SE 19.5 (`panels(iid|heteroskedastic|correlated)`,
//! `corr(independent|ar1|psar1)`, `igls`, `nmk`, `force`,
//! `rhotype(regress|freg|tscorr|dw|theil|nagar)`, `noconstant`, `iterate(#)`,
//! `tolerance(#)`, `[aweight]`, no-arg replay, and `by:` prefix).

use std::collections::BTreeMap;
use std::f64::consts::PI;

use crate::commands::{resolve_varlist, split_options};
use crate::dataset::StataNum;
use crate::dataset::ts_ops::{ts_delta, with_ts_columns};
use crate::estimation::count_censored::wald_model_test;
use crate::estimation::factor::FittedComponent;
use crate::estimation::group_numbers::places_by_key;
use crate::estimation::heavy_math::weighted_ols;
use crate::estimation::ml_common::{
    ModelDataSpec, abbrev, build_model_data, cross, embed, gather_x, invert_sym,
    is_ignorable_ml_option, mat_vec, put, put_macros, put_weight_macros, screen_collinear,
    symmetrize,
};
use crate::estimation::result::{
    DEFAULT_CONFIDENCE_LEVEL, DisplayOptions, EstimationResult, PredictionLink,
    abbreviated_display_option, is_level_option, parse_level_option,
};
use crate::estimation::sample::{SampleIndexMap, WeightKind};
use crate::runtime::ado_loader::{OptionToken, split_option_tokens};
use crate::session::{MatrixCell, SessionError, StataMatrix, StataMissing, StataSession};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GlsPanels {
    Iid,
    Heteroskedastic,
    Correlated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GlsCorr {
    Independent,
    Ar1,
    Psar1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GlsRhoType {
    Regress,
    Freg,
    Tscorr,
    Dw,
    Theil,
    Nagar,
}

impl GlsRhoType {
    fn as_stata(self) -> &'static str {
        match self {
            Self::Regress => "regress",
            Self::Freg => "freg",
            Self::Tscorr => "tscorr",
            Self::Dw => "dw",
            Self::Theil => "theil",
            Self::Nagar => "nagar",
        }
    }
}

#[derive(Debug, Clone)]
struct PanelGroup {
    /// Kept-sample row indices (`0..n`), ordered by time if timevar is present.
    rows: Vec<usize>,
    /// Time values aligned with `rows` (empty if no timevar).
    times: Vec<f64>,
}

/// Complete-diagonal-pivoting symmetric generalized inverse (matching Stata `invsym`)
/// together with rank and log-determinant over the swept positive pivots.
fn invsym_and_logdet(a: &[f64], n: usize) -> (Vec<f64>, usize, f64) {
    const ABS_TOL: f64 = 1e-19;
    const REL_TOL: f64 = 1e-9;
    if n == 0 {
        return (Vec::new(), 0, 0.0);
    }
    let mut m = a.to_vec();
    symmetrize(&mut m, n);
    let orig: Vec<f64> = (0..n).map(|i| m[i * n + i]).collect();
    let mut swept = vec![false; n];
    let mut rank = 0usize;
    let mut logdet = 0.0f64;

    for _ in 0..n {
        let mut best_k: Option<usize> = None;
        let mut best_d = 0.0f64;
        for k in 0..n {
            if swept[k] {
                continue;
            }
            let o = orig[k];
            let d = m[k * n + k];
            if o.is_finite()
                && d.is_finite()
                && o > ABS_TOL
                && d > ABS_TOL
                && d > REL_TOL * o
                && d > best_d
            {
                best_d = d;
                best_k = Some(k);
            }
        }
        let Some(k) = best_k else {
            break;
        };
        let d = m[k * n + k];
        swept[k] = true;
        rank += 1;
        logdet += d.ln();
        for i in 0..n {
            if i == k {
                continue;
            }
            let aik = m[i * n + k];
            if aik == 0.0 {
                continue;
            }
            let f = aik / d;
            for j in 0..n {
                if j == k {
                    continue;
                }
                m[i * n + j] -= f * m[k * n + j];
            }
        }
        for i in 0..n {
            if i == k {
                continue;
            }
            m[i * n + k] /= d;
            m[k * n + i] /= d;
        }
        m[k * n + k] = -1.0 / d;
    }

    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        if !swept[i] {
            continue;
        }
        for j in 0..n {
            if !swept[j] {
                continue;
            }
            inv[i * n + j] = -m[i * n + j];
        }
    }
    symmetrize(&mut inv, n);
    (inv, rank, logdet)
}

fn stata_matrix_from_vals(
    rows: usize,
    cols: usize,
    row_names: &[String],
    col_names: &[String],
    vals: &[f64],
) -> StataMatrix {
    StataMatrix {
        rows,
        cols,
        row_stripes: row_names
            .iter()
            .map(|r| (String::new(), r.clone()))
            .collect(),
        col_stripes: col_names
            .iter()
            .map(|c| (String::new(), c.clone()))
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

fn build_panels(
    session: &StataSession,
    panel_var: &str,
    time_var: Option<&str>,
    sample: &SampleIndexMap,
    check_repeated_time: bool,
) -> Result<Vec<PanelGroup>, SessionError> {
    let ds = session.dataset();
    let pcol = ds
        .variable(panel_var)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {panel_var} not found")))?;
    let tcol = if let Some(tv) = time_var {
        Some(
            ds.variable(tv)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {tv} not found")))?,
        )
    } else {
        None
    };

    let kept = sample.kept_rows();
    let by_key = places_by_key(pcol.data(), kept);
    let mut panels = Vec::with_capacity(by_key.len());
    for (key, places) in by_key {
        if key.is_none() {
            return Err(SessionError::runtime(459, "missing panel variable value"));
        }
        let mut entries: Vec<(usize, Option<f64>)> = Vec::with_capacity(places.len());
        for ki in places {
            let orig_row = kept[ki];
            let tv = if let Some(tc) = tcol {
                match tc.data().get_num(orig_row) {
                    Some(StataNum::Finite(v)) => Some(v),
                    _ => {
                        if check_repeated_time {
                            return Err(SessionError::runtime(459, "missing time variable value"));
                        }
                        None
                    }
                }
            } else {
                None
            };
            entries.push((ki, tv));
        }
        let has_all_times = tcol.is_some() && entries.iter().all(|e| e.1.is_some());
        if has_all_times {
            entries.sort_by(|a, b| a.1.unwrap_or(0.0).total_cmp(&b.1.unwrap_or(0.0)));
            if check_repeated_time {
                for win in entries.windows(2) {
                    if win[0].1.unwrap_or(0.0).to_bits() == win[1].1.unwrap_or(0.0).to_bits() {
                        return Err(SessionError::runtime(
                            451,
                            "repeated time values within panel",
                        ));
                    }
                }
            }
        }
        let mut rows = Vec::with_capacity(entries.len());
        let mut times = Vec::with_capacity(if has_all_times { entries.len() } else { 0 });
        for (ki, tv) in entries {
            rows.push(ki);
            if has_all_times && let Some(t) = tv {
                times.push(t);
            }
        }
        panels.push(PanelGroup { rows, times });
    }
    Ok(panels)
}

fn estimate_panel_rho(
    pg: &PanelGroup,
    resids: &[f64],
    rhotype: GlsRhoType,
    k_slopes: usize,
) -> Option<f64> {
    let t_len = pg.rows.len();
    if t_len < 2 {
        return Some(0.0);
    }
    let mut sum_prod = 0.0;
    let mut sum_prev2 = 0.0;
    let mut sum_curr2 = 0.0;
    let mut sum_diff2 = 0.0;
    let mut sum_all2 = 0.0;
    for &r in &pg.rows {
        let e = resids[r];
        sum_all2 += e * e;
    }
    for k in 1..t_len {
        let ep = resids[pg.rows[k - 1]];
        let ec = resids[pg.rows[k]];
        sum_prod += ec * ep;
        sum_prev2 += ep * ep;
        sum_curr2 += ec * ec;
        let d = ec - ep;
        sum_diff2 += d * d;
    }
    let tf = t_len as f64;
    let kf = k_slopes as f64;
    let rho = match rhotype {
        GlsRhoType::Regress => {
            if sum_prev2 > 0.0 {
                sum_prod / sum_prev2
            } else {
                0.0
            }
        }
        GlsRhoType::Freg => {
            if sum_curr2 > 0.0 {
                sum_prod / sum_curr2
            } else {
                0.0
            }
        }
        GlsRhoType::Tscorr => {
            if sum_all2 > 0.0 {
                sum_prod / sum_all2
            } else {
                0.0
            }
        }
        GlsRhoType::Dw => {
            if sum_all2 > 0.0 {
                1.0 - 0.5 * sum_diff2 / sum_all2
            } else {
                0.0
            }
        }
        GlsRhoType::Theil => {
            if sum_all2 > 0.0 && tf > 1.0 {
                (sum_prod / sum_all2) * ((tf - kf) / (tf - 1.0))
            } else {
                0.0
            }
        }
        GlsRhoType::Nagar => {
            let denom = tf * tf - kf * kf;
            if denom.abs() <= 1e-12 {
                return None;
            }
            if sum_all2 > 0.0 {
                let rho_dw = 1.0 - 0.5 * sum_diff2 / sum_all2;
                (tf * tf * rho_dw + kf * kf) / denom
            } else {
                0.0
            }
        }
    };
    Some(rho)
}

fn format_stata_rho(r: f64) -> String {
    if !r.is_finite() {
        return ".".to_string();
    }
    let r = if r == 0.0 { 0.0 } else { r };
    let s = format!("{r:.16}");
    let trimmed = if s.contains('.') {
        let t = s.trim_end_matches('0');
        t.strip_suffix('.').unwrap_or(t)
    } else {
        s.as_str()
    };
    if let Some(rest) = trimmed.strip_prefix("0.") {
        format!(".{rest}")
    } else if let Some(rest) = trimmed.strip_prefix("-0.") {
        format!("-.{rest}")
    } else if trimmed == "-0" || trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

fn resolve_xtgls_decl_var(session: &StataSession, raw: &str) -> Result<String, SessionError> {
    let vars = resolve_varlist(session.dataset(), raw, false)?;
    match vars.as_slice() {
        [v] => Ok(v.clone()),
        [] => Err(SessionError::runtime(100, "varlist required")),
        _ => Err(SessionError::runtime(103, "too many variables specified")),
    }
}

fn mreldif(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs() / (y.abs() + 1.0))
        .fold(0.0f64, f64::max)
}

fn is_xtgls_ignorable_option(lower: &str) -> bool {
    if abbrev(lower, "noheader", 5) {
        return false;
    }
    is_ignorable_ml_option(lower)
        || matches!(
            lower,
            "nolog"
                | "log"
                | "noomitted"
                | "vsquish"
                | "baselevels"
                | "allbaselevels"
                | "noemptycells"
                | "fvwrap"
                | "fvwrapon"
                | "cformat"
                | "pformat"
                | "sformat"
                | "nolstretch"
                | "coeflegend"
                | "display"
                | "nodisplay"
        )
}

/// Execute `xtgls depvar [indepvars] [if] [in] [aweight] [, panels() corr() igls nmk force rhotype() noconstant iterate() tolerance() level() ...]`.
pub fn exec_xtgls(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_ts_columns(session, true, |session| exec_xtgls_inner(session, rest))
}

#[allow(clippy::too_many_lines)]
fn exec_xtgls_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut panels_opt = GlsPanels::Iid;
    let mut corr_opt = GlsCorr::Independent;
    let mut rhotype = GlsRhoType::Regress;
    let mut rhotype_specified = false;
    let mut igls = false;
    let mut nmk = false;
    let mut force = false;
    let mut noconstant = false;
    let mut iterate_opt: Option<usize> = None;
    let mut tol = 1e-7f64;
    let mut level = DEFAULT_CONFIDENCE_LEVEL;
    let mut display = DisplayOptions::default();
    let mut i_opt: Option<String> = None;
    let mut t_opt: Option<String> = None;

    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "panels", 1) {
            let v = arg
                .as_deref()
                .ok_or_else(|| SessionError::runtime(198, "panels() requires an argument"))?;
            let v = super::xt_heavy::first_choice_word(v);
            if v.is_empty() || abbrev(v, "iid", 1) {
                panels_opt = GlsPanels::Iid;
            } else if abbrev(v, "heteroskedastic", 1) || abbrev(v, "heteroscedastic", 1) {
                panels_opt = GlsPanels::Heteroskedastic;
            } else if abbrev(v, "correlated", 1) {
                panels_opt = GlsPanels::Correlated;
            } else {
                return Err(SessionError::runtime(
                    198,
                    format!("panels({v}) not allowed"),
                ));
            }
        } else if abbrev(&lower, "corr", 1) {
            let v = arg
                .as_deref()
                .ok_or_else(|| SessionError::runtime(198, "corr() requires an argument"))?;
            let v = super::xt_heavy::first_choice_word(v);
            if v.is_empty() || abbrev(v, "independent", 1) {
                corr_opt = GlsCorr::Independent;
            } else if abbrev(v, "ar1", 1) {
                corr_opt = GlsCorr::Ar1;
            } else if abbrev(v, "psar1", 1) {
                corr_opt = GlsCorr::Psar1;
            } else {
                return Err(SessionError::runtime(198, format!("corr({v}) not allowed")));
            }
        } else if abbrev(&lower, "rhotype", 3) {
            let v = arg
                .as_deref()
                .ok_or_else(|| SessionError::runtime(198, "rhotype() requires an argument"))?
                .trim();
            if abbrev(v, "regress", 3) {
                rhotype = GlsRhoType::Regress;
            } else if abbrev(v, "freg", 4) {
                rhotype = GlsRhoType::Freg;
            } else if abbrev(v, "tscorr", 3) {
                rhotype = GlsRhoType::Tscorr;
            } else if v == "dw" {
                rhotype = GlsRhoType::Dw;
            } else if abbrev(v, "theil", 2) {
                rhotype = GlsRhoType::Theil;
            } else if abbrev(v, "nagar", 3) {
                rhotype = GlsRhoType::Nagar;
            } else {
                return Err(SessionError::runtime(
                    198,
                    format!("rhotype({v}) not allowed"),
                ));
            }
            rhotype_specified = true;
        } else if lower == "i" {
            let s = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::runtime(198, "i() requires a variable name"))?;
            i_opt = Some(s.to_string());
        } else if lower == "t" {
            let s = arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::runtime(198, "t() requires a variable name"))?;
            t_opt = Some(s.to_string());
        } else if lower == "igls" && arg.is_none() {
            igls = true;
        } else if lower == "nmk" && arg.is_none() {
            nmk = true;
        } else if lower == "force" && arg.is_none() {
            force = true;
        } else if abbrev(&lower, "noconstant", 5) && arg.is_none() {
            noconstant = true;
        } else if abbrev(&lower, "iterate", 4) {
            let s = arg
                .as_deref()
                .ok_or_else(|| SessionError::runtime(198, "iterate() requires an integer"))?
                .trim();
            let v: i64 = s
                .parse()
                .map_err(|_| SessionError::runtime(198, format!("invalid iterate({s})")))?;
            if v <= 0 {
                return Err(SessionError::runtime(
                    198,
                    "iterate() must be a positive integer",
                ));
            }
            iterate_opt = Some(v as usize);
        } else if abbrev(&lower, "tolerance", 3) {
            let s = arg
                .as_deref()
                .ok_or_else(|| SessionError::runtime(198, "tolerance() requires a number"))?
                .trim();
            let v: f64 = s
                .parse()
                .map_err(|_| SessionError::runtime(198, format!("invalid tolerance({s})")))?;
            if !v.is_finite() {
                return Err(SessionError::runtime(
                    198,
                    format!("invalid tolerance({s})"),
                ));
            }
            tol = v;
        } else if is_level_option(&lower) {
            level = parse_level_option(arg.as_deref())?;
        } else if !abbrev(&lower, "noheader", 5)
            && let Some(d) = abbreviated_display_option(&lower)
            && arg.is_none()
        {
            display.set(d);
        } else if is_xtgls_ignorable_option(&lower) {
            // Display/log no-op
        } else if abbrev(&lower, "constraints", 4) {
            return Err(SessionError::not_implemented("xtgls constraints()"));
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }

    if rhotype_specified && corr_opt == GlsCorr::Independent {
        return Err(SessionError::runtime(
            198,
            "rhotype() requires corr(ar1) or corr(psar1)",
        ));
    }

    // No-argument replay
    if main_raw.trim().is_empty() {
        let Some(est) = session.active_estimation().cloned() else {
            return Err(SessionError::runtime(301, "last estimates not found"));
        };
        if est.cmd != "xtgls" {
            return Err(SessionError::runtime(301, "last estimates not found"));
        }
        return est.publish_owned_with_display(session, level, display);
    }

    // Panel / time variable declarations (supporting legacy `i()` / `t()` options as side effect)
    let panel_var = if let Some(ref raw_i) = i_opt {
        let pv = resolve_xtgls_decl_var(session, raw_i)?;
        session.dataset_mut().set_ts_panel(Some(pv.clone()));
        pv
    } else {
        session
            .dataset()
            .ts_panel()
            .map(str::to_string)
            .ok_or_else(|| {
                SessionError::runtime(459, "panel variable not set; use xtset varname ...")
            })?
    };
    // Black-box Stata 19.5: other models neither read the time nor declare that of `t()`.
    let need_tvar = corr_opt != GlsCorr::Independent || panels_opt == GlsPanels::Correlated;
    let time_var_opt = if let Some(ref raw_t) = t_opt {
        let tv = resolve_xtgls_decl_var(session, raw_t)?;
        need_tvar.then(|| session.dataset_mut().set_ts_var(Some(tv.clone())));
        need_tvar.then_some(tv)
    } else {
        let time = session.dataset().ts_var().filter(|_| need_tvar);
        time.map(str::to_string)
    };
    if need_tvar && time_var_opt.is_none() {
        return Err(SessionError::runtime(
            459,
            "time variable not set; use xtset varname timevar",
        ));
    }

    let extra_any = vec![panel_var.clone()];
    let mut extra_num = Vec::new();
    if need_tvar && let Some(ref tv) = time_var_opt {
        extra_num.push(tv.clone());
    }

    let mut data = build_model_data(
        session,
        main_raw,
        &ModelDataSpec {
            eq_is_depvar: false,
            include_constant: !noconstant,
            extra_numeric: &extra_num,
            extra_any: &extra_any,
            allowed_weights: &[WeightKind::Analytic],
            deferred_weights: &[],
            has_depvar: true,
        },
    )?;

    let delta = ts_delta(session.dataset()).max(1e-12);
    let raw_panels = build_panels(
        session,
        &panel_var,
        time_var_opt.as_deref(),
        &data.sample,
        need_tvar,
    )?;

    // For AR(1) / PSAR(1), Stata drops singleton panels (T_i == 1) from the estimation sample.
    let mut kept_mask = data.sample.kept_mask();
    let mut panels: Vec<PanelGroup> = Vec::with_capacity(raw_panels.len());
    let mut active_rows: Vec<usize> = Vec::new();
    let mut old_to_new: Vec<Option<usize>> = vec![None; data.sample.n_kept()];
    for pg in raw_panels {
        if corr_opt != GlsCorr::Independent && pg.rows.len() < 2 {
            for &ki in &pg.rows {
                let orig = data.sample.kept_rows()[ki];
                kept_mask[orig] = false;
            }
            continue;
        }
        let mut new_rows = Vec::with_capacity(pg.rows.len());
        for &ki in &pg.rows {
            let idx = active_rows.len();
            old_to_new[ki] = Some(idx);
            active_rows.push(ki);
            new_rows.push(idx);
        }
        panels.push(PanelGroup {
            rows: new_rows,
            times: pg.times,
        });
    }

    let n = active_rows.len();
    let n_g = panels.len();
    if n == 0 || n_g == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    // Stata/SE caps `e(Sigma)` at matsize 11,000 panels (`r(915)`), guarding against
    // multi-GB `n_g x n_g` allocations.
    if n_g > 11_000 {
        return Err(SessionError::runtime(
            915,
            "matsize too small; number of panels exceeds 11,000",
        ));
    }

    // Validate time spacing & panel balance requirements.
    if corr_opt != GlsCorr::Independent && !force {
        let tol_dt = 1e-6 * delta.abs().max(1.0);
        for pg in &panels {
            for k in 1..pg.times.len() {
                if ((pg.times[k] - pg.times[k - 1]) - delta).abs() > tol_dt {
                    return Err(SessionError::runtime(
                        459,
                        "time variable must be regularly spaced; use the force option to override",
                    ));
                }
            }
        }
    }

    let g_min_u = panels.iter().map(|p| p.rows.len()).min().unwrap_or(0);
    let g_max_u = panels.iter().map(|p| p.rows.len()).max().unwrap_or(0);
    if panels_opt == GlsPanels::Correlated {
        if g_min_u != g_max_u || g_min_u == 0 {
            return Err(SessionError::runtime(
                459,
                "panels must be balanced for panels(correlated)",
            ));
        }
        if !force {
            let ref_times = &panels[0].times;
            for pg in &panels[1..] {
                let same = pg.times.len() == ref_times.len()
                    && pg
                        .times
                        .iter()
                        .zip(ref_times)
                        .all(|(a, b)| (a - b).abs() <= 1e-9 * b.abs().max(1.0));
                if !same {
                    return Err(SessionError::runtime(
                        459,
                        "panels must be balanced with identical time periods; use the force option to override",
                    ));
                }
            }
        }
    }

    // Extract surviving active rows for weights and y; normalize aweights to sum to N.
    let has_w = data.weight.is_some();
    let mut w: Vec<f64> = active_rows.iter().map(|&ki| data.w[ki]).collect();
    if has_w {
        let sum_w: f64 = w.iter().sum();
        if sum_w <= 0.0 {
            return Err(SessionError::runtime(2000, "no observations"));
        }
        let scale = (n as f64) / sum_w;
        for wi in &mut w {
            *wi *= scale;
        }
    }

    // Collinearity screening on active rows (`data.w` is indexed by `data.sample` row indices).
    let kept = screen_collinear(&mut data.expanded, &active_rows, &data.w, !noconstant);
    let px = kept.len();
    if px == 0 {
        return Err(SessionError::runtime(498, "xtgls: no regressors remaining"));
    }

    let mut x_sw = gather_x(&data.expanded, &active_rows, &kept);
    let mut y_sw: Vec<f64> = active_rows.iter().map(|&ki| data.y[ki]).collect();
    if has_w {
        for i in 0..n {
            let swi = w[i].max(0.0).sqrt();
            y_sw[i] *= swi;
            for j in 0..px {
                x_sw[i * px + j] *= swi;
            }
        }
    }

    let has_cons = kept.iter().any(|&c| {
        matches!(
            data.expanded.spec.columns[c].components.as_slice(),
            [FittedComponent::Constant]
        )
    });
    let k_slopes = px.saturating_sub(usize::from(has_cons));

    // Step 1: Initial OLS on (X_sw, y_sw)
    let ones_n = vec![1.0; n];
    let b_ols = weighted_ols(&x_sw, &y_sw, &ones_n, n, px)
        .ok_or_else(|| SessionError::runtime(498, "xtgls: design matrix is singular"))?;
    let mut e_ols = vec![0.0; n];
    for i in 0..n {
        let mut fit = 0.0;
        for j in 0..px {
            fit += x_sw[i * px + j] * b_ols[j];
        }
        e_ols[i] = y_sw[i] - fit;
    }

    // Step 2: Optional AR(1) / PSAR(1) Prais-Winsten transformation
    let mut rhos: Vec<f64> = Vec::new();
    let (x_tr, y_tr, valid_row, mut b_cur, mut u_cur) = match corr_opt {
        GlsCorr::Independent => (x_sw, y_sw, vec![true; n], b_ols, e_ols),
        GlsCorr::Ar1 | GlsCorr::Psar1 => {
            let mut panel_rhos: Vec<f64> = Vec::with_capacity(panels.len());
            for pg in &panels {
                match estimate_panel_rho(pg, &e_ols, rhotype, k_slopes) {
                    Some(ri) => panel_rhos.push(ri),
                    None => {
                        return if corr_opt == GlsCorr::Psar1 {
                            Err(SessionError::runtime(
                                459,
                                "rhotype(nagar) undefined when panel length equals number of regressors",
                            ))
                        } else {
                            Err(SessionError::runtime(
                                2000,
                                "rhotype(nagar) undefined when panel length equals number of regressors",
                            ))
                        };
                    }
                }
            }
            if corr_opt == GlsCorr::Ar1 {
                let mut num = 0.0;
                let mut den = 0.0;
                for (pg, &ri) in panels.iter().zip(&panel_rhos) {
                    let ti = pg.rows.len() as f64;
                    num += ti * ri;
                    den += ti;
                }
                let r_common = if den > 0.0 { num / den } else { 0.0 };
                rhos = vec![r_common; n_g];
            } else {
                rhos = panel_rhos;
            }

            let mut xt = vec![0.0; n * px];
            let mut yt = vec![0.0; n];
            let mut valid = vec![true; n];
            for (p_idx, pg) in panels.iter().enumerate() {
                let r = rhos[p_idx];
                let first = pg.rows[0];
                if r.abs() < 1.0 {
                    let s0 = (1.0 - r * r).sqrt();
                    yt[first] = s0 * y_sw[first];
                    for j in 0..px {
                        xt[first * px + j] = s0 * x_sw[first * px + j];
                    }
                } else {
                    // When |rho| >= 1 (e.g. rhotype(nagar) boundary), drop first period from PW.
                    valid[first] = false;
                }
                for k in 1..pg.rows.len() {
                    let row = pg.rows[k];
                    let prev = pg.rows[k - 1];
                    yt[row] = y_sw[row] - r * y_sw[prev];
                    for j in 0..px {
                        xt[row * px + j] = x_sw[row * px + j] - r * x_sw[prev * px + j];
                    }
                }
            }

            let w_valid: Vec<f64> = valid.iter().map(|&v| if v { 1.0 } else { 0.0 }).collect();
            let b_pw = weighted_ols(&xt, &yt, &w_valid, n, px).ok_or_else(|| {
                SessionError::runtime(498, "xtgls: transformed design matrix is singular")
            })?;
            let mut u_pw = vec![0.0; n];
            for i in 0..n {
                if valid[i] {
                    let mut fit = 0.0;
                    for j in 0..px {
                        fit += xt[i * px + j] * b_pw[j];
                    }
                    u_pw[i] = yt[i] - fit;
                }
            }
            (xt, yt, valid, b_pw, u_pw)
        }
    };

    let n_valid: usize = valid_row.iter().filter(|&&v| v).count();
    let n_valid_f = n_valid.max(1) as f64;
    let max_iter = if igls { iterate_opt.unwrap_or(300) } else { 1 };

    // Step 3: Panel covariance estimation & FGLS / IGLS iterations
    let mut sigma = vec![0.0; n_g * n_g];
    let mut v_act: Vec<f64>;
    let mut ll_opt: Option<f64> = None;
    let mut converged = true;

    match panels_opt {
        GlsPanels::Iid => {
            let rss: f64 = (0..n)
                .filter(|&i| valid_row[i])
                .map(|i| u_cur[i] * u_cur[i])
                .sum();
            let s2 = rss / n_valid_f;
            for i in 0..n_g {
                sigma[i * n_g + i] = s2;
            }
            let w_v: Vec<f64> = valid_row
                .iter()
                .map(|&v| if v { 1.0 } else { 0.0 })
                .collect();
            let xtx = cross(&x_tr, &x_tr, &w_v, n, px, px);
            let xtx_inv = invert_sym(&xtx, px)
                .ok_or_else(|| SessionError::runtime(498, "xtgls: X'X is singular"))?;
            v_act = xtx_inv.into_iter().map(|v| v * s2).collect();
            if corr_opt == GlsCorr::Independent && s2 > 0.0 {
                ll_opt = Some(-0.5 * n_valid_f * ((2.0 * PI).ln() + s2.ln() + 1.0));
            }
        }
        GlsPanels::Heteroskedastic => {
            let mut sig: Vec<f64> = panels
                .iter()
                .map(|pg| {
                    let mut cnt = 0usize;
                    let mut s = 0.0;
                    for &r in &pg.rows {
                        if valid_row[r] {
                            s += u_cur[r] * u_cur[r];
                            cnt += 1;
                        }
                    }
                    if cnt > 0 { s / (cnt as f64) } else { 0.0 }
                })
                .collect();

            let mut v_last = vec![0.0; px * px];
            let mut sig_used = sig.clone();
            let mut w_gls = vec![0.0; n];

            for iter in 1..=max_iter {
                for (p_idx, pg) in panels.iter().enumerate() {
                    let inv_s = if sig[p_idx] > 1e-300 {
                        1.0 / sig[p_idx]
                    } else {
                        0.0
                    };
                    for &r in &pg.rows {
                        w_gls[r] = if valid_row[r] { inv_s } else { 0.0 };
                    }
                }
                let xtwx = cross(&x_tr, &x_tr, &w_gls, n, px, px);
                let v_cur = invert_sym(&xtwx, px).ok_or_else(|| {
                    SessionError::runtime(498, "xtgls: weighted design matrix is singular")
                })?;
                let mut xtwy = vec![0.0; px];
                for i in 0..n {
                    let wi = w_gls[i];
                    if wi == 0.0 {
                        continue;
                    }
                    let wy = wi * y_tr[i];
                    for j in 0..px {
                        xtwy[j] += x_tr[i * px + j] * wy;
                    }
                }
                let b_new = mat_vec(&v_cur, &xtwy, px);
                for i in 0..n {
                    if valid_row[i] {
                        let mut fit = 0.0;
                        for j in 0..px {
                            fit += x_tr[i * px + j] * b_new[j];
                        }
                        u_cur[i] = y_tr[i] - fit;
                    }
                }

                if igls && corr_opt == GlsCorr::Independent {
                    let mut ll = 0.0;
                    let mut ok = true;
                    for (p_idx, pg) in panels.iter().enumerate() {
                        let si = sig[p_idx];
                        if si <= 0.0 {
                            ok = false;
                            break;
                        }
                        let mut cnt = 0usize;
                        let mut rss_i = 0.0;
                        for &r in &pg.rows {
                            if valid_row[r] {
                                rss_i += u_cur[r] * u_cur[r];
                                cnt += 1;
                            }
                        }
                        ll += -0.5 * ((cnt as f64) * ((2.0 * PI).ln() + si.ln()) + rss_i / si);
                    }
                    if ok && ll.is_finite() {
                        ll_opt = Some(ll);
                    }
                }

                let diff = mreldif(&b_new, &b_cur);
                b_cur = b_new;
                v_last = v_cur;
                sig_used = sig.clone();

                if igls && diff < tol {
                    break;
                }
                if iter == max_iter {
                    if igls {
                        converged = false;
                    }
                    break;
                }

                for (p_idx, pg) in panels.iter().enumerate() {
                    let mut cnt = 0usize;
                    let mut s = 0.0;
                    for &r in &pg.rows {
                        if valid_row[r] {
                            s += u_cur[r] * u_cur[r];
                            cnt += 1;
                        }
                    }
                    sig[p_idx] = if cnt > 0 { s / (cnt as f64) } else { 0.0 };
                }
            }

            for i in 0..n_g {
                sigma[i * n_g + i] = sig_used[i];
            }
            v_act = v_last;
        }
        GlsPanels::Correlated => {
            let t_total = panels[0].rows.len();
            let valid_ts: Vec<usize> = (0..t_total)
                .filter(|&tk| panels.iter().all(|pg| valid_row[pg.rows[tk]]))
                .collect();
            let t_eff = valid_ts.len();
            if t_eff == 0 {
                return Err(SessionError::runtime(2000, "no observations"));
            }
            let t_total_f = t_total as f64;
            let t_eff_f = t_eff as f64;

            // Stata sums cross-panel residual products over complete valid periods (`valid_ts`),
            // dividing by the full balanced panel length `t_total` (even when `|rho_i| >= 1`
            // causes period 0 to be dropped from the Prais-Winsten transform).
            let compute_s = |u_vec: &[f64]| -> Vec<f64> {
                let mut s = vec![0.0; n_g * n_g];
                for &tk in &valid_ts {
                    for i in 0..n_g {
                        let ui = u_vec[panels[i].rows[tk]];
                        for j in i..n_g {
                            let uj = u_vec[panels[j].rows[tk]];
                            s[i * n_g + j] += ui * uj;
                        }
                    }
                }
                for i in 0..n_g {
                    for j in i..n_g {
                        let val = s[i * n_g + j] / t_total_f;
                        s[i * n_g + j] = val;
                        s[j * n_g + i] = val;
                    }
                }
                s
            };

            let mut s_cur = compute_s(&u_cur);
            let mut s_used = s_cur.clone();
            let mut v_last = vec![0.0; px * px];
            let mut sinv_x = vec![0.0; n_g * px];
            let mut sinv_y = vec![0.0; n_g];

            for iter in 1..=max_iter {
                let (s_inv, s_rank, s_logdet) = invsym_and_logdet(&s_cur, n_g);
                if s_rank == 0 {
                    return Err(SessionError::runtime(
                        498,
                        "xtgls: disturbance covariance matrix is singular",
                    ));
                }

                // GLS normal equations accumulate over ALL `0..t_total` periods; panels whose
                // period-0 row was dropped due to `|rho_i| >= 1` already have zeroed `x_tr`/`y_tr`.
                let mut xtox = vec![0.0; px * px];
                let mut xtoy = vec![0.0; px];
                for tk in 0..t_total {
                    sinv_x.fill(0.0);
                    sinv_y.fill(0.0);
                    for i in 0..n_g {
                        for j in 0..n_g {
                            let sij = s_inv[i * n_g + j];
                            if sij == 0.0 {
                                continue;
                            }
                            let rj = panels[j].rows[tk];
                            sinv_y[i] += sij * y_tr[rj];
                            let xj = &x_tr[rj * px..(rj + 1) * px];
                            let dst = &mut sinv_x[i * px..(i + 1) * px];
                            for c in 0..px {
                                dst[c] += sij * xj[c];
                            }
                        }
                    }
                    for i in 0..n_g {
                        let ri = panels[i].rows[tk];
                        let xi = &x_tr[ri * px..(ri + 1) * px];
                        let syi = sinv_y[i];
                        let sxi = &sinv_x[i * px..(i + 1) * px];
                        for a in 0..px {
                            let xia = xi[a];
                            xtoy[a] += xia * syi;
                            for c in a..px {
                                xtox[a * px + c] += xia * sxi[c];
                            }
                        }
                    }
                }
                for a in 0..px {
                    for c in 0..a {
                        xtox[a * px + c] = xtox[c * px + a];
                    }
                }

                let v_cur = invert_sym(&xtox, px).ok_or_else(|| {
                    SessionError::runtime(498, "xtgls: GLS design matrix is singular")
                })?;
                let b_new = mat_vec(&v_cur, &xtoy, px);
                for i in 0..n {
                    if valid_row[i] {
                        let mut fit = 0.0;
                        for j in 0..px {
                            fit += x_tr[i * px + j] * b_new[j];
                        }
                        u_cur[i] = y_tr[i] - fit;
                    }
                }

                let s_new = compute_s(&u_cur);
                // Note: when `s_rank < n_g` (near-singular `Sigma`, e.g. `N_g > T`),
                // Stata's generalized-inverse pivot selection and `e(ll)` can diverge across
                // unconverged iterations (flagged with `e(rc) = 430`).
                if igls && corr_opt == GlsCorr::Independent && (s_rank == n_g || iter > 1) {
                    let mut trace = 0.0;
                    for i in 0..n_g {
                        for j in 0..n_g {
                            trace += s_inv[i * n_g + j] * s_new[j * n_g + i];
                        }
                    }
                    let ll = -0.5 * ((t_eff * s_rank) as f64) * (2.0 * PI).ln()
                        - 0.5 * t_eff_f * s_logdet
                        - 0.5 * t_eff_f * trace;
                    if ll.is_finite() {
                        ll_opt = Some(ll);
                    }
                }

                let diff = mreldif(&b_new, &b_cur);
                b_cur = b_new;
                v_last = v_cur;
                s_used = s_cur;

                if igls && diff < tol {
                    break;
                }
                if iter == max_iter {
                    if igls {
                        converged = false;
                    }
                    break;
                }
                s_cur = s_new;
            }

            sigma = s_used;
            v_act = v_last;
        }
    }

    if nmk {
        let denom = n_valid_f - (px as f64);
        if denom > 0.0 {
            let scale = n_valid_f / denom;
            for v in &mut v_act {
                *v *= scale;
            }
        }
    }
    symmetrize(&mut v_act, px);

    let k_total = data.expanded.spec.n_cols();
    let (b_full, v_full) = embed(&b_cur, &v_act, &kept, k_total);
    let stripes: Vec<(String, String)> = data
        .expanded
        .spec
        .columns
        .iter()
        .map(|c| c.stripe.clone())
        .collect();
    let non_cons: Vec<usize> = kept
        .iter()
        .copied()
        .filter(|&c| {
            !matches!(
                data.expanded.spec.columns[c].components.as_slice(),
                [FittedComponent::Constant]
            )
        })
        .collect();
    let (chi2, df_m, _p_val) = wald_model_test(&b_full, &v_full, k_total, &non_cons, px, None);

    let n_cf = px;
    let n_cv = match panels_opt {
        GlsPanels::Iid => 1,
        GlsPanels::Heteroskedastic => n_g,
        GlsPanels::Correlated => n_g * (n_g + 1) / 2,
    };
    let n_cr = match corr_opt {
        GlsCorr::Independent => 0,
        GlsCorr::Ar1 => 1,
        GlsCorr::Psar1 => n_g,
    };
    let g_min = g_min_u as f64;
    let g_max = g_max_u as f64;
    let g_avg = (n as f64) / (n_g as f64);
    let df_pear = (n as f64) - ((n_cf + n_cv + n_cr) as f64);

    let mut scalars = BTreeMap::new();
    put(&mut scalars, "rank", px as f64);
    if igls && corr_opt == GlsCorr::Independent {
        put(&mut scalars, "N_ic", n as f64);
        put(&mut scalars, "df_ic", (n_cf + n_cv) as f64);
    }
    put(&mut scalars, "rc", if converged { 0.0 } else { 430.0 });
    put(&mut scalars, "N", n as f64);
    put(&mut scalars, "N_g", n_g as f64);
    put(&mut scalars, "N_t", g_max);
    put(
        &mut scalars,
        "PC",
        if panels_opt == GlsPanels::Correlated {
            1.0
        } else {
            0.0
        },
    );
    put(&mut scalars, "g_min", g_min);
    put(&mut scalars, "g_avg", g_avg);
    put(&mut scalars, "g_max", g_max);
    put(&mut scalars, "n_cf", n_cf as f64);
    put(&mut scalars, "n_cv", n_cv as f64);
    put(&mut scalars, "n_cr", n_cr as f64);
    put(&mut scalars, "df_pear", df_pear);
    let n_miss = session.dataset().n_obs().saturating_sub(n);
    put(&mut scalars, "N_miss", n_miss as f64);
    if let Some(ll) = ll_opt {
        put(&mut scalars, "ll", ll);
    }
    put(&mut scalars, "df", df_m);
    put(&mut scalars, "chi2", chi2);

    let vt_str = match panels_opt {
        GlsPanels::Iid => "homoskedastic",
        GlsPanels::Heteroskedastic => "heteroskedastic",
        GlsPanels::Correlated => "heteroskedastic with cross-sectional correlation",
    };
    let corr_str = match corr_opt {
        GlsCorr::Independent => "no autocorrelation",
        GlsCorr::Ar1 => "common AR(1) coefficient for all panels",
        GlsCorr::Psar1 => "panel-specific AR(1)",
    };
    let title = "Cross-sectional time-series FGLS regression";

    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "xtgls"),
            ("cmdline", &format!("xtgls {}", rest.trim())),
            ("depvar", &data.depvar),
            ("ivar", &panel_var),
            ("vt", vt_str),
            ("corr", corr_str),
            ("chi2type", "Wald"),
            ("predict", "xtgls_p"),
            ("footnote", "xtgls_footnote"),
            ("rhotype", rhotype.as_stata()),
            ("coefftype", "generalized least squares"),
            ("title", title),
            ("properties", "b V"),
        ],
    );
    if need_tvar && let Some(ref tv) = time_var_opt {
        macros.insert("tvar".to_string(), tv.clone());
    }
    if corr_opt == GlsCorr::Ar1 {
        macros.insert("rho".to_string(), format_stata_rho(rhos[0]));
    } else if corr_opt == GlsCorr::Psar1 {
        let s: Vec<String> = rhos.iter().map(|&r| format_stata_rho(r)).collect();
        macros.insert("rho".to_string(), s.join(" "));
    }
    put_weight_macros(&mut macros, data.weight.as_ref());

    let (r_names, c_names): (Vec<String>, Vec<String>) = if panels_opt == GlsPanels::Correlated {
        let ee: Vec<String> = (1..=n_g)
            .map(|i| {
                if i == 1 {
                    "_ee".to_string()
                } else {
                    format!("_ee{i}")
                }
            })
            .collect();
        (ee.clone(), ee)
    } else {
        (
            (1..=n_g).map(|i| format!("r{i}")).collect(),
            (1..=n_g).map(|i| format!("c{i}")).collect(),
        )
    };
    let mut extra_matrices = BTreeMap::new();
    extra_matrices.insert(
        "Sigma".to_string(),
        stata_matrix_from_vals(n_g, n_g, &r_names, &c_names, &sigma),
    );

    let res = EstimationResult {
        cmd: "xtgls".to_string(),
        depvar: data.depvar,
        title: title.to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices,
        esample: kept_mask,
        design: data.expanded.spec,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    res.publish_owned_with_display(session, level, display)
}
