//! Single isolated postestimation `predict` handler for the heavy estimators.
//!
//! Keeps edits to `predict.rs` to a single delegation check while providing full Stata 19.5
//! prediction contracts for every M1 and M2 estimator.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::commands::{
    abbreviated_variable_index, is_valid_stata_varname, resolve_varlist, split_options,
};
use crate::dataset::ts_ops::{materialize_ts_columns, ts_delta, with_ts_columns};
use crate::dataset::{StataNum, StataStorageType, StataVariable};
use crate::estimation::cloglog;
use crate::estimation::count_censored::{
    nb_between, nb_cond_mean, nb_exactly, nb_ln_pmf, nb_ln_surv, nb_pmf, normal_cond_e, normal_pr,
    normal_ystar,
};
use crate::estimation::factor::FittedComponent;
use crate::estimation::heavy_math::{
    bvn_cdf, equation_subdesign, eval_equation_stdp, eval_equation_xb, gauss_hermite_normal,
    inv_mills, norm_cdf,
};
use crate::estimation::ml_common::{abbrev, fmt_value};
use crate::estimation::predict::{
    add_prediction_variable, parse_predict_targets, predict_head_and_mask,
};
use crate::estimation::result::{AbsorbedFeEstimate, EstimationResult, FeGroupKey, FeKeyAtom};
use crate::estimation::selection_multi::mprobit_prob;
use crate::estimation::xb_rows::EquationRows;
use crate::estimation::zero_inflated::{
    inflation, poisson_between, poisson_exactly, typed_number, variable,
};
use crate::runtime::ado_loader::{OptionToken, split_option_tokens};
use crate::session::{MatrixCell, SessionError, StataScalar, StataSession};

/// Whether `cmd` is handled by [`exec_heavy_predict`].
#[must_use]
pub fn handles_heavy_predict(cmd: &str) -> bool {
    matches!(
        cmd,
        "nbreg"
            | "gnbreg"
            | "ztp"
            | "tnbreg"
            | "tobit"
            | "intreg"
            | "truncreg"
            | "heckman"
            | "heckprobit"
            | "etregress"
            | "biprobit"
            | "mprobit"
            | "clogit"
            | "sureg"
            | "reg3"
            | "mixed"
            | "xtmixed"
            | "meglm"
            | "xtmelogit"
            | "xtpcse"
            | "xtgee"
            | "xtlogit"
            | "xtprobit"
            | "xtnbreg"
            | "xtpoisson"
            | "xtabond"
            | "xtregar"
            | "xtivreg"
            | "fracreg"
            | "meta regress"
            | "meta meregress"
            | "ivprobit"
            | "sem"
            | "zinb"
            | "zip"
            | "cloglog"
            | "xttobit"
            | "xtologit"
            | "arima"
            | "gmm"
            | "nl"
    )
}

/// Dispatch `predict` for a heavy estimation result.
pub fn exec_heavy_predict(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    match est.cmd.as_str() {
        "nbreg" | "gnbreg" | "ztp" | "tnbreg" => predict_count(session, est, rest),
        "tobit" | "intreg" | "truncreg" | "xttobit" => predict_censored_trunc(session, est, rest),
        "heckman" => predict_heckman(session, est, rest),
        "heckprobit" => predict_heckprobit(session, est, rest),
        "etregress" => predict_etregress(session, est, rest),
        "biprobit" => predict_biprobit(session, est, rest),
        "mprobit" => predict_mprobit(session, est, rest),
        "clogit" => predict_clogit(session, est, rest),
        "sureg" | "reg3" => predict_system(session, est, rest),
        "mixed" | "xtmixed" => predict_mixed(session, est, rest),
        "meglm" | "xtmelogit" => predict_meglm(session, est, rest),
        "xtpcse" => predict_xtpcse(session, est, rest),
        "xtgee" => predict_xtgee(session, est, rest),
        "xtlogit" | "xtprobit" => predict_xt_binary(session, est, rest),
        "xtologit" => predict_xtologit(session, est, rest),
        "arima" => crate::estimation::arima::predict_arima(session, est, rest),
        "gmm" => crate::estimation::gmm::predict_gmm(session, est, rest),
        "nl" => crate::estimation::nl::predict_nl(session, est, rest),
        "xtnbreg" | "xtpoisson" => predict_xt_count(session, est, rest),
        "xtabond" => predict_xtabond(session, est, rest),
        "xtregar" | "xtivreg" => predict_xt_linear_panel(session, est, rest),
        "fracreg" => predict_fracreg(session, est, rest),
        "meta regress" => crate::estimation::meta::predict_meta_regress(session, est, rest),
        "meta meregress" => crate::estimation::meta::predict_meta_meregress(session, est, rest),
        "ivprobit" => crate::estimation::ivprobit::predict_ivprobit(session, est, rest),
        "sem" => crate::estimation::sem::predict_sem(session, est, rest),
        "zinb" | "zip" | "cloglog" => predict_zinb(session, est, rest),
        other => Err(SessionError::not_implemented(format!(
            "predict after {other}"
        ))),
    }
}

// ---------------------------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------------------------

fn scalar_val(est: &EstimationResult, key: &str) -> Option<f64> {
    match est.scalars.get(key) {
        Some(StataScalar::Float(v)) if v.is_finite() => Some(*v),
        _ => None,
    }
}

/// Ordered distinct equation names (excluding `/` and `/mills` / `hazard` / `lnsigma` auxiliary blocks).
fn model_equations(est: &EstimationResult) -> Vec<String> {
    let mut eqs = Vec::new();
    for (eq, _) in &est.stripes {
        if !eqs.contains(eq) {
            eqs.push(eq.clone());
        }
    }
    eqs
}

#[derive(Debug, Clone)]
enum BoundArg {
    Missing,
    /// A number, and how it was typed.
    Const(f64, String),
    Var(String),
}

fn parse_bound_arg(raw: &str) -> Result<BoundArg, SessionError> {
    let t = raw.trim();
    if t.is_empty() || t == "." {
        return Ok(BoundArg::Missing);
    }
    if let Ok(v) = t.parse::<f64>() {
        return Ok(BoundArg::Const(v, t.to_string()));
    }
    Ok(BoundArg::Var(t.to_string()))
}

fn fmt_bound_label(arg: &BoundArg) -> Option<String> {
    match arg {
        BoundArg::Missing => None,
        BoundArg::Const(_, typed) => Some(typed.clone()),
        BoundArg::Var(s) => Some(s.clone()),
    }
}

fn fmt_interval_cond(dep: &str, a: &BoundArg, b: &BoundArg) -> String {
    match (fmt_bound_label(a), fmt_bound_label(b)) {
        (Some(av), Some(bv)) => format!("{av}<{dep}<{bv}"),
        (Some(av), None) => format!("{dep}>{av}"),
        (None, Some(bv)) => format!("{dep}<{bv}"),
        (None, None) => dep.to_string(),
    }
}

fn eval_bound_arg(
    arg: &BoundArg,
    session: &StataSession,
    row: usize,
) -> Result<Option<f64>, SessionError> {
    match arg {
        BoundArg::Missing => Ok(None),
        BoundArg::Const(v, _) => Ok(Some(*v)),
        BoundArg::Var(v) => {
            let col = session
                .dataset()
                .variable(v)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {v} not found")))?;
            match col.data().get_num(row) {
                Some(StataNum::Finite(x)) => Ok(Some(x)),
                _ => Ok(None),
            }
        }
    }
}

fn parse_pair_args(
    arg: Option<&str>,
    opt_name: &str,
) -> Result<(BoundArg, BoundArg), SessionError> {
    let raw = arg
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| SessionError::syntax(format!("{opt_name}() requires arguments")))?;
    let (a_str, b_str) = raw.split_once(',').ok_or_else(|| {
        SessionError::syntax(format!(
            "{opt_name}(a, b) requires two comma-separated arguments"
        ))
    })?;
    Ok((parse_bound_arg(a_str)?, parse_bound_arg(b_str)?))
}

fn parse_count_pr_range(arg: Option<&str>) -> Result<(u64, u64), SessionError> {
    let raw = arg
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| SessionError::syntax("pr() requires an argument"))?;
    if let Some((a, b)) = raw.split_once(',') {
        let lo: u64 = a
            .trim()
            .parse()
            .map_err(|_| SessionError::syntax(format!("pr({raw}) invalid")))?;
        let hi: u64 = b
            .trim()
            .parse()
            .map_err(|_| SessionError::syntax(format!("pr({raw}) invalid")))?;
        if lo > hi {
            return Err(SessionError::syntax(format!("pr({raw}) invalid")));
        }
        Ok((lo, hi))
    } else {
        let k: u64 = raw
            .parse()
            .map_err(|_| SessionError::syntax(format!("pr({raw}) invalid")))?;
        Ok((k, k))
    }
}

// ---------------------------------------------------------------------------------------------
// 1. Count models: nbreg, gnbreg, ztp, tnbreg
// ---------------------------------------------------------------------------------------------

fn predict_count(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    #[derive(Clone, Copy)]
    enum Stat {
        N,
        Ir,
        Cm,
        Xb,
        Stdp,
        Pr(u64, u64),
        Cpr(u64, u64),
    }
    let mut stat: Option<Stat> = None;
    let mut nooffset = false;
    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "nooffset", 5) && arg.is_none() {
            nooffset = true;
            continue;
        }
        let s = if lower == "n" && arg.is_none() {
            Stat::N
        } else if lower == "ir" && arg.is_none() {
            Stat::Ir
        } else if lower == "cm" && arg.is_none() && (est.cmd == "ztp" || est.cmd == "tnbreg") {
            Stat::Cm
        } else if lower == "xb" && arg.is_none() {
            Stat::Xb
        } else if lower == "stdp" && arg.is_none() {
            Stat::Stdp
        } else if lower == "pr" && est.cmd != "ztp" {
            let (a, b) = parse_count_pr_range(arg.as_deref())?;
            Stat::Pr(a, b)
        } else if lower == "cpr" && est.cmd == "tnbreg" {
            let (a, b) = parse_count_pr_range(arg.as_deref())?;
            Stat::Cpr(a, b)
        } else {
            return Err(SessionError::option_not_allowed(&name));
        };
        if stat.is_some() {
            return Err(SessionError::syntax(
                "predict accepts at most one statistic option",
            ));
        }
        stat = Some(s);
    }
    let stat = stat.unwrap_or(Stat::N);

    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let targets = parse_predict_targets(session, &head, 1, session.default_numeric_type())?;
    let [(newvar, storage)] = targets.vars.as_slice() else {
        return Err(SessionError::runtime(103, "too many variables specified"));
    };

    let eq = &est.depvar;
    let is_const_disp = est.macros.get("dispers").map(String::as_str) == Some("constant");
    let is_gnbreg = est.cmd == "gnbreg";
    let is_ztp = est.cmd == "ztp";
    let is_tnbreg = est.cmd == "tnbreg";
    enum TruncSource {
        Const(u64),
        Var(String),
    }
    let trunc_src = if is_ztp {
        TruncSource::Const(0)
    } else if is_tnbreg {
        match est.macros.get("llopt").map(|s| s.trim()) {
            None | Some("") => TruncSource::Const(0),
            Some(raw) => {
                if let Ok(v) = raw.parse::<f64>()
                    && v.is_finite()
                    && v >= 0.0
                    && v.fract() == 0.0
                {
                    TruncSource::Const(v as u64)
                } else {
                    TruncSource::Var(raw.to_string())
                }
            }
        }
    } else {
        TruncSource::Const(0)
    };
    if let Stat::Cpr(lo, _) = stat
        && let TruncSource::Const(c) = trunc_src
        && lo <= c
    {
        return Err(SessionError::runtime(
            198,
            format!("cpr() lower bound {lo} must be greater than truncation point {c}"),
        ));
    }
    let eval_trunc_row = |row: usize| -> Result<Option<u64>, SessionError> {
        match &trunc_src {
            TruncSource::Const(c) => Ok(Some(*c)),
            TruncSource::Var(vname) => {
                let var = session.dataset().variable(vname).ok_or_else(|| {
                    SessionError::runtime(111, format!("variable {vname} not found"))
                })?;
                match var.data().get_num(row) {
                    Some(StataNum::Finite(v)) if v >= 0.0 && v.fract() == 0.0 => Ok(Some(v as u64)),
                    _ => Ok(None),
                }
            }
        }
    };
    let disp_scalar = if is_const_disp {
        scalar_val(est, "delta").unwrap_or(0.0)
    } else {
        scalar_val(est, "alpha").unwrap_or(0.0)
    };

    let n_obs = session.dataset().n_obs();
    let rows = EquationRows::new(est, session.dataset());
    let mut vals = Vec::with_capacity(n_obs);
    for (row, &keep) in mask.iter().enumerate().take(n_obs) {
        if !keep {
            vals.push(None);
            continue;
        }
        let v = match stat {
            Stat::Stdp => rows.stdp(eq, row)?,
            Stat::Ir => rows.xb(eq, row)?.map(f64::exp),
            Stat::Xb => {
                let xb = rows.xb(eq, row)?;
                let off = rows.offset("offset", row, nooffset)?;
                xb.zip(off).map(|(a, b)| a + b)
            }
            Stat::N => {
                let xb = rows.xb(eq, row)?;
                let off = rows.offset("offset", row, nooffset)?;
                xb.zip(off).map(|(a, b)| (a + b).exp())
            }
            Stat::Cm => {
                let xb = rows.xb(eq, row)?;
                let off = rows.offset("offset", row, nooffset)?;
                let trunc_l = eval_trunc_row(row)?;
                match (xb, off, trunc_l) {
                    (Some(a), Some(b), Some(tl)) => {
                        let mu = (a + b).exp();
                        let d = if is_ztp { 0.0 } else { disp_scalar };
                        Some(nb_cond_mean(tl, mu, d, is_const_disp))
                    }
                    _ => None,
                }
            }
            Stat::Pr(lo, hi) | Stat::Cpr(lo, hi) => {
                let xb = rows.xb(eq, row)?;
                let off = rows.offset("offset", row, nooffset)?;
                let disp_row = if is_gnbreg {
                    rows.xb("lnalpha", row)?.map(f64::exp)
                } else if is_ztp {
                    Some(0.0)
                } else {
                    Some(disp_scalar)
                };
                let is_cond = matches!(stat, Stat::Cpr(_, _));
                let trunc_l = if is_cond && (is_ztp || is_tnbreg) {
                    eval_trunc_row(row)?
                } else {
                    Some(0)
                };
                match (xb, off, disp_row, trunc_l) {
                    (Some(a), Some(b), Some(d), Some(tl)) => {
                        let mu = (a + b).exp();
                        if is_cond && (is_ztp || is_tnbreg) {
                            if lo <= tl {
                                None
                            } else {
                                let ln_s = nb_ln_surv(tl, mu, d, is_const_disp);
                                let mut psum = 0.0;
                                for k in lo..=hi {
                                    let ln_pk = nb_ln_pmf(k, mu, d, is_const_disp);
                                    if ln_pk.is_finite() && ln_s.is_finite() {
                                        psum += (ln_pk - ln_s).exp();
                                    }
                                }
                                Some(psum.clamp(0.0, 1.0))
                            }
                        } else {
                            let mut psum = 0.0;
                            for k in lo..=hi {
                                psum += nb_pmf(k, mu, d, is_const_disp);
                            }
                            Some(psum.clamp(0.0, 1.0))
                        }
                    }
                    _ => None,
                }
            }
        };
        vals.push(v);
    }

    let ll_label = est
        .macros
        .get("llopt")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .unwrap_or("0");
    let label = match stat {
        Stat::N => "Predicted number of events".to_string(),
        Stat::Ir => "Predicted incidence rate".to_string(),
        Stat::Xb => "Linear prediction".to_string(),
        Stat::Stdp => "S.E. of the prediction".to_string(),
        Stat::Cm => {
            if is_ztp {
                "Conditional mean of n|n>0".to_string()
            } else {
                format!("Conditional mean of n > ll({ll_label})")
            }
        }
        Stat::Pr(lo, hi) => {
            if lo == hi {
                format!("Pr({eq}={lo})")
            } else {
                format!("Pr({lo}<={eq}<={hi})")
            }
        }
        Stat::Cpr(lo, hi) => {
            if lo == hi {
                format!("Pr({eq}={lo} | {eq}>{ll_label})")
            } else {
                format!("Pr({lo}<={eq}<={hi} | {eq}>{ll_label})")
            }
        }
    };
    drop(rows);
    add_prediction_variable(session, newvar, *storage, &vals, &label)?;
    Ok(())
}

/// `predict` after `zinb`, `zip` and `cloglog`. Black-box: `ir` leaves out the exposure of the count
/// equation, `pr` alone is the probability of a sure zero (the default after `cloglog`: that of a
/// success), and `equation()` alone means `xb`.
fn predict_zinb(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    #[derive(Clone, Copy, PartialEq)]
    enum Stat {
        N,
        Ir,
        SureZero,
        Pr,
        Xb,
        Stdp,
        Score,
    }
    let binary = est.cmd == "cloglog";
    let (main_raw, opts_raw) = split_options(rest);
    let (mut stat, mut eq_arg, mut nooffset, mut empty_pr) = (None, None, false, false);
    // The limits of `pr()` and their names in the label.
    let mut bounds: Vec<(String, BoundArg)> = Vec::new();
    // Black-box: `.a` is no limit, and a variable may be abbreviated.
    let limit = |text: &str| {
        let extended = |c: &str| c.len() < 2 && c.chars().all(|c| c.is_ascii_lowercase());
        let data = session.dataset();
        Ok(match typed_number(text) {
            _ if text.strip_prefix('.').is_some_and(extended) => (String::new(), BoundArg::Missing),
            Some(f64::INFINITY) => (String::new(), BoundArg::Missing),
            Some(v) => (text.to_string(), BoundArg::Const(v, text.to_string())),
            None if !is_valid_stata_varname(text) => {
                return Err(SessionError::syntax(format!("pr({text}) invalid")));
            }
            None => {
                let var = &data.variables()[abbreviated_variable_index(data, text)?];
                if !var.storage_type().is_numeric() {
                    return Err(SessionError::type_mismatch(format!(
                        "string variable {text} not allowed in pr()"
                    )));
                }
                (var.name.clone(), BoundArg::Var(var.name.clone()))
            }
        })
    };
    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let refused = || SessionError::option_not_allowed(&name);
        let next = match (name.as_str(), &arg) {
            (_, None) if !nooffset && abbrev(&name, "nooffset", 5) => {
                nooffset = true;
                continue;
            }
            (_, Some(eq)) if eq_arg.is_none() && abbrev(&name, "equation", 1) => {
                eq_arg = Some(eq.trim().to_string());
                continue;
            }
            ("n", None) if !binary => Stat::N,
            ("ir", None) if !binary => Stat::Ir,
            ("xb", None) => Stat::Xb,
            ("stdp", None) => Stat::Stdp,
            ("p" | "pr", None) => Stat::SureZero,
            // Black-box: nothing between the parentheses means no option, but see below.
            ("pr", Some(_)) if binary => return Err(refused()),
            ("pr", Some(raw)) if !empty_pr && raw.trim().is_empty() => {
                empty_pr = true;
                continue;
            }
            ("pr", Some(raw)) => {
                let invalid = || SessionError::syntax(format!("pr({raw}) invalid"));
                for text in raw.split(',').map(str::trim) {
                    bounds.push(limit(text).map_err(|e| match e.rc() {
                        111 if !raw.contains(',') => invalid(),
                        _ => e,
                    })?);
                }
                let count = |bound: &BoundArg| match bound {
                    BoundArg::Const(v, _) => *v >= 0.0 && v.fract() == 0.0,
                    BoundArg::Var(_) => true,
                    BoundArg::Missing => false,
                };
                let valid = match bounds.as_slice() {
                    [(_, k)] => count(k),
                    [(_, lo), (_, BoundArg::Missing)] => count(lo),
                    // Black-box: the first row, if there is one, is compared with a number.
                    [(_, lo), (_, hi @ BoundArg::Const(last, _))] => {
                        let ordered = match eval_bound_arg(lo, session, 0)? {
                            Some(first) => first <= *last,
                            None => session.dataset().n_obs() == 0,
                        };
                        count(lo) && count(hi) && ordered
                    }
                    [(_, lo), (_, hi)] => count(lo) && count(hi),
                    _ => false,
                };
                if !valid {
                    return Err(invalid());
                }
                Stat::Pr
            }
            (_, None) if abbrev(&name, "scores", 2) && binary => Stat::Score,
            (_, None) if abbrev(&name, "scores", 2) => {
                let text = format!("predict, score after {}", est.cmd);
                return Err(SessionError::not_implemented(text));
            }
            _ => return Err(refused()),
        };
        if stat.replace(next).is_some() {
            return Err(SessionError::syntax("only one statistic may be specified"));
        }
    }
    // Black-box: `pr()` goes with `n` and `pr` only.
    let alone = eq_arg.is_none() && matches!(stat, None | Some(Stat::N | Stat::SureZero));
    if empty_pr && !alone {
        return Err(SessionError::syntax("only one statistic may be specified"));
    }
    let eqs = model_equations(est);
    let arg = eq_arg.as_deref().filter(|arg| !arg.is_empty());
    let mut names = arg.unwrap_or("#1").split(',');
    let name = names.next().unwrap_or_default();
    let found = match name.strip_prefix('#') {
        Some(n) => n
            .parse()
            .ok()
            .and_then(|n: usize| eqs.get(n.checked_sub(1)?)),
        // Black-box: also where the name of the last equation is `lnalpha`.
        None if name == "/lnalpha" && est.cmd == "zinb" => eqs.last(),
        None => eqs.iter().find(|eq| *eq == name && *eq != "/"),
    };
    let missing = || SessionError::runtime(303, format!("equation {name} not found"));
    let eq = found.ok_or_else(missing)?;
    if names.next().is_some() {
        return Err(SessionError::syntax("only one equation allowed"));
    }
    let stat = stat.unwrap_or(match (&eq_arg, binary) {
        (Some(_), _) => Stat::Xb,
        (None, true) => Stat::SureZero,
        (None, false) => Stat::N,
    });
    if (eq_arg.is_some() && !matches!(stat, Stat::Xb | Stat::Stdp | Stat::Score))
        || (stat == Stat::Score && nooffset)
    {
        return Err(SessionError::syntax(
            "an option is not allowed with this statistic",
        ));
    }

    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    // Black-box: at most a type and one plain name; a list of existing variables is `r(110)`.
    let names: Vec<&str> = head.split_whitespace().collect();
    match names.as_slice() {
        _ if stat == Stat::Score => {}
        [_, _, _, ..] => return Err(SessionError::runtime(101, "varlist not allowed")),
        [only] if StataStorageType::parse(only).is_some() => {
            return Err(SessionError::runtime(102, "too few variables specified"));
        }
        [.., name] if name.contains(['*', '-']) => {
            let rc = match resolve_varlist(session.dataset(), name, false) {
                Ok(_) => 110,
                Err(_) => 198,
            };
            return Err(SessionError::runtime(rc, format!("{name} invalid name")));
        }
        _ => {}
    }
    let targets = parse_predict_targets(session, &head, 1, session.default_numeric_type())?;
    let [(newvar, storage)] = targets.vars.as_slice() else {
        return Err(SessionError::runtime(103, "too many variables specified"));
    };
    let probit = est.macros.get("inflate").map(String::as_str) == Some("probit");
    let alpha = est.b.last().copied().unwrap_or(f64::NAN).exp();
    // Black-box: a variable that is a string now is missing in every row.
    let has_string = |eq: &str| {
        let design = equation_subdesign(&est.design, eq).0;
        let mut parts = design.columns.iter().flat_map(|column| &column.components);
        parts.any(|part| {
            let column = variable(part).and_then(|var| session.dataset().variable(var));
            column.is_some_and(|column| column.storage_type().is_string())
        })
    };
    let strings = [est.depvar.as_str(), "inflate"].map(|eq| (eq, has_string(eq)));
    let rows = EquationRows::new(est, session.dataset());
    let index = |eq: &str, offset: &str, row: usize, nooffset: bool| {
        if strings.contains(&(eq, true)) {
            return Ok(None);
        }
        let xb = rows.xb(eq, row)?;
        let off = rows.offset(offset, row, nooffset)?;
        Ok::<_, SessionError>(xb.zip(off).map(|(xb, off)| xb + off))
    };
    let first_offset = if binary { "offset" } else { "offset1" };
    let whole = |v: f64| (v >= 0.0 && v.fract() == 0.0 && v < 1e16).then_some(v as u64);
    let value = |row: usize| -> Result<Option<f64>, SessionError> {
        if matches!(stat, Stat::Xb | Stat::Stdp) {
            let offset = match eqs.iter().position(|e| e == eq) {
                Some(0) => first_offset,
                Some(1) => "offset2",
                _ => "",
            };
            let xb = index(eq, offset, row, nooffset)?;
            if stat == Stat::Xb || xb.is_none() {
                return Ok(xb);
            }
            return rows.stdp(eq, row);
        }
        if binary {
            let eta = index(&est.depvar, first_offset, row, nooffset)?;
            if stat == Stat::SureZero {
                return Ok(eta.map(|eta| -(-eta.exp()).exp_m1()));
            }
            let y = eval_bound_arg(&BoundArg::Var(est.depvar.clone()), session, row)?;
            let score = y
                .zip(eta)
                .map(|(y, eta)| cloglog::likelihood(y != 0.0, eta).1);
            return Ok(score.filter(|score| score.is_finite()));
        }
        let limit = |bound: &BoundArg| eval_bound_arg(bound, session, row);
        // Black-box: whatever the regressors are.
        if let [(_, lo), (_, BoundArg::Missing)] = bounds.as_slice()
            && limit(lo)? == Some(0.0)
        {
            return Ok(Some(1.0));
        }
        let sure = index("inflate", "offset2", row, false)?.map(|zeta| inflation(probit, zeta));
        if stat == Stat::SureZero {
            return Ok(sure);
        }
        let count = index(&est.depvar, first_offset, row, nooffset || stat == Stat::Ir)?;
        let (Some(sure), Some(mu)) = (sure, count.map(f64::exp)) else {
            return Ok(None);
        };
        if stat != Stat::Pr {
            return Ok(Some(mu * (1.0 - sure)));
        }
        // Black-box: after `zinb` a variable below 0 stands for 0 as the only argument.
        let clamped = bounds.len() == 1 && est.cmd != "zip";
        let least = if clamped { 0.0 } else { f64::MIN };
        let Some(lo) = limit(&bounds[0].1)?.and_then(|lo| whole(lo.max(least))) else {
            return Ok(None);
        };
        let hi = match bounds.get(1) {
            None => Some(lo),
            Some((_, BoundArg::Missing)) => None,
            Some((_, hi)) => match limit(hi)?.and_then(whole) {
                Some(hi) if hi >= lo => Some(hi),
                _ => return Ok(None),
            },
        };
        let zero = if lo == 0 { sure } else { 0.0 };
        let share = match (bounds.len(), est.cmd == "zip") {
            (1, true) => poisson_exactly(lo, mu),
            (_, true) => poisson_between(lo, hi, mu),
            (1, false) => nb_exactly(lo, mu, alpha),
            (_, false) => nb_between(lo, hi, mu, alpha),
        };
        Ok(share.map(|share| zero + (1.0 - sure) * share))
    };
    // Black-box: all variables of the model have to exist, also without any row, and whatever the
    // statistic needs. For `xb` and `stdp` it is those of the equation.
    let offsets = [
        (est.depvar.as_str(), first_offset, nooffset),
        ("inflate", "offset2", false),
    ];
    for (of, offset, without) in offsets {
        if matches!(stat, Stat::Xb | Stat::Stdp) && of != eq {
            continue;
        }
        for column in &equation_subdesign(&est.design, of).0.columns {
            for var in column.components.iter().filter_map(variable) {
                let name = var.rsplit('.').next().unwrap_or(var);
                if session.dataset().variable(name).is_none() {
                    let text = format!("variable {name} not found");
                    return Err(SessionError::runtime(111, text));
                }
            }
        }
        rows.offset(offset, 0, without || of == eq && nooffset)?;
    }
    if stat == Stat::Score && session.dataset().variable(&est.depvar).is_none() {
        let text = format!("variable {} not found", est.depvar);
        return Err(SessionError::runtime(111, text));
    }
    let mut vals = Vec::with_capacity(mask.len());
    for (row, &keep) in mask.iter().enumerate() {
        vals.push(if keep { value(row)? } else { None });
    }
    if stat == Stat::Score && vals.iter().all(Option::is_none) {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let y = &est.depvar;
    // Black-box: a limit that is missing in the first row is left out, if there is a row.
    let mut limits = Vec::new();
    for (name, bound) in &bounds {
        let missing = match bound {
            BoundArg::Var(_) if mask.is_empty() => false,
            _ => eval_bound_arg(bound, session, 0)?.is_none(),
        };
        limits.push((!missing).then_some(name));
    }
    let label = match (stat, bounds.as_slice()) {
        (Stat::Ir, _) => "Predicted incidence rate".to_string(),
        (Stat::Xb, _) => "Linear prediction".to_string(),
        (Stat::Stdp, _) => "S.E. of the prediction".to_string(),
        (Stat::Score, _) => format!("equation-level score from {}", est.cmd),
        (Stat::SureZero, _) if binary => format!("Pr({y})"),
        (Stat::SureZero, _) => format!("Pr({y}=0)"),
        (Stat::Pr, [(k, _)]) => format!("Pr({y}={k})"),
        (Stat::Pr, _) => match limits.as_slice() {
            [Some(lo), Some(hi)] => format!("Pr({lo}<={y}<={hi})"),
            [Some(lo), _] => format!("Pr({y}>={lo})"),
            [_, Some(hi)] => format!("Pr({y}<={hi})"),
            _ => format!("Pr(-inf<{y}<+inf)"),
        },
        _ => "Predicted number of events".to_string(),
    };
    drop(rows);
    add_prediction_variable(session, newvar, *storage, &vals, &label)?;
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// 2. Censored / interval / truncated normal: tobit, intreg, truncreg
// ---------------------------------------------------------------------------------------------

fn predict_censored_trunc(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    enum Stat {
        Xb,
        Stdp,
        Stdf,
        Pr(BoundArg, BoundArg),
        E(BoundArg, BoundArg),
        Ystar(BoundArg, BoundArg),
    }
    let mut stat: Option<Stat> = None;
    let mut nooffset = false;
    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "nooffset", 5) && arg.is_none() {
            nooffset = true;
            continue;
        }
        let s = if lower == "xb" && arg.is_none() {
            Stat::Xb
        } else if lower == "stdp" && arg.is_none() {
            Stat::Stdp
        } else if lower == "stdf" && arg.is_none() && est.cmd == "xttobit" {
            Stat::Stdf
        } else if lower == "pr" {
            let (a, b) = parse_pair_args(arg.as_deref(), "pr")?;
            Stat::Pr(a, b)
        } else if lower == "e" {
            let (a, b) = parse_pair_args(arg.as_deref(), "e")?;
            Stat::E(a, b)
        } else if abbrev(&lower, "ystar", 2) {
            let (a, b) = parse_pair_args(arg.as_deref(), "ystar")?;
            Stat::Ystar(a, b)
        } else {
            return Err(SessionError::option_not_allowed(&name));
        };
        if stat.is_some() {
            return Err(SessionError::syntax(
                "predict accepts at most one statistic option",
            ));
        }
        stat = Some(s);
    }
    let stat = stat.unwrap_or(Stat::Xb);

    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let targets = parse_predict_targets(session, &head, 1, session.default_numeric_type())?;
    let [(newvar, storage)] = targets.vars.as_slice() else {
        return Err(SessionError::runtime(103, "too many variables specified"));
    };

    let eq = match est.cmd.as_str() {
        "intreg" => "model".to_string(),
        "truncreg" => "eq1".to_string(),
        _ => est.depvar.clone(),
    };
    let sigma = match est.cmd.as_str() {
        // The panel effect is a part of the error.
        "xttobit" => {
            let sigma = |key| scalar_val(est, key).unwrap_or(0.0);
            sigma("sigma_u").hypot(sigma("sigma_e"))
        }
        "tobit" => {
            let var_val = est.b.last().copied().unwrap_or(1.0);
            var_val.max(0.0).sqrt()
        }
        "intreg" => {
            scalar_val(est, "sigma").unwrap_or_else(|| est.b.last().copied().unwrap_or(0.0).exp())
        }
        "truncreg" => {
            scalar_val(est, "sigma").unwrap_or_else(|| est.b.last().copied().unwrap_or(1.0))
        }
        _ => 1.0,
    };

    let offset = match est.cmd.as_str() {
        "xttobit" => "offset1",
        _ => "offset",
    };

    let n_obs = session.dataset().n_obs();
    let rows = EquationRows::new(est, session.dataset());
    let mut vals = Vec::with_capacity(n_obs);
    for (row, &keep) in mask.iter().enumerate().take(n_obs) {
        if !keep {
            vals.push(None);
            continue;
        }
        let v = match &stat {
            Stat::Stdp | Stat::Stdf => {
                let stdp = rows.stdp(&eq, row)?;
                let error = if matches!(stat, Stat::Stdf) {
                    sigma
                } else {
                    0.0
                };
                stdp.map(|se| se.hypot(error))
            }
            Stat::Xb => {
                let xb = rows.xb(&eq, row)?;
                let off = rows.offset(offset, row, nooffset)?;
                xb.zip(off).map(|(a, b)| a + b)
            }
            Stat::Pr(a_arg, b_arg) | Stat::E(a_arg, b_arg) | Stat::Ystar(a_arg, b_arg) => {
                let xb = rows.xb(&eq, row)?;
                let off = rows.offset(offset, row, nooffset)?;
                // `intreg, het()`: every observation has its own.
                let own_sigma = if est.macros.contains_key("het") {
                    rows.xb("lnsigma", row)?.map(f64::exp)
                } else {
                    Some(sigma)
                };
                let a = eval_bound_arg(a_arg, session, row)?;
                let b = eval_bound_arg(b_arg, session, row)?;
                if a.zip(b).is_some_and(|(a, b)| a > b) {
                    let text = "the lower limit is above the upper one";
                    return Err(SessionError::runtime(198, text));
                }
                let of_index = match stat {
                    Stat::Pr(..) => normal_pr,
                    Stat::E(..) => normal_cond_e,
                    _ => normal_ystar,
                };
                xb.zip(off)
                    .zip(own_sigma)
                    .map(|((x, o), sigma)| of_index(x + o, sigma, a, b))
            }
        };
        vals.push(v);
    }

    let dep_lbl = if est.cmd == "intreg" {
        "y"
    } else {
        est.depvar.as_str()
    };
    let label = match &stat {
        Stat::Xb => "Linear prediction".to_string(),
        Stat::Stdf => "S.E. of the forecast".to_string(),
        Stat::Stdp => "S.E. of the prediction".to_string(),
        Stat::Pr(a, b) => format!("Pr({})", fmt_interval_cond(dep_lbl, a, b)),
        Stat::E(BoundArg::Missing, BoundArg::Missing)
        | Stat::Ystar(BoundArg::Missing, BoundArg::Missing) => format!("E({dep_lbl})"),
        Stat::E(a, b) => format!("E({dep_lbl}|{})", fmt_interval_cond(dep_lbl, a, b)),
        Stat::Ystar(a, b) => format!("E({dep_lbl}*|{})", fmt_interval_cond(dep_lbl, a, b)),
    };
    drop(rows);
    add_prediction_variable(session, newvar, *storage, &vals, &label)?;
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// 3. heckman predict
// ---------------------------------------------------------------------------------------------

fn predict_heckman(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    #[derive(Clone, Copy)]
    enum Stat {
        Xb,
        Ycond,
        Yexpected,
        Psel,
        Mills,
        Xbsel,
        Stdp,
        Stdpsel,
    }
    let mut stat: Option<Stat> = None;
    let mut nooffset = false;
    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "nooffset", 5) && arg.is_none() {
            nooffset = true;
            continue;
        }
        let s = if lower == "xb" && arg.is_none() {
            Stat::Xb
        } else if abbrev(&lower, "ycond", 2) && arg.is_none() {
            Stat::Ycond
        } else if abbrev(&lower, "yexpected", 2) && arg.is_none() {
            Stat::Yexpected
        } else if abbrev(&lower, "psel", 2) && arg.is_none() {
            Stat::Psel
        } else if (abbrev(&lower, "mills", 1) || abbrev(&lower, "nshazard", 2)) && arg.is_none() {
            Stat::Mills
        } else if abbrev(&lower, "xbsel", 3) && arg.is_none() {
            Stat::Xbsel
        } else if lower == "stdp" && arg.is_none() {
            Stat::Stdp
        } else if abbrev(&lower, "stdpsel", 5) && arg.is_none() {
            Stat::Stdpsel
        } else {
            return Err(SessionError::option_not_allowed(&name));
        };
        if stat.is_some() {
            return Err(SessionError::syntax(
                "predict accepts at most one statistic option",
            ));
        }
        stat = Some(s);
    }
    let stat = stat.unwrap_or(Stat::Xb);

    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let targets = parse_predict_targets(session, &head, 1, session.default_numeric_type())?;
    let [(newvar, storage)] = targets.vars.as_slice() else {
        return Err(SessionError::runtime(103, "too many variables specified"));
    };

    let eqs = model_equations(est);
    let out_eq = eqs.first().cloned().unwrap_or_default();
    let sel_eq = eqs.get(1).cloned().unwrap_or_else(|| "select".to_string());
    let lambda = scalar_val(est, "lambda").unwrap_or(0.0);

    let n_obs = session.dataset().n_obs();
    let rows = EquationRows::new(est, session.dataset());
    let mut vals = Vec::with_capacity(n_obs);
    for (row, &keep) in mask.iter().enumerate().take(n_obs) {
        if !keep {
            vals.push(None);
            continue;
        }
        let v = match stat {
            Stat::Stdp => rows.stdp(&out_eq, row)?,
            Stat::Stdpsel => rows.stdp(&sel_eq, row)?,
            Stat::Xb => {
                let xb = rows.xb(&out_eq, row)?;
                let o1 = rows.offset("offset1", row, nooffset)?;
                xb.zip(o1).map(|(a, b)| a + b)
            }
            Stat::Xbsel => {
                let zg = rows.xb(&sel_eq, row)?;
                let o2 = rows.offset("offset2", row, nooffset)?;
                zg.zip(o2).map(|(a, b)| a + b)
            }
            Stat::Psel => {
                let zg = rows.xb(&sel_eq, row)?;
                let o2 = rows.offset("offset2", row, nooffset)?;
                zg.zip(o2).map(|(a, b)| norm_cdf(a + b))
            }
            Stat::Mills => {
                let zg = rows.xb(&sel_eq, row)?;
                let o2 = rows.offset("offset2", row, nooffset)?;
                zg.zip(o2).map(|(a, b)| inv_mills(a + b))
            }
            Stat::Ycond => {
                let xb = rows.xb(&out_eq, row)?;
                let o1 = rows.offset("offset1", row, nooffset)?;
                let zg = rows.xb(&sel_eq, row)?;
                let o2 = rows.offset("offset2", row, nooffset)?;
                match (xb, o1, zg, o2) {
                    (Some(x), Some(ox), Some(z), Some(oz)) => {
                        Some((x + ox) + lambda * inv_mills(z + oz))
                    }
                    _ => None,
                }
            }
            Stat::Yexpected => {
                let xb = rows.xb(&out_eq, row)?;
                let o1 = rows.offset("offset1", row, nooffset)?;
                let zg = rows.xb(&sel_eq, row)?;
                let o2 = rows.offset("offset2", row, nooffset)?;
                match (xb, o1, zg, o2) {
                    (Some(x), Some(ox), Some(z), Some(oz)) => {
                        let zz = z + oz;
                        Some(norm_cdf(zz) * ((x + ox) + lambda * inv_mills(zz)))
                    }
                    _ => None,
                }
            }
        };
        vals.push(v);
    }

    let label = match stat {
        Stat::Xb => "Linear prediction".to_string(),
        Stat::Stdp => "S.E. of the prediction".to_string(),
        Stat::Ycond => format!("E({out_eq}|Zg>0)"),
        Stat::Yexpected => format!("E({out_eq}*|Pr({sel_eq}))"),
        Stat::Psel => format!("Pr({sel_eq})"),
        Stat::Mills => "Mills' ratio".to_string(),
        Stat::Xbsel => format!("Linear prediction of {sel_eq}"),
        Stat::Stdpsel => format!("S.E. of prediction of {sel_eq}"),
    };
    drop(rows);
    add_prediction_variable(session, newvar, *storage, &vals, &label)?;
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// 4. heckprobit predict
// ---------------------------------------------------------------------------------------------

fn predict_heckprobit(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    #[derive(Clone, Copy)]
    enum Stat {
        Pmargin,
        P11,
        P10,
        P01,
        P00,
        Psel,
        Pcond,
        Xb,
        Xbsel,
        Stdp,
        Stdpsel,
    }
    let mut stat: Option<Stat> = None;
    let mut nooffset = false;
    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        let s = if abbrev(&lower, "pmargin", 2) && arg.is_none() {
            Stat::Pmargin
        } else if lower == "p11" && arg.is_none() {
            Stat::P11
        } else if lower == "p10" && arg.is_none() {
            Stat::P10
        } else if lower == "p01" && arg.is_none() {
            Stat::P01
        } else if lower == "p00" && arg.is_none() {
            Stat::P00
        } else if abbrev(&lower, "psel", 2) && arg.is_none() {
            Stat::Psel
        } else if abbrev(&lower, "pcond", 2) && arg.is_none() {
            Stat::Pcond
        } else if lower == "xb" && arg.is_none() {
            Stat::Xb
        } else if abbrev(&lower, "xbsel", 3) && arg.is_none() {
            Stat::Xbsel
        } else if lower == "stdp" && arg.is_none() {
            Stat::Stdp
        } else if abbrev(&lower, "stdpsel", 5) && arg.is_none() {
            Stat::Stdpsel
        } else if abbrev(&lower, "nooffset", 5) && arg.is_none() {
            nooffset = true;
            continue;
        } else {
            return Err(SessionError::option_not_allowed(&name));
        };
        if stat.is_some() {
            return Err(SessionError::syntax(
                "predict accepts at most one statistic option",
            ));
        }
        stat = Some(s);
    }
    let stat = stat.unwrap_or(Stat::Pmargin);

    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let targets = parse_predict_targets(session, &head, 1, session.default_numeric_type())?;
    let [(newvar, storage)] = targets.vars.as_slice() else {
        return Err(SessionError::runtime(103, "too many variables specified"));
    };

    let eqs = model_equations(est);
    let out_eq = eqs.first().cloned().unwrap_or_default();
    let sel_eq = eqs.get(1).cloned().unwrap_or_else(|| "select".to_string());
    let rho = scalar_val(est, "rho").unwrap_or(0.0);

    let n_obs = session.dataset().n_obs();
    let rows = EquationRows::new(est, session.dataset());
    let mut vals = Vec::with_capacity(n_obs);
    for (row, &keep) in mask.iter().enumerate().take(n_obs) {
        if !keep {
            vals.push(None);
            continue;
        }
        let xb_with_off = |row: usize| -> Result<Option<f64>, SessionError> {
            let xb = rows.xb(&out_eq, row)?;
            let o1 = rows.offset("offset1", row, nooffset)?;
            Ok(xb.zip(o1).map(|(a, b)| a + b))
        };
        let zg_with_off = |row: usize| -> Result<Option<f64>, SessionError> {
            let zg = rows.xb(&sel_eq, row)?;
            let o2 = rows.offset("offset2", row, nooffset)?;
            Ok(zg.zip(o2).map(|(a, b)| a + b))
        };
        let v = match stat {
            Stat::Stdp => rows.stdp(&out_eq, row)?,
            Stat::Stdpsel => rows.stdp(&sel_eq, row)?,
            Stat::Xb => xb_with_off(row)?,
            Stat::Xbsel => zg_with_off(row)?,
            Stat::Pmargin => xb_with_off(row)?.map(norm_cdf),
            Stat::Psel => zg_with_off(row)?.map(norm_cdf),
            Stat::P11 => {
                let xb = xb_with_off(row)?;
                let zg = zg_with_off(row)?;
                xb.zip(zg).map(|(x, z)| bvn_cdf(x, z, rho))
            }
            Stat::P10 => {
                let xb = xb_with_off(row)?;
                let zg = zg_with_off(row)?;
                xb.zip(zg).map(|(x, z)| bvn_cdf(x, -z, -rho))
            }
            Stat::P01 => {
                let xb = xb_with_off(row)?;
                let zg = zg_with_off(row)?;
                xb.zip(zg).map(|(x, z)| bvn_cdf(-x, z, -rho))
            }
            Stat::P00 => {
                let xb = xb_with_off(row)?;
                let zg = zg_with_off(row)?;
                xb.zip(zg).map(|(x, z)| bvn_cdf(-x, -z, rho))
            }
            Stat::Pcond => {
                let xb = xb_with_off(row)?;
                let zg = zg_with_off(row)?;
                xb.zip(zg).and_then(|(x, z)| {
                    let ps = norm_cdf(z);
                    (ps > 0.0).then(|| bvn_cdf(x, z, rho) / ps)
                })
            }
        };
        vals.push(v);
    }

    let label = match stat {
        Stat::Pmargin => format!("Pr({out_eq}=1)"),
        Stat::Pcond => format!("Pr({out_eq}=1|{sel_eq}=1)"),
        Stat::P11 => format!("Pr({out_eq}=1,{sel_eq}=1)"),
        Stat::P10 => format!("Pr({out_eq}=1,{sel_eq}=0)"),
        Stat::P01 => format!("Pr({out_eq}=0,{sel_eq}=1)"),
        Stat::P00 => format!("Pr({out_eq}=0,{sel_eq}=0)"),
        Stat::Psel => format!("Pr({sel_eq})"),
        Stat::Xb => format!("Linear prediction of {out_eq}"),
        Stat::Xbsel => format!("Linear prediction of {sel_eq}"),
        Stat::Stdp => format!("S.E. of prediction of {out_eq}"),
        Stat::Stdpsel => format!("S.E. of prediction of {sel_eq}"),
    };
    drop(rows);
    add_prediction_variable(session, newvar, *storage, &vals, &label)?;
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// 5. etregress predict
// ---------------------------------------------------------------------------------------------

fn predict_etregress(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    #[derive(Clone, Copy)]
    enum Stat {
        Xb,
        Yctrt,
        Ycntrt,
        Cte,
        Ptrt,
        Xbtrt,
        Stdp,
    }
    let mut stat: Option<Stat> = None;
    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        let s = if lower == "xb" && arg.is_none() {
            Stat::Xb
        } else if lower == "yctrt" && arg.is_none() {
            Stat::Yctrt
        } else if lower == "ycntrt" && arg.is_none() {
            Stat::Ycntrt
        } else if lower == "cte" && arg.is_none() {
            Stat::Cte
        } else if lower == "ptrt" && arg.is_none() {
            Stat::Ptrt
        } else if lower == "xbtrt" && arg.is_none() {
            Stat::Xbtrt
        } else if lower == "stdp" && arg.is_none() {
            Stat::Stdp
        } else {
            return Err(SessionError::option_not_allowed(&name));
        };
        if stat.is_some() {
            return Err(SessionError::syntax(
                "predict accepts at most one statistic option",
            ));
        }
        stat = Some(s);
    }
    let stat = stat.unwrap_or(Stat::Xb);
    let is_twostep = est.macros.get("method").map(String::as_str) == Some("twostep");
    if is_twostep && matches!(stat, Stat::Cte) {
        return Err(SessionError::runtime(
            198,
            "option cte not allowed after twostep",
        ));
    }

    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let targets = parse_predict_targets(session, &head, 1, session.default_numeric_type())?;
    let [(newvar, storage)] = targets.vars.as_slice() else {
        return Err(SessionError::runtime(103, "too many variables specified"));
    };

    let eqs = model_equations(est);
    let out_eq = eqs.first().cloned().unwrap_or_default();
    let trt_eq = eqs.get(1).cloned().unwrap_or_default();
    let is_poutcomes = est.macros.contains_key("poutcomes");
    let lambda = scalar_val(est, "lambda").unwrap_or(0.0);
    let lambda0 = if is_poutcomes {
        scalar_val(est, "lambda0").unwrap_or(0.0)
    } else {
        lambda
    };
    let lambda1 = if is_poutcomes {
        scalar_val(est, "lambda1").unwrap_or(0.0)
    } else {
        lambda
    };

    let (out_sub, out_idx) = equation_subdesign(&est.design, &out_eq);
    let eval_xb_with_treat = |row: usize, treat_val: f64| -> Result<Option<f64>, SessionError> {
        let ds = session.dataset();
        let mut acc = 0.0;
        for (pos, col) in out_sub.columns.iter().enumerate() {
            if col.is_omitted {
                continue;
            }
            let mut prod = 1.0;
            for comp in &col.components {
                let cv = match comp {
                    FittedComponent::Constant => 1.0,
                    FittedComponent::Continuous { var, .. } => {
                        if var == &trt_eq {
                            treat_val
                        } else {
                            let Some(v) = ds.variable(var) else {
                                return Err(SessionError::runtime(
                                    111,
                                    format!("variable {var} not found"),
                                ));
                            };
                            match v.data().get_num(row) {
                                Some(StataNum::Finite(x)) => x,
                                _ => return Ok(None),
                            }
                        }
                    }
                    FittedComponent::FactorLevel { var, level, .. } => {
                        let raw = if var == &trt_eq {
                            treat_val
                        } else {
                            let Some(v) = ds.variable(var) else {
                                return Err(SessionError::runtime(
                                    111,
                                    format!("variable {var} not found"),
                                ));
                            };
                            match v.data().get_num(row) {
                                Some(StataNum::Finite(x)) => x,
                                _ => return Ok(None),
                            }
                        };
                        if (raw - (*level as f64)).abs() < 1e-12 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                };
                prod *= cv;
            }
            acc += prod * est.b[out_idx[pos]];
        }
        Ok(Some(acc))
    };

    let n_obs = session.dataset().n_obs();
    let rows = EquationRows::new(est, session.dataset());
    let mut vals = Vec::with_capacity(n_obs);
    for (row, &keep) in mask.iter().enumerate().take(n_obs) {
        if !keep {
            vals.push(None);
            continue;
        }
        let v = match stat {
            Stat::Stdp => rows.stdp(&out_eq, row)?,
            Stat::Xb => rows.xb(&out_eq, row)?,
            Stat::Xbtrt => rows.xb(&trt_eq, row)?,
            Stat::Ptrt => rows.xb(&trt_eq, row)?.map(norm_cdf),
            Stat::Cte => {
                let xb1 = eval_xb_with_treat(row, 1.0)?;
                let xb0 = eval_xb_with_treat(row, 0.0)?;
                let zg = rows.xb(&trt_eq, row)?;
                match (xb1, xb0, zg) {
                    (Some(u1), Some(u0), Some(_)) if !is_poutcomes => Some(u1 - u0),
                    (Some(u1), Some(u0), Some(z)) => {
                        let t_val = session
                            .dataset()
                            .variable(&trt_eq)
                            .and_then(|v| v.data().get_num(row));
                        match t_val {
                            Some(StataNum::Finite(tv)) if tv != 0.0 => {
                                Some((u1 - u0) + (lambda1 - lambda0) * inv_mills(z))
                            }
                            Some(StataNum::Finite(_)) => {
                                Some((u1 - u0) - (lambda1 - lambda0) * inv_mills(-z))
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                }
            }
            Stat::Yctrt | Stat::Ycntrt => {
                let xb_target = match stat {
                    Stat::Yctrt => eval_xb_with_treat(row, 1.0)?,
                    Stat::Ycntrt => eval_xb_with_treat(row, 0.0)?,
                    _ => unreachable!(),
                };
                let zg = rows.xb(&trt_eq, row)?;
                match (xb_target, zg) {
                    (Some(xb), Some(z)) => match stat {
                        Stat::Yctrt => Some(xb + lambda1 * inv_mills(z)),
                        Stat::Ycntrt => Some(xb - lambda0 * inv_mills(-z)),
                        _ => unreachable!(),
                    },
                    _ => None,
                }
            }
        };
        vals.push(v);
    }

    let label = match stat {
        Stat::Xb => "Linear prediction".to_string(),
        Stat::Stdp => "S.E. of the prediction".to_string(),
        Stat::Yctrt => format!("e({out_eq}|c=1)"),
        Stat::Ycntrt => format!("E({out_eq}|C=0)"),
        Stat::Cte => "Conditional treatment effect".to_string(),
        Stat::Ptrt => format!("Pr({trt_eq})"),
        Stat::Xbtrt => format!("Linear prediction of {trt_eq}"),
    };
    drop(rows);
    add_prediction_variable(session, newvar, *storage, &vals, &label)?;
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// 6. biprobit predict
// ---------------------------------------------------------------------------------------------

fn predict_biprobit(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    #[derive(Clone, Copy)]
    enum Stat {
        P11,
        P10,
        P01,
        P00,
        Pmarg1,
        Pmarg2,
        Pcond1,
        Pcond2,
        Xb1,
        Xb2,
        Stdp1,
        Stdp2,
    }
    let mut stat: Option<Stat> = None;
    let mut nooffset = false;
    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "nooffset", 5) && arg.is_none() {
            nooffset = true;
            continue;
        }
        let s = if lower == "p11" && arg.is_none() {
            Stat::P11
        } else if lower == "p10" && arg.is_none() {
            Stat::P10
        } else if lower == "p01" && arg.is_none() {
            Stat::P01
        } else if lower == "p00" && arg.is_none() {
            Stat::P00
        } else if lower == "pmarg1" && arg.is_none() {
            Stat::Pmarg1
        } else if lower == "pmarg2" && arg.is_none() {
            Stat::Pmarg2
        } else if lower == "pcond1" && arg.is_none() {
            Stat::Pcond1
        } else if lower == "pcond2" && arg.is_none() {
            Stat::Pcond2
        } else if lower == "xb1" && arg.is_none() {
            Stat::Xb1
        } else if lower == "xb2" && arg.is_none() {
            Stat::Xb2
        } else if lower == "stdp1" && arg.is_none() {
            Stat::Stdp1
        } else if lower == "stdp2" && arg.is_none() {
            Stat::Stdp2
        } else {
            return Err(SessionError::option_not_allowed(&name));
        };
        if stat.is_some() {
            return Err(SessionError::syntax(
                "predict accepts at most one statistic option",
            ));
        }
        stat = Some(s);
    }
    let stat = stat.unwrap_or(Stat::P11);

    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let targets = parse_predict_targets(session, &head, 1, session.default_numeric_type())?;
    let [(newvar, storage)] = targets.vars.as_slice() else {
        return Err(SessionError::runtime(103, "too many variables specified"));
    };

    let eqs = model_equations(est);
    let eq1 = eqs.first().cloned().unwrap_or_default();
    let eq2 = eqs.get(1).cloned().unwrap_or_default();
    let rho = scalar_val(est, "rho").unwrap_or(0.0);

    let n_obs = session.dataset().n_obs();
    let rows = EquationRows::new(est, session.dataset());
    let mut vals = Vec::with_capacity(n_obs);
    for (row, &keep) in mask.iter().enumerate().take(n_obs) {
        if !keep {
            vals.push(None);
            continue;
        }
        let get_e1 = || -> Result<Option<f64>, SessionError> {
            let x = rows.xb(&eq1, row)?;
            let o = rows.offset("offset1", row, nooffset)?;
            Ok(x.zip(o).map(|(a, b)| a + b))
        };
        let get_e2 = || -> Result<Option<f64>, SessionError> {
            let x = rows.xb(&eq2, row)?;
            let o = rows.offset("offset2", row, nooffset)?;
            Ok(x.zip(o).map(|(a, b)| a + b))
        };
        let v = match stat {
            Stat::Stdp1 => rows.stdp(&eq1, row)?,
            Stat::Stdp2 => rows.stdp(&eq2, row)?,
            Stat::Xb1 => get_e1()?,
            Stat::Xb2 => get_e2()?,
            Stat::Pmarg1 => get_e1()?.map(norm_cdf),
            Stat::Pmarg2 => get_e2()?.map(norm_cdf),
            Stat::P11 => get_e1()?.zip(get_e2()?).map(|(a, b)| bvn_cdf(a, b, rho)),
            Stat::P10 => get_e1()?.zip(get_e2()?).map(|(a, b)| bvn_cdf(a, -b, -rho)),
            Stat::P01 => get_e1()?.zip(get_e2()?).map(|(a, b)| bvn_cdf(-a, b, -rho)),
            Stat::P00 => get_e1()?.zip(get_e2()?).map(|(a, b)| bvn_cdf(-a, -b, rho)),
            Stat::Pcond1 => get_e1()?.zip(get_e2()?).and_then(|(a, b)| {
                let p2 = norm_cdf(b);
                (p2 > 0.0).then(|| bvn_cdf(a, b, rho) / p2)
            }),
            Stat::Pcond2 => get_e1()?.zip(get_e2()?).and_then(|(a, b)| {
                let p1 = norm_cdf(a);
                (p1 > 0.0).then(|| bvn_cdf(a, b, rho) / p1)
            }),
        };
        vals.push(v);
    }

    let label = match stat {
        Stat::P11 => format!("Pr({eq1}=1,{eq2}=1)"),
        Stat::P10 => format!("Pr({eq1}=1,{eq2}=0)"),
        Stat::P01 => format!("Pr({eq1}=0,{eq2}=1)"),
        Stat::P00 => format!("Pr({eq1}=0,{eq2}=0)"),
        Stat::Pmarg1 => format!("Pr({eq1}=1)"),
        Stat::Pmarg2 => format!("Pr({eq2}=1)"),
        Stat::Pcond1 => format!("Pr({eq1}=1|{eq2}=1)"),
        Stat::Pcond2 => format!("Pr({eq2}=1|{eq1}=1)"),
        Stat::Xb1 => format!("Linear prediction of {eq1}"),
        Stat::Xb2 => format!("Linear prediction of {eq2}"),
        Stat::Stdp1 => format!("S.E. of prediction of {eq1}"),
        Stat::Stdp2 => format!("S.E. of prediction of {eq2}"),
    };
    drop(rows);
    add_prediction_variable(session, newvar, *storage, &vals, &label)?;
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// 7. mprobit predict
// ---------------------------------------------------------------------------------------------

fn resolve_mprobit_outcome(
    est: &EstimationResult,
    eqs: &[String],
    arg: &str,
) -> Result<usize, SessionError> {
    let t = arg.trim();
    if let Some(num) = t.strip_prefix('#') {
        let k: usize = num
            .parse()
            .map_err(|_| SessionError::runtime(198, format!("outcome({arg}) invalid")))?;
        if k == 0 || k > eqs.len() {
            return Err(SessionError::runtime(
                198,
                format!("outcome({arg}) out of range"),
            ));
        }
        return Ok(k - 1);
    }
    if let Some(pos) = eqs.iter().position(|e| e == t) {
        return Ok(pos);
    }
    if let Ok(v) = t.parse::<f64>()
        && let Some(mat) = est.extra_matrices.get("outcomes")
    {
        for (i, cell) in mat.values.iter().enumerate() {
            if let crate::session::MatrixCell::Finite(mv) = cell
                && (*mv - v).abs() < 1e-12
            {
                return Ok(i);
            }
        }
    }
    Err(SessionError::runtime(
        198,
        format!("outcome({arg}) not found"),
    ))
}

fn predict_mprobit(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    #[derive(Clone, Copy)]
    enum Stat {
        Pr,
        Xb,
        Stdp,
    }
    let mut stat: Option<Stat> = None;
    let mut outcome_opt: Option<String> = None;
    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "outcome", 1) || abbrev(&lower, "equation", 2) {
            outcome_opt = Some(arg.unwrap_or_default());
        } else if (lower == "pr" || lower == "p") && arg.is_none() {
            stat = Some(Stat::Pr);
        } else if lower == "xb" && arg.is_none() {
            stat = Some(Stat::Xb);
        } else if lower == "stdp" && arg.is_none() {
            stat = Some(Stat::Stdp);
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }
    let stat = stat.unwrap_or(Stat::Pr);
    let eqs = model_equations(est);
    let n_out = eqs.len();
    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let targets = parse_predict_targets(session, &head, n_out, session.default_numeric_type())?;

    let n_obs = session.dataset().n_obs();
    let rows = EquationRows::new(est, session.dataset());
    let intpoints = scalar_val(est, "k_points").unwrap_or(15.0) as usize;
    let scale = if scalar_val(est, "probitparam").unwrap_or(0.0) != 0.0 {
        std::f64::consts::SQRT_2
    } else {
        1.0
    };
    let (gh_z, gh_w) = gauss_hermite_normal(intpoints.max(2));

    match stat {
        Stat::Xb | Stat::Stdp => {
            if targets.vars.len() != 1 {
                return Err(SessionError::runtime(103, "too many variables specified"));
            }
            let out_idx = match outcome_opt.as_deref() {
                Some(a) => resolve_mprobit_outcome(est, &eqs, a)?,
                None => 0,
            };
            let eq = &eqs[out_idx];
            let mut vals = Vec::with_capacity(n_obs);
            for (row, &keep) in mask.iter().enumerate().take(n_obs) {
                if !keep {
                    vals.push(None);
                    continue;
                }
                let v = if matches!(stat, Stat::Xb) {
                    rows.xb(eq, row)?
                } else {
                    rows.stdp(eq, row)?
                };
                vals.push(v);
            }
            let (ref name, storage) = targets.vars[0];
            let label = if matches!(stat, Stat::Xb) {
                format!("Linear prediction, {}={eq}", est.depvar)
            } else {
                format!(
                    "Standard error of the linear prediction, {}={eq}",
                    est.depvar
                )
            };
            drop(rows);
            add_prediction_variable(session, name, storage, &vals, &label)?;
        }
        Stat::Pr => {
            let selected_outcomes: Vec<usize> = if targets.vars.len() == 1 {
                let idx = match outcome_opt.as_deref() {
                    Some(a) => resolve_mprobit_outcome(est, &eqs, a)?,
                    None => 0,
                };
                vec![idx]
            } else if targets.vars.len() == n_out {
                (0..n_out).collect()
            } else {
                return Err(SessionError::runtime(
                    103,
                    format!("expected 1 or {n_out} variables"),
                ));
            };

            let mut all_vals = vec![vec![None; n_obs]; selected_outcomes.len()];
            for (row, &keep) in mask.iter().enumerate().take(n_obs) {
                if !keep {
                    continue;
                }
                let mut eta = Vec::with_capacity(n_out);
                let mut ok = true;
                for eq in &eqs {
                    match rows.xb(eq, row)? {
                        Some(e) => eta.push(e),
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    continue;
                }
                for (slot, &oi) in selected_outcomes.iter().enumerate() {
                    all_vals[slot][row] = Some(mprobit_prob(&eta, oi, scale, &gh_z, &gh_w));
                }
            }
            let pr_label = format!("Pr({}==)", est.depvar);
            drop(rows);
            for ((name, storage), vals) in targets.vars.iter().zip(all_vals.iter()) {
                add_prediction_variable(session, name, *storage, vals, &pr_label)?;
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// 8. clogit predict (pc1, pu0, xb, stdp)
// ---------------------------------------------------------------------------------------------

fn predict_clogit(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    #[derive(Clone, Copy)]
    enum Stat {
        Pc1,
        Pu0,
        Xb,
        Stdp,
    }
    let mut stat: Option<Stat> = None;
    let mut nooffset = false;
    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "nooffset", 5) && arg.is_none() {
            nooffset = true;
            continue;
        }
        let s = if lower == "pc1" && arg.is_none() {
            Stat::Pc1
        } else if lower == "pu0" && arg.is_none() {
            Stat::Pu0
        } else if lower == "xb" && arg.is_none() {
            Stat::Xb
        } else if lower == "stdp" && arg.is_none() {
            Stat::Stdp
        } else {
            return Err(SessionError::option_not_allowed(&name));
        };
        if stat.is_some() {
            return Err(SessionError::syntax(
                "predict accepts at most one statistic option",
            ));
        }
        stat = Some(s);
    }
    let stat = stat.unwrap_or(Stat::Pc1);

    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let targets = parse_predict_targets(session, &head, 1, session.default_numeric_type())?;
    let [(newvar, storage)] = targets.vars.as_slice() else {
        return Err(SessionError::runtime(103, "too many variables specified"));
    };

    let eq = &est.depvar;
    let n_obs = session.dataset().n_obs();
    let rows = EquationRows::new(est, session.dataset());

    let vals = match stat {
        Stat::Stdp => {
            let mut out = Vec::with_capacity(n_obs);
            for (row, &keep) in mask.iter().enumerate().take(n_obs) {
                if !keep {
                    out.push(None);
                } else {
                    out.push(rows.stdp(eq, row)?);
                }
            }
            out
        }
        Stat::Xb | Stat::Pu0 => {
            let mut out = Vec::with_capacity(n_obs);
            for (row, &keep) in mask.iter().enumerate().take(n_obs) {
                if !keep {
                    out.push(None);
                    continue;
                }
                let xb = rows.xb(eq, row)?;
                let off = rows.offset("offset", row, nooffset)?;
                let eta = xb.zip(off).map(|(a, b)| a + b);
                out.push(match stat {
                    Stat::Xb => eta,
                    Stat::Pu0 => eta.map(|z| 1.0 / (1.0 + (-z).exp())),
                    _ => unreachable!(),
                });
            }
            out
        }
        Stat::Pc1 => {
            let grp_var = est
                .macros
                .get("group")
                .or_else(|| est.macros.get("ivar"))
                .ok_or_else(|| SessionError::runtime(301, "group variable not stored in e()"))?;
            if session.dataset().variable(grp_var).is_none() {
                return Err(SessionError::runtime(
                    111,
                    format!("variable {grp_var} not found"),
                ));
            }
            let mut etas: Vec<Option<f64>> = vec![None; n_obs];
            let mut g_map: BTreeMap<FeKeyAtom, Vec<usize>> = BTreeMap::new();
            for (row, &keep) in mask.iter().enumerate().take(n_obs) {
                if !keep {
                    continue;
                }
                let xb = rows.xb(eq, row)?;
                let off = rows.offset("offset", row, nooffset)?;
                let Some(e) = xb.zip(off).map(|(a, b)| a + b) else {
                    continue;
                };
                let Some(grp_col) = session.dataset().variable(grp_var) else {
                    return Err(SessionError::runtime(
                        111,
                        format!("variable {grp_var} not found"),
                    ));
                };
                let cell = grp_col.data().get(row);
                let Some(key) = cell.as_ref().and_then(FeKeyAtom::from_stata_value) else {
                    continue;
                };
                etas[row] = Some(e);
                g_map.entry(key).or_default().push(row);
            }
            let mut out = vec![None; n_obs];
            for (_k, rows) in g_map {
                let max_e = rows
                    .iter()
                    .filter_map(|&r| etas[r])
                    .fold(f64::NEG_INFINITY, f64::max);
                let sum_exp: f64 = rows
                    .iter()
                    .filter_map(|&r| etas[r].map(|e| (e - max_e).exp()))
                    .sum();
                if sum_exp > 0.0 && sum_exp.is_finite() {
                    for r in rows {
                        if let Some(e) = etas[r] {
                            out[r] = Some((e - max_e).exp() / sum_exp);
                        }
                    }
                }
            }
            out
        }
    };

    let label = match stat {
        Stat::Pc1 => {
            let gname = est
                .macros
                .get("group")
                .or_else(|| est.macros.get("ivar"))
                .map(String::as_str)
                .unwrap_or("grp");
            format!("Pr({eq}|single outcome w/i {gname})")
        }
        Stat::Pu0 => format!("Pr({eq}|fixed effect is 0)"),
        Stat::Xb => "Linear prediction".to_string(),
        Stat::Stdp => "S.E. of the prediction".to_string(),
    };
    drop(rows);
    add_prediction_variable(session, newvar, *storage, &vals, &label)?;
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// 9. sureg / reg3 predict
// ---------------------------------------------------------------------------------------------

fn resolve_system_eq(eqs: &[String], arg: &str) -> Result<usize, SessionError> {
    let t = arg.trim();
    if let Some(num) = t.strip_prefix('#') {
        let k: usize = num
            .parse()
            .map_err(|_| SessionError::runtime(198, format!("equation({arg}) invalid")))?;
        if k == 0 || k > eqs.len() {
            return Err(SessionError::runtime(
                198,
                format!("equation({arg}) out of range"),
            ));
        }
        return Ok(k - 1);
    }
    eqs.iter()
        .position(|e| e == t)
        .ok_or_else(|| SessionError::runtime(303, format!("equation {arg} not found")))
}

fn predict_system(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    #[derive(Clone, Copy)]
    enum Stat {
        Xb,
        Residuals,
        Stdp,
    }
    let mut stat: Option<Stat> = None;
    let mut eq_arg: Option<String> = None;
    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "equation", 2) {
            eq_arg = Some(arg.unwrap_or_default());
        } else if lower == "xb" && arg.is_none() {
            stat = Some(Stat::Xb);
        } else if abbrev(&lower, "residuals", 1) && arg.is_none() {
            stat = Some(Stat::Residuals);
        } else if lower == "stdp" && arg.is_none() {
            stat = Some(Stat::Stdp);
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }
    let stat = stat.unwrap_or(Stat::Xb);
    let eqs = model_equations(est);
    let depvars: Vec<&str> = est.depvar.split_whitespace().collect();
    let eq_idx = match eq_arg.as_deref() {
        Some(a) => resolve_system_eq(&eqs, a)?,
        None => 0,
    };
    let eq_name = &eqs[eq_idx];
    let dep_name = depvars.get(eq_idx).copied().unwrap_or(eq_name.as_str());

    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let targets = parse_predict_targets(session, &head, 1, session.default_numeric_type())?;
    let [(newvar, storage)] = targets.vars.as_slice() else {
        return Err(SessionError::runtime(103, "too many variables specified"));
    };

    let n_obs = session.dataset().n_obs();
    let rows = EquationRows::new(est, session.dataset());
    let mut vals = Vec::with_capacity(n_obs);
    for (row, &keep) in mask.iter().enumerate().take(n_obs) {
        if !keep {
            vals.push(None);
            continue;
        }
        let v = match stat {
            Stat::Xb => rows.xb(eq_name, row)?,
            Stat::Stdp => rows.stdp(eq_name, row)?,
            Stat::Residuals => {
                let xb = rows.xb(eq_name, row)?;
                let y = session
                    .dataset()
                    .variable(dep_name)
                    .ok_or_else(|| {
                        SessionError::runtime(111, format!("variable {dep_name} not found"))
                    })?
                    .data()
                    .get_num(row)
                    .and_then(|n| match n {
                        StataNum::Finite(v) => Some(v),
                        _ => None,
                    });
                y.zip(xb).map(|(yv, xbv)| yv - xbv)
            }
        };
        vals.push(v);
    }
    let label = match stat {
        Stat::Xb => "Linear prediction".to_string(),
        Stat::Stdp => "S.E. of the prediction".to_string(),
        Stat::Residuals => format!("Residuals: {eq_name}"),
    };
    drop(rows);
    add_prediction_variable(session, newvar, *storage, &vals, &label)?;
    Ok(())
}

// =============================================================================================
// Milestone 2 `predict`: `mixed`, `meglm`, `xtpcse`, `xtgee`, `xtlogit`, `xtprobit`,
// `xtnbreg`, `xtpoisson`, `xtabond`, `xtregar`, `xtivreg`
// =============================================================================================

fn eval_re_entry_inner(
    entry: &AbsorbedFeEstimate,
    session: &StataSession,
    row: usize,
    multiply_slope: bool,
    unseen_group_default: Option<f64>,
) -> Result<Option<f64>, SessionError> {
    let ds = session.dataset();
    let mut atoms = Vec::with_capacity(entry.group_vars.len());
    for gvar in &entry.group_vars {
        if gvar == "_all" {
            atoms.push(FeKeyAtom::Str("_all".to_string()));
        } else {
            let var = ds
                .variable(gvar)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {gvar} not found")))?;
            let Some(val) = var.data().get(row) else {
                return Ok(None);
            };
            let Some(atom) = FeKeyAtom::from_stata_value(&val) else {
                return Ok(None);
            };
            atoms.push(atom);
        }
    }
    let key = FeGroupKey::Tuple(atoms);
    let coef = match entry.group_values.get(&key) {
        Some(&v) => v,
        None => match unseen_group_default {
            Some(d) => d,
            None => return Ok(None),
        },
    };
    if multiply_slope && let Some(svar) = &entry.slope_var {
        let var = ds
            .variable(svar)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {svar} not found")))?;
        let Some(StataNum::Finite(v)) = var.data().get_num(row) else {
            return Ok(None);
        };
        Ok(Some(coef * v))
    } else {
        Ok(Some(coef))
    }
}

fn eval_re_entry(
    entry: &AbsorbedFeEstimate,
    session: &StataSession,
    row: usize,
    multiply_slope: bool,
) -> Result<Option<f64>, SessionError> {
    eval_re_entry_inner(entry, session, row, multiply_slope, None)
}

/// Takes the rows out of `mask` whose groups the fit has not seen. Black-box Stata 19.5: the
/// variable of an `R.varname` equation is no level, so its other values cost its own effect only.
fn drop_unseen_groups(
    session: &StataSession,
    est: &EstimationResult,
    deepest: Option<&AbsorbedFeEstimate>,
    mask: &mut [bool],
) -> Result<(), SessionError> {
    let Some(entry) = deepest else {
        return Ok(());
    };
    // `R.varname` comes behind the levels in `group_vars`.
    let names = est.macros.get("ivars").map_or("", String::as_str);
    let is_level = |name: &str| name != "_all" && names.split_whitespace().any(|n| n == name);
    let levels: BTreeSet<&str> = names.split_whitespace().filter(|n| is_level(n)).collect();
    let places = entry.group_vars.iter().enumerate();
    let places = places.filter(|(_, name)| is_level(name));
    let places: Vec<(usize, &String)> = places.take(levels.len()).collect();
    let seen: HashSet<Vec<&FeKeyAtom>> = entry
        .group_values
        .keys()
        .map(|FeGroupKey::Tuple(atoms)| places.iter().map(|(at, _)| &atoms[*at]).collect())
        .collect();
    let columns = places.iter().map(|(_, name)| {
        let column = session.dataset().variable(name);
        column.ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))
    });
    let columns = columns.collect::<Result<Vec<_>, _>>()?;
    for (row, keep) in mask.iter_mut().enumerate().filter(|(_, keep)| **keep) {
        let atom = |v: &&StataVariable| FeKeyAtom::from_stata_value(&v.data().get(row)?);
        let atoms: Option<Vec<FeKeyAtom>> = columns.iter().map(atom).collect();
        *keep = atoms.is_some_and(|atoms| seen.contains(&atoms.iter().collect::<Vec<_>>()));
    }
    Ok(())
}

fn eval_re_zu(
    entries: &[&AbsorbedFeEstimate],
    session: &StataSession,
    row: usize,
) -> Result<Option<f64>, SessionError> {
    let mut acc = 0.0;
    for e in entries {
        let Some(v) = eval_re_entry_inner(e, session, row, true, None)? else {
            return Ok(None);
        };
        acc += v;
    }
    Ok(Some(acc))
}

fn eval_re_zu_from_eb_cols(
    entries: &[&AbsorbedFeEstimate],
    eb_cols: &[Vec<Option<f64>>],
    session: &StataSession,
    row: usize,
) -> Result<Option<f64>, SessionError> {
    let ds = session.dataset();
    let mut acc = 0.0;
    for (e_idx, e) in entries.iter().enumerate() {
        let Some(coef) = eb_cols
            .get(e_idx)
            .and_then(|c| c.get(row))
            .copied()
            .flatten()
        else {
            return Ok(None);
        };
        if let Some(svar) = &e.slope_var {
            if let Some(var) = ds.variable(svar) {
                let Some(StataNum::Finite(v)) = var.data().get_num(row) else {
                    return Ok(None);
                };
                acc += coef * v;
            } else if let Some((lvl_part, var_part)) = svar.split_once('.') {
                let digits: String = lvl_part
                    .chars()
                    .take_while(|c| c.is_ascii_digit() || *c == '-')
                    .collect();
                let Ok(target) = digits.parse::<i64>() else {
                    return Err(SessionError::runtime(
                        111,
                        format!("variable {svar} not found"),
                    ));
                };
                let var = ds.variable(var_part).ok_or_else(|| {
                    SessionError::runtime(111, format!("variable {var_part} not found"))
                })?;
                let Some(StataNum::Finite(v)) = var.data().get_num(row) else {
                    return Ok(None);
                };
                if (v - target as f64).abs() < 1e-9 {
                    acc += coef;
                }
            } else {
                return Err(SessionError::runtime(
                    111,
                    format!("variable {svar} not found"),
                ));
            }
        } else {
            acc += coef;
        }
    }
    Ok(Some(acc))
}

/// Lower Cholesky solve `L y = rhs` for AR(1) reversed-Cholesky residual whitening (`U^{-1} r`).
fn ar1_whiten_upper(r: &[f64], times: &[f64], rho: f64) -> Option<Vec<f64>> {
    let m = r.len();
    if m == 0 {
        return Some(Vec::new());
    }
    // Reverse order so lower Cholesky of reversed `R` gives upper Cholesky `R = U U'` -> `U^{-1} r`
    let mut r_rev = vec![0.0; m];
    let mut t_rev = vec![0.0; m];
    for k in 0..m {
        r_rev[k] = r[m - 1 - k];
        t_rev[k] = times[m - 1 - k];
    }
    let mut l = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..=i {
            let dt = (t_rev[i] - t_rev[j]).abs();
            let mut sum = if i == j || dt == 0.0 {
                1.0
            } else if rho == 0.0 {
                0.0
            } else {
                rho.powi(dt.round() as i32)
            };
            for k in 0..j {
                sum -= l[i * m + k] * l[j * m + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return None;
                }
                l[i * m + j] = sum.sqrt();
            } else {
                l[i * m + j] = sum / l[j * m + j];
            }
        }
    }
    let mut w_rev = vec![0.0; m];
    for i in 0..m {
        let mut s = r_rev[i];
        for j in 0..i {
            s -= l[i * m + j] * w_rev[j];
        }
        w_rev[i] = s / l[i * m + i];
    }
    let mut w = vec![0.0; m];
    for k in 0..m {
        w[k] = w_rev[m - 1 - k];
    }
    Some(w)
}

fn read_dep_num(
    session: &StataSession,
    dep: &str,
    row: usize,
) -> Result<Option<f64>, SessionError> {
    let col = session
        .dataset()
        .variable(dep)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {dep} not found")))?;
    Ok(match col.data().get_num(row) {
        Some(StataNum::Finite(v)) => Some(v),
        _ => None,
    })
}

fn predict_mixed(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    #[derive(Clone, Copy)]
    enum Stat {
        Xb,
        Stdp,
        Fitted,
        Residuals,
        Rstandard,
        Reffects,
        Reses,
    }
    let (main_raw, opts_raw) = split_options(rest);
    let mut stat: Option<Stat> = None;
    let mut reses_opt: Option<String> = None;
    let mut only_level: Option<String> = None;
    let is_level = |word: &str| match est.cmd.as_str() {
        "xtmixed" => abbrev(word, "level", 1),
        _ => abbrev(word, "relevel", 5),
    };
    let mut set_s = |s: Stat| -> Result<(), SessionError> {
        if stat.is_some() {
            return Err(SessionError::runtime(
                198,
                "only one prediction statistic may be specified",
            ));
        }
        stat = Some(s);
        Ok(())
    };
    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if lower == "xb" && arg.is_none() {
            set_s(Stat::Xb)?;
        } else if lower == "stdp" && arg.is_none() {
            set_s(Stat::Stdp)?;
        } else if abbrev(&lower, "fitted", 3) && arg.is_none() {
            set_s(Stat::Fitted)?;
        } else if abbrev(&lower, "residuals", 3) && arg.is_none() {
            set_s(Stat::Residuals)?;
        } else if abbrev(&lower, "rstandard", 4) && arg.is_none() {
            set_s(Stat::Rstandard)?;
        } else if abbrev(&lower, "reffects", 3) && arg.is_none() {
            set_s(Stat::Reffects)?;
        } else if abbrev(&lower, "reses", 4) {
            if let Some(a) = arg.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                reses_opt = Some(a.to_string());
            } else {
                set_s(Stat::Reses)?;
            }
        } else if let (true, None, Some(level)) = (is_level(&lower), &only_level, &arg) {
            only_level = Some(level.trim().to_string());
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }
    if reses_opt.is_some() && !matches!(stat, Some(Stat::Reffects)) {
        return Err(SessionError::runtime(
            198,
            "option reses() requires option reffects",
        ));
    }
    let stat = stat.unwrap_or(Stat::Xb);
    let mut re_entries: Vec<&AbsorbedFeEstimate> = est
        .absorbed_fe
        .iter()
        .filter(|e| e.saved_var.as_deref().is_some_and(|s| s.starts_with("re:")))
        .collect();
    let mut se_entries: Vec<&AbsorbedFeEstimate> = est
        .absorbed_fe
        .iter()
        .filter(|e| {
            e.saved_var
                .as_deref()
                .is_some_and(|s| s.starts_with("reses:"))
        })
        .collect();
    // The last effects know the groups of every level, also of those that `relevel()` leaves out.
    let deepest = re_entries.last().copied();
    let mut level_label = String::new();
    if let Some(level) = only_level.filter(|level| !level.is_empty()) {
        // Black-box Stata 19.5: random effects of this level alone, but fitted values and
        // residuals with those of the levels above it, too.
        let level = match level.as_str() {
            "_all" => level,
            name => match resolve_varlist(session.dataset(), name, false)?.as_slice() {
                [one] => one.clone(),
                _ => return Err(SessionError::syntax(format!("{name} is not a level"))),
            },
        };
        let is_at = |e: &&AbsorbedFeEstimate| {
            let tag = e.saved_var.as_deref().unwrap_or("");
            tag.split(':').nth(3) == Some(level.as_str())
        };
        let Some(last) = re_entries.iter().rposition(is_at) else {
            let text = format!("{level} is not a level of the model");
            return Err(SessionError::syntax(text));
        };
        match stat {
            Stat::Reffects | Stat::Reses => {
                re_entries.retain(is_at);
                se_entries.retain(is_at);
            }
            Stat::Fitted | Stat::Residuals | Stat::Rstandard => re_entries.truncate(last + 1),
            Stat::Xb | Stat::Stdp => {
                let text =
                    "a level is allowed only with random effects, fitted values and residuals";
                return Err(SessionError::syntax(text));
            }
        }
        level_label = format!(", level({level})");
    }

    let (head, mut mask) = predict_head_and_mask(session, main_raw)?;
    let n_obs = session.dataset().n_obs();
    if !matches!(stat, Stat::Xb | Stat::Stdp) {
        drop_unseen_groups(session, est, deepest, &mut mask)?;
    }

    if matches!(stat, Stat::Reffects | Stat::Reses) {
        let list = if matches!(stat, Stat::Reffects) {
            &re_entries
        } else {
            &se_entries
        };
        if list.is_empty() {
            return Err(SessionError::runtime(
                198,
                "no random effects in fitted mixed model",
            ));
        }
        let targets =
            parse_predict_targets(session, &head, list.len(), session.default_numeric_type())?;
        if targets.vars.len() != list.len() {
            return Err(SessionError::runtime(
                if targets.vars.len() > list.len() {
                    103
                } else {
                    102
                },
                format!("expected {} new variable(s)", list.len()),
            ));
        }
        for ((newvar, storage), entry) in targets.vars.iter().zip(list.iter()) {
            let mut vals = Vec::with_capacity(n_obs);
            for (row, &keep) in mask.iter().enumerate().take(n_obs) {
                if !keep {
                    vals.push(None);
                    continue;
                }
                vals.push(eval_re_entry(entry, session, row, false)?);
            }
            let tag = entry.saved_var.as_deref().unwrap_or("");
            let parts: Vec<&str> = tag.split(':').collect();
            let lvl = parts.get(3).copied().unwrap_or("");
            let rname = parts.get(4).copied().unwrap_or("_cons");
            let label = if matches!(stat, Stat::Reffects) {
                format!("BLUP r.e. for {lvl}: {rname}")
            } else {
                format!("BLUP r.e. std. errors for {lvl}: {rname}")
            };
            add_prediction_variable(session, newvar, *storage, &vals, &label)?;
        }
        if let Some(ref se_head) = reses_opt {
            let se_targets = parse_predict_targets(
                session,
                se_head,
                se_entries.len(),
                session.default_numeric_type(),
            )?;
            if se_targets.vars.len() != se_entries.len() {
                return Err(SessionError::runtime(
                    if se_targets.vars.len() > se_entries.len() {
                        103
                    } else {
                        102
                    },
                    format!("expected {} new variable(s) in reses()", se_entries.len()),
                ));
            }
            for ((newvar, storage), entry) in se_targets.vars.iter().zip(se_entries.iter()) {
                let mut vals = Vec::with_capacity(n_obs);
                for (row, &keep) in mask.iter().enumerate().take(n_obs) {
                    // Unlike the statistic `reses`, the option knows the rows of the fit alone.
                    if !keep || !session.in_e_sample(row) {
                        vals.push(None);
                        continue;
                    }
                    vals.push(eval_re_entry(entry, session, row, false)?);
                }
                let tag = entry.saved_var.as_deref().unwrap_or("");
                let parts: Vec<&str> = tag.split(':').collect();
                let lvl = parts.get(3).copied().unwrap_or("");
                let rname = parts.get(4).copied().unwrap_or("_cons");
                let label = format!("BLUP r.e. std. errors for {lvl}: {rname}");
                add_prediction_variable(session, newvar, *storage, &vals, &label)?;
            }
        }
        return Ok(());
    }

    let targets = parse_predict_targets(session, &head, 1, session.default_numeric_type())?;
    let [(newvar, storage)] = targets.vars.as_slice() else {
        return Err(SessionError::runtime(103, "too many variables specified"));
    };
    let k_total = est.stripes.len();
    let sig_e = est
        .stripes
        .iter()
        .position(|(eq, t)| eq == "lnsig_e" && t == "_cons")
        .map_or(1.0, |idx| est.b[idx].exp());

    let mut vals = vec![None; n_obs];
    if matches!(stat, Stat::Rstandard) {
        let is_ar1 = est.macros.get("rstructure").map(String::as_str) == Some("ar");
        let inv_sig_e = 1.0 / sig_e.max(1e-300);
        if is_ar1 {
            let rho = est
                .stripes
                .iter()
                .position(|(eq, t)| eq == "r_atr1" && t == "_cons")
                .map_or(0.0, |idx| est.b[idx].tanh());
            let tvar = est.macros.get("resopt").and_then(|s| {
                let start = s.find("t(")?;
                let after = &s[start + 2..];
                let end = after.find(')')?;
                Some(after[..end].trim().to_string())
            });
            let ivars: Vec<String> = est
                .macros
                .get("ivars")
                .map(|s| s.split_whitespace().map(str::to_string).collect())
                .unwrap_or_default();
            let ds = session.dataset();
            let mut groups: BTreeMap<FeGroupKey, Vec<(usize, f64, f64)>> = BTreeMap::new();
            for row in 0..n_obs {
                if !session.in_e_sample(row) {
                    continue;
                }
                let y = read_dep_num(session, &est.depvar, row)?;
                let xb = eval_equation_xb(&est.design, &est.b, &est.depvar, session, row)?;
                let zu = eval_re_zu(&re_entries, session, row)?;
                let (Some(yv), Some(xbv), Some(zuv)) = (y, xb, zu) else {
                    continue;
                };
                let tval = if let Some(ref tv) = tvar {
                    match ds.variable(tv).and_then(|v| v.data().get_num(row)) {
                        Some(StataNum::Finite(v)) => v,
                        _ => continue,
                    }
                } else {
                    row as f64
                };
                let key = if ivars.is_empty() {
                    FeGroupKey::Tuple(vec![FeKeyAtom::Str("_all".to_string())])
                } else {
                    let mut atoms = Vec::with_capacity(ivars.len());
                    let mut ok = true;
                    for iv in &ivars {
                        if iv == "_all" {
                            atoms.push(FeKeyAtom::Str("_all".to_string()));
                        } else if let Some(atom) = ds
                            .variable(iv)
                            .and_then(|v| v.data().get(row))
                            .and_then(|c| FeKeyAtom::from_stata_value(&c))
                        {
                            atoms.push(atom);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        continue;
                    }
                    FeGroupKey::Tuple(atoms)
                };
                groups
                    .entry(key)
                    .or_default()
                    .push((row, tval, yv - (xbv + zuv)));
            }
            for (_key, mut rows_g) in groups {
                rows_g.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                let r_vec: Vec<f64> = rows_g.iter().map(|t| t.2).collect();
                let t_vec: Vec<f64> = rows_g.iter().map(|t| t.1).collect();
                if let Some(w_vec) = ar1_whiten_upper(&r_vec, &t_vec, rho) {
                    for ((row, _, _), wv) in rows_g.iter().zip(w_vec.iter()) {
                        if mask[*row] {
                            vals[*row] = Some(*wv * inv_sig_e);
                        }
                    }
                }
            }
        } else {
            for (row, &keep) in mask.iter().enumerate().take(n_obs) {
                if !keep || !session.in_e_sample(row) {
                    continue;
                }
                let y = read_dep_num(session, &est.depvar, row)?;
                let xb = eval_equation_xb(&est.design, &est.b, &est.depvar, session, row)?;
                let zu = eval_re_zu(&re_entries, session, row)?;
                vals[row] = y
                    .zip(xb)
                    .zip(zu)
                    .map(|((yv, xbv), zuv)| (yv - (xbv + zuv)) * inv_sig_e);
            }
        }
    } else {
        for (row, &keep) in mask.iter().enumerate().take(n_obs) {
            if !keep {
                continue;
            }
            vals[row] = match stat {
                Stat::Xb => eval_equation_xb(&est.design, &est.b, &est.depvar, session, row)?,
                Stat::Stdp => {
                    eval_equation_stdp(&est.design, &est.v, k_total, &est.depvar, session, row)?
                }
                Stat::Fitted => {
                    let xb = eval_equation_xb(&est.design, &est.b, &est.depvar, session, row)?;
                    let zu = eval_re_zu(&re_entries, session, row)?;
                    xb.zip(zu).map(|(a, b)| a + b)
                }
                Stat::Residuals => {
                    let y = read_dep_num(session, &est.depvar, row)?;
                    let xb = eval_equation_xb(&est.design, &est.b, &est.depvar, session, row)?;
                    let zu = eval_re_zu(&re_entries, session, row)?;
                    y.zip(xb).zip(zu).map(|((yv, xbv), zuv)| yv - (xbv + zuv))
                }
                Stat::Rstandard | Stat::Reffects | Stat::Reses => unreachable!(),
            };
        }
    }
    let label = match stat {
        Stat::Xb => "Linear prediction, fixed portion",
        Stat::Stdp => "S.E. of the linear prediction, fixed portion",
        Stat::Fitted => "Fitted values: xb + Zu",
        Stat::Residuals => "Residuals",
        Stat::Rstandard => "Standardized residuals",
        Stat::Reffects | Stat::Reses => unreachable!(),
    };
    let label = format!("{label}{level_label}");
    add_prediction_variable(session, newvar, *storage, &vals, &label)?;
    if label.is_empty() {
        session.dataset_mut().set_variable_label(newvar, None)?;
    }
    Ok(())
}

fn predict_meglm(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Stat {
        Mu,
        Eta,
        Xb,
        Stdp,
        Reffects,
        Reses,
    }
    let (main_raw, opts_raw) = split_options(rest);
    let mut stat: Option<Stat> = None;
    let mut reses_opt: Option<String> = None;
    let mut nooffset = false;
    let mut fixedonly = false;
    let mut eb_modes_override: Option<bool> = None;
    let mut outcome_arg: Option<String> = None;
    let set_s = |stat: &mut Option<Stat>, s: Stat| -> Result<(), SessionError> {
        if stat.is_some() {
            return Err(SessionError::runtime(
                198,
                "only one prediction statistic may be specified",
            ));
        }
        *stat = Some(s);
        Ok(())
    };
    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if (lower == "mu" || lower == "pr" || lower == "mean") && arg.is_none() {
            set_s(&mut stat, Stat::Mu)?;
        } else if lower == "eta" && arg.is_none() {
            set_s(&mut stat, Stat::Eta)?;
        } else if lower == "xb" && arg.is_none() {
            set_s(&mut stat, Stat::Xb)?;
        } else if lower == "stdp" && arg.is_none() {
            set_s(&mut stat, Stat::Stdp)?;
        } else if abbrev(&lower, "reffects", 3) && arg.is_none() {
            if stat != Some(Stat::Reffects) {
                set_s(&mut stat, Stat::Reffects)?;
            }
        } else if abbrev(&lower, "ebmeans", 3) && arg.is_none() {
            if eb_modes_override == Some(true) {
                return Err(SessionError::runtime(
                    198,
                    "options ebmeans and ebmodes may not be combined",
                ));
            }
            eb_modes_override = Some(false);
            if stat.is_none() {
                stat = Some(Stat::Reffects);
            }
        } else if abbrev(&lower, "ebmodes", 3) && arg.is_none() {
            if eb_modes_override == Some(false) {
                return Err(SessionError::runtime(
                    198,
                    "options ebmeans and ebmodes may not be combined",
                ));
            }
            eb_modes_override = Some(true);
            if stat.is_none() {
                stat = Some(Stat::Reffects);
            }
        } else if abbrev(&lower, "reses", 4) || abbrev(&lower, "ebses", 4) {
            if let Some(a) = arg.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                reses_opt = Some(a.to_string());
            } else {
                set_s(&mut stat, Stat::Reses)?;
            }
        } else if lower == "nooffset" && arg.is_none() {
            nooffset = true;
        } else if lower == "fixedonly" && arg.is_none() {
            fixedonly = true;
        } else if abbrev(&lower, "outcome", 1) {
            outcome_arg = arg;
        } else if lower == "conditional" && arg.is_none() {
            fixedonly = false;
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }
    if reses_opt.is_some() && !matches!(stat, Some(Stat::Reffects)) {
        return Err(SessionError::runtime(
            198,
            "option reses() requires option reffects",
        ));
    }
    let stat = stat.unwrap_or(Stat::Mu);
    let is_xtmelogit = est.cmd == "xtmelogit";
    let use_modes = eb_modes_override.unwrap_or(is_xtmelogit);
    let fixed_eq = if is_xtmelogit {
        "eq1"
    } else {
        est.depvar.as_str()
    };
    let cmd2 = est
        .macros
        .get("cmd2")
        .map(String::as_str)
        .unwrap_or("melogit");
    let eb_entries: Vec<&AbsorbedFeEstimate> = est
        .absorbed_fe
        .iter()
        .filter(|e| e.saved_var.as_deref().is_some_and(|s| s.starts_with("eb:")))
        .collect();
    let ebse_entries: Vec<&AbsorbedFeEstimate> = est
        .absorbed_fe
        .iter()
        .filter(|e| {
            e.saved_var
                .as_deref()
                .is_some_and(|s| s.starts_with("ebse:"))
        })
        .collect();

    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let n_obs = session.dataset().n_obs();

    // Compute empirical Bayes random effects on the exact prediction sample `mask` whenever needed
    // (posterior modes for `xtmelogit`/`ebmodes`, posterior means via `mvaghermite` otherwise).
    let needs_eb = !eb_entries.is_empty()
        && (matches!(stat, Stat::Reffects | Stat::Reses)
            || (!fixedonly && matches!(stat, Stat::Mu | Stat::Eta)));
    let (eb_cols, ebse_cols) = if needs_eb {
        crate::estimation::mixed_effects::compute_meglm_eb_on_mask(session, est, &mask, use_modes)?
    } else {
        (Vec::new(), Vec::new())
    };

    if matches!(stat, Stat::Reffects | Stat::Reses) {
        let list = if matches!(stat, Stat::Reffects) {
            &eb_entries
        } else {
            &ebse_entries
        };
        if list.is_empty() {
            return Err(SessionError::runtime(
                198,
                "no random effects in fitted model",
            ));
        }
        let targets =
            parse_predict_targets(session, &head, list.len(), session.default_numeric_type())?;
        if targets.vars.len() != list.len() {
            return Err(SessionError::runtime(
                102,
                format!("expected {} new variable(s)", list.len()),
            ));
        }
        let eb_kind_word = if use_modes { "modes" } else { "means" };
        if let Some(ref se_head) = reses_opt {
            let se_targets = parse_predict_targets(
                session,
                se_head,
                ebse_entries.len(),
                session.default_numeric_type(),
            )?;
            if se_targets.vars.len() != ebse_entries.len() {
                return Err(SessionError::runtime(
                    102,
                    format!("expected {} new variable(s) in reses()", ebse_entries.len()),
                ));
            }
            for (idx, ((newvar, storage), entry)) in
                se_targets.vars.iter().zip(ebse_entries.iter()).enumerate()
            {
                let vals = ebse_cols
                    .get(idx)
                    .cloned()
                    .unwrap_or_else(|| vec![None; n_obs]);
                let tag = entry.saved_var.as_deref().unwrap_or("");
                let parts: Vec<&str> = tag.split(':').collect();
                let lvl = parts.get(3).copied().unwrap_or("");
                let rname = parts.get(4).copied().unwrap_or("_cons");
                let nested_lvl = if entry.group_vars.is_empty() {
                    lvl.to_string()
                } else {
                    entry.group_vars.join(">")
                };
                let gvars_val = if entry.group_vars.is_empty() {
                    lvl.to_string()
                } else {
                    entry.group_vars.join(" ")
                };
                let label = if is_xtmelogit {
                    format!("r.e. std. errors for {lvl}: {rname}")
                } else {
                    format!("S.E. of empirical Bayes {eb_kind_word} for {rname}[{nested_lvl}]")
                };
                add_prediction_variable(session, newvar, *storage, &vals, &label)?;
                if !is_xtmelogit && !gvars_val.is_empty() {
                    session
                        .dataset_mut()
                        .set_characteristic(newvar, "gvars", gvars_val);
                }
            }
        }
        let src_cols = if matches!(stat, Stat::Reffects) {
            &eb_cols
        } else {
            &ebse_cols
        };
        for (idx, ((newvar, storage), entry)) in targets.vars.iter().zip(list.iter()).enumerate() {
            let vals = src_cols
                .get(idx)
                .cloned()
                .unwrap_or_else(|| vec![None; n_obs]);
            let tag = entry.saved_var.as_deref().unwrap_or("");
            let parts: Vec<&str> = tag.split(':').collect();
            let lvl = parts.get(3).copied().unwrap_or("");
            let rname = parts.get(4).copied().unwrap_or("_cons");
            let nested_lvl = if entry.group_vars.is_empty() {
                lvl.to_string()
            } else {
                entry.group_vars.join(">")
            };
            let gvars_val = if entry.group_vars.is_empty() {
                lvl.to_string()
            } else {
                entry.group_vars.join(" ")
            };
            let label = if is_xtmelogit {
                if matches!(stat, Stat::Reffects) {
                    format!("random effects for {lvl}: {rname}")
                } else {
                    format!("r.e. std. errors for {lvl}: {rname}")
                }
            } else if matches!(stat, Stat::Reffects) {
                format!("empirical Bayes {eb_kind_word} for {rname}[{nested_lvl}]")
            } else {
                format!("S.E. of empirical Bayes {eb_kind_word} for {rname}[{nested_lvl}]")
            };
            add_prediction_variable(session, newvar, *storage, &vals, &label)?;
            if !is_xtmelogit && !gvars_val.is_empty() {
                session
                    .dataset_mut()
                    .set_characteristic(newvar, "gvars", gvars_val);
            }
        }
        return Ok(());
    }

    // Handle ordered models (`meologit` / `meoprobit`) multi-outcome `pr`
    if matches!(stat, Stat::Mu) && matches!(cmd2, "meologit" | "meoprobit") {
        let mut cuts = Vec::new();
        for (idx, (eq, term)) in est.stripes.iter().enumerate() {
            if eq == "/" && term.starts_with("cut") {
                cuts.push(est.b[idx]);
            }
        }
        let n_cats = cuts.len() + 1;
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
            .unwrap_or_else(|| (1..=n_cats).map(|k| k as f64).collect());

        let selected_cats: Vec<usize> = if let Some(ref oa) = outcome_arg {
            let s = oa.trim();
            let idx = if let Some(hash) = s.strip_prefix('#') {
                hash.parse::<usize>()
                    .ok()
                    .and_then(|k| k.checked_sub(1))
                    .filter(|&k| k < n_cats)
            } else if let Ok(v) = s.parse::<f64>() {
                cat_vals.iter().position(|&c| (c - v).abs() < 1e-12)
            } else {
                None
            };
            let Some(k) = idx else {
                return Err(SessionError::runtime(
                    198,
                    format!("outcome({s}) not found"),
                ));
            };
            vec![k]
        } else {
            (0..n_cats).collect()
        };

        let targets = parse_predict_targets(
            session,
            &head,
            selected_cats.len(),
            session.default_numeric_type(),
        )?;
        let use_cats: Vec<usize> = if targets.vars.len() == 1 && outcome_arg.is_none() {
            vec![0]
        } else if targets.vars.len() == selected_cats.len() {
            selected_cats
        } else {
            return Err(SessionError::runtime(
                102,
                format!("expected {} new variable(s)", selected_cats.len()),
            ));
        };
        let cdf = |z: f64| -> f64 {
            if cmd2 == "meologit" {
                1.0 / (1.0 + (-z.clamp(-40.0, 40.0)).exp())
            } else {
                norm_cdf(z)
            }
        };
        for ((newvar, storage), &cat_idx) in targets.vars.iter().zip(use_cats.iter()) {
            let rows = EquationRows::new(est, session.dataset());
            let mut vals = Vec::with_capacity(n_obs);
            for (row, &keep) in mask.iter().enumerate().take(n_obs) {
                if !keep {
                    vals.push(None);
                    continue;
                }
                let xb = rows.xb(&est.depvar, row)?;
                let off = rows.offset("offset", row, nooffset)?;
                let zu = if fixedonly || eb_entries.is_empty() {
                    Some(0.0)
                } else {
                    eval_re_zu_from_eb_cols(&eb_entries, &eb_cols, session, row)?
                };
                let p = xb.zip(off).zip(zu).map(|((xbv, offv), zuv)| {
                    let eta = xbv + offv + zuv;
                    let hi = if cat_idx < cuts.len() {
                        cdf(cuts[cat_idx] - eta)
                    } else {
                        1.0
                    };
                    let lo = if cat_idx > 0 {
                        cdf(cuts[cat_idx - 1] - eta)
                    } else {
                        0.0
                    };
                    (hi - lo).clamp(0.0, 1.0)
                });
                vals.push(p);
            }
            let cval = cat_vals
                .get(cat_idx)
                .copied()
                .unwrap_or((cat_idx + 1) as f64);
            let cstr = if cval.fract() == 0.0 {
                format!("{}", cval as i64)
            } else {
                format!("{cval}")
            };
            let label = format!("Predicted mean ({cstr}.{})", est.depvar);
            drop(rows);
            add_prediction_variable(session, newvar, *storage, &vals, &label)?;
        }
        return Ok(());
    }

    let targets = parse_predict_targets(session, &head, 1, session.default_numeric_type())?;
    let [(newvar, storage)] = targets.vars.as_slice() else {
        return Err(SessionError::runtime(103, "too many variables specified"));
    };
    let rows = EquationRows::new(est, session.dataset());
    let mut vals = Vec::with_capacity(n_obs);
    for (row, &keep) in mask.iter().enumerate().take(n_obs) {
        if !keep {
            vals.push(None);
            continue;
        }
        let v = match stat {
            Stat::Xb => {
                let xb = rows.xb(fixed_eq, row)?;
                let off = rows.offset("offset", row, nooffset)?;
                xb.zip(off).map(|(a, b)| a + b)
            }
            Stat::Stdp => rows.stdp(fixed_eq, row)?,
            Stat::Eta | Stat::Mu => {
                let xb = rows.xb(fixed_eq, row)?;
                let off = rows.offset("offset", row, nooffset)?;
                let zu = if fixedonly || eb_entries.is_empty() {
                    Some(0.0)
                } else {
                    eval_re_zu_from_eb_cols(&eb_entries, &eb_cols, session, row)?
                };
                xb.zip(off).zip(zu).map(|((xbv, offv), zuv)| {
                    let eta = xbv + offv + zuv;
                    if matches!(stat, Stat::Eta) {
                        eta
                    } else {
                        match cmd2 {
                            "melogit" => 1.0 / (1.0 + (-eta.clamp(-40.0, 40.0)).exp()),
                            "mepoisson" | "menbreg" => eta.clamp(-30.0, 30.0).exp(),
                            _ => eta,
                        }
                    }
                })
            }
            Stat::Reffects | Stat::Reses => unreachable!(),
        };
        vals.push(v);
    }
    let label = match stat {
        Stat::Mu => "Predicted mean",
        Stat::Eta => "Linear prediction",
        Stat::Xb => {
            if is_xtmelogit {
                "Linear prediction, fixed portion"
            } else if est.macros.get("ivars").is_none_or(String::is_empty) {
                "Linear prediction"
            } else {
                "Linear prediction, fixed portion only"
            }
        }
        Stat::Stdp => {
            if is_xtmelogit {
                "S.E. of the linear prediction, fixed portion"
            } else if est.macros.get("ivars").is_none_or(String::is_empty) {
                "S.E. of the linear prediction"
            } else {
                "S.E. of the linear prediction, fixed portion only"
            }
        }
        Stat::Reffects | Stat::Reses => unreachable!(),
    };
    drop(rows);
    add_prediction_variable(session, newvar, *storage, &vals, label)?;
    if label.is_empty() {
        session.dataset_mut().set_variable_label(newvar, None)?;
    }
    Ok(())
}

fn predict_xtpcse(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut is_stdp = false;
    let mut seen = false;
    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if lower == "xb" && arg.is_none() {
            if seen {
                return Err(SessionError::runtime(
                    198,
                    "multiple statistics not allowed",
                ));
            }
            seen = true;
            is_stdp = false;
        } else if lower == "stdp" && arg.is_none() {
            if seen {
                return Err(SessionError::runtime(
                    198,
                    "multiple statistics not allowed",
                ));
            }
            seen = true;
            is_stdp = true;
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }
    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let targets = parse_predict_targets(session, &head, 1, session.default_numeric_type())?;
    let [(newvar, storage)] = targets.vars.as_slice() else {
        return Err(SessionError::runtime(103, "too many variables specified"));
    };
    let n_obs = session.dataset().n_obs();
    let rows = EquationRows::new(est, session.dataset());
    let mut vals = Vec::with_capacity(n_obs);
    for (row, &keep) in mask.iter().enumerate().take(n_obs) {
        if !keep {
            vals.push(None);
            continue;
        }
        let v = if is_stdp {
            rows.stdp("", row)?
        } else {
            rows.xb("", row)?
        };
        vals.push(v);
    }
    let label = if is_stdp {
        format!("S.E. of prediction of {}", est.depvar)
    } else {
        "Fitted values".to_string()
    };
    drop(rows);
    add_prediction_variable(session, newvar, *storage, &vals, &label)?;
    Ok(())
}

fn predict_xtgee(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    #[derive(Clone, Copy)]
    enum Stat {
        Mu,
        Rate,
        Xb,
        Stdp,
    }
    let (main_raw, opts_raw) = split_options(rest);
    let mut stat: Option<Stat> = None;
    let mut nooffset = false;
    let mut set_s = |s: Stat| -> Result<(), SessionError> {
        if stat.is_some() {
            return Err(SessionError::runtime(
                198,
                "only one prediction statistic may be specified",
            ));
        }
        stat = Some(s);
        Ok(())
    };
    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if (lower == "mu" || lower == "pr") && arg.is_none() {
            set_s(Stat::Mu)?;
        } else if lower == "rate" && arg.is_none() {
            set_s(Stat::Rate)?;
        } else if lower == "xb" && arg.is_none() {
            set_s(Stat::Xb)?;
        } else if lower == "stdp" && arg.is_none() {
            set_s(Stat::Stdp)?;
        } else if lower == "nooffset" && arg.is_none() {
            nooffset = true;
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }
    let stat = stat.unwrap_or(Stat::Mu);
    if matches!(stat, Stat::Rate) {
        nooffset = true;
    }
    let link = est
        .macros
        .get("link")
        .map(String::as_str)
        .unwrap_or("identity");
    let nb_k: f64 = est
        .macros
        .get("family")
        .and_then(|f| f.strip_prefix("negative binomial(k="))
        .and_then(|s| s.strip_suffix(')'))
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(1.0);
    let bin_denom_str = est.macros.get("denom").map(String::as_str);
    let bin_m: f64 = bin_denom_str
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(1.0);
    let power_a: Option<f64> = est
        .macros
        .get("power")
        .and_then(|s| s.parse::<f64>().ok())
        .or_else(|| {
            est.scalars.get("power").and_then(|s| match s {
                StataScalar::Float(v) => Some(*v),
                _ => None,
            })
        })
        .or_else(|| {
            link.strip_prefix("power(")
                .and_then(|s| s.strip_suffix(')'))
                .and_then(|s| s.parse::<f64>().ok())
        });
    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let targets = parse_predict_targets(session, &head, 1, session.default_numeric_type())?;
    let [(newvar, storage)] = targets.vars.as_slice() else {
        return Err(SessionError::runtime(103, "too many variables specified"));
    };
    let n_obs = session.dataset().n_obs();
    let rows = EquationRows::new(est, session.dataset());
    let mut vals = Vec::with_capacity(n_obs);
    for (row, &keep) in mask.iter().enumerate().take(n_obs) {
        if !keep {
            vals.push(None);
            continue;
        }
        let v = match stat {
            Stat::Stdp => rows.stdp("", row)?,
            Stat::Xb => {
                let xb = rows.xb("", row)?;
                let off = rows.offset("offset", row, nooffset)?;
                xb.zip(off).map(|(a, b)| a + b)
            }
            Stat::Mu | Stat::Rate => {
                let xb = rows.xb("", row)?;
                let off = rows.offset("offset", row, nooffset)?;
                xb.zip(off).map(|(a, b)| {
                    let eta = a + b;
                    match link {
                        "logit" => bin_m / (1.0 + (-eta.clamp(-40.0, 40.0)).exp()),
                        "probit" => bin_m * norm_cdf(eta),
                        "complementary log-log" => {
                            bin_m * (-(-(eta.clamp(-20.0, 3.5).exp())).exp_m1())
                        }
                        "log" => eta.clamp(-30.0, 30.0).exp(),
                        "negative binomial" => {
                            // `e(family)` stores `k = 1 / alpha`, while Stata `xtgee_p` evaluates
                            // `(1 / k) * exp(eta) / (1 - exp(eta))`.
                            let e = eta.clamp(-30.0, -1e-7).exp();
                            (1.0 / nb_k.max(1e-12)) * e / (1.0 - e).max(1e-12)
                        }
                        "reciprocal" => 1.0 / eta,
                        _ if link.starts_with("power") => {
                            let a = power_a.unwrap_or(1.0);
                            if a.abs() < 1e-12 {
                                eta.clamp(-30.0, 30.0).exp()
                            } else {
                                let inv_a = 1.0 / a;
                                let is_odd_int = |v: f64| {
                                    (v - v.round()).abs() < 1e-9
                                        && (v.round() as i64).abs() % 2 == 1
                                };
                                if eta < 0.0 && (is_odd_int(inv_a) || is_odd_int(a)) {
                                    -(-eta).powf(inv_a)
                                } else {
                                    eta.max(0.0).powf(inv_a)
                                }
                            }
                        }
                        _ => eta,
                    }
                })
            }
        };
        vals.push(v);
    }
    let label = match stat {
        Stat::Mu => match link {
            "identity" => "Linear prediction".to_string(),
            "logit" | "probit" | "complementary log-log" => {
                if let Some(m_s) = bin_denom_str {
                    format!("Pr({} | denominator={m_s})", est.depvar)
                } else {
                    format!("Pr({} != 0)", est.depvar)
                }
            }
            "log" => "Exponentiated linear prediction".to_string(),
            "negative binomial" => "Negative binomial prediction".to_string(),
            _ if link.starts_with("power") => {
                let a = power_a.unwrap_or(1.0);
                format!("Power (1/{a}) of linear prediction")
            }
            _ => "Predicted mean".to_string(),
        },
        Stat::Rate => match link {
            "log" => "Exponentiated linear prediction not considering offset".to_string(),
            _ => "Predicted rate".to_string(),
        },
        Stat::Xb => "Linear prediction".to_string(),
        Stat::Stdp => "S.E. of the prediction".to_string(),
    };
    drop(rows);
    add_prediction_variable(session, newvar, *storage, &vals, &label)?;
    Ok(())
}

fn predict_xt_binary(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    #[derive(Clone, Copy)]
    enum Stat {
        Xb,
        Pu0,
        Pr,
        Stdp,
    }
    let (main_raw, opts_raw) = split_options(rest);
    let mut stat: Option<Stat> = None;
    let mut nooffset = false;
    let mut set_s = |s: Stat| -> Result<(), SessionError> {
        if stat.is_some() {
            return Err(SessionError::runtime(
                198,
                "only one prediction statistic may be specified",
            ));
        }
        stat = Some(s);
        Ok(())
    };
    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if lower == "xb" && arg.is_none() {
            set_s(Stat::Xb)?;
        } else if lower == "pu0" && arg.is_none() {
            set_s(Stat::Pu0)?;
        } else if lower == "pr" && arg.is_none() {
            set_s(Stat::Pr)?;
        } else if lower == "stdp" && arg.is_none() {
            set_s(Stat::Stdp)?;
        } else if lower == "nooffset" && arg.is_none() {
            nooffset = true;
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }
    let stat = stat.unwrap_or(Stat::Xb);
    let is_logit = est.cmd == "xtlogit";
    let sigma_u = scalar_val(est, "sigma_u").unwrap_or(0.0);
    let (gh_z, gh_w) = if is_logit && matches!(stat, Stat::Pr) {
        gauss_hermite_normal(24)
    } else {
        (Vec::new(), Vec::new())
    };
    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let targets = parse_predict_targets(session, &head, 1, session.default_numeric_type())?;
    let [(newvar, storage)] = targets.vars.as_slice() else {
        return Err(SessionError::runtime(103, "too many variables specified"));
    };
    let n_obs = session.dataset().n_obs();
    let rows = EquationRows::new(est, session.dataset());
    let mut vals = Vec::with_capacity(n_obs);
    for (row, &keep) in mask.iter().enumerate().take(n_obs) {
        if !keep {
            vals.push(None);
            continue;
        }
        let v = match stat {
            Stat::Stdp => rows.stdp(&est.depvar, row)?,
            Stat::Xb | Stat::Pu0 | Stat::Pr => {
                let xb = rows.xb(&est.depvar, row)?;
                let off = rows.offset("offset", row, nooffset)?;
                xb.zip(off).map(|(a, b)| {
                    let eta = a + b;
                    match stat {
                        Stat::Xb => eta,
                        Stat::Pu0 => {
                            if is_logit {
                                1.0 / (1.0 + (-eta.clamp(-40.0, 40.0)).exp())
                            } else {
                                norm_cdf(eta)
                            }
                        }
                        Stat::Pr => {
                            if is_logit {
                                gh_z.iter()
                                    .zip(&gh_w)
                                    .map(|(&z, &w)| {
                                        let e = (eta + sigma_u * z).clamp(-40.0, 40.0);
                                        w / (1.0 + (-e).exp())
                                    })
                                    .sum()
                            } else {
                                norm_cdf(eta / (1.0 + sigma_u * sigma_u).sqrt())
                            }
                        }
                        Stat::Stdp => unreachable!(),
                    }
                })
            }
        };
        vals.push(v);
    }
    let label = match stat {
        Stat::Xb => "Linear prediction".to_string(),
        Stat::Pu0 => format!("Pr({}=1 | u_i=0)", est.depvar),
        Stat::Pr => format!("Pr({}=1)", est.depvar),
        Stat::Stdp => format!("S.E. of prediction of {}", est.depvar),
    };
    drop(rows);
    add_prediction_variable(session, newvar, *storage, &vals, &label)?;
    Ok(())
}

/// `predict` after `xtologit`.
///
/// Black-box: `pr` averages the probability over the panel effect with the nodes of the fit, `pu0` is
/// for a panel without an effect; one variable is the first category. `xb`, `stdp` ignore `if`, `in`.
fn predict_xtologit(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    let (main, options) = split_options(rest);
    let (mut stat, mut outcome, mut nooffset) = (None, None, false);
    for OptionToken { name, arg, .. } in split_option_tokens(options) {
        let refused = || SessionError::runtime(198, format!("option {name} not allowed"));
        match (name.as_str(), arg) {
            ("xb" | "stdp" | "pr" | "pu0", None) if stat.is_none() => stat = Some(name.clone()),
            (word, Some(raw)) if abbrev(word, "outcome", 1) => outcome = Some(raw),
            (word, None) if abbrev(word, "nooffset", 5) => nooffset = true,
            _ => return Err(refused()),
        }
    }
    let stat = stat.unwrap_or_else(|| "xb".to_string());
    let of_category = matches!(stat.as_str(), "pr" | "pu0");
    // Black-box: it changes no other statistic, and Stata's probabilities are wrong then.
    if nooffset && of_category && est.macros.contains_key("offset") {
        let text = format!("predict, {stat} nooffset after xtologit");
        return Err(SessionError::not_implemented(text));
    }
    let cells = est.extra_matrices.get("cat").into_iter();
    let finite = |cell: &MatrixCell| match cell {
        MatrixCell::Finite(v) => Some(*v),
        MatrixCell::Missing(_) => None,
    };
    let cats: Vec<f64> = cells.flat_map(|m| &m.values).filter_map(finite).collect();
    let chosen = match outcome.as_deref().map(str::trim) {
        None => None,
        Some(raw) => {
            let place = match raw.strip_prefix('#') {
                Some(k) => k.parse::<usize>().ok().and_then(|k| k.checked_sub(1)),
                None => typed_number(raw).and_then(|v| cats.iter().position(|cat| *cat == v)),
            };
            let place = place.filter(|k| of_category && *k < cats.len());
            let invalid = || SessionError::runtime(198, format!("outcome({raw}) invalid"));
            Some(place.ok_or_else(invalid)?)
        }
    };
    let (head, mask) = predict_head_and_mask(session, main)?;
    let many = of_category && chosen.is_none();
    let targets = parse_predict_targets(
        session,
        &head,
        if many { cats.len() } else { 1 },
        session.default_numeric_type(),
    )?;
    let vars = targets.vars;
    if vars.len() > 1 && !(many && vars.len() >= cats.len()) {
        let (rc, text) = match many {
            true => (102, "too few variables specified"),
            false => (103, "too many variables specified"),
        };
        return Err(SessionError::runtime(rc, text));
    }
    if vars.len() > cats.len() {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    let k_total = est.stripes.len();
    let rows = EquationRows::new(est, session.dataset());
    let cuts = &est.b[k_total - cats.len()..k_total - 1];
    let (nodes, weights) = match stat.as_str() {
        "pr" => gauss_hermite_normal(scalar_val(est, "n_quad").map_or(12, |n| n as usize)),
        _ => (vec![0.0], vec![1.0]),
    };
    let sigma_u = scalar_val(est, "sigma_u").unwrap_or(0.0);
    let below = |k: usize, eta: f64| match k.checked_sub(1).map(|k| cuts.get(k)) {
        None => 0.0,
        Some(cut) => cut.map_or(1.0, |cut| 1.0 / (1.0 + (eta - cut).exp())),
    };
    let mut values = vec![Vec::with_capacity(mask.len()); vars.len()];
    for (row, &keep) in mask.iter().enumerate() {
        let index = match stat.as_str() {
            _ if !keep && of_category => None,
            "stdp" => rows.stdp(&est.depvar, row)?,
            _ => {
                let xb = rows.xb(&est.depvar, row)?;
                let offset = rows.offset("offset", row, false)?;
                xb.zip(offset).map(|(xb, offset)| xb + offset)
            }
        };
        for (k, values) in values.iter_mut().enumerate() {
            let k = chosen.unwrap_or(k);
            let share = |eta: f64| {
                let nodes = nodes.iter().zip(&weights);
                let each = nodes.map(|(z, w)| {
                    let eta = eta + sigma_u * z;
                    w * (below(k + 1, eta) - below(k, eta))
                });
                each.sum::<f64>()
            };
            values.push(if of_category { index.map(share) } else { index });
        }
    }
    drop(rows);
    let y = &est.depvar;
    for (k, ((newvar, storage), values)) in vars.iter().zip(&values).enumerate() {
        let cat = fmt_value(cats[chosen.unwrap_or(k)]);
        let label = match stat.as_str() {
            "pr" => format!("Pr({cat}.{y})"),
            "pu0" => format!("Pr({cat}.{y} | u_i=0)"),
            "stdp" => format!("S.E. of the linear prediction of {y}"),
            _ => "Linear prediction".to_string(),
        };
        add_prediction_variable(session, newvar, *storage, values, &label)?;
    }
    Ok(())
}

fn predict_xt_count(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    #[derive(Clone, Copy)]
    enum Stat {
        Xb,
        N,
        Nu0,
        Iru0,
        Stdp,
    }
    let (main_raw, opts_raw) = split_options(rest);
    let mut stat: Option<Stat> = None;
    let mut nooffset = false;
    let mut set_s = |s: Stat| -> Result<(), SessionError> {
        if stat.is_some() {
            return Err(SessionError::runtime(
                198,
                "only one prediction statistic may be specified",
            ));
        }
        stat = Some(s);
        Ok(())
    };
    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if lower == "xb" && arg.is_none() {
            set_s(Stat::Xb)?;
        } else if lower == "n" && arg.is_none() {
            set_s(Stat::N)?;
        } else if lower == "nu0" && arg.is_none() {
            set_s(Stat::Nu0)?;
        } else if lower == "iru0" && arg.is_none() {
            set_s(Stat::Iru0)?;
        } else if lower == "stdp" && arg.is_none() {
            set_s(Stat::Stdp)?;
        } else if lower == "nooffset" && arg.is_none() {
            nooffset = true;
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }
    let stat = stat.unwrap_or(Stat::Xb);
    if matches!(stat, Stat::Iru0) {
        nooffset = true;
    }
    let is_pois_re_normal = est.cmd == "xtpoisson"
        && est.macros.get("model").map(String::as_str) == Some("re")
        && est.macros.get("distrib").map(String::as_str) == Some("Gaussian");
    if matches!(stat, Stat::N) && !is_pois_re_normal {
        return Err(SessionError::runtime(198, "option n not allowed"));
    }
    let normal_marg_mult = if is_pois_re_normal {
        let sig_u = scalar_val(est, "sigma_u").unwrap_or(0.0);
        (0.5 * sig_u * sig_u).exp()
    } else {
        1.0
    };
    // For `xtnbreg, re`, population-averaged multiplier is `s / (r - 1)` when `r > 1`!
    let nb_re_mult =
        if est.cmd == "xtnbreg" && est.macros.get("model").map(String::as_str) == Some("re") {
            let r = scalar_val(est, "r").unwrap_or(0.0);
            let s = scalar_val(est, "s").unwrap_or(0.0);
            if r > 1.0 { Some(s / (r - 1.0)) } else { None }
        } else {
            Some(1.0)
        };

    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let targets = parse_predict_targets(session, &head, 1, session.default_numeric_type())?;
    let [(newvar, storage)] = targets.vars.as_slice() else {
        return Err(SessionError::runtime(103, "too many variables specified"));
    };
    let n_obs = session.dataset().n_obs();
    let rows = EquationRows::new(est, session.dataset());
    let mut vals = Vec::with_capacity(n_obs);
    for (row, &keep) in mask.iter().enumerate().take(n_obs) {
        if !keep {
            vals.push(None);
            continue;
        }
        let v = match stat {
            Stat::Stdp => rows.stdp(&est.depvar, row)?,
            Stat::Xb => {
                let xb = rows.xb(&est.depvar, row)?;
                let off = rows.offset("offset", row, nooffset)?;
                xb.zip(off).map(|(a, b)| a + b)
            }
            Stat::Nu0 | Stat::Iru0 => {
                let xb = rows.xb(&est.depvar, row)?;
                let off = rows.offset("offset", row, nooffset)?;
                xb.zip(off)
                    .and_then(|(a, b)| nb_re_mult.map(|m| (a + b).clamp(-30.0, 30.0).exp() * m))
            }
            Stat::N => {
                let xb = rows.xb(&est.depvar, row)?;
                let off = rows.offset("offset", row, nooffset)?;
                xb.zip(off).and_then(|(a, b)| {
                    nb_re_mult.map(|m| (a + b).clamp(-30.0, 30.0).exp() * m * normal_marg_mult)
                })
            }
        };
        vals.push(v);
    }
    let label = match stat {
        Stat::Xb => "Linear prediction".to_string(),
        Stat::N => format!("Marginal predicted mean ({})", est.depvar),
        Stat::Nu0 => "Predicted number of events (assuming u_i=0)".to_string(),
        Stat::Iru0 => "Predicted incidence rate (assuming u_i=0)".to_string(),
        Stat::Stdp => "S.E. of the prediction".to_string(),
    };
    drop(rows);
    add_prediction_variable(session, newvar, *storage, &vals, &label)?;
    if label.is_empty() {
        session.dataset_mut().set_variable_label(newvar, None)?;
    }
    Ok(())
}

fn predict_xtabond(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    #[derive(Clone, Copy)]
    enum Stat {
        Xb,
        E,
        Diff,
        Stdp,
    }
    let (main_raw, opts_raw) = split_options(rest);
    let mut stat: Option<Stat> = None;
    let mut set_s = |s: Stat| -> Result<(), SessionError> {
        if stat.is_some() {
            return Err(SessionError::runtime(
                198,
                "only one prediction statistic may be specified",
            ));
        }
        stat = Some(s);
        Ok(())
    };
    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if lower == "xb" && arg.is_none() {
            set_s(Stat::Xb)?;
        } else if lower == "e" && arg.is_none() {
            set_s(Stat::E)?;
        } else if abbrev(&lower, "difference", 4) && arg.is_none() {
            set_s(Stat::Diff)?;
        } else if lower == "stdp" && arg.is_none() {
            set_s(Stat::Stdp)?;
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }
    let stat = stat.unwrap_or(Stat::Xb);
    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let targets = parse_predict_targets(session, &head, 1, session.default_numeric_type())?;
    let [(newvar, storage)] = targets.vars.as_slice() else {
        return Err(SessionError::runtime(103, "too many variables specified"));
    };

    // Materialize lagged regressors (e.g. `L.y_dyn`) transiently so that the design finds them.
    let ts_terms: Vec<String> = est
        .design
        .columns
        .iter()
        .filter_map(|c| {
            c.components.first().and_then(|comp| match comp {
                FittedComponent::Continuous { var, .. } => Some(var.clone()),
                _ => None,
            })
        })
        .collect();
    let vals = with_ts_columns(
        session,
        false,
        |session| -> Result<Vec<Option<f64>>, SessionError> {
            materialize_ts_columns(session, &ts_terms)?;
            let n_obs = session.dataset().n_obs();
            let rows = EquationRows::new(est, session.dataset());
            let mut xb_all = vec![None; n_obs];
            let mut e_all = vec![None; n_obs];
            for row in 0..n_obs {
                let xb = rows.xb("", row)?;
                xb_all[row] = xb;
                if matches!(stat, Stat::E | Stat::Diff) {
                    let y = read_dep_num(session, &est.depvar, row)?;
                    e_all[row] = y.zip(xb).map(|(yv, xbv)| yv - xbv);
                }
            }
            let mut out = Vec::with_capacity(n_obs);
            if matches!(stat, Stat::Diff) {
                let panel_var = est
                    .macros
                    .get("ivar")
                    .map(String::as_str)
                    .ok_or_else(|| SessionError::runtime(459, "panel variable not set"))?;
                let time_var = est
                    .macros
                    .get("tvar")
                    .map(String::as_str)
                    .ok_or_else(|| SessionError::runtime(459, "time variable not set"))?;
                let ds = session.dataset();
                let pcol = ds.variable(panel_var).ok_or_else(|| {
                    SessionError::runtime(111, format!("variable {panel_var} not found"))
                })?;
                let tcol = ds.variable(time_var).ok_or_else(|| {
                    SessionError::runtime(111, format!("variable {time_var} not found"))
                })?;
                let delta = ts_delta(ds).max(1e-12);
                let mut by_key: BTreeMap<FeKeyAtom, BTreeMap<i64, usize>> = BTreeMap::new();
                let mut tmin = f64::INFINITY;
                for r in 0..n_obs {
                    if let Some(StataNum::Finite(tv)) = tcol.data().get_num(r) {
                        tmin = tmin.min(tv);
                    }
                }
                for r in 0..n_obs {
                    if let (Some(pcell), Some(StataNum::Finite(tv))) =
                        (pcol.data().get(r), tcol.data().get_num(r))
                        && let Some(atom) = FeKeyAtom::from_stata_value(&pcell)
                    {
                        let slot = ((tv - tmin) / delta).round() as i64;
                        by_key.entry(atom).or_default().insert(slot, r);
                    }
                }
                for (row, &keep) in mask.iter().enumerate().take(n_obs) {
                    if !keep {
                        out.push(None);
                        continue;
                    }
                    let val = if let (Some(pcell), Some(StataNum::Finite(tv))) =
                        (pcol.data().get(row), tcol.data().get_num(row))
                        && let Some(atom) = FeKeyAtom::from_stata_value(&pcell)
                    {
                        let slot = ((tv - tmin) / delta).round() as i64;
                        by_key
                            .get(&atom)
                            .and_then(|m| m.get(&(slot - 1)))
                            .and_then(|&prev| xb_all[row].zip(xb_all[prev]).map(|(xc, xp)| xc - xp))
                    } else {
                        None
                    };
                    out.push(val);
                }
            } else {
                for (row, &keep) in mask.iter().enumerate().take(n_obs) {
                    if !keep {
                        out.push(None);
                        continue;
                    }
                    let v = match stat {
                        Stat::Xb => xb_all[row],
                        Stat::E => e_all[row],
                        Stat::Stdp => rows.stdp("", row)?,
                        Stat::Diff => unreachable!(),
                    };
                    out.push(v);
                }
            }
            Ok(out)
        },
    )?;
    let label = match stat {
        Stat::Xb => "Linear prediction",
        Stat::E => "Residuals",
        Stat::Diff => "First-differenced linear prediction",
        Stat::Stdp => "S.E. of the prediction",
    };
    add_prediction_variable(session, newvar, *storage, &vals, label)?;
    if label.is_empty() {
        session.dataset_mut().set_variable_label(newvar, None)?;
    }
    Ok(())
}

fn predict_xt_linear_panel(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    #[derive(Clone, Copy)]
    enum Stat {
        Xb,
        Stdp,
        U,
        E,
        Ue,
        Xbu,
    }
    let (main_raw, opts_raw) = split_options(rest);
    let mut stat: Option<Stat> = None;
    let mut set_s = |s: Stat| -> Result<(), SessionError> {
        if stat.is_some() {
            return Err(SessionError::runtime(
                198,
                "only one prediction statistic may be specified",
            ));
        }
        stat = Some(s);
        Ok(())
    };
    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if lower == "xb" && arg.is_none() {
            set_s(Stat::Xb)?;
        } else if lower == "stdp" && arg.is_none() {
            if est.cmd == "xtivreg" {
                return Err(SessionError::runtime(198, "option stdp not allowed"));
            }
            set_s(Stat::Stdp)?;
        } else if lower == "u" && arg.is_none() {
            set_s(Stat::U)?;
        } else if lower == "e" && arg.is_none() {
            set_s(Stat::E)?;
        } else if lower == "ue" && arg.is_none() {
            set_s(Stat::Ue)?;
        } else if lower == "xbu" && arg.is_none() {
            if est.cmd == "xtregar" {
                return Err(SessionError::runtime(198, "option xbu not allowed"));
            }
            set_s(Stat::Xbu)?;
        } else {
            return Err(SessionError::option_not_allowed(&name));
        }
    }
    let is_iv_fd =
        est.cmd == "xtivreg" && est.macros.get("model").map(String::as_str) == Some("fd");
    let stat = stat.unwrap_or(Stat::Xb);
    if is_iv_fd && matches!(stat, Stat::U | Stat::Ue | Stat::Xbu) {
        let s_name = match stat {
            Stat::U => "u",
            Stat::Ue => "ue",
            Stat::Xbu => "xbu",
            _ => "",
        };
        return Err(SessionError::option_not_allowed(s_name));
    }
    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let targets = parse_predict_targets(session, &head, 1, session.default_numeric_type())?;
    let [(newvar, storage)] = targets.vars.as_slice() else {
        return Err(SessionError::runtime(103, "too many variables specified"));
    };

    let ts_terms: Vec<String> = est
        .design
        .columns
        .iter()
        .filter_map(|c| {
            c.components.first().and_then(|comp| match comp {
                FittedComponent::Continuous { var, .. } if var.contains('.') => Some(var.clone()),
                _ => None,
            })
        })
        .collect();
    let fd_dep_d2 = if is_iv_fd {
        let base = est
            .depvar
            .split_once('.')
            .map_or(est.depvar.as_str(), |(_, rest)| rest);
        Some(format!("D2.{base}"))
    } else {
        None
    };
    let dep_is_ts = est.depvar.contains('.');
    let vals = with_ts_columns(
        session,
        false,
        |session| -> Result<Vec<Option<f64>>, SessionError> {
            let mut to_mat = ts_terms.clone();
            if let Some(ref d2) = fd_dep_d2 {
                if matches!(stat, Stat::E) {
                    to_mat.push(d2.clone());
                }
            } else if dep_is_ts {
                to_mat.push(est.depvar.clone());
            }
            if !to_mat.is_empty() {
                materialize_ts_columns(session, &to_mat)?;
            }
            let n_obs = session.dataset().n_obs();
            let rows = EquationRows::new(est, session.dataset());
            let u_entry = est.absorbed_fe.first();

            // For `xtregar`, `u` and `e` are missing on the first observation of each panel (no predecessor `t - delta`)
            let regar_has_prev: Vec<bool> = if est.cmd == "xtregar"
                && matches!(stat, Stat::U | Stat::E)
            {
                let mut flags = vec![true; n_obs];
                if let (Some(pvar), Some(tvar)) = (est.macros.get("ivar"), est.macros.get("tvar")) {
                    let ds = session.dataset();
                    if let (Some(pcol), Some(tcol)) = (ds.variable(pvar), ds.variable(tvar)) {
                        let delta = ts_delta(ds).max(1e-12);
                        let mut by_key: BTreeMap<FeKeyAtom, Vec<(f64, usize)>> = BTreeMap::new();
                        for r in 0..n_obs {
                            if let (Some(pcell), Some(StataNum::Finite(tv))) =
                                (pcol.data().get(r), tcol.data().get_num(r))
                                && let Some(atom) = FeKeyAtom::from_stata_value(&pcell)
                            {
                                by_key.entry(atom).or_default().push((tv, r));
                            }
                        }
                        flags.fill(false);
                        for (_, mut entries) in by_key {
                            entries.sort_by(|a, b| a.0.total_cmp(&b.0));
                            for k in 1..entries.len() {
                                if ((entries[k].0 - entries[k - 1].0) - delta).abs()
                                    <= 1e-6 * delta.abs().max(1.0)
                                {
                                    flags[entries[k].1] = true;
                                }
                            }
                        }
                    }
                }
                flags
            } else {
                vec![true; n_obs]
            };

            let mut out = Vec::with_capacity(n_obs);
            for (row, &keep) in mask.iter().enumerate().take(n_obs) {
                if !keep || !regar_has_prev[row] {
                    out.push(None);
                    continue;
                }
                if est.cmd == "xtivreg"
                    && !is_iv_fd
                    && matches!(stat, Stat::U | Stat::E | Stat::Xbu)
                    && !session.in_e_sample(row)
                {
                    out.push(None);
                    continue;
                }
                let v = match stat {
                    Stat::Xb => rows.xb("", row)?,
                    Stat::Stdp => rows.stdp("", row)?,
                    Stat::U => match u_entry {
                        Some(ue) => eval_re_entry(ue, session, row, false)?,
                        None => Some(0.0),
                    },
                    Stat::Xbu => {
                        let xb = rows.xb("", row)?;
                        let u = match u_entry {
                            Some(ue) => eval_re_entry(ue, session, row, false)?,
                            None => Some(0.0),
                        };
                        xb.zip(u).map(|(a, b)| a + b)
                    }
                    Stat::Ue => {
                        let y = read_dep_num(session, &est.depvar, row)?;
                        let xb = rows.xb("", row)?;
                        y.zip(xb).map(|(yv, xbv)| yv - xbv)
                    }
                    Stat::E => {
                        if let Some(ref d2_name) = fd_dep_d2 {
                            let d2y = read_dep_num(session, d2_name, row)?;
                            let xb = rows.xb("", row)?;
                            d2y.zip(xb).map(|(yv, xbv)| yv - xbv)
                        } else {
                            let y = read_dep_num(session, &est.depvar, row)?;
                            let xb = rows.xb("", row)?;
                            let u = match u_entry {
                                Some(ue) => eval_re_entry(ue, session, row, false)?,
                                None => Some(0.0),
                            };
                            y.zip(xb).zip(u).map(|((yv, xbv), uv)| yv - xbv - uv)
                        }
                    }
                };
                out.push(v);
            }
            Ok(out)
        },
    )?;
    let label = if est.cmd == "xtregar" {
        match stat {
            Stat::Xb => "Linear prediction",
            Stat::Stdp => "S.E. of the prediction",
            Stat::U | Stat::E | Stat::Ue | Stat::Xbu => "",
        }
    } else if is_iv_fd {
        match stat {
            Stat::Xb => "Linear prediction",
            Stat::E => "first-differenced overall error component",
            _ => "",
        }
    } else {
        match stat {
            Stat::Xb => "Linear prediction",
            Stat::Stdp => "S.E. of the prediction",
            Stat::U => "u[idcode]",
            Stat::Xbu => "Xb + u[idcode]",
            Stat::Ue => "u[idcode] + e[idcode,t]",
            Stat::E => "e[idcode,t]",
        }
    };
    add_prediction_variable(session, newvar, *storage, &vals, label)?;
    if label.is_empty() {
        session.dataset_mut().set_variable_label(newvar, None)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// `fracreg` predict (`cm` default, `xb`, `stdp`, `sigma` for hetprobit, `scores`, `nooffset`)
// ---------------------------------------------------------------------------------------------

fn predict_fracreg(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    use crate::estimation::fracreg::{frac_logit_obs, frac_probit_obs, fracreg_cond_mean};

    let (main_raw, opts_raw) = split_options(rest);
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Stat {
        Cm,
        Xb,
        Stdp,
        Sigma,
        Scores,
    }
    let estimator = est
        .macros
        .get("estimator")
        .map(String::as_str)
        .unwrap_or("logit");
    let is_het = estimator == "hetprobit";
    let mut stat: Option<Stat> = None;
    let mut nooffset = false;
    for OptionToken { name, arg, .. } in split_option_tokens(opts_raw) {
        let lower = name.to_ascii_lowercase();
        if abbrev(&lower, "nooffset", 5) && arg.is_none() {
            nooffset = true;
            continue;
        }
        let s = if lower == "cm" && arg.is_none() {
            Stat::Cm
        } else if lower == "xb" && arg.is_none() {
            Stat::Xb
        } else if lower == "stdp" && arg.is_none() {
            Stat::Stdp
        } else if lower == "sigma" && arg.is_none() {
            if !is_het {
                return Err(SessionError::runtime(198, "option sigma not allowed"));
            }
            Stat::Sigma
        } else if abbrev(&lower, "scores", 2) && arg.is_none() {
            Stat::Scores
        } else {
            return Err(SessionError::option_not_allowed(&name));
        };
        if stat.is_some() {
            return Err(SessionError::runtime(
                198,
                "multiple statistic options not allowed",
            ));
        }
        stat = Some(s);
    }
    let stat = stat.unwrap_or(Stat::Cm);
    let (head, mask) = predict_head_and_mask(session, main_raw)?;

    let mut ts_terms: Vec<String> = est
        .design
        .columns
        .iter()
        .flat_map(|c| {
            c.components.iter().filter_map(|comp| match comp {
                FittedComponent::Continuous { var, .. }
                | FittedComponent::FactorLevel { var, .. }
                    if var.contains('.') =>
                {
                    Some(var.clone())
                }
                _ => None,
            })
        })
        .collect();
    for key in ["offset", "offset2"] {
        if let Some(ov) = est.macros.get(key)
            && ov.contains('.')
        {
            ts_terms.push(ov.clone());
        }
    }
    if est.depvar.contains('.') && stat == Stat::Scores {
        ts_terms.push(est.depvar.clone());
    }

    if stat == Stat::Scores {
        let max_scores = if is_het { 2 } else { 1 };
        let targets =
            parse_predict_targets(session, &head, max_scores, session.default_numeric_type())?;
        if targets.vars.is_empty() || targets.vars.len() > max_scores {
            return Err(SessionError::runtime(
                if targets.vars.is_empty() { 102 } else { 103 },
                format!("scores requires 1..={max_scores} variable(s)"),
            ));
        }
        type ScorePair = (Vec<Option<f64>>, Vec<Option<f64>>);
        let (sc1, sc2) = with_ts_columns(
            session,
            false,
            |session| -> Result<ScorePair, SessionError> {
                if !ts_terms.is_empty() {
                    materialize_ts_columns(session, &ts_terms)?;
                }
                let n_obs = session.dataset().n_obs();
                let rows = EquationRows::new(est, session.dataset());
                let mut out1 = Vec::with_capacity(n_obs);
                let mut out2 = Vec::with_capacity(if is_het { n_obs } else { 0 });
                for (row, &keep) in mask.iter().enumerate().take(n_obs) {
                    if !keep {
                        out1.push(None);
                        if is_het {
                            out2.push(None);
                        }
                        continue;
                    }
                    let y_opt = read_dep_num(session, &est.depvar, row)?
                        .filter(|yv| (0.0..=1.0).contains(yv));
                    let xb = rows.xb(&est.depvar, row)?;
                    let off1 = rows.offset("offset", row, nooffset)?;
                    let eta_opt = xb.zip(off1).map(|(a, b)| a + b);
                    if is_het {
                        let zb = rows.xb("lnsigma", row)?;
                        let off2 = rows.offset("offset2", row, nooffset)?;
                        let zeta_opt = zb.zip(off2).map(|(a, b)| a + b);
                        match (y_opt, eta_opt, zeta_opt) {
                            (Some(yv), Some(eta), Some(zeta)) => {
                                let inv_sig = (-zeta).exp();
                                let v = eta * inv_sig;
                                let (_, sv, _) = frac_probit_obs(yv, v);
                                out1.push(Some(sv * inv_sig));
                                out2.push(Some(-sv * v));
                            }
                            _ => {
                                out1.push(None);
                                out2.push(None);
                            }
                        }
                    } else {
                        let val = y_opt.zip(eta_opt).map(|(yv, eta)| {
                            if estimator == "logit" {
                                frac_logit_obs(yv, eta).1
                            } else {
                                frac_probit_obs(yv, eta).1
                            }
                        });
                        out1.push(val);
                    }
                }
                Ok((out1, out2))
            },
        )?;
        let (v1, st1) = &targets.vars[0];
        let label1 = if is_het {
            format!("equation-level score for [{}]", est.depvar)
        } else if estimator == "probit" {
            "equation-level score from fractional probit".to_string()
        } else {
            "equation-level score from fractional logit".to_string()
        };
        add_prediction_variable(session, v1, *st1, &sc1, &label1)?;
        if is_het && targets.vars.len() >= 2 {
            let (v2, st2) = &targets.vars[1];
            add_prediction_variable(
                session,
                v2,
                *st2,
                &sc2,
                "equation-level score for [lnsigma]",
            )?;
        }
        return Ok(());
    }

    let targets = parse_predict_targets(session, &head, 1, session.default_numeric_type())?;
    let [(newvar, storage)] = targets.vars.as_slice() else {
        return Err(SessionError::runtime(103, "too many variables specified"));
    };
    let vals = with_ts_columns(
        session,
        false,
        |session| -> Result<Vec<Option<f64>>, SessionError> {
            if !ts_terms.is_empty() {
                materialize_ts_columns(session, &ts_terms)?;
            }
            let n_obs = session.dataset().n_obs();
            let rows = EquationRows::new(est, session.dataset());
            let mut out = Vec::with_capacity(n_obs);
            for (row, &keep) in mask.iter().enumerate().take(n_obs) {
                if !keep {
                    out.push(None);
                    continue;
                }
                let v = match stat {
                    Stat::Stdp => rows.stdp(&est.depvar, row)?,
                    Stat::Xb => {
                        let xb = rows.xb(&est.depvar, row)?;
                        let off1 = rows.offset("offset", row, nooffset)?;
                        xb.zip(off1).map(|(a, b)| a + b)
                    }
                    Stat::Sigma => {
                        let zb = rows.xb("lnsigma", row)?;
                        let off2 = rows.offset("offset2", row, nooffset)?;
                        zb.zip(off2).map(|(a, b)| (a + b).exp())
                    }
                    Stat::Cm => {
                        let xb = rows.xb(&est.depvar, row)?;
                        let off1 = rows.offset("offset", row, nooffset)?;
                        let eta_opt = xb.zip(off1).map(|(a, b)| a + b);
                        if is_het {
                            let zb = rows.xb("lnsigma", row)?;
                            let off2 = rows.offset("offset2", row, nooffset)?;
                            let zeta_opt = zb.zip(off2).map(|(a, b)| a + b);
                            eta_opt
                                .zip(zeta_opt)
                                .map(|(eta, zeta)| fracreg_cond_mean(estimator, eta, zeta))
                        } else {
                            eta_opt.map(|eta| fracreg_cond_mean(estimator, eta, 0.0))
                        }
                    }
                    Stat::Scores => unreachable!(),
                };
                out.push(v);
            }
            Ok(out)
        },
    )?;
    let label = match stat {
        Stat::Cm => format!("Conditional mean of {}", est.depvar),
        Stat::Xb => "Linear prediction".to_string(),
        Stat::Stdp => "S.E. of the prediction".to_string(),
        Stat::Sigma => "Sigma".to_string(),
        Stat::Scores => unreachable!(),
    };
    add_prediction_variable(session, newvar, *storage, &vals, &label)?;
    Ok(())
}
