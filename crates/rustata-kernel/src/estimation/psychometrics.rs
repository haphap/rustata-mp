//! Multivariate psychometric commands:
//! - `alpha`: Cronbach's alpha reliability, item-test/item-rest correlations, and scale scores.
//! - `factor` (and `predict` after `factor`): `pf`, `pcf`, `ipf`, and `ml` factor analysis.
//! - `rotate`: orthogonal and oblique factor/component rotation (`varimax`, `vgpf`, `promax`,
//!   `oblimin`, `quartimin`, `quartimax`, `equamax`, `parsimax`, `cf`, `oblimax`, `bentler`,
//!   `entropy`, `normalize`/`horst`, `clear`).

use std::collections::{BTreeMap, HashSet};

use rustata_mata::pairwise::{Both, ROWS, place_of_pair, sums_of_the_others};
use statrs::distribution::{ChiSquared, ContinuousCDF};

use crate::commands::{
    eval_row_mask, extract_if_in, is_valid_stata_varname, parse_options, resolve_varlist,
    split_options_relocated,
};
use crate::dataset::{ColumnData, StataNum, StataValue, StataVariable};
use crate::estimation::factor::FittedDesignSpec;
use crate::estimation::ml_common::sym_eigen;
use crate::estimation::multivariate_tables::{self, Item, ScaleReport, Shown, blanks_option};
use crate::estimation::pairwise::{sums_of_pairs, sums_side_by_side};
use crate::estimation::pca::{jacobi_eigen, parse_score_targets};
use crate::estimation::postest::arranged_eigen;
use crate::estimation::result::{DisplayOptions, EstimationResult, PredictionLink};
use crate::estimation::sample::{
    SampleRoleSpec, WeightKind, WeightSpec, build_estimation_sample, extract_weight_clause,
};
use crate::parallel::for_each_task;
use crate::session::column_summary::compensated_sum;
use crate::session::{
    MatrixCell, ReturnStore, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

fn opt_is(name: &str, full: &str, min: usize) -> bool {
    name.len() >= min && full.starts_with(name)
}

fn plain(names: impl IntoIterator<Item = String>) -> Vec<(String, String)> {
    names.into_iter().map(|n| (String::new(), n)).collect()
}

fn make_matrix(
    rows: &[(String, String)],
    cols: &[(String, String)],
    values: impl IntoIterator<Item = MatrixCell>,
) -> StataMatrix {
    StataMatrix {
        rows: rows.len(),
        cols: cols.len(),
        row_stripes: rows.to_vec(),
        col_stripes: cols.to_vec(),
        values: values.into_iter().collect(),
        notes: Default::default(),
    }
}

fn make_finite_matrix(
    rows: &[(String, String)],
    cols: &[(String, String)],
    values: impl IntoIterator<Item = f64>,
) -> StataMatrix {
    make_matrix(
        rows,
        cols,
        values.into_iter().map(|v| {
            if v.is_finite() {
                MatrixCell::Finite(if v == 0.0 { 0.0 } else { v })
            } else {
                MatrixCell::Missing(StataMissing::Dot)
            }
        }),
    )
}

fn mat_cell(m: &StataMatrix, idx: usize) -> f64 {
    match m.values.get(idx) {
        Some(MatrixCell::Finite(v)) => *v,
        _ => f64::NAN,
    }
}

// =============================================================================================
// Linear algebra helpers (pure Rust, small/medium dense p x p matrices)
// =============================================================================================

/// Invert a general `n x n` row-major matrix by Gauss–Jordan with partial pivoting.
fn invert_matrix(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut aug = vec![0.0; n * 2 * n];
    for i in 0..n {
        for j in 0..n {
            aug[i * 2 * n + j] = a[i * n + j];
        }
        aug[i * 2 * n + n + i] = 1.0;
    }
    for col in 0..n {
        let mut piv_row = col;
        let mut piv_val = aug[col * 2 * n + col].abs();
        for r in (col + 1)..n {
            let v = aug[r * 2 * n + col].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = r;
            }
        }
        if !piv_val.is_finite() || piv_val < 1e-14 {
            return None;
        }
        if piv_row != col {
            for j in 0..(2 * n) {
                aug.swap(col * 2 * n + j, piv_row * 2 * n + j);
            }
        }
        let diag = aug[col * 2 * n + col];
        for j in 0..(2 * n) {
            aug[col * 2 * n + j] /= diag;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = aug[r * 2 * n + col];
            if factor == 0.0 {
                continue;
            }
            for j in 0..(2 * n) {
                aug[r * 2 * n + j] -= factor * aug[col * 2 * n + j];
            }
        }
    }
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let v = aug[i * 2 * n + n + j];
            if !v.is_finite() {
                return None;
            }
            inv[i * n + j] = v;
        }
    }
    Some(inv)
}

/// Matrix product `A (m x k) * B (k x n)`.
fn matmul(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for t in 0..k {
            let ait = a[i * k + t];
            if ait == 0.0 {
                continue;
            }
            for j in 0..n {
                out[i * n + j] += ait * b[t * n + j];
            }
        }
    }
    out
}

/// Transpose `A (m x n)` into `A' (n x m)`.
fn transpose(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * m];
    for i in 0..m {
        for j in 0..n {
            out[j * m + i] = a[i * n + j];
        }
    }
    out
}

/// Log-determinant of a symmetric positive-definite `n x n` matrix via Cholesky.
fn log_det_spd(a: &[f64], n: usize) -> Option<f64> {
    let mut l = vec![0.0; n * n];
    let mut log_det = 0.0;
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-15 {
                    return None;
                }
                let d = sum.sqrt();
                l[i * n + i] = d;
                log_det += 2.0 * d.ln();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Some(log_det)
}

/// Polar projection of an `f x f` matrix `M` onto the orthogonal group `O(f)`:
/// `U = M * (M' M)^{-1/2}` via symmetric eigendecomposition of `M' M`.
fn polar_orthogonal(m: &[f64], f: usize) -> Result<Vec<f64>, SessionError> {
    let mt = transpose(m, f, f);
    let mtm = matmul(&mt, f, f, m, f);
    let (ev, vecs) = jacobi_eigen(&mtm, f)?;
    // Build (M' M)^{-1/2} = V * diag(ev^{-1/2}) * V'
    let mut inv_sqrt = vec![0.0; f * f];
    for i in 0..f {
        for j in 0..f {
            let mut s = 0.0;
            for c in 0..f {
                let d = ev[c].max(1e-15).sqrt();
                s += vecs[i * f + c] * vecs[j * f + c] / d;
            }
            inv_sqrt[i * f + j] = s;
        }
    }
    Ok(matmul(m, f, f, &inv_sqrt, f))
}

// =============================================================================================
// 1. alpha — Cronbach's alpha reliability & item analysis
// =============================================================================================

/// Execute `alpha varlist [if] [in] [, asis casewise detail generate(newvar) item label min(#)
/// reverse(varlist) std]`.
#[allow(clippy::too_many_lines)]
pub fn exec_alpha(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options_relocated(rest)?;
    let (varlist_raw, if_expr, in_range) = extract_if_in(&main_raw)?;
    let mut vars = resolve_varlist(session.dataset(), varlist_raw.trim(), false)?;
    let mut k = vars.len();
    if k < 2 {
        return Err(SessionError::runtime(102, "too few variables specified"));
    }
    for name in &vars {
        let var = session
            .dataset()
            .variable(name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?;
        if !var.storage_type().is_numeric() {
            return Err(SessionError::runtime(109, "type mismatch"));
        }
    }

    let mut asis = false;
    let mut casewise = false;
    let mut detail = false;
    let mut item = false;
    let mut label = false;
    let mut std_items = false;
    let mut min_items: Option<usize> = None;
    let mut gen_name: Option<String> = None;
    let mut reverse_raw: Option<String> = None;

    for opt in parse_options(&opts_raw)? {
        let n = opt.name.as_str();
        if opt_is(n, "asis", 1) && opt.arg.is_none() {
            asis = true;
        } else if opt_is(n, "casewise", 1) && opt.arg.is_none() {
            casewise = true;
        } else if opt_is(n, "detail", 1) && opt.arg.is_none() {
            detail = true;
        } else if opt_is(n, "item", 1) && opt.arg.is_none() {
            item = true;
        } else if opt_is(n, "label", 1) && opt.arg.is_none() {
            label = true;
        } else if opt_is(n, "std", 1) && opt.arg.is_none() {
            std_items = true;
        } else if opt_is(n, "min", 1) {
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            let v: f64 = arg
                .parse()
                .map_err(|_| SessionError::runtime(198, format!("min({arg}) invalid")))?;
            if v.fract() != 0.0 || v < 1.0 || (v as usize) > k {
                return Err(SessionError::runtime(
                    198,
                    format!("min({arg}) must be an integer between 1 and {k}"),
                ));
            }
            min_items = Some(v as usize);
        } else if opt_is(n, "generate", 1) {
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            if !is_valid_stata_varname(arg) {
                return Err(SessionError::runtime(
                    198,
                    format!("generate({arg}) invalid name"),
                ));
            }
            if session.dataset().variable(arg).is_some() {
                return Err(SessionError::runtime(
                    110,
                    format!("variable {arg} already defined"),
                ));
            }
            gen_name = Some(arg.to_string());
        } else if opt_is(n, "reverse", 1) {
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            if arg.is_empty() {
                return Err(SessionError::runtime(198, "reverse() invalid"));
            }
            reverse_raw = Some(arg.to_string());
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    let rev_set: Option<HashSet<String>> = match reverse_raw {
        Some(raw) => {
            let resolved = resolve_varlist(session.dataset(), &raw, false)?;
            Some(resolved.into_iter().collect())
        }
        None => None,
    };

    let n_obs = session.dataset().n_obs();
    let base_mask = if n_obs == 0 {
        Vec::new()
    } else {
        eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?
    };

    // Also a call that is refused from here on leaves no results of an earlier one.
    session.r_returns_mut().clear();

    // The items over the active rows, NaN where they are missing: all rows with an item, or with
    // `min()` as many, or with `casewise` all of them. Constant items count too.
    let mut columns: Vec<Vec<f64>> = Vec::with_capacity(k);
    let mut items_of_row = vec![0usize; n_obs];
    for name in &vars {
        let var = session
            .dataset()
            .variable(name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?;
        let column = var.data().values_or_nan(&base_mask);
        for (items, x) in items_of_row.iter_mut().zip(&column) {
            *items += usize::from(!x.is_nan());
        }
        columns.push(column);
    }
    let least = if casewise { k } else { min_items.unwrap_or(1) };
    let active_rows: Vec<usize> = (0..n_obs).filter(|&r| items_of_row[r] >= least).collect();
    if active_rows.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    if active_rows.len() < n_obs {
        for column in &mut columns {
            *column = active_rows.iter().map(|&r| column[r]).collect();
        }
    }

    let varies = |column: &Vec<f64>| {
        let mut known = column.iter().filter(|x| !x.is_nan());
        let first = known.next();
        known.any(|x| Some(x) != first)
    };
    let kept: Vec<bool> = columns.iter().map(varies).collect();
    if kept.contains(&false) {
        let constant = vars.iter().zip(&kept).filter(|(_, kept)| !**kept);
        let constant: Vec<&str> = constant.map(|(name, _)| name.as_str()).collect();
        k -= constant.len();
        if session.output_enabled() {
            let [variables, are, have] = if constant.len() > 1 {
                ["variables", "are", "have"]
            } else {
                ["variable", "is", "has"]
            };
            let note = format!(
                "note: {variables} {} {are} constant in the estimation sample and {have} been dropped",
                constant.join(", "),
            );
            for line in multivariate_tables::note(&note, session.linesize()) {
                session.write_output_line(&line);
            }
        }
        if k < 2 {
            let left = if k == 1 {
                "one variable remains"
            } else {
                "no variables remain"
            };
            return Err(SessionError::runtime(
                102,
                format!(
                    "{left} after dropping constant variables; at least two variables\nare required"
                ),
            ));
        }
        let mut keep = kept.iter();
        vars.retain(|_| *keep.next().unwrap_or(&true));
        let mut keep = kept.iter();
        columns.retain(|_| *keep.next().unwrap_or(&true));
    }

    // Determine item signs (+1 or -1).
    let signs: Vec<f64> = if let Some(ref rev) = rev_set {
        vars.iter()
            .map(|v| if rev.contains(v) { -1.0 } else { 1.0 })
            .collect()
    } else if asis {
        vec![1.0; k]
    } else {
        signs_of_items(&columns)?
    };

    // Each item over its own rows, and each pair of items over the rows that both have.
    let sums = sums_of_pairs(session.processors(), &columns, None);
    if let Some(both) = sums.iter().find(|both| both.rows < 2) {
        return Err(if both.rows == 0 {
            SessionError::runtime(2000, "no observations")
        } else {
            SessionError::runtime(2001, "insufficient observations")
        });
    }
    let of_item = |j: usize| &sums[place_of_pair(j, j)];
    let item_mean: Vec<f64> = (0..k).map(|j| of_item(j).mean_x).collect();
    let mut item_sd = vec![0.0; k];
    let mut cov_raw = vec![0.0; k * k];
    let mut cor_raw = vec![0.0; k * k];
    let mut pair_n = vec![0usize; k * k];
    for i in 0..k {
        for j in 0..=i {
            let both = &sums[place_of_pair(i, j)];
            let c = both.xy / (both.rows as f64 - 1.0);
            let r = if i == j {
                item_sd[i] = c.sqrt();
                1.0
            } else if both.xx > 0.0 && both.yy > 0.0 {
                (both.xy / (both.xx * both.yy).sqrt()).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            cov_raw[i * k + j] = c;
            cov_raw[j * k + i] = c;
            cor_raw[i * k + j] = r;
            cor_raw[j * k + i] = r;
            pair_n[i * k + j] = both.rows;
            pair_n[j * k + i] = both.rows;
        }
    }

    // Signed covariances / correlations.
    let mut metric = vec![0.0; k * k];
    for i in 0..k {
        metric[i * k + i] = if std_items { 1.0 } else { cov_raw[i * k + i] };
        for j in 0..i {
            let base = if std_items {
                cor_raw[i * k + j]
            } else {
                cov_raw[i * k + j]
            };
            let v = signs[i] * signs[j] * base;
            metric[i * k + j] = v;
            metric[j * k + i] = v;
        }
    }

    let calc_alpha = |indices: &[usize]| -> (f64, Option<f64>) {
        let m = indices.len();
        if m < 2 {
            return (f64::NAN, None);
        }
        // Black-box Stata 19.5 `[MV] alpha`: pairwise averages weight each variance by n_i and
        // each off-diagonal covariance/correlation by n_ij.
        let mut sum_diag = 0.0;
        let mut wt_diag = 0.0;
        let mut sum_off = 0.0;
        let mut wt_off = 0.0;
        for (a_pos, &i) in indices.iter().enumerate() {
            let wi = pair_n[i * k + i] as f64;
            sum_diag += wi * metric[i * k + i];
            wt_diag += wi;
            for &j in &indices[(a_pos + 1)..] {
                let wij = pair_n[i * k + j] as f64;
                sum_off += wij * metric[i * k + j];
                wt_off += wij;
            }
        }
        let v_bar = sum_diag / wt_diag;
        let r_bar = sum_off / wt_off;
        let denom = v_bar + (m as f64 - 1.0) * r_bar;
        let alpha = if r_bar < 0.0 || denom <= 0.0 {
            None
        } else {
            let a = (m as f64) * r_bar / denom;
            if a.is_finite() && a >= 0.0 {
                Some(a)
            } else {
                None
            }
        };
        (r_bar, alpha)
    };

    let all_idx: Vec<usize> = (0..k).collect();
    let (avg_interitem, overall_alpha) = calc_alpha(&all_idx);

    // The items as they enter the scale.
    for (j, column) in columns.iter_mut().enumerate() {
        for x in column.iter_mut().filter(|x| !x.is_nan()) {
            *x = match (std_items, item_sd[j] > 0.0) {
                (true, true) => signs[j] * (*x - item_mean[j]) / item_sd[j],
                (true, false) => 0.0,
                (false, _) => signs[j] * *x,
            };
        }
    }
    let with_items = item && k > 2;
    let scale = if with_items || gen_name.is_some() {
        Scale::new(session.processors(), &columns, with_items)
    } else {
        Scale::default()
    };

    // Optional generate(newvar).
    if let Some(ref gname) = gen_name {
        let storage = session.default_numeric_type();
        let mut col = ColumnData::empty_of_type(storage, n_obs);
        for (&r, &score) in active_rows.iter().zip(&scale.score) {
            if !score.is_nan() {
                col.set_value(r, StataValue::Numeric(StataNum::from_f64(score)))?;
            }
        }
        let mut var = StataVariable::new(gname.as_str(), col);
        var.label = Some(if std_items {
            "mean(standardized items)".to_string()
        } else {
            "mean(unstandardized items)".to_string()
        });
        session.dataset_mut().add_variable(var)?;
    }

    // Populate r() returns.
    let mut r_store = ReturnStore::default();
    r_store.set_scalar("k", StataScalar::Float(k as f64));
    match overall_alpha {
        Some(a) => r_store.set_scalar("alpha", StataScalar::Float(a)),
        None => r_store.set_scalar("alpha", StataScalar::Missing(StataMissing::Dot)),
    }
    if std_items {
        r_store.set_scalar("rho", StataScalar::Float(avg_interitem));
    } else {
        r_store.set_scalar("cov", StataScalar::Float(avg_interitem));
    }

    let mut items_shown = Vec::new();
    if with_items {
        let mut alpha_del = Vec::with_capacity(k);
        let mut mean_cov_del = Vec::with_capacity(k);
        for j in 0..k {
            let sub_idx: Vec<usize> = (0..k).filter(|&i| i != j).collect();
            let (r_sub, a_sub) = calc_alpha(&sub_idx);
            mean_cov_del.push(if r_sub.is_finite() {
                MatrixCell::Finite(r_sub)
            } else {
                MatrixCell::Missing(StataMissing::Dot)
            });
            alpha_del.push(match a_sub {
                Some(a) => MatrixCell::Finite(a),
                None => MatrixCell::Missing(StataMissing::Dot),
            });
        }
        // The correlations of each item with the scale and with the mean of the other items.
        let items: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
        let others: Vec<&[f64]> = scale.others.iter().map(Vec::as_slice).collect();
        let correlations = |partners: &[&[f64]]| -> Vec<MatrixCell> {
            let sums = sums_side_by_side(session.processors(), &items, partners, None);
            sums.iter().map(correlation_cell).collect()
        };
        let it_corr = correlations(&vec![&scale.score[..]; k]);
        let ir_corr = correlations(&others);

        let value = |cell: &MatrixCell| match cell {
            MatrixCell::Finite(x) => *x,
            MatrixCell::Missing(_) => f64::NAN,
        };
        items_shown.extend((0..k).map(|j| Item {
            rows: pair_n[j * k + j],
            is_reversed: signs[j] < 0.0,
            with_scale: value(&it_corr[j]),
            with_others: value(&ir_corr[j]),
            between_others: value(&mean_cov_del[j]),
            alpha_of_others: value(&alpha_del[j]),
        }));
        let r1 = plain(["r1".to_string()]);
        let col_stripes = plain(vars.clone());
        r_store.set_matrix("Alpha", make_matrix(&r1, &col_stripes, alpha_del));
        r_store.set_matrix("ItemTestCorr", make_matrix(&r1, &col_stripes, it_corr));
        r_store.set_matrix("ItemRestCorr", make_matrix(&r1, &col_stripes, ir_corr));
        let mean_key = if std_items {
            "MeanInterItemCorr"
        } else {
            "MeanInterItemCov"
        };
        r_store.set_matrix(mean_key, make_matrix(&r1, &col_stripes, mean_cov_del));
    }

    if item && !with_items && session.output_enabled() {
        session.write_output_line("note: option item ignored with 2 variables");
    }
    let labels = label.then(|| {
        let of = |name: &String| {
            session
                .dataset()
                .variable(name)
                .and_then(|v| v.label.clone())
        };
        vars.iter()
            .map(|name| of(name).unwrap_or_default())
            .collect()
    });
    let reversed: Vec<bool> = signs.iter().map(|&s| s < 0.0).collect();
    ScaleReport {
        names: &vars,
        reversed: &reversed,
        standardized: std_items,
        between_items: avg_interitem,
        alpha: overall_alpha.unwrap_or(f64::NAN),
        items: &items_shown,
        labels,
        detail: detail.then_some((&metric[..], &pair_n[..])),
    }
    .print(session);

    *session.r_returns_mut() = r_store;
    Ok(())
}

/// The signs with which the items of `alpha` enter the scale: those of the loadings on the first
/// principal factor of the rows that have all items. A constant item there keeps its sign.
fn signs_of_items(columns: &[Vec<f64>]) -> Result<Vec<f64>, SessionError> {
    let unknown = || {
        SessionError::runtime(
            459,
            "cannot determine the sense empirically; must specify option asis or reverse()",
        )
    };
    let complete: Vec<usize> = (0..columns[0].len())
        .filter(|&row| columns.iter().all(|column| !column[row].is_nan()))
        .collect();
    let n = complete.len() as f64;
    let mut deviations: Vec<(usize, Vec<f64>)> = Vec::with_capacity(columns.len());
    for (item, column) in columns.iter().enumerate() {
        if complete
            .iter()
            .any(|&row| column[row] != column[complete[0]])
        {
            let mean = complete.iter().map(|&row| column[row]).sum::<f64>() / n;
            deviations.push((
                item,
                complete.iter().map(|&row| column[row] - mean).collect(),
            ));
        }
    }
    let p = deviations.len();
    if p < 2 {
        return Err(unknown());
    }
    let product = |i: usize, j: usize| -> f64 {
        let pairs = deviations[i].1.iter().zip(&deviations[j].1);
        pairs.map(|(a, b)| a * b).sum()
    };
    let squares: Vec<f64> = (0..p).map(|i| product(i, i)).collect();
    let mut reduced = vec![1.0; p * p];
    for i in 0..p {
        for j in 0..i {
            let r = (product(i, j) / (squares[i] * squares[j]).sqrt()).clamp(-1.0, 1.0);
            reduced[i * p + j] = r;
            reduced[j * p + i] = r;
        }
    }
    let common = squared_multiple_correlations(&reduced, p);
    for i in 0..p {
        reduced[i * p + i] = common[i];
    }
    let (eigenvalues, vectors) = jacobi_eigen(&reduced, p)?;
    // Without a factor there are no loadings.
    if eigenvalues[0] < 5e-6 {
        return Err(unknown());
    }
    let mut signs = vec![1.0; columns.len()];
    let sum: f64 = (0..p).map(|i| vectors[i * p]).sum();
    for (i, (item, _)) in deviations.iter().enumerate() {
        if (vectors[i * p] < 0.0) != (sum < 0.0) {
            signs[*item] = -1.0;
        }
    }
    Ok(signs)
}

/// `1 - 1 / diag(R^{-1})`, or the largest correlation of the variable where that is not known.
fn squared_multiple_correlations(corr: &[f64], p: usize) -> Vec<f64> {
    let inverse = invert_matrix(corr, p);
    let of = |i: usize| match inverse.as_ref().map(|inverse| inverse[i * p + i]) {
        Some(d) if d.is_finite() && d > 1.0 => (1.0 - 1.0 / d).clamp(0.0, 1.0),
        _ => max_abs_offdiag(corr, p, i),
    };
    (0..p).map(of).collect()
}

/// The scale of `alpha`, by active row; NaN where it is missing.
#[derive(Default)]
struct Scale {
    /// The mean of the items of the row.
    score: Vec<f64>,
    /// The same without the item, for each item.
    others: Vec<Vec<f64>>,
}

impl Scale {
    /// `items` are NaN where they are missing. A score needs `least` of them.
    fn new(threads: usize, items: &[Vec<f64>], with_others: bool) -> Self {
        struct Block<'a> {
            from: usize,
            score: &'a mut [f64],
            others: Vec<&'a mut [f64]>,
        }
        let n = items[0].len();
        let mut score = vec![0.0; n];
        let mut others = vec![vec![0.0; n]; if with_others { items.len() } else { 0 }];
        let parts = score.chunks_mut(ROWS).enumerate();
        let mut blocks: Vec<Block> = parts
            .map(|(block, score)| Block {
                from: block * ROWS,
                score,
                others: Vec::with_capacity(others.len()),
            })
            .collect();
        for others in &mut others {
            for (block, part) in blocks.iter_mut().zip(others.chunks_mut(ROWS)) {
                block.others.push(part);
            }
        }
        for_each_task(threads, blocks, |mut block| {
            let n = block.score.len();
            let column = |item: &Vec<f64>| -> Vec<f64> { item[block.from..][..n].to_vec() };
            // A missing item adds 0, which changes no sum.
            let mut values: Vec<f64> = items.iter().flat_map(column).collect();
            let mut known = vec![0.0; n];
            let mut is_known = vec![0.0; values.len()];
            for (values, is_known) in values.chunks_mut(n).zip(is_known.chunks_mut(n)) {
                for ((x, is_known), known) in values.iter_mut().zip(is_known).zip(&mut known) {
                    *is_known = if x.is_nan() { 0.0 } else { 1.0 };
                    *x = if x.is_nan() { 0.0 } else { *x };
                    *known += *is_known;
                }
                for (score, x) in block.score.iter_mut().zip(values) {
                    *score += *x;
                }
            }
            for (score, &known) in block.score.iter_mut().zip(&known) {
                *score = if known > 0.0 {
                    *score / known
                } else {
                    f64::NAN
                };
            }
            if block.others.is_empty() {
                return;
            }
            let mut sums = vec![0.0; values.len()];
            sums_of_the_others(&values, n, &mut sums);
            let sums = sums.chunks(n).zip(is_known.chunks(n));
            for (means, (sums, is_known)) in block.others.iter_mut().zip(sums) {
                for (((mean, sum), is_known), known) in
                    means.iter_mut().zip(sums).zip(is_known).zip(&known)
                {
                    let others = known - is_known;
                    *mean = if others > 0.0 { sum / others } else { f64::NAN };
                }
            }
        });
        Self { score, others }
    }
}

fn correlation_cell(both: &Both) -> MatrixCell {
    if both.rows < 2 || both.xx <= 0.0 || both.yy <= 0.0 {
        MatrixCell::Missing(StataMissing::Dot)
    } else {
        MatrixCell::Finite((both.xy / (both.xx * both.yy).sqrt()).clamp(-1.0, 1.0))
    }
}

// =============================================================================================
// 2. factor — Factor analysis (pf, pcf, ipf, ml) & predict after factor
// =============================================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FactorMethod {
    Pf,
    Pcf,
    Ipf,
    Ml,
}

impl FactorMethod {
    fn as_str(self) -> &'static str {
        match self {
            Self::Pf => "pf",
            Self::Pcf => "pcf",
            Self::Ipf => "ipf",
            Self::Ml => "ml",
        }
    }

    fn mtitle(self) -> &'static str {
        match self {
            Self::Pf => "principal factors",
            Self::Pcf => "principal-component factors",
            Self::Ipf => "iterated principal factors",
            Self::Ml => "maximum likelihood",
        }
    }
}

/// Execute `factor varlist [if] [in] [weight] [, pf pcf ipf ml factors(#) mineigen(#) citerate(#)
/// blanks(#) altdivisor protect(#) random seed(#) norotated ...]`.
#[allow(clippy::too_many_lines)]
pub fn exec_factor(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options_relocated(rest)?;
    if main_raw.trim().is_empty() {
        multivariate_tables::replay(session, "factor", &opts_raw)?;
        session.r_returns_mut().clear();
        return Ok(());
    }
    let (body_no_wt, wt_clause) = extract_weight_clause(&main_raw)?;
    let weight: Option<WeightSpec> = match wt_clause {
        Some(ws) => {
            if !matches!(ws.kind, WeightKind::Frequency | WeightKind::Analytic) {
                return Err(SessionError::runtime(
                    101,
                    format!("{} weights not allowed with factor", ws.kind.stata_name()),
                ));
            }
            Some(ws)
        }
        None => None,
    };

    let mut method: Option<FactorMethod> = None;
    let mut factors_opt: Option<usize> = None;
    let mut mineigen_opt: Option<f64> = None;
    let mut citerate_opt: Option<usize> = None;
    let mut shown = Shown::default();
    let mut protect: usize = 0;
    let mut max_iter: usize = 300;
    let mut ptol: f64 = 1e-6;
    let mut ltol: f64 = 1e-7;
    let mut nrtol: f64 = 1e-5;

    let set_method =
        |slot: &mut Option<FactorMethod>, m: FactorMethod| -> Result<(), SessionError> {
            if slot.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "only one estimation method may be specified",
                ));
            }
            *slot = Some(m);
            Ok(())
        };

    for opt in parse_options(&opts_raw)? {
        let n = opt.name.as_str();
        if n == "pf" && opt.arg.is_none() {
            set_method(&mut method, FactorMethod::Pf)?;
        } else if n == "pcf" && opt.arg.is_none() {
            set_method(&mut method, FactorMethod::Pcf)?;
        } else if opt_is(n, "ipf", 2) && opt.arg.is_none() {
            set_method(&mut method, FactorMethod::Ipf)?;
        } else if n == "ml" && opt.arg.is_none() {
            set_method(&mut method, FactorMethod::Ml)?;
        } else if opt_is(n, "factors", 2) {
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            let v: f64 = arg
                .parse()
                .map_err(|_| SessionError::runtime(198, format!("factors({arg}) invalid")))?;
            if v.fract() != 0.0 || v < 1.0 {
                return Err(SessionError::runtime(
                    198,
                    format!("factors({arg}) must be a positive integer"),
                ));
            }
            factors_opt = Some(v as usize);
        } else if opt_is(n, "mineigen", 4) {
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            let v: f64 = arg
                .parse()
                .ok()
                .filter(|x: &f64| x.is_finite())
                .ok_or_else(|| SessionError::runtime(198, format!("mineigen({arg}) invalid")))?;
            mineigen_opt = Some(v);
        } else if opt_is(n, "citerate", 3) {
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            let v: usize = arg
                .parse()
                .map_err(|_| SessionError::runtime(198, format!("citerate({arg}) invalid")))?;
            citerate_opt = Some(v.max(1));
        } else if opt_is(n, "blanks", 2) {
            shown.blanks = blanks_option(opt.arg.as_deref())?;
        } else if opt_is(n, "altdivisor", 6) && opt.arg.is_none() {
            shown.by_variables = true;
        } else if opt_is(n, "protect", 2) {
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            protect = arg
                .parse::<usize>()
                .map_err(|_| SessionError::runtime(198, format!("protect({arg}) invalid")))?;
        } else if opt_is(n, "iterate", 4) {
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            max_iter = arg
                .parse::<usize>()
                .map_err(|_| SessionError::runtime(198, format!("iterate({arg}) invalid")))?;
        } else if opt_is(n, "tolerance", 3) {
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            ptol = arg
                .parse::<f64>()
                .ok()
                .filter(|v: &f64| v.is_finite() && *v >= 0.0)
                .ok_or_else(|| SessionError::runtime(198, format!("tolerance({arg}) invalid")))?;
        } else if opt_is(n, "ltolerance", 4) {
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            ltol = arg
                .parse::<f64>()
                .ok()
                .filter(|v: &f64| v.is_finite() && *v >= 0.0)
                .ok_or_else(|| SessionError::runtime(198, format!("ltolerance({arg}) invalid")))?;
        } else if opt_is(n, "nrtolerance", 5) {
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            nrtol = arg
                .parse::<f64>()
                .ok()
                .filter(|v: &f64| v.is_finite() && *v >= 0.0)
                .ok_or_else(|| SessionError::runtime(198, format!("nrtolerance({arg}) invalid")))?;
        } else if (opt_is(n, "random", 1) && opt.arg.is_none())
            || n == "seed"
            || opt_is(n, "nolog", 5)
            || opt_is(n, "trace", 2)
            || opt_is(n, "difficult", 4)
        {
            // Accepted ML / display options.
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    let method = method.unwrap_or(FactorMethod::Pf);
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body_no_wt)?;
    let all_vars = resolve_varlist(session.dataset(), varlist_raw.trim(), false)?;
    if all_vars.len() < 2 {
        return Err(SessionError::runtime(102, "too few variables specified"));
    }

    let sample = build_estimation_sample(
        session,
        &SampleRoleSpec {
            if_expr,
            in_range,
            required_numeric_vars: all_vars.clone(),
            required_any_type_vars: Vec::new(),
            weight: weight.clone(),
        },
    )?;
    let rows = sample.kept_rows().to_vec();
    let n_rows = rows.len();
    if n_rows < 2 {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }

    let mut notes = Vec::new();
    // Build observation weights (`w_i`) and effective sample size `N`.
    let (weights, n_eff, denom_var): (Vec<f64>, f64, f64) = match &weight {
        None => (vec![1.0; n_rows], n_rows as f64, (n_rows - 1) as f64),
        Some(ws) => {
            let raw_w: Vec<f64> = sample.weights().unwrap_or(&[]).to_vec();
            let sum_w: f64 = raw_w.iter().sum();
            if sum_w <= 0.0 || !sum_w.is_finite() {
                return Err(SessionError::runtime(2001, "insufficient observations"));
            }
            if ws.kind == WeightKind::Analytic {
                let sum = compensated_sum(raw_w.iter().copied());
                let sum = multivariate_tables::number(sum, "%18.0gc");
                notes.push(format!("(sum of wgt is {})", sum.trim()));
            }
            match ws.kind {
                WeightKind::Frequency => {
                    if sum_w < 2.0 {
                        return Err(SessionError::runtime(2001, "insufficient observations"));
                    }
                    (raw_w, sum_w, sum_w - 1.0)
                }
                WeightKind::Analytic => {
                    // Stata aweights: normalized to sum to n_rows; variance divisor = n_rows - 1.
                    let scale = n_rows as f64 / sum_w;
                    let norm_w: Vec<f64> = raw_w.into_iter().map(|w| w * scale).collect();
                    (norm_w, n_rows as f64, (n_rows - 1) as f64)
                }
                _ => unreachable!(),
            }
        }
    };

    let ds = session.dataset();
    let mut raw_data: Vec<Vec<f64>> = Vec::with_capacity(all_vars.len());
    for name in &all_vars {
        let var = ds
            .variable(name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?;
        raw_data.push(
            rows.iter()
                .map(|&r| match var.data().get_num(r) {
                    Some(StataNum::Finite(x)) => x,
                    _ => f64::NAN,
                })
                .collect(),
        );
    }

    notes.push(format!("(obs={})", multivariate_tables::count(n_eff)));
    // Drop constant variables (matching Stata).
    let mut vars: Vec<String> = Vec::with_capacity(all_vars.len());
    let mut data: Vec<Vec<f64>> = Vec::with_capacity(all_vars.len());
    for (name, col) in all_vars.iter().zip(raw_data) {
        let first = col[0];
        if col.iter().any(|&x| x != first) {
            vars.push(name.clone());
            data.push(col);
        } else {
            notes.push(format!("note:  {name} dropped because of zero variance"));
        }
    }
    let p = vars.len();
    if p < 2 {
        write_notes(session, &notes);
        return Err(match p {
            0 => SessionError::runtime(498, "all variables dropped because of zero variance"),
            _ => SessionError::runtime(102, "too few variables specified"),
        });
    }

    // Weighted means, sds, and correlation matrix C (p x p).
    let sum_w: f64 = weights.iter().sum();
    let means: Vec<f64> = data
        .iter()
        .map(|col| col.iter().zip(&weights).map(|(&x, &w)| w * x).sum::<f64>() / sum_w)
        .collect();
    let dev: Vec<Vec<f64>> = data
        .iter()
        .zip(&means)
        .map(|(col, &m)| col.iter().map(|&x| x - m).collect())
        .collect();
    let ss: Vec<f64> = dev
        .iter()
        .map(|d| d.iter().zip(&weights).map(|(&x, &w)| w * x * x).sum())
        .collect();
    let sds: Vec<f64> = ss.iter().map(|&s| (s / denom_var).sqrt()).collect();

    let mut corr = vec![0.0; p * p];
    for i in 0..p {
        corr[i * p + i] = 1.0;
        for j in 0..i {
            let cross: f64 = dev[i]
                .iter()
                .zip(&dev[j])
                .zip(&weights)
                .map(|((&a, &b), &w)| w * a * b)
                .sum();
            let r = (cross / (ss[i] * ss[j]).sqrt()).clamp(-1.0, 1.0);
            corr[i * p + j] = r;
            corr[j * p + i] = r;
        }
    }

    // Independence vs saturated LR test (Bartlett's test).
    let df_i = (p * (p - 1)) / 2;
    let log_det_r = log_det_spd(&corr, p);
    let (chi2_i, p_i, ll_0) = match log_det_r {
        Some(ldr) => {
            let scale = n_eff - (2.0 * p as f64 + 5.0) / 6.0;
            let c2 = (-scale * ldr).max(0.0);
            let pval = if df_i > 0 {
                ChiSquared::new(df_i as f64)
                    .map(|d| 1.0 - d.cdf(c2))
                    .unwrap_or(f64::NAN)
            } else {
                f64::NAN
            };
            (c2, pval, 0.5 * n_eff * ldr)
        }
        None => (f64::NAN, f64::NAN, f64::NAN),
    };

    if log_det_r.is_none() {
        notes.push("(collinear variables specified)".to_string());
    }

    let smc = squared_multiple_correlations(&corr, p);

    // Method-specific factor extraction.
    let mut heywood = false;
    let mut ml_stats: Option<(f64, f64, f64, f64, usize)> = None; // (ll, aic, bic, chi2_1, df_1)
    let (f_retained, ev_cells, loadings_pf, psi_vec, evsum, mineigen_posted): (
        usize,
        Vec<MatrixCell>,
        Vec<f64>,
        Vec<f64>,
        f64,
        Option<f64>,
    ) = match method {
        FactorMethod::Pcf => {
            let (evs, vecs) = jacobi_eigen(&corr, p)?;
            let default_mine = 1.0;
            let eff_mine = mineigen_opt.unwrap_or(default_mine).max(5e-6);
            let eligible = evs.iter().filter(|&&ev| ev >= eff_mine).count();
            let f = factors_opt.map_or(eligible, |cap| cap.min(eligible)).min(p);
            let mut l = vec![0.0; p * f];
            for j in 0..f {
                let s = evs[j].max(0.0).sqrt();
                for i in 0..p {
                    l[i * f + j] = vecs[i * p + j] * s;
                }
            }
            let psi: Vec<f64> = (0..p)
                .map(|i| 1.0 - (0..f).map(|j| l[i * f + j].powi(2)).sum::<f64>())
                .collect();
            let evsum: f64 = evs.iter().sum();
            let ev_cells = evs.into_iter().map(MatrixCell::Finite).collect();
            (
                f,
                ev_cells,
                l,
                psi,
                evsum,
                mineigen_opt.map(|m| m.max(5e-6)),
            )
        }
        FactorMethod::Pf => {
            let mut r_red = corr.clone();
            for i in 0..p {
                r_red[i * p + i] = smc[i];
            }
            let (evs, vecs) = jacobi_eigen(&r_red, p)?;
            let eff_mine = mineigen_opt.unwrap_or(0.0).max(5e-6);
            let eligible = evs.iter().filter(|&&ev| ev >= eff_mine).count();
            let f = factors_opt.map_or(eligible, |cap| cap.min(eligible)).min(p);
            let mut l = vec![0.0; p * f];
            for j in 0..f {
                let s = evs[j].max(0.0).sqrt();
                for i in 0..p {
                    l[i * f + j] = vecs[i * p + j] * s;
                }
            }
            let psi: Vec<f64> = (0..p)
                .map(|i| 1.0 - (0..f).map(|j| l[i * f + j].powi(2)).sum::<f64>())
                .collect();
            // Stata 19.5 calls a fit without any factor one as well.
            if f == 0 || psi.iter().any(|&u| u <= 0.0) {
                heywood = true;
            }
            let evsum: f64 = evs.iter().sum();
            let ev_cells = evs.into_iter().map(MatrixCell::Finite).collect();
            (
                f,
                ev_cells,
                l,
                psi,
                evsum,
                mineigen_opt.map(|m| m.max(5e-6)),
            )
        }
        FactorMethod::Ipf => {
            // Initial factor count from pf if factors() not explicitly supplied.
            let mut r_red = corr.clone();
            for i in 0..p {
                r_red[i * p + i] = smc[i];
            }
            let (evs0, _) = jacobi_eigen(&r_red, p)?;
            let eff_mine = mineigen_opt.unwrap_or(0.0).max(5e-6);
            let eligible0 = evs0.iter().filter(|&&ev| ev >= eff_mine).count();
            let f = factors_opt.map_or(eligible0, |cap| cap.min(p)).min(p);

            let mut h2 = smc.clone();
            let (evs, vecs) = if let Some(max_it) = citerate_opt {
                for _iter in 0..max_it {
                    let mut r_it = corr.clone();
                    for i in 0..p {
                        r_it[i * p + i] = h2[i];
                    }
                    let (evs_it, vecs_it) = jacobi_eigen(&r_it, p)?;
                    let mut new_h2 = vec![0.0; p];
                    for i in 0..p {
                        let mut s = 0.0;
                        for j in 0..f {
                            if evs_it[j] > 0.0 {
                                s += evs_it[j] * vecs_it[i * p + j].powi(2);
                            }
                        }
                        new_h2[i] = s;
                    }
                    h2 = new_h2;
                }
                let mut r_fin = corr.clone();
                for i in 0..p {
                    r_fin[i * p + i] = h2[i];
                }
                jacobi_eigen(&r_fin, p)?
            } else {
                // Without `citerate()`, Stata 19.5 goes on until the change of the communalities is
                // shorter than 1e-4, after 21,181 rounds in one of the measured fits. Where they
                // never settle it does not end; here that is an error.
                let mut cur_evs = evs0;
                let mut cur_vecs = vec![0.0; p * p];
                let mut is_settled = false;
                for _ in 0..200_000 {
                    let mut r_it = corr.clone();
                    for i in 0..p {
                        r_it[i * p + i] = h2[i];
                    }
                    let (evs_it, vecs_it) = jacobi_eigen(&r_it, p)?;
                    let mut new_h2 = vec![0.0; p];
                    for i in 0..p {
                        let mut s = 0.0;
                        for j in 0..f {
                            if evs_it[j] > 0.0 {
                                s += evs_it[j] * vecs_it[i * p + j].powi(2);
                            }
                        }
                        new_h2[i] = s;
                    }
                    let diff = h2
                        .iter()
                        .zip(&new_h2)
                        .map(|(a, b)| (a - b).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    h2 = new_h2;
                    cur_evs = evs_it;
                    cur_vecs = vecs_it;
                    if diff < 1e-4 {
                        is_settled = true;
                        break;
                    }
                }
                if !is_settled {
                    return Err(SessionError::runtime(430, "convergence not achieved"));
                }
                (cur_evs, cur_vecs)
            };
            let f_use = if mineigen_opt.is_some() && factors_opt.is_none() {
                evs.iter().filter(|&&ev| ev >= eff_mine).count().min(f)
            } else {
                f
            };
            let mut l = vec![0.0; p * f_use];
            for j in 0..f_use {
                let s = evs[j].max(0.0).sqrt();
                for i in 0..p {
                    l[i * f_use + j] = vecs[i * p + j] * s;
                }
            }
            let psi: Vec<f64> = (0..p)
                .map(|i| 1.0 - (0..f_use).map(|j| l[i * f_use + j].powi(2)).sum::<f64>())
                .collect();
            if psi.iter().any(|&u| u <= 0.0) {
                heywood = true;
            }
            let evsum: f64 = evs.iter().sum();
            let ev_cells = evs.into_iter().map(MatrixCell::Finite).collect();
            (
                f_use,
                ev_cells,
                l,
                psi,
                evsum,
                mineigen_opt.map(|m| m.max(5e-6)),
            )
        }
        FactorMethod::Ml => {
            // Maximum likelihood factor analysis via Jöreskog's profiled likelihood over log(psi).
            let max_f = max_ml_factors(p);
            let wanted = factors_opt.unwrap_or_else(|| {
                let mut r_red = corr.clone();
                for i in 0..p {
                    r_red[i * p + i] = smc[i];
                }
                jacobi_eigen(&r_red, p)
                    .map(|(evs, _)| evs.iter().filter(|&&e| e > 5e-6).count())
                    .unwrap_or(1)
                    .max(1)
            });
            if wanted > p {
                return Err(SessionError::runtime(
                    198,
                    format!("factors({wanted}) exceeds number of variables ({p})"),
                ));
            }
            // More factors than the correlations can tell apart are not fitted.
            let f = wanted.min(max_f);
            if f < wanted {
                notes.push(format!("number of factors adjusted to {f}"));
            }
            let ldr = log_det_r.ok_or_else(|| {
                SessionError::runtime(459, "correlation matrix is not positive definite")
            })?;
            let (f_min, l, psi) = fit_factor_ml(
                &corr, p, f, &smc, ldr, n_eff, protect, max_iter, ptol, ltol, nrtol,
            )?;
            if psi.iter().any(|&u| u <= 1e-4) {
                heywood = true;
            }
            let mut ev_cells = Vec::with_capacity(p);
            let mut evsum = 0.0;
            for j in 0..f {
                let col_ss: f64 = (0..p).map(|i| l[i * f + j].powi(2)).sum();
                evsum += col_ss;
                ev_cells.push(MatrixCell::Finite(col_ss));
            }
            for _ in f..p {
                ev_cells.push(MatrixCell::Missing(StataMissing::Dot));
            }
            let df_m_ml = (p * f - f * f.saturating_sub(1) / 2).min(df_i);
            let df_1 = df_i.saturating_sub(df_m_ml);
            let ll = -0.5 * n_eff * f_min;
            let aic = -2.0 * ll + 2.0 * df_m_ml as f64;
            let bic = -2.0 * ll + n_eff.ln() * df_m_ml as f64;
            let bartlett_scale =
                (n_eff - (2.0 * p as f64 + 5.0) / 6.0 - (2.0 * f as f64) / 3.0).max(0.0);
            let chi2_1 = bartlett_scale * f_min;
            ml_stats = Some((ll, aic, bic, chi2_1, df_1));
            (f, ev_cells, l, psi, evsum, mineigen_opt)
        }
    };

    // Canonical column signs: ensure each retained factor column has non-negative sum.
    let mut loadings = loadings_pf;
    for j in 0..f_retained {
        let sum: f64 = (0..p).map(|i| loadings[i * f_retained + j]).sum();
        if sum < 0.0 {
            for i in 0..p {
                loadings[i * f_retained + j] = -loadings[i * f_retained + j];
            }
        }
    }

    let df_m = (p * f_retained - f_retained * f_retained.saturating_sub(1) / 2).min(df_i);
    let df_r = df_i.saturating_sub(df_m);

    let var_stripes = plain(vars.clone());
    let all_factor_stripes: Vec<(String, String)> = (1..=p)
        .map(|j| (String::new(), format!("Factor{j}")))
        .collect();
    let ret_factor_stripes: Vec<(String, String)> = (1..=f_retained)
        .map(|j| (String::new(), format!("Factor{j}")))
        .collect();

    let mut extra = BTreeMap::new();
    extra.insert(
        "Ev".to_string(),
        make_matrix(
            &plain(["Eigenvalues".to_string()]),
            &all_factor_stripes,
            ev_cells,
        ),
    );
    if f_retained > 0 {
        extra.insert(
            "L".to_string(),
            make_finite_matrix(&var_stripes, &ret_factor_stripes, loadings.iter().copied()),
        );
        let mut phi = vec![0.0; f_retained * f_retained];
        for j in 0..f_retained {
            phi[j * f_retained + j] = 1.0;
        }
        extra.insert(
            "Phi".to_string(),
            make_finite_matrix(&ret_factor_stripes, &ret_factor_stripes, phi),
        );
    }
    extra.insert(
        "Psi".to_string(),
        make_finite_matrix(
            &plain(["Uniqueness".to_string()]),
            &var_stripes,
            psi_vec.iter().copied(),
        ),
    );
    extra.insert(
        "C".to_string(),
        make_finite_matrix(&var_stripes, &var_stripes, corr.iter().copied()),
    );
    extra.insert(
        "means".to_string(),
        make_finite_matrix(
            &plain(["mean".to_string()]),
            &var_stripes,
            means.iter().copied(),
        ),
    );
    extra.insert(
        "sds".to_string(),
        make_finite_matrix(
            &plain(["sd".to_string()]),
            &var_stripes,
            sds.iter().copied(),
        ),
    );

    let mut scalars = BTreeMap::new();
    scalars.insert("N".to_string(), StataScalar::Float(n_eff));
    scalars.insert("f".to_string(), StataScalar::Float(f_retained as f64));
    scalars.insert("evsum".to_string(), StataScalar::Float(evsum));
    scalars.insert("df_m".to_string(), StataScalar::Float(df_m as f64));
    scalars.insert("df_r".to_string(), StataScalar::Float(df_r as f64));
    if chi2_i.is_finite() {
        scalars.insert("chi2_i".to_string(), StataScalar::Float(chi2_i));
        scalars.insert("df_i".to_string(), StataScalar::Float(df_i as f64));
        scalars.insert("p_i".to_string(), StataScalar::Float(p_i));
    }
    if let Some((ll, aic, bic, chi2_1, df_1)) = ml_stats {
        scalars.insert("ll".to_string(), StataScalar::Float(ll));
        scalars.insert("ll_0".to_string(), StataScalar::Float(ll_0));
        scalars.insert("aic".to_string(), StataScalar::Float(aic));
        scalars.insert("bic".to_string(), StataScalar::Float(bic));
        scalars.insert("chi2_1".to_string(), StataScalar::Float(chi2_1));
        scalars.insert("df_1".to_string(), StataScalar::Float(df_1 as f64));
    }

    let mut macros = BTreeMap::new();
    macros.insert("cmd".to_string(), "factor".to_string());
    macros.insert("cmdline".to_string(), format!("factor {}", rest.trim()));
    macros.insert("method".to_string(), method.as_str().to_string());
    macros.insert("mtitle".to_string(), method.mtitle().to_string());
    macros.insert("title".to_string(), "Factor analysis".to_string());
    macros.insert("properties".to_string(), "nob noV eigen".to_string());
    macros.insert("predict".to_string(), "factor_p".to_string());
    macros.insert("estat_cmd".to_string(), "factor_estat".to_string());
    macros.insert("rotate_cmd".to_string(), "factor_rotate".to_string());
    macros.insert("marginsnotok".to_string(), "_ALL".to_string());
    if let Some(ws) = &weight {
        macros.insert("wtype".to_string(), ws.kind.stata_name().to_string());
        macros.insert("wexp".to_string(), format!("= {}", ws.expr));
    }
    if heywood {
        macros.insert("heywood".to_string(), "Heywood case".to_string());
    }
    if let Some(fv) = factors_opt {
        macros.insert("factors".to_string(), format!("factors({fv})"));
    }
    if let Some(mv) = mineigen_posted {
        macros.insert("mineigen".to_string(), format!("mineigen({mv})"));
    }
    write_notes(session, &notes);

    let result = EstimationResult {
        cmd: "factor".to_string(),
        depvar: String::new(),
        title: "Factor analysis".to_string(),
        stripes: Vec::new(),
        b: Vec::new(),
        v: Vec::new(),
        scalars,
        macros,
        extra_matrices: extra,
        esample: sample.kept_mask(),
        design: FittedDesignSpec {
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
    };
    result.publish_with_display(
        session,
        crate::estimation::result::DEFAULT_CONFIDENCE_LEVEL,
        DisplayOptions {
            noheader: true,
            notable: true,
            eform: false,
        },
    )?;
    let e = session.e_returns_mut();
    e.matrices.remove("b");
    e.matrices.remove("V");
    multivariate_tables::show(session, &shown)
}

fn write_notes(session: &mut StataSession, notes: &[String]) {
    if session.output_enabled() {
        for note in notes {
            session.write_output_line(note);
        }
    }
}

fn max_abs_offdiag(corr: &[f64], p: usize, i: usize) -> f64 {
    (0..p)
        .filter(|&j| j != i)
        .map(|j| corr[i * p + j].abs())
        .fold(0.0, f64::max)
}

fn max_ml_factors(p: usize) -> usize {
    // Degrees of freedom p*(p-1)/2 >= p*f - f*(f-1)/2.
    let mut best = 1usize;
    for f in 1..p {
        if p * f - f * (f - 1) / 2 <= p * (p - 1) / 2 {
            best = f;
        }
    }
    best
}

/// [`jacobi_eigen`], with a faster solver from 12 rows on.
fn factor_eigen(a: &[f64], p: usize) -> Result<(Vec<f64>, Vec<f64>), SessionError> {
    if p < 12 {
        return jacobi_eigen(a, p);
    }
    Ok(arranged_eigen(&sym_eigen(a, p), p))
}

/// The second derivatives of the profiled discrepancy by the logarithms of the uniquenesses.
/// `theta` are the eigenvalues of `Psi^-1/2 R Psi^-1/2` from the largest on and `w` the
/// eigenvectors in columns. `None` where the last factor and the rest have the same eigenvalue.
///
/// The discrepancy is the sum of `t - ln t - 1` over the eigenvalues `t` behind the factors. Those
/// change by `-t w_i^2` with the logarithm of uniqueness `i`, and the eigenvectors by
/// `-1/2 w_n w_ni w_mi (t_m + t_n) / (t_m - t_n)` in the direction of every other one.
fn discrepancy_hessian(theta: &[f64], w: &[f64], p: usize, f: usize) -> Option<Vec<f64>> {
    // An eigenvalue below 1 gives no factor.
    let f = theta[..f].iter().take_while(|&&t| t > 1.0).count();
    if f == p || (f > 0 && theta[f - 1] - theta[f] <= 1e-6 * theta[f - 1]) {
        return None;
    }
    // The sums of `scale(m) w_m w_m'` over the eigenvectors `m` behind the factors
    let rest = |scale: &dyn Fn(usize) -> f64| {
        let mut sums = vec![0.0; p * p];
        let mut column = vec![0.0; p];
        for m in f..p {
            for (i, x) in column.iter_mut().enumerate() {
                *x = w[i * p + m];
            }
            let scale = scale(m);
            for (row, x) in sums.chunks_exact_mut(p).zip(&column) {
                let x = scale * x;
                row.iter_mut()
                    .zip(&column)
                    .for_each(|(sum, y)| *sum += x * y);
            }
        }
        sums
    };
    let (plain, by_theta) = (rest(&|_| 1.0), rest(&|m| theta[m]));
    let mut h: Vec<f64> = plain.iter().zip(&by_theta).map(|(a, b)| a * b).collect();
    for n in 0..f {
        let sums = rest(&|m| {
            let (t_m, t_n) = (theta[m], theta[n]);
            (1.0 - t_m) * (t_m + t_n) / (t_m - t_n)
        });
        for i in 0..p {
            for j in 0..p {
                h[i * p + j] -= sums[i * p + j] * w[i * p + n] * w[j * p + n];
            }
        }
    }
    Some(h)
}

/// Jöreskog profiled ML factor extraction via active-set Newton–Raphson on `u_i = ln(psi_i)`.
#[allow(clippy::too_many_arguments)]
fn fit_factor_ml(
    corr: &[f64],
    p: usize,
    f: usize,
    smc: &[f64],
    log_det_r: f64,
    n_eff: f64,
    protect: usize,
    max_iter: usize,
    ptol: f64,
    ltol: f64,
    nrtol: f64,
) -> Result<(f64, Vec<f64>, Vec<f64>), SessionError> {
    // Jöreskog / Stata `[MV] factor, ml` per-variable Heywood lower bound:
    // `psi_i >= 1e-5 * (1 - SMC_i)`.
    let u_lo: Vec<f64> = smc
        .iter()
        .map(|&h2| (1e-5 * (1.0 - h2).max(1e-6)).ln())
        .collect();
    let u_hi = 0.0f64; // psi <= 1.0

    let scaled_eigen = |u: &[f64]| {
        let psi: Vec<f64> = u
            .iter()
            .enumerate()
            .map(|(i, &ui)| ui.clamp(u_lo[i], u_hi).exp())
            .collect();
        let inv_sqrt_psi: Vec<f64> = psi.iter().map(|&v| 1.0 / v.sqrt()).collect();
        let mut s_star = vec![0.0; p * p];
        for i in 0..p {
            for j in 0..p {
                s_star[i * p + j] = corr[i * p + j] * inv_sqrt_psi[i] * inv_sqrt_psi[j];
            }
        }
        factor_eigen(&s_star, p).map(|(theta, w)| (psi, theta, w))
    };
    type MlProfileEval = (f64, Vec<f64>, Vec<f64>, Vec<f64>);
    let eval_profile = |u: &[f64]| -> Result<MlProfileEval, SessionError> {
        let (psi, theta, w) = scaled_eigen(u)?;
        let mut l = vec![0.0; p * f];
        for j in 0..f {
            let lam = (theta[j] - 1.0).max(0.0).sqrt();
            for i in 0..p {
                l[i * f + j] = psi[i].sqrt() * w[i * p + j] * lam;
            }
        }
        // Build Sigma = L L' + diag(psi) and exact discrepancy & gradient.
        let mut sigma = vec![0.0; p * p];
        for i in 0..p {
            sigma[i * p + i] = psi[i];
            for j in 0..p {
                let mut dot = 0.0;
                for c in 0..f {
                    dot += l[i * f + c] * l[j * f + c];
                }
                sigma[i * p + j] += dot;
            }
        }
        let f_val = match (log_det_spd(&sigma, p), invert_matrix(&sigma, p)) {
            (Some(ld_s), Some(sig_inv)) => {
                let mut tr_sr = 0.0;
                for i in 0..p {
                    for j in 0..p {
                        tr_sr += sig_inv[i * p + j] * corr[j * p + i];
                    }
                }
                let fv = (ld_s + tr_sr - log_det_r - p as f64).max(0.0);
                // Exact envelope gradient dF/dpsi_i = (Sigma^{-1} - Sigma^{-1} R Sigma^{-1})_{ii},
                // chain rule dF/du_i = psi_i * dF/dpsi_i.
                let sig_inv_r = matmul(&sig_inv, p, p, corr, p);
                let mut grad = vec![0.0; p];
                for i in 0..p {
                    let mut srs_ii = 0.0;
                    for k in 0..p {
                        srs_ii += sig_inv_r[i * p + k] * sig_inv[k * p + i];
                    }
                    grad[i] = psi[i] * (sig_inv[i * p + i] - srs_ii);
                }
                return Ok((fv, grad, l, psi));
            }
            _ => {
                // Fallback directly from eigenvalues of S*.
                let fv: f64 = theta[f..]
                    .iter()
                    .map(|&t| {
                        let t = t.max(1e-12);
                        t - t.ln() - 1.0
                    })
                    .sum();
                let grad: Vec<f64> = (0..p)
                    .map(|i| {
                        let h2: f64 = (0..f).map(|c| l[i * f + c].powi(2)).sum();
                        (h2 + psi[i] - 1.0) / psi[i]
                    })
                    .collect();
                (fv.max(0.0), grad, l, psi)
            }
        };
        Ok(f_val)
    };

    let run_nr = |u0: Vec<f64>| -> Result<(f64, Vec<f64>, Vec<f64>), SessionError> {
        /// A step in the logarithm of a uniqueness that leaves its bounds many times over.
        const LONG: f64 = 1e3;

        let mut u = u0;
        for i in 0..p {
            u[i] = u[i].clamp(u_lo[i], u_hi);
        }
        let (mut fx, mut g, mut best_l, mut best_psi) = eval_profile(&u)?;
        let free_indices = |u_cur: &[f64], g_cur: &[f64]| -> Vec<usize> {
            (0..p)
                .filter(|&i| {
                    !((u_cur[i] <= u_lo[i] + 1e-12 && g_cur[i] >= 0.0)
                        || (u_cur[i] >= u_hi - 1e-12 && g_cur[i] <= 0.0))
                })
                .collect()
        };
        let eval_free_hessian = |u_cur: &[f64], free: &[usize]| -> Result<Vec<f64>, SessionError> {
            let k = free.len();
            let mut h = vec![0.0; k * k];
            let (_, theta, w) = scaled_eigen(u_cur)?;
            if let Some(all) = discrepancy_hessian(&theta, &w, p, f) {
                for (row, &i) in h.chunks_exact_mut(k).zip(free) {
                    row.iter_mut()
                        .zip(free)
                        .for_each(|(h, &j)| *h = all[i * p + j]);
                }
                return Ok(h);
            }
            for (col, &idx) in free.iter().enumerate() {
                let eps = 1e-6 * u_cur[idx].abs().max(1.0);
                let mut u_p = u_cur.to_vec();
                let mut u_m = u_cur.to_vec();
                let hi = (u_cur[idx] + eps).min(u_hi);
                let lo = (u_cur[idx] - eps).max(u_lo[idx]);
                let denom = hi - lo;
                if denom <= 1e-14 {
                    h[col * k + col] = 1.0;
                    continue;
                }
                u_p[idx] = hi;
                u_m[idx] = lo;
                let (_, gp, _, _) = eval_profile(&u_p)?;
                let (_, gm, _, _) = eval_profile(&u_m)?;
                for (row, &r_idx) in free.iter().enumerate() {
                    h[row * k + col] = (gp[r_idx] - gm[r_idx]) / denom;
                }
            }
            for r in 0..k {
                for c in (r + 1)..k {
                    let avg = 0.5 * (h[r * k + c] + h[c * k + r]);
                    h[r * k + c] = avg;
                    h[c * k + r] = avg;
                }
            }
            Ok(h)
        };

        for _iter in 0..max_iter {
            let free = free_indices(&u, &g);
            if free.is_empty() {
                break;
            }
            let k = free.len();
            let g_free: Vec<f64> = free.iter().map(|&i| g[i]).collect();
            let pg_norm = g_free.iter().map(|x| x * x).sum::<f64>().sqrt();
            if pg_norm < 1e-13 {
                break;
            }
            let h_free = eval_free_hessian(&u, &free)?;
            // Compute damped Newton step via eigendecomposition so non-PD regions are smoothly shifted.
            let (evals, evecs) = factor_eigen(&h_free, k)?;
            let mut dir_free = vec![0.0; k];
            let mut nr_quad = 0.0;
            for c in 0..k {
                let mut dot = 0.0;
                for r in 0..k {
                    dot += evecs[r * k + c] * g_free[r];
                }
                // Small enough for a uniqueness near 0, where all derivatives are small.
                let lam = evals[c].abs().max(1e-9);
                let coeff = -dot / lam;
                nr_quad += dot * dot / lam;
                for r in 0..k {
                    dir_free[r] += evecs[r * k + c] * coeff;
                }
            }
            let mut dir = vec![0.0; p];
            for (pos, &idx) in free.iter().enumerate() {
                dir[idx] = dir_free[pos];
            }
            let slope: f64 = free.iter().map(|&idx| dir[idx] * g[idx]).sum();
            if !slope.is_finite() || slope >= 0.0 {
                for &idx in &free {
                    dir[idx] = -g[idx];
                }
            }
            // Where the curvature is nearly 0, the step can be so long that no part of it that is
            // tried goes down. Then the gradient shows the way.
            let is_long = dir.iter().any(|d| d.abs() > LONG);
            let mut downhill = vec![0.0; p];
            free.iter().for_each(|&idx| downhill[idx] = -g[idx]);
            let ways = [Some(&dir), is_long.then_some(&downhill)];
            // Backtracking line search with box projection.
            let mut accepted = false;
            let mut u_new = u.clone();
            let mut f_new = fx;
            let mut g_new = g.clone();
            let mut l_new = best_l.clone();
            let mut psi_new = best_psi.clone();
            let halvings = |way| (0..40).map(move |halved| (way, 0.5_f64.powi(halved)));
            for (dir, step) in ways.into_iter().flatten().flat_map(halvings) {
                for i in 0..p {
                    u_new[i] = (u[i] + step * dir[i]).clamp(u_lo[i], u_hi);
                }
                if let Ok((fc, gc, lc, pc)) = eval_profile(&u_new)
                    && fc <= fx
                {
                    f_new = fc;
                    g_new = gc;
                    l_new = lc;
                    psi_new = pc;
                    accepted = true;
                    break;
                }
            }
            if !accepted {
                break;
            }
            let ll_old = -0.5 * n_eff * fx;
            let ll_new = -0.5 * n_eff * f_new;
            let ltol_ok = (ll_new - ll_old).abs() / (ll_old.abs() + 1.0) < ltol;
            let ptol_ok = (0..p)
                .map(|i| (u_new[i] - u[i]).abs() / (u[i].abs() + 1.0))
                .fold(0.0f64, f64::max)
                < ptol;
            u = u_new;
            fx = f_new;
            g = g_new;
            best_l = l_new;
            best_psi = psi_new;
            if ltol_ok || ptol_ok {
                let free_next = free_indices(&u, &g);
                if free_next.is_empty() {
                    break;
                }
                let kn = free_next.len();
                let gn: Vec<f64> = free_next.iter().map(|&i| g[i]).collect();
                let hn = eval_free_hessian(&u, &free_next)?;
                let nr_scaled = match invert_matrix(&hn, kn) {
                    Some(hinv) => {
                        let mut q = 0.0;
                        for r in 0..kn {
                            for c in 0..kn {
                                q += gn[r] * hinv[r * kn + c] * gn[c];
                            }
                        }
                        0.5 * n_eff * q.abs()
                    }
                    None => 0.5 * n_eff * nr_quad,
                };
                if nr_scaled < nrtol {
                    break;
                }
            }
        }
        Ok((fx, best_l, best_psi))
    };

    // Jöreskog (1977) starting uniquenesses: psi_0 = (1 - f/(2p)) * (1 - SMC_i).
    let scale0 = (1.0 - (f as f64) / (2.0 * p as f64)).max(0.1);
    let u0: Vec<f64> = smc
        .iter()
        .enumerate()
        .map(|(i, &h2)| (scale0 * (1.0 - h2)).max(u_lo[i].exp()).min(0.999).ln())
        .collect();
    let mut best = run_nr(u0)?;
    // Optional deterministic multi-start restarts for `protect(#)`.
    let restarts = protect.min(10);
    for seed_idx in 0..restarts {
        let u_alt: Vec<f64> = (0..p)
            .map(|i| {
                let frac = 0.1 + 0.7 * (((i * 37 + seed_idx * 17 + 5) % 19) as f64 / 18.0);
                frac.ln()
            })
            .collect();
        if let Ok(cand) = run_nr(u_alt)
            && cand.0 < best.0
        {
            best = cand;
        }
    }

    // Keep Jöreskog's canonical ML orientation (`L' Psi^{-1} L` diagonal, ordered by decreasing
    // eigenvalues of `Psi^{-1/2} R Psi^{-1/2}`), matching Stata `factor, ml`.
    Ok(best)
}

/// Execute `predict [type] newvarlist [if] [in] [, regression bartlett norotated]` after `factor`.
pub fn predict_factor(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options_relocated(rest)?;
    let mut bartlett = false;
    let mut norotated = false;
    for opt in parse_options(&opts_raw)? {
        let n = opt.name.as_str();
        if opt_is(n, "regression", 3) && opt.arg.is_none() {
            bartlett = false;
        } else if opt_is(n, "bartlett", 4) && opt.arg.is_none() {
            bartlett = true;
        } else if opt_is(n, "norotated", 5) && opt.arg.is_none() {
            norotated = true;
        } else if (opt_is(n, "notable", 5) || opt_is(n, "sformat", 2)) && opt.arg.is_none() {
            // Display option.
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    let first_word = main_raw.split_whitespace().next().unwrap_or("");
    if main_raw.trim().is_empty() || matches!(first_word, "if" | "in" | "using" | "with") {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let (head, if_expr, in_range) = extract_if_in(&main_raw)?;

    // Prefer rotated matrices from live `e()` when rotated and `!norotated`.
    let e_ret = session.e_returns();
    let use_rotated = !norotated && e_ret.get_matrix("r_L").is_some();
    let l_mat = if use_rotated {
        e_ret.get_matrix("r_L").cloned()
    } else {
        e_ret
            .get_matrix("L")
            .cloned()
            .or_else(|| est.extra_matrices.get("L").cloned())
    }
    .ok_or_else(|| {
        SessionError::runtime(
            321,
            "requested action not valid after most recent estimation command",
        )
    })?;
    let f = l_mat.cols;
    let p = l_mat.rows;
    if f == 0 {
        return Err(SessionError::runtime(
            321,
            "requested action not valid after most recent estimation command",
        ));
    }

    let phi_mat = if use_rotated {
        e_ret.get_matrix("r_Phi").cloned()
    } else {
        e_ret
            .get_matrix("Phi")
            .cloned()
            .or_else(|| est.extra_matrices.get("Phi").cloned())
    };
    let c_mat = e_ret
        .get_matrix("C")
        .cloned()
        .or_else(|| est.extra_matrices.get("C").cloned())
        .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
    let psi_mat = e_ret
        .get_matrix("Psi")
        .cloned()
        .or_else(|| est.extra_matrices.get("Psi").cloned())
        .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
    let means_mat = e_ret
        .get_matrix("means")
        .cloned()
        .or_else(|| est.extra_matrices.get("means").cloned())
        .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
    let sds_mat = e_ret
        .get_matrix("sds")
        .cloned()
        .or_else(|| est.extra_matrices.get("sds").cloned())
        .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;

    let targets = parse_score_targets(session, &head, f)?;
    if targets.is_empty() {
        return Ok(());
    }

    // Build scoring coefficient matrix B (p x f).
    let l_vals: Vec<f64> = (0..(p * f)).map(|k| mat_cell(&l_mat, k)).collect();
    let phi_vals: Vec<f64> = match phi_mat {
        Some(pm) if pm.rows == f && pm.cols == f => {
            (0..(f * f)).map(|k| mat_cell(&pm, k)).collect()
        }
        _ => {
            let mut id = vec![0.0; f * f];
            for j in 0..f {
                id[j * f + j] = 1.0;
            }
            id
        }
    };

    let b_mat: Vec<f64> = if bartlett {
        // B = Psi^{-1} L (L' Psi^{-1} L)^{-1}
        let psi_inv: Vec<f64> = (0..p)
            .map(|i| {
                let v = mat_cell(&psi_mat, i);
                if v.is_finite() && v.abs() > 1e-12 {
                    1.0 / v
                } else {
                    0.0
                }
            })
            .collect();
        let mut psi_inv_l = vec![0.0; p * f];
        for i in 0..p {
            for j in 0..f {
                psi_inv_l[i * f + j] = psi_inv[i] * l_vals[i * f + j];
            }
        }
        let lt = transpose(&l_vals, p, f);
        let gram = matmul(&lt, f, p, &psi_inv_l, f);
        let gram_inv = invert_matrix(&gram, f).ok_or_else(|| {
            SessionError::runtime(459, "Bartlett scoring matrix is singular (Heywood case)")
        })?;
        matmul(&psi_inv_l, p, f, &gram_inv, f)
    } else {
        // Regression (Thomson) scoring: B = C^{-1} * L * Phi
        let c_vals: Vec<f64> = (0..(p * p)).map(|k| mat_cell(&c_mat, k)).collect();
        let c_inv = invert_matrix(&c_vals, p)
            .ok_or_else(|| SessionError::runtime(459, "correlation matrix is singular"))?;
        let l_phi = matmul(&l_vals, p, f, &phi_vals, f);
        matmul(&c_inv, p, p, &l_phi, f)
    };

    let vars: Vec<String> = l_mat.row_stripes.iter().map(|(_, n)| n.clone()).collect();
    let n_obs = session.dataset().n_obs();
    let mask = if n_obs == 0 {
        Vec::new()
    } else {
        eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?
    };
    let ds = session.dataset();
    let mut columns = Vec::with_capacity(p);
    for name in &vars {
        columns.push(
            ds.variable(name)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?,
        );
    }
    let mut out: Vec<ColumnData> = targets
        .iter()
        .map(|(_, storage)| ColumnData::empty_of_type(*storage, n_obs))
        .collect();
    let mut missing = 0usize;
    let mut z = vec![0.0; p];
    for (row, &selected) in mask.iter().enumerate().take(n_obs) {
        let complete = selected
            && columns
                .iter()
                .enumerate()
                .all(|(j, var)| match var.data().get_num(row) {
                    Some(StataNum::Finite(x)) => {
                        let m = mat_cell(&means_mat, j);
                        let sd = mat_cell(&sds_mat, j);
                        z[j] = if sd > 0.0 { (x - m) / sd } else { 0.0 };
                        true
                    }
                    _ => false,
                });
        if !complete {
            missing += 1;
            continue;
        }
        for (c, col) in out.iter_mut().enumerate() {
            let score: f64 = z
                .iter()
                .enumerate()
                .map(|(j, &zj)| zj * b_mat[j * f + c])
                .sum();
            col.set_value(row, StataValue::Numeric(StataNum::from_f64(score)))?;
        }
    }
    for (c, ((name, _), col)) in targets.iter().zip(out).enumerate() {
        let mut var = StataVariable::new(name.as_str(), col);
        var.label = Some(format!("Scores for factor {}", c + 1));
        session.dataset_mut().add_variable(var)?;
    }
    if missing > 0 && session.output_enabled() {
        session.write_output_line(&format!(
            "({missing} missing value{} generated)",
            if missing == 1 { "" } else { "s" }
        ));
    }
    Ok(())
}

// =============================================================================================
// 3. rotate — Orthogonal and oblique factor/component rotation
// =============================================================================================

#[derive(Debug, Clone, Copy, PartialEq)]
enum RotateCriterion {
    Varimax,
    Vgpf,
    Promax(f64),
    Oblimin(f64),
    Quartimax,
    Equamax,
    Parsimax,
    Cf(f64),
    Oblimax,
    Bentler,
    Entropy,
}

impl RotateCriterion {
    fn name(self) -> &'static str {
        match self {
            Self::Varimax => "varimax",
            Self::Vgpf => "vgpf",
            Self::Promax(_) => "promax",
            Self::Oblimin(_) => "oblimin",
            Self::Quartimax => "quartimax",
            Self::Equamax => "equamax",
            Self::Parsimax => "parsimax",
            Self::Cf(_) => "cf",
            Self::Oblimax => "oblimax",
            Self::Bentler => "bentler",
            Self::Entropy => "entropy",
        }
    }

    fn ctitle(self) -> String {
        match self {
            Self::Promax(p) => format!("promax({})", fmt_param(p)),
            Self::Oblimin(g) => format!("oblimin({})", fmt_param(g)),
            Self::Cf(k) => format!("Crawford-Ferguson({})", fmt_param(k)),
            _ => self.name().to_string(),
        }
    }

    fn posts_fmin(self) -> bool {
        !matches!(self, Self::Varimax | Self::Promax(_))
    }
}

fn fmt_param(v: f64) -> String {
    if v.fract() == 0.0 {
        format!("{v:.0}")
    } else {
        let s = format!("{v:.6}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Execute `rotate [, varimax vgpf promax[(#)] oblimin[(#)] quartimin quartimax equamax parsimax
/// cf(#) oblimax bentler entropy orthogonal oblique normalize|horst factors(#) components(#)
/// blanks(#) detail format(...) noloading norotation clear]`.
#[allow(clippy::too_many_lines)]
pub fn exec_rotate(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let cmd = session
        .e_returns()
        .get_macro("cmd")
        .map(str::to_string)
        .unwrap_or_default();
    if !matches!(cmd.as_str(), "factor" | "pca") {
        return Err(SessionError::runtime(
            301,
            "last estimates not found or not rotatable",
        ));
    }

    let (main_raw, opts_raw) = split_options_relocated(rest)?;
    if !main_raw.trim().is_empty() {
        return Err(SessionError::runtime(101, "rotate takes no arguments"));
    }

    let mut clear = false;
    let mut criterion: Option<RotateCriterion> = None;
    let mut class_oblique: Option<bool> = None;
    let mut kaiser = false;
    let mut n_factors_opt: Option<usize> = None;
    let mut gtol = 1e-6f64;
    let mut shown = Shown::default();

    let set_crit =
        |slot: &mut Option<RotateCriterion>, c: RotateCriterion| -> Result<(), SessionError> {
            if slot.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "only one rotation criterion may be specified",
                ));
            }
            *slot = Some(c);
            Ok(())
        };

    for opt in parse_options(&opts_raw)? {
        let n = opt.name.as_str();
        let arg = opt.arg.as_deref().map(str::trim);
        if n == "clear" && opt.arg.is_none() {
            clear = true;
        } else if opt_is(n, "orthogonal", 5) && opt.arg.is_none() {
            if class_oblique == Some(true) {
                return Err(SessionError::runtime(
                    198,
                    "options orthogonal and oblique may not be combined",
                ));
            }
            class_oblique = Some(false);
        } else if opt_is(n, "oblique", 5) && opt.arg.is_none() {
            if class_oblique == Some(false) {
                return Err(SessionError::runtime(
                    198,
                    "options orthogonal and oblique may not be combined",
                ));
            }
            class_oblique = Some(true);
        } else if (opt_is(n, "normalize", 4) || opt_is(n, "horst", 4)) && opt.arg.is_none() {
            kaiser = true;
        } else if (opt_is(n, "factors", 1) && n != "format" && !opt_is(n, "format", 3))
            || opt_is(n, "components", 4)
        {
            let raw = arg.unwrap_or("");
            let v: usize = raw
                .parse()
                .map_err(|_| SessionError::runtime(198, format!("{}({raw}) invalid", opt.name)))?;
            if v == 0 {
                return Err(SessionError::runtime(198, "factors() must be positive"));
            }
            n_factors_opt = Some(v);
        } else if n == "vgpf" && opt.arg.is_none() {
            set_crit(&mut criterion, RotateCriterion::Vgpf)?;
        } else if opt_is(n, "varimax", 1) && opt.arg.is_none() {
            set_crit(&mut criterion, RotateCriterion::Varimax)?;
        } else if opt_is(n, "promax", 1) && !opt_is(n, "parsimax", 5) && !opt_is(n, "protect", 2) {
            let power = match arg {
                None | Some("") => 3.0,
                Some(s) => s
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite() && *v > 1.0)
                    .ok_or_else(|| SessionError::runtime(198, format!("promax({s}) invalid")))?,
            };
            set_crit(&mut criterion, RotateCriterion::Promax(power))?;
        } else if opt_is(n, "oblimin", 6) {
            let gamma = match arg {
                None | Some("") => 0.0,
                Some(s) => s
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| SessionError::runtime(198, format!("oblimin({s}) invalid")))?,
            };
            set_crit(&mut criterion, RotateCriterion::Oblimin(gamma))?;
        } else if opt_is(n, "quartimin", 8) && opt.arg.is_none() {
            set_crit(&mut criterion, RotateCriterion::Oblimin(0.0))?;
        } else if opt_is(n, "quartimax", 8) && opt.arg.is_none() {
            set_crit(&mut criterion, RotateCriterion::Quartimax)?;
        } else if opt_is(n, "equamax", 4) && opt.arg.is_none() {
            set_crit(&mut criterion, RotateCriterion::Equamax)?;
        } else if opt_is(n, "parsimax", 5) && opt.arg.is_none() {
            set_crit(&mut criterion, RotateCriterion::Parsimax)?;
        } else if n == "cf" {
            let s = arg.unwrap_or("");
            let kappa = s
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
                .ok_or_else(|| {
                    SessionError::runtime(198, format!("cf({s}) must be between 0 and 1"))
                })?;
            set_crit(&mut criterion, RotateCriterion::Cf(kappa))?;
        } else if opt_is(n, "oblimax", 6) && opt.arg.is_none() {
            set_crit(&mut criterion, RotateCriterion::Oblimax)?;
        } else if opt_is(n, "bentler", 3) && opt.arg.is_none() {
            set_crit(&mut criterion, RotateCriterion::Bentler)?;
        } else if opt_is(n, "entropy", 4) && opt.arg.is_none() {
            set_crit(&mut criterion, RotateCriterion::Entropy)?;
        } else if opt_is(n, "gtol", 4) {
            if let Some(s) = arg
                && let Ok(v) = s.parse::<f64>()
                && v.is_finite()
                && v > 0.0
            {
                gtol = v;
            }
        } else if opt_is(n, "blanks", 2) {
            shown.blanks = blanks_option(arg)?;
        } else if opt_is(n, "altdivisor", 6) && cmd == "factor" && opt.arg.is_none() {
            shown.by_variables = true;
        } else if opt_is(n, "detail", 3)
            || opt_is(n, "format", 3)
            || opt_is(n, "noloading", 6)
            || opt_is(n, "norotation", 6)
            || opt_is(n, "protect", 2)
            || opt_is(n, "iterate", 4)
            || opt_is(n, "ltol", 4)
            || opt_is(n, "tol", 3)
            || opt_is(n, "init", 4)
            || opt_is(n, "random", 4)
            || opt_is(n, "log", 3)
            || opt_is(n, "nolog", 5)
        {
            // Display or optimizer-control option accepted cleanly.
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    if clear {
        let e = session.e_returns_mut();
        for key in ["r_f", "r_fmin"] {
            e.scalars.remove(key);
        }
        for key in ["r_class", "r_criterion", "r_ctitle", "r_normalization"] {
            e.macros.remove(key);
        }
        for key in ["r_L", "r_T", "r_Phi", "r_Ev"] {
            e.matrices.remove(key);
        }
        return Ok(());
    }

    let crit = criterion.unwrap_or(RotateCriterion::Varimax);
    let oblique = match crit {
        RotateCriterion::Varimax | RotateCriterion::Vgpf => {
            if class_oblique == Some(true) {
                return Err(SessionError::runtime(
                    198,
                    format!("{} is only defined for orthogonal rotations", crit.name()),
                ));
            }
            false
        }
        RotateCriterion::Promax(_) => {
            if class_oblique == Some(false) {
                return Err(SessionError::runtime(
                    198,
                    "promax is only defined for oblique rotations",
                ));
            }
            true
        }
        _ => class_oblique.unwrap_or(false),
    };

    if matches!(session.e_returns().get_scalar("f"), Some(StataScalar::Float(f)) if *f == 0.0) {
        let what = if cmd == "pca" {
            "components"
        } else {
            "factors"
        };
        return Err(SessionError::runtime(321, format!("no {what} retained")));
    }
    let l_orig = session
        .e_returns()
        .get_matrix("L")
        .cloned()
        .ok_or_else(|| SessionError::runtime(301, "loading matrix e(L) not found"))?;
    let p = l_orig.rows;
    let f_avail = l_orig.cols;
    let f = n_factors_opt.unwrap_or(f_avail).min(f_avail);
    if f == 0 {
        return Err(SessionError::runtime(198, "no factors to rotate"));
    }

    // Extract p x f unrotated loading matrix A.
    let mut a_mat = vec![0.0; p * f];
    for i in 0..p {
        for j in 0..f {
            a_mat[i * f + j] = mat_cell(&l_orig, i * f_avail + j);
        }
    }

    // Optional Kaiser (Horst) row normalization.
    let row_norms: Vec<f64> = if kaiser {
        (0..p)
            .map(|i| {
                let h = (0..f).map(|j| a_mat[i * f + j].powi(2)).sum::<f64>().sqrt();
                if h > 1e-12 { h } else { 1.0 }
            })
            .collect()
    } else {
        vec![1.0; p]
    };
    let mut a_work = vec![0.0; p * f];
    for i in 0..p {
        for j in 0..f {
            a_work[i * f + j] = a_mat[i * f + j] / row_norms[i];
        }
    }

    // Compute rotation matrix T (f x f) such that L_rot = A * (T')^{-1} and Phi = T' * T.
    let (mut t_mat, fmin_opt) = if f == 1 {
        let mut id = vec![1.0];
        let fv = crit
            .posts_fmin()
            .then(|| eval_gpf_criterion(&a_work, p, 1, crit).0);
        let _ = &mut id;
        (vec![1.0], fv)
    } else {
        match crit {
            RotateCriterion::Varimax => (varimax_orthogonal(&a_work, p, f), None),
            RotateCriterion::Promax(power) => (promax_oblique(&a_work, p, f, power)?, None),
            other => {
                let (t, fmin) = if oblique {
                    gpf_oblique(&a_work, p, f, other, gtol)?
                } else {
                    gpf_orthogonal(&a_work, p, f, other, gtol)?
                };
                (t, Some(fmin))
            }
        }
    };

    let is_pca = session.e_returns().get_macro("cmd") == Some("pca");
    let pca_ev: Option<Vec<f64>> = if is_pca {
        session.e_returns().get_matrix("Ev").map(|ev_m| {
            (0..f_avail)
                .map(|k| mat_cell(ev_m, k))
                .collect::<Vec<f64>>()
        })
    } else {
        None
    };

    // Apply T to the UNNORMALIZED loading matrix A.
    let m_mat = if oblique {
        let t_tr = transpose(&t_mat, f, f);
        invert_matrix(&t_tr, f)
            .ok_or_else(|| SessionError::runtime(459, "singular rotation matrix"))?
    } else {
        t_mat.clone()
    };
    let mut l_rot = matmul(&a_mat, p, f, &m_mat, f);
    let mut phi_rot = if oblique {
        let tt = transpose(&t_mat, f, f);
        matmul(&tt, f, f, &t_mat, f)
    } else {
        let mut id = vec![0.0; f * f];
        for j in 0..f {
            id[j * f + j] = 1.0;
        }
        id
    };

    // For `pca`, Stata posts `e(r_T) = M` so `L_rot = L_0 * e(r_T)` and rotated component
    // variance is `diag(M' * diag(Ev) * M)`; for `factor`, `e(r_T) = T` and variance is
    // `sum_i (L_rot * Phi)_{ij}^2`.
    let mut r_ev: Vec<f64> = if let Some(ref ev) = pca_ev {
        (0..f)
            .map(|j| {
                (0..f)
                    .map(|k| ev[k] * m_mat[k * f + j].powi(2))
                    .sum::<f64>()
            })
            .collect()
    } else {
        let struct_mat = matmul(&l_rot, p, f, &phi_rot, f);
        (0..f)
            .map(|j| (0..p).map(|i| struct_mat[i * f + j].powi(2)).sum())
            .collect()
    };

    // Sort rotated columns by decreasing variance explained, and canonicalize signs (col sum >= 0).
    let mut perm: Vec<usize> = (0..f).collect();
    perm.sort_by(|&a, &b| r_ev[b].total_cmp(&r_ev[a]));
    let mut l_sorted = vec![0.0; p * f];
    let mut t_sorted = vec![0.0; f * f];
    let mut m_sorted = vec![0.0; f * f];
    let mut ev_sorted = vec![0.0; f];
    for (new_j, &old_j) in perm.iter().enumerate() {
        let sum: f64 = (0..p).map(|i| l_rot[i * f + old_j]).sum();
        let sgn = if sum < 0.0 { -1.0 } else { 1.0 };
        for i in 0..p {
            l_sorted[i * f + new_j] = sgn * l_rot[i * f + old_j];
        }
        for i in 0..f {
            t_sorted[i * f + new_j] = sgn * t_mat[i * f + old_j];
            m_sorted[i * f + new_j] = sgn * m_mat[i * f + old_j];
        }
        ev_sorted[new_j] = r_ev[old_j];
    }
    l_rot = l_sorted;
    t_mat = t_sorted;
    r_ev = ev_sorted;
    if oblique {
        let tt = transpose(&t_mat, f, f);
        phi_rot = matmul(&tt, f, f, &t_mat, f);
        for j in 0..f {
            phi_rot[j * f + j] = 1.0;
        }
    }
    let mut posted_t = if is_pca { m_sorted } else { t_mat };
    if f < f_avail {
        // The other factors stay as they are.
        let cells = |rows: usize| (0..rows).flat_map(|i| (0..f_avail).map(move |j| (i, j)));
        let widened = |square: &[f64]| -> Vec<f64> {
            let cell = |(i, j): (usize, usize)| match i < f && j < f {
                true => square[i * f + j],
                false => f64::from(u8::from(i == j)),
            };
            cells(f_avail).map(cell).collect()
        };
        posted_t = widened(&posted_t);
        phi_rot = widened(&phi_rot);
        let unrotated = |i: usize, j: usize| mat_cell(&l_orig, i * f_avail + j);
        l_rot = cells(p)
            .map(|(i, j)| {
                if j < f {
                    l_rot[i * f + j]
                } else {
                    unrotated(i, j)
                }
            })
            .collect();
        r_ev.extend((f..f_avail).map(|j| match &pca_ev {
            Some(ev) => ev[j],
            None => (0..p).map(|i| unrotated(i, j).powi(2)).sum(),
        }));
    }

    let var_stripes = l_orig.row_stripes.clone();
    let fac_stripes = l_orig.col_stripes.clone();

    let e = session.e_returns_mut();
    e.set_scalar("r_f", StataScalar::Float(f_avail as f64));
    if let Some(fv) = fmin_opt {
        e.set_scalar("r_fmin", StataScalar::Float(fv));
    } else {
        e.scalars.remove("r_fmin");
    }
    e.set_macro("r_class", if oblique { "oblique" } else { "orthogonal" });
    e.set_macro("r_criterion", crit.name());
    e.set_macro("r_ctitle", crit.ctitle());
    e.set_macro("r_normalization", if kaiser { "kaiser" } else { "none" });
    e.set_matrix("r_L", make_finite_matrix(&var_stripes, &fac_stripes, l_rot));
    e.set_matrix(
        "r_T",
        make_finite_matrix(&fac_stripes, &fac_stripes, posted_t),
    );
    e.set_matrix(
        "r_Phi",
        make_finite_matrix(&fac_stripes, &fac_stripes, phi_rot),
    );
    e.set_matrix(
        "r_Ev",
        make_finite_matrix(&plain(["r1".to_string()]), &fac_stripes, r_ev),
    );

    multivariate_tables::show(session, &shown)
}

/// Kaiser pairwise planar varimax orthogonal rotation (returns `f x f` orthogonal `T`).
fn varimax_orthogonal(a: &[f64], p: usize, f: usize) -> Vec<f64> {
    let mut t = vec![0.0; f * f];
    for j in 0..f {
        t[j * f + j] = 1.0;
    }
    let mut l = a.to_vec();
    let pf = p as f64;
    for _sweep in 0..200 {
        let mut max_sin = 0.0f64;
        for c1 in 0..f {
            for c2 in (c1 + 1)..f {
                let mut sum_u = 0.0;
                let mut sum_v = 0.0;
                let mut sum_uv = 0.0;
                let mut sum_u2_v2 = 0.0;
                for i in 0..p {
                    let x = l[i * f + c1];
                    let y = l[i * f + c2];
                    let u = x * x - y * y;
                    let v = 2.0 * x * y;
                    sum_u += u;
                    sum_v += v;
                    sum_uv += u * v;
                    sum_u2_v2 += u * u - v * v;
                }
                let num = 2.0 * (pf * sum_uv - sum_u * sum_v);
                let den = pf * sum_u2_v2 - (sum_u * sum_u - sum_v * sum_v);
                let phi = 0.25 * num.atan2(den);
                let s = phi.sin();
                let c = phi.cos();
                if s.abs() < 1e-13 {
                    continue;
                }
                max_sin = max_sin.max(s.abs());
                for i in 0..p {
                    let x = l[i * f + c1];
                    let y = l[i * f + c2];
                    l[i * f + c1] = c * x + s * y;
                    l[i * f + c2] = -s * x + c * y;
                }
                for i in 0..f {
                    let x = t[i * f + c1];
                    let y = t[i * f + c2];
                    t[i * f + c1] = c * x + s * y;
                    t[i * f + c2] = -s * x + c * y;
                }
            }
        }
        if max_sin < 1e-12 {
            break;
        }
    }
    t
}

/// Hendrickson & White (1964) oblique Promax rotation matching Stata `[MV] rotate`.
fn promax_oblique(a: &[f64], p: usize, f: usize, power: f64) -> Result<Vec<f64>, SessionError> {
    let t_v = varimax_orthogonal(a, p, f);
    let lv = matmul(a, p, f, &t_v, f);
    // Power target P[i, j] = sign(Lv[i, j]) * |Lv[i, j]|^power.
    let p_target: Vec<f64> = lv
        .iter()
        .map(|&v| v.abs().powf(power).copysign(v))
        .collect();
    // Procrustes least squares U = (Lv' Lv)^{-1} Lv' P.
    let lvt = transpose(&lv, p, f);
    let lvt_lv = matmul(&lvt, f, p, &lv, f);
    let lvt_lv_inv = invert_matrix(&lvt_lv, f)
        .ok_or_else(|| SessionError::runtime(459, "singular varimax loading matrix in promax"))?;
    let lvt_p = matmul(&lvt, f, p, &p_target, f);
    let u = matmul(&lvt_lv_inv, f, f, &lvt_p, f);

    // Rescale columns of U by D = diag(sqrt(diag((U' U)^{-1}))) so Phi = T' T has unit diagonal.
    let ut = transpose(&u, f, f);
    let utu = matmul(&ut, f, f, &u, f);
    let q = invert_matrix(&utu, f)
        .ok_or_else(|| SessionError::runtime(459, "singular promax transformation matrix"))?;
    let mut ud = vec![0.0; f * f];
    for i in 0..f {
        for j in 0..f {
            ud[i * f + j] = u[i * f + j] * q[j * f + j].max(1e-15).sqrt();
        }
    }
    let m = matmul(&t_v, f, f, &ud, f);
    let m_inv = invert_matrix(&m, f)
        .ok_or_else(|| SessionError::runtime(459, "singular promax rotation matrix"))?;
    Ok(transpose(&m_inv, f, f))
}

/// Evaluate `(Q(L), dQ/dL)` for Jennrich (2001/2002) GPF criteria matching Stata `[MV] rotate`.
fn eval_gpf_criterion(l: &[f64], p: usize, f: usize, crit: RotateCriterion) -> (f64, Vec<f64>) {
    let pf = p as f64;
    let l2: Vec<f64> = l.iter().map(|&x| x * x).collect();
    let mut g = vec![0.0; p * f];

    match crit {
        RotateCriterion::Vgpf | RotateCriterion::Varimax => {
            let mut col_mean = vec![0.0; f];
            for j in 0..f {
                col_mean[j] = (0..p).map(|i| l2[i * f + j]).sum::<f64>() / pf;
            }
            let mut q = 0.0;
            for i in 0..p {
                for j in 0..f {
                    let d = l2[i * f + j] - col_mean[j];
                    q -= 0.25 * d * d;
                    g[i * f + j] = -l[i * f + j] * d;
                }
            }
            (q, g)
        }
        RotateCriterion::Quartimax => {
            let mut q = 0.0;
            for idx in 0..(p * f) {
                q -= 0.25 * l2[idx] * l2[idx];
                g[idx] = -l[idx] * l2[idx];
            }
            (q, g)
        }
        RotateCriterion::Oblimin(gamma) => oblimin_eval(l, &l2, p, f, gamma / pf),
        RotateCriterion::Equamax => oblimin_eval(l, &l2, p, f, 0.5),
        RotateCriterion::Parsimax => {
            let kappa = if p + f > 2 {
                (f - 1) as f64 / (p + f - 2) as f64
            } else {
                0.0
            };
            cf_eval(l, &l2, p, f, kappa)
        }
        RotateCriterion::Cf(kappa) => cf_eval(l, &l2, p, f, kappa),
        RotateCriterion::Oblimax => {
            let sum_l4: f64 = l2.iter().map(|&v| v * v).sum::<f64>().max(1e-30);
            let sum_l2: f64 = l2.iter().sum::<f64>().max(1e-30);
            let q = -sum_l4.ln() + 2.0 * sum_l2.ln();
            for idx in 0..(p * f) {
                g[idx] = -4.0 * l[idx] * l2[idx] / sum_l4 + 4.0 * l[idx] / sum_l2;
            }
            (q, g)
        }
        RotateCriterion::Bentler => {
            let l2t = transpose(&l2, p, f);
            let m = matmul(&l2t, f, p, &l2, f);
            let diag_m: Vec<f64> = (0..f).map(|j| m[j * f + j].max(1e-30)).collect();
            let log_det_m = log_det_spd(&m, f).unwrap_or(0.0);
            let log_prod_d: f64 = diag_m.iter().map(|d| d.ln()).sum();
            let q = -0.25 * (log_det_m - log_prod_d);
            if let Some(m_inv) = invert_matrix(&m, f) {
                let mut diff = m_inv;
                for j in 0..f {
                    diff[j * f + j] -= 1.0 / diag_m[j];
                }
                let l2_diff = matmul(&l2, p, f, &diff, f);
                for idx in 0..(p * f) {
                    g[idx] = -l[idx] * l2_diff[idx];
                }
            }
            (q, g)
        }
        RotateCriterion::Entropy => {
            let mut q = 0.0;
            for idx in 0..(p * f) {
                let v = l2[idx].max(1e-30);
                q -= 0.5 * v * v.ln();
                g[idx] = -l[idx] * (v.ln() + 1.0);
            }
            (q, g)
        }
        RotateCriterion::Promax(_) => (0.0, g),
    }
}

/// `Q(L) = 0.25 * <L^2, (I - w * 11') L^2 N_f>` where `w = gamma / p` (and `w = 0.5` for equamax).
fn oblimin_eval(l: &[f64], l2: &[f64], p: usize, f: usize, w: f64) -> (f64, Vec<f64>) {
    let mut row_sums = vec![0.0; p];
    let mut col_sums = vec![0.0; f];
    let mut total = 0.0;
    for i in 0..p {
        for j in 0..f {
            let v = l2[i * f + j];
            row_sums[i] += v;
            col_sums[j] += v;
            total += v;
        }
    }
    let mut q = 0.0;
    let mut g = vec![0.0; p * f];
    for i in 0..p {
        for j in 0..f {
            let l2_nf = row_sums[i] - l2[i * f + j];
            let col_nf = total - col_sums[j];
            let x_ij = l2_nf - w * col_nf;
            q += 0.25 * l2[i * f + j] * x_ij;
            g[i * f + j] = l[i * f + j] * x_ij;
        }
    }
    (q, g)
}

/// Crawford–Ferguson `CF(kappa)`:
/// `Q(L) = (1 - kappa)/4 * <L^2, L^2 N_f> + kappa/4 * <L^2, N_p L^2>`.
fn cf_eval(l: &[f64], l2: &[f64], p: usize, f: usize, kappa: f64) -> (f64, Vec<f64>) {
    let mut row_sums = vec![0.0; p];
    let mut col_sums = vec![0.0; f];
    for i in 0..p {
        for j in 0..f {
            let v = l2[i * f + j];
            row_sums[i] += v;
            col_sums[j] += v;
        }
    }
    let mut q = 0.0;
    let mut g = vec![0.0; p * f];
    for i in 0..p {
        for j in 0..f {
            let v = l2[i * f + j];
            let x_ij = (1.0 - kappa) * (row_sums[i] - v) + kappa * (col_sums[j] - v);
            q += 0.25 * v * x_ij;
            g[i * f + j] = l[i * f + j] * x_ij;
        }
    }
    (q, g)
}

/// Jennrich (2001) Orthogonal Gradient Projection Algorithm (GPF).
fn gpf_orthogonal(
    a: &[f64],
    p: usize,
    f: usize,
    crit: RotateCriterion,
    gtol: f64,
) -> Result<(Vec<f64>, f64), SessionError> {
    let at = transpose(a, p, f);
    let mut best_t = vec![0.0; f * f];
    for j in 0..f {
        best_t[j * f + j] = 1.0;
    }
    let mut best_f = f64::INFINITY;

    let starts = [best_t.clone()];
    for init_t in starts {
        let mut t = init_t;
        let mut l = matmul(a, p, f, &t, f);
        let (mut fx, mut gl) = eval_gpf_criterion(&l, p, f, crit);
        let mut alpha = 1.0;
        for _iter in 0..2000 {
            let gt = matmul(&at, f, p, &gl, f);
            let tt = transpose(&t, f, f);
            let m = matmul(&tt, f, f, &gt, f);
            let mut sym = vec![0.0; f * f];
            for i in 0..f {
                for j in 0..f {
                    sym[i * f + j] = 0.5 * (m[i * f + j] + m[j * f + i]);
                }
            }
            let t_sym = matmul(&t, f, f, &sym, f);
            let mut gp = vec![0.0; f * f];
            let mut s_sq = 0.0;
            for idx in 0..(f * f) {
                gp[idx] = gt[idx] - t_sym[idx];
                s_sq += gp[idx] * gp[idx];
            }
            if s_sq.sqrt() < gtol {
                break;
            }
            alpha *= 2.0;
            let mut improved = false;
            for _ls in 0..40 {
                let mut cand = vec![0.0; f * f];
                for idx in 0..(f * f) {
                    cand[idx] = t[idx] - alpha * gp[idx];
                }
                let t_new = polar_orthogonal(&cand, f)?;
                let l_new = matmul(a, p, f, &t_new, f);
                let (f_new, gl_new) = eval_gpf_criterion(&l_new, p, f, crit);
                if f_new < fx - 0.5 * s_sq * alpha {
                    t = t_new;
                    l = l_new;
                    fx = f_new;
                    gl = gl_new;
                    improved = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !improved {
                break;
            }
        }
        let _ = l;
        if fx < best_f {
            best_f = fx;
            best_t = t;
        }
    }
    Ok((best_t, best_f))
}

/// Jennrich (2002) Oblique Gradient Projection Algorithm (GPF).
fn gpf_oblique(
    a: &[f64],
    p: usize,
    f: usize,
    crit: RotateCriterion,
    gtol: f64,
) -> Result<(Vec<f64>, f64), SessionError> {
    let mut id = vec![0.0; f * f];
    for j in 0..f {
        id[j * f + j] = 1.0;
    }
    let starts = [id.clone()];
    let mut best_t = id;
    let mut best_f = f64::INFINITY;

    for init_t in starts {
        let mut t = init_t;
        let Some(t_inv) = invert_matrix(&t, f) else {
            continue;
        };
        let mut t_inv = t_inv;
        let mut m = transpose(&t_inv, f, f);
        let mut l = matmul(a, p, f, &m, f);
        let (mut fx, mut gl) = eval_gpf_criterion(&l, p, f, crit);
        let mut alpha = 1.0;

        for _iter in 0..2000 {
            // G_T = -(L' * G_L * T^{-1})'
            let lt = transpose(&l, p, f);
            let lt_gl = matmul(&lt, f, p, &gl, f);
            let prod = matmul(&lt_gl, f, f, &t_inv, f);
            let mut gt = transpose(&prod, f, f);
            for v in &mut gt {
                *v = -*v;
            }
            // Project onto oblique manifold: Gp = G_T - T * diag(diag(T' G_T)).
            let mut gp = vec![0.0; f * f];
            let mut s_sq = 0.0;
            for j in 0..f {
                let mut dot = 0.0;
                for i in 0..f {
                    dot += t[i * f + j] * gt[i * f + j];
                }
                for i in 0..f {
                    let g_ij = gt[i * f + j] - t[i * f + j] * dot;
                    gp[i * f + j] = g_ij;
                    s_sq += g_ij * g_ij;
                }
            }
            if s_sq.sqrt() < gtol {
                break;
            }
            alpha *= 2.0;
            let mut improved = false;
            for _ls in 0..40 {
                let mut t_new = vec![0.0; f * f];
                for j in 0..f {
                    let mut norm2 = 0.0;
                    for i in 0..f {
                        let v = t[i * f + j] - alpha * gp[i * f + j];
                        t_new[i * f + j] = v;
                        norm2 += v * v;
                    }
                    let norm = norm2.sqrt();
                    if norm < 1e-12 {
                        break;
                    }
                    for i in 0..f {
                        t_new[i * f + j] /= norm;
                    }
                }
                if let Some(ti_new) = invert_matrix(&t_new, f) {
                    let m_new = transpose(&ti_new, f, f);
                    let l_new = matmul(a, p, f, &m_new, f);
                    let (f_new, gl_new) = eval_gpf_criterion(&l_new, p, f, crit);
                    if f_new.is_finite() && f_new < fx - 0.5 * s_sq * alpha {
                        t = t_new;
                        t_inv = ti_new;
                        m = m_new;
                        l = l_new;
                        fx = f_new;
                        gl = gl_new;
                        improved = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if !improved {
                break;
            }
        }
        let _ = m;
        if fx < best_f {
            best_f = fx;
            best_t = t;
        }
    }
    Ok((best_t, best_f))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The eigenvalues, eigenvectors and the gradient `sum of (1 - t_m) w_im^2` at `u`
    fn at(corr: &[f64], u: &[f64], p: usize, f: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let scaled: Vec<f64> = (0..p * p)
            .map(|at| corr[at] * (-0.5 * (u[at / p] + u[at % p])).exp())
            .collect();
        let (theta, w) = factor_eigen(&scaled, p).unwrap();
        let first = theta[..f].iter().take_while(|&&t| t > 1.0).count();
        let gradient = (0..p)
            .map(|i| {
                (first..p)
                    .map(|m| (1.0 - theta[m]) * w[i * p + m].powi(2))
                    .sum()
            })
            .collect();
        (theta, w, gradient)
    }

    #[test]
    fn exact_hessian_agrees_with_differences_of_the_gradient() {
        for (p, f) in [(3, 1), (6, 2), (11, 4), (12, 1), (20, 3)] {
            let load = |i: usize, c: usize| ((i * 7 + c * 5 + 3) % 11) as f64 / 11.0 - 0.3;
            let mut corr = vec![0.0; p * p];
            for i in 0..p {
                for j in 0..p {
                    let common: f64 = (0..f).map(|c| load(i, c) * load(j, c)).sum();
                    let noise = 0.05 * ((i * j + i + j) as f64).sin();
                    corr[i * p + j] = if i == j { 1.0 } else { 0.8 * common + noise };
                }
            }
            let u: Vec<f64> = (0..p).map(|i| -0.3 - 0.2 * (i % 5) as f64).collect();
            let (theta, w, _) = at(&corr, &u, p, f);
            let exact = discrepancy_hessian(&theta, &w, p, f).unwrap();
            let largest = exact.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
            for j in 0..p {
                let shifted = |by: f64| {
                    let mut u = u.clone();
                    u[j] += by;
                    at(&corr, &u, p, f).2
                };
                let (up, down) = (shifted(1e-5), shifted(-1e-5));
                for i in 0..p {
                    let slope = (up[i] - down[i]) / 2e-5;
                    let error = (exact[i * p + j] - slope).abs();
                    assert!(error < 1e-6 * largest, "{p} {f} {i} {j}: {error}");
                }
            }
        }
    }

    #[test]
    fn equal_eigenvalues_beside_the_last_factor_have_no_hessian() {
        let identity: Vec<f64> = (0..9).map(|at| f64::from(at % 4 == 0)).collect();
        assert!(discrepancy_hessian(&[2.0, 2.0, 0.5], &identity, 3, 1).is_none());
        assert!(discrepancy_hessian(&[2.0, 1.5, 0.5], &identity, 3, 1).is_some());
        // Without an eigenvalue above 1 there is no factor.
        assert!(discrepancy_hessian(&[1.0, 1.0, 1.0], &identity, 3, 1).is_some());
        assert!(discrepancy_hessian(&[3.0, 2.0, 1.5], &identity, 3, 3).is_none());
    }
}
