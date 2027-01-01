//! `pca varlist [if] [in] [, components(#) mineigen(#) correlation covariance]`: principal
//! components, and `predict newvarlist, score` after it.
//!
//! Black-box Stata 19.5: observations with a missing value in any variable are dropped
//! casewise, then a variable that is constant over that sample is dropped (`r(102)` when fewer
//! than two remain); `e(C)` is the correlation matrix (or, under `covariance`, the covariance
//! matrix with an `n - 1` divisor), `e(trace)` its trace, `e(Ev)` every eigenvalue
//! (descending; one below `1e-8` times the largest is posted as exactly `0`), `e(L)` the
//! unit-length eigenvectors of the retained components with each column's sign chosen so its
//! elements sum to a positive number (an exact tie, such as the `(1, -1)/sqrt(2)` direction of
//! every two-variable fit, keeps the orientation of a cyclic Jacobi solver whose rotation
//! angle carries the sign of a zero `theta`: `(-, +)` for a negative correlation, `(+, -)` for
//! a positive one). `e(f)` counts the eigenvalues at least `mineigen(#)` (default `1e-5` in
//! either metric; `r(125)` when negative, `r(121)` when not a number), capped by
//! `components(#)` (`r(125)` outside `1..=k`, `r(126)` when fractional); with no retained
//! component there is no `e(L)` and `predict` is `r(321)`. `e(rho)` is the retained share of
//! `e(trace)`. Correlation scores standardize each variable with the estimation-sample mean
//! and standard deviation (`n - 1` divisor); covariance scores (no `e(sds)` is posted) use the
//! raw values. Scores are produced for every selected observation without missing values.

use std::collections::BTreeMap;

use faer::Mat;
use rustata_mata::rotations;

use crate::commands::{
    eval_row_mask, extract_if_in, parse_options, resolve_varlist, split_options_relocated,
};
use crate::dataset::{ColumnData, StataNum, StataStorageType, StataValue, StataVariable};
use crate::estimation::factor::FittedDesignSpec;
use crate::estimation::multivariate_tables::{self, Shown, blanks_option};
use crate::estimation::result::{DisplayOptions, EstimationResult, PredictionLink};
use crate::estimation::sample::{SampleRoleSpec, build_estimation_sample};
use crate::session::{
    MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

fn matrix(
    rows: &[(String, String)],
    cols: &[(String, String)],
    values: impl IntoIterator<Item = f64>,
) -> StataMatrix {
    StataMatrix {
        rows: rows.len(),
        cols: cols.len(),
        row_stripes: rows.to_vec(),
        col_stripes: cols.to_vec(),
        values: values.into_iter().map(MatrixCell::Finite).collect(),
        notes: Default::default(),
    }
}

fn plain(names: impl IntoIterator<Item = String>) -> Vec<(String, String)> {
    names.into_iter().map(|n| (String::new(), n)).collect()
}

/// Execute `pca`.
pub fn exec_pca(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options_relocated(rest)?;
    let main_raw = main_raw.as_ref();
    let opts_raw = opts_raw.as_ref();
    if main_raw.trim().is_empty() {
        return multivariate_tables::replay(session, "pca", opts_raw);
    }
    let mut shown = Shown::default();
    let mut components: Option<usize> = None;
    // Black-box Stata 19.5: the default minimum eigenvalue is an absolute `1e-5` in both the
    // correlation and the covariance metric.
    let mut mineigen = 1e-5;
    let mut metric_cov: Option<bool> = None;
    for opt in parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        let abbrev = |full: &str, min: usize| lower.len() >= min && full.starts_with(&lower);
        if abbrev("components", 4) {
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            let value: f64 = arg
                .parse()
                .map_err(|_| SessionError::syntax(format!("components({arg}) invalid")))?;
            if value.fract() != 0.0 {
                return Err(SessionError::runtime(
                    126,
                    format!("components({arg}): may not use noninteger"),
                ));
            }
            if value < 1.0 {
                return Err(SessionError::runtime(
                    125,
                    format!("components({arg}) must be at least 1"),
                ));
            }
            components = Some(value as usize);
        } else if abbrev("mineigen", 4) {
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            let value: f64 = arg
                .parse()
                .ok()
                .filter(|v: &f64| v.is_finite())
                .ok_or_else(|| {
                    SessionError::runtime(121, format!("mineigen({arg}): invalid numlist"))
                })?;
            if value < 0.0 {
                return Err(SessionError::runtime(
                    125,
                    format!("mineigen({arg}) must be nonnegative"),
                ));
            }
            mineigen = value;
        } else if abbrev("covariance", 3) && opt.arg.is_none() {
            if metric_cov.is_some() {
                return Err(SessionError::option_not_allowed(&opt.name));
            }
            metric_cov = Some(true);
        } else if abbrev("correlation", 3) && opt.arg.is_none() {
            if metric_cov.is_some() {
                return Err(SessionError::option_not_allowed(&opt.name));
            }
            metric_cov = Some(false);
        } else if abbrev("blanks", 2) {
            shown.blanks = blanks_option(opt.arg.as_deref())?;
        } else if ["vce", "level", "novce", "means", "tol", "ignore"]
            .iter()
            .any(|known| abbrev(known, known.len().min(3)))
        {
            return Err(SessionError::not_implemented(format!(
                "pca option {}",
                opt.name
            )));
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let covariance = metric_cov.unwrap_or(false);
    let (varlist_raw, if_expr, in_range) = extract_if_in(main_raw)?;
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
            weight: None,
        },
    )?;
    let rows = sample.kept_rows().to_vec();
    let n = rows.len();
    if n < 2 {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }
    let ds = session.dataset();
    let mut data: Vec<Vec<f64>> = Vec::with_capacity(all_vars.len());
    for name in &all_vars {
        let var = ds
            .variable(name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?;
        data.push(
            rows.iter()
                .map(|&r| match var.data().get_num(r) {
                    Some(StataNum::Finite(x)) => x,
                    _ => f64::NAN,
                })
                .collect(),
        );
    }
    let nf = n as f64;
    // A variable constant over the estimation sample is dropped (Stata notes it and goes on).
    let mut vars: Vec<String> = Vec::with_capacity(all_vars.len());
    let mut kept: Vec<Vec<f64>> = Vec::with_capacity(all_vars.len());
    for (name, column) in all_vars.iter().zip(data) {
        let first = column[0];
        if column.iter().any(|&x| x != first) {
            vars.push(name.clone());
            kept.push(column);
        } else if session.output_enabled() {
            session.write_output_line(&format!("({name} dropped because of zero variance)"));
        }
    }
    let data = kept;
    let k = vars.len();
    if k < 2 {
        return Err(SessionError::runtime(102, "too few variables specified"));
    }
    if components.is_some_and(|c| c > k) {
        return Err(SessionError::runtime(
            125,
            format!("components() must be between 1 and {k}"),
        ));
    }
    let means: Vec<f64> = data.iter().map(|c| c.iter().sum::<f64>() / nf).collect();
    let dev: Vec<Vec<f64>> = data
        .iter()
        .zip(&means)
        .map(|(c, m)| c.iter().map(|x| x - m).collect())
        .collect();
    let ss: Vec<f64> = dev.iter().map(|d| d.iter().map(|x| x * x).sum()).collect();
    let sds: Vec<f64> = ss.iter().map(|s| (s / (nf - 1.0)).sqrt()).collect();
    // `e(C)` is the correlation matrix, or under `covariance` the covariance matrix (`n - 1`
    // divisor) whose trace is the total variance.
    let mut corr = vec![0.0; k * k];
    for i in 0..k {
        corr[i * k + i] = if covariance { ss[i] / (nf - 1.0) } else { 1.0 };
        for j in 0..i {
            let cross: f64 = dev[i].iter().zip(&dev[j]).map(|(a, b)| a * b).sum();
            let r = if covariance {
                cross / (nf - 1.0)
            } else {
                cross / (ss[i] * ss[j]).sqrt()
            };
            corr[i * k + j] = r;
            corr[j * k + i] = r;
        }
    }
    let (mut eigenvalues, loadings) = jacobi_eigen(&corr, k)?;
    // Black-box Stata 19.5: an eigenvalue below `1e-8` times the largest one is posted as
    // exactly `0`; a component is retained when its eigenvalue is at least `mineigen(#)`
    // (default `1e-5`), and `components(#)` only caps that count.
    let trace: f64 = if covariance {
        (0..k).map(|i| corr[i * k + i]).sum()
    } else {
        k as f64
    };
    let zero_tol = eigenvalues.first().copied().unwrap_or(0.0).abs() * 1e-8;
    for ev in &mut eigenvalues {
        if ev.abs() < zero_tol {
            *ev = 0.0;
        }
    }
    let eligible = eigenvalues.iter().filter(|&&ev| ev >= mineigen).count();
    let f = components.unwrap_or(k).min(eligible);
    let retained: f64 = eigenvalues[..f].iter().sum();

    // The variance of each variable that the retained components leave. Stata 19.5 posts zero for
    // the smallest, in any unit of the variables: 5.5e-7 is zero and 2.2e-6 is not.
    let unexplained: Vec<f64> = (0..k)
        .map(|i| {
            let all = corr[i * k + i];
            let left = (0..f)
                .map(|c| eigenvalues[c] * loadings[i * k + c].powi(2))
                .fold(all, |left, taken| left - taken);
            if f == k || left.abs() < 1e-6 {
                0.0
            } else {
                left
            }
        })
        .collect();

    let var_stripes = plain(vars.iter().cloned());
    let comp_names: Vec<String> = (1..=f).map(|c| format!("Comp{c}")).collect();
    let mut extra = BTreeMap::new();
    // No retained component leaves no loading matrix to post (`predict` then fails).
    if f > 0 {
        extra.insert(
            "L".to_string(),
            matrix(
                &var_stripes,
                &plain(comp_names.iter().cloned()),
                (0..k)
                    .flat_map(|i| (0..f).map(move |c| (i, c)))
                    .map(|(i, c)| loadings[i * k + c]),
            ),
        );
    }
    if f > 0 {
        extra.insert(
            "Psi".to_string(),
            matrix(
                &plain(["Unexplained".to_string()]),
                &var_stripes,
                unexplained,
            ),
        );
    }
    extra.insert(
        "Ev".to_string(),
        matrix(
            &plain(["r1".to_string()]),
            &(1..=k)
                .map(|c| ("Eigenvalues".to_string(), format!("Comp{c}")))
                .collect::<Vec<_>>(),
            eigenvalues.iter().copied(),
        ),
    );
    extra.insert(
        "C".to_string(),
        matrix(&var_stripes, &var_stripes, corr.iter().copied()),
    );
    extra.insert(
        "means".to_string(),
        matrix(
            &plain(["mean".to_string()]),
            &var_stripes,
            means.iter().copied(),
        ),
    );
    // The covariance metric leaves the variables unstandardized and posts no `e(sds)`.
    if !covariance {
        extra.insert(
            "sds".to_string(),
            matrix(
                &plain(["sd".to_string()]),
                &var_stripes,
                sds.iter().copied(),
            ),
        );
    }

    let mut scalars = BTreeMap::new();
    scalars.insert("N".to_string(), StataScalar::Float(nf));
    scalars.insert("f".to_string(), StataScalar::Float(f as f64));
    scalars.insert("rho".to_string(), StataScalar::Float(retained / trace));
    scalars.insert("trace".to_string(), StataScalar::Float(trace));
    let mut macros = BTreeMap::new();
    for (key, val) in [
        ("cmd", "pca"),
        ("title", "Principal components"),
        ("predict", "pca_p"),
    ] {
        macros.insert(key.to_string(), val.to_string());
    }
    let ctype = if covariance {
        "covariance"
    } else {
        "correlation"
    };
    macros.insert("Ctype".to_string(), ctype.to_string());
    macros.insert("varlist".to_string(), vars.join(" "));

    let result = EstimationResult {
        cmd: "pca".to_string(),
        depvar: String::new(),
        title: "Principal components".to_string(),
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
    // `pca` posts neither `e(b)` nor `e(V)`.
    let e = session.e_returns_mut();
    e.matrices.remove("b");
    e.matrices.remove("V");
    multivariate_tables::show(session, &shown)
}

/// `predict [type] newvarlist [if] [in] [, score norotated]` after `pca`.
pub fn predict_pca(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options_relocated(rest)?;
    let main_raw = main_raw.as_ref();
    let opts_raw = opts_raw.as_ref();
    let mut norotated = false;
    for opt in parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        if lower.len() >= 2 && "score".starts_with(&lower) && opt.arg.is_none() {
            // default
        } else if lower.len() >= 5 && "norotated".starts_with(&lower) && opt.arg.is_none() {
            norotated = true;
        } else {
            return Err(SessionError::not_implemented(format!(
                "predict option {} after pca",
                opt.name
            )));
        }
    }
    // Black-box Stata 19.5: a leading `if`, `in`, `using` or `with` leaves no new variable list.
    let first_word = main_raw.split_whitespace().next().unwrap_or("");
    if main_raw.trim().is_empty() || matches!(first_word, "if" | "in" | "using" | "with") {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let (head, if_expr, in_range) = extract_if_in(main_raw)?;
    let f = est
        .scalars
        .get("f")
        .and_then(|s| match s {
            StataScalar::Float(v) => Some(*v as usize),
            _ => None,
        })
        .unwrap_or(0);
    if f == 0 {
        return Err(SessionError::runtime(
            321,
            "requested action not valid after most recent estimation command",
        ));
    }
    let lookup = |name: &str| {
        est.extra_matrices
            .get(name)
            .cloned()
            .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))
    };
    let l_unrot = lookup("L")?;
    let r_l_opt = if !norotated {
        session
            .e_returns()
            .get_matrix("r_L")
            .cloned()
            .or_else(|| est.extra_matrices.get("r_L").cloned())
    } else {
        None
    };
    let is_oblique = !norotated && session.e_returns().get_macro("r_class") == Some("oblique");
    let r_t_opt = if is_oblique {
        session
            .e_returns()
            .get_matrix("r_T")
            .cloned()
            .or_else(|| est.extra_matrices.get("r_T").cloned())
    } else {
        None
    };
    let l = if let Some(rl) = r_l_opt {
        let rf = rl.cols;
        if let Some(rt) = r_t_opt
            && rt.rows == rf
            && rt.cols == rf
            && rf > 0
            && rf <= l_unrot.cols
        {
            // Stata PCA oblique scoring coefficients: `L_0[., 1..rf] * inv(r_T')`.
            let t_tr = Mat::<f64>::from_fn(rf, rf, |r, c| match rt.values[c * rf + r] {
                MatrixCell::Finite(v) => v,
                MatrixCell::Missing(_) => 0.0,
            });
            let eye = Mat::<f64>::identity(rf, rf);
            let inv_t_tr = rustata_mata::dense::solve(t_tr.as_ref(), eye.as_ref());
            let p = l_unrot.rows;
            let mut vals = Vec::with_capacity(p * rf);
            for i in 0..p {
                for j in 0..rf {
                    let mut acc = 0.0;
                    for k in 0..rf {
                        let lv = match l_unrot.values[i * l_unrot.cols + k] {
                            MatrixCell::Finite(v) => v,
                            MatrixCell::Missing(_) => f64::NAN,
                        };
                        acc += lv * inv_t_tr[(k, j)];
                    }
                    vals.push(if acc.is_finite() {
                        MatrixCell::Finite(acc)
                    } else {
                        MatrixCell::Missing(StataMissing::Dot)
                    });
                }
            }
            StataMatrix {
                rows: p,
                cols: rf,
                row_stripes: rl.row_stripes,
                col_stripes: rl.col_stripes,
                values: vals,
                notes: Default::default(),
            }
        } else {
            rl
        }
    } else {
        l_unrot
    };
    // Component count matches the active loading matrix (narrower after partial `rotate, comp(#)`).
    let f = l.cols;
    if f == 0 {
        return Err(SessionError::runtime(
            321,
            "requested action not valid after most recent estimation command",
        ));
    }
    let means = lookup("means")?;
    // Under `covariance` there is no `e(sds)`: scores are the raw variables times the loadings.
    let covariance = est.macros.get("Ctype").is_some_and(|c| c == "covariance");
    let sds = if covariance {
        None
    } else {
        Some(lookup("sds")?)
    };
    let targets = parse_score_targets(session, &head, f)?;
    if targets.is_empty() {
        return Ok(());
    }
    let cell = |m: &StataMatrix, idx: usize| match m.values[idx] {
        MatrixCell::Finite(v) => v,
        MatrixCell::Missing(_) => f64::NAN,
    };
    let vars: Vec<String> = l.row_stripes.iter().map(|(_, n)| n.clone()).collect();
    let n_obs = session.dataset().n_obs();
    let mask = if n_obs == 0 {
        Vec::new()
    } else {
        eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?
    };
    let ds = session.dataset();
    let mut columns = Vec::with_capacity(vars.len());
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
    let mut z = vec![0.0; vars.len()];
    for (row, &selected) in mask.iter().enumerate().take(n_obs) {
        let complete = selected
            && columns
                .iter()
                .enumerate()
                .all(|(j, var)| match var.data().get_num(row) {
                    Some(StataNum::Finite(x)) => {
                        z[j] = match &sds {
                            Some(sds) => (x - cell(&means, j)) / cell(sds, j),
                            None => x,
                        };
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
                .map(|(j, zj)| zj * cell(&l, j * l.cols + c))
                .sum();
            col.set_value(row, StataValue::Numeric(StataNum::from_f64(score)))?;
        }
    }
    for (c, ((name, _), col)) in targets.iter().zip(out).enumerate() {
        let mut var = StataVariable::new(name.as_str(), col);
        var.label = Some(format!("Scores for component {}", c + 1));
        session.dataset_mut().add_variable(var)?;
    }
    if missing > 0 {
        session.write_output_line(&format!(
            "({missing} missing value{} generated)",
            if missing == 1 { "" } else { "s" }
        ));
    }
    Ok(())
}

/// Parse the `[type] newvar [[type] newvar ...]` list of `predict` after `pca` into the
/// destinations of the first `f` component scores.
///
/// Black-box Stata 19.5: a storage type applies only to the name right after it (omitted types
/// fall back to `session.default_numeric_type()` from `set type`), a type with no name after it is
/// ignored, a string type
/// before a name is `r(109)`, a parenthesized list is `r(198)`, `stub*` names `stub1..stubf`,
/// `_all`/`_skip` are `r(101)`, a reserved or malformed name is `r(198)`, an existing or
/// repeated name is `r(110)`, and names past the `f` retained components are ignored. Every
/// name is checked before any variable is created.
pub(crate) fn parse_score_targets(
    session: &StataSession,
    head: &str,
    f: usize,
) -> Result<Vec<(String, StataStorageType)>, SessionError> {
    if head.contains('(') || head.contains(')') {
        return Err(SessionError::syntax("invalid syntax"));
    }
    let mut targets: Vec<(String, StataStorageType)> = Vec::new();
    let mut pending: Option<Option<StataStorageType>> = None;
    for token in head.split_whitespace() {
        if let Some(ty) = score_type_keyword(token) {
            pending = Some(ty);
            continue;
        }
        let storage = match pending.take() {
            None => session.default_numeric_type(),
            Some(Some(ty)) => ty,
            Some(None) => return Err(SessionError::runtime(109, "type mismatch")),
        };
        let names: Vec<String> = match token.strip_suffix('*') {
            Some(stub) => (1..=f).map(|c| format!("{stub}{c}")).collect(),
            None => vec![token.to_string()],
        };
        for name in names {
            if matches!(name.as_str(), "_all" | "_skip") {
                return Err(SessionError::runtime(101, format!("{name} not allowed")));
            }
            if !crate::commands::is_valid_stata_varname(&name) {
                return Err(SessionError::syntax(format!("{name} invalid name")));
            }
            if session.dataset().variable(&name).is_some()
                || targets.iter().any(|(t, _)| *t == name)
            {
                return Err(SessionError::runtime(
                    110,
                    format!("variable {name} already defined"),
                ));
            }
            targets.push((name, storage));
        }
    }
    targets.truncate(f);
    Ok(targets)
}

/// A storage-type keyword in a `pca` score list: `Some(Some(numeric type))`, `Some(None)` for a
/// string type (`strL`, `str1`..`str2045`), `None` for anything else.
fn score_type_keyword(token: &str) -> Option<Option<StataStorageType>> {
    match token {
        "byte" => Some(Some(StataStorageType::Byte)),
        "int" => Some(Some(StataStorageType::Int)),
        "long" => Some(Some(StataStorageType::Long)),
        "float" => Some(Some(StataStorageType::Float)),
        "double" => Some(Some(StataStorageType::Double)),
        "strL" => Some(None),
        _ => {
            let digits = token.strip_prefix("str")?;
            let width: u32 = digits.parse().ok()?;
            (!digits.starts_with('0')
                && digits.bytes().all(|b| b.is_ascii_digit())
                && (1..=2045).contains(&width))
            .then_some(None)
        }
    }
}

/// Eigen decomposition of the symmetric `k x k` matrix `a` (row-major) by cyclic Jacobi
/// rotations, eigenvalues descending, each eigenvector's sign chosen so its elements sum to a
/// positive number (an exact zero sum keeps the solver's orientation).
///
/// The rotation for pivot `(p, q)` uses `theta = (a_qq - a_pp) / (2 a_pq)` and
/// `t = sign(theta) / (|theta| + sqrt(theta^2 + 1))` with the sign of a signed zero honoured,
/// which reproduces Stata 19.5's orientation of an exactly tied direction (two variables:
/// `(-, +)/sqrt(2)` as the first component of a negative correlation, `(+, -)/sqrt(2)` as the
/// second component of a positive one).
pub(crate) fn jacobi_eigen(a: &[f64], k: usize) -> Result<(Vec<f64>, Vec<f64>), SessionError> {
    // Stored by column, as `rotations` wants it. `a` may be asymmetric in the last digit.
    let mut m: Vec<f64> = (0..k * k).map(|at| a[at % k * k + at / k]).collect();
    let (converged, v) = rotations::make_diagonal(&mut m, k);
    if !converged {
        let off: f64 = (0..k)
            .flat_map(|p| ((p + 1)..k).map(move |q| (p, q)))
            .map(|(p, q)| m[q * k + p].abs())
            .sum();
        if !off.is_finite() || off > 1e-10 {
            return Err(SessionError::runtime(
                430,
                "pca: eigen decomposition failed to converge",
            ));
        }
    }
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&i, &j| m[j * k + j].total_cmp(&m[i * k + i]));
    let eigenvalues: Vec<f64> = order.iter().map(|&i| m[i * k + i]).collect();
    let mut loadings = vec![0.0; k * k]; // row-major k x k, column c = component c+1
    for (c, &src) in order.iter().enumerate() {
        let vector = &v[src * k..(src + 1) * k];
        let sum: f64 = vector.iter().sum();
        let sign = if sum < 0.0 { -1.0 } else { 1.0 };
        for (i, cell) in vector.iter().enumerate() {
            loadings[i * k + c] = sign * cell;
        }
    }
    Ok((eigenvalues, loadings))
}
