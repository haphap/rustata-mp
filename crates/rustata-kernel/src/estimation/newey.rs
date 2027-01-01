//! Pure-Rust `newey`: OLS with Newey–West HAC standard errors, black-box verified
//! against StataNow/SE 19.5.
//!
//! `newey depvar [indepvars] [if] [in] [aw], lag(#) [noconstant force level(#)]` on `tsset` /
//! `xtset` data. `V = N/(N-k) (X'WX)^{-1} Omega (X'WX)^{-1}` with the Bartlett-weighted long-run
//! score sum `Omega` (`lag(0)` is the White sandwich). Black-box Stata 19.5 sample-time checks,
//! on the distinct time values of the sample pooled over panels:
//! - any `lag()`, even with `force`: time values on a grid coarser than `delta` (the greatest
//!   common divisor of their differences exceeds `delta`, e.g. `tsset t` with `t = 2, 4, ...`)
//!   are `_rc = 198`;
//! - `lag() > 0` without `force`: unequal differences (gaps) or repeated values (several
//!   `xtset` panels sharing times) are `_rc = 198`;
//! - `lag() > 0`, even with `force`: every lag `j = 1..lag` needs at least two observations
//!   whose within-panel lag `j` is in the sample (`_rc = 2000` with none, e.g. interleaved
//!   panels `xtset g t` with `g = mod(_n,2)`, `t = _n`; `_rc = 2001` with one). A pair is a
//!   lag `j` pair only when its times differ by exactly `j * delta`: on `t = 1, 6, 8, 11` with
//!   `delta(2)` only `(6, 8)` is (`_rc = 2001` for `lag(1) force`), and a `delta(2)` grid
//!   crossing zero (`t = -1, 1, 3`) keeps both lag-1 pairs.
//!
//! `[fw]` / `[pw]` / `[iw]` are `_rc = 101`; `lag()` is required (`_rc = 198`).

use std::collections::BTreeMap;

use crate::commands::split_options;
use crate::dataset::ts_ops::with_ts_columns;
use crate::estimation::hac::LagPairs;
use crate::estimation::ivregress::ts_layout_for;
use crate::estimation::ml_common::{
    ModelDataSpec, abbrev, build_model_data, cross, cross_vec, embed, f_tail, gather_x, invert_sym,
    matmul, put, put_macros, put_weight_macros, screen_collinear, sym_invsym_pivoted, wald,
};
use crate::estimation::result::{EstimationResult, PredictionLink, replay_table};
use crate::estimation::sample::WeightKind;
use crate::runtime::ado_loader::split_option_tokens;
use crate::session::{SessionError, StataSession};

/// Execute `newey depvar [indepvars] [if] [in] [weight], lag(#) [options]`.
pub fn exec_newey(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    crate::estimation::fixreg_bridge::with_interrupt_rollback(session, |session| {
        with_ts_columns(session, true, |session| exec_newey_inner(session, rest))
    })
}

#[allow(clippy::too_many_lines)]
fn exec_newey_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    if let Some(done) = replay_table(session, "newey", main_raw, opts_raw) {
        return done;
    }
    let mut lag: Option<usize> = None;
    let mut noconstant = false;
    let mut force = false;
    let mut level = crate::estimation::result::DEFAULT_CONFIDENCE_LEVEL;
    for opt in split_option_tokens(opts_raw) {
        let lower = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref();
        if lower == "lag" && arg.is_some() {
            let raw = arg.unwrap_or("").trim();
            let v: f64 = raw
                .parse()
                .map_err(|_| SessionError::syntax(format!("lag({raw}) invalid")))?;
            if v < 0.0 || v.fract() != 0.0 {
                return Err(SessionError::syntax(format!("lag({raw}) invalid")));
            }
            lag = Some(v as usize);
        } else if abbrev(&lower, "noconstant", 3) {
            noconstant = true;
        } else if lower == "force" {
            force = true;
        } else if crate::estimation::result::is_level_option(&lower) {
            level = crate::estimation::result::parse_level_option(arg)?;
        } else if crate::estimation::result::is_table_option(&lower, arg.is_some()) {
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let Some(lag) = lag else {
        return Err(SessionError::runtime(198, "option lag() required"));
    };
    if session.dataset().ts_var().is_none() {
        return Err(SessionError::runtime(
            111,
            "time variable not set, use tsset varname ...",
        ));
    }
    let mut md = build_model_data(
        session,
        main_raw,
        &ModelDataSpec {
            eq_is_depvar: false,
            include_constant: !noconstant,
            extra_numeric: &[],
            extra_any: &[],
            allowed_weights: &[WeightKind::Analytic],
            deferred_weights: &[],
            has_depvar: true,
        },
    )?;
    let n = md.sample.n_kept();
    let rows: Vec<usize> = (0..n).collect();
    let (panel, times, delta) = ts_layout_for(session, &md.sample)?;
    check_sample_times(&times, delta, lag, force)?;
    let cols = screen_collinear(&mut md.expanded, &rows, &md.w, false);
    let k = cols.len();
    let k_total = md.expanded.spec.n_cols();
    let cons_col = md.expanded.spec.include_constant.then(|| k_total - 1);
    let cons_pos = cols.iter().position(|&c| Some(c) == cons_col);
    let x = gather_x(&md.expanded, &rows, &cols);
    let w = md.w.clone();
    let y = md.y.clone();
    let sxx = cross(&x, &x, &w, n, k, k);
    let sxx_inv =
        invert_sym(&sxx, k).ok_or_else(|| SessionError::runtime(430, "X'X is singular"))?;
    let sxy = cross_vec(&x, &y, &w, n, k);
    let b: Vec<f64> = (0..k)
        .map(|a| (0..k).map(|c| sxx_inv[a * k + c] * sxy[c]).sum())
        .collect();
    let u: Vec<f64> = (0..n)
        .map(|i| y[i] - (0..k).map(|a| x[i * k + a] * b[a]).sum::<f64>())
        .collect();
    let pairs = LagPairs::new(&panel, &times, delta, lag);
    check_lag_pairs(&pairs, lag)?;
    let mut h = vec![0.0; n * k];
    for i in 0..n {
        for a in 0..k {
            h[i * k + a] = w[i] * u[i] * x[i * k + a];
        }
    }
    let omega = pairs.sum(&h, k, "bartlett", lag);
    let nf = n as f64;
    let mut v = matmul(&matmul(&sxx_inv, &omega, k, k, k), &sxx_inv, k, k, k);
    let factor = nf / (nf - k as f64);
    for e in &mut v {
        *e *= factor;
    }
    let slope_idx: Vec<usize> = (0..k).filter(|&a| Some(a) != cons_pos).collect();
    let (chi2, df_m) = wald(&b, &v, k, &slope_idx);
    let df_m = df_m as f64;
    let df_r = nf - k as f64;
    let f = chi2 / df_m;

    let (_, v_rank) = sym_invsym_pivoted(&v, k);
    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", nf);
    put(&mut scalars, "df_m", df_m);
    put(&mut scalars, "df_r", df_r);
    put(&mut scalars, "F", f);
    put(&mut scalars, "p", f_tail(df_m, df_r, f));
    put(&mut scalars, "lag", lag as f64);
    put(&mut scalars, "rank", v_rank as f64);
    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "newey"),
            ("estat_cmd", "newey_estat"),
            ("predict", "newey_p"),
            ("title", "Regression with Newey\u{2013}West standard errors"),
            ("vcetype", "Newey\u{2013}West"),
            ("_r_z_abs__CL", "|t|"),
            ("_r_z__CL", "t"),
            ("properties", "b V"),
        ],
    );
    macros.insert("depvar".into(), md.depvar.clone());
    macros.insert("cmdline".into(), format!("newey {}", rest.trim()));
    put_weight_macros(&mut macros, md.weight.as_ref());
    let (b_full, v_full) = embed(&b, &v, &cols, k_total);
    let result = EstimationResult {
        cmd: "newey".to_string(),
        depvar: md.depvar.clone(),
        title: "Regression with Newey\u{2013}West standard errors".to_string(),
        stripes: md.expanded.spec.stripes(),
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices: BTreeMap::new(),
        esample: md.sample.kept_mask(),
        design: md.expanded.spec,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: true,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    result.publish_to_session_at_level(session, level)
}

/// Relative tolerance for comparing time differences (in units of `delta`).
const TIME_TOL: f64 = 1e-7;

/// Greatest common divisor of two positive reals (Euclid's algorithm with tolerance
/// [`TIME_TOL`], exact for the integer time differences of ordinary data).
fn real_gcd(mut a: f64, mut b: f64) -> f64 {
    if a < b {
        std::mem::swap(&mut a, &mut b);
    }
    while b > TIME_TOL {
        let r = a % b;
        a = b;
        b = if r <= TIME_TOL || b - r <= TIME_TOL {
            0.0
        } else {
            r
        };
    }
    a
}

/// The pooled sample-time checks done before estimation (see the module docs).
fn check_sample_times(
    times: &[f64],
    delta: f64,
    lag: usize,
    force: bool,
) -> Result<(), SessionError> {
    let mut sorted: Vec<f64> = times.iter().map(|&t| t / delta).collect();
    sorted.sort_by(f64::total_cmp);
    let diffs: Vec<f64> = sorted.windows(2).map(|wd| wd[1] - wd[0]).collect();
    let steps: Vec<f64> = diffs.iter().copied().filter(|&d| d > TIME_TOL).collect();
    if let Some(&first) = steps.first() {
        let g = steps.iter().skip(1).fold(first, |g, &d| real_gcd(g, d));
        if g > 1.0 + TIME_TOL {
            return Err(SessionError::runtime(
                198,
                "time variable is not regularly spaced at intervals of delta",
            ));
        }
    }
    if lag > 0 && !force {
        let uneven = diffs.first().is_some_and(|&d0| {
            diffs
                .iter()
                .any(|&d| d <= TIME_TOL || (d - d0).abs() > TIME_TOL)
        });
        if uneven {
            return Err(SessionError::runtime(
                198,
                "time variable is not regularly spaced; use force to estimate anyway",
            ));
        }
    }
    Ok(())
}

/// Black-box Stata 19.5: every lag `j = 1..lag` of the HAC sum needs at least two sample
/// observations whose within-panel lag `j` is also in the sample (`_rc = 2000` with none,
/// `_rc = 2001` with one), even with `force`.
fn check_lag_pairs(pairs: &LagPairs, lag: usize) -> Result<(), SessionError> {
    for lag in 1..=lag {
        match pairs.count(lag) {
            0 => return Err(SessionError::runtime(2000, "no observations")),
            1 => return Err(SessionError::runtime(2001, "insufficient observations")),
            _ => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    /// Few or no pairs for one lag are refused, wherever the rows with neighbours in time are.
    #[test]
    fn a_lag_without_pairs_is_refused() {
        let rows = 5000;
        // Rows from `first` on are neighbours in time, those before stand alone.
        for lag in [1, 3] {
            for first in [
                0,
                1,
                900,
                1050,
                3000,
                rows - 5,
                rows - 3,
                rows - 2,
                rows - 1,
                rows,
            ] {
                for panels in [1, 2, 700] {
                    let panel: Vec<i64> =
                        (0..rows as i64).map(|row| row / (5000 / panels)).collect();
                    let time = |row: usize| match row < first {
                        true => (row * 10) as f64,
                        false => (first * 10 + row) as f64,
                    };
                    let times: Vec<f64> = (0..rows).map(time).collect();
                    let there: HashSet<(i64, i64)> = (0..rows)
                        .map(|row| (panel[row], times[row] as i64))
                        .collect();
                    let pairs = (1..=lag as i64).map(|j| {
                        let before =
                            |&&(panel, time): &&(i64, i64)| there.contains(&(panel, time - j));
                        there.iter().filter(before).count()
                    });
                    let expected = pairs.map(|n| [2000, 2001, 0][n.min(2)]).find(|&rc| rc != 0);
                    let found = check_lag_pairs(&LagPairs::new(&panel, &times, 1.0, lag), lag);
                    let found = found.err().map(|error| error.rc());
                    assert_eq!(found, expected, "lag {lag}, from {first}, {panels} panels");
                }
            }
        }
    }
}
