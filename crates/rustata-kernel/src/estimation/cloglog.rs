//! `cloglog`: complementary log-log regression.
//!
//! `Pr(y != 0) = 1 - exp(-exp(x*b))`. Every rule named "black-box" was measured on Stata 19.5 with
//! synthetic data.
//!
//! Black-box (`iterate(0)`, `e()` after a failed fit): `cloglog` begins with three iterations of
//! `logit`. That model chooses the sample and the columns (perfect predictors, collinear
//! regressors), its estimates are the starting values, and its errors are those of `cloglog`. Then
//! `ml` runs as for `zinb`.

use std::ops::Range;

use rustata_mata::vmath;

use crate::dataset::ts_ops::with_ts_columns;
use crate::estimation::count_rows::Column;
use crate::estimation::design_rows::{DesignRows, no_products};
use crate::estimation::ml_common::{
    MlDerivs, MlProblem, VceSpec, cross, cross_vec, effective_n, gather_x, kept_values, mat_vec,
    sym_invsym_pivoted,
};
use crate::estimation::ordered_products::Cells;
use crate::estimation::probit::exec_logit_mle;
use crate::estimation::product_factor::all_cells;
use crate::estimation::row_blocks::{Block, ROWS, in_row_order, needs_scores};
use crate::estimation::sample::WeightKind;
use crate::estimation::zero_inflated::{
    Command, Fitted, clustered_rows, maximize, refuse_other_forms, screen_by_size, with_condition,
};
use crate::session::{SessionError, StataSession};

struct CloglogMl<'a> {
    x: DesignRows<'a>,
    p: usize,
    y: &'a [f64],
    w: &'a [f64],
    off: &'a [f64],
    /// The rows that the likelihood covers, in their order.
    fitted: &'a [usize],
}

/// Log likelihood of an outcome at index `eta`, and its first (the score) and second derivative.
///
/// Black-box (`offset()`, `iterate(0)`): the probabilities are exact at both ends, and there is no
/// likelihood where `exp(eta)`, or `exp(-eta)` of a success, overflows (from 709 on).
#[inline]
pub(crate) fn likelihood(success: bool, eta: f64) -> (f64, f64, f64) {
    let hazard = eta.exp();
    if eta > 709.0 || (success && eta < -709.0) {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    if !success {
        return (-hazard, -hazard, -hazard);
    }
    let slope = hazard / hazard.exp_m1();
    let ll = (-(-hazard).exp_m1()).ln();
    (ll, slope, slope * (1.0 - hazard - slope))
}

/// [`likelihood`] of up to [`ROWS`] outcomes: the log likelihoods, and the derivatives if there is space
/// for them.
fn likelihoods(success: &[bool], eta: &[f64], out: &mut [Column]) {
    let n = success.len();
    let mut hazard = [0.0; ROWS];
    hazard[..n].copy_from_slice(&eta[..n]);
    vmath::exp(&mut hazard[..n]);
    // The successes, which need more than the hazard.
    let (mut rows, mut found) = ([0; ROWS], 0);
    let mut parts = [[0.0; ROWS]; 2];
    for k in 0..n {
        out.iter_mut().for_each(|out| out[k] = -hazard[k]);
        rows[found] = k;
        parts[0][found] = -hazard[k];
        parts[1][found] = hazard[k];
        found += usize::from(success[k]);
    }
    let [lost, growth] = parts.each_mut().map(|v| &mut v[..found]);
    vmath::exp_m1(lost);
    lost.iter_mut().for_each(|v| *v = -*v);
    vmath::ln(lost);
    for (ll, &k) in lost.iter().zip(&rows) {
        out[0][k] = *ll;
    }
    if let [_, slopes, curvatures] = &mut *out {
        vmath::exp_m1(growth);
        for (growth, &k) in growth.iter().zip(&rows) {
            let slope = hazard[k] / growth;
            slopes[k] = slope;
            curvatures[k] = slope * (1.0 - hazard[k] - slope);
        }
    }
    for k in 0..n {
        if eta[k].abs() > 709.0 || eta[k].is_nan() {
            let (ll, slope, curvature) = likelihood(success[k], eta[k]);
            let row = [ll, slope, curvature];
            out.iter_mut().zip(row).for_each(|(out, v)| out[k] = v);
        }
    }
}

impl CloglogMl<'_> {
    /// [`likelihood`] of the fitted rows, in blocks and in their order.
    fn each_block<const K: usize>(&self, b: &[f64], take: impl FnMut(Range<usize>, &Block<K>)) {
        let index = self.x.dots(b);
        let compute = |own: Range<usize>, terms: &mut Block<K>| {
            let rows = &self.fitted[own];
            let n = rows.len();
            let (mut eta, mut success) = ([no_products(); ROWS], [false; ROWS]);
            // They are in order: without gaps if the last one is as far as there are rows.
            if rows[n - 1] - rows[0] == n - 1 {
                self.x.add_dots(rows[0]..rows[0] + n, b, &mut eta[..n]);
            } else {
                eta.iter_mut().zip(rows).for_each(|(v, &i)| *v = index(i));
            }
            for (k, &i) in rows.iter().enumerate() {
                eta[k] += self.off[i];
                success[k] = self.y[i] != 0.0;
            }
            likelihoods(&success[..n], &eta, terms);
            n
        };
        in_row_order(self.fitted.len(), self.x.threads(), compute, take);
    }

    fn scores(&self, b: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.fitted.len() * self.p);
        self.each_block(b, |own, [_, slopes, _]: &Block<3>| {
            for (&i, slope) in self.fitted[own].iter().zip(slopes) {
                out.extend(self.x.row(i).iter().map(|x| slope * x));
            }
        });
        out
    }
}

impl MlProblem for CloglogMl<'_> {
    fn dim(&self) -> usize {
        self.p
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        let mut ll = no_products();
        self.each_block(b, |own, [lls]: &Block<1>| {
            for (&i, l) in self.fitted[own].iter().zip(lls) {
                ll += self.w[i] * l;
            }
        });
        Some(ll)
            .filter(|ll| ll.is_finite())
            .unwrap_or(f64::NEG_INFINITY)
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let p = self.p;
        let (mut ll, mut grad, mut neg_h) = (0.0, vec![0.0; p], vec![0.0; p * p]);
        let mut products = self.x.products(&self.x, Cells::All);
        self.each_block(b, |own, terms: &Block<3>| {
            for (k, &i) in self.fitted[own].iter().enumerate() {
                let ([l, slope, curvature], w) = (terms.each_ref().map(|v| v[k]), self.w[i]);
                ll += w * l;
                self.x.add_row(i, w * slope, 1.0, &mut grad);
                products.add(i, -(w * curvature));
            }
        });
        products.finish(&mut neg_h, p);
        MlDerivs { ll, grad, neg_h }
    }
}

/// Execute `cloglog depvar [indepvars] [if] [in] [weight] [, options]`.
pub fn exec_cloglog(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let Some(command) = Command::read(session, "cloglog", rest)? else {
        return Ok(());
    };
    with_ts_columns(session, true, |session| fit(session, &command))
}

fn fit(session: &mut StataSession, command: &Command<'_>) -> Result<(), SessionError> {
    let constant = command.has_constant();
    let start = session.rng_state();
    let mut data = command.model_data(session, command.main, command.offset.as_slice())?;
    if !constant && data.expanded.spec.columns.is_empty() {
        return Err(SessionError::runtime(102, "too few variables specified"));
    }
    let (terms, dataset, design) = (&data.parsed_rhs, session.dataset(), &data.expanded.spec);
    refuse_other_forms("cloglog", terms, dataset, &data.sample, design)?;
    // Black-box: this is an error with `asis` too, where `logit` has a perfect fit.
    let success = |y: &f64| *y != 0.0;
    if data.y.len() > 1 && (data.y.iter().all(success) || !data.y.iter().any(success)) {
        return Err(SessionError::runtime(2000, "outcome does not vary"));
    }
    let main = match &command.cluster {
        Some(var) => with_condition(command.main, &format!("!missing({var})"))?,
        None => command.main.to_string(),
    };
    let mut options = "iterate(3)".to_string();
    for (given, option) in [(!constant, " noconstant"), (command.has("asis"), " asis")] {
        options += if given { option } else { "" };
    }
    if let Some(offset) = &command.offset {
        options += &format!(" offset({offset})");
    }
    let before = session.estimation_snapshot();
    let shown = session.output_enabled();
    session.set_output_enabled(false);
    // Random numbers in `if` are drawn once: the start values come from the same rows.
    session.set_rng_state(start);
    let logit = {
        // The steps from this start are not looked at for a close decision.
        let _cells = all_cells();
        exec_logit_mle(session, &format!("{main}, {options}"))
    };
    session.set_output_enabled(shown);
    if logit.is_err() {
        session.restore_estimation_snapshot(before);
        return logit;
    }
    session.materialize_deferred_esample();
    let unknown = || SessionError::runtime(301, "last estimates not found");
    let logit = session.active_estimation().cloned().ok_or_else(unknown)?;
    let kept = session.e_sample().ok_or_else(unknown)?;
    let rows = data.sample.kept_rows();
    let all: Vec<usize> = (0..rows.len()).filter(|&i| kept[rows[i]]).collect();

    let w_kind = data.weight.as_ref().map(|w| w.kind);
    let vce = match &command.vce {
        Some(vce) => vce.clone(),
        None if w_kind == Some(WeightKind::Probability) => VceSpec::Robust,
        None => VceSpec::Oim,
    };
    let off = match &command.offset {
        Some(var) => kept_values(session, var, &data.sample)?,
        None => vec![0.0; rows.len()],
    };
    // The perfect predictors leave with their rows; `predict` knows nothing about them (black-box).
    let of_logit = &logit.design.columns;
    let drops = |&c: &usize| of_logit[c].drops_predicted_obs;
    for c in (0..of_logit.len()).filter(drops) {
        data.expanded.spec.mark_collinear_omitted(c);
    }
    let columns = screen_by_size(&mut data.expanded, &all, &data.w);
    let design = &data.expanded;
    let p = columns.len();
    let n_rows = rows.len();
    let x = gather_x(design, &(0..n_rows).collect::<Vec<_>>(), &columns);

    let cancel = session.cancel_token().clone();
    let ones = vec![1.0; rows.len()];
    let mut fitted = clustered_rows(session, &vce, &data.sample)?;
    fitted.retain(|i| all.binary_search(i).is_ok());
    if fitted.is_empty() {
        if command.offset.is_none() {
            session.clear_estimation();
        }
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let threads = session.processors();
    let model = |x, p, fitted| CloglogMl {
        x,
        p,
        y: &data.y,
        w: &data.w,
        off: &off,
        fitted,
    };
    // The weight of the failures and of the successes among these rows.
    let weigh = |rows: &mut dyn Iterator<Item = usize>| {
        rows.fold([0.0, 0.0], |mut sum, i| {
            sum[usize::from(success(&data.y[i]))] += data.w[i];
            sum
        })
    };
    // Black-box: without an offset the model without regressors is known, but the share of the
    // successes is the one before the perfect predictors leave. Importance weights count all that
    // leave as successes, frequency and probability weights none. With an offset it starts at 0.
    let [failures, successes] = weigh(&mut all.iter().copied());
    let before = weigh(&mut (0..rows.len()));
    let share = match w_kind {
        None => before[1] / (before[0] + before[1]),
        Some(WeightKind::Importance) => 1.0 - failures / (before[0] + before[1]),
        Some(_) => successes / (failures + successes),
    };
    let (mut start, ll_0) = if !constant {
        (Vec::new(), None)
    } else if command.offset.is_none() {
        let ll = successes * share.ln() + failures * (1.0 - share).ln();
        (vec![(-(1.0 - share).ln()).ln()], Some(ll))
    } else {
        let (fit, _) = maximize(
            &model(
                DesignRows::all(&ones, n_rows, 1).with_threads(threads),
                1,
                &fitted,
            ),
            vec![0.0],
            command.stop,
            &cancel,
        )?;
        (fit.b, Some(fit.derivs.ll))
    };
    if !(constant && design.spec.columns.len() == 1) {
        start = columns.iter().map(|&c| logit.b[c]).collect();
        // `logit` can leave out another one of the collinear columns; its index is the same.
        if columns.iter().any(|&c| of_logit[c].is_omitted) {
            let index = |i: usize| {
                let used = logit.b.iter().zip(&design.full_columns);
                used.filter(|(b, _)| **b != 0.0)
                    .map(|(b, x)| b * x[i])
                    .sum()
            };
            let index: Vec<f64> = (0..n_rows).map(index).collect();
            let used = rows.iter().map(|&row| f64::from(u8::from(kept[row])));
            let used: Vec<f64> = used.collect();
            let (inverse, _) = sym_invsym_pivoted(&cross(&x, &x, &used, n_rows, p, p), p);
            start = mat_vec(&inverse, &cross_vec(&x, &index, &used, n_rows, p), p);
        }
    }
    let problem = model(DesignRows::of(&x, n_rows, p, threads), p, &fitted);
    let (fit, log) = maximize(&problem, start, command.stop, &cancel)?;

    // Black-box: `e(N_f)` counts all failures, also those without a cluster, `e(N_s)` the rest.
    let n = effective_n(&data.w, &fitted, w_kind);
    let failure = |i: &usize| !success(&data.y[*i]);
    let zeros: Vec<usize> = all.iter().copied().filter(failure).collect();
    let n_f = effective_n(&data.w, &zeros, w_kind);
    let mut scalars = vec![("N_f", n_f), ("N_s", n - n_f)];
    let title = "Complementary log\u{2013}log regression".to_string();
    let mut macros = vec![
        ("predict", "clog_p".to_string()),
        ("title", title),
        ("user", "clog_lf".to_string()),
        ("marginsok", "default Pr".to_string()),
        ("marginsderiv", "default Pr".to_string()),
        ("marginsnotok", "stdp SCore".to_string()),
    ];
    if let Some(offset) = &command.offset {
        macros.push(("offset", offset.clone()));
        scalars.extend(constant.then_some(("rank0", 1.0)));
    }
    let scores = match needs_scores(&vce) {
        true => problem.scores(&fit.b),
        false => Vec::new(),
    };
    let fitted = Fitted {
        command,
        data: &data,
        vce: &vce,
        rows: &fitted,
        design: design.spec.clone(),
        columns,
        fit,
        log,
        scores,
        ll_0,
        scalars,
        macros,
    };
    fitted.post(session)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_have_the_bits_of_single_rows() {
        let odd = [
            0.0,
            -0.0,
            1e-300,
            -1e-17,
            36.0,
            -36.7,
            708.9,
            709.0,
            709.1,
            -708.9,
            -709.0,
            -709.1,
            746.0,
            -746.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        let usual = (0..2000).map(|i| f64::from(i) * 0.02 - 32.0);
        let etas: Vec<f64> = odd.into_iter().chain(usual).collect();
        let bits = |v: f64| if v.is_nan() { u64::MAX } else { v.to_bits() };
        for (at, etas) in etas.chunks(ROWS - 3).enumerate() {
            for success in [
                |_: usize| false,
                |_: usize| true,
                |k: usize| k.is_multiple_of(3),
            ] {
                let success: Vec<bool> = (0..etas.len()).map(|k| success(k + at)).collect();
                let mut all = [[0.5; ROWS]; 3];
                let mut lls = [[0.5; ROWS]; 1];
                likelihoods(&success, etas, &mut all);
                likelihoods(&success, etas, &mut lls);
                for (k, &eta) in etas.iter().enumerate() {
                    let (ll, slope, curvature) = likelihood(success[k], eta);
                    let found = [all[0][k], all[1][k], all[2][k], lls[0][k]].map(bits);
                    assert_eq!(found, [ll, slope, curvature, ll].map(bits), "{eta}");
                }
            }
        }
    }
}
