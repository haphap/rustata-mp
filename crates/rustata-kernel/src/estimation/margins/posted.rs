//! `margins` after results that a program posted with `ereturn post b V`.
//!
//! Black-box Stata 19.5: `margins` works from `e(b)`, `e(V)` and `e(sample)` and calls the
//! program in `e(predict)`. Without one the prediction is linear. This covers linear predictions:
//! the program is run once, and what it gives must be the linear prediction of `e(b)`.
//! Every other prediction is an error. There is no check for estimable functions.

use super::*;
use crate::estimation::postest::coefficient_components;
use crate::estimation::predict::{exec_inner_predict, program_of_predict};

/// The macro in `e()` with the variable label that the program gives its prediction. It is there
/// while `margins` runs.
pub(super) const OWN_LABEL: &str = "label of the prediction";

/// The macro with the name of the only equation of `e(b)`, for `expression([eq1]_b[x])`.
pub(super) const ONLY_EQUATION: &str = "name of the equation";

/// Runs a command line.
type Run<'a> = &'a mut dyn FnMut(&mut StataSession, &str) -> Result<(), SessionError>;

/// Execute standalone `margins`, after a built-in command or a program.
pub(crate) fn exec_margins(
    session: &mut StataSession,
    rest: &str,
    run: Run,
) -> Result<(), SessionError> {
    let e = session.e_returns();
    let is_posted = e.get_matrix("b").is_some() && e.get_matrix("V").is_some();
    // A program may also keep the results of a built-in command under another `e(cmd)` or
    // `e(predict)`.
    let is_native = session.active_estimation().is_some_and(|model| {
        let is_renamed = model.cmd == "regress"
            && e.get_macro("cmd") != Some("regress")
            && e.get_macro("predict") == Some("regres_p");
        !is_renamed && program_of_predict(session).is_none()
    });
    if is_native || !is_posted || replays_margins(e) {
        return super::exec_margins(session, rest);
    }
    crate::dataset::ts_ops::with_ts_columns(session, true, |session| {
        after_program(session, rest, run)
    })
}

fn after_program(session: &mut StataSession, typed: &str, run: Run) -> Result<(), SessionError> {
    let refused = |what: String| Err(SessionError::not_implemented(what));
    let (main, typed_options) = split_options(typed);
    let options = parse_margins_options(typed_options)?;
    let has_default = options.predict_specs.is_empty() && options.expression.is_none();
    session.materialize_deferred_esample();
    let e = session.e_returns().clone();
    let named = |name: &str| e.get_macro(name).unwrap_or_default().trim();
    let program = program_of_predict(session);
    // `regress` has t statistics by default, and the others with `predict(xb)`.
    let is_regress = named("predict") == "regres_p" && program.is_none();
    if program.is_none() && !is_regress && !named("predict").is_empty() {
        let predict = named("predict");
        return refused(format!("margins after results with e(predict) {predict}"));
    }
    let mut rest = format!("{main}, {typed_options}");
    let mut predictions = options.predict_specs.clone();
    let is_empty = |spec: &MarginsPredictSpec| spec.raw_arg.trim().is_empty();
    match named("marginsdefault") {
        "" => {}
        // Stata 19.5 takes the prediction of `e(marginsdefault)`, with its kind of statistic.
        _ if !options.is_expression && predictions.iter().any(is_empty) => {
            return refused("margins, predict() with e(marginsdefault)".into());
        }
        "predict(xb)" if has_default => {
            rest.push_str(" predict(xb)");
            predictions.push(expression::prediction_spec("xb")?);
        }
        _ if !has_default => {}
        other => return refused(format!("margins with e(marginsdefault) {other}")),
    }
    if options.unconditional {
        // Stata 19.5: r(322), except after `regres_p`, where it takes scores from that program.
        if is_regress {
            return refused("margins, vce(unconditional) after results of a program".into());
        }
        let text = "vce(unconditional) is not allowed after results of a program";
        return Err(SessionError::runtime(322, text));
    }

    let mut model = linear_model(session, &e)?;
    let equation = e.get_matrix("b").map(|b| b.col_stripes[0].0.clone());
    let equation = equation.unwrap_or_default();
    model.macros.insert(ONLY_EQUATION.into(), equation.clone());
    if let Some(text) = &options.expression {
        let covariates = referenced_vars(&model.design);
        predictions = MarginsExpression::parse(session, &model, &covariates, text)?.predictions;
    } else if predictions.is_empty() {
        predictions.push(MarginsPredictSpec::default());
    }
    let asks_for = |what: &str| predictions.iter().any(|spec| spec.raw_arg.trim() == what);
    let is_other = |spec: &&MarginsPredictSpec| !matches!(spec.raw_arg.trim(), "" | "xb");
    if let Some(spec) = predictions.iter().find(is_other) {
        let spec = spec.expr_string();
        return refused(format!("margins, {spec} after results of a program"));
    }
    // Stata 19.5: `_ALL` counts only by itself, and `default` by itself in `e(marginsok)` is nothing.
    // A word in both lists stops every prediction, spelled the same, but not an expression without
    // one. `default` stops the default.
    let not_ok = named("marginsnotok");
    let ok = Some(named("marginsok")).filter(|ok| *ok != "default");
    let words: Vec<&str> = not_ok.split_whitespace().collect();
    let mut ok_words = ok.unwrap_or_default().split_whitespace();
    let has_ok = ok_words.clone().next().is_some();
    let is_shared =
        !predictions.is_empty() && ok_words.any(|word| word != "default" && words.contains(&word));
    let stops_default = words.contains(&"default") && (has_ok || words.len() > 1) && !is_regress;
    let is_xb = |word: &&str| matches!(*word, "xb" | "XB" | "Xb");
    let asks_for_xb = asks_for("xb") || asks_for("") && is_regress;
    if not_ok == "_ALL"
        || is_shared
        || asks_for("") && stops_default
        || asks_for_xb && words.iter().any(is_xb)
    {
        let text = "prediction not allowed by e(marginsnotok)";
        return Err(SessionError::runtime(322, text));
    }
    let has_sample = model.esample.len() == session.dataset().n_obs();
    let mut own_label = None;
    if let Some(program) = program.filter(|_| has_sample || options.noesample) {
        // The label of `xb` counts for both.
        for (what, statistic) in [("", ""), ("xb", ", xb")] {
            if asks_for(what) {
                let label = check_linear(session, run, &program, statistic, &options)?;
                own_label = Some(label);
            }
        }
    }

    // The model stands in for the results of the program while `margins` runs.
    let own = session.estimation_snapshot();
    let own_cmd = named("cmd").to_string();
    // `margins` treats `ivreghdfe` as a linear model that has no scores and needs no check.
    model.cmd = if is_regress { "regress" } else { "ivreghdfe" }.to_string();
    // A built-in fit that is still behind `e()` knows which margins are estimable.
    let fit = session.active_estimation();
    if let Some(fit) = fit.filter(|fit| session.program(&fit.cmd).is_none()) {
        if fit.cmd != "regress" || fit.b.len() != model.b.len() {
            return refused("margins with another program in e(predict)".into());
        }
        model.cmd.clone_from(&fit.cmd);
        model.design = fit.design.clone();
        model.stripes = fit.stripes.clone();
    } else if !options.noestimcheck {
        if model.design.columns.iter().any(|column| column.is_omitted) {
            let warning = "warning: cannot perform check for estimable functions.";
            session.write_output_line(warning);
        }
        rest.push_str(" noestimcheck");
    }
    let store = session.e_returns_mut();
    store.set_macro("cmd", model.cmd.clone());
    store.set_macro("predict", "");
    if named("offset").is_empty() {
        store.set_macro("offset", named("offset1"));
    }
    if let Some(label) = own_label {
        store.set_macro(OWN_LABEL, label);
    }
    store.set_macro(ONLY_EQUATION, equation);
    for (name, matrix) in [("b", model.b_matrix()), ("V", model.v_matrix())] {
        store.set_matrix(name, matrix);
    }
    model.macros = store.macros.clone();
    session.set_active_estimation(Some(model));
    let own_line = format!("margins {}", typed.trim());
    let result = super::exec_margins(session, &rest);
    if result.is_err() || !replays_margins(session.e_returns()) {
        session.restore_estimation_snapshot(own);
    } else {
        // `margins, post`.
        let mut posted = session.active_estimation().cloned();
        if let Some(posted) = &mut posted {
            posted.macros.insert("est_cmd".into(), own_cmd.clone());
            posted.macros.insert("cmdline".into(), own_line.clone());
        }
        session.set_active_estimation(posted);
        let store = session.e_returns_mut();
        store.set_macro("est_cmd", own_cmd.clone());
        store.set_macro("cmdline", own_line.clone());
    }
    if result.is_ok() {
        let store = session.r_returns_mut();
        store.set_macro("est_cmd", own_cmd);
        store.set_macro("cmdline", own_line);
    }
    result
}

/// The linear model behind the first equation of `e(b)`, which must be the only one.
fn linear_model(
    session: &mut StataSession,
    e: &crate::session::ReturnStore,
) -> Result<EstimationResult, SessionError> {
    let (Some(b), Some(v)) = (e.get_matrix("b"), e.get_matrix("V")) else {
        return Err(SessionError::runtime(301, "last estimates not found"));
    };
    let equation = &b.col_stripes[0].0;
    if b.col_stripes.iter().any(|(own, _)| own != equation) {
        return Err(SessionError::not_implemented(
            "margins after results of a program with several equations",
        ));
    }
    let number = |cell: &MatrixCell| match cell {
        MatrixCell::Finite(value) => *value,
        MatrixCell::Missing(_) => f64::NAN,
    };
    let v: Vec<f64> = v.values.iter().map(number).collect();
    let k = b.cols;
    let mut columns: Vec<FittedColumnSpec> = Vec::with_capacity(k);
    let mut factor_levels: BTreeMap<String, Vec<i64>> = BTreeMap::new();
    let mut lagged = Vec::new();
    for (j, (_, term)) in b.col_stripes.iter().enumerate() {
        let components = coefficient_components(term)?;
        let has_tag = |tags: &[LevelTag]| {
            (components.iter()).any(
                |part| matches!(part, FittedComponent::FactorLevel { tag, .. } if tags.contains(tag)),
            )
        };
        let is_zero = number(&b.values[j]) == 0.0 && v[j * k + j] == 0.0;
        let is_base = has_tag(&[LevelTag::Base]);
        for part in &components {
            if let FittedComponent::FactorLevel { var, level, .. } = part {
                let levels = factor_levels.entry(var.clone()).or_default();
                if let Err(at) = levels.binary_search(level) {
                    levels.insert(at, *level);
                }
            }
            if let FittedComponent::FactorLevel { var, .. }
            | FittedComponent::Continuous { var, .. } = part
                && crate::dataset::ts_ops::is_ts_column_name(var)
            {
                lagged.push(var.clone());
            }
        }
        columns.push(FittedColumnSpec {
            stripe: (String::new(), term.clone()),
            is_base,
            is_empty: false,
            is_duplicate: false,
            is_omitted: is_zero,
            drops_predicted_obs: false,
            perfect_pred_kept_value: 0.0,
            components,
        });
    }
    if !lagged.is_empty() {
        crate::dataset::ts_ops::materialize_ts_columns(session, &lagged)?;
    }
    let esample = session.e_sample().map(<[bool]>::to_vec).unwrap_or_default();
    let design = FittedDesignSpec {
        equation: String::new(),
        include_constant: columns.iter().any(|column| column.stripe.1 == "_cons"),
        columns,
        factor_levels,
        aliases: None,
        alias_snapshot: None,
    };
    Ok(EstimationResult {
        cmd: String::new(),
        depvar: e.get_macro("depvar").unwrap_or_default().to_string(),
        title: String::new(),
        stripes: (design.columns.iter()).map(|c| c.stripe.clone()).collect(),
        b: b.values.iter().map(number).collect(),
        v,
        scalars: e.scalars.clone().into(),
        macros: BTreeMap::new(),
        extra_matrices: BTreeMap::new(),
        esample,
        design,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    })
}

/// An error unless `program` with these options gives the linear prediction of `e(b)`. Returns the
/// label of its variable.
fn check_linear(
    session: &mut StataSession,
    run: Run,
    program: &str,
    statistic: &str,
    options: &MarginsOptions,
) -> Result<String, SessionError> {
    let results = session.r_returns().clone();
    let was_dirty = session.dataset().is_dirty();
    let (own, linear) = (session.allocate_tempvar(), session.allocate_tempvar());
    let outcome = run(
        session,
        &format!("quietly {program} double {own}{statistic}"),
    )
    .and_then(|()| exec_inner_predict(session, &format!("double {linear}, xb")));
    let data = session.dataset();
    let column = |name: &str| data.variable(name).map(|var| var.data_arc());
    let label = data.variable(&own).and_then(|var| var.label.clone());
    let is_linear = match (column(&own), column(&linear)) {
        (Some(own), Some(linear)) => {
            let sample = session.e_sample().unwrap_or_default();
            let is_used = |row: usize| options.noesample || sample.get(row) == Some(&true);
            (0..data.n_obs()).filter(|&row| is_used(row)).all(|row| {
                match (own.get_num(row), linear.get_num(row)) {
                    (Some(StataNum::Finite(own)), Some(StataNum::Finite(linear))) => {
                        (own - linear).abs() <= 1e-9 * linear.abs().max(1.0)
                    }
                    (Some(StataNum::Finite(_)), _) | (_, Some(StataNum::Finite(_))) => false,
                    _ => true,
                }
            })
        }
        _ => false,
    };
    for name in [&own, &linear] {
        let _ = session.dataset_mut().remove_variable(name);
    }
    if !was_dirty {
        session.dataset_mut().mark_clean();
    }
    *session.r_returns_mut() = results;
    session.s_returns_mut().clear();
    outcome?;
    if is_linear {
        return Ok(label.unwrap_or_default());
    }
    Err(SessionError::not_implemented(format!(
        "margins with the prediction of {program}, which is not the linear prediction of e(b)"
    )))
}
