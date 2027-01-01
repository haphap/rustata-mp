//! Clean-room native Rust implementation of Stata's `meta` suite:
//! - `meta set es se [if] [in] [, ...]` and `meta set es cil ciu [if] [in] [, ...]`
//! - `meta esize n1 m1 sd1 n2 m2 sd2` (`hedgesg`, `cohend`, `mdiff`, `glassdelta`, `glassdelta2`,
//!   `glassdelta1`) and `meta esize n11 n12 n21 n22` (`lnoratio`, `lnrratio`, `rdiff`, `lnorpeto`)
//! - `meta query`, `meta update`, `meta clear`
//! - `meta summarize` (all 7 random-effects `tau^2` estimators: `reml`, `ml`, `dlaird`, `eb`/`paule`,
//!   `hedges`, `sjonkman`, `hschmidt`; `common`; `fixed`; `se(khartung[, truncated])`; `subgroup()`;
//!   `cumulative()`; `leaveoneout`; `eform`; `level(#)`)
//! - `meta regress` (mixed-effects & fixed-effects meta-regression with factor variables, `se(khartung)`,
//!   `noconstant`, `predict`, `margins`, `test`/`lincom`)
//! - `meta meregress` (multilevel mixed-effects meta-regression): see [`meregress`]
//! - `meta bias` (`egger` random/fixed/traditional, `begg`)
//! - `meta trimfill` (Duval & Tweedie `linear`/`run`/`quadratic`)
//! - `meta forestplot` (study, `subgroup()`, `cumulative()`, and `leaveoneout` tables with their
//!   plot column) and `meta funnelplot` (pseudo confidence intervals, `contours()`, `by()`): see
//!   [`plots`]
//!
//! Strictly fails closed (`r(199)`) on unsupported subcommands (`meta galbraithplot`,
//! `meta labbeplot`, `meta multilevel`) or options.

mod meregress;
mod plots;

pub(crate) use meregress::predict_meta_meregress;

use std::collections::BTreeMap;
use std::f64::consts::PI;

use statrs::distribution::{ContinuousCDF, Normal};
use statrs::function::gamma::ln_gamma;

use crate::commands::{extract_if_in, split_options};
use crate::dataset::{ColumnData, StataNum, StataStorageType, StataValue, StataVariable};
use crate::estimation::factor::{
    FittedComponent, expand_design_matrix, expand_design_matrix_of_regress, expand_plain_wildcards,
    parse_factor_varlist,
};
use crate::estimation::fixreg_bridge::extract_numeric_cow;
use crate::estimation::heavy_math::{eval_equation_stdp, eval_equation_xb};
use crate::estimation::ml_common::{
    abbrev, chi2_tail, embed, f_tail, gather_x, put, put_macros, screen_collinear, wald_invsym,
};
use crate::estimation::predict::{
    add_prediction_variable, parse_predict_targets, predict_head_and_mask,
};
use crate::estimation::result::{
    DEFAULT_CONFIDENCE_LEVEL, DisplayOptions, EstimationResult, PredictionLink,
    abbreviated_display_option, is_level_option, parse_level_option, two_sided_tail,
};
use crate::estimation::sample::{SampleRoleSpec, build_estimation_sample};
use crate::runtime::ado_loader::split_option_tokens;
use crate::session::{MatrixCell, SessionError, StataMatrix, StataScalar, StataSession};

// ---------------------------------------------------------------------------------------------
// Model / method specification persisted in `_dta[_meta_*]` characteristics
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MetaModelKind {
    Random,
    Common,
    Fixed,
}

impl MetaModelKind {
    fn name(self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::Common => "common",
            Self::Fixed => "fixed",
        }
    }

    /// The model's name in titles: `Random-effects model`.
    fn phrase(self) -> &'static str {
        match self {
            Self::Random => "Random-effects",
            Self::Common => "Common-effect",
            Self::Fixed => "Fixed-effects",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MetaMethod {
    Reml,
    Ml,
    Dlaird,
    Eb,
    /// Paule-Mandel: the empirical Bayes estimator under its own name.
    Pmandel,
    Hedges,
    Sjonkman,
    Hschmidt,
    Invvariance,
    /// `ivariance`: `invvariance` under its other name.
    Ivariance,
    Mhaenszel,
}

/// Methods of the `random()`, `common()`, and `fixed()` options: `r(method)`, the letters an
/// abbreviation needs, and `r(methdesc)` (black-box Stata 19.5).
const META_METHODS: [(MetaMethod, &str, usize, &str); 11] = [
    (MetaMethod::Reml, "reml", 4, "REML"),
    (MetaMethod::Ml, "mle", 2, "ML"),
    (MetaMethod::Dlaird, "dlaird", 2, "DerSimonian\u{2013}Laird"),
    (MetaMethod::Eb, "ebayes", 2, "Empirical Bayes"),
    (MetaMethod::Pmandel, "pmandel", 2, "Paule\u{2013}Mandel"),
    (MetaMethod::Hedges, "hedges", 2, "Hedges"),
    (MetaMethod::Sjonkman, "sjonkman", 2, "Sidik\u{2013}Jonkman"),
    (MetaMethod::Hschmidt, "hschmidt", 2, "Hunter\u{2013}Schmidt"),
    (
        MetaMethod::Invvariance,
        "invvariance",
        6,
        "Inverse-variance",
    ),
    (MetaMethod::Ivariance, "ivariance", 2, "Inverse-variance"),
    (
        MetaMethod::Mhaenszel,
        "mhaenszel",
        2,
        "Mantel\u{2013}Haenszel",
    ),
];

impl MetaMethod {
    fn entry(self) -> &'static (Self, &'static str, usize, &'static str) {
        let known = META_METHODS.iter().find(|(method, ..)| *method == self);
        known.unwrap_or(&META_METHODS[0])
    }

    fn stata_name(self) -> &'static str {
        self.entry().1
    }

    fn label(self) -> &'static str {
        self.entry().3
    }

    /// Methods whose `tau^2` has no closed form.
    fn iterates(self) -> bool {
        matches!(self, Self::Reml | Self::Ml | Self::Eb | Self::Pmandel)
    }

    /// Methods of the common- and fixed-effects models, which estimate no `tau^2`.
    fn is_common_effect(self) -> bool {
        matches!(self, Self::Invvariance | Self::Ivariance | Self::Mhaenszel)
    }

    /// One method name; a second one is `r(184)`.
    fn parse(raw: &str) -> Result<Self, SessionError> {
        let l = raw.trim().to_ascii_lowercase();
        if l.contains(char::is_whitespace) {
            return Err(SessionError::runtime(
                184,
                format!("only one of the methods `{l}` may be specified"),
            ));
        }
        if l.is_empty() {
            return Ok(Self::Reml);
        }
        META_METHODS
            .iter()
            .find(|(_, name, min, _)| abbrev(&l, name, *min))
            .map(|(method, ..)| *method)
            .ok_or_else(|| {
                SessionError::runtime(198, format!("unknown meta estimation method `{raw}`"))
            })
    }
}

/// True iff the declared dataset is 2x2 binary data whose effect size supports Mantel-Haenszel
/// (`lnoratio`, `lnrratio`, `rdiff`; NOT `lnorpeto`).
fn supports_mhaenszel(datatype: &str, estype: &str) -> bool {
    datatype == "binary" && matches!(estype, "lnoratio" | "lnrratio" | "rdiff")
}

/// Default method when `common` or `fixed` is specified without an explicit sub-method.
fn default_common_fixed_method(datatype: &str, estype: &str) -> MetaMethod {
    if supports_mhaenszel(datatype, estype) {
        MetaMethod::Mhaenszel
    } else {
        MetaMethod::Invvariance
    }
}

/// Validate that `Mhaenszel` is allowed for the declared dataset; fail closed otherwise.
fn validate_method_for_decl(
    method: MetaMethod,
    datatype: &str,
    estype: &str,
) -> Result<(), SessionError> {
    if method == MetaMethod::Mhaenszel && !supports_mhaenszel(datatype, estype) {
        if datatype == "binary" {
            return Err(SessionError::runtime(
                184,
                format!("mhaenszel method not allowed with esize({estype})"),
            ));
        }
        return Err(SessionError::runtime(
            198,
            "mhaenszel method requires binary data with lnoratio, lnrratio, or rdiff",
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SeAdj {
    Default,
    Khartung,
    TruncatedKhartung,
}

impl SeAdj {
    /// `r(seadjtype)`.
    fn name(self) -> Option<&'static str> {
        match self {
            Self::Default => None,
            Self::Khartung => Some("knapp-hartung"),
            Self::TruncatedKhartung => Some("truncated knapp-hartung"),
        }
    }
}

/// `iterate()`, `tolerance()`, `nrtolerance()`, `nonrtolerance` and `from()`: how the iterative
/// estimators of `tau^2` run.
#[derive(Debug, Clone, Copy)]
struct Tau2Iter {
    /// Without `iterate()`, 100 iterations that do not converge are an error.
    max: Option<usize>,
    tolerance: f64,
    nrtolerance: Option<f64>,
    nonrtolerance: bool,
    from: Option<f64>,
    given: bool,
}

impl Default for Tau2Iter {
    fn default() -> Self {
        Self {
            max: None,
            tolerance: 1e-6,
            nrtolerance: None,
            nonrtolerance: false,
            from: None,
            given: false,
        }
    }
}

impl Tau2Iter {
    /// Take one option if it belongs here.
    fn take(&mut self, name: &str, arg: Option<&str>) -> Result<bool, SessionError> {
        let key = match arg {
            None if name == "showtrace" => "showtrace",
            None if abbrev(name, "nonrtolerance", 7) => "nonrtolerance",
            Some(_) if abbrev(name, "iterate", 4) => "iterate",
            Some(_) if abbrev(name, "tolerance", 3) => "tolerance",
            Some(_) if abbrev(name, "nrtolerance", 5) => "nrtolerance",
            Some(_) if name == "from" => "from",
            _ => return Ok(false),
        };
        let bad = || SessionError::runtime(198, format!("invalid {key}() specification"));
        let arg = arg.map_or("1", str::trim);
        // Black-box Stata 19.5: a missing `from()` asks for the default start.
        let missing = arg.is_empty()
            || (arg.starts_with('.') && arg[1..].chars().all(|c| c.is_ascii_lowercase()));
        if key == "from" && missing && arg.len() <= 2 {
            self.given = true;
            return Ok(true);
        }
        if arg.is_empty() {
            return Ok(true);
        }
        // Elsewhere `.` is Stata's largest number.
        let value = match arg {
            "." => f64::INFINITY,
            _ => arg
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .unwrap_or(-1.0),
        };
        match key {
            // Black-box Stata 19.5: only the default number of iterations makes a failure to
            // converge an error, typed or not.
            "iterate" => {
                let max = arg.parse().map_err(|_| bad())?;
                self.max = Some(max).filter(|n| *n != 100);
            }
            "from" if value >= 0.0 => self.from = Some(value),
            "tolerance" if value > 0.0 => self.tolerance = value,
            "nrtolerance" if value > 0.0 => self.nrtolerance = Some(value),
            "nonrtolerance" => self.nonrtolerance = true,
            "showtrace" => {}
            _ => return Err(bad()),
        }
        if self.nonrtolerance && self.nrtolerance.is_some() {
            return Err(bad());
        }
        self.given = true;
        Ok(true)
    }

    /// Whether the last step, of information-scaled size `nr`, ends the iterations at `t`.
    fn done(&self, t: f64, step: f64, nr: f64) -> bool {
        step.abs() <= self.tolerance * (1.0 + t)
            && (self.nonrtolerance || nr <= self.nrtolerance.unwrap_or(1e-5))
    }

    /// Black-box Stata 19.5: these options need a method that iterates.
    fn check(&self, model: MetaModelKind, method: MetaMethod) -> Result<(), SessionError> {
        let iterates = model == MetaModelKind::Random && method.iterates();
        if self.given && !iterates {
            return Err(SessionError::runtime(
                498,
                "maximization options are allowed only with iterative random-effects methods",
            ));
        }
        Ok(())
    }

    fn with(self, se_adj: SeAdj) -> FitOpts {
        FitOpts { se_adj, iter: self }
    }
}

/// How a model is fitted: the standard-error adjustment and the iteration controls.
#[derive(Debug, Clone, Copy)]
struct FitOpts {
    se_adj: SeAdj,
    iter: Tau2Iter,
}

impl From<SeAdj> for FitOpts {
    fn from(se_adj: SeAdj) -> Self {
        Tau2Iter::default().with(se_adj)
    }
}

#[derive(Debug, Clone)]
struct MetaDecl {
    model: MetaModelKind,
    method: MetaMethod,
    level: f64,
    eslabel: String,
    studylabel: String,
    estype: String,
    datatype: String,
    esvar: String,
    sevar: String,
    datavars: String,
    setcmdline: String,
    k_total: usize,
}

fn read_meta_decl(session: &StataSession) -> Result<MetaDecl, SessionError> {
    let ds = session.dataset();
    let get_ch = |k: &str| ds.characteristic("_dta", k).map(str::to_string);
    if get_ch("_meta_marker").is_none()
        || ds.variable("_meta_es").is_none()
        || ds.variable("_meta_se").is_none()
    {
        return Err(SessionError::runtime(
            119,
            "data not meta set; use meta set or meta esize first",
        ));
    }
    let model = match get_ch("_meta_model").as_deref() {
        Some("common") => MetaModelKind::Common,
        Some("fixed") => MetaModelKind::Fixed,
        _ => MetaModelKind::Random,
    };
    let estype = get_ch("_meta_estype").unwrap_or_else(|| "Generic".to_string());
    let datatype = get_ch("_meta_datatype").unwrap_or_else(|| "Generic".to_string());
    let method = match get_ch("_meta_method").as_deref() {
        Some(m) => MetaMethod::parse(m).unwrap_or(MetaMethod::Reml),
        None => match model {
            MetaModelKind::Random => MetaMethod::Reml,
            MetaModelKind::Common | MetaModelKind::Fixed => {
                default_common_fixed_method(&datatype, &estype)
            }
        },
    };
    let level = get_ch("_meta_level")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 10.0 && *v <= 99.99)
        .unwrap_or(DEFAULT_CONFIDENCE_LEVEL);
    let k_total = get_ch("_meta_K")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(ds.n_obs());
    Ok(MetaDecl {
        model,
        method,
        level,
        eslabel: get_ch("_meta_eslabel").unwrap_or_else(|| "Effect size".to_string()),
        studylabel: get_ch("_meta_studylabel").unwrap_or_default(),
        estype,
        datatype,
        esvar: get_ch("_meta_esvar").unwrap_or_default(),
        sevar: get_ch("_meta_sevar").unwrap_or_default(),
        datavars: get_ch("_meta_datavars").unwrap_or_default(),
        setcmdline: get_ch("_meta_setcmdline").unwrap_or_default(),
        k_total,
    })
}

fn write_meta_chars(session: &mut StataSession, decl: &MetaDecl) {
    let ds = session.dataset_mut();
    let pairs: &[(&str, String)] = &[
        ("_meta_marker", "_meta_ds_1".to_string()),
        ("_meta_model", decl.model.name().to_string()),
        ("_meta_modellabel", decl.model.phrase().replace('-', " ")),
        ("_meta_method", decl.method.stata_name().to_string()),
        (
            "_meta_methodlabel",
            match decl.method {
                MetaMethod::Mhaenszel => "Mantel{ch_endash}Haenszel".to_string(),
                method => method.label().to_string(),
            },
        ),
        ("_meta_level", format!("{}", decl.level)),
        ("_meta_K", decl.k_total.to_string()),
        ("_meta_eslabel", decl.eslabel.clone()),
        ("_meta_eslabeldb", decl.eslabel.clone()),
        ("_meta_studylabel", decl.studylabel.clone()),
        ("_meta_estype", decl.estype.clone()),
        ("_meta_datatype", decl.datatype.clone()),
        ("_meta_esvar", decl.esvar.clone()),
        ("_meta_esvardb", decl.esvar.clone()),
        ("_meta_sevar", decl.sevar.clone()),
        ("_meta_datavars", decl.datavars.clone()),
        ("_meta_setcmdline", decl.setcmdline.clone()),
    ];
    for (k, v) in pairs {
        ds.set_characteristic("_dta", *k, v.clone());
    }
}

fn drop_vars(session: &mut StataSession, names: &[&str]) {
    for name in names {
        if session.dataset().variable(name).is_some() {
            let _ = session.dataset_mut().remove_variable(name);
        }
    }
}

fn clear_meta_system_vars(session: &mut StataSession) {
    const META_VARS: &[&str] = &[
        "_meta_id",
        "_meta_studylabel",
        "_meta_es",
        "_meta_se",
        "_meta_cil",
        "_meta_ciu",
        "_meta_studysize",
        "_meta_regweight",
        "_meta_weight",
        "_meta_es_transf",
        "_meta_cil_transf",
        "_meta_ciu_transf",
    ];
    drop_vars(session, META_VARS);
    clear_meta_chars(session);
}

fn clear_meta_chars(session: &mut StataSession) {
    let meta_chars = [
        "_meta_marker",
        "_meta_model",
        "_meta_modellabel",
        "_meta_method",
        "_meta_methodlabel",
        "_meta_level",
        "_meta_K",
        "_meta_eslabel",
        "_meta_eslabeldb",
        "_meta_studylabel",
        "_meta_estype",
        "_meta_datatype",
        "_meta_esvar",
        "_meta_esvardb",
        "_meta_sevar",
        "_meta_datavars",
        "_meta_setcmdline",
        "_meta_show",
        "_meta_esizeopt",
        "_meta_eslabelopt",
        "_meta_esopt_exact",
        "_meta_esopt_holkinse",
        "_meta_esopt_unequal",
        "_meta_zcadj",
        "_meta_zcvalue",
        "_meta_zcopt",
        "_meta_n1var",
        "_meta_mean1var",
        "_meta_sd1var",
        "_meta_n2var",
        "_meta_mean2var",
        "_meta_sd2var",
        "_meta_n11var",
        "_meta_n12var",
        "_meta_n21var",
        "_meta_n22var",
        "_meta_rvar",
        "_meta_nvar",
    ];
    for ch in meta_chars {
        session.dataset_mut().remove_characteristic("_dta", ch);
    }
}

fn add_or_replace_num_var(
    session: &mut StataSession,
    name: &str,
    storage: StataStorageType,
    vals: &[Option<f64>],
    label: &str,
) -> Result<(), SessionError> {
    if session.dataset().variable(name).is_some() {
        session.dataset_mut().remove_variable(name)?;
    }
    let mut col = ColumnData::empty_of_type(storage, vals.len());
    for (i, v) in vals.iter().enumerate() {
        if let Some(val) = v
            && val.is_finite()
        {
            col.set_value(i, StataValue::Numeric(StataNum::from_f64(*val)))?;
        }
    }
    let mut var = StataVariable::new(name, col);
    var.label = Some(label.chars().take(80).collect());
    session.dataset_mut().add_variable(var)?;
    Ok(())
}

/// The smallest storage type for these whole numbers (what `compress` makes of `wide`), or `wide`.
fn whole_storage(values: &[Option<f64>], wide: StataStorageType) -> StataStorageType {
    let fits = |max: f64| (values.iter().flatten()).all(|n| *n <= max && n.fract() == 0.0);
    if fits(100.0) {
        StataStorageType::Byte
    } else if fits(32740.0) {
        StataStorageType::Int
    } else if wide == StataStorageType::Double && fits(2_147_483_620.0) {
        StataStorageType::Long
    } else {
        wide
    }
}

/// `1 / (se^2 + tau2)` of the studies at these dataset rows.
fn inverse_variance_weights(
    n_obs: usize,
    (rows, se): (&[usize], &[f64]),
    tau2: f64,
) -> Vec<Option<f64>> {
    let mut weights = vec![None; n_obs];
    for (&row, se) in rows.iter().zip(se) {
        let weight = 1.0 / (se * se + tau2);
        weights[row] = weight.is_finite().then_some(weight);
    }
    weights
}

/// Leave the weights of an analysis in the data. Black-box Stata 19.5: always a new variable at
/// the end, which is `compress`ed but keeps the display format of `storage`.
fn add_weight_var(
    session: &mut StataSession,
    name: &str,
    storage: StataStorageType,
    mut weights: Vec<Option<f64>>,
    label: &str,
) -> Result<(), SessionError> {
    if storage == StataStorageType::Float {
        for weight in weights.iter_mut().flatten() {
            *weight = f64::from(*weight as f32);
        }
    }
    let compressed = whole_storage(&weights, storage);
    add_or_replace_num_var(session, name, compressed, &weights, label)?;
    (session.dataset_mut()).set_variable_format(name, storage.default_format())
}

/// `_meta_regweight`: the weights of the last meta-regression.
fn add_regression_weights(
    session: &mut StataSession,
    studies: (&[usize], &[f64]),
    tau2: f64,
) -> Result<(), SessionError> {
    let weights = inverse_variance_weights(session.dataset().n_obs(), studies, tau2);
    let storage = StataStorageType::Double;
    let label = "Regression weights";
    add_weight_var(session, "_meta_regweight", storage, weights, label)
}

/// `tau2` in the weights of the studies. Black-box Stata 19.5: always the method's own estimate,
/// whatever `iterate()`, `from()`, or `tau2()` say, and 0 without one.
fn weighting_tau2(es: &[f64], se: &[f64], model: MetaModelKind, method: MetaMethod) -> f64 {
    let opts = Tau2Iter::default().with(SeAdj::Default);
    let fit = summarize_slice(es, se, model, method, opts);
    fit.map_or(0.0, |fit| if fit.tau2.is_nan() { 0.0 } else { fit.tau2 })
}

/// `_meta_weight`: the weights of the studies at these rows in `meta summarize` or `meta bias,
/// begg`; `cells` are the 2x2 tables of the Mantel-Haenszel method.
fn add_study_weights(
    session: &mut StataSession,
    decl: &MetaDecl,
    (model, method): (MetaModelKind, MetaMethod),
    (rows, es, se): (&[usize], &[f64], &[f64]),
    cells: Option<&[[f64; 4]]>,
) -> Result<(), SessionError> {
    let n_obs = session.dataset().n_obs();
    let (kind, storage, weights) = if let Some(cells) = cells {
        let mut weights = vec![None; n_obs];
        for (&row, cells) in rows.iter().zip(cells) {
            weights[row] = Some(mh_weight(*cells, &decl.estype)).filter(|w| w.is_finite());
        }
        ("M\u{2013}H".to_string(), StataStorageType::Double, weights)
    } else if model == MetaModelKind::Random {
        // Black-box Stata 19.5: `if` and `in` limit the sample of `tau2`, but every standard error
        // has a weight.
        let tau2 = weighting_tau2(es, se, model, method);
        let column = session.dataset().variable("_meta_se").map(|v| v.data());
        let se = |row| match column.and_then(|c| c.get_num(row)) {
            Some(StataNum::Finite(se)) => se,
            _ => f64::NAN,
        };
        let rows: Vec<usize> = (0..n_obs).collect();
        let se: Vec<f64> = rows.iter().map(|&row| se(row)).collect();
        let weights = inverse_variance_weights(n_obs, (&rows, &se), tau2);
        let kind = format!("RE({})", method.stata_name());
        (kind, StataStorageType::Double, weights)
    } else {
        let weights = inverse_variance_weights(n_obs, (rows, se), 0.0);
        ("I-V".to_string(), StataStorageType::Float, weights)
    };
    let label = format!("{kind} weights for {}", effect_name(decl));
    add_weight_var(session, "_meta_weight", storage, weights, &label)
}

/// `_meta_es_transf`, `_meta_cil_transf`, and `_meta_ciu_transf`: the studies of an analysis on
/// the scale of `transform()` or `correlation`.
fn add_transformed_studies(
    session: &mut StataSession,
    decl: &MetaDecl,
    show: &plots::EsDisplay,
    level: f64,
    (rows, es, se): (&[usize], &[f64], &[f64]),
) -> Result<(), SessionError> {
    // Black-box Stata 19.5: only the intervals at the declared level stay within the bound.
    let bound = if level == decl.level {
        estype_bound(&decl.estype)
    } else {
        f64::INFINITY
    };
    let z = z_crit(level);
    let mut columns = [(); 3].map(|()| vec![None; session.dataset().n_obs()]);
    for ((&row, es), se) in rows.iter().zip(es).zip(se) {
        let [lb, ub] = [es - z * se, es + z * se].map(|x| x.clamp(-bound, bound));
        let (lb, ub) = show.scale.interval(lb, ub);
        for (column, value) in columns.iter_mut().zip([show.scale.apply(*es), lb, ub]) {
            column[row] = Some(value);
        }
    }
    let name = if show.own_label {
        show.title.to_lowercase()
    } else {
        // Proper names keep their capitals.
        const PROPER: &[&str] = &[
            "Hedges's g",
            "Cohen's d",
            "Glass's Delta1",
            "Glass's Delta2",
            "Fisher's z",
        ];
        let name = effect_name(decl);
        if PROPER.contains(&name.as_str()) {
            format!("transformed {name}")
        } else {
            format!("transformed {}", name.to_lowercase())
        }
    };
    let mut heading = String::new();
    for c in name.chars() {
        if c.is_alphabetic() && !heading.contains(char::is_alphabetic) {
            heading.extend(c.to_uppercase());
        } else {
            heading.push(c);
        }
    }
    for (var, values, label) in [
        ("_meta_es_transf", &columns[0], heading),
        (
            "_meta_cil_transf",
            &columns[1],
            format!("{level}% lower CI limit for {name}"),
        ),
        (
            "_meta_ciu_transf",
            &columns[2],
            format!("{level}% upper CI limit for {name}"),
        ),
    ] {
        add_or_replace_num_var(session, var, StataStorageType::Double, values, &label)?;
    }
    Ok(())
}

/// The declared label of an effect size by default, and its name within the labels of variables.
fn estype_labels(estype: &str) -> (&'static str, &'static str) {
    match estype {
        "hedgesg" => ("Hedges's g", "Hedges's g"),
        "cohend" => ("Cohen's d", "Cohen's d"),
        "mdiff" => ("Mean diff.", "mean diff."),
        "glassdelta1" => ("Glass's Delta1", "Glass's Delta1"),
        "glassdelta" | "glassdelta2" => ("Glass's Delta2", "Glass's Delta2"),
        "lnoratio" => ("Log odds-ratio", "log odds-ratio"),
        "lnrratio" => ("Log risk-ratio", "log risk-ratio"),
        "rdiff" => ("Risk diff.", "risk diff."),
        "lnorpeto" => ("Log Peto's OR", "log Peto's OR"),
        "fisherz" => ("Fisher's z", "Fisher's z"),
        "correlation" => ("Correlation", "correlation"),
        _ => ("Effect size", "ES"),
    }
}

/// The effect size within the labels of variables: the declared `eslabel()` or the usual name.
fn effect_name(decl: &MetaDecl) -> String {
    let (label, name) = estype_labels(&decl.estype);
    let name = if decl.eslabel == label {
        name
    } else {
        &decl.eslabel
    };
    single_spaced(name)
}

fn single_spaced(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The text of an option. Black-box Stata 19.5: only quotes keep repeated blanks.
fn unquoted(arg: &str) -> String {
    if arg.contains('"') {
        arg.replace('"', "")
    } else {
        single_spaced(arg)
    }
}

/// The intervals of single studies stay within this bound (black-box Stata 19.5: correlations only).
fn estype_bound(estype: &str) -> f64 {
    if estype == "correlation" {
        1.0
    } else {
        f64::INFINITY
    }
}

/// Study numbers, labels, effect sizes, and intervals of `meta set` and `meta esize`; `declared`
/// tells the studies with complete data. Black-box Stata 19.5: the others have neither a number nor
/// a label. The intervals stay within `[-bound, bound]`.
fn add_study_vars(
    session: &mut StataSession,
    declared: &[bool],
    label_var: Option<&str>,
    (es, se): (&[Option<f64>], &[Option<f64>]),
    (level, bound): (f64, f64),
    (es_label, subject): (&str, &str),
) -> Result<(), SessionError> {
    let labels = label_var.and_then(|name| session.dataset().variable(name));
    let label = |(i, declared): (usize, &bool)| match labels.map(|v| v.data().get(i)) {
        _ if !declared => String::new(),
        None => format!("Study {}", i + 1),
        Some(Some(StataValue::Numeric(StataNum::Finite(x)))) => plots::plot_number(x, "%9.0g"),
        Some(Some(StataValue::Numeric(StataNum::Missing(code)))) => code.to_string(),
        Some(text) => string_value(text.as_ref()).unwrap_or_default(),
    };
    let labels: Vec<String> = declared.iter().enumerate().map(label).collect();
    let id = |(i, declared): (usize, &bool)| declared.then_some((i + 1) as f64);
    let ids: Vec<Option<f64>> = declared.iter().enumerate().map(id).collect();
    let z = z_crit(level);
    let limit = |side: f64| -> Vec<Option<f64>> {
        let pairs = es.iter().zip(se);
        pairs
            .map(|(es, se)| Some(((*es)? + side * z * (*se)?).clamp(-bound, bound)))
            .collect()
    };
    let storage = whole_storage(&ids, StataStorageType::Long);
    add_or_replace_num_var(session, "_meta_id", storage, &ids, "Study ID")?;
    add_or_replace_str_var(session, "_meta_studylabel", &labels, "Study label")?;
    for (name, values, text) in [
        ("_meta_es", es, es_label.to_string()),
        ("_meta_se", se, format!("Std. err. for {subject}")),
        (
            "_meta_cil",
            &limit(-1.0),
            format!("{level}% lower CI limit for {subject}"),
        ),
        (
            "_meta_ciu",
            &limit(1.0),
            format!("{level}% upper CI limit for {subject}"),
        ),
    ] {
        add_or_replace_num_var(session, name, StataStorageType::Double, values, &text)?;
    }
    Ok(())
}

/// Create `_meta_studysize`.
fn add_study_sizes(
    session: &mut StataSession,
    sizes: &[Option<f64>],
    label: &str,
) -> Result<(), SessionError> {
    let storage = whole_storage(sizes, StataStorageType::Float);
    add_or_replace_num_var(session, "_meta_studysize", storage, sizes, label)?;
    (session.dataset_mut()).set_variable_format("_meta_studysize", "%9.0g")
}

fn add_or_replace_str_var(
    session: &mut StataSession,
    name: &str,
    vals: &[String],
    label: &str,
) -> Result<(), SessionError> {
    if session.dataset().variable(name).is_some() {
        session.dataset_mut().remove_variable(name)?;
    }
    let max_len = vals
        .iter()
        .map(String::len)
        .max()
        .unwrap_or(1)
        .clamp(1, 244);
    let mut col = ColumnData::empty_of_type(StataStorageType::Str(max_len as u16), vals.len());
    for (i, s) in vals.iter().enumerate() {
        col.set_value(i, StataValue::Str(s.clone()))?;
    }
    let mut var = StataVariable::new(name, col);
    var.label = Some(label.to_string());
    session.dataset_mut().add_variable(var)?;
    Ok(())
}

fn z_crit(level: f64) -> f64 {
    let alpha = 1.0 - level / 100.0;
    Normal::new(0.0, 1.0)
        .expect("std normal")
        .inverse_cdf(1.0 - 0.5 * alpha)
}

fn t_crit(df: f64, level: f64) -> f64 {
    if !(df > 0.0 && df.is_finite()) {
        return z_crit(level);
    }
    let alpha = 1.0 - level / 100.0;
    super::postest::invttail(df, 0.5 * alpha)
}

fn parse_se_option(arg: Option<&str>) -> Result<SeAdj, SessionError> {
    let raw = arg.unwrap_or("").trim();
    let (main, sub) = split_options(raw);
    match (main.trim(), sub.trim()) {
        ("", "") => Ok(SeAdj::Default),
        (m, "") if abbrev(m, "khartung", 2) => Ok(SeAdj::Khartung),
        (m, t) if abbrev(m, "khartung", 2) && abbrev(t, "truncated", 5) => {
            Ok(SeAdj::TruncatedKhartung)
        }
        _ => Err(SessionError::runtime(
            198,
            format!("option se({raw}) not allowed"),
        )),
    }
}

/// Parse the model options `random[(method)]`, `common[(method)]`, and `fixed[(method)]` of the
/// `meta` commands; two of them are `r(184)`. When `common`/`fixed` names no method, `*method`
/// stays `None` so the caller can resolve the binary Mantel-Haenszel vs inverse-variance default.
/// `common_methods` is false where `common` and `fixed` take no method (black-box Stata 19.5
/// `r(198)`): `meta set`, `meta regress`, `meta bias`, and `meta trimfill`.
fn parse_model_option(
    lower: &str,
    arg: Option<&str>,
    common_methods: bool,
    model: &mut Option<MetaModelKind>,
    method: &mut Option<MetaMethod>,
) -> Result<bool, SessionError> {
    let kind = match lower {
        "common" => MetaModelKind::Common,
        "fixed" => MetaModelKind::Fixed,
        "random" => MetaModelKind::Random,
        _ => return Ok(false),
    };
    if model.is_some() {
        return Err(SessionError::runtime(
            184,
            "options random(), common, and fixed may not be combined",
        ));
    }
    let random = kind == MetaModelKind::Random;
    let given = arg
        .filter(|a| !a.trim().is_empty())
        .map(MetaMethod::parse)
        .transpose()?;
    if let Some(m) = given
        && (random == m.is_common_effect() || !(random || common_methods))
    {
        return Err(SessionError::runtime(
            198,
            format!("method {} not allowed with {lower}()", m.stata_name()),
        ));
    }
    *model = Some(kind);
    *method = given.or(random.then_some(MetaMethod::Reml));
    Ok(true)
}

// ---------------------------------------------------------------------------------------------
// Core mixed-effects meta-analysis / meta-regression linear algebra engine
// ---------------------------------------------------------------------------------------------

/// Solve symmetric positive-definite `A x = b` (`p x p`) and also return `(x, A^{-1}, log|A|)`
/// via Cholesky decomposition.
fn cholesky_solve_inv_logdet(a: &[f64], b: &[f64], p: usize) -> Option<(Vec<f64>, Vec<f64>, f64)> {
    if p == 0 {
        return Some((Vec::new(), Vec::new(), 0.0));
    }
    let mut l = vec![0.0; p * p];
    let mut log_det = 0.0_f64;
    for i in 0..p {
        for j in 0..=i {
            let mut sum = a[i * p + j];
            for k in 0..j {
                sum -= l[i * p + k] * l[j * p + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-30 {
                    return None;
                }
                let d = sum.sqrt();
                l[i * p + j] = d;
                log_det += 2.0 * d.ln();
            } else {
                l[i * p + j] = sum / l[j * p + j];
            }
        }
    }
    // Forward / backward solve for `b`.
    let mut y = vec![0.0; p];
    for i in 0..p {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * p + k] * y[k];
        }
        y[i] = s / l[i * p + i];
    }
    let mut x = vec![0.0; p];
    for i in (0..p).rev() {
        let mut s = y[i];
        for k in (i + 1)..p {
            s -= l[k * p + i] * x[k];
        }
        x[i] = s / l[i * p + i];
    }
    // Inverse `A^{-1} = L^{-T} L^{-1}`.
    let mut linv = vec![0.0; p * p];
    for i in 0..p {
        linv[i * p + i] = 1.0 / l[i * p + i];
        for j in 0..i {
            let mut s = 0.0;
            for k in j..i {
                s -= l[i * p + k] * linv[k * p + j];
            }
            linv[i * p + j] = s / l[i * p + i];
        }
    }
    let mut inv = vec![0.0; p * p];
    for i in 0..p {
        for j in 0..=i {
            let mut s = 0.0;
            for k in i.max(j)..p {
                s += linv[k * p + i] * linv[k * p + j];
            }
            inv[i * p + j] = s;
            inv[j * p + i] = s;
        }
    }
    Some((x, inv, log_det))
}

struct MetaWlsEval {
    b: Vec<f64>,
    xtwx_inv: Vec<f64>,
    log_det_xtwx: f64,
    q_val: f64,
    tr_p: f64,
}

/// Evaluate WLS `b(tau2)`, `(X' W X)^{-1}`, `log|X' W X|`, `Q(tau2) = y' P y`, and `tr(P)` for
/// `w_i = 1 / (v_i + tau2)` on `K x p` design `x` (row-major).
fn eval_meta_wls(
    x: &[f64],
    y: &[f64],
    v: &[f64],
    k: usize,
    p: usize,
    tau2: f64,
) -> Option<MetaWlsEval> {
    let mut xtwx = vec![0.0; p * p];
    let mut xtwy = vec![0.0; p];
    let mut sum_w = 0.0_f64;
    for i in 0..k {
        let denom = v[i] + tau2;
        if denom <= 0.0 || !denom.is_finite() {
            continue;
        }
        let wi = 1.0 / denom;
        sum_w += wi;
        let xr = &x[i * p..(i + 1) * p];
        for a in 0..p {
            xtwy[a] += wi * xr[a] * y[i];
            let wxa = wi * xr[a];
            for b in 0..=a {
                xtwx[a * p + b] += wxa * xr[b];
            }
        }
    }
    for a in 0..p {
        for b in 0..a {
            xtwx[b * p + a] = xtwx[a * p + b];
        }
    }
    let (b, inv, log_det) = cholesky_solve_inv_logdet(&xtwx, &xtwy, p)?;
    let mut q_val = 0.0_f64;
    let mut tr_wx_inv_xw = 0.0_f64;
    for i in 0..k {
        let denom = v[i] + tau2;
        if denom <= 0.0 || !denom.is_finite() {
            continue;
        }
        let wi = 1.0 / denom;
        let xr = &x[i * p..(i + 1) * p];
        let mut fit = 0.0;
        let mut quad = 0.0;
        for a in 0..p {
            fit += xr[a] * b[a];
            let mut tmp = 0.0;
            for c in 0..p {
                tmp += inv[a * p + c] * xr[c];
            }
            quad += xr[a] * tmp;
        }
        let r = y[i] - fit;
        q_val += wi * r * r;
        tr_wx_inv_xw += wi * wi * quad;
    }
    Some(MetaWlsEval {
        b,
        xtwx_inv: inv,
        log_det_xtwx: log_det,
        q_val: q_val.max(0.0),
        tr_p: (sum_w - tr_wx_inv_xw).max(0.0),
    })
}

#[derive(Clone)]
struct MetaFitResult {
    b: Vec<f64>,
    v_mat: Vec<f64>,
    tau2: f64,
    q: f64,
    df_q: usize,
    p_q: f64,
    i2: f64,
    h2: f64,
    q_kh_sum: f64,
    qkh: f64,
    ll_reml: f64,
    ll_ml: f64,
    converged: bool,
}

/// `(H^2, I^2)` from Cochran's `Q`: those of the common- and fixed-effects models, where a study
/// alone has no heterogeneity.
fn q_heterogeneity(q: f64, df: usize) -> (f64, f64) {
    if df == 0 || q.is_nan() || q <= 0.0 {
        return (1.0, 0.0);
    }
    let df = df as f64;
    ((q / df).max(1.0), 100.0 * ((q - df) / q).max(0.0))
}

impl MetaFitResult {
    /// The result of `k` studies that have no estimate.
    fn missing(k: usize, model: MetaModelKind) -> Self {
        let none = f64::NAN;
        let (h2, i2) = if model == MetaModelKind::Random {
            (none, none)
        } else {
            q_heterogeneity(none, 0)
        };
        Self {
            b: vec![none],
            v_mat: vec![none],
            tau2: 0.0,
            q: none,
            df_q: k.saturating_sub(1),
            p_q: none,
            i2,
            h2,
            q_kh_sum: none,
            qkh: none,
            ll_reml: none,
            // Black-box Stata 19.5: only the constant is left.
            ll_ml: -0.5 * k as f64 * std::f64::consts::TAU.ln(),
            converged: true,
        }
    }
}

/// Hedges' `tau^2`: unweighted OLS `e'e` minus `sum_i (1 - h_ii) v_i`, divided by `K - p`.
fn hedges_tau2(x: &[f64], y: &[f64], v: &[f64], k: usize, p: usize) -> Result<f64, SessionError> {
    let ols = eval_meta_wls(x, y, &vec![1.0; k], k, p, 0.0)
        .ok_or_else(|| SessionError::runtime(430, "singular design matrix in Hedges estimator"))?;
    let expected: f64 = x
        .chunks(p)
        .zip(v)
        .map(|(row, vi)| (1.0 - quad_form(&ols.xtwx_inv, row, row, p)) * vi)
        .sum();
    // The residuals of a perfect fit are rounding noise.
    let noise = 1e-28 * y.iter().map(|yi| yi * yi).sum::<f64>();
    let rss = if ols.q_val > noise { ols.q_val } else { 0.0 };
    Ok(((rss - expected) / (k - p) as f64).max(0.0))
}

/// `a' M b` for a row-major `p x p` matrix `m`.
fn quad_form(m: &[f64], a: &[f64], b: &[f64], p: usize) -> f64 {
    let row = |i: usize| -> f64 { (0..p).map(|j| m[i * p + j] * b[j]).sum() };
    (0..p).map(|i| a[i] * row(i)).sum()
}

/// Score and expected information of `tau^2` at `t` (REML, ML, or the empirical Bayes equation).
fn tau2_score(
    x: &[f64],
    y: &[f64],
    v: &[f64],
    p: usize,
    t: f64,
    method: MetaMethod,
) -> Option<(f64, f64)> {
    // A study without sampling variance has no finite weight at `t = 0`.
    if v.iter().any(|vi| vi + t <= 0.0) {
        return None;
    }
    let k = v.len();
    let fit = eval_meta_wls(x, y, v, k, p, t)?;
    let w: Vec<f64> = v.iter().map(|vi| 1.0 / (vi + t)).collect();
    if matches!(method, MetaMethod::Eb | MetaMethod::Pmandel) {
        let kf = k as f64;
        let score = kf / (kf - p as f64) * fit.q_val - kf;
        return Some((0.5 * score, 0.5 * w.iter().sum::<f64>()));
    }
    // `y'PPy = sum (w_i r_i)^2`, as `Py = W r`.
    let ypp: f64 = (x.chunks(p).zip(y).zip(&w))
        .map(|((row, yi), wi)| {
            let fitted: f64 = row.iter().zip(&fit.b).map(|(a, b)| a * b).sum();
            (wi * (yi - fitted)).powi(2)
        })
        .sum();
    let sum_w2: f64 = w.iter().map(|wi| wi * wi).sum();
    if method == MetaMethod::Ml {
        return Some((0.5 * (ypp - w.iter().sum::<f64>()), 0.5 * sum_w2));
    }
    // `tr(PP) = tr(W^2) - 2 tr(A X'W^3 X) + tr(A X'W^2 X A X'W^2 X)` with `A = (X'WX)^{-1}`.
    let mut m2 = vec![0.0; p * p];
    let mut trace_w3 = 0.0;
    for (row, wi) in x.chunks(p).zip(&w) {
        trace_w3 += wi.powi(3) * quad_form(&fit.xtwx_inv, row, row, p);
        for a in 0..p {
            for b in 0..p {
                m2[a * p + b] += wi * wi * row[a] * row[b];
            }
        }
    }
    let product = |a: usize, b: usize| -> f64 {
        (0..p)
            .map(|c| fit.xtwx_inv[a * p + c] * m2[c * p + b])
            .sum()
    };
    let mut trace_m2 = 0.0;
    for a in 0..p {
        for b in 0..p {
            trace_m2 += product(a, b) * product(b, a);
        }
    }
    let trace_pp = sum_w2 - 2.0 * trace_w3 + trace_m2;
    Some((0.5 * (ypp - fit.tr_p), 0.5 * trace_pp))
}

/// Where the iterations for `tau^2` ended.
struct Tau2Path {
    tau2: f64,
    /// The iterate before it (itself when there was no step).
    previous: f64,
    converged: bool,
}

/// `tau^2` of the iterative methods, on the path of Stata 19.5 (black-box, `iterate(#)` by
/// `iterate(#)`): Fisher scoring from the Hedges estimate or `from()`. A step below zero is halved
/// until it is not, and a start at zero that cannot move restarts at 0.1. The path ends once the
/// step is small both relative to `1 + tau^2` (`tolerance()`) and in units of the information
/// (`nrtolerance()`), so an estimate on the boundary is a small positive number.
fn scoring_tau2(
    x: &[f64],
    y: &[f64],
    v: &[f64],
    k: usize,
    p: usize,
    method: MetaMethod,
    iter: Tau2Iter,
) -> Result<Tau2Path, SessionError> {
    let mut t = match iter.from {
        Some(t) => t,
        None => hedges_tau2(x, y, v, k, p)?,
    };
    let mut previous = t;
    let end = |tau2, previous, converged| Tau2Path {
        tau2,
        previous,
        converged,
    };
    // The start counts as a step of one with an unknown score.
    let (mut step, mut nr) = (1.0_f64, f64::INFINITY);
    for left in (0..=iter.max.unwrap_or(100)).rev() {
        if iter.done(t, step, nr) {
            return Ok(end(t, previous, true));
        }
        let Some((score, info)) = tau2_score(x, y, v, p, t, method) else {
            break;
        };
        step = score / info;
        if left == 0 || !step.is_finite() {
            break;
        }
        if t == 0.0 && step < 0.0 {
            step = 0.1;
        }
        while t + step < 0.0 {
            step /= 2.0;
        }
        previous = t;
        t += step;
        nr = step * step * info;
    }
    if iter.max.is_none() {
        return Err(SessionError::runtime(430, "convergence not achieved"));
    }
    Ok(end(t, previous, false))
}

/// Universal mixed-effects / fixed-effects meta-analysis & meta-regression solver.
#[allow(clippy::too_many_lines)]
#[allow(clippy::too_many_arguments)]
fn fit_meta_model(
    x: &[f64],
    y: &[f64],
    se: &[f64],
    k: usize,
    p: usize,
    model: MetaModelKind,
    method: MetaMethod,
    opts: impl Into<FitOpts>,
) -> Result<MetaFitResult, SessionError> {
    let opts = opts.into();
    if k == 0 || p == 0 || k < p {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }
    let v: Vec<f64> = se.iter().map(|&s| s * s).collect();
    let has_zero_v = v.iter().any(|&vi| vi <= 0.0);
    let df_q = k.saturating_sub(p);
    // Black-box Stata 19.5: studies that all lack a sampling variance still have an estimate when
    // their effect sizes differ and the method finds `tau^2 > 0`; only their `Q` is missing.
    let exact = p == 1 && v.iter().all(|vi| *vi == 0.0);
    let (q0, tr_p0) = if exact {
        (f64::NAN, 0.0)
    } else {
        let wls0 = eval_meta_wls(x, y, &v, k, p, 0.0)
            .ok_or_else(|| SessionError::runtime(430, "singular design matrix in meta model"))?;
        (wls0.q_val, wls0.tr_p)
    };
    let p_q = if df_q > 0 && !exact {
        chi2_tail(df_q as f64, q0)
    } else {
        f64::NAN
    };

    // Estimate `tau^2 >= 0`.
    let mut converged = true;
    let mut previous = None;
    let tau2 = if model != MetaModelKind::Random || df_q == 0 {
        0.0
    } else {
        let df_f = df_q as f64;
        match method {
            MetaMethod::Invvariance | MetaMethod::Ivariance | MetaMethod::Mhaenszel => 0.0,
            MetaMethod::Dlaird => {
                // When any study has `v_i == 0` (e.g. double-zero `rdiff`), `1/v_i = +inf` so
                // `tr(P) = +inf` and DerSimonian-Laird yields `tau^2 = 0` matching Stata 19.5.
                if has_zero_v || tr_p0 <= 0.0 {
                    0.0
                } else {
                    ((q0 - df_f) / tr_p0).max(0.0)
                }
            }
            MetaMethod::Hschmidt => {
                let sum_w0: f64 = v.iter().filter(|&&vi| vi > 0.0).map(|&vi| 1.0 / vi).sum();
                if has_zero_v || sum_w0 <= 0.0 {
                    0.0
                } else {
                    ((q0 - k as f64) / sum_w0).max(0.0)
                }
            }
            MetaMethod::Hedges => hedges_tau2(x, y, &v, k, p)?,
            MetaMethod::Sjonkman => {
                // Sidik & Jonkman (2005, 2007): initial `tau_0^2 = sum_i (y_i - y_bar)^2 / K`
                // (marginal variance around sample mean `y_bar`, even in meta-regression).
                let y_bar = y.iter().copied().sum::<f64>() / k as f64;
                let tau0_2 = y.iter().map(|&yi| (yi - y_bar).powi(2)).sum::<f64>() / k as f64;
                if tau0_2 <= 1e-30 {
                    0.0
                } else {
                    let q_weights_v: Vec<f64> = v.iter().map(|&vi| vi / tau0_2 + 1.0).collect();
                    let wls_sj = eval_meta_wls(x, y, &q_weights_v, k, p, 0.0).ok_or_else(|| {
                        SessionError::runtime(
                            430,
                            "singular design matrix in Sidik-Jonkman estimator",
                        )
                    })?;
                    (wls_sj.q_val / df_f).max(0.0)
                }
            }
            MetaMethod::Reml | MetaMethod::Ml | MetaMethod::Eb | MetaMethod::Pmandel => {
                let path = scoring_tau2(x, y, &v, k, p, method, opts.iter)?;
                converged = path.converged;
                previous = Some(path.previous);
                path.tau2
            }
        }
    };
    if !tau2.is_finite() {
        converged = false;
    }
    if exact && tau2 == 0.0 {
        return Ok(MetaFitResult {
            converged,
            ..MetaFitResult::missing(k, model)
        });
    }

    let final_wls = eval_meta_wls(x, y, &v, k, p, tau2)
        .ok_or_else(|| SessionError::runtime(430, "singular design matrix at final tau^2"))?;
    let q_kh_sum = final_wls.q_val;
    let qkh = if df_q > 0 {
        q_kh_sum / df_q as f64
    } else {
        f64::NAN
    };

    // Scale VCE for Knapp-Hartung if requested.
    let v_scale = match opts.se_adj {
        _ if df_q == 0 => 1.0,
        SeAdj::Default => 1.0,
        SeAdj::Khartung => qkh,
        SeAdj::TruncatedKhartung => qkh.max(1.0),
    };
    let v_mat: Vec<f64> = final_wls.xtwx_inv.iter().map(|&c| c * v_scale).collect();

    // Heterogeneity `H^2` and `I^2` (exact black-box Stata 19.5 formulas). Random-effects models
    // have none when too few studies with a sampling variance are left to give a typical one.
    let with_variance = v.iter().filter(|vi| **vi > 0.0).count();
    let random = model == MetaModelKind::Random;
    let (h2, i2) = if (df_q == 0 && (random || p > 1)) || (random && with_variance <= p) {
        (f64::NAN, f64::NAN)
    } else if has_zero_v
        && model == MetaModelKind::Random
        && matches!(method, MetaMethod::Dlaird | MetaMethod::Hschmidt)
    {
        (1.0, 0.0)
    } else if !random || method == MetaMethod::Dlaird {
        q_heterogeneity(q0, df_q)
    } else {
        let s2_typ = if tr_p0 > 0.0 {
            df_q as f64 / tr_p0
        } else {
            0.0
        };
        if s2_typ > 0.0 {
            let h = 1.0 + tau2 / s2_typ;
            let i = 100.0 * tau2 / (tau2 + s2_typ);
            (h, i)
        } else {
            (1.0, 0.0)
        }
    };

    let sum_log_v: f64 = v.iter().map(|&vi| (vi + tau2).max(1e-300).ln()).sum();
    // Black-box Stata 19.5: `log|X'WX|` and the residual sum are those of the iterate before the
    // last step.
    let (log_det, q_ll) = match previous.and_then(|t| eval_meta_wls(x, y, &v, k, p, t)) {
        Some(before) => (before.log_det_xtwx, before.q_val),
        None => (final_wls.log_det_xtwx, q_kh_sum),
    };
    let ll_reml = -0.5 * ((df_q as f64) * (2.0 * PI).ln() + sum_log_v + log_det + q_ll);
    let ll_ml = -0.5 * ((k as f64) * (2.0 * PI).ln() + sum_log_v + q_ll);

    Ok(MetaFitResult {
        b: final_wls.b,
        v_mat,
        tau2,
        q: q0,
        df_q,
        p_q,
        i2,
        h2,
        q_kh_sum,
        qkh,
        ll_reml,
        ll_ml,
        converged,
    })
}

/// The Mantel-Haenszel weight of a study.
fn mh_weight([a, b, c, d]: [f64; 4], estype: &str) -> f64 {
    let n = a + b + c + d;
    match estype {
        "lnoratio" => b * c / n,
        "lnrratio" => c * (a + b) / n,
        _ => (a + b) * (c + d) / n,
    }
}

/// Fit Mantel-Haenszel pooled summary on 2x2 binary study counts `(a, b, c, d)` (zero-cell
/// adjusted for `lnoratio`/`lnrratio`, unadjusted for `rdiff`), returning a `MetaFitResult`
/// matching Stata 19.5's Robins-Breslow-Greenland (1986) / Greenland-Robins (1985) / Sato (1989)
/// formulas and Cochran's `Q = sum_{se_i > 0} (es_i - theta_mh)^2 / se_i^2`.
fn summarize_mhaenszel_slice(
    es: &[f64],
    se: &[f64],
    cells: &[[f64; 4]],
    estype: &str,
) -> Result<MetaFitResult, SessionError> {
    let k = es.len();
    if k == 0 || cells.len() != k {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let (theta, var_th) = match estype {
        "lnoratio" => {
            let mut r_num = 0.0_f64;
            let mut r_sum = 0.0_f64;
            let mut s_sum = 0.0_f64;
            let mut pr_sum = 0.0_f64;
            let mut ps_qr_sum = 0.0_f64;
            let mut qs_sum = 0.0_f64;
            for (&[a, b, c, d], &ei) in cells.iter().zip(es.iter()) {
                let nt = a + b + c + d;
                if nt <= 0.0 {
                    continue;
                }
                let p_i = (a + d) / nt;
                let q_i = (b + c) / nt;
                let r_i = (a * d) / nt;
                let s_i = (b * c) / nt;
                r_num += if s_i > 0.0 && ei.is_finite() {
                    s_i * ei.exp()
                } else {
                    r_i
                };
                r_sum += r_i;
                s_sum += s_i;
                pr_sum += p_i * r_i;
                ps_qr_sum += p_i * s_i + q_i * r_i;
                qs_sum += q_i * s_i;
            }
            if r_num <= 0.0 || r_sum <= 0.0 || s_sum <= 0.0 {
                return Err(SessionError::runtime(
                    430,
                    "cannot compute Mantel-Haenszel log odds-ratio",
                ));
            }
            let th = (r_num / s_sum).ln();
            let v = pr_sum / (2.0 * r_sum * r_sum)
                + ps_qr_sum / (2.0 * r_sum * s_sum)
                + qs_sum / (2.0 * s_sum * s_sum);
            (th, v.max(0.0))
        }
        "lnrratio" => {
            let mut r_num = 0.0_f64;
            let mut r_sum = 0.0_f64;
            let mut s_sum = 0.0_f64;
            let mut p_sum = 0.0_f64;
            for (&[a, b, c, d], &ei) in cells.iter().zip(es.iter()) {
                let n1 = a + b;
                let n2 = c + d;
                let nt = n1 + n2;
                if nt <= 0.0 {
                    continue;
                }
                let r_i = a * n2 / nt;
                let s_i = c * n1 / nt;
                r_num += if s_i > 0.0 && ei.is_finite() {
                    s_i * ei.exp()
                } else {
                    r_i
                };
                r_sum += r_i;
                s_sum += s_i;
                p_sum += (n1 * n2 * (a + c) - a * c * nt) / (nt * nt);
            }
            if r_num <= 0.0 || r_sum <= 0.0 || s_sum <= 0.0 {
                return Err(SessionError::runtime(
                    430,
                    "cannot compute Mantel-Haenszel log risk-ratio",
                ));
            }
            let th = (r_num / s_sum).ln();
            let v = (p_sum / (r_sum * s_sum)).max(0.0);
            (th, v)
        }
        "rdiff" => {
            let mut w_sum = 0.0_f64;
            let mut num = 0.0_f64;
            let mut j_sum = 0.0_f64;
            for &[a, b, c, d] in cells {
                let n1 = a + b;
                let n2 = c + d;
                let nt = n1 + n2;
                if n1 <= 0.0 || n2 <= 0.0 || nt <= 0.0 {
                    continue;
                }
                w_sum += n1 * n2 / nt;
                num += (a * n2 - c * n1) / nt;
                j_sum += (a * b * n2.powi(3) + c * d * n1.powi(3)) / (n1 * n2 * nt * nt);
            }
            if w_sum <= 0.0 {
                return Err(SessionError::runtime(
                    430,
                    "cannot compute Mantel-Haenszel risk difference",
                ));
            }
            let th = num / w_sum;
            let v = (j_sum / (w_sum * w_sum)).max(0.0);
            (th, v)
        }
        other => {
            return Err(SessionError::runtime(
                184,
                format!("mhaenszel not allowed for effect size {other}"),
            ));
        }
    };
    let df_q = k.saturating_sub(1);
    let mut q_val = 0.0_f64;
    for (&ei, &si) in es.iter().zip(se.iter()) {
        if si > 0.0 && si.is_finite() {
            let diff = ei - theta;
            q_val += (diff * diff) / (si * si);
        }
    }
    let p_q = if df_q > 0 {
        chi2_tail(df_q as f64, q_val)
    } else {
        f64::NAN
    };
    let (h2, i2) = q_heterogeneity(q_val, df_q);
    Ok(MetaFitResult {
        b: vec![theta],
        v_mat: vec![var_th],
        tau2: 0.0,
        q: q_val,
        df_q,
        p_q,
        i2,
        h2,
        q_kh_sum: q_val,
        qkh: if df_q > 0 {
            q_val / df_q as f64
        } else {
            f64::NAN
        },
        ll_reml: f64::NAN,
        ll_ml: f64::NAN,
        converged: true,
    })
}

/// Extract zero-cell-adjusted (for `lnoratio`/`lnrratio`) or raw (for `rdiff`) 2x2 counts for the
/// given dataset row indices when Mantel-Haenszel pooling is active.
fn collect_mh_cells(session: &StataSession, rows: &[usize]) -> Result<Vec<[f64; 4]>, SessionError> {
    let ds = session.dataset();
    let mut cols = Vec::with_capacity(4);
    for char in [
        "_meta_n11var",
        "_meta_n12var",
        "_meta_n21var",
        "_meta_n22var",
    ] {
        let name = ds.characteristic("_dta", char).ok_or_else(|| {
            SessionError::runtime(198, "mhaenszel requires binary meta esize data")
        })?;
        let var = ds
            .variable(name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?;
        cols.push(var.data());
    }
    // Black-box Stata 19.5: Mantel-Haenszel cell weights / RBG / GR variance only take the
    // zero-cell adjustment when at least one study of the declaration has a zero cell, which is
    // when it was recorded; otherwise even `zerocells(#, all)` keeps unadjusted cell weights while
    // `summarize_mhaenszel_slice` combines `s_i * exp(_meta_es_i)` for `theta`.
    let zero_cells = ZeroCells::declared(session);
    rows.iter()
        .map(|&row| {
            let mut cell = [0.0; 4];
            for (v, col) in cell.iter_mut().zip(&cols) {
                let Some(StataNum::Finite(x)) = col.get_num(row) else {
                    return Err(SessionError::runtime(
                        459,
                        "missing 2x2 cell counts for Mantel-Haenszel estimation",
                    ));
                };
                *v = x;
            }
            Ok(match &zero_cells {
                Some(adj) => adj.adjust(cell, true),
                None => cell,
            })
        })
        .collect()
}

/// `zerocells()`: how `lnoratio` and `lnrratio` treat 2x2 tables with an empty cell.
struct ZeroCells {
    /// `only0`, `all`, `allif0`, `none`, or `tacc`.
    mode: &'static str,
    /// The amount, as typed.
    text: String,
    add: f64,
}

impl Default for ZeroCells {
    fn default() -> Self {
        Self {
            mode: "only0",
            text: "0.5".to_string(),
            add: 0.5,
        }
    }
}

impl ZeroCells {
    const MODES: [&'static str; 5] = ["only0", "all", "allif0", "none", "tacc"];

    /// `#[, only0|all|allif0]`, `none`, or `tacc`.
    fn parse(raw: &str) -> Result<Self, SessionError> {
        let bad = || SessionError::runtime(198, format!("invalid zerocells({raw}) specification"));
        let (main, sub) = match raw.split_once(',') {
            Some((main, sub)) => (main.trim(), Some(sub.trim())),
            None => (raw.trim(), None),
        };
        let mode = |name: &str| Self::MODES.into_iter().find(|m| *m == name);
        if matches!(main, "none" | "tacc") {
            return Ok(Self {
                mode: mode(main).filter(|_| sub.is_none()).ok_or_else(bad)?,
                text: String::new(),
                add: 0.0,
            });
        }
        let mut out = Self::default();
        if let Some(sub) = sub.filter(|s| !s.is_empty()) {
            out.mode = mode(sub)
                .filter(|m| !matches!(*m, "none" | "tacc"))
                .ok_or_else(bad)?;
        }
        if !main.is_empty() {
            out.add = main.parse().map_err(|_| bad())?;
            out.text = main.to_string();
            if !(0.0..1.0).contains(&out.add) {
                return Err(SessionError::runtime(
                    9,
                    "zerocells() must be at least 0 and less than 1",
                ));
            }
        }
        Ok(out)
    }

    /// The adjustment `meta esize` recorded, which it does only when a study has a zero cell.
    fn declared(session: &StataSession) -> Option<Self> {
        let ds = session.dataset();
        let mode = ds.characteristic("_dta", "_meta_zcadj")?;
        let text = ds.characteristic("_dta", "_meta_zcvalue").unwrap_or("");
        Some(Self {
            mode: Self::MODES.into_iter().find(|m| *m == mode)?,
            text: text.to_string(),
            add: text.parse().unwrap_or(0.0),
        })
    }

    /// The cells to use for one study; `any_zero` tells whether some study has a zero cell.
    fn adjust(&self, cell: [f64; 4], any_zero: bool) -> [f64; 4] {
        let apply = match self.mode {
            "none" => false,
            "all" => true,
            "allif0" => any_zero,
            _ => cell.contains(&0.0),
        };
        if !apply {
            return cell;
        }
        let [a, b, c, d] = cell;
        let (treated, control) = if self.mode == "tacc" {
            // Treatment-arm continuity correction: each arm's share of the study.
            let n = a + b + c + d;
            ((a + b) / n, (c + d) / n)
        } else {
            (self.add, self.add)
        };
        [a + treated, b + treated, c + control, d + control]
    }
}

/// The `if` and `in` of a command that takes no varlist.
#[allow(clippy::type_complexity)]
fn no_varlist(
    main: &str,
) -> Result<(Option<String>, Option<crate::commands::InRange>), SessionError> {
    let (vars, if_expr, in_range) = extract_if_in(main)?;
    if !vars.trim().is_empty() {
        return Err(SessionError::runtime(101, "varlist not allowed"));
    }
    Ok((if_expr, in_range))
}

/// Fit an intercept-only meta summary on `(es, se)`. Black-box Stata 19.5: when some of them are
/// missing (group estimates), `tau^2` is zero and the others are pooled with the degrees of freedom
/// of all.
fn summarize_slice(
    es: &[f64],
    se: &[f64],
    model: MetaModelKind,
    method: MetaMethod,
    opts: impl Into<FitOpts>,
) -> Result<MetaFitResult, SessionError> {
    let k = es.len();
    let given = es
        .iter()
        .zip(se)
        .filter(|(e, s)| !(e.is_nan() || s.is_nan()));
    let (known_es, known_se): (Vec<f64>, Vec<f64>) = given.unzip();
    let known = known_es.len();
    let ones = vec![1.0; k];
    if known == 0 {
        return Ok(MetaFitResult::missing(k, model));
    }
    if known == k {
        return fit_meta_model(&ones, es, se, k, 1, model, method, opts);
    }
    let common = (MetaModelKind::Common, MetaMethod::Invvariance);
    let x = &ones[..known];
    let mut fit = fit_meta_model(x, &known_es, &known_se, known, 1, common.0, common.1, opts)?;
    fit.df_q = k - 1;
    fit.p_q = chi2_tail(fit.df_q as f64, fit.q);
    (fit.h2, fit.i2) = match model {
        MetaModelKind::Random if known == 1 => (f64::NAN, f64::NAN),
        MetaModelKind::Random => (1.0, 0.0),
        _ => q_heterogeneity(fit.q, fit.df_q),
    };
    Ok(fit)
}

/// The estimate of a group of `sizes.0` among `sizes.1` studies. Black-box Stata 19.5: a single
/// study without a sampling variance is `r(430)` under the iterative methods, although it is not
/// when it is the whole sample.
fn grouped_estimate(
    theta: f64,
    sizes: (usize, usize),
    model: MetaModelKind,
    method: MetaMethod,
) -> Result<(), SessionError> {
    let alone = sizes.0 == 1 && sizes.1 > 1;
    if alone && theta.is_nan() && model == MetaModelKind::Random && method.iterates() {
        return Err(SessionError::runtime(430, "convergence not achieved"));
    }
    Ok(())
}

/// Sort key of a study: `_meta_id`, missing ones last.
fn study_rank(session: &StataSession, row: usize) -> (bool, Option<MetaGroupKey>) {
    let id = session.dataset().variable("_meta_id");
    let key = id.and_then(|v| meta_group_key(v.data().get(row)));
    (key.is_none(), key)
}

/// Fit an intercept-only meta summary, dispatching to Mantel-Haenszel when `method == Mhaenszel`.
fn summarize_subset(
    es: &[f64],
    se: &[f64],
    cells: Option<&[[f64; 4]]>,
    model: MetaModelKind,
    method: MetaMethod,
    opts: impl Into<FitOpts>,
    estype: &str,
) -> Result<MetaFitResult, SessionError> {
    if method == MetaMethod::Mhaenszel {
        let mh_cells = cells.ok_or_else(|| {
            SessionError::runtime(198, "mhaenszel requires binary 2x2 cell counts")
        })?;
        summarize_mhaenszel_slice(es, se, mh_cells, estype)
    } else {
        summarize_slice(es, se, model, method, opts)
    }
}

/// Exact total-ordering grouping key for numeric or string subgroup / cumulative `by()` variables.
#[derive(Debug, Clone)]
enum MetaGroupKey {
    Num(f64),
    Str(String),
}

impl PartialEq for MetaGroupKey {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}

impl Eq for MetaGroupKey {}

impl PartialOrd for MetaGroupKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MetaGroupKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        match (self, other) {
            (Self::Num(a), Self::Num(b)) => a.total_cmp(b),
            (Self::Str(a), Self::Str(b)) => a.cmp(b),
            (Self::Num(_), Self::Str(_)) => std::cmp::Ordering::Less,
            (Self::Str(_), Self::Num(_)) => std::cmp::Ordering::Greater,
        }
    }
}

fn meta_group_key(val: Option<StataValue>) -> Option<MetaGroupKey> {
    match val {
        Some(StataValue::Numeric(StataNum::Finite(v))) => Some(MetaGroupKey::Num(v)),
        val => string_value(val.as_ref())
            .filter(|s| !s.is_empty())
            .map(MetaGroupKey::Str),
    }
}

/// Text of a string value, whatever its storage type.
fn string_value(val: Option<&StataValue>) -> Option<String> {
    let bytes = val?.as_bytes_if_string()?;
    Some(String::from_utf8_lossy(bytes).into_owned())
}

/// Resolve effective `(model, method)` for IV/RE-only meta subcommands (`meta regress`,
/// `meta bias`, `meta trimfill`), rejecting explicit `mhaenszel` and mapping an inherited
/// binary Mantel-Haenszel declaration cleanly to `invvariance`.
fn resolve_non_mh_model_method(
    decl: &MetaDecl,
    model_opt: Option<MetaModelKind>,
    method_opt: Option<MetaMethod>,
    cmd_name: &str,
) -> Result<(MetaModelKind, MetaMethod), SessionError> {
    if method_opt == Some(MetaMethod::Mhaenszel) {
        return Err(SessionError::runtime(
            198,
            format!("mhaenszel not allowed with {cmd_name}"),
        ));
    }
    let eff_model = model_opt.unwrap_or(decl.model);
    let eff_method = match (model_opt, method_opt) {
        (_, Some(m)) => m,
        (Some(MetaModelKind::Random), None) => MetaMethod::Reml,
        (Some(MetaModelKind::Common | MetaModelKind::Fixed), None) => MetaMethod::Invvariance,
        (None, None) => {
            if decl.method == MetaMethod::Mhaenszel {
                MetaMethod::Invvariance
            } else {
                decl.method
            }
        }
    };
    Ok((eff_model, eff_method))
}

/// `r(res_transf)`: `r(res)` with its first columns (`theta`, `se`, `ci_lb`, `ci_ub`) on the
/// display scale.
fn transformed_res_matrix(res: &StataMatrix, show: &plots::EsDisplay) -> StataMatrix {
    let mut out = res.clone();
    let value = |cell: &MatrixCell| match cell {
        MatrixCell::Finite(v) => *v,
        MatrixCell::Missing(_) => f64::NAN,
    };
    for row in out.values.chunks_exact_mut(res.cols) {
        let [theta, se, lb, ub] = [0, 1, 2, 3].map(|j| value(&row[j]));
        let (lb, ub) = show.scale.interval(lb, ub);
        let shown = [show.scale.apply(theta), show.scale.se(theta, se), lb, ub];
        row[..4].copy_from_slice(&shown.map(matrix_cell));
    }
    let f = if show.transformed { "f" } else { "exp" };
    for (j, name) in [(0, "theta"), (2, "ci_lb"), (3, "ci_ub")] {
        out.col_stripes[j].1 = format!("{f}({name})");
    }
    out
}

fn summary_stats_for_fit(
    fit: &MetaFitResult,
    level: f64,
    se_adj: SeAdj,
    k: usize,
) -> (f64, f64, f64, f64, f64, f64) {
    let theta = fit.b[0];
    let se_th = fit.v_mat[0].sqrt();
    let use_t = se_adj != SeAdj::Default && fit.df_q > 0;
    let crit = if use_t {
        t_crit(fit.df_q as f64, level)
    } else {
        z_crit(level)
    };
    let ci_lb = theta - crit * se_th;
    let ci_ub = theta + crit * se_th;
    let stat = if se_th > 0.0 { theta / se_th } else { f64::NAN };
    let p_val = if k <= 1 && use_t {
        f64::NAN
    } else if use_t {
        two_sided_tail(stat, Some(fit.df_q as f64))
    } else {
        two_sided_tail(stat, None)
    };
    (theta, se_th, ci_lb, ci_ub, stat, p_val)
}

fn matrix_cell(v: f64) -> MatrixCell {
    if v.is_finite() {
        MatrixCell::Finite(v)
    } else {
        MatrixCell::Missing(crate::session::StataMissing::Dot)
    }
}

fn make_matrix(
    rows: usize,
    cols: usize,
    row_names: Vec<String>,
    col_names: Vec<String>,
    vals: &[f64],
) -> StataMatrix {
    StataMatrix {
        rows,
        cols,
        row_stripes: row_names.into_iter().map(|r| (String::new(), r)).collect(),
        col_stripes: col_names.into_iter().map(|c| (String::new(), c)).collect(),
        values: vals.iter().copied().map(matrix_cell).collect(),
        notes: Default::default(),
    }
}

/// `r1`, `r2`, ...: the default row names of a matrix.
fn row_names(n: usize) -> Vec<String> {
    (1..=n).map(|i| format!("r{i}")).collect()
}

// ---------------------------------------------------------------------------------------------
// Top-level `meta` subcommand dispatcher
// ---------------------------------------------------------------------------------------------

pub fn exec_meta(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let done = exec_subcommand(session, rest);
    // Black-box Stata 19.5: a `meta` command that fails leaves no r() results behind.
    if done.is_err() {
        session.r_returns_mut().clear();
    }
    done
}

fn exec_subcommand(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let trimmed = rest.trim();
    if trimmed.is_empty() {
        return Err(SessionError::runtime(198, "meta subcommand required"));
    }
    let (sub_raw, tail) = match trimmed.find(|c: char| c.is_whitespace() || c == ',') {
        Some(idx) => (&trimmed[..idx], trimmed[idx..].trim()),
        None => (trimmed, ""),
    };
    let sub = sub_raw.to_ascii_lowercase();
    // Black-box Stata 19.5: the commands that declare data end with r() empty.
    type Exec = fn(&mut StataSession, &str) -> Result<(), SessionError>;
    let declares = |session: &mut StataSession, exec: Exec| {
        exec(session, tail).inspect(|()| session.r_returns_mut().clear())
    };
    if sub == "set" {
        declares(session, exec_meta_set)
    } else if sub == "esize" {
        declares(session, exec_meta_esize)
    } else if abbrev(&sub, "summarize", 3) {
        exec_meta_summarize(session, tail)
    } else if abbrev(&sub, "regress", 3) {
        exec_meta_regress(session, tail)
    } else if abbrev(&sub, "meregress", 5) {
        meregress::exec_meta_meregress(session, tail)
    } else if sub == "bias" {
        exec_meta_bias(session, tail)
    } else if sub == "trimfill" {
        exec_meta_trimfill(session, tail)
    } else if abbrev(&sub, "update", 2) {
        declares(session, exec_meta_update)
    } else if abbrev(&sub, "query", 1) {
        exec_meta_query(session, tail)
    } else if sub == "clear" {
        if !tail.is_empty() {
            return Err(SessionError::runtime(101, "options not allowed"));
        }
        clear_meta_system_vars(session);
        session.r_returns_mut().clear();
        Ok(())
    } else if abbrev(&sub, "forestplot", 6) {
        plots::exec_meta_forestplot(session, tail)
    } else if abbrev(&sub, "funnelplot", 6) {
        plots::exec_meta_funnelplot(session, tail)
    } else if abbrev(&sub, "galbraithplot", 9) {
        exec_meta_plot(session, "galbraithplot", tail)
    } else if abbrev(&sub, "labbeplot", 5) {
        exec_meta_plot(session, "labbeplot", tail)
    } else {
        Err(SessionError::not_implemented(format!("meta {sub_raw}")))
    }
}

/// The label in `eslabel()`, without quotes; an empty one keeps the label there was.
fn eslabel_arg(arg: Option<&str>) -> Option<String> {
    Some(unquoted(arg?.trim())).filter(|label| !label.is_empty())
}

// ---------------------------------------------------------------------------------------------
// `meta set`
// ---------------------------------------------------------------------------------------------

const DEFAULT_CIVARTOLERANCE: f64 = 1e-6;

/// Options of `meta set`.
const SET_OPTS: &str = "\
    RANDOM[] COMMON[] FIXED[] Level() STUDYLABel() STUDYSIZE() ESLABel() CIVARLEVel() \
    CIVARTOLerance() NOMETASHOW METASHOW";

fn exec_meta_set(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    declare_generic(session, rest, ("Generic ES", "ES"))
}

/// Declare precomputed effect sizes; `default` labels the study variables when `eslabel()` does
/// not.
fn declare_generic(
    session: &mut StataSession,
    rest: &str,
    default: (&str, &str),
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut model: Option<MetaModelKind> = None;
    let mut method: Option<MetaMethod> = None;
    let mut bare = None;
    let default_level = crate::runtime::ado_spine::confidence_level(session);
    let mut level = default_level;
    let mut civarlevel = DEFAULT_CONFIDENCE_LEVEL;
    let mut civartol = DEFAULT_CIVARTOLERANCE;
    let mut studylabel_var: Option<String> = None;
    let mut eslabel_override: Option<String> = None;
    let mut studysize_var: Option<String> = None;
    let mut quiet = false;

    for (key, _, arg) in parse_decl_opts(SET_OPTS, opts_raw)? {
        let arg = arg.trim();
        match key {
            "Level()" => level = parse_level_option(Some(arg))?,
            "CIVARLEVel()" => civarlevel = parse_level_option(Some(arg))?,
            "STUDYLABel()" => studylabel_var = Some(arg.to_string()),
            "STUDYSIZE()" => studysize_var = Some(arg.to_string()),
            "ESLABel()" => eslabel_override = Some(arg.to_string()),
            "CIVARTOLerance()" => {
                let given = match arg {
                    "." => Some(f64::INFINITY),
                    _ => arg.parse::<f64>().ok(),
                };
                civartol = given.filter(|v| *v >= 0.0).ok_or_else(|| {
                    SessionError::runtime(198, format!("invalid civartolerance({arg})"))
                })?;
            }
            "NOMETASHOW" => quiet = true,
            "METASHOW" => {}
            _ => {
                let name = plots::option_word(key);
                parse_model_option(&name, Some(arg), false, &mut model, &mut method)?;
                bare = arg.is_empty().then_some(name);
            }
        }
    }
    if let Some(mt) = method {
        validate_method_for_decl(mt, "Generic", "Generic")?;
    }

    let (vars_raw, if_expr, in_range) = extract_if_in(main_raw)?;
    let mut vars = Vec::new();
    for tok in vars_raw.split_whitespace() {
        vars.extend(crate::commands::resolve_varlist(
            session.dataset(),
            tok,
            false,
        )?);
    }
    let datavars = vars.join(" ");
    if vars.len() != 2 && vars.len() != 3 {
        return Err(SessionError::runtime(
            102,
            "meta set requires 2 variables (es se) or 3 variables (es cil ciu)",
        ));
    }

    let n_obs = session.dataset().n_obs();
    let mask = crate::commands::eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let z_in = z_crit(civarlevel);

    let resolved_slabel = if let Some(ref sv) = studylabel_var {
        let idx = crate::commands::abbreviated_variable_index(session.dataset(), sv)?;
        Some(session.dataset().variables()[idx].name.clone())
    } else {
        None
    };
    let size_var = match &studysize_var {
        None => None,
        Some(name) => {
            if name.split_whitespace().count() > 1 {
                return Err(SessionError::runtime(103, "too many variables specified"));
            }
            let idx = crate::commands::abbreviated_variable_index(session.dataset(), name)?;
            let var = &session.dataset().variables()[idx];
            if !var.data().is_numeric() {
                return Err(SessionError::runtime(
                    109,
                    format!("string variable {name} not allowed in studysize()"),
                ));
            }
            Some(idx)
        }
    };
    let is_string = |name: &String| {
        let var = session.dataset().variable(name);
        var.is_some_and(|v| !v.data().is_numeric())
    };
    if let Some(name) = vars.iter().find(|name| is_string(name)) {
        return Err(SessionError::runtime(
            7,
            format!("string variable {name} not allowed in meta set"),
        ));
    }

    let es_col = session
        .dataset()
        .variable(&vars[0])
        .ok_or_else(|| SessionError::runtime(111, format!("variable {} not found", vars[0])))?
        .data()
        .clone();
    let v1_col = session
        .dataset()
        .variable(&vars[1])
        .ok_or_else(|| SessionError::runtime(111, format!("variable {} not found", vars[1])))?
        .data()
        .clone();
    let v2_col = if vars.len() == 3 {
        Some(
            session
                .dataset()
                .variable(&vars[2])
                .ok_or_else(|| {
                    SessionError::runtime(111, format!("variable {} not found", vars[2]))
                })?
                .data()
                .clone(),
        )
    } else {
        None
    };

    let mut meta_es = vec![None; n_obs];
    let mut meta_se = vec![None; n_obs];

    for i in 0..n_obs {
        if !mask[i] {
            continue;
        }
        let Some(StataNum::Finite(es)) = es_col.get_num(i) else {
            continue;
        };
        if let Some(ref ciu_c) = v2_col {
            let (Some(StataNum::Finite(cil)), Some(StataNum::Finite(ciu))) =
                (v1_col.get_num(i), ciu_c.get_num(i))
            else {
                continue;
            };
            // Black-box Stata 19.5: CIs must be symmetric around `es` within `civartolerance()`
            // (default `1e-6`) measured by `reldif(hi - es, es - lo)`; `civarlevel()` (default
            // 95%) converts input CIs to `_meta_se`, while `level()` computes `_meta_cil`/`_meta_ciu`.
            let d_l = es - cil;
            let d_r = ciu - es;
            let asym = (d_r - d_l).abs() / (d_l.abs().max(d_r.abs()) + 1.0);
            if ciu < cil || d_l < -civartol || d_r < -civartol || asym > civartol {
                return Err(SessionError::runtime(
                    459,
                    "confidence intervals not symmetric",
                ));
            }
            let se = (ciu - cil) / (2.0 * z_in);
            if se <= 0.0 {
                return Err(SessionError::runtime(
                    459,
                    "confidence interval width must be positive in meta set",
                ));
            }
            meta_es[i] = Some(es);
            meta_se[i] = Some(se);
        } else {
            let Some(StataNum::Finite(se)) = v1_col.get_num(i) else {
                continue;
            };
            if se <= 0.0 {
                return Err(SessionError::runtime(
                    459,
                    "standard error must be positive in meta set",
                ));
            }
            meta_es[i] = Some(es);
            meta_se[i] = Some(se);
        }
    }

    let sizes = match size_var {
        None => None,
        Some(idx) => {
            let var = &session.dataset().variables()[idx];
            let (name, col) = (var.name.clone(), var.data());
            let size = |i: usize| match col.get_num(i) {
                Some(StataNum::Finite(n)) => Some(n),
                _ => None,
            };
            // Black-box Stata 19.5: checked for every observation, also outside `if` and `in`.
            if (0..n_obs).any(|i| size(i).is_some_and(|n| n <= 0.0 || n.fract() != 0.0)) {
                return Err(SessionError::runtime(
                    9,
                    format!("study sizes in {name} must be positive integers"),
                ));
            }
            let kept = |i: usize| meta_es[i].and_then(|_| size(i));
            Some((name, (0..n_obs).map(kept).collect::<Vec<_>>()))
        }
    };

    // Black-box Stata 19.5: `_dta[_meta_setcmdline]` has the options in this order, without those
    // at their defaults.
    let number = |name: &str, v: f64, default: f64| {
        (v != default).then(|| format!("{name}({})", plots::plot_number(v, "%9.0g")))
    };
    let named = |name: &str, arg: Option<&String>| arg.map(|a| format!("{name}({a})"));
    let full_model = match (model, method) {
        (Some(MetaModelKind::Random), Some(m)) if bare.is_none() => {
            Some(format!("random({})", m.stata_name()))
        }
        _ => None,
    };
    let options = [
        bare,
        quiet.then(|| "nometashow".to_string()),
        number("level", level, default_level),
        number("civarlevel", civarlevel, DEFAULT_CONFIDENCE_LEVEL),
        full_model,
        named("studylabel", resolved_slabel.as_ref()),
        named("studysize", sizes.as_ref().map(|(name, _)| name)),
        named("eslabel", eslabel_override.as_ref()),
        number("civartolerance", civartol, DEFAULT_CIVARTOLERANCE),
    ];
    let options: Vec<String> = options.into_iter().flatten().collect();
    let target = declared_target(&datavars, if_expr.as_deref(), in_range.as_ref(), n_obs)?;
    let setcmdline = format!("meta set {target}, {}", options.join(" "));
    let setcmdline = setcmdline.trim_end().to_string();

    clear_meta_chars(session);
    // Black-box Stata 19.5: `_meta_es_transf` and `_meta_regweight` of earlier analyses stay.
    drop_vars(
        session,
        &["_meta_weight", "_meta_cil_transf", "_meta_ciu_transf"],
    );
    let declared: Vec<bool> = meta_es.iter().map(Option::is_some).collect();
    let label = eslabel_override.as_deref();
    add_study_vars(
        session,
        &declared,
        resolved_slabel.as_deref(),
        (&meta_es, &meta_se),
        (level, f64::INFINITY),
        (label.unwrap_or(default.0), label.unwrap_or(default.1)),
    )?;
    match sizes {
        Some((_, sizes)) => add_study_sizes(session, &sizes, "sample size per study")?,
        None if session.dataset().variable("_meta_studysize").is_some() => {
            session.dataset_mut().remove_variable("_meta_studysize")?;
        }
        None => {}
    }

    let final_model = model.unwrap_or(MetaModelKind::Random);
    let final_method = method.unwrap_or(match final_model {
        MetaModelKind::Random => MetaMethod::Reml,
        MetaModelKind::Common | MetaModelKind::Fixed => MetaMethod::Invvariance,
    });
    let decl = MetaDecl {
        model: final_model,
        method: final_method,
        level,
        eslabel: eslabel_override
            .clone()
            .unwrap_or_else(|| "Effect size".to_string()),
        studylabel: resolved_slabel
            .clone()
            .unwrap_or_else(|| "Generic".to_string()),
        estype: "Generic".to_string(),
        datatype: "Generic".to_string(),
        esvar: vars[0].clone(),
        sevar: if vars.len() == 2 {
            vars[1].clone()
        } else {
            String::new()
        },
        datavars,
        setcmdline,
        k_total: declared.iter().filter(|d| **d).count(),
    };
    write_meta_chars(session, &decl);
    if quiet {
        (session.dataset_mut()).set_characteristic("_dta", "_meta_show", "nometashow".to_string());
    }
    if let Some(ref esl) = eslabel_override {
        session.dataset_mut().set_characteristic(
            "_dta",
            "_meta_eslabelopt",
            format!("eslabel({esl})"),
        );
    }
    session.write_output_line(&format!(
        "Meta-analysis setting information: {} studies, {} ({})",
        decl.k_total,
        decl.model.phrase(),
        decl.method.label()
    ));
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// `meta esize`
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EsizeKind {
    HedgesG { exact: bool, holkinse: bool },
    CohenD { holkinse: bool },
    Mdiff { unequal: bool },
    GlassDelta2,
    GlassDelta1,
    LnOratio,
    LnRratio,
    Rdiff,
    LnOrPeto,
    FisherZ,
    Corr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EsizeDataKind {
    Continuous,
    Binary,
    Correlation,
}

/// `esize()` names, the letters an abbreviation needs, and their data (black-box Stata 19.5).
const ESIZE_NAMES: [(&str, usize, EsizeDataKind, EsizeKind); 11] = {
    use EsizeDataKind::{Binary, Continuous, Correlation};
    let hedges = EsizeKind::HedgesG {
        exact: false,
        holkinse: false,
    };
    [
        ("hedgesg", 3, Continuous, hedges),
        (
            "cohend",
            3,
            Continuous,
            EsizeKind::CohenD { holkinse: false },
        ),
        ("mdiff", 2, Continuous, EsizeKind::Mdiff { unequal: false }),
        ("glassdelta2", 3, Continuous, EsizeKind::GlassDelta2),
        ("glassdelta1", 11, Continuous, EsizeKind::GlassDelta1),
        ("lnoratio", 4, Binary, EsizeKind::LnOratio),
        ("lnrratio", 4, Binary, EsizeKind::LnRratio),
        ("rdiff", 2, Binary, EsizeKind::Rdiff),
        ("lnorpeto", 8, Binary, EsizeKind::LnOrPeto),
        ("fisherz", 7, Correlation, EsizeKind::FisherZ),
        ("correlation", 4, Correlation, EsizeKind::Corr),
    ]
};

/// `esize(name[, exact holkinse unequal])`: an unknown suboption is `r(198)`, a name unknown or
/// for other data `r(184)`.
fn parse_esize_spec(raw: &str, data_kind: EsizeDataKind) -> Result<EsizeKind, SessionError> {
    let bad = |rc| SessionError::runtime(rc, format!("option esize({raw}) not allowed"));
    let (name, sub) = raw.split_once(',').unwrap_or((raw, ""));
    let name = name.trim();
    let mut found = if name.is_empty() {
        // The default is the first of its data; two variables are proportions unless named.
        let own = ESIZE_NAMES
            .iter()
            .find(|(_, _, data, _)| *data == data_kind);
        own.filter(|_| data_kind != EsizeDataKind::Correlation)
            .ok_or_else(|| SessionError::not_implemented("meta esize, esize(ftukeyprop)"))?
    } else {
        let known = ESIZE_NAMES
            .iter()
            .find(|(full, min, ..)| abbrev(name, full, *min));
        known.ok_or_else(|| bad(if sub.trim().is_empty() { 184 } else { 198 }))?
    }
    .to_owned();
    for word in sub.split_whitespace() {
        let flag = match &mut found.3 {
            EsizeKind::HedgesG { exact, .. } if abbrev(word, "exact", 2) => exact,
            EsizeKind::HedgesG { holkinse, .. } | EsizeKind::CohenD { holkinse }
                if word == "holkinse" =>
            {
                holkinse
            }
            EsizeKind::Mdiff { unequal } if abbrev(word, "unequal", 3) => unequal,
            _ => return Err(bad(198)),
        };
        if std::mem::replace(flag, true) {
            return Err(bad(198));
        }
    }
    if found.2 != data_kind {
        return Err(bad(184));
    }
    Ok(found.3)
}

#[allow(clippy::too_many_lines)]
fn exec_meta_esize(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut model: Option<MetaModelKind> = None;
    let mut method: Option<MetaMethod> = None;
    let mut level = crate::runtime::ado_spine::confidence_level(session);
    let mut studylabel_var: Option<String> = None;
    let mut eslabel_override: Option<String> = None;
    let mut esize_raw: Option<String> = None;
    // `fisherz` or `correlation` typed without `esize()`.
    let mut shorthand: Option<&str> = None;
    let mut zerocells: Option<String> = None;
    let mut quiet = false;

    let (vars_raw, if_expr, in_range) = extract_if_in(main_raw)?;
    let mut vars = Vec::new();
    for tok in vars_raw.split_whitespace() {
        let names = crate::commands::resolve_varlist(session.dataset(), tok, false)?;
        for name in names {
            let var = session.dataset().variable(&name);
            if var.is_some_and(|v| !v.data().is_numeric()) {
                let message = format!("string variable {name} not allowed");
                return Err(SessionError::runtime(109, message));
            }
            vars.push(name);
        }
    }
    let count = |rc, what: &str| Err(SessionError::runtime(rc, format!("too {what} variables")));
    match vars.len() {
        0 => return Err(SessionError::runtime(100, "varlist required")),
        1 => return count(102, "few"),
        2..=6 => {}
        _ => return count(103, "many"),
    }
    for opt in split_option_tokens(opts_raw) {
        let lower = opt.name.clone();
        if parse_model_option(&lower, opt.arg.as_deref(), true, &mut model, &mut method)? {
            continue;
        }
        if is_level_option(&lower) {
            level = parse_level_option(opt.arg.as_deref())?;
        } else if abbrev(&lower, "esize", 2) {
            esize_raw = opt.arg.clone();
        } else if opt.arg.is_none() && lower == "fisherz" && shorthand.is_none() {
            shorthand = Some("fisherz");
        } else if opt.arg.is_none() && abbrev(&lower, "correlation", 4) && shorthand.is_none() {
            shorthand = Some("correlation");
        } else if abbrev(&lower, "studylabel", 8) {
            studylabel_var = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
        } else if abbrev(&lower, "eslabel", 5) {
            eslabel_override = eslabel_arg(opt.arg.as_deref());
        } else if let Some(arg) = opt.arg.as_deref()
            && abbrev(&lower, "zerocells", 8)
        {
            // An empty one asks for the default.
            zerocells = Some(arg.to_string()).filter(|a| !a.trim().is_empty());
        } else if lower == "nometashow" || lower == "metashow" {
            quiet = lower == "nometashow";
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    if let Some(name) = &studylabel_var {
        crate::commands::resolve_varlist(session.dataset(), name, false)?;
    }
    let data_kind = match vars.len() {
        6 => EsizeDataKind::Continuous,
        4 => EsizeDataKind::Binary,
        2 => EsizeDataKind::Correlation,
        _ => {
            return Err(SessionError::runtime(
                459,
                "meta esize requires 2, 4, or 6 variables",
            ));
        }
    };
    let es_kind = parse_esize_spec(esize_raw.as_deref().or(shorthand).unwrap_or(""), data_kind)?;
    if let Some(name) = shorthand
        && parse_esize_spec(name, data_kind)? != es_kind
    {
        return Err(SessionError::option_not_allowed(name));
    }
    if zerocells.is_some() && data_kind != EsizeDataKind::Binary {
        return Err(SessionError::runtime(
            184,
            "zerocells() is only allowed with binary data",
        ));
    }
    let zero_cells = zerocells
        .as_deref()
        .map_or(Ok(ZeroCells::default()), ZeroCells::parse)?;
    if es_kind == EsizeKind::LnRratio && zero_cells.mode == "tacc" {
        return Err(SessionError::runtime(
            198,
            "zerocells(tacc) not allowed with esize(lnrratio)",
        ));
    }
    let is_binary = data_kind == EsizeDataKind::Binary;
    let n_obs = session.dataset().n_obs();
    let mask = crate::commands::eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let cols: Vec<ColumnData> = vars
        .iter()
        .map(|v| {
            session
                .dataset()
                .variable(v)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {v} not found")))
                .map(|var| var.data().clone())
        })
        .collect::<Result<_, _>>()?;

    let mut meta_es = vec![None; n_obs];
    let mut meta_se = vec![None; n_obs];
    // Black-box Stata 19.5: every complete study has a size, with an effect size or not.
    let mut sizes = vec![None; n_obs];
    let whole = |n: f64, var: &str| {
        if n.fract() == 0.0 {
            return Ok(());
        }
        let message = format!("sample size variable {var} must contain integers");
        Err(SessionError::runtime(459, message))
    };

    let row_of = |i: usize| -> Option<Vec<f64>> {
        cols.iter()
            .map(|c| match c.get_num(i) {
                Some(StataNum::Finite(x)) => Some(x),
                _ => None,
            })
            .collect()
    };
    let any_zero_row =
        is_binary && (0..n_obs).any(|i| mask[i] && row_of(i).is_some_and(|r| r.contains(&0.0)));

    for i in 0..n_obs {
        if !mask[i] {
            continue;
        }
        let pair: Option<(f64, Option<f64>)> = if data_kind == EsizeDataKind::Correlation {
            let (Some(StataNum::Finite(r_val)), Some(StataNum::Finite(n_val))) =
                (cols[0].get_num(i), cols[1].get_num(i))
            else {
                continue;
            };
            if !(-1.0..=1.0).contains(&r_val) {
                return Err(SessionError::runtime(
                    459,
                    format!("correlation variable {} must be between -1 and 1", vars[0]),
                ));
            }
            if n_val <= 1.0 {
                return Err(SessionError::runtime(
                    459,
                    format!("variable {} must be greater than 1", vars[1]),
                ));
            }
            whole(n_val, &vars[1])?;
            sizes[i] = Some(n_val);
            match es_kind {
                EsizeKind::FisherZ => {
                    let z_es = 0.5 * ((1.0 + r_val) / (1.0 - r_val)).ln();
                    let se = 1.0 / (n_val - 3.0).sqrt();
                    Some((z_es, Some(se)))
                }
                EsizeKind::Corr => {
                    let se = (1.0 - r_val * r_val) / (n_val - 1.0).sqrt();
                    Some((r_val, Some(se)))
                }
                _ => None,
            }
        } else if !is_binary {
            let (
                Some(StataNum::Finite(n1)),
                Some(StataNum::Finite(m1)),
                Some(StataNum::Finite(sd1)),
                Some(StataNum::Finite(n2)),
                Some(StataNum::Finite(m2)),
                Some(StataNum::Finite(sd2)),
            ) = (
                cols[0].get_num(i),
                cols[1].get_num(i),
                cols[2].get_num(i),
                cols[3].get_num(i),
                cols[4].get_num(i),
                cols[5].get_num(i),
            )
            else {
                continue;
            };
            if n1 <= 0.0 || n2 <= 0.0 {
                return Err(SessionError::runtime(
                    459,
                    "sample size variables must be positive",
                ));
            }
            if sd1 <= 0.0 || sd2 <= 0.0 {
                return Err(SessionError::runtime(
                    459,
                    "standard deviation variables must be positive",
                ));
            }
            whole(n1, &vars[0])?;
            whole(n2, &vars[3])?;
            sizes[i] = Some(n1 + n2);
            let df = n1 + n2 - 2.0;
            let sp = (((n1 - 1.0) * sd1 * sd1 + (n2 - 1.0) * sd2 * sd2) / df).sqrt();
            match es_kind {
                EsizeKind::CohenD { holkinse } => {
                    let d = (m1 - m2) / sp;
                    let denom = if holkinse { 2.0 * df } else { 2.0 * (n1 + n2) };
                    let var = (n1 + n2) / (n1 * n2) + d * d / denom;
                    Some((d, Some(var.sqrt())))
                }
                EsizeKind::HedgesG { exact, holkinse } => {
                    let d = (m1 - m2) / sp;
                    let j = if exact && df <= 1.0 {
                        f64::NAN
                    } else if exact {
                        (ln_gamma(0.5 * df) - 0.5 * (0.5 * df).ln() - ln_gamma(0.5 * (df - 1.0)))
                            .exp()
                    } else {
                        1.0 - 3.0 / (4.0 * df - 1.0)
                    };
                    let g = j * d;
                    let se = if holkinse {
                        ((n1 + n2) / (n1 * n2) + g * g / (2.0 * (n1 + n2 - 3.94))).sqrt()
                    } else {
                        j * ((n1 + n2) / (n1 * n2) + d * d / (2.0 * (n1 + n2))).sqrt()
                    };
                    Some((g, Some(se)))
                }
                EsizeKind::Mdiff { unequal } => {
                    let es = m1 - m2;
                    let se = if unequal {
                        (sd1 * sd1 / n1 + sd2 * sd2 / n2).sqrt()
                    } else {
                        sp * (1.0 / n1 + 1.0 / n2).sqrt()
                    };
                    Some((es, Some(se)))
                }
                EsizeKind::GlassDelta2 => {
                    let es = (m1 - m2) / sd2;
                    let se_opt = if n2 > 1.0 {
                        Some(((n1 + n2) / (n1 * n2) + es * es / (2.0 * (n2 - 1.0))).sqrt())
                    } else {
                        None
                    };
                    Some((es, se_opt))
                }
                EsizeKind::GlassDelta1 => {
                    let es = (m1 - m2) / sd1;
                    let se_opt = if n1 > 1.0 {
                        Some(((n1 + n2) / (n1 * n2) + es * es / (2.0 * (n1 - 1.0))).sqrt())
                    } else {
                        None
                    };
                    Some((es, se_opt))
                }
                _ => None,
            }
        } else {
            let (
                Some(StataNum::Finite(a)),
                Some(StataNum::Finite(b)),
                Some(StataNum::Finite(c)),
                Some(StataNum::Finite(d)),
            ) = (
                cols[0].get_num(i),
                cols[1].get_num(i),
                cols[2].get_num(i),
                cols[3].get_num(i),
            )
            else {
                continue;
            };
            if a < 0.0 || b < 0.0 || c < 0.0 || d < 0.0 {
                return Err(SessionError::runtime(
                    459,
                    "2x2 cell count variables must be nonnegative",
                ));
            }
            sizes[i] = Some(a + b + c + d);
            let [a, b, c, d] = match es_kind {
                EsizeKind::LnOratio | EsizeKind::LnRratio => {
                    zero_cells.adjust([a, b, c, d], any_zero_row)
                }
                _ => [a, b, c, d],
            };
            let n1 = a + b;
            let n2 = c + d;
            if n1 <= 0.0 || n2 <= 0.0 {
                continue;
            }
            match es_kind {
                EsizeKind::LnOratio => {
                    if a <= 0.0 || b <= 0.0 || c <= 0.0 || d <= 0.0 {
                        continue;
                    }
                    let es = ((a * d) / (b * c)).ln();
                    let se = (1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d).sqrt();
                    Some((es, Some(se)))
                }
                EsizeKind::LnRratio => {
                    if a <= 0.0 || c <= 0.0 {
                        continue;
                    }
                    let es = ((a / n1) / (c / n2)).ln();
                    let se = (b / (a * n1) + d / (c * n2)).sqrt();
                    Some((es, Some(se)))
                }
                EsizeKind::Rdiff => {
                    let p1 = a / n1;
                    let p2 = c / n2;
                    let es = p1 - p2;
                    let se = (p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2)
                        .max(0.0)
                        .sqrt();
                    Some((es, Some(se)))
                }
                EsizeKind::LnOrPeto => {
                    let nt = n1 + n2;
                    if nt <= 1.0 {
                        continue;
                    }
                    let e_val = n1 * (a + c) / nt;
                    let v_val = n1 * n2 * (a + c) * (b + d) / (nt * nt * (nt - 1.0));
                    if v_val <= 0.0 {
                        continue;
                    }
                    let es = (a - e_val) / v_val;
                    let se = 1.0 / v_val.sqrt();
                    Some((es, Some(se)))
                }
                _ => None,
            }
        };
        if let Some((es, se)) = pair {
            meta_es[i] = Some(es).filter(|v| v.is_finite());
            meta_se[i] = se.filter(|v| v.is_finite());
        }
    }

    let resolved_slabel = if let Some(ref sv) = studylabel_var {
        let idx = crate::commands::abbreviated_variable_index(session.dataset(), sv)?;
        Some(session.dataset().variables()[idx].name.clone())
    } else {
        None
    };

    let raw_es_main = esize_raw
        .as_deref()
        .and_then(|s| s.split(',').next())
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    let estype_key = match es_kind {
        EsizeKind::HedgesG { .. } => "hedgesg",
        EsizeKind::CohenD { .. } => "cohend",
        EsizeKind::Mdiff { .. } => "mdiff",
        EsizeKind::GlassDelta2 => {
            if raw_es_main == "glassdelta2" {
                "glassdelta2"
            } else {
                "glassdelta"
            }
        }
        EsizeKind::GlassDelta1 => "glassdelta1",
        EsizeKind::LnOratio => "lnoratio",
        EsizeKind::LnRratio => "lnrratio",
        EsizeKind::Rdiff => "rdiff",
        EsizeKind::LnOrPeto => "lnorpeto",
        EsizeKind::FisherZ => "fisherz",
        EsizeKind::Corr => "correlation",
    };
    let datatype_str = match data_kind {
        EsizeDataKind::Continuous => "continuous",
        EsizeDataKind::Binary => "binary",
        EsizeDataKind::Correlation => "correlation",
    };
    let final_model = model.unwrap_or(MetaModelKind::Random);
    let final_method = method.unwrap_or(match final_model {
        MetaModelKind::Random => MetaMethod::Reml,
        MetaModelKind::Common | MetaModelKind::Fixed => {
            default_common_fixed_method(datatype_str, estype_key)
        }
    });
    validate_method_for_decl(final_method, datatype_str, estype_key)?;
    let (default_eslabel, se_subject) = estype_labels(estype_key);
    let eslabel = eslabel_override.as_deref().unwrap_or(default_eslabel);

    clear_meta_chars(session);
    drop_vars(session, &["_meta_weight"]);
    let declared: Vec<bool> = sizes.iter().map(Option::is_some).collect();
    add_study_vars(
        session,
        &declared,
        resolved_slabel.as_deref(),
        (&meta_es, &meta_se),
        (level, estype_bound(estype_key)),
        (eslabel, eslabel_override.as_deref().unwrap_or(se_subject)),
    )?;
    add_study_sizes(session, &sizes, "Sample size per study")?;

    let decl = MetaDecl {
        model: final_model,
        method: final_method,
        level,
        eslabel: eslabel.to_string(),
        studylabel: resolved_slabel
            .clone()
            .unwrap_or_else(|| "Generic".to_string()),
        estype: estype_key.to_string(),
        datatype: datatype_str.to_string(),
        esvar: String::new(),
        sevar: String::new(),
        datavars: vars.join(" "),
        setcmdline: format!("meta esize {}", rest.trim()),
        k_total: sizes.iter().flatten().count(),
    };
    write_meta_chars(session, &decl);
    let ds_mut = session.dataset_mut();
    ds_mut.remove_characteristic("_dta", "_meta_esvar");
    ds_mut.remove_characteristic("_dta", "_meta_sevar");
    ds_mut.set_characteristic("_dta", "_meta_esvardb", "_meta_es".to_string());
    if quiet {
        ds_mut.set_characteristic("_dta", "_meta_show", "nometashow".to_string());
    }
    if let Some(label) = &eslabel_override {
        ds_mut.set_characteristic("_dta", "_meta_eslabelopt", format!("eslabel({label})"));
    }
    if let Some(text) = zerocells.map(|arg| format!("zerocells({arg})")) {
        ds_mut.set_characteristic("_dta", "_meta_zcopt", text);
    }
    if esize_raw.is_some() {
        ds_mut.set_characteristic("_dta", "_meta_esizeopt", format!("esize({estype_key})"));
    }
    match es_kind {
        EsizeKind::HedgesG { exact, holkinse } => {
            if exact {
                ds_mut.set_characteristic("_dta", "_meta_esopt_exact", "exact".to_string());
            }
            if holkinse {
                ds_mut.set_characteristic("_dta", "_meta_esopt_holkinse", "holkinse".to_string());
            }
        }
        EsizeKind::CohenD { holkinse: true } => {
            ds_mut.set_characteristic("_dta", "_meta_esopt_holkinse", "holkinse".to_string());
        }
        EsizeKind::Mdiff { unequal: true } => {
            ds_mut.set_characteristic("_dta", "_meta_esopt_unequal", "unequal".to_string());
        }
        EsizeKind::LnOratio | EsizeKind::LnRratio if any_zero_row => {
            ds_mut.set_characteristic("_dta", "_meta_zcadj", zero_cells.mode.to_string());
            if !zero_cells.text.is_empty() {
                ds_mut.set_characteristic("_dta", "_meta_zcvalue", zero_cells.text);
            }
        }
        _ => {}
    }
    match data_kind {
        EsizeDataKind::Binary => {
            ds_mut.set_characteristic("_dta", "_meta_n11var", vars[0].clone());
            ds_mut.set_characteristic("_dta", "_meta_n12var", vars[1].clone());
            ds_mut.set_characteristic("_dta", "_meta_n21var", vars[2].clone());
            ds_mut.set_characteristic("_dta", "_meta_n22var", vars[3].clone());
        }
        EsizeDataKind::Continuous => {
            ds_mut.set_characteristic("_dta", "_meta_n1var", vars[0].clone());
            ds_mut.set_characteristic("_dta", "_meta_mean1var", vars[1].clone());
            ds_mut.set_characteristic("_dta", "_meta_sd1var", vars[2].clone());
            ds_mut.set_characteristic("_dta", "_meta_n2var", vars[3].clone());
            ds_mut.set_characteristic("_dta", "_meta_mean2var", vars[4].clone());
            ds_mut.set_characteristic("_dta", "_meta_sd2var", vars[5].clone());
        }
        EsizeDataKind::Correlation => {
            ds_mut.set_characteristic("_dta", "_meta_rvar", vars[0].clone());
            ds_mut.set_characteristic("_dta", "_meta_nvar", vars[1].clone());
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// `meta update` & `meta query`
// ---------------------------------------------------------------------------------------------

/// Options of `meta update` and of the `meta set` or `meta esize` command it rebuilds.
const UPDATE_OPTS: &str = "\
    ESize() CORRelation FISHERZ RANDOM[] COMMON[] FIXED[] STUDYLABel() ZEROCELLs() Level() \
    ESLABel() STUDYSIZE() CIVARLEVel() CIVARTOLerance() NOMETASHOW METASHOW";

/// Typed options, each with its text (`level(90)`) and its argument without quotes.
type DeclOpts = Vec<(&'static str, String, String)>;

/// Parse the options of a declaration; one with an empty argument says nothing.
fn parse_decl_opts(table: &'static str, raw: &str) -> Result<DeclOpts, SessionError> {
    let blank = |arg: &String| arg.replace('"', "").trim().is_empty();
    let said = split_option_tokens(raw).into_iter().filter(|tok| {
        // `civartolerance()` has no default.
        !tok.arg.as_ref().is_some_and(blank) || abbrev(&tok.name, "civartolerance", 8)
    });
    let said: Vec<String> = said.map(|tok| tok.raw).collect();
    let opts = plots::parse_plot_opts(&[table], &said.join(" "))?;
    let has = |key| opts.iter().any(|(k, _)| *k == key);
    if has("NOMETASHOW") && has("METASHOW") {
        return Err(SessionError::runtime(
            198,
            "only one of metashow and nometashow is allowed",
        ));
    }
    let text = |(key, arg): (&'static str, String)| {
        let arg = unquoted(&arg);
        let name = plots::option_word(key);
        let text = if arg.is_empty() {
            name
        } else {
            format!("{name}({arg})")
        };
        (key, text, arg)
    };
    Ok(opts.into_iter().map(text).collect())
}

/// `varlist [if] [in]` as `_dta[_meta_setcmdline]` shows it: a space follows unless there is an
/// `in` range.
fn declared_target(
    vars: &str,
    if_expr: Option<&str>,
    in_range: Option<&crate::commands::InRange>,
    n_obs: usize,
) -> Result<String, SessionError> {
    let mut target = vars.trim().to_string();
    if let Some(expr) = if_expr {
        target.push_str(&format!(" if {}", expr.trim()));
    }
    target.push(' ');
    if let Some(range) = in_range {
        let rows = range.resolve(n_obs)?;
        target.push_str(&format!("in {}/{}", rows.start() + 1, rows.end() + 1));
    }
    Ok(target)
}

/// `meta update`: rebuild the declaring command with the new options and run it again, so that the
/// effect sizes, study sizes, and `_meta_*` characteristics follow the current data. Black-box
/// Stata 19.5: `_dta[_meta_setcmdline]` shows the order of the rebuilt options.
fn exec_meta_update(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let decl = read_meta_decl(session)?;
    let (main, opts_raw) = split_options(rest);
    if !main.trim().is_empty() {
        return Err(SessionError::runtime(
            101,
            "varlist, if, and in not allowed",
        ));
    }
    let bad = |rc, what: &str| Err(SessionError::runtime(rc, format!("{what} not allowed")));
    let new = parse_decl_opts(UPDATE_OPTS, opts_raw)?;
    let generic = decl.datatype == "Generic";
    let word = if generic { "meta set" } else { "meta esize" };
    let (main, old) = split_options(decl.setcmdline.trim_start_matches(word));
    let old = parse_decl_opts(UPDATE_OPTS, old)?;
    let of = |opts: &DeclOpts, key: &str| opts.iter().find(|(k, ..)| *k == key).cloned();
    let typed = |key: &str| of(&new, key);
    let text = |opt: Option<(&str, String, String)>| opt.map(|(_, text, _)| text);
    let kept = |key: &str| text(typed(key).or_else(|| of(&old, key)));

    let (mut model, mut method) = (None, None);
    let mut typed_model = None;
    for (key, text, arg) in &new {
        let name = plots::option_word(key);
        if parse_model_option(&name, Some(arg), true, &mut model, &mut method)? {
            typed_model = Some((text.clone(), name, arg.is_empty()));
        }
    }
    let kept_model = format!("{}({})", decl.model.name(), decl.method.stata_name());
    let show = match (typed("NOMETASHOW"), typed("METASHOW")) {
        (Some(_), _) => true,
        (None, Some(_)) => false,
        _ => {
            let shown = session.dataset().characteristic("_dta", "_meta_show");
            shown == Some("nometashow")
        }
    };
    let quiet = show.then(|| "nometashow".to_string());

    let mut opts: Vec<Option<String>> = Vec::new();
    let mut shorthand = None;
    if generic {
        for key in [
            "ESize()",
            "CORRelation",
            "FISHERZ",
            "ZEROCELLs()",
            "CIVARLEVel()",
        ] {
            if typed(key).is_some() {
                return bad(198, &plots::option_word(key));
            }
        }
        if typed("CIVARTOLerance()").is_some() || method == Some(MetaMethod::Mhaenszel) {
            return bad(198, "option");
        }
        let model = match (typed_model, decl.model) {
            (Some((text, ..)), _) => text,
            (None, MetaModelKind::Random) => kept_model,
            (None, model) => model.name().to_string(),
        };
        opts.extend([
            quiet,
            kept("Level()"),
            kept("CIVARLEVel()"),
            Some(model),
            kept("STUDYLABel()"),
            kept("STUDYSIZE()"),
            kept("ESLABel()"),
            kept("CIVARTOLerance()"),
        ]);
    } else {
        for key in ["CIVARLEVel()", "CIVARTOLerance()"] {
            if typed(key).is_some() {
                return bad(198, &plots::option_word(key));
            }
        }
        let kind = match decl.datatype.as_str() {
            "binary" => EsizeDataKind::Binary,
            "correlation" => EsizeDataKind::Correlation,
            _ => EsizeDataKind::Continuous,
        };
        let short = |opts: &DeclOpts| text(of(opts, "CORRelation").or_else(|| of(opts, "FISHERZ")));
        shorthand = short(&new);
        if typed("CORRelation").is_some() && typed("FISHERZ").is_some() {
            return bad(198, "correlation fisherz");
        }
        if (shorthand.is_some() && kind != EsizeDataKind::Correlation)
            || (typed("ZEROCELLs()").is_some() && kind != EsizeDataKind::Binary)
        {
            return bad(184, "option for other data");
        }
        if let (None, Some((_, _, arg))) = (&shorthand, typed("ESize()")) {
            let kinds = [
                EsizeDataKind::Binary,
                EsizeDataKind::Correlation,
                EsizeDataKind::Continuous,
            ];
            match parse_esize_spec(&arg, kind) {
                Err(_) if kinds.iter().any(|k| parse_esize_spec(&arg, *k).is_ok()) => {
                    return bad(184, "esize() for other data");
                }
                Ok(EsizeKind::LnOrPeto)
                    if method.unwrap_or(decl.method) == MetaMethod::Mhaenszel
                        && typed_model.is_none() =>
                {
                    return bad(184, "esize(lnorpeto) with mhaenszel");
                }
                Err(e) => return Err(e),
                Ok(_) if short(&old).is_some() => return bad(198, "esize()"),
                Ok(_) => {}
            }
        }
        let new_es = shorthand.is_some() || typed("ESize()").is_some();
        let es = shorthand.clone().or_else(|| kept("ESize()"));
        // Only `random(method)` comes before the study labels.
        let (first, last) = match typed_model {
            Some((text, name, false)) if name == "random" => (Some(text), None),
            Some((text, ..)) => (None, Some(text)),
            None => {
                let named = ["RANDOM[]", "COMMON[]", "FIXED[]"].map(|key| of(&old, key));
                let named = named.iter().any(Option::is_some);
                (None, named.then_some(kept_model))
            }
        };
        opts.extend([
            es.or_else(|| short(&old)),
            first,
            kept("STUDYLABel()"),
            text(typed("ZEROCELLs()")),
            kept("Level()"),
            if new_es {
                text(typed("ESLABel()"))
            } else {
                kept("ESLABel()")
            },
            last,
            quiet,
        ]);
    }

    let (vars, if_expr, in_range) = extract_if_in(main)?;
    let n_obs = session.dataset().n_obs();
    let target = declared_target(&vars, if_expr.as_deref(), in_range.as_ref(), n_obs)?;
    let opts: Vec<String> = opts.into_iter().flatten().collect();
    let command = format!("{target}, {}", opts.join(" "));
    if generic {
        return declare_generic(session, &command, ("Effect size", "Effect size"));
    }
    exec_meta_esize(session, command.trim_end())?;
    let ds = session.dataset_mut();
    let line = format!("{word} {}", command.trim_end());
    ds.set_characteristic("_dta", "_meta_setcmdline", line);
    if let Some(name) = shorthand {
        ds.set_characteristic("_dta", "_meta_esizeopt", format!("esize({name})"));
    }
    Ok(())
}

fn exec_meta_query(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts) = split_options(rest);
    if !main.trim().is_empty() {
        return Err(SessionError::runtime(
            101,
            "varlist, if, and in not allowed",
        ));
    }
    plots::parse_plot_opts(&["SHORT"], opts)?;
    let Ok(decl) = read_meta_decl(session) else {
        session.write_output_line("data not meta set");
        return Ok(());
    };
    session.write_output_line(&format!(
        "Meta-analysis settings: model={} method={} level={} K={}",
        decl.model.name(),
        decl.method.stata_name(),
        decl.level,
        decl.k_total
    ));
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// `meta summarize`
// ---------------------------------------------------------------------------------------------

type MetaSample = (Vec<usize>, Vec<f64>, Vec<f64>);

/// Extract valid `(_meta_es, _meta_se, row_idx)` rows honoring `[if] [in]`.
fn collect_meta_sample(
    session: &StataSession,
    if_expr: Option<&str>,
    in_range: Option<&crate::commands::InRange>,
) -> Result<MetaSample, SessionError> {
    let n_obs = session.dataset().n_obs();
    let mask = crate::commands::eval_row_mask(session, if_expr, in_range)?;
    let es_col = session
        .dataset()
        .variable("_meta_es")
        .ok_or_else(|| SessionError::runtime(119, "data not meta set"))?
        .data();
    let se_col = session
        .dataset()
        .variable("_meta_se")
        .ok_or_else(|| SessionError::runtime(119, "data not meta set"))?
        .data();
    let mut rows = Vec::new();
    let mut es = Vec::new();
    let mut se = Vec::new();
    for (i, &keep) in mask.iter().enumerate().take(n_obs) {
        if !keep {
            continue;
        }
        if let (Some(StataNum::Finite(e)), Some(StataNum::Finite(s))) =
            (es_col.get_num(i), se_col.get_num(i))
            && s >= 0.0
        {
            rows.push(i);
            es.push(e);
            se.push(s);
        }
    }
    if rows.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    Ok((rows, es, se))
}

/// `r(g1label)`, `r(g2label)`, ...: the groups of `var`, whose first dataset rows are `rows`.
fn set_group_labels(session: &mut StataSession, var: &str, rows: &[usize]) {
    for (g, &row) in rows.iter().enumerate() {
        let label = plots::plot_group_text(session, var, row, None);
        let r = session.r_returns_mut();
        r.set_macro(format!("g{}label", g + 1), label);
    }
}

#[allow(clippy::too_many_lines)]
fn exec_meta_summarize(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let decl = read_meta_decl(session)?;
    let (main_raw, opts_raw) = split_options(rest);
    let (if_expr, in_range) = no_varlist(main_raw)?;

    let mut model = None;
    let mut method = None;
    let mut level = decl.level;
    let mut se_adj = SeAdj::Default;
    let mut subgroup_var: Option<String> = None;
    let mut cumulative_var: Option<String> = None;
    let mut cumulative_by: Option<String> = None;
    let mut cumulative_desc = false;
    let mut leaveoneout = false;
    let (show, others) = plots::EsDisplay::parse(&decl, opts_raw)?;

    let mut iter = Tau2Iter::default();
    let shown = |name: &str| others.iter().any(|opt| opt.name == name);
    if shown("nometashow") && shown("metashow") {
        return Err(SessionError::runtime(
            198,
            "only one of metashow and nometashow is allowed",
        ));
    }
    for opt in others {
        // Black-box Stata 19.5: these options with an empty argument count as not given.
        const MAY_BE_EMPTY: &str = "RANDOM[] COMMON[] FIXED[] TAU2() I2() Level() FROM() \
            SUBGRoup() CUMULative() PREDINTerval[]";
        if opt.arg.as_deref().is_some_and(|a| a.trim().is_empty())
            && plots::match_plot_option(&[MAY_BE_EMPTY], &opt.name, true).is_ok()
        {
            continue;
        }
        let lower = opt.name.clone();
        if iter.take(&lower, opt.arg.as_deref())? {
            continue;
        }
        if parse_model_option(&lower, opt.arg.as_deref(), true, &mut model, &mut method)? {
            continue;
        }
        if is_level_option(&lower) {
            level = parse_level_option(opt.arg.as_deref())?;
        } else if lower == "se" {
            se_adj = parse_se_option(opt.arg.as_deref())?;
        } else if abbrev(&lower, "subgroup", 5) {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .ok_or_else(|| SessionError::runtime(198, "subgroup() requires a variable"))?;
            let vars = crate::commands::resolve_varlist(session.dataset(), arg, false)?;
            if vars.len() != 1 {
                return Err(SessionError::not_implemented(
                    "meta summarize, subgroup() with multiple variables",
                ));
            }
            subgroup_var = Some(vars[0].clone());
        } else if abbrev(&lower, "cumulative", 5) {
            let arg =
                opt.arg.as_deref().map(str::trim).ok_or_else(|| {
                    SessionError::runtime(198, "cumulative() requires a variable")
                })?;
            let (vpart, sub_raw) = match arg.split_once(',') {
                Some((v, s)) => (v.trim(), s.trim()),
                None => (arg, ""),
            };
            let mut saw_asc = false;
            let mut saw_desc = false;
            for sopt in split_option_tokens(sub_raw) {
                let slow = sopt.name.clone();
                if abbrev(&slow, "descending", 4) && sopt.arg.is_none() {
                    saw_desc = true;
                    cumulative_desc = true;
                } else if abbrev(&slow, "ascending", 3) && sopt.arg.is_none() {
                    saw_asc = true;
                    cumulative_desc = false;
                } else if slow == "by" {
                    let barg = sopt
                        .arg
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            SessionError::runtime(198, "cumulative(, by()) requires a variable")
                        })?;
                    let bvars = crate::commands::resolve_varlist(session.dataset(), barg, false)?;
                    if bvars.len() != 1 {
                        return Err(SessionError::runtime(
                            198,
                            "cumulative(, by()) requires a single variable",
                        ));
                    }
                    cumulative_by = Some(bvars[0].clone());
                } else {
                    return Err(SessionError::runtime(
                        198,
                        format!("option {} not allowed in cumulative()", sopt.name),
                    ));
                }
            }
            if saw_asc && saw_desc {
                return Err(SessionError::runtime(
                    184,
                    "options ascending and descending may not be combined",
                ));
            }
            let vars = crate::commands::resolve_varlist(session.dataset(), vpart, false)?;
            if vars.len() != 1 {
                return Err(SessionError::runtime(
                    198,
                    "cumulative() requires a single order variable",
                ));
            }
            let col = session.dataset().variable(&vars[0]);
            if col.is_some_and(|v| !v.data().is_numeric()) {
                return Err(SessionError::runtime(
                    109,
                    format!("string variable {} not allowed in cumulative()", vars[0]),
                ));
            }
            cumulative_var = Some(vars[0].clone());
        } else if abbrev(&lower, "leaveoneout", 8) && opt.arg.is_none() {
            leaveoneout = true;
        } else if abbrev(&lower, "predinterval", 7) {
            return Err(SessionError::not_implemented(
                "meta summarize, predinterval",
            ));
        } else {
            const DISPLAY: &str = "NOSTUDies NOHEADer NOTABle NOMETASHOW METASHOW SORT() \
                CFormat() PFormat() SFormat()";
            plots::match_plot_option(&[DISPLAY], &opt.name, opt.arg.is_some())?;
        }
    }

    let analysis_modes = usize::from(subgroup_var.is_some())
        + usize::from(cumulative_var.is_some())
        + usize::from(leaveoneout);
    if analysis_modes > 1 {
        return Err(SessionError::runtime(
            184,
            "options subgroup(), cumulative(), and leaveoneout may not be combined",
        ));
    }

    let model_override = model;
    let model = model.unwrap_or(decl.model);
    let method = match (model_override, method) {
        (_, Some(m)) => m,
        (Some(MetaModelKind::Random), None) => MetaMethod::Reml,
        (Some(MetaModelKind::Common | MetaModelKind::Fixed), None) => {
            default_common_fixed_method(&decl.datatype, &decl.estype)
        }
        (None, None) => decl.method,
    };
    validate_method_for_decl(method, &decl.datatype, &decl.estype)
        .map_err(|_| plots::bad_plot_option(method.stata_name()))?;
    iter.check(model, method)?;
    if se_adj != SeAdj::Default && model != MetaModelKind::Random {
        return Err(SessionError::runtime(
            184,
            "se(khartung) only allowed with random-effects models",
        ));
    }

    let (rows, es, se) = collect_meta_sample(session, if_expr.as_deref(), in_range.as_ref())?;
    if session.dataset().variable("_meta_id").is_none() {
        return Err(SessionError::runtime(3598, "variable _meta_id not found"));
    }
    // Black-box Stata 19.5: whatever the sort order of the data, the studies follow `_meta_id`,
    // which also breaks ties of `cumulative()`. Studies without a place in its order do not count.
    let order = cumulative_var
        .as_ref()
        .and_then(|name| session.dataset().variable(name));
    let placed = |i: &usize| {
        order.is_none_or(|v| matches!(v.data().get_num(rows[*i]), Some(StataNum::Finite(_))))
    };
    let mut by_id: Vec<usize> = (0..rows.len()).filter(placed).collect();
    if by_id.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    by_id.sort_by_key(|&i| study_rank(session, rows[i]));
    let rows: Vec<usize> = by_id.iter().map(|&i| rows[i]).collect();
    let es: Vec<f64> = by_id.iter().map(|&i| es[i]).collect();
    let se: Vec<f64> = by_id.iter().map(|&i| se[i]).collect();
    let mh_cells: Option<Vec<[f64; 4]>> = if method == MetaMethod::Mhaenszel {
        Some(collect_mh_cells(session, &rows)?)
    } else {
        None
    };
    let is_mh = method == MetaMethod::Mhaenszel;
    let k = es.len();
    // Black-box Stata 19.5: these variables stay in the data even when the analysis fails.
    let studies = (rows.as_slice(), es.as_slice(), se.as_slice());
    let cells = mh_cells.as_deref();
    add_study_weights(session, &decl, (model, method), studies, cells)?;
    if show.transformed {
        add_transformed_studies(session, &decl, &show, level, studies)?;
    }
    // Black-box Stata 19.5: analyses that need two studies.
    let adjusted = se_adj != SeAdj::Default;
    let too_few = match k {
        1 if leaveoneout => 2001,
        1 if adjusted && subgroup_var.is_some() => 3200,
        1 if adjusted && cumulative_var.is_some() => 3301,
        _ => 0,
    };
    if too_few > 0 {
        return Err(SessionError::runtime(too_few, "insufficient observations"));
    }
    let overall = match summarize_subset(
        &es,
        &se,
        cells,
        model,
        method,
        iter.with(se_adj),
        &decl.estype,
    ) {
        // Cumulative analyses by group show no overall estimate.
        Err(e) if e.rc() == 430 && cumulative_by.is_some() => MetaFitResult::missing(k, model),
        fit => fit?,
    };
    let (theta, mut se_th, mut ci_lb, mut ci_ub, mut stat, mut p_val) =
        summary_stats_for_fit(&overall, level, se_adj, k);
    if analysis_modes == 0 && adjusted && k == 1 {
        // Black-box Stata 19.5: the adjusted statistics of one study are missing, but a truncated
        // adjustment leaves its standard error.
        (ci_lb, ci_ub, p_val) = (f64::NAN, f64::NAN, f64::NAN);
        if se_adj == SeAdj::Khartung {
            (se_th, stat) = (f64::NAN, f64::NAN);
        }
    }

    let r = session.r_returns_mut();
    r.clear();

    let moddesc = format!("{} model", model.phrase());
    r.set_macro("model", model.name().to_string());
    r.set_macro("method", method.stata_name().to_string());
    r.set_macro("moddesc", moddesc.clone());
    r.set_macro("methdesc", method.label().to_string());
    let running = cumulative_var.is_some() || leaveoneout;
    let subject = if running && show.transformed {
        "theta"
    } else {
        "ES"
    };
    r.set_macro("fp_eslab", show.title.replace("{}", subject));
    if let Some(name) = se_adj.name().filter(|_| !running) {
        r.set_macro("seadjtype", name);
    }
    r.set_scalar("N", StataScalar::Float(k as f64));
    r.set_scalar("level", StataScalar::Float(level));
    let flag = |on: bool| StataScalar::Float(f64::from(u8::from(on)));
    let eform = !show.transformed && show.scale == plots::EsScale::Exp;
    r.set_scalar("transform", flag(show.transformed));
    r.set_scalar("eform", flag(eform));
    if show.transformed {
        let (transf, invtransf) = show.scale.functions();
        r.set_macro("transf", transf);
        r.set_macro("invtransf", invtransf);
    }
    if analysis_modes == 0 {
        // Black-box Stata 19.5: ML reports its convergence only when it fails.
        if model == MetaModelKind::Random
            && method.iterates()
            && !(method == MetaMethod::Ml && overall.converged)
        {
            r.set_scalar("converged", flag(overall.converged));
        }
        r.set_scalar("khartung", flag(se_adj == SeAdj::Khartung));
        r.set_scalar("tkhartung", flag(se_adj == SeAdj::TruncatedKhartung));
    }

    // Studies of the analysis, or of each group.
    let mut sizes = vec![k as f64];

    let res_cols: Vec<String> = if is_mh {
        [
            "theta", "se", "ci_lb", "ci_ub", "tau2", "Q", "I2", "H2", "N", "df", "P>Q", "z", "P>z",
        ]
        .into_iter()
        .map(str::to_string)
        .collect()
    } else {
        [
            "theta", "se", "ci_lb", "ci_ub", "tau2", "Q", "I2", "H2", "Q_kh", "N", "df", "P>Q",
            "z", "P>z",
        ]
        .into_iter()
        .map(str::to_string)
        .collect()
    };
    let res_ncols = res_cols.len();
    let push_res_row = |dst: &mut Vec<f64>,
                        th: f64,
                        s: f64,
                        lb: f64,
                        ub: f64,
                        fit: &MetaFitResult,
                        n_studies: usize,
                        st: f64,
                        pv: f64| {
        dst.extend_from_slice(&[th, s, lb, ub, fit.tau2, fit.q, fit.i2, fit.h2]);
        if !is_mh {
            dst.push(fit.q_kh_sum);
        }
        dst.extend_from_slice(&[n_studies as f64, fit.df_q as f64, fit.p_q, st, pv]);
    };
    let mut overall_res_vals = Vec::with_capacity(res_ncols);
    push_res_row(
        &mut overall_res_vals,
        theta,
        se_th,
        ci_lb,
        ci_ub,
        &overall,
        k,
        stat,
        p_val,
    );
    let mut final_res_mat = make_matrix(
        1,
        res_ncols,
        vec!["r1".to_string()],
        res_cols.clone(),
        &overall_res_vals,
    );
    r.set_matrix("res", final_res_mat.clone());

    if let Some(ref gvar) = subgroup_var {
        // Subgroup analysis: group rows by `gvar` (sorted ascending), fit each subgroup, and test
        // between-group differences `Q_b`.
        let gcol = session
            .dataset()
            .variable(gvar)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {gvar} not found")))?
            .data()
            .clone();
        let mut groups: BTreeMap<MetaGroupKey, Vec<usize>> = BTreeMap::new();
        for (pos, &raw_row) in rows.iter().enumerate() {
            let Some(key) = meta_group_key(gcol.get(raw_row)) else {
                continue;
            };
            groups.entry(key).or_default().push(pos);
        }
        if groups.is_empty() {
            return Err(SessionError::runtime(3300, "every group is missing"));
        }
        let n_grp = groups.len();
        sizes = groups.values().map(|idxs| idxs.len() as f64).collect();
        let first_rows: Vec<usize> = groups.values().map(|idxs| rows[idxs[0]]).collect();
        set_group_labels(session, gvar, &first_rows);
        let gr_ncols = if is_mh { 8 } else { 9 };
        let mut esgroup_vals = Vec::with_capacity((n_grp + 1) * 4);
        let mut hetgroup_vals = Vec::with_capacity((n_grp + 1) * 6);
        let mut grres_vals = Vec::with_capacity(n_grp * gr_ncols);
        let mut sub_res_vals = Vec::with_capacity((n_grp + 1) * res_ncols);
        let mut grp_thetas = Vec::with_capacity(n_grp);
        let mut grp_unadj_ses = Vec::with_capacity(n_grp);
        let mut sub_all_es = Vec::new();
        let mut sub_all_se = Vec::new();
        let mut sub_all_cells: Option<Vec<[f64; 4]>> = mh_cells.as_ref().map(|_| Vec::new());

        for idxs in groups.values() {
            let ges: Vec<f64> = idxs.iter().map(|&p| es[p]).collect();
            let gse: Vec<f64> = idxs.iter().map(|&p| se[p]).collect();
            let gcells: Option<Vec<[f64; 4]>> = mh_cells
                .as_ref()
                .map(|all_c| idxs.iter().map(|&p| all_c[p]).collect());
            sub_all_es.extend_from_slice(&ges);
            sub_all_se.extend_from_slice(&gse);
            if let (Some(dst), Some(src)) = (sub_all_cells.as_mut(), gcells.as_ref()) {
                dst.extend_from_slice(src);
            }
            let gfit = summarize_subset(
                &ges,
                &gse,
                gcells.as_deref(),
                model,
                method,
                iter.with(se_adj),
                &decl.estype,
            )?;
            grouped_estimate(gfit.b[0], (ges.len(), k), model, method)?;
            let (gt, gs, gl, gu, gstat, gp) =
                summary_stats_for_fit(&gfit, level, se_adj, ges.len());
            let gp = if ges.len() <= 1 && se_adj != SeAdj::Default {
                f64::NAN
            } else {
                gp
            };
            // Black-box Stata 19.5: between-group `Q_b` always uses the unadjusted subgroup SEs
            // (even when `se(khartung)` is specified).
            let gunadj_se = if se_adj == SeAdj::Default {
                gs
            } else {
                summarize_subset(
                    &ges,
                    &gse,
                    gcells.as_deref(),
                    model,
                    method,
                    iter.with(SeAdj::Default),
                    &decl.estype,
                )?
                .v_mat[0]
                    .sqrt()
            };
            grp_thetas.push(gt);
            grp_unadj_ses.push(gunadj_se);
            esgroup_vals.extend_from_slice(&[gt, gs, gl, gu]);
            let het_tau2 = if model == MetaModelKind::Random {
                gfit.tau2
            } else {
                f64::NAN
            };
            hetgroup_vals.extend_from_slice(&[
                gfit.df_q as f64,
                gfit.q,
                gfit.p_q,
                het_tau2,
                gfit.i2,
                gfit.h2,
            ]);
            grres_vals.extend_from_slice(&[gt, gs, gl, gu, gfit.tau2, gfit.q, gfit.i2, gfit.h2]);
            if !is_mh {
                grres_vals.push(gfit.q_kh_sum);
            }
            push_res_row(
                &mut sub_res_vals,
                gt,
                gs,
                gl,
                gu,
                &gfit,
                ges.len(),
                gstat,
                gp,
            );
        }
        // Overall row for subgroup analysis uses the non-missing-group studies.
        let sub_overall = if sub_all_es.len() == k {
            overall.clone()
        } else {
            summarize_subset(
                &sub_all_es,
                &sub_all_se,
                sub_all_cells.as_deref(),
                model,
                method,
                iter.with(se_adj),
                &decl.estype,
            )?
        };
        let sub_k = sub_all_es.len();
        let (o_th, o_se, o_lb, o_ub, o_stat, o_p) =
            summary_stats_for_fit(&sub_overall, level, se_adj, sub_k);
        push_res_row(
            &mut sub_res_vals,
            o_th,
            o_se,
            o_lb,
            o_ub,
            &sub_overall,
            sub_k,
            o_stat,
            o_p,
        );
        esgroup_vals.extend_from_slice(&[o_th, o_se, o_lb, o_ub]);
        let o_het_tau2 = if model == MetaModelKind::Random {
            sub_overall.tau2
        } else {
            f64::NAN
        };
        hetgroup_vals.extend_from_slice(&[
            sub_overall.df_q as f64,
            sub_overall.q,
            sub_overall.p_q,
            o_het_tau2,
            sub_overall.i2,
            sub_overall.h2,
        ]);
        let mut ores_vals = vec![
            o_th,
            o_se,
            o_lb,
            o_ub,
            sub_overall.tau2,
            sub_overall.q,
            sub_overall.i2,
            sub_overall.h2,
        ];
        if !is_mh {
            ores_vals.push(sub_overall.q_kh_sum);
        }
        // Between-group heterogeneity `Q_b` from subgroup `(theta_g, unadj_se_g)`.
        // Black-box Stata 19.5: under Mantel-Haenszel (`common`/`fixed`), `r(btwgrres)` pools
        // subgroup summaries with `random(dlaird)` while `r(Q_b)` is always the fixed-effect
        // Cochran `Q` of `(theta_g, unadj_se_g)`.
        let (btw_model, btw_method) = if is_mh {
            (MetaModelKind::Random, MetaMethod::Dlaird)
        } else {
            (model, method)
        };
        let btw = summarize_slice(
            &grp_thetas,
            &grp_unadj_ses,
            btw_model,
            btw_method,
            SeAdj::Default,
        )?;
        let (bt, bs, bl, bu, _, _) =
            summary_stats_for_fit(&btw, level, SeAdj::Default, grp_thetas.len());
        let btw_vals = [
            bt,
            bs,
            bl,
            bu,
            btw.tau2,
            btw.q,
            btw.i2,
            btw.h2,
            btw.q_kh_sum,
        ];
        let diff_vals = [btw.df_q as f64, btw.q, btw.p_q];

        let r = session.r_returns_mut();
        r.set_scalar("Q_b", StataScalar::from_f64(btw.q));
        r.set_scalar("df_Q_b", StataScalar::Float(btw.df_q as f64));
        r.set_scalar("p_Q_b", StataScalar::from_f64(btw.p_q));
        r.set_macro("subgroupvars", gvar.clone());
        let rn_g1: Vec<String> = (1..=n_grp + 1).map(|i| format!("r{i}")).collect();
        let rn_g: Vec<String> = (1..=n_grp).map(|i| format!("r{i}")).collect();
        let cn_gr: Vec<String> = if is_mh {
            ["theta", "se", "ci_lb", "ci_ub", "tau2", "Q", "I2", "H2"]
                .into_iter()
                .map(str::to_string)
                .collect()
        } else {
            [
                "theta", "se", "ci_lb", "ci_ub", "tau2", "Q", "I2", "H2", "Q_kh",
            ]
            .into_iter()
            .map(str::to_string)
            .collect()
        };
        let cn9: Vec<String> = [
            "theta", "se", "ci_lb", "ci_ub", "tau2", "Q", "I2", "H2", "Q_kh",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        let mut sub_res_cols = res_cols;
        if se_adj != SeAdj::Default && sub_res_cols.len() >= 2 {
            let n_c = sub_res_cols.len();
            sub_res_cols[n_c - 2] = "t".to_string();
            sub_res_cols[n_c - 1] = "P>t".to_string();
        }
        final_res_mat = make_matrix(
            n_grp + 1,
            res_ncols,
            rn_g1.clone(),
            sub_res_cols,
            &sub_res_vals,
        );
        r.set_matrix("res", final_res_mat.clone());
        r.set_matrix(
            "esgroup",
            make_matrix(
                n_grp + 1,
                4,
                rn_g1.clone(),
                ["theta", "se", "ci_lb", "ci_ub"]
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
                &esgroup_vals,
            ),
        );
        if model != MetaModelKind::Common {
            r.set_matrix(
                "hetgroup",
                make_matrix(
                    n_grp + 1,
                    6,
                    rn_g1,
                    ["df", "Q", "P>Q", "tau2", "I2", "H2"]
                        .into_iter()
                        .map(str::to_string)
                        .collect(),
                    &hetgroup_vals,
                ),
            );
        }
        r.set_matrix(
            "diffgroup",
            make_matrix(
                1,
                3,
                vec!["r1".to_string()],
                ["df_Q_b", "Q_b", "p_Q_b"]
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
                &diff_vals,
            ),
        );
        r.set_matrix(
            "grres",
            make_matrix(n_grp, gr_ncols, rn_g, cn_gr.clone(), &grres_vals),
        );
        r.set_matrix(
            "ores",
            make_matrix(1, gr_ncols, vec!["r1".to_string()], cn_gr, &ores_vals),
        );
        r.set_matrix(
            "btwgrres",
            make_matrix(1, 9, vec!["r1".to_string()], cn9, &btw_vals),
        );
    } else if let Some(ref cvar) = cumulative_var {
        let ccol = session
            .dataset()
            .variable(cvar)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {cvar} not found")))?
            .data()
            .clone();
        let mut group_batches: Vec<Vec<(usize, f64)>> = Vec::new();
        if let Some(ref byvar) = cumulative_by {
            let bcol = session
                .dataset()
                .variable(byvar)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {byvar} not found")))?
                .data()
                .clone();
            let mut by_groups: BTreeMap<MetaGroupKey, Vec<(usize, f64)>> = BTreeMap::new();
            for (pos, &raw_row) in rows.iter().enumerate() {
                let Some(gkey) = meta_group_key(bcol.get(raw_row)) else {
                    continue;
                };
                if let Some(StataNum::Finite(v)) = ccol.get_num(raw_row) {
                    by_groups.entry(gkey).or_default().push((pos, v));
                }
            }
            sizes = by_groups.values().map(|batch| batch.len() as f64).collect();
            let first_rows: Vec<usize> = by_groups.values().map(|b| rows[b[0].0]).collect();
            set_group_labels(session, byvar, &first_rows);
            for mut batch in by_groups.into_values() {
                batch.sort_by(|a, b| a.1.total_cmp(&b.1));
                if cumulative_desc {
                    batch.reverse();
                }
                group_batches.push(batch);
            }
        } else {
            sizes = vec![f64::NAN];
            let mut order: Vec<(usize, f64)> = rows
                .iter()
                .enumerate()
                .filter_map(|(pos, &raw_row)| match ccol.get_num(raw_row) {
                    Some(StataNum::Finite(v)) => Some((pos, v)),
                    _ => None,
                })
                .collect();
            order.sort_by(|a, b| a.1.total_cmp(&b.1));
            if cumulative_desc {
                order.reverse();
            }
            if !order.is_empty() {
                group_batches.push(order);
            }
        }
        let m: usize = group_batches.iter().map(Vec::len).sum();
        if m == 0 {
            return Err(SessionError::runtime(3300, "every group is missing"));
        }
        // Black-box Stata 19.5: with Knapp-Hartung some group needs two studies.
        if adjusted && cumulative_by.is_some() && group_batches.iter().all(|b| b.len() < 2) {
            return Err(SessionError::runtime(3200, "conformability error"));
        }
        let mut cum_vals = Vec::with_capacity(m * 9);
        for batch in &group_batches {
            let mut ces = Vec::with_capacity(batch.len());
            let mut cse = Vec::with_capacity(batch.len());
            let mut ccells: Option<Vec<[f64; 4]>> =
                mh_cells.as_ref().map(|_| Vec::with_capacity(batch.len()));
            for &(pos, _) in batch {
                ces.push(es[pos]);
                cse.push(se[pos]);
                if let (Some(dst), Some(all_c)) = (ccells.as_mut(), mh_cells.as_ref()) {
                    dst.push(all_c[pos]);
                }
                let cfit = summarize_subset(
                    &ces,
                    &cse,
                    ccells.as_deref(),
                    model,
                    method,
                    iter.with(se_adj),
                    &decl.estype,
                )?;
                let (ct, cs, cl, cu, _, cp) =
                    summary_stats_for_fit(&cfit, level, se_adj, ces.len());
                let c_tau2 = if model == MetaModelKind::Random {
                    cfit.tau2
                } else {
                    f64::NAN
                };
                cum_vals.extend_from_slice(&[ct, cs, cl, cu, c_tau2, cfit.q, cfit.i2, cfit.h2, cp]);
            }
        }
        let cum_mat = make_matrix(
            m,
            9,
            (1..=m).map(|i| format!("r{i}")).collect(),
            [
                "theta", "se", "ci_lb", "ci_ub", "tau2", "Q", "I2", "H2", "p",
            ]
            .into_iter()
            .map(str::to_string)
            .collect(),
            &cum_vals,
        );
        final_res_mat = cum_mat.clone();
        let r = session.r_returns_mut();
        r.set_macro("ordervar", cvar.clone());
        r.set_macro(
            "direction",
            if cumulative_desc {
                "descending"
            } else {
                "ascending"
            },
        );
        if let Some(ref byvar) = cumulative_by {
            r.set_macro("byvar", byvar.clone());
        }
        // Black-box Stata 19.5: studies hidden by a missing `by()` value still count.
        let ordered = |row: &&usize| matches!(ccol.get_num(**row), Some(StataNum::Finite(_)));
        let n = rows.iter().filter(ordered).count();
        r.set_scalar("N", StataScalar::Float(n as f64));
        r.set_matrix("cumul", cum_mat.clone());
        r.set_matrix("res", cum_mat);
    } else if leaveoneout {
        sizes = vec![f64::NAN];
        let mut loo_vals = Vec::with_capacity((k + 1) * 9);
        for drop_i in 0..k {
            let les: Vec<f64> = es
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != drop_i)
                .map(|(_, &v)| v)
                .collect();
            let lse: Vec<f64> = se
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != drop_i)
                .map(|(_, &v)| v)
                .collect();
            let lcells: Option<Vec<[f64; 4]>> = mh_cells.as_ref().map(|all_c| {
                all_c
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != drop_i)
                    .map(|(_, &c)| c)
                    .collect()
            });
            let lfit = summarize_subset(
                &les,
                &lse,
                lcells.as_deref(),
                model,
                method,
                iter.with(se_adj),
                &decl.estype,
            )?;
            let (lt, ls, ll, lu, _, lp) = summary_stats_for_fit(&lfit, level, se_adj, les.len());
            let l_tau2 = if model == MetaModelKind::Random {
                lfit.tau2
            } else {
                f64::NAN
            };
            loo_vals.extend_from_slice(&[lt, ls, ll, lu, l_tau2, lfit.q, lfit.i2, lfit.h2, lp]);
        }
        let o_tau2 = if model == MetaModelKind::Random {
            overall.tau2
        } else {
            f64::NAN
        };
        loo_vals.extend_from_slice(&[
            theta, se_th, ci_lb, ci_ub, o_tau2, overall.q, overall.i2, overall.h2, p_val,
        ]);
        let loo_mat = make_matrix(
            k + 1,
            9,
            (1..=k + 1).map(|i| format!("r{i}")).collect(),
            [
                "theta", "se", "ci_lb", "ci_ub", "tau2", "Q", "I2", "H2", "p",
            ]
            .into_iter()
            .map(str::to_string)
            .collect(),
            &loo_vals,
        );
        final_res_mat = loo_mat.clone();
        let r = session.r_returns_mut();
        r.set_matrix("leaveoneout", loo_mat.clone());
        r.set_matrix("res", loo_mat);
    } else {
        // Standard overall summary scalars.
        let r = session.r_returns_mut();
        r.set_scalar("theta", StataScalar::from_f64(theta));
        r.set_scalar("se", StataScalar::from_f64(se_th));
        r.set_scalar("ci_lb", StataScalar::from_f64(ci_lb));
        r.set_scalar("ci_ub", StataScalar::from_f64(ci_ub));
        r.set_scalar("tau2", StataScalar::from_f64(overall.tau2));
        r.set_scalar("Q", StataScalar::from_f64(overall.q));
        r.set_scalar("df_Q", StataScalar::Float(overall.df_q as f64));
        r.set_scalar("p_Q", StataScalar::from_f64(overall.p_q));
        r.set_scalar("I2", StataScalar::from_f64(overall.i2));
        r.set_scalar("H2", StataScalar::from_f64(overall.h2));
        r.set_scalar("qkh", StataScalar::from_f64(overall.qkh));
        if model == MetaModelKind::Random && k > 1 {
            if method == MetaMethod::Reml && !overall.ll_reml.is_nan() {
                r.set_scalar("ll", StataScalar::from_f64(overall.ll_reml));
            } else if method == MetaMethod::Ml {
                r.set_scalar("ll", StataScalar::from_f64(overall.ll_ml));
            }
        }
        if adjusted {
            // The factor before any truncation.
            r.set_scalar("seadj", StataScalar::from_f64(overall.qkh));
            r.set_scalar("df", StataScalar::Float(overall.df_q as f64));
            r.set_scalar("t", StataScalar::from_f64(stat));
        } else {
            r.set_scalar("z", StataScalar::from_f64(stat));
        }
        r.set_scalar("p", StataScalar::from_f64(p_val));
    }

    let n = sizes.len();
    let n_mat = make_matrix(n, 1, row_names(n), vec!["c1".to_string()], &sizes);
    session.r_returns_mut().set_matrix("_N", n_mat);
    if eform || show.transformed {
        let mut transformed = transformed_res_matrix(&final_res_mat, &show);
        if analysis_modes == 0 && adjusted {
            // Black-box Stata 19.5: the test of this matrix ignores the adjustment, and `eform`
            // has no standard error.
            let plain = summarize_slice(&es, &se, model, method, iter.with(SeAdj::Default))?;
            let (.., z, p) = summary_stats_for_fit(&plain, level, SeAdj::Default, k);
            let last = transformed.cols - 2;
            transformed.values[last..].copy_from_slice(&[z, p].map(matrix_cell));
            if eform {
                transformed.values[1] = matrix_cell(f64::NAN);
            }
        }
        (session.r_returns_mut()).set_matrix("res_transf", transformed);
    }

    session.write_output_line(&format!(
        "Meta-analysis summary ({moddesc}, {}): K={k} theta={theta:.6} se={se_th:.6} tau2={:.6} I2={:.2}%",
        method.label(),
        overall.tau2,
        overall.i2
    ));
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// `meta regress`
// ---------------------------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
fn exec_meta_regress(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let decl = read_meta_decl(session)?;
    let (main_raw, opts_raw) = split_options(rest);
    let mut model = None;
    let mut method = None;
    let mut level = decl.level;
    let mut se_adj = SeAdj::Default;
    let mut noconstant = false;
    let mut display = DisplayOptions::default();

    let mut iter = Tau2Iter::default();
    for opt in split_option_tokens(opts_raw) {
        let lower = opt.name.clone();
        if iter.take(&lower, opt.arg.as_deref())? {
            continue;
        }
        if parse_model_option(&lower, opt.arg.as_deref(), false, &mut model, &mut method)? {
            continue;
        }
        if abbrev(&lower, "noconstant", 6) && opt.arg.is_none() {
            noconstant = true;
        } else if lower == "se" {
            se_adj = parse_se_option(opt.arg.as_deref())?;
        } else if is_level_option(&lower) {
            level = parse_level_option(opt.arg.as_deref())?;
        } else if let Some(d) = abbreviated_display_option(&lower)
            && opt.arg.is_none()
        {
            display.set(d);
        } else if lower == "eform" {
            display.eform = true;
        } else if abbrev(&lower, "multiplicative", 4) {
            return Err(SessionError::not_implemented(
                "meta regress, fixed(multiplicative)",
            ));
        } else if matches!(
            lower.as_str(),
            "noomitted"
                | "noemptycells"
                | "baselevels"
                | "allbaselevels"
                | "nofvlabel"
                | "fvlabel"
                | "cformat"
                | "pformat"
                | "sformat"
                | "nometashow"
                | "metashow"
        ) {
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    // Replay: `meta regress` with empty main body replays active `meta regress` estimates.
    if main_raw.trim().is_empty() {
        let Some(est) = session.active_estimation().cloned() else {
            return Err(SessionError::runtime(301, "last estimates not found"));
        };
        if est.cmd != "meta regress" {
            return Err(SessionError::runtime(301, "last estimates not found"));
        }
        session.r_returns_mut().clear();
        return est.publish_owned_with_display(session, level, display);
    }

    let (model, method) = resolve_non_mh_model_method(&decl, model, method, "meta regress")?;
    iter.check(model, method)?;
    if model == MetaModelKind::Common {
        return Err(SessionError::runtime(
            498,
            "common-effect model not allowed with meta regress",
        ));
    }
    if se_adj != SeAdj::Default && model != MetaModelKind::Random {
        return Err(SessionError::runtime(
            184,
            "se(khartung) only allowed with random-effects models",
        ));
    }

    let (mods_raw, if_expr, in_range) = extract_if_in(main_raw)?;
    let mods_trim = mods_raw.trim();
    if mods_trim.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let rhs_expanded = expand_plain_wildcards(session.dataset(), mods_trim)?;
    let parsed_rhs = parse_factor_varlist(&rhs_expanded)?;

    let mut required_numeric_vars = vec!["_meta_es".to_string(), "_meta_se".to_string()];
    required_numeric_vars.extend(parsed_rhs.referenced_variables());
    let sample = build_estimation_sample(
        session,
        &SampleRoleSpec {
            if_expr,
            in_range,
            required_numeric_vars,
            required_any_type_vars: Vec::new(),
            weight: None,
        },
    )?;
    let k = sample.n_kept();
    if k == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let kept_rows = sample.kept_rows();
    let ds = session.dataset();
    let y: Vec<f64> = extract_numeric_cow(ds, "_meta_es", kept_rows)?.into_owned();
    let se: Vec<f64> = extract_numeric_cow(ds, "_meta_se", kept_rows)?.into_owned();
    if se.iter().any(|&s| !s.is_finite() || s < 0.0) {
        return Err(SessionError::runtime(459, "_meta_se must be nonnegative"));
    }

    let include_constant = !noconstant;
    let mut x_exp =
        expand_design_matrix_of_regress(ds, &sample, &parsed_rhs, include_constant)?.into_owned();
    let all_rows: Vec<usize> = (0..k).collect();
    let ones_w = vec![1.0; k];
    let kept_x = screen_collinear(&mut x_exp, &all_rows, &ones_w, false);
    let px = kept_x.len();
    if px == 0 || k < px {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }
    let x_mat = gather_x(&x_exp, &all_rows, &kept_x);

    let fit = fit_meta_model(&x_mat, &y, &se, k, px, model, method, iter.with(se_adj))?;

    // Null model `tau2_0` for `e(R2) = 100 * max(0, 1 - tau2 / tau2_0)` and `e(_meta_ll_r)`.
    let null_fit_opt = if model == MetaModelKind::Random {
        Some(summarize_slice(
            &y,
            &se,
            model,
            method,
            iter.with(SeAdj::Default),
        )?)
    } else {
        None
    };
    let r2_val = null_fit_opt.as_ref().map(|nf| {
        if nf.tau2 > 0.0 {
            100.0 * (1.0 - fit.tau2 / nf.tau2).max(0.0)
        } else {
            0.0
        }
    });

    add_regression_weights(session, (kept_rows, &se), fit.tau2)?;

    let kx = x_exp.spec.n_cols();
    let (b_full, v_full) = embed(&fit.b, &fit.v_mat, &kept_x, kx);
    let design = x_exp.spec;
    let stripes: Vec<(String, String)> = design.columns.iter().map(|c| c.stripe.clone()).collect();
    let non_cons: Vec<usize> = kept_x
        .iter()
        .copied()
        .filter(|&c| {
            !matches!(
                design.columns[c].components.as_slice(),
                [FittedComponent::Constant]
            )
        })
        .collect();
    let (w_stat, w_df) = wald_invsym(&b_full, &v_full, kx, &non_cons);
    let use_t = se_adj != SeAdj::Default && fit.df_q > 0;
    let df_m = w_df as f64;
    let (chi2_opt, f_opt, df_r_opt, p_model) = if w_df == 0 {
        (None, None, None, f64::NAN)
    } else if use_t {
        let f_val = w_stat / df_m;
        let df_r = fit.df_q as f64;
        (None, Some(f_val), Some(df_r), f_tail(df_m, df_r, f_val))
    } else {
        (Some(w_stat), None, None, chi2_tail(df_m, w_stat))
    };

    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", k as f64);
    put(&mut scalars, "tau2", fit.tau2);
    put(&mut scalars, "I2_res", fit.i2);
    put(&mut scalars, "H2_res", fit.h2);
    if let Some(r2) = r2_val {
        put(&mut scalars, "R2", r2);
    }
    put(&mut scalars, "Q_res", fit.q);
    put(&mut scalars, "df_Q_res", fit.df_q as f64);
    put(&mut scalars, "p_Q_res", fit.p_q);
    put(&mut scalars, "df_m", df_m);
    if let Some(c2) = chi2_opt {
        put(&mut scalars, "chi2", c2);
    }
    if let Some(fv) = f_opt {
        put(&mut scalars, "F", fv);
    }
    if let Some(dfr) = df_r_opt {
        put(&mut scalars, "df_r", dfr);
    }
    put(&mut scalars, "p", p_model);
    put(&mut scalars, "level", level);
    put(
        &mut scalars,
        "noconstant",
        if noconstant { 1.0 } else { 0.0 },
    );
    if model == MetaModelKind::Random
        && matches!(
            method,
            MetaMethod::Reml | MetaMethod::Eb | MetaMethod::Pmandel
        )
    {
        put(
            &mut scalars,
            "converged",
            if fit.converged { 1.0 } else { 0.0 },
        );
    }
    if model == MetaModelKind::Random && matches!(method, MetaMethod::Reml | MetaMethod::Ml) {
        let full_ll = if method == MetaMethod::Reml {
            fit.ll_reml
        } else {
            fit.ll_ml
        };
        put(&mut scalars, "_meta_ll", full_ll);
        if let Some(ref nf) = null_fit_opt {
            let null_ll = if method == MetaMethod::Reml {
                nf.ll_reml
            } else {
                nf.ll_ml
            };
            put(&mut scalars, "_meta_ll_r", null_ll);
        }
    }

    let title = match model {
        MetaModelKind::Random => "Random-effects meta-regression",
        MetaModelKind::Fixed => "Fixed-effects meta-regression",
        MetaModelKind::Common => "Common-effect meta-regression",
    };
    let indep_names: Vec<String> = non_cons.iter().map(|&c| stripes[c].1.clone()).collect();
    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "meta regress"),
            ("cmd1", "meta_cmd_regress"),
            ("cmdline", &format!("meta regress {}", rest.trim())),
            ("depvar", "_meta_es"),
            ("indepvars", &indep_names.join(" ")),
            ("title", title),
            ("model", model.name()),
            ("method", method.stata_name()),
            ("predict", "meta_cmd_regress_p"),
            ("estat_cmd", "meta_estat"),
            ("wtype", "iweight"),
            ("wexp", "= _meta_regweight"),
            ("marginsdefault", "predict(fitted fixedonly)"),
            ("marginsok", "default FITted XB"),
            (
                "marginsnotok",
                "stdp RESiduals STDF REFfects XBU Hat Leverage",
            ),
            ("properties", "b V"),
        ],
    );

    let res = EstimationResult {
        cmd: "meta regress".to_string(),
        depvar: "_meta_es".to_string(),
        title: title.to_string(),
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
        use_t_dist: use_t,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    session.r_returns_mut().clear();
    res.publish_owned_with_display(session, level, display)
}

/// `predict` handler for `meta regress` (`xb` default, `stdp`, `residuals`, `fitted`).
pub(crate) fn predict_meta_regress(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let targets = parse_predict_targets(session, &head, 1, session.default_numeric_type())?;
    let [(name, storage)] = targets.vars.as_slice() else {
        return Err(SessionError::runtime(
            103,
            "predict expects a single new variable",
        ));
    };
    let opts = split_option_tokens(opts_raw);
    let mut stat: Option<String> = None;
    let mut fixedonly = false;
    for opt in opts {
        let lower = opt.name.clone();
        let next_stat = if lower == "xb" {
            Some("xb")
        } else if lower == "stdp" {
            Some("stdp")
        } else if abbrev(&lower, "residuals", 3) {
            Some("residuals")
        } else if abbrev(&lower, "fitted", 3) {
            Some("fitted")
        } else if abbrev(&lower, "reffects", 3) {
            Some("reffects")
        } else if abbrev(&lower, "leverage", 3) || lower == "hat" {
            Some("leverage")
        } else if lower == "fixedonly" {
            fixedonly = true;
            None
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        };
        if let Some(st) = next_stat {
            if stat.is_some() {
                return Err(SessionError::runtime(
                    184,
                    "only one prediction statistic may be specified",
                ));
            }
            stat = Some(st.to_string());
        }
    }
    if fixedonly && !matches!(stat.as_deref(), Some("fitted" | "residuals")) {
        return Err(SessionError::runtime(
            184,
            "option fixedonly may only be combined with fitted or residuals",
        ));
    }
    let stat = stat.unwrap_or_else(|| "xb".to_string());

    let n_obs = session.dataset().n_obs();
    let eq_name = est.stripes.first().map(|(eq, _)| eq.as_str()).unwrap_or("");
    let tau2 = match est.scalars.get("tau2") {
        Some(StataScalar::Float(v)) => *v,
        _ => 0.0,
    };
    let mut out: Vec<Option<f64>> = vec![None; n_obs];
    for i in 0..n_obs {
        if !mask[i] {
            continue;
        }
        let xb = eval_equation_xb(&est.design, &est.b, eq_name, session, i)?;
        let val = match stat.as_str() {
            "xb" => xb,
            "stdp" => eval_equation_stdp(&est.design, &est.v, est.b.len(), eq_name, session, i)?,
            "fitted" => {
                if fixedonly || tau2 <= 0.0 {
                    xb
                } else if let (
                    Some(xb_v),
                    Some(StataNum::Finite(y_v)),
                    Some(StataNum::Finite(se_v)),
                ) = (
                    xb,
                    session
                        .dataset()
                        .variable("_meta_es")
                        .and_then(|v| v.data().get_num(i)),
                    session
                        .dataset()
                        .variable("_meta_se")
                        .and_then(|v| v.data().get_num(i)),
                ) {
                    // Empirical Bayes BLUP `xb + (tau2 / (tau2 + se^2)) * (y - xb)`.
                    let u_eb = (tau2 / (tau2 + se_v * se_v)) * (y_v - xb_v);
                    Some(xb_v + u_eb)
                } else {
                    None
                }
            }
            "residuals" => {
                if let (Some(xb_v), Some(StataNum::Finite(y_v)), Some(StataNum::Finite(se_v))) = (
                    xb,
                    session
                        .dataset()
                        .variable("_meta_es")
                        .and_then(|v| v.data().get_num(i)),
                    session
                        .dataset()
                        .variable("_meta_se")
                        .and_then(|v| v.data().get_num(i)),
                ) {
                    let u_eb = if !fixedonly && tau2 > 0.0 {
                        (tau2 / (tau2 + se_v * se_v)) * (y_v - xb_v)
                    } else {
                        0.0
                    };
                    Some(y_v - xb_v - u_eb)
                } else {
                    None
                }
            }
            "reffects" => {
                if let (Some(xb_v), Some(StataNum::Finite(y_v)), Some(StataNum::Finite(se_v))) = (
                    xb,
                    session
                        .dataset()
                        .variable("_meta_es")
                        .and_then(|v| v.data().get_num(i)),
                    session
                        .dataset()
                        .variable("_meta_se")
                        .and_then(|v| v.data().get_num(i)),
                ) {
                    let u_eb = if tau2 > 0.0 {
                        (tau2 / (tau2 + se_v * se_v)) * (y_v - xb_v)
                    } else {
                        0.0
                    };
                    Some(u_eb)
                } else {
                    None
                }
            }
            "leverage" => {
                if let (Some(se_v), Some(stdp_v)) = (
                    session
                        .dataset()
                        .variable("_meta_se")
                        .and_then(|v| v.data().get_num(i))
                        .and_then(|n| match n {
                            StataNum::Finite(v) if v > 0.0 => Some(v),
                            _ => None,
                        }),
                    eval_equation_stdp(&est.design, &est.v, est.b.len(), eq_name, session, i)?,
                ) {
                    let w_i = 1.0 / (se_v * se_v + tau2).max(1e-300);
                    Some(w_i * stdp_v * stdp_v)
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(v) = val
            && v.is_finite()
        {
            out[i] = Some(v);
        }
    }
    let label = match stat.as_str() {
        "xb" => "Linear prediction",
        "stdp" => "S.E. of the prediction",
        "fitted" if fixedonly => "Fitted values; fixed portion (xb)",
        "fitted" => "Fitted values (xb + u)",
        "residuals" if fixedonly => "Residuals; fixed portion (y - xb)",
        "residuals" => "Residuals (y - (xb+u))",
        "reffects" => "Predicted random effects",
        "leverage" => "Leverage",
        _ => "",
    };
    add_prediction_variable(session, name, *storage, &out, label)?;
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// `meta bias` (Egger & Begg)
// ---------------------------------------------------------------------------------------------

fn exec_meta_bias(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let decl = read_meta_decl(session)?;
    let (main_raw, opts_raw) = split_options(rest);
    let (mods_raw, if_expr, in_range) = extract_if_in(main_raw)?;
    let mods_trim = mods_raw.trim();

    let mut test_kind: Option<&'static str> = None;
    let mut traditional = false;
    let mut model = None;
    let mut method = None;
    let mut se_adj = SeAdj::Default;
    let mut iter = Tau2Iter::default();
    for opt in split_option_tokens(opts_raw) {
        let lower = opt.name.clone();
        if iter.take(&lower, opt.arg.as_deref())? {
            continue;
        }
        if parse_model_option(&lower, opt.arg.as_deref(), false, &mut model, &mut method)? {
            continue;
        }
        if lower == "egger" && opt.arg.is_none() {
            if test_kind == Some("begg") {
                return Err(SessionError::runtime(
                    198,
                    "only one of egger or begg may be specified",
                ));
            }
            test_kind = Some("egger");
        } else if lower == "begg" && opt.arg.is_none() {
            if test_kind == Some("egger") {
                return Err(SessionError::runtime(
                    198,
                    "only one of egger or begg may be specified",
                ));
            }
            test_kind = Some("begg");
        } else if matches!(lower.as_str(), "harbord" | "peters") {
            return Err(SessionError::not_implemented(format!("meta bias, {lower}")));
        } else if abbrev(&lower, "traditional", 4) && opt.arg.is_none() {
            traditional = true;
        } else if lower == "se" {
            se_adj = parse_se_option(opt.arg.as_deref())?;
        } else if lower == "detail" || lower == "nometashow" || lower == "metashow" {
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    let Some(test_kind) = test_kind else {
        return Err(SessionError::runtime(
            198,
            "meta bias requires a test specification (egger or begg)",
        ));
    };

    if !mods_trim.is_empty() && (test_kind == "begg" || traditional) {
        return Err(SessionError::runtime(
            198,
            "moderators not allowed with begg or traditional egger test",
        ));
    }
    if traditional && se_adj != SeAdj::Default {
        return Err(SessionError::runtime(
            198,
            "se(khartung) not allowed with traditional egger test",
        ));
    }

    // When moderators are supplied, build the joint sample on `[_meta_es, _meta_se, mods]` and
    // run Egger's meta-regression of `_meta_es` on `[_meta_se, mods, _cons]`.
    if !mods_trim.is_empty() {
        let rhs_expanded = expand_plain_wildcards(session.dataset(), mods_trim)?;
        let parsed_rhs = parse_factor_varlist(&rhs_expanded)?;
        let mut req_vars = vec!["_meta_es".to_string(), "_meta_se".to_string()];
        req_vars.extend(parsed_rhs.referenced_variables());
        let sample = build_estimation_sample(
            session,
            &SampleRoleSpec {
                if_expr,
                in_range,
                required_numeric_vars: req_vars,
                required_any_type_vars: Vec::new(),
                weight: None,
            },
        )?;
        let k = sample.n_kept();
        let kept_rows = sample.kept_rows();
        let ds = session.dataset();
        let es: Vec<f64> = extract_numeric_cow(ds, "_meta_es", kept_rows)?.into_owned();
        let se: Vec<f64> = extract_numeric_cow(ds, "_meta_se", kept_rows)?.into_owned();
        if se.iter().any(|&s| !(s >= 0.0 && s.is_finite())) {
            return Err(SessionError::runtime(459, "_meta_se must be nonnegative"));
        }
        let mut x_mod = expand_design_matrix(ds, &sample, &parsed_rhs, "", true)?;
        let all_rows: Vec<usize> = (0..k).collect();
        let ones_w = vec![1.0; k];
        let kept_m = screen_collinear(&mut x_mod, &all_rows, &ones_w, false);
        let p_mod = kept_m.len();
        let p_tot = 1 + p_mod;
        if k <= p_tot {
            return Err(SessionError::runtime(
                2001,
                "insufficient observations for meta bias with moderators",
            ));
        }
        let x_mod_mat = gather_x(&x_mod, &all_rows, &kept_m);
        let mut x = Vec::with_capacity(k * p_tot);
        for i in 0..k {
            x.push(se[i]);
            x.extend_from_slice(&x_mod_mat[i * p_mod..(i + 1) * p_mod]);
        }
        let (eff_model, eff_method) =
            resolve_non_mh_model_method(&decl, model, method, "meta bias")?;
        iter.check(eff_model, eff_method)?;
        if se_adj != SeAdj::Default && eff_model != MetaModelKind::Random {
            return Err(SessionError::runtime(
                184,
                "se(khartung) only allowed with random-effects models",
            ));
        }
        let fit = fit_meta_model(
            &x,
            &es,
            &se,
            k,
            p_tot,
            eff_model,
            eff_method,
            iter.with(se_adj),
        )?;
        add_regression_weights(session, (kept_rows, &se), fit.tau2)?;
        let use_t = se_adj != SeAdj::Default && fit.df_q > 0;
        let df_opt = use_t.then_some(fit.df_q as f64);
        let crit = match df_opt {
            Some(df) => t_crit(df, decl.level),
            None => z_crit(decl.level),
        };
        let beta1 = fit.b[0];
        let se_b1 = fit.v_mat[0].max(0.0).sqrt();
        let stat1 = beta1 / se_b1;
        let p1 = two_sided_tail(stat1, df_opt);

        let mut col_names = Vec::with_capacity(p_tot);
        col_names.push("_meta_se".to_string());
        for &c in &kept_m {
            col_names.push(x_mod.spec.columns[c].stripe.1.clone());
        }
        let mut tbl_vals = Vec::with_capacity(9 * p_tot);
        let ses_all: Vec<f64> = (0..p_tot)
            .map(|j| fit.v_mat[j * p_tot + j].max(0.0).sqrt())
            .collect();
        let stats_all: Vec<f64> = (0..p_tot).map(|j| fit.b[j] / ses_all[j]).collect();
        let pvals_all: Vec<f64> = stats_all
            .iter()
            .map(|&s| two_sided_tail(s, df_opt))
            .collect();
        tbl_vals.extend_from_slice(&fit.b);
        tbl_vals.extend_from_slice(&ses_all);
        tbl_vals.extend_from_slice(&stats_all);
        tbl_vals.extend_from_slice(&pvals_all);
        for (b_j, se_j) in fit.b.iter().zip(&ses_all) {
            tbl_vals.push(b_j - crit * se_j);
        }
        for (b_j, se_j) in fit.b.iter().zip(&ses_all) {
            tbl_vals.push(b_j + crit * se_j);
        }
        tbl_vals.extend(std::iter::repeat_n(df_opt.unwrap_or(f64::NAN), p_tot));
        tbl_vals.extend(std::iter::repeat_n(crit, p_tot));
        tbl_vals.extend(std::iter::repeat_n(0.0, p_tot));

        let r = session.r_returns_mut();
        r.clear();
        r.set_scalar("beta1", StataScalar::from_f64(beta1));
        r.set_scalar("se", StataScalar::from_f64(se_b1));
        if use_t {
            r.set_scalar("t", StataScalar::from_f64(stat1));
        } else {
            r.set_scalar("z", StataScalar::from_f64(stat1));
        }
        r.set_scalar("p", StataScalar::from_f64(p1));
        r.set_scalar("tau2", StataScalar::from_f64(fit.tau2));
        r.set_matrix(
            "table",
            make_matrix(
                9,
                p_tot,
                [
                    "b",
                    "se",
                    if use_t { "t" } else { "z" },
                    "pvalue",
                    "ll",
                    "ul",
                    "df",
                    "crit",
                    "eform",
                ]
                .into_iter()
                .map(str::to_string)
                .collect(),
                col_names,
                &tbl_vals,
            ),
        );
        return Ok(());
    }

    let (rows, es, se) = collect_meta_sample(session, if_expr.as_deref(), in_range.as_ref())?;
    let k = es.len();
    let common = (MetaModelKind::Fixed, MetaMethod::Invvariance);
    if test_kind == "begg" {
        add_study_weights(session, &decl, common, (&rows, &es, &se), None)?;
    }
    if k < 3 {
        return Err(SessionError::runtime(
            2001,
            "meta bias requires at least 3 studies",
        ));
    }

    let r = session.r_returns_mut();
    r.clear();
    if test_kind == "begg" {
        // Begg & Mazumdar (1994) rank correlation test.
        let fixed_fit = summarize_slice(
            &es,
            &se,
            MetaModelKind::Fixed,
            MetaMethod::Invvariance,
            SeAdj::Default,
        )?;
        let theta_f = fixed_fit.b[0];
        let v_theta = fixed_fit.v_mat[0];
        let t_star: Vec<f64> = es
            .iter()
            .zip(&se)
            .map(|(&e, &s)| (e - theta_f) / (s * s - v_theta).max(1e-300).sqrt())
            .collect();
        let vars: Vec<f64> = se.iter().map(|&s| s * s).collect();
        let mut score = 0i64;
        for i in 0..k {
            for j in (i + 1)..k {
                let dt = t_star[i] - t_star[j];
                let dv = vars[i] - vars[j];
                let prod = dt * dv;
                if prod > 0.0 {
                    score += 1;
                } else if prod < 0.0 {
                    score -= 1;
                }
            }
        }
        let kf = k as f64;
        // Tie-corrected Kendall's S variance matching black-box Stata 19.5.
        let tie_groups = |vals: &[f64]| -> Vec<f64> {
            let mut s = vals.to_vec();
            s.sort_by(f64::total_cmp);
            let mut sizes = Vec::new();
            let mut i = 0;
            while i < s.len() {
                let mut j = i + 1;
                while j < s.len() && (s[j] - s[i]).abs() <= 1e-12 * s[i].abs().max(1.0) {
                    j += 1;
                }
                if j - i > 1 {
                    sizes.push((j - i) as f64);
                }
                i = j;
            }
            sizes
        };
        let t_ties = tie_groups(&t_star);
        let v_ties = tie_groups(&vars);
        let sum_t1: f64 = t_ties
            .iter()
            .map(|&t| t * (t - 1.0) * (2.0 * t + 5.0))
            .sum();
        let sum_u1: f64 = v_ties
            .iter()
            .map(|&u| u * (u - 1.0) * (2.0 * u + 5.0))
            .sum();
        let sum_t2: f64 = t_ties.iter().map(|&t| t * (t - 1.0) * (t - 2.0)).sum();
        let sum_u2: f64 = v_ties.iter().map(|&u| u * (u - 1.0) * (u - 2.0)).sum();
        let sum_t3: f64 = t_ties.iter().map(|&t| t * (t - 1.0)).sum();
        let sum_u3: f64 = v_ties.iter().map(|&u| u * (u - 1.0)).sum();
        let var_s = (kf * (kf - 1.0) * (2.0 * kf + 5.0) - sum_t1 - sum_u1) / 18.0
            + if kf > 2.0 {
                (sum_t2 * sum_u2) / (9.0 * kf * (kf - 1.0) * (kf - 2.0))
            } else {
                0.0
            }
            + (sum_t3 * sum_u3) / (2.0 * kf * (kf - 1.0));
        let se_s = var_s.max(0.0).sqrt();
        let s_f = score as f64;
        r.set_scalar("score", StataScalar::Float(s_f));
        r.set_scalar("se_score", StataScalar::from_f64(se_s));
        if se_s > 0.0 {
            // Black-box Stata 19.5: `r(z) = (score - 1) / se_score`, while two-sided
            // continuity-corrected `r(p) = 2 * Phi(-max(|score| - 1, 0) / se_score)`.
            let z_val = (s_f - 1.0) / se_s;
            let z_p = (s_f.abs() - 1.0).max(0.0) / se_s;
            let p_val = two_sided_tail(z_p, None);
            r.set_scalar("z", StataScalar::from_f64(z_val));
            r.set_scalar("p", StataScalar::from_f64(p_val));
            session.write_output_line(&format!(
                "Begg's test: score={score} z={z_val:.4} p={p_val:.4}"
            ));
        } else {
            r.set_scalar("p", StataScalar::Float(1.0));
            session.write_output_line(&format!("Begg's test: score={score} p=1.0000"));
        }
        return Ok(());
    }

    // Egger's regression test: regress `es` on `[se, 1]` via meta-regression.
    let mut x = Vec::with_capacity(k * 2);
    for &s in &se {
        x.push(s);
        x.push(1.0);
    }
    if traditional {
        let fit = fit_meta_model(
            &x,
            &es,
            &se,
            k,
            2,
            MetaModelKind::Fixed,
            MetaMethod::Invvariance,
            SeAdj::Default,
        )?;
        add_regression_weights(session, (&rows, &se), 0.0)?;
        let r = session.r_returns_mut();
        let df = (k - 2) as f64;
        let phi = (fit.q / df).max(1e-300);
        let beta1 = fit.b[0];
        let beta0 = fit.b[1];
        let se_b1 = (phi * fit.v_mat[0]).sqrt();
        let se_b0 = (phi * fit.v_mat[3]).sqrt();
        let t_val = beta1 / se_b1;
        let t0 = beta0 / se_b0;
        let p_val = two_sided_tail(t_val, Some(df));
        let p0 = two_sided_tail(t0, Some(df));
        let crit = t_crit(df, decl.level);
        r.set_scalar("beta1", StataScalar::from_f64(beta1));
        r.set_scalar("se", StataScalar::from_f64(se_b1));
        r.set_scalar("t", StataScalar::from_f64(t_val));
        r.set_scalar("p", StataScalar::from_f64(p_val));
        r.set_scalar("tau2", StataScalar::Float(0.0));
        r.set_scalar("phi", StataScalar::from_f64(phi));
        r.set_matrix(
            "table",
            make_matrix(
                9,
                2,
                ["b", "se", "t", "pvalue", "ll", "ul", "df", "crit", "eform"]
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
                vec!["_meta_se".to_string(), "_cons".to_string()],
                &[
                    beta1,
                    beta0,
                    se_b1,
                    se_b0,
                    t_val,
                    t0,
                    p_val,
                    p0,
                    beta1 - crit * se_b1,
                    beta0 - crit * se_b0,
                    beta1 + crit * se_b1,
                    beta0 + crit * se_b0,
                    df,
                    df,
                    crit,
                    crit,
                    0.0,
                    0.0,
                ],
            ),
        );
    } else {
        let (eff_model, eff_method) =
            resolve_non_mh_model_method(&decl, model, method, "meta bias")?;
        iter.check(eff_model, eff_method)?;
        if se_adj != SeAdj::Default && eff_model != MetaModelKind::Random {
            return Err(SessionError::runtime(
                184,
                "se(khartung) only allowed with random-effects models",
            ));
        }
        let fit = fit_meta_model(&x, &es, &se, k, 2, eff_model, eff_method, iter.with(se_adj))?;
        add_regression_weights(session, (&rows, &se), fit.tau2)?;
        let r = session.r_returns_mut();
        let use_t = se_adj != SeAdj::Default && fit.df_q > 0;
        let df_opt = use_t.then_some(fit.df_q as f64);
        let crit = match df_opt {
            Some(df) => t_crit(df, decl.level),
            None => z_crit(decl.level),
        };
        let beta1 = fit.b[0];
        let beta0 = fit.b[1];
        let se_b1 = fit.v_mat[0].max(0.0).sqrt();
        let se_b0 = fit.v_mat[3].max(0.0).sqrt();
        let stat1 = beta1 / se_b1;
        let stat0 = beta0 / se_b0;
        let p_val = two_sided_tail(stat1, df_opt);
        let p0 = two_sided_tail(stat0, df_opt);
        let df_cell = df_opt.unwrap_or(f64::NAN);
        r.set_scalar("beta1", StataScalar::from_f64(beta1));
        r.set_scalar("se", StataScalar::from_f64(se_b1));
        if use_t {
            r.set_scalar("t", StataScalar::from_f64(stat1));
        } else {
            r.set_scalar("z", StataScalar::from_f64(stat1));
        }
        r.set_scalar("p", StataScalar::from_f64(p_val));
        r.set_scalar("tau2", StataScalar::from_f64(fit.tau2));
        r.set_matrix(
            "table",
            make_matrix(
                9,
                2,
                [
                    "b",
                    "se",
                    if use_t { "t" } else { "z" },
                    "pvalue",
                    "ll",
                    "ul",
                    "df",
                    "crit",
                    "eform",
                ]
                .into_iter()
                .map(str::to_string)
                .collect(),
                vec!["_meta_se".to_string(), "_cons".to_string()],
                &[
                    beta1,
                    beta0,
                    se_b1,
                    se_b0,
                    stat1,
                    stat0,
                    p_val,
                    p0,
                    beta1 - crit * se_b1,
                    beta0 - crit * se_b0,
                    beta1 + crit * se_b1,
                    beta0 + crit * se_b0,
                    df_cell,
                    df_cell,
                    crit,
                    crit,
                    0.0,
                    0.0,
                ],
            ),
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// `meta trimfill` (Duval & Tweedie 2000)
// ---------------------------------------------------------------------------------------------

const TRIMFILL_OPTS: &str = "\
    RANDOM[] COMMON FIXED Level() ESTimator() ITERMETHod() POOLMETHod() LEFT RIGHT FUNNEL[] \
    ITERate() EFORM[] OR RR NOMETASHOW METASHOW NOLOG LOG CFORMAT() PFORMAT() SFORMAT()";

/// `itermethod()` and `poolmethod()`: `common`, `fixed`, or a random-effects method.
fn parse_trimfill_method(name: &str) -> Result<(MetaModelKind, MetaMethod), SessionError> {
    match name {
        "common" => Ok((MetaModelKind::Common, MetaMethod::Invvariance)),
        "fixed" => Ok((MetaModelKind::Fixed, MetaMethod::Invvariance)),
        _ => MetaMethod::parse(name)
            .ok()
            .filter(|m| !m.is_common_effect() && !name.bytes().any(|b| b.is_ascii_uppercase()))
            .map(|m| (MetaModelKind::Random, m))
            .ok_or_else(|| SessionError::runtime(198, format!("invalid method `{name}`"))),
    }
}

/// Duval and Tweedie's number of studies missing on the other side of `theta`, from the signed
/// distances to it.
fn missing_studies(distances: &[f64], estimator: &str) -> usize {
    let n = distances.len();
    let mut ranked: Vec<(f64, bool)> = distances.iter().map(|&v| (v.abs(), v > 0.0)).collect();
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
    let positive = ranked.iter().enumerate().filter(|(_, (_, pos))| *pos);
    let t_n: f64 = positive.map(|(rank, _)| (rank + 1) as f64).sum();
    let nf = n as f64;
    let k0 = match estimator {
        // The rightmost run of positive ranks.
        "run" => ranked.iter().rev().take_while(|(_, pos)| *pos).count() as f64 - 1.0,
        "quadratic" => {
            // Black-box Stata 19.5: no study is missing when the discriminant is negative.
            let disc = 2.0 * nf * nf - 4.0 * t_n + 0.25;
            if disc < 0.0 {
                0.0
            } else {
                nf - 0.5 - disc.sqrt()
            }
        }
        _ => (4.0 * t_n - nf * (nf + 1.0)) / (2.0 * nf - 1.0),
    };
    (k0.max(0.0).round() as usize).min(n)
}

/// `meta trimfill [if] [in] [, options]`: the nonparametric trim-and-fill analysis of publication
/// bias, and with `funnel` its funnel plot.
fn exec_meta_trimfill(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let decl = read_meta_decl(session)?;
    let (main_raw, opts_raw) = split_options(rest);
    let (if_expr, in_range) = no_varlist(main_raw)?;
    let opts = plots::parse_command_opts(&[TRIMFILL_OPTS], opts_raw)?;
    // `eform`, `or`, and `rr` change only the displayed table.
    plots::EsDisplay::parse(&decl, opts_raw)?;
    let bad = |what: &str| SessionError::option_not_allowed(what);
    let given = |key: &str| opts.iter().find(|(k, _)| *k == key);
    let text = |key: &str| given(key).map(|(_, arg)| arg.trim());
    if given("NOMETASHOW").is_some() && given("METASHOW").is_some() {
        return Err(bad("nometashow metashow"));
    }
    if opts.iter().filter(|(k, _)| *k == "FUNNEL[]").count() > 1 {
        return Err(SessionError::runtime(
            184,
            "options funnel and funnel() may not be combined",
        ));
    }

    let (mut model, mut method) = (None, None);
    for (key, arg) in &opts {
        let name = plots::option_word(key);
        parse_model_option(&name, Some(arg), false, &mut model, &mut method)?;
    }
    let level = match given("Level()") {
        Some((_, arg)) => parse_level_option(Some(arg))?,
        None => decl.level,
    };
    let estimator = match text("ESTimator()") {
        None => "linear",
        Some(name) => ["linear", "run", "quadratic"]
            .into_iter()
            .zip([3, 3, 4])
            .find(|(full, min)| abbrev(name, full, *min))
            .map(|(full, _)| full)
            .ok_or_else(|| bad(&format!("estimator({name})")))?,
    };
    if given("LEFT").is_some() && given("RIGHT").is_some() {
        return Err(bad("left right"));
    }
    let max = text("ITERate()")
        .map(|n| n.parse::<usize>().map_err(|_| bad("iterate()")))
        .transpose()?;
    let (iter_name, pool_name) = (text("ITERMETHod()"), text("POOLMETHod()"));
    let named = iter_name.is_some() || pool_name.is_some();
    if model.is_some() && named {
        return Err(SessionError::runtime(
            184,
            "random(), common, and fixed may not be combined with itermethod() or poolmethod()",
        ));
    }
    let base = resolve_non_mh_model_method(&decl, model, method, "meta trimfill")?;
    let iter_by = iter_name.map_or(Ok(base), parse_trimfill_method)?;
    let pool_by = pool_name.map_or(Ok(base), parse_trimfill_method)?;

    // Black-box Stata 19.5: studies are missing on the left when the slope of the fixed-effects
    // Egger regression is positive. It takes every study, whatever `if` and `in` say, and leaves
    // its weights in the data.
    let left = if given("LEFT").is_some() || given("RIGHT").is_some() {
        given("LEFT").is_some()
    } else {
        let (rows, es, se) = collect_meta_sample(session, None, None)?;
        let k = es.len();
        if k < 2 {
            return Err(SessionError::runtime(2001, "insufficient observations"));
        }
        add_regression_weights(session, (&rows, &se), 0.0)?;
        let x: Vec<f64> = se.iter().flat_map(|s| [*s, 1.0]).collect();
        let by = (MetaModelKind::Fixed, MetaMethod::Invvariance);
        let egger = fit_meta_model(&x, &es, &se, k, 2, by.0, by.1, SeAdj::Default);
        let slope = egger.map(|fit| fit.b[0]).map_err(|_| {
            SessionError::runtime(
                3202,
                "the standard errors do not determine the side to impute",
            )
        })?;
        slope > 0.0
    };

    // Black-box Stata 19.5: an empty sample gives missing results, not an error.
    let (_, es, se) = match collect_meta_sample(session, if_expr.as_deref(), in_range.as_ref()) {
        Err(e) if e.rc() == 2000 => Default::default(),
        other => other?,
    };
    // `iterate()` also limits the iterations of `tau^2`.
    let controls = Tau2Iter {
        max,
        ..Tau2Iter::default()
    };
    let fit = |es: &[f64], se: &[f64], (model, method): (MetaModelKind, MetaMethod)| {
        summarize_slice(es, se, model, method, controls.with(SeAdj::Default))
    };
    let k = es.len();
    let observed = fit(&es, &se, pool_by)?;

    // Studies from the side with the excess inwards.
    let side = if left { 1.0 } else { -1.0 };
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| (side * es[b]).total_cmp(&(side * es[a])));
    let (mut theta, mut k0, mut converged) = (f64::NAN, 0, k == 0);
    for _ in 0..max.unwrap_or(100) {
        if converged {
            break;
        }
        // A new estimate without the `k0` outermost studies.
        let mut kept = order[k0..].to_vec();
        kept.sort_unstable();
        let of = |v: &[f64]| -> Vec<f64> { kept.iter().map(|&i| v[i]).collect() };
        if kept.is_empty() {
            break;
        }
        theta = fit(&of(&es), &of(&se), iter_by)?.b[0];
        let distances: Vec<f64> = es.iter().map(|e| side * (e - theta)).collect();
        let found = missing_studies(&distances, estimator);
        converged = found == k0;
        k0 = found;
    }
    if !converged && max.is_none() {
        return Err(SessionError::runtime(
            430,
            "the trim-and-fill algorithm failed to converge",
        ));
    }

    // Mirror images of the trimmed studies, the innermost first.
    let mirrored = order[..k0].iter().rev();
    let imputed: Vec<(f64, f64)> = mirrored.map(|&i| (2.0 * theta - es[i], se[i])).collect();
    let (mut all_es, mut all_se) = (es, se);
    all_es.extend(imputed.iter().map(|(es, _)| es));
    all_se.extend(imputed.iter().map(|(_, se)| se));
    let total = fit(&all_es, &all_se, pool_by)?;
    let stats = |fit: &MetaFitResult, k: usize| {
        let (theta, se, lb, ub, ..) = summary_stats_for_fit(fit, level, SeAdj::Default, k);
        [theta, se, lb, ub]
    };
    let (before, after) = (stats(&observed, k), stats(&total, k + k0));

    if let Some((_, options)) = given("FUNNEL[]") {
        let fill = plots::TrimfillFunnel {
            es: &all_es,
            se: &all_se,
            n_observed: k,
            theta: after[0],
            method: pool_by,
        };
        let command = format!("meta trimfill {}", rest.trim());
        plots::trimfill_funnel(session, &decl, options, &fill, &command)?;
    }

    let r = session.r_returns_mut();
    r.clear();
    for (name, v) in [
        ("K_imputed", k0),
        ("K", k),
        ("K_observed", k),
        ("K_total", k + k0),
        ("converged", usize::from(converged)),
    ] {
        r.set_scalar(name, StataScalar::Float(v as f64));
    }
    let side = if left { "left" } else { "right" };
    r.set_macro("level", plots::plot_number(level, "%9.0g"));
    r.set_macro("side", side);
    r.set_macro("estimator", estimator);
    // Black-box Stata 19.5: when one of the methods is typed, only typed ones are returned.
    let default = match base.0 {
        MetaModelKind::Random => base.1.stata_name(),
        kind => kind.name(),
    };
    for (name, typed) in [("itermethod", iter_name), ("poolmethod", pool_name)] {
        if let Some(text) = typed.or((!named).then_some(default)) {
            r.set_macro(name, text);
        }
    }
    let names =
        |list: &str| -> Vec<String> { list.split_whitespace().map(str::to_string).collect() };
    let imputed_values: Vec<f64> = imputed.iter().flat_map(|(es, se)| [*es, *se]).collect();
    if imputed.is_empty() {
        r.set_matrix(
            "imputed",
            make_matrix(1, 1, names("r1"), names("c1"), &[f64::NAN]),
        );
    } else {
        let number = |v: f64| plots::plot_number(v, "%9.0g");
        let pair = |(es, se): &(f64, f64)| format!("{} {}", number(*se), number(*es));
        let pairs: Vec<String> = imputed.iter().map(pair).collect();
        r.set_macro("toadd", pairs.join(" "));
        let table = make_matrix(k0, 2, row_names(k0), names("ES SE"), &imputed_values);
        r.set_matrix("imputed", table);
    }
    let tau2 = if pool_by.0 == MetaModelKind::Random {
        total.tau2
    } else {
        f64::NAN
    };
    let mut results = after.to_vec();
    results.extend([tau2, total.q, total.i2, total.h2, total.q_kh_sum]);
    let columns = names("theta se ci_lb ci_ub tau2 Q I2 H2 Q_kh");
    r.set_matrix(
        "imputedres",
        make_matrix(1, 9, names("r1"), columns, &results),
    );
    let row = |n: usize, [theta, _, lb, ub]: [f64; 4]| [n as f64, theta, lb, ub];
    let columns = ["Nb studies", "ES", "Lower CI", "Upper CI"].map(str::to_string);
    let table = [row(k, before), row(k + k0, after)].concat();
    let table = make_matrix(2, 4, names("Observed Total"), columns.to_vec(), &table);
    r.set_matrix("table", table);
    session.write_output_line(&format!(
        "Trim-and-fill analysis ({estimator} estimator, imputing on the {side}): observed K={k} \
         theta={:.6}, observed + imputed K={} theta={:.6}",
        before[0],
        k + k0,
        after[0]
    ));
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// `meta galbraithplot` / `meta labbeplot` (`meta forestplot` and `meta funnelplot`: `plots`)
// ---------------------------------------------------------------------------------------------

/// `meta galbraithplot` / `meta labbeplot` are not implemented (`r(199)`).
fn exec_meta_plot(session: &mut StataSession, kind: &str, _rest: &str) -> Result<(), SessionError> {
    let decl = read_meta_decl(session)?;
    if kind == "labbeplot" && decl.datatype != "binary" {
        return Err(SessionError::runtime(
            198,
            "meta labbeplot is only allowed for binary data",
        ));
    }
    Err(SessionError::not_implemented(format!("meta {kind}")))
}
