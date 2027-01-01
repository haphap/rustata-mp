//! `meta meregress depvar [indepvars] || levelvar: [varlist] [|| ...], essevariable()`:
//! multilevel mixed-effects meta-regression with known sampling variances.
//!
//! The model is `y = X b + sum_l Z_l u_l + e` with nested groups, `Var(u_l) = G_l` and
//! `e_i ~ N(0, se_i^2)`. With `G = T T'`, a group is integrated out through
//! `|V| = |R| |I + T'Z'R^-1 Z T|` and the matching Schur complement of the cross products, from the
//! innermost level outward, so an evaluation costs `O(n)`. `T` is linear in the parameters
//! (standard deviations, a Cholesky factor, or the two roots of an exchangeable matrix), which
//! keeps zero variances and correlations of one inside the parameter space. Every number carries
//! its gradient and Hessian in the parameters, so Newton steps and `e(V)` are exact. Large random
//! effects next to small sampling errors cancel most digits of a group's cross products: the
//! evaluations that would lose too many, and the fixed effects, use pairs of `f64` ([`Wide`]).
//!
//! Fails closed with `r(199)`: `covariance(custom)`, `constraints()`, `emonly`, crossed effects
//! (`R.varname`), and covariance matrices too large for exact second derivatives. The tolerance
//! options are checked but not used: the maximizer has its own criteria.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::iter;
use std::ops::{Add, Mul, Range, Sub};

use super::add_or_replace_num_var;
use super::plots::{number_format_ok, parse_plot_opts, plot_number};
use crate::commands::{InRange, eval_row_mask, extract_if_in, resolve_varlist, split_options};
use crate::dataset::ts_ops::{
    canonical_term, is_ts_column_name, materialize_ts_columns, with_ts_columns,
};
use crate::dataset::{StataNum, StataStorageType};
use crate::estimation::estout::abbrev_row_label;
use crate::estimation::factor::{
    ExpandedDesignMatrix, FittedComponent, expand_design_matrix, expand_plain_wildcards,
    parse_factor_varlist,
};
use crate::estimation::fixreg_bridge::extract_numeric_cow;
use crate::estimation::heavy_math::{
    aux_column_spec, eval_equation_stdp, eval_equation_xb, maximize_damped_spd,
};
use crate::estimation::ml_common::{
    MlDerivs, MlProblem, abbrev, chi2_tail, embed, invert_sym, matmul, parse_iterate, put,
    put_macros, row_matrix, sym_eigen, sym_invsym_pivoted, transpose, wald_invsym,
};
use crate::estimation::predict::{
    add_prediction_variable, parse_predict_targets, predict_head_and_mask,
};
use crate::estimation::result::{
    DisplayOptions, EstimationResult, FeKeyAtom, PredictionLink, parse_level_option,
};
use crate::estimation::sample::{SampleIndexMap, SampleRoleSpec, build_estimation_sample};
use crate::session::{
    MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

const CMD: &str = "meta meregress";
/// Half a gigabyte.
const MAX_CELLS: f64 = 67_108_864.0;
// Black-box Stata 19.5: the shortest abbreviations depend on where an option is typed.
const FE_OPTS: &str = "NOCONStant CONSTraints() COLlinear";
const RE_OPTS: &str = "COVariance() NOConstant COllinear";
const FIT_OPTS: &str = "\
    ESSEvariable() ESVARvariable() REML MLe EMITERate() EMTOLerance() EMONLY EMLOG EMDOTs \
    DIFficult TECHnique() ITERate() LOg NOLOg TRace GRADient SHOWSTEP HESSian SHOWTOLerance \
    TOLerance() LTOLerance() NRTOLerance() NONRTOLerance MATSQRT MATLOG STDERR NOSTDERR \
    DOTS NODOTS NOFVLABEL";
const REPLAY_OPTS: &str = "FVLABel NOFVLABel LSTRETCH RETable HEADer GRoup";
const SHOW_OPTS: &str = "\
    Level() STDDEViations VARiance ESTMetric HOMTest NOHOMTest NORETable NOFETable NOHEADer \
    NOGRoup NOCNSReport NOCI NOPValues OMITted NOOMITted VSQUISH EMPTYcells NOEMPTYcells \
    BASElevels ALLBASElevels FVWRAP() FVWRAPON() CFORMAT() PFORMAT() SFORMAT() NOLSTRETCH \
    COEFLegend SELEGEND";
/// Black-box Stata 19.5: reporting options that may be repeated, always and at estimation only.
const FREE_OPTS: [&str; 4] = ["NOOMITted", "NOEMPTYcells", "NOFVLABel", "NOLSTRETCH"];
const FREE_FIT_OPTS: [&str; 4] = ["NOLOg", "STDDEViations", "VARiance", "NOHOMTest"];

fn err(rc: i32, text: &str) -> SessionError {
    SessionError::runtime(rc, text)
}

// ---------------------------------------------------------------------------------------------
// Syntax
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cov {
    Independent,
    Identity,
    Exchangeable,
    Unstructured,
}

impl Cov {
    fn parse(raw: &str) -> Result<Self, SessionError> {
        let word = raw.split_whitespace().next().unwrap_or("");
        for (name, min, cov) in [
            ("independent", 3, Self::Independent),
            ("identity", 2, Self::Identity),
            ("exchangeable", 2, Self::Exchangeable),
            ("unstructured", 2, Self::Unstructured),
        ] {
            if abbrev(raw.trim(), name, min) {
                return Ok(cov);
            }
        }
        if abbrev(word, "custom", 3) && word != raw.trim() {
            return Err(SessionError::not_implemented(format!(
                "{CMD}, covariance(custom)"
            )));
        }
        Err(err(198, "invalid covariance() specification"))
    }

    fn name(self) -> &'static str {
        match self {
            Self::Independent => "Independent",
            Self::Identity => "Identity",
            Self::Exchangeable => "Exchangeable",
            Self::Unstructured => "Unstructured",
        }
    }

    /// Standard deviations and correlations of `q` random effects.
    fn n_params(self, q: usize) -> (usize, usize) {
        match self {
            Self::Independent => (q, 0),
            Self::Identity => (q.min(1), 0),
            Self::Exchangeable => (1, 1),
            Self::Unstructured => (q, q * (q - 1) / 2),
        }
    }
}

/// What the random-effects parameters are shown as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Metric {
    Sd,
    Var,
    Estimation,
}

/// Reporting options, shared by estimation and replay.
struct Show {
    level: f64,
    metric: Metric,
    display: DisplayOptions,
    noretable: bool,
    nogroup: bool,
    nohomtest: bool,
}

impl Show {
    fn parse(
        session: &StataSession,
        opts: &[(&'static str, String)],
        replay: bool,
    ) -> Result<Self, SessionError> {
        let has = |key: &str| opts.iter().any(|(k, _)| *k == key);
        let metric = match (has("STDDEViations"), has("VARiance"), has("ESTMetric")) {
            (true, true, _) => {
                return Err(err(
                    if replay { 198 } else { 184 },
                    "options stddeviations and variance may not be combined",
                ));
            }
            (_, true, true) | (true, _, true) => {
                return Err(err(198, "only one of the reporting metrics is allowed"));
            }
            (_, true, _) => Metric::Var,
            (_, _, true) => Metric::Estimation,
            _ => Metric::Sd,
        };
        if metric == Metric::Estimation && (has("NOFETable") || has("NORETable")) {
            return Err(err(198, "estmetric shows a single table"));
        }
        // An empty argument counts as none.
        let given = |key: &'static str| {
            let ends = move |k: &str| k.ends_with(key);
            let args = opts.iter().filter(move |(k, _)| ends(k));
            args.map(|(_, arg)| arg.trim()).filter(|a| !a.is_empty())
        };
        for format in given("FORMAT()") {
            if !number_format_ok(format) {
                return Err(err(7, "invalid display format"));
            }
        }
        Ok(Self {
            level: match given("Level()").next() {
                Some(arg) => parse_level_option(Some(arg))?,
                None => crate::runtime::ado_spine::confidence_level(session),
            },
            metric,
            display: DisplayOptions {
                noheader: has("NOHEADer"),
                notable: has("NOFETable"),
                eform: false,
            },
            noretable: has("NORETable"),
            nogroup: has("NOGRoup"),
            nohomtest: has("NOHOMTest"),
        })
    }
}

struct ReEquation {
    level_var: String,
    rhs: String,
    noconstant: bool,
    cov: Cov,
    keep_collinear: bool,
}

struct Spec {
    depvar: String,
    indepvars: String,
    /// The moderators as typed.
    typed: String,
    noconstant: bool,
    if_expr: Option<String>,
    in_range: Option<InRange>,
    /// The `if` and `in` of empty equations.
    loose: (Option<String>, Option<InRange>),
    equations: Vec<ReEquation>,
    /// The variable of `essevariable()`, or of `esvarvariable()` with `true`.
    se_var: (String, bool),
    reml: bool,
    max_iter: usize,
    technique: String,
    optmetric: &'static str,
    nostderr: bool,
    show: Show,
}

/// The equations between top-level `||`.
fn split_equations(rest: &str) -> Vec<&str> {
    let (mut parts, mut start, mut depth, mut quoted) = (Vec::new(), 0, 0i32, false);
    let bytes = rest.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => quoted = !quoted,
            b'(' if !quoted => depth += 1,
            b')' if !quoted => depth -= 1,
            b'|' if !quoted && depth <= 0 && bytes.get(i + 1) == Some(&b'|') => {
                parts.push(&rest[start..i]);
                i += 1;
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    parts.push(&rest[start..]);
    parts
}

/// The numeric variables `names`, or the variables under their time-series operators, exist:
/// `r(111)` or `r(109)`.
fn check_numeric(
    session: &mut StataSession,
    names: Vec<String>,
    rows: (Option<&String>, Option<&InRange>),
) -> Result<(), SessionError> {
    materialize_ts_columns(session, &names)?;
    let roles = SampleRoleSpec {
        if_expr: rows.0.cloned(),
        in_range: rows.1.cloned(),
        required_numeric_vars: names,
        required_any_type_vars: Vec::new(),
        weight: None,
    };
    build_estimation_sample(session, &roles).map(|_| ())
}

/// The options whose argument is not a number of its kind are invalid; those with an empty
/// argument count as absent.
fn check_arguments(opts: Options) -> Result<Options, SessionError> {
    let valid = |&(key, ref arg): &(&str, String)| match key {
        "FVWRAP()" | "FVWRAPON()" if arg.trim().is_empty() => true,
        "FVWRAP()" => (arg.trim().parse()).is_ok_and(|v: f64| v >= 0.0 && v.fract() == 0.0),
        "FVWRAPON()" => ["word", "width"].iter().any(|w| abbrev(arg.trim(), w, 3)),
        "ITERate()" | "EMITERate()" => arg.trim().parse::<i64>().is_ok(),
        _ if key.ends_with("TOLerance()") => arg.trim().parse::<f64>().is_ok(),
        _ => true,
    };
    if !opts.iter().all(valid) {
        return Err(err(198, "invalid argument in an option"));
    }
    let given = |(key, arg): &(&str, String)| !key.ends_with("()") || !arg.trim().is_empty();
    Ok(opts.into_iter().filter(given).collect())
}

type Options = Vec<(&'static str, String)>;

/// Options by one name each, whatever their shortest abbreviation is.
fn parse_options(tables: &[&'static str], raw: &str) -> Result<Options, SessionError> {
    let mut opts = parse_plot_opts(tables, raw)?;
    for (key, _) in &mut opts {
        *key = match *key {
            "COllinear" => "COLlinear",
            "NOConstant" => "NOCONStant",
            "NOFVLABEL" => "NOFVLABel",
            key => key,
        };
    }
    Ok(opts)
}

/// `r(198)` for options that exclude each other, such as `omitted` and `noomitted`. Black-box
/// Stata 19.5: `homtest nohomtest` is valid at estimation.
fn check_conflicts(opts: &Options, replay: bool) -> Result<(), SessionError> {
    let has = |key: &str| opts.iter().any(|(k, _)| k.eq_ignore_ascii_case(key));
    let both = |(a, b): (&str, &str)| has(a) && has(b);
    let pairs = [
        ("reml", "mle"),
        ("matsqrt", "matlog"),
        ("emlog", "emdots"),
        ("coeflegend", "selegend"),
        ("noci", "nopvalues"),
    ];
    let negated = |key: &str| has(&format!("no{key}")) && (replay || key != "HOMTest");
    if pairs.into_iter().any(both) || opts.iter().any(|(key, _)| negated(key)) {
        return Err(err(198, "conflicting options"));
    }
    Ok(())
}

/// `r(198)` for an option given twice, other than those in `free`.
fn check_repeated(opts: &Options, free: &[&str]) -> Result<(), SessionError> {
    let mut seen = BTreeSet::new();
    let mut again = |key: &&'static str| !free.contains(key) && !seen.insert(*key);
    match opts.iter().any(|(key, _)| again(key)) {
        true => Err(err(198, "option specified more than once")),
        false => Ok(()),
    }
}

/// Black-box Stata 19.5: the checks are made in the order written here.
fn parse_spec(session: &mut StataSession, rest: &str) -> Result<Spec, SessionError> {
    let mut model_opts: Options = Vec::new();
    // Black-box Stata 19.5: the options of empty equations, and `collinear` wherever it is typed,
    // are options of the last equation.
    let mut loose: Options = Vec::new();
    let (mut if_expr, mut in_range) = (None, None);
    let mut loose_rows = (None, None);
    let mut typed_equations: Vec<(String, String, Options)> = Vec::new();
    let mut fixed = (String::new(), false);
    for (idx, part) in split_equations(rest).into_iter().enumerate() {
        let (body, opts_raw) = split_options(part);
        let own = if idx == 0 { FE_OPTS } else { RE_OPTS };
        let opts = parse_options(&[own, FIT_OPTS, SHOW_OPTS], opts_raw)?;
        let (body, part_if, part_in) = extract_if_in(body)?;
        let empty = idx > 0 && body.trim().is_empty();
        let twice_if = part_if.is_some() && (if_expr.is_some() || loose_rows.0.is_some());
        if twice_if || (part_in.is_some() && (in_range.is_some() || loose_rows.1.is_some())) {
            return Err(err(198, "if and in may be specified only once"));
        }
        let (own_if, own_in) = if empty {
            (&mut loose_rows.0, &mut loose_rows.1)
        } else {
            (&mut if_expr, &mut in_range)
        };
        *own_if = own_if.take().or(part_if);
        *own_in = own_in.take().or(part_in);
        let (own, shared): (Options, Options) = opts
            .into_iter()
            .partition(|(key, _)| FE_OPTS.contains(key) || *key == "COVariance()");
        model_opts.extend(shared);
        let (pooled, own): (Options, Options) = own
            .into_iter()
            .partition(|(key, _)| empty || *key == "COLlinear");
        loose.extend(pooled);
        let noconstant = own.iter().any(|(k, _)| *k == "NOCONStant");
        if own.iter().any(|(k, _)| *k == "CONSTraints()") {
            return Err(SessionError::not_implemented(format!(
                "{CMD}, constraints()"
            )));
        }
        if idx == 0 {
            fixed = (body.trim().to_string(), noconstant);
        } else if !empty {
            let Some((level, rhs)) = body.split_once(':') else {
                return Err(err(198, "invalid random-effects equation: `:' expected"));
            };
            typed_equations.push((level.trim().to_string(), rhs.trim().to_string(), own));
        }
    }
    check_repeated(&loose, &[])?;
    check_repeated(&model_opts, &[FREE_FIT_OPTS, FREE_OPTS].concat())?;

    // The fixed portion.
    let (fe_raw, noconstant) = fixed;
    if fe_raw.is_empty() {
        return Err(err(100, "depvar required"));
    }
    if fe_raw.contains('[') {
        return Err(err(101, "weights not allowed"));
    }
    let Some((.., own)) = typed_equations.last_mut() else {
        return Err(err(100, "random-effects equation required"));
    };
    if !loose.is_empty() && !own.is_empty() {
        return Err(err(198, "options of the last equation given twice"));
    }
    own.extend(loose);
    let varlist = expand_plain_wildcards(session.dataset(), &fe_raw)?;
    let (depvar, indepvars) = varlist.split_once(' ').unwrap_or((&varlist, ""));
    let indepvars = indepvars.trim().to_string();
    let depvar = canonical_term(depvar);
    if depvar.contains(['.', '#', '(']) && !is_ts_column_name(&depvar) {
        return Err(err(198, "depvar may not be a factor variable"));
    }
    let typed = fe_raw.split_once(char::is_whitespace);
    let typed = typed.map_or("", |(_, rest)| rest.trim()).to_string();
    if indepvars.is_empty() && noconstant {
        return Err(err(100, "independent variables required with noconstant"));
    }
    let mut names = parse_factor_varlist(&indepvars)?.referenced_variables();
    names.push(depvar.clone());
    let operators = names.iter().any(|name| name.contains('.'));
    check_numeric(session, names, (if_expr.as_ref(), in_range.as_ref()))?;

    // Levels, the sampling errors, and the random-effects terms.
    let single = |session: &StataSession, name: &str| -> Result<String, SessionError> {
        if name.is_empty() || name.contains('.') {
            return Err(err(101, "factor variables and operators not allowed"));
        }
        let found = resolve_varlist(session.dataset(), name, false)?;
        match found.as_slice() {
            [one] => Ok(one.clone()),
            _ => Err(err(103, "too many variables specified")),
        }
    };
    let mut level_vars: Vec<String> = Vec::new();
    for (level, ..) in &typed_equations {
        if level.contains(char::is_whitespace) {
            return Err(err(198, "invalid random-effects level"));
        }
        level_vars.push(match level.as_str() {
            "_all" => level.clone(),
            _ => single(session, level)?,
        });
    }
    let model_opts = check_arguments(model_opts)?;
    let has = |key: &str| model_opts.iter().any(|(k, _)| *k == key);
    let arg = |key: &str| {
        let found = model_opts.iter().find(|(k, _)| *k == key);
        found.map(|(_, arg)| arg.trim())
    };
    let (se, var) = (arg("ESSEvariable()"), arg("ESVARvariable()"));
    let se_var = se.or(var).map(|name| single(session, name));
    let se_var = se_var.transpose()?;
    check_numeric(session, se_var.iter().cloned().collect(), (None, None))?;
    let mut equations: Vec<ReEquation> = Vec::new();
    for (e, (_, rhs, own)) in typed_equations.iter().enumerate() {
        let var = &level_vars[e];
        if e > 0 && var != &level_vars[e - 1] && level_vars[..e].contains(var) {
            return Err(err(198, "a level may not be nested in itself"));
        }
        equations.push(random_equation(session, var, rhs, own)?);
        // The constant belongs to the last equation of a level that has one.
        let (last, earlier) = equations.split_last_mut().expect("just pushed");
        for eq in earlier.iter_mut().filter(|eq| eq.level_var == *var) {
            eq.noconstant |= !last.noconstant;
        }
    }

    let Some(se_var) = se_var else {
        return Err(err(
            100,
            "one of essevariable() or esvarvariable() is required",
        ));
    };
    if se.is_some() && var.is_some() {
        return Err(err(
            198,
            "only one of essevariable() or esvarvariable() is allowed",
        ));
    }
    check_conflicts(&model_opts, false)?;
    if has("EMONLY") {
        return Err(SessionError::not_implemented(format!("{CMD}, emonly")));
    }
    let technique = arg("TECHnique()").unwrap_or("nr").to_string();
    if !matches!(technique.as_str(), "nr" | "bfgs" | "dfp") {
        return Err(err(198, "invalid technique()"));
    }
    let max_iter = match arg("ITERate()") {
        // A negative limit means none.
        Some(raw) if !raw.starts_with('-') => parse_iterate(Some(raw))?,
        _ => 300,
    };
    let show = Show::parse(session, &model_opts, false)?;
    if operators {
        return Err(err(101, "time-series operators not allowed"));
    }
    Ok(Spec {
        depvar,
        indepvars,
        typed,
        noconstant,
        if_expr,
        in_range,
        loose: loose_rows,
        equations,
        se_var: (se_var, var.is_some()),
        reml: !has("MLe"),
        max_iter,
        technique,
        optmetric: if has("MATLOG") { "matlog" } else { "matsqrt" },
        nostderr: has("NOSTDERR"),
        show,
    })
}

fn random_equation(
    session: &mut StataSession,
    level_var: &str,
    rhs: &str,
    opts: &Options,
) -> Result<ReEquation, SessionError> {
    if rhs.split_whitespace().any(|t| t.starts_with("R.")) {
        return Err(SessionError::not_implemented(format!(
            "{CMD} with crossed effects (R.varname)"
        )));
    }
    // Any variable that cannot be used is `r(198)` here.
    let mut terms = || -> Result<String, SessionError> {
        let rhs = expand_plain_wildcards(session.dataset(), rhs)?;
        let names = parse_factor_varlist(&rhs)?.referenced_variables();
        check_numeric(session, names, (None, None))?;
        Ok(rhs)
    };
    let rhs = terms().map_err(|_| err(198, "invalid random-effects varlist"))?;
    let has = |key: &str| opts.iter().any(|(k, _)| *k == key);
    let keep_collinear = has("COLlinear");
    // Black-box Stata 19.5: `collinear` keeps a repeated variable, which is then invalid.
    let mut seen = BTreeSet::new();
    let mut again = |term: &str| {
        let var = term.strip_prefix("c.").unwrap_or(term);
        (!var.contains(['.', '#', '(']) || is_ts_column_name(var)) && !seen.insert(var.to_string())
    };
    if keep_collinear && rhs.split_whitespace().any(&mut again) {
        return Err(err(198, "random effect repeated within an equation"));
    }
    let cov = opts.iter().find(|(k, _)| *k == "COVariance()");
    let cov = cov.map_or("", |(_, arg)| arg.trim());
    Ok(ReEquation {
        level_var: level_var.to_string(),
        rhs,
        noconstant: has("NOCONStant"),
        cov: if cov.is_empty() {
            Cov::Independent
        } else {
            Cov::parse(cov)?
        },
        keep_collinear,
    })
}

// ---------------------------------------------------------------------------------------------
// Numbers with their first and second derivatives
// ---------------------------------------------------------------------------------------------

/// The numbers of an evaluation.
trait Real: Copy + From<f64> + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> {
    /// `v` in this precision.
    fn from_wide(v: Wide) -> Self;
    fn to_f64(self) -> f64;
    fn recip(self) -> Self;
    fn ln(self) -> Self;
}

impl Real for f64 {
    fn from_wide(v: Wide) -> Self {
        v.0
    }

    fn to_f64(self) -> f64 {
        self
    }

    fn recip(self) -> Self {
        Self::recip(self)
    }

    fn ln(self) -> Self {
        Self::ln(self)
    }
}

/// The unevaluated sum of two `f64`, the second at most half a unit in the last place of the
/// first: about 32 significant digits (Dekker 1971).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Wide(f64, f64);

impl Wide {
    const ZERO: Self = Self(0.0, 0.0);

    /// `a + b`, exactly.
    fn sum(a: f64, b: f64) -> Self {
        let sum = a + b;
        let from_b = sum - a;
        Self(sum, (a - (sum - from_b)) + (b - from_b))
    }

    /// `a + b`, exactly, for `b` no larger than `a`.
    fn renormalize(a: f64, b: f64) -> Self {
        let sum = a + b;
        Self(sum, b - (sum - a))
    }

    /// `a * b`, exactly.
    fn product(a: f64, b: f64) -> Self {
        // 26 leading bits and the rest.
        let split = |v: f64| {
            let shifted = 134_217_729.0 * v;
            let high = shifted - (shifted - v);
            (high, v - high)
        };
        let (product, (ah, al), (bh, bl)) = (a * b, split(a), split(b));
        Self(product, ((ah * bh - product) + ah * bl + al * bh) + al * bl)
    }

    fn sqrt(self) -> Self {
        let root = self.0.sqrt();
        let left = self - Self::product(root, root);
        Self::from(root) + left * Self::from(0.5 / root)
    }

    fn dot(a: &[Self], b: &[Self]) -> Self {
        let products = a.iter().zip(b).map(|(x, y)| *x * *y);
        products.fold(Self::ZERO, |total, v| total + v)
    }
}

impl From<f64> for Wide {
    fn from(v: f64) -> Self {
        Self(v, 0.0)
    }
}

impl Add for Wide {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        let (high, low) = (Self::sum(self.0, other.0), Self::sum(self.1, other.1));
        let sum = Self::renormalize(high.0, high.1 + low.0);
        Self::renormalize(sum.0, sum.1 + low.1)
    }
}

impl Sub for Wide {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self + Self(-other.0, -other.1)
    }
}

impl Mul for Wide {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        let high = Self::product(self.0, other.0);
        let cross = self.0 * other.1 + self.1 * other.0;
        Self::renormalize(high.0, high.1 + cross)
    }
}

impl Real for Wide {
    fn from_wide(v: Wide) -> Self {
        v
    }

    fn to_f64(self) -> f64 {
        self.0
    }

    fn recip(self) -> Self {
        let near = Self::from(self.0.recip());
        near + near * (Self::from(1.0) - self * near)
    }

    /// Sums of logarithms do not cancel: 16 digits do.
    fn ln(self) -> Self {
        Self::from(self.0.ln() + self.1 / self.0)
    }
}

/// Arithmetic on numbers stored with their gradient and packed lower Hessian in `p` parameters
/// (`w = 1 + p + p(p+1)/2` cells each; `p = 0` for values alone).
#[derive(Clone, Copy)]
struct Jets {
    p: usize,
    w: usize,
}

impl Jets {
    /// Cells of one number, which may be too many to hold.
    fn cells(p: usize) -> f64 {
        1.0 + p as f64 * (p as f64 + 3.0) / 2.0
    }

    const fn new(p: usize) -> Self {
        Self {
            p,
            w: 1 + p + p * (p + 1) / 2,
        }
    }

    /// `out += s * a * b`.
    fn add_product<R: Real>(self, out: &mut [R], s: f64, a: &[R], b: &[R]) {
        let s = R::from(s);
        let (sa, sb) = (s * a[0], s * b[0]);
        out[0] = out[0] + sa * b[0];
        if self.p == 0 {
            return;
        }
        for ((o, x), y) in out[1..].iter_mut().zip(&a[1..]).zip(&b[1..]) {
            *o = *o + (sa * *y + sb * *x);
        }
        let mut cell = 1 + self.p;
        for i in 1..=self.p {
            for j in 1..=i {
                out[cell] = out[cell] + s * (a[i] * b[j] + a[j] * b[i]);
                cell += 1;
            }
        }
    }

    /// `out += f(a)` for a function with the value and derivatives `f` at `a`.
    fn add_function<R: Real>(self, out: &mut [R], a: &[R], f: [R; 3]) {
        out[0] = out[0] + f[0];
        for (o, x) in out[1..].iter_mut().zip(&a[1..]) {
            *o = *o + f[1] * *x;
        }
        let mut cell = 1 + self.p;
        for i in 1..=self.p {
            for j in 1..=i {
                out[cell] = out[cell] + f[2] * a[i] * a[j];
                cell += 1;
            }
        }
    }

    /// Eliminate the first `q` columns of the `d x d` symmetric matrix `m` (lower triangle),
    /// adding the log of its pivots to `logdet`. `None` unless every pivot is positive.
    fn eliminate<R: Real>(self, m: &mut [R], d: usize, q: usize, logdet: &mut [R]) -> Option<()> {
        let w = self.w;
        let zero = R::from(0.0);
        let mut col = vec![zero; d * w];
        let mut ratio = vec![zero; w];
        for k in 0..q {
            for i in k..d {
                let at = (i * d + k) * w;
                col[i * w..(i + 1) * w].copy_from_slice(&m[at..at + w]);
            }
            let pivot = &col[k * w..(k + 1) * w];
            let v = pivot[0];
            if !(v.to_f64() > 0.0 && v.to_f64().is_finite()) {
                return None;
            }
            let once = v.recip();
            let twice = once * once;
            self.add_function(logdet, pivot, [v.ln(), once, zero - twice]);
            let mut inverse = vec![zero; w];
            let third = R::from(2.0) * twice * once;
            self.add_function(&mut inverse, pivot, [once, zero - twice, third]);
            for i in k + 1..d {
                ratio.fill(zero);
                self.add_product(&mut ratio, 1.0, &col[i * w..(i + 1) * w], &inverse);
                for j in k + 1..=i {
                    let at = (i * d + j) * w;
                    let other = &col[j * w..(j + 1) * w];
                    self.add_product(&mut m[at..at + w], -1.0, &ratio, other);
                }
            }
        }
        Some(())
    }
}

// ---------------------------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------------------------

/// The random effects of one equation.
struct Block {
    cov: Cov,
    names: Vec<String>,
    /// The unit of each random effect's standard deviation.
    unit: Vec<f64>,
}

impl Block {
    fn q(&self) -> usize {
        self.names.len()
    }

    fn n_params(&self) -> usize {
        let (sds, corrs) = self.cov.n_params(self.q());
        sds + corrs
    }

    /// `T` with `G = T T'`: the entries `(row, col, parameter, coefficient)`.
    fn factor(&self) -> Vec<(usize, usize, usize, f64)> {
        let q = self.q();
        match self.cov {
            Cov::Independent => (0..q).map(|k| (k, k, k, 1.0)).collect(),
            Cov::Identity => (0..q).map(|k| (k, k, 0, 1.0)).collect(),
            Cov::Exchangeable => {
                // The symmetric root `a (I - J/q) + b J/q`.
                let cells = (0..q).flat_map(|i| (0..q).map(move |j| (i, j)));
                let mean = 1.0 / q as f64;
                cells
                    .flat_map(|(i, j)| {
                        let own = if i == j { 1.0 - mean } else { -mean };
                        [(i, j, 0, own), (i, j, 1, mean)]
                    })
                    .collect()
            }
            Cov::Unstructured => {
                let cells = (0..q).flat_map(|i| (0..=i).map(move |j| (i, j)));
                cells
                    .map(|(i, j)| (i, j, i * (i + 1) / 2 + j, 1.0))
                    .collect()
            }
        }
    }

    /// Start with the variance `s2` for each random effect, uncorrelated.
    fn start(&self, s2: f64) -> Vec<f64> {
        let mut phi = vec![0.0; self.n_params()];
        for (i, j, k, _) in self.factor() {
            if i == j {
                phi[k] = s2.sqrt();
            }
        }
        phi
    }

    /// Stata's parameters at `phi`: log standard deviations, then arc-hyperbolic-tangent
    /// correlations.
    fn natural(&self, phi: &[f64]) -> Natural {
        const TINY: f64 = 1e-7;
        const ZERO: f64 = 1e-4;
        let (q, p) = (self.q(), self.n_params());
        let away = |v: f64| if v.abs() < TINY { TINY } else { v };
        let mut out = Natural {
            theta: vec![0.0; p],
            jac: vec![0.0; p * p],
            zero: vec![false; p],
            singular: false,
        };
        match self.cov {
            Cov::Independent | Cov::Identity => {
                for (k, sd) in phi.iter().copied().map(away).enumerate() {
                    out.zero[k] = sd.abs() < ZERO;
                    out.theta[k] = (sd.abs() * self.unit[k]).ln();
                    out.jac[k * p + k] = 1.0 / sd;
                }
            }
            Cov::Exchangeable => {
                let (a, b, m) = (away(phi[0]), away(phi[1]), q as f64);
                // `q` variances, `1 + rho` and `1 - rho` up to the same factor.
                let total = (m - 1.0) * a * a + b * b;
                let up = (m - 2.0) * a * a + 2.0 * b * b;
                out.singular = (total / m).sqrt() < ZERO;
                out.theta[0] = 0.5 * (total / m).ln() + self.unit[0].ln();
                out.theta[1] = 0.5 * (up / (m * a * a)).ln();
                out.jac.copy_from_slice(&[
                    (m - 1.0) * a / total,
                    b / total,
                    (m - 2.0) * a / up - 1.0 / a,
                    2.0 * b / up,
                ]);
            }
            Cov::Unstructured => {
                let at = |i: usize, j: usize| i * (i + 1) / 2 + j;
                let l = |i: usize, j: usize| match phi[at(i, j)] {
                    v if i == j => away(v),
                    v => v,
                };
                let sds: Vec<f64> = (0..q)
                    .map(|i| (0..=i).map(|j| l(i, j).powi(2)).sum::<f64>().sqrt())
                    .collect();
                for (i, &sd) in sds.iter().enumerate() {
                    out.zero[i] = sd < ZERO;
                    out.singular |= out.zero[i] || (q > 2 && l(i, i).abs() < ZERO * sd);
                    out.theta[i] = (sd * self.unit[i]).ln();
                    for j in 0..=i {
                        out.jac[i * p + at(i, j)] = l(i, j) / (sd * sd);
                    }
                }
                let pairs = (0..q).flat_map(|i| (i + 1..q).map(move |j| (i, j)));
                for (row, (i, j)) in (q..p).zip(pairs) {
                    let dot: f64 = (0..=i).map(|k| l(i, k) * l(j, k)).sum();
                    let rho = (dot / (sds[i] * sds[j])).clamp(-1.0, 1.0);
                    // `1 - rho^2`, without cancellation for two effects.
                    let rest = match q {
                        2 => (l(1, 1) / sds[1]).powi(2),
                        _ => ((1.0 - rho) * (1.0 + rho)).max(TINY * TINY),
                    };
                    out.theta[row] = rho.signum() * ((1.0 + rho.abs()) / rest.sqrt()).ln();
                    let slope = |own: f64, own_sd: f64, other: f64, other_sd: f64| {
                        (other / other_sd - rho * own / own_sd) / (own_sd * rest)
                    };
                    for k in 0..=j {
                        let from_i = if k <= i { l(i, k) } else { 0.0 };
                        if k <= i {
                            out.jac[row * p + at(i, k)] = slope(from_i, sds[i], l(j, k), sds[j]);
                        }
                        out.jac[row * p + at(j, k)] = slope(l(j, k), sds[j], from_i, sds[i]);
                    }
                }
            }
        }
        out
    }
}

/// The parameters of a covariance matrix as Stata reports them.
struct Natural {
    theta: Vec<f64>,
    /// `d theta / d phi`, by row.
    jac: Vec<f64>,
    /// Standard deviations that are zero.
    zero: Vec<bool>,
    /// Singular in a way that leaves the standard errors undefined.
    singular: bool,
}

/// The random effects that share a grouping variable (consecutive equations at one level).
struct Level {
    var: String,
    blocks: Vec<Block>,
}

struct Model {
    levels: Vec<Level>,
    /// Rows in group order: the random-effects columns of the innermost to the outermost level,
    /// the orthonormal fixed-effects columns, and the outcome, all divided by the sampling
    /// standard error.
    data: Vec<Wide>,
    n: usize,
    px: usize,
    /// First row of each group (and the row count) by level.
    bounds: Vec<Vec<usize>>,
    /// The largest sum of squares in a group of each random-effects column, by level.
    reach: Vec<Vec<f64>>,
    /// The part of the log likelihood that does not depend on the parameters.
    constant: f64,
    reml: bool,
}

struct Evaluation<R> {
    /// `ln|V| - ln|R|`, `ln|Q'V^-1 Q|`, and the generalized residual sum of squares.
    parts: [Vec<R>; 3],
    /// Cross products of the fixed-effects columns and the outcome in the metric of `V`.
    cross: Vec<R>,
}

type Factor<R> = (Vec<(usize, usize)>, Vec<R>);

impl Model {
    fn blocks(&self) -> impl Iterator<Item = &Block> {
        self.levels.iter().flat_map(|l| &l.blocks)
    }

    fn q(&self, level: usize) -> usize {
        self.levels[level].blocks.iter().map(Block::q).sum()
    }

    /// The columns that involve this level or an outer one.
    fn width(&self, level: usize) -> usize {
        (0..=level).map(|l| self.q(l)).sum::<usize>() + self.px + 1
    }

    /// `T` of every level at `phi`: the cells that vary and all cells.
    fn factors<R: Real>(&self, jets: Jets, phi: &[f64]) -> Vec<Factor<R>> {
        let mut first = 0;
        let mut factor = |level: &Level| {
            let q: usize = level.blocks.iter().map(Block::q).sum();
            let mut cells = vec![R::from(0.0); q * q * jets.w];
            let mut used = Vec::new();
            let mut offset = 0;
            for block in &level.blocks {
                for (i, j, k, coef) in block.factor() {
                    let (i, j) = (offset + i, offset + j);
                    let cell = &mut cells[(i * q + j) * jets.w..][..jets.w];
                    let coef = R::from(coef);
                    cell[0] = cell[0] + coef * R::from(phi[first + k]);
                    if jets.p > 0 {
                        cell[1 + first + k] = cell[1 + first + k] + coef;
                    }
                    if used.last() != Some(&(i, j)) {
                        used.push((i, j));
                    }
                }
                offset += block.q();
                first += block.n_params();
            }
            (used, cells)
        };
        self.levels.iter().map(&mut factor).collect()
    }

    /// Integrate out the random effects of the group `rows` at `level`, adding the remaining
    /// cross products to `up`.
    fn group<R: Real>(
        &self,
        jets: Jets,
        level: usize,
        rows: Range<usize>,
        factors: &[Factor<R>],
        up: &mut [R],
        logdet: &mut [R],
    ) -> Option<()> {
        let (w, d, q) = (jets.w, self.width(level), self.q(level));
        let zero = R::from(0.0);
        let mut c = vec![zero; d * d * w];
        if level + 1 == self.levels.len() {
            for row in self.data[rows.start * d..rows.end * d].chunks_exact(d) {
                for (i, x) in row.iter().enumerate() {
                    let x = R::from_wide(*x);
                    for (j, y) in row[..=i].iter().enumerate() {
                        let cell = &mut c[(i * d + j) * w];
                        *cell = *cell + x * R::from_wide(*y);
                    }
                }
            }
        } else {
            let starts = &self.bounds[level + 1];
            let mut g = starts.partition_point(|&s| s < rows.start);
            while starts[g] < rows.end {
                let child = starts[g]..starts[g + 1];
                self.group(jets, level + 1, child, factors, &mut c, logdet)?;
                g += 1;
            }
        }
        // `C T` for the columns of this level, then `I + T'C T`.
        let (used, t) = &factors[level];
        let t_at = |i: usize, j: usize| &t[(i * q + j) * w..][..w];
        let mut ct = vec![zero; d * q * w];
        for i in 0..d {
            for &(j, k) in used {
                let at = if i >= j { i * d + j } else { j * d + i };
                let out = &mut ct[(i * q + k) * w..][..w];
                jets.add_product(out, 1.0, &c[at * w..][..w], t_at(j, k));
            }
        }
        for i in 0..q {
            c[i * d * w..(i * d + i + 1) * w].fill(zero);
            c[(i * d + i) * w] = R::from(1.0);
        }
        for &(j, k) in used {
            for b in 0..=k {
                let out = &mut c[(k * d + b) * w..][..w];
                jets.add_product(out, 1.0, t_at(j, k), &ct[(j * q + b) * w..][..w]);
            }
        }
        for i in q..d {
            c[i * d * w..(i * d + q) * w].copy_from_slice(&ct[i * q * w..(i + 1) * q * w]);
        }
        jets.eliminate(&mut c, d, q, logdet)?;
        let r = d - q;
        for i in 0..r {
            let from = &c[((i + q) * d + q) * w..][..(i + 1) * w];
            for (o, x) in up[i * r * w..][..(i + 1) * w].iter_mut().zip(from) {
                *o = *o + *x;
            }
        }
        Some(())
    }

    fn evaluate<R: Real>(&self, jets: Jets, phi: &[f64]) -> Option<Evaluation<R>> {
        let (w, r) = (jets.w, self.px + 1);
        let zero = R::from(0.0);
        let factors = self.factors(jets, phi);
        let mut m = vec![zero; r * r * w];
        let mut logdet = vec![zero; w];
        for group in self.bounds[0].windows(2) {
            self.group(jets, 0, group[0]..group[1], &factors, &mut m, &mut logdet)?;
        }
        let cross = m.chunks_exact(w).map(|cell| cell[0]).collect();
        let mut logdet_x = vec![zero; w];
        jets.eliminate(&mut m, r, self.px, &mut logdet_x)?;
        let rss = m[(r * r - 1) * w..].to_vec();
        Some(Evaluation {
            parts: [logdet, logdet_x, rss],
            cross,
        })
    }

    /// Whether `f64` keeps too few digits at `phi`. The cross products left when a group is
    /// integrated out can be smaller than those it started from by the trace of `T'Z'R^-1 Z T`.
    fn cancels(&self, phi: &[f64]) -> bool {
        let growth = |((_, t), reach): (Factor<f64>, &Vec<f64>)| -> f64 {
            let q = reach.len();
            (0..q * q).map(|c| reach[c / q] * t[c] * t[c]).sum()
        };
        let factors = self.factors(Jets::new(0), phi);
        (factors.into_iter().zip(&self.reach)).any(|level| growth(level) > 1e7)
    }

    /// The log (restricted) likelihood with its derivatives.
    fn log_likelihood(&self, jets: Jets, phi: &[f64]) -> Option<Vec<f64>> {
        fn combined<R: Real>(e: Evaluation<R>, reml: f64) -> Vec<f64> {
            let [logdet, logdet_x, rss] = e.parts;
            let cells = logdet.iter().zip(&logdet_x).zip(&rss);
            let cells = cells.map(|((v, x), r)| (v.to_f64(), x.to_f64(), r.to_f64()));
            cells.map(|(v, x, r)| -0.5 * (v + r) - reml * x).collect()
        }
        let reml = if self.reml { 0.5 } else { 0.0 };
        let mut ll = if self.cancels(phi) {
            combined(self.evaluate::<Wide>(jets, phi)?, reml)
        } else {
            combined(self.evaluate::<f64>(jets, phi)?, reml)
        };
        ll[0] += self.constant;
        Some(ll)
    }
}

impl MlProblem for Model {
    fn dim(&self) -> usize {
        self.blocks().map(Block::n_params).sum()
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        let ll = self.log_likelihood(Jets::new(0), b);
        ll.map_or(f64::NEG_INFINITY, |ll| ll[0])
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let p = b.len();
        let mut out = MlDerivs {
            ll: f64::NEG_INFINITY,
            grad: vec![0.0; p],
            neg_h: vec![0.0; p * p],
        };
        if let Some(ll) = self.log_likelihood(Jets::new(p), b) {
            out.ll = ll[0];
            out.grad.copy_from_slice(&ll[1..=p]);
            let mut cell = 1 + p;
            for i in 0..p {
                for j in 0..=i {
                    out.neg_h[i * p + j] = -ll[cell];
                    out.neg_h[j * p + i] = -ll[cell];
                    cell += 1;
                }
            }
        }
        out
    }
}

/// `X = Q R` with `X` and `Q` by column: `(Q, R, ln|det R|)`.
fn orthonormalize(mut q: Vec<Vec<Wide>>) -> (Vec<Vec<Wide>>, Vec<Wide>, f64) {
    let p = q.len();
    let mut r = vec![Wide::ZERO; p * p];
    let mut logdet = 0.0;
    for k in 0..p {
        let (done, rest) = q.split_at_mut(k);
        let col = &mut rest[0];
        for (j, share) in project(done, col).into_iter().enumerate() {
            r[j * p + k] = share;
        }
        let norm = Wide::dot(col, col).sqrt();
        r[k * p + k] = norm;
        logdet += norm.0.ln();
        let scale = norm.recip();
        col.iter_mut().for_each(|x| *x = *x * scale);
    }
    (q, r, logdet)
}

/// Take the projection on the orthonormal `basis` out of `col`: its coefficients.
fn project(basis: &[Vec<Wide>], col: &mut [Wide]) -> Vec<Wide> {
    let mut coef = vec![Wide::ZERO; basis.len()];
    // Twice is enough for orthogonality to rounding.
    for _ in 0..2 {
        for (unit, total) in basis.iter().zip(&mut coef) {
            let dot = Wide::dot(unit, col);
            *total = *total + dot;
            for (x, b) in col.iter_mut().zip(unit) {
                *x = *x - dot * *b;
            }
        }
    }
    coef
}

/// Which columns are independent of the constant and of the earlier ones. Black-box Stata 19.5: the
/// sum of squares they leave unexplained is above 1e-19 and above 1e-9 of the column's own.
fn independent<'a>(cols: impl Iterator<Item = &'a Vec<f64>>, constant: bool) -> Vec<bool> {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut keep = Vec::new();
    for (k, col) in cols.enumerate() {
        if k == 0 && constant {
            basis.push(vec![(col.len() as f64).sqrt().recip(); col.len()]);
        }
        let mut left = col.clone();
        for _ in 0..2 {
            for unit in &basis {
                let dot: f64 = unit.iter().zip(&left).map(|(a, b)| a * b).sum();
                left.iter_mut().zip(unit).for_each(|(x, b)| *x -= dot * b);
            }
        }
        let square = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>();
        let unexplained = square(&left);
        keep.push(unexplained > (1e-9 * square(col)).max(1e-19));
        if keep[k] {
            left.iter_mut().for_each(|x| *x /= unexplained.sqrt());
            basis.push(left);
        }
    }
    keep
}

/// The inverse of an upper triangular matrix.
fn invert_upper(r: &[Wide], p: usize) -> Vec<Wide> {
    let mut inv = vec![Wide::ZERO; p * p];
    for c in 0..p {
        for i in (0..=c).rev() {
            let mut left = Wide::from(if i == c { 1.0 } else { 0.0 });
            for k in i + 1..=c {
                left = left - r[i * p + k] * inv[k * p + c];
            }
            inv[i * p + c] = left * r[i * p + i].recip();
        }
    }
    inv
}

/// Fixed-effects regression with the known sampling variances.
struct Residuals {
    /// The orthonormal columns of the weighted design, `R`, and `ln|det R|`.
    q: Vec<Vec<Wide>>,
    r: Vec<Wide>,
    logdet: f64,
    /// Coefficients on `q`, and the weighted residuals.
    coef: Vec<Wide>,
    resid: Vec<Wide>,
    /// `Q_M`, the typical sampling variance, and the largest one relative to it.
    q_m: f64,
    typical: f64,
    widest: f64,
}

fn weighted_regression(cols: &[Vec<f64>], y: &[f64], se: &[f64]) -> Residuals {
    let whiten = |col: &Vec<f64>| -> Vec<Wide> {
        let each = col.iter().zip(se);
        each.map(|(x, s)| Wide::from(*x) * Wide::from(*s).recip())
            .collect()
    };
    let (q, r, logdet) = orthonormalize(cols.iter().map(whiten).collect());
    let mut resid = whiten(&y.to_vec());
    let coef = project(&q, &mut resid);
    let trace: f64 = (se.iter().enumerate())
        .map(|(i, s)| {
            let left = q.iter().fold(Wide::from(1.0), |l, c| l - c[i] * c[i]);
            left.0.max(0.0) / (s * s)
        })
        .sum();
    let typical = y.len().saturating_sub(q.len()) as f64 / trace;
    Residuals {
        q_m: Wide::dot(&resid, &resid).0,
        typical,
        widest: se.iter().fold(0.0, |most: f64, s| most.max(s * s)) / typical,
        q,
        r,
        logdet,
        coef,
        resid,
    }
}

/// Group identifiers by level: groups are nested, so an identifier stands for the values of its
/// level and of every outer one.
fn group_ids(
    session: &StataSession,
    levels: &[String],
    rows: &[usize],
) -> Result<Vec<Vec<usize>>, SessionError> {
    let mut outer = vec![0usize; rows.len()];
    let mut out = Vec::new();
    for name in levels {
        let mut seen: BTreeMap<(usize, Option<FeKeyAtom>), usize> = BTreeMap::new();
        let var = session.dataset().variable(name);
        if var.is_none() && name != "_all" {
            return Err(err(111, &format!("variable {name} not found")));
        }
        for (id, &row) in outer.iter_mut().zip(rows) {
            let value = var.and_then(|v| v.data().get(row));
            let atom = value.as_ref().and_then(FeKeyAtom::from_stata_value);
            let next = seen.len();
            *id = *seen.entry((*id, atom)).or_insert(next);
        }
        out.push(outer.clone());
    }
    Ok(out)
}

type RandomColumns = (Cov, Vec<String>, Vec<Vec<f64>>);

/// The covariance type, names, and columns of a random-effects equation. Black-box Stata 19.5: a
/// column that is constant to working precision is dropped. Of collinear columns the one with the
/// largest variance stays, whatever the order they were typed in, unless the equation has a factor
/// variable or an interaction: then the first ones stay. An equation with one column is `Identity`
/// unless its other columns are constant.
fn random_columns(
    session: &StataSession,
    sample: &SampleIndexMap,
    eq: &ReEquation,
) -> Result<RandomColumns, SessionError> {
    let parsed = parse_factor_varlist(&eq.rhs)?;
    let ExpandedDesignMatrix {
        spec, full_columns, ..
    } = expand_design_matrix(session.dataset(), sample, &parsed, "", !eq.noconstant)?;
    let active = spec.active_col_indices();
    let slopes = active.len() - usize::from(!eq.noconstant);
    let mut kept = vec![true; active.len()];
    let typed = |c: &usize| &full_columns[*c];
    let factors = spec.columns.iter().any(|c| {
        let level = |part: &FittedComponent| matches!(part, FittedComponent::FactorLevel { .. });
        c.components.len() > 1 || c.components.iter().any(level)
    });
    if eq.keep_collinear {
        let zero = |c: &usize| !independent(iter::once(typed(c)), false)[0];
        if active[..slopes].iter().any(zero) {
            return Err(err(3498, "a random-effects column is zero"));
        }
    } else if factors {
        let screened = independent(active[..slopes].iter().map(typed), !eq.noconstant);
        kept[..slopes].copy_from_slice(&screened);
    } else if slopes > 0 {
        let centered = |c: &usize| -> Vec<f64> {
            let col = &full_columns[*c];
            if !independent(iter::once(col), !eq.noconstant)[0] {
                return vec![0.0; col.len()];
            }
            let mean = col.iter().sum::<f64>() / col.len() as f64;
            let mean = if eq.noconstant { 0.0 } else { mean };
            col.iter().map(|x| x - mean).collect()
        };
        let centered: Vec<Vec<f64>> = active[..slopes].iter().map(centered).collect();
        // Summed in order of size: columns that are permutations of each other tie exactly.
        let dot = |i: usize, j: usize| -> f64 {
            let pairs = centered[i].iter().zip(&centered[j]);
            let mut products: Vec<f64> = pairs.map(|(a, b)| a * b).collect();
            products.sort_by(f64::total_cmp);
            products.iter().sum()
        };
        let cross: Vec<f64> = (0..slopes * slopes)
            .map(|k| dot(k / slopes, k % slopes))
            .collect();
        let (inverse, _) = sym_invsym_pivoted(&cross, slopes);
        for (i, keep) in kept[..slopes].iter_mut().enumerate() {
            *keep = inverse[i * slopes + i] != 0.0;
        }
    }
    let cov = match kept.iter().filter(|k| **k).count() {
        0 | 1 if eq.noconstant || slopes == 0 => Cov::Identity,
        1 if eq.cov == Cov::Exchangeable => {
            return Err(err(3301, "covariance(exchangeable) needs two effects"));
        }
        _ => eq.cov,
    };
    let (names, columns) = active
        .iter()
        .zip(kept)
        .filter(|(_, keep)| *keep)
        .map(|(&c, _)| (spec.columns[c].stripe.1.clone(), full_columns[c].clone()))
        .unzip();
    Ok((cov, names, columns))
}

/// Fitted parameters: `(b, V)` of the fixed effects and of the random-effects parameters in
/// Stata's metric.
struct Fit {
    beta: (Vec<f64>, Vec<f64>),
    theta: (Vec<f64>, Vec<f64>),
    ll: f64,
    converged: bool,
    iterations: usize,
}

fn fit(
    session: &StataSession,
    model: &Model,
    wls: &Residuals,
    spec: &Spec,
) -> Result<Fit, SessionError> {
    let max_iter = spec.max_iter;
    let df = (model.n - model.px) as f64;
    let n_effects: usize = model.blocks().map(Block::q).sum();
    let excess = (wls.q_m / df - 1.0).clamp(0.05, 1e8) / n_effects as f64;
    // Sampling variances that differ by powers of ten can make several maxima.
    let decades = wls.widest.log10().ceil().clamp(0.0, 30.0) as i32;
    let scaled = |k: i32| {
        let size = excess * 10f64.powi(k);
        model.blocks().flat_map(|b| b.start(size)).collect()
    };
    let starts = (0..=decades)
        .map(scaled)
        .map(|b: Vec<f64>| (model.loglik(&b), b));
    let start = starts.max_by(|a, b| a.0.total_cmp(&b.0));
    let start = start.map_or_else(Vec::new, |(_, b)| b);
    let cancel = session.cancel_token();
    let p = model.dim();
    let mut best = maximize_damped_spd(model, start, max_iter, cancel)?;
    // The likelihood is even in the standard deviations, so zero is stationary even where it is
    // a minimum: leave such a point along the direction in which the likelihood is convex.
    for _ in 0..p {
        let (values, vectors) = sym_eigen(&best.derivs.neg_h, p);
        let least = (0..p).min_by(|&a, &b| values[a].total_cmp(&values[b]));
        let Some(k) = least.filter(|&k| best.converged && values[k] < -1e-6) else {
            break;
        };
        let moved = |size: &f64| -> Vec<f64> {
            let step = (0..p).map(|i| size * vectors[i * p + k]);
            best.b.iter().zip(step).map(|(b, s)| b + s).collect()
        };
        let sizes = [1.0, 0.3, 0.1, 0.03, 0.01];
        let starts = sizes.iter().map(moved).map(|b| (model.loglik(&b), b));
        let Some((ll, b)) = starts.max_by(|a, b| a.0.total_cmp(&b.0)) else {
            break;
        };
        if ll <= best.derivs.ll {
            break;
        }
        best = maximize_damped_spd(model, b, max_iter, cancel)?;
    }
    let phi = &best.b;

    // Fixed effects: with the inverse of `R` below the cross products `M`, eliminating `M` leaves
    // the variance of the coefficients and the change from those of the weighted regression.
    let px = model.px;
    let jets = Jets::new(0);
    let eval = model
        .evaluate::<Wide>(jets, phi)
        .ok_or_else(|| err(430, "the covariance matrix is singular at the estimates"))?;
    let d = 2 * px + 1;
    let mut m = vec![Wide::ZERO; d * d];
    for i in 0..=px {
        m[i * d..=i * d + i].copy_from_slice(&eval.cross[i * (px + 1)..=i * (px + 1) + i]);
    }
    let r_inv = invert_upper(&wls.r, px);
    for i in 0..px {
        m[(px + 1 + i) * d..][..px].copy_from_slice(&r_inv[i * px..(i + 1) * px]);
    }
    jets.eliminate(&mut m, d, px, &mut [Wide::ZERO])
        .ok_or_else(|| err(459, "singular fixed-effects design"))?;
    let left = |i: usize, j: usize| m[(px + 1 + i.max(j)) * d + px + 1 + i.min(j)].0;
    let v_beta = (0..px * px).map(|k| -left(k / px, k % px)).collect();
    let coef = |i: usize| {
        let first = Wide::dot(&r_inv[i * px..(i + 1) * px], &wls.coef);
        (first - m[(px + 1 + i) * d + px]).0
    };
    let beta = (0..px).map(coef).collect();

    // Random-effects parameters.
    let mut theta = Vec::with_capacity(p);
    let mut jac = vec![0.0; p * p];
    let mut zero = Vec::with_capacity(p);
    let mut undefined = spec.nostderr;
    let last = model.levels.len() - 1;
    for (l, level) in model.levels.iter().enumerate() {
        for block in &level.blocks {
            let (first, k) = (theta.len(), block.n_params());
            let own = block.natural(&phi[first..first + k]);
            for r in 0..k {
                let row = (first + r) * p + first;
                jac[row..row + k].copy_from_slice(&own.jac[r * k..(r + 1) * k]);
            }
            // Black-box Stata 19.5: a zero variance above the innermost level, or a singular
            // matrix, leaves every random-effects standard error missing.
            undefined |= own.singular || (l < last && own.zero.contains(&true));
            theta.extend(own.theta);
            zero.extend(own.zero);
        }
    }
    let information = invert_sym(&best.derivs.neg_h, p);
    let v_theta = match information {
        Some(inv) if !undefined => {
            let half = matmul(&jac, &inv, p, p, p);
            let mut v = matmul(&half, &transpose(&jac, p, p), p, p, p);
            let bad = |k: usize| zero[k] || !(v[k * p + k] > 0.0 && v[k * p + k].is_finite());
            let bad: Vec<bool> = (0..p).map(bad).collect();
            for (k, cell) in v.iter_mut().enumerate() {
                if bad[k / p] || bad[k % p] {
                    *cell = 0.0;
                }
            }
            v
        }
        _ => vec![0.0; p * p],
    };
    Ok(Fit {
        beta: (beta, v_beta),
        theta: (theta, v_theta),
        ll: best.derivs.ll,
        converged: best.converged,
        iterations: best.iterations,
    })
}

// ---------------------------------------------------------------------------------------------
// Command
// ---------------------------------------------------------------------------------------------

pub(super) fn exec_meta_meregress(
    session: &mut StataSession,
    rest: &str,
) -> Result<(), SessionError> {
    // Black-box Stata 19.5: `if x > r(mean)` is no longer the mean of an earlier command.
    session.r_returns_mut().clear();
    let (main, opts_raw) = split_options(rest);
    if main.trim().is_empty() && !rest.contains("||") {
        let est = session.active_estimation().cloned();
        let est = est.filter(|e| e.cmd == CMD);
        let est = est.ok_or_else(|| err(301, "last estimates not found"))?;
        let opts = parse_options(&["", REPLAY_OPTS, SHOW_OPTS], opts_raw)?;
        // Black-box Stata 19.5: a second `level()` is an error of the table that is shown.
        let hidden: &[&str] = match session.output_enabled() {
            true => &[],
            false => &["Level()"],
        };
        check_repeated(&opts, &[hidden, &FREE_OPTS].concat())?;
        check_conflicts(&opts, true)?;
        let show = Show::parse(session, &check_arguments(opts)?, true)?;
        report(session, &est, &show);
        return Ok(());
    }
    let (spec, est, new_se) = with_ts_columns(session, true, |session| {
        let spec = parse_spec(session, rest)?;
        let (est, new_se) = estimate(session, &spec, rest)?;
        Ok((spec, est, new_se))
    })?;
    if let Some(se) = new_se {
        add_or_replace_num_var(
            session,
            "_meta_mereg_se",
            StataStorageType::Double,
            &se,
            "Sampling standard errors",
        )?;
    }
    let shown = session.output_enabled();
    session.set_output_enabled(false);
    let posted =
        est.clone()
            .publish_owned_with_display(session, spec.show.level, spec.show.display);
    session.set_output_enabled(shown);
    posted?;
    report(session, &est, &spec.show);
    Ok(())
}

type NewVariable = Option<Vec<Option<f64>>>;

#[allow(clippy::too_many_lines)]
fn estimate(
    session: &StataSession,
    spec: &Spec,
    rest: &str,
) -> Result<(EstimationResult, NewVariable), SessionError> {
    let ds = session.dataset();
    let (se_name, is_variance) = &spec.se_var;
    let parsed_x = parse_factor_varlist(&spec.indepvars)?;
    let mut numeric = vec![spec.depvar.clone(), se_name.clone()];
    numeric.extend(parsed_x.referenced_variables());
    for eq in &spec.equations {
        numeric.extend(parse_factor_varlist(&eq.rhs)?.referenced_variables());
    }
    let groups = spec.equations.iter().map(|eq| eq.level_var.clone());
    let sample = build_estimation_sample(
        session,
        &SampleRoleSpec {
            if_expr: spec.if_expr.clone(),
            in_range: spec.in_range.clone(),
            required_numeric_vars: numeric,
            required_any_type_vars: groups.filter(|g| g != "_all").collect(),
            weight: None,
        },
    )?;
    let se_col = ds.variable(se_name).map(|v| v.data());
    let se_all: Vec<Option<f64>> = (0..ds.n_obs())
        .map(|i| match se_col.and_then(|c| c.get_num(i)) {
            Some(StataNum::Finite(v)) => Some(v),
            _ => None,
        })
        .collect();
    let root = |v: f64| if *is_variance { v.sqrt() } else { v };
    // Black-box Stata 19.5: a standard error of zero or less counts even outside the sample, and
    // in the sample one that is zero in single precision.
    let rows = sample.kept_rows();
    let usable = |&i: &usize| se_all[i].is_some_and(|v| root(v) > f64::from(f32::EPSILON));
    if se_all.iter().flatten().any(|v| root(*v) <= 0.0) || !rows.iter().all(usable) {
        return Err(err(
            459,
            "sampling standard errors or variances must be positive",
        ));
    }
    let n = rows.len();
    let y = extract_numeric_cow(ds, &spec.depvar, rows)?.into_owned();
    let se: Vec<f64> = rows.iter().filter_map(|&i| se_all[i].map(root)).collect();
    // Fixed effects.
    let every: Vec<usize> = (0..n).collect();
    let design = |constant: bool| -> Result<_, SessionError> {
        let mut x = expand_design_matrix(ds, &sample, &parsed_x, &spec.depvar, constant)?;
        let (constants, slopes): (Vec<usize>, Vec<usize>) = x
            .spec
            .active_col_indices()
            .into_iter()
            .partition(|&c| constant && c + 1 == x.spec.n_cols());
        let screened = independent(slopes.iter().map(|&c| &x.full_columns[c]), constant);
        let mut kept = Vec::new();
        for (c, keep) in slopes.into_iter().zip(screened) {
            if keep {
                kept.push(c);
            } else {
                x.spec.mark_collinear_omitted(c);
            }
        }
        kept.extend(constants);
        if kept.is_empty() || n <= kept.len() {
            return Err(err(2001, "insufficient observations"));
        }
        let cols: Vec<Vec<f64>> = kept.iter().map(|&c| x.full_columns[c].clone()).collect();
        Ok((x, kept, cols))
    };
    let (x, kept_x, cols) = design(!spec.noconstant)?;
    // Black-box Stata 19.5: the moderators are looked up without the outcome.
    if parsed_x.referenced_variables().contains(&spec.depvar) {
        return Err(err(111, &format!("variable {} not found", spec.depvar)));
    }
    let px = kept_x.len();
    let wls = weighted_regression(&cols, &y, &se);
    // Black-box Stata 19.5: the homogeneity test has a constant even with `noconstant`. The `if`
    // and `in` of an empty equation select its rows, and those of the `ln|X'X|` in `e(ll)`.
    let (loose_if, loose_in) = &spec.loose;
    let counted = eval_row_mask(session, loose_if.as_deref(), loose_in.as_ref())?;
    let counted: Vec<usize> = (0..n).filter(|&i| counted[rows[i]]).collect();
    let part = |col: &Vec<f64>| -> Vec<f64> { counted.iter().map(|&i| col[i]).collect() };
    let full_rank = |cols: &[Vec<f64>], constant: bool| -> Vec<Vec<f64>> {
        let mut cols: Vec<_> = cols.iter().map(part).collect();
        let last = if constant { cols.pop() } else { None };
        let keep = independent(cols.iter(), constant);
        let kept = cols.into_iter().zip(keep).filter(|(_, keep)| *keep);
        kept.map(|(col, _)| col).chain(last).collect()
    };
    let tested = match spec.noconstant {
        true => full_rank(&design(true)?.2, true),
        false => full_rank(&cols, true),
    };
    if counted.len() <= tested.len() {
        return Err(err(2001, "insufficient observations"));
    }
    let q_m = weighted_regression(&tested, &part(&y), &part(&se)).q_m;
    let df_q = counted.len() - tested.len();
    // Black-box Stata 19.5: the outcome is screened ahead of the moderators.
    let slopes = &cols[..px - usize::from(!spec.noconstant)];
    let with_y = independent(iter::once(&y).chain(slopes), !spec.noconstant);
    if !spec.indepvars.is_empty() && with_y.contains(&false) {
        return Err(err(459, "depvar is collinear with the moderators"));
    }
    if y.iter().all(|v| *v == 0.0) {
        return Err(err(430, "convergence not achieved"));
    }

    // Random effects, in units of the typical sampling standard error.
    let mut levels: Vec<Level> = Vec::new();
    let mut z_cols: Vec<Vec<Vec<f64>>> = Vec::new();
    for eq in &spec.equations {
        let (cov, names, cols) = random_columns(session, &sample, eq)?;
        let square = |c: &Vec<f64>| c.iter().map(|x| x * x).sum::<f64>() / n as f64;
        let mut size: Vec<f64> = cols.iter().map(square).collect();
        if matches!(cov, Cov::Identity | Cov::Exchangeable) {
            let mean = size.iter().sum::<f64>() / size.len() as f64;
            size.fill(mean);
        }
        let unit: Vec<f64> = size.iter().map(|s| (wls.typical / s).sqrt()).collect();
        let scaled: Vec<Vec<f64>> = cols
            .iter()
            .zip(&unit)
            .map(|(c, u)| c.iter().map(|x| x * u).collect())
            .collect();
        if levels.last().is_none_or(|l| l.var != eq.level_var) {
            z_cols.push(Vec::new());
            levels.push(Level {
                var: eq.level_var.clone(),
                blocks: Vec::new(),
            });
        }
        if let (Some(level), Some(z)) = (levels.last_mut(), z_cols.last_mut()) {
            let mut taken = level.blocks.iter().flat_map(|b| &b.names);
            if taken.any(|name| names.contains(name)) {
                return Err(err(198, "random effect repeated within a level"));
            }
            level.blocks.push(Block { cov, names, unit });
            z.extend(scaled);
        }
    }
    if levels.iter().flat_map(|l| &l.blocks).all(|b| b.q() == 0) {
        return Err(err(503, "no random effects specified"));
    }
    let level_vars: Vec<String> = levels.iter().map(|l| l.var.clone()).collect();
    let ids = group_ids(session, &level_vars, rows)?;
    let mut order = every;
    order.sort_by_key(|&i| ids.iter().map(|g| g[i]).collect::<Vec<_>>());
    let bounds: Vec<Vec<usize>> = ids
        .iter()
        .map(|g| {
            let starts = (0..n).filter(|&k| k == 0 || g[order[k]] != g[order[k - 1]]);
            starts.chain([n]).collect()
        })
        .collect();
    let mut data = Vec::new();
    for &i in &order {
        let z = z_cols.iter().rev().flatten();
        data.extend(z.map(|c| Wide::from(c[i] / se[i])));
        data.extend(wls.q.iter().map(|c| c[i]));
        data.push(wls.resid[i]);
    }
    let width = data.len() / n;
    let mut offset = 0;
    let mut reach = Vec::new();
    for (z, starts) in z_cols.iter().zip(&bounds).rev() {
        let size = |j: usize| {
            let square = |i: usize| data[i * width + offset + j].0.powi(2);
            let groups = starts.windows(2).map(|g| (g[0]..g[1]).map(square).sum());
            groups.fold(0.0, f64::max)
        };
        reach.insert(0, (0..z.len()).map(size).collect());
        offset += z.len();
    }
    let (nf, pf, ln_2pi) = (n as f64, px as f64, (2.0 * PI).ln());
    let mut constant = -0.5 * nf * ln_2pi - se.iter().map(|s| s.ln()).sum::<f64>();
    if spec.reml {
        // Black-box Stata 19.5: `e(ll)` includes `ln|X'X| / 2` in the digits of `%9.0g`.
        let wide = |col: Vec<f64>| col.into_iter().map(Wide::from).collect();
        let ranked = full_rank(&cols, !spec.noconstant);
        let logdet = orthonormalize(ranked.into_iter().map(wide).collect()).2;
        let shown = plot_number(logdet, "%9.0g");
        constant += 0.5 * pf * ln_2pi - wls.logdet + shown.parse().unwrap_or(logdet);
    }
    let model = Model {
        levels,
        data,
        n,
        px,
        bounds,
        reach,
        constant,
        reml: spec.reml,
    };
    // The second derivatives of every cross product of a group are held at once.
    let w = Jets::cells(model.dim());
    if (width * width) as f64 * w * model.levels.len() as f64 > MAX_CELLS {
        return Err(SessionError::not_implemented(format!(
            "{CMD} with {} random-effects parameters",
            model.dim()
        )));
    }
    let fit = fit(session, &model, &wls, spec)?;
    let est = assemble(spec, rest, &sample, &model, x, &kept_x, &fit, (q_m, df_q));
    let new_se = is_variance.then(|| se_all.iter().map(|v| v.map(f64::sqrt)).collect());
    Ok((est, new_se))
}

/// `e()` of the fitted model.
#[allow(clippy::too_many_arguments)]
fn assemble(
    spec: &Spec,
    rest: &str,
    sample: &SampleIndexMap,
    model: &Model,
    x: ExpandedDesignMatrix,
    kept_x: &[usize],
    fit: &Fit,
    (q_m, df_q): (f64, usize),
) -> EstimationResult {
    let kx = x.spec.n_cols();
    let mut design = x.spec;
    let (mut n_sd, mut n_corr) = (1, 0);
    for (l, level) in model.levels.iter().enumerate() {
        for (e, block) in level.blocks.iter().enumerate() {
            let (sds, corrs) = block.cov.n_params(block.q());
            (n_sd, n_corr) = (n_sd + sds, n_corr + corrs);
            let tag = format!("{}_{}", l + 1, e + 1);
            let mut names: Vec<String> = (1..=sds).map(|k| format!("lns{tag}_{k}")).collect();
            if block.cov == Cov::Exchangeable {
                names.push(format!("atr{tag}_1_1"));
            } else if corrs > 0 {
                let pairs = (1..=sds).flat_map(|i| (i + 1..=sds).map(move |j| (i, j)));
                names.extend(pairs.map(|(i, j)| format!("atr{tag}_{i}_{j}")));
            }
            let cols = names.iter().map(|eq| aux_column_spec(eq, "_cons"));
            design.columns.extend(cols);
        }
    }
    design.columns.push(aux_column_spec("lnsig_e", "_cons"));
    let k = design.n_cols();
    let p = fit.theta.0.len();
    let (mut b, mut v) = embed(&fit.beta.0, &fit.beta.1, kept_x, k);
    b[kx..kx + p].copy_from_slice(&fit.theta.0);
    for i in 0..p {
        for j in 0..p {
            v[(kx + i) * k + kx + j] = fit.theta.1[i * p + j];
        }
    }
    let is_constant = |c: &usize| {
        matches!(
            design.columns[*c].components.as_slice(),
            [FittedComponent::Constant]
        )
    };
    let slopes: Vec<usize> = kept_x.iter().copied().filter(|c| !is_constant(c)).collect();
    let (chi2, df_m) = wald_invsym(&b, &v, k, &slopes);
    let df_m = df_m as f64;

    let mut scalars = BTreeMap::new();
    for (key, value) in [
        ("N", model.n as f64),
        ("k", k as f64),
        ("k_f", kx as f64),
        ("k_r", (p + 1) as f64),
        ("k_rs", n_sd as f64),
        ("k_rc", n_corr as f64),
        ("ll", fit.ll),
        ("rank", (0..k).filter(|i| v[i * k + i] > 0.0).count() as f64),
        ("ic", fit.iterations as f64),
        ("df_m", df_m),
        ("chi2", chi2),
        ("p", chi2_tail(df_m, chi2)),
        ("Q_M", q_m),
        ("df_Q_M", df_q as f64),
        ("p_Q_M", chi2_tail(df_q as f64, q_m)),
        ("converged", f64::from(u8::from(fit.converged))),
        ("rc", if fit.converged { 0.0 } else { 430.0 }),
        ("nostderr", f64::from(u8::from(spec.nostderr))),
        ("se_failed", 0.0),
    ] {
        put(&mut scalars, key, value);
    }
    let method = if spec.reml { "REML" } else { "ML" };
    let kind = if spec.indepvars.is_empty() {
        "meta-analysis"
    } else {
        "meta-regression"
    };
    let title = format!("Multilevel {method} {kind}");
    let blocks: Vec<(&Level, &Block)> = model
        .levels
        .iter()
        .flat_map(|l| l.blocks.iter().map(move |b| (l, b)))
        .collect();
    let list = |text: &dyn Fn(&(&Level, &Block)) -> String| {
        let words: Vec<String> = blocks.iter().map(text).collect();
        words.join(" ").trim().to_string()
    };
    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", CMD),
            ("cmdline", &format!("{CMD} {}", rest.trim())),
            ("method", method),
            ("title", &title),
            ("chi2type", "Wald"),
            ("depvar", &spec.depvar),
            ("ivars", &list(&|(l, _)| l.var.clone())),
            ("redim", &list(&|(_, b)| b.q().to_string())),
            ("vartypes", &list(&|(_, b)| b.cov.name().to_string())),
            ("revars", &list(&|(_, b)| b.names.join(" "))),
            ("technique", &spec.technique),
            ("ml_method", "d0"),
            ("opt", "moptimize"),
            ("optmetric", spec.optmetric),
            ("properties", "b V"),
            ("predict", "meta_cmd_meregress_p"),
            ("estat_cmd", "meta_estat"),
            (
                if spec.se_var.1 {
                    "esvarvariable"
                } else {
                    "essevariable"
                },
                &spec.se_var.0,
            ),
        ],
    );
    if !spec.indepvars.is_empty() {
        macros.insert("indepvars".to_string(), spec.typed.clone());
    }
    let sizes: Vec<Vec<f64>> = model
        .bounds
        .iter()
        .map(|b| b.windows(2).map(|g| (g[1] - g[0]) as f64).collect())
        .collect();
    let each = |f: &dyn Fn(&Vec<f64>) -> f64| row_matrix(&sizes.iter().map(f).collect::<Vec<_>>());
    let extra_matrices = BTreeMap::from([
        ("N_g".to_string(), each(&|g| g.len() as f64)),
        (
            "g_min".to_string(),
            each(&|g| g.iter().copied().fold(f64::INFINITY, f64::min)),
        ),
        (
            "g_avg".to_string(),
            each(&|g| model.n as f64 / g.len() as f64),
        ),
        (
            "g_max".to_string(),
            each(&|g| g.iter().copied().fold(0.0, f64::max)),
        ),
    ]);
    EstimationResult {
        cmd: CMD.to_string(),
        depvar: spec.depvar.clone(),
        title,
        stripes: design.columns.iter().map(|c| c.stripe.clone()).collect(),
        b,
        v,
        scalars,
        macros,
        extra_matrices,
        esample: sample.kept_mask(),
        design,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    }
}

// ---------------------------------------------------------------------------------------------
// Results table
// ---------------------------------------------------------------------------------------------

/// One displayed random-effects parameter: `(equation, name)`, estimate, standard error and
/// confidence limits.
type Row = ((String, String), [f64; 4]);

/// Columns of the fixed portion.
fn n_fixed(est: &EstimationResult) -> usize {
    match est.scalars.get("k_f") {
        Some(StataScalar::Float(k)) => *k as usize,
        _ => est.b.len(),
    }
}

/// Black-box Stata 19.5: a term by itself or in a pair loses `c.` and the mark of a base level
/// (`0bn.k#c.x` is `0.k#x`).
fn plain_term(term: &str) -> String {
    let plain = |part: &str| {
        let Some((op, var)) = part.split_once('.') else {
            return part.to_string();
        };
        let op = op.strip_prefix('c').unwrap_or(op);
        let rest = op.trim_start_matches(|c: char| c.is_ascii_digit());
        let level = &op[..op.len() - rest.len()];
        let rest = match rest.strip_prefix("bn").or_else(|| rest.strip_prefix('b')) {
            Some(unmarked) if !level.is_empty() => unmarked,
            _ => rest,
        };
        match (level, rest) {
            ("", "") => var.to_string(),
            _ => format!("{level}{rest}.{var}"),
        }
    };
    term.split('#').map(plain).collect::<Vec<_>>().join("#")
}

/// Black-box Stata 19.5: the terms that share a parameter, and what follows the parenthesis. Three
/// or more are abbreviated to 8 characters; if that takes more than 20, only the first and last
/// are shown and the list is numbered.
fn term_list(session: &StataSession, terms: &[&str], numbered: &mut usize) -> (String, String) {
    if terms.len() < 3 {
        return (terms.join(" "), String::new());
    }
    let vars = session.dataset().variables();
    let vars: Vec<String> = vars.iter().map(|v| v.name.clone()).collect();
    let short = terms.iter().map(|t| abbrev_row_label(t, 8, true, &vars));
    let short: Vec<String> = short.collect();
    let list = short.join(" ");
    if list.chars().count() <= 20 {
        return (list, String::new());
    }
    *numbered += 1;
    let ends = format!("{}..{}", short[0], short[short.len() - 1]);
    (ends, format!("({numbered})"))
}

/// The random-effects parameters in the metric shown, from `e()`.
fn random_rows(session: &StataSession, est: &EstimationResult, z: f64, metric: Metric) -> Vec<Row> {
    let words = |key: &str| -> Vec<&str> {
        let text = est.macros.get(key).map_or("", String::as_str);
        text.split_whitespace().collect()
    };
    let k = est.b.len();
    let mut at = n_fixed(est);
    let mut names = words("revars").into_iter();
    let var = metric == Metric::Var;
    let mut rows = Vec::new();
    let mut numbered = 0;
    if metric == Metric::Estimation {
        return (at..k - 1)
            .map(|i| {
                let (value, se) = (est.b[i], est.v[i * k + i].sqrt());
                let se = if se > 0.0 { se } else { f64::NAN };
                let group = est.stripes[i].clone();
                (group, [value, se, value - z * se, value + z * se])
            })
            .collect();
    }
    for ((group, q), cov) in words("ivars")
        .iter()
        .zip(words("redim"))
        .zip(words("vartypes"))
    {
        let names: Vec<&str> = names.by_ref().take(q.parse().unwrap_or(1)).collect();
        let shared = matches!(cov, "Identity" | "Exchangeable") && !names.is_empty();
        let plain: Vec<String> = names.iter().map(|n| plain_term(n)).collect();
        let sds: Vec<(String, String)> = if shared {
            vec![term_list(session, &names, &mut numbered)]
        } else {
            plain.iter().map(|n| (n.clone(), String::new())).collect()
        };
        let first = at;
        let mut push = |label: &str, (inner, number): &(String, String), cells: [f64; 4]| {
            let name = format!("{label}({inner}){number}");
            rows.push((((*group).to_string(), name), cells));
        };
        for name in &sds {
            let se = est.v[at * k + at].sqrt();
            let se = if se > 0.0 { se } else { f64::NAN };
            let power = if var { 2.0 } else { 1.0 };
            let value = (power * est.b[at]).exp();
            let se = power * value * se;
            let half = z * se / value;
            push(
                if var { "var" } else { "sd" },
                name,
                [value, se, value * (-half).exp(), value * half.exp()],
            );
            at += 1;
        }
        let pair = |i: usize, j: usize| (format!("{},{}", plain[i], plain[j]), String::new());
        let pairs: Vec<(usize, usize, (String, String))> = match cov {
            "Exchangeable" if names.len() == 2 => vec![(0, 0, pair(0, 1))],
            "Exchangeable" => vec![(0, 0, sds[0].clone())],
            "Unstructured" => (0..names.len())
                .flat_map(|i| (i + 1..names.len()).map(move |j| (i, j)))
                .map(|(i, j)| (i, j, pair(i, j)))
                .collect(),
            _ => Vec::new(),
        };
        for (i, j, inner) in pairs {
            let (rho, atr) = (est.b[at].tanh(), est.b[at]);
            let known = est.v[at * k + at] > 0.0;
            let cells = if var {
                let sd = (est.b[first + i] + est.b[first + j]).exp();
                let value = rho * sd;
                // Gradient in the two log standard deviations and the correlation.
                let slope = [
                    (first + i, value),
                    (first + j, value),
                    (at, sd * (1.0 - rho * rho)),
                ];
                let part = |a: &(usize, f64), b: &(usize, f64)| a.1 * b.1 * est.v[a.0 * k + b.0];
                let total: f64 = slope
                    .iter()
                    .flat_map(|a| slope.iter().map(move |b| part(a, b)))
                    .sum();
                let se = if known { total.sqrt() } else { f64::NAN };
                [value, se, value - z * se, value + z * se]
            } else if known {
                let se = est.v[at * k + at].sqrt();
                let limit = |s: f64| (atr + s * z * se).tanh();
                [rho, (1.0 - rho * rho) * se, limit(-1.0), limit(1.0)]
            } else {
                [rho, f64::NAN, -1.0, 1.0]
            };
            push(if var { "cov" } else { "corr" }, &inner, cells);
            at += 1;
        }
    }
    rows
}

/// Post `r(table)` and print the results.
fn report(session: &mut StataSession, est: &EstimationResult, show: &Show) {
    let full = est.coefficient_table(show.level);
    let k = full.cols;
    let k_f = n_fixed(est);
    let crit = full.values[7 * k];
    let z = match crit {
        MatrixCell::Finite(z) => z,
        MatrixCell::Missing(_) => f64::NAN,
    };
    let blank = || MatrixCell::Missing(StataMissing::B);
    let cell = |v: f64| {
        if v.is_finite() {
            MatrixCell::Finite(v)
        } else {
            MatrixCell::Missing(StataMissing::Dot)
        }
    };
    let rows = random_rows(session, est, z, show.metric);
    // Columns of nine statistics.
    let column = |c: usize| (0..9).map(|s| full.values[s * k + c]).collect::<Vec<_>>();
    let mut stripes = est.stripes[..k_f].to_vec();
    let mut columns: Vec<Vec<MatrixCell>> = (0..k_f).map(column).collect();
    if show.metric == Metric::Estimation {
        for c in k_f..k {
            let mut col = column(c);
            if est.stripes[c].0.starts_with("ln") {
                (col[2], col[3]) = (blank(), blank());
                (col[4], col[5]) = (cell(f64::NAN), cell(f64::NAN));
            }
            stripes.push(est.stripes[c].clone());
            columns.push(col);
        }
    } else {
        for (stripe, [value, se, lower, upper]) in &rows {
            stripes.push(stripe.clone());
            columns.push(vec![
                cell(*value),
                cell(*se),
                blank(),
                blank(),
                cell(*lower),
                cell(*upper),
                cell(f64::NAN),
                crit,
                MatrixCell::Finite(0.0),
            ]);
        }
    }
    let cols = columns.len();
    let table = StataMatrix {
        rows: 9,
        cols,
        row_stripes: full.row_stripes,
        col_stripes: stripes,
        values: (0..9 * cols).map(|i| columns[i % cols][i / cols]).collect(),
        notes: Default::default(),
    };
    let shown = session.output_enabled();
    let r = session.r_returns_mut();
    r.clear();
    r.set_matrix("table", table);
    if !show.display.notable {
        r.set_scalar("level", StataScalar::from_f64(show.level));
        r.set_scalar("k_eform", StataScalar::from_f64(1.0));
    }
    if shown {
        for line in format_report(session, est, show, k_f, &rows) {
            session.write_output_line(&line);
        }
    }
}

fn format_report(
    session: &StataSession,
    est: &EstimationResult,
    show: &Show,
    k_f: usize,
    rows: &[Row],
) -> Vec<String> {
    let scalar = |key: &str| match est.scalars.get(key) {
        Some(StataScalar::Float(v)) => *v,
        _ => f64::NAN,
    };
    let mut fixed = est.clone();
    let k = est.b.len();
    fixed.b.truncate(k_f);
    fixed.stripes.truncate(k_f);
    fixed.v = (0..k_f * k_f)
        .map(|i| est.v[i / k_f * k + i % k_f])
        .collect();
    let mut out = Vec::new();
    if !show.display.noheader {
        out.extend(fixed.header_lines());
        if !show.nogroup {
            let vars = est.macros.get("ivars").map_or("", String::as_str);
            let mut vars: Vec<&str> = vars.split_whitespace().collect();
            vars.dedup();
            let cells = |key: &str| -> Vec<f64> {
                let values = est.extra_matrices.get(key).map(|m| &m.values);
                let finite = |c: &MatrixCell| match c {
                    MatrixCell::Finite(v) => *v,
                    MatrixCell::Missing(_) => f64::NAN,
                };
                values.map_or(Vec::new(), |v| v.iter().map(finite).collect())
            };
            let stats = ["N_g", "g_min", "g_avg", "g_max"].map(cells);
            for (g, var) in vars.iter().enumerate() {
                let [groups, min, avg, max] =
                    [0, 1, 2, 3].map(|s: usize| stats[s].get(g).copied().unwrap_or(f64::NAN));
                out.push(format!(
                    "Group variable: {var:<16} groups = {groups:<6} obs per group: \
                     min = {min}, avg = {avg:.1}, max = {max}"
                ));
            }
        }
        if scalar("df_m") > 0.0 {
            out.push(format!(
                "Wald chi2({}) = {:.2}   Prob > chi2 = {:.4}   Log likelihood = {:.6}",
                scalar("df_m"),
                scalar("chi2"),
                scalar("p"),
                scalar("ll")
            ));
        } else {
            out.push(format!("Log likelihood = {:.6}", scalar("ll")));
        }
    }
    if !show.display.notable {
        out.push(String::new());
        out.extend(fixed.table_lines(session, show.level));
    }
    if !show.noretable {
        out.push(format!(
            "{:>28} | {:>11} {:>11}   {:>23}",
            "Random-effects parameters",
            "Estimate",
            "Std. err.",
            format!("[{}% conf. interval]", show.level)
        ));
        let mut group = "";
        for ((level, name), cells) in rows {
            if group != level {
                out.push(format!("{level}:"));
                group = level;
            }
            let show = |v: f64| {
                if v.is_finite() {
                    format!("{v:.6}")
                } else {
                    ".".to_string()
                }
            };
            let [value, se, lower, upper] = cells.map(show);
            out.push(format!(
                "{name:>28} | {value:>11} {se:>11}   {lower:>11} {upper:>11}"
            ));
        }
    }
    if !show.nohomtest {
        out.push(format!(
            "Test of homogeneity: Q_M = chi2({}) = {:.2}   Prob > Q_M = {:.4}",
            scalar("df_Q_M"),
            scalar("Q_M"),
            scalar("p_Q_M")
        ));
    }
    out
}

// ---------------------------------------------------------------------------------------------
// `predict`
// ---------------------------------------------------------------------------------------------

/// `predict` after `meta meregress`: the linear prediction of the fixed portion (`xb`) or its
/// standard error (`stdp`). The statistics that need the predicted random effects fail closed.
pub(crate) fn predict_meta_meregress(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    const STATS: &str = "XB STDP FITted RESiduals RSTAndard REFfects RESES() RELEVel()";
    let (main, opts) = split_options(rest);
    let (head, mask) = predict_head_and_mask(session, main)?;
    if head.trim().is_empty() {
        return Err(err(102, "too few variables specified"));
    }
    let opts = parse_plot_opts(&[STATS], opts)?;
    let asked: Vec<&str> = opts.iter().map(|(k, _)| *k).collect();
    let label = match asked.as_slice() {
        [] | ["XB"] => "Linear prediction, fixed portion",
        ["STDP"] => "S.E. of the linear prediction, fixed portion",
        [_] | ["REFfects", ..] if !asked[0].ends_with("()") => {
            return Err(SessionError::not_implemented(format!(
                "predict, {} after {CMD}",
                asked[0].to_lowercase()
            )));
        }
        _ => return Err(err(198, "invalid combination of options")),
    };
    let targets = parse_predict_targets(session, &head, 1, session.default_numeric_type())?;
    let [(name, storage)] = targets.vars.as_slice() else {
        return Err(err(103, "too many variables specified"));
    };
    let stdp = asked == ["STDP"];
    let k = est.b.len();
    let mut values = vec![None; mask.len()];
    for (row, value) in values.iter_mut().enumerate().filter(|(row, _)| mask[*row]) {
        *value = if stdp {
            eval_equation_stdp(&est.design, &est.v, k, &est.depvar, session, row)?
        } else {
            eval_equation_xb(&est.design, &est.b, &est.depvar, session, row)?
        };
    }
    add_prediction_variable(session, name, *storage, &values, label)?;
    Ok(())
}
