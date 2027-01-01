//! `margins, expression()`: a function of predictions, coefficients and variables, with exact
//! derivatives (Stata takes numerical ones).

use super::{
    Cov, DesignPlan, MarginsPredictSpec, MovedLags, ObsTable, add_scaled, deriv_plans,
    parse_margins_options, posted, std_normal,
};
use crate::dataset::StataNum;
use crate::estimation::factor::{FittedColumnSpec, FittedComponent, FittedDesignSpec, LevelTag};
use crate::estimation::postest::{CoefLookupOpts, find_coef_in_stripes, matching_close};
use crate::estimation::result::EstimationResult;
use crate::runtime::ado_loader::resolve_var_abbrev;
use crate::runtime::expr::{
    BinaryOp, Expr, UnaryOp, eval_expr, eval_numeric_bound, expr_mentions_ident, parse_expr,
};
use crate::session::{SessionError, StataSession};
use statrs::distribution::Continuous;
use std::collections::HashMap;

const PREDICTION: &str = "__margins_prediction_";

/// Marks a factor variable that the expression itself names. Black-box Stata 19.5: `g` follows the
/// marginlist and `dydx(g)`, but keeps its values in the data under `at()`, `atmeans` and
/// `asbalanced`; `2.g` keeps them only under `asbalanced`.
pub(super) const IN_EXPRESSION: char = '\u{1}';

/// A prediction at one observation: its value, its slope along the `dydx()` variable, and the
/// derivatives of both in `e(b)` (`slope_b` is empty where no slope is asked for).
pub(super) struct Jet {
    pub y: f64,
    pub y_b: Vec<f64>,
    pub slope: f64,
    pub slope_b: Vec<f64>,
}

impl Jet {
    /// A value with its derivatives in `e(b)`, without a slope.
    pub fn value((y, y_b): (f64, Vec<f64>)) -> Self {
        let (slope, slope_b) = (0.0, Vec::new());
        Self {
            y,
            y_b,
            slope,
            slope_b,
        }
    }
}

/// A number with its derivatives along two directions: `a`, `b`, and both. NaN is missing.
#[derive(Clone, Copy, Default)]
struct Dual {
    v: f64,
    a: f64,
    b: f64,
    ab: f64,
}

impl Dual {
    fn constant(v: f64) -> Self {
        let v = if v.is_finite() { v } else { f64::NAN };
        Self {
            v,
            ..Self::default()
        }
    }

    fn is_constant(&self) -> bool {
        [self.a, self.b, self.ab] == [0.0; 3]
    }

    /// `f(self)` from the value of `f` and its first two derivatives.
    fn map(self, v: f64, d1: f64, d2: f64) -> Self {
        // A direction along which nothing changes stays zero where `f` has an infinite slope.
        let times = |d: f64, x: f64| if x == 0.0 { 0.0 } else { d * x };
        Self {
            v: Self::constant(v).v,
            a: times(d1, self.a),
            b: times(d1, self.b),
            ab: times(d1, self.ab) + times(d2, self.a * self.b),
        }
    }

    fn plus(self, other: Self, sign: f64) -> Self {
        Self {
            v: Self::constant(self.v + sign * other.v).v,
            a: self.a + sign * other.a,
            b: self.b + sign * other.b,
            ab: self.ab + sign * other.ab,
        }
    }

    fn times(self, other: Self) -> Self {
        Self {
            v: Self::constant(self.v * other.v).v,
            a: self.a * other.v + self.v * other.a,
            b: self.b * other.v + self.v * other.b,
            ab: self.ab * other.v + self.a * other.b + self.b * other.a + self.v * other.ab,
        }
    }

    fn over(self, other: Self) -> Self {
        let v = self.v / other.v;
        let slope = |x: f64, y: f64| (x - v * y) / other.v;
        let (a, b) = (slope(self.a, other.a), slope(self.b, other.b));
        Self {
            v: Self::constant(v).v,
            a,
            b,
            ab: slope(self.ab, other.ab) - (a * other.b + b * other.a) / other.v,
        }
    }

    fn power(self, exponent: Self) -> Self {
        let (x, k) = (self.v, exponent.v);
        let v = rustata_mata::vmath::power(x, k);
        if exponent.is_constant() {
            let slope = |factor: f64, k: f64| {
                if factor == 0.0 {
                    0.0
                } else {
                    factor * x.powf(k)
                }
            };
            return self.map(v, slope(k, k - 1.0), slope(k * (k - 1.0), k - 2.0));
        }
        if v == 0.0 {
            return Self::constant(v);
        }
        let log = exponent.times(self.map(x.ln(), 1.0 / x, -1.0 / (x * x)));
        log.map(v, v, v)
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Leaf {
    /// An entry of [`MarginsExpression::predictions`].
    Prediction(usize),
    /// A column of `e(b)`.
    Coefficient(usize),
    /// A model covariate: an entry of [`MarginsExpression::columns`].
    Covariate(usize),
}

#[derive(Debug, Clone)]
enum Node {
    Number(f64),
    Leaf(usize),
    /// A part without predictions, coefficients and covariates, by observation.
    Data(usize),
    Unary(UnaryOp, Box<Node>),
    Binary(BinaryOp, Box<Node>, Box<Node>),
    Call(String, Vec<Node>),
}

#[derive(Debug, Clone)]
pub(super) struct MarginsExpression {
    pub predictions: Vec<MarginsPredictSpec>,
    tree: Node,
    leaves: Vec<Leaf>,
    /// The covariates of the expression as columns behind those of the model design, so that they
    /// follow `at()`, `atmeans`, the marginlist and `dydx()`.
    columns: Vec<FittedColumnSpec>,
    /// The factor variables among them, with their values in the first row of the dataset.
    factors: Vec<(String, f64)>,
    data: Vec<Expr>,
    values: Vec<Vec<f64>>,
}

/// The `predict()` option that an `expression()` argument stands for. Black-box Stata 19.5: that is
/// one that is nothing but `predict(arg)`, `xb()` or `xb(eq)`.
pub(super) fn only_prediction(text: &str) -> Option<Result<MarginsPredictSpec, SessionError>> {
    let text = text.trim();
    let argument = |name: &str| {
        let open = text.strip_prefix(name)?.trim_start();
        let close = matching_close(open.as_bytes(), 0, b'(', b')')?;
        (open.starts_with('(') && close + 1 == open.len()).then(|| open[1..close].trim())
    };
    if text.is_empty() {
        return Some(prediction_spec(text));
    }
    if text.starts_with("predict") {
        return argument("predict").map(prediction_spec);
    }
    Some(match argument("xb")? {
        "" => prediction_spec("xb"),
        eq => prediction_spec(&format!("xb outcome({eq})")).map(|spec| MarginsPredictSpec {
            raw_arg: format!("xb eq({eq})"),
            ..spec
        }),
    })
}

/// The outcome that stands for the equation `eq` of the model: its first one is `#1`.
pub(super) fn equation<'a>(model: &EstimationResult, eq: &'a str) -> &'a str {
    let is_first = model.stripes.first().is_some_and(|(first, _)| first == eq);
    if is_first { "#1" } else { eq }
}

fn finite(v: StataNum) -> f64 {
    match v {
        StataNum::Finite(v) => v,
        StataNum::Missing(_) => f64::NAN,
    }
}

/// `predict(arg)` inside an expression. Without an outcome it is that of the first one.
pub(super) fn prediction_spec(arg: &str) -> Result<MarginsPredictSpec, SessionError> {
    let mut specs = parse_margins_options(&format!("predict({arg})"))?.predict_specs;
    let mut spec = specs.pop().unwrap_or_default();
    spec.is_whitespace_default |= arg.trim().is_empty();
    Ok(spec)
}

impl MarginsExpression {
    pub fn parse(
        session: &StataSession,
        model: &EstimationResult,
        covariates: &[String],
        text: &str,
    ) -> Result<Self, SessionError> {
        let mut this = Self {
            predictions: Vec::new(),
            tree: Node::Number(0.0),
            leaves: Vec::new(),
            columns: Vec::new(),
            factors: Vec::new(),
            data: Vec::new(),
            values: Vec::new(),
        };
        let tree = parse_expr(&this.take_predictions(text, model)?)?;
        let builder = Builder {
            session,
            model,
            covariates,
        };
        let node = builder.node(&mut this, &tree)?;
        this.tree = this.or_data(node, &tree);
        Ok(this)
    }

    /// Replace every `predict()` and `xb()` by a name.
    fn take_predictions(
        &mut self,
        text: &str,
        model: &EstimationResult,
    ) -> Result<String, SessionError> {
        let bytes = text.as_bytes();
        let is_name = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80;
        let mut seen: Vec<String> = Vec::new();
        let (mut out, mut done, mut i, mut quoted) = (String::new(), 0, 0, false);
        while i < bytes.len() {
            quoted ^= bytes[i] == b'"';
            if quoted || !is_name(bytes[i]) {
                i += 1;
                continue;
            }
            let start = i;
            i += bytes[i..].iter().take_while(|b| is_name(**b)).count();
            let word = &text[start..i];
            let open = text.len() - text[i..].trim_start().len();
            if !matches!(word, "predict" | "xb") || bytes.get(open) != Some(&b'(') {
                continue;
            }
            let close = matching_close(bytes, open, b'(', b')')
                .ok_or_else(|| SessionError::runtime(100, "unbalanced parentheses"))?;
            let arg = text[open + 1..close].trim();
            let arg = match word {
                "predict" => arg.to_string(),
                _ if arg.is_empty() => "xb".to_string(),
                _ => format!("xb outcome({})", equation(model, arg)),
            };
            // Black-box Stata 19.5: `predict()` then mostly means the one before it.
            if arg.is_empty() && seen.iter().any(|s| !s.is_empty()) {
                return Err(Builder::unsupported("predict() behind predict(options)"));
            }
            let known = seen.iter().position(|s| *s == arg);
            let k = known.unwrap_or(seen.len());
            if known.is_none() {
                self.predictions.push(prediction_spec(&arg)?);
                seen.push(arg);
            }
            out.push_str(&text[done..start]);
            out.push_str(&format!("{PREDICTION}{k}"));
            i = close + 1;
            done = i;
        }
        out.push_str(&text[done..]);
        Ok(out)
    }

    fn or_data(&mut self, node: Option<Node>, expr: &Expr) -> Node {
        node.unwrap_or_else(|| {
            if let Expr::Num(StataNum::Finite(v)) = expr {
                return Node::Number(*v);
            }
            self.data.push(expr.clone());
            Node::Data(self.data.len() - 1)
        })
    }

    /// The design with the covariates of the expression behind its columns.
    pub fn extend(&self, design: &FittedDesignSpec) -> FittedDesignSpec {
        let mut design = design.clone();
        design.columns.extend(self.columns.iter().cloned());
        design
    }

    /// Evaluate the parts that only depend on the data at the sample `rows`, and at last in the first
    /// row of the dataset, for `OneRow`.
    pub fn read_data(
        &mut self,
        session: &StataSession,
        rows: &[usize],
    ) -> Result<(), SessionError> {
        let rows: Vec<usize> = rows.iter().copied().chain([0]).collect();
        let read = |expr: &Expr| -> Result<Vec<f64>, SessionError> {
            if let Some(all) = eval_numeric_bound(expr, session) {
                return Ok(rows.iter().map(|&row| finite(all[row])).collect());
            }
            rows.iter()
                .map(|&row| Ok(finite(eval_expr(expr, session, Some(row))?.as_num()?)))
                .collect()
        };
        self.values = self.data.iter().map(read).collect::<Result<_, _>>()?;
        Ok(())
    }

    /// Hold the factor variables of the expression at the levels of the marginlist, and otherwise
    /// at the first row of the dataset if the margin is evaluated there.
    pub fn hold_factors(
        &self,
        fixed: &mut HashMap<String, Cov>,
        marginlist: &[(String, i64)],
        one_row: bool,
    ) {
        for (var, first) in &self.factors {
            let level = marginlist.iter().find(|(listed, _)| listed == var);
            let held = level.map(|(_, level)| *level as f64);
            if let Some(v) = held.or(one_row.then_some(*first)) {
                fixed.insert(format!("{IN_EXPRESSION}{var}"), Cov::Value(v));
            }
        }
    }

    /// Black-box Stata 19.5: with the data as observed, whatever `at()` sets, an expression that is
    /// missing at some but not all of the sample `rows` is an error.
    pub fn check_sample(
        &self,
        design: &FittedDesignSpec,
        observed: &ObsTable,
        rows: impl Iterator<Item = usize>,
        value: impl Fn(&DesignPlan, usize) -> Result<Jet, SessionError>,
    ) -> Result<(), SessionError> {
        let (mut plan, _) = deriv_plans(
            design,
            observed,
            &HashMap::new(),
            None,
            &MovedLags::default(),
        );
        let mut found = [false, false];
        for row in rows {
            plan.load(observed.row(row));
            found[usize::from(value(&plan, row)?.y.is_finite())] = true;
        }
        if found == [true, true] {
            return Err(SessionError::runtime(
                322,
                "expression() evaluates to missing at some observations",
            ));
        }
        Ok(())
    }

    /// The expression at sample observation `obs`, whose design (with [`Self::extend`]) is loaded
    /// in `plan`; `width` is the number of columns of the model design. In `one_row`, it reads its
    /// other variables in the first row of the dataset.
    pub fn jet(
        &self,
        session: &StataSession,
        b: &[f64],
        (plan, width): (&DesignPlan, usize),
        (obs, one_row): (usize, bool),
        prediction: impl Fn(usize) -> Jet,
    ) -> Result<Jet, SessionError> {
        let predictions: Vec<Jet> = (0..self.predictions.len()).map(prediction).collect();
        let mut leaves: Vec<Dual> = Vec::with_capacity(self.leaves.len());
        for leaf in &self.leaves {
            let (v, a) = match *leaf {
                Leaf::Prediction(k) => (predictions[k].y, predictions[k].slope),
                Leaf::Coefficient(k) => (b[k], 0.0),
                Leaf::Covariate(k) => (plan.active[width + k], plan.deriv[width + k]),
            };
            let value = Dual::constant(v);
            leaves.push(Dual { a, ..value });
        }
        let first = self.values.first().map_or(0, |values| values.len() - 1);
        let obs = if one_row { first } else { obs };
        let value = self.eval(session, &self.tree, &leaves, obs)?;
        let mut out = Jet {
            y: value.v,
            y_b: vec![0.0; b.len()],
            slope: value.a,
            slope_b: vec![0.0; b.len()],
        };
        for (i, leaf) in self.leaves.iter().enumerate() {
            if matches!(leaf, Leaf::Covariate(_)) {
                continue;
            }
            leaves[i].b = 1.0;
            let d = self.eval(session, &self.tree, &leaves, obs)?;
            leaves[i].b = 0.0;
            match *leaf {
                Leaf::Prediction(k) => {
                    add_scaled(&mut out.y_b, &predictions[k].y_b, d.b);
                    add_scaled(&mut out.slope_b, &predictions[k].slope_b, d.b);
                    add_scaled(&mut out.slope_b, &predictions[k].y_b, d.ab);
                }
                Leaf::Coefficient(k) => {
                    out.y_b[k] += d.b;
                    out.slope_b[k] += d.ab;
                }
                Leaf::Covariate(_) => {}
            }
        }
        Ok(out)
    }

    fn eval(
        &self,
        session: &StataSession,
        node: &Node,
        leaves: &[Dual],
        obs: usize,
    ) -> Result<Dual, SessionError> {
        let eval = |node: &Node| self.eval(session, node, leaves, obs);
        // Missing is larger than every number, and true.
        let ordered = |d: Dual| if d.v.is_nan() { f64::INFINITY } else { d.v };
        let flag = |truth: bool| Dual::constant(f64::from(u8::from(truth)));
        Ok(match node {
            Node::Number(v) => Dual::constant(*v),
            Node::Leaf(i) => leaves[*i],
            Node::Data(i) => Dual::constant(self.values[*i][obs]),
            Node::Unary(UnaryOp::Not, x) => flag(eval(x)?.v == 0.0),
            Node::Unary(_, x) => Dual::default().plus(eval(x)?, -1.0),
            Node::Binary(op, left, right) => {
                let (l, r) = (eval(left)?, eval(right)?);
                let (x, y) = (ordered(l), ordered(r));
                match op {
                    BinaryOp::Or => flag(x != 0.0 || y != 0.0),
                    BinaryOp::And => flag(x != 0.0 && y != 0.0),
                    BinaryOp::Eq => flag(x == y),
                    BinaryOp::Ne => flag(x != y),
                    BinaryOp::Lt => flag(x < y),
                    BinaryOp::Le => flag(x <= y),
                    BinaryOp::Gt => flag(x > y),
                    BinaryOp::Ge => flag(x >= y),
                    BinaryOp::Add => l.plus(r, 1.0),
                    BinaryOp::Sub => l.plus(r, -1.0),
                    BinaryOp::Mul => l.times(r),
                    BinaryOp::Div => l.over(r),
                    BinaryOp::Pow => l.power(r),
                }
            }
            Node::Call(name, args) if name == "cond" => {
                let test = eval(&args[0])?;
                let chosen = match args.get(3) {
                    Some(missing) if test.v.is_nan() => missing,
                    _ => &args[if test.v == 0.0 { 2 } else { 1 }],
                };
                eval(chosen)?
            }
            Node::Call(name, args) => {
                let args = args.iter().map(eval).collect::<Result<Vec<_>, _>>()?;
                call(session, name, &args)?
            }
        })
    }
}

/// The value of a function, from the expression evaluator.
fn function_value(session: &StataSession, name: &str, args: &[f64]) -> Result<f64, SessionError> {
    let number = |v: &f64| Expr::Num(StataNum::from_f64(*v));
    let call = Expr::Call {
        name: name.to_string(),
        args: args.iter().map(number).collect(),
    };
    Ok(match eval_expr(&call, session, None)?.as_num()? {
        StataNum::Finite(v) => v,
        StataNum::Missing(_) => f64::NAN,
    })
}

fn call(session: &StataSession, name: &str, args: &[Dual]) -> Result<Dual, SessionError> {
    if matches!(name, "max" | "min") {
        let known = args.iter().copied().filter(|d| !d.v.is_nan());
        let better = |best: Dual, d: Dual| {
            let wins = if name == "max" {
                d.v > best.v
            } else {
                d.v < best.v
            };
            if wins { d } else { best }
        };
        return Ok(known.reduce(better).unwrap_or(Dual::constant(f64::NAN)));
    }
    let values: Vec<f64> = args.iter().map(|d| d.v).collect();
    let (x, first) = (values[0], args[0]);
    let v = match name {
        "exp" => x.exp(),
        "ln" | "log" if x > 0.0 => x.ln(),
        _ => function_value(session, name, &values)?,
    };
    let density = |z: f64| std_normal().pdf(z);
    let [d1, d2] = match (name, args.len()) {
        // Steps have no slope. Black-box Stata 19.5: nor has it, away from them.
        (
            "floor" | "ceil" | "int" | "trunc" | "round" | "sign" | "missing" | "mi" | "inrange"
            | "inlist",
            _,
        ) => return Ok(Dual::constant(v)),
        _ if args.iter().all(Dual::is_constant) => return Ok(Dual::constant(v)),
        ("exp", _) => [v, v],
        ("ln" | "log", _) => [1.0 / x, -1.0 / (x * x)],
        ("log10", _) => {
            let d1 = 1.0 / (x * std::f64::consts::LN_10);
            [d1, -d1 / x]
        }
        ("sqrt", _) => [0.5 / v, -0.25 / (v * x)],
        ("abs", _) => [if x == 0.0 { 0.0 } else { x.signum() }, 0.0],
        ("invlogit", _) => {
            let d1 = v * (1.0 - v);
            [d1, d1 * (1.0 - 2.0 * v)]
        }
        ("logit", _) => {
            let d1 = 1.0 / (x * (1.0 - x));
            [d1, (2.0 * x - 1.0) * d1 * d1]
        }
        ("normal" | "normprob", _) => [density(x), -x * density(x)],
        ("normalden" | "normd", 1) => [-x * v, (x * x - 1.0) * v],
        ("invnormal" | "invnorm", _) => {
            let d1 = 1.0 / density(v);
            [d1, v * d1 * d1]
        }
        _ => {
            return Err(SessionError::not_implemented(format!(
                "margins, expression() with an estimate or a covariate in {name}()"
            )));
        }
    };
    Ok(first.map(v, d1, d2))
}

/// What the names in an expression stand for.
struct Builder<'a> {
    session: &'a StataSession,
    model: &'a EstimationResult,
    covariates: &'a [String],
}

impl Builder<'_> {
    fn covariate(&self, name: &str) -> Option<String> {
        let is_covariate = |name: &String| self.covariates.contains(name);
        let (lag, name) = name
            .rsplit_once('.')
            .map_or(("", name), |(lag, name)| (lag, name));
        let name = resolve_var_abbrev(self.session, name).unwrap_or_else(|_| name.to_string());
        let name = match lag {
            "" => name,
            lag => format!("{lag}.{name}"),
        };
        Some(name).filter(is_covariate)
    }

    /// True for a covariate that the model has as a factor variable only.
    fn is_factor(&self, name: &str) -> bool {
        let mut components = (self.model.design.columns.iter()).flat_map(|c| &c.components);
        !components.any(|c| matches!(c, FittedComponent::Continuous { var, .. } if var == name))
    }

    /// True for a level of a factor of the model other than its base. Black-box Stata 19.5: `at()`
    /// and `atmeans` shift the indicators of the others only in some models.
    fn is_shifted_level(&self, factor: &str, wanted: i64) -> bool {
        let components = (self.model.design.columns.iter()).flat_map(|c| &c.components);
        let levels: Vec<(i64, LevelTag)> = components
            .filter_map(|c| match c {
                FittedComponent::FactorLevel { var, level, tag } if var == factor => {
                    Some((*level, *tag))
                }
                _ => None,
            })
            .collect();
        let is_base = |tag: LevelTag| matches!(tag, LevelTag::Base | LevelTag::BaseNone);
        let bases = levels.iter().filter(|(_, tag)| is_base(*tag));
        let base = bases.map(|(level, _)| *level).min();
        base.is_some_and(|base| base != wanted) && levels.iter().any(|(level, _)| *level == wanted)
    }

    fn unsupported(what: &str) -> SessionError {
        SessionError::not_implemented(format!("margins, expression() with {what}"))
    }

    /// `expr` as a function of the leaves of `out`; `None` when it only depends on the data.
    fn node(&self, out: &mut MarginsExpression, expr: &Expr) -> Result<Option<Node>, SessionError> {
        let leaf = match expr {
            Expr::Ident(name) => match name.strip_prefix(PREDICTION) {
                Some(k) => Some(Leaf::Prediction(k.parse().expect("a prediction number"))),
                None => match self.covariate(name) {
                    Some(var) if self.is_factor(&var) => {
                        let first = eval_expr(&Expr::Ident(var.clone()), self.session, Some(0))?;
                        let marked = format!("{IN_EXPRESSION}{var}");
                        out.factors.push((var, finite(first.as_num()?)));
                        Some(out.covariate(FittedComponent::Continuous {
                            var: marked,
                            omitted_tag: false,
                        }))
                    }
                    var => var.map(|var| {
                        out.covariate(FittedComponent::Continuous {
                            var,
                            omitted_tag: false,
                        })
                    }),
                },
            },
            Expr::TsVar { chain, var } => {
                match self.covariate(&format!("{}.{var}", chain.prefix())) {
                    Some(name) if !self.is_factor(&name) => {
                        Some(out.covariate(FittedComponent::Continuous {
                            var: name,
                            omitted_tag: false,
                        }))
                    }
                    None if self.covariate(var).is_none() => None,
                    _ => return Err(Self::unsupported("a lag of a covariate")),
                }
            }
            Expr::Subscript { name, .. }
                if name.starts_with(PREDICTION) || self.covariate(name).is_some() =>
            {
                return Err(Self::unsupported(
                    "a subscript of a prediction or covariate",
                ));
            }
            Expr::Coef(text) => Some(Leaf::Coefficient(self.coefficient(text)?)),
            Expr::Call { name, args } if name == "__stata_fv_expr" => {
                let Some(Expr::Str(raw)) = args.first() else {
                    return Ok(None);
                };
                let indicator = raw.split_once('.').and_then(|(level, var)| {
                    Some((level.parse::<i64>().ok()?, self.covariate(var)?))
                });
                match indicator {
                    Some((level, var)) if !self.is_shifted_level(&var, level) => {
                        return Err(Self::unsupported("a base level, or one not in the model"));
                    }
                    Some((level, var)) => Some(out.covariate(FittedComponent::FactorLevel {
                        var: format!("{IN_EXPRESSION}{var}"),
                        level,
                        tag: LevelTag::Normal,
                    })),
                    // `2.g#1.h` or `i2.L.g` would read the data, not the values of `at()`.
                    None if args.iter().any(|arg| match arg {
                        Expr::Ident(var) => self.covariate(var).is_some(),
                        Expr::TsVar { chain, var } => {
                            let lagged = format!("{}.{var}", chain.prefix());
                            self.covariate(var).or(self.covariate(&lagged)).is_some()
                        }
                        _ => false,
                    }) =>
                    {
                        return Err(Self::unsupported("a factor-variable term of covariates"));
                    }
                    None => None,
                }
            }
            _ => None,
        };
        if let Some(leaf) = leaf {
            let known = out.leaves.iter().position(|known| *known == leaf);
            let index = known.unwrap_or(out.leaves.len());
            if known.is_none() {
                out.leaves.push(leaf);
            }
            return Ok(Some(Node::Leaf(index)));
        }
        match expr {
            Expr::Unary { op, expr } => {
                let Some(node) = self.node(out, expr)? else {
                    return Ok(None);
                };
                if *op == UnaryOp::Plus {
                    return Err(SessionError::runtime(198, "invalid syntax"));
                }
                Ok(Some(Node::Unary(*op, Box::new(node))))
            }
            Expr::Binary { op, left, right } => {
                let (l, r) = (self.node(out, left)?, self.node(out, right)?);
                if l.is_none() && r.is_none() {
                    return Ok(None);
                }
                let (l, r) = (out.or_data(l, left), out.or_data(r, right));
                Ok(Some(Node::Binary(*op, Box::new(l), Box::new(r))))
            }
            // `A[1, x]` would keep the element of the observed `x`, and `el(A, 1, z)` that of the
            // first observation.
            Expr::Call { name, args }
                if matches!(name.as_str(), "__stata_matrix_element" | "el") =>
            {
                let variables = self.session.dataset().variables().iter();
                let of_data = Builder {
                    covariates: &variables.map(|v| v.name.clone()).collect::<Vec<_>>(),
                    ..*self
                };
                let names = if name == "el" { &of_data } else { self };
                for subscript in &args[1..] {
                    if names.node(out, subscript)?.is_some()
                        || name == "el" && expr_mentions_ident(subscript, "_n")
                    {
                        return Err(Self::unsupported("a variable in a matrix subscript"));
                    }
                }
                Ok(None)
            }
            // Their arguments are names and positions.
            Expr::Call { name, .. }
                if name.starts_with("__stata")
                    || matches!(name.as_str(), "e" | "r" | "s" | "c" | "return" | "scalar")
                    || matches!(name.as_str(), "rowsof" | "colsof" | "trace") =>
            {
                Ok(None)
            }
            Expr::Call { name, args } => {
                let nodes: Vec<_> = args
                    .iter()
                    .map(|arg| self.node(out, arg))
                    .collect::<Result<_, _>>()?;
                let is_density = matches!(name.as_str(), "normalden" | "normd") && nodes.len() > 1;
                if nodes.iter().all(Option::is_none) && !is_density {
                    return Ok(None);
                }
                let mut nodes: Vec<Node> = nodes
                    .into_iter()
                    .zip(args)
                    .map(|(node, arg)| out.or_data(node, arg))
                    .collect();
                if name == "sum" {
                    return Err(Self::unsupported("sum()"));
                }
                // An unknown function and a wrong number of arguments have their own errors.
                function_value(self.session, name, &vec![0.5; nodes.len()])?;
                // `normalden(x, m, s)`. Black-box Stata 19.5: `margins` reads `normalden(x, s)` as
                // `normalden(x) / s`; it is missing unless `s > 0`.
                if is_density {
                    let binary = |op, l, r| Node::Binary(op, Box::new(l), Box::new(r));
                    let sd = nodes.pop().expect("more than one argument");
                    let mut z = nodes.remove(0);
                    if let Some(mean) = nodes.pop() {
                        z = binary(BinaryOp::Sub, z, mean);
                        z = binary(BinaryOp::Div, z, sd.clone());
                    }
                    let density = Node::Call(name.clone(), vec![z]);
                    let is_scale = binary(BinaryOp::Gt, sd.clone(), Node::Number(0.0));
                    let density = binary(BinaryOp::Div, density, sd);
                    let args = vec![is_scale, density, Node::Number(f64::NAN)];
                    return Ok(Some(Node::Call("cond".to_string(), args)));
                }
                Ok(Some(Node::Call(name.clone(), nodes)))
            }
            _ => Ok(None),
        }
    }

    /// The `e(b)` column of `_b[x]`, `_b[eq:x]`, `[eq]_b[x]`, `[eq]x`.
    fn coefficient(&self, text: &str) -> Result<usize, SessionError> {
        let (eq, name) = match text.strip_prefix('[').and_then(|t| t.split_once(']')) {
            Some((eq, name)) => (Some(eq.trim()), name),
            None => (None, text),
        };
        if name.starts_with("_se[") {
            return Err(SessionError::runtime(198, "_se[] not allowed"));
        }
        let bracketed = name
            .strip_prefix("_b[")
            .or_else(|| name.strip_prefix("_coef["));
        let name = bracketed.map_or(name, |t| t.trim_end_matches(']')).trim();
        let (eq, name) = match (eq, name.split_once(':')) {
            (None, Some((eq, name))) => (Some(eq.trim()), name.trim()),
            _ => (eq, name),
        };
        let only = self.model.macros.get(posted::ONLY_EQUATION);
        let eq = eq.filter(|eq| only.is_none_or(|only| only != eq));
        let lookup = CoefLookupOpts {
            default_first_eq_only: true,
            allow_abbrev: true,
            strict_omit: true,
        };
        if let Some(k) = find_coef_in_stripes(&self.model.stripes, eq, name, lookup) {
            return Ok(k);
        }
        // The reference has its own error for a wrong name and for a wrong equation.
        eval_expr(&Expr::Coef(text.to_string()), self.session, None)?;
        Err(SessionError::runtime(111, format!("{text} not found")))
    }
}

impl MarginsExpression {
    fn covariate(&mut self, component: FittedComponent) -> Leaf {
        let column = FittedColumnSpec {
            stripe: (String::new(), String::new()),
            components: vec![component],
            is_base: false,
            is_empty: false,
            is_duplicate: false,
            is_omitted: false,
            drops_predicted_obs: false,
            perfect_pred_kept_value: 0.0,
        };
        let known = self.columns.iter().position(|known| *known == column);
        let index = known.unwrap_or(self.columns.len());
        if known.is_none() {
            self.columns.push(column);
        }
        Leaf::Covariate(index)
    }
}
