//! Predictions and log likelihoods of models with several indices: the linear predictions of two
//! equations and the parameters behind them. All derivatives are exact.

use super::expression::Jet;
use super::rows::Offsets;
use super::rows::equations::{Equation, Equations, Indices, NoLogarithm, OfRows, Predicted};
use super::{Response, SessionError, abbreviates, dot, std_normal};
use crate::estimation::count_rows::nb2_obs_derivs;
use crate::estimation::heavy_math::{
    BvnAtRho, bvn_cdf, bvn_cdf_derivs12, inv_mills, inv_mills_deriv,
    ln_norm_cdf_inv_mills_and_deriv,
};
use crate::estimation::zero_inflated::typed_number;
use statrs::distribution::{Continuous, ContinuousCDF};

/// The two linear predictions, and up to four parameters.
const INDICES: usize = 6;

/// A number with its derivatives in the indices, and with its slopes along `M` directions.
#[derive(Clone, Copy)]
pub(super) struct Indexed<const M: usize> {
    pub v: f64,
    pub d: [f64; INDICES],
    slope: [f64; M],
    /// The derivatives of each slope in the indices.
    pub bend: [[f64; INDICES]; M],
}

/// A log likelihood: with its slopes along each index, `bend` has all second derivatives.
pub(super) type LnLikelihood = Indexed<INDICES>;

impl<const M: usize> Indexed<M> {
    fn constant(v: f64) -> Self {
        Self {
            v,
            d: [0.0; INDICES],
            slope: [0.0; M],
            bend: [[0.0; INDICES]; M],
        }
    }

    /// `f(args)` from the value of `f`, its first and its second derivatives.
    fn compose<const N: usize>(
        args: [Self; N],
        v: f64,
        first: [f64; N],
        second: [[f64; N]; N],
    ) -> Self {
        let mut out = Self::constant(v);
        for ((a, by_a), by_both) in args.iter().zip(first).zip(second) {
            for i in 0..INDICES {
                out.d[i] += by_a * a.d[i];
            }
            for m in 0..M {
                out.slope[m] += by_a * a.slope[m];
                let along: f64 = args.iter().zip(by_both).map(|(b, h)| h * b.slope[m]).sum();
                for i in 0..INDICES {
                    out.bend[m][i] += by_a * a.bend[m][i] + along * a.d[i];
                }
            }
        }
        out
    }

    /// `f(self)` from the value of `f` and its first two derivatives.
    fn map(self, v: f64, d1: f64, d2: f64) -> Self {
        Self::compose([self], v, [d1], [[d2]])
    }

    fn exp(self) -> Self {
        let v = self.v.exp();
        self.map(v, v, v)
    }

    /// `factor * self + other`
    fn scaled_plus(self, factor: f64, other: Self) -> Self {
        let mut out = other;
        out.v += factor * self.v;
        for i in 0..INDICES {
            out.d[i] += factor * self.d[i];
        }
        for m in 0..M {
            out.slope[m] += factor * self.slope[m];
            for i in 0..INDICES {
                out.bend[m][i] += factor * self.bend[m][i];
            }
        }
        out
    }

    fn plus(self, other: Self) -> Self {
        self.scaled_plus(1.0, other)
    }

    /// `factor * self + term`
    fn affine(self, factor: f64, term: f64) -> Self {
        self.map(factor * self.v + term, factor, 0.0)
    }

    fn times(self, other: Self) -> Self {
        let first = [other.v, self.v];
        let second = [[0.0, 1.0], [1.0, 0.0]];
        Self::compose([self, other], self.v * other.v, first, second)
    }

    fn normal(self) -> Self {
        let density = std_normal().pdf(self.v);
        self.map(std_normal().cdf(self.v), density, -self.v * density)
    }

    /// The inverse Mills' ratio.
    fn mills(self) -> Self {
        let (m, slope) = (inv_mills(self.v), inv_mills_deriv(self.v));
        self.map(m, slope, -slope * (self.v + m) - m * (1.0 + slope))
    }

    /// The bivariate normal probability of `x` and `y` with the correlation `rho`, which can be
    /// `known`.
    fn bivariate(x: Self, y: Self, rho: Self, known: Option<&Correlation>) -> Self {
        let f = bvn_cdf_derivs12(x.v, y.v, rho.v);
        let second = [
            [f.daa, f.dab, f.dar],
            [f.dab, f.dbb, f.dbr],
            [f.dar, f.dbr, f.drr],
        ];
        let v = match known {
            Some(known) if known.rho.to_bits() == rho.v.to_bits() => known.normal.cdf(x.v, y.v),
            _ => bvn_cdf(x.v, y.v, rho.v),
        };
        Self::compose([x, y, rho], v, [f.da, f.db, f.dr], second)
    }
}

/// What a correlation needs, for many points with the same parameters.
struct Correlation {
    /// Its index, and the hyperbolic tangent of that.
    index: f64,
    tanh: f64,
    /// The one of the bivariate normal probability, where its sign can be another one.
    rho: f64,
    normal: BvnAtRho,
}

/// The linear predictions of both equations at the design row `c`, then the parameters.
fn indices(b: &[f64], (p_eq1, p_eq2): (usize, usize), c: &[f64], offsets: [f64; 2]) -> Vec<f64> {
    let (first, rest) = b.split_at(p_eq1);
    let (second, parameters) = rest.split_at(p_eq2);
    let mut index = vec![
        dot(&c[..p_eq1], first) + offsets[0],
        dot(&c[p_eq1..], second) + offsets[1],
    ];
    index.extend(parameters);
    index
}

/// The values of the indices, and the directions of the slopes in them.
pub(super) struct Point<const M: usize> {
    pub index: Vec<f64>,
    along: [[f64; INDICES]; M],
}

impl Point<INDICES> {
    /// With each index as a direction.
    pub fn of_likelihood(
        b: &[f64],
        p: (usize, usize),
        c: &[f64],
        offsets: [f64; 2],
    ) -> Point<INDICES> {
        let index = indices(b, p, c, offsets);
        let along = std::array::from_fn(|m| std::array::from_fn(|i| f64::from(u8::from(i == m))));
        Point { index, along }
    }

    /// A log likelihood from its derivative and its negative second derivative in the first index.
    pub fn of_score(&self, (score, information): (f64, f64)) -> LnLikelihood {
        self.at(0).map(0.0, score, -information)
    }
}

impl<const M: usize> Point<M> {
    fn at(&self, i: usize) -> Indexed<M> {
        let mut this = Indexed::constant(self.index[i]);
        this.d[i] = 1.0;
        this.slope = self.along.map(|direction| direction[i]);
        this
    }
}

/// A prediction of two equations, for sums over many rows.
pub(super) struct TwoEquations<'a> {
    response: Response,
    /// `e(b)`, and the numbers of coefficients of both equations.
    b: &'a [f64],
    p: (usize, usize),
    offsets: [Offsets<'a>; 2],
    known: Option<Correlation>,
}

impl<'a> TwoEquations<'a> {
    pub fn new(
        response: Response,
        b: &'a [f64],
        p: (usize, usize),
        offsets: [Offsets<'a>; 2],
    ) -> Self {
        let sign = match response {
            Response::BvnProb { s1, s2 } => Some(s1 * s2),
            Response::BvnCond { .. } => Some(1.0),
            _ => None,
        };
        let known = sign.zip(b.get(p.0 + p.1)).map(|(sign, &index)| {
            let tanh = index.tanh();
            let rho = if matches!(response, Response::BvnProb { .. }) {
                sign * tanh + 0.0
            } else {
                tanh
            };
            Correlation {
                index,
                tanh,
                rho,
                normal: BvnAtRho::new(rho),
            }
        });
        Self {
            response,
            b,
            p,
            offsets,
            known,
        }
    }

    /// The equation whose linear prediction it is.
    fn is_linear(&self) -> Option<usize> {
        match self.response {
            Response::Eq1Linear => Some(0),
            Response::Eq2Linear => Some(1),
            _ => None,
        }
    }

    /// `N` is 1 if there is a slope, along `directions`.
    fn evaluate_rows<const N: usize>(
        &self,
        n: usize,
        at: &Indices,
        directions: impl Fn(usize) -> [[f64; INDICES]; N],
        out: &mut Predicted,
    ) {
        let mut index = vec![0.0; 2];
        index.extend(&self.b[self.parameters()..]);
        let along = [[0.0; INDICES]; N];
        let mut point = Point { index, along };
        for i in 0..n {
            for e in 0..2 {
                point.index[e] = at.linear[e][i] + at.offsets[e][i];
            }
            point.along = directions(i);
            let f = self.response.at_known(&point, self.known.as_ref());
            out.y[0][i] = f.v;
            for (out, d) in out.first.iter_mut().zip(f.d) {
                out[i] = d;
            }
            if let ([slope], [bend]) = (&f.slope[..], &f.bend[..]) {
                out.slope[0][i] = *slope;
                for (out, d) in out.second.iter_mut().zip(bend) {
                    out[i] = *d;
                }
            }
        }
    }
}

impl Equations for TwoEquations<'_> {
    const WEIGHT_FIRST: bool = false;

    fn coefficients(&self) -> &[f64] {
        self.b
    }

    fn equations(&self) -> Vec<Equation> {
        let (first, both) = (self.p.0, self.parameters());
        [0..first, first..both]
            .map(|columns| Equation {
                start: columns.start,
                columns,
            })
            .into()
    }

    fn parameters(&self) -> usize {
        self.p.0 + self.p.1
    }

    fn n_predictions(&self) -> usize {
        1
    }

    fn offsets(&self, row: usize) -> [f64; 2] {
        self.offsets.map(|offsets| offsets.of(row))
    }

    fn no_logarithm(&self) -> NoLogarithm {
        match self.response {
            Response::Eq1Linear | Response::Eq2Linear | Response::ZeroInflated { .. } => {
                NoLogarithm::Notes
            }
            _ => NoLogarithm::IsOdd,
        }
    }

    fn uses(&self, equation: usize) -> bool {
        match self.response {
            Response::Eq1Linear | Response::Eq1Probit => equation == 0,
            Response::Eq2Linear | Response::Eq2Probit | Response::HeckmanMills => equation == 1,
            _ => true,
        }
    }

    fn is_same(&self, other: &Self) -> bool {
        let mut offsets = self.offsets.iter().zip(other.offsets);
        self.response == other.response
            && std::ptr::eq(self.b, other.b)
            && self.p == other.p
            && offsets.all(|(a, b)| a.is_same(b))
    }

    #[inline(always)]
    fn evaluate(&self, n: usize, at: &Indices, out: &mut Predicted, _: &mut Vec<OfRows>) {
        if let Some(e) = self.is_linear() {
            for i in 0..n {
                out.y[0][i] = at.linear[e][i] + at.offsets[e][i];
            }
            out.first[e].fill(1.0);
            if let Some(along) = at.along {
                out.slope[0] = along[e];
            }
        } else if let Some(along) = at.along {
            let direction = |i: usize| [[along[0][i], along[1][i], 0.0, 0.0, 0.0, 0.0]];
            self.evaluate_rows(n, at, direction, out);
        } else {
            self.evaluate_rows(n, at, |_| [], out);
        }
    }
}

/// Which index the coefficient `k` belongs to.
pub(super) fn index_of(k: usize, (p_eq1, p_eq2): (usize, usize)) -> usize {
    match k {
        _ if k < p_eq1 => 0,
        _ if k < p_eq1 + p_eq2 => 1,
        _ => k - p_eq1 - p_eq2 + 2,
    }
}

/// The probability of a sure zero after `zinb`.
fn inflation<const M: usize>(probit: bool, zeta: Indexed<M>) -> Indexed<M> {
    if probit {
        return zeta.normal();
    }
    let p = 1.0 / (1.0 + (-zeta.v).exp());
    let slope = p / (1.0 + zeta.v.exp());
    zeta.map(p, slope, slope * (1.0 - 2.0 * p))
}

/// The log of the negative binomial probability of `y`. The third index is `/lnalpha`.
pub(super) fn ln_negative_binomial<const M: usize>(y: f64, point: &Point<M>) -> Indexed<M> {
    let (eta, ln_alpha) = (point.at(0), point.at(2));
    let (ll, by_eta, by_alpha, dd_eta, cross, dd_alpha) = nb2_obs_derivs(y, eta.v, ln_alpha.v);
    let second = [[dd_eta, cross], [cross, dd_alpha]];
    Indexed::compose([eta, ln_alpha], ll, [by_eta, by_alpha], second)
}

/// The probability of the counts from `lo` to `hi` after `zinb`.
fn zero_inflated<const M: usize>(lo: u64, hi: u64, probit: bool, point: &Point<M>) -> Indexed<M> {
    let sure = inflation(probit, point.at(1));
    let counts = (lo..=hi).map(|k| ln_negative_binomial(k as f64, point).exp());
    let share = counts.fold(Indexed::constant(0.0), Indexed::plus);
    let zero = if lo == 0 {
        sure
    } else {
        Indexed::constant(0.0)
    };
    sure.affine(-1.0, 1.0).times(share).plus(zero)
}

/// The log of [`inflation`]. That of the opposite event is the same at `-zeta`.
fn ln_inflation(probit: bool, zeta: LnLikelihood) -> LnLikelihood {
    if probit {
        let (v, d1, d2) = ln_norm_cdf_inv_mills_and_deriv(zeta.v);
        return zeta.map(v, d1, d2);
    }
    let v = zeta.v.min(0.0) - (-zeta.v.abs()).exp().ln_1p();
    let (p, q) = (1.0 / (1.0 + (-zeta.v).exp()), 1.0 / (1.0 + zeta.v.exp()));
    zeta.map(v, q, -p * q)
}

/// The log likelihood of the count `y` after `zinb`. In logs, because the probabilities underflow.
pub(super) fn zinb_ln_likelihood(y: f64, probit: bool, point: &Point<INDICES>) -> LnLikelihood {
    let zeta = point.at(1);
    let by_count =
        ln_inflation(probit, zeta.affine(-1.0, 0.0)).plus(ln_negative_binomial(y, point));
    if y > 0.0 {
        return by_count;
    }
    let sure = ln_inflation(probit, zeta);
    // The log of the sum of both probabilities.
    let gap = sure.v - by_count.v;
    let v = sure.v.max(by_count.v) + (-gap.abs()).exp().ln_1p();
    let shares = [1.0 / (1.0 + (-gap).exp()), 1.0 / (1.0 + gap.exp())];
    let bend = shares[0] * shares[1];
    Indexed::compose([sure, by_count], v, shares, [[bend, -bend], [-bend, bend]])
}

/// The log likelihood of an observation after `etregress`. With `poutcomes`, the last two parameters
/// are those of the treated.
pub(super) fn etregress_ln_likelihood(
    y: f64,
    treated: bool,
    point: &Point<INDICES>,
) -> LnLikelihood {
    let at = if treated { point.index.len() - 2 } else { 2 };
    let [xb, zg, athrho, ln_sigma] = [0, 1, at, at + 1].map(|i| point.at(i));
    let u = xb.affine(-1.0, y).times(ln_sigma.affine(-1.0, 0.0).exp());
    let (sinh, cosh) = (athrho.v.sinh(), athrho.v.cosh());
    let by_treatment = zg.times(athrho.map(cosh, sinh, cosh));
    let sum = u.times(athrho.map(sinh, cosh, sinh)).plus(by_treatment);
    let sum = sum.affine(if treated { 1.0 } else { -1.0 }, 0.0);
    let (ln_cdf, m, slope) = ln_norm_cdf_inv_mills_and_deriv(sum.v);
    let density = u.times(u).affine(0.5, 0.0).plus(ln_sigma);
    density.scaled_plus(-1.0, sum.map(ln_cdf, m, slope))
}

/// The log of the probability of an observation that the second equation does not select, after
/// `heckman` and `heckprobit`. A selected one of `heckman` is as a treated one of `etregress`.
pub(super) fn ln_unselected(point: &Point<INDICES>) -> LnLikelihood {
    ln_inflation(true, point.at(1).affine(-1.0, 0.0))
}

/// The log likelihood of an observation after `biprobit`, or of a selected one after
/// `heckprobit`, from whether each outcome is positive.
pub(super) fn biprobit_ln_likelihood(positive: [bool; 2], point: &Point<INDICES>) -> LnLikelihood {
    let [s1, s2] = positive.map(|y| if y { 1.0 } else { -1.0 });
    let p = Response::BvnProb { s1, s2 }.at(point);
    // Divided by the probability at this point first: its powers can overflow.
    p.affine(1.0 / p.v, 0.0).map(p.v.ln(), 1.0, -1.0)
}

/// The log likelihood of an observation after `tobit`. The third index is the error variance,
/// which the weight divides.
pub(super) fn tobit_ln_likelihood(
    y: f64,
    (lower, upper): (f64, f64),
    weight: f64,
    point: &Point<INDICES>,
) -> LnLikelihood {
    let variance = point.at(2).affine(1.0 / weight, 0.0);
    let v = variance.v;
    let precision = variance.map(v.powf(-0.5), -0.5 * v.powf(-1.5), 0.75 * v.powf(-2.5));
    let u = point
        .at(0)
        .affine(-1.0, y.clamp(lower, upper))
        .times(precision);
    if y <= lower {
        return ln_inflation(true, u);
    }
    if y >= upper {
        return ln_inflation(true, u.affine(-1.0, 0.0));
    }
    let ln_sigma = variance.map(0.5 * v.ln(), 0.5 / v, -0.5 / (v * v));
    u.times(u).affine(0.5, 0.0).plus(ln_sigma).affine(-1.0, 0.0)
}

/// The log likelihood of a record from `t0` to `t` after `streg` with a Weibull or exponential
/// distribution. The third index is `/ln_p`, which the exponential distribution lacks.
pub(super) fn survival_ln_likelihood(
    (t0, t): (f64, f64),
    failed: bool,
    hazard_metric: bool,
    point: &Point<INDICES>,
) -> LnLikelihood {
    let is_weibull = point.index.len() > 2;
    let ln_p = if is_weibull {
        point.at(2)
    } else {
        Indexed::constant(0.0)
    };
    let (eta, p) = (point.at(0), ln_p.exp());
    let eta = if hazard_metric {
        eta
    } else {
        eta.times(p).affine(-1.0, 0.0)
    };
    let hazard_until = |time: f64| match time {
        0.0 => Indexed::constant(0.0),
        _ => p.affine(time.ln(), 0.0).plus(eta).exp(),
    };
    let hazard = hazard_until(t0).scaled_plus(-1.0, hazard_until(t));
    let at_failure = p.affine(t.ln(), 0.0).plus(eta).plus(ln_p);
    let failures = if failed { 1.0 } else { 0.0 };
    hazard.scaled_plus(-1.0, at_failure.affine(failures, 0.0))
}

/// Statistics of `predict` after `zinb`.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum ZinbStatistic {
    /// `n`, `ir`
    Count,
    /// `pr`
    SureZero,
    /// `pr(2)`
    Exactly(u64),
    /// `pr(1, 3)`
    Between(u64, u64),
    /// `pr(2, .)`
    AtLeast(u64),
    /// `equation(/lnalpha)`
    LnAlpha,
}

impl Response {
    /// Whether it is a parameter, which no regressor moves.
    pub(super) fn is_parameter(self) -> bool {
        let is_ln_alpha = |s| s == ZinbStatistic::LnAlpha;
        matches!(self, Self::ZeroInflated { statistic, .. } if is_ln_alpha(statistic))
    }

    fn at<const M: usize>(self, point: &Point<M>) -> Indexed<M> {
        self.at_known(point, None)
    }

    /// The same, where the correlation can be `known`.
    fn at_known<const M: usize>(self, point: &Point<M>, known: Option<&Correlation>) -> Indexed<M> {
        let (i, index) = (|i: usize| point.at(i), &point.index);
        let rho = |at: usize| {
            let known = known.filter(|known| known.index.to_bits() == index[at].to_bits());
            let r = known.map_or_else(|| index[at].tanh(), |known| known.tanh);
            let slope = (1.0 - r * r).max(0.0);
            i(at).map(r, slope, -2.0 * r * slope)
        };
        let lambda = |at: usize| rho(at).times(i(at + 1).exp());
        match self {
            Self::Eq1Linear => i(0),
            Self::Eq2Linear => i(1),
            Self::Eq1Probit => i(0).normal(),
            Self::Eq2Probit => i(1).normal(),
            Self::BvnProb { s1, s2 } => {
                let (x, y) = (i(0).affine(s1, 0.0), i(1).affine(s2, 0.0));
                Indexed::bivariate(x, y, rho(2).affine(s1 * s2, 0.0), known)
            }
            Self::BvnCond { cond_on_eq2 } => {
                // Divided by the probability at this point first: its powers can overflow.
                let given = i(usize::from(cond_on_eq2));
                let m = inv_mills(given.v);
                let both = Indexed::bivariate(i(0), i(1), rho(2), known);
                both.affine(1.0 / std_normal().cdf(given.v), 0.0)
                    .times(given.map(1.0, -m, m * (given.v + 2.0 * m)))
            }
            Self::HeckmanMills => i(1).mills(),
            Self::HeckmanYcond => i(1).mills().times(lambda(2)).plus(i(0)),
            Self::HeckmanYexpected => {
                let (z, density) = (index[1], std_normal().pdf(index[1]));
                let density = i(1).map(density, -z * density, (z * z - 1.0) * density);
                density.times(lambda(2)).plus(i(1).normal().times(i(0)))
            }
            Self::Treated { effect, is_treated } => {
                let sign = if is_treated { 1.0 } else { -1.0 };
                let mills = i(1).affine(sign, 0.0).mills().affine(sign, 0.0);
                let of_treated = lambda(index.len() - 2);
                let lambda = match (effect, is_treated) {
                    (true, _) => lambda(2).scaled_plus(-1.0, of_treated),
                    (false, true) => of_treated,
                    (false, false) => lambda(2),
                };
                mills.times(lambda).plus(i(0))
            }
            Self::ZeroInflated { statistic, probit } => {
                let sure = || inflation(probit, i(1));
                match statistic {
                    ZinbStatistic::Count => i(0).exp().times(sure().affine(-1.0, 1.0)),
                    ZinbStatistic::SureZero => sure(),
                    ZinbStatistic::Exactly(k) => zero_inflated(k, k, probit, point),
                    ZinbStatistic::Between(lo, hi) => zero_inflated(lo, hi, probit, point),
                    ZinbStatistic::AtLeast(0) => Indexed::constant(1.0),
                    ZinbStatistic::AtLeast(lo) => {
                        zero_inflated(0, lo - 1, probit, point).affine(-1.0, 1.0)
                    }
                    ZinbStatistic::LnAlpha => i(2),
                }
            }
            _ => unreachable!("a prediction of a single equation"),
        }
    }

    /// The prediction at the design row `c` of both equations, and its slope along `d` if there is one.
    pub(super) fn jet_in_indices(
        self,
        b: &[f64],
        p: (usize, usize),
        (c, d): (&[f64], Option<&[f64]>),
        offsets: [f64; 2],
    ) -> Jet {
        let index = indices(b, p, c, offsets);
        // The derivatives in `e(b)` from those in the indices.
        let spread = |by_index: &[f64; INDICES], k: usize| {
            let i = index_of(k, p);
            by_index[i] * if i < 2 { c[k] } else { 1.0 }
        };
        let all = 0..b.len();
        let Some(d) = d else {
            let f = self.at(&Point { index, along: [] });
            return Jet::value((f.v, all.map(|k| spread(&f.d, k)).collect()));
        };
        let mut along = [0.0; INDICES];
        along[0] = dot(&d[..p.0], &b[..p.0]);
        along[1] = dot(&d[p.0..], &b[p.0..p.0 + p.1]);
        let along = [along];
        let f = self.at(&Point { index, along });
        let moved = |k: usize| f.d[index_of(k, p)] * d.get(k).copied().unwrap_or(0.0);
        Jet {
            y: f.v,
            y_b: all.clone().map(|k| spread(&f.d, k)).collect(),
            slope: f.slope[0],
            slope_b: all.map(|k| spread(&f.bend[0], k) + moved(k)).collect(),
        }
    }

    /// `r(predict_label)` after `zinb`; `is_rate` for `predict(ir)`.
    pub(super) fn zinb_label(self, y: &str, is_rate: bool) -> String {
        match self {
            Self::ZeroInflated { statistic, .. } => match statistic {
                ZinbStatistic::Count if is_rate => "Predicted incidence rate".to_string(),
                ZinbStatistic::Count => "Predicted number of events".to_string(),
                ZinbStatistic::SureZero => format!("Pr({y}=0)"),
                ZinbStatistic::Exactly(k) => format!("Pr({y}={k})"),
                ZinbStatistic::Between(lo, hi) => format!("Pr({lo}<={y}<={hi})"),
                ZinbStatistic::AtLeast(lo) => format!("Pr({y}>={lo})"),
                ZinbStatistic::LnAlpha => "Linear prediction".to_string(),
            },
            _ => "Linear prediction".to_string(),
        }
    }
}

/// What `predict(text)` stands for after `zinb`, and whether the offset of the counts enters it.
/// That of the other equation always does.
pub(super) fn zinb_prediction(
    text: Option<&str>,
    y: &str,
    probit: bool,
) -> Result<(Response, bool), SessionError> {
    let text = text.unwrap_or("n");
    let refused = |rc| {
        let message = format!("predict({text}) not allowed by margins after zinb");
        Err(SessionError::runtime(rc, message))
    };
    let (name, arg) = match text.split_once('(') {
        Some((name, arg)) => (name, arg.strip_suffix(')')),
        None => (text, None),
    };
    let statistic = match (name, arg) {
        ("n" | "ir", None) => ZinbStatistic::Count,
        ("p" | "pr", None) => ZinbStatistic::SureZero,
        ("xb", None) => return Ok((Response::Eq1Linear, true)),
        ("stdp" | "scores", None) => return refused(498),
        ("pr", Some(limits)) => {
            let limits: Vec<&str> = limits.split(',').map(str::trim).collect();
            let count = |i: usize| {
                let number = limits.get(i).and_then(|limit| typed_number(limit));
                let number = number.filter(|k| *k >= 0.0 && k.fract() == 0.0 && *k < 1e4);
                number.map(|k| k as u64)
            };
            match (count(0), count(1), limits.as_slice()) {
                (Some(k), _, [_]) => ZinbStatistic::Exactly(k),
                (Some(lo), _, [_, "."]) => ZinbStatistic::AtLeast(lo),
                (Some(lo), Some(hi), [_, _]) if lo <= hi => ZinbStatistic::Between(lo, hi),
                _ => {
                    let message = format!("margins, predict({text}) after zinb");
                    return Err(SessionError::not_implemented(message));
                }
            }
        }
        // Black-box Stata 19.5: `equation()` names none, unlike `equation( )` and `e()`.
        (_, Some("")) if abbreviates(name, "equation", 2) => ZinbStatistic::Count,
        (_, Some(equation)) if abbreviates(name, "equation", 1) => match equation.trim() {
            "" | "#1" => return Ok((Response::Eq1Linear, true)),
            equation if equation == y => return Ok((Response::Eq1Linear, true)),
            "inflate" | "#2" => return Ok((Response::Eq2Linear, true)),
            "/lnalpha" | "#3" => ZinbStatistic::LnAlpha,
            _ => return refused(303),
        },
        _ => return refused(198),
    };
    let response = Response::ZeroInflated { statistic, probit };
    Ok((response, name != "ir"))
}
