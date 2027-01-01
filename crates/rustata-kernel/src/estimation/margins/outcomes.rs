//! The probabilities of the outcomes of an ordered or a multinomial model, and their derivatives.

use statrs::distribution::{Continuous, ContinuousCDF, Normal};

use super::mprobit_prob_grad_hess;
use super::rows::BLOCK;
use super::rows::equations::{Equation, Equations, Indices, NoLogarithm, OfRows, Predicted};

/// `ologit` and `oprobit`.
pub(super) struct Ordered<'a> {
    pub is_logit: bool,
    pub norm: Normal,
    /// `e(b)`: the slopes, then the cutpoints.
    pub b: &'a [f64],
    /// The number of slopes.
    pub k_reg: usize,
    /// The outcome of each prediction, and whether it is the linear prediction instead.
    pub predictions: &'a [(usize, bool)],
    /// The predictions with `nooffset`.
    pub nooffset: &'a [bool],
    pub offsets: &'a [f64],
}

/// The distribution of the error at a cutpoint: its probability, its density, and the slope of that.
#[derive(Clone, Copy)]
pub(super) struct Cut {
    pub cdf: f64,
    pub pdf: f64,
    pub dpdf: f64,
}

impl Ordered<'_> {
    pub fn cuts(&self) -> &[f64] {
        &self.b[self.k_reg..]
    }

    fn cdf(&self, z: f64) -> f64 {
        if z == f64::INFINITY {
            1.0
        } else if z == f64::NEG_INFINITY {
            0.0
        } else if self.is_logit {
            1.0 / (1.0 + (-z).exp())
        } else {
            self.norm.cdf(z)
        }
    }

    /// The density at `z`, where the probability is `cdf`, and the slope of the density.
    #[inline(always)]
    fn densities(&self, z: f64, cdf: f64) -> (f64, f64) {
        if !z.is_finite() {
            (0.0, 0.0)
        } else if self.is_logit {
            (cdf * (1.0 - cdf), cdf * (1.0 - cdf) * (1.0 - 2.0 * cdf))
        } else {
            let density = self.norm.pdf(z);
            (density, -z * density)
        }
    }

    /// The error at `z`.
    fn at(&self, z: f64) -> Cut {
        let cdf = self.cdf(z);
        let (pdf, dpdf) = self.densities(z, cdf);
        Cut { cdf, pdf, dpdf }
    }

    /// The numbers of [`Cut`] at the cutpoint `cut` for a block of rows.
    #[inline(always)]
    fn at_cut(&self, cut: f64, eta: &[f64], [cdf, pdf, dpdf]: &mut [OfRows; 3]) {
        for (cdf, eta) in cdf.iter_mut().zip(eta) {
            *cdf = self.cdf(cut - eta);
        }
        for (i, eta) in eta.iter().enumerate().take(BLOCK) {
            (pdf[i], dpdf[i]) = self.densities(cut - eta, cdf[i]);
        }
    }

    /// The error at both ends of outcome `oi`, where the linear prediction is `eta`.
    pub fn ends(&self, oi: usize, eta: f64) -> [Cut; 2] {
        let cuts = self.cuts();
        let upper = cuts.get(oi).copied().unwrap_or(f64::INFINITY);
        let lower = if oi > 0 {
            cuts[oi - 1]
        } else {
            f64::NEG_INFINITY
        };
        [self.at(upper - eta), self.at(lower - eta)]
    }
}

impl Equations for Ordered<'_> {
    const WEIGHT_FIRST: bool = true;

    fn coefficients(&self) -> &[f64] {
        self.b
    }

    fn equations(&self) -> Vec<Equation> {
        let columns = 0..self.k_reg;
        vec![Equation { columns, start: 0 }]
    }

    fn parameters(&self) -> usize {
        self.k_reg
    }

    fn n_predictions(&self) -> usize {
        self.predictions.len()
    }

    fn offsets(&self, row: usize) -> [f64; 2] {
        [self.offsets[row], 0.0]
    }

    fn no_logarithm(&self) -> NoLogarithm {
        NoLogarithm::LeavesOut
    }

    fn is_same(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }

    #[inline(always)]
    fn evaluate(&self, n: usize, at: &Indices, out: &mut Predicted, _: &mut Vec<OfRows>) {
        let n_predictions = self.predictions.len();
        let eta_x = at.along.map(|along| &along[0][..n]);
        let mut eta = [0.0; BLOCK];
        let mut ends = [[[0.0; BLOCK]; 3]; 2];
        let [lower, upper] = &mut ends;
        let (mut lower, mut upper) = (lower, upper);
        // Outcomes next to each other share a cutpoint.
        let mut last: Option<(usize, bool)> = None;
        for (a, &(oi, is_xb)) in self.predictions.iter().enumerate() {
            let is_without = self.nooffset.get(a) == Some(&true);
            for (i, eta) in eta[..n].iter_mut().enumerate() {
                *eta = at.linear[0][i] + if is_without { 0.0 } else { at.offsets[0][i] };
            }
            if is_xb {
                out.y[a] = eta;
                out.first[a] = [1.0; BLOCK];
                if let Some(eta_x) = eta_x {
                    out.slope[a][..n].copy_from_slice(eta_x);
                }
                continue;
            }
            let (cuts, eta) = (self.cuts(), &eta[..n]);
            if last == Some((oi, is_without)) {
                std::mem::swap(&mut lower, &mut upper);
            } else {
                let cut = if oi > 0 {
                    cuts[oi - 1]
                } else {
                    f64::NEG_INFINITY
                };
                self.at_cut(cut, eta, lower);
            }
            let cut = cuts.get(oi).copied().unwrap_or(f64::INFINITY);
            self.at_cut(cut, eta, upper);
            last = Some((oi + 1, is_without));
            let ([cdf1, pdf1, dpdf1], [cdf0, pdf0, dpdf0]) = (&*upper, &*lower);
            for i in 0..n {
                out.y[a][i] = cdf1[i] - cdf0[i];
                out.first[a][i] = pdf0[i] - pdf1[i];
            }
            // Behind the linear prediction, the cutpoints.
            let [of_upper, of_lower] = [(1 + oi) * n_predictions + a, oi * n_predictions + a];
            if oi < cuts.len() {
                out.first[of_upper] = *pdf1;
            }
            if oi > 0 {
                out.first[of_lower] = pdf0.map(|pdf| -pdf);
            }
            let Some(eta_x) = eta_x else { continue };
            for i in 0..n {
                out.slope[a][i] = out.first[a][i] * eta_x[i];
                out.second[a][i] = (dpdf1[i] - dpdf0[i]) * eta_x[i];
            }
            if oi < cuts.len() {
                for i in 0..n {
                    out.second[of_upper][i] = -dpdf1[i] * eta_x[i];
                }
            }
            if oi > 0 {
                for i in 0..n {
                    out.second[of_lower][i] = dpdf0[i] * eta_x[i];
                }
            }
        }
    }
}

/// `mlogit` and `mprobit`.
pub(super) struct Multinomial<'a> {
    pub b: &'a [f64],
    /// The number of coefficients of an equation.
    pub kx: usize,
    /// The equation in `e(b)` of each outcome, `None` for the base outcome, whose linear prediction
    /// is 0.
    pub equations: Vec<Option<usize>>,
    /// The outcome of each prediction, and whether it is the linear prediction instead.
    pub predictions: &'a [(usize, bool)],
    /// For `mprobit`: the scale of the errors, and the points and weights of the integral.
    pub normal: Option<(f64, Vec<f64>, Vec<f64>)>,
}

/// The probability of one outcome at one row.
pub(super) struct AtOutcome {
    pub y: f64,
    pub slope: f64,
    /// The derivatives of the probability and of its slope in the linear prediction of each outcome.
    pub first: Vec<f64>,
    pub second: Vec<f64>,
}

impl Multinomial<'_> {
    /// The probabilities after `mlogit`, from the linear predictions of all outcomes at `n` rows.
    #[inline(always)]
    fn softmax<const N: usize>(n: usize, etas: &[[f64; N]], probabilities: &mut [[f64; N]]) {
        let n = n.min(N);
        let (mut largest, mut denom) = ([0.0_f64; N], [0.0_f64; N]);
        for eta in etas {
            for i in 0..n {
                largest[i] = f64::max(largest[i], eta[i]);
            }
        }
        for (p, eta) in probabilities.iter_mut().zip(etas) {
            for i in 0..n {
                p[i] = (eta[i] - largest[i]).exp();
            }
            for i in 0..n {
                denom[i] += p[i];
            }
        }
        for p in probabilities {
            for i in 0..n {
                p[i] /= denom[i];
            }
        }
    }

    /// The derivatives of the probability `pa` after `mlogit` and of its slope in the linear
    /// prediction of the outcome with the probability `pj`, the same one if `own` is 1 and not 0.
    /// `slope_a` and `slope_j` are the slopes of the linear predictions without the average.
    #[inline(always)]
    fn logit_derivatives(own: f64, [pa, pj]: [f64; 2], [slope_a, slope_j]: [f64; 2]) -> (f64, f64) {
        let gap = own - pj;
        (pa * gap, pa * (gap * slope_a - pj * slope_j))
    }

    /// The probability of outcome `a` after `mprobit`.
    fn probit_outcome(
        (scale, points, weights): &(f64, Vec<f64>, Vec<f64>),
        a: usize,
        etas: &[f64],
        slopes: Option<&[f64]>,
    ) -> AtOutcome {
        let n_out = etas.len();
        let needs = slopes.is_some();
        let (y, first, hess) = mprobit_prob_grad_hess(etas, a, *scale, points, weights, needs);
        let (mut slope, mut second) = (0.0, Vec::new());
        if let Some(slopes) = slopes {
            for j in 0..n_out {
                slope += first[j] * slopes[j];
            }
            second.extend(hess.chunks_exact(n_out).map(|row| {
                let mut bend = 0.0;
                for (h, slope) in row.iter().zip(slopes) {
                    bend += h * slope;
                }
                bend
            }));
        }
        AtOutcome {
            y,
            slope,
            first,
            second,
        }
    }

    /// The probability of outcome `a`, from the linear predictions of all outcomes and their slopes.
    pub fn outcome(&self, a: usize, etas: &[f64], slopes: Option<&[f64]>) -> AtOutcome {
        if let Some(normal) = &self.normal {
            return Self::probit_outcome(normal, a, etas, slopes);
        }
        let mut probabilities = vec![[0.0]; etas.len()];
        Self::softmax(1, etas.as_chunks::<1>().0, &mut probabilities);
        let y = probabilities[a][0];
        let mut slopes = slopes.map_or_else(|| vec![0.0; etas.len()], <[f64]>::to_vec);
        let mean = Self::mean_slope(&probabilities, slopes.as_chunks::<1>().0)[0];
        slopes.iter_mut().for_each(|slope| *slope -= mean);
        let derivatives = (0..etas.len()).map(|j| {
            let own = if a == j { 1.0 } else { 0.0 };
            Self::logit_derivatives(own, [y, probabilities[j][0]], [slopes[a], slopes[j]])
        });
        let (first, second) = derivatives.unzip();
        AtOutcome {
            y,
            slope: y * slopes[a],
            first,
            second,
        }
    }

    /// The average slope of the linear predictions. That of the base outcome is 0 and adds nothing.
    #[inline(always)]
    fn mean_slope<const N: usize>(probabilities: &[[f64; N]], slopes: &[[f64; N]]) -> [f64; N] {
        let mut mean = [0.0; N];
        for (p, slope) in probabilities.iter().zip(slopes) {
            for i in 0..N {
                mean[i] += p[i] * slope[i];
            }
        }
        mean
    }
}

impl Equations for Multinomial<'_> {
    const WEIGHT_FIRST: bool = true;

    fn coefficients(&self) -> &[f64] {
        self.b
    }

    fn equations(&self) -> Vec<Equation> {
        let slots = self.equations.iter().flatten();
        slots
            .map(|slot| Equation {
                columns: 0..self.kx,
                start: slot * self.kx,
            })
            .collect()
    }

    fn parameters(&self) -> usize {
        self.b.len()
    }

    fn n_predictions(&self) -> usize {
        self.predictions.len()
    }

    fn offsets(&self, _: usize) -> [f64; 2] {
        [0.0; 2]
    }

    fn no_logarithm(&self) -> NoLogarithm {
        NoLogarithm::LeavesOut
    }

    fn is_same(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }

    #[inline(always)]
    fn evaluate(&self, n: usize, at: &Indices, out: &mut Predicted, scratch: &mut Vec<OfRows>) {
        let (n_predictions, n_out) = (self.predictions.len(), self.equations.len());
        scratch.clear();
        scratch.resize(3 * n_out, [0.0; BLOCK]);
        let (etas, rest) = scratch.split_at_mut(n_out);
        let (slopes, probabilities) = rest.split_at_mut(n_out);
        // The equations without that of the base outcome, as in `Self::equations`.
        let of_equations = |(j, slot): (usize, &Option<usize>)| slot.map(|_| j);
        let others = self.equations.iter().enumerate().filter_map(of_equations);
        let others = others.enumerate();
        for (e, j) in others.clone() {
            etas[j][..n].copy_from_slice(&at.linear[e][..n]);
            if let Some(along) = at.along {
                slopes[j][..n].copy_from_slice(&along[e][..n]);
            }
        }
        let of_linear = |out: &mut Predicted, a: usize, outcome: usize| {
            for (e, j) in others.clone() {
                let first = if j == outcome { 1.0 } else { 0.0 };
                out.first[e * n_predictions + a] = [first; BLOCK];
            }
        };
        if let Some(normal) = &self.normal {
            let [mut eta, mut slope] = [vec![0.0; n_out], vec![0.0; n_out]];
            for i in 0..n {
                for j in 0..n_out {
                    (eta[j], slope[j]) = (etas[j][i], slopes[j][i]);
                }
                let slope = at.along.map(|_| slope.as_slice());
                for (a, &(outcome, _)) in self.predictions.iter().enumerate().filter(|p| !p.1.1) {
                    let here = Self::probit_outcome(normal, outcome, &eta, slope);
                    out.y[a][i] = here.y;
                    for (e, j) in others.clone() {
                        out.first[e * n_predictions + a][i] = here.first[j];
                        if slope.is_some() {
                            out.second[e * n_predictions + a][i] = here.second[j];
                        }
                    }
                    if slope.is_some() {
                        out.slope[a][i] = here.slope;
                    }
                }
            }
        } else if self.predictions.iter().any(|(_, is_xb)| !is_xb) {
            Self::softmax(n, etas, probabilities);
        }
        for (a, &(outcome, _)) in self.predictions.iter().enumerate().filter(|p| p.1.1) {
            out.y[a] = etas[outcome];
            if at.along.is_some() {
                out.slope[a] = slopes[outcome];
            }
            of_linear(out, a, outcome);
        }
        if self.normal.is_some() {
            return;
        }
        if at.along.is_some() {
            // Without the average from here on.
            let mean = Self::mean_slope(probabilities, slopes);
            for slope in slopes.iter_mut() {
                for i in 0..BLOCK {
                    slope[i] -= mean[i];
                }
            }
        }
        for (a, &(outcome, _)) in self.predictions.iter().enumerate().filter(|p| !p.1.1) {
            let (pa, slope_a) = (&probabilities[outcome], &slopes[outcome]);
            out.y[a] = *pa;
            for (e, j) in others.clone() {
                let own = if outcome == j { 1.0 } else { 0.0 };
                let (pj, slope_j) = (&probabilities[j], &slopes[j]);
                let derivatives = |i: usize| {
                    Self::logit_derivatives(own, [pa[i], pj[i]], [slope_a[i], slope_j[i]])
                };
                let at_out = e * n_predictions + a;
                for (i, first) in out.first[at_out].iter_mut().enumerate() {
                    *first = derivatives(i).0;
                }
                if at.along.is_some() {
                    for (i, second) in out.second[at_out].iter_mut().enumerate() {
                        *second = derivatives(i).1;
                    }
                }
            }
            if at.along.is_some() {
                for i in 0..BLOCK {
                    out.slope[a][i] = pa[i] * slope_a[i];
                }
            }
        }
    }
}
