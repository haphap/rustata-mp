//! Two-level `me*` models with several random effects: the log likelihood with all first and second
//! derivatives, without a pass over the data for each parameter.
//!
//! At a node `v` the rows of a group have `eta = xb + z'Lv`. With the nodes held where they are, the
//! gradient of a group's log likelihood is the mean of the gradients at its nodes, weighted by their
//! shares of the likelihood. The negative Hessian is the mean of the negative Hessians there less the
//! covariance of the gradients (Louis 1982). Both are added up by the elements of `L`. Each of these is
//! a parameter or the exponential function of one, which is taken into account at the end.
//!
//! `covariance(exchangeable)` is left to the general code. Its correlation often ends at the limit
//! where `L` has no inverse. The derivatives there have no end, and how far a search comes depends on
//! its last digits.

use faer::traits::pulp::{Arch, Simd, WithSimd};
use rustata_mata::{vectors, vmath};

use super::*;
use crate::estimation::count_rows::Nb1Row;
use crate::estimation::row_lls::{BinaryRows, Link};

/// How often the nodes of a group are moved to the mean and covariance that they give themselves.
const PASSES: usize = 10;

/// Steps after which [`RandomSlopes::newton`] gives up.
const NEWTON_STEPS: usize = 30;

/// Twice the log likelihood that is still to gain where steps are no longer tried out.
const NEAR: f64 = 1e-2;

/// Rows times nodes whose derivatives are kept until they are added up.
const KEPT: usize = 4_096;

/// Log weight of the nodes that only fill up the last vector.
const NO_WEIGHT: f64 = f64::NEG_INFINITY;

pub(super) struct RandomSlopes<'a> {
    data: &'a MeGlmData,
    /// Random effects of a group.
    q: usize,
    /// The elements of `L` that depend on a parameter, by row and column.
    cells: Vec<(usize, usize)>,
    /// A multiple of 4.
    points: usize,
    /// The coordinates of the nodes in a standard grid, one effect after the other.
    grid: Vec<f64>,
    /// The log weight of each node over the normal density of its coordinates.
    ln_weights: Vec<f64>,
    /// The same ones for any number of threads, because a share adds up its groups by itself.
    shares: PanelShares,
    /// The last parameters, and the nodes there.
    last: Mutex<Option<(Vec<f64>, Arc<Placed>)>>,
}

/// The nodes of all groups, placed for some parameters.
struct Placed {
    ll: f64,
    /// For each group its [`Place`], number by number.
    places: Vec<f64>,
}

/// Where the nodes of a group are: at `mean + scale * coordinates`.
#[derive(Clone, Copy)]
struct Place<'a> {
    mean: &'a [f64],
    /// Lower triangular, row by row.
    scale: &'a [f64],
}

pub(super) struct Parameters<'a> {
    pub(super) beta: &'a [f64],
    pub(super) cuts: &'a [f64],
    pub(super) lnsig_e: f64,
    /// `L`, row by row.
    pub(super) factor: Vec<f64>,
}

/// How the log likelihood of a row depends on its linear predictor `eta`. `F` is the distribution
/// function of [`RandomSlopes::link`].
#[derive(Clone, Copy)]
enum Shape {
    /// `y * eta - exp(eta)`.
    Count(f64),
    /// `-z * z / 2` for `z = shift + slope * eta`.
    Square { shift: f64, slope: f64 },
    /// `ln(F(z))` for the same `z`.
    Tail { shift: f64, slope: f64 },
    /// `ln(F(high - eta) - F(low - eta))`, for the logistic one without a constant.
    Between { high: f64, low: f64 },
    /// A count with `dispersion(constant)`, which is at its lower limit if it is not `free`.
    Constant { row: Nb1Row, free: bool },
    /// Row `i` with `dispersion(mean)`: `y * eta - total * ln(1 + exp(aux + eta))`.
    Overdispersed {
        i: usize,
        aux: f64,
        y: f64,
        total: f64,
    },
}

/// One group after the other.
#[derive(Default)]
struct Work {
    shapes: Vec<Shape>,
    w: Vec<f64>,
    /// All of `w` are 1.
    unweighted: bool,
    /// The part of the log likelihood that does not change.
    constant: f64,
    /// For each row its linear predictor without random effects, and `z'L`.
    lines: Vec<f64>,
    /// The same by the coordinates of the nodes: the value at their mean, and `z'L scale`.
    aimed: Vec<f64>,
    etas: Vec<f64>,
    /// The effects at the nodes, one effect after the other.
    nodes: Vec<f64>,
    /// Log density of effects and outcomes at each node, and its share of the likelihood.
    terms: Vec<f64>,
    shares: Vec<f64>,
    /// The shares times 1, each effect, and each product of two effects.
    moments: Vec<f64>,
    /// Derivatives of some rows at all nodes, one kind after the other.
    kept: Vec<f64>,
    /// Gradient at all nodes by each effect, and by each parameter.
    by_effect: Vec<f64>,
    scores: Vec<f64>,
    sums: Vec<f64>,
}

/// Gradient and upper triangle of the negative Hessian by the elements of `L`.
struct Totals {
    grad: Vec<f64>,
    neg_h: Vec<f64>,
}

/// The last Newton steps near the maximum. They go too far or not far enough, because the nodes
/// move with the parameters and the Hessian does not know it: where few nodes stand for a group,
/// each step may leave more than half of the way. How the steps changed says how much (Anderson
/// 1965).
#[derive(Default)]
struct Past {
    /// Where the last step began, and the step.
    last: Option<(Vec<f64>, Vec<f64>)>,
    gain: f64,
    /// The changes of both, newest at the end.
    changes: Vec<(Vec<f64>, Vec<f64>)>,
}

/// Log density of the effects of a group, with derivatives.
struct Density {
    v: Vec<f64>,
    value: f64,
    grad: Vec<f64>,
    neg_h: Vec<f64>,
}

impl<'a> RandomSlopes<'a> {
    /// `None` for the models that this is not made for.
    pub(super) fn new(data: &'a MeGlmData) -> Option<Self> {
        let [level] = data.level_designs.as_slice() else {
            return None;
        };
        let q = level.q;
        let by_nodes = matches!(
            data.intmethod,
            MeIntMethod::Mvaghermite | MeIntMethod::Ghermite
        );
        let general = data.hierarchy.crossed || level.cov == ReCovType::Exchangeable;
        if q < 2 || !by_nodes || general {
            return None;
        }
        let mut cells: Vec<(usize, usize)> = (0..q).map(|r| (r, r)).collect();
        if level.cov == ReCovType::Unstructured {
            cells.extend((1..q).flat_map(|r| (0..r).map(move |c| (r, c))));
        }
        let nodes = data.n_quad.checked_pow(q as u32)?;
        let points = nodes.next_multiple_of(4);
        let mut grid = vec![0.0; q * points];
        let mut ln_weights = vec![NO_WEIGHT; points];
        for m in 0..nodes {
            (ln_weights[m], _) = (0..q).fold((0.0, m), |(weight, rest), c| {
                let z = data.gh_z[rest % data.n_quad];
                grid[c * points + m] = z;
                let own = data.gh_lnw[rest % data.n_quad] + 0.5 * z * z;
                (weight + own, rest / data.n_quad)
            });
        }
        let numbers = data.px + data.n_cuts() + cells.len() + 1;
        let sizes = data.hierarchy.top_clusters.iter().map(|cl| cl.obs.len());
        Some(Self {
            data,
            q,
            cells,
            points,
            grid,
            ln_weights,
            shares: PanelShares::fixed(data.shares.threads(), sizes, points, numbers * numbers),
            last: Mutex::default(),
        })
    }

    /// Newton steps, and where these do not end at a clear maximum the search that other models
    /// take, from the start. That one is also for nodes that stay where they are: few of them make
    /// a likelihood with several maxima, and another search would end at another one.
    pub(super) fn maximize(
        &self,
        b0: Vec<f64>,
        max_iter: usize,
        cancel: &crate::session::CancelToken,
    ) -> Result<MlFit, SessionError> {
        if self.data.intmethod == MeIntMethod::Mvaghermite
            && let Some(fit) = self.newton(&b0, max_iter, cancel)?
        {
            return Ok(fit);
        }
        let ll_and_grad = |b: &[f64]| {
            let d = self.derivs_at(b, false)?;
            d.grad
                .iter()
                .all(|g| g.is_finite())
                .then_some((d.ll, d.grad))
        };
        maximize_bfgs_then_newton(self, ll_and_grad, b0, max_iter, cancel)
    }

    /// `None` where the steps do not settle, or where a variance goes to 0 or a correlation to 1.
    fn newton(
        &self,
        b0: &[f64],
        max_iter: usize,
        cancel: &crate::session::CancelToken,
    ) -> Result<Option<MlFit>, SessionError> {
        let p = b0.len();
        let mut b = b0.to_vec();
        cancel.check()?;
        let Some(mut at) = self.derivs_at(&b, true) else {
            return Ok(None);
        };
        let mut past = Past::default();
        for iterations in 0..=max_iter.min(NEWTON_STEPS) {
            cancel.check()?;
            let newton = cholesky_lower(&at.neg_h, p).map(|l| cholesky_solve(&l, &at.grad, p));
            let concave = newton.is_some();
            let mut step = newton.unwrap_or_else(|| damped_ascent_step(&at, p, true, None));
            let gain = dot(&step, &at.grad);
            if !gain.is_finite() || self.at_boundary(&b) {
                return Ok(None);
            }
            if concave && gain < 1e-14 {
                // Where the likelihood is all but flat, even a long step gains next to nothing.
                let small = |(step, b): (&f64, &f64)| step.abs() <= 1e-4 * b.abs().max(1.0);
                if gain < -1e-14 || !step.iter().zip(&b).all(small) {
                    return Ok(None);
                }
                return Ok(Some(MlFit {
                    b,
                    derivs: at,
                    converged: true,
                    iterations,
                }));
            }
            if concave && gain < NEAR {
                let next = past.next(&b, &step, gain);
                // There is no more than `NEAR` to gain, so a larger loss is a step that went astray.
                if let Some(found) = self.derivs_at(&next, true)
                    && found.ll >= at.ll - NEAR
                {
                    (b, at) = (next, found);
                    continue;
                }
            }
            past = Past::default();
            let longest = step.iter().map(|s| s.abs()).fold(0.0, f64::max);
            if longest > 2.0 {
                step.iter_mut().for_each(|s| *s *= 2.0 / longest);
            }
            let Some((moved, next)) = self.improve(&b, &at, &step, cancel)? else {
                return Ok(None);
            };
            (b, at) = (moved, next);
        }
        Ok(None)
    }

    /// The first of `b + step`, `b + step / 2`, ... that is not worse than `b`, with nodes of its own
    /// or with those of `b`: the step was made for the log likelihood with these.
    fn improve(
        &self,
        b: &[f64],
        at: &MlDerivs,
        step: &[f64],
        cancel: &crate::session::CancelToken,
    ) -> Result<Option<(Vec<f64>, MlDerivs)>, SessionError> {
        let enough = at.ll - 1e-12 * at.ll.abs().max(1.0);
        let Some(old) = self.placed(b) else {
            return Ok(None);
        };
        let mut scale = 1.0;
        for _ in 0..12 {
            cancel.check()?;
            let trial: Vec<f64> = b.iter().zip(step).map(|(b, s)| b + scale * s).collect();
            if let Some(placed) = self.placed(&trial)
                && (placed.ll >= enough
                    || (self.ll_with(&trial, &old)).is_some_and(|ll| ll >= enough))
            {
                return Ok(self.derivs_at(&trial, true).map(|next| (trial, next)));
            }
            scale *= 0.5;
        }
        Ok(None)
    }

    /// Whether a diagonal element of `L` is about to be 0, where its parameter says nothing. With
    /// `metobit` that is relative to the standard deviation of the error.
    fn at_boundary(&self, b: &[f64]) -> bool {
        let first = self.data.px + self.data.n_cuts();
        let ln_unit = match self.data.family {
            MeFamily::Tobit => b[b.len() - 1],
            _ => 0.0,
        };
        (0..self.q).any(|r| b[first + self.ln_diagonal(r)] - ln_unit < -5.0)
    }

    /// The covariance parameter whose exponential function is element `(r, r)` of `L`.
    fn ln_diagonal(&self, r: usize) -> usize {
        match self.data.level_designs[0].cov {
            ReCovType::Identity => 0,
            _ => r,
        }
    }

    fn parameters<'b>(&self, b: &'b [f64]) -> Option<Parameters<'b>> {
        let (beta, cuts, factors, lnsig_e) = self.data.unpack_params(b)?;
        Some(Parameters {
            beta,
            cuts,
            lnsig_e,
            factor: factors.into_iter().next()?,
        })
    }

    fn link(&self) -> Link {
        match self.data.family {
            MeFamily::OProbit | MeFamily::Tobit => Link::Probit,
            _ => Link::Logit,
        }
    }

    /// The shape of row `i`, and a part of its log likelihood that does not depend on `eta`.
    fn shape(&self, i: usize, at: &Parameters) -> (Shape, f64) {
        let (data, cuts) = (self.data, at.cuts);
        match data.family {
            MeFamily::Poisson => (Shape::Count(data.y[i]), -data.ln_factorials[i]),
            MeFamily::NbConstant => {
                let aux = at.lnsig_e;
                let free = aux > data.least_ln_dispersion;
                let row = Nb1Row::new(data.y[i], aux.max(data.least_ln_dispersion));
                (Shape::Constant { row, free }, 0.0)
            }
            MeFamily::NbMean => {
                let (y, aux) = (data.y[i], at.lnsig_e.clamp(data.least_ln_dispersion, 35.0));
                let total = y + (-aux).exp();
                let at_0 = data.obs_full_derivs2(i, 0.0, cuts, at.lnsig_e, true).ll;
                let shape = Shape::Overdispersed { i, aux, y, total };
                (shape, at_0 + total * aux.exp().ln_1p())
            }
            MeFamily::Logit => {
                let slope = if data.y[i] > 0.5 { 1.0 } else { -1.0 };
                (Shape::Tail { shift: 0.0, slope }, 0.0)
            }
            MeFamily::OLogit | MeFamily::OProbit => match data.y_cat[i] {
                0 => {
                    let (shift, slope) = (cuts[0], -1.0);
                    (Shape::Tail { shift, slope }, 0.0)
                }
                k if k == cuts.len() => {
                    let (shift, slope) = (-cuts[k - 1], 1.0);
                    (Shape::Tail { shift, slope }, 0.0)
                }
                k => {
                    let (high, low) = (cuts[k], cuts[k - 1]);
                    // F(b) - F(a) = F(b) (1 - F(a)) (1 - exp(a - b)) for the logistic one.
                    let constant = match self.link() {
                        Link::Logit => (-(low - high).exp_m1()).ln(),
                        Link::Probit => 0.0,
                    };
                    (Shape::Between { high, low }, constant)
                }
            },
            MeFamily::Tobit => {
                let by_sd = (-at.lnsig_e).exp();
                match data.censor[i] {
                    TobitCensor::Uncensored => {
                        let (shift, slope) = (data.y[i] * by_sd, -by_sd);
                        (Shape::Square { shift, slope }, -LN_SQRT_2PI - at.lnsig_e)
                    }
                    TobitCensor::Left(limit) => {
                        let (shift, slope) = (limit * by_sd, -by_sd);
                        (Shape::Tail { shift, slope }, 0.0)
                    }
                    TobitCensor::Right(limit) => {
                        let (shift, slope) = (-limit * by_sd, by_sd);
                        (Shape::Tail { shift, slope }, 0.0)
                    }
                }
            }
        }
    }

    /// The nodes for `b`, and the log likelihood there.
    fn placed(&self, b: &[f64]) -> Option<Arc<Placed>> {
        if let Ok(last) = self.last.lock()
            && let Some((at, found)) = last.as_ref()
            && same_bits(at, b)
        {
            return Some(Arc::clone(found));
        }
        let at = self.parameters(b)?;
        let clusters = &self.data.hierarchy.top_clusters;
        let len = self.q * (self.q + 1);
        let mut all = Placed {
            ll: 0.0,
            places: Vec::with_capacity(clusters.len() * len),
        };
        self.shares.for_each_group(
            |share| {
                let mut work = Work::default();
                let mut ll = 0.0;
                let mut places: Vec<f64> = Vec::with_capacity(share.len() * len);
                for cl in &clusters[share] {
                    self.load(&cl.obs, &at, &mut work);
                    let (own, mean, scale) = self.place_nodes(&cl.obs, &at, false, &mut work)?;
                    ll += own;
                    places.extend(mean.iter().chain(&scale));
                }
                Some((ll, places))
            },
            |parts| {
                for (ll, places) in parts {
                    all.ll += ll;
                    all.places.extend(places);
                }
            },
        )?;
        if !all.ll.is_finite() {
            return None;
        }
        let all = Arc::new(all);
        if let Ok(mut last) = self.last.lock() {
            *last = Some((b.to_vec(), Arc::clone(&all)));
        }
        Some(all)
    }

    /// The groups of a share with their nodes.
    fn groups<'b>(
        &'b self,
        share: Range<usize>,
        placed: &'b Placed,
    ) -> impl Iterator<Item = (&'b [usize], Place<'b>)> {
        let len = self.q * (self.q + 1);
        let places = placed.places[share.start * len..].chunks_exact(len);
        let clusters = &self.data.hierarchy.top_clusters[share];
        clusters.iter().zip(places).map(|(cl, numbers)| {
            let (mean, scale) = numbers.split_at(self.q);
            (cl.obs.as_slice(), Place { mean, scale })
        })
    }

    /// The log likelihood at `b` with nodes that were placed for other parameters.
    fn ll_with(&self, b: &[f64], placed: &Placed) -> Option<f64> {
        let at = self.parameters(b)?;
        let mut ll = 0.0;
        self.shares.for_each_group(
            |share| {
                let mut work = Work::default();
                self.groups(share, placed)
                    .try_fold(0.0, |sum, (obs, place)| {
                        self.load(obs, &at, &mut work);
                        Some(sum + self.look(place, &mut work)?)
                    })
            },
            |parts| parts.iter().for_each(|own| ll += own),
        )?;
        Some(ll)
    }

    /// Log likelihood and derivatives at `b`, the negative Hessian only if `second`.
    fn derivs_at(&self, b: &[f64], second: bool) -> Option<MlDerivs> {
        let placed = self.placed(b)?;
        self.derivs_with(b, &placed, second)
    }

    /// The derivatives at `b` with the nodes, and the log likelihood, of `placed`.
    fn derivs_with(&self, b: &[f64], placed: &Placed, second: bool) -> Option<MlDerivs> {
        let at = self.parameters(b)?;
        let len = self.len();
        let zero = || Totals {
            grad: vec![0.0; len],
            neg_h: vec![0.0; if second { len * len } else { 0 }],
        };
        let mut all = zero();
        self.shares.for_each_group(
            |share| {
                let (mut work, mut own) = (Work::default(), zero());
                for (obs, place) in self.groups(share, placed) {
                    self.load(obs, &at, &mut work);
                    self.look(place, &mut work)?;
                    self.add_group(obs, &mut work, &mut own);
                }
                Some(own)
            },
            |parts| {
                for part in parts {
                    add_scaled(&mut all.grad, 1.0, &part.grad);
                    add_scaled(&mut all.neg_h, 1.0, &part.neg_h);
                }
            },
        )?;
        let (grad, neg_h) = self.by_parameters(b, &at.factor, &all);
        Some(MlDerivs {
            ll: placed.ll,
            grad,
            neg_h,
        })
    }

    /// Number of coefficients, cutpoints, `cells`, and the standard deviation of the error.
    fn len(&self) -> usize {
        let own = self.data.px + self.data.n_cuts() + self.cells.len();
        own + usize::from(self.data.has_lnsig_e())
    }

    /// The random effects' row of the design.
    fn z(&self, i: usize) -> &[f64] {
        &self.data.level_designs[0].z_mat[i * self.q..(i + 1) * self.q]
    }

    /// Fills all of `work` that does not depend on the nodes.
    fn load(&self, obs: &[usize], at: &Parameters, work: &mut Work) {
        let (data, q, px) = (self.data, self.q, self.data.px);
        work.w.clear();
        work.w.extend(obs.iter().map(|&i| data.w[i]));
        work.unweighted = work.w.iter().all(|w| *w == 1.0);
        work.shapes.clear();
        work.constant = 0.0;
        for (&i, w) in obs.iter().zip(&work.w) {
            let (shape, constant) = self.shape(i, at);
            work.shapes.push(shape);
            work.constant += w * constant;
        }
        work.lines.clear();
        for &i in obs {
            let row = data.x_mat[i * px..(i + 1) * px].iter().zip(at.beta);
            work.lines
                .push(row.fold(data.off[i], |sum, (x, b)| sum + x * b));
            push_times_lower(self.z(i), &at.factor, q, &mut work.lines);
        }
    }

    /// Log density of the effects `v` and the outcomes of the group in `work`. No row curves it less
    /// than `least_curvature`.
    fn density(
        &self,
        obs: &[usize],
        at: &Parameters,
        v: Vec<f64>,
        least_curvature: f64,
        work: &mut Work,
    ) -> Density {
        let q = self.q;
        let mut grad: Vec<f64> = v.iter().map(|v| -v).collect();
        let mut neg_h = vec![0.0; q * q];
        (0..q).for_each(|a| neg_h[a * q + a] = 1.0);
        let mut value = -0.5 * dot(&v, &v);
        let lines = work.lines.chunks_exact(1 + q);
        work.etas.clear();
        let eta = |line: &[f64]| line[0] + dot(&line[1..], &v);
        work.etas.extend(lines.clone().map(eta));
        let mut lines = lines.zip(obs);
        let others = (at.cuts, at.lnsig_e);
        self.data
            .each_eta(obs, &work.etas, others, true, |_, [ll, d, h]| {
                let Some((line, &i)) = lines.next() else {
                    return;
                };
                let w = self.data.w[i];
                value += if ll.is_finite() {
                    w * ll
                } else {
                    f64::NEG_INFINITY
                };
                let (d, h) = (w * d, w * self.data.curvature(i, h).max(least_curvature));
                for (a, za) in line[1..].iter().enumerate() {
                    grad[a] += d * za;
                    add_scaled(&mut neg_h[a * q..=a * q + a], h * za, &line[1..=1 + a]);
                }
            });
        for a in 0..q {
            for c in 0..a {
                neg_h[c * q + a] = neg_h[a * q + c];
            }
        }
        Density {
            v,
            value,
            grad,
            neg_h,
        }
    }

    /// The most likely effects of the group in `work`, and whether they are still far away.
    fn mode(&self, obs: &[usize], at: &Parameters, work: &mut Work) -> (Density, bool) {
        let exact = f64::NEG_INFINITY;
        let best = self.density(obs, at, vec![0.0; self.q], exact, work);
        let mut best = self.uphill(obs, at, best, exact, work);
        // Counts far above their mean curve the other way with `dispersion(constant)`. Where the
        // two kinds cancel, the exact step is far too long: go uphill without the negative ones.
        if self.data.family != MeFamily::NbConstant || !self.is_far(&best) {
            return (best, false);
        }
        for least_curvature in [0.0, exact] {
            best = self.density(obs, at, best.v, least_curvature, work);
            best = self.uphill(obs, at, best, least_curvature, work);
        }
        let is_far = self.is_far(&best);
        (best, is_far)
    }

    /// Whether one more step gains more than what drowns in the rounding of the sum.
    fn is_far(&self, at: &Density) -> bool {
        cholesky_lower(&at.neg_h, self.q).is_none_or(|l| {
            let step = cholesky_solve(&l, &at.grad, self.q);
            dot(&step, &at.grad) / 2.0 > 1e-9 * (1.0 + at.value.abs())
        })
    }

    /// Steps from `best` to larger densities.
    fn uphill(
        &self,
        obs: &[usize],
        at: &Parameters,
        mut best: Density,
        least_curvature: f64,
        work: &mut Work,
    ) -> Density {
        let q = self.q;
        for _ in 0..30 {
            if best.grad.iter().all(|g| g.abs() < 1e-13) {
                break;
            }
            let step = match cholesky_lower(&best.neg_h, q) {
                Some(l) => cholesky_solve(&l, &best.grad, q),
                None => (0..q)
                    .map(|a| best.grad[a] / best.neg_h[a * q + a].abs().max(1.0))
                    .collect(),
            };
            let mut scale = 1.0;
            let better = (0..15).find_map(|_| {
                let to = |(v, s): (&f64, &f64)| (v + scale * s).clamp(-30.0, 30.0);
                let v = best.v.iter().zip(&step).map(to).collect();
                scale *= 0.5;
                let next = self.density(obs, at, v, least_curvature, work);
                (next.value.is_finite() && next.value >= best.value - 1e-12).then_some(next)
            });
            let Some(next) = better else {
                break;
            };
            let moved = next.v.iter().zip(&best.v).map(|(n, o)| (n - o).abs());
            let settled = moved.fold(0.0, f64::max) < 1e-9;
            best = next;
            if settled {
                break;
            }
        }
        best
    }

    /// Places the nodes of the group in `work` around the most likely effects, and then where the
    /// nodes themselves say that the effects are. Returns the log likelihood, mean and scale. If the
    /// effects themselves are wanted, `None` where the most likely ones are not found.
    fn place_nodes(
        &self,
        obs: &[usize],
        at: &Parameters,
        for_effects: bool,
        work: &mut Work,
    ) -> Option<(f64, Vec<f64>, Vec<f64>)> {
        let q = self.q;
        if self.data.intmethod == MeIntMethod::Ghermite {
            let (mean, mut scale) = (vec![0.0; q], vec![0.0; q * q]);
            (0..q).for_each(|a| scale[a * q + a] = 1.0);
            let place = Place {
                mean: &mean,
                scale: &scale,
            };
            return Some((self.look(place, work)?, mean, scale));
        }
        let (mode, is_far) = self.mode(obs, at, work);
        if is_far && for_effects {
            return None;
        }
        let l = cholesky_lower(&mode.neg_h, q)?;
        let mut mean = mode.v;
        let mut scale = cholesky_shifted(&mut cholesky_inv(&l, q), q)?;
        for pass in 1.. {
            let place = Place {
                mean: &mean,
                scale: &scale,
            };
            let ll = self.look(place, work)?;
            let found = (pass < PASSES).then(|| self.mean_and_scale(work)).flatten();
            let next = found.filter(|(next, found)| {
                let pairs = mean.iter().chain(&scale).zip(next.iter().chain(found));
                pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) >= 1e-8
            });
            match next {
                Some(next) => (mean, scale) = next,
                None => return Some((ll, mean, scale)),
            }
        }
        None
    }

    /// Mean of the effects by the shares of the nodes, and the factor of their covariance.
    fn mean_and_scale(&self, work: &mut Work) -> Option<(Vec<f64>, Vec<f64>)> {
        let (mean, mut cov) = self.mean_and_covariance(work);
        Some((mean, cholesky_shifted(&mut cov, self.q)?))
    }

    fn mean_and_covariance(&self, work: &mut Work) -> (Vec<f64>, Vec<f64>) {
        let (q, points) = (self.q, self.points);
        work.fill_moments(q, points);
        let one = vec![1.0; points];
        let sums = work.moments.chunks_exact(points).skip(1);
        let mut sums = sums.map(|m| vectors::dot(m, &one));
        let mean: Vec<f64> = sums.by_ref().take(q).collect();
        let mut cov = vec![0.0; q * q];
        let cells = (0..q).flat_map(|a| (0..=a).map(move |c| (a, c)));
        for ((a, c), sum) in cells.zip(sums) {
            let value = sum - mean[a] * mean[c];
            (cov[a * q + c], cov[c * q + a]) = (value, value);
        }
        (mean, cov)
    }

    /// The mean of the effects of each group given its outcomes, and their standard deviations.
    /// `None` for a group whose nodes cannot be placed.
    pub(super) fn effects(&self, at: &Parameters) -> Vec<Option<Effects>> {
        let (q, clusters) = (self.q, &self.data.hierarchy.top_clusters);
        let mut all = Vec::with_capacity(clusters.len());
        let one = |cl: &TopCluster, work: &mut Work| {
            self.load(&cl.obs, at, work);
            self.place_nodes(&cl.obs, at, true, work)?;
            let (mean, cov) = self.mean_and_covariance(work);
            let rows = || at.factor.chunks_exact(q);
            let variance = |row: &[f64]| -> f64 {
                let by_row = cov.chunks_exact(q).map(|cov| dot(cov, row));
                by_row.zip(row).map(|(sum, l)| sum * l).sum()
            };
            Some((
                rows().map(|row| dot(row, &mean)).collect(),
                rows().map(|row| variance(row).max(0.0).sqrt()).collect(),
            ))
        };
        let done = self.shares.for_each_group(
            |share| {
                let mut work = Work::default();
                let own = clusters[share].iter().map(|cl| one(cl, &mut work));
                Some(own.collect::<Vec<Option<Effects>>>())
            },
            |parts| all.extend(parts.into_iter().flatten()),
        );
        done.map(|()| all).unwrap_or_default()
    }

    /// The log likelihood of the group in `work` with its nodes at `place`. Fills everything that
    /// depends on the place, up to the shares of the nodes.
    fn look(&self, place: Place, work: &mut Work) -> Option<f64> {
        let (q, points) = (self.q, self.points);
        work.aimed.clear();
        for line in work.lines.chunks_exact(1 + q) {
            work.aimed.push(line[0] + dot(&line[1..], place.mean));
            push_times_lower(&line[1..], place.scale, q, &mut work.aimed);
        }
        work.nodes.clear();
        work.terms.clone_from(&self.ln_weights);
        for (r, mean) in place.mean.iter().enumerate() {
            let start = work.nodes.len();
            work.nodes.resize(start + points, *mean);
            let own = &mut work.nodes[start..];
            for (s, z) in place.scale[r * q..=r * q + r]
                .iter()
                .zip(self.grid.chunks_exact(points))
            {
                add_scaled(own, *s, z);
            }
            for (term, v) in work.terms.iter_mut().zip(own) {
                *term -= 0.5 * *v * *v;
            }
        }
        BinaryRows::with(|rows| {
            Arch::new().dispatch(NodeLls {
                model: self,
                work: &mut *work,
                rows,
            });
        });
        for term in &mut work.terms {
            if term.is_nan() {
                *term = f64::NEG_INFINITY;
            }
        }
        let top = work.terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !top.is_finite() {
            return None;
        }
        work.shares.clear();
        work.shares.extend(work.terms.iter().map(|term| term - top));
        vmath::exp(&mut work.shares);
        let sum: f64 = work.shares.iter().sum();
        work.shares.iter_mut().for_each(|share| *share /= sum);
        let ln_det: f64 = (0..q).map(|a| place.scale[a * q + a].ln()).sum();
        let ll = ln_det + top + sum.ln() + work.constant;
        ll.is_finite().then_some(ll)
    }

    /// The parameters beside `eta` that row `i` depends on.
    fn others_of(&self, i: usize) -> [Option<usize>; 2] {
        let (px, nc) = (self.data.px, self.data.n_cuts());
        if self.data.has_lnsig_e() {
            return [Some(self.len() - 1), None];
        }
        if nc == 0 {
            return [None; 2];
        }
        let y = self.data.y_cat[i];
        [(y < nc).then_some(px + y), (y > 0).then(|| px + y - 1)]
    }

    /// Adds the gradient of the group in `work`, and its negative Hessian if `out` has room for it.
    /// The last [`Self::look`] was at this group.
    fn add_group(&self, obs: &[usize], work: &mut Work, out: &mut Totals) {
        let (q, points, len) = (self.q, self.points, self.len());
        let first_cell = self.data.px + self.data.n_cuts();
        work.fill_moments(q, points);
        for (buffer, rows) in [(&mut work.by_effect, q), (&mut work.scores, len)] {
            buffer.clear();
            buffer.resize(rows * points, 0.0);
        }
        // Each row has its derivatives by `eta`, then for each other parameter the first one, the
        // one with `eta` and the second one, and at last the one by both others.
        let kinds = match self.data.n_cuts() {
            0 if self.data.has_lnsig_e() => 5,
            0 => 2,
            _ => 9,
        };
        let some = (KEPT / points).max(1);
        for (part, obs) in obs.chunks(some).enumerate() {
            let rows = part * some..part * some + obs.len();
            work.kept.resize(kinds * obs.len() * points, 0.0);
            BinaryRows::with(|buffers| {
                Arch::new().dispatch(NodeDerivs {
                    model: self,
                    range: rows,
                    work: &mut *work,
                    rows: buffers,
                });
            });
            Arch::new().dispatch(AddRows {
                model: self,
                obs,
                others: (kinds - 1) / 3,
                work,
                neg_h: &mut out.neg_h,
            });
        }
        let cells = work.scores[first_cell * points..].chunks_exact_mut(points);
        for (score, &(r, c)) in cells.zip(&self.cells) {
            let by_effect = &work.by_effect[r * points..][..points];
            let v = &work.nodes[c * points..][..points];
            for ((score, d), v) in score.iter_mut().zip(by_effect).zip(v) {
                *score = d * v;
            }
        }
        for (score, grad) in work.scores.chunks_exact_mut(points).zip(&mut out.grad) {
            let mean = vectors::dot(score, &work.shares);
            *grad += mean;
            score.iter_mut().for_each(|s| *s -= mean);
        }
        if !out.neg_h.is_empty() {
            Arch::new().dispatch(TakeCovariance {
                scores: &work.scores,
                shares: &work.shares,
                neg_h: &mut out.neg_h,
                weighted: &mut work.sums,
            });
        }
    }

    /// Goes from the elements of `L` to the parameters `b`.
    fn by_parameters(&self, b: &[f64], factor: &[f64], all: &Totals) -> (Vec<f64>, Vec<f64>) {
        let (len, cells, p) = (self.len(), self.cells.len(), b.len());
        let first = self.data.px + self.data.n_cuts();
        let covariances = self.data.level_designs[0].cov.n_params(self.q);
        // The parameter that a number depends on, with both derivatives.
        let depends = |j: usize| -> (usize, f64, f64) {
            if j < first {
                return (j, 1.0, 0.0);
            }
            if j >= first + cells {
                return (j - cells + covariances, 1.0, 0.0);
            }
            let (r, c) = self.cells[j - first];
            if r != c {
                return (j, 1.0, 0.0);
            }
            let at = first + self.ln_diagonal(r);
            // Outside of this range the element does not move.
            let slope = if b[at].abs() < 300.0 {
                factor[r * self.q + r]
            } else {
                0.0
            };
            (at, slope, slope)
        };
        let depends: Vec<(usize, f64, f64)> = (0..len).map(depends).collect();
        let mut grad = vec![0.0; p];
        for (g, (a, d, _)) in all.grad.iter().zip(&depends) {
            grad[*a] += g * d;
        }
        if all.neg_h.is_empty() {
            return (grad, Vec::new());
        }
        let mut neg_h = vec![0.0; p * p];
        for (i, &(a, da, bend)) in depends.iter().enumerate() {
            for (j, &(c, dc, _)) in depends.iter().enumerate().skip(i) {
                let h = all.neg_h[i * len + j] * da * dc;
                neg_h[a * p + c] += h;
                if i != j {
                    neg_h[c * p + a] += h;
                }
            }
            neg_h[a * p + a] -= all.grad[i] * bend;
        }
        (grad, neg_h)
    }
}

impl MlProblem for RandomSlopes<'_> {
    fn dim(&self) -> usize {
        self.data.dim()
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        self.placed(b).map_or(f64::NEG_INFINITY, |placed| placed.ll)
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let p = b.len();
        self.derivs_at(b, true).unwrap_or_else(|| MlDerivs {
            ll: f64::NEG_INFINITY,
            grad: vec![0.0; p],
            neg_h: vec![0.0; p * p],
        })
    }
}

impl Past {
    /// Where to go from `b`, where the Newton step is `step`.
    fn next(&mut self, b: &[f64], step: &[f64], gain: f64) -> Vec<f64> {
        /// Changes that are kept.
        const KEPT: usize = 3;
        /// How many times as long as the Newton step the way can be.
        const LONGEST: f64 = 30.0;
        let less = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a - b).collect();
        if gain > self.gain {
            self.last = None;
            self.changes.clear();
        }
        if let Some((old_b, old_step)) = &self.last {
            self.changes.push((less(b, old_b), less(step, old_step)));
            if self.changes.len() > KEPT.min(b.len()) {
                self.changes.remove(0);
            }
        }
        self.last = Some((b.to_vec(), step.to_vec()));
        self.gain = gain;
        let mut next: Vec<f64> = b.iter().zip(step).map(|(b, s)| b + s).collect();
        // The step that is left after the best sum of earlier changes, from the newest one.
        let mut left = step.to_vec();
        let mut used: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
        for (moved, turned) in self.changes.iter().rev() {
            let size = dot(turned, turned);
            let (mut moved, mut turned) = (moved.clone(), turned.clone());
            for (other_moved, other) in &used {
                let share = dot(&turned, other) / dot(other, other);
                add_scaled(&mut turned, -share, other);
                add_scaled(&mut moved, -share, other_moved);
            }
            let own = dot(&turned, &turned);
            if own.is_nan() || own <= 1e-8 * size {
                break;
            }
            let share = dot(&left, &turned) / own;
            add_scaled(&mut left, -share, &turned);
            add_scaled(&mut next, -share, &turned);
            add_scaled(&mut next, -share, &moved);
            used.push((moved, turned));
        }
        let length = |v: &mut dyn Iterator<Item = f64>| v.fold(0.0, |m: f64, v| m.max(v.abs()));
        let way = length(&mut next.iter().zip(b).map(|(next, b)| next - b));
        if way <= LONGEST * length(&mut step.iter().copied()) {
            return next;
        }
        self.changes.clear();
        b.iter().zip(step).map(|(b, s)| b + s).collect()
    }
}

impl Work {
    /// Fills `moments` for the last place that was looked at.
    fn fill_moments(&mut self, q: usize, points: usize) {
        self.moments.clear();
        self.moments.extend_from_slice(&self.shares);
        let mut add = |from: usize, v: &[f64]| {
            let start = self.moments.len();
            self.moments
                .extend_from_within(from * points..(from + 1) * points);
            let own = self.moments[start..].iter_mut();
            own.zip(v).for_each(|(share, v)| *share *= v);
        };
        for v in self.nodes.chunks_exact(points) {
            add(0, v);
        }
        for a in 0..q {
            for v in self.nodes.chunks_exact(points).take(a + 1) {
                add(1 + a, v);
            }
        }
    }
}

/// The linear predictors of a row at the nodes `from..from + eta.len()`.
#[inline(always)]
fn fill_eta(eta: &mut [f64], line: &[f64], grid: &[f64], points: usize, from: usize) {
    eta.fill(line[0]);
    for (s, z) in line[1..].iter().zip(grid.chunks_exact(points)) {
        vectors::add_scaled(eta, *s, &z[from..from + eta.len()]);
    }
}

/// Adds the log likelihoods of the rows to the terms of the nodes.
struct NodeLls<'a> {
    model: &'a RandomSlopes<'a>,
    work: &'a mut Work,
    rows: &'a mut BinaryRows,
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for NodeLls<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let Self { model, work, rows } = self;
        let (points, grid, link) = (model.points, &model.grid, model.link());
        let mut etas = [0.0; ROWS];
        for (part, terms) in work.terms.chunks_mut(ROWS).enumerate() {
            let len = terms.len();
            let eta = &mut etas[..len];
            let mut logistic = Logistic::new(work.unweighted);
            let lines = work.aimed.chunks_exact(1 + model.q);
            for ((line, shape), &w) in lines.zip(&work.shapes).zip(&work.w) {
                fill_eta(eta, line, grid, points, part * ROWS);
                match (*shape, link) {
                    (Shape::Count(y), _) => {
                        let e = &mut rows.ll[..len];
                        for m in 0..len {
                            eta[m] = eta[m].clamp(-30.0, 30.0);
                            e[m] = eta[m];
                        }
                        vmath::exp(e);
                        for m in 0..len {
                            terms[m] += w * (y * eta[m] - e[m]);
                        }
                    }
                    (Shape::Square { shift, slope }, _) => {
                        for m in 0..len {
                            let z = shift + slope * eta[m];
                            terms[m] -= 0.5 * w * (z * z);
                        }
                    }
                    (Shape::Tail { shift, slope }, Link::Logit) => {
                        logistic.add(terms, eta, (shift, slope), w);
                    }
                    (Shape::Between { high, low }, Link::Logit) => {
                        logistic.add(terms, eta, (high, -1.0), w);
                        logistic.add(terms, eta, (-low, 1.0), w);
                    }
                    (Shape::Tail { shift, slope }, Link::Probit) => {
                        let z = &mut rows.z[..len];
                        for m in 0..len {
                            z[m] = shift + slope * eta[m];
                        }
                        rows.compute::<S, false>(simd, link, len);
                        let ll = &rows.ll[..len];
                        for m in 0..len {
                            terms[m] += w * ll[m];
                        }
                    }
                    (Shape::Between { high, low }, Link::Probit) => {
                        let mut left = [0.0; ROWS];
                        let left = &mut left[..len];
                        fill_side(&mut rows.z[..len], eta, high, low, true);
                        rows.compute::<S, false>(simd, link, len);
                        left.copy_from_slice(&rows.ll[..len]);
                        fill_side(&mut rows.z[..len], eta, high, low, false);
                        rows.compute::<S, false>(simd, link, len);
                        let ll = &rows.ll[..len];
                        for m in 0..len {
                            left[m] -= ll[m];
                        }
                        vmath::exp(left);
                        left.iter_mut().for_each(|share| *share = 1.0 - *share);
                        vmath::ln(left);
                        for m in 0..len {
                            terms[m] += w * (ll[m] + left[m]);
                        }
                    }
                    (Shape::Overdispersed { y, aux, total, .. }, _) => {
                        let e = &mut rows.ll[..len];
                        for m in 0..len {
                            e[m] = aux + eta[m];
                        }
                        vmath::exp(e);
                        vmath::ln_1p(e);
                        for m in 0..len {
                            terms[m] += w * (y * eta[m] - total * e[m]);
                        }
                    }
                    (Shape::Constant { row, .. }, _) => {
                        for m in 0..len {
                            let ll = row.ll(eta[m]);
                            terms[m] += if ll.is_finite() {
                                w * ll
                            } else {
                                f64::NEG_INFINITY
                            };
                        }
                    }
                }
            }
            logistic.finish(terms);
        }
    }
}

/// The two arguments of a normal probability between `low` and `high`, first the smaller one. Both
/// change sides where they are positive, because small probabilities are exact.
#[inline(always)]
fn fill_side(z: &mut [f64], eta: &[f64], high: f64, low: f64, smaller: bool) {
    let (here, there) = if smaller { (low, high) } else { (high, low) };
    for (z, eta) in z.iter_mut().zip(eta) {
        *z = if low - eta > 0.0 {
            eta - there
        } else {
            here - eta
        };
    }
}

/// Adds `ln(F(z)) = min(z, 0) - ln(1 + exp(-|z|))` for the logistic `F`, with one logarithm for many
/// rows if these have no weights.
struct Logistic {
    unweighted: bool,
    product: [f64; ROWS],
    factors: usize,
}

impl Logistic {
    fn new(unweighted: bool) -> Self {
        Self {
            unweighted,
            product: [1.0; ROWS],
            factors: 0,
        }
    }

    #[inline(always)]
    fn add(&mut self, terms: &mut [f64], eta: &[f64], (shift, slope): (f64, f64), w: f64) {
        let len = terms.len();
        let (mut e, eta) = ([0.0; ROWS], &eta[..len]);
        let (e, product) = (&mut e[..len], &mut self.product[..len]);
        for m in 0..len {
            e[m] = -(shift + slope * eta[m]).abs();
        }
        vmath::exp(e);
        if !self.unweighted {
            vmath::ln_1p(e);
            for m in 0..len {
                let z = shift + slope * eta[m];
                terms[m] += w * (if z < 0.0 { z } else { 0.0 } - e[m]);
            }
            return;
        }
        for m in 0..len {
            let z = shift + slope * eta[m];
            terms[m] += if z < 0.0 { z } else { 0.0 };
            product[m] *= 1.0 + e[m];
        }
        self.factors += 1;
        // Each factor is at most 2.
        if self.factors == 1_000 {
            self.finish(terms);
        }
    }

    #[inline(always)]
    fn finish(&mut self, terms: &mut [f64]) {
        if self.factors == 0 {
            return;
        }
        let product = &mut self.product[..terms.len()];
        vmath::ln(product);
        for (term, product) in terms.iter_mut().zip(product) {
            *term -= *product;
            *product = 1.0;
        }
        self.factors = 0;
    }
}

/// The first two derivatives of `ln(F(z))` at the first `n` of `rows.z`.
#[inline(always)]
fn fill_slopes<S: Simd>(simd: S, link: Link, rows: &mut BinaryRows, n: usize) {
    if let Link::Probit = link {
        return rows.compute::<S, true>(simd, link, n);
    }
    let (z, d1, d2) = (&rows.z[..n], &mut rows.d1[..n], &mut rows.d2[..n]);
    for m in 0..n {
        d1[m] = -z[m].abs();
    }
    vmath::exp(d1);
    for m in 0..n {
        // The likely side has the probability `large`, the other one `small`.
        let large = 1.0 / (1.0 + d1[m]);
        let small = d1[m] * large;
        d1[m] = if z[m] >= 0.0 { small } else { large };
        d2[m] = -small * large;
    }
}

/// Fills `work.kept` for some rows.
struct NodeDerivs<'a> {
    model: &'a RandomSlopes<'a>,
    range: Range<usize>,
    work: &'a mut Work,
    rows: &'a mut BinaryRows,
}

impl WithSimd for NodeDerivs<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let Self {
            model,
            range,
            work,
            rows,
        } = self;
        let (points, width, link) = (model.points, 1 + model.q, model.link());
        let has_error = model.data.has_lnsig_e();
        let size = range.len() * points;
        let mut etas = [0.0; ROWS];
        for (k, row) in range.enumerate() {
            let line = &work.aimed[row * width..(row + 1) * width];
            let (shape, w) = (work.shapes[row], work.w[row]);
            for from in (0..points).step_by(ROWS) {
                let len = ROWS.min(points - from);
                let eta = &mut etas[..len];
                fill_eta(eta, line, &model.grid, points, from);
                let mut kinds = work.kept.chunks_exact_mut(size);
                let mut kind = || {
                    let kind = kinds.next().unwrap_or_default();
                    kind.get_mut(k * points + from..).unwrap_or_default()
                };
                // By `eta`, and by the cutpoint above or the last parameter.
                let (d, h) = (&mut kind()[..len], &mut kind()[..len]);
                let above = [kind(), kind(), kind()];
                let below = [kind(), kind(), kind()];
                let both = kind();
                match (shape, link) {
                    (Shape::Count(y), _) => {
                        for m in 0..len {
                            d[m] = eta[m].clamp(-30.0, 30.0);
                        }
                        vmath::exp(d);
                        for m in 0..len {
                            let mu = d[m];
                            d[m] = w * (y - mu);
                            h[m] = if eta[m].abs() < 30.0 { -w * mu } else { 0.0 };
                        }
                    }
                    (Shape::Square { shift, slope }, _) => {
                        let [by_sd, with_sd, twice] = above.map(|kind| &mut kind[..len]);
                        for m in 0..len {
                            let z = shift + slope * eta[m];
                            d[m] = -w * slope * z;
                            h[m] = -w * slope * slope;
                            by_sd[m] = w * (z * z - 1.0);
                            with_sd[m] = 2.0 * w * slope * z;
                            twice[m] = -2.0 * w * (z * z);
                        }
                    }
                    (Shape::Tail { shift, slope }, _) => {
                        let z = &mut rows.z[..len];
                        for m in 0..len {
                            z[m] = shift + slope * eta[m];
                        }
                        fill_slopes(simd, link, rows, len);
                        let (z, d1, d2) = (&rows.z[..len], &rows.d1[..len], &rows.d2[..len]);
                        for m in 0..len {
                            d[m] = w * slope * d1[m];
                            h[m] = w * slope * slope * d2[m];
                        }
                        if has_error {
                            let [by_sd, with_sd, twice] = above.map(|kind| &mut kind[..len]);
                            for m in 0..len {
                                let turn = d1[m] + z[m] * d2[m];
                                by_sd[m] = -w * d1[m] * z[m];
                                with_sd[m] = -w * slope * turn;
                                twice[m] = w * z[m] * turn;
                            }
                            continue;
                        }
                        // The slope is -1 for the cutpoint above and 1 for the one below.
                        let cut = if slope < 0.0 { above } else { below };
                        if cut[0].is_empty() {
                            continue;
                        }
                        let [by_cut, with_cut, twice] = cut.map(|kind| &mut kind[..len]);
                        for m in 0..len {
                            (by_cut[m], with_cut[m], twice[m]) = (-d[m], -h[m], h[m]);
                        }
                    }
                    (Shape::Between { high, low }, Link::Logit) => {
                        // By the constant `ln(1 - exp(low - high))`.
                        let r = 1.0 / (high - low).exp_m1();
                        let bend = r * (1.0 + r);
                        both[..len].fill(w * bend);
                        d.fill(0.0);
                        h.fill(0.0);
                        for (cut, shift, slope) in [(above, high, -1.0), (below, -low, 1.0)] {
                            let z = &mut rows.z[..len];
                            for m in 0..len {
                                z[m] = shift + slope * eta[m];
                            }
                            fill_slopes(simd, link, rows, len);
                            let (d1, d2) = (&rows.d1[..len], &rows.d2[..len]);
                            let [by_cut, with_cut, twice] = cut.map(|kind| &mut kind[..len]);
                            for m in 0..len {
                                d[m] += w * slope * d1[m];
                                h[m] += w * d2[m];
                                by_cut[m] = -w * slope * (d1[m] + r);
                                with_cut[m] = -w * d2[m];
                                twice[m] = w * (d2[m] - bend);
                            }
                        }
                    }
                    (Shape::Between { high, low }, Link::Probit) => {
                        let mut left = [[0.0; ROWS]; 2];
                        let [share, density] = left.each_mut().map(|v| &mut v[..len]);
                        fill_side(&mut rows.z[..len], eta, high, low, true);
                        rows.compute::<S, true>(simd, link, len);
                        share.copy_from_slice(&rows.ll[..len]);
                        density.copy_from_slice(&rows.d1[..len]);
                        fill_side(&mut rows.z[..len], eta, high, low, false);
                        rows.compute::<S, true>(simd, link, len);
                        let (ll, d1) = (&rows.ll[..len], &rows.d1[..len]);
                        for m in 0..len {
                            share[m] -= ll[m];
                        }
                        vmath::exp(share);
                        let [by_high, with_high, twice_high] = above.map(|kind| &mut kind[..len]);
                        let [by_low, with_low, twice_low] = below.map(|kind| &mut kind[..len]);
                        let both = &mut both[..len];
                        for m in 0..len {
                            // Both densities over the probability between them. A node where that
                            // is 0 has no share.
                            let rest = 1.0 - share[m];
                            let over = if rest > 0.0 { 1.0 / rest } else { 0.0 };
                            let (small, large) = (density[m] * share[m] * over, d1[m] * over);
                            let (z_high, z_low) = (high - eta[m], low - eta[m]);
                            let turned = z_low > 0.0;
                            let r_high = if turned { small } else { large };
                            let r_low = if turned { large } else { small };
                            let h_high = -r_high * (z_high + r_high);
                            let h_low = r_low * (z_low - r_low);
                            let h_both = r_high * r_low;
                            d[m] = w * (r_low - r_high);
                            h[m] = w * (h_high + 2.0 * h_both + h_low);
                            by_high[m] = w * r_high;
                            with_high[m] = -w * (h_high + h_both);
                            twice_high[m] = w * h_high;
                            by_low[m] = -w * r_low;
                            with_low[m] = -w * (h_low + h_both);
                            twice_low[m] = w * h_low;
                            both[m] = w * h_both;
                        }
                    }
                    (Shape::Constant { row, free }, _) => {
                        let [by_aux, with_aux, twice] = above.map(|kind| &mut kind[..len]);
                        let terms = &work.terms[from..from + len];
                        for m in 0..len {
                            // A node where a row is impossible has no share.
                            let [d_eta, d_aux, h_eta, h_both, h_aux] = if terms[m].is_finite() {
                                row.derivs(eta[m])
                            } else {
                                [0.0; 5]
                            };
                            (d[m], h[m]) = (w * d_eta, w * h_eta);
                            let w = if free { w } else { 0.0 };
                            (by_aux[m], with_aux[m]) = (w * d_aux, w * h_both);
                            twice[m] = w * h_aux;
                        }
                    }
                    (Shape::Overdispersed { i, aux, .. }, _) => {
                        let [by_aux, with_aux, twice] = above.map(|kind| &mut kind[..len]);
                        for m in 0..len {
                            let own = model.data.obs_full_derivs2(i, eta[m], &[], aux, true);
                            // A node where the row is impossible has no share.
                            let w = if own.ll.is_finite() { w } else { 0.0 };
                            (d[m], h[m]) = (w * own.d_eta, w * own.h_eta_eta);
                            (by_aux[m], with_aux[m]) = (w * own.d_ls, w * own.h_eta_ls);
                            twice[m] = w * own.h_lsls;
                        }
                    }
                }
            }
        }
    }
}

/// Adds rows whose derivatives are in `work.kept` to the gradients at the nodes, and the mean of
/// their negative Hessians to `neg_h` if it is not empty.
struct AddRows<'a> {
    model: &'a RandomSlopes<'a>,
    obs: &'a [usize],
    /// Parameters beside `eta` that a row can depend on.
    others: usize,
    work: &'a mut Work,
    neg_h: &'a mut [f64],
}

impl WithSimd for AddRows<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let Self {
            model,
            obs,
            others,
            work,
            neg_h: h,
        } = self;
        let (q, px, points, len) = (model.q, model.data.px, model.points, model.len());
        let (first_cell, cells) = (px + model.data.n_cuts(), model.cells.len());
        let size = obs.len() * points;
        let packed = |a: usize, c: usize| 1 + q + a.max(c) * (a.max(c) + 1) / 2 + a.min(c);
        let sums = &mut work.sums;
        sums.clear();
        sums.resize(1 + q + q * (q + 1) / 2 + cells, 0.0);
        let (sums, with_cells) = sums.split_at_mut(1 + q + q * (q + 1) / 2);
        for (k, &i) in obs.iter().enumerate() {
            let kept = |kind: usize| &work.kept[kind * size + k * points..][..points];
            let x = &model.data.x_mat[i * px..(i + 1) * px];
            let z = model.z(i);
            for (score, x) in work.scores.chunks_exact_mut(points).zip(x) {
                vectors::add_scaled(score, *x, kept(0));
            }
            for (by_effect, z) in work.by_effect.chunks_exact_mut(points).zip(z) {
                vectors::add_scaled(by_effect, *z, kept(0));
            }
            let own = model.others_of(i);
            for (other, to) in own.into_iter().enumerate().take(others) {
                if let Some(to) = to {
                    let score = &mut work.scores[to * points..(to + 1) * points];
                    vectors::add_scaled(score, 1.0, kept(2 + 3 * other));
                }
            }
            if h.is_empty() {
                continue;
            }
            for (sum, moment) in sums.iter_mut().zip(work.moments.chunks_exact(points)) {
                *sum = -vectors::dot(moment, kept(1));
            }
            for (f, &(r, c)) in with_cells.iter_mut().zip(&model.cells) {
                *f = sums[1 + c] * z[r];
            }
            for (a, xa) in x.iter().enumerate() {
                let row = &mut h[a * len..(a + 1) * len];
                vectors::add_scaled(&mut row[a..px], sums[0] * xa, &x[a..]);
                vectors::add_scaled(&mut row[first_cell..first_cell + cells], *xa, with_cells);
            }
            for (j, &(r, c)) in model.cells.iter().enumerate() {
                let row = &mut h[(first_cell + j) * len + first_cell..][..cells];
                for (cell, &(r2, c2)) in row.iter_mut().zip(&model.cells).skip(j) {
                    *cell += sums[packed(c, c2)] * z[r] * z[r2];
                }
            }
            for (other, to) in own.into_iter().enumerate().take(others) {
                let Some(to) = to else { continue };
                let mut moments = work.moments.chunks_exact(points);
                let with_eta = next_mean(&mut moments, kept(3 + 3 * other));
                for (a, xa) in x.iter().enumerate() {
                    h[a * len + to] += with_eta * xa;
                }
                for c in 0..q {
                    let with_effect = next_mean(&mut moments, kept(3 + 3 * other));
                    for (j, _) in (model.cells.iter().enumerate()).filter(|(_, cell)| cell.1 == c) {
                        let cell = first_cell + j;
                        let f = with_effect * z[model.cells[j].0];
                        h[to.min(cell) * len + to.max(cell)] += f;
                    }
                }
                h[to * len + to] -= vectors::dot(&work.shares, kept(4 + 3 * other));
            }
            if let [Some(high), Some(low)] = own {
                h[low * len + high] -= vectors::dot(&work.shares, kept(8));
            }
        }
    }
}

/// Minus the products of the next one of the `moments` with `kept`.
#[inline(always)]
fn next_mean(moments: &mut std::slice::ChunksExact<'_, f64>, kept: &[f64]) -> f64 {
    -vectors::dot(moments.next().unwrap_or_default(), kept)
}

/// Subtracts the covariance of the rows of `scores` from the upper triangle of `neg_h`. Their means
/// are 0.
struct TakeCovariance<'a> {
    scores: &'a [f64],
    shares: &'a [f64],
    neg_h: &'a mut [f64],
    weighted: &'a mut Vec<f64>,
}

impl WithSimd for TakeCovariance<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let points = self.shares.len();
        let len = self.scores.len() / points;
        self.weighted.resize(points, 0.0);
        let weighted = &mut self.weighted[..points];
        let rows = self.scores.chunks_exact(points);
        for (a, (own, out)) in rows
            .clone()
            .zip(self.neg_h.chunks_exact_mut(len))
            .enumerate()
        {
            for m in 0..points {
                weighted[m] = own[m] * self.shares[m];
            }
            for (cell, other) in out[a..].iter_mut().zip(rows.clone().skip(a)) {
                *cell -= vectors::dot(weighted, other);
            }
        }
    }
}

/// Appends `row * l` for a lower triangular `l`.
fn push_times_lower(row: &[f64], l: &[f64], q: usize, out: &mut Vec<f64>) {
    out.extend((0..q).map(|c| (c..q).map(|r| row[r] * l[r * q + c]).sum::<f64>()));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimation::heavy_math::neg_hessian_from_grad;

    const FAMILIES: [MeFamily; 7] = [
        MeFamily::Logit,
        MeFamily::Poisson,
        MeFamily::OLogit,
        MeFamily::OProbit,
        MeFamily::Tobit,
        MeFamily::NbMean,
        MeFamily::NbConstant,
    ];
    const COVARIANCES: [ReCovType; 3] = [
        ReCovType::Independent,
        ReCovType::Identity,
        ReCovType::Unstructured,
    ];

    struct Draws(u64);

    impl Draws {
        fn unit(&mut self) -> f64 {
            self.0 =
                (self.0.wrapping_mul(0x5851_f42d_4c95_7f2d)).wrapping_add(0x1405_7b7e_f767_814f);
            ((self.0 >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
        }

        /// Close to a standard normal.
        fn bell(&mut self) -> f64 {
            (0..12).map(|_| self.unit()).sum::<f64>() - 6.0
        }
    }

    fn shares(threads: usize, groups: usize) -> PanelShares {
        PanelShares::new(threads, std::iter::repeat_n(1, groups), 1, |_| 0)
    }

    /// `groups` groups of 1 to `size` rows with two variables and `q` random effects.
    fn model(family: MeFamily, cov: ReCovType, groups: usize, size: usize, q: usize) -> MeGlmData {
        let mut draw = Draws(17 + family as u64);
        let (mut x_mat, mut z_mat, mut y, mut y_cat) = (vec![], vec![], vec![], vec![]);
        let (mut censor, mut w, mut off, mut top_clusters) = (vec![], vec![], vec![], vec![]);
        for _ in 0..groups {
            let effects: Vec<f64> = (0..q).map(|_| 0.7 * draw.bell()).collect();
            let start = y.len();
            for _ in 0..1 + (draw.unit() * size as f64) as usize {
                let row = [draw.bell(), draw.bell()];
                let mut z = vec![row[0]; q];
                z[1..].fill_with(|| draw.bell());
                z[q - 1] = 1.0;
                let own: f64 = z.iter().zip(&effects).map(|(z, u)| z * u).sum();
                let eta = 0.6 * row[0] - 0.3 * row[1] + own;
                let noise = draw.unit();
                let latent = eta + (noise / (1.0 - noise)).ln();
                let cat = [-0.7, 0.6].iter().filter(|cut| latent > **cut).count();
                let (outcome, limit) = match family {
                    MeFamily::Logit => (f64::from(latent > 0.0), TobitCensor::Uncensored),
                    MeFamily::Poisson | MeFamily::NbMean | MeFamily::NbConstant => {
                        ((0.5 * latent).exp().floor(), TobitCensor::Uncensored)
                    }
                    MeFamily::Tobit if latent < -1.0 => (-1.0, TobitCensor::Left(-1.0)),
                    MeFamily::Tobit if latent > 2.0 => (2.0, TobitCensor::Right(2.0)),
                    _ => (latent, TobitCensor::Uncensored),
                };
                y.push(outcome);
                y_cat.push(cat);
                censor.push(limit);
                // Whole groups without weights take another path.
                w.push(if groups.is_multiple_of(2) {
                    1.0
                } else {
                    0.5 + draw.unit()
                });
                off.push(0.1 * draw.bell());
                x_mat.extend(row);
                z_mat.extend(z);
            }
            top_clusters.push(TopCluster {
                local_ids: vec![vec![0; y.len() - start]],
                obs: (start..y.len()).collect(),
                local_counts: vec![1],
            });
        }
        let (gh_z, gh_lnw) = gauss_hermite_normal_log(5);
        MeGlmData {
            least_ln_dispersion: least_ln_dispersion(family, &y),
            ln_factorials: MeGlmData::ln_factorials(family, &y),
            shares: shares(1, groups),
            last: Mutex::default(),
            family,
            n: y.len(),
            px: 2,
            x_mat,
            y,
            y_cat,
            n_cats: match family {
                MeFamily::OLogit | MeFamily::OProbit => 3,
                _ => 0,
            },
            censor,
            off,
            w,
            hierarchy: Hierarchy {
                n_groups: vec![groups],
                group_stats: vec![(1.0, 1.0, 1.0)],
                top_clusters,
                crossed: false,
            },
            level_designs: vec![MixedLevelDesign {
                q,
                cov,
                z_mat,
                re_var_names: vec![String::new(); q],
            }],
            n_quad: 5,
            gh_z,
            gh_lnw,
            intmethod: MeIntMethod::Mvaghermite,
        }
    }

    /// Parameters that are not at the maximum.
    fn start(data: &MeGlmData) -> Vec<f64> {
        let mut b = vec![0.4, -0.2];
        b.extend(&[-0.8, 0.7][..data.n_cuts()]);
        let covariances = data.level_designs[0].cov.n_params(data.level_designs[0].q);
        b.extend((0..covariances).map(|j| [-0.3, 0.2, -0.1][j % 3]));
        b.extend(data.has_lnsig_e().then_some(0.1));
        b
    }

    fn close(got: &[f64], want: &[f64], tolerance: f64, what: &str) {
        let size = want.iter().fold(1.0_f64, |size, v| size.max(v.abs()));
        assert_eq!(got.len(), want.len());
        for (at, (got, want)) in got.iter().zip(want).enumerate() {
            let same = (got - want).abs() <= tolerance * size;
            assert!(same, "{what} [{at}]: {got} for {want}");
        }
    }

    #[test]
    fn derivatives_match_the_general_code_and_differences() {
        for family in FAMILIES {
            for cov in COVARIANCES {
                for (groups, q) in [(5, 2), (4, 3)] {
                    for intmethod in [MeIntMethod::Mvaghermite, MeIntMethod::Ghermite] {
                        let mut data = model(family, cov, groups, 9, q);
                        data.intmethod = intmethod;
                        let b = start(&data);
                        let slopes = RandomSlopes::new(&data).unwrap();
                        let found = slopes.derivs_at(&b, true).unwrap();
                        let what = format!("{family:?} {cov:?} {intmethod:?} q = {q}");
                        let (ll, grad) = data.total_ll_and_fd_grad(&b).unwrap();
                        close(&[found.ll], &[ll], 1e-12, &what);
                        close(&found.grad, &grad, 1e-8, &what);
                        let placed = slopes.placed(&b).unwrap();
                        let neg_h = neg_hessian_from_grad(&b, |b| {
                            slopes.derivs_with(b, &placed, false).unwrap().grad
                        });
                        close(&found.neg_h, &neg_h, 1e-7, &what);
                    }
                }
            }
        }
    }

    #[test]
    fn effects_match_the_general_code() {
        for family in FAMILIES {
            for (cov, q) in [(ReCovType::Unstructured, 3), (ReCovType::Independent, 2)] {
                let data = model(family, cov, 40, 12, q);
                let b = start(&data);
                let (beta, cuts, l_mats, lnsig_e) = data.unpack_params(&b).unwrap();
                let found = data.effects(beta, cuts, &l_mats, lnsig_e, false);
                assert_eq!(found.len(), 40);
                for (c, found) in found.into_iter().enumerate() {
                    let (mean, sd) = found.unwrap();
                    let (_, want_mean, want_sd, _) = data
                        .eval_cluster_with_choleskys(
                            c, beta, cuts, &l_mats, lnsig_e, None, true, false,
                        )
                        .unwrap();
                    let what = format!("{family:?} {cov:?} group {c}");
                    close(&mean, &want_mean, 1e-10, &what);
                    close(&sd, &want_sd, 1e-10, &what);
                }
            }
        }
    }

    /// With `dispersion(constant)`, a count far above its mean can put the most likely effects out of
    /// reach.
    #[test]
    fn effects_out_of_reach_are_those_of_the_general_code() {
        let mut refused = 0;
        for (outlier, q) in [(40.0, 2), (5e3, 2), (5e5, 2), (5e5, 3)] {
            let mut data = model(MeFamily::NbConstant, ReCovType::Unstructured, 6, 12, q);
            for cl in &data.hierarchy.top_clusters[..3] {
                data.y[cl.obs[0]] = outlier;
            }
            // Like a prediction.
            data.least_ln_dispersion = f64::NEG_INFINITY;
            for ln_dispersion in [-6.0, 0.1, 1.0] {
                let mut b = start(&data);
                *b.last_mut().unwrap() = ln_dispersion;
                let (beta, cuts, l_mats, lnsig_e) = data.unpack_params(&b).unwrap();
                let found = data.effects(beta, cuts, &l_mats, lnsig_e, false);
                for (c, found) in found.into_iter().enumerate() {
                    let want = data.eval_cluster_with_choleskys(
                        c, beta, cuts, &l_mats, lnsig_e, None, true, false,
                    );
                    let what = format!("{outlier}, {ln_dispersion}, q = {q}, group {c}");
                    assert_eq!(found.is_some(), want.is_some(), "{what}");
                    refused += usize::from(found.is_none());
                    if let (Some((mean, _)), Some((_, want, ..))) = (found, want) {
                        close(&mean, &want, 1e-8, &what);
                    }
                }
            }
        }
        assert!(refused > 0);
    }

    #[test]
    fn the_number_of_threads_changes_no_bit() {
        for family in [MeFamily::Poisson, MeFamily::OLogit] {
            let mut data = model(family, ReCovType::Unstructured, 400, 20, 2);
            let b = start(&data);
            let bits = |data: &MeGlmData| -> Vec<u64> {
                let found = RandomSlopes::new(data)
                    .unwrap()
                    .derivs_at(&b, true)
                    .unwrap();
                let all = [&[found.ll][..], &found.grad, &found.neg_h].concat();
                all.iter().map(|v| v.to_bits()).collect()
            };
            let one = bits(&data);
            for threads in [2, 3, 8] {
                data.shares = shares(threads, 400);
                assert_eq!(bits(&data), one, "{family:?} with {threads} threads");
            }
        }
    }

    #[test]
    fn newton_ends_where_the_general_search_ends() {
        let cancel = crate::session::CancelToken::default();
        for family in [MeFamily::Logit, MeFamily::Poisson, MeFamily::Tobit] {
            for cov in [ReCovType::Independent, ReCovType::Unstructured] {
                let data = model(family, cov, 60, 20, 2);
                let slopes = RandomSlopes::new(&data).unwrap();
                let found = slopes.newton(&start(&data), 100, &cancel).unwrap().unwrap();
                let ll_and_grad = |b: &[f64]| data.total_ll_and_fd_grad(b);
                let general = MeGlmMl { data: &data };
                let want =
                    maximize_bfgs_then_newton(&general, ll_and_grad, start(&data), 100, &cancel);
                let want = want.unwrap();
                assert!(found.converged && want.converged && found.iterations < 20);
                let what = format!("{family:?} {cov:?}");
                // The general search may stop where the log likelihood does not grow any more, a
                // little before the gradient is 0.
                close(&found.b, &want.b, 1e-3, &what);
                let (_, grad) = data.total_ll_and_fd_grad(&found.b).unwrap();
                close(&grad, &vec![0.0; grad.len()], 1e-5, &what);
            }
        }
    }

    #[test]
    fn a_variance_of_zero_is_left_to_the_general_search() {
        let mut data = model(MeFamily::Logit, ReCovType::Independent, 60, 20, 2);
        // The same effect twice: only one of them has a variance.
        for z in data.level_designs[0].z_mat.chunks_exact_mut(2) {
            z[1] = z[0];
        }
        let cancel = crate::session::CancelToken::default();
        let slopes = RandomSlopes::new(&data).unwrap();
        let mut b = start(&data);
        b[3] = -4.0;
        assert!(slopes.newton(&b, 100, &cancel).unwrap().is_none());
        assert!(
            slopes
                .maximize(b, 100, &cancel)
                .unwrap()
                .derivs
                .ll
                .is_finite()
        );
    }

    #[test]
    fn one_correlation_is_left_to_the_general_code() {
        let data = model(MeFamily::Logit, ReCovType::Exchangeable, 5, 9, 3);
        assert!(RandomSlopes::new(&data).is_none());
    }

    #[test]
    fn a_cancelled_fit_ends() {
        let data = model(MeFamily::Logit, ReCovType::Independent, 20, 9, 2);
        let cancel = crate::session::CancelToken::default();
        cancel.cancel();
        let slopes = RandomSlopes::new(&data).unwrap();
        assert!(slopes.maximize(start(&data), 100, &cancel).is_err());
    }

    #[test]
    fn earlier_steps_say_how_far_to_go() {
        // Each step leaves -0.7 and 0.5 times the way.
        let step = |b: &[f64]| vec![-1.7 * (b[0] - 1.0), -0.5 * (b[1] + 2.0)];
        let (mut past, mut b) = (Past::default(), vec![0.0, 0.0]);
        for _ in 0..5 {
            let step = step(&b);
            let gain = dot(&step, &step);
            b = past.next(&b, &step, gain);
        }
        close(&b, &[1.0, -2.0], 1e-12, "fixed point");
    }
}
