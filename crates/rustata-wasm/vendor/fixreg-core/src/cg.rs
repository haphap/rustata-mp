//! Lockstep preconditioned conjugate gradient over R columns (plan D5).
//!
//! Each column keeps its own scalars. Column j stops when the Hestenes-Stiefel window estimate
//! sum_{i=k-d}^{k-1} gamma_i rho_i (a lower bound on ||x* - x_{k-d}||^2_S = W-norm error of the residualized
//! column) falls below max(tol^2*SS_k, (1e-13)^2*SS_0). With an exact preconditioner (M = S on the
//! whole reduced space, a reflexive generalized inverse) the solution is x + M^-1 (rhs - S x): it
//! is applied directly, with no matvec or stopping check. Independently, a
//! column stops once rho_k <= (1e-13)^2*SS_0: the recursive residual has reached roundoff, and further
//! steps break down (gamma explodes) before a tight window could be satisfied. At iterations 6 and
//! 12 after the start and after every restart the system is probed ([`CgSystem::probe`]) with
//! the observed contraction and the projected remaining iterations, and may strengthen the
//! preconditioner (default rule at iteration 12: escalate once when the contraction is slow),
//! after which PCG restarts from the current x.
//! Converged columns are frozen (their direction is zeroed so the shared matvec leaves them
//! untouched). Dot products use the fixed-chunk reduction (thread-count invariant).
//!
//! The probes are the only place where one column has an influence on another. [`Trail`] holds what
//! a column contributed to them and what came of it, so that a later solve can do without the
//! column and still decide as if it took part.

use rayon::prelude::*;

use crate::api::Ctx;
use crate::error::RfError;
use crate::par::{CHUNK, MAX_DISPATCH_WIDTH, Pool, alloc_par, dispatch_width, has_avx2_fma, held, sum_chunks, width};
use crate::precond::Used;

/// Window length d of the stopping rule.
pub const WINDOW: usize = 5;
/// Iteration of the escalation probe, and the reference iteration of the contraction estimate
/// rhohat = (rho_12/rho_7)^{1/5}. (The plan's rho_2 reference overstates the asymptotic rate: the first
/// iterations remove the high-frequency error, e.g. rho drops 800x from k = 2 to 12 on a band
/// graph that then needs 270 Jacobi iterations.)
pub const PROBE_AT: usize = 12;
pub const PROBE_FROM: usize = 7;
/// Escalate when the per-iteration contraction rhohat of some active column exceeds this.
pub const PROBE_RATIO: f64 = 0.6;
/// Earlier probe (no default rule; only systems with a cost model act on it), with
/// rhohat = (rho_6/rho_3)^{1/3}. The early contraction is faster than the asymptotic one, so the
/// remaining-iteration estimate is low (conservative): ~33 instead of 56 on the AKM panels.
pub const EARLY_PROBE_AT: usize = 6;
pub const EARLY_PROBE_FROM: usize = 3;

/// State of the iteration at a probe ([`CgSystem::probe`]).
pub struct Probe {
    /// Iterations done since the start: [`EARLY_PROBE_AT`] or [`PROBE_AT`].
    pub k: usize,
    /// Largest contraction estimate rhohat = (rho_k/rho_from)^{1/(k-from)} over the active columns
    /// (from = [`EARLY_PROBE_FROM`] or [`PROBE_FROM`]).
    pub rho_hat: f64,
    /// Estimated further iterations with the current preconditioner:
    /// max_j ln(rho_k,j / thr_j) / ln(1/rhohat_j) over the active columns (thr_j the stopping
    /// threshold; capped by the remaining `maxiter`).
    pub remaining: f64,
}

/// The preconditioner at work: which of the better ones have been built, and what shows in the last
/// bits of its results.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct State {
    pub small: bool,
    pub large: bool,
    pub joint: bool,
    pub used: Used,
}

/// What one column met at a probe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Met {
    pub k: usize,
    /// Its own share in [`Probe::rho_hat`] and [`Probe::remaining`].
    pub rho_hat: f64,
    pub remaining: f64,
    /// After the probe.
    pub state: State,
}

/// The way of one column through a solve.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Trail {
    /// The probes before it was done.
    pub probes: Vec<Met>,
    /// Iterations of the solve until it was done.
    pub steps: usize,
    /// Of all preconditioners that it met.
    pub used: Used,
}

impl Trail {
    pub fn bytes(&self) -> usize {
        held(&self.probes)
    }

    /// Whether the two columns can have been in one solve.
    pub fn agrees(&self, other: &Trail) -> bool {
        self.probes.iter().zip(&other.probes).all(|(a, b)| (a.k, a.state) == (b.k, b.state))
    }
}

/// The reduced system as seen by PCG.
pub trait CgSystem {
    /// q = S p (m x w row-major).
    fn matvec(&mut self, p: &[f64], q: &mut [f64], pool: &Pool) -> Result<(), RfError>;
    /// z = M^-1 r.
    fn precond(&mut self, r: &[f64], z: &mut [f64], pool: &Pool);
    /// M = S exactly (the preconditioner residual norm is the error).
    fn exact(&self) -> bool;
    /// Whether a stronger preconditioner is available.
    fn can_escalate(&self) -> bool;
    /// Builds the stronger preconditioner; `Ok(true)` when it changed.
    fn escalate(&mut self, pool: &Pool, ctx: &Ctx) -> Result<bool, RfError>;
    /// Policy hook at k = [`EARLY_PROBE_AT`] and k = [`PROBE_AT`] after the start and after
    /// every restart. `Ok(Some(changed))` is the system's own decision; `Ok(None)` applies the
    /// default rule (at [`PROBE_AT`] only: [`CgSystem::escalate`] when rhohat > [`PROBE_RATIO`] and
    /// [`CgSystem::can_escalate`]). Implementations must not report a change indefinitely.
    fn probe(&mut self, _p: &Probe, _pool: &Pool, _ctx: &Ctx) -> Result<Option<bool>, RfError> {
        Ok(None)
    }
    /// The preconditioner at work. A system that says nothing here has no use for the trails.
    fn state(&self) -> State {
        State::default()
    }
}

pub struct CgOutcome {
    pub iterations: usize,
    pub escalated: bool,
    /// The final (re)start used an exact preconditioner: x solves S x = rhs directly.
    pub exact: bool,
    /// Per column. `None` when a column of [`Others`] would have gone another way in this solve than
    /// on its trail: then `x` is not that of the whole solve either, and is of no use.
    pub trails: Option<Vec<Trail>>,
}

/// The columns of the whole solve that this one goes without.
struct Others<'a> {
    trails: &'a [&'a Trail],
    /// Probes so far.
    probes: usize,
}

impl Others<'_> {
    /// Those that were not done at the next probe.
    fn there(&self) -> impl Iterator<Item = &Met> + '_ {
        self.trails.iter().filter_map(|t| t.probes.get(self.probes))
    }

    /// The next probe, at which the columns of this solve found `own`. Whether the preconditioner
    /// changed, or `None` when one of the others would have gone on with another one.
    fn probe(&mut self, sys: &mut dyn CgSystem, own: Probe, pool: &Pool, ctx: &Ctx) -> Result<Option<bool>, RfError> {
        if self.there().any(|m| m.k != own.k) {
            return Ok(None);
        }
        let p = self.there().fold(own, |p, m| Probe { k: p.k, rho_hat: p.rho_hat.max(m.rho_hat), remaining: p.remaining.max(m.remaining) });
        let changed = match sys.probe(&p, pool, ctx)? {
            Some(changed) => changed,
            None => p.k == PROBE_AT && p.rho_hat > PROBE_RATIO && sys.can_escalate() && sys.escalate(pool, ctx)?,
        };
        let state = sys.state();
        let same = self.there().all(|m| m.state == state);
        self.probes += 1;
        Ok(same.then_some(changed))
    }
}

/// Per-column dot products of two m x w row-major blocks.
pub fn dots(a: &[f64], b: &[f64], w: usize, pool: &Pool) -> Vec<f64> {
    if w == 0 || a.is_empty() {
        return vec![0.0; w];
    }
    let m = a.len() / w;
    sum_chunks(pool, m, CHUNK, w, |range, acc| dispatch_width!(w, false, dots_chunk(a, b, w, range, acc)))
}

fn dots_chunk<const W: usize, const _B: bool>(a: &[f64], b: &[f64], w: usize, range: std::ops::Range<usize>, acc: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support on this CPU.
        unsafe { dots_chunk_avx2::<W>(a, b, w, range, acc) };
        return;
    }
    dots_chunk_inner::<W>(a, b, w, range, acc);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dots_chunk_avx2<const W: usize>(a: &[f64], b: &[f64], w: usize, range: std::ops::Range<usize>, acc: &mut [f64]) {
    dots_chunk_inner::<W>(a, b, w, range, acc);
}

#[inline(always)]
fn dots_chunk_inner<const W: usize>(a: &[f64], b: &[f64], w: usize, range: std::ops::Range<usize>, acc: &mut [f64]) {
    let w = width::<W>(w);
    let (sa, sb) = (&a[range.start * w..range.end * w], &b[range.start * w..range.end * w]);
    if W > 0 && W <= MAX_DISPATCH_WIDTH {
        let mut s = [0.0f64; MAX_DISPATCH_WIDTH];
        for (ra, rb) in sa.chunks_exact(w).zip(sb.chunks_exact(w)) {
            for j in 0..w {
                s[j] += ra[j] * rb[j];
            }
        }
        for j in 0..w {
            acc[j] += s[j];
        }
    } else {
        for (ra, rb) in sa.chunks_exact(w).zip(sb.chunks_exact(w)) {
            for j in 0..w {
                acc[j] += ra[j] * rb[j];
            }
        }
    }
}

/// Solves S x = rhs for the w columns of `rhs` (m x w); `x` holds the start (warm or zero).
/// `ss1`: per-column sum of squares after removing FE1 only; `ss0`: centered sum of squares
/// (0 = constant column, stops at once). `others`: the trails of the columns that belong to this
/// solve but are known already.
#[allow(clippy::too_many_arguments)]
pub fn pcg(
    sys: &mut dyn CgSystem,
    rhs: &[f64],
    x: &mut [f64],
    w: usize,
    ss1: &[f64],
    ss0: &[f64],
    tol: f64,
    maxiter: usize,
    others: &[&Trail],
    pool: &Pool,
    ctx: &Ctx,
) -> Result<CgOutcome, RfError> {
    let mut others = Others { trails: others, probes: 0 };
    let mut trails = vec![Trail::default(); w];
    let n = rhs.len();
    let mut r = alloc_par(n, 0.0, pool)?;
    let mut z = alloc_par(n, 0.0, pool)?;
    let mut p = alloc_par(n, 0.0, pool)?;
    let mut q = alloc_par(n, 0.0, pool)?;
    let mut active: Vec<bool> = ss0.iter().map(|&s| s > 0.0).collect();
    let mut iterations = 0usize;
    let mut escalated = false;
    let mut exact = false;
    let floor: Vec<f64> = ss0.iter().map(|s| 1e-26 * s).collect();
    let mut thr = vec![0.0; w];

    'restart: while w > 0 {
        // r = rhs - S x, z = M^-1 r, p = z, rho = r'z.
        let x_nonzero = if n <= CHUNK || pool.threads() <= 1 {
            x.iter().any(|v| *v != 0.0)
        } else {
            pool.install(|| x.par_chunks(CHUNK).any(|c| c.iter().any(|v| *v != 0.0)))
        };
        if x_nonzero {
            sys.matvec(x, &mut q, pool)?;
            par_zip3(&mut r, rhs, &q, pool, |r, a, b| *r = a - b);
        } else {
            copy_slice(&mut r, rhs, pool);
        }
        ctx.check()?;
        sys.precond(&r, &mut z, pool);
        let used = sys.state().used;
        for (trail, _) in trails.iter_mut().zip(&active).filter(|(_, active)| **active) {
            trail.used = trail.used.and(used);
        }
        if sys.exact() {
            // x* = x + M^-1 (rhs - S x) for the active columns (the others stay frozen).
            let act = &active;
            if n <= CHUNK * w || pool.threads() <= 1 {
                for (xr, zr) in x.chunks_exact_mut(w).zip(z.chunks_exact(w)) {
                    for j in 0..w {
                        if act[j] {
                            xr[j] += zr[j];
                        }
                    }
                }
            } else {
                pool.install(|| {
                    x.par_chunks_mut(CHUNK * w).zip(z.par_chunks(CHUNK * w)).for_each(|(xc, zc)| {
                        for (xr, zr) in xc.chunks_exact_mut(w).zip(zc.chunks_exact(w)) {
                            for j in 0..w {
                                if act[j] {
                                    xr[j] += zr[j];
                                }
                            }
                        }
                    })
                });
            }
            iterations += 1;
            for (trail, _) in trails.iter_mut().zip(&active).filter(|(_, active)| **active) {
                trail.steps = iterations;
            }
            exact = true;
            break 'restart;
        }
        copy_slice(&mut p, &z, pool);
        let mut rho = dots(&r, &z, w, pool);
        for j in 0..w {
            if !(rho[j] > 0.0) {
                active[j] = false;
            }
        }
        mask_inactive(&mut p, &active, w, pool);
        let mut ring = vec![[0.0f64; WINDOW]; w];
        let mut rho_from = vec![f64::NAN; w];
        let mut rho_early = vec![f64::NAN; w];
        let mut k = 0usize;
        loop {
            if !active.iter().any(|a| *a) {
                break 'restart;
            }
            if iterations >= maxiter {
                return Err(RfError::Convergence(maxiter));
            }
            ctx.check()?;
            for (trail, _) in trails.iter_mut().zip(&active).filter(|(_, active)| **active) {
                trail.steps = iterations + 1;
            }
            sys.matvec(&p, &mut q, pool)?;
            let pq = dots(&p, &q, w, pool);
            let mut gamma = vec![0.0; w];
            for j in 0..w {
                if active[j] {
                    if pq[j] > 0.0 && pq[j].is_finite() {
                        gamma[j] = rho[j] / pq[j];
                    } else {
                        active[j] = false;
                    }
                }
            }
            // Fused x += gamma p, r -= gamma q, xb = x'rhs, xr = x'r over fixed CHUNK ranges
            // (exact same chunk sums as separate `dots(x, rhs)` and `dots(x, &r)`).
            let xdots = update_xr_dots(x, &mut r, &p, &q, rhs, &gamma, w, pool);
            let (xb, xr) = xdots.split_at(w);
            sys.precond(&r, &mut z, pool);
            let rho_new = dots(&r, &z, w, pool);
            iterations += 1;
            k += 1;
            for j in 0..w {
                if !active[j] {
                    continue;
                }
                ring[j][(k - 1) % WINDOW] = gamma[j] * rho[j];
                let ssk = ss1[j] - (xb[j] + xr[j]);
                thr[j] = (tol * tol * ssk).max(floor[j]);
                let done = k >= WINDOW && ring[j].iter().sum::<f64>() <= thr[j];
                // The preconditioned residual reached roundoff: the recursion cannot improve x
                // further and more steps only amplify rounding errors (breakdown).
                let at_roundoff = rho_new[j] <= floor[j];
                if done || at_roundoff || !(rho_new[j] > 0.0) {
                    active[j] = false;
                }
            }
            if k == EARLY_PROBE_FROM {
                rho_early.copy_from_slice(&rho_new);
            }
            if k == PROBE_FROM {
                rho_from.copy_from_slice(&rho_new);
            }
            if k == EARLY_PROBE_AT || k == PROBE_AT {
                let (from, refv) = if k == PROBE_AT { (PROBE_FROM, &rho_from) } else { (EARLY_PROBE_FROM, &rho_early) };
                let span = (k - from) as f64;
                let mut all = Probe { k, rho_hat: 0.0, remaining: 0.0 };
                let left = maxiter.saturating_sub(iterations) as f64;
                for j in (0..w).filter(|&j| active[j]) {
                    let (mut rh, mut rem) = (0.0f64, 0.0f64);
                    if refv[j] > 0.0 {
                        rh = (rho_new[j] / refv[j]).powf(1.0 / span);
                        rem = if rh < 1.0 { (rho_new[j] / thr[j]).ln().max(0.0) / (1.0 / rh).ln() } else { left }.min(left);
                        all.rho_hat = all.rho_hat.max(rh);
                        all.remaining = all.remaining.max(rem);
                    }
                    trails[j].probes.push(Met { k, rho_hat: rh, remaining: rem, state: State::default() });
                }
                let Some(changed) = others.probe(sys, all, pool, ctx)? else {
                    return Ok(CgOutcome { iterations, escalated, exact, trails: None });
                };
                let state = sys.state();
                for (trail, _) in trails.iter_mut().zip(&active).filter(|(_, active)| **active) {
                    trail.probes.last_mut().expect("pushed above").state = state;
                }
                if changed {
                    escalated = true;
                    continue 'restart;
                }
            }
            // p = z + beta p.
            let mut beta = vec![0.0; w];
            for j in 0..w {
                if active[j] {
                    beta[j] = rho_new[j] / rho[j];
                }
            }
            update_p(&mut p, &z, &beta, &active, w, pool);
            rho = rho_new;
        }
    }
    // The probes that only the others were there for.
    loop {
        let Some(k) = others.there().next().map(|m| m.k) else { break };
        if others.probe(sys, Probe { k, rho_hat: 0.0, remaining: 0.0 }, pool, ctx)?.is_none() {
            return Ok(CgOutcome { iterations, escalated, exact, trails: None });
        }
    }
    let iterations = others.trails.iter().map(|t| t.steps).fold(iterations, usize::max);
    Ok(CgOutcome { iterations, escalated, exact, trails: Some(trails) })
}

fn copy_slice(dst: &mut [f64], src: &[f64], pool: &Pool) {
    if dst.len() <= CHUNK || pool.threads() <= 1 {
        dst.copy_from_slice(src);
    } else {
        pool.install(|| dst.par_chunks_mut(CHUNK).zip(src.par_chunks(CHUNK)).for_each(|(d, s)| d.copy_from_slice(s)));
    }
}

fn par_zip3(out: &mut [f64], a: &[f64], b: &[f64], pool: &Pool, f: impl Fn(&mut f64, f64, f64) + Sync) {
    if out.len() <= CHUNK || pool.threads() <= 1 {
        for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
            f(o, *a, *b);
        }
        return;
    }
    pool.install(|| {
        out.par_chunks_mut(CHUNK).zip(a.par_chunks(CHUNK)).zip(b.par_chunks(CHUNK)).for_each(|((o, a), b)| {
            for ((o, a), b) in o.iter_mut().zip(a).zip(b) {
                f(o, *a, *b);
            }
        })
    });
}

fn mask_inactive(p: &mut [f64], active: &[bool], w: usize, pool: &Pool) {
    if active.iter().all(|a| *a) || w == 0 {
        return;
    }
    let rows = w * 1024;
    if p.len() <= rows || pool.threads() <= 1 {
        for row in p.chunks_exact_mut(w) {
            for (v, a) in row.iter_mut().zip(active) {
                if !a {
                    *v = 0.0;
                }
            }
        }
        return;
    }
    pool.install(|| {
        p.par_chunks_mut(rows).for_each(|ch| {
            for row in ch.chunks_exact_mut(w) {
                for (v, a) in row.iter_mut().zip(active) {
                    if !a {
                        *v = 0.0;
                    }
                }
            }
        })
    });
}

/// Updates `x += gamma * p` and `r -= gamma * q` in place over chunks of [`CHUNK`] rows, and
/// returns `[x'rhs (w), x'r (w)]` reduced in chunk order.
#[allow(clippy::too_many_arguments)]
fn update_xr_dots(x: &mut [f64], r: &mut [f64], p: &[f64], q: &[f64], rhs: &[f64], gamma: &[f64], w: usize, pool: &Pool) -> Vec<f64> {
    if w == 0 || x.is_empty() {
        return vec![0.0; 2 * w];
    }
    dispatch_width!(w, false, update_xr_dots_w(x, r, p, q, rhs, gamma, w, pool))
}

#[inline(always)]
fn update_xr_chunk_inner<const W: usize>(xc: &mut [f64], rc: &mut [f64], pc: &[f64], qc: &[f64], bc: &[f64], gamma: &[f64], w: usize) -> Vec<f64> {
    let mut out = vec![0.0; 2 * w];
    if W > 0 && W <= MAX_DISPATCH_WIDTH {
        let mut xb = [0.0f64; MAX_DISPATCH_WIDTH];
        let mut xr = [0.0f64; MAX_DISPATCH_WIDTH];
        let mut g = [0.0f64; MAX_DISPATCH_WIDTH];
        g[..w].copy_from_slice(&gamma[..w]);
        for ((((xrow, rrow), prow), qrow), brow) in
            xc.chunks_exact_mut(w).zip(rc.chunks_exact_mut(w)).zip(pc.chunks_exact(w)).zip(qc.chunks_exact(w)).zip(bc.chunks_exact(w))
        {
            for j in 0..w {
                let xv = xrow[j] + g[j] * prow[j];
                let rv = rrow[j] - g[j] * qrow[j];
                xrow[j] = xv;
                rrow[j] = rv;
                xb[j] += xv * brow[j];
                xr[j] += xv * rv;
            }
        }
        out[..w].copy_from_slice(&xb[..w]);
        out[w..2 * w].copy_from_slice(&xr[..w]);
    } else {
        let (xb, xr) = out.split_at_mut(w);
        for ((((xrow, rrow), prow), qrow), brow) in
            xc.chunks_exact_mut(w).zip(rc.chunks_exact_mut(w)).zip(pc.chunks_exact(w)).zip(qc.chunks_exact(w)).zip(bc.chunks_exact(w))
        {
            for j in 0..w {
                let xv = xrow[j] + gamma[j] * prow[j];
                let rv = rrow[j] - gamma[j] * qrow[j];
                xrow[j] = xv;
                rrow[j] = rv;
                xb[j] += xv * brow[j];
                xr[j] += xv * rv;
            }
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn update_xr_chunk_avx2<const W: usize>(xc: &mut [f64], rc: &mut [f64], pc: &[f64], qc: &[f64], bc: &[f64], gamma: &[f64], w: usize) -> Vec<f64> {
    update_xr_chunk_inner::<W>(xc, rc, pc, qc, bc, gamma, w)
}

#[allow(clippy::too_many_arguments)]
fn update_xr_dots_w<const W: usize, const _B: bool>(
    x: &mut [f64],
    r: &mut [f64],
    p: &[f64],
    q: &[f64],
    rhs: &[f64],
    gamma: &[f64],
    w: usize,
    pool: &Pool,
) -> Vec<f64> {
    let w = width::<W>(w);
    let step = CHUNK * w;
    let avx2 = has_avx2_fma();
    let chunk_fn = |xc: &mut [f64], rc: &mut [f64], pc: &[f64], qc: &[f64], bc: &[f64]| -> Vec<f64> {
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // SAFETY: `avx2` checked AVX2 and FMA support.
            return unsafe { update_xr_chunk_avx2::<W>(xc, rc, pc, qc, bc, gamma, w) };
        }
        let _ = avx2;
        update_xr_chunk_inner::<W>(xc, rc, pc, qc, bc, gamma, w)
    };
    if x.len() <= step {
        return chunk_fn(x, r, p, q, rhs);
    }
    if pool.threads() <= 1 {
        let mut tot = vec![0.0; 2 * w];
        for ((((xc, rc), pc), qc), bc) in
            x.chunks_mut(step).zip(r.chunks_mut(step)).zip(p.chunks(step)).zip(q.chunks(step)).zip(rhs.chunks(step))
        {
            let part = chunk_fn(xc, rc, pc, qc, bc);
            for (t, v) in tot.iter_mut().zip(part) {
                *t += v;
            }
        }
        return tot;
    }
    let parts: Vec<Vec<f64>> = pool.install(|| {
        x.par_chunks_mut(step)
            .zip(r.par_chunks_mut(step))
            .zip(p.par_chunks(step).zip(q.par_chunks(step)).zip(rhs.par_chunks(step)))
            .map(|((xc, rc), ((pc, qc), bc))| chunk_fn(xc, rc, pc, qc, bc))
            .collect()
    });
    let mut tot = vec![0.0; 2 * w];
    for part in parts {
        for (t, v) in tot.iter_mut().zip(part) {
            *t += v;
        }
    }
    tot
}

fn update_p(p: &mut [f64], z: &[f64], beta: &[f64], active: &[bool], w: usize, pool: &Pool) {
    if w == 0 || p.is_empty() {
        return;
    }
    let all_active = active.iter().all(|a| *a);
    dispatch_width!(w, all_active, update_p_w(p, z, beta, active, w, pool));
}

#[inline(always)]
fn update_p_body<const W: usize, const ALL_ACTIVE: bool>(pc: &mut [f64], zc: &[f64], beta: &[f64], active: &[bool], w: usize) {
    if ALL_ACTIVE {
        if W > 0 && W <= MAX_DISPATCH_WIDTH {
            let mut b = [0.0f64; MAX_DISPATCH_WIDTH];
            b[..w].copy_from_slice(&beta[..w]);
            for (pr, zr) in pc.chunks_exact_mut(w).zip(zc.chunks_exact(w)) {
                for j in 0..w {
                    pr[j] = zr[j] + b[j] * pr[j];
                }
            }
        } else {
            for (pr, zr) in pc.chunks_exact_mut(w).zip(zc.chunks_exact(w)) {
                for j in 0..w {
                    pr[j] = zr[j] + beta[j] * pr[j];
                }
            }
        }
    } else {
        for (pr, zr) in pc.chunks_exact_mut(w).zip(zc.chunks_exact(w)) {
            for j in 0..w {
                pr[j] = if active[j] { zr[j] + beta[j] * pr[j] } else { 0.0 };
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn update_p_body_avx2<const W: usize, const ALL_ACTIVE: bool>(pc: &mut [f64], zc: &[f64], beta: &[f64], active: &[bool], w: usize) {
    update_p_body::<W, ALL_ACTIVE>(pc, zc, beta, active, w);
}

fn update_p_w<const W: usize, const ALL_ACTIVE: bool>(p: &mut [f64], z: &[f64], beta: &[f64], active: &[bool], w: usize, pool: &Pool) {
    let w = width::<W>(w);
    let rows = w * 1024;
    let avx2 = has_avx2_fma();
    let body = |pc: &mut [f64], zc: &[f64]| {
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // SAFETY: `avx2` checked AVX2 and FMA support.
            unsafe { update_p_body_avx2::<W, ALL_ACTIVE>(pc, zc, beta, active, w) };
            return;
        }
        let _ = avx2;
        update_p_body::<W, ALL_ACTIVE>(pc, zc, beta, active, w);
    };
    if p.len() <= rows || pool.threads() <= 1 {
        body(p, z);
        return;
    }
    pool.install(|| {
        p.par_chunks_mut(rows).zip(z.par_chunks(rows)).for_each(|(pc, zc)| body(pc, zc))
    });
}
