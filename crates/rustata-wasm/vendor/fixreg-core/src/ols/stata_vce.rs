//! Variance estimators of the Stata layer beyond unadjusted / robust / cluster, shared by
//! [`Session::ols`](crate::Session::ols), [`Session::iv`](crate::Session::iv) and the GLM
//! estimators:
//! - reghdfe 6.13.1 `vce(dkraay [bw])` (`reghdfe_vce_dkraay`, reghdfe.mata l.5721-5859):
//!   positional periods, Bartlett weights, bandwidth = lags + 1;
//! - ivreg2's kernel-robust variances (livreg2 `m_omega`, `m_calckw`, `s_vkernel`; ivreghdfe
//!   `ivparse` and `s_abw`): AC, HAC, Driscoll–Kraay (cluster on time + kernel) and Thompson
//!   (cluster on panel and time + kernel), calendar lags on the tsset time (step tdelta, within
//!   the panel when xtset), `psd0`/`psda`.
//!
//! Meats are un-normalized sums ("N x m_omega"), in the convention of `vcov::robust_meat`:
//! the callers' small-sample factors divide by N where the reference does.

use crate::api::{Bandwidth, KernelVce, Psd, WeightKind};
use crate::error::RfError;
use crate::hac::{self, Kernel, Panel, PanelError};
use crate::par::Pool;
use crate::session::{ClusterDim, VceData};
use crate::vcov;

/// Scratch length kept on the stack by [`with_ez`].
const STACK_EZ: usize = 128;

/// Calls `f` with the `n` values written by `fill` (on the stack when they fit).
#[inline]
fn with_ez<R>(n: usize, fill: impl FnOnce(&mut [f64]) -> f64, f: impl FnOnce(&[f64], f64) -> R) -> R {
    if n <= STACK_EZ {
        let mut buf = [0.0f64; STACK_EZ];
        let s = fill(&mut buf[..n]);
        f(&buf[..n], s)
    } else {
        let mut buf = vec![0.0; n];
        let s = fill(&mut buf);
        f(&buf, s)
    }
}

/// a = e (x) z (index c*l + k) for the [e, z] values `ez` (`me` residual combinations).
#[inline]
fn kron_row(ez: &[f64], me: usize, a: &mut [f64]) {
    let (e, z) = ez.split_at(me);
    let l = z.len();
    for (c, &ec) in e.iter().enumerate() {
        for (k, &zk) in z.iter().enumerate() {
            a[c * l + k] = ec * zk;
        }
    }
}

/// kron(a, b) of row-major square matrices (p x p and q x q).
fn kron(a: &[f64], p: usize, b: &[f64], q: usize) -> Vec<f64> {
    let d = p * q;
    let mut out = vec![0.0; d * d];
    for i in 0..p {
        for j in 0..p {
            let x = a[i * p + j];
            for k in 0..q {
                for l in 0..q {
                    out[(i * q + k) * d + j * q + l] = x * b[k * q + l];
                }
            }
        }
    }
    out
}

/// Block [r0..r0+p) x [r0..r0+p) of an m x m matrix.
fn block(m_: &[f64], m: usize, r0: usize, p: usize) -> Vec<f64> {
    (0..p * p).map(|ab| m_[(r0 + ab / p) * m + r0 + ab % p]).collect()
}

/// ivreg2 `psd0` / `psda` on a symmetric matrix (Mata `_makesymmetric` copies the lower
/// triangle, then negative eigenvalues become 0 or their absolute value).
pub(crate) fn apply_psd(s: &mut [f64], k: usize, psd: Psd) {
    if psd == Psd::None || k == 0 {
        return;
    }
    for i in 0..k {
        for j in i + 1..k {
            s[i * k + j] = s[j * k + i];
        }
    }
    let (lam, u) = vcov::sym_eigen(s, k);
    let lam: Vec<f64> = lam.iter().map(|&l| if psd == Psd::Abs { l.abs() } else { l.max(0.0) }).collect();
    s.iter_mut().for_each(|x| *x = 0.0);
    for (e, &l) in lam.iter().enumerate() {
        if l == 0.0 {
            continue;
        }
        for i in 0..k {
            let ui = u[i * k + e] * l;
            for j in 0..k {
                s[i * k + j] += ui * u[j * k + e];
            }
        }
    }
    for i in 0..k {
        for j in i + 1..k {
            s[i * k + j] = s[j * k + i];
        }
    }
}

// ---------------------------------------------------------------------------------------------
// reghdfe Driscoll–Kraay

/// reghdfe `reghdfe_vce_dkraay` meat on the dense time codes (positional periods, gaps
/// ignored): h_t = sum_{i in t} s_i a_i, M = sum_t h_t h_t' + sum_{j=1}^{L} (1 - j/(L+1))
/// (Omega_j + Omega_j'), L = bw - 1 (default bw `floor(4(T/100)^(2/9)) + 1`, reduced to T - 1
/// lags with reghdfe's warning). Returns (meat, bandwidth used = L + 1, notes).
pub(crate) fn dkraay_reghdfe(
    time: &ClusterDim,
    bw: Option<usize>,
    row_order: &[u32],
    m: usize,
    pool: &Pool,
    row: impl Fn(usize, &mut [f64]) -> f64 + Sync,
) -> Result<(Vec<f64>, usize, Vec<String>), RfError> {
    let t = time.g;
    let bw = bw.unwrap_or_else(|| hac::bw_reghdfe_dkraay(t));
    let mut notes = Vec::new();
    let mut lags = bw.saturating_sub(1);
    if bw == 0 {
        notes.push("Warning: bandwidth must be >= 1; setting to 1 (0 lags)".to_string());
    }
    if lags >= t {
        notes.push(format!("Warning: bandwidth {bw} too large for {t} time periods; reducing to {t}"));
        lags = t - 1;
    }
    let codes = vcov::to_row_order(&time.codes, row_order, pool)?;
    let h = hac::slot_sums(&codes, t, m, pool, row)?;
    let pos: Vec<i64> = (0..t as i64).collect();
    let c = hac::lag_cross_dense(&h, &pos, m, lags);
    let mut meat = hac::hac_combine(&c, &hac::bartlett_weights(lags), m);
    if m > 0 && h.is_empty() {
        meat = vec![0.0; m * m];
    }
    Ok((meat, lags + 1, notes))
}

// ---------------------------------------------------------------------------------------------
// ivreg2 kernels

/// m_omega branch of a kernel VCE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KernelMode {
    /// No robust, no cluster: homoskedastic autocorrelation (also `kiefer`).
    Ac,
    /// Robust, no cluster.
    Hac,
    /// Cluster on the time variable + kernel.
    DriscollKraay,
    /// Cluster on the panel and the time variable + kernel.
    Thompson,
}

/// A kernel VCE fixed on the estimation sample (row order).
pub(crate) struct KernelPlan {
    pub mode: KernelMode,
    pub kernel: Kernel,
    /// Bandwidth used (bw, kiefer's T, or the `bw(auto)` result once resolved).
    pub bw: f64,
    /// `bw(auto)` still to be resolved by [`KernelPlan::resolve_auto`].
    pub auto_pending: bool,
    /// ivreghdfe `e(bwchoice)`.
    pub bwchoice: String,
    /// Time span T = tmax - tmin + 1 (time units).
    pub span: f64,
    tmin: f64,
    tmax: f64,
    tdelta: f64,
    /// ivreg2 `psd0` / `psda` (applied by the callers on ivreg2's coordinates, [`apply_psd`]).
    pub psd: Psd,
    /// `kiefer`: ivreghdfe's ranktest calls then get no `bw()` (bw is still 0 when `bwopt` is
    /// built, ivreghdfe.ado 3920-3933), so the identification statistics are those without a
    /// kernel (iid, or robust/cluster when pweights or a cluster are given).
    pub kiefer: bool,
    /// Lag weights of lags 1..=TAU (index l-1).
    weights: Vec<f64>,
    /// Weights of ivreghdfe's ranktest calls: Bartlett at the same bw (ivreghdfe passes
    /// `bw()` but never `kernel()`, `psd0`/`psda` to ranktest: its `kernopt` local is unset).
    rank_weights: Vec<f64>,
    /// Rows by (panel, position) for within-panel lags (AC, HAC, Thompson, auto).
    panel: Option<Panel>,
    /// Row-order panel codes and their count (xtset).
    panel_codes: Option<(Vec<u32>, usize)>,
    /// Row-order period slot (calendar position) and the number of slots (DK, Thompson).
    slots: Vec<u32>,
    n_slots: usize,
    /// Distinct periods in the sample (DK cluster count).
    pub n_periods: usize,
    /// Messages ivreg2 prints from Mata.
    pub notes: Vec<String>,
}

fn code(rc: i32, msg: &str) -> RfError {
    RfError::Code(rc, msg.to_string())
}

impl KernelPlan {
    /// Validates the request against the sample and fixes the lag structure. `w_kind`: ivreg2
    /// refuses frequency weights with a kernel.
    pub(crate) fn new(kv: &KernelVce, vdata: &VceData, w_kind: WeightKind, row_order: &[u32], pool: &Pool) -> Result<KernelPlan, RfError> {
        if w_kind == WeightKind::Fweight {
            return Err(code(101, "fweights not allowed (data are -tsset-)"));
        }
        let time = vdata.time.as_deref().ok_or_else(|| RfError::Internal("kernel VCE without time values".into()))?;
        let time = vcov::to_row_order(time, row_order, pool)?;
        let tdelta = kv.time.delta;
        let pos = hac::pos_calendar(&time, tdelta)?;
        let tmin = time.iter().copied().fold(f64::INFINITY, f64::min);
        let tmax = time.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let span = tmax - tmin + 1.0;
        let panel_codes = match &vdata.panel {
            Some((c, g)) => Some((vcov::to_row_order(c, row_order, pool)?, *g)),
            None => None,
        };

        let sorted = |d: &[usize]| {
            let mut s = d.to_vec();
            s.sort_unstable();
            s.dedup();
            s
        };
        let tdim = vec![kv.time.time];
        let pdim = kv.time.panel.map(|p| vec![p]);
        let mode = match kv.cluster.as_slice() {
            [] if kv.robust => KernelMode::Hac,
            [] => KernelMode::Ac,
            [a] if sorted(a) == tdim => KernelMode::DriscollKraay,
            [_] => return Err(code(198, "Error: cluster kernel-robust requires clustering on tsset time variable.")),
            [a, b] if pdim.as_ref().is_some_and(|p| (sorted(a) == *p && sorted(b) == tdim) || (sorted(b) == *p && sorted(a) == tdim)) => {
                KernelMode::Thompson
            }
            _ => return Err(code(198, "Error: cluster kernel-robust requires clustering on tsset panel & time vars.")),
        };

        let kernel = if kv.kiefer { Kernel::Truncated } else { kv.kernel };
        let auto = !kv.kiefer && kv.bw == Bandwidth::Auto;
        let bw = if kv.kiefer {
            // ivreghdfe checks bw (still 0) against the time span before kiefer sets bw = T.
            span
        } else {
            match kv.bw {
                Bandwidth::Fixed(b) => {
                    if !(b > 0.0) {
                        return Err(code(198, "invalid bandwidth in option bw() - must be real > 0"));
                    }
                    if b > (span - 1.0) / tdelta {
                        return Err(code(198, "invalid bandwidth in option bw() - cannot exceed timespan of data"));
                    }
                    b
                }
                Bandwidth::Auto => {
                    if kv.time.panel.is_some() {
                        return Err(code(198, "Automatic bandwidth selection not available for panel data"));
                    }
                    f64::NAN
                }
            }
        };

        let need_panel = auto || matches!(mode, KernelMode::Ac | KernelMode::Hac | KernelMode::Thompson);
        let panel = if need_panel {
            let unit = panel_codes.as_ref().map(|(c, _)| c.as_slice());
            match Panel::build(unit, &pos, pool) {
                Ok(p) => Some(p),
                Err(PanelError::Duplicate) => {
                    return Err(code(451, if unit.is_some() { "repeated time values within panel" } else { "repeated time values in sample" }));
                }
                Err(PanelError::Rf(e)) => return Err(e),
            }
        } else {
            None
        };

        let n_slots = pos.iter().copied().max().map_or(0, |p| p as usize + 1);
        let mut seen = vec![false; n_slots];
        pos.iter().for_each(|&p| seen[p as usize] = true);
        let n_periods = seen.iter().filter(|s| **s).count();
        let slots: Vec<u32> = if matches!(mode, KernelMode::DriscollKraay | KernelMode::Thompson) {
            pos.iter().map(|&p| p as u32).collect()
        } else {
            Vec::new()
        };

        let mut plan = KernelPlan {
            mode,
            kernel,
            bw,
            auto_pending: auto,
            bwchoice: String::new(),
            span,
            tmin,
            tmax,
            tdelta,
            psd: kv.psd,
            kiefer: kv.kiefer,
            weights: Vec::new(),
            rank_weights: Vec::new(),
            panel,
            panel_codes,
            slots,
            n_slots,
            n_periods,
            notes: Vec::new(),
        };
        if !auto {
            plan.set_weights();
        }
        Ok(plan)
    }

    fn set_weights(&mut self) {
        self.weights = hac::ivreg2_lag_weights(self.kernel, self.bw, hac::ivreg2_spectral_span(self.tmin, self.tmax, self.tdelta));
        self.rank_weights = hac::ivreg2_lag_weights(Kernel::Bartlett, self.bw, 0);
    }

    /// ivreghdfe `abw` / `s_abw` on f_i = u_i * sum_j z_ij (row order; 2SLS residual times the
    /// row sum of the instruments, no weights), N = `nobs`.
    pub(crate) fn resolve_auto(&mut self, f: &[f64], nobs: f64, pool: &Pool) {
        if !self.auto_pending {
            return;
        }
        let p = self.panel.as_ref().expect("bw(auto) builds the time order");
        let fs: Vec<f64> = p.order().iter().map(|&i| f[i as usize]).collect();
        match hac::bw_ivreg2_auto(self.kernel, &fs, p.pos(), nobs, self.span, pool) {
            Some(bw) => {
                self.bw = bw;
                self.bwchoice = "Automatic bw selection according to Newey-West (1994)".to_string();
            }
            None => {
                let k = self.kernel.name();
                self.notes.push(format!("Error: kernel {k} not compatible with bw(auto)"));
                self.bw = 1.0;
                self.bwchoice = format!("Kernel {k} not compatible with bw(auto); bw=1 (default)");
            }
        }
        self.auto_pending = false;
        self.set_weights();
    }

    /// Number of clusters of the small-sample factor: periods (DK), min(panels, periods)
    /// (Thompson); None without a cluster.
    pub(crate) fn n_clust(&self) -> Option<f64> {
        match self.mode {
            KernelMode::DriscollKraay => Some(self.n_periods as f64),
            KernelMode::Thompson => Some(self.panel_codes.as_ref().map_or(0, |(_, g)| *g).min(self.n_periods) as f64),
            _ => None,
        }
    }

    /// Un-normalized m_omega (N x shat, (me*l)^2) of the moments e (x) z, before `psd0`/`psda`.
    /// `ez(i, buf)` writes [e_1..e_me, z_1..z_l] of row i into `buf` and returns its regression
    /// weight w_v (ivreg2 `wf*wvar`); `big_n` is ivreg2's N. `ranktest`: the Bartlett weights
    /// ivreghdfe's ranktest calls use.
    pub(crate) fn meat(&self, me: usize, l: usize, big_n: f64, ranktest: bool, pool: &Pool, ez: impl Fn(usize, &mut [f64]) -> f64 + Sync) -> Result<Vec<f64>, RfError> {
        debug_assert!(!self.auto_pending, "bw(auto) not resolved");
        let dim = me * l;
        let n = self.n_rows();
        let weights = if ranktest { &self.rank_weights } else { &self.weights };
        let tau = weights.len();
        let kron_score = |i: usize, a: &mut [f64]| -> f64 { with_ez(me + l, |b| ez(i, b), |b, w| {
            kron_row(b, me, a);
            w
        }) };
        let hac_panel = || -> Result<Vec<f64>, RfError> {
            let p = self.panel.as_ref().expect("panel built for within-panel lags");
            let c = hac::lag_cross(p, tau, dim, pool, kron_score)?;
            Ok(hac::hac_combine(&c, weights, dim))
        };
        let dk = || -> Result<Vec<f64>, RfError> {
            let h = hac::slot_sums(&self.slots, self.n_slots, dim, pool, kron_score)?;
            if h.is_empty() {
                return Ok(vec![0.0; dim * dim]);
            }
            let pos: Vec<i64> = (0..self.n_slots as i64).collect();
            let c = hac::lag_cross_dense(&h, &pos, dim, tau);
            Ok(hac::hac_combine(&c, weights, dim))
        };
        let s = match self.mode {
            KernelMode::Hac => hac_panel()?,
            KernelMode::DriscollKraay => dk()?,
            KernelMode::Thompson => {
                let (codes, g) = self.panel_codes.as_ref().expect("Thompson needs the panel");
                let s1 = vcov::cluster_meat(codes, *g, dim, pool, &vcov::ByRow(kron_score))?;
                let s2 = dk()?;
                let s3 = hac_panel()?;
                s1.iter().zip(&s2).zip(&s3).map(|((a, b), c)| a + b - c).collect()
            }
            KernelMode::Ac => {
                // sigma2 # ZZ + sum_tau kw (sigmahat_tau # ZZ_tau + transpose), with
                // sigma2 = e'We/N and sigmahat_tau = sum of lagged pairs w_t w_s e_t e_s'/N.
                let ml = me + l;
                let base = vcov::robust_meat(n, ml, pool, |i, a| ez(i, a));
                let mut s = kron(&block(&base, ml, 0, me).iter().map(|v| v / big_n).collect::<Vec<_>>(), me, &block(&base, ml, me, l), l);
                let p = self.panel.as_ref().expect("panel built for within-panel lags");
                let c = hac::lag_cross(p, tau, ml, pool, |i, a| ez(i, a))?;
                for (ct, &kw) in c.iter().skip(1).zip(weights) {
                    if kw == 0.0 {
                        continue;
                    }
                    let see: Vec<f64> = (0..me * me).map(|ab| ct[(ab / me) * ml + ab % me] / big_n).collect();
                    let szz: Vec<f64> = (0..l * l).map(|ab| ct[(me + ab / l) * ml + me + ab % l]).collect();
                    let g = kron(&see, me, &szz, l);
                    for a in 0..dim {
                        for b in 0..dim {
                            s[a * dim + b] += kw * (g[a * dim + b] + g[b * dim + a]);
                        }
                    }
                }
                s
            }
        };
        Ok(s)
    }

    fn n_rows(&self) -> usize {
        self.panel.as_ref().map_or(self.slots.len(), Panel::n)
    }
}
