//! The boundary between the FE solver and the estimators (plan sec. 1.1b).
//!
//! An [`Absorber`] projects the absorbed fixed effects out of row-major column blocks:
//! v~ = v - D(D'WD)^+ D'Wv for every column v. Rows are always in [`Absorber::row_order`]
//! (the solver's preferred observation order); estimators never see the internal layout.
//!
//! With no absorb terms (`noabsorb`) the absorber projects out the constant.
//!
//! Implementations: `solve::FeSolver` (fast, plan D5) and [`crate::reference::DenseAbsorber`]
//! (explicit dummies, the test oracle). Any change here updates both.

use crate::api::Ctx;
use crate::cg::Trail;
use crate::error::RfError;
use crate::par::Pool;

/// Options for one [`Absorber::residualize`] call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolveOpts {
    /// Relative W-norm accuracy of each residualized column.
    pub tol: f64,
    pub maxiter: usize,
    /// Return the FE coefficients (needed for d and savefe).
    pub want_coefs: bool,
}

#[derive(Clone, Debug)]
pub struct SolveInfo {
    /// Solver iterations (closed-form cases report 1, as reghdfe `e(ic)`).
    pub iterations: usize,
    /// The preconditioner was escalated during this solve.
    pub escalated: bool,
    /// FE coefficients of every column, when requested (also usable as the next warm start).
    pub coefs: Option<FeCoefs>,
    /// The reduced system was solved by a direct factorization or in closed form (residuals
    /// exact up to rounding), not to the iterative tolerance.
    pub exact: bool,
}

/// FE coefficients for R columns, in absorber-specific coordinates (`p` rows, row-major p x R).
#[derive(Clone, Debug, PartialEq)]
pub struct FeCoefs {
    pub p: usize,
    pub r: usize,
    pub data: Vec<f64>,
}

impl FeCoefs {
    /// Column `j` as a vector of length `p`.
    pub fn col(&self, j: usize) -> Vec<f64> {
        assert!(j < self.r);
        (0..self.p).map(|i| self.data[i * self.r + j]).collect()
    }

    /// The single column sum_j c_j*col_j (e.g. alpha_y - sum beta_j alpha_xj with c = [1, -beta...]).
    pub fn combine(&self, c: &[f64]) -> FeCoefs {
        assert_eq!(c.len(), self.r, "combine: one weight per column");
        let data = self.data.chunks_exact(self.r).map(|row| row.iter().zip(c).map(|(a, b)| a * b).sum()).collect();
        FeCoefs { p: self.p, r: 1, data }
    }
}

/// The columns of a solve that is a part of the solve for `of` columns: their places there, in
/// ascending order.
#[derive(Clone, Debug)]
pub struct Part {
    pub places: Vec<usize>,
    pub of: usize,
    /// Whether the columns are also for regressions with other ones beside them. Where that is cheap,
    /// each of them is then solved by itself ([`crate::precond::Calls::alone`]).
    pub shared: bool,
}

impl Part {
    /// All `r` columns of a solve that has nothing to do with any other one.
    pub fn all(r: usize) -> Part {
        Part { places: (0..r).collect(), of: r, shared: false }
    }
}

/// How a solve comes to its columns, which decides whether it can go without those that are known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// It has a closed form, or an exact factor before its first step. No column has any influence
    /// on another one, and neither the tolerance nor the most iterations have any.
    Direct,
    /// By iterations. One column can decide for all when a better preconditioner is built.
    Iterates,
    /// Always to be solved as a whole.
    Whole,
}

/// How the sums over the rows are split: into which kind of tasks, and where the first one ends.
pub type Split = (bool, u32);

pub trait Absorber: Send {
    /// Number of rows (kept observations).
    fn n(&self) -> usize;

    /// Kept-observation index of each row. Every block passed to [`Absorber::residualize`] uses this order.
    fn row_order(&self) -> &[u32];

    /// Current weights in row order (`None` = all ones).
    fn weights(&self) -> Option<&[f64]>;

    /// Replaces the weights (row order, strictly positive). GLM calls this every IRLS iteration;
    /// the structure is reused and only weight-dependent quantities are refreshed. The values
    /// are copied into the previous weight buffer when it has the same length (no allocation).
    fn set_weights(&mut self, w: Option<&[f64]>, pool: &Pool, ctx: &Ctx) -> Result<(), RfError>;

    /// Residualizes the N x R row-major block `z` in place. `warm` (same R) seeds the solver.
    fn residualize(
        &mut self,
        z: &mut [f64],
        r: usize,
        o: &SolveOpts,
        warm: Option<&FeCoefs>,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<SolveInfo, RfError>;

    /// The kind of a solve for `r` columns without a warm start. To be asked before the solve, and
    /// right after [`Absorber::start_over`] or the build.
    fn kind(&self, r: usize) -> Kind;

    /// The split of the sums in a solve for `r` columns. It shows in the last bits of the columns.
    fn split(&self, r: usize) -> Split;

    /// [`Absorber::residualize`] for a part of the columns, with the bits that they have in the
    /// whole solve, whose kind must not be [`Kind::Whole`] unless the part is all of it. `others`:
    /// the trails of the columns that are not in the part. The result has those of the part, or
    /// none when one of the others would have gone another way in the whole solve: then `z` is of
    /// no use, and the whole has to be solved.
    fn residualize_part(
        &mut self,
        z: &mut [f64],
        part: &Part,
        others: &[&Trail],
        o: &SolveOpts,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<(SolveInfo, Option<Vec<Trail>>), RfError>;

    /// Back to the state right after the build: the next [`Absorber::residualize`] takes every
    /// decision as a new solver would, so it gives the same bits. Factors that are finished stay at
    /// hand, and are taken instead of being computed again when the solve asks for them.
    fn start_over(&mut self);

    /// Bytes held between two solves, without those of a warm start.
    fn bytes(&self) -> usize;

    /// FE fit of coefficient column `col`, per row (row order).
    fn fit_rows(&self, c: &FeCoefs, col: usize, pool: &Pool) -> Vec<f64>;

    /// Values of coefficient column `col` per session term and slot: for each term in absorb
    /// order, the intercept slot (if any) then one slot per slope, each with G_q level values.
    /// Normalized: every intercept-only term except FE1 has weighted (current weights) mean 0 over
    /// the rows, and FE1 absorbs the shift. FE1 is the intercept-only term with the most levels
    /// (first such term on ties); without one, no normalization is applied.
    fn term_values(&self, c: &FeCoefs, col: usize) -> Vec<Vec<f64>>;
}

/// Index of FE1 among `terms`: the intercept-only term (no slopes) with the most levels, first on ties.
pub fn fe1_index(terms: &[crate::session::Term]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (q, t) in terms.iter().enumerate() {
        if t.intercept && t.slopes.is_empty() && best.is_none_or(|b| t.g > terms[b].g) {
            best = Some(q);
        }
    }
    best
}
