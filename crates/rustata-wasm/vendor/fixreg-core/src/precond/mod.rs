//! Block-Jacobi preconditioner over the reduced system S (plan D5): an exact dense factor of
//! the small super-block, and per large block either Jacobi or (after escalation) an exact
//! sparse Cholesky or an approximate Cholesky of the block Laplacian. Alternatively a single
//! exact sparse Cholesky of the joint S over all blocks (cross-block coupling included), which
//! replaces the block-Jacobi preconditioner entirely.

pub mod approx_chol;
pub mod dense;
pub mod jacobi;
pub mod sparse_chol;

use std::ops::Range;

use faer::Mat;
use rayon::prelude::*;

use crate::absorber::Part;
use crate::par::{Pool, held};
use crate::structure::Structure;

/// Right-hand-side columns per sparse-Cholesky solve task. Fixed (not derived from the thread
/// count) so that every column is solved with the same grouping at any thread count (D3).
pub const SOLVE_COLS: usize = 4;

/// The columns that one call of an exact factor solves together.
///
/// The last bits of a solution may depend on how many columns its call has, and on its place among
/// them: that is up to faer. So a column is only the same in two regressions when it had the same
/// kind of call and the same place in both ([`alike`]).
pub struct Call {
    pub cols: Vec<usize>,
    /// Whether the result counts. It does not where a column only takes the place of another one.
    pub counts: Vec<bool>,
}

impl Call {
    /// (Column of the solution, column of the block) for those that count.
    pub fn results(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.cols.iter().zip(&self.counts).enumerate().filter(|(_, (_, counts))| **counts).map(|(j, (&c, _))| (j, c))
    }
}

/// The calls for the columns of a block.
pub struct Calls {
    /// For a dense factor.
    pub dense: Vec<Call>,
    /// Whether those have one column each, with copies of itself beside it. Its solution then depends
    /// on no other column. Otherwise one call has all columns, which is faster.
    pub alone: bool,
    /// For a sparse factor: groups of [`SOLVE_COLS`] columns of the regression, and one with what is
    /// left. In the place of a column that is not in the block there is another one.
    pub sparse: Vec<Call>,
}

impl Calls {
    /// `alone`: see [`Calls::alone`].
    pub fn new(Part { places, of, .. }: &Part, alone: bool) -> Calls {
        let of = *of;
        let call = |range: Range<usize>| -> Call {
            let found = range.map(|p| places.binary_search(&p));
            let (cols, counts) = found.map(|j| (j.unwrap_or_else(|j| j.min(places.len().saturating_sub(1))), j.is_ok())).unzip();
            Call { cols, counts }
        };
        let some = |c: &Call| c.counts.contains(&true);
        let dense = if alone && of > 1 {
            let first_counts: Vec<bool> = (0..SOLVE_COLS).map(|copy| copy == 0).collect();
            (0..places.len()).map(|j| Call { cols: vec![j; SOLVE_COLS], counts: first_counts.clone() }).collect()
        } else {
            Some(call(0..of)).filter(some).into_iter().collect()
        };
        let sparse = (0..of).step_by(SOLVE_COLS).map(|first| call(first..of.min(first + SOLVE_COLS))).filter(some).collect();
        Calls { dense, alone, sparse }
    }

    /// What a solve with these calls and the factor uses.
    pub fn used(&self, factor: &dense::Dense) -> Used {
        let dense = !factor.is_sparse();
        Used { alone: dense && self.alone, together: dense && !self.alone, sparse: !dense }
    }
}

/// By how much [`Calls::alone`] is slower than one call for all: nanoseconds per column, for a factor
/// of `k` coordinates. Measured for 10 to 1000 of them and 2 to 40 columns.
pub fn price_of_alone(k: usize) -> f64 {
    let k = k as f64;
    k * (40.0 + 0.17 * k)
}

/// What a solve has used so far, for [`alike`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Used {
    /// A dense factor with [`Calls::alone`], or with one call for all columns.
    pub alone: bool,
    pub together: bool,
    pub sparse: bool,
}

impl Used {
    pub fn and(self, other: Used) -> Used {
        Used { alone: self.alone || other.alone, together: self.together || other.together, sparse: self.sparse || other.sparse }
    }
}

/// Place `at` among the `of` columns of a regression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    pub at: usize,
    pub of: usize,
}

/// Whether the factors that were used see no difference between a column at the one place and at
/// the other: its calls have as many columns, and it has the same place in them. So whatever faer
/// makes of these two, it makes the same of both. (That the numbers in the other columns of a call
/// do not matter is the only thing left to it, and not with [`Used::alone`].)
pub fn alike(used: Used, a: Place, b: Place) -> bool {
    let group = |p: Place| {
        let first = p.at / SOLVE_COLS * SOLVE_COLS;
        (p.at - first, (p.of - first).min(SOLVE_COLS))
    };
    (!used.alone || (a.of == 1) == (b.of == 1)) && (!used.sparse || group(a) == group(b)) && (!used.together || a == b)
}

/// The solve tasks for the factored blocks among `large`: (block, columns). Sparse-Cholesky blocks
/// (`kind` is `Some(true)`) in the groups of `calls`, approximate-Cholesky blocks one column each.
pub fn solve_tasks<'c, T>(large: &[T], w: usize, calls: &'c Calls, kind: impl Fn(&T) -> Option<bool>) -> Vec<(usize, SolveCols<'c>)> {
    let mut tasks = Vec::new();
    for (b, bp) in large.iter().enumerate() {
        match kind(bp) {
            Some(true) => tasks.extend(calls.sparse.iter().map(|c| (b, SolveCols::Call(c)))),
            Some(false) => tasks.extend((0..w).map(|c| (b, SolveCols::One(c)))),
            None => {}
        }
    }
    tasks
}

pub enum SolveCols<'c> {
    Call(&'c Call),
    One(usize),
}

/// Preconditioner of one large block.
pub enum BlockPrecond {
    Jacobi,
    /// `rebuild`: estimated cost of assembling and factoring the block again for new weights
    /// (single-thread seconds of the solver's deterministic cost model).
    SparseChol { keep: Vec<u32>, f: Box<sparse_chol::SparseChol>, rebuild: f64 },
    ApproxChol { keep: Vec<u32>, f: Box<approx_chol::ApproxChol> },
}

impl BlockPrecond {
    pub fn name(&self) -> &'static str {
        match self {
            BlockPrecond::Jacobi => "jacobi",
            BlockPrecond::SparseChol { .. } => "sparse-chol",
            BlockPrecond::ApproxChol { .. } => "approx-chol",
        }
    }

    pub fn bytes(&self) -> usize {
        match self {
            BlockPrecond::Jacobi => 0,
            BlockPrecond::SparseChol { keep, f, .. } => held(keep) + f.bytes(),
            BlockPrecond::ApproxChol { keep, f } => held(keep) + f.bytes(),
        }
    }
}

/// Exact sparse Cholesky of the joint S over the kept (non-redundant) coordinates of all blocks.
pub struct Joint {
    /// Kept global coordinates (ascending).
    pub keep: Vec<u32>,
    pub f: Box<sparse_chol::SparseChol>,
}

impl Joint {
    pub fn bytes(&self) -> usize {
        held(&self.keep) + self.f.bytes()
    }
}

pub struct Precond {
    pub small: Option<dense::Dense>,
    /// 1/diag(S) (0 for redundant coordinates); used by Jacobi blocks.
    pub inv_diag: Vec<f64>,
    /// One entry per large block (blocks `ns..nb` of the structure).
    pub large: Vec<BlockPrecond>,
    /// When set, M = the joint factor (the block preconditioners are unused).
    pub joint: Option<Joint>,
}

impl Precond {
    /// z = M^-1 r for row-major m x w blocks.
    pub fn apply(&self, st: &Structure, r: &[f64], z: &mut [f64], w: usize, calls: &Calls, pool: &Pool) {
        if let Some(j) = &self.joint {
            apply_joint(j, r, z, w, calls, pool);
            return;
        }
        let has_jacobi_large = self.large.iter().any(|bp| matches!(bp, BlockPrecond::Jacobi));
        if let Some(d) = &self.small {
            if has_jacobi_large {
                let ms = st.m_small;
                jacobi::apply(&self.inv_diag[ms..], &r[ms * w..], &mut z[ms * w..], w, pool);
            }
            d.apply(r, z, st.m_small, w, calls, pool);
        } else if has_jacobi_large || st.m_small > 0 {
            jacobi::apply(&self.inv_diag, r, z, w, pool);
        }
        let ns = st.blocks.iter().filter(|b| b.small).count();
        // The factored blocks are independent: every (block, column group) is solved
        // sequentially in its own task, and the tasks run concurrently.
        let tasks = solve_tasks(&self.large, w, calls, |bp| match bp {
            BlockPrecond::Jacobi => None,
            BlockPrecond::SparseChol { .. } => Some(true),
            BlockPrecond::ApproxChol { .. } => Some(false),
        });
        if tasks.is_empty() {
            return;
        }
        enum TaskSol {
            Mat(Mat<f64>),
            Col(Vec<f64>),
        }
        let solve_one = |(b, cols): &(usize, SolveCols)| {
            let off = st.blocks[ns + *b].off;
            match (&self.large[*b], cols) {
                (BlockPrecond::SparseChol { keep, f, .. }, SolveCols::Call(call)) => {
                    let mut rhs = Mat::<f64>::from_fn(keep.len(), call.cols.len(), |i, j| r[(off + keep[i] as usize) * w + call.cols[j]]);
                    f.solve(&mut rhs);
                    TaskSol::Mat(rhs)
                }
                (BlockPrecond::ApproxChol { keep, f }, SolveCols::One(c)) => {
                    let mut col: Vec<f64> = keep.iter().map(|&k| r[(off + k as usize) * w + c]).collect();
                    f.solve_col(&mut col);
                    TaskSol::Col(col)
                }
                _ => unreachable!("Jacobi blocks have no solve task"),
            }
        };
        let sols: Vec<TaskSol> = if tasks.len() <= 1 || pool.threads() <= 1 {
            tasks.iter().map(solve_one).collect()
        } else {
            pool.install(|| tasks.par_iter().map(solve_one).collect())
        };
        for (b, bp) in self.large.iter().enumerate() {
            let (BlockPrecond::SparseChol { keep, .. } | BlockPrecond::ApproxChol { keep, .. }) = bp else { continue };
            let blk = &st.blocks[ns + b];
            if keep.len() < blk.g {
                z[blk.off * w..(blk.off + blk.g) * w].fill(0.0);
            }
        }
        for ((b, cols), sol) in tasks.iter().zip(&sols) {
            let keep = match &self.large[*b] {
                BlockPrecond::SparseChol { keep, .. } | BlockPrecond::ApproxChol { keep, .. } => keep,
                BlockPrecond::Jacobi => unreachable!("Jacobi blocks have no solve task"),
            };
            let off = st.blocks[ns + b].off;
            let mut put = |c: usize, col: &[f64]| {
                for (&k, &v) in keep.iter().zip(col) {
                    z[(off + k as usize) * w + c] = v;
                }
            };
            match (sol, cols) {
                (TaskSol::Mat(rhs), SolveCols::Call(call)) => call.results().for_each(|(j, c)| put(c, rhs.col_as_slice(j))),
                (TaskSol::Col(col), SolveCols::One(c)) => put(*c, col),
                _ => unreachable!("a block has one kind of task"),
            }
        }
    }
}

/// z = joint^-1 r on the kept coordinates (redundant ones get 0). Column groups of
/// [`SOLVE_COLS`] are solved sequentially in concurrent tasks (thread-count invariant).
fn apply_joint(j: &Joint, r: &[f64], z: &mut [f64], w: usize, calls: &Calls, pool: &Pool) {
    let keep = &j.keep;
    let groups = &calls.sparse;
    let solve_group = |call: &Call| {
        let mut rhs = Mat::<f64>::from_fn(keep.len(), call.cols.len(), |i, jj| r[keep[i] as usize * w + call.cols[jj]]);
        j.f.solve(&mut rhs);
        rhs
    };
    let sols: Vec<Mat<f64>> = if groups.len() <= 1 || pool.threads() <= 1 {
        groups.iter().map(solve_group).collect()
    } else {
        pool.install(|| groups.par_iter().map(solve_group).collect())
    };
    if keep.len() * w < z.len() {
        z.fill(0.0);
    }
    for (call, sol) in groups.iter().zip(&sols) {
        for (jj, c) in call.results() {
            let col = sol.col_as_slice(jj);
            for (&k, &v) in keep.iter().zip(col) {
                z[k as usize * w + c] = v;
            }
        }
    }
}
