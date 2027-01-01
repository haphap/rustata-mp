//! Clean-room, pure-Rust Mata for Rustata.
//!
//! Dependency direction is strictly `rustata-kernel -> rustata-mata`: this crate never depends
//! on the kernel. The kernel implements [`MataHost`] for its `StataSession`, and the Mata VM
//! reaches the live Stata session (dataset, matrices, scalars, macros, re-entrant `stata()`)
//! only through short-lived calls on that trait, never through long-lived Rust borrows.
//!
//! Module map (Spec W3):
//!
//! - [`value`]: the Mata value model: tagged-missing reals, complex and string cells,
//!   shape-checked matrices (including `0×n`, `m×0`, and `0×0`), pointers, structs,
//!   associative arrays, dataset [`ViewHandle`]s, and the pass-by-reference [`SlotStore`].
//! - [`host`]: the [`MataHost`] bridge trait and its typed observation/variable specs.
//! - [`error`]: [`MataError`] with exact Stata return-code mapping ([`MataError::stata_rc`]).
//! - [`lexer`], [`parser`], [`ast`]: Mata source front end.
//! - [`vm`], [`linalg`], [`stdlib`]: evaluator, `faer` linear algebra, and built-in
//!   functions.

#[forbid(unsafe_code)]
mod assoc_class;
pub mod ast;
#[forbid(unsafe_code)]
pub(crate) mod bytecode;
#[forbid(unsafe_code)]
pub mod cell_rows;
mod cells;
#[forbid(unsafe_code)]
pub mod choice_sets;
#[forbid(unsafe_code)]
pub mod comparison_sums;
#[forbid(unsafe_code)]
pub mod dense;
#[forbid(unsafe_code)]
mod display;
pub(crate) mod effects;
mod eigen;
#[forbid(unsafe_code)]
pub mod elimination;
pub mod error;
mod fast_ir;
#[forbid(unsafe_code)]
pub mod fused;
pub mod host;
// The covariance matrix of proportions.
pub mod indicator_products;
#[forbid(unsafe_code)]
pub mod jacobi;
#[forbid(unsafe_code)]
pub mod lag_sums;
pub mod lexer;
#[forbid(unsafe_code)]
pub mod linalg;
#[forbid(unsafe_code)]
mod number_blocks;
#[forbid(unsafe_code)]
mod number_loops;
#[forbid(unsafe_code)]
mod number_order;
pub mod opt_core;
pub mod opt_numderiv;
#[forbid(unsafe_code)]
pub mod ordered_products;
pub mod ordered_sums;
#[forbid(unsafe_code)]
pub mod outer_sums;
#[forbid(unsafe_code)]
pub mod pair_sums;
pub mod pairwise;
#[forbid(unsafe_code)]
pub(crate) mod parallel;
pub mod parser;
#[forbid(unsafe_code)]
pub mod projections;
#[forbid(unsafe_code)]
pub mod rotations;
mod row_loops;
#[forbid(unsafe_code)]
pub(crate) mod scratch_pool;
#[forbid(unsafe_code)]
mod shortcuts;
#[forbid(unsafe_code)]
mod simd_kernels;
pub mod sort_order;
mod sorted_rows;
pub mod stdlib;
#[forbid(unsafe_code)]
pub mod tiled_sums;
#[forbid(unsafe_code)]
mod tiny_linalg;
#[forbid(unsafe_code)]
pub mod triangles;
pub mod value;
#[forbid(unsafe_code)]
pub mod vectors;
pub mod vm;
#[forbid(unsafe_code)]
pub mod vmath;
#[forbid(unsafe_code)]
pub mod wide;
#[forbid(unsafe_code)]
pub mod within;

pub use error::{MataError, MataResult};
pub use host::{
    AddVarType, ExecStataOptions, MataHost, MatrixStripe, ObsSpec, SelectVar, TimerOp, VarRef,
    VarSpec,
};
pub use value::{
    AssocArray, AssocKey, AssocKeyAtom, AssocKeyType, ComplexMatrix, MAX_MATA_DOUBLE, MataComplex,
    MataPointer, MataReal, MataString, MataStruct, MataValue, Matrix, MissingState, MissingTag,
    PathStep, PointerMatrix, RealMatrix, RealMatrixBuilder, SlotStore, StringMatrix, StructLayout,
    StructMatrix, VarSlotId, ViewHandle, ViewKind, ViewRows, ViewVirtualAtom, ViewVirtualCol,
};
pub use vm::{MataEngineMode, MataExecCounters};
