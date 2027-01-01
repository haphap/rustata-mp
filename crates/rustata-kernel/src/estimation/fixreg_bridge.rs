//! Shared bridge between Rustata's [`StataDataset`]/[`FittedDesignSpec`]/[`SampleIndexMap`]
//! and `fixreg-core`'s Stata-oriented [`fixreg_core::Session`] API.

use std::borrow::Cow;

use faer::Mat;
use fixreg_core::api::{Ctx, FactorValues, RfError, WeightKind as FrWeightKind};

use crate::dataset::{ColumnData, StataDataset, StrLValue};
use crate::estimation::factor::{FittedDesignSpec, borrow_finite_column};
use crate::estimation::product_factor::{doubt, has_used_blocks, is_in_doubt};
use crate::estimation::result::{AbsorbedFeEstimate, GroupEffects};
use crate::estimation::sample::WeightKind;
use crate::session::{CancelToken, SessionError, StataSession};

/// Zero-copy or owned backing storage for a [`fixreg_core::FactorValues`] slice.
#[derive(Debug, Clone)]
pub enum BorrowedFactorValues<'a> {
    Num(Cow<'a, [f64]>),
    Str { bytes: Vec<u8>, offsets: Vec<u32> },
}

impl BorrowedFactorValues<'_> {
    #[must_use]
    pub fn as_factor_values(&self) -> FactorValues<'_> {
        match self {
            Self::Num(v) => FactorValues::Num(v.as_ref()),
            Self::Str { bytes, offsets } => FactorValues::Str {
                bytes: bytes.as_slice(),
                offsets: offsets.as_slice(),
            },
        }
    }
}

/// Owned backing storage for a [`fixreg_core::FactorValues`] slice.
#[derive(Debug, Clone)]
pub enum OwnedFactorValues {
    Num(Vec<f64>),
    Str { bytes: Vec<u8>, offsets: Vec<u32> },
}

impl OwnedFactorValues {
    #[must_use]
    pub fn as_factor_values(&self) -> FactorValues<'_> {
        match self {
            Self::Num(v) => FactorValues::Num(v.as_slice()),
            Self::Str { bytes, offsets } => FactorValues::Str {
                bytes: bytes.as_slice(),
                offsets: offsets.as_slice(),
            },
        }
    }
}

#[inline]
pub(crate) fn is_identity_rows(kept_rows: &[usize], n_obs: usize) -> bool {
    kept_rows.len() == n_obs && kept_rows.iter().enumerate().all(|(i, &r)| r == i)
}

/// Extract a numeric or string variable over `kept_rows` into [`BorrowedFactorValues`] for
/// `fixreg-core`, borrowing missing-free `ColumnData::Double` slices zero-copy when `kept_rows`
/// is the exact identity `0..n_obs` and dispatching once per column type otherwise.
pub fn extract_factor_values_borrowed<'a>(
    dataset: &'a StataDataset,
    var_name: &str,
    kept_rows: &[usize],
) -> Result<BorrowedFactorValues<'a>, SessionError> {
    let var = dataset
        .variable(var_name)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {var_name} not found")))?;
    let all_rows = is_identity_rows(kept_rows, dataset.n_obs());

    if var.storage_type().is_numeric() {
        let cow =
            borrow_finite_column(var.data(), kept_rows, all_rows, var_name).map_err(|_| {
                SessionError::runtime(
                    198,
                    format!("missing value encountered in factor/cluster variable {var_name}"),
                )
            })?;
        Ok(BorrowedFactorValues::Num(cow))
    } else {
        let mut bytes = Vec::new();
        let mut offsets = Vec::with_capacity(kept_rows.len() + 1);
        offsets.push(0u32);
        match var.data() {
            ColumnData::Str(col) => {
                if all_rows {
                    for b in col.iter() {
                        bytes.extend_from_slice(b);
                        let next_off = u32::try_from(bytes.len()).map_err(|_| {
                            SessionError::runtime(
                                198,
                                format!("string factor {var_name} exceeds 4GiB"),
                            )
                        })?;
                        offsets.push(next_off);
                    }
                } else {
                    for &row in kept_rows {
                        if row >= col.len() {
                            return Err(SessionError::runtime(
                                198,
                                format!("row index {row} out of range for variable {var_name}"),
                            ));
                        }
                        bytes.extend_from_slice(col.bytes_at(row));
                        let next_off = u32::try_from(bytes.len()).map_err(|_| {
                            SessionError::runtime(
                                198,
                                format!("string factor {var_name} exceeds 4GiB"),
                            )
                        })?;
                        offsets.push(next_off);
                    }
                }
            }
            ColumnData::StrL(col) => {
                for &row in kept_rows {
                    let Some(cell) = col.get(row) else {
                        return Err(SessionError::runtime(
                            198,
                            format!("row index {row} out of range for variable {var_name}"),
                        ));
                    };
                    let slice = match cell {
                        StrLValue::Text(s) => s.as_bytes(),
                        StrLValue::Binary(b) => b.as_slice(),
                    };
                    bytes.extend_from_slice(slice);
                    let next_off = u32::try_from(bytes.len()).map_err(|_| {
                        SessionError::runtime(198, format!("string factor {var_name} exceeds 4GiB"))
                    })?;
                    offsets.push(next_off);
                }
            }
            _ => unreachable!("string storage type checked above"),
        }
        Ok(BorrowedFactorValues::Str { bytes, offsets })
    }
}

/// Extract a numeric or string variable over `kept_rows` into [`OwnedFactorValues`] for `fixreg-core`.
pub fn extract_factor_values(
    dataset: &StataDataset,
    var_name: &str,
    kept_rows: &[usize],
) -> Result<OwnedFactorValues, SessionError> {
    match extract_factor_values_borrowed(dataset, var_name, kept_rows)? {
        BorrowedFactorValues::Num(c) => Ok(OwnedFactorValues::Num(c.into_owned())),
        BorrowedFactorValues::Str { bytes, offsets } => {
            Ok(OwnedFactorValues::Str { bytes, offsets })
        }
    }
}

/// Borrow a strictly numeric variable over `kept_rows` zero-copy when `all_rows` holds on a
/// missing-free `Double` column, falling back to a single-dispatch owned `Vec<f64>`.
pub fn extract_numeric_cow<'a>(
    dataset: &'a StataDataset,
    var_name: &str,
    kept_rows: &[usize],
) -> Result<Cow<'a, [f64]>, SessionError> {
    let var = dataset
        .variable(var_name)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {var_name} not found")))?;
    if !var.storage_type().is_numeric() {
        return Err(SessionError::type_mismatch(format!(
            "variable {var_name} is string; numeric variable required"
        )));
    }
    let all_rows = is_identity_rows(kept_rows, dataset.n_obs());
    borrow_finite_column(var.data(), kept_rows, all_rows, var_name).map_err(|_| {
        SessionError::runtime(
            198,
            format!("missing value encountered in numeric variable {var_name}"),
        )
    })
}

/// Extract a strictly numeric variable over `kept_rows` as `Vec<f64>` with a single outer type dispatch.
pub fn extract_numeric_vec(
    dataset: &StataDataset,
    var_name: &str,
    kept_rows: &[usize],
) -> Result<Vec<f64>, SessionError> {
    extract_numeric_cow(dataset, var_name, kept_rows).map(Cow::into_owned)
}

#[must_use]
pub fn to_fixreg_weight_kind(kind: Option<WeightKind>) -> FrWeightKind {
    match kind {
        None => FrWeightKind::None,
        Some(WeightKind::Frequency) => FrWeightKind::Fweight,
        Some(WeightKind::Analytic) => FrWeightKind::Aweight,
        Some(WeightKind::Probability) => FrWeightKind::Pweight,
        Some(WeightKind::Importance) => FrWeightKind::None,
    }
}

/// Map a `fixreg-core` [`RfError`] to a Rustata [`SessionError`] with faithful Stata `_rc`.
#[must_use]
pub fn map_fixreg_error(err: RfError) -> SessionError {
    match err {
        RfError::Interrupted => SessionError::interrupted(),
        other => SessionError::runtime(other.rc(), other.to_string()),
    }
}

fn discard_log(_: &str) {}

/// `fixreg-core` solver context whose `interrupt` polls `cancel` (the session's
/// [`CancelToken`]): a cancellation aborts the solver between kernels and iterations with
/// [`RfError::Interrupted`], reported as [`SessionError::interrupted`] (`_rc = 1`).
///
/// A fit on a thread of a pool, such as a repetition, starts no threads of its own: the others
/// are busy with the other fits.
#[must_use]
pub fn make_ctx(cancel: &CancelToken, threads: usize) -> Ctx<'_> {
    #[cfg(not(target_arch = "wasm32"))]
    let threads = match rayon::current_thread_index() {
        Some(_) => 1,
        None => threads,
    };
    Ctx {
        threads,
        verbose: 0,
        interrupt: cancel.as_poll(),
        log: &discard_log,
    }
}

/// Run an estimation command so that a cancellation (`_rc = 1`) leaves the active estimation
/// results exactly as they were before the command started (`e()`, `e(sample)`, identity, and
/// `test` constraints), including for commands that clear `e()` on entry the way Stata does.
pub fn with_interrupt_rollback<T>(
    session: &mut StataSession,
    run: impl FnOnce(&mut StataSession) -> Result<T, SessionError>,
) -> Result<T, SessionError> {
    let snapshot = session.estimation_snapshot();
    let result = run(session);
    if let Err(err) = &result
        && (err.is_interrupted() || is_in_doubt())
    {
        session.restore_estimation_snapshot(snapshot);
    }
    result
}

/// Embed `fixreg-core`'s active-column `b` and `V` back into Rustata's full factor-expanded
/// [`FittedDesignSpec`], marking absorbed (`status == 2`) and collinear (`status == 3`)
/// predictors with Stata `o.` stripes and placing exact `0.0` entries in omitted slots.
///
/// `active_x_full_indices` holds the full-spec indices of the `nx` non-constant columns passed
/// to `fixreg-core`. If `cons_full_idx` is `Some(ci)`, the last slot (`nx`) of `b_fr`/`v_fr`
/// corresponds to `_cons`.
pub fn embed_fixreg_b_v(
    spec: &mut FittedDesignSpec,
    active_x_full_indices: &[usize],
    cons_full_idx: Option<usize>,
    status: &[u8],
    b_fr: &[f64],
    v_fr: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), SessionError> {
    let nx = active_x_full_indices.len();
    let k_fr = nx + usize::from(cons_full_idx.is_some());
    if b_fr.len() != k_fr || v_fr.len() != k_fr * k_fr {
        return Err(SessionError::runtime(
            198,
            format!(
                "fixreg-core returned b({})/V({}) mismatched with expected width {k_fr}",
                b_fr.len(),
                v_fr.len()
            ),
        ));
    }

    for (j, &full_idx) in active_x_full_indices.iter().enumerate() {
        if status.get(j).copied().unwrap_or(0) != 0 {
            spec.mark_collinear_omitted(full_idx);
        }
    }

    let k_total = spec.n_cols();
    let mut b_full = vec![0.0f64; k_total];
    let mut v_full = vec![0.0f64; k_total * k_total];

    let mut fr_to_full: Vec<usize> = Vec::with_capacity(k_fr);
    fr_to_full.extend_from_slice(active_x_full_indices);
    if let Some(ci) = cons_full_idx {
        fr_to_full.push(ci);
    }

    for (a, &full_a) in fr_to_full.iter().enumerate() {
        if a < nx && status.get(a).copied().unwrap_or(0) != 0 {
            continue;
        }
        let ba = b_fr[a];
        b_full[full_a] = if ba.is_finite() { ba } else { 0.0 };
        for (b, &full_b) in fr_to_full.iter().enumerate() {
            if b < nx && status.get(b).copied().unwrap_or(0) != 0 {
                continue;
            }
            let vab = v_fr[a * k_fr + b];
            v_full[full_a * k_total + full_b] = if vab.is_finite() { vab } else { 0.0 };
        }
    }

    // Symmetrize `v_full`.
    for i in 0..k_total {
        for j in (i + 1)..k_total {
            let avg = 0.5 * (v_full[i * k_total + j] + v_full[j * k_total + i]);
            v_full[i * k_total + j] = avg;
            v_full[j * k_total + i] = avg;
        }
    }

    Ok((b_full, v_full))
}

/// The effects of the groups of `group_var`, for `predict`. `first_rows` has a row of each group.
pub(crate) fn absorbed_group_effects(
    dataset: &StataDataset,
    group_var: String,
    first_rows: &[usize],
    effects: &[f64],
) -> Result<AbsorbedFeEstimate, SessionError> {
    let variable = dataset
        .variable(&group_var)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {group_var} not found")))?;
    let (rows, effects): (Vec<usize>, Vec<f64>) = (first_rows.iter().zip(effects))
        .filter(|(_, effect)| effect.is_finite())
        .unzip();
    Ok(AbsorbedFeEstimate {
        group_vars: vec![group_var],
        slope_var: None,
        saved_var: None,
        group_values: GroupEffects::from_cells(variable.data().gather_rows(&rows), effects),
    })
}

/// The places `0..m` in blocks: two places are in one block if a chain of `linked` places joins them.
fn linked_blocks(m: usize, linked: impl Fn(usize, usize) -> bool) -> Vec<Vec<usize>> {
    let mut left: Vec<usize> = (0..m).collect();
    let mut blocks = Vec::new();
    while let Some(first) = left.pop() {
        let mut block = vec![first];
        let mut next = 0;
        while let Some(&at) = block.get(next) {
            left.retain(|&other| {
                let joins = linked(at, other);
                if joins {
                    block.push(other);
                }
                !joins
            });
            next += 1;
        }
        block.sort_unstable();
        blocks.push(block);
    }
    blocks
}

/// Compute scale-invariant numerical rank of a symmetric row-major `k × k` covariance matrix `V`.
#[must_use]
pub fn scale_invariant_rank_row_major(v: &[f64], k: usize) -> usize {
    if has_used_blocks() {
        return super::ml_common::certain_rank(v, k).unwrap_or_else(|| {
            doubt();
            0
        });
    }
    let active: Vec<(usize, f64)> = (0..k)
        .filter_map(|i| {
            let d = v[i * k + i];
            if d.is_finite() && d > 1e-30 {
                Some((i, d.sqrt()))
            } else {
                None
            }
        })
        .collect();
    let m = active.len();
    if m == 0 {
        return 0;
    }
    let corr = |r: usize, c: usize| {
        if r == c {
            1.0
        } else {
            let (ir, sr) = active[r];
            let (ic, sc) = active[c];
            v[ir * k + ic] / (sr * sc)
        }
    };
    // The singular values of a matrix of separate blocks, as `over()` groups give, are those of its
    // blocks. Finding the blocks takes `m^2` steps, the singular values of a block its size cubed.
    let mut svals: Vec<f64> = Vec::with_capacity(m);
    for block in linked_blocks(m, |r, c| corr(r, c) != 0.0 || corr(c, r) != 0.0) {
        if block.len() == 1 {
            svals.push(1.0);
            continue;
        }
        let part = Mat::<f64>::from_fn(block.len(), block.len(), |r, c| corr(block[r], block[c]));
        let Ok(values) = rustata_mata::dense::singular_values(part.as_ref()) else {
            return 0;
        };
        svals.extend(values);
    }
    let max_sv = svals.iter().copied().fold(0.0, f64::max);
    if max_sv <= 0.0 || !max_sv.is_finite() || svals.iter().any(|sv| sv.is_nan()) {
        return 0;
    }
    svals
        .iter()
        .filter(|&&sv| sv.is_finite() && sv > 1e-11 * max_sv)
        .count()
}
