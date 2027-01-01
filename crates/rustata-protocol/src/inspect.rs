//! `session.inspect`: a JSON snapshot of the session's returns, macros, scalars and matrices.

use std::collections::BTreeMap;

use rustata_kernel::{MatrixCell, ReturnStore, StataMatrix, StataScalar, StataSession};
use serde_json::{Map, Number, Value, json};

/// Matrices with more cells than this are summarized (dimensions and names only).
pub const MAX_INLINE_MATRIX_CELLS: usize = 160_000;

fn number_json(value: f64) -> Value {
    Number::from_f64(value).map_or(Value::Null, Value::Number)
}

/// JSON for a Stata scalar: number, `{ "missing": ".a" }` or string.
#[must_use]
pub fn scalar_json(scalar: &StataScalar) -> Value {
    match scalar {
        StataScalar::Float(value) => number_json(*value),
        StataScalar::Missing(tag) => json!({ "missing": tag.as_str() }),
        StataScalar::String(text) => Value::String(text.clone()),
    }
}

fn stripe_names(stripes: &[(String, String)]) -> Vec<String> {
    stripes
        .iter()
        .map(|(eq, name)| {
            if eq.is_empty() || eq == "_" {
                name.clone()
            } else {
                format!("{eq}:{name}")
            }
        })
        .collect()
}

/// JSON for a matrix: dimensions, row/column names and row-major values (when small enough).
#[must_use]
pub fn matrix_json(matrix: &StataMatrix) -> Value {
    let cells = matrix.rows.saturating_mul(matrix.cols);
    let values = if cells <= MAX_INLINE_MATRIX_CELLS {
        Value::Array(
            (0..matrix.rows)
                .map(|row| {
                    Value::Array(
                        (0..matrix.cols)
                            .map(|col| match matrix.values.get(row * matrix.cols + col) {
                                Some(MatrixCell::Finite(v)) => number_json(*v),
                                Some(MatrixCell::Missing(tag)) => {
                                    json!({ "missing": tag.as_str() })
                                }
                                None => Value::Null,
                            })
                            .collect(),
                    )
                })
                .collect(),
        )
    } else {
        Value::Null
    };
    json!({
        "rows": matrix.rows,
        "cols": matrix.cols,
        "row_names": stripe_names(&matrix.row_stripes),
        "col_names": stripe_names(&matrix.col_stripes),
        "values": values,
        "truncated": cells > MAX_INLINE_MATRIX_CELLS,
    })
}

fn scalars_json(scalars: &BTreeMap<String, StataScalar>) -> Value {
    Value::Object(
        scalars
            .iter()
            .map(|(name, value)| (name.clone(), scalar_json(value)))
            .collect::<Map<_, _>>(),
    )
}

fn matrices_json(matrices: &BTreeMap<String, StataMatrix>) -> Value {
    Value::Object(
        matrices
            .iter()
            .map(|(name, matrix)| (name.clone(), matrix_json(matrix)))
            .collect::<Map<_, _>>(),
    )
}

/// JSON for an `r()` / `e()` / `s()` namespace.
#[must_use]
pub fn return_store_json(store: &ReturnStore) -> Value {
    // It may take long to work out a number that no command has read yet.
    let number = |value: Option<&StataScalar>| {
        let later = || json!({ "missing": "(worked out when used)" });
        value.map_or_else(later, scalar_json)
    };
    let scalars = store.scalars.iter_known();
    let scalars = scalars.map(|(name, value)| (name.clone(), number(value)));
    json!({
        "scalars": Value::Object(scalars.collect()),
        "macros": store.macros,
        "matrices": matrices_json(&store.matrices),
    })
}

/// `session.inspect` result; `working_directory` as the file methods write paths.
#[must_use]
pub fn inspect(session: &StataSession, working_directory: &str) -> Value {
    let plots: Vec<Value> = session
        .plots()
        .iter()
        .map(|plot| json!({ "id": plot.id, "kind": plot.kind, "title": plot.title }))
        .collect();
    json!({
        "session_id": session.session_id(),
        "working_directory": working_directory,
        "dataset": {
            "n_obs": session.dataset().n_obs(),
            "n_vars": session.dataset().n_vars(),
            "dataset_revision": session.dataset_revision(),
            "structural_revision": session.structural_revision(),
            "changed": session.dataset().is_dirty(),
        },
        "r": return_store_json(session.r_returns()),
        "e": return_store_json(session.e_returns()),
        "has_esample": session.e_sample().is_some(),
        "estimation_generation": session.estimation_generation(),
        "stored_estimates": session.stored_estimate_names(),
        "globals": session.globals(),
        "local_names": session.local_macro_names(),
        "scalars": scalars_json(session.scalars()),
        "matrices": matrices_json(session.matrices()),
        "plots": plots,
        "histogram_build_count": session.histogram_build_count(),
    })
}
