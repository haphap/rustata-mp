//! Large results as parts of their own.
//!
//! A stored model holds a flag for each observation, and a graph every point. Written into the
//! checkpoint itself they would cost their full size after each later command.

use std::collections::BTreeMap;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use super::{damaged, digest, failed, named};
use crate::plot::PlotSpec;
use crate::session::{SessionCheckpoint, SessionError, StataMatrix, StataSession};

/// The values that have a part of their own, each with the name of that part. The other fields of
/// the checkpoint go without them.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LargeValues {
    pub(in crate::session) matrices: BTreeMap<String, String>,
    pub(in crate::session) r_matrices: BTreeMap<String, String>,
    pub(in crate::session) e_matrices: BTreeMap<String, String>,
    pub(in crate::session) active_estimation: Option<String>,
    pub(in crate::session) stored_estimates: BTreeMap<String, String>,
    /// By the place in the list of graphs.
    pub(in crate::session) plots: BTreeMap<usize, String>,
    pub(in crate::session) displayed_plot: Option<String>,
}

/// Values of this size and more, about as many bytes as in memory, have parts of their own.
const LARGE_VALUE: u64 = 8 * 1024;

/// What a part holds: the first word of its name.
const MATRIX: &str = "matrix";
const R_MATRIX: &str = "r";
const E_MATRIX: &str = "e";
const ACTIVE: &str = "active";
const STORED: &str = "stored";
const PLOT: &str = "plot";

/// The name of the part for `value`, if it is to have one. The name says where to find the value
/// and, with a digest, what is in it: another value never has the same name.
fn part_name(kind: &str, of: &str, value: &impl Serialize) -> Option<String> {
    let digest = digest(value).filter(|digest| digest.bytes >= LARGE_VALUE)?;
    Some(format!("{kind}/{of}/{digest}"))
}

fn part_names<'a, T: Serialize + 'a>(
    kind: &str,
    values: impl IntoIterator<Item = (&'a String, &'a T)>,
) -> BTreeMap<String, String> {
    let part = |(name, value)| Some((String::clone(name), part_name(kind, name, value)?));
    values.into_iter().filter_map(part).collect()
}

/// Graphs are the same part wherever they are: the newest one is in the list and on display.
fn plot_part(plot: &PlotSpec) -> Option<String> {
    part_name(PLOT, &plot.id, plot)
}

impl LargeValues {
    pub(in crate::session) fn of(session: &StataSession) -> Self {
        Self {
            matrices: part_names(MATRIX, &session.matrices),
            r_matrices: part_names(R_MATRIX, &session.r_returns.matrices),
            e_matrices: part_names(E_MATRIX, &session.e_returns.matrices),
            active_estimation: (session.active_estimation.as_ref())
                .and_then(|model| part_name(ACTIVE, "", model)),
            stored_estimates: part_names(STORED, &*session.stored_estimates),
            plots: (session.plots.iter().enumerate())
                .filter_map(|(place, plot)| Some((place, plot_part(plot)?)))
                .collect(),
            displayed_plot: session.displayed_plot.as_ref().and_then(plot_part),
        }
    }

    pub(in crate::session) fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    pub(in crate::session) fn parts(&self) -> impl Iterator<Item = &String> {
        let Self {
            matrices,
            r_matrices,
            e_matrices,
            active_estimation,
            stored_estimates,
            plots,
            displayed_plot,
        } = self;
        [matrices, r_matrices, e_matrices, stored_estimates]
            .into_iter()
            .flat_map(BTreeMap::values)
            .chain(plots.values())
            .chain(active_estimation)
            .chain(displayed_plot)
    }

    /// The bytes of `part`, if `session` has it.
    pub(in crate::session) fn export_part(
        session: &StataSession,
        part: &str,
    ) -> Option<Result<Vec<u8>, SessionError>> {
        let (kind, rest) = part.split_once('/')?;
        let (of, _digest) = rest.rsplit_once('/')?;
        match kind {
            MATRIX => value_bytes(part, kind, of, session.matrices.get(of)?),
            R_MATRIX => value_bytes(part, kind, of, session.r_returns.matrices.get(of)?),
            E_MATRIX => value_bytes(part, kind, of, session.e_returns.matrices.get(of)?),
            ACTIVE if of.is_empty() => {
                value_bytes(part, kind, of, session.active_estimation.as_ref()?)
            }
            STORED => value_bytes(part, kind, of, session.stored_estimates.get(of)?),
            PLOT => (session.plots.iter())
                .chain(session.displayed_plot.as_ref())
                .filter(|plot| plot.id == of)
                .find_map(|plot| value_bytes(part, kind, of, plot)),
            _ => None,
        }
    }
}

/// `part` and `value` as JSON, if `part` still is the name of `value`.
fn value_bytes(
    part: &str,
    kind: &str,
    of: &str,
    value: &impl Serialize,
) -> Option<Result<Vec<u8>, SessionError>> {
    let is_it = part_name(kind, of, value).is_some_and(|name| name == part);
    is_it.then(|| serde_json::to_vec(&(part, value)).map_err(|err| failed(err.into())))
}

impl SessionCheckpoint {
    /// Put the values of [`Self::large`] where they belong.
    pub(in crate::session) fn load_large_values(
        &mut self,
        load_part: &mut impl FnMut(&str) -> Result<Vec<u8>, SessionError>,
    ) -> Result<(), SessionError> {
        let large = std::mem::take(&mut self.large);
        load_all(large.matrices, &mut self.matrices, load_part)?;
        load_all(large.r_matrices, &mut self.r_returns.matrices, load_part)?;
        load_all(large.e_matrices, &mut self.e_returns.matrices, load_part)?;
        load_all(
            large.stored_estimates,
            &mut self.stored_estimates,
            load_part,
        )?;
        if let Some(part) = large.active_estimation {
            self.active_estimation = Some(load_value(&part, load_part)?);
        }
        let mut displayed = large.displayed_plot;
        for (place, part) in large.plots {
            let plot: PlotSpec = load_value(&part, load_part)?;
            if displayed.take_if(|shown| *shown == part).is_some() {
                self.displayed_plot = Some(plot.clone());
            }
            if place > self.plots.len() {
                return Err(damaged());
            }
            self.plots.insert(place, plot);
        }
        if let Some(part) = displayed {
            self.displayed_plot = Some(load_value(&part, load_part)?);
        }
        Ok(())
    }
}

fn load_value<T: DeserializeOwned>(
    part: &str,
    load_part: &mut impl FnMut(&str) -> Result<Vec<u8>, SessionError>,
) -> Result<T, SessionError> {
    let bytes = load_part(part)?;
    let (name, value): (String, T) = serde_json::from_slice(&bytes).map_err(|_| damaged())?;
    named(part, &name)?;
    Ok(value)
}

fn load_all<T: DeserializeOwned>(
    parts: BTreeMap<String, String>,
    values: &mut BTreeMap<String, T>,
    load_part: &mut impl FnMut(&str) -> Result<Vec<u8>, SessionError>,
) -> Result<(), SessionError> {
    for (name, part) in parts {
        values.insert(name, load_value(&part, load_part)?);
    }
    Ok(())
}

/// `matrices` without those that have a part.
pub(in crate::session) fn small_matrices(
    matrices: &BTreeMap<String, StataMatrix>,
    parts: &BTreeMap<String, String>,
) -> BTreeMap<String, StataMatrix> {
    let small = matrices
        .iter()
        .filter(|(name, _)| !parts.contains_key(*name));
    small
        .map(|(name, matrix)| (name.clone(), matrix.clone()))
        .collect()
}
