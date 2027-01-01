//! The rows of a sample when every row is drawn for itself, hardly slower than the random numbers
//! come.
//!
//! [`super::draw_units`] says what is drawn. Of each group of rows with the same index it needs the
//! one with the largest tie and their number, and so nothing has to be sorted here.

use super::draw_batch;
use crate::session::{SessionError, StataSession};

/// Random numbers that are used while they are still in the cache.
const AT_ONCE: usize = 1024;

/// The rows with one index.
#[derive(Debug, Clone, Copy, Default)]
struct Group {
    size: u32,
    /// The row with the largest tie, the last of several.
    winner: u32,
    tie: f64,
}

/// Calls `take` with the next `count` random numbers, some at a time.
fn uniforms(
    session: &StataSession,
    count: usize,
    mut take: impl FnMut(&[f64]),
) -> Result<(), SessionError> {
    let mut buffer = [0.0; AT_ONCE];
    let mut left = count;
    while left > 0 {
        let now = &mut buffer[..left.min(AT_ONCE)];
        draw_batch(session, now)?;
        take(now);
        left -= now.len();
    }
    Ok(())
}

/// The rows of one sample in the order that [`super::UnitSample::layout`] has them; `None`, before
/// anything is drawn, if there are too many. The arguments are those of [`super::draw_units`].
pub(super) fn sampled_rows(
    session: &StataSession,
    strata: &[usize],
    batch: usize,
    thin: Option<&[usize]>,
) -> Option<Result<Vec<usize>, SessionError>> {
    // Each stratum has one group more than rows, for a product rounded up to their number.
    let n_strata = strata.chunk_by(|a, b| a == b).count();
    let n_groups = strata.len() + n_strata;
    u32::try_from(n_groups).ok()?;
    let groups = drawn_groups(session, strata, batch, n_groups);
    Some(groups.and_then(|groups| {
        let (rows, once) = layout(&groups, strata.len());
        match thin {
            Some(sizes) => thinned(session, strata, sizes, rows, once),
            None => Ok(rows),
        }
    }))
}

fn drawn_groups(
    session: &StataSession,
    strata: &[usize],
    batch: usize,
    n_groups: usize,
) -> Result<Vec<Group>, SessionError> {
    let n = strata.len();
    let rest = batch.saturating_sub(n);
    let mut group_of: Vec<u32> = Vec::with_capacity(n);
    let mut first = 0;
    for rows in strata.chunk_by(|a, b| a == b) {
        let size = rows.len() as f64;
        uniforms(session, rows.len(), |draws| {
            // No draw is negative: this rounds down.
            group_of.extend(draws.iter().map(|u| first + (size * u) as u32));
        })?;
        first += rows.len() as u32 + 1;
    }
    uniforms(session, rest, |_| ())?;
    let mut groups = vec![Group::default(); n_groups];
    let mut row = 0;
    uniforms(session, n, |ties| {
        for (&group, &tie) in group_of[row as usize..].iter().zip(ties) {
            let group = &mut groups[group as usize];
            let wins = tie >= group.tie;
            group.size += 1;
            group.winner = if wins { row } else { group.winner };
            group.tie = if wins { tie } else { group.tie };
            row += 1;
        }
    })?;
    uniforms(session, rest, |_| ())?;
    Ok(groups)
}

/// One row of each group, then the further copies of these. Also whether there are none of them.
fn layout(groups: &[Group], n: usize) -> (Vec<usize>, bool) {
    // Every group writes its row, but only one that has rows moves on: whether it does cannot be
    // foreseen. Hence the place behind the last row.
    let mut rows = vec![0; n + 1];
    let mut end = 0;
    for group in groups {
        rows[end] = group.winner as usize;
        end += usize::from(group.size > 0);
    }
    let once = end == n;
    for group in groups {
        rows[end] = group.winner as usize;
        let copies = group.size.saturating_sub(1) as usize;
        if copies > 1 {
            rows[end..end + copies].fill(group.winner as usize);
        }
        end += copies;
    }
    rows.truncate(end);
    (rows, once)
}

/// The first rows of each stratum, as many as `sizes` says, in the order of one more draw for each.
/// `once`: no row was drawn twice.
fn thinned(
    session: &StataSession,
    strata: &[usize],
    sizes: &[usize],
    rows: Vec<usize>,
    once: bool,
) -> Result<Vec<usize>, SessionError> {
    // Nothing is left to thin when every row was drawn once and each stratum may keep all.
    let mut parts = strata.chunk_by(|a, b| a == b);
    if once && parts.all(|part| [0, part.len()].contains(&sizes[part[0]])) {
        return Ok(rows);
    }
    // As many rows are drawn in a stratum as it has.
    let mut starts = vec![0; sizes.len() + 1];
    for &stratum in strata {
        starts[stratum + 1] += 1;
    }
    for stratum in 0..sizes.len() {
        starts[stratum + 1] += starts[stratum];
    }
    let mut next = starts.clone();
    let mut picks = vec![(0.0, 0); rows.len()];
    let mut at = 0;
    uniforms(session, rows.len(), |draws| {
        for (&row, &draw) in rows[at..].iter().zip(draws) {
            let place = &mut next[strata[row]];
            picks[*place] = (draw, row);
            *place += 1;
        }
        at += draws.len();
    })?;
    let mut kept = Vec::with_capacity(rows.len());
    let mut space = Vec::new();
    for (stratum, &size) in sizes.iter().enumerate().filter(|(_, size)| **size > 0) {
        let picks = &mut picks[starts[stratum]..starts[stratum + 1]];
        sort_by_draw(picks, &mut space);
        kept.extend(picks.iter().take(size).map(|&(_, row)| row));
    }
    Ok(kept)
}

/// Sorts by the draws, which are spread evenly from 0 to 1. Equal ones keep their order. `space` is
/// for the work.
fn sort_by_draw(picks: &mut [(f64, usize)], space: &mut Vec<(f64, usize)>) {
    let n = picks.len();
    if n > 32 {
        let part = |draw: f64| (n as f64 * draw) as usize;
        let mut next = vec![0; n + 2];
        for &(draw, _) in &*picks {
            next[part(draw) + 1] += 1;
        }
        let mut start = 0;
        for next in &mut next {
            start += *next;
            *next = start;
        }
        space.clear();
        space.resize(n, (0.0, 0));
        for &pick in &*picks {
            let place = &mut next[part(pick.0)];
            space[*place] = pick;
            *place += 1;
        }
        picks.copy_from_slice(space);
    }
    // Hardly any is far from its place now.
    for at in 1..n {
        let pick = picks[at];
        let mut place = at;
        while place > 0 && picks[place - 1].0 > pick.0 {
            picks[place] = picks[place - 1];
            place -= 1;
        }
        picks[place] = pick;
    }
}

#[cfg(test)]
mod tests {
    use super::super::draw_units;
    use super::*;

    #[test]
    fn the_same_rows_as_with_all_units_sorted() {
        for version in ["17", "13"] {
            let mut session = StataSession::new(std::env::temp_dir());
            session.set_user_version(version);
            session.run_script("set seed 91").unwrap();
            for n in [0usize, 1, 2, 3, 7, 40, 1023, 1025, 5_000] {
                for per_stratum in [1usize, 2, 33, 700, 100_000] {
                    let strata: Vec<usize> = (0..n).map(|row| row / per_stratum).collect();
                    let n_strata = strata.last().map_or(0, |last| last + 1);
                    let rows_of = |s: usize| strata.iter().filter(|&&other| other == s).count();
                    let full: Vec<usize> = (0..n_strata).map(rows_of).collect();
                    let half = full.iter().map(|n| n.div_ceil(2)).collect();
                    let some = full.iter().enumerate().map(|(s, n)| n * (s % 2)).collect();
                    for thin in [None, Some(full), Some(half), Some(some)] {
                        for batch in [n, n + 1, 2 * n + 2_000] {
                            let start = session.rng_state();
                            let expected =
                                draw_units(&session, &strata, batch, None, thin.as_deref());
                            let end = session.rng_state();
                            session.set_rng_state(start);
                            let rows = sampled_rows(&session, &strata, batch, thin.as_deref());
                            assert_eq!(rows.unwrap().unwrap(), expected.unwrap().layout);
                            assert!(session.rng_state() == end, "{n} {per_stratum} {batch}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn equal_draws_keep_their_order() {
        for n in [0usize, 1, 2, 31, 32, 33, 34, 900] {
            for values in [1usize, 2, 5, 400] {
                let draw = |i: usize| (i * 7919 % values) as f64 / values as f64 + 0.001;
                let mut picks: Vec<(f64, usize)> = (0..n).map(|i| (draw(i), i)).collect();
                let mut expected = picks.clone();
                expected.sort_by(|a, b| a.0.total_cmp(&b.0));
                sort_by_draw(&mut picks, &mut vec![(0.5, 3); 5]);
                assert_eq!(picks, expected, "{n} {values}");
            }
        }
    }

    #[test]
    fn a_generator_that_cannot_be_drawn_from_is_refused() {
        let mut session = StataSession::new(std::env::temp_dir());
        session.run_script("set rng mt64s").unwrap();
        for batch in [3, 5] {
            assert!(
                sampled_rows(&session, &[0; 3], batch, None)
                    .unwrap()
                    .is_err()
            );
        }
    }
}
