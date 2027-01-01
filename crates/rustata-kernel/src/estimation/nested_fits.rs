//! Orthonormal bases of regressors, and the regressions of one variable on the first columns of a
//! table, for several numbers of columns.
//!
//! Gram-Schmidt takes the columns in their order. So the basis of a regression is the beginning of the
//! basis of each longer one that keeps the same columns, and one basis serves them all.

use rustata_mata::projections::{SIDE, squares_of_each, step, step_each};

use crate::estimation::timeseries::{UR_COLLINEAR, dot};

/// The share of its sum of squares up to which a column is taken for a sum of those before.
const SPANNED: f64 = 1e-13;

/// Whether so many vectors take less time one after the other than side by side. A pass over [`SIDE`]
/// of them takes as long as two passes over one, but as five where the table outgrows the cache.
fn are_few(vectors: usize, rows: usize) -> bool {
    vectors <= if rows < 300_000 { 2 } else { 4 }
}

/// A least-squares fit as that of `prais_ols`, of which it has the bits.
pub(crate) struct NestedFit {
    /// Zero for a column that is not kept.
    pub(crate) b: Vec<f64>,
    /// The diagonal of the inverse cross products, also with zeros.
    pub(crate) inverse_diagonal: Vec<f64>,
    /// The sum of squared residuals.
    pub(crate) rss: f64,
    pub(crate) kept: Vec<bool>,
}

/// One vector of an orthonormal basis.
pub(crate) struct Direction {
    /// The column that it comes from, less what the columns before it have of it.
    pub(crate) column: usize,
    q: Vec<f64>,
    /// `q` as a sum of the columns.
    pub(crate) weights: Vec<f64>,
}

/// The regressions of `y` on the first `keep.len()` columns for each `keep` of `keeps`, which names the
/// columns that it uses.
pub(crate) fn nested_fits(columns: &[&[f64]], y: &[f64], keeps: &[Vec<bool>]) -> Vec<NestedFit> {
    let mut fits: Vec<Option<NestedFit>> = keeps.iter().map(|_| None).collect();
    let open =
        |fits: &[Option<NestedFit>]| (0..keeps.len()).filter(|&i| fits[i].is_none()).collect();
    loop {
        let mut group: Vec<usize> = open(&fits);
        group.sort_by_key(|&i| keeps[i].len());
        let Some(&longest) = group.last() else {
            return fits.into_iter().flatten().collect();
        };
        group.retain(|&i| keeps[longest].starts_with(&keeps[i]));
        let basis = basis_of(columns, Some(&keeps[longest]));
        fit_each(&basis, y, keeps, &group, &mut fits);
    }
}

/// `v` less its projections on the directions of `basis`, one after the other, whose weights are added
/// to `weights` as often as they leave `v`.
pub(crate) fn sweep<'a>(
    v: &mut [f64],
    basis: impl Iterator<Item = &'a Direction>,
    weights: &mut [f64],
) {
    project(v, basis, |c, direction| add_weights(weights, c, direction));
}

/// `v` less its projections on the directions of `basis`, one after the other. `each` gets them.
fn project<'a>(
    v: &mut [f64],
    basis: impl Iterator<Item = &'a Direction>,
    mut each: impl FnMut(f64, &'a Direction),
) {
    let mut last = None;
    for direction in basis {
        let c = step(v, last, Some(&direction.q));
        each(c, direction);
        last = Some((c, &direction.q[..]));
    }
    step(v, last, None);
}

fn add_weights(weights: &mut [f64], c: f64, direction: &Direction) {
    let own = weights.iter_mut().zip(&direction.weights);
    own.for_each(|(w, own)| *w += c * own);
}

/// [`step_each`] along `basis`. Before each direction, and at the end, `at` gets the number of the
/// directions done and the vectors. Returns the projections on each direction.
fn sweep_each(
    v: &mut [[f64; SIDE]],
    basis: &[Direction],
    mut at: impl FnMut(usize, &[[f64; SIDE]]),
) -> Vec<[f64; SIDE]> {
    let mut projections: Vec<[f64; SIDE]> = Vec::with_capacity(basis.len());
    for done in 0..=basis.len() {
        let last = done
            .checked_sub(1)
            .map(|last| (&projections[last], &basis[last].q[..]));
        let next = basis.get(done).map(|direction| &direction.q[..]);
        let c = step_each(v, last, next);
        at(done, v);
        if next.is_some() {
            projections.push(c);
        }
    }
    projections
}

/// The basis of the first columns that `keep` names, or else of all that the earlier ones do not span:
/// each column, less two passes over those before.
pub(crate) fn basis_of(columns: &[&[f64]], keep: Option<&[bool]>) -> Vec<Direction> {
    let k = keep.map_or(columns.len(), <[bool]>::len);
    let is_used = |&j: &usize| keep.is_none_or(|keep| keep[j]);
    let used: Vec<usize> = (0..k).filter(is_used).collect();
    let mut basis: Vec<Direction> = Vec::with_capacity(used.len());
    let mut side_by_side: Vec<[f64; SIDE]> = Vec::new();
    for group in used.chunks(SIDE) {
        // The first pass over the directions so far takes a group of columns at once. The others have
        // to wait for the column before.
        let before = match are_few(group.len(), columns[0].len()) {
            true => 0,
            false => basis.len(),
        };
        let mut projections = Vec::new();
        if before > 0 {
            side_by_side.resize(columns[0].len(), [0.0; SIDE]);
            for (lane, &j) in group.iter().enumerate() {
                let cells = side_by_side.iter_mut().zip(columns[j]);
                cells.for_each(|(cells, x)| cells[lane] = *x);
            }
            projections = sweep_each(&mut side_by_side, &basis, |_, _| {});
        }
        for (lane, &j) in group.iter().enumerate() {
            let mut q = match before {
                0 => columns[j].to_vec(),
                _ => side_by_side.iter().map(|cells| cells[lane]).collect(),
            };
            let mut weights = vec![0.0; k];
            for (c, direction) in projections.iter().zip(&basis) {
                add_weights(&mut weights, c[lane], direction);
            }
            sweep(&mut q, basis[before..].iter().chain(&basis), &mut weights);
            let least = match keep {
                Some(_) => 0.0,
                None => (SPANNED * dot(columns[j], columns[j])).max(UR_COLLINEAR[1]),
            };
            let square = dot(&q, &q);
            if square <= least {
                continue;
            }
            let scale = square.sqrt().recip();
            q.iter_mut().for_each(|v| *v *= scale);
            weights.iter_mut().for_each(|v| *v *= -scale);
            weights[j] = scale;
            basis.push(Direction {
                column: j,
                q,
                weights,
            });
        }
    }
    basis
}

/// The fits `group`, which ascend by length, on the beginnings of `basis`.
fn fit_each(
    basis: &[Direction],
    y: &[f64],
    keeps: &[Vec<bool>],
    group: &[usize],
    fits: &mut [Option<NestedFit>],
) {
    // `y` after the first pass over the directions of `first`, the projections.
    let mut rest = y.to_vec();
    let mut first: Vec<f64> = Vec::with_capacity(basis.len());
    let mut side_by_side: Vec<[f64; SIDE]> = Vec::new();
    for group in group.chunks(SIDE) {
        let is_alone = are_few(group.len(), y.len());
        if !is_alone {
            side_by_side.resize(y.len(), [0.0; SIDE]);
        }
        let size = |i: usize| basis.partition_point(|direction| direction.column < keeps[i].len());
        let sizes: Vec<usize> = group.iter().map(|&i| size(i)).collect();
        let mut coefficients: Vec<Vec<f64>> = Vec::with_capacity(group.len());
        let mut rss = [0.0; SIDE];
        for (lane, (&i, &size)) in group.iter().zip(&sizes).enumerate() {
            let more = basis[first.len()..size].iter();
            project(&mut rest, more, |c, _| first.push(c));
            let own = &basis[..size];
            let mut b = vec![0.0; keeps[i].len()];
            for (c, direction) in first.iter().zip(own) {
                add_weights(&mut b, *c, direction);
            }
            if is_alone {
                let mut residuals = rest.clone();
                sweep(&mut residuals, own.iter(), &mut b);
                rss[lane] = dot(&residuals, &residuals);
            } else {
                let cells = side_by_side.iter_mut().zip(&rest);
                cells.for_each(|(cells, y)| cells[lane] = *y);
            }
            coefficients.push(b);
        }
        if !is_alone {
            let most = sizes.last().copied().unwrap_or(0);
            let second = sweep_each(&mut side_by_side, &basis[..most], |done, residuals| {
                if sizes.contains(&done) {
                    let squares = squares_of_each(residuals);
                    let ends = (0..sizes.len()).filter(|&lane| sizes[lane] == done);
                    ends.for_each(|lane| rss[lane] = squares[lane]);
                }
            });
            for (lane, (b, &size)) in coefficients.iter_mut().zip(&sizes).enumerate() {
                for (c, direction) in second.iter().zip(&basis[..size]) {
                    add_weights(b, c[lane], direction);
                }
            }
        }
        for (lane, (&i, b)) in group.iter().zip(coefficients).enumerate() {
            let k = b.len();
            let mut fit = NestedFit {
                b,
                inverse_diagonal: vec![0.0; k],
                rss: rss[lane],
                kept: vec![false; k],
            };
            for direction in &basis[..sizes[lane]] {
                fit.kept[direction.column] = true;
                let cells = fit.inverse_diagonal.iter_mut().zip(&direction.weights);
                cells.for_each(|(cell, w)| *cell += w * w);
            }
            fits[i] = Some(fit);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimation::timeseries::{PraisFit, are_independent, prais_ols};

    /// [`prais_ols`] one step after the other.
    fn plain_fit(columns: &[Vec<f64>], y: &[f64], keep: Option<&[bool]>) -> PraisFit {
        let k = columns.len();
        let mut basis: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
        let mut kept = vec![false; k];
        let sweep = |v: &mut [f64], basis: &[(Vec<f64>, Vec<f64>)]| -> Vec<f64> {
            let mut weights = vec![0.0; k];
            for (q, row) in basis.iter().chain(basis) {
                let c = dot(q, v);
                v.iter_mut().zip(q).for_each(|(v, q)| *v -= c * q);
                weights.iter_mut().zip(row).for_each(|(w, r)| *w += c * r);
            }
            weights
        };
        for (j, column) in columns.iter().enumerate() {
            if keep.is_some_and(|keep| !keep[j]) {
                continue;
            }
            let mut q = column.clone();
            let before = dot(&q, &q);
            let mut row = sweep(&mut q, &basis);
            let after = dot(&q, &q);
            let least = (SPANNED * before).max(UR_COLLINEAR[1]);
            if keep.is_none() && after <= least || after == 0.0 {
                continue;
            }
            kept[j] = true;
            let scale = after.sqrt().recip();
            q.iter_mut().for_each(|v| *v *= scale);
            row.iter_mut().for_each(|v| *v *= -scale);
            row[j] = scale;
            basis.push((q, row));
        }
        let mut residuals = y.to_vec();
        let b = sweep(&mut residuals, &basis);
        let mut inverse = vec![0.0; k * k];
        for (_, row) in &basis {
            for a in 0..k {
                for c in 0..k {
                    inverse[a * k + c] += row[a] * row[c];
                }
            }
        }
        PraisFit {
            b,
            inverse,
            residuals,
            kept,
        }
    }

    #[test]
    fn nested_fits_have_the_bits_of_plain_ones() {
        let mut state = 88_172_645_463_325_252_u64;
        let mut draw = |below: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) % below
        };
        let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let mut n_independent = 0;
        for round in 0..150 {
            let (n, k) = (1 + draw(60) as usize, 1 + draw(30) as usize);
            let scale = [1.0, 1e9, 1e-9][draw(3) as usize];
            let mut columns: Vec<Vec<f64>> = Vec::new();
            for j in 0..k {
                let column = match draw(12) {
                    0 if j > 0 => columns[draw(j as u64) as usize].clone(),
                    1 => vec![0.0; n],
                    2 => vec![1.0; n],
                    _ => (0..n)
                        .map(|_| (draw(2_000) as f64 - 900.0) * scale)
                        .collect(),
                };
                columns.push(column);
            }
            let y: Vec<f64> = (0..n).map(|_| draw(1_000) as f64 / 7.0).collect();
            // Mostly the beginnings of one choice of columns.
            let choice: Vec<bool> = (0..k).map(|_| draw(8) > 0).collect();
            let keeps: Vec<Vec<bool>> = (0..=k)
                .map(|size| {
                    let mut keep = choice[..size].to_vec();
                    if size > 0 && draw(6) == 0 {
                        keep[draw(size as u64) as usize] ^= true;
                    }
                    keep
                })
                .collect();
            let table: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
            let fits = nested_fits(&table, &y, &keeps);
            assert_eq!(fits.len(), keeps.len());
            for (keep, fit) in keeps.iter().zip(&fits) {
                let size = keep.len();
                let single = plain_fit(&columns[..size], &y, Some(keep));
                let diagonal: Vec<f64> = (0..size).map(|j| single.inverse[j * size + j]).collect();
                let rss: f64 = single.residuals.iter().map(|r| r * r).sum();
                assert_eq!(bits(&fit.b), bits(&single.b), "round {round}, {size}");
                assert_eq!(bits(&fit.inverse_diagonal), bits(&diagonal));
                assert_eq!(fit.rss.to_bits(), rss.to_bits());
                assert_eq!(fit.kept, single.kept);
            }
            for keep in [None, Some(&keeps[k][..])] {
                let (plain, fit) = (plain_fit(&columns, &y, keep), prais_ols(&columns, &y, keep));
                for (plain, own) in [
                    (&plain.b, &fit.b),
                    (&plain.inverse, &fit.inverse),
                    (&plain.residuals, &fit.residuals),
                ] {
                    assert_eq!(bits(plain), bits(own), "round {round}");
                }
                assert_eq!(plain.kept, fit.kept);
                // Where the columns are clearly independent, nothing is left out.
                if keep.is_none() && are_independent(&columns, &y) {
                    n_independent += 1;
                    assert!(fit.kept.iter().all(|kept| *kept));
                    assert!(dot(&fit.residuals, &fit.residuals) > 1e-9 * dot(&y, &y));
                }
            }
        }
        assert!((20..130).contains(&n_independent), "{n_independent}");
    }
}
