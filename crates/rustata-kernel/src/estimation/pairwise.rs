//! The sums of `rustata_mata::pairwise` on several threads.

use rustata_mata::pairwise::{self, Alone, Both, LANES, Pairwise};

use crate::dataset::ColumnData;
use crate::parallel::for_each_task;

/// The numbers of all columns together from which on several threads save time.
const MANY_NUMBERS: usize = 1 << 19;

/// `threads`, or one if there are few numbers.
fn threads_for(threads: usize, rows: usize, columns: usize) -> usize {
    if rows.saturating_mul(columns) < MANY_NUMBERS {
        1
    } else {
        threads
    }
}

/// `f` of each item, on several threads if there are more than one.
fn map_each<T: Sync, R: Send + Default>(
    threads: usize,
    items: &[T],
    f: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    if threads <= 1 {
        return items.iter().map(f).collect();
    }
    let mut results: Vec<R> = items.iter().map(|_| R::default()).collect();
    let tasks = items.iter().zip(&mut results).collect();
    for_each_task(threads, tasks, |(item, result)| *result = f(item));
    results
}

/// The numbers of each column on the rows of `mask`; NaN for the other rows and for missing values.
pub(crate) fn numbers_of_columns(
    threads: usize,
    columns: &[&ColumnData],
    mask: &[bool],
) -> Vec<Vec<f64>> {
    let threads = threads_for(threads, mask.len(), columns.len());
    map_each(threads, columns, |column| column.values_or_nan(mask))
}

/// The sums of all pairs of `columns` over the rows where both have a number, in the order of
/// [`pairwise::place_of_pair`]. NaN stands for a missing value.
pub(crate) fn sums_of_pairs(
    threads: usize,
    columns: &[Vec<f64>],
    weights: Option<&[f64]>,
) -> Vec<Both> {
    let threads = threads_for(threads, columns.first().map_or(0, Vec::len), columns.len());
    let alone = map_each(threads, columns, |column| Alone::new(column, weights));
    let pairs = Pairwise::new(columns, weights, alone);
    let parts = pairs.parts(threads > 1);
    let found = map_each(threads, &parts, |part| pairs.sums(part));
    pairs.all(found.into_iter().flatten())
}

/// The sums of each column in `xs` with the one at its place in `ys`.
pub(crate) fn sums_side_by_side(
    threads: usize,
    xs: &[&[f64]],
    ys: &[&[f64]],
    weights: Option<&[f64]>,
) -> Vec<Both> {
    let threads = threads_for(threads, xs.first().map_or(0, |x| x.len()), xs.len());
    let panels: Vec<_> = xs.chunks(LANES).zip(ys.chunks(LANES)).collect();
    let sums = map_each(threads, &panels, |(xs, ys)| {
        pairwise::sums_side_by_side(xs, ys, weights)
    });
    sums.into_iter().flatten().take(xs.len()).collect()
}

#[cfg(test)]
mod tests {
    use rustata_mata::pairwise::place_of_pair;

    use super::*;
    use crate::session::{MatrixCell, StataSession};

    /// The sums of `x` and `y`, one row after the other, where the weight goes to `x` first.
    fn plain(x: &[f64], y: &[f64], w: &[f64]) -> [f64; 3] {
        let rows = x.iter().zip(y).zip(w).map(|((x, y), w)| (*x, *y, *w));
        let rows: Vec<_> = rows.filter(|(x, y, _)| !(x + y).is_nan()).collect();
        let sum_w = rows.iter().fold(0.0, |sum, (_, _, w)| sum + w);
        let mean = |value: fn(&(f64, f64, f64)) -> f64| {
            rows.iter().fold(0.0, |sum, row| sum + value(row) * row.2) / sum_w
        };
        let (mx, my) = (mean(|row| row.0), mean(|row| row.1));
        rows.iter().fold([0.0; 3], |[xx, yy, xy], (x, y, w)| {
            let (dx, dy) = (x - mx, y - my);
            [xx + w * dx * dx, yy + w * dy * dy, xy + w * dx * dy]
        })
    }

    /// Few rows go one way and many another, and so do few and many variables.
    #[test]
    fn correlations_have_the_bits_of_a_loop_over_the_rows() {
        for (n, k, processors) in [(300, 3, 1), (30_000, 19, 1), (30_000, 19, 4)] {
            let mut session = StataSession::new(std::env::temp_dir());
            let data = format!(
                "set seed 5\nset obs {n}\ngen double w = runiform()\n\
                 forvalues j = 1/{k} {{\ngen double x`j' = rnormal() + w * `j'\n}}\n\
                 replace x2 = . in 5/70\nset processors {processors}\n"
            );
            session.run_script(&data).unwrap();
            let w = numbers_of(&session, "w");
            let ones = vec![1.0; n];
            let xs: Vec<Vec<f64>> = (1..=k)
                .map(|j| numbers_of(&session, &format!("x{j}")))
                .collect();
            let complete: Vec<Vec<f64>> = (xs.iter())
                .map(|x| {
                    let cells = x.iter().zip(&xs[1]);
                    cells
                        .map(|(x, x2)| if x2.is_nan() { f64::NAN } else { *x })
                        .collect()
                })
                .collect();
            let cell = |cell: &MatrixCell| match cell {
                MatrixCell::Finite(value) => value.to_bits(),
                MatrixCell::Missing(_) => panic!("a correlation is missing"),
            };
            for (weight, w) in [("", &ones), ("[aw=w]", &w)] {
                let commands = format!(
                    "correlate x1-x{k} {weight}\nmatrix C = r(C)\n\
                     estpost correlate x1-x{k} {weight}, matrix\nmatrix R = e(rho)\n\
                     estpost correlate x1-x{k} {weight}\nmatrix F = e(rho)\n"
                );
                session.run_script(&commands).unwrap();
                let matrix = |name: &str| session.matrix(name).unwrap().values.clone();
                let (c, r, first) = (matrix("C"), matrix("R"), matrix("F"));
                let mut pairs = r.iter();
                for i in 0..k {
                    for j in i..k {
                        let found = pairs.next().unwrap();
                        if i == j {
                            continue;
                        }
                        let [xx, yy, xy] = plain(&xs[i], &xs[j], w);
                        let wanted = (xy / (xx * yy).sqrt()).to_bits();
                        assert_eq!(cell(found), wanted, "estpost {i} {j} {weight}");
                        if i == 0 {
                            assert_eq!(cell(&first[j - 1]), wanted, "estpost {j} {weight}");
                        }
                        let [xx, yy, xy] = plain(&complete[i], &complete[j], w);
                        let wanted = (xy / (xx * yy).sqrt()).to_bits();
                        assert_eq!(cell(&c[i * k + j]), wanted, "correlate {i} {j} {weight}");
                    }
                }
            }
        }
    }

    fn numbers_of(session: &StataSession, name: &str) -> Vec<f64> {
        let column = session.dataset().variable(name).unwrap().data();
        column.values_or_nan(&vec![true; session.dataset().n_obs()])
    }

    #[test]
    fn several_threads_find_the_same_sums() {
        let n = MANY_NUMBERS / 30;
        let column = |j: usize| {
            let cell = move |i: usize| {
                let x = ((i * 7919 + j * 104_729) % 1_000_003) as f64 / 1e3;
                if j % 11 == 3 && i.is_multiple_of(9) {
                    f64::NAN
                } else {
                    x
                }
            };
            (0..n).map(cell).collect()
        };
        let columns: Vec<Vec<f64>> = (0..45).map(column).collect();
        let weights: Vec<f64> = (0..n).map(|i| (i % 13) as f64 / 7.0).collect();
        for weights in [None, Some(&weights[..])] {
            let one = sums_of_pairs(1, &columns, weights);
            assert_eq!(one, sums_of_pairs(4, &columns, weights));
            let x: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
            let first = vec![x[0]; x.len()];
            let beside = sums_side_by_side(4, &x, &first, weights);
            for (j, both) in beside.iter().enumerate() {
                assert_eq!(*both, one[place_of_pair(j, 0)], "{j}");
            }
        }
    }
}
