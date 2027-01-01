//! Sums of products of the columns of a matrix, cell by cell with the bits of a plain loop over
//! its rows, on several threads.

use rustata_mata::indicator_products::IndicatorProducts;

use crate::parallel::for_each_task;

/// The threads that a task of about so many additions is worth.
fn threads_for(additions: usize, threads: usize) -> usize {
    if additions < 8_000_000 { 1 } else { threads }
}

/// The sums over `items` of `left[a] * right[b]`, a `q` by `q` matrix stored by row; `fill` writes
/// the two factors of an item. Each cell adds its products one item after the other, so it has the
/// bits of a plain loop over the items. With `upper`, the cells below the diagonal stay zero.
pub(super) fn sum_products<T: Sync>(
    threads: usize,
    items: &[T],
    q: usize,
    upper: bool,
    fill: impl Fn(&T, &mut [f64], &mut [f64]) + Sync,
) -> Vec<f64> {
    /// About so many cells stay in the cache of a processor.
    const CELLS: usize = 32_768;
    /// Every part computes the factors again, which costs as much as a few rows of the result.
    const FEWEST_ROWS: usize = 16;
    let mut sums = vec![0.0; q * q];
    if q == 0 {
        return sums;
    }
    let threads = threads_for(items.len() * q * q, threads);
    let mut part = (CELLS / q).min(q);
    if threads > 1 {
        part = part.min(q.div_ceil(4 * threads));
    }
    let part = part.max(FEWEST_ROWS);
    let parts = sums.chunks_mut(part * q).enumerate().collect();
    for_each_task(threads, parts, |(number, cells): (usize, &mut [f64])| {
        add_products(items, q, number * part, upper, cells, &fill);
    });
    sums
}

/// The rows of the matrix of [`sum_products`] from `first` on that `sums` holds.
fn add_products<T>(
    items: &[T],
    q: usize,
    first: usize,
    upper: bool,
    sums: &mut [f64],
    fill: impl Fn(&T, &mut [f64], &mut [f64]),
) {
    /// How many items are added to a cell at once.
    const STEP: usize = 4;
    // The factors of a few items at a time stay in the cache while all cells take them.
    let block = STEP * (4_096 / q).clamp(1, 32);
    let (mut left, mut right) = (vec![0.0; block * q], vec![0.0; block * q]);
    for items in items.chunks(block) {
        let n = items.len();
        let factors = left.chunks_exact_mut(q).zip(right.chunks_exact_mut(q));
        for (item, (left, right)) in items.iter().zip(factors) {
            fill(item, left, right);
        }
        // Items that are missing at the end count as zeros, which do not change a sum.
        left[n * q..].fill(0.0);
        right[n * q..].fill(0.0);
        rustata_mata::wide::wide(
            #[inline(always)]
            || {
                for (a, cells) in (first..).zip(sums.chunks_exact_mut(q)) {
                    let from = if upper { a } else { 0 };
                    let cells = &mut cells[from..];
                    let steps = left
                        .chunks_exact(STEP * q)
                        .zip(right.chunks_exact(STEP * q));
                    for (l, r) in steps.take(n.div_ceil(STEP)) {
                        let (l0, l1, l2, l3) = (l[a], l[q + a], l[2 * q + a], l[3 * q + a]);
                        let (r0, r) = r.split_at(q);
                        let (r1, r) = r.split_at(q);
                        let (r2, r3) = r.split_at(q);
                        let r01 = r0[from..].iter().zip(&r1[from..]);
                        let r23 = r2[from..].iter().zip(&r3[from..]);
                        for (cell, ((r0, r1), (r2, r3))) in cells.iter_mut().zip(r01.zip(r23)) {
                            *cell = *cell + l0 * r0 + l1 * r1 + l2 * r2 + l3 * r3;
                        }
                    }
                }
            },
        );
    }
}

/// What a cell of [`sum_indicators`] takes, where a cell of the plain loop takes one per row.
/// Measured: about 40 for each row of its two levels, and 8,000 for the powers of two on the way.
fn cell_cost(memberships: usize, q: usize) -> usize {
    8_000 + 80 * memberships / q.max(1)
}

/// Whether [`sum_indicators`] is faster than the plain loop for rows with so many levels each.
pub(super) fn favors_indicators(n_rows: usize, levels_per_row: usize, q: usize) -> bool {
    cell_cost(n_rows * levels_per_row, q) <= n_rows
}

/// The upper triangle of [`sum_products`] for columns with one value in the rows of a level and
/// one in all others. `left` and `right` have these values, for the others first, and `members`
/// the rows of each level in ascending order. `None` for more rows than it can count.
pub(super) fn sum_indicators(
    threads: usize,
    n_rows: usize,
    members: &[Vec<usize>],
    [left, right]: [&[[f64; 2]]; 2],
) -> Option<Vec<f64>> {
    let q = members.len();
    let rows_of = members.iter().map(|rows| rows.iter().copied());
    let products = IndicatorProducts::new(n_rows, rows_of, left, right)?;
    let mut sums = vec![0.0; q * q];
    let memberships: usize = members.iter().map(Vec::len).sum();
    let threads = threads_for(q * q / 2 * cell_cost(memberships, q), threads);
    let rows = sums.chunks_exact_mut(q).enumerate().collect();
    for_each_task(threads, rows, |(a, cells): (usize, &mut [f64])| {
        for (b, cell) in cells.iter_mut().enumerate().skip(a) {
            *cell = products.sum(a, b);
        }
    });
    Some(sums)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draws(seed: u64) -> impl FnMut(usize) -> usize {
        let mut state = seed;
        move |n| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            ((state >> 33) as usize) % n
        }
    }

    #[test]
    fn products_have_the_bits_of_a_loop_over_the_items() {
        let mut draw = draws(3);
        for (n, q) in [(0, 2), (1, 1), (7, 5), (130, 33), (60, 150), (900, 70)] {
            let mut items: Vec<Vec<f64>> = Vec::new();
            for _ in 0..n {
                items.push(
                    (0..2 * q)
                        .map(|_| draw(1 << 30) as f64 / 7.0 - 9e7)
                        .collect(),
                );
            }
            for upper in [false, true] {
                let mut wanted = vec![0.0; q * q];
                for item in &items {
                    for a in 0..q {
                        for b in if upper { a } else { 0 }..q {
                            wanted[a * q + b] += item[a] * item[q + b];
                        }
                    }
                }
                for threads in [1, 3, 16] {
                    let fill = |item: &Vec<f64>, left: &mut [f64], right: &mut [f64]| {
                        left.copy_from_slice(&item[..q]);
                        right.copy_from_slice(&item[q..]);
                    };
                    let found = sum_products(threads, &items, q, upper, fill);
                    assert!(
                        found
                            .iter()
                            .map(|v| v.to_bits())
                            .eq(wanted.iter().map(|v| v.to_bits())),
                        "{n} items, {q} columns, {threads} threads"
                    );
                }
            }
        }
    }

    /// Two variables with levels of very different sizes.
    #[test]
    fn indicators_have_the_bits_of_the_plain_loop() {
        let mut draw = draws(17);
        let (n, levels) = (40_000, [150, 60]);
        let q = levels[0] + levels[1];
        let rows: Vec<[usize; 2]> = (0..n)
            .map(|_| {
                let most = 1 + draw(levels[0]);
                [draw(most), levels[0] + draw(levels[1])]
            })
            .collect();
        let mut members = vec![Vec::new(); q];
        for (row, places) in rows.iter().enumerate() {
            for &place in places {
                members[place].push(row);
            }
        }
        let share = |rows: &Vec<usize>| rows.len() as f64 / n as f64;
        let right: Vec<[f64; 2]> = members
            .iter()
            .map(|rows| [0.0 - share(rows), 1.0 - share(rows)])
            .collect();
        let scale = 1.0 / (n as f64 * n as f64);
        let left: Vec<[f64; 2]> = right.iter().map(|r| r.map(|r| scale * r)).collect();
        let wanted = sum_products(1, &rows, q, true, |places, l, r| {
            for (cells, values) in [(l, &left), (r, &right)] {
                for (place, (cell, values)) in cells.iter_mut().zip(values).enumerate() {
                    *cell = values[usize::from(places.contains(&place))];
                }
            }
        });
        for threads in [1, 8] {
            let found = sum_indicators(threads, n, &members, [&left, &right]).unwrap();
            assert!(
                found
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(wanted.iter().map(|v| v.to_bits()))
            );
        }
        assert!(favors_indicators(n, 2, q));
        assert!(!favors_indicators(500, 2, q));
        assert!(!favors_indicators(n, 2, 20));
    }
}
