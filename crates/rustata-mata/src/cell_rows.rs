//! A few rows with the products of many.
//!
//! In a design of factors and a few covariates, the rows of a cell (those with equal levels of all
//! factors) differ in nothing but the covariates. A rotation of these rows changes no sum of
//! products of two columns. The right one leaves the means of the cell in one row and what the
//! covariates vary around them in as many more as there are covariates; in all other rows the
//! covariates are zero, and a fit does not need them.

/// The rows of all cells, one cell after the other.
#[derive(Debug, Default)]
pub struct CellRows {
    /// The cell of each row.
    pub cells: Vec<usize>,
    /// 1 in the row with the means of a cell, which has the weight of the cell. A constant is 0 in
    /// all others, and their weight is 1.
    pub constant: Vec<f64>,
    pub weights: Vec<f64>,
    /// The covariates, one vector for each.
    pub columns: Vec<Vec<f64>>,
    /// What rounding took from `columns`. The means of a cell need it: those of a year around 2,000 can
    /// differ by less than the last digits of the year.
    pub rounded_off: Vec<Vec<f64>>,
    pub y: Vec<f64>,
}

/// A variable that varies in a cell by less than this share of its variation there after the earlier
/// ones are taken out is a sum of these up to rounding.
const ROUNDING: f64 = 1e-14;

/// The rows of `n_cells` cells. `cell_of_row` has all numbers up to `n_cells`, and the weights are
/// positive. Nothing if a value is no number or a result is too large for one.
#[inline(never)]
#[must_use]
pub fn rows_of_cells(
    cell_of_row: &[usize],
    n_cells: usize,
    weights: &[f64],
    columns: &[Vec<f64>],
    y: &[f64],
) -> Option<CellRows> {
    let mut starts = vec![0; n_cells + 1];
    for &cell in cell_of_row {
        starts[cell + 1] += 1;
    }
    for cell in 0..n_cells {
        starts[cell + 1] += starts[cell];
    }
    let (mut next, mut rows) = (starts.clone(), vec![0; cell_of_row.len()]);
    for (row, &cell) in cell_of_row.iter().enumerate() {
        rows[next[cell]] = row;
        next[cell] += 1;
    }

    let k = columns.len();
    let mut out = CellRows {
        columns: vec![Vec::new(); k],
        rounded_off: vec![Vec::new(); k],
        ..CellRows::default()
    };
    // What is left of each column in the cell, the last one that of `y`; the ones that became
    // vectors of length 1; and the coordinates of all columns along them.
    let mut rest: Vec<Vec<f64>> = vec![Vec::new(); k + 1];
    let mut is_unit = vec![false; k];
    let mut coordinates = vec![vec![0.0; k + 1]; k];
    let mut scales = vec![1.0; k + 1];
    let (mut shares, mut roots) = (Vec::new(), Vec::new());
    for cell in 0..n_cells {
        let rows = &rows[starts[cell]..starts[cell + 1]];
        let total: f64 = rows.iter().map(|&row| weights[row]).sum();
        shares.clear();
        shares.extend(rows.iter().map(|&row| weights[row] / total));
        roots.clear();
        roots.extend(rows.iter().map(|&row| weights[row].sqrt()));
        let mut push = |constant: f64, weight: f64, cells: &[f64], rounded_off: &[f64]| {
            out.cells.push(cell);
            out.constant.push(constant);
            out.weights.push(weight);
            out.y.push(cells[k]);
            for (column, cell) in out.columns.iter_mut().zip(cells) {
                column.push(*cell);
            }
            for (column, cell) in out.rounded_off.iter_mut().zip(rounded_off) {
                column.push(*cell);
            }
        };
        let columns = columns.iter().map(Vec::as_slice).chain([y]).zip(&mut rest);
        let means = columns.map(|(column, rest)| take_mean(column, rows, &shares, rest));
        let (means, rounded_off): (Vec<f64>, Vec<f64>) = means.unzip();
        push(1.0, total, &means, &rounded_off);
        for (rest, scale) in rest.iter_mut().zip(&mut scales) {
            for (v, root) in rest.iter_mut().zip(&roots) {
                *v *= root;
            }
            *scale = take_scale(rest)?;
        }

        for at in 0..=k {
            let (units, column) = rest.split_at_mut(at);
            let column = &mut column[0];
            let before = dot(column, column).sqrt();
            for to in &mut coordinates {
                to[at] = 0.0;
            }
            // The second time takes out what rounding left.
            for _ in 0..2 {
                let units = units.iter().zip(&mut coordinates).zip(&is_unit);
                for ((unit, to), _) in units.filter(|(_, is_unit)| **is_unit) {
                    let part = dot(unit, column);
                    to[at] += part;
                    for (v, unit) in column.iter_mut().zip(unit) {
                        *v -= part * unit;
                    }
                }
            }
            if at < k {
                let length = dot(column, column).sqrt();
                is_unit[at] = length > ROUNDING * before;
                if is_unit[at] {
                    coordinates[at][at] = length;
                    column.iter_mut().for_each(|v| *v /= length);
                }
            }
        }
        for (coordinates, _) in coordinates.iter().zip(&is_unit).filter(|(_, is)| **is) {
            let cells = coordinates.iter().zip(&scales).map(|(v, scale)| v * scale);
            push(0.0, 1.0, &cells.collect::<Vec<_>>(), &vec![0.0; k]);
        }
    }
    let are_numbers = |column: &Vec<f64>| column.iter().all(|v| v.is_finite());
    if !out.columns.iter().all(are_numbers) || !are_numbers(&out.y) || !are_numbers(&out.weights) {
        return None;
    }
    Some(out)
}

/// Divides a column by the power of two below its largest size, so that no sum of squares leaves the
/// range of numbers. That changes no digit. Returns the power, and nothing if a value is no number.
fn take_scale(column: &mut [f64]) -> Option<f64> {
    if !column.iter().all(|v| v.is_finite()) {
        return None;
    }
    let largest = column.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
    if largest == 0.0 {
        return Some(1.0);
    }
    // The bits of the exponent alone.
    let power = f64::from_bits(largest.to_bits() & f64::INFINITY.to_bits());
    let power = power.max(f64::MIN_POSITIVE);
    column.iter_mut().for_each(|v| *v /= power);
    Some(power)
}

/// Fills `rest` with the deviations from the mean in `rows`, whose weights are `shares` of 1. Returns
/// the mean and what rounding took from it. A variable that is constant there has deviations of
/// exactly zero.
fn take_mean(column: &[f64], rows: &[usize], shares: &[f64], rest: &mut Vec<f64>) -> (f64, f64) {
    let first = column[rows[0]];
    rest.clear();
    if rows.iter().all(|&row| column[row] == first) {
        rest.resize(rows.len(), 0.0);
        return (first, 0.0);
    }
    // The weights have to take part from the start: next to a huge value that weighs almost nothing,
    // all others would lose their digits.
    let of_shares = rows
        .iter()
        .zip(shares)
        .map(|(&row, share)| share * column[row]);
    let mean: f64 = of_shares.sum();
    rest.extend(rows.iter().map(|&row| column[row] - mean));
    let mut left = 0.0;
    // Twice, to take out what rounding left.
    for _ in 0..2 {
        let more: f64 = rest.iter().zip(shares).map(|(v, share)| share * v).sum();
        rest.iter_mut().for_each(|v| *v -= more);
        left += more;
    }
    let whole = mean + left;
    let added = whole - mean;
    (whole, (mean - (whole - added)) + (left - added))
}

/// A sum of products in eight parts, for the processor's wide registers.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut sums = [0.0; 8];
    for (a, b) in a.iter().zip(b) {
        for (sum, (a, b)) in sums.iter_mut().zip(a.iter().zip(b)) {
            *sum += a * b;
        }
    }
    let rest: f64 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f64>() + rest
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sums of products of all pairs of columns, in each cell.
    fn products(cells: &[usize], weights: &[f64], columns: &[&[f64]]) -> Vec<f64> {
        let n_cells = cells.iter().max().map_or(0, |last| last + 1);
        let pairs = columns.len() * columns.len();
        let mut sums = vec![0.0; n_cells * pairs];
        for (row, &cell) in cells.iter().enumerate() {
            for (i, a) in columns.iter().enumerate() {
                for (j, b) in columns.iter().enumerate() {
                    sums[cell * pairs + i * columns.len() + j] += weights[row] * a[row] * b[row];
                }
            }
        }
        sums
    }

    #[test]
    fn a_few_rows_have_the_products_of_all() {
        let mut state = 5_u64;
        let mut number = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        let n = 900;
        let mut cells: Vec<usize> = (0..n).map(|_| (number().powi(3) * 30.0) as usize).collect();
        // A cell with one row, and one with two.
        cells.extend([30, 31, 31]);
        let n = cells.len();
        let used: std::collections::BTreeSet<usize> = cells.iter().copied().collect();
        assert_eq!(used.len(), 32);
        let weights: Vec<f64> = (0..n).map(|row| 0.5 + (row % 4) as f64).collect();
        let x: Vec<f64> = (0..n).map(|_| 10.0 + number()).collect();
        let columns = vec![
            x.clone(),
            x.iter().map(|x| 3.0 * x - 1.0).collect(),
            (0..n).map(|_| number() - 0.5).collect(),
            cells.iter().map(|cell| 0.1 * *cell as f64).collect(),
            vec![0.0; n],
        ];
        let y: Vec<f64> = x.iter().map(|x| x + number()).collect();
        let found = rows_of_cells(&cells, 32, &weights, &columns, &y).expect("numbers");
        // The mean of each cell and the two columns that vary on their own. A sum of others gives no
        // row, nor does a column that is constant in the cells.
        assert!(found.cells.len() <= 32 * 3);
        assert!(found.columns[4].iter().all(|v| *v == 0.0));
        for (row, constant) in found.constant.iter().enumerate() {
            let expected = 0.1 * found.cells[row] as f64;
            assert_eq!(found.columns[3][row], expected * constant, "exact");
            assert_eq!(found.rounded_off[3][row], 0.0);
        }
        // Values of a million more, without rounding: the same rows but for the means.
        let part = |x: &f64| (x * 1024.0).round() / 1024.0;
        let small: Vec<f64> = x.iter().map(part).collect();
        let large = small.iter().map(|x| x + 1e6).collect();
        let found_large = rows_of_cells(&cells, 32, &weights, &[small, large], &y);
        let found_large = found_large.expect("numbers");
        let [small, large] = &found_large.columns[..] else {
            panic!("two columns")
        };
        for (row, constant) in found_large.constant.iter().enumerate() {
            let [low, low_large] = [0, 1].map(|column| found_large.rounded_off[column][row]);
            let apart = (large[row] - 1e6 * constant - small[row]) + (low_large - low);
            assert!(apart.abs() < 1e-14, "{apart:e}");
        }
        let all: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
        let few: Vec<&[f64]> = found.columns.iter().map(Vec::as_slice).collect();
        let ones = vec![1.0; n];
        for (a, b) in [
            (all[0], few[0]),
            (all[1], few[1]),
            (all[2], few[2]),
            (all[3], few[3]),
            (&ones[..], &found.constant[..]),
        ] {
            for (c, d) in all
                .iter()
                .zip(&few)
                .chain([(&&ones[..], &&found.constant[..])])
            {
                let before = products(&cells, &weights, &[a, c]);
                let after = products(&found.cells, &found.weights, &[b, d]);
                for (before, after) in before.iter().zip(&after) {
                    let size = before.abs().max(1.0);
                    assert!((before - after).abs() < 1e-12 * size, "{before} {after}");
                }
            }
            // `y` keeps its products with the covariates, but not its own square.
            let before = products(&cells, &weights, &[a, &y]);
            let after = products(&found.cells, &found.weights, &[b, &found.y]);
            for (before, after) in before.chunks(4).zip(after.chunks(4)) {
                assert!((before[1] - after[1]).abs() < 1e-11 * before[1].abs().max(1.0));
            }
        }
    }

    /// Sums of products of a cell with one row that is very uncertain, wherever that row is.
    #[test]
    fn a_huge_value_of_little_weight_takes_no_digits_from_the_others() {
        let n = 200;
        for size in [1e4, 1e8, 1e16, 1e40] {
            for place in [0, 77, n - 1] {
                let mut x: Vec<f64> = (1..n).map(|i| f64::from(i * 37 % 101) / 7.0).collect();
                let mut y: Vec<f64> = (1..n).map(|i| f64::from(i * 53 % 97) / 9.0).collect();
                let mut weights = vec![1.0; x.len()];
                x.insert(place as usize, size);
                y.insert(place as usize, -size);
                weights.insert(place as usize, 1.0 / size / size);
                let cells = vec![0; x.len()];
                let few = rows_of_cells(&cells, 1, &weights, &[x.clone()], &y).expect("numbers");
                assert_eq!(few.cells.len(), 2);
                let ones = vec![1.0; x.len()];
                let all = products(&cells, &weights, &[&ones, &x, &y]);
                let few = products(
                    &few.cells,
                    &few.weights,
                    &[&few.constant, &few.columns[0], &few.y],
                );
                // The square of `y` alone is not kept.
                for (all, few) in all.iter().zip(&few).take(8) {
                    let off = (all - few).abs() / all.abs();
                    assert!(off < 1e-14, "{size:e} in row {place}: {all} {few}");
                }
            }
        }
    }

    #[test]
    fn sizes_whose_squares_are_no_numbers_keep_their_variation() {
        let cells = [0, 0, 0, 0, 1, 1];
        let weights = [1.0, 2.0, 1.0, 4.0, 1.0, 1.0];
        let x = [3.0, -1.0, 2.0, 0.5, 1.0, -1.0];
        let y = [1.0, 2.0, 0.0, -1.0, 4.0, 5.0];
        let ordinary = rows_of_cells(&cells, 2, &weights, &[x.to_vec()], &y).expect("numbers");
        assert_eq!(ordinary.constant, [1.0, 0.0, 1.0, 0.0]);
        // Powers of two, so that every digit stays.
        for power in [-1000, -560, 520, 1000] {
            let size = 2.0_f64.powi(power);
            let scaled = x.iter().map(|x| x * size).collect();
            let found = rows_of_cells(&cells, 2, &weights, &[scaled], &y).expect("numbers");
            assert_eq!(found.y, ordinary.y, "2^{power}");
            for (found, ordinary) in found.columns[0].iter().zip(&ordinary.columns[0]) {
                assert_eq!(*found, ordinary * size, "2^{power}");
            }
        }
        for wrong in [f64::NAN, f64::INFINITY] {
            let x = vec![1.0, 2.0, wrong, 1.0, 1.0, 1.0];
            assert!(rows_of_cells(&cells, 2, &weights, &[x], &y).is_none());
        }
        // A deviation or its length is too large for a number.
        for x in [
            vec![-f64::MAX, f64::MAX, f64::MAX, f64::MAX, 0.0, 0.0],
            vec![f64::MAX, -f64::MAX, 0.0, 0.0, 0.0, 0.0],
        ] {
            assert!(rows_of_cells(&cells, 2, &weights, &[x], &y).is_none());
        }
        // One that is too large only with its weight.
        let x = vec![1e300, -1e300, 0.0, 0.0, 0.0, 0.0];
        let weights = [1e20, 1e20, 1.0, 1.0, 1.0, 1.0];
        assert!(rows_of_cells(&cells, 2, &weights, &[x], &y).is_none());
    }
}
