//! Gauss-Jordan elimination of large tables.
//!
//! Every step takes multiples of one row from all others. Here up to [`WAITING`] steps wait, and then
//! their changes are made tile by tile, so that the cells stay in the cache. Only the next pivot column
//! and the pivot rows are needed earlier. Every cell gets the same changes in the same order as with one
//! step after the other, so it ends with the same bits. Only the sign of a zero may differ.
//!
//! That needs finite numbers: a waiting change leaves out zeros, but a zero times infinity is one. So
//! before a step with a factor or a pivot row that is not finite, the waiting changes are made, and
//! one step follows the other from there on.

use faer::traits::pulp::{Arch, Simd, WithSimd};

/// Steps whose changes are made at once.
const TOGETHER: usize = 8;
const WAITING: usize = 64;
/// Cells that are changed side by side, enough to keep the processor's arithmetic units busy.
const LANES: usize = 32;
/// Blocks of [`LANES`] columns in a tile: those of [`TOGETHER`] steps fit the first-level cache.
const BLOCKS: usize = 4;
/// Rows in a tile. It fits the second-level cache.
const ROWS: usize = 64;
/// With fewer rows, one step after the other is as fast.
const FEW_ROWS: usize = 24;

/// By step and row, the multiples that have to be taken from [`TOGETHER`] rows.
type Factors = [[f64; TOGETHER]; WAITING];
/// The rows of the waiting steps in [`LANES`] columns.
type Pivots = [[f64; LANES]; WAITING];

/// What to do with a column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pivot {
    Use,
    Skip,
    /// End here. The table is not finished.
    Stop,
}

/// Which part of the result is needed.
#[derive(Debug, Clone, Copy)]
pub struct Wanted {
    /// The pivots are in the columns before this one.
    pub among: usize,
    /// The rows with a pivot before this column are not needed, and may be left unfinished.
    pub from: usize,
    /// Whether a factor that is no number changes its row.
    pub spreads: bool,
}

/// Turns the first columns of `table`, stored by row with `cols` columns, into those of an identity
/// matrix, one after the other. `judge` gets a column and the largest size of a cell that can be its
/// pivot. Returns the pivot columns, `None` after [`Pivot::Stop`].
#[inline(never)]
#[must_use]
pub fn eliminate(
    table: &mut [f64],
    cols: usize,
    wanted: Wanted,
    judge: impl Fn(usize, f64) -> Pivot,
) -> Option<Vec<usize>> {
    let rows = table.len().checked_div(cols).unwrap_or(0);
    if rows < FEW_ROWS || !are_finite(table) {
        return one_after_the_other(table, cols, wanted, judge, 0, Vec::new());
    }
    let mut pivots = Vec::new();
    let mut undivided = vec![0.0; cols];
    let mut waiting = Waiting::new(rows, cols);
    let mut column = vec![[0.0; TOGETHER]; rows.div_ceil(TOGETHER)];
    let mut first_skipped = wanted.among;
    // The rows before this one are not needed any more.
    let mut first_row = 0;
    for c in 0..wanted.among {
        let done = pivots.len();
        if done >= rows {
            break;
        }
        waiting.column_now(table, c, first_row, &mut column);
        let values = column.as_flattened_mut();
        let (mut at, mut best) = (done, values[done].abs());
        for (row, value) in values[..rows].iter().enumerate().skip(done + 1) {
            if value.abs() > best {
                (at, best) = (row, value.abs());
            }
        }
        match judge(c, best) {
            Pivot::Use => {}
            Pivot::Skip => {
                first_skipped = first_skipped.min(c);
                continue;
            }
            Pivot::Stop => return None,
        }
        if !are_finite(&values[first_row..rows]) {
            waiting.take_from_all(table, first_row);
            return one_after_the_other(table, cols, wanted, judge, c, pivots);
        }
        if at != done {
            let (upper, lower) = table.split_at_mut(at * cols);
            upper[done * cols..][..cols].swap_with_slice(&mut lower[..cols]);
            waiting.swap(done, at);
            values.swap(done, at);
        }
        if waiting.count == 0 {
            (waiting.from, waiting.to) = (c.min(first_skipped), 0);
        }
        let row = &mut table[done * cols..][..cols];
        waiting.take_from_one(row, done);
        let pivot = row[c];
        undivided.copy_from_slice(row);
        row[waiting.from..].iter_mut().for_each(|v| *v /= pivot);
        if !are_finite(row) {
            row.copy_from_slice(&undivided);
            waiting.take_from_all(table, first_row);
            return one_after_the_other(table, cols, wanted, judge, c, pivots);
        }
        if c < wanted.from {
            first_row = done + 1;
        }
        values[done] = 0.0;
        waiting.push(row, &column);
        pivots.push(c);
        if waiting.count == WAITING {
            waiting.take_from_all(table, first_row);
        }
    }
    waiting.take_from_all(table, first_row);
    Some(pivots)
}

fn are_finite(values: &[f64]) -> bool {
    values.iter().all(|v| v.is_finite())
}

/// The steps from column `first` on, after those with the `pivots`.
fn one_after_the_other(
    table: &mut [f64],
    cols: usize,
    wanted: Wanted,
    judge: impl Fn(usize, f64) -> Pivot,
    first: usize,
    mut pivots: Vec<usize>,
) -> Option<Vec<usize>> {
    let rows = table.len().checked_div(cols).unwrap_or(0);
    let mut pivot_row = Vec::with_capacity(cols);
    for c in first..wanted.among {
        let done = pivots.len();
        if done >= rows {
            break;
        }
        let (mut at, mut best) = (done, table[done * cols + c].abs());
        for row in done + 1..rows {
            let size = table[row * cols + c].abs();
            if size > best {
                (at, best) = (row, size);
            }
        }
        match judge(c, best) {
            Pivot::Use => {}
            Pivot::Skip => continue,
            Pivot::Stop => return None,
        }
        if at != done {
            let (upper, lower) = table.split_at_mut(at * cols);
            upper[done * cols..][..cols].swap_with_slice(&mut lower[..cols]);
        }
        let row = &mut table[done * cols..][..cols];
        let pivot = row[c];
        row.iter_mut().for_each(|v| *v /= pivot);
        pivot_row.clear();
        pivot_row.extend_from_slice(row);
        let first_used = pivot_row.iter().position(|v| *v != 0.0).unwrap_or(0);
        for (at, row) in table.chunks_exact_mut(cols).enumerate() {
            let f = row[c];
            if at != done && f != 0.0 && (wanted.spreads || !f.is_nan()) {
                // Zeros change nothing, unless the factor is infinite.
                let first = if f.is_finite() { first_used } else { 0 };
                for (v, pivot) in row[first..].iter_mut().zip(&pivot_row[first..]) {
                    *v -= f * pivot;
                }
            }
        }
        pivots.push(c);
    }
    Some(pivots)
}

/// Rows whose multiples have to be taken from other rows.
struct Waiting {
    cols: usize,
    count: usize,
    /// Outside of these columns all waiting rows are zero.
    from: usize,
    to: usize,
    /// For each block of columns.
    pivots: Vec<Pivots>,
    /// For each block of rows.
    factors: Vec<Factors>,
}

impl Waiting {
    fn new(rows: usize, cols: usize) -> Self {
        Self {
            cols,
            count: 0,
            from: 0,
            to: 0,
            pivots: vec![[[0.0; LANES]; WAITING]; cols.div_ceil(LANES)],
            factors: vec![[[0.0; TOGETHER]; WAITING]; rows.div_ceil(TOGETHER)],
        }
    }

    /// Adds a row and its multiples.
    fn push(&mut self, row: &[f64], factors: &[[f64; TOGETHER]]) {
        for (block, cells) in self.pivots.iter_mut().zip(row.chunks(LANES)) {
            block[self.count][..cells.len()].copy_from_slice(cells);
        }
        for (block, factors) in self.factors.iter_mut().zip(factors) {
            block[self.count] = *factors;
        }
        let used = row.iter().rposition(|v| *v != 0.0);
        self.to = self.to.max(used.map_or(0, |last| last + 1));
        self.count += 1;
    }

    /// Exchanges the multiples of two rows.
    fn swap(&mut self, a: usize, b: usize) {
        for step in 0..self.count {
            let of_a = self.factors[a / TOGETHER][step][a % TOGETHER];
            let of_b = &mut self.factors[b / TOGETHER][step][b % TOGETHER];
            let of_b = std::mem::replace(of_b, of_a);
            self.factors[a / TOGETHER][step][a % TOGETHER] = of_b;
        }
    }

    /// Column `c` of the table with all changes, from the block of rows with `first_row` on.
    fn column_now(
        &self,
        table: &[f64],
        c: usize,
        first_row: usize,
        column: &mut [[f64; TOGETHER]],
    ) {
        let first = first_row / TOGETHER;
        let cells = table[first * TOGETHER * self.cols..].chunks(TOGETHER * self.cols);
        for (values, rows) in column[first..].iter_mut().zip(cells) {
            for (value, row) in values.iter_mut().zip(rows.chunks_exact(self.cols)) {
                *value = row[c];
            }
        }
        if c >= self.from && c < self.to {
            Arch::new().dispatch(ColumnNow {
                factors: &self.factors[first..],
                pivots: &self.pivots[c / LANES][..self.count],
                lane: c % LANES,
                column: &mut column[first..],
            });
        }
    }

    /// Makes the changes in one row. It gets no more of the waiting ones.
    fn take_from_one(&mut self, row: &mut [f64], at: usize) {
        let mut factors = [[0.0; TOGETHER]; WAITING];
        for (to, all) in factors[..self.count]
            .iter_mut()
            .zip(&mut self.factors[at / TOGETHER])
        {
            to[0] = std::mem::take(&mut all[at % TOGETHER]);
        }
        self.take_from(row, std::slice::from_ref(&factors));
    }

    /// Makes all changes from the block of rows with `first_row` on.
    fn take_from_all(&mut self, table: &mut [f64], first_row: usize) {
        let first = first_row / TOGETHER;
        self.take_from(
            &mut table[first * TOGETHER * self.cols..],
            &self.factors[first..],
        );
        self.count = 0;
    }

    fn take_from(&self, rows: &mut [f64], factors: &[Factors]) {
        let blocks = self.from / LANES..self.to.div_ceil(LANES);
        if self.count == 0 || blocks.is_empty() {
            return;
        }
        let tiles = rows.chunks_mut(ROWS * self.cols);
        for (rows, factors) in tiles.zip(factors.chunks(ROWS / TOGETHER)) {
            Arch::new().dispatch(TakeAway {
                rows,
                cols: self.cols,
                factors,
                pivots: &self.pivots,
                blocks: blocks.clone(),
                count: self.count,
            });
        }
    }
}

/// Brings the cells of one column up to date.
struct ColumnNow<'a> {
    factors: &'a [Factors],
    pivots: &'a [[f64; LANES]],
    lane: usize,
    column: &'a mut [[f64; TOGETHER]],
}

impl WithSimd for ColumnNow<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        for (values, factors) in self.column.iter_mut().zip(self.factors) {
            // A whole number of vectors for every `S`.
            for (at, v) in S::as_mut_simd_f64s(values).0.iter_mut().enumerate() {
                let mut now = *v;
                for (factors, pivot) in factors.iter().zip(self.pivots) {
                    let pivot = simd.splat_f64s(pivot[self.lane]);
                    let f = S::as_simd_f64s(factors).0[at];
                    now = simd.sub_f64s(now, simd.mul_f64s(f, pivot));
                }
                *v = now;
            }
        }
    }
}

/// Makes all waiting changes in a few rows.
///
/// Closures would be compiled without the instruction set, so there is none in here.
struct TakeAway<'a> {
    rows: &'a mut [f64],
    cols: usize,
    factors: &'a [Factors],
    pivots: &'a [Pivots],
    blocks: std::ops::Range<usize>,
    count: usize,
}

impl WithSimd for TakeAway<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        for first in self.blocks.clone().step_by(BLOCKS) {
            let end = self.blocks.end.min(first + BLOCKS);
            for step in (0..self.count).step_by(TOGETHER) {
                let steps = TOGETHER.min(self.count - step);
                for (at, row) in self.rows.chunks_exact_mut(self.cols).enumerate() {
                    let factors = &self.factors[at / TOGETHER][step..][..steps];
                    let mut used = [(0, 0.0); TOGETHER];
                    let mut count = 0;
                    for (i, factors) in factors.iter().enumerate() {
                        used[count] = (step + i, factors[at % TOGETHER]);
                        count += usize::from(used[count].1 != 0.0);
                    }
                    let used = &used[..count];
                    if used.is_empty() {
                        continue;
                    }
                    let cells = row[first * LANES..].chunks_mut(LANES);
                    for (cells, pivots) in cells.zip(&self.pivots[first..end]) {
                        if let Ok(cells) = <&mut [f64; LANES]>::try_from(&mut *cells) {
                            take_from_cells(simd, cells, pivots, used);
                        } else {
                            let mut whole = [0.0; LANES];
                            whole[..cells.len()].copy_from_slice(cells);
                            take_from_cells(simd, &mut whole, pivots, used);
                            cells.copy_from_slice(&whole[..cells.len()]);
                        }
                    }
                }
            }
        }
    }
}

/// Eight vectors at a time stay in registers.
#[inline(always)]
fn take_from_cells<S: Simd>(
    simd: S,
    cells: &mut [f64; LANES],
    pivots: &Pivots,
    used: &[(usize, f64)],
) {
    let cells = S::as_mut_simd_f64s(cells).0;
    let (eights, rest) = cells.as_chunks_mut::<8>();
    for (at, cells) in eights.iter_mut().enumerate() {
        let mut now = *cells;
        for (step, f) in used {
            let f = simd.splat_f64s(*f);
            let pivots = &S::as_simd_f64s(&pivots[*step]).0[at * 8..][..8];
            for i in 0..8 {
                now[i] = simd.sub_f64s(now[i], simd.mul_f64s(f, pivots[i]));
            }
        }
        *cells = now;
    }
    // Fewer than eight vectors, on processors with long ones.
    let done = eights.len() * 8;
    for (i, cell) in rest.iter_mut().enumerate() {
        for (step, f) in used {
            let pivot = S::as_simd_f64s(&pivots[*step]).0[done + i];
            *cell = simd.sub_f64s(*cell, simd.mul_f64s(simd.splat_f64s(*f), pivot));
        }
    }
}

/// Takes from each row of `table` the multiples `factors` (as many in each row as there are rows in
/// `others`) of the rows of `others`, one after the other.
#[inline(never)]
pub fn take_multiples(table: &mut [f64], cols: usize, factors: &[f64], others: &[f64]) {
    let rows = table.len().checked_div(cols).unwrap_or(0);
    let count = others.len().checked_div(cols).unwrap_or(0);
    if rows == 0 || count == 0 {
        return;
    }
    if !are_finite(factors) || !are_finite(others) {
        for (row, factors) in table
            .chunks_exact_mut(cols)
            .zip(factors.chunks_exact(count))
        {
            for (f, other) in factors.iter().zip(others.chunks_exact(cols)) {
                if *f != 0.0 {
                    for (v, other) in row.iter_mut().zip(other) {
                        *v -= f * other;
                    }
                }
            }
        }
        return;
    }
    let mut waiting = Waiting::new(rows, cols);
    let mut of_step = vec![[0.0; TOGETHER]; rows.div_ceil(TOGETHER)];
    for (step, other) in others.chunks_exact(cols.max(1)).enumerate() {
        let factors = factors.iter().skip(step).step_by(count);
        for (to, f) in of_step.as_flattened_mut().iter_mut().zip(factors) {
            *to = *f;
        }
        waiting.push(other, &of_step);
        if waiting.count == WAITING || step + 1 == count {
            waiting.take_from_all(table, 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Numbers(u64);

    impl Numbers {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        }
    }

    /// One step after the other.
    fn plain(
        table: &mut [f64],
        cols: usize,
        among: usize,
        spreads: bool,
        judge: impl Fn(usize, f64) -> Pivot,
    ) -> Option<Vec<usize>> {
        let mut rows: Vec<Vec<f64>> = table.chunks(cols).map(<[f64]>::to_vec).collect();
        let mut pivots = Vec::new();
        for c in 0..among {
            let done = pivots.len();
            if done >= rows.len() {
                break;
            }
            let (mut at, mut best) = (done, rows[done][c].abs());
            for (i, row) in rows.iter().enumerate().skip(done + 1) {
                if row[c].abs() > best {
                    (at, best) = (i, row[c].abs());
                }
            }
            match judge(c, best) {
                Pivot::Use => {}
                Pivot::Skip => continue,
                Pivot::Stop => return None,
            }
            rows.swap(done, at);
            let pivot = rows[done][c];
            rows[done].iter_mut().for_each(|v| *v /= pivot);
            let pivot = rows[done].clone();
            for (i, row) in rows.iter_mut().enumerate() {
                let f = row[c];
                if i != done && f != 0.0 && (spreads || !f.is_nan()) {
                    for (v, p) in row.iter_mut().zip(&pivot) {
                        *v -= f * p;
                    }
                }
            }
            pivots.push(c);
        }
        for (to, from) in table.iter_mut().zip(rows.iter().flatten()) {
            *to = *from;
        }
        Some(pivots)
    }

    /// Zeros with different signs are the same here, and so are values that are no number.
    fn assert_same(a: &[f64], b: &[f64], what: &str) {
        let bits = |v: &f64| if v.is_nan() { 1 } else { (v + 0.0).to_bits() };
        for (at, (a, b)) in a.iter().zip(b).enumerate() {
            assert_eq!(bits(a), bits(b), "{what}, cell {at}: {a} {b}");
        }
    }

    #[test]
    fn steps_together_have_the_bits_of_one_after_the_other() {
        let mut numbers = Numbers(11);
        for (rows, cols) in [
            (0, 5),
            (1, 1),
            (1, 9),
            (3, 2),
            (7, 14),
            (8, 16),
            (9, 40),
            (17, 34),
            (30, 20),
            (25, 26),
            (33, 300),
            (70, 95),
            (64, 70),
            // One more row than steps wait.
            (65, 90),
            (150, 301),
        ] {
            for kind in 0..13 {
                let mut table: Vec<f64> = (0..rows * cols).map(|_| numbers.next()).collect();
                for (at, v) in table.iter_mut().enumerate() {
                    let (row, col) = (at / cols, at % cols);
                    match kind {
                        1 => *v = f64::from(u8::from(row % 7 == col % 7)) * v.signum(),
                        2 if col % 3 == 1 => *v *= 1e-14,
                        3 => *v = (*v * 3.0).round(),
                        4 if at == rows * cols / 2 => *v = f64::NAN,
                        5 => *v *= 10_f64.powi((row % 9) as i32 * 30 - 120),
                        // Numbers that are infinite after a few steps: a tiny pivot in the row of a
                        // huge cell, huge cells that are multiplied, and a pivot of zero.
                        6 | 7 if row > 10 && col <= 10 => *v = 0.0,
                        6 if row == 10 && col == 10 => *v = 1e-20,
                        6 if row == 10 && col % 9 == 3 => *v = 1e300,
                        7 if row == 10 && col == 10 => *v = 0.0,
                        8 if (row * 7 + col) % 41 == 5 => *v *= 1e300,
                        9 if row % 6 == 2 => *v *= 1e200,
                        9 if col % 5 == 1 => *v *= 1e200,
                        10 if col == cols / 3 => *v = 0.0,
                        // A pivot of zero in the first step after the waiting ones.
                        11 if col == WAITING => *v = 0.0,
                        // Two steps make a cell of a finished row infinite and then no number. It is
                        // a factor later, in a column where the pivot is an ordinary number.
                        12 => {
                            *v = match (row, col) {
                                (2, 10 | 11) => 1e100,
                                (10, 10) | (11, 11) => 1e-50,
                                (10, 11) => 0.0,
                                (10, 40) => 1e200,
                                (11, 40) => -1e200,
                                _ if col < row => 0.0,
                                _ if col == row => 1.0,
                                _ => *v,
                            }
                        }
                        _ => {}
                    }
                }
                for among in [cols, cols.div_ceil(2)] {
                    for (spreads, fail) in [
                        (false, Pivot::Skip),
                        (true, Pivot::Stop),
                        (false, Pivot::Use),
                        (true, Pivot::Use),
                    ] {
                        let judge = |_: usize, best: f64| {
                            if !best.is_finite() || best <= 1e-11 {
                                fail
                            } else {
                                Pivot::Use
                            }
                        };
                        let (mut a, mut b) = (table.clone(), table.clone());
                        let expected = plain(&mut b, cols, among, spreads, judge);
                        for from in [0, among / 3, among] {
                            let what = format!("{rows} x {cols}, kind {kind}, {among} from {from}");
                            let wanted = Wanted {
                                among,
                                from,
                                spreads,
                            };
                            a.copy_from_slice(&table);
                            let found = eliminate(&mut a, cols, wanted, judge);
                            assert_eq!(found, expected, "{what}");
                            if let Some(pivots) = found {
                                let first = pivots.partition_point(|&pivot| pivot < from) * cols;
                                assert_same(&a[first..], &b[first..], &what);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn multiples_are_taken_in_order() {
        let mut numbers = Numbers(3);
        for (rows, count, cols) in [(4, 1, 3), (5, 8, 40), (9, 21, 300), (3, 0, 7), (0, 3, 2)] {
            let table: Vec<f64> = (0..rows * cols).map(|_| numbers.next()).collect();
            let others: Vec<f64> = (0..count * cols).map(|_| numbers.next()).collect();
            let mut factors: Vec<f64> = (0..rows * count).map(|_| numbers.next()).collect();
            factors.iter_mut().step_by(5).for_each(|f| *f = 0.0);
            let others_with_zeros: Vec<f64> = others
                .iter()
                .enumerate()
                .map(|(at, v)| if at % cols > cols / 2 { 0.0 } else { *v })
                .collect();
            for (others, wrong) in [
                (&others, None),
                (&others_with_zeros, None),
                (&others_with_zeros, Some(f64::INFINITY)),
                (&others_with_zeros, Some(f64::NAN)),
            ] {
                let (mut table, mut factors) = (table.clone(), factors.clone());
                if let Some(wrong) = wrong {
                    factors
                        .iter_mut()
                        .skip(1)
                        .step_by(7)
                        .for_each(|f| *f = wrong);
                }
                let mut expected = table.clone();
                for (row, cells) in expected.chunks_mut(cols).enumerate() {
                    for i in 0..count {
                        let f = factors[row * count + i];
                        for (v, other) in cells.iter_mut().zip(&others[i * cols..]) {
                            *v -= if f == 0.0 { 0.0 } else { f * other };
                        }
                    }
                }
                take_multiples(&mut table, cols, &factors, others);
                assert_same(&table, &expected, "multiples");
            }
        }
    }
}
