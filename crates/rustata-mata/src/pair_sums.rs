//! Sums of products over the rows of a table, for all pairs of its columns.

use std::ops::Range;

use faer::traits::pulp::{Arch, Simd, WithSimd};

/// Columns of a panel.
pub(crate) const WIDTH: usize = 8;
/// Columns of the left panel that a tile takes, few enough for its sums to stay in registers.
const HEIGHT: usize = 4;
/// Rows that are added to a tile at once: two panels of that length fit the first-level cache.
const ROWS: usize = 128;
/// A column is kept as a list of its cells if at most one row in this many is not zero.
const ROWS_PER_CELL: usize = 16;
/// Fewer columns are added so quickly that a search for zeros does not pay.
const MANY: usize = 32;

/// Where the weight of a row goes in the product of a pair, which decides about its last bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightOrder {
    /// `(w * x_a) * x_b` with `b <= a`.
    First,
    /// `(x_a * x_b) * w`.
    Last,
}

/// The sums of all pairs of columns.
pub struct PairSums {
    /// The sums of each pair of panels `(p, q)` with `q <= p`.
    sums: Vec<[[f64; WIDTH]; WIDTH]>,
    /// The place of each column in `sums`; empty if they are in their own order.
    places: Vec<usize>,
}

/// Number of pairs of panels for `k` columns.
fn pairs_of_panels(k: usize) -> usize {
    let panels = k.div_ceil(WIDTH);
    panels * (panels + 1) / 2
}

impl PairSums {
    /// Adds the products of the columns `0..k` over the rows to `start`; `column` gives the cells
    /// of a column and `w` the weights, one for each row. `start` is `0.0`, or `-0.0` for the bits
    /// of `Iterator::sum`.
    ///
    /// Each sum takes the rows one after the other and so has the bits of a plain loop. It is
    /// faster because many sums take a row together. Only the sign of a sum that is zero is open:
    /// with [`WeightOrder::Last`], columns such as the levels of a factor leave out their zeros.
    pub fn new<C: Iterator<Item = f64>>(
        k: usize,
        w: &[f64],
        order: WeightOrder,
        start: f64,
        column: impl Fn(usize) -> C,
    ) -> Self {
        // `w * x_a` could be infinite before it meets a zero, so the other order takes every row.
        if order == WeightOrder::Last
            && k >= MANY
            && let Some(sums) = Self::with_lists(k, w, start, &column)
        {
            return sums;
        }
        let mut sums = vec![[[start; WIDTH]; WIDTH]; pairs_of_panels(k)];
        match k {
            0 => {}
            // `add_few` is compiled by the calling crate, in the browser build for size.
            2.. if cfg!(target_arch = "wasm32") => {
                add_many((0..k).map(column).collect(), w, order, None, 0, &mut sums);
            }
            1 => add_few::<1, C>(&mut sums[0], w, order, column),
            2 => add_few::<2, C>(&mut sums[0], w, order, column),
            3 => add_few::<3, C>(&mut sums[0], w, order, column),
            4 => add_few::<4, C>(&mut sums[0], w, order, column),
            5 => add_few::<5, C>(&mut sums[0], w, order, column),
            6 => add_few::<6, C>(&mut sums[0], w, order, column),
            _ => add_many((0..k).map(column).collect(), w, order, None, 0, &mut sums),
        }
        Self {
            sums,
            places: Vec::new(),
        }
    }

    /// As [`Self::new`], but only the pairs of the columns from `first` on with those up to
    /// themselves; `get` gives `start` for the others. `first` starts a panel.
    pub(crate) fn from_column<C: Iterator<Item = f64>>(
        first: usize,
        k: usize,
        w: &[f64],
        order: WeightOrder,
        start: f64,
        column: impl Fn(usize) -> C,
    ) -> Self {
        if first == 0 {
            return Self::new(k, w, order, start, column);
        }
        debug_assert!(first.is_multiple_of(WIDTH));
        let mut sums = vec![[[start; WIDTH]; WIDTH]; pairs_of_panels(k)];
        let columns = (0..k).map(column).collect();
        add_many(columns, w, order, None, first / WIDTH, &mut sums);
        Self {
            sums,
            places: Vec::new(),
        }
    }

    /// The sums if many columns are zero on most rows, where a product with a zero adds nothing.
    /// `None` if that saves no time, or if a zero might meet an infinite or missing value.
    fn with_lists<C: Iterator<Item = f64>>(
        k: usize,
        w: &[f64],
        start: f64,
        column: &impl Fn(usize) -> C,
    ) -> Option<Self> {
        if !w.iter().all(|w| w.is_finite()) {
            return None;
        }
        let most = w.len() / ROWS_PER_CELL;
        // Reading a column in vain must cost little compared with the sums.
        let mut spare_rows = w.len() * pairs_of_panels(k) / 16;
        let (mut full, mut listed, mut cells) = (Vec::new(), Vec::new(), Vec::new());
        for j in 0..k {
            let first = cells.len();
            let is_short = column(j).zip(0u32..).all(|(x, row)| {
                x == 0.0 || {
                    cells.push((row, x));
                    x.is_finite() && cells.len() - first <= most
                }
            });
            if is_short {
                listed.push((j, first..cells.len()));
            } else {
                let rows_read = cells.last().map_or(0, |&(row, _)| row as usize + 1);
                spare_rows = spare_rows.checked_sub(rows_read)?;
                cells.truncate(first);
                full.push(j);
            }
        }
        if listed.is_empty() {
            return None;
        }
        let mut cells_of_row = vec![0u32; w.len()];
        for &(row, _) in &cells {
            cells_of_row[row as usize] += 1;
        }
        // A pair of cells, or a cell with a panel, takes at most as long as a row of two panels.
        let pairs = (cells_of_row.iter()).map(|&n| n as usize * (n as usize + 1) / 2);
        let work = pairs.sum::<usize>() + cells.len() * full.len().div_ceil(WIDTH);
        let saved = w.len() * (pairs_of_panels(k) - pairs_of_panels(full.len()));
        if work > saved / 2 {
            return None;
        }
        drop(cells_of_row);

        // The full columns come first, and the listed ones start with a panel of their own.
        let first_listed = full.len().next_multiple_of(WIDTH);
        let mut places = vec![0; k];
        for (place, &j) in full.iter().enumerate() {
            places[j] = place;
        }
        for (place, (j, _)) in (first_listed..).zip(&listed) {
            places[*j] = place;
        }
        let mut sums = vec![[[start; WIDTH]; WIDTH]; pairs_of_panels(full.len())];
        sums.resize(
            pairs_of_panels(first_listed + listed.len()),
            [[0.0; WIDTH]; WIDTH],
        );
        let columns_left = (listed.into_iter())
            .map(|(j, cells)| (places[j] as u32, cells))
            .collect();
        let lists = Lists {
            columns_left,
            cells,
        };
        let columns = full.iter().map(|&j| column(j)).collect();
        add_many(columns, w, WeightOrder::Last, Some(lists), 0, &mut sums);
        let sums = Self { sums, places };
        // The sum of its squares is finite only if every value of a column is.
        let is_finite = full.iter().all(|&j| sums.get(j, j).is_finite());
        is_finite.then_some(sums)
    }

    /// The sum for the columns `a` and `b <= a`.
    #[must_use]
    pub fn get(&self, a: usize, b: usize) -> f64 {
        debug_assert!(b <= a);
        let (a, b) = match (self.places.get(a), self.places.get(b)) {
            (Some(&a), Some(&b)) => (a.max(b), a.min(b)),
            _ => (a, b),
        };
        let (p, q) = (a / WIDTH, b / WIDTH);
        self.sums[p * (p + 1) / 2 + q][a % WIDTH][b % WIDTH]
    }
}

/// Few columns side by side: they need no copies, and the sums stay in registers.
fn add_few<const K: usize, C: Iterator<Item = f64>>(
    sums: &mut [[f64; WIDTH]; WIDTH],
    w: &[f64],
    order: WeightOrder,
    column: impl Fn(usize) -> C,
) {
    let mut columns: [C; K] = std::array::from_fn(column);
    let mut add = [[sums[0][0]; K]; K];
    for &w in w {
        let x = columns.each_mut().map(|x| x.next().unwrap_or(f64::NAN));
        for a in 0..K {
            for b in 0..=a {
                add[a][b] += match order {
                    WeightOrder::First => w * x[a] * x[b],
                    WeightOrder::Last => x[a] * x[b] * w,
                };
            }
        }
    }
    for (sums, add) in sums.iter_mut().zip(&add) {
        sums[..K].copy_from_slice(add);
    }
}

/// The cells of the listed columns that are not zero.
struct Lists {
    /// The place of each column, ascending, and its cells that are still to add.
    columns_left: Vec<(u32, Range<usize>)>,
    /// The row and the value, ascending within a column.
    cells: Vec<(u32, f64)>,
}

impl Lists {
    /// Moves the cells of the rows from `first` on, one list for each, with the place of their column.
    fn take_rows(&mut self, first: usize, by_row: &mut [Vec<(u32, f64)>]) {
        by_row.iter_mut().for_each(Vec::clear);
        for (place, left) in &mut self.columns_left {
            for &(row, x) in &self.cells[left.clone()] {
                let Some(cells) = by_row.get_mut(row as usize - first) else {
                    break;
                };
                cells.push((*place, x));
                left.start += 1;
            }
        }
    }
}

/// Copies blocks of rows, by panels, and adds them tile after tile. The panels before `first` are
/// only the partners of the others.
fn add_many(
    mut columns: Vec<impl Iterator<Item = f64>>,
    w: &[f64],
    order: WeightOrder,
    mut lists: Option<Lists>,
    first: usize,
    sums: &mut [[[f64; WIDTH]; WIDTH]],
) {
    let k = columns.len();
    let rows = w.len().clamp(1, ROWS);
    let mut packed = vec![[0.0; WIDTH]; k.div_ceil(WIDTH) * rows];
    let mut listed = vec![Vec::new(); if lists.is_some() { rows } else { 0 }];
    for (block, w) in w.chunks(rows).enumerate() {
        for (columns, panel) in columns.chunks_mut(WIDTH).zip(packed.chunks_exact_mut(rows)) {
            for (lane, column) in columns.iter_mut().enumerate() {
                for (lanes, x) in panel.iter_mut().take(w.len()).zip(column) {
                    lanes[lane] = x;
                }
            }
        }
        if let Some(lists) = &mut lists {
            lists.take_rows(block * rows, &mut listed);
        }
        add_block(AddBlock {
            k,
            rows,
            packed: &packed,
            w,
            order,
            listed: &listed,
            first,
            sums,
        });
    }
}

/// Not part of the generic functions above, which the crates that call them compile.
#[inline(never)]
fn add_block(block: AddBlock<'_>) {
    Arch::new().dispatch(block);
}

struct AddBlock<'a> {
    k: usize,
    /// Length of a panel; `w` has fewer rows in the last block.
    rows: usize,
    packed: &'a [[f64; WIDTH]],
    w: &'a [f64],
    order: WeightOrder,
    /// The place and the value of the listed cells of each row; empty without lists, which need
    /// [`WeightOrder::Last`].
    listed: &'a [Vec<(u32, f64)>],
    /// The first panel on the left side of the pairs.
    first: usize,
    sums: &'a mut [[[f64; WIDTH]; WIDTH]],
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for AddBlock<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        match self.order {
            WeightOrder::First => self.add::<false>(),
            WeightOrder::Last => self.add::<true>(),
        }
    }
}

impl AddBlock<'_> {
    #[inline(always)]
    fn add<const LAST: bool>(self) {
        let panels = || self.packed.chunks_exact(self.rows);
        let mut pairs = self.sums.iter_mut().skip(self.first * (self.first + 1) / 2);
        for (p, left) in panels().enumerate().skip(self.first) {
            let used = (self.k - p * WIDTH).min(WIDTH).div_ceil(HEIGHT);
            for (right, sums) in panels().take(p + 1).zip(&mut pairs) {
                let (tiles, _) = sums.as_chunks_mut::<HEIGHT>();
                for (t, tile) in tiles.iter_mut().take(used).enumerate() {
                    let mut sums = *tile;
                    for ((l, r), &w) in left.iter().zip(right).zip(self.w) {
                        let l: &[f64; HEIGHT] = &l.as_chunks().0[t];
                        for (sums, &l) in sums.iter_mut().zip(l) {
                            for (sum, &r) in sums.iter_mut().zip(r) {
                                *sum += if LAST { l * r * w } else { w * l * r };
                            }
                        }
                    }
                    *tile = sums;
                }
            }
        }
        for ((row, cells), &w) in self.listed.iter().enumerate().zip(self.w) {
            for (i, &(place, x)) in cells.iter().enumerate() {
                let (p, lane) = (place as usize / WIDTH, place as usize % WIDTH);
                let sums = &mut self.sums[p * (p + 1) / 2..][..=p];
                for (panel, sums) in self.packed.chunks_exact(self.rows).zip(&mut *sums) {
                    for (sum, &y) in sums[lane].iter_mut().zip(&panel[row]) {
                        *sum += x * y * w;
                    }
                }
                for &(place, y) in &cells[..=i] {
                    let place = place as usize;
                    sums[place / WIDTH][lane][place % WIDTH] += x * y * w;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic values in `[-1, 1]` and their raw bits.
    fn draws() -> impl FnMut() -> (f64, u64) {
        let mut state = 88_172_645_463_325_252_u64;
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (
                (state >> 11) as f64 / (1u64 << 52) as f64 - 1.0,
                state >> 20,
            )
        }
    }

    fn assert_plain_sums(name: &str, columns: &[Vec<f64>], w: &[f64], order: WeightOrder) {
        let k = columns.len();
        let sums = PairSums::new(k, w, order, -0.0, |j| columns[j].iter().copied());
        for a in 0..k {
            for b in 0..=a {
                let rows = columns[a].iter().zip(&columns[b]).zip(w);
                let sum: f64 = match order {
                    WeightOrder::First => rows.map(|((x, y), w)| w * x * y).sum(),
                    WeightOrder::Last => rows.map(|((x, y), w)| x * y * w).sum(),
                };
                let found = sums.get(a, b);
                let is_same = (found + 0.0).to_bits() == (sum + 0.0).to_bits();
                let is_same = is_same || found.is_nan() && sum.is_nan();
                assert!(is_same, "{name}, {a} and {b}: {found:e} instead of {sum:e}");
            }
        }
    }

    /// The columns of a factor, of its product with a variable, and some that have a value on every
    /// row, in mixed order.
    fn design(n: usize, levels: usize, full: usize) -> Vec<Vec<f64>> {
        let mut draw = draws();
        let level: Vec<usize> = (0..n).map(|_| draw().1 as usize % levels).collect();
        let mut columns: Vec<Vec<f64>> = (0..full)
            .map(|_| (0..n).map(|_| draw().0 * 3.0).collect())
            .collect();
        let x: Vec<f64> = (0..n).map(|_| draw().0).collect();
        for of_level in 0..levels {
            let is_level = |row: usize| level[row] == of_level;
            let one = |row| f64::from(u8::from(is_level(row)));
            let at = draw().1 as usize % (columns.len() + 1);
            columns.insert(at, (0..n).map(one).collect());
            columns.push((0..n).map(|row| x[row] * one(row)).collect());
        }
        columns
    }

    fn uses_lists(columns: &[Vec<f64>], w: &[f64]) -> bool {
        PairSums::with_lists(columns.len(), w, -0.0, &|j| columns[j].iter().copied()).is_some()
    }

    #[test]
    fn columns_with_many_zeros_have_the_sums_of_all_rows() {
        let mut draw = draws();
        for (n, levels) in [
            (1, 40),
            (31, 40),
            (127, 50),
            (128, 50),
            (129, 50),
            (1000, 90),
        ] {
            for full in [0, 1, 7, 8, 9, 30] {
                let columns = design(n, levels, full);
                let w: Vec<f64> = (0..n).map(|_| draw().0).collect();
                for w in [&vec![1.0; n], &w] {
                    let name = format!("{n} rows, {levels} levels, {full} full columns");
                    assert_plain_sums(&name, &columns, w, WeightOrder::Last);
                    assert_plain_sums(&name, &columns, w, WeightOrder::First);
                }
                if n == 1000 {
                    assert!(uses_lists(&columns, &w));
                }
            }
        }
    }

    /// Zero times an infinite or missing value is missing, and must not be left out.
    #[test]
    fn values_that_are_not_finite_reach_the_sums() {
        let n = 1000;
        for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            for in_column in [None, Some(0), Some(60)] {
                let mut columns = design(n, 60, 5);
                let mut w = vec![1.0; n];
                assert!(uses_lists(&columns, &w));
                match in_column {
                    None => w[700] = bad,
                    Some(j) => columns[j][700] = bad,
                }
                assert!(!uses_lists(&columns, &w));
                assert_plain_sums(&format!("{bad}"), &columns, &w, WeightOrder::Last);
            }
        }
        // Finite values whose products are not.
        let mut columns = design(n, 60, 5);
        for column in &mut columns {
            column.iter_mut().for_each(|x| *x *= 1e200);
        }
        assert_plain_sums("huge", &columns, &vec![1.0; n], WeightOrder::Last);
        for column in &mut columns {
            column.iter_mut().for_each(|x| *x = *x * 1e-185 * 1e-185);
        }
        assert_plain_sums("tiny", &columns, &vec![1.0; n], WeightOrder::Last);
    }

    /// Lists do not pay if the same few rows hold the cells of all columns.
    #[test]
    fn cells_that_share_their_rows_are_added_by_panels() {
        let cell = |row: usize, j: usize| if row < 30 { (row * j + 1) as f64 } else { 0.0 };
        let columns: Vec<Vec<f64>> = (0..400)
            .map(|j| (0..1000).map(|row| cell(row, j)).collect())
            .collect();
        let w = vec![1.0; 1000];
        assert!(!uses_lists(&columns, &w));
        assert_plain_sums("shared rows", &columns, &w, WeightOrder::Last);
    }

    #[test]
    fn sums_have_the_bits_of_a_loop_over_the_rows() {
        let number = |k: usize| ((k * 7919) % 1_013) as f64 / 17.0 - 29.0;
        for (n, k) in [(0, 3), (1, 1), (9, 2), (130, 6), (300, 7), (257, 21)] {
            let w: Vec<f64> = (0..n).map(|r| number(r + 5).abs()).collect();
            for order in [WeightOrder::First, WeightOrder::Last] {
                let cell = |r: usize, j: usize| number(r * k + j) * 1.1;
                let sums = PairSums::new(k, &w, order, -0.0, |j| (0..n).map(move |r| cell(r, j)));
                for (a, b) in (0..k).flat_map(|a| (0..=a).map(move |b| (a, b))) {
                    let products = w.iter().enumerate().map(|(r, w)| match order {
                        WeightOrder::First => w * cell(r, a) * cell(r, b),
                        WeightOrder::Last => cell(r, a) * cell(r, b) * w,
                    });
                    assert_eq!(sums.get(a, b).to_bits(), products.sum::<f64>().to_bits());
                }
            }
        }
    }
}
