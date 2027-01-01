//! Sums over the rows where two columns both have a number, for many pairs of columns.
//!
//! Such sums belong to `pwcorr` and to `alpha`: another pair can have other rows, so that the means
//! and the variances of a column depend on its partner. Every sum takes its rows one after the other
//! and so has the bits of a plain loop over the two columns. NaN stands for a missing value.

use std::borrow::Cow;
use std::ops::Range;

use faer::traits::pulp::{Arch, Simd, WithSimd};

use crate::pair_sums::{PairSums, WIDTH, WeightOrder};

/// The pairs that are added at once.
pub const LANES: usize = 8;
/// Rows that are added at once: two panels of that length fit the first-level cache.
pub const ROWS: usize = 128;
/// The most panels of partners that one of several threads takes at once.
const PANELS: usize = 4;

/// The rows where the columns `x` and `y` both have a number.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Both {
    /// Their number.
    pub rows: usize,
    /// The sum of their weights.
    pub weight: f64,
    /// The mean of `x` over these rows.
    pub mean_x: f64,
    /// The mean of `y`.
    pub mean_y: f64,
    /// The sum of `w * dx * dx`, where `dx` is the distance from the mean.
    pub xx: f64,
    /// The sum of `w * dy * dy`.
    pub yy: f64,
    /// The sum of `w * dx * dy`.
    pub xy: f64,
}

impl Both {
    /// The correlation, NaN with fewer than two rows.
    #[must_use]
    pub fn correlation(&self) -> f64 {
        match self.rows {
            0 | 1 => f64::NAN,
            _ => self.xy / self.xx.sqrt() / self.yy.sqrt(),
        }
    }
}

/// What a column has without a partner.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Alone {
    /// The rows that have a number, one bit each.
    known: Vec<u64>,
    rows: usize,
    weight: f64,
    mean: f64,
}

impl Alone {
    #[must_use]
    pub fn new(column: &[f64], weights: Option<&[f64]>) -> Self {
        let known = bits_of_numbers(column);
        let rows = known.iter().map(|bits| bits.count_ones() as usize).sum();
        let numbers = column.iter().filter(|x| !x.is_nan());
        let (weight, sum) = match weights {
            None => (rows as f64, numbers.fold(0.0, |sum, x| sum + x)),
            Some(w) => {
                let pairs = column.iter().zip(w).filter(|(x, _)| !x.is_nan());
                pairs.fold((0.0, 0.0), |(weight, sum), (x, w)| {
                    (weight + w, sum + x * w)
                })
            }
        };
        Self {
            known,
            rows,
            weight,
            mean: sum / weight,
        }
    }
}

/// All pairs of some columns, in parts that can be computed side by side.
pub struct Pairwise<'a> {
    columns: &'a [Vec<f64>],
    weights: Option<&'a [f64]>,
    alone: Vec<Alone>,
    /// The first column that has its numbers on the same rows.
    first_alike: Vec<usize>,
}

/// Some pairs of columns, see [`Pairwise::parts`].
#[derive(Debug, Clone)]
pub enum Part {
    /// Pairs of these columns, which have their numbers on the same rows: those at the places from
    /// `from` on with those up to themselves at the places before `to`.
    Alike {
        columns: Vec<usize>,
        from: usize,
        to: usize,
    },
    /// The pairs of the columns of this range and of later ones that are not alike.
    Others(Range<usize>),
}

/// The place of the pair of the columns `a` and `b` in a list of all pairs with `b <= a`.
#[must_use]
pub fn place_of_pair(a: usize, b: usize) -> usize {
    let (low, high) = (a.min(b), a.max(b));
    high * (high + 1) / 2 + low
}

impl<'a> Pairwise<'a> {
    /// All columns have the same length, and so do the `weights`. `alone` holds what
    /// [`Alone::new`] finds for each column.
    #[must_use]
    pub fn new(columns: &'a [Vec<f64>], weights: Option<&'a [f64]>, alone: Vec<Alone>) -> Self {
        assert_eq!(columns.len(), alone.len());
        let is_alike = |a: usize, b: usize| {
            let (a, b): (&Alone, &Alone) = (&alone[a], &alone[b]);
            a.rows == b.rows && a.known == b.known
        };
        let alike = |a: usize| (0..a).find(|&b| is_alike(a, b)).unwrap_or(a);
        let first_alike = (0..columns.len()).map(alike).collect();
        Self {
            columns,
            weights,
            alone,
            first_alike,
        }
    }

    /// Parts that contain each pair once, also those of a column with itself. More and smaller ones
    /// if there are `several` threads.
    #[must_use]
    pub fn parts(&self, several: bool) -> Vec<Part> {
        let k = self.columns.len();
        let firsts = (0..k).filter(|&a| self.first_alike[a] == a);
        let mut parts = Vec::new();
        for first in firsts {
            let alike = (first..k).filter(|&b| self.first_alike[b] == first);
            let columns: Vec<usize> = alike.collect();
            if several {
                split(&columns, &mut parts);
            } else {
                let (from, to) = (0, columns.len());
                parts.push(Part::Alike { columns, from, to });
            }
        }
        let panels = (0..k).step_by(LANES).map(|b| b..(b + LANES).min(k));
        let with_others = panels.filter(|panel| self.others(panel).next().is_some());
        parts.extend(with_others.map(Part::Others));
        parts
    }

    /// The sums of all pairs in the order of [`place_of_pair`], from those of all parts.
    #[must_use]
    pub fn all(&self, found: impl IntoIterator<Item = (usize, usize, Both)>) -> Vec<Both> {
        let k = self.columns.len();
        let mut sums = vec![Both::default(); k * (k + 1) / 2];
        for (a, b, both) in found {
            sums[place_of_pair(a, b)] = both;
        }
        for a in 0..k {
            for b in (0..=a).filter(|&b| self.first_alike[a] == self.first_alike[b]) {
                let of_one = |a| sums[place_of_pair(a, a)].xy;
                let (xx, yy) = (of_one(a), of_one(b));
                let both = &mut sums[place_of_pair(a, b)];
                (both.xx, both.yy) = (xx, yy);
            }
        }
        sums
    }

    /// The sums of a part, with the numbers `(a, b)` of the columns `x` and `y`, `b <= a`. A pair
    /// of columns that are alike gets its variances from [`Self::all`].
    #[must_use]
    pub fn sums(&self, part: &Part) -> Vec<(usize, usize, Both)> {
        match part {
            Part::Alike { columns, from, to } => self.sums_of_alike(columns, *from, *to),
            Part::Others(panel) => self.sums_of_others(panel),
        }
    }

    /// The columns behind the first of `panel` that have a partner there with other rows.
    fn others(&self, panel: &Range<usize>) -> impl Iterator<Item = usize> {
        let Range { start, end } = *panel;
        (start + 1..self.columns.len()).filter(move |&a| {
            (start..end.min(a)).any(|b| self.first_alike[a] != self.first_alike[b])
        })
    }

    /// Here a column has the same mean and the same variance with every partner.
    fn sums_of_alike(
        &self,
        columns: &[usize],
        from: usize,
        to: usize,
    ) -> Vec<(usize, usize, Both)> {
        let first = columns[0];
        let Alone { rows, weight, .. } = self.alone[first];
        let weights: Cow<'_, [f64]> = match self.weights {
            Some(w) if rows == w.len() => Cow::Borrowed(w),
            Some(w) => {
                let known = w.iter().zip(&self.columns[first]);
                let known = known.filter(|(_, x)| !x.is_nan());
                Cow::Owned(known.map(|(w, _)| *w).collect())
            }
            None => Cow::Owned(vec![1.0; rows]),
        };
        let (k, order) = (columns.len(), WeightOrder::First);
        let sums = PairSums::from_column(from, k, &weights, order, 0.0, |j| {
            let mean = self.alone[columns[j]].mean;
            let numbers = self.columns[columns[j]].iter().filter(|x| !x.is_nan());
            numbers.map(move |x| x - mean)
        });
        let mut pairs = Vec::new();
        for (i, &a) in columns.iter().enumerate().skip(from) {
            for (j, &b) in columns[..to.min(i + 1)].iter().enumerate() {
                let both = Both {
                    rows,
                    weight,
                    mean_x: self.alone[a].mean,
                    mean_y: self.alone[b].mean,
                    xx: f64::NAN,
                    yy: f64::NAN,
                    xy: sums.get(i, j),
                };
                pairs.push((a, b, both));
            }
        }
        pairs
    }

    fn sums_of_others(&self, panel: &Range<usize>) -> Vec<(usize, usize, Both)> {
        let left: Vec<usize> = self.others(panel).collect();
        let mut lanes = vec![Lanes::default(); left.len()];
        for (lanes, &a) in lanes.iter_mut().zip(&left) {
            for (rows, b) in lanes.rows.iter_mut().zip(panel.clone()) {
                let both = self.alone[a].known.iter().zip(&self.alone[b].known);
                *rows = both.map(|(a, b)| (a & b).count_ones() as usize).sum();
            }
        }
        let ys = &self.columns[panel.clone()];
        two_passes(ys, self.weights, &mut lanes, |lanes, rows, ys, w, pass| {
            for (sums, &a) in lanes.iter_mut().zip(&left) {
                let xs = Xs::One(&self.columns[a][rows.clone()]);
                add_rows(xs, ys, w, pass, sums);
            }
        });
        let mut pairs = Vec::new();
        for (lanes, &a) in lanes.iter().zip(&left) {
            for (lane, b) in (panel.start..panel.end.min(a)).enumerate() {
                if self.first_alike[a] != self.first_alike[b] {
                    pairs.push((a, b, lanes.both(lane)));
                }
            }
        }
        pairs
    }
}

/// Parts with all pairs of `columns`, which are alike: a few columns on the left side, and on the
/// right side as many as pay for reading those again.
fn split(columns: &[usize], parts: &mut Vec<Part>) {
    let panels: Vec<&[usize]> = columns.chunks(WIDTH).collect();
    for (p, left) in panels.iter().enumerate() {
        for right in panels[..=p].chunks(PANELS) {
            let mut columns = right.concat();
            let has_left = right.last() == Some(left);
            if !has_left {
                columns.extend_from_slice(left);
            }
            let from = columns.len() - left.len();
            let to = if has_left { columns.len() } else { from };
            parts.push(Part::Alike { columns, from, to });
        }
    }
}

/// The sums of each column in `xs`, at most [`LANES`], with the one at its place in `ys`.
#[must_use]
pub fn sums_side_by_side(xs: &[&[f64]], ys: &[&[f64]], weights: Option<&[f64]>) -> [Both; LANES] {
    let mut lanes = [Lanes::default()];
    for ((rows, x), y) in lanes[0].rows.iter_mut().zip(xs).zip(ys) {
        let both = x.iter().zip(*y);
        *rows = both.filter(|(x, y)| !x.is_nan() && !y.is_nan()).count();
    }
    let mut packed = Packed::new();
    two_passes(ys, weights, &mut lanes, |lanes, rows, ys, w, pass| {
        add_rows(Xs::Each(packed.take(xs, rows)), ys, w, pass, &mut lanes[0]);
    });
    std::array::from_fn(|lane| lanes[0].both(lane))
}

/// One bit for each value, set if it is not NaN.
fn bits_of_numbers(column: &[f64]) -> Vec<u64> {
    let bits = |values: &[f64]| {
        let values = values.iter().zip(0..);
        values.fold(0, |bits, (x, at)| bits | (u64::from(!x.is_nan()) << at))
    };
    column.chunks(64).map(bits).collect()
}

/// Some rows of the columns of a panel side by side; NaN where the panel has no column.
struct Packed([[f64; LANES]; ROWS]);

impl Packed {
    fn new() -> Self {
        Self([[f64::NAN; LANES]; ROWS])
    }

    fn take<C: AsRef<[f64]>>(&mut self, columns: &[C], rows: &Range<usize>) -> &[[f64; LANES]] {
        for (lane, column) in columns.iter().enumerate() {
            for (packed, x) in self.0.iter_mut().zip(&column.as_ref()[rows.clone()]) {
                packed[lane] = *x;
            }
        }
        &self.0[..rows.len()]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pass {
    Means,
    Products,
}

/// Reads the partners `ys` twice, for the means and then for the products. `add` gets the sums, some
/// rows, the partners and the weights there, and the pass.
fn two_passes<C: AsRef<[f64]>>(
    ys: &[C],
    weights: Option<&[f64]>,
    sums: &mut [Lanes],
    mut add: impl FnMut(&mut [Lanes], &Range<usize>, &[[f64; LANES]], Option<&[f64]>, Pass),
) {
    let n = ys.first().map_or(0, |y| y.as_ref().len());
    let mut packed = Packed::new();
    for pass in [Pass::Means, Pass::Products] {
        for from in (0..n).step_by(ROWS) {
            let rows = from..(from + ROWS).min(n);
            let w = weights.map(|w| &w[rows.clone()]);
            add(sums, &rows, packed.take(ys, &rows), w, pass);
        }
        if pass == Pass::Means {
            sums.iter_mut()
                .for_each(|sums| sums.divide(weights.is_some()));
        }
    }
}

/// The sums of the pairs of a panel.
#[derive(Debug, Clone, Default)]
struct Lanes {
    rows: [usize; LANES],
    weight: [f64; LANES],
    /// The sums of the values until the first pass is over.
    mean_x: [f64; LANES],
    mean_y: [f64; LANES],
    xx: [f64; LANES],
    yy: [f64; LANES],
    xy: [f64; LANES],
}

impl Lanes {
    /// Makes means of the sums of the values.
    fn divide(&mut self, is_weighted: bool) {
        for lane in 0..LANES {
            if !is_weighted {
                self.weight[lane] = self.rows[lane] as f64;
            }
            self.mean_x[lane] /= self.weight[lane];
            self.mean_y[lane] /= self.weight[lane];
        }
    }

    fn both(&self, lane: usize) -> Both {
        Both {
            rows: self.rows[lane],
            weight: self.weight[lane],
            mean_x: self.mean_x[lane],
            mean_y: self.mean_y[lane],
            xx: self.xx[lane],
            yy: self.yy[lane],
            xy: self.xy[lane],
        }
    }
}

/// The left side of the pairs of a panel.
enum Xs<'a> {
    /// The same column for all partners.
    One(&'a [f64]),
    Each(&'a [[f64; LANES]]),
}

/// Adds some rows to the sums of a panel.
#[inline(never)]
fn add_rows(xs: Xs<'_>, ys: &[[f64; LANES]], w: Option<&[f64]>, pass: Pass, sums: &mut Lanes) {
    Arch::new().dispatch(AddRows {
        xs,
        ys,
        w,
        pass,
        sums,
    });
}

struct AddRows<'a> {
    xs: Xs<'a>,
    ys: &'a [[f64; LANES]],
    w: Option<&'a [f64]>,
    pass: Pass,
    sums: &'a mut Lanes,
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for AddRows<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        match self.xs {
            Xs::One(xs) => {
                let rows = xs.iter().zip(self.ys).enumerate();
                let rows = rows.map(|(row, (x, ys))| (row, [*x; LANES], ys));
                add(rows, self.w, self.pass, self.sums);
            }
            Xs::Each(xs) => {
                let rows = xs.iter().zip(self.ys).enumerate();
                let rows = rows.map(|(row, (xs, ys))| (row, *xs, ys));
                add(rows, self.w, self.pass, self.sums);
            }
        }
    }
}

#[inline(always)]
fn add<'a>(
    rows: impl Iterator<Item = (usize, [f64; LANES], &'a [f64; LANES])>,
    w: Option<&[f64]>,
    pass: Pass,
    sums: &mut Lanes,
) {
    match (pass, w) {
        (Pass::Means, Some(w)) => add_values::<true>(rows, |row| w[row], sums),
        (Pass::Means, None) => add_values::<false>(rows, |_| 1.0, sums),
        (Pass::Products, Some(w)) => add_products(rows, |row| w[row], sums),
        (Pass::Products, None) => add_products(rows, |_| 1.0, sums),
    }
}

/// The bits to keep of the numbers of a row: all for the pairs that have it. The others add `0.0`,
/// which changes no sum: none of them is `-0.0`.
#[inline(always)]
fn if_both(xs: &[f64; LANES], ys: &[f64; LANES]) -> [u64; LANES] {
    let mut kept = [0; LANES];
    for lane in 0..LANES {
        let is_absent = xs[lane].is_nan() | ys[lane].is_nan();
        kept[lane] = if is_absent { 0 } else { u64::MAX };
    }
    kept
}

#[inline(always)]
fn keep(x: f64, kept: u64) -> f64 {
    f64::from_bits(x.to_bits() & kept)
}

#[inline(always)]
fn add_values<'a, const WEIGHTED: bool>(
    rows: impl Iterator<Item = (usize, [f64; LANES], &'a [f64; LANES])>,
    weight: impl Fn(usize) -> f64,
    into: &mut Lanes,
) {
    // Copies, so that the sums stay in registers.
    let (mut weights, mut of_x, mut of_y) = (into.weight, into.mean_x, into.mean_y);
    for (row, xs, ys) in rows {
        let (w, kept) = (weight(row), if_both(&xs, ys));
        for lane in 0..LANES {
            if WEIGHTED {
                weights[lane] += keep(w, kept[lane]);
            }
            of_x[lane] += keep(xs[lane] * w, kept[lane]);
            of_y[lane] += keep(ys[lane] * w, kept[lane]);
        }
    }
    (into.weight, into.mean_x, into.mean_y) = (weights, of_x, of_y);
}

#[inline(always)]
fn add_products<'a>(
    rows: impl Iterator<Item = (usize, [f64; LANES], &'a [f64; LANES])>,
    weight: impl Fn(usize) -> f64,
    into: &mut Lanes,
) {
    let (mean_x, mean_y) = (into.mean_x, into.mean_y);
    let (mut xx, mut yy, mut xy) = (into.xx, into.yy, into.xy);
    for (row, xs, ys) in rows {
        let (w, kept) = (weight(row), if_both(&xs, ys));
        let (mut dx, mut dy) = ([0.0; LANES], [0.0; LANES]);
        for lane in 0..LANES {
            dx[lane] = keep(xs[lane] - mean_x[lane], kept[lane]);
            dy[lane] = keep(ys[lane] - mean_y[lane], kept[lane]);
        }
        for lane in 0..LANES {
            xx[lane] += w * dx[lane] * dx[lane];
        }
        for lane in 0..LANES {
            yy[lane] += w * dy[lane] * dy[lane];
        }
        for lane in 0..LANES {
            xy[lane] += w * dx[lane] * dy[lane];
        }
    }
    (into.xx, into.yy, into.xy) = (xx, yy, xy);
}

/// For each row the sum of all `items` but one, for each of them in turn, added up in their order.
/// `items` and `sums` hold `n` rows (at most [`ROWS`]) of the first item, then of the second one, and
/// so on.
pub fn sums_of_the_others(items: &[f64], n: usize, sums: &mut [f64]) {
    assert!(0 < n && n <= ROWS && items.len() == sums.len());
    Arch::new().dispatch(AddTheOthers { items, n, sums });
}

struct AddTheOthers<'a> {
    items: &'a [f64],
    n: usize,
    sums: &'a mut [f64],
}

impl WithSimd for AddTheOthers<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let n = self.n;
        // The sum of the items before the one that is left out, which all later ones share.
        let mut before = [0.0; ROWS];
        let before = &mut before[..n];
        let sums = self.sums.chunks_exact_mut(n);
        for (at, (item, sums)) in self.items.chunks_exact(n).zip(sums).enumerate() {
            sums.copy_from_slice(before);
            let mut behind = self.items[(at + 1) * n..].chunks_exact(4 * n);
            for four in &mut behind {
                let (a, rest) = four.split_at(n);
                let (b, rest) = rest.split_at(n);
                let (c, d) = rest.split_at(n);
                for ((((sum, a), b), c), d) in sums.iter_mut().zip(a).zip(b).zip(c).zip(d) {
                    *sum = *sum + a + b + c + d;
                }
            }
            for one in behind.remainder().chunks_exact(n) {
                add_each(sums, one);
            }
            add_each(before, item);
        }
    }
}

#[inline(always)]
fn add_each(sums: &mut [f64], terms: &[f64]) {
    for (sum, term) in sums.iter_mut().zip(terms) {
        *sum += term;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rows of `x` and `y` one after the other, as `pwcorr` did it for each pair.
    fn plain(x: &[f64], y: &[f64], weights: Option<&[f64]>) -> Both {
        let mut both = Both::default();
        let rows: Vec<(f64, f64, f64)> = (0..x.len())
            .filter(|&row| !x[row].is_nan() && !y[row].is_nan())
            .map(|row| (x[row], y[row], weights.map_or(1.0, |w| w[row])))
            .collect();
        let (mut sx, mut sy) = (0.0, 0.0);
        for (x, y, w) in &rows {
            both.weight += w;
            sx += x * w;
            sy += y * w;
        }
        both.rows = rows.len();
        let (mx, my) = (sx / both.weight, sy / both.weight);
        (both.mean_x, both.mean_y) = (mx, my);
        for (x, y, w) in &rows {
            both.xx += w * (x - mx) * (x - mx);
            both.yy += w * (y - my) * (y - my);
            both.xy += w * (x - mx) * (y - my);
        }
        both
    }

    fn bits(both: &Both) -> (usize, [u64; 6]) {
        let means = [both.mean_x, both.mean_y];
        let sums = [both.weight, means[0], means[1], both.xx, both.yy, both.xy];
        // The sign of a NaN depends on the order of the instructions.
        let bits = sums.map(|sum| if sum.is_nan() { 0 } else { sum.to_bits() });
        (both.rows, bits)
    }

    fn draws() -> impl FnMut() -> f64 {
        let mut state = 88_172_645_463_325_252_u64;
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// Columns of several sizes; some share their missing rows, some have their own or none.
    fn columns(n: usize, k: usize, draw: &mut impl FnMut() -> f64) -> Vec<Vec<f64>> {
        let share = [0.0, 0.05, 0.6, 1.0];
        let holes = share.map(|share| (0..n).map(|_| draw() < share).collect::<Vec<_>>());
        let column = |j: usize| {
            let scale = [1.0, 1e-9, 1e160, 1e300][j % 7 % 4];
            let shift = [0.0, 5.0, 1e9][j % 3];
            let kind = (draw() * 6.0) as usize;
            let value = |row: usize| {
                let is_hole = holes
                    .get(kind)
                    .map_or(kind == 4 && draw() < 0.1, |h| h[row]);
                let x = (draw() - 0.5) * scale + shift;
                if is_hole { f64::NAN } else { x }
            };
            (0..n).map(value).collect()
        };
        (0..k).map(column).collect()
    }

    fn all_pairs(columns: &[Vec<f64>], weights: Option<&[f64]>, several: bool) -> Vec<Both> {
        let alone = columns.iter().map(|x| Alone::new(x, weights)).collect();
        let pairs = Pairwise::new(columns, weights, alone);
        let parts = pairs.parts(several);
        let found: Vec<_> = parts.iter().flat_map(|part| pairs.sums(part)).collect();
        let mut places: Vec<usize> = found.iter().map(|&(a, b, _)| place_of_pair(a, b)).collect();
        places.sort_unstable();
        let k = columns.len();
        assert!(places.into_iter().eq(0..k * (k + 1) / 2));
        assert!(found.iter().all(|(a, b, _)| b <= a));
        pairs.all(found)
    }

    #[test]
    fn many_columns_with_the_same_rows_are_split_for_several_threads() {
        let mut draw = draws();
        for k in [8, 9, 33, 50, 83] {
            let columns: Vec<Vec<f64>> = (0..k)
                .map(|_| (0..150).map(|_| draw() - 0.5).collect())
                .collect();
            let weights: Vec<f64> = (0..150).map(|_| draw()).collect();
            for weights in [None, Some(&weights[..])] {
                let of = |several| all_pairs(&columns, weights, several);
                let (one, several) = (of(false), of(true));
                assert!(one.iter().zip(&several).all(|(a, b)| bits(a) == bits(b)));
            }
        }
    }

    const SIZES: [(usize, usize); 8] = [
        (0, 2),
        (1, 3),
        (2, 9),
        (5, 17),
        (127, 8),
        (128, 24),
        (300, 21),
        (1000, 30),
    ];

    #[test]
    fn every_pair_has_the_bits_of_a_plain_loop() {
        let mut draw = draws();
        for (n, k) in SIZES {
            let columns = columns(n, k, &mut draw);
            let whole: Vec<f64> = (0..n).map(|_| (draw() * 5.0).ceil()).collect();
            let broken: Vec<f64> = (0..n).map(|_| draw() + 1e-3).collect();
            for weights in [None, Some(&whole[..]), Some(&broken[..])] {
                for several in [false, true] {
                    let found = all_pairs(&columns, weights, several);
                    for a in 0..k {
                        for b in 0..=a {
                            let both = found[place_of_pair(b, a)];
                            let plain = plain(&columns[a], &columns[b], weights);
                            assert_eq!(bits(&both), bits(&plain), "{n} rows, {a} and {b}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_correlation_takes_the_rows_with_both_values() {
        let x = [1.0, f64::NAN, 2.0, 4.0, 3.0];
        let y = [2.0, 1.0, 4.0, f64::NAN, 6.0];
        let of_both = |rows: usize, weights: Option<&[f64]>| {
            let columns = [y[..rows].to_vec(), x[..rows].to_vec()];
            let both = all_pairs(&columns, weights, false)[place_of_pair(0, 1)];
            (both.rows, both.weight, both.correlation())
        };
        let (n, sw, r) = of_both(5, None);
        assert_eq!((n, sw), (3, 3.0));
        assert!((r - 1.0).abs() < 1e-15);
        let (n, sw, r) = of_both(5, Some(&[2.0, 5.0, 1.0, 1.0, 1.0]));
        assert_eq!((n, sw), (3, 4.0));
        assert!((r - 1.0).abs() < 1e-15);
        let (n, _, r) = of_both(2, None);
        assert_eq!((n, r.is_nan()), (1, true));
    }

    #[test]
    fn columns_side_by_side_have_the_bits_of_a_plain_loop() {
        let mut draw = draws();
        for (n, k) in SIZES {
            let (xs, ys) = (columns(n, k, &mut draw), columns(n, k, &mut draw));
            let x: Vec<&[f64]> = xs.iter().map(Vec::as_slice).collect();
            let y: Vec<&[f64]> = ys.iter().map(Vec::as_slice).collect();
            let weights: Vec<f64> = (0..n).map(|_| draw() + 1e-3).collect();
            for weights in [None, Some(&weights[..])] {
                let panels = x.chunks(LANES).zip(y.chunks(LANES));
                let found = panels.flat_map(|(x, y)| sums_side_by_side(x, y, weights));
                for (j, both) in found.take(k).enumerate() {
                    let plain = plain(&xs[j], &ys[j], weights);
                    assert_eq!(bits(&both), bits(&plain), "{n} rows, {j}");
                }
            }
        }
    }

    #[test]
    fn the_sums_of_the_others_are_added_in_the_order_of_the_items() {
        let mut draw = draws();
        for (n, k) in [(1, 1), (1, 2), (7, 5), (128, 6), (100, 13), (3, 40)] {
            let items: Vec<f64> = (0..n * k).map(|_| draw() - 0.3).collect();
            let mut sums = vec![f64::NAN; n * k];
            sums_of_the_others(&items, n, &mut sums);
            for left_out in 0..k {
                for row in 0..n {
                    let others = (0..k).filter(|&item| item != left_out);
                    let plain = others.fold(0.0, |sum, item| sum + items[item * n + row]);
                    let found = sums[left_out * n + row];
                    assert_eq!(
                        found.to_bits(),
                        plain.to_bits(),
                        "{k} items, {left_out}, {row}"
                    );
                }
            }
        }
    }
}
