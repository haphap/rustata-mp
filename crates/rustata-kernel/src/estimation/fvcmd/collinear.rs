//! Which terms of `_rmcoll` and `_rmdcoll` are collinear with the constant and the terms before them.
//!
//! [`Screen::by_projection`] is the rule. It takes the parts along the constant and all kept columns
//! out of each new column, one after the other, and compares the length of the rest with the length
//! of the column. With one column per factor level, that is rows x levels² work.
//!
//! [`Screen::by_cells`] finds the same answers from the cross products of the columns. These need
//! only one pass over the rows for each pair of factor variables, because a row is in one cell of
//! each. The sums round differently, so this way answers only where no rounding error of either way
//! can change an answer ([`Rounding`]). Everything else goes to the projection.

use std::collections::HashMap;
use std::rc::Rc;

use super::{Comp, ExpTerm, RMCOLL_TOL, comp_values_at, level_key, source_of, term_values_at};
use crate::session::{SessionError, StataSession};

/// A column is as good as zero if its root mean square is not above this.
const TINY_RMS: f64 = 1e-11;

/// The cross products are tried from this many rows x terms² on.
const MANY_PRODUCTS: usize = 100_000;

/// The largest table that finds the column of a combination of levels.
const MAX_COMBINATIONS: usize = 1 << 22;

/// Whole levels from 0 up to this one are also in a table.
const TABLE_LEVELS: f64 = 65_536.0;

/// A matrix with this number of columns is small, however few rows there are.
const SMALL_MATRIX: usize = 1000;

/// Sums of squares outside of these limits could overflow or lose digits on the way.
const SAFE_SQUARES: std::ops::RangeInclusive<f64> = 1e-100..=1e100;

/// The rows of a sample with their weights.
pub(super) struct Screen<'a> {
    pub(super) session: &'a StataSession,
    pub(super) rows: &'a [usize],
    /// The weight of each of these rows.
    pub(super) weights: &'a [f64],
    pub(super) wsum: f64,
    pub(super) noconstant: bool,
}

impl Screen<'_> {
    /// Whether each of `terms` is collinear with the constant and the terms before it that are not
    /// collinear themselves. With `until_first`, the answers end at the first collinear term.
    pub(super) fn collinear(
        &self,
        terms: &[&ExpTerm],
        until_first: bool,
    ) -> Result<Vec<bool>, SessionError> {
        let work = (terms.len() * terms.len()).saturating_mul(self.rows.len());
        if !until_first
            && work >= MANY_PRODUCTS
            && let Some(answers) = self.by_cells(terms)
        {
            return Ok(answers);
        }
        self.by_projection(terms, until_first)
    }

    /// The constant as a column of length 1, if there is one.
    pub(super) fn constant(&self) -> Vec<Vec<f64>> {
        if self.noconstant || self.wsum <= 0.0 {
            return Vec::new();
        }
        let norm = self.wsum.sqrt();
        let weights = self.weights.iter();
        vec![weights.map(|weight| weight.sqrt() / norm).collect()]
    }

    /// The column of a term with these `values` in the rows of the sample.
    pub(super) fn column(&self, values: &[Option<f64>]) -> Vec<f64> {
        let rows = self.weights.iter().zip(values);
        rows.map(|(weight, value)| weight.sqrt() * value.unwrap_or(0.0))
            .collect()
    }

    /// Whether so little is left of a column of length `orig` that it is collinear.
    pub(super) fn is_collinear(&self, orig: f64, rest: f64) -> bool {
        orig == 0.0
            || (self.wsum > 0.0 && orig / self.wsum.sqrt() <= TINY_RMS)
            || rest <= RMCOLL_TOL * orig
    }

    /// The answers of [`Self::collinear`] by modified Gram-Schmidt.
    fn by_projection(
        &self,
        terms: &[&ExpTerm],
        until_first: bool,
    ) -> Result<Vec<bool>, SessionError> {
        let mut basis = self.constant();
        let mut answers = Vec::with_capacity(terms.len());
        for term in terms {
            let mut v = self.column(&term_values_at(self.session, term, self.rows)?);
            let orig = norm(&v);
            take_out(&basis, &mut v);
            let rest = norm(&v);
            let is_collinear = self.is_collinear(orig, rest);
            answers.push(is_collinear);
            if !is_collinear {
                basis.push(v.into_iter().map(|x| x / rest).collect());
            } else if until_first {
                break;
            }
        }
        Ok(answers)
    }

    /// The answers of [`Self::collinear`] from cross products, or `None` if one of them is not sure.
    fn by_cells(&self, terms: &[&ExpTerm]) -> Option<Vec<bool>> {
        if !SAFE_SQUARES.contains(&self.wsum) || self.rows.len() >= NO_COLUMN as usize {
            return None;
        }
        let design = Design::new(self, terms)?;
        let mut kept = Kept::new(&design)?;
        (0..terms.len()).map(|term| kept.test(term)).collect()
    }
}

/// Takes the parts along the columns of `basis` out of `v`, one after the other.
pub(super) fn take_out(basis: &[Vec<f64>], v: &mut [f64]) {
    for q in basis {
        let dot: f64 = v.iter().zip(q).map(|(a, b)| a * b).sum();
        for (a, b) in v.iter_mut().zip(q) {
            *a -= dot * b;
        }
    }
}

pub(super) fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Rows per block of [`dot`].
const DOT_BLOCK: usize = 512;

/// The sum of the products, in lanes and blocks: fast, and with fewer roundings in a row than one
/// long sum has.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let block = |(a, b): (&[f64], &[f64])| -> f64 {
        let (a_lanes, a_rest) = a.as_chunks::<8>();
        let (b_lanes, b_rest) = b.as_chunks::<8>();
        let mut sums = [0.0; 8];
        for (a, b) in a_lanes.iter().zip(b_lanes) {
            for ((sum, a), b) in sums.iter_mut().zip(a).zip(b) {
                *sum += a * b;
            }
        }
        let rest: f64 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
        sums.iter().sum::<f64>() + rest
    };
    a.chunks(DOT_BLOCK)
        .zip(b.chunks(DOT_BLOCK))
        .map(block)
        .sum()
}

/// The roundings that follow each other in [`dot`] over `n` rows, at most.
fn dot_roundings(n: usize) -> usize {
    n.min(DOT_BLOCK) / 8 + 20 + n / DOT_BLOCK
}

/// A row that is in no column of a family.
const NO_COLUMN: u32 = u32::MAX;

/// Terms of the same variables that differ in their levels, so that no row is in two of them.
struct Family<'a> {
    comps: &'a [Comp],
    /// The number of the column with these levels.
    columns: HashMap<Vec<u64>, u32>,
    /// The column that each row is in. Empty for a family without factor variables: its only column
    /// has all rows.
    column_of_row: Vec<u32>,
    /// `sqrt(weight) * value` for each row, where `value` is the product of the variables that are
    /// not factor variables.
    values: Rc<Vec<f64>>,
    /// All `values` are 1.
    is_ones: bool,
    /// The number of rows of the largest column.
    most_rows: usize,
}

impl Family<'_> {
    fn has_same_variables(&self, comps: &[Comp]) -> bool {
        self.comps.len() == comps.len()
            && self.comps.iter().zip(comps).all(|(a, b)| {
                a.var == b.var && a.ts == b.ts && a.level.is_some() == b.level.is_some()
            })
    }

    #[inline]
    fn column_at(&self, row: usize) -> u32 {
        self.column_of_row.get(row).copied().unwrap_or(0)
    }

    /// Calls `add(column of self, column of other, product)` for each row that is in both families.
    fn for_each_product(&self, other: &Self, mut add: impl FnMut(usize, usize, f64)) {
        if self.column_of_row.is_empty() && other.column_of_row.is_empty() {
            add(0, 0, dot(&self.values, &other.values));
            return;
        }
        let products = self.values.iter().zip(other.values.iter());
        for (row, (a, b)) in products.enumerate() {
            let (own, others) = (self.column_at(row), other.column_at(row));
            if own != NO_COLUMN && others != NO_COLUMN {
                add(own as usize, others as usize, a * b);
            }
        }
    }

    /// The roundings in the largest sum of products with `other`, at most.
    fn roundings(&self, other: &Self) -> usize {
        if self.is_ones && other.is_ones {
            0 // Counts are exact
        } else if self.column_of_row.is_empty() && other.column_of_row.is_empty() {
            dot_roundings(self.values.len())
        } else {
            self.most_rows.min(other.most_rows) + 1
        }
    }
}

fn levels_of(comps: &[Comp]) -> Vec<u64> {
    let levels = comps.iter().filter_map(|c| c.level);
    levels.map(level_key).collect()
}

/// The levels of a factor variable in the sample, numbered as they appear.
struct Levels {
    numbers: HashMap<u64, u32>,
    of_row: Vec<u32>,
}

impl Levels {
    fn new(screen: &Screen, comp: &Comp) -> Option<Self> {
        let values = comp_values_at(screen.session, comp, screen.rows).ok()?;
        // The numbers of 0, 1, 2, ... are in a table as well, which is faster than the map
        let mut small: Vec<u32> = Vec::new();
        let mut numbers: HashMap<u64, u32> = HashMap::new();
        let mut of_row = Vec::with_capacity(screen.rows.len());
        for level in values {
            let level = level?;
            let place = ((0.0..TABLE_LEVELS).contains(&level) && level.fract() == 0.0)
                .then_some(level as usize);
            if let Some(&number) = place.and_then(|place| small.get(place))
                && number != NO_COLUMN
            {
                of_row.push(number);
                continue;
            }
            let next = numbers.len() as u32;
            let number = *numbers.entry(level_key(level)).or_insert(next);
            if let Some(place) = place {
                if place >= small.len() {
                    small.resize(place + 1, NO_COLUMN);
                }
                small[place] = number;
            }
            of_row.push(number);
        }
        Some(Self { numbers, of_row })
    }
}

/// Where a column is.
#[derive(Clone, Copy)]
struct Home {
    family: usize,
    column: usize,
}

/// The columns of the terms, and before them the constant.
struct Design<'a> {
    families: Vec<Family<'a>>,
    /// The constant first (if there is one), then the terms.
    homes: Vec<Home>,
    has_constant: bool,
    n_rows: usize,
    wsum: f64,
}

impl<'a> Design<'a> {
    fn new(screen: &Screen, terms: &[&'a ExpTerm]) -> Option<Self> {
        let mut families: Vec<Family<'a>> = Vec::new();
        let mut homes = Vec::with_capacity(terms.len() + 1);
        let constant: &[Comp] = &[];
        let constant = (!screen.noconstant).then_some(constant);
        for comps in constant
            .into_iter()
            .chain(terms.iter().map(|t| &t.comps[..]))
        {
            let levels = levels_of(comps);
            // A repeated term goes to a family of its own: it shares its rows with the first one
            let known = families.iter().position(|family| {
                family.has_same_variables(comps) && !family.columns.contains_key(&levels)
            });
            let family = known.unwrap_or_else(|| {
                families.push(Family {
                    comps,
                    columns: HashMap::new(),
                    column_of_row: Vec::new(),
                    values: Rc::default(),
                    is_ones: false,
                    most_rows: screen.rows.len(),
                });
                families.len() - 1
            });
            let columns = &mut families[family].columns;
            let column = columns.len();
            columns.insert(levels, column as u32);
            homes.push(Home { family, column });
        }
        let mut design = Self {
            families,
            homes,
            has_constant: !screen.noconstant,
            n_rows: screen.rows.len(),
            wsum: screen.wsum,
        };
        design.read_values(screen)?;
        design.read_levels(screen)?;
        Some(design)
    }

    fn read_values(&mut self, screen: &Screen) -> Option<()> {
        let is_unweighted = screen.weights.iter().all(|&weight| weight == 1.0);
        for at in 0..self.families.len() {
            let (done, rest) = self.families.split_at_mut(at);
            let family = &mut rest[0];
            let comps = family.comps;
            let continuous = || comps.iter().filter(|c| c.level.is_none());
            family.is_ones = is_unweighted && continuous().next().is_none();
            let same = done.iter().find(|known| {
                let known = known.comps.iter().filter(|c| c.level.is_none());
                known.map(source_of).eq(continuous().map(source_of))
            });
            if let Some(same) = same {
                family.values = same.values.clone();
                continue;
            }
            let mut values = vec![1.0; screen.rows.len()];
            for comp in continuous() {
                let factor = comp_values_at(screen.session, comp, screen.rows).ok()?;
                for (value, factor) in values.iter_mut().zip(factor) {
                    *value *= factor?;
                }
            }
            for (value, weight) in values.iter_mut().zip(screen.weights) {
                *value *= weight.sqrt();
            }
            // Infinity is not zero in the rows outside of a cell: 0 x infinity is not a number
            if !values.iter().all(|value| value.is_finite()) {
                return None;
            }
            family.values = Rc::new(values);
        }
        Some(())
    }

    fn read_levels(&mut self, screen: &Screen) -> Option<()> {
        let mut known: Vec<(&Comp, Levels)> = Vec::new();
        for family in &mut self.families {
            let factors: Vec<&Comp> = family.comps.iter().filter(|c| c.level.is_some()).collect();
            if factors.is_empty() {
                continue;
            }
            let mut parts = Vec::with_capacity(factors.len());
            for factor in factors {
                let is_it = |(c, _): &(&Comp, Levels)| c.var == factor.var && c.ts == factor.ts;
                let at = match known.iter().position(is_it) {
                    Some(at) => at,
                    None => {
                        known.push((factor, Levels::new(screen, factor)?));
                        known.len() - 1
                    }
                };
                parts.push(at);
            }
            let parts: Vec<&Levels> = parts.into_iter().map(|at| &known[at].1).collect();
            let mut combinations = 1usize;
            for part in &parts {
                combinations = combinations.checked_mul(part.numbers.len())?;
            }
            if combinations > MAX_COMBINATIONS {
                return None;
            }
            let mut column_of = vec![NO_COLUMN; combinations];
            for (levels, &column) in &family.columns {
                let place = levels
                    .iter()
                    .zip(&parts)
                    .try_fold(0, |place, (level, part)| {
                        let number = *part.numbers.get(level)?;
                        Some(place * part.numbers.len() + number as usize)
                    });
                if let Some(place) = place {
                    column_of[place] = column;
                }
            }
            let mut places = parts[0].of_row.clone();
            for part in &parts[1..] {
                let n = part.numbers.len() as u32;
                for (place, number) in places.iter_mut().zip(&part.of_row) {
                    *place = *place * n + number;
                }
            }
            let mut counts = vec![0usize; family.columns.len()];
            for place in &mut places {
                *place = column_of[*place as usize];
                if let Some(count) = counts.get_mut(*place as usize) {
                    *count += 1;
                }
            }
            family.most_rows = counts.into_iter().max().unwrap_or(0);
            family.column_of_row = places;
        }
        Some(())
    }

    /// The family whose columns are better kept apart from the others, if there is one.
    ///
    /// Its columns have no row in common, so their cross products are a diagonal that costs nothing.
    /// In return, the elimination of the other columns starts again after each kept one of them.
    fn family_apart(&self) -> Option<usize> {
        let sizes = self.families.iter().map(|family| family.columns.len());
        let (widest, size) = sizes.enumerate().max_by_key(|&(_, size)| size)?;
        let last = self.homes.iter().rposition(|home| home.family == widest)?;
        let before = self.homes[..last].iter();
        let before = before.filter(|home| home.family != widest).count() as f64;
        let all = self.homes.len() as f64;
        let others = all - size as f64;
        let apart = size as f64 * (before.powi(3) / 6.0 + others * others) + others.powi(3) / 3.0;
        (size > 1 && apart < all.powi(3) / 3.0).then_some(widest)
    }
}

/// Half of the distance from 1 to the next number: one rounding changes a result by at most this
/// share.
const UNIT: f64 = f64::EPSILON / 2.0;

/// Between these shares of the limit the projection decides.
const SURELY_LESS: f64 = 0.9;
const SURELY_MORE: f64 = 1.1;

/// How far rounding can move the rest of a column, both here and in the projection.
///
/// Let all columns have length 1, and let `reach` be 1 plus the sizes of the coefficients of the
/// tested column on the kept ones. Changing every column by a vector of length `e` moves the length
/// of the rest by at most `e * reach`. Changing every cross product by `e` moves its square by at
/// most `e * reach²`.
///
/// - Elimination on a matrix of cross products gives the exact rest for cross products that differ
///   by at most one unit per addition in their longest sum ([`Self::products`]).
/// - The projection, with `k` kept columns and `n` rows, is exact for columns that differ by less
///   than `4k + 4` units, but for the parts along the kept columns that it leaves behind. Each dot
///   product leaves one of at most `2n + 8` units, all at right angles, so together
///   `sqrt(k) * (2n + 8)`, and those in the kept columns come in with their coefficients.
///
/// This leaves out products of two rounding errors, and that the kept columns of the projection are not
/// quite at right angles. [`Kept::keep`] gives up before either adds more than an eighth, and all bounds
/// are taken four times.
struct Rounding {
    products: f64,
    n_rows: f64,
}

impl Rounding {
    /// Four times the bound for the projection.
    fn of_projection(&self, kept: usize) -> f64 {
        let kept = kept as f64;
        4.0 * UNIT * (kept.sqrt() * (2.0 * self.n_rows + 8.0) + 4.0 * kept + 4.0)
    }
}

/// The kept columns, and the cross products of all columns.
///
/// The columns of one family can be apart from the others ("inner" columns). The matrix of the inner
/// columns is then what the kept columns apart leave of it.
struct Kept<'a> {
    design: &'a Design<'a>,
    apart: Option<usize>,
    rounding: Rounding,
    /// The place of each column among the inner ones, or among those apart.
    places: Vec<usize>,
    /// The homes of the inner columns.
    inner_homes: Vec<Home>,
    /// The rows of the lower triangle.
    inner: Vec<Vec<f64>>,
    /// The products of each column apart with all inner ones.
    outer: Vec<Vec<f64>>,
    /// The sums of squares of the columns apart and of the inner ones, before anything is taken out.
    outer_squares: Vec<f64>,
    inner_squares: Vec<f64>,
    kept_outer: Vec<usize>,
    kept_inner: Vec<usize>,
    /// `L D L'` of the kept inner columns.
    lower: Vec<Vec<f64>>,
    pivots: Vec<f64>,
    /// Whether `lower` and `pivots` belong to the present `inner`.
    is_current: bool,
    /// At least the trace of the inverse of the cross products of the kept columns, with length 1.
    inverse: f64,
}

/// The coefficients of a column on the kept ones.
struct Coefficients {
    inner: Vec<f64>,
    /// The row that the column would add to `L`.
    lower: Vec<f64>,
    /// The square of the rest, which would be its pivot.
    rest: f64,
    /// The sum of the sizes of `inner` if all columns have length 1.
    size: f64,
}

impl<'a> Kept<'a> {
    fn new(design: &'a Design<'a>) -> Option<Self> {
        let apart = design.family_apart();
        let families = &design.families;
        let mut places = Vec::with_capacity(design.homes.len());
        let mut inner_homes = Vec::new();
        let mut inner_of: Vec<Vec<usize>> = vec![Vec::new(); families.len()];
        for &home in &design.homes {
            if Some(home.family) == apart {
                places.push(home.column);
            } else {
                places.push(inner_homes.len());
                inner_of[home.family].push(inner_homes.len());
                inner_homes.push(home);
            }
        }
        let n_inner = inner_homes.len();
        if n_inner > design.n_rows.max(SMALL_MATRIX) {
            return None; // The matrix would need more memory than the columns
        }
        let mut inner: Vec<Vec<f64>> = (0..n_inner).map(|i| vec![0.0; i + 1]).collect();
        let n_outer = apart.map_or(0, |apart| families[apart].columns.len());
        let mut outer = vec![vec![0.0; n_inner]; n_outer];
        let mut outer_squares = vec![0.0; n_outer];
        let mut roundings = 0;
        for (f, family) in families.iter().enumerate() {
            for (g, other) in families.iter().enumerate().skip(f) {
                roundings = roundings.max(family.roundings(other));
                let (a, b) = (&inner_of[f], &inner_of[g]);
                match apart {
                    Some(apart) if apart == f && f == g => {
                        family.for_each_product(other, |i, _, x| outer_squares[i] += x);
                    }
                    Some(apart) if apart == f => {
                        family.for_each_product(other, |i, j, x| outer[i][b[j]] += x);
                    }
                    Some(apart) if apart == g => {
                        family.for_each_product(other, |i, j, x| outer[j][a[i]] += x);
                    }
                    _ => family.for_each_product(other, |i, j, x| {
                        let (i, j) = (a[i], b[j]);
                        inner[i.max(j)][i.min(j)] += x;
                    }),
                }
            }
        }
        let additions = roundings + design.homes.len() + 30;
        let mut kept = Self {
            design,
            apart,
            rounding: Rounding {
                products: 4.0 * UNIT * additions as f64,
                n_rows: design.n_rows as f64,
            },
            places,
            inner_homes,
            inner_squares: inner.iter().map(|row| row[row.len() - 1]).collect(),
            inner,
            outer,
            outer_squares,
            kept_outer: Vec::new(),
            kept_inner: Vec::new(),
            lower: Vec::new(),
            pivots: Vec::new(),
            is_current: true,
            inverse: 0.0,
        };
        if design.has_constant {
            let coefficients = kept.coefficients(0)?;
            kept.keep(0, coefficients, 1.0)?;
        }
        Some(kept)
    }

    fn is_apart(&self, column: usize) -> bool {
        Some(self.design.homes[column].family) == self.apart
    }

    /// The sum of squares of a column.
    fn squares(&self, column: usize) -> f64 {
        let place = self.places[column];
        if self.is_apart(column) {
            self.outer_squares[place]
        } else {
            self.inner_squares[place]
        }
    }

    /// Whether a term is collinear with the constant and the terms kept so far. If not, it is kept.
    /// `None` if rounding could change the answer.
    fn test(&mut self, term: usize) -> Option<bool> {
        let column = term + usize::from(self.design.has_constant);
        let squares = self.squares(column);
        if squares == 0.0 {
            return Some(true);
        }
        if !SAFE_SQUARES.contains(&squares) {
            return None;
        }
        let rms = (squares / self.design.wsum).sqrt();
        if (rms / TINY_RMS - 1.0).abs() < 1e-6 {
            return None;
        }
        if rms < TINY_RMS {
            return Some(true);
        }
        let coefficients = self.coefficients(column)?;
        // The coefficients on the kept columns apart: the length of a sum of columns at right angles
        // is at most that of what they explain
        let n_outer = self.kept_outer.len() as f64;
        let explained = coefficients.size + f64::from(u8::from(!self.is_apart(column)));
        let reach = 1.0 + coefficients.size + n_outer.sqrt() * explained;
        if let Some(share) = self.surely_left(coefficients.rest / squares, reach) {
            self.keep(column, coefficients, share)?;
            return Some(false);
        }
        // Close to the limit, or nothing left: now with all coefficients
        let (by_family, size) = self.all_coefficients(column, &coefficients);
        let reach = 1.0 + size;
        if let Some(share) = self.surely_left(coefficients.rest / squares, reach) {
            self.keep(column, coefficients, share)?;
            return Some(false);
        }
        if self.is_surely_nothing_left(coefficients.rest / squares, reach) {
            return Some(true);
        }
        // No other coefficients leave less than the right ones, so what these leave in the rows is
        // a limit from above, however they are rounded. It is far closer than the one from cross
        // products if there are many coefficients
        let left = self.rest_on_rows(column, &by_family) / squares.sqrt();
        let own = 4.0 * UNIT * (self.design.families.len() + 3) as f64;
        let kept = self.kept_outer.len() + self.kept_inner.len();
        let rounding = (own + self.rounding.of_projection(kept)) * reach;
        (left + rounding <= SURELY_LESS * RMCOLL_TOL).then_some(true)
    }

    /// At least the share of the squares that is left, if the projection surely keeps the column.
    fn surely_left(&self, share: f64, reach: f64) -> Option<f64> {
        let share = share - self.rounding.products * reach * reach;
        let kept = self.kept_outer.len() + self.kept_inner.len();
        // A missing or negative share stays below every limit.
        let left = share.sqrt() - self.rounding.of_projection(kept) * reach;
        (left >= SURELY_MORE * RMCOLL_TOL).then_some(share)
    }

    /// Whether so little is left that the projection surely finds the column collinear.
    fn is_surely_nothing_left(&self, share: f64, reach: f64) -> bool {
        // Not `max`, which would make 0 of a missing share.
        let share = if share < 0.0 { 0.0 } else { share };
        let share = share + self.rounding.products * reach * reach;
        let kept = self.kept_outer.len() + self.kept_inner.len();
        let left = share.sqrt() + self.rounding.of_projection(kept) * reach;
        left <= SURELY_LESS * RMCOLL_TOL
    }

    fn coefficients(&mut self, column: usize) -> Option<Coefficients> {
        if !self.is_current {
            self.eliminate_again()?;
        }
        let place = self.places[column];
        let (products, start) = if self.is_apart(column) {
            (&self.outer[place], self.outer_squares[place])
        } else {
            (&self.inner[place], self.inner[place][place])
        };
        let products = self.kept_inner.iter().map(|&k| products[k]).collect();
        let (lower, rest) = self.eliminate(products, start);
        let mut inner = lower.clone();
        for k in (0..inner.len()).rev() {
            let (before, from) = inner.split_at_mut(k);
            for (b, l) in before.iter_mut().zip(&self.lower[k]) {
                *b -= l * from[0];
            }
        }
        let sizes = self.kept_inner.iter().zip(&inner);
        let size: f64 = sizes
            .map(|(&k, b)| b.abs() * self.inner_squares[k].sqrt())
            .sum();
        Some(Coefficients {
            inner,
            lower,
            rest,
            size: size / self.squares(column).sqrt(),
        })
    }

    /// The row that a column adds to `L`, and its pivot. `z` has its products with the columns that
    /// `L` has so far, `start` is its own sum of squares.
    fn eliminate(&self, mut z: Vec<f64>, start: f64) -> (Vec<f64>, f64) {
        let mut rest = start;
        for (k, (lower, pivot)) in self.lower.iter().zip(&self.pivots).enumerate() {
            let (before, from) = z.split_at_mut(k);
            from[0] -= dot(lower, before);
            rest -= from[0] / pivot * from[0];
        }
        for (z, pivot) in z.iter_mut().zip(&self.pivots) {
            *z /= pivot;
        }
        (z, rest)
    }

    /// `L D L'` of the kept inner columns after more columns apart are kept.
    fn eliminate_again(&mut self) -> Option<()> {
        self.lower.clear();
        self.pivots.clear();
        for at in 0..self.kept_inner.len() {
            let place = self.kept_inner[at];
            let row = &self.inner[place];
            let products = self.kept_inner[..at].iter().map(|&k| row[k]).collect();
            let (lower, pivot) = self.eliminate(products, row[place]);
            if pivot.is_nan() || pivot <= 0.0 {
                return None;
            }
            self.lower.push(lower);
            self.pivots.push(pivot);
        }
        self.is_current = true;
        Some(())
    }

    /// Keeps a column of which at least `share` of the squares is left. `None` if the kept columns
    /// are now too close to collinear for the bounds of [`Rounding`], which leave out products of two
    /// rounding errors.
    fn keep(&mut self, column: usize, coefficients: Coefficients, share: f64) -> Option<()> {
        let place = self.places[column];
        let explained = coefficients.size + f64::from(u8::from(!self.is_apart(column)));
        self.inverse += (1.0 + coefficients.size.powi(2) + explained.powi(2)) / share;
        let kept = (self.kept_outer.len() + self.kept_inner.len() + 1) as f64;
        let of_projection = self.rounding.of_projection(1) * kept;
        if kept * self.rounding.products * self.inverse > 0.1
            || of_projection * of_projection * self.inverse > 0.01
        {
            return None;
        }
        if !self.is_apart(column) {
            self.lower.push(coefficients.lower);
            self.pivots.push(coefficients.rest);
            self.kept_inner.push(place);
            return Some(());
        }
        let (products, squares) = (&self.outer[place], self.outer_squares[place]);
        for (row, x) in self.inner.iter_mut().zip(products) {
            if *x != 0.0 {
                let part = x / squares;
                for (inner, y) in row.iter_mut().zip(products) {
                    *inner -= part * y;
                }
            }
        }
        self.kept_outer.push(place);
        self.is_current = self.kept_inner.is_empty();
        Some(())
    }

    /// The coefficients on all kept columns, by family and column, and the sum of their sizes if all
    /// columns have length 1.
    fn all_coefficients(&self, column: usize, on_inner: &Coefficients) -> (Vec<Vec<f64>>, f64) {
        let families = self.design.families.iter();
        let mut by_family: Vec<Vec<f64>> = families
            .map(|family| vec![0.0; family.columns.len()])
            .collect();
        for (&k, &b) in self.kept_inner.iter().zip(&on_inner.inner) {
            let home = self.inner_homes[k];
            by_family[home.family][home.column] = b;
        }
        let mut size = 0.0;
        if let Some(apart) = self.apart {
            let place = self.places[column];
            for &k in &self.kept_outer {
                let products = &self.outer[k];
                let own = if self.is_apart(column) {
                    0.0
                } else {
                    products[place]
                };
                let explained = self.kept_inner.iter().zip(&on_inner.inner);
                let explained: f64 = explained.map(|(&i, b)| products[i] * b).sum();
                let b = (own - explained) / self.outer_squares[k];
                by_family[apart][k] = b;
                size += b.abs() * self.outer_squares[k].sqrt();
            }
        }
        (
            by_family,
            on_inner.size + size / self.squares(column).sqrt(),
        )
    }

    /// The length of a column less the kept ones times these coefficients, from the rows.
    fn rest_on_rows(&self, column: usize, by_family: &[Vec<f64>]) -> f64 {
        let home = self.design.homes[column];
        let own = &self.design.families[home.family];
        let mut rest = own.values.to_vec();
        for (row, value) in rest.iter_mut().enumerate() {
            if own.column_at(row) as usize != home.column {
                *value = 0.0;
            }
        }
        for (family, b) in self.design.families.iter().zip(by_family) {
            if b.iter().all(|&b| b == 0.0) {
                continue;
            }
            for (row, (rest, value)) in rest.iter_mut().zip(family.values.iter()).enumerate() {
                if let Some(b) = b.get(family.column_at(row) as usize) {
                    *rest -= value * b;
                }
            }
        }
        norm(&rest)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Expansion, ParseCtx, expand_terms, tested_terms};
    use super::*;

    /// SplitMix64.
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() * n as f64) as usize
        }

        fn pick<T: Copy>(&mut self, items: &[T]) -> T {
            items[self.below(items.len())]
        }

        /// 10 to a power between `low` and `high`.
        fn scale(&mut self, low: f64, high: f64) -> f64 {
            10f64.powf(low + (high - low) * self.next())
        }
    }

    /// Factors of all kinds, and numbers that are nearly or exactly collinear.
    fn data(random: &mut Random) -> StataSession {
        let mut s = StataSession::new(std::env::temp_dir());
        let n = random.pick(&[2, 5, 12, 30, 60, 120]);
        let levels = random.pick(&[2, 3, 6, 15]);
        let wide = random.pick(&[2, 4, 9]);
        let near = match random.below(3) {
            0 => random.scale(-9.0, -1.0),
            // Around the limit
            1 => RMCOLL_TOL * (0.9 + 0.2 * random.next()),
            _ => RMCOLL_TOL * random.scale(-1.0, 1.0),
        };
        let seed = random.below(1_000_000);
        let power = random.pick(&[1, 1, 3]);
        let (small, large) = (random.scale(-12.0, 12.0), random.scale(-12.0, 12.0));
        let mean = random.scale(0.0, 7.0);
        for line in [
            format!("set obs {n}"),
            format!("set seed {seed}"),
            // With a power, the first levels have the most rows
            format!("gen g = 1 + int({levels} * runiform()^{power})"),
            format!("gen h = int({wide} * runiform())"),
            "gen s = int(g / 3)".to_string(),
            "gen t = 1 + mod(_n, 5)".to_string(),
            format!("gen double x = {small:e} * rnormal()"),
            format!("gen double z = {large:e} * (rnormal() + 3)"),
            format!("gen double u = x * (1 + {near:e} * 1.4142 * rnormal())"),
            format!("gen double v = z + {near:e} * z * (h == 1)"),
            "gen double w = 3 * x - z".to_string(),
            "gen one = 7.3".to_string(),
            "gen zero = 0".to_string(),
            "gen year = 1990 + t".to_string(),
            format!("gen double far = {mean:e} + rnormal()"),
            "gen double some = x * (g == 2)".to_string(),
        ] {
            s.eval(&line).unwrap();
        }
        s
    }

    const TERMS: &str = "i.g i.g i.h ibn.g ibn.h i.s i.t i.g#i.h i.g##i.h i.s#i.g i.g#c.x i.g##c.z \
                         ibn.h#c.far i.g#c.x#c.z c.x#c.z c.year#c.year x x z u v w one zero year far \
                         some c.x#c.x 9.g 2.g#1.h i.h#i.t#i.s i.g#i.g i.h#c.u c.far#c.far";

    fn weights(random: &mut Random, n: usize) -> Vec<f64> {
        let scale = random.scale(-8.0, 8.0);
        let kind = random.below(5);
        let mut weight = || match kind {
            0..=2 => 1.0,
            3 => 1.0 + random.below(9) as f64,
            _ => scale * random.next().max(1e-9),
        };
        (0..n).map(|_| weight()).collect()
    }

    fn expand(s: &StataSession, text: &str, sample: &[bool]) -> Expansion {
        let ctx = ParseCtx {
            session: s,
            allow_fv: true,
            allow_ts: true,
        };
        expand_terms(s, ctx.parse(text).unwrap(), sample).unwrap()
    }

    #[test]
    fn cells_and_projection_agree_on_random_designs() {
        let all_terms: Vec<&str> = TERMS.split_whitespace().collect();
        let mut random = Random(20_261_230);
        let (mut designs, mut sure, mut omitted) = (0, 0, 0);
        for _ in 0..500 {
            let s = data(&mut random);
            let n = s.dataset().n_obs();
            for _ in 0..12 {
                let terms = 1 + random.below(6);
                let text: Vec<&str> = (0..terms).map(|_| random.pick(&all_terms)).collect();
                let text = text.join(" ");
                let part = random.pick(&[1.0, 1.0, 0.8, 0.3]);
                let sample: Vec<bool> = (0..n).map(|_| random.next() < part).collect();
                let rows: Vec<usize> = (0..n).filter(|&row| sample[row]).collect();
                if rows.is_empty() {
                    continue;
                }
                let weights = weights(&mut random, n);
                let weights: Vec<f64> = rows.iter().map(|&row| weights[row]).collect();
                let screen = Screen {
                    session: &s,
                    rows: &rows,
                    weights: &weights,
                    wsum: weights.iter().sum(),
                    noconstant: random.below(4) == 0,
                };
                let expansion = expand(&s, &text, &sample);
                let tested = tested_terms(&expansion.terms);
                let terms: Vec<&ExpTerm> = tested.iter().map(|&at| &expansion.terms[at]).collect();
                let expected = screen.by_projection(&terms, false).unwrap();
                designs += 1;
                if let Some(answers) = screen.by_cells(&terms) {
                    assert_eq!(answers, expected, "{text}, {} rows", rows.len());
                    sure += 1;
                    omitted += answers.iter().filter(|is| **is).count();
                }
            }
        }
        // Close to the limit the projection decides, but that is rare
        assert!(sure < designs, "{sure} of {designs}");
        assert!(sure * 100 > designs * 95, "{sure} of {designs}");
        assert!(omitted > 10_000, "{omitted}");
    }

    #[test]
    fn numbers_that_cross_products_cannot_hold_are_left_to_the_projection() {
        let mut s = StataSession::new(std::env::temp_dir());
        for line in [
            "set obs 40",
            "gen g = mod(_n, 4)",
            "gen double big = 1e160 * _n",
            "gen double small = 1e-160 * _n",
            "gen double tiny = 1e-11",
            "gen double less = 9e-12 * mod(_n, 2)",
        ] {
            s.eval(line).unwrap();
        }
        let sample = [true; 40];
        let rows: Vec<usize> = (0..40).collect();
        for (text, is_sure) in [
            ("i.g", true),
            ("i.g big", false),
            ("i.g small", false),
            // The product is infinite, and zero times infinity is not a number
            ("i.g i.g#c.big#c.big", false),
            // Exactly at the limit of a column that is as good as zero, and below it
            ("i.g tiny", false),
            ("i.g less", true),
        ] {
            let screen = Screen {
                session: &s,
                rows: &rows,
                weights: &[1.0; 40],
                wsum: 40.0,
                noconstant: false,
            };
            let expansion = expand(&s, text, &sample);
            let tested = tested_terms(&expansion.terms);
            let terms: Vec<&ExpTerm> = tested.iter().map(|&at| &expansion.terms[at]).collect();
            let answers = screen.by_cells(&terms);
            assert_eq!(answers.is_some(), is_sure, "{text}");
            let expected = screen.by_projection(&terms, false).unwrap();
            assert_eq!(screen.collinear(&terms, false).unwrap(), expected);
            assert_eq!(answers.unwrap_or(expected.clone()), expected);
        }
    }
}
