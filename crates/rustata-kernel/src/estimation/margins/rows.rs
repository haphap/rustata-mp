//! The sums of a margin over the rows, for designs with many columns.
//!
//! A factor puts a one into a single column, so most columns of a wide design are zero in any row.
//! [`ShortRows`] goes directly to the others, for a block of rows at a time. Every sum still adds
//! up its rows in their order. A zero changes no sum over the rows, except where it is multiplied
//! by something that is not finite, and a sum over the columns only in the sign of a zero. Both are
//! checked, so every result has the bits of the loop over all columns in `exec_margins_inner`.
//!
//! Two things save time where a command has many margins ([`add_up`]). Most columns are the same in
//! all of them, and so are the sums that no coefficient enters: each is made once ([`Columns`]).
//! What is left of a margin does not depend on the others, so they run at the same time.

pub(super) mod equations;

use std::collections::HashMap;

use super::{DerivKind, DesignPlan, LogCheck, ObsTable, PlanProduct, PlanTerm, Response, dot};

/// Products of constants up to `LARGEST_CONSTANT` and of `MOST_SLOTS` values up to `LARGEST_VALUE`
/// are finite, hence zero where one of the indicators is.
const LARGEST_VALUE: f64 = 1e75;
const LARGEST_CONSTANT: f64 = 1e80;
const MOST_SLOTS: usize = 3;
/// Rows times columns from which it pays to group the columns.
const SMALLEST_TABLE: usize = 4096;
/// Rows from which blocks of rows are faster even if every column is a group of its own.
const MANY_ROWS: usize = 2048;
/// Rows that are evaluated together.
pub(super) const BLOCK: usize = 128;
/// Rows times passes over them from which other threads help.
const SHARED_WORK: usize = 200_000;
/// Known sums that are kept for the margins to come.
const MOST_KNOWN: usize = 1 << 20;

/// The rows that all margins of one command share.
pub(super) struct Sample<'a> {
    table: &'a ObsTable,
    weights: &'a [f64],
    is_finite: bool,
    /// By slot, once a margin needs them.
    factors: Vec<Option<Factor>>,
    is_small: Vec<Option<bool>>,
    /// Sums of columns, and how many numbers they are.
    known: HashMap<Columns, Vec<f64>>,
    n_known: usize,
}

/// The levels of one slot in ascending order, and the position of each row's level among them.
/// `levels.len()` stands for a number that is no level.
struct Factor {
    levels: Vec<i64>,
    codes: Vec<u32>,
}

/// What to add up.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Quantity {
    Prediction,
    /// The change from the base plan, for `eydx()` that of the logarithm.
    Contrast {
        of_log: bool,
    },
    Slope(DerivKind),
}

/// The sums of one margin, named as in `exec_margins_inner`.
pub(super) struct Sums {
    pub(super) sum: f64,
    pub(super) wsum: f64,
    pub(super) jsum: Vec<f64>,
    pub(super) z1: Vec<f64>,
    pub(super) z0: Vec<f64>,
    /// The element of `jsum` for the auxiliary parameter.
    pub(super) ancillary: f64,
}

/// The offset of each row.
#[derive(Clone, Copy)]
pub(super) enum Offsets<'a> {
    Same(f64),
    ByRow(&'a [f64]),
}

/// One margin, to be added up over `rows`.
pub(super) struct Margin<'a> {
    /// New plans, without a loaded row; `base` is the base plan of a contrast.
    pub(super) plan: DesignPlan,
    pub(super) base: Option<DesignPlan>,
    /// `None` leaves the margin to the loop over all columns.
    pub(super) short: Option<ShortRows<'a>>,
    pub(super) rows: &'a [usize],
    /// The `over()` group: margins of the same group have the same rows.
    pub(super) group: usize,
    pub(super) response: Response,
    pub(super) offsets: Offsets<'a>,
    /// Whether an auxiliary parameter has a derivative too.
    pub(super) has_ancillary: bool,
    pub(super) log_check: LogCheck,
    /// The value of each row that counts, if somebody wants them.
    pub(super) recorded: Option<Vec<(usize, f64)>>,
    /// The result of [`add_up`].
    pub(super) sums: Option<Sums>,
}

/// The columns of a design that can differ from zero.
///
/// The `first` value of a column is that of the design, the `second` that of the base design of a
/// contrast or the derivative of a slope.
pub(super) struct ShortRows<'a> {
    b: &'a [f64],
    quantity: Quantity,
    /// In the order of the columns.
    groups: Vec<Group>,
    is_omitted: Vec<bool>,
    /// A column without influence makes the sum of `first * b` (of `second * b`) `0`, never `-0`.
    no_minus_zero: [bool; 2],
}

/// Columns next to each other, at most one of which is not zero in any row: those of a factor or
/// of an interaction. Or one column that is evaluated in every row.
struct Group {
    /// The slot of each factor, and the number of its codes.
    factors: Vec<(usize, usize)>,
    /// The column for each combination of codes, as a position in the vectors below. Their last
    /// element stands for no column.
    places: Vec<u32>,
    index: Vec<usize>,
    /// The coefficients, 0 if omitted.
    b: Vec<f64>,
    first: Vec<Bits>,
    first_values: Vec<Value>,
    /// Constants and values of each product in the sum for `second`.
    second: Vec<(Vec<Bits>, Vec<Value>)>,
}

/// The columns of a [`Group`], to be multiplied by the weight and added up. Each value is the sum
/// of the products `plus` without that of the products `minus`. No coefficient is involved, so
/// margins with equal columns share the sums.
#[derive(PartialEq, Eq, Hash)]
pub(super) struct Columns {
    /// As in [`Margin`].
    group: usize,
    factors: Vec<(usize, usize)>,
    places: Vec<u32>,
    n_columns: usize,
    plus: Vec<(Vec<Bits>, Vec<Value>)>,
    minus: Vec<(Vec<Bits>, Vec<Value>)>,
}

/// A number that equals another one if it has the same bits.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Bits(u64);

/// One block of rows: the place and the values of each group.
struct Block {
    place: Vec<[u32; BLOCK]>,
    first: Vec<[f64; BLOCK]>,
    second: Vec<[f64; BLOCK]>,
}

/// A factor of a product other than an indicator.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Value {
    Constant(Bits),
    Slot(usize),
}

/// The response at the last point, for rows with the same prediction as the row before.
struct LastPoint {
    z: Option<Bits>,
    jet: (f64, f64, f64),
    /// The derivatives of `g` and `g1` with respect to the auxiliary parameter.
    ancillary: [f64; 2],
}

/// A product whose indicators, the slot and the code of each, are apart.
struct Product {
    at: Vec<(usize, u32)>,
    constant: f64,
    values: Vec<Value>,
}

impl Bits {
    fn of(value: f64) -> Self {
        Self(value.to_bits())
    }

    fn value(self) -> f64 {
        f64::from_bits(self.0)
    }
}

impl Offsets<'_> {
    pub(super) fn is_same(self, other: Self) -> bool {
        match (self, other) {
            (Self::Same(a), Self::Same(b)) => a.to_bits() == b.to_bits(),
            (Self::ByRow(a), Self::ByRow(b)) => std::ptr::eq(a, b),
            _ => false,
        }
    }

    pub(super) fn of(self, row: usize) -> f64 {
        match self {
            Self::Same(offset) => offset,
            Self::ByRow(offsets) => offsets[row],
        }
    }
}

/// The level of a factor that `value` stands for, as in [`super::is_level`].
fn level_of(value: f64) -> Option<i64> {
    let level = value as i64;
    // The comparison is quick; `fract` is for numbers beyond `i64`.
    let is_level = value >= 0.0 && (level as f64 == value || value.fract() == 0.0);
    is_level.then_some(level)
}

/// The groups that a new plan needs at least, which its terms tell without a look at the rows.
fn fewest_groups(plan: &DesignPlan) -> usize {
    let terms = |product: &PlanProduct| &plan.terms[product.terms.clone()];
    let has_level = |term: &PlanTerm| matches!(term, PlanTerm::Level { .. });
    let is_alike = |pair: (&PlanTerm, &PlanTerm)| match pair {
        (PlanTerm::Level { code: a, .. }, PlanTerm::Level { code: b, .. }) => a == b,
        (PlanTerm::Cell(a), PlanTerm::Cell(b)) => a == b,
        (PlanTerm::Const(a), PlanTerm::Const(b)) => a == b,
        _ => false,
    };
    let goes_on = |pair: &&[&PlanProduct]| {
        let (a, b) = (terms(pair[0]), terms(pair[1]));
        a.len() == b.len() && a.iter().any(has_level) && a.iter().zip(b).all(is_alike)
    };
    let constants = plan.raw.iter().filter(|value| **value != 0.0).count();
    // `0.g#c.x` with `g` held at another level.
    let is_zero = |term: &PlanTerm| matches!(term, PlanTerm::Const(0.0));
    let counts = |p: &&PlanProduct| p.prefix != 0.0 && !terms(p).iter().any(is_zero);
    let products: Vec<&PlanProduct> = plan.raw_products.iter().filter(counts).collect();
    constants + products.len() - products.windows(2).filter(goes_on).count()
}

impl Factor {
    fn new(table: &ObsTable, slot: usize) -> Self {
        let values = || (0..table.len()).map(|row| level_of(table.row(row)[slot]));
        let ends = |ends: Option<(i64, i64)>, level: i64| match ends {
            Some((first, last)) => Some((first.min(level), last.max(level))),
            None => Some((level, level)),
        };
        let (first, last) = values().flatten().fold(None, ends).unwrap_or((0, 0));
        let span = last.abs_diff(first);
        let mut levels = Vec::new();
        if span > (4 * table.len() + 1024) as u64 {
            levels.extend(values().flatten());
            levels.sort_unstable();
            levels.dedup();
            let code = |level: i64| levels.partition_point(|other| *other < level);
            let codes = values().map(|level| level.map_or(levels.len(), code) as u32);
            let codes = codes.collect();
            return Self { levels, codes };
        }
        let mut code_of = vec![0; span as usize + 1];
        for level in values().flatten() {
            code_of[level.abs_diff(first) as usize] = 1;
        }
        for (level, code) in (first..=last).zip(&mut code_of) {
            if *code == 1 {
                *code = levels.len() as u32;
                levels.push(level);
            }
        }
        let other = levels.len() as u32;
        let code = |level: i64| code_of[level.abs_diff(first) as usize];
        let codes = values().map(|level| level.map_or(other, code)).collect();
        Self { levels, codes }
    }
}

impl<'a> Sample<'a> {
    pub(super) fn new(table: &'a ObsTable, weights: &'a [f64]) -> Self {
        Self {
            table,
            weights,
            is_finite: weights.iter().all(|w| w.is_finite()),
            factors: (0..table.width()).map(|_| None).collect(),
            is_small: vec![None; table.width()],
            known: HashMap::new(),
            n_known: 0,
        }
    }

    /// `out` becomes the values of `slot` in `rows`, or is multiplied by them.
    fn read(&self, slot: usize, rows: &[usize], out: &mut [f64], set: impl Fn(&mut f64, f64)) {
        let width = self.table.width();
        let is_run = rows
            .last()
            .zip(rows.first())
            .is_some_and(|(b, a)| b - a + 1 == rows.len());
        if is_run {
            let cells = &self.table.cells[rows[0] * width..][..rows.len() * width];
            for (out, row) in out.iter_mut().zip(cells.chunks_exact(width)) {
                set(out, row[slot]);
            }
        } else {
            for (out, &row) in out.iter_mut().zip(rows) {
                set(out, self.table.cells[row * width + slot]);
            }
        }
    }

    fn weights(&self, rows: &[usize], out: &mut [f64; BLOCK]) {
        for (w, &row) in out.iter_mut().zip(rows) {
            *w = self.weights[row];
        }
    }

    /// The column that each row has in a group, by its `factors` and `places`.
    fn places(
        &self,
        rows: &[usize],
        (factors, places): (&[(usize, usize)], &[u32]),
        out: &mut [u32],
    ) {
        let Some(((slot, _), others)) = factors.split_first() else {
            out.fill(0);
            return;
        };
        let codes = |slot: usize| {
            let factor = self.factors[slot].as_ref();
            &factor.expect("the factors of a group are known").codes
        };
        let of_slot = codes(*slot);
        for (place, &row) in out.iter_mut().zip(rows) {
            *place = of_slot[row];
        }
        for (slot, n_codes) in others {
            let of_slot = codes(*slot);
            for (place, &row) in out.iter_mut().zip(rows) {
                *place = *place * *n_codes as u32 + of_slot[row];
            }
        }
        for place in out {
            *place = places[*place as usize];
        }
    }

    /// A product of the `constants` of each place and the `values` of each row.
    fn product(
        &self,
        rows: &[usize],
        (constants, values): (&[Bits], &[Value]),
        place: Option<&[u32]>,
        out: &mut [f64],
    ) {
        match place {
            Some(place) => {
                for (out, place) in out.iter_mut().zip(place) {
                    *out = constants[*place as usize].value();
                }
            }
            None => out.fill(constants[0].value()),
        }
        for value in values {
            match value {
                Value::Constant(v) => {
                    let v = v.value();
                    out.iter_mut().for_each(|out| *out *= v);
                }
                Value::Slot(slot) => self.read(*slot, rows, out, |out, v| *out *= v),
            }
        }
    }

    /// The sum of several products. It starts from 0, which removes the sign of a zero.
    fn products(
        &self,
        rows: &[usize],
        products: &[(Vec<Bits>, Vec<Value>)],
        place: Option<&[u32]>,
        out: &mut [f64],
    ) {
        out.fill(0.0);
        for (constants, values) in products {
            let mut product = [0.0; BLOCK];
            let product = &mut product[..rows.len()];
            self.product(rows, (constants, values), place, product);
            for (sum, product) in out.iter_mut().zip(product) {
                *sum += *product;
            }
        }
    }

    fn levels(&mut self, slot: usize) -> &[i64] {
        let table = self.table;
        &self.factors[slot]
            .get_or_insert_with(|| Factor::new(table, slot))
            .levels
    }

    fn is_small(&mut self, slot: usize) -> bool {
        let table = self.table;
        let is_small = |row| table.row(row)[slot].abs() <= LARGEST_VALUE;
        *self.is_small[slot].get_or_insert_with(|| (0..table.len()).all(is_small))
    }

    /// Set the indicators of a product apart; `Some(None)` if it is zero in all rows. `None` if a
    /// zero of it could be something else, or if it has an unusual form.
    fn take_apart(&mut self, plan: &DesignPlan, product: &PlanProduct) -> Option<Option<Product>> {
        let mut size = product.prefix.abs().max(1.0);
        let mut is_finite = product.prefix.is_finite();
        let mut is_zero = product.prefix == 0.0;
        let mut n_slots = 0;
        let mut taken = Product {
            at: Vec::new(),
            constant: product.prefix,
            values: Vec::new(),
        };
        for term in &plan.terms[product.terms.clone()] {
            match *term {
                PlanTerm::Const(v) => {
                    size *= v.abs().max(1.0);
                    is_finite &= v.is_finite();
                    is_zero |= v == 0.0;
                    taken.values.push(Value::Constant(Bits::of(v)));
                }
                PlanTerm::Cell(slot) => {
                    n_slots += 1;
                    is_finite &= self.is_small(slot);
                    taken.values.push(Value::Slot(slot));
                }
                PlanTerm::Level {
                    code,
                    level,
                    hit: 1.0,
                    miss: 0.0,
                } => {
                    let slot = plan.code_slots[code];
                    let Ok(code) = self.levels(slot).binary_search(&level) else {
                        is_zero = true;
                        continue;
                    };
                    let code = code as u32;
                    match taken.at.iter().find(|(s, _)| *s == slot) {
                        Some((_, known)) => is_zero |= *known != code,
                        None => taken.at.push((slot, code)),
                    }
                }
                PlanTerm::Level { .. } => return None,
            }
        }
        if !is_finite || size > LARGEST_CONSTANT || n_slots > MOST_SLOTS {
            return None;
        }
        taken.at.sort_unstable();
        Some((!is_zero).then_some(taken))
    }

    /// Column `index` of a design, and whether it is `0` and not `-0` in all rows. Without a
    /// `product`, the plan holds its value already.
    fn column(
        &mut self,
        plan: &DesignPlan,
        index: usize,
        product: Option<&PlanProduct>,
    ) -> Option<(Option<Product>, bool)> {
        let known = PlanProduct {
            column: index,
            prefix: plan.raw[index],
            terms: 0..0,
        };
        let is_plus_zero = product.is_none() && known.prefix.to_bits() == 0.0_f64.to_bits();
        let taken = self.take_apart(plan, product.unwrap_or(&known))?;
        Some((taken, is_plus_zero || plan.omitted[index]))
    }
}

impl<'a> ShortRows<'a> {
    /// `None` if the loop over all columns is as good, or needed. The plans are new, without a
    /// loaded row; `base` is the base plan of a contrast.
    pub(super) fn new(
        sample: &mut Sample,
        (plan, base): (&DesignPlan, Option<&DesignPlan>),
        b: &'a [f64],
        n_rows: usize,
        quantity: Quantity,
    ) -> Option<Self> {
        let is_short = |n_groups: usize| n_rows >= MANY_ROWS || 2 * n_groups <= b.len();
        if n_rows.saturating_mul(b.len()) < SMALLEST_TABLE || !is_short(fewest_groups(plan)) {
            return None;
        }
        let rows = Self::grouped(sample, (plan, base), b, quantity, &[])?;
        let rows = is_short(rows.groups.len()).then_some(rows);
        #[cfg(test)]
        let rows = tests::use_or_leave(rows);
        rows
    }

    /// No group goes on beyond the columns `ends`.
    fn grouped(
        sample: &mut Sample,
        (plan, base): (&DesignPlan, Option<&DesignPlan>),
        b: &'a [f64],
        quantity: Quantity,
        ends: &[usize],
    ) -> Option<Self> {
        let is_plain = plan.raw.len() == b.len() && plan.minus.is_none();
        let has_x = !matches!(plan.x_term, PlanTerm::Level { .. });
        if !is_plain || !has_x || !sample.is_finite || b.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let mut groups: Vec<Group> = Vec::new();
        let mut no_minus_zero = [false; 2];
        let mut products = plan.raw_products.iter().peekable();
        let mut of_base = base.map(|base| (base, base.raw_products.iter().peekable()));
        let mut derivatives = plan.deriv_products.iter().peekable();
        for (index, &b) in b.iter().enumerate() {
            let product = products.next_if(|p| p.column == index);
            let (first, is_zero) = sample.column(plan, index, product)?;
            let mut is_zero = [is_zero, false];
            let mut second = Vec::new();
            if let Some((base, products)) = &mut of_base {
                let product = products.next_if(|p| p.column == index);
                let (taken, is_zero_in_base) = sample.column(base, index, product)?;
                is_zero[1] = is_zero_in_base;
                second.extend(taken);
            } else {
                is_zero[1] = derivatives.peek().is_none_or(|p| p.column != index);
                while let Some(product) = derivatives.next_if(|p| p.column == index) {
                    second.extend(sample.take_apart(plan, product)?);
                }
            }
            for (no_minus_zero, is_zero) in no_minus_zero.iter_mut().zip(is_zero) {
                *no_minus_zero |= is_zero && b.is_sign_positive();
            }
            let mut found = first.iter().chain(&second);
            let Some(Product { at, .. }) = found.next() else {
                continue;
            };
            if found.any(|p| p.at != *at) {
                return None;
            }
            let at = at.clone();
            let (constant, values) = first.map_or((0.0, Vec::new()), |p| (p.constant, p.values));
            let (constants, second_values): (Vec<f64>, Vec<Vec<Value>>) =
                second.into_iter().map(|p| (p.constant, p.values)).unzip();
            let place = |group: &Group| {
                let codes = at.iter().map(|(_, code)| *code as usize);
                let factors = codes.zip(&group.factors);
                factors.fold(0, |place, (code, (_, n))| place * n + code)
            };
            let is_next = |group: &Group| {
                group.first_values == values
                    && group.second.iter().map(|(_, v)| v).eq(&second_values)
                    && group
                        .factors
                        .iter()
                        .map(|(slot, _)| slot)
                        .eq(at.iter().map(|(s, _)| s))
                    && !at.is_empty()
                    && group.places[place(group)] == u32::MAX
            };
            let last = groups.last().filter(|_| !ends.contains(&index));
            if !last.is_some_and(is_next) {
                let mut n_places: usize = 1;
                let mut factors = Vec::new();
                for (slot, _) in &at {
                    let n_codes = sample.levels(*slot).len() + 1;
                    n_places = n_places.checked_mul(n_codes)?;
                    factors.push((*slot, n_codes));
                }
                if n_places > 8 * plan.raw.len() + 1024 {
                    return None;
                }
                groups.push(Group {
                    factors,
                    places: vec![u32::MAX; n_places],
                    index: Vec::new(),
                    b: Vec::new(),
                    first: Vec::new(),
                    first_values: values,
                    second: second_values.into_iter().map(|v| (Vec::new(), v)).collect(),
                });
            }
            let group = groups.last_mut().expect("a group");
            let place = place(group);
            group.places[place] = group.index.len() as u32;
            let b = if plan.omitted[index] { 0.0 } else { b };
            group.push(index, b, constant, &constants);
        }
        for group in &mut groups {
            let none = group.index.len() as u32;
            for place in group.places.iter_mut().filter(|place| **place == u32::MAX) {
                *place = none;
            }
            let zeros = vec![0.0; group.second.len()];
            group.push(b.len(), 0.0, 0.0, &zeros);
        }
        Some(Self {
            b,
            quantity,
            groups,
            is_omitted: plan.omitted.clone(),
            no_minus_zero,
        })
    }

    /// The derivatives of the margin are sums of the columns alone: `g` has the slope 1.
    fn is_linear(&self, response: Response) -> bool {
        let is_plain = matches!(
            self.quantity,
            Quantity::Prediction
                | Quantity::Contrast { of_log: false }
                | Quantity::Slope(DerivKind::Dydx)
        );
        is_plain && response == Response::Linear
    }

    fn block(&self) -> Block {
        let zeros = || vec![[0.0; BLOCK]; self.groups.len()];
        let mut block = Block {
            place: vec![[0; BLOCK]; self.groups.len()],
            first: zeros(),
            second: zeros(),
        };
        // A constant column stays as it is.
        for (g, group) in self
            .groups
            .iter()
            .enumerate()
            .filter(|(_, g)| g.is_constant())
        {
            let second = group.second.iter();
            block.first[g] = [group.first[0].value(); BLOCK];
            block.second[g] = [second.fold(0.0, |acc, (c, _)| acc + c[0].value()); BLOCK];
        }
        block
    }

    /// Load the values `first` and `second` of `rows`, as far as they are `needed`.
    fn load(&self, sample: &Sample, rows: &[usize], needed: [bool; 2], block: &mut Block) {
        let n = rows.len();
        for (g, group) in self
            .groups
            .iter()
            .enumerate()
            .filter(|(_, g)| !g.is_constant())
        {
            let place = &mut block.place[g][..n];
            let by_place = (group.factors.as_slice(), group.places.as_slice());
            sample.places(rows, by_place, place);
            let place = Some(&*place).filter(|_| !group.factors.is_empty());
            if needed[0] {
                let first = (group.first.as_slice(), group.first_values.as_slice());
                sample.product(rows, first, place, &mut block.first[g][..n]);
            }
            if needed[1] {
                sample.products(rows, &group.second, place, &mut block.second[g][..n]);
            }
        }
    }

    /// The sum of `values * b` over the columns of each row, never `-0`.
    fn dot(&self, block: &Block, n: usize, values: &[[f64; BLOCK]], out: &mut [f64; BLOCK]) {
        out.fill(0.0);
        for ((group, place), values) in self.groups.iter().zip(&block.place).zip(values) {
            if group.factors.is_empty() {
                let b = group.b[0];
                for (out, value) in out[..n].iter_mut().zip(values) {
                    *out += value * b;
                }
                continue;
            }
            for ((out, place), value) in out[..n].iter_mut().zip(place).zip(values) {
                *out += value * group.b[*place as usize];
            }
        }
    }

    /// `acc += term(row, first, second)` for all columns, row by row. `false` if this is not
    /// neutral for a column of zeros; it is NaN then, and no column of `acc` finite.
    fn add(
        &self,
        block: &Block,
        n: usize,
        acc: &mut [f64],
        term: impl Fn(usize, f64, f64) -> f64,
    ) -> bool {
        for (g, group) in self.groups.iter().enumerate() {
            let (first, second) = (&block.first[g], &block.second[g]);
            if group.factors.is_empty() {
                let mut sum = acc[group.index[0]];
                for i in 0..n {
                    sum += term(i, first[i], second[i]);
                }
                acc[group.index[0]] = sum;
            } else {
                for (i, place) in block.place[g][..n].iter().enumerate() {
                    acc[group.index[*place as usize]] += term(i, first[i], second[i]);
                }
            }
        }
        (0..n).all(|i| term(i, 0.0, 0.0) == 0.0)
    }
}

impl LastPoint {
    fn new() -> Self {
        Self {
            z: None,
            jet: (0.0, 0.0, 0.0),
            ancillary: [0.0; 2],
        }
    }

    /// [`Response::jet`] at `z`, and the derivatives of `g` and `g1` that are `needed`.
    fn at(&mut self, response: Response, z: f64, needed: [bool; 2]) -> (f64, f64, f64) {
        if self.z != Some(Bits::of(z)) {
            *self = Self {
                z: Some(Bits::of(z)),
                jet: response.jet(z),
                ancillary: [
                    if needed[0] { response.g_anc(z) } else { 0.0 },
                    if needed[1] { response.g1_anc(z) } else { 0.0 },
                ],
            };
        }
        self.jet
    }
}

impl Columns {
    /// The columns `group` of a margin of the `over()` group `of`: their `first` or their `second`
    /// values, or their difference.
    fn of(of: usize, group: &Group, part: Part) -> Self {
        let first = || vec![(group.first.clone(), group.first_values.clone())];
        let (plus, minus) = match part {
            Part::First => (first(), Vec::new()),
            Part::Second => (group.second.clone(), Vec::new()),
            Part::Change => (first(), group.second.clone()),
        };
        Self {
            group: of,
            factors: group.factors.clone(),
            places: group.places.clone(),
            n_columns: group.index.len(),
            plus,
            minus,
        }
    }

    /// A constant column of ones, whose sum is that of the weights.
    fn ones(of: usize) -> Self {
        Self {
            group: of,
            factors: Vec::new(),
            places: vec![0],
            n_columns: 2,
            plus: vec![(vec![Bits::of(1.0), Bits::of(0.0)], Vec::new())],
            minus: Vec::new(),
        }
    }

    fn is_zero(&self) -> bool {
        self.plus == self.minus || self.plus.is_empty() && self.minus.is_empty()
    }

    fn add_up(&self, sample: &Sample, rows: &[usize]) -> Vec<f64> {
        let mut sums = vec![0.0; self.n_columns];
        let mut place = [0; BLOCK];
        let [mut w, mut value, mut minus] = [[0.0; BLOCK]; 3];
        for rows in rows.chunks(BLOCK) {
            let n = rows.len();
            sample.weights(rows, &mut w);
            sample.places(rows, (&self.factors, &self.places), &mut place[..n]);
            let of_row = Some(&place[..n]).filter(|_| !self.factors.is_empty());
            sample.products(rows, &self.plus, of_row, &mut value[..n]);
            if !self.minus.is_empty() {
                sample.products(rows, &self.minus, of_row, &mut minus[..n]);
                for (value, minus) in value.iter_mut().zip(&minus) {
                    *value -= minus;
                }
            }
            if self.factors.is_empty() {
                let mut sum = sums[0];
                for (w, value) in w[..n].iter().zip(&value) {
                    sum += w * value;
                }
                sums[0] = sum;
            } else {
                for ((w, value), place) in w.iter().zip(&value).zip(&place[..n]) {
                    sums[*place as usize] += w * value;
                }
            }
        }
        sums
    }
}

/// What [`add_up`] adds up: a margin, or several of them that share their rows.
pub(super) trait Summand<'a>: Send {
    /// The rows, and their `over()` group.
    fn rows(&self) -> (usize, &'a [usize]);
    /// Everything that has to be known for [`Self::take_known`]; empty if nothing is to be done.
    fn all_columns(&self) -> Vec<Columns>;
    /// Rows times passes over them.
    fn work(&self) -> usize {
        self.rows().1.len()
    }
    /// The sums over the rows that the prediction enters.
    fn add_up_rows(&mut self, sample: &Sample);
    /// Fill in the sums that do not depend on the coefficients.
    fn take_known(&mut self, known: &HashMap<Columns, Vec<f64>>);
}

/// Add up the `margins` that have [`ShortRows`], on several of the `threads` if that pays.
pub(super) fn add_up<'a>(
    threads: usize,
    sample: &mut Sample,
    mut margins: Vec<&mut dyn Summand<'a>>,
) {
    let mut known = std::mem::take(&mut sample.known);
    if sample.n_known > MOST_KNOWN {
        known.clear();
        sample.n_known = 0;
    }
    let mut fresh: HashMap<Columns, (&'a [usize], Vec<f64>)> = HashMap::new();
    margins.retain(|margin| {
        let all = margin.all_columns();
        let is_short = !all.is_empty();
        for columns in all {
            if !known.contains_key(&columns) {
                fresh
                    .entry(columns)
                    .or_insert((margin.rows().1, Vec::new()));
            }
        }
        is_short
    });
    let mut tasks: Vec<Task> = Vec::new();
    for (columns, (rows, sums)) in &mut fresh {
        tasks.push(Task::Columns(columns, rows, sums));
    }
    tasks.extend(margins.iter_mut().map(|margin| Task::Margin(&mut **margin)));
    let work = |task: &Task| match task {
        Task::Columns(_, rows, _) => rows.len(),
        Task::Margin(margin) => margin.work(),
    };
    let is_much = tasks.iter().map(work).sum::<usize>() >= SHARED_WORK;
    let of_rows = &*sample;
    crate::parallel::for_each_task(
        if is_much { threads } else { 1 },
        tasks,
        |task| match task {
            Task::Columns(columns, rows, sums) => *sums = columns.add_up(of_rows, rows),
            Task::Margin(margin) => margin.add_up_rows(of_rows),
        },
    );
    for (columns, (_, sums)) in fresh {
        sample.n_known += sums.len();
        known.insert(columns, sums);
    }
    for margin in margins {
        margin.take_known(&known);
    }
    sample.known = known;
}

/// Which values of a [`Group`] to add up.
#[derive(Clone, Copy)]
enum Part {
    First,
    Second,
    /// The first without the second ones.
    Change,
}

/// What one thread does at a time.
enum Task<'t, 'a> {
    Columns(&'t Columns, &'t [usize], &'t mut Vec<f64>),
    Margin(&'t mut dyn Summand<'a>),
}

/// The sums `known` of the columns of a design go to their places in `out`.
fn place_known(
    known: &HashMap<Columns, Vec<f64>>,
    (group, short, part): (usize, &ShortRows, Part),
    out: &mut [f64],
) {
    for of_design in &short.groups {
        let columns = Columns::of(group, of_design, part);
        if columns.is_zero() {
            continue;
        }
        // The last element is for the rows in which the group has no column.
        for (index, sum) in of_design.index.iter().zip(&known[&columns]) {
            if let Some(out) = out.get_mut(*index) {
                *out = *sum;
            }
        }
    }
}

impl Margin<'_> {
    /// The parts of the design whose sums are `z1`, `z0` and, for a linear prediction, `jsum`.
    fn parts(&self, short: &ShortRows) -> [Option<Part>; 3] {
        let is_contrast = matches!(short.quantity, Quantity::Contrast { .. });
        let of_linear = match short.quantity {
            Quantity::Prediction => Part::First,
            Quantity::Contrast { .. } => Part::Change,
            Quantity::Slope(_) => Part::Second,
        };
        [
            Some(Part::First),
            is_contrast.then_some(Part::Second),
            short.is_linear(self.response).then_some(of_linear),
        ]
    }
}

impl<'a> Summand<'a> for Margin<'a> {
    fn rows(&self) -> (usize, &'a [usize]) {
        (self.group, self.rows)
    }

    fn all_columns(&self) -> Vec<Columns> {
        let Some(short) = &self.short else {
            return Vec::new();
        };
        let mut all = vec![Columns::ones(self.group)];
        for part in self.parts(short).into_iter().flatten() {
            let groups = short.groups.iter();
            all.extend(groups.map(|g| Columns::of(self.group, g, part)));
        }
        all.retain(|columns| !columns.is_zero());
        all
    }

    fn take_known(&mut self, known: &HashMap<Columns, Vec<f64>>) {
        let (Some(short), Some(mut sums)) = (&self.short, self.sums.take()) else {
            return;
        };
        // An infinite slope of a line has made all of them NaN.
        let takes_jsum = short.is_linear(self.response) && !sums.jsum.iter().any(|v| v.is_nan());
        sums.wsum = known[&Columns::ones(self.group)][0];
        let out = [&mut sums.z1, &mut sums.z0, &mut sums.jsum];
        let [z1, z0, jsum] = self.parts(short);
        for (part, out) in [z1, z0, jsum.filter(|_| takes_jsum)].into_iter().zip(out) {
            if let Some(part) = part {
                place_known(known, (self.group, short, part), out);
            }
        }
        for (sum, is_omitted) in sums.jsum.iter_mut().zip(&short.is_omitted) {
            if takes_jsum && *is_omitted {
                *sum = 0.0;
            }
        }
        self.sums = Some(sums);
    }

    fn add_up_rows(&mut self, sample: &Sample) {
        let Some(short) = &self.short else { return };
        let (plan, response, offsets) = (&mut self.plan, self.response, self.offsets);
        let (quantity, width) = (short.quantity, short.b.len());
        // One more column for the rows in which a group has none.
        let mut jsum = vec![0.0; width + 1];
        let (mut sum, mut ancillary) = (0.0, 0.0);
        let mut is_finite = true;
        let is_linear = short.is_linear(response);
        let has_second = quantity != Quantity::Prediction;
        // The slope of a line is the same everywhere.
        let has_first = !(is_linear && matches!(quantity, Quantity::Slope(_)));
        let is_log = matches!(quantity, Quantity::Slope(DerivKind::Eydx | DerivKind::Eyex));
        let is_slope = matches!(quantity, Quantity::Slope(_));
        let needed = [!is_slope || is_log, is_slope].map(|needed| needed && self.has_ancillary);
        let (mut last1, mut last0) = (LastPoint::new(), LastPoint::new());
        let mut block = short.block();
        let [mut w, mut eta1, mut eta0, mut x, mut value] = [[0.0; BLOCK]; 5];
        for rows in self.rows.chunks(BLOCK) {
            let n = rows.len();
            short.load(sample, rows, [has_first, has_second], &mut block);
            sample.weights(rows, &mut w);
            if has_first {
                short.dot(&block, n, &block.first, &mut eta1);
            }
            if has_second {
                short.dot(&block, n, &block.second, &mut eta0);
            }
            // The sign of a zero.
            let is_open = |eta: &[f64; BLOCK], part: usize| {
                !short.no_minus_zero[part] && eta[..n].contains(&0.0)
            };
            if has_first && is_open(&eta1, 0) {
                for (eta, &row) in eta1.iter_mut().zip(rows).filter(|(eta, _)| **eta == 0.0) {
                    plan.load(sample.table.row(row));
                    *eta = dot(&plan.active, short.b);
                }
            }
            if has_second && is_open(&eta0, 1) {
                for (eta, &row) in eta0.iter_mut().zip(rows).filter(|(eta, _)| **eta == 0.0) {
                    let row = sample.table.row(row);
                    *eta = if let Some(base) = &mut self.base {
                        base.load(row);
                        dot(&base.active, short.b)
                    } else {
                        plan.load(row);
                        dot(&plan.deriv, short.b)
                    };
                }
            }
            let mut counts = [true; BLOCK];
            match quantity {
                Quantity::Prediction if is_linear => {
                    for (i, &row) in rows.iter().enumerate() {
                        value[i] = eta1[i] + offsets.of(row);
                    }
                }
                Quantity::Contrast { .. } if is_linear => {
                    for (i, &row) in rows.iter().enumerate() {
                        let offset = offsets.of(row);
                        value[i] = (eta1[i] + offset) - (eta0[i] + offset);
                    }
                }
                Quantity::Slope(_) if is_linear => {
                    is_finite &= eta0[..n].iter().all(|eta| eta.is_finite());
                    value = eta0;
                }
                Quantity::Prediction => {
                    let mut scale = [0.0; BLOCK];
                    for (i, &row) in rows.iter().enumerate() {
                        let (y, d, _) = last1.at(response, eta1[i] + offsets.of(row), needed);
                        value[i] = y;
                        scale[i] = w[i] * d;
                        ancillary += w[i] * last1.ancillary[0];
                    }
                    is_finite &= short.add(&block, n, &mut jsum, |i, c, _| scale[i] * c);
                }
                Quantity::Contrast { of_log } => {
                    let [mut y1, mut d1, mut y0, mut d0] = [[0.0_f64; BLOCK]; 4];
                    for (i, &row) in rows.iter().enumerate() {
                        let offset = offsets.of(row);
                        (y1[i], d1[i], _) = last1.at(response, eta1[i] + offset, needed);
                        (y0[i], d0[i], _) = last0.at(response, eta0[i] + offset, needed);
                        let ([a1, _], [a0, _]) = (last1.ancillary, last0.ancillary);
                        if !of_log {
                            value[i] = y1[i] - y0[i];
                            ancillary += w[i] * (a1 - a0);
                        } else if self.log_check.contrast(y1[i], y0[i]) {
                            value[i] = y1[i].ln() - y0[i].ln();
                            ancillary += w[i] * (a1 / y1[i] - a0 / y0[i]);
                        } else {
                            // Adds nothing.
                            (y1[i], d1[i], y0[i], d0[i]) = (1.0, 0.0, 1.0, 0.0);
                            counts[i] = false;
                        }
                    }
                    is_finite &= if of_log {
                        short.add(&block, n, &mut jsum, |i, x1, x0| {
                            w[i] * (d1[i] * x1 / y1[i] - d0[i] * x0 / y0[i])
                        })
                    } else {
                        short.add(&block, n, &mut jsum, |i, x1, x0| {
                            w[i] * (d1[i] * x1 - d0[i] * x0)
                        })
                    };
                }
                Quantity::Slope(kind) => {
                    match plan.x_term {
                        PlanTerm::Cell(slot) => {
                            sample.read(slot, rows, &mut x[..n], |x, v| *x = v);
                        }
                        PlanTerm::Const(v) => x = [v; BLOCK],
                        PlanTerm::Level { .. } => unreachable!("not in short rows"),
                    }
                    if kind == DerivKind::Eydx {
                        x = [1.0; BLOCK];
                    }
                    let [mut y, mut d, mut d_eta, mut slope] = [[0.0; BLOCK]; 4];
                    for (i, &row) in rows.iter().enumerate() {
                        let z = eta1[i] + offsets.of(row);
                        let (yhat, g1, g2) = last1.at(response, z, needed);
                        let [g_anc, g1_anc] = last1.ancillary;
                        (y[i], d[i], d_eta[i]) = (yhat, g1, g2 * eta0[i]);
                        slope[i] = g1 * eta0[i];
                        value[i] = match kind {
                            DerivKind::Dydx => {
                                ancillary += w[i] * g1_anc * eta0[i];
                                slope[i]
                            }
                            DerivKind::Dyex => {
                                ancillary += w[i] * g1_anc * eta0[i] * x[i];
                                slope[i] * x[i]
                            }
                            DerivKind::Eydx | DerivKind::Eyex => {
                                self.log_check.slope(yhat);
                                let dslope = g1_anc * eta0[i];
                                ancillary += w[i] * x[i] * (dslope * yhat - slope[i] * g_anc)
                                    / (yhat * yhat);
                                x[i] * slope[i] / yhat
                            }
                        };
                    }
                    is_finite &= match kind {
                        DerivKind::Dydx => short.add(&block, n, &mut jsum, |i, ck, dk| {
                            w[i] * (d_eta[i] * ck + d[i] * dk)
                        }),
                        DerivKind::Dyex => short.add(&block, n, &mut jsum, |i, ck, dk| {
                            w[i] * (d_eta[i] * ck + d[i] * dk) * x[i]
                        }),
                        DerivKind::Eydx | DerivKind::Eyex => {
                            short.add(&block, n, &mut jsum, |i, ck, dk| {
                                let dslope = d_eta[i] * ck + d[i] * dk;
                                let dyhat = d[i] * ck;
                                w[i] * x[i] * (dslope * y[i] - slope[i] * dyhat) / (y[i] * y[i])
                            })
                        }
                    };
                }
            }
            let of_rows = rows.iter().zip(&value).zip(&w).zip(&counts);
            let of_rows = of_rows.filter(|(_, counts)| **counts);
            if let Some(recorded) = &mut self.recorded {
                let values = of_rows.clone();
                recorded.extend(values.map(|(((row, value), _), _)| (*row, *value)));
            }
            for (((_, value), w), _) in of_rows {
                sum += w * value;
            }
        }
        jsum.truncate(width);
        for (sum, is_omitted) in jsum.iter_mut().zip(&short.is_omitted) {
            if !is_finite {
                *sum = f64::NAN;
            } else if *is_omitted {
                *sum = 0.0;
            }
        }
        self.sums = Some(Sums {
            sum,
            wsum: 0.0,
            jsum,
            z1: vec![0.0; width],
            z0: vec![0.0; width],
            ancillary,
        });
    }
}

impl Group {
    fn push(&mut self, index: usize, b: f64, constant: f64, constants: &[f64]) {
        self.index.push(index);
        self.b.push(b);
        self.first.push(Bits::of(constant));
        for ((of_product, _), constant) in self.second.iter_mut().zip(constants) {
            of_product.push(Bits::of(*constant));
        }
    }

    /// The values of a constant column.
    fn constants(&self) -> impl Iterator<Item = Bits> {
        let second = self.second.iter().map(|(constants, _)| constants[0]);
        std::iter::once(self.first[0]).chain(second)
    }

    fn is_constant(&self) -> bool {
        let mut values = self.second.iter().map(|(_, values)| values);
        self.factors.is_empty() && self.first_values.is_empty() && values.all(Vec::is_empty)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Cov, MovedLags, add_scaled};
    use super::*;
    use crate::estimation::factor::{
        FittedColumnSpec, FittedComponent, FittedDesignSpec, LevelTag,
    };
    use std::collections::{BTreeMap, HashMap};

    struct Lcg(u64);

    impl Lcg {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) as usize % n
        }

        fn pick<T: Copy>(&mut self, from: &[T]) -> T {
            from[self.below(from.len())]
        }
    }

    const VARS: [&str; 5] = ["x", "z", "g", "h", "k"];
    /// Mostly levels, then numbers whose products are not neutral or not finite.
    const VALUES: [f64; 17] = [
        1.0,
        2.0,
        3.0,
        1.0,
        2.0,
        0.0,
        -0.0,
        0.1,
        -1.5,
        -0.25,
        1.7e-300,
        -2.5e70,
        1e19,
        1e80,
        f64::MAX,
        f64::INFINITY,
        f64::NAN,
    ];

    fn bits(values: &[f64]) -> Vec<u64> {
        let canonical = |v: &f64| if v.is_nan() { f64::NAN } else { *v };
        values.iter().map(|v| canonical(v).to_bits()).collect()
    }

    fn design(columns: Vec<(Vec<FittedComponent>, bool)>) -> FittedDesignSpec {
        let column = |(components, is_omitted)| FittedColumnSpec {
            stripe: (String::new(), "c".to_string()),
            components,
            is_base: false,
            is_omitted,
            is_duplicate: false,
            is_empty: false,
            drops_predicted_obs: false,
            perfect_pred_kept_value: 0.0,
        };
        FittedDesignSpec {
            equation: String::new(),
            columns: columns.into_iter().map(column).collect(),
            factor_levels: BTreeMap::new(),
            include_constant: false,
            aliases: None,
            alias_snapshot: None,
        }
    }

    fn continuous(var: &str) -> FittedComponent {
        FittedComponent::Continuous {
            var: var.to_string(),
            omitted_tag: false,
        }
    }

    fn at_level(var: &str, level: i64) -> FittedComponent {
        FittedComponent::FactorLevel {
            var: var.to_string(),
            level,
            tag: LevelTag::Normal,
        }
    }

    /// A few terms, each a product of factors and covariates with a column for every combination.
    fn random_design(rng: &mut Lcg) -> FittedDesignSpec {
        let mut columns = Vec::new();
        for _ in 0..1 + rng.below(4) {
            let mut term = vec![Vec::new()];
            for _ in 0..rng.below(4) {
                let var = rng.pick(&VARS);
                let levels: Vec<FittedComponent> = match rng.below(6) {
                    0 | 1 => vec![continuous(var)],
                    2 => vec![at_level(var, rng.pick(&[-1, 1, 2, 3, i64::MAX]))],
                    _ => (0..=1 + rng.below(3) as i64)
                        .map(|level| at_level(var, level))
                        .collect(),
                };
                let with = |level: &FittedComponent, column: &Vec<FittedComponent>| {
                    let mut column = column.clone();
                    column.push(level.clone());
                    column
                };
                term = levels
                    .iter()
                    .flat_map(|level| term.iter().map(|column| with(level, column)))
                    .collect();
            }
            columns.extend(term.into_iter().map(|c| (c, rng.below(5) == 0)));
        }
        for from in 0..columns.len() {
            if rng.below(12) == 0 {
                let to = rng.below(columns.len());
                columns.swap(from, to);
            }
        }
        design(columns)
    }

    fn random_env(rng: &mut Lcg, values: &[f64]) -> HashMap<String, Cov> {
        let mut fixed = HashMap::new();
        for var in VARS {
            let weights = vec![(1, 0.25), (2, rng.pick(values)), (3, 0.0)];
            let cov = match rng.below(14) {
                0 | 1 => Cov::Value(rng.pick(values)),
                2 => Cov::Mix(weights),
                3 => Cov::Balanced(weights),
                _ => continue,
            };
            fixed.insert(var.to_string(), cov);
        }
        fixed
    }

    /// The loops over all columns, and what they record.
    fn over_all_columns(
        table: &ObsTable,
        weights: &[f64],
        rows: &[usize],
        (plan, base): (&mut DesignPlan, &mut DesignPlan),
        b: &[f64],
        (response, offsets, quantity): (Response, &[f64], Quantity),
    ) -> (Sums, Vec<(usize, f64)>, LogCheck) {
        let zeros = || vec![0.0; b.len()];
        let mut sums = Sums {
            sum: 0.0,
            wsum: 0.0,
            jsum: zeros(),
            z1: zeros(),
            z0: zeros(),
            ancillary: 0.0,
        };
        let (mut recorded, mut check) = (Vec::new(), LogCheck::default());
        for &row in rows {
            let w = weights[row];
            sums.wsum += w;
            plan.load(table.row(row));
            base.load(table.row(row));
            add_scaled(&mut sums.z1, &plan.raw, w);
            let (y, d, d2) = response.jet(dot(&plan.active, b) + offsets[row]);
            let columns = plan.active.iter().zip(&plan.deriv).zip(&base.active);
            let jsum = sums.jsum.iter_mut().zip(columns);
            let value = match quantity {
                Quantity::Prediction => {
                    jsum.for_each(|(j, ((c, _), _))| *j += w * d * c);
                    y
                }
                Quantity::Contrast { of_log } => {
                    add_scaled(&mut sums.z0, &base.raw, w);
                    let (y0, d0, _) = response.jet(dot(&base.active, b) + offsets[row]);
                    if of_log && !check.contrast(y, y0) {
                        continue;
                    }
                    if of_log {
                        jsum.for_each(|(j, ((c, _), c0))| *j += w * (d * c / y - d0 * c0 / y0));
                        y.ln() - y0.ln()
                    } else {
                        jsum.for_each(|(j, ((c, _), c0))| *j += w * (d * c - d0 * c0));
                        y - y0
                    }
                }
                Quantity::Slope(kind) => {
                    let eta_x = dot(&plan.deriv, b);
                    let slope = d * eta_x;
                    let x = if kind == DerivKind::Eydx { 1.0 } else { plan.x };
                    match kind {
                        DerivKind::Dydx => {
                            jsum.for_each(|(j, ((c, dc), _))| *j += w * (d2 * eta_x * c + d * dc));
                            slope
                        }
                        DerivKind::Dyex => {
                            jsum.for_each(|(j, ((c, dc), _))| {
                                *j += w * (d2 * eta_x * c + d * dc) * x;
                            });
                            slope * x
                        }
                        DerivKind::Eydx | DerivKind::Eyex => {
                            check.slope(y);
                            jsum.for_each(|(j, ((c, dc), _))| {
                                let dslope = d2 * eta_x * c + d * dc;
                                *j += w * x * (dslope * y - slope * (d * c)) / (y * y);
                            });
                            x * slope / y
                        }
                    }
                }
            };
            sums.sum += w * value;
            recorded.push((row, value));
        }
        (sums, recorded, check)
    }

    #[test]
    fn short_rows_have_the_bits_of_all_columns() {
        let mut rng = Lcg(2026);
        let names = VARS.map(String::from);
        let (mut n_short, mut n_finite, mut n_groups, mut n_columns) = (0, 0, 0, 0);
        for case in 0..20_000 {
            let design = random_design(&mut rng);
            let width = design.columns.len();
            let some = |rng: &mut Lcg| &VALUES[..rng.pick(&[10, 10, 10, 13, VALUES.len()])];
            let (of_rows, of_b, of_env) = (some(&mut rng), some(&mut rng), some(&mut rng));
            let b: Vec<f64> = (0..width).map(|_| rng.pick(of_b)).collect();
            let mut table = ObsTable::new(&names);
            let n_rows = rng.pick(&[1, 5, 5, 300]);
            for _ in 0..n_rows {
                let row: Vec<f64> = names.iter().map(|_| rng.pick(of_rows)).collect();
                table.push(&row);
            }
            let weights: Vec<f64> = (0..n_rows).map(|_| rng.pick(&[1.0, 1.0, 0.3])).collect();
            let offsets: Vec<f64> = (0..n_rows)
                .map(|_| rng.pick(&[0.0, 0.0, -0.0, 0.7]))
                .collect();
            let rows: Vec<usize> = (0..n_rows).filter(|_| rng.below(6) != 0).collect();
            let quantity = rng.pick(&[
                Quantity::Prediction,
                Quantity::Contrast { of_log: false },
                Quantity::Contrast { of_log: true },
                Quantity::Slope(DerivKind::Dydx),
                Quantity::Slope(DerivKind::Dyex),
                Quantity::Slope(DerivKind::Eydx),
                Quantity::Slope(DerivKind::Eyex),
            ]);
            let x = matches!(quantity, Quantity::Slope(_))
                .then(|| rng.pick(&["x", "x", "z", "g", "1.g", "2.h"]));
            // The base of a contrast mostly differs in one factor only.
            let one = random_env(&mut rng, of_env);
            let mut other = one.clone();
            other.insert("g".to_string(), Cov::Value(1.0));
            if rng.below(8) == 0 {
                other = random_env(&mut rng, of_env);
            }
            let plan = |fixed, x| DesignPlan::new(&design, &table, fixed, x, &MovedLags::default());
            let (plan1, mut plan0) = (plan(&one, x), plan(&other, None));
            let base = matches!(quantity, Quantity::Contrast { .. });
            let mut sample = Sample::new(&table, &weights);
            let plans = (&plan1, base.then_some(&plan0));
            let Some(short) = ShortRows::grouped(&mut sample, plans, &b, quantity, &[]) else {
                continue;
            };
            let response = rng.pick(&[
                Response::Linear,
                Response::Logistic,
                Response::PoissonExp,
                Response::Probit,
            ]);
            let n_short_groups = short.groups.len();
            let margin = |plan: DesignPlan, base, short| Margin {
                plan,
                base,
                short: Some(short),
                rows: &rows,
                group: 0,
                response,
                offsets: Offsets::ByRow(&offsets),
                has_ancillary: false,
                log_check: LogCheck::default(),
                recorded: Some(Vec::new()),
                sums: None,
            };
            // Beside another margin, whose sums it may share, or after it.
            let other_plan = plan(&other, None);
            let of_other = (&other_plan, None);
            let second = ShortRows::grouped(&mut sample, of_other, &b, Quantity::Prediction, &[]);
            let mut second = second.map(|short| margin(plan(&other, None), None, short));
            let mut first = margin(plan1, base.then(|| plan(&other, None)), short);
            if rng.below(2) == 0 {
                add_up(1, &mut sample, second.iter_mut().map(|m| m as _).collect());
                second = None;
            }
            let both = std::iter::once(&mut first)
                .chain(&mut second)
                .map(|m| m as _);
            add_up(rng.pick(&[1, 4]), &mut sample, both.collect());
            let (sums, check) = (first.sums.expect("the sums"), first.log_check);
            let recorded = first.recorded.expect("the values");
            let of_plans = (&mut plan(&one, x), &mut plan0);
            let kind = (response, &offsets[..], quantity);
            let (all, all_recorded, all_check) =
                over_all_columns(&table, &weights, &rows, of_plans, &b, kind);
            n_short += 1;
            n_groups += n_short_groups;
            n_columns += width;
            let context = format!("case {case}: {design:?} {one:?} {x:?} {b:?}");
            let totals = |s: &Sums| bits(&[s.sum, s.wsum]);
            assert_eq!(totals(&sums), totals(&all), "{context}");
            assert_eq!(bits(&sums.z1), bits(&all.z1), "{context}");
            assert_eq!(bits(&sums.z0), bits(&all.z0), "{context}");
            let is_finite = |v: &[f64]| v.iter().all(|v| v.is_finite());
            if is_finite(&all.jsum) {
                n_finite += 1;
                assert_eq!(bits(&sums.jsum), bits(&all.jsum), "{context}");
            } else {
                assert!(!is_finite(&sums.jsum), "{context}");
            }
            let of_recorded = |recorded: &[(usize, f64)]| -> (Vec<usize>, Vec<u64>) {
                let (rows, values): (Vec<usize>, Vec<f64>) = recorded.iter().copied().unzip();
                (rows, bits(&values))
            };
            assert_eq!(
                of_recorded(&recorded),
                of_recorded(&all_recorded),
                "{context}"
            );
            assert_eq!(
                (check.n, check.bad),
                (all_check.n, all_check.bad),
                "{context}"
            );
        }
        assert!(
            n_short > 10_000 && n_finite > 8_000,
            "{n_short} short, {n_finite} finite"
        );
        assert!(
            2 * n_groups < n_columns,
            "{n_groups} of {n_columns} columns"
        );
    }

    /// `x i.g i.h i.g#i.h i.g#c.x _cons` is a group for each term, however many levels there are.
    #[test]
    fn wide_designs_have_a_group_for_each_term() {
        let levels = 40;
        let mut columns = vec![(vec![continuous("x")], false)];
        for var in ["g", "h"] {
            columns.extend((1..=levels).map(|l| (vec![at_level(var, l)], l == 1)));
        }
        for g in 1..=levels {
            columns.extend((1..=levels).map(|h| (vec![at_level("g", g), at_level("h", h)], false)));
        }
        columns.extend((1..=levels).map(|g| (vec![at_level("g", g), continuous("x")], false)));
        columns.push((Vec::new(), false));
        let design = design(columns);
        let mut table = ObsTable::new(&VARS.map(String::from));
        for i in 0..200 {
            table.push(&[0.5, 0.0, f64::from(1 + i % 40), f64::from(1 + i / 5), 0.0]);
        }
        let (b, weights) = (vec![0.25; design.columns.len()], vec![1.0; 200]);
        let mut sample = Sample::new(&table, &weights);
        let of_level = |level: f64| HashMap::from([("g".to_string(), Cov::Value(level))]);
        for (fixed, x, quantity) in [
            (HashMap::new(), None, Quantity::Prediction),
            (of_level(3.0), None, Quantity::Prediction),
            (HashMap::new(), Some("x"), Quantity::Slope(DerivKind::Dydx)),
        ] {
            let plan = DesignPlan::new(&design, &table, &fixed, x, &MovedLags::default());
            let short = ShortRows::new(&mut sample, (&plan, None), &b, table.len(), quantity);
            assert_eq!(short.expect("few groups").groups.len(), 6);
        }
    }

    thread_local! {
        /// Whether all is left to the loop in `exec_margins_inner`, and the margins that were not.
        pub(super) static LEAVES_ALL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        pub(super) static USED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    pub(super) fn use_or_leave(rows: Option<ShortRows<'_>>) -> Option<ShortRows<'_>> {
        let rows = rows.filter(|_| !LEAVES_ALL.get());
        USED.set(USED.get() + usize::from(rows.is_some()));
        rows
    }

    /// Everything that `command` leaves in `r()`, after the loop over all columns or before it.
    pub(super) fn results(
        session: &mut crate::session::StataSession,
        command: &str,
        leaves: bool,
    ) -> String {
        LEAVES_ALL.set(leaves);
        let outcome = session.run_script(command).map(|_| "done");
        LEAVES_ALL.set(false);
        format!("{outcome:?} {:?}", session.r_returns())
    }

    /// A session with `n` rows for all kinds of models.
    pub(super) fn session_of(n: usize) -> crate::session::StataSession {
        let data = "
gen int id = ceil(_n / 10)
gen byte t = 1 + mod(_n - 1, 10)
xtset id t
gen int g = 1 + floor(18 * runiform())
gen byte h = 1 + floor(3 * runiform())
gen double x = rnormal()
gen double off = runiform() / 10
gen double w = .2 + runiform()
gen double y = 3 + x + mod(g, 4) / 3 + rnormal()
gen byte d = y + rnormal() > 3.5
gen int c = floor(2 * runiform() * exp(.2 * x))
replace x = . in 50
drop if g == 2 & h == 1
";
        let mut session = crate::session::StataSession::new(".");
        let script = format!("clear\nset seed 11\nset obs {n}{data}");
        session.run_script(&script).expect("the data");
        session
    }

    const OF_FACTORS: &str = "margins g
margins, dydx(g)
margins g, at(x = (-1 0 1)) over(h)
margins, dydx(x) at(g = (1 3 4))
margins, dydx(x g h) vce(unconditional)";

    /// The formulas exist twice, here and in `exec_margins_inner`.
    #[test]
    fn margins_have_the_bits_of_the_loop_over_all_columns() {
        let kinds = "margins, eyex(x)
margins, dyex(x)
margins, eydx(x)
margins, eydx(g h)";
        let fits = [
            ("regress y x i.g i.h [aw = w]", ""),
            (
                "regress y c.x##c.x i.g##i.h",
                "margins g#h\nmargins h\nmargins r.g",
            ),
            ("logit d x i.g i.h, offset(off)", "margins g, predict(xb)"),
            ("probit d c.x##i.g i.h", "margins g if x > 0"),
            ("poisson c x i.g i.h, vce(cluster id)", "margins g, atmeans"),
            ("xtreg y x L.x i.g i.L.h i.h, re", "margins L.h"),
        ];
        let mut session = session_of(700);
        let mut n_used = Vec::new();
        for (fit, others) in fits {
            session.run_script(fit).expect(fit);
            for command in [OF_FACTORS, kinds, others]
                .iter()
                .flat_map(|text| text.lines())
            {
                let used = USED.get();
                let short = results(&mut session, command, false);
                n_used.push(USED.get() - used);
                let long = results(&mut session, command, true);
                assert_eq!(short, long, "{fit}: {command}");
            }
        }
        let n_short = n_used.iter().filter(|n| **n > 0).count();
        assert!(n_short > 50, "{n_used:?}");
    }

    /// Many rows: margins are prepared together, and several threads add them up.
    #[test]
    fn margins_side_by_side_have_the_bits_of_the_loop_over_all_columns() {
        let mut session = session_of(12_000);
        for fit in [
            "regress y x i.g i.h [aw = w], vce(robust)",
            "logit d c.x##i.h i.g, offset(off) vce(cluster id)",
            "tobit y x i.g i.h, ll(2)",
        ] {
            session.run_script(fit).expect(fit);
            let others = "margins g, predict(ystar(2, .))\nmargins g h, atmeans\nmargins, eydx(*)";
            for command in OF_FACTORS.lines().chain(others.lines()) {
                let used = USED.get();
                session
                    .run_script("set processors 4")
                    .expect("4 processors");
                let four = results(&mut session, command, false);
                let is_used = USED.get() > used;
                session.run_script("set processors 1").expect("1 processor");
                let one = results(&mut session, command, false);
                let all_columns = results(&mut session, command, true);
                assert_eq!(four, all_columns, "{fit}: {command}");
                assert_eq!(one, all_columns, "{fit}: {command}");
                assert!(is_used || four.contains("Err"), "{fit}: {command}");
            }
        }
    }

    /// `margins` remembers the dependencies of the last fit. The next one can have the same columns
    /// and others.
    #[test]
    fn margins_after_another_fit_have_the_dependencies_of_that_fit() {
        let mut session = session_of(700);
        for (times, errors) in [(2, [0, 8]), (3, [8, 0]), (2, [0, 8])] {
            let fit = format!("capture drop twin\ngen double twin = {times} * x\nregress y x twin");
            session.run_script(&fit).expect(&fit);
            for (value, error) in [2, 3, 2].into_iter().zip([errors[0], errors[1], errors[0]]) {
                let command = format!(
                    "margins, at(x = 1 twin = {value})\nassert el(r(error), 1, 1) == {error}"
                );
                session.run_script(&command).expect(&command);
            }
        }
    }
}
