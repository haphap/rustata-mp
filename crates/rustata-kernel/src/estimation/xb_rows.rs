//! The linear prediction `x_i' b` of a fitted design, computed for a block of rows at a time.

use std::cell::{OnceCell, RefCell};
use std::ops::Range;

use crate::dataset::{ColumnData, MAX_STATA_DOUBLE, StataDataset, StataNum, StataVariable};
use crate::estimation::factor::{
    FittedColumnSpec, FittedComponent, FittedDesignSpec, PinnedRows, UnseenLevelPolicy,
};
use crate::estimation::heavy_math::{equation_values, equation_xb};
use crate::estimation::result::EstimationResult;
use crate::runtime::expr::col_fill_packed_block;
use crate::session::SessionError;

/// Rows per block.
const BLOCK: usize = 512;

/// With more columns for factor levels that are not in a [`Levels`] table a walk over the levels of
/// each row is faster, which is what [`FittedDesignSpec::pin_rows`] prepares.
const MAX_LEVEL_COLUMNS: usize = 32;

/// What a loop over rows adds up.
enum Scope {
    All {
        apply_rules: bool,
    },
    /// Some columns. A row is missing if the whole design is.
    Columns(Range<usize>),
    /// The columns of an equation, which alone decide whether a row is missing.
    Equation(String),
}

/// [`FittedDesignSpec::evaluate_xb`] (or [`FittedDesignSpec::evaluate_xb_asif`]) with
/// [`UnseenLevelPolicy::Zero`] for a loop over rows. It computes a block of rows when the loop
/// reaches it; designs that need more than reading numeric variables are evaluated row by row.
pub(crate) struct XbRows<'a> {
    design: &'a FittedDesignSpec,
    dataset: &'a StataDataset,
    beta: &'a [f64],
    scope: Scope,
    blocks: Option<Box<Blocks<'a>>>,
    _pinned: Option<PinnedRows<'a>>,
}

impl<'a> XbRows<'a> {
    pub(crate) fn new(
        design: &'a FittedDesignSpec,
        dataset: &'a StataDataset,
        beta: &'a [f64],
        apply_rules: bool,
    ) -> Self {
        Self::of(design, dataset, beta, Scope::All { apply_rules })
    }

    /// The rows of a model whose coefficients begin with those of its design.
    pub(crate) fn of_model(est: &'a EstimationResult, dataset: &'a StataDataset) -> Self {
        let columns = est.design.columns.len().min(est.b.len());
        Self::of_columns(&est.design, dataset, &est.b, 0..columns)
    }

    /// The sum over some `columns` of the design, `None` where the whole design is missing.
    pub(crate) fn of_columns(
        design: &'a FittedDesignSpec,
        dataset: &'a StataDataset,
        beta: &'a [f64],
        columns: Range<usize>,
    ) -> Self {
        Self::of(design, dataset, beta, Scope::Columns(columns))
    }

    /// [`crate::estimation::heavy_math::eval_equation_xb`] for a loop over rows.
    pub(crate) fn of_equation(
        design: &'a FittedDesignSpec,
        dataset: &'a StataDataset,
        beta: &'a [f64],
        equation: &str,
    ) -> Self {
        Self::of(design, dataset, beta, Scope::Equation(equation.to_string()))
    }

    fn of(
        design: &'a FittedDesignSpec,
        dataset: &'a StataDataset,
        beta: &'a [f64],
        scope: Scope,
    ) -> Self {
        let blocks = Blocks::new(design, dataset, beta, &scope).map(Box::new);
        let _pinned = match (&blocks, &scope) {
            (Some(_), _) | (_, Scope::Equation(_)) => None,
            _ => design.pin_rows(dataset, beta),
        };
        Self {
            design,
            dataset,
            beta,
            scope,
            blocks,
            _pinned,
        }
    }

    /// Whether the rows come from blocks. Otherwise each one is evaluated by itself.
    pub(crate) fn is_in_blocks(&self) -> bool {
        self.blocks.is_some()
    }

    /// `x_i' b`, or `None` when it evaluates to missing.
    #[inline]
    pub(crate) fn get(&mut self, row: usize) -> Result<Option<f64>, SessionError> {
        match &mut self.blocks {
            Some(blocks) if row < blocks.n_obs => Ok(blocks.xb(row)),
            _ => self.single(row),
        }
    }

    fn single(&self, row: usize) -> Result<Option<f64>, SessionError> {
        let (design, beta, zero) = (self.design, self.beta, UnseenLevelPolicy::Zero);
        match &self.scope {
            Scope::All { apply_rules: true } => design.evaluate_xb(self.dataset, row, beta, zero),
            Scope::All { apply_rules: false } => {
                design.evaluate_xb_asif(self.dataset, row, beta, zero)
            }
            Scope::Columns(columns) => {
                let found = design.evaluate_row(self.dataset, row, zero)?;
                Ok(found.map(|x| columns.clone().fold(0.0, |sum, c| sum + x[c] * beta[c])))
            }
            Scope::Equation(equation) => equation_xb(design, beta, equation, self.dataset, row),
        }
    }

    /// The columns that are not zero on a row, with their values, in order. False when the row
    /// evaluates to missing. The rules for perfect predictors always apply.
    pub(crate) fn nonzeros(
        &mut self,
        row: usize,
        found: &mut Vec<(usize, f64)>,
    ) -> Result<bool, SessionError> {
        found.clear();
        if let Some(blocks) = &mut self.blocks
            && row < blocks.n_obs
        {
            return Ok(blocks.nonzeros(row, found));
        }
        let columns = match &self.scope {
            Scope::Equation(equation) => {
                let is_there = equation_values(self.design, equation, self.dataset, row, found)?;
                found.retain(|&(_, x)| x != 0.0);
                return Ok(is_there);
            }
            Scope::All { .. } => 0..self.design.columns.len(),
            Scope::Columns(columns) => columns.clone(),
        };
        let zero = UnseenLevelPolicy::Zero;
        let Some(x) = self.design.evaluate_row(self.dataset, row, zero)? else {
            return Ok(false);
        };
        found.extend(columns.map(|c| (c, x[c])).filter(|&(_, x)| x != 0.0));
        Ok(true)
    }
}

/// `e(V)` for quadratic forms with rows that are mostly zeros.
pub(crate) struct Covariance<'a> {
    v: &'a [f64],
    size: usize,
    is_finite: OnceCell<bool>,
}

impl<'a> Covariance<'a> {
    pub(crate) fn new(v: &'a [f64], size: usize) -> Self {
        Self {
            v,
            size,
            is_finite: OnceCell::new(),
        }
    }

    /// `x' V x` over the columns `among`, of which only the `found` ones are not zero.
    pub(crate) fn quad_form(&self, found: &[(usize, f64)], among: &[usize]) -> f64 {
        let mut sum = 0.0;
        let is_finite = || self.v.iter().all(|v| v.is_finite());
        if *self.is_finite.get_or_init(is_finite) {
            // The other columns would add zeros.
            for &(a, x) in found {
                for &(c, y) in found {
                    sum += x * self.v[a * self.size + c] * y;
                }
            }
            return sum;
        }
        let mut all = vec![0.0; self.size];
        for &(c, x) in found {
            all[c] = x;
        }
        for &(a, x) in found {
            for &c in among {
                sum += x * self.v[a * self.size + c] * all[c];
            }
        }
        sum
    }
}

/// Several equations of one model for a loop over rows. Each is prepared when the loop first asks
/// for it.
pub(crate) struct EquationRows<'a> {
    est: &'a EstimationResult,
    dataset: &'a StataDataset,
    equations: RefCell<Vec<(String, XbRows<'a>)>>,
    offsets: RefCell<Vec<(String, OffsetRows<'a>)>>,
    covariance: Covariance<'a>,
    found: RefCell<Vec<(usize, f64)>>,
}

impl<'a> EquationRows<'a> {
    pub(crate) fn new(est: &'a EstimationResult, dataset: &'a StataDataset) -> Self {
        Self {
            est,
            dataset,
            equations: RefCell::default(),
            offsets: RefCell::default(),
            covariance: Covariance {
                v: &est.v,
                size: est.stripes.len(),
                // Its cells that belong to zeros never count here.
                is_finite: OnceCell::from(true),
            },
            found: RefCell::default(),
        }
    }

    fn read<T>(&self, equation: &str, read: impl FnOnce(&mut XbRows<'a>) -> T) -> T {
        let mut equations = self.equations.borrow_mut();
        let at = match equations.iter().position(|(name, _)| name == equation) {
            Some(at) => at,
            None => {
                let (design, beta) = (&self.est.design, &self.est.b);
                let rows = XbRows::of_equation(design, self.dataset, beta, equation);
                equations.push((equation.to_string(), rows));
                equations.len() - 1
            }
        };
        read(&mut equations[at].1)
    }

    /// `x_i' b` of an equation, or `None` when it evaluates to missing.
    pub(crate) fn xb(&self, equation: &str, row: usize) -> Result<Option<f64>, SessionError> {
        self.read(equation, |rows| rows.get(row))
    }

    /// [`crate::estimation::heavy_math::eval_equation_stdp`] for a loop over rows.
    pub(crate) fn stdp(&self, equation: &str, row: usize) -> Result<Option<f64>, SessionError> {
        let found = &mut *self.found.borrow_mut();
        if !self.read(equation, |rows| rows.nonzeros(row, found))? {
            return Ok(None);
        }
        let q = self.covariance.quad_form(found, &[]);
        Ok((q.is_finite() && q >= 0.0).then(|| q.sqrt()))
    }

    /// The variable in the macro `name` of the results, or its logarithm if that says `ln()`: 0
    /// without it, `None` where it is missing.
    pub(crate) fn offset(
        &self,
        name: &str,
        row: usize,
        nooffset: bool,
    ) -> Result<Option<f64>, SessionError> {
        if nooffset {
            return Ok(Some(0.0));
        }
        let mut offsets = self.offsets.borrow_mut();
        if let Some((_, offset)) = offsets.iter().find(|(known, _)| known == name) {
            return offset.get(row);
        }
        let offset = OffsetRows::new(self.est, name, self.dataset);
        let value = offset.get(row);
        offsets.push((name.to_string(), offset));
        value
    }
}

/// `e(offset)` for a loop over rows.
pub(crate) struct OffsetRows<'a> {
    /// The name of the variable, its data if it exists, and whether the offset is its logarithm.
    variable: Option<(&'a str, Option<&'a ColumnData>, bool)>,
}

impl<'a> OffsetRows<'a> {
    pub(crate) const NONE: Self = Self { variable: None };

    /// The offset in the macro `name` of the results: `varname` or `ln(varname)`.
    pub(crate) fn new(est: &'a EstimationResult, name: &str, dataset: &'a StataDataset) -> Self {
        let raw = est.macros.get(name).map_or("", |raw| raw.trim());
        let (name, take_ln) = match raw.strip_prefix("ln(").and_then(|s| s.strip_suffix(')')) {
            Some(inner) => (inner.trim(), true),
            None => (raw, false),
        };
        let data = dataset.variable(name).map(StataVariable::data);
        Self {
            variable: (!name.is_empty()).then_some((name, data, take_ln)),
        }
    }

    /// The offset of a row: 0 without one, `None` if it is missing.
    #[inline]
    pub(crate) fn get(&self, row: usize) -> Result<Option<f64>, SessionError> {
        let Some((name, data, take_ln)) = self.variable else {
            return Ok(Some(0.0));
        };
        let Some(data) = data else {
            return Err(SessionError::runtime(
                111,
                format!("variable {name} not found"),
            ));
        };
        Ok(match data.get_num(row) {
            Some(StataNum::Finite(v)) if take_ln => (v > 0.0).then(|| v.ln()),
            Some(StataNum::Finite(v)) => Some(v),
            _ => None,
        })
    }
}

/// A column of the design: a product of variables, 0 where a factor variable has another level.
struct Term {
    /// The variables, by their place in [`Blocks::sources`].
    factors: Vec<usize>,
    levels: Vec<(usize, f64)>,
}

impl Term {
    /// `None` if a component is not a numeric variable of the data.
    fn new<'a>(
        column: &FittedColumnSpec,
        dataset: &'a StataDataset,
        sources: &mut Vec<&'a ColumnData>,
    ) -> Option<Self> {
        let mut slot_of = |name: &str| {
            let var = &dataset.variables()[dataset.variable_index(name)?];
            if !var.storage_type().is_numeric() {
                return None;
            }
            let data = var.data();
            let known = sources.iter().position(|&s| std::ptr::eq(s, data));
            Some(known.unwrap_or_else(|| {
                sources.push(data);
                sources.len() - 1
            }))
        };
        let mut term = Self {
            factors: Vec::new(),
            levels: Vec::new(),
        };
        for component in &column.components {
            match component {
                FittedComponent::Constant => {}
                FittedComponent::Continuous { var, .. } => term.factors.push(slot_of(var)?),
                FittedComponent::FactorLevel { var, level, .. } => {
                    let value = *level as f64;
                    if *level < 0 || value as i64 != *level {
                        return None;
                    }
                    term.levels.push((slot_of(var)?, value));
                }
            }
        }
        Some(term)
    }

    /// Writes the column for the rows of a block.
    fn write(&self, values: &[f64], out: &mut [f64]) {
        out.fill(1.0);
        for &slot in &self.factors {
            for (out, v) in out.iter_mut().zip(&values[slot * BLOCK..]) {
                *out *= v;
            }
        }
        for &(slot, level) in &self.levels {
            for (out, &v) in out.iter_mut().zip(&values[slot * BLOCK..]) {
                *out = if v == level { *out } else { 0.0 };
            }
        }
    }

    /// The column in the row `i` of a block.
    fn at(&self, values: &[f64], i: usize) -> f64 {
        let mut levels = self.levels.iter();
        match levels.all(|&(slot, level)| values[slot * BLOCK + i] == level) {
            true => product(&self.factors, values, i),
            false => 0.0,
        }
    }

    /// Whether the columns differ at most in the levels of the same factor variables.
    fn is_like(&self, other: &Self) -> bool {
        let slots = self.levels.iter().map(|level| level.0);
        self.factors == other.factors && slots.eq(other.levels.iter().map(|level| level.0))
    }
}

fn product(factors: &[usize], values: &[f64], i: usize) -> f64 {
    let factors = factors.iter().map(|slot| values[slot * BLOCK + i]);
    factors.fold(1.0, |product, v| product * v)
}

/// Columns that follow each other and differ only in their levels, such as those of `i.firm` or
/// `i.firm#c.x`. At most one of them is not zero on a row, and a table tells which.
struct Levels {
    factors: Vec<usize>,
    ranks: Vec<Ranks>,
    cells: Cells,
}

/// The column of each combination of ranks.
enum Cells {
    All(Vec<u32>),
    /// Few of the combinations have a column. Sorted.
    Some(Vec<(u64, u32)>),
}

const NONE: u32 = u32::MAX;

impl Levels {
    /// Fewer columns are not worth a table.
    const LEAST: usize = 4;

    /// `None` if two columns have the same levels.
    fn new(columns: &[(Term, usize)], n_obs: usize) -> Option<Self> {
        let first = &columns.first()?.0;
        let ranks = (0..first.levels.len()).map(|k| {
            let levels = columns.iter().map(|(term, _)| term.levels[k].1).collect();
            Ranks::new(first.levels[k].0, levels, n_obs)
        });
        let ranks: Vec<Ranks> = ranks.collect();
        let mut counts = ranks.iter().map(|ranks| ranks.sorted.len() as u64);
        let size = counts.try_fold(1u64, |size, count| size.checked_mul(count))?;
        let mut cells = Vec::with_capacity(columns.len());
        for (term, column) in columns {
            let mut key = 0;
            for (ranks, &(_, level)) in ranks.iter().zip(&term.levels) {
                key = key * ranks.sorted.len() as u64 + u64::from(ranks.of(level)?);
            }
            cells.push((key, u32::try_from(*column).ok().filter(|&c| c != NONE)?));
        }
        cells.sort_unstable();
        if cells.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return None;
        }
        let cells = if size <= (16 * columns.len() as u64).max(1024) {
            let mut all = vec![NONE; size as usize];
            for (key, column) in cells {
                all[key as usize] = column;
            }
            Cells::All(all)
        } else {
            Cells::Some(cells)
        };
        Some(Self {
            factors: first.factors.clone(),
            ranks,
            cells,
        })
    }

    /// The column that is not zero in the row `i` of a block.
    #[inline]
    fn column(&self, values: &[f64], i: usize) -> Option<usize> {
        let mut key = 0;
        for ranks in &self.ranks {
            let rank = ranks.of(values[ranks.slot * BLOCK + i])?;
            key = key * ranks.sorted.len() as u64 + u64::from(rank);
        }
        let column = match &self.cells {
            Cells::All(cells) => cells[key as usize],
            Cells::Some(cells) => {
                let at = cells.binary_search_by_key(&key, |cell| cell.0).ok()?;
                cells[at].1
            }
        };
        (column != NONE).then_some(column as usize)
    }
}

/// The levels of a factor variable, counted from the smallest.
struct Ranks {
    /// The variable, by its place in [`Blocks::sources`].
    slot: usize,
    sorted: Vec<f64>,
    /// The rank of each whole number, empty if the largest level is too large for it.
    by_level: Vec<u32>,
}

impl Ranks {
    fn new(slot: usize, mut levels: Vec<f64>, n_obs: usize) -> Self {
        levels.sort_unstable_by(f64::total_cmp);
        levels.dedup();
        let largest = levels.last().map_or(0, |&level| level as usize);
        let limit = (16 * levels.len()).max(4096).max(n_obs.min(1 << 16));
        let mut by_level = Vec::new();
        if largest < limit {
            by_level.resize(largest + 1, NONE);
            for (rank, &level) in (0..).zip(&levels) {
                by_level[level as usize] = rank;
            }
        }
        Self {
            slot,
            sorted: levels,
            by_level,
        }
    }

    #[inline]
    fn of(&self, value: f64) -> Option<u32> {
        if self.by_level.is_empty() {
            let at = self.sorted.partition_point(|&level| level < value);
            return (self.sorted.get(at) == Some(&value)).then_some(at as u32);
        }
        let whole = value as usize;
        if whole as f64 != value {
            return None;
        }
        self.by_level
            .get(whole)
            .copied()
            .filter(|&rank| rank != NONE)
    }
}

/// Columns that are not omitted, in order.
enum Part {
    Column(Term, usize),
    Levels(Levels),
}

struct Blocks<'a> {
    n_obs: usize,
    beta: &'a [f64],
    /// The variables of the design, each once.
    sources: Vec<&'a ColumnData>,
    parts: Vec<Part>,
    /// The omitted columns with a prediction rule, and the value that keeps a row.
    rules: Vec<(Term, f32)>,
    /// The blocks in `values` and in `xb`, `usize::MAX` before the first.
    read: usize,
    summed: usize,
    xb: [f64; BLOCK],
    /// False where the prediction is missing.
    present: [bool; BLOCK],
    /// The values of the variables in the block, [`BLOCK`] for each.
    values: Vec<f64>,
    column: [f64; BLOCK],
}

impl<'a> Blocks<'a> {
    fn new(
        design: &FittedDesignSpec,
        dataset: &'a StataDataset,
        beta: &'a [f64],
        scope: &Scope,
    ) -> Option<Self> {
        if beta.len() != design.columns.len() && matches!(scope, Scope::All { .. }) {
            return None;
        }
        let n_obs = dataset.n_obs();
        let mut sources = Vec::new();
        let (mut parts, mut rules) = (Vec::new(), Vec::new());
        let mut alike: Vec<(Term, usize)> = Vec::new();
        for (at, column) in design.columns.iter().enumerate() {
            let is_added = match scope {
                Scope::All { .. } => true,
                Scope::Columns(columns) => columns.contains(&at),
                Scope::Equation(equation) if column.stripe.0 != *equation => continue,
                Scope::Equation(_) => true,
            };
            // An omitted column adds `0 * b`: nothing if `b` is finite.
            if is_added && !beta.get(at)?.is_finite() {
                return None;
            }
            // A missing value counts in an omitted column too, so its variables are read as well.
            let term = Term::new(column, dataset, &mut sources)?;
            if column.is_omitted {
                let apply_rules = !matches!(scope, Scope::All { apply_rules: false });
                if apply_rules && column.drops_predicted_obs {
                    rules.push((term, column.perfect_pred_kept_value as f32));
                }
            } else if is_added {
                if alike.last().is_some_and(|(last, _)| !last.is_like(&term)) {
                    Self::add_parts(&mut alike, n_obs, &mut parts);
                }
                alike.push((term, at));
            }
        }
        Self::add_parts(&mut alike, n_obs, &mut parts);
        let of_levels =
            |part: &&Part| matches!(part, Part::Column(term, _) if !term.levels.is_empty());
        if parts.iter().filter(of_levels).count() > MAX_LEVEL_COLUMNS {
            return None;
        }
        Some(Self {
            n_obs,
            beta,
            values: vec![0.0; sources.len() * BLOCK],
            sources,
            parts,
            rules,
            read: usize::MAX,
            summed: usize::MAX,
            xb: [0.0; BLOCK],
            present: [true; BLOCK],
            column: [0.0; BLOCK],
        })
    }

    /// Moves columns that differ at most in their levels to the `parts`.
    fn add_parts(alike: &mut Vec<(Term, usize)>, n_obs: usize, parts: &mut Vec<Part>) {
        let is_table = |(term, _): &(Term, usize)| !term.levels.is_empty();
        if alike.len() >= Levels::LEAST
            && alike.first().is_some_and(is_table)
            && let Some(levels) = Levels::new(alike, n_obs)
        {
            parts.push(Part::Levels(levels));
            alike.clear();
        }
        parts.extend(alike.drain(..).map(|(term, at)| Part::Column(term, at)));
    }

    #[inline]
    fn xb(&mut self, row: usize) -> Option<f64> {
        if row / BLOCK != self.summed {
            self.sum(row / BLOCK);
        }
        let i = row % BLOCK;
        self.present[i].then_some(self.xb[i])
    }

    fn nonzeros(&mut self, row: usize, found: &mut Vec<(usize, f64)>) -> bool {
        if row / BLOCK != self.read {
            self.read(row / BLOCK);
        }
        let i = row % BLOCK;
        if !self.present[i] {
            return false;
        }
        for part in &self.parts {
            let (column, x) = match part {
                Part::Column(term, column) => (*column, term.at(&self.values, i)),
                Part::Levels(levels) => match levels.column(&self.values, i) {
                    Some(column) => (column, product(&levels.factors, &self.values, i)),
                    None => continue,
                },
            };
            if x != 0.0 {
                found.push((column, x));
            }
        }
        true
    }

    /// Reads the variables of a block and finds its missing rows.
    fn read(&mut self, block: usize) {
        self.read = block;
        let start = block * BLOCK;
        let len = BLOCK.min(self.n_obs - start);
        let present = &mut self.present[..len];
        present.fill(true);
        for (source, values) in self.sources.iter().zip(self.values.chunks_exact_mut(BLOCK)) {
            col_fill_packed_block(source, start, &mut values[..len]);
            for (present, v) in present.iter_mut().zip(&*values) {
                // The codes of missing values are above the largest number.
                *present &= v.abs() <= MAX_STATA_DOUBLE;
            }
        }
        let column = &mut self.column[..len];
        for (term, kept) in &self.rules {
            term.write(&self.values, column);
            for (present, x) in present.iter_mut().zip(&*column) {
                *present &= *x as f32 == *kept;
            }
        }
    }

    fn sum(&mut self, block: usize) {
        if block != self.read {
            self.read(block);
        }
        self.summed = block;
        let len = BLOCK.min(self.n_obs - block * BLOCK);
        let (xb, column) = (&mut self.xb[..len], &mut self.column[..len]);
        xb.fill(0.0);
        for part in &self.parts {
            let (term, b) = match part {
                Part::Column(term, at) => (term, self.beta[*at]),
                Part::Levels(levels) => {
                    for (i, xb) in xb.iter_mut().enumerate() {
                        if let Some(at) = levels.column(&self.values, i) {
                            *xb += product(&levels.factors, &self.values, i) * self.beta[at];
                        }
                    }
                    continue;
                }
            };
            if let ([slot], []) = (term.factors.as_slice(), term.levels.as_slice()) {
                for (xb, x) in xb.iter_mut().zip(&self.values[slot * BLOCK..]) {
                    *xb += x * b;
                }
                continue;
            }
            term.write(&self.values, column);
            for (xb, x) in xb.iter_mut().zip(&*column) {
                *xb += x * b;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimation::heavy_math::{eval_equation_stdp, eval_equation_xb};
    use crate::session::StataSession;

    /// All rows as the loop reads them, and one by one.
    fn check(session: &StataSession, est: &EstimationResult, blocks: bool) {
        let ds = session.dataset();
        for apply_rules in [true, false] {
            let mut rows = XbRows::new(&est.design, ds, &est.b, apply_rules);
            assert_eq!(rows.blocks.is_some(), blocks);
            let one = |row| {
                let zero = UnseenLevelPolicy::Zero;
                if apply_rules {
                    est.design.evaluate_xb(ds, row, &est.b, zero)
                } else {
                    est.design.evaluate_xb_asif(ds, row, &est.b, zero)
                }
            };
            // Every row, then some again in another order.
            let jumps = [0, ds.n_obs() - 1, 511, 512, 3];
            for row in (0..ds.n_obs()).chain(jumps) {
                let expected = one(row).unwrap().map(f64::to_bits);
                let found = rows.get(row).unwrap().map(f64::to_bits);
                assert_eq!(found, expected, "row {row}");
            }
            assert!(rows.get(ds.n_obs()).is_err());
        }
        check_parts(session, est);
    }

    /// Each equation and some of the columns, with standard errors, as the loop reads them and one
    /// by one.
    fn check_parts(session: &StataSession, est: &EstimationResult) {
        let ds = session.dataset();
        let bits = |x: Option<f64>| x.map(f64::to_bits);
        let equations = EquationRows::new(est, ds);
        let mut names: Vec<&str> = est.stripes.iter().map(|stripe| stripe.0.as_str()).collect();
        names.dedup();
        for name in names {
            for row in 0..ds.n_obs() {
                let xb = eval_equation_xb(&est.design, &est.b, name, session, row).unwrap();
                let size = est.stripes.len();
                let stdp = eval_equation_stdp(&est.design, &est.v, size, name, session, row);
                assert_eq!(
                    bits(equations.xb(name, row).unwrap()),
                    bits(xb),
                    "{name} {row}"
                );
                let found = equations.stdp(name, row).unwrap();
                assert_eq!(bits(found), bits(stdp.unwrap()), "{name} {row}");
            }
        }
        let n = est.design.columns.len();
        for columns in [0..n, 0..n / 2, n / 3..n] {
            let mut rows = XbRows::of_columns(&est.design, ds, &est.b, columns.clone());
            let mut found = Vec::new();
            for row in 0..ds.n_obs() {
                let x = est.design.evaluate_row(ds, row, UnseenLevelPolicy::Zero);
                let x = x.unwrap();
                let xb = x.as_ref().map(|x| {
                    let xb = columns.clone().map(|c| x[c] * est.b[c]);
                    xb.fold(0.0, |sum, x| sum + x)
                });
                assert_eq!(bits(rows.get(row).unwrap()), bits(xb), "{columns:?} {row}");
                assert_eq!(rows.nonzeros(row, &mut found).unwrap(), x.is_some());
                let x = x.unwrap_or_default().into_iter().enumerate();
                let x = x.filter(|(c, x)| columns.contains(c) && *x != 0.0);
                assert_eq!(found, x.collect::<Vec<_>>(), "{columns:?} {row}");
            }
        }
    }

    #[test]
    fn quadratic_forms_skip_zeros_unless_the_covariance_is_not_finite() {
        let v = [2.0, 0.5, f64::NAN, 0.5, 3.0, 1.0, f64::NAN, 1.0, 4.0];
        let x = [(0, 1.5), (1, -2.0)];
        let covariance = Covariance::new(&v, 3);
        assert_eq!(
            covariance.quad_form(&x, &[0, 1]),
            1.5 * 1.5 * 2.0 - 3.0 + 12.0
        );
        assert!(covariance.quad_form(&x, &[0, 1, 2]).is_nan());
        let v = v.map(|v| if v.is_nan() { 7.0 } else { v });
        let covariance = Covariance::new(&v, 3);
        assert_eq!(
            covariance.quad_form(&x, &[0, 1, 2]),
            1.5 * 1.5 * 2.0 - 3.0 + 12.0
        );
        assert_eq!(covariance.quad_form(&[], &[0, 1, 2]), 0.0);
    }

    #[test]
    fn blocks_have_the_bits_of_single_rows() {
        let mut session = StataSession::new(".");
        session
            .run_script(
                "set obs 1300\nset seed 3\ngen double x = rnormal()\ngen float z = 1/(_n-400)\n\
                 gen byte g = mod(_n, 5)\ngen int h = mod(_n, 40)\ngen long w = _n\n\
                 gen y = x + z + g/3 + rnormal()\ngen byte d = y > 0\ngen byte p = g == 4\n\
                 replace d = 1 if p\nreplace x = .b in 700\nreplace h = . in 1290\n\
                 replace g = 9 in 520\nreplace g = 1 in 1\ngen t = _n\ntsset t\n\
                 gen long big = mod(_n, 7) * 300000000\ngen int far = mod(_n * 7, 45) * 700\n\
                 gen byte c = mod(_n + (x > .5), 3)\ngen int count = mod(_n, 4) + g\n",
            )
            .unwrap();
        for (command, blocks) in [
            ("regress y x", true),
            ("regress y x z w c.x#c.z, noconstant", true),
            ("regress y i.g##c.x i.g#c.w x", true),
            ("regress y ib3.g c.x#c.x o.z", true),
            ("logit d x p", true),
            ("logit d x i.g", true),
            ("probit d x i.g", true),
            // Tables of levels: a small and a large one, one of combinations, one with slopes.
            ("regress y x i.h", true),
            ("regress y i.big i.far c.x#i.h", true),
            ("regress y i.far#i.h x", true),
            ("regress y i.g#i.big#c.x i.h, noconstant", true),
            ("logit d x i.h i.g", true),
            // Levels of one variable in the columns of several equations.
            ("mlogit c x i.g", true),
            ("mlogit c i.g i.h, noconstant", true),
            ("ologit c x i.h", true),
            ("heckman y x i.g, select(d = z i.h) twostep", true),
            ("nbreg count x i.g", true),
            ("tobit y x i.h, ll(0)", true),
            ("regress y L.x x", false),
        ] {
            session.run_script(command).unwrap();
            session
                .run_script("recast float g\nreplace g = -1 in 5\nreplace g = 1.5 in 6\n")
                .unwrap();
            let est = session.active_estimation().unwrap().clone();
            check(&session, &est, blocks);
            session.run_script("replace g = 2 in 5/6\n").unwrap();
        }
        let est = session.active_estimation().unwrap().clone();
        session.run_script("drop if t > 0\n").unwrap();
        let mut rows = XbRows::of_model(&est, session.dataset());
        assert!(rows.get(0).is_err());
        assert!(rows.nonzeros(0, &mut Vec::new()).is_err());
    }
}
