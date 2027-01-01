//! The signature that `areg` takes of its sample, so that `predict` can tell later whether the data
//! are still the same: a hash of every row, and two sums over the rows that have no order.

use std::collections::HashMap;

use super::{AregSampleSignature, FeKeyAtom, str_cell_text};
use crate::dataset::{ColumnData, StataDataset, StataNum};
use crate::estimation::factor::{FittedComponent, FittedDesignSpec};
use crate::parallel::{CHUNK_SIZE, PARALLEL_EXPR_THRESHOLD, for_each_task};
use crate::runtime::expr::{BoundEvalCtx, BoundNumExpr, Expr, eval_expr, parse_expr};
use crate::session::{SessionError, StataSession};

/// Rows that take the numbers of a column together.
const ROWS: usize = 256;
/// Levels of a factor that are further apart do not share a table.
const TABLE: usize = 1 << 16;
/// The place in such a table of a level without a column.
const NONE: u32 = u32::MAX;

const START: u64 = 0xcbf2_9ce4_8422_2325;
const PRIME: u64 = 0x0100_0000_01b3;

fn mix(hash: u64, value: u64) -> u64 {
    (hash ^ value).wrapping_mul(PRIME)
}

/// Zero has no sign here.
fn bits(value: f64) -> u64 {
    if value == 0.0 { 0 } else { value.to_bits() }
}

fn mix_group(hash: u64, group: &FeKeyAtom) -> u64 {
    match group {
        FeKeyAtom::Int(i) => mix(mix(hash, 1), *i as u64),
        FeKeyAtom::FloatBits(b) => mix(mix(hash, 2), *b),
        FeKeyAtom::Str(text) => mix_text(hash, text),
    }
}

fn mix_text(hash: u64, text: &str) -> u64 {
    text.bytes()
        .fold(mix(hash, 3), |hash, byte| mix(hash, u64::from(byte)))
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Sums {
    sum: u64,
    xor: u64,
}

impl Sums {
    /// Adds the hash of a row that has taken all its values.
    fn add(&mut self, hash: u64) {
        // The end of SplitMix64: sums of its results are well distributed.
        let mut h = hash;
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
        self.join(Self { sum: h, xor: h });
    }

    fn join(&mut self, other: Self) {
        self.sum = self.sum.wrapping_add(other.sum);
        self.xor ^= other.xor;
    }
}

/// The variables behind a signature.
struct Sources<'a> {
    y: &'a ColumnData,
    groups: &'a ColumnData,
    weight: Option<(&'a BoundNumExpr, &'a BoundEvalCtx<'a>)>,
}

impl AregSampleSignature {
    /// The signature over `rows`, or `None` if a variable is gone or if a row has no number for it.
    pub fn compute(
        session: &StataSession,
        depvar: &str,
        design: &FittedDesignSpec,
        absorb_var: &str,
        weight_expr: Option<&str>,
        rows: &[usize],
    ) -> Result<Option<Self>, SessionError> {
        let ds = session.dataset();
        let (Some(y), Some(groups)) = (ds.variable(depvar), ds.variable(absorb_var)) else {
            return Ok(None);
        };
        if !y.storage_type().is_numeric() {
            return Ok(None);
        }
        let Ok(ast) = weight_expr.map(parse_expr).transpose() else {
            return Ok(None);
        };
        // As in the sample: the compiled weight expression, or `eval_expr` for what has none.
        let bound = ast.as_ref().and_then(|ast| {
            let bound = BoundNumExpr::compile(ast, session, None, false)?;
            Some((bound, BoundEvalCtx::from_session(session)))
        });
        let sources = Sources {
            y: y.data(),
            groups: groups.data(),
            weight: bound.as_ref().map(|(bound, ctx)| (bound, ctx)),
        };
        let plain = PlainDesign::new(design, ds).filter(|_| ast.is_none() || bound.is_some());
        let sums = match plain {
            Some(design) => design.sums(&sources, rows, session.processors()),
            None => sums_row_by_row(session, design, &sources, ast.as_ref(), rows),
        };
        Ok(sums.map(|Sums { sum, xor }| Self {
            n_esample: rows.len(),
            absorb_var: absorb_var.to_string(),
            weight_expr: weight_expr.map(str::to_string),
            hash_sum: sum,
            hash_xor: xor,
        }))
    }
}

/// For designs with lags and weights with functions that need the whole session.
fn sums_row_by_row(
    session: &StataSession,
    design: &FittedDesignSpec,
    sources: &Sources<'_>,
    weight: Option<&Expr>,
    rows: &[usize],
) -> Option<Sums> {
    let mut sums = Sums::default();
    let mut design_rows = design.rows(session.dataset());
    for &row in rows {
        let StataNum::Finite(y) = sources.y.get_num(row)? else {
            return None;
        };
        if !y.is_finite() {
            return None;
        }
        let x_vals = design_rows.get(row).ok()??;
        let group = FeKeyAtom::from_cell(sources.groups, row)?;
        let weight = match (sources.weight, weight) {
            (Some((bound, ctx)), _) => bound.eval_pure(ctx, row),
            (None, Some(ast)) => eval_expr(ast, session, Some(row)).ok()?.as_num().ok()?,
            (None, None) => StataNum::Finite(0.0),
        };
        let mut hash = mix(START, bits(y));
        for (column, &x) in design.columns.iter().zip(x_vals) {
            if !column.is_omitted {
                hash = mix(hash, bits(x));
            }
        }
        sums.add(mix(mix_group(hash, &group), bits(finite(weight)?)));
    }
    Some(sums)
}

fn finite(value: StataNum) -> Option<f64> {
    match value {
        StataNum::Finite(v) if v.is_finite() => Some(v),
        _ => None,
    }
}

/// A design without lags. The hash takes the columns of a factor in one step for each row: a zero
/// multiplies it by [`PRIME`], so the zeros before and behind the level of the row are powers.
struct PlainDesign<'a> {
    /// The variables, also those of omitted columns.
    variables: Vec<&'a ColumnData>,
    runs: Vec<Run>,
    /// The powers of [`PRIME`].
    powers: Vec<u64>,
}

/// Columns that follow each other and differ only in the level of one factor.
#[derive(Debug, PartialEq)]
struct Run {
    /// The variables that are multiplied, in this order.
    numbers: Vec<usize>,
    /// The levels that all columns have in common.
    levels: Vec<(usize, f64)>,
    varying: Option<Varying>,
    columns: usize,
}

/// The factor whose levels tell the columns of a run apart.
#[derive(Debug, PartialEq)]
struct Varying {
    variable: usize,
    /// The first level.
    low: f64,
    /// The column of each level from `low` on.
    places: Vec<u32>,
}

impl Run {
    /// Takes the column of the run `next` as well, if it only has a higher level.
    fn extend(&mut self, next: &Self) -> bool {
        let (Some(own), Some(other)) = (&mut self.varying, &next.varying) else {
            return false;
        };
        let distance = other.low - own.low;
        if own.variable != other.variable
            || self.numbers != next.numbers
            || self.levels != next.levels
            || distance < own.places.len() as f64
            || distance >= TABLE as f64
        {
            return false;
        }
        own.places.resize(distance as usize, NONE);
        own.places.push(self.columns as u32);
        self.columns += 1;
        true
    }
}

impl<'a> PlainDesign<'a> {
    fn new(design: &FittedDesignSpec, ds: &'a StataDataset) -> Option<Self> {
        let mut variables: Vec<&ColumnData> = Vec::new();
        let mut places: HashMap<&str, usize> = HashMap::new();
        let mut runs: Vec<Run> = Vec::new();
        for column in &design.columns {
            let mut run = Run {
                numbers: Vec::new(),
                levels: Vec::new(),
                varying: None,
                columns: 1,
            };
            for component in &column.components {
                let (var, level) = match component {
                    FittedComponent::Continuous { var, .. } => (var, None),
                    FittedComponent::FactorLevel { var, level, .. } => (var, Some(*level)),
                    FittedComponent::Constant => continue,
                };
                let variable = match places.get(var.as_str()) {
                    Some(&variable) => variable,
                    None => {
                        let data = ds.variables()[ds.variable_index(var)?].data();
                        if !data.is_numeric() {
                            return None;
                        }
                        variables.push(data);
                        places.insert(var, variables.len() - 1);
                        variables.len() - 1
                    }
                };
                match level {
                    None => run.numbers.push(variable),
                    Some(level @ 0..=0x1f_ffff_ffff_ffff) => {
                        run.levels.push((variable, level as f64));
                    }
                    Some(_) => return None,
                }
            }
            if column.is_omitted {
                if column.drops_predicted_obs {
                    return None;
                }
                continue;
            }
            run.varying = run.levels.pop().map(|(variable, low)| Varying {
                variable,
                low,
                places: vec![0],
            });
            if !runs.last_mut().is_some_and(|last| last.extend(&run)) {
                runs.push(run);
            }
        }
        let most = runs.iter().map(|run| run.columns).max().unwrap_or(0);
        let powers = (0..=most).scan(1u64, |next, _| {
            let power = *next;
            *next = next.wrapping_mul(PRIME);
            Some(power)
        });
        Some(Self {
            powers: powers.collect(),
            variables,
            runs,
        })
    }

    fn sums(&self, sources: &Sources<'_>, rows: &[usize], threads: usize) -> Option<Sums> {
        let threads = match rows.len() {
            0..PARALLEL_EXPR_THRESHOLD => 1,
            _ => threads,
        };
        let mut parts: Vec<_> = rows.chunks(CHUNK_SIZE).map(|rows| (rows, None)).collect();
        for_each_task(threads, parts.iter_mut().collect(), |(rows, sums)| {
            *sums = self.sums_of_part(sources, rows);
        });
        let mut all = Sums::default();
        for (_, sums) in parts {
            all.join(sums?);
        }
        Some(all)
    }

    fn sums_of_part(&self, sources: &Sources<'_>, rows: &[usize]) -> Option<Sums> {
        let mut sums = Sums::default();
        let mut values = vec![[0.0; ROWS]; self.variables.len()];
        for rows in rows.chunks(ROWS) {
            let mut block = [0.0; ROWS];
            let block = &mut block[..rows.len()];
            let mut hashes = [START; ROWS];
            let hashes = &mut hashes[..rows.len()];
            read(sources.y, rows, block)?;
            for (hash, y) in hashes.iter_mut().zip(&*block) {
                *hash = mix(*hash, bits(*y));
            }
            for (variable, values) in self.variables.iter().zip(&mut values) {
                read(variable, rows, &mut values[..rows.len()])?;
            }
            for run in &self.runs {
                self.mix_run(run, &values, hashes);
            }
            match sources.groups {
                ColumnData::Str(texts) => {
                    for (hash, &row) in hashes.iter_mut().zip(rows) {
                        *hash = mix_text(*hash, &str_cell_text(texts, row)?);
                    }
                }
                ColumnData::StrL(_) => {
                    for (hash, &row) in hashes.iter_mut().zip(rows) {
                        *hash = mix_group(*hash, &FeKeyAtom::from_cell(sources.groups, row)?);
                    }
                }
                numbers => {
                    read(numbers, rows, block)?;
                    for (hash, group) in hashes.iter_mut().zip(&*block) {
                        *hash = mix_group(*hash, &FeKeyAtom::from_number(*group)?);
                    }
                }
            }
            for (hash, &row) in hashes.iter().zip(rows) {
                let weight = match sources.weight {
                    Some((bound, ctx)) => bits(finite(bound.eval_pure(ctx, row))?),
                    None => 0,
                };
                sums.add(mix(*hash, weight));
            }
        }
        Some(sums)
    }

    /// Mixes the columns of a run into the hash of each row.
    fn mix_run(&self, run: &Run, values: &[[f64; ROWS]], hashes: &mut [u64]) {
        let mut products = [1.0; ROWS];
        for &variable in &run.numbers {
            for (product, value) in products.iter_mut().zip(&values[variable]) {
                *product *= value;
            }
        }
        for &(variable, level) in &run.levels {
            for (product, value) in products.iter_mut().zip(&values[variable]) {
                *product = if *value == level { *product } else { 0.0 };
            }
        }
        let Some(varying) = &run.varying else {
            for (hash, product) in hashes.iter_mut().zip(&products) {
                *hash = mix(*hash, bits(*product));
            }
            return;
        };
        let levels = &values[varying.variable];
        for ((hash, product), level) in hashes.iter_mut().zip(&products).zip(levels) {
            let distance = level - varying.low;
            let at = distance as usize;
            let place = match varying.places.get(at) {
                Some(&place) if at as f64 == distance => place,
                _ => NONE,
            };
            let (before, value) = match place {
                NONE => (0, 0),
                place => (place as usize, bits(*product)),
            };
            let ahead = hash.wrapping_mul(self.powers[before]);
            *hash = (ahead ^ value).wrapping_mul(self.powers[run.columns - before]);
        }
    }
}

/// The numbers of a column on some rows, `None` if one is missing.
fn read(column: &ColumnData, rows: &[usize], values: &mut [f64]) -> Option<()> {
    macro_rules! read_cells {
        ($cells:expr) => {
            for (value, &row) in values.iter_mut().zip(rows) {
                *value = $cells.get(row)?.finite_f64()?;
            }
        };
    }
    match column {
        ColumnData::Double(cells) => read_cells!(cells),
        ColumnData::Float(cells) => read_cells!(cells),
        ColumnData::Long(cells) => read_cells!(cells),
        ColumnData::Int(cells) => read_cells!(cells),
        ColumnData::Byte(cells) => read_cells!(cells),
        ColumnData::Str(_) | ColumnData::StrL(_) => return None,
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::execute_source;

    /// Runs `commands` and returns the signature of the last `areg` over the given rows, taken with
    /// one step for each run of columns, and with one for each column.
    fn both(commands: &str, rows: &[usize]) -> [Option<Sums>; 2] {
        let mut session = StataSession::new(std::env::temp_dir());
        execute_source(&mut session, "signature.do", commands, None).unwrap();
        let est = session.active_estimation().unwrap();
        let taken = est.areg_sample_signature.as_ref().unwrap();
        let ds = session.dataset();
        let ast = taken.weight_expr.as_deref().map(|w| parse_expr(w).unwrap());
        let bound = ast.as_ref().map(|ast| {
            let bound = BoundNumExpr::compile(ast, &session, None, false).unwrap();
            (bound, BoundEvalCtx::from_session(&session))
        });
        let sources = Sources {
            y: ds.variable(&est.depvar).unwrap().data(),
            groups: ds.variable(&taken.absorb_var).unwrap().data(),
            weight: bound.as_ref().map(|(bound, ctx)| (bound, ctx)),
        };
        let plain = PlainDesign::new(&est.design, ds).unwrap();
        [
            plain.sums(&sources, rows, 3),
            sums_row_by_row(&session, &est.design, &sources, ast.as_ref(), rows),
        ]
    }

    #[test]
    fn runs_of_columns_give_the_hash_of_every_column() {
        let data = "set obs 700\n\
            gen double x = mod(_n * 7919, 101) / 7 - 3\n\
            gen float z = cond(mod(_n, 5) == 0, -0, mod(_n * 31, 17))\n\
            gen byte k = mod(_n * 13, 9)\n\
            gen int far = cond(mod(_n, 3) == 0, 32000, mod(_n, 4))\n\
            gen long g = mod(_n, 40)\n\
            gen double part = mod(_n, 30) / 4\n\
            gen str4 s = \"g\" + string(mod(_n, 25))\n\
            gen strL t = s\n\
            gen double y = x + z + k + mod(_n * 17, 23)\n";
        let rows: Vec<usize> = (0..700).filter(|row| row % 11 != 3).collect();
        for model in [
            "areg y x z, absorb(g)",
            "areg y x i.k z, absorb(g)",
            "areg y i.k##c.x i.far, absorb(part)",
            "areg y i.k#i.far c.x#c.z ib3.k [aw=z + 1], absorb(s)",
            "areg y c.z#i.k#c.x x x 2.k, absorb(t)",
            "areg y, absorb(g)",
        ] {
            let [runs, columns] = both(&format!("{data}{model}"), &rows);
            assert!(runs.is_some(), "{model}");
            assert_eq!(runs, columns, "{model}");
        }
    }

    #[test]
    fn a_missing_value_has_no_signature() {
        let data = "set obs 50\ngen x = _n\ngen k = mod(_n, 3)\ngen g = mod(_n, 5)\ngen y = x * k\n\
            areg y x i.k, absorb(g)\n";
        let rows: Vec<usize> = (0..50).collect();
        assert!(both(data, &rows)[0].is_some());
        for variable in ["y", "x", "k", "g"] {
            let changed = format!("{data}replace {variable} = . in 40");
            assert_eq!(both(&changed, &rows), [None, None], "{variable}");
            assert!(both(&changed, &rows[..39])[0].is_some());
        }
        assert_eq!(both(data, &[3, 50]), [None, None]);
    }
}
