//! The numbers of `matrix score` for some of the observations, without a variable that holds them.
//!
//! Each observation adds the same terms in the same order as there, so every number is the same to
//! the last bit. Only the loops are the other way round: one term after the other for a block of
//! observations.

use super::{ScoreAtom, ScoreTable, ScoreTerm, parse_score_term};
use crate::dataset::types::PackedNum;
use crate::dataset::{ColumnData, StataDataset, StataNum};

/// Observations at once. Their values stay in the first cache.
const BLOCK: usize = 512;
/// So many terms in a row are found faster in a table.
const MANY_TERMS: usize = 8;
/// The largest level of a table without gaps.
const MAX_LEVEL: f64 = 65_535.0;

/// `column` in the observations `rows`, or in all of them, from the place `from` on: as many as `out`
/// has places. NaN for a missing value, and for text.
pub(crate) fn read_numbers(
    column: &ColumnData,
    rows: Option<&[usize]>,
    from: usize,
    out: &mut [f64],
) {
    fn read<P: PackedNum>(cells: &[P], rows: Option<&[usize]>, from: usize, out: &mut [f64]) {
        let number = |cell: P| cell.finite_f64().unwrap_or(f64::NAN);
        match rows {
            None => (out.iter_mut().zip(&cells[from..])).for_each(|(out, x)| *out = number(*x)),
            Some(rows) => {
                let places = out.iter_mut().zip(&rows[from..]);
                places.for_each(|(out, row)| *out = number(cells[*row]));
            }
        }
    }
    match column {
        ColumnData::Byte(cells) => read(cells, rows, from, out),
        ColumnData::Int(cells) => read(cells, rows, from, out),
        ColumnData::Long(cells) => read(cells, rows, from, out),
        ColumnData::Float(cells) => read(cells, rows, from, out),
        ColumnData::Double(cells) => read(cells, rows, from, out),
        ColumnData::Str(_) | ColumnData::StrL(_) => out.fill(f64::NAN),
    }
}

/// Terms that follow each other.
enum Run<'a> {
    Few(&'a [ScoreTerm]),
    /// The coefficients of the levels of one variable, by level.
    Levels(usize, Vec<f64>),
    Table(ScoreTable<'a>),
}

impl<'a> Run<'a> {
    fn all(terms: &'a [ScoreTerm]) -> Vec<Self> {
        let (mut runs, mut rest) = (Vec::new(), terms);
        while !rest.is_empty() {
            let vars = rest[0].level_vars();
            let same = |term: &&ScoreTerm| vars.is_some() && term.level_vars() == vars;
            let len = 1 + rest[1..].iter().take_while(same).count();
            let (run, after) = rest.split_at(len);
            runs.push(match vars.filter(|_| len >= MANY_TERMS) {
                None => Self::Few(run),
                Some(vars) => {
                    let levels = Self::levels(run).map(|levels| Self::Levels(vars[0], levels));
                    levels.unwrap_or_else(|| Self::Table(ScoreTable::new(vars, run)))
                }
            });
            rest = after;
        }
        runs
    }

    /// The coefficients by level, if every term is another level of one variable.
    fn levels(run: &[ScoreTerm]) -> Option<Vec<f64>> {
        let mut found: Vec<Option<f64>> = Vec::new();
        for term in run {
            let [(ScoreAtom::Level(_, level), _)] = term.atoms.as_deref()? else {
                return None;
            };
            let at = Some(*level).filter(|x| (0.0..=MAX_LEVEL).contains(x) && x.fract() == 0.0)?;
            found.resize(found.len().max(at as usize + 1), None);
            if found[at as usize].replace(term.coef).is_some() {
                return None;
            }
        }
        Some(found.into_iter().map(Option::unwrap_or_default).collect())
    }

    /// Adds the terms to `sums`. `values` has a block for each variable.
    fn add(&self, values: &[[f64; BLOCK]], sums: &mut [f64]) {
        match self {
            Self::Few(terms) => terms.iter().for_each(|term| add_term(term, values, sums)),
            Self::Levels(var, levels) => {
                for (sum, &x) in sums.iter_mut().zip(&values[*var]) {
                    // A value that is no level adds zero, a missing one makes the sum missing.
                    let level = levels
                        .get(x as usize)
                        .filter(|_| x.fract() == 0.0 && x >= 0.0);
                    *sum += if x.is_nan() {
                        x
                    } else {
                        level.copied().unwrap_or(0.0)
                    };
                }
            }
            Self::Table(table) => {
                let mut levels = Vec::new();
                for (row, sum) in sums.iter_mut().enumerate() {
                    let value = |var: usize| Some(values[var][row]).filter(|x| !x.is_nan());
                    if table.vars.iter().any(|var| value(*var).is_none()) {
                        *sum = f64::NAN;
                        continue;
                    }
                    levels.clear();
                    for var in &table.level_vars {
                        let x = values[*var][row];
                        levels.extend(Some(x as i64).filter(|level| *level as f64 == x));
                    }
                    for term in table.by_levels.get(levels.as_slice()).into_iter().flatten() {
                        *sum += term.at(|var| value(var?)).unwrap_or(f64::NAN);
                    }
                }
            }
        }
    }
}

/// Adds what [`ScoreTerm::at`] gives, with NaN for a missing value.
fn add_term(term: &ScoreTerm, values: &[[f64; BLOCK]], sums: &mut [f64]) {
    let of = |var: &Option<usize>| &values[var.expect("a variable for each atom")];
    let is_level = |x: f64, level: f64| match x.is_nan() {
        true => x,
        false => f64::from(u8::from(x == level)),
    };
    let coef = term.coef;
    match term.atoms.as_deref() {
        None => sums.iter_mut().for_each(|sum| *sum += coef),
        Some([(ScoreAtom::Continuous(_), var)]) => {
            (sums.iter_mut().zip(of(var))).for_each(|(sum, x)| *sum += coef * x);
        }
        Some(atoms) => {
            let mut products = [1.0; BLOCK];
            for (atom, var) in atoms {
                let both = products.iter_mut().zip(of(var));
                match atom {
                    ScoreAtom::Continuous(_) => both.for_each(|(product, x)| *product *= x),
                    ScoreAtom::Level(_, level) => {
                        both.for_each(|(product, x)| *product *= is_level(*x, *level));
                    }
                }
            }
            (sums.iter_mut().zip(products)).for_each(|(sum, product)| *sum += coef * product);
        }
    }
}

/// `x b` for one equation of the coefficients `b` with these names, in the observations `rows` or in
/// all of them: what `matrix score double` stores there, NaN for a missing value. None if only the
/// command knows what to do, as with a variable that does not exist.
pub(crate) fn score_rows(
    data: &StataDataset,
    names: &[(String, String)],
    b: &[f64],
    equation: &str,
    rows: Option<&[usize]>,
) -> Option<Vec<f64>> {
    // The variables in the order in which the terms name them.
    let (mut columns, mut terms) = (Vec::new(), Vec::new());
    for ((own, name), &coef) in names.iter().zip(b) {
        if own != equation {
            continue;
        } else if !coef.is_finite() {
            return None;
        }
        let atoms = parse_score_term(name).ok()?.map(|atoms| {
            let place = |atom: ScoreAtom| {
                let (ScoreAtom::Continuous(name) | ScoreAtom::Level(name, _)) = &atom;
                let index = data.variable_index(name)?;
                let column = data.variables()[index].data();
                column.storage_type().is_numeric().then_some(())?;
                let place = columns.iter().position(|(old, _)| *old == index);
                let place = place.unwrap_or_else(|| {
                    columns.push((index, column));
                    columns.len() - 1
                });
                Some((atom, Some(place)))
            };
            atoms.into_iter().map(place).collect::<Option<Vec<_>>>()
        });
        let atoms = match atoms {
            None => None,
            Some(atoms) => Some(atoms?),
        };
        terms.push(ScoreTerm { coef, atoms });
    }
    let runs = Run::all(&terms);
    let mut values = vec![[0.0; BLOCK]; columns.len()];
    let mut scores = vec![0.0; rows.map_or(data.n_obs(), <[usize]>::len)];
    for (block, scores) in scores.chunks_mut(BLOCK).enumerate() {
        for ((_, column), values) in columns.iter().zip(&mut values) {
            read_numbers(column, rows, block * BLOCK, &mut values[..scores.len()]);
        }
        runs.iter().for_each(|run| run.add(&values, scores));
        for score in scores {
            *score = match StataNum::from_f64(*score) {
                StataNum::Finite(x) => x,
                StataNum::Missing(_) => f64::NAN,
            };
        }
    }
    Some(scores)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::StataSession;

    /// Every number has the bits that `matrix score` stores.
    #[test]
    fn rows_have_the_scores_of_the_command() {
        let mut session = StataSession::new(std::env::temp_dir());
        session.set_output_enabled(false);
        let script = "set seed 5
set obs 1300
generate double x = rnormal() * 1e8
generate float z = rnormal()
generate int k = floor(12 * runiform())
generate byte h = floor(3 * runiform())
generate double part = k + (runiform() < .3) / 2
generate long huge = 100000 * h
generate double top = 1e307 * k
generate double y = z + k + rnormal()
replace x = . in 7
replace k = . in 600/610
replace h = .a in 1290
replace z = .z in 1300";
        session.run_script(script).unwrap();
        let designs = [
            "x z",
            "i.k",
            "x i.k z",
            "i.k#c.z i.h",
            "i.k##i.h c.x#c.z",
            "ibn.k#ibn.h, noconstant",
            "i.huge x i.h#c.z#c.x",
            "z x z",
            "part",
        ];
        for design in designs {
            session.run_script(&format!("regress y {design}")).unwrap();
            let b = session.e_returns().get_matrix("b").cloned().unwrap();
            check(&mut session, b);
        }
        // Names that no regression gives: levels that are too large or listed twice, values between the
        // levels, sums without end, an omitted constant, and a second equation.
        let odd = [
            "a:1.k a:2.k a:3.k a:4.k a:5.k a:6.k a:7.k a:7.k b:x",
            "100000.huge 1.huge 2.huge 3.huge 4.huge 5.huge 6.huge 7.huge 8.huge",
            "0.part 1.part 2.part 3.part 4.part 5.part 6.part 7.part 8.part",
            "top x o._cons o.z 3o.k 1b.k",
            "c.top#c.top#1.h x",
        ];
        for names in odd {
            let count = names.split(' ').count();
            let script = format!("matrix b = J(1, {count}, 1.37)\nmatrix colnames b = {names}");
            session.run_script(&script).unwrap();
            let b = session.matrix("b").cloned().unwrap();
            check(&mut session, b);
        }
        let data = session.dataset();
        let name = |name: &str| [(String::new(), name.to_string())];
        let refused = [("nothere", 1.0), ("L.x", 1.0), ("x", f64::NAN)];
        for (own, b) in refused {
            assert!(
                score_rows(data, &name(own), &[b], "", None).is_none(),
                "{own}"
            );
        }
    }

    fn check(session: &mut StataSession, b: crate::session::StataMatrix) {
        let mut equations: Vec<String> = b.col_stripes.iter().map(|name| name.0.clone()).collect();
        equations.dedup();
        let numbers: Vec<f64> = b.values.iter().map(super::super::cell_value).collect();
        let names = b.col_stripes.clone();
        session.set_matrix("own", b);
        for (at, equation) in equations.iter().enumerate() {
            let script = format!("matrix score double s = own, equation(#{})", at + 1);
            session.run_script(&script).unwrap();
            let data = session.dataset();
            let mut stored = vec![0.0; data.n_obs()];
            read_numbers(data.variable("s").unwrap().data(), None, 0, &mut stored);
            let bits = |x: &f64| if x.is_nan() { 1 } else { x.to_bits() };
            let rows: Vec<usize> = (0..data.n_obs()).filter(|row| row % 3 != 1).collect();
            let all = score_rows(data, &names, &numbers, equation, None).unwrap();
            let some = score_rows(data, &names, &numbers, equation, Some(&rows)).unwrap();
            for (row, stored) in stored.iter().enumerate() {
                assert_eq!(bits(&all[row]), bits(stored), "{names:?} {row}");
            }
            for (row, some) in rows.iter().zip(some) {
                assert_eq!(bits(&some), bits(&stored[*row]), "{names:?} {row}");
            }
            session.run_script("drop s").unwrap();
        }
    }
}
