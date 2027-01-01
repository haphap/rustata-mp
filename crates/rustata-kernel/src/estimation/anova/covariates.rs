//! `anova` with covariates in many rows: a cell of the factors needs only a few rows in the fit.

use std::collections::BTreeMap;

use rustata_mata::cell_rows::{CellRows, rows_of_cells};

use super::{AnovaTerm, wide};

/// A design with covariates in a few rows for each cell of the factors.
pub(super) struct FewRows {
    /// The covariates: the product of the continuous variables of each term that has any.
    names: Vec<Vec<String>>,
    /// Their values in all rows of the data.
    values: Vec<Vec<f64>>,
    pub(super) cells: CellRows,
    /// For each of the few rows, a row of the data with the same levels.
    pub(super) first_rows: Vec<usize>,
    pub(super) cell_of_row: Vec<usize>,
}

/// A column with a coefficient.
pub(super) struct UsedColumn<'a> {
    pub(super) b: f64,
    /// Nothing for the constant.
    pub(super) term: Option<&'a AnovaTerm>,
    pub(super) levels: &'a [Option<i64>],
}

impl FewRows {
    /// The rows for a design with `width` columns. Nothing if a fit of all rows is better: without a
    /// factor or a covariate, if this would not save half of the work, or if a number is of such a size that
    /// a sum of squares is none: some of these designs are refused.
    pub(super) fn of(
        terms: &[AnovaTerm],
        col_data: &BTreeMap<String, Vec<f64>>,
        width: usize,
        weights: &[f64],
        y: &[f64],
        center: f64,
    ) -> Option<Self> {
        let mut names: Vec<Vec<String>> = Vec::new();
        for term in terms {
            let of_term = names_in(term);
            if !of_term.is_empty() && !names.contains(&of_term) {
                names.push(of_term);
            }
        }
        let atoms = terms.iter().flat_map(|term| &term.atoms);
        let is_factor = |name: &str| atoms.clone().any(|a| !a.is_continuous && a.var == name);
        let (mut factors, mut others): (Vec<&[f64]>, Vec<&[f64]>) = (Vec::new(), Vec::new());
        for (name, values) in col_data {
            let to = if is_factor(name) {
                &mut factors
            } else {
                &mut others
            };
            to.push(values);
        }
        if names.is_empty() || factors.is_empty() {
            return None;
        }
        let (n, k) = (y.len(), names.len());
        let (first_of_cell, cell_of_row) = wide::cells(&factors, n);
        // The covariates are made orthogonal in all rows, and the work grows with the square of the
        // columns: it counts as this many rows of the whole design.
        let share = k as f64 / width as f64;
        let of_covariates = n as f64 * share * share;
        let many = 2.0 * (first_of_cell.len() as f64 * (1 + k) as f64 + of_covariates);
        if many > n as f64 || !wide::has_many_cells(cell_of_row.clone(), &others, many as usize) {
            return None;
        }

        let product = |names: &Vec<String>| {
            let mut product = vec![1.0; n];
            for name in names {
                for (v, x) in product.iter_mut().zip(&col_data[name]) {
                    *v *= x;
                }
            }
            product
        };
        let values: Vec<Vec<f64>> = names.iter().map(product).collect();
        let y: Vec<f64> = y.iter().map(|yi| yi - center).collect();
        let has_length = |column: &Vec<f64>| {
            let squares = column.iter().zip(weights).map(|(v, w)| w * v * v);
            squares.sum::<f64>().is_normal() || column.iter().all(|v| *v == 0.0)
        };
        if !values.iter().chain([&y]).all(has_length) {
            return None;
        }
        let cells = rows_of_cells(&cell_of_row, first_of_cell.len(), weights, &values, &y)?;
        let first_rows = cells.cells.iter().map(|&cell| first_of_cell[cell]);
        Some(Self {
            names,
            values,
            first_rows: first_rows.collect(),
            cells,
            cell_of_row,
        })
    }

    /// The place of the covariate of a term, if it has one.
    pub(super) fn place(&self, term: &AnovaTerm) -> Option<usize> {
        let names = names_in(term);
        self.names.iter().position(|known| *known == names)
    }

    /// `X b` in every row of the data. `levels` has the factors in the few rows. In a cell only a few
    /// columns are not zero.
    pub(super) fn fitted(
        &self,
        used: &[UsedColumn],
        levels: &BTreeMap<String, Vec<f64>>,
    ) -> Vec<f64> {
        struct Column<'a> {
            b: f64,
            covariate: Option<&'a [f64]>,
            factors: Vec<(&'a [f64], f64)>,
        }
        let read = |column: &UsedColumn| {
            let atoms = column.term.map_or(&[][..], |term| &term.atoms);
            let factors = atoms.iter().zip(column.levels);
            let factors = factors.filter_map(|(a, l)| Some((&levels[&a.var][..], (*l)? as f64)));
            let at = column.term.and_then(|term| self.place(term));
            Column {
                b: column.b,
                covariate: at.map(|at| &self.values[at][..]),
                factors: factors.collect(),
            }
        };
        let used: Vec<Column> = used.iter().map(read).collect();
        let in_cell = |row: usize| -> Vec<&Column> {
            let is_here = |column: &&Column| {
                let mut factors = column.factors.iter();
                factors.all(|(levels, level)| levels[row] == *level)
            };
            used.iter().filter(is_here).collect()
        };
        // One row of each cell has a constant.
        let constant = self.cells.constant.iter().enumerate();
        let first_of_cell = constant.filter(|(_, v)| **v != 0.0).map(|(row, _)| row);
        let in_cells: Vec<_> = first_of_cell.map(in_cell).collect();
        // Nothing, unless a coefficient is no number.
        let of_zeros = used.iter().fold(0.0, |sum, c| sum + c.b * 0.0);
        let rows = self.cell_of_row.iter().enumerate();
        let fitted = rows.map(|(row, &cell)| {
            let columns = in_cells[cell].iter();
            columns.fold(of_zeros, |sum, c| {
                sum + c.b * c.covariate.map_or(1.0, |x| x[row])
            })
        });
        fitted.collect()
    }
}

fn names_in(term: &AnovaTerm) -> Vec<String> {
    let atoms = term.atoms.iter().filter(|a| a.is_continuous);
    atoms.map(|a| a.var.clone()).collect()
}

#[cfg(test)]
mod tests {
    use super::super::{AnovaAtom, AnovaBaseSpec};
    use super::*;

    /// A term as `g`, `c.x` or `g#c.x`.
    fn term(name: &str) -> AnovaTerm {
        let atoms: Vec<_> = name.split('#').collect();
        AnovaTerm {
            seps: vec!['#'; atoms.len() - 1],
            atoms: atoms
                .iter()
                .map(|atom| AnovaAtom {
                    var: atom.trim_start_matches("c.").to_string(),
                    is_continuous: atom.starts_with("c."),
                    base_spec: AnovaBaseSpec::Default,
                })
                .collect(),
            name: name.to_string(),
            error_term: None,
            is_terminal_error: false,
        }
    }

    #[test]
    fn a_few_rows_are_used_where_they_save_work() {
        const ROWS: usize = 4000;
        let column = |value: &dyn Fn(f64) -> f64| (0..ROWS).map(|row| value(row as f64)).collect();
        let mut data: BTreeMap<String, Vec<f64>> = BTreeMap::from([
            ("g".to_string(), column(&|row| row % 10.0)),
            ("row".to_string(), column(&|row| row)),
            (
                "year".to_string(),
                column(&|row| (row / 10.0).floor() % 3.0),
            ),
            ("x".to_string(), column(&|row| (row * 0.7).sin())),
            (
                "large".to_string(),
                column(&|row| 1e100 * (row * 0.3).cos()),
            ),
            ("huge".to_string(), column(&|row| 1e155 * (row * 0.3).cos())),
            (
                "tiny".to_string(),
                column(&|row| 1e-165 * (row * 0.3).cos()),
            ),
        ]);
        let many: Vec<String> = (0..60).map(|k| format!("c.v{k}")).collect();
        for (k, name) in many.iter().enumerate() {
            let values = column(&|row| (row * (k as f64 + 1.1)).sin());
            data.insert(name[2..].to_string(), values);
        }
        let is_used = |names: &[&str], width: usize| {
            let terms: Vec<_> = names.iter().map(|name| term(name)).collect();
            let in_terms = |name: &str| terms.iter().any(|t| t.atoms.iter().any(|a| a.var == name));
            let data = data.iter().filter(|(name, _)| in_terms(name));
            let data = data
                .map(|(name, values)| (name.clone(), values.clone()))
                .collect();
            let ones = vec![1.0; ROWS];
            FewRows::of(&terms, &data, width, &ones, &ones, 0.0).is_some()
        };
        assert!(is_used(&["g", "c.x", "g#c.x"], 22));
        assert!(is_used(&["g", "c.x", "c.large"], 13));
        // No covariate, no factor, a cell for each row, and as many covariates as columns.
        assert!(!is_used(&["g"], 11));
        assert!(!is_used(&["c.x"], 2));
        assert!(!is_used(&["row", "c.x"], 4002));
        let with_factor: Vec<&str> = many.iter().map(String::as_str).chain(["g"]).collect();
        assert!(!is_used(&with_factor, 71));
        // Without repeated rows these data have 30 rows already.
        assert!(!is_used(&["g", "c.year"], 12));
        // Squares, and a product, that are no numbers.
        assert!(!is_used(&["g", "c.huge"], 12));
        assert!(!is_used(&["g", "c.tiny"], 12));
        assert!(!is_used(&["g", "c.huge#c.huge"], 12));
    }
}
