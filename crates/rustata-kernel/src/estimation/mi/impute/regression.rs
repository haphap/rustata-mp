//! The regressions of `mi impute`, straight from the observations that they use.
//!
//! A chain fits the same regression in every cycle, and between two of them only the imputed values
//! change. So its columns stay, and only these values are written to them.

use crate::dataset::types::PackedCol;
use crate::dataset::{ColumnData, PackedDouble, StataDataset, StataVariable};
use crate::estimation::ols_direct::{
    ParsedRegressPlan, RegressEstimates, RegressVce, regress_estimates, try_compile_regress_plan,
};
use crate::estimation::postest::read_numbers;
use crate::estimation::sample::SampleIndexMap;
use crate::session::{SessionError, StataSession};

/// Cells of the columns that a chain keeps for all of its regressions: 32 MB, or as many as the data
/// have.
const KEPT_CELLS: usize = 1 << 22;

/// A regression that needs no command.
pub(super) struct Regression {
    plan: ParsedRegressPlan,
    /// Its variables, each one once.
    names: Vec<String>,
}

impl Regression {
    /// The regression of `regress rest`. None if only the command knows what it means, or that it is
    /// wrong.
    pub(super) fn new(session: &StataSession, rest: &str, own: [&str; 2]) -> Option<Self> {
        // Names, factor variables and products of them, without parentheses.
        let is_plain = |c: char| c.is_alphanumeric() || c.is_whitespace() || "_.#*?~-=".contains(c);
        let for_all = session.by_group_context().is_none() && session.row_restriction().is_none();
        let is_ours = session.program("regress").is_none();
        if !for_all || !is_ours || !rest.chars().all(is_plain) {
            return None;
        }
        let plan = try_compile_regress_plan(session, rest).ok().flatten()?;
        let mut names: Vec<String> = Vec::new();
        for name in &plan.sample_spec.required_numeric_vars {
            if !names.contains(name) {
                names.push(name.clone());
            }
        }
        // The variables of `mi impute` itself change from one command to the next.
        let is_own = names.iter().any(|name| own.contains(&name.as_str()));
        let is_plain = matches!(plan.effective_vce, RegressVce::Ols) && plan.weight.is_none();
        (is_plain && !is_own && !plan.noconstant).then_some(Self { plan, names })
    }

    pub(super) fn estimates(
        &self,
        session: &mut StataSession,
        sample: &Sample,
    ) -> Result<RegressEstimates, SessionError> {
        let found = regress_estimates(session, &self.plan, &sample.data, &sample.all)?;
        session.set_last_rc(0);
        session.note_memory();
        Ok(found)
    }
}

/// The observations of a regression.
pub(super) struct Sample {
    /// Its variables there, all of them `double`.
    data: StataDataset,
    all: SampleIndexMap,
    /// Where the observations are in the whole data.
    rows: Vec<usize>,
    /// Whether they stay the same while the variables that change have values.
    stays: bool,
    /// For each variable that changes: its place, and the places of the changing values here and in
    /// the whole data.
    changing: Vec<(usize, Vec<(usize, usize)>)>,
}

impl Sample {
    /// Those of the `known` rows of `data` that have all variables. `changing` are the rows by
    /// variable whose values change.
    pub(super) fn new<'a>(
        data: &StataDataset,
        regression: &Regression,
        known: &[usize],
        changing: &[(&'a str, &'a [usize])],
    ) -> Result<Self, SessionError> {
        let mut columns = Vec::with_capacity(regression.names.len());
        let (mut is_whole, mut stays) = (true, true);
        for name in &regression.names {
            let mut values = vec![0.0; known.len()];
            if let Some(var) = data.variable(name) {
                read_numbers(var.data(), Some(known), 0, &mut values);
            }
            if values.iter().any(|x| x.is_nan()) {
                is_whole = false;
                stays &= !changing.iter().any(|(own, _)| own == name);
            }
            columns.push(values);
        }
        let mut rows = known.to_vec();
        if !is_whole {
            let has_all = |row: &usize| !columns.iter().any(|values| values[*row].is_nan());
            let places: Vec<usize> = (0..known.len()).filter(has_all).collect();
            rows = places.iter().map(|at| known[*at]).collect();
            for values in &mut columns {
                *values = places.iter().map(|at| values[*at]).collect();
            }
        }
        let n = rows.len();
        let mut own = StataDataset::with_obs(n);
        for (name, values) in regression.names.iter().zip(columns) {
            let cells = values.into_iter().map(PackedDouble::from_raw);
            let column = ColumnData::Double(PackedCol::from_vec_no_missing(cells.collect()));
            own.add_variable_unchecked_valid(StataVariable::new(name, column))?;
        }
        // The base levels of factor variables are there.
        own.set_characteristics(data.shared_characteristics());
        let places = |(name, missing): &(&str, &[usize])| {
            let index = own.variable_index(name)?;
            // Both lists rise.
            let mut missing = missing.iter().copied().peekable();
            let mut pairs = Vec::new();
            for (place, row) in rows.iter().copied().enumerate() {
                while missing.next_if(|own| *own < row).is_some() {}
                if missing.next_if_eq(&row).is_some() {
                    pairs.push((place, row));
                }
            }
            Some((index, pairs))
        };
        Ok(Self {
            changing: changing.iter().filter_map(places).collect(),
            data: own,
            all: SampleIndexMap::from_kept_rows(n, (0..n).collect()),
            rows,
            stays,
        })
    }

    /// The variables of the regression, for [`Self::rows`].
    pub(super) const fn data(&self) -> &StataDataset {
        &self.data
    }

    pub(super) fn rows(&self) -> &[usize] {
        &self.rows
    }

    /// Takes the values of now. False if one of them is missing, so that the observations are others.
    pub(super) fn renew(&mut self, data: &StataDataset) -> Result<bool, SessionError> {
        let mut is_whole = true;
        for (index, places) in &self.changing {
            let name = &self.data.variables()[*index].name;
            let Some(column) = data.variable(name).map(StataVariable::data) else {
                return Ok(false);
            };
            is_whole &= self.data.mutate_column_in_place(*index, |own| {
                let ColumnData::Double(own) = own else {
                    return Ok(false);
                };
                for (place, row) in places {
                    let value = column.get_num(*row).and_then(|value| value.finite());
                    let Some(value) = value else {
                        return Ok(false);
                    };
                    own.set(*place, PackedDouble::from_raw(value));
                }
                Ok(true)
            })?;
        }
        Ok(is_whole)
    }
}

/// The samples that a chain keeps, by target.
#[derive(Default)]
pub(super) struct Kept {
    samples: Vec<Option<Sample>>,
    cells: usize,
}

impl Kept {
    /// The sample that was kept for target `at`, with the values of now.
    pub(super) fn take(
        &mut self,
        at: usize,
        data: &StataDataset,
    ) -> Result<Option<Sample>, SessionError> {
        let Some(mut sample) = self.samples.get_mut(at).and_then(Option::take) else {
            return Ok(None);
        };
        self.cells -= sample.data.n_obs() * sample.data.n_vars();
        Ok(sample.renew(data)?.then_some(sample))
    }

    /// Keeps a sample of `data` if there is room, and if the next one has the same observations.
    pub(super) fn put(&mut self, at: usize, sample: Sample, data: &StataDataset) {
        let of = |data: &StataDataset| data.n_obs() * data.n_vars();
        let cells = of(&sample.data);
        if self.cells + cells > KEPT_CELLS.max(of(data)) || !sample.stays {
            return;
        }
        if self.samples.len() <= at {
            self.samples.resize_with(at + 1, || None);
        }
        self.cells += cells;
        self.samples[at] = Some(sample);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::{ReturnStore, StataScalar};

    /// The estimates have the bits of those of the command, also after the values have changed.
    #[test]
    fn estimates_are_those_of_the_command() {
        let mut session = StataSession::new(std::env::temp_dir());
        session.set_output_enabled(false);
        let script = "set seed 8
set obs 900
generate double x = rnormal()
generate float z = rnormal() + x
generate byte k = floor(5 * runiform())
generate double twice = 2 * x
generate double y = x - z + k + rnormal()
generate byte use = runiform() < .8
replace x = . in 5
replace k = . in 17
fvset base 3 k";
        session.run_script(script).unwrap();
        let known = |session: &StataSession| -> Vec<usize> {
            let mut values = vec![0.0; 900];
            let var = session.dataset().variable("use").unwrap();
            read_numbers(var.data(), None, 0, &mut values);
            (0..900).filter(|row| values[*row] == 1.0).collect()
        };
        let known = known(&session);
        let gone: Vec<usize> = (0..900).step_by(9).collect();
        for covariates in ["z", "x z", "i.k z", "x twice i.k#c.z", "c.x##c.x", ""] {
            let text = format!("y {covariates} if use == 1");
            let regression = Regression::new(&session, &text, ["", ""]).unwrap();
            let changing = [("z", &*gone)];
            let mut sample =
                Sample::new(session.dataset(), &regression, &known, &changing).unwrap();
            for round in 0..3 {
                if round > 0 {
                    let script = "replace z = rnormal() if mod(_n, 9) == 1";
                    session.run_script(script).unwrap();
                    assert!(sample.renew(session.dataset()).unwrap());
                }
                let found = regression.estimates(&mut session, &sample).unwrap();
                session.run_script(&format!("regress {text}")).unwrap();
                same(&found, session.e_returns());
            }
            // Without a value the observations are others.
            session.run_script("replace z = . in 1").unwrap();
            let is_used = regression.names.iter().any(|name| name == "z");
            let whole = sample.renew(session.dataset()).unwrap();
            assert_eq!(whole, !is_used || !known.contains(&0));
            session.run_script("replace z = 1 in 1").unwrap();
        }
        // These need the command.
        for text in [
            "y L.x",
            "y (x z)",
            "y nothere",
            "y x, robust",
            "y own",
            "y x [aw=z]",
        ] {
            session.run_script("capture generate own = 1").unwrap();
            assert!(
                Regression::new(&session, text, ["own", ""]).is_none(),
                "{text}"
            );
        }
    }

    fn same(found: &RegressEstimates, e: &ReturnStore) {
        for (name, own) in [("b", &found.b), ("V", &found.v)] {
            let stored = e.get_matrix(name).unwrap();
            assert_eq!(stored.col_stripes, found.stripes);
            let stored = stored
                .values
                .iter()
                .map(crate::estimation::estimates::matrix_cell_f64);
            assert!(
                stored.map(f64::to_bits).eq(own.iter().map(|x| x.to_bits())),
                "{name}"
            );
        }
        for (name, own) in &found.scalars {
            let numbers = [Some(own), e.get_scalar(name)].map(|value| match value {
                Some(StataScalar::Float(x)) => Some(x.to_bits()),
                _ => None,
            });
            assert_eq!(numbers[0], numbers[1], "{name}");
        }
    }
}
