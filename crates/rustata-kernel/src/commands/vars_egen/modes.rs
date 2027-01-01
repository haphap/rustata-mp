//! `egen …, mode()`: the most frequent value of each group.

use std::hash::Hash;

use super::*;
use crate::byte_text::bytes_to_text;

/// Which of several most frequent values `mode()` takes.
#[derive(Clone, Copy)]
enum Pick {
    /// None of them: the result is missing.
    OnlyOne,
    Smallest,
    Largest,
    /// `nummode()`, from 1 on, in ascending order.
    Number(usize),
}

impl Pick {
    fn new(call: &EgenCall) -> Result<Self, SessionError> {
        let minmode = call.flag("minmode", 3);
        let maxmode = call.flag("maxmode", 3);
        let nummode = match call.arg("nummode", 1).map(str::trim) {
            Some("") | None => None,
            Some(raw) => {
                let refused =
                    |rc| Err(SessionError::runtime(rc, format!("nummode({raw}) invalid")));
                match raw.parse::<f64>() {
                    Err(_) => return refused(121),
                    Ok(n) if n.fract() != 0.0 => return refused(126),
                    Ok(n) if n < 1.0 => return refused(125),
                    Ok(n) => Some(n as usize),
                }
            }
        };
        match (minmode, maxmode, nummode) {
            (false, false, None) => Ok(Self::OnlyOne),
            (true, false, None) => Ok(Self::Smallest),
            (false, true, None) => Ok(Self::Largest),
            (false, false, Some(n)) => Ok(Self::Number(n)),
            _ => Err(SessionError::syntax(
                "minmode, maxmode, and nummode() may not be combined",
            )),
        }
    }
}

/// How often each key of a group occurs, and the first row that has it.
struct Counts<K> {
    found: Vec<Found<K>>,
    /// The places of the keys in `found`, from [`FEW_KEYS`] keys on.
    places: HashMap<K, usize, FxBuildHasher>,
}

struct Found<K> {
    key: K,
    times: usize,
    first: usize,
}

/// So many keys are compared one after the other. Most groups have no more.
const FEW_KEYS: usize = 16;
/// Clearing a table with room for so many keys takes no longer than to count a few of them.
const SMALL_TABLE: usize = 1024;

impl<K: Copy + Eq + Hash> Counts<K> {
    fn new() -> Self {
        Self {
            found: Vec::new(),
            places: HashMap::default(),
        }
    }

    fn clear(&mut self) {
        self.found.clear();
        // Clearing the table of a large group again for each small one would take long.
        if self.places.capacity() <= SMALL_TABLE {
            self.places.clear();
        } else {
            self.places = HashMap::default();
        }
    }

    fn add(&mut self, key: K, row: usize) {
        let place = if self.places.is_empty() {
            self.found.iter().position(|found| found.key == key)
        } else {
            self.places.get(&key).copied()
        };
        if let Some(place) = place {
            self.found[place].times += 1;
            return;
        }
        self.found.push(Found {
            key,
            times: 1,
            first: row,
        });
        if !self.places.is_empty() {
            self.places.insert(key, self.found.len() - 1);
        } else if self.found.len() > FEW_KEYS {
            let places = self.found.iter().enumerate();
            self.places
                .extend(places.map(|(place, found)| (found.key, place)));
        }
    }
}

/// For each group a row that has the value to take, if there is one, and how many values of the
/// group are the most frequent. `key` is `None` for a row that does not count.
fn modes<K: Copy + Eq + Hash + Send>(
    groups: &RowGroups,
    pick: Pick,
    threads: usize,
    key: impl Fn(usize) -> Option<K> + Sync,
    compare: impl Fn(K, K) -> Ordering + Sync,
) -> Vec<(Option<usize>, usize)> {
    let mode = |counts: &mut Counts<K>, group: &[usize]| {
        counts.clear();
        for &row in group {
            if let Some(key) = key(row) {
                counts.add(key, row);
            }
        }
        let most = counts.found.iter().map(|found| found.times).max();
        counts.found.retain(|found| Some(found.times) == most);
        let found = &mut counts.found;
        if found.len() > 1 && !matches!(pick, Pick::OnlyOne) {
            found.sort_unstable_by(|a, b| compare(a.key, b.key));
        }
        let taken = match pick {
            Pick::OnlyOne if found.len() > 1 => None,
            Pick::OnlyOne | Pick::Smallest => found.first(),
            Pick::Largest => found.last(),
            Pick::Number(number) => found.get(number - 1),
        };
        (taken.map(|found| found.first), found.len())
    };
    #[cfg(not(target_arch = "wasm32"))]
    if threads > 1
        && groups.len() > 1
        && crate::parallel::is_worth_threads(
            groups.total_rows(),
            crate::parallel::PARALLEL_EGEN_THRESHOLD,
        )
    {
        use rayon::prelude::*;
        let all = crate::parallel::try_run_in_pool(threads, || {
            groups.par_iter().map_init(Counts::new, mode).collect()
        });
        if let Some(all) = all {
            return all;
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = threads;
    let mut counts = Counts::new();
    groups
        .iter()
        .map(|group| mode(&mut counts, group))
        .collect()
}

/// Two different numbers have different keys, which are in the order of Stata: missing values are
/// above all numbers.
fn number_key(value: StataNum) -> (u8, u64) {
    match value {
        StataNum::Finite(x) => {
            let bits = (x + 0.0).to_bits();
            let sign = 1u64 << 63;
            (0, if bits & sign != 0 { !bits } else { bits ^ sign })
        }
        StataNum::Missing(code) => (1, code.index() as u64),
    }
}

/// The argument of `mode()` as texts.
enum Texts<'a> {
    Column(&'a ColumnData),
    /// The values of an expression in the rows of the sample, `""` for a number.
    Computed(Vec<Vec<u8>>),
}

impl Texts<'_> {
    fn compute(session: &StataSession, call: &EgenCall) -> Result<Self, SessionError> {
        let expr = parse_expr(call.args.trim())?;
        let text = |row| match eval_expr(&expr, session, Some(row)) {
            Ok(StataValue::Str(text)) => text_to_bytes(&text).into_owned(),
            Ok(StataValue::StrBytes(bytes)) => bytes.to_vec(),
            Ok(StataValue::StrL(text)) => text.as_bytes().to_vec(),
            _ => Vec::new(),
        };
        let rows = call.mask.iter().enumerate();
        let texts = rows.map(|(row, &on)| if on { text(row) } else { Vec::new() });
        Ok(Self::Computed(texts.collect()))
    }

    fn at(&self, row: usize) -> &[u8] {
        match self {
            Self::Column(column) => column.str_bytes_at(row).unwrap_or_default(),
            Self::Computed(texts) => &texts[row],
        }
    }
}

pub(super) fn egen_mode(session: &mut StataSession, call: &EgenCall) -> Result<(), SessionError> {
    let pick = Pick::new(call)?;
    let include_missing = call.flag("missing", 4);
    let mask = call.mask.as_slice();
    let (n_obs, threads) = (mask.len(), session.processors());
    let data = session.dataset();
    let groups = if call.by_vars.is_empty() {
        RowGroups::from_single((0..n_obs).collect())
    } else {
        data.group_all_rows_sorted_with_threads(&indices_of(data, &call.by_vars)?, threads)
    };
    let check = |modes: &[(Option<usize>, usize)]| match pick {
        Pick::Number(number) => {
            let most = modes.iter().map(|(_, count)| *count).max().unwrap_or(0);
            if number > most {
                return Err(SessionError::runtime(
                    198,
                    format!("nummode({number}) exceeds maximum number of modes ({most})"),
                ));
            }
            Ok(())
        }
        _ => Ok(()),
    };
    // Calls `fill` with the rows of the sample whose group has a mode, and the row to take it from.
    let each_row = |modes: &[(Option<usize>, usize)], fill: &mut dyn FnMut(usize, usize)| {
        for (group, (from, _)) in groups.iter().zip(modes) {
            if let Some(from) = *from {
                for &row in group.iter().filter(|&&row| mask[row]) {
                    fill(row, from);
                }
            }
        }
    };

    let source = data.variable(call.args.trim());
    let text_column = source.filter(|var| var.storage_type().is_string());
    if text_column.is_some() || call.storage.is_some_and(StataStorageType::is_string) {
        let texts = match text_column {
            Some(var) => Texts::Column(var.data()),
            None => Texts::compute(session, call)?,
        };
        let key = |row: usize| {
            let text = texts.at(row);
            (mask[row] && (include_missing || !text.is_empty())).then_some(text)
        };
        let compare = |a: &[u8], b: &[u8]| bytes_to_text(a).cmp(&bytes_to_text(b));
        let modes = modes(&groups, pick, threads, key, compare);
        check(&modes)?;
        let mut out: Vec<&[u8]> = vec![b""; n_obs];
        each_row(&modes, &mut |row, from| out[row] = texts.at(from));
        let column = ColumnData::of_texts(&out, 1);
        let width = match &column {
            ColumnData::Str(column) => usize::from(column.width()),
            _ => 9,
        };
        let mut var = StataVariable::new(&call.newvar, column);
        var.display_format = string_format_for_width(width);
        session.dataset_mut().add_variable(var)?;
        return Ok(());
    }

    // The result has the type of the variable, whatever type is requested.
    let storage = source
        .map(StataVariable::storage_type)
        .or(call.storage)
        .unwrap_or_else(|| session.default_numeric_type());
    let values = call.values(session)?;
    let key = |row: usize| {
        let value = values[row];
        (mask[row] && (include_missing || !value.is_missing())).then(|| number_key(value))
    };
    let modes = modes(&groups, pick, threads, key, |a, b| a.cmp(&b));
    check(&modes)?;
    let mut out = vec![MISSING; n_obs];
    each_row(&modes, &mut |row, from| out[row] = values[from]);
    add_numeric_var(session, &call.newvar, storage, &out, None)?;
    report_missing_generated(session, &out);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The most frequent values of a group in ascending order, counted in the plainest way.
    fn most_frequent<K: Ord + Clone>(values: &[K]) -> Vec<K> {
        let mut counts = BTreeMap::new();
        for value in values {
            *counts.entry(value.clone()).or_insert(0) += 1;
        }
        let most = counts.values().copied().max().unwrap_or(0);
        let found = counts.into_iter().filter(|(_, count)| *count == most);
        found.map(|(value, _)| value).collect()
    }

    #[test]
    fn the_modes_of_small_and_large_groups_are_right() {
        const ROWS: usize = 50_000;
        // Groups of 1 to about 9,000 rows with 1 to 100 different values.
        let group = |row: usize| (row * row / 7 % 1000).min(row % 250);
        let value = |row: usize| (row * 7919 % 10_007) % (1 + group(row) % 100);
        let cells: Vec<StataNum> = (0..ROWS)
            .map(|row| StataNum::Finite(group(row) as f64))
            .collect();
        let column = numeric_column(StataStorageType::Int, &cells).unwrap();
        let mut data = StataDataset::with_obs(ROWS);
        data.add_variable(StataVariable::new("g", column)).unwrap();
        let counted = |row: usize| row % 11 != 3;
        let mut members: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for row in (0..ROWS).filter(|&row| counted(row)) {
            members.entry(group(row)).or_default().push(value(row));
        }
        let key = |row: usize| counted(row).then(|| value(row));
        for threads in [1, 4] {
            let groups = data.group_all_rows_sorted_with_threads(&[0], threads);
            for pick in [
                Pick::OnlyOne,
                Pick::Smallest,
                Pick::Largest,
                Pick::Number(2),
            ] {
                let found = modes(&groups, pick, threads, key, |a, b| a.cmp(&b));
                for (rows, (row, count)) in groups.iter().zip(found) {
                    let values = members.get(&group(rows[0])).map_or(&[][..], Vec::as_slice);
                    let all = most_frequent(values);
                    let wanted = match pick {
                        Pick::OnlyOne => all.first().filter(|_| all.len() == 1),
                        Pick::Smallest => all.first(),
                        Pick::Largest => all.last(),
                        Pick::Number(number) => all.get(number - 1),
                    };
                    assert_eq!(count, all.len());
                    assert_eq!(row.map(value), wanted.copied());
                    assert!(row.is_none_or(|row| rows.contains(&row)));
                }
            }
        }
    }

    #[test]
    fn a_text_can_be_the_mode() {
        let mut s = StataSession::new(".");
        s.run_script(
            "set obs 9\ngen byte g = 1 + (_n > 4) + (_n > 7)\n\
             gen str4 s = word(\"b a b a c c zz . .\", _n)\nreplace s = \"\" if s == \".\"\n\
             egen one = mode(s), by(g)\negen low = mode(s), by(g) minmode\n\
             egen high = mode(s) if _n > 1, by(g) maxmode\negen none = mode(s), by(g) missing\n",
        )
        .unwrap();
        let texts = |name: &str| -> Vec<String> {
            let column = s.dataset().variable(name).expect(name).data();
            let text = |row| String::from_utf8(column.str_bytes_at(row).unwrap().to_vec());
            (0..9).map(|row| text(row).unwrap()).collect()
        };
        assert_eq!(texts("one"), ["", "", "", "", "c", "c", "c", "", ""]);
        assert_eq!(texts("low"), ["a", "a", "a", "a", "c", "c", "c", "", ""]);
        // `_n` counts within the group, so the first row of each group takes no part.
        assert_eq!(texts("high"), ["", "a", "a", "a", "", "zz", "zz", "", ""]);
        assert_eq!(texts("none"), ["", "", "", "", "c", "c", "c", "", ""]);
        let error = s.run_script("egen two = mode(s), by(g) nummode(3)\n");
        assert!(error.is_err());
        assert_eq!(s.dataset().variable("low").unwrap().display_format, "%9s");
    }
}
