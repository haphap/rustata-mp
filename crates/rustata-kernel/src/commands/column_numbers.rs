//! What `summarize` and `tabstat` share: the numbers of a variable in some rows, and the same work
//! for several variables at once.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use crate::commands::{RowSelection, for_each_row_of_mask};
use crate::dataset::ColumnData;

/// Rows to walk over, with weights or without (`()`).
///
/// A trait and not a closure that takes a closure: that one would have to be a `&mut dyn FnMut`,
/// and a call through a pointer for each row takes longer than the sums.
pub(super) trait Rows: Sync {
    type Weight: Copy;

    fn each(&self, f: impl FnMut(usize, Self::Weight));
}

/// The rows that are on.
pub(super) struct MaskRows<'a>(pub(super) &'a [bool]);

impl Rows for MaskRows<'_> {
    type Weight = ();

    #[inline(always)]
    fn each(&self, mut f: impl FnMut(usize, ())) {
        for_each_row_of_mask(self.0, |row| f(row, ()));
    }
}

impl Rows for RowSelection {
    type Weight = ();

    #[inline(always)]
    fn each(&self, mut f: impl FnMut(usize, ())) {
        self.for_each_row(|row| f(row, ()));
    }
}

impl Rows for [usize] {
    type Weight = ();

    #[inline(always)]
    fn each(&self, mut f: impl FnMut(usize, ())) {
        self.iter().for_each(|&row| f(row, ()));
    }
}

impl Rows for [(usize, f64)] {
    type Weight = f64;

    #[inline(always)]
    fn each(&self, mut f: impl FnMut(usize, f64)) {
        self.iter().for_each(|&(row, weight)| f(row, weight));
    }
}

/// Some rows of a data set and the weights of all of them. A row without a weight does not count.
pub(super) struct WeightedRows<'a> {
    pub(super) rows: &'a [usize],
    pub(super) weights: &'a [Option<f64>],
}

impl Rows for WeightedRows<'_> {
    type Weight = f64;

    #[inline(always)]
    fn each(&self, mut f: impl FnMut(usize, f64)) {
        for &row in self.rows {
            if let Some(weight) = self.weights[row] {
                f(row, weight);
            }
        }
    }
}

/// Calls `f` for each number of `column` in `rows`, in their order. A text has none.
#[inline]
fn for_each_number<R: Rows + ?Sized>(
    column: &ColumnData,
    rows: &R,
    mut f: impl FnMut(f64, R::Weight),
) {
    macro_rules! numbers_of {
        ($cells:expr) => {{
            let cells = &$cells[..];
            rows.each(|row, weight| {
                if let Some(x) = cells[row].finite_f64() {
                    // Never `-0.0`.
                    f(x + 0.0, weight);
                }
            });
        }};
    }
    match column {
        ColumnData::Byte(cells) => numbers_of!(cells),
        ColumnData::Int(cells) => numbers_of!(cells),
        ColumnData::Long(cells) => numbers_of!(cells),
        ColumnData::Float(cells) => numbers_of!(cells),
        ColumnData::Double(cells) => numbers_of!(cells),
        ColumnData::Str(_) | ColumnData::StrL(_) => {}
    }
}

/// Lists that one thread fills again and again. New ones for each variable take longer than the
/// sums, because the system has to clear their memory.
#[derive(Default)]
pub(super) struct Lists {
    pub(super) plain: Vec<f64>,
    pub(super) weighted: Vec<(f64, f64)>,
}

impl Lists {
    /// The numbers of `column` in `rows`.
    pub(super) fn plain<R>(&mut self, column: &ColumnData, rows: &R) -> &mut [f64]
    where
        R: Rows<Weight = ()> + ?Sized,
    {
        self.plain.clear();
        for_each_number(column, rows, |x, ()| self.plain.push(x));
        &mut self.plain
    }

    /// The same with their weights.
    pub(super) fn weighted<R>(&mut self, column: &ColumnData, rows: &R) -> &mut [(f64, f64)]
    where
        R: Rows<Weight = f64> + ?Sized,
    {
        self.weighted.clear();
        for_each_number(column, rows, |x, weight| self.weighted.push((x, weight)));
        &mut self.weighted
    }
}

/// How much work [`in_turn`] has.
pub(super) struct Work {
    /// The numbers that all calls look at.
    pub(super) numbers: usize,
    /// From this many on, several threads are worth it.
    pub(super) shared_from: usize,
    /// The numbers that a thread holds in its [`Lists`] at most.
    pub(super) held: usize,
}

/// The results of `f(lists, k)` for each `k` below `count`, in this order. Several of the `threads`
/// workers call it at the same time, so no call may need the result of another.
pub(super) fn in_turn<T: Send>(
    threads: usize,
    count: usize,
    work: &Work,
    f: impl Fn(&mut Lists, usize) -> T + Sync,
) -> Vec<T> {
    /// The most numbers in the lists of all threads (512 MB without weights).
    const MOST_HELD: usize = 1 << 26;
    let sharing = if work.numbers < work.shared_from {
        1
    } else {
        threads.min(count).min(MOST_HELD / work.held.max(1)).max(1)
    };
    let next = AtomicUsize::new(0);
    let found = Mutex::new(Vec::with_capacity(count));
    crate::parallel::for_each_task(threads, vec![(); sharing], |()| {
        let mut lists = Lists::default();
        loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            if k >= count {
                break;
            }
            let result = f(&mut lists, k);
            let mut found = found.lock().unwrap_or_else(PoisonError::into_inner);
            found.push((k, result));
        }
    });
    let mut found = found.into_inner().unwrap_or_else(PoisonError::into_inner);
    found.sort_unstable_by_key(|(k, _)| *k);
    found.into_iter().map(|(_, result)| result).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{PackedByte, PackedDouble};
    use crate::session::{StataMissing, StataSession};

    #[test]
    fn numbers_come_in_the_order_of_the_rows() {
        let cells = [3.0, f64::NAN, -0.0, 7.5, 1.0].map(|x: f64| {
            if x.is_nan() {
                PackedDouble::missing(StataMissing::Dot)
            } else {
                PackedDouble::finite(x)
            }
        });
        let column = ColumnData::Double(cells.to_vec().into());
        let mut lists = Lists::default();
        let bits = |numbers: &mut [f64]| numbers.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let expected = |numbers: &[f64]| numbers.iter().map(|x| x.to_bits()).collect::<Vec<_>>();

        let all = bits(lists.plain(&column, &RowSelection::All(5)));
        assert_eq!(all, expected(&[3.0, 0.0, 7.5, 1.0]));
        let marked = MaskRows(&[true, true, false, false, true]);
        assert_eq!(bits(lists.plain(&column, &marked)), expected(&[3.0, 1.0]));
        let some = bits(lists.plain(&column, &[1, 2, 3][..]));
        assert_eq!(some, expected(&[0.0, 7.5]));

        let pairs = lists.weighted(&column, &[(0, 2.0), (1, 4.0), (3, 8.0)][..]);
        assert_eq!(pairs, [(3.0, 2.0), (7.5, 8.0)]);
        let weights = [Some(1.0), Some(1.0), Some(5.0), None, Some(6.0)];
        let rows = WeightedRows {
            rows: &[0, 2, 3, 4],
            weights: &weights,
        };
        let pairs = lists.weighted(&column, &rows);
        assert_eq!(pairs, [(3.0, 1.0), (0.0, 5.0), (1.0, 6.0)]);

        let bytes = ColumnData::Byte(vec![PackedByte::finite(9); 3].into());
        assert_eq!(lists.plain(&bytes, &RowSelection::Range(1, 3)), [9.0, 9.0]);
        let texts = ColumnData::empty_of_type(crate::dataset::StataStorageType::Str(3), 4);
        assert!(lists.plain(&texts, &RowSelection::All(4)).is_empty());
    }

    #[test]
    fn results_come_in_order_from_any_number_of_threads() {
        for threads in [1, 2, 5] {
            for count in [0, 1, 3, 200] {
                for held in [1, 1 << 25, 1 << 30] {
                    let work = Work {
                        numbers: 10,
                        shared_from: 10,
                        held,
                    };
                    let double = |lists: &mut Lists, k: usize| {
                        lists.plain.push(0.0);
                        (2 * k, lists.plain.len())
                    };
                    let found = in_turn(threads, count, &work, double);
                    let first: Vec<usize> = found.iter().map(|(twice, _)| *twice).collect();
                    assert_eq!(first, (0..count).map(|k| 2 * k).collect::<Vec<_>>());
                    if threads == 1 || held == 1 << 30 {
                        // One thread keeps its lists.
                        let calls = found.iter().map(|(_, calls)| *calls);
                        assert!(calls.eq(1..=count));
                    }
                }
            }
        }
    }

    /// What is shown, what is stored and which numbers `sort` takes next do not depend on the
    /// number of threads.
    #[test]
    fn one_and_several_threads_summarize_alike() {
        const DATA: &str = "set seed 3\nset obs 90000\ngen byte g = 1 + mod(_n * 7, 5)\n\
            gen int w = mod(_n, 4)\nforvalues i = 1/6 {\ngen double d`i' = rnormal() * 10^`i'\n\
            gen float f`i' = runiform()\n}\nreplace d2 = . if mod(_n, 9) == 0\ngen byte e = .\n\
            replace f1 = .a if g == 2\ngen double up = _n\ngen str2 s = \"a\"\n";
        const COMMANDS: [&str; 16] = [
            "summarize",
            "quietly summarize",
            "summarize d* f* if g > 1",
            "summarize, detail",
            "quietly summarize d* up f*, detail",
            "summarize d* i.g [aw=w]",
            "summarize i.g d1 e [fw=w], detail",
            "summarize d* in 1/80000 [iw=w]",
            "by g, sort: summarize d* f*, detail",
            "tabstat d* f*, stat(mean sd n min max sum range cv semean) save",
            "tabstat d* f* e up, stat(p1 p50 iqr skewness kurtosis) save",
            "tabstat d* f*, by(g) stat(mean sd p25) save",
            "tabstat d* f* [aw=w], by(g) stat(mean sd p25) save columns(statistics)",
            "tabstat d* f1, by(g) stat(mean n) casewise save",
            "tabstat d* f1 [fw=w], stat(mean n p75 var)",
            "tabstat d3, by(w) stat(p10 max)",
        ];
        let results = |threads: usize| -> Vec<String> {
            let mut session = StataSession::new(std::env::temp_dir());
            session.run_script(DATA).expect("data");
            session
                .run_script(&format!("set processors {threads}"))
                .expect("threads");
            let mut shown = Vec::new();
            for command in COMMANDS {
                session.take_output();
                let run = format!(
                    "{command}\nreturn list\nmatrix dir\ncapture noisily matrix list r(StatTotal), format(%21x)\n\
                     foreach r in N mean sd p50 min sum {{\ndisplay %21x r(`r')\n}}\n\
                     preserve\nsort g\ndisplay up[1] up[_N]\nrestore\n"
                );
                session.run_script(&run).expect(command);
                shown.push(session.take_output());
            }
            shown
        };
        let one = results(1);
        assert!(one.iter().all(|text| text.len() > 100));
        for threads in [2, 5] {
            for ((command, one), several) in COMMANDS.iter().zip(&one).zip(results(threads)) {
                assert_eq!(*one, several, "{command} with {threads} threads");
            }
        }
    }
}
