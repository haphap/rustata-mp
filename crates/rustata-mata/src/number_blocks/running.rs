//! Running values: `z = z + e` pass after pass.
//!
//! A pass can change the value in several steps, some of them only under a condition. Each step is
//! `x * times + plus` here, with the same bits: `x - e` is `x * 1 + (-e)`, and no change at all is
//! `x * 1 + (-0)`. So all steps are one kind of loop, and steps of which only one does something,
//! as in `if` and `else`, are one step.

use super::lists::{Operand, fast, kept};
use super::{Arithmetic, BLOCK, Change};
use crate::value::{MAX_MATA_DOUBLE, MataReal};

/// A step of a running value with its numbers, and the passes that make it.
pub(super) struct Now<'a> {
    pub(super) change: Change,
    pub(super) by: Operand<'a>,
    pub(super) mask: Option<&'a [u64]>,
}

/// More steps than this are made one by one.
const MOST_STAGES: usize = 3;

/// The changes of one or more steps, for each pass.
#[derive(Debug, Clone)]
struct Stage {
    times: [f64; BLOCK],
    plus: [f64; BLOCK],
}

/// Memory for [`follow`], which is used again for the next block. Empty until the first one.
#[derive(Debug, Default)]
pub(super) struct Stages(Vec<Stage>);

impl Stages {
    fn make_room(&mut self) {
        let empty = Stage {
            times: [0.0; BLOCK],
            plus: [0.0; BLOCK],
        };
        self.0.resize(MOST_STAGES + 1, empty);
    }
}

const NOTHING: f64 = -0.0;

fn is_nothing(plus: f64) -> bool {
    plus.to_bits() == NOTHING.to_bits()
}

/// The running value after each pass, from `start` on.
pub(super) fn follow<'a>(
    links: impl Iterator<Item = Now<'a>> + Clone,
    start: MataReal,
    stages: &mut Stages,
    out: &mut [MataReal],
) {
    let is_done = !start.is_missing() && follow_finite(links.clone(), start, stages, out);
    if !is_done {
        let mut x = start;
        for (k, out) in out.iter_mut().enumerate() {
            for link in links.clone() {
                if link.mask.is_none_or(|mask| mask[k] != 0) {
                    x = link.change.of(x, link.by.at(k));
                }
            }
            *out = x;
        }
    }
}

/// [`follow`] if no number is missing or gets too large. False if one does, or if a step is another
/// one than those above: then `out` holds nothing.
fn follow_finite<'a>(
    mut links: impl Iterator<Item = Now<'a>> + Clone,
    start: MataReal,
    stages: &mut Stages,
    out: &mut [MataReal],
) -> bool {
    // For a plain running sum the inputs already form the entire list
    // of addends. Avoid building and scanning two more arrays (1 and by).
    // Keep every prefix in order and retry with scalar semantics on missing
    // operands or overflow, even if a subsequent sum is back in range.
    let mut candidate = links.clone();
    if let Some(Now {
        change: Change::First(Arithmetic::Add) | Change::Second(Arithmetic::Add),
        by: Operand::Each(values),
        mask: None,
    }) = candidate.next()
        && candidate.next().is_none()
        && values.len() >= out.len()
    {
        let mut sum = start.to_stata_double();
        let mut valid = true;
        for (dst, term) in out.iter_mut().zip(values) {
            let term = term.to_stata_double();
            sum += term;
            valid &= (term <= MAX_MATA_DOUBLE) & (sum.abs() <= MAX_MATA_DOUBLE);
            *dst = finite(sum);
        }
        return valid;
    }
    stages.make_room();
    let stages = &mut stages.0;
    let n = out.len();
    let mut count = 0;
    let start = start.to_stata_double();
    for link in &mut links {
        if count > MOST_STAGES {
            return false;
        }
        let (before, new) = stages.split_at_mut(count);
        let new = &mut new[0];
        if !fast(
            #[inline(always)]
            || new.fill(&link, n),
        ) {
            return false;
        }
        let is_joined = before.last_mut().is_some_and(|last| {
            fast(
                #[inline(always)]
                || last.join(new, n),
            )
        });
        count += usize::from(!is_joined);
    }
    let stages = &stages[..count.min(MOST_STAGES)];
    if count > stages.len() {
        return false;
    }
    let mut x = start;
    let mut is_good = true;
    match stages {
        [] => out.fill(MataReal::from_canonical_raw(start)),
        [stage]
            if fast(
                #[inline(always)]
                || {
                    stage.times[..n]
                        .iter()
                        .fold(true, |all, &t| all & (t == 1.0))
                },
            ) =>
        {
            for (out, plus) in out.iter_mut().zip(&stage.plus) {
                x += plus;
                is_good &= x.abs() <= MAX_MATA_DOUBLE;
                *out = finite(x);
            }
        }
        [stage] => {
            for (out, (times, plus)) in out.iter_mut().zip(stage.times.iter().zip(&stage.plus)) {
                let product = x * times;
                x = product + plus;
                is_good &= (product.abs() <= MAX_MATA_DOUBLE) & (x.abs() <= MAX_MATA_DOUBLE);
                *out = finite(x);
            }
        }
        stages => {
            for (k, out) in out.iter_mut().enumerate() {
                for stage in stages {
                    let product = x * stage.times[k];
                    x = product + stage.plus[k];
                    is_good &= (product.abs() <= MAX_MATA_DOUBLE) & (x.abs() <= MAX_MATA_DOUBLE);
                }
                *out = finite(x);
            }
        }
    }
    is_good
}

/// `x`, or 0 if it is no number for Mata. Then nobody reads it.
#[inline(always)]
fn finite(x: f64) -> MataReal {
    kept(0.0, 0.0, x)
}

impl Stage {
    /// False if the step is no such sum and product, or needs a missing value.
    #[inline(always)]
    fn fill(&mut self, link: &Now<'_>, n: usize) -> bool {
        use Arithmetic::{Add, Multiply, Subtract};
        use Change::{Becomes, First, Second};
        match link.change {
            First(Add) | Second(Add) => self.fill_with(
                link,
                n,
                #[inline(always)]
                |by| (1.0, by),
            ),
            First(Subtract) => self.fill_with(
                link,
                n,
                #[inline(always)]
                |by| (1.0, -by),
            ),
            Second(Subtract) => self.fill_with(
                link,
                n,
                #[inline(always)]
                |by| (-1.0, by),
            ),
            First(Multiply) | Second(Multiply) => self.fill_with(
                link,
                n,
                #[inline(always)]
                |by| (by, NOTHING),
            ),
            // `x * 0 + (-0)` is 0, so this is only for other numbers.
            Becomes => {
                let is_zero = (0..n).any(|k| is_nothing(link.by.at(k).to_stata_double()));
                !is_zero
                    && self.fill_with(
                        link,
                        n,
                        #[inline(always)]
                        |by| (0.0, by),
                    )
            }
            First(_) | Second(_) => false,
        }
    }

    #[inline(always)]
    fn fill_with(&mut self, link: &Now<'_>, n: usize, f: impl Fn(f64) -> (f64, f64)) -> bool {
        match (link.by, link.mask) {
            (Operand::Each(by), None) => self.fill_each(
                n,
                #[inline(always)]
                |k| by[k],
                #[inline(always)]
                |_| true,
                f,
                by.len(),
            ),
            (Operand::Same(by), None) => self.fill_each(
                n,
                #[inline(always)]
                |_| by,
                #[inline(always)]
                |_| true,
                f,
                BLOCK,
            ),
            (Operand::Each(by), Some(mask)) => self.fill_each(
                n,
                #[inline(always)]
                |k| by[k],
                #[inline(always)]
                |k| mask[k] != 0,
                f,
                by.len().min(mask.len()),
            ),
            (Operand::Same(by), Some(mask)) => self.fill_each(
                n,
                #[inline(always)]
                |_| by,
                #[inline(always)]
                |k| mask[k] != 0,
                f,
                mask.len(),
            ),
        }
    }

    #[inline(always)]
    fn fill_each(
        &mut self,
        n: usize,
        by: impl Fn(usize) -> MataReal,
        is_made: impl Fn(usize) -> bool,
        f: impl Fn(f64) -> (f64, f64),
        len: usize,
    ) -> bool {
        // The compiler needs to see that no list ends before.
        let n = n.min(len).min(BLOCK);
        let mut is_good = true;
        let (times, plus) = (&mut self.times[..n], &mut self.plus[..n]);
        for k in 0..n {
            let by = by(k).to_stata_double();
            let is_made = is_made(k);
            let (t, p) = f(by);
            times[k] = if is_made { t } else { 1.0 };
            plus[k] = if is_made { p } else { NOTHING };
            is_good &= !is_made | (by <= MAX_MATA_DOUBLE);
        }
        is_good
    }

    /// Make both changes in one step, if there is no pass that needs two.
    #[inline(always)]
    fn join(&mut self, next: &Self, n: usize) -> bool {
        let n = n.min(BLOCK);
        let (times, plus) = (&mut self.times[..n], &mut self.plus[..n]);
        let (next_times, next_plus) = (&next.times[..n], &next.plus[..n]);
        let mut can_join = true;
        for k in 0..n {
            let (is_one, is_next_one) = (times[k] == 1.0, next_times[k] == 1.0);
            let (is_zero, is_next_zero) = (is_nothing(plus[k]), is_nothing(next_plus[k]));
            can_join &= is_zero & (is_one | is_next_one) | is_next_one & is_next_zero;
        }
        if !can_join {
            return false;
        }
        for k in 0..n {
            let is_empty = (times[k] == 1.0) & is_nothing(plus[k]);
            times[k] = if is_empty { next_times[k] } else { times[k] };
            plus[k] = if is_nothing(next_plus[k]) {
                plus[k]
            } else {
                next_plus[k]
            };
        }
        true
    }
}

#[test]
fn running_add_keeps_each_prefix_and_retries_missing_or_overflow() {
    for change in [
        Change::First(Arithmetic::Add),
        Change::Second(Arithmetic::Add),
    ] {
        for raw in [
            [-0.0, 1e25, 1.0, -1e25, 1.0],
            [MAX_MATA_DOUBLE, MAX_MATA_DOUBLE, -MAX_MATA_DOUBLE, 0.0, 2.0],
            [
                -MAX_MATA_DOUBLE,
                MataReal::MISSING.to_stata_double(),
                1.0,
                2.0,
                3.0,
            ],
        ] {
            let terms = raw.map(MataReal::from_canonical_raw);
            let mut out = [MataReal::ZERO; 5];
            let mut x = MataReal::new(-0.0);
            let mut stages = Stages::default();
            let link = || Now {
                change,
                by: Operand::Each(&terms),
                mask: None,
            };
            follow(std::iter::once_with(link), x, &mut stages, &mut out);
            assert!(stages.0.is_empty());
            for (term, actual) in terms.into_iter().zip(out) {
                x = change.of(x, term);
                assert_eq!(
                    actual.to_stata_double().to_bits(),
                    x.to_stata_double().to_bits()
                );
            }
        }
    }
}
