//! Sums of products of columns that have only two values each, as the covariance matrix of
//! proportions takes them: one value for the rows of the column's level and one for all others.
//!
//! With many levels nearly every row adds the same number to a cell. A run of such additions is
//! done in one step, with the bits that the additions have one after the other.

/// The columns of the two factors. A row of the data belongs to some of the columns.
pub struct IndicatorProducts<'a> {
    n_rows: u32,
    /// The rows of column `a` end at `ends[a]`, and [`Self::END`] stands behind them.
    ends: Vec<usize>,
    rows: Vec<u32>,
    /// What a row outside of the column and one of the column have.
    left: &'a [[f64; 2]],
    right: &'a [[f64; 2]],
}

impl<'a> IndicatorProducts<'a> {
    const END: u32 = u32::MAX;

    /// `rows_of` gives the rows of each column in ascending order. `None` for too many rows.
    pub fn new<R: Iterator<Item = usize>>(
        n_rows: usize,
        rows_of: impl Iterator<Item = R>,
        left: &'a [[f64; 2]],
        right: &'a [[f64; 2]],
    ) -> Option<Self> {
        let n_rows = u32::try_from(n_rows).ok().filter(|&n| n < Self::END)?;
        let (mut ends, mut rows) = (Vec::with_capacity(left.len()), Vec::new());
        for column in rows_of {
            rows.extend(column.map(|row| row as u32));
            ends.push(rows.len());
            rows.push(Self::END);
        }
        Some(Self {
            n_rows,
            ends,
            rows,
            left,
            right,
        })
    }

    /// The rows of a column and the mark behind them.
    fn rows_of(&self, column: usize) -> &[u32] {
        let start = column
            .checked_sub(1)
            .map_or(0, |before| self.ends[before] + 1);
        &self.rows[start..=self.ends[column]]
    }

    /// The sum over all rows of the factor `left` of column `a` times the factor `right` of column
    /// `b`, added to zero in the order of the rows.
    #[must_use]
    pub fn sum(&self, a: usize, b: usize) -> f64 {
        let term = |in_a: usize, in_b: usize| self.left[a][in_a] * self.right[b][in_b];
        let terms = [term(0, 0), term(0, 1), term(1, 0), term(1, 1)];
        let (of_a, of_b) = (self.rows_of(a), self.rows_of(b));
        let mut sum = RepeatedSum::new(terms[0]);
        let (mut at_a, mut at_b, mut done) = (0, 0, 0);
        loop {
            let (next_a, next_b) = (of_a[at_a], of_b[at_b]);
            let row = next_a.min(next_b);
            if row == Self::END {
                break;
            }
            let (in_a, in_b) = (usize::from(next_a == row), usize::from(next_b == row));
            sum.repeat(row - done);
            sum.sum += terms[2 * in_a + in_b];
            at_a += in_a;
            at_b += in_b;
            done = row + 1;
        }
        sum.repeat(self.n_rows - done);
        sum.sum
    }
}

/// A sum to which one number is added again and again.
struct RepeatedSum {
    sum: f64,
    number: f64,
    /// What the number adds, as it is rounded, to a sum in `from..to` that stays below `to`.
    rounded: f64,
    from: f64,
    to: f64,
}

impl RepeatedSum {
    fn new(number: f64) -> Self {
        Self {
            sum: 0.0,
            number,
            rounded: 0.0,
            from: f64::INFINITY,
            to: f64::INFINITY,
        }
    }

    /// Adds the number `count` times.
    #[inline(always)]
    fn repeat(&mut self, count: u32) {
        // The sum is a multiple of its last bit, and so is what is added. The product and the sum
        // have no more bits than the result, so they are exact.
        let moved = self.sum + f64::from(count) * self.rounded;
        if self.sum >= self.from && moved < self.to {
            self.sum = moved;
        } else {
            self.repeat_across(count);
        }
    }

    /// [`Self::repeat`] from one power of two over the next ones.
    #[inline(never)]
    fn repeat_across(&mut self, count: u32) {
        let mut left = count;
        loop {
            self.find_range();
            if self.sum >= self.from {
                let after = |many: u32| self.sum + f64::from(many) * self.rounded;
                // The conversion cuts off, and gives the largest number for more.
                let mut many = left.min(((self.to - self.sum) / self.rounded) as u32);
                while many > 0 && after(many) >= self.to {
                    many -= 1;
                }
                self.sum = after(many);
                left -= many;
            }
            if left == 0 {
                return;
            }
            self.sum += self.number;
            left -= 1;
        }
    }

    /// Finds the range around the sum in which the last bit of all numbers is worth the same, and
    /// so the number is always rounded alike. The range is empty if it is not.
    fn find_range(&mut self) {
        self.from = f64::INFINITY;
        let size = self.sum.abs();
        if !(self.number >= 0.0 && (f64::MIN_POSITIVE..=f64::MAX / 4.0).contains(&size)) {
            return;
        }
        // The power of two at or below the size of the sum.
        let low = f64::from_bits(size.to_bits() >> 52 << 52);
        let last_bit = low * f64::EPSILON;
        let above = low + self.number;
        let rounded = above - low;
        // Halves are rounded to the even neighbour, which is not always on the same side.
        if above >= 2.0 * low || (self.number - rounded).abs() == last_bit / 2.0 {
            return;
        }
        self.rounded = rounded;
        (self.from, self.to) = if self.sum > 0.0 {
            (low, 2.0 * low)
        } else {
            (last_bit - 2.0 * low, -low)
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            ((self.0 >> 33) as usize) % n
        }

        fn unit(&mut self) -> f64 {
            (self.below(1 << 30) as f64 + 0.5) / f64::from(1 << 30)
        }
    }

    fn assert_repeated(start: f64, number: f64, counts: &[u32]) {
        let mut fast = RepeatedSum::new(number);
        let mut slow = start;
        fast.sum = start;
        for &count in counts {
            fast.repeat(count);
            for _ in 0..count {
                slow += number;
            }
            assert_eq!(
                fast.sum.to_bits(),
                slow.to_bits(),
                "{start:e} and {number:e}, {counts:?}"
            );
        }
    }

    #[test]
    fn a_number_added_many_times_is_rounded_each_time() {
        let mut random = Random(5);
        let numbers = [
            0.1,
            1.0 / 3.0,
            0.5,
            3.0,
            1.0 + f64::EPSILON,
            1.0 - f64::EPSILON / 2.0,
            0.0,
            -0.0,
            -0.1,
            1e-320,
            1e308,
            f64::INFINITY,
        ];
        let starts = [
            0.0,
            1.0,
            -1.0,
            100.0,
            -100.0,
            -99.9,
            1e15,
            -1e15,
            4_503_599_627_370_497.0,
            9e15,
            -9e15,
            1e-310,
            -1e-319,
            -1e308,
            f64::NAN,
        ];
        for number in numbers {
            for start in starts {
                assert_repeated(start, number, &[0, 1, 2, 5, 1_000, 3, 4_000]);
            }
        }
        for _ in 0..400 {
            // Numbers with few and with many digits, and sums from far below zero to far above.
            let digits = 1 + random.below(53) as i32;
            let number = (random.unit() * 2_f64.powi(digits)).ceil() / 2_f64.powi(digits);
            let far = 2_f64.powi(random.below(56) as i32 - 2);
            let start = (random.unit() - 0.5) * far * number;
            let counts = [0; 6].map(|_| random.below(3_000) as u32);
            assert_repeated(start, number, &counts);
        }
    }

    /// Halves of the last bit are rounded up and down in turn.
    #[test]
    fn halves_are_rounded_to_the_even_neighbour() {
        let start = 2_f64.powi(53);
        for number in [1.0, 3.0, 5.0, 7.0] {
            for from in [start, start + 2.0, -2.0 * start, 2.0 - 2.0 * start] {
                assert_repeated(from, number, &[1, 1, 2, 7, 500]);
            }
        }
    }

    #[test]
    fn sums_have_the_bits_of_a_loop_over_the_rows() {
        let mut random = Random(11);
        for (n, levels) in [
            (0, 3),
            (1, 2),
            (40, 7),
            (4_096, 64),
            (5_000, 30),
            (3_000, 900),
        ] {
            // Two variables; the levels of the second have very different sizes.
            let first: Vec<usize> = (0..n).map(|_| random.below(levels)).collect();
            let second: Vec<usize> = (0..n)
                .map(|_| (random.unit().powi(4) * levels as f64) as usize)
                .collect();
            let columns = 2 * levels;
            let is_in =
                |row: usize, column: usize| first[row] == column || second[row] + levels == column;
            let members: Vec<Vec<usize>> = (0..columns)
                .map(|column| (0..n).filter(|&row| is_in(row, column)).collect())
                .collect();
            let share = |column: usize| members[column].len() as f64 / n.max(1) as f64;
            let scale = 1.0 / (n.max(1) as f64 * n.max(1) as f64);
            let right: Vec<[f64; 2]> = (0..columns)
                .map(|column| [0.0 - share(column), 1.0 - share(column)])
                .collect();
            let left: Vec<[f64; 2]> = right.iter().map(|r| r.map(|r| scale * r)).collect();
            let rows_of = members.iter().map(|rows| rows.iter().copied());
            let products = IndicatorProducts::new(n, rows_of, &left, &right).unwrap();
            for _ in 0..3_000 {
                let (a, b) = (random.below(columns), random.below(columns));
                let mut wanted = 0.0;
                for row in 0..n {
                    let (in_a, in_b) = (is_in(row, a) as usize, is_in(row, b) as usize);
                    wanted += left[a][in_a] * right[b][in_b];
                }
                let found = products.sum(a, b);
                assert_eq!(
                    found.to_bits(),
                    f64::to_bits(wanted),
                    "{n} rows, {a} and {b}"
                );
            }
        }
        let no_rows = std::iter::empty::<std::ops::Range<usize>>();
        assert!(IndicatorProducts::new(u32::MAX as usize, no_rows, &[], &[]).is_none());
    }
}
