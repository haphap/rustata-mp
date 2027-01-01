//! The order of the rows of a matrix by some of its columns.
//!
//! A row takes part as a pair: 64 bits in the order of its key, and its number. So the pairs are
//! sorted without a look at the matrix. Rows with the same bits are sorted again by what comes next:
//! the next column, or a later part of a text.

use crate::error::{MataError, MataResult};
use crate::value::{MataReal, MataString, MataValue, alloc_elements};

/// The bits of a key and the row.
type Pair = (u64, usize);

/// Fewer pairs than this are sorted by comparing them.
const MANY: usize = 1024;

/// The rows of a matrix in their order.
pub(crate) struct SortedRows {
    /// For each place whether its row differs from the one before (1 or 0), and the row.
    places: Vec<Pair>,
    /// How many different rows there are.
    values: usize,
}

impl SortedRows {
    /// Sorts the rows of `v` by `keys`: columns, and whether the largest value comes first. Equal
    /// rows stay as they were.
    pub(crate) fn new(v: &MataValue, keys: &[(usize, bool)]) -> MataResult<Self> {
        let (rows, cols) = v.shape();
        let places = match v {
            MataValue::RealMatrix(m) => sort(m.as_slice(), rows, cols, keys)?,
            MataValue::StringMatrix(m) => sort(m.as_slice(), rows, cols, keys)?,
            other => {
                return Err(MataError::type_mismatch(format!(
                    "cannot sort {}",
                    other.type_name()
                )));
            }
        };
        let values = places.iter().map(|&(begins, _)| begins as usize).sum();
        Ok(Self { places, values })
    }

    pub(crate) fn len(&self) -> usize {
        self.places.len()
    }

    pub(crate) fn has_ties(&self) -> bool {
        self.values < self.places.len()
    }

    pub(crate) fn rows(&self) -> MataResult<Vec<usize>> {
        let mut rows = alloc_elements(1, self.places.len())?;
        rows.extend(self.places.iter().map(|&(_, row)| row));
        Ok(rows)
    }

    /// The first row of each value, and how many rows have it.
    pub(crate) fn firsts(&self) -> MataResult<(Vec<usize>, Vec<usize>)> {
        let mut firsts = alloc_elements(1, self.values)?;
        let mut counts = alloc_elements(1, self.values)?;
        let mut start = 0;
        for (place, &(begins, row)) in self.places.iter().enumerate() {
            if begins == 1 {
                if place > 0 {
                    counts.push(place - start);
                }
                firsts.push(row);
                start = place;
            }
        }
        if !self.places.is_empty() {
            counts.push(self.places.len() - start);
        }
        Ok((firsts, counts))
    }

    /// For each place the number of its value from 0 on, and its row.
    pub(crate) fn numbered(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let mut begun = 0;
        self.places.iter().map(move |&(begins, row)| {
            begun += begins as usize;
            (begun - 1, row)
        })
    }
}

trait Cell {
    /// Bits in the ascending order of the cells. For a text they hold its part from `from` on.
    fn bits(&self, from: usize) -> u64;

    /// Where cells with the same bits differ next. `None`: they are equal.
    fn differ<'a>(
        first: &Self,
        others: impl Iterator<Item = &'a Self>,
        from: usize,
    ) -> Option<usize>
    where
        Self: 'a;
}

impl Cell for MataReal {
    #[inline]
    fn bits(&self, _from: usize) -> u64 {
        // -0 and 0 are equal.
        let bits = (self.to_stata_double() + 0.0).to_bits();
        bits ^ (((bits as i64) >> 63) as u64 | 1 << 63)
    }

    #[inline]
    fn differ<'a>(_: &Self, _: impl Iterator<Item = &'a Self>, _: usize) -> Option<usize> {
        None
    }
}

/// How many bytes of a text its bits hold. The last eight bits say how many there are, so that a
/// text comes before the same one with more zero bytes.
const BYTES: usize = 7;

impl Cell for MataString {
    #[inline]
    fn bits(&self, from: usize) -> u64 {
        let rest = &self.as_bytes()[from..];
        if let Some(eight) = rest.first_chunk() {
            return u64::from_be_bytes(*eight) & !0xff | (BYTES as u64 + 1);
        }
        let bits = rest
            .iter()
            .fold(0, |bits, &byte| bits << 8 | u64::from(byte));
        let missing = BYTES - rest.len();
        bits << (8 * missing) << 8 | rest.len() as u64
    }

    fn differ<'a>(
        first: &Self,
        others: impl Iterator<Item = &'a Self>,
        from: usize,
    ) -> Option<usize> {
        let first = first.as_bytes();
        let from = from + BYTES;
        if first.len() <= from {
            return None;
        }
        // What all of them have in common with the first one.
        let mut common = first.len();
        let mut equal = true;
        for other in others {
            let other = other.as_bytes();
            let end = common.min(other.len());
            common = from + equal_bytes(&first[from..end], &other[from..end]);
            equal &= common == other.len();
        }
        (!equal || common < first.len()).then_some(common)
    }
}

/// How many bytes of two texts of the same length are equal until they differ.
fn equal_bytes(a: &[u8], b: &[u8]) -> usize {
    const BLOCK: usize = 32;
    if a == b {
        return a.len();
    }
    let blocks = a.chunks_exact(BLOCK).zip(b.chunks_exact(BLOCK));
    let equal = BLOCK * blocks.take_while(|(a, b)| a == b).count();
    let rest = a[equal..].iter().zip(&b[equal..]);
    equal + rest.take_while(|(a, b)| a == b).count()
}

/// Places whose rows are equal as far as they have been sorted.
struct Open {
    start: usize,
    end: usize,
    /// What they are sorted by next: one of the keys, a text from this byte on.
    key: usize,
    from: usize,
}

fn sort<T: Cell>(
    cells: &[T],
    rows: usize,
    cols: usize,
    keys: &[(usize, bool)],
) -> MataResult<Vec<Pair>> {
    let mut places: Vec<Pair> = alloc_elements(1, rows)?;
    places.extend((0..rows).map(|row| (0, row)));
    if let Some(first) = places.first_mut() {
        first.0 = 1;
    }
    let mut other = Vec::new();
    let mut open = Vec::new();
    let mut all = (rows > 1 && !keys.is_empty()).then_some(Open {
        start: 0,
        end: rows,
        key: 0,
        from: 0,
    });
    while let Some(part) = all.take().or_else(|| open.pop()) {
        let Open { key, from, .. } = part;
        let places = &mut places[part.start..part.end];
        let (col, descending) = keys[key];
        let turn = if descending { u64::MAX } else { 0 };
        for (bits, row) in &mut *places {
            *bits = cells[*row * cols + col].bits(from) ^ turn;
        }
        sort_pairs(places, &mut other);
        let mut start = part.start;
        for same in places.chunk_by_mut(|a, b| a.0 == b.0) {
            let end = start + same.len();
            if let [first, others @ ..] = same
                && !others.is_empty()
            {
                let cell = |&(_, row): &Pair| &cells[row * cols + col];
                let next = match T::differ(cell(first), others.iter().map(cell), from) {
                    Some(from) => Some((key, from)),
                    None => (key + 1 < keys.len()).then_some((key + 1, 0)),
                };
                if let Some((key, from)) = next {
                    if open.capacity() < rows / 2 {
                        // Open parts have two rows or more. So this is enough for all of them.
                        let more = alloc_elements(1, rows / 2)?;
                        let few = std::mem::replace(&mut open, more);
                        open.extend(few);
                    }
                    open.push(Open {
                        start,
                        end,
                        key,
                        from,
                    });
                }
                for pair in others {
                    pair.0 = 0;
                }
            }
            same[0].0 = 1;
            start = end;
        }
    }
    Ok(places)
}

/// Sorts pairs by their bits. Their rows ascend, and those of equal ones still do afterwards.
/// `other` is memory for as many pairs.
fn sort_pairs(pairs: &mut [Pair], other: &mut Vec<Pair>) {
    if pairs.len() < MANY {
        pairs.sort_unstable();
        return;
    }
    if pairs.is_sorted_by_key(|pair| pair.0) {
        return;
    }
    if pairs.is_sorted_by(|a, b| a.0 > b.0) {
        pairs.reverse();
        return;
    }
    if other.len() < pairs.len() {
        if other.try_reserve_exact(pairs.len() - other.len()).is_err() {
            pairs.sort_unstable();
            return;
        }
        other.resize(pairs.len(), (0, 0));
    }
    sort_by_digits(pairs, &mut other[..pairs.len()]);
}

/// The bits of a digit, and how many digits there are.
const DIGIT: usize = 8;
const DIGITS: usize = 64_usize.div_ceil(DIGIT);

/// Sorts by one digit after the other, the last one first. A digit that all pairs share is left
/// out.
fn sort_by_digits(pairs: &mut [Pair], other: &mut [Pair]) {
    let digit = |bits: u64, at: usize| (bits >> (at * DIGIT)) as usize % (1 << DIGIT);
    let mut counts = [[0usize; 1 << DIGIT]; DIGITS];
    for &(bits, _) in &*pairs {
        for (at, counts) in counts.iter_mut().enumerate() {
            counts[digit(bits, at)] += 1;
        }
    }
    let (mut from, mut to) = (pairs, other);
    let mut moved = false;
    for (at, counts) in counts.iter_mut().enumerate() {
        if counts[digit(from[0].0, at)] == from.len() {
            continue;
        }
        let mut start = 0;
        for count in &mut *counts {
            start += std::mem::replace(count, start);
        }
        for &pair in &*from {
            let place = &mut counts[digit(pair.0, at)];
            to[*place] = pair;
            *place += 1;
        }
        std::mem::swap(&mut from, &mut to);
        moved = !moved;
    }
    if moved {
        to.copy_from_slice(from);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::value::{Matrix, MissingTag};
    use std::cmp::Ordering;

    /// Numbers without a pattern.
    struct Numbers(u64);

    impl Numbers {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let x = self.0 ^ (self.0 >> 29);
            x.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ (self.0 >> 31)
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }

        fn share(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }

        fn real(&mut self, kind: usize) -> MataReal {
            match kind {
                0 => MataReal::new(self.share()),
                1 => MataReal::new(self.below(3) as f64 - 1.0),
                2 => MataReal::new((self.share() - 0.5) * 10f64.powi(self.below(600) as i32 - 300)),
                3 => match self.below(6) {
                    0 => MataReal::new(-0.0),
                    1 => MataReal::new(0.0),
                    2 => MataReal::MISSING,
                    3 => MataReal::missing(MissingTag::ALL[self.below(27)]),
                    4 => MataReal::new(5e-324),
                    _ => MataReal::new(-5e-324),
                },
                _ => MataReal::new(1.0),
            }
        }

        fn text(&mut self, kind: usize) -> MataString {
            let letters = |numbers: &mut Self, n: usize, of: &[u8]| -> Vec<u8> {
                (0..n).map(|_| of[numbers.below(of.len())]).collect()
            };
            let bytes = match kind {
                0 => {
                    let n = self.below(20);
                    letters(self, n, b"abc")
                }
                1 => {
                    let n = self.below(12);
                    letters(self, n, b"\0\0a\xff")
                }
                2 => [vec![b'x'; 7 * self.below(15)], letters(self, 1, b"ab")].concat(),
                3 => [
                    b"the same start of many texts ".to_vec(),
                    letters(self, 9, b"01"),
                ]
                .concat(),
                4 => vec![b'y'; self.below(80)],
                _ => b"a text that is the same everywhere".to_vec(),
            };
            MataString::from_slice(&bytes)
        }
    }

    fn compare(v: &MataValue, keys: &[(usize, bool)], a: usize, b: usize) -> Ordering {
        let cols = v.shape().1;
        let by_key = keys.iter().map(|&(col, descending)| {
            let order = match v {
                MataValue::RealMatrix(m) => {
                    m.as_slice()[a * cols + col].stata_cmp(m.as_slice()[b * cols + col])
                }
                MataValue::StringMatrix(m) => {
                    m.as_slice()[a * cols + col].cmp(&m.as_slice()[b * cols + col])
                }
                _ => unreachable!("only these are made"),
            };
            if descending { order.reverse() } else { order }
        });
        by_key.fold(Ordering::Equal, Ordering::then)
    }

    fn check(v: &MataValue, keys: &[(usize, bool)]) {
        let rows = v.shape().0;
        let mut expected: Vec<usize> = (0..rows).collect();
        expected.sort_by(|&a, &b| compare(v, keys, a, b));
        let sorted = SortedRows::new(v, keys).unwrap();
        assert!(
            sorted.rows().unwrap() == expected,
            "{keys:?} {:?}",
            v.shape()
        );
        let mut value = 0;
        let mut firsts = Vec::new();
        let mut counts = Vec::new();
        for (place, (number, row)) in sorted.numbered().enumerate() {
            if place == 0 || compare(v, keys, expected[place - 1], row).is_ne() {
                value += usize::from(place > 0);
                firsts.push(row);
                counts.push(0);
            }
            assert_eq!(number, value);
            counts[value] += 1;
        }
        assert_eq!(sorted.has_ties(), firsts.len() < rows);
        assert_eq!(sorted.firsts().unwrap(), (firsts, counts));
    }

    #[test]
    fn rows_come_in_the_order_of_their_cells() {
        let mut numbers = Numbers(12);
        for round in 0..400 {
            let rows = match round % 8 {
                7 => MANY + numbers.below(3000),
                6 => numbers.below(300),
                _ => numbers.below(9),
            };
            let cols = 1 + numbers.below(4);
            let kinds: Vec<usize> = (0..cols).map(|_| numbers.below(6)).collect();
            let keys: Vec<(usize, bool)> = (0..numbers.below(5))
                .map(|_| (numbers.below(cols), numbers.below(2) == 1))
                .collect();
            let cells = (0..rows * cols).map(|i| numbers.real(kinds[i % cols]));
            let reals = Matrix::from_vec(rows, cols, cells.collect()).unwrap();
            check(&MataValue::RealMatrix(reals), &keys);
            let cells = (0..rows * cols).map(|i| numbers.text(kinds[i % cols]));
            let texts = Matrix::from_vec(rows, cols, cells.collect()).unwrap();
            check(&MataValue::StringMatrix(texts), &keys);
        }
    }

    #[test]
    fn many_rows_in_order_or_turned_around() {
        for turned in [false, true] {
            for step in [1, 2] {
                let n = 3 * MANY;
                let cell = |i: usize| if turned { n - i } else { i } / step;
                let cells = (0..n).map(|i| MataReal::new(cell(i) as f64)).collect();
                let v = MataValue::RealMatrix(Matrix::from_vec(n, 1, cells).unwrap());
                check(&v, &[(0, false)]);
                check(&v, &[(0, true)]);
            }
        }
    }
}
