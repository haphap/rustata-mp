//! The sum of a changing choice of numbers, always added one after the other in the same order.
//!
//! The weight at risk is such a sum: the weights of the records at risk in the order of the data. If
//! the weights have fractions, a running total that adds who enters and takes away who leaves ends
//! in other digits than the sum itself. But to add all of them again at every time takes the square
//! of the number of records.
//!
//! What saves the work: as long as a sum stays below the next power of two, its last binary digit
//! stands for the same amount, so that every number added to it is rounded to a multiple of this
//! amount. The rounding does not depend on the sum, except that a number exactly between two
//! multiples goes to the even one. So several numbers in a row move the sum by a number of last
//! digits that depends only on its power of two and on whether it is odd. A tree keeps these moves,
//! and what is left are the places where the sum passes a power of two, at most a few dozen.

/// How many numbers a leaf of the tree adds one by one.
const LEAF: usize = 16;
/// So few numbers are added faster than a tree is kept.
const FEW: usize = 256;
/// A move that surely leads to the next power of two.
const BEYOND: u64 = 1 << 53;
/// [`Node::power`] of numbers that are all out: they move no sum.
const NOTHING: u32 = u32::MAX;
/// [`Node::power`] of a node in which the sum passed a power of two.
const SEVERAL: u32 = u32::MAX - 1;

/// What some neighbouring numbers do to a sum. Sums are kept as their bits: a sum with one more in
/// its last digit is the next integer.
#[derive(Clone, Copy)]
struct Node {
    /// The last sum that came in, and what went out.
    last: (u64, u64),
    /// The digits that an even and an odd sum move, if it has this `power` and keeps it.
    moves: [u64; 2],
    power: u32,
    /// Whether the numbers are the same as when all this was found.
    fresh: bool,
}

const UNKNOWN: Node = Node {
    last: (0, 0),
    moves: [0; 2],
    power: SEVERAL,
    fresh: false,
};

/// The power of two of a sum that is not negative.
fn power(sum: u64) -> u32 {
    (sum >> 52) as u32
}

pub(super) struct OrderedSum {
    /// The numbers, 0 for those that are out.
    numbers: Vec<f64>,
    /// A binary tree: the children of node `i` are `2 i` and `2 i + 1`, the root is node 1. Empty
    /// for few numbers.
    nodes: Vec<Node>,
}

impl OrderedSum {
    /// A sum of up to `count` numbers, all of them out.
    pub(super) fn new(count: usize) -> Self {
        Self::with_tree(count, count > FEW)
    }

    fn with_tree(count: usize, tree: bool) -> Self {
        let leaves = count.div_ceil(LEAF).next_power_of_two();
        Self {
            numbers: vec![0.0; count],
            nodes: vec![UNKNOWN; if tree { 2 * leaves } else { 0 }],
        }
    }

    /// Puts `number`, which is not negative, at `place`. Zero takes away the one that is there.
    pub(super) fn set(&mut self, place: usize, number: f64) {
        debug_assert!(number >= 0.0);
        self.numbers[place] = number;
        if self.nodes.is_empty() {
            return;
        }
        let mut node = self.nodes.len() / 2 + place / LEAF;
        // What is above a node that is not fresh is not fresh either.
        while node > 0 && self.nodes[node].fresh {
            self.nodes[node].fresh = false;
            node /= 2;
        }
    }

    /// The sum of the numbers that are in, added in the order of their places.
    pub(super) fn total(&mut self) -> f64 {
        if self.nodes.is_empty() {
            return self.numbers.iter().fold(0.0, |sum, number| sum + number);
        }
        f64::from_bits(self.add_node(1, 0))
    }

    /// `sum` after the numbers of `node`.
    fn add_node(&mut self, at: usize, sum: u64) -> u64 {
        let node = self.nodes[at];
        if node.fresh {
            if node.last.0 == sum {
                return node.last.1;
            }
            if node.power == NOTHING {
                return sum;
            }
            if node.power == power(sum) {
                let moved = sum + node.moves[(sum & 1) as usize];
                if power(moved) == node.power {
                    return moved;
                }
            }
        }
        let leaves = self.nodes.len() / 2;
        let known = node.fresh && node.power == power(sum);
        let (after, new) = if at >= leaves {
            self.add_leaf(at - leaves, sum)
        } else {
            let middle = self.add_node(2 * at, sum);
            let after = self.add_node(2 * at + 1, middle);
            let (first, second) = (self.nodes[2 * at], self.nodes[2 * at + 1]);
            (after, in_turn(first, second))
        };
        self.nodes[at] = Node {
            last: (sum, after),
            fresh: true,
            // These moves hold on, although the sum passed a power of two this time.
            ..if known { node } else { new }
        };
        after
    }

    /// `sum` after the numbers of a leaf, and their moves.
    fn add_leaf(&self, leaf: usize, sum: u64) -> (u64, Node) {
        let first = (leaf * LEAF).min(self.numbers.len());
        let end = (first + LEAF).min(self.numbers.len());
        // The least even and odd sum with this power stand for all others: if they reach the next
        // one, so does every sum.
        let least = sum >> 52 << 52;
        let mut sums = [sum, least, least | 1].map(f64::from_bits);
        let mut any = false;
        for &number in &self.numbers[first..end] {
            any |= number != 0.0;
            for sum in &mut sums {
                *sum += number;
            }
        }
        let [after, even, odd] = sums.map(f64::to_bits);
        let move_of = |start: u64, end: u64| match power(end) == power(sum) {
            true => end - start,
            false => BEYOND,
        };
        let node = Node {
            moves: [move_of(least, even), move_of(least | 1, odd)],
            power: if any { power(sum) } else { NOTHING },
            ..UNKNOWN
        };
        (after, node)
    }
}

/// The moves of two nodes after each other.
fn in_turn(first: Node, second: Node) -> Node {
    if first.power == NOTHING {
        return second;
    }
    if second.power == NOTHING {
        return first;
    }
    if first.power != second.power || first.power == SEVERAL {
        return UNKNOWN;
    }
    let both = |odd: u64| {
        let one = first.moves[odd as usize];
        (one + second.moves[((odd + one) & 1) as usize]).min(BEYOND)
    };
    Node {
        moves: [both(0), both(1)],
        ..first
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against a sum of all numbers after every change.
    #[test]
    fn the_sum_has_the_bits_of_one_addition_after_the_other() {
        let mut state = 11_u64;
        let mut draw = |below: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % below
        };
        for case in 0..600 {
            let count = [0, 1, 2, 15, 16, 17, 40, 257, 900][draw(9) as usize];
            let kind = draw(9);
            let number = |draw: &mut dyn FnMut(u64) -> u64| {
                let unit = draw(1 << 30) as f64 / (1u64 << 30) as f64 + draw(1 << 23) as f64 / 2e16;
                match kind {
                    0 => unit * 3.0,
                    // Many of these lie exactly between two multiples of a last digit.
                    1 => (1 + draw(5)) as f64 * 2_f64.powi(draw(60) as i32 - 58),
                    2 => 1.0 + 2_f64.powi(-(draw(54) as i32)),
                    3 => unit * 10_f64.powi(draw(30) as i32 - 15),
                    4 => 0.1,
                    5 => (1 + draw(9)) as f64 / 3.0 * 1e300 * unit,
                    6 => f64::from_bits(1 + draw(1 << 30)) + f64::MIN_POSITIVE * unit,
                    7 => (1 + draw(4)) as f64,
                    _ => unit + if draw(20) == 0 { 1e6 } else { 0.0 },
                }
            };
            let mut plain = vec![0.0; count];
            let mut sum = OrderedSum::with_tree(count, true);
            let same = |sum: &mut OrderedSum, plain: &[f64]| {
                let wanted = plain.iter().fold(0.0, |sum: f64, number| sum + number);
                assert_eq!(sum.total().to_bits(), wanted.to_bits(), "{case}: {plain:?}");
            };
            same(&mut sum, &plain);
            if draw(2) == 0 {
                for (place, cell) in plain.iter_mut().enumerate() {
                    *cell = number(&mut draw);
                    sum.set(place, *cell);
                }
                same(&mut sum, &plain);
            }
            for _ in 0..count.min(300) {
                for _ in 0..=draw(3) {
                    let place = draw(count as u64) as usize;
                    let is_out = plain[place] == 0.0;
                    plain[place] = match is_out && draw(3) > 0 {
                        true => number(&mut draw),
                        false => 0.0,
                    };
                    sum.set(place, plain[place]);
                }
                same(&mut sum, &plain);
            }
        }
    }
}
