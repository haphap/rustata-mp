//! Digests of columns: the same numbers again, bit for bit, whatever the variable is called and
//! wherever it lies.
//!
//! 128 bits, made of two halves that share no step: other constants, and other neighbours for each
//! word. The step is a full 64 x 64 bit product whose two halves are combined, so that every bit
//! of a word moves every bit of the result. Two different columns that do not know of the constants
//! have the same digest with a chance of about 2^-128. It is no defence against somebody who looks
//! for such columns on purpose, who could only spoil their own results.

use rayon::prelude::*;

use crate::par::{CHUNK, Pool, map_chunks};

pub(crate) type Digest = [u64; 2];

/// Independent lanes, so that the processor need not wait for the product before.
const LANES: usize = 4;
/// Words that all lanes take in one step.
const STEP: usize = 2 * LANES;

/// Odd numbers with mixed bits: the hexadecimal digits of pi.
const KEYS: [[u64; LANES]; 4] = [
    [0x243F_6A88_85A3_08D3, 0x1319_8A2E_0370_7345, 0xA409_3822_299F_31D1, 0x082E_FA98_EC4E_6C89],
    [0x4528_21E6_38D0_1377, 0xBE54_66CF_34E9_0C6D, 0xC0AC_29B7_C97C_50DD, 0x3F84_D5B5_B547_0917],
    [0x9216_D5D9_8979_FB1B, 0xD131_0BA6_98DF_B5AD, 0x2FFD_72DB_D01A_DFB7, 0xB8E1_AFED_6A26_7E97],
    [0xBA7C_9045_F12C_7F99, 0x24A1_9947_B391_6CF7, 0x0801_F2E2_858E_FC17, 0x6369_20D8_7157_4E69],
];

#[inline(always)]
fn fold(a: u64, b: u64) -> u64 {
    let product = u128::from(a) * u128::from(b);
    (product as u64) ^ ((product >> 64) as u64)
}

/// Both halves after eight more words.
#[inline(always)]
fn step([mut a, mut b]: [[u64; LANES]; 2], w: [u64; STEP]) -> [[u64; LANES]; 2] {
    for l in 0..LANES {
        a[l] = fold(a[l] ^ w[2 * l], w[2 * l + 1] ^ KEYS[2][l]);
        b[l] = fold(b[l] ^ w[2 * l + 1], w[(2 * l + 2) % STEP] ^ KEYS[3][l]);
    }
    [a, b]
}

/// The digest of one piece. `seed` tells pieces apart that hold the same words.
#[inline(always)]
fn of_words(seed: u64, words: impl ExactSizeIterator<Item = [u64; STEP]>, rest: [u64; STEP], len: usize) -> Digest {
    let mut halves = [KEYS[0].map(|k| k ^ seed), KEYS[1].map(|k| k ^ seed)];
    for w in words {
        halves = step(halves, w);
    }
    let [a, b] = step(halves, rest);
    let end = |lanes: [u64; LANES], keys: [u64; LANES]| {
        let mut h = len as u64 ^ keys[0];
        for (x, k) in lanes.into_iter().zip(keys) {
            h = fold(h ^ x, k).wrapping_add(x.rotate_left(29));
        }
        fold(h, keys[1])
    };
    [end(a, KEYS[3]), end(b, KEYS[2])]
}

/// The digest of `parts` in their order.
pub(crate) fn join(seed: u64, parts: &[Digest]) -> Digest {
    let words = parts.iter().map(|d| [d[0], d[1], d[1], d[0], !d[0], d[1], d[0], !d[1]]);
    of_words(seed, words, [0; STEP], parts.len())
}

fn of_piece<T>(piece: usize, values: &[T], word: impl Fn(&T) -> u64) -> Digest {
    let steps = values.chunks_exact(STEP);
    let mut rest = [0; STEP];
    rest.iter_mut().zip(steps.remainder()).for_each(|(w, v)| *w = word(v));
    let words = steps.map(|s| std::array::from_fn(|i| word(&s[i])));
    of_words(piece as u64, words, rest, values.len())
}

/// The digest of a column of numbers. `-0.0` is not `0.0` here, and one missing value is not the
/// other: at worst a column is not recognised.
pub(crate) fn of_numbers(values: &[f64], pool: &Pool) -> Digest {
    let parts = map_chunks(pool, values.len(), CHUNK, |c, range| of_piece(c, &values[range], |v| v.to_bits()));
    join(1, &parts)
}

/// A digest of a few of the numbers, which costs next to nothing. Equal columns have the same.
pub(crate) fn at_a_glance(values: &[f64]) -> Digest {
    const SEEN: usize = 64;
    let seen: [f64; SEEN] = std::array::from_fn(|i| values.get(values.len() / SEEN * i).copied().unwrap_or(0.0));
    of_piece(values.len(), &seen, |v| v.to_bits())
}

/// The digests of several columns of the same length.
pub(crate) fn of_columns(columns: &[&[f64]], pool: &Pool) -> Vec<Digest> {
    if pool.threads() <= 1 || columns.len() < 2 {
        return columns.iter().map(|c| of_numbers(c, pool)).collect();
    }
    pool.install(|| columns.par_iter().map(|c| of_numbers(c, pool)).collect())
}

/// The digest of a column of strings, given as in [`crate::api::FactorValues::Str`].
pub(crate) fn of_strings(bytes: &[u8], offsets: &[u32], pool: &Pool) -> Digest {
    let ends = map_chunks(pool, offsets.len(), CHUNK, |c, range| of_piece(c, &offsets[range], |v| u64::from(*v)));
    const PIECE: usize = 8 * CHUNK;
    let text = map_chunks(pool, bytes.len(), PIECE, |c, range| {
        let words = bytes[range].chunks(8).map(|w| {
            let mut word = [0; 8];
            word[..w.len()].copy_from_slice(w);
            u64::from_le_bytes(word)
        });
        of_piece(c, &words.collect::<Vec<u64>>(), |v| *v)
    });
    // The length of the last word is in the offsets.
    join(2, &[join(3, &ends), join(4, &text)])
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::par::with_pool;
    use crate::rng::SplitMix64;

    #[test]
    fn every_change_of_a_column_shows_in_both_halves() {
        let mut rng = SplitMix64::new(1);
        for n in [0, 1, 7, 8, 9, 100, CHUNK, CHUNK + 1, 2 * CHUNK + 13] {
            let column: Vec<f64> = (0..n).map(|_| (rng.next_f64() * 20.0).floor()).collect();
            with_pool(1, |pool| {
                let (mut first, mut second, mut tried) = (HashSet::new(), HashSet::new(), 0);
                let mut add = |values: &[f64]| {
                    let [a, b] = of_numbers(values, pool);
                    tried += 1;
                    first.insert(a);
                    second.insert(b);
                };
                add(&column);
                // Longer by a zero, and by one more.
                add(&[&column[..], &[0.0]].concat());
                add(&[&column[..], &[0.0, 0.0]].concat());
                for change in 0..n.min(60) {
                    let i = (rng.next_u64() % n as u64) as usize;
                    let mut other = column.clone();
                    other[i] = f64::from_bits(other[i].to_bits() ^ 1 << (rng.next_u64() % 64));
                    add(&other);
                    other[i] = 1000.0 + change as f64;
                    add(&other);
                }
                assert_eq!((first.len(), second.len()), (tried, tried), "n {n}");
            })
            .unwrap();
        }
    }

    #[test]
    fn rows_and_pieces_that_change_places_show() {
        let n = 3 * CHUNK;
        let column: Vec<f64> = (0..n).map(|i| (i % 5) as f64).collect();
        let of = |values: &[f64]| with_pool(1, |pool| of_numbers(values, pool)).unwrap();
        for (i, j) in [(0, 1), (0, 2), (1, 9), (3, 8), (0, CHUNK), (7, n - 1)] {
            let mut other = column.clone();
            other.swap(i, j);
            assert_eq!(of(&other) == of(&column), column[i] == column[j], "{i} {j}");
        }
        // Three pieces, two of them the same.
        let pieces = |order: [f64; 3]| -> Vec<f64> { order.iter().flat_map(|&v| vec![v; CHUNK]).collect() };
        assert_ne!(of(&pieces([1.0, 1.0, 2.0])), of(&pieces([1.0, 2.0, 1.0])));
        assert_ne!(of(&vec![0.0; n]), of(&vec![-0.0; n]));
    }

    #[test]
    fn digests_do_not_depend_on_the_threads() {
        let mut rng = SplitMix64::new(2);
        let columns: Vec<Vec<f64>> = (0..5).map(|_| (0..3 * CHUNK + 5).map(|_| rng.next_f64()).collect()).collect();
        let columns: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
        let offsets: Vec<u32> = (0..2 * CHUNK as u32).map(|i| 5 * i).collect();
        let bytes: Vec<u8> = (0..10 * CHUNK).map(|i| (i % 251) as u8).collect();
        let of = |threads| with_pool(threads, |pool| (of_columns(&columns, pool), of_strings(&bytes, &offsets, pool))).unwrap();
        assert_eq!(of(1), of(4));
    }

    #[test]
    fn strings_differ_by_their_text_and_by_their_ends() {
        let of = |words: &[&str]| {
            let mut offsets = vec![0];
            words.iter().for_each(|w| offsets.push(offsets[offsets.len() - 1] + w.len() as u32));
            with_pool(1, |pool| of_strings(words.concat().as_bytes(), &offsets, pool)).unwrap()
        };
        let all = [of(&["ab", "c"]), of(&["a", "bc"]), of(&["abc"]), of(&["ab", "c", ""]), of(&["ab", "d"]), of(&["ab", "c\0"]), of(&[])];
        assert_eq!(all.iter().collect::<HashSet<_>>().len(), all.len());
    }
}
