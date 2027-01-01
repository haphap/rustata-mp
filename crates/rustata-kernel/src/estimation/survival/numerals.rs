//! Numbers with a fixed number of decimals in long tables.
//!
//! A listed survivor function has six numbers in each line. The standard library rounds each of
//! them with arithmetic for any number of digits, which took most of the time of the listing.

/// Ten to the power of the numbers of decimals that are written here.
const UNITS: [u64; 5] = [1, 10, 100, 1_000, 10_000];

/// The widest number that is written here, with its sign and its point.
const WIDEST: usize = 24;

/// `value` without its sign in units of its last decimal, rounded to the nearest one. `None` for
/// what the standard library has to decide: large values, no number at all, and values in the
/// middle between two units.
fn rounded(value: f64, units: u64) -> Option<u64> {
    let size = value.abs();
    // Not true for a missing value either.
    let small = size < 1e12;
    if !small {
        return None;
    }
    let bits = size.to_bits();
    let (exponent, fraction) = (bits >> 52, bits & ((1 << 52) - 1));
    let digits = match exponent {
        0 => fraction,
        _ => fraction | 1 << 52,
    };
    // The value is `digits / 2^shift`, exactly. The product has at most 67 bits.
    let shift = 1075 - exponent.max(1);
    let scaled = u128::from(digits) * u128::from(units);
    if shift > 100 {
        return Some(0);
    }
    let (whole, rest) = (scaled >> shift, scaled & ((1 << shift) - 1));
    let half = 1 << (shift - 1);
    (rest != half).then_some(whole as u64 + u64::from(rest > half))
}

/// Append the text of `{value:>width$.decimals$}` to `line`.
pub(super) fn push_number(line: &mut String, value: f64, width: usize, decimals: usize) {
    let units = UNITS.get(decimals).filter(|_| width <= WIDEST);
    let Some(mut left) = units.and_then(|&units| rounded(value, units)) else {
        use std::fmt::Write as _;
        let _ = write!(line, "{value:>width$.decimals$}");
        return;
    };
    let mut text = [b' '; WIDEST];
    let mut from = WIDEST;
    let mut put = |byte: u8| {
        from -= 1;
        text[from] = byte;
    };
    let mut written = 0;
    // At least one digit stands before the point.
    while left > 0 || written <= decimals {
        if written == decimals && decimals > 0 {
            put(b'.');
        }
        put(b'0' + (left % 10) as u8);
        left /= 10;
        written += 1;
    }
    if value.is_sign_negative() {
        put(b'-');
    }
    let text = &text[from.min(WIDEST - width)..];
    line.push_str(std::str::from_utf8(text).expect("digits are ASCII"));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(value: f64) {
        for value in [value, -value] {
            for decimals in 0..7 {
                for width in [0, 6, 10, 24, 30] {
                    let mut line = String::from("|");
                    push_number(&mut line, value, width, decimals);
                    let expected = format!("|{value:>width$.decimals$}");
                    assert_eq!(line, expected, "{value:e}, {width}.{decimals}");
                }
            }
        }
    }

    #[test]
    fn numbers_look_like_those_of_the_standard_library() {
        for value in [
            0.0,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            f64::EPSILON,
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
            1e12,
            1e12_f64.next_down(),
            999_999.995,
            0.99995,
            0.99995_f64.next_down(),
            9.5,
            0.5,
            1.5,
            2.5,
            0.125,
            0.375,
            0.00005,
            1.0 / 32.0,
            3.0 / 32.0,
        ] {
            check(value);
            check(value.next_up());
            check(value.next_down());
        }
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..500 {
            let draw = next();
            let unit = (draw >> 11) as f64 / (1_u64 << 53) as f64;
            check(unit);
            check(unit * 1e4);
            // Every size of number, and values with few digits, which often lie in the middle.
            check(f64::from_bits(draw));
            check((draw >> 40) as f64 / 1024.0);
            check((draw >> 44) as f64 / 1000.0);
        }
    }
}
