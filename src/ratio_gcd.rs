//! Exact blocked Euclidean GCD; approximate steps never determine the answer.
//! Every accepted integer matrix is unimodular and strictly reduces the operands.
use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{Signed, ToPrimitive, Zero};

/// Binary GCD for exact magnitudes. Once both odd parts fit a word,
/// finish with word operations and restore the shared power of two.
pub(crate) fn magnitude_gcd(mut a: u128, mut b: u128) -> u128 {
    if a == 0 || b == 0 {
        return a | b;
    }
    let shift = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    b >>= b.trailing_zeros();
    while (a | b) > u64::MAX as u128 {
        let diff = a.abs_diff(b);
        if diff == 0 {
            return a << shift;
        }
        a = a.min(b);
        b = diff >> diff.trailing_zeros();
    }
    u128::from((a as u64).gcd(&(b as u64))) << shift
}

pub fn gcd(left: &BigInt, right: &BigInt) -> BigInt {
    let mut a = left.abs();
    let mut b = right.abs();
    if a.is_zero() {
        return b;
    }
    if b.is_zero() {
        return a;
    }
    let twos = a.trailing_zeros().unwrap().min(b.trailing_zeros().unwrap());
    a >>= twos;
    b >>= twos;
    loop {
        if a < b {
            std::mem::swap(&mut a, &mut b);
        }
        if b.is_zero() {
            return a << twos;
        }
        if a.bits() <= 128 {
            return BigInt::from(magnitude_gcd(a.to_u128().unwrap(), b.to_u128().unwrap())) << twos;
        }
        let Ok(shift) = usize::try_from(a.bits().saturating_sub(63)) else {
            return a.gcd(&b) << twos;
        };
        let mut x = (&a >> shift).to_u64().unwrap();
        let mut y = (&b >> shift).to_u64().unwrap();
        let mut m = [1i128, 0, 0, 1];
        let mut steps = 0;
        while y != 0 {
            let q = (x / y) as i128;
            let Some(c) = q.checked_mul(m[2]).and_then(|v| m[0].checked_sub(v)) else {
                break;
            };
            let Some(d) = q.checked_mul(m[3]).and_then(|v| m[1].checked_sub(v)) else {
                break;
            };
            if c.unsigned_abs() > (1 << 31) || d.unsigned_abs() > (1 << 31) {
                break;
            }
            m = [m[2], m[3], c, d];
            (x, y) = (y, x % y);
            steps += 1;
        }
        if steps >= 2 {
            // The checked recurrence starts at I and each step has det=-1.
            // Exact validation is only an efficiency guard: unimodularity
            // preserves gcd even if the high-word quotient estimate was wrong.
            debug_assert!((m[0] * m[3] - m[1] * m[2]).abs() == 1);
            let c = &a * m[0] + &b * m[1];
            let d = &a * m[2] + &b * m[3];
            if !c.is_negative() && !d.is_negative() && c < a && d < a {
                a = c;
                b = d;
                continue;
            }
        }
        let remainder = &a % &b;
        a = b;
        b = remainder;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn magnitude_reduction_keeps_zero_and_power_of_two_boundaries() {
        let mut cases = vec![0, 1, 3, u128::MAX, u128::MAX - 1];
        for width in [1, 32, 62, 63, 64, 65, 96, 126, 127] {
            let p = 1_u128 << width;
            cases.extend([p - 1, p, p + 1, 3 * (p >> 1)]);
        }
        for &a in &cases {
            for &b in &cases {
                let (mut x, mut y) = (a, b);
                while y != 0 {
                    (x, y) = (y, x % y);
                }
                assert_eq!(magnitude_gcd(a, b), x);
            }
        }
    }

    #[test]
    fn wide_common_factors_and_close_inputs_match_independent_library() {
        let mut seed = 918273645u64;
        for bits in [0, 1, 63, 64, 127, 128, 129, 200, 512, 1300, 4096] {
            for _ in 0..257 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let a = (BigInt::from(seed) << bits) + BigInt::from(seed.rotate_left(17));
                let b = (BigInt::from(seed.rotate_right(9)) << bits)
                    + BigInt::from(seed.rotate_left(31));
                for (a, b) in [(&a, &b), (&a, &a)] {
                    for signs in [(1, 1), (-1, 1), (1, -1), (-1, -1)] {
                        let left = a * signs.0;
                        let right = b * signs.1;
                        assert_eq!(gcd(&left, &right), left.gcd(&right));
                    }
                }
            }
        }
        for (a, b) in [(0, 0), (0, 1), (-6, 8), (27, -81)] {
            assert_eq!(
                gcd(&a.into(), &b.into()),
                BigInt::from(a).gcd(&BigInt::from(b))
            );
        }
        let common = BigInt::from(123456789u64) << 1700;
        assert_eq!(gcd(&(&common * 37), &(&common * 41)), common);
    }
}
