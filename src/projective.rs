//! Canonical integer representatives of finite rational points.
use crate::ratio_gcd;
use num_bigint::BigInt;
use num_traits::{One, Signed, Zero};

/// Reduce a rational point `[X, Y, Z, W]` to primitive integers with positive W.
///
/// The point is (X/W, Y/W, Z/W), without conversion or rounding.
/// All four components may be arbitrary-precision integers. The output has
/// the same Cartesian coordinates and a greatest common divisor of one.
/// Returns `None` when W is zero, because there is no finite point.
#[inline]
pub fn normalize_homogeneous(mut point: [BigInt; 4]) -> Option<[BigInt; 4]> {
    if point[3].is_zero() {
        return None;
    }
    if point[3].is_one() {
        return Some(point);
    }
    let mut divisor = point[3].abs();
    for coordinate in &point[..3] {
        if divisor.is_one() {
            break;
        }
        divisor = ratio_gcd::gcd(&divisor, coordinate);
    }
    if point[3].is_negative() {
        divisor = -divisor;
    }
    if !divisor.is_one() {
        for value in &mut point {
            *value /= &divisor;
        }
    }
    Some(point)
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_integer::Integer;

    #[test]
    fn normalizes_scaling_and_sign_without_changing_the_point() {
        for width in [0_u32, 63, 64, 127, 128, 256, 521, 1024] {
            let offset = BigInt::one() << width;
            let input = [&offset + 13, -&offset - 4, BigInt::zero(), &offset + 119];
            for scale in [&offset * 37, -&offset * 31] {
                let normalized = normalize_homogeneous(input.each_ref().map(|n| n * &scale))
                    .expect("nonzero denominator");
                assert!(normalized[3].is_positive());
                assert_eq!(
                    normalized.iter().fold(BigInt::zero(), |g, n| g.gcd(n)),
                    BigInt::one()
                );
                for d in 0..3 {
                    assert_eq!(&normalized[d] * &input[3], &input[d] * &normalized[3]);
                }
                assert_eq!(normalize_homogeneous(normalized.clone()), Some(normalized));
            }
        }
    }

    #[test]
    fn handles_the_origin_and_reports_points_at_infinity() {
        assert_eq!(
            normalize_homogeneous([0, 0, 0, -37].map(BigInt::from)),
            Some([0, 0, 0, 1].map(BigInt::from))
        );
        assert_eq!(normalize_homogeneous([1, 2, 3, 0].map(BigInt::from)), None);
    }
}
