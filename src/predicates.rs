//! Signs for binary64 inputs. The filter only accepts decisions separated
//! from zero by a forward error bound. See devguide/design.md for the bounds.
use crate::Point;
use num_bigint::{BigInt, Sign};
use std::cmp::Ordering;

#[inline]
pub(crate) fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub(crate) fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub(crate) fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

// Inputs are checked before the first predicate. All nonzero coordinates
// and weights lie in [2^-100, 2^100] in magnitude. Even a degree-five
// product or cancellation stays normal unless exactly zero.

// Both arguments are magnitudes of finite differences. The largest
// possible difference is 2^101 and abs maps either zero to +0.
// A comparison gives the same bound without repeated NaN handling.
#[inline]
fn max_magnitude(a: f64, b: f64) -> f64 {
    debug_assert!(a.is_finite() && b.is_finite() && a >= 0.0 && b >= 0.0);
    if a > b { a } else { b }
}

#[inline]
fn span(x: Point) -> f64 {
    max_magnitude(max_magnitude(x[0].abs(), x[1].abs()), x[2].abs())
}

#[inline]
pub(crate) fn volume_bound([a, b, c, d]: [Point; 4]) -> (f64, f64) {
    let [x, y, z] = [b, c, d].map(|p| sub(p, a));
    let det = dot(cross(x, y), z);
    let bound = (64.0 * f64::EPSILON) * span(x) * span(y) * span(z);
    (det, bound)
}

#[inline]
pub(crate) fn orient(p: &[Point], ids: [u32; 4]) -> Ordering {
    let [a, b, c, d] = ids;
    let (det, bound) = volume_bound([p[a as usize], p[b as usize], p[c as usize], p[d as usize]]);
    if det.abs() > bound {
        return det.total_cmp(&0.0);
    }
    recover_volume(p, ids)
}

#[cold]
fn recover_volume(p: &[Point], ids: [u32; 4]) -> Ordering {
    sign(exact_volume(ids.map(|i| p[i as usize])))
}

#[cold]
pub(crate) fn exact_volume([a, b, c, d]: [Point; 4]) -> BigInt {
    let [x, y, z] = [b, c, d].map(|p| difference(p, a));
    triple(&x, &y, &z)
}

// A negative result puts q below the lifted plane of a positive tetrahedron.
// Ordinary mode eliminates weight loads and arithmetic at compile time.
#[inline]
pub(crate) fn power<const WEIGHTED: bool>(p: &[Point], weights: &[f64], ids: [u32; 5]) -> Ordering {
    let [a, b, c, d, q] = ids;
    let diff = |i: u32| sub(p[i as usize], p[a as usize]);
    let (x, y, z, v) = (diff(b), diff(c), diff(d), diff(q));
    let delta = |i: usize| weights[a as usize] - weights[ids[i] as usize];
    let h = |u, i: usize| {
        if WEIGHTED {
            dot(u, u) + delta(i)
        } else {
            dot(u, u)
        }
    };
    let yz = cross(y, z);
    let det = dot(x, yz) * h(v, 4)
        - dot(v, yz) * h(x, 1)
        - dot(v, cross(z, x)) * h(y, 2)
        - dot(v, cross(x, y)) * h(z, 3);
    let m = max_magnitude(
        max_magnitude(span(x), span(y)),
        max_magnitude(span(z), span(v)),
    );
    let mut height = 3.0 * m * m;
    if WEIGHTED {
        let magnitude = |i: usize| delta(i).abs();
        height += max_magnitude(
            max_magnitude(magnitude(1), magnitude(2)),
            max_magnitude(magnitude(3), magnitude(4)),
        );
    }
    let bound = (512.0 * f64::EPSILON) * m * m * m * height;
    if det.abs() > bound {
        return det.total_cmp(&0.0);
    }
    recover_power::<WEIGHTED>(p, weights, ids)
}

// Gather the original bits for exact evaluation only when the filter
// was inconclusive. Rounded differences cannot be used for recovery.
#[cold]
fn recover_power<const WEIGHTED: bool>(p: &[Point], w: &[f64], ids: [u32; 5]) -> Ordering {
    let weights = if WEIGHTED {
        ids.map(|i| w[i as usize])
    } else {
        [0.; 5]
    };
    exact_power(ids.map(|i| p[i as usize]), weights)
}

type Vector = [BigInt; 3];

// A binary64 value at exponent -100 has its last bit at -152.
// Express positions on this common lattice, weights on its square.
const SCALE: i32 = 152;

fn integer(v: f64, scale: i32) -> BigInt {
    if v == 0.0 {
        return BigInt::from(0);
    }
    let bits = v.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let mantissa = ((bits & ((1 << 52) - 1)) | (1 << 52)) as i64;
    let signed = if v.is_sign_negative() {
        -mantissa
    } else {
        mantissa
    };
    BigInt::from(signed) << (exponent + scale - 52) as usize
}

fn difference(p: Point, origin: Point) -> Vector {
    std::array::from_fn(|i| integer(p[i], SCALE) - integer(origin[i], SCALE))
}

fn triple(a: &Vector, b: &Vector, c: &Vector) -> BigInt {
    let minor = |i: usize, j: usize| &b[i] * &c[j] - &b[j] * &c[i];
    &a[0] * minor(1, 2) + &a[1] * minor(2, 0) + &a[2] * minor(0, 1)
}

fn sign(det: BigInt) -> Ordering {
    match det.sign() {
        Sign::Minus => Ordering::Less,
        Sign::Plus => Ordering::Greater,
        Sign::NoSign => Ordering::Equal,
    }
}

#[cold]
fn exact_power([a, b, c, d, q]: [Point; 5], w: [f64; 5]) -> Ordering {
    let [x, y, z, v] = [b, c, d, q].map(|p| difference(p, a));
    let base = integer(w[0], 2 * SCALE);
    let h = |u: &Vector, i: usize| {
        u.iter().map(|t| t * t).sum::<BigInt>() + &base - integer(w[i], 2 * SCALE)
    };
    sign(
        triple(&x, &y, &z) * h(&v, 4)
            - triple(&v, &y, &z) * h(&x, 1)
            - triple(&v, &z, &x) * h(&y, 2)
            - triple(&v, &x, &y) * h(&z, 3),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn magnitude_reduction_preserves_the_bound() {
        let small = 2f64.powi(-100);
        let large = 2f64.powi(100);
        for v in [0., -0., small, -small, 1., -1., large, -large] {
            for w in [0., small, -1., large, -large] {
                let x = [v, w, v - w];
                let reference = x.into_iter().map(f64::abs).fold(0., f64::max);
                assert_eq!(span(x).to_bits(), reference.to_bits());
                assert_eq!(span([x[2], x[1], x[0]]).to_bits(), reference.to_bits());
            }
        }
    }

    #[test]
    fn indexed_predicates_match_integer_signs() {
        // Nonconsecutive IDs and unused entries make accidental reads
        // by local position observable, including in exact recovery.
        let mut state = 27u64;
        let mut sample = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let sign = if state & (1 << 63) == 0 { 1. } else { -1. };
            let exponent = ((state >> 52) % 200) as i32 - 100;
            let fraction = (state & ((1 << 52) - 1)) as f64 * 2f64.powi(-52);
            sign * (1. + fraction) * 2f64.powi(exponent)
        };
        let mut ids = [6, 1, 4, 2, 5];
        for _ in 0..256 {
            let p: [Point; 7] = std::array::from_fn(|_| [sample(), sample(), sample()]);
            let w: [f64; 7] = std::array::from_fn(|_| sample());
            let points = ids.map(|i| p[i as usize]);
            let weights = ids.map(|i| w[i as usize]);
            let [a, b, c, d, _] = ids;
            let [x, y, z, v, _] = points;
            assert_eq!(orient(&p, [a, b, c, d]), sign(exact_volume([x, y, z, v])));
            assert_eq!(power::<false>(&p, &[], ids), exact_power(points, [0.; 5]));
            assert_eq!(power::<true>(&p, &w, ids), exact_power(points, weights));
            ids.rotate_left(1);
        }
    }

    #[test]
    fn near_plane_and_exact_power_ties() {
        use Ordering::*;
        let plane = [[0., 0., 0.], [1., 0., 1.], [0., 1., 1.], [0.5, 0.5, 1.0]];
        assert_eq!(orient(&plane, [0, 1, 2, 3]), Equal);
        let mut almost = plane;
        almost[3][2] = 1.0f64.next_up();
        assert_eq!(orient(&almost, [0, 1, 2, 3]), Greater);
        let cube = [[0.; 3], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1.; 3]];
        assert_eq!(power::<false>(&cube, &[], [0, 1, 2, 3, 4]), Equal);
        for (w, sign) in [(2f64.powi(-100), Less), (-2f64.powi(-100), Greater)] {
            assert_eq!(
                power::<true>(&cube, &[0., 0., 0., 0., w], [0, 1, 2, 3, 4]),
                sign
            );
        }
    }
}
