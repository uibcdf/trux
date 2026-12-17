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
fn volume_terms([a, b, c, d]: [Point; 4]) -> (f64, [Point; 3]) {
    let [x, y, z] = [b, c, d].map(|p| sub(p, a));
    (dot(cross(x, y), z), [x, y, z])
}

#[inline]
fn volume_error(x: f64, y: f64, z: f64) -> f64 {
    (64.0 * f64::EPSILON) * x * y * z
}

#[inline]
pub(crate) fn volume_bound(points: [Point; 4]) -> (f64, f64) {
    let (det, [x, y, z]) = volume_terms(points);
    (det, volume_error(span(x), span(y), span(z)))
}

// A strict error bound has already excluded zero. Only the sign
// bit is needed, including when a local filter certified the result.
#[inline]
fn certified_sign(det: f64) -> Ordering {
    debug_assert!(det.is_finite() && det != 0.);
    if det.is_sign_positive() {
        Ordering::Greater
    } else {
        Ordering::Less
    }
}

// Also used by the symbolic tie resolver without a mesh-wide limit.
#[cold]
pub(crate) fn orient(p: &[Point], ids: [u32; 4]) -> Ordering {
    let [a, b, c, d] = ids;
    let (det, bound) = volume_bound([p[a as usize], p[b as usize], p[c as usize], p[d as usize]]);
    if det.abs() > bound {
        return certified_sign(det);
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

// A single set of bounds covers every difference in this mesh.
// Keep the bounds and the slices they certify together.
pub(crate) struct Filters<'a, const WEIGHTED: bool> {
    p: &'a [Point],
    w: &'a [f64],
    volume_limit: f64,
    power_limit: f64,
}

#[inline]
fn power_bound(m: f64, weight_span: f64) -> f64 {
    let height = 3.0 * m * m + weight_span;
    (512.0 * f64::EPSILON) * m * m * m * height
}

impl<'a, const WEIGHTED: bool> Filters<'a, WEIGHTED> {
    // Validated, nonempty input. Extremal differences dominate every
    // translated component, including after binary64 rounding. The error
    // bounds use monotone operations on these nonnegative magnitudes.
    pub(crate) fn new(p: &'a [Point], w: &'a [f64]) -> Self {
        debug_assert!(if WEIGHTED {
            w.len() == p.len()
        } else {
            w.is_empty()
        });
        let mut lo = p[0];
        let mut hi = p[0];
        for point in p {
            for i in 0..3 {
                lo[i] = lo[i].min(point[i]);
                hi[i] = hi[i].max(point[i]);
            }
        }
        let m = span(sub(hi, lo));
        let width = if WEIGHTED {
            let mut min = w[0];
            let mut max = w[0];
            for &weight in w {
                min = min.min(weight);
                max = max.max(weight);
            }
            max - min
        } else {
            0.
        };
        Self {
            p,
            w,
            volume_limit: volume_error(m, m, m),
            power_limit: power_bound(m, width),
        }
    }

    pub(crate) fn points(&self) -> &'a [Point] {
        self.p
    }

    #[inline]
    pub(crate) fn orient(&self, ids: [u32; 4]) -> Ordering {
        let [a, b, c, d] = ids;
        let p = self.p;
        let (det, [x, y, z]) =
            volume_terms([p[a as usize], p[b as usize], p[c as usize], p[d as usize]]);
        if det.abs() > self.volume_limit || det.abs() > volume_error(span(x), span(y), span(z)) {
            return certified_sign(det);
        }
        recover_volume(p, ids)
    }

    // Finite cells only. Relative to q, the inward face order in
    // mesh::FACE gives (z × w) · y, -(z × w) · x, (x × y) · w and
    // -(x × y) · z. Each triple has the usual orientation bound.
    // Skip the entry slot (4 at the start) and take the first negative.
    #[inline]
    pub(crate) fn exit_face(&self, sites: [u32; 4], q: u32, entry: usize) -> Option<usize> {
        let origin = self.p[q as usize];
        let [a, b, c, d] = sites;
        let [x, y, z, w] = sites.map(|i| sub(self.p[i as usize], origin));
        // Treat each approximate value up to the error limit as a possible
        // exit. A candidate must also clear the negative limit or pass
        // local certification before we follow its link.
        let below = |det: f64, u, v, t, ids| {
            det <= self.volume_limit
                && (det < -self.volume_limit || self.local_exit(det, [u, v, t], ids))
        };
        let zw = cross(z, w);
        if entry != 0 && below(dot(zw, y), z, w, y, [b, d, c, q]) {
            return Some(0);
        }
        if entry != 1 && below(-dot(zw, x), z, w, x, [a, c, d, q]) {
            return Some(1);
        }
        let xy = cross(x, y);
        if entry != 2 && below(dot(xy, w), x, y, w, [a, d, b, q]) {
            return Some(2);
        }
        if entry != 3 && below(-dot(xy, z), x, y, z, [a, b, c, q]) {
            return Some(3);
        }
        None
    }

    #[inline(never)]
    fn local_exit(&self, det: f64, [x, y, z]: [Point; 3], ids: [u32; 4]) -> bool {
        if det.abs() > volume_error(span(x), span(y), span(z)) {
            return det.is_sign_negative();
        }
        recover_volume(self.p, ids) == Ordering::Less
    }

    // A negative result puts q below the lifted plane of a positive tetrahedron.
    // Ordinary mode eliminates weight loads and arithmetic at compile time.
    #[inline(always)]
    pub(crate) fn power(&self, ids: [u32; 5]) -> Ordering {
        let p = self.p;
        let weights = self.w;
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
        // A cyclic permutation of a triple product preserves its sign.
        // The last two cofactors can share x cross v with opposite signs.
        let yz = cross(y, z);
        let xv = cross(x, v);
        let det = (dot(x, yz) * h(v, 4) - dot(v, yz) * h(x, 1))
            + (dot(y, xv) * h(z, 3) - dot(z, xv) * h(y, 2));
        // The mesh limit can be loose for widely separated clusters.
        // Keep the local filter before falling back to integer arithmetic.
        if det.abs() > self.power_limit {
            return certified_sign(det);
        }
        self.local_power(ids, det, [x, y, z, v])
    }

    #[inline(never)]
    fn local_power(&self, ids: [u32; 5], det: f64, [x, y, z, v]: [Point; 4]) -> Ordering {
        let p = self.p;
        let weights = self.w;
        let delta = |i: usize| weights[ids[0] as usize] - weights[ids[i] as usize];
        let m = max_magnitude(
            max_magnitude(span(x), span(y)),
            max_magnitude(span(z), span(v)),
        );
        let width = if WEIGHTED {
            let magnitude = |i: usize| delta(i).abs();
            max_magnitude(
                max_magnitude(magnitude(1), magnitude(2)),
                max_magnitude(magnitude(3), magnitude(4)),
            )
        } else {
            0.
        };
        let bound = power_bound(m, width);
        if det.abs() > bound {
            return certified_sign(det);
        }
        recover_power::<WEIGHTED>(p, weights, ids)
    }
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

    fn check_walk_faces(p: &[Point], ids: [u32; 5]) {
        let plain = Filters::<false>::new(p, &[]);
        let weights = vec![0.; p.len()];
        let weighted = Filters::<true>::new(p, &weights);
        let [a, b, c, d, q] = ids;
        let sites = [a, b, c, d];
        let negative = crate::mesh::FACE.map(|face| {
            let [i, j, k] = face.map(|slot| p[sites[slot] as usize]);
            sign(exact_volume([i, j, k, p[q as usize]])) == Ordering::Less
        });
        for entry in 0..=4 {
            let expected = (0..4).find(|&k| k != entry && negative[k]);
            assert_eq!(plain.exit_face(sites, q, entry), expected);
            assert_eq!(weighted.exit_face(sites, q, entry), expected);
        }
    }

    #[test]
    fn first_exit_matches_exact_faces_under_cancellation_and_permutation() {
        // The query is on, just above or just below the opposite face.
        // A large unused point forces a loose mesh bound on the same inputs.
        let e = f64::EPSILON;
        for t in [0.5f64.next_down(), 0.5, 0.5f64.next_up(), -1., 2.] {
            let p = [
                [0.; 3],
                [1., 0., 0.],
                [0., 1., 0.],
                [0., 0., 1.],
                [0.25, 0.25, t],
                [2f64.powi(100); 3],
            ];
            for n in [5, 6] {
                for a in 0..4 {
                    for b in 0..4 {
                        for c in 0..4 {
                            if a != b && b != c && a != c {
                                check_walk_faces(&p[..n], [a, b, c, 6 - a - b - c, 4]);
                            }
                        }
                    }
                }
            }
        }
        let p = [
            [1., 1. + e, 0.],
            [1. - e, 1., 0.],
            [0., 0., 1.],
            [0., 1., 0.],
            [0., -0., 0.],
        ];
        check_walk_faces(&p, [0, 1, 2, 3, 4]);
        check_walk_faces(&p, [1, 0, 2, 3, 4]);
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
            check_walk_faces(&p, ids);
            let points = ids.map(|i| p[i as usize]);
            let weights = ids.map(|i| w[i as usize]);
            let [a, b, c, d, _] = ids;
            let [x, y, z, v, _] = points;
            let expected = sign(exact_volume([x, y, z, v]));
            assert_eq!(orient(&p, [a, b, c, d]), expected);
            assert_eq!(
                Filters::<false>::new(&p, &[]).orient([a, b, c, d]),
                expected
            );
            assert_eq!(
                Filters::<false>::new(&p, &[]).power(ids),
                exact_power(points, [0.; 5])
            );
            assert_eq!(
                Filters::<true>::new(&p, &w).power(ids),
                exact_power(points, weights)
            );
            ids.rotate_left(1);
        }
    }

    #[test]
    fn mesh_limits_dominate_local_bounds_even_at_the_range_endpoints() {
        let tiny = 2f64.powi(-100);
        let huge = 2f64.powi(100);
        for scale in [tiny, 1., huge] {
            let p = [
                [0., -0., scale],
                [scale, 0., 0.],
                [-scale, scale, 0.],
                [0., -scale, 0.],
                [0., 0., -scale],
            ];
            let w = [-scale, scale, 0., -0., scale];
            let plain = Filters::<false>::new(&p, &[]);
            let weighted = Filters::<true>::new(&p, &w);
            let width = 2. * scale;
            assert_eq!(weighted.volume_limit, volume_error(width, width, width));
            assert_eq!(plain.volume_limit, weighted.volume_limit);
            assert_eq!(weighted.power_limit, power_bound(width, width));
            assert_eq!(plain.power_limit, power_bound(width, 0.));
            assert!(weighted.power_limit.is_normal() && plain.power_limit.is_normal());
            let mut ids = [0, 1, 2, 3, 4];
            for _ in 0..5 {
                let [a, b, c, d, _] = ids;
                let pts = ids.map(|i| p[i as usize]);
                let [x, y, z, v, _] = pts;
                assert!(volume_bound([x, y, z, v]).1 <= weighted.volume_limit);
                let m = pts.iter().map(|&u| span(sub(u, x))).fold(0., f64::max);
                let dw = w
                    .iter()
                    .map(|t| (t - w[a as usize]).abs())
                    .fold(0., f64::max);
                assert!(power_bound(m, dw) <= weighted.power_limit);
                assert!(power_bound(m, 0.) <= plain.power_limit);
                assert_eq!(
                    weighted.orient([a, b, c, d]),
                    sign(exact_volume([x, y, z, v]))
                );
                assert_eq!(
                    weighted.power(ids),
                    exact_power(pts, ids.map(|i| w[i as usize]))
                );
                assert_eq!(plain.power(ids), exact_power(pts, [0.; 5]));
                ids.rotate_left(1);
            }
        }
    }

    #[test]
    fn tight_and_loose_mesh_limits_give_the_same_signs() {
        // A distant unused site forces the local checks on the same tuples.
        let huge = 2f64.powi(100);
        let cut = 64. * f64::EPSILON;
        for x in [cut.next_down(), cut, cut.next_up(), -cut, 0.] {
            let p = [
                [0.; 3],
                [1., 0., 0.],
                [0., 1., 0.],
                [0., 0., x],
                [1.; 3],
                [huge; 3],
            ];
            let w = [0., 0., 0., 0., -x, huge];
            for n in [5, 6] {
                let f = Filters::<true>::new(&p[..n], &w[..n]);
                let sign = sign(exact_volume([p[0], p[1], p[2], p[3]]));
                assert_eq!(f.orient([0, 1, 2, 3]), sign);
                assert_eq!(
                    f.power([0, 1, 2, 3, 4]),
                    exact_power([p[0], p[1], p[2], p[3], p[4]], [0., 0., 0., 0., -x])
                );
            }
        }
    }

    #[test]
    fn power_cofactors_match_exact_signs_in_every_vertex_order() {
        fn permute(ids: &mut [u32; 5], first: usize, visit: &impl Fn([u32; 5])) {
            if first == ids.len() {
                visit(*ids);
                return;
            }
            for i in first..ids.len() {
                ids.swap(i, first);
                permute(ids, first + 1, visit);
                ids.swap(i, first);
            }
        }

        // Three orthogonal edges of a rotated cube and its opposite vertex.
        // Every site plays every role, including the subtraction origin.
        for offset in [0., 2f64.powi(40)] {
            let cube = [
                [0., 0., 0.],
                [1., 2., 2.],
                [2., 1., -2.],
                [-2., 2., -1.],
                [1., 5., -1.],
            ]
            .map(|r| r.map(|a| a + offset));
            let x = cube[4][0];
            for value in [x.next_down(), x, x.next_up(), x + 0.25] {
                let mut points = cube;
                points[4][0] = value;
                let plain = Filters::<false>::new(&points, &[]);
                let w = [0., 0., 0., 0., 2f64.powi(-80)];
                let weighted = Filters::<true>::new(&points, &w);
                permute(&mut [0, 1, 2, 3, 4], 0, &|ids| {
                    let ordered = ids.map(|i| points[i as usize]);
                    assert_eq!(plain.power(ids), exact_power(ordered, [0.; 5]));
                    assert_eq!(
                        weighted.power(ids),
                        exact_power(ordered, ids.map(|i| w[i as usize]))
                    );
                });
            }
        }
    }

    #[test]
    fn rounded_zero_recovers_both_orientations_and_exact_flatness() {
        let e = f64::EPSILON;
        // The rounded product (1 + e) * (1 - e) is 1. The exact
        // determinant of the first four points is positive e squared.
        let p = [
            [0., -0., 0.],
            [1., 1. + e, 0.],
            [1. - e, 1., 0.],
            [0., 0., 1.],
            [2., 2., 0.],
            [2f64.powi(100); 3],
        ];
        for (ids, expected) in [
            ([0, 1, 2, 3], Ordering::Greater),
            ([0, 2, 1, 3], Ordering::Less),
            ([0, 1, 2, 4], Ordering::Equal),
        ] {
            let points = ids.map(|i| p[i as usize]);
            assert_eq!(volume_terms(points).0, 0.);
            assert_eq!(sign(exact_volume(points)), expected);
            for n in [5, 6] {
                let plain = Filters::<false>::new(&p[..n], &[]);
                let weighted = Filters::<true>::new(&p[..n], &[0.; 6][..n]);
                assert_eq!(plain.orient(ids), expected);
                assert_eq!(weighted.orient(ids), expected);
            }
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
        assert_eq!(
            Filters::<false>::new(&cube, &[]).power([0, 1, 2, 3, 4]),
            Equal
        );
        for (w, sign) in [(2f64.powi(-100), Less), (-2f64.powi(-100), Greater)] {
            assert_eq!(
                Filters::<true>::new(&cube, &[0., 0., 0., 0., w]).power([0, 1, 2, 3, 4]),
                sign
            );
        }
    }
}
