//! Test-only power filters for a disposable, instrumented constructor.
//! Every decision is checked against the integer determinant in the same order.
use super::{Filters, Point, recover_power};
use std::cmp::Ordering;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

#[derive(Clone, Copy)]
enum Mode {
    Single,
    Double,
    Mixed,
}
static MODE: OnceLock<Mode> = OnceLock::new();
static CALLS: AtomicUsize = AtomicUsize::new(0);
static RETRIES: AtomicUsize = AtomicUsize::new(0);
static TIES: AtomicUsize = AtomicUsize::new(0);

#[pyo3::pyfunction]
pub(crate) fn audit_start(mode: &str) {
    let choice = match mode {
        "single" => Mode::Single,
        "double" => Mode::Double,
        "mixed" => Mode::Mixed,
        _ => panic!("unknown audit mode"),
    };
    assert!(MODE.set(choice).is_ok());
}

#[pyo3::pyfunction]
pub(crate) fn audit_counts() -> (usize, usize, usize) {
    (
        CALLS.load(Relaxed),
        RETRIES.load(Relaxed),
        TIES.load(Relaxed),
    )
}

pub(super) fn checked<const W: bool>(f: &Filters<W>, ids: [u32; 5]) -> Ordering {
    let mode = *MODE
        .get()
        .expect("select a power filter before triangulation");
    let exact = recover_power::<W>(f.p, f.w, ids);
    CALLS.fetch_add(1, Relaxed);
    if exact == Ordering::Equal {
        TIES.fetch_add(1, Relaxed);
    }
    let sign = match mode {
        Mode::Double => f.double_power(ids),
        Mode::Single | Mode::Mixed => first_pass::<W>(f.p, f.w, ids, mode).unwrap_or_else(|| {
            RETRIES.fetch_add(1, Relaxed);
            match mode {
                Mode::Single => exact,
                Mode::Mixed => f.double_power(ids),
                Mode::Double => unreachable!(),
            }
        }),
    };
    assert_eq!(sign, exact, "power disagreement for {ids:?}");
    sign
}

// Widened binary32 inputs are exact in the existing binary64 ABI.
// Reject any accidental change in the data before a single-precision test.
fn difference(a: f64, b: f64, mode: Mode) -> f32 {
    match mode {
        Mode::Single => {
            assert_eq!(f64::from(a as f32), a);
            assert_eq!(f64::from(b as f32), b);
            a as f32 - b as f32
        }
        Mode::Mixed => (a - b) as f32,
        Mode::Double => unreachable!(),
    }
}

type Vector = [f32; 3];
fn dot(u: Vector, v: Vector) -> f32 {
    u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
}
fn cross(u: Vector, v: Vector) -> Vector {
    [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]
}

// Same two cross products, guarded range and local threshold as power.h.
fn first_pass<const W: bool>(
    p: &[Point],
    weights: &[f64],
    [a, b, c, d, q]: [u32; 5],
    mode: Mode,
) -> Option<Ordering> {
    let origin = p[a as usize];
    let vectors = [b, c, d, q]
        .map(|i| std::array::from_fn(|k| difference(p[i as usize][k], origin[k], mode)));
    let m = vectors
        .iter()
        .flatten()
        .map(|v| f32::abs(*v))
        .fold(0., f32::max);
    let delta = if W {
        [b, c, d, q].map(|i| difference(weights[a as usize], weights[i as usize], mode))
    } else {
        [0.; 4]
    };
    let width = delta.into_iter().map(f32::abs).fold(0., f32::max);
    if !(0.0009765625..=1024.).contains(&m) || width > 1048576. {
        return None;
    }
    let limit = (512. * f32::EPSILON) * m * m * m * (3. * m * m + width);
    let [x, y, z, v] = vectors;
    let [dx, dy, dz, dv] = delta;
    let yz = cross(y, z);
    let xv = cross(x, v);
    let det = (dot(x, yz) * (dot(v, v) + dv) - dot(v, yz) * (dot(x, x) + dx))
        + (dot(y, xv) * (dot(z, z) + dz) - dot(z, xv) * (dot(y, y) + dy));
    (det.abs() > limit).then(|| det.total_cmp(&0.))
}
