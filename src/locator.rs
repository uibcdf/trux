//! Reusable interior point location on the finite tetrahedra.
use crate::mesh::FACE;
use crate::predicates::{exact_volume, volume_bound};
use crate::{Point, Result, validate_values};
use num_traits::ToPrimitive;
use rayon::prelude::*;

#[derive(Debug)]
pub struct Locator {
    points: Vec<Point>,
    cells: Vec<[i32; 4]>,
    neighbors: Vec<[i32; 4]>,
    pub(crate) pool: Option<rayon::ThreadPool>,
}

/// Four source rows and barycentric weights per query. An exterior point
/// has four indices of -1 and four zero coefficients.
pub struct Locations {
    pub indices: Vec<[i32; 4]>,
    pub weights: Vec<[f64; 4]>,
}

type Hit = ([i32; 4], [f64; 4]);
const OUTSIDE: Hit = ([-1; 4], [0.; 4]);

impl Locator {
    pub(crate) fn new(points: &[Point], cells: Vec<[i32; 4]>, neighbors: Vec<[i32; 4]>) -> Self {
        Self {
            points: points.to_vec(),
            cells,
            neighbors,
            pool: None,
        }
    }

    /// Logical size of retained numeric geometry, excluding pool and capacity.
    pub fn nbytes(&self) -> usize {
        std::mem::size_of_val(self.points.as_slice())
            + std::mem::size_of_val(self.cells.as_slice())
            + std::mem::size_of_val(self.neighbors.as_slice())
    }

    /// Locate queries in the coordinate frame of the original mesh.
    /// The locator owns its geometry, so subsequent source edits are harmless.
    pub fn locate(&self, queries: &[Point]) -> Result<Locations> {
        validate_values(queries.iter().flatten())?;
        let (indices, weights) = match &self.pool {
            Some(pool) => pool.install(|| queries.par_iter().map(|q| self.find(*q)).unzip()),
            None => queries.iter().map(|q| self.find(*q)).unzip(),
        };
        Ok(Locations { indices, weights })
    }

    fn find(&self, q: Point) -> Hit {
        // Identical initial cell and face order across calls and thread counts.
        let mut row = 0;
        for _ in 0..self.cells.len().min(crate::MAX_WALK_STEPS) {
            match self.classify(row, q) {
                Ok(w) => return (self.cells[row], w),
                Err(k) => {
                    let other = self.neighbors[row][k];
                    if other < 0 {
                        return OUTSIDE;
                    }
                    row = other as usize;
                }
            }
        }
        // A walk limit is not evidence that a query lies outside the hull.
        for row in 0..self.cells.len() {
            if let Ok(w) = self.classify(row, q) {
                return (self.cells[row], w);
            }
        }
        OUTSIDE
    }

    // A negative signed subvolume identifies an exit face. Inside the
    // cell, the four subvolumes sum to the volume and give the affine map.
    fn classify(&self, row: usize, q: Point) -> std::result::Result<[f64; 4], usize> {
        let sites = self.cells[row].map(|v| self.points[v as usize]);
        let face = |[i, j, k]: [usize; 3]| [sites[i], sites[j], sites[k], q];
        let mut volumes = [0.; 4];
        let mut max_bound = 0.0f64;
        for (k, ids) in FACE.into_iter().enumerate() {
            let (value, bound) = volume_bound(face(ids));
            if value < -bound {
                return Err(k);
            }
            if value <= bound {
                return exact_weights(sites, q);
            }
            max_bound = max_bound.max(bound);
            volumes[k] = value;
        }
        let total = volumes.iter().sum::<f64>();
        if max_bound > total * 1e-13 {
            return exact_weights(sites, q);
        }
        Ok(volumes.map(|v| v / total))
    }
}

#[cold]
fn exact_weights(sites: [Point; 4], q: Point) -> std::result::Result<[f64; 4], usize> {
    let mut volumes = [0.; 4];
    for (k, [a, b, c]) in FACE.into_iter().enumerate() {
        let v = exact_volume([sites[a], sites[b], sites[c], q]);
        if v.sign() == num_bigint::Sign::Minus {
            return Err(k);
        }
        // Under the input bounds the scaled integer determinant fits in
        // 765 bits. Convert only after deciding its sign and exact zeros.
        volumes[k] = v.to_f64().unwrap();
    }
    let total = volumes.iter().sum::<f64>();
    Ok(volumes.map(|v| v / total))
}
