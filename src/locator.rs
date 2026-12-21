//! Reusable interior point location on the finite tetrahedra.
use crate::mesh::FACE;
use crate::predicates::{exact_volume, volume_bound};
use crate::{Error, Point, Result, validate_values};
use num_traits::ToPrimitive;
use rayon::prelude::*;
use std::collections::HashSet;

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

/// Closed-cell incidences in the locator's original tetrahedron row numbering.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Incidences {
    pub offsets: Vec<i64>,
    pub cells: Vec<i32>,
    pub zero_masks: Vec<u8>,
    pub status: Vec<LocationStatus>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum LocationStatus {
    Outside = 0,
    Interior = 1,
    HullBoundary = 2,
}

struct Contained {
    weights: [f64; 4],
    zeros: u8,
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

    /// Query every closed tetrahedron containing each supplied binary64 point.
    /// The mesh must be conforming. Bit k identifies exact zero subvolume
    /// opposite vertex k in this cell's original oriented row.
    pub fn locate_incident(&self, queries: &[Point]) -> Result<Incidences> {
        validate_values(queries.iter().flatten())?;
        let mut out = Incidences::default();
        out.offsets.push(0);
        let mut seen = HashSet::new();
        for &query in queries {
            let status = self.append_incident(query, &mut seen, &mut out)?;
            out.status.push(status);
            out.offsets.push(out.cells.len() as i64);
        }
        Ok(out)
    }

    fn append_incident(
        &self,
        query: Point,
        seen: &mut HashSet<usize>,
        out: &mut Incidences,
    ) -> Result<LocationStatus> {
        let Some((row, hit)) = self.find_cell::<false>(query) else {
            return Ok(LocationStatus::Outside);
        };
        let mut cursor = out.cells.len();
        out.cells.push(row as i32);
        out.zero_masks.push(hit.zeros);
        if hit.zeros == 0 {
            return Ok(LocationStatus::Interior);
        }
        seen.clear();
        seen.insert(row);
        let mut status = LocationStatus::Interior;
        while cursor < out.cells.len() {
            let row = out.cells[cursor] as usize;
            let zeros = out.zero_masks[cursor];
            cursor += 1;
            for (slot, &other) in self.neighbors[row].iter().enumerate() {
                if zeros & (1 << slot) == 0 {
                    continue;
                }
                if other < 0 {
                    status = LocationStatus::HullBoundary;
                } else if seen.insert(other as usize) {
                    let hit = self.classify::<false>(other as usize, query).map_err(|_| {
                        Error::Inconsistent("zero face connects to a nonincident tetrahedron")
                    })?;
                    out.cells.push(other);
                    out.zero_masks.push(hit.zeros);
                }
            }
        }
        Ok(status)
    }

    fn find(&self, q: Point) -> Hit {
        self.find_cell::<true>(q)
            .map_or(OUTSIDE, |(row, hit)| (self.cells[row], hit.weights))
    }

    fn find_cell<const WEIGHTS: bool>(&self, q: Point) -> Option<(usize, Contained)> {
        // Identical initial cell and face order across calls and thread counts.
        let mut row = 0;
        for _ in 0..self.cells.len().min(crate::MAX_WALK_STEPS) {
            match self.classify::<WEIGHTS>(row, q) {
                Ok(hit) => return Some((row, hit)),
                Err(k) => {
                    let other = self.neighbors[row][k];
                    if other < 0 {
                        return None;
                    }
                    row = other as usize;
                }
            }
        }
        // A walk limit is not evidence that a query lies outside the hull.
        for row in 0..self.cells.len() {
            if let Ok(hit) = self.classify::<WEIGHTS>(row, q) {
                return Some((row, hit));
            }
        }
        None
    }

    // A negative signed subvolume identifies an exit face. Inside the
    // cell, the four subvolumes sum to the volume and give the affine map.
    fn classify<const WEIGHTS: bool>(
        &self,
        row: usize,
        q: Point,
    ) -> std::result::Result<Contained, usize> {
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
                return exact_volumes::<WEIGHTS>(sites, q);
            }
            max_bound = max_bound.max(bound);
            volumes[k] = value;
        }
        let mut weights = [0.; 4];
        if WEIGHTS {
            let total = volumes.iter().sum::<f64>();
            if max_bound > total * 1e-13 {
                return exact_volumes::<WEIGHTS>(sites, q);
            }
            weights = volumes.map(|v| v / total);
        }
        Ok(Contained { weights, zeros: 0 })
    }
}

#[cold]
fn exact_volumes<const WEIGHTS: bool>(
    sites: [Point; 4],
    q: Point,
) -> std::result::Result<Contained, usize> {
    use num_bigint::Sign;
    if !WEIGHTS && let Some(slot) = sites.iter().position(|&site| site == q) {
        // At an original vertex exactly the other three subvolumes vanish.
        return Ok(Contained {
            weights: [0.; 4],
            zeros: 0b1111 ^ (1 << slot),
        });
    }
    let mut volumes = [0.; 4];
    let mut zeros = 0;
    for (k, [a, b, c]) in FACE.into_iter().enumerate() {
        let v = exact_volume([sites[a], sites[b], sites[c], q]);
        match v.sign() {
            Sign::Minus => return Err(k),
            Sign::NoSign => zeros |= 1 << k,
            Sign::Plus => {
                if WEIGHTS {
                    // The scaled exact determinant fits in 765 bits.
                    volumes[k] = v.to_f64().unwrap();
                }
            }
        }
    }
    let mut weights = [0.; 4];
    if WEIGHTS {
        let total = volumes.iter().sum::<f64>();
        weights = volumes.map(|v| v / total);
    }
    Ok(Contained { weights, zeros })
}
