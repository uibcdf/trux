//! Incremental tetrahedral meshes for prepared 3D sites. Coordinates share
//! one length unit, weights use its square, and output indices are unitless.
#![forbid(unsafe_code)]
mod lattice_index;
mod lattice_power;
mod locator;
mod mesh;
mod projective;
mod ratio_gcd;
mod request;
mod ties;
pub use lattice_index::LatticeBoxIndex;
pub use lattice_power::{FixedPower, FixedPowerRow, fixed_shifted_power_row};
pub use lattice_power::{ShiftedPowerRow, shifted_power_row};
pub use locator::{Incidences, LocationStatus, Locations, Locator};
pub use projective::normalize_homogeneous;
pub use request::{Execution, triangulate_symbolic};
pub use request::{
    Outputs, Triangulation, triangulate, triangulate_dual, triangulate_pair, triangulate_spatial,
};
pub use ties::{MAX_TIE_EVENTS, TieEvent};
mod predicates;
#[cfg(feature = "python")]
mod python;

use std::collections::HashSet;

pub type Point = [f64; 3];
pub const MAX_SITES: usize = 40_000;
pub const MAX_CELLS: usize = 600_000;
pub const MAX_WALK_STEPS: usize = 4096;

pub const fn supports_site_count(count: usize) -> bool {
    count >= 4 && count <= MAX_SITES
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Invalid(&'static str),
    Duplicate([u32; 2]),
    PowerTie([u32; 5]),
    Rank([u32; 4]),
    FlatCavity([u32; 4]),
    SiteLimit,
    Degenerate(&'static str),
    Limit(&'static str),
    Inconsistent(&'static str),
}

impl Error {
    pub fn category(&self) -> &'static str {
        match self {
            Self::Invalid(_) => "invalid_input",
            Self::Duplicate(_) => "duplicate_input",
            Self::PowerTie(_) | Self::FlatCavity(_) | Self::Degenerate(_) => "degeneracy",
            Self::Rank(_) => "rank_failure",
            Self::SiteLimit | Self::Limit(_) => "capacity_limit",
            Self::Inconsistent(_) => "internal_inconsistency",
        }
    }

    pub fn code(&self) -> &'static str {
        match self {
            Self::Duplicate(_) => "duplicate_position",
            Self::PowerTie(_) => "exact_power_tie",
            Self::Rank(_) => "no_spatial_seed",
            Self::FlatCavity(_) => "invalid_cavity_orientation",
            Self::SiteLimit => "site_limit",
            _ => self.category(),
        }
    }

    pub fn site_indices(&self) -> &[u32] {
        match self {
            Self::Duplicate(ids) => ids,
            Self::PowerTie(ids) => ids,
            Self::Rank(ids) | Self::FlatCavity(ids) => ids,
            _ => &[],
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Duplicate(_) => f.write_str("duplicate position"),
            Self::PowerTie(_) => f.write_str("exact power tie"),
            Self::Rank(_) => f.write_str("no spatial seed"),
            Self::FlatCavity(_) => f.write_str("flat or inverted cavity"),
            Self::SiteLimit => f.write_str("expected 4 to 40000 sites"),
            Self::Invalid(msg)
            | Self::Degenerate(msg)
            | Self::Limit(msg)
            | Self::Inconsistent(msg) => f.write_str(msg),
        }
    }
}
impl std::error::Error for Error {}

type Result<T> = std::result::Result<T, Error>;

/// Choose additional topology tables independently.
#[derive(Clone, Copy, Default)]
pub struct Tables {
    pub faces: bool,
    pub edges: bool,
}

/// Positive orientation. Slot k is opposite vertex k, with -1 at the hull.
#[derive(Debug, PartialEq)]
pub struct Delaunay {
    pub oriented_simplices: Vec<[i32; 4]>,
    pub neighbors: Vec<[i32; 4]>,
    pub neighbor_slots: Vec<[i8; 4]>,
    pub faces: Option<Faces>,
    pub edges: Option<Edges>,
}

/// Each sorted triple occurs once, in first-appearance order.
/// Face IDs start at one. All site and cell indices start at zero.
#[derive(Debug, PartialEq)]
pub struct Faces {
    pub vertices: Vec<[i32; 3]>,
    pub ids: Vec<[i32; 4]>,
}

/// Class of a final unique face of an ordinary Delaunay mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FaceLabel {
    Intrinsic = 0,
    Cospherical = 1,
    Hull = 2,
}

/// Unique pairs and one-based IDs in lexicographic local pair order
/// on each tetrahedron's *sorted* vertices, as used by DFND.
#[derive(Debug, PartialEq)]
pub struct Edges {
    pub vertices: Vec<[i32; 2]>,
    pub ids: Vec<[i32; 6]>,
}

/// Lexicographically sorted cells with sorted sites and omitted input rows.
#[derive(Debug, PartialEq)]
pub struct Regular {
    pub simplices: Vec<[i32; 4]>,
    pub hidden: Vec<i32>,
}

fn validate_values<'a>(mut values: impl Iterator<Item = &'a f64>) -> Result<()> {
    let lo = 2f64.powi(-100);
    let hi = 2f64.powi(100);
    if values.any(|&x| x != 0.0 && !(lo..=hi).contains(&x.abs())) {
        return Err(Error::Invalid(
            "expected finite data with nonzero magnitudes in [2^-100, 2^100]",
        ));
    }
    Ok(())
}

fn validate(points: &[Point], weights: &[f64]) -> Result<()> {
    if points.len() > MAX_SITES {
        return Err(Error::SiteLimit);
    }
    if points.len() < 4 {
        return Err(Error::Invalid("expected 4 to 40000 sites"));
    }
    validate_values(points.iter().flatten().chain(weights))?;
    let mut seen = HashSet::with_capacity(points.len());
    for (i, point) in points.iter().enumerate() {
        if !seen.insert(point.map(|v| if v == 0.0 { 0 } else { v.to_bits() })) {
            // Keep the successful path's compact set. Retrieve the
            // first matching input index only on an actual duplicate.
            let first = points[..i].iter().position(|p| p == point).unwrap();
            return Err(Error::Duplicate([first as u32, i as u32]));
        }
    }
    Ok(())
}

/// Ordinary 3D Delaunay. Request face and edge tables only when needed.
/// Coincident, flat or ambiguous inputs can be rejected without a partial result.
pub fn delaunay(points: &[Point], tables: Tables) -> Result<Delaunay> {
    let mut outputs = Outputs::CONNECTIVITY;
    if tables.faces {
        outputs = outputs | Outputs::FACES;
    }
    if tables.edges {
        outputs = outputs | Outputs::EDGES;
    }
    let mesh = triangulate(points, None, outputs, 1)?;
    Ok(Delaunay {
        oriented_simplices: mesh.simplices.unwrap(),
        neighbors: mesh.neighbors.unwrap(),
        neighbor_slots: mesh.neighbor_slots.unwrap(),
        faces: mesh.faces,
        edges: mesh.edges,
    })
}

/// Regular 3D triangulation for power distance |x-p_i|² - w_i.
/// Weights must be aligned with the input and already in squared units.
pub fn regular(points: &[Point], weights: &[f64]) -> Result<Regular> {
    let mesh = triangulate(points, Some(weights), Outputs::REGULAR, 1)?;
    Ok(Regular {
        simplices: mesh.simplices.unwrap(),
        hidden: mesh.hidden.unwrap(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    const CENTERS: [Point; 5] = [[0.; 3], [6., 0., 0.], [0., 6., 0.], [0., 0., 6.], [1.; 3]];

    #[test]
    fn face_and_edge_indices_are_local_to_one_mesh() {
        let mesh = delaunay(
            &CENTERS,
            Tables {
                faces: true,
                edges: true,
            },
        )
        .unwrap();
        assert_eq!(mesh.oriented_simplices.len(), 4);
        let faces = mesh.faces.unwrap();
        assert_eq!(faces.vertices.len(), 10);
        assert_eq!(mesh.edges.unwrap().vertices.len(), 10);
        for (row, peers) in mesh.neighbors.iter().enumerate() {
            for (slot, &peer) in peers.iter().enumerate() {
                let opposite = mesh.neighbor_slots[row][slot];
                if peer < 0 {
                    assert_eq!(opposite, -1);
                } else {
                    let (j, k) = (peer as usize, opposite as usize);
                    assert_eq!(mesh.neighbors[j][k], row as i32);
                    assert_eq!(mesh.neighbor_slots[j][k], slot as i8);
                    assert_eq!(faces.ids[j][k], faces.ids[row][slot]);
                }
            }
        }
    }

    #[test]
    fn weighted_sites_can_disappear() {
        let mesh = regular(&CENTERS, &[100., 100., 100., 100., 0.]).unwrap();
        assert_eq!(mesh.simplices, [[0, 1, 2, 3]]);
        assert_eq!(mesh.hidden, [4]);
        let equal = regular(&CENTERS, &[3.; 5]).unwrap();
        assert_eq!(equal.simplices.len(), 4);
        assert!(equal.hidden.is_empty());
    }

    #[test]
    fn reject_invalid_inputs_before_insertion() {
        assert!(matches!(regular(&CENTERS, &[]), Err(Error::Invalid(_))));
        assert!(matches!(
            delaunay(&[[0.; 3]; 4], Tables::default()),
            Err(Error::Duplicate([0, 1]))
        ));
        assert!(matches!(
            regular(&CENTERS, &[f64::NAN; 5]),
            Err(Error::Invalid(_))
        ));
    }
}
