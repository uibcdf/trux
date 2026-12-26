//! Output requests are independent of the choice of geometric predicates.
use crate::{Edges, Error, FaceLabel, Faces, Locator, Point, Result, mesh, validate};
use rayon::ThreadPoolBuilder;

/// Combine flags with |. The canonical layout is reserved for REGULAR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Outputs(u16);

impl Outputs {
    pub const SIMPLICES: Self = Self(1);
    pub const NEIGHBORS: Self = Self(1 << 1);
    pub const NEIGHBOR_SLOTS: Self = Self(1 << 2);
    pub const FACES: Self = Self(1 << 3);
    pub const EDGES: Self = Self(1 << 4);
    pub const BOUNDARY_FACES: Self = Self(1 << 5);
    pub const HIDDEN: Self = Self(1 << 6);
    pub const LOCATOR: Self = Self(1 << 7);
    const CANONICAL: Self = Self(1 << 8);
    /// Final ordinary face labels aligned with the implied face table.
    pub const FACE_LABELS: Self = Self(1 << 9);

    pub const MINIMAL: Self = Self::SIMPLICES;
    pub const CONNECTIVITY: Self =
        Self(Self::SIMPLICES.0 | Self::NEIGHBORS.0 | Self::NEIGHBOR_SLOTS.0);
    pub const TOPOLOGY: Self = Self(Self::CONNECTIVITY.0 | Self::FACES.0 | Self::EDGES.0);
    pub const REGULAR: Self = Self(Self::CANONICAL.0 | Self::SIMPLICES.0 | Self::HIDDEN.0);
    pub const INTERPOLATION: Self = Self::LOCATOR;

    pub(crate) fn has(self, flag: Self) -> bool {
        self.0 & flag.0 != 0
    }

    #[cfg(feature = "python")]
    pub(crate) fn mask(self) -> u16 {
        self.0
    }

    #[cfg(feature = "python")]
    pub(crate) fn from_mask(mask: u16) -> Result<Self> {
        let known = (Self::FACE_LABELS.0 << 1) - 1;
        if mask == 0
            || mask & !known != 0
            || (mask & Self::CANONICAL.0 != 0 && mask != Self::REGULAR.0)
        {
            return Err(Error::Invalid("invalid output mask"));
        }
        Ok(Self(mask))
    }
}

impl std::ops::BitOr for Outputs {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

/// Only requested buffers are returned. Simplices are oriented unless
/// using REGULAR, in which case both sites and rows are sorted.
#[derive(Debug, Default)]
pub struct Triangulation {
    pub simplices: Option<Vec<[i32; 4]>>,
    pub neighbors: Option<Vec<[i32; 4]>>,
    pub neighbor_slots: Option<Vec<[i8; 4]>>,
    pub faces: Option<Faces>,
    /// One label per row of the unique face table, if requested.
    pub face_labels: Option<Vec<FaceLabel>>,
    pub edges: Option<Edges>,
    pub boundary_faces: Option<Vec<[i32; 3]>>,
    pub hidden: Option<Vec<i32>>,
    pub locator: Option<Locator>,
}

fn check_threads(threads: usize) -> Result<()> {
    if threads == 0
        || threads > rayon::max_num_threads()
        || (threads > 1 && threads > std::thread::available_parallelism().map_or(1, usize::from))
    {
        return Err(Error::Invalid("invalid CPU thread budget"));
    }
    Ok(())
}

/// Construct two independent meshes concurrently. The caller handles
/// the first mesh while one scoped worker handles the second. Each uses
/// the serial kernel and owns its scratch space, including exact recovery.
/// Results and error precedence follow input order. No partial result
/// escapes, and any locators returned use a single thread for queries.
pub fn triangulate_pair(
    points: [&[Point]; 2],
    weights: Option<[&[f64]; 2]>,
    outputs: Outputs,
) -> Result<[Triangulation; 2]> {
    check_threads(2)?;
    let run = |i: usize| triangulate(points[i], weights.map(|w| w[i]), outputs, 1);
    std::thread::scope(|scope| {
        let worker = std::thread::Builder::new()
            .spawn_scoped(scope, || run(1))
            .map_err(|_| Error::Limit("could not start second CPU worker"))?;
        let first = run(0);
        // Join on both success and error before releasing borrowed buffers.
        let second = worker
            .join()
            .map_err(|_| Error::Inconsistent("second CPU worker failed"));
        Ok([first?, second??])
    })
}

/// Run the ordinary (None) or regular (Some) constructor on borrowed slices.
/// A bounded local worker pool can assist partitioning and output preparation.
/// Insertion itself is serial.
pub fn triangulate(
    points: &[Point],
    weights: Option<&[f64]>,
    outputs: Outputs,
    threads: usize,
) -> Result<Triangulation> {
    execute::<false, false>(points, weights, outputs, threads, None)
}

/// A dedicated two-worker constructor for one mesh. The ordered
/// insertion lane overlaps bounded blocks of orientation checks.
/// All checks must pass before any output can be emitted.
pub fn triangulate_dual(
    points: &[Point],
    weights: Option<&[f64]>,
    outputs: Outputs,
) -> Result<Triangulation> {
    execute::<true, false>(points, weights, outputs, 2, None)
}

/// Experimental: insert independent spatial regions concurrently on
/// two or four workers. The canonical regular layout is unchanged.
/// Oriented cells, local IDs and tie handling can depend on the order.
pub fn triangulate_spatial(
    points: &[Point],
    weights: Option<&[f64]>,
    outputs: Outputs,
    threads: usize,
) -> Result<Triangulation> {
    execute::<false, true>(points, weights, outputs, threads, None)
}

/// CPU policy for a single ordinary mesh with symbolic tie resolution.
#[derive(Clone, Copy, Debug)]
pub enum Execution {
    Cpu(usize),
    Dual,
    Spatial(usize),
}

/// Resolve exact ordinary ties by lexicographic coordinates or stable
/// unique keys. The sorted events include intermediate predicate tests.
pub fn triangulate_symbolic(
    points: &[Point],
    keys: Option<&[u64]>,
    outputs: Outputs,
    execution: Execution,
) -> Result<(Triangulation, Vec<crate::TieEvent>)> {
    let log = crate::ties::TieLog {
        keys,
        ..Default::default()
    };
    let result = match execution {
        Execution::Cpu(n) => execute::<false, false>(points, None, outputs, n, Some(&log)),
        Execution::Dual => execute::<true, false>(points, None, outputs, 2, Some(&log)),
        Execution::Spatial(n) => execute::<false, true>(points, None, outputs, n, Some(&log)),
    }?;
    let mut events = log
        .events
        .into_inner()
        .map_err(|_| Error::Inconsistent("tie log lock"))?;
    events.sort_unstable();
    Ok((result, events))
}

fn execute<const BATCH: bool, const SPATIAL: bool>(
    points: &[Point],
    weights: Option<&[f64]>,
    outputs: Outputs,
    threads: usize,
    ties: Option<&crate::ties::TieLog<'_>>,
) -> Result<Triangulation> {
    if SPATIAL && !matches!(threads, 2 | 4) {
        return Err(Error::Invalid("cpu_spatial requires threads=2 or 4"));
    }
    if outputs.has(Outputs::CANONICAL) && (outputs != Outputs::REGULAR || weights.is_none()) {
        return Err(Error::Invalid(
            "regular requires weights and a canonical layout without adjacency",
        ));
    }
    if outputs.has(Outputs::FACE_LABELS) && weights.is_some() {
        return Err(Error::Invalid("face_labels requires ordinary Delaunay"));
    }
    if weights.is_some_and(|w| w.len() != points.len()) {
        return Err(Error::Invalid("expected one weight per site"));
    }
    check_threads(threads)?;
    validate(points, weights.unwrap_or_default())?;
    if let Some(keys) = ties.and_then(|log| log.keys) {
        let mut seen = std::collections::HashSet::with_capacity(points.len());
        if keys.len() != points.len() || !keys.iter().all(|k| seen.insert(*k)) {
            return Err(Error::Invalid("expected one unique key per site"));
        }
    }
    let run = || {
        let mesh = match weights {
            None => mesh::build::<false, BATCH, SPATIAL>(points, &[], threads > 1, ties)?,
            Some(w) => mesh::build::<true, BATCH, SPATIAL>(points, w, threads > 1, None)?,
        };
        mesh.emit(points, weights.is_some(), outputs, threads)
    };
    if threads == 1 {
        return run();
    }
    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|_| Error::Limit("could not create CPU worker pool"))?;
    let mut result = pool.install(run)?;
    if let Some(locator) = &mut result.locator {
        locator.pool = Some(pool);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    const POINTS: [Point; 5] = [[0.; 3], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [0.25; 3]];

    #[test]
    fn paired_results_and_errors_follow_input_order() {
        if std::thread::available_parallelism().map_or(1, usize::from) < 2 {
            assert!(matches!(
                triangulate_pair([&POINTS, &POINTS], None, Outputs::MINIMAL),
                Err(Error::Invalid("invalid CPU thread budget"))
            ));
            return;
        }
        let pair = triangulate_pair([&POINTS, &POINTS[..4]], None, Outputs::TOPOLOGY).unwrap();
        assert_eq!(pair[0].simplices.as_ref().unwrap().len(), 4);
        assert_eq!(pair[1].simplices.as_ref().unwrap().len(), 1);
        let duplicate = [[0.; 3]; 4];
        let invalid = triangulate_pair([&duplicate, &POINTS[..3]], None, Outputs::MINIMAL);
        assert!(matches!(invalid, Err(Error::Duplicate([0, 1]))));
        let invalid = triangulate_pair([&POINTS, &duplicate], None, Outputs::MINIMAL);
        assert!(matches!(invalid, Err(Error::Duplicate([0, 1]))));
    }

    #[test]
    fn selected_outputs_are_materialized_independently() {
        let mesh = triangulate(
            &POINTS,
            None,
            Outputs::BOUNDARY_FACES | Outputs::NEIGHBOR_SLOTS,
            1,
        )
        .unwrap();
        assert!(mesh.simplices.is_none() && mesh.faces.is_none() && mesh.edges.is_none());
        assert!(mesh.neighbors.is_none() && mesh.hidden.is_none() && mesh.locator.is_none());
        assert_eq!(mesh.boundary_faces.unwrap().len(), 4);
        assert_eq!(mesh.neighbor_slots.unwrap().len(), 4);
    }

    #[test]
    fn weighted_topology_preserves_hidden_site_mapping() {
        let mesh = triangulate(
            &POINTS,
            Some(&[5., 5., 5., 5., 0.]),
            Outputs::TOPOLOGY | Outputs::HIDDEN,
            1,
        )
        .unwrap();
        assert_eq!(mesh.neighbors.unwrap(), [[-1; 4]]);
        assert_eq!(mesh.hidden.unwrap(), [4]);
        assert_eq!(mesh.faces.unwrap().vertices.len(), 4);
    }

    #[test]
    fn locator_returns_source_indices_without_exporting_internal_cells() {
        let mesh = triangulate(&POINTS[..4], None, Outputs::INTERPOLATION, 1).unwrap();
        assert!(mesh.simplices.is_none() && mesh.neighbors.is_none());
        let locator = mesh.locator.unwrap();
        assert_eq!(locator.nbytes(), 4 * 24 + 32);
        let hits = locator.locate(&[[0.25; 3], [2.; 3]]).unwrap();
        assert_eq!(hits.weights, [[0.25; 4], [0.; 4]]);
        assert_eq!(hits.indices[1], [-1; 4]);
    }

    #[test]
    fn reject_ambiguous_layout_and_invalid_worker_budget() {
        assert!(triangulate(&POINTS, None, Outputs::MINIMAL, 0).is_err());
        assert!(triangulate(&POINTS, None, Outputs::REGULAR, 1).is_err());
        assert!(
            triangulate(
                &POINTS,
                Some(&[0.; 5]),
                Outputs::REGULAR | Outputs::NEIGHBORS,
                1
            )
            .is_err()
        );
    }
}
