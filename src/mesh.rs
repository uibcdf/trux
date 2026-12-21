//! Direct insertion with a vertex at infinity. Derived from the TetraRex
//! experiment in OpenCASTp. See devguide/design.md for provenance.
use crate::predicates::{Filters, cross, dot, sub};
use crate::{Edges, Error::*, FaceLabel, Faces, Locator, Outputs, Point, Result, Triangulation};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

#[path = "spatial.rs"]
mod spatial;

type Face = [u32; 3];
const FAR: u32 = u32::MAX;
const LIMIT: usize = crate::MAX_CELLS;
const BLOCK: usize = 128;
const CHECKS: usize = 8192;

// For positive orientation the face normal points towards the opposite vertex.
pub(crate) const FACE: [[usize; 3]; 4] = [[1, 3, 2], [0, 2, 3], [0, 3, 1], [0, 1, 2]];

#[derive(Clone, Copy)]
struct Tet {
    sites: [u32; 4],
    // Each link encodes 4 * neighboring cell + its opposite vertex slot.
    links: [u32; 4],
}

impl Tet {
    // Finite site IDs cannot set the top bit. Defer finding the actual
    // slot until an exterior cell needs its hull visibility test.
    #[inline]
    fn exterior(&self) -> bool {
        const _: () = assert!(crate::MAX_SITES <= (1 << 31) && FAR >> 31 == 1);
        let [a, b, c, d] = self.sites;
        let exterior = (a | b | c | d) >> 31 != 0;
        #[cfg(test)]
        assert_eq!(exterior, self.sites.contains(&FAR));
        exterior
    }

    fn face(self, k: usize) -> Face {
        FACE[k].map(|i| self.sites[i])
    }

    // A link's low bits identify the face we just crossed in this cell.
    // Preserve the original push order of the three other faces.
    #[inline]
    fn forward_links(&self, entry: u32) -> [u32; 3] {
        debug_assert!(entry < 4);
        let [a, b, c, d] = self.links;
        [
            if entry == 0 { b } else { a },
            if entry <= 1 { c } else { b },
            if entry <= 2 { d } else { c },
        ]
    }
}

struct Sites<'a, const WEIGHTED: bool> {
    filters: Filters<'a, WEIGHTED>,
    ties: Option<&'a crate::ties::TieLog<'a>>,
    resolved_weighted_tie: AtomicBool,
}

impl<'a, const WEIGHTED: bool> Sites<'a, WEIGHTED> {
    fn new(p: &'a [Point], w: &'a [f64], ties: Option<&'a crate::ties::TieLog<'a>>) -> Self {
        Self {
            filters: Filters::new(p, w),
            ties,
            resolved_weighted_tie: AtomicBool::new(false),
        }
    }

    #[inline]
    fn side(&self, [a, b, c]: Face, q: u32) -> Ordering {
        self.filters.orient([a, b, c, q])
    }

    // Use the same subtraction origin throughout the flood. Moving q
    // to the front takes four swaps, preserving the determinant sign.
    // Keep the original cell and query order for tie witnesses below.
    #[inline(always)]
    fn power_sign(&self, cell: &Tet, q: u32) -> Ordering {
        let [a, b, c, d] = cell.sites;
        self.filters.power([q, a, b, c, d])
    }

    #[inline(always)]
    fn conflict(&self, cell: &Tet, q: u32) -> Result<bool> {
        match self.power_sign(cell, q) {
            Ordering::Less => Ok(true),
            Ordering::Greater => Ok(false),
            Ordering::Equal => self.tie(cell, q),
        }
    }

    #[cold]
    fn tie(&self, cell: &Tet, q: u32) -> Result<bool> {
        let [a, b, c, d] = cell.sites;
        let ids = [a, b, c, d, q];
        if WEIGHTED {
            let conflict = crate::ties::symbolic_conflict(self.filters.points(), None, ids)?;
            self.resolved_weighted_tie.store(true, Relaxed);
            Ok(conflict)
        } else {
            match self.ties {
                Some(log) => log.resolve(self.filters.points(), ids),
                None => Err(PowerTie(ids)),
            }
        }
    }

    fn check_strict_support(&self, tet: &Tet, q: u32) -> Result<()> {
        match self.power_sign(tet, q) {
            Ordering::Greater => Ok(()),
            Ordering::Equal => {
                let [a, b, c, d] = tet.sites;
                Err(PowerTie([a, b, c, d, q]))
            }
            Ordering::Less => Err(Inconsistent("invalid final weighted support")),
        }
    }

    #[inline]
    fn check_cone(&self, [a, b, c, q]: [u32; 4]) -> Result<()> {
        if self.side([a, b, c], q) == Ordering::Greater {
            Ok(())
        } else {
            Err(FlatCavity([a, b, c, q]))
        }
    }

    fn seed(&self) -> Result<[u32; 4]> {
        let p = self.filters.points();
        let farthest = |score: &dyn Fn(Point) -> f64| {
            (0..p.len())
                .map(|i| (i as u32, score(sub(p[i], p[0]))))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap()
                .0
        };
        let b = farthest(&|x| dot(x, x));
        let u = sub(p[b as usize], p[0]);
        let c = farthest(&|x| {
            let n = cross(u, x);
            dot(n, n)
        });
        let n = cross(u, sub(p[c as usize], p[0]));
        let d = farthest(&|x| dot(n, x).abs());
        let volume = self.side([0, b, c], d);
        match volume {
            Ordering::Greater => Ok([0, b, c, d]),
            Ordering::Less => Ok([0, c, b, d]),
            Ordering::Equal => Err(Rank([0, b, c, d])),
        }
    }
}

// A depth-first spatial partition keeps successive point locations local.
// IDs always refer to the original arrays, including after reordering.
fn order<const SPATIAL: bool>(ids: &mut [u32], points: &[Point], axis: usize, parallel: bool) {
    if ids.len() < 2 {
        return;
    }
    let axis = if SPATIAL && ids.len() > 24 {
        spatial::longest_axis(ids, points)
    } else {
        axis
    };
    let m = ids.len() / 2;
    ids.select_nth_unstable_by(m, |a, b| {
        points[*a as usize][axis]
            .total_cmp(&points[*b as usize][axis])
            .then(a.cmp(b))
    });
    let (left, right) = ids.split_at_mut(m);
    let next = (axis + 1) % 3;
    if parallel && m >= 512 {
        rayon::join(
            || order::<SPATIAL>(left, points, next, true),
            || order::<SPATIAL>(right, points, next, true),
        );
    } else {
        order::<SPATIAL>(left, points, next, false);
        order::<SPATIAL>(right, points, next, false);
    }
}

// Rank the vertices of one cavity locally. Adjacent oriented faces
// traverse their common edge in opposite directions. Register both
// directions before construction and consume each entry exactly once.
const WIDTH: usize = 64;
const _: () = assert!(WIDTH.is_power_of_two() && WIDTH <= 1 << 16);
struct LocalEdges {
    rank: Vec<u32>,
    generation: u32,
    pairs: Box<[u32; WIDTH * WIDTH]>,
}

impl LocalEdges {
    fn new(n: usize) -> Self {
        Self {
            rank: vec![0; n + 1],
            generation: 0,
            pairs: Box::new([FAR; WIDTH * WIDTH]),
        }
    }

    fn prepare(&mut self, boundary: &[(Face, u32)], free: &[u32], cells: usize) -> bool {
        // The upper 16 bits count cones (one per inserted site at most,
        // plus initialization). Low bits hold the rank. FAR wraps to index
        // zero and counts as one more vertex. Stale entries compare lower.
        const _: () = assert!(crate::MAX_SITES + 1 < (1 << 16));
        self.generation += 1 << 16;
        let mut next = self.generation;
        // Match cone's boundary and free-list pops, then its appended
        // slots. The free list is frozen until construction begins.
        let slots = free.iter().rev().copied().chain(cells as u32..);
        for ((face, _), id) in boundary.iter().rev().zip(slots) {
            // Consecutive calls assign ranks in face order. Keep these
            // explicit to avoid an out-of-line array map per triangle.
            let mut assign = |v: u32| {
                let rank = &mut self.rank[v.wrapping_add(1) as usize];
                let unseen = *rank < self.generation;
                *rank = if unseen { next } else { *rank };
                next += u32::from(unseen);
                // Mask only the table index. The full count below rejects
                // an overflowing triangle before any of its keys are used.
                *rank as usize & (WIDTH - 1)
            };
            let [a, b, c] = [assign(face[0]), assign(face[1]), assign(face[2])];
            if next - self.generation > WIDTH as u32 {
                // Retire this partial table before using the hash fallback.
                self.pairs.fill(FAR);
                return false;
            }
            self.pairs[b * WIDTH + c] = 4 * id;
            self.pairs[c * WIDTH + a] = 4 * id + 1;
            self.pairs[a * WIDTH + b] = 4 * id + 2;
        }
        true
    }

    #[inline(always)]
    fn neighbors(&mut self, face: Face, other: u32) -> Result<[u32; 4]> {
        let [a, b, c] = face.map(|v| self.rank[v.wrapping_add(1) as usize] as usize & (WIDTH - 1));
        let mut take = |i| std::mem::replace(&mut self.pairs[i], FAR);
        let links = [
            take(c * WIDTH + b),
            take(a * WIDTH + c),
            take(b * WIDTH + a),
            other,
        ];
        // Each face supplies three keys and consumes three. A duplicate
        // or missing directed edge must leave a lookup empty.
        if links.contains(&FAR) {
            return Err(Inconsistent("open cavity"));
        }
        Ok(links)
    }
}

// Each site is inserted once. A live cell carries the last site ID that
// tested it (or FRESH if untouched). One high bit marks a removed cell.
const REMOVED: u32 = 1 << 31;
const FRESH: u32 = REMOVED - 1;
// A spatial worker may walk through an unowned prefix cell, but
// must stop before testing or replacing it in a cavity.
const FOREIGN: u32 = FRESH - 1;
const _: () = assert!(crate::MAX_SITES <= FOREIGN as usize);

pub(crate) struct Mesh {
    cells: Vec<Tet>,
    free: Vec<u32>,
    // Pending links encode both destination cell and entry face.
    stack: Vec<u32>,
    boundary: Vec<(Face, u32)>,
    local: LocalEdges,
    edges: HashMap<[u32; 2], u32>,
    // Site IDs act as generation numbers for this insertion's flood.
    marks: Vec<u32>,
    start: u32,
    checks: Vec<[u32; 4]>,
}

impl Mesh {
    fn empty(n: usize, capacity: usize) -> Self {
        Self {
            cells: Vec::with_capacity(capacity),
            free: Vec::new(),
            stack: Vec::new(),
            boundary: Vec::new(),
            local: LocalEdges::new(n),
            edges: HashMap::new(),
            marks: Vec::with_capacity(capacity),
            start: 0,
            checks: Vec::new(),
        }
    }

    fn connect(&mut self, a: u32, b: u32) {
        self.cells[(a / 4) as usize].links[(a % 4) as usize] = b;
        self.cells[(b / 4) as usize].links[(b % 4) as usize] = a;
    }

    #[inline]
    fn collect_boundary(&mut self, first: usize) {
        // Write one candidate at a time and advance only for exposed
        // faces. An internal face is overwritten by the next candidate.
        // Bound scratch independently of cavity size and keep the order
        // used by the cone's reverse traversal and recycled slot assignment.
        const CELLS: usize = 16;
        let mut batch = [([0; 3], 0); 4 * CELLS];
        for group in self.free[first..].chunks(CELLS) {
            let mut count = 0;
            for &id in group {
                let tet = self.cells[id as usize];
                for (k, other) in tet.links.into_iter().enumerate() {
                    batch[count] = (tet.face(k), other);
                    count += usize::from(self.marks[(other / 4) as usize] & REMOVED == 0);
                }
            }
            self.boundary.extend_from_slice(&batch[..count]);
        }
    }

    // Cone each exposed face to the incoming site. Two base triangles
    // sharing an edge give exactly one pair of new opposing faces.
    fn cone<const W: bool, const BATCH: bool>(&mut self, s: &Sites<W>, q: u32) -> Result<()> {
        let dense = self
            .local
            .prepare(&self.boundary, &self.free, self.cells.len());
        if dense {
            self.finish_cone::<W, BATCH, true>(s, q)
        } else {
            self.finish_cone::<W, BATCH, false>(s, q)
        }
    }

    // Choose the table or hash path once for the entire cavity. Keep
    // orientation checks and cell allocation in the same order for both.
    fn finish_cone<const W: bool, const BATCH: bool, const DENSE: bool>(
        &mut self,
        s: &Sites<W>,
        q: u32,
    ) -> Result<()> {
        let mut pending = 0usize;
        while let Some((face, other)) = self.boundary.pop() {
            let mut tet = Tet {
                sites: [face[0], face[1], face[2], q],
                links: [FAR; 4],
            };
            if !tet.exterior() {
                if BATCH && self.checks.len() < CHECKS {
                    // Copy IDs, never cell slots. Slots can be recycled
                    // before the orientation test runs.
                    self.checks.push(tet.sites);
                } else {
                    s.check_cone(tet.sites)?;
                }
            }
            if DENSE {
                tet.links = self.local.neighbors(face, other)?;
            }
            let id = if let Some(id) = self.free.pop() {
                self.cells[id as usize] = tet;
                self.marks[id as usize] = FRESH;
                id
            } else {
                if self.cells.len() >= LIMIT {
                    return Err(Limit("cell budget"));
                }
                self.cells.push(tet);
                self.marks.push(FRESH);
                self.cells.len() as u32 - 1
            };
            if !tet.exterior() {
                self.start = id;
            }
            if DENSE {
                self.cells[(other / 4) as usize].links[(other % 4) as usize] = 4 * id + 3;
                continue;
            }
            self.connect(4 * id + 3, other);
            for k in 0..3 {
                let slot = 4 * id + k as u32;
                let found = {
                    let mut edge = [face[(k + 1) % 3], face[(k + 2) % 3]];
                    edge.sort_unstable();
                    if let Some(peer) = self.edges.remove(&edge) {
                        Some(peer)
                    } else {
                        self.edges.insert(edge, slot);
                        None
                    }
                };
                if let Some(peer) = found {
                    pending -= 1;
                    self.connect(slot, peer);
                } else {
                    pending += 1;
                }
            }
        }
        if pending != 0 {
            return Err(Inconsistent("open cavity"));
        }
        Ok(())
    }

    fn locate<const W: bool>(&self, s: &Sites<W>, q: u32) -> Result<u32> {
        let mut id = self.start;
        let mut entry = 4;
        for _ in 0..self.cells.len().min(crate::MAX_WALK_STEPS) {
            let cell = self.cells[id as usize];
            if cell.exterior() {
                return Ok(id);
            }
            let exit = s.filters.exit_face(cell.sites, q, entry);
            // Check every finite walk step in unit tests and trace builds.
            #[cfg(test)]
            assert_eq!(
                exit,
                (0..4).find(|&k| k != entry && s.side(cell.face(k), q) == Ordering::Less)
            );
            let Some(k) = exit else {
                return Ok(id);
            };
            let peer = cell.links[k];
            id = peer / 4;
            entry = (peer % 4) as usize;
        }
        Err(Limit("walk budget"))
    }

    fn insert<const W: bool, const BATCH: bool>(&mut self, s: &Sites<W>, q: u32) -> Result<()> {
        self.try_insert::<W, BATCH, false>(s, q).map(|_| ())
    }

    // Only a spatial flood can defer (false). Until cone() the only
    // mutable state is scratch, marks and the tail of the free list.
    fn try_insert<const W: bool, const BATCH: bool, const LOCAL: bool>(
        &mut self,
        s: &Sites<W>,
        q: u32,
    ) -> Result<bool> {
        let seed = self.locate(s, q)?;
        // A deferred or hidden local site creates no cone. Keep its
        // containing finite cell as the next walk hint in that case.
        if LOCAL && !self.cells[seed as usize].exterior() {
            self.start = seed;
        }
        let first = self.free.len();
        // Use slot zero as a placeholder for the seed, which has no parent.
        self.stack.push(seed * 4);
        while let Some(link) = self.stack.pop() {
            let id = link / 4;
            let index = id as usize;
            if self.marks[index] & !REMOVED == q {
                continue;
            }
            if LOCAL && self.marks[index] == FOREIGN {
                return Ok(false);
            }
            let tet = &self.cells[index];
            // For a query in a hull supporting plane, use the
            // restriction of the finite cell's lifted plane to that face.
            let conflict = if tet.exterior() {
                let k = tet
                    .sites
                    .iter()
                    .position(|&v| v == FAR)
                    .ok_or(Inconsistent("missing exterior vertex"))?;
                match s.side(tet.face(k), q) {
                    Ordering::Greater => true,
                    Ordering::Less => false,
                    Ordering::Equal => {
                        let other = (tet.links[k] / 4) as usize;
                        if LOCAL && self.marks[other] == FOREIGN {
                            return Ok(false);
                        }
                        s.conflict(&self.cells[other], q)?
                    }
                }
            } else {
                (!W && id == seed) || s.conflict(tet, q)?
            };
            if !conflict {
                self.marks[index] = q;
                continue;
            }
            self.marks[index] = q | REMOVED;
            self.free.push(id);
            // The parent is already marked and cannot be recycled until
            // the flood ends. Other paths can still revisit a marked cell.
            if id == seed {
                self.stack.push(tet.links[0]);
            }
            self.stack.extend(tet.forward_links(link % 4));
        }
        if self.free.len() == first {
            // A weighted site above the lower envelope can be hidden.
            return if W {
                Ok(true)
            } else {
                Err(Inconsistent("missing ordinary site"))
            };
        }
        self.collect_boundary(first);
        if self.boundary.is_empty() {
            return Err(Inconsistent("empty cavity boundary"));
        }
        self.cone::<W, BATCH>(s, q)?;
        Ok(true)
    }
}

pub(crate) fn build<const W: bool, const BATCH: bool, const SPATIAL: bool>(
    points: &[Point],
    weights: &[f64],
    parallel: bool,
    ties: Option<&crate::ties::TieLog<'_>>,
) -> Result<Mesh> {
    let s = Sites::<W>::new(points, weights, ties);
    let seed = s.seed()?;
    let capacity = 7 * points.len();
    let mut mesh = Mesh::empty(points.len(), capacity);
    let interior = Tet {
        sites: seed,
        links: [FAR; 4],
    };
    mesh.cells.push(interior);
    mesh.marks.push(FRESH);
    for k in 0..4 {
        let mut face = interior.face(k);
        face.swap(0, 1);
        mesh.boundary.push((face, k as u32));
    }
    mesh.cone::<W, false>(&s, FAR)?;
    let mut ids: Vec<_> = (0..points.len() as u32)
        .filter(|i| !seed.contains(i))
        .collect();
    if SPATIAL && ids.len() > 256 {
        spatial::split(&mut ids, points, rayon::current_num_threads(), 0);
    } else {
        order::<SPATIAL>(&mut ids, points, 0, parallel);
    }
    // Every schedule uses the same sparse-to-dense levels.
    let schedule = ids.iter().step_by(64).chain(
        (0..6)
            .rev()
            .flat_map(|bit| ids.iter().skip(1 << bit).step_by(2 << bit)),
    );
    if SPATIAL {
        mesh.insert_spatial(&s, &ids, schedule.copied())?;
    } else if BATCH {
        let mut ordered = Vec::with_capacity(ids.len());
        ordered.extend(schedule.copied());
        mesh.insert_blocks(&s, &ordered)?;
    } else {
        for &q in schedule {
            mesh.insert::<W, false>(&s, q)?;
        }
    }
    if W && s.resolved_weighted_tie.load(Relaxed) {
        mesh.check_final_weighted_supports(&s)?;
    }
    Ok(mesh)
}

impl Mesh {
    // Two-worker pipeline. One lane owns the mesh. The other reads
    // immutable sites and verifies every finite cone from the prior
    // block, including cells no longer present in the mesh.
    fn insert_blocks<const W: bool>(&mut self, s: &Sites<W>, schedule: &[u32]) -> Result<()> {
        let verify = |checks: &[[u32; 4]]| checks.iter().try_for_each(|&tet| s.check_cone(tet));
        self.checks.reserve(CHECKS);
        let mut pending = Vec::with_capacity(CHECKS);
        for block in schedule.chunks(BLOCK) {
            let (inserted, valid) = rayon::join(
                || block.iter().try_for_each(|&q| self.insert::<W, true>(s, q)),
                || verify(&pending),
            );
            // A failed orientation invalidates all speculative work. The
            // previous block takes precedence over later insertion errors.
            valid?;
            if let Err(error) = inserted {
                verify(&self.checks)?;
                return Err(error);
            }
            pending.clear();
            std::mem::swap(&mut self.checks, &mut pending);
        }
        verify(&pending)
    }

    fn is_finite(&self, cell: usize, tet: &Tet) -> bool {
        self.marks[cell] & REMOVED == 0 && !tet.exterior()
    }

    fn finite(&self) -> impl Iterator<Item = (usize, &Tet)> {
        self.cells
            .iter()
            .enumerate()
            .filter(|(i, t)| self.is_finite(*i, t))
    }

    // Keep reciprocal checks even when a client requests cells only.
    fn check_links(&self, cell: usize, tet: &Tet) -> Result<()> {
        for (k, link) in tet.links.into_iter().enumerate() {
            let peer = (link / 4) as usize;
            if peer >= self.cells.len()
                || self.marks[peer] & REMOVED != 0
                || self.cells[peer].links[(link % 4) as usize] != (4 * cell + k) as u32
            {
                return Err(Inconsistent("broken reciprocal link"));
            }
        }
        Ok(())
    }

    // In the conforming mesh, each non-simplicial lower support either
    // contains two adjacent tetrahedra or contains an unused site.
    // Use the represented power signs, independent of symbolic priorities.
    fn check_final_weighted_supports<const W: bool>(&self, sites: &Sites<W>) -> Result<()> {
        let mut used = vec![false; sites.filters.points().len()];
        for (cell, tet) in self.finite() {
            self.check_links(cell, tet)?;
            for site in tet.sites {
                used[site as usize] = true;
            }
            for (face, link) in tet.links.into_iter().enumerate() {
                let peer = (link / 4) as usize;
                let opposite = (link % 4) as usize;
                if peer > cell && !self.cells[peer].exterior() {
                    let peer = &self.cells[peer];
                    if triangle(tet.face(face)) != triangle(peer.face(opposite)) {
                        return Err(Inconsistent("reciprocal link joins different faces"));
                    }
                    sites.check_strict_support(tet, peer.sites[opposite])?;
                }
            }
        }
        for (site, visible) in used.into_iter().enumerate() {
            if !visible {
                let q = site as u32;
                // A tetrahedron containing the point evaluates the
                // piecewise-affine lower envelope at its coordinates.
                let tet = &self.cells[self.locate(sites, q)? as usize];
                if tet.exterior() {
                    return Err(Inconsistent("unused weighted site outside the hull"));
                }
                sites.check_strict_support(tet, q)?;
            }
        }
        Ok(())
    }

    pub(crate) fn emit(
        self,
        points: &[Point],
        weighted: bool,
        out: Outputs,
        threads: usize,
    ) -> Result<Triangulation> {
        if out == Outputs::REGULAR && threads > 1 {
            let parts = threads.min(self.cells.len() / MIN_PART_CELLS);
            if parts >= 2 {
                return self.parallel_regular(points.len(), parts);
            }
        }
        let locate = out.has(Outputs::LOCATOR);
        let need_peers = out.has(Outputs::NEIGHBORS) || locate;
        let label_faces = out.has(Outputs::FACE_LABELS);
        let need_ids = need_peers || out.has(Outputs::FACES) || label_faces;
        let canonical = out == Outputs::REGULAR;
        let mut keys = canonical.then(|| Vec::with_capacity(self.cells.len()));
        let mut rows = (!canonical && (out.has(Outputs::SIMPLICES) || locate))
            .then(|| Vec::with_capacity(self.cells.len()));
        let mut translated = need_ids.then(|| vec![-1; self.cells.len()]);
        let mut used = (!weighted || out.has(Outputs::HIDDEN)).then(|| vec![false; points.len()]);
        let mut count = 0;
        for (cell, tet) in self.finite() {
            self.check_links(cell, tet)?;
            if let Some(ids) = &mut translated {
                ids[cell] = count as i32;
            }
            if let Some(sites) = &mut used {
                for v in tet.sites {
                    sites[v as usize] = true;
                }
            }
            if let Some(keys) = &mut keys {
                keys.push(cell_key(tet.sites));
            } else if let Some(rows) = &mut rows {
                rows.push(tet.sites.map(|v| v as i32));
            }
            count += 1;
        }
        if count == 0 {
            return Err(Inconsistent("empty triangulation"));
        }
        if !weighted && used.as_ref().is_some_and(|sites| sites.contains(&false)) {
            return Err(Inconsistent("ordinary triangulation lost a site"));
        }
        let hidden = out
            .has(Outputs::HIDDEN)
            .then(|| hidden_sites(used.unwrap()));
        if let Some(mut keys) = keys {
            // Canonical output has no adjacency. Release the construction
            // buffers before allocating the final int32 rows.
            drop(self);
            if threads > 1 {
                keys.par_sort_unstable();
            } else {
                keys.sort_unstable();
            }
            return Ok(Triangulation {
                simplices: Some(keys.into_iter().map(cell_sites).collect()),
                hidden,
                ..Default::default()
            });
        }
        let mut result = Triangulation {
            simplices: rows,
            hidden,
            ..Default::default()
        };
        let mut links = || {
            if label_faces {
                self.emit_links::<true>(
                    points,
                    out,
                    count,
                    translated.as_deref(),
                    need_peers,
                    &mut result,
                )
            } else if need_ids
                || out.has(Outputs::NEIGHBOR_SLOTS)
                || out.has(Outputs::BOUNDARY_FACES)
            {
                self.emit_links::<false>(
                    points,
                    out,
                    count,
                    translated.as_deref(),
                    need_peers,
                    &mut result,
                )
            } else {
                Ok(())
            }
        };
        let edges = || {
            out.has(Outputs::EDGES).then(|| {
                edge_table(
                    self.finite().map(|(_, tet)| tet.sites.map(|v| v as i32)),
                    count,
                    points.len(),
                )
            })
        };
        let (links_result, table) = if threads > 1 && out.has(Outputs::EDGES) && need_ids {
            rayon::join(links, edges)
        } else {
            (links(), edges())
        };
        links_result?;
        result.edges = table;
        if locate {
            // Only make a second copy when the client also requests a
            // separately mutable array of the same data.
            let take_or_copy = |buffer: &mut Option<Vec<[i32; 4]>>, flag| {
                if out.has(flag) {
                    buffer.as_ref().unwrap().clone()
                } else {
                    buffer.take().unwrap()
                }
            };
            result.locator = Some(Locator::new(
                points,
                take_or_copy(&mut result.simplices, Outputs::SIMPLICES),
                take_or_copy(&mut result.neighbors, Outputs::NEIGHBORS),
            ));
        }
        Ok(result)
    }

    fn emit_links<const LABELS: bool>(
        &self,
        points: &[Point],
        out: Outputs,
        count: usize,
        translated: Option<&[i32]>,
        need_peers: bool,
        result: &mut Triangulation,
    ) -> Result<()> {
        result.neighbors = need_peers.then(|| Vec::with_capacity(count));
        result.neighbor_slots = out
            .has(Outputs::NEIGHBOR_SLOTS)
            .then(|| Vec::with_capacity(count));
        // Every live exterior cell contributes one hull face. Of the
        // 4T face incidences, only those hull faces have a single owner.
        let hull_count = self.cells.len() - self.free.len() - count;
        let face_count = count * 2 + hull_count / 2;
        result.faces = (LABELS || out.has(Outputs::FACES)).then(|| Faces {
            vertices: Vec::with_capacity(face_count),
            ids: Vec::with_capacity(count),
        });
        let mut labels = LABELS.then(|| Vec::with_capacity(face_count));
        let filter = LABELS.then(|| Filters::<false>::new(points, &[]));
        result.boundary_faces = out
            .has(Outputs::BOUNDARY_FACES)
            .then(|| Vec::with_capacity(hull_count));
        for (row, (_, tet)) in self.finite().enumerate() {
            let mut adjacent = [-1; 4];
            let mut opposite = [-1; 4];
            for (k, link) in tet.links.into_iter().enumerate() {
                let peer = (link / 4) as usize;
                let other = match translated {
                    Some(ids) => ids[peer],
                    None if self.cells[peer].exterior() => -1,
                    None => 0, // only the interior/boundary distinction is used
                };
                adjacent[k] = other;
                opposite[k] = if other < 0 { -1 } else { (link % 4) as i8 };
            }
            if let Some(faces) = &mut result.faces {
                let mut ids = [0; 4];
                for (k, other) in adjacent.into_iter().enumerate() {
                    if other >= 0 && (other as usize) < row {
                        ids[k] = faces.ids[other as usize][opposite[k] as usize];
                    } else {
                        let vertices = triangle(tet.face(k));
                        if let (Some(labels), Some(filter)) = (&mut labels, &filter) {
                            let label = if other < 0 {
                                FaceLabel::Hull
                            } else {
                                self.label_interior_face(filter, tet, tet.links[k], vertices)?
                            };
                            labels.push(label);
                        }
                        faces.vertices.push(vertices);
                        ids[k] = faces.vertices.len() as i32;
                        if other < 0
                            && let Some(hull) = &mut result.boundary_faces
                        {
                            hull.push(vertices);
                        }
                    }
                }
                faces.ids.push(ids);
            } else if let Some(hull) = &mut result.boundary_faces {
                for (k, other) in adjacent.into_iter().enumerate() {
                    if other < 0 {
                        hull.push(triangle(tet.face(k)));
                    }
                }
            }
            if let Some(peers) = &mut result.neighbors {
                peers.push(adjacent);
            }
            if let Some(slots) = &mut result.neighbor_slots {
                slots.push(opposite);
            }
        }
        result.face_labels = labels;
        Ok(())
    }

    fn label_interior_face(
        &self,
        filter: &Filters<'_, false>,
        owner: &Tet,
        link: u32,
        face: [i32; 3],
    ) -> Result<FaceLabel> {
        let peer = self.cells[(link / 4) as usize];
        let opposite = (link % 4) as usize;
        if triangle(peer.face(opposite)) != face {
            return Err(Inconsistent("reciprocal link joins different faces"));
        }
        let [a, b, c, d] = owner.sites;
        match filter.power([a, b, c, d, peer.sites[opposite]]) {
            Ordering::Greater => Ok(FaceLabel::Intrinsic),
            Ordering::Equal => Ok(FaceLabel::Cospherical),
            Ordering::Less => Err(Inconsistent("opposite site inside ordinary circumsphere")),
        }
    }
}

// Each range covers 256 consecutive values of the smallest site in a
// canonical key. All keys in an earlier range precede every later key.
const SITE_RANGE: usize = 256;
const MIN_PART_CELLS: usize = 8192;

struct RegularPart {
    visible: Vec<bool>,
    ranges: Vec<Vec<u64>>,
}

fn hidden_sites(visible: Vec<bool>) -> Vec<i32> {
    visible
        .into_iter()
        .enumerate()
        .filter_map(|(i, seen)| (!seen).then_some(i as i32))
        .collect()
}

impl Mesh {
    // Give each part private visibility flags and key buffers. A
    // reciprocal link may point anywhere in the shared read-only mesh.
    fn regular_part(&self, start: usize, cells: &[Tet], sites: usize) -> Result<RegularPart> {
        let count = sites.div_ceil(SITE_RANGE);
        let mut ranges: Vec<_> = (0..count)
            .map(|_| Vec::with_capacity(cells.len() / count))
            .collect();
        let mut visible = vec![false; sites];
        for (offset, tet) in cells.iter().enumerate() {
            let cell = start + offset;
            if !self.is_finite(cell, tet) {
                continue;
            }
            self.check_links(cell, tet)?;
            for site in tet.sites {
                visible[site as usize] = true;
            }
            let key = cell_key(tet.sites);
            let lowest = (key >> 48) as usize;
            ranges[lowest / SITE_RANGE].push(key);
        }
        Ok(RegularPart { visible, ranges })
    }

    fn parallel_regular(self, sites: usize, parts: usize) -> Result<Triangulation> {
        let block = self.cells.len().div_ceil(parts);
        let pieces = self
            .cells
            .par_chunks(block)
            .enumerate()
            .map(|(i, cells)| self.regular_part(i * block, cells, sites))
            .collect::<Result<Vec<_>>>()?;
        drop(self);

        let mut visible = vec![false; sites];
        let mut counts = vec![0usize; sites.div_ceil(SITE_RANGE)];
        for piece in &pieces {
            for (seen, &local) in visible.iter_mut().zip(&piece.visible) {
                *seen |= local;
            }
            for (n, keys) in counts.iter_mut().zip(&piece.ranges) {
                *n += keys.len();
            }
        }
        let count = counts.iter().sum();
        if count == 0 {
            return Err(Inconsistent("empty triangulation"));
        }
        // Slice the final output in key order before scheduling any
        // sorts. Completion order cannot affect the resulting row IDs.
        let mut rows = vec![[0; 4]; count];
        let mut tail = rows.as_mut_slice();
        let groups: Vec<_> = counts
            .into_iter()
            .map(|size| tail.split_off_mut(..size).unwrap())
            .collect();
        groups.into_par_iter().enumerate().for_each(|(i, group)| {
            let mut keys = Vec::with_capacity(group.len());
            for piece in &pieces {
                keys.extend_from_slice(&piece.ranges[i]);
            }
            keys.sort_unstable();
            for (row, key) in group.iter_mut().zip(keys) {
                *row = cell_sites(key);
            }
        });
        Ok(Triangulation {
            simplices: Some(rows),
            hidden: Some(hidden_sites(visible)),
            ..Default::default()
        })
    }
}

// Only finite cells reach output. Packed keys and neighbor sites use 16 bits.
const _: () = assert!(crate::MAX_SITES <= 1 << 16);

// Fixed sorting networks for the only row sizes in the output tables.
#[inline]
fn ordered<T: Ord + Copy>(a: T, b: T) -> (T, T) {
    (a.min(b), a.max(b))
}

#[inline]
fn sorted_four<T: Ord + Copy>([a, b, c, d]: [T; 4]) -> [T; 4] {
    let (a, b) = ordered(a, b);
    let (c, d) = ordered(c, d);
    let (a, c) = ordered(a, c);
    let (b, d) = ordered(b, d);
    let (b, c) = ordered(b, c);
    [a, b, c, d]
}

#[inline]
fn triangle([a, b, c]: Face) -> [i32; 3] {
    let (a, b) = ordered(a, b);
    let (b, c) = ordered(b, c);
    let (a, b) = ordered(a, b);
    [a as i32, b as i32, c as i32]
}

// Put the smallest site first for unsigned lexicographic order.
fn cell_key(sites: [u32; 4]) -> u64 {
    sorted_four(sites)
        .into_iter()
        .fold(0, |key, site| (key << 16) | u64::from(site))
}

fn cell_sites(key: u64) -> [i32; 4] {
    [48, 32, 16, 0].map(|shift| ((key >> shift) & 0xffff) as i32)
}

// Sorted pairs share the first site as a direct index. The higher site
// is positive and fits in u16. Edge IDs remain one-based i32.
const INLINE_NEIGHBORS: usize = u16::BITS as usize;

#[derive(Clone, Default)]
struct EdgeNeighbors {
    sites: [u16; INLINE_NEIGHBORS],
    ids: [i32; INLINE_NEIGHBORS],
}

impl EdgeNeighbors {
    // Occupied slots form a prefix with no duplicates or evictions.
    // A hit therefore precedes every vacancy. A zero mask returns
    // INLINE_NEIGHBORS and selects the overflow map.
    #[inline]
    fn slot(&self, high: u16) -> usize {
        let mut mask = 0u16;
        for (k, &v) in self.sites.iter().enumerate() {
            mask |= u16::from((v == high) | (v == 0)) << k;
        }
        mask.trailing_zeros() as usize
    }
}

fn edge_table(rows: impl Iterator<Item = [i32; 4]>, count: usize, sites: usize) -> Edges {
    // Many sites can be hidden. Cap both reservations by the finite
    // cell count and let the map handle sparse, high input indices.
    let mut by_site = vec![EdgeNeighbors::default(); sites.min(count)];
    let mut overflow = HashMap::new();
    let mut vertices = Vec::with_capacity((count + 2 * sites).min(6 * count));
    let mut ids = Vec::with_capacity(count);
    for row in rows {
        let [a, b, c, d] = sorted_four(row);
        ids.push(
            [[a, b], [a, c], [a, d], [b, c], [b, d], [c, d]].map(|pair| {
                let [low, high] = pair;
                if let Some(entries) = by_site.get_mut(low as usize) {
                    let slot = entries.slot(high as u16);
                    if slot < INLINE_NEIGHBORS {
                        if entries.ids[slot] == 0 {
                            vertices.push(pair);
                            entries.sites[slot] = high as u16;
                            entries.ids[slot] = vertices.len() as i32;
                        }
                        return entries.ids[slot];
                    }
                }
                *overflow.entry(pair).or_insert_with(|| {
                    vertices.push(pair);
                    vertices.len() as i32
                })
            }),
        );
    }
    Edges { vertices, ids }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exterior_uses_only_site_ids_in_any_slot() {
        let last = crate::MAX_SITES as u32 - 1;
        let finite = Tet {
            sites: [0, 1, last - 1, last],
            links: [FAR; 4],
        };
        assert!(!finite.exterior());
        for k in 0..4 {
            let mut exterior = finite;
            exterior.links = [0, 1, 2, 3];
            exterior.sites[k] = FAR;
            assert!(exterior.exterior());
        }
    }

    #[test]
    fn query_origin_preserves_signs_and_original_witness() {
        let cell = Tet {
            sites: [0, 1, 2, 3],
            links: [FAR; 4],
        };
        let witness = [0, 1, 2, 3, 4];
        for base in [0., 2f64.powi(40)] {
            let mut p = [
                [0.; 3],
                [1., 0., 0.],
                [0., 1., 0.],
                [0., 0., 1.],
                [1.; 3],
                [2f64.powi(100); 3],
            ];
            for point in &mut p[..5] {
                *point = point.map(|x| x + base);
            }
            let plain = Sites::<false>::new(&p, &[], None);
            assert_eq!(plain.conflict(&cell, 4), Err(PowerTie(witness)));
            for delta in [-1., -2f64.powi(-90), 0., 2f64.powi(-90), 1.] {
                let weights = [0., 0., 0., 0., delta, 0.];
                let weighted = Sites::<true>::new(&p, &weights, None);
                assert_eq!(
                    weighted.power_sign(&cell, 4),
                    weighted.filters.power(witness)
                );
                assert_eq!(weighted.conflict(&cell, 4), Ok(delta > 0.));
                assert_eq!(weighted.resolved_weighted_tie.load(Relaxed), delta == 0.);
                if delta == 0. {
                    assert_eq!(
                        weighted.check_strict_support(&cell, 4),
                        Err(PowerTie(witness))
                    );
                }
            }
        }
    }

    #[test]
    fn final_weighted_support_checks_unused_sites() {
        let points = [[0.; 3], [4., 0., 0.], [0., 4., 0.], [0., 0., 4.], [1.; 3]];
        let mut weights = [0., 0., 0., 0., -9.];
        let mesh = build::<true, false, false>(&points[..4], &weights[..4], false, None).unwrap();
        let sites = Sites::<true>::new(&points, &weights, None);
        let Err(PowerTie(ids)) = mesh.check_final_weighted_supports(&sites) else {
            panic!("an unused site on the final lower support is a real tie");
        };
        assert_eq!(ids[4], 4);
        weights[4] = weights[4].next_down();
        let sites = Sites::<true>::new(&points, &weights, None);
        assert_eq!(mesh.check_final_weighted_supports(&sites), Ok(()));
    }

    #[test]
    fn failed_cone_check_rejects_final_and_overlapped_blocks() {
        let mut p = vec![[0.; 3], [6., 0., 0.], [0., 6., 0.], [0., 0., 6.]];
        p.extend((0..=BLOCK).map(|i| [1. + i as f64 / 256., 1., 1.]));
        let mut w = vec![-100.; p.len()];
        w[..4].fill(0.);
        let sites = Sites::<true>::new(&p, &w, None);
        let schedule: Vec<_> = (4..p.len() as u32).collect();
        // All added sites are hidden. Inject a flat tetrahedron into the
        // first buffer and require the same rejection at both barriers.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        for len in [1, BLOCK, BLOCK + 1] {
            let mut mesh = build::<true, false, false>(&p[..4], &w[..4], false, None).unwrap();
            mesh.checks.push([0, 1, 2, 0]);
            let result = pool.install(|| mesh.insert_blocks(&sites, &schedule[..len]));
            assert_eq!(result, Err(FlatCavity([0, 1, 2, 0])));
        }
    }

    #[test]
    fn cone_errors_follow_reverse_boundary_order() {
        let p = [
            [0.; 3],
            [1., 0., 0.],
            [0., 1., 0.],
            [0., 0., 1.],
            [1., 0., 1.],
        ];
        let s = Sites::<false>::new(&p, &[], None);
        let positive = ([0, 1, 2], 0);
        let inverted = ([0, 2, 1], 0);
        let flat = ([0, 1, 4], 0);

        // A later error must never hide a broken link or change the witness.
        for (boundary, expected) in [
            ([inverted, flat], FlatCavity([0, 1, 4, 3])),
            ([flat, inverted], FlatCavity([0, 2, 1, 3])),
            ([flat, positive], Inconsistent("open cavity")),
        ] {
            let mut mesh = Mesh::empty(p.len(), 0);
            mesh.boundary.extend(boundary);
            assert_eq!(mesh.cone::<false, false>(&s, 3), Err(expected));
        }

        // Opposite faces supply all six directed edges. The first
        // allocation must fail before examining the inverted face.
        let mut mesh = Mesh::empty(p.len(), 0);
        mesh.boundary.extend([inverted, positive]);
        mesh.cells.resize(
            LIMIT,
            Tet {
                sites: [0, 1, 2, 3],
                links: [FAR; 4],
            },
        );
        assert_eq!(mesh.cone::<false, false>(&s, 3), Err(Limit("cell budget")));
        assert_eq!(mesh.cells.len(), LIMIT);
    }

    #[test]
    fn full_orientation_buffer_checks_overflow_inline() {
        let points = [[0.; 3], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let mut mesh = build::<false, false, false>(&points, &[], false, None).unwrap();
        let sites = Sites::<false>::new(&points, &[], None);
        mesh.checks.resize(CHECKS, [0, 1, 2, 3]);
        mesh.boundary.push(([0, 2, 1], 0));
        assert_eq!(
            mesh.cone::<false, true>(&sites, 3),
            Err(FlatCavity([0, 2, 1, 3]))
        );
        assert_eq!(mesh.checks.len(), CHECKS);
    }

    #[test]
    fn cone_links_survive_the_dense_limit_and_slot_reuse() {
        // Two fans close a bipyramid. Joining their triangles to the
        // center needs exactly WIDTH or WIDTH + 1 boundary vertices.
        for n in [WIDTH as u32 - 2, WIDTH as u32 - 1] {
            let mut points: Vec<_> = (0..n)
                .map(|i| {
                    let t = std::f64::consts::TAU * f64::from(i) / f64::from(n);
                    [t.cos(), t.sin(), 0.]
                })
                .collect();
            points.extend([[0., 0., 1.], [0., 0., -1.], [0.; 3]]);
            let sites = Sites::<false>::new(&points, &[], None);
            let q = n + 2;
            let mut mesh = Mesh::empty(points.len(), 0);
            for i in 0..n {
                let j = (i + 1) % n;
                for mut face in [[n, i, j], [n + 1, j, i]] {
                    if sites.side(face, q) == Ordering::Less {
                        face.swap(0, 1);
                    }
                    let outside = 4 * mesh.cells.len() as u32 + 3;
                    mesh.boundary.push((face, outside));
                    mesh.cells.push(Tet {
                        sites: [face[1], face[0], face[2], FAR],
                        links: [FAR; 4],
                    });
                    mesh.marks.push(FRESH);
                }
            }
            let first = mesh.cells.len();
            // Recycle half the slots and append the remaining half.
            for _ in 0..n {
                mesh.free.push(mesh.cells.len() as u32);
                mesh.cells.push(mesh.cells[0]);
                mesh.marks.push(REMOVED);
            }
            let order = mesh
                .free
                .iter()
                .rev()
                .copied()
                .chain(mesh.cells.len() as u32..)
                .take(first)
                .collect::<Vec<_>>();
            let boundary = mesh.boundary.clone();
            mesh.cone::<false, false>(&sites, q).unwrap();
            assert_eq!(mesh.cells.len(), 2 * first);
            assert!(mesh.free.is_empty() && mesh.boundary.is_empty());
            assert!(mesh.local.pairs.iter().all(|&slot| slot == FAR));
            assert!(mesh.edges.is_empty());
            assert_eq!(mesh.edges.capacity() > 0, q as usize > WIDTH);
            for (id, ([a, b, c], outside)) in order.into_iter().zip(boundary.into_iter().rev()) {
                let cell = &mesh.cells[id as usize];
                assert_eq!(cell.sites, [a, b, c, q]);
                assert_eq!(cell.links[3], outside);
                mesh.check_links(id as usize, cell).unwrap();
                for (k, link) in cell.links.into_iter().enumerate() {
                    let mut own = cell.face(k);
                    let mut peer = mesh.cells[(link / 4) as usize].face((link % 4) as usize);
                    own.sort_unstable();
                    peer.sort_unstable();
                    assert_eq!(own, peer);
                }
            }
        }
    }

    #[test]
    fn local_ranks_survive_overflow_and_reuse_at_the_site_limit() {
        let mut local = LocalEdges::new(crate::MAX_SITES);
        let last = crate::MAX_SITES as u32 - 1;
        // Close a ring of WIDTH-2 vertices with two oppositely wound
        // fans. The poles exercise the largest site and infinity.
        let ring = |n: u32| {
            (0..n)
                .flat_map(|i| {
                    let j = (i + 1) % n;
                    [([FAR, i, j], 0), ([last, j, i], 1)]
                })
                .collect::<Vec<_>>()
        };
        let boundary = ring(WIDTH as u32 - 2);
        assert!(local.prepare(&boundary, &[], 0));
        for &(face, other) in boundary.iter().rev() {
            local.neighbors(face, other).unwrap();
        }
        assert!(local.pairs.iter().all(|&slot| slot == FAR));
        // Overflow after filling several slots must discard all of them.
        assert!(!local.prepare(&ring(WIDTH as u32 - 1), &[], 0));
        assert!(local.pairs.iter().all(|&slot| slot == FAR));
        // Revisit the same IDs with different winding through the final
        // generation. One cell reuses a free slot, the other is appended.
        let face = [last, 0, FAR];
        let reverse = [0, last, FAR];
        for _ in 2..crate::MAX_SITES {
            assert!(local.prepare(&[(face, 0), (reverse, 0)], &[3], 8));
            assert_eq!(local.neighbors(reverse, 4).unwrap(), [33, 32, 34, 4]);
            assert_eq!(local.neighbors(face, 7).unwrap(), [13, 12, 14, 7]);
        }
    }

    #[test]
    fn repeated_directed_edges_reject_an_open_cone() {
        let mut local = LocalEdges::new(4);
        let face = [1, 2, 3];
        assert!(local.prepare(&[(face, 0), (face, 1)], &[], 0));
        assert_eq!(local.neighbors(face, 0), Err(Inconsistent("open cavity")));
    }

    #[test]
    fn boundary_keeps_removal_order_face_winding_and_remote_slots() {
        let mut mesh = Mesh::empty(20, 20);
        // Four neighbors in a different order from the local slots.
        let links = [11, 0, 14, 5];
        let mut expected = Vec::new();
        mesh.free.push(99); // A stale free slot is outside this flood.
        for i in 0..33u32 {
            let tet = Tet {
                sites: [i, i + 1, FAR, i + 3],
                links: links.map(|link| 16 * i + link),
            };
            mesh.cells.push(tet);
            mesh.free.push(i);
            mesh.marks.extend([REMOVED | 7; 4]);
            // Cross two full blocks and a partial block. Exercise all
            // exposure patterns, including an entirely internal cell.
            let mask = if i == 32 { 15 } else { i % 16 };
            for (k, other) in tet.links.into_iter().enumerate() {
                if mask & (1 << k) != 0 {
                    mesh.marks[(other / 4) as usize] = 7;
                    expected.push((tet.face(k), other));
                }
            }
        }
        mesh.collect_boundary(1);
        assert_eq!(mesh.boundary, expected);
    }

    #[test]
    fn forward_links_skip_only_the_entry_and_preserve_stack_order() {
        let tet = Tet {
            sites: [0, 1, FAR, 2],
            links: [4 * LIMIT as u32 - 1, 8, 5, 14],
        };
        for entry in 0..4 {
            let expected: Vec<_> = tet
                .links
                .iter()
                .enumerate()
                .filter_map(|(k, &link)| (k != entry).then_some(link))
                .collect();
            assert_eq!(tet.forward_links(entry as u32).as_slice(), expected);
        }
        let mut seed = vec![tet.links[0]];
        seed.extend(tet.forward_links(0));
        assert_eq!(seed, tet.links);
    }

    #[test]
    fn weighted_cavity_leaves_only_unlinked_slots_marked_removed() {
        let points = [
            [0.; 3],
            [10., 0., 0.],
            [0., 10., 0.],
            [0., 0., 10.],
            [1., 1., 1.],
            [2., 2., 2.],
            [3., 2.5, 1.],
        ];
        // The last insertion in the spatial schedule displaces two sites.
        let weights = [0., 0., 0., 0., 0., 1000., 0.];
        let mesh = build::<true, false, false>(&points, &weights, false, None).unwrap();
        assert!(!mesh.free.is_empty());
        assert_eq!(mesh.marks.len(), mesh.cells.len());
        for (i, tet) in mesh.cells.iter().enumerate() {
            let removed = mesh.marks[i] & REMOVED != 0;
            assert_eq!(removed, mesh.free.contains(&(i as u32)));
            if !removed {
                mesh.check_links(i, tet).unwrap();
            }
        }
        let result = mesh.emit(&points, true, Outputs::REGULAR, 1).unwrap();
        assert_eq!(result.hidden.unwrap(), [4, 6]);
        assert_eq!(result.simplices.unwrap().len(), 4);
    }

    // Relabel a valid mesh so only the first and last key ranges are
    // populated. Append a removed cell whose links must never be read.
    fn sparse_regular_mesh() -> Mesh {
        let points = [
            [0.; 3],
            [10., 0., 0.],
            [0., 10., 0.],
            [0., 0., 10.],
            [1., 1., 1.],
        ];
        let mut mesh = build::<true, false, false>(&points, &[0.; 5], false, None).unwrap();
        let last = crate::MAX_SITES as u32 - 1;
        let ids = [last, last - 1, last - 2, SITE_RANGE as u32 - 1, last - 3];
        for tet in &mut mesh.cells {
            tet.sites = tet
                .sites
                .map(|v| if v == FAR { FAR } else { ids[v as usize] });
        }
        mesh.free.push(mesh.cells.len() as u32);
        mesh.cells.push(Tet {
            sites: [0; 4],
            links: [FAR; 4],
        });
        mesh.marks.push(REMOVED);
        mesh
    }

    #[test]
    fn regular_ranges_preserve_rows_hidden_sites_and_cross_part_links() {
        let points = vec![[0.; 3]; crate::MAX_SITES];
        let serial = sparse_regular_mesh()
            .emit(&points, true, Outputs::REGULAR, 1)
            .unwrap();
        for parts in [2, 4] {
            let result = sparse_regular_mesh()
                .parallel_regular(points.len(), parts)
                .unwrap();
            assert_eq!(result.simplices, serial.simplices);
            assert_eq!(result.hidden, serial.hidden);
            assert_eq!(result.hidden.unwrap().len(), points.len() - 5);
            let rows = result.simplices.unwrap();
            assert_eq!(rows.len(), 4);
            assert_eq!(rows[0][0] as usize, SITE_RANGE - 1);
            assert_eq!(rows[3][0] as usize, crate::MAX_SITES - 4);
        }
    }

    #[test]
    fn regular_ranges_reject_broken_links_and_empty_meshes() {
        let mut mesh = sparse_regular_mesh();
        let i = mesh.finite().map(|(i, _)| i).max().unwrap();
        let removed = *mesh.free.last().unwrap();
        for link in [FAR, 4 * removed, (4 * i + 1) as u32] {
            let mut broken = sparse_regular_mesh();
            broken.cells[i].links[0] = link;
            assert!(matches!(
                broken.parallel_regular(crate::MAX_SITES, 4),
                Err(Inconsistent("broken reciprocal link"))
            ));
        }
        mesh.marks.fill(REMOVED);
        assert!(matches!(
            mesh.parallel_regular(crate::MAX_SITES, 2),
            Err(Inconsistent("empty triangulation"))
        ));
    }

    #[test]
    fn canonical_keys_preserve_unsigned_order_and_site_ids() {
        let hi = crate::MAX_SITES as u32 - 1;
        let rows = [
            [hi, 32768, hi - 1, hi - 2],
            [hi, 1, 0, 256],
            [0, 255, 1, hi],
            [hi, hi - 2, 32767, hi - 1],
        ];
        let mut expected = rows.map(|mut row| {
            row.sort_unstable();
            row.map(|v| v as i32)
        });
        expected.sort_unstable();
        let mut keys = rows.map(cell_key);
        keys.sort_unstable();
        assert_eq!(keys.map(cell_sites), expected);
    }

    #[test]
    fn output_networks_match_sorted_site_ids_in_every_orientation() {
        let last = crate::MAX_SITES as u32 - 1;
        let ids = [0, 1, 32768, last];
        for a in ids {
            for b in ids {
                for c in ids {
                    for d in ids {
                        let mut reference = [a, b, c, d];
                        reference.sort_unstable();
                        assert_eq!(sorted_four([a, b, c, d]), reference);
                        assert_eq!(
                            cell_sites(cell_key([a, b, c, d])),
                            reference.map(|v| v as i32)
                        );
                    }
                    let mut reference = [a, b, c];
                    reference.sort_unstable();
                    assert_eq!(triangle([a, b, c]), reference.map(|v| v as i32));
                }
            }
        }
    }

    #[test]
    fn edge_lookup_prefers_a_match_to_a_vacancy_and_detects_overflow() {
        let mut row = EdgeNeighbors::default();
        let last = (crate::MAX_SITES - 1) as u16;
        for i in 0..INLINE_NEIGHBORS {
            let high = last - i as u16;
            assert_eq!(row.slot(high), i);
            row.sites[i] = high;
            row.ids[i] = i as i32 + 1;
            for j in 0..=i {
                assert_eq!(row.slot(last - j as u16), j);
            }
        }
        assert_eq!(row.slot(1), INLINE_NEIGHBORS);
        assert_eq!(std::mem::size_of::<EdgeNeighbors>(), 96);
    }

    #[test]
    fn face_count_excludes_removed_slots_and_counts_each_hull_triangle_once() {
        let points = [
            [0.; 3],
            [10., 0., 0.],
            [0., 10., 0.],
            [0., 0., 10.],
            [1., 1., 1.],
            [2., 2., 2.],
            [3., 2.5, 1.],
        ];
        let weights = [0., 0., 0., 0., 0., 1000., 0.];
        let mesh = build::<true, false, false>(&points, &weights, false, None).unwrap();
        assert!(!mesh.free.is_empty());
        let count = mesh.finite().count();
        let hull = mesh.cells.len() - mesh.free.len() - count;
        let out = Outputs::FACES | Outputs::BOUNDARY_FACES | Outputs::NEIGHBORS;
        let result = mesh.emit(&points, true, out, 1).unwrap();
        let adjacent = result.neighbors.unwrap();
        let table = result.faces.unwrap();
        let boundary = result.boundary_faces.unwrap();
        assert_eq!(hull, adjacent.iter().flatten().filter(|&&i| i < 0).count());
        assert_eq!(boundary.len(), hull);
        assert_eq!(table.vertices.len(), 2 * count + hull / 2);
        let mut seen = vec![0; table.vertices.len()];
        for id in table.ids.iter().flatten() {
            seen[*id as usize - 1] += 1;
        }
        assert_eq!(seen.iter().filter(|&&n| n == 1).count(), hull);
        assert!(seen.iter().all(|&n| n == 1 || n == 2));
    }

    #[test]
    fn edge_ids_survive_high_valence_and_reordered_repeats() {
        let last = (3 * INLINE_NEIGHBORS) as i32;
        let rows: Vec<_> = (3..=last)
            .map(|i| [i, 2, 0, 1])
            .chain((3..=last).rev().map(|i| [0, 1, i, 2]))
            .collect();
        let edges = edge_table(rows.iter().copied(), rows.len(), last as usize + 1);
        assert_eq!(edges.ids.len(), rows.len());
        let mut expected = Vec::new();
        for (mut row, actual) in rows.into_iter().zip(&edges.ids) {
            row.sort_unstable();
            let mut slots = actual.iter();
            for (i, &a) in row.iter().enumerate() {
                for &b in &row[i + 1..] {
                    let pair = [a, b];
                    if !expected.contains(&pair) {
                        expected.push(pair);
                    }
                    let id = *slots.next().unwrap() as usize;
                    assert_eq!(expected[id - 1], pair);
                }
            }
        }
        assert_eq!(edges.vertices, expected);
    }
}
