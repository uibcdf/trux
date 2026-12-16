//! Keep one partially built mesh per spatial region. A worker writes
//! only its own prefix slots and a private tail. The merge is in region
//! order, independent of task completion order.
use super::{FAR, FOREIGN, FRESH, LIMIT, Mesh, REMOVED, Sites, Tet};
use crate::{Error::*, Point, Result, predicates::dot};
use rayon::prelude::*;

pub(super) fn longest_axis(ids: &[u32], points: &[Point]) -> usize {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &id in ids {
        let p = points[id as usize];
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    (0..3)
        .max_by(|&i, &j| (hi[i] - lo[i]).total_cmp(&(hi[j] - lo[j])))
        .unwrap()
}

// One direction from each opposite pair of faces, edges and corners
// of a cube. Scaling is accounted for when comparing projected gaps.
const AXES: [[f64; 3]; 13] = [
    [1., 0., 0.],
    [0., 1., 0.],
    [0., 0., 1.],
    [1., 1., 0.],
    [1., -1., 0.],
    [1., 0., 1.],
    [1., 0., -1.],
    [0., 1., 1.],
    [0., 1., -1.],
    [1., 1., 1.],
    [1., 1., -1.],
    [1., -1., 1.],
    [1., -1., -1.],
];

pub(super) fn split(ids: &mut [u32], p: &[Point], workers: usize, axis: usize) {
    if workers == 1 || ids.len() < 2 {
        super::order::<true>(ids, p, axis, true);
        return;
    }
    let normal = cut_normal(ids, p);
    let mid = ids.len() / 2;
    ids.select_nth_unstable_by(mid, |&a, &b| {
        dot(normal, p[a as usize])
            .total_cmp(&dot(normal, p[b as usize]))
            .then(a.cmp(&b))
    });
    let (left, right) = ids.split_at_mut(mid);
    let next = (axis + 1) % 3;
    rayon::join(
        || split(left, p, workers / 2, next),
        || split(right, p, workers / 2, next),
    );
}

// Prefer a wide interval around the projected median. Only the work
// schedule uses these projections. Predicates see the original sites.
fn cut_normal(ids: &[u32], p: &[Point]) -> Point {
    const SAMPLE: usize = 1024;
    let mut sample = Vec::with_capacity(SAMPLE);
    let mut best = -1.;
    let mut normal = AXES[0];
    for dir in AXES {
        sample.clear();
        sample.extend(
            ids.iter()
                .step_by(ids.len().div_ceil(SAMPLE))
                .map(|&i| dot(p[i as usize], dir)),
        );
        let k = sample.len() / 2;
        let radius = (sample.len() / 20).max(1).min((sample.len() - 1) / 2);
        sample.select_nth_unstable_by(k - radius, f64::total_cmp);
        let low = sample[k - radius];
        let high = *sample[k - radius..]
            .select_nth_unstable_by(2 * radius, f64::total_cmp)
            .1;
        let score = (high - low) * (high - low) / dot(dir, dir);
        if score > best {
            normal = dir;
            best = score;
        }
    }
    normal
}

// Finite cells choose the most frequent vertex region. A tie, or an
// exterior cell, uses the incoming site. Initially infinity is last,
// so the first vertex owns those exterior cells. Freeze this choice
// before any worker can overwrite or recycle a slot.
fn owner(tet: &Tet, owners: &[u8]) -> u8 {
    let [a, b, c, d] = tet.sites;
    if tet.sites.contains(&FAR) {
        return owners[if d == FAR { a } else { d } as usize];
    }
    let [a, b, c, d] = [a, b, c, d].map(|i| owners[i as usize]);
    if a == d || b == d || c == d {
        d
    } else if a == b || a == c {
        a
    } else if b == c {
        b
    } else {
        d
    }
}

// The previous level estimates local work without a timer. Sites
// deferred at a boundary did not complete local insertion.
fn busiest(plans: &[Vec<u32>], deferred: &[Vec<u32>]) -> usize {
    let mut lead = 0;
    let mut most = 0;
    for (i, (plan, retry)) in plans.iter().zip(deferred).enumerate() {
        let count = plan.len() - retry.len();
        if count > most {
            most = count;
            lead = i;
        }
    }
    lead
}

impl Mesh {
    pub(super) fn insert_spatial<const W: bool>(
        &mut self,
        sites: &Sites<W>,
        ids: &[u32],
        schedule: impl Iterator<Item = u32>,
    ) -> Result<()> {
        let workers = rayon::current_num_threads();
        // Reserve once for the largest expected prefix and one local
        // tail. Growth and the hard cell limit are checked separately.
        let capacity = 7 * (ids.len().div_ceil(2) + ids.len().div_ceil(2 * workers));
        let mut peers: Vec<_> = (1..workers)
            .map(|_| Self::empty(sites.filters.points().len(), capacity))
            .collect();
        let mut owners = vec![0u8; sites.filters.points().len()];
        for (i, &id) in ids.iter().enumerate() {
            // Ranges start at floor(k*n/workers), in the same order as split().
            owners[id as usize] = (((i + 1) * workers - 1) / ids.len()) as u8;
        }
        // Build a common coarse mesh, then double the density at each
        // barrier. Small inputs still exercise one spatial round.
        let mut stride = 64;
        while stride > 2 && ids.len().div_ceil(stride) < 768 {
            stride /= 2;
        }
        let mut schedule = schedule;
        let mut done = ids.len().div_ceil(stride);
        for q in schedule.by_ref().take(done) {
            self.insert::<W, false>(sites, q)?;
        }
        let mut lead = 0;
        while stride > 1 && done < ids.len() {
            stride /= 2;
            let end = ids.len().div_ceil(stride);
            let mut plans = vec![Vec::new(); workers];
            for q in schedule.by_ref().take(end - done) {
                plans[owners[q as usize] as usize].push(q);
            }
            let deferred = self.round(sites, &plans, &owners, &mut peers, lead)?;
            lead = busiest(&plans, &deferred);
            for q in deferred.into_iter().flatten() {
                self.insert::<W, false>(sites, q)?;
            }
            done = end;
        }
        Ok(())
    }

    // Replicate the prefix for the peers only. Region zero works
    // directly in the destination after all readers finish copying.
    fn round<const W: bool>(
        &mut self,
        sites: &Sites<W>,
        plans: &[Vec<u32>],
        owners: &[u8],
        peers: &mut [Mesh],
        lead: usize,
    ) -> Result<Vec<Vec<u32>>> {
        debug_assert_eq!(plans.len(), peers.len() + 1);
        // Classify the original cells while the other workers copy them.
        let (assignment, ()) = rayon::join(
            || {
                self.cells
                    .iter()
                    .zip(&self.marks)
                    .map(|(tet, mark)| {
                        if mark & REMOVED == 0 {
                            owner(tet, owners)
                        } else {
                            u8::MAX
                        }
                    })
                    .collect::<Vec<_>>()
            },
            || {
                peers.par_iter_mut().for_each(|peer| {
                    peer.cells.clear();
                    peer.cells.extend_from_slice(&self.cells);
                    peer.start = self.start;
                    peer.free.clear();
                })
            },
        );
        // Slots freed before this round have no owner. Keep them
        // out of all local free lists until the merge.
        let mut saved = std::mem::take(&mut self.free);
        let deferred = if let [peer] = peers {
            // Two disjoint regions need only one fork. Offer the lead first
            // but resolve errors and enqueue retries in region order.
            let left = || self.region(sites, &plans[0], 0, &assignment);
            let right = || peer.region(sites, &plans[1], 1, &assignment);
            let (a, b) = if lead == 0 {
                rayon::join(left, right)
            } else {
                let (b, a) = rayon::join(right, left);
                (a, b)
            };
            vec![a?, b?]
        } else {
            // Offer the estimated heaviest region first to the worker that
            // classified the prefix. Actual task placement belongs to Rayon.
            let mut jobs: Vec<_> = std::iter::once(&mut *self)
                .chain(peers.iter_mut())
                .enumerate()
                .collect();
            jobs.swap(0, lead);
            let mut results = jobs
                .into_par_iter()
                .map(|(i, mesh)| mesh.region(sites, &plans[i], i as u8, &assignment))
                .collect::<Vec<_>>();
            // Restore region order before selecting any error or replaying sites.
            results.swap(0, lead);
            results.into_iter().collect::<Result<Vec<_>>>()?
        };
        saved.append(&mut self.free);
        self.free = saved;
        self.merge(peers, &assignment)?;
        Ok(deferred)
    }

    fn region<const W: bool>(
        &mut self,
        sites: &Sites<W>,
        plan: &[u32],
        region: u8,
        assignment: &[u8],
    ) -> Result<Vec<u32>> {
        self.marks.clear();
        self.marks.extend(
            assignment
                .iter()
                .map(|&id| if id == region { FRESH } else { FOREIGN }),
        );
        let mut deferred = Vec::new();
        for &q in plan {
            let first = self.free.len();
            if !self.try_insert::<W, false, true>(sites, q)? {
                // No cone or link has been written yet. The remaining
                // visit marks expire because the next site ID differs.
                self.stack.clear();
                for &id in &self.free[first..] {
                    self.marks[id as usize] = FRESH;
                }
                self.free.truncate(first);
                deferred.push(q);
            }
        }
        Ok(deferred)
    }

    fn merge(&mut self, peers: &[Mesh], assignment: &[u8]) -> Result<()> {
        let prefix = assignment.len();
        let mut end = self.cells.len();
        let mut offsets = Vec::with_capacity(peers.len());
        for peer in peers {
            offsets.push((end - prefix) as u32);
            end += peer.cells.len() - prefix;
            if end > LIMIT {
                return Err(Limit("cell budget"));
            }
        }
        // Only a link into the source worker's private tail moves.
        // An offset of four times the slot shift preserves face slots.
        let relocate = |mut tet: Tet, delta: u32| {
            let split = 4 * prefix as u32;
            tet.links = tet.links.map(|v| v + u32::from(v >= split) * (4 * delta));
            tet
        };
        for (id, &region) in assignment.iter().enumerate() {
            if region != 0 && region != u8::MAX {
                let i = region as usize - 1;
                self.cells[id] = relocate(peers[i].cells[id], offsets[i]);
            }
        }
        self.cells.reserve(end - self.cells.len());
        for (peer, delta) in peers.iter().zip(offsets) {
            self.cells
                .extend(peer.cells[prefix..].iter().map(|&tet| relocate(tet, delta)));
            self.free.extend(
                peer.free
                    .iter()
                    .map(|&id| if id < prefix as u32 { id } else { id + delta }),
            );
        }
        // No visit made locally may suppress a deferred insertion.
        self.marks.clear();
        self.marks.resize(end, FRESH);
        for &id in &self.free {
            self.marks[id as usize] = FRESH | REMOVED;
        }
        let start = self
            .finite()
            .next()
            .ok_or(Inconsistent("no finite seed"))?
            .0;
        self.start = start as u32;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::build;

    #[test]
    fn next_lead_uses_local_completions_with_stable_ties() {
        let plans = [vec![0, 1, 2], vec![3, 4], vec![5, 6], vec![7, 8]];
        let mut retry = [vec![0, 2], vec![], vec![], vec![7]];
        assert_eq!(busiest(&plans, &retry), 1);
        retry[1].push(4);
        assert_eq!(busiest(&plans, &retry), 2);
        assert_eq!(busiest(&plans, &plans), 0);
    }

    #[test]
    fn dispatch_priority_preserves_deferred_site_order() {
        let p = [
            [0., 0., 0.],
            [6., 0., 0.],
            [0., 6., 0.],
            [0., 0., 6.],
            [1., 1., 1.],
            [2., 1., 1.],
            [1., 2., 1.],
        ];
        // All cells belong to the empty region 1. Every other region
        // must return its own deferred sites, even if it goes first.
        let plans = [vec![4], vec![], vec![6], vec![5]];
        let owners = [1, 1, 1, 1, 0, 3, 2];
        let sites = Sites::<false>::new(&p, &[], None);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let mut base = build::<false, false, false>(&p[..4], &[], false, None).unwrap();
        let mut peers: Vec<_> = (1..4).map(|_| Mesh::empty(p.len(), 0)).collect();
        for lead in 0..4 {
            let deferred = pool
                .install(|| base.round(&sites, &plans, &owners, &mut peers, lead))
                .unwrap();
            assert_eq!(deferred, plans);
            assert_eq!(base.finite().count(), 1);
        }
    }

    #[test]
    fn each_lead_keeps_local_and_deferred_sites_in_their_regions() {
        let p = [
            [0., 0., 0.],
            [6., 0., 0.],
            [0., 6., 0.],
            [0., 0., 6.],
            [1., 1., 1.],
            [2., 1., 1.],
            [1., 2., 1.],
            [1., 1., 2.],
        ];
        let sites = Sites::<false>::new(&p, &[], None);
        for workers in [2, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            let plans: Vec<_> = (0..workers).map(|i| vec![4 + i as u32]).collect();
            for owner in 0..workers {
                let mut expected = plans.clone();
                expected[owner].clear();
                let owners = [owner as u8; 8];
                for lead in 0..workers {
                    let mut base = build::<false, false, false>(&p[..4], &[], false, None).unwrap();
                    base.local = super::super::LocalEdges::new(p.len());
                    let mut peers: Vec<_> = (1..workers).map(|_| Mesh::empty(p.len(), 0)).collect();
                    let deferred = pool
                        .install(|| base.round(&sites, &plans, &owners, &mut peers, lead))
                        .unwrap();
                    assert_eq!(deferred, expected);
                    assert_eq!(base.finite().count(), 4);
                    for (id, tet) in base.finite() {
                        assert!(tet.sites.contains(&(4 + owner as u32)));
                        base.check_links(id, tet).unwrap();
                    }
                }
            }
        }
    }

    #[test]
    fn diagonal_gap_drives_the_partition_without_moving_points() {
        let p: Vec<Point> = (0..1024)
            .map(|i| {
                let x = (i / 2) as f64 / 64.;
                let y = if i % 2 == 0 { 2. - x } else { -2. - x };
                [x, y, 0.]
            })
            .collect();
        let mut ids: Vec<u32> = (0..1024).collect();
        let before = p.clone();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        assert_eq!(cut_normal(&ids, &p), [1., 1., 0.]);
        pool.install(|| split(&mut ids, &p, 2, 0));
        assert!(ids[..512].iter().all(|i| i % 2 == 1));
        assert!(ids[512..].iter().all(|i| i % 2 == 0));
        assert_eq!(p, before);
    }

    #[test]
    fn majority_and_ties_have_deterministic_owners() {
        let cluster = |regions: [u8; 4]| {
            owner(
                &Tet {
                    sites: [0, 1, 2, 3],
                    links: [FAR; 4],
                },
                &regions,
            )
        };
        assert_eq!(cluster([1, 1, 1, 0]), 1);
        assert_eq!(cluster([2, 1, 1, 0]), 1);
        assert_eq!(cluster([1, 1, 2, 2]), 2);
        assert_eq!(cluster([1, 2, 3, 0]), 0);
        let exterior = |sites| {
            owner(
                &Tet {
                    sites,
                    links: [FAR; 4],
                },
                &[0, 1, 2, 3],
            )
        };
        assert_eq!(exterior([1, 2, 3, FAR]), 1);
        assert_eq!(exterior([1, FAR, 3, 2]), 2);
    }

    #[test]
    fn crossing_into_foreign_boundary_rolls_back_before_replay() {
        let p = [
            [0., 0., 0.],
            [6., 0., 0.],
            [0., 6., 0.],
            [0., 0., 6.],
            [1., 1., 1.],
        ];
        let mut base = build::<false, false, false>(&p[..4], &[], false, None).unwrap();
        base.local = super::super::LocalEdges::new(p.len());
        let sites = Sites::<false>::new(&p, &[], None);
        // Own the finite seed, but none of its exterior neighbors.
        let before = base.cells.clone();
        let assignment = [0, 1, 1, 1, 1];
        let deferred = base.region(&sites, &[4], 0, &assignment).unwrap();
        assert_eq!(deferred, [4]);
        assert!(base.free.is_empty() && base.stack.is_empty());
        assert_eq!(base.marks[0], FRESH);
        for (old, new) in before.iter().zip(&base.cells) {
            assert_eq!((old.sites, old.links), (new.sites, new.links));
        }
        base.marks.fill(FRESH);
        base.insert::<false, false>(&sites, deferred[0]).unwrap();
        assert_eq!(base.finite().count(), 4);
        for (id, tet) in base.cells.iter().enumerate() {
            base.check_links(id, tet).unwrap();
        }
    }

    #[test]
    fn local_insertion_and_hidden_site_need_no_replay() {
        let p = [
            [0., 0., 0.],
            [6., 0., 0.],
            [0., 6., 0.],
            [0., 0., 6.],
            [1., 1., 1.],
            [2., 1., 1.],
        ];
        let weights = [0., 0., 0., 0., 0., -100.];
        let sites = Sites::<true>::new(&p, &weights, None);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        for region in [0, 1] {
            let mut base =
                build::<true, false, false>(&p[..4], &weights[..4], false, None).unwrap();
            // Use the same capacity as a mesh seeded from all input sites.
            base.local = super::super::LocalEdges::new(p.len());
            let mut peers = [Mesh::empty(p.len(), 0)];
            let mut plans = [vec![], vec![]];
            plans[region] = vec![4, 5];
            let deferred = pool
                .install(|| base.round(&sites, &plans, &[region as u8; 6], &mut peers, region))
                .unwrap();
            assert!(deferred.iter().all(Vec::is_empty));
            assert_eq!(base.finite().count(), 4);
            assert!(
                base.finite()
                    .all(|(_, t)| t.sites.contains(&4) && !t.sites.contains(&5))
            );
        }
    }

    #[test]
    fn merged_hidden_sites_leave_only_unlinked_free_slots() {
        let mut seed = 4242u64;
        let mut draw = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let points: Vec<_> = (0..4099).map(|_| [draw(), draw(), draw()]).collect();
        let weights: Vec<_> = points.iter().map(|_| draw() * 0.05).collect();
        let n = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(4);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap();
        let m = pool
            .install(|| build::<true, false, true>(&points, &weights, true, None))
            .unwrap();
        let mut dead = vec![false; m.cells.len()];
        for &i in &m.free {
            assert!(!dead[i as usize]);
            dead[i as usize] = true;
        }
        for (i, tet) in m.cells.iter().enumerate() {
            assert_eq!(dead[i], m.marks[i] & REMOVED != 0);
            assert_ne!(m.marks[i], FOREIGN);
            if !dead[i] {
                m.check_links(i, tet).unwrap();
            }
        }
    }
}
