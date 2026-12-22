const LEAF_CAPACITY: usize = 16;

type Coordinates = [i128; 3];

struct Site {
    id: usize,
    point: Coordinates,
}

struct Node {
    first: usize,
    end: usize,
    low: Coordinates,
    high: Coordinates,
    children: Option<[usize; 2]>,
}

/// An immutable range index for sites on one three-dimensional integer lattice.
///
/// Coordinates and query bounds use the same lattice. IDs are supplied by the
/// caller and are emitted once per matching entry, in unspecified order. The
/// index keeps coincident entries and uses closed, exact comparisons.
/// Positions and box bounds use signed 128-bit integers. Squared ball radii
/// use unsigned 128-bit integers in squared lattice units. Callers with
/// wider inputs must retain an arbitrary-precision query path.
pub struct LatticeBoxIndex {
    sites: Vec<Site>,
    nodes: Vec<Node>,
}

impl LatticeBoxIndex {
    /// Build an index from caller IDs and lattice coordinates.
    pub fn new(sites: impl IntoIterator<Item = (usize, [i128; 3])>) -> Self {
        let sites: Vec<_> = sites
            .into_iter()
            .map(|(id, point)| Site { id, point })
            .collect();
        let mut index = Self {
            sites,
            nodes: Vec::new(),
        };
        if !index.sites.is_empty() {
            index.build(0, index.sites.len());
        }
        index
    }

    /// Visit all sites inside the inclusive box. Reversed bounds give no hits.
    pub fn for_each_in_box(&self, low: [i128; 3], high: [i128; 3], mut visit: impl FnMut(usize)) {
        if !self.nodes.is_empty() && (0..3).all(|d| low[d] <= high[d]) {
            self.visit(0, &low, &high, &mut visit);
        }
    }

    /// Visit sites within at least one closed ball of the given squared radius.
    /// The centers and sites use the same lattice. An entry in intersecting
    /// balls is visited once. An empty list has no hits. Squared distances
    /// exceeding the maximum squared radius are rejected without overflow.
    pub fn for_each_in_balls(
        &self,
        centers: &[[i128; 3]],
        radius_squared: u128,
        mut visit: impl FnMut(usize),
    ) {
        if !self.nodes.is_empty() {
            self.visit_balls(0, centers, radius_squared, &mut visit);
        }
    }

    fn visit_balls(
        &self,
        id: usize,
        centers: &[Coordinates],
        radius_squared: u128,
        visit: &mut impl FnMut(usize),
    ) {
        let node = &self.nodes[id];
        let intersects = |center: &Coordinates, low: &Coordinates, high: &Coordinates| {
            (0..3)
                .try_fold(radius_squared, |left, d| {
                    let delta = center[d].abs_diff(center[d].clamp(low[d], high[d]));
                    // An overflowing square already exceeds any u128 radius.
                    left.checked_sub(delta.checked_mul(delta)?)
                })
                .is_some()
        };
        if !centers.iter().any(|p| intersects(p, &node.low, &node.high)) {
            return;
        }
        if let Some([left, right]) = node.children {
            self.visit_balls(left, centers, radius_squared, visit);
            self.visit_balls(right, centers, radius_squared, visit);
            return;
        }
        for site in &self.sites[node.first..node.end] {
            if centers
                .iter()
                .any(|p| intersects(p, &site.point, &site.point))
            {
                visit(site.id);
            }
        }
    }

    fn build(&mut self, first: usize, end: usize) -> usize {
        let points = &mut self.sites[first..end];
        let mut low = points[0].point;
        let mut high = low;
        for site in &points[1..] {
            for d in 0..3 {
                low[d] = low[d].min(site.point[d]);
                high[d] = high[d].max(site.point[d]);
            }
        }
        let id = self.nodes.len();
        self.nodes.push(Node {
            first,
            end,
            low,
            high,
            children: None,
        });
        if points.len() > LEAF_CAPACITY {
            let axis = (0..3).max_by_key(|&d| high[d].abs_diff(low[d])).unwrap();
            let mid = points.len() / 2;
            points.select_nth_unstable_by_key(mid, |s| (s.point[axis], s.id));
            let left = self.build(first, first + mid);
            let right = self.build(first + mid, end);
            self.nodes[id].children = Some([left, right]);
        }
        id
    }

    fn visit(
        &self,
        id: usize,
        low: &Coordinates,
        high: &Coordinates,
        visit: &mut impl FnMut(usize),
    ) {
        let node = &self.nodes[id];
        if (0..3).any(|d| high[d] < node.low[d] || node.high[d] < low[d]) {
            return;
        }
        let sites = &self.sites[node.first..node.end];
        if (0..3).all(|d| low[d] <= node.low[d] && node.high[d] <= high[d]) {
            for site in sites {
                visit(site.id);
            }
            return;
        }
        if let Some([left, right]) = node.children {
            self.visit(left, low, high, visit);
            self.visit(right, low, high, visit);
            return;
        }
        for site in sites {
            if (0..3).all(|d| low[d] <= site.point[d] && site.point[d] <= high[d]) {
                visit(site.id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squared_distance_checks_the_full_unsigned_radius_range() {
        let delta = i128::from(u64::MAX);
        let leg = 1_i128 << 32;
        let radius = u128::from(u64::MAX).pow(2);
        let index = LatticeBoxIndex::new([
            (3, [delta, 0, 0]),
            (4, [delta, leg, 0]),
            (5, [delta, leg, leg]),
            (6, [i128::MIN, 0, 0]),
        ]);
        let sorted_hits = |radius| {
            let mut hits = Vec::new();
            index.for_each_in_balls(&[[0; 3], [0; 3]], radius, |i| hits.push(i));
            hits.sort_unstable();
            hits
        };
        assert!(sorted_hits(radius - 1).is_empty());
        assert_eq!(sorted_hits(radius), [3]);
        assert_eq!(sorted_hits(u128::MAX), [3, 4]);
    }

    #[test]
    fn closed_balls_match_a_scan_with_overlapping_and_extreme_centers() {
        let points: Vec<_> = (0..75).map(|i| [i - 33, i % 7, i % 11]).collect();
        let index = LatticeBoxIndex::new(points.iter().copied().enumerate());
        let centers = [[0, 0, 0], [2, 3, 4], [i128::MIN, 0, 0]];
        for radius in [0, 1, 10, 100, 10_000, u128::MAX] {
            let mut hits = Vec::new();
            index.for_each_in_balls(&centers, radius, |id| hits.push(id));
            hits.sort_unstable();
            let expected: Vec<_> = points
                .iter()
                .enumerate()
                .filter_map(|(id, p)| {
                    // The extreme center is farther away than sqrt(u128::MAX).
                    centers[..2]
                        .iter()
                        .any(|c| {
                            (0..3).map(|d| (p[d] - c[d]).pow(2)).sum::<i128>() as u128 <= radius
                        })
                        .then_some(id)
                })
                .collect();
            assert_eq!(hits, expected);
        }
    }

    #[test]
    fn exact_closed_queries_match_a_scan_across_tree_boundaries() {
        let mut sites: Vec<_> = (-9..=9)
            .flat_map(|x| (-8..=8).map(move |y| [x, y, x * y]))
            .enumerate()
            .collect();
        sites.extend([
            (1100, [0, 0, 0]),
            (1101, [0, 0, 0]),
            (1102, [i128::MIN, 0, i128::MAX]),
            (1103, [i128::MAX, 0, i128::MIN]),
        ]);
        let index = LatticeBoxIndex::new(sites.iter().copied());
        let check = |low: Coordinates, high: Coordinates| {
            let mut hits = Vec::new();
            index.for_each_in_box(low, high, |id| hits.push(id));
            hits.sort_unstable();
            let expected: Vec<_> = sites
                .iter()
                .filter(|(_, p)| (0..3).all(|d| low[d] <= p[d] && p[d] <= high[d]))
                .map(|&(id, _)| id)
                .collect();
            assert_eq!(hits, expected);
        };
        check([i128::MIN; 3], [i128::MAX; 3]);
        check([i128::MIN, 0, i128::MAX], [i128::MIN, 0, i128::MAX]);
        check([i128::MAX, 0, i128::MIN], [i128::MAX, 0, i128::MIN]);
        check([0; 3], [0; 3]);
        check([1; 3], [0; 3]);
        for x in -12..=12 {
            for y in -11..=11 {
                check([x, y, -40], [x + 5, y + 3, 23]);
            }
        }
        let empty = LatticeBoxIndex::new([]);
        empty.for_each_in_box([0; 3], [0; 3], |_| panic!("unexpected site"));
    }
}
