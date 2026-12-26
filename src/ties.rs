//! Symbolic signs for exact power ties and traces for ordinary Delaunay.
use crate::{Error, Point, Result, predicates::orient};
use std::cmp::Ordering;
use std::sync::Mutex;

pub const MAX_TIE_EVENTS: usize = 600_000;

/// Four oriented defining sites, the query, and the resolved power sign.
pub type TieEvent = [i32; 6];

#[derive(Default)]
pub(crate) struct TieLog<'a> {
    pub keys: Option<&'a [u64]>,
    pub events: Mutex<Vec<TieEvent>>,
}

// Add a formal positive infinitesimal to each lifted height, in
// decreasing priority. In det[1 x y z h] the coefficient of h_i
// is (-1)^i times the orientation after deleting row i (zero-based).
// The cofactor is independent of weights and at least the query
// cofactor is nonzero for a valid finite cell.
#[cold]
pub(crate) fn symbolic_conflict(
    points: &[Point],
    keys: Option<&[u64]>,
    ids: [u32; 5],
) -> Result<bool> {
    let mut order = [0, 1, 2, 3, 4];
    order.sort_unstable_by(|&i, &j| {
        let (a, b) = (ids[i] as usize, ids[j] as usize);
        match keys {
            Some(k) => k[a].cmp(&k[b]),
            // Inputs are finite and unique. Compare signed zeros as equal.
            None => points[a].partial_cmp(&points[b]).unwrap(),
        }
    });
    for skip in order {
        let minor = std::array::from_fn(|i| ids[i + usize::from(i >= skip)]);
        let mut sign = orient(points, minor);
        if sign == Ordering::Equal {
            continue;
        }
        if skip % 2 != 0 {
            sign = sign.reverse();
        }
        return Ok(sign == Ordering::Less);
    }
    Err(Error::PowerTie(ids))
}

impl TieLog<'_> {
    #[cold]
    pub fn resolve(&self, points: &[Point], ids: [u32; 5]) -> Result<bool> {
        let conflict = symbolic_conflict(points, self.keys, ids)?;
        let [a, b, c, d, q] = ids.map(|i| i as i32);
        let mut events = self
            .events
            .lock()
            .map_err(|_| Error::Inconsistent("tie log lock"))?;
        if events.len() >= MAX_TIE_EVENTS {
            return Err(Error::Limit("tie event budget"));
        }
        events.push([a, b, c, d, q, if conflict { -1 } else { 1 }]);
        Ok(conflict)
    }
}
