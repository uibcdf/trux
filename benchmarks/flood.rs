//! Included only in a disposable test crate by flood_trace.py.
//! One independent process per input, geometry, schedule and build.
use crate::{Outputs, Point};
use std::io::{BufWriter, Write};
use std::sync::{Mutex, MutexGuard, OnceLock};

#[derive(Default)]
pub(crate) struct Attempt {
    local: bool,
    pub(crate) pops: usize,
    pub(crate) expanded: usize,
    pub(crate) visits: Vec<u32>,
    pub(crate) candidates: usize,
    pub(crate) faces: usize,
    pub(crate) boundary_ns: usize,
    pub(crate) cone_ns: usize,
    pub(crate) finite_faces: usize,
    pub(crate) check_ns: usize,
}

type Sites = Vec<Mutex<Vec<Attempt>>>;
static LOG: OnceLock<Sites> = OnceLock::new();

pub(crate) fn begin(site: u32, local: bool) -> MutexGuard<'static, Vec<Attempt>> {
    let mut attempts = LOG.get().unwrap()[site as usize].lock().unwrap();
    // Only a local deferral can generate a second attempt on a site.
    assert!(attempts.is_empty() || (!local && attempts.len() == 1 && attempts[0].local));
    attempts.push(Attempt {
        local,
        ..Default::default()
    });
    attempts
}

#[test]
fn capture() {
    let env = |key| std::env::var(key).unwrap();
    let data = std::fs::read(env("TRX_POINTS")).unwrap();
    assert_eq!(data.len() % 32, 0);
    let mut points: Vec<Point> = Vec::new();
    let mut weights = Vec::new();
    for site in data.chunks_exact(32) {
        let value = |i: usize| f64::from_le_bytes(site[i * 8..i * 8 + 8].try_into().unwrap());
        points.push([value(0), value(1), value(2)]);
        weights.push(value(3));
    }
    let weighted = env("TRX_MODE") == "weighted";
    let weights = weighted.then_some(weights.as_slice());
    let outputs = if weighted {
        Outputs::REGULAR
    } else {
        Outputs::MINIMAL
    };
    let workers = env("TRX_WORKERS").parse::<usize>().unwrap();
    assert!(
        LOG.set((0..points.len()).map(|_| Mutex::default()).collect())
            .is_ok()
    );
    let result = if workers == 1 {
        crate::triangulate(&points, weights, outputs, 1)
    } else {
        crate::triangulate_spatial(&points, weights, outputs, workers)
    }
    .unwrap();

    let mut cells = BufWriter::new(std::fs::File::create(env("TRX_CELLS")).unwrap());
    for row in result.simplices.unwrap() {
        for i in row {
            cells.write_all(&i.to_le_bytes()).unwrap();
        }
    }
    cells.flush().unwrap();

    // Normalize task completion order by site. Within a site preserve
    // attempt boundaries, first-visit order and the subsequence of removals.
    let mut trace = BufWriter::new(std::fs::File::create(env("TRX_VISITS")).unwrap());
    let mut totals = [[0usize; 10]; 3];
    for (q, site) in LOG.get().unwrap().iter().enumerate() {
        let attempts = site.lock().unwrap();
        for (attempt, record) in attempts.iter().enumerate() {
            let phase = if record.local { 1 } else { attempt * 2 };
            let row = &mut totals[phase];
            row[0] += 1;
            row[1] += record.pops;
            row[2] += record.visits.len();
            row[3] += record.expanded;
            row[4] += record.candidates;
            row[5] += record.faces;
            row[6] += record.boundary_ns;
            row[7] += record.cone_ns;
            row[8] += record.finite_faces;
            row[9] += record.check_ns;
            for word in [q as u32, phase as u32, record.visits.len() as u32]
                .into_iter()
                .chain(record.visits.iter().copied())
            {
                trace.write_all(&word.to_le_bytes()).unwrap();
            }
        }
    }
    trace.flush().unwrap();
    assert_eq!(totals[0][0] + totals[1][0] + 4, points.len());
    eprintln!(
        r#"{{"initial":{:?},"local":{:?},"replay":{:?}}}"#,
        totals[0], totals[1], totals[2]
    );
}
