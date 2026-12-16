// Compare independent frames without a Python scheduler, input copies or
// serialization inside the timer. Each frame uses the one-core constructor.
#![forbid(unsafe_code)]

use std::io::{self, Read};
use std::thread;
use std::time::Instant;
use t_rux::{Outputs, Point, Triangulation, triangulate};

struct Frame {
    points: Vec<Point>,
    weights: Option<Vec<f64>>,
    cells: Vec<[i32; 4]>,
    hidden: Vec<i32>,
}

fn read<const N: usize>(input: &mut impl Read) -> [u8; N] {
    let mut buf = [0; N];
    input.read_exact(&mut buf).unwrap();
    buf
}

fn construct(frames: &[Frame]) -> Vec<Triangulation> {
    frames
        .iter()
        .map(|f| {
            triangulate(
                &f.points,
                f.weights.as_deref(),
                Outputs::SIMPLICES | Outputs::HIDDEN,
                1,
            )
            .unwrap()
        })
        .collect()
}

fn main() {
    let mut input = io::stdin().lock();
    let [batch, n, weighted, repeats] =
        std::array::from_fn(|_| u32::from_le_bytes(read(&mut input)) as usize);
    assert!((1..=256).contains(&batch) && (4..=t_rux::MAX_SITES).contains(&n) && weighted <= 1);
    assert!((1..=32).contains(&repeats));
    let frames: Vec<_> = (0..batch)
        .map(|_| {
            let points = (0..n)
                .map(|_| std::array::from_fn(|_| f64::from_le_bytes(read(&mut input))))
                .collect();
            let weights = (weighted == 1).then(|| {
                (0..n)
                    .map(|_| f64::from_le_bytes(read(&mut input)))
                    .collect()
            });
            let m = u32::from_le_bytes(read(&mut input)) as usize;
            let h = u32::from_le_bytes(read(&mut input)) as usize;
            assert!(m <= t_rux::MAX_CELLS && h <= n);
            let cells = (0..m)
                .map(|_| std::array::from_fn(|_| i32::from_le_bytes(read(&mut input))))
                .collect();
            let hidden = (0..h)
                .map(|_| i32::from_le_bytes(read(&mut input)))
                .collect();
            Frame {
                points,
                weights,
                cells,
                hidden,
            }
        })
        .collect();
    assert_eq!(input.read(&mut [0]).unwrap(), 0);
    let mut schedules = vec![1, 2, 4];
    schedules.retain(|&k| k <= batch);
    assert!(*schedules.last().unwrap() <= thread::available_parallelism().unwrap().get());
    for round in 0..=repeats {
        for &workers in &schedules {
            let start = Instant::now();
            let meshes = if workers == 1 {
                construct(&frames)
            } else {
                thread::scope(|scope| {
                    let mut groups = frames.chunks(frames.len().div_ceil(workers));
                    let first = groups.next().unwrap();
                    let jobs: Vec<_> = groups.map(|g| scope.spawn(move || construct(g))).collect();
                    let mut results = construct(first);
                    for job in jobs {
                        results.extend(job.join().unwrap());
                    }
                    results
                })
            };
            let elapsed = start.elapsed().as_nanos();
            assert_eq!(meshes.len(), frames.len());
            for (mesh, f) in meshes.iter().zip(&frames) {
                assert_eq!(mesh.simplices.as_ref().unwrap(), &f.cells);
                assert_eq!(mesh.hidden.as_ref().unwrap(), &f.hidden);
            }
            if round != 0 {
                println!("{workers} {elapsed}");
            }
        }
        schedules.rotate_left(1);
    }
}
