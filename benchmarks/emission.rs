//! CPU diagnostic for a disposable source copy. See the emission study.
use super::*;
use std::{hint::black_box, time::Instant};

#[test]
fn emission_phases() {
    let bytes = std::fs::read(std::env::var("EMISSION_INPUT").unwrap()).unwrap();
    assert_eq!(bytes.len() % 24, 0);
    let p: Vec<Point> = bytes
        .chunks_exact(24)
        .map(|row| {
            std::array::from_fn(|k| f64::from_le_bytes(row[8 * k..8 * k + 8].try_into().unwrap()))
        })
        .collect();
    let mut weights = Vec::new();
    let (mesh, profile, names): (_, _, &[&str]) =
        if let Some(file) = std::env::var_os("EMISSION_WEIGHTS") {
            let raw = std::fs::read(file).unwrap();
            assert_eq!(raw.len(), p.len() * 8);
            weights.extend(
                raw.chunks_exact(8)
                    .map(|b| f64::from_le_bytes(b.try_into().unwrap())),
            );
            crate::validate(&p, &weights).unwrap();
            (
                build::<true, false, false>(&p, &weights, false, None).unwrap(),
                Outputs::REGULAR,
                &["reciprocal", "keys", "regular"],
            )
        } else {
            crate::validate(&p, &[]).unwrap();
            (
                build::<false, false, false>(&p, &[], false, None).unwrap(),
                Outputs::TOPOLOGY,
                &[
                    "reciprocal",
                    "rows",
                    "connectivity",
                    "faces",
                    "edges",
                    "topology",
                ],
            )
        };
    let weighted = profile == Outputs::REGULAR;
    let count = mesh.finite().count();
    let mut translated = vec![-1; mesh.cells.len()];
    for (row, (cell, _)) in mesh.finite().enumerate() {
        translated[cell] = row as i32;
    }
    let copy = || {
        let mut target = Mesh::empty(p.len(), mesh.cells.len());
        target.cells.extend_from_slice(&mesh.cells);
        target.free.extend_from_slice(&mesh.free);
        target.marks.extend_from_slice(&mesh.marks);
        target
    };
    let reference = copy().emit(&p, weighted, profile, 1).unwrap();
    let mut results = vec![Vec::new(); names.len()];
    for round in 0..=12 {
        for i in 0..names.len() {
            let k = (round + i) % names.len();
            let elapsed = match names[k] {
                "reciprocal" => {
                    let start = Instant::now();
                    for (cell, tet) in mesh.finite() {
                        mesh.check_links(cell, tet).unwrap();
                    }
                    start.elapsed()
                }
                "keys" => {
                    let start = Instant::now();
                    let mut keys = Vec::with_capacity(mesh.cells.len());
                    let mut sites = vec![false; p.len()];
                    for (_, tet) in mesh.finite() {
                        for v in tet.sites {
                            sites[v as usize] = true;
                        }
                        keys.push(cell_key(tet.sites));
                    }
                    let dt = start.elapsed();
                    keys.sort_unstable();
                    let rows: Vec<_> = keys.into_iter().map(cell_sites).collect();
                    let hidden: Vec<_> = sites
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &seen)| (!seen).then_some(i as i32))
                        .collect();
                    assert_eq!(&rows, reference.simplices.as_ref().unwrap());
                    assert_eq!(&hidden, reference.hidden.as_ref().unwrap());
                    dt
                }
                "rows" => {
                    let start = Instant::now();
                    let mut ids = vec![-1; mesh.cells.len()];
                    let mut sites = vec![false; p.len()];
                    let mut rows = Vec::with_capacity(mesh.cells.len());
                    for (cell, tet) in mesh.finite() {
                        ids[cell] = rows.len() as i32;
                        for v in tet.sites {
                            sites[v as usize] = true;
                        }
                        rows.push(tet.sites.map(|v| v as i32));
                    }
                    let dt = start.elapsed();
                    assert_eq!(ids, translated);
                    assert!(!sites.contains(&false));
                    assert_eq!(&rows, reference.simplices.as_ref().unwrap());
                    dt
                }
                "connectivity" | "faces" => {
                    let mut result = Triangulation::default();
                    let out = if names[k] == "connectivity" {
                        Outputs::CONNECTIVITY
                    } else {
                        Outputs::TOPOLOGY
                    };
                    let start = Instant::now();
                    mesh.emit_links(black_box(out), count, Some(&translated), true, &mut result);
                    let dt = start.elapsed();
                    assert_eq!(result.neighbors, reference.neighbors);
                    assert_eq!(result.neighbor_slots, reference.neighbor_slots);
                    if names[k] == "faces" {
                        assert_eq!(result.faces, reference.faces);
                    }
                    dt
                }
                "edges" => {
                    let start = Instant::now();
                    let edges = edge_table(
                        mesh.finite().map(|(_, t)| t.sites.map(|v| v as i32)),
                        count,
                        p.len(),
                    );
                    let dt = start.elapsed();
                    assert_eq!(&edges, reference.edges.as_ref().unwrap());
                    dt
                }
                _ => {
                    let target = copy();
                    let start = Instant::now();
                    let result = target.emit(&p, weighted, black_box(profile), 1).unwrap();
                    let dt = start.elapsed();
                    assert_eq!(result.faces, reference.faces);
                    assert_eq!(result.edges, reference.edges);
                    assert_eq!(result.neighbors, reference.neighbors);
                    assert_eq!(result.neighbor_slots, reference.neighbor_slots);
                    assert_eq!(result.simplices, reference.simplices);
                    assert_eq!(result.hidden, reference.hidden);
                    dt
                }
            };
            if round > 0 {
                results[k].push(elapsed.as_nanos());
            }
        }
    }
    for (phase, ns) in names.iter().zip(results) {
        eprintln!(
            r#"{{"sites":{},"cells":{count},"weighted":{weighted},"phase":"{phase}","ns":{ns:?}}}"#,
            p.len()
        );
    }
}
