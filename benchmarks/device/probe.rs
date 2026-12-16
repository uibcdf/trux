//! Test-only recording and replay in a disposable copy of the Rust crate.
use super::{Filters, exact_power};
use crate::{Outputs, Point};
use rayon::prelude::*;
use std::cell::RefCell;
use std::cmp::Ordering;
use std::io::{BufWriter, Write};
use std::time::Instant;

type Query = [u32; 5];
thread_local! {
    static QUERIES: RefCell<Vec<Query>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn record(ids: Query) {
    QUERIES.with_borrow_mut(|q| q.push(ids));
}

fn code(sign: Ordering) -> u8 {
    match sign {
        Ordering::Less => 1,
        Ordering::Greater => 2,
        Ordering::Equal => 3,
    }
}

fn exact<const W: bool>(p: &[Point], w: &[f64], ids: Query) -> u8 {
    let weights = if W {
        ids.map(|i| w[i as usize])
    } else {
        [0.; 5]
    };
    code(exact_power(ids.map(|i| p[i as usize]), weights))
}

fn replay<const W: bool>(prefix: &str, adversarial: bool) {
    let raw = std::fs::read(format!("{prefix}.points")).unwrap();
    assert_eq!(raw.len() % 32, 0);
    let mut p = Vec::new();
    let mut w = Vec::new();
    for row in raw.chunks_exact(32) {
        let xyzw: [f64; 4] =
            std::array::from_fn(|i| f64::from_le_bytes(row[8 * i..][..8].try_into().unwrap()));
        p.push([xyzw[0], xyzw[1], xyzw[2]]);
        if W {
            w.push(xyzw[3]);
        } else {
            assert_eq!(xyzw[3], 0.);
        }
    }
    let queries = if adversarial {
        let mut queries = Vec::new();
        assert_eq!(p.len() % 5, 0);
        for k in (0..p.len()).step_by(5) {
            crate::validate(&p[k..k + 5], if W { &w[k..k + 5] } else { &[] }).unwrap();
            let ids: Query = std::array::from_fn(|i| (k + i) as u32);
            queries.push(ids);
            let mut reverse = ids;
            reverse.swap(1, 2);
            queries.push(reverse);
        }
        queries
    } else {
        crate::validate(&p, &w).unwrap();
        let mesh = crate::mesh::build::<W, false, false>(&p, &w, false, None).unwrap();
        let out = if W {
            Outputs::REGULAR
        } else {
            Outputs::MINIMAL
        };
        let result = mesh.emit(&p, W, out, 1).unwrap();
        let mut cells = BufWriter::new(std::fs::File::create(format!("{prefix}.cells")).unwrap());
        for row in result.simplices.unwrap() {
            for site in row {
                cells.write_all(&site.to_le_bytes()).unwrap();
            }
        }
        cells.flush().unwrap();
        QUERIES.with_borrow_mut(std::mem::take)
    };
    assert!(!queries.is_empty());
    let oracle: Vec<_> = queries
        .par_iter()
        .map(|&ids| exact::<W>(&p, &w, ids))
        .collect();
    let f = Filters::<W>::new(&p, &w);
    let apply = |&ids: &Query| code(f.power(ids));
    let mut packet = BufWriter::new(std::fs::File::create(format!("{prefix}.trace")).unwrap());
    for header in [p.len() as u32, queries.len() as u32, u32::from(W)] {
        packet.write_all(&header.to_le_bytes()).unwrap();
    }
    packet.write_all(&raw).unwrap();
    for ids in &queries {
        for i in ids {
            packet.write_all(&i.to_le_bytes()).unwrap();
        }
    }
    packet.write_all(&oracle).unwrap();
    packet.flush().unwrap();
    let mut one = Vec::new();
    let mut pool = Vec::new();
    for r in 0..=12 {
        for parallel in [r % 2 == 1, r % 2 == 0] {
            let start = Instant::now();
            let signs: Vec<u8> = if parallel {
                queries.par_iter().map(apply).collect()
            } else {
                queries.iter().map(apply).collect()
            };
            let ns = start.elapsed().as_nanos();
            if r != 0 {
                if parallel { &mut pool } else { &mut one }.push(ns);
            }
            assert_eq!(signs, oracle);
        }
    }
    let threads = rayon::current_num_threads();
    let sites = p.len();
    let count = queries.len();
    let zeros = oracle.iter().filter(|&&s| s == 3).count();
    eprintln!(
        r#"{{"sites":{sites},"weighted":{W},"queries":{count},"zeros":{zeros},"threads":{threads},"serial_ns":{one:?},"pool_ns":{pool:?}}}"#
    );
}

#[test]
fn capture() {
    let prefix = std::env::var("TRX_PREFIX").unwrap();
    let adversarial = std::env::var_os("TRX_ADVERSARIAL").is_some();
    if std::env::var_os("TRX_WEIGHTED").is_some() {
        replay::<true>(&prefix, adversarial);
    } else {
        replay::<false>(&prefix, adversarial);
    }
}
