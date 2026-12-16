//! Benchmark-only verification of trusted TetraRex connectivity.
//! Compiled in a disposable PyO3 build under the predicates module.
use super::{Filters, recover_power};
use crate::Point;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::cmp::Ordering;

fn code(sign: Ordering) -> u8 {
    match sign {
        Ordering::Less => 1,
        Ordering::Greater => 2,
        Ordering::Equal => 3,
    }
}

fn audit<const W: bool>(
    p: &[Point],
    w: &[f64],
    cells: &[[i32; 4]],
    peers: &[i32],
    slots: &[i8],
    workers: usize,
    exact: bool,
) -> Vec<u8> {
    let f = Filters::<W>::new(p, w);
    let row = |i: usize| {
        let [a, b, c, d] = cells[i].map(|v| v as u32);
        std::array::from_fn::<_, 4, _>(|k| {
            let entry = i * 4 + k;
            let j = peers[entry];
            if j <= i as i32 {
                return 255;
            }
            let q = cells[j as usize][slots[entry] as usize] as u32;
            let ids = [a, b, c, d, q];
            code(if exact {
                recover_power::<W>(p, w, ids)
            } else {
                f.power(ids)
            })
        })
    };
    let rows: Vec<[u8; 4]> = if workers == 1 {
        (0..cells.len()).map(row).collect()
    } else {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| (0..cells.len()).into_par_iter().map(row).collect())
    };
    rows.into_flattened()
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn face_signs<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    weights: numpy::PyReadonlyArray1<'py, f64>,
    cells: PyReadonlyArray2<'py, i32>,
    peers: PyReadonlyArray2<'py, i32>,
    slots: PyReadonlyArray2<'py, i8>,
    workers: usize,
    exact: bool,
) -> PyResult<Bound<'py, PyArray1<u8>>> {
    let p = points.as_slice()?.as_chunks::<3>().0;
    let w = weights.as_slice()?;
    let c = cells.as_slice()?.as_chunks::<4>().0;
    let n = peers.as_slice()?;
    let k = slots.as_slice()?;
    if !matches!(workers, 1 | 4)
        || workers > std::thread::available_parallelism().map_or(1, usize::from)
        || points.shape() != [p.len(), 3]
        || !points.is_c_contiguous()
        || !cells.is_c_contiguous()
        || !peers.is_c_contiguous()
        || !slots.is_c_contiguous()
        || cells.shape() != [c.len(), 4]
        || peers.shape() != cells.shape()
        || slots.shape() != cells.shape()
        || (!w.is_empty() && w.len() != p.len())
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "invalid face benchmark input",
        ));
    }
    let signs = if w.is_empty() {
        audit::<false>(p, w, c, n, k, workers, exact)
    } else {
        audit::<true>(p, w, c, n, k, workers, exact)
    };
    Ok(signs.into_pyarray(py))
}
