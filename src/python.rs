//! The named unit wrappers snapshot before detaching from Python. Transfer
//! the resulting vectors to NumPy without rebuilding the topology in Python.
use crate::{
    Error, Locator, MAX_SITES, Outputs, Point, Tables, delaunay, regular, triangulate,
    triangulate_dual, triangulate_pair, triangulate_spatial,
};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

pyo3::create_exception!(_native, GeometryError, PyValueError);
pyo3::create_exception!(_native, EngineError, PyRuntimeError);

fn err(e: Error) -> PyErr {
    let error = match e {
        Error::Limit(_) | Error::Inconsistent(_) => EngineError::new_err(e.to_string()),
        _ => GeometryError::new_err(e.to_string()),
    };
    let attrs = Python::attach(|py| -> PyResult<()> {
        let value = error.value(py);
        value.setattr("category", e.category())?;
        value.setattr("code", e.code())?;
        value.setattr(
            "site_indices",
            pyo3::types::PyTuple::new(py, e.site_indices().iter().copied())?,
        )?;
        if let Error::PowerTie([a, b, c, d, q]) = e {
            value.setattr("generating_sites", (a, b, c, d))?;
            value.setattr("tested_site", q)?;
        }
        Ok(())
    });
    attrs.err().unwrap_or(error)
}

fn point_slice<'a>(points: &'a PyReadonlyArray2<'_, f64>, sites: bool) -> PyResult<&'a [Point]> {
    let shape = points.shape();
    if sites && shape[0] > MAX_SITES {
        return Err(err(Error::SiteLimit));
    }
    if sites && shape[0] < 4 {
        return Err(err(Error::Invalid("expected 4 to 40000 sites")));
    }
    if shape[1] != 3 || !points.is_c_contiguous() {
        return Err(err(Error::Invalid(
            "expected C-contiguous points of shape (n, 3)",
        )));
    }
    Ok(points.as_slice()?.as_chunks::<3>().0)
}

fn weight_slice<'a>(weights: &'a PyReadonlyArray1<'_, f64>) -> PyResult<&'a [f64]> {
    if !weights.is_c_contiguous() {
        return Err(err(Error::Invalid("expected contiguous weights")));
    }
    Ok(weights.as_slice()?)
}

type Matrix<'py, T = i32> = Bound<'py, PyArray2<T>>;
fn matrix<T: numpy::Element, const N: usize>(
    py: Python<'_>,
    rows: Vec<[T; N]>,
) -> PyResult<Matrix<'_, T>> {
    let n = rows.len();
    rows.into_flattened().into_pyarray(py).reshape([n, N])
}

type MeshArrays<'py> = (
    Matrix<'py>,
    Matrix<'py>,
    Matrix<'py, i8>,
    Option<(Matrix<'py>, Matrix<'py>)>,
    Option<(Matrix<'py>, Matrix<'py>)>,
);
type RegularArrays<'py> = (Matrix<'py>, Bound<'py, PyArray1<i32>>);

#[pyfunction]
fn delaunay_nm<'py>(
    py: Python<'py>,
    points_nm: PyReadonlyArray2<'py, f64>,
    faces: bool,
    edges: bool,
) -> PyResult<MeshArrays<'py>> {
    let points = point_slice(&points_nm, true)?.to_vec();
    let mesh = py
        .detach(move || delaunay(&points, Tables { faces, edges }))
        .map_err(err)?;
    let faces = mesh
        .faces
        .map(|f| table(py, f.vertices, f.ids))
        .transpose()?;
    let edges = mesh
        .edges
        .map(|e| table(py, e.vertices, e.ids))
        .transpose()?;
    Ok((
        matrix(py, mesh.oriented_simplices)?,
        matrix(py, mesh.neighbors)?,
        matrix(py, mesh.neighbor_slots)?,
        faces,
        edges,
    ))
}

#[pyfunction]
fn regular_angstrom<'py>(
    py: Python<'py>,
    points_angstrom: PyReadonlyArray2<'py, f64>,
    weights_angstrom2: PyReadonlyArray1<'py, f64>,
) -> PyResult<RegularArrays<'py>> {
    let points = point_slice(&points_angstrom, true)?.to_vec();
    if weights_angstrom2.shape()[0] != points.len() {
        return Err(err(Error::Invalid(
            "expected one contiguous weight per site",
        )));
    }
    let weights = weight_slice(&weights_angstrom2)?.to_vec();
    let mesh = py.detach(move || regular(&points, &weights)).map_err(err)?;
    Ok((matrix(py, mesh.simplices)?, mesh.hidden.into_pyarray(py)))
}

type Table<'py> = Option<(Matrix<'py>, Matrix<'py>)>;
type Selected<'py> = (
    Option<Matrix<'py>>,
    Option<Matrix<'py>>,
    Option<Matrix<'py, i8>>,
    Table<'py>,
    Table<'py>,
    Option<Matrix<'py>>,
    Option<Bound<'py, PyArray1<i32>>>,
    Option<PyLocator>,
    Option<Bound<'py, PyArray1<u8>>>,
);

#[pyclass(frozen, name = "Locator", module = "trux._native")]
struct PyLocator(Locator);

#[pymethods]
impl PyLocator {
    /// Logical byte count of retained geometry.
    #[getter]
    fn nbytes(&self) -> usize {
        self.0.nbytes()
    }

    fn locate<'py>(
        &self,
        py: Python<'py>,
        queries: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(Matrix<'py>, Matrix<'py, f64>)> {
        let locations = self.0.locate(point_slice(&queries, false)?).map_err(err)?;
        Ok((
            matrix(py, locations.indices)?,
            matrix(py, locations.weights)?,
        ))
    }

    fn locate_incident<'py>(
        &self,
        py: Python<'py>,
        queries: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<IncidentArrays<'py>> {
        let hits = self
            .0
            .locate_incident(point_slice(&queries, false)?)
            .map_err(err)?;
        let status: Vec<_> = hits.status.into_iter().map(|value| value as u8).collect();
        Ok((
            hits.offsets.into_pyarray(py),
            hits.cells.into_pyarray(py),
            hits.zero_masks.into_pyarray(py),
            status.into_pyarray(py),
        ))
    }
}

type IncidentArrays<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<u8>>,
    Bound<'py, PyArray1<u8>>,
);

// Private host worker for the cooperative trajectory experiment. Borrowing
// requires the GIL in selected(). Here only owned buffers cross detach().
#[pyfunction(name = "_host_frame", signature=(points,weights=None))]
fn host_frame<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<RegularArrays<'py>> {
    let points = point_slice(&points, true)?.to_vec();
    let weights = weights
        .as_ref()
        .map(|w| {
            if w.shape()[0] != points.len() {
                return Err(err(Error::Invalid("expected one weight per site")));
            }
            Ok(weight_slice(w)?.to_vec())
        })
        .transpose()?;
    let outputs = Outputs::SIMPLICES | Outputs::HIDDEN;
    let result = py
        .detach(move || triangulate(&points, weights.as_deref(), outputs, 1))
        .map_err(err)?;
    match (result.simplices, result.hidden) {
        (Some(cells), Some(hidden)) => Ok((matrix(py, cells)?, hidden.into_pyarray(py))),
        _ => Err(err(Error::Inconsistent("missing frame outputs"))),
    }
}

// Borrow the two C-contiguous buffers only for the synchronous call.
// Python remains attached. The locator owns all data it retains.
#[pyfunction(name="triangulate", signature=(points, weights, mask, threads, dual=false, spatial=false))]
fn selected<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
    mask: u16,
    threads: usize,
    dual: bool,
    spatial: bool,
) -> PyResult<Selected<'py>> {
    let points = point_slice(&points, true)?;
    let weights = weights.as_ref().map(weight_slice).transpose()?;
    let out = Outputs::from_mask(mask).map_err(err)?;
    let result = if spatial {
        if dual {
            return Err(err(Error::Invalid("choose one CPU schedule")));
        }
        triangulate_spatial(points, weights, out, threads)
    } else if dual {
        if threads != 2 {
            return Err(err(Error::Invalid("cpu_dual requires threads=2")));
        }
        triangulate_dual(points, weights, out)
    } else {
        triangulate(points, weights, out, threads)
    }
    .map_err(err)?;
    arrays(py, result)
}

#[pyfunction(signature=(points,mask,threads,execution,keys=None))]
fn symbolic<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    mask: u16,
    threads: usize,
    execution: &str,
    keys: Option<PyReadonlyArray1<'py, u64>>,
) -> PyResult<(Selected<'py>, Matrix<'py>)> {
    use crate::Execution;
    let points = point_slice(&points, true)?;
    let out = Outputs::from_mask(mask).map_err(err)?;
    let mode = match execution {
        "cpu" => Execution::Cpu(threads),
        "cpu_dual" if threads == 2 => Execution::Dual,
        "cpu_dual" => return Err(err(Error::Invalid("cpu_dual requires threads=2"))),
        "cpu_spatial" => Execution::Spatial(threads),
        _ => return Err(err(Error::Invalid("unknown execution mode"))),
    };
    let keys = keys
        .as_ref()
        .map(|k| {
            k.as_slice()
                .map_err(|_| err(Error::Invalid("expected contiguous site keys")))
        })
        .transpose()?;
    let (result, events) = crate::triangulate_symbolic(points, keys, out, mode).map_err(err)?;
    Ok((arrays(py, result)?, matrix(py, events)?))
}

#[pyfunction(name="triangulate_pair", signature=(first, second, weights, mask))]
fn selected_pair<'py>(
    py: Python<'py>,
    first: PyReadonlyArray2<'py, f64>,
    second: PyReadonlyArray2<'py, f64>,
    weights: Option<(PyReadonlyArray1<'py, f64>, PyReadonlyArray1<'py, f64>)>,
    mask: u16,
) -> PyResult<(Selected<'py>, Selected<'py>)> {
    let points = [point_slice(&first, true)?, point_slice(&second, true)?];
    let weights = match &weights {
        Some((a, b)) => Some([weight_slice(a)?, weight_slice(b)?]),
        None => None,
    };
    let out = Outputs::from_mask(mask).map_err(err)?;
    let [a, b] = triangulate_pair(points, weights, out).map_err(err)?;
    Ok((arrays(py, a)?, arrays(py, b)?))
}

fn arrays(py: Python<'_>, result: crate::Triangulation) -> PyResult<Selected<'_>> {
    Ok((
        result.simplices.map(|v| matrix(py, v)).transpose()?,
        result.neighbors.map(|v| matrix(py, v)).transpose()?,
        result.neighbor_slots.map(|v| matrix(py, v)).transpose()?,
        result
            .faces
            .map(|f| table(py, f.vertices, f.ids))
            .transpose()?,
        result
            .edges
            .map(|e| table(py, e.vertices, e.ids))
            .transpose()?,
        result.boundary_faces.map(|v| matrix(py, v)).transpose()?,
        result.hidden.map(|v| v.into_pyarray(py)),
        result.locator.map(PyLocator),
        result.face_labels.map(|labels| {
            let encoded: Vec<_> = labels.into_iter().map(|label| label as u8).collect();
            encoded.into_pyarray(py)
        }),
    ))
}

fn table<const N: usize, const M: usize>(
    py: Python<'_>,
    vertices: Vec<[i32; N]>,
    ids: Vec<[i32; M]>,
) -> PyResult<(Matrix<'_>, Matrix<'_>)> {
    Ok((matrix(py, vertices)?, matrix(py, ids)?))
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("GeometryError", m.py().get_type::<GeometryError>())?;
    m.add("EngineError", m.py().get_type::<EngineError>())?;
    m.add("VERSION", env!("CARGO_PKG_VERSION"))?;
    m.add("MAX_SITES", MAX_SITES)?;
    m.add("MAX_CELLS", crate::MAX_CELLS)?;
    m.add("MAX_WALK_STEPS", crate::MAX_WALK_STEPS)?;
    m.add("MAX_TIE_EVENTS", crate::MAX_TIE_EVENTS)?;
    m.add_function(wrap_pyfunction!(symbolic, m)?)?;
    m.add_class::<PyLocator>()?;
    m.add_function(wrap_pyfunction!(selected, m)?)?;
    m.add_function(wrap_pyfunction!(host_frame, m)?)?;
    m.add_function(wrap_pyfunction!(selected_pair, m)?)?;
    let flags = pyo3::types::PyDict::new(m.py());
    for (name, flag) in [
        ("simplices", Outputs::SIMPLICES),
        ("neighbors", Outputs::NEIGHBORS),
        ("neighbor_slots", Outputs::NEIGHBOR_SLOTS),
        ("faces", Outputs::FACES),
        ("edges", Outputs::EDGES),
        ("boundary_faces", Outputs::BOUNDARY_FACES),
        ("hidden", Outputs::HIDDEN),
        ("locator", Outputs::LOCATOR),
        ("face_labels", Outputs::FACE_LABELS),
    ] {
        flags.set_item(name, flag.mask())?;
    }
    m.add("OUTPUTS", flags)?;
    let profiles = pyo3::types::PyDict::new(m.py());
    for (name, flags) in [
        ("minimal", Outputs::MINIMAL),
        ("connectivity", Outputs::CONNECTIVITY),
        ("topology", Outputs::TOPOLOGY),
        ("regular", Outputs::REGULAR),
        ("interpolation", Outputs::INTERPOLATION),
    ] {
        profiles.set_item(name, flags.mask())?;
    }
    m.add("PROFILES", profiles)?;
    m.add_function(wrap_pyfunction!(delaunay_nm, m)?)?;
    m.add_function(wrap_pyfunction!(regular_angstrom, m)?)?;
    Ok(())
}
