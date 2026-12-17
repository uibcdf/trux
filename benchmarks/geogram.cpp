// Optional benchmark extension for a dedicated single-threaded Python process.
// Geogram's global configuration must never leak into the T-Rux package.
#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>

#include <geogram/basic/command_line_args.h>
#include <geogram/basic/common.h>
#include <geogram/basic/environment.h>
#include <geogram/basic/process.h>
#include <geogram/delaunay/delaunay_3d.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
using Id = std::int32_t;
using Cell = std::array<Id, 4>;
static_assert(sizeof(Cell) == 4 * sizeof(Id));

const double* data(PyObject* obj, npy_intp& n, bool xyz) {
    if (!PyArray_Check(obj)) throw std::invalid_argument("expected a NumPy array");
    auto* a = reinterpret_cast<PyArrayObject*>(obj);
    if (PyArray_TYPE(a) != NPY_DOUBLE || !PyArray_ISCARRAY_RO(a) ||
        !PyArray_ISNOTSWAPPED(a) || PyArray_NDIM(a) != (xyz ? 2 : 1))
        throw std::invalid_argument("expected contiguous native float64 data");
    if (xyz) {
        n = PyArray_DIM(a, 0);
        if (n < 5 || n > 1000000 || PyArray_DIM(a, 1) != 3)
            throw std::invalid_argument("expected 5 to 1000000 sites in 3D");
    } else if (PyArray_DIM(a, 0) != n) {
        throw std::invalid_argument("weight count mismatch");
    }
    auto* p = static_cast<const double*>(PyArray_DATA(a));
    if (!std::all_of(p, p + PyArray_SIZE(a), [](double v){ return std::isfinite(v); }))
        throw std::invalid_argument("nonfinite value");
    return p;
}

PyObject* construct(const double* xyz, const double* w, npy_intp n) {
    std::vector<double> embedded;
    if (w) {
        const double maximum = *std::max_element(w, w + n);
        embedded.resize(4*n);
        for (npy_intp i = 0; i < n; ++i) {
            std::copy_n(xyz + 3*i, 3, embedded.data() + 4*i);
            double delta = maximum - w[i];
            if (!std::isfinite(delta)) throw std::invalid_argument("weight range overflow");
            embedded[4*i + 3] = std::sqrt(delta);
        }
    }
    GEO::Delaunay_var owner = w ? new GEO::RegularWeightedDelaunay3d(4)
                                : new GEO::Delaunay3d(3);
    GEO::Delaunay& mesh = *owner;
    mesh.set_vertices(static_cast<GEO::index_t>(n), w ? embedded.data() : xyz);
    const npy_intp count = mesh.nb_cells();
    if (!count) throw std::runtime_error("no finite cells");
    npy_intp shape[] = {count, 4};
    if (!w) {
        auto* cells = PyArray_SimpleNew(2, shape, NPY_INT32);
        if (!cells) return nullptr;
        auto* dst = static_cast<Id*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(cells)));
        const auto* src = mesh.cell_to_v();
        for (npy_intp i = 0; i < 4*count; ++i) {
            if (src[i] >= static_cast<GEO::index_t>(n)) {
                Py_DECREF(cells);
                throw std::runtime_error("invalid site ID");
            }
            dst[i] = static_cast<Id>(src[i]);
        }
        return cells;
    }

    std::vector<unsigned char> seen(n);
    auto sorted = std::make_unique_for_overwrite<Cell[]>(count);
    for (GEO::index_t i = 0; i < mesh.nb_cells(); ++i) {
        for (GEO::index_t j = 0; j < 4; ++j) {
            const auto id = mesh.cell_vertex(i, j);
            if (id >= static_cast<GEO::index_t>(n)) throw std::runtime_error("invalid site ID");
            sorted[i][j] = static_cast<Id>(id);
            seen[id] = 1;
        }
        std::sort(sorted[i].begin(), sorted[i].end());
    }
    std::sort(sorted.get(), sorted.get() + count);
    auto* cells = PyArray_SimpleNewFromData(2, shape, NPY_INT32, sorted.get());
    if (!cells) return nullptr;
    auto* storage = PyCapsule_New(sorted.get(), "geogram.rows", [](PyObject* obj) {
        delete[] static_cast<Cell*>(PyCapsule_GetPointer(obj, "geogram.rows"));
    });
    if (!storage) {
        Py_DECREF(cells);
        return nullptr;
    }
    sorted.release();
    if (PyArray_SetBaseObject(reinterpret_cast<PyArrayObject*>(cells), storage) < 0) {
        Py_DECREF(cells);
        return nullptr;
    }
    npy_intp size = std::count(seen.begin(), seen.end(), 0);
    auto* hidden = PyArray_SimpleNew(1, &size, NPY_INT32);
    if (!hidden) {
        Py_DECREF(cells);
        return nullptr;
    }
    auto* ids = static_cast<Id*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(hidden)));
    for (Id i = 0; i < n; ++i)
        if (!seen[i]) *ids++ = i;
    return Py_BuildValue("NN", cells, hidden);
}

PyObject* triangulate(PyObject*, PyObject* args) {
    PyObject *points, *weights = Py_None;
    if (!PyArg_ParseTuple(args, "O|O", &points, &weights)) return nullptr;
    try {
        npy_intp n = 0;
        auto* xyz = data(points, n, true);
        auto* w = weights == Py_None ? nullptr : data(weights, n, false);
        return construct(xyz, w, n);
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_ValueError, e.what());
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "Geogram failed");
    }
    return nullptr;
}

PyMethodDef methods[] = {
    {"triangulate", triangulate, METH_VARARGS, "Build ordinary or regular 3D cells."},
    {nullptr, nullptr, 0, nullptr}};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_trux_geogram", nullptr, -1, methods};
}  // namespace

PyMODINIT_FUNC PyInit__trux_geogram() {
    import_array();
    try {
        GEO::initialize();
        GEO::CmdLine::import_arg_group("standard");
        GEO::CmdLine::import_arg_group("algo");
        GEO::Process::enable_multithreading(false);
        GEO::Process::set_max_threads(1);
        if (GEO::Process::max_threads() != 1) throw std::runtime_error("thread limit");
        const auto version = GEO::Environment::instance()->get_value("version");
        auto* m = PyModule_Create(&module);
        if (m && PyModule_AddStringConstant(m, "version", version.c_str()) < 0) {
            Py_DECREF(m);
            return nullptr;
        }
        return m;
    } catch (...) {
        PyErr_SetString(PyExc_ImportError, "Geogram initialization failed");
        return nullptr;
    }
}
