// Standalone benchmark extension. No CGAL dependency in the T-Rux package.
#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>

#include <CGAL/Delaunay_triangulation_3.h>
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Regular_triangulation_3.h>
#include <CGAL/Triangulation_vertex_base_with_info_3.h>
#include <CGAL/version.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
using Kernel = CGAL::Exact_predicates_inexact_constructions_kernel;
using Id = std::int32_t;
using Vertex = CGAL::Triangulation_vertex_base_with_info_3<Id, Kernel>;
using PowerVertex = CGAL::Triangulation_vertex_base_with_info_3<
    Id, Kernel, CGAL::Regular_triangulation_vertex_base_3<Kernel>>;
using Ordinary = CGAL::Delaunay_triangulation_3<
    Kernel, CGAL::Triangulation_data_structure_3<Vertex>>;
using Weighted = CGAL::Regular_triangulation_3<
    Kernel, CGAL::Triangulation_data_structure_3<
                PowerVertex, CGAL::Regular_triangulation_cell_base_3<Kernel>>>;
using Cell = std::array<Id, 4>;
using Rows = std::vector<Cell>;
static_assert(sizeof(Cell) == 4 * sizeof(Id));

PyObject* export_rows(std::unique_ptr<Rows> rows) {
    npy_intp shape[] = {static_cast<npy_intp>(rows->size()), 4};
    auto* arr = PyArray_SimpleNewFromData(2, shape, NPY_INT32, rows->data());
    if (!arr) return nullptr;
    auto* owner = PyCapsule_New(rows.get(), "cgal.rows", [](PyObject* capsule) {
        delete static_cast<Rows*>(PyCapsule_GetPointer(capsule, "cgal.rows"));
    });
    if (!owner) {
        Py_DECREF(arr);
        return nullptr;
    }
    rows.release();
    // SetBaseObject steals the capsule reference.
    if (PyArray_SetBaseObject(reinterpret_cast<PyArrayObject*>(arr), owner) < 0) {
        Py_DECREF(arr);
        return nullptr;
    }
    return arr;
}

template<class Mesh>
PyObject* construct(const double* xyz, const double* weights, Id n) {
    constexpr bool weighted = std::is_same_v<Mesh, Weighted>;
    std::vector<std::pair<typename Mesh::Point, Id>> sites;
    sites.reserve(n);
    for (Id i = 0; i < n; ++i, xyz += 3) {
        if (!std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) ||
            !std::isfinite(xyz[2]) || (weighted && !std::isfinite(weights[i])))
            throw std::invalid_argument("nonfinite site");
        Kernel::Point_3 p(xyz[0], xyz[1], xyz[2]);
        if constexpr (weighted)
            sites.emplace_back(Kernel::Weighted_point_3(p, weights[i]), i);
        else
            sites.emplace_back(p, i);
    }
    Mesh mesh;
    mesh.insert(sites.begin(), sites.end());
    if (mesh.dimension() != 3) throw std::invalid_argument("expected 3D sites");

    auto rows = std::make_unique<Rows>();
    rows->reserve(mesh.number_of_cells());
    std::vector<unsigned char> seen(weighted ? n : 0);
    for (auto it = mesh.finite_cells_begin(); it != mesh.finite_cells_end(); ++it) {
        Cell row;
        for (int k = 0; k < 4; ++k) {
            Id id = it->vertex(k)->info();
            if (id < 0 || id >= n) throw std::runtime_error("invalid site ID");
            row[k] = id;
            if constexpr (weighted) seen[id] = 1;
        }
        if constexpr (weighted) std::sort(row.begin(), row.end());
        rows->push_back(row);
    }
    if constexpr (!weighted) return export_rows(std::move(rows));

    std::sort(rows->begin(), rows->end());
    npy_intp count = std::count(seen.begin(), seen.end(), 0);
    auto* hidden = PyArray_SimpleNew(1, &count, NPY_INT32);
    if (!hidden) return nullptr;
    auto* dst = static_cast<Id*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(hidden)));
    for (Id id = 0; id < n; ++id)
        if (!seen[id]) *dst++ = id;
    auto* cells = export_rows(std::move(rows));
    if (!cells) {
        Py_DECREF(hidden);
        return nullptr;
    }
    return Py_BuildValue("NN", cells, hidden);
}

PyArrayObject* array(PyObject* obj, int ndim) {
    if (!PyArray_Check(obj)) throw std::invalid_argument("expected a NumPy array");
    auto* a = reinterpret_cast<PyArrayObject*>(obj);
    if (PyArray_NDIM(a) != ndim || PyArray_TYPE(a) != NPY_DOUBLE ||
        !PyArray_ISCARRAY_RO(a) || !PyArray_ISNOTSWAPPED(a))
        throw std::invalid_argument("expected contiguous native float64 data");
    return a;
}

PyObject* triangulate(PyObject*, PyObject* args) {
    PyObject *points, *weights = Py_None;
    if (!PyArg_ParseTuple(args, "O|O", &points, &weights)) return nullptr;
    try {
        auto* p = array(points, 2);
        auto n = PyArray_DIM(p, 0);
        if (PyArray_DIM(p, 1) != 3 || n < 4 || n > INT32_MAX)
            throw std::invalid_argument("expected (n, 3) points with 4 <= n <= INT32_MAX");
        const auto* xyz = static_cast<const double*>(PyArray_DATA(p));
        if (weights == Py_None) return construct<Ordinary>(xyz, nullptr, n);
        auto* w = array(weights, 1);
        if (PyArray_DIM(w, 0) != n) throw std::invalid_argument("weight count mismatch");
        return construct<Weighted>(xyz, static_cast<const double*>(PyArray_DATA(w)), n);
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_ValueError, e.what());
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "CGAL failed");
    }
    return nullptr;
}

PyMethodDef methods[] = {
    {"triangulate", triangulate, METH_VARARGS, "Build ordinary or regular 3D cells."},
    {nullptr, nullptr, 0, nullptr}};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_trux_cgal", nullptr, -1, methods};
}  // namespace

PyMODINIT_FUNC PyInit__trux_cgal() {
    import_array();
    auto* m = PyModule_Create(&module);
    if (m && PyModule_AddStringConstant(m, "version", CGAL_VERSION_STR) < 0) {
        Py_DECREF(m);
        return nullptr;
    }
    return m;
}
