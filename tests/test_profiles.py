"""Client-selectable geometry, output ownership and reusable queries."""

import os
from itertools import combinations

import numpy as np
import pytest
import tetrarex as trx
from scipy.spatial import ConvexHull, Delaunay

POINTS = np.array(
    [
        [0.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [0.0, 4.0, 0.0],
        [0.0, 0.0, 4.0],
        [1.0, 1.0, 1.0],
    ]
)
WEIGHTS = np.array([40.0, 40.0, 40.0, 40.0, 0.0])


def present(mesh):
    return {k for k, x in mesh._asdict().items() if x is not None}


def sort_rows(rows):
    sorted_rows = np.sort(rows, axis=1)
    return sorted_rows[np.lexsort(sorted_rows.T[::-1])]


def equal(a, b):
    if isinstance(a, tuple):
        for x, y in zip(a, b, strict=True):
            equal(x, y)
    else:
        np.testing.assert_array_equal(a, b)


def test_presets_match_named_wrappers():
    p = np.random.default_rng(57).normal(size=(150, 3))
    p.flags.writeable = False
    full = trx.delaunay_nm(p, faces=True, edges=True)
    names = ("simplices", "neighbors", "neighbor_slots", "faces", "edges")
    for profile, n in [(None, 1), ("minimal", 1), ("connectivity", 3), ("topology", 5)]:
        mesh = trx.triangulate(p, profile=profile)
        assert present(mesh) == set(names[:n])
        for name, ref in zip(names[:n], full[:n], strict=True):
            equal(getattr(mesh, name), ref)
    for profile in [None, "regular"]:
        result = trx.triangulate(POINTS, weights=WEIGHTS, profile=profile)
        assert present(result) == {"simplices", "hidden"}
        equal((result.simplices, result.hidden), trx.regular_angstrom(POINTS, WEIGHTS))
    raw = trx.triangulate(POINTS, weights=WEIGHTS, profile="minimal")
    assert present(raw) == {"simplices"}
    equal(sort_rows(raw.simplices), result.simplices)


@pytest.mark.parametrize("weighted", [False, True])
def test_all_selectable_output_combinations(weighted):
    p = np.random.default_rng(90).normal(size=(16, 3))
    w = np.arange(16, dtype=float) if weighted else None
    names = trx.Triangulation._fields
    all_data = trx.triangulate(p, weights=w, outputs=names)
    assert present(all_data) == set(names)
    for k in range(1, len(names) + 1):
        for selection in combinations(names, k):
            mesh = trx.triangulate(p, weights=w, profile="custom", outputs=selection)
            assert present(mesh) == set(selection)
            for key in selection:
                if key == "locator":
                    equal(mesh.locate(p), all_data.locate(p))
                else:
                    equal(getattr(mesh, key), getattr(all_data, key))
    equal(sort_rows(all_data.boundary_faces), sort_rows(ConvexHull(p).simplices))
    equal(
        all_data.boundary_faces,
        all_data.faces.vertices[all_data.faces.ids[all_data.neighbors == -1] - 1],
    )
    if weighted:
        hull = ConvexHull(np.column_stack([p, (p * p).sum(axis=1) - w]))
        ref = hull.simplices[hull.equations[:, 3] < 0]
    else:
        ref = Delaunay(p).simplices
    equal(sort_rows(all_data.simplices), sort_rows(ref))
    equal(all_data.hidden, np.setdiff1d(np.arange(len(p)), ref))


def test_clients_can_request_only_the_hull():
    mesh = trx.triangulate(POINTS, outputs=["boundary_faces"])
    assert present(mesh) == {"boundary_faces"}
    equal(sort_rows(mesh.boundary_faces), np.array(list(combinations(range(4), 3))))
    with pytest.raises(ValueError, match="locator"):
        mesh.locate(POINTS)


def test_returned_arrays_are_contiguous_and_keep_the_native_storage_alive():
    p = POINTS.copy()
    mesh = trx.triangulate(p, profile="topology")
    arrays = (*mesh[:3], *mesh.faces, *mesh.edges)
    del mesh
    p.fill(-1)
    for array in arrays:
        assert array.flags.c_contiguous
        assert not array.flags.owndata
        assert not np.shares_memory(array, p)
    assert set(arrays[0].ravel()) == set(range(5))
    assert arrays[0].nbytes == len(arrays[0]) * 16


def test_locator_owns_its_mesh_and_handles_hull_and_exterior():
    p = POINTS[:4].copy()
    mesh = trx.triangulate(p, outputs=["simplices", "neighbors", "locator"])
    queries = np.vstack(
        [p, [0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [-(2.0**-90), 0.0, 0.0]]
    )
    expected = mesh.locate(queries)
    p.fill(np.nan)
    mesh.simplices.fill(-1)
    mesh.neighbors.fill(0)
    indices, weights = mesh.locate(queries)
    equal((indices, weights), expected)
    assert indices.dtype == np.int32 and weights.dtype == np.float64
    assert (indices[-2:] == -1).all() and (weights[-2:] == 0).all()
    assert (weights[:-2] >= 0).all()
    equal(weights[:-2].sum(axis=1), np.ones(6))
    equal((POINTS[indices[:-2]] * weights[:-2, :, None]).sum(axis=1), queries[:-2])
    assert len(mesh.locate(np.empty((0, 3)))[0]) == 0


def test_interpolation_against_scipy_and_known_affine_field():
    rng = np.random.default_rng(61039)
    p = rng.normal(size=(350, 3))
    q = rng.uniform(-3.0, 3.0, size=(1500, 3))
    locator = trx.triangulate(p, profile="interpolation")
    assert present(locator) == {"locator"}
    indices, weights = locator.locate(q)
    oracle = Delaunay(p)
    cells = oracle.find_simplex(q)
    inside = cells >= 0
    equal(indices[:, 0] >= 0, inside)
    equal(
        np.sort(indices[inside], axis=1),
        np.sort(oracle.simplices[cells[inside]], axis=1),
    )
    field = p @ np.array([1.75, -2.0, 0.2]) + 0.75
    expected = q[inside] @ np.array([1.75, -2.0, 0.2]) + 0.75
    np.testing.assert_allclose(
        (field[indices[inside]] * weights[inside]).sum(axis=1),
        expected,
        atol=1e-12,
        rtol=1e-12,
    )
    equal(locator.locate(q[::-1].copy()), (indices[::-1], weights[::-1]))


def test_near_flat_cell_exact_subvolumes():
    p = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.5, 0.5, 1 + 2.0**-45]]
    )
    q = np.array([p.mean(axis=0), [0.5, 0.5, 1 - 2.0**-45]])
    ids, w = trx.triangulate(p, profile="interpolation").locate(q)
    equal(np.sort(ids[0]), np.arange(4))
    equal(w[0], np.full(4, 0.25))
    equal(ids[1], np.full(4, -1))


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"profile": "custom"}, ValueError),
        ({"profile": "gpu"}, ValueError),
        ({"profile": "regular"}, ValueError),
        ({"outputs": []}, ValueError),
        ({"outputs": ["faces", "faces"]}, ValueError),
        ({"outputs": ["foo"]}, ValueError),
        ({"outputs": "simplices"}, TypeError),
        ({"profile": "topology", "outputs": ["edges"]}, ValueError),
        ({"threads": 0}, ValueError),
        ({"threads": True}, ValueError),
        ({"execution": "gpu"}, NotImplementedError),
        ({"execution": "hybrid"}, NotImplementedError),
        ({"execution": "automatic"}, ValueError),
        ({"weights": np.zeros(1)}, ValueError),
        ({"weights": np.ones(5, dtype=np.float32)}, TypeError),
        ({"weights": np.ones(10)[::2]}, ValueError),
    ],
)
def test_invalid_requests_never_fall_back(kwargs, error):
    with pytest.raises(error):
        trx.triangulate(POINTS, **kwargs)


@pytest.mark.parametrize(
    "p,error",
    [
        (POINTS.tolist(), TypeError),
        (POINTS.astype("f4"), TypeError),
        (np.asfortranarray(POINTS), ValueError),
        (POINTS[::-1], ValueError),
        (np.full((4, 3), np.nan), ValueError),
        (POINTS[:, :2], ValueError),
    ],
)
def test_no_implicit_input_cast_or_copy(p, error):
    with pytest.raises(error):
        trx.triangulate(p)
    with pytest.raises(error):
        trx.triangulate(POINTS, profile="interpolation").locate(p)


def test_cpu_two_workers_are_deterministic():
    if getattr(os, "process_cpu_count", os.cpu_count)() == 1:
        pytest.skip("requires a two-CPU affinity budget")
    p = np.random.default_rng(441).normal(size=(1500, 3))
    for kwargs in (dict(profile="topology"), dict(weights=np.arange(len(p)) * 0.0001)):
        equal(trx.triangulate(p, **kwargs), trx.triangulate(p, threads=2, **kwargs))
    q = np.ascontiguousarray(p[:100] * 0.5)
    equal(
        trx.triangulate(p, profile="interpolation").locate(q),
        trx.triangulate(p, profile="interpolation", threads=2).locate(q),
    )


def test_weighted_edges_keep_original_indices_across_hidden_sites():
    # Only the outer tetrahedron survives. Its indices are far apart.
    rng = np.random.default_rng(4123)
    points = rng.uniform(0.05, 0.95, (1024, 3))
    visible = [5, 71, 800, 1023]
    points[visible] = POINTS[:4]
    weights = np.full(len(points), -100.0)
    weights[visible] = 0.0
    mesh = trx.triangulate(points, weights=weights, outputs=["edges", "hidden"])
    equal(mesh.edges.vertices, list(combinations(visible, 2)))
    equal(mesh.edges.ids, [[1, 2, 3, 4, 5, 6]])
    equal(mesh.hidden, np.setdiff1d(np.arange(len(points)), visible))
    regular = trx.triangulate(points, weights=weights)
    equal(regular.simplices, [visible])
    equal(regular.hidden, mesh.hidden)


two_cpus = pytest.mark.skipif(
    (getattr(os, "process_cpu_count", os.cpu_count)() or 1) < 2,
    reason="requires a two-CPU affinity budget",
)


@two_cpus
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"profile": "connectivity"},
        {"profile": "topology"},
        {"profile": "interpolation"},
        {"profile": "regular"},
        {"outputs": list(trx.Triangulation._fields)},
    ],
)
def test_pair_preserves_full_serial_outputs_and_order(options):
    rng = np.random.default_rng(2277)
    points = (rng.normal(size=(121, 3)), rng.normal(size=(238, 3)))
    weights = None
    if "outputs" in options or options.get("profile") == "regular":
        weights = tuple(rng.uniform(-1, 1, len(p)) for p in points)
    for p in points:
        p.flags.writeable = False
    actual = trx.triangulate_pair(*points, weights=weights, **options)
    for i, (p, result) in enumerate(zip(points, actual, strict=True)):
        w = None if weights is None else weights[i]
        ref = trx.triangulate(p, weights=w, **options)
        assert present(result) == present(ref)
        equal(result[:-1], ref[:-1])
        if ref.locator is not None:
            queries = np.vstack([p[:32], p[:32] * 0.5, [50.0, 50.0, 50.0]])
            equal(result.locate(queries), ref.locate(queries))


@two_cpus
def test_pair_shared_inputs_have_independent_output_storage():
    a, b = trx.triangulate_pair(POINTS, POINTS, weights=WEIGHTS)
    for mesh in (a, b):
        equal(mesh.hidden, [4])
        equal(mesh.simplices, [[0, 1, 2, 3]])
    a.simplices.fill(-1)
    a.hidden.fill(-1)
    equal(b.simplices, [[0, 1, 2, 3]])
    equal(b.hidden, [4])


@two_cpus
def test_pair_rejects_invalid_inputs_and_recovers_after_either_failure():
    duplicate = np.zeros_like(POINTS)
    for first, second in ((duplicate, POINTS), (POINTS, duplicate)):
        with pytest.raises(ValueError, match="duplicate position"):
            trx.triangulate_pair(first, second)
    with pytest.raises(ValueError, match="weight per site"):
        trx.triangulate_pair(POINTS, POINTS[:4], weights=WEIGHTS)
    with pytest.raises(ValueError, match="contiguous"):
        trx.triangulate_pair(POINTS, POINTS[::-1])
    with pytest.raises(TypeError):
        trx.triangulate_pair(POINTS, POINTS.astype("f4"))
    with pytest.raises(TypeError):
        trx.triangulate_pair(POINTS, POINTS, weights=(WEIGHTS, None))
    with pytest.raises(ValueError, match="preset"):
        trx.triangulate_pair(POINTS, POINTS, profile="minimal", outputs=["faces"])
    a, b = trx.triangulate_pair(POINTS, POINTS[:4], outputs=iter(["neighbors"]))
    assert present(a) == present(b) == {"neighbors"}
    assert len(a.neighbors) == 4 and len(b.neighbors) == 1


@two_cpus
@pytest.mark.parametrize("n", [4, 5, 131, 132, 133, 260, 529, 2507])
@pytest.mark.parametrize("weighted", [False, True])
def test_dual_matches_all_outputs_across_block_boundaries(n, weighted):
    rng = np.random.default_rng(504 + n)
    p = rng.normal(size=(n, 3))
    w = rng.uniform(-0.5, 1.0, n) if weighted else None
    names = trx.Triangulation._fields
    expected = trx.triangulate(p, weights=w, outputs=names)
    actual = trx.triangulate(
        p, weights=w, outputs=names, execution="cpu_dual", threads=2
    )
    equal(actual[:-1], expected[:-1])
    queries = np.vstack([p[:10], p[:10] * 0.25, [90.0, 90.0, 90.0]])
    equal(actual.locate(queries), expected.locate(queries))
    if weighted:
        equal(
            trx.triangulate(p, weights=w, execution="cpu_dual", threads=2),
            trx.triangulate(p, weights=w),
        )


@two_cpus
def test_dual_exact_tie_declined_before_reuse():
    p = np.vstack((POINTS[:4], [4.0, 4.0, 4.0]))
    kwargs = dict(execution="cpu_dual", threads=2)
    with pytest.raises(ValueError, match="tie"):
        trx.triangulate(p, weights=np.zeros(len(p)), **kwargs)
    for dw in (2.0**-100, -(2.0**-100)):
        w = np.array([0.0, 0.0, 0.0, 0.0, dw])
        equal(trx.triangulate(p, weights=w, **kwargs), trx.triangulate(p, weights=w))


@pytest.mark.parametrize("threads", [1, 3])
def test_dual_requires_two_workers(threads):
    with pytest.raises(ValueError, match="threads=2"):
        trx.triangulate(POINTS, execution="cpu_dual", threads=threads)


@two_cpus
def test_parallel_regular_ranges_match_lifted_facets_and_hidden_sites():
    rng = np.random.default_rng(2313)
    p = rng.normal(size=(6301, 3))
    w = rng.uniform(-0.001, 0.001, len(p))
    w[::11] = -100.0
    hull = ConvexHull(np.column_stack((p, (p * p).sum(axis=1) - w)))
    rows = sort_rows(hull.simplices[hull.equations[:, 3] < 0])
    hidden = np.setdiff1d(np.arange(len(p)), rows)
    # Enough finite cells to split into four parts even before hull slots.
    assert len(rows) >= 4 * 8192 and len(hidden) > 0
    budget = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    routes = [("cpu_dual", 2), ("cpu", 3), ("cpu_spatial", 2), ("cpu_spatial", 4)]
    for route, threads in routes:
        if threads <= budget:
            mesh = trx.triangulate(
                p, weights=w, profile="regular", execution=route, threads=threads
            )
            equal(mesh.simplices, rows)
            equal(mesh.hidden, hidden)


@pytest.fixture(params=(2, 4))
def spatial(request):
    workers = request.param
    if (getattr(os, "process_cpu_count", os.cpu_count)() or 1) < workers:
        pytest.skip(f"requires {workers} available CPUs")
    return dict(execution="cpu_spatial", threads=workers)


@pytest.mark.parametrize("n", [4, 5, 6, 261, 1537, 3081, 7001])
@pytest.mark.parametrize("weighted", [False, True])
def test_spatial_levels_against_independent_facets(n, weighted, spatial):
    rng = np.random.default_rng(9000 + n)
    p = rng.normal(size=(n, 3))
    w = rng.uniform(-0.5, 1, n) if weighted else None
    if weighted:
        # A lifted simplex with four sites needs no 4D hull.
        if n == 4:
            expected = np.arange(4)[None, :]
        else:
            hull = ConvexHull(np.column_stack((p, (p * p).sum(axis=1) - w)))
            expected = sort_rows(hull.simplices[hull.equations[:, 3] < 0])
    else:
        expected = sort_rows(Delaunay(p).simplices)
    mesh = trx.triangulate(p, weights=w, **spatial)
    if weighted:
        equal(mesh.simplices, expected)
        equal(mesh.hidden, np.setdiff1d(np.arange(n), expected))
    else:
        equal(sort_rows(mesh.simplices), expected)


@pytest.mark.parametrize("weighted", [False, True])
def test_spatial_custom_tables_and_locator_are_repeatable(weighted, spatial):
    rng = np.random.default_rng(770)
    p = rng.normal(size=(3500, 3)) * [1, 8, 0.5]
    w = rng.uniform(-0.1, 0.1, len(p)) if weighted else None
    kw = dict(weights=w, outputs=trx.Triangulation._fields, **spatial)
    mesh = trx.triangulate(p, **kw)
    other = trx.triangulate(p, **kw)
    equal(mesh[:-1], other[:-1])
    serial = trx.triangulate(p, weights=w, outputs=trx.Triangulation._fields)
    equal(sort_rows(mesh.simplices), sort_rows(serial.simplices))
    equal(sort_rows(mesh.boundary_faces), sort_rows(serial.boundary_faces))
    equal(mesh.hidden, serial.hidden)
    cells = mesh.simplices
    i, k = np.nonzero(mesh.neighbors >= 0)
    j, slot = mesh.neighbors[i, k], mesh.neighbor_slots[i, k]
    equal(mesh.neighbors[j, slot], i)
    equal(mesh.neighbor_slots[j, slot], k)
    equal(mesh.faces.ids[i, k], mesh.faces.ids[j, slot])
    equal(mesh.neighbors == -1, mesh.neighbor_slots == -1)
    face_keys = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
    equal(
        mesh.faces.vertices[mesh.faces.ids - 1], np.sort(cells[:, face_keys], axis=-1)
    )
    equal(
        mesh.boundary_faces,
        mesh.faces.vertices[mesh.faces.ids[mesh.neighbors == -1] - 1],
    )
    pairs = list(combinations(range(4), 2))
    equal(mesh.edges.vertices[mesh.edges.ids - 1], np.sort(cells, axis=1)[:, pairs])
    chosen = cells[::199]
    q = p[chosen].mean(axis=1)
    ids, bary = mesh.locate(q)
    equal(np.sort(ids, axis=1), np.sort(chosen, axis=1))
    np.testing.assert_allclose(bary, 0.25, rtol=1e-10, atol=1e-12)
    equal((ids, bary), other.locate(q))
    assert (mesh.locate(np.array([[1e5, 1e5, 1e5]]))[0] == -1).all()


def test_spatial_ties_hidden_and_reuse(spatial):
    p = np.vstack((POINTS[:4], [4.0, 4.0, 4.0]))
    with pytest.raises(ValueError, match="tie"):
        trx.triangulate(p, weights=np.zeros(len(p)), **spatial)
    for dw in (2.0**-100, -(2.0**-100)):
        w = np.array([0.0, 0.0, 0.0, 0.0, dw])
        equal(trx.triangulate(p, weights=w, **spatial), trx.triangulate(p, weights=w))
    # Many empty cavities, including points lying on a supporting plane.
    rng = np.random.default_rng(50)
    p = np.vstack([POINTS[:4], rng.random((5000, 3))])
    p[4::2, 2] = 0
    w = np.full(len(p), -100.0)
    w[:4] = 0
    result = trx.triangulate(p, weights=w, **spatial)
    equal(result.simplices, [[0, 1, 2, 3]])
    equal(result.hidden, np.arange(4, len(p)))


@pytest.mark.parametrize("workers", [1, 3, 5, 8])
def test_spatial_rejects_unsupported_worker_count(workers):
    with pytest.raises(ValueError, match="threads=2 or 4"):
        trx.triangulate(POINTS, execution="cpu_spatial", threads=workers)


def test_spatial_rejects_insufficient_cpu_affinity():
    # Exercise this check under one-core affinity even on shared build hosts.
    if not hasattr(os, "sched_setaffinity"):
        pytest.skip("requires Linux thread affinity")
    active = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, {min(active)})
        with pytest.raises(ValueError, match="CPU thread budget"):
            trx.triangulate(POINTS, execution="cpu_spatial", threads=2)
    finally:
        os.sched_setaffinity(0, active)


@pytest.mark.parametrize("workers", [2, 4])
def test_spatial_symbolic_shared_planes_and_permuted_u64_keys(workers):
    if (getattr(os, "process_cpu_count", os.cpu_count)() or 1) < workers:
        pytest.skip(f"requires {workers} available CPUs")
    p = np.indices((7, 7, 7), dtype=float).reshape(3, -1).T.copy()
    rng = np.random.default_rng(312)
    keys = rng.permutation(len(p)).astype(np.uint64) + np.uint64(2**63)
    ids = rng.permutation(len(p))
    ref, _ = trx.triangulate_with_report(p, tie_policy="symbolic", site_keys=keys)
    mesh, log = trx.triangulate_with_report(
        p[ids],
        profile="topology",
        tie_policy="symbolic",
        site_keys=keys[ids],
        execution="cpu_spatial",
        threads=workers,
    )
    assert len(log.events)
    np.testing.assert_array_equal(
        sort_rows(ids[mesh.simplices]), sort_rows(ref.simplices)
    )
    points = p[ids][mesh.simplices]
    volumes = np.linalg.det(points[:, 1:] - points[:, :1])
    assert np.all(volumes > 0)
    assert volumes.sum() == pytest.approx(6 * 6**3)
