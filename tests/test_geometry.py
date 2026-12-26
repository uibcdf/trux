"""Cross-check returned cells, original row identities and local face slots."""

import os
from itertools import combinations, product

import numpy as np
import pytest
import trux as trx
from scipy.spatial import ConvexHull, Delaunay

CORNERS = np.array([[0.0, 0, 0], [6.0, 0, 0], [0.0, 6, 0], [0.0, 0, 6]])


def canonical(rows):
    rows = np.sort(rows, axis=1)
    return rows[np.lexsort(rows.T[::-1])]


def check_adjacency(p, mesh):
    cells = mesh.oriented_simplices
    assert cells.dtype == mesh.neighbors.dtype == np.int32
    assert mesh.neighbor_slots.dtype == np.int8
    assert mesh.neighbors.shape == mesh.neighbor_slots.shape == cells.shape
    assert cells.shape[1] == 4
    assert np.array_equal(np.unique(cells), np.arange(len(p)))
    assert (np.linalg.det(p[cells[:, 1:]] - p[cells[:, :1]]) > 0).all()
    owners = {}
    for row, cell in enumerate(cells):
        for k in range(4):
            face = tuple(sorted(np.delete(cell, k)))
            owners.setdefault(face, []).append((row, k))
    for face, peers in owners.items():
        assert len(peers) in (1, 2)
        for row, k in peers:
            peer = next((x for x in peers if x != (row, k)), (-1, -1))
            assert (mesh.neighbors[row, k], mesh.neighbor_slots[row, k]) == peer
    if mesh.edges is not None:
        pairs = {}
        for row, cell in enumerate(cells):
            for k, pair in enumerate(combinations(sorted(cell), 2)):
                expected = pairs.setdefault(pair, len(pairs) + 1)
                assert mesh.edges.ids[row, k] == expected
        np.testing.assert_array_equal(mesh.edges.vertices, list(pairs))
    if mesh.faces is not None:
        np.testing.assert_array_equal(mesh.faces.vertices, list(owners))
        for i, peers in enumerate(owners.values(), 1):
            for row, k in peers:
                assert mesh.faces.ids[row, k] == i


@pytest.mark.parametrize("seed", [18, 146, 2026])
def test_topology_and_weights_against_qhull(seed):
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(173, 3))
    p.flags.writeable = False
    mesh = trx.delaunay_nm(p, faces=True, edges=True)
    check_adjacency(p, mesh)
    reference = canonical(Delaunay(p).simplices)
    np.testing.assert_array_equal(canonical(mesh.oriented_simplices), reference)
    plain = trx.delaunay_nm(p)
    assert plain.faces is plain.edges is None
    for left, right in zip(plain[:3], mesh[:3], strict=True):
        np.testing.assert_array_equal(left, right)
    w = rng.uniform(-1.0, 1.0, len(p))
    hull = ConvexHull(np.column_stack((p, (p * p).sum(axis=1) - w)))
    expected = canonical(hull.simplices[hull.equations[:, 3] < 0])
    result = trx.regular_angstrom(p, w)
    np.testing.assert_array_equal(result.simplices, expected)
    np.testing.assert_array_equal(
        result.hidden, np.setdiff1d(np.arange(len(p)), expected)
    )
    equal = trx.regular_angstrom(p, np.full(len(p), 4.0))
    np.testing.assert_array_equal(equal.simplices, reference)
    assert not len(equal.hidden)


def det(rows):
    """Small independent exact integer determinant by cofactor expansion."""
    if len(rows) == 1:
        return rows[0][0]
    return sum(
        (-1) ** i * v * det([r[:i] + r[i + 1 :] for r in rows[1:]])
        for i, v in enumerate(rows[0])
    )


def lower_facets(p, w):
    # Enumerate all four-site planes in lifted space. All data here are integers.
    lift = [
        [1, *row, sum(x * x for x in row) - weight]
        for row, weight in zip(p, w, strict=True)
    ]
    for ids in combinations(range(len(p)), 4):
        plane = [lift[i] for i in ids]
        volume = det([r[:4] for r in plane])
        if volume and all(
            volume * det([*plane, row]) > 0
            for i, row in enumerate(lift)
            if i not in ids
        ):
            yield ids


WEIGHTED_TIE = [[0, 0, 0], [4, 0, 0], [0, 4, 0], [0, 0, 4], [4, 4, 5]]
TIE_WEIGHTS = [4, 4, 4, 4, 9, 4]


@pytest.mark.parametrize(
    ("execution", "threads"),
    [("cpu", 1), ("cpu", 4), ("cpu_dual", 2), ("cpu_spatial", 2), ("cpu_spatial", 4)],
)
def test_weighted_transient_tie_matches_exact_lower_cells(execution, threads):
    available = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        available = min(available, len(os.sched_getaffinity(0)))
    if threads > available:
        pytest.skip("requires the selected CPU budget")
    p = WEIGHTED_TIE + [[1, 1, 1], [1, 1, 2]]
    w = TIE_WEIGHTS + [-100]
    expected = list(lower_facets(p, w))
    assert len(expected) == 6 and set(np.ravel(expected)) == set(range(6))
    for perm in (np.arange(7), np.array([5, 6, 3, 1, 0, 4, 2])):
        for origin in (0, 2**40):
            mesh = trx.triangulate(
                np.array(p, dtype=float)[perm] + origin,
                weights=np.array(w, dtype=float)[perm],
                profile="regular",
                execution=execution,
                threads=threads,
            )
            np.testing.assert_array_equal(canonical(perm[mesh.simplices]), expected)
            np.testing.assert_array_equal(perm[mesh.hidden], [6])


def test_weighted_final_tie_witness_and_one_ulp_controls():
    p = np.array([*WEIGHTED_TIE, [7, 2, 1]], dtype=float)
    w = np.array(TIE_WEIGHTS, dtype=float)
    for first in range(len(p)):
        perm = np.roll(np.arange(len(p)), -first)
        with pytest.raises(trx.GeometryError) as exc:
            trx.regular_angstrom(p[perm], w[perm])
        assert exc.value.code == "exact_power_tie"
        assert sorted(perm[list(exc.value.site_indices)]) == list(range(5))

    # Scale both the original coordinates and squared weights exactly.
    # The integer oracle must see the adjacent binary64 values as distinct.
    scale = 2**50
    meshes = []
    for z in [np.nextafter(5.0, 4.0), np.nextafter(5.0, 6.0)]:
        p[4, 2] = z
        coords = [[int(x * scale) for x in row] for row in p]
        expected = list(lower_facets(coords, [int(x) * scale**2 for x in w]))
        np.testing.assert_array_equal(trx.regular_angstrom(p, w).simplices, expected)
        meshes.append(expected)
    assert meshes[0] != meshes[1]


@pytest.mark.parametrize("offset", [0, 2**40])
def test_integer_oracle_hidden_seed_and_reordered_atoms(offset):
    # Site zero is part of the initial seed but disappears after insertion.
    p = [
        [1, 1, 1],
        [0, 0, 0],
        [8, 0, 0],
        [0, 7, 0],
        [0, 0, 6],
        [5, 1, 1],
        [2, 4, 3],
        [3, 2, 6],
    ]
    w = [-100, 4, 1, 6, 2, -3, 1, 5]
    ref = list(lower_facets(p, w))
    assert ref and all(0 not in cell for cell in ref)
    for perm in (np.arange(len(p)), np.array([2, 5, 1, 3, 7, 4, 6, 0])):
        points = np.array(p, float)[perm] + offset
        weights = np.array(w, float)[perm]
        result = trx.regular_angstrom(points, weights)
        np.testing.assert_array_equal(canonical(perm[result.simplices]), ref)
        np.testing.assert_array_equal(
            np.sort(perm[result.hidden]), np.setdiff1d(perm, ref)
        )


@pytest.mark.parametrize("weighted", [False, True])
def test_mesh_limits_with_distant_site_against_integer_oracle(weighted):
    # The last site makes the mesh bounds very loose within the cluster.
    # Preserve every bit of the inputs in the independent lifted determinant.
    points = [
        [1, 1, 1],
        [0, 0, 0],
        [8, 0, 0],
        [0, 7, 0],
        [0, 0, 6],
        [5, 1, 1],
        [2, 4, 3],
        [3, 2, 6],
        [2**80, 2**79, -(2**78)],
    ]
    weights = [-100, 4, 1, 6, 2, -3, 1, 5, 2**100] if weighted else [0] * len(points)
    expected = list(lower_facets(points, weights))
    assert any(8 not in cell for cell in expected)
    mesh = trx.triangulate(
        np.array(points, dtype=float),
        weights=np.array(weights, dtype=float) if weighted else None,
    )
    np.testing.assert_array_equal(canonical(mesh.simplices), expected)
    if weighted:
        np.testing.assert_array_equal(
            mesh.hidden, np.setdiff1d(np.arange(len(points)), expected)
        )


def test_coplanar_hull_insertion_and_single_tetrahedron():
    for p in [
        CORNERS,
        np.vstack([CORNERS, [1.0, 2.0, 0.0]]),
        np.vstack([CORNERS, [2.0, 0.0, 0.0]]),
    ]:
        mesh = trx.delaunay_nm(p, faces=True, edges=True)
        check_adjacency(p, mesh)
        np.testing.assert_array_equal(
            canonical(mesh.oriented_simplices), canonical(Delaunay(p).simplices)
        )


def test_near_tie_requires_exact_weight_difference():
    p = np.vstack([CORNERS, [6.0, 6.0, 6.0]])
    with pytest.raises(ValueError, match="tie"):
        trx.regular_angstrom(p, np.zeros(5))
    for weight, n in [(2.0**-100, 3), (-(2.0**-100), 2)]:
        result = trx.regular_angstrom(p, np.array([0.0, 0.0, 0.0, 0.0, weight]))
        assert len(result.simplices) == n


@pytest.mark.parametrize(
    "bad",
    [
        np.array(list(product([0.0, 1.0], repeat=3))),
        np.vstack([CORNERS, [-0.0, 0.0, 0.0]]),
        np.zeros((0, 3)),
        np.zeros((40001, 3)),
        CORNERS[:3],
        CORNERS[:, :2],
        np.array([[0.0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]]),
        np.asfortranarray(CORNERS),
        CORNERS[::-1],
        *(np.vstack([CORNERS, [v, 1.0, 2.0]]) for v in (np.nan, np.inf, 1e100, 1e-100)),
    ],
)
def test_reject_invalid_or_ambiguous(bad):
    with pytest.raises(ValueError):
        trx.delaunay_nm(bad)


def test_no_silent_cast_or_weight_broadcast():
    with pytest.raises(TypeError):
        trx.delaunay_nm(CORNERS.astype(np.float32))
    for w in (np.ones(1), np.arange(8.0)[::2], np.array([1.0, 2.0, 3.0, np.nan])):
        with pytest.raises(ValueError):
            trx.regular_angstrom(CORNERS, w)


def test_edges_independent_of_face_table():
    mesh = trx.delaunay_nm(CORNERS, edges=True)
    assert mesh.faces is None
    check_adjacency(CORNERS, mesh)


def test_large_cavity_and_following_insertions_match_qhull():
    # A near-spherical shell exposes more than 64 vertices when the center
    # enters in the current spatial schedule. Small radial offsets avoid ties.
    rng = np.random.default_rng(450)
    shell = rng.normal(size=(320, 3))
    shell /= np.linalg.norm(shell, axis=1, keepdims=True)
    shell *= rng.uniform(0.9999, 1.0001, size=(len(shell), 1))
    points = np.vstack([shell, np.zeros(3)])
    mesh = trx.delaunay_nm(points, faces=True, edges=True)
    check_adjacency(points, mesh)
    expected = canonical(Delaunay(points).simplices)
    np.testing.assert_array_equal(canonical(mesh.oriented_simplices), expected)
    regular = trx.regular_angstrom(points, np.zeros(len(points)))
    np.testing.assert_array_equal(regular.simplices, expected)
    assert not len(regular.hidden)


CUBE = [list(row) for row in product((-1, 1), repeat=3)]
GATES = [[0, -2, 0], [0, 2, 0], [-8, 0, 2], [-8, 0, -2], [8, 0, 2], [8, 0, -2]]


def exact_subdivision(points, keys):
    # Encode the full lift in integers, independently of the sign shortcut.
    # Each minor of [1, x, y, z] has magnitude <= 24*8**3 here.
    n = len(points)
    base = 1 << 32
    order = sorted(range(n), key=lambda i: points[i] if keys is None else keys[i])
    scaled = [[v * base**n for v in x] for x in points]
    weights = [-(base ** (n - 1 - order.index(i))) for i in range(n)]
    return np.array(list(lower_facets(scaled, weights)))


@pytest.mark.parametrize("points", [CUBE, GATES])
@pytest.mark.parametrize("keyed", [False, True])
def test_symbolic_subdivision_and_original_indices(points, keyed):
    keys = np.arange(len(points), dtype=np.uint64)[::-1].copy() if keyed else None
    expected = exact_subdivision(points, keys)
    original = np.array(points, dtype=float)
    for permutation in (
        np.arange(len(points)),
        np.arange(len(points))[::-1],
        np.random.default_rng(56).permutation(len(points)),
    ):
        p = original[permutation]
        p.flags.writeable = False
        kw = dict(
            tie_policy="symbolic", site_keys=None if keys is None else keys[permutation]
        )
        mesh, report = trx.triangulate_with_report(p, profile="topology", **kw)
        check_adjacency(p, trx.Delaunay(*mesh[:5]))
        np.testing.assert_array_equal(canonical(permutation[mesh.simplices]), expected)
        np.testing.assert_array_equal(p, original[permutation])
        assert report.tie_key == ("site_keys" if keyed else "coordinates")
        assert report.events.dtype == np.int32 and report.events.shape[1] == 6
        for *rows, sign in report.events.tolist():
            sites = [points[permutation[i]] for i in rows]
            assert len(set(rows)) == 5 and abs(sign) == 1
            assert det([[1, *r, sum(v * v for v in r)] for r in sites]) == 0
        cells = mesh.simplices
        faces = mesh.faces
        edges = mesh.edges
        opposite = [[j for j in range(4) if j != i] for i in range(4)]
        pairs = list(combinations(range(4), 2))
        np.testing.assert_array_equal(
            faces.vertices[faces.ids - 1], np.sort(cells[:, opposite], axis=2)
        )
        np.testing.assert_array_equal(
            edges.vertices[edges.ids - 1], np.sort(cells, axis=1)[:, pairs]
        )
        other, trace = trx.triangulate_with_report(p, profile="connectivity", **kw)
        for a, b in zip(mesh[:3], other[:3], strict=True):
            np.testing.assert_array_equal(a, b)
        assert other.faces is other.edges is None
        np.testing.assert_array_equal(trace.events, report.events)


@pytest.mark.parametrize(
    ("execution", "threads"),
    [("cpu", 1), ("cpu", 2), ("cpu_dual", 2), ("cpu_spatial", 2), ("cpu_spatial", 4)],
)
def test_symbolic_execution(execution, threads):
    if (getattr(os, "process_cpu_count", os.cpu_count)() or 1) < threads:
        pytest.skip("insufficient CPU affinity")
    result = trx.triangulate_with_report(
        np.array(CUBE, dtype=float),
        execution=execution,
        threads=threads,
        tie_policy="symbolic",
    )
    assert (result.report.execution, result.report.threads) == (execution, threads)
    assert len(result.report.events) > 0
    np.testing.assert_array_equal(
        canonical(result.mesh.simplices), exact_subdivision(CUBE, None)
    )


@pytest.mark.parametrize(
    "call", [trx.triangulate, trx.delaunay_nm, trx.triangulate_with_report]
)
def test_strict_power_witness(call):
    with pytest.raises(trx.GeometryError, match="exact power tie") as caught:
        call(np.array(CUBE, dtype=float))
    error = caught.value
    assert isinstance(error, ValueError)
    assert (error.category, error.code) == ("degeneracy", "exact_power_tie")
    assert error.site_indices == (*error.generating_sites, error.tested_site)
    assert len(set(error.site_indices)) == 5
    assert all(0 <= i < len(CUBE) for i in error.site_indices)


def test_structured_diagnostics_and_limits():
    assert trx.__name__ == "trux"
    assert trx._native.__name__ == "trux._native"
    assert trx._native.Locator.__module__ == trx._native.__name__
    info = trx.provider_info()
    assert info.provider == "trux" and info.version == trx.__version__
    assert len(info.native_sha256) == 64
    assert info.limits.max_sites == 40000
    assert [trx.supports_site_count(i) for i in (3, 4, np.int64(40000), 40001)] == [
        False,
        True,
        True,
        False,
    ]
    mesh, report = trx.triangulate_with_report(CORNERS, weights=np.zeros(4))
    assert report.provider == info and report.weighted and report.tie_policy == "strict"
    assert report.events.shape == (0, 6) and report.tie_key is None
    assert len(mesh.simplices) == 1
    duplicate = np.vstack((CORNERS, [-0.0, 0.0, 0.0]))
    for p, category, code in [
        (duplicate, "duplicate_input", "duplicate_position"),
        (np.array(CUBE[:4], dtype=float), "rank_failure", "no_spatial_seed"),
        (np.empty((40001, 3)), "capacity_limit", "site_limit"),
        (np.empty((3, 3)), "invalid_input", "invalid_input"),
    ]:
        with pytest.raises(trx.GeometryError) as caught:
            trx.triangulate_with_report(p, tie_policy="symbolic")
        assert (caught.value.category, caught.value.code) == (category, code)
        if p is duplicate:
            assert caught.value.site_indices == (0, 4)
    assert issubclass(trx.EngineError, RuntimeError)


def test_tie_policy_validation_and_no_near_tie_tolerance():
    p = np.array(CUBE, dtype=float)
    for options in [
        dict(tie_policy="joggle"),
        dict(site_keys=np.arange(8)),
        dict(tie_policy="symbolic", weights=np.zeros(8)),
        dict(tie_policy="symbolic", execution="cpu_dual"),
    ]:
        with pytest.raises(ValueError):
            trx.triangulate_with_report(p, **options)
    for keys in [
        np.zeros(8, dtype=np.uint64),
        np.arange(7, dtype=np.uint64),
        np.arange(16, dtype=np.uint64)[::2],
        np.arange(8, dtype=float),
        np.arange(8, dtype=np.uint64)[:, None],
    ]:
        with pytest.raises((ValueError, TypeError)):
            trx.triangulate_with_report(p, tie_policy="symbolic", site_keys=keys)
    p = p[[0, 1, 2, 4, 7]]
    p[-1, 0] = np.nextafter(1.0, 2.0)
    strict = trx.triangulate(p)
    other, report = trx.triangulate_with_report(p, tie_policy="symbolic")
    assert not len(report.events)
    np.testing.assert_array_equal(other.simplices, strict.simplices)


@pytest.mark.parametrize("steps", [-65, -64, -63, -1, 0, 1, 63, 64, 65])
def test_insertion_at_walk_filter_limits(steps):
    # Unit spans give a mesh-wide orientation bound of 64 eps. The
    # fifth point crosses the face x+y+z=1 inside its circumcircle.
    z = 0.5 + steps * np.finfo(np.float64).eps
    points = np.vstack((CORNERS / 6, [0.25, 0.25, z]))
    expected = [[0, 1, 2, 4], [0, 1, 3, 4], [0, 2, 3, 4]]
    if steps < 0:
        expected.append([1, 2, 3, 4])
    ordinary = trx.delaunay_nm(points, faces=True)
    check_adjacency(points, ordinary)
    np.testing.assert_array_equal(canonical(ordinary.oriented_simplices), expected)
    regular = trx.regular_angstrom(points, np.zeros(len(points)))
    np.testing.assert_array_equal(regular.simplices, expected)
    assert regular.hidden.size == 0
