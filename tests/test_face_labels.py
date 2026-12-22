"""Exact final ordinary face labels and parent supports."""

from itertools import combinations, product
from math import nextafter

import numpy as np
import pytest
import trux as trx
from test_geometry import det

TOPOLOGY = {"simplices", "neighbors", "neighbor_slots", "faces", "edges"}
INTRINSIC = 0
COSPHERICAL = 1
HULL = 2


def lifted(points):
    ratios = [[float(x).as_integer_ratio() for x in row] for row in points]
    scale = max(d for row in ratios for _, d in row)
    xyz = [[n * (scale // d) for n, d in row] for row in ratios]
    return [[1, *row, sum(x * x for x in row)] for row in xyz]


def parent_supports_exact(points):
    lift = lifted(points)
    parents = set()
    for ids in combinations(range(len(lift)), 4):
        tetra = [lift[i] for i in ids]
        vol = det([row[:4] for row in tetra])
        if vol == 0:
            continue
        sides = [vol * det([*tetra, row]) for row in lift]
        if min(sides) == 0:
            parents.add(tuple(i for i, value in enumerate(sides) if value == 0))
    return parents


def check_labels(points, mesh):
    lift = lifted(points)
    faces = mesh.faces
    assert faces.labels.shape == (len(faces.vertices),)
    assert faces.labels.dtype == np.uint8
    labels = np.full(len(faces.vertices), 255, dtype=np.uint8)
    components = [{int(i) for i in row} for row in mesh.simplices]
    root = list(range(len(components)))

    def find(i):
        while root[i] != i:
            i = root[i]
        return i

    for row, ids in enumerate(mesh.simplices.tolist()):
        plane = [lift[i] for i in ids]
        volume = det([r[:4] for r in plane])
        assert volume > 0
        for slot, peer in enumerate(mesh.neighbors[row].tolist()):
            face = int(faces.ids[row, slot]) - 1
            np.testing.assert_array_equal(
                faces.vertices[face], sorted(ids[:slot] + ids[slot + 1 :])
            )
            if peer < 0:
                assert labels[face] == 255
                labels[face] = HULL
                continue
            opposite = mesh.neighbor_slots[row, slot]
            assert faces.ids[peer, opposite] - 1 == face
            if peer < row:
                continue
            assert labels[face] == 255
            q = int(mesh.simplices[peer, opposite])
            value = volume * det([*plane, lift[q]])
            assert value >= 0
            labels[face] = COSPHERICAL if value == 0 else INTRINSIC
            if labels[face] == COSPHERICAL:
                a, b = find(row), find(peer)
                if a != b:
                    root[b] = a
                    components[a].update(components[b])
    np.testing.assert_array_equal(faces.labels, labels)
    return {tuple(sorted(sites)) for i, sites in enumerate(components) if root[i] == i}


def test_face_labels_are_opt_in_and_hull_has_its_own_label():
    p = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    ordinary = trx.triangulate(p, profile="topology")
    assert type(ordinary.faces) is trx.Faces
    reduced = trx.triangulate(p, outputs={"face_labels"})
    assert reduced.simplices is reduced.neighbors is reduced.edges is None
    assert type(reduced.faces) is trx.LabeledFaces
    np.testing.assert_array_equal(reduced.faces.vertices, ordinary.faces.vertices)
    np.testing.assert_array_equal(reduced.faces.ids, ordinary.faces.ids)
    np.testing.assert_array_equal(reduced.faces.labels, [HULL] * 4)
    with pytest.raises(trx.GeometryError, match="requires ordinary"):
        trx.triangulate(p, weights=np.zeros(len(p)), outputs={"face_labels"})


def test_one_ulp_away_from_an_exact_cospherical_face():
    p = np.array(
        [
            [-5.0, 0.0, 0.0],
            [3.0, 4.0, 0.0],
            [3.0, -4.0, 0.0],
            [0.0, 0.0, 5.0],
            [0.0, 0.0, -5.0],
        ]
    )
    with pytest.raises(trx.GeometryError, match="exact power tie"):
        trx.triangulate(p, outputs=TOPOLOGY | {"face_labels"})
    symbolic = trx.triangulate_with_report(
        p, tie_policy="symbolic", outputs=TOPOLOGY | {"face_labels"}
    ).mesh
    assert check_labels(p, symbolic) == {tuple(range(5))}
    assert (symbolic.faces.labels == COSPHERICAL).any()
    for target in (0.0, -np.inf):
        q = p.copy()
        q[-1, -1] = nextafter(-5.0, target)
        ordinary = trx.triangulate(q, outputs=TOPOLOGY | {"face_labels"})
        assert check_labels(q, ordinary) == parent_supports_exact(q)
        assert (ordinary.faces.labels == INTRINSIC).any()
        assert not (ordinary.faces.labels == COSPHERICAL).any()


@pytest.mark.parametrize("width", [2, 3])
def test_exact_parent_supports_are_invariant_across_symbolic_orders(width):
    p = np.array(list(product(range(width), [0, 1], [0, 1])), dtype=np.float64)
    expected = parent_supports_exact(p)
    assert len(expected) == width - 1 and all(len(parent) == 8 for parent in expected)
    # The chosen priorities use identical input IDs with two different orders.
    keys = np.arange(len(p), dtype=np.uint64)
    for priority in (keys, keys[::-1].copy()):
        mesh, report = trx.triangulate_with_report(
            p,
            tie_policy="symbolic",
            site_keys=priority,
            outputs=TOPOLOGY | {"face_labels"},
        )
        plain, trace = trx.triangulate_with_report(
            p, tie_policy="symbolic", site_keys=priority, profile="topology"
        )
        assert len(report.events) > 0
        np.testing.assert_array_equal(report.events, trace.events)
        for field in ("simplices", "neighbors", "neighbor_slots"):
            np.testing.assert_array_equal(getattr(mesh, field), getattr(plain, field))
        np.testing.assert_array_equal(mesh.faces.ids, plain.faces.ids)
        np.testing.assert_array_equal(mesh.faces.vertices, plain.faces.vertices)
        np.testing.assert_array_equal(mesh.edges.ids, plain.edges.ids)
        np.testing.assert_array_equal(mesh.edges.vertices, plain.edges.vertices)
        assert check_labels(p, mesh) == expected
        assert (mesh.faces.labels == COSPHERICAL).any()
        assert (mesh.faces.labels == INTRINSIC).any() == (width > 2)


def test_construction_tie_can_disappear_from_final_faces():
    # TopoMT separated_gates prepared in nm.
    p = (
        np.array(
            [
                [0.0, -2.0, 0.0],
                [0.0, 2.0, 0.0],
                [-8.0, 0.0, 2.0],
                [-8.0, 0.0, -2.0],
                [8.0, 0.0, 2.0],
                [8.0, 0.0, -2.0],
            ]
        )
        / 10.0
    )
    mesh, trace = trx.triangulate_with_report(
        p, tie_policy="symbolic", outputs=TOPOLOGY | {"face_labels"}
    )
    assert len(trace.events) > 0
    assert check_labels(p, mesh) == parent_supports_exact(p)
    assert not (mesh.faces.labels == COSPHERICAL).any()


@pytest.mark.parametrize(
    "execution, threads", [("cpu", 2), ("cpu_dual", 2), ("cpu_spatial", 4)]
)
def test_label_selection_in_parallel_modes(execution, threads):
    from test_modes import require_budget

    require_budget(threads)
    points = np.random.default_rng(101).normal(size=(32, 3))
    result = trx.triangulate(
        points,
        outputs=TOPOLOGY | {"face_labels"},
        execution=execution,
        threads=threads,
    )
    assert check_labels(points, result)
    assert (result.faces.labels == INTRINSIC).any()
    assert not (result.faces.labels == COSPHERICAL).any()
