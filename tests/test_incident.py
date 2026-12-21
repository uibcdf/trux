"""Independent exact containment checks of the batched incident locator."""

from fractions import Fraction
from itertools import product
from math import nextafter

import numpy as np
import pytest
import trux as trx


def fpoint(row):
    return tuple(Fraction(float(value)) for value in row)


def orient(row):
    a, b, c = [tuple(q[k] - row[0][k] for k in range(3)) for q in row[1:]]
    return (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )


def exhaustive(points, mesh, query):
    q = fpoint(query)
    found = {}
    status = 0
    for i, ids in enumerate(mesh.simplices):
        row = [points[v] for v in ids]
        whole = orient(row)
        assert whole != 0
        parts = [orient(row[:k] + [q] + row[k + 1 :]) for k in range(4)]
        if all(x * whole >= 0 for x in parts):
            mask = sum(1 << k for k, x in enumerate(parts) if x == 0)
            found[i] = mask
            status = max(status, 1)
            if any(mesh.neighbors[i, k] < 0 and x == 0 for k, x in enumerate(parts)):
                status = 2
    return found, status


def compare(mesh, points, queries):
    points = list(map(fpoint, points))
    result = mesh.locate_incident(queries)
    assert result.offsets.dtype == np.int64 and result.cells.dtype == np.int32
    assert result.status.dtype == result.zero_masks.dtype == np.uint8
    assert len(result.offsets) == len(queries) + 1
    assert len(result.status) == len(queries)
    assert result.offsets[0] == 0
    assert result.offsets[-1] == len(result.cells) == len(result.zero_masks)
    mapped = []
    for i, query in enumerate(queries):
        start, stop = result.offsets[i : i + 2]
        expected, status = exhaustive(points, mesh, query)
        found = dict(
            zip(result.cells[start:stop], result.zero_masks[start:stop], strict=True)
        )
        assert len(found) == stop - start
        assert found == expected
        assert result.status[i] == status
        mapped.append(found)
    repeated = mesh.locate_incident(queries)
    for first, second in zip(result, repeated, strict=True):
        np.testing.assert_array_equal(first, second)
    return result, mapped


def test_face_and_two_one_ulp_offsets():
    points = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 0.25, 0.25],
            [2.25, 0.25, 0.125],
        ],
    )
    queries = np.array(
        [[x, 0.25, 0.25] for x in (1.0, nextafter(1.0, 0.0), nextafter(1.0, 2.0))]
        + [[-1.0, 0.25, 0.25], [1.0, 0.0, 0.0]],
    )
    supports = []
    for order in (np.arange(5), np.array([4, 1, 3, 0, 2])):
        p = points[order].copy()
        mesh = trx.triangulate(p, outputs={"simplices", "neighbors", "locator"})
        result, hits = compare(mesh, p, queries)
        np.testing.assert_array_equal(np.diff(result.offsets)[:4], [2, 1, 1, 0])
        np.testing.assert_array_equal(result.status, [1, 1, 1, 0, 2])
        assert all(mask.bit_count() == 1 for mask in hits[0].values())
        supports.append(
            [
                {
                    (
                        tuple(sorted(order[mesh.simplices[cell]])),
                        tuple(
                            sorted(
                                order[site]
                                for k, site in enumerate(mesh.simplices[cell])
                                if mask & (1 << k)
                            )
                        ),
                    )
                    for cell, mask in matches.items()
                }
                for matches in hits
            ]
        )
        held = p.copy()
        p.fill(0.0)
        compare(mesh, held, queries)
    assert supports[0] == supports[1]


def test_interior_edge_vertex_and_hull_face():
    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.25] * 3]
    )
    mesh = trx.triangulate(points, outputs={"simplices", "neighbors", "locator"})
    queries = np.array(
        [[0.125] * 3, [0.25] * 3, [0.0, 0.25, 0.25], [0.375, 0.1875, 0.125]]
    )
    result, hits = compare(mesh, points, queries)
    np.testing.assert_array_equal(np.diff(result.offsets), [3, 4, 1, 1])
    np.testing.assert_array_equal(result.status, [1, 1, 2, 1])
    assert all(mask.bit_count() == 2 for mask in hits[0].values())
    assert all(mask.bit_count() == 3 for mask in hits[1].values())
    assert list(hits[-1].values()) == [0]


def test_symbolic_cube_with_optional_locator():
    points = np.array(list(product([0.0, 2.0], repeat=3)))
    queries = np.array([[1.0] * 3, [0.0, 1.0, 1.0], [2.0] * 3, [-1.0, 1.0, 1.0]])
    for keys in (np.arange(8, dtype=np.uint64), np.arange(7, -1, -1, dtype=np.uint64)):
        mesh = trx.triangulate_with_report(
            points,
            tie_policy="symbolic",
            site_keys=keys,
            outputs={"simplices", "neighbors", "locator"},
        ).mesh
        result, _ = compare(mesh, points, queries)
        np.testing.assert_array_equal(result.status, [1, 2, 2, 0])
        empty = mesh.locate_incident(np.empty((0, 3)))
        np.testing.assert_array_equal(empty.offsets, [0])
        assert not len(empty.cells) and not len(empty.status)
    mesh = trx.triangulate(points[[0, 1, 2, 4]])
    with pytest.raises(ValueError, match="locator"):
        mesh.locate_incident(queries)
