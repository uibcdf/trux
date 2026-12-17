"""Validation for the comparison harness, also runnable without CGAL."""

import numpy as np
import pytest

from benchmarks.compare_cgal import check, clouds, compare, trux_mesh
from benchmarks.resolve_flip import resolve

POINTS = np.array([[1.0, 0, 0], [0, 1, 0], [-1, -1, 0], [0, 0, 1], [0, 0, -1]])
TWO = np.array([[0, 1, 2, 3], [0, 1, 2, 4]])
THREE = np.array([[0, 1, 3, 4], [0, 2, 3, 4], [1, 2, 3, 4]])


@pytest.mark.parametrize("direction, expected", [(0, TWO), (1, THREE)])
@pytest.mark.parametrize("direct, centered", [(TWO, THREE), (THREE, TWO)])
def test_integer_plane_selects_both_sides_of_an_ulp(
    direct, centered, direction, expected
):
    weights = (POINTS**2).sum(axis=1) - 0.5
    weights[-1] = np.nextafter(weights[-1], direction)
    chosen, report = resolve(POINTS, weights, direct, centered)
    assert chosen is expected
    assert len(report["supported"]) == len(expected)
    assert len(report["rejected"]) == 5 - len(expected)


def test_refuse_ties_incomplete_flips_and_interference_by_another_site():
    weights = (POINTS**2).sum(axis=1) - 0.5
    with pytest.raises(ValueError, match="exact tie"):
        resolve(POINTS, weights, TWO, THREE)
    with pytest.raises(ValueError, match="one 2-3 flip"):
        resolve(POINTS, weights, TWO, THREE[:2])
    weights[-1] += 0.125
    with pytest.raises(ValueError, match="neither proposal"):
        resolve(np.vstack([POINTS, [0, 0, 0]]), np.append(weights, 100), TWO, THREE)


def test_reject_wrong_orientation_and_wrong_hidden_ids():
    tetra = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    cells = np.array([[0, 1, 2, 3]], dtype=np.int32)
    with pytest.raises(ValueError, match="orientation"):
        check(cells[:, [1, 0, 2, 3]], tetra, False, cells)
    with pytest.raises(AssertionError):
        check((cells, np.array([0], dtype=np.int32)), tetra, True, cells)


def test_reject_a_changed_output_after_warmup():
    name, xyz, _ = next(clouds(32, 67))
    calls = 0

    def changed(points, weights):
        nonlocal calls
        calls += 1
        result = trux_mesh(points, weights)
        return result if calls == 1 else result[:-1]

    with pytest.raises(ValueError, match="layout"):
        compare(name, xyz, None, changed, 2)
    assert calls == 2


def test_optional_adapter_rejects_invalid_arrays():
    cgal = pytest.importorskip("_trux_cgal")
    for bad in (
        POINTS[::-1],
        POINTS.astype("f4"),
        POINTS[:, 0],
        POINTS[:3],
        POINTS * np.nan,
    ):
        with pytest.raises(ValueError):
            cgal.triangulate(bad)
    for weights in (np.zeros(4), np.zeros((5, 1)), np.full(5, np.inf)):
        with pytest.raises(ValueError):
            cgal.triangulate(POINTS, weights)


def test_optional_adapter_preserves_output_and_site_ids():
    cgal = pytest.importorskip("_trux_cgal")
    points = np.array([[0.1, 0.1, 0.1], [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    cells, hidden = cgal.triangulate(points, np.array([-1.0, 0.0, 0.0, 0.0, 0.0]))
    ordinary = cgal.triangulate(points)
    check(
        ordinary,
        points,
        False,
        np.array([[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 3, 4], [0, 2, 3, 4]]),
    )
    points.fill(0)
    np.testing.assert_array_equal(cells, [[1, 2, 3, 4]])
    np.testing.assert_array_equal(hidden, [0])
