"""Check replay and publication without requiring a Geogram installation."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.compare_geogram import inputs, measure, oracle
from benchmarks.summary import competitors, paired, qhull, records, trajectories


def test_reject_wrong_input_or_reference():
    row = records("cgal")[0]
    with pytest.raises(ValueError, match="input digest"):
        inputs(dict(row, seed=row["seed"] + 1), {})
    p, w, _ = inputs(row, {})
    with pytest.raises(ValueError, match="reference|control"):
        oracle(dict(row, canonical="wrong"), p, w)


def test_reject_mutating_adapter():
    row = records("cgal")[0]

    def broken(points, weights):
        points[0, 0] += 1

    with pytest.raises(ValueError, match="changed the inputs"):
        measure(row, {}, broken)


def test_tables_are_current():

    guide = Path(__file__).with_name("README.md").read_text()
    for table in (competitors(), qhull(), trajectories()):
        assert guide.count(table) == 1


def test_report_rejects_unpaired_or_modified_timings():
    row = records("geogram")[0]
    with pytest.raises(ValueError, match="samples"):
        paired(row, "geogram", 4)
    with pytest.raises(ValueError, match="median"):
        paired(dict(row, median_ms={}), "geogram", 6)


@pytest.mark.skipif(
    importlib.util.find_spec("_trux_geogram") is None,
    reason="optional Geogram benchmark",
)
def test_adapter_in_dedicated_process():
    # Keep Geogram's global process settings out of the pytest interpreter.
    code = """
import numpy as np
import _trux_geogram as geo
from benchmarks.compare_cgal import check, reference

points = np.array([[0.1,0.1,0.1], [0,0,0], [1,0,0], [0,1,0], [0,0,1]], dtype=float)
weights = np.array([-1.,0,0,0,0])
cells, hidden = geo.triangulate(points, weights)
ordinary = geo.triangulate(points)
check(ordinary, points, False, reference(points,None)[0])
points.fill(0)
np.testing.assert_array_equal(cells, [[1,2,3,4]])
np.testing.assert_array_equal(hidden, [0])
for p, w in [(points[::-1], None), (points.astype("f4"), None), (points[:4], None),
             (points, weights[1:]), (points, np.full(5, np.nan)),
             (points, np.array([1.7e308, -1.7e308, 0., 0., 0.]))]:
    try:
        geo.triangulate(p, w)
    except ValueError:
        continue
    raise AssertionError("invalid input accepted")
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=20)
