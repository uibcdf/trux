"""Offline checks for the cooperative row budget and moving-frame records."""

import numpy as np
import pytest

from benchmarks.device.chunk_inputs import geometry
from benchmarks.device.chunk_report import (
    CANDIDATE,
    check,
    check_confirm,
    check_controls,
    check_series,
    references,
)
from benchmarks.device.resident_report import rows


def test_recorded_chunks():
    check()


def test_packed_cell_keys():
    xyz = np.zeros((40000, 3))
    xyz[[1, 2, 39999]] = np.eye(3)
    cells = np.array([[0, 1, 2, 39999]], dtype="i4")
    hidden = np.arange(3, 39999, dtype="i4")
    expected = geometry(xyz, (cells, hidden))
    assert geometry(xyz, (cells[:, [1, 2, 0, 3]], hidden)) == expected
    with pytest.raises(ValueError, match="orientation"):
        geometry(xyz, (cells[:, [0, 2, 1, 3]], hidden))
    with pytest.raises(ValueError, match="hidden"):
        geometry(xyz, (cells, hidden[:-1]))
    for bad in (-1, 40000, 65536):
        invalid = cells.copy()
        invalid[0, 3] = bad
        with pytest.raises(ValueError, match="index"):
            geometry(xyz, (invalid, hidden))


def test_packed_cells_preserve_multiplicity_and_ignore_order():
    xyz = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.0, 1, 0], [0.0, 0, 1], [0.0, 0, -1]])
    cells = np.array([[0, 1, 2, 3], [0, 2, 1, 4]], dtype="i4")
    hidden = np.array([], dtype="i4")
    assert geometry(xyz, (cells, hidden)) == geometry(xyz, (cells[::-1], hidden))
    assert geometry(xyz, (cells, hidden)) != geometry(xyz, (cells[[0, 1, 0]], hidden))


@pytest.mark.parametrize(
    "field", ["duplicate", "native", "prior", "dispute", "last", "frame", "missing"]
)
def test_reject_changed_reference(field):
    inputs = rows("chunk_inputs")
    if field == "duplicate":
        inputs.append(inputs[0])
    elif field in ("native", "prior"):
        inputs[0][field] = ""
    elif field == "dispute":
        inputs[-1]["disputes"].clear()
    elif field == "last":
        inputs[0]["frames"][-1] = "a" * 64
    elif field == "frame":
        inputs[-1]["frames"].pop()
    else:
        inputs.pop()
    with pytest.raises(ValueError):
        references(inputs)


@pytest.mark.parametrize(
    "field",
    [
        "digest",
        "frames",
        "programs",
        "width",
        "mode",
        "cache",
        "buffers",
        "order",
        "missing",
        "timing",
        "size",
        "pin",
        "close",
        "count",
    ],
)
def test_reject_unmatched_series(field):
    series = rows("chunk_sequence")
    r = series[-1]
    results = r["results"][CANDIDATE]
    if field == "digest":
        r["input_digest"] = ""
    elif field == "frames":
        r["frames"].reverse()
    elif field == "programs":
        r["programs"][CANDIDATE] = "0" * 64
    elif field == "width":
        r["width"] += 1
    elif field == "mode":
        r["mode"] = "double"
    elif field == "cache":
        r["reuse"] = False
    elif field == "buffers":
        r["buffers"] = 1
    elif field == "order":
        r["results"] = dict(reversed(r["results"].items()))
    elif field == "missing":
        series.pop()
    elif field == "timing":
        results["ns"].pop()
    elif field == "size":
        results["device"] += 4
    elif field == "pin":
        results["pinned"] = 0
    elif field == "close":
        results["close_ns"] = 0
    else:
        r["count"] -= 1
    with pytest.raises(ValueError):
        check_series(series, "sequence", references(rows("chunk_inputs")), {})


@pytest.mark.parametrize(
    "field", ["order", "size", "timing", "build", "input", "missing"]
)
def test_reject_broken_rotation(field):
    data = rows("chunk_confirm")
    programs = data[0]["programs"].copy()
    r = data[1]
    trials = r["trials"]
    if field == "order":
        trials.reverse()
    elif field == "size":
        trials[2]["device"] += 4
    elif field == "timing":
        trials[-1]["seed_ns"] = 0
    elif field == "input":
        r["frames"].pop()
    elif field == "build":
        r["programs"][CANDIDATE] = ""
    else:
        trials.pop()
    with pytest.raises(ValueError):
        check_confirm(data, references(rows("chunk_inputs")), programs)


@pytest.mark.parametrize(
    "field",
    [
        "cut",
        "single",
        "recovery",
        "counter",
        "errors",
        "drain",
        "pair",
        "case",
        "missing",
    ],
)
def test_reject_changed_controls(field):
    data = rows("chunk_controls")
    record = data[-1]
    large = record["large"]["trials"][CANDIDATE][0]
    small = record["results"][CANDIDATE]
    if field == "cut":
        large["step"] -= 1
    elif field == "single":
        data[0]["large"]["trials"][CANDIDATE][0]["status"][0][0] = 0
    elif field == "recovery":
        large["status"][0][0] = 2
    elif field == "counter":
        large["schedule"]["accepted"] -= 1
    elif field == "errors":
        small["trials"][0]["status"][2] = 0
    elif field == "drain":
        small["drained"] = False
    elif field == "pair":
        large["schedule"]["excluded"] -= 1
    elif field == "case":
        small["small"]["trials"].pop()
    else:
        data.pop()
    with pytest.raises(ValueError):
        check_controls(data, references(rows("chunk_inputs")), {})
