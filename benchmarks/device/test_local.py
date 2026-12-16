"""Offline coverage of local conflict search, recovery and the timing matrix."""

from itertools import product

import numpy as np
import pytest

from benchmarks.device import local, local_report
from benchmarks.device.local_controls import smoke
from benchmarks.device.resident import MODES, cpu
from benchmarks.device.resident_report import rows


def test_recorded_comparison():
    series = rows("local")
    assert len(local_report.check(series)) == 40
    for row in series:
        if row["n"] == 1023:
            for mode in ("double", "mixed"):
                results = row["results"][mode]
                a, b = (results[k]["checks"] for k in ("local", "star"))
                assert b["scans"] < a["scans"]
                assert b["visited"] < a["visited"] < a["active"]


@pytest.mark.parametrize(
    "kind, message",
    [
        ("incomplete", "matrix"),
        ("stale", "reference"),
        ("duplicate", "duplicate"),
        ("missing", "missing route"),
        ("conflicts", "changed cavity"),
        ("unvisited", "inconsistent search"),
        ("recovery", "unexpected CPU"),
        ("timing", "missing timings"),
    ],
)
def test_report_detects_incomplete_evidence(kind, message):
    series = rows("local")
    row = next(r for r in series if r["n"] == 1023 and r["bits"] == 64)
    results = row["results"]["mixed"]
    star = results["star"]
    if kind == "incomplete":
        series.pop()
    if kind == "stale":
        row["input_digest"] = "stale"
    if kind == "duplicate":
        series[-1] = series[0]
    if kind == "missing":
        del results["local"]
    if kind == "conflicts":
        star["checks"]["conflicts"] += 1
    if kind == "unvisited":
        star["checks"]["visited"] = 0
    if kind == "recovery":
        star["device"] -= 1
    if kind == "timing":
        star["total_ns"].pop()
    with pytest.raises(ValueError, match=message):
        local_report.check(series)


def test_strict_controls_and_cuts():
    controls = rows("local_controls")
    assert len(controls) == 6
    assert {(r["weighted"], r["mode"]) for r in controls} == set(
        product((False, True), MODES)
    )
    run = rows("local")[0]
    previous = {(r["weighted"], r["mode"]): r for r in rows("slabs_controls")}
    for r in controls:
        ref = previous[r["weighted"], r["mode"]]
        assert all(ref[k] == v for k, v in r["small"]["tag"].items())
        assert (r["programs"], r["native"]) == (run["programs"], run["native"])
        assert set(r["small"]) == set(local.ROUTES)
        for control in r["small"].values():
            counts = control["counts"]
            assert all(
                counts[k] for k in ("recovered", "device", "rejected", "exact_tests")
            )
            assert all(not int(status) & 8 for status in control["status"])
        names = {"cuts", "coordinate_guard"}
        if r["weighted"]:
            names.update(("weight_guard", "removed"))
        assert set(r["cases"]) == names
        for name, case in r["cases"].items():
            assert case["geometry"] == ref["cases"][name]["geometry"]
            assert set(case["checks"]) == set(local.ROUTES[1:])
            for c in case["checks"].values():
                local_report.check_counts(c, 3 * (65 - 4))
                if name == "cuts" and r["mode"] != "single":
                    assert set(case["device"].values()) == {3}
                    assert c["searches"] == 3 * (65 - 4)
                    if r["weighted"]:
                        assert c["hidden"] > 0


@pytest.mark.parametrize("mode", MODES)
def test_smoke_has_a_hidden_insertion_before_the_first_cut(mode):
    p, w = smoke(mode)
    assert np.array_equal(cpu(p[0, :5], w[0, :5])[1], [4])
    assert 4 in cpu(p[0], w[0])[1]


def test_smoke_exercises_the_last_resort_scan_for_hidden_sites():
    smoke_runs = rows("local_smoke")
    assert len(smoke_runs) == 3
    assert {r["mode"] for r in smoke_runs} == set(MODES)
    for r in smoke_runs:
        case = r["cases"]["smoke"]
        star = case["checks"]["star"]
        local_report.check_counts(star, 34)
        assert star["scans"] == star["hidden"] == 1
        assert case["checks"]["local"]["scans"] > star["scans"]
        assert case["device"]["star"] >= 1
