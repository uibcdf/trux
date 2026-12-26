"""Offline checks of the two cooperative grid widths and partial launches."""

from itertools import product

import pytest

from benchmarks.device.late_controls import BUILDS, SIZES, STEPS
from benchmarks.device.late_report import check, extra_bytes
from benchmarks.device.resident import MODES
from benchmarks.device.resident_report import rows
from benchmarks.device.slab_report import key
from benchmarks.device.waves import check_schedule
from benchmarks.device.whole_report import MATCH


def test_complete_meshes_and_reused_workspace():
    check(rows("late"), rows("late_repeat"), rows("late_sessions"))


@pytest.mark.parametrize(
    "n,extra", [(4096, 0), (4160, 0), (4161, 1), (4223, 63), (4224, 64), (4225, 64)]
)
def test_workspace_width(n, extra):
    for frames in (1, 2):
        assert extra_bytes(n, frames, "single") == 0
        for mode in MODES[1:]:
            assert extra_bytes(n, frames, mode) == frames * extra * 4 * (12 * n + 1)


def test_partial_launches_and_failure_isolation():
    ref = rows("late")[0]
    records = rows("late_tail")
    assert len(records) == 4
    assert {(r["mode"], r["weighted"]) for r in records} == set(
        product(MODES[1:], (False, True))
    )
    for r in records:
        assert r["native"] == ref["native"]
        assert r["programs"] == {k: ref["programs"][k] for k in (*BUILDS, "audit_w128")}
        assert [t["n"] for t in r["tails"]] == list(SIZES)
        assert len({t["geometry"] for t in r["tails"]}) == len(SIZES)
        assert [t["step"] for t in r["trials"]] == list(STEPS)
        for t in r["trials"]:
            s = t["schedule"]
            check_schedule("b128", s, 4233, frames=3)
            assert s["peak"] <= min(128, t["step"])
            if t["step"] > 65:
                assert s["peak"] > 64
            assert s["excluded"] == s["pairs"] > 0
        a, b = (r["errors"][name] for name in BUILDS)
        assert a == b
        assert a["status"] == [0, 16, 0] and a["overflow"] == 4 and a["capacity"] > 0
    for weighted in (False, True):
        a, b = (r for r in records if r["weighted"] == weighted)
        assert {**a, "mode": b["mode"]} == b


def test_short_instrumented_grid():
    (r,) = rows("late_short")
    assert r["native"] == rows("late")[0]["native"]
    assert len(r["programs"]["short"]) == len(r["geometry"]) == 64
    assert len(r["status"]) == 3
    assert all(status == 0 and cells > 0 for status, cells, _ in r["status"])


@pytest.mark.parametrize("suffix", ["controls", "smoke"])
def test_small_meshes_unchanged(suffix):
    programs = rows("late")[0]["programs"]
    builds = {k: programs[k] for k in ("w128", "audit_w128")}
    for a, b in zip(rows("ridge_" + suffix), rows("late_" + suffix), strict=True):
        assert b == {**a, "programs": builds}


@pytest.mark.parametrize(
    "suffix,variants,count",
    [
        ("pilot", ("packed", "fence", "paired"), 12),
        ("width", ("t32", "t64", "t256"), 8),
        ("grid", ("w96", "w112", "w128"), 8),
    ],
)
def test_screen_meshes(suffix, variants, count):
    expected = {key(r): r for r in rows("late") if r["bits"] == 64 and r["weighted"]}
    for r in rows("late_" + suffix):
        ref = expected.pop(key(r))
        assert all(r[k] == ref[k] for k in (*MATCH, "native"))
        assert len(set(r["programs"].values())) == 4
        assert set(r["results"]) == set(MODES[1:])
        for mode, trials in r["results"].items():
            assert tuple(trials) == tuple(r["programs"]) == ("ridge", *variants)
            for name, trial in trials.items():
                assert len(trial["ns"]) == count and min(trial["ns"]) > 0
                assert trial["status"] == 0 and trial["finite"] == r["cells"]
                if name in BUILDS:
                    assert trial["retries"] == ref["results"][mode][name]["retries"]
    assert not expected


@pytest.mark.parametrize(
    "field",
    [
        "peak",
        "excluded",
        "cut",
        "status",
        "timing",
        "retries",
        "sessions",
        "repeat",
        "searches",
        "geometry",
        "missing",
    ],
)
def test_reject_unmatched_data(field):
    series, repeat, sessions = (rows("late" + s) for s in ("", "_repeat", "_sessions"))
    trial = series[0]["results"]["mixed"]["w128"]
    if field == "peak":
        trial["schedule"]["peak"] = 64
    elif field == "excluded":
        trial["schedule"]["excluded"] -= 1
    elif field in ("cut", "status"):
        trial[field] = 2
    elif field == "timing":
        trial["ns"].pop()
    elif field == "retries":
        trial[field] = -1
    elif field == "sessions":
        sessions[-1]["results"]["w128"][0]["size"] -= 4
    elif field == "repeat":
        repeat.reverse()
    elif field == "searches":
        trial[field]["conflicts"] -= 1
    elif field == "geometry":
        series[-1]["geometry"] = ""
    elif field == "missing":
        sessions.pop()
    with pytest.raises(ValueError):
        check(series, repeat, sessions)
