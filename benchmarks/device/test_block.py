"""Check block-local mark lifetimes, session sizes and complete CUDA records."""

import pytest

from benchmarks.device.block_controls import BUILDS, check_scans
from benchmarks.device.block_report import check, check_grid, workspace
from benchmarks.device.local_report import check_counts
from benchmarks.device.resident_report import rows
from benchmarks.device.waves import check_schedule


def test_recorded_searches_and_storage():
    data = rows("block")
    check(data, rows("block_repeat"), rows("block_sessions"))
    check_grid(data, rows("block_grid"), rows("block_updates"))


@pytest.mark.parametrize(
    "n,width",
    [(32, 64), (4160, 64), (4161, 65), (4223, 127), (4224, 128), (40000, 128)],
)
@pytest.mark.parametrize("mode", ["single", "double", "mixed"])
def test_mark_allocation(n, width, mode):
    for frames, buffers, cache in ((1, 0, False), (2, 2, True)):
        dense, shared = (workspace(n, mode, k, frames, buffers, cache) for k in BUILDS)
        assert dense - shared == frames * 48 * n * (64 if mode == "single" else width)


def test_exhaustive_scan_larger_than_mark_table():
    main = rows("block")[0]
    double, mixed = rows("block_scan")
    assert (double["mode"], mixed["mode"]) == ("double", "mixed")
    for data in (double, mixed):
        assert data["native"] == main["native"]
        assert data["programs"] == main["programs"]
        check_scans(data["records"])
        for n, r in zip((519, 520, 521), data["records"], strict=True):
            check_schedule("b1", r["schedule"], n)
            check_counts(r["searches"], n - 4)
            assert r["status"][0][0] == 0
            assert r["searches"]["hidden"] == min(8, n - 512)
    for a, b in zip(double["records"], mixed["records"], strict=True):
        assert a["status"][0][:2] == b["status"][0][:2]
        assert {**a, "status": b["status"]} == b


@pytest.mark.parametrize(
    "field", ["active", "hidden", "visited", "scans", "searches", "conflicts"]
)
def test_reject_incomplete_scan(field):
    records = rows("block_scan")[0]["records"]
    records[-1]["searches"][field] = records[-2]["searches"][field]
    if field == "hidden":
        records[-1]["searches"][field] += 1
    with pytest.raises(ValueError):
        check_scans(records)


def test_partial_grid_and_failures():
    programs = rows("block")[0]["programs"]
    for a, b in zip(rows("late_tail"), rows("block_tail"), strict=True):
        assert b == {
            **a,
            "programs": {k: programs[k] for k in (*BUILDS, "audit_overlay")},
            "errors": {k: a["errors"]["w128"] for k in BUILDS},
        }


@pytest.mark.parametrize("suffix", ["controls", "smoke", "short"])
def test_small_grids_and_recovery(suffix):
    programs = rows("block")[0]["programs"]
    for a, b in zip(rows("late_" + suffix), rows("block_" + suffix), strict=True):
        assert b == {**a, "programs": b["programs"]}
        if suffix == "short":
            assert len(b["programs"]["short"]) == 64 and a["programs"] != b["programs"]
        else:
            assert b["programs"] == {
                k: programs[k] for k in ("overlay", "audit_overlay")
            }


@pytest.mark.parametrize(
    "field",
    [
        "status",
        "cut",
        "retries",
        "searches",
        "pairs",
        "geometry",
        "programs",
        "timing",
        "size",
        "order",
    ],
)
def test_reject_changed_mesh_or_session(field):
    data, repeat, sessions = (rows("block" + s) for s in ("", "_repeat", "_sessions"))
    v = data[0]["results"]["mixed"]["overlay"]
    if field in ("status", "cut", "retries"):
        v[field] += 1
    elif field == "searches":
        v[field]["visited"] += 1
    elif field == "pairs":
        v["schedule"]["pairs"] -= 1
    elif field == "geometry":
        data[-1][field] = ""
    elif field == "programs":
        data[2][field]["audit_w128"] = ""
    elif field == "timing":
        v["ns"].pop()
    elif field == "size":
        sessions[0]["results"]["overlay"][0]["size"] += 4
    elif field == "order":
        repeat.reverse()
    with pytest.raises(ValueError):
        check(data, repeat, sessions)


@pytest.mark.parametrize(
    "field", ["size", "timing", "digest", "first", "programs", "frames"]
)
def test_reject_changed_live_comparison(field):
    screen, timed = rows("block_grid"), rows("block_updates")
    trial = screen[0]["results"]["block"]
    if field == "size":
        trial["size"] += 4
    elif field == "timing":
        trial["ns"][1] = 0
    elif field == "digest":
        timed[0]["input_digest"] = ""
    elif field == "first":
        trial["first_ns"] = 0
    elif field == "programs":
        timed[0]["programs"]["overlay"] = ""
    elif field == "frames":
        screen[0]["frames"] = 2
    with pytest.raises(ValueError):
        check_grid(rows("block"), screen, timed)
