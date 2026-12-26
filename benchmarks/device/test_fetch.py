"""Reproduce the insertion experiment offline and reject mismatched trials."""

import pytest

from benchmarks.device.chunk_report import QN, references
from benchmarks.device.fetch_report import (
    capacities,
    checks,
    controls,
    matched,
    report,
    screens,
)
from benchmarks.device.resident_report import rows


def test_fetch_report(capsys):
    report()
    assert len(capsys.readouterr().out.splitlines()) == 47


@pytest.mark.parametrize("field", ["excluded", "proposals", "rounds"])
def test_fetch_rejects_schedule_change(field):
    data = rows("fetch_checks")
    data[0]["results"]["mixed"]["fetch"]["schedule"][field] += 1
    with pytest.raises(ValueError, match="admission"):
        checks(data, {})


def test_fetch_rejects_missing_precision_or_reference():
    data = rows("fetch_checks")
    with pytest.raises(ValueError, match="incomplete"):
        checks(data[1:], {})
    row = next(r for r in data if r["bits"] == 32)
    del row["results"]["single"]
    with pytest.raises(ValueError, match="precision"):
        checks(data, {})


def test_fetch_rejects_broken_isolation_or_recovery():
    (data,) = rows("fetch_controls")
    sessions = rows("fetch_sessions")
    (smoke,) = rows("fetch_smoke")
    controls(data, sessions, smoke, {})
    data["cases"][0]["errors"]["fetch"]["status"][1] = 0
    with pytest.raises(ValueError, match="failure isolation"):
        controls(data, sessions, smoke, {})
    sessions[0]["results"]["fetch"][0]["status"][0] = 0
    with pytest.raises(ValueError, match="session"):
        controls(rows("fetch_controls")[0], sessions, smoke, {})


def test_fetch_rejects_unmatched_trial():
    refs = references(rows("chunk_inputs"))
    data = rows("fetch")
    matched(data, refs, {})
    row = data[0]
    t = next(x for x in row["trials"] if x["variant"] == "fetch")
    for obj, key, bad, message in (
        (row, "reverse", not row["reverse"], "repetition"),
        (row["programs"], "fetch", row["programs"]["pack"], "identical"),
        (row, "frames", row["frames"][::-1], "motion"),
        (t, "total_ns", 0, "time"),
        (t, "device", t["device"] + 4, "allocation"),
        (t["counters"][0], 2, t["counters"][0][2] + 1, "retry|retries|counts"),
    ):
        old, obj[key] = obj[key], bad
        with pytest.raises(ValueError, match=message):
            matched(data, refs, {})
        obj[key] = old


def test_fetch_screen_matches_reference(capsys):
    data = rows("fetch_screen")
    ref = references(rows("chunk_inputs"))[QN, True]
    screens(data, ref)
    assert len(capsys.readouterr().out.splitlines()) == 15
    data[-1]["reverse"] = False
    with pytest.raises(ValueError, match="screening"):
        screens(data, ref)


def test_capacity_rejects_wrong_size_or_reordered_trial():
    refs = references(rows("chunk_inputs"))
    data = rows("fetch_capacity")
    known = {}
    groups = matched(rows("fetch"), refs, known)
    capacities(data, refs, known, groups)
    trial = next(t for t in data[0]["trials"] if t["variant"] == "direct")
    assert trial["pinned"] == 0
    for key, value in (
        ("variant", "sync"),
        ("pinned", 1),
        ("device", trial["device"] + 4),
    ):
        old, trial[key] = trial[key], value
        with pytest.raises(ValueError, match="allocation|capacity"):
            capacities(data, refs, known, groups)
        trial[key] = old
