"""Independent integer tests and offline checks of CUDA ridge certificates."""

from itertools import product

import pytest

from benchmarks.device.resident import MODES
from benchmarks.device.resident_report import rows
from benchmarks.device.ridge_controls import BUILDS
from benchmarks.device.ridge_exact import replay
from benchmarks.device.ridge_report import check
from benchmarks.device.waves import check_schedule


@pytest.mark.parametrize("seed", [308, 421, 56])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_integer_round(seed, weighted, dtype):
    accepted, hidden, pairs, exterior = replay(seed, weighted, dtype)
    assert accepted > 1 and 0 < exterior < pairs
    assert bool(hidden) == weighted


def test_recorded_full_meshes():
    check(rows("ridge"), rows("ridge_repeat"), rows("ridge_sessions"))


def test_recorded_prefix_ties_and_short_launches():
    records = rows("ridge_challenge")
    hashes = rows("ridge")[0]["programs"]
    assert len(records) == 6
    assert {(r["mode"], r["weighted"]) for r in records} == set(
        product(MODES, (False, True))
    )
    for r in records:
        assert r["programs"] == {k: hashes[k] for k in (*BUILDS, "audit_ridge")}
        assert r["ties"] == {k: 2 for k in BUILDS}
        assert [t["step"] for t in r["trials"]] == [96, 31, 1]
        for t in r["trials"]:
            if r["mode"] == "single":
                assert t["status"] == [2, 2, 2]
                continue
            assert t["status"] == [0, 0, 0]
            counts = t["schedule"]
            check_schedule("b64", counts, 96, frames=3)
            assert counts["pairs"] == counts["excluded"]
            assert bool(counts["pairs"]) == (t["step"] > 1)


@pytest.mark.parametrize("suffix", ["smoke", "controls"])
def test_recorded_stress(suffix):
    hashes = rows("ridge")[0]["programs"]
    for a, b in zip(rows("elect_" + suffix), rows("ridge_" + suffix), strict=True):
        assert b["programs"] == {k: hashes[k] for k in ("ridge", "audit_ridge")}
        for k in ("native", "mode", "weighted", "geometry", "sessions", "small"):
            assert b[k] == a[k]
        assert set(a["cases"]) == set(b["cases"])
        for case, ref in a["cases"].items():
            trial = b["cases"][case]
            assert trial["geometry"] == ref["geometry"]
            for x, y in zip(trial["trials"], ref["trials"], strict=True):
                assert (x["step"], x["status"]) == (y["step"], y["status"])
                if not any(x["status"]):
                    schedule = x["schedule"]
                    check_schedule("b64", schedule, 65, frames=3)
                    if b["mode"] != "single":
                        assert schedule["pairs"] == schedule["excluded"]


@pytest.mark.parametrize(
    "field",
    [
        "pairs",
        "excluded",
        "retries",
        "cut",
        "geometry",
        "audit",
        "repeat",
        "sessions",
        "timing",
        "baseline",
    ],
)
def test_reject_unmatched_data(field):
    series, repeat, sessions = (rows("ridge" + s) for s in ("", "_repeat", "_sessions"))
    candidate = series[0]["results"]["mixed"]["ridge"]
    if field in ("pairs", "excluded"):
        candidate["schedule"][field] -= 1
    elif field == "retries":
        candidate["retries"] = 2**32
    elif field == "cut":
        candidate["cut"] = 2
    elif field == "geometry":
        series[-1]["geometry"] = ""
    elif field == "audit":
        candidate["searches"]["conflicts"] -= 1
    elif field == "repeat":
        repeat[0]["programs"]["ridge"] = ""
    elif field == "sessions":
        sessions[0]["results"]["ridge"][0]["size"] += 4
    elif field == "timing":
        candidate["ns"].pop()
    elif field == "baseline":
        series[0]["results"]["double"]["e4096"]["schedule"]["excluded"] += 1
    with pytest.raises(ValueError):
        check(series, repeat, sessions)
