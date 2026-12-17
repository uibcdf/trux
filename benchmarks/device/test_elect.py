"""Offline controls for early cooperative CUDA insertion rounds."""

import pytest

from benchmarks.device.elect_report import NEW, OLD, check, match_repeat, summary
from benchmarks.device.resident_report import rows
from benchmarks.device.waves import check_schedule


def test_matched_elections(capsys):
    data, repeat = rows("elect"), rows("elect_repeat")
    check(data, rows("elect_sessions"))
    match_repeat(data, repeat)
    summary(data, repeat)
    assert len(capsys.readouterr().out.splitlines()) == 11
    for record in data:
        old, new = (record["results"]["double"][k]["schedule"] for k in (OLD, NEW))
        assert new["accepted"] == old["accepted"] == record["n"] - 32
        assert new["rounds"] < old["rounds"]
        assert new["proposals"] < old["proposals"]


@pytest.mark.parametrize("suffix", ["controls", "smoke"])
def test_short_controls_match_previous_geometry(suffix):
    hashes = rows("elect")[0]["programs"]
    for prior, candidate in zip(
        rows("whole_" + suffix), rows("elect_" + suffix), strict=True
    ):
        assert candidate["programs"] == {k: hashes[k] for k in (NEW, "audit_" + NEW)}
        for k in ("weighted", "mode", "geometry", "sessions", "small"):
            assert candidate[k] == prior[k]
        assert set(candidate["cases"]) == set(prior["cases"])
        for name, case in candidate["cases"].items():
            ref = prior["cases"][name]
            assert case["geometry"] == ref["geometry"]
            for a, b in zip(ref["trials"], case["trials"], strict=True):
                assert (a["step"], a["status"]) == (b["step"], b["status"])
                if not any(b["status"]):
                    check_schedule("b64", b["schedule"], 65, frames=3)


@pytest.mark.parametrize(
    "field",
    [
        "program",
        "geometry",
        "rounds",
        "proposals",
        "missing",
        "cut",
        "session",
        "bytes",
        "mode",
        "timing",
    ],
)
def test_detect_incomplete_evidence(field):
    data, sessions = rows("elect"), rows("elect_sessions")
    row = data[0]
    variant = row["results"]["mixed"][NEW]
    if field == "program":
        row["programs"][NEW] = row["programs"][OLD]
    elif field == "geometry":
        row["geometry"] = ""
    elif field in ("rounds", "proposals"):
        variant["schedule"][field] += 1
    elif field == "missing":
        data.pop()
    elif field == "cut":
        variant["cut"] = 2
    elif field == "session":
        sessions[-1]["results"][NEW][0]["status"][0] = 2
    elif field == "bytes":
        sessions[-1]["results"][NEW][1]["size"] += 1
    elif field == "mode":
        row["results"].pop("mixed")
    elif field == "timing":
        variant["ns"].pop()
    with pytest.raises(ValueError):
        check(data, sessions)


@pytest.mark.parametrize(
    "field", ["inputs", "order", "precision", "missing", "counter"]
)
def test_detect_mismatched_repeat(field):
    repeat = rows("elect_repeat")
    r = repeat[0]
    if field == "inputs":
        r["input_digest"] = ""
    elif field == "order":
        r["results"]["mixed"] = dict(reversed(r["results"]["mixed"].items()))
    elif field == "precision":
        r["bits"] = 32
    elif field == "missing":
        repeat.pop()
    elif field == "counter":
        r["results"]["mixed"][NEW]["retries"] += 1
    with pytest.raises(ValueError):
        match_repeat(rows("elect"), repeat)
