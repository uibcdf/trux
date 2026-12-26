"""Check the compiled kernels, launch trace and matched timing protocol offline."""

from itertools import permutations

import pytest

from benchmarks.device.chunk_report import references
from benchmarks.device.finish_bench import SPLIT_BUILDS, split_order
from benchmarks.device.finish_report import replay
from benchmarks.device.resident_report import rows
from benchmarks.device.split_code import decode
from benchmarks.device.split_code import verify as verify_code
from benchmarks.device.split_report import report
from benchmarks.device.split_trace import verify as verify_trace


@pytest.mark.parametrize("route", ("gpu", "fixed"))
def test_each_order_once(route):
    orders = []
    for reverse in (False, True):
        group = [b for r, b in split_order(reverse) if r == route]
        assert len(group) == 9
        orders.extend(tuple(group[i : i + 3]) for i in range(0, 9, 3))
    assert sorted(orders) == sorted(permutations(SPLIT_BUILDS))


def test_wave_bytes_match_the_correct_parent():
    (record,) = rows("split_code")
    verify_code(record)
    kernels = record["kernels"]["split"]
    by_key = {decode(s): s for s in kernels}
    live = by_key["mixed", 1, 0]
    batch = by_key["mixed", 1, 1]
    kernels[live], kernels[batch] = kernels[batch], kernels[live]
    with pytest.raises(ValueError, match="instructions"):
        verify_code(record)


def test_last_partial_group_uses_live_kernel():
    (record,) = rows("split_trace")
    (code,) = rows("split_code")
    kernels = code["kernels"]["split"]
    trials = record["trials"]
    verify_trace(trials, kernels)
    t = next(t for t in trials if t["mode"] == "mixed")
    # Replace only the final chunk's election kernel. The geometry,
    # outer calls, number of rows and complete groups still match.
    launches = t["launches"]
    assert launches[6][1] == 1 and launches[4][1] == 2
    launches[6][2] = launches[4][2]
    with pytest.raises(ValueError, match="dispatch"):
        verify_trace(trials, kernels)


def test_reject_changed_comparison():
    refs = references(rows("chunk_inputs"))
    data = rows("split")
    with pytest.raises(ValueError):
        replay(data[:-1], refs, {}, split=True)
    trial = next(t for t in data[0]["trials"] if t["build"] == "split")
    for entry, key, value, why in (
        (trial, "build", "defer", "order"),
        (trial["calls"][3], "geometry", "0" * 64, "geometry"),
        (trial["calls"][-1], "status", [2], "recovery"),
        (data[1]["programs"], "split", "0" * 64, "program"),
    ):
        old, entry[key] = entry[key], value
        with pytest.raises(ValueError, match=why):
            replay(data, refs, {}, split=True)
        entry[key] = old


def test_split_tables(capsys):
    report()
    assert len(capsys.readouterr().out.splitlines()) == 40
