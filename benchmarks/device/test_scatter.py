"""Exercise spatial scheduling and the recorded caller-order checks without CUDA."""

import numpy as np
import pytest

from benchmarks.device.chunk_report import references
from benchmarks.device.fetch_report import matched
from benchmarks.device.finish_report import replay
from benchmarks.device.resident_report import rows
from benchmarks.device.scatter import POLICIES, order, plan
from benchmarks.device.scatter_file import LIVE
from benchmarks.device.scatter_report import audit, controls, report


@pytest.mark.parametrize("n", (4, 5, 6, 259, 260, 261, 4097, 7232, 36193, 40000))
def test_each_id_once(n):
    seed = np.random.default_rng(n).normal(size=(n, 3)).astype("f4")
    frozen = seed.copy()
    for policy in POLICIES:
        ids = order(seed, policy)
        np.testing.assert_array_equal(ids[:4], np.arange(4))
        np.testing.assert_array_equal(np.sort(ids), np.arange(n))
    np.testing.assert_array_equal(
        plan(seed), order(seed, "rotate").astype("u2"), strict=True
    )
    np.testing.assert_array_equal(seed, frozen)


@pytest.mark.parametrize("dtype", ("f4", "f8"))
def test_interleave_and_stable_ties(dtype):
    seed = np.random.default_rng(42).integers(0, 1024, size=(1051, 3)).astype(dtype)
    seed[:4] = -1e6
    seed[4:6] = 0
    seed[6] = 1023
    seed[10:30] = seed[30]

    def key(i):
        return sum(
            ((int(seed[i, j]) >> b) & 1) << (3 * b + j)
            for b in range(10)
            for j in range(3)
        )

    ranked = sorted(range(4, len(seed)), key=key)
    expect = list(range(4))
    for i in range(2048):
        index = int(f"{i ^ (i // 256):011b}"[::-1], 2)
        if index < len(ranked):
            expect.append(ranked[index])
    np.testing.assert_array_equal(plan(seed), expect)
    np.testing.assert_array_equal(
        plan(np.zeros_like(seed)),
        np.array([0, 1, 2, 3] + [4 + ranked.index(i) for i in expect[4:]]),
    )


def test_invalid_seed():
    x = np.ones((6, 3))
    for bad in (
        None,
        x[:3],
        x[::-1],
        x[None],
        x.astype("i4"),
        x[:, :2],
        x * np.nan,
        x * 2.0**101,
        np.zeros((40001, 3)),
    ):
        with pytest.raises(ValueError):
            plan(bad)


def test_session_map_and_geometry_are_accounted_for():
    refs = references(rows("chunk_inputs"))
    data = rows("scatter")
    t = next(t for t in data[0]["trials"] if t["build"] == "batch")
    for entry, key, value, why in (
        (t, "device", t["device"] - 2 * data[0]["n"], "allocation"),
        (t, "order_ns", t["open_ns"] + 1, "permutation"),
        (t["calls"][4], "geometry", "0" * 64, "geometry"),
        (t["calls"][2], "status", [2], "recovery"),
    ):
        old, entry[key] = entry[key], value
        with pytest.raises(ValueError, match=why):
            replay(data, refs, {}, scatter=True)
        entry[key] = old


def test_reject_missing_work_and_changed_retries():
    refs = references(rows("chunk_inputs"))
    data = rows("scatter_calls")
    calls = matched(data, refs, {}, builds=LIVE, reordered=LIVE[1:])
    records = rows("scatter_audit")
    records[0]["reordered"]["schedule"]["accepted"] -= 1
    with pytest.raises(ValueError, match="proposal"):
        audit(records, refs, {}, calls)
    trial = next(t for t in data[-1]["trials"] if t["variant"] == "rotate")
    trial["counters"][-1][2] += 1
    with pytest.raises(ValueError):
        matched(data, refs, {}, builds=LIVE, reordered=LIVE[1:])


def test_reject_missing_recovery():
    data = rows("scatter_controls")
    for result in data[0]["results"].values():
        result["control"]["tie"] = 0
    with pytest.raises(ValueError, match="tie"):
        controls(data, {})


def test_scatter_report(capsys):
    report()
    assert len(capsys.readouterr().out.splitlines()) == 37
