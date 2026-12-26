"""Bound inference under staggered startup and verify the saved hybrid runs."""

import json
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations, product
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.device.adaptive import capacity
from benchmarks.device.adaptive_report import CASES
from benchmarks.device.chunk_report import CNA, QN, references
from benchmarks.device.overlap import OverlapSession, estimate
from benchmarks.device.overlap_report import (
    changes,
    diagnostics,
    replay,
    report,
    savings_ms,
)
from benchmarks.device.resident_report import rows
from benchmarks.device.sustain_report import check_sample


@pytest.mark.parametrize("idle, expected", [(0, 3), (8, 3), (9, 2), (10, 2)])
def test_common_interval_requires_margin(idle, expected):
    # All three windows cover ticks 10..20. At most ten ticks of CPU
    # service fit there per worker, regardless of submission order.
    sample = [(0, 20, 20), (5, 25, 20 - idle), (10, 30, 20)]
    for windows in permutations(sample):
        cpu, span, level = estimate(windows)
        assert (cpu, span) == (60 - idle, 30)
        assert capacity(3, cpu, span) == 2
        assert level == expected


def test_serial_or_two_active_workers_never_promoted_to_three():
    # Each bit denotes one CPU tick. Include all preemptions between
    # a worker's first and last tick. No idle time outside that window.
    def window(mask):
        return (mask & -mask).bit_length() - 1, mask.bit_length(), mask.bit_count()

    for a, b, c in product(range(1, 16), repeat=3):
        if a & b & c:
            continue
        limit = 2 if (a & b or b & c or c & a) else 1
        assert estimate([window(a), window(b), window(c)])[2] <= limit


def test_smaller_executor_validates_after_timeout_and_can_be_reused():
    xyz = np.ones((6, 4, 3))
    gpu = SimpleNamespace(_n=4, _batch=4, _dtype=xyz.dtype)
    with ThreadPoolExecutor(max_workers=1) as pool:
        session = SimpleNamespace(_pool=pool, _device=gpu)
        for i in (0, 2, 5):
            xyz[i, 0, 0] = np.nan
            with pytest.raises(ValueError, match="validated input"):
                OverlapSession._measure(session, xyz, 3, 2)
            xyz[i, 0, 0] = 1
        cpu, span, level, info = OverlapSession._measure(session, xyz, 3, 2)
        assert info["scan_timeout"] is True
        assert level == 1
        assert estimate(info["scan_windows"]) == (cpu, span, level)


def test_short_calls_keep_last_selection_without_validation_jobs():
    model = SimpleNamespace(workers=2, choose=lambda size: 0)
    session = SimpleNamespace(
        _device=SimpleNamespace(_n=4, _batch=4), _ceiling=3, _balance=model
    )
    count, checked, stats = OverlapSession._plan(session, np.empty((19, 4, 3)))
    assert count == checked == stats["scan_ns"] == 0
    assert stats["capacity"] == 2 and "scan_windows" not in stats


def test_estimate_replay_and_counts():
    call = dict(
        budget=3,
        checked=6,
        capacity=3,
        scan_span_ns=30,
        scan_cpu_ns=60,
        scan_ns=40,
        scan_windows=[[0, 20, 20], [5, 25, 20], [10, 30, 20]],
        scan_timeout=False,
    )
    assert check_sample(call, 4, 4, 20, 50, overlap=True) == 3
    limited = dict(call, budget=2, scan_timeout=True)
    trials = [dict(calls=[call, limited, call, call])]
    assert list(diagnostics(trials)) == ["1/1", "1/1", "1/1", "3/3", "—", "0/1"]
    assert changes(trials) == (4, 1, 1)
    for key, bad in (
        ("scan_windows", [[0, 20, 21], [5, 25, 19], [10, 30, 20]]),
        ("scan_windows", [[0, 20, 20], [5, 25, 20]]),
        ("scan_windows", [[0, 0, 0], [0, 30, 30], [0, 30, 30]]),
        ("scan_span_ns", 31),
        ("scan_cpu_ns", 59),
        ("scan_timeout", 1),
        ("capacity", 2),
    ):
        with pytest.raises(ValueError, match="overlap"):
            check_sample({**call, key: bad}, 4, 4, 20, 50, overlap=True)


def test_savings_do_not_add_concurrent_cpu_time():
    old = dict(ns=20, calls=[dict(ns=12, scan_ns=1, device_ns=8, host_span_ns=10)])
    new = dict(ns=17, calls=[dict(ns=10, scan_ns=2, device_ns=6, host_span_ns=5)])
    batch = dict(adaptive=[old, new], overlap=[new, new])
    assert list(savings_ms(batch)) == pytest.approx(
        [-0.5e-6, 1e-6, 0.5e-6, 0.5e-6, 1.5e-6]
    )


def test_tables_match_new_and_archived_runs(tmp_path, capsys):
    report()
    expected = capsys.readouterr().out
    assert len(expected.splitlines()) == 11 * len(CASES)
    data = iter(rows("overlap"))
    for name, *_ in CASES:
        for suffix in ("", "-r"):
            (tmp_path / f"{name}{suffix}.jsonl").write_text(json.dumps(next(data)))
    (tmp_path / "controls.jsonl").write_text(
        "\n".join(map(json.dumps, rows("overlap_controls")))
    )
    refs = references(rows("chunk_inputs"))
    for name, n in (("cna", CNA), ("qn", QN)):
        (tmp_path / f"ref-{name}.jsonl").write_text(json.dumps(refs[n, True]))
    report(tmp_path)
    assert capsys.readouterr().out == expected
    (tmp_path / "ref-qn.jsonl").write_text(json.dumps(refs[QN, False]))
    with pytest.raises(ValueError, match="weighted reference"):
        report(tmp_path)


def test_replay_rejects_corrupt_measurements_and_geometry():
    data, checks = rows("overlap"), rows("overlap_controls")
    with pytest.raises(ValueError, match="rotation"):
        replay(data[:-1], checks)
    row = data[0]
    trial = next(t for t in row["trials"] if t["route"] == "overlap")
    c = trial["calls"][0]
    for record, key, bad, match in (
        (checks[0], "route", "adaptive", "control"),
        (row, "pattern", "share", "schedule"),
        (c, "capacity", 4, "overlap"),
        (c, "scan_windows", [], "overlap"),
        (c, "scan_timeout", None, "overlap"),
        (c, "geometry", "", "geometry"),
    ):
        old, record[key] = record[key], bad
        with pytest.raises(ValueError, match=match):
            replay(data, checks)
        record[key] = old
