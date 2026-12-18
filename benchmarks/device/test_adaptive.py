"""Validate inferred worker counts, safe input lifetimes and measurements."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.device import adaptive, balance, hybrid
from benchmarks.device.adaptive import AdaptiveSession, capacity, scan_shape
from benchmarks.device.adaptive_report import CASES, diagnostic, metrics, replay, report
from benchmarks.device.group_bench import variable_groups, worker_limits
from benchmarks.device.resident_report import rows
from benchmarks.device.sustain_bench import SharedPool


def test_capacity_boundaries():
    for cpu in range(401):
        expected = 1 if cpu <= 110 else 2 if cpu <= 210 else 3
        assert capacity(3, cpu, 100) == expected
        assert capacity(2, cpu, 100) == min(expected, 2)
    for args in [(0, 10, 2), (1, -1, 2), (2, 1, 0)]:
        with pytest.raises(ValueError, match="CPU sample"):
            capacity(*args)


@pytest.mark.parametrize("width", [1, 2, 4, 9, 32])
@pytest.mark.parametrize("workers", [1, 2, 3, 8])
def test_validation_bounds(width, workers):
    assert scan_shape(1, width, workers, 5 * width - 1) == (0, 0)
    for n in (4, 7232, 36193, 100000):
        jobs, size = scan_shape(n, width, workers, 5 * width)
        if min(width, workers) == 1:
            assert (jobs, size) == (0, 0)
        else:
            assert jobs == min(width, workers)
            assert 1 <= size <= width
            assert jobs * size <= 2 * width
            assert size * n < 32768 + n


def test_scan_drains_on_partial_submission(monkeypatch):
    entered = Event()
    finish = Event()
    done = Event()

    def reader(*args):
        entered.set()
        assert finish.wait(timeout=3)
        done.set()
        return 0, 1, 1

    class FailingPool:
        def submit(self, fn, *args):
            if not entered.is_set():
                first = pool.submit(fn, *args)
                assert entered.wait(timeout=3)
                return first
            finish.set()
            raise RuntimeError("submission failed")

    monkeypatch.setattr(adaptive, "check_slice", reader)
    gpu = SimpleNamespace(_n=4, _batch=4, _dtype=np.dtype("f8"))
    with ThreadPoolExecutor(1) as pool:
        with pytest.raises(RuntimeError, match="submission"):
            adaptive.scan(FailingPool(), gpu, np.ones((25, 4, 3)), 3, 2)
        assert done.is_set()


def test_worker_masks_restored_on_failure(monkeypatch):
    mask = {1, 2, 3, 4}
    original = mask.copy()

    def set_mask(pid, values):
        mask.clear()
        mask.update(values)

    def fail():
        assert mask == {2, 3}
        raise ValueError("worker error")

    monkeypatch.setattr(os, "sched_getaffinity", lambda _: mask.copy(), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", set_mask, raising=False)
    with ThreadPoolExecutor(1) as pool:
        with pytest.raises(ValueError, match="worker error"):
            SharedPool(pool, {2, 3}).submit(fail).result()
    assert mask == original


@pytest.fixture
def device(monkeypatch):
    class FakeDevice:
        pinned_bytes = device_bytes = 0

        def __init__(self, *args, **kwargs):
            self._weights = None
            self._n = self._batch = 4
            self._dtype = np.dtype("f8")

        def sequence(self, xyz):
            self.last_stats = np.zeros((len(xyz), 1))
            return list(xyz)

        def update(self, xyz):
            self.last_stats = np.zeros((1, 1))
            return xyz

        def close(self):
            pass

    monkeypatch.setattr(hybrid, "Session", FakeDevice)
    monkeypatch.setattr(
        hybrid.os, "sched_getaffinity", lambda _: set(range(4)), raising=False
    )


def test_choices_use_service_only_and_retain_per_capacity_history(device, monkeypatch):
    observed = iter([220, 85, 155, 250])

    def clock(*args):
        return next(observed), 100

    monkeypatch.setattr(adaptive, "scan", clock)
    assignments = []

    def dispatch(gpu, pool, xyz, w, count):
        assignments.append(count)
        device = len(xyz) - count
        return list(xyz), dict(
            host=count,
            device=device,
            device_ns=10000,
            host_span_ns=1,
            status=[0] * device,
        )

    monkeypatch.setattr(balance, "dispatch", dispatch)
    x = np.ones((25, 4, 3))
    with AdaptiveSession(None, 4, frames=4, workers=3) as session:
        assert session.update(x[0]) is not None
        for expected in (3, 1, 2, 3):
            session.sequence(x)
            assert session.last_stats["capacity"] == expected
        assert assignments == [3, 1, 2, 6]
        assert session._balance is session._models[3]
        session.sequence(x[:4])
        assert not session.last_stats["scan_ns"]


@pytest.mark.parametrize("workers", (1, 2, 3))
def test_probe_and_remainder_validate_entire_cpu_suffix_before_dispatch(
    device, monkeypatch, workers
):
    def forbidden(*args):
        pytest.fail("launched on invalid positions")

    monkeypatch.setattr(balance, "dispatch", forbidden)
    x = np.ones((25, 4, 3))
    with AdaptiveSession(None, 4, frames=4, workers=workers) as session:
        for model in session._models.values():
            model.observe(
                dict(
                    host=model.workers,
                    device=20,
                    device_ns=2000,
                    host_span_ns=1,
                    status=[0] * 20,
                )
            )
        # The selected suffix always contains at least six frames. A
        # one-worker estimate can also select two earlier, unscanned rows.
        for pos in range(-6, 0):
            x[pos, 0, 0] = np.nan
            with pytest.raises(ValueError, match="validated input"):
                session.sequence(x)
            assert session.last_stats is None
            x[pos, 0, 0] = 1
        if workers == 3:
            # Force capacity one, still running the real six-row scan.
            run = adaptive.scan

            def limited(*args):
                _, span = run(*args)
                return span, span

            monkeypatch.setattr(adaptive, "scan", limited)
            x[-8, 0, 0] = np.nan
            with pytest.raises(ValueError, match="validated input"):
                session.sequence(x)


def test_ignored_measurements(device, monkeypatch):
    x = np.ones((25, 4, 3))
    monkeypatch.setattr(adaptive, "scan", lambda *a: (100, 100))

    def recovery(gpu, pool, xyz, weights, count):
        return list(xyz), dict(host=count, device=24, status=[1] + [0] * 23)

    monkeypatch.setattr(balance, "dispatch", recovery)
    with AdaptiveSession(None, 4, frames=4, workers=3) as session:
        session.sequence(x)
        assert session.last_stats["capacity"] == 1
        for model in session._models.values():
            assert model.wave_ns is None and model.previous is None


@pytest.mark.parametrize("name,n,w,pattern", CASES)
def test_capacity_patterns(name, n, w, pattern):
    limits = worker_limits(pattern)
    path = variable_groups(n, w, pattern)
    assert limits == (
        [3, 3, 3, 1, 1, 1, 3, 3] if pattern == "pool" else [3, 3, 1, 1, 2, 2, 3, 3]
    )
    assert list(map(len, path)) == [6 * w + 1] * 8
    assert np.all(np.abs(np.diff([0, *(i for group in path for i in group)])) == 1)


def test_counts_over_and_underestimates():
    calls = [
        dict(budget=k, capacity=x, scan_ns=1000)
        for k, x in [(3, 3), (1, 1), (3, 1), (2, 3)]
    ]
    assert metrics([dict(ns=400000, calls=calls)]) == (2, 1, 1, 0.001, 1)


def test_read_new_and_archived_runs(tmp_path, capsys):
    report()
    expected = capsys.readouterr().out
    assert len(expected.splitlines()) == 8 * len(CASES) + 4
    data = iter(rows("adaptive"))
    for name, *_ in CASES:
        for suffix in ("", "-r"):
            (tmp_path / f"{name}{suffix}.jsonl").write_text(json.dumps(next(data)))
    (tmp_path / "controls.jsonl").write_text(
        "\n".join(map(json.dumps, rows("adaptive_controls")))
    )
    report(tmp_path)
    assert capsys.readouterr().out == expected


def test_replay_rejects_corrupt_capacity_and_order():
    data, checks = rows("adaptive"), rows("adaptive_controls")
    with pytest.raises(ValueError, match="rotation"):
        replay(data[:-1], checks)
    row = data[0]
    trial = next(t for t in row["trials"] if t["route"] == "adaptive")
    c = trial["calls"][3]
    for record, key, bad, match in (
        (checks[0], "route", "steady", "control"),
        (checks[0]["trials"][0], "capacities", [2, 1], "capacity"),
        (row, "pattern", "share", "schedule"),
        (c, "capacity", 4, "capacity"),
        (c, "budget", 3, "budget"),
        (c, "scan_ns", 0, "capacity"),
        (c, "scan_cpu_ns", -1, "capacity"),
        (c, "checked", 0, "capacity"),
        (c, "geometry", "", "geometry"),
        (c, "host", 99, "scheduling"),
    ):
        old, record[key] = record[key], bad
        with pytest.raises(ValueError, match=match):
            replay(data, checks)
        record[key] = old


def test_rounding_diagnostic_holds_out_forward_trials():
    calls = [
        dict(budget=b, capacity=estimate, scan_span_ns=100, scan_cpu_ns=cost)
        for b, estimate, cost in [(3, 2, 205), (1, 1, 100), (2, 2, 155), (3, 3, 245)]
    ]
    cases = {"one": {"adaptive": [{}] * 4 + [dict(calls=calls)]}}
    assert list(diagnostic(cases)) == [
        ("One", 1, 1, 1, 0),
        ("Two", 1, 1, 1, 0),
        ("Three, first", 1, 0, 1, 0),
        ("Three, later", 1, 1, 1, 0),
    ]
