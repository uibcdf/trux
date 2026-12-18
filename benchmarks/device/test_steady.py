"""Verify fixed-size admission, per-budget learning and changing thread counts."""

import json
from itertools import product
from threading import Event

import numpy as np
import pytest

from benchmarks.device import hybrid
from benchmarks.device.group_bench import variable_groups, worker_limits
from benchmarks.device.resident_report import rows
from benchmarks.device.steady import SteadyBalance, SteadySession
from benchmarks.device.steady_report import (
    CASES,
    RUNS,
    intervals,
    metrics,
    replay,
    report,
    transition,
)
from benchmarks.device.sustain import RateBalance


def sample(size, host=0, cost=40, status=0):
    device = size - host
    return dict(
        host=host,
        device=device,
        host_span_ns=cost if host else 0,
        device_ns=100 * device,
        status=[status] + [0] * (device - 1),
    )


@pytest.mark.parametrize("width,workers", list(product((1, 2, 4, 9, 16), (1, 2, 3))))
def test_first_call_unchanged_then_measure_repeated_chunks(width, workers):
    for size in range(1, 13 * width + 1):
        model = SteadyBalance(width, workers)
        expected = RateBalance(width, workers).choose(size)
        assert model.choose(size) == expected
        if size >= 6 * width:
            continue
        model.observe(sample(size))
        assert model.choose(size) == (min(workers, width) if size >= 5 * width else 0)
        if size < 6 * width - 1:
            assert model.choose(size + 1) == 0


def test_retry_only_after_eight_idle_calls_of_the_same_size():
    model = SteadyBalance(9, 3)
    model.observe(sample(53, status=1))
    assert model.choose(53) == 0
    model.observe(sample(53))
    assert model.choose(53) == 3
    model.observe(sample(53, 3, 100000))
    for _ in range(7):
        assert model.choose(53) == 0
        model.observe(sample(53))
    model.observe(sample(53, status=2))
    assert model.choose(53) == 0
    model.observe(sample(53))
    assert model.choose(53) == 3
    assert model.choose(52) == 0
    model.observe(sample(52))
    assert model.choose(53) == 0
    assert model.idle == 1


@pytest.fixture
def device(monkeypatch):
    class FakeDevice:
        pinned_bytes = device_bytes = 0

        def __init__(self, *args, **kwargs):
            self._weights = None
            self._n = self._batch = 4
            self._dtype = np.dtype("f8")
            self.closed = False

        def close(self):
            self.closed = True

        def update(self, frame):
            self.last_stats = np.array([[0]])
            return frame

    monkeypatch.setattr(hybrid, "Session", FakeDevice)
    monkeypatch.setattr(
        hybrid.os, "sched_getaffinity", lambda _: set(range(4)), raising=False
    )


@pytest.mark.parametrize("initial", (1, 2, 3))
def test_resize_keeps_history_device_and_valid_pool(device, initial):
    with SteadySession(None, 4, frames=4, workers=initial) as session:
        cuda = session._device
        histories = {}
        for count in (*range(1, initial + 1), *range(initial, 0, -1)):
            old = session._pool
            previous = session._balance.workers
            session.set_workers(np.int64(count))
            if previous != count:
                with pytest.raises(RuntimeError):
                    old.submit(lambda: None)
            model = session._balance
            assert model.workers == count and session._device is cuda
            if count in histories:
                assert model is histories[count]
                assert model.wave_ns == 100 * count
            else:
                assert model.wave_ns is None
                histories[count] = model
                model.observe(sample(25, count, 100 * count))
            pool = session._pool
            session.set_workers(count)
            assert session._pool is pool
            for bad in (0, -1, initial + 1):
                with pytest.raises(ValueError, match="budget"):
                    session.set_workers(bad)
            with pytest.raises(TypeError):
                session.set_workers(1.5)
            assert session._balance is model and session._pool is pool
            frame = np.zeros((4, 3))
            assert session.update(frame) is frame
            assert model.wave_ns == 100 * count
            # Fill every slot. An extra job must remain queued until release.
            release = Event()
            ready = [Event() for _ in range(count)]

            def occupy(started):
                started.set()
                return release.wait(timeout=5)

            try:
                jobs = [pool.submit(occupy, e) for e in ready]
                assert all(e.wait(timeout=2) for e in ready)
                extra = Event()
                pending = pool.submit(extra.set)
                assert not extra.wait(timeout=0.02)
            finally:
                release.set()
            assert all(job.result(timeout=2) for job in jobs)
            pending.result(timeout=2)
    assert cuda.closed
    with pytest.raises(RuntimeError, match="closed"):
        session.set_workers(1)


@pytest.mark.parametrize("n,width,pattern", CASES)
def test_continuous_order_and_limits(n, width, pattern):
    sequence = variable_groups(n, width, pattern)
    size = 6 * width + (1 if pattern == "budget" else -1)
    assert list(map(len, sequence)) == [size] * 12
    assert np.all(np.abs(np.diff([0, *(i for group in sequence for i in group)])) == 1)
    limits = worker_limits(pattern)
    assert limits == [3] * 4 + ([1] if pattern == "budget" else [3]) * 4 + [3] * 4
    with pytest.raises(ValueError, match="schedule"):
        worker_limits("unknown")


def test_session_and_phase_accounting():
    calls = [dict(host=1, device=9, ns=i) for i in range(1, 13)]
    t = dict(calls=calls, ns=100)
    assert intervals(t) == [100, 10, 26, 42]
    assert metrics([t]) == (1.2e9, 12 / 1e6, [4, 4, 4], 0)
    for call in calls[8:]:
        call.update(host=0, device=10)
    assert metrics([t]) == (1.2e9, 12 / 1e6, [4, 4, 0], 1)
    with pytest.raises(ValueError, match="twelve"):
        intervals(dict(calls=calls[:-1], ns=100))


def test_transition_distinguishes_resize_and_total_service():
    trials = [
        dict(calls=[dict(ns=1, host=99), dict(ns=n, host=h, change_ns=t)])
        for n, h, t in [(10_000_000, 3, 100), (12_000_000, 0, 300)]
    ]
    assert transition(trials, 1) == "0/3 | 0.2 | 11.00"


def test_tables(capsys, tmp_path):
    report()
    archive = capsys.readouterr().out
    assert len(archive.splitlines()) == 7 * len(CASES) + 4
    data = iter(rows("steady"))
    for name in RUNS:
        for suffix in ("", "-r"):
            path = tmp_path / f"{name}{suffix}.jsonl"
            path.write_text(json.dumps(next(data)))
    checks = [json.dumps(obj) for obj in rows("steady_controls")]
    (tmp_path / "controls.jsonl").write_text("\n".join(checks))
    report(tmp_path)
    assert capsys.readouterr().out == archive


def test_reject_changed_schedule_and_timing():
    data, checks = rows("steady"), rows("steady_controls")
    with pytest.raises(ValueError, match="rotation"):
        replay(data[:-1], checks)
    r = next(row for row in data if row["pattern"] == "budget")
    t = next(t for t in r["trials"] if t["route"] == "steady")
    call = t["calls"][4]
    for record, key, value, match in (
        (checks[0], "route", "rate", "control"),
        (r, "pattern", "repeat", "pattern"),
        (call, "budget", 3, "budget"),
        (call, "change_ns", call["ns"], "timing"),
        (call, "change_ns", call["ns"] - 1, "overlap"),
        (call, "host", 3, "scheduling"),
        (call, "workers", 2, "workers"),
        (t["calls"][8], "geometry", "", "geometry"),
    ):
        old, record[key] = record[key], value
        with pytest.raises(ValueError, match=match):
            replay(data, checks)
        record[key] = old
