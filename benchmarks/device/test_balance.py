"""Scheduling, recovery and recorded controls that run without CUDA."""

from threading import Event

import numpy as np
import pytest

from benchmarks.device import hybrid
from benchmarks.device.balance import Balance, BalancedSession
from benchmarks.device.balance_report import report, verify
from benchmarks.device.resident_report import rows


def test_cold_call_and_partial_group():
    policy = Balance(9, 3)
    assert policy.choose(26) == 0 and policy.choose(27) == 3
    policy.observe(dict(host=3, device=33, host_span_ns=200, device_ns=345, status=[]))
    # The 2-frame tail costs more than two extra frames in full groups.
    # A third CPU job would not improve the predicted finish time.
    assert policy.choose(20) == 2
    assert policy.choose(36) == 0
    assert policy.choose(9) == 0
    policy.observe(dict(host=2, device=18, host_span_ns=120, device_ns=180, status=[]))
    assert policy.choose(36) == 6
    assert policy.choose(11) == 0


def test_slow_host_recovery_and_reprobe():
    policy = Balance(3, 3)
    policy.observe(dict(host=3, device=9, host_span_ns=420, device_ns=90, status=[]))
    assert policy.choose(12) == 0
    for _ in range(8):
        policy.observe(dict(host=0, device=12, device_ns=120, status=[1]))
        assert policy.choose(12) == 0
    for _ in range(8):
        assert policy.choose(12) == 0
        policy.observe(dict(host=0, device=12, device_ns=120, status=[]))
    assert policy.choose(12) == 3
    assert policy.choose(5) == 0
    policy.observe(dict(host=3, device=9, host_span_ns=40, device_ns=450, status=[]))
    assert policy.choose(12) == 3
    assert policy.choose(5) == 0


@pytest.mark.parametrize("width", [1, 2, 7, 32, 256])
@pytest.mark.parametrize("workers", [1, 2, 3])
def test_bounded_suffix(width, workers):
    policy = Balance(width, workers)
    for size in [1, width, width + 1, 3 * width, 10 * width + 2]:
        count = policy.choose(size)
        assert 0 <= count <= min(size - 1, width)
        policy.observe(
            dict(
                host=count,
                device=size - count,
                host_span_ns=1,
                device_ns=100 * size,
                status=[],
            )
        )
    assert policy.choose(10 * width + 2) == width


def test_interrupted_prefix_drains_workers(monkeypatch):
    started, release, done = Event(), Event(), Event()
    monkeypatch.setattr(hybrid.os, "sched_getaffinity", lambda _: {0, 1}, raising=False)

    def worker(x, w):
        started.set()
        assert release.wait(timeout=3)
        done.set()

    class Interrupted:
        device_bytes = pinned_bytes = 0

        def __init__(self, *args, **kwargs):
            self._n, self._batch, self._dtype, self._weights = (
                4,
                2,
                np.dtype("f8"),
                None,
            )

        def sequence(self, xyz):
            assert started.wait(timeout=3)
            release.set()
            raise KeyboardInterrupt

        def close(self):
            pass

    monkeypatch.setattr(hybrid, "Session", Interrupted)
    monkeypatch.setattr(hybrid, "host_frame", worker)
    with BalancedSession(None, 4, frames=2, workers=1) as session:
        x = np.ones((6, 4, 3))
        for bad in (x[0], x[:0], x.astype("f4"), x[:, :, ::-1]):
            with pytest.raises(ValueError):
                session.sequence(bad)
        assert not started.is_set()
        with pytest.raises(KeyboardInterrupt):
            session.sequence(x)
        assert done.is_set()
        assert session.last_stats is None
        assert session._balance.wave_ns is None
    with pytest.raises(RuntimeError, match="closed"):
        session.sequence(x)


def test_balance_evidence(capsys):
    report()
    assert len(capsys.readouterr().out.splitlines()) == 12
    data = rows("balance")
    controls = rows("balance_controls")
    t = next(t for t in data[0]["trials"] if t["route"] == "balanced")
    t["calls"][0]["overlap_worker_ns"] = 0
    with pytest.raises(ValueError, match="overlap"):
        verify(data, controls)
    data = rows("balance")
    data[0]["trials"][0]["calls"][-1]["geometry"] = "0" * 64
    with pytest.raises(ValueError, match="geometry"):
        verify(data, controls)
    with pytest.raises(ValueError):
        verify(rows("balance"), controls[:-1])
    data = rows("balance_long")
    trial = next(t for t in data[0]["trials"] if t["route"] == "balanced")
    # Simulate a much faster first CPU wave without changing recorded
    # frame counts. A replay must catch the now-stale second decision.
    first = trial["calls"][0]
    first["host_span_ns"] = first["overlap_worker_ns"] = 1
    with pytest.raises(ValueError, match="split"):
        verify(data, controls, extended=True)
    controls[0]["trials"][0]["status"][0] = 0
    with pytest.raises(ValueError, match="precision"):
        verify(rows("balance"), controls)
