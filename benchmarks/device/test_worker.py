"""Check worker rounds, chunk boundaries and the archived hybrid timings."""

from itertools import product

import numpy as np
import pytest

from benchmarks.device import balance
from benchmarks.device.chunk_report import CNA, QN, references
from benchmarks.device.group_bench import POLICIES, variable_groups
from benchmarks.device.resident_report import rows
from benchmarks.device.sustain import WorkerBalance, WorkerSession
from benchmarks.device.worker_report import CASES, controls, report, verify


def sample(host=3, device=20, wave=20, rate=1):
    return dict(
        host=host,
        device=device,
        host_span_ns=wave,
        device_ns=device * rate,
        status=[0] * device,
    )


def test_no_partial_second_round_during_first_sample():
    model = WorkerBalance(4, 3)
    assert model.choose(23) == 0
    assert model.choose(24) == 3
    model.observe(sample())
    assert model.choose(7) == 0
    assert model.choose(25) == 3
    assert model.choose(50) == 6
    # A short call must not train worker rates from a previous failure.
    bad = sample(wave=700)
    bad["status"][2] = 1
    model.observe(bad)
    assert model.choose(50) == 6
    model.observe(sample(wave=100))
    assert model.choose(50) == 0


def test_no_probe_on_updates_or_recovery():
    model = WorkerBalance(4, 3)
    model.observe(sample(wave=900))
    for _ in range(8):
        assert model.choose(24) == 0
        model.observe(sample(host=0, device=24))
    assert model.skipped == 8
    assert model.choose(23) == 0
    assert model.choose(24) == 3
    model.observe({**sample(), "status": [2]})
    assert model.skipped == 8
    model.observe(sample())
    assert model.skipped == 0


@pytest.mark.parametrize("width,workers", list(product((1, 3, 4, 9, 32), (1, 2, 3))))
def test_assignments_match_bounded_exhaustive_search(width, workers):
    model = WorkerBalance(width, workers)
    stride = min(workers, width)
    assert model.choose(6 * width) == stride
    for cpu in (1, 11, 40, 150, 500):
        model.observe(sample(host=stride, device=4 * width, wave=cpu, rate=2))
        for frames in range(1, 16 * width + 1):

            def predicted(k):
                device = frames - k
                missing = (-device) % width
                return max(
                    (device + missing / 2) * model.frame_ns,
                    ((k + workers - 1) // workers) * model.wave_ns,
                )

            options = (
                range(stride, min(frames, 2 * width + 1), stride)
                if frames > width
                else ()
            )
            expected = min(options, key=predicted, default=0)
            if predicted(expected) >= 0.95 * predicted(0):
                expected = 0
            assert model.choose(frames) == expected


def test_validate_second_cpu_group_before_launch(monkeypatch):
    from benchmarks.device import hybrid

    class Device:
        pinned_bytes = device_bytes = 0

        def __init__(self, *args, **kwargs):
            self._weights = None
            self._n = self._batch = 4
            self._dtype = np.dtype("f8")

        def close(self):
            pass

    monkeypatch.setattr(hybrid, "Session", Device)
    monkeypatch.setattr(
        hybrid.os, "sched_getaffinity", lambda _: set(range(4)), raising=False
    )
    monkeypatch.setattr(
        balance, "dispatch", lambda *a: pytest.fail("unexpected dispatch")
    )
    with WorkerSession(None, 4, frames=4, workers=3) as session:
        session._balance.observe(sample())
        p = np.zeros((50, 4, 3))
        for row in (44, 48, 49):
            p[row, 0, 1] = np.nan
            with pytest.raises(ValueError, match="validated input"):
                session.sequence(p)
            assert session.last_stats is None
            p[row, 0, 1] = 0


@pytest.mark.parametrize("n,w", [(QN, 4), (CNA, 9)])
def test_chunk_order(n, w):
    path = variable_groups(n, w)
    assert list(map(len, path)) == [1, 6 * w + 1, 2 * w - 1, 12 * w + 2, 6 * w - 1, 1]
    assert np.all(np.abs(np.diff([0, *[i for group in path for i in group]])) == 1)
    assert max(map(max, path)) == {QN: 12, CNA: 36}[n]


def test_replay(capsys):
    report()
    assert len(capsys.readouterr().out.splitlines()) == len(CASES) * (len(POLICIES) + 2)


def test_reject_inconsistent_evidence():
    data = rows("worker")
    refs = references(rows("chunk_inputs"))
    with pytest.raises(ValueError):
        verify(data[:-1], refs, {})
    r = data[0]
    t = next(q for q in r["trials"] if q["route"] == "workers")
    call = t["calls"][1]
    for obj, key, bad, msg in (
        (r, "reverse", True, "rotation"),
        (r["programs"], "collect", r["programs"]["round"], "identical"),
        (t, "compact", False, "transfer"),
        (t, "width", 9, "transfer"),
        (t, "route", "fixed", "route"),
        (t, "device", 0, "allocation"),
        (t, "sm_mhz", [], "clock"),
        (call, "host", 4, "scheduling"),
        (call, "geometry", "x" * 64, "geometry"),
        (call, "overlap_worker_ns", 0, "overlap"),
        (t["calls"][0], "host", 1, "scheduling"),
    ):
        old, obj[key] = obj[key], bad
        with pytest.raises(ValueError, match=msg):
            verify(data, refs, {})
        obj[key] = old


def test_strict_recovery_flags():
    data = rows("worker_controls")
    data[0]["trials"][0]["wide"][2] = 0
    with pytest.raises(ValueError, match="recovery"):
        controls(data, data[0]["native"], {})
