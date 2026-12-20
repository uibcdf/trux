"""Offline evidence checks and queue contract tests without a CUDA device."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.device import grid_report as report
from benchmarks.device.resident_report import rows
from benchmarks.device.stream import Session


def test_recorded_grid(capsys):
    report.report()
    assert len(capsys.readouterr().out.splitlines()) == 16
    resources = rows("grid_resources")
    assert len([r for r in resources if "summary" in r]) == 3
    assert all("0 errors" in r["summary"] for r in resources if "summary" in r)


@pytest.mark.parametrize(
    "field", ["buffers", "device", "pinned", "status", "geometry", "route", "ns"]
)
def test_reject_partial_trial(field):
    series = rows("grid")
    trial = series[0]["transfers"][2]
    trial[field] = dict(
        buffers=3, device=0, pinned=1, status=[], geometry="", route="absent", ns=0
    )[field]
    with pytest.raises(ValueError):
        report.check(series, rows("grid_cpu"))


def test_require_complete_sequences():
    series, host = rows("grid"), rows("grid_cpu")
    programs, native = report.check(series, host)
    controls = rows("grid_controls")
    controls[-1]["checks"]["b16"].pop()
    with pytest.raises(ValueError, match="incomplete queue"):
        report.check_controls(controls, False, programs, native)
    host[0]["input_digest"] = "changed"
    with pytest.raises(ValueError, match="trajectory"):
        report.check(series, host)


class Queue:
    """Record the actual sequence scheduler's slot order and lifetime."""

    def __init__(self, depth, prime):
        self._lock = threading.RLock()
        self._release = SimpleNamespace()
        self._release.alive = True
        self._depth = depth
        self._enable_buffers = None
        self._prime = prime
        self._batch = 3
        self._n = 4
        self._step = 4
        self._dtype = np.dtype("f8")
        self._handle = None
        self.busy = {}
        self.peak = 0

    def update(self, p):
        assert not self.busy
        self._prime = False
        self.last_stats = np.zeros((len(p), 3))
        return list(p[:, 0, 0])

    def _submit(self, handle, slot, ptr, b, step):
        assert 0 <= slot < self._depth and slot not in self.busy
        self.busy[slot] = (ptr, b)
        self.peak = max(self.peak, len(self.busy))

    def _take(self, slot, p):
        assert self.busy.pop(slot) == (p.ctypes.data, len(p))
        self.last_stats = np.zeros((len(p), 3))
        return list(p[:, 0, 0])

    def close(self):
        self.busy.clear()
        self._release.alive = False


@pytest.mark.parametrize("depth", [0, 1, 2])
@pytest.mark.parametrize("prime", [True, False])
def test_fifo(depth, prime):
    s = Queue(depth, prime)
    x = np.arange(11 * 12, dtype="f8").reshape(11, 4, 3)
    for length in (11, 1, 3, 7):
        assert Session.sequence(s, x[:length]) == list(x[:length, 0, 0])
        assert len(s.last_stats) == length
        assert not s.busy
    assert s.peak == depth


def test_sequence_failure_drains_inflight_transfer():
    s = Queue(2, False)
    x = np.zeros((7, 4, 3))
    for invalid in ([], x[0], x[:0]):
        with pytest.raises(ValueError):
            Session.sequence(s, invalid)
        assert s._release.alive
    x[4, 0, 0] = np.nan
    with pytest.raises(ValueError):
        Session.sequence(s, x)
    assert not s.busy and not s._release.alive
    with pytest.raises(RuntimeError, match="closed"):
        Session.sequence(s, x)


def test_fresh_trajectory_reference(tmp_path):
    import json

    import trux as trx

    from benchmarks.device.grid import baseline, prepared

    path = tmp_path / "new.npz"
    source = tmp_path / "trajectory.jsonl"
    r = dict(input=path.name, weighted=False, n=5, length=3, native="other")
    source.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="changed native"):
        baseline(path, False, source)
    r.update(native=trx.provider_info().native_sha256, input_digest="mismatched")
    source.write_text(json.dumps(r))
    assert baseline(path, False, source) == [r]
    with pytest.raises(ValueError, match="no matching"):
        baseline(path, True, source)
    np.savez(path, points=np.arange(15).reshape(5, 3))
    with pytest.raises(ValueError, match="changed inputs"):
        prepared(path, r)
