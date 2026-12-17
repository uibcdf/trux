"""Device-independent controls for ordered assembly and the recorded split matrix."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest
import trux as trx

from benchmarks.device import hybrid
from benchmarks.device.hybrid_report import report, verify
from benchmarks.device.resident import cpu
from benchmarks.device.resident_report import rows


class LocalPrefix:
    """Run independent controls for the prefix without a driver."""

    def __init__(self, w):
        self.weights = w

    def sequence(self, p):
        self.last_stats = np.zeros((len(p), 3), dtype="u4")
        return [cpu(x, self.weights) for x in p]


@pytest.mark.parametrize("dtype", ["f4", "f8"])
@pytest.mark.parametrize("weighted", [False, True])
def test_order_and_strict_recovery(dtype, weighted):
    rng = np.random.default_rng(55310)
    x = rng.normal(size=(7, 58, 3)).astype(dtype)
    w = rng.uniform(-2, 3, size=58).astype(dtype).astype("f8") if weighted else None
    gpu = LocalPrefix(w)
    expected = gpu.sequence(x)
    with ThreadPoolExecutor(1) as pool:
        for count in (1, 2, len(x) - 1):
            out, info = hybrid.dispatch(gpu, pool, x, w, count)
            assert info["host"] == count and info["device"] == len(x) - count
            for pair, ref in zip(out, expected, strict=True):
                for array, want in zip(pair, ref, strict=True):
                    np.testing.assert_array_equal(array, want, strict=True)
        for count in (-1, 0, len(x)):
            with pytest.raises(ValueError):
                hybrid.dispatch(gpu, pool, x, w, count)


def test_device_failure_drains_submitted_readers(monkeypatch):
    started, release, done = Event(), Event(), Event()

    def worker(x, w):
        started.set()
        assert release.wait(timeout=3)
        done.set()

    class Broken:
        def sequence(self, xyz):
            try:
                assert started.wait(timeout=3)
            finally:
                release.set()
            raise RuntimeError("failed prefix")

    monkeypatch.setattr(hybrid, "host_frame", worker)
    with ThreadPoolExecutor(1) as pool:
        with pytest.raises(RuntimeError, match="failed prefix"):
            hybrid.dispatch(Broken(), pool, np.zeros((2, 4, 3)), None, 1)
        assert done.is_set()


def test_error_preserves_strict_diagnostics():
    x = np.random.default_rng(421).random((3, 17, 3))
    x[2, 4] = x[2, 0]
    with ThreadPoolExecutor(1) as pool:
        with pytest.raises(trx.GeometryError) as error:
            hybrid.dispatch(LocalPrefix(None), pool, x, None, 1)
    assert (
        error.value.code == "duplicate_position"
        and "CPU frame 2" in error.value.__notes__[0]
    )


def test_evidence(capsys):
    report()
    assert len(capsys.readouterr().out.splitlines()) == 8
    baseline = rows("hybrid")
    controls = rows("hybrid_controls")
    trial = baseline[0]["trials"][1]
    trial["stats"]["overlap_worker_ns"] = 0
    with pytest.raises(ValueError, match="overlap"):
        verify(baseline, controls)
    controls[-1]["trials"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        verify(rows("hybrid"), controls)
