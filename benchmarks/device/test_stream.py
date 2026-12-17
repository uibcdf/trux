"""Host contract and archived CUDA trajectory checks that run without a device."""

from itertools import product

import numpy as np
import pytest

from benchmarks.device.resident import MODES
from benchmarks.device.resident_report import rows
from benchmarks.device.stream import positions, weights_copy
from benchmarks.device.wave_report import check_sessions, check_waves, report, widths
from benchmarks.device.waves import ROUTES, WAVES


@pytest.mark.parametrize("dtype", [np.dtype("f4"), np.dtype("f8")])
def test_fixed_order_buffers(dtype):
    a = np.arange(60, dtype=dtype).reshape(4, 5, 3)
    for x in (a[0], a[:1], a[:2], a):
        view = positions(x, 5, 4, dtype)
        assert view.ndim == 3 and view.shape[-2:] == (5, 3)
        assert np.shares_memory(x, view)
    for x in (a[:0], a[:, :4], a[0, 0], a[::2], a.astype("i4"), a.tolist(), a[:, ::-1]):
        with pytest.raises(ValueError):
            positions(x, 5, 4, dtype)
    with pytest.raises(ValueError):
        positions(a, 5, 3, dtype)
    w = a[0, :, 0]
    saved = weights_copy(w, 5, dtype)
    assert not saved.flags.writeable and not np.shares_memory(saved, w)
    w[:] = 0
    np.testing.assert_array_equal(saved, np.arange(5) * 3)
    assert weights_copy(None, 5, dtype) is None
    for v in (a[:, :, 0], w[:4], w.astype("i4"), w.tolist()):
        with pytest.raises(ValueError):
            weights_copy(v, 5, dtype)
    for bad in (np.nan, np.inf, 2.0**101, -(2.0**-101)):
        w[0] = bad
        with pytest.raises(ValueError):
            weights_copy(w, 5, dtype)
        with pytest.raises(ValueError):
            positions(a, 5, 4, dtype)


def test_recorded_trajectories(capsys):
    report()
    assert len(capsys.readouterr().out.splitlines()) == 24
    programs, native = check_waves(rows("waves"))
    for smoke in (False, True):
        controls = rows("wave_smoke" if smoke else "wave_controls")
        matrix = set(product(MODES, (True,) if smoke else (False, True)))
        for r in controls:
            matrix.remove((r["mode"], r["weighted"]))
            assert r["programs"] == programs and r["native"] == native
            assert set(r["sessions"]) == ({"one", "b32"} if smoke else set(ROUTES))
            for trials in r["sessions"].values():
                assert len(trials) == (1 if smoke else 3)
                for trial in trials:
                    status = trial["status"]
                    assert len(status) == 5 and status[0] == status[-1]
                    assert trial["duplicate"] == (
                        2 if not smoke and r["mode"] == "single" else 16
                    )
                    if smoke or r["mode"] != "single":
                        assert status[0] == 0
                    if r["mode"] != "single":
                        assert not any(status)
                    if smoke and r["mode"] == "single":
                        assert 2 in status
            if not smoke:
                assert r["small"]["counts"]["exact_tests"] > 0
                assert len(r["cases"]) == (4 if r["weighted"] else 2)
                for frames in r["cases"].values():
                    assert len(frames) == 3
                    for frame in frames:
                        assert set(frame["status"]) == set(WAVES)
                        for flags in frame["status"].values():
                            assert len(flags) == 2 and all(not v & 8 for v in flags)
        assert not matrix


def test_claims_and_certificates():
    for field in ("accepted", "overlap", "adjacent", "peak", "excluded"):
        series = rows("waves")
        counts = series[0]["results"]["mixed"]["b64"]["schedule"]
        counts[field] = counts["pairs"] + 1
        with pytest.raises(ValueError):
            check_waves(series)
    series = rows("waves")
    series[-1]["disputes"].clear()
    with pytest.raises(ValueError):
        check_waves(series)


@pytest.mark.parametrize("field", ["geometry", "status", "ns", "device_bytes"])
def test_session_evidence_rejects_corruption(field):
    series = rows("trajectory")
    hosts = rows("trajectory_cpu")
    programs, native = check_waves(rows("waves"))
    r = series[-1]["chunk"]["reuse"]
    r[field] = dict(geometry="", status=[], ns=[1], device_bytes=0)[field]
    with pytest.raises(ValueError):
        check_sessions(series, hosts, programs, native)
    sweeps = rows("widths")
    sweeps[0]["results"]["4"]["ns"].pop()
    with pytest.raises(ValueError):
        widths(series, sweeps)


def test_motion_certificate_required():
    series = rows("trajectory")
    series[-1]["disputes"][0]["rejected"][0][-1] = 0
    programs, native = check_waves(rows("waves"))
    with pytest.raises(ValueError, match="motion certificate"):
        check_sessions(series, rows("trajectory_cpu"), programs, native)
