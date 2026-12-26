"""CPU-only checks for cold calibration, service accounting and retained output."""

from itertools import permutations

import numpy as np
import pytest

from benchmarks.device.resident import cpu
from benchmarks.device.resident_report import rows
from benchmarks.device.sustain import SustainedBalance
from benchmarks.device.sustain_bench import (
    ROUTES,
    check_mesh,
    indices,
    lengths,
    schedule,
)
from benchmarks.device.sustain_report import comparison, elapsed, report, verify


@pytest.mark.parametrize("width", [1, 3, 9, 32])
@pytest.mark.parametrize("workers", [1, 2, 3])
def test_first_use_is_bounded(width, workers):
    model = SustainedBalance(width, workers)
    for length in (1, width, width + 1, 3 * width, 6 * width - 1):
        assert model.choose(length) == 0
        model.observe(dict(host=0, device=length, device_ns=100, status=[0] * length))
    assert model.skipped == 0 and model.wave_ns is None
    assert model.choose(6 * width) == min(width, 2 * workers)
    assert model.choose(100 * width) == min(width, 2 * workers)


def test_only_successful_long_calls_count_for_recalibration():
    model = SustainedBalance(9, 3)
    model.observe(dict(host=6, device=66, device_ns=690, host_span_ns=40, status=[2]))
    assert model.frame_ns is None and model.wave_ns is None
    model.observe(dict(host=6, device=66, device_ns=690, host_span_ns=1800, status=[0]))
    assert model.frame_ns == 10 and model.wave_ns == 900
    for _ in range(8):
        assert model.choose(72) == 0
        model.observe(dict(host=0, device=36, device_ns=360, status=[0]))
        model.observe(dict(host=0, device=72, device_ns=720, status=[0]))
    assert model.skipped == 8
    assert model.choose(36) == 0
    assert model.choose(72) == 6
    model.observe(dict(host=6, device=66, device_ns=690, host_span_ns=120, status=[0]))
    assert model.skipped == 0 and model.wave_ns == 480


def test_use_warm_estimate_even_on_shorter_calls():
    model = SustainedBalance(9, 3)
    assert model.choose(36) == 0
    model.observe(dict(host=6, device=66, device_ns=690, host_span_ns=320, status=[0]))
    assert model.choose(72) == 9
    assert model.choose(36) == 6
    assert model.choose(11) == 0


def test_complete_rotation_and_path():
    rotations = set()
    for reverse in (False, True):
        routes = list(schedule(reverse))
        rotations.update(tuple(routes[i : i + 3]) for i in range(0, len(routes), 3))
    assert rotations == set(permutations(ROUTES))
    for width in (3, 9):
        groups = indices(width)
        assert list(map(len, groups)) == lengths(width)
        flat = [0, *(i for g in groups for i in g)]
        assert len(flat) == 72 * width + 1
        assert max(flat) == 4 * width
        assert min(flat) == flat[-1] == 0
        assert np.all(np.abs(np.diff(flat)) == 1)


def test_negative_indices_cannot_wrap():
    xyz = np.random.default_rng(891).normal(size=(32, 3))
    cells, hidden = cpu(xyz, None)
    check_mesh(xyz, (cells, hidden))
    bad = cells.copy()
    bad[0, 0] -= len(xyz)
    with pytest.raises(ValueError, match="indices"):
        check_mesh(xyz, (bad, hidden))


def test_elapsed_includes_initialization_and_final_close():
    t = dict(
        open_ns=3,
        seed_ns=4,
        calls=[dict(ns=11), dict(ns=13)],
        service_ns=26,
        close_ns=5,
        ns=38,
    )
    assert elapsed(t, 1) == 18
    assert elapsed(t, 2) == 38
    # Pair within a rotation, including a case that lost to the GPU.
    assert (
        comparison([dict(ns=10), dict(ns=105)], [dict(ns=20), dict(ns=100)])
        == "+22.50% (1/2)"
    )


def test_sustained_evidence(capsys):
    report()
    assert len(capsys.readouterr().out.splitlines()) == 20
    data, controls = rows("sustain"), rows("sustain_controls")
    with pytest.raises(ValueError, match="missing rotations"):
        verify(data[:-1], controls)
    with pytest.raises(ValueError, match="duplicated rotation"):
        verify(data + [data[0]], controls)
    t = next(t for t in data[0]["trials"] if t["route"] == "sustained")
    t["ns"] += 1
    with pytest.raises(ValueError, match="timing"):
        verify(data, controls)
    t["ns"] -= 1
    c = t["calls"][1]
    overlap = c["overlap_worker_ns"]
    c["overlap_worker_ns"] = 0
    with pytest.raises(ValueError, match="overlap"):
        verify(data, controls)
    c["overlap_worker_ns"] = overlap
    c["host"] -= 1
    with pytest.raises(ValueError, match="scheduling"):
        verify(data, controls)
    c["host"] += 1
    t["calls"][-1]["geometry"] = t["calls"][0]["geometry"]
    with pytest.raises(ValueError, match="geometry"):
        verify(data, controls)
    controls[0]["trials"][0]["status"][12] = 0
    with pytest.raises(ValueError, match="calibration control"):
        verify(rows("sustain"), controls)
