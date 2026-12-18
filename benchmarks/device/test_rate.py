"""Check cold calibration, warm estimates and the two chunk patterns."""

from itertools import product

import numpy as np
import pytest

from benchmarks.device.chunk_report import CNA, QN
from benchmarks.device.group_bench import variable_groups
from benchmarks.device.rate_report import CASES, intervals, replay, report
from benchmarks.device.resident_report import rows
from benchmarks.device.sustain import RateBalance, WorkerBalance


def sample(host, span, *, device=54, status=0):
    return dict(
        host=host,
        host_span_ns=span,
        device=device,
        device_ns=100 * device,
        status=[status] + [0] * (device - 1),
    )


@pytest.mark.parametrize("width,workers", list(product((1, 2, 4, 9, 32), (1, 2, 3))))
def test_first_assignment_and_warm_predictions(width, workers):
    model = RateBalance(width, workers)
    reference = WorkerBalance(width, workers)
    step = min(width, workers)
    for size in range(1, 18 * width + 1):
        expected = 0 if size < 6 * width else step if size < 12 * width else 2 * step
        assert model.choose(size) == expected
        assert expected < size
    cold = sample(2 * step, 5000, device=12 * width)
    model.observe(cold)
    for span in (180, 900, 4000, 20000):
        warm = sample(step, span, device=6 * width)
        model.observe(warm)
        reference.observe(warm)
        assert model.warm and model.wave_ns == reference.wave_ns
        for size in range(1, 16 * width + 1):
            assert model.choose(size) == reference.choose(size)


def test_replace_cold_rate_once_even_with_interleaved_calls():
    model = RateBalance(9, 3)
    model.observe(sample(6, 9000, status=1))
    assert model.frame_ns is model.wave_ns is None
    assert model.choose(110) == 6
    model.observe(sample(6, 9000))
    assert model.wave_ns == 4500
    # Two waves are too expensive. A single wave removes less than
    # 5% of the estimated device time, but fits under the GPU prefix.
    assert model.choose(53) == 3
    model.observe(sample(0, 0))
    model.observe(sample(3, 8000, status=2))
    assert not model.warm and model.wave_ns == 4500
    assert model.choose(53) == 3
    model.observe(sample(3, 2400))
    assert model.warm and model.choose(53) == 6
    model.observe(sample(6, 5000))
    assert model.wave_ns == 2450
    model.observe(sample(6, 14000))
    assert model.choose(53) == 0


def test_sample_safety_margin_and_reprobe():
    model = RateBalance(9, 3)
    model.observe(sample(3, 4940))
    # For a 50-frame prefix, 95% of the estimate is exactly 4940.
    assert model.choose(53) == 0
    for _ in range(8):
        model.observe(sample(0, 0))
    assert model.choose(53) == 0
    assert model.choose(110) == 3
    model.observe(sample(3, 1))
    assert model.skipped == 0 and model.warm
    new = RateBalance(9, 3)
    new.observe(sample(3, 4939))
    assert new.choose(53) == 3
    assert new.choose(17) == 0


@pytest.mark.parametrize("n,w", [(QN, 4), (CNA, 9)])
def test_long_first_chunk(n, w):
    path = variable_groups(n, w, "long")
    assert list(map(len, path)) == [12 * w + 2, *([6 * w - 1, 6 * w + 1] * 2)]
    assert np.all(np.abs(np.diff([0, *[i for group in path for i in group]])) == 1)
    assert max(map(max, path)) == {QN: 12, CNA: 36}[n]
    with pytest.raises(ValueError, match="pattern"):
        variable_groups(n, w, "other")


def test_updates_in_session_only():
    sizes = (1, 55, 17, 110, 53, 1)
    calls = [dict(host=0, device=n, ns=i) for i, n in enumerate(sizes, 1)]
    assert intervals(dict(ns=30, calls=calls)) == (30, 2, 3 + 4 + 5, 5)


def test_rate_report(capsys):
    report()
    assert len(capsys.readouterr().out.splitlines()) == 7 * len(CASES)


def test_reject_wrong_route_or_measurement():
    data, controls = rows("rate"), rows("rate_controls")
    with pytest.raises(ValueError, match="rotation"):
        replay(data[:-1], controls)
    t = next(t for t in data[0]["trials"] if t["route"] == "rate")
    for obj, key, bad, message in (
        (controls[0], "route", "workers", "control"),
        (data[0], "pattern", "variable", "pattern"),
        (t["calls"][0], "host", 3, "scheduling"),
        (t["calls"][0], "geometry", "", "geometry"),
        (t["calls"][1], "status", [1], "recovery"),
    ):
        old, obj[key] = obj[key], bad
        with pytest.raises(ValueError, match=message):
            replay(data, controls)
        obj[key] = old


def test_replay_recomputes_later_predictions_from_timing():
    data = rows("rate")
    record = next(r for r in data if r["n"] == CNA and r["pattern"] == "long")
    trial = next(t for t in record["trials"] if t["route"] == "rate")
    first, second = trial["calls"][:2]
    # Keep durations and overlap internally admissible. The much faster
    # host would now take two full groups on the next call.
    first.update(host_span_ns=1000, overlap_worker_ns=1000)
    assert second["host"] < 2 * trial["width"]
    with pytest.raises(ValueError, match="scheduling"):
        replay(data, rows("rate_controls"))
