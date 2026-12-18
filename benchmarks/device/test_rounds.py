"""Verify the CPU completion clocks, round choices and matched CUDA runs."""

import json
from concurrent.futures import Future
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.device import hybrid
from benchmarks.device.chunk_report import CNA, QN, references
from benchmarks.device.group_bench import variable_groups, worker_limits
from benchmarks.device.resident_report import rows
from benchmarks.device.rounds import MarginBalance, MarginSession, OneRound, TwoRounds
from benchmarks.device.rounds_report import CASES, cuts, fixed_pairs, replay, report
from benchmarks.device.steady import SteadyBalance
from benchmarks.device.sustain_report import check_collection


@pytest.mark.parametrize("wave,expected", [(2294, 6), (2295, 6), (2296, 3)])
def test_last_round_uses_shortened_device_interval(wave, expected):
    # At six CPU frames the 54-frame prefix costs 5400 ticks.
    # The inclusive 85 percent limit is 4590 ticks for two CPU rounds.
    model = MarginBalance(9, 3)
    model.frame_ns, model.wave_ns = 100, wave
    assert SteadyBalance.choose(model, 60) == 6
    assert model.choose(60) == expected


@pytest.mark.parametrize("width,workers", list(product((1, 2, 4, 9), (1, 2, 3, 7))))
def test_round_limits_and_old_cold_policy(width, workers):
    step = min(width, workers)
    model = MarginBalance(width, workers)
    for n in range(1, 16 * width):
        for cls, count in ((OneRound, step), (TwoRounds, 2 * step)):
            assert cls(width, workers).choose(n) == (count if n >= width + count else 0)
        assert model.choose(n) == SteadyBalance(width, workers).choose(n)
    for rate in (1, 77, 250, 1000):
        model.frame_ns, model.wave_ns = 10, rate
        for n in range(1, 16 * width):
            base = SteadyBalance.choose(model, n)
            count = model.choose(n)
            assert 0 <= count <= base < n
            assert count % step == 0
            if count > step:
                assert model.waves(count) * rate <= 0.85 * (model.units(n - count) * 10)
            if count < base:
                extra = count + step
                assert model.waves(extra) * rate > 0.85 * (model.units(n - extra) * 10)


def test_resize_uses_margin_model_and_recovery_cannot_train_it(monkeypatch):
    gpu = SimpleNamespace(
        _weights=None, close=lambda: None, device_bytes=0, pinned_bytes=0
    )
    monkeypatch.setattr(hybrid, "Session", lambda *a, **k: gpu)
    monkeypatch.setattr(
        hybrid.os, "sched_getaffinity", lambda _: set(range(4)), raising=False
    )
    with MarginSession(None, 40, frames=9, workers=3) as session:
        saved = session._balance
        for workers in (3, 1, 2, 3):
            session.set_workers(workers)
            model = session._balance
            assert isinstance(model, MarginBalance)
            assert model.workers == workers
            model.observe({"status": [0, 1]})
            assert model.wave_ns is model.frame_ns is model.previous is None
        assert session._balance is saved


@pytest.mark.parametrize("last,lag", [(180, 0), (200, 0), (230, 30)])
def test_join_clock_separates_last_result_and_assembly(monkeypatch, last, lag):
    # The first submitted worker finishes last. Host spans start both
    # before and after the device call and can cover the entire prefix.
    ticks = iter((100, 200, 250))
    monkeypatch.setattr(hybrid, "now", lambda: next(ticks))
    spans = iter(((80, last, 3), (130, 150, 4)))

    class Pool:
        def submit(self, fn, frame, weights):
            future = Future()
            future.set_result((frame, next(spans)))
            return future

    gpu = SimpleNamespace(sequence=list, last_stats=np.zeros((2, 1)))
    out, stats = hybrid.dispatch(gpu, Pool(), np.arange(4), None, 2)
    assert out == [0, 1, 2, 3]
    assert stats["host_start_ns"] == -20
    assert stats["host_end_ns"] == last - 100
    assert stats["host_lag_ns"] == lag and stats["join_ns"] == 50
    check_collection(stats, 170)
    with pytest.raises(ValueError, match="collection"):
        check_collection(stats, 169)


def test_no_worker_cannot_record_a_join():
    call = dict(
        host=0,
        host_start_ns=0,
        host_end_ns=0,
        host_span_ns=0,
        host_lag_ns=0,
        join_ns=0,
        device_ns=10,
    )
    check_collection(call, 20)
    with pytest.raises(ValueError, match="collection"):
        check_collection(dict(call, join_ns=1), 20)


@pytest.mark.parametrize("name,n,w,pattern", CASES)
def test_alignment_exchanges_order_and_preserves_frame_sequence(name, n, w, pattern):
    limits = worker_limits(pattern)
    assert limits == ([3] * 6 if pattern == "constant" else [1, 1, 2, 2, 3, 3])
    paths = [variable_groups(n, w, pattern, reverse=r) for r in (False, True)]
    assert sum(paths[0], []) == sum(paths[1], [])
    for i, (left, right, k) in enumerate(zip(*paths, limits, strict=True)):
        if pattern == "constant" and i < 2:
            assert len(left) == len(right) == 6 * w + 1
        else:
            assert [len(left), len(right)] == [6 * w + k, 6 * w + 2 * k][
                :: 1 if i % 2 == 0 else -1
            ]


def test_pairing_rejects_unequal_prefix_sizes():
    def trial(device, host):
        return dict(width=4, calls=[dict(device=device, host=host, budget=2)])

    batch = dict(one=[trial(24, 2)], two=[trial(22, 4)])
    assert [key for key, _ in fixed_pairs(batch)] == [(2, "One")]
    batch["two"] = [trial(21, 4)]
    with pytest.raises(ValueError, match="unmatched"):
        list(fixed_pairs(batch))


def test_cut_count_uses_the_previous_samples_for_the_same_worker_limit():
    # One cold sample for each budget. The measured three-worker wave
    # costs just over the admission threshold on the third call.
    def chunk(k, cost):
        return dict(
            budget=k,
            host=k,
            device=54,
            status=[0] * 54,
            device_ns=5400,
            host_span_ns=cost,
        )

    trial = dict(width=9, calls=[chunk(3, 2296), chunk(1, 1), chunk(3, 5000)])
    # Last call has size 57, so the shortened prefix has 51 frames.
    assert cuts(trial) == 1


def test_replay_tables_match_fresh_runs(tmp_path, capsys):
    report()
    expected = capsys.readouterr().out
    assert len(expected.splitlines()) == 38
    records = iter(rows("rounds"))
    for name, *_ in CASES:
        for suffix in ("", "-r"):
            (tmp_path / f"{name}{suffix}.jsonl").write_text(json.dumps(next(records)))
    (tmp_path / "controls.jsonl").write_text(
        "\n".join(map(json.dumps, rows("rounds_controls")))
    )
    refs = references(rows("chunk_inputs"))
    for name, n in (("cna", CNA), ("qn", QN)):
        (tmp_path / f"ref-{name}.jsonl").write_text(json.dumps(refs[n, True]))
    report(tmp_path)
    assert capsys.readouterr().out == expected


def test_replay_rejects_corrupt_records():
    data, checks = rows("rounds"), rows("rounds_controls")
    with pytest.raises(ValueError, match="rotation"):
        replay(data[:-1], checks)
    row = data[0]
    trial = next(t for t in row["trials"] if t["route"] == "margin")
    c = trial["calls"][0]
    for record, key, bad, match in (
        (checks[0], "route", "steady", "control"),
        (row, "pattern", "limits", "schedule"),
        (c, "host_lag_ns", c["host_lag_ns"] + 1, "collection"),
        (c, "host_start_ns", c["host_start_ns"] - 1, "collection"),
        (c, "host_end_ns", c["host_end_ns"] + 1, "collection"),
        (c, "join_ns", c["ns"], "collection"),
        (c, "host", 99, "scheduling"),
        (c, "geometry", "", "geometry"),
        (c, "budget", 2, "budget"),
    ):
        old, record[key] = record[key], bad
        with pytest.raises(ValueError, match=match):
            replay(data, checks)
        record[key] = old
