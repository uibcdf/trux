"""Verify measured trajectory coverage, allocation lifetimes and recovery counts."""

import pytest

from benchmarks.device.real_report import (
    check_gpu,
    check_orders,
    reference_sets,
    report,
)
from benchmarks.device.real_stream import groups
from benchmarks.device.resident_report import rows


@pytest.mark.parametrize("frames", (20, 51))
def test_stream_reads_each_saved_frame_once(frames):
    path = groups(frames)
    assert [len(g) for g in path[:2] + path[-1:]] == [1, 1, 1]
    assert all(len(g) > 4 for g in path[2:4])
    assert [i for g in path for i in g] == list(range(1, frames))


def test_replay_checks_where_frames_compute():
    refs = reference_sets(rows("real_refs"))
    records = rows("real")
    t = next(t for t in records[0]["trials"] if t["route"] == "fixed")
    t["calls"][2]["host"] -= 1
    with pytest.raises(ValueError, match="frame allocation"):
        check_gpu(records, refs, {}, "combined")


def test_replay_checks_cache_memory():
    refs = reference_sets(rows("real_refs"))
    records = rows("real_hints")
    t = records[0]["trials"][0]
    t["allocation"][0][0] += 16 * records[0]["n"]
    with pytest.raises(ValueError, match="lifecycle"):
        check_orders(records, refs, {}, ("fresh", "cached"))


def test_no_frame_is_silently_dropped():
    refs = rows("real_refs")
    refs[0]["frames"].pop()
    with pytest.raises(ValueError, match="reference"):
        reference_sets(refs)


def test_replays_real_stream_tables(capsys):
    report()
    assert len(capsys.readouterr().out.splitlines()) == 56
