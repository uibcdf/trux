"""Check the deferred completion evidence without requiring a CUDA device."""

from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.device.chunk_report import CNA, QN, references
from benchmarks.device.finish_bench import CONFIGS, groups
from benchmarks.device.finish_controls import SIZE, inspect
from benchmarks.device.finish_report import replay, report
from benchmarks.device.group_bench import schedule
from benchmarks.device.resident_report import rows


@pytest.mark.parametrize("n,end,width", [(CNA, 36, 9), (QN, 12, 4)])
def test_ordered_updates(n, end, width):
    path = groups(n)
    assert list(map(len, path)) == [1, 1, 1, 6 * width + 1, 6 * width - 1, 1, 1, 1]
    order = [0] + [i for chunk in path for i in chunk]
    assert set(order) == set(range(end + 1))
    assert all(abs(i - j) == 1 for i, j in zip(order, order[1:]))
    for reverse in (False, True):
        turns = list(schedule(CONFIGS, False, reverse))
        for pos in range(len(CONFIGS)):
            assert set(turns[pos :: len(CONFIGS)]) == set(CONFIGS)


def test_reject_bad_publication():
    p = np.zeros((2, SIZE, 3))
    cells = np.array([[0, 1, 2, 3]] * 2, dtype=np.int32)
    meta = np.array([0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 2], dtype=np.uint32)
    fake = SimpleNamespace(submit=lambda *args: (meta, cells))
    with pytest.raises(ValueError, match="overlap"):
        inspect(fake, p, None, "double", 1, ())
    meta[5] = 16
    with pytest.raises(ValueError, match="failed row"):
        inspect(fake, p, None, "double", 1, (1,))
    meta[8] = 0
    with pytest.raises(ValueError, match="published size"):
        inspect(fake, p, None, "double", 1, (1,))


def test_replay_rejects_changes():
    refs = references(rows("chunk_inputs"))
    data = rows("finish")
    with pytest.raises(ValueError):
        replay(data[:-1], refs, {})
    r = data[0]
    t = next(t for t in r["trials"] if t["route"] == "fixed")
    live, batch = t["calls"][0], t["calls"][3]
    for obj, key, value, error in (
        (r, "cpu_mask", [10] * 4, "CPU mask"),
        (r, "reverse", True, "workload"),
        (r["programs"], "defer", r["programs"]["round"], "identical"),
        (t, "build", "other", "order"),
        (t, "sm_mhz", [0, 1], "clock"),
        (t, "device", 0, "allocation"),
        (live, "geometry", "0" * 64, "geometry"),
        (batch, "host", 0, "scheduling"),
        (batch, "overlap_worker_ns", 0, "overlap"),
        (batch, "status", [16], "recovery"),
    ):
        old, obj[key] = obj[key], value
        with pytest.raises(ValueError, match=error):
            replay(data, refs, {})
        obj[key] = old


def test_finish_report(capsys):
    report()
    assert len(capsys.readouterr().out.splitlines()) == 32
