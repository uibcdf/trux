"""Check transfer formats, invariants and replay of the full session pairs."""

import pytest

from benchmarks.device.chunk_report import CNA, QN, references
from benchmarks.device.group_bench import groups, layout, schedule
from benchmarks.device.resident_report import rows
from benchmarks.device.stream import Session
from benchmarks.device.transfer_report import CASES, controls, report, timings, trials


def test_pinned_storage_required():
    with pytest.raises(ValueError, match="pinned"):
        Session(None, 16, compact=True)


@pytest.mark.parametrize("n,width", [(QN, 3), (CNA, 9)])
def test_uneven_batches_and_cpu_suffix(n, width):
    for screen in (False, True):
        chunks = groups(n, screen)
        walk = [0] + [i for group in chunks for i in group]
        assert max(walk) == 4 * width and min(walk) == walk[-1] == 0
        assert all(abs(a - b) == 1 for a, b in zip(walk, walk[1:]))
        assert list(map(len, chunks)) == (
            [8 * width] if screen else [8 * width + 1, 8 * width - 1]
        )
    variants = layout((width, width), False)
    for reverse in (False, True):
        order = list(schedule(variants, False, reverse))
        for k in range(4):
            assert set(order[k::4]) == set(variants)
    with pytest.raises(ValueError, match="three slots"):
        layout((2, width), False)
    with pytest.raises(ValueError, match="candidate"):
        layout((width,), False)


def test_gpu_replay(capsys):
    report()
    assert len(capsys.readouterr().out.splitlines()) == 25


def test_corrupted_comparison():
    data = rows("transfer")
    refs = references(rows("chunk_inputs"))
    with pytest.raises(ValueError):
        list(timings(data[:-1], refs, {}))
    r = data[0]
    t = next(q for q in r["trials"] if q["route"] == "fixed" and q["compact"])
    call = t["calls"][0]
    for obj, k, bad, msg in (
        (r, "mode", "double", "arithmetic"),
        (r, "reverse", True, "order"),
        (r["programs"], "round", r["programs"]["collect"], "identical"),
        (t, "sm_mhz", [1800, 0], "clock"),
        (t, "width", 7, "rotation"),
        (t, "compact", False, "transfer"),
        (t, "pinned", 2 * t["pinned"], "allocation"),
        (t, "device", t["device"] + 4, "allocation"),
        (call, "host", 1, "scheduling"),
        (call, "geometry", "0" * 64, "geometry"),
        (call, "overlap_worker_ns", 0, "overlap"),
        (call, "status", [8] + call["status"][1:], "recovery"),
    ):
        old, obj[k] = obj[k], bad
        with pytest.raises(ValueError, match=msg):
            trials(r, CASES[0], refs, {})
        obj[k] = old


def test_failed_frame_evidence():
    data = rows("transfer_controls")
    (smoke,) = rows("transfer_smoke")
    data[0]["records"][0]["status"][2] = 0
    with pytest.raises(ValueError, match="recovery"):
        controls(data, smoke, data[0]["native"], {})
