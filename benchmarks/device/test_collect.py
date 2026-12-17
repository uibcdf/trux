"""Host checks for owned outputs and the mixed single-frame and chunk workload."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from benchmarks.device.collect import Collector
from benchmarks.device.collect_bench import ROUTES, groups, schedule
from benchmarks.device.resident import omitted, unpack


@pytest.fixture(scope="module")
def collect(tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("optional C++ host copy")
    output = tmp_path_factory.mktemp("collect") / "collect.so"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            str(Path(__file__).with_name("collect.cpp")),
            "-o",
            str(output),
        ],
        check=True,
    )
    return Collector(output)


@pytest.mark.parametrize("n", [4, 131, 7232, 36193, 40000])
def test_collect_owns_output_and_keeps_hidden_order(collect, n):
    rng = np.random.default_rng(n)
    sites = rng.permutation(n).astype("i4")[: max(4, n - n // 5)]
    raw = sites[rng.integers(len(sites), size=(6 * n, 4))]
    # Include repeated IDs and an offset into the transfer buffer.
    view = raw[1:].view()
    view.setflags(write=False)
    saved, expected = view.copy(), omitted(view, n)
    mesh, hidden = collect(view, n)
    raw.fill(-1)
    np.testing.assert_array_equal(mesh, saved, strict=True)
    np.testing.assert_array_equal(hidden, expected, strict=True)
    assert mesh.flags.owndata and hidden.flags.owndata


@pytest.mark.parametrize("v", [-1, -(2**31), 12, 2**31 - 1])
@pytest.mark.parametrize("pos", [0, 5, 11])
def test_reject_invalid_index_even_at_end(collect, v, pos):
    cells = np.arange(12, dtype="i4").reshape(3, 4)
    cells.flat[pos] = v
    with pytest.raises(ValueError, match="vertex"):
        collect(cells, 12)


def test_reject_invalid_layout_before_host_call(collect):
    x = np.arange(12, dtype="i4").reshape(3, 4)
    unaligned = np.ndarray((3, 4), dtype="i4", buffer=bytearray(49), offset=1)
    for cells in (None, x[:0], x[:, :3], x[::2], x[0], x.astype("i8"), unaligned):
        with pytest.raises(ValueError, match="contiguous"):
            collect(cells, 12)
    for size in (-1, 3, 2**31):
        with pytest.raises(ValueError):
            collect(x, size)


def test_out_of_order_ranges_preserve_recovery_and_ownership(collect):
    p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype="f8")
    points = np.stack([p] * 3)
    header = np.array([0, 5, 1, 1, 0, 2, 0, 0, 0, 0, 0, 5, 0, 1, 0, 2], dtype="u4")
    raw = np.zeros((15, 4), dtype="i4")
    raw[:2] = [[0, 1, 2, 3], [1, 0, 3, 2]]
    expected = unpack(points, None, header, raw)
    found = unpack(points, None, header, raw, collect=collect)
    raw.fill(-1)
    for a, b in zip(found, expected, strict=True):
        for left, right in zip(a, b, strict=True):
            np.testing.assert_array_equal(left, right, strict=True)
    header[-1] += 1
    with pytest.raises(ValueError, match="incomplete"):
        unpack(points, None, header, raw, collect=collect)


@pytest.mark.parametrize("width", [3, 9])
def test_complete_walk_and_rotation(width):
    path = groups(width)
    assert [len(g) for g in path].count(1) == 12
    order = np.array([0] + [i for g in path for i in g])
    assert order.min() == 0 and order.max() == 4 * width
    assert (np.abs(np.diff(order)) == 1).all()
    for reverse in (False, True):
        runs = list(schedule(reverse))
        assert len(runs) == len(ROUTES) ** 2
        for i in range(len(ROUTES)):
            assert set(runs[i :: len(ROUTES)]) == set(ROUTES)


def test_interleaved_sessions_and_accounting(capsys):
    from benchmarks.device.collect_report import report, verify
    from benchmarks.device.resident_report import rows

    report()
    assert len(capsys.readouterr().out.splitlines()) == 20
    data, controls, updates = map(
        rows, ("collect", "collect_controls", "collect_updates")
    )
    with pytest.raises(ValueError, match="missing rotations"):
        verify(data[:-1], controls, updates)
    with pytest.raises(ValueError, match="duplicated rotation"):
        verify(data + data[:1], controls, updates)
    trial = next(t for t in data[0]["trials"] if t["variant"] == "fused")
    cold, probe = trial["calls"][0], trial["calls"][9]
    for obj, key, bad, message in (
        (trial, "variant", "wide", "order"),
        (trial, "device", trial["device"] + 512, "allocation"),
        (trial, "ns", trial["ns"] - 1, "timing"),
        (cold, "geometry", "0" * 64, "geometry"),
        (cold, "host", 1, "scheduling"),
        (cold, "status", [2], "recovery"),
        (probe, "overlap_worker_ns", 0, "overlap"),
        (probe, "host", 0, "scheduling"),
        (updates[0]["probe"], "host", 1, "interleaved"),
        (updates[0], "status", [0] * 5, "interleaved"),
        (controls[0]["trials"][0], "host", 0, "calibration"),
        (data[0]["programs"], "collect", "0" * 64, "program"),
    ):
        saved = obj[key]
        obj[key] = bad
        with pytest.raises(ValueError, match=message):
            verify(data, controls, updates)
        obj[key] = saved


def test_equal_weight_per_session():
    from benchmarks.device.collect_report import duration, savings

    assert savings([10, 105], [20, 100]) == "+22.50% (1/2)"
    calls = [dict(host=0, device=1, ns=i) for i in range(1, 7)]
    calls += [dict(host=0, device=n, ns=n * 2) for n in (2, 3, 5)]
    calls += [dict(host=3, device=n - 3, ns=n * 3) for n in (24, 22, 23, 24)]
    calls += [dict(host=0, device=1, ns=i) for i in range(7, 13)]
    trial = dict(ns=500, calls=calls)
    assert duration(trial, "live") == 6.5
    assert duration(trial, "short") == 2
    assert duration(trial, "long") == 3
    assert duration(trial, "session") == 500


@pytest.mark.parametrize("n", [4, 32768, 32769, 36193, 40000])
@pytest.mark.parametrize("fused", [False, True])
def test_compact_transfer_restores_owned_int32(collect, n, fused):
    points = np.zeros((2, n, 3))
    # Reverse the two reservations in the slot, then invalidate it after decoding.
    meta = np.array([0, 5, 1, 1, 0, 0, 5, 0, 1, 0, 2], dtype="u4")
    slot = np.zeros((10, 4), dtype="u2")
    slot[:2] = [[0, 1, 2, n - 1], [2, 0, n - 1, 1]]
    expected = slot[:2].astype("i4")
    result = unpack(points, None, meta, slot, collect=collect if fused else None)
    slot.fill(65535)
    for (cells, hidden), row in zip(result, expected[::-1], strict=True):
        np.testing.assert_array_equal(cells, row[None], strict=True)
        np.testing.assert_array_equal(hidden, omitted(cells, n), strict=True)
        assert cells.flags.owndata and hidden.flags.owndata


@pytest.mark.parametrize("v", [40000, 65534, 65535])
def test_reject_invalid_compact_index(collect, v):
    slot = np.array([[0, 1, 2, 39999], [1, 2, 3, v]], dtype="u2")
    with pytest.raises(ValueError, match="vertex"):
        collect(slot, 40000)
    with pytest.raises(ValueError, match="16-bit"):
        collect(slot, 65536)
    with pytest.raises(ValueError, match="contiguous"):
        collect(slot[:, ::-1], 40000)
