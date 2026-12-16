"""Host-side rejection, recovery and exact checks for batched construction."""

import numpy as np
import pytest
import trux as trx

from benchmarks.device import resident as r
from benchmarks.device.resident_controls import exact

SEED = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype="f8")
CELL = np.array([[0, 1, 2, 3]], dtype="i4")


@pytest.mark.parametrize("mode", r.MODES)
@pytest.mark.parametrize("weighted", [False, True])
def test_input_precision_is_explicit(mode, weighted):
    dtype = "f4" if mode == "single" else "f8"
    other = "f8" if mode == "single" else "f4"
    p = SEED[None].astype(dtype)
    w = np.arange(4, dtype=dtype)[None] if weighted else None
    data = r.prepare(p, w, mode)
    np.testing.assert_array_equal(data[:, :, :3], p, strict=True)
    np.testing.assert_array_equal(
        data[:, :, 3], w if weighted else np.zeros((1, 4), dtype=dtype), strict=True
    )
    with pytest.raises(ValueError):
        r.prepare(p.astype(other), w, mode)
    with pytest.raises(ValueError):
        r.prepare(p, np.zeros((1, 4), dtype=other), mode)


def test_invalid_inputs_before_device_call():
    for x in (np.nan, np.inf, 2.0**-101, -(2.0**101)):
        bad = SEED[None].copy()
        bad[0, 0, 0] = x
        with pytest.raises(ValueError):
            r.prepare(bad, None, "double")
    for batch, n in ((0, 4), (257, 4), (1, 3), (1, 513)):
        with pytest.raises(ValueError):
            r.prepare(np.zeros((batch, n, 3)), None, "double")
    with pytest.raises(ValueError):
        r.prepare(SEED[None], None, "auto")


def test_frame_order_hidden_and_partial_repair():
    # Frame 1 was deferred. Frames 0 and 2 reserved ranges in reverse order.
    p = np.stack((SEED, SEED, SEED))
    out = np.zeros((15, 4), dtype="i4")
    out[:2] = [[1, 2, 0, 3], CELL[0]]
    header = np.array([0, 5, 1, 1, 0, 2, 5, 0, 0, 0, 0, 5, 0, 1, 1, 2], dtype="u4")
    answer = r.unpack(p, None, header, out)
    np.testing.assert_array_equal(answer[0][0], CELL)
    np.testing.assert_array_equal(answer[2][0], out[:1])
    assert r.signature(p, answer) == r.signature(p, [r.cpu(SEED, None)] * 3)
    for index, value in [(0, 1), (5, 32), (8, 1), (12, 1), (-1, 1)]:
        broken = header.copy()
        broken[index] = value
        with pytest.raises(ValueError):
            r.unpack(p, None, broken, out)
    with pytest.raises(ValueError, match="hidden"):
        r.signature(p[:1], [(CELL, np.array([0], dtype="i4"))])


def test_recovery_propagates_strict_tie_even_after_completed_frame():
    p = np.stack([np.vstack([SEED, t]) for t in ((0.25, 0.25, 0.25), (1, 1, 1))])
    out = np.zeros((10, 4), dtype="i4")
    out[0] = CELL[0]
    header = np.array([0, 5, 0, 1, 0, 2, 5, 0, 0, 0, 1], dtype="u4")
    with pytest.raises(trx.GeometryError, match="exact power tie"):
        r.unpack(p, None, header, out)


def test_exact_lift_and_orientation_control():
    points = np.vstack((SEED, [0.25, 0.25, 0.25]))
    data = r.prepare(points[None], None, "double")[0]
    with pytest.raises(ValueError, match="nonempty"):
        exact(data, CELL)
    data[-1, 3] = -10
    assert exact(data, CELL) == 1
    with pytest.raises(ValueError, match="orientation"):
        exact(data, CELL[:, [0, 2, 1, 3]])


def test_recorded_batches_match_reference_across_launches_and_block_widths():
    from benchmarks.device.resident_report import rows, summary

    assert len(list(summary())) == 16
    control = rows("controls")
    assert {(r["weighted"], r["mode"]) for r in control} == {
        (weighted, mode) for weighted in (False, True) for mode in r.MODES
    }
    gpu = rows("gpu")
    blocks = rows("blocks")
    assert len(blocks) == 12
    keys = ("input", "weighted", "batch", "n")
    expected = {
        tuple(row[k] for k in keys): row
        for row in gpu
        if row["bits"] == 64 and row["n"] >= 128
    }
    for row in blocks:
        g = expected.pop(tuple(row[k] for k in keys))
        assert g["geometry"] == row["geometry"] and g["native"] == row["native"]
        assert g["program"] == row["programs"][0] != row["programs"][1]
        for mode in ("mixed", "double"):
            t = row["timings"][mode]
            assert t["retries"] == g["gpu"][mode + "-16"]["retries"]
            assert [len(x) for x in t["total_ns"]] == [6, 6]
    assert not expected


def test_witnesses_cover_both_directions_of_every_changed_batch():
    from benchmarks.device.resident_report import rows

    data = rows("gpu")
    keys = ("input", "weighted", "batch", "n")
    changed = {
        tuple(a[k] for k in keys)
        for a, b in zip(data[::2], data[1::2], strict=True)
        if a["geometry"] != b["geometry"]
    }
    witnesses = rows("rounding")
    assert {tuple(w[k] for k in keys) for w in witnesses} == changed
    for row in witnesses:
        assert len(row["forward"]) == row["lost"]
        assert len(row["reverse"]) == row["gained"]
        for event in row["forward"] + row["reverse"]:
            assert event.get("orientation") == [1, -1] or event.get("lifted") == [2, 1]
