"""Offline checks of CUDA compaction, event intervals and retained frames."""

from itertools import permutations

import numpy as np
import pytest

from benchmarks.device.chunk_report import references
from benchmarks.device.live_pack import CASES, SIZES, sample
from benchmarks.device.live_report import (
    MAIN,
    diagnostics,
    pack_control,
    report,
    rounded,
    verify,
)
from benchmarks.device.resident_report import rows
from benchmarks.device.whole import orders


@pytest.mark.parametrize("size", SIZES)
def test_expected_output_removes_only_dead_and_exterior_cells(size):
    for case in CASES:
        cells, expected = sample(size, case)
        active = cells[:size]
        valid = (active[:, 3] != 65536) & (active != 65535).all(axis=1)
        if case == "aborted":
            valid[:] = False
        np.testing.assert_array_equal(expected, active[valid], strict=True)
        # The pattern continues beyond the reported size. Valid-looking
        # spare slots must be ignored even when all active cells are valid.
        tail = cells[size:]
        if case == "all":
            assert (tail < 65535).all()
            assert len(expected) == size
        if case == "none":
            assert (tail >= 65535).any(axis=1).all()
            assert len(expected) == 0


def test_pack_controls_reject_wrong_count_or_geometry():
    (data,) = rows("live_pack")
    pack_control(data)
    data["count"] -= 1
    with pytest.raises(ValueError, match="compaction"):
        pack_control(data)
    data["count"] += 1
    data["digest"] = "0" * 64
    with pytest.raises(ValueError, match="compaction"):
        pack_control(data)


def test_diagnostic_timestamps_and_rounded_recovery():
    refs = references(rows("chunk_inputs"))
    clocks = rows("live_clocks")
    clocks[0]["trials"][0]["offsets_ms"][0][6] = -1
    with pytest.raises(ValueError, match="event"):
        diagnostics(clocks, refs, {})
    records = rows("live_rounded")
    records[0]["results"]["single"]["pack"]["status"] = 0
    with pytest.raises(ValueError, match="recovery"):
        rounded(records, {})


def test_live_measurements(capsys):
    report()
    assert len(capsys.readouterr().out.splitlines()) == 23
    assert {tuple(x) for seq in orders(MAIN) for x in (seq, seq[::-1])} == set(
        permutations(MAIN)
    )
    data = rows("live")
    refs = references(rows("chunk_inputs"))
    with pytest.raises(ValueError, match="missing rotation"):
        verify(data[1:], refs, {})
    with pytest.raises(ValueError, match="duplicated"):
        verify(data + data[:1], refs, {})
    r = data[0]
    t = next(x for x in r["trials"] if x["variant"] == "pack")
    for obj, key, bad, message in (
        (r["programs"], "pack", r["programs"]["s256"], "identical"),
        (r, "input_digest", "0" * 64, "motion"),
        (r, "frames", r["frames"][1:], "geometry"),
        (t, "variant", "pinned", "rotation"),
        (t, "pinned", 0, "allocation"),
        (t, "total_ns", t["total_ns"] + 1, "time"),
        (t, "ns", t["ns"][1:], "time"),
        (t["counters"][1], 2, -1, "counts|retry"),
    ):
        old, obj[key] = obj[key], bad
        with pytest.raises(ValueError, match=message):
            verify(data, refs, {})
        obj[key] = old
