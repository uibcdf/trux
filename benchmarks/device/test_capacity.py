"""Check the evidence for device allocation boundaries and matching outputs."""

import pytest

from benchmarks.device.capacity_report import (
    check_chunks,
    check_controls,
    check_cpu,
    references,
    report,
    rows,
)


def test_transfer_allocation_starts_at_first_chunk():
    refs = references(rows("chunk_inputs"))
    trials = rows("capacity")
    result = next(t for t in trials[0]["trials"] if t["layout"] == "deferred")
    result["allocations"][1] = result["allocations"][-1]
    with pytest.raises(ValueError, match="allocation boundary"):
        check_chunks(trials, refs, {})


def test_unprimed_single_does_not_allocate():
    trials = rows("capacity_controls")
    first = next(t for t in trials[0]["trials"] if t["reuse"])
    assert first["status"][0] == 2 and first["allocated"] == first["initial"]
    first["allocated"] = [first["allocated"][0] + 128, 128]
    with pytest.raises(ValueError, match="lifecycle"):
        check_controls(trials, {})


def test_cpu_comparison_requires_matching_outputs():
    refs = references(rows("chunk_inputs"))
    trials = rows("capacity_cpu")
    trials[0]["trials"][0]["geometry"][-1] = "0" * 64
    with pytest.raises(ValueError, match="CPU trial"):
        check_cpu(trials, refs)


def test_capacity_tables(capsys):
    report()
    assert len(capsys.readouterr().out.splitlines()) == 40
