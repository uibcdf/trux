"""Verify the independent-frame comparison without starting CUDA."""

import json
from itertools import product

import pytest

from benchmarks.device.probe_neighbors import MODES, ROUTES, report, verify
from benchmarks.device.resident_report import ROOT, rows


def test_neighbors_report_uses_matched_host_inputs(capsys):
    report([ROOT / "resident_neighbors.jsonl"], ROOT / "resident_neighbors_cpu.jsonl")
    assert len(capsys.readouterr().out.splitlines()) == 16
    controls = rows("neighbors_controls")
    modes = set()
    for record in controls:
        routes = record["controls"]
        assert set(routes) == set(ROUTES)
        config = {(r["weighted"], r["mode"]) for r in routes.values()}
        assert len(config) == 1
        modes.update(config)
        for run in routes.values():
            for key in ("exact_tests", "device", "recovered", "rejected"):
                assert run["counts"][key] > 0
    assert len(controls) == 6 and modes == set(product((False, True), MODES))


@pytest.mark.parametrize("field", ["device", "ns", "checks", "mode"])
def test_neighbors_rejects_damaged_records(field):
    row = next(r for r in rows("neighbors") if r["bits"] == 64)
    trial = row["results"]["mixed"]["n8"]
    if field == "device":
        trial["device"] -= 1
    elif field == "ns":
        trial["ns"].pop()
    elif field == "checks":
        trial["checks"]["visited"] -= 1
    else:
        del row["results"]["double"]
    with pytest.raises(ValueError):
        verify(row)


def test_neighbors_rejects_wrong_host_mesh(tmp_path):
    cpu = rows("neighbors_cpu")
    cpu[0]["geometry"] = "0" * 64
    path = tmp_path / "host.jsonl"
    path.write_text("\n".join(map(json.dumps, cpu)))
    with pytest.raises(ValueError, match="requests differ"):
        report([ROOT / "resident_neighbors.jsonl"], path)
