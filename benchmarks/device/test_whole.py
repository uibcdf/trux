"""Offline controls for the cooperative single-mesh benchmark."""

from itertools import product

import numpy as np
import pytest

from benchmarks.device.rank_probe import expected
from benchmarks.device.resident import MODES
from benchmarks.device.resident_report import rows
from benchmarks.device.waves import check_schedule
from benchmarks.device.whole import orders
from benchmarks.device.whole_report import check, summary


@pytest.mark.parametrize("count", [2, 4, 6])
def test_all_builds_occupy_each_position(count):
    names = list(range(count))
    for position in zip(*orders(names), strict=True):
        assert sorted(position) == names


def test_distinguish_coincidence_from_float_rounding():
    data = np.array(
        [
            [1, 1, 1, 0],
            [0, 1, 2, 0],
            [0, 0, 1, 0],
            [1, 0, 0, 0],
            [1, 1, np.nextafter(1.0, 2.0), 0],
            [-0.0, 1, 2, 0],
        ],
        dtype="f8",
    )
    assert expected(data, 4, True)[0] == 0
    assert expected(data, 4, False)[0] != 0
    for packed in (False, True):
        assert np.all(expected(data, 5, packed) == np.iinfo("u8").max)


def test_recorded_cooperative_meshes(capsys):
    summary(check(rows("whole"), rows("whole_cpu")))
    assert len(capsys.readouterr().out.splitlines()) == 9
    controls = rows("whole_controls")
    assert len(controls) == 6
    assert {(r["weighted"], r["mode"]) for r in controls} == set(
        product((False, True), MODES)
    )
    for r in controls:
        assert r["small"]["counts"]["exact_tests"] > 0
        assert len(r["sessions"]) == 3
        for case in r["cases"].values():
            assert [t["step"] for t in case["trials"]] == [65, 7]
            for t in case["trials"]:
                if not any(t["status"]):
                    check_schedule("b64", t["schedule"], 65, frames=3)
    for row in rows("whole_ranks"):
        assert row["checks"] == 4932
        assert len(row["original_ms"]) == len(row["packed_ms"]) == 8
        assert min(row["original_ms"] + row["packed_ms"]) > 0


@pytest.mark.parametrize(
    "field", ["geometry", "ns", "status", "schedule", "retries", "CPU", "missing"]
)
def test_reject_invalid_comparisons(field):
    gpu = rows("whole")
    host = rows("whole_cpu")
    result = gpu[0]["results"]["double"]["small"]
    if field == "geometry":
        gpu[0]["geometry"] = "0" * 64
    elif field == "ns":
        result["ns"].pop()
    elif field == "status":
        result["status"] = 2
    elif field == "schedule":
        result["schedule"]["proposals"] += 1
    elif field == "retries":
        result["retries"] = 1
    elif field == "CPU":
        host[0]["input_digest"] = "0" * 64
    else:
        gpu.pop()
    with pytest.raises(ValueError):
        check(gpu, host)
