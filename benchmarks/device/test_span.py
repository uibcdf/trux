"""Replay the two-segment GPU comparisons without a CUDA device."""

import pytest

from benchmarks.device.resident_report import rows
from benchmarks.device.span_report import (
    NEW,
    controls,
    extra,
    main_trials,
    report,
    screens,
    sequences,
)


@pytest.mark.parametrize(
    "n,slots",
    [
        (4096, 0),
        (8192, 0),
        (8320, 0),
        (8321, 1),
        (8447, 127),
        (8448, 128),
        (40000, 128),
    ],
)
def test_additional_worker_storage(n, slots):
    assert extra(n, "single") == 0
    assert extra(n, "mixed") == extra(n, "double") == 4 * slots


def test_complete_timings_and_audits(capsys):
    report()
    assert len(capsys.readouterr().out.splitlines()) == 14


@pytest.mark.parametrize("field", ["pairs", "accepted", "peak"])
def test_unaudited_admissions(field):
    data = rows("span")
    target = data[-1]["results"]["mixed"][NEW]
    target["schedule"][field] += 1 if field != "peak" else 256
    with pytest.raises(ValueError):
        main_trials(data, rows("span_repeat"), {})


def test_rejected_mesh_change():
    data = rows("span")
    data[0]["geometry"] = "0" * 64
    with pytest.raises(ValueError, match="reference"):
        main_trials(data, rows("span_repeat"), {})


def test_full_scan_witness():
    (audit,) = rows("span_scans")
    audit["results"][NEW]["scans"] = 1
    with pytest.raises(ValueError, match="scan"):
        screens(rows("span"), rows("span_screen"), audit, {})


def test_failure_isolation_and_session_size():
    native = rows("span")[0]["native"]
    (data,) = rows("span_controls")
    sessions = rows("span_sessions")
    data["cases"][0]["errors"][NEW]["status"][0] = 16
    with pytest.raises(ValueError, match="isolation"):
        controls(data, sessions, native, {})
    sessions[-1]["results"][NEW][0]["size"] -= 4
    with pytest.raises(ValueError, match="allocation"):
        controls(rows("span_controls")[0], sessions, native, {})


def test_sequence_requires_the_same_ordered_meshes():
    data = rows("span_sequence")
    data[-1]["frames"].reverse()
    with pytest.raises(ValueError, match="sequence"):
        sequences(data, rows("span")[0]["native"], {})
