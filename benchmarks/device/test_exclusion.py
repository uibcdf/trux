"""Host checks for enclosure arithmetic and completeness of the recorded runs."""

from fractions import Fraction

import numpy as np
import pytest

from benchmarks.device import exclusion as ex
from benchmarks.device import exclusion_controls as controls
from benchmarks.device import exclusion_report as report
from benchmarks.device.resident_report import rows


def test_rational_power_center_with_negative_and_positive_weights():
    sites = np.array([[0, 0, 0, -1], [2, 0, 0, 1], [0, 2, 0, -1], [0, 0, 2, -3]], float)
    c, r2 = controls.center(sites)
    assert c == [Fraction(1, 2), 1, Fraction(3, 2)]
    assert r2 == Fraction(7, 2)
    controls.verify_ball(sites, [*c, 6], "double")
    with pytest.raises(ValueError, match="enclosure"):
        controls.verify_ball(sites, [*c, 5], "double")
    with pytest.raises(ValueError, match="enclosure"):
        controls.verify_ball(sites, [1, 2, 3, 6], "mixed")


def test_rational_control_requires_cast_allowance_for_mixed():
    sites = np.array([[0, 0, 0, 0], [2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0]], float)
    controls.verify_ball(sites, [1, 1, 1, 3.0001], "double")
    with pytest.raises(ValueError, match="enclosure"):
        controls.verify_ball(sites, [1, 1, 1, 3.0001], "mixed")


@pytest.mark.parametrize("counts", [(12, 1, 0, 54), (12, 0, 1, 54)])
def test_audit_rejects_both_inconclusive_and_conflicting_skips(monkeypatch, counts):
    monkeypatch.setattr(ex, "readback", lambda *args: counts)
    with pytest.raises(ValueError, match="skips"):
        ex.drain(None)


def test_complete_molecular_results_and_missing_measurement():
    series = rows("exclusion")
    old = rows("gpu")
    report.check(series, old)
    assert len(list(report.table())) == 16
    series[0]["results"]["mixed"]["total_ns"]["compact"].pop()
    with pytest.raises(ValueError, match="timings"):
        report.check(series, old)


def test_report_rejects_count_changes():
    series = rows("exclusion")
    series[0]["results"]["double"]["kept"] += 1
    with pytest.raises(ValueError, match="cell counts"):
        report.check(series, rows("gpu"))


def test_query_is_not_a_fifth_vertex_of_the_power_center():
    data = np.array(
        [[0, 0, 0, 0], [2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [20, -30, 40, 77]],
        float,
    )
    controls.verify_ball(data, [1, 1, 1, 3.01], "double")
    controls.verify_ball(data, [1, 1, 1, 3.01], "mixed")


def test_recorded_small_controls_and_enclosure_coverage():
    import itertools

    matrix = set(itertools.product((False, True), ex.MODES))
    exact = rows("exclusion_exact")
    assert len(exact) == len(matrix)
    assert {(r["weighted"], r["mode"]) for r in exact} == matrix
    programs = rows("exclusion")[0]["programs"]
    for r in exact:
        assert r["program"] == programs["audit"]
        assert 0 < r["skipped"] <= r["checked"] < r["groups"]
    controls = rows("exclusion_controls")
    assert len(controls) == 2 * len(matrix)
    for name in ("ball", "compact"):
        cases = [r for r in controls if r["program"] == programs[name]]
        assert {(r["weighted"], r["mode"]) for r in cases} == matrix
        for r in cases:
            assert sum(r["status"].values()) == sum(
                r["counts"][k] for k in ("device", "recovered", "rejected")
            )
