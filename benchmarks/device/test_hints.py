"""Offline checks for the wide vertex search experiments and exact disputes."""

import numpy as np
import pytest
import trux as trx

from benchmarks.device import hint_report as report
from benchmarks.device.hint_bench import BUILDS, WIDE, orders, routes
from benchmarks.device.hint_reference import certify, coefficients, lift
from benchmarks.device.resident import MODES, canonical, cpu, prepare
from benchmarks.device.resident_report import rows
from benchmarks.device.verify import lifted_sign


@pytest.mark.parametrize("mode", MODES)
def test_wide_limits_and_alignment(mode):
    dt = "f4" if mode == "single" else "f8"
    limit = trx._native.MAX_SITES
    assert limit == 40000
    for b, n in ((1, 1024), (1, limit), (64, 4096)):
        p = np.zeros((b, n, 3), dtype=dt)
        assert prepare(p, None, mode, max_sites=limit).shape == (b, n, 4)
    for b, n in ((1, limit + 1), (65, 4096)):
        with pytest.raises(ValueError, match="bounds"):
            prepare(np.zeros((b, n, 3), dtype=dt), None, mode, max_sites=limit)


def test_empty_sphere_certificates_reject_inverted_claims_and_ties():
    p = np.array(
        [[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2], [0.25, 0.25, 0.25]], dtype="f8"
    )
    w = np.zeros(len(p))
    expected = canonical(cpu(p, w)[0])
    wrong = np.array([[0, 1, 2, 3]], dtype="i4")
    proof = certify(p, w, expected, wrong)
    assert proof["tests"] == 4
    assert proof["rejected"] == [[0, 1, 2, 3, 4]]
    with pytest.raises(ValueError, match="nonempty"):
        certify(p, w, wrong, np.empty((0, 4), dtype="i4"))
    p[-1] = 2
    with pytest.raises(ValueError, match="tie"):
        certify(p, w, wrong, np.empty((0, 4), dtype="i4"))


@pytest.mark.parametrize("dtype", ("f4", "f8"))
def test_cofactors_agree_with_independent_full_determinants(dtype):
    cloud = np.random.default_rng(13).normal(size=(20, 4)).astype(dtype)
    cloud[:, :3] += np.array([180, 680, 240], dtype=dtype)
    lifted = lift(cloud)
    coefs = coefficients(lifted[:4])
    for i, row in enumerate(lifted[4:], 4):
        det = sum(a * b for a, b in zip(row, coefs, strict=True))
        assert (1 if det < 0 else 2 if det > 0 else 3) == lifted_sign(
            cloud[[0, 1, 2, 3, i]]
        )


def test_recorded_shapes_and_launch_bounds():
    series = rows("hints")
    assert len(report.check(series, rows("hints_cpu"))) == 12
    for n in (1023, 2048, 7232, 36193):
        for pos in zip(*orders(n), strict=True):
            assert set(pos) == set(routes(n))
    for n in (1023, 1024, 2048, 2049, 7232, 36193, 40000):
        actual = sum(n <= 2048 or (q + 1) % 256 == 0 or q + 1 == n for q in range(4, n))
        assert report.inspections(n) == actual


@pytest.mark.parametrize(
    "field,reason",
    [
        ("cells", "recovery"),
        ("visits", "traversal"),
        ("timings", "timings"),
        ("reference", "CPU mismatch"),
        ("proof", "certificate"),
        ("missing", "candidate"),
    ],
)
def test_evidence_requires_full_inputs_and_all_routes(field, reason):
    series = rows("hints")
    r = next(r for r in series if r["bits"] == 64 and r["n"] == 36193)
    a = r["results"]["mixed"]["h32"]
    if field == "cells":
        a["cells"] -= 1
    elif field == "visits":
        a["checks"]["visited"] += 1
    elif field == "timings":
        a["total_ns"].pop()
    elif field == "reference":
        r["geometry"] = "changed"
    elif field == "proof":
        next(r for r in series if r["disputes"])["disputes"].clear()
    elif field == "missing":
        del r["results"]["double"]["h1"]
    with pytest.raises(ValueError, match=reason):
        report.check(series, rows("hints_cpu"))


def test_crossing_recovery_and_sanitizer_cases():
    primary = rows("hints")[0]
    for name, count in (("hints_controls", 6), ("hints_smoke", 3)):
        series = rows(name)
        assert len(series) == count
        assert len({(r["mode"], r["weighted"]) for r in series}) == count
        for r in series:
            assert r["programs"] == primary["programs"] and set(r["programs"]) == set(
                BUILDS
            )
            assert r["native"] == primary["native"]
            if name.endswith("smoke"):
                case = r["cases"]["smoke"]["results"]
                for k in WIDE:
                    assert case[k]["checks"]["hidden"] >= 1
                continue
            assert set(r["small"]) == set(routes(1023))
            for rec in r["small"].values():
                assert all(
                    rec["counts"][k]
                    for k in ("exact_tests", "device", "rejected", "recovered")
                )
            if r["weighted"] and r["mode"] != "single":
                for name in ("weight_guard", "removed"):
                    cases = r["cases"][name]["results"]
                    assert cases["star"]["device"] == 0
                    assert all(cases[k]["device"] == 3 for k in WIDE)
            cross = r["cases"]["crossing"]["results"]
            assert set(cross) == set(WIDE)
            if r["mode"] != "single":
                for k in WIDE:
                    assert (
                        cross[k]["device"] == 1
                        and cross[k]["checks"]["searches"] == 1021
                    )
