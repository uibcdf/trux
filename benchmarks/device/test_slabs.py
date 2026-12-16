"""Host checks for experimental index capacity, coverage and recorded runs."""

from collections import Counter

import numpy as np
import pytest

from benchmarks.device import slab_report as report
from benchmarks.device import slabs
from benchmarks.device.resident import MODES, prepare
from benchmarks.device.resident_report import rows
from benchmarks.device.slab_controls import samples


@pytest.mark.parametrize("mode", MODES)
def test_extended_limit_reserves_the_last_ten_bit_value(mode):
    dtype = "f4" if mode == "single" else "f8"
    p = np.zeros((1, 1024, 3), dtype=dtype)
    for n in (513, 1023):
        with pytest.raises(ValueError, match="frame bounds"):
            prepare(p[:, :n], None, mode)
        assert prepare(p[:, :n], None, mode, max_sites=1023).shape == (1, n, 4)
    for limit in (1023, 1024):
        with pytest.raises(ValueError, match="frame bounds"):
            prepare(p, None, mode, max_sites=limit)


@pytest.mark.parametrize("mode", MODES)
def test_sites_straddle_shared_cuts_in_represented_precision(mode):
    groups = dict((k, (p, w)) for k, p, w in samples(True, mode))
    p, w = groups["cuts"]
    prepare(p, w, mode)
    for i in range(3):
        a = p[i, :, i]
        assert (a.min(), a.max()) == (2, 18)
        assert (a[4:11] > a[11:18]).all() and (a[4:11] < a[18:25]).all()
    assert groups["coordinate_guard"][0].max() > 1024
    assert groups["weight_guard"][1].max() > 2**20


def test_order_balances_positions_and_transitions():
    for column in zip(*slabs.ORDERS, strict=True):
        assert set(column) == set(slabs.LAYOUTS)
    pairs = Counter((a, b) for order in slabs.ORDERS for a, b in zip(order, order[1:]))
    assert len(pairs) == 12 and set(pairs.values()) == {1}


def test_complete_series_and_detection_of_lost_candidates():
    gpu, host, old = map(rows, ("slabs", "slabs_cpu", "exclusion"))
    report.check(gpu, host, old)
    assert len(list(report.table())) == 20
    counts = gpu[0]["results"]["mixed"]["checks"]["bitmap"]
    counts["pruned"] = counts["skipped"] + 1
    with pytest.raises(ValueError, match="lost candidate"):
        report.check(gpu, host, old)


def test_recorded_domain_guards_and_boundary_controls():
    controls = rows("slabs_controls")
    assert len(controls) == 6
    assert {(r["weighted"], r["mode"]) for r in controls} == {
        (w, m) for w in (True, False) for m in MODES
    }
    builds = rows("slabs")[0]["programs"]
    for r in controls:
        assert r["programs"] == builds
        assert (
            r["counts"]["device"]
            and r["counts"]["recovered"]
            and r["counts"]["rejected"]
        )
        for name, d in r["cases"].items():
            for counts in d["checks"].values():
                if name.endswith("guard"):
                    assert not counts["pruned"]
                elif name == "cuts" and r["mode"] != "single":
                    assert counts["pruned"] > 0


def test_drain_rejects_inconsistent_counters(monkeypatch):
    monkeypatch.setattr(slabs, "drain", lambda _: dict(kept=5, skipped=2))
    monkeypatch.setattr(slabs, "readback", lambda *args: [3])
    with pytest.raises(ValueError, match="lost a required cell"):
        slabs.audit_counts(None)


def test_weighted_cuts_exercise_newly_hidden_sites_before_resuming():
    from benchmarks.device.resident import cpu

    _, p, w = next(samples(True, "double"))

    # Frame zero loses a visible site, then receives two hidden sites.
    def hidden(n):
        return set(cpu(p[0, :n], w[0, :n])[1])

    assert 35 not in hidden(36) and 35 in hidden(37)
    assert {48, 56} <= hidden(57)
    for row in rows("slabs_controls"):
        if row["weighted"] and row["mode"] != "single":
            assert row["cases"]["cuts"]["device"] == len(p)
