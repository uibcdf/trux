"""Offline checks for the private certificate experiment."""

import json
from pathlib import Path

import pytest

from benchmarks.device import prepare_certificate, report_certificate


def test_preparation_refuses_unknown_consumer_before_writing(tmp_path):
    src = tmp_path / "rust/src"
    src.mkdir(parents=True)
    (src / "regular_mesh_certificate.rs").write_text("another revision")
    output = tmp_path / "instrumented"
    with pytest.raises(ValueError, match="different OpenCASTp certificate"):
        prepare_certificate.prepare(tmp_path, output)
    assert not output.exists()


def test_cpu_driver_has_no_device_link():
    driver = Path(__file__).with_name("certificate.rs").read_text()
    cpu = prepare_certificate.cpu_only(driver)
    assert 'extern "C"' not in cpu and "unsafe" not in cpu
    assert 'panic!("device call in CPU-only run")' in cpu
    assert "same(prior, &output)" in cpu


def test_first_release_belongs_to_first_in_each_pair(tmp_path):
    calls = [{"workers": 1, "setup_ns": 1}]
    for idx, order in enumerate((("reference", "direct"), ("direct", "reference"))):
        for engine in order:
            calls.append(
                dict(
                    frame=f"QN-{idx}",
                    engine=engine,
                    round=0,
                    total_ns=20,
                    faces_ns=4,
                    device_ns=0,
                    interior=2,
                    deferred=0,
                    release_ns=1,
                )
            )
        calls.append({"first_release_ns": 10})
    calls.extend([{"controls": 54, "calls": 0, "deferred": 0}, {"close_ns": 1}])
    log = tmp_path / "certificate_test.jsonl"
    log.write_text("\n".join(map(json.dumps, calls)))
    a, b = report_certificate.read(
        tmp_path, "test", 1, {"QN-0", "QN-1"}, 1, standalone=True
    )
    assert [
        g[engine]["wall_ns"] for g in (a, b) for engine in ("reference", "direct")
    ] == [30, 21, 21, 30]
    log.write_text("\n".join(map(json.dumps, calls + [calls[-1]])))
    with pytest.raises(AssertionError):
        report_certificate.read(
            tmp_path, "test", 1, {"QN-0", "QN-1"}, 1, standalone=True
        )
