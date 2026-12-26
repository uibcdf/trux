"""Check caller and worker mask isolation on normal and failing chunks."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from benchmarks.device import sustain_bench
from benchmarks.device.chunk_report import CNA, QN, references
from benchmarks.device.placement_report import CASES, replay, report
from benchmarks.device.resident_report import rows
from benchmarks.device.sustain_bench import separate_service


@pytest.mark.parametrize("failure", ("caller", "worker", "device", None))
def test_placement_restores_pool_and_caller(monkeypatch, failure):
    from threading import local

    tls = local()
    original = {2, 4, 5, 6}

    def get(pid):
        mask = getattr(tls, "mask", original)
        return original if failure == "caller" and mask == {2} else mask.copy()

    def put(pid, mask):
        tls.mask = set(mask)

    def task():
        assert get(0) == {4, 5, 6}
        if failure == "worker":
            raise RuntimeError("worker")
        return 3

    def service(session, *args):
        assert get(0) == {2}
        assert session._pool.submit(task).result() == 3
        if failure == "device":
            raise RuntimeError("device")
        return ["mesh"], {"ns": 0}

    monkeypatch.setattr(os, "sched_getaffinity", get, raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", put, raising=False)
    monkeypatch.setattr(sustain_bench, "service", service)
    with ThreadPoolExecutor(max_workers=1) as pool:
        session = SimpleNamespace(_pool=pool)
        if failure:
            with pytest.raises(
                RuntimeError, match="affinity" if failure == "caller" else failure
            ):
                separate_service(session, "one", None, None, 4)
        else:
            result, stats = separate_service(session, "one", None, None, 4)
            assert result == ["mesh"] and stats["ns"] > 0
            assert stats["service_cpu"] == 2 and stats["worker_cpus"] == [4, 5, 6]
        assert session._pool is pool
        assert get(0) == original == pool.submit(get, 0).result()


def test_placement_rejects_smaller_mask(monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {1, 2, 3}, raising=False)
    with pytest.raises(ValueError, match="four available"):
        separate_service(None, "one", None, None, 4)


def test_fresh_and_archived_runs(tmp_path, capsys):
    report()
    expected = capsys.readouterr().out
    assert len(expected.splitlines()) == 12
    data = iter(rows("placement"))
    for name, *_ in CASES:
        for suffix in ("", "-r"):
            (tmp_path / f"{name}{suffix}.jsonl").write_text(json.dumps(next(data)))
    (tmp_path / "pc.jsonl").write_text(
        "\n".join(map(json.dumps, rows("placement_controls")))
    )
    refs = references(rows("chunk_inputs"))
    for name, n in (("cna", CNA), ("qn", QN)):
        (tmp_path / f"ref-{name}.jsonl").write_text(json.dumps(refs[n, True]))
    report(tmp_path)
    assert capsys.readouterr().out == expected


def test_reject_wrong_masks_or_placement():
    data, checks = rows("placement"), rows("placement_controls")
    with pytest.raises(ValueError, match="rotation"):
        replay(data[:-1], checks)
    row = data[0]
    mask = row["cpu_mask"]
    pair = {t["route"]: t["calls"][0] for t in row["trials"]}
    control, placed = pair["two"], pair["separate_two"]
    for entry, key, bad, match in (
        (row, "cpu_mask", mask[:-1], "CPU set"),
        (row, "cpu_mask", mask[::-1], "CPU set"),
        (data[1], "cpu_mask", mask[1:], "CPU set"),
        (checks[0], "route", "steady", "control"),
        (placed, "service_cpu", mask[1], "placement"),
        (placed, "worker_cpus", mask, "placement"),
        (placed, "host", 0, "scheduling"),
        (placed, "geometry", "", "geometry"),
        (control, "join_ns", control["ns"], "collection"),
    ):
        old, entry[key] = entry[key], bad
        with pytest.raises(ValueError, match=match):
            replay(data, checks)
        entry[key] = old
    control["service_cpu"] = mask[0]
    with pytest.raises(ValueError, match="placement"):
        replay(data, checks)
