"""Replay the shortened CUDA rounds and exercise the compiled key on the host."""

import ctypes as ct
import shutil
import subprocess
from itertools import combinations
from pathlib import Path

import pytest

from benchmarks.device.balance_bench import WIDTH
from benchmarks.device.chunk_report import references
from benchmarks.device.collect_bench import comparison, groups, schedule
from benchmarks.device.fetch_report import checks, matched
from benchmarks.device.resident_report import rows
from benchmarks.device.round_report import (
    BUILDS,
    failures,
    interleaved,
    report,
    screens,
)


@pytest.fixture(scope="module")
def vote(tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("optional host replay of the device vote")
    out = tmp_path_factory.mktemp("vote") / "key.so"
    # Execute the actual integer function without requiring a CUDA runtime.
    source = """
#include <algorithm>
using std::min;
using std::max;
using Hint = unsigned long long;
constexpr unsigned max_sites = 40000, far_site = 65535;
#define __device__
#include "cell_vote.cuh"
extern "C" Hint key(unsigned a, unsigned b, unsigned i, unsigned stamp) {
    return cell_vote(a,b,i,Hint(stamp)*pair_count);
}
"""
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-shared",
            "-I",
            str(Path(__file__).parent),
            "-x",
            "c++",
            "-",
            "-o",
            str(out),
        ],
        input=source,
        text=True,
        check=True,
    )
    key = ct.CDLL(str(out)).key
    key.argtypes = [ct.c_uint] * 4
    key.restype = ct.c_ulonglong
    return key


@pytest.mark.parametrize("vertex", [0, 1, 15, 32767, 39998, 39999])
def test_original_face_priority_and_cell_identity(vote, vertex):
    ids = set(range(24)) | {127, 128, 255, 256, 32767, 32768, 39998, 39999, 65535}
    faces = list(combinations(sorted(ids - {vertex}), 2))
    faces.sort(key=lambda edge: sorted((*edge, vertex), reverse=True))
    previous = -1
    for stamp in (4, 31, 32, 4096, 8192, 39998, 39999):
        for a, b in faces:
            first = vote(a, b, 0, stamp)
            last = vote(b, a, 479999, stamp)
            assert first == vote(b, a, 0, stamp)
            assert previous < first <= last < 2**64
            assert first & ((1 << 19) - 1) == 0
            assert last - first == 479999
            previous = last


def test_pair_rank_has_no_gaps_at_row_boundaries(vote):
    # Every valid high endpoint, then the exterior sentinel.
    previous = vote(0, 1, 479999, 0)
    for i in range(2, 40001):
        hi = i if i < 40000 else 65535
        first = vote(0, hi, 0, 0)
        assert (first >> 19) == (previous >> 19) + 1
        previous = vote(i - 1, hi, 479999, 0)
    assert (previous >> 19) + 1 == (vote(0, 1, 0, 1) >> 19)


def test_resume_and_host_work():
    for width in WIDTH.values():
        ids = groups(width, compact=True)
        assert list(map(len, ids)) == [1, 1, 1, 6 * width + 1, 6 * width - 1, 1, 1, 1]
        path = [0] + [i for group in ids for i in group]
        assert min(path) == 0 and max(path) == 4 * width
        assert all(abs(a - b) == 1 for a, b in zip(path, path[1:]))
    routes = comparison(BUILDS)
    for rev in (True, False):
        order = list(schedule(rev, routes))
        for i in range(4):
            assert set(order[i::4]) == set(routes)


def test_abort_survivors():
    (bad,) = rows("round_aborts")
    (one,) = rows("round_one")
    failures(bad, one, bad["native"], {})
    bad["cases"][0]["survivors"][-1][-1] = "0" * 64
    with pytest.raises(ValueError, match="surviving"):
        failures(bad, one, bad["native"], {})


def test_reject_incomplete_round_audit():
    data = rows("round_checks")
    data[0]["results"]["mixed"]["round"]["schedule"]["pairs"] += 1
    with pytest.raises(ValueError, match="admission"):
        checks(data, {}, builds=BUILDS, repeats=1)


def test_interleaved_changes():
    refs = references(rows("chunk_inputs"))
    records = rows("round_interleaved")
    with pytest.raises(ValueError, match="missing"):
        interleaved(records[:-1], refs, {})
    r = records[0]
    trial = next(t for t in r["trials"] if t["variant"] == "sustained_round")
    call = trial["calls"][3]
    assert call["host"] > 0
    for obj, k, v, message in (
        (r["programs"], "round", r["programs"]["fetch"], "identical"),
        (trial, "variant", "other", "route"),
        (trial, "device", 0, "allocation"),
        (call, "overlap_worker_ns", 0, "overlap"),
        (call, "geometry", "0" * 64, "geometry"),
        (call, "host", 0, "scheduling"),
    ):
        old, obj[k] = obj[k], v
        with pytest.raises(ValueError, match=message):
            interleaved(records, refs, {})
        obj[k] = old


def test_rotations_and_retry_counts():
    refs = references(rows("chunk_inputs"))
    pilot = rows("round_screen")
    pilot[0]["reverse"] = True
    with pytest.raises(ValueError, match="order"):
        screens(pilot, refs)
    records = rows("round_calls")
    trial = next(t for t in records[0]["trials"] if t["variant"] == "round")
    trial["counters"][0][2] += 1
    with pytest.raises(ValueError, match="counts|retries"):
        matched(records, refs, {}, builds=BUILDS)


def test_round_tables(capsys):
    report()
    assert len(capsys.readouterr().out.splitlines()) == 23
