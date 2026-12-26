"""Check stable device schedules against NumPy without changing input arrays."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from benchmarks.device.chunk_report import references
from benchmarks.device.finish_report import replay
from benchmarks.device.planner_report import PASSES, check_host, check_live, report
from benchmarks.device.resident_report import rows
from benchmarks.device.scatter import NativePlan, plan


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    compiler = shutil.which("rustc")
    if not compiler:
        pytest.skip("private host planner needs Rust")
    library = tmp_path_factory.mktemp("planner") / "planner.so"
    subprocess.run(
        [
            compiler,
            "--edition",
            "2024",
            "-Dwarnings",
            "-Copt-level=3",
            "-Coverflow-checks=yes",
            "--crate-type=cdylib",
            str(Path(__file__).with_name("planner.rs")),
            "-o",
            str(library),
        ],
        check=True,
    )
    return NativePlan(library)


def check(native, seed):
    frozen = seed.copy()
    seed.flags.writeable = False
    ids = native(seed)
    np.testing.assert_array_equal(ids, plan(seed), strict=True)
    np.testing.assert_array_equal(seed, frozen, strict=True)
    np.testing.assert_array_equal(np.sort(ids), np.arange(len(seed)))
    assert ids.flags.owndata and ids.flags.c_contiguous


@pytest.mark.parametrize("dtype", ("f4", "f8"))
def test_padded_ranks_and_stability(native, dtype):
    rng = np.random.default_rng(73819)
    sizes = {4, 5, 7232, 36193, 40000}
    sizes.update(4 + (1 << b) + delta for b in range(16) for delta in (-1, 0, 1))
    for n in sorted(sizes):
        # A small integer grid produces equal Morton keys with different IDs.
        check(native, rng.integers(-8, 9, size=(n, 3)).astype(dtype))
    check(native, np.zeros((40000, 3), dtype=dtype))


@pytest.mark.parametrize("dtype", ("f4", "f8"))
def test_precision_boundaries(native, dtype):
    edges = np.linspace(0, 1, 1024, dtype=dtype)
    seed = np.column_stack((edges, np.roll(edges, 117), edges[::-1])).copy()
    seed[:4] = 2.0**100
    seed[4:6] = 0.0
    seed[6] = 1
    for direction in (-np.inf, np.inf):
        x = seed.copy()
        x[7:-1] = np.nextafter(x[7:-1], np.dtype(dtype).type(direction))
        x[np.abs(x) < 2.0**-100] = 0
        check(native, x)
    extremes = np.array(
        [-(2.0**100), -(2.0**-100), -0.0, 0.0, 2.0**-100, 2.0**100], dtype=dtype
    )
    check(native, np.random.default_rng(58).choice(extremes, size=(521, 3)))


def test_bad_buffers(native):
    unaligned = np.ndarray((7, 3), buffer=bytearray(169), offset=1, dtype="f8")
    x = np.ones((6, 3))
    for bad in (
        None,
        [],
        x[:3],
        x[::-1],
        x[None],
        x[:, :2],
        x.astype("i4"),
        unaligned,
        x * np.inf,
        x * np.nan,
        x * 2.0**101,
        x * 2.0**-101,
        np.ones((40001, 3)),
    ):
        for fn in (plan, native):
            with pytest.raises(ValueError):
                fn(bad)


def test_reject_relabelled_plan_or_missing_cost():
    refs = references(rows("chunk_inputs"))
    records = rows("planner")
    trial = records[0]["trials"][0]
    for field, wrong in (
        ("planner", "rust"),
        ("order_ns", 0),
        ("order_ns", trial["open_ns"]),
        ("device", trial["device"] + 1),
    ):
        saved, trial[field] = trial[field], wrong
        with pytest.raises(ValueError):
            replay(records, refs, {}, planner_passes=PASSES)
        trial[field] = saved


def test_reject_changed_seed_or_live_output():
    refs = references(rows("chunk_inputs"))
    host = rows("planner_host")
    host[0]["orders"][-1] = "0" * 64
    with pytest.raises(ValueError, match="hashes"):
        check_host(host, refs, {})
    live = rows("planner_live")
    live[0]["trials"][0]["counters"][0][2] += 1
    with pytest.raises(ValueError, match="counters"):
        check_live(live, refs, {})


def test_comparison_tables(capsys):
    report()
    assert len(capsys.readouterr().out.splitlines()) == 34
