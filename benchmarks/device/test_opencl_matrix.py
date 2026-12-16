"""CPU checks for the OpenCL replay contracts and packet selection."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from benchmarks.device import opencl_matrix as matrix


def test_mixed_keeps_accepted_signs_and_retries_only_deferrals():
    # A conservative double pass could still decline a value accepted in FP32.
    double = np.array([1, 2, 0, 0], dtype="u1")
    probe = np.array([1, 0, 2, 0], dtype="u1")
    mixed = np.array([1, 2, 2, 0], dtype="u1")
    assert matrix.check_passes(double, probe, mixed, probe) == 1
    for bad in (double, probe, mixed[:3], np.array([1, 2, 2, 1])):
        with pytest.raises(ValueError, match="mixed decisions"):
            matrix.check_passes(double, probe, bad)
    with pytest.raises(ValueError, match="single"):
        matrix.check_passes(double, probe, mixed, mixed)


def test_select_one_geometry_still_requires_all_original_and_rounded_traces():
    rows = [
        dict(
            name=prefix + case,
            weighted=case.endswith("weighted"),
            bits=bits,
            query_column=0 if prefix == "first-" else 4,
        )
        for case in matrix.MOLECULES
        for prefix, bits in (("", 64), ("first-", 64), ("rounded-", 32))
    ]
    assert matrix.selected(rows, True, "QN-weighted") == rows[-3:]
    for wrong in (
        rows[:-1],
        rows + [rows[0]],
        rows[:-1] + [rows[0]],
        [dict(rows[0], bits=32), *rows[1:]],
    ):
        with pytest.raises(ValueError, match="incomplete or duplicate"):
            matrix.selected(wrong, True, "5CNA-plain")
    for key, value in (("query_column", 4), ("weighted", True)):
        with pytest.raises(ValueError, match="geometry or query slot"):
            matrix.selected([rows[0], rows[1] | {key: value}, *rows[2:]], True)


def test_single_opencl_source_has_no_fp64_dependency():
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("preprocessor check requires g++")
    source = subprocess.run(
        [
            compiler,
            "-E",
            "-P",
            "-x",
            "c++",
            "-D__OPENCL_C_VERSION__=120",
            "-DTRX_SINGLE",
            str(Path(__file__).with_name("power.h")),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "classify_single" in source
    assert "cl_khr_fp64" not in source and "double" not in source
    assert "typedef float TrxInput" in source
