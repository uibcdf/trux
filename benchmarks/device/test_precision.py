"""Exercise the experimental mixed filter without a GPU or accelerator SDK."""

import ctypes
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from benchmarks.device import packets, rounding, verify


@pytest.fixture(scope="module", params=["-O0", "-O3"])
def classify(tmp_path_factory, request):
    compiler = shutil.which("g++")
    if not compiler or not sys.platform.startswith("linux"):
        pytest.skip("host check requires Linux and g++")
    dest = tmp_path_factory.mktemp("host_filter")
    src = dest / "wrapper.cpp"
    src.write_text(
        """
#include <cfenv>
#include "power.h"
namespace narrow {
#define TRX_NARROW
#include "power.h"
}
extern "C" unsigned decide(const double *p, unsigned weighted) {
    unsigned ids[] = {0,1,2,3,4};
    std::feclearexcept(FE_ALL_EXCEPT);
    unsigned pair = narrow::trx_power(p, ids, weighted) * 4u + trx_power(p, ids, weighted);
    if (std::fetestexcept(FE_INVALID | FE_OVERFLOW)) return 255;
    return pair;
}
"""
    )
    lib = dest / "filter.so"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            request.param,
            "-ffp-contract=off",
            "-fPIC",
            "-shared",
            "-I",
            str(Path(__file__).parent),
            str(src),
            "-o",
            str(lib),
        ],
        check=True,
    )
    decide = ctypes.CDLL(str(lib)).decide
    decide.argtypes = [
        np.ctypeslib.ndpointer(np.float64, shape=(5, 4), flags="C_CONTIGUOUS"),
        ctypes.c_uint,
    ]
    decide.restype = ctypes.c_uint
    return lambda p, w: divmod(decide(np.ascontiguousarray(p), w), 4)


def standard():
    p = np.zeros((5, 4))
    p[1:4, :3] = np.eye(3)
    p[4, :3] = 1
    return p


def test_input_rounding_can_reverse_a_conflict(classify):
    p = standard()
    p[4, 2] += 2.0**-27
    p[4, 3] = 2.0**-28
    rounded = p.astype("f4").astype("f8")
    assert rounding.witnesses([[0, 1, 2, 3]], [[0, 1, 2, 4]], p, rounded) == [
        dict(ids=[0, 1, 2, 3, 4], original=2, rounded=1)
    ]
    assert classify(p, True) == (0, 2)
    assert classify(rounded, True) == (0, 1)


@pytest.mark.parametrize("weighted", [False, True])
def test_stress_signs(classify, weighted):
    points = packets.adversarial(weighted).reshape(-1, 5, 4)
    for row in points:
        for p in [row, row[[0, 2, 1, 3, 4]]]:
            sign = verify.lifted_sign(p)
            fast, full = classify(p, weighted)
            assert fast == 0 or fast == sign
            assert full == 0 or full == sign
            if sign == 3:
                assert fast == full == 0


@pytest.mark.parametrize("exponent", [-99, -11, -10, 0, 10, 11, 99])
def test_scale_guards(classify, exponent):
    p = standard()
    p[4, 2] = 2
    p *= 2.0 ** (exponent - 1)
    assert classify(p, False) == (2 if -10 <= exponent <= 10 else 0, 2)


def test_translate_before_cast_and_weight_guard(classify):
    p = standard()
    p[4, 2] = 2
    p[:, :3] += 2.0**32
    assert np.unique(p[:, :3].astype("f4")).size == 1
    assert classify(p, False) == (2, 2)
    p[4, 3] = 2.0**21
    assert classify(p, True) == (0, 1)
