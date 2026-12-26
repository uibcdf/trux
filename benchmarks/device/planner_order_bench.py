"""Compare two T-Rux host planner images on saved and synthetic seed frames."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from benchmarks.device.scatter import order

SIZES = (4, 5, 6, 7, 9, 31, 32, 33, 100, 1024, 8193, 16401, 39999, 40000)
TIMED = (1024, 8193, 16401, 40000)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def planner(path):
    call = ctypes.CDLL(str(path.resolve(strict=True))).trx_plan
    call.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    call.restype = ctypes.c_bool
    return call


def buffers(frames, dtype, functions):
    prepared = []
    for frame in frames:
        seed = np.require(frame, dtype=dtype, requirements=["C", "A"])
        if seed.ndim != 2 or seed.shape[1] != 3 or not 4 <= len(seed) <= 40000:
            raise ValueError("Expected a seed with 4 to 40,000 XYZ rows")
        if not np.isfinite(seed).all():
            raise ValueError("Expected finite XYZ coordinates")
        output = np.zeros(len(seed), dtype="u2")
        args = seed.ctypes.data, len(seed), 8 * seed.itemsize, output.ctypes.data
        expected = order(seed, "rotate").astype("u2")
        for call in functions:
            if not call(*args):
                raise RuntimeError("Planner refused a reference seed")
            np.testing.assert_array_equal(output, expected, strict=True)
        prepared.append((seed, output, args))
    return prepared


def times(functions, prepared):
    timings = [[], []]
    passes = max(1, 250 // len(prepared))
    for repeat in range(9):
        order = (0, 1) if repeat % 2 == 0 else (1, 0)
        for arm in order:
            call = functions[arm]
            start = perf_counter_ns()
            for _ in range(passes):
                for _, _, args in prepared:
                    call(*args)
            ns = (perf_counter_ns() - start) / (passes * len(prepared))
            timings[arm].append(ns)
    return timings


def compare(control, candidate, trajectories):
    libs = [control, candidate]
    functions = [planner(path) for path in libs]
    rng = np.random.default_rng(286157)
    fixtures = []
    for path in trajectories:
        with np.load(path) as saved:
            fixtures.append((path.stem, saved["coordinates"], True))
    fixtures.extend(
        (f"random-{n}", rng.normal(size=(1, n, 3)), n in TIMED) for n in SIZES
    )
    fixtures.append(("ties", rng.integers(-2, 3, size=(1, 3001, 3)), False))
    records = []
    for name, coordinates, timed in fixtures:
        for dtype in ("f4", "f8"):
            prepared = buffers(coordinates, dtype, functions)
            if timed:
                result = times(functions, prepared)
                records.append(
                    dict(
                        case=name,
                        dtype=dtype,
                        frames=len(coordinates),
                        sites=coordinates.shape[1],
                        ns=result,
                        medians_ns=list(map(median, result)),
                    )
                )
    return dict(
        libraries=list(map(sha, libs)),
        trajectory_inputs={path.stem: sha(path) for path in trajectories},
        checked_frames=2 * sum(len(frames) for _, frames, _ in fixtures),
        results=records,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("trajectories", nargs="+", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(compare(args.control, args.candidate, args.trajectories), indent=2)
    )
