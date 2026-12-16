"""Compare two source builds on complete, identical single-core output requests."""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import tetrarex as trx
from profiles import buffers, validate
from topology import canonical, digest, verify

PROFILES = ("minimal", "connectivity", "topology", "regular", "interpolation", "custom")


def load_baseline(package):
    spec = importlib.util.spec_from_file_location("baseline", package / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def measure(builds, points, radii, profile, rounds):
    weighted = profile == "regular"
    p = points if weighted else points * 0.1
    w = (radii + 1.4) ** 2 if weighted else None
    outputs = (
        ["simplices", "neighbors", "boundary_faces"] if profile == "custom" else None
    )
    queries = None
    if profile == "interpolation":
        rng = np.random.default_rng(219)
        queries = p[rng.integers(len(p), size=(256, 4))].mean(axis=1)
    times = {name: [] for name in builds}
    cpu_times = {name: [] for name in builds}
    expected = None
    for r in range(-1, rounds):
        for name in builds if r % 2 == 0 else reversed(builds):
            api = builds[name]
            cpu_start = process_time_ns()
            start = perf_counter_ns()
            result = api.triangulate(
                p, profile=profile, weights=w, outputs=outputs, threads=1
            )
            elapsed = perf_counter_ns() - start
            cpu_elapsed = process_time_ns() - cpu_start
            if r >= 0:
                times[name].append(elapsed)
                cpu_times[name].append(cpu_elapsed)
            # Check locator behavior outside the constructor timer.
            observed = result.locate(queries) if queries is not None else result
            if expected is None:
                fields = tuple(x is not None for x in result)
                expected = tuple(buffers(observed))
                cells = result.simplices
                if queries is not None:
                    sha = None
                    retained = result.locator.nbytes
                elif profile == "topology":
                    sha = verify(result[:5])
                else:
                    sha = digest(canonical(cells).astype("<u8"))
                if weighted:
                    np.testing.assert_array_equal(cells, canonical(cells))
                    np.testing.assert_array_equal(
                        result.hidden, np.setdiff1d(np.arange(len(p)), cells)
                    )
            if fields != tuple(x is not None for x in result):
                raise AssertionError("request returned different fields")
            size = validate(observed, expected)
            if queries is not None:
                if result.locator.nbytes != retained:
                    raise AssertionError("locator size changed")
                size = retained
            del observed, result
    return dict(
        profile=profile,
        cells=None if cells is None else len(cells),
        canonical=sha,
        output=digest(*expected),
        queries=0 if queries is None else len(queries),
        payload_bytes=size,
        elapsed_ns=times,
        cpu_ns=cpu_times,
        median_ms={key: float(np.median(v) / 1e6) for key, v in times.items()},
        faster_pairs=int(np.sum(np.array(times["candidate"]) < times["baseline"])),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", type=Path, required=True, help="old tetrarex directory"
    )
    parser.add_argument("--angstrom-npz", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=PROFILES,
        default=["minimal", "topology", "regular"],
    )
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2:
        parser.error("choose a positive even number of rounds")
    builds = {"baseline": load_baseline(args.baseline), "candidate": trx}
    native = {
        k: hashlib.sha256(Path(v._native.__file__).read_bytes()).hexdigest()
        for k, v in builds.items()
    }
    if len(set(native.values())) != 2:
        raise ValueError("expected two distinct native builds")
    with np.load(args.angstrom_npz, allow_pickle=False) as data:
        p, r = (
            np.ascontiguousarray(data[k], dtype=np.float64) for k in ("points", "radii")
        )
    for profile in args.profiles:
        result = measure(builds, p, r, profile, args.rounds)
        print(
            json.dumps(
                dict(sites=len(p), input_angstrom=digest(p, r), native=native, **result)
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
