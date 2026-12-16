"""Compare complete single-mesh requests across CPU schedules on Linux."""

import argparse
import hashlib
import json
import os
import resource
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns

import numpy as np
import tetrarex as trx
from compare_outputs import load_baseline
from profiles import buffers
from topology import canonical, digest, verify
from two_cpu import read

ROUTES = {
    "prior": ("cpu", 1),
    "serial": ("cpu", 1),
    "general2": ("cpu", 2),
    "dual": ("cpu_dual", 2),
    "general4": ("cpu", 4),
    "spatial2": ("cpu_spatial", 2),
    "spatial4": ("cpu_spatial", 4),
}
PROFILES = ("minimal", "connectivity", "regular", "topology")


def identify(api):
    return hashlib.sha256(Path(api._native.__file__).read_bytes()).hexdigest()


def check(result, profile, points):
    rows = result.simplices
    if profile == "regular":
        np.testing.assert_array_equal(rows, canonical(rows), strict=True)
        np.testing.assert_array_equal(
            result.hidden, np.setdiff1d(np.arange(len(points)), rows)
        )
    else:
        if np.any(np.linalg.det(points[rows[:, 1:]] - points[rows[:, :1]]) <= 0):
            raise AssertionError("nonpositive orientation")
        if profile in ("connectivity", "topology"):
            return verify(result[:5])
    return digest(canonical(rows).astype("<u8"))


def measure(packet, profile, old, cpus, peak):
    p, r = packet
    weights = (r + 1.4) ** 2 if profile == "regular" else None
    points = p if weights is not None else p * 0.1
    names = (peak,) if peak else tuple(ROUTES)
    native = dict(current=identify(trx))
    if old:
        native["prior"] = identify(old)
        if native["current"] == native["prior"]:
            raise ValueError("expected different builds")
    record = dict(
        sites=len(p),
        profile=profile,
        cpus=cpus,
        native=native,
        input_angstrom=digest(p, r),
    )
    elapsed = {key: [] for key in names}
    used = {key: [] for key in names}
    released = {key: [] for key in names}
    outputs = {}
    expected = None
    certified = set()
    # One untimed round, then every method in every position once.
    for i in range(-1, 0 if peak else len(names)):
        offset = max(i, 0) * 3 % len(names)
        for name in names[offset:] + names[:offset]:
            mode, n = ROUTES[name]
            api = old if name == "prior" else trx
            os.sched_setaffinity(0, cpus[:n])
            cpu = process_time_ns()
            t = perf_counter_ns()
            result = api.triangulate(
                points, weights=weights, profile=profile, execution=mode, threads=n
            )
            wall = perf_counter_ns() - t
            cpu = process_time_ns() - cpu
            if peak:
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            sha = digest(*buffers(result))
            if outputs.setdefault(name, sha) != sha:
                raise AssertionError(f"unstable output on {name}")
            if i < 0:
                if mode != "cpu_spatial" and not peak and sha != outputs["prior"]:
                    raise AssertionError(f"changed serial ordering on {name}")
                if sha not in certified:
                    value = check(result, profile, points)
                    if expected is None:
                        expected = value
                    if value != expected:
                        raise AssertionError(f"different geometry on {name}")
                    certified.add(sha)
            t = perf_counter_ns()
            del result
            close = perf_counter_ns() - t
            if i >= 0:
                elapsed[name].append(wall)
                used[name].append(cpu)
                released[name].append(close)
    record.update(output=outputs, canonical=expected)
    if peak:
        return dict(record, route=peak, peak_kib=rss)
    return dict(
        record,
        elapsed_ns=elapsed,
        cpu_ns=used,
        release_ns=released,
        median_ms={k: median(v) / 1e6 for k, v in elapsed.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument(
        "--baseline", type=Path, help="previous tetrarex package directory"
    )
    parser.add_argument("--profiles", choices=PROFILES, nargs="+", default=["regular"])
    parser.add_argument("--peak", choices=tuple(ROUTES))
    args = parser.parse_args()
    cores = tuple(sorted(os.sched_getaffinity(0)))
    if len(cores) != 4:
        parser.error("select four available physical cores with taskset")
    if args.peak and len(args.profiles) != 1:
        parser.error("one peak sample per fresh process")
    previous = None
    if not args.peak or args.peak == "prior":
        if args.baseline is None:
            parser.error("supply --baseline")
        previous = load_baseline(args.baseline)
    inputs = read(args.packet)
    try:
        for profile in args.profiles:
            print(
                json.dumps(measure(inputs, profile, previous, cores, args.peak)),
                flush=True,
            )
    finally:
        os.sched_setaffinity(0, cores)
