"""Measure time to one or two usable meshes with the same two-CPU allocation."""

import argparse
import hashlib
import json
import resource
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import tetrarex as trx

PROFILES = ("minimal", "connectivity", "topology", "regular", "interpolation", "custom")
ROUTES = ("serial", "general", "pair", "dual")


def digest(*arrays):
    sha = hashlib.sha256()
    for array in arrays:
        sha.update(array)
    return sha.hexdigest()


def read(path):
    with np.load(path, allow_pickle=False) as d:
        return tuple(
            np.ascontiguousarray(d[k], dtype=float) for k in ("points", "radii")
        )


def outputs(mesh, queries):
    if queries is not None:
        return mesh.locate(queries)
    return tuple(
        array
        for item in mesh
        if item is not None
        for array in (item if isinstance(item, tuple) else (item,))
    )


def validate(current, reference):
    for actual, expected in zip(current, reference, strict=True):
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(a, b, strict=True)


def measure(inputs, profile, rounds, peak):
    weighted = profile == "regular"
    points = tuple(p if weighted else p * 0.1 for p, _ in inputs)
    weights = tuple((r + 1.4) ** 2 for _, r in inputs) if weighted else None
    selection = dict(profile=profile)
    if profile == "custom":
        selection["outputs"] = ["simplices", "neighbors", "boundary_faces"]
    queries = [None] * len(points)
    if profile == "interpolation":
        rng = np.random.default_rng(219)
        queries = [p[rng.integers(len(p), size=(256, 4))].mean(axis=1) for p in points]

    def successive(n, execution="cpu"):
        return tuple(
            trx.triangulate(
                p,
                weights=None if weights is None else weights[i],
                threads=n,
                execution=execution,
                **selection,
            )
            for i, p in enumerate(points)
        )

    calls = {
        "serial": lambda: successive(1),
        "general": lambda: successive(2),
    }
    if len(points) == 1:
        calls["dual"] = lambda: successive(2, "cpu_dual")
    else:
        calls["pair"] = lambda: trx.triangulate_pair(
            *points, weights=weights, **selection
        )
    routes = tuple(calls)
    times = {key: [] for key in calls}
    cpu = {key: [] for key in calls}
    ref = None
    for r in range(-1, rounds):
        # Each route occupies each position twice per six rounds.
        shift = (r // 2) % 3
        order = routes[shift:] + routes[:shift]
        if r < 0:
            order = (peak,) if peak else routes
        elif r % 2:
            order = order[::-1]
        for name in order:
            call = calls[name]
            begin = process_time_ns()
            start = perf_counter_ns()
            result = call()
            elapsed = perf_counter_ns() - start
            used = process_time_ns() - begin
            if peak:
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if r >= 0:
                times[name].append(elapsed)
                cpu[name].append(used)
            # Include the full scientific payload, or check the prepared
            # locators on the same queries outside the construction timer.
            arrays = tuple(outputs(m, q) for m, q in zip(result, queries, strict=True))
            if ref is None:
                ref = arrays
                fields = tuple(tuple(x is not None for x in m) for m in result)
            if fields != tuple(tuple(x is not None for x in m) for m in result):
                raise AssertionError("different fields")
            validate(arrays, ref)
            del arrays, result
    report = dict(
        profile=profile,
        sites=[len(p) for p in points],
        input_angstrom=[digest(p, r) for p, r in inputs],
        native=hashlib.sha256(Path(trx._native.__file__).read_bytes()).hexdigest(),
        output=[digest(*group) for group in ref],
    )
    if peak:
        return dict(report, route=peak, peak_kib=rss)
    return dict(
        report,
        elapsed_ns=times,
        cpu_ns=cpu,
        median_ms={k: float(np.median(v) / 1e6) for k, v in times.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "packets", type=Path, nargs="+", help="one or two prepared angstrom NPZ files"
    )
    parser.add_argument("--profiles", choices=PROFILES, nargs="+", default=["regular"])
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument(
        "--peak", choices=ROUTES, help="one Linux call in a fresh process"
    )
    args = parser.parse_args()
    if len(args.packets) not in (1, 2):
        parser.error("supply one packet for latency or two for throughput")
    if args.peak == ("pair" if len(args.packets) == 1 else "dual"):
        parser.error("peak route does not match packet count")
    if args.rounds < 6 or args.rounds % 6:
        parser.error("use a positive multiple of six rounds")
    if args.peak and len(args.profiles) != 1:
        parser.error("choose one profile for peak memory")
    inputs = tuple(read(path) for path in args.packets)
    for profile in args.profiles:
        report = measure(inputs, profile, 0 if args.peak else args.rounds, args.peak)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
