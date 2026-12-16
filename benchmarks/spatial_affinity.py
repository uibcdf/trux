"""Rotate core affinity independently of call order for weighted spatial trials."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns

import numpy as np
import tetrarex as trx
from compare_outputs import load_baseline
from spatial import ROUTES, identify
from two_cpu import digest, read


def compare(packet, baseline, cpus):
    p, radii = packet
    weights = (radii + 1.4) ** 2
    names = ("prior", "serial", "spatial2", "spatial4")
    elapsed = {key: [] for key in names}
    cpu = {key: [] for key in names}
    reference = None
    for i in range(-1, 16):
        # Each core heads the allocation once for each call order.
        j, k = divmod(max(0, i), 4)
        binding = cpus[k:] + cpus[:k]
        for name in names[j:] + names[:j]:
            mode, n = ROUTES[name]
            api = baseline if name == "prior" else trx
            os.sched_setaffinity(0, binding[:n])
            before = process_time_ns()
            start = perf_counter_ns()
            mesh = api.triangulate(p, weights=weights, execution=mode, threads=n)
            duration = perf_counter_ns() - start
            used = process_time_ns() - before
            if i >= 0:
                elapsed[name].append(duration)
                cpu[name].append(used)
            current = (mesh.simplices, mesh.hidden)
            if reference is None:
                reference = current
            for a, b in zip(current, reference, strict=True):
                np.testing.assert_array_equal(a, b, strict=True)
            del a, b, current, mesh
    return dict(
        sites=len(p),
        profile="regular",
        cpus=cpus,
        native=dict(current=identify(trx), prior=identify(baseline)),
        input_angstrom=digest(p, radii),
        output=digest(*reference),
        elapsed_ns=elapsed,
        cpu_ns=cpu,
        median_ms={k: median(v) / 1e6 for k, v in elapsed.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packets", type=Path, nargs="+")
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    old = load_baseline(args.baseline)
    cores = tuple(sorted(os.sched_getaffinity(0)))
    if len(cores) != 4 or identify(trx) == identify(old):
        parser.error("use four distinct cores and two different builds")
    try:
        for path in args.packets:
            print(json.dumps(compare(read(path), old, cores)), flush=True)
    finally:
        os.sched_setaffinity(0, cores)
