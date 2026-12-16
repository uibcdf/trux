"""Compare both serial builds on each of two admitted Linux CPUs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import tetrarex as trx
from compare_outputs import load_baseline
from two_cpu import digest, outputs, read, validate


def compare(packet, old, cores, profile):
    p, r = packet
    weights = (r + 1.4) ** 2 if profile == "regular" else None
    points = p if weights is not None else p * 0.1
    routes = {
        f"{key}_{cpu}": (api, (cpu,), "cpu")
        for key, api in (("prior", old), ("serial", trx))
        for cpu in cores
    }
    routes["general"] = (trx, cores, "cpu")
    routes["dual"] = (trx, cores, "cpu_dual")
    names = tuple(routes)
    wall = {k: [] for k in names}
    cpu_time = {k: [] for k in names}
    reference = None
    for i in range(-1, 12):
        k = (i // 2) % 6
        order = names[k:] + names[:k]
        for name in order if i % 2 == 0 else order[::-1]:
            api, binding, mode = routes[name]
            # Set affinity before timing. Rust workers inherit the two-CPU
            # allocation for general and dedicated execution.
            os.sched_setaffinity(0, binding)
            begin = process_time_ns()
            start = perf_counter_ns()
            mesh = api.triangulate(
                points,
                weights=weights,
                profile=profile,
                execution=mode,
                threads=len(binding),
            )
            elapsed = perf_counter_ns() - start
            used = process_time_ns() - begin
            if i >= 0:
                wall[name].append(elapsed)
                cpu_time[name].append(used)
            if reference is None:
                reference = outputs(mesh, None)
            validate((outputs(mesh, None),), (reference,))
            del mesh
    return dict(
        profile=profile,
        sites=len(p),
        input_angstrom=digest(p, r),
        native={
            k: hashlib.sha256(Path(api._native.__file__).read_bytes()).hexdigest()
            for k, api in (("prior", old), ("current", trx))
        },
        output=digest(*reference),
        elapsed_ns=wall,
        cpu_ns=cpu_time,
        median_ms={k: float(np.median(v) / 1e6) for k, v in wall.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=["minimal", "topology", "regular"],
        default=["regular"],
    )
    args = parser.parse_args()
    cpus = tuple(sorted(os.sched_getaffinity(0)))
    if len(cpus) != 2:
        parser.error("start with exactly two CPUs in the process affinity mask")
    baseline = load_baseline(args.baseline)
    inputs = read(args.packet)
    try:
        for name in args.profiles:
            print(json.dumps(compare(inputs, baseline, cpus, name)), flush=True)
    finally:
        os.sched_setaffinity(0, cpus)
