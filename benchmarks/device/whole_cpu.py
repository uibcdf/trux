"""Time the six CPU schedules on the same ordered sites as cooperative CUDA."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import trux as trx

from .hint_reference import reference
from .resident import OUTPUTS, molecular, signature
from .whole import orders

SCHEDULES = (
    ("cpu", 1),
    ("cpu", 2),
    ("cpu", 4),
    ("cpu_dual", 2),
    ("cpu_spatial", 2),
    ("cpu_spatial", 4),
)


def measure(p, w, expected, cores):
    single = p[0]
    weights = None if w is None else w[0]
    times = {f"{route}{k}": [] for route, k in SCHEDULES}
    for index, order in enumerate((SCHEDULES, *orders(SCHEDULES))):
        start = index % len(cores)
        for route, k in order:
            os.sched_setaffinity(0, (cores[start:] + cores[:start])[:k])
            t = perf_counter_ns()
            mesh = trx.triangulate(
                single, weights=weights, outputs=OUTPUTS, execution=route, threads=k
            )
            elapsed = perf_counter_ns() - t
            if signature(p, [(mesh.simplices, mesh.hidden)]) != expected:
                raise ValueError("CPU output changed")
            if index:
                times[f"{route}{k}"].append(elapsed)
            del mesh
    return times


def run(args):
    cores = sorted(os.sched_getaffinity(0))
    if len(cores) != 4:
        raise ValueError("pin to four available physical cores")
    for path in args.inputs:
        with np.load(path, allow_pickle=False) as packet:
            n = len(packet["points"])
        for weighted in (False, True):
            p, w = molecular(path, weighted, 1, n)
            ref, expected, disputes = reference(p, w)
            raw = p.tobytes() + (b"" if w is None else w.tobytes())
            try:
                times = measure(p, w, expected, cores)
            finally:
                os.sched_setaffinity(0, cores)
            print(
                json.dumps(
                    dict(
                        input=path.name,
                        n=n,
                        weighted=weighted,
                        cores=cores,
                        native=trx.provider_info().native_sha256,
                        input_digest=hashlib.sha256(raw).hexdigest(),
                        geometry=expected,
                        cells=len(ref[0][0]),
                        hidden=len(ref[0][1]),
                        disputes=disputes,
                        ns=times,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    run(parser.parse_args())
