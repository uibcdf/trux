"""Pair two insertion block widths on identical binary64 batches."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import trux as trx

from .resident import Device, cpu, molecular, signature, unpack


def compare(libraries, path, weighted, batch, n, repeats):
    devices = [Device(lib) for lib in libraries]
    x, y = molecular(path, weighted, batch, n)
    ref = [cpu(t, None if y is None else y[i]) for i, t in enumerate(x)]
    expected = signature(x, ref, reference=True, weights=y)
    timings = {}
    trials = [(i, mode) for i in range(len(devices)) for mode in ("double", "mixed")]
    for turn in range(repeats + 1):
        for i, mode in trials:
            t0 = perf_counter_ns()
            meta, out = devices[i].submit(x, y, mode, 16)
            results = unpack(x, y, meta, out)
            elapsed = perf_counter_ns() - t0
            if np.any(meta[:-1:5]) or signature(x, results) != expected:
                raise ValueError("expected complete on-device meshes")
            retries = int(meta[4:-1:5].sum())
            row = timings.setdefault(mode, dict(retries=retries, total_ns=[[], []]))
            if row["retries"] != retries:
                raise ValueError("different retry counts")
            if turn:
                row["total_ns"][i].append(elapsed)
            del results, meta, out
        trials.reverse()
    return dict(
        input=path.name,
        weighted=weighted,
        batch=batch,
        n=n,
        geometry=expected,
        native=trx.provider_info().native_sha256,
        programs=[hashlib.sha256(lib.read_bytes()).hexdigest() for lib in libraries],
        timings=timings,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("libraries", type=Path, nargs=2)
    parser.add_argument("input", type=Path)
    parser.add_argument("--repeats", type=int, default=6, choices=range(1, 33))
    args = parser.parse_args()
    if args.libraries[0].read_bytes() == args.libraries[1].read_bytes():
        parser.error("expected distinct builds")
    for weighted in (False, True):
        for b, n in ((1, 128), (128, 128), (64, 512)):
            print(
                json.dumps(
                    compare(args.libraries, args.input, weighted, b, n, args.repeats)
                ),
                flush=True,
            )
