"""Cross-check cooperative row sizing, tails and recovery for all arithmetics."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import trux as trx

from .exclusion import execute
from .grid_controls import data, failed_batch, partition, replay
from .hint_reference import reference
from .local_report import check_counts
from .resident import MODES
from .trajectory import broadcast
from .waves import check_schedule, drain
from .whole import load

BUILDS = ("overlay", "b4", "b5")
STEPS = (4233, 257, 65)


def large(devices, mode, weighted):
    # Seven rows exercise both phases and the final partial launch.
    n = STEPS[0]
    rng = np.random.default_rng(193904)
    dtype = "f4" if mode == "single" else "f8"
    p = rng.uniform(-5, 5, (7, n, 3)).astype(dtype)
    w = rng.uniform(-0.01, 0.01, n).astype(dtype) if weighted else None
    weights = broadcast(p, w)
    _, digest, disputes = reference(p, weights)
    if disputes:
        raise ValueError("unexpected reference disagreement")
    trials = {}
    for name in BUILDS:
        audit = devices["audit_" + name]
        drain(audit)
        records = []
        for step in STEPS:
            _, status = execute(devices[name], p, weights, mode, step, digest)
            _, other = execute(audit, p, weights, mode, step, digest)
            np.testing.assert_array_equal(status, other)
            counts, searches = drain(audit)
            if mode != "single":
                if status[:, 0].any() or counts["pairs"] != counts["excluded"]:
                    raise ValueError("recovery or incomplete audit")
                check_schedule("b128", counts, n, frames=len(p))
                check_counts(searches, counts["proposals"] + 28 * len(p))
            records.append(
                dict(
                    step=step,
                    status=status.tolist(),
                    schedule=counts,
                    searches=searches,
                )
            )
        trials[name] = records
    return dict(geometry=digest, trials=trials)


def run(directory):
    gpu, hashes = load(directory, [*BUILDS, *("audit_" + k for k in BUILDS)])
    for weighted, mode in product((False, True), MODES):
        x, w = data(mode, weighted, False)
        _, expected, disputes = reference(x, broadcast(x, w))
        if disputes:
            raise ValueError("unexpected reference disagreement")
        results = {}
        for name in BUILDS:
            trials = []
            for buffers, cache, step in product(range(3), (False, True), (7, 131)):
                flags = replay(
                    gpu[name].path, mode, x, w, expected, buffers, cache, step, frames=7
                )
                trials.append(
                    dict(buffers=buffers, cache=cache, step=step, status=flags)
                )
            results[name] = dict(
                trials=trials,
                drained=failed_batch(gpu[name].path, mode, x),
                small=partition(gpu["audit_" + name].path, mode, weighted),
            )
        print(
            json.dumps(
                dict(
                    native=trx.provider_info().native_sha256,
                    programs=hashes,
                    mode=mode,
                    weighted=weighted,
                    geometry=expected,
                    results=results,
                    large=large(gpu, mode, weighted),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory)
