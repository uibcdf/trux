"""Force exhaustive visits on a mesh larger than the block's mark table."""

import argparse
import json
from pathlib import Path

import numpy as np
import trux as trx

from .exclusion import execute
from .hint_reference import reference
from .waves import check_schedule, drain
from .whole import load

BUILDS = ("w128", "overlay")


def challenge():
    # The final site's eight nearest predecessors are hidden. Each
    # occupies a different candidate lane. All arrive before the query.
    rng = np.random.default_rng(290625)
    points = rng.uniform(-2, 2, (1, 521, 3))
    points[:, -9:] *= 0.001
    weights = np.zeros((1, 521))
    weights[:, -9:-1] = -32
    return points, weights


def compare(devices, points, weights, digest, mode):
    n = points.shape[1]
    results = []
    for name in BUILDS:
        _, status = execute(devices[name], points, weights, mode, 1, digest)
        audit = devices["audit_" + name]
        _, other = execute(audit, points, weights, mode, 1, digest)
        np.testing.assert_array_equal(status, other)
        if status[0, 0]:
            raise ValueError("unexpected recovery in a full scan")
        schedule, searches = drain(audit)
        check_schedule("b128", schedule, n)
        results.append(
            dict(
                geometry=digest,
                status=status.tolist(),
                schedule=schedule,
                searches=searches,
            )
        )
    if results[0] != results[1]:
        raise ValueError("scan or recovery changed")
    return results[0]


def check_scans(records):
    before, hidden, visible = (r["searches"] for r in records)
    for a, b, miss in ((before, hidden, True), (hidden, visible, False)):
        active = b["active"] - a["active"]
        if (
            active <= 2048
            or b["searches"] != a["searches"] + 1
            or b["scans"] != a["scans"] + 1
            or b["visited"] != a["visited"] + active
            or b["hidden"] != a["hidden"] + int(miss)
            or (b["conflicts"] == a["conflicts"]) != miss
        ):
            raise ValueError("missing exhaustive query")


def run(directory):
    gpu, hashes = load(directory, [*BUILDS, *("audit_" + k for k in BUILDS)])
    p, w = challenge()
    trials = {mode: [] for mode in ("double", "mixed")}
    for n in (519, 520, 521):
        x, y = p[:, :n], w[:, :n]
        ref, digest, disputes = reference(x, y)
        if disputes or ref[0][1].tolist() != list(range(512, min(n, 520))):
            raise ValueError("incorrect hidden sites")
        for mode, records in trials.items():
            records.append(compare(gpu, x, y, digest, mode))
    for mode, records in trials.items():
        check_scans(records)
        print(
            json.dumps(
                dict(
                    programs=hashes,
                    native=trx.provider_info().native_sha256,
                    mode=mode,
                    records=records,
                )
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    run(args.directory)
