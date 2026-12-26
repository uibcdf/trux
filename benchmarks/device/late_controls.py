"""Check the larger cooperative grid, clipped launches and aborted frames."""

import argparse
import json
from pathlib import Path

import numpy as np
import trux as trx

from .exclusion import execute
from .hint_reference import reference
from .resident import omitted, signature
from .waves import check_schedule, drain
from .whole import load

BUILDS = ("ridge", "w128")
SIZES = (4160, 4161, 4223, 4224, 4225)
STEPS = (4233, 127, 65)


def failures(device, p, w, mode, ref, *, start=4096, offset=64):
    n = p.shape[1]
    # In the second frame an upper-half block encounters an exact duplicate.
    # Only its siblings may publish cells.
    bad = p.copy()
    bad[1, start + offset] = bad[1, 0]
    meta, out = device.submit(bad, w, mode, n)
    states = meta[:-1].reshape(-1, 5)
    status = [0] * len(p)
    status[1] = 16
    if states[:, 0].tolist() != status or states[1, 3]:
        raise ValueError("failed to isolate duplicate")
    live = []
    keep = [i for i in range(len(p)) if i != 1]
    for i in keep:
        base, count = map(int, states[i, 2:4])
        cells = out[base : base + count]
        live.append((cells, omitted(cells, n)))
    siblings = p[keep]
    if int(meta[-1]) != sum(len(cells) for cells, _ in live) or signature(
        siblings, live
    ) != signature(siblings, [ref[i] for i in keep]):
        raise ValueError("aborted frame changed its siblings")

    # Leave exactly the slots consumed at the start of the tested phase.
    # Later reservations must fail without publishing a partial mesh.
    y = w[:1] if w is not None else None
    prefix, _ = device.submit(
        p[:1, :start], y[:, :start] if y is not None else None, mode, start
    )
    if prefix[0] or not prefix[-1]:
        raise ValueError("failed prefix")
    capacity = int(prefix[1])
    limited, _ = device.submit(p[:1], y, mode, n, capacity)
    if limited[0] != 4 or limited[3] or limited[-1]:
        raise ValueError("missed late overflow")
    return dict(
        status=states[:, 0].tolist(), capacity=capacity, overflow=int(limited[0])
    )


def run(directory, builds=BUILDS):
    baseline, candidate = builds
    audit = "audit_" + candidate
    gpu, hashes = load(directory, [*builds, audit])
    rng = np.random.default_rng(193904)
    points = rng.uniform(-5, 5, (3, 4233, 3))
    weights = rng.uniform(-0.01, 0.01, points.shape[:2])
    for weighted in (False, True):
        w = weights if weighted else None
        ref, expected, disputes = reference(points, w)
        if disputes:
            raise ValueError("unexpected reference disagreement")
        for mode in ("double", "mixed"):
            records = []
            for step in STEPS:
                _, status = execute(gpu[candidate], points, w, mode, step, expected)
                _, other = execute(gpu[audit], points, w, mode, step, expected)
                np.testing.assert_array_equal(other, status)
                schedule, _ = drain(gpu[audit])
                check_schedule("b128", schedule, 4233, frames=3)
                if (
                    status[:, 0].any()
                    or schedule["pairs"] != schedule["excluded"]
                    or schedule["peak"] > min(128, step)
                ):
                    raise ValueError("incomplete launch")
                records.append(dict(step=step, schedule=schedule))
            errors = {k: failures(gpu[k], points, w, mode, ref) for k in builds}
            if errors[baseline] != errors[candidate]:
                raise ValueError("failure path changed")
            tails = []
            for n in SIZES:
                p = points[:1, :n]
                y = w[:1, :n] if weighted else None
                _, sig, disputes = reference(p, y)
                if disputes:
                    raise ValueError("tail disagreement")
                for k in builds:
                    _, status = execute(gpu[k], p, y, mode, n, sig)
                    if status[0, 0]:
                        raise ValueError("tail required recovery")
                tails.append(dict(n=n, geometry=sig))
            print(
                json.dumps(
                    dict(
                        programs=hashes,
                        native=trx.provider_info().native_sha256,
                        weighted=weighted,
                        mode=mode,
                        geometry=expected,
                        errors=errors,
                        tails=tails,
                        trials=records,
                    )
                ),
                flush=True,
            )


def smoke(directory):
    """Use a 33-site election cutoff for a short instrumented launch."""
    gpu, hashes = load(directory, ["short"])
    rng = np.random.default_rng(482)
    p = rng.normal(size=(3, 162, 3))
    w = rng.uniform(-0.01, 0.01, p.shape[:2])
    _, digest, disputes = reference(p, w)
    if disputes:
        raise ValueError("unexpected disagreement")
    _, status = execute(gpu["short"], p, w, "mixed", 162, digest)
    if status[:, 0].any():
        raise ValueError("smoke case required recovery")
    print(
        json.dumps(
            dict(
                programs=hashes,
                native=trx.provider_info().native_sha256,
                geometry=digest,
                status=status.tolist(),
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--builds", nargs=2, default=BUILDS)
    args = parser.parse_args()
    if args.smoke:
        smoke(args.directory)
    else:
        run(args.directory, args.builds)
