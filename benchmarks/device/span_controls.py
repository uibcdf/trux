"""Check the second vote segment, partial rows, failures and exhaustive scans."""

import argparse
import json
from pathlib import Path

import numpy as np
import trux as trx

from .block_controls import challenge, check_scans
from .exclusion import execute
from .hint_reference import reference
from .late_controls import failures
from .resident import signature
from .waves import check_schedule, drain
from .whole import load

BUILDS = ("w128", "s256")
START = 8192
SITES = START + 513
SIZES = (8192, 8320, 8321, 8447, 8448, 8449)
STEPS = (SITES, 127, 128, 129, 255, 256, 257)


def checked(devices, p, w, mode, step, expected):
    device, audit = devices
    _, status = execute(device, p, w, mode, step, expected)
    _, other = execute(audit, p, w, mode, step, expected)
    np.testing.assert_array_equal(other, status)
    schedule, searches = drain(audit)
    check_schedule("b256", schedule, p.shape[1], frames=len(p))
    if (
        status[:, 0].any()
        or schedule["peak"] > min(256, step)
        or schedule["excluded"] != schedule["pairs"]
    ):
        raise ValueError("incomplete construction or audit")
    return dict(status=status.tolist(), schedule=schedule, searches=searches)


def fallback(devices):
    p, w = challenge()
    trials = {mode: [] for mode in ("double", "mixed")}
    for n in (519, 520, 521):
        x, y = p[:, :n], w[:, :n]
        ref, digest, disputes = reference(x, y)
        if disputes or ref[0][1].tolist() != list(range(512, min(520, n))):
            raise ValueError("incorrect hidden sites")
        for mode, records in trials.items():
            records.append(
                dict(geometry=digest, **checked(devices, x, y, mode, 1, digest))
            )
    for records in trials.values():
        check_scans(records)
    return trials


def run(directory, builds=BUILDS):
    prior, candidate = builds
    audit = "audit_" + candidate
    devices, programs = load(directory, [prior, candidate, audit])
    pair = devices[candidate], devices[audit]
    rng = np.random.default_rng(57821)
    points = rng.uniform(-5, 5, (2, SITES, 3))
    weights = rng.uniform(-0.01, 0.01, points.shape[:2])
    cases = []
    for weighted in (False, True):
        w = weights if weighted else None
        ref, digest, disputes = reference(points, w)
        if disputes:
            raise ValueError("input dispute")
        tails = []
        for n in SIZES:
            p = points[:1, :n]
            y = None if w is None else w[:1, :n]
            _, expected, disputes = reference(p, y)
            if disputes:
                raise ValueError("tail dispute")
            tails.append(
                dict(
                    n=n,
                    geometry=expected,
                    **checked(pair, p, y, "mixed", n, expected),
                )
            )
        for mode in ("double", "mixed"):
            records = []
            for frames in (1, 2):
                p = points[:frames]
                y = None if w is None else w[:frames]
                expected = signature(p, ref[:frames])
                for step in STEPS:
                    t = checked(pair, p, y, mode, step, expected)
                    records.append(
                        dict(frames=frames, step=step, geometry=expected, **t)
                    )
            if records[0]["schedule"]["peak"] <= 128:
                raise ValueError("no wide admission")
            errors = {
                name: failures(
                    devices[name], points, w, mode, ref, start=START, offset=128
                )
                for name in builds
            }
            if errors[prior] != errors[candidate]:
                raise ValueError("different failure paths")
            cases.append(
                dict(
                    weighted=weighted,
                    mode=mode,
                    geometry=digest,
                    errors=errors,
                    trials=records,
                    tails=tails if mode == "mixed" else [],
                )
            )
    print(
        json.dumps(
            dict(
                programs=programs,
                native=trx.provider_info().native_sha256,
                cases=cases,
                fallback=fallback(pair),
            )
        ),
        flush=True,
    )


def smoke(directory):
    # Move phase boundaries to 33 and 161 so a 291-site frame launches
    # a second segment containing two workers.
    devices, programs = load(directory, ["smoke"])
    rng = np.random.default_rng(57822)
    p = rng.normal(size=(2, 291, 3))
    w = rng.uniform(-0.01, 0.01, p.shape[:2])
    _, expected, disputes = reference(p, w)
    _, status = execute(devices["smoke"], p, w, "mixed", 291, expected)
    if disputes or status[:, 0].any():
        raise ValueError("smoke reference or recovery changed")
    print(
        json.dumps(
            dict(
                programs=programs,
                native=trx.provider_info().native_sha256,
                geometry=expected,
                status=status.tolist(),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    control = parser.add_mutually_exclusive_group()
    control.add_argument("--smoke", action="store_true")
    control.add_argument("--builds", nargs=2, default=BUILDS)
    args = parser.parse_args()
    if args.smoke:
        smoke(args.directory)
    else:
        run(args.directory, args.builds)
