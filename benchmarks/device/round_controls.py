"""Stress failures and partial rows in the compressed CUDA round schedule."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import trux as trx

from .collect import Collector
from .exclusion import execute
from .hint_reference import reference
from .resident import omitted, signature
from .sustain_controls import run as hybrid
from .whole import load

START = 161
OFFSETS = (0, 31, 63, 127, 128, 129, 169, 255, 256)
SIZE = START + max(OFFSETS) + 1
LANES = ((1, 0), (2, 0), (2, 1))


def data():
    rng = np.random.default_rng(879722)
    return rng.normal(size=(2, SIZE, 3)), rng.uniform(-0.001, 0.001, (2, SIZE))


def reject(device, points, weights, mode, frame, offset, ref):
    p = points.copy()
    p[frame, START + offset] = p[frame, 0]
    meta, out = device.submit(p, weights, mode, SIZE)
    states = meta[:-1].reshape(len(p), 5)
    if states[frame, 0] != 16 or states[frame, 3]:
        raise ValueError("duplicate was not isolated")
    if len(p) == 1:
        if meta[-1]:
            raise ValueError("published an aborted mesh")
        return []
    other = 1 - frame
    status, _, start, count, _ = map(int, states[other])
    if status or start or count != int(meta[-1]) or count != len(ref[other][0]):
        raise ValueError("incorrect survivor metadata")
    cells = out[:count]
    if not ((cells >= 0) & (cells < SIZE)).all():
        raise ValueError("invalid vertex")
    actual = signature(p[[other]], [(cells, omitted(cells, SIZE))])
    if actual != signature(p[[other]], [ref[other]]):
        raise ValueError("failure changed surviving mesh")
    return [other, count, actual]


def run(directory, *, single_row=False):
    devices, programs = load(directory, ["smoke"])
    gpu = devices["smoke"]
    points, weights = data()
    cases = []
    for weighted, mode in product((False, True), ("double", "mixed")):
        if single_row and not (weighted and mode == "mixed"):
            continue
        w = weights if weighted else None
        if single_row:
            p, y = points[:1, :291], w[:1, :291]
            _, digest, disputes = reference(p, y)
            _, stats = execute(gpu, p, y, mode, 291, digest)
            if disputes or stats[0, 0]:
                raise ValueError("single row smoke test failed")
            cases.append(dict(geometry=digest, status=stats.tolist()))
            continue
        ref, digest, disputes = reference(points, w)
        if disputes:
            raise ValueError("unexpected CPU disagreement")
        survived = []
        for frames, victim in LANES:
            p = points[:frames]
            y = w[:frames] if weighted else None
            for offset in OFFSETS:
                survived.append(reject(gpu, p, y, mode, victim, offset, ref))
        _, status = execute(gpu, points, w, mode, SIZE, digest)
        if status[:, 0].any():
            raise ValueError("unexpected recovery on clean input")
        cases.append(
            dict(
                weighted=weighted,
                mode=mode,
                geometry=digest,
                status=status.tolist(),
                survivors=survived,
            )
        )
    print(
        json.dumps(
            dict(
                programs=programs,
                native=trx.provider_info().native_sha256,
                offsets=OFFSETS,
                cases=cases,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--single-row", action="store_true")
    choice.add_argument("--hybrid", action="store_true")
    args = parser.parse_args()
    if args.hybrid:
        hybrid(
            args.directory,
            build="round",
            collect=Collector(args.directory / "collect.so"),
        )
    else:
        run(args.directory, single_row=args.single_row)
