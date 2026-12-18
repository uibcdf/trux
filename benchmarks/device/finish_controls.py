"""Check simultaneous, staggered and failed CUDA rows against CPU meshes."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import trux as trx

from .hint_reference import reference
from .resident import omitted, signature
from .round_controls import SIZE
from .whole import load

# Include the serial prefix, the first election and both sides of the
# shifted change in grid width. Exercise the real election path as well.
SITES = (26, 32, 33, 88, 160, 161, 222, 290, SIZE - 1)
VARIANTS = ("defer", "smoke")
STEPS = (1, 65, SIZE)
FAILURES = ((), (0, 2, 4, 6, 8), tuple(range(len(SITES))))


def inspect(device, p, w, mode, step, failed):
    x = p.copy()
    for i in failed:
        x[i, SITES[i]] = x[i, 0]
    meta, out = device.submit(x, w, mode, step)
    states = meta[:-1].reshape(len(x), 5)
    live, meshes, spans = [], [], []
    for i, (status, _, start, count, _) in enumerate(states.tolist()):
        if i in failed:
            if status != 16 or count:
                raise ValueError("failed row published a result or wrong status")
            continue
        end = start + count
        if status or not count or end > len(out):
            raise ValueError("invalid survivor metadata")
        cells = out[start:end]
        if cells.min() < 0 or cells.max() >= SIZE:
            raise ValueError("invalid survivor index")
        spans.append((start, end))
        live.append(i)
        meshes.append((cells, omitted(cells, SIZE)))
    offset = 0
    for start, end in sorted(spans):
        if start != offset:
            raise ValueError("overlap or gap in published rows")
        offset = end
    if offset != int(meta[-1]):
        raise ValueError("wrong published size")
    return [states[:, 0].tolist(), offset, signature(x[live], meshes)]


def cases(devices=None, *, variants=VARIANTS):
    rng = np.random.default_rng(36193)
    shape = (len(SITES), SIZE)
    points = rng.normal(size=(*shape, 3))
    weights = rng.uniform(-0.001, 0.001, shape)
    for weighted in (False, True):
        w = weights if weighted else None
        ref, _, disputes = reference(points, w)
        if disputes:
            raise ValueError("unexpected reference dispute")
        for failed in FAILURES:
            live = [i for i in range(len(points)) if i not in failed]
            meshes = [ref[i] for i in live]
            expected = [
                [16 if i in failed else 0 for i in range(len(points))],
                sum(len(m[0]) for m in meshes),
                signature(points[live], meshes),
            ]
            for build, mode, step in product(variants, ("double", "mixed"), STEPS):
                measured = (
                    expected
                    if devices is None
                    else inspect(devices[build], points, w, mode, step, failed)
                )
                if measured != expected:
                    raise ValueError(
                        f"changed survivors for {build}/{mode}/{step}/{failed}"
                    )
                yield [weighted, build, mode, step, *measured]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--build", choices=("defer", "split"), default="defer")
    args = parser.parse_args()
    variants = (args.build, "smoke")
    devices, programs = load(args.directory, variants)
    print(
        json.dumps(
            dict(
                native=trx.provider_info().native_sha256,
                programs=programs,
                sites=SITES,
                trials=list(cases(devices, variants=variants)),
            )
        )
    )
