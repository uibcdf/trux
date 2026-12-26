"""Check frame and chunk calls at or beyond the election boundary."""

import argparse
import json
from pathlib import Path

import numpy as np
import trux as trx

from .hint_reference import reference
from .resident import MODES, signature
from .stream import Session
from .whole import load

SITES = 4097
BUILDS = ("small", "e4096")
SETTINGS = ((1, 0, False), (2, 0, True), (2, 1, False), (2, 2, True))


def exercise(device, p, w, mode, expected):
    records = []
    for width, buffers, reuse in SETTINGS:
        with Session(
            device.path,
            p.shape[1],
            weights=w,
            frames=width,
            mode=mode,
            step=257 if reuse else p.shape[1],
            reuse_candidates=reuse,
            buffers=buffers,
        ) as session:
            if width == 1:
                result, status = [], []
                for frame in p:
                    result.append(session.update(frame))
                    status.append(int(session.last_stats[0, 0]))
            else:
                result = session.sequence(p)
                status = session.last_stats[:, 0].tolist()
            size = session.device_bytes
        if signature(p, result) != expected:
            raise ValueError("session changed output")
        if mode != "single" and any(status):
            raise ValueError("unexpected host recovery")
        records.append(
            dict(frames=width, buffers=buffers, reuse=reuse, status=status, size=size)
        )
    return records


def inputs(sites):
    rng = np.random.default_rng(23815)
    x = rng.normal(size=(sites, 3))
    frames = [x + rng.normal(scale=0.001, size=x.shape) for _ in range(4)]
    frames.append(frames[0])
    weights = rng.uniform(-0.0001, 0.0001, sites)
    for weighted in (False, True):
        for mode in MODES:
            dtype = "f4" if mode == "single" else "f8"
            p = np.array(frames, dtype=dtype)
            w = weights.astype(dtype) if weighted else None
            yield weighted, mode, p, w


def run(directory, builds=BUILDS, sites=SITES):
    devices, programs = load(directory, list(builds))
    for weighted, mode, p, w in inputs(sites):
        batch = None if w is None else np.broadcast_to(w, p.shape[:2])
        _, expected, disputes = reference(p, batch)
        if disputes:
            raise ValueError("unexpected reference disagreement")
        results = {
            name: exercise(device, p, w, mode, expected)
            for name, device in devices.items()
        }
        print(
            json.dumps(
                dict(
                    programs=programs,
                    native=trx.provider_info().native_sha256,
                    n=sites,
                    mode=mode,
                    weighted=weighted,
                    geometry=expected,
                    results=results,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--builds", nargs="+", default=BUILDS)
    parser.add_argument("--sites", type=int, default=SITES)
    args = parser.parse_args()
    run(args.directory, args.builds, args.sites)
