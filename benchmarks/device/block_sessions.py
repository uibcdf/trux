"""Measure fixed-weight session storage and time for a repeated prepared mesh."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import trux as trx

from .hint_reference import reference
from .resident import molecular, signature
from .stream import Session
from .whole import load, orders


def update(session, xyz, digest):
    start = perf_counter_ns()
    result = session.update(xyz[0] if len(xyz) == 1 else xyz)
    elapsed = perf_counter_ns() - start
    if session.last_stats[:, 0].any():
        raise ValueError("unexpected recovery")
    for mesh in [result] if len(xyz) == 1 else result:
        if signature(xyz[:1], [mesh]) != digest:
            raise ValueError("incorrect session geometry")
    return elapsed


def run(directory, path, builds, repeats):
    gpu, hashes = load(directory, builds)
    with np.load(path, allow_pickle=False) as packet:
        n = len(packet["points"])
    p, w = molecular(path, True, 1, n)
    _, digest, disputes = reference(p, w)
    if disputes:
        raise ValueError("input dispute")
    for width in (1, 2):
        xyz = np.repeat(p, width, axis=0)
        sessions, stats = {}, {}
        with ExitStack() as stack:
            for name in builds:
                start = perf_counter_ns()
                session = stack.enter_context(
                    Session(gpu[name].path, n, weights=w[0], mode="mixed", frames=width)
                )
                opened = perf_counter_ns() - start
                sessions[name] = session
                stats[name] = dict(
                    size=session.device_bytes,
                    open_ns=opened,
                    first_ns=update(session, xyz, digest),
                    ns=[],
                )
            for _ in range(repeats):
                for order in orders(builds):
                    for name in order:
                        stats[name]["ns"].append(update(sessions[name], xyz, digest))
            for name, session in sessions.items():
                start = perf_counter_ns()
                session.close()
                stats[name]["close_ns"] = perf_counter_ns() - start
        print(
            json.dumps(
                dict(
                    programs=hashes,
                    native=trx.provider_info().native_sha256,
                    n=n,
                    input=path.name,
                    frames=width,
                    mode="mixed",
                    weighted=True,
                    input_digest=hashlib.sha256(p.tobytes() + w.tobytes()).hexdigest(),
                    geometry=digest,
                    results=stats,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("--builds", nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    run(args.directory, args.input, args.builds, args.repeats)
