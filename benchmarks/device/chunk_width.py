"""Sweep chunk sizes on the moving frames after one cache initialization."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns as now

import trux as trx

from .resident import signature
from .stream import Session
from .trajectory import trajectory

WIDTHS = {
    128: (4, 16, 32, 96),
    1023: (4, 16, 32, 96),
    7232: (4, 8, 12, 24),
    36193: (2, 4, 6),
}


def sweep(path, xyz, w, b, expected):
    start = now()
    session = Session(path, xyz.shape[1], frames=b, weights=w, reuse_candidates=True)
    opened = now() - start
    results = []
    times = []
    flags = []
    with session:
        start = now()
        results.append(session.update(xyz[0]))
        first = now() - start
        flags.extend(session.last_stats[:, 0].tolist())
        for i in range(1, len(xyz), b):
            p = xyz[i : i + b]
            start = now()
            result = session.update(p)
            times.append(now() - start)
            results.extend(result)
            flags.extend(session.last_stats[:, 0].tolist())
        start = now()
    closed = now() - start
    digest = signature(xyz, results)
    if digest != expected or any(flags):
        raise ValueError("incorrect or recovered frame")
    return dict(
        ns=times,
        first_ns=first,
        open_ns=opened,
        close_ns=closed,
        geometry=digest,
        status=flags,
        device_bytes=session.device_bytes,
    )


def run(args):
    path = args.directory / "one.so"
    program = hashlib.sha256(path.read_bytes()).hexdigest()
    for r in map(json.loads, args.baseline.read_text().splitlines()):
        n = r["n"]
        xyz, w = trajectory(args.input, r["weighted"], n, r["length"])
        raw = xyz.tobytes() + (b"" if w is None else w.tobytes())
        if (
            args.input.name != r["input"]
            or r["native"] != trx.provider_info().native_sha256
            or r["chunk"]["program"] != program
            or hashlib.sha256(raw).hexdigest() != r["input_digest"]
        ):
            raise ValueError("mismatched reproduction")
        widths = WIDTHS[n]
        if r["weighted"]:
            widths = reversed(widths)
        row = {
            k: r[k]
            for k in (
                "input",
                "weighted",
                "n",
                "native",
                "length",
                "geometry",
                "input_digest",
            )
        }
        row.update(
            program=program,
            results={b: sweep(path, xyz, w, b, r["geometry"]) for b in widths},
        )
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("baseline", type=Path)
    run(parser.parse_args())
