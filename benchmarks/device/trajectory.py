"""Measure fixed-weight trajectories on the same prepared frames, in input order."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import trux as trx

from .hint_reference import reference
from .resident import Device, control, cpu, molecular, signature, unpack
from .stream import Session


def trajectory(path, weighted, n, length):
    """Small synthetic displacements and a final return to the initial positions."""
    p, w = molecular(path, weighted, 1, n)
    rng = np.random.default_rng(4539)
    delta = rng.normal(0, 0.005 if weighted else 0.0005, (length, n, 3))
    delta[0] = 0
    xyz = p + np.cumsum(delta, axis=0)
    xyz[-1] = xyz[0]
    return xyz, None if w is None else w[0]


def broadcast(p, w):
    return None if w is None else np.broadcast_to(w, p.shape[:2])


def measure(path, xyz, w, b, strategy, digest):
    n = xyz.shape[1]
    buf = np.empty_like(xyz[:b])
    retained = strategy in ("session", "reuse")
    times, flags, output = [], [], []
    start = now()
    session = None
    if retained:
        session = Session(
            path, n, weights=w, frames=b, reuse_candidates=strategy == "reuse"
        )
    elif strategy == "fresh":
        gpu = Device(path)
    opened = now() - start
    try:
        for i in range(0, len(xyz), b):
            src = xyz[i : i + b]
            p = buf[: len(src)]
            np.copyto(p, src)
            start = now()
            if retained:
                result = [session.update(p[0])] if b == 1 else session.update(p)
            elif strategy == "fresh":
                weights = broadcast(p, w)
                meta, dest = gpu.submit(p, weights, "mixed", n)
                result = unpack(p, weights, meta, dest)
            else:
                result = [cpu(p[0], w)]
            times.append(now() - start)
            output.extend(result)
            if retained:
                flags.extend(session.last_stats[:, 0].tolist())
            elif strategy == "fresh":
                flags.extend(meta[:-1:5].tolist())
    finally:
        start = now()
        if session is not None:
            session.close()
        closed = now() - start
    buf.fill(np.nan)
    geometry = signature(xyz, output)
    if digest != geometry or any(s & 8 for s in flags):
        raise ValueError(f"trajectory mismatch {n}/{b}/{strategy}")
    return dict(
        open_ns=opened,
        ns=times,
        close_ns=closed,
        status=flags,
        device_bytes=session.device_bytes if retained else None,
        geometry=geometry,
    )


def run(args):
    with np.load(args.input, allow_pickle=False) as data:
        whole = len(data["points"])
    for n, b, length, live in (
        (128, 32, 97, "b32"),
        (1023, 32, 97, "b32"),
        (whole, 8, 25, "b64") if whole <= 8192 else (whole, 4, 13, "b64"),
    ):
        if n != whole and whole > 8192:
            continue
        xyz, w = trajectory(args.input, args.weighted, n, length)
        raw = xyz.tobytes() + (b"" if w is None else w.tobytes())
        row = dict(
            input=args.input.name,
            weighted=args.weighted,
            n=n,
            batch=b,
            length=length,
            input_digest=hashlib.sha256(raw).hexdigest(),
            native=trx.provider_info().native_sha256,
        )
        weights = broadcast(xyz, w)
        if args.control:
            ref = [cpu(p, w) for p in xyz]
            row["geometry"] = signature(xyz, ref)
            row["control"] = hashlib.sha256(args.control.read_bytes()).hexdigest()
            row["chunks"] = [
                control(
                    args.control,
                    xyz[i : i + b],
                    None if w is None else weights[i : i + b],
                    ref[i : i + b],
                    3,
                )
                for i in range(0, length - b + 1, b)
            ]
        else:
            _, digest, row["disputes"] = reference(xyz, weights)
            row["geometry"] = digest
            row["cpu"] = measure(None, xyz, w, 1, "cpu", digest)
            for key, width, name in (("live", 1, live), ("chunk", b, "one")):
                path = args.directory / (name + ".so")
                # Warm up the runtime and the selected module separately.
                with Session(path, n, weights=w) as warm:
                    warm.update(xyz[0])
                result = dict(
                    route=name, program=hashlib.sha256(path.read_bytes()).hexdigest()
                )
                order = ("fresh", "session", "reuse")
                if args.weighted:
                    order = reversed(order)
                for strategy in order:
                    result[strategy] = measure(path, xyz, w, width, strategy, digest)
                row[key] = result
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("--weighted", action="store_true")
    parser.add_argument("--control", type=Path)
    run(parser.parse_args())
