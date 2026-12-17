"""Compare CPU frames, CUDA batches and actual concurrent CPU and CUDA work."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter_ns as now

import trux as trx

from .hybrid import HybridSession, host_frame
from .resident import cpu, signature
from .resident_report import rows
from .stream import Session
from .trajectory import trajectory

ROUTES = ("gpu", "hybrid1", "cpu4", "hybrid2", "hybrid3")


def schedule():
    for order in (ROUTES, ROUTES[::-1], ROUTES[2:] + ROUTES[:2]):
        yield from order


def compare(path, record, xyz, w, route):
    b = record["batch"]
    p = xyz[1:]
    host = b // 2 if route == "hybrid1" else b
    opts = dict(frames=b, weights=w, buffers=2, reuse_candidates=True)
    start = now()
    if route == "cpu4":
        session = ThreadPoolExecutor(max_workers=4)
    elif route == "gpu":
        session = Session(path, record["n"], **opts)
    else:
        session = HybridSession(path, record["n"], workers=int(route[-1]), **opts)
    with session:
        opened = now() - start
        start = now()
        if route == "cpu4":
            first = session.submit(host_frame, xyz[0], w).result()[0]
            status = []
        elif route == "gpu":
            first = session.update(xyz[0])
            status = session.last_stats[:, 0].tolist()
        else:
            first = session.prime(xyz[0])
            status = session.last_stats["status"]
        seed = now() - start
        start = now()
        if route == "cpu4":
            pairs = list(session.map(host_frame, p, [w] * len(p)))
            result = [mesh for mesh, _ in pairs]
            elapsed = now() - start
            stats = dict(
                host=len(p), device=0, workers=len({t[2] for _, t in pairs}), status=[]
            )
        elif route == "gpu":
            result = session.sequence(p)
            elapsed = now() - start
            stats = dict(
                host=0,
                device=len(p),
                workers=0,
                status=session.last_stats[:, 0].tolist(),
            )
        else:
            result = session.sequence(p, host_frames=host)
            elapsed = now() - start
            stats = session.last_stats
        start = now()
    closed = now() - start
    digest = signature(xyz, [first, *result])
    if digest != record["geometry"] or any(status + stats["status"]):
        raise ValueError(f"geometry mismatch or unplanned recovery on {route}")
    return dict(
        route=route,
        geometry=digest,
        open_ns=opened,
        seed_ns=seed,
        ns=elapsed,
        close_ns=closed,
        seed_status=status,
        stats=stats,
    )


def run(args):
    mask = os.sched_getaffinity(0)
    if len(mask) != 4:
        raise ValueError("run with four admitted CPU cores")
    provider = trx.provider_info()
    if provider.version != "0.1.0":
        raise ValueError("unexpected candidate")
    for r in rows("grid"):
        if args.input.name != r["input"] or r["weighted"] != args.weighted:
            continue
        xyz, w = trajectory(args.input, r["weighted"], r["n"], r["length"])
        raw = xyz.tobytes() + (b"" if w is None else w.tobytes())
        if hashlib.sha256(raw).hexdigest() != r["input_digest"]:
            raise ValueError("changed trajectory")
        # Reconstruct with the installed native binary before reusing the
        # earlier geometric reference. Preserve both provider identities.
        ref = [cpu(p, w) for p in xyz]
        if signature(xyz, ref) != r["geometry"]:
            raise ValueError("changed installed mesh")
        del ref
        path = args.directory / (r["choice"] + ".so")
        with Session(path, r["n"], weights=w) as gpu:
            gpu.update(xyz[0])
        trials = []
        try:
            for route in schedule():
                cores = (
                    4
                    if route == "cpu4"
                    else 1
                    if route == "gpu"
                    else 1 + int(route[-1])
                )
                os.sched_setaffinity(0, sorted(mask)[:cores])
                trials.append(compare(path, r, xyz, w, route))
        finally:
            os.sched_setaffinity(0, mask)
        row = {
            k: r[k]
            for k in (
                "input",
                "weighted",
                "n",
                "length",
                "batch",
                "input_digest",
                "choice",
                "geometry",
            )
        }
        row.update(
            reference_native=r["native"],
            native=provider.native_sha256,
            version=provider.version,
            program=hashlib.sha256(path.read_bytes()).hexdigest(),
            trials=trials,
        )
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("--weighted", action="store_true")
    run(parser.parse_args())
