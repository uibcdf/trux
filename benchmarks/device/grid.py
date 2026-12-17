"""Replay fixed-weight trajectories with one cooperative row per mesh."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns as now

import trux as trx

from .resident import signature
from .resident_report import rows
from .stream import Session
from .trajectory import trajectory

ROUTES = ("one", "b4", "b8", "b16", "b32", "b64")


def programs(directory):
    hashes = {
        name: hashlib.sha256((directory / (name + ".so")).read_bytes()).hexdigest()
        for name in (*ROUTES, "audit_b16")
    }
    if len(set(hashes.values())) != len(hashes):
        raise ValueError("indistinguishable variants")
    return hashes


def baseline(path, weighted, source):
    """Use externally regenerated records without replacing historical evidence."""
    series = (
        rows("trajectory")
        if source is None
        else list(map(json.loads, source.read_text().splitlines()))
    )
    selected = [
        r for r in series if r["input"] == path.name and r["weighted"] == weighted
    ]
    if not selected:
        raise ValueError("no matching trajectory")
    for r in selected:
        if trx.provider_info().native_sha256 != r["native"]:
            raise ValueError(
                "changed native reference, regenerate with trajectory and pass --baseline"
            )
    return selected


def prepared(path, r):
    xyz, w = trajectory(path, r["weighted"], r["n"], r["length"])
    raw = xyz.tobytes() + (b"" if w is None else w.tobytes())
    if (
        hashlib.sha256(raw).hexdigest() != r["input_digest"]
        or trx.provider_info().native_sha256 != r["native"]
        or path.name != r["input"]
    ):
        raise ValueError("changed inputs or native reference")
    return xyz, w


def trial(directory, route, r, xyz, w, depth, mode="mixed"):
    binary = directory / (route + ".so")
    start = now()
    with Session(
        binary,
        r["n"],
        frames=r["batch"],
        weights=w,
        mode=mode,
        reuse_candidates=True,
        buffers=depth,
    ) as session:
        opened = now() - start
        start = now()
        first = session.update(xyz[0])
        seed = now() - start
        flags = session.last_stats[:, 0].tolist()
        start = now()
        results = session.sequence(xyz[1:])
        elapsed = now() - start
        flags.extend(session.last_stats[:, 0].tolist())
        start = now()
    closed = now() - start
    # Decode and own all arrays before closing. Compare all frames after
    # closing, including the seed, against the independently checked series.
    digest = signature(xyz, [first, *results])
    if digest != r["geometry"] or flags != [0] * len(xyz):
        raise ValueError(f"mismatch or recovery on {route}/{depth}/{mode}")
    return dict(
        route=route,
        buffers=depth,
        mode=mode,
        geometry=digest,
        status=flags,
        device=session.device_bytes,
        pinned=session.pinned_bytes,
        open_ns=opened,
        seed_ns=seed,
        ns=elapsed,
        close_ns=closed,
    )


def winner(search):
    return min(
        ROUTES, key=lambda name: median(t["ns"] for t in search if t["route"] == name)
    )


def run(args):
    binaries = programs(args.directory)
    for r in baseline(args.input, args.weighted, args.baseline):
        p, w = prepared(args.input, r)
        # Preload the CUDA runtime and modules before either timing pass.
        for route in ROUTES:
            with Session(
                args.directory / (route + ".so"), r["n"], weights=w
            ) as session:
                session.update(p[0])
        search = []
        for order in (ROUTES, ROUTES[::-1]):
            for route in order:
                search.append(trial(args.directory, route, r, p, w, 0))
        choice = winner(search)
        transfers = []
        for offset in range(3):
            for j in range(3):
                transfers.append(
                    trial(args.directory, choice, r, p, w, (offset + j) % 3)
                )
        double = trial(args.directory, choice, r, p, w, 2, "double")
        record = {
            k: r[k]
            for k in (
                "input",
                "n",
                "batch",
                "length",
                "weighted",
                "input_digest",
                "native",
                "geometry",
            )
        }
        record.update(
            programs=binaries,
            search=search,
            choice=choice,
            transfers=transfers,
            double=double,
        )
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("--weighted", action="store_true")
    parser.add_argument(
        "--baseline", type=Path, help="trajectory JSONL from this native build"
    )
    run(parser.parse_args())
