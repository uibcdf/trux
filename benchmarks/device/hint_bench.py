"""Compare online and precomputed vertex hints on small and complete inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trux as trx

from .exclusion import execute
from .hint_reference import reference
from .local import audit_counts
from .resident import MODES, Device, control, molecular

BATCHES = ((64, 1023), (32, 2048))
WIDE = ("wide", "h1", "h8", "h32")
BUILDS = ("star", *WIDE, *("audit_" + name for name in WIDE))
CUT = 128


def load(directory):
    devices, hashes = {}, {}
    for name in BUILDS:
        path = (directory / (name + ".so")).resolve()
        d = Device(path)
        d.path = path
        if d.max_sites != (1023 if name == "star" else trx._native.MAX_SITES):
            raise ValueError("wrong site limit")
        devices[name] = d
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if len(set(hashes.values())) != len(hashes):
        raise ValueError("duplicate binaries")
    return devices, hashes


def routes(n):
    return ("star", *WIDE) if n <= 1023 else WIDE


def orders(n):
    names = routes(n)
    # Each layout occupies each position once.
    pattern = (0, 1, 3, 2) if len(names) == 4 else (0, 1, 4, 2, 3)
    return tuple(
        tuple(names[(i + j) % len(names)] for j in pattern) for i in range(len(names))
    )


def compare(devices, p, w, mode, expected, timed, *, cut=CUT, old_overflow=False):
    n = p.shape[1]
    decisions = {}
    results = {}
    for name in routes(n):
        first, stats = execute(devices[name], p, w, mode, n, expected)
        # Two stress cases exceed the old cavity budget. Require the exact
        # capacity flag there and device completion on every wide build.
        status = 4 if old_overflow and name == "star" else 0
        if mode != "single" and np.any(stats[:, 0] != status):
            raise ValueError(
                f"unexpected recovery for {name}/{mode}/{n}: {stats[:, 0]}"
            )
        decisions[name] = stats
        results[name] = dict(
            device=int((stats[:, 0] == 0).sum()),
            cells=int(stats[:, 1].sum()),
            retries=int(stats[:, 2].sum()),
            first_ns=first,
            total_ns=[],
        )
        if name == "star":
            _, resumed = execute(devices[name], p, w, mode, cut, expected)
        else:
            gpu = devices["audit_" + name]
            _, resumed = execute(gpu, p, w, mode, cut, expected)
            results[name]["checks"] = audit_counts(gpu)
        if not np.array_equal(stats, resumed):
            raise ValueError(f"resuming changed {name}/{mode}/{n}")
    if (
        n <= 1023
        and not (old_overflow and mode != "single")
        and not np.array_equal(decisions["star"], decisions["wide"])
    ):
        raise ValueError("wider keys changed decisions")
    if timed:
        for order in orders(n):
            for name in order:
                t, stats = execute(devices[name], p, w, mode, cut, expected)
                if not np.array_equal(decisions[name], stats):
                    raise ValueError("unstable timing pass")
                results[name]["total_ns"].append(t)
    return results


def run(args):
    if args.directory:
        devices, programs = load(args.directory)
    else:
        programs = {"cpu": hashlib.sha256(args.control.read_bytes()).hexdigest()}
    with np.load(args.input, allow_pickle=False) as f:
        total = len(f["points"])
    precisions = (64, 32) if args.directory else (64,)
    if args.bits is not None:
        if args.bits not in precisions:
            raise ValueError("CPU timing needs a binary64 input")
        precisions = (args.bits,)
    for batch, n in [(1, total)] if args.whole else BATCHES:
        x, y = molecular(args.input, args.weighted, batch, n)
        for bits in precisions:
            p = x if bits == 64 else x.astype("f4")
            w = y if bits == 64 or y is None else y.astype("f4")
            ref, expected, disputes = reference(p, w)
            data = p.tobytes() + (b"" if w is None else w.tobytes())
            row = dict(
                input=args.input.name,
                weighted=args.weighted,
                batch=batch,
                n=n,
                bits=bits,
                native=trx.provider_info().native_sha256,
                programs=programs,
                input_digest=hashlib.sha256(data).hexdigest(),
                geometry=expected,
                cells=sum(len(c) for c, h in ref),
                hidden=sum(len(h) for c, h in ref),
                disputes=disputes,
            )
            if args.directory:
                row["results"] = {}
                for mode in MODES if bits == 32 else MODES[1:]:
                    dt = "f4" if mode == "single" else "f8"
                    row["results"][mode] = compare(
                        devices,
                        p.astype(dt, copy=False),
                        None if w is None else w.astype(dt, copy=False),
                        mode,
                        expected,
                        bits == 64,
                    )
            else:
                row["cpu_ns"] = control(args.control, p, w, ref, len(orders(n)))
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--directory", type=Path)
    group.add_argument("--control", type=Path)
    parser.add_argument("--weighted", action="store_true")
    parser.add_argument("--whole", action="store_true")
    parser.add_argument("--bits", type=int, choices=(32, 64))
    parser.add_argument("input", type=Path)
    run(parser.parse_args())
