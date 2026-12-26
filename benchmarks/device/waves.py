"""Measure multi-block construction of one mesh with cross checks enabled."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trux as trx

from .exclusion import execute, readback
from .hint_reference import reference
from .local import audit_counts
from .resident import MODES, Device, molecular

WAVES = ("w8", "w32", "b32", "b64")
ROUTES = ("one", *WAVES)
BUILDS = (*ROUTES, *("audit_" + k for k in WAVES))
COUNTS = (
    "rounds",
    "proposals",
    "overlap",
    "adjacent",
    "accepted",
    "peak",
    "pairs",
    "excluded",
)


def load(directory):
    devices, programs = {}, {}
    for name in BUILDS:
        path = (directory / (name + ".so")).resolve()
        device = Device(path)
        if device.max_sites != trx._native.MAX_SITES:
            raise ValueError("wrong site limit")
        device.path = path
        devices[name] = device
        programs[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if len(set(programs.values())) != len(programs):
        raise ValueError("identical binaries")
    return devices, programs


def drain(device):
    values = readback(device, "drain_waves", len(COUNTS), "u8")
    return dict(zip(COUNTS, map(int, values), strict=True)), audit_counts(device)


def check_schedule(name, counts, n, *, frames=1):
    if set(counts) != set(COUNTS) or min(counts.values()) < 0:
        raise ValueError("invalid counts")
    rounds, proposals, overlap, adjacent, accepted, peak, pairs, excluded = (
        counts[k] for k in COUNTS
    )
    if (
        accepted != frames * max(0, n - 32)
        or proposals != accepted + overlap + adjacent
    ):
        raise ValueError("lost proposal")
    if not (
        rounds <= accepted <= rounds * peak
        and peak <= int(name[1:])
        and peak <= accepted
        and proposals <= rounds * int(name[1:])
        and excluded <= pairs
    ):
        raise ValueError("invalid concurrency")
    if name.startswith("w") and excluded:
        raise ValueError("unexpected enclosure")


def compare(devices, p, w, mode, expected, timed):
    n = p.shape[1]
    stats = {}
    results = {}
    for name in ROUTES:
        first, s = execute(devices[name], p, w, mode, n, expected)
        stats[name] = s
        if mode != "single" and s[0, 0]:
            raise ValueError(f"unexpected recovery {name}/{mode}/{n}: {s}")
        r = dict(
            first_ns=first,
            total_ns=[],
            status=int(s[0, 0]),
            finite=int(s[0, 1]),
            retries=int(s[0, 2]),
        )
        if name in WAVES:
            gpu = devices["audit_" + name]
            _, other = execute(gpu, p, w, mode, n, expected)
            r["schedule"], r["searches"] = drain(gpu)
            if not np.array_equal(other, s):
                raise ValueError("audit changed decisions")
            if not s[0, 0]:
                check_schedule(name, r["schedule"], n)
            # A cut flushes outstanding proposals. The ordering can change.
            _, cut = execute(devices[name], p, w, mode, min(n, 257), expected)
            r["cut_status"] = int(cut[0, 0])
            if mode != "single" and r["cut_status"]:
                raise ValueError("cut required recovery")
        results[name] = r
    if timed:
        for j in range(len(ROUTES)):
            for pos in (0, 1, 4, 2, 3):
                name = ROUTES[(j + pos) % len(ROUTES)]
                elapsed, s = execute(devices[name], p, w, mode, n, expected)
                if not np.array_equal(s, stats[name]):
                    raise ValueError(f"unstable run {name}/{mode}: {s}/{stats[name]}")
                results[name]["total_ns"].append(elapsed)
    return results


def run(args):
    devices, programs = load(args.directory)
    with np.load(args.input, allow_pickle=False) as data:
        total = len(data["points"])
    for n in (1023, total):
        x, y = molecular(args.input, args.weighted, 1, n)
        for bits in (64, 32):
            p = x if bits == 64 else x.astype("f4")
            w = y if bits == 64 or y is None else y.astype("f4")
            ref, digest, disputes = reference(p, w)
            raw = p.tobytes() + (b"" if w is None else w.tobytes())
            record = dict(
                input=args.input.name,
                n=n,
                batch=1,
                bits=bits,
                weighted=args.weighted,
                input_digest=hashlib.sha256(raw).hexdigest(),
                geometry=digest,
                cells=len(ref[0][0]),
                hidden=len(ref[0][1]),
                disputes=disputes,
                native=trx.provider_info().native_sha256,
                programs=programs,
                results={},
            )
            for mode in MODES if bits == 32 else MODES[1:]:
                dtype = "f4" if mode == "single" else "f8"
                record["results"][mode] = compare(
                    devices,
                    p.astype(dtype, copy=False),
                    None if w is None else w.astype(dtype, copy=False),
                    mode,
                    digest,
                    bits == 64,
                )
            print(json.dumps(record), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("--weighted", action="store_true")
    run(parser.parse_args())
