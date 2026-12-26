"""Compare cooperative CUDA builds on one complete prepared mesh."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np
import trux as trx

from .exclusion import execute
from .hint_reference import reference
from .resident import MODES, Device, molecular
from .waves import check_schedule, drain


def load(directory, names):
    devices, hashes = {}, {}
    for name in names:
        path = (directory / (name + ".so")).resolve()
        device = Device(path)
        device.path = path
        if device.max_sites != trx._native.MAX_SITES:
            raise ValueError("expected the wide constructor")
        devices[name] = device
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if len(set(hashes.values())) != len(names):
        raise ValueError("need distinct builds")
    return devices, hashes


def orders(names):
    # Alternate forward and reverse offsets, rotating the start by one.
    size = len(names)
    offsets = [-(i + 1) // 2 if i % 2 else i // 2 for i in range(size)]
    for start in range(size):
        yield [names[(start + j) % size] for j in offsets]


def compare(devices, names, p, w, mode, expected, repeats, audit):
    n = p.shape[1]
    stats, results = {}, {}
    for name in names:
        _, s = execute(devices[name], p, w, mode, n, expected)
        if mode != "single" and s[0, 0]:
            raise ValueError(f"unexpected recovery on {name}/{mode}: {s}")
        stats[name] = s
        r = dict(status=int(s[0, 0]), finite=int(s[0, 1]), retries=int(s[0, 2]), ns=[])
        if audit:
            gpu = devices["audit_" + name]
            _, other = execute(gpu, p, w, mode, n, expected)
            r["schedule"], r["searches"] = drain(gpu)
            np.testing.assert_array_equal(other, s)
            if not r["status"]:
                widths = {
                    "wide": 96,
                    "w96": 96,
                    "w112": 112,
                    "w128": 128,
                    "g224": 224,
                    "g256": 256,
                    "s256": 256,
                    "pack": 256,
                    "fetch": 256,
                    "round": 256,
                    "defer": 256,
                    "split": 256,
                    "s224": 224,
                    "overlay": 128,
                }
                check_schedule(f"b{widths.get(name, 64)}", r["schedule"], n)
            _, cut = execute(devices[name], p, w, mode, min(257, n), expected)
            r["cut"] = int(cut[0, 0])
            if mode != "single" and r["cut"]:
                raise ValueError("cut required recovery")
        results[name] = r
    for _ in range(repeats):
        for order in orders(names):
            for name in order:
                elapsed, other = execute(devices[name], p, w, mode, n, expected)
                np.testing.assert_array_equal(other, stats[name])
                results[name]["ns"].append(elapsed)
    return results


def run(args):
    names = args.builds
    libs = names + ["audit_" + k for k in names] if args.audit else names
    devices, programs = load(args.directory, libs)
    with np.load(args.input, allow_pickle=False) as data:
        n = len(data["points"])
    x, y = molecular(args.input, args.weighted, 1, n)
    for bits in args.bits:
        p = x if bits == 64 else x.astype("f4")
        w = y if bits == 64 or y is None else y.astype("f4")
        ref, expected, disputes = reference(p, w)
        raw = p.tobytes() + (b"" if w is None else w.tobytes())
        row = dict(
            input=args.input.name,
            n=n,
            batch=1,
            bits=bits,
            weighted=args.weighted,
            programs=programs,
            native=trx.provider_info().native_sha256,
            input_digest=hashlib.sha256(raw).hexdigest(),
            geometry=expected,
            cells=len(ref[0][0]),
            hidden=len(ref[0][1]),
            disputes=disputes,
            results={},
        )
        for mode in MODES if bits == 32 else MODES[1:]:
            dtype = "f4" if mode == "single" else "f8"
            row["results"][mode] = compare(
                devices,
                names,
                p.astype(dtype, copy=False),
                None if w is None else w.astype(dtype, copy=False),
                mode,
                expected,
                args.repeats if bits == 64 else 0,
                args.audit,
            )
        print(json.dumps(row), flush=True)


def report(paths):
    for path in paths:
        for row in map(json.loads, path.read_text().splitlines()):
            if row["bits"] != 64:
                continue
            for mode, builds in row["results"].items():
                print(
                    row["input"],
                    row["weighted"],
                    mode,
                    *(f"{k}={median(r['ns']) / 1e6:.2f}" for k, r in builds.items()),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--report", type=Path, nargs="+")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--bits", type=int, nargs="+", choices=(32, 64), default=[64])
    parser.add_argument("--weighted", action="store_true")
    parser.add_argument("--builds", nargs="+")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.report:
        report(args.report)
    elif not args.directory or not args.input or not args.builds or args.repeats < 1:
        parser.error("choose an input, directory, builds and positive repeat count")
    else:
        run(args)
