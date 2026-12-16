"""Compare scan layouts, holding the site limit and arithmetic fixed."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trux as trx

from .exclusion import drain, execute, readback
from .resident import MODES, Device, control, cpu, molecular, signature

LAYOUTS = ("compact", "tag", "mask", "bitmap")
INDICES = ("mask", "bitmap")
SHAPES = ((1, 128), (128, 32), (128, 128), (64, 512), (64, 1023))
# Balance each position and every first-order predecessor over four rounds.
ORDERS = tuple(tuple(LAYOUTS[(i + j) % 4] for j in (0, 1, 3, 2)) for i in range(4))


def load(directory, builds=(*LAYOUTS, "audit_mask", "audit_bitmap")):
    devices = {}
    hashes = {}
    for key in builds:
        path = (directory / (key + ".so")).resolve()
        gpu = Device(path)
        gpu.path = path
        if gpu.max_sites != 1023:
            raise ValueError("all builds must use the extended workspace")
        devices[key] = gpu
        hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    if len(set(hashes.values())) != len(hashes):
        raise ValueError("expected distinct builds")
    return devices, hashes


def audit_counts(gpu):
    counters = drain(gpu)
    counters["pruned"] = int(readback(gpu, "drain_index", 1, "u8")[0])
    if counters["pruned"] > counters["skipped"]:
        raise ValueError("lost a required cell")
    return counters


def compare(devices, p, w, mode, expected, timed):
    n = p.shape[1]
    baseline = None
    checks = {}
    first = {}
    for step in (n, 16):
        for name, gpu in devices.items():
            elapsed, stats = execute(gpu, p, w, mode, step, expected)
            if step == n:
                first[name] = elapsed
            if baseline is None:
                baseline = stats
            elif not np.array_equal(stats, baseline):
                raise ValueError(
                    f"construction decisions changed for {name}/{mode}/{step}"
                )
            if name.startswith("audit_"):
                key = name.removeprefix("audit_")
                counts = audit_counts(gpu)
                if checks.setdefault(key, counts) != counts:
                    raise ValueError("resuming changed index counts")
    for k in ("skipped", "kept"):
        if checks["mask"][k] != checks["bitmap"][k]:
            raise ValueError("power filter totals differ")
    if mode != "single" and baseline[:, 0].any():
        raise ValueError("unexpected reconstruction")
    times = {name: [] for name in LAYOUTS}
    if timed:
        for order in ORDERS:
            for name in order:
                elapsed, stats = execute(devices[name], p, w, mode, 16, expected)
                if not np.array_equal(stats, baseline):
                    raise ValueError("inconsistent timing run")
                times[name].append(elapsed)
    return dict(
        checks=checks,
        device=int((baseline[:, 0] == 0).sum()),
        cells=int(baseline[:, 1].sum()),
        retries=int(baseline[:, 2].sum()),
        first_ns=first,
        total_ns=times,
    )


def reference(p, w):
    result = [cpu(t, None if w is None else w[i]) for i, t in enumerate(p)]
    return result, signature(p, result, reference=True, weights=w)


def run(args, *, loader=load, comparison=compare):
    if args.directory:
        devices, programs = loader(args.directory)
    else:
        programs = {"cpu": hashlib.sha256(args.control.read_bytes()).hexdigest()}
    for batch, n in SHAPES:
        if args.sites and n != args.sites:
            continue
        x, y = molecular(args.input, args.weighted, batch, n)
        for bits in (64, 32):
            p = x if bits == 64 else x.astype("f4")
            w = y if bits == 64 or y is None else y.astype("f4")
            ref, expected = reference(p, w)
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
            )
            if args.directory:
                results = {}
                for mode in MODES if bits == 32 else MODES[1:]:
                    dtype = "f4" if mode == "single" else "f8"
                    results[mode] = comparison(
                        devices,
                        p.astype(dtype, copy=False),
                        None if w is None else w.astype(dtype, copy=False),
                        mode,
                        expected,
                        bits == 64,
                    )
                row["results"] = results
            else:
                row["cpu_ns"] = control(args.control, p, w, ref, len(ORDERS))
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    route = parser.add_mutually_exclusive_group(required=True)
    route.add_argument("--directory", type=Path)
    route.add_argument("--control", type=Path)
    parser.add_argument("--weighted", action="store_true")
    parser.add_argument("--sites", type=int, choices=sorted({n for _, n in SHAPES}))
    parser.add_argument("input", type=Path)
    run(parser.parse_args())
