"""Test one additional hop from precomputed site hints on independent meshes."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np
import trux as trx

from .exclusion import execute
from .hint_reference import reference
from .hint_report import inspections
from .local import audit_counts
from .local_report import check_counts
from .resident import MODES, Device, control, molecular
from .resident_controls import check

ROUTES = ("h8", "n8")
NAMES = (*ROUTES, *("audit_" + name for name in ROUTES))


def load(directory):
    devices, hashes = {}, {}
    for name in NAMES:
        path = (directory / (name + ".so")).resolve()
        device = Device(path)
        device.path = path
        if device.max_sites != trx._native.MAX_SITES:
            raise ValueError("expected the wide constructor")
        devices[name] = device
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if len(set(hashes.values())) != len(NAMES):
        raise ValueError("duplicate build")
    return devices, hashes


def compare(devices, p, w, mode, expected, rounds):
    states, results = {}, {}
    n = p.shape[1]
    for name in ROUTES:
        _, stats = execute(devices[name], p, w, mode, n, expected)
        gpu = devices["audit_" + name]
        _, resumed = execute(gpu, p, w, mode, 128, expected)
        counts = audit_counts(gpu)
        if not np.array_equal(stats, resumed):
            raise ValueError("launch cut or audit changed results")
        if mode != "single" and stats[:, 0].any():
            raise ValueError("unexpected recovery")
        states[name] = stats
        results[name] = dict(
            device=int((stats[:, 0] == 0).sum()),
            retries=int(stats[:, 2].sum()),
            checks=counts,
            ns=[],
        )
    if mode != "single":
        for field in ("active", "conflicts", "searches", "hidden"):
            if len({row["checks"][field] for row in results.values()}) != 1:
                raise ValueError("different cavity geometry")
    for i in range(rounds):
        for name in ROUTES[:: -1 if i % 2 else 1]:
            ns, stats = execute(devices[name], p, w, mode, 128, expected)
            if not np.array_equal(states[name], stats):
                raise ValueError("unstable decisions")
            results[name]["ns"].append(ns)
    return results


def run(args):
    devices, programs = load(args.directory)
    common = dict(programs=programs, native=trx.provider_info().native_sha256)
    if not args.input:
        for weighted in (False, True):
            for mode in MODES:
                rows = {k: check(devices[k], weighted, mode) for k in ROUTES}
                print(json.dumps(dict(**common, controls=rows)), flush=True)
        return
    for weighted in (False, True):
        x, y = molecular(args.input, weighted, args.batch, args.sites)
        for bits in (32, 64):
            p = x.astype("f4") if bits == 32 else x
            w = y.astype("f4") if bits == 32 and y is not None else y
            ref, expected, disputes = reference(p, w)
            packed = p.tobytes() + (b"" if w is None else w.tobytes())
            results = {}
            for mode in MODES if bits == 32 else MODES[1:]:
                dt = "f4" if mode == "single" else "f8"
                results[mode] = compare(
                    devices,
                    p.astype(dt, copy=False),
                    None if w is None else w.astype(dt, copy=False),
                    mode,
                    expected,
                    args.rounds if bits == 64 else 0,
                )
            row = dict(
                **common,
                case=args.input.name,
                bits=bits,
                weighted=weighted,
                batch=args.batch,
                sites=args.sites,
                geometry=expected,
                inputs=hashlib.sha256(packed).hexdigest(),
                disputes=disputes,
                cells=sum(len(c) for c, _ in ref),
                hidden=sum(len(h) for _, h in ref),
                results=results,
            )
            print(json.dumps(row), flush=True)


def measure_host(args):
    digest = hashlib.sha256(args.control.read_bytes()).hexdigest()
    for weighted in (False, True):
        p, w = molecular(args.input, weighted, args.batch, args.sites)
        ref, expected, disputes = reference(p, w)
        packed = p.tobytes() + (b"" if w is None else w.tobytes())
        print(
            json.dumps(
                dict(
                    case=args.input.name,
                    weighted=weighted,
                    batch=args.batch,
                    sites=args.sites,
                    inputs=hashlib.sha256(packed).hexdigest(),
                    geometry=expected,
                    disputes=disputes,
                    control=digest,
                    native=trx.provider_info().native_sha256,
                    ns=control(args.control, p, w, ref, args.rounds),
                )
            ),
            flush=True,
        )


def smoke(directory):
    from .local_controls import smoke as sample

    devices, _ = load(directory)
    for mode in MODES:
        p, w = sample(mode)
        _, expected, _ = reference(p, w)
        _, stats = execute(devices["n8"], p, w, mode, 7, expected)
        _, audited = execute(devices["audit_n8"], p, w, mode, 21, expected)
        np.testing.assert_array_equal(stats, audited)
        print(mode, expected, audit_counts(devices["audit_n8"]))


def verify(row):
    batch, n, bits = row["batch"], row["sites"], row["bits"]
    modes = MODES if bits == 32 else MODES[1:]
    if bits not in (32, 64) or set(row["results"]) != set(modes):
        raise ValueError("wrong precision matrix")
    count = batch * inspections(n)
    for mode in modes:
        pair = row["results"][mode]
        if set(pair) != set(ROUTES):
            raise ValueError("missing route")
        for name, r in pair.items():
            check_counts(r["checks"], count)
            if (
                not 0 <= r["device"] <= batch
                or r["retries"] < 0
                or (mode != "mixed" and r["retries"])
            ):
                raise ValueError("invalid counts")
            if mode != "single":
                if r["device"] != batch or r["checks"]["searches"] != count:
                    raise ValueError("incomplete search")
                if r["checks"] != row["results"]["double"][name]["checks"]:
                    raise ValueError("traversal changed with precision")
            if (
                (bits == 64) != bool(r["ns"])
                or len(r["ns"]) % 2
                or any(t <= 0 for t in r["ns"])
            ):
                raise ValueError("invalid paired timings")
        if mode != "single":
            for field in ("active", "conflicts", "searches", "hidden"):
                if len({r["checks"][field] for r in pair.values()}) != 1:
                    raise ValueError("different cavity geometry")
        if len(pair["h8"]["ns"]) != len(pair["n8"]["ns"]):
            raise ValueError("unpaired timings")


def report(files, host):
    hashes = set()

    def key(row):
        return tuple(row[k] for k in ("case", "weighted", "batch", "sites"))

    def records(path):
        return map(json.loads, path.read_text().splitlines())

    cpu = {}
    if host:
        programs = set()
        for r in records(host):
            if key(r) in cpu:
                raise ValueError("duplicate CPU data")
            cpu[key(r)] = r
            programs.add((r["native"], r["control"]))
        if len(programs) != 1:
            raise ValueError("inconsistent CPU builds")
    seen = {}
    for path in files:
        for row in records(path):
            verify(row)
            hashes.add((row["native"], *(row["programs"][k] for k in NAMES)))
            k = key(row)
            seen_bits = seen.setdefault(k, set())
            if row["bits"] in seen_bits:
                raise ValueError("duplicate request")
            seen_bits.add(row["bits"])
            if row["bits"] != 64:
                continue
            best = "-"
            if host:
                r = cpu.pop(k, None)
                if not r or any(
                    r[f] != row[f] for f in ("inputs", "geometry", "disputes")
                ):
                    raise ValueError("CPU and CUDA requests differ")
                if set(r["ns"]) != {
                    str(n) for n in (1, 2, 4) if n <= r["batch"]
                } or any(not v or min(v) <= 0 for v in r["ns"].values()):
                    raise ValueError("incomplete CPU schedules")
                best = f"{min(map(median, r['ns'].values())) / 1e6:.2f}"
            for mode in MODES[1:]:
                a, b = [row["results"][mode][k] for k in ROUTES]
                pairs = list(zip(a["ns"], b["ns"], strict=True))
                print(
                    row["case"],
                    row["batch"],
                    row["sites"],
                    row["weighted"],
                    mode,
                    a["checks"]["visited"],
                    b["checks"]["visited"],
                    best,
                    f"{median(a['ns']) / 1e6:.2f}",
                    f"{median(b['ns']) / 1e6:.2f}",
                    f"{median(100 * (1 - y / x) for x, y in pairs):.2f}%",
                    f"{sum(y < x for x, y in pairs)}/{len(pairs)}",
                )
    if cpu or any(bits != {32, 64} for bits in seen.values()):
        raise ValueError("missing precision or request")
    if len(hashes) != 1 or len(set(next(iter(hashes)))) != len(NAMES) + 1:
        raise ValueError("expected one set of distinct builds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--directory", type=Path)
    group.add_argument("--report", type=Path, nargs="+")
    group.add_argument("--control", type=Path)
    parser.add_argument("--host", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--sites", type=int, default=2048)
    parser.add_argument("--rounds", type=int, default=6)
    args = parser.parse_args()
    if args.smoke and (not args.directory or args.input):
        parser.error("--smoke needs --directory without --input")
    if args.host and not args.report:
        parser.error("--host requires --report")
    if args.report:
        report(args.report, args.host)
    elif args.rounds < 2 or args.rounds % 2 or args.sites < 128:
        parser.error("request an even number of pairs and at least 128 sites")
    elif args.control:
        if not args.input or args.rounds > 32:
            parser.error("CPU timing needs an input and at most 32 rounds")
        measure_host(args)
    elif args.smoke:
        smoke(args.directory)
    else:
        run(args)
