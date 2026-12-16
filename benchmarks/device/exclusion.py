"""Replay complete independent meshes with optional cached ball rejection."""

import argparse
import ctypes as ct
import hashlib
import itertools
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import trux as trx

from .resident import MODES, Device, cpu, molecular, signature, unpack
from .resident_report import rows

RUNS = ("full", "ball", "compact")
ORDERS = list(itertools.permutations(RUNS))


def readback(device, symbol, shape, dtype):
    out = np.empty(shape, dtype=dtype)
    fn = getattr(ct.CDLL(str(device.path)), symbol)
    fn.argtypes = [ct.c_void_p]
    fn.restype = ct.c_int
    if fn(out.ctypes.data):
        raise RuntimeError(f"failed to read {symbol}")
    return out


def drain(device):
    kept, uncertain, conflicts, skipped = map(int, readback(device, "drain", 4, "u8"))
    if conflicts or uncertain:
        raise ValueError(
            f"skips include {conflicts} conflicts and {uncertain} uncertain signs"
        )
    return dict(kept=kept, skipped=skipped)


def execute(gpu, p, w, mode, step, expected):
    start = perf_counter_ns()
    meta, out = gpu.submit(p, w, mode, step)
    result = unpack(p, w, meta, out)
    elapsed = perf_counter_ns() - start
    if signature(p, result) != expected:
        raise ValueError("mesh mismatch")
    stats = meta[:-1].reshape(-1, 5)
    if np.any(stats[:, 0] & 8):
        raise ValueError("invalid cavity")
    return elapsed, stats[:, [0, 3, 4]]


def compare(gpus, p, w, mode, expected, old):
    n = p.shape[1]
    decisions = {}
    counters = {}
    first = {}
    times = {name: [] for name in RUNS}
    for step in (n, 16):
        for name, gpu in gpus.items():
            elapsed, stats = execute(gpu, p, w, mode, step, expected)
            if name == "audit":
                decisions[step] = drain(gpu)
            if step == n:
                counters[name] = stats
                first[name] = elapsed
            elif not np.array_equal(counters[name], stats):
                raise ValueError("launch schedule changed decisions")
    if not all(
        np.array_equal(counters["compact"], counters[key]) for key in ("ball", "audit")
    ):
        raise ValueError("compaction or audit changed decisions")
    if decisions[n] != decisions[16]:
        raise ValueError("step changed rejection counts")
    check = decisions[n]
    if mode != "single" and any(np.any(s[:, 0]) for s in counters.values()):
        raise ValueError("unexpected CPU reconstruction")
    if mode != "single":
        for order in ORDERS:
            for name in order:
                elapsed, stats = execute(gpus[name], p, w, mode, 16, expected)
                if not np.array_equal(counters[name], stats):
                    raise ValueError("repeat changed decisions")
                times[name].append(elapsed)

    def detail(name):
        s = counters[name]
        return dict(
            device=int((s[:, 0] == 0).sum()),
            cells=int(s[:, 1].sum()),
            retries=int(s[:, 2].sum()),
        )

    before, after = detail("full"), detail("compact")
    if (before["retries"], before["cells"], before["device"]) != (
        old["retries"],
        old["gpu_cells"],
        old["status"].get("0", 0),
    ):
        raise ValueError("wrong baseline")
    return dict(**check, before=before, after=after, first_ns=first, total_ns=times)


def run(directory, path, weighted):
    files = {name: directory / f"{name}.so" for name in (*RUNS, "audit")}
    programs = {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in files.items()}
    if len(set(programs.values())) != len(files):
        raise ValueError("expected distinct binaries")
    gpus = {k: Device(v) for k, v in files.items()}
    gpus["audit"].path = files["audit"].resolve()
    records = [
        r for r in rows("gpu") if r["input"] == path.name and r["weighted"] == weighted
    ]
    if len(records) != 8:
        raise ValueError("unknown input")
    for record in records:
        batch, n, bits = map(record.get, ("batch", "n", "bits"))
        p, w = molecular(path, weighted, batch, n)
        if bits == 32:
            p = p.astype("f4")
            w = None if w is None else w.astype("f4")
        data = p.tobytes() + (b"" if w is None else w.tobytes())
        if hashlib.sha256(data).hexdigest() != record["input_digest"]:
            raise ValueError("different input")
        ref = [cpu(t, None if w is None else w[i]) for i, t in enumerate(p)]
        expected = signature(p, ref, reference=True, weights=w)
        if expected != record["geometry"]:
            raise ValueError("reference geometry changed")
        results = {}
        for mode in MODES if bits == 32 else MODES[1:]:
            dtype = "f4" if mode == "single" else "f8"
            results[mode] = compare(
                gpus,
                p.astype(dtype, copy=False),
                None if w is None else w.astype(dtype, copy=False),
                mode,
                expected,
                record["gpu"][f"{mode}-16"],
            )
        print(
            json.dumps(
                dict(
                    input=path.name,
                    weighted=weighted,
                    batch=batch,
                    n=n,
                    bits=bits,
                    native=trx.provider_info().native_sha256,
                    programs=programs,
                    geometry=expected,
                    results=results,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("--weighted", action="store_true")
    args = parser.parse_args()
    run(args.directory, args.input, args.weighted)
