"""Benchmark private CUDA construction on batches of independent small meshes."""

import argparse
import ctypes as ct
import hashlib
import json
import os
import uuid
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import trux as trx
from scipy.spatial import ConvexHull, Delaunay

MODES = ("single", "double", "mixed")
OUTPUTS = ("simplices", "hidden")


def prepare(p, weights, mode, *, max_sites=512):
    """Never narrow the caller's data implicitly, including during recovery."""
    dtype = np.float32 if mode == "single" else np.float64
    if mode not in MODES or p.ndim != 3 or p.shape[2] != 3 or p.dtype != dtype:
        raise ValueError("wrong mode, coordinates or precision")
    batch, n, _ = p.shape
    if max_sites not in (512, 1023, 40000) or not (
        1 <= batch <= 256 and 4 <= n <= max_sites and batch * n <= 262144
    ):
        raise ValueError("frame bounds")
    if weights is not None and (weights.shape != (batch, n) or weights.dtype != dtype):
        raise ValueError("weights must match the frame shape and precision")
    data = np.empty((batch, n, 4), dtype=dtype)
    data[:, :, :3] = p
    data[:, :, 3] = 0 if weights is None else weights
    mag = np.abs(data)
    if not ((mag == 0) | ((mag >= 2.0**-100) & (mag <= 2.0**100))).all():
        raise ValueError("outside the validated input range")
    return data


def cpu(p, weights):
    mesh = trx.triangulate(
        np.ascontiguousarray(p, dtype="f8"),
        weights=None if weights is None else np.ascontiguousarray(weights, dtype="f8"),
        outputs=OUTPUTS,
    )
    return mesh.simplices, mesh.hidden


def omitted(cells, n):
    if cells.min() < 0 or cells.max() >= n:
        raise ValueError("invalid vertex index")
    seen = np.zeros(n, dtype=bool)
    seen[cells] = True
    return np.flatnonzero(~seen).astype("i4")


def unpack(p, weights, meta, out, *, collect=None):
    batch, n, _ = p.shape
    stats = meta[:-1].reshape(batch, 5)
    total = int(meta[-1])
    start = 0
    for error, size, offset, count, _ in sorted(stats.tolist(), key=lambda r: r[2]):
        if error & ~31 or (error and count):
            raise ValueError("invalid recovery metadata")
        if error:
            continue
        if offset != start or not 0 < count <= size <= len(out) // batch:
            raise ValueError("invalid output range")
        start += count
    if start != total or total > len(out):
        raise ValueError("incomplete frame output")
    result = []
    for i, (error, _, offset, count, _) in enumerate(stats.tolist()):
        if error:
            result.append(cpu(p[i], None if weights is None else weights[i]))
        elif collect is not None:
            result.append(collect(out[offset : offset + count], n))
        else:
            rows = out[offset : offset + count].astype(
                np.int32, casting="safe", copy=True
            )
            result.append((rows, omitted(rows, n)))
    return result


class Device:
    def __init__(self, library):
        name = os.environ["CUDA_VISIBLE_DEVICES"]
        if not name.startswith("GPU-"):
            raise ValueError("select one physical GPU by UUID")
        self.uid = uuid.UUID(name[4:]).bytes
        module = ct.CDLL(str(library.resolve()))
        # Earlier experiment binaries have only the original 512-site ABI.
        self.max_sites = (
            module.resident_limit() if hasattr(module, "resident_limit") else 512
        )
        self.run = module.resident
        self.run.argtypes = (
            [ct.c_char_p, ct.c_void_p] + [ct.c_uint] * 6 + [ct.c_void_p] * 2
        )
        self.run.restype = ct.c_char_p

    def submit(self, p, weights, mode, step, capacity=None):
        data = prepare(p, weights, mode, max_sites=self.max_sites)
        batch, n, _ = data.shape
        capacity = 12 * n if capacity is None else capacity
        if not 1 <= step <= n or not 5 <= capacity <= 12 * n:
            raise ValueError("invalid step or capacity")
        meta = np.empty(5 * batch + 1, dtype="u4")
        out = np.empty((batch * capacity, 4), dtype="i4")
        error = self.run(
            self.uid,
            data.ctypes.data,
            batch,
            n,
            weights is not None,
            MODES.index(mode),
            step,
            capacity,
            meta.ctypes.data,
            out.ctypes.data,
        )
        if error:
            raise RuntimeError(error.decode())
        return meta, out


def canonical(cells):
    rows = np.sort(cells, axis=1)
    return rows[np.lexsort(rows.T[::-1])]


def qhull(p, w):
    p = p.astype("f8", copy=False)
    if w is None:
        return Delaunay(p).simplices
    lift = np.sum(p * p, axis=1) - w.astype("f8", copy=False)
    hull = ConvexHull(np.column_stack((p, lift)))
    return hull.simplices[hull.equations[:, 3] < 0]


def signature(p, results, reference=False, weights=None):
    """Check each oriented cell and keep frame boundaries in the digest."""
    if len(results) != len(p):
        raise ValueError("wrong frame count")
    h = hashlib.sha256()
    for i, (cells, hidden) in enumerate(results):
        if cells.dtype != np.int32 or hidden.dtype != np.int32:
            raise ValueError("unexpected index dtype")
        expected = omitted(cells, len(p[i]))
        if not np.array_equal(expected, hidden):
            raise ValueError("wrong hidden sites")
        a, b, c, d = p[i].astype("f8", copy=False)[cells].transpose(1, 0, 2)
        if not (np.sum(np.cross(b - a, c - a) * (d - a), axis=1) > 0).all():
            raise ValueError("invalid orientation")
        rows = canonical(cells)
        if reference:
            ref = canonical(qhull(p[i], None if weights is None else weights[i]))
            if not np.array_equal(ref, rows):
                raise ValueError(f"Qhull mismatch in frame {i}")
        h.update(np.array([len(rows), len(hidden)], dtype="<u4").tobytes())
        h.update(rows.tobytes())
        h.update(hidden.tobytes())
    return h.hexdigest()


def molecular(path, weighted, batch, n, seed=71832):
    rng = np.random.default_rng(seed)
    with np.load(path, allow_pickle=False) as f:
        xyz = np.asarray(f["points"], dtype="f8")
        ids = np.stack(
            [rng.choice(len(xyz), size=n, replace=False) for _ in range(batch)]
        )
        p = xyz[ids]
        if not weighted:
            return p * 0.1, None
        return p, (np.asarray(f["radii"], dtype="f8")[ids] + 1.4) ** 2


def control(program, p, w, results, repeats):
    import subprocess

    batch, n, _ = p.shape
    packet = bytearray(
        np.array([batch, n, int(w is not None), repeats], dtype="<u4").tobytes()
    )
    for i, (cells, hidden) in enumerate(results):
        packet.extend(p[i].astype("<f8").tobytes())
        if w is not None:
            packet.extend(w[i].astype("<f8").tobytes())
        packet.extend(np.array([len(cells), len(hidden)], dtype="<u4").tobytes())
        packet.extend(cells.astype("<i4", copy=False).tobytes())
        packet.extend(hidden.astype("<i4", copy=False).tobytes())
    raw = subprocess.run(
        [program.resolve()], input=packet, capture_output=True, check=True
    )
    times = {k: [] for k in (1, 2, 4) if k <= batch}
    for line in raw.stdout.splitlines():
        workers, ns = map(int, line.split())
        times[workers].append(ns)
    if any(len(row) != repeats for row in times.values()):
        raise ValueError("incomplete CPU run")
    return times


def gpu_trials(gpu, p, w, expected, repeats):
    batch, n, _ = p.shape
    # Binary32 storage has its own reference. The two wider routes use an
    # exact widening of the supplied values for this comparison.
    x = p.astype("f8", copy=False)
    y = None if w is None else w.astype("f8", copy=False)
    modes = list(MODES if p.dtype == np.float32 else MODES[1:])
    cases = [(mode, step) for mode in modes for step in (n, min(16, n - 1))]
    timings = {}
    for turn in range(repeats + 1):
        for mode, step in cases:
            a, b = (p, w) if mode == "single" else (x, y)
            start = perf_counter_ns()
            meta, out = gpu.submit(a, b, mode, step)
            submitted = perf_counter_ns()
            answer = unpack(a, b, meta, out)
            end = perf_counter_ns()
            if signature(a, answer) != expected:
                raise ValueError(f"geometry mismatch for {mode}/{step}")
            stats = meta[:-1].reshape(batch, 5)
            codes, counts = np.unique(stats[:, 0], return_counts=True)
            if np.any(stats[:, 0] & 8):
                raise ValueError("invalid cavity")
            detail = dict(
                status=dict(zip(map(str, codes), map(int, counts), strict=True)),
                retries=int(stats[:, 4].sum()),
                gpu_cells=int(meta[-1]),
            )
            key = f"{mode}-{step}"
            if not turn:
                timings[key] = dict(
                    **detail, first_ns=end - start, total_ns=[], submit_ns=[]
                )
            else:
                row = timings[key]
                if any(row[k] != v for k, v in detail.items()):
                    raise ValueError("inconsistent construction counters")
                row["total_ns"].append(end - start)
                row["submit_ns"].append(submitted - start)
        cases = cases[1:] + cases[:1]
    return timings


def benchmark(args):
    gpu = Device(args.library) if args.library else None
    binary = args.library or args.control
    binary_digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    for batch, n in [(1, 128), (128, 32), (128, 128), (64, 512)]:
        x, y = molecular(args.input, args.weighted, batch, n)
        for bits in (64, 32):
            p = x if bits == 64 else x.astype("f4")
            w = y if y is None or bits == 64 else y.astype("f4")
            results = [cpu(t, None if w is None else w[i]) for i, t in enumerate(p)]
            expected = signature(p, results, reference=True, weights=w)
            row = dict(
                input=args.input.name,
                weighted=args.weighted,
                batch=batch,
                n=n,
                bits=bits,
                input_digest=hashlib.sha256(
                    p.tobytes() + (b"" if w is None else w.tobytes())
                ).hexdigest(),
                geometry=expected,
                cells=sum(len(c) for c, _ in results),
                hidden=sum(len(h) for _, h in results),
                native=trx.provider_info().native_sha256,
                program=binary_digest,
            )
            if gpu:
                row["gpu"] = gpu_trials(gpu, p, w, expected, args.repeats)
            else:
                row["cpu_ns"] = control(binary, p, w, results, args.repeats)
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    route = parser.add_mutually_exclusive_group(required=True)
    route.add_argument("--library", type=Path)
    route.add_argument("--control", type=Path)
    parser.add_argument("--weighted", action="store_true")
    parser.add_argument("--repeats", type=int, default=5, choices=range(1, 33))
    parser.add_argument("input", type=Path)
    benchmark(parser.parse_args())
