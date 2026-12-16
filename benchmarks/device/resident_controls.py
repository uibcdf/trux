"""Run exact small-mesh and recovery checks on the private CUDA constructor."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import trux as trx

from .packets import adversarial
from .resident import MODES, Device, cpu, signature, unpack
from .verify import lifted_sign


def volume(rows):
    """Integer orientation of the actual represented vertices."""
    parts = [[float(x).as_integer_ratio() for x in p] for p in rows]
    scale = max(d for p in parts for _, d in p)
    a, *others = [[v * (scale // d) for v, d in p] for p in parts]
    x, y, z = [[v - u for v, u in zip(p, a, strict=True)] for p in others]
    return sum(
        x[i] * (y[(i + 1) % 3] * z[(i + 2) % 3] - y[(i + 2) % 3] * z[(i + 1) % 3])
        for i in range(3)
    )


def exact(data, cells):
    """All cells against all other sites, including hidden ones."""
    checks = 0
    for cell in cells:
        if volume(data[cell, :3]) <= 0:
            raise ValueError("nonpositive exact orientation")
        for q in range(len(data)):
            if q in cell:
                continue
            if lifted_sign(data[[*cell, q]]) != 2:
                raise ValueError("nonempty or ambiguous lifted sphere")
            checks += 1
    return checks


def cases(weighted):
    seed = np.array(
        [[0, 0, 0, 0], [2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0]], dtype="f8"
    )
    yield "seed", seed[None], None
    yield "tie", adversarial(weighted).reshape(-1, 5, 4), None
    rng = np.random.default_rng(324)
    random = rng.normal(size=(8, 9, 4))
    if not weighted:
        random[:, :, 3] = 0
    yield "random", random, None
    yield "capacity", random[:2], 5
    inside = np.array([[0.25, 0.25, 0.25, -32 if weighted else 0]])
    extra = np.array([[0.25, 0.25, 0, 0]])
    duplicate = np.array([[0, 0, 0, -32 if weighted else 0]])
    clouds = [
        np.vstack((seed, inside)),
        np.vstack((seed, inside))[[0, 1, 2, 4, 3]],
        np.vstack((seed, extra)),
        np.vstack((seed, extra))[[0, 1, 2, 4, 3]],
        np.vstack((seed, duplicate)),
        np.vstack((seed, seed[:1])),
    ]
    yield "special", np.stack(clouds), None


def check(gpu, weighted, mode):
    counts = Counter()
    reasons = Counter()
    for name, clouds, limit in cases(weighted):
        values = clouds.astype("f4" if mode == "single" else "f8")
        p = values[:, :, :3].copy()
        w = values[:, :, 3].copy() if weighted else None
        reference = []
        for i, t in enumerate(p):
            try:
                r = cpu(t, None if w is None else w[i])
            except trx.GeometryError as exc:
                reference.append(str(exc))
            else:
                counts["exact_cells"] += len(r[0])
                counts["exact_tests"] += exact(values[i], r[0])
                reference.append(signature(p[i : i + 1], [r]))
        previous = None
        for step in (1, p.shape[1]):
            meta, out = gpu.submit(p, w, mode, step, capacity=limit)
            rows = meta[:-1].reshape(-1, 5)
            # Failed frames retain the last completed launch size, which
            # depends on the step. No such scratch rows are returned.
            summary = [
                (status, 0 if status else size, count, retry)
                for status, size, _, count, retry in rows.tolist()
            ]
            if previous is not None and summary != previous:
                raise ValueError("resuming changed decisions")
            previous = summary
            ranges = []
            for i, (status, size, offset, n, retries) in enumerate(rows.tolist()):
                if status & 8 or (status and n) or (not status and not n):
                    raise ValueError("bad frame state")
                reasons[status] += 1
                counts["retries"] += retries
                if name == "capacity" and not status & 4:
                    raise ValueError("cell limit ignored")
                if name == "special":
                    if i in (2, 3) and not status & 1:
                        raise ValueError("flat insertion accepted")
                    if i >= 4 and not status & 16:
                        raise ValueError("coincident site accepted")
                # Isolate each input so a deliberate error in one frame can
                # be compared to its strict CPU error without hiding siblings.
                if n:
                    ranges.append((offset, offset + n))
                header = np.array([status, size, 0, n, retries, n], dtype="u4")
                try:
                    result = unpack(
                        p[i : i + 1],
                        None if w is None else w[i : i + 1],
                        header,
                        out[offset : offset + 12 * p.shape[1]],
                    )
                except trx.GeometryError as exc:
                    if not status or str(exc) != reference[i]:
                        raise
                    counts["rejected"] += 1
                else:
                    if signature(p[i : i + 1], result) != reference[i]:
                        raise ValueError("strict geometry mismatch")
                    counts["recovered" if status else "device"] += 1
                    if name == "special" and weighted and i < 2:
                        if status or result[0][1].tolist() != [4 - i]:
                            raise ValueError("wrong hidden site")
            start = 0
            for a, b in sorted(ranges):
                if a != start:
                    raise ValueError("overlap or gap")
                start = b
            if start != int(meta[-1]):
                raise ValueError("unclaimed rows")
    if not all(counts[k] for k in ("rejected", "recovered", "device", "exact_tests")):
        raise ValueError("missing control")
    return dict(weighted=weighted, mode=mode, counts=dict(counts), status=dict(reasons))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    gpu = Device(args.library)
    program = hashlib.sha256(args.library.read_bytes()).hexdigest()
    for weighted in (False, True):
        for mode in MODES:
            print(
                json.dumps(
                    dict(
                        **check(gpu, weighted, mode),
                        program=program,
                        native=trx.provider_info().native_sha256,
                    )
                ),
                flush=True,
            )
