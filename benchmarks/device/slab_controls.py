"""Exercise projection boundaries, inactive indices and strict recovery."""

import argparse
import json
from pathlib import Path

import numpy as np
import trux as trx

from .exclusion import execute
from .resident import MODES
from .resident_controls import check
from .slabs import INDICES, audit_counts, load, reference


def samples(weighted, mode):
    dtype = "f4" if mode == "single" else "f8"
    rng = np.random.default_rng(3798)
    p = rng.uniform(-7.8, 7.8, (3, 65, 3)).astype(dtype)
    # Place sites on both sides of bin cuts, including the cuts themselves.
    # Vary the other coordinates to keep the sites distinct.
    for i in range(3):
        p[i, :, i] += 10
        p[i, 0, i] = 2
        p[i, 1, i] = 18
        x = np.arange(4, 17, 2, dtype=dtype)
        p[i, 4:25, i] = np.concatenate(
            (x, np.nextafter(x, -np.inf), np.nextafter(x, np.inf))
        )
    w = rng.uniform(-8, 9, (3, 65)).astype(dtype) if weighted else None
    yield "cuts", p, w
    shifted = p.copy()
    shifted[:, -1, 1] = 1100
    yield "coordinate_guard", shifted, w
    if weighted:
        high = w.copy()
        high[:, -1] = 2**21
        yield "weight_guard", p, high
    # The last site shadows an initially visible interior vertex.
    if weighted:
        interior = p.copy()
        for i in range(3):
            interior[i, :, i] -= 10
        interior[:, 0] = 0
        interior[:, -1] = [0.25, 0.125, 0.125]
        heavy = w.copy()
        heavy[:, 0] = 10
        heavy[:, -1] = 800
        yield "removed", interior, heavy


def validate(devices, weighted, mode):
    small = {}
    for key in ("tag", *INDICES):
        small[key] = check(devices[key], weighted, mode)
        if small[key] != small["tag"]:
            raise ValueError("small control mismatch")
    records = {}
    for kind, p, w in samples(weighted, mode):
        ref, expected = reference(p, w)
        if kind == "removed" and not all(0 in h for _, h in ref):
            raise ValueError("missing hidden site")
        reference_stats = None
        results = {}
        for step in (7, 65):
            for name, gpu in devices.items():
                _, stats = execute(gpu, p, w, mode, step, expected)
                if reference_stats is None:
                    reference_stats = stats
                elif not np.array_equal(reference_stats, stats):
                    raise ValueError("step or route changed status")
                if name.startswith("audit_"):
                    counts = audit_counts(gpu)
                    if kind.endswith("guard") and counts["pruned"] != 0:
                        raise ValueError("unbounded projection used")
                    if kind == "cuts" and mode != "single" and not counts["pruned"]:
                        raise ValueError("inactive index")
                    if counts != results.setdefault(name, counts):
                        raise ValueError("step changed counts")
        records[kind] = dict(
            geometry=expected,
            checks=results,
            device=int((reference_stats[:, 0] == 0).sum()),
        )
    return dict(**small["tag"], cases=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    devices, hashes = load(parser.parse_args().directory)
    for weighted in (False, True):
        for mode in MODES:
            print(
                json.dumps(
                    dict(
                        **validate(devices, weighted, mode),
                        programs=hashes,
                        native=trx.provider_info().native_sha256,
                    )
                ),
                flush=True,
            )
