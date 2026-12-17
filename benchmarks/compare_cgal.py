"""Compare one-core NumPy calls with an independent CGAL extension."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import scipy
import trux as trx
from scipy.spatial import ConvexHull, Delaunay

from benchmarks.resolve_flip import resolve
from benchmarks.topology import canonical, digest


def clouds(n, seed):
    """Fixed sites per geometry, shared by both metric requests."""
    rng = np.random.default_rng([seed, n])
    uniform = rng.random((n, 3))
    centers = rng.random((8, 3))
    clusters = centers[rng.integers(8, size=n)] + 0.035 * rng.standard_normal((n, 3))
    slab = rng.random((n, 3)) * [1.0, 1.0, 0.005]
    shell = rng.standard_normal((n, 3))
    shell /= np.linalg.norm(shell, axis=1, keepdims=True)
    shell *= rng.uniform(0.997, 1.003, (n, 1))
    weights = rng.uniform(0, 2 * n ** (-2 / 3), n)
    for name, points in (
        ("uniform", uniform),
        ("clusters", clusters),
        ("slab", slab),
        ("shell", shell),
    ):
        yield name, points, weights


def prepared(path):
    with np.load(path, allow_pickle=False) as data:
        xyz, r = (
            np.ascontiguousarray(data[k], dtype="=f8") for k in ("points", "radii")
        )
    if r.ndim != 1 or xyz.shape != (len(r), 3):
        raise ValueError("expected positions and radii in angstroms")
    return xyz, (r + 1.4) ** 2


def lower_hull(points, weights):
    lifted = np.column_stack((points, (points * points).sum(axis=1) - weights))
    hull = ConvexHull(lifted)
    return canonical(hull.simplices[hull.equations[:, 3] < 0])


def reference(points, weights):
    if weights is None:
        return canonical(Delaunay(points).simplices), None
    direct = lower_hull(points, weights)
    shift = (points.min(axis=0) + points.max(axis=0)) / 2
    centered = lower_hull(points - shift, weights)
    if np.array_equal(direct, centered):
        return direct, None
    cells, audit = resolve(points, weights, direct, centered)
    audit.update(
        direct=digest(direct.astype("<u8")), centered=digest(centered.astype("<u8"))
    )
    return cells, audit


def trux_mesh(points, weights):
    mesh = trx.triangulate(points, weights=weights, threads=1, execution="cpu")
    return mesh.simplices if weights is None else (mesh.simplices, mesh.hidden)


def check(result, points, weighted, expected):
    """Check the whole request, including orientation or sorted hidden sites."""
    cells, hidden = result if weighted else (result, None)
    if cells.dtype != np.int32 or cells.shape != expected.shape or not cells.size:
        raise ValueError("wrong cell layout")
    if cells.min() < 0 or cells.max() >= len(points):
        raise ValueError("vertex out of range")
    if weighted:
        np.testing.assert_array_equal(cells, expected)
        omitted = np.setdiff1d(np.arange(len(points), dtype=np.int32), expected)
        np.testing.assert_array_equal(hidden, omitted, strict=True)
        return len(omitted)
    np.testing.assert_array_equal(canonical(cells), expected)
    determinants = np.linalg.det(points[cells[:, 1:]] - points[cells[:, :1]])
    if not np.all(determinants > 0):
        raise ValueError("bad cell orientation")
    if len(np.unique(cells)) != len(points):
        raise ValueError("omitted ordinary site")
    return 0


def compare(name, points, weights, cgal, rounds):
    """One warm-up, then alternate first position. Never time validation."""
    weighted = weights is not None
    inputs = (points, weights) if weighted else (points,)
    before = digest(*inputs)
    expected, audit = reference(points, weights)
    methods = [("trux", trux_mesh), ("cgal", cgal)]
    samples = {engine: [] for engine, _ in methods}
    for i in range(-1, rounds):
        for engine, build in methods[:: -1 if i % 2 else 1]:
            start = perf_counter_ns()
            result = build(points, weights)
            elapsed = perf_counter_ns() - start
            hidden = check(result, points, weighted, expected)
            del result
            if before != digest(*inputs):
                raise ValueError(f"{engine} mutated input buffers")
            if i >= 0:
                samples[engine].append(elapsed)
    return dict(
        case=name,
        profile="regular" if weighted else "minimal",
        sites=len(points),
        inputs=before,
        flip=audit,
        cells=len(expected),
        canonical=digest(expected.astype("<u8")),
        hidden=hidden,
        elapsed_ns=samples,
        median_ms={key: median(row) / 1e6 for key, row in samples.items()},
    )


def binary(module):
    return hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()


def main():
    import _trux_cgal as cgal

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--sizes", type=int, nargs="*", default=[1024, 8192])
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument(
        "--case", action="append", nargs=2, default=[], metavar=("NAME", "NPZ")
    )
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2:
        parser.error("an even number of rounds is required")
    if not (args.sizes or args.case) or any(n < 5 for n in args.sizes):
        parser.error("supply cases or sizes of at least five sites")
    if len(os.sched_getaffinity(0)) != 1:
        parser.error("pin this process to one logical CPU")
    identity = dict(
        python=sys.version.split()[0],
        trux=trx.__version__,
        cgal=cgal.version,
        scipy=scipy.__version__,
        numpy=np.__version__,
        native=binary(trx._native),
        adapter=binary(cgal),
        cpu=next(iter(os.sched_getaffinity(0))),
    )

    def run(name, xyz, w, seed=None):
        for weights in (None, w):
            row = compare(name, xyz, weights, cgal.triangulate, args.rounds)
            print(json.dumps(dict(**identity, seed=seed, **row)), flush=True)

    for n in args.sizes:
        for name, xyz, w in clouds(n, args.seed):
            run(name, xyz, w, args.seed)
    for name, path in args.case:
        run(name, *prepared(path))


if __name__ == "__main__":
    main()
