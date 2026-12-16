"""Measure complete calls with client-specific outputs on prepared arrays."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import tetrarex as trx
from topology import canonical, digest, verify


def buffers(result):
    for item in result:
        if isinstance(item, np.ndarray):
            yield item
        elif isinstance(item, tuple):
            yield from item


def validate(result, expected):
    actual = tuple(buffers(result))
    if len(actual) != len(expected):
        raise AssertionError("wrong output set")
    for x, y in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(x, y, strict=True)
    return sum(a.nbytes for a in actual)


def measure(points, radii, threads, rounds, queries):
    p = points * 0.1
    weights = (radii + 1.4) ** 2
    full = trx.delaunay_nm(p, faces=True, edges=True)
    sha = verify(full)
    cells, neighbors, slots, faces, edges = full
    boundary = faces.vertices[faces.ids[neighbors == -1] - 1]
    regular = trx.regular_angstrom(points, weights)
    raw = trx.triangulate(points, weights=weights, profile="minimal").simplices
    np.testing.assert_array_equal(canonical(raw), regular.simplices)

    # The reference wrappers own their inputs, and supply byte-for-byte
    # comparison arrays. The fast path borrows inputs synchronously.
    routes = {
        "minimal": (lambda: trx.triangulate(p, threads=threads), (cells,)),
        "connectivity": (
            lambda: trx.triangulate(p, profile="connectivity", threads=threads),
            (cells, neighbors, slots),
        ),
        "topology": (
            lambda: trx.triangulate(p, profile="topology", threads=threads),
            tuple(buffers(full)),
        ),
        "boundary": (
            lambda: trx.triangulate(p, outputs=["boundary_faces"], threads=threads),
            (boundary,),
        ),
        "custom": (
            lambda: trx.triangulate(
                p, outputs=["simplices", "neighbors", "boundary_faces"], threads=threads
            ),
            (cells, neighbors, boundary),
        ),
        "weighted_minimal": (
            lambda: trx.triangulate(
                points, weights=weights, profile="minimal", threads=threads
            ),
            (raw,),
        ),
        "regular": (
            lambda: trx.triangulate(points, weights=weights, threads=threads),
            tuple(regular),
        ),
        "interpolation": (
            lambda: trx.triangulate(p, profile="interpolation", threads=threads),
            (),
        ),
    }
    if threads == 1:
        routes["snapshot_connectivity"] = (
            lambda: trx.delaunay_nm(p),
            (cells, neighbors, slots),
        )
    rng = np.random.default_rng(219)
    selected = cells[rng.integers(0, len(cells), queries)]
    q = p[selected].mean(axis=1)
    names = list(routes)
    samples = {name: [] for name in names}
    samples["locate"] = []
    sizes = {}
    for r in range(-1, rounds):
        # Reverse pairs and rotate the first method.
        shift = (r // 2) % len(names)
        order = names[shift:] + names[:shift]
        for name in order if r % 2 == 0 else order[::-1]:
            call, expected = routes[name]
            start = perf_counter_ns()
            result = call()
            elapsed = perf_counter_ns() - start
            size = validate(result, expected)
            if r >= 0:
                samples[name].append(elapsed)
            if name == "interpolation":
                size = result.locator.nbytes
                start = perf_counter_ns()
                indices, coefficients = result.locate(q)
                elapsed = perf_counter_ns() - start
                if r >= 0:
                    samples["locate"].append(elapsed)
                np.testing.assert_array_equal(indices, selected)
                projected = (p[indices] * coefficients[:, :, None]).sum(axis=1)
                np.testing.assert_allclose(projected, q, atol=1e-12, rtol=1e-12)
                sizes["locate"] = indices.nbytes + coefficients.nbytes
                del indices, coefficients, projected
            sizes[name] = size
            del result
    return dict(
        sites=len(p),
        cells=len(cells),
        threads=threads,
        queries=queries,
        input_angstrom=digest(points, radii),
        canonical=sha,
        regular=digest(regular.simplices.astype("<u8")),
        native=hashlib.sha256(Path(trx._native.__file__).read_bytes()).hexdigest(),
        elapsed_ns=samples,
        median_ms={k: float(np.median(v) / 1e6) for k, v in samples.items()},
        payload_bytes=sizes,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--angstrom-npz", type=Path, help="points and radii in angstroms")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--queries", type=int, default=3000)
    args = ap.parse_args()
    if min(args.threads, args.rounds, args.queries) < 1:
        ap.error("threads, rounds and queries must be positive")
    if args.angstrom_npz:
        with np.load(args.angstrom_npz, allow_pickle=False) as arrays:
            points, radii = (
                np.ascontiguousarray(arrays[k], dtype=np.float64)
                for k in ("points", "radii")
            )
    else:
        rng = np.random.default_rng(491)
        points = rng.normal(size=(2000, 3)) * 10
        radii = rng.uniform(1.1, 1.7, len(points))
    print(json.dumps(measure(points, radii, args.threads, args.rounds, args.queries)))
