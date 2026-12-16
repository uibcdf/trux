"""Paired timings for equivalent mesh outputs, with untimed topology checks."""

import argparse
import hashlib
import json
import resource
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import scipy
import tetrarex as trx
from scipy.spatial import Delaunay

LOCAL_FACES = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])


def digest(*arrays):
    sha = hashlib.sha256()
    for array in arrays:
        sha.update(np.ascontiguousarray(array).tobytes())
    return sha.hexdigest()


def canonical(rows):
    rows = np.sort(rows, axis=1)
    return rows[np.lexsort(rows.T[::-1])]


def unique_table(keys, width, table):
    vertices, first, inverse = np.unique(
        keys, axis=0, return_index=True, return_inverse=True
    )
    order = np.argsort(first, kind="stable")
    ids = np.empty(len(order), dtype=np.int32)
    ids[order] = np.arange(1, len(order) + 1)
    return table(vertices[order], ids[inverse].reshape(-1, width))


def reference_faces(cells):
    keys = np.sort(cells[:, LOCAL_FACES], axis=2).reshape(-1, 3)
    return unique_table(keys, 4, trx.Faces)


def reference_edges(cells):
    local = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]
    pairs = np.sort(cells, axis=1)[:, local].reshape(-1, 2)
    return unique_table(pairs, 6, trx.Edges)


def reciprocal_slots(peers):
    # Avoid one Python lookup per adjacency.
    slots = np.full(peers.shape, -1, dtype=np.int8)
    row, k = np.nonzero(peers >= 0)
    slots[row, k] = (peers[peers[row, k]] == row[:, None]).argmax(axis=1)
    return slots


def reference(points, faces, edges, raw):
    result = Delaunay(points)
    cells = result.simplices
    peers = result.neighbors
    if raw:
        return cells, peers
    slots = reciprocal_slots(peers)
    return trx.Delaunay(
        cells,
        peers,
        slots,
        reference_faces(cells) if faces else None,
        reference_edges(cells) if edges else None,
    )


def candidate(points, faces, edges, raw):
    mesh = trx.delaunay_nm(points, faces=faces, edges=edges)
    return mesh[:2] if raw else mesh


def verify(mesh):
    cells, peers = mesh[:2]
    if len(mesh) == 2:
        slots = reciprocal_slots(peers)
        faces = edges = None
    else:
        slots, faces, edges = mesh[2:]
    if not np.array_equal(peers == -1, slots == -1):
        raise ValueError("boundary slot mismatch")
    i, k = np.nonzero(peers >= 0)
    j, opposite = peers[i, k], slots[i, k]
    np.testing.assert_array_equal(peers[j, opposite], i)
    np.testing.assert_array_equal(slots[j, opposite], k)
    table = reference_faces(cells)
    np.testing.assert_array_equal(table.ids[i, k], table.ids[j, opposite])
    counts = np.bincount(table.ids.ravel())[1:]
    np.testing.assert_array_equal(counts[table.ids - 1], 1 + (peers >= 0))
    if faces:
        np.testing.assert_array_equal(faces.ids, table.ids)
        np.testing.assert_array_equal(faces.vertices, table.vertices)
    if edges:
        pairs = reference_edges(cells)
        np.testing.assert_array_equal(edges.ids, pairs.ids)
        np.testing.assert_array_equal(edges.vertices, pairs.vertices)
    return digest(canonical(cells).astype("<u8"))


def points_from(args):
    if args.angstrom_npz:
        with np.load(args.angstrom_npz, allow_pickle=False) as data:
            return np.ascontiguousarray(data["points"], dtype=np.float64) * 0.1
    return np.random.default_rng(20261215).normal(size=(args.sites, 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group()
    source.add_argument(
        "--angstrom-npz", type=Path, help="NPZ with points in angstroms"
    )
    source.add_argument("--sites", type=int, default=2000)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--faces", action="store_true")
    ap.add_argument("--edges", action="store_true")
    ap.add_argument("--raw", action="store_true", help="time only cells and neighbors")
    args = ap.parse_args()
    if args.raw and (args.faces or args.edges):
        ap.error("raw output cannot include tables")
    if args.rounds < 1:
        ap.error("rounds must be positive")
    points = points_from(args)
    methods = {"qhull": reference, "tetrarex": candidate}
    hashes = {}
    checks = set()
    samples = {name: [] for name in methods}
    for r in range(-1, args.rounds):
        for name in list(methods) if r % 2 == 0 else list(reversed(methods)):
            start = perf_counter_ns()
            mesh = methods[name](points, args.faces, args.edges, args.raw)
            elapsed = perf_counter_ns() - start
            n = len(mesh[1])
            if r < 0:
                checks.add(verify(mesh))
            else:
                samples[name].append(elapsed)
            arrays = list(mesh[:3])
            arrays.extend(a for table in mesh[3:] if table for a in table)
            sha = digest(*arrays)
            if hashes.setdefault(name, sha) != sha or len(checks) > 1:
                raise ValueError(f"mismatched output on {name} round {r}")
            del mesh, arrays
    print(
        json.dumps(
            dict(
                python=sys.version.split()[0],
                numpy=np.__version__,
                scipy=scipy.__version__,
                sites=len(points),
                cells=n,
                faces=args.faces,
                edges=args.edges,
                raw=args.raw,
                points_nm=digest(points),
                canonical=checks.pop(),
                native=hashlib.sha256(
                    Path(trx._native.__file__).read_bytes()
                ).hexdigest(),
                elapsed_ns=samples,
                median_ms={k: np.median(v) / 1e6 for k, v in samples.items()},
                process_peak_kib_linux=resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss,
            )
        )
    )


if __name__ == "__main__":
    main()
