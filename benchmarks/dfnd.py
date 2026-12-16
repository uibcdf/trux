"""Opt-in TopoMT consumer probe. Run only in an isolated single-threaded process."""

import argparse
import hashlib
import json
import resource
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import tetrarex as trx
import topomt.delaunay_mesh as module
from topomt.dfnd.graph import DelaunayFlowNetwork


def build(points, radii, candidate):
    # Substitute only the ordinary triangulation call in this process.
    # Bypass method credit symmetrically to avoid attributing TetraRex to Qhull.
    seen = []

    def receive(method, func, *args, **kwargs):
        if method != "qhull" or func is not module.Delaunay or kwargs:
            raise ValueError("unexpected TopoMT call contract")
        (points_nm,) = args
        seen.append(method)
        if not candidate:
            return func(points_nm)
        mesh = trx.delaunay_nm(points_nm)
        return SimpleNamespace(
            simplices=mesh.oriented_simplices, neighbors=mesh.neighbors
        )

    with patch.object(module, "scientific_call", receive):
        start = perf_counter_ns()
        graph = DelaunayFlowNetwork.from_coordinates_and_radii(points, radii)
        elapsed = perf_counter_ns() - start
    if seen != ["qhull"]:
        raise ValueError("the intended triangulation was not exercised exactly once")
    return graph, elapsed


def normalized(graph):
    # Align rows by input atoms and face slots by opposite atom. Retain the
    # neighbor sentinel while translating both endpoints to canonical rows.
    rows = np.lexsort(graph.tetra_atoms.T[::-1])
    ids = np.empty(len(rows) + 1, dtype=int)
    ids[rows] = np.arange(len(rows))
    ids[-1] = -1
    slots = graph.mesh.oriented_simplices[rows].argsort(axis=1)

    def ordered(a):
        return np.take_along_axis(a[rows], slots, axis=1)

    return dict(
        cells=graph.tetra_atoms[rows],
        neighbors=ids[ordered(graph.simplex_neighbors)],
        atom_indices=graph.atom_indices_map,
        gates=ordered(graph.face_r_gates_per_tet_face),
        intrusion=ordered(graph.face_intrusion_suspect_per_tet_face),
        residence=graph.tetra_residence[rows],
        centers=graph.tetra_residence_centers[rows],
        kind=np.asarray(graph.tetra_residence_kind)[rows],
        solvent=graph.tetra_volume_solvent_estimate[rows],
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "angstrom_npz", type=Path, help="points and radii, both in angstroms"
    )
    ap.add_argument("--sites", type=int, default=512)
    ap.add_argument("--rounds", type=int, default=4)
    args = ap.parse_args()
    with np.load(args.angstrom_npz, allow_pickle=False) as data:
        if not (4 <= args.sites <= len(data["points"]) and args.rounds >= 1):
            ap.error("invalid site or round count")
        points, radii = (
            np.ascontiguousarray(data[k][: args.sites], dtype=float)
            for k in ("points", "radii")
        )
    times = {"qhull": [], "tetrarex": []}
    expected = None
    for r in range(-1, args.rounds):
        for name in list(times) if r % 2 == 0 else list(reversed(times)):
            graph, elapsed = build(points, radii, name == "tetrarex")
            result = normalized(graph)
            if expected is None:
                expected = result
            for key, v in result.items():
                if v.dtype.kind == "f":
                    np.testing.assert_allclose(
                        v,
                        expected[key],
                        rtol=1e-12,
                        atol=1e-14,
                        equal_nan=True,
                        err_msg=key,
                    )
                else:
                    np.testing.assert_array_equal(v, expected[key], err_msg=key)
            if r >= 0:
                times[name].append(elapsed)
            del graph, result
    print(
        json.dumps(
            dict(
                sites=len(points),
                cells=len(expected["cells"]),
                elapsed_ns=times,
                median_ms={k: np.median(v) / 1e6 for k, v in times.items()},
                native=hashlib.sha256(
                    Path(trx._native.__file__).read_bytes()
                ).hexdigest(),
                input_sha256=hashlib.sha256(
                    points.tobytes() + radii.tobytes()
                ).hexdigest(),
                verified=list(expected),
                process_peak_kib_linux=resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss,
            )
        )
    )


if __name__ == "__main__":
    main()
