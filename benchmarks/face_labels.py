"""Time face labels on a prepared array and verify final faces exactly."""

import argparse
import json
import resource
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import trux as trx
from ties import integers, power, volume
from topology import canonical, digest, verify

TOPOLOGY = {"simplices", "neighbors", "neighbor_slots", "faces", "edges"}


def verify_labels(points, mesh):
    verify(mesh[:5])
    rows = mesh.simplices.tolist()
    xyz = integers(points)
    original = list(range(len(rows)))

    def root(i):
        while original[i] != i:
            original[i] = original[original[i]]
            i = original[i]
        return i

    wanted = np.empty(len(mesh.faces.vertices), dtype=np.uint8)
    for i, cell in enumerate(rows):
        tetra = [xyz[v] for v in cell]
        assert volume(*tetra) > 0
        for slot, j in enumerate(mesh.neighbors[i].tolist()):
            face = mesh.faces.ids[i, slot] - 1
            if j < 0:
                wanted[face] = 2
            elif j > i:
                opposite = mesh.neighbor_slots[i, slot]
                value, _ = power([*tetra, xyz[rows[j][opposite]]])
                assert value >= 0
                wanted[face] = value == 0
                if value == 0:
                    original[root(j)] = root(i)
    np.testing.assert_array_equal(mesh.faces.labels, wanted)
    parents = {}
    for i, row in enumerate(rows):
        parents.setdefault(root(i), set()).update(row)
    return sorted(tuple(sorted(sites)) for sites in parents.values())


def assert_matching_topology(plain, labeled):
    for field in ("simplices", "neighbors", "neighbor_slots"):
        np.testing.assert_array_equal(getattr(plain, field), getattr(labeled, field))
    for field in ("vertices", "ids"):
        np.testing.assert_array_equal(
            getattr(plain.faces, field), getattr(labeled.faces, field)
        )
        np.testing.assert_array_equal(
            getattr(plain.edges, field), getattr(labeled.edges, field)
        )


def compare_orders(points, source):
    reference = None
    records = []
    keys = np.arange(len(points), dtype=np.uint64)
    subdivisions = []
    for key_name, keys in (("coordinates", None), ("site_keys", keys)):
        mesh, report = trx.triangulate_with_report(
            points,
            tie_policy="symbolic",
            site_keys=keys,
            outputs=TOPOLOGY | {"face_labels"},
        )
        plain, trace = trx.triangulate_with_report(
            points, tie_policy="symbolic", site_keys=keys, profile="topology"
        )
        assert_matching_topology(plain, mesh)
        np.testing.assert_array_equal(trace.events, report.events)
        supports = verify_labels(points, mesh)
        if reference is None:
            reference = supports
        assert supports == reference
        subdivisions.append(set(map(tuple, canonical(mesh.simplices))))
        records.append(
            dict(
                case=source.stem,
                policy=key_name,
                sites=len(points),
                coordinates=digest(points),
                native=report.provider.native_sha256,
                cells=len(mesh.simplices),
                faces=len(mesh.faces.vertices),
                cospherical=int(np.count_nonzero(mesh.faces.labels == 1)),
                hull=int(np.count_nonzero(mesh.faces.labels == 2)),
                non_simplicial=sum(len(parent) > 4 for parent in supports),
                parents=len(supports),
                events=len(report.events),
                retained_bytes=mesh.faces.labels.nbytes,
            )
        )
    shared = len(subdivisions[0] & subdivisions[1])
    for row in records:
        print(json.dumps(dict(row, common_tetrahedra=shared)))


def measure(points, source, rounds):
    plain = trx.triangulate(points, outputs=TOPOLOGY)
    labeled = trx.triangulate(points, outputs=TOPOLOGY | {"face_labels"})
    assert_matching_topology(plain, labeled)
    supports = verify_labels(points, labeled)
    exact = labeled.faces.labels
    times = {False: [], True: []}
    for r in range(rounds):
        for labels in (False, True) if r % 2 == 0 else (True, False):
            outputs = TOPOLOGY | {"face_labels"} if labels else TOPOLOGY
            start = perf_counter()
            mesh = trx.triangulate(points, outputs=outputs)
            times[labels].append(perf_counter() - start)
            assert_matching_topology(plain, mesh)
            if labels:
                np.testing.assert_array_equal(exact, mesh.faces.labels)
            del mesh
    print(
        json.dumps(
            dict(
                case=source.stem,
                policy="strict",
                sites=len(points),
                cells=len(plain.simplices),
                faces=len(plain.faces.vertices),
                cospherical=int(np.count_nonzero(exact == 1)),
                hull=int(np.count_nonzero(exact == 2)),
                coordinates=digest(points),
                native=trx.provider_info().native_sha256,
                retained_bytes=exact.nbytes,
                parents=len(supports),
                base_ms=1000 * median(times[False]),
                labels_ms=1000 * median(times[True]),
                samples_ms=[
                    [1000 * t for t in times[labels]] for labels in (False, True)
                ],
                process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("points", type=Path)
    parser.add_argument("--symbolic", action="store_true")
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    points = np.load(args.points, allow_pickle=False)
    if args.symbolic:
        compare_orders(points, args.points)
    else:
        measure(points, args.points, args.rounds)
