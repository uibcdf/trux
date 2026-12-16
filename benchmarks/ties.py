"""Replay the prepared ordinary controls from TetraRex issue 1 (four CPUs)."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from itertools import combinations
from math import gcd

import numpy as np
import scipy
import tetrarex as trx
from scipy.spatial import Delaunay
from topology import canonical, digest, verify

PACKET = "4fd67c7b6eed973f93c4c6e1edab3303cfdea1a0c52a4beabbaffec5f2437ecf"


def integers(points):
    ratios = [[v.as_integer_ratio() for v in row] for row in points.tolist()]
    scale = max(d for row in ratios for _, d in row)
    return [tuple(n * (scale // d) for n, d in row) for row in ratios]


def plane(a, b, c):
    x, y, z = a
    i, j, k = b[0] - x, b[1] - y, b[2] - z
    u, v, w = c[0] - x, c[1] - y, c[2] - z
    nx, ny, nz = j * w - k * v, k * u - i * w, i * v - j * u
    return nx, ny, nz, -(nx * x + ny * y + nz * z)


def side(h, p):
    return h[0] * p[0] + h[1] * p[1] + h[2] * p[2] + h[3]


def volume(a, b, c, d):
    return side(plane(a, b, c), d)


def power(points):
    # Expand the exact lift along h. Use the same global priority for
    # adjacent cells irrespective of which way we cross their common face.
    minors = [(-1) ** i * volume(*(points[:i] + points[i + 1 :])) for i in range(5)]
    value = sum(m * sum(x * x for x in p) for m, p in zip(minors, points, strict=True))
    leading = next(
        minors[i] for i in sorted(range(5), key=points.__getitem__) if minors[i]
    )
    return value, leading


def projected_area(points):
    # Monotone chain in the two retained axes. Return twice the hull area.
    def chain(seq):
        part = []
        for x, y in seq:
            while len(part) > 1:
                a, b = part[-2]
                u, v = part[-1]
                if (u - a) * (y - b) > (v - b) * (x - a):
                    break
                part.pop()
            part.append((x, y))
        return part[:-1]

    rows = sorted(points)
    polygon = chain(rows) + chain(reversed(rows))
    return sum(
        a * v - b * u
        for (a, b), (u, v) in zip(polygon, polygon[1:] + polygon[:1], strict=True)
    )


def certify(p, mesh):
    cells = mesh.simplices.tolist()
    assert len(set(map(tuple, canonical(mesh.simplices)))) == len(cells)
    np.testing.assert_array_equal(np.unique(mesh.simplices), np.arange(len(p)))
    boundary = Counter()
    edges = Counter()
    tied = 0
    for row, ids in enumerate(cells):
        tetra = [p[i] for i in ids]
        assert volume(*tetra) > 0
        for k, peer in enumerate(mesh.neighbors[row].tolist()):
            if 0 <= peer < row:
                continue
            face = ids[:k] + ids[k + 1 :]
            h = plane(*(p[i] for i in face))
            if side(h, tetra[k]) < 0:
                h = tuple(-v for v in h)
            if peer >= 0:
                apex = p[cells[peer][mesh.neighbor_slots[row, k]]]
                assert side(h, apex) < 0
                value, leading = power([*tetra, apex])
                assert value > 0 or (value == 0 and leading > 0)
                tied += value == 0
            else:
                edges.update(combinations(sorted(face), 2))
                scale = gcd(*h)
                boundary[tuple(v // scale for v in h)] += scale
    assert set(edges.values()) == {2}
    # The interior faces cancel. Every boundary triangle supports the hull.
    # Compare each plane's accumulated triangle area to its convex polygon.
    # A closed positive chain with boundary multiplicity one covers once.
    for h, factor in boundary.items():
        axis = max(range(3), key=lambda i: abs(h[i]))
        on = []
        for point in p:
            distance = side(h, point)
            assert distance >= 0
            if not distance:
                on.append(point[:axis] + point[axis + 1 :])
        assert projected_area(on) == factor * abs(h[axis])
    return dict(hull_planes=len(boundary), tied_internal_faces=tied)


def qhull(p, points, options):
    rows = Delaunay(points, qhull_options=options).simplices
    reverse = len(p) - 1 - Delaunay(points[::-1], qhull_options=options).simplices
    return dict(
        cells=len(rows),
        flat=sum(volume(*(p[i] for i in ids)) == 0 for ids in rows.tolist()),
        missing=len(p) - len(np.unique(rows)),
        same_reversed=np.array_equal(canonical(rows), canonical(reverse)),
    )


def review(points):
    record = dict(sites=len(points), coordinates=digest(points))
    try:
        strict = trx.triangulate(points, profile="topology")
    except trx.GeometryError as error:
        assert error.code == "exact_power_tie"
        record.update(
            category=error.category,
            code=error.code,
            generating_sites=error.generating_sites,
            tested_site=error.tested_site,
        )
    else:
        verify(strict[:5])
        rows = canonical(strict.simplices)
        np.testing.assert_array_equal(rows, canonical(Delaunay(points).simplices))
        symbolic, report = trx.triangulate_with_report(
            points, profile="topology", tie_policy="symbolic"
        )
        assert len(report.events) == 0
        for a, b in zip(symbolic[:3], strict[:3], strict=True):
            np.testing.assert_array_equal(a, b)
        verify(symbolic[:5])
        return dict(**record, code="accepted", cells=len(rows), support=digest(rows))
    p = integers(points)
    witness = [p[i] for i in (*record["generating_sites"], record["tested_site"])]
    assert power(witness)[0] == 0 and volume(*witness[:4]) > 0
    mesh, report = trx.triangulate_with_report(
        points, profile="topology", tie_policy="symbolic"
    )
    verify(mesh[:5])
    record.update(certify(p, mesh))
    rows = canonical(mesh.simplices)
    assert len(report.events) > 0
    for *ids, sign in report.events.tolist():
        value, leading = power([p[i] for i in ids])
        assert value == 0 and leading * sign > 0
    record.update(
        cells=len(rows),
        support=digest(rows),
        events=len(report.events),
        trace=digest(report.events),
    )
    # Only the canonical cells are compared across different schedules.
    original = np.arange(len(p), dtype=np.int32)
    for mode, n in [
        ("cpu", 1),
        ("cpu", 2),
        ("cpu_dual", 2),
        ("cpu", 4),
        ("cpu_spatial", 2),
        ("cpu_spatial", 4),
    ]:
        for ids in [original, original[::-1]]:
            result, trace = trx.triangulate_with_report(
                points[ids],
                profile="topology",
                tie_policy="symbolic",
                execution=mode,
                threads=n,
            )
            verify(result[:5])
            mapped = ids[result.simplices]
            np.testing.assert_array_equal(rows, canonical(mapped))
            assert all(volume(*(p[i] for i in cell)) > 0 for cell in mapped.tolist())
            if mode == "cpu" and n == 1 and ids is original:
                np.testing.assert_array_equal(trace.events, report.events)
    record.update(
        scipy_qt=qhull(p, points, None), qhull_qj=qhull(p, points, "Qbb Qc Q12 QJ")
    )
    return record


def run(packet):
    if not __debug__:
        raise RuntimeError("run this verifier with assertions enabled")
    with np.load(packet, allow_pickle=False) as data:
        check = sha256()
        for path in data.files:
            check.update(path.encode() + b"\0" + sha256(data[path].tobytes()).digest())
        if check.hexdigest() != PACKET:
            raise ValueError("unexpected prepared controls")
        info = trx.provider_info()
        print(
            json.dumps(
                dict(
                    packet=PACKET,
                    provider=info.provider,
                    version=info.version,
                    native=info.native_sha256,
                    scipy=scipy.__version__,
                )
            )
        )
        codes = Counter()
        for path in data.files:
            row = review(data[path])
            print(json.dumps(dict(path=path, **row)), flush=True)
            codes[row["code"]] += 1
        assert codes == dict(accepted=68, exact_power_tie=9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet")
    run(parser.parse_args().packet)
