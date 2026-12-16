"""Replay independent controls on synthetic clouds or prepared OpenCASTp data."""

import argparse
import json
from pathlib import Path

import numpy as np
import tetrarex as trx
from scipy.spatial import ConvexHull, Delaunay
from topology import canonical, digest


def check_two_cpu(points, weights, expected):
    """Replay a certified input and reverse the second frame's atom map."""
    dual = trx.triangulate(points, weights=weights, execution="cpu_dual", threads=2)
    pair_weights = None if weights is None else (weights, weights[::-1].copy())
    first, reverse = trx.triangulate_pair(
        points, points[::-1].copy(), weights=pair_weights
    )
    np.testing.assert_array_equal(dual.simplices, first.simplices, strict=True)
    np.testing.assert_array_equal(canonical(dual.simplices), expected)
    np.testing.assert_array_equal(
        canonical(len(points) - 1 - reverse.simplices), expected
    )
    if weights is not None:
        hidden = np.setdiff1d(np.arange(len(points)), expected)
        np.testing.assert_array_equal(dual.hidden, hidden)
        np.testing.assert_array_equal(first.hidden, hidden)
        np.testing.assert_array_equal(len(points) - 1 - reverse.hidden[::-1], hidden)


def check_spatial(points, weights, expected, workers):
    """The spatial schedule may change local rows and face numbering."""
    for threads in workers:
        result = trx.triangulate(
            points, weights=weights, execution="cpu_spatial", threads=threads
        )
        if weights is None:
            np.testing.assert_array_equal(canonical(result.simplices), expected)
        else:
            np.testing.assert_array_equal(result.simplices, expected)
            np.testing.assert_array_equal(
                result.hidden, np.setdiff1d(np.arange(len(points)), expected)
            )


def stress(count, two_cpu=False, spatial=()):
    for seed in range(count):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(5, 130))
        p = rng.normal(size=(n, 3))
        if seed % 3 == 0:
            p[: n // 2, 2] = 0
        if seed % 3 == 1:
            p[: n // 2, 2] = p[:, 2].min() - 1
        w = rng.uniform(-3.0, 4.0, n)
        if seed % 7 == 0:
            w[0] = 1e3
        ordinary = trx.delaunay_nm(p, faces=True)
        np.testing.assert_array_equal(
            canonical(ordinary.oriented_simplices),
            canonical(Delaunay(p).simplices),
            err_msg=str(seed),
        )
        hull = ConvexHull(np.column_stack((p, (p * p).sum(axis=1) - w)))
        rows = hull.simplices[hull.equations[:, 3] < 0]
        result = trx.regular_angstrom(p, w)
        np.testing.assert_array_equal(
            result.simplices, canonical(rows), err_msg=str(seed)
        )
        np.testing.assert_array_equal(result.hidden, np.setdiff1d(np.arange(n), rows))
        if two_cpu:
            check_two_cpu(p, None, canonical(ordinary.oriented_simplices))
            check_two_cpu(p, w, result.simplices)
        if spatial:
            check_spatial(p, None, canonical(ordinary.oriented_simplices), spatial)
            check_spatial(p, w, result.simplices, spatial)
    print(json.dumps(dict(seeds=count, triangulations=count * 2)))


def spatial_limits(workers):
    """Exercise coplanar hull sites, an elongated cloud and the site limit."""
    rng = np.random.default_rng(44382)
    for n in (3074, 12285, 40000):
        p = rng.normal(size=(n, 3))
        w = rng.uniform(-0.002, 0.002, n)
        if n == 3074:
            p[::2, 2] = p[:, 2].min()
        if n == 12285:
            p *= [0.05, 2.0, 1.0]
        for weights in (None, w):
            if weights is None:
                expected = canonical(Delaunay(p).simplices)
            else:
                hull = ConvexHull(np.column_stack((p, (p * p).sum(axis=1) - w)))
                expected = canonical(hull.simplices[hull.equations[:, 3] < 0])
            result = trx.triangulate(p, weights=weights)
            np.testing.assert_array_equal(canonical(result.simplices), expected)
            if weights is not None:
                np.testing.assert_array_equal(
                    result.hidden, np.setdiff1d(np.arange(n), expected)
                )
            check_spatial(p, weights, expected, workers)
            print(
                json.dumps(
                    dict(
                        sites=n,
                        weighted=weights is not None,
                        workers=workers,
                        cells=len(expected),
                        canonical=digest(expected.astype("<u8")),
                    )
                )
            )


def replay(oracle, case, path, two_cpu=False, spatial=()):
    records = [json.loads(line) for line in oracle.read_text().splitlines()]
    with np.load(path, allow_pickle=False) as arrays:
        p, r = (
            np.ascontiguousarray(arrays[k], dtype="<f8") for k in ("points", "radii")
        )
    if p.shape != (len(r), 3) or r.ndim != 1:
        raise ValueError("expected points and radii in angstroms")
    header = (
        b"OCREG1|points=angstrom:f64x3|weights=angstrom^2:f64|ids=dimensionless:u64\0"
    )
    for mode in ("plain", "weighted"):
        (record,) = [x for x in records if x.get("mode") == mode and x["case"] == case]
        weights = np.zeros(len(p)) if mode == "plain" else (r + 1.4) ** 2
        packet = header + len(p).to_bytes(8, "little") + p.tobytes() + weights.tobytes()
        if digest(np.frombuffer(packet, dtype=np.uint8)) != record["packet"]:
            raise ValueError("OpenCASTp packet mismatch")
        if mode == "plain":
            rows = canonical(trx.delaunay_nm(p * 0.1, faces=True).oriented_simplices)
        else:
            mesh = trx.regular_angstrom(p, weights)
            rows = mesh.simplices
            np.testing.assert_array_equal(
                mesh.hidden, np.setdiff1d(np.arange(len(p)), rows)
            )
        sha = digest(rows.astype("<u8"))
        if len(rows) != record["cells"] or sha != record["canonical"]:
            raise ValueError(f"{case} {mode} does not match independent facets")
        if two_cpu:
            if mode == "plain":
                check_two_cpu(p * 0.1, None, rows)
            else:
                check_two_cpu(p, weights, rows)
        if spatial:
            if mode == "plain":
                check_spatial(p * 0.1, None, rows, spatial)
            else:
                check_spatial(p, weights, rows, spatial)
        print(
            json.dumps(
                dict(
                    case=case,
                    mode=mode,
                    sites=len(p),
                    cells=len(rows),
                    canonical=sha,
                    packet=record["packet"],
                )
            )
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=0)
    ap.add_argument("--oracle", type=Path)
    ap.add_argument(
        "--case", action="append", nargs=2, metavar=("NAME", "ANGSTROM_NPZ")
    )
    ap.add_argument(
        "--two-cpu", action="store_true", help="check the dual and paired paths"
    )
    ap.add_argument(
        "--spatial",
        type=int,
        nargs="+",
        choices=(2, 4),
        default=(),
        help="compare spatial construction at these worker counts",
    )
    ap.add_argument(
        "--spatial-limits", action="store_true", help="add three large spatial controls"
    )
    args = ap.parse_args()
    if args.spatial_limits and not args.spatial:
        ap.error("--spatial-limits requires --spatial")
    if bool(args.case) != bool(args.oracle) or (
        not args.case and args.seeds < 1 and not args.spatial_limits
    ):
        ap.error("provide --seeds or both --oracle and --case")
    if args.spatial_limits:
        spatial_limits(args.spatial)
    if args.seeds:
        stress(args.seeds, args.two_cpu, args.spatial)
    for name, filename in args.case or []:
        replay(args.oracle, name, Path(filename), args.two_cpu, args.spatial)
