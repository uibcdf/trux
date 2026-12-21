"""Measure and cross-check one-worker closed-cell queries on a prepared NumPy array."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import trux as trx


def sample(operation, repeats):
    values = []
    for _ in range(repeats):
        start = perf_counter()
        result = operation()
        values.append(perf_counter() - start)
        del result
    return median(values)


def verify_vertices(mesh, vertices, result):
    for i, site in enumerate(vertices):
        start, stop = result.offsets[i : i + 2]
        support = mesh.simplices == site
        cells = np.flatnonzero(support.any(axis=1))
        masks = 15 ^ (1 << support[cells].argmax(axis=1))
        order = np.argsort(result.cells[start:stop])
        np.testing.assert_array_equal(result.cells[start:stop][order], cells)
        np.testing.assert_array_equal(result.zero_masks[start:stop][order], masks)
        hull = (mesh.neighbors[cells] < 0) & ~support[cells]
        assert result.status[i] == (2 if hull.any() else 1)


def main(path):
    points = np.load(path)
    topology = {"simplices", "neighbors"}
    locate = topology | {"locator"}
    build_s = sample(lambda: trx.triangulate(points, outputs=topology), 5)
    build_locator_s = sample(lambda: trx.triangulate(points, outputs=locate), 5)
    mesh = trx.triangulate(points, outputs=locate)
    rng = np.random.default_rng(2026)
    vertices = rng.choice(len(points), size=min(len(points), 96), replace=False)
    vertex_queries = points[vertices]
    rows = rng.choice(
        len(mesh.simplices), size=min(len(mesh.simplices), 96), replace=False
    )
    centers = points[mesh.simplices[rows]].mean(axis=1)
    verify_vertices(mesh, vertices, mesh.locate_incident(vertex_queries))
    interiors = mesh.locate_incident(centers)
    np.testing.assert_array_equal(interiors.cells, rows)
    assert not interiors.zero_masks.any() and (interiors.status == 1).all()
    print(
        json.dumps(
            {
                "sites": len(points),
                "cells": len(mesh.simplices),
                "input_sha256": hashlib.sha256(points.tobytes()).hexdigest(),
                "native_sha256": trx.provider_info().native_sha256,
                "build_s": build_s,
                "build_locator_s": build_locator_s,
                "retained_bytes": mesh.locator.nbytes,
                "single_interior_s": sample(
                    lambda: mesh.locate_incident(centers[:1]), 101
                ),
                "single_interpolation_s": sample(lambda: mesh.locate(centers[:1]), 101),
                "centers": len(centers),
                "center_batch_s": sample(lambda: mesh.locate_incident(centers), 11),
                "vertices": len(vertices),
                "vertex_hits": len(mesh.locate_incident(vertex_queries).cells),
                "vertex_batch_s": sample(
                    lambda: mesh.locate_incident(vertex_queries), 11
                ),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("points", type=Path)
    main(parser.parse_args().points)
