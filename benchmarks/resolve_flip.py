"""Adjudicate a single disputed five-site lift in benchmark controls."""

from itertools import combinations

import numpy as np


def determinant(rows):
    if len(rows) == 1:
        return rows[0][0]
    return sum(
        (-1) ** i * x * determinant([r[:i] + r[i + 1 :] for r in rows[1:]])
        for i, x in enumerate(rows[0])
    )


def lifted_rows(points, weights):
    # Scale XYZ by a common power of two and power weights by its square.
    ratios = [
        [x.as_integer_ratio() for x in row]
        for row in np.column_stack((points, weights)).tolist()
    ]
    scale = max(d for row in ratios for _, d in row)
    for row in ratios:
        x, y, z, w = (a * (scale // b) for a, b in row)
        yield (1, x, y, z, x * x + y * y + z * z - w * scale)


def supporting_plane(rows, ids):
    # Expand the determinant along the query row once per candidate.
    vertices = [rows[i] for i in ids]
    cofactors = [
        (-1) ** j * determinant([r[:j] + r[j + 1 :] for r in vertices])
        for j in range(5)
    ]
    if not cofactors[4]:
        raise ValueError("flat disputed cell")
    a, b, c, d, e = cofactors
    first = None
    for i, (_, x, y, z, h) in enumerate(rows):
        if i in ids:
            continue
        value = a + b * x + c * y + d * z + e * h
        if not value:
            raise ValueError("exact tie on a disputed plane")
        if (value < 0) != (e < 0) and first is None:
            first = i
    return first


def resolve(points, weights, direct, centered):
    """Accept only one strict 2↔3 flip proved against all original sites."""
    a, b = (set(map(tuple, cells.tolist())) for cells in (direct, centered))
    left, right = a - b, b - a
    changed = left | right
    sites = sorted({i for cell in changed for i in cell})
    if (
        sorted((len(left), len(right))) != [2, 3]
        or len(sites) != 5
        or set(combinations(sites, 4)) != changed
    ):
        raise ValueError("expected exactly one 2-3 flip")
    rows = list(lifted_rows(points, weights))
    rejected = []
    accepted = set()
    for cell in sorted(changed):
        witness = supporting_plane(rows, cell)
        if witness is None:
            accepted.add(cell)
        else:
            rejected.append(dict(cell=cell, below=witness))
    if accepted != left and accepted != right:
        raise ValueError("neither proposal has the exact supporting cells")
    take_direct = accepted == left
    return (direct if take_direct else centered), dict(
        selected="direct" if take_direct else "centered",
        supported=sorted(accepted),
        rejected=rejected,
    )
