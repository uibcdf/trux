"""Independent integer checks for disagreements on the weighted lower hull."""

from itertools import permutations
from math import prod

import numpy as np

from .resident import canonical, cpu, qhull, signature
from .resident_controls import volume
from .verify import lifted_sign


def lift(data):
    """One common power-of-two denominator, kept as Python integers."""
    ratios = [[float(v).as_integer_ratio() for v in point] for point in data]
    scale = max(d for row in ratios for _, d in row)
    rows = []
    for row in ratios:
        x, y, z, w = (a * (scale // b) for a, b in row)
        rows.append((1, x, y, z, x * x + y * y + z * z - w * scale))
    return rows


def coefficients(rows):
    # Expand the 5-by-5 lifted determinant in the query row. Each
    # permutation contributes its four fixed factors to one coefficient.
    result = [0] * 5
    for perm in permutations(range(5)):
        inversions = sum(a > b for i, a in enumerate(perm) for b in perm[i + 1 :])
        term = prod(row[perm[j]] for j, row in enumerate(rows))
        result[perm[-1]] += -term if inversions % 2 else term
    return result


def certify(points, weights, cells, raw):
    """Require exact empty spheres and an explicit witness against each extra cell."""
    data = np.column_stack((points, weights))
    lifted = lift(data)
    keep = set(map(tuple, cells.tolist()))
    other = set(map(tuple, raw.tolist()))
    accepted, rejected = [], []
    for item in sorted(keep ^ other):
        ids = list(item)
        sign = volume(data[ids, :3])
        if not sign:
            raise ValueError("flat disputed cell")
        if sign < 0:
            ids[0], ids[1] = ids[1], ids[0]
        a, b, c, d, e = coefficients([lifted[i] for i in ids])
        if e <= 0:
            raise ValueError("invalid cofactor orientation")
        witness = None
        for j, (_, x, y, z, h) in enumerate(lifted):
            if j in ids:
                continue
            det = a + b * x + c * y + d * z + e * h
            if det == 0:
                raise ValueError("unresolved exact tie")
            if det < 0:
                witness = j
                break
        if item in keep:
            if witness is not None:
                raise ValueError("strict reference has nonempty power sphere")
            accepted.append(ids)
        else:
            if witness is None or lifted_sign(data[[*ids, witness]]) != 1:
                raise ValueError("no exact witness against extra cell")
            rejected.append([*ids, witness])
    return dict(
        accepted=accepted, rejected=rejected, tests=len(accepted) * (len(data) - 4)
    )


def reference(p, w):
    ref = []
    exceptions = []
    for i, points in enumerate(p):
        weights = None if w is None else w[i]
        result = cpu(points, weights)
        ref.append(result)
        cells = canonical(result[0])
        raw = canonical(qhull(points, weights))
        if np.array_equal(cells, raw):
            continue
        if weights is None:
            raise ValueError("ordinary Qhull mismatch")
        # A change of origin preserves the exact regular triangulation.
        wide = points.astype("f8")
        centered = canonical(qhull(wide - wide[0], weights))
        if not np.array_equal(cells, centered):
            raise ValueError("centered Qhull mismatch")
        exceptions.append(dict(frame=i, **certify(points, weights, cells, raw)))
    return ref, signature(p, ref), exceptions
