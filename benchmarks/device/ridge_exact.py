"""Independent integer replay of one round on 32 old and 64 proposed sites."""

from collections import defaultdict
from itertools import combinations

import numpy as np

from .hint_reference import coefficients, lift, reference

PREFIX = 32
RAY = -1


def sites(seed, weighted, dtype):
    rng = np.random.default_rng(seed)
    points = rng.uniform(-4, 4, (96, 3))
    points[PREFIX] = [12, -11, 15]
    points[PREFIX + 1] = points[:PREFIX].mean(axis=0)
    weights = rng.uniform(-0.5, 0.5, 96) if weighted else np.zeros(96)
    if weighted:
        weights[PREFIX + 1] = -256
    return points.astype(dtype), weights.astype(dtype)


def facets(p, w, ids):
    # Include the vertical facets over the boundary of the projected mesh.
    meshes, _, disputes = reference(p[None, ids], None if w is None else w[None, ids])
    if disputes:
        raise ValueError("unexpected disagreement in integer replay")
    finite = {tuple(sorted(cell)) for cell in np.asarray(ids)[meshes[0][0]].tolist()}
    incidence = defaultdict(int)
    for cell in finite:
        for f in combinations(cell, 3):
            incidence[f] += 1
    if not set(incidence.values()) <= {1, 2}:
        raise ValueError("nonmanifold boundary")
    return finite | {(RAY, *f) for f, count in incidence.items() if count == 1}


def evaluate(plane, point):
    return sum(a * b for a, b in zip(plane, point, strict=True))


def support(points, cell, existing):
    plane = coefficients([points[i] for i in cell])
    signs = [evaluate(plane, points[i]) for i in existing if i not in cell]
    if max(signs) < 0:
        return tuple(-a for a in plane)
    if min(signs) <= 0:
        raise ValueError("invalid or non-strict support")
    return tuple(plane)


def replay(seed, weighted, dtype):
    p, w = sites(seed, weighted, dtype)
    # All finite and vertical supports use the same projective coordinates.
    points = lift(np.column_stack((p, w))) + [(0, 0, 0, 0, 1)]
    old = list(range(PREFIX))
    original = facets(p, w if weighted else None, old)
    planes = {c: support(points, c, [*old, RAY]) for c in original}
    neighbors = defaultdict(list)
    for c in sorted(original):
        for ridge in combinations(c, 3):
            neighbors[ridge].append(c)
    if any(len(pair) != 2 for pair in neighbors.values()):
        raise ValueError("open lifted boundary")

    # Classify every old facet independently for every proposal. Serial
    # greedy selection avoids the CUDA flood, hints and bitmask election.
    blocked, chosen = set(), {}
    for q in range(PREFIX, len(p)):
        values = {c: evaluate(v, points[q]) for c, v in planes.items()}
        if 0 in values.values():
            raise ValueError("ambiguous proposal")
        removed = {c for c, value in values.items() if value < 0}
        if removed & blocked:
            continue
        chosen[q] = removed
        for c in removed:
            for f in combinations(c, 3):
                blocked.update(neighbors[f])

    final = original.copy()
    existing = [*old, *chosen, RAY]
    pairs = exterior = 0
    for q, removed in chosen.items():
        final.difference_update(removed)
        for f, (a, b) in neighbors.items():
            if (a in removed) == (b in removed):
                continue
            if b in removed:
                a, b = b, a
            x, y = planes[a], planes[b]
            u, v = evaluate(x, points[q]), evaluate(y, points[q])
            if not u < 0 < v:
                raise ValueError("missing strict boundary signs")
            combo = [v * i - u * j for i, j in zip(x, y, strict=True)]
            cell = (*f, q)
            final.add(cell)
            direct = support(points, cell, existing)
            # Integer cofactors from the new four generators must produce
            # a positive multiple of the two-support certificate.
            k = next(i for i, t in enumerate(direct) if t)
            if combo[k] * direct[k] <= 0 or any(
                t * direct[k] != combo[k] * z
                for t, z in zip(combo, direct, strict=True)
            ):
                raise ValueError("different supporting planes")
            for peer in chosen:
                if q == peer:
                    continue
                if evaluate(combo, points[peer]) <= 0:
                    raise ValueError("invalid peer exclusion")
                pairs += 1
                exterior += RAY in cell
    if final != facets(p, w if weighted else None, old + list(chosen)):
        raise ValueError("different simultaneous update")
    return len(chosen), sum(not r for r in chosen.values()), pairs, exterior
