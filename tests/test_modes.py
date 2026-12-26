"""Cross execution, selection and tie policies on a bounded CPU budget."""

import os
from itertools import combinations, product

import numpy as np
import pytest
import trux as trx
from scipy.spatial import ConvexHull, Delaunay

ROUTES = [
    ("cpu", 1),
    ("cpu", 2),
    ("cpu", 3),
    ("cpu", 4),
    ("cpu_dual", 2),
    ("cpu_spatial", 2),
    ("cpu_spatial", 4),
]
FIELDS = trx.Triangulation._fields
PRESETS = {
    "minimal": ("simplices",),
    "connectivity": ("simplices", "neighbors", "neighbor_slots"),
    "topology": ("simplices", "neighbors", "neighbor_slots", "faces", "edges"),
    "interpolation": ("locator",),
    "regular": ("simplices", "hidden"),
}


def require_budget(threads):
    available = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    if hasattr(os, "sched_getaffinity"):
        available = min(available, len(os.sched_getaffinity(0)))
    if threads > available:
        pytest.skip(f"requires {threads} available CPUs")


def selections(weighted):
    # Exercise the implicit and explicit spellings of a custom mask.
    assert set(PRESETS) == set(trx._native.PROFILES)
    assert set(FIELDS) | {"face_labels"} == set(trx._native.OUTPUTS)
    for size in range(1, len(FIELDS) + 1):
        for names in combinations(FIELDS, size):
            for label in (None, "custom"):
                yield dict(profile=label, outputs=names), names, False
    for name in (None, *PRESETS):
        profile = name or ("regular" if weighted else "minimal")
        if profile != "regular" or weighted:
            yield dict(profile=name), PRESETS[profile], profile == "regular"


def canonical(rows):
    rows = np.sort(rows, axis=1)
    return rows[np.lexsort(rows.T[::-1])]


def equal(actual, expected):
    if isinstance(expected, tuple):
        assert type(actual) is type(expected)
        for a, b in zip(actual, expected, strict=True):
            equal(a, b)
    else:
        np.testing.assert_array_equal(actual, expected, strict=True)


def check_selection(mesh, full, points, names, regular):
    assert {k for k, v in mesh._asdict().items() if v is not None} == set(names)
    for name in names:
        if name == "locator":
            q = np.vstack(
                [points, points[full.simplices].mean(axis=1), [50.0, 50.0, 50.0]]
            )
            equal(mesh.locate(q), full.locate(q))
        elif name == "simplices" and regular:
            equal(mesh.simplices, canonical(full.simplices))
        else:
            equal(getattr(mesh, name), getattr(full, name))


def reference(p, w):
    if w is None:
        return canonical(Delaunay(p).simplices)
    hull = ConvexHull(np.column_stack([p, (p * p).sum(axis=1) - w]))
    return canonical(hull.simplices[hull.equations[:, 3] < 0])


@pytest.mark.parametrize("execution,threads", ROUTES)
@pytest.mark.parametrize(
    "case",
    ["ordinary", "weighted", "ordinary32", "weighted32", "coordinates", "site_keys"],
)
def test_output_matrix(execution, threads, case):
    require_budget(threads)
    rounded = case.endswith("32")
    case = case.removesuffix("32")
    symbolic = case in ("coordinates", "site_keys")
    weighted = case == "weighted"
    p = (
        np.array(list(product((-1.0, 1.0), repeat=3)))
        if symbolic
        else np.random.default_rng(90).normal(size=(16, 3))
    )
    if rounded:
        # Widen exactly to the public ABI. The oracle sees these same values.
        p = p.astype("f4").astype("f8")
    w = np.arange(len(p), dtype=float) if weighted else None
    keys = (
        np.arange(len(p), dtype=np.uint64)[::-1].copy() if case == "site_keys" else None
    )
    policy = "symbolic" if symbolic else "strict"
    kwargs = dict(
        execution=execution,
        threads=threads,
        weights=w,
        tie_policy=policy,
        site_keys=keys,
    )
    full, trace = trx.triangulate_with_report(p, outputs=FIELDS, **kwargs)
    assert all(item is not None for item in full)
    assert (trace.execution, trace.threads, trace.weighted, trace.tie_policy) == (
        execution,
        threads,
        weighted,
        policy,
    )
    assert trace.tie_key == (case if symbolic else None)
    assert bool(len(trace.events)) == symbolic
    if symbolic:
        # The exact subdivision is checked independently in test_geometry.
        expected = canonical(
            trx.triangulate_with_report(
                p, tie_policy=policy, site_keys=keys
            ).mesh.simplices
        )
    else:
        expected = reference(p, w)
    np.testing.assert_array_equal(canonical(full.simplices), expected)
    np.testing.assert_array_equal(
        full.hidden, np.setdiff1d(np.arange(len(p)), expected)
    )
    for options, names, regular in selections(weighted):
        mesh, report = trx.triangulate_with_report(p, **options, **kwargs)
        assert report[:-1] == trace[:-1]
        equal(report.events, trace.events)
        check_selection(mesh, full, p, names, regular)


@pytest.mark.parametrize(
    "kind", ["ordinary", "shared", "separate", "ordinary32", "shared32", "separate32"]
)
def test_pair_output_matrix(kind):
    require_budget(2)
    rounded = kind.endswith("32")
    kind = kind.removesuffix("32")
    rng = np.random.default_rng(271)
    points = (
        rng.normal(size=(16, 3)),
        rng.normal(size=(16 if kind == "shared" else 21, 3)),
    )
    weights = tuple(rng.uniform(-1, 1, len(p)) for p in points)
    if rounded:
        points = tuple(p.astype("f4").astype("f8") for p in points)
        weights = tuple(w.astype("f4").astype("f8") for w in weights)
    if kind == "ordinary":
        weights = (None, None)
        arg = None
    elif kind == "shared":
        weights = (weights[0], weights[0])
        arg = weights[0]
    else:
        arg = weights
    refs = []
    for p, w in zip(points, weights, strict=True):
        full = trx.triangulate(p, weights=w, outputs=FIELDS)
        np.testing.assert_array_equal(canonical(full.simplices), reference(p, w))
        refs.append(full)
    for options, names, regular in selections(arg is not None):
        results = trx.triangulate_pair(*points, weights=arg, **options)
        for mesh, full, p in zip(results, refs, points, strict=True):
            check_selection(mesh, full, p, names, regular)


@pytest.mark.parametrize("execution,threads", ROUTES)
def test_cpu_contracts(execution, threads):
    require_budget(threads)
    p = np.array(list(product((-1.0, 1.0), repeat=3)))
    kwargs = dict(execution=execution, threads=threads)
    for w in (None, np.zeros(len(p))):
        with pytest.raises(trx.GeometryError, match="exact power tie") as err:
            trx.triangulate_with_report(p, weights=w, **kwargs)
        assert len(set(err.value.site_indices)) == 5
        with pytest.raises(TypeError):
            trx.triangulate(p.astype("f4"), weights=w, **kwargs)
    with pytest.raises(TypeError):
        trx.triangulate(p, weights=np.zeros(len(p), dtype="f4"), **kwargs)
    with pytest.raises(ValueError, match="regular requires weights"):
        trx.triangulate(p, profile="regular", **kwargs)
    with pytest.raises(ValueError, match="unweighted"):
        trx.triangulate_with_report(
            p, weights=np.zeros(len(p)), tie_policy="symbolic", **kwargs
        )


@pytest.mark.parametrize("execution", ["gpu", "hybrid"])
@pytest.mark.parametrize("case", ["ordinary", "weighted", "symbolic"])
def test_unavailable_execution(execution, case):
    p = np.random.default_rng(87).normal(size=(10, 3))
    w = np.ones(len(p)) if case == "weighted" else None
    policy = "symbolic" if case == "symbolic" else "strict"
    for options, _, _ in selections(w is not None):
        with pytest.raises(NotImplementedError, match=execution):
            trx.triangulate_with_report(
                p, execution=execution, weights=w, tie_policy=policy, **options
            )
