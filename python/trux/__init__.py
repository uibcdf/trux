"""T-Ruxy numerical kernels with the existing trux import and extension ABI."""

from collections.abc import Iterable
from functools import cache
from operator import index
from typing import NamedTuple

from numpy import empty, int32, ndarray

from . import _native
from ._native import EngineError as EngineError
from ._native import GeometryError as GeometryError

__version__ = _native.VERSION


class Limits(NamedTuple):
    max_sites: int
    max_cells: int
    max_walk_steps: int
    max_tie_events: int


class ProviderInfo(NamedTuple):
    provider: str
    version: str
    native_sha256: str
    limits: Limits


@cache
def provider_info() -> ProviderInfo:
    """Identify the installed native file. Keep it fixed while in use."""
    from hashlib import file_digest

    with open(_native.__file__, "rb") as binary:
        digest = file_digest(binary, "sha256").hexdigest()
    return ProviderInfo(
        "trux",
        __version__,
        digest,
        Limits(
            _native.MAX_SITES,
            _native.MAX_CELLS,
            _native.MAX_WALK_STEPS,
            _native.MAX_TIE_EVENTS,
        ),
    )


def supports_site_count(count: int) -> bool:
    """Check the input row budget only, without allocating a mesh."""
    return 4 <= index(count) <= _native.MAX_SITES


class Faces(NamedTuple):
    """Sorted input triples in first-appearance order and one-based face IDs."""

    vertices: ndarray
    ids: ndarray


class LabeledFaces(NamedTuple):
    """Final unique ordinary faces and one uint8 label per face row.

    Labels are 0 for intrinsic interior faces, 1 for cospherical interior
    faces and 2 for faces on the convex hull.
    """

    vertices: ndarray
    ids: ndarray
    labels: ndarray


class Edges(NamedTuple):
    """Sorted input pairs in first-appearance order and one-based edge IDs."""

    vertices: ndarray
    ids: ndarray


class Delaunay(NamedTuple):
    """Oriented cells with opposite-face adjacency and optional topology tables."""

    oriented_simplices: ndarray
    neighbors: ndarray
    neighbor_slots: ndarray
    faces: Faces | None
    edges: Edges | None


class Regular(NamedTuple):
    """Canonical tetrahedra and sorted indices of omitted sites."""

    simplices: ndarray
    hidden: ndarray


def delaunay_nm(
    points_nm: ndarray, *, faces: bool = False, edges: bool = False
) -> Delaunay:
    """Triangulate (n, 3) centers in nm. Radii play no role.

    Each row uses zero-based input indices. Column k addresses the face
    opposite vertex k. Both neighbor fields contain -1 on the hull.
    If requested, faces.vertices[faces.ids - 1] recovers the sorted face
    triples without requiring a global unique operation.
    Edges use the six lexicographic pairs of the sorted site indices in
    each row. This ordering does not apply to face slots.
    """
    cells, neighbors, slots, face_table, edge_table = _native.delaunay_nm(
        points_nm, faces, edges
    )
    return Delaunay(
        cells,
        neighbors,
        slots,
        None if face_table is None else Faces(*face_table),
        None if edge_table is None else Edges(*edge_table),
    )


def regular_angstrom(points_angstrom: ndarray, weights_angstrom2: ndarray) -> Regular:
    """Triangulate (n, 3) coordinates in Å with (n,) power weights in Å².

    Supply weights directly. No squaring or probe adjustment is applied.
    Vertices and rows are sorted. All indices refer to the original input.
    """
    return Regular(*_native.regular_angstrom(points_angstrom, weights_angstrom2))


class Incidences(NamedTuple):
    """Ragged closed-cell IDs and exact zero masks in original vertex order."""

    offsets: ndarray
    cells: ndarray
    zero_masks: ndarray
    status: ndarray


class Triangulation(NamedTuple):
    """Requested buffers in input row numbering. Unrequested outputs are None.

    Simplices are oriented except in the canonical regular profile.
    A locator owns its geometry independently of the returned arrays.
    """

    simplices: ndarray | None
    neighbors: ndarray | None
    neighbor_slots: ndarray | None
    faces: Faces | LabeledFaces | None
    edges: Edges | None
    boundary_faces: ndarray | None
    hidden: ndarray | None
    locator: _native.Locator | None

    def locate(self, queries: ndarray) -> tuple[ndarray, ndarray]:
        """Return four source indices and barycentric weights per query.

        Queries must be C-contiguous float64 rows in the original coordinate
        frame. Outside rows have four -1 indices and four zero weights.
        """
        if self.locator is None:
            raise ValueError(
                "request profile='interpolation' or include 'locator' in outputs"
            )
        return self.locator.locate(queries)

    def locate_incident(self, queries: ndarray) -> Incidences:
        """Locate all containing tetrahedra on the same conforming mesh.

        Queries are float64 in the coordinate frame used to build the mesh.
        Offsets index both result arrays. Each mask marks zero subvolumes
        in the oriented row order. Status is 0 outside, 1 in the hull
        interior or 2 on its boundary. The batch uses one CPU worker.
        """
        if self.locator is None:
            raise ValueError("include 'locator' in outputs")
        return Incidences(*self.locator.locate_incident(queries))


def _selection(profile, outputs, weighted):
    if outputs is None:
        if profile is None:
            profile = "regular" if weighted else "minimal"
        if profile == "custom":
            raise ValueError("custom requires outputs")
        if not isinstance(profile, str) or profile not in _native.PROFILES:
            raise ValueError(f"unknown profile {profile!r}")
        return _native.PROFILES[profile]
    if profile not in (None, "custom"):
        raise ValueError("choose either a preset profile or explicit outputs")
    if isinstance(outputs, str):
        raise TypeError("outputs must be an iterable of names, not a string")
    mask = 0
    for name in outputs:
        if not isinstance(name, str) or name not in _native.OUTPUTS:
            raise ValueError(f"unknown output {name!r}")
        flag = _native.OUTPUTS[name]
        if mask & flag:
            raise ValueError(f"duplicate output {name!r}")
        mask |= flag
    if not mask:
        raise ValueError("outputs must contain at least one name")
    return mask


def _check_policy(execution, threads):
    if execution not in ("cpu", "cpu_dual", "cpu_spatial"):
        if execution in ("gpu", "hybrid"):
            raise NotImplementedError(
                f"{execution} execution is unavailable in this build"
            )
        raise ValueError(f"unknown execution mode {execution!r}")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("threads must be a positive integer")


def triangulate(
    points: ndarray,
    *,
    weights: ndarray | None = None,
    profile: str | None = None,
    outputs: Iterable[str] | None = None,
    execution: str = "cpu",
    threads: int = 1,
) -> Triangulation:
    """Build selected 3D geometry from prepared arrays without input conversion.

    Pass C-contiguous float64 points of shape (n, 3) and optional power
    weights of shape (n,) in the square of the same coordinate scale.
    Keep buffers stable for the duration of this synchronous call.

    Defaults to minimal for ordinary sites and regular for weighted sites.
    Other presets are connectivity, topology and interpolation. Alternatively
    request any nonempty subset of simplices, neighbors, neighbor_slots,
    faces, edges, boundary_faces, hidden and locator via outputs. Explicit
    selections preserve orientation even with weights. The regular preset
    requires weights and canonicalizes the simplices. For ordinary input,
    face_labels adds exact final labels to the implied face table.

    CPU threads bound partitioning, selected output work and locator batches.
    With execution="cpu_dual" and threads=2 a second worker verifies
    orientations alongside ordered insertion. All checks finish before
    return. Experimental execution="cpu_spatial" with threads=2 or 4
    constructs disjoint cavities concurrently. Its insertion order can
    change oriented row order, local IDs and ambiguous cases. Unavailable
    execution modes fail explicitly.
    """
    _check_policy(execution, threads)
    mask = _selection(profile, outputs, weights is not None)
    return _result(
        _native.triangulate(
            points,
            weights,
            mask,
            threads,
            execution == "cpu_dual",
            execution == "cpu_spatial",
        )
    )


class MeshReport(NamedTuple):
    """Execution budget and sorted predicate events, including repeated tests."""

    provider: ProviderInfo
    execution: str
    threads: int
    weighted: bool
    tie_policy: str
    tie_key: str | None
    events: ndarray


class ReportedTriangulation(NamedTuple):
    mesh: Triangulation
    report: MeshReport


def triangulate_with_report(
    points: ndarray,
    *,
    weights: ndarray | None = None,
    profile: str | None = None,
    outputs: Iterable[str] | None = None,
    execution: str = "cpu",
    threads: int = 1,
    tie_policy: str = "strict",
    site_keys: ndarray | None = None,
) -> ReportedTriangulation:
    """As triangulate, with build information and explicit handling of exact ties.

    Strict mode raises GeometryError on an exact power tie. For ordinary
    Delaunay only, "symbolic" resolves it in increasing XYZ order or by
    unique caller keys (contiguous uint64, one per site). Keep keys aligned
    with the input rows and stable throughout this call. No point is moved.
    Each int32 event contains four generating row indices, the tested row
    and the resolved sign (-1 for conflict, +1 otherwise). The trace depends
    on insertion order. An empty trace does not certify general position.
    """
    key = None
    if tie_policy == "strict":
        if site_keys is not None:
            raise ValueError("site_keys require tie_policy='symbolic'")
        mesh = triangulate(
            points,
            weights=weights,
            profile=profile,
            outputs=outputs,
            execution=execution,
            threads=threads,
        )
        events = empty((0, 6), dtype=int32)
    elif tie_policy == "symbolic":
        if weights is not None:
            raise ValueError("symbolic ties require ordinary unweighted sites")
        _check_policy(execution, threads)
        mask = _selection(profile, outputs, False)
        arrays, events = _native.symbolic(points, mask, threads, execution, site_keys)
        mesh = _result(arrays)
        key = "coordinates" if site_keys is None else "site_keys"
    else:
        raise ValueError(f"unknown tie policy {tie_policy!r}")
    report = MeshReport(
        provider_info(),
        execution,
        threads,
        weights is not None,
        tie_policy,
        key,
        events,
    )
    return ReportedTriangulation(mesh, report)


def triangulate_pair(
    first: ndarray,
    second: ndarray,
    *,
    weights: ndarray | tuple[ndarray, ndarray] | None = None,
    profile: str | None = None,
    outputs: Iterable[str] | None = None,
) -> tuple[Triangulation, Triangulation]:
    """Build two independent meshes on two CPU threads in input order.

    Inputs follow triangulate's contiguous float64 contract and must
    remain stable until return. Sizes may differ. Pass one shared weight
    vector for aligned sites or a pair of vectors for distinct weights.
    Omit weights for ordinary geometry. Both meshes use the same output
    selection. Any error rejects the whole pair.

    This synchronous call uses the caller and one temporary worker.
    It requires two available CPUs. Each returned locator runs serially.
    """
    if isinstance(weights, ndarray):
        weights = (weights, weights)
    elif weights is not None and (
        not isinstance(weights, tuple)
        or len(weights) != 2
        or not all(isinstance(w, ndarray) for w in weights)
    ):
        raise TypeError("weights must be an array or a pair of arrays")
    mask = _selection(profile, outputs, weights is not None)
    a, b = _native.triangulate_pair(first, second, weights, mask)
    return _result(a), _result(b)


def _result(arrays) -> Triangulation:
    cells, neighbors, slots, faces, edges, boundary, hidden, locator, labels = arrays
    if faces is not None:
        faces = Faces(*faces) if labels is None else LabeledFaces(*faces, labels)
    return Triangulation(
        cells,
        neighbors,
        slots,
        faces,
        None if edges is None else Edges(*edges),
        boundary,
        hidden,
        locator,
    )
