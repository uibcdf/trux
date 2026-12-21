# Closed-cell location on a prepared mesh

[T-Rux #2](https://git.uibcdf.org/MolI/trux/issues/2) · [TopoMT receiving contract](https://git.uibcdf.org/MolI/topomt/src/commit/7d7aee821dc574decf35c2b0a5372b03578937a7/devguide/DFND/trux_receiving_contract.md)

Request the locator alongside any topology arrays the caller needs. For
example, request `outputs={"simplices", "neighbors", "locator"}` and call
`mesh.locate_incident(queries)` on the result. The locator interprets each
C-contiguous binary64 query in the original coordinate frame. The mesh
must be conforming. Callers that hold a rational witness should keep the
exact original-witness query if binary64 cannot represent it.

The returned `Incidences` tuple contains four NumPy vectors.

| Field | Type | Meaning |
| --- | --- | --- |
| `offsets` | int64 | One cumulative offset per query plus the trailing offset |
| `cells` | int32 | Tetrahedron row IDs in the original oriented mesh |
| `zero_masks` | uint8 | Four exact-zero flags per cell, one per opposite-vertex slot |
| `status` | uint8 | 0 outside, 1 inside the hull, 2 on its boundary |

An outside query has an empty slice. Zero bits identify exact oriented
subvolumes. They allow callers to distinguish a point in a tetrahedron
from one on a shared face, edge or vertex. Multiple hits are emitted once
in deterministic traversal order. The existing interpolation entry point
continues to return the first accepting cell's source indices and
barycentric weights.

The batch walks to one containing cell, then follows zero-subvolume faces.
A query in a unique cell with four positive signs skips the incidence walk.
A failure to reach a decision within the initial walk budget triggers its
existing exhaustive search. Reciprocal adjacency on a conforming mesh
connects the full star of the point. An unexpected neighbor classification
is an explicit failure. The incidence call uses one CPU worker and retains
the existing locator arrays. Its temporary queue reuses the result
buffers and deduplicates the current query with a hash set. A query that
equals a source vertex exactly has the other three slots marked zero,
which avoids large-integer determinant evaluations on that cell.

## Checks

The tests use independent exact rational subvolumes on the original
binary64 inputs. They check an internal face and its two one-ULP offsets,
an edge of degree three, a vertex of degree four, an exterior point, a
hull face and two symbolic cube subdivisions. They compare complete cell
sets and zero slots after a source permutation and repeat queries after
editing the original point array. For a molecular vertex, a nondegenerate
conforming mesh lets the benchmark validate the entire star by comparing
rows that contain the source index. It also checks the hull status and
all three zero flags.

The one-core benchmark uses the prepared TopoMT 3PTB and 5CNA coordinates
with 1,701 and 7,830 sites respectively. To repeat it, export the coordinate
array from the receiving runner as a C-contiguous binary64 `.npy` file
using its `prepare` operation, then run `python -m benchmarks.incident FILE`
with the tested T-Rux extension. The benchmark reports the geometry and
binary digests, construction and query latency and retained numeric bytes.

Median timings below summarize three one-core runs per variant, with
alternating order. Each run takes medians for construction and both query
sizes. A vertex in this sample has roughly 25 to 26 incident tetrahedra.

| Case | Setup without locator | Setup with locator | Retained bytes | Single interior | Batch of 96 interiors | Batch of 96 vertices | Same vertex batch with determinant recovery |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3PTB | 5.85 ms | 6.10 ms | 395,672 | 2.33 µs | 0.206 ms | 0.645 ms | 17.56 ms |
| 5CNA | 29.57 ms | 30.75 ms | 1,851,440 | 5.62 µs | 0.543 ms | 0.943 ms | 16.92 ms |

The exact vertex shortcut reduces vertex-batch time by roughly 27× and
18× respectively. The benchmark checked the same 2,509 and 2,428 cell
incidences in each variant. Face and edge queries still use exact
determinant recovery when their signs are uncertain. The absolute timings
describe these query packets on Ixtlilton.

The [raw timings](evidence/incident_location.jsonl) use a source copy of
`83ab2d24f6f2c5e3ba347b5b525761e442fe573f` plus this change, with two
separate Cargo targets. The final binary SHA-256 is
`0232fda93235929382f70e49bf0b253ac631d9cf109f1cc2ba88944916f45fc9`.
All 217 Python tests passed on that binary with four available CPUs.
The measured incidence requests ran on one CPU.

## Final cospherical faces

Use the [opt-in final face labels](face_labels.md) for subdivision
information on the same ordinary geometry. The labels and incident
query serve independent parts of the TopoMT receiving contract.
