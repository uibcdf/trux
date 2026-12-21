# Output profiles and the NumPy boundary

The [Python entry point](../python/trux/__init__.py) takes one array
for ordinary 3D Delaunay. Only regular geometry needs a second array.
Geometry, requested outputs and CPU thread count are independent choices.
Profiles are conveniences for common combinations. There is no consumer
dispatch in the [Rust core](../src/request.rs).

## Requests

Use `import trux as trx` in Python. For example, `trx.triangulate(p)`
builds the ordinary mesh from prepared coordinates.

| Request | What is built for the caller |
| --- | --- |
| `trx.triangulate(p)` | `minimal` returns oriented `simplices` in native cell order |
| `trx.triangulate(p, profile="connectivity")` | Also `neighbors` and `neighbor_slots` |
| `trx.triangulate(p, profile="topology")` | Also `faces` and `edges` with unique vertices and IDs |
| `trx.triangulate(p, weights=w)` | `regular` returns canonical `simplices` and `hidden` |
| `trx.triangulate(p, profile="interpolation")` | A reusable `locator` and a `locate(q)` method |
| `trx.triangulate(p, outputs=["boundary_faces"])` | Only the sorted triples of the finite hull, in cell and face order |
| `trx.triangulate(p, weights=w, outputs=["simplices", "hidden"])` | Weighted oriented rows and omitted site indices, skipping canonical sorting |

Any nonempty subset of `simplices`, `neighbors`, `neighbor_slots`,
`faces`, `edges`, `boundary_faces`, `hidden` and `locator` is valid with
`outputs`. Omit `profile` or use `profile="custom"` in that case. Passing
a preset and explicit outputs together, duplicate names, unknown names,
empty requests or `regular` without weights raises an error. Unrequested
fields are `None`. The default with weights is the canonical layout.
Other selections keep original slot orientation, including when weighted.

In Rust, use `triangulate(&points, None, Outputs::MINIMAL, 1)` or combine
flags, for example `Outputs::SIMPLICES | Outputs::BOUNDARY_FACES`.
`Some(&weights)` selects the power metric. The existing `delaunay` and
`regular` functions still return their original result types.

## Data ownership and cost

- Use native-endian aligned, C-contiguous float64 NumPy buffers. Positions
  have shape `(n, 3)`. Optional weights have shape `(n,)`. Queries have
  shape `(m, 3)`. Prepare one consistent coordinate scale and its square
  before calling. The numerical interface has no implicit physical unit.
  The [fixed-unit wrappers](design.md) remain available. Supplying an
  array of zeros is unnecessary for ordinary geometry.
- The generic [binding](../src/python.rs) borrows the submitted buffers for
  the synchronous call. It keeps the Python thread attached. Do not
  mutate or resize these buffers concurrently. In CPython builds with a
  GIL, other Python threads may wait. The existing `delaunay_nm` and
  `regular_angstrom` wrappers retain their snapshot and release the GIL
  during construction. The two call patterns serve distinct workloads.
- Rust transfers owned result vectors to NumPy. Matrices are reshaped views
  over that storage. IDs and indices use int32, reciprocal slots use int8,
  and barycentric weights use float64. No Python lists of cells or scalar
  conversions are needed. Preserve int32 indices when the receiving
  algorithm supports them.
- The constructor always needs internal adjacency. Emission checks
  reciprocal links independently of output selection. The minimal route
  skips the dense cell ID translation, adjacency outputs, canonical sort,
  unique face and edge tables and retained query data. Boundary-only
  output skips full face deduplication. The regular route also skips
  adjacency materialization. See [index conventions](design.md#output-invariants).
- A locator retains one source snapshot and compact finite cells and
  neighbors. If the caller also requests either array for independent
  mutation, it gets separate storage. Prefer `interpolation` alone for
  repeated queries. `locator.nbytes` reports logical retained geometry,
  excluding allocator slack and worker state.

On ordinary input, the explicit `face_labels` output adds one byte per
final unique face. See [final cospherical faces](face_labels.md) for the
label codebook, diagnostics and receiving evidence.

## Repeated 3D queries

`indices, weights = mesh.locate(q)` returns two `(m, 4)` arrays in query
order. For interior queries, use `indices` to gather source fields and
`weights` for linear interpolation. Check `indices[:, 0] >= 0` before
indexing. Exterior points have four -1 indices and four zero weights.
Projection to the nearest hull point belongs to the consumer.

The [locator](../src/locator.rs) walks through reciprocal neighbors,
using the constructor's local orientation bounds. Query points can
lie outside the [mesh-wide bounds](design.md#mesh-wide-bounds), so
the locator always computes bounds for the actual tuple. A negative
subvolume selects an exit face. Crossing the convex hull establishes an
exterior point. If the walk reaches its step limit the locator checks
the remaining geometry by exhaustive search. Inside a cell, normalized
subvolumes give the four barycentric weights. Ambiguous signs or
poorly resolved ratios trigger integer subvolume evaluation before
conversion and normalization in float64. Shared-feature queries use
the first accepting cell in deterministic traversal order. No tie
equivalence with a particular external interpolator is guaranteed.

This is a building block for a possible LinDelInt experiment. LinDelInt
retains its 2D path, checked projection, support policy, prepared maps,
field application and adjoints. TopoMT integration remains deferred.

For complete closed-cell queries, use the opt-in
[incident locator](incident_location.md). It returns every incident cell
row and exact zero-subvolume bits aligned with the oriented mesh.

## Execution

The default `execution="cpu", threads=1` uses no worker pool. Higher
budgets use a local Rayon pool up to available CPU parallelism. Large
median partitions can be split. Edge emission can overlap adjacency
emission, regular canonical rows can sort in parallel, and separate
queries can run concurrently. Incremental insertion is still serial.
The locator retains the pool until the last reference is dropped.
A single call with `threads=2` uses this general CPU implementation.
Requests for `gpu` and `hybrid` raise `NotImplementedError` without falling back.

### One mesh on two CPUs

`trx.triangulate(p, execution="cpu_dual", threads=2)` selects an
experimental two-worker schedule. The Rust entry point is
`triangulate_dual(&points, weights, outputs)`. Both require two available
CPUs. The general mode with two workers remains a separate reference.
Both modes retain the pool in a requested locator. For a single mesh
they share site order, exact predicates and output numbering.

The specialized schedule overlaps insertion with verification of the
previous block. It can spend more aggregate CPU time even when the
call finishes sooner. See [the invariant](design.md#orientation-checks-on-two-workers)
and [latency and throughput](pair_results.md).

### Spatial construction of one mesh

`trx.triangulate(p, weights=w, execution="cpu_spatial", threads=4)`
selects concurrent insertion into one weighted mesh. Omit `weights`
for ordinary geometry. All profiles and explicit output combinations
are available. Rust callers use
`triangulate_spatial(&points, weights, outputs, threads)`. The experimental
mode accepts two or four available workers, matching the tested binary
partitions and bounding the number of mesh copies. Small inputs may have
few independent cavities. The first region uses the destination mesh.
Each additional worker copies the common cells at each pass and reuses
its buffers across passes. A requested locator retains the worker pool.

The [spatial schedule](design.md#spatial-construction) preserves caller
site IDs and the canonical regular layout. With oriented outputs the cell
order, vertex slots, neighbor row numbers and first-appearance table IDs
can differ across worker counts and from the default. Compare by site
support and remap the slots. On a shared face the locator can select a
different incident cell. Reordering can also change whether an intermediate
exact tie is encountered. Strict ordinary requests reject tested ties.
Weighted requests can continue past a provisional tie and check the final
lower supports before returning. Use
`trx.triangulate_with_report` for [structured provenance and optional
ordinary symbolic subdivision](ties.md). Keep the same
build, schedule and thread count when replaying row-dependent calculations.
See [single-mesh benchmarks](spatial_results.md) and the [region comparison](region_results.md).

### Independent pairs on two CPUs

`trx.triangulate_pair(a, b, *, weights=None, profile=None, outputs=None)`
uses exactly two compute threads for two independent constructions.
The caller runs the first and joins one scoped worker running the second.
Both use the serial kernel, including exact recovery. Each returned
locator uses a single thread for subsequent queries. No pool survives
the call. At least two CPUs must be available to the process. The caller
remains attached to Python and lends both arrays until return.

Both inputs follow the same single-frame layout and use one output
selection. Their lengths can differ. A single weight array is shared
when both coordinate arrays have matching site counts and the same
weights in site order. A tuple supplies a separate vector for each.
With no weights the default is ordinary minimal output. With weights
the default is canonical regular output. The Rust equivalent is
`triangulate_pair([a, b], Some([wa, wb]), Outputs::REGULAR)`.

The two results have independent storage even when both inputs alias.
Both computations finish before a numerical failure is returned.
Numerical errors follow input order and no partial mesh is exposed.
The [measurements](pair_results.md) show how wall time and peak memory
depend on workload balance.

See [single-core constructor measurements](constructor_results.md),
[earlier profile costs](profile_results.md) and [reproduction instructions](evaluation.md#profile-comparisons).
