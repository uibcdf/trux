# Design and numerical contract

## One insertion engine, selectable outputs

The [request API](profiles.md) maps one frame of 3D points to selected
topology and optional reusable point location. The Rust entry points
include [triangulate](../src/request.rs) and the original [delaunay
and regular](../src/lib.rs) functions. A statically specialized
ordinary kernel omits weight reads and uses the strict convexity of the
paraboloid to start a cavity inside a containing tetrahedron. The weighted
kernel checks that first cell because a site can be hidden. The Python
[extension](../src/python.rs) borrows numeric input buffers synchronously
for generic calls. The two fixed-unit wrappers below snapshot the inputs
and detach from Python during construction. Both paths transfer Rust
vectors to NumPy without copying their data.

| Caller | Input | Output |
| --- | --- | --- |
| TopoMT ordinary mesh and DFND | `delaunay_nm(points_nm, faces=False, edges=False)` | Oriented cells, neighbors, reciprocal face slots, optional unique tables |
| OpenCASTp regular mesh | `regular_angstrom(points_angstrom, weights_angstrom2)` | Canonical cells, hidden site indices |

Both APIs require C-contiguous native float64 arrays. Centers have shape
`(n, 3)`. Regular weights have shape `(n,)`. Negative weights are valid.
The mathematical definition is power distance `‖x − pᵢ‖² − wᵢ`. Constant
weights cancel. The intended use for OpenCASTp is a caller-selected
effective radius squared, including any requested probe adjustment exactly
once. DFND uses radii later. Supplying them to a molecular calculation
does not select weighted Delaunay.

Rust uses any consistent length scale with the corresponding squared
scale. For the two named wrappers, Python callers must prepare **nm** for the ordinary route and
**Å and Å²** for this regular route. When starting with quantities, use
PyUnitWizard's `get_value` with an explicit `to_unit` of `"nm"`,
`"angstrom"` or `"angstrom**2"` as appropriate before constructing
contiguous buffers. No inference, rescaling or unit policy change occurs
inside T-Ruxy. All outputs are dimensionless. TopoMT and OpenCASTp own
their input selection, frame identity, quantity checks, atom maps, radius
models, interpretation and recovery.

## Output invariants

- With `T` finite tetrahedra, `oriented_simplices` and `neighbors` are
  int32 arrays of shape `(T, 4)`. For a row `[a,b,c,d]` the determinant of
  `[p_b-p_a,p_c-p_a,p_d-p_a]` is positive. Site indices always address
  rows of the submitted input. Array order can differ from Qhull.
- For `j = neighbors[i,k]` and `l = neighbor_slots[i,k]` the shared face
  excludes site slot `k` in row `i` and slot `l` in row `j`. The reciprocal
  link is `(i,k)`. Both values are `-1` on a boundary. Slots are int8.
  Apply the same permutation to neighbor columns if vertices are reordered,
  and translate reciprocal slots in the destination row as well.
- When requested, `faces.vertices` has one sorted triple per distinct
  face. `faces.ids` has shape `(T, 4)`. A gate computed in the order of
  `faces.vertices` can be gathered with `gates[faces.ids - 1]`.
  Each internal triangle is emitted once by the earlier row. Its second
  owner copies the ID via the reciprocal slot. Append the four IDs
  together after gathering neighbors and reciprocal slots. With `T`
  finite cells and `H` live exterior cells there are `H` hull faces.
  Exclude the free list when counting exterior cells. Of `4T` incidences,
  `H` occur once and the others twice, so reserve `2T + H/2` triples.
  The separate boundary array needs only `H` triples when requested.
- `edges.vertices` contains unique sorted pairs. For each tetrahedron sort
  its four site indices first, then enumerate `01, 02, 03, 12, 13, 23`.
  `edges.ids` has shape `(T, 6)`. Use the smaller site as an index
  into a table with at most `min(n, T)` rows to bound space when many
  sites are hidden. Each row stores 16 larger site indices as unsigned
  16-bit integers and 16 one-based int32 IDs. The larger index is always
  positive, so zero marks a vacancy. Set a bit for each match or vacancy
  and take the lowest set bit. An existing match precedes every vacancy
  because slots fill in order and entries stay in place. A zero mask or
  a site beyond the table sends the pair to the overflow hash map. IDs
  follow first appearance, with columns in the sorted-cell order of DFND.
  See the [CPU measurements](emission_results.md).
- Both optional tables use int32 and **one-based first-appearance IDs**.
  Site and cell indices are zero-based. First appearance depends on the
  producer's row order. These IDs do not promise continuity across frames
  or an existing Qhull serialization. Persist atom supports and remap IDs
  when comparing runs.
- The regular result has sorted int32 tuples in lexicographic order and
  sorted int32 `hidden` indices. The latter are the complement of the
  final sites, including previously inserted vertices later displaced.
  The canonical sort packs four sorted site indices into an unsigned
  64-bit key, smallest first in the most significant 16 bits. The first
  differing index therefore determines the unsigned order. A compile-time
  check keeps the site limit within 65,536. The mesh is released before
  unpacking the keys into int32 output. Explicit weighted selections
  keep their original orientation and never use this encoding.

## Parallel regular output

A single worker scans finite cells and sorts their packed keys. Small
multiworker requests use the same scan and can sort keys in parallel.
For larger canonical outputs the existing CPU pool splits the cell
storage into contiguous parts. Use at most one part per worker and
one per 8,192 slots, with at least two parts required. The slot count
includes removed and exterior cells, so this decision needs no extra
pass. It bounds the number of private buffers even for a large pool.

Each part uses global cell indices for the same reciprocal checks as
the serial scan. It records visible sites privately and groups keys by
`floor(smallest_site / 256)`. A site is hidden exactly when no part
saw it. Any link failure rejects the entire request before rows are
returned. After successful scans release the mesh, combine visibility
and count keys in each range. These counts split the final array into
disjoint slices in increasing range order. Workers gather and sort
each range independently and unpack its keys into its assigned slice.
A smaller range always has a smaller first site. Within a range the
unsigned sort orders all four sites. The result therefore matches the
global lexicographic sort, including when ranges are empty or the
workers finish out of order.

With `P` parts and `n` sites, visibility and range metadata cost
`O(P n)`. The key buffers grow with the number of stored cells and
the range sorts can temporarily duplicate the finite keys. A skewed
distribution of first sites can reduce concurrency. See the
[weighted output measurements](regular_results.md) for memory and
elapsed times.

## Construction

1. Validate input, normalize signed zero for duplicate detection and
   choose a seed by distance, area and volume. Check its orientation.
2. Surround it with four cells incident on a symbolic vertex at infinity.
   Encode each link by `4 * cell + slot`. No finite bounding box enters
   the output.
3. Recursively partition input indices by coordinate medians. Insert
   every 64th site, then fill gaps at strides 32, 16, 8, 4, 2 and 1.
   The order improves spatial locality without renumbering sites.
4. Walk from the last live finite cell. Skip the entry slot and cross
   the first inward face with a strictly negative orientation. Stop at
   an exterior cell or when no face qualifies. The [walk study](walk_results.md)
   shares two cross products across the four faces of each finite cell.
   [Screen each candidate](search_results.md) against the positive
   error bound first. Cross only after a strictly negative sign has
   been certified, including exact recovery where needed.
   To [detect an exterior cell](exterior_results.md), test the top bit
   of the bitwise OR of its four site IDs. Only the vertex at infinity
   sets that bit. Find its slot when the conflict test needs the hull face.
   Flood through conflicting neighbors.
   Store pending links as 32-bit words, including the reciprocal slot.
   Expand the seed through all four faces. For each subsequent expansion,
   omit the entry face and keep the remaining slots in their original
   order. The parent remains marked until the flood ends. Other paths
   still need the [duplicate check](flood_results.md).
   Exterior cells use hull visibility. On the supporting plane, compare
   the finite neighbor's lifted plane at the query. A weighted insertion
   can have an empty cavity. A single 32-bit mark per cell records
   the most recent site tested and uses its high bit to flag a removed
   cell. Each site enters the schedule once. Masking the high bit skips
   duplicate visits even after removal. A live cell cannot link to a
   previously freed slot, so a removed neighbor during this flood belongs
   to the current cavity. Reused slots start with a fresh mark.
   Once the flood completes, visit removed cells in groups of at most
   16. Each of the four slots writes its face and reciprocal link at
   the next free position in a 64-entry scratch array. Only a surviving
   neighbor advances that position. Append the valid prefix in order.
   This [boundary pass](boundary_results.md) runs before any cell is
   recycled and changes neither empty nor deferred insertions.
5. Cone the boundary to the new site. Reuse dead cell slots and match
   local edge pairs with a reusable 64 × 64 table. A per-site word
   stores the cone generation in its upper 16 bits and the vertex rank
   in its lower 16 bits. The generation increases once per cone including
   initialization, independently of spatial site order. Older ranks
   expire without clearing the array. The site limit bounds both fields,
   including the vertex at infinity. Register the directed edges of each
   oriented boundary triangle using its future slot, in reverse boundary
   order. Free slots are popped first, then new slots are appended. The
   opposite winding on each neighboring triangle provides the reciprocal
   slot. Consume each reverse entry exactly once. Any empty lookup rejects
   the cone. A successful cone leaves the dense table empty. More than 64
   distinct boundary vertices clear any partial table and select the
   hash fallback for the entire cone. The [constructor](cone_results.md)
   selects a specialized loop once per cavity. The table has a fixed
   shape on the heap. Its two indices use the low six bits of the
   assigned ranks. The overflow decision uses the full vertex count
   before registering any edge of the current triangle. See also
   [directed links](links_results.md).
6. Check reciprocal links and ordinary site coverage. Compact live cells
   into the [requested layout](profiles.md). Only the canonical regular
   profile sorts site and row order. Explicit weighted selections can
   retain orientation and adjacency.

The [constructor](../src/mesh.rs) derives from the local OpenCASTp
`devtools/tetrarex/mesh.rs` experiment dated 2026-12-15, SHA-256
`20225c4d48795e46d0a4b5d5c759b4ef5c07a5529d5f68cbecc53c390b8ddf21`.
That experiment used floating proposals followed by OpenCASTp certification.
Here decisions use independent filtered predicates during insertion.
Keep the original pilot for historical controls. This library is the
development location for the standalone implementation.

## Orientation checks on two workers

The default constructor checks each finite cone immediately.
The explicit `cpu_dual` schedule uses one writer for the same ordered
insertions, walks, conflict tests and link updates. The other worker
can check all new finite tetrahedra from the preceding block. Each
entry is an immutable tuple of four site IDs. Cell reuse and later
removal cannot invalidate these IDs. The shared input stays borrowed
until completion. Even tetrahedra removed by a later insertion must pass.

Each of the two buffers holds up to 8,192 tuples (128 KiB). Additional
orientations in a block of 128 sites are checked inline. Work after a
queued check is speculative. Each block joins both tasks and propagates
the preceding verification error first. An insertion failure also
drains checks already recorded in that block. Final verification precedes
all result emission, including locator construction. Failed calls discard
their private mesh. Exact zero or negative orientations still reject
the request. No numerical tolerance or fallback rule changes.

## Spatial construction

The [spatial implementation](../src/spatial.rs) splits one mesh into
two or four regions. It uses the existing walk, conflict predicates,
orientation checks and cone builder. The four seed vertices belong to
region zero. For more than 256 remaining sites, recursively halve their
indices until there is one range per worker. For each cut, sample at
most 1,024 equally spaced ranks in the current input order and project
onto the 13 distinct directions through cube faces, edges and corners.
For a sample of size `m`, compare the squared gap between ranks
`floor(m/2) ± floor(m/20)` divided by the squared direction length.
Choose the widest gap, breaking ties by direction order. Split the
**full** range by its median projection, breaking ties by site ID.
Projections affect scheduling only. All predicates use original data.

Within each region, split along the longest bounding-box axis down to
24 sites, then cycle through axes. With at most 256 non-seed sites,
apply this ordering directly and divide the ranks among workers.
Region `k` starts at `floor(k*n/workers)` for `n` non-seed sites.

The shared prefix uses the ordinary sparse-to-dense levels up to the
first level with at least 768 non-seed sites or half the sites, whichever
comes first. Each remaining level approximately doubles the density.

The first spatial level submits region zero first. At subsequent levels,
estimate the work in each region from the previous level's planned sites
minus its deferred sites. Hidden sites count as locally resolved. Offer
the region with the highest count first, breaking ties by lowest
region ID. Rayon controls task placement. [Two regions](jobs_results.md)
use a single Rayon join on the destination and its peer. If the peer
leads, invert the returned pair before inspecting errors. Four regions
keep the [indexed parallel iterator](dispatch_results.md) and undo the
priority swap after collection. Both paths report the lowest region
error first. The partition, site order within each region, merge order
and replay order stay fixed. This optimization applies to
`cpu_spatial` only. The `cpu_dual` pipeline is independent.

1. Region zero uses the destination mesh. While its peers copy the
   prefix, classify each live slot once. A finite cell belongs to the
   most frequent region among its vertices. Ties and exterior cells use
   the last vertex, the newly inserted site, or the first vertex when
   the last is infinity. Freeze ownership before any writes. Keep the
   old free list aside until merge. Each worker starts with an empty
   free list and private visit marks. It can reuse its own slots and
   append private cells. Reuse the peers' buffers across levels.
2. A walk can read the entire snapshot. A local flood must own every
   removed cell and every tested neighbor, including the finite neighbor
   consulted for a coplanar hull test. The flood reaches all neighbors of
   each removed cell before any cone is constructed. This covers the
   reciprocal link writes in surviving boundary cells. A foreign visit
   stops the flood before it writes a cell. The worker clears the stack,
   restores newly removed marks and truncates its free list. Other visit
   marks expire with the site. A hidden site can finish with no writes.
   For a deferred or hidden site inside a finite cell, keep that cell
   as the starting point for the next local walk.
3. After all workers finish, each live prefix slot is read from its
   original owner. Private tails are concatenated in region order.
   Only references to the same worker's appended cells need translation.
   Adding four times the offset preserves the reciprocal face slot.
   The combined size must fit the cell budget. Merge the free lists and
   retain no local visit marks. This prevents a deferred site's original
   visit from suppressing work during replay.
4. Pick a live finite walk seed and insert deferred sites in region and
   local order using the common mesh. They see all completed local changes.
   Repeat from the merged mesh at the next level. A numerical error in a
   worker or in this common pass rejects the request. Only ownership
   conflicts trigger deferral.

Static ownership keeps simultaneous writes disjoint. The insertion
sequence can differ from serial construction. The [output conventions](profiles.md#spatial-construction-of-one-mesh)
describe which identities survive this change. The construction uses
more scratch space and trades aggregate CPU work for latency. See the
[initial measurements](spatial_results.md) and [region comparison](region_results.md).

## Predicate filters

[Predicates](../src/predicates.rs) compare binary64 values as submitted.
The constructor passes the input slices and four or five source indices.
The floating filter reads the indexed inputs directly. If the filter is
inconclusive, the cold path gathers the original values in that same
order before integer conversion. The flood receives the sign directly
from the power predicate wrapper. Only an exact zero enters the separate
tie handler. During cone assembly the three vertex ranks are assigned
explicitly in face order and reciprocal slots are consumed inline.
See [insertion measurements](insertion_results.md). Ordinary power tests
accept an empty weight slice and use zero weights in recovery.

For the error bounds, each magnitude is an absolute difference of
validated inputs, at most 2¹⁰¹. Absolute value maps both zeros to +0.
A pairwise comparison therefore returns the same bits as `f64::max`.
The local reduction groups independent maxima in pairs. See the
[indexed predicate measurements](predicate_results.md).

Assume ordinary round-to-nearest operations without reassociation or
fast-math. Let `u = 2⁻⁵³` and `ε = 2u`. Relative to vertex `a`, write
`x=b-a, y=c-a, z=d-a, v=q-a` and `h(t)=t·t + w_a − w_t`, with weights
omitted in ordinary mode. For a positively oriented cell the sign tested is

```text
det(x,y,z) h(v) − det(v,y,z) h(x)
                − det(v,z,x) h(y) − det(v,x,y) h(z)
```

A negative value means conflict. The [CPU filter](cofactor_results.md)
computes only `r = y × z` and `s = x × v`. By cyclic permutation,
`det(v,z,x) = z·s` and `det(v,x,y) = −y·s`. This gives

```text
(x·r h(v) − v·r h(x)) + (y·s h(z) − z·s h(y))
```

The same four signed triples appear in the expansion. Each still uses one
cross and one dot product, and the pairwise final sum shortens the
longest accumulation chain. Rounding can change the approximate value.
The absolute bound below covers both associations, including reuse of a
rounded cross product across terms. It sums absolute errors without
assuming independence. Integer recovery retains the original expansion.

For orientation the six absolute
monomials sum to at most `6 ‖x‖∞ ‖y‖∞ ‖z‖∞`. For power let `m` be the
largest absolute translated coordinate, `D` the largest absolute weight
difference and `H=3m²+D`. The four triples contribute at most `24 m³ H`.
Expanding the expression into rounded monomials gives at most 10 rounding
factors per orientation term and 24 per power term, counting the input
subtractions, products and accumulation. Bounding their perturbations
by `γₖ = ku/(1−ku)` gives leading coefficients below `61u` and `577u`.
Allowing for the rounding of the bounds themselves, the implemented
thresholds are `64ε ‖x‖∞ ‖y‖∞ ‖z‖∞` and `512ε m³ H`. These thresholds
choose arithmetic precision. They do not define geometric equality.

During [construction](retry_results.md) we evaluate this formula with
the rows in the order `[q,a,b,c,d]`. The inserted site then serves as
the subtraction origin throughout a cavity traversal. Moving it across
four rows preserves the sign of the five-row determinant, including
zero. The bound applies to any row order. The local test and integer
recovery use the same order as the quick test. Symbolic resolution and
strict errors still receive `[a,b,c,d,q]` from the original cell.
A particular query can take a different precision path after rotation.

### Mesh-wide bounds

Each constructor computes two upper bounds before selecting the seed.
Let `M` be the largest of the three coordinate ranges and `D*` the
range of the weights, or zero for ordinary input. Compute each range
by subtracting the minimum from the maximum in binary64. Every signed
difference has absolute value at most the corresponding range, even
after rounding. This follows from monotone subtraction with respect
to the first operand and symmetry of round-to-nearest about zero.
In particular this uses the same translated coordinates as the local
filter, including when the coordinates have a large common offset.

Apply the same error formulas with `M` in place of each coordinate
span and `D*` in place of the local weight difference. Multiplication
and addition are monotone on these finite nonnegative operands. Using
the same evaluation order gives thresholds at least as large as the
local ones, including their rounding. Thus a strict pass against a
mesh threshold would also pass the original filter with the same sign.
On equality or a smaller magnitude, apply the local filter and retain
integer recovery if that filter is also inconclusive. The local tests
reuse the determinant and translated vectors. This avoids a second
determinant evaluation when a distant site makes both limits loose.

A strict pass against either bound certifies a finite nonzero determinant.
For both orientation and power the CPU can then read the sign bit
directly. Neither signed zero can pass a nonnegative bound. A rounded
zero may hide a nonzero exact determinant and always reaches integer
recovery. The [orientation study](orientation_results.md) covers the
sign extraction and the order of cavity checks.

During the construction walk the query `q` is an input site. For a
finite cell `[a,b,c,d]`, let `x,y,z,w` be its four vertices minus `q`.
Moving the last point of an oriented tetrahedron to the first position
takes three swaps. Thus the inward orientation of `[b,d,c,q]` equals
`−((y × w) · z) = (z × w) · y`. Applying the same rule to the other
slots gives `−(z × w) · x`, `(x × y) · w` and `−(x × y) · z`.
Each expression uses the same rounded differences and triple product
operations as an orientation with the permuted arguments. Negation
is exact. Each difference is still bounded by the mesh range. If the
mesh test fails, the local bound uses the three translated vectors
of that triple in evaluation order. Integer recovery uses the original
face winding and query. The two formulations can round differently
and can take different recovery paths. Both must return the exact sign.

The immutable slices and their limits stay together for the common
prefix, local workers, deferred insertions and block verification.
No worker needs a separate scan. Queries supplied later to a locator
can lie outside this box and keep the local test. Symbolic cofactors
also keep that test. See the [mesh filter measurements](filter_results.md).

### Exact recovery

Nonzero input magnitudes must lie between 2⁻¹⁰⁰ and 2¹⁰⁰. Within that
range positions are multiples of 2⁻¹⁵². Degree-five expressions stay
within the normal binary64 exponent range except for exact zeros.
Uncertain signs are recomputed from original bit patterns with arbitrary
precision integers, multiplying positions by 2¹⁵² and weights by 2³⁰⁴.
The default declines a tested zero power sign. The optional
[symbolic policy](ties.md) resolves that exact zero in ordinary geometry
using ordered height cofactors. It preserves spatial coordinates and
all nonzero signs. Independent review and a final all-site certificate remain
part of the [qualification plan](plan.md).

## Failures and limits

The current limits are 4–40,000 sites, 600,000 cell slots including
exterior cells, and 4,096 walk steps. Invalid shapes or magnitudes,
nonfinite data, coincident positions, a failed seed, exact power ties
and flat or inverted cavities can be rejected. The seed heuristic can
decline a difficult full-rank cloud. Symbolic requests also cap their
trace at 600,000 events. Python retains TypeError and ValueError for
arguments, site count and degeneracy, and RuntimeError for construction
limits and consistency. See [structured errors](ties.md#strict-diagnostics)
and the Rust [error enum](../src/lib.rs).
No partial arrays or silent fallback are returned. A consumer must keep
its independent recovery path and record the actual provider.
