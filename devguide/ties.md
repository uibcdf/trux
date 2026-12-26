# Delaunay ties and mesh diagnostics

**15 December 2026 · [T-Rux #1](https://git.uibcdf.org/MolI/trux/issues/1)**

Strict ordinary Delaunay rejects a tested exact power tie. All 68 accepted
TopoMT controls kept their SciPy cell supports. The other nine now have
machine-readable witnesses. With the experimental ordinary symbolic
policy all 77 returned meshes. Changing a valid diagonal can change
downstream atom supports. [TopoMT adoption remains deferred](plan.md#3-topomt--adoption-deferred).
The consumer owns the fallback decision.

## Strict diagnostics

Use `import trux as trx` with the [current package](README.md#project-name). For example, on prepared nm coordinates
with a local-to-global site map `atoms`, a caller can record a failure
without parsing a message or changing the input.

```python
try:
    mesh = trx.triangulate(points, profile="connectivity")
except (trx.GeometryError, trx.EngineError) as exc:
    affected = [atoms[i] for i in exc.site_indices]
    if exc.code == "exact_power_tie":
        print(exc.generating_sites, exc.tested_site)
    print(exc.category, exc.code, affected)
    raise
```

Native geometry and input failures derive from `ValueError`. Construction
budget and internal failures derive from `RuntimeError`. Python argument
and NumPy type validation can still raise plain exceptions. The Rust
[error type](../src/lib.rs) provides `category()`, `code()` and
`site_indices()`. Match codes, not English diagnostic text. Input indices
are zero-based. They refer to the failing mesh. A pair is still atomic.

| Category | Code | Affected rows |
| --- | --- | --- |
| `duplicate_input` | `duplicate_position` | First and repeated site, including signed zero |
| `rank_failure` | `no_spatial_seed` | Four trial seed indices, possibly repeated. The heuristic can fail even at full rank |
| `degeneracy` | `exact_power_tie` | Four oriented generating sites then the tested site |
| `degeneracy` | `invalid_cavity_orientation` | Four sites of a flat or inverted cone |
| `capacity_limit` | `site_limit` or `capacity_limit` | Empty for too many sites, cell, walk, worker creation or event budget exhaustion |
| `internal_inconsistency` | `internal_inconsistency` | Empty for invariant failures such as broken links |
| `invalid_input` | `invalid_input` | Empty for invalid arguments including a disallowed thread count |

`trx.supports_site_count(n)` checks only `4 <= n <= 40000` before any
array preparation. `trx.provider_info()` returns the provider, native
package version, SHA-256 of the loaded extension file and limits. The
first request hashes the file and caches the result. Keep it unchanged
for the lifetime of the process. A request can still exceed 600,000
cell slots including exterior cells, 4,096 construction walk steps or
600,000 symbolic events. There is no partial mesh on failure.

## One global choice

`trx.triangulate_with_report(points, profile="topology")` returns
`(mesh, report)`. It uses the same selection, CPU and buffer contract as
[triangulate](profiles.md). The report records provider, execution policy,
admitted thread budget, weighted flag, tie policy, tie key and events.
There is no automatic schedule switch. The actual number of busy workers
may vary. Plain strict calls allocate no event log and hash no binary.

Pass `tie_policy="symbolic"` for **ordinary sites only**. In Rust call
`triangulate_symbolic` with `Execution::Cpu(n)`, `Dual` or `Spatial(n)`.
Weighted inputs, including zero weights, apply the
[final lower-support check](#weighted-insertion-and-final-supports) after
any provisional tie. Duplicate coordinates, failed seeds, zero-volume cones
and unresolved cases still refuse explicitly. The rule works with prepared
coordinates and weights in the caller's units.

- Order sites by increasing numeric XYZ, treating signed zeros equally.
  To carry identities across frames supply `site_keys`, a contiguous
  vector of distinct `uint64` values kept aligned with the points. Then
  increasing key order replaces XYZ. A different order may change the
  chosen subdivision. Keep the mapping and keys in the consumer record.
- Conceptually add a positive infinitesimal ε raised to the one-based
  priority rank to each lifted height. For an exact zero of
  `det[1 x y z h]` inspect the height cofactors in priority order.
  Deleting zero-based row `i` gives `(-1)^i` times the orientation of
  the other four rows in their original order. The first nonzero
  coefficient gives the sign. A finite oriented cell has a nonzero
  query cofactor. No floating displacement or distance threshold is used.
- The rule restricts the same global lift to each face, including across
  worker boundaries. All nonzero power signs and spatial coordinates are
  unchanged. Compare unordered tetrahedra after mapping site indices
  back. Insertion order can change row order, table IDs, traversal,
  the first strict refusal and which intermediate ties get tested.
- `report.events` is a sorted `int32` matrix with six columns. Each row
  records the four oriented generators, the tested site and the resolved
  sign, −1 for conflict or +1 otherwise. It includes repeated and
  speculative tests. A strict success returns shape `(0, 6)`. An empty
  trace does not establish general position. The event limit can reject
  a tie-heavy request even if the final mesh would fit.

## Weighted insertion and final supports

21 December 2026 · [T-Rux #6](https://git.uibcdf.org/MolI/trux/issues/6)

During weighted insertion an exact zero can belong to a lower support of
the current prefix and disappear when a later site is inserted. The
constructor uses the same lexicographic, infinitesimal lift priority
described above to continue through a zero. The height cofactors depend
only on spatial orientation. The priority affects exact zeros and leaves
the represented coordinates, weights and nonzero powers as supplied.

If the construction used this rule, it checks the unperturbed mesh
before any requested output is emitted. Each finite interior face is
checked once against its reciprocal cell's opposite vertex. A lower
support that spans multiple tetrahedra has a shared face inside that
support. A site absent from the mesh is checked against the lower
envelope in a containing tetrahedron, including a point on its boundary.
This catches an unused site on a lower support even when that support
is represented by one tetrahedron. A zero yields a final five-site
`PowerTie` witness. A negative power or inconsistent reciprocal face
is an engine error. The checks run after the selected construction
schedule completes. A weighted request that encounters no zero uses
the original predicate and output path. Weighted strict reports retain
their existing fields and empty ordinary event log.

The focused tests enumerate independent exact lower supports across
translations and input permutations and exercise serial, multiworker,
dual and spatial construction. Additional controls cover one-ULP offsets
from a real tie, an unused site exactly on a support and the adjacent
strictly hidden weight. An exploratory integer oracle checked two
orders of 200 eight-site clouds. All 156 unique requests returned the
expected cells and hidden sites, and all 244 tied requests returned an
exact witness belonging to a final supporting plane.

An isolated OpenCASTp source receiver used the regular T-Rux constructor
on the 66-site weighted control. The three frames around the transient
tie reproduced all feature measurements and atom maps from canonical
Qhull, including two pockets, two branched channels and thirteen mouths
at the tie. The T-Rux route returned the mesh directly. The final-tie
control retained the typed rejection. On a physical GPU and in hybrid
execution, CUDA produced both neighboring meshes and declined the middle
frame. The CPU T-Rux constructor completed that frame directly, including
with the Qhull recovery option enabled. Both double and mixed precision
passed live and batched calls. The original CUDA source was used in the
receiver, and the device had no compute clients after the runs. The
focused checks passed 118 Python tests and 22 Rust tests.

In twelve alternating one-core pairs per input, the regular output and
hidden-site buffers matched on all runs. Median complete request times:

| Prepared weighted input | Previous | Candidate |
| --- | ---: | ---: |
| 8GLV QN | 157.30 ms | 155.69 ms |
| 5CNA | 26.66 ms | 26.63 ms |

The [receipts](evidence/weighted_final_supports.json) identify the
separate builds and include complete timing pairs. Repeat with
`benchmarks/compare_outputs.py --baseline OLD_TRUX_PACKAGE --angstrom-npz INPUT --rounds 12 --profiles regular`
on one CPU. The prepared inputs come from OpenCASTp's shared development
data at `columnar-natural-recovery-2026-12-07/8glv-QN-input.npz` and
`whole-analysis-restored-2026-12-03/inputs/5cna-input.npz`. The new
integer-valued regression cases run with
`python -m pytest --receptor=llm tests/test_geometry.py -k 'weighted or near_tie'`.

## What other engines do

[Qhull](https://www.qhull.org/html/qdelaun.htm) can represent a
cospherical region as a merged facet. Its [options](https://www.qhull.org/html/qh-optq.htm)
include `Qt` to triangulate facets and `QJ` to perturb input coordinates
internally. [SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.Delaunay.html)
always enables `Qt`. Returning rows alone cannot establish positive
volume on the original input.

Independent engines offer useful precedents. [CGAL](https://github.com/CGAL/cgal/blob/main/Triangulation_3/include/CGAL/Delaunay_triangulation_3.h#L1277-L1301)
uses lexicographic perturbation order and orientation tests.
[TetGen](https://github.com/libigl/tetgen/blob/master/tetgen.cxx#L4868-L4931)
orders point marks and accounts for permutation parity in its symbolic
sphere predicate. [Geogram](https://brunolevy.github.io/geogram/predicates_8h.html)
exposes symbolic predicates with lexicographic or address order.
Coordinate or stable key order avoids dependence on memory placement.
These are source comparisons. Only SciPy/Qhull and TetraRex were executed.

## Nine strict witnesses

The [replay](../benchmarks/ties.py) records [all 77 inputs](evidence/ties.jsonl).
The next table gives serial strict witnesses for the original order.
The last two columns count exactly flat tetrahedra on the original
binary64 points for SciPy 1.18.1 defaults and for explicit
`Qbb Qc Q12 QJ`. The latter run omits `Qz`. These are separate option
sets. They do not isolate the effect of one switch.

| Fixture | Generators | Tested | Symbolic cells | Events | Tied interior faces | Flat default | Flat QJ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| argon_cube | 0, 6, 7, 5 | 1 | 6 | 18 | 6 | 0 | 2 |
| pathological_perfect_cube | 56, 24, 60, 18 | 59 | 140 | 285 | 155 | 32 | 151 |
| rough_surface | 45, 25, 0, 11 | 20 | 237 | 242 | 112 | 15 | 130 |
| surface_cleft | 177, 29, 203, 173 | 33 | 7217 | 12618 | 6953 | 1612 | 3507 |
| surface_funnel | 0, 227, 72, 24 | 342 | 2185 | 5189 | 2133 | 503 | 1362 |
| surface_groove | 142, 86, 161, 89 | 158 | 745 | 1294 | 654 | 176 | 727 |
| parallel_passages | 0, 15, 13, 14 | 12 | 28 | 32 | 8 | 3 | 16 |
| separated_gates | 0, 5, 3, 4 | 2 | 4 | 2 | 0 | 0 | 0 |
| twin_hexagonal_pores | 0, 36, 103, 100 | 1 | 452 | 452 | 240 | 67 | 249 |

The 11,014 symbolic tetrahedra on these nine fixtures all had positive
orientation. Each mesh used every site. All nine kept identical canonical
supports in original and reversed order under `cpu` with 1, 2 and 4
threads, `cpu_dual` with 2 and `cpu_spatial` with 2 and 4. Only two
default Qhull outputs and one QJ output kept the same supports on reversal.
A changed diagonal alone need not indicate an error. In `separated_gates`
both recorded ties were intermediate. No final internal face was tied.

The checker converts each binary64 point to exact integers on a common
scale. It checks the strict witness, each recorded sign, positive
orientations, unique cells, all local power decisions across internal
faces, and opposite apex sides. It rebuilds the face and edge tables
and reciprocal slots. Boundary edges occur twice. For each boundary
plane it tests **all** sites for support and compares accumulated triangle
area with an independent 2D convex hull of the coplanar sites. Internal
faces cancel, leaving a positive chain with single hull coverage. This
checks for holes and interior overlap on these fixtures. It is an offline
verification, not a per-call certificate.

The [small controls](../tests/test_geometry.py) independently enumerate
lower facets with integer heights, including reversed caller priorities,
and test both opposite face slots and sorted edge pairs. A separate 343-site
[grid](../tests/test_profiles.py) crosses spatial partitions with shuffled
64-bit keys. A one-ULP perturbation checks that a nonzero sign stays
untouched. None of these controls determines downstream DFND equivalence.

## Cost of the strict profiles

The [controlled timings](evidence/ties_timing.jsonl) hold spatial
dispatch fixed and change the diagnostics implementation. Each entry
compares 16 alternating pairs on QN (36,193 sites), pinned to a rotating
single core or all of cores 10–13. The [driver](../benchmarks/regions.py)
checks complete byte-identical arrays. The table gives median elapsed ms
including release and the median within-pair change `100 × (new/old − 1)`.
Negative changes are faster. Input preparation, independent verification
and hashing are outside timing. The runs measure ordinary strict calls
without reports and strict weighted calls. They do not price event logging.

| Profile | Workers | Before diagnostics | With diagnostics | Paired change |
| --- | ---: | ---: | ---: | ---: |
| connectivity | 1 | 234.94 | 230.80 | −0.1% |
| topology | 1 | 334.72 | 330.80 | −3.0% |
| regular | 1 | 251.34 | 248.24 | −0.4% |
| topology | 4 spatial | 238.44 | 237.86 | +3.5% |
| regular | 4 spatial | 175.94 | 175.46 | +1.4% |

A [second comparison](evidence/ties_combined.jsonl) includes both
[dispatch](dispatch_results.md) and diagnostics against the original
snapshot in the TopoMT review. It uses four spatial workers, the same
16-pair protocol and complete strict output checks.

| Case | Profile | Original ms | Final ms | Paired change | Faster pairs |
| --- | --- | ---: | ---: | ---: | ---: |
| QN | regular | 190.42 | 182.64 | −3.6% | 11 |
| IH | regular | 179.43 | 179.28 | +0.8% | 7 |
| 2HGR | regular | 110.04 | 108.51 | −6.6% | 11 |
| 5CNA | regular | 43.83 | 46.05 | +4.2% | 5 |
| QN | topology | 241.12 | 238.89 | −5.8% | 10 |

Results depend on the input and shared host load. Keep spatial scheduling
experimental. The [earlier repeated comparison](dispatch_results.md)
covers the dispatch change in isolation. The small 5CNA result and
variable IH result warrant follow-up before wider use.

## Repeated frames

A [disposable variant](evidence/ties_scratch.patch) retained only cleared
cell and mark vectors, with a 16 MiB retained-capacity ceiling on a
single pinned thread. It recomputed every frame and exposed counters.
The [driver](../benchmarks/scratch.py) added independent synthetic
displacements with standard deviation 0.0001 nm to prepared ordinary
centers. All 17 frames per request had distinct cell supports. Every
output matched a fresh strict construction byte for byte. The [raw
samples](evidence/ties_scratch.jsonl) include the cold call, followed by
16 verified capacity hits. Times below include release. The memory column
covers retained vector capacity only. Total working memory is higher.

| Input | Profile | Retained bytes | Warm baseline ms | Warm reuse ms | Paired change |
| --- | --- | ---: | ---: | ---: | ---: |
| 5CNA | connectivity | 1,822,464 | 44.18 | 42.48 | −3.7% |
| 5CNA | topology | 1,822,464 | 60.36 | 59.30 | −2.9% |
| QN | connectivity | 9,120,636 | 240.62 | 233.31 | −0.7% |
| QN | topology | 9,120,636 | 314.87 | 335.13 | +0.9% |

Keep this out of the installed API. The larger packet gives little return
for the retained memory. A future reusable workspace would need explicit
ownership, a total byte and worker budget, release on close and reset
after errors or changing site count. Rebuild or certify every frame.
Measure throughput across [independent frames](pair_results.md)
separately from single-frame latency.

## Reproduction

Use the [evaluation environment and CPU limits](evaluation.md) and a
fresh absolute scratch directory `work`. The optional replay below uses
TopoMT only to prepare the coordinate packet. It follows the
[TopoMT review](https://git.uibcdf.org/MolI/topomt/src/commit/ac303354c2442abb4f8199f49c06970cee05c277/devguide/DFND/tetrarex_mesh_review.md)
and checks its original `47a8fdc` input digest. MolSysMT warned about
legacy PDB bond inference. Only selected positions were used. No
molecular package is required for the numerical API or test suite.

```bash
# Restore the snapshot in a disposable copy before checking its hashes.
topomt="$PWD/../topomt"
mkdir "$work/ties-study"
cp -R Cargo.toml Cargo.lock pyproject.toml README.md MANIFEST.in src python benchmarks tests devguide "$work/ties-study/"
git -C "$work/ties-study" apply "$PWD/devguide/evidence/links_baseline.patch" \
  "$PWD/devguide/evidence/links_drivers.patch"
cd "$work/ties-study"
sha256sum -c devguide/evidence/ties.sha256
(
  cd "$topomt"
  PYTHONPATH="$PWD" python - "$work/fixtures.npz" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys

import molsysmt as msm
import numpy as np
from topomt import pyunitwizard as puw
from topomt.dfnd.graph import DelaunayFlowNetwork as DFN

folders = ("topomt/data/synthetic", "topomt/data/systems/synthetic")
packets = {}
digest = sha256()
for path in sorted(p for folder in folders for p in Path(folder).glob("*.pdb")):
    system = msm.convert(str(path.resolve()), to_form="molsysmt.MolSys", structure_indices=0)
    ids = DFN._select_atoms(system, "all", "exclude")
    xyz = msm.get(system, selection=ids, coordinates=True)
    p = np.ascontiguousarray(puw.get_value(xyz, to_unit="nm")[0], dtype=np.float64)
    digest.update(path.as_posix().encode() + b'\0' + sha256(path.read_bytes()).digest() + sha256(p.tobytes()).digest())
    packets[str(path)] = p
assert digest.hexdigest() == "7b3caf8693cbb082fc4983b1ccd7b79cae92f31c5561befaae38e88ab6f2a3fe"
np.savez(sys.argv[1], **packets)
PY
)
```

The [source patch](evidence/ties_baseline.patch) restores the previous
kernel. The [test and driver patch](evidence/ties_drivers.patch) is only
needed for full historical study copies. Every variant must have its own
target and package path. Set `a`, `b`, `chains` and `inputs` as in the
[fixture instructions](evaluation.md#correctness-controls). Adjust CPU
affinity to cores available on the host.

```bash
for build in final before original recycle; do
  root="$work/$build"
  mkdir "$root"
  cp -R Cargo.toml Cargo.lock src python "$root/"
  case "$build" in
    before|original) git -C "$root" apply "$PWD/devguide/evidence/ties_baseline.patch" ;;
    recycle) git -C "$root" apply "$PWD/devguide/evidence/ties_scratch.patch" ;;
  esac
  if [ "$build" = original ]; then
    git -C "$root" apply "$PWD/devguide/evidence/dispatch_baseline.patch"
  fi
  target="$work/target-$build"
  CARGO_TARGET_DIR="$target" cargo build --manifest-path "$root/Cargo.toml" --locked --release --features python
  pkg="$work/lib-$build/tetrarex"
  mkdir -p "$pkg"
  cp "$root/python/tetrarex/__init__.py" "$pkg/"
  cp "$(find "$target" -path '*/release/libtetrarex.so')" "$pkg/_native.so"
  sha256sum "$pkg/_native.so"
done
export PYTHONPATH="$work/lib-final"
taskset -c 10-13 python benchmarks/ties.py "$work/fixtures.npz" > "$work/replay.jsonl"
tail -n +2 "$work/replay.jsonl" | cmp - <(tail -n +2 devguide/evidence/ties.jsonl)
compare_ties() {
  nice -n 10 taskset -c 10-13 python benchmarks/regions.py "$1" --identical --rounds 16 \
    --baseline "$work/lib-$2/tetrarex" --threads "$3" --profiles "${@:4}"
}
compare_ties "$b" before 1 connectivity topology regular
compare_ties "$b" before 4 topology regular
for packet in "$b" "$chains/8glv-IH-input.npz" "$inputs/2hgr-input.npz" "$a"; do
  compare_ties "$packet" original 4 regular
done
compare_ties "$b" original 4 topology
for packet in "$a" "$b"; do
  for profile in connectivity topology; do
    PYTHONPATH="$work/lib-recycle" nice -n 10 taskset -c 12 python \
      benchmarks/scratch.py "$packet" "$work/lib-final/tetrarex" "$profile"
  done
done
```

On Ixtlilton, Linux x86_64, Python 3.14.10, NumPy 2.5.5, SciPy 1.18.1,
Rust 1.100.0, 26 Rust tests passed in debug and release. Both the source
extension and a fresh isolated wheel install passed 137 Python tests,
[728 geometry controls](evidence/controls.jsonl), [six larger controls](evidence/spatial_large.jsonl)
through 40,000 sites, and the same 77 replay rows. The receiver used a
separate Cargo target. The [manifest](evidence/ties.sha256) identifies
sources, drivers and evidence. Binary fingerprints are specific to the
build environment.

| Artifact | SHA-256 |
| --- | --- |
| Source extension | `04f294f5927439990e994c001b9a579214c2b44d8102ed4f496482bb8caecdc3` |
| Wheel | `489facb0968e176a33a28c09b1568e4174158aeea023ec5fc7ebe34c3325aa36` |
| Installed extension | `72d0cc343b0f51a89e6a8cbece138810aa903bf9861b3215b457c12d6b5c3368` |
