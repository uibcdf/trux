# Sharing face calculations during the construction walk

16 December 2026 · Ixtlilton · Xeon E5-2630 v4 · Linux x86_64

**Keep the shared cross products for finite cells.** Across 512
paired T-Rux calls the median elapsed time saving was 1.69% and
the median process CPU saving was 1.52%. The candidate won 311
pairs. Requested output bytes matched throughout. One-core weighted
requests improved in 49 of 64 pairs, with a median saving of 2.19%.
Smaller gains on the spatial schedule varied with input and timing
order. These measurements cover CPU source builds on a shared host.
Consumer pipelines, installed packages, GPU and hybrid execution
remain outside this comparison.

## Complete CPU calls

The [first series](evidence/walk_first.jsonl) on cores 10–13 saved
1.76% over 256 pairs and the [second](evidence/walk_second.jsonl) on
cores 16–19 saved 1.54% over 256 pairs. The second reversed the
input order for the four-worker comparison. The middle half of
the paired savings ranged from −4.82% to 8.08% using inclusive
quartiles. The median saving was 3.18% when the reference ran first
and 0.63% when the candidate ran first.

The [driver](../benchmarks/regions.py) warms up both extensions for
each request, gives them the same CPUs, alternates the first build
and rotates the first CPU every two pairs. Wall time includes
validation, setup, construction, recovery, materialization, worker
shutdown and releasing the result. Process CPU time measures all threads
through return. Hashing, independent checks and preparation of input
arrays are outside both clocks. Peak sampled process tree RSS for
the main measurements was 275,116 KiB, including both extensions and
checks. It cannot separate the builds' memory use.

Each saving is the median of `100 × (1 − candidate / reference)` over
matching calls. Negative savings mean a slowdown. The overall figure
weights every pair equally, including 256 four-worker weighted pairs.

| Profile | Schedule | Threads | Wall saving | CPU saving | Wins |
| --- | --- | ---: | ---: | ---: | ---: |
| Regular | CPU | 1 | 2.19% | 2.19% | 49/64 |
| Regular | General CPU | 2 | −1.35% | 0.62% | 7/16 |
| Regular | Specialized CPU | 2 | −0.26% | 1.07% | 7/16 |
| Regular | Spatial | 2 | 0.71% | 0.79% | 40/64 |
| Regular | General CPU | 4 | 4.36% | 4.49% | 12/16 |
| Regular | Spatial | 4 | 0.91% | 0.78% | 142/256 |
| Topology | CPU | 1 | 2.13% | 1.94% | 12/16 |
| Topology | Spatial | 2 | 2.74% | 1.66% | 10/16 |
| Topology | Spatial | 4 | 5.39% | 5.28% | 11/16 |
| Connectivity | CPU | 1 | 6.23% | 5.58% | 13/16 |
| Connectivity | Spatial | 4 | −0.77% | 5.19% | 8/16 |

The regular one-core and two-worker spatial rows cover QN, 5CNA and
2HGR. The other regular schedules use QN except for the eight inputs
below. Topology covers 5CNA and connectivity covers QN.

| Four-worker spatial, regular | Sites | Wall saving | CPU saving | Wins |
| --- | ---: | ---: | ---: | ---: |
| 1MRG | 1,932 | 2.09% | 3.00% | 24/32 |
| 5CNA | 7,232 | 1.38% | −0.70% | 18/32 |
| VM | 8,553 | 5.72% | 2.06% | 18/32 |
| DHA | 8,687 | −0.77% | 1.90% | 15/32 |
| 1AON | 19,040 | −1.75% | −1.50% | 14/32 |
| 2HGR | 19,223 | 2.74% | 2.55% | 21/32 |
| IH | 36,045 | −2.80% | −1.83% | 12/32 |
| QN | 36,193 | 0.91% | 1.09% | 20/32 |

For a direct comparison against the version before sign extraction
changed, we ran another 96 pairs on [cores 16–19](evidence/walk_bridgeB.jsonl)
then [cores 10–13](evidence/walk_bridgeA.jsonl). The final build saved
1.74% on 5CNA (19/32), 2.26% on 2HGR (21/32) and 0.47% on VM (17/32).
These measure both changes together against `8eb9efb`. The main table
uses `53ab799` throughout.

A [separate stress run](evidence/walk_outlier.jsonl) used 3,072 points
including one at `(2²¹, 0, 0)`. On one core the final build lost 1.76%
on regular requests (10/24 wins) and saved 0.71% on ordinary
connectivity (14/24 wins). Keep this loose-bound case as a regression
control. Its reference is the previous implementation.

## Why revisit the four-worker results?

The [orientation study](orientation_results.md#follow-up-on-spatial-performance)
observed paired losses of 4.55% on 5CNA and 2.41% on 2HGR. We repeated
that exact binary comparison, adding 1MRG, VM, DHA and 1AON. The eight
inputs span 1,932 to 36,193 sites. In the [new 64 pairs](evidence/walk_repeat.jsonl)
the change saved 0.40% overall, 2.16% on 5CNA and 2.54% on 2HGR.
It lost 14.07% on VM. Small samples on this shared machine can move
in either direction.

We applied the same [timing patch](evidence/spatial_phases.patch) to
separate copies of those two revisions. Each input had eight pairs
on [cores 10–13](evidence/walk_phasesA.jsonl) and eight in reverse input
order on [cores 16–19](evidence/walk_phasesB.jsonl). Each pair alternated
which binary ran first. The [driver](../benchmarks/spatial_phases.py)
checked the full ordered list of deferred site IDs and the release
output digest, including hidden indices. Both matched in every call.
The retained digests also match between core sets.

| Input | Local jobs ms | Merge ms | Deferred insertions ms | Change in local ms | Change in merge ms | Change in deferred ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA | 10.991 | 0.618 | 9.849 | −0.218 | +0.060 | −0.199 |
| 2HGR | 34.169 | 1.474 | 21.647 | −0.033 | +0.078 | −0.356 |
| VM | 14.390 | 0.525 | 10.100 | +1.664 | −0.006 | +0.019 |
| IH | 58.171 | 4.450 | 31.108 | +5.583 | ≈0.000 | −0.039 |

Times are medians for `53ab799`. Changes are median paired differences
from `8eb9efb`, with positive values indicating longer times. Local time
includes dispatch, worker completion and collecting free slots. The
replay clock includes choosing the lead for the next round. Other
clocks cover prefix insertion and allocation, planning and copies,
and emission. The timers omit some setup and logging and perturb the
work. Use complete release calls for performance decisions.

The two earlier losses had no consistent counterpart in local work or
replay here. Merge changes were small. Even similarly sized inputs
behaved differently. Keep the same scheduler across sizes and measure
individual job durations and idle time before changing it.

## How the constructor finds the next cell

Previously each face test translated three points relative to the
first vertex of that face. [The new predicate](../src/predicates.rs)
translates four vertices relative to the incoming site once. It shares
one cross product between slots 0 and 1 and computes a second only if
the walk reaches the other pair. A full four-face check needs four
vector subtractions and two cross products instead of twelve and four.
An immediate exit can still cost an extra subtraction.

The [winding and error analysis](design.md#mesh-wide-bounds) uses
the same binary64 bounds. A separate helper tests the local bound on
the translated vectors when the mesh bound cannot certify the sign.
If needed, exact integer recovery uses the original face order. The
[walk](../src/mesh.rs) still skips the entry face, takes the first
strictly negative slot, stops on an exterior cell and respects the
same step limit. This only affects construction. The reusable query
locator, weights, tie policy and output layouts are unchanged.

## Screening

Each patch in the table applies to
`53ab799`. Each run paired eight weighted requests per input using
four spatial workers on 5CNA, 2HGR, VM and QN and one core on QN.
Four variants also ran on the second core set. The 400 pilot pairs
and synthetic stress cases are excluded from the main comparison.

| Variant | Serial saving | Spatial saving | Total saving | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Unroll the slot loop](evidence/walk_pilot_slots.patch) | 4.28% | −2.31% | −1.65% | 18/40 |
| [Also inline orientation](evidence/walk_pilot_inline.patch) | −1.13% | −0.60% | −0.60% | 18/40 |
| [Share cross products, retry the old predicate](evidence/walk_pilot_pair.patch) | 5.90% | 3.06% | 3.84% | 51/80 |
| [Reuse differences in the local bound](evidence/walk_pilot_reuse.patch) | 1.44% | 2.24% | 1.80% | 45/80 |
| [Mask candidate slots](evidence/walk_pilot_mask.patch) | 2.66% | 4.31% | 3.53% | 54/80 |
| [Separate the local bound helper](evidence/walk_pilot_compact.patch) | 5.40% | 1.49% | 2.08% | 53/80 |

The third pilot repeated work on uncertain faces. With one distant
point loosening the mesh bound it lost [4.83% weighted and 2.45%
ordinary](evidence/walk_extreme-pair.jsonl). Reusing the translated
vectors [saved 12.97% and 6.42%](evidence/walk_extreme-reuse.jsonl)
in those tests. Keeping the local calculation out of line
[lost 1.30% and saved 1.49%](evidence/walk_extreme-compact.jsonl)
and gave stronger serial QN results. The mask lost 11.96% on VM.
We took the last variant to the broader evaluation for its balance
of serial performance, early exit and reuse on uncertain inputs.
It lost 5.05% on four-worker QN in screening. The final source adds
comments and tests and has a distinct extension digest. All numbers
in the main comparison are fresh measurements of that build.

## Correctness

The [unit tests](../src/predicates.rs) compare the first eligible exit
against arbitrary precision determinants for every entry slot, including
the initial sentinel. They exercise all 24 vertex permutations of a
tetrahedron, queries exactly on a face and one representable step to
either side, a distant point, signed zero, cancellation and 256 random
inputs. Ordinary and weighted specializations must agree.

In test builds each finite walk step also evaluates the original
indexed scan and asserts the same first exit. The [trace driver](../benchmarks/flood_trace.py)
covered QN, IH, 5CNA and 2HGR in both weight modes with one core or
two or four spatial workers. All 24 configurations reproduced the
[previous visits and outputs](evidence/orientation_visits.jsonl)
in [forward](evidence/walk_visits.jsonl) and [reverse](evidence/walk_reverse.jsonl)
executable order. Each pass recorded 25,645,211 first visits during
cavity traversal, 11,840,487 expansions and 15,481,572 boundary faces.
These are cavity counts. The walk assertion runs before each cavity
and has no separate counter. The candidate performs extra checks in
these test binaries, so the recorded clocks are excluded from timing
comparisons.

All 42 Rust tests passed in debug and release, along with 173 Python
tests against the source build. The [oracle driver](../benchmarks/oracles.py)
reproduced [720 generated triangulations and eight saved controls](evidence/controls.jsonl)
and [six larger checks](evidence/spatial_large.jsonl) through 40,000
sites. The canonical weighted cells for the four extra inputs matched
SciPy/Qhull lower facets. The [tie replay](evidence/walk_keys.jsonl)
matched both key policies across 77 prepared inputs, including nine
exact ties. A legacy PDB bond inference warning during preparation
did not affect the coordinate digests. The [forced hash and dense
strategies](../benchmarks/strategies.py) matched canonical ordinary
supports for QN and 5CNA.

| Revision | Predicate SHA-256 prefix | Mesh SHA-256 prefix | Extension SHA-256 prefix |
| --- | --- | --- | --- |
| `8eb9efb` | `00645447` | `64d87fbf` | `e01962d4` |
| `53ab799` | `4f3702ab` | `2329ae7c` | `409b40c9` |
| This study | `c15e0fe2` | `c5a0c62e` | `2132d3d9` |

The [manifest](evidence/walk.sha256) pins the current sources,
scripts and evidence. Each paired series stores the loaded native
digests. The historical manifests belong to their original revisions.

## Reproduction

Use the [evaluation environment](evaluation.md) from the repository
root. These runs used Python 3.14.10 and Rust 1.100.0. The local
resource guide and process monitor had SHA-256 prefixes `185ab7b0`
and `7fd64e49`. The monitor sampled process tree RSS, threads and
host pressure every 0.3 seconds. Each build used two jobs and each
comparison had at most four physical cores. Follow the local limits
and choose available cores on the receiving machine.

The archived summaries run with only the Python standard library.

```bash
sha256sum --quiet -c devguide/evidence/walk.sha256
e=devguide/evidence
python benchmarks/cofactors.py "$e"/walk_{first,second}.jsonl
python benchmarks/cofactors.py "$e"/walk_{bridgeB,bridgeA}.jsonl
python benchmarks/cofactors.py "$e"/walk_repeat.jsonl
python benchmarks/spatial_phases.py --report "$e"/walk_phases{A,B}.jsonl
for k in slots inline pair reuse mask compact; do
    python benchmarks/cofactors.py "$e"/walk_pilot_"$k"*.jsonl
done
PYTHONPATH=benchmarks python - "$e"/walk_{extreme-*,outlier}.jsonl <<'PY'
from cofactors import samples, summary
import json, sys
for path in sys.argv[1:]:
    for row in map(json.loads, open(path)):
        print(path, row['profile'], summary(list(samples(row))))
PY
```

For a fresh run use [the setup from the boundary study](boundary_results.md#reproduction)
from `set -eu` through the definition of `cna`. Set
`prior=53ab799fb5f604d6caad2a9ed4c1f84491894d1b` before extraction,
include `src/predicates.rs` with `src/mesh.rs` in the source hashes
and keep each tree and Cargo target separate. Use this revision for
`stage`. The following function accepts both build names.

```bash
mkdir "$work/parent"
git archive 8eb9efba3954142978ba8f9f4de6d6e35fd6d45f | tar -x -C "$work/parent"
build_variant parent
an=$shared/whole-analysis-restored-2026-12-03/inputs/1aon-input.npz
mrg=$shared/whole-analysis-restored-2026-12-03/inputs/1mrg-input.npz
vm=$shared/columnar-natural-recovery-2026-12-07/8glv-VM-input.npz
dha=$shared/columnar-natural-recovery-2026-12-07/8glv-DHA-input.npz
bench() {
    local name=$1 cores=$2 prior=$3 current=$4 packet=$5 rounds=$6
    shift 6
    PYTHONPATH="$work/$current-lib" nice -n 10 taskset -c "$cores" \
        python benchmarks/regions.py "$packet" --baseline "$work/$prior-lib/trux" \
        --identical --rounds "$rounds" "$@" >> "$work/$name.jsonl"
}
for p in "$cna" "$hgr" "$vm" "$an" "$mrg" "$dha" "$qn" "$ih"; do
  bench first 10-13 original stage "$p" 16 --profiles regular --threads 4
done
bench first 10-13 original stage "$cna" 8 --profiles regular topology --threads 1 2
bench first 10-13 original stage "$cna" 8 --profiles topology --threads 4
bench first 10-13 original stage "$hgr" 8 --profiles regular --threads 1 2
bench first 10-13 original stage "$qn" 16 --profiles regular --threads 1 2
bench first 10-13 original stage "$qn" 8 --profiles regular --threads 2 4 --execution cpu
bench first 10-13 original stage "$qn" 8 --profiles regular --threads 2 --execution cpu_dual
bench first 10-13 original stage "$qn" 8 --profiles connectivity --threads 1 4
for p in "$ih" "$qn" "$dha" "$mrg" "$an" "$vm" "$hgr" "$cna"; do
  bench second 16-19 original stage "$p" 16 --profiles regular --threads 4
done
bench second 16-19 original stage "$qn" 8 --profiles connectivity --threads 4 1
bench second 16-19 original stage "$qn" 8 --profiles regular --threads 2 --execution cpu_dual
bench second 16-19 original stage "$qn" 8 --profiles regular --threads 4 2 --execution cpu
bench second 16-19 original stage "$qn" 16 --profiles regular --threads 2 1
bench second 16-19 original stage "$hgr" 8 --profiles regular --threads 2 1
bench second 16-19 original stage "$cna" 8 --profiles topology --threads 4
bench second 16-19 original stage "$cna" 8 --profiles topology regular --threads 2 1
python benchmarks/cofactors.py "$work"/{first,second}.jsonl | tee "$work/overall"
for p in "$cna" "$hgr" "$vm"; do
  bench bridgeB 16-19 parent stage "$p" 16 --profiles regular --threads 4
done
for p in "$vm" "$hgr" "$cna"; do
  bench bridgeA 10-13 parent stage "$p" 16 --profiles regular --threads 4
done
python benchmarks/cofactors.py "$work"/{bridgeB,bridgeA}.jsonl | tee "$work/bridge"
```

To check the four additional [weighted controls](evidence/walk_controls.jsonl)
recompute the lower facets using SciPy and Qhull.

```bash
PYTHONPATH="benchmarks:$PYTHONPATH" nice -n 10 taskset -c 10,11 python - "$mrg" "$an" "$vm" "$dha" > "$work/extra.jsonl" <<'PY'
import json
import sys
import numpy as np
from scipy.spatial import ConvexHull
from topology import canonical
from two_cpu import digest, read

for name, path in zip(("1MRG", "1AON", "VM", "DHA"), sys.argv[1:], strict=True):
    p,r = read(path)
    lift = np.sum(p*p, axis=1) - (r+1.4)**2
    hull = ConvexHull(np.column_stack((p,lift)))
    cells = canonical(hull.simplices[hull.equations[:,3] < 0])
    print(json.dumps(dict(case=name,mode="weighted",sites=len(p),cells=len(cells),
                          input_angstrom=digest(p,r),canonical=digest(cells.astype("<u8")))))
PY
cmp "$work/extra.jsonl" devguide/evidence/walk_controls.jsonl
```

For the phase study, first collect the release reference. Apply the
patch only in disposable copies. It writes diagnostic records to
standard error. The driver captures that descriptor in a single
benchmark process.

```bash
for p in "$cna" "$hgr" "$an" "$vm" "$mrg" "$dha" "$qn" "$ih"; do
    bench repeat 10-13 parent original "$p" 8 --profiles regular --threads 4
done
for k in parent original; do
    cp -R "$work/$k" "$work/$k-probe"
    patch -p1 -d "$work/$k-probe" <devguide/evidence/spatial_phases.patch
    build_variant "$k-probe"
done
trace_set() {
    local name=$1 cores=$2
    shift 2
    PYTHONPATH="$work/original-probe-lib" nice -n 10 taskset -c "$cores" \
        python benchmarks/spatial_phases.py --baseline "$work/parent-probe-lib/trux" \
        --reference "$work/repeat.jsonl" --rounds 8 "$@" > "$work/$name.jsonl"
}
trace_set phasesA 10-13 "$cna" "$hgr" "$an" "$vm" "$mrg" "$dha" "$qn" "$ih"
trace_set phasesB 16-19 "$ih" "$qn" "$dha" "$mrg" "$vm" "$an" "$hgr" "$cna"
python benchmarks/spatial_phases.py --report "$work"/phases{A,B}.jsonl
```

For pilot replay build each source copy once. Generate the same
[synthetic input](orientation_results.md#reproduction) using the
`outlier.npz` Python block there before the stress loop.

```bash
for k in slots inline pair reuse mask compact; do
    cp -R "$work/original" "$work/$k"
    patch -p1 -d "$work/$k" <"devguide/evidence/walk_pilot_$k.patch"
    build_variant "$k"
    for p in "$cna" "$hgr" "$vm" "$qn"; do
        bench "$k" 10-13 original "$k" "$p" 8 --profiles regular --threads 4
    done
    bench "$k" 10-13 original "$k" "$qn" 8 --profiles regular --threads 1
done
for k in pair reuse mask compact; do
    for p in "$vm" "$hgr" "$cna" "$qn"; do
        bench "$k-b" 16-19 original "$k" "$p" 8 --profiles regular --threads 4
    done
    bench "$k-b" 16-19 original "$k" "$qn" 8 --profiles regular --threads 1
done
for k in pair reuse compact stage; do
    bench "stress-$k" 10-13 original "$k" "$work/outlier.npz" 24 \
        --profiles regular connectivity --threads 1
done
```

Use the [cone study instructions](cone_results.md#reproduction)
for both trace orders and correctness checks, with `original` and
`stage` as above. For dispersion and timing order use the
[orientation study](orientation_results.md#reproduction) with
`walk_{name}.jsonl` in place of `orientation_{name}.jsonl`.
Retire disposable builds, caches and generated inputs after verification.
