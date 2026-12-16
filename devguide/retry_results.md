# Query-relative power tests and spatial retries

16 December 2026 · Ixtlilton · Xeon E5-2630 v4 · Linux x86_64

Use the inserted point as the common subtraction origin for a cavity
traversal. Across 512 paired T-Rux requests, the median elapsed saving
was **3.42%** and aggregate process CPU saving was **3.26%**. The
candidate won 341 pairs. Every requested output matched the reference
byte for byte. Some individual requests lost time. The
[precision and execution tests](mode_results.md) cover a wider set of
requests than the timings.

## What work survived a spatial retry?

The [worker study](jobs_results.md) showed material time spent replaying
insertions after a merge. We measured how much of the work done before
deferral might still apply. The [counter build](evidence/retry_work.patch)
records a query ID, location steps, initial cell, number of owned first
visits and ordered finite power tests with their conflict decisions.
The [driver](../benchmarks/retries.py) compares the full release output
with that of the probe before accepting counters. Replaying a deferred
query in region order must match its ID. For the same four generating
sites the decisions must agree, even if the vertices have been reordered.

Both [series A](evidence/retry_countsA.jsonl) and
[series B](evidence/retry_countsB.jsonl) covered eight inputs and two
worker counts in each geometry. All 32 configurations reproduced the
same per-round counters and output digests. Count each configuration
once. The first three columns of counts classify the first encounter
with a foreign cell by how many owned cells had already been visited.
A location step includes exterior cells. An ordinary seed can bypass a
power test. These counters measure different work.

| Geometry | Workers | Immediate | After one | After more | Abandoned walk | Replay walk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Weighted | 2 | 1,291 | 1,484 | 8,418 | 109,302 | 137,724 |
| Weighted | 4 | 2,820 | 2,952 | 16,442 | 214,430 | 264,746 |
| Ordinary | 2 | 1,305 | 1,460 | 8,425 | 108,497 | 137,224 |
| Ordinary | 4 | 2,793 | 2,970 | 16,433 | 213,606 | 263,915 |

| Geometry | Workers | Abandoned tests | Replay tests | Common prefix | Earlier match anywhere |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weighted | 2 | 131,704 | 585,185 | 8,168 | 39,380 |
| Weighted | 4 | 243,060 | 1,126,049 | 16,299 | 72,437 |
| Ordinary | 2 | 122,178 | 573,598 | 6,505 | 36,852 |
| Ordinary | 4 | 223,535 | 1,099,723 | 12,739 | 67,016 |

With four weighted workers 16,442 of 22,214 attempts had visited at
least two owned cells before deferral. Yet only 6.43% of replay power
tests had appeared anywhere in the earlier attempt, and only 1.45%
lay in identical prefixes. Ignoring vertex order found no extra matches.
These fractions concern the replay stage alone. Recording all decisions
would also cost memory and work on successful insertions. Keep replay
unchanged, including error order and symbolic logging.

## Reuse inside one traversal

A common origin is available before any lookup. Moving the inserted site
from the last row to the first preserves the sign by an even permutation.
See the [algebra and bounds](design.md#predicate-filters). The quick
mesh-wide power check can now inline in the flood. A separate function
handles the local bound and exact recovery. This gives the compiler a
chance to reuse invariant loads without adding per-worker tables. Ties
still report the original generating sites followed by the query.

The initial pilots used eight pairs each on 5CNA, 2HGR, QN and IH with
four spatial workers, plus eight each on QN with one and two workers.
All requests were weighted. These preliminary runs did not enter the
final comparison. Each [patch](evidence/retry_pilot_hoist.patch) in
this group applies to the same parent revision.

| Variant | Change | Median wall saving | Wins |
| --- | --- | ---: | ---: |
| [origin](evidence/retry_pilot_origin.jsonl) | Rotate rows only | 3.55% | 31/48 |
| [hoist](evidence/retry_pilot_hoist.jsonl) | Rotate and inline the quick test | 3.97% | 35/48 |
| [cache](evidence/retry_pilot_cache.jsonl) | 64 slots per worker for translated sites and heights | −20.21% | 5/48 |
| [full](evidence/retry_pilot_full.jsonl) | One translation slot per site per worker | −23.04% | 2/48 |
| [liftq](evidence/retry_pilot_liftq.jsonl) | Precompute heights relative to site zero | −6.41% | 17/48 |
| [rowq](evidence/retry_pilot_rowq.jsonl) | Store each height beside its point | −11.22% | 8/48 |

The height pilots used a provisional doubled mesh threshold and fell
back to the original predicate. They are discarded timing experiments
with no qualification of that threshold. All pilot output hashes
matched. Including the second CPU set gave 2.50% for
[rotation](evidence/retry_pilot_origin-b.jsonl) and 3.34% for
[rotation with inlining](evidence/retry_pilot_hoist-b.jsonl), 96 pairs
each. The added storage in the other pilots gave no reason to proceed.

## Complete calls

The [first set](evidence/retry_first.jsonl) on cores 10–13 saved 2.46%
and the [second set](evidence/retry_second.jsonl) on cores 16–19 saved
4.01%. Each included 256 pairs. For weighted inputs we used Å and
`(r + 1.4)²` in Å². Ordinary requests used nm. The
[driver](../benchmarks/regions.py) warmed both builds, alternated the
first build and rotated the assigned CPUs every two pairs.

Elapsed time includes validation, worker setup, construction, recovery,
output materialization, teardown and result release. Process CPU time
includes workers through return. Input preparation, hashing and oracle
comparisons were outside both timers. Each pair contributes its own
`100 × (1 − candidate / reference)`. Its median can differ from the
ratio of the two separate timing medians. Across all pairs the middle
half ranged from −2.39% to 10.47%. Reference-first pairs saved 4.56%,
candidate-first pairs 2.13%. Peak sampled process-family RSS during
the two series was 273,484 KiB.

| Request | Route | Threads | Wall saving | CPU saving | Wins |
| --- | --- | ---: | ---: | ---: | ---: |
| Regular, 5CNA + 2HGR + QN | cpu | 1 | 4.73% | 4.71% | 57/64 |
| Same three | cpu_spatial | 2 | 4.74% | 4.01% | 48/64 |
| Regular, eight inputs | cpu_spatial | 4 | 1.83% | 1.61% | 148/256 |
| Regular, QN | cpu_dual | 2 | 4.77% | 3.87% | 13/16 |
| Regular, QN | cpu | 2 | 6.20% | 7.05% | 12/16 |
| Regular, QN | cpu | 4 | 12.34% | 10.18% | 12/16 |
| Connectivity, QN | cpu | 1 | 0.77% | 0.78% | 10/16 |
| Connectivity, QN | cpu_spatial | 4 | 2.54% | 4.63% | 11/16 |
| Topology, 5CNA | cpu | 1 | 1.75% | 1.90% | 11/16 |
| Topology, 5CNA | cpu_spatial | 2 | 1.22% | 1.60% | 9/16 |
| Topology, 5CNA | cpu_spatial | 4 | 1.59% | 0.16% | 10/16 |

For regular QN on one core the two medians were 179.30 and 163.74 ms,
a paired saving of 6.54% with 28 wins in 32 pairs. Two spatial workers
saved 5.30% and four saved 1.08%. Four spatial workers lost 2.00%
on 5CNA and 1.78% on 2HGR, each winning 13 of 32 pairs.
On a [distant-site control](evidence/retry_outlier.jsonl) the one-core
candidate lost 0.52% for regular and 3.16% for connectivity, with
respectively 12 and 8 wins in 24 pairs. These small series on a shared
host warrant further measurement. The optimization leaves defaults unchanged.

## Independent checks

The selected source build passed 44 Rust tests in both debug and release,
Clippy and 249 Python tests. The [forward](evidence/retry_visits.jsonl)
and [reverse](evidence/retry_reverse.jsonl) comparisons each matched
[prior traversal records](evidence/jobs_visits.jsonl) on 24 combinations
of input, geometry and worker count, including 15,481,572 exposed faces
per pass. We excluded the time of the instrumented runs.

The [independent controls](evidence/controls.jsonl) cover 720 generated
triangulations and eight stored cases. We also reproduced the
[larger cases](evidence/spatial_large.jsonl) through 40,000 sites, the
[other four weighted Qhull controls](evidence/walk_controls.jsonl),
both forced edge strategies on 5CNA and QN and [77 key-policy cases](evidence/retry_keys.jsonl)
with nine ties. The legacy PDB bond inference warning did not change
the coordinate digest. These are T-Rux source checks. Consumer adoption
and an installed receiver remain separate work.

| Build | Mesh SHA-256 prefix | Predicate SHA-256 prefix | Native SHA-256 prefix |
| --- | --- | --- | --- |
| Reference | c5a0c62e | c15e0fe2 | af80dd50 |
| Counter | a2be7726 | c15e0fe2 | 476484b2 |
| Selected | a7aafbf5 | 27c2767d | b53e57d0 |
| Precision audit | a7aafbf5 | 0db22f50 | e0322652 |

## Reproduction

From the T-Rux root use the stored measurements directly.

```bash
e=devguide/evidence
sha256sum --quiet -c "$e/retry.sha256"
python -S benchmarks/retries.py --report "$e"/retry_counts{A,B}.jsonl
python benchmarks/cofactors.py "$e"/retry_{first,second}.jsonl
for k in origin hoist; do
    python benchmarks/cofactors.py "$e"/retry_pilot_"$k"{,-b}.jsonl
done
cat "$e/retry_precision.jsonl"
```

For a fresh source comparison follow the [boundary setup](boundary_results.md#reproduction)
from `set -eu` through the definition of `cna`, setting
`prior=77213d6227235138d5d26d45290ed7dc35b0e5d4` before extraction.
Include `src/predicates.rs` and `src/spatial.rs` in the build hashes.
Use a separate source tree, target and Python import root for every
variant. Follow the [walk study](walk_results.md#reproduction) from
`an=$shared/...` through the first and second series summary. Omit its
parent and bridge builds. Reuse its additional controls and cavity
traces. Run the [mode checks](mode_results.md#reproduction) separately.

```bash
e=devguide/evidence
variant() {
    cp -R "$work/original" "$work/$1"
    patch -p1 -d "$work/$1" < "$e/retry_$2.patch"
    build_variant "$1"
}
variant probe work
trace() {
    local name=$1 cores=$2
    shift 2
    PYTHONPATH="$work/probe-lib" nice -n 10 taskset -c "$cores" \
        python benchmarks/retries.py --baseline "$work/original-lib/trux" \
        "$@" > "$work/$name.jsonl"
}
trace countsA 10-13 "$cna" "$hgr" "$vm" "$an" "$mrg" "$dha" "$qn" "$ih"
trace countsB 16-19 "$ih" "$qn" "$dha" "$mrg" "$an" "$vm" "$hgr" "$cna"
python -S benchmarks/retries.py --report "$work"/counts{A,B}.jsonl
for k in origin hoist cache full liftq rowq; do
    variant "$k" "pilot_$k"
    for p in "$cna" "$hgr" "$qn" "$ih"; do
        bench "$k" 10-13 original "$k" "$p" 8 --profiles regular --threads 4
    done
    bench "$k" 10-13 original "$k" "$qn" 8 --profiles regular --threads 1 2
done
for k in hoist origin; do
    for p in "$ih" "$qn" "$hgr" "$cna"; do
        bench "$k-b" 16-19 original "$k" "$p" 8 --profiles regular --threads 4
    done
    bench "$k-b" 16-19 original "$k" "$qn" 8 --profiles regular --threads 2 1
done
```

Generate `outlier.npz` with the [distant-site block](orientation_results.md#reproduction).
For `hoist`, `origin` and `stage` run the following with each build name in `k`.

```bash
bench "extreme-$k" 10-13 original "$k" "$work/outlier.npz" 24 \
    --profiles regular connectivity --threads 1
```

Follow the site's current resource policy. Our local policy and process
monitor had SHA-256 prefixes `185ab7b0` and `7fd64e49`. The bounded local
route used two compiler jobs, single-threaded BLAS, up to four physical
cores, low priority and a shared host. The monitor checked pressure,
RSS and threads every 0.3 seconds. Each command had a limit of at most
165 seconds, 3,400 MiB sampled family RSS and 64 threads. There was no
exclusive allocation. Retire disposable builds and caches after checking
the evidence.
