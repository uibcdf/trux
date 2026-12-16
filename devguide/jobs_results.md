# Worker completion and serial replay in spatial triangulation

16 December 2026 · Ixtlilton · Xeon E5-2630 v4 · Linux x86_64

**Use one Rayon join for two regions. Keep the four-region iterator
and the current partition.** Across 288 paired two-worker requests,
median elapsed time fell 0.97% and process CPU time fell 0.24%.
The new path won 155 pairs. This is a small improvement on a shared
host and is sensitive to execution order. All requested output digests
matched. The change applies only to `cpu_spatial` with two workers.

## Two-region dispatch

With [two regions](../src/spatial.rs), one task owns the destination
and one owns the only peer. Both borrow the same frozen assignment.
Pass the estimated heavier job first to `rayon::join`. Reverse the
result pair when the peer leads. Both jobs must finish before looking
at either result. Propagate the region zero error first, then the peer
error. This removes the job vector, priority swaps and parallel
collection for this case. Ownership tests, recovery, partition,
worker budget and the sequence of replayed sites stay unchanged.

The two-worker subset saved 0.58% on [cores 10–13](evidence/jobs_twoA.jsonl)
and 1.09% on [cores 16–19](evidence/jobs_twoB.jsonl). The middle half
of the paired savings spanned −5.11% to 9.07%. The measurements
also include 32 four-worker control pairs on QN and 5CNA. These
executed the unchanged scheduling algorithm and showed a 5.02% median
saving. Such variation limits what can be attributed to code changes.
They are excluded from the two-worker figures. Peak sampled process
tree RSS for this comparison was 173,180 KiB.

| Two workers | Profile | Wall saving | CPU saving | Wins |
| --- | --- | ---: | ---: | ---: |
| 1MRG | Regular | −1.31% | −1.16% | 13/32 |
| 5CNA | Regular | −1.54% | −2.03% | 14/32 |
| VM | Regular | 1.09% | 1.47% | 17/32 |
| DHA | Regular | 2.10% | 0.64% | 22/32 |
| 1AON | Regular | −0.68% | −2.22% | 14/32 |
| 2HGR | Regular | 0.79% | −0.92% | 18/32 |
| IH | Regular | 0.83% | 0.88% | 18/32 |
| QN | Regular | 3.10% | 2.07% | 22/32 |
| All eight | Regular | 0.97% | 0.09% | 138/256 |
| QN | Connectivity | 1.67% | 1.20% | 8/16 |
| 5CNA | Topology | 2.28% | 1.77% | 9/16 |

The weighted median saving was 2.57% when the reference ran first
and −1.21% when the candidate ran first. As a sensitivity check, sum
the two consecutive measurements of each build on the same cores
before computing savings. Each such block runs each build first once.
This gave 0.69% and 3.03% wall savings on the two CPU sets and 1.51%
across all 128 blocks (73 wins). Block CPU savings were 0.60%.
We retained the direct join for its simpler two-task dispatch and
positive paired wall results on both core sets. Keep the previous
implementation as a control, particularly for 5CNA, 1MRG and 1AON.
The measurements do not justify selecting worker counts automatically.

## Complete CPU calls

The [comparison driver](../benchmarks/regions.py) runs the reference
and candidate on the same CPU set, alternates which runs first and
rotates the starting CPU every two pairs. Both builds warm up once
per configuration. We include validation, pool setup, construction,
merge, replay, exact recovery, output materialization, teardown and
result release in wall time. Process CPU time covers all threads
through return. Input preparation, hashing and independent output
checks are outside timing. A saving is the median of
`100 × (1 − candidate/reference)` on paired calls. Negative entries
mean longer calls. All timing runs require matching digests over
every requested buffer. The regular profile uses Å and weights
`(radii + 1.4) ** 2` in Å². Ordinary inputs use nm.

### Direct dispatch for all spatial requests

The [scoped variant](evidence/jobs_scoped.patch) saved 0.74% across
288 pairs on [cores 10–13](evidence/jobs_first.jsonl) and 0.84% across
288 on [cores 16–19](evidence/jobs_second.jsonl). The combined wall
saving was 0.80%, with 0.30% lower CPU time and 310/576 wins. The
middle half of the wall savings ran from −5.96% to 7.15% using
inclusive quartiles. The median was 1.85% with the reference first
and −0.18% with the candidate first. Peak sampled process tree RSS
was 250,084 KiB including both builds and checks.

| Profile | Workers | Wall saving | CPU saving | Wins |
| --- | ---: | ---: | ---: | ---: |
| Regular | 2 | 1.09% | 1.10% | 151/256 |
| Regular | 4 | −0.70% | −1.16% | 121/256 |
| Topology on 5CNA | 2 | 0.82% | 2.69% | 9/16 |
| Topology on 5CNA | 4 | 1.97% | 3.03% | 9/16 |
| Connectivity on QN | 2 | 3.76% | −0.17% | 10/16 |
| Connectivity on QN | 4 | 2.98% | 2.30% | 10/16 |

The four-worker weighted path lost time on seven of the eight
inputs. Better results in the shorter scope pilot did not carry over
to the wider comparison. The two-worker improvement motivated a
separate test of a direct fork for two regions.

## What blocked the spatial jobs?

We measured eight weighted inputs at two and four workers on cores
[10–13](evidence/jobs_traceA.jsonl) and [16–19](evidence/jobs_traceB.jsonl).
Two-worker diagnostics used the first two cores of each set. We reversed
input order for the second run. Each input and worker count had one
warm-up per set and ten recorded calls across both sets.

The [probe](evidence/jobs.patch) records offsets inside each round.
The [driver](../benchmarks/jobs.py) checks the release output digest
including hidden sites and requires the same lead, plans and ordered
deferred IDs across calls. It stores the retry digest and per-region
counts for comparisons between runs. The times below are medians
of sums over rounds. The tail column estimates how long workers that
ran a job had to wait for other jobs. For each worker with a job,
subtract its last stop from the latest stop in the round. Sum these
differences and divide by the pool size. Count workers without a job
separately. A worker that handles two regions contributes once.

| Case | Deferred 2 | Deferred 4 | Tail 2 ms | Tail 4 ms | Replay 2 ms | Replay 4 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1MRG | 234 | 456 | 0.125 | 0.398 | 1.262 | 2.579 |
| 5CNA | 957 | 1,685 | 0.587 | 2.453 | 5.398 | 9.589 |
| VM | 773 | 1,477 | 0.894 | 2.655 | 4.539 | 10.599 |
| DHA | 623 | 1,782 | 0.616 | 2.661 | 3.806 | 11.581 |
| 1AON | 1,454 | 3,463 | 1.125 | 4.042 | 8.695 | 19.520 |
| 2HGR | 1,796 | 3,537 | 1.509 | 6.178 | 10.886 | 21.101 |
| IH | 2,705 | 4,849 | 1.731 | 10.234 | 15.530 | 28.792 |
| QN | 2,651 | 4,965 | 5.890 | 3.209 | 13.510 | 30.107 |

Across one pass of the eight inputs, 128,200 sites entered the spatial
rounds. Two workers deferred 11,193 (8.73%) and four deferred 22,214
(17.33%). A worker handled no region in 1 of 560 worker slots with two
workers and 30 of 1,120 with four. The median share spent in serial
replay rose from 16.50% to 39.09%. The tail estimate rose from 2.26%
to 8.53%. Both shares use the same denominator for each call, the sum
of preparation, local jobs, merge and replay. The tail is part of the
local interval. The estimate includes scheduling effects and cannot
be read as recoverable wall time. Prefix construction, forming plans,
emission and logging are outside those clocks.

A recorded level has three items. The first contains preparation,
local window and merge times in ns. The second has one triple per
region giving the Rayon worker index and start and stop offsets from
launch in ns. The third contains replay time in ns per region. The
separate work record contains the lead, planned counts and deferred
counts for the same level. We reject overlapping jobs on one worker,
inconsistent priorities, out-of-window timings and changed work.

A [separate probe](evidence/jobs_direct.patch) of the scoped variant
reproduced the same assignments of work to regions, lead sequence,
retry digest and output on [cores 10–13](evidence/jobs_directA.jsonl)
and [cores 16–19](evidence/jobs_directB.jsonl). The tail shares were 2.13% and
8.35%, with 12/560 and 80/1,120 worker slots receiving no job.
Host CPU pressure was higher during this later probe. The two probes
ran at different times, so use their clocks only to locate costs.
The release comparisons alternate builds under the same conditions.

## Alternative cuts

The [cut experiment](../benchmarks/job_cuts.py) used a second
[patch](evidence/jobs_angles.patch) on the probe. For each trial
we kept the full median split, region sizes and predicates. To score
a normal, sample up to 1,024 sites and use the squared width of the
central interval divided by the squared normal length. Each side of
the interval covers the sample count divided by the divisor below,
rounded down and bounded as in the original implementation. First
score the usual 13 directions. For refinement, add and subtract a
multiple of each specified axis to the original winning normal and
keep the best score, with the earlier direction winning ties.

| Trial | Divisor | Extra directions | Deferred 2 | Deferred 4 |
| --- | ---: | --- | ---: | ---: |
| base | 20 | None | 11,193 | 22,214 |
| narrow | 40 | None | 11,170 | 22,366 |
| wide | 10 | None | 11,327 | 22,175 |
| broad | 6 | None | 11,202 | 22,980 |
| small | 20 | ±0.25 along 3 coordinate axes | 11,163 | 21,731 |
| refine | 20 | ±0.5 along 3 coordinate axes | 11,307 | 22,344 |
| fine | 40 | ±0.5 along 3 coordinate axes | 11,007 | 21,549 |
| widefine | 10 | ±0.5 along 3 coordinate axes | 11,290 | 22,205 |
| fan | 20 | ±0.5 along all 13 directions | 11,180 | 21,753 |

All [144 weighted calls](evidence/jobs_cuts.jsonl) matched the
corresponding release arrays. The best count came from `fine`. It
reduced retries by 1.66% on two workers and 2.99% on four. Four-worker
QN avoided 252 retries, while 5CNA gained 71. A [release pilot](evidence/jobs_pilot_fine.patch)
measured [88 separate pairs](evidence/jobs_pilot_fine.jsonl). On
four workers across all eight inputs the elapsed saving was 0.06%
and CPU cost rose 1.00%. On two workers across 5CNA, 2HGR and QN
the saving was 1.99% in wall time and 1.82% in CPU time. Keep the
current cut. The small count improvement gave little benefit where
replay costs the most, and a new partition could change insertion
order, intermediate ties and oriented cell numbering.

## Dispatch and merge pilots

Each pilot used eight weighted pairs per case on cores 10–13.
Four workers ran 5CNA, 2HGR, VM, QN and IH. Two workers ran 5CNA and
QN. We repeated two pilots on cores 16–19 in reverse input order.
The pilot totals below include both series when available. Positive
values are median paired savings.

| Pilot | Wall 2 | Wall 4 | Overall wall | Overall CPU | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Scope](evidence/jobs_pilot_scope.patch) | 2.48% | 1.37% | 1.51% | 1.74% | 65/112 |
| [Broadcast](evidence/jobs_pilot_broadcast.patch) | −0.02% | 1.77% | 1.11% | 0.76% | 33/56 |
| [Merge blocks](evidence/jobs_pilot_merge.patch) | 0.25% | 1.02% | 0.61% | −0.71% | 30/56 |
| [Classification and merge blocks](evidence/jobs_pilot_chunks.patch) | 1.92% | 0.58% | 0.92% | 0.45% | 58/112 |

The scope pilot published the other regions directly to Rayon, keeping
the estimated heaviest region on the calling worker. Broadcast assigned
one task per worker, using a separate lock for each mutable mesh.
The merge pilot restored disjoint prefix blocks of 8,192 slots in
parallel when at least two blocks were available. The last pilot also
let workers share classification while copying the prefix.

The broader test used the scoped approach and wrote each result
directly into its original region slot. This removed the job vector
and the two swaps used by the scope pilot. The lead still uses the
previous level's local completion count. The scope must complete before
the caller reads any result. Errors, merge and retry order follow
region ID. No timers or environment variables enter release code.

## Correctness and scope

The [Rust regression test](../src/spatial.rs) covers all 20 combinations
of lead and owning region with two or four jobs. One job owns every
cell in a tetrahedral seed. It must insert its point, every other
point must return to its own region's retry list, and the merged mesh
must contain four finite cells with reciprocal links. The older test
also exercises four jobs on a single worker, including an empty region.

The [trace driver](../benchmarks/flood_trace.py) compared ordered
visits, expansions, boundary faces and emitted cells on QN, IH, 5CNA
and 2HGR. Both weight modes and one, two and four workers gave 24
configurations per pass. The scoped candidate matched the reference
in [forward](evidence/jobs_visits.jsonl) and [reverse](evidence/jobs_reverse.jsonl)
order. The two-region candidate also matched in
[forward](evidence/jobs_check.jsonl) and [reverse](evidence/jobs_back.jsonl)
order. Both reproduced the [earlier trace](evidence/walk_visits.jsonl).
The timings from those instrumented tests are excluded.

Both candidates passed 43 Rust tests in debug and release, the 173
existing Python tests, the [independent geometric controls](../benchmarks/oracles.py)
and both key policies on 77 prepared TopoMT cases with nine exact
ties ([scoped](evidence/jobs_keys.jsonl), [two regions](evidence/jobs_ties.jsonl)).
A legacy PDB bond inference warning left the coordinate digest unchanged.
Bonds are outside the input contract. The geometric checks reproduced
[720 generated triangulations and eight saved controls](evidence/controls.jsonl)
and [six larger cases](evidence/spatial_large.jsonl) up to 40,000 points.
The nine [additional diagnostic tests](../benchmarks/test_jobs.py) cover
reused workers, time intervals, priority ties and inconsistent logs. The selected build passed all 182 Python tests together.

| Source | Spatial SHA-256 prefix | Loaded extension SHA-256 prefix |
| --- | --- | --- |
| Reference `9171f3b` | `b25c4ae8` | `2132d3d9` |
| Scoped | `cb37e4f1` | `3233293a` |
| Two regions | `f95b128a` | `af80dd50` |

The [manifest](evidence/jobs.sha256) records the sources, scripts and
evidence. Each timing series stores the full loaded extension hashes.
This comparison covers spatial CPU construction in T-Rux. It provides
no estimate of end-to-end OpenCASTp or TopoMT latency. Installed
packages, single-core optimization, `cpu_dual`, GPU and hybrid runs
are outside this study.

## Reproduction

Use Bash from the repository root. These source measurements used
Python 3.14.10 and Rust 1.100.0 on Linux x86_64. Verify the archived
measurements using the Python standard library.

```bash
e=devguide/evidence
sha256sum --quiet -c "$e/jobs.sha256"
python benchmarks/jobs.py --report "$e"/jobs_trace{A,B}.jsonl
python benchmarks/jobs.py --report "$e"/jobs_direct{A,B}.jsonl
python benchmarks/cofactors.py "$e"/jobs_{first,second}.jsonl
python benchmarks/cofactors.py "$e"/jobs_{twoA,twoB}.jsonl
PYTHONPATH=benchmarks python - <<'PY'
import json
from cofactors import samples, summary
pairs, blocks = [], []
for name in ("twoA", "twoB"):
    for row in map(json.loads, open(f"devguide/evidence/jobs_{name}.jsonl")):
        if row["threads"] == 2 and row["profile"] == "regular":
            v = list(samples(row))
            pairs.extend(v)
            blocks.extend(tuple(map(sum, zip(a, b, strict=True)))
                          for a, b in zip(v[::2], v[1::2], strict=True))
for group in (pairs[::2], pairs[1::2], blocks):
    print(summary(group))
PY
for k in scope broadcast merge chunks fine; do
    python benchmarks/cofactors.py "$e"/jobs_pilot_"$k"*.jsonl
done
python - <<'PY'
import json
rows = list(map(json.loads, open("devguide/evidence/jobs_cuts.jsonl")))
for n in (2, 4):
    for mode in rows[0]["counts"]:
        print(n, mode, sum(sum(r["counts"][mode]) for r in rows if r["threads"] == n))
PY
```

For fresh measurements, use the [boundary setup](boundary_results.md#reproduction)
from `set -eu` through the definition of `cna`, setting
`prior=9171f3b38b05c6587763d923bf21509232b1920a` before extraction.
Hash `src/spatial.rs` along with `src/mesh.rs` in the build function.
Use the `an`, `mrg`, `vm`, `dha` and `bench` definitions from the
[walk study](walk_results.md#reproduction). Keep each variant's source,
Cargo target and import path separate. The following patches are
relative to the original except for the two indicated dependencies.
They instrument disposable release builds with diagnostic output on
standard error. The driver captures that process descriptor, so use a
dedicated benchmark process.

```bash
e=devguide/evidence
variant() {
    cp -R "$work/$2" "$work/$1"
    patch -p1 -d "$work/$1" < "$e/$3.patch"
    build_variant "$1"
}
variant probe original jobs
variant angles probe jobs_angles
variant scoped original jobs_scoped
variant direct scoped jobs_direct
cp -R "$work/stage" "$work/two"
build_variant two
trace() {
    local build=$1 name=$2 cores=$3
    shift 3
    PYTHONPATH="$work/$build-lib" nice -n 10 taskset -c "$cores" \
        python benchmarks/jobs.py --baseline "$work/original-lib/trux" \
        --rounds 5 "$@" > "$work/$name.jsonl"
}
for build in probe direct; do
    trace "$build" "$build-A" 10-13 "$cna" "$hgr" "$vm" "$an" "$mrg" "$dha" "$qn" "$ih"
    trace "$build" "$build-B" 16-19 "$ih" "$qn" "$dha" "$mrg" "$an" "$vm" "$hgr" "$cna"
    python benchmarks/jobs.py --report "$work/$build-A.jsonl" "$work/$build-B.jsonl"
done
PYTHONPATH="$work/angles-lib" nice -n 10 taskset -c 10-13 \
    python benchmarks/job_cuts.py "$work/probe-A.jsonl" \
    "$cna" "$hgr" "$vm" "$an" "$mrg" "$dha" "$qn" "$ih" > "$work/cuts.jsonl"
```

The uninstrumented pilot schedules were as follows.

```bash
for k in scope broadcast merge chunks fine; do
    variant "$k" original "jobs_pilot_$k"
    a=("$cna" "$hgr" "$vm" "$qn" "$ih")
    b=("$cna" "$qn")
    if test "$k" = fine; then
        a=("$cna" "$hgr" "$vm" "$mrg" "$dha" "$an" "$qn" "$ih")
        b=("$cna" "$hgr" "$qn")
    fi
    for p in "${a[@]}"; do
        bench "$k" 10-13 original "$k" "$p" 8 --profiles regular --threads 4
    done
    for p in "${b[@]}"; do
        bench "$k" 10-13 original "$k" "$p" 8 --profiles regular --threads 2
    done
done
for k in chunks scope; do
    for p in "$ih" "$qn" "$vm" "$hgr" "$cna"; do
        bench "$k-b" 16-19 original "$k" "$p" 8 --profiles regular --threads 4
    done
    for p in "$qn" "$cna"; do
        bench "$k-b" 16-19 original "$k" "$p" 8 --profiles regular --threads 2
    done
done
```

Use the following schedules for complete calls.

```bash
for p in "$cna" "$hgr" "$vm" "$an" "$mrg" "$dha" "$qn" "$ih"; do
    bench first 10-13 original scoped "$p" 16 --profiles regular --threads 2 4
done
bench first 10-13 original scoped "$cna" 8 --profiles topology --threads 2 4
bench first 10-13 original scoped "$qn" 8 --profiles connectivity --threads 2 4
for p in "$ih" "$qn" "$dha" "$mrg" "$an" "$vm" "$hgr" "$cna"; do
    bench second 16-19 original scoped "$p" 16 --profiles regular --threads 4 2
done
bench second 16-19 original scoped "$qn" 8 --profiles connectivity --threads 4 2
bench second 16-19 original scoped "$cna" 8 --profiles topology --threads 4 2
python benchmarks/cofactors.py "$work"/{first,second}.jsonl | tee "$work/overall"
for p in "$cna" "$hgr" "$vm" "$an" "$mrg" "$dha" "$qn" "$ih"; do
    bench twoA 10-13 original two "$p" 16 --profiles regular --threads 2
done
bench twoA 10-13 original two "$cna" 8 --profiles topology --threads 2
bench twoA 10-13 original two "$qn" 8 --profiles connectivity --threads 2
bench twoA 10-13 original two "$qn" 8 --profiles regular --threads 4
bench twoA 10-13 original two "$cna" 8 --profiles regular --threads 4
for p in "$ih" "$qn" "$dha" "$mrg" "$an" "$vm" "$hgr" "$cna"; do
    bench twoB 16-19 original two "$p" 16 --profiles regular --threads 2
done
bench twoB 16-19 original two "$qn" 8 --profiles connectivity --threads 2
bench twoB 16-19 original two "$cna" 8 --profiles topology --threads 2
bench twoB 16-19 original two "$cna" 8 --profiles regular --threads 4
bench twoB 16-19 original two "$qn" 8 --profiles regular --threads 4
python benchmarks/cofactors.py "$work"/{twoA,twoB}.jsonl | tee "$work/comparison"
```

For the independent controls and both orders of the cavity traces,
follow [the walk study](walk_results.md#reproduction) with each of
`scoped` and `two` against `original`. Include `benchmarks/test_jobs.py`
in the Pytest Receptor selection to check per-worker accounting.
Use the original driver and include the result release time in every
paired wall measurement.

The local resource policy and monitoring script had SHA-256 prefixes
`185ab7b0` and `7fd64e49`. We used the bounded local development
route, two compiler jobs, one BLAS thread and up to four physical cores
with low priority. The monitor sampled process tree RSS, threads and
host pressure every 0.3 seconds and applied per-command time limits.
The host was shared, with no exclusive CPU reservation. Follow the
site's current rules before running new jobs. Retire temporary builds
and caches after verifying the retained evidence.
