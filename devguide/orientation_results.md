# Extracting certified signs during CPU triangulation

16 December 2026 · Ixtlilton · Xeon E5-2630 v4 · Linux x86_64

**Keep the sign bit shortcut for both orientation and power.**
The median saving in 376 paired T-Rux calls was 2.26% in wall time
and 1.62% in process CPU time. The candidate won 241 pairs. All
requested output digests matched. This is a CPU source comparison
on one shared host. It covers neither end-to-end consumer performance
nor GPU or hybrid execution. No API, precision or scheduling default
changes.

## Complete CPU calls

The [first series](evidence/orientation_first.jsonl) on cores 10–13
saved 2.51% across 208 pairs. The [second](evidence/orientation_second.jsonl)
on cores 16–19 saved 1.68% across 168 pairs. The middle half of the
combined savings ranged from −2.64% to 8.14% using inclusive quartiles.
Order mattered. The median was 4.12% with the parent first and 0.72%
with the candidate first. The largest sampled process-family RSS was
330,720 KiB including Python and validation.

The [driver](../benchmarks/regions.py) warms each build, rotates the
starting core every two pairs and alternates which build runs first.
Both builds in a pair use the same CPUs. Each pair contributes equally.
Wall times in milliseconds are separate medians. Percentage savings
are medians of `100 × (1 − current / prior)` within pairs and can differ
from a ratio of medians. The timings cover validation, worker setup,
construction, exact recovery, merging, output and teardown. Wall time
includes releasing the result. CPU time counts all threads through
return. Both exclude packet preparation, hashing and verification.
Weighted inputs use Å and `(r + 1.4)²` in Å². Ordinary inputs use nm.

| 8GLV QN request | Route | Workers | Parent ms | Candidate ms | Wall saving | CPU saving | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regular | cpu | 1 | 188.39 | 173.45 | 2.99% | 2.94% | 14/24 |
| Regular | cpu_dual | 2 | 195.57 | 193.18 | 2.12% | −1.05% | 20/32 |
| Regular | cpu | 2 | 197.51 | 193.77 | 2.36% | 2.07% | 22/32 |
| Regular | cpu | 4 | 199.30 | 195.79 | 1.71% | 1.27% | 21/32 |
| Regular | cpu_spatial | 2 | 141.72 | 132.83 | 6.22% | 3.07% | 18/24 |
| Regular | cpu_spatial | 4 | 124.98 | 119.24 | 3.31% | 3.76% | 16/24 |
| Connectivity | cpu | 1 | 177.26 | 172.56 | 0.99% | 1.03% | 12/16 |
| Connectivity | cpu_spatial | 4 | 130.00 | 137.38 | −3.70% | −4.29% | 6/16 |
| Topology | cpu | 1 | 224.46 | 212.23 | 6.20% | 6.26% | 12/16 |
| Topology | cpu_spatial | 4 | 170.44 | 175.25 | −0.08% | −2.18% | 7/16 |

Across QN, IH, 5CNA and 2HGR the one-core weighted path saved 2.58%
and won 52/72 pairs. Four spatial workers saved 1.78% and won 39/72,
with 0.44% more CPU time. Two spatial workers saved 4.73% in 32
weighted comparisons on QN and 5CNA. On weighted QN, four spatial
workers gave the lowest median latency. The specialized two-thread
pipeline still took longer than one core.

A separate [adverse input](evidence/orientation_outlier.jsonl)
contained 3,071 normal samples near the origin and one distant site
at x = 2²¹ Å. The large span loosens the mesh bounds. The one-core
candidate saved 3.29% for weighted requests and 3.25% for ordinary
connectivity, winning 23 of 24 pairs in each profile. The output
comparison here uses the parent as a reference.

## Follow-up on spatial performance

We repeated the six spatial configurations with negative median wall
savings on [cores 16–19](evidence/orientation_replayB.jsonl) and
[cores 10–13](evidence/orientation_replayA.jsonl) in reverse schedule
order. This selection favors difficult cases. The 128 extra pairs
are separate from the main series. The candidate lost 0.76% in elapsed
time and used 1.67% more CPU time, winning 62 of 128 pairs.

| Input | Profile | Workers | Main saving | Repeat saving | Combined saving | Combined wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA | Regular | 4 | −4.41% | −5.50% | −4.55% | 18/48 |
| 5CNA | Topology | 2 | −2.90% | 0.68% | 0.33% | 13/24 |
| 5CNA | Topology | 4 | −0.30% | 6.99% | 0.13% | 17/32 |
| 2HGR | Regular | 4 | −3.16% | −1.05% | −2.41% | 20/48 |
| QN | Connectivity | 4 | −3.70% | 4.36% | −1.33% | 16/32 |
| QN | Topology | 4 | −0.08% | 0.20% | −0.08% | 15/32 |

The weighted four-worker losses persisted on 5CNA and 2HGR. CPU
time also increased by 6.56% and 3.58% across the 48 pairs per input.
Keep the shortcut for its consistent serial benefit and lower median
latency across both main series. Retain the parent as a performance
reference for spatial construction. Two smaller inputs cannot establish
a safe site-count threshold. Check additional sizes and separate local
construction, replay and merge times before changing the scheduler.

## Decision and numerical contract

Keep the existing order of immediate orientation checks and the
specialized two-thread queue. Change how the [CPU predicates](../src/predicates.rs)
return a certified sign. The same code serves ordinary and weighted
construction. The orientation predicate is used during location, hull
handling and cone assembly. The change also applies to orientation
in symbolic decisions and to the power predicate during traversal.

Every fast return requires `abs(det) > bound`. The admitted inputs and
[error bounds](design.md#mesh-wide-bounds) give finite determinants
and nonnegative bounds. Both zeros fail that comparison. Once it
passes, a sign bit distinguishes the only two possible answers.
The old total ordering also distinguished signed zeros and supported
NaNs. Neither distinction is needed here. Coordinate ordering still
uses its original comparisons. The arithmetic, bounds, strict
inequalities, local fallback and exact integer determinants are unchanged.

For the ordinary indexed orientation function in these x86_64
extensions, `objdump` showed eight instructions to produce the
certified result in the parent and four in the candidate
(`movmskpd`, `and`, `neg`, `or`). This counts only sign extraction
after the branch, excluding function return. Compiler and target
matter. Complete calls also measure the change to power tests.

## Screening

Each pilot ran eight weighted pairs per input (QN and 5CNA) and
schedule (serial and four spatial workers) on cores 10–13. Savings
are median paired reductions in elapsed time relative to the same
parent. The 256 screening pairs are separate from the main runs.

| Implementation | Serial | Spatial 4 | Overall | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Positive check for cones](evidence/orientation_pilot_positive.patch) | 1.78% | −0.52% | [0.76%](evidence/orientation_pilot_positive.jsonl) | 20/32 |
| [Positive then negative limits](evidence/orientation_pilot_sign.patch) | 1.58% | 1.92% | [1.58%](evidence/orientation_pilot_sign.jsonl) | 21/32 |
| [Four faces per group](evidence/orientation_pilot_block.patch) | −0.31% | −5.62% | [−0.51%](evidence/orientation_pilot_block.jsonl) | 13/32 |
| [One pass over the boundary](evidence/orientation_pilot_all.patch) | 1.88% | −3.39% | [−1.21%](evidence/orientation_pilot_all.jsonl) | 15/32 |
| [Check while registering edges](evidence/orientation_pilot_fold.patch) | 2.41% | 2.04% | [2.41%](evidence/orientation_pilot_fold.jsonl) | 20/32 |
| [Sign bit for indexed orientation](evidence/orientation_pilot_bit.patch) | 5.56% | 0.84% | [2.49%](evidence/orientation_pilot_bit.jsonl) | 23/32 |
| [Registration and separate limits](evidence/orientation_pilot_combined.patch) | 2.85% | 6.59% | [3.49%](evidence/orientation_pilot_combined.jsonl) | 23/32 |
| [Sign bit for orientation and power](evidence/orientation_pilot_both.patch) | 4.04% | 2.25% | [3.30%](evidence/orientation_pilot_both.jsonl) | 23/32 |

The grouped and separate boundary passes recorded the first failure
and reported it in assembly order. The registration pilots fell back
to inline checks on an invalid face or hash fallback. These variants
kept the two-thread queue. They required extra control flow to preserve
the first failure.

A [direct comparison](evidence/orientation_duel.jsonl) on cores 16–19
paired the last two pilots across all four inputs. Reading the sign
bit for both predicates won 35/64 pairs against combined registration.
It saved 1.64% on one core and lost 1.11% with four spatial workers.
The 0.82% overall difference is small. We chose the simpler change,
which adds no staging memory and leaves the constructor untouched.
The final extension matched this pilot byte for byte.

## Orientation replay

The [trace driver](../benchmarks/flood_trace.py) instruments disposable
test builds. It compares first visits, expansion decisions and emitted
cells. It also checks each ordered boundary face and reciprocal link
against an independent pass over removed cells. All 24 configurations
matched the [previous trace](evidence/cone_visits.jsonl) in both
executable orders. They cover all four inputs, both weight modes and
serial or spatial construction with two or four workers.

For each completed boundary, the probe makes one extra pass in pop
order and times the checks on finite tetrahedra. Each run covered
15,431,952 finite checks on 15,481,572 exposed faces. The probe then
times the original cone construction with its own checks still enabled.

| Executable order | Parent checks ms | Candidate checks ms | Parent cone ms | Candidate cone ms |
| --- | ---: | ---: | ---: | ---: |
| [Parent first](evidence/orientation_visits.jsonl) | 250.998 | 244.133 | 867.765 | 879.999 |
| [Candidate first](evidence/orientation_reverse.jsonl) | 274.084 | 259.958 | 929.655 | 883.130 |

The extra pass took 2.73% and 5.15% less time. The complete cone was
1.41% slower and 5.00% faster in the two orders. Both clocks include
timer overhead and overlapping workers. The extra pass reads the
boundary and warms caches. Its time cannot be subtracted from the
constructor time to predict the benefit of batching.

## Correctness

A [new cancellation test](../src/predicates.rs) uses
`e = f64::EPSILON`. The exact product `(1 + e)(1 − e)` is
`1 − e²` but rounds to one. The resulting determinant rounds to
zero for both orientations. The filters recover the two signs
and still give equality on a flat input. The test repeats with a
distant point and with both weight modes. A [constructor test](../src/mesh.rs)
orders competing failures in a cavity and checks the first witness.
An earlier open link or cell limit must take precedence over a later
inverted face.

All 41 Rust tests passed in debug and release. The source extension
passed 173 Python tests. The [independent checks](../benchmarks/oracles.py)
reproduced [720 generated and eight recorded cases](evidence/controls.jsonl)
and [six larger controls](evidence/spatial_large.jsonl) through
40,000 sites. Separate hash and dense builds reproduced the canonical
ordinary supports on QN and 5CNA. The [tie comparison](evidence/orientation_keys.jsonl)
matched both key policies on 77 prepared inputs, including nine exact
ties. Coordinate hashes matched despite a legacy PDB bond inference
warning during preparation. Bonds were not inputs to these checks.

## Reproduction

Use Bash and the [evaluation environment](evaluation.md) from the
repository root. The recorded runs used Python 3.14.10 and Rust
1.100.0. Parent and candidate hashes begin with `00645447` and
`4f3702ab` for the predicate source and `e01962d4` and `409b40c9`
for the loaded extensions. The [manifest](evidence/orientation.sha256)
and measurements retain the complete digests.

```bash
sha256sum --quiet -c devguide/evidence/orientation.sha256
python benchmarks/cofactors.py devguide/evidence/orientation_{first,second}.jsonl
python benchmarks/cofactors.py devguide/evidence/orientation_{replayB,replayA}.jsonl
python benchmarks/cofactors.py devguide/evidence/orientation_duel.jsonl
for variant in positive sign block all fold bit combined both; do
    python benchmarks/cofactors.py "devguide/evidence/orientation_pilot_$variant.jsonl"
done
```

The following command checks the paired dispersion and timing order.

```bash
PYTHONPATH=benchmarks python - <<'PY'
import json
from pathlib import Path
from statistics import quantiles
from cofactors import samples, summary

pairs = []
for name in ("first", "second"):
    data = Path(f"devguide/evidence/orientation_{name}.jsonl").read_text()
    for row in map(json.loads, data.splitlines()):
        pairs.extend(samples(row))
print(quantiles([100 * (1 - b / a) for a, b, _, _ in pairs], method="inclusive"))
for start in (0, 1):
    print(summary(pairs[start::2]))
PY
```

For new measurements take the setup from the
[boundary study](boundary_results.md#reproduction) beginning with
`set -eu` and ending after the definition of `bench`. Run from
this revision with `prior=8eb9efba3954142978ba8f9f4de6d6e35fd6d45f`
and hash both `src/mesh.rs` and `src/predicates.rs` for each build.
Keep the source and Cargo targets of each build separate. Use available
cores with the local resource monitor. Builds used two jobs and timings used at most four physical cores.
The process monitor sampled tree RSS, thread count and host pressure
every 0.3 seconds. These runs used the local resource guide and monitor
with SHA-256 prefixes `185ab7b0` and `7fd64e49`. The limits on a shared
machine provide stop conditions. They do not reserve cores.

The following script reproduces both schedules.

```bash
first() { bench first 10-13 "$@"; }
first "$qn" 16 --profiles regular --threads 1 2 4
first "$ih" 8 --profiles regular --threads 1 4
first "$cna" 8 --profiles regular topology --threads 1 2 4
first "$hgr" 8 --profiles regular --threads 1 4
first "$qn" 8 --profiles connectivity topology --threads 1 4
first "$qn" 16 --profiles regular --threads 2 --execution cpu_dual
first "$qn" 16 --profiles regular --threads 2 4 --execution cpu
second() { bench second 16-19 "$@"; }
second "$qn" 8 --profiles regular --threads 4 2 1
second "$hgr" 8 --profiles regular --threads 4 1
second "$cna" 8 --profiles topology regular --threads 4 1
second "$ih" 8 --profiles regular --threads 4 1
second "$qn" 8 --profiles topology connectivity --threads 4 1
second "$qn" 16 --profiles regular --threads 4 2 --execution cpu
second "$qn" 16 --profiles regular --threads 2 --execution cpu_dual
python benchmarks/cofactors.py "$work"/{first,second}.jsonl
```

Use the same binary comparison on the six spatial cases below to
replay the follow-up in separate files.

```bash
bench replayB 16-19 "$hgr" 16 --profiles regular --threads 4
bench replayB 16-19 "$cna" 16 --profiles regular --threads 4
bench replayB 16-19 "$cna" 8 --profiles topology --threads 4 2
bench replayB 16-19 "$qn" 8 --profiles connectivity topology --threads 4
bench replayA 10-13 "$qn" 8 --profiles topology connectivity --threads 4
bench replayA 10-13 "$cna" 8 --profiles topology --threads 2 4
bench replayA 10-13 "$cna" 16 --profiles regular --threads 4
bench replayA 10-13 "$hgr" 16 --profiles regular --threads 4
python benchmarks/cofactors.py "$work"/{replayB,replayA}.jsonl
```

For combined savings group the pairs of all four series by input, profile,
execution and worker count before taking the median. The paired report
rejects duplicate schedules on the same core set, so run the main and
follow-up summaries separately as shown above.

For each pilot name above use the linked pilot loop with
`orientation_pilot_$variant.patch` in place of `boundary_$variant.patch`.
Compare the finalists using their isolated builds.

```bash
for packet in "$qn" "$cna" "$ih" "$hgr"; do
    PYTHONPATH="$work/both-lib" nice -n 10 taskset -c 16-19 \
        python benchmarks/regions.py "$packet" --baseline "$work/combined-lib/trux" \
        --identical --profiles regular --threads 1 4 --rounds 8 >> "$work/duel.jsonl"
done
```

Use the same `bench` function for the synthetic input. The last block
also works with the [recorded outlier](evidence/orientation_outlier.jsonl)
in place of the generated timing file.

```bash
python - "$work/outlier.npz" <<'PY'
import numpy as np
import sys
rng=np.random.default_rng(173)
xyz=rng.normal(size=(3072,3))
xyz[-1]=[2.0**21,0.,0.]
np.savez(sys.argv[1],points=xyz,radii=rng.uniform(1,2,len(xyz)))
PY
bench outlier 10-13 "$work/outlier.npz" 24 --profiles regular connectivity --threads 1
PYTHONPATH=benchmarks python - "$work/outlier.jsonl" <<'PY'
import json,sys
from cofactors import samples, summary
for row in map(json.loads,open(sys.argv[1])):
    print(row['profile'],summary(list(samples(row))))
PY
```

For the diagnostic and controls follow the [cone instructions](cone_results.md#reproduction)
using the current driver and the parent above. Sum the recorded samples
over the three phases for each order. The driver always calls its
first executable `prior`.

```bash
python - <<'PY'
import json
from pathlib import Path
for name in ("visits", "reverse"):
    path = Path(f"devguide/evidence/orientation_{name}.jsonl")
    rows = map(json.loads, path.read_text().splitlines())
    phases = [p for d in rows for p in d["phases"].values()]
    order = ("prior", "current") if name == "visits" else ("current", "prior")
    print(name, sum(p["finite_faces"] for p in phases))
    for clock in ("check_ns", "cone_ns"):
        print(clock, [sum(p[f"{k}_{clock}"] for p in phases) / 1e6 for k in order])
PY
```

Retire the temporary builds, generated packets and caches after verification.
