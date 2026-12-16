# Choosing the edge table once per cavity

16 December 2026 · Ixtlilton · Xeon E5-2630 v4 · Linux x86_64

**Keep the fixed table and select the assembly loop once per cavity.**
Across 304 paired T-Rux calls, the median saving was 2.38% in wall
time and 2.54% in process CPU time. The new code won 215 pairs.
The middle half of wall savings ranged from −1.27% to 8.08%
using inclusive quartiles. All requested outputs matched byte for byte.
These results apply to CPU source builds on this shared host. They do
not measure a complete consumer analysis or a GPU implementation.

## Assembly

The [constructor](../src/mesh.rs) assigns a local rank to each vertex
on the boundary of the cavity. On the first pass it records the slots
of the future tetrahedra by directed edge. On the second pass it reads
each triangle's three ranks again and looks up the reversed edges to
find neighbors. A single generic loop now has two compiled forms. The
first uses the dense table and the other uses the existing hash map.
The constructor chooses once after preparing the table. Checks,
free-list pops, appends and reciprocal updates keep their original order.

The dense table holds 64 × 64 entries of four bytes each in a fixed
16 KiB allocation on the heap. Generations are multiples of 65,536.
For a full vertex count of at most 64, the low six bits give each
vertex a unique index. A compile-time check requires a power-of-two
width within the rank field. The constructor checks the full count
before writing any edge of a triangle. On overflow, it clears the
partial table and uses the hash map for the whole cavity. Vertex 65
can never overwrite vertex 1 through the mask.

A new test builds closed bipyramids with 64 and 65 boundary vertices.
Half the new tetrahedra reuse free slots. The test checks the selected
path, exact slot order, shared face vertices, reciprocal links including
the outside cells, and empty tables after assembly.

## Rank reuse experiments

Each pilot used eight weighted pairs per input and schedule on QN and
5CNA. The columns show median paired wall savings. Positive values
mean lower latency. The six pilots used separate binaries and their
192 pairs are excluded from the main comparison.

| Pilot | One core | Four spatial workers | All pairs | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Three reverse indices](evidence/cone_pilot_keys.patch) | 0.15% | 2.69% | [1.55%](evidence/cone_pilot_keys.jsonl) | 19/32 |
| [Ranks for 128 faces](evidence/cone_pilot_ranks.patch) | −0.30% | 2.45% | [−0.15%](evidence/cone_pilot_ranks.jsonl) | 15/32 |
| [Packed indices](evidence/cone_pilot_packed.patch) | 0.79% | 0.84% | [0.79%](evidence/cone_pilot_packed.jsonl) | 21/32 |
| [Fixed table and mask](evidence/cone_pilot_masked.patch) | 1.28% | −1.58% | [0.69%](evidence/cone_pilot_masked.jsonl) | 18/32 |
| [Specialized loops](evidence/cone_pilot_dispatch.patch) | 1.45% | −3.33% | [0.66%](evidence/cone_pilot_dispatch.jsonl) | 18/32 |
| [Fixed table and specialized loops](evidence/cone_pilot_split.patch) | 1.73% | 9.40% | [3.78%](evidence/cone_pilot_split.jsonl) | 23/32 |

Saving three indices or packing them into a word costs six or four
extra bytes per face, respectively, plus spare vector capacity.
The bounded rank cache uses 384 bytes and re-reads ranks for later
faces. The measured gains did not justify the extra storage. The
combined pilot was the most promising and adds no per-face buffer.
Its four-worker result varied substantially in the main measurements.

## Complete calls

The [first series](evidence/cone_first.jsonl) saved 2.07% in 184
pairs on cores 10–13. The [second](evidence/cone_second.jsonl)
saved 3.18% in 120 pairs on cores 16–19. The [driver](../benchmarks/regions.py)
warms both builds, alternates their order, and rotates the starting
core every two pairs. Each pair uses the same CPUs and has equal
weight. Savings are medians of `100 × (1 − current / prior)` within
pairs. Times in milliseconds are separate medians of elapsed time.

The clock covers validation, worker setup, construction, recovery,
merging, output and teardown. Elapsed time also includes releasing
the result. CPU time counts all threads through return. Input preparation,
hashing and external checks are outside both timers. The largest sampled
process-family RSS in these series was 331,844 KiB including Python
and validation. Regular inputs use Å and weights of `(r + 1.4)²`
in Å². Ordinary inputs use nm.

| 8GLV QN request | Route | Workers | Prior ms | Current ms | Wall saving | CPU saving | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regular | cpu | 1 | 154.94 | 147.30 | 4.50% | 4.35% | 22/24 |
| Regular | cpu_dual | 2 | 193.16 | 190.63 | 0.00% | −0.14% | 4/8 |
| Regular | cpu | 2 | 149.96 | 174.74 | −11.75% | −11.96% | 1/8 |
| Regular | cpu | 4 | 150.07 | 153.92 | −2.94% | −2.87% | 3/8 |
| Regular | cpu_spatial | 2 | 118.57 | 115.15 | 2.38% | 1.24% | 15/24 |
| Regular | cpu_spatial | 4 | 114.47 | 108.56 | 4.85% | 4.00% | 21/24 |
| Connectivity | cpu | 1 | 151.41 | 139.65 | 7.99% | 7.99% | 14/16 |
| Connectivity | cpu_spatial | 4 | 119.11 | 120.87 | −0.23% | −2.96% | 8/16 |
| Topology | cpu | 1 | 202.79 | 198.03 | 1.98% | 2.05% | 13/16 |
| Topology | cpu_spatial | 4 | 142.76 | 140.91 | 1.75% | 2.51% | 9/16 |

Across QN, IH, 5CNA and 2HGR, one-core regular calls saved 4.11%
and won 64/72 pairs. Four spatial workers saved 2.83% and won 52/72.
The two-worker spatial regular series covers QN and 5CNA and saved
2.25% in 32 pairs. Four spatial workers gave the lowest measured
median latency for regular QN.

## Follow-up on slower configurations

The first eight general two-thread pairs raised a regression concern.
We repeated all four QN configurations with nonpositive median savings
on [cores 16–19](evidence/cone_focusB.jsonl) and
[cores 10–13](evidence/cone_focusA.jsonl) in opposite schedule orders.
These 128 additional pairs saved 2.87% in wall time and 2.27% in CPU
time with 84 wins. The selection was based on the main results, so the
follow-up is reported separately.

| QN request | Workers | Wall saving 16–19 | Wall saving 10–13 | Both sets | CPU saving | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regular cpu | 2 | −1.09% | 2.45% | 1.87% | 2.09% | 19/32 |
| Regular cpu | 4 | 0.98% | 4.90% | 2.55% | 1.92% | 19/32 |
| Regular cpu_dual | 2 | 0.27% | 4.03% | 0.79% | 0.79% | 20/32 |
| Connectivity cpu_spatial | 4 | 6.16% | 5.26% | 5.50% | 4.96% | 26/32 |

Including the original eight general two-thread pairs gives a wall
saving of −0.10% and 20 wins in 40 pairs. The large initial slowdown
did not repeat. There is no clear benefit on that route. Keep the
current scheduling defaults.

## Instrumented assembly

The [trace driver](../benchmarks/flood_trace.py) instruments disposable
test builds. It checks each ordered face and reciprocal link against
the removed cells before timing the call to `cone`. The measured interval
includes rank assignment, orientation tests, cell allocation and linking
for completed insertions. It excludes seed initialization and interrupted
attempts. First visits, expansions, emitted cell bytes and canonical
supports matched. All 24 configurations reproduced the counts and
digests of the [boundary study](evidence/boundary_visits.jsonl).

| Execution order | Faces | Parent ms | Candidate ms | Saving |
| --- | ---: | ---: | ---: | ---: |
| [Parent first](evidence/cone_visits.jsonl) | 15,481,572 | 868.683 | 827.230 | 4.77% |
| [Candidate first](evidence/cone_reverse.jsonl) | 15,481,572 | 1,014.329 | 971.055 | 4.27% |

These sums include clock overhead and overlapping worker intervals.
The face check can warm the cache. Use the separate uninstrumented
measurements for latency. The driver labels the first executable
`prior` even in the reversed run. The table accounts for that swap.

## Correctness

The [oracle checks](../benchmarks/oracles.py) reproduced the
[720 generated and eight saved cases](evidence/controls.jsonl) and
[six larger comparisons](evidence/spatial_large.jsonl) through 40,000
sites. Independent [hash and table builds](../benchmarks/strategies.py)
agreed with the default insertion schedule on ordinary 5CNA and QN
supports. The [tie replay](evidence/cone_keys.jsonl) matched all
buffers and events under each of the two key policies on 77 cases,
including nine exact ties. The prepared coordinate digest matched
despite the legacy PDB bond inference warning. Bonds play no role in
this replay. The source checks passed 39 Rust and 173 Python tests.

## Reproduction

Use the [evaluation environment](evaluation.md) and Bash. The study
used Python 3.14.10 and Rust 1.100.0. The mesh source and loaded native
digests start with `d832ffd2` and `629466ff` for the parent, and
`64d87fbf` and `e01962d4` for this change. The [manifest](evidence/cone.sha256)
and each paired series record the full source and native hashes,
respectively. Summarize the stored results from the repository root.

```bash
sha256sum --quiet -c devguide/evidence/cone.sha256
python benchmarks/cofactors.py devguide/evidence/cone_{first,second}.jsonl
python benchmarks/cofactors.py devguide/evidence/cone_{focusB,focusA}.jsonl
for variant in keys ranks packed masked dispatch split; do
    python benchmarks/cofactors.py "devguide/evidence/cone_pilot_$variant.jsonl"
done
```

For a new run, use the [boundary study's build and timing block](boundary_results.md#reproduction)
starting at `set -eu` from this revision. Change the parent assignment to
`prior=c0ef40be7084d5bd5f528543184a986706461996`. Keep separate source
and target directories for each build. Run the following checks in
the same shell with the same resource limits, one comparison at a time.

```bash
bench focusB 16-19 "$qn" 16 --profiles regular --threads 2 4 --execution cpu
bench focusB 16-19 "$qn" 16 --profiles regular --threads 2 --execution cpu_dual
bench focusB 16-19 "$qn" 16 --profiles connectivity --threads 4
bench focusA 10-13 "$qn" 16 --profiles connectivity --threads 4
bench focusA 10-13 "$qn" 16 --profiles regular --threads 2 --execution cpu_dual
bench focusA 10-13 "$qn" 16 --profiles regular --threads 4 2 --execution cpu
python benchmarks/cofactors.py "$work"/{focusB,focusA}.jsonl
```

Use the same linked instructions for the pilots, replacing
`boundary_$variant.patch` with `cone_pilot_$variant.patch` and choosing
from the six names above. Run the linked boundary diagnostic with
this revision's driver. Repeat its final comparison with the executable
arguments exchanged, writing to `"$work/reverse.jsonl"`. Compare
counts, visit digests and cell digests across runs. Sum the cone
counters in each order with the following command.

```bash
python - <<'PY'
import json
from pathlib import Path
for name in ("visits", "reverse"):
    rows = Path(f"devguide/evidence/cone_{name}.jsonl").read_text().splitlines()
    phases = [p for d in map(json.loads, rows) for p in d["phases"].values()]
    order = ("prior", "current") if name == "visits" else ("current", "prior")
    print(name, sum(p["faces"] for p in phases),
          [sum(p[k + "_cone_ns"] for p in phases) / 1e6 for k in order])
PY
```

Reuse the linked geometric and tie commands. For the isolated edge
strategies run `python benchmarks/strategies.py "$work/variants" --build --angstrom-npz "$cna" "$qn"`.
Retire the disposable trees and caches after checking the results.
