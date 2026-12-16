# Two cross products for the power determinant

16 December 2026 · Ixtlilton · Xeon E5-2630 v4 · GeForce RTX 2080 Ti

**Keep the simplified formula in the Rust constructor and the experimental
device filter.** Across 424 paired TetraRex calls the median saving was
3.15% in elapsed time and 3.06% in aggregate CPU time. On one core the
weighted QN request won 29 of 32 comparisons. With four spatial workers
the effect varied more. Execution defaults and input precision stay
unchanged. GPU construction and an installed consumer remain open.

The [algebra](design.md#predicate-filters) in the bounds
derivation replaces two separate triple-product evaluations with a
shared cross product. The CPU and GPU filters use the same association.
The determinant still has four signed terms. The original exact integer
expression remains independent of that rearrangement. No change to
partitioning, traversal, retry order, tie policy or output allocation
was needed.

## Complete CPU calls

[First series](evidence/cofactor_first.jsonl) on cores 10–13 and
[repeat](evidence/cofactor_second.jsonl) on cores 16–19. Within each
configuration the [driver](../benchmarks/regions.py) warmed both versions,
alternated the first version and rotated the CPU set every two pairs.
The first series saved 3.54% over 264 pairs and the repeat saved 2.72%
over 160. The repeat covered a subset of requests. The combined
statistics weight each individual pair equally.

The following QN medians include validation, thread setup, construction,
merges, exact recovery, output materialization, worker teardown and
result release. CPU time covers the process through return. Inputs,
oracle checks and hashing were outside both timers. Savings use the
median of `100 × (1 − current / prior)` within pairs. Separate medians
can move differently. All output buffer digests matched the corresponding
baseline at every iteration.

| QN request | Route | Workers | Prior ms | Current ms | Wall saving | CPU saving | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regular | cpu | 1 | 198.82 | 184.22 | 5.30% | 5.33% | 29/32 |
| Regular | cpu_spatial | 2 | 143.96 | 139.55 | 4.24% | 2.73% | 26/32 |
| Regular | cpu_spatial | 4 | 125.92 | 123.42 | 3.03% | 2.88% | 19/32 |
| Regular | cpu_dual | 2 | 223.24 | 217.95 | 1.60% | 0.76% | 5/8 |
| Regular | cpu | 2 | 207.70 | 202.36 | 2.89% | 2.84% | 5/8 |
| Regular | cpu | 4 | 240.08 | 215.13 | 10.92% | 9.40% | 6/8 |
| Connectivity | cpu | 1 | 200.81 | 194.28 | 5.14% | 5.14% | 6/8 |
| Connectivity | cpu_spatial | 4 | 147.00 | 137.27 | 8.17% | 4.28% | 5/8 |
| Topology | cpu | 1 | 253.36 | 238.15 | 2.30% | 2.21% | 11/16 |
| Topology | cpu_spatial | 4 | 180.10 | 174.82 | 0.28% | 0.52% | 8/16 |

Across QN, IH, 5CNA and 2HGR, one-core regular construction saved 3.67%
with 93 wins in 112 pairs. The corresponding four-worker spatial result
was 2.81% and 64 wins. On IH alone, four workers were close to even
at 0.48% with 13 wins in 24 pairs. Results from eight pairs on a shared
host are exploratory. The largest sampled process-family RSS in the
comparison was 331,396 KiB, including Python and output checks.
Prepared 8GLV QN and IH and the other two controls used Å and
`(r + 1.4)²` in Å² for weighted requests and nm for ordinary inputs.

## Scheduling and memory pilots

In the [round screen](evidence/cofactor_rounds.jsonl), eight settings
varied the minimum coarse prefix and the number of density levels per
merge. Each setting had five measured calls after warm-up. On weighted
QN with four workers and the usual minimum of 768 sites, grouping two
levels reduced the sum of prefix slots from 231,890 to 157,699.
Deferred sites rose from 4,965 to 5,529 and median wall time rose from
123.35 to 129.43 ms. Three levels gave 66,639 slots, 6,408 retries and
130.79 ms. Aggregate CPU time fell from 315.26 to 298.25 ms. The screen
included counter logging and was excluded from the main comparison.

A [separate pilot](evidence/cofactor_packed.jsonl) added a copy of
coordinates and weights in 32-byte aligned records to the new arithmetic.
It saved 3.40% on weighted QN with one worker but added 2.97% with four
spatial workers and 3.60% on four-worker 5CNA. Keep the borrowed arrays.

## CUDA and OpenCL

The [recorded CPU queries](evidence/cofactor_traces.jsonl) reproduce all
six [historical traces](evidence/device_cpu.jsonl), including exact signs.
The CPU filter matched the integer oracle for all 3,616,608 entries.
The synthetic controls include 24 exact ties. Each of the four molecular
traces contains actual serial insertion decisions. Replaying those
decisions in parallel leaves their original dependencies outside the test.

The [separate CUDA processes](evidence/cofactor_separate.jsonl) showed
substantial variation on QN. In the [interleaved test](evidence/cofactor_paired.jsonl)
one executable alternated formulas in the same context. It also alternated
which pair went first, resident or transferred. Each molecular case had two
processes with 24 pairs each. These comparisons cover QN and 5CNA in both
geometries and exclude warm-up and synthetic controls.

| CUDA path | Input and output | Median paired wall saving | Wins |
| --- | --- | ---: | ---: |
| FP64 | Device resident | 5.82% | 192/192 |
| Mixed | Device resident | 3.64% | 178/192 |
| FP64 | Upload and download | 1.36% | 130/192 |
| Mixed | Upload and download | 0.15% | 99/192 |

Resident times include launch and synchronization. The transfer route
also uploads sites and query IDs and downloads signs. Both exclude
context setup, output validation and exact host repair. Both formulas
returned the same sign or deferral byte for every query. The verifier
compared accepted signs to the integer trace and independently recovered
all deferrals. The synthetic ordinary and weighted sets deferred 36
and 84 signs respectively. No molecular query required host repair.
[FP64 OpenCL](evidence/cofactor_opencl.jsonl) reproduced the six CUDA
outputs on the same GPU. SYCL and other hardware were not retested.
The binary32 first pass remains experimental pending error analysis.

## Hybrid face checks

A [fresh mesh study](evidence/cofactor_faces.jsonl) used four spatial
workers for every construction. The only choice within each row was
where to check interior faces. The table gives medians in ms over eight
calls per route, excluding one warm-up. Total time includes mandatory
construction, the optional check, any recovery and result release.
The GPU clock for the face pass includes input preparation and transfers.

| Input | CPU 4 check | Mixed CUDA check | CPU 4 total | Mixed hybrid total | GPU setup |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | 2.57 | 1.34 | 38.78 | 42.96 | 423.18 |
| 5CNA weighted | 2.29 | 1.35 | 36.39 | 35.08 | 335.80 |
| QN ordinary | 12.12 | 4.36 | 161.32 | 147.17 | 408.91 |
| QN weighted | 9.93 | 4.28 | 158.96 | 146.94 | 417.26 |

Close added 0.36–0.82 ms per process. Setup and close were shared across
requests. Construction varied between samples, so differences in total
time cannot all be attributed to the face check. An isolated GPU request
would lose on these inputs. [Adversarial checks](evidence/cofactor_face_controls.jsonl)
covered 128 negative, 128 positive and 64 tied cases with 384 host
repairs across the GPU routes. The face pass checks one opposite vertex
per interior face. OpenCASTp additionally needs an independent certificate,
boundary coverage and hidden-site checks.

## Reproduction

Use the [commands](../benchmarks/device/cofactors.md) and
[source manifest](evidence/cofactor.sha256). The baseline and previous
certificate manifest belong to `13eab060083a7fe1565170532648e0522846f745`.
The [report script](../benchmarks/cofactors.py) checks native identities,
canonical controls and output digests. Linux x86_64 source builds used
Python 3.14.10, Rust 1.100.0, CUDA 12.9 and strict device arithmetic.

The Rust tests exercise every vertex order of a rotated cube under a
large translation and across adjacent binary64 values. The
[oracle](../benchmarks/oracles.py) reproduced [720 generated triangulations
and eight saved controls](evidence/controls.jsonl) plus [six larger
checks](evidence/spatial_large.jsonl) up to 40,000 sites. The
[ordinary replay](evidence/cofactor_keys.jsonl) preserved both symbolic
orders across 77 cases, including nine ties. MolSysMT warned about
legacy PDB bond inference when preparing that replay. Only positions
were consumed and the prepared coordinate digest matched.
