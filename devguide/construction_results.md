# Mixed precision in construction and face checks

16 December 2026 · Ixtlilton · Xeon E5-2630 v4 · GeForce RTX 2080 Ti

**Retain FP64 for insertion on CPU.** A binary32 first pass in the Rust
power predicate increased median paired latency by 5.6% over 128 complete
requests. All outputs agreed. The strongest use of mixed precision we
found was a separate batch of independent checks on an existing mesh.
On weighted QN the median time for that stage fell from 10.49 ms with
four CPU workers to 4.04 ms with CUDA mixed precision.

The GPU did real geometric work after CPU construction. All insertions
in that experiment ran on the CPU. The library and its execution flags
are unchanged. Adding extra verification to a request that only needs
a mesh would increase its cost.

## Full Rust construction

The [experimental patch](evidence/construction_mixed.patch) applies the
[previous filter](precision_results.md#cuda-replay) at each power decision
in a disposable source build. It subtracts coordinates and weights in
binary64, checks the scale and evaluates the first determinant in
binary32. Uncertain signs use the original binary64 path, including its
integer fallback. Orientation and tie handling are unchanged.

[Paired calls](evidence/construction_cpu.jsonl) alternate builds on
identical physical cores selected from 10–13. Each input, output profile
and schedule has one warm-up pair and eight measured pairs. Ordinary
calls request oriented cells, neighbors and reciprocal slots. Weighted
calls request canonical cells and hidden sites. The table pools the two
inputs within each schedule. General and dedicated two-thread rows cover
weighted input only. Positive changes indicate longer times.

| CPU schedule | Pairs | Median paired change | Mixed wins |
| --- | ---: | ---: | ---: |
| Serial | 32 | +5.31% | 5 |
| General two workers | 16 | +4.51% | 3 |
| Dedicated two workers | 16 | +6.61% | 1 |
| Spatial two workers | 32 | +5.24% | 8 |
| Spatial four workers | 32 | +3.45% | 14 |

CPU time increased by 5.62% across all pairs. The mixed build won
31 of 128 pairs. Calls include validation through output materialization.
Hashing and release are outside the timer, with release recorded
separately. The mixed path adds narrowing, a local scale check and
repeated work for retries. These measurements do not isolate the
contribution of each cost.

Every complete result matched the reference buffer digests for its
schedule and the frozen canonical cells. The patched engine passed
32 Rust tests, 140 Python tests and the independent SciPy/Qhull checks
on 360 seeds in both geometries, including dedicated, paired and spatial
routes. All eight prepared controls for QN, 5CNA, 2HGR and IH matched.
The [instrumented serial run](evidence/construction_signs.jsonl)
reproduced every previous query trace and the CUDA first-pass bytes
for 3,616,368 molecular and 240 synthetic queries. Each final decision
agreed with the integer oracle. The timed builds had no recorder.

## An independent stage on the completed mesh

Use the same four-worker spatial FP64 constructor for all routes.
Request oriented cells, neighbors, reciprocal slots and hidden sites
together, including for weighted input. This is a different output
contract from the canonical regular profile above. For each interior
face, test the opposite vertex of the later cell against the power
sphere of the earlier one. A positive sign is expected here. Return a
byte per cell slot, with a sentinel for boundary and reverse slots.

- [Rust](../benchmarks/device/faces.rs) uses the reciprocal slot to find
  the fifth site. The four-worker variant creates its Rayon pool per pass.
  A separate untimed run uses arbitrary precision for every tested face.
- [CUDA](../benchmarks/device/faces.cu) reads both tetrahedra. Their three
  common IDs cancel under bitwise XOR. Cancel the first cell's opposite
  vertex too, leaving the fifth ID. This avoids transferring reciprocal
  slots or packing a five-index list per test. The input must already
  represent trusted adjacency. XOR alone cannot establish that property.
- The [driver](../benchmarks/device/audit_faces.py) checks the input,
  canonical cells, positive orientation, hidden complement, reciprocal
  links and the XOR identity on both sides. It independently expands 64
  integer determinants per case and compares all face decisions to Rust
  integers. All 1,164,202 distinct interior faces across the four fixtures
  resolved on the GPU in both modes. A decline after FP64 triggers a full
  exact CPU pass and copies back the missing decisions. This conservative
  fallback is charged if used.

[Adversarial controls](../benchmarks/device/face_controls.py) exercise
all 16 pairs of opposite slots in both row orders. With coordinate and
weight changes the [320 reference decisions](evidence/construction_controls.json)
include 128 negative, 128 positive and 64 zero signs. Both CUDA routes
and both filtered and exact Rust agreed. The two device runs together
deferred 384 signs to exact host recovery.

## Face timings

Each [process](evidence/construction_faces.jsonl) uses one GPU and four
physical CPU cores. The second run reverses case order and moves from
cores 10–13 to 14–17. Each round rebuilds a fresh mesh per engine. Rotate
and reverse the engine order over eight rounds after a warm-up per
engine. Medians below pool 16 timed samples per engine and input in ms.
The CPU columns name worker counts for **checking**. Construction
always uses four workers.

| Input | Interior faces | Rust 1 | Rust 4 | CUDA FP64 | CUDA mixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | 96,037 | 6.05 | 2.30 | 1.44 | 1.37 |
| 5CNA weighted | 95,553 | 6.93 | 2.63 | 1.34 | 1.25 |
| QN ordinary | 490,579 | 29.12 | 9.09 | 4.76 | 4.07 |
| QN weighted | 482,033 | 32.86 | 10.49 | 4.66 | 4.04 |

The mixed stage beat four Rust workers in 64 of 64 pairs and CUDA FP64
in 52 of 64. On weighted QN the median paired saving was 62.31% against
four Rust workers and 13.32% against CUDA FP64. The GPU timer includes
packing sites, transferring sites, cells and neighbors, launch, reading
all signs and checking for invalid or unresolved entries. The largest
explicit device buffer total was 9,990,812 bytes. Driver memory and
device peak are unknown. Sampled process RSS peaked at 304,432 KiB.

## Construction plus checking

The following medians include the fresh mesh, checks and returned arrays.
The last two columns compare mixed CUDA with four Rust workers by round.
Percentages use the median of individual relative changes. Independent
column medians need not have the same ratio.

| Input | Rust 4 (ms) | CUDA FP64 (ms) | CUDA mixed (ms) | Paired change | Mixed wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | 35.82 | 35.66 | 37.50 | +4.98% | 5/16 |
| 5CNA weighted | 37.12 | 35.68 | 35.26 | −6.53% | 13/16 |
| QN ordinary | 144.37 | 146.54 | 143.99 | −2.38% | 12/16 |
| QN weighted | 155.17 | 152.01 | 143.13 | −5.15% | 10/16 |

The larger variation in construction time limits conclusions about total
latency. Mixed CUDA won 40 of 64 complete pairs. Median device setup
including loading the library and allocating reusable buffers took
424.43 ms per process. Explicit device close took 0.76 ms. Neither is
inside the warm timings. Each record separates the first call, elapsed
and CPU times, buffer release and device close. Process startup,
interpreter shutdown and external correctness comparisons are excluded.
For a one-off request these savings cannot pay for setup.

## Consumer relevance

OpenCASTp checks local convexity across internal faces in
`rust/src/regular_mesh_certificate.rs`, observed file SHA-256
`a06076cdfc8159addf97ddaf0a8e2652752cf92bba878e7af385bbcc8b9647ef`.
Its implementation already reuses planes and filters. The Rust baseline
here instead evaluates indexed TetraRex predicates. A direct comparison
against the consumer's complete certificate remains open. This stage
does not verify boundary support, multiplicity, cell coverage or hidden
site location. It cannot replace the complete certificate. Neither
consumer adoption nor a faster OpenCASTp call has been established.

## Reproduction

Use the [instructions](../benchmarks/device/construction.md) and
[manifest](evidence/construction.sha256). The base and the preceding
precision manifest belong to `52868f41b0c9ac9b759140bbbbf18d3e25ac6369`.
All experiments used disposable copies and separate Cargo targets on
Linux x86_64, Python 3.14.10, Rust 1.100.0 and the
[CUDA toolchain](precision_results.md#reproduction). All times refer
to this machine. The provisional binary32 arithmetic still needs
independent error analysis. No release or installation change was made.
