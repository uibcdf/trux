# Weighted mesh certification with deferred planes

16 December 2026 · Ixtlilton · Xeon E5-2630 v4 · GeForce RTX 2080 Ti

**Try the CPU algorithm first in OpenCASTp.** The private receiver
reduced the median paired time for strict certification and face
incidence by 51.74% on one physical core, 41.49% on two and 34.56% on
four. The independent CPU executable won all 192 comparisons. A shared
CUDA workspace did not recover its startup cost against this CPU method
over either measured sequence of 48 calls.

This experiment ends at ordered mesh data. The time for an OpenCASTp
pocket analysis and the cost of generating the mesh are outside the
measurements. Both packages retain their current execution paths.
[OpenCASTp #24](https://git.uibcdf.org/MolI/opencastp/issues/24)
tracks the independent consumer trial.

## What changed

The reference builds OpenCASTp's filtered chart, constructs supporting
planes for all cells, verifies the mesh, emits oriented and canonical
rows and converts certified slots into full face incidence. Its original
methods remain callable in an isolated copy of the Rust core.

The candidate stores each tetrahedron's orientation. For two owners of
an interior face, the original checks first establish opposite sides.
The candidate then checks the opposite vertex with an indexed weighted
power predicate. Only a strict sign matching the first cell's orientation
can finish the check directly. Otherwise it reconstructs the original
plane and calls its original check. Hidden sites also use reconstructed
planes. The CPU predicate includes TetraRex's integer recovery. Boundary
support, multiplicity, slot matching, site coverage, seam policy and
the hidden-site walk stay with OpenCASTp.

The [driver](../benchmarks/device/certificate.rs) and
[generator](../benchmarks/device/prepare_certificate.py) use the
[host adapter](../benchmarks/device/certificate_host.rs) in scratch.
They compare full ordered rows, canonical rows, the represented-site
mask and all incidence fields including owners and slots. Failed
requests must return the same error variant. An unexpected difference
stops the run. Each successful proposal must also reproduce the input
canonical cells.

## CPU results

Each cell below gives the median reference and candidate times in ms,
including output release. Each entry covers four meshes and four rounds.
The per-worker reduction is the median of 64 individual fractional
savings against the matching reference.

| Case | [1 worker](evidence/certificate_cpu1.jsonl) | [2 workers](evidence/certificate_cpu2.jsonl) | [4 workers](evidence/certificate_cpu4.jsonl) |
| --- | ---: | ---: | ---: |
| 5CNA | 73.01 → 36.47 | 66.67 → 36.01 | 56.33 → 37.64 |
| 8GLV QN | 386.46 → 184.53 | 317.45 → 182.05 | 283.39 → 178.05 |
| 8GLV IH | 384.61 → 180.34 | 303.28 → 178.44 | 273.47 → 175.14 |
| 2HGR | 201.00 → 99.79 | 168.77 → 102.04 | 146.89 → 97.66 |
| Paired reduction | 51.74% | 41.49% | 34.56% |
| Total time for 64 calls, s | 16.87 → 8.09 | 14.04 → 8.09 | 12.41 → 7.98 |

The CPU-only build has no CUDA link. It alternated which route ran
first across inputs and reversed that order on alternate rounds. The
two-worker result uses the general scheduler. A specialized pair was
outside this experiment. These are separate runs on different cores.
The candidate changes little in aggregate across worker counts.
For QN on four workers, chart creation and incidence still accounted
for 57 and 31 ms respectively in the hybrid study's CPU candidate.

## Hybrid results

The [first](evidence/certificate_primary.jsonl) and
[reverse](evidence/certificate_second.jsonl) runs each compared six
routes over three rounds of 16 proposals on four cores. The host
rotated the route order and reversed it on alternate rounds.
Times in the next table include per-call work and output release.
Each column represents a median of 24 observations.

| Route, ms | 5CNA | QN | IH | 2HGR |
| --- | ---: | ---: | ---: | ---: |
| Original CPU | 53.52 | 278.49 | 260.91 | 143.39 |
| Same algorithm with phase timers | 50.67 | 270.92 | 260.49 | 136.40 |
| Original planes plus mixed CUDA face checks | 51.73 | 254.54 | 246.54 | 128.76 |
| Deferred planes on CPU | 36.17 | 175.03 | 169.35 | 91.80 |
| Deferred planes plus FP64 CUDA | 35.84 | 168.56 | 166.45 | 91.62 |
| Deferred planes plus mixed CUDA | 35.64 | 172.62 | 165.65 | 91.07 |

On QN, preparing planes took 81.05 ms in the instrumented baseline.
Preparing orientations took 2.53 ms in the direct CPU candidate.
The face pass dropped from 32.75 to 13.76 ms on CPU. Mixed CUDA
reduced that pass further to 9.20 ms, including 5.21 ms for packing,
transfers, execution and result handling. These phase medians are
diagnostic. They need not add up to a median whole call.

The direct CPU method won 96 of 96 pairs against the original CPU,
saving a median 34.45%. With a warm device, FP64 and mixed CUDA won
60 and 55 of 96 comparisons against direct CPU, with median reductions
of 1.46% and 1.27%. Mixed beat FP64 in 51 of 96, a median 0.29%
difference. Even the timed copy of the original CPU algorithm differed
by 1.22% from the reference. Small differences need more evidence.

| Series | GPU open + close, ms | Direct CPU, ms | FP64 hybrid, ms | Mixed hybrid, ms |
| --- | ---: | ---: | ---: | ---: |
| 4 workers, 48 calls | 426.19 + 1.69 | 5,920.73 | 6,272.69 | 6,144.42 |
| 4 workers, 48 calls in reverse order | 432.66 + 1.76 | 5,673.74 | 6,011.17 | 6,029.45 |
| [1 worker, 8 original-input calls](evidence/certificate_serial.jsonl) | 343.67 + 1.83 | 998.24 | 1,281.94 | 1,308.89 |

Each hybrid total charges one measured open and close to that route.
The process actually shared one workspace across all device routes.
First-use effects are shared and the above totals are estimates from
interleaved calls. Open includes device selection and allocations.
Close frees the buffers. Process exit and driver context teardown were
outside the clocks. No break-even length is established.

## Controls and limits

- The [inputs](evidence/certificate_inputs.jsonl) consist of four
  prepared structures and three independent synthetic displacements
  of each, drawn uniformly within ±0.002 Å per coordinate. These are
  16 distinct meshes. They do not form a molecular trajectory.
  [Generation](../benchmarks/device/proposals.py) kept the original
  binary64 squared weights and matched the original canonical controls.
  None of the 16 meshes had hidden sites.
- Each process reran 54 controls on one worker. They included shifted
  origins, cell permutations, exact ties and their adjacent binary64
  weights, strict and provider seam policies, hidden sites, invalid
  indices, degeneracy, boundary and incidence errors and a final valid
  mesh. Each hybrid process made 138 control launches and returned 72
  unresolved face signs to the host. All six processes passed. No
  molecular face required host retry after GPU FP64. These counts omit
  internal FP32 retries and the CPU predicate's own integer recoveries.
- The [CUDA experiment](../benchmarks/device/faces.cu) reserves
  22,880,000 bytes in device arrays for 40,000 sites and 600,000 cells.
  Each call refreshes active input, row and neighbor ranges and reads
  back active slot codes. Mixed checks try FP32 before FP64. Neither
  route changes the authoritative input bits. The binary32 bound still
  needs independent analysis. This is hybrid verification on one GPU.
- The timed region begins with binary64 points, weights and proposed
  cells in memory. It includes chart creation, filter setup, row
  validation, pairing, boundary and hidden-site work, recovery, output
  materialization and separately measured release. The first output is
  retained for comparisons and its later release replaces the temporary
  retention timer. Reading packets, comparisons and extra controls are
  excluded. The [run metadata](evidence/certificate_runs.json) gives
  artifact hashes, physical core masks and monitor output. Peak samples
  are process-family RSS in KiB and thread count, shared by all routes
  in a process. The largest sampled RSS was 281,528 KiB.
- The experiment copies TetraRex predicates into the private receiver.
  Production verification needs independence from construction.
  Preserve a separate exact verifier, review rounding and underflow
  guards and test failures beyond this input range before adoption.
  Nonzero coordinates and weights in this trial were restricted to
  magnitudes in [2⁻¹⁰⁰, 2¹⁰⁰].
  Keep the historical Qhull route and compare complete canonical feature
  requests, including identifiers, hidden sites, recovery and memory.

## Reproduction

Use the [instructions](../benchmarks/device/certificate.md),
[manifest](evidence/certificate.sha256) and
[report script](../benchmarks/device/report_certificate.py).
The preceding construction manifest belongs to TetraRex
`85882e7c192067628909ecd67c4d611f2933d944`.
The OpenCASTp source was a modified working tree based on
`848f37c141e01b41550063fe541a057923e21da2`. Verify the
[consumer file hashes](evidence/certificate_consumer.sha256).
This record does not distribute that snapshot. Local source builds
used Linux x86_64, Python 3.14.10, NumPy 2.5.5, Rust 1.100.0 and
the [same CUDA toolchain](precision_results.md#reproduction).
Pilot and smoke calls are excluded from the tables.
