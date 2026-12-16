# Input rounding and mixed precision

16 December 2026 · Ixtlilton · Xeon E5-2630 v4 · one GeForce RTX 2080 Ti

**Keep the original coordinates and weights.** The QN meshes change when
the prepared data are rounded to binary32. A different choice is to
evaluate a first filter in lower precision while retaining those inputs
for retries. The experimental CUDA filter reduced time by 8.5–15.0%
for the four large replays including transfers. Its gain did not hold
consistently for short batches.

The library still takes contiguous binary64 arrays. It still uses the
[existing CPU predicates](design.md) with exact integer recovery.
No new public precision argument, GPU constructor or automatic selection
follows from these measurements.

## What changes when inputs are rounded?

[The comparison](../benchmarks/device/rounding.py) rounds the prepared
coordinates and, when applicable, the already computed weights to
binary32. It then widens them exactly to binary64 and constructs a
second mesh using the same Rust code. This isolates the loss of input
information. We compare all four vertex IDs of every canonical cell.

| Input | Original cells | After rounding | Removed | Added | Sites changing visibility |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | 48,060 | 48,060 | 0 | 0 | 0 |
| 5CNA weighted | 47,818 | 47,818 | 0 | 0 | 0 |
| 8GLV QN ordinary | 245,351 | 245,356 | 20 | 25 | 0 |
| 8GLV QN weighted | 241,078 | 241,078 | 25 | 25 | 0 |

For **each of the 45 removed cells** a fifth site from a new neighboring
cell changes the exact sign of the lifted determinant. The
[records](evidence/precision_rounding.jsonl) give zero-based site IDs
and signs in the same vertex order for each input. The independent
[integer calculation](../benchmarks/device/verify.py) uses the original
coordinates directly. For example, the weighted tuple
`[50, 51, 52, 685, 692]` goes from positive to negative. The 45 witnesses
can share sites and do not count independent flips.

Input rounding also changed 24 of 48 ordinary stress decisions and 40
of 192 weighted ones. It created 48 additional exact ties across these
two sets. These changes occurred before selecting predicate arithmetic.
If a caller only has binary32 data, each supplied value can be widened
exactly within the supported input domain. Higher precision cannot
recover information already lost in earlier preparation.

## CUDA replay

The [predicate](../benchmarks/device/power.h) always loads original
binary64 data and computes coordinate and weight differences in
binary64. In the mixed build, it narrows the translated values to
binary32 for products, sums and the first error threshold. This avoids
losing local displacements by rounding large absolute coordinates first.

Let `m` be the largest absolute translated coordinate and `D` the largest
absolute weight difference after narrowing. The first pass declines if
`m` lies outside [2⁻¹⁰, 2¹⁰] or `D` exceeds 2²⁰. These conservative
experimental limits depend on the numerical units. Otherwise it accepts
only if the absolute computed determinant exceeds
`512 × 2⁻²³ × m³ × (3m² + D)`. The same determinant body serves both
passes. The [mixed kernel](../benchmarks/device/nvidia.hpp) retries
all declined queries from the original data in binary64. An unresolved
double result goes to offline exact recovery in the verifier. Zero
never selects a side. The diagnostic `probe` executable stops after the
first pass and provides the retry counts.

| Prepared input | Queries | FP64 retries | First pass accepted |
| --- | ---: | ---: | ---: |
| 5CNA ordinary | 290,926 | 2,560 | 99.12% |
| 5CNA weighted | 299,495 | 2,466 | 99.18% |
| QN ordinary | 1,493,353 | 32,151 | 97.85% |
| QN weighted | 1,532,594 | 32,520 | 97.88% |

The first pass answered 3,546,671 of 3,616,368 molecular queries.
All 69,697 retries resolved in FP64. Across 240 stress cases the
first pass deferred 208 and the second deferred 120, including all
24 true ties. Every accepted sign matched the Rust integer oracle.
Independent Python integer expansions checked all stress cases,
every first-pass decline and a sample of the remaining queries.
After offline recovery every result matched the reference. The
[OpenCL FP64 control](evidence/precision_opencl.jsonl) also reproduced
the earlier decision bytes.

These are empirical checks. The translated binary32 conversion,
subnormal arithmetic, error threshold and compiler assumptions still
need independent analysis before a production claim. The scale guard
alone does not bound relative errors for every small component. The
experiment does not change orientation, insertion or tie resolution.

## Timings

[Raw CUDA timings](evidence/precision_gpu.jsonl) use the
[same schedules](device_results.md#transfers-waits-and-host-affinity)
with one host core. Medians in ms pool 12 rotated samples per process
from two runs in reverse engine order. Each process warms up once per
schedule. Full includes all input and output transfers. Resident keeps
both inputs on the device and reads the output. Chunks waits after
each block of 4,096 queries. GPU memory format and transfer volume are
identical in both builds.

| Input | Full FP64 | Full mixed | Saved | Resident FP64 | Resident mixed | Chunks FP64 | Chunks mixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | 1.050 | 0.892 | 15.0% | 0.366 | 0.206 | 3.28 | 4.77 |
| 5CNA weighted | 1.089 | 0.926 | 15.0% | 0.378 | 0.211 | 3.47 | 3.40 |
| QN ordinary | 5.664 | 4.959 | 12.5% | 1.475 | 0.882 | 17.96 | 17.75 |
| QN weighted | 5.750 | 5.260 | 8.5% | 1.530 | 0.887 | 18.05 | 18.72 |

Both full-batch process medians improved for all four inputs. Chunked
results varied substantially, especially on the first ordinary 5CNA
mixed run. All samples were retained. Setup, first call and explicit
close are recorded separately. The replay excludes mesh construction,
batch discovery and exact verification. These timings cannot establish
a triangulation speedup. The [CPU reference](evidence/precision_cpu.jsonl)
and the original [dependency study](device_results.md) still favor
keeping the insertion walk on the CPU.

## Reproduction

Follow the [benchmark instructions](../benchmarks/device/README.md)
and [precision sequence](../benchmarks/device/README.md#precision-experiment).
Use the [manifest](evidence/precision.sha256). The toolchain and source
capture are those of the [first experiment](device_results.md#reproduction).
The original device manifest applies to commit
`c0699a4d0cb9dc48e1abd2843f602fd68d028079`. The current experiment
uses CUDA 12.9.86, GCC 11.4 and driver 580.196.07 with contraction and
flush-to-zero disabled. Only CUDA ran mixed precision. SYCL and
non-NVIDIA devices remain untested for this change.

An [initial ordering](evidence/precision_initial.patch) evaluated the
determinant before checking the range. Even with correct returned signs,
the host check at `-O0` flagged an invalid operation or overflow at
scale 2⁹⁹. The final source checks the range first. The
[host tests](../benchmarks/device/test_precision.py) cover this at
`-O0` and `-O3`. All 30 benchmark tests passed. For traceability the
[initial CUDA](evidence/precision_initial.jsonl) and
[initial OpenCL](evidence/precision_initial_opencl.jsonl) measurements
remain separate from the table. The patch reconstructs that earlier
header from the final one in a disposable copy of the benchmark folder.
