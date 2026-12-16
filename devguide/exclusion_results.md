# Rejecting distant cells during resident CUDA construction

16 December 2026 · Ixtlilton · RTX 2080 Ti · CUDA 12.9

**Keep the compact scan for further large-batch experiments.** For 64
independent meshes of 512 sites, the mixed-precision constructor now
takes 23–27 ms per warm request. That is 1.48–2.28 times as fast as
the best measured native CPU medians and reduces the previous GPU
times by 53–67% in the same runs. The CPU still wins on an isolated
128-site mesh and the 128 × 32 batches. The first CUDA request in a
fresh process took 411–430 ms.

The [resident prototype](resident_results.md) builds independent meshes
on one GPU using one host controller. Mixed precision keeps FP64 inputs
and orientation tests, tries FP32 power decisions and repeats uncertain
ones in FP64. The CPU can rebuild an entire failed frame. A hybrid
constructor with host and device compute workers running concurrently
remains open. The experimental limit is 512 sites per mesh. The public
API, strict CPU constructor and consumer configurations are unchanged.

## Complete request times

The [driver](../benchmarks/device/exclusion.py) compares three builds of
[the same constructor](../benchmarks/device/resident.cu). `full` checks
every live finite cell. `ball` caches a conservative sphere per finite
cell and skips a power test outside its bound. `compact` also collects
hull cells and surviving finite cells from opposite ends of one shared
queue before running the predicates. This groups similar work into warps.
Each thread block uses 12 KiB for the queue, with at most one index per
slot. Enclosures occupy the output scratch until packing begins. FP32
enclosures fit the original workspace. FP64 enclosures require an extra
16 bytes per slot. The scan still reads all slots on each insertion.

Milliseconds per batch for original binary64 input. CPU selects the
lowest median across available serial, two- and four-worker runs.
`Double` reports the compact scan in FP64. The next three timings use
mixed precision. The final column gives the fraction of finite power
tests avoided by the mixed scan.

| Source | Geometry | Frames × sites | CPU | Double | Full | Ball | Compact | Skipped |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA | Plain | 1 × 128 | 0.44 | 4.14 | 3.22 | 3.22 | 2.46 | 93.7% |
| 5CNA | Plain | 128 × 32 | 2.58 | 3.89 | 3.41 | 3.29 | 3.42 | 84.7% |
| 5CNA | Plain | 128 × 128 | 15.40 | 10.64 | 11.87 | 11.63 | 9.29 | 94.3% |
| 5CNA | Plain | 64 × 512 | 53.01 | 28.84 | 49.85 | 36.35 | 23.26 | 98.0% |
| 5CNA | Weighted | 1 × 128 | 0.43 | 4.28 | 3.20 | 3.22 | 2.44 | 93.5% |
| 5CNA | Weighted | 128 × 32 | 2.75 | 3.85 | 3.57 | 3.51 | 3.57 | 84.7% |
| 5CNA | Weighted | 128 × 128 | 16.10 | 10.54 | 11.83 | 11.34 | 9.11 | 94.1% |
| 5CNA | Weighted | 64 × 512 | 34.55 | 29.21 | 50.19 | 36.94 | 23.34 | 97.7% |
| QN | Plain | 1 × 128 | 0.43 | 4.07 | 5.80 | 4.92 | 3.62 | 89.1% |
| QN | Plain | 128 × 32 | 2.79 | 3.80 | 3.54 | 3.61 | 3.53 | 75.8% |
| QN | Plain | 128 × 128 | 15.20 | 10.22 | 15.56 | 12.79 | 9.55 | 88.8% |
| QN | Plain | 64 × 512 | 55.26 | 29.32 | 82.34 | 48.06 | 26.86 | 94.7% |
| QN | Weighted | 1 × 128 | 0.45 | 4.07 | 4.38 | 3.69 | 2.78 | 89.2% |
| QN | Weighted | 128 × 32 | 2.83 | 3.84 | 3.57 | 3.81 | 3.61 | 76.0% |
| QN | Weighted | 128 × 128 | 16.39 | 10.77 | 14.84 | 12.53 | 9.78 | 88.9% |
| QN | Weighted | 64 × 512 | 46.01 | 29.20 | 82.37 | 48.13 | 26.90 | 94.7% |

The compact mixed build won all 24 paired comparisons against the full
mixed scan at 512 sites. On weighted QN it skipped 46,782,037 of 49,412,929
power tests. FP64 retries fell from 6,527,896 to 193,161. At 32 sites
the queue and enclosure cost can outweigh those savings. Prioritize
eliminating the remaining full scan, then repeat these controls before
raising the limit. Constructing a single large mesh requires additional
work on dependencies between insertions.

### Timing boundaries

- [GPU records](evidence/resident_exclusion.jsonl) use one host core
  and one physical card. The same 5CNA and QN [sampling protocol](resident_results.md#reproduction)
  supplies prepared coordinates and optional weights. These are
  random subsets. Results cover oriented cells and hidden indices only.
- Each precision first ran all builds with one insertion launch, then
  with groups of 16 sites. For double and mixed we measured six warm
  requests per build with 16-site steps, one in each permutation of
  the three builds. Tables use medians, excluding the audit build.
  Timers include input validation, packing, device selection, allocation,
  transfers, computation, synchronization, device buffer release,
  materialization and any reconstruction. Reference checks, imports,
  library loading and process exit are outside the timer. The context
  persists within each series. The first full FP64 request includes
  CUDA initialization. Single is a correctness check only.
- [Fresh CPU results](evidence/resident_exclusion_cpu.jsonl) used cores
  14–17, six repetitions and the same [Rust driver](../benchmarks/device/resident_cpu.rs)
  and binary digest as the earlier runs on [10–13](evidence/resident_cpu.jsonl)
  and [16–19](evidence/resident_again.jsonl). Each frame uses the serial
  constructor. Thread creation, native results and joins are included.
  The comparator checks every oriented row and hidden index. We selected
  the fastest median per case across all three series. For weighted
  5CNA at 512 sites the new four-worker median was 34.55 ms compared
  with 52.86 ms previously. CPU and GPU ran separately on a shared host.
  Treat close differences as inconclusive.
- [Resource records](evidence/resident_exclusion_resources.jsonl)
  include elapsed seconds, sampled peak process-family RSS in KiB and
  thread count. Each job had affinity, time, thread, memory and pressure
  limits. We checked reservations and device availability between jobs.
  Timed GPU processes stayed below 200 MiB host RSS. The largest timed
  device workspace was about 19 MiB excluding context and tools.

## Decision checks

For all 32 configurations in the [matrix](evidence/resident_exclusion.jsonl),
each output matched the same-input strict Rust result and SciPy Qhull.
Checks compare the full cell set, positive orientations, frame order
and hidden sites. No double or mixed frame required host reconstruction.
Of 1,284 binary32 frames only 52 completed on device in single precision,
up from 45. Keep the original inputs. Explicit rounding can change
[the actual triangulation](resident_results.md#correctness).

A separate audit build rechecked every skipped finite cell with the
existing query-first FP64 predicate on the original values. Across the
two launch patterns it rechecked 1,701,799,300 skips, counting repeats.
All returned a strictly positive sign. A conflict or an unresolved
sign fails the run. [Small strict controls](evidence/resident_exclusion_controls.jsonl)
exercise hidden sites, ties, coplanarity, limits and duplicate rejection
on both new variants. Compute Sanitizer 2023.2.2 reported zero memory or
synchronization errors and zero shared-memory hazards on the compact
variant's small controls. Sanitized outputs matched the ordinary run.

[Additional controls](evidence/resident_exclusion_exact.jsonl) cover
4,200 five-site groups across both metrics and all three precisions.
The [rational checker](../benchmarks/device/exclusion_controls.py)
independently solves three linear equations using exactly the four
vertices of each valid seed. It verified all 2,336 usable enclosures
against the exact power center, including the coordinate conversion
allowance. The remaining groups declined a seed or enclosure.
All 1,606 skipped queries also had positive integer lifted determinants.
These checks provide evidence for the sampled cases. The FP32 error
analysis still needs independent review before production use.

## Enclosure derivation

Use the [power expansion](design.md#predicate-filters) with vertex
`a` as origin. Let `x, y, z` point to the other vertices, `D` be
their positive determinant and `h(x)` be the squared length of `x`
plus the weight at `a` minus the weight at its endpoint. The relative
power center is `c = G/(2D)`, where

```text
G = h(x) (y × z) + h(y) (z × x) + h(z) (x × y).
```

A conflicting or tied query has distance to the true center at most
`sqrt(|c|² + δ)` for `δ = max(0, wq) + max(0, −wa)`. This upper bound
also handles negative power weights and a hidden query.

The [device filter](../benchmarks/device/exclusion.cuh) computes the
approximation `u` to `c` and stores an absolute center. Let `η` cover
the relative center error and the total displacement from rounding the
center and query. Set `R = |u| + η`. Any possible conflict then satisfies

```text
s² ≤ (sqrt(R² + δ) + η)² ≤ (R + η)² + 2δ
   ≤ |u|² + 4η (|u|₁ + η) + 2δ
```

where `s` measures distance between the stored coordinates. The second
inequality follows from `η ≤ R`. Use a strict greater-than comparison
for exclusion. Equality and unusable bounds retain the power test.

For the coefficient estimates let `ε` be machine epsilon in the chosen
filter, `m` the maximum absolute translated component and `W` the maximum
absolute weight difference. The experiment uses

```text
dD = 128 ε m³
dG = 256 ε m² (3m² + W)
η  = 2 ((2 dG + dD |u|₁) / (Dcomputed − dD) + 16 ε (4096 + |u|₁)).
```

Each determinant and each component of `G` has six signed products
after expanding the crosses. In `G` each product contains a squared
length plus a weight difference. The absolute sum is bounded by
`6m² (3m² + W)` per component. The same rounded-monomial argument as
in the power filter gives room for the additional narrowing after
subtraction. The center estimate uses the lower volume bound in the
denominator and `2 dG` for the numerator error after division by two.
The second term covers reciprocal and product rounding, center
translation and mixed query conversion. The squared threshold is
inflated by `1 + 32ε` for distance evaluation and weight conversion.

Require `2⁻¹⁰ ≤ m ≤ 2¹⁰`, `W ≤ 2²⁰`, `Dcomputed > 2 dD` and
`|u|₁ ≤ 2¹⁴`. The anchor and query coordinate guard is 1,024 in
magnitude. The anchor weight and positive query weight guard is 2²⁰.
Use strict arithmetic, preserve subnormals and keep the original
recovery path. These guards deliberately decline some finite cells.

## Reproduction

Use the [resident setup](resident_results.md#reproduction) for tools,
input archives, CPU reference and resource limits. Work from the
repository root with an isolated source build of `trux` on `PYTHONPATH`.
The commands assume a fresh `work` directory outside the checkout, the
same `compile_resident` compiler flags, one available GPU selected by
full UUID, `one` authorized host core and `four` authorized CPU cores.
Use the available hardware's architecture for new builds. Recheck the
allocation before each job.

```bash
sha256sum --quiet -c devguide/evidence/exclusion.sha256
python -m benchmarks.device.exclusion_report
mkdir "$work/final"
for variant in full ball compact audit; do
    case "$variant" in
        full) defs=() ;;
        ball) defs=(-DTRX_BALL) ;;
        compact) defs=(-DTRX_BALL -DTRX_QUEUE) ;;
        audit) defs=(-DTRX_BALL -DTRX_QUEUE -DTRX_AUDIT) ;;
    esac
    /usr/local/cuda-12.9/bin/nvcc -std=c++17 "${defs[@]}" \
        -ccbin /opt/apps/gcc/11.4.0/bin/g++ \
        -Xcompiler "--sysroot=$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot" \
        -Xcompiler -fPIC -shared -arch=sm_75 -O3 --fmad=false --ftz=false \
        "$PWD/benchmarks/device/resident.cu" -o "$work/final/$variant.so"
done
sha256sum "$work"/final/*.so "$work/control"
```

Run each command separately and retain its JSON lines. The offline
report reads the checked-in evidence. Keep binaries fixed for a series.

```bash
for input in "$qn" "$cna"; do
    for opt in "" "--weighted"; do
        taskset -c "$one" python -m benchmarks.device.exclusion "$work/final" "$input" $opt
        taskset -c "$four" python -m benchmarks.device.resident \
            --control "$work/control" --repeats 6 "$input" $opt
    done
done
taskset -c "$one" python -m benchmarks.device.exclusion_controls "$work/final/audit.so"
for variant in ball compact; do
    taskset -c "$one" python -m benchmarks.device.resident_controls "$work/final/$variant.so"
done
for tool in memcheck synccheck racecheck; do
    taskset -c "$one" compute-sanitizer --tool "$tool" --error-exitcode 97 \
        python -m benchmarks.device.resident_controls "$work/final/compact.so"
done
taskset -c "$four" python -m pytest --receptor=llm -o cache_dir="$work/pytest" tests benchmarks
```

The audit counters and inspected seed records are private to a
single-controller diagnostic process. Never use the audit build for
timing. Retire all temporary binaries and targets after validation.
