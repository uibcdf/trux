# Delayed vertex reads and spatial indexing on CUDA

16 December 2026 · Ixtlilton · GeForce RTX 2080 Ti

**Keep the tagged scan as the large-batch reference.** It loads a
tetrahedron's vertex indices only after its cached sphere or hull marker
identifies a candidate. Both spatial indices skipped many sphere reads,
but updating and accessing the indices cost more than the savings
relative to the tagged scan on all four 1,023-site mixed batches.
The CPU remains the best measured choice for an isolated small mesh.

The [experiment](../benchmarks/device/resident.cu) now reaches 1,023
sites per mesh with `TRX_EXTENDED`. It still constructs independent
meshes with oriented cells and hidden indices. Mixed denotes a precision
choice on one GPU with one host controller. Concurrent hybrid construction
and full-molecule timings remain open. No production dispatch changed.

## Results

Batch medians in milliseconds for original binary64 input and mixed
GPU arithmetic. The four GPU columns have the same extended limits.
`Compact` is the previous algorithm rebuilt at that capacity. The last
two columns report the fraction of finite-cell visits skipped before
reading their sphere. CPU selects the best matching median as described
below. The [offline report](../benchmarks/device/slab_report.py) prints
the corresponding double-precision table as well.

| Input | Metric | Frames × sites | CPU | Compact | Tag | Mask | Bitmap | Mask skips | Bitmap skips |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA | Plain | 1 × 128 | 0.44 | 3.32 | 3.26 | 3.35 | 4.36 | 78.0% | 68.8% |
| 5CNA | Plain | 128 × 32 | 2.58 | 3.37 | 3.49 | 3.32 | 3.76 | 59.2% | 48.2% |
| 5CNA | Plain | 128 × 128 | 15.40 | 8.77 | 8.60 | 8.75 | 11.75 | 78.7% | 69.3% |
| 5CNA | Plain | 64 × 512 | 46.81 | 23.13 | 21.83 | 22.73 | 22.95 | 89.2% | 81.5% |
| 5CNA | Plain | 64 × 1023 | 67.27 | 62.88 | 46.91 | 50.35 | 50.31 | 92.3% | 85.5% |
| 5CNA | Weighted | 1 × 128 | 0.43 | 2.47 | 2.44 | 2.50 | 3.29 | 77.3% | 67.9% |
| 5CNA | Weighted | 128 × 32 | 2.75 | 3.78 | 3.98 | 3.82 | 4.43 | 59.1% | 48.1% |
| 5CNA | Weighted | 128 × 128 | 16.10 | 9.36 | 9.71 | 9.66 | 12.85 | 78.1% | 68.5% |
| 5CNA | Weighted | 64 × 512 | 34.55 | 24.24 | 22.09 | 23.86 | 24.47 | 88.1% | 80.0% |
| 5CNA | Weighted | 64 × 1023 | 71.56 | 63.91 | 49.69 | 56.62 | 53.45 | 90.9% | 83.5% |
| QN | Plain | 1 × 128 | 0.43 | 2.62 | 2.57 | 2.61 | 3.46 | 63.7% | 52.0% |
| QN | Plain | 128 × 32 | 2.79 | 3.73 | 3.47 | 3.65 | 4.11 | 43.7% | 34.5% |
| QN | Plain | 128 × 128 | 15.20 | 9.84 | 9.80 | 9.79 | 13.17 | 64.0% | 53.7% |
| QN | Plain | 64 × 512 | 53.27 | 26.35 | 24.57 | 25.17 | 26.86 | 78.4% | 68.6% |
| QN | Plain | 64 × 1023 | 72.77 | 71.31 | 54.50 | 59.31 | 63.25 | 83.5% | 74.1% |
| QN | Weighted | 1 × 128 | 0.45 | 2.64 | 2.63 | 2.66 | 3.60 | 63.9% | 52.0% |
| QN | Weighted | 128 × 32 | 2.83 | 3.39 | 3.39 | 3.46 | 3.91 | 44.0% | 34.7% |
| QN | Weighted | 128 × 128 | 16.39 | 9.92 | 9.40 | 9.39 | 13.23 | 64.1% | 53.8% |
| QN | Weighted | 64 × 512 | 45.80 | 26.25 | 24.80 | 25.56 | 27.38 | 78.4% | 68.5% |
| QN | Weighted | 64 × 1023 | 77.30 | 71.09 | 56.43 | 61.47 | 65.23 | 83.3% | 73.8% |

At 64 × 1,023, mixed precision with tags took 46.91–56.43 ms,
20.6–25.4% less time than the compact reference. The best matching
CPU medians were 1.34–1.44 times the tagged GPU medians. In double precision
the savings were 14.7–19.2%. Tags beat the compact baseline in all
32 paired rounds at this size. The mask skipped 83.3–92.3% of sphere
reads in the mixed batches. The inverted bitmap skipped 73.8–85.5%.
The mask still reads a word per slot, while the bitmap has atomic
updates and a less regular stream of candidate reads. No hardware
counter profiling was performed to isolate their individual costs.

For 64 × 512, tags reduced the mixed medians by about 5–9%.
Smaller requests varied. Keep both indices as experimental controls.
Before increasing the site limit again, evaluate a local cavity
traversal against the tagged scan and include adjacency maintenance
and recovery costs. Increasing capacity further also requires changing
the packed face keys and shared queues.

## Scan layouts

The prior [resident construction](resident_results.md) owns one mesh
per block. The [compact reference](exclusion_results.md) queues hull
cells and finite candidates at opposite ends of shared memory. The
four builds use the same input order, cavity logic, sphere bound and
launch schedule. None edits a mesh concurrently across blocks.

| Build | Work when inserting a site |
| --- | --- |
| `compact` | Read every cell's four vertex indices, check hull and dead states, then load applicable spheres. |
| `tag` | Store the hull and dead markers in the sphere record. Read vertex indices only for queued candidates during classification. |
| `mask` | Store one word per slot. Its three eight-bit fields indicate covered slabs on each axis. Scan these words, then load spheres only for matching slots. |
| `bitmap` | Invert the mapping. Four slabs per axis each own a bitset of slots. Intersect three bitsets and visit the set bits. Restore and save shared bitsets across launches. |

The [constructor](../benchmarks/device/resident.cu) uses squared-radius
values −2 and −3 for the hull and tombstones in tagged builds. The
original value −1 still means an unusable bound. All visible hull cells
remain candidates. Every slot recycled by a new cone gets fresh metadata
before the next insertion. Weighted removal can also leave dead slots.
When a weighted site is hidden, its empty cavity leaves the index intact.
The final packing pass reads the original cells.

### Conservative slab membership

The [index](../benchmarks/device/slabs.cuh) computes the coordinate
extrema and maximum positive weight over the complete frame before
insertion. Project each finite ball onto the three axes. Every bin in
each closed interval receives membership. The mapping to bin numbers
uses the same monotone float conversion, subtraction, positive scaling
and clamping for queries and endpoints. Flat or nearly flat spans use
a positive scale denominator of at least 2⁻¹⁰.

For a cached squared radius `B` and the maximum positive weight `W`,
project with half-width

```text
sqrt(float(B) + 2.0001 W) × 1.0001 + 0.01
```

Here `W` includes zero and is accumulated in binary32. The factor
2.0001 covers the previous query coefficient `2 + 64ε` for both filter
precisions. The relative padding covers ordinary rounding of the
square root and endpoints. The absolute padding is in the working
coordinate unit. The original enclosure guards bound the anchor by
1,024 and the center displacement in 1-norm by 16,384. At this scale
the float conversion of a center costs at most about 0.0011 per axis.
Coordinates are bounded by 1,024. The extra 0.01 also covers small
radii and cancellation near bin faces. These choices trade more
candidates for slack and still require review before production.
An unusable enclosure covers every bin. A frame with any coordinate
outside the guard or a maximum positive weight of at least 2²⁰ after
conversion also retains all candidates. A positive membership always
continues through the original sphere and power checks.

Each inverted bitset has 384 words in the extended build. Threads
update disjoint slot bits with shared-memory atomics. They clear
obsolete memberships as well as setting new ones. Partial last words
are guarded. The two layouts intentionally use different resolutions.
The bitmap's 18 KiB shared index fits alongside the approximately
24 KiB queue and the other shared cavity scratch. The mask uses
about 48 KiB per mesh in global memory. All builds in the comparison
reserve the same maximum queue length.

### Supported experiment sizes

`TRX_EXTENDED` raises the private per-mesh limit from 512 to 1,023.
The ten-bit face encoding holds real site IDs 0–1,022 and reserves
1,023 for infinity. The existing 96-cell cavity cap, 12 slots per
site, recovery from the original input and 256-frame limit remain.
The [Python benchmark](../benchmarks/device/resident.py) reads
`resident_limit` from the chosen library, treating older libraries
as 512-site builds. Production T-Rux retains the original CPU API.
The [native timing control](../benchmarks/device/resident_cpu.rs)
accepts the larger benchmark frames without changing its constructor.

## Correctness and timing

The [comparison driver](../benchmarks/device/slabs.py) used all 40
combinations of two prepared input sources, ordinary and weighted
geometry, five batch sizes and two input precisions. The 5CNA and
8GLV chain QN [sampling method](resident_results.md#reproduction)
draws independent random subsets with NumPy seed 71832. Whole molecules
and neighboring trajectory frames remain separate workloads.
The available outputs are oriented tetrahedra and sorted hidden sites.

- Each CPU result was checked against SciPy Qhull Delaunay or the lower
  hull of the lifted weighted coordinates. Every device call checked
  the complete canonical cell set, positive orientations, frame order
  and hidden indices against the corresponding strict Rust result.
- Double and mixed used original and explicitly rounded input. Single
  used only binary32 input. The other routes widened those supplied
  binary32 values exactly for comparison. Mixed keeps original FP64
  inputs when supplied and uses FP64 orientation with FP32 power tests
  followed by FP64 retries when needed. In each input precision all
  1,540 double and mixed frames completed on device per pass. Only
  52 of 1,540 single frames did. The others used strict reconstruction
  in Rust. No timing recommendation follows for single.
- Six builds ran both one insertion launch and groups of 16 insertions.
  This includes an instrumented build for each index. The checks require
  identical failure masks, emitted cell counts and FP64 retries per
  frame. Both indices must preserve the unindexed sphere decisions.
  The audit scans every live cell, checks slot markers, confirms each
  index omission also passes the original exclusion test, and evaluates
  every sphere rejection with the query-first FP64 predicate. Any
  conflict or inconclusive sign fails the run. Across the two audit
  builds and two launch patterns this checked 16,395,954,672 skipped
  decisions, counting repeats. Frame outcomes also matched the prior
  [compact results](evidence/resident_exclusion.jsonl) up to 512 sites.
- The [boundary controls](../benchmarks/device/slab_controls.py)
  place sites on either side of bin cuts and directly on them. They
  exercise guard deactivation for out-of-range coordinates or weights,
  site disappearance under weighted insertion, flat seeds, duplicates,
  forced limits, near ties and exact ties. See the [control records](evidence/resident_slabs_controls.jsonl).
  In the first weighted cut case, site 35 was visible after 36 insertions
  and hidden after 37. Both wide routes finished all three such frames
  on device, including the remaining insertions after reuse. The two
  extreme-weight batches exercised host recovery in every frame.
  These tests supplement the [rational sphere checks](exclusion_results.md).
  They do not constitute a proof of the FP32 bounds.

[GPU measurements](evidence/resident_slabs.jsonl) use one host core,
one RTX 2080 Ti and an existing CUDA context. The four ordinary builds
ran four timed requests apiece for binary64 input, with 16-site steps.
A balanced order puts each build in each position once and varies its
predecessor. The diagnostic builds ran outside timing. Times include
input checks, packing, allocation, index setup and maintenance, launches,
transfers, synchronization, GPU memory release, output arrays and any
host reconstruction. Loading the libraries, imports, CPU and Qhull
reference preparation, comparison and process exit are outside the
timer. Each process's first compact FP64 call also recorded the cost
of CUDA initialization. It took 409–426 ms overall.

CPU uses the fastest matching median from one, two and four workers
over independent frames. A single frame uses one worker. The native
control includes worker setup, materialization and joins and checks
every returned buffer. [Current results](evidence/resident_slabs_cpu.jsonl)
on cores 14–17 and the [large-frame repeat](evidence/resident_slabs_repeat.jsonl)
on cores 10–13 have four samples each. Up to 512 sites the report
also considers the three earlier series in the [previous comparison](exclusion_results.md).
The [report](../benchmarks/device/slab_report.py) verifies input,
reference and native digests before combining records. All measurements
are specific to this shared host. CPU and GPU ran separately. Treat
small differences as inconclusive.

Compute Sanitizer 2023.2.2 completed the boundary controls with zero
memory or synchronization errors and no reported shared-memory races.
All three sanitized outputs matched the uninstrumented controls. The
initial race check exceeded a 115-second wall limit with automatic
worker selection on one core. The complete repeat used three checker
workers on four physical cores and took 156 seconds. Sanitizer runs are
separate from performance measurements.

## Reproduction

Start in a clean source copy with the [resident setup](resident_results.md#reproduction)
and rebuild the Rust control from this revision so it accepts 1,023 sites.
Use a fresh target for each Rust source tree. Keep the Python extension
fixed and record its path and native digest. The measured setup was
Ixtlilton, Python 3.14.10, NumPy 2.5.5, SciPy 1.18.1, rustc 1.100.0
and nvcc 12.9.86 with GCC 11.4. The commands below use the same scratch
directory `work`, prepared inputs `qn` and `cna`, a single authorized
host core `one` and four physical cores `four`. Expose one idle GPU by
full UUID and check availability and reservations before each job.

```bash
sha256sum --quiet -c devguide/evidence/slabs.sha256
python -m benchmarks.device.slab_report
mkdir "$work/final"
for variant in compact tag mask bitmap audit_mask audit_bitmap; do
    defs=(-DTRX_EXTENDED -DTRX_BALL -DTRX_QUEUE)
    case "$variant" in
        tag) defs+=(-DTRX_TAG) ;;
        mask|audit_mask) defs+=(-DTRX_MASK) ;;
        bitmap|audit_bitmap) defs+=(-DTRX_BITMAP) ;;
    esac
    if [[ "$variant" == audit_* ]]; then defs+=(-DTRX_AUDIT); fi
    /usr/local/cuda-12.9/bin/nvcc -std=c++17 "${defs[@]}" \
        -ccbin /opt/apps/gcc/11.4.0/bin/g++ \
        -Xcompiler "--sysroot=$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot" \
        -Xcompiler -fPIC -shared -arch=sm_75 -O3 --fmad=false --ftz=false \
        "$PWD/benchmarks/device/resident.cu" -o "$work/final/$variant.so"
done
sha256sum "$work"/final/*.so "$work/control"
```

Run each job separately. Preserve the JSON lines for each route,
metric and input. The offline report reads the checked-in evidence.
The diagnostic builds use global counters and require one host controller.

```bash
for input in "$qn" "$cna"; do
    for opt in "" "--weighted"; do
        taskset -c "$one" python -m benchmarks.device.slabs \
            --directory "$work/final" "$input" $opt
        taskset -c "$four" python -m benchmarks.device.slabs \
            --control "$work/control" "$input" $opt
    done
done
taskset -c "$one" python -m benchmarks.device.slab_controls "$work/final"
for tool in memcheck synccheck; do
    taskset -c "$one" compute-sanitizer --tool "$tool" --error-exitcode 97 \
        python -m benchmarks.device.slab_controls "$work/final"
done
taskset -c "$four" compute-sanitizer --tool racecheck --racecheck-num-workers 3 \
    --error-exitcode 97 python -m benchmarks.device.slab_controls "$work/final"
taskset -c "$four" python -m pytest --receptor=llm -o cache_dir="$work/pytest" tests benchmarks
```

The [process records](evidence/resident_slabs_resources.jsonl) use
seconds for wall time, KiB for sampled peak family RSS and counts for
threads. Jobs ran at reduced priority with explicit affinity and time,
host memory, thread and pressure limits. The largest timed device
buffers use about 41 MiB excluding CUDA context and tooling.
Retire temporary build trees and binaries after verification.
