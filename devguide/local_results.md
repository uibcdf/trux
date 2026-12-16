# Local cavity traversal on CUDA

16 December 2026 · Ixtlilton · GeForce RTX 2080 Ti

**Use the vertex star experiment as the next large-batch candidate.**
For 64 independent meshes of 1,023 sites, warm mixed-precision calls
took 39.91–41.94 ms. That is a 16.9–20.3% reduction relative to the
tagged scan in the same runs, or 1.60–1.86 times the throughput of
the strongest matching CPU medians. Double precision reduced elapsed
time by 16.2–22.1% against the double tagged scan. At 512 sites the
differences in mixed precision were small. Retain the tagged scan as
a control and use CPU for isolated small requests.

These are private benchmarks on one GPU with a single host controller.
Mixed refers to numerical precision. Concurrent CPU+GPU construction,
a public GPU route and dispatch thresholds remain open.

## Results

Each time is a median in milliseconds per batch. This table uses
binary64 input and mixed arithmetic on CUDA. Tag is the
[delayed vertex scan](slabs_results.md). Local maintains face links
and searches from hints. Star adds a second search through cells
incident to the nearest candidate vertex. The last columns show the
fraction of all active cells tested by Star and the number of insertions
requiring an exhaustive scan. The
[offline report](../benchmarks/device/local_report.py) also prints
the double-precision table.

| Input | Metric | Frames × sites | CPU | Tag | Local | Star | Visited | Scans |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA | Plain | 1 × 128 | 0.44 | 2.49 | 2.74 | 2.76 | 21.21% | 0 |
| 5CNA | Plain | 128 × 32 | 2.58 | 5.40 | 5.27 | 5.27 | 41.92% | 0 |
| 5CNA | Plain | 128 × 128 | 15.40 | 10.50 | 10.66 | 10.88 | 21.28% | 0 |
| 5CNA | Plain | 64 × 512 | 46.81 | 22.61 | 33.02 | 22.19 | 7.94% | 0 |
| 5CNA | Plain | 64 × 1023 | 67.27 | 50.49 | 101.24 | 41.94 | 4.20% | 0 |
| 5CNA | Weighted | 1 × 128 | 0.43 | 3.06 | 3.34 | 3.37 | 21.16% | 0 |
| 5CNA | Weighted | 128 × 32 | 2.75 | 3.68 | 3.61 | 3.56 | 41.92% | 0 |
| 5CNA | Weighted | 128 × 128 | 16.10 | 9.52 | 9.78 | 9.24 | 21.27% | 0 |
| 5CNA | Weighted | 64 × 512 | 34.55 | 17.86 | 25.40 | 17.14 | 7.95% | 0 |
| 5CNA | Weighted | 64 × 1023 | 71.56 | 50.05 | 91.42 | 39.91 | 4.21% | 0 |
| QN | Plain | 1 × 128 | 0.43 | 2.60 | 3.11 | 3.03 | 21.24% | 0 |
| QN | Plain | 128 × 32 | 2.79 | 4.12 | 4.04 | 4.08 | 41.71% | 0 |
| QN | Plain | 128 × 128 | 15.20 | 10.30 | 11.63 | 10.47 | 21.12% | 0 |
| QN | Plain | 64 × 512 | 53.27 | 20.37 | 36.54 | 20.19 | 7.98% | 0 |
| QN | Plain | 64 × 1023 | 72.77 | 50.02 | 117.32 | 41.26 | 4.22% | 0 |
| QN | Weighted | 1 × 128 | 0.45 | 2.68 | 3.19 | 3.11 | 21.20% | 0 |
| QN | Weighted | 128 × 32 | 2.83 | 4.03 | 4.08 | 3.96 | 41.72% | 0 |
| QN | Weighted | 128 × 128 | 16.39 | 10.42 | 11.60 | 10.59 | 21.12% | 0 |
| QN | Weighted | 64 × 512 | 45.80 | 25.27 | 46.66 | 24.96 | 7.98% | 0 |
| QN | Weighted | 64 × 1023 | 77.30 | 51.40 | 116.45 | 41.55 | 4.22% | 0 |

**Finding a first conflict determined performance.** Across the
20 binary64 batches in one mixed pass the initial hints missed
95,547 of 469,232 insertions. Falling back immediately to testing the
remaining cells cost 91–117 ms per large batch. Searching the nearest
vertex star first resolved all those misses in these inputs. The
number of tested live cells fell from 261,628,649 to 57,443,386 out
of 1,077,322,454. Both searches found the same 7,889,809 conflicting
cells. These counts refer to Local and Star. Tag uses mostly cheap
sphere tests, so the visit ratio cannot predict its timing.

In the 64 × 1,023 weighted QN case the extra search avoided 13,324
scans. All three routes produced the same 412,692 finite tetrahedra.
Future work should measure how many initial hints to evaluate before
searching the star, then retest the memory and index limits on larger
meshes. No universal cutoff follows from two input sources.

## What changed

The [constructor](../benchmarks/device/resident.cu) still assigns one
128-thread CUDA block per independent mesh. The two new builds use the
same [local search](../benchmarks/device/local.cuh). A cell stores four
reciprocal face links in a separate array. Each link contains a cell
index and the opposite face slot on its neighbor. The initial mesh
contains one finite cell and four exterior cells with a common vertex
at infinity.

1. Each lane reuses the duplicate check to select a nearby earlier
   site. Its hint identifies a recently constructed incident cell.
   A key combining the insertion number and the sorted face makes the
   selection independent of allocation order. Check membership again
   because a formerly visible site may have disappeared.
2. Test these cells with the existing orientation and power filters.
   In the basic local build a miss leads directly to a full search.
   The star build first selects the closest of the lane candidates by
   approximate distance. It follows faces containing this vertex to
   search its incident cells, known as its star. The distance only
   selects a starting point. A miss, a stale hint or an exhausted star
   queue still leads to a scan of the remaining cells. A site can only
   be declared hidden after this exhaustive search.
3. Expand from the first set of conflicts through all four faces of each
   conflicting cell. Per-slot marks encode the insertion number,
   membership in the star traversal and the conflict decision. This
   permits concurrent visits without repeating a predicate. The method
   relies on connectivity of the conflict region in a nondegenerate
   triangulation. Diagnostic builds check that assumption at every
   completed search.
4. Retain the links on the other side of the cavity boundary, reuse
   removed slots, and build a cone from the reversed boundary faces.
   Pair its new sides by their shared edge and opposite orientation.
   Remap the surviving neighbors and invalidate unused slots. The links,
   marks and hints persist across kernel launches. Packing the final
   oriented cells reuses the workspace.

The experiment reserves 12 slots per site and supports 4–1,023 sites
per frame. Site 1,023 is reserved for infinity. A cavity can contain
96 cells. A cone can contain 170 new cells so at most 510 side
proposals enter the 512-bucket table. An exhausted cell, cone or cavity
budget, coincident coordinates or an undecided predicate discard the
frame and invoke strict Rust reconstruction from the original input.
A topology error fails the comparison. The timed search still checks
all prior sites for coincidence. A lower fraction of visited cells
does not establish linear complexity.

## Evidence and scope

The [measurement driver](../benchmarks/device/local.py) uses the
[same prepared subsets](slabs_results.md#correctness-and-timing) of
5CNA and 8GLV chain QN, seed 71832, two metrics, five shapes and
two input precisions. These are independent subsets. There are no
whole-molecule or correlated trajectory results in this comparison.

- For every input, the strict Rust reference was checked against
  SciPy Qhull Delaunay or the lower hull of lifted weighted points.
  Every device run checked the complete canonical cell set, frame
  boundaries, positive orientations and sorted hidden indices.
  Internal reciprocal links are not exported as client outputs.
- The two diagnostic builds check all live links for opposite orientation,
  reciprocity and matching vertices after initialization and every edit.
  For every completed cavity search they test all live cells, including
  the exterior, with the FP64 filters on the supplied bits. An
  inconclusive reference or a different conflict decision fails the
  comparison. This scan shares the predicate implementation. Independent
  checks include the CPU geometry, Qhull and integer determinants on
  small controls. These tests alone cannot certify all degenerate inputs.
- Each [batch record](evidence/resident_local.jsonl) contains the
  input, output and build digests. Both one launch and 16-site cuts
  reproduced each route's per-frame failure flags, finite counts and
  mixed retries. The diagnostic visit counts matched across cuts.
  Counts are per pass and include completed searches before a later
  failure. The number of visited cells includes exterior cells and
  excludes dead slots. Tag scans use a different rejection test.
- Double and mixed use FP64 input or exact widening of explicitly
  rounded binary32 values. Mixed uses FP64 orientation and an FP32
  power filter with FP64 retries. Single requires binary32 input
  and has a separate reference for the supplied bits. No binary64
  input was silently narrowed to run single.
- For each input precision all 1,540 frames completed on the GPU
  in both double and mixed. In single precision only 50 of 1,540
  completed on device with either new search, versus 52 with Tag.
  The remaining frames used strict CPU recovery. Single remains
  a correctness control without a device speed claim.
- [Recovery controls](evidence/resident_local_controls.jsonl) cover
  ties, coplanarity, duplicates, insufficient capacity, newly hidden
  sites, removal of a previously visible site and large coordinates
  or weights. The high-weight and removal batches used CPU recovery.
  In the separate weighted cuts case all three frames completed on
  device in double and mixed, with two hidden insertions. Every
  small-case output or rejection matched the strict reference.
- Compute Sanitizer 2023.2.2 reported zero errors in memcheck and
  synccheck on the recovery controls. Racecheck reported zero shared
  memory hazards on a [smaller batch](evidence/resident_local_smoke.jsonl)
  of two weighted 21-site meshes in all three precisions, including
  a hidden insertion across a launch cut. These instrumented outputs
  matched the corresponding uninstrumented runs. Racecheck coverage
  is limited to that batch.

## Timing boundaries

The timed runs used a warm CUDA context, one host core and six
permutations of the three builds at 16-site launch cuts. Each sample
includes preparation, allocation, index construction and updates,
transfers, synchronization, device memory release, array construction,
hidden-site discovery and any host recovery. Digest verification
and the two diagnostic builds ran outside the timer. Timings cover
only original binary64 inputs. The initial Tag call with context
startup took 404–421 ms for a single 128-site frame in the four
processes.

The [CPU controls](slabs_results.md#correctness-and-timing) were
reused from the earlier benchmark series. The Rust constructor did
not change. The report checks the extension digest, input digest,
geometry digest and counts against those records and selects the best
matching median for one, two or four workers, or one for a single
frame. CPU and GPU timings come from separate runs on a shared
machine. Small differences should be treated as inconclusive.

## Reproduction

Use the [resident setup](resident_results.md#reproduction) with a
fresh Rust build target for this source tree. Record the loaded
extension path and native digest. The recorded setup used Linux x86-64,
Python 3.14, CUDA 12.9, GCC 11.4 and one RTX 2080 Ti. Select a single
idle GPU by full UUID. Recheck availability and reservations before
each job. Use task-owned scratch in `work`, the same two inputs
`qn` and `cna`, and authorized CPU sets `one` and `four`.

```bash
sha256sum --quiet -c devguide/evidence/local.sha256
python -m benchmarks.device.local_report
mkdir "$work/final"
for variant in tag local star audit_local audit_star; do
    defs=(-DTRX_EXTENDED)
    case "$variant" in
        tag) defs+=(-DTRX_BALL -DTRX_QUEUE -DTRX_TAG) ;;
        local|audit_local) defs+=(-DTRX_LOCAL) ;;
        star|audit_star) defs+=(-DTRX_LOCAL -DTRX_STAR) ;;
    esac
    if [[ "$variant" == audit_* ]]; then defs+=(-DTRX_AUDIT); fi
    /usr/local/cuda-12.9/bin/nvcc -std=c++17 "${defs[@]}" \
        -ccbin /opt/apps/gcc/11.4.0/bin/g++ \
        -Xcompiler "--sysroot=$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot" \
        -Xcompiler -fPIC -shared -arch=sm_75 -O3 --fmad=false --ftz=false \
        "$PWD/benchmarks/device/resident.cu" -o "$work/final/$variant.so"
done
sha256sum "$work"/final/*.so
```

Keep a single controller for the diagnostic counters. Execute these
jobs separately and save the JSON lines and sanitizer summaries.

```bash
for input in "$qn" "$cna"; do
    for opt in "" "--weighted"; do
        taskset -c "$one" python -m benchmarks.device.local \
            --directory "$work/final" "$input" $opt
    done
done
taskset -c "$one" python -m benchmarks.device.local_controls "$work/final"
taskset -c "$one" python -m benchmarks.device.local_controls "$work/final" --smoke
for tool in memcheck synccheck; do
    taskset -c "$one" compute-sanitizer --tool "$tool" --error-exitcode 97 \
        python -m benchmarks.device.local_controls "$work/final"
done
taskset -c "$four" compute-sanitizer --tool racecheck --racecheck-num-workers 3 \
    --error-exitcode 97 python -m benchmarks.device.local_controls "$work/final" --smoke
taskset -c "$four" python -m pytest --receptor=llm -o cache_dir="$work/pytest" tests benchmarks
```

The [process records](evidence/resident_local_resources.jsonl) give
wall time in seconds and sampled peak family RSS in KiB and thread
counts. Jobs used reduced priority with CPU affinity, memory, pressure
and time limits. At 64 × 1,023 with FP64 input the local construction
allocation takes about 29.5 MiB, excluding CUDA context and tools.
Retire the scratch copies and binaries after verification.
