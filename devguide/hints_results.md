# Preparing CUDA vertex candidates across queries

16 December 2026 · Ixtlilton · GeForce RTX 2080 Ti

**Keep CPU for single complete meshes.** The new wide CUDA
constructor completed all 36,193 sites in the prepared QN input.
With mixed arithmetic, preparing 32 candidate sites per insertion
in parallel reduced the weighted GPU median from 3,147.69 ms to
645.08 ms. A single CPU core took 139.11 ms. A single CUDA block
still handles all insertions of a mesh in sequence.

**For the 32 × 2,048 mixed batches, 8 candidates gave the lowest
GPU medians across both inputs and metrics.** They cut elapsed time
by 17.3–24.7% from the wide online baseline and achieved 1.16–1.22
times the throughput of the best matching CPU medians. In these
same batches the choice for double arithmetic depended on the input.
One candidate had the lowest medians on 5CNA and eight on QN.
The earlier narrow constructor remains competitive for 64 × 1,023.

These are private measurements with one GPU and one host controller.
Mixed describes numerical precision. Concurrent CPU+GPU construction
and automatic dispatch remain unqualified.

## Results

Warm batch medians in milliseconds for binary64 inputs and mixed
GPU arithmetic. CPU selects the fastest matching native median.
Star is the previous 1,023-site build. Wide retains its online
selection of up to 128 candidate sites with larger keys and buffers.
The last three columns use the same wide layout and a separate
candidate kernel. Dashes mark unsupported shapes. Run the
[offline report](../benchmarks/device/hint_report.py) for both
mixed and double precision tables.

| Input | Metric | Frames × sites | CPU | Star | Wide | 1 candidate | 8 candidates | 32 candidates |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA | Plain | 64 × 1,023 | 67.27 | 40.57 | 42.71 | 43.52 | 42.39 | 40.67 |
| 5CNA | Plain | 32 × 2,048 | 74.55 | — | 77.11 | 64.82 | 60.95 | 66.31 |
| 5CNA | Plain | 1 × 7,232 | 29.23 | — | 215.75 | 122.25 | 111.94 | 109.32 |
| 5CNA | Weighted | 64 × 1,023 | 71.56 | 40.27 | 42.06 | 42.23 | 40.01 | 39.59 |
| 5CNA | Weighted | 32 × 2,048 | 76.12 | — | 77.69 | 64.85 | 64.28 | 66.69 |
| 5CNA | Weighted | 1 × 7,232 | 28.00 | — | 215.09 | 122.54 | 112.03 | 109.31 |
| QN | Plain | 64 × 1,023 | 61.53 | 45.76 | 48.21 | 45.33 | 43.50 | 43.33 |
| QN | Plain | 32 × 2,048 | 76.00 | — | 86.39 | 68.64 | 65.43 | 71.94 |
| QN | Plain | 1 × 36,193 | 139.19 | — | 3120.02 | 706.29 | 654.56 | 637.53 |
| QN | Weighted | 64 × 1,023 | 72.97 | 45.75 | 47.65 | 45.67 | 42.92 | 42.45 |
| QN | Weighted | 32 × 2,048 | 76.72 | — | 86.21 | 68.33 | 64.93 | 71.66 |
| QN | Weighted | 1 × 36,193 | 139.11 | — | 3147.69 | 714.70 | 661.08 | 645.08 |

Fewer visited cells did not always save time. On plain 5CNA at
32 × 2,048, one candidate visited 2,862,182 cells and took 64.82 ms.
Eight candidates visited 3,073,955 cells and took 60.95 ms.
The timings include the cost of finding a first conflict, following
links, maintaining the mesh and producing outputs. Candidate counts
are experimental choices. The small margins between some layouts
on this shared host do not establish a dispatch threshold.

## How the experiment works

The [earlier local constructor](local_results.md) kept one block per
frame. During each insertion, its 128 threads scanned earlier sites
for duplicates. Each thread chose one nearby site and looked up an
incident cell. This serialized a growing amount of work within each
frame. **Coordinates and input order are fixed before construction.**
The vertex identifiers can therefore be prepared in advance. The
incident cell of a vertex can change on every edit.

The new [CUDA pass](../benchmarks/device/hints.cuh) assigns one warp
to each query across all frames. Each lane inspects one residue class
of earlier site numbers. It compares coordinate differences in input
precision and keeps a candidate ranked by approximate squared distance
and then by site number. Warp reductions give 1, 8 or 32 candidates
per query. These are minima over disjoint groups. They need not be
the globally closest 8 or 32 points. A coincidence in any lane marks
the query for strict reconstruction. The distance key can round,
underflow or overflow without deciding a geometric sign.

At insertion the [CUDA constructor](../benchmarks/device/local.cuh)
resolves each site through its current incident cell. It verifies that
the site is still present. A miss triggers a search over the nearest
candidate vertex's incident cells, then an exhaustive scan if needed.
The power and orientation filters, cavity expansion and strict Rust
recovery still use the supplied input bits. The prefix scan is still
quadratic. Its concurrency and scheduling changed.

### Larger meshes

- The wider build uses 16-bit site numbers with 65,535 reserved
  for infinity. Three numbers and orientation fit in a 64-bit face
  key. A separate vote using insertion number and face fills an
  entire 64-bit word. The winning cell index now has a separate
  32-bit slot, so meshes with over 65,535 cells preserve their links.
- The first full QN trial hit a capacity guard with the original
  limits of 96 removed and 170 new cells. The wide layout now admits
  cavities up to 384 cells and cones up to 341 new cells. Each cone
  generates at most 1,023 side proposals for 1,024 buckets. A miss
  in the bounded vertex search can still fall back to a full scan.
  Capacity failure still discards the frame before host reconstruction.
- The benchmark accepts at most 40,000 sites per frame, matching
  the Rust recovery limit, and 262,144 sites per request in at most
  256 frames. These are guards. The largest successful full input
  here had 36,193 sites. Private builds retaining the earlier
  512-site and 1,023-site limits remain available. The public
  extension and its dispatch are unchanged.
- At 12 slots per site with FP64 input and 32 candidates, the
  construction allocation is 732 bytes per site plus a 20-byte
  frame header and one four-byte total per request. At 64 × 1,023
  this is about 45.7 MiB excluding the CUDA context and tools. The
  32 packed candidates alone take 256 bytes per site. The next
  experiment can separate the cost of these reads and writes from
  the cost of selecting candidates.

## A discrepancy in Qhull on weighted QN

The [reference check](../benchmarks/device/hint_reference.py) compares
the strict Rust result with SciPy Qhull Delaunay for unweighted
points and the lower hull of the lifted coordinates for weighted
points. The raw comparison disagreed on one complete input. With
explicitly rounded binary32 coordinates and weights, widened exactly
to binary64, Qhull returned 241,080 cells for weighted QN. Rust
returned 241,078. Translating the coordinates by the first point
before lifting made Qhull agree with Rust. Translation preserves
the exact regular triangulation, but agreement after a change of
origin alone does not settle a discrepancy.

For the disputed cells the checker scales all represented coordinates
and weights to integers using a common power-of-two denominator.
It orients each cell exactly and expands the five-row lifted
determinant along the query row. This reuses four fixed vertices
while testing the remaining sites.

- The four cells unique to Rust passed all 144,756 empty power
  sphere tests against the other 36,189 sites per cell.
- Each of the six cells unique to the original Qhull output had a
  site strictly inside its power sphere. A second, full integer
  determinant confirmed each witness. The [record](evidence/resident_hints.jsonl)
  stores the four accepted cells and the six rejected cells with
  their witness indices in the binary32 weighted QN row.
- This finding is specific to the recorded lifted input. A failure
  to match the centered reference, a disputed flat cell or a tie
  during the exact check stops the comparison.

The effect of changing the input itself is separate. In unweighted
QN the binary64 and binary32 inputs produced 245,351 and 245,356 cells,
respectively. Always compare like input bits. Mixed uses FP64
orientation and FP32 power tests with FP64 retries. Single uses
binary32 input with its own strict reference. No double input is
implicitly rounded to run single.

## Measurement and coverage

The [driver](../benchmarks/device/hint_bench.py) used 5CNA and the
8GLV QN chain with the [previous sampling and weight rules](slabs_results.md#correctness-and-timing).
It used 64 independent 1,023-site subsets, 32 independent 2,048-site
subsets and one all-site permutation of each prepared input, with
NumPy seed 71832. The complete inputs contain 7,232 and 36,193 distinct
positions. Neither all-site case preserves file order or represents a
correlated trajectory. Construction starts at prepared arrays and
returns oriented simplices and sorted hidden indices. Molecular
preparation and downstream analyses are outside these timings.

- **Numerical coverage.** For each source, metric and shape, the
  [device records](evidence/resident_hints.jsonl) include binary64
  input in double and mixed, plus binary32 input in single, double
  and mixed. Wider filters receive an exact widening of binary32
  input. Every request checks the full canonical cell set, orientation,
  frame boundaries and hidden sites against the matching Rust reference.
  The reference has a separate Qhull check as described above.
- **Internal checks.** Each timed build first ran without an
  intermediate launch cut. A separate diagnostic build resumed with
  128-site cuts. For all meshes through 2,048 sites it rechecked every
  completed conflict search against all live cells with FP64 filters
  and checked reciprocal face links after every edit. For larger
  meshes it inspected every 256th insertion by prefix length and the
  last insertion, covering 29 prefixes in 5CNA and 142 in QN. It also
  verified seed links. These counts cover sampled searches on large
  inputs. The earlier 1,023-site build used ordinary launches at both
  cuts and retained the [previous exhaustive checks](local_results.md).
- **Consistency.** Within each route the per-frame statuses, finite
  counts and numerical retries must match across launch patterns and
  timed repetitions. On the old shape the wide online route must
  match the earlier cell visits, conflict counts and retries. Across
  different candidate counts the visited cells and retry counts can
  change. Double and mixed must agree on each route's audited traversal.
- **Measurement.** Only original binary64 inputs were timed. Warm
  GPU calls used one host core and a CUDA block per frame in the
  insertion phase. Candidate preparation, allocation, input checks,
  transfers, launches, index setup, host recovery if needed, output
  construction, synchronization and GPU memory release were inside
  the timer. Verification and diagnostic scans were outside. Each
  build occupied each timing position once over four rounds, or five
  rounds for the 1,023-site comparison. Tiny differences on this
  shared machine should be treated as inconclusive.
- **CPU controls.** The [native Rust reader](../benchmarks/device/resident_cpu.rs)
  accepts the same site limit as the strict reference. It checks every
  returned buffer and includes worker setup, materialization and joins.
  One mesh uses one CPU core. Independent subsets use one, two and
  four workers. The [first CPU pass](evidence/resident_hints_cpu.jsonl)
  used cores 14–17 while core 12 ran untimed GPU validation on the
  binary32 QN input. An [isolated repeat](evidence/resident_hints_repeat.jsonl)
  used cores 10–13 with the GPU experiment stopped. The report keeps
  the strongest matching CPU median, including earlier controls at
  1,023 sites after verifying native, input and output digests.
- **Interrupted run.** The initial combined unweighted QN job reached
  the 235-second wall limit during binary32 validation. The complete
  binary64 row had already passed all checks. The driver gained a
  precision selector and the binary32 validation ran separately.
  Both weighted QN runs used the separate invocations. The measured
  kernels, compiled libraries and validation logic stayed fixed.

## Recovery controls

For each input precision, each wide layout completed all 388 frames
on the device in double and mixed arithmetic. **Single completed
0 of 388 frames** on the device in this large-mesh matrix. Every
single result required strict CPU recovery from the represented
binary32 data. Small single-precision controls did complete on CUDA.
Single is therefore a validation mode here without a performance claim.

The [dedicated controls](evidence/resident_hints_controls.jsonl)
exercise ties, flat cells, capacity guards, hidden insertions,
removal of visible vertices and large coordinates and weights.
They also construct 1,025-site frames with both sites 1,023 and
1,024 visible. Duplicating site 1,023 at the end of each such frame
must flag a duplicate with no partial output in double and mixed.

An early control expected the narrow and wide builds to recover
the same frames. In two weighted stress cases the earlier build
exhausted its capacity for all six frames. Larger buffers let the
wide builds finish all six on the GPU with the same output as the
strict reference. The final test now requires the capacity flag
on the old route and device completion on the new routes in double
and mixed. This change only affects the stress controls. The resource
records identify the Python drivers used during measurement and
validation. The CUDA and native binaries remained the same.

Compute Sanitizer 2023.2.2 reported zero memory and synchronization
errors on the recovery controls. Racecheck reported no shared memory
hazards on a [smaller weighted test](evidence/resident_hints_smoke.jsonl)
with two 21-site meshes, hidden insertion and a launch cut in each
precision. All three instrumented outputs matched the corresponding
ordinary runs. The sanitizer scope excludes the full benchmark inputs.

## Reproduction

Start from the [resident setup](resident_results.md#reproduction) in
a clean checkout. Use a fresh Cargo target for each source tree.
Build and identify the Python extension and compile the native CPU
control from this revision. The measured setup used Ixtlilton,
Linux x86-64, the MolI development environment with Python 3.14,
CUDA 12.9, GCC 11.4 and an RTX 2080 Ti. Use scratch in `work`,
the prepared inputs `qn` and `cna`, and authorized CPU sets
`one` and `four`. Set `CUDA_VISIBLE_DEVICES` to the full UUID
of a single available GPU and recheck reservations and load before
each job.

```bash
sha256sum --quiet -c devguide/evidence/hints.sha256
python -m benchmarks.device.hint_report
mkdir "$work/final"
for variant in star wide h1 h8 h32 audit_wide audit_h1 audit_h8 audit_h32; do
    defs=(-DTRX_EXTENDED -DTRX_LOCAL -DTRX_STAR)
    if [[ $variant != star ]]; then defs+=(-DTRX_WIDE); fi
    if [[ $variant == audit_* ]]; then defs+=(-DTRX_AUDIT); fi
    mode=${variant#audit_}
    if [[ $mode == h* ]]; then defs+=(-DTRX_HINTS=${mode#h}); fi
    /usr/local/cuda-12.9/bin/nvcc -std=c++17 "${defs[@]}" \
        -ccbin /opt/apps/gcc/11.4.0/bin/g++ \
        -Xcompiler "--sysroot=$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot" \
        -Xcompiler -fPIC -shared -arch=sm_75 -O3 --fmad=false --ftz=false \
        "$PWD/benchmarks/device/resident.cu" -o "$work/final/$variant.so"
done
sha256sum "$work"/final/*.so "$work/control"
```

Run separately and preserve each JSON record. The whole QN runs
are split by input precision to keep each job bounded. The offline
report reads the tracked series. To check new measurements supply
the GPU and both CPU record lists to `hint_report.check`.

```bash
for input in "$cna" "$qn"; do
    for opt in "" "--weighted"; do
        for shape in "" "--whole"; do
            taskset -c "$four" python -m benchmarks.device.hint_bench \
                --control "$work/control" "$input" $opt $shape
            if [[ $input == "$qn" && $shape == --whole ]]; then
                for bits in 64 32; do
                    taskset -c "$one" python -m benchmarks.device.hint_bench \
                        --directory "$work/final" "$input" $opt $shape --bits "$bits"
                done
            else
                taskset -c "$one" python -m benchmarks.device.hint_bench \
                    --directory "$work/final" "$input" $opt $shape
            fi
        done
    done
done
taskset -c "$one" python -m benchmarks.device.hint_controls "$work/final"
taskset -c "$one" python -m benchmarks.device.hint_controls "$work/final" --smoke
for tool in memcheck synccheck; do
    taskset -c "$one" compute-sanitizer --tool "$tool" --error-exitcode 97 \
        python -m benchmarks.device.hint_controls "$work/final"
done
taskset -c "$four" compute-sanitizer --tool racecheck --racecheck-num-workers 3 \
    --error-exitcode 97 python -m benchmarks.device.hint_controls "$work/final" --smoke
taskset -c "$four" python -m pytest --receptor=llm -o cache_dir="$work/pytest" tests benchmarks
```

The [resource logs](evidence/resident_hints_resources.jsonl) give
elapsed seconds, sampled peak family RSS in KiB and thread counts.
They include the interrupted combined run. Retire the scratch builds
and temporary copies after verification.
