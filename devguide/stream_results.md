# Fixed weights across frames and simultaneous CUDA insertions

16 December 2026 · Ixtlilton · exploratory source builds

## Choosing a route

For a stream, measure the time until the consumer can use one complete
result. For an existing chunk, measure the total time for all results
in order. Waiting to fill a chunk adds latency to a live simulation.
Both cases can reuse the same fixed weight vector and a bounded workspace.

For the tested live inputs, start with a single CPU core at 128 or
1,023 sites. Try the cooperative GPU with cached candidates at 7,232
or 36,193 sites. On weighted QN the median fell from 96.137 ms for
a fresh GPU request to 94.432 ms with retained buffers and 59.223 ms
with retained candidates. The first cached call took 94.99 ms, the
slowest subsequent call 60.51 ms. A producer emitting a full QN frame
every few milliseconds would outrun this implementation.

For chunks of 32 small frames, try independent GPU blocks. At 1,023
weighted sites the GPU used 0.734 ms per frame versus 1.135 ms for
four CPU workers. At 7,232 sites and a width of eight or 36,193 sites
and a width of four the four CPU workers won. Wider batches improved
GPU throughput. Width 24 on 5CNA merits repeated comparisons at that
same width. These measurements guide further trials and do not
define fixed dispatch thresholds.

These are private T-Rux construction experiments on prepared host arrays.
They return oriented tetrahedra and hidden site indices. They do not
measure trajectory reading, molecular preparation, exported neighbors,
downstream TopoMT or OpenCASTp analysis, a public GPU backend or a
CPU+GPU scheduler. All comparisons use the same requested outputs.

## Session contract

The [experimental session](../benchmarks/device/stream.py) accepts
ordinary sites with no weights or a vector of prepared power weights
of shape `(n_particles,)`. Keep the particle IDs in the same order.
Use a new session for a different selection, order, precision or set
of weights. The consumer owns unit conversion, particle identity and
periodic imaging decisions. An XYZ array alone cannot detect a reorder.

```python
from benchmarks.device.stream import Session

# Device libraries are built in the scratch directory below.
with Session(work / "final/b64.so", n, weights=w, reuse_candidates=True) as live:
    for xyz in reader:
        cells, hidden = live.update(xyz)  # (n, 3)
        consume(cells, hidden)

with Session(
    work / "final/one.so", n, frames=capacity, weights=w, reuse_candidates=True
) as batch:
    for xyz in chunks:
        for cells, hidden in batch.update(xyz):  # (k, n, 3)
            consume(cells, hidden)
```

Use C-contiguous, aligned NumPy positions. Both `mixed` (the default)
and `double` read binary64. `single` takes explicit binary32 inputs.
Weights match the input precision. The bounds are 4 to 40,000 sites,
1 to 256 frames and at most 262,144 sites across the allocated frames.
A shorter final chunk is valid. A three-dimensional array always returns
a list, including a one-frame tail. Cooperative builds take one frame.
The first four sites must allow the device seed or the host must recover.

[Initialization](../benchmarks/device/stream.cuh) takes a private host
snapshot for recovery, uploads weights once and replicates them in the
device point records. The allocation includes positions, cells, links,
search workspace and result staging. Each update transfers only packed
XYZ to the GPU and refreshes those three lanes. The caller can refill
its array after the synchronous call returns. Results own their data.
One session serializes updates. Use a context manager to release storage.
Opening a fresh request also repeats device validation and data packing,
so differences in latency cannot all be attributed to allocation.

The optional cache holds 32 prior-site indices per particle from the
first frame of a successful device update, using 64 bytes per particle
across the entire session. It is disabled by default. Each new frame
reranks these candidates with current positions and looks up current
incident cells. A fresh hash table checks for equal sites, including
signed zero. Hash collisions require an equality check on the original
coordinates. The full conflict search remains available when the
candidates miss. No previous tetrahedron, predicate sign or distance
is taken as valid. Each mesh is rebuilt. Long trajectories can degrade
candidate quality and the prototype has no automatic refresh policy.

## Live and batch measurements

The [input generator](../benchmarks/device/trajectory.py) takes a
reproducible sample or permutation of prepared 5CNA (7,232 sites)
and 8GLV chain QN (36,193 sites). The two smaller samples use 5CNA.
These are **synthetic displacements**, with independent normal steps
of standard deviation 0.005 in the original coordinate convention.
Ordinary inputs scale both positions and displacements by 0.1.
Weighted inputs keep the original scale and use `(radius + 1.4)²`
as a fixed vector. Frame zero is the original prepared geometry and
the last frame returns to it. Each series has three full chunks of
size B plus a one-frame tail, for 464 frames across eight series.

The CUDA runtime and module are warmed separately. Each live measurement
starts after a simulated reader has filled the same host buffer. Timers
include validation, packing, transfers, construction, recovery if needed,
result copying and hidden-site materialization. Geometry comparisons
follow timing and session close. The experiment reverses strategy
order for the weighted series. It has no real-time deadline guarantee.

All table values are milliseconds per frame. The live columns give
medians after the first frame. The CPU live column calls strict T-Rux
through Python on one core. Fresh requests build and release a workspace
each time. Session retains buffers and weights. Reuse also retains
candidate IDs. The batch columns give medians over the three full
chunks, divided by B. Native CPU batch controls execute the same
three chunks three times each with one, two and four independent
frame workers. They include worker creation and result construction
but exclude Python, process transport and verification. The inclusive column in each table
averages the reuse session over all frames, including opening,
the first update, any short tail and close.

### Live updates

| Sites | Geometry | CPU | Fresh | Session | Reuse | Inclusive |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | ordinary | 0.318 | 3.390 | 1.605 | 1.609 | 1.654 |
| 1023 | ordinary | 3.467 | 5.915 | 4.884 | 4.886 | 4.915 |
| 7232 | ordinary | 26.787 | 15.737 | 14.547 | 13.140 | 13.298 |
| 128 | weighted | 0.324 | 2.525 | 1.644 | 2.290 | 2.150 |
| 1023 | weighted | 3.332 | 5.967 | 5.045 | 5.030 | 5.364 |
| 7232 | weighted | 28.459 | 16.144 | 14.985 | 13.640 | 16.040 |
| 36193 | ordinary | 137.826 | 95.345 | 95.616 | 60.408 | 66.759 |
| 36193 | weighted | 141.064 | 96.137 | 94.432 | 59.223 | 62.263 |

### Complete chunks

| Sites | Geometry | B | CPU-1 | CPU-2 | CPU-4 | Fresh | Session | Reuse | Inclusive |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | ordinary | 32 | 0.323 | 0.220 | 0.112 | 0.119 | 0.093 | 0.086 | 0.118 |
| 1023 | ordinary | 32 | 3.176 | 2.202 | 1.145 | 0.879 | 0.775 | 0.746 | 0.921 |
| 7232 | ordinary | 8 | 25.371 | 13.510 | 7.712 | 18.198 | 17.753 | 16.588 | 20.701 |
| 128 | weighted | 32 | 0.427 | 0.226 | 0.120 | 0.116 | 0.088 | 0.090 | 0.120 |
| 1023 | weighted | 32 | 3.238 | 1.796 | 1.135 | 0.820 | 0.779 | 0.734 | 0.901 |
| 7232 | weighted | 8 | 25.777 | 14.554 | 9.092 | 18.296 | 17.718 | 16.399 | 20.646 |
| 36193 | ordinary | 4 | 140.521 | 76.044 | 45.533 | 209.426 | 206.936 | 170.143 | 219.665 |
| 36193 | weighted | 4 | 145.423 | 79.864 | 45.998 | 209.027 | 207.534 | 172.870 | 216.348 |

The [input and timing records](evidence/resident_trajectory.jsonl)
include first updates, per-call timings, statuses, device allocation
sizes and signatures. The [CPU controls](evidence/resident_trajectory_cpu.jsonl)
match the input and geometry digests. All six CUDA replays of each
series completed on device in mixed precision. The short sample
does not establish latency percentiles for a production simulation.

### Varying chunk width

The [width sweep](../benchmarks/device/chunk_width.py) seeds the cache
with frame zero and processes every remaining frame exactly once at
each width. Each entry gives frames per chunk × number of calls and
the average milliseconds per frame in parentheses. The largest widths
include only one or two calls. The [raw sweep](evidence/resident_widths.jsonl)
also records opening, the seed call, closing and allocation size.

| Sites | Geometry | Widths |
| --- | --- | --- |
| 128 | ordinary | 4 × 24 (0.658), 16 × 6 (0.194), 32 × 3 (0.115), 96 × 1 (0.070) |
| 1023 | ordinary | 4 × 24 (4.652), 16 × 6 (1.207), 32 × 3 (0.716), 96 × 1 (0.419) |
| 7232 | ordinary | 4 × 6 (30.005), 8 × 3 (16.492), 12 × 2 (11.596), 24 × 1 (6.877) |
| 128 | weighted | 4 × 24 (0.652), 16 × 6 (0.189), 32 × 3 (0.116), 96 × 1 (0.077) |
| 1023 | weighted | 4 × 24 (3.993), 16 × 6 (1.342), 32 × 3 (0.850), 96 × 1 (0.517) |
| 7232 | weighted | 4 × 6 (29.540), 8 × 3 (16.296), 12 × 2 (11.627), 24 × 1 (7.041) |
| 36193 | ordinary | 2 × 6 (322.590), 4 × 3 (173.753), 6 × 2 (121.048) |
| 36193 | weighted | 2 × 6 (321.753), 4 × 3 (173.931), 6 × 2 (121.160) |

### Reference checks

The strict CPU reference checks each frame. The comparison preserves
frame boundaries, all cell memberships, positive orientation and
hidden sites. Qhull is an independent control. On weighted QN at frame
index 9 the raw lifted hull disagreed. Translating the origin to the
first site restored agreement. The [integer certificate](../benchmarks/device/hint_reference.py)
also checked both disputed T-Rux cells against all other sites
(72,378 determinant tests) and identified an interior witness for
each of the three extra Qhull cells. The five zero-based indices are
5,968, 11,140, 15,982, 21,116 and 32,726 in prepared order.
This case is separate from the [previous binary32 disagreement](hints_results.md#a-discrepancy-in-qhull-on-weighted-qn).

## Concurrent insertion into a single mesh

The [cooperative constructor](../benchmarks/device/wave.cuh) builds a
serial prefix of up to 32 sites. Each block proposes a cavity against
the same snapshot. Earlier pending sites have priority. Proposals with
overlapping removed cells or adjacent cavities lose their bids and
retry later. Winners reserve new slots, edit their disjoint regions
and publish incident cells after a grid barrier. The device checks
every new cell against every other winner, including hidden sites and
exterior faces. Uncertain signs discard the device frame for strict
reconstruction. Inconsistent topology fails the experiment.

The following medians are milliseconds for one complete binary64 input
with fresh storage over five rotated trials. One uses one block for
the mesh. W8 and W32 use up to 8 or 32 blocks. B32 and B64 also use
conservative sphere bounds to exclude distant pairs. These are
comparisons among GPU constructors. They exclude CUDA startup.

| Sites | Geometry | Precision | One | W8 | W32 | B32 | B64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7232 | ordinary | double | 163.24 | 48.89 | 36.30 | 21.91 | 19.99 |
| 7232 | ordinary | mixed | 110.43 | 39.55 | 26.55 | 16.89 | 15.75 |
| 7232 | weighted | double | 163.33 | 48.83 | 36.27 | 23.07 | 21.12 |
| 7232 | weighted | mixed | 110.25 | 39.38 | 26.78 | 17.02 | 15.99 |
| 36193 | ordinary | double | 878.40 | 271.83 | 180.05 | 113.94 | 94.48 |
| 36193 | ordinary | mixed | 634.13 | 258.89 | 184.68 | 107.07 | 95.40 |
| 36193 | weighted | double | 888.60 | 274.32 | 181.79 | 117.81 | 97.86 |
| 36193 | weighted | mixed | 641.86 | 262.30 | 187.57 | 108.28 | 96.54 |

On weighted QN, B64 in mixed precision admitted 36,161 remaining
sites in 737 rounds with up to 64 in one round. Of 47,099 proposals,
7,482 lost on overlap and 3,456 on adjacency. Sphere bounds excluded
53,689,762 of 54,125,512 cross checks. Audit builds rechecked these
exclusions with the wider predicate. They also compare the complete
conflict set on every proposal through 2,048 sites, then at site
indices ending each group of 256 and the last site. Reciprocal links
are checked after each small round or at the end of larger launches.

The [static trials](evidence/resident_waves.jsonl) cover ordinary and
weighted 1,023-site samples and both whole inputs at original and
rounded precision. Double and mixed completed on device, including
launch cuts. Single recovered all these inputs on CPU from their
binary32 values. No single precision speedup is claimed.

The [earlier layouts](evidence/resident_wave_legacy.jsonl) also pass
the six ordinary and weighted precision combinations in
`resident_controls.check`. All four use `TRX_EXTENDED`. Basic uses
the original scan, Local adds `TRX_LOCAL`, Star adds `TRX_STAR` to
Local, and Wide adds `TRX_WIDE` to Star.

The [session controls](evidence/resident_wave_controls.jsonl) include
large position changes, overwritten weights and buffers, a repeated
frame, short chunks, close twice, update after close, signed-zero
duplicates, hidden sites, small exact checks and interrupted launches.
An initial assertion expected the late duplicate flag even when
the single filter had already requested strict recovery. The 131-site
test now distinguishes that path. A [45-site case](evidence/resident_wave_smoke.jsonl)
reaches the duplicate check in all three precisions after caching.
Compute Sanitizer 12.2 reported zero memory or synchronization errors
and zero shared-memory race hazards on this short weighted case with
One and B32. It does not establish freedom from global-memory races.
The [resource logs](evidence/resident_wave_resources.jsonl) retain
elapsed seconds, sampled family RSS in KiB, thread counts, the initial
assertion failure and its diagnostics.

## Next measurements

Use real trajectories with fixed particle order, including structural
changes and periodic boundary crossings. Record service time, queue
delay and peak memory independently. Compare refreshing the candidate
list periodically or when full scans increase. For large chunks,
test several cooperative groups running independent meshes in parallel.
For live streams, try two bounded buffers and explicit producer events
before accepting device-resident coordinates. Never overwrite an input
still in use. Revalidate complete results and exact recovery on every
route before exposing a consumer API.

## Reproduction

Start from the [resident setup](resident_results.md#reproduction).
Use a new scratch tree and Cargo target, build the Python extension and
native CPU control, and verify their digests. This run used Linux x86-64,
Python 3.14, CUDA 12.9, GCC 11.4 and one otherwise idle RTX 2080 Ti.
Set `CUDA_VISIBLE_DEVICES` to its full UUID. Recheck reservations and
load before each job. Use authorized CPU sets `one` and `four` and
prepared input paths `cna` and `qn`. The offline report uses tracked
measurements. Earlier source manifests belong to their own revisions.

```bash
sha256sum --quiet -c devguide/evidence/stream.sha256
python -m benchmarks.device.wave_report
mkdir "$work/final"
for variant in one w8 w32 b32 b64 audit_w8 audit_w32 audit_b32 audit_b64; do
    defs=(-DTRX_EXTENDED -DTRX_LOCAL -DTRX_STAR -DTRX_WIDE -DTRX_HINTS=32)
    if [[ $variant == audit_* ]]; then defs+=(-DTRX_AUDIT); fi
    mode=${variant#audit_}
    if [[ $mode != one ]]; then defs+=(-DTRX_WAVE=${mode:1}); fi
    if [[ $mode == b* ]]; then defs+=(-DTRX_WAVE_BALL); fi
    /usr/local/cuda-12.9/bin/nvcc -std=c++17 "${defs[@]}" \
        -ccbin /opt/apps/gcc/11.4.0/bin/g++ \
        -Xcompiler "--sysroot=$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot" \
        -Xcompiler -fPIC -shared -arch=sm_75 -O3 --fmad=false --ftz=false \
        "$PWD/benchmarks/device/resident.cu" -o "$work/final/$variant.so"
done
sha256sum "$work"/final/*.so "$work/control"
taskset -c "$one" python -m benchmarks.device.wave_controls "$work/final"
for tool in memcheck synccheck racecheck; do
    flags=()
    if [[ $tool == racecheck ]]; then flags+=(--racecheck-num-workers 3); fi
    taskset -c "$four" compute-sanitizer --tool "$tool" "${flags[@]}" \
        --error-exitcode 97 python -m benchmarks.device.wave_controls "$work/final" --smoke
done
for input in "$cna" "$qn"; do
    for kind in ordinary weighted; do
        flags=()
        if [[ $kind == weighted ]]; then flags+=(--weighted); fi
        args=("$work/final" "$input" "${flags[@]}")
        base="$work/$(basename "$input")-$kind.jsonl"
        taskset -c "$one" python -m benchmarks.device.waves "${args[@]}"
        taskset -c "$one" python -m benchmarks.device.trajectory "${args[@]}" > "$base"
        taskset -c "$one" python -m benchmarks.device.chunk_width "$work/final" "$input" "$base"
        taskset -c "$four" python -m benchmarks.device.trajectory "${args[@]}" --control "$work/control"
    done
done
taskset -c "$four" python -m pytest --receptor=llm -o cache_dir="$work/pytest" tests benchmarks
```
