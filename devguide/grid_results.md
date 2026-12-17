# Cooperative construction across trajectory frames

16 December 2026 · Ixtlilton · private CUDA experiment

## Result

For these synthetic trajectories with fixed weights, try four blocks per mesh at
128 or 1,023 sites, 16 at 7,232 and 32 at 36,193. Both ordinary
and weighted inputs selected the same widths. The best width
depends on batch size, device capacity and geometry. These are
starting points for further measurement.

Two pinned slots had the lowest median on all eight series.
With four weighted QN frames per group and 32 blocks per mesh,
they reduced the cost from 32.209 to 26.777 ms per frame.
The GPU can construct the next group while the host receives and
materializes earlier cells. The improvement includes that host overlap.

These are throughput measurements on prepared arrays. A live producer
with one frame still uses the [individual update](stream_results.md#live-updates).
An average cost per frame in a batch does not predict how soon the
first frame is available. The prototype returns all results together.
No TopoMT or OpenCASTp integration, public dispatch, GPU-resident input
or CPU+GPU geometry scheduler is implied.

## Using the experiment

Open a [session](../benchmarks/device/stream.py) for a fixed particle
ordering, weight vector, device and precision. The host supplies C-contiguous
XYZ arrays. `update` accepts a single frame or a group up to the requested
capacity. `sequence` takes a three-dimensional array, splits it into
groups up to that capacity and returns a list of independent pairs
of oriented tetrahedra and hidden indices in input order. The final
group may be short. The caller must keep input arrays stable until
the call returns. Bound the length of the caller's chunks as well,
since the list of returned arrays grows with the length of the sequence.

```python
from benchmarks.device.stream import Session

with Session(
    work / "final/b16.so",
    n,
    weights=w,
    frames=8,
    reuse_candidates=True,
    buffers=2,
) as session:
    for xyz in chunks:
        for cells, hidden in session.sequence(xyz):
            consume(cells, hidden)
```

Set `weights=None` for ordinary sites. Omit `buffers` for synchronous
transfers. One pinned buffer isolates staging overhead. Two allow
overlap. With candidate reuse enabled, the first group runs directly
until its first frame succeeds on the GPU. A separate `update(xyz0)`
can prime the cache. The weights are uploaded once and the candidate
IDs are shared by every group. Meshes and distances are rebuilt on
each frame. See the [input contract](stream_results.md#session-contract)
for precision and size limits. The one-frame restriction for cooperative
builds in that earlier study has been lifted here.

## Which width to use

Each column in the search gives milliseconds per frame in a warm
sequence. One uses one independent block per frame. B4 through B64
use up to 4 through 64 concurrent insertion blocks per frame.
The two passes run in opposite orders. Both keep the same first
frame, candidate policy, group size B and binary64 inputs. The
smallest median selects a layout for the independent transfer trials.

| Sites | Geometry | B | One | B4 | B8 | B16 | B32 | B64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | ordinary | 32 | 0.104 | 0.099 | 0.135 | 0.198 | 0.365 | 0.740 |
| 1023 | ordinary | 32 | 0.745 | 0.531 | 0.643 | 0.775 | 1.243 | 2.631 |
| 7232 | ordinary | 8 | 16.608 | 8.613 | 5.722 | 4.499 | 5.368 | 7.013 |
| 128 | weighted | 32 | 0.104 | 0.094 | 0.135 | 0.198 | 0.371 | 0.749 |
| 1023 | weighted | 32 | 0.841 | 0.531 | 0.624 | 0.759 | 1.259 | 2.447 |
| 7232 | weighted | 8 | 16.670 | 8.778 | 5.787 | 4.585 | 5.580 | 7.361 |
| 36193 | ordinary | 4 | 174.110 | 82.904 | 53.495 | 37.443 | 31.845 | 42.749 |
| 36193 | weighted | 4 | 174.786 | 83.708 | 53.253 | 38.090 | 31.884 | 41.758 |

The next table reports medians of three complete sequences per
configuration in milliseconds per frame. Direct, P1 and P2 denote
synchronous updates, one pinned slot and two pinned slots. The order
rotates on each pass. The inclusive P2 column also counts opening
the session, processing the first frame, and closing, averaged across
all frames. The CUDA runtime and each module were warmed separately.

| Sites | Geometry | B | Layout | CPU-1 | CPU-2 | CPU-4 | Direct | P1 | P2 | Inclusive |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | ordinary | 32 | b4 | 0.424 | 0.217 | 0.214 | 0.088 | 0.085 | 0.062 | 0.113 |
| 1023 | ordinary | 32 | b4 | 3.664 | 1.967 | 1.468 | 0.657 | 0.649 | 0.509 | 0.731 |
| 7232 | ordinary | 8 | b16 | 30.369 | 15.503 | 12.228 | 4.394 | 4.365 | 3.577 | 5.024 |
| 128 | weighted | 32 | b4 | 0.361 | 0.395 | 0.190 | 0.083 | 0.083 | 0.060 | 0.105 |
| 1023 | weighted | 32 | b4 | 3.861 | 1.929 | 1.540 | 0.668 | 0.595 | 0.511 | 0.738 |
| 7232 | weighted | 8 | b16 | 31.367 | 16.005 | 13.295 | 4.546 | 4.619 | 3.652 | 5.088 |
| 36193 | ordinary | 4 | b32 | 173.225 | 91.679 | 74.338 | 31.112 | 32.115 | 26.472 | 38.798 |
| 36193 | weighted | 4 | b32 | 175.837 | 92.791 | 73.055 | 32.209 | 33.253 | 26.777 | 39.441 |

The [GPU measurements](evidence/resident_grid.jsonl) include validation,
packing, transfers, construction, hidden-site materialization and
owning output copies. The [native CPU comparison](evidence/resident_grid_cpu.jsonl)
uses one, two and four workers. Each run processes the same frames
after the seed in one call. It includes worker creation and output construction,
excluding Python, process transport and checking. The number of workers
counts CPU threads constructing meshes. GPU trials use one host core.
Machine load increased during the final GPU job and the CPU controls.
The [resource samples](evidence/resident_grid_resources.jsonl) include
the system CPU pressure average over ten seconds. The CPU controls
and the GPU search ran at different times. Avoid interpreting the
ratio as an isolated hardware speedup. Retain the [earlier CPU results](stream_results.md#complete-chunks)
as an additional reference with smaller work units. These runs
measure service time. Copy-engine overlap was not profiled separately.

## Scheduling and memory

In the [CUDA kernel](../benchmarks/device/wave.cuh), a grid row
owns one frame and its columns propose insertions. The prefix kernel
builds the first 32 sites of each mesh. Every row has its own links,
candidates, marks, claims and site slots. Each launch uses the resident
block limit for the current kernel, precision and device, splitting
groups into successive grids as needed. No row crosses grids in the
same round. Each completed or failed row retires once and still
participates in every grid barrier until the last row retires.
The longest running row can therefore limit a grid.

Each [transfer slot](../benchmarks/device/buffers.cuh) owns pinned host
memory, device staging, a nonblocking copy stream and two events.
Its packed input area becomes the output area after XYZ has been consumed.
The [ordered compute stream](../benchmarks/device/stream.cuh) waits for
input arrival before refreshing positions and snapshots the result header
before reusing the common workspace. The host can submit another group
before waiting for that header. It downloads only completed cells.
The receiver copies these into owned arrays before giving the slot
back. Failed queued operations drain outstanding transfers and close
the session. A new session can then be opened.

Per slot, reserve 192 × B × n bytes on the device and the same amount
plus 20 × B + 4 bytes in pinned host memory. These bounds use the
12-cells-per-site capacity. The compute workspace is shared.
For weighted QN the selected layout with two slots reserved
368.4 MiB on the device and 53.0 MiB of pinned host memory.
Runtime context, allocator overhead, input arrays and returned arrays
are additional. Avoid pinning the entire trajectory.

## Verification

All [eight sequences](evidence/resident_trajectory.jsonl) use the
[earlier synthetic motion](stream_results.md#live-and-batch-measurements)
on 5CNA and QN, with and without fixed weights. The first frame seeds
the cache. Three subsequent groups contain the remaining frames.
The final frame returns to the starting positions. All runs check
the original input and native digests. Every timed trial compares
the oriented results, hidden indices and frame boundaries with the
strict CPU reference after closing the session. That reference
includes [independent Qhull and integer checks](stream_results.md#reference-checks).
Any recovery fails the timed experiment. The search and rotated trials
use mixed predicate arithmetic. An additional double trial covers
the selected layout with two buffers.

The [control matrix](evidence/resident_grid_controls.jsonl) has
504 cases across seven builds including a diagnostic B16, ordinary
and weighted sites, single, double and mixed precision, three transfer
choices, caching on or off and two launch cuts. It exercises a flat
seed among valid neighbors, overwritten slots, independent arrays,
partial groups and recovery. The diagnostic build additionally
checks partitioning across 64 frames of 53 sites. A duplicate triggers
a strict error with another group pending. The test verifies closure.

The first single-precision cut test exposed a spurious topology flag.
When the last proposal requested strict recovery, the round admitted
zero sites. The no-progress check now adds a topology error only when
no preceding failure explains the empty round. A separate diagnostic
loader failure required passing the library path to the counter reader.
The [run log](evidence/resident_grid_resources.jsonl) retains both
failed attempts. Measurements in the tables use the rebuilt binaries.
Compute Sanitizer reported zero memory and synchronization errors
and zero shared-memory race hazards on the [short weighted test](evidence/resident_grid_smoke.jsonl)
in all three precisions. This coverage does not exclude global-memory
races. Single precision can require strict reconstruction from the
original binary32 values. Its controls establish correctness here,
without a claim of GPU-only execution.

## Reproduction

Follow the [source build instructions](resident_results.md#reproduction)
with fresh Cargo targets, a verified Python extension and native
`control` executable in scratch. Use the same prepared `cna` and `qn`
files, the full UUID of one available GPU in `CUDA_VISIBLE_DEVICES`
and authorized CPU sets `one` and `four`. Run jobs separately and
recheck load and reservations. This experiment used Python 3.14,
Linux x86-64, CUDA 12.9, GCC 11.4, an RTX 2080 Ti and Compute Sanitizer
12.2. The offline report reads tracked records from this revision.
Previous manifests belong to their respective revisions.

```bash
sha256sum --quiet -c devguide/evidence/grid.sha256
python -m benchmarks.device.grid_report
mkdir "$work/final"
for variant in b16 audit_b16 b4 b8 b32 b64 one; do
    defs=(-DTRX_EXTENDED -DTRX_LOCAL -DTRX_STAR -DTRX_WIDE -DTRX_HINTS=32)
    if [[ $variant == audit_* ]]; then defs+=(-DTRX_AUDIT); fi
    mode=${variant#audit_}
    if [[ $mode != one ]]; then defs+=(-DTRX_WAVE=${mode:1} -DTRX_WAVE_BALL); fi
    /usr/local/cuda-12.9/bin/nvcc -std=c++17 "${defs[@]}" \
        -ccbin /opt/apps/gcc/11.4.0/bin/g++ \
        -Xcompiler "--sysroot=$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot" \
        -Xcompiler -fPIC -shared -arch=sm_75 -O3 --fmad=false --ftz=false \
        "$PWD/benchmarks/device/resident.cu" -o "$work/final/$variant.so"
done
sha256sum "$work"/final/*.so "$work/control"
taskset -c "$one" python -m benchmarks.device.grid_controls "$work/final"
for tool in memcheck synccheck racecheck; do
    flags=()
    if [[ $tool == racecheck ]]; then flags+=(--racecheck-num-workers 3); fi
    taskset -c "$four" compute-sanitizer --tool "$tool" "${flags[@]}" \
        --error-exitcode 97 python -m benchmarks.device.grid_controls "$work/final" --smoke
done
for input in "$cna" "$qn"; do
    for kind in ordinary weighted; do
        flags=()
        if [[ $kind == weighted ]]; then flags+=(--weighted); fi
        taskset -c "$one" python -m benchmarks.device.grid "$work/final" "$input" "${flags[@]}"
        taskset -c "$four" python -m benchmarks.device.grid_cpu "$input" --control "$work/control" "${flags[@]}"
    done
done
taskset -c "$four" python -m pytest --receptor=llm -o cache_dir="$work/pytest" tests benchmarks
```
