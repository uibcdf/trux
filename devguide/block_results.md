# Block-local visit marks for cooperative CUDA construction

16 December 2026 · Ixtlilton · GeForce RTX 2080 Ti · CUDA 12.9

A fixed-weight session for one 8GLV chain QN frame in mixed precision
now reserves **20.30 MiB** on device, down from **232.36 MiB**.
The 5CNA session went from 46.43 to 4.06 MiB. That saves **91.3%**
of the requested device allocation on these two examples. The same
change saved **5.14%** in median paired time for complete, independent
calls. The experimental CUDA path keeps the insertion order, predicate
filters and CPU recovery rules of its [128-block reference](late_results.md).

## Complete calls

Each arrow compares the reference with the candidate in milliseconds.
Each row includes ten pairs in the [first run](evidence/resident_block.jsonl)
and ten in the [repeat](evidence/resident_block_repeat.jsonl). We
alternated which build ran first and reversed both the input order
and the starting build in the second series. Times are medians.
Saving is the median of `100 × (1 − candidate / reference)` over
the 20 pairs. The candidate won 70 of 80 pairs in the first series
and all 80 in the repeat. The host was shared and its load varied.

| Input | Geometry | Arithmetic | Rounds | First, ms | Reverse, ms | Saving | Wins |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA | ordinary | double | 169 | 10.29 → 9.79 | 13.81 → 13.19 | 4.86% | 20/20 |
| 5CNA | ordinary | mixed | 169 | 8.70 → 8.28 | 11.56 → 11.03 | 4.53% | 20/20 |
| 5CNA | weighted | double | 170 | 15.92 → 14.31 | 13.95 → 13.28 | 4.33% | 17/20 |
| 5CNA | weighted | mixed | 170 | 12.01 → 11.61 | 11.46 → 11.03 | 3.66% | 19/20 |
| 8GLV QN | ordinary | double | 418 | 51.20 → 49.65 | 42.99 → 40.30 | 5.84% | 17/20 |
| 8GLV QN | ordinary | mixed | 418 | 48.61 → 46.59 | 39.70 → 37.35 | 5.25% | 19/20 |
| 8GLV QN | weighted | double | 416 | 43.07 → 40.56 | 42.90 → 40.44 | 5.37% | 18/20 |
| 8GLV QN | weighted | mixed | 416 | 39.28 → 36.92 | 48.49 → 46.57 | 6.33% | 20/20 |

The [same prepared inputs](whole_results.md#time-to-usable-cells)
contain 7,232 and 36,193 sites in a fixed permutation. One host thread
handles one GPU. Each call starts with binary64 host arrays and
includes validation, allocation, packing, transfers, construction,
any recovery, synchronization, release and materialization of oriented
cells and hidden IDs in NumPy. The timer excludes input preparation,
initial CUDA startup, warmup and external checks.

## Resident frames

The [first comparison](evidence/resident_block_grid.jsonl) ran three
variants six times each in rotating order. The dense reference stores
one mark per cell per worker. The separate variant holds visit marks
and face keys in two different shared tables. The selected variant
reuses their storage. The [repeat](evidence/resident_block_updates.jsonl)
ran just the reference and selected variant ten times each in
alternating order, beginning with the candidate and reversing the
order of the structures.

| Input | Frames | Device MiB, dense → reused | First ms/frame, dense | Separate | Reused | Repeat ms/frame, dense → reused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA | 1 | 46.43 → 4.06 | 10.27 | 9.67 | 9.86 | 12.21 → 12.18 |
| 5CNA | 2 | 92.86 → 8.11 | 6.52 | 6.89 | 5.94 | 6.43 → 6.42 |
| 8GLV QN | 1 | 232.36 → 20.30 | 37.57 | 35.34 | 35.47 | 37.50 → 35.41 |
| 8GLV QN | 2 | 464.73 → 40.59 | 26.09 | 31.46 | 24.49 | 25.82 → 24.32 |

These measurements use mixed arithmetic with one fixed weight vector,
no pinned buffers and no candidate cache. Each [update](../benchmarks/device/block_sessions.py)
returns a complete host result. The table shows the median warm update
divided by the number of frames. The records also give opening, first
update and closing times separately. Sizes are the bytes requested by
the session's CUDA allocations, excluding the CUDA context, runtime,
shared memory on the multiprocessors and host arrays.

Both frames use the same coordinates to isolate scheduling and storage.
The two-frame QN case shows why reusing the tables matters. Separate
tables slowed the update even though they saved the same device bytes.
On 5CNA the second series showed little difference in update time.
These repeated inputs give no estimate of throughput for a real
trajectory or the best chunk size.

## How the table fits

The [previous CUDA constructor](late_results.md) allocated a 32-bit
mark per potential cell per worker. With `n` sites, capacity `12n` and
`w` worker slots, that accounts for `48 × n × w` bytes per resident
frame. The private `TRX_BLOCK_MARKS` variant removes that allocation
and its initialization. Both versions keep the same 64-block election
through site 4,096 and up to 128 blocks afterwards in double and mixed.
Single keeps 64 blocks. There are no changes to the CPU or hybrid
implementations, public dispatch or arithmetic filters.

Each proposal now uses a [shared table](../benchmarks/device/block_marks.cuh)
of 2,048 four-byte words. Each occupied word contains the full cell
index plus one and two flags. Zero denotes an empty slot. A thread
inserts a key by atomic compare-and-swap. A collision with a different
key continues probing. Only the first visit evaluates the predicate.
A later visit may add the cell to the frontier around the nearest
vertex once. A conflict bit set by atomic OR survives competing visits.
The proposal starts with a cleared table. The vote after initialization
is a block barrier. No epoch or per-frame table contents survive reuse.

The bound uses reciprocal links and the same connected conflict region
as the [certificate proof](ridge_results.md#why-one-boundary-check-covers-the-other-winners).
For a connected set of `k` expanded cells with at most `d` links each,
at least `2(k − 1)` link ends stay in the set. The expanded set and
its immediate neighbors therefore contain at most `(d − 1)k + 2` cells.

- Eight initial hints can visit 32 cells.
- A search around one vertex crosses three faces per cell and expands
  at most 384 cells. It reaches at most 770 distinct cells including
  the last frontier. A frontier beyond the expansion limit ends this search.
- A successful conflict search removes at most 384 cells. It crosses
  four faces per cell, giving at most 1,154 distinct cells. Together
  these bounds give 1,956 entries. All probes are bounded even if the
  input violates the connectivity premise. An exhausted table sets
  the overflow flag and rejects the entire frame.

When the seed search misses, a [full scan](../benchmarks/device/local.cuh)
assigns each remaining index to one lane. This phase reads the table
without inserting new marks. A successful scan has tested every live
cell. After the scan barrier the lanes publish just the conflicts, at
most 384. Every other live cell now has a tested non-conflicting sign.
Any uncertain sign or storage failure exits through the existing
recovery path before using that inference.

The visit table and the table used to pair new faces each require
8 KiB. Their lifetimes are separated by the last block vote in the
proposal. The selected build overlays them in a union. In the late
mixed kernel, `cuobjdump --dump-resource-usage` reported 12,660
bytes of static shared memory for the reference, 20,852 with separate
tables and 12,660 after reuse. The cooperative launch continues to
query the device for the allowed number of simultaneous blocks.

## Controls

- The first [complete-mesh series](evidence/resident_block.jsonl)
  includes binary64 inputs and explicitly rounded binary32 inputs.
  Every build matches the [previous records](evidence/resident_late.jsonl)
  on input and geometry digests, finite counts, hidden IDs, positive
  orientation, schedules, sampled searches, retries and recovery,
  including launch cuts of 257 sites. Double and mixed completed
  all meshes on device. Single needed strict CPU recovery on all four
  rounded inputs. The known uncentered Qhull discrepancy for rounded
  weighted QN still has the same centered comparison and integer witnesses.
- Instrumented builds independently checked all 884,631,372 logical
  pairs of new cells and other winners per build across double and
  mixed, both geometries, both input widths and both structures.
  These checks are outside the timed region.
- The [forced scans](evidence/resident_block_scan.jsonl) insert eight
  hidden sites immediately before a visible query. The last hidden
  query and the visible query each visited all 3,246 active cells.
  They found zero and eleven conflicts respectively. Strict T-Rux CPU
  and Qhull agreed on every prefix tested. The dense and shared builds
  also agreed on the counters and the output of each query.
- [Session checks](evidence/resident_block_sessions.jsonl) cover five
  synthetic frames with 4,233 sites including a repeated frame, all
  arithmetic modes, ordinary and fixed-weight meshes, live calls and
  chunks, optional candidate reuse and zero, one or two pinned buffers.
  The [workspace model](../benchmarks/device/block_report.py) matches
  every recorded allocation. [Tail checks](evidence/resident_block_tail.jsonl)
  cover partial grids, independent failure of the middle frame and
  capacity exhaustion after the initial election. [Small controls](evidence/resident_block_controls.jsonl)
  and [short launches](evidence/resident_block_smoke.jsonl) preserve
  previous recovery.
- The [standalone probe](../benchmarks/device/block_probe.cu) sends
  128 keys to the same initial slot, races to expand a single cell,
  overwrites the face storage, fills all 2,048 entries with high
  indices and checks a rejected insertion. Compute Sanitizer 12.2.2
  reported zero memory and synchronization errors and zero shared
  memory race hazards for this probe and the [reduced launch](evidence/resident_block_short.jsonl)
  with three weighted frames of 162 sites and an election cutoff of 33.
  This sanitizer coverage is limited to these two tests.

## Reproduction

Run from the root with the matching T-Rux extension, NumPy and SciPy.
For the previous larger grid manifest use its revision `4a62c1c`.

```bash
sha256sum --check --quiet devguide/evidence/block.sha256
python -m benchmarks.device.block_report
python -m pytest benchmarks/device/test_block.py
```

For a new run, use the [build setup](whole_results.md#reproduction)
through the `common` array with a fresh Cargo target, set `cna` and `qn`
as in that guide and define the [measure_mesh function](elect_results.md#reproduction).
Select one free device by UUID and adjust CPU 14 in all commands.
The [patch](evidence/separate_marks.patch) reconstructs the separate
tables in a scratch copy of the CUDA source.

```bash
base=(-DTRX_PACKED_HINTS=4 -DTRX_FIXED_PEER -DTRX_NEIGHBORS
      -DTRX_RIDGE -DTRX_WAVE=64 -DTRX_HINTS=8 -DTRX_LATE_WAVE=128)
device="$PWD/benchmarks/device"
mkdir -p "$work/separate/benchmarks/device"
cp "$device/"{*.cuh,power.h,resident.cu} "$work/separate/benchmarks/device/"
patch -d "$work/separate" -p1 < devguide/evidence/separate_marks.patch
for name in w128 overlay block audit_w128 audit_overlay short; do
    src="$device/resident.cu"
    flags=()
    if [[ "$name" == audit_* ]]; then flags+=(-DTRX_AUDIT); fi
    if [[ "$name" != *w128 ]]; then flags+=(-DTRX_BLOCK_MARKS); fi
    if [[ "$name" == block ]]; then src="$work/separate/benchmarks/device/resident.cu"; fi
    cutoff=4096
    if [[ "$name" == short ]]; then cutoff=33; fi
    "${nvcc[@]}" "${common[@]}" "${base[@]}" "${flags[@]}" \
        -DTRX_ELECT_UNTIL="$cutoff" "$src" -o "$work/cuda/$name.so"
done
executable=()
for arg in "${nvcc[@]}"; do
    if [[ "$arg" != -shared ]]; then executable+=("$arg"); fi
done
"${executable[@]}" "${common[@]}" "${base[@]}" -DTRX_BLOCK_MARKS \
    -DTRX_ELECT_UNTIL=4096 "$device/block_probe.cu" -o "$work/cuda/block_probe"
sha256sum "$work/import/trux/"*.py "$work/import/trux/"*.so "$work/cuda/"* > "$work/binaries.sha256"
sha256sum --check --quiet "$work/binaries.sha256"
for name in w128 block overlay; do
    /opt/apps/cuda/12.2.2/bin/cuobjdump --dump-resource-usage "$work/cuda/$name.so"
done
for f in "$cna" "$qn"; do
    taskset -c 14 python -m benchmarks.device.block_sessions "$work/cuda" "$f" \
        --builds w128 block overlay --repeats 2
done > "$work/grid.jsonl"
for f in "$cna" "$qn"; do
    for g in ordinary weighted; do
        measure_mesh "$f" "$g" --bits 64 32 --audit --builds w128 overlay --repeats 5
    done
done > "$work/block.jsonl"
for f in "$qn" "$cna"; do
    for g in weighted ordinary; do
        measure_mesh "$f" "$g" --bits 64 --builds overlay w128 --repeats 5
    done
done > "$work/repeat.jsonl"
for f in "$qn" "$cna"; do
    taskset -c 14 python -m benchmarks.device.block_sessions "$work/cuda" "$f" \
        --builds overlay w128 --repeats 5
done > "$work/updates.jsonl"
taskset -c 14 python -m benchmarks.device.elect_sessions "$work/cuda" \
    --sites 4233 --builds w128 overlay > "$work/sessions.jsonl"
taskset -c 14 python -m benchmarks.device.block_controls "$work/cuda" > "$work/scan.jsonl"
taskset -c 14 python -m benchmarks.device.late_controls "$work/cuda" \
    --builds w128 overlay > "$work/tail.jsonl"
taskset -c 14 python -m benchmarks.device.whole_controls "$work/cuda" \
    --build overlay > "$work/controls.jsonl"
taskset -c 14 python -m benchmarks.device.whole_controls "$work/cuda" \
    --build overlay --smoke > "$work/smoke.jsonl"
taskset -c 14 python -m benchmarks.device.late_controls "$work/cuda" --smoke > "$work/short.jsonl"
taskset -c 14 "$work/cuda/block_probe"
for tool in memcheck synccheck racecheck; do
    run=(taskset -c 14 /opt/apps/cuda/12.2.2/bin/compute-sanitizer --tool "$tool" --error-exitcode 1)
    "${run[@]}" "$work/cuda/block_probe"
    "${run[@]}" python -m benchmarks.device.late_controls "$work/cuda" --smoke
done
python - "$work" <<'PY'
import json
import sys
from pathlib import Path
from benchmarks.device.block_report import BUILDS, check, check_grid, report_grid, summary
def read(name):
    return [json.loads(s) for s in (Path(sys.argv[1]) / name).read_text().splitlines()]
data, repeat = read("block.jsonl"), read("repeat.jsonl")
screen, timed = read("grid.jsonl"), read("updates.jsonl")
check(data, repeat, read("sessions.jsonl"))
check_grid(data, screen, timed)
summary(data, repeat, BUILDS)
report_grid(screen, timed)
PY
```
