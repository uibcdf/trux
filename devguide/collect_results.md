# Serving individual frames and chunks in one hybrid session

17 December 2026 · Ixtlilton · Xeon E5-2630 v4 · RTX 2080 Ti · CUDA 12.9

## Decision

The new hybrid route completed **31 of 32 sessions faster** than
the previous hybrid route. It reduced the median paired time for
individual updates on 8GLV QN by **19.77% without weights** and
**16.64% with fixed weights**. Both versions serve a single frame
entirely through the GPU constructor. The improvement comes from
the wider grid and a faster host copy of completed cells.

On QN the new hybrid route also beat the GPU with the same fast
copy in all 16 complete sessions. On 5CNA the paired advantage
over the optimized GPU stayed within 1% in either direction.
Prefer GPU-only service for that workload when other processes
could use the extra cores. Retain both options for further testing.

## Complete sessions

The [runner](../benchmarks/device/collect_bench.py) compares four
routes with identical coordinates, optional fixed weights, input order,
mixed GPU arithmetic and strict CPU arithmetic. Each session processes
one seed and 19 calls without pauses for independent comparisons.
We check every mesh after close. Measurements start with prepared arrays and
a warm CUDA runtime. They include session creation, snapshots of
weights, GPU memory allocation, seed, scheduling, CPU work, transfers,
synchronization, validation, NumPy outputs and close.

| Route | CUDA constructor | Copy and hidden IDs | CPU geometry |
| --- | --- | --- | --- |
| Previous | Up to 128 blocks | NumPy | Up to three workers |
| Wide | Up to 256 blocks | NumPy | Up to three workers |
| Fused | Up to 256 blocks | One host pass | Up to three workers |
| GPU | Up to 256 blocks | One host pass | None during timed calls |

The [earlier scheduler](sustain_results.md) chooses the CPU suffix on
all three hybrid routes. One service thread handles the GPU, including
the copy to owned NumPy arrays. A single arriving frame takes the
direct GPU path in all four cases. Assignments to CPU geometry workers
start only on long calls. The [wider grid](span_results.md) also
searches one additional layer of neighbors before a full scan. The
128-block and 256-block variants share the existing five-block budget
per streaming multiprocessor when processing multiple frames.

The [records](evidence/resident_collect.jsonl) contain two rotations of
four orders, reversing each order in the second rotation. Each route
occupies each position twice. Tables show medians in ms over eight
sessions per route. The final columns compare Fused with the named
route in the same order. Each reports the median of
`100 × (1 − fused / comparison)` and the count of positive savings.
Taking the ratio of the separate time medians can yield another value.

| Input | Previous | Wide | Fused | GPU | vs Previous | vs Wide | vs GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | 692.04 | 709.11 | 640.39 | 660.92 | +6.65% (8/8) | +6.66% (8/8) | +0.75% (6/8) |
| 5CNA weighted | 711.99 | 732.73 | 668.71 | 655.30 | +7.15% (7/8) | +8.16% (8/8) | -0.17% (4/8) |
| 8GLV QN ordinary | 1520.25 | 1472.87 | 1363.57 | 1452.18 | +10.05% (8/8) | +7.68% (8/8) | +6.14% (8/8) |
| 8GLV QN weighted | 1538.75 | 1512.77 | 1377.47 | 1454.11 | +10.68% (8/8) | +9.14% (8/8) | +5.56% (8/8) |

## Single frames

The [hybrid session](../benchmarks/device/hybrid.py) now accepts
`session.update(xyz)` with shape `(sites, 3)` between calls to
`session.sequence(chunk)` with shape `(frames, sites, 3)`. The existing
`prime` operation delegates to the same single-frame path. An update
returns owned arrays for the cells and hidden indices. It neither
waits for more frames nor changes the chunk cost estimates.

There are six single-frame calls before the first chunk and six
after the last. Each uses synchronous transfers. The statistic for
each session is the median time to receive one result across these
12 calls, excluding the initial seed. It measures service latency
with coordinates already present on the host. Interarrival delays,
producer work and waiting in a queue are outside the measurement.

| Input | Previous | Wide | Fused | GPU | vs Previous | vs Wide | vs GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | 7.62 | 7.61 | 6.85 | 6.86 | +9.17% (7/8) | +8.95% (7/8) | -1.54% (3/8) |
| 5CNA weighted | 7.84 | 7.78 | 7.66 | 7.01 | +9.39% (6/8) | +7.95% (5/8) | -0.82% (3/8) |
| 8GLV QN ordinary | 30.54 | 27.51 | 24.68 | 24.60 | +19.77% (8/8) | +10.29% (8/8) | -1.02% (3/8) |
| 8GLV QN weighted | 30.61 | 27.38 | 24.79 | 24.38 | +16.64% (8/8) | +10.91% (8/8) | -3.72% (3/8) |

## Chunk throughput

The first three chunks contain 2, `b` and `2b − 1` frames, with
`b = 9` for 5CNA and `b = 3` for 8GLV QN. Two pinned transfer
slots share one GPU workspace. Each entry is time per frame, computed
by dividing the sum of those three call durations by their total
frame count within each session. These calls precede CPU calibration.

| Input | Previous | Wide | Fused | GPU | vs Previous | vs Wide | vs GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | 2.82 | 3.03 | 2.72 | 2.34 | +6.91% (5/8) | +14.94% (5/8) | -14.67% (1/8) |
| 5CNA weighted | 3.01 | 3.12 | 2.97 | 2.31 | +5.55% (6/8) | +8.28% (5/8) | -15.38% (1/8) |
| 8GLV QN ordinary | 17.33 | 18.06 | 15.96 | 15.16 | +9.42% (8/8) | +12.72% (7/8) | -4.78% (2/8) |
| 8GLV QN weighted | 17.14 | 18.25 | 15.68 | 15.33 | +7.17% (8/8) | +13.58% (8/8) | -1.63% (3/8) |

The next four chunks contain `8b`, `8b − 2`, `8b − 1` and `8b`
frames. This exercises full groups and partial tails. The same
statistic now covers 285 frames per 5CNA session or 93 per QN session.
A chunk returns all its output together. Time per frame here measures
throughput. The first result is available only when the call returns.

| Input | Previous | Wide | Fused | GPU | vs Previous | vs Wide | vs GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | 1.70 | 1.71 | 1.58 | 1.66 | +7.44% (7/8) | +8.28% (8/8) | +5.24% (8/8) |
| 5CNA weighted | 1.72 | 1.79 | 1.62 | 1.67 | +7.89% (7/8) | +8.45% (8/8) | +4.55% (7/8) |
| 8GLV QN ordinary | 9.70 | 9.64 | 8.99 | 10.04 | +6.77% (8/8) | +6.79% (8/8) | +10.43% (8/8) |
| 8GLV QN weighted | 9.99 | 9.88 | 9.20 | 10.04 | +8.89% (8/8) | +8.06% (8/8) | +8.42% (8/8) |

The counts below cover the four large calls in all eight sessions
per route. Each pair of columns shows total frames assigned to CPU
workers and the number of calls with both CPU and GPU work. Overlap
means that host worker intervals intersect the device service window.
The trace cannot locate individual GPU instructions within that window.

| Input | Previous frames | Calls | Wide frames | Calls | Fused frames | Calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | 261 | 32/32 | 260 | 32/32 | 234 | 29/32 |
| 5CNA weighted | 261 | 32/32 | 264 | 32/32 | 180 | 23/32 |
| 8GLV QN ordinary | 96 | 32/32 | 96 | 32/32 | 96 | 32/32 |
| 8GLV QN weighted | 87 | 29/32 | 96 | 32/32 | 96 | 32/32 |

For large QN chunks all 64 calls on the new hybrid route assigned
three frames to the CPU. This reduced time per frame by 8.42–10.43%
against the GPU with the same copy operation. The narrow margin for
5CNA over a complete session includes slower short calls. Those
precede the first CPU assignment, so their cost cannot be attributed
to concurrent host geometry. Even with fixed geometry the observed
service times and resulting CPU splits can change between runs.

## Returning owned cells

[The existing decoder](../benchmarks/device/resident.py) validates
the frame metadata and all output ranges before collecting any row.
Its default path copies the finite tetrahedra, checks their vertex
bounds and marks the sites in use with NumPy indexing. The optional
[host operation](../benchmarks/device/collect.cpp) checks the index,
copies it to the output and marks the vertex in one loop. This
removes two reductions over the full cell array and a separate
indexed assignment. It still scans the much smaller site mask for
missing IDs. The [Python wrapper](../benchmarks/device/collect.py)
requires aligned, contiguous, native int32 cells and supplies fresh
output arrays. It discards both on any invalid index.

The helper executes on the existing GPU service thread. It needs one
byte per site for the mask, as in the previous path. It adds no
transfer, device allocation or geometry worker. Strict reconstruction
of a failed GPU frame bypasses it. Both variants use the same Rust
extension. The CUDA builds use the same source as the earlier grid
study. The two freshly compiled binaries have new digests, so both
baselines were measured again in these rotations.

## Correctness and scope

- The [offline checks](../benchmarks/device/collect_report.py)
  replay every CPU assignment using only previous calls, and verify
  program identities, call order, timing sums, status, allocations
  and ordered geometry digests. Each session rebuilds every mesh,
  retaining all outputs until validation after close.
- The [motion references](chunk_results.md#correctness-and-limits)
  use synthetic displacements of two structures. Each path reverses
  at both ends. The reference includes the independent integer check
  on weighted QN. Checks cover positive orientation, vertex bounds,
  each tetrahedron with multiplicity and every hidden site. The
  128 timed sessions produced 28,288 meshes including seeds. All
  completed without recovery.
- The [108 controls](evidence/resident_collect_controls.jsonl)
  cover ordinary and weighted meshes, single, double and mixed,
  one to three CPU workers, zero to two pinned slots, caching off
  and on, duplicate input and forced recovery. Recovery never
  contributes to the speed estimates.
- [Six writable-buffer controls](evidence/resident_collect_updates.jsonl)
  reuse one array for five individual updates around a 15-frame chunk
  of 8,705 sites. The test overwrites the input on each return.
  The caller also overwrites its weight array after opening the
  session. Two CPU workers process the last two frames of the
  chunk. Results survive close and match the earlier CPU and Qhull
  controls. Single precision required strict recovery for the GPU
  frames in these tests. Double and mixed completed on device.
- [Sampled process resources](evidence/resident_collect_resources.jsonl)
  include verification, with a peak of 1,020.9 MiB RSS. Runs used one
  free GPU and at most four physical CPU cores with a time limit
  of 175 seconds per process. The monitor sampled available RAM,
  system pressure, process-family RSS and thread count. Admission
  checks are point-in-time observations on a shared machine. CPU
  affinity and allocation patterns differ between GPU
  and hybrid service, even on short calls without a worker assignment.
- The optional path is confined to the benchmark tree. The CPU
  package and consumer APIs are unchanged. Test more structures,
  actual integration or trajectory readers, different devices and
  full consumer outputs before choosing default behavior.

The Ixtlilton manual validation profile (`45231302`) and resource
policies of MolI (`6e3b1de7`) and MolSysSuite (`185ab7b0`) informed
these focused runs. Hash prefixes are SHA-256. Before each GPU
process we checked for Slurm jobs and reservations, and for other
users of the selected GPU. The process monitor (`7fd64e49`) sampled
every 0.3 seconds with stop limits of 3,400 MiB RSS, 64 threads and
28 GiB minimum available RAM. CPU affinity limited each process to at
most four cores. No exclusive node reservation was made.

## Reproduction

From the repository root, with the local T-Rux extension, NumPy,
SciPy and the test environment, the tables can be checked offline.
The optional host copy tests use a C++17 compiler. For the historical
`span.sha256` manifest use revision `4a023d9`.

```bash
sha256sum --quiet -c devguide/evidence/collect.sha256
python -m benchmarks.device.collect_report
python -m pytest --receptor=llm benchmarks/device/test_{collect,resident,stream,hybrid,balance,sustain,span}.py
```

For new measurements follow the [isolated build setup](whole_results.md#reproduction)
through the definition of `common`, using a fresh scratch directory
and Cargo target. Use the current revision. Set `cna` and `qn` to
the prepared inputs listed there. This run used the same toolchain
for the CPU extension and CUDA as the [single-mesh study](span_results.md#reproduction).
The host operation used GCC 15.2.0. The input references check the
Rust binary digest. Keep new measurements separate from the archived
records.

```bash
base=(-DTRX_PACKED_HINTS=4 -DTRX_FIXED_PEER -DTRX_NEIGHBORS -DTRX_RIDGE
      -DTRX_WAVE=64 -DTRX_HINTS=8 -DTRX_ELECT_UNTIL=4096)
for build in w128 s256; do
    flags=(-DTRX_LATE_WAVE="${build:1}" -DTRX_BLOCK_MARKS -DTRX_BATCH_BLOCKS=5)
    if [[ $build == s256 ]]; then
        flags+=(-DTRX_WIDEN_AFTER=8192 -DTRX_STAR_SHELL)
    fi
    "${nvcc[@]}" "${common[@]}" "${base[@]}" "${flags[@]}" \
        "$PWD/benchmarks/device/resident.cu" -o "$work/cuda/$build.so"
done
g++ -std=c++17 -O3 -Wall -Wextra -Werror -shared -fPIC \
    benchmarks/device/collect.cpp -o "$work/cuda/collect.so"
sha256sum "$work/import/trux/"*.so "$work/cuda/"*.so > "$work/frozen.sha256"
```

Select one free GPU by UUID in `CUDA_VISIBLE_DEVICES` and four
available physical cores on one socket. Check availability before
each process. The GPU-only trials narrow the calling thread to the
first core and restore affinity before verifying geometry. Each
process writes one rotation for one input, or a set of controls.

```bash
run_collect() {
    sha256sum --quiet -c "$work/frozen.sha256"
    nice -n 10 taskset -c 10-13 python -m "benchmarks.device.$1" "$work/cuda" "${@:2}"
}
run_collect collect_bench > "$work/controls.jsonl"
{
    run_collect collect_bench "$qn" --weighted
    run_collect collect_bench "$cna" --weighted
    run_collect collect_bench "$cna"
    run_collect collect_bench "$qn"
    run_collect collect_bench "$qn" --reverse
    run_collect collect_bench "$cna" --reverse
    run_collect collect_bench "$cna" --weighted --reverse
    run_collect collect_bench "$qn" --weighted --reverse
} > "$work/collect.jsonl"
run_collect collect_updates > "$work/updates.jsonl"
```
