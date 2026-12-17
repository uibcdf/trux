# Latency of individual updates in a persistent CUDA session

17 December 2026 · Ixtlilton · Xeon E5-2630 v4 · RTX 2080 Ti · CUDA 12.9

## Decision

Keep parallel output compaction as an opt-in build for single frames.
On 8GLV chain QN with fixed weights and mixed arithmetic, median
latency fell from **22.17 to 20.60 ms**. The paired reduction was
**7.10%**. Including session setup, the first frame and close, the
same short run took 322.29 and 322.55 ms. The improvement matters
most when the caller already has a session open.

The [earlier hybrid run](collect_results.md) interleaved updates and
chunks. Its 24.79 ms includes a different execution context. This
study remeasures both versions with the same individual requests.
It covers two synthetic motions on one device. It leaves the installed
CPU package, consumer APIs and default CUDA build unchanged.

## What changed

The original [CUDA kernel](../benchmarks/device/resident.cu) gives each
frame one block to count and then copy finite cells. With a single
frame, most of the GPU sits idle during these scans. With
`TRX_PACK_ONE` and one active frame, many blocks scan the same mesh
once. Each warp votes on which cells to keep, reserves their combined
range with one atomic addition if needed, and uses a prefix count of
the vote mask to place each cell. Tail lanes participate without
reading past the mesh. A second kernel publishes the final count and
offset, flags empty topology and preserves any previous failure.

Both paths use the same live-cell predicate and existing output storage.
The arbitrary order of cell rows can differ. The vertex order within
each cell is preserved. Calls with multiple active frames retain the
original kernel. No predicates, exact recovery rules or host checks
changed.

## Selection

The first [screen](evidence/resident_live_screen.jsonl) used a seed
and six weighted mixed updates per session, rotating all seven starts.
All times here and below are milliseconds. `s256` is the existing grid
and host collector. `pack` adds parallel compaction. The e variants
end the 64-block election after 2,048 or 1,024 sites instead of 4,096.
The w variants move the switch to 256 blocks from 8,192 sites to
4,096 or 6,144. The former also ends election at 2,048.
All four use parallel compaction. `pinned` sends one frame at a time
through the existing pinned transfer queue with the `pack` binary.

| Input | s256 | pack | e2048 | e1024 | w4096 | w6144 | pinned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8GLV QN | 22.22 | 20.51 | 20.48 | 21.35 | 20.48 | 20.36 | 20.28 |
| 5CNA | 6.47 | 6.29 | 6.26 | 6.54 | 6.43 | 6.35 | 6.22 |

A [separate build](evidence/live_width.patch) let 128 threads count
votes in three segments for wider insertion groups. On the full
weighted QN sequence with five starting orders, 340 blocks saved
about 1% over pack and raised mixed retries on the seed from 61,660
to 70,715. Keep the 256-block limit and original thresholds for now.

| Input | pack | t256 | t288 | t320 | t340 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8GLV QN | 20.52 | 20.82 | 20.56 | 20.43 | 20.31 |

## Where the time went

[Instrumented builds](evidence/live_timers.patch) used CUDA events
in two sessions per build and input, in forward and reverse order.
These are median intervals over the weighted mixed updates. They can
include stream idle time. Return covers the header and device-to-host
copy. The prefix includes setup. The last phase uses 256 blocks on QN
and 128 on 5CNA, which never reaches the split at 8,192. The separate
[diagnostic run](evidence/resident_live_clocks.jsonl) excludes the host
collector from the intervals. Use the uninstrumented wall times below
for comparisons. The interval medians need not sum to a call median.

| Input | Build | Input copy | Candidates | Prefix | Election | Middle | Last insertion | Pack | Return |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8GLV QN | clock_s256 | 0.172 | 0.034 | 0.327 | 4.744 | 1.942 | 7.501 | 1.329 | 0.464 |
| 8GLV QN | clock_pack | 0.165 | 0.034 | 0.326 | 4.699 | 1.924 | 7.473 | 0.015 | 0.468 |
| 5CNA | clock_s256 | 0.047 | 0.020 | 0.300 | 3.854 | 0.000 | 1.388 | 0.181 | 0.174 |
| 5CNA | clock_pack | 0.046 | 0.019 | 0.299 | 3.835 | 0.000 | 1.383 | 0.006 | 0.175 |

The final insertion phase is the largest remaining interval on QN.
Election dominates on 5CNA. A change to insertion scheduling should
be checked for retry cost and geometry on both workloads.

## Confirmation

The [runner](../benchmarks/device/live_bench.py) uses a warm CUDA
runtime, binary64 coordinates, fixed weights or no weights, reusable
candidate data and two allocated transfer slots. The session reserves
space for nine frames of 5CNA (7,232 sites) or three of QN (36,193).
A direct seed precedes 36 or 12 updates respectively. Each update
rebuilds the mesh. The caller overwrites the same array before the
next call. There are no interarrival delays. The pinned variant uses
`sequence(frame[None])[0]` for each update, with no overlap between
frames. Both direct variants use `update(frame)`.

Each cell of the comparison uses all six orders of the three routes.
The [records](evidence/resident_live.jsonl) contain 144 sessions and
3,456 timed updates. We take the median within each session and then
across sessions. Percentages are medians of the paired values
`100 * (1 - new / old)` within each order. Parentheses count faster
pairs. Each timed call includes submission, transfers, construction,
synchronization and the return of owned cells and hidden IDs.

| Input | Arithmetic | s256 | pack | pinned | pack vs s256 | pinned vs pack |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | double | 8.29 | 8.13 | 8.02 | +2.19% (5/6) | +1.11% (6/6) |
| 5CNA ordinary | mixed | 6.79 | 6.61 | 6.54 | +2.63% (5/6) | +1.29% (6/6) |
| 5CNA weighted | double | 8.28 | 8.11 | 8.02 | +2.22% (6/6) | +1.19% (6/6) |
| 5CNA weighted | mixed | 6.82 | 6.63 | 6.55 | +2.48% (5/6) | +1.27% (6/6) |
| 8GLV QN ordinary | double | 25.30 | 23.58 | 23.34 | +6.90% (6/6) | +1.34% (6/6) |
| 8GLV QN ordinary | mixed | 22.31 | 20.48 | 20.48 | +7.99% (5/6) | +0.47% (4/6) |
| 8GLV QN weighted | double | 25.14 | 23.43 | 23.49 | +6.71% (5/6) | -0.16% (3/6) |
| 8GLV QN weighted | mixed | 22.17 | 20.60 | 20.35 | +7.10% (5/6) | +1.16% (6/6) |

Direct compaction improved 42 of 48 paired session medians. Pinned
staging gave a small further reduction on most inputs. The weighted
double QN comparison split evenly, so keep direct updates available.

The 95th percentile uses nearest rank over all warm calls for that
route and workload. Total time is the median of the complete sessions.
It includes open, seed, refilling the caller's array, recording counters,
all updates and close. Warmup and independent post-run comparisons
are outside the timers.

| Input | Arithmetic | s256 p95 | pack p95 | s256 total | pack total | Total saving |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | double | 11.06 | 10.88 | 329.21 | 321.99 | +2.44% (5/6) |
| 5CNA ordinary | mixed | 9.00 | 8.60 | 276.13 | 266.98 | +3.29% (5/6) |
| 5CNA weighted | double | 11.07 | 10.67 | 329.71 | 322.90 | +1.71% (5/6) |
| 5CNA weighted | mixed | 8.96 | 8.88 | 274.81 | 267.54 | +2.60% (5/6) |
| 8GLV QN ordinary | double | 34.74 | 27.37 | 371.79 | 343.42 | +6.00% (5/6) |
| 8GLV QN ordinary | mixed | 28.57 | 26.46 | 328.64 | 302.56 | +6.90% (5/6) |
| 8GLV QN weighted | double | 32.86 | 30.46 | 374.81 | 352.33 | +5.01% (5/6) |
| 8GLV QN weighted | mixed | 30.26 | 26.49 | 322.29 | 322.55 | -0.08% (3/6) |

## Validation and limits

- All 3,600 meshes including seeds survived input overwrite and session
  close and matched the [CPU and Qhull controls](chunk_results.md#correctness-and-limits),
  including the integer check for the disputed weighted QN case.
  The comparison checks bounds, orientation, tetrahedra with
  multiplicities and hidden sites. No timed call required CPU recovery.
- [Four rounded inputs](evidence/resident_live_rounded.jsonl) reproduced
  the previous double and mixed results and retry counts on device.
  Single precision required strict CPU recovery in all four cases.
  The latency tables cover double and mixed only.
- The [kernel controls](../benchmarks/device/live_pack.py) exercised
  16 sizes up to 480,000 slots and five patterns including empty,
  aborted and partial warps. They compared 752,252 copied cells,
  metadata and unwritten output space. Compute Sanitizer 12.2.2
  [reported zero errors or hazards](evidence/live_sanitizer.txt)
  for these 80 cases. Its scope was the isolated compactor.
- The three confirmed routes needed identical allocations. QN used
  106,122,552 device bytes and 41,694,464 pinned bytes per session.
  The corresponding 5CNA sizes were 63,390,652 and 24,994,160.
  [Sampled resources](evidence/resident_live_resources.jsonl) include
  build and control processes. Peak process-family RSS for confirmation
  including verification was 512.04 MiB. The timed thread ran on one
  physical core, with up to four cores available for checking.
  We checked Slurm reservations and jobs and GPU availability before
  runs on the shared host. Runs had time and resource limits.
- Test real trajectories, consumer outputs and other devices before
  adoption. This experiment measures latency with prepared coordinates.
  It does not measure a simulation's throughput or guarantee a deadline.

## Reproduction

Use the matching T-Rux extension, NumPy and SciPy. These checks and
the tables need no GPU. The previous `collect.sha256` source manifest
belongs to revision `562365d`.

```bash
sha256sum --quiet -c devguide/evidence/live.sha256
python -m benchmarks.device.live_report
python -m pytest --receptor=llm benchmarks/device
```

For new runs, use a fresh scratch directory and Cargo target.
Follow the [toolchain setup](whole_results.md#reproduction) through
the definition of `common`. Set `qn` and `cna` to the prepared
`8glv-QN-input.npz` and `5cna-input.npz` paths. The runner checks
the input and Rust extension digests against the motion references.
Build the diagnostic variants in separate source copies.

```bash
mkdir -p "$work"/{third,timed}/benchmarks
for dir in third timed; do
    cp -r benchmarks/device "$work/$dir/benchmarks/"
done
patch -d "$work/third" -p1 < devguide/evidence/live_width.patch
patch -d "$work/timed" -p1 < devguide/evidence/live_timers.patch
base=(-DTRX_PACKED_HINTS=4 -DTRX_FIXED_PEER -DTRX_NEIGHBORS
      -DTRX_RIDGE -DTRX_WAVE=64 -DTRX_HINTS=8)
for name in s256 pack e2048 e1024 w4096 w6144 t256 t288 t320 t340 check_pack clock_s256 clock_pack; do
    src="$PWD/benchmarks/device/resident.cu"
    width=256
    start=4096
    cut=8192
    flags=(-DTRX_PACK_ONE)
    case $name in
        s256) flags=() ;;
        e2048) start=2048 ;;
        e1024) start=1024 ;;
        w4096) start=2048; cut=4096 ;;
        w6144) cut=6144 ;;
        t*) width=${name:1}; src="$work/third/benchmarks/device/resident.cu" ;;
        check_pack) src="$PWD/benchmarks/device/live_pack.cu" ;;
        clock_*) src="$work/timed/benchmarks/device/resident.cu"
                 if [[ $name == clock_s256 ]]; then flags=(); fi ;;
    esac
    "${nvcc[@]}" "${common[@]}" "${base[@]}" "${flags[@]}" \
        -DTRX_ELECT_UNTIL="$start" -DTRX_LATE_WAVE="$width" \
        -DTRX_BLOCK_MARKS -DTRX_BATCH_BLOCKS=5 \
        -DTRX_WIDEN_AFTER="$cut" -DTRX_STAR_SHELL "$src" -o "$work/cuda/$name.so"
done
g++ -std=c++17 -O3 -Wall -Wextra -Werror -shared -fPIC \
    benchmarks/device/collect.cpp -o "$work/cuda/collect.so"
sha256sum "$work/import/trux/"*.so "$work/cuda/"*.so > "$work/frozen.sha256"
```

Select a free GPU by UUID with `CUDA_VISIBLE_DEVICES`. Recheck
availability before each process on a shared host. Substitute four
available physical cores on one socket for 10–13 and adjust the
sanitizer path to the host. Keep fresh output separate from the
archived records.

```bash
run_live() {
    sha256sum --quiet -c "$work/frozen.sha256"
    nice -n 10 taskset -c 10-13 python -m "benchmarks.device.$1" "$work/cuda" "${@:2}"
}
run_live live_pack > "$work/pack.jsonl"
for tool in memcheck synccheck racecheck; do
    sha256sum --quiet -c "$work/frozen.sha256"
    nice -n 10 taskset -c 12 /opt/apps/cuda/12.2.2/bin/compute-sanitizer \
        --tool "$tool" --error-exitcode 1 python -m benchmarks.device.live_pack "$work/cuda"
done
{
    run_live live_bench "$qn" --weighted --screen
    run_live live_bench "$cna" --weighted --screen
    run_live live_bench "$qn" --weighted --builds pack t256 t288 t320 t340
} > "$work/screen.jsonl"
for f in "$qn" "$cna"; do
    run_live live_clocks "$f"
done > "$work/clocks.jsonl"
for f in "$qn" "$cna"; do
    for kind in ordinary weighted; do
        weights=()
        if [[ $kind == weighted ]]; then weights=(--weighted); fi
        sha256sum --quiet -c "$work/frozen.sha256"
        nice -n 10 taskset -c 10-13 python -m benchmarks.device.whole \
            --directory "$work/cuda" --input "$f" --bits 32 --builds s256 pack "${weights[@]}"
    done
done > "$work/rounded.jsonl"
for direction in first reverse; do
  if [[ $direction == first ]]; then systems=(qn cna); modes=(mixed double); geometry=(weighted ordinary); flags=(); else systems=(cna qn); modes=(double mixed); geometry=(ordinary weighted); flags=(--reverse); fi
  for name in "${systems[@]}"; do
    for kind in "${geometry[@]}"; do
      weights=()
      if [[ $kind == weighted ]]; then weights=(--weighted); fi
      for mode in "${modes[@]}"; do
        run_live live_bench "${!name}" "${weights[@]}" --mode "$mode" --builds s256 pack pinned "${flags[@]}"
        sleep 2
      done
    done
  done
done > "$work/live.jsonl"
```
