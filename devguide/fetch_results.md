# Earlier cell reads during CUDA insertion

17 December 2026 · Ixtlilton · Xeon E5-2630 v4 · RTX 2080 Ti · CUDA 12.9

## Decision

The new CUDA build reduced the median latency of a single update
in **40 of 48 paired sessions**. Savings across the eight workloads
ranged from 1.87% to 4.17%. On 8GLV chain QN with fixed weights and
mixed arithmetic, median latency fell from **20.92 to 20.39 ms**.

Use `-DTRX_EARLY_READ` with [single-frame compaction](live_results.md)
for further testing on this GPU. Retain the previous implementation
as the control. Insertion still dominates on QN. The gains depend on
the hardware and compiler. The general CPU provider, consumer APIs,
chunk scheduler and default experimental CUDA build are unchanged.

## What changed

The [proposal](../benchmarks/device/local.cuh) checks the cell index
before reading its four vertex IDs. The new code requests these IDs
before looking up the block's record of previous visits. This gives
the compiler the opportunity to overlap the load and the lookup. A
repeat visit can now load a cell it will skip. Neither the lookup nor
the early read modifies the mesh. The cooperative grid separates
all proposals from edits with a barrier.

The [cooperative kernel](../benchmarks/device/wave.cuh) also marks its
read-only position pointer `__restrict__`. All xyzw rows belong to a
separate region of the allocation. The mesh, scratch arrays and
metadata start after the last row. The stream finishes copying positions
before construction and waits for completion before reusing that region.
The earlier read applies to the serial prefix too. The point qualifier
applies only to the cooperative kernel. No predicate, arithmetic width,
candidate selection, memory allocation or recovery rule changed.

## Matched timings

The [confirmation](evidence/resident_fetch.jsonl) uses freshly built
binaries from the same source. Both use the previous `pack` flags,
including the 256-block late limit. Only `fetch` adds the new switch.
The [runner](../benchmarks/device/insertion_bench.py) warms the GPU for
one second before starting each workload. Each of three rotations
times both orders. Successive rotations reverse their initial order.
Timing uses one physical host core. Up to four cores check the
retained meshes after each close.

Coordinates and optional fixed weights use binary64. Each session
reuses the same writable position array, candidate cache and workspace.
There is one seed followed by 36 updates on 5CNA (7,232 sites) or 12
on QN (36,193 sites). We reserve nine or three frames respectively and
two pinned slots, as in the previous experiment. Here the caller only
uses synchronous individual updates. Each constructs a fresh mesh.
Input data are [synthetic displacements](chunk_results.md#correctness-and-limits)
of two structures. There are no pauses between requests.

Wall times in milliseconds include transfers, insertion, compaction,
synchronization, validation and independent NumPy storage for cells
and hidden IDs. We take the median per session and then the median
across sessions. The percentage is the median of
`100 × (1 − fetch / pack)` within pairs. Parentheses count faster
pairs. The 95th percentile uses nearest rank over pooled warm calls.

| Input | Arithmetic | pack | fetch | Paired saving | pack p95 | fetch p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | double | 8.30 | 8.11 | +2.53% (5/6) | 8.51 | 8.29 |
| 5CNA ordinary | mixed | 6.78 | 6.61 | +2.73% (6/6) | 6.99 | 6.80 |
| 5CNA weighted | double | 8.28 | 8.07 | +2.30% (6/6) | 8.50 | 8.32 |
| 5CNA weighted | mixed | 6.72 | 6.58 | +1.99% (6/6) | 6.99 | 6.83 |
| 8GLV QN ordinary | double | 24.11 | 23.59 | +4.17% (4/6) | 25.75 | 24.73 |
| 8GLV QN ordinary | mixed | 20.99 | 20.67 | +1.87% (4/6) | 21.96 | 21.72 |
| 8GLV QN weighted | double | 24.05 | 23.52 | +2.63% (5/6) | 24.71 | 24.39 |
| 8GLV QN weighted | mixed | 20.92 | 20.39 | +2.48% (4/6) | 22.01 | 21.08 |

Complete sessions also include allocation, the first mesh, copying
coordinates into the caller's array, recording counts and close.
On unweighted QN with mixed arithmetic the complete session regressed
in five pairs. Median opening time varied from 25.34 ms for pack to
43.25 ms for fetch despite identical allocation sizes. This variation
motivated a separate test of session capacity.

| Input | Arithmetic | pack total | fetch total | Paired saving |
| --- | --- | ---: | ---: | ---: |
| 5CNA ordinary | double | 329.00 | 321.35 | +2.14% (6/6) |
| 5CNA ordinary | mixed | 273.24 | 266.94 | +2.39% (6/6) |
| 5CNA weighted | double | 328.49 | 320.68 | +2.08% (6/6) |
| 5CNA weighted | mixed | 271.87 | 266.88 | +2.14% (6/6) |
| 8GLV QN ordinary | double | 347.72 | 339.87 | +3.86% (4/6) |
| 8GLV QN ordinary | mixed | 311.14 | 323.55 | -1.42% (1/6) |
| 8GLV QN weighted | double | 347.29 | 340.27 | +2.03% (5/6) |
| 8GLV QN weighted | mixed | 318.03 | 300.79 | +2.17% (4/6) |

## Device intervals

[CUDA events](evidence/resident_fetch_clocks.jsonl) measured two
sessions per build in opposite orders on weighted mixed updates.
The [instrumentation](evidence/live_timers.patch) can include stream
idle time. Intervals exclude the final host collector. Do not add
these medians to estimate a complete call. The middle interval is
absent on 5CNA because this input never reaches the second width cut.

| Input | Build | Input copy | Candidates | Prefix | Election | Middle | Last insertion | Pack | Return |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8GLV QN | clock_pack | 0.181 | 0.035 | 0.337 | 4.918 | 2.007 | 7.729 | 0.015 | 0.493 |
| 8GLV QN | clock_fetch | 0.169 | 0.035 | 0.332 | 4.683 | 1.891 | 7.347 | 0.015 | 0.505 |
| 5CNA | clock_pack | 0.048 | 0.023 | 0.309 | 3.984 | 0.000 | 1.433 | 0.006 | 0.167 |
| 5CNA | clock_fetch | 0.047 | 0.021 | 0.307 | 3.839 | 0.000 | 1.376 | 0.006 | 0.170 |

## Selection

Three [exploratory runs](evidence/resident_fetch_screen.jsonl)
compared five starting orders on weighted QN in mixed arithmetic.
The last run added sustained warmup and reversed the order. Each
row shows median update time and retries over one 13-frame sequence
including the seed. Use these small runs to select candidates only.

1. [Coordinate reads](evidence/fetch_vector.patch) copied five xyzw
   tuples into local storage for the power test. The builds tried
   paired loads (`v2`), paired read-only loads (`ro`), scalar loads
   (`align`) and scalar read-only loads (`ra`).
2. [Local traversal](evidence/fetch_probes.patch) reused the four
   probes at the start of a vertex-star search (`head`), read the cell
   early (`read`) or combined both (`headread`). Trying opposite
   faces during the search (`early`) raised the retry count.
3. [Combined variants](evidence/fetch_merged.patch) compared explicit
   read-only loads (`gather`) with a restricted pointer (`constp`),
   each also with early cell reads (`join` and `constread`).
   The final `fetch` build keeps the two changes in `constread`.

| Run | Variant | Update ms | Mixed retries |
| ---: | --- | ---: | ---: |
| 1 | pack | 20.29 | 790,312 |
| 1 | v2 | 19.97 | 790,312 |
| 1 | ro | 19.98 | 790,312 |
| 1 | align | 20.10 | 790,312 |
| 1 | ra | 19.82 | 790,312 |
| 2 | pack | 20.61 | 790,312 |
| 2 | head | 20.59 | 790,312 |
| 2 | read | 20.19 | 790,312 |
| 2 | headread | 20.14 | 790,312 |
| 2 | early | 20.53 | 793,854 |
| 3 | pack | 20.35 | 790,312 |
| 3 | gather | 20.01 | 790,312 |
| 3 | join | 19.91 | 790,312 |
| 3 | constp | 20.16 | 790,312 |
| 3 | constread | 19.68 | 790,312 |

## Session capacity

A separate [mixed-precision run](evidence/resident_fetch_capacity.jsonl)
held the new binary fixed and varied the reserved space. It used all six
orders of three configurations. In every case, requests went through
`update()` one frame at a time with the same host collector. The pinned
slots in the first configuration remained unused. Their allocation and
release still cost time. Compare rows within this run because host load
and GPU clocks can differ between experiments.

- `fetch` reserves nine frames on 5CNA or three on QN and two transfer slots.
- `sync` keeps that frame capacity and uses `buffers=0`.
- `direct` uses `frames=1, buffers=0`, the existing defaults for a
  [private session](../benchmarks/device/stream.py). All three enable
  candidate reuse and keep the weights fixed.

Times are in milliseconds. The last column compares total time with
`fetch`. Device and pinned bytes count explicit session allocations
in MiB and exclude the CUDA context, caller arrays and retained results.

| Input | Setup | GPU MiB | Pinned MiB | Open | Update | Total | Paired saving |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | fetch | 60.45 | 23.84 | 16.20 | 6.28 | 254.14 | — |
| 5CNA ordinary | sync | 36.62 | 0.00 | 1.55 | 6.15 | 234.54 | +7.98% (6/6) |
| 5CNA ordinary | direct | 4.17 | 0.00 | 1.56 | 6.13 | 231.11 | +8.01% (6/6) |
| 5CNA weighted | fetch | 60.45 | 23.84 | 15.87 | 6.52 | 262.72 | — |
| 5CNA weighted | sync | 36.62 | 0.00 | 1.79 | 6.51 | 244.86 | +6.94% (6/6) |
| 5CNA weighted | direct | 4.17 | 0.00 | 1.75 | 6.40 | 239.52 | +8.86% (6/6) |
| 8GLV QN ordinary | fetch | 101.21 | 39.76 | 25.15 | 18.81 | 293.20 | — |
| 8GLV QN ordinary | sync | 61.44 | 0.00 | 1.93 | 18.87 | 254.05 | +10.87% (6/6) |
| 8GLV QN ordinary | direct | 20.85 | 0.00 | 1.63 | 19.78 | 253.22 | +13.32% (6/6) |
| 8GLV QN weighted | fetch | 101.21 | 39.76 | 24.79 | 18.83 | 283.39 | — |
| 8GLV QN weighted | sync | 61.44 | 0.00 | 2.37 | 19.06 | 257.41 | +7.36% (6/6) |
| 8GLV QN weighted | direct | 20.85 | 0.00 | 1.85 | 20.04 | 259.26 | +8.94% (6/6) |

Both configurations without pinned slots won all 24 pairs against
the larger allocation on complete sessions. For individual updates on
5CNA, reserve one frame. For QN, reserving three frames without pinned
slots is worth testing when update latency matters. The smallest
reservation used only 20.85 MiB of GPU memory but had higher median
warm latency in both QN cases. Recheck on longer streams before
choosing between them. These results say nothing about the value of
overlapping actual chunk transfers.

## Correctness and limits

- All 2,400 meshes from the main comparison and 1,800 from the capacity
  study matched the CPU and Qhull motion references, including the
  exact integer check for weighted QN. This covers vertex bounds,
  orientation, tetrahedron multiplicity and hidden IDs after close.
  Every frame retained its previous finite count and retry count.
- The [complete audits](evidence/resident_fetch_checks.jsonl)
  match the earlier [256-block controls](span_results.md) for both
  structures, with and without weights, on original and rounded input.
  They check admission counts, sampled searches, cross checks and
  a launch cut of 257. Single arithmetic on rounded input required
  strict CPU recovery in all four cases. The other modes completed
  on device. Only double and mixed contribute to the timing claims.
- [Partial launches](evidence/resident_fetch_controls.jsonl)
  include 56 trials at 8,705 sites, 12 partial final groups, six
  exhaustive-search cases, duplicate isolation and capacity failures.
  [Five-frame sessions](evidence/resident_fetch_sessions.jsonl)
  reproduced the previous results for all three arithmetic modes,
  both geometries and four buffer and caching configurations.
- Compute Sanitizer 12.2.2 found [no errors or hazards](evidence/fetch_sanitizer.txt)
  with memcheck, synccheck and racecheck on a separate mixed build
  using two 291-site weighted frames and phase boundaries of 33 and
  161. This exercises all insertion phases with a partial final group.
- [Process samples](evidence/resident_fetch_resources.jsonl) include
  builds and verification. Peak process-family RSS in the main
  comparison was 540.46 MiB. Runs used one available GPU and at most
  four physical cores per process. Checks for Slurm jobs, reservations
  and GPU activity preceded each invocation. There was no exclusive
  reservation. The small sample and variation between runs limit
  extrapolation to production trajectories or other devices.

## Reproduction

Use this revision for the [manifest](evidence/fetch.sha256) and the
earlier revision `c421e0d` for `live.sha256`. Offline verification
requires the matching CPU extension, NumPy and SciPy.

```bash
sha256sum --quiet -c devguide/evidence/fetch.sha256
python -m benchmarks.device.fetch_report
python -m pytest --receptor=llm benchmarks/device
```

To measure afresh, use an isolated working directory and Cargo target.
Follow the [toolchain setup](whole_results.md#reproduction) through
`common`. Use the original `8glv-QN-input.npz` and `5cna-input.npz` for
`qn` and `cna`. Keep the CPU digest and geometry checks enabled.
Select a free GPU by UUID and check availability before each process.
Use four available physical cores in place of 10–13 as needed. Keep
the resulting data separate from the archived measurements.

```bash
mkdir -p "$work/timed/benchmarks"
cp -r benchmarks/device "$work/timed/benchmarks/"
patch -d "$work/timed" -p1 < devguide/evidence/live_timers.patch
base=(-DTRX_PACKED_HINTS=4 -DTRX_FIXED_PEER -DTRX_NEIGHBORS
      -DTRX_RIDGE -DTRX_WAVE=64 -DTRX_HINTS=8 -DTRX_PACK_ONE)
build_mesh() {
    local src=$1 name=$2 start=$3 cut=$4
    shift 4
    "${nvcc[@]}" "${common[@]}" "${base[@]}" -DTRX_ELECT_UNTIL="$start" \
        -DTRX_LATE_WAVE=256 -DTRX_BLOCK_MARKS -DTRX_BATCH_BLOCKS=5 \
        -DTRX_WIDEN_AFTER="$cut" -DTRX_STAR_SHELL "$@" -Xptxas=-v \
        "$src/benchmarks/device/resident.cu" -o "$work/cuda/$name.so"
}
for name in pack fetch; do
    flags=()
    if [[ $name == fetch ]]; then flags=(-DTRX_EARLY_READ); fi
    build_mesh "$PWD" "$name" 4096 8192 "${flags[@]}"
    build_mesh "$work/timed" "clock_$name" 4096 8192 "${flags[@]}"
    build_mesh "$PWD" "audit_$name" 4096 8192 -DTRX_AUDIT "${flags[@]}"
done
build_mesh "$PWD" smoke 33 161 -DTRX_EARLY_READ
g++ -std=c++17 -O3 -Wall -Wextra -Werror -shared -fPIC \
    benchmarks/device/collect.cpp -o "$work/cuda/collect.so"
sha256sum "$work/import/trux/"*.so "$work/cuda/"*.so > "$work/frozen.sha256"
run_mesh() {
    sha256sum --quiet -c "$work/frozen.sha256"
    nice -n 10 taskset -c 10-13 python -m "benchmarks.device.$1" "$work/cuda" "${@:2}"
}
run_mesh span_controls --smoke > "$work/smoke.jsonl"
for tool in memcheck synccheck racecheck; do
    sha256sum --quiet -c "$work/frozen.sha256"
    nice -n 10 taskset -c 12 /opt/apps/cuda/12.2.2/bin/compute-sanitizer \
        --tool "$tool" --error-exitcode 1 python -m benchmarks.device.span_controls \
        "$work/cuda" --smoke
done
for name in qn cna; do
  for kind in weighted ordinary; do
    flags=()
    if [[ $kind == weighted ]]; then flags=(--weighted); fi
    for mode in mixed double; do
      direction=()
      if [[ "$mode" == double ]]; then direction=(--reverse); fi
      run_mesh insertion_bench "${!name}" "${flags[@]}" --mode "$mode" --builds pack fetch --repeat 3 "${direction[@]}"
      sleep 2
    done
  done
done > "$work/fetch.jsonl"
for f in "$qn" "$cna"; do
    run_mesh live_clocks "$f" --builds clock_pack clock_fetch
done > "$work/clocks.jsonl"
run_mesh span_controls --builds pack fetch > "$work/controls.jsonl"
for f in "$qn" "$cna"; do
    for kind in weighted ordinary; do
        flags=()
        if [[ $kind == weighted ]]; then flags=(--weighted); fi
        sha256sum --quiet -c "$work/frozen.sha256"
        nice -n 10 taskset -c 10-13 python -m benchmarks.device.whole \
            --directory "$work/cuda" --input "$f" "${flags[@]}" \
            --builds pack fetch --bits 64 32 --audit --repeats 2
    done
done > "$work/checks.jsonl"
run_mesh elect_sessions --sites 8705 --builds pack fetch > "$work/sessions.jsonl"
```

### Repeating the exploratory builds

The three patches apply independently to revision `c421e0d`.
Use separate destinations for the exploratory and confirmation
binaries. The screen's baseline comes from the vector source with
all experimental flags disabled.

```bash
for dir in vector probes merged; do
    mkdir -p "$work/$dir"
    git archive c421e0d benchmarks/device | tar -xC "$work/$dir"
    patch -d "$work/$dir" -p1 < "devguide/evidence/fetch_$dir.patch"
done
(
    scratch=$work
    work="$scratch/screens"
    mkdir -p "$work/cuda"
    cp "$scratch/cuda/collect.so" "$work/cuda/"
    build_mesh "$scratch/vector" pack 4096 8192
    names=(unused v2 ro align ra)
    for i in 1 2 3 4; do
        build_mesh "$scratch/vector" "${names[i]}" 4096 8192 -DTRX_PAIR="$i"
    done
    build_mesh "$scratch/probes" head 4096 8192 -DTRX_STAR_HEAD
    build_mesh "$scratch/probes" read 4096 8192 -DTRX_READ_CELL
    build_mesh "$scratch/probes" headread 4096 8192 -DTRX_STAR_HEAD -DTRX_READ_CELL
    build_mesh "$scratch/probes" early 4096 8192 -DTRX_STAR_HEAD -DTRX_STAR_EARLY
    build_mesh "$scratch/merged" gather 4096 8192 -DTRX_GATHER
    build_mesh "$scratch/merged" join 4096 8192 -DTRX_READ_CELL -DTRX_GATHER
    build_mesh "$scratch/merged" constp 4096 8192 -DTRX_READ_ONLY
    build_mesh "$scratch/merged" constread 4096 8192 -DTRX_READ_ONLY -DTRX_READ_CELL
    sha256sum "$scratch/import/trux/"*.so "$work/cuda/"*.so > "$work/frozen.sha256"
    {
        run_mesh live_bench "$qn" --weighted --builds pack v2 ro align ra
        run_mesh live_bench "$qn" --weighted --builds pack head read headread early
        run_mesh insertion_bench "$qn" --weighted --reverse --builds pack gather join constp constread
    } > "$work/screen.jsonl"
)
```

### Comparing session capacities

Run the [capacity patch](evidence/fetch_capacity.patch) in a separate
copy with the same frozen executables. It specializes the runner for
three configurations of the single `fetch` binary.

```bash
mkdir -p "$work/capacity"
cp -r benchmarks "$work/capacity/"
ln -s "$PWD/devguide" "$work/capacity/devguide"
(
    cd "$work/capacity"
    patch -p1 < devguide/evidence/fetch_capacity.patch
    export PYTHONPATH="$work/import:$PWD"
    for f in "$qn" "$cna"; do
        for kind in ordinary weighted; do
            flags=()
            if [[ $kind == weighted ]]; then flags=(--weighted); fi
            run_mesh insertion_bench "$f" "${flags[@]}" --builds fetch --repeat 2
        done
    done > "$work/capacity.jsonl"
)
```
