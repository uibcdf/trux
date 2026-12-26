# Transfer capacity for resident CUDA sessions

20 December 2026 · Ixtlilton · Xeon E5-2630 v4 · RTX 2080 Ti · CUDA 12.9

## Decision

Use a synchronous session with no transfer slots when the caller
supplies only individual frames. One reserved frame cut device memory
from 60.47 to 4.18 MiB on 5CNA and from 101.28 to 20.92 MiB on QN.
For weighted mixed inputs the first result arrived in 6.76 ms on
5CNA and 22.65 ms on QN, against 21.07 and 43.55 ms with eager
reservation. Complete single-capacity sessions saved 7.72% to
12.29% across the eight cases. The warm QN comparisons remain
close and may warrant a different capacity under a future latency target.

Use deferred slots when the caller values the first result and expects
chunks later. Keep eager slots available for callers that already have a chunk.
In the combined sessions, deferring reduced time to the first result
by 28.25% to 61.46%. The first chunk took an extra 6.53 to 29.23 ms.
Paired whole-session differences ranged from a 1.74% cost to a
2.79% saving. The interface exposes this trade-off explicitly.

## Session semantics

A synchronous update uses the existing device workspace. Two optional
transfer slots each allocate device staging and pinned host memory plus
a stream and events. The private session can now reserve those slots
on its first pipelined submission. It still reserves the requested
mesh workspace when it opens. The fixed weights and insertion map
already reside on the device. Independent meshes use the same
constructor and return caller-order indices.

A synchronous single frame or a cache-priming call can proceed
before the transfer slots exist. A sequence of one frame also
takes that path while reservation is deferred. Allocation starts
after validating the first chunk that needs the slots. The session
lock serializes allocation and use. A failed allocation leaves the
session available for synchronous calls or another attempt. Native
cleanup releases partial slot allocations. Once allocated, the session
keeps the slots until close. The hybrid session reports memory from
its device session.

## Individual updates

The [live comparison](evidence/resident_capacity_live.jsonl) uses
the same Round kernel, weights, site map, and validated geometry
in every trial. It repeats the [earlier capacity experiment](fetch_results.md#session-capacity)
with the Rust planner, both weight policies, and both double and
mixed arithmetic. The three layouts run in all six orders.

- Eager reserves nine frames for 5CNA or three for QN and two
  transfer slots. Its calls use synchronous updates.
- Sync keeps those frame capacities and opens without transfer slots.
- Single opens for one frame with no transfer slots.

One core serves the GPU. The process and CUDA context are warm.
Open includes building the map and reserving the session memory.
First includes returning the first mesh. The timer for each later
update starts after refilling the buffer. The session total includes
refills, all outputs and close. The update column is the median
of six within-session medians. P95 pools all updates after the seed.
Memory columns report explicit session allocations. Times are in
milliseconds. Savings compare paired totals with the eager layout.

| Input | Precision | Layout | Device MiB | Pinned MiB | Open | First | Update | P95 | Session | Session saving |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | mixed | eager | 60.47 | 23.84 | 15.37 | 21.07 | 5.17 | 5.48 | 214.68 | — |
| 5CNA weighted | mixed | sync | 36.63 | 0.00 | 1.83 | 6.75 | 5.12 | 5.26 | 192.49 | +10.26% (6/6) |
| 5CNA weighted | mixed | single | 4.18 | 0.00 | 1.88 | 6.76 | 5.03 | 5.27 | 188.39 | +11.68% (6/6) |
| 5CNA ordinary | mixed | eager | 60.47 | 23.84 | 15.48 | 21.33 | 5.16 | 5.48 | 213.18 | — |
| 5CNA ordinary | mixed | sync | 36.63 | 0.00 | 1.78 | 6.75 | 5.15 | 5.38 | 193.80 | +8.84% (6/6) |
| 5CNA ordinary | mixed | single | 4.18 | 0.00 | 1.75 | 6.65 | 5.00 | 5.29 | 187.03 | +12.29% (6/6) |
| 5CNA weighted | double | eager | 60.47 | 23.84 | 15.26 | 21.94 | 6.48 | 7.20 | 261.78 | — |
| 5CNA weighted | double | sync | 36.63 | 0.00 | 1.85 | 8.14 | 6.48 | 6.65 | 243.16 | +6.92% (6/6) |
| 5CNA weighted | double | single | 4.18 | 0.00 | 1.91 | 8.31 | 6.38 | 6.67 | 238.55 | +8.94% (6/6) |
| 5CNA ordinary | double | eager | 60.47 | 23.84 | 14.65 | 21.84 | 6.54 | 7.17 | 262.57 | — |
| 5CNA ordinary | double | sync | 36.63 | 0.00 | 1.77 | 8.06 | 6.55 | 6.70 | 245.08 | +6.68% (6/6) |
| 5CNA ordinary | double | single | 4.18 | 0.00 | 1.72 | 7.95 | 6.40 | 6.60 | 238.01 | +9.25% (6/6) |
| 8GLV QN weighted | mixed | eager | 101.28 | 39.76 | 25.69 | 43.55 | 17.36 | 18.46 | 261.05 | — |
| 8GLV QN weighted | mixed | sync | 61.51 | 0.00 | 3.73 | 21.30 | 17.37 | 18.24 | 232.22 | +11.70% (6/6) |
| 8GLV QN weighted | mixed | single | 20.92 | 0.00 | 3.57 | 22.65 | 17.22 | 17.71 | 232.16 | +11.37% (6/6) |
| 8GLV QN ordinary | mixed | eager | 101.28 | 39.76 | 26.03 | 43.85 | 17.73 | 18.47 | 267.06 | — |
| 8GLV QN ordinary | mixed | sync | 61.51 | 0.00 | 3.82 | 22.02 | 17.88 | 18.78 | 238.88 | +10.85% (6/6) |
| 8GLV QN ordinary | mixed | single | 20.92 | 0.00 | 3.28 | 22.53 | 17.68 | 18.49 | 236.86 | +10.96% (6/6) |
| 8GLV QN weighted | double | eager | 101.28 | 39.76 | 24.80 | 44.80 | 20.23 | 20.89 | 297.88 | — |
| 8GLV QN weighted | double | sync | 61.51 | 0.00 | 3.92 | 24.28 | 20.45 | 21.43 | 273.07 | +8.62% (6/6) |
| 8GLV QN weighted | double | single | 20.92 | 0.00 | 3.43 | 25.79 | 20.35 | 21.93 | 272.23 | +7.72% (6/6) |
| 8GLV QN ordinary | double | eager | 101.28 | 39.76 | 25.40 | 47.34 | 20.39 | 21.18 | 302.80 | — |
| 8GLV QN ordinary | double | sync | 61.51 | 0.00 | 3.99 | 25.85 | 20.83 | 21.64 | 278.43 | +8.25% (6/6) |
| 8GLV QN ordinary | double | single | 20.92 | 0.00 | 3.33 | 25.62 | 20.72 | 21.25 | 276.39 | +9.23% (6/6) |

## Interleaved updates and chunks

The [combined comparison](evidence/resident_capacity.jsonl) uses
weighted inputs in the [same call order](scatter_results.md#interleaved-calls-and-chunks)
as the prior planner study. Each session returns a seed, three live
outputs, two chunks and three more live outputs. The same batch
binary uses compact transfers and a capacity of nine frames for
5CNA or four for QN in both layouts. GPU uses one host service
core. The fixed hybrid route reserves three additional geometry
workers for the same three frames of each chunk. All four route
and reservation combinations rotate through the trial positions.

The two reservations have the same peak device and pinned allocations.
Deferred sessions begin at approximately 36.63 MiB and 0 pinned MiB
on 5CNA or 81.81 MiB and 0 pinned MiB on QN. The first chunk raises
the allocations to the eager totals of 48.55 and 11.92 MiB on 5CNA
or 108.32 and 26.51 MiB on QN. Each return records both sizes.

Times are in ms. Positive savings reduce elapsed time. The last
column is the median paired difference in the first chunk's
elapsed time, in ms.

| Input | Precision | Route | First eager | Deferred | Saving | First chunk eager | Deferred | Saving | Second chunk eager | Deferred | Saving | Session eager | Deferred | Saving | First chunk difference |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | mixed | GPU | 17.34 | 7.78 | +56.86% (4/4) | 76.36 | 82.58 | -8.55% (1/4) | 74.27 | 73.83 | +0.94% (4/4) | 204.22 | 197.53 | +2.79% (3/4) | +6.53 |
| 5CNA weighted | mixed | Hybrid | 20.64 | 7.89 | +61.46% (4/4) | 72.95 | 83.84 | -14.49% (0/4) | 69.41 | 69.53 | -0.10% (1/4) | 198.44 | 196.39 | +1.31% (2/4) | +10.61 |
| 5CNA weighted | double | GPU | 17.74 | 8.69 | +48.26% (4/4) | 124.36 | 134.76 | -8.36% (0/4) | 121.93 | 121.60 | +0.07% (2/4) | 307.68 | 309.77 | -0.71% (1/4) | +10.40 |
| 5CNA weighted | double | Hybrid | 16.83 | 8.83 | +47.54% (4/4) | 120.72 | 128.64 | -6.75% (1/4) | 115.31 | 115.20 | +0.28% (2/4) | 299.11 | 297.09 | +0.14% (3/4) | +8.13 |
| 8GLV QN weighted | mixed | GPU | 42.74 | 30.13 | +28.25% (4/4) | 231.49 | 263.36 | -11.90% (2/4) | 190.02 | 187.01 | +1.47% (4/4) | 598.86 | 606.43 | -0.93% (2/4) | +26.23 |
| 8GLV QN weighted | mixed | Hybrid | 48.41 | 31.07 | +35.07% (4/4) | 210.57 | 239.80 | -13.90% (1/4) | 178.30 | 176.43 | -0.35% (2/4) | 562.56 | 571.55 | -1.74% (1/4) | +29.23 |
| 8GLV QN weighted | double | GPU | 51.58 | 36.14 | +31.11% (4/4) | 311.94 | 329.72 | -4.93% (0/4) | 259.48 | 259.80 | -0.02% (2/4) | 764.35 | 771.41 | -0.43% (1/4) | +15.60 |
| 8GLV QN weighted | double | Hybrid | 51.62 | 35.27 | +31.03% (4/4) | 279.83 | 313.25 | -8.40% (0/4) | 233.62 | 234.25 | +0.06% (3/4) | 713.14 | 725.95 | -0.94% (2/4) | +24.23 |

## CPU references

The [CPU comparison](evidence/resident_capacity_cpu.jsonl) requests the
same cells and hidden IDs on the same weighted sequences. Every route
serves individual updates with the serial CPU constructor. For chunks,
one runs serially, pair calls the dedicated two-thread constructor on
pairs, and cpu2 and cpu4 run two or four concurrent serial constructors
on independent frames. The general workers use the same strict host
operation as the hybrid route. Each trial includes worker setup or
shutdown when applicable. The total of the two chunks is in ms.

| Input | CPU configuration | First result | Both chunks | Session |
| --- | --- | ---: | ---: | ---: |
| 5CNA weighted | one | 25.11 | 2686.87 | 2859.33 |
| 5CNA weighted | pair | 24.79 | 1435.49 | 1612.54 |
| 5CNA weighted | cpu2 | 24.78 | 1386.67 | 1565.09 |
| 5CNA weighted | cpu4 | 24.93 | 798.11 | 972.42 |
| 8GLV QN weighted | one | 141.51 | 6269.25 | 7195.53 |
| 8GLV QN weighted | pair | 140.72 | 3473.15 | 4406.46 |
| 8GLV QN weighted | cpu2 | 138.86 | 3525.13 | 4493.86 |
| 8GLV QN weighted | cpu4 | 136.89 | 2059.82 | 3031.44 |

The four-worker CPU reference completed the weighted stream in
972.42 ms for 5CNA and 3,031.44 ms for QN. In mixed arithmetic
the best observed GPU medians were 197.53 and 598.86 ms.
The fixed hybrid medians were 196.39 and 562.56 ms. Taking the
ratio of separate medians gives about 4.9× and 5.1× for GPU and
5.0× and 5.4× for hybrid. These comparisons use the CPU constructor
with matching outputs on these two inputs. Worker and transfer setup
costs are included. The CPU reference was collected after the GPU
runs, with the same admitted cores.

## Checks and scope

- The [lifecycle controls](evidence/resident_capacity_controls.jsonl)
  cover single, double and mixed precision, with and without weights.
  They test both transfer formats and slot counts, no allocation for one
  frame, retry after a simulated allocation failure, and cleanup after a
  duplicate in a pipelined group. The flat seed in one frame takes the
  strict recovery path. Single-precision controls that fail to prime
  the cache continue synchronously.
- [Compute Sanitizer](evidence/capacity_sanitizer.txt) reported zero errors in
  memcheck and synccheck on the lifecycle controls. The timed frames match
  the reference mesh and hidden site IDs. Update counters are checked against the [earlier runs](evidence/resident_scatter_calls.jsonl).
  The [process resource records](evidence/resident_capacity_resources.jsonl)
  include the Python receiver. CUDA clocks were free to vary.
- The workload uses synthetic motion from two structures and fixed
  weights. The tests qualify the private session mechanism. Choosing a
  consumer default also requires held-out trajectories and complete
  consumer output measurements.

## Reproduction

Use [this manifest](evidence/capacity.sha256) at this revision.
The previous manifest belongs to commit `41c73e7`. Offline replay
uses the same scientific Python environment as the other comparisons.

```bash
sha256sum --quiet -c devguide/evidence/capacity.sha256
python -m benchmarks.device.capacity_report
python -m pytest --receptor=llm tests benchmarks
```

For fresh timings follow the [isolated build](whole_results.md#reproduction)
through the definition of `common`. Set `cna` and `qn` to the full
paths of the recorded inputs. Choose an available device by UUID.
Replace cores 10–13 with four available physical cores and check
device load and scheduler reservations before each run.

```bash
base=(-DTRX_PACKED_HINTS=4 -DTRX_FIXED_PEER -DTRX_NEIGHBORS
      -DTRX_RIDGE -DTRX_WAVE=64 -DTRX_HINTS=8 -DTRX_PACK_ONE)
build_completion() {
    local dir=$1 name=$2 start=$3 cut=$4
    shift 4
    "${nvcc[@]}" "${common[@]}" "${base[@]}" -DTRX_ELECT_UNTIL="$start" \
        -DTRX_LATE_WAVE=256 -DTRX_BLOCK_MARKS -DTRX_BATCH_BLOCKS=5 \
        -DTRX_WIDEN_AFTER="$cut" -DTRX_STAR_SHELL -DTRX_EARLY_READ \
        -DTRX_ROUND_VOTE "$@" -Xptxas=-v \
        "$dir/benchmarks/device/resident.cu" -o "$work/cuda/$name.so"
}
build_completion "$PWD" rotate 4096 8192
build_completion "$PWD" batch 4096 8192 -DTRX_DEFER_FINISH
rustc --edition 2024 -D warnings -C opt-level=3 --crate-type=cdylib \
    benchmarks/device/planner.rs -o "$work/cuda/planner.so"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -shared -fPIC \
    benchmarks/device/collect.cpp -o "$work/cuda/collect.so"
sha256sum "$work/import/trux/"*.so "$work/cuda/"*.so > "$work/frozen.sha256"
live_run() {
    local name=$1
    shift
    sha256sum --quiet -c "$work/frozen.sha256"
    nice -n 10 taskset -c 10-13 python "$@" > "$work/$name.jsonl"
}
for n in cna qn; do
    for mode in mixed double; do
        for kind in weighted ordinary; do
            flags=()
            if [[ $kind == weighted ]]; then flags=(--weighted); fi
            live_run "$n-$mode-$kind" -m benchmarks.device.capacity_bench "$work/cuda" "${!n}" --mode "$mode" "${flags[@]}"
            sleep 1
        done
    done
done
cat "$work"/{cna,qn}-{mixed,double}-{weighted,ordinary}.jsonl > "$work/live.jsonl"
live_run controls -m benchmarks.device.capacity_controls "$work/cuda"
sleep 2
for name in cna qn; do
    for mode in mixed double; do
        live_run "batch-$name-$mode" -m benchmarks.device.capacity_bench "$work/cuda" "${!name}" --interleaved --weighted --mode "$mode"
        sleep 2
    done
done
cat "$work"/batch-{cna,qn}-{mixed,double}.jsonl >"$work"/timed.jsonl
for name in cna qn; do
    nice -n 10 taskset -c 10-13 python -m benchmarks.device.capacity_cpu "${!name}" \
        > "$work/cpu-$name.jsonl"
done
cat "$work"/cpu-{cna,qn}.jsonl > "$work/cpu.jsonl"
python -m benchmarks.device.capacity_report --directory "$work"
```
