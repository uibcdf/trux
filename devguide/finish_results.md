# CUDA completion across several frames

18 December 2026 · Ixtlilton · Xeon E5-2630 v4 · RTX 2080 Ti · CUDA 12.9

## Decision

Use `TRX_DEFER_FINISH` as a candidate for multi-frame comparisons.
Keep the current build for individual updates and leave the public
CPU provider unchanged. Across 16 combinations, the median paired
chunk time per frame fell in **15**, while complete sessions improved
in **11** and live calls within those sessions improved in **3**.
With equal weight per combination the median savings were **1.41%**,
**1.07%** and **−0.93%**, respectively. The first two figures include
both GPU and hybrid runs and depend on the selected workloads.

All eight weighted combinations improved on chunks, by **0.87% to
1.81%**. Complete weighted sessions ranged from **0.37% slower** to
**1.66% faster**. Small differences can change sign across rotations.
Treat these as measurements on the two prepared structures. A useful
next test would dispatch separate compiled kernels for one row and
several rows, keeping the previous kernel intact for individual calls.

## What changed

In the [previous implementation](round_results.md) each block can read
the votes of its own row after committing the current insertions. Blocks
processing several frames on the same cooperative grid then wait once
more for the count of finished rows. The last block to finish can hold
up every other frame even when they could start their next proposal.

The [candidate](../benchmarks/device/wave.cuh) adds an opt-in
`TRX_DEFER_FINISH` switch to `TRX_ROUND_VOTE`. It reuses the next
proposal barrier to publish the count. No coordinates, weights, geometric
tests, recovery rules, buffer sizes or frame assignments change.

1. Every block in a row derives the same remaining count and failure flag
   from that row's immutable votes. On the transition to zero remaining
   sites, one thread increments the grid counter exactly once. This also
   covers a row that already failed in the serial prefix.
2. Retired rows propose nothing. They still participate in the next
   election or claim phase. As in the one-frame optimization, priorities
   and votes have separate storage. Every block passes a grid barrier
   before inspecting the completion counter.
3. The count includes all rows retired through the previous round. The
   next commit barrier prevents any further increment until the reads
   finish. Reaching the row count implies every block has zero sites
   left, so all blocks take the return together.

The trade-off is one final empty proposal. Excluding the initial grid
barrier, a launch with `R` commit rounds goes from `4R` to `3R + 2`
grid barriers during election and from `3R` to `2R + 1` in the later
claim phase. Very short launches can pay extra. A single row still exits
after its final votes. Single precision and audit builds retain the
original barriers. Audit kernels read shared failure state and perform
additional link checks. They provide independent construction counts
and cannot establish synchronization safety for the timed kernels.

## Matched streams

The [runner](../benchmarks/device/finish_bench.py) uses prescribed
displacements of two prepared structures, with a fixed vector of
weights or ordinary Delaunay geometry. It walks back and forth over the
same [reference frames](evidence/resident_chunk_inputs.jsonl). Each
session opens, seeds the candidate cache, takes three individual
updates, two chunks, three further individual updates and closes.
The [measurements](evidence/resident_finish.jsonl) include validation,
transfers, CUDA service, CPU work where applicable and owned NumPy
cells and hidden IDs. All outputs survive until independent checking
after close. Input construction, library loading and warmup are outside
the timer. Each build warms up on twelve seed calls before a rotation.

| Input | Sites | GPU capacity | Updates per chunk | Device bytes | Pinned bytes |
| --- | ---: | ---: | --- | ---: | ---: |
| 5CNA | 7,232 | 9 | 55 and 53 | 50,893,756 | 12,497,264 |
| 8GLV chain QN | 36,193 | 4 | 25 and 23 | 113,507,480 | 27,796,392 |

Each session reuses candidate IDs and two compact transfer slots.
The GPU route has one CPU core for service. The hybrid route shares
four cores between service and three geometry workers. Each chunk
gives its last three frames to CPU geometry. This keeps the split
identical between builds. Live calls go to the GPU on both routes.
Double and mixed use binary64 inputs. Mixed uses filtered lower
precision arithmetic with a binary64 retry path.

Each workload rotates the two builds and two routes through all
four positions, then repeats in reverse order. Each build and route has
eight sessions per workload. A pair compares builds in the same
rotation and route. Times in ms are medians. The chunk value divides
the two chunk times together by their total frame count. Live values
use the mean time of the six individual updates within each session.
Savings are medians of `100 × (1 − Defer / Round)` over matched pairs.
Parentheses count pairs in which Defer finished earlier. Ratios of
the displayed medians can differ from paired savings. The last column
counts pairs with the same SM frequency at session start. Clocks are
sampled again after close. The starting frequency matched in 117 of 128 pairs.
These samples cannot resolve clock changes within a call.

| Input | Arithmetic | Route | Round session | Defer session | Saving | Round chunk/frame | Defer chunk/frame | Saving | Live saving | Same MHz |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | mixed | GPU | 226.89 | 226.63 | -0.01% (4/8) | 1.58 | 1.55 | +1.39% (8/8) | -1.51% (1/8) | 8/8 |
| 5CNA weighted | mixed | Hybrid | 220.01 | 219.77 | -0.20% (4/8) | 1.49 | 1.47 | +1.79% (8/8) | +0.26% (5/8) | 8/8 |
| 8GLV QN weighted | mixed | GPU | 650.82 | 641.16 | +1.17% (6/8) | 9.54 | 9.50 | +1.81% (7/8) | -2.68% (2/8) | 7/8 |
| 8GLV QN weighted | mixed | Hybrid | 606.33 | 605.46 | +0.21% (6/8) | 8.78 | 8.70 | +1.33% (5/8) | -2.26% (3/8) | 7/8 |
| 5CNA weighted | double | GPU | 339.64 | 336.46 | +1.43% (5/8) | 2.52 | 2.49 | +1.04% (7/8) | +1.16% (5/8) | 8/8 |
| 5CNA weighted | double | Hybrid | 327.49 | 332.09 | -0.37% (4/8) | 2.40 | 2.38 | +0.87% (6/8) | -0.84% (3/8) | 8/8 |
| 8GLV QN weighted | double | GPU | 819.74 | 826.30 | +0.79% (4/8) | 12.69 | 12.58 | +1.44% (5/8) | -1.96% (2/8) | 7/8 |
| 8GLV QN weighted | double | Hybrid | 760.68 | 747.60 | +1.66% (5/8) | 11.38 | 11.15 | +1.58% (6/8) | -1.56% (3/8) | 7/8 |
| 5CNA ordinary | mixed | GPU | 231.80 | 225.91 | +2.04% (8/8) | 1.57 | 1.55 | +1.68% (8/8) | +0.52% (6/8) | 7/8 |
| 5CNA ordinary | mixed | Hybrid | 218.03 | 216.09 | +1.78% (6/8) | 1.49 | 1.46 | +2.02% (8/8) | -0.44% (2/8) | 8/8 |
| 8GLV QN ordinary | mixed | GPU | 661.21 | 638.19 | +2.97% (6/8) | 9.81 | 9.24 | +5.25% (7/8) | -4.14% (3/8) | 7/8 |
| 8GLV QN ordinary | mixed | Hybrid | 621.95 | 623.49 | -2.36% (4/8) | 9.13 | 9.10 | -0.97% (4/8) | -0.74% (4/8) | 7/8 |
| 5CNA ordinary | double | GPU | 338.06 | 336.65 | +0.97% (7/8) | 2.52 | 2.49 | +1.14% (8/8) | -0.52% (3/8) | 7/8 |
| 5CNA ordinary | double | Hybrid | 328.97 | 328.40 | -0.09% (4/8) | 2.41 | 2.38 | +1.38% (6/8) | -1.03% (0/8) | 7/8 |
| 8GLV QN ordinary | double | GPU | 827.18 | 819.85 | +1.92% (5/8) | 12.79 | 12.49 | +0.88% (4/8) | -2.77% (3/8) | 7/8 |
| 8GLV QN ordinary | double | Hybrid | 773.06 | 752.98 | +2.37% (6/8) | 11.65 | 11.19 | +3.08% (6/8) | -0.39% (4/8) | 7/8 |

## When CPU work extends a hybrid chunk

Separate the paired chunk saving by execution order. A late chunk
is one where the CPU suffix finished after GPU service. The two lag
columns sum that excess wall time in ms over all 16 chunks for the
given build. These observations include other activity on the shared
host. No slow trial is dropped.

| Input | Arithmetic | Forward saving | Reverse saving | Round late | Round lag | Defer late | Defer lag |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | mixed | +1.60% (4/4) | +1.86% (4/4) | 0/16 | 0.00 | 0/16 | 0.00 |
| 8GLV QN weighted | mixed | +0.81% (2/4) | +1.54% (3/4) | 2/16 | 83.53 | 1/16 | 4.48 |
| 5CNA weighted | double | +0.84% (3/4) | +1.00% (3/4) | 0/16 | 0.00 | 0/16 | 0.00 |
| 8GLV QN weighted | double | +2.00% (3/4) | +1.58% (3/4) | 0/16 | 0.00 | 0/16 | 0.00 |
| 5CNA ordinary | mixed | +2.02% (4/4) | +1.99% (4/4) | 0/16 | 0.00 | 0/16 | 0.00 |
| 8GLV QN ordinary | mixed | +3.89% (4/4) | -16.62% (0/4) | 5/16 | 252.23 | 5/16 | 394.34 |
| 5CNA ordinary | double | +1.38% (3/4) | +1.90% (3/4) | 0/16 | 0.00 | 0/16 | 0.00 |
| 8GLV QN ordinary | double | +2.25% (3/4) | +4.21% (3/4) | 2/16 | 46.82 | 1/16 | 5.89 |

In ordinary mixed QN the CPU finished before device service for all
forward chunks. In the reverse run CPU work extended five chunks on each
build. The extra time summed to 252 ms on Round and 394 ms on Defer.
This limits what the hybrid wall times can tell us about the kernel.

## Individual updates in isolation

The [separate run](evidence/resident_finish_calls.jsonl) uses the
[earlier latency protocol](round_results.md#individual-updates).
One CPU core services CUDA. The runner warms up for a second and
uses two uncompressed transfer slots with capacity for nine frames
on 5CNA or three on QN. It refills a single coordinate array for
12 QN or 36 5CNA updates after seeding. Three repetitions exercise
both orders for six matched pairs. Times are medians of the six
session medians in ms. The p95 uses nearest rank over all timed
updates for the given build and workload.

| Input | Arithmetic | Round | Defer | Saving | Round p95 | Defer p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | double | 7.67 | 7.68 | -0.37% (2/6) | 7.95 | 7.93 |
| 5CNA ordinary | mixed | 6.17 | 6.18 | +0.19% (3/6) | 6.37 | 6.36 |
| 5CNA weighted | double | 7.73 | 7.74 | +0.16% (3/6) | 7.93 | 7.87 |
| 5CNA weighted | mixed | 6.22 | 6.22 | +0.07% (3/6) | 6.39 | 6.43 |
| 8GLV QN ordinary | double | 22.45 | 22.31 | +0.94% (5/6) | 22.93 | 22.95 |
| 8GLV QN ordinary | mixed | 17.42 | 17.34 | +0.89% (4/6) | 19.97 | 20.06 |
| 8GLV QN weighted | double | 20.57 | 20.64 | -0.37% (3/6) | 22.95 | 22.64 |
| 8GLV QN weighted | mixed | 19.28 | 19.50 | -1.66% (2/6) | 19.97 | 19.85 |

Across 96 sessions, all 2,304 individual updates and 96 seeds
matched the expected geometry and recovery counts. The latency
change ranged from a **1.66% cost** to a **0.94% saving**. Single-row
control flow still ends at the same point in both builds. Recompiling
a common kernel can affect code generation even for one row.
The results give no consistent reason to change the latency build.

## Controls and limits

- All 21,760 frame results, including the 256 seeds, matched after
  close. The 256 hybrid chunks used all three CPU workers with
  measured overlap. These timings included 768 CPU frames and
  required no recovery. A separate set of controls exercises failures.
- All 100 CPU reference frames were regenerated using T-Rux and
  SciPy/Qhull. For weighted QN frame 9 the [integer check](../benchmarks/device/hint_reference.py)
  verified two disputed cells with 72,378 tests and found witnesses
  against three extra cells. Centering Qhull's input agreed with T-Rux.
- The [complete inputs](evidence/resident_finish_checks.jsonl) cover
  binary32 and binary64 sources, with and without weights. The
  [wide-grid controls](evidence/resident_finish_controls.jsonl) and
  [session tests](evidence/resident_finish_sessions.jsonl) check partial
  rows, retries, clipped launches, recovery and memory requirements.
  The [hybrid controls](evidence/resident_finish_hybrid.jsonl) cover
  single, mixed and double arithmetic with one to three workers,
  zero to two transfer slots and candidate reuse both on and off.
- The [shifted tests](evidence/resident_finish_abnormal.jsonl) inject
  duplicates into a single row or either of two rows. The
  [nine-row tests](evidence/resident_finish_drain.jsonl) exercise
  successful, alternating failed and entirely failed batches.
  They check statuses, mesh orientation, hidden IDs and packed
  ranges at step sizes 1, 65 and 418. They exercise the regular
  election and a shifted transition to the later claim phase.
- [Compute Sanitizer](evidence/finish_sanitizer.txt) reported zero
  errors in memcheck and synccheck and zero shared-memory hazards
  in racecheck for the two-row, 291-site weighted mixed case. These
  tools do not rule out global-memory races. The grid barriers and
  separate vote storage are essential to the argument above.
- [Monitor records](evidence/resident_finish_resources.jsonl) show
  peak sampled process-tree RSS of 763.4 MiB for the interleaved
  comparisons, including retained results. The GPU SM clock samples
  ranged from 1,350 to 1,935 MHz. The validation of the independent
  references used a core on the other socket during part of the
  forward rotation.

This is one device and two short synthetic paths. The measurements do
not establish long-term throughput, portability, performance on recorded
trajectories or the cost of a complete TopoMT or OpenCASTp analysis.

## Reproduction

Use the [manifest](evidence/finish.sha256) from this revision.
The earlier `placement.sha256` corresponds to `85afe5e`. For offline
checks, load the matching CPU extension, NumPy and SciPy.

```bash
sha256sum --quiet -c devguide/evidence/finish.sha256
python -m benchmarks.device.finish_report
python -m pytest --receptor=llm tests benchmarks
```

For a new run, follow [isolated setup](whole_results.md#reproduction)
through the definition of `common`. Use a new Cargo target and scratch
directory. Set `qn` and `cna` to the absolute paths of
`8glv-QN-input.npz` and `5cna-input.npz`. Select one idle card by UUID
in `CUDA_VISIBLE_DEVICES`. The runner queries NVML. Check jobs, GPU use,
reservations and host load before each run. Adjust cores 10–13 to
available physical cores. Keep fresh results in scratch. The Round
control uses the prior CUDA source, and both audit builds use this
revision with the extra checks enabled.

```bash
mkdir -p "$work/base"
git archive 85afe5e benchmarks/device | tar -xC "$work/base"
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
build_completion "$work/base" round 4096 8192
build_completion "$PWD" defer 4096 8192 -DTRX_DEFER_FINISH
build_completion "$PWD" smoke 33 161 -DTRX_DEFER_FINISH
build_completion "$PWD" audit_defer 4096 8192 -DTRX_DEFER_FINISH -DTRX_AUDIT
build_completion "$PWD" audit_round 4096 8192 -DTRX_AUDIT
g++ -std=c++17 -O3 -Wall -Wextra -Werror -shared -fPIC \
    benchmarks/device/collect.cpp -o "$work/cuda/collect.so"
sha256sum "$work/import/trux/"*.so "$work/cuda/"*.so > "$work/frozen.sha256"
live_run() {
    local name=$1
    shift
    sha256sum --quiet -c "$work/frozen.sha256"
    nice -n 10 taskset -c 10-13 python "$@" > "$work/$name.jsonl"
}
live_run smoke -m benchmarks.device.span_controls "$work/cuda" --smoke
live_run one -m benchmarks.device.round_controls "$work/cuda" --single-row
live_run abnormal -m benchmarks.device.round_controls "$work/cuda"
sleep 3
live_run sessions -m benchmarks.device.elect_sessions "$work/cuda" --sites 8705 --builds round defer
sleep 3
live_run controls -m benchmarks.device.span_controls "$work/cuda" --builds round defer
for name in qn cna; do
  for kind in weighted ordinary; do
    flags=()
    if [[ $kind == weighted ]]; then flags=(--weighted); fi
    live_run "check-$name-$kind" -m benchmarks.device.whole --directory "$work/cuda" --input "${!name}" "${flags[@]}" --builds round defer --bits 64 32 --audit --repeats 1
    sleep 4
  done
done
live_run hybrid -c '
from pathlib import Path
from sys import argv
from benchmarks.device.collect import Collector
from benchmarks.device.sustain_controls import run
directory = Path(argv[1])
run(directory, build="defer", collect=Collector(directory / "collect.so"))
' "$work/cuda"
cat "$work"/check-{qn,cna}-{weighted,ordinary}.jsonl > "$work/checks.jsonl"
for name in qn cna; do
    python -m benchmarks.device.chunk_inputs "${!name}" --weighted > "$work/ref-$name-weighted.jsonl"
    python -m benchmarks.device.chunk_inputs "${!name}" > "$work/ref-$name-ordinary.jsonl"
done
cat "$work"/ref-{qn,cna}-{weighted,ordinary}.jsonl > "$work/refs.jsonl"
for dir in forward reverse; do
  reverse=()
  if [[ $dir == reverse ]]; then reverse=(--reverse); fi
  for kind in weighted ordinary; do
    flags=()
    if [[ $kind == weighted ]]; then flags=(--weighted); fi
    for mode in mixed double; do
      for name in cna qn; do
        live_run "timed-$dir-$kind-$mode-$name" -m benchmarks.device.finish_bench "$work/cuda" "${!name}" "${flags[@]}" --mode "$mode" "${reverse[@]}"
        sleep 5
      done
    done
  done
done
cat "$work"/timed-{forward,reverse}-{weighted,ordinary}-{mixed,double}-{cna,qn}.jsonl > "$work/timed.jsonl"
live_run drain -m benchmarks.device.finish_controls "$work/cuda"
for tool in memcheck synccheck racecheck; do
    sha256sum --quiet -c "$work/frozen.sha256"
    nice -n 10 taskset -c 12 /opt/apps/cuda/12.2.2/bin/compute-sanitizer \
        --tool "$tool" --error-exitcode 1 python -m benchmarks.device.span_controls \
        "$work/cuda" --smoke > "$work/$tool.jsonl"
done
for name in qn cna; do
  for kind in weighted ordinary; do
    weights=()
    if [[ $kind == weighted ]]; then weights=(--weighted); fi
    for mode in mixed double; do
      flags=()
      if [[ $mode == double ]]; then flags=(--reverse); fi
      live_run "calls-$name-$kind-$mode" -m benchmarks.device.insertion_bench "$work/cuda" "${!name}" "${weights[@]}" --mode "$mode" --builds round defer --repeat 3 "${flags[@]}"
      sleep 4
    done
  done
done
cat "$work"/calls-{qn,cna}-{weighted,ordinary}-{mixed,double}.jsonl > "$work/calls.jsonl"
python -m benchmarks.device.finish_report --directory "$work"
```
