# Separate CUDA kernels for live calls and chunks

18 December 2026 · Ixtlilton · Xeon E5-2630 v4 · RTX 2080 Ti · CUDA 12.9

## Decision

Keep Split as an opt-in experiment. It preserves the two parent
kernels in one library and selects the intended instructions. It did
not consistently improve the combined cost of live calls and chunks.

Relative to Round, Split reduced the median paired chunk time per
frame in **13 of 16** cases. The median of those 16 savings was
**1.35%**. Whole sessions improved in **12 of 16**, with a median
saving of **0.65%**. The mean time of the six interleaved live calls
per session increased by a median of **0.63%**. Each combination
of input, weighting, precision and route receives equal weight.

Defer already uses the batch policy. Against that control, Split
increased chunk time by a median of **0.23%** and session time by
**0.30%**. The live-call difference was close to zero. Machine code
identity alone cannot predict wall time. Test continuous delivery
under sustained load before selecting a dispatch policy.

## Which kernel ran

The [earlier experiment](finish_results.md) saved a grid barrier during
batch construction. It also changed the compiled instructions for
individual updates. This experiment keeps both sets of instructions
in one device library. Each [cooperative phase](../benchmarks/device/wave.cuh)
selects its kernel before asking CUDA how many blocks fit. Occupancy
and the actual launch therefore refer to the same kernel.

| Build | One submitted frame | Multiple submitted frames |
| --- | --- | --- |
| Round | Original round votes | Original completion barrier |
| Defer | Early return in the deferred build | Reuse the next proposal barrier |
| Split | Round kernel | Defer kernel |

This selection applies to double and mixed arithmetic. The switch
uses the number of frames in the current submission. A session may
reserve more slots. A single row at the end of a grid split within a
larger submission can still return at its last commit. Single precision
and audit builds always keep the original synchronization.

- [Binary comparison](../benchmarks/device/split_code.py) extracts the
  SM 75 device objects from all three libraries and hashes each wave
  kernel's machine code. All ten [sections](evidence/resident_split_code.jsonl)
  in Split match the intended control byte for byte. There are two
  common single-precision kernels. For both double and mixed there
  are two phases for each of two completion policies. The complete
  libraries occupy 2,824,008 bytes for Round, 2,819,912 for Defer
  and 3,570,024 for Split. Split has the same device and pinned
  workspace sizes as its parents.
- The [CUPTI probe](../benchmarks/device/split_trace.cpp) subscribed
  to cooperative launches from the same Split binary in a separate
  process. The [trace](evidence/resident_split_trace.jsonl) contains
  60 launches. With capacity two, each [case](../benchmarks/device/split_trace.py)
  performed one individual update, a five-frame chunk split into
  groups of two, two and one, then a final individual update.
  The 4,097-site input exercises both election and claim kernels.
  The symbol and grid shape matched every expected launch across
  all three arithmetic modes with and without weights. All geometry
  checks ran after close. No timing process loaded the probe.
- Rebuilding both original policies from the modified source without
  `TRX_SPLIT_FINISH` reproduced the six wave sections of each control.
  The older configuration without `TRX_ROUND_VOTE` also compiled.
  These compatibility builds were separate from the timed controls.

## Interleaved sessions

Use the [same fixed-weight or ordinary inputs](finish_results.md#matched-streams)
and timing boundaries as the earlier study. Both methods receive
an initial frame, three individual calls, two chunks, three individual
calls and close. The GPU route uses one CPU core for service. The
hybrid route uses three additional CPU workers for the last three
frames of each chunk. Both use two compact transfer slots and the
same saved candidate IDs within each session. 5CNA uses capacity
nine and chunks of 55 and 53 frames. 8GLV chain QN uses capacity
four and chunks of 25 and 23 frames.

The [runner](../benchmarks/device/finish_bench.py) warms each build
on twelve seed calls. Each rotation compares all three builds within
each route. For mixed arithmetic, reversing the order of both builds
and routes on the second pass covers all six permutations of the
builds. Double uses the three cyclic permutations on the first pass.
Its estimates have fewer samples. Only compare builds within a
given workload and rotation.

Each time is a median in milliseconds. Each saving is the median of
`100 × (1 − Split / control)` computed on paired observations. The
counts show how often Split finished earlier. The displayed medians
can give a different ratio. The live column compares the mean cost
of the six individual calls within a session against Round. The last
column counts triples with equal initial SM clocks. The two clock
samples per session cannot resolve changes during each call.

| Input | Arithmetic | Route | Round | Defer | Split | Saved vs Round | Saved vs Defer | Live vs Round | Same MHz |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | mixed | GPU | 226.25 | 220.58 | 223.07 | +0.73% (4/6) | -0.52% (2/6) | -0.53% (1/6) | 6/6 |
| 5CNA weighted | mixed | Hybrid | 219.24 | 215.10 | 218.08 | +1.63% (4/6) | -1.14% (3/6) | +0.13% (3/6) | 6/6 |
| 8GLV QN weighted | mixed | GPU | 626.81 | 627.77 | 638.56 | -1.39% (2/6) | -1.16% (2/6) | -2.10% (2/6) | 5/6 |
| 8GLV QN weighted | mixed | Hybrid | 609.21 | 593.32 | 587.89 | +3.89% (4/6) | +2.44% (4/6) | +0.52% (3/6) | 5/6 |
| 5CNA weighted | double | GPU | 341.41 | 341.28 | 334.38 | +0.16% (2/3) | +2.02% (2/3) | -0.32% (1/3) | 3/3 |
| 5CNA weighted | double | Hybrid | 325.96 | 325.60 | 323.56 | +0.30% (2/3) | -1.07% (1/3) | -0.81% (0/3) | 3/3 |
| 8GLV QN weighted | double | GPU | 789.15 | 809.76 | 830.95 | -5.24% (0/3) | -1.92% (1/3) | -3.74% (0/3) | 2/3 |
| 8GLV QN weighted | double | Hybrid | 776.85 | 751.24 | 766.15 | +1.98% (2/3) | -4.46% (1/3) | +0.22% (2/3) | 3/3 |
| 5CNA ordinary | mixed | GPU | 225.46 | 222.23 | 224.10 | +0.42% (4/6) | +0.33% (4/6) | -1.44% (1/6) | 6/6 |
| 5CNA ordinary | mixed | Hybrid | 214.77 | 219.70 | 216.77 | -0.14% (3/6) | +0.25% (4/6) | -1.36% (2/6) | 6/6 |
| 8GLV QN ordinary | mixed | GPU | 641.31 | 637.83 | 639.24 | +0.56% (3/6) | -0.18% (3/6) | -2.02% (2/6) | 5/6 |
| 8GLV QN ordinary | mixed | Hybrid | 608.34 | 610.54 | 592.68 | +3.55% (4/6) | +0.84% (4/6) | -0.74% (2/6) | 5/6 |
| 5CNA ordinary | double | GPU | 337.43 | 331.73 | 333.12 | +0.89% (2/3) | -0.42% (0/3) | -0.22% (1/3) | 3/3 |
| 5CNA ordinary | double | Hybrid | 326.89 | 318.77 | 318.65 | +2.52% (2/3) | +0.04% (2/3) | +1.98% (2/3) | 2/3 |
| 8GLV QN ordinary | double | GPU | 803.60 | 827.25 | 820.65 | -3.10% (1/3) | -0.16% (1/3) | -4.51% (1/3) | 2/3 |
| 8GLV QN ordinary | double | Hybrid | 754.68 | 745.51 | 757.74 | +1.70% (2/3) | -2.31% (1/3) | +1.67% (2/3) | 3/3 |

## Chunk time per frame

Divide the sum of the two chunk times by their total frame count.
Times include validation, CPU work where applicable, CUDA execution,
transfers and materialization of owned cells and hidden-site IDs.
After close, every result is checked against its own reference.
All [trials](evidence/resident_split.jsonl) are retained.

| Input | Arithmetic | Route | Round | Defer | Split | Saved vs Round | Saved vs Defer |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | mixed | GPU | 1.57 | 1.53 | 1.53 | +1.65% (5/6) | -0.09% (1/6) |
| 5CNA weighted | mixed | Hybrid | 1.49 | 1.46 | 1.46 | +1.93% (5/6) | -0.09% (3/6) |
| 8GLV QN weighted | mixed | GPU | 9.25 | 9.28 | 9.50 | -1.29% (2/6) | -1.96% (2/6) |
| 8GLV QN weighted | mixed | Hybrid | 8.75 | 8.38 | 8.32 | +3.05% (4/6) | -0.63% (3/6) |
| 5CNA weighted | double | GPU | 2.50 | 2.47 | 2.48 | +0.88% (3/3) | -0.31% (0/3) |
| 5CNA weighted | double | Hybrid | 2.39 | 2.36 | 2.37 | +0.89% (3/3) | -0.38% (0/3) |
| 8GLV QN weighted | double | GPU | 12.23 | 12.35 | 12.91 | -4.79% (0/3) | -2.47% (1/3) |
| 8GLV QN weighted | double | Hybrid | 11.72 | 10.99 | 11.47 | +1.23% (2/3) | -5.61% (0/3) |
| 5CNA ordinary | mixed | GPU | 1.57 | 1.53 | 1.53 | +1.36% (5/6) | -0.21% (2/6) |
| 5CNA ordinary | mixed | Hybrid | 1.48 | 1.46 | 1.46 | +1.33% (6/6) | -0.24% (2/6) |
| 8GLV QN ordinary | mixed | GPU | 9.61 | 9.54 | 9.45 | +1.79% (4/6) | +0.07% (3/6) |
| 8GLV QN ordinary | mixed | Hybrid | 8.76 | 8.78 | 8.73 | +2.20% (4/6) | -0.20% (3/6) |
| 5CNA ordinary | double | GPU | 2.50 | 2.47 | 2.48 | +1.07% (3/3) | -0.03% (1/3) |
| 5CNA ordinary | double | Hybrid | 2.39 | 2.35 | 2.35 | +1.65% (3/3) | +0.16% (2/3) |
| 8GLV QN ordinary | double | GPU | 12.32 | 12.68 | 12.62 | -2.36% (1/3) | +0.49% (3/3) |
| 8GLV QN ordinary | double | Hybrid | 11.17 | 11.15 | 11.16 | +3.55% (2/3) | -2.36% (1/3) |

## Individual updates in isolation

The [latency comparison](evidence/resident_split_calls.jsonl) follows
the [same protocol](finish_results.md#individual-updates-in-isolation) as the
earlier study. One core services CUDA. The runner repeatedly refills
one array after the seed. Each session includes 12 updates for QN
or 36 for 5CNA. The table gives the median of six session medians,
their paired savings and nearest-rank p95 across the timed calls,
in milliseconds. Input refill and independent verification fall
outside the call timer.

| Input | Arithmetic | Round | Split | Saved vs Round | Round p95 | Split p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | double | 7.65 | 7.65 | +0.01% (3/6) | 7.86 | 7.82 |
| 5CNA ordinary | mixed | 6.00 | 6.00 | -0.43% (2/6) | 6.26 | 6.23 |
| 5CNA weighted | double | 7.45 | 7.52 | -0.58% (1/6) | 7.83 | 7.88 |
| 5CNA weighted | mixed | 6.14 | 6.15 | -0.21% (1/6) | 6.35 | 6.28 |
| 8GLV QN ordinary | double | 22.19 | 22.17 | -0.47% (3/6) | 22.72 | 23.16 |
| 8GLV QN ordinary | mixed | 19.07 | 19.06 | -0.05% (3/6) | 19.48 | 19.56 |
| 8GLV QN weighted | double | 22.27 | 22.22 | +0.67% (3/6) | 23.07 | 22.75 |
| 8GLV QN weighted | mixed | 19.17 | 19.30 | -1.25% (1/6) | 19.85 | 20.35 |

Paired changes ranged from a 0.67% improvement to a 1.25% increase
in latency. The larger penalty was on weighted QN with mixed
arithmetic. There is no consistent latency gain on these streams.

## Validation and limits

- The 100 CPU reference frames were regenerated using T-Rux and
  SciPy/Qhull. The [previous integer check](finish_results.md#controls-and-limits)
  reproduced the known weighted disagreement at QN frame 9.
  All 18,360 results from 216 interleaved sessions and all 2,400
  results from 96 latency sessions, including seeds, matched after
  close. No timed submission required recovery.
- [Construction audits](evidence/resident_split_checks.jsonl) cover
  both binary32 and binary64 source arrays on both structures,
  weighted and ordinary. [Session tests](evidence/resident_split_sessions.jsonl)
  and [hybrid controls](evidence/resident_split_hybrid.jsonl) cover
  single, mixed and double arithmetic. The audit build retains
  extra synchronization. Its counts provide a construction control.
- [Partial launches](evidence/resident_split_controls.jsonl),
  [duplicate failures](evidence/resident_split_abnormal.jsonl)
  and [nine-row batches](evidence/resident_split_drain.jsonl) check
  failure isolation, packing and geometry. The previous
  [sanitizer run](finish_results.md#controls-and-limits) applies to
  the earlier build. This experiment checks the selector separately.
- The [monitor](evidence/resident_split_resources.jsonl) recorded a
  peak sampled process-tree RSS of 772.7 MiB for the interleaved
  comparisons. The SM clock samples ranged from 1,350 to 1,935 MHz.
  The three starting clocks matched in 65 of 72 triples. CPU work
  finished after GPU service in five of 216 hybrid chunks.
  One core on the other socket ran compatibility builds during part
  of the first pass.
  These timings cover synthetic displacements on one shared host.
  They cannot establish performance on recorded trajectories, other
  devices or complete client analyses. The public CPU provider and
  default build are unchanged.

## Reproduction

Use the [split manifest](evidence/split.sha256) at this revision.
The earlier `finish.sha256` belongs to `bb843c4`. Offline replay
requires the matching CPU extension, NumPy and SciPy. It checks the
saved hashes and traces, and requires no profiling libraries or GPU.

```bash
sha256sum --quiet -c devguide/evidence/split.sha256
python -m benchmarks.device.split_report
python -m pytest --receptor=llm tests benchmarks
```

For fresh measurements use the [isolated build](whole_results.md#reproduction)
through the definition of `common`. Set `qn` and `cna` to the full
paths to `8glv-QN-input.npz` and `5cna-input.npz`. Select an idle
device by UUID with `CUDA_VISIBLE_DEVICES` and four available physical
cores in place of 10–13. Check jobs, reservations and machine load
before each run. Keep fresh results in scratch. The binary comparison
uses GNU readelf, the SM 75 target and the CUDA template symbol format
of these builds. The trace needs CUPTI and runs in its own process.

```bash
mkdir -p "$work/base"
git archive bb843c4 benchmarks/device | tar -xC "$work/base"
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
build_completion "$work/base" defer 4096 8192 -DTRX_DEFER_FINISH
build_completion "$work/base" audit_round 4096 8192 -DTRX_AUDIT
split=(-DTRX_DEFER_FINISH -DTRX_SPLIT_FINISH)
build_completion "$PWD" split 4096 8192 "${split[@]}"
build_completion "$PWD" smoke 33 161 "${split[@]}"
build_completion "$PWD" audit_split 4096 8192 "${split[@]}" -DTRX_AUDIT
toolkit=/opt/apps/cuda/12.2.2
cupti=$toolkit/extras/CUPTI
g++ -std=c++17 -Wall -Wextra -Werror -fPIC -shared -O2 \
    -isystem "$toolkit/include" -isystem "$cupti/include" \
    benchmarks/device/split_trace.cpp -L"$cupti/lib64" -Wl,-rpath,"$cupti/lib64" \
    -lcupti -o "$work/cuda/trace.so"
python -m benchmarks.device.split_code "$work/cuda" \
    --cuobjdump "$toolkit/bin/cuobjdump" > "$work/code.jsonl"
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
live_run sessions -m benchmarks.device.elect_sessions "$work/cuda" --sites 8705 --builds round split
sleep 3
live_run controls -m benchmarks.device.span_controls "$work/cuda" --builds round split
for name in qn cna; do
  for kind in weighted ordinary; do
    flags=()
    if [[ $kind == weighted ]]; then flags=(--weighted); fi
    live_run "check-$name-$kind" -m benchmarks.device.whole --directory "$work/cuda" --input "${!name}" "${flags[@]}" --builds round split --bits 64 32 --audit --repeats 1
    sleep 4
  done
done
live_run hybrid -c '
from pathlib import Path
from sys import argv
from benchmarks.device.collect import Collector
from benchmarks.device.sustain_controls import run
directory = Path(argv[1])
run(directory, build="split", collect=Collector(directory / "collect.so"))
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
      if [[ $dir == reverse && $mode == double ]]; then continue; fi
      for name in cna qn; do
        live_run "timed-$dir-$kind-$mode-$name" -m benchmarks.device.finish_bench "$work/cuda" --split "${!name}" "${flags[@]}" --mode "$mode" "${reverse[@]}"
        sleep 5
      done
    done
  done
done
cat "$work"/timed-forward-{weighted,ordinary}-{mixed,double}-{cna,qn}.jsonl \
    "$work"/timed-reverse-{weighted,ordinary}-mixed-{cna,qn}.jsonl > "$work/timed.jsonl"
live_run drain -m benchmarks.device.finish_controls "$work/cuda" --build split
live_run trace -m benchmarks.device.split_trace "$work/cuda" "$work/code.jsonl"
for name in qn cna; do
  for kind in weighted ordinary; do
    weights=()
    if [[ $kind == weighted ]]; then weights=(--weighted); fi
    for mode in mixed double; do
      flags=()
      if [[ $mode == double ]]; then flags=(--reverse); fi
      live_run "calls-$name-$kind-$mode" -m benchmarks.device.insertion_bench "$work/cuda" "${!name}" "${weights[@]}" --mode "$mode" --builds round split --repeat 3 "${flags[@]}"
      sleep 4
    done
  done
done
cat "$work"/calls-{qn,cna}-{weighted,ordinary}-{mixed,double}.jsonl > "$work/calls.jsonl"
python -m benchmarks.device.split_report --directory "$work"
```
