# Disjoint CPU masks for CUDA service and CPU geometry

18 December 2026 · Ixtlilton · Xeon E5-2630 v4 · RTX 2080 Ti · CUDA 12.9

## Decision

Keep the existing common mask. With fixed assignments, separate
masks reduced paired session time by **0.51%** on QN and increased
it by **0.68%** on 5CNA. With Steady the corresponding changes
were a **0.60%** saving and a **0.63%** cost. The effect varies
with the input. Keep this Linux option in the private benchmark.
Public execution and client affinity settings are unchanged.

## Comparison

The [round study](rounds_results.md) showed that CPU geometry
sometimes finished after CUDA service. This experiment keeps the
same four physical cores on a single NUMA node. It tests whether
a different choice of Linux thread affinity improves elapsed time.

- **Common** gives the caller and all three geometry workers the
  same four-core mask.
- **Separate** restricts the CUDA caller to core 10 during chunk
  service. Geometry tasks may run on any of cores 11–13. The
  [runner](../benchmarks/device/sustain_bench.py) checks the masks
  and restores the caller's prior mask and pool in a `finally`
  block. Each worker restores its own prior mask when its task ends.
  Affinity is local to these threads. Other processes can use
  the same cores.

We selected two rounds for 5CNA and one for QN using the earlier
results. These fixed controls assign the same frames to the CPU
under both placements. Steady receives the same explicit limit of
three workers, but can change the frame split as it learns from
the measured times. The [records](evidence/resident_placement.jsonl)
use the constant pattern from the round study with six chunks of
synthetic motion, fixed weights, mixed arithmetic and identical
native and CUDA binaries. Chunks contain 344 updates in total
for 5CNA and 164 for QN. Each session includes one additional seed.

## Results

Session medians include setup, seed, all six chunks, affinity
changes, input checks, construction, transfers, materialization
and close. CUDA warmup and verification after close are outside
the timer. Savings give the median of
`100 × (1 − Separate / Common)` over four matched pairs.
Parentheses count pairs where Separate finished earlier.

| Input | Policy | Common (ms) | Separate (ms) | Saving |
| --- | --- | ---: | ---: | ---: |
| 5CNA weighted | two | 519.37 | 514.53 | -0.68% (2/4) |
| 8GLV QN weighted | one | 1398.75 | 1391.19 | +0.51% (3/4) |
| 5CNA weighted | steady | 516.80 | 519.14 | -0.63% (1/4) |
| 8GLV QN weighted | steady | 1413.53 | 1388.50 | +0.60% (2/4) |

CPU counts frames built on the host. Late counts calls where CPU
work ended after device service. Lag and join are means over all
24 chunks. Lag ends with the last host construction. Join includes
collection in frame order. Throughput uses median updated frames
per second over the entire session. Chunk p95 uses the nearest rank.

| Input | Policy | Placement | CPU | Late | Lag (ms) | Join (ms) | Frames/s | p95 chunk (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | two | Common | 144 | 4/24 | 1.811 | 1.830 | 662.3 | 91.63 |
| 5CNA weighted | two | Separate | 144 | 4/24 | 2.164 | 2.191 | 668.6 | 89.69 |
| 8GLV QN weighted | one | Common | 72 | 2/24 | 5.301 | 5.318 | 117.3 | 252.11 |
| 8GLV QN weighted | one | Separate | 72 | 2/24 | 2.083 | 2.103 | 117.9 | 240.77 |
| 5CNA weighted | steady | Common | 123 | 0/24 | 0.000 | 0.012 | 665.6 | 86.02 |
| 5CNA weighted | steady | Separate | 111 | 1/24 | 0.034 | 0.050 | 662.6 | 86.44 |
| 8GLV QN weighted | steady | Common | 66 | 1/24 | 1.102 | 1.115 | 116.0 | 259.32 |
| 8GLV QN weighted | steady | Separate | 69 | 1/24 | 1.417 | 1.433 | 118.1 | 239.42 |

With the fixed assignments, both placements produced the same
number of late CPU completions. On QN mean lag fell from 5.301 to
2.083 ms with separate masks. On 5CNA it increased from 1.811 to
2.164 ms. The median of paired savings can have a different sign
from the difference between session medians. Each estimate here
uses only four pairs on one shared machine with synthetic motion.

## Validation

All 32 timed sessions returned 8,160 meshes including seeds and
repeated frames. No timed frame required recovery. We checked
orientation, complete cells, hidden IDs and frame order after
close against the same independently regenerated CPU and Qhull
references as the [round study](rounds_results.md#controls-and-limits).
[Replay](../benchmarks/device/placement_report.py) checks the
CPU sets, policies, worker limits, timing bounds, assignments,
allocations, identities of the binaries and geometry digests.

The [180 controls](evidence/resident_placement_controls.jsonl)
apply the separate masks during normal processing, strict recovery
and reuse. They exercise Steady with one to three workers, ordinary
and weighted inputs, all three precisions, different transfer
layouts and candidate reuse on and off. Tests also force worker,
device and affinity errors and check restoration of the original
pool and masks. [Resource records](evidence/resident_placement_resources.jsonl)
show peak sampled process-tree RSS of 1,243.5 MiB including
retained arrays. The two placements reserve equal CUDA and pinned
buffers for each input.

## Reproduction

Use the [manifest](evidence/placement.sha256) for this revision.
The original round study belongs to `8e255e4`. Replaying either
study requires NumPy, SciPy and the matching native extension.

```bash
sha256sum --quiet -c devguide/evidence/placement.sha256
python -m benchmarks.device.placement_report
python -m benchmarks.device.rounds_report
python -m pytest --receptor=llm tests benchmarks
```

For a fresh run, use the [transfer build instructions](transfer_results.md#reproduction)
through the definition of `live_run`. Use a new scratch directory
and Cargo target. Select four available physical cores and an idle
GPU by UUID. Check jobs, reservations, host load and frozen binaries
before each run. Generate the weighted references once in scratch.
The checker reads these along with the new controls and timings.

```bash
python -m benchmarks.device.chunk_inputs "$qn" --weighted > "$work/ref-qn.jsonl"
python -m benchmarks.device.chunk_inputs "$cna" --weighted > "$work/ref-cna.jsonl"
sleep 8
live_run ct -m benchmarks.device.group_bench "$work/cuda" "$cna" --placement two --weighted --widths 9
sleep 5
live_run qa -m benchmarks.device.group_bench "$work/cuda" "$qn" --placement steady --weighted --widths 4
sleep 5
live_run ca -m benchmarks.device.group_bench "$work/cuda" "$cna" --placement steady --weighted --widths 9
sleep 5
live_run qo -m benchmarks.device.group_bench "$work/cuda" "$qn" --placement one --weighted --widths 4
sleep 6
live_run pc -m benchmarks.device.worker_controls "$work/cuda" --placement
sleep 6
live_run ca-r -m benchmarks.device.group_bench "$work/cuda" "$cna" --placement steady --weighted --widths 9 --reverse
sleep 6
live_run qo-r -m benchmarks.device.group_bench "$work/cuda" "$qn" --placement one --weighted --widths 4 --reverse
sleep 5
live_run ct-r -m benchmarks.device.group_bench "$work/cuda" "$cna" --placement two --weighted --widths 9 --reverse
sleep 6
live_run qa-r -m benchmarks.device.group_bench "$work/cuda" "$qn" --placement steady --weighted --widths 4 --reverse
python -m benchmarks.device.placement_report --directory "$work"
```
