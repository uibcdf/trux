# How many CPU rounds fit during CUDA service?

18 December 2026 · Ixtlilton · Xeon E5-2630 v4 · RTX 2080 Ti · CUDA 12.9

## Decision

Keep Steady when the caller knows the CPU limit. It finished CPU
geometry before the CUDA call returned on 191 of 192 chunks. Adding
a 15% margin changed the decision on 15 calls in 5CNA and none on
8GLV QN. Across all four cases its median paired session savings
against Steady ranged from −0.27% to +0.33%. Keep the margin as a
private comparison. The public CPU package and client defaults
are unchanged.

Forcing two rounds instead of one saved a paired median **3.28%**
of session time on 5CNA with three workers and **1.37%** with
changing limits. On QN the second round lost every one of the
96 paired chunks. One round saved **34.88%** and **30.52%**
of session time respectively against two. Those savings compare
the two fixed controls. Steady already avoided a second round on QN.

## What was measured

The [startup study](overlap_results.md) found that correctly
estimating available workers could still leave a slow final CPU
frame. Its CPU and GPU spans had different starting points. This
experiment records timestamps relative to the start of device
service and gives **every** hybrid policy the actual worker limit.

Each call sends a prefix to the GPU and a suffix to a CPU pool. A
round budgets one frame per worker. Workers take queued frames as
soon as they finish. The implementation has no barrier between
rounds. The [collection loop](../benchmarks/device/hybrid.py)
records two intervals after the synchronous device call returns.

- **Lag** is the time until the last CPU construction ends, or
  zero if all CPU results are already available. Worker end times
  include exporting each mesh to NumPy.
- **Join** is the time to collect the CPU results in frame order.
  It includes any lag, waking the caller and appending the results.
  These intervals measure host wall time. They cannot establish
  GPU utilization or the end of an individual kernel.

Single-frame updates keep the existing direct GPU route. Fixed
weights, CUDA storage and the histories for each worker count
survive chunk boundaries. Each measured session returns one seed
and six complete chunks. Its timer includes opening the session,
resizing the executor, validation, scheduling, transfers, CPU and
GPU computation, ordered arrays and close. We generate coordinates,
warm CUDA and verify every retained result outside that timer.

### Four policies

| Policy | CPU assignment |
| --- | --- |
| Steady | [Existing timing model](steady_results.md) with explicit worker limits |
| One | One frame per worker |
| Two | Two frames per worker |
| Margin | Start with Steady's choice and remove extra rounds that leave less than 15% of the predicted device time free |

[Margin](../benchmarks/device/rounds.py) uses the observed cost per
CPU round and the estimated cost of the **shortened** GPU prefix.
For each reduction it recomputes both predictions. It keeps the
last remaining round if Steady chose any CPU work. It preserves
Steady's initial probe and skips training on recovery. The 15%
threshold is an experimental choice. The fixed controls still
perform normal input checks and return the full result.

### Workloads

The [runner](../benchmarks/device/group_bench.py) uses mixed CUDA
arithmetic, two compact transfer slots, candidate reuse and the
[weighted inputs](evidence/resident_chunk_inputs.jsonl) with
synthetic displacements in both directions. 5CNA has 7,232 sites
and device width `w = 9`. QN has 36,193 sites and `w = 4`.
The chunks follow the same trajectory in each rotation. Given
`k` workers, sizes `6w + k` and `6w + 2k` leave exactly six full
device groups after one and two CPU rounds respectively.

| Pattern | Workers per call | Chunk sizes | Updated frames on 5CNA / QN |
| --- | --- | --- | --- |
| constant | 3, 3, 3, 3, 3, 3 | Two calls of size `6w + 1`, then two pairs of aligned sizes | 344 / 164 |
| limits | 1, 1, 2, 2, 3, 3 | One pair of aligned sizes per budget | 342 / 162 |

Each [run](evidence/resident_rounds.jsonl) rotates four policies
through all four positions. The reverse run reverses policy order
and exchanges which size in each aligned pair comes first. This
balances which alignment sees a cold pool in the limits pattern.
All four policies receive identical data within each matched set.
The first two constant calls leave partial final groups under
either fixed policy.

## Session results

Times are medians in milliseconds across eight sessions. Savings
are medians of `100 × (1 − Margin / comparison)` across matched
pairs, with faster pairs in parentheses. A ratio of medians can
differ from a median of ratios. Cuts are the number of calls out
of 48 on which Margin removed at least one round. Replay applies
Steady to the same history up to that decision. Changing the
decision could also change later observations.

| Input | Pattern | Steady | One | Two | Margin | Cuts | vs Steady | vs One | vs Two |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | constant | 514.72 | 532.84 | 514.14 | 521.06 | 11 | -0.27% (3/8) | +1.96% (6/8) | -1.77% (3/8) |
| 8GLV QN weighted | constant | 1389.11 | 1376.29 | 2125.98 | 1381.76 | 0 | +0.33% (4/8) | -0.17% (3/8) | +34.73% (8/8) |
| 5CNA weighted | limits | 531.40 | 537.48 | 526.40 | 529.65 | 4 | +0.04% (4/8) | +1.31% (6/8) | -0.12% (4/8) |
| 8GLV QN weighted | limits | 1423.13 | 1420.88 | 2034.08 | 1419.27 | 0 | -0.25% (4/8) | +0.27% (5/8) | +30.71% (8/8) |

## Completion after device service

Each row covers 48 calls. CPU counts all frames assigned to the
pool. Late counts positive lag. The two elapsed times are means
over **all** calls including those with zero lag. Throughput is
the median updated frames per second using total session time
including the seed. Chunk p95 uses the nearest rank.

| Input | Pattern | Policy | CPU | Late | Lag (ms) | Join (ms) | Frames/s | p95 chunk (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | constant | steady | 231 | 0/48 | 0.000 | 0.011 | 668.3 | 86.17 |
| 5CNA weighted | constant | one | 144 | 0/48 | 0.000 | 0.011 | 645.6 | 88.19 |
| 5CNA weighted | constant | two | 288 | 8/48 | 1.807 | 1.826 | 669.1 | 90.54 |
| 5CNA weighted | constant | margin | 210 | 0/48 | 0.000 | 0.010 | 660.3 | 92.60 |
| 8GLV QN weighted | constant | steady | 138 | 1/48 | 0.655 | 0.666 | 118.1 | 241.11 |
| 8GLV QN weighted | constant | one | 144 | 0/48 | 0.000 | 0.010 | 119.2 | 241.89 |
| 8GLV QN weighted | constant | two | 288 | 48/48 | 145.424 | 145.492 | 77.2 | 396.50 |
| 8GLV QN weighted | constant | margin | 144 | 0/48 | 0.000 | 0.010 | 118.7 | 239.85 |
| 5CNA weighted | limits | steady | 127 | 0/48 | 0.000 | 0.010 | 643.6 | 89.11 |
| 5CNA weighted | limits | one | 96 | 0/48 | 0.000 | 0.010 | 636.3 | 89.40 |
| 5CNA weighted | limits | two | 192 | 11/48 | 2.171 | 2.192 | 649.7 | 98.45 |
| 5CNA weighted | limits | margin | 121 | 0/48 | 0.000 | 0.010 | 645.8 | 98.14 |
| 8GLV QN weighted | limits | steady | 96 | 0/48 | 0.000 | 0.009 | 113.8 | 265.39 |
| 8GLV QN weighted | limits | one | 96 | 1/48 | 0.155 | 0.166 | 114.0 | 265.74 |
| 8GLV QN weighted | limits | two | 192 | 48/48 | 121.276 | 121.349 | 79.7 | 413.14 |
| 8GLV QN weighted | limits | margin | 96 | 0/48 | 0.000 | 0.010 | 114.1 | 267.47 |

## Does filling the last GPU group help?

Full identifies the CPU choice that leaves only complete groups
on the GPU. The device and chunk times are medians in milliseconds.
Each join time is a mean in milliseconds, including calls completed
without waiting for CPU geometry. The last column uses paired
savings of **Two against One**, with faster pairs in parentheses.

| Input | Pattern | Workers | Full | Device One | Join One | Device Two | Join Two | Chunk One | Chunk Two | Two vs One |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | constant | 3 | Neither | 81.27 | 0.01 | 76.05 | 4.33 | 81.88 | 78.25 | +4.79% (10/16) |
| 5CNA weighted | constant | 3 | One | 84.72 | 0.01 | 79.21 | 0.68 | 85.09 | 80.34 | +5.60% (15/16) |
| 5CNA weighted | constant | 3 | Two | 87.44 | 0.01 | 84.15 | 0.47 | 87.83 | 85.15 | +3.14% (15/16) |
| 8GLV QN weighted | constant | 3 | Neither | 209.86 | 0.01 | 173.55 | 160.57 | 211.86 | 352.36 | -65.23% (0/16) |
| 8GLV QN weighted | constant | 3 | One | 213.09 | 0.01 | 189.10 | 148.64 | 214.44 | 341.64 | -59.70% (0/16) |
| 8GLV QN weighted | constant | 3 | Two | 232.93 | 0.01 | 215.04 | 127.27 | 234.39 | 343.78 | -46.63% (0/16) |
| 5CNA weighted | limits | 1 | One | 84.77 | 0.01 | 83.34 | 0.01 | 85.03 | 83.89 | +1.57% (8/8) |
| 5CNA weighted | limits | 1 | Two | 85.83 | 0.01 | 84.39 | 0.26 | 86.20 | 84.87 | +1.18% (6/8) |
| 5CNA weighted | limits | 2 | One | 84.15 | 0.01 | 80.67 | 0.90 | 84.79 | 82.00 | +3.64% (7/8) |
| 5CNA weighted | limits | 2 | Two | 86.29 | 0.01 | 84.08 | 0.69 | 86.90 | 84.89 | +1.58% (7/8) |
| 5CNA weighted | limits | 3 | One | 84.67 | 0.01 | 78.94 | 8.65 | 85.58 | 87.18 | -3.28% (3/8) |
| 5CNA weighted | limits | 3 | Two | 87.18 | 0.01 | 84.12 | 2.64 | 88.07 | 85.75 | +2.60% (6/8) |
| 8GLV QN weighted | limits | 1 | One | 228.83 | 0.01 | 219.69 | 86.39 | 229.57 | 311.53 | -31.67% (0/8) |
| 8GLV QN weighted | limits | 1 | Two | 232.55 | 0.01 | 214.93 | 87.44 | 233.38 | 305.04 | -38.65% (0/8) |
| 8GLV QN weighted | limits | 2 | One | 213.70 | 0.01 | 193.75 | 127.85 | 215.67 | 323.19 | -49.99% (0/8) |
| 8GLV QN weighted | limits | 2 | Two | 225.21 | 0.01 | 214.16 | 116.40 | 227.22 | 327.93 | -45.28% (0/8) |
| 8GLV QN weighted | limits | 3 | One | 214.15 | 0.95 | 189.76 | 165.27 | 216.88 | 349.72 | -61.66% (0/8) |
| 8GLV QN weighted | limits | 3 | Two | 234.87 | 0.01 | 215.90 | 144.74 | 237.07 | 349.32 | -47.64% (0/8) |

With three workers on QN, even when two rounds leave the last
device group full, the median device call saved about 18 ms and
the mean join cost grew by 127 ms. A full final group alone gives
little guidance on the best assignment. For 5CNA, two rounds
finished sooner on 40 of 48 chunks at a constant budget and 37
of 48 with changing budgets. In the limits experiment with three
workers and a full group after one round, the second round lost
five of eight pairs. The next comparison should hold the frame
split fixed while testing CPU placement.

## Controls and limits

The [180 GPU controls](evidence/resident_rounds_controls.jsonl)
exercise Margin with ordinary and weighted inputs, single, mixed
and double precision, one to three workers, candidate reuse on
and off, direct transfers and one or two pinned slots with compact
or full IDs. They include flat frames, recovery, pool resizing and
reuse after bad coordinates and CPU failures. Only the controls
inject timing samples to force a wider CPU assignment.

[Replay](../benchmarks/device/rounds_report.py) checks every
assignment, budget, timestamp bound, allocation, program identity
and ordered geometry digest. The run verified all 32,512 meshes
across 128 timed sessions including seeds and repeated positions.
No timed frame required recovery. Independent CPU and Qhull
checks regenerated the 50 weighted reference frames, including
the [known QN frame 9 discrepancy](chunk_results.md#correctness-and-limits)
resolved by centered Qhull and exact integer checks. Mesh checks
cover positive orientation, all cells and hidden sites after close.

On 5CNA the application buffers reserved 48.54 MiB of device memory
and 11.92 MiB of pinned memory. On QN these sizes were 108.25 and
26.51 MiB, excluding the CUDA context. Peak sampled process-tree
RSS with retained arrays was 1,258.4 MiB. The [process records](evidence/resident_rounds_resources.jsonl)
include the build and reference checks. All measurements use a
single shared host with synthetic motion, fixed weights and four
available physical cores. They do not establish a policy for live
trajectories, other hardware or unannounced contention.

## Reproduction

Use the [manifest](evidence/rounds.sha256) for this revision.
The preceding Overlap manifest belongs to `28fcd4d`. Replay uses
NumPy, SciPy and the matching native extension.

```bash
sha256sum --quiet -c devguide/evidence/rounds.sha256
python -m benchmarks.device.rounds_report
python -m pytest --receptor=llm tests benchmarks/device
```

To measure again, follow the [transfer build instructions](transfer_results.md#reproduction)
through the definition of `live_run` with a fresh scratch directory
and Cargo target. Select an idle card by UUID and four physical
cores. Check the binaries, jobs, reservations and load before each
run. The last command checks both regenerated references and all
fresh control and timing records.

```bash
live_run controls -m benchmarks.device.worker_controls "$work/cuda" --margin
sleep 6
live_run cl -m benchmarks.device.group_bench "$work/cuda" "$cna" --rounds limits --weighted --widths 9
sleep 8
live_run qk -m benchmarks.device.group_bench "$work/cuda" "$qn" --rounds constant --weighted --widths 4
sleep 9
live_run ck -m benchmarks.device.group_bench "$work/cuda" "$cna" --rounds constant --weighted --widths 9
sleep 9
live_run ql -m benchmarks.device.group_bench "$work/cuda" "$qn" --rounds limits --weighted --widths 4
sleep 10
live_run cl-r -m benchmarks.device.group_bench "$work/cuda" "$cna" --rounds limits --weighted --widths 9 --reverse
sleep 9
live_run qk-r -m benchmarks.device.group_bench "$work/cuda" "$qn" --rounds constant --weighted --widths 4 --reverse
sleep 10
live_run ck-r -m benchmarks.device.group_bench "$work/cuda" "$cna" --rounds constant --weighted --widths 9 --reverse
sleep 9
live_run ql-r -m benchmarks.device.group_bench "$work/cuda" "$qn" --rounds limits --weighted --widths 4 --reverse
python -m benchmarks.device.chunk_inputs "$qn" --weighted > "$work/ref-qn.jsonl"
python -m benchmarks.device.chunk_inputs "$cna" --weighted > "$work/ref-cna.jsonl"
python -m benchmarks.device.rounds_report --directory "$work"
```
