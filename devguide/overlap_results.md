# Detecting full CPU capacity during hybrid worker startup

18 December 2026 · Ixtlilton · Xeon E5-2630 v4 · RTX 2080 Ti · CUDA 12.9

## Decision

The new Overlap scheduler recognized three available CPU workers
on **103 of 108 calls**, up from 49 with Adaptive in the same
experiment. The clearest improvement came right after a restriction
ended. Correct estimates rose from **4 to 23 of 24**.

Complete sessions on 8GLV QN saved a paired median **1.26%** with
executor changes and **1.80%** with workers sharing cores. Overlap
was faster in four of six pairs in each case. The results on 5CNA
split evenly in both experiments. On shared cores, supplying the
limit to Steady beat Overlap in all six 5CNA pairs.

Keep an explicit CPU limit when available. Keep Overlap as a
private experiment for unknown limits. With six pairs per case
on one host, the timing differences give little evidence for a
general speedup. The public CPU package and consumers are unchanged.

## What changes

The [previous scheduler](adaptive_results.md) estimates concurrency
by dividing the CPU time spent validating positions by the interval
from the earliest start to the latest finish. Thread creation can
stagger the starts. A low ratio then sends fewer frames to the CPU
even when three workers could run together. Replacing the scheduler
changes only the split between the CPU and GPU. Geometry kernels,
weights, precision and the CPU recovery path are unchanged.

[OverlapSession](../benchmarks/device/overlap.py) makes two changes
to that private scheduler.

1. Each validation job briefly waits for the others before starting
   its clocks. A fresh barrier requests a 0.5 ms timeout. An executor
   with one worker can finish all three jobs in order after the wait
   expires. Scheduling can delay the wakeup. Every job still checks
   its input and the caller waits for all readers even on failure.
2. Take the interval from the **last start to the first finish**.
   Call its length `C`. Sum each job's wall time minus its own
   thread CPU time, flooring each difference at zero. Call this
   sum `D`. Select all workers if `10 × D < 9 × C`. Otherwise use
   the previous ratio with its 0.1 core margin.

With ideal clocks, if one or more jobs were always off CPU in the
common interval, their total time off CPU would cover at least
`C`. The test leaves a 10% margin and counts even the time off CPU
outside that interval. It detects a period of simultaneous service.
A short scan cannot establish how long the workers can sustain that
concurrency during geometry construction.

Both automatic schedulers use the same [validation slices](../benchmarks/device/adaptive.py)
on inputs spanning at least five GPU groups. Each of three jobs checks
five frames of 5CNA or one frame of QN. Shorter chunks keep the
selected model. A single arriving frame bypasses the scan. Each
capacity retains its own history. Recovery calls cannot train that
history. Fixed weights and the CUDA storage persist for the session.

## Comparison

Each [timed session](evidence/resident_overlap.jsonl) starts with
one seed and processes eight chunks, each containing 55 frames of
5CNA or 25 of 8GLV QN. The inputs use fixed weights and [synthetic
motion](../benchmarks/device/trajectory.py) over 7,232 or 36,193 sites
respectively, traversed in both directions. The CUDA path uses
mixed arithmetic, two compact transfer slots, candidate reuse and
groups of nine or four frames.
All routes return the same ordered sequence of complete meshes.

| Experiment | CPU limits over eight calls | Change between calls |
| --- | --- | --- |
| pool | 3, 3, 3, 1, 1, 1, 3, 3 | Resize the executor |
| share | 3, 3, 1, 1, 2, 2, 3, 3 | Restrict worker tasks to subsets of three physical cores |

The [runner](../benchmarks/device/sustain_bench.py) changes the
resources. Adaptive and Overlap know only the initial maximum.
With shared cores both keep three threads. Steady receives each
limit explicitly and adjusts its executor even in the shared case.
Worker tasks check and restore their affinity. The CUDA service
thread keeps the four-core mask. There is no injected background
load. The host also runs unrelated jobs.

Each route occupies each position twice across six permutations.
Session time includes open, seed, resource changes, validation,
scheduling, transfers, construction, output arrays and close.
Input generation, CUDA warmup and verification after close are
outside the timer. Startup is the first chunk after the seed.
Restored is chunk seven, when the limit returns to three.

## Completion times

Times are medians in milliseconds. Savings are the median of
`100 × (1 − Overlap / baseline)` across six matched pairs.
Parentheses count faster pairs. The ratio of two medians can
differ from the median of paired ratios.

| Input | Experiment | Stage | Adaptive | Steady | Overlap | vs Adaptive | vs Steady |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | pool | Session | 742.26 | 733.60 | 745.88 | +0.72% (3/6) | -1.78% (2/6) |
| 5CNA weighted | pool | Startup | 112.60 | 110.53 | 111.24 | +1.39% (5/6) | -0.72% (2/6) |
| 5CNA weighted | pool | Restored | 85.40 | 91.36 | 83.57 | +1.20% (4/6) | +9.99% (4/6) |
| 8GLV QN weighted | pool | Session | 1815.81 | 1792.86 | 1802.96 | +1.26% (4/6) | -0.51% (3/6) |
| 8GLV QN weighted | pool | Startup | 256.92 | 242.69 | 252.62 | +2.03% (4/6) | -0.31% (3/6) |
| 8GLV QN weighted | pool | Restored | 212.13 | 221.65 | 222.39 | -4.86% (2/6) | +4.46% (3/6) |
| 5CNA weighted | share | Session | 769.22 | 725.53 | 757.15 | -0.58% (3/6) | -5.33% (0/6) |
| 5CNA weighted | share | Startup | 113.34 | 111.02 | 113.81 | -0.42% (2/6) | -2.59% (1/6) |
| 5CNA weighted | share | Restored | 82.69 | 83.67 | 83.76 | -2.45% (3/6) | +1.30% (3/6) |
| 8GLV QN weighted | share | Session | 1789.28 | 1771.11 | 1772.68 | +1.80% (4/6) | +0.66% (3/6) |
| 8GLV QN weighted | share | Startup | 256.31 | 249.32 | 254.70 | +0.90% (4/6) | -4.66% (2/6) |
| 8GLV QN weighted | share | Restored | 204.48 | 220.22 | 211.75 | -2.22% (2/6) | +5.27% (4/6) |

## Recognizing the available CPU workers

Each fraction counts estimates equal to the runner's limit.
The first three columns focus on chunks one, seven and eight.
The last three group all calls by the limit. A dash marks a limit
absent from that experiment. The limit gives the maximum workers
or cores available, even if some of them were busy.

| Input | Experiment | Route | Startup | Restored | Next | All at three | All at one | All at two |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | pool | adaptive | 1/6 | 0/6 | 6/6 | 16/30 | 18/18 | — |
| 5CNA weighted | pool | overlap | 6/6 | 6/6 | 6/6 | 30/30 | 18/18 | — |
| 8GLV QN weighted | pool | adaptive | 1/6 | 0/6 | 3/6 | 14/30 | 18/18 | — |
| 8GLV QN weighted | pool | overlap | 4/6 | 6/6 | 5/6 | 27/30 | 18/18 | — |
| 5CNA weighted | share | adaptive | 0/6 | 2/6 | 2/6 | 7/24 | 12/12 | 11/12 |
| 5CNA weighted | share | overlap | 6/6 | 5/6 | 6/6 | 22/24 | 12/12 | 11/12 |
| 8GLV QN weighted | share | adaptive | 1/6 | 2/6 | 5/6 | 12/24 | 12/12 | 11/12 |
| 8GLV QN weighted | share | overlap | 6/6 | 6/6 | 6/6 | 24/24 | 12/12 | 11/12 |

Across the four cases, matches rose from 131 to 185 of 192.
Both policies matched all 60 one-resource calls and 22 of 24
two-core calls. Neither exceeded the limit. At startup, matches
rose from 3 to 22 of 24. On the last chunk they rose from 16
to 23 of 24.

## Cost of measurement

Each row covers 48 chunks. The scan includes submission, waiting,
validation and estimation. Share divides total scan time by total
session time. Raised counts decisions above the old ratio rule
applied to the **same** synchronized samples. Errors counts raised
decisions above the limit. Timeouts count broken barriers. Holding
the samples fixed isolates the extra decisions from the interval
test. It cannot predict a full run with the barrier removed.

| Input | Experiment | Route | Equal | Low | High | Median scan (ms) | Share | Raised | Errors | Timeouts |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | pool | adaptive | 34 | 14 | 0 | 1.34 | 1.51% | — | — | — |
| 5CNA weighted | pool | overlap | 48 | 0 | 0 | 1.72 | 1.71% | 4 | 0 | 18 |
| 8GLV QN weighted | pool | adaptive | 32 | 16 | 0 | 1.30 | 0.63% | — | — | — |
| 8GLV QN weighted | pool | overlap | 45 | 3 | 0 | 1.74 | 0.75% | 2 | 0 | 18 |
| 5CNA weighted | share | adaptive | 30 | 18 | 0 | 1.33 | 1.61% | — | — | — |
| 5CNA weighted | share | overlap | 45 | 3 | 0 | 1.51 | 1.92% | 3 | 0 | 0 |
| 8GLV QN weighted | share | adaptive | 35 | 13 | 0 | 1.18 | 0.63% | — | — | — |
| 8GLV QN weighted | share | overlap | 47 | 1 | 0 | 1.36 | 0.71% | 3 | 0 | 0 |

The interval test raised 12 estimates and each matched the limit.
The other gains occurred with the changed timing samples. The
barrier timed out on all 36 calls with a one-thread executor and
on no others. Across the 24 sessions per policy, validation scans
accounted for 1.05% of Overlap time and 0.90% of Adaptive time.

## Throughput and latency

Throughput divides the number of updated frames by complete session
time including the seed, then takes the median across six sessions.
Chunk p95 uses the nearest rank among 48 calls.

| Input | Experiment | Route | Frames/s | p95 chunk (ms) |
| --- | --- | --- | ---: | ---: |
| 5CNA weighted | pool | adaptive | 592.8 | 113.33 |
| 5CNA weighted | pool | steady | 599.8 | 111.26 |
| 5CNA weighted | pool | overlap | 589.9 | 111.33 |
| 8GLV QN weighted | pool | adaptive | 110.1 | 260.56 |
| 8GLV QN weighted | pool | steady | 111.6 | 273.92 |
| 8GLV QN weighted | pool | overlap | 110.9 | 258.17 |
| 5CNA weighted | share | adaptive | 572.0 | 113.43 |
| 5CNA weighted | share | steady | 606.5 | 111.09 |
| 5CNA weighted | share | overlap | 581.1 | 114.34 |
| 8GLV QN weighted | share | adaptive | 111.8 | 258.62 |
| 8GLV QN weighted | share | steady | 112.9 | 255.39 |
| 8GLV QN weighted | share | overlap | 112.8 | 257.88 |

## Where the time went

The CPU columns count frames assigned to the host across six
sessions. The remaining columns show **mean milliseconds saved per
session** against Adaptive. Positive values favor Overlap. The four
components add up to the total before rounding. The device column
covers the complete CUDA service call, including concurrent work by
the CPU. Other chunk time includes changing limits, dispatch and
waiting for outstanding CPU results. Outside chunks includes setup,
seed, loop overhead and close.

| Input | Experiment | CPU Adaptive | CPU Overlap | Scan | Device | Other chunk | Outside chunks | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | pool | 110 | 152 | -1.52 | +7.40 | -8.56 | -1.04 | -3.72 |
| 8GLV QN weighted | pool | 73 | 87 | -2.24 | +20.84 | -14.67 | -2.18 | +1.74 |
| 5CNA weighted | share | 140 | 130 | -2.35 | -15.96 | +16.76 | -0.24 | -1.79 |
| 8GLV QN weighted | share | 81 | 98 | -1.31 | +6.50 | +10.93 | -2.61 | +13.51 |

On 5CNA with a resized executor, Overlap estimated every limit
correctly. It saved a mean 7.40 ms in device service. Other chunk
costs rose by 8.56 ms and scanning added 1.52 ms. The device call
and host work overlap, so a shorter device call does not guarantee a
shorter chunk. In the 30 calls with three available workers, the
measured host span exceeded the device duration on three of eight
six-frame assignments, both nine-frame assignments and none of the
20 three-frame assignments. These spans start at different times.
Record the actual wait after the device call in the next experiment
and compare one CPU round with two under the same capacity.

On QN with a resized executor, Overlap recognized all six returns
to three workers. Median paired latency on the first restored call
still rose 4.86% versus Adaptive. The decision to use all available
workers and the number of frames worth assigning to them need
separate checks.

## Validation and resources

The [replay](../benchmarks/device/overlap_report.py) recomputes
every capacity from recorded clock samples, reconstructs each
assignment and checks worker use, timings, allocation sizes,
binary identities and geometry digests. Each mesh was checked for
positive orientation, complete cell membership and hidden sites in
the correct frame order after close. Independent CPU and Qhull
checks regenerated the 50 [weighted reference frames](evidence/resident_chunk_inputs.jsonl).
They include the [known disagreement](chunk_results.md#correctness-and-limits)
on QN frame 9 resolved with centered Qhull and exact integer checks.

The [180 controls](evidence/resident_overlap_controls.jsonl) combine
ordinary and weighted inputs, single, mixed and double arithmetic,
one to three CPU workers, candidate reuse on and off, direct transfers
and one or two pinned slots with compact or full IDs. Flat frames
exercise strict recovery. Unweighted controls also test reuse after
invalid coordinates and a CPU failure. Only the [control runner](../benchmarks/device/worker_controls.py)
injects timing data to force wider CPU assignments.

All 72 timed sessions passed, covering 23,112 meshes with seeds and
repeated frames. No timed frame needed recovery. Of the 7,680 updates on
Overlap, 467 ran on CPU and 7,213 on GPU. QN reserved 108.25
MiB on the device and 26.51 MiB of pinned memory. The corresponding
5CNA allocations were 48.54 and 11.92 MiB. These figures exclude
the CUDA context. The [process records](evidence/resident_overlap_resources.jsonl)
show peak sampled process-tree RSS of 1,399.4 MiB with outputs
retained. Measurements apply to these synthetic streams on one shared
machine with controlled capacity changes.

## Reproduction

Use the [manifest](evidence/overlap.sha256) at this revision.
The preceding Adaptive manifest belongs to `d90b8ac`. For CPU-only
replay use NumPy, SciPy and the matching native extension.

```bash
sha256sum --quiet -c devguide/evidence/overlap.sha256
python -m benchmarks.device.overlap_report
python -m pytest --receptor=llm tests benchmarks/device
```

For live measurements follow the [transfer build instructions](transfer_results.md#reproduction)
through the definition of `live_run`. Use a new scratch directory
and Cargo target, the same two inputs, one idle GPU selected by UUID
and four physical cores on Linux. Check the frozen binaries, card
availability, reservations and jobs before each run. The final command
checks the two regenerated references and all new records in scratch.

```bash
python -m benchmarks.device.chunk_inputs "$qn" --weighted > "$work/ref-qn.jsonl"
python -m benchmarks.device.chunk_inputs "$cna" --weighted > "$work/ref-cna.jsonl"
live_run controls -m benchmarks.device.worker_controls "$work/cuda" --overlap
sleep 6
live_run cs -m benchmarks.device.group_bench "$work/cuda" "$cna" --overlap share --weighted --widths 9
sleep 7
live_run qp -m benchmarks.device.group_bench "$work/cuda" "$qn" --overlap pool --weighted --widths 4
sleep 8
live_run cp -m benchmarks.device.group_bench "$work/cuda" "$cna" --overlap pool --weighted --widths 9
sleep 8
live_run qs -m benchmarks.device.group_bench "$work/cuda" "$qn" --overlap share --weighted --widths 4
sleep 8
live_run cs-r -m benchmarks.device.group_bench "$work/cuda" "$cna" --overlap share --weighted --widths 9 --reverse
sleep 8
live_run qp-r -m benchmarks.device.group_bench "$work/cuda" "$qn" --overlap pool --weighted --widths 4 --reverse
sleep 8
live_run cp-r -m benchmarks.device.group_bench "$work/cuda" "$cna" --overlap pool --weighted --widths 9 --reverse
sleep 9
live_run qs-r -m benchmarks.device.group_bench "$work/cuda" "$qn" --overlap share --weighted --widths 4 --reverse
python -m benchmarks.device.overlap_report --directory "$work"
```
