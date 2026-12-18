# Fixed-size chunks and changes in CPU capacity

18 December 2026 · Ixtlilton · Xeon E5-2630 v4 · RTX 2080 Ti · CUDA 12.9

## Decision

Use explicit worker limits when the caller knows the available CPU
capacity. The new scheduler saved **9.53% on 5CNA** and **9.92% on
8GLV QN** against the previous scheduler across complete sessions
that changed from three CPU workers to one and back. Compared with
GPU service alone, it saved **4.99%** and **6.69%** respectively.

For repeated chunks with a constant pool, the improvement appeared
after the second call. On 5CNA the new policy saved 5.72% across the
session and 10.20% over the last four calls against the previous
scheduler. On QN the corresponding savings were 5.72%
and 8.70%. The QN 95th percentile rose from 240.47 to 246.11 ms.
This makes the throughput result more relevant to batch processing
than to applications with strict deadlines.

Keep this route in private benchmarks. The public CPU package and
consumer integrations are unchanged.

## When to try the CPU

The [previous scheduler](rate_results.md) waited for a chunk at
least six device groups long before assigning its first CPU work.
A fixed-size stream just below that limit could run indefinitely
without a CPU measurement. A group here means the maximum number
of frames served together on the GPU.

[SteadySession](../benchmarks/device/steady.py) keeps the same
decision on an initial chunk. Once a call succeeds without recovery,
it can sample one CPU round on the next equal chunk when it spans
at least five groups. A round contains one frame per worker, capped
at one group. All its results go to the caller. If the model stops
assigning CPU work, eight consecutive GPU-only chunks of that size
permit another sample. The previous rules for longer chunks remain
in effect. Measurements with GPU recovery do not change the history.
A single arriving frame still goes directly to the GPU.

The caller can also change the host budget using
`session.set_workers(count)` between calls. The limit counts geometry
workers only. One host core still serves CUDA. The session accepts a
positive limit up to its initial allocation. It drains the old pool,
replaces it and selects the timing history for that worker count.
The first use starts with a fresh estimate. Returning to a previous
limit restores the saved estimate. Keeping the current limit leaves
the pool intact. The GPU allocation, fixed weights and candidate
buffers survive the changes.

## Two experiments

The [runner](../benchmarks/device/group_bench.py) starts each session
with a seed and processes twelve equal chunks. Both experiments use
binary64 positions, fixed weights, mixed device arithmetic, two
compact pinned buffers and candidate reuse. The GPU constructs a
prefix of each chunk while CPU workers process the suffix. All
routes return the full ordered results. Frames follow the same
synthetic forward and backward motion as in the [calibration study](rate_results.md).
The structures have 7,232 sites in 5CNA and 36,193 in 8GLV chain QN.

| Experiment | Chunk size in 5CNA | Chunk size in QN | Workers in chunks 1–4 / 5–8 / 9–12 |
| --- | ---: | ---: | --- |
| repeat | 53 | 23 | 3 / 3 / 3 |
| budget | 55 | 25 | 3 / 1 / 3 |

GPU groups hold nine frames on 5CNA and four on QN. The **repeat**
experiment tests the new admission rule. The **budget** experiment
uses sizes that already qualify under both rules. The two workloads
differ in chunk size. Compare policies within a row.

- **GPU** uses one service core and sends all construction to CUDA.
- **Rate** uses the previous scheduler. In the budget experiment the
  runner resizes its actual pool while the scheduler still estimates
  three workers. It can learn about slower service only from timings.
- **Steady** receives the current limit and changes the pool using the
  same operation. Its scheduler knows the number of available workers.

This is a controlled change in available CPU threads. The scheduler
does not detect other jobs on the host. The experiment measures the
joint effect of knowing the limit and maintaining separate estimates.
It does not isolate the value of restoring a saved estimate versus
calibrating again.

## Complete sessions and groups of four calls

The [timing records](evidence/resident_steady.jsonl) contain one
forward and one reversed three-way rotation per workload. Each route
appears twice in every position. The [session timer](../benchmarks/device/sustain_bench.py)
covers opening, seed, validation, CPU assignment, any pool change,
construction, transfers, synchronization, host arrays and close.
CUDA warmup, generating inputs and verifying the retained meshes
after close are outside this interval.

Each time is a median in milliseconds. Phase times sum the indicated
four calls in each trial, including worker changes. Savings use the
median of `100 × (1 − Steady / baseline)` across six matched pairs.
Parentheses count faster pairs. Ratios of the median times can differ
from these paired savings.

| Input | Experiment | Interval | GPU | Rate | Steady | vs GPU | vs Rate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | repeat | Session | 1068.15 | 1057.02 | 997.71 | +5.10% (6/6) | +5.72% (5/6) |
| 5CNA weighted | repeat | 1–4 | 380.46 | 373.19 | 368.90 | +1.38% (3/6) | +0.03% (3/6) |
| 5CNA weighted | repeat | 5–8 | 330.00 | 329.77 | 295.43 | +10.07% (6/6) | +10.91% (5/6) |
| 5CNA weighted | repeat | 9–12 | 330.40 | 333.31 | 296.53 | +10.00% (6/6) | +10.20% (6/6) |
| 8GLV QN weighted | repeat | Session | 2525.61 | 2525.94 | 2368.13 | +6.29% (6/6) | +5.72% (6/6) |
| 8GLV QN weighted | repeat | 1–4 | 850.68 | 849.75 | 817.47 | +2.86% (6/6) | +3.19% (5/6) |
| 8GLV QN weighted | repeat | 5–8 | 815.04 | 812.67 | 747.30 | +7.95% (6/6) | +8.02% (6/6) |
| 8GLV QN weighted | repeat | 9–12 | 810.56 | 811.19 | 743.05 | +8.63% (6/6) | +8.70% (6/6) |
| 5CNA weighted | budget | Session | 1089.85 | 1155.57 | 1037.82 | +4.99% (6/6) | +9.53% (6/6) |
| 5CNA weighted | budget | 1–4 | 385.17 | 362.27 | 368.13 | +4.12% (5/6) | -3.64% (2/6) |
| 5CNA weighted | budget | 5–8 | 341.57 | 450.52 | 336.08 | +1.56% (6/6) | +25.09% (6/6) |
| 5CNA weighted | budget | 9–12 | 341.56 | 327.55 | 313.15 | +8.29% (6/6) | +6.10% (5/6) |
| 8GLV QN weighted | budget | Session | 2731.98 | 2808.42 | 2534.98 | +6.69% (6/6) | +9.92% (6/6) |
| 8GLV QN weighted | budget | 1–4 | 925.73 | 825.57 | 827.74 | +9.93% (6/6) | -0.18% (3/6) |
| 8GLV QN weighted | budget | 5–8 | 876.27 | 1079.95 | 852.84 | +2.35% (6/6) | +21.28% (6/6) |
| 8GLV QN weighted | budget | 9–12 | 876.33 | 870.24 | 799.38 | +8.86% (6/6) | +8.38% (6/6) |

## Throughput and latency

Frames per second count the twelve chunks and divide by complete
session time, including the seed. The table shows the median
throughput of six sessions and the nearest-rank 95th percentile
of all 72 chunk latencies. CPU counts sum assigned frames over the
six trials for each four-call phase. The last column counts sessions
that used the GPU alone for all four final chunks.

| Input | Experiment | Route | Frames/s | p95 chunk (ms) | CPU frames by phase | Final phase GPU-only |
| --- | --- | --- | ---: | ---: | --- | ---: |
| 5CNA weighted | repeat | gpu | 595.4 | 110.92 | 0 / 0 / 0 | 6 |
| 5CNA weighted | repeat | rate | 601.7 | 111.05 | 0 / 0 / 0 | 6 |
| 5CNA weighted | repeat | steady | 637.5 | 110.61 | 72 / 96 / 102 | 0 |
| 8GLV QN weighted | repeat | gpu | 109.3 | 239.83 | 0 / 0 / 0 | 6 |
| 8GLV QN weighted | repeat | rate | 109.3 | 240.47 | 0 / 0 / 0 | 6 |
| 8GLV QN weighted | repeat | steady | 116.6 | 246.11 | 54 / 72 / 72 | 0 |
| 5CNA weighted | budget | gpu | 605.6 | 114.52 | 0 / 0 / 0 | 6 |
| 5CNA weighted | budget | rate | 571.2 | 175.67 | 123 / 84 / 48 | 2 |
| 5CNA weighted | budget | steady | 636.0 | 109.99 | 117 / 40 / 141 | 0 |
| 8GLV QN weighted | budget | gpu | 109.8 | 252.71 | 0 / 0 / 0 | 6 |
| 8GLV QN weighted | budget | rate | 106.8 | 424.47 | 63 / 15 / 3 | 5 |
| 8GLV QN weighted | budget | steady | 118.3 | 230.46 | 72 / 24 / 72 | 0 |

## The first call after each change

For calls 5 and 9 the table shows every observed CPU assignment,
median time in the resize operation in microseconds and median total
chunk latency in milliseconds. The pool creates threads on demand.
Their startup cost is included in total latency.

| Input | Route | CPU at 5 | Resize (µs) | Call 5 (ms) | CPU at 9 | Resize (µs) | Call 9 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | rate | 3/6/9 | 302.2 | 184.56 | 0/3 | 136.0 | 82.91 |
| 5CNA weighted | steady | 1 | 292.6 | 85.95 | 6 | 149.6 | 83.00 |
| 8GLV QN weighted | rate | 0/3 | 275.6 | 429.55 | 0 | 261.6 | 218.09 |
| 8GLV QN weighted | steady | 1 | 281.6 | 213.93 | 3 | 207.2 | 212.29 |

On QN, Rate's median latency on the first call with a single worker
was 429.55 ms. Steady assigned one CPU frame every time and took
213.93 ms. Pool changes themselves took less than 0.3 ms at the
median. Rate used no CPU frames in five of the six final phases,
including after the three-worker limit returned. Steady resumed
three CPU frames per call in all six. On the four calls with a
reduced budget Steady saved 21.28% against Rate and 2.35% against
GPU service. The choice of baseline matters here because Rate often
queued three frames for one worker.

On 5CNA, Steady was 3.64% slower than Rate in the first four calls
of the budget experiment. Both used the same admission rule in this
phase. On the change to one worker Rate assigned three, six or nine
frames. Steady assigned one, cutting median latency from 184.56 to
85.95 ms. Across the full session the saving was 9.53%, including
the slower first phase. The first call after restoring three workers
had similar latency on both routes.

## Correctness and limits

The [verifier](../benchmarks/device/steady_report.py) replays the
assignment for each chunk using only earlier timing observations
and the budget available to that scheduler. It checks service time,
resize time, thread limits, overlap, binary identities, allocations,
order and complete geometry digests. The timed runs check every
retained mesh after close for positive orientation, the full cell
set and hidden sites. The [CPU and Qhull references](chunk_results.md#correctness-and-limits)
include exact checks of the known discrepancy on weighted QN frame 9.
Both weighted inputs were regenerated separately and compared to
the recorded per-frame references.

The [control runner](../benchmarks/device/worker_controls.py)
exercises [180 configurations](evidence/resident_steady_controls.jsonl)
with single, mixed and double arithmetic, ordinary and weighted
geometry, one to three workers, candidate reuse on and off, direct
transfers and one or two pinned buffers with compact or full IDs.
The controls force recovery on flat frames, check invalid coordinates
and failed CPU work, and verify results after reducing and restoring
the worker count. Only these controls inject a timing sample to force
a wide CPU suffix. Performance runs use measured times throughout.

The 72 sessions checked 33,768 meshes including seeds and repeated
positions. No timed frame needed recovery. Steady assigned 934
updates to the CPU and 10,298 to the GPU. For a given input, all
routes reserved the same application memory. QN needed 108.25 MiB
on the GPU and 26.51 MiB of pinned memory. On 5CNA those figures
were 48.54 MiB and 11.92 MiB. These allocations exclude the CUDA
context. Peak sampled process-tree RSS reached 1,875.1 MiB with
the outputs retained.

The [process measurements](evidence/resident_steady_resources.jsonl)
record peak sampled memory and CPU pressure for each run. CPU load
varied across the rotations on this shared host, including during
the forward QN repeat run. Clock samples are endpoints. Neither
quantity measures the interference during a specific chunk. These
measurements cover two sizes near the old admission limit per input
and synthetic motion on one GPU. Longer streams, distant chunk sizes
and unannounced contention need separate evidence.

## Reproduction

Use this revision with the [manifest](evidence/steady.sha256).
Revision `6098ab9` holds the previous calibration manifest. Offline
checks use the matching native CPU extension, NumPy and SciPy.

```bash
sha256sum --quiet -c devguide/evidence/steady.sha256
python -m benchmarks.device.steady_report
python -m pytest --receptor=llm tests benchmarks/device
```

To generate new records, follow the [transfer build instructions](transfer_results.md#reproduction)
through the definition of `live_run`. Use a separate scratch directory
and Cargo target, one idle GPU selected by UUID and four physical
cores. Check jobs, reservations, GPU availability and frozen binaries
before each run. Set `qn` and `cna` to the two input files specified
in the transfer study. The last command checks the new measurements
directly in scratch.

```bash
python -m benchmarks.device.chunk_inputs "$qn" --weighted > "$work/ref-qn.jsonl"
python -m benchmarks.device.chunk_inputs "$cna" --weighted > "$work/ref-cna.jsonl"
live_run controls -m benchmarks.device.worker_controls "$work/cuda" --steady
sleep 5
live_run cna -m benchmarks.device.group_bench "$work/cuda" "$cna" --steady repeat --weighted --widths 9
sleep 8
live_run qb -m benchmarks.device.group_bench "$work/cuda" "$qn" --steady budget --weighted --widths 4
sleep 8
live_run cb -m benchmarks.device.group_bench "$work/cuda" "$cna" --steady budget --weighted --widths 9
sleep 8
live_run qn -m benchmarks.device.group_bench "$work/cuda" "$qn" --steady repeat --weighted --widths 4
sleep 8
live_run cna-r -m benchmarks.device.group_bench "$work/cuda" "$cna" --steady repeat --weighted --widths 9 --reverse
sleep 9
live_run qb-r -m benchmarks.device.group_bench "$work/cuda" "$qn" --steady budget --weighted --widths 4 --reverse
sleep 9
live_run cb-r -m benchmarks.device.group_bench "$work/cuda" "$cna" --steady budget --weighted --widths 9 --reverse
sleep 9
live_run qn-r -m benchmarks.device.group_bench "$work/cuda" "$qn" --steady repeat --weighted --widths 4 --reverse
python -m benchmarks.device.steady_report --directory "$work"
```
