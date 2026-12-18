# Estimating CPU capacity while validating hybrid batches

18 December 2026 · Ixtlilton · Xeon E5-2630 v4 · RTX 2080 Ti · CUDA 12.9

## Decision

Prefer an explicit CPU limit when the caller has one. When it
does not, the automatic scheduler reduced stalls during drops in
available CPU service. On 8GLV QN with an executor that shrank
from three workers to one, median latency on the first affected
call fell from **463.56 to 215.52 ms**. Across the complete session
it saved **13.65%** against Rate, **4.52%** against the GPU alone
and cost **0.36%** more than Steady with the limit supplied.

On 5CNA with workers sharing physical cores, the automatic scheduler
saved 9.48% against Rate and 0.66% against the GPU alone. Steady
was faster in six of eight pairs. Keep this policy in the private
benchmarks. The public CPU package and client integrations are
unchanged.

## What can the scheduler observe?

The [previous study](steady_results.md) gave the hybrid scheduler an
explicit CPU limit. In this experiment only the benchmark harness
changes the underlying resources. The new [AdaptiveSession](../benchmarks/device/adaptive.py)
receives the initial maximum of three workers. It sees the input
positions and timing measurements. The workload, future changes and
current CPU limit are absent from its scheduling inputs.

For chunks at least five device groups long the session validates
equal slices at the end of the input on the existing worker pool.
Each job reads enough frames to cover about 32,768 sites, rounded
up and capped so the entire scan spans at most two GPU groups.
Here this gives five frames per job on 5CNA and one per job on QN.
The [common input validator](../benchmarks/device/stream.py) checks
array layout, dtype and numerical range. The validated part of the
CPU suffix needs no second pass. Frames that go to the GPU still
follow the normal device input checks.

Each validation job measures CPU time on its own thread. Divide
their sum by elapsed wall time from the start of the first job
to the end of the last. A value near one means roughly one core's
worth of CPU service during the interval, even if several tasks
ran. With three workers the scheduler uses the following estimates.

| Measured ratio | Estimated capacity |
| --- | ---: |
| Up to 1.1 | 1 |
| Above 1.1 through 2.1 | 2 |
| Above 2.1 | 3 |

The 0.1 margin favors a lower estimate near each boundary. Each
capacity has a separate [history](../benchmarks/device/steady.py)
for completion times. Only successful chunks without GPU recovery
train those estimates. The selected model assigns a CPU suffix and
the GPU processes the prefix. An estimate of one can still assign
two frames if it expects two rounds to fit. An estimate changes the
split, leaving the actual thread limit under caller control. Shorter
chunks keep the last selected model. A single frame goes straight
to the GPU.

### Using the private session

After the [isolated build](#reproduction), use a directory containing
`round.so` and `collect.so`. This example takes prepared contiguous
binary64 coordinates and a fixed vector of weights. The seed has
shape `(n, 3)` and the next chunk has shape `(frames, n, 3)`.
A group of four fits both inputs in this study. The 5CNA timings
use nine. Keep the inputs stable until each call returns.

```python
from pathlib import Path

from benchmarks.device.adaptive import AdaptiveSession
from benchmarks.device.collect import Collector


def process_chunk(directory, seed, chunk, weights):
    path = Path(directory)
    with AdaptiveSession(
        path / "round.so",
        len(seed),
        frames=4,
        workers=3,
        weights=weights,
        mode="mixed",
        buffers=2,
        compact=True,
        collect=Collector(path / "collect.so"),
        reuse_candidates=True,
    ) as session:
        first = session.update(seed)
        meshes = session.sequence(chunk)
        stats = session.last_stats
    return first, meshes, stats
```

`stats["capacity"]` is the estimated service level. `stats["workers"]`
counts distinct threads that constructed at least one frame. These
can differ. Use the explicit [SteadySession](steady_results.md)
when a hard limit on geometry workers is required.

## Two unannounced changes

All routes use the same fixed weights, binary64 positions and mixed
CUDA arithmetic. GPU groups contain nine frames for 5CNA (7,232
sites) or four for 8GLV chain QN (36,193 sites). Each [session](../benchmarks/device/sustain_bench.py)
processes a seed and eight chunks of 55 frames for 5CNA or 25 frames
for QN. The [ordered positions](evidence/resident_chunk_inputs.jsonl)
use synthetic displacements of the structures in repeated forward and
backward passes. All meshes are rebuilt.

| Experiment | Limits for the eight chunks | What the runner changes |
| --- | --- | --- |
| pool | 3, 3, 3, 1, 1, 1, 3, 3 | Resize the CPU executor between calls |
| share | 3, 3, 1, 1, 2, 2, 3, 3 | Restrict worker tasks to subsets of three physical cores |

In the second experiment, three workers can compete for one core.
The [runner](../benchmarks/device/group_bench.py) sets and checks
each worker's Linux affinity inside its task and restores the old
mask even on failure. The service thread retains its original
four-core mask in hybrid runs. No competing workload is injected.
The test uses controlled limits on this process. Load from unrelated
jobs, memory bandwidth and reduced clock speed can behave differently.

- **GPU** uses one service core with no CPU geometry workers.
- **Rate** keeps estimating three workers from its original setting
  and updates the costs from completed chunks.
- **Steady** receives the actual limit before the call and sets the
  size of its worker pool accordingly. It also uses the restricted
  affinity in the share experiment.
- **Adaptive** infers the capacity from validation times on each
  chunk. It receives no update from the harness. It uses the same
  underlying resources as Rate.

## Completion times

The [timing records](evidence/resident_adaptive.jsonl) cover two
four-way rotations with reversed orders. Every route occupies each
position twice. The total timer covers open, seed, changing resources,
validation, scheduling, transfers, construction, host arrays and
close. Generating the input, warming CUDA and checking the meshes
after close take place outside it.

Times are medians in milliseconds. The first restricted call is
chunk 4 for pool or chunk 3 for share, counting from one. The last
two calls measure service after three workers become available again.
Each saving is the median of `100 × (1 − Adaptive / baseline)` over
eight matched pairs. Parentheses count faster pairs. The ratio of
the separate medians can differ from the paired saving.

| Input | Experiment | Interval | GPU | Rate | Steady | Adaptive | vs GPU | vs Rate | vs Steady |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | pool | Session | 755.55 | 832.98 | 730.75 | 746.09 | +1.62% (5/8) | +11.63% (8/8) | -2.26% (3/8) |
| 5CNA weighted | pool | First restricted | 85.96 | 174.57 | 85.97 | 86.87 | -1.22% (1/8) | +49.99% (8/8) | -0.98% (0/8) |
| 5CNA weighted | pool | Last two | 171.33 | 164.40 | 166.45 | 167.42 | +2.42% (6/8) | -1.87% (3/8) | -2.36% (3/8) |
| 8GLV QN weighted | pool | Session | 1844.22 | 2039.96 | 1747.10 | 1759.42 | +4.52% (7/8) | +13.65% (8/8) | -0.36% (4/8) |
| 8GLV QN weighted | pool | First restricted | 218.93 | 463.56 | 215.65 | 215.52 | +1.55% (8/8) | +53.36% (8/8) | +0.14% (5/8) |
| 8GLV QN weighted | pool | Last two | 436.82 | 438.09 | 415.52 | 410.91 | +5.37% (8/8) | +6.21% (8/8) | +0.84% (4/8) |
| 5CNA weighted | share | Session | 751.56 | 819.85 | 730.27 | 745.82 | +0.66% (6/8) | +9.48% (8/8) | -2.55% (2/8) |
| 5CNA weighted | share | First restricted | 85.35 | 169.58 | 85.63 | 87.45 | -2.30% (0/8) | +48.97% (8/8) | -2.91% (1/8) |
| 5CNA weighted | share | Last two | 170.03 | 161.88 | 154.95 | 160.73 | +5.59% (8/8) | +0.59% (5/8) | -4.72% (3/8) |
| 8GLV QN weighted | share | Session | 1857.65 | 2085.95 | 1759.13 | 1751.07 | +5.47% (8/8) | +16.28% (8/8) | +0.80% (5/8) |
| 8GLV QN weighted | share | First restricted | 218.98 | 483.25 | 215.62 | 215.83 | +1.32% (8/8) | +55.34% (8/8) | -0.07% (2/8) |
| 8GLV QN weighted | share | Last two | 440.39 | 437.86 | 409.30 | 407.98 | +7.57% (8/8) | +7.14% (8/8) | +0.82% (4/8) |

The first call with one worker on 5CNA in the pool experiment took
174.57 ms with Rate and 86.87 ms with Adaptive. However, the last
two chunks cost 1.87% more than Rate after the pool returned to
three workers. The gain on the first restricted call dominates the
session saving here.

## Capacity estimates and cost

For each workload the counts compare 64 estimates with the limits
set by the runner. The limit is an upper bound on available service.
A lower estimate can reflect time spent waiting for tasks to start.
Scan time includes submission, validation and waiting for all input
readers. The share divides total scan time by total Adaptive session
time. Some validation would be necessary on any CPU suffix.

| Input | Experiment | Equal | Lower | Higher | Median scan (ms) | Scan share |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | pool | 42 | 22 | 0 | 1.14 | 1.28% |
| 8GLV QN weighted | pool | 46 | 18 | 0 | 1.15 | 0.62% |
| 5CNA weighted | share | 44 | 20 | 0 | 1.19 | 1.38% |
| 8GLV QN weighted | share | 41 | 23 | 0 | 1.13 | 0.61% |

The 32 first drops to one worker or one core all gave an estimate
of one. The estimate matched all 80 one-resource calls and all 32
two-core calls. With three available, it matched 61 of 144 calls.
The other 83 estimates were low, including all 32 first calls.
Immediately after restoration the estimate reached three in 4 of
32 calls. One chunk later it reached three in 23 of 32. Starting
worker threads at different times can reduce observed concurrency.
Across all Adaptive sessions the scan accounted for 0.83% of
elapsed time.

### Rounding check

An offline check uses only the reversed rotations. It compares the
measured policy with simply rounding the same ratio up, bounded to
one through three. It holds the observed timings fixed. Changing the
policy could change the following measurements, so the check cannot
establish the speed of a different scheduler.

| Limit and call | Samples | Correct with margin | Correct without margin | Higher without margin |
| --- | ---: | ---: | ---: | ---: |
| One | 40 | 40 | 40 | 0 |
| Two | 16 | 16 | 16 | 0 |
| Three, first | 16 | 0 | 0 | 0 |
| Three, later | 56 | 33 | 39 | 0 |

Removing the margin would recover six additional matches with
three resources after startup. Neither rule recognized three on
any initial call in this subset. Keep the timed version until
another experiment measures the full effect of a new rule.

## Throughput and latency

Frames per second count the eight chunks and use complete session
time including the seed. The table gives median throughput over
eight trials and the nearest-rank 95th percentile of all 64 chunk
latencies.

| Input | Experiment | Route | Frames/s | p95 chunk (ms) |
| --- | --- | --- | ---: | ---: |
| 5CNA weighted | pool | gpu | 582.4 | 114.77 |
| 5CNA weighted | pool | rate | 528.2 | 182.17 |
| 5CNA weighted | pool | steady | 602.1 | 110.18 |
| 5CNA weighted | pool | adaptive | 589.7 | 112.13 |
| 8GLV QN weighted | pool | gpu | 108.4 | 267.21 |
| 8GLV QN weighted | pool | rate | 98.0 | 467.29 |
| 8GLV QN weighted | pool | steady | 114.5 | 237.95 |
| 8GLV QN weighted | pool | adaptive | 113.7 | 253.28 |
| 5CNA weighted | share | gpu | 585.4 | 114.55 |
| 5CNA weighted | share | rate | 536.7 | 169.93 |
| 5CNA weighted | share | steady | 602.5 | 112.60 |
| 5CNA weighted | share | adaptive | 590.0 | 113.24 |
| 8GLV QN weighted | share | gpu | 107.7 | 277.69 |
| 8GLV QN weighted | share | rate | 95.9 | 484.67 |
| 8GLV QN weighted | share | steady | 113.7 | 253.68 |
| 8GLV QN weighted | share | adaptive | 114.2 | 248.34 |

## Validation and resources

The [replay](../benchmarks/device/adaptive_report.py) reconstructs
capacity from the recorded CPU and wall times before selecting the
model for each chunk. It checks assignments, observed workers,
overlap, timings, allocations, binary identities and ordered geometry
digests. Every retained mesh was checked for positive orientation,
the complete cell set and hidden sites. The regenerated weighted
references include the [known Qhull disagreement](chunk_results.md#correctness-and-limits)
on QN frame 9 resolved by centered Qhull and exact integer checks.

The [180 controls](evidence/resident_adaptive_controls.jsonl) cover
ordinary and weighted inputs, single, mixed and double arithmetic,
one to three workers, candidate reuse on and off, direct transfers
and one or two pinned slots with compact or full IDs. They include
flat frames requiring strict recovery. Unweighted tests also force
an invalid coordinate and a CPU failure before reuse. Only the
[control runner](../benchmarks/device/worker_controls.py) injects a
timing sample to force a wide suffix. The performance trials use
measured timings throughout.

All 128 timed sessions passed, covering 41,088 meshes including
seeds and repeated positions. No timed frame needed recovery.
Of 10,240 updates on Adaptive, 649 went to the CPU and 9,591
to the GPU. Application buffers on QN reserved 108.25 MiB of
device memory and 26.51 MiB of pinned memory. On 5CNA the same
allocations were 48.54 and 11.92 MiB. These figures exclude
the CUDA context. [Process records](evidence/resident_adaptive_resources.jsonl)
show peak sampled process-tree RSS of 1,412.3 MiB while retaining
the outputs. All timing runs used one set of binaries on the same
shared host. The results are specific to these synthetic sequences
and controlled capacity changes.

## Reproduction

Use the [manifest](evidence/adaptive.sha256) at this revision.
The preceding steady manifest belongs to `6a70c50`. For CPU-only
replay use NumPy, SciPy and the matching native extension.

```bash
sha256sum --quiet -c devguide/evidence/adaptive.sha256
python -m benchmarks.device.adaptive_report
python -m pytest --receptor=llm tests benchmarks/device
```

For live measurements follow the [transfer build instructions](transfer_results.md#reproduction)
through the definition of `live_run`. Use a new scratch directory
and Cargo target, the same two inputs, one idle GPU selected by UUID
and four physical cores on Linux. Check the frozen binaries, card
availability, reservations and jobs before each run. The final command
validates the new records in scratch.

```bash
python -m benchmarks.device.chunk_inputs "$qn" --weighted > "$work/ref-qn.jsonl"
python -m benchmarks.device.chunk_inputs "$cna" --weighted > "$work/ref-cna.jsonl"
live_run controls -m benchmarks.device.worker_controls "$work/cuda" --adaptive
sleep 6
live_run cs -m benchmarks.device.group_bench "$work/cuda" "$cna" --adaptive share --weighted --widths 9
sleep 7
live_run qp -m benchmarks.device.group_bench "$work/cuda" "$qn" --adaptive pool --weighted --widths 4
sleep 8
live_run cp -m benchmarks.device.group_bench "$work/cuda" "$cna" --adaptive pool --weighted --widths 9
sleep 8
live_run qs -m benchmarks.device.group_bench "$work/cuda" "$qn" --adaptive share --weighted --widths 4
sleep 8
live_run cs-r -m benchmarks.device.group_bench "$work/cuda" "$cna" --adaptive share --weighted --widths 9 --reverse
sleep 8
live_run qp-r -m benchmarks.device.group_bench "$work/cuda" "$qn" --adaptive pool --weighted --widths 4 --reverse
sleep 8
live_run cp-r -m benchmarks.device.group_bench "$work/cuda" "$cna" --adaptive pool --weighted --widths 9 --reverse
sleep 9
live_run qs-r -m benchmarks.device.group_bench "$work/cuda" "$qn" --adaptive share --weighted --widths 4 --reverse
python -m benchmarks.device.adaptive_report --directory "$work"
```
