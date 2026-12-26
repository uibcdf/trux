# Scheduling CPU work alongside compact CUDA batches

17 December 2026 · Ixtlilton · Xeon E5-2630 v4 · RTX 2080 Ti · CUDA 12.9

## Decision

For the tested 8GLV QN sequence with fixed weights and mixed arithmetic,
the new allocation policy saved **10.88%** over the previous
adaptive scheduler and **5.57%** over GPU service alone. The new
scheduler won eight of eight complete comparisons against the previous
scheduler and seven of eight against GPU service. Most of the gain
over the previous scheduler came from the **first** CPU assignment.

The choice is less clear on 5CNA. The full sessions saved 1.42%
against the previous scheduler, but the three chunks after the
initial measurement cost 2.44% more. Keep both policies available in
the private benchmark sessions. Long runs with different chunk lengths,
host contention and real trajectories need their own measurements.
The public CPU package and consumer integrations are unchanged.

## Complete sessions

The [runner](../benchmarks/device/group_bench.py) compares four
policies on the same binary and the same [compact transfer](transfer_results.md).
One physical core serves the GPU. Hybrid configurations can also use
three CPU workers for strict construction. The GPU processes a prefix
of every chunk. CPU workers process the remaining frames. The caller
receives oriented cells and hidden IDs in original frame order.

- **GPU** sends all geometry to the device.
- **Fixed** assigns the last three frames of every chunk to the CPU.
- **Previous** uses [the earlier adaptive policy](sustain_results.md).
- **Worker rounds** starts with one frame per worker on these inputs,
  then predicts how many rounds can finish alongside the GPU.

Each session opens with fixed weights or none, processes a seed,
one individual update, four chunks and another individual update,
then closes. Individual updates go directly to the GPU, including
on hybrid routes. Both inputs use binary64 coordinates, two pinned
slots and reuse of candidate IDs. Every frame gets a fresh mesh.
A group is the maximum number of frames submitted together on the
device. The caller supplies the entire chunk in one call.

QN uses groups of four and chunks of 25, 7, 50 and 23 frames.
5CNA uses groups of nine and chunks of 55, 17, 110 and 53 frames.
Both use synthetic motion in repeated forward and backward passes
over the [reference frames](evidence/resident_chunk_inputs.jsonl).
The short chunk tests whether a calibrated scheduler can avoid CPU work.
The largest chunk tests whether a second CPU round is worthwhile.

The [records](evidence/resident_worker.jsonl) include setup, the
seed, validation, choosing the split, all transfers, construction,
synchronization, host materialization and close. Input generation,
warming the CUDA module and independently checking all retained
results after close are outside the timed interval.

Each route occupies each position once in a four-way rotation.
Weighted mixed runs include a second rotation with each order
reversed. The other two runs are shorter checks with four pairs each.
Time columns are medians in milliseconds. Each saving compares worker
rounds against the indicated baseline using the median of
`100 × (1 − new / baseline)` within matched pairs. Parentheses show
wins and total pairs. Ratios of separate medians can differ from
paired estimates.

| Input | Arithmetic | GPU | Fixed | Previous | Worker rounds | vs GPU | vs fixed | vs previous |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8GLV QN weighted | mixed | 1050.21 | 1101.74 | 1110.71 | 989.44 | +5.57% (7/8) | +10.76% (8/8) | +10.88% (8/8) |
| 5CNA weighted | mixed | 400.55 | 402.34 | 389.98 | 389.91 | +2.88% (8/8) | +3.23% (8/8) | +1.42% (6/8) |
| 8GLV QN weighted | double | 1413.21 | 1421.24 | 1366.77 | 1284.94 | +8.88% (4/4) | +9.27% (4/4) | +6.12% (4/4) |
| 8GLV QN ordinary | mixed | 1056.02 | 1108.97 | 1129.99 | 986.09 | +7.36% (4/4) | +11.46% (4/4) | +13.40% (4/4) |

## Where the time goes

The first 25-frame QN chunk exposes a mismatch between the size of
a GPU group and the number of CPU workers. The previous policy uses
up to two CPU rounds capped at the GPU group size. Assigning four
frames to three workers makes one worker process a second frame.
The new policy samples three. The seven-frame chunk then stays on the
GPU. On the 50-frame chunk the new policy can assign six CPU frames
when its measured rates allow it.

The table gives median time per chunk in milliseconds. Each value in
parentheses is an observed CPU frame count. Several counts indicate
different assignments across sessions. All CPU samples contribute
real output frames.

| Input | Arithmetic | Route | Initial | Short | Long | Last |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 8GLV QN weighted | mixed | GPU | 258.22 (0) | 79.32 (0) | 413.81 (0) | 203.08 (0) |
| 8GLV QN weighted | mixed | Fixed | 224.60 (3) | 183.69 (3) | 390.93 (3) | 191.03 (3) |
| 8GLV QN weighted | mixed | Previous | 350.40 (4) | 77.94 (0) | 386.85 (4) | 188.22 (3) |
| 8GLV QN weighted | mixed | Worker rounds | 235.75 (3) | 79.12 (0) | 378.79 (3/6) | 187.19 (0/3) |
| 5CNA weighted | mixed | GPU | 86.29 (0) | 32.55 (0) | 163.53 (0) | 82.95 (0) |
| 5CNA weighted | mixed | Fixed | 84.06 (3) | 46.11 (3) | 160.08 (3) | 78.32 (3) |
| 5CNA weighted | mixed | Previous | 93.23 (6) | 33.05 (0) | 151.30 (9) | 74.93 (0/6) |
| 5CNA weighted | mixed | Worker rounds | 83.34 (3) | 32.77 (0) | 152.38 (6/9/12) | 83.31 (0/6) |
| 8GLV QN weighted | double | GPU | 342.10 (0) | 102.44 (0) | 577.53 (0) | 280.98 (0) |
| 8GLV QN weighted | double | Fixed | 315.49 (3) | 189.02 (3) | 548.70 (3) | 266.09 (3) |
| 8GLV QN weighted | double | Previous | 371.05 (4) | 102.11 (0) | 532.92 (4) | 250.70 (3) |
| 8GLV QN weighted | double | Worker rounds | 300.66 (3) | 102.77 (0) | 520.45 (6) | 251.81 (3) |
| 8GLV QN ordinary | mixed | GPU | 254.05 (0) | 80.01 (0) | 420.50 (0) | 205.72 (0) |
| 8GLV QN ordinary | mixed | Fixed | 243.10 (3) | 181.43 (3) | 396.67 (3) | 188.93 (3) |
| 8GLV QN ordinary | mixed | Previous | 368.42 (4) | 79.92 (0) | 391.66 (4) | 193.33 (3) |
| 8GLV QN ordinary | mixed | Worker rounds | 240.85 (3) | 80.05 (0) | 378.65 (6) | 188.34 (3) |

## After calibration

This comparison sums the last three chunks in each session.
It excludes both individual updates, opening, the seed, the
calibration chunk and closing. The weighted QN result in mixed
arithmetic saved 0.89% against the previous policy with five wins in
eight pairs. A stream of already calibrated calls may see much
less benefit than a short session. These three calls cover changing
sizes and do not establish a steady-state rate.

| Input | Arithmetic | GPU | Fixed | Previous | Worker rounds | vs previous |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 8GLV QN weighted | mixed | 698.09 | 763.56 | 655.85 | 645.07 | +0.89% (5/8) |
| 5CNA weighted | mixed | 279.06 | 284.44 | 259.51 | 268.63 | -2.44% (3/8) |
| 8GLV QN weighted | double | 960.61 | 1001.33 | 885.67 | 874.72 | +1.59% (4/4) |
| 8GLV QN ordinary | mixed | 707.19 | 766.18 | 665.24 | 646.14 | +2.39% (4/4) |

## Implementation and checks

The [new policy](../benchmarks/device/sustain.py) keeps the six-group
threshold for a first sample, ignores any service with GPU recovery
when learning costs and probes again after eight eligible GPU-only
calls. On an uncalibrated call it sends one frame per worker, capped
at one device group. After calibration it considers multiples of this
count up to two device groups, always leaving a nonempty GPU prefix.
For each candidate, the [common model](../benchmarks/device/balance.py)
takes the slower of the predicted prefix and suffix times. It chooses
a split only when this predicts more than 5% savings over GPU service.
The suffix is validated in group-sized slices before dispatch. A wider
suffix does not increase the reserved device or pinned allocation.
Queued CPU work is still drained on failure.

The [controls](evidence/resident_worker_controls.jsonl) cover 180
configurations. They combine single, mixed and double arithmetic,
both weight settings, one to three workers, candidate reuse on and
off, direct transfers and one or two pinned slots with 16-bit or
32-bit IDs. The [control runner](../benchmarks/device/worker_controls.py)
forces flat seeds in the GPU prefix. After checking cold behavior it
injects a synthetic timing sample to force a CPU suffix longer than
one group, six or eight frames with a group size of four. The actual
meshes come from the device and CPU workers, including strict recovery.
Unweighted runs also inject an invalid coordinate and a duplicate
position at the end of the suffix. Both outputs from successful calls
must survive reuse and close. The reference uses strict CPU geometry
and Qhull. Injected timings are absent from all performance runs.

The [verifier](../benchmarks/device/worker_report.py) replays each
decision from earlier observations and checks CPU assignments, reported
overlap, output order, timing, allocations and binary identities.
Overlap measures intersecting host call intervals. The clocks before
and after each session can miss changes within a session. Both the
CPU and GPU performance can vary on this shared host.

The timing runs checked 14,528 meshes in 96 sessions, including the
initial seeds and repeated frames. Of 3,608 updates on the new route,
285 went to the CPU and 3,323 to the GPU. QN reserved 108.25 MiB of
device storage and 26.51 MiB of pinned memory. The corresponding
5CNA reservations were 48.54 and 11.92 MiB. The [process records](evidence/resident_worker_resources.jsonl)
show peak sampled process-tree RSS of 1,001.7 MiB including retained
output arrays. The application allocations exclude the CUDA context.

## Reproduction

Use this revision for the [manifest](evidence/worker.sha256) and
`0907829` for the earlier transfer manifest. Offline checks need
NumPy, SciPy and the matching CPU extension.

```bash
sha256sum --quiet -c devguide/evidence/worker.sha256
python -m benchmarks.device.worker_report
python -m pytest --receptor=llm benchmarks/device
```

To measure again follow the [transfer build instructions](transfer_results.md#reproduction)
through the definition of `live_run`. Use a fresh scratch directory
and Cargo target, one idle GPU by UUID and four physical cores. Keep
the same binary checks and test the scheduler and card availability
before each run. Use the same `qn` and `cna` paths as the transfer
study. New runs should stay separate from the archived evidence.

```bash
live_run qn -m benchmarks.device.group_bench "$work/cuda" "$qn" --policies --weighted --widths 4
live_run cna -m benchmarks.device.group_bench "$work/cuda" "$cna" --policies --weighted --widths 9
sleep 7
live_run cna-r -m benchmarks.device.group_bench "$work/cuda" "$cna" --policies --weighted --widths 9 --reverse
sleep 7
live_run qn-r -m benchmarks.device.group_bench "$work/cuda" "$qn" --policies --weighted --widths 4 --reverse
live_run controls -m benchmarks.device.worker_controls "$work/cuda"
sleep 5
live_run double -m benchmarks.device.group_bench "$work/cuda" "$qn" --policies --weighted --widths 4 --mode double
sleep 8
live_run ordinary -m benchmarks.device.group_bench "$work/cuda" "$qn" --policies --widths 4 --reverse
```

The timing file contains the records in order `qn`, `qn-r`, `cna`,
`cna-r`, `double`, `ordinary`. Keep the six control records together
in a separate file.
