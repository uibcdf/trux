# How much does cold CPU calibration affect hybrid batches?

17 December 2026 · Ixtlilton · Xeon E5-2630 v4 · RTX 2080 Ti · CUDA 12.9

## Decision

Keep the new policy for further hybrid tests, especially for 5CNA.
On sequences starting with a long chunk it saved **6.01%** over
the previous worker scheduler on 5CNA and **1.22%** on QN. The
corresponding savings against GPU service alone were **7.57%** and
**9.01%**. The clearest benefit came after calibration on 5CNA.

There is little evidence for a universal first assignment. On QN,
using two worker rounds on the first long chunk beat one round
only four times in eight pairs. Keep both schedulers available in
the private benchmarks. The public CPU API and clients are unchanged.

## What changed

The [worker experiment](worker_results.md) exposed a problem on 5CNA.
A high first estimate of CPU time could leave the workers idle in a
later 53-frame chunk. Sending three frames to the CPU removes only
1.5 effective GPU frames in the [cost model](../benchmarks/device/balance.py).
That saves about 2.8% of predicted device time. Six CPU frames could
save twice as much, but a slow first measurement can make two CPU
rounds look too expensive.

[RateSession](../benchmarks/device/sustain.py) changes the private
scheduler in three places. One step is the smaller of the worker
count and the device group size.

1. Before a successful CPU measurement, send one step to the CPU per
   six full GPU groups in the chunk, up to two steps. All measured
   frames contribute to the returned result.
2. If the usual 5% test would keep all work on the GPU, permit one
   more CPU sample when the chunk spans at least three device groups
   and the CPU step should take less than 95% of the remaining GPU
   time. This exception expires after the second clean CPU measurement.
3. Replace the first CPU estimate with that second measurement.
   Subsequent CPU and GPU estimates use the existing half-weight
   smoothing. A call with any GPU recovery updates neither estimate.
   After eight eligible GPU-only calls the existing one-step probe
   still applies.

The GPU keeps a prefix and the host computes a contiguous suffix.
There are three CPU workers plus one core serving the GPU. GPU-only
runs have one service core. The same native library, device kernel,
two compact pinned buffers and candidate reuse apply to all routes.
There is no device-specific speed ratio or input identifier in the
decision. Individual updates use the GPU directly.

## Matched sessions

The [runner](../benchmarks/device/group_bench.py) uses mixed device
arithmetic, binary64 input and fixed weights. CPU workers compute
strict geometry. The workload uses synthetic displacements of
7,232 sites in 5CNA and 36,193 in chain QN of 8GLV. Ordered
forward and backward passes reuse the [reference positions](evidence/resident_chunk_inputs.jsonl).
Every call constructs new meshes.

| Input | GPU group size | Long first chunk and four following chunks | Variable sequence including individual updates |
| --- | ---: | --- | --- |
| QN | 4 | 50, 23, 25, 23, 25 | 1, 25, 7, 50, 23, 1 |
| 5CNA | 9 | 110, 53, 55, 53, 55 | 1, 55, 17, 110, 53, 1 |

The [records](evidence/resident_rate.jsonl) cover two four-way rotations
per workload. Each route occupies each position twice, once in each
ordering direction. **GPU** sends all work to the device.
**Sustained** starts with up to two CPU rounds capped at a GPU
group. **Workers** starts with one round. **Rate** is the new policy.
The variable sequence starts with the same CPU assignment for
Workers and Rate. Only the long sequence tests a larger initial
assignment against Workers.

The timer covers opening, the seed, validation, scheduling, transfers,
geometry, any recovery, host arrays, synchronization and close.
CUDA module warmup, input generation and checking retained results
after close are outside the timer. Chunk rows exclude setup, seed,
individual updates and close. Later chunks include the final chunk,
also shown separately. Times are medians in milliseconds. Each saving
is the median of `100 × (1 − Rate / baseline)` over the eight pairs.
Parentheses count faster pairs. A ratio of two median times can
differ from the paired saving.

| Input | Sequence | Interval | GPU | Sustained | Workers | Rate | vs GPU | vs Sustained | vs Workers |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8GLV QN weighted | long | Session | 1352.49 | 1234.10 | 1245.60 | 1230.45 | +9.01% (8/8) | +0.42% (5/8) | +1.22% (6/8) |
| 8GLV QN weighted | long | First chunk | 466.20 | 422.05 | 426.40 | 421.08 | +7.62% (7/8) | +0.76% (6/8) | +0.80% (4/8) |
| 8GLV QN weighted | long | Later chunks | 843.09 | 755.25 | 759.74 | 757.38 | +10.09% (8/8) | -0.12% (3/8) | +0.31% (6/8) |
| 8GLV QN weighted | long | Final chunk | 217.82 | 194.36 | 194.60 | 194.91 | +10.30% (8/8) | -0.25% (3/8) | +0.13% (4/8) |
| 5CNA weighted | long | Session | 515.97 | 494.74 | 511.25 | 478.52 | +7.57% (8/8) | +3.05% (8/8) | +6.01% (8/8) |
| 5CNA weighted | long | First chunk | 161.80 | 155.29 | 160.51 | 154.80 | +4.07% (8/8) | +0.37% (5/8) | +3.49% (8/8) |
| 5CNA weighted | long | Later chunks | 336.33 | 316.76 | 327.30 | 301.58 | +10.18% (8/8) | +4.60% (8/8) | +7.91% (7/8) |
| 5CNA weighted | long | Final chunk | 84.53 | 76.91 | 81.23 | 75.91 | +10.21% (8/8) | +0.20% (4/8) | +6.49% (7/8) |
| 5CNA weighted | variable | Session | 400.99 | 375.46 | 379.33 | 375.33 | +6.77% (8/8) | -0.23% (4/8) | +0.59% (6/8) |
| 5CNA weighted | variable | First chunk | 86.26 | 86.48 | 82.69 | 82.79 | +3.91% (8/8) | +4.03% (5/8) | +0.29% (5/8) |
| 5CNA weighted | variable | Later chunks | 277.74 | 257.00 | 262.21 | 255.96 | +7.77% (8/8) | +0.15% (4/8) | +1.79% (6/8) |
| 5CNA weighted | variable | Final chunk | 82.75 | 73.86 | 81.14 | 73.86 | +10.92% (8/8) | +0.33% (4/8) | +8.12% (8/8) |
| 8GLV QN weighted | variable | Session | 1054.46 | 1051.86 | 965.70 | 972.99 | +6.82% (8/8) | +7.85% (8/8) | -1.09% (2/8) |
| 8GLV QN weighted | variable | First chunk | 267.22 | 314.25 | 232.16 | 242.55 | +7.35% (6/8) | +23.20% (8/8) | -6.06% (2/8) |
| 8GLV QN weighted | variable | Later chunks | 695.39 | 647.04 | 635.39 | 636.86 | +8.32% (8/8) | +1.42% (8/8) | -0.04% (4/8) |
| 8GLV QN weighted | variable | Final chunk | 203.41 | 184.42 | 184.23 | 185.11 | +9.08% (8/8) | -0.01% (4/8) | -0.33% (3/8) |

## CPU assignments

Each comma-separated entry gives the CPU frame count for one chunk.
Slashes list alternatives observed across the eight sessions.
Individual updates are omitted.

| Input | Sequence | Policy | Frames assigned to CPU in chunk order |
| --- | --- | --- | --- |
| 8GLV QN weighted | long | sustained | 4, 3, 3, 3, 3 |
| 8GLV QN weighted | long | workers | 3, 0/3, 0/3, 0/3, 0/3 |
| 8GLV QN weighted | long | rate | 6, 3, 3, 3, 3 |
| 5CNA weighted | long | sustained | 6, 0, 3/6, 0/6, 3/6 |
| 5CNA weighted | long | workers | 3, 0/6, 3/6, 0/6, 3/6 |
| 5CNA weighted | long | rate | 6, 3/6, 6, 6, 6 |
| 5CNA weighted | variable | sustained | 6, 0, 9, 6 |
| 5CNA weighted | variable | workers | 3, 0, 9/12/15, 0/6 |
| 5CNA weighted | variable | rate | 3, 0, 6/9/12/15, 6 |
| 8GLV QN weighted | variable | sustained | 4, 0, 4, 3 |
| 8GLV QN weighted | variable | workers | 3, 0, 3/6, 0/3 |
| 8GLV QN weighted | variable | rate | 3, 0, 6, 3 |

After the first 110-frame chunk on 5CNA the previous worker policy
kept all 53 frames on the GPU in seven of eight runs. Rate used three
or six CPU frames and then assigned six on every remaining call.
The four later chunks saved 7.91% against Workers and 4.60% against
Sustained. In the variable sequence Workers and Rate both start with
three CPU frames. Rate assigned six frames in the last chunk in all
eight trials. Workers did so in four. The final chunk saved 8.12%
against Workers, but the whole session saved only 0.59% and cost
0.23% more than Sustained.

On QN the first long chunk left enough work on the device to overlap
six CPU frames. The median CPU span was 357.46 ms and median device
service was 415.44 ms. Most later assignments already used three CPU
frames under Workers. The later chunks saved just 0.31% against
Workers and cost 0.12% more than Sustained. In the variable sequence
the whole session cost 1.09% more than Workers, with only two wins
in eight pairs. Rate took 6.06% longer on the first chunk
despite identical assignments. Later chunks differed by just 0.04%.
These differences do not establish a consistent advantage on QN.

## Validation and limits

The [offline verifier](../benchmarks/device/rate_report.py) replays
decisions from earlier observations. It checks the schedule, allocations,
timing bounds, reported CPU overlap, binary identities and ordered
geometry digests. During the [live comparison](../benchmarks/device/sustain_bench.py),
each retained mesh must have positive orientation and match the
complete cell set and hidden IDs of the strict CPU reference.
We regenerated all 50 weighted reference frames and their meshes.
The [known Qhull disagreement](chunk_results.md#correctness-and-limits)
at QN frame 9 recurred. Centered Qhull matched the strict reference,
and [exact integer checks](../benchmarks/device/hint_reference.py)
confirmed the same two cells and rejected three alternatives.

The [recovery controls](evidence/resident_rate_controls.jsonl)
exercise 180 configurations with single, mixed and double arithmetic,
ordinary and weighted inputs, one to three workers, candidate reuse on
and off, direct transfers and one or two pinned slots with compact or
full IDs. They include invalid input, worker failure, reuse after a
failure and flat frames. The [control runner](../benchmarks/device/worker_controls.py)
injects timing only to force a wide suffix. The timing runs use
observed costs throughout.

The 128 timed sessions checked 26,240 meshes, including seeds and
repeated positions. Rate assigned 618 of 6,528 updates to CPU workers
and 5,910 to the GPU. No timed frame needed recovery. All four routes
reserved the same application buffers for a given input. QN used
108.25 MiB of device memory and 26.51 MiB of pinned memory. The
corresponding reservations for 5CNA were 48.54 and 11.92 MiB.
These figures exclude the CUDA context. The [resource records](evidence/resident_rate_resources.jsonl)
show a peak sampled process-tree RSS of 1,173.9 MiB including retained
output arrays.

These are short sessions with repeated synthetic positions on one
shared host. Measurements of CPU overlap use host call intervals.
SM clocks sampled before and after a session cannot rule out changes
during it. The experiment does not establish long-run throughput
on real trajectories or a general threshold for other GPUs.

## Reproduction

Use this revision with the [manifest](evidence/rate.sha256) and
`8358bb5` for the earlier worker manifest. To replay without CUDA,
use the matching CPU extension, NumPy and SciPy.

```bash
sha256sum --quiet -c devguide/evidence/rate.sha256
python -m benchmarks.device.rate_report
python -m pytest --receptor=llm benchmarks/device
```

For a new measurement follow the [transfer instructions](transfer_results.md#reproduction)
through the definition of `live_run`. Use a fresh scratch directory
and Cargo target, the same two inputs, four physical cores and one
idle GPU selected by UUID. Check Slurm, device availability and the
binary digests before each run. Keep the new data in scratch.

Regenerate the weighted entries in the chunk reference file with
the first two commands. Compare their JSON values with the archived references.

```bash
python -m benchmarks.device.chunk_inputs "$qn" --weighted > "$work/ref-qn.jsonl"
python -m benchmarks.device.chunk_inputs "$cna" --weighted > "$work/ref-cna.jsonl"
live_run controls -m benchmarks.device.worker_controls "$work/cuda" --rate
live_run cna -m benchmarks.device.group_bench "$work/cuda" "$cna" --rate long --weighted --widths 9
sleep 7
live_run qn -m benchmarks.device.group_bench "$work/cuda" "$qn" --rate long --weighted --widths 4
sleep 7
live_run cv -m benchmarks.device.group_bench "$work/cuda" "$cna" --rate variable --weighted --widths 9
sleep 7
live_run qn-r -m benchmarks.device.group_bench "$work/cuda" "$qn" --rate long --weighted --widths 4 --reverse
sleep 7
live_run cna-r -m benchmarks.device.group_bench "$work/cuda" "$cna" --rate long --weighted --widths 9 --reverse
sleep 7
live_run cv-r -m benchmarks.device.group_bench "$work/cuda" "$cna" --rate variable --weighted --widths 9 --reverse
sleep 7
live_run qv -m benchmarks.device.group_bench "$work/cuda" "$qn" --rate variable --weighted --widths 4
sleep 8
live_run qv-r -m benchmarks.device.group_bench "$work/cuda" "$qn" --rate variable --weighted --widths 4 --reverse
```

Concatenate the timing files in the order `qn`, `qn-r`, `cna`,
`cna-r`, `cv`, `cv-r`, `qv`, `qv-r`. Keep the six control records
separate.
