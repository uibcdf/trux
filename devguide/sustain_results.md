# Calibrating CPU and GPU work during a continuous sequence

17 December 2026 · Ixtlilton · Xeon E5-2630 v4 · RTX 2080 Ti · CUDA 12.9

## Decision

When large chunks are already available and three CPU workers can join
the GPU, the [new scheduler](../benchmarks/device/sustain.py) is worth
testing. On the two weighted inputs it finished ahead of GPU-only
service in all twelve complete sessions. The median paired savings were
**6.76% on 5CNA** and **7.52% on 8GLV chain QN**. Most of that advantage
was already available with the [earlier scheduler](balance_results.md)
under the same continuous workload. Changing calibration saved a further
0.35% and 1.32% respectively in the paired comparison with that scheduler.

Without weights the new policy also finished ahead of GPU-only
service in all twelve pairs. Against the earlier hybrid policy it
lost a median 0.14% on ordinary 5CNA and saved 0.90% on ordinary QN.
For this workload on QN, the later probe reduced both time and CPU
assignments. On 5CNA the earlier policy used fewer CPU frames for
comparable elapsed time. We have no basis for a universal switch.

These results cover synthetic displacements, repeated positions and a
single machine. Keep live updates and short requests on their existing
paths. Use the experimental policies in the benchmark tree. The public
CPU package, OpenCASTp and TopoMT remain unchanged.

## Complete sessions

Each row covers six sessions per route. Values are median milliseconds
from opening the session through close. For each rotation the paired
saving is `100 × (1 − sustained time / comparison time)`. The last
two columns show its median and the number of faster sessions.
Pairing before taking the median can change the ranking of close times.

| Input | GPU | Earlier hybrid | New hybrid | Savings vs GPU | Savings vs earlier |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | 1236.0 | 1149.0 | 1147.7 | +7.02% (6/6) | -0.14% (3/6) |
| 5CNA weighted | 1254.0 | 1171.0 | 1172.3 | +6.76% (6/6) | +0.35% (3/6) |
| 8GLV QN ordinary | 2386.1 | 2244.8 | 2215.3 | +7.22% (6/6) | +0.90% (5/6) |
| 8GLV QN weighted | 2369.1 | 2229.7 | 2197.1 | +7.52% (6/6) | +1.32% (5/6) |

The [runner](../benchmarks/device/sustain_bench.py) uses every ordering
of the three routes once per input. Each trial opens a fresh session
with one seed, then processes ten calls without checking results between
calls. The CUDA runtime and module are warm. All three routes use
binary64 input, mixed CUDA arithmetic, a fixed particle order, cached
candidate IDs, two pinned slots and the [five-block cap](chunk_results.md#scheduling-rule).
The CPU reconstructs its frames with strict arithmetic. Both hybrid
routes reserve one of four admitted cores for device service and allow
three geometry workers. GPU-only service has one admitted core.

| Structure | Sites | Frames per GPU group | First call | Each of calls 2–9 | Last call | Total including seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA | 7,232 | 9 | 36 | 72 | 36 | 649 |
| 8GLV QN | 36,193 | 3 | 12 | 24 | 12 | 217 |

The first call follows the [original positions](chunk_results.md#correctness-and-limits)
forward, each large chunk traverses them backward and forward, and
the last call returns along the same path. We keep one optional
weight vector for the session. Coordinates come from the same synthetic
walk as the earlier trial. Replaying them lets us check every frame
against the same independent references. The constructors rebuild each
mesh and never cache completed results.

## How calibration changes

The earlier policy starts measuring CPU service at three GPU groups.
It sends at most one frame to each worker in its first probe. That
short sample can overestimate the cost of later rounds and prevent
further CPU work. On QN a short first call can also finish on GPU
before the CPU sample would be ready.

The new policy waits for **six GPU groups** before its first CPU
assignment. It uses up to **two frames per worker**, capped at one
GPU group. The first call here stays entirely on the GPU. The second
call assigns six frames on 5CNA or three on QN to the CPU. These
are real output frames. Calibration adds no duplicate computation.
Only a successful GPU prefix without recovery can update estimates.
After eight eligible GPU-only calls the policy probes again. Shorter
calls update device cost without advancing this counter.

Subsequent splits use the same completion estimates and 5% threshold
as the [earlier model](balance_results.md#how-a-call-is-scheduled).
The last short call may therefore use CPU workers when the first
call of the same length did not. A session whose calls never reach
six groups never starts the CPU workers. Six groups and two rounds
are experimental choices. This study varies them together.

## Where time is spent

The [recorded calls](evidence/resident_sustain.jsonl) include host
snapshots, lazy worker startup, scheduling, transfers, synchronization
and materialization. Times are medians in ms per call. For calls 3–9
we take the median within each session before summarizing the sessions.
The last two columns count calls with concurrent host geometry work
and total CPU frames across all six sessions. The first large call is
where the new policy first starts CPU workers.

| Input | Route | Call 1 | Call 2 | Calls 3–9 | Call 10 | Both | CPU frames |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | gpu | 90.2 | 156.8 | 125.7 | 70.8 | 0/60 | 0 |
| 5CNA ordinary | balanced | 82.2 | 147.6 | 117.1 | 63.0 | 52/60 | 410 |
| 5CNA ordinary | sustained | 89.7 | 150.0 | 115.8 | 63.9 | 54/60 | 450 |
| 5CNA weighted | gpu | 90.8 | 158.7 | 126.1 | 72.4 | 0/60 | 0 |
| 5CNA weighted | balanced | 82.8 | 141.6 | 122.3 | 65.2 | 44/60 | 335 |
| 5CNA weighted | sustained | 89.8 | 148.3 | 120.1 | 63.9 | 54/60 | 450 |
| 8GLV QN ordinary | gpu | 177.3 | 255.9 | 249.3 | 137.9 | 0/60 | 0 |
| 8GLV QN ordinary | balanced | 180.4 | 244.6 | 228.2 | 138.6 | 54/60 | 162 |
| 8GLV QN ordinary | sustained | 177.8 | 235.3 | 226.7 | 137.4 | 48/60 | 144 |
| 8GLV QN weighted | gpu | 172.2 | 249.4 | 249.0 | 136.7 | 0/60 | 0 |
| 8GLV QN weighted | balanced | 191.4 | 233.2 | 229.2 | 137.7 | 54/60 | 162 |
| 8GLV QN weighted | sustained | 174.2 | 235.9 | 226.9 | 137.1 | 48/60 | 144 |

On weighted QN both hybrid policies gave three of each 24 frames
to the CPU in all eight large calls. The new policy saved the first
CPU assignment, reducing CPU frames from 162 to 144. On weighted 5CNA
the new policy used CPU workers more consistently. It assigned 450
frames across the six sessions compared with 335 previously. The
small difference in elapsed time matters when other processes could
use those cores.

## Cumulative time saved

Each column gives median paired **GPU time minus new hybrid time**
in ms through that call. Positive values favor the new policy. The
first nine columns sum opening, seed and measured call durations.
Column 10 uses the entire measured session including inter-call
bookkeeping and close. These intermediate sums describe progress in
a running session. They cannot establish the best choice for a job
that stops earlier.

| Input | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | +1.2 | +10.2 | +22.2 | +34.0 | +43.4 | +51.3 | +60.3 | +73.3 | +81.9 | +87.7 |
| 5CNA weighted | +0.9 | +15.2 | +27.1 | +33.3 | +40.3 | +46.0 | +53.0 | +64.9 | +75.2 | +85.1 |
| 8GLV QN ordinary | -1.5 | +16.8 | +38.5 | +65.2 | +84.4 | +103.0 | +125.0 | +147.6 | +172.9 | +172.5 |
| 8GLV QN weighted | -3.2 | +11.0 | +34.4 | +56.0 | +79.5 | +105.2 | +127.6 | +151.9 | +178.4 | +178.7 |

The weighted QN median moves from a deficit of 3.2 ms after the first
call to a saving of 11.0 ms after the first large chunk. Both policies
use only the GPU on the first call in this comparison. The small
difference at that point includes session creation and normal variance.

## Validation and resource limits

- The [offline verifier](../benchmarks/device/sustain_report.py) checks
  input and program identities, all six orders, exact timing sums,
  CPU budgets, device allocations, status codes and ordered geometry
  fingerprints. It replays the CPU count for each call using only
  preceding timings. A hybrid call must record a nonzero intersection
  between worker intervals and the GPU service window.
- All 72 sessions returned **31,176 meshes** including seeds and
  replays. After close, up to four verification threads checked
  index bounds, positive orientation, every tetrahedron with its
  multiplicity and all hidden IDs against the original CPU and Qhull
  references. These include the [exact check for weighted QN frame 9](chunk_results.md#correctness-and-limits).
  Timed calls required zero recovery.
- The [108 controls](evidence/resident_sustain_controls.jsonl) cover
  ordinary and weighted inputs in single, double and mixed precision,
  one to three CPU workers, zero to two pinned slots and candidate reuse
  off or on. They exercise a short call and two larger probes, preserving
  outputs across buffer reuse and close. Two flat seeds force strict
  recovery in each long prefix. In single precision all other GPU frames
  in the recorded probe also required recovery. Ordinary cases include
  a duplicate on the CPU. Timing claims cover mixed arithmetic only.
- Device and pinned allocations remain 60.45 and 23.84 MiB for 5CNA,
  or 101.20 and 39.76 MiB for QN. This benchmark deliberately retains
  every result until close. [Process samples](evidence/resident_sustain_resources.jsonl)
  include the outputs and subsequent verification. Peak sampled RSS
  reached 1,348.8 MiB. An application that consumes each chunk before
  requesting another can release those arrays sooner.
- Measure uninterrupted calls with fresh coordinates on held-out real
  trajectories, different loads and additional devices before changing
  dispatch. This experiment does not cover live arrival latency,
  downstream analysis or mesh reuse between integration steps.

## Reproduction

From the repository root with NumPy, SciPy and a matching T-Rux
extension, run the following checks without a GPU.

```bash
sha256sum --quiet -c devguide/evidence/sustain.sha256
python -m benchmarks.device.sustain_report
python -m pytest --receptor=llm benchmarks/device/test_{sustain,balance,hybrid,chunks}.py
```

To repeat the measurements, use the [earlier build instructions](balance_results.md#reproduction)
through the definition of `run_balance`, with a fresh target and scratch
directory. Set `cna` and `qn` as in the linked guide. Select an idle GPU
by its UUID, four available physical cores and the same fixed thread
limits. Check device availability before each process. Keep new
measurements separate from the committed evidence.

```bash
run_balance sustain_controls > "$work/sustain_controls.jsonl"
{
    for f in "$cna" "$qn"; do
        for kind in ordinary weighted; do
            flags=()
            if [[ $kind == weighted ]]; then flags+=(--weighted); fi
            run_balance sustain_bench "$f" "${flags[@]}"
            run_balance sustain_bench "$f" "${flags[@]}" --reverse
        done
    done
} > "$work/sustain.jsonl"
```
