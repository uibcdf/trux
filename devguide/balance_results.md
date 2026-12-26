# Scheduling CPU and CUDA work for variable chunks

17 December 2026 · Ixtlilton · Xeon E5-2630 v4 · RTX 2080 Ti · CUDA 12.9

## Decision

Keep GPU-only service as the starting point on this machine. The
[adaptive scheduler](../benchmarks/device/balance.py) reduces waiting
compared with the [fixed split](hybrid_results.md) on variable chunks.
It has yet to establish a repeatable advantage over the current GPU
constructor for a complete session. The policy lives in the private benchmark tree. Public
T-Rux dispatch and consumer code are unchanged.

## Variable chunks

[Four rotations](evidence/resident_balance.jsonl) put each route in
each position once. A fresh session handles one seed and four calls.
The calls replay prefixes of the same synthetic displacement sequence
with lengths **36, 20, 11, 36** on 5CNA and **12, 8, 5, 12** on
8GLV chain QN. Each session therefore processes 103 or 37 updates.
The last call repeats the first with a trained scheduler.

Values are median **ms per session** summed over the calls. Parentheses
include opening the session, computing the seed and closing. Each
column takes its own median. The last two columns count calls using
both resources and total frames on CPU under the adaptive policy
across all four rotations. A CPU worker builds a complete independent
mesh. A GPU-only call still has a host thread for CUDA.

| Input | CPU4 | GPU | Fixed | Adaptive | Both | CPU frames |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | 839.3 (882.9) | 265.6 (298.9) | 453.1 (486.0) | 263.2 (296.7) | 9/16 | 32 |
| 5CNA weighted | 810.3 (847.6) | 261.5 (294.7) | 450.8 (482.9) | 260.2 (295.5) | 7/16 | 23 |
| 8GLV QN ordinary | 1748.6 (1925.3) | 530.0 (601.3) | 732.6 (802.3) | 574.8 (645.2) | 4/16 | 12 |
| 8GLV QN weighted | 1823.4 (2019.1) | 518.3 (588.0) | 834.0 (903.3) | 544.7 (612.9) | 4/16 | 12 |

On 5CNA the adaptive medians are within 1% of GPU-only service.
On QN every adaptive session used both resources on the first call
and only the GPU on all three subsequent calls. The initial CPU
sample costs time even though the three CPU meshes contribute to
the result. With fixed weights on QN the median service cost fell
from 834.0 to 544.7 ms compared with a fixed split. GPU-only service
took 518.3 ms.

## Larger chunks

A [second rotation](evidence/resident_balance_long.jsonl) starts
with the same 36 or 12 updates. The next call follows those positions
forward and back in one contiguous array of **72 or 24 frames**.
This tests a larger queue while retaining an independent reference
for every position. There are no new independent trajectories here.
The session totals below use the same units and timing boundaries.

| Input | CPU4 | GPU | Fixed | Adaptive | Both | CPU frames |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | 879.2 (926.4) | 229.5 (262.2) | 258.9 (292.1) | 244.8 (280.3) | 4/8 | 12 |
| 5CNA weighted | 908.6 (952.6) | 231.5 (265.9) | 248.5 (278.0) | 232.6 (266.2) | 5/8 | 21 |
| 8GLV QN ordinary | 1644.2 (1844.0) | 431.2 (507.9) | 465.1 (541.0) | 457.1 (532.0) | 8/8 | 24 |
| 8GLV QN weighted | 1736.6 (1925.9) | 436.8 (514.2) | 506.9 (582.8) | 471.6 (547.8) | 8/8 | 24 |

Isolating the second call gives these median times in ms. Savings
are the median of `100 × (1 − adaptive / GPU)` within each rotation.
A win counts a shorter adaptive call, including calls that assigned
everything to the GPU. The final column gives the actual number of
frames assigned to CPU workers in each adaptive call.

| Input | CPU4 | GPU | Fixed | Adaptive | Savings | Wins | CPU frames |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 5CNA ordinary | 544.3 | 148.8 | 137.5 | 162.9 | -3.4% | 0/4 | 0, 0, 0, 0 |
| 5CNA weighted | 571.3 | 147.7 | 133.5 | 153.3 | +0.1% | 2/4 | 9, 0, 0, 0 |
| 8GLV QN ordinary | 1047.4 | 252.0 | 242.4 | 232.1 | +8.2% | 4/4 | 3, 3, 3, 3 |
| 8GLV QN weighted | 1118.2 | 261.3 | 275.2 | 252.7 | +4.2% | 2/4 | 3, 3, 3, 3 |

On 5CNA the fixed split had lower medians for the large call in
both geometries. The adaptive policy chose a full CPU group once
in eight large calls. On the other seven, its first three CPU jobs
spanned 54–61 ms. Extrapolating three such rounds predicted at least
162 ms. In the fixed runs those nine CPU jobs spanned 91–118 ms.
The initial estimate includes variation between workers and across
calls. The measurements cannot isolate a startup penalty from load
or frequency changes. Lowering the threshold on these same samples
would need independent confirmation.

On QN the adaptive policy assigned three frames to CPU workers
and 21 to the GPU in every large call. The ordinary run won all
four pairs and the weighted run won two. The fixed policy made
the same split in that call. The time differences between those
two columns therefore illustrate run-to-run variation. Including
the preceding 12-frame call, GPU-only service was faster in both
geometries. Measure repeated large calls on held-out trajectories
before recommending a minimum queue length.

## How a call is scheduled

- Keep one weight snapshot, one particle order and one CUDA workspace
  per session. Use the [five-block cap](chunk_results.md#scheduling-rule)
  with candidate reuse, two pinned slots and a group size of 9 on
  5CNA or 3 on QN. The fixed policy sends one group to CPU workers.
  Both policies use the same [dispatch](../benchmarks/device/hybrid.py)
  and reconstruct each frame independently.
- The adaptive policy starts on the GPU. The first call with at least
  three groups sends up to one frame per worker to the CPU. A suffix
  always contains at most one group. A call of one group or less
  stays on the GPU, so an arriving frame never waits for another.
- Estimate CPU cost as the elapsed span from the first worker start
  to the last finish divided by the number of worker rounds. The
  GPU sample covers the complete device service window. Charge a
  partial group halfway between proportional and full group cost.
  For example, with groups of nine a two-frame tail counts as 5.5
  effective frames. This is a heuristic for launch and transfer costs.
- Average each new sample with the previous estimate at equal weight.
  Skip samples with strict recovery in the GPU prefix. Failed calls
  publish no result. Use the smallest CPU suffix minimizing the
  later predicted finish, requiring over 5% savings against GPU-only
  service. After eight long GPU-only samples, probe again on the
  next eligible long call. Decisions use past calls in this session.
  Splits stay fixed within a call.
- Host threads copy positions and optional weights before detaching
  from Python. GPU work covers the prefix while the CPU handles the
  suffix. Results own their arrays and retain input order. The dispatcher
  waits for all submitted readers on error or interruption. Overlap
  is the intersection of host call intervals with device service.
  It does not identify which instructions ran simultaneously.

## Validation and resources

The [benchmark](../benchmarks/device/balance_bench.py) uses
binary64 input, mixed CUDA arithmetic and strict CPU construction.
A GPU-only trial has one admitted CPU core. Both hybrid trials allow
three CPU workers and a service thread on four physical cores. CPU4
uses four workers. The CUDA module is warm. Timed calls include
validation, Python scheduling, lazy worker startup, snapshots,
transfers, synchronization and NumPy materialization. Checks run
outside the timers between calls. A continuously fed queue could
behave differently.

The 128 sessions returned 9,216 meshes including seeds and replays.
Of 96 adaptive calls, 49 used both devices and 47 ran on GPU alone.
All timed calls require zero recovery and match [per-frame CPU and
Qhull references](chunk_results.md#correctness-and-limits), including
the previously adjudicated weighted QN frame 9. The input hashes
and Rust library digest must match before measurement. Every mesh
is checked for positive orientation, the complete multiset of cells
and the hidden IDs in its own frame. The [offline report](../benchmarks/device/balance_report.py)
replays decisions from earlier timings, checks overlap, worker bounds,
allocation sizes and ordered geometry fingerprints.

The [108 controls](evidence/resident_balance_controls.jsonl) cross
ordinary and weighted inputs, single, double and mixed precision,
one to three workers, zero to two pinned slots and candidate reuse
off or on. They include a flat seed, mutation of caller weights,
reuse of returned arrays and a short GPU-only call. Ordinary cases
also inject a duplicate on a CPU worker. In the first controlled
prefix the flat seed required recovery in every mode. In single
precision every other device frame also required strict recovery.
Double and mixed completed those other frames on the GPU. These
controls test correctness across precisions. The performance results
apply only to mixed precision.

CUDA sessions allocate 60.45 MiB on device and 23.84 MiB of pinned
host memory for 5CNA, or 101.20 and 39.76 MiB for QN. Increasing the
length of the sequence keeps those allocations fixed. Returned arrays
grow with the sequence. [Resource samples](evidence/resident_balance_resources.jsonl)
give peak process-family RSS in KiB and thread count by run including
verification. The GPU context and other allocations are outside the
session byte counts.

## Reproduction

From the repository root with NumPy, SciPy and the matching T-Rux
extension, replay the committed data without a GPU.

```bash
sha256sum --quiet -c devguide/evidence/balance.sha256
python -m benchmarks.device.balance_report
python -m pytest --receptor=llm benchmarks/device/test_{balance,hybrid,chunks}.py
```

For fresh measurements use the [build setup](whole_results.md#reproduction)
through the `common` array in a new scratch directory. Set `cna`
and `qn` as in that guide. Select one idle GPU by UUID and four
available physical cores. The recorded run used low priority and
checked device availability between processes. The raw CUDA digest
identifies this build separately from earlier studies. If the native
CPU digest differs, qualify new [input references](chunk_results.md#reproduction)
in an isolated tree first.

```bash
"${nvcc[@]}" "${common[@]}" -DTRX_PACKED_HINTS=4 -DTRX_FIXED_PEER \
    -DTRX_NEIGHBORS -DTRX_RIDGE -DTRX_WAVE=64 -DTRX_HINTS=8 \
    -DTRX_ELECT_UNTIL=4096 -DTRX_LATE_WAVE=128 -DTRX_BLOCK_MARKS \
    -DTRX_BATCH_BLOCKS=5 "$PWD/benchmarks/device/resident.cu" -o "$work/cuda/b5.so"
sha256sum "$work/import/trux/"*.so "$work/cuda/b5.so" > "$work/frozen.sha256"
run_balance() {
    sha256sum --quiet -c "$work/frozen.sha256"
    nice -n 10 taskset -c 10,11,12,13 python -m "benchmarks.device.$1" "$work/cuda" "${@:2}"
}
run_balance balance_controls > "$work/controls.jsonl"
for series in variable extended; do
    extra=()
    if [[ $series == extended ]]; then extra+=(--extended); fi
    for f in "$cna" "$qn"; do
        run_balance balance_bench "$f" "${extra[@]}"
        run_balance balance_bench "$f" "${extra[@]}" --weighted
    done > "$work/$series.jsonl"
done
```
