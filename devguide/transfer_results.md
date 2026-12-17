# Compact GPU transfers for large chunks

17 December 2026 · Ixtlilton · Xeon E5-2630 v4 · RTX 2080 Ti · CUDA 12.9

On weighted 8GLV QN, transferring 16-bit cell indices and processing
four frames at once saved **4.97% per frame** on one GPU and **2.59%**
on the GPU with three CPU workers in mixed arithmetic. Both won seven
of eight paired comparisons. Keeping groups of three and changing
only the transfer format saved **0.67%** and **0.85%** respectively.
The clearest benefit at fixed group size is lower memory use and faster
opening. Keep the new format optional and choose group size separately.

## GPU and hybrid results

The [runner](../benchmarks/device/group_bench.py) uses the same CUDA
binary, [cooperative votes](round_results.md) and host collector in both
arms. A session opens, processes one seed, accepts two successive
chunks and closes. Each trajectory walks forward and backward over
the same [reference frames](evidence/resident_chunk_inputs.jsonl).
QN has 36,193 sites and chunks of 25 and 23 frames. 5CNA has 7,232
sites and chunks of 73 and 71. Input coordinates are binary64. Weights
are fixed at open or absent. The study uses synthetic motion.

The GPU run uses one host service core. The hybrid run uses the same
service path plus three CPU workers. They build the last three frames
of **each** chunk in strict arithmetic. Holding this assignment fixed
prevents a faster run from changing the next CPU sample. The
[adaptive policy](sustain_results.md) is unchanged. Both routes use
two pinned slots and reuse the seed's candidate IDs. All geometry
is rebuilt at every frame.

Each of the four configurations occupies every position in one
rotation. Reversing each order gives eight matched comparisons per
row. The [measurements](evidence/resident_transfer.jsonl) include
owned cells and hidden IDs. Chunk time covers validation, copies,
construction, synchronization, recovery if needed and materialization,
divided by the total number of frames in both chunks. Session time
also includes opening, the seed and closing. Verification happens after
close. Times are medians in milliseconds. Savings are medians of
`100 × (1 − candidate / control)` over matched pairs. The wins in
parentheses count the faster pairs. Separately pooled medians may
differ in direction from the paired result.

| Input | Arithmetic | Route | Group | 32-bit ms/frame | 16-bit ms/frame | Chunk saving | 32-bit session | 16-bit session | Session saving |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8GLV QN weighted | mixed | GPU | 3 → 3 | 9.24 | 9.19 | +0.67% (5/8) | 500.23 | 484.12 | +2.85% (8/8) |
| 8GLV QN weighted | mixed | Hybrid | 3 → 3 | 8.70 | 8.32 | +0.85% (5/8) | 478.02 | 444.16 | +5.44% (6/8) |
| 8GLV QN weighted | mixed | GPU | 3 → 4 | 9.22 | 8.76 | +4.97% (7/8) | 502.46 | 464.79 | +6.45% (7/8) |
| 8GLV QN weighted | mixed | Hybrid | 3 → 4 | 8.32 | 8.17 | +2.59% (7/8) | 460.49 | 442.76 | +4.27% (7/8) |
| 8GLV QN ordinary | mixed | GPU | 3 → 4 | 9.24 | 8.91 | +4.25% (6/8) | 507.45 | 476.28 | +5.79% (6/8) |
| 8GLV QN ordinary | mixed | Hybrid | 3 → 4 | 8.70 | 8.03 | +4.22% (7/8) | 475.71 | 434.67 | +7.17% (8/8) |
| 8GLV QN weighted | double | GPU | 3 → 4 | 12.48 | 12.04 | +3.86% (8/8) | 663.16 | 627.19 | +5.43% (8/8) |
| 8GLV QN weighted | double | Hybrid | 3 → 4 | 11.12 | 10.78 | +3.14% (6/8) | 591.59 | 577.05 | +3.41% (7/8) |
| 5CNA weighted | mixed | GPU | 9 → 9 | 1.53 | 1.53 | +0.30% (6/8) | 249.67 | 238.54 | +4.27% (8/8) |
| 5CNA weighted | mixed | Hybrid | 9 → 9 | 1.48 | 1.47 | +0.76% (7/8) | 241.13 | 230.10 | +4.43% (8/8) |

On QN the four-frame configuration improved per-frame cost in 41 of
48 comparisons across the three measured workloads and both routes.
On 5CNA at nine frames, the difference in chunk cost was below 1%
on both routes. Opening and closing still matter for short sessions.

The clock samples bracket each session and cannot account for changes
inside it. The GPU reported 1,905–1,965 MHz for 315 of 320 readings
and 1,350 MHz for five. Keeping all runs gives the table above.
As a sensitivity check, excluding pairs with any reading below
1,900 MHz left the weighted QN four-frame results unchanged. Ordinary
QN on GPU then saved 3.69% over seven pairs. These results apply to
this card and the fixed split. Measure real trajectories and variable
host assignments before selecting a default.

## Memory and opening time

The [session](../benchmarks/device/stream.py) takes `compact=True`
when one or two transfer slots are enabled. The slot holds the
incoming coordinates until construction and then the finite cells
for return. At most 12 cells per site require 192 bytes for 32-bit
IDs or 96 bytes for 16-bit IDs. Both sizes fit the largest input of
24 bytes per site. Each slot retains its original 20-byte header per
frame and four bytes for the total. The device keeps one shared
construction workspace in addition to these slots.

The [packer](../benchmarks/device/resident.cu) writes four unsigned
16-bit IDs directly into a transfer slot. T-Rux supports at most
40,000 sites. Saturation maps an oversized ID to 65,535 so that
the receiver can detect it. The [slot receiver](../benchmarks/device/stream.cuh)
checks the requested format before consuming data. The [fused host
copy](../benchmarks/device/collect.cpp) validates and widens each
index while marking visible sites. The NumPy fallback also returns
owned `int32` arrays. This change leaves synchronous updates, weights,
predicates, output precision and the public CPU API unchanged.

At three frames per group QN's pinned reservation falls from 39.76
to 19.88 MiB. At four it is 26.51 MiB and the larger workspace raises
device memory from 101.21 to 108.25 MiB relative to the original
three-frame groups. Device figures
exclude the CUDA context. Opening times are in milliseconds.

| Input | Arithmetic | Route | Group | 32-bit open | 16-bit open | Opening saving | Device MiB | Pinned MiB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8GLV QN weighted | mixed | GPU | 3 → 3 | 28.57 | 15.09 | +43.35% (8/8) | 101.21 → 81.32 | 39.76 → 19.88 |
| 8GLV QN weighted | mixed | Hybrid | 3 → 3 | 30.73 | 18.53 | +37.50% (8/8) | 101.21 → 81.32 | 39.76 → 19.88 |
| 8GLV QN weighted | mixed | GPU | 3 → 4 | 32.10 | 18.16 | +28.39% (7/8) | 101.21 → 108.25 | 39.76 → 26.51 |
| 8GLV QN weighted | mixed | Hybrid | 3 → 4 | 25.13 | 25.68 | +20.52% (5/8) | 101.21 → 108.25 | 39.76 → 26.51 |
| 8GLV QN ordinary | mixed | GPU | 3 → 4 | 30.79 | 21.63 | +30.11% (6/8) | 101.21 → 108.25 | 39.76 → 26.51 |
| 8GLV QN ordinary | mixed | Hybrid | 3 → 4 | 34.26 | 17.73 | +33.70% (8/8) | 101.21 → 108.25 | 39.76 → 26.51 |
| 8GLV QN weighted | double | GPU | 3 → 4 | 33.86 | 17.73 | +37.76% (7/8) | 101.21 → 108.25 | 39.76 → 26.51 |
| 8GLV QN weighted | double | Hybrid | 3 → 4 | 25.52 | 22.42 | +30.44% (6/8) | 101.21 → 108.25 | 39.76 → 26.51 |
| 5CNA weighted | mixed | GPU | 9 → 9 | 17.16 | 9.11 | +44.12% (8/8) | 60.45 → 48.54 | 23.84 → 11.92 |
| 5CNA weighted | mixed | Hybrid | 9 → 9 | 16.20 | 9.03 | +43.71% (8/8) | 60.45 → 48.54 | 23.84 → 11.92 |

## Choosing the group size

This [short screen](evidence/resident_transfer_screen.jsonl) processes
24 weighted QN frames in mixed arithmetic with 32-bit transfers. Each
size gets one session in ascending order and one in descending order.
The columns report milliseconds per updated frame. Four was the
smallest group near the faster end of the screen. Wider groups also
reserve memory for more simultaneous meshes, even if the final group
is short. The subsequent paired comparisons use fresh processes.

| Frames | Ascending | Descending | Device MiB | Pinned MiB |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 9.25 | 9.22 | 101.21 | 39.76 |
| 4 | 8.79 | 8.79 | 134.76 | 53.02 |
| 5 | 8.85 | 8.77 | 168.31 | 66.27 |
| 6 | 8.85 | 8.96 | 201.86 | 79.53 |
| 7 | 8.70 | 8.61 | 235.41 | 92.78 |

## Verification and limits

- The 160 comparison sessions cover 10,912 meshes including seeds.
  The size screen adds 250. These are repeated visits to synthetic
  frames. Every retained mesh is checked after close against the
  reference digest, including orientation, hidden IDs and order.
  The [offline verifier](../benchmarks/device/transfer_report.py)
  also checks memory, transfer configuration, time accounting,
  worker overlap and program identities.
- The [120 controls](evidence/resident_transfer_controls.jsonl)
  combine ordinary and weighted inputs, single, mixed and double
  arithmetic, one and two pinned slots, candidate reuse on and off,
  GPU with either host decoder and hybrid with one to three workers.
  The test forces a flat seed, uses the slots again and verifies
  owned arrays after close against independent CPU and Qhull checks.
  A mismatched 32-bit receiver must reject an outstanding 16-bit slot
  without consuming it. Single-precision recovery is checked separately
  from the binary64 performance comparisons.
- [Compute Sanitizer](evidence/transfer_sanitizer.txt) replays a
  [weighted mixed case](evidence/resident_transfer_smoke.jsonl) with
  131 sites per frame, two slots, a four-frame group, a singleton
  and recovery. Memcheck and Synccheck reported zero errors. A full
  Racecheck run hit the 155-second process limit. Racecheck reported
  zero errors and warnings on the packing kernels of that case and
  on all kernels of a [smaller sequence](../benchmarks/device/transfer_smoke.py)
  with 45 sites per frame. Those checks cover shared-memory races.
  The host tests cover 32,768 and 40,000 sites, invalid IDs and storage
  overwritten after decoding.
- [Process records](evidence/resident_transfer_resources.jsonl)
  include build and run time, peak sampled RSS, thread counts and
  host pressure. Peak sampled process-tree RSS for the paired timings
  was 724.5 MiB including retained NumPy results. Timing excludes
  reference comparisons. Other processes were active on the host.

## Reproduction

For this revision use the [transfer manifest](evidence/transfer.sha256).
The previous [round study](round_results.md) belongs to `a55e1dd`.
Replay needs NumPy, SciPy and the matching CPU extension. GPU access
is unnecessary for replay. A C++17 compiler enables the host copy tests.

```bash
sha256sum --quiet -c devguide/evidence/transfer.sha256
python -m benchmarks.device.transfer_report
python -m pytest --receptor=llm benchmarks/device
```

To measure again, start in the repository root and follow the
[isolated build instructions](whole_results.md#reproduction) through
the definition of `common`. Set `qn` and `cna` to the full paths of
`8glv-QN-input.npz` and `5cna-input.npz` respectively. Select one
idle card by its full UUID in `CUDA_VISIBLE_DEVICES`. The timing
runner reads SM clocks from `libnvidia-ml.so.1`. Check jobs and
reservations before each run on a shared host. Adjust cores 10–13
for the four available physical cores and keep new records in scratch.

```bash
"${nvcc[@]}" "${common[@]}" -DTRX_PACKED_HINTS=4 -DTRX_FIXED_PEER \
    -DTRX_NEIGHBORS -DTRX_RIDGE -DTRX_WAVE=64 -DTRX_HINTS=8 -DTRX_PACK_ONE \
    -DTRX_ELECT_UNTIL=4096 -DTRX_LATE_WAVE=256 -DTRX_BLOCK_MARKS \
    -DTRX_BATCH_BLOCKS=5 -DTRX_WIDEN_AFTER=8192 -DTRX_STAR_SHELL \
    -DTRX_EARLY_READ -DTRX_ROUND_VOTE -Xptxas=-v \
    "$PWD/benchmarks/device/resident.cu" -o "$work/cuda/round.so"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -shared -fPIC \
    benchmarks/device/collect.cpp -o "$work/cuda/collect.so"
sha256sum "$work/import/trux/"*.so "$work/cuda/"*.so > "$work/frozen.sha256"
live_run() {
    local name=$1
    shift
    sha256sum --quiet -c "$work/frozen.sha256"
    nice -n 10 taskset -c 10-13 python "$@" > "$work/$name.jsonl"
}
live_run screen -m benchmarks.device.group_bench "$work/cuda" "$qn" --weighted --screen --widths 3 4 5 6 7
sleep 4
live_run fixed -m benchmarks.device.group_bench "$work/cuda" "$qn" --weighted --widths 3 3
sleep 4
live_run main -m benchmarks.device.group_bench "$work/cuda" "$qn" --weighted --widths 3 4
live_run main-r -m benchmarks.device.group_bench "$work/cuda" "$qn" --weighted --widths 3 4 --reverse
sleep 6
live_run fixed-r -m benchmarks.device.group_bench "$work/cuda" "$qn" --weighted --widths 3 3 --reverse
sleep 6
live_run cna -m benchmarks.device.group_bench "$work/cuda" "$cna" --weighted --widths 9 9
sleep 6
live_run ordinary -m benchmarks.device.group_bench "$work/cuda" "$qn" --widths 3 4
sleep 6
live_run double -m benchmarks.device.group_bench "$work/cuda" "$qn" --weighted --widths 3 4 --mode double
sleep 6
live_run cna-r -m benchmarks.device.group_bench "$work/cuda" "$cna" --weighted --widths 9 9 --reverse
live_run double-r -m benchmarks.device.group_bench "$work/cuda" "$qn" --weighted --widths 3 4 --mode double --reverse
sleep 6
live_run ordinary-r -m benchmarks.device.group_bench "$work/cuda" "$qn" --widths 3 4 --reverse
live_run controls -m benchmarks.device.transfer_controls "$work/cuda"
sleep 5
live_run smoke -m benchmarks.device.transfer_controls "$work/cuda" --smoke
for tool in memcheck synccheck racecheck; do
    sha256sum --quiet -c "$work/frozen.sha256"
    flags=()
    if [[ $tool == racecheck ]]; then flags=(--kernel-regex kns=pack); fi
    nice -n 10 taskset -c 12 /opt/apps/cuda/12.2.2/bin/compute-sanitizer \
        --tool "$tool" "${flags[@]}" --error-exitcode 1 python -m benchmarks.device.transfer_controls \
        "$work/cuda" --smoke > "$work/$tool.txt"
done
sha256sum --quiet -c "$work/frozen.sha256"
nice -n 10 taskset -c 12 /opt/apps/cuda/12.2.2/bin/compute-sanitizer \
    --tool racecheck --error-exitcode 1 python -m benchmarks.device.transfer_smoke \
    "$work/cuda" > "$work/small.txt"
```

Each timing run writes one JSON record except `controls`, which writes six.
The timing file pairs each of `fixed`, `main`, `ordinary`, `double`
and `cna` with its own `-r` record in that order. The screen, controls
and smoke files are separate.
