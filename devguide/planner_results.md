# Faster spatial planning for CUDA sessions

19 December 2026 · Ixtlilton · Xeon E5-2630 v4 · RTX 2080 Ti · CUDA 12.9

## Decision

Use the Rust planner as an optional way to reduce startup latency
in the CUDA experiment. Keep NumPy as the reference. Both returned
identical site permutations in all 200 host comparisons. Planning
was **7.37× to 7.82×** as fast on one core. The map is computed once
and reused for every frame in the session.

Across eight short-stream cases the median paired saving was
**11.36% to the first result** and **4.77% over four frames**.
Across the 16 longer cases planning time fell by a median of
**83.87%** and opening time by **24.88%**. Complete sessions improved
in 12 cases, with a median saving of **1.00%** and a range of
**−3.20% to +6.09%**. Each case receives equal weight. These results
support a faster opening path. They provide little evidence of a
change in sustained throughput.

## Why the map stays the same

The [private Rust planner](../benchmarks/device/planner.rs) computes
the same order as the [NumPy implementation](../benchmarks/device/scatter.py).
Both validate the seed in its original precision. The four seed IDs stay
in place. The planner scans the remaining coordinates for per-axis bounds
and uses a common scale for the 10-bit Morton keys. The scale is computed
in double and converted to the input type before multiplication. This
matters for single precision near bin edges. Only the scheduling keys
are quantized.

A 1024-entry table interleaves the coordinate bits. The planner counts
all three digits while generating the keys. Three stable 10-bit radix
passes preserve input order for equal keys. The middle pass uses the
output buffer. The original scan computed one bit reversal per padded rank and used
the XOR from the [original experiment](scatter_results.md). The grouped
scan described below produces the same insertion order.
The 40,000-site limit bounds every uint16 index and bucket end.
Four and five sites require no sort.

For N sites the Rust scratch vectors hold 6 × (N − 4) bytes for
keys and IDs when N exceeds five. The histograms take 6144 bytes.
The returned array uses 2 × N bytes. This excludes NumPy validation,
allocator overhead and stack temporaries. Both planners use the
same device map and the same pinned and device allocations. The
private library loads once before the trials. There is no added
dependency on the public CPU import path.

## Host planning

The [host comparison](evidence/resident_planner_host.jsonl) checks
both orders element by element on each of the 100 reference frames
at both float32 and float64 input precision. Each frame is treated
as a potential seed. Calls alternate which planner runs first on
a single CPU core. The timer includes validation, constructing the
ordered uint16 array and the native call boundary. Comparing the
orders and hashing them happens afterwards.

All times are medians in milliseconds. Savings use the median of
paired percentage reductions. Parentheses count faster pairs.
Speed is the median of paired time ratios. In all tables, the two
time columns can have different median pairs from the savings column.

| Input | Bits | Frames | NumPy | Rust | Saving | Speed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | 32 | 37 | 2.02 | 0.26 | +87.11% (37/37) | 7.76× |
| 5CNA weighted | 64 | 37 | 2.03 | 0.27 | +86.75% (37/37) | 7.55× |
| 5CNA ordinary | 32 | 37 | 2.15 | 0.28 | +87.21% (37/37) | 7.82× |
| 5CNA ordinary | 64 | 37 | 2.32 | 0.30 | +87.00% (37/37) | 7.69× |
| 8GLV QN weighted | 32 | 13 | 11.79 | 1.55 | +86.59% (13/13) | 7.45× |
| 8GLV QN weighted | 64 | 13 | 11.56 | 1.58 | +86.44% (13/13) | 7.37× |
| 8GLV QN ordinary | 32 | 13 | 11.92 | 1.67 | +86.59% (13/13) | 7.46× |
| 8GLV QN ordinary | 64 | 13 | 11.96 | 1.58 | +86.72% (13/13) | 7.53× |

## Short live streams

The [live measurements](evidence/resident_planner_live.jsonl)
use the same Round kernel with the same map, candidate reuse and
two pinned buffers. One CPU core serves the GPU. Each session starts
from a ready array, builds a map, opens, constructs the seed, refills
the same array three times and closes. First result includes planning,
opening and returning owned arrays for the seed. Four paired trials
alternate the order. Twelve warmup calls precede each case. CUDA
context initialization, library loading and post-run verification
are outside the timers.

| Input | Precision | First NumPy | First Rust | Saving | Session NumPy | Session Rust | Saving |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | mixed | 23.78 | 21.85 | +8.55% (4/4) | 47.18 | 45.42 | +4.19% (4/4) |
| 5CNA weighted | double | 23.55 | 22.13 | +6.18% (4/4) | 47.51 | 46.31 | +3.34% (4/4) |
| 5CNA ordinary | mixed | 22.15 | 21.27 | +3.37% (3/4) | 41.59 | 41.07 | +0.83% (2/4) |
| 5CNA ordinary | double | 24.01 | 23.39 | +3.66% (4/4) | 47.91 | 47.28 | +0.90% (4/4) |
| 8GLV QN weighted | mixed | 55.57 | 49.01 | +14.17% (3/4) | 123.34 | 118.03 | +5.35% (4/4) |
| 8GLV QN weighted | double | 61.35 | 52.55 | +14.63% (4/4) | 139.47 | 130.83 | +6.45% (4/4) |
| 8GLV QN ordinary | mixed | 56.58 | 46.45 | +17.38% (4/4) | 116.69 | 107.14 | +8.12% (4/4) |
| 8GLV QN ordinary | double | 58.98 | 49.98 | +15.09% (4/4) | 127.64 | 117.83 | +7.04% (4/4) |

## Interleaved calls and chunks

The [main comparison](evidence/resident_planner.jsonl) follows the
[combined protocol](scatter_results.md#interleaved-calls-and-chunks).
Both variants use the same batch library, assignments and seed.
GPU uses one service core. Hybrid reserves three additional workers.
The four configurations rotate through each position. Double runs
reverse each rotation. The last column counts pairs with equal sampled
starting SM frequency. Uncontrolled clocks and host load can affect
individual sessions.

| Input | Precision | Route | Plan NumPy | Plan Rust | Saving | Session NumPy | Session Rust | Saving | Clocks |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | mixed | GPU | 2.15 | 0.33 | +83.78% (4/4) | 200.57 | 196.11 | +2.76% (3/4) | 3/4 |
| 5CNA weighted | mixed | Hybrid | 3.92 | 0.40 | +89.23% (4/4) | 206.37 | 191.55 | +6.09% (4/4) | 4/4 |
| 8GLV QN weighted | mixed | GPU | 16.50 | 1.99 | +83.96% (4/4) | 603.90 | 599.76 | +0.80% (2/4) | 3/4 |
| 8GLV QN weighted | mixed | Hybrid | 21.54 | 1.73 | +92.27% (4/4) | 589.66 | 552.23 | +5.82% (4/4) | 4/4 |
| 5CNA weighted | double | GPU | 2.67 | 0.35 | +88.12% (4/4) | 308.61 | 306.85 | +0.66% (2/4) | 4/4 |
| 5CNA weighted | double | Hybrid | 2.26 | 0.37 | +83.38% (4/4) | 296.48 | 293.20 | +0.98% (3/4) | 3/4 |
| 8GLV QN weighted | double | GPU | 10.07 | 3.35 | +71.72% (4/4) | 761.99 | 780.10 | -1.82% (0/4) | 4/4 |
| 8GLV QN weighted | double | Hybrid | 23.11 | 3.78 | +84.08% (4/4) | 717.36 | 725.27 | -2.25% (1/4) | 3/4 |
| 5CNA ordinary | mixed | GPU | 2.22 | 0.42 | +79.48% (4/4) | 203.51 | 201.64 | +1.01% (2/4) | 3/4 |
| 5CNA ordinary | mixed | Hybrid | 2.35 | 0.39 | +87.30% (4/4) | 198.34 | 194.39 | +3.17% (3/4) | 4/4 |
| 8GLV QN ordinary | mixed | GPU | 14.99 | 2.69 | +81.34% (4/4) | 595.87 | 609.79 | -1.98% (1/4) | 3/4 |
| 8GLV QN ordinary | mixed | Hybrid | 19.57 | 3.52 | +82.17% (4/4) | 581.51 | 561.72 | +2.64% (3/4) | 4/4 |
| 5CNA ordinary | double | GPU | 3.88 | 0.52 | +84.52% (4/4) | 310.52 | 308.22 | +0.53% (2/4) | 4/4 |
| 5CNA ordinary | double | Hybrid | 2.25 | 0.43 | +80.87% (4/4) | 299.14 | 292.09 | +1.43% (4/4) | 3/4 |
| 8GLV QN ordinary | double | GPU | 18.07 | 2.64 | +85.40% (4/4) | 782.02 | 761.92 | +2.47% (3/4) | 4/4 |
| 8GLV QN ordinary | double | Hybrid | 16.59 | 3.63 | +83.07% (4/4) | 718.52 | 722.61 | -3.20% (1/4) | 3/4 |

### Opposite order on weighted QN

We repeated this case after both route medians slowed in double
precision. These [additional trials](evidence/resident_planner_confirm.jsonl)
use the opposite order and are excluded from the main summary.

| Input | Precision | Route | Plan NumPy | Plan Rust | Saving | Session NumPy | Session Rust | Saving | Clocks |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8GLV QN weighted | double | GPU | 15.84 | 2.79 | +80.81% (4/4) | 769.90 | 773.12 | +0.62% (2/4) | 3/4 |
| 8GLV QN weighted | double | Hybrid | 21.07 | 2.77 | +85.83% (4/4) | 736.91 | 708.76 | +3.82% (3/4) | 4/4 |

The paired planning time improved in all trials in both orders.
The session savings changed sign in the second pass. In the main
comparison, service time after the seed varied between a 5.22%
increase and a 4.00% decrease across the 16 cases. The planner
is no longer running at that point. The same map and kernel are
in use and the data do not establish a cause for the variation.

## Verification and scope

- [Eight-site controls](evidence/resident_planner_tiny.jsonl)
  exercise the device in single, double and mixed modes. Larger
  [controls](evidence/resident_planner_controls.jsonl) check cached
  weights, hidden sites, duplicates, exact ties, failed rows, transfer
  slots and recovery. The single-precision 4097-site inputs required
  CPU recovery. Only mixed and double are timed on CUDA.
- Every measured mesh is checked after close against the existing
  [CPU and Qhull references](evidence/resident_chunk_inputs.jsonl),
  including orientation, original indices, frame order and hidden
  sites. These inputs use synthetic motion and fixed weights.
  The [tests](../benchmarks/device/test_planner.py) also compare Rust
  with NumPy around powers of two, on equal keys, near quantization
  boundaries, at the validated exponent limits and on invalid buffers.
- The [resource records](evidence/resident_planner_resources.jsonl)
  cover the builds and measurements. The 144 combined sessions
  returned 11,760 frame results including seeds and the confirmation.
  The 64 short sessions returned 256. The maximum sampled process
  tree used under 758 MiB of RSS. Host-only checks on a separate
  core overlapped some sessions. All GPU timings used a single
  device with no clock lock. The two controls use identical builds
  of the collector, CPU extension and CUDA library within each study.

## Grouped rank traversal

21 December 2026 · Ixtlilton

The low three counter bits set the high three bits of the output rank.
A group of eight counters shares the reversed low-rank suffix and the
rotation. The planner computes both once per group, then visits the same
eight ranks in the original order and discards padding. Schedules below
eight padded ranks use the small direct scan. The Morton keys, stable
radix sort and allocation sizes are the same.

The [host measurements](evidence/planner_group_order.json) compare the
grouped traversal with the planner in `83ab2d24f6f2c5e3ba347b5b525761e442fe573f`.
Both matched the independent NumPy permutation on all 332 frame and
precision combinations. The inputs include all 100 saved dimer frames,
51 rhodopsin frames, ties and synthetic sizes from 4 to 40,000. Nine
timed pairs alternate call order on one core with preallocated output.
The times below include the native call and its Python FFI dispatch.
They measure seed planning at session startup.

| Seed | Sites | Precision | Original µs | Grouped µs | Time saved | Faster pairs |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Dimer | 5639 | f32 | 148.00 | 125.73 | 15.1% | 9/9 |
| Dimer | 5639 | f64 | 145.37 | 124.12 | 14.6% | 9/9 |
| Rhodopsin | 2720 | f32 | 73.92 | 63.36 | 14.3% | 9/9 |
| Rhodopsin | 2720 | f64 | 68.83 | 59.41 | 13.7% | 9/9 |
| Random | 40000 | f32 | 1374.68 | 1222.17 | 11.1% | 9/9 |
| Random | 40000 | f64 | 1343.71 | 1162.10 | 13.5% | 9/9 |

The other timed synthetic seeds showed improvements of 6.5% to 15.6%.
A four-pass 8-bit radix design helped at 40,000 sites and had mixed
results on the shorter inputs. Keep three 10-bit passes and use grouped
traversal. The eight existing planner checks passed against the new
source. An OpenCASTp receiver bound to the grouped library also passed
its physical GPU and hybrid double and mixed session checks.

To repeat the host panel, prepare the dimer and rhodopsin inputs with
OpenCASTp's trajectory pilot. Set `work` to that task-owned directory.
Compile both sources with the same toolchain and run on an available
core.

```bash
git show 83ab2d24f6f2c5e3ba347b5b525761e442fe573f:benchmarks/device/planner.rs > "$work/old_planner.rs"
rustc --edition 2024 -D warnings -C opt-level=3 --crate-name planner \
    --crate-type=cdylib "$work/old_planner.rs" -o "$work/planner-control.so"
rustc --edition 2024 -D warnings -C opt-level=3 --crate-name planner \
    --crate-type=cdylib benchmarks/device/planner.rs -o "$work/planner-grouped.so"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 9 python -m benchmarks.device.planner_order_bench \
    "$work/planner-control.so" "$work/planner-grouped.so" "$work/dimer.npz" "$work/rhodopsin.npz"
```

## Reproduction

Use [this manifest](evidence/planner.sha256) with the original planner
revision above for the December 19 measurements.
The preceding `scatter.sha256` belongs to `bca7b69`. Replay uses
the CPU extension, NumPy and SciPy. Testing the private Rust library
also requires rustc.

```bash
sha256sum --quiet -c devguide/evidence/planner.sha256
python -m benchmarks.device.planner_report
python -m pytest --receptor=llm tests benchmarks
```

For fresh timings, follow the [isolated build](whole_results.md#reproduction)
through the definition of `common`. Select an idle GPU by UUID and
replace cores 3 and 10–13 as needed. Set `cna` and `qn` to the full
paths to `5cna-input.npz` and `8glv-QN-input.npz`. Check machine
load, jobs and reservations before each process.

```bash
base=(-DTRX_PACKED_HINTS=4 -DTRX_FIXED_PEER -DTRX_NEIGHBORS
      -DTRX_RIDGE -DTRX_WAVE=64 -DTRX_HINTS=8 -DTRX_PACK_ONE)
build_completion() {
    local dir=$1 name=$2 start=$3 cut=$4
    shift 4
    "${nvcc[@]}" "${common[@]}" "${base[@]}" -DTRX_ELECT_UNTIL="$start" \
        -DTRX_LATE_WAVE=256 -DTRX_BLOCK_MARKS -DTRX_BATCH_BLOCKS=5 \
        -DTRX_WIDEN_AFTER="$cut" -DTRX_STAR_SHELL -DTRX_EARLY_READ \
        -DTRX_ROUND_VOTE "$@" -Xptxas=-v \
        "$dir/benchmarks/device/resident.cu" -o "$work/cuda/$name.so"
}
build_completion "$PWD" rotate 4096 8192
build_completion "$PWD" batch 4096 8192 -DTRX_DEFER_FINISH
rustc --edition 2024 -D warnings -C opt-level=3 --crate-type=cdylib \
    benchmarks/device/planner.rs -o "$work/cuda/planner.so"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -shared -fPIC \
    benchmarks/device/collect.cpp -o "$work/cuda/collect.so"
sha256sum "$work/import/trux/"*.so "$work/cuda/"*.so > "$work/frozen.sha256"
live_run() {
    local name=$1
    shift
    sha256sum --quiet -c "$work/frozen.sha256"
    nice -n 10 taskset -c 10-13 python "$@" > "$work/$name.jsonl"
}
for name in cna qn; do
    taskset -c 3 python -m benchmarks.device.planner_bench "$work/cuda" "${!name}" \
        > "$work/host-$name.jsonl"
done
cat "$work"/host-{cna,qn}.jsonl > "$work/host.jsonl"
live_run tiny -m benchmarks.device.scatter_controls "$work/cuda" --native-plan --tiny
sleep 2
live_run controls -m benchmarks.device.scatter_controls "$work/cuda" --native-plan
for kind in weighted ordinary; do
  weights=()
  if [[ $kind == weighted ]]; then weights=(--weighted); fi
  for mode in mixed double; do
    flags=()
    if [[ $mode == double ]]; then flags=(--reverse); fi
    for name in cna qn; do
      live_run "timed-$kind-$mode-$name" -m benchmarks.device.finish_bench "$work/cuda" --planner "${!name}" "${weights[@]}" --mode "$mode" "${flags[@]}"
      sleep 2
    done
  done
done
cat "$work"/timed-{weighted,ordinary}-{mixed,double}-{cna,qn}.jsonl > "$work"/timed.jsonl
for name in cna qn; do
  live_run "live-$name" -m benchmarks.device.planner_bench "$work/cuda" "${!name}" --live
  sleep 3
done
cat "$work"/live-{cna,qn}.jsonl >"$work"/live.jsonl
live_run confirm -m benchmarks.device.finish_bench "$work/cuda" --planner "$qn" --weighted --mode double
python -m benchmarks.device.planner_report --directory "$work"
```
