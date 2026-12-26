# Spatial insertion order in resident CUDA sessions

18 December 2026 · Ixtlilton · Xeon E5-2630 v4 · RTX 2080 Ti · CUDA 12.9

## Decision

Keep the spatial schedule optional for individual updates. Median paired update time fell **7.92% to 14.94%**
in all eight cases against the existing shuffled inputs. Each case
uses six pairs. Counting setup and close matters. For example, only
three of six complete sessions improved on weighted QN in mixed
precision.

Across the 16 combinations of structure, weighting, precision and
GPU or hybrid route, paired whole-session time improved in 14.
The median saving with equal weight per combination was **6.34%**.
5CNA improved in all eight cases, by **8.18%** at the median.
QN improved in six, by **1.54%** at the median across its eight cases.
Planning alone took about 20 ms on weighted QN in mixed precision.
That work can absorb the savings from the subsequent chunks.

The [file-order audit](#original-file-order) found a much larger
effect from breaking up spatially clustered runs in the input. Retain
a cheap random shuffle as a control before investing in a more
expensive policy. The numbers above already compare against inputs
that were shuffled before timing.

## What changes

The constructor speculatively inserts up to 256 points in a round.
Nearby proposals can touch the same tetrahedra or neighboring cells.
The election then defers some proposals and the constructor has to
search again. The [planner](../benchmarks/device/scatter.py) keeps
the initial four vertices in place. It computes stable Morton ranks for
the rest from the seed frame, using ten bits per axis and one scale
for all axes. Only the scheduling keys are quantized.

Within the next power of two, take rank `bit_reverse(j ^ ((j >> 8) & 7))`
at step `j`, skipping padded ranks. The high bits of the reversed rank
spread successive proposals over the sorted points. XOR changes the
order of the eight regions from block to block. It preserves the block
index and is its own inverse. This gives a permutation even for
incomplete final groups. Equal Morton keys keep their input order
before interleaving. Geometric ties still go through the strict policy.

The private [session](../benchmarks/device/stream.py) copies and
validates the permutation once. The [CUDA implementation](../benchmarks/device/stream.cuh)
stores one uint16 index per site alongside the reusable candidate
IDs. This adds 14,464 bytes for 5CNA and 72,386 for 8GLV QN, independent
of batch width. No extra pinned slots are needed. The kernel gathers
weights once and new XYZ rows on every submission. The
[output kernels](../benchmarks/device/resident.cu) translate vertex
IDs before either 16-bit or 32-bit transfer. The host derives hidden
sites from those IDs and returns owned int32 arrays. CPU recovery and
the hybrid workers receive the original positions and weights.
No call reuses tetrahedra across frames.

## Selecting a schedule

The [initial screen](evidence/resident_scatter_screen.jsonl) uses
one pass, fixed order, mixed arithmetic and weighted input. Each entry
is the median time in ms of eight updates after one seed. It excludes
gathering caller arrays and translating the results. Device clocks
were free to change. Use the paired comparisons below for performance
claims.

| Input | Input order | Reversed bits | Reversed bits with XOR | Coprime stride | Stripes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | 8.43 | 6.78 | 6.73 | 6.89 | 13.19 |
| 8GLV QN weighted | 25.27 | 16.31 | 15.52 | 20.00 | 26.00 |

## Construction work

The [audit](evidence/resident_scatter_audit.jsonl) compares the
previous constructor against the new one with the map disabled, then
compares an explicit host permutation of positions and weights against
the map enabled on the device. The two implementations must agree
within each pair on geometry, finite cell counts, predicate retries,
local searches and every wave counter. The audit covers double and
mixed precision on the first frame. The table shows mixed precision.
Deferrals count overlapping and adjacent proposals. Retries count
filtered predicates that need a second evaluation.

| Input | Old rounds | Proposals | Deferred | Retries | New rounds | Proposals | Deferred | Retries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | 170 | 12945 | 5745 | 4729 | 143 | 10882 | 3682 | 3145 |
| 5CNA ordinary | 169 | 12878 | 5678 | 4936 | 144 | 10964 | 3764 | 3360 |
| 8GLV QN weighted | 314 | 49322 | 13161 | 61660 | 277 | 43154 | 6993 | 47337 |
| 8GLV QN ordinary | 315 | 49250 | 13089 | 62397 | 277 | 43263 | 7102 | 47716 |

## Individual updates

Inputs use the [existing fixed-weight protocol](chunk_results.md)
with 7,232 or 36,193 sites. A seeded permutation of each structure
is followed by small synthetic displacements and a return to the seed.
Ordinary coordinates are in nm. Weighted coordinates are in Å with
fixed weights `(radius + 1.4)²` in Å².

The [individual runs](evidence/resident_scatter_calls.jsonl) compare
Round and the same policy with spatial ordering. One host core serves
CUDA. Each session processes the seed and 36 updates on 5CNA or
12 on QN. Both use the same input address, cached candidates and
the same reserved transfer capacity. Update timing starts with a
ready array. Session timing includes the order, opening, seed, input
refills, transfers, NumPy results and close. CUDA startup, generating
the frames and checking geometry are outside the timers.

Each timing is in ms. Update columns show the median of the six
session medians. P95 pools all updates. Savings are the median of
paired percentage reductions, followed by the number of faster pairs.
The six pairs come from three alternating repetitions of two rotations.

| Input | Precision | Update | Ordered | Saving | P95 | Ordered P95 | Session | Ordered | Saving |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | double | 7.31 | 6.33 | +13.63% (6/6) | 7.79 | 6.78 | 296.87 | 260.41 | +12.17% (6/6) |
| 5CNA ordinary | mixed | 5.84 | 4.97 | +14.94% (6/6) | 6.25 | 5.45 | 239.76 | 210.63 | +12.92% (6/6) |
| 5CNA weighted | double | 7.64 | 6.60 | +13.85% (6/6) | 7.86 | 6.81 | 304.34 | 267.46 | +12.21% (6/6) |
| 5CNA weighted | mixed | 5.91 | 5.06 | +14.71% (6/6) | 6.35 | 5.40 | 244.45 | 214.16 | +12.23% (6/6) |
| 8GLV QN ordinary | double | 22.28 | 20.18 | +10.25% (5/6) | 23.34 | 21.16 | 322.74 | 311.42 | +4.96% (5/6) |
| 8GLV QN ordinary | mixed | 19.50 | 17.75 | +9.15% (4/6) | 20.20 | 18.50 | 283.66 | 271.99 | +5.29% (4/6) |
| 8GLV QN weighted | double | 22.45 | 20.48 | +9.02% (5/6) | 22.99 | 21.37 | 338.32 | 311.86 | +10.89% (5/6) |
| 8GLV QN weighted | mixed | 19.05 | 17.68 | +7.92% (4/6) | 20.51 | 18.47 | 281.08 | 282.10 | +2.47% (3/6) |

## Interleaved calls and chunks

The [combined trials](evidence/resident_scatter.jsonl) use Defer for
both variants. GPU uses one service core. Hybrid reserves three
additional CPU workers and keeps the CPU assignment fixed. Each
session opens two pinned slots with compact transfer, builds one
seed, processes three live calls, two chunks and three more live
calls, then closes. The chunks contain 55 and 53 frames on 5CNA
and 25 and 23 on QN, with device widths of 9 and 4 respectively.
The sequence revisits the same reference frames. All returned arrays
are checked after close.

The four route and build combinations rotate through each position.
Weighted mixed runs also repeat the rotations in reverse. The plan
column measures the host ordering step included in opening. Chunk
time divides the sum of both chunk times by the number of frames
in the two chunks. The last column counts pairs starting at the same sampled
SM frequency. Changes in clocks and host load can affect comparisons.

| Input | Precision | Route | Plan ms | Session ms | Ordered | Saving | Chunk ms/frame | Ordered | Saving | Clocks |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | mixed | GPU | 2.32 | 221.85 | 206.18 | +7.95% (8/8) | 1.54 | 1.41 | +8.48% (8/8) | 7/8 |
| 5CNA weighted | mixed | Hybrid | 2.32 | 216.79 | 195.47 | +8.54% (8/8) | 1.46 | 1.33 | +8.95% (8/8) | 7/8 |
| 8GLV QN weighted | mixed | GPU | 20.22 | 622.17 | 620.99 | +0.25% (4/8) | 9.09 | 9.12 | +1.22% (5/8) | 7/8 |
| 8GLV QN weighted | mixed | Hybrid | 20.17 | 607.87 | 600.00 | -0.60% (4/8) | 8.85 | 8.46 | +2.17% (5/8) | 7/8 |
| 5CNA weighted | double | GPU | 3.21 | 334.92 | 311.29 | +6.76% (4/4) | 2.47 | 2.26 | +8.27% (4/4) | 3/4 |
| 5CNA weighted | double | Hybrid | 2.96 | 321.30 | 298.35 | +7.14% (4/4) | 2.35 | 2.16 | +7.75% (4/4) | 4/4 |
| 8GLV QN weighted | double | GPU | 19.26 | 802.06 | 782.09 | +3.53% (3/4) | 12.32 | 11.80 | +4.15% (4/4) | 3/4 |
| 8GLV QN weighted | double | Hybrid | 21.73 | 764.22 | 722.71 | +4.13% (4/4) | 11.30 | 10.61 | +5.47% (4/4) | 4/4 |
| 5CNA ordinary | mixed | GPU | 2.13 | 221.91 | 203.49 | +8.68% (4/4) | 1.54 | 1.40 | +9.42% (4/4) | 3/4 |
| 5CNA ordinary | mixed | Hybrid | 2.48 | 218.94 | 194.97 | +9.29% (4/4) | 1.46 | 1.32 | +9.47% (4/4) | 4/4 |
| 8GLV QN ordinary | mixed | GPU | 15.51 | 613.86 | 615.72 | -0.35% (2/4) | 8.96 | 9.01 | -1.01% (1/4) | 3/4 |
| 8GLV QN ordinary | mixed | Hybrid | 10.09 | 644.42 | 568.52 | +10.54% (4/4) | 9.42 | 8.15 | +12.06% (4/4) | 4/4 |
| 5CNA ordinary | double | GPU | 3.56 | 333.24 | 311.81 | +5.92% (4/4) | 2.47 | 2.27 | +7.82% (4/4) | 3/4 |
| 5CNA ordinary | double | Hybrid | 2.36 | 321.73 | 294.66 | +8.41% (4/4) | 2.36 | 2.16 | +8.69% (4/4) | 4/4 |
| 8GLV QN ordinary | double | GPU | 13.98 | 812.32 | 781.85 | +2.82% (3/4) | 12.49 | 11.88 | +4.04% (4/4) | 3/4 |
| 8GLV QN ordinary | double | Hybrid | 16.81 | 740.19 | 735.50 | +0.03% (2/4) | 11.03 | 10.98 | +0.58% (2/4) | 4/4 |

## Original file order

The [work audit](evidence/resident_scatter_raw.jsonl) holds the first
four sites fixed in file order. It compares direct insertion, a seeded
shuffle of the remaining IDs and the same spatial policy used above.
All three return the same 47,818 cells on the first weighted 5CNA
frame. A full scan visits every allocated cell slot up to the current
mesh size. Its count includes repeated attempts by losing proposals.

| Input | Schedule | Rounds | Proposals | Full scans | Slots scanned | Predicate retries |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | input | 4082 | 437602 | 169050 | 5591536844 | 1633826165 |
| 5CNA weighted | random | 167 | 12657 | 1 | 485 | 4593 |
| 5CNA weighted | rotate | 147 | 11078 | 3 | 608 | 3240 |

An initial multiframe run with direct insertion on 5CNA was stopped
after 74 seconds without a complete series. Shorter diagnostics and
the single-frame audit established that the original path can progress
very slowly. There is no timing ratio from the interrupted run.
We limited the direct audit to this one frame and used two bounded
alternatives for the repeated trials.

The [file-order check](evidence/resident_scatter_file.jsonl) reverses
the benchmark shuffle and checks the seed and fixed weights against
the NPZ file. It runs the first nine frames in mixed precision with
one slot and no pinned buffers. Both policies use the same library.
After 12 warmup calls, each variant runs twice, once in each order. Results are translated to the benchmark indices for independent
checking. The table gives the median update time after the seed,
median whole-session time and number of CPU recoveries over 18 frames.
This is a sensitivity check with a different reservation and a short run.

| Input | Random update ms | Random session ms | Recovered | Spatial update ms | Spatial session ms | Recovered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA weighted | 6.96 | 65.10 | 0 | 5.33 | 51.84 | 0 |
| 5CNA ordinary | 6.00 | 56.51 | 0 | 5.28 | 51.21 | 0 |
| 8GLV QN weighted | 17.12 | 157.49 | 0 | 15.19 | 150.21 | 0 |
| 8GLV QN ordinary | 16.44 | 154.37 | 0 | 17.15 | 167.21 | 0 |

Spatial ordering reduced the median update and session times in three
of these four short comparisons. On ordinary QN, a random shuffle was
faster on both measures. The benefit of paying for the spatial plan
depends on the input and on how long the session survives.

## Validation and limits

- All 100 [reference frames](evidence/resident_chunk_inputs.jsonl)
  were regenerated with the strict CPU implementation and SciPy/Qhull.
  Integer determinants resolve the known difference at zero-based
  frame 9 of weighted QN. Every successful output must match the
  canonical cells and hidden IDs, have positive orientation and
  appear at the correct position in the returned sequence.
- [Controls](evidence/resident_scatter_controls.jsonl) cover ordinary
  and weighted single, double and mixed requests, invalid maps, changes
  to the input map and weights after opening, hidden sites, exact ties,
  buffer depths 0–2, compact transfers, a flat seed among successful
  frames and a duplicate while another transfer is queued.
  The [eight-site case](evidence/resident_scatter_tiny.jsonl) completed
  on the GPU in all three modes with a nonidentity permutation. In
  single precision all the 4,097-site calls required strict host
  recovery. Performance tables cover double and mixed precision.
- Compute Sanitizer 12.2.2 [reported zero errors](evidence/scatter_sanitizer.txt)
  in memcheck and synccheck on the [smaller controls](evidence/resident_scatter_smoke.jsonl). The [packing control](evidence/resident_scatter_pack.jsonl)
  also exercises unmapped partial tiles and aborted frames.
- The [resource records](evidence/resident_scatter_resources.jsonl)
  cover completed measurements and builds. The 160 combined sessions
  produced 13,600 frame results. The maximum sampled process-tree
  RSS in these runs was 764 MiB rounded up. Device and pinned allocations
  are checked for each session. One core on the other socket ran CPU
  reference checks or compatibility builds during part of the timings.
- These are private construction experiments on two structures and
  one GPU. The public CPU API and consumer repositories are unchanged.
  Test long real trajectories, more input orders and a broader tie
  corpus before making the schedule a default.

## Reproduction

Use [this manifest](evidence/scatter.sha256) at this revision.
The preceding `split.sha256` belongs to `363e784`. Offline replay
uses NumPy, SciPy and the matching T-Rux CPU extension.

```bash
sha256sum --quiet -c devguide/evidence/scatter.sha256
python -m benchmarks.device.scatter_report
python -m pytest --receptor=llm tests benchmarks
```

For a new measurement follow the [isolated build](whole_results.md#reproduction)
through the definition of `common`. Use a fresh scratch directory,
choose an idle GPU by UUID and replace cores 10–13 with four available
physical cores. Set `cna` and `qn` to the paths of `5cna-input.npz`
and `8glv-QN-input.npz`. Check jobs, load and reservations before
each process. Keep the CPU extension fixed throughout.

```bash
mkdir -p "$work/base"
git archive 363e784 benchmarks/device | tar -xC "$work/base"
base=(-DTRX_PACKED_HINTS=4 -DTRX_FIXED_PEER -DTRX_NEIGHBORS
      -DTRX_RIDGE -DTRX_WAVE=64 -DTRX_HINTS=8 -DTRX_PACK_ONE)
build_completion() {
    local dir=$1 name=$2 start=$3 cut=$4
    shift 4
    "${nvcc[@]}" "${common[@]}" "${base[@]}" -DTRX_ELECT_UNTIL="$start" \
        -DTRX_LATE_WAVE=256 -DTRX_BLOCK_MARKS -DTRX_BATCH_BLOCKS=5 \
        -DTRX_WIDEN_AFTER="$cut" -DTRX_STAR_SHELL -DTRX_EARLY_READ \
        -DTRX_ROUND_VOTE "$@" -Xptxas=-v \
        "$dir/benchmarks/device/${probe:-resident}.cu" -o "$work/cuda/$name.so"
}
build_completion "$work/base" round 4096 8192
build_completion "$work/base" defer 4096 8192 -DTRX_DEFER_FINISH
build_completion "$work/base" audit_round 4096 8192 -DTRX_AUDIT
build_completion "$PWD" rotate 4096 8192
build_completion "$PWD" batch 4096 8192 -DTRX_DEFER_FINISH
build_completion "$PWD" audit_rotate 4096 8192 -DTRX_AUDIT
probe=live_pack build_completion "$PWD" check_pack 4096 8192
g++ -std=c++17 -O3 -Wall -Wextra -Werror -shared -fPIC \
    benchmarks/device/collect.cpp -o "$work/cuda/collect.so"
sha256sum "$work/import/trux/"*.so "$work/cuda/"*.so > "$work/frozen.sha256"
live_run() {
    local name=$1
    shift
    sha256sum --quiet -c "$work/frozen.sha256"
    nice -n 10 taskset -c 10-13 python "$@" > "$work/$name.jsonl"
}
for name in qn cna; do
    python -m benchmarks.device.chunk_inputs "${!name}" --weighted > "$work/ref-$name-weighted.jsonl"
    python -m benchmarks.device.chunk_inputs "${!name}" > "$work/ref-$name-ordinary.jsonl"
done
cat "$work"/ref-{qn,cna}-{weighted,ordinary}.jsonl > "$work/refs.jsonl"
for name in cna qn; do
    live_run "screen-$name" -m benchmarks.device.scatter_screen "$work/cuda" "${!name}"
done
cat "$work"/screen-{cna,qn}.jsonl > "$work/screen.jsonl"
for name in qn cna; do
  for kind in weighted ordinary; do
    weights=()
    if [[ $kind == weighted ]]; then weights=(--weighted); fi
    for mode in mixed double; do
      flags=()
      if [[ $mode == double ]]; then flags=(--reverse); fi
      live_run "calls-$name-$kind-$mode" -m benchmarks.device.insertion_bench "$work/cuda" "${!name}" "${weights[@]}" --mode "$mode" --builds round rotate --repeat 3 "${flags[@]}"
      sleep 2
    done
  done
done
cat "$work"/calls-{qn,cna}-{weighted,ordinary}-{mixed,double}.jsonl > "$work/calls.jsonl"
for dir in forward reverse; do
  reverse=()
  if [[ $dir == reverse ]]; then reverse=(--reverse); fi
  for kind in weighted ordinary; do
    flags=()
    if [[ $kind == weighted ]]; then flags=(--weighted); fi
    for mode in mixed double; do
      if [[ $dir == reverse && ( $mode == double || $kind == ordinary ) ]]; then continue; fi
      for name in cna qn; do
        live_run "timed-$dir-$kind-$mode-$name" -m benchmarks.device.finish_bench "$work/cuda" --scatter "${!name}" "${flags[@]}" --mode "$mode" "${reverse[@]}"
        sleep 2
      done
    done
  done
done
cat "$work"/timed-forward-{weighted,ordinary}-{mixed,double}-{cna,qn}.jsonl \
    "$work"/timed-reverse-weighted-mixed-{cna,qn}.jsonl > "$work/timed.jsonl"
live_run controls -m benchmarks.device.scatter_controls "$work/cuda"
sleep 2
live_run pack -m benchmarks.device.live_pack "$work/cuda"
sleep 2
for name in cna qn; do
    live_run "audit-$name" -m benchmarks.device.scatter_audit "$work/cuda" "${!name}"
    sleep 2
    live_run "file-$name" -m benchmarks.device.scatter_file "$work/cuda" "${!name}"
    sleep 2
done
cat "$work"/audit-{cna,qn}.jsonl >"$work"/audit.jsonl
cat "$work"/file-{cna,qn}.jsonl >"$work"/file.jsonl
live_run raw -m benchmarks.device.scatter_file "$work/cuda" "$cna" --audit
live_run tiny -m benchmarks.device.scatter_controls "$work/cuda" --tiny
live_run smoke -m benchmarks.device.scatter_controls "$work/cuda" --smoke
for tool in memcheck synccheck; do
    taskset -c 12 /opt/apps/cuda/12.2.2/bin/compute-sanitizer --tool "$tool" \
        --error-exitcode 1 python -m benchmarks.device.scatter_controls "$work/cuda" --smoke
done
python -m benchmarks.device.scatter_report --directory "$work"
```
