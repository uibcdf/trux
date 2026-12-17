# Cooperative CUDA rounds and independent frame batches

17 December 2026 · Ixtlilton · Xeon E5-2630 v4 · RTX 2080 Ti · CUDA 12.9

## Individual updates

The new build won **43 of 48 paired session medians** on individual
updates. The median paired reduction ranged from **1.77% to 6.05%**.
Use `-DTRX_ROUND_VOTE` for further latency experiments with double or
mixed arithmetic. Keep [the previous build](fetch_results.md) as the
control. Both use early cell reads, single-frame compaction and the same
host collector. The CPU extension, public API and default CUDA build
remain unchanged.

The [timed runs](evidence/resident_round_calls.jsonl) deliver oriented
cells and hidden sites in owned NumPy arrays. Within each session the
caller refills one binary64 coordinate array and uses fixed weights
or none. Each update builds a fresh mesh. The session reserves three
frames for 8GLV chain QN or nine for 5CNA, two transfer slots and
reusable candidate IDs. The seed precedes 12 or 36 timed updates,
respectively. User-visible call times include validation, all copies,
GPU work, synchronization and host result construction. They exclude
refilling the caller's buffer and independent verification after close.

Three successive rotations try both orders each time, reversing the
starting order on alternate rotations. The [runner](../benchmarks/device/insertion_bench.py)
warms the GPU for a second before a workload. The table reports the
median across session medians in ms. The p95 is nearest rank over
pooled warm calls for each configuration. Percentages throughout this
report are the median of `100 × (1 − candidate / control)` within
pairs. Counts in parentheses are faster pairs. Separate medians and
the median of paired percentages can differ in sign. GPU clocks and
host load vary, so the baseline was remeasured in each comparison.

The last three columns include open, seed, the whole update loop
and close. The new build finished **41 of 48 complete sessions** faster.
All time columns are in milliseconds.

| Input | Arithmetic | fetch | round | Update saving | fetch p95 | round p95 | fetch session | round session | Session saving |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | double | 8.00 | 7.70 | +3.66% (6/6) | 8.22 | 7.91 | 317.83 | 307.60 | +3.36% (6/6) |
| 5CNA ordinary | mixed | 6.52 | 6.21 | +4.97% (6/6) | 6.74 | 6.38 | 263.80 | 251.91 | +5.23% (6/6) |
| 5CNA weighted | double | 8.05 | 7.72 | +4.21% (6/6) | 8.23 | 7.99 | 319.43 | 307.25 | +3.57% (6/6) |
| 5CNA weighted | mixed | 6.54 | 6.18 | +6.05% (6/6) | 6.79 | 6.38 | 264.61 | 250.33 | +5.15% (6/6) |
| 8GLV QN ordinary | double | 23.19 | 22.33 | +3.69% (5/6) | 24.41 | 23.35 | 338.48 | 321.39 | +3.78% (5/6) |
| 8GLV QN ordinary | mixed | 17.84 | 17.53 | +2.96% (4/6) | 20.78 | 20.19 | 276.25 | 267.31 | +3.81% (4/6) |
| 8GLV QN weighted | double | 23.58 | 22.70 | +2.60% (5/6) | 24.38 | 23.60 | 344.23 | 331.54 | +3.10% (4/6) |
| 8GLV QN weighted | mixed | 17.88 | 17.40 | +1.77% (5/6) | 20.43 | 20.37 | 278.94 | 267.52 | +1.67% (4/6) |

## Alternating updates and chunks

The [runner](../benchmarks/device/collect_bench.py) uses a sequence
that changes direction at both ends of each synthetic trajectory.
After a seed, three individual updates precede two chunks of
`6 × width + 1` and `6 × width − 1` frames and three more updates.
A session contains 43 meshes on QN or 115 on 5CNA including the seed.
Both GPU builds use mixed arithmetic with the same binary64 inputs.
One service core runs the GPU route. The hybrid route can also run
three CPU geometry workers using strict arithmetic. The first chunk
probes the CPU and the second uses the measured completion model.

Each of four routes occupies every starting position once. We then
repeat in reverse order. The [records](evidence/resident_round_interleaved.jsonl)
retain all CPU assignments, measured overlap and result digests.
Sessions include open, seed, calls, materialization and close.
Chunk columns are the total time of the two chunks divided by their
frame count. CPU counts sum the frames assigned to host geometry in
all eight sessions for each build. They exclude GPU service and
post-run comparison. The scheduler can respond to the measured cost
of each build, so hybrid timings also reflect changes in assignment.

| Input | Route | fetch ms | round ms | Session saving | fetch ms/frame | round ms/frame | Chunk saving | CPU frames, fetch / round |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | GPU | 246.17 | 234.58 | +3.84% (6/8) | 1.65 | 1.57 | +4.65% (8/8) | 0 / 0 |
| 5CNA ordinary | Hybrid | 242.16 | 241.52 | +2.37% (6/8) | 1.62 | 1.59 | +1.83% (5/8) | 60 / 60 |
| 5CNA weighted | GPU | 247.81 | 238.04 | +3.67% (7/8) | 1.66 | 1.57 | +4.70% (8/8) | 0 / 0 |
| 5CNA weighted | Hybrid | 248.29 | 233.86 | +8.51% (8/8) | 1.67 | 1.55 | +8.67% (7/8) | 60 / 66 |
| 8GLV QN ordinary | GPU | 589.56 | 578.84 | +2.62% (7/8) | 10.47 | 10.49 | +2.78% (4/8) | 0 / 0 |
| 8GLV QN ordinary | Hybrid | 573.20 | 558.18 | +3.43% (6/8) | 10.30 | 10.05 | +3.54% (6/8) | 36 / 28 |
| 8GLV QN weighted | GPU | 582.22 | 577.58 | +0.92% (5/8) | 10.54 | 10.71 | -1.91% (4/8) | 0 / 0 |
| 8GLV QN weighted | Hybrid | 578.99 | 571.87 | +1.81% (5/8) | 10.38 | 10.25 | +0.23% (4/8) | 28 / 28 |

Across the four inputs the candidate finished 25 of 32 GPU sessions
and 25 of 32 hybrid sessions faster. Results for the chunk portion
depend on the workload.

- On 5CNA the GPU saved 4.65–4.70% per frame and won all 16 pairs.
  The weighted hybrid sessions also improved, with six more frames
  assigned to CPU geometry across the eight runs.
- On weighted QN the first GPU order cost 4.90% more per chunk frame
  (one win in four). The reverse order saved 5.02% (three wins).
  The combined median paired change was a 1.91% slowdown. The hybrid
  saving also changed sign, from +2.67% to −2.46%, with +0.23%
  overall. Both routes won four of eight pairs.
- On ordinary QN the GPU won half the chunk comparisons. The hybrid
  won six of eight while assigning fewer frames to CPU geometry.

Keep measuring the two call patterns separately. The QN results do
not justify switching the chunk default. A useful next comparison
would hold CPU assignments constant across builds and track GPU
clocks while alternating longer sequences.

## Why fewer barriers suffice

A cooperative row of blocks inserts sites into one mesh. The original
[wave kernel](../benchmarks/device/wave.cuh) uses five grid barriers
per election round and four in later rounds, excluding one initial
barrier per launch. With double inputs and the existing
[ridge certificate](ridge_results.md), the new build needs three
and two respectively on a single row. With multiple rows it keeps one
additional barrier for the shared count of completed rows. The audit
build keeps extra barriers for its independent checks. The float
constructor retains the previous sequence.

1. **Publish an incident cell in the vote.** Previously a winning face
   voted for a key and later published its cell index in another pass.
   The new [key](../benchmarks/device/cell_vote.cuh) includes that index.
   For any retained vertex the sorted face order equals the order of
   the two other IDs compared largest first. Map the exterior vertex
   to 40,000 and rank the two distinct IDs as
   `hi × (hi − 1) / 2 + lo`. There are 800,020,000 possible ranks.
   The high bits store the round stamp times that count plus the rank.
   The low 19 bits hold a cell index below 480,000. Even the last
   permitted round fits in 64 bits. Concurrent winners cannot use the
   same boundary face. A fixed vertex and pair therefore identify one
   winning cell. The index cannot change the winner.
2. **Preserve the new vertex's priority.** Only one block inserts that
   vertex. Its [local vote](../benchmarks/device/local.cuh) retains the
   full 48-bit face order with the position within the cone. The block
   resolves the winning position to a cell index before the commit
   barrier. A later insertion has a greater stamp.
3. **Keep failure separate from contention.** Each block publishes an
   accepted site ID, a rejected bid or a failed edit. Every block
   checks both 128-entry segments, including the tail, and counts only
   accepted sites. A failure stops the row even when other edits won.
   The original failure code remains available to the host. The next
   proposal can report a new failure while another block still reads
   the previous votes because the two use distinct storage.
4. **Keep the next election separate.** The old slot array holds
   election priorities. It has room for every active block in a row.
   The following proposal barrier precedes edits to the mesh and
   overwriting completed votes. On a single row the immutable votes
   suffice to agree on termination. On several rows the final barrier
   keeps completed rows participating until the entire grid can exit.

The layout reuses the same device allocation. Single precision retains
its existing cell publication and peer checks. The optimization changes
neither the predicates nor the strict recovery policy.

## Selection

The [pilot](evidence/resident_round_screen.jsonl) revisited the
[earlier barrier experiment](late_results.md) with the wider grid and
the current host path. `short` removes only the wait for a failure
check after publication. `cell` packs the cell index without removing
barriers. `vote` combines packed cells with explicit failure votes and
the reduced barrier schedule, including checks above block 127.
The final `round` build confines both changes to double and mixed
arithmetic. The pilot uses weighted mixed sequences and freshly
built exploratory binaries. The two-build run is a separate comparison.

| Input | Builds | Variant | fetch ms | Variant ms | Paired saving |
| --- | ---: | --- | ---: | ---: | ---: |
| 8GLV QN | 2 | short | 17.45 | 17.61 | +0.06% (4/8) |
| 8GLV QN | 4 | short | 20.48 | 20.33 | +0.54% (5/8) |
| 8GLV QN | 4 | cell | 20.48 | 20.15 | +1.84% (6/8) |
| 8GLV QN | 4 | vote | 20.48 | 19.58 | +4.33% (8/8) |
| 5CNA | 4 | short | 6.26 | 6.14 | +2.19% (7/8) |
| 5CNA | 4 | cell | 6.26 | 6.32 | +1.47% (6/8) |
| 5CNA | 4 | vote | 6.26 | 5.86 | +5.12% (8/8) |

## Correctness and scope

Independent comparisons use the [reference meshes](evidence/resident_chunk_inputs.jsonl)
and the [CPU and Qhull checks](../benchmarks/device/hint_reference.py).
The final performance runs checked 2,400 meshes from 96 individual
update sessions and 10,112 from 128 interleaved sessions, including
seeds and both builds. Repeated visits to a frame count separately.
Inputs use synthetic displacements of two structures. These samples
do not establish sustained throughput on a molecular dynamics trajectory.

- [Construction audits](evidence/resident_round_checks.jsonl) matched
  cell counts, searches, admissions, retries and previous failure codes
  for each input precision. All four rounded inputs still required
  recovery in single arithmetic. The timings cover double and mixed
  on binary64 inputs only.
- [Width controls](evidence/resident_round_controls.jsonl) include
  56 schedules at 8,705 sites, 12 partial rows, six exhaustive search
  cases with hidden sites, failed reservations and duplicates at
  offset 128. [Reused sessions](evidence/resident_round_sessions.jsonl)
  exercise all three arithmetic modes with and without weights.
- [Failure isolation](evidence/resident_round_aborts.jsonl) moved
  the two transitions to 33 and 161 sites. The test duplicated a site
  at nine offsets in a 418-site mesh, alone and in either row of a
  two-frame call. All 108 cases reported the duplicate and returned
  no cells for that frame. Each surviving mesh matched its reference.
- [Hybrid checks](evidence/resident_round_hybrid.jsonl) cover 108
  combinations of one to three CPU workers, zero to two pinned
  buffers, candidate reuse on and off, both weight settings and
  all three arithmetic modes. They include recovery and reuse after
  an invalid CPU frame.
- [Compute Sanitizer](evidence/round_sanitizer.txt) reported zero
  errors for memory access, synchronization and shared-memory races,
  with no race warnings, on [one](evidence/resident_round_one.jsonl)
  and [two](evidence/resident_round_smoke.jsonl) weighted mixed rows
  of 291 sites. These small runs exercise the second segment.
  Racecheck alone cannot establish global-memory ordering.

The [process logs](evidence/resident_round_resources.jsonl) record
wall time and sampled host resource usage separately from the timed
intervals. Peak sampled process-tree RSS was 548.1 MiB for the
individual update comparisons and 676.7 MiB for the interleaved
comparisons. Both builds reserved the same workspace per session.
QN used 106,122,552 device bytes and 41,694,464 pinned bytes. 5CNA
used 63,390,652 and 24,994,160 respectively. These are application
allocations and exclude the CUDA context.

## Reproduction

Use this revision for the [manifest](evidence/round.sha256). The earlier
`fetch.sha256` belongs to revision `1c70806`. The offline checks require
the matching T-Rux extension, NumPy and SciPy. The key tests compile the
same integer function with a host C++17 compiler.

```bash
sha256sum --quiet -c devguide/evidence/round.sha256
python -m benchmarks.device.round_report
python -m pytest --receptor=llm benchmarks/device
```

To repeat the experiment, follow the [build setup](whole_results.md#reproduction)
through the definition of `common`, using a fresh scratch directory and
Cargo target. Set `qn` and `cna` to the absolute paths of the original
`8glv-QN-input.npz` and `5cna-input.npz` arrays. Substitute available
physical cores for 10–13 and select an idle device by UUID. Check
scheduler reservations and usage before each process on a shared
machine. Keep the new raw runs separate from the archived records.

```bash
base=(-DTRX_PACKED_HINTS=4 -DTRX_FIXED_PEER -DTRX_NEIGHBORS
      -DTRX_RIDGE -DTRX_WAVE=64 -DTRX_HINTS=8 -DTRX_PACK_ONE -DTRX_EARLY_READ)
build_round() {
    local dir=$1 name=$2 start=$3 cut=$4
    shift 4
    "${nvcc[@]}" "${common[@]}" "${base[@]}" -DTRX_ELECT_UNTIL="$start" \
        -DTRX_LATE_WAVE=256 -DTRX_BLOCK_MARKS -DTRX_BATCH_BLOCKS=5 \
        -DTRX_WIDEN_AFTER="$cut" -DTRX_STAR_SHELL "$@" -Xptxas=-v \
        "$dir/benchmarks/device/resident.cu" -o "$work/cuda/$name.so"
}
for name in fetch round; do
    flags=()
    if [[ $name == round ]]; then flags=(-DTRX_ROUND_VOTE); fi
    build_round "$PWD" "$name" 4096 8192 "${flags[@]}"
    build_round "$PWD" "audit_$name" 4096 8192 -DTRX_AUDIT "${flags[@]}"
done
build_round "$PWD" smoke 33 161 -DTRX_ROUND_VOTE
g++ -std=c++17 -O3 -Wall -Wextra -Werror -shared -fPIC \
    benchmarks/device/collect.cpp -o "$work/cuda/collect.so"
sha256sum "$work/import/trux/"*.so "$work/cuda/"*.so > "$work/frozen.sha256"
live_run() {
    local name=$1
    shift
    sha256sum --quiet -c "$work/frozen.sha256"
    nice -n 10 taskset -c 10-13 python "$@" > "$work/$name.jsonl"
}
```

The [pilot baseline](evidence/round_baseline.patch) and
[exploratory variants](evidence/round_explore.patch) use two separate
copies of the earlier sources. Apply each patch only to its own copy.

```bash
for dir in baseline explore; do
    mkdir -p "$work/$dir"
    git archive 1c70806 benchmarks/device | tar -xC "$work/$dir"
    patch -p1 -d "$work/$dir" < "devguide/evidence/round_$dir.patch"
done
(
    orig=$work
    work="$orig/pilot"
    mkdir -p "$work/cuda"
    cp "$orig/cuda/collect.so" "$work/cuda/"
    build_round "$orig/baseline" fetch 4096 8192
    build_round "$orig/baseline" short 4096 8192 -DTRX_SHORT_ROUND
    build_round "$orig/explore" cell 4096 8192 -DTRX_CELL_VOTE
    build_round "$orig/explore" vote 4096 8192 -DTRX_CELL_VOTE -DTRX_ROW_VOTE=2
    sha256sum "$orig/import/trux/"*.so "$work/cuda/"*.so > "$work/frozen.sha256"
    live_run qn-weighted-mixed -m benchmarks.device.insertion_bench "$work/cuda" "$qn" --weighted --builds fetch short --repeat 4
    for name in qn cna; do
        live_run "screen-$name-mixed" -m benchmarks.device.insertion_bench "$work/cuda" "${!name}" --weighted --builds fetch short cell vote --repeat 2
        sleep 4
    done
)
```

Use the final sources for all other runs. The sanitizer runs use a
single service core and reduced transition sizes to reach all phases.

```bash
live_run smoke -m benchmarks.device.span_controls "$work/cuda" --smoke
live_run controls -m benchmarks.device.span_controls "$work/cuda" --builds fetch round
sleep 7
for name in qn cna; do
  for kind in weighted ordinary; do
    weights=()
    if [[ $kind == weighted ]]; then weights=(--weighted); fi
    live_run "paired-$name-$kind" -m benchmarks.device.collect_bench "$work/cuda" "${!name}" "${weights[@]}" --builds fetch round
    sleep 5
  done
done
for name in qn cna; do
  for kind in weighted ordinary; do
    weights=()
    if [[ $kind == weighted ]]; then weights=(--weighted); fi
    for mode in mixed double; do
      flags=()
      if [[ $mode == double ]]; then flags=(--reverse); fi
      live_run "calls-$name-$kind-$mode" -m benchmarks.device.insertion_bench "$work/cuda" "${!name}" "${weights[@]}" --mode "$mode" --builds fetch round --repeat 3 "${flags[@]}"
      sleep 4
    done
  done
done
for name in qn cna; do
  for kind in weighted ordinary; do
    flags=()
    if [[ $kind == weighted ]]; then flags=(--weighted); fi
    live_run "check-$name-$kind" -m benchmarks.device.whole --directory "$work/cuda" --input "${!name}" "${flags[@]}" --builds fetch round --bits 64 32 --audit --repeats 1
    sleep 5
  done
done
live_run sessions -m benchmarks.device.elect_sessions "$work/cuda" --sites 8705 --builds fetch round
live_run abnormal -m benchmarks.device.round_controls "$work/cuda"
sleep 4
live_run hybrid -m benchmarks.device.round_controls "$work/cuda" --hybrid
sleep 4
live_run one -m benchmarks.device.round_controls "$work/cuda" --single-row
for f in single multi; do
  if [[ $f == single ]]; then
    testset=(round_controls --single-row)
  else
    testset=(span_controls --smoke)
  fi
  for tool in memcheck synccheck racecheck; do
    sha256sum --quiet -c "$work/frozen.sha256"
    nice -n 10 taskset -c 12 /opt/apps/cuda/12.2.2/bin/compute-sanitizer \
        --tool "$tool" --error-exitcode 1 python -m "benchmarks.device.${testset[0]}" \
        "$work/cuda" "${testset[1]}" > "$work/$tool-$f.txt"
    if [[ $tool == racecheck ]]; then sleep 12; else sleep 2; fi
  done
done
for name in cna qn; do
  for kind in ordinary weighted; do
    weights=()
    if [[ $kind == weighted ]]; then weights=(--weighted); fi
    live_run "reverse-$name-$kind" -m benchmarks.device.collect_bench "$work/cuda" "${!name}" "${weights[@]}" --builds fetch round --reverse
    sleep 5
  done
done
```
