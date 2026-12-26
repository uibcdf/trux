# Wider CUDA insertion groups and a second local search

17 December 2026 · Ixtlilton · GeForce RTX 2080 Ti · CUDA 12.9

## Decision

For a single 36,193-site 8GLV QN mesh, the new constructor won **79 of
80 pairs** and saved a median **6.91–11.25%** across the four combinations
of weights and arithmetic. On 7,232-site 5CNA the median paired differences
stayed within 1% in both directions. The extra width is available only
when there are enough late insertions and enough device capacity.
Keep the previous constructor for comparison and test more inputs
before selecting a general policy. This is a private GPU experiment.
The public CPU package and hybrid scheduling rules are unchanged.

## Complete meshes

The [first run](evidence/resident_span.jsonl) and
[repeat](evidence/resident_span_repeat.jsonl) use ten alternating pairs
each. The repeat reverses input order and which program starts first.
Times are medians in ms from prepared host arrays to oriented finite
cells and hidden IDs in NumPy. They include allocation, validation,
transfers, construction, recovery, synchronization, materialization and
release. CUDA startup, warmup, independent comparisons and instrumented
checks are separate. Each run used one host service thread on a shared
machine. Load varied between runs. Savings are the median of
`100 × (1 − new / previous)` within matched pairs. Ratios of the two
separate time medians can give a different answer.

| Input | Geometry | Mode | Rounds | Previous ms | New ms | Savings | Wins |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA | ordinary | double | 169 → 169 | 13.25 | 13.38 | +0.10% | 11/20 |
| 5CNA | ordinary | mixed | 169 → 169 | 11.27 | 11.41 | -0.89% | 6/20 |
| 5CNA | weighted | double | 170 → 170 | 13.22 | 11.85 | -0.29% | 9/20 |
| 5CNA | weighted | mixed | 170 → 170 | 10.12 | 10.01 | +0.40% | 12/20 |
| 8GLV QN | ordinary | double | 418 → 315 | 40.80 | 37.94 | +6.91% | 20/20 |
| 8GLV QN | ordinary | mixed | 418 → 315 | 37.48 | 33.59 | +10.34% | 20/20 |
| 8GLV QN | weighted | double | 416 → 314 | 41.41 | 38.17 | +7.89% | 19/20 |
| 8GLV QN | weighted | mixed | 416 → 314 | 37.84 | 33.63 | +11.25% | 20/20 |

The [input convention](whole_results.md#time-to-usable-cells) uses a
fixed permutation of the two structures. Timings use binary64 input,
ordinary Delaunay in nm or regular triangulation with fixed
`(radius + 1.4)²` weights in Å². Mixed arithmetic tries the narrow power
predicate first and retries inconclusive signs in double precision.
A failed frame still goes to the strict CPU constructor.

## Why a wider row can cost more

The [screen](evidence/resident_span_screen.jsonl) rotated five builds at
a time on weighted inputs. Each program occupied every position once.
All use [block-local marks](block_results.md), the [ridge check](ridge_results.md)
and the [five-block budget](chunk_results.md#scheduling-rule).
`w128` is the reference. The number in a `w` label sets the maximum
blocks per mesh after the 4,096-site election. At 256 blocks the
weighted QN mixed median fell from 38.22 to 34.24 ms in this screen.

We then kept 128 blocks through site 8,192 before trying larger groups
(`g192`, `g224`, `g256`). The `g16` variant waits until 16,384 to
enable 256. In the second screen `g224` took 34.31 ms, yet `g256`
took 47.10 ms. The [scan audit](evidence/resident_span_scans.jsonl)
counts **all** exhaustive searches including rejected proposals and
insertions outside the sampled predicate checks.

| Weighted QN, mixed | Rounds | Peak winners | Full scans | Slots scanned | Double retries |
| --- | ---: | ---: | ---: | ---: | ---: |
| w128 | 416 | 127 | 1 | 505 | 53,907 |
| g224 | 328 | 209 | 1 | 505 | 59,506 |
| g256 | 314 | 238 | 2 | 123,409 | 175,399 |
| s256 | 314 | 238 | 0 | 0 | 61,660 |

The extra scan at zero-based site 18,641 traversed 122,904 slots.
It held up the other blocks at the next grid barrier. The `s` builds
add a local search to the corresponding schedule. `s128` uses the
original 128-block limit, while `s224` and `s256` use the staged
increase. With `s256`, both scans disappeared on this input. Its
admissions, rejection counts and 166,210,110 logical checks against
other winners matched `g256`. The screen motivated the choice of
`s256`. The complete paired results above use fresh measurements.

## What changed

1. The [launcher](../benchmarks/device/wave.cuh) keeps the original
   serial prefix and 64-block election. For double or mixed arithmetic
   it can now expand from 128 to 256 blocks after the second cut.
   Each block still contains 128 threads. Each thread counts one
   possible winner in each segment. The second segment participates
   only on a wide row. Each block sums the two counts and separately
   sums winners with lower block IDs to determine its next input.
   The group width is uniform across the cooperative grid, so every
   thread in a block reaches the same votes even on an aborted frame.
2. The configured width is capped by cooperative residency, remaining
   work, step size and the existing multi-frame budget. If a row can
   never exceed 128 blocks, the second cut adds no launch. For one
   double or mixed frame the extra allocation in bytes is
   `4 × max(0, min(n − 8192, 256) − 128)`. It is zero for single
   precision and at most **512 bytes per frame** for the selected
   build. The host and kernel compute the same stride.
3. When a [star search](../benchmarks/device/local.cuh) finds no
   conflicting cell around a candidate vertex, it has already
   traversed the faces containing that vertex. On a complete star of
   at most 128 cells, try the remaining face of every incident cell.
   The existing visit operation checks the opposite neighbor using the
   same geometric predicates and mark table. A hit seeds the normal
   flood. A miss, an empty star or a larger star still permits the
   exhaustive scan. A search miss alone cannot establish a hidden site.
4. The extra search uses at most 128 existing star entries plus
   128 neighboring cells. Even with 32 candidate probes, four
   neighbors for each of 384 conflicting cells and four spare entries,
   the bound is 1,828 keys in the 2,048-slot table. A compile-time check
   enforces it. Larger stars retain the earlier occupancy bound.

## Reused sessions

[Four alternating pairs](evidence/resident_span_sequence.jsonl) per
group size replay all 36 updates of weighted 5CNA or 12 updates of
weighted QN after an initial seed. The session keeps candidate IDs and
two pinned transfer slots. Each trial uses the complete ordered sequence,
mixed arithmetic and the [original movement controls](chunk_results.md#correctness-and-limits).
The table reports median warm ms per frame. Opening, seed and close
are also recorded. Group size one here uses an already available
sequence. Arrival latency in a simulation remains unmeasured.

| Input | Group | Previous | New | Savings | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA | 1 | 5.87 | 5.86 | +0.09% | 2/4 |
| 5CNA | 2 | 3.39 | 3.39 | +0.13% | 3/4 |
| 5CNA | 9 | 2.52 | 2.54 | +0.13% | 3/4 |
| 8GLV QN | 1 | 19.78 | 16.88 | +14.79% | 4/4 |
| 8GLV QN | 2 | 12.76 | 11.98 | +5.92% | 4/4 |
| 8GLV QN | 3 | 11.21 | 10.96 | +2.15% | 2/4 |

Three QN frames share the device budget. The limit of five blocks on
each of 68 streaming multiprocessors allows at most 113 blocks per
frame for that group size. The wider path cannot run there. The small
sample provides little evidence for any throughput change in that case.

## Correctness and limits

- The wider constructor matched the strict CPU and Qhull controls for
  both structures with both geometries. The [known rounded weighted
  QN discrepancy](late_results.md#checks-and-limits) was checked with
  centered Qhull and integer witnesses. No new discrepancies occurred.
  The audit directly checked 1,420,478,148 logical pairs across the
  two input widths and both wider arithmetic modes. This count includes
  repeated geometry. On the four rounded inputs, single precision needed
  strict CPU recovery. Double and mixed completed on device.
- [Boundary tests](evidence/resident_span_controls.jsonl) exercise
  one and two meshes of 8,705 sites, clipped steps around 128 and 256
  and tails of 8,192 through 8,449 sites. A duplicate at index 8,320 in
  the second frame returned status 16 while the first retained its
  correct geometry. Capacity limited to the 8,192-site prefix gave
  status 4 without partial output. With hidden candidates the exhaustive
  search still found both a hidden query and a visible query on meshes
  larger than the mark table.
- [Five-frame sessions](evidence/resident_span_sessions.jsonl) cover
  ordinary and fixed weights, single, double and mixed arithmetic,
  cache reuse, live updates and zero to two pinned slots. The
  [small cases](evidence/resident_span_small.jsonl) kept their previous
  results and recovery outcomes.
- Compute Sanitizer 12.2.2 reported zero memory and synchronization
  errors and zero shared-memory race hazards on [two 291-site
  frames](evidence/resident_span_smoke.jsonl). The small example moves
  the phase cuts to 33 and 161 to exercise a second segment of two
  workers. [Tool output](evidence/span_sanitizer.txt) includes the
  binary and geometry hashes. Larger runs were uninstrumented.
- [Resource samples](evidence/resident_span_resources.jsonl) record
  elapsed seconds, peak process-family RSS in KiB and thread count per
  run. These include verification. Timings apply to one GPU, two
  structures and a single permutation. Retest with more input orders,
  real trajectories and complete consumer outputs before adoption.

## Reproduction

For offline checks, make the local T-Rux extension, NumPy and SciPy
available in the project environment. From the repository root, run

```bash
sha256sum --quiet -c devguide/evidence/span.sha256
python -m benchmarks.device.span_report
python -m pytest --receptor=llm benchmarks/device/test_{span,late,block,chunks}.py
```

The report checks the tracked records and prints both timing tables.
Use revision `52e0bf3` for the historical `chunk`, `balance` and `sustain`
source manifests. Those experiments used earlier CUDA files.

For new measurements, follow the [isolated build setup](whole_results.md#reproduction)
through the definition of the `common` array. Use the current source and
a fresh Cargo target. Set `cna` and `qn` to the two prepared input paths
listed there, and select an idle GPU by full UUID in `CUDA_VISIBLE_DEVICES`.
The controls check the CPU extension digest against the earlier study.
Use the same toolchain for that comparison. Adjust the host core and
GPU architecture as needed. Keep new output in scratch.

```bash
base=(-DTRX_PACKED_HINTS=4 -DTRX_FIXED_PEER -DTRX_NEIGHBORS -DTRX_RIDGE
      -DTRX_WAVE=64 -DTRX_HINTS=8 -DTRX_BLOCK_MARKS -DTRX_BATCH_BLOCKS=5)
for name in w128 w160 w192 w224 w256 g192 g224 g256 g16 s128 s224 s256 \
            audit_w128 audit_g224 audit_g256 audit_s256 smoke; do
    k=${name#audit_}
    flags=()
    width=${k:1}
    start=4096
    if [[ $name == audit_* ]]; then flags+=(-DTRX_AUDIT); fi
    case "$k" in
        g16) flags+=(-DTRX_WIDEN_AFTER=16384); width=256 ;;
        g*|s224|s256) flags+=(-DTRX_WIDEN_AFTER=8192) ;;
        smoke) start=33; width=256; flags+=(-DTRX_WIDEN_AFTER=161) ;;
    esac
    if [[ $k == s* ]]; then flags+=(-DTRX_STAR_SHELL); fi
    "${nvcc[@]}" "${common[@]}" "${base[@]}" "${flags[@]}" \
        -DTRX_LATE_WAVE="$width" -DTRX_ELECT_UNTIL="$start" \
        "$PWD/benchmarks/device/resident.cu" -o "$work/cuda/$name.so"
done
sha256sum "$work/import/trux/"*.so "$work/cuda/"*.so > "$work/frozen.sha256"
```

Run the screens and both complete comparisons. Instrumented programs
run outside the timing window.

```bash
run_span() {
    sha256sum --quiet -c "$work/frozen.sha256"
    nice -n 10 taskset -c 14 python -m "benchmarks.device.$1" "$work/cuda" "${@:2}"
}
measure_span() {
    sha256sum --quiet -c "$work/frozen.sha256"
    nice -n 10 taskset -c 14 python -m benchmarks.device.whole \
        --directory "$work/cuda" --input "$1" "${@:2}"
}
{
    for f in "$qn" "$cna"; do
        measure_span "$f" --weighted --builds w128 w160 w192 w224 w256
    done
    measure_span "$qn" --weighted --builds w128 g192 g224 g256 g16
    run_span span_scans "$qn" > "$work/scans.jsonl"
    for f in "$qn" "$cna"; do
        measure_span "$f" --weighted --builds w128 s128 g224 s224 s256
    done
} > "$work/screen.jsonl"
for f in "$cna" "$qn"; do
    measure_span "$f" --bits 64 32 --audit --builds w128 s256 --repeats 5
    measure_span "$f" --weighted --bits 64 32 --audit --builds w128 s256 --repeats 5
done > "$work/span.jsonl"
for f in "$qn" "$cna"; do
    measure_span "$f" --weighted --bits 64 --builds s256 w128 --repeats 5
    measure_span "$f" --bits 64 --builds s256 w128 --repeats 5
done > "$work/repeat.jsonl"
```

For the sequence replay, generate the CPU and Qhull references first.
Check the small instrumented example separately from timing runs.

```bash
run_span span_controls > "$work/controls.jsonl"
run_span elect_sessions --sites 8705 --builds w128 s256 > "$work/sessions.jsonl"
run_span whole_controls --build s256 > "$work/small.jsonl"
run_span span_controls --smoke > "$work/smoke.jsonl"
for f in "$cna" "$qn"; do
    width=9
    if [[ $f == "$qn" ]]; then width=3; fi
    nice -n 10 taskset -c 14 python -m benchmarks.device.chunk_inputs \
        "$f" --weighted > "$work/ref.json"
    run_span chunks "$f" "$work/ref.json" --builds w128 s256 \
        --widths 1 2 "$width" --sequence --buffers 2 --repeats 4
done > "$work/sequence.jsonl"
for tool in memcheck synccheck racecheck; do
    sha256sum --quiet -c "$work/frozen.sha256"
    nice -n 10 taskset -c 14 /opt/apps/cuda/12.2.2/bin/compute-sanitizer \
        --tool "$tool" --error-exitcode 1 python -m benchmarks.device.span_controls \
        "$work/cuda" --smoke > "$work/$tool.txt" 2>&1
done
```
