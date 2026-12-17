# Larger CUDA grids after the initial election

16 December 2026 · Ixtlilton · GeForce RTX 2080 Ti · CUDA 12.9

Increasing the limit from 64 to 128 concurrent insertions after site
4,096 saved **17.71–19.85%** on 8GLV chain QN and **3.12–4.30%** on
5CNA. The cost is **106.03 MiB** and **21.19 MiB** of extra device
memory per resident frame, respectively. Keep this option experimental.
A larger grid also leaves room for fewer concurrent frames on the same
device. The unmodified 64-block build remains available. All measurements
are for the private CUDA constructor. CPU, hybrid and public dispatch
are unchanged.

## Complete calls

Each arrow compares the [64-block reference](ridge_results.md) built in
this study with the larger grid. For each row we collected ten pairs in
the [first series](evidence/resident_late.jsonl) and ten more in the
[reverse series](evidence/resident_late_repeat.jsonl). Both alternate
which build goes first. The second series reverses the input order
and starts with the other build. Times are medians in milliseconds.
Saving is the median of `100 × (1 − candidate / reference)` across
the 20 pairs. A win means the candidate completed first in its pair.

| Input | Geometry | Arithmetic | Rounds | First, ms | Reverse, ms | Saving | Wins |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA | ordinary | double | 190 → 169 | 10.68 → 10.20 | 14.70 → 14.07 | 4.24% | 18/20 |
| 5CNA | ordinary | mixed | 190 → 169 | 9.02 → 8.82 | 12.18 → 11.69 | 3.12% | 19/20 |
| 5CNA | weighted | double | 191 → 170 | 16.75 → 13.42 | 14.76 → 14.30 | 3.79% | 16/20 |
| 5CNA | weighted | mixed | 191 → 170 | 12.14 → 11.76 | 12.02 → 11.48 | 4.30% | 18/20 |
| 8GLV QN | ordinary | double | 663 → 418 | 60.64 → 51.54 | 53.60 → 43.57 | 17.71% | 20/20 |
| 8GLV QN | ordinary | mixed | 663 → 418 | 49.62 → 39.57 | 58.16 → 48.26 | 18.91% | 20/20 |
| 8GLV QN | weighted | double | 662 → 416 | 53.32 → 42.93 | 53.47 → 43.13 | 19.55% | 20/20 |
| 8GLV QN | weighted | mixed | 662 → 416 | 49.54 → 39.53 | 49.61 → 39.87 | 19.85% | 20/20 |

The candidate won 151 of 160 pairs, including all 80 on QN. The
pooled saving was 13.84%. Individual series yielded 16.93% and 6.80%
on a shared host. The pooled median is sensitive to the balance between
the two input sizes. Each row represents one fixed permutation of one
structure. These results do not establish a general crossover size.

The [input convention](whole_results.md#time-to-usable-cells) uses
7,232 sites for 5CNA and 36,193 for QN, with seed 71832. Coordinates
are in nm for ordinary Delaunay and Å for regular triangulation with
weights `(radius + 1.4)²` in Å². The timer starts with prepared
binary64 host arrays. One host thread handles allocation, validation,
packing, both transfers, construction, any strict recovery, synchronization,
device storage release and materialization of oriented cells and hidden
site IDs in NumPy. Input permutation, warmup, CUDA initialization,
reference comparisons and instrumented audits are outside the timer.

## What changes in a round

The first 32 sites still run serially. The [election](elect_results.md)
uses up to 64 blocks and two 32-bit conflict words through site 4,096.
The [later kernel](../benchmarks/device/wave.cuh) uses one winning bid
per contested cell. It can use more blocks without extending the two
election words. Each block still has 128 threads. At most one thread
per block in the group is needed to count winners and determine ranks.
Every block follows the same grid barriers, including blocks assigned
to an already completed or failed frame.

The larger group can change insertion order and which proposals must
retry. In weighted QN the peak accepted count rose from 64 to 127,
proposals rose from 42,191 to 44,826 and logical pairs of new cells and
other winners rose from 54,824,392 to 99,660,076. The [ridge certificate](ridge_results.md#why-one-boundary-check-covers-the-other-winners)
still covers those pairs without a loop in the timed build. The 246
saved rounds remove 984 grid synchronizations in the late kernel,
which has four per round. This is a count from the code and audit
schedules. The timer measures the entire call, including the extra
work and memory traffic.

Define `TRX_LATE_WAVE=128` with `TRX_RIDGE`, `TRX_WAVE=64` and
`TRX_ELECT_UNTIL=4096` to select the wider grid in double and mixed
arithmetic. The launch width is clipped to the remaining sites in a
step. If the device cannot fit one cooperative row, the launch returns
`cudaErrorCooperativeLaunchTooLarge`. Single retains its 64-block limit
and direct peer checks. Both host and device use the same stride for
per-frame group entries and per-worker marks. With the default capacity
of `12 × n` cells the extra bytes per frame in double and mixed are

`4 × (12 × n + 1) × max(0, min(64, n − 4160))`.

There is no additional allocation for single or through 4,160 sites.
A short step alone does not reduce the allocation. The next memory
experiment should target the per-worker cell marks and check their
lifetime across launches and reused buffers.

## Screening experiments

We compared three changes separately on the two weighted binary64
inputs in double and mixed arithmetic. Each screen includes a fresh
64-block reference. The first two are archived as patches for
reproduction. Their small or inconsistent gains did not justify adding
the extra paths to the constructor.

| Screen | Variant | Median paired saving | Wins |
| --- | --- | ---: | ---: |
| [Synchronization](evidence/resident_late_pilot.jsonl) | Packed cell vote | 0.99% | 32/48 |
| | Packed vote and one fewer barrier | 1.27% | 31/48 |
| | Packed vote and two fewer barriers for one row | 1.24% | 34/48 |
| [Threads per block](evidence/resident_late_width.jsonl) | 32 | −17.14% | 3/32 |
| | 64 | −2.93% | 6/32 |
| | 256 | 2.10% | 24/32 |
| [Late blocks](evidence/resident_late_grid.jsonl) | 96 | 4.26% | 26/32 |
| | 112 | 12.49% | 27/32 |
| | 128 | 16.29% | 25/32 |

## Checks and limits

- Both builds matched strict CPU geometry, orientation checks and hidden
  IDs for both structures and geometries with binary64 and explicitly
  rounded binary32 inputs. Double and mixed completed on device,
  including steps of 257. Single used strict CPU recovery on all four
  rounded inputs. The [Qhull comparison](../benchmarks/device/hint_reference.py)
  reproduced the known discrepancy on rounded weighted QN. Centered
  Qhull agreed with the CPU mesh. Exact integer tests confirmed four
  disputed cells and rejected six alternatives from uncentered Qhull.
- The larger [audit build](evidence/resident_late.jsonl) directly checked
  all **884,631,372** logical pairs across both input widths, geometries,
  structures and the two wider arithmetic modes. Double and mixed
  agreed on admissions and sampled searches. The existing [mixed
  precision review](plan.md#input-and-arithmetic-precision) remains open.
- [Partial launches](evidence/resident_late_tail.jsonl) cover 4,160,
  4,161, 4,223, 4,224 and 4,225 sites. Three frames of 4,233 sites
  exercise steps of 4,233, 127 and 65. A duplicate at zero-based index
  4,160 in the middle frame produced status 16 with both siblings
  intact. Limiting capacity to the slots used by the first 4,096 sites
  produced status 4 and zero output cells in both builds.
- [Sessions](evidence/resident_late_sessions.jsonl) exercise five
  synthetic frames including a repeated frame, ordinary and fixed-weight
  inputs, all three arithmetic modes, live updates and chunks of two
  with zero, one or two pinned buffers. At 4,233 sites the extra allocation
  measured 13,004,032 bytes per resident frame in double and mixed. This
  checks correctness and allocation only. Real trajectory throughput
  remains unmeasured.
- The [small controls](evidence/resident_late_controls.jsonl) and
  [smoke records](evidence/resident_late_smoke.jsonl) match the previous
  outcomes. Compute Sanitizer 12.2.2 reported zero memory and
  synchronization errors and zero shared-memory race hazards on the
  [instrumented example](evidence/resident_late_short.jsonl) only.
  That build moves the election cutoff to 33 so three weighted frames
  of 162 sites exercise a full 128-block row in mixed arithmetic.

## Reproduction

From the repository root, run the checks with the matching T-Rux
extension, NumPy and SciPy. Use revision `366009d` for the previous
ridge manifest.

```bash
sha256sum --check --quiet devguide/evidence/late.sha256
python -m benchmarks.device.late_report
python -m pytest benchmarks/device/test_late.py
```

For new data, use the [native and CUDA setup](whole_results.md#reproduction)
through the `common` array on this revision. Use separate scratch
storage and a fresh Cargo target. Set `cna` and `qn` as in that
guide, select a free GPU by UUID and define the `measure_mesh` shell
function from the [election study](elect_results.md#reproduction).
Adjust core 14 in all commands to a free physical core on the host.

```bash
variant=(-DTRX_PACKED_HINTS=4 -DTRX_FIXED_PEER -DTRX_NEIGHBORS
         -DTRX_RIDGE -DTRX_WAVE=64 -DTRX_HINTS=8)
compile_grid() {
    local label=$1 cutoff=$2
    shift 2
    "${nvcc[@]}" "${common[@]}" "${variant[@]}" -DTRX_ELECT_UNTIL="$cutoff" "$@" \
        "$PWD/benchmarks/device/resident.cu" -o "$work/cuda/$label.so"
}
for prefix in '' audit_; do
    flags=()
    if [[ -n "$prefix" ]]; then flags+=(-DTRX_AUDIT); fi
    compile_grid "${prefix}ridge" 4096 "${flags[@]}"
    compile_grid "${prefix}w128" 4096 "${flags[@]}" -DTRX_LATE_WAVE=128
done
compile_grid short 33 -DTRX_LATE_WAVE=128
compile_grid w96 4096 -DTRX_LATE_WAVE=96
compile_grid w112 4096 -DTRX_LATE_WAVE=112
sha256sum "$work/import/trux/"*.py "$work/import/trux/"*.so "$work/cuda/"*.so > "$work/binaries.sha256"
sha256sum --check --quiet "$work/binaries.sha256"
for f in "$qn" "$cna"; do
    measure_mesh "$f" weighted --bits 64 --builds ridge w96 w112 w128 --repeats 2
done > "$work/grid.jsonl"
for f in "$cna" "$qn"; do
    for g in ordinary weighted; do
        measure_mesh "$f" "$g" --bits 64 32 --audit --builds ridge w128 --repeats 5
    done
done > "$work/late.jsonl"
for f in "$qn" "$cna"; do
    for g in weighted ordinary; do
        measure_mesh "$f" "$g" --bits 64 --builds w128 ridge --repeats 5
    done
done > "$work/repeat.jsonl"
taskset -c 14 python -m benchmarks.device.elect_sessions "$work/cuda" \
    --sites 4233 --builds ridge w128 > "$work/sessions.jsonl"
taskset -c 14 python -m benchmarks.device.whole_controls "$work/cuda" \
    --build w128 > "$work/controls.jsonl"
taskset -c 14 python -m benchmarks.device.whole_controls "$work/cuda" \
    --build w128 --smoke > "$work/smoke.jsonl"
taskset -c 14 python -m benchmarks.device.late_controls "$work/cuda" > "$work/tail.jsonl"
taskset -c 14 python -m benchmarks.device.late_controls "$work/cuda" --smoke > "$work/short.jsonl"
for tool in memcheck synccheck racecheck; do
    taskset -c 14 /opt/apps/cuda/12.2.2/bin/compute-sanitizer --tool "$tool" \
        --error-exitcode 1 python -m benchmarks.device.late_controls "$work/cuda" --smoke
done
python - "$work" <<'PY'
import json
import sys
from pathlib import Path
from benchmarks.device.late_report import BUILDS, check, summary
def read(name):
    return [json.loads(s) for s in (Path(sys.argv[1]) / name).read_text().splitlines()]
data, repeat = read("late.jsonl"), read("repeat.jsonl")
check(data, repeat, read("sessions.jsonl"))
summary(data, repeat, BUILDS)
PY
```

The [barrier](evidence/sync_barriers.patch) and
[thread count](evidence/sync_threads.patch) patches each apply to a
separate archive of `366009d`. Only the CUDA source varies. Use the
same Python harness and native extension as above. The following
subshells preserve the main comparison's binaries and working directory.

```bash
for screen in barriers threads; do
    mkdir -p "$work/$screen/cuda"
    git archive 366009d | tar -xC "$work/$screen"
    patch -d "$work/$screen" -p1 < "devguide/evidence/sync_$screen.patch"
    (
        work="$work/$screen"
        cd "$work"
        compile_grid ridge 4096
        if [[ "$screen" == barriers ]]; then
            compile_grid packed 4096 -DTRX_CELL_VOTE
            compile_grid fence 4096 -DTRX_CELL_VOTE -DTRX_ROW_VOTE=1
            compile_grid paired 4096 -DTRX_CELL_VOTE -DTRX_ROW_VOTE=2
            options=(--builds ridge packed fence paired --repeats 3)
        else
            for t in 32 64 256; do
                compile_grid "t$t" 4096 -DTRX_WAVE_THREADS="$t"
            done
            options=(--builds ridge t32 t64 t256 --repeats 2)
        fi
        sha256sum "$work/cuda/"*.so > "$work/binaries.sha256"
        sha256sum --check --quiet "$work/binaries.sha256"
        cd - > /dev/null
        for f in "$cna" "$qn"; do
            measure_mesh "$f" weighted --bits 64 "${options[@]}"
        done > "$work/screen.jsonl"
    )
done
```
