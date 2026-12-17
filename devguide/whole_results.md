# One large mesh on a cooperative GPU

16 December 2026 · Ixtlilton · Xeon E5-2630 v4 · GeForce RTX 2080 Ti

For one complete mesh the new CUDA build finished first in **63 of 64**
pairs with the [previous cooperative constructor](stream_results.md#concurrent-insertion-into-a-single-mesh)
(B64). Both builds use up to 64 blocks on one GPU. The median paired
saving was **25.64%**. The larger input benefited more from faster
selection of starting cells. This experiment uses private benchmark
entry points. T-Rux's public API still runs on CPU.

## Time to usable cells

All times are medians in milliseconds. Each row uses identical binary64
input arrays and returns oriented tetrahedra and hidden site IDs. The
CPU column uses the fastest of the twelve matching schedule medians
across two series. The last column divides that time by the new GPU time.

| Input | Geometry | GPU arithmetic | CPU | B64 | New GPU | Paired saving | Wins | CPU / new GPU |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA | ordinary | double | 26.85 | 19.83 | 17.16 | 13.22% | 8/8 | 1.56× |
| 5CNA | ordinary | mixed | 26.85 | 15.60 | 13.25 | 14.86% | 8/8 | 2.03× |
| 5CNA | weighted | double | 26.51 | 21.05 | 18.57 | 11.71% | 7/8 | 1.43× |
| 5CNA | weighted | mixed | 26.51 | 16.06 | 13.80 | 14.03% | 8/8 | 1.92× |
| 8GLV QN | ordinary | double | 118.87 | 108.94 | 66.29 | 39.29% | 8/8 | 1.79× |
| 8GLV QN | ordinary | mixed | 118.87 | 95.07 | 58.49 | 38.31% | 8/8 | 2.03× |
| 8GLV QN | weighted | double | 124.50 | 97.04 | 60.36 | 37.83% | 8/8 | 2.06× |
| 8GLV QN | weighted | mixed | 124.50 | 95.88 | 62.85 | 37.86% | 8/8 | 1.98× |

The [103.47 ms measurement](search_results.md#cuda-neighbor-probes)
for weighted 5CNA used **one block** per mesh. B64 already took
15.99 ms in mixed arithmetic in the earlier cooperative study.
We rebuilt B64 for the paired comparison above. These data say little
about the best precision for an arbitrary mesh, trajectory throughput,
or hybrid CPU and GPU scheduling.

- [Inputs](../benchmarks/device/resident.py) use a permutation of all
  7,232 sites in 5CNA or 36,193 sites in 8GLV chain QN with seed 71832.
  Ordinary coordinates are in nm. Weighted requests use Å and weights
  `(radius + 1.4)²` in Å².
- [GPU calls](evidence/resident_whole.jsonl) start with host arrays and
  include validation, packing, allocation, both transfers, construction,
  any strict recovery, synchronization, device storage release and
  materialization in NumPy. One host thread serves the GPU. The timer
  excludes input permutation, CUDA startup and external checking.
  After warmup the two builds alternate first place in the call order.
  Each saving is the median of `100 × (1 − new / B64)` over matched
  calls. Each pair carries the same weight in the overall median.
- [CPU calls](evidence/resident_whole_cpu.jsonl) time `trx.triangulate`
  with `cpu` on 1, 2 and 4 cores, `cpu_dual` on 2 and `cpu_spatial`
  on 2 and 4. Six timed rotations follow warmup. We ran the two inputs
  on cores 10–13, then reversed input order on 16–19. The fastest
  schedule used two spatial workers in the first series and four in
  the second. CPU and GPU runs took place separately on a shared host.
  The ratios describe these runs only.

## Where the time went

The [ranking probe](../benchmarks/device/rank_probe.cu) isolates a
quadratic pass over earlier sites. It keeps 32 hints per site for both
versions. [CUDA events](evidence/resident_whole_ranks.jsonl) include
packing and ranking on resident inputs, excluding allocation and copies.
Over eight alternating pairs the median fell from 2.09 to 0.15 ms on
5CNA and from 45.48 to 2.10 ms on QN. Four QN hint IDs changed and
none changed on 5CNA. These measurements cover one stage only.

1. [Packed positions](../benchmarks/device/packed_hints.cuh) borrow
   uninitialized mesh storage. If space is insufficient the old path
   remains available. A warp reuses each earlier position for four
   queries. Binary32 distances rank hints only. Rounding, underflow
   and overflow can affect that order. Coincidence is checked on the
   original coordinates. Geometry predicates still read the original
   inputs and weights.
2. [Point location](../benchmarks/device/local.cuh) tests eight hints
   with four lanes each. They try an incident cell and three neighbors
   containing the vertex. Invalid hints are skipped. The existing
   incident-cell search and exhaustive fallback remain available.
3. [Cross checks](../benchmarks/device/wave.cuh) give each lane a
   fixed peer. With 64 blocks two lanes split the cells for each peer.
   An enclosure can exclude a pair before loading the tetrahedron.
   Exterior cells still require a face test. The assignment also
   handles a short final group.

The [first screen](evidence/resident_whole_pilot.jsonl) compared B64,
one and four queries per warp (`packed` and `tile`), four queries
with 8 or 32 neighbor hints (`nearby` and `all`), and 96 blocks
with 32 neighbor hints (`wide`). It used the parent `f12f938` version
of `wave.cuh`. The [second screen](evidence/resident_whole_peer.jsonl)
compared `tile` against fixed peers alone (`peer`) and fixed peers
with 8 or 32 neighbor hints (`small` and `group`). We selected `small`
for the complete comparison. Both screens used weighted requests.
The table excludes them. The measurements support the combined change
and do not isolate a consistent gain from each component.

## Correctness and limits

The [checker](../benchmarks/device/whole_report.py) matches the
[earlier input and geometry digests](evidence/resident_waves.jsonl),
admissions and cross checks. Every call verifies positive orientation,
canonical connectivity and hidden IDs. The [reference](../benchmarks/device/hint_reference.py)
compares the strict CPU result with Qhull. On rounded weighted QN
the raw Qhull disagreement was checked by centering the coordinates
and evaluating disputed cells with exact integer determinants.

- Double and mixed completed every full mesh on GPU for binary64 and
  explicitly rounded binary32 inputs, including runs split every 257
  sites. Single required strict CPU recovery on **all four** rounded
  full meshes. The table excludes single. Mixed refers to arithmetic
  on the device.
- Audit builds recheck skipped peer tests with wider predicates and
  compare the inspected cavities. They inspect all insertions for
  meshes of at most 2,048 sites. Larger meshes sample every 256th site
  and the final site. The [ranking controls](../benchmarks/device/rank_probe.py)
  independently compare 4,932 rows with NumPy across partial warps,
  signed zeros, rounded aliases and extreme distances.
- [Additional controls](evidence/resident_whole_controls.jsonl) cover
  ordinary and weighted sessions with and without caching, repeated
  frames, duplicate and hidden sites and partial groups. A weighted
  stress case with a coordinate of 1,100 required CPU recovery on its
  third frame for double and mixed with step 65. Step 7 completed on
  GPU. Both returned matching geometry.
- Compute Sanitizer 12.2.2 reported zero memory and synchronization
  errors and zero race hazards on the [short weighted cases](evidence/resident_whole_smoke.jsonl).
  Full molecular meshes were outside the sanitizer run.

## Reproduction

Run from the repository root with NumPy, SciPy and the matching T-Rux
extension. The report reads the committed data without accessing a GPU.

```bash
sha256sum --check --quiet devguide/evidence/whole.sha256
python -m benchmarks.device.whole_report
python -m benchmarks.device.whole --report devguide/evidence/resident_whole_{pilot,peer}.jsonl
python -m pytest benchmarks/device/test_whole.py
```

To collect new measurements, use an isolated scratch directory, the
local `MolI_dev@3.14` environment, Rust 1.100, CUDA 12.9 and GCC 11.4.
Use a single available GPU selected by its full UUID. Adjust the paths,
architecture and physical cores for the host. Keep the source and
binary hashes with each run. The original extension digest starts with
`fd54ea34`. Each JSON record identifies its binaries.

```bash
set -eu -o pipefail
work=$(mktemp -d)
mkdir -p "$work/cuda" "$work/import/trux"
export CARGO_TARGET_DIR="$work/target"
export PYTHONPATH="$work/import:$PWD"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
cargo build --release --features python --locked -j 2
cp "$(find "$CARGO_TARGET_DIR" -type f -path '*/release/libt_rux.so')" "$work/import/trux/_native.so"
cp python/trux/*.py "$work/import/trux/"
nvcc=(/usr/local/cuda-12.9/bin/nvcc -std=c++17
      -ccbin /opt/apps/gcc/11.4.0/bin/g++
      -Xcompiler "--sysroot=$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot"
      -Xcompiler -fPIC -shared -arch=sm_75 -O3 --fmad=false --ftz=false)
common=(-DTRX_EXTENDED -DTRX_LOCAL -DTRX_STAR -DTRX_WIDE -DTRX_WAVE_BALL)
for prefix in '' audit_; do
    checks=()
    if [[ -n "$prefix" ]]; then checks=(-DTRX_AUDIT); fi
    for name in base small; do
        variant=()
        hints=32
        if [[ "$name" == small ]]; then
            variant=(-DTRX_PACKED_HINTS=4 -DTRX_FIXED_PEER -DTRX_NEIGHBORS)
            hints=8
        fi
        "${nvcc[@]}" "${common[@]}" "${checks[@]}" "${variant[@]}" \
            -DTRX_WAVE=64 -DTRX_HINTS="$hints" "$PWD/benchmarks/device/resident.cu" \
            -o "$work/cuda/$prefix$name.so"
    done
done
"${nvcc[@]}" "$PWD/benchmarks/device/rank_probe.cu" -o "$work/cuda/rank.so"
sha256sum "$work/import/trux/"* "$work/cuda/"*.so > "$work/binaries.sha256"
```

Use the two prepared packets on Ixtlilton. Set `CUDA_VISIBLE_DEVICES`
to the selected `GPU-…` UUID before running the next block. Leave the
fresh records in scratch for comparison with the tracked evidence.

```bash
shared=/fast_data_2/MolI/opencastp/local_data
cna=$shared/whole-analysis-restored-2026-12-03/inputs/5cna-input.npz
qn=$shared/columnar-natural-recovery-2026-12-07/8glv-QN-input.npz
sha256sum --check --quiet "$work/binaries.sha256"
taskset -c 14 python -m benchmarks.device.rank_probe "$work/cuda/rank.so" \
    "$cna" "$qn" > "$work/ranks.jsonl"
taskset -c 14 python -m benchmarks.device.whole_controls "$work/cuda" > "$work/controls.jsonl"
for packet in "$cna" "$qn"; do
    for geometry in ordinary weighted; do
        flags=()
        if [[ "$geometry" == weighted ]]; then flags=(--weighted); fi
        taskset -c 14 python -m benchmarks.device.whole --directory "$work/cuda" \
            --input "$packet" "${flags[@]}" --bits 64 32 --audit --builds base small --repeats 4
    done
done > "$work/whole.jsonl"
taskset -c 10-13 python -m benchmarks.device.whole_cpu "$cna" "$qn" > "$work/cpu.jsonl"
taskset -c 16-19 python -m benchmarks.device.whole_cpu "$qn" "$cna" >> "$work/cpu.jsonl"
python - "$work" <<'PY'
import json
import sys
from pathlib import Path
from benchmarks.device.whole_report import check, summary
def read(name):
    return [json.loads(s) for s in (Path(sys.argv[1]) / name).read_text().splitlines()]
summary(check(read("whole.jsonl"), read("cpu.jsonl")))
PY
for tool in memcheck synccheck racecheck; do
    taskset -c 14 /opt/apps/cuda/12.2.2/bin/compute-sanitizer --tool "$tool" \
        --error-exitcode 1 python -m benchmarks.device.whole_controls "$work/cuda" --smoke
done
```
