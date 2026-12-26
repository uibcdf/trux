# Finding the next cell during construction

16 December 2026 · Ixtlilton · Xeon E5-2630 v4 · GeForce RTX 2080 Ti

**CPU** — Screening each face before crossing saved a median 1.19%
in 384 molecular pairs, including 1.95% in 144 one-core pairs.
Multi-worker results varied. We kept the first-exit policy and the
existing scheduler.

**CUDA** — Probing three neighbors of each starting cell in parallel
saved 9.95% in 96 pairs against the same eight-hint GPU constructor.
The new kernel finished first in 93 pairs. Mixed arithmetic on the
GPU took less time than four CPU workers on all four batches of
32 × 2,048 sites. One CPU core was much faster on one complete
5CNA mesh. The CUDA route is an opt-in benchmark. Hybrid execution
and automatic selection were outside this experiment.

## Two ways to screen a CPU walk

The [previous walk](walk_results.md) evaluates an approximate
binary64 determinant for each eligible face. A forward error bound
certifies the sign or triggers more work. Two experiments changed
when the walk checks that bound.

1. A [speculative walk](evidence/exit_guess.patch) follows approximate
   signs for up to 64 cells, accumulating whether every decision was
   certified. It accepts a terminal cell only if the entire path passed.
   Otherwise it starts again from the original hint with the checked walk.
2. The [selected implementation](../src/predicates.rs) first skips
   a face if its determinant exceeds the positive error bound. Among
   the remaining faces it can cross immediately only below the negative
   bound. Values between the bounds, including both endpoints, use the
   existing local bound and exact integer recovery if necessary. The
   mathematical conditions are equivalent to the parent implementation.
   This changes the order of comparisons on the common path.

The first [64-pair pilot](evidence/exit_guess_pilot.jsonl) saved
1.85% and the [second](evidence/exit_screen_pilot.jsonl) saved 2.66%.
Both tested QN and 5CNA on one core and four spatial workers.
A distant point can make the mesh-wide bound too loose to certify
short local steps. On the same 3,072-site stress input, [restarting](evidence/exit_guess_stress.jsonl)
lost 7.57% on weighted calls and 3.16% on ordinary connectivity.
[Checking each candidate](evidence/exit_screen_stress.jsonl) saved
5.66% and 1.58% respectively. Each stress comparison used 24 pairs.
Pilots and stress cases are excluded from the main results.

## Complete CPU calls

The [first series](evidence/exit_a.jsonl) saved 1.70% on cores 10–13
and the [reverse order](evidence/exit_b.jsonl) saved 1.02% on cores
16–19. Each contains 192 pairs. The candidate finished first in
232 of 384 pairs with a median 1.07% saving in process CPU time.
The [driver](../benchmarks/regions.py) warmed both builds, alternated
the first build and rotated the first core every two pairs. The
paired saving here and in the CUDA experiment is the median of
`100 × (1 − current / prior)`. Each pair counts equally. A negative
number means the candidate took longer.

| Profile | Schedule | Workers | Wall saving | CPU saving | Faster pairs |
| --- | --- | ---: | ---: | ---: | ---: |
| regular | cpu | 1 | 1.62% | 1.63% | 47/64 |
| regular | cpu_spatial | 2 | -0.05% | 0.35% | 16/32 |
| regular | cpu_spatial | 4 | 0.60% | -2.99% | 34/64 |
| minimal | cpu | 1 | 2.27% | 2.27% | 21/32 |
| minimal | cpu_spatial | 4 | 3.34% | 2.98% | 21/32 |
| topology | cpu | 1 | 1.52% | 1.58% | 24/32 |
| topology | cpu_spatial | 2 | 2.52% | 1.45% | 11/16 |
| topology | cpu_spatial | 4 | -0.37% | -0.20% | 13/32 |
| connectivity | cpu | 1 | 4.51% | 4.48% | 12/16 |
| connectivity | cpu_spatial | 4 | -0.72% | -1.16% | 6/16 |
| regular | cpu_dual | 2 | 1.40% | 0.84% | 9/16 |
| regular | cpu | 2 | 0.49% | 0.50% | 8/16 |
| regular | cpu | 4 | 1.02% | 1.16% | 10/16 |

The inputs were QN and IH from 8GLV, 5CNA and 2HGR. The ordinary
calls used nm. Regular calls used Å and squared weights
`(r + 1.4)²` in Å². The reproduction commands list the inputs per
schedule. Times include internal validation, setup, any recovery,
merging, output construction and worker shutdown. Wall time includes
releasing the result. CPU time measures all process threads through
return. Both clocks exclude the input packet and independent checks.

**Limits of the CPU gain.** On 5CNA with four spatial workers, regular
calls lost 8.18% and topology lost 0.88% in the first 16 pairs each.
In a [targeted repeat](evidence/exit_repeat.jsonl) of 64 pairs each,
the losses were 0.29% and 1.72%. Across those 128 selected pairs the
loss was 1.50%. In the [generated suite](evidence/exit_clouds.jsonl)
of 12 clouds on one core, minimal calls lost 0.46% and weighted calls
lost 0.03% in 96 pairs each. Those small differences give little
evidence of a benefit outside the prepared inputs.

### Numerical checks

- Every timed CPU request compared ordered output bytes. The
  [instrumented replay](evidence/exit_visits.jsonl) also checked
  every finite step against the indexed face test. The 24 traces
  preserve the order of 25,645,211 first visits, the decisions to
  expand and the emitted cells.
- The [new boundary cases](../tests/test_geometry.py) move a fifth
  point across a tetrahedron face near both ends of the error interval.
  [Independent controls](evidence/exterior_controls.jsonl) reproduced
  all 720 generated triangulations, eight prepared cases and six larger
  controls. [Tie events and topology](evidence/exit_ties.jsonl) matched
  the parent for both key policies on 77 TopoMT fixtures.
- 45 Rust tests and 379 Python tests passed, including the optional
  CGAL and Geogram checks. The benchmark tables against other libraries
  keep the versions actually measured.

## CUDA neighbor probes

The [wide constructor](hints_results.md) prepares eight approximate
nearest-site candidates in advance. Their current incident cells
are resolved at insertion time. The first probe used one lane per
candidate. If none hit a conflict the block searched the nearest
vertex's incident cells, then scanned the remaining cells if necessary.

The [new variant](../benchmarks/device/local.cuh) uses four lanes
per candidate. One tests the incident cell. Each other lane follows
one reciprocal link across a face containing the candidate vertex.
Eight groups fill a warp. The lanes first check whether the cached
cell is still live and incident to the vertex. A mark prevents
multiple lanes from evaluating the same cell twice. Orientation and
power predicates still decide conflicts, the exhaustive search
remains available, and unresolved frames go to the strict CPU path.

This trades additional visits for a larger initial search in parallel.
For example, the ordinary QN batch visited 3,916,294 live cells
instead of 3,058,208. The audit counted the same conflicting cells.
The timer covers complete requests, so the gain cannot be assigned
to one kernel phase alone.

### Matched elapsed times

Times in ms are independent medians. Paired savings compare the
eight-hint GPU baseline (H8) to its neighbor variant (N8).
They can have a different sign from a ratio of the separate medians,
as in weighted QN double. Inspect the [raw CUDA samples](evidence/resident_neighbors.jsonl)
for variability. Each row has six alternating pairs.

| Input | Frames × sites | Mesh | Arithmetic | CPU ms | H8 ms | N8 ms | GPU saving | N8 wins |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA | 16 × 512 | Plain | double | 9.50 | 14.06 | 12.38 | 12.06% | 6/6 |
| 5CNA | 16 × 512 | Plain | mixed | 9.50 | 10.28 | 9.34 | 9.18% | 6/6 |
| 5CNA | 16 × 512 | Weighted | double | 8.84 | 14.08 | 12.42 | 11.97% | 6/6 |
| 5CNA | 16 × 512 | Weighted | mixed | 8.84 | 10.25 | 9.49 | 8.28% | 6/6 |
| 5CNA | 32 × 2,048 | Plain | double | 69.04 | 93.21 | 85.98 | 9.58% | 5/6 |
| 5CNA | 32 × 2,048 | Plain | mixed | 69.04 | 61.17 | 55.93 | 8.66% | 6/6 |
| 5CNA | 32 × 2,048 | Weighted | double | 77.13 | 81.07 | 74.25 | 9.30% | 6/6 |
| 5CNA | 32 × 2,048 | Weighted | mixed | 77.13 | 62.24 | 63.41 | 7.08% | 5/6 |
| QN | 32 × 2,048 | Plain | double | 95.70 | 80.49 | 71.98 | 10.37% | 6/6 |
| QN | 32 × 2,048 | Plain | mixed | 95.70 | 64.86 | 60.72 | 6.90% | 6/6 |
| QN | 32 × 2,048 | Weighted | double | 86.98 | 81.20 | 82.36 | 10.05% | 5/6 |
| QN | 32 × 2,048 | Weighted | mixed | 86.98 | 86.01 | 81.54 | 5.01% | 6/6 |
| 5CNA | 1 × 7,232 | Plain | double | 24.35 | 174.15 | 150.20 | 13.28% | 6/6 |
| 5CNA | 1 × 7,232 | Plain | mixed | 24.35 | 116.91 | 104.19 | 10.52% | 6/6 |
| 5CNA | 1 × 7,232 | Weighted | double | 29.17 | 172.18 | 150.08 | 13.13% | 6/6 |
| 5CNA | 1 × 7,232 | Weighted | mixed | 29.17 | 117.78 | 103.47 | 11.59% | 6/6 |

The [native CPU control](evidence/resident_neighbors_cpu.jsonl) uses
the new CPU implementation. Its best median came from four independent
workers on each batch and one worker on the single mesh. The native
control rotates schedules, includes worker setup, builds cell and
hidden-site arrays and joins workers. It excludes Python orchestration,
serialization and checking. The single-mesh comparison only uses
the one-core constructor. The whole 5CNA case includes all 7,232
sites in the reproducible random order of the molecular batch driver.
The other inputs are independent subsets, without temporal coherence.

GPU times include host preparation, allocation, copies, candidate
generation, construction, compaction, synchronization, materialization,
any strict recovery and device release. They exclude CUDA startup,
external validation and diagnostic kernels. The controller used one
CPU core. The programs ran on a shared host with bounded CPU affinity.
Some checks and builds ran on separate cores during the studies.
Treat small differences with caution.

### Precision and recovery

Each GPU route ran both metrics on binary32 and binary64 inputs.
Double and mixed arithmetic completed all 162 frames per input
precision on the GPU. The [driver](../benchmarks/device/probe_neighbors.py)
also checked single arithmetic on the binary32 inputs. All 162 of
those frames needed strict CPU recovery on each route. The GPU table
uses binary64 inputs only. Mixed here refers to arithmetic precision.

Each input was checked against strict Rust construction and an
independent Qhull reference. The driver verifies positive orientation,
canonical cells, hidden IDs and every frame boundary. It compares
uninterrupted construction with launches cut at 128 insertions.
Audit kernels check all insertions through 2,048 sites, then every
256th insertion and the last. The two routes must agree on conflicts,
active cells, hidden insertions and the number of inspected searches
for double and mixed. Test counts can differ between routes.

[Small controls](evidence/resident_neighbors_controls.jsonl) cover
exact signs, duplicate sites, ties, capacity, hidden vertices and
recovery. [Repeating them](evidence/resident_neighbors_replay.jsonl)
with the new Rust receiver gave identical decisions. Compute Sanitizer
reported no memory or synchronization errors and no shared memory
hazards on two 21-site weighted meshes in all three precisions.
The sanitizer scope excludes the large batches.

## Reproduction

Use Bash in the root of this revision. The recorded setup used
Linux x86-64, Rust 1.100.0, Python 3.14.10, NumPy 2.5.5 and SciPy
1.18.1. Read the tables on CPU with T-Rux and the test dependencies.

```bash
e=devguide/evidence
sha256sum --quiet -c "$e/search.sha256"
python benchmarks/cofactors.py "$e"/exit_{a,b}.jsonl
python benchmarks/cofactors.py "$e/exit_repeat.jsonl"
for k in guess screen; do
    python benchmarks/cofactors.py "$e/exit_${k}_pilot.jsonl"
done
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python benchmarks/paired_clouds.py \
    --report "$e/exit_clouds.jsonl"
python -m benchmarks.device.probe_neighbors \
    --report "$e/resident_neighbors.jsonl" --host "$e/resident_neighbors_cpu.jsonl"
```

The parent is [2f2a7dd](https://git.uibcdf.org/MolI/trux/src/commit/2f2a7dde12ce6845372ea91eebd2d5531accb081).
The extension digests begin with `ffe8ebfe` for the parent, `c9acba23`
for the speculative pilot and `fd54ea34` for the selected build. Full
hashes are in the records. Each source and receiver used its own build
directory. To collect new measurements, use available physical cores
and apply local resource guards. The example gives the measured core sets.

### CPU builds and paired runs

```bash
set -eu -o pipefail
work=$(mktemp -d)
prior=2f2a7dde12ce6845372ea91eebd2d5531accb081
export CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
mkdir "$work/original" "$work/stage"
git archive "$prior" | tar -x -C "$work/original"
cp -R Cargo.toml Cargo.lock src python "$work/stage/"
build_variant() (
    cd "$work/$1"
    export CARGO_TARGET_DIR="$work/$1-target"
    lib="$work/$1-lib/trux"
    mkdir -p "$lib"
    sha256sum Cargo.toml Cargo.lock src/*.rs python/trux/*.py
    nice -n 10 taskset -c 10,11 cargo build --offline --release --features python --locked
    cp "$(find "$CARGO_TARGET_DIR" -type f -path '*/release/libt_rux.so')" "$lib/_native.so"
    cp python/trux/*.py "$lib/"
    sha256sum "$lib/"*
)
build_variant original
build_variant stage
export PYTHONPATH="$work/stage-lib:$PWD"
cp -R "$work/original" "$work/guess"
patch -p1 -d "$work/guess" < devguide/evidence/exit_guess.patch
build_variant guess
shared=/fast_data_2/MolI/opencastp/local_data
ih=$shared/columnar-natural-recovery-2026-12-07/8glv-IH-input.npz
hgr=$shared/whole-analysis-restored-2026-12-03/inputs/2hgr-input.npz
qn=$shared/columnar-natural-recovery-2026-12-07/8glv-QN-input.npz
cna=$shared/whole-analysis-restored-2026-12-03/inputs/5cna-input.npz
bench() {
    local name=$1 cores=$2 packet=$3 rounds=$4
    shift 4
    nice -n 10 taskset -c "$cores" python benchmarks/regions.py "$packet" \
        --baseline "$work/original-lib/trux" --identical --rounds "$rounds" \
        "$@" >> "$work/$name.jsonl"
}
bench a 10-13 "$qn" 8 --profiles regular --threads 1 2 4
bench a 10-13 "$ih" 8 --profiles minimal regular --threads 1 4
bench a 10-13 "$cna" 8 --profiles regular topology --threads 1 2 4
bench a 10-13 "$hgr" 8 --profiles regular --threads 1 4
bench a 10-13 "$qn" 8 --profiles minimal connectivity topology --threads 1 4
bench a 10-13 "$qn" 8 --profiles regular --threads 2 --execution cpu_dual
bench a 10-13 "$qn" 8 --profiles regular --threads 2 4 --execution cpu
bench b 16-19 "$qn" 8 --profiles regular --threads 4 2 --execution cpu
bench b 16-19 "$qn" 8 --profiles regular --threads 2 --execution cpu_dual
bench b 16-19 "$qn" 8 --profiles topology connectivity minimal --threads 4 1
bench b 16-19 "$hgr" 8 --profiles regular --threads 4 1
bench b 16-19 "$cna" 8 --profiles topology regular --threads 4 2 1
bench b 16-19 "$ih" 8 --profiles regular minimal --threads 4 1
bench b 16-19 "$qn" 8 --profiles regular --threads 4 2 1
for cores in 10-13 16-19; do
    bench repeat "$cores" "$cna" 32 --profiles regular topology --threads 4
done
nice -n 10 taskset -c 12 python benchmarks/paired_clouds.py \
    --baseline "$work/original-lib/trux" --rounds 8 > "$work/clouds.jsonl"
```

Run the [trace and control commands](exterior_results.md#reproduction)
with these same `original` and `stage` directories. For both pilots
use the [outlier generation block](orientation_results.md#reproduction)
and then run the following in the same shell.

```bash
for k in guess stage; do
    export PYTHONPATH="$work/$k-lib:$PWD"
    bench "$k" 10-13 "$qn" 8 --profiles regular minimal --threads 1 4
    bench "$k" 10-13 "$cna" 8 --profiles regular topology --threads 1 4
    bench "$k-stress" 10-13 "$work/outlier.npz" 24 \
        --profiles regular connectivity --threads 1
done
PYTHONPATH=benchmarks python - "$work"/*-stress.jsonl <<'PY'
import json, sys
from cofactors import samples, summary
for path in sys.argv[1:]:
    with open(path) as stream:
        for row in map(json.loads, stream):
            print(path, row['profile'], summary(list(samples(row))))
PY
```

### CUDA and matched CPU batches

Use the [native Rust control build](resident_results.md#reproduction)
from this revision through the creation of `$work/control`. The new
host reference uses the selected CPU code, with a distinct target and
no Python features. The recorded CUDA configuration used CUDA 12.9,
GCC 11.4 and the MolI development sysroot. Select a single available
GPU by full UUID, recheck load and reservations before each job and
run each shape separately.

```bash
mkdir "$work/cuda"
for name in h8 n8 audit_h8 audit_n8; do
    mode=${name#audit_}
    defs=(-DTRX_EXTENDED -DTRX_LOCAL -DTRX_STAR -DTRX_WIDE -DTRX_HINTS="${mode:1}")
    if [[ "$name" == audit_* ]]; then defs+=(-DTRX_AUDIT); fi
    if [[ "$mode" == n* ]]; then defs+=(-DTRX_NEIGHBORS); fi
    /usr/local/cuda-12.9/bin/nvcc -std=c++17 "${defs[@]}" \
        -ccbin /opt/apps/gcc/11.4.0/bin/g++ \
        -Xcompiler "--sysroot=$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot" \
        -Xcompiler -fPIC -shared -arch=sm_75 -O3 --fmad=false --ftz=false \
        "$PWD/benchmarks/device/resident.cu" -o "$work/cuda/$name.so"
    sha256sum "$work/cuda/$name.so"
done
probe() {
    nice -n 10 taskset -c "$1" python -m benchmarks.device.probe_neighbors "${@:2}"
}
export PYTHONPATH="$work/original-lib:$PWD"
: "${CUDA_VISIBLE_DEVICES:?select one available GPU by full UUID}"
probe 14 --directory "$work/cuda" > "$work/recovery.jsonl"
for spec in "$cna 16 512" "$qn 32 2048" "$cna 1 7232" "$cna 32 2048"; do
    read -r packet batch n <<< "$spec"
    probe 14 --directory "$work/cuda" --input "$packet" \
        --batch "$batch" --sites "$n" >> "$work/gpu.jsonl"
done
export PYTHONPATH="$work/stage-lib:$PWD"
for spec in "$cna 16 512" "$cna 32 2048" "$qn 32 2048" "$cna 1 7232"; do
    read -r packet batch n <<< "$spec"
    probe 10-13 --control "$work/control" --input "$packet" \
        --batch "$batch" --sites "$n" >> "$work/host.jsonl"
done
probe 14 --directory "$work/cuda" > "$work/replay.jsonl"
probe 14 --report "$work/gpu.jsonl" --host "$work/host.jsonl"
```

To exercise the short sanitizer controls, prefix
`python -m benchmarks.device.probe_neighbors --directory "$work/cuda" --smoke`
with `compute-sanitizer --error-exitcode 97 --tool memcheck` and repeat
with `synccheck` and `racecheck`. The original smoke run used the parent
receiver. The final smoke also passed with the selected CPU build.
Retire temporary builds, packet copies and caches after verification.
