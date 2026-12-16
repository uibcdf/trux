# Resident construction of independent tetrahedral meshes

16 December 2026 · Ixtlilton · GeForce RTX 2080 Ti · CUDA 12.9

**Use the CPU for an isolated small mesh.** For a warm batch of 128
independent 128-site meshes from 5CNA, mixed CUDA took 12.61 ms plain
and 11.71 ms weighted, saving 30.9% and 27.3% against the fastest CPU
medians. QN gains at that size were only 0.3% and 7.5%. QN batches of
64 larger meshes were faster on CPU. The first CUDA request in each
fresh process took 414–448 ms. Keep the public routes unchanged.

## Scope

The [CUDA experiment](../benchmarks/device/resident.cu) builds ordinary
and regular tetrahedra directly from coordinates and optional power
weights. One block owns one independent mesh. Insertion order within a
mesh is serial. Threads classify live cells in parallel, match opposite
faces of removed cells in a shared hash table and cone the exposed
boundary to the new site. Four exterior cells around the seed represent
infinity. A weighted insertion can be hidden or hide older sites.

Each request uploads the points once. The mesh and insertion state stay
on the device across launches. The host reads a small directory and the
packed finite cells at completion. The [driver](../benchmarks/device/resident.py)
returns oriented tetrahedra and sorted hidden indices in frame order.
Cell order and orientation-preserving vertex permutations can differ.
The experiment covers the explicit outputs `simplices` and `hidden`.
There is no adjacency, topology table, locator or concurrent editing of
one mesh. Public `gpu` and `hybrid` execution remain unavailable.

Bounds are 1–256 frames with a common 4–512 sites, 96 cells per cavity
and 12 slots per site including exterior cells and tombstones. Each
insertion scans the current mesh. This cost grows roughly quadratically
when the mesh grows linearly. A future larger-mesh design should first
reduce the number of cells examined per insertion. Dividing a molecule
into independent submeshes would lose cross-boundary tetrahedra.

## Arithmetic and recovery

- Double uses FP64 for orientation and power. Mixed keeps FP64 input and
  orientation, subtracts in double and tries the power test in FP32.
  Uncertain power decisions retry in FP64 on device. Both use the
  query-first order in [power.h](../benchmarks/device/power.h).
- Single requires FP32 coordinates and weights. It uses FP32 throughout
  the device filters. All comparisons for these inputs use their exact
  represented values, widened to FP64 for CPU and wide device controls.
  Rounding is an explicit experiment outside the measured request.
- A flat or uncertain side, unresolved power test, duplicate or capacity
  limit discards the entire affected mesh. The strict Rust constructor
  rebuilds it from the original values, including its integer recovery
  and tie errors. A CUDA error fails the run. The device checks also
  reject invalid cavity states. No CPU worker builds in parallel with CUDA.
- Each frame records a bit mask. Bit values 1, 2, 4, 8 and 16 indicate
  orientation, power, capacity, inconsistent topology and coincidence.
  A failed frame emits zero cells. Its scratch size counts only fully
  completed launches and can vary with the insertion step. The controls
  check failure reasons, retry counts, returned cells and strict errors
  for both launch patterns. No topology failures were observed.

### Correctness

For both precisions of input, all 32 configurations agreed with T-Rux
and SciPy Qhull on the same values. The ordinary control uses Delaunay
and the weighted control extracts the lower facets of the lifted hull.
Every timed run and warm-up checked the full finite cell set, positive
orientation, hidden indices and frame order outside the timer. Double
and mixed completed all measured meshes on device, in one launch and
in groups of 16 insertions. Single completed **45 of 1,284** on device
per pass. All other single meshes required host reconstruction. None
of the sampled molecular subsets had hidden sites.

[Small controls](evidence/resident_controls.jsonl) exercise both metrics,
three modes and one or all insertions per launch. They include flat seeds,
coplanar hull points, coincident sites, exact ties, near ties, forced
capacity limits and both ways to hide a site. Of 924 attempts, 402
completed on device, 378 recovered in Rust and 144 matched a strict
rejection. The [checker](../benchmarks/device/resident_controls.py)
evaluated 1,605 exact integer orientations and 4,803 independent five-row
lifted determinants on successful reference outputs before comparing
the device results. Compute Sanitizer 2023.2.2 reported zero memory or
synchronization errors and zero shared-memory hazards on those controls.
These checks do not establish a general error bound for the FP32 filters.

Explicit input rounding changed **four** meshes across three of the
16 matched configurations. [Exact witnesses](evidence/resident_rounding.jsonl)
account for all nine lost and twelve gained tetrahedra. Twenty have an
opposite lifted sign and one flips orientation. Forward witnesses start
from a binary64 cell and reverse witnesses start from a binary32 cell.
The [witness checker](../benchmarks/device/resident_rounding.py) uses
local zero-based indices and checks the original geometry digests.

## Complete batch timings

Milliseconds for original binary64 values, 128 threads per block and
16 insertions per launch. The last column counts individual power
decisions retried in double on the GPU in a mixed request. Smaller is
faster in the four time columns.

| Source | Geometry | Frames × sites | 1 CPU | Best CPU | CUDA double | CUDA mixed | Retries |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA | Plain | 1 × 128 | 0.44 | 0.44 | 6.66 | 4.43 | 39 |
| 5CNA | Plain | 128 × 32 | 9.59 | 2.58 | 4.25 | 3.99 | 273 |
| 5CNA | Plain | 128 × 128 | 43.06 | 18.26 | 16.65 | 12.61 | 6,444 |
| 5CNA | Plain | 64 × 512 | 101.53 | 53.01 | 80.23 | 51.28 | 291,439 |
| 5CNA | Weighted | 1 × 128 | 0.43 | 0.43 | 6.63 | 4.47 | 39 |
| 5CNA | Weighted | 128 × 32 | 8.16 | 2.76 | 3.74 | 3.50 | 255 |
| 5CNA | Weighted | 128 × 128 | 43.13 | 16.10 | 15.90 | 11.71 | 6,387 |
| 5CNA | Weighted | 64 × 512 | 104.25 | 52.86 | 79.42 | 51.31 | 291,333 |
| QN | Plain | 1 × 128 | 0.43 | 0.43 | 6.49 | 5.82 | 1,959 |
| QN | Plain | 128 × 32 | 8.34 | 2.79 | 3.93 | 3.98 | 3,530 |
| QN | Plain | 128 × 128 | 46.12 | 15.20 | 16.08 | 15.16 | 225,654 |
| QN | Plain | 64 × 512 | 102.26 | 55.26 | 78.79 | 82.10 | 6,527,970 |
| QN | Weighted | 1 × 128 | 0.45 | 0.45 | 6.45 | 5.81 | 1,921 |
| QN | Weighted | 128 × 32 | 8.04 | 2.83 | 3.93 | 3.60 | 3,528 |
| QN | Weighted | 128 × 128 | 45.09 | 16.39 | 15.74 | 15.16 | 225,676 |
| QN | Weighted | 64 × 512 | 104.83 | 54.57 | 78.56 | 82.48 | 6,527,896 |

Each CPU column takes the smaller median of five warm requests on
[cores 10–13](evidence/resident_cpu.jsonl) and [cores 16–19](evidence/resident_again.jsonl).
Best CPU also selects the lowest time across one, two and four workers
for multiple frames. The [Rust control](../benchmarks/device/resident_cpu.rs)
partitions frames across scoped threads using the serial constructor.
It includes thread setup, result materialization and joining. It checks
every row and hidden index against the Python extension after timing.
A single frame uses one CPU. CPU inputs are already contiguous FP64 and
results are native vectors. No Python scheduling cost is charged to Rust.

[CUDA series](evidence/resident_gpu.jsonl) use one host core, one warm-up
and five measured requests in rotating order. They include input checks,
packing, device selection, allocation, transfers, construction, compaction,
synchronization, device memory release, output arrays, hidden indices and
any host reconstruction. `submit_ns` stops before host unpacking.
The first double request for the single-frame FP64 case includes CUDA
context initialization. Process startup, imports, loading the shared
library, reference work and process exit are outside the timers. Each
process reuses its context. The CPU and GPU series ran separately on a
shared machine. Small differences are inconclusive.

In a [paired comparison](evidence/resident_blocks.jsonl) changing only
the insertion width to 512 threads saved a median 2.0% across 24 ratios
of medians, from a 4.8% loss to a 3.9% saving. Six paired repetitions
reversed order each round. All meshes and retry counts agreed. Retain
128 as the reference and revisit occupancy after reducing scan work.
At 512 sites QN required over 6.5 million double retries per batch
against about 291 thousand for 5CNA. Test a tighter conservative power
filter on those workloads before choosing mixed by default.

## Reproduction

Start in a clean source tree with the [source build](evaluation.md)
loaded in `PYTHONPATH`. Use a private scratch directory `work` outside
the tree. The [manifest](evidence/resident.sha256) covers the drivers,
evidence and sources. The measured host used Python 3.14.10, NumPy
2.5.5, SciPy 1.18.1, rustc 1.100.0 and nvcc 12.9.86 with GCC 11.4.
The Rust reference used an independent target without Python features.
Use a compatible host compiler and sysroot. These Bash commands give
the settings on Ixtlilton.

```bash
sha256sum --quiet -c devguide/evidence/resident.sha256
export CARGO_TARGET_DIR="$work/control-target" CARGO_BUILD_JOBS=2
cargo build --release --locked --offline
lib=$(dirname "$(find "$CARGO_TARGET_DIR" -path '*/release/libt_rux.rlib')")
flags=()
for dir in "$lib"/build/*/*/out "$lib"/deps; do
    if test -d "$dir"; then flags+=(-L "dependency=$dir"); fi
done
rustc --edition 2024 -O "${flags[@]}" --extern t_rux="$lib/libt_rux.rlib" \
    benchmarks/device/resident_cpu.rs -o "$work/control"
mkdir "$work/wide"
cp benchmarks/device/power.h "$work/wide/"
sed '/insert<T,Mixed><<</s/batch,128/batch,512/' benchmarks/device/resident.cu \
    > "$work/wide/resident.cu"
compile_resident() {
    /usr/local/cuda-12.9/bin/nvcc -std=c++17 -ccbin /opt/apps/gcc/11.4.0/bin/g++ \
        -Xcompiler "--sysroot=$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot" \
        -Xcompiler -fPIC -shared -arch=sm_75 -O3 --fmad=false --ftz=false "$1" -o "$2"
}
compile_resident "$PWD/benchmarks/device/resident.cu" "$work/resident.so"
compile_resident "$work/wide/resident.cu" "$work/wide/resident.so"
sha256sum "$work"/{control,resident.so,wide/resident.cu,wide/resident.so}
python -c 'import trux as trx; print(trx._native.__file__,trx.provider_info())'
```

Use the OpenCASTp prepared input archives below. Draw without replacement
within a frame using NumPy seed 71832. Frames may overlap. Plain uses
coordinates in nm. Weighted uses Å and `(radii + 1.4)**2` in Å². These
random subsets do not represent whole molecules or trajectory timings.

Reserve an idle device by full UUID in `CUDA_VISIBLE_DEVICES`. Use
authorized physical cores with `four` a list for the CPU control and
`one` a single core for CUDA. Recheck availability before each process.
The reference run used device 2, host core 12 and the two four-core
sets above. Each invocation emits JSON lines. Archive outputs separately.

```bash
export CUDA_CACHE_DISABLE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
shared=/fast_data_2/MolI/opencastp/local_data
qn=$shared/columnar-natural-recovery-2026-12-07/8glv-QN-input.npz
cna=$shared/whole-analysis-restored-2026-12-03/inputs/5cna-input.npz
taskset -c "$one" python -m benchmarks.device.resident_controls "$work/resident.so"
for input in "$qn" "$cna"; do
    for opt in "" "--weighted"; do
        taskset -c "$four" python -m benchmarks.device.resident --control "$work/control" $opt "$input"
        taskset -c "$one" python -m benchmarks.device.resident --library "$work/resident.so" $opt "$input"
    done
    taskset -c "$one" python -m benchmarks.device.resident_blocks \
        "$work/resident.so" "$work/wide/resident.so" "$input"
done
for tool in memcheck synccheck racecheck; do
    taskset -c "$one" compute-sanitizer --tool "$tool" --error-exitcode 97 \
        python -m benchmarks.device.resident_controls "$work/resident.so"
done
```

Review the checked-in series offline with the following commands.

```bash
python -m benchmarks.device.resident_report
python -m benchmarks.device.resident_rounding "$qn" "$cna" | cmp - devguide/evidence/resident_rounding.jsonl
python -m pytest --receptor=llm -o cache_dir="$work/pytest" tests benchmarks
```

The [process records](evidence/resident_resources.jsonl) show wall time
in seconds and peak sampled family RSS in KiB and thread count. Each
process ran at reduced priority with CPU affinity, a time limit and a
host memory and pressure monitor. Maximum sampled RSS was 495,072 KiB
under racecheck. The largest measured batch allocates about 13 MiB
of device buffers, excluding the CUDA context and tooling. No other
GPU was used. Retire the disposable binaries and targets after review.
