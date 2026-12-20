# Device experiments

The [resident constructor](../../devguide/resident_results.md) builds
independent small meshes directly on CUDA and compares them with one,
two and four CPU workers. Its entry points are private benchmarks.
See [conservative exclusion and grouping](../../devguide/exclusion_results.md)
for the optional scan variants and their independent checks.
The [spatial scan comparison](../../devguide/slabs_results.md) adds
cell tags and two indices with an optional 1,023-site experiment.
The [local search comparison](../../devguide/local_results.md)
maintains face links and tests a search through cells incident to
the nearest vertex before falling back to a full scan.
The [wide constructor comparison](../../devguide/hints_results.md) tests
a separate CUDA pass for candidate sites and covers all sites in each
of two prepared inputs.
The [neighbor probes](../../devguide/search_results.md#cuda-neighbor-probes)
use a warp to test eight candidate cells and three neighbors of each.
The [single-mesh study](../../devguide/whole_results.md) combines these
probes with packed candidate positions and fixed assignments for checks
between concurrent insertions. It compares six CPU schedules.
The [insertion schedule study](../../devguide/elect_results.md) uses the
conflict graph of pending proposals to reduce retries in early rounds.
The [cross-check study](../../devguide/ridge_results.md) uses the signs
at insertion boundaries to certify other winners. It includes an integer
replay and a separate direct CUDA audit.
The [larger grid study](../../devguide/late_results.md) keeps the
64-block election and tests up to 128 concurrent insertions after
site 4,096. It records the extra device storage per resident frame.
The [block-local marks study](../../devguide/block_results.md) uses
the same 8 KiB of shared memory for visits and subsequent face pairing.
It measures device allocation and tests full scans and table saturation.
The [wider grid study](../../devguide/span_results.md) tests a second
group of 128 blocks after 8,192 sites. It also probes the neighbors
just beyond a vertex star before falling back to a full scan.
The [chunk study](../../devguide/chunk_results.md) divides a device
block budget between active frames. It compares update latency with
throughput over moving synthetic sequences and includes short groups.
The [trajectory experiment](../../devguide/stream_results.md) measures
concurrent insertions into one mesh and fixed-weight sessions for
live updates or variable chunks. Run the private controls before timing.
The [combined experiment](../../devguide/grid_results.md) runs multiple
meshes in a cooperative grid and compares synchronous updates with
one or two pinned buffers.
The [hybrid trial](../../devguide/hybrid_results.md) assigns disjoint
frames to host workers and the device, with a shared weight vector.
The [adaptive session](../../devguide/balance_results.md) can also
assign an entire chunk to the GPU. It records the actual CPU and GPU
frame counts for each call.
The [continuous run](../../devguide/sustain_results.md) delays the
first CPU probe and verifies every output after ten calls and close.

The [combined session study](../../devguide/collect_results.md) uses
the wider grid with both individual updates and hybrid chunks.
Pass a `Collector` from [collect.py](collect.py) with the optional
`collect=` argument to use the combined copy and index check. The
existing NumPy route remains the default. Both return independent
arrays that survive the next submission and session close.

Compile with `-DTRX_PACK_ONE` to use multiple blocks to compact a
single active frame. Cell rows may arrive in a different order.
The [single-frame study](../../devguide/live_results.md) checks every
mesh and separates direct update latency from pinned staging, session
costs and CUDA event timings. Larger batches retain the existing copy.

With the same configuration, `-DTRX_EARLY_READ` reads each cell
after checking its index and before looking up its visit status.
The [insertion study](../../devguide/fetch_results.md) compares
identical inputs and memory budgets. For synchronous updates alone,
[measure the cost](../../devguide/fetch_results.md#session-capacity)
of reserving pinned slots and unused frame capacity separately.

For individual updates, choose the frame capacity deliberately and use
`buffers=0`. With a positive depth, `defer_buffers=True` postpones
transfer slot reservation to the first pipelined chunk. Set the option
at session creation for CUDA or the fixed hybrid session. The first
chunk pays that cost. Consult the [capacity results](../../devguide/capacity_results.md)
before choosing a policy.

The [optional Rust planner](../../devguide/planner_results.md)
computes the same spatial map. Load `NativePlan(directory / "planner.so")`
from `benchmarks.device.scatter` once per process. Pass the result
of calling it on a contiguous XYZ seed to `Session(site_order=...)`.
Keep the seed stable through the call. The CPU extension and CUDA
libraries are unchanged. Replay the measurements with
`python -m benchmarks.device.planner_report`.

For the [spatial insertion experiment](../../devguide/scatter_results.md),
build the map once with `benchmarks.device.scatter.plan(seed)` and
pass it as `site_order` to the private `Session` constructor. The
caller supplies positions and weights in the original order. Keep
that order and the weights fixed until close. Omitting the argument
uses the existing CUDA entry point. Run
`python -m benchmarks.device.scatter_report` for the comparisons.

The [dispatch experiment](../../devguide/split_results.md) adds
`-DTRX_SPLIT_FINISH` to the deferred completion build. Selection
uses the frame count of each submission, including a final group
of one. Run `python -m benchmarks.device.split_report` to replay
the timings, wave instruction digests and sampled launch sequence.
Only the separate launch trace needs CUPTI.

The [batch completion experiment](../../devguide/finish_results.md)
adds `-DTRX_DEFER_FINISH` to the round vote build. This changes
multi-row synchronization for double and mixed arithmetic.
`python -m benchmarks.device.finish_report` replays ordered streams,
individual calls and failures across entire or partial batches.

The [placement experiment](../../devguide/placement_results.md)
uses `group_bench --placement one`, `--placement two` or
`--placement steady` with four physical cores on Linux. Run
`python -m benchmarks.device.placement_report` to check both masks,
the work split, ordered geometry and collection times.

The [CPU round comparison](../../devguide/rounds_results.md)
uses `group_bench --rounds constant` or `--rounds limits`.
`host_lag_ns` counts geometry time left after device service.
`join_ns` includes collection of the ordered results. Run
`python -m benchmarks.device.rounds_report` to verify the archive.

The [worker startup comparison](../../devguide/overlap_results.md)
uses `group_bench --overlap pool` or `--overlap share`.
`OverlapSession` gives workers a short wait to start together.
It measures the common interval of their input checks. Use
`python -m benchmarks.device.overlap_report` to replay the archive
or add `--directory` with the new timing, control and reference files.

The [automatic scheduling comparison](../../devguide/adaptive_results.md)
selects `group_bench --adaptive pool` for a change to the executor
and `--adaptive share` for workers sharing physical cores on Linux.
`AdaptiveSession` receives an initial worker maximum and estimates
concurrent service from its validation jobs. Replay with
`python -m benchmarks.device.adaptive_report`. Use `--directory`
with the files from a new run to check those measurements separately.

The [fixed-size comparison](../../devguide/steady_results.md) uses
`group_bench --steady repeat` for constant host capacity and
`--steady budget` for an explicit change in the available workers.
`SteadySession.set_workers(count)` changes a live session between
calls. Set a limit from one through the original number of CPU
workers. A separate host core still serves the GPU. Replay with
`python -m benchmarks.device.steady_report`.

The [calibration comparison](../../devguide/rate_results.md) selects
`group_bench --rate long` or `--rate variable` with one group size.
`RateSession` can start with two CPU rounds on long chunks. It
replaces the cold measurement after the next successful CPU sample.
Run `python -m benchmarks.device.rate_report` to check the recordings
and reproduce both tables without a GPU.

The [worker comparison](../../devguide/worker_results.md) uses
`group_bench --policies` with one group size. It compares GPU-only
service, three CPU frames per chunk, `SustainedSession` and
`WorkerSession`. Replay the recordings without CUDA using
`python -m benchmarks.device.worker_report`.

The [transfer experiment](../../devguide/transfer_results.md)
adds `compact=True` to private sessions with one or two pinned slots.
Only finite vertex IDs in the result slots use 16 bits. The receiver
checks their range and widens them to owned `int32` arrays.
Use `python -m benchmarks.device.transfer_report` for offline replay
and the [build instructions](../../devguide/transfer_results.md#reproduction)
for the paired GPU and fixed hybrid runs.

The [cooperative round study](../../devguide/round_results.md)
tests `TRX_ROUND_VOTE` with the wide constructor and ridge checks.
Use `python -m benchmarks.device.round_report` to compare single-frame
latency, full sessions and interleaved GPU and hybrid chunks offline.
The [reproduction steps](../../devguide/round_results.md#reproduction)
include single-row and multi-row runs under Compute Sanitizer.

## Replaying power predicates

These standalone tests exercise one ordinary and weighted predicate on
recorded queries. See [the first device measurements](../../devguide/device_results.md)
and [the precision comparison](../../devguide/precision_results.md)
for timing boundaries, hardware and limitations. Nothing under this
directory is linked into the T-Rux extension.

See [construction and face checks](construction.md) for the
follow-up on full mesh requests. The [weighted certificate benchmark](certificate.md)
includes a CPU-only comparison and a hybrid comparison on changing meshes.

The [precision matrix](../../devguide/mode_results.md) also tests a
standalone CUDA binary32 filter on packets with their own exact signs.
The [OpenCL matrix](../../devguide/opencl_results.md#reproduction) tests
all three precisions and a diagnostic first pass on the same controls.
The full constructor still accepts binary64 arrays.

## CPU trace

Start from the repository root. Use a new scratch directory outside the
checkout on little-endian Linux. The locked Rust sources must be available
offline. Set CPU affinity according to local authorization. The pinned
CPU numbers below describe the reference run.

```bash
set -eu
work=$(mktemp -d)
export CARGO_INCREMENTAL=0 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
sha256sum --quiet -c devguide/evidence/hybrid.sha256
python -m pytest --receptor=llm -o cache_dir="$work/pytest" benchmarks/device
mkdir "$work/capture"
cp -R Cargo.toml Cargo.lock src "$work/capture/"
cp benchmarks/device/probe.rs "$work/capture/src/probe.rs"
(
    cd "$work/capture"
    sed -i '/^        self.filters.power(\[q, a, b, c, d\])$/i\        crate::predicates::probe::record([a, b, c, d, q]);' src/mesh.rs
    test "$(grep -c 'probe::record' src/mesh.rs)" = 1
    printf '\n#[path = "probe.rs"]\npub(crate) mod probe;\n' >>src/predicates.rs
    export CARGO_TARGET_DIR="$work/capture-target"
    sha256sum src/{mesh,predicates,probe}.rs
    nice -n 10 taskset -c 12 cargo test --offline --release --lib --locked --no-run -j1
)
bin=$(find "$work/capture-target" -type f -executable -name 't_rux-*')
sha256sum "$bin"
shared=/fast_data_2/MolI/opencastp/local_data
qn="$shared/columnar-natural-recovery-2026-12-07/8glv-QN-input.npz"
cna="$shared/whole-analysis-restored-2026-12-03/inputs/5cna-input.npz"
nice -n 10 taskset -c 10,11,12,13 env RAYON_NUM_THREADS=4 \
    python benchmarks/device/packets.py "$bin" "$work" --qn "$qn" --cna "$cna" >"$work/cpu.jsonl"
```

The probe records the cell vertices first and the query last for comparison
with historical packets. The constructor now evaluates the equivalent even
permutation with the query first. This replay measures the recorded order.

Omit both packet arguments to generate only the two synthetic traces.
The local molecular packets belong to OpenCASTp. The [generator](packets.py)
checks their content and the CPU cells against the
[frozen controls](../../devguide/evidence/controls.jsonl).
The [probe](probe.rs) captures queries from the serial build only.
It records five zero-based indices per query in encounter order. Each
trace stores three little-endian u32 values (site count, query count,
weighted flag), then four f64 values per site (x, y, z, w), five u32
indices per query and one exact sign byte per query.

For the [precision experiment](#precision-experiment), keep the CPU
trace and run the following command before the device measurements.
It rebuilds meshes with original Rust predicates and exactly widened
binary32 inputs. The rounding step explicitly changes the input geometry.

```bash
nice -n 10 taskset -c 10,11,12,13 env RAYON_NUM_THREADS=4 \
    python -m benchmarks.device.rounding "$work" "$bin" >"$work/rounding.jsonl"
```

## Device binaries

Build only the engines to be measured. For the reference machine, put
CUDA 12.9 and AdaptiveCpp 25.10 on PATH and their libraries on the
loader path. The OpenCL build uses the environment's headers and the
system loader. Adjust the compiler, sysroot, include directories and
target architecture for another machine. Retain the strict math flags.
The instrumented second build changes only how the driver batches work.

```bash
compile_replay() {
    local src=$1 out=$2
    nvcc -std=c++17 -ccbin /opt/apps/gcc/11.4.0/bin/g++ \
        -Xcompiler "--sysroot=$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot" \
        -arch=sm_75 -O3 --fmad=false --ftz=false -DTRX_CUDA -x cu \
        "$src/replay.cpp" -o "$out/cuda"
    /usr/bin/g++ -std=c++17 -O3 -ffp-contract=off -DTRX_OPENCL \
        -idirafter "$CONDA_PREFIX/include" "$src/replay.cpp" \
        -l:libOpenCL.so.1 -o "$out/opencl"
    acpp -std=c++17 -O3 -ffp-contract=off --acpp-targets=cuda:sm_75 \
        -idirafter /opt/apps/cuda/12.2.2/include -DTRX_SYCL \
        "$src/replay.cpp" -o "$out/sycl"
    sha256sum "$src/replay.cpp" "$out"/{cuda,opencl,sycl}
}
compile_replay "$PWD/benchmarks/device" "$work"
mkdir "$work/sites"
cp benchmarks/device/*.{cpp,h,hpp} "$work/sites/"
patch -d "$work/sites" -p1 <devguide/evidence/device_sites.patch
compile_replay "$work/sites" "$work/sites"
```

## Device selection and timing

Use an authorized idle GPU and check current jobs and reservations on
shared hosts. Set `CUDA_VISIBLE_DEVICES` to its full `GPU-…` UUID.
Each binary verifies that UUID. The OpenCL runner requires a device
with `CL_DEVICE_UUID_KHR`. SYCL here explicitly targets the CUDA backend.
OpenCL receives [the common predicate](power.h) at run time. The other
two binaries compile it into the program. Keep its digest fixed.
The scripts use a single GPU throughout a comparison.

```bash
export ACPP_VISIBILITY_MASK=cuda ACPP_DEBUG_LEVEL=0
: "${CUDA_VISIBLE_DEVICES:?select an idle GPU by full UUID}"
trial() {
    local run=$1 engine=$2 case=$3 cpus=$4 root="$work"
    local base="$work/$run-$engine-$case"
    if test "$run" = sites; then root="$work/sites"; fi
    local active status
    sleep 2
    active=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)
    status=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
    test -z "$active" && test "${status%,*}" -ge 4096 && test "${status#*, }" -le 20 || return 3
    nice -n 10 taskset -c "$cpus" prlimit --core=0 -- "$root/$engine" \
        "$work/$case.trace" "$PWD/benchmarks/device/power.h" "$base.raw" >"$base.json"
}
for case in stress-plain stress-weighted; do
    for engine in cuda opencl sycl; do trial first "$engine" "$case" 12; done
done
for run in first repeat two twice; do
    cpus=12
    if [[ $run == two || $run == twice ]]; then cpus=12,13; fi
    cases=(5CNA-plain 5CNA-weighted QN-plain QN-weighted)
    engines=(cuda opencl sycl)
    if [[ $run == repeat || $run == twice ]]; then
        cases=(QN-weighted QN-plain 5CNA-weighted 5CNA-plain)
        engines=(sycl opencl cuda)
    fi
    for case in "${cases[@]}"; do
        for engine in "${engines[@]}"; do trial "$run" "$engine" "$case" "$cpus"; done
    done
done
for case in 5CNA-weighted QN-weighted; do
    for engine in cuda opencl sycl; do trial sites "$engine" "$case" 12,13; done
done
python benchmarks/device/verify.py "$work" --full >"$work/gpu.jsonl"
python benchmarks/device/verify.py "$work" --sites >"$work/grouped.jsonl"
```

For synthetic traces only, stop after the first loop and run
`python benchmarks/device/verify.py "$work"`. Add `--engines opencl` to
verify a run made only with that binary. A busy check stops the example.
Resume pending trials only when the device is free. The reference runs
also used local resource monitoring and allowed GPU utilization to settle
between processes. The optional `.monitor.json` beside a raw file stores
`status` and a `peak` pair (RSS in KiB and thread count).

The [verifier](verify.py) recomputes independent integer determinants for
the synthetic queries, a molecular sample and every unresolved decision.
Keep the summaries and the source and binary hashes. Remove disposable
workspaces after checking the records.

## Precision experiment

Use the CPU, rounding and device-selection steps above. Define `trial`
as shown above and use a separate fresh workspace for this series.
The following replaces the device loops. Use the same `opencl` build
as above for the optional FP64 OpenCL regression. The `probe` binary
only measures which queries pass the first filter. The `mixed` binary
also retries unresolved decisions in FP64 inside the same CUDA kernel.

```bash
for engine in cuda mixed probe; do
    flags=()
    if test "$engine" != cuda; then flags+=("-DTRX_${engine^^}"); fi
    nvcc -std=c++17 -ccbin /opt/apps/gcc/11.4.0/bin/g++ \
        -Xcompiler "--sysroot=$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot" \
        -arch=sm_75 -O3 --fmad=false --ftz=false -DTRX_CUDA "${flags[@]}" \
        -x cu "$PWD/benchmarks/device/replay.cpp" -o "$work/$engine"
    sha256sum "$work/$engine"
done
for case in stress-plain stress-weighted 5CNA-plain 5CNA-weighted QN-plain QN-weighted; do
    for engine in cuda mixed probe; do trial first "$engine" "$case" 12; done
done
for case in QN-weighted QN-plain 5CNA-weighted 5CNA-plain; do
    for engine in mixed cuda; do trial repeat "$engine" "$case" 12; done
done
python benchmarks/device/verify.py "$work" --precision >"$work/precision.jsonl"
```

To run only the synthetic controls, omit the molecular cases and second
loop. The optional OpenCL control uses `trial first opencl "$case" 12` for
each available trace and `verify.py "$work" --engines opencl`.
