# CPU and GPU construction on disjoint trajectory frames

16 December 2026 · Ixtlilton · private development work targeting `0.1.0`

## Decision

Keep the fixed split as an explicit experiment. The GPU alone had the
lowest median service time at 1,023, 7,232 and 36,193 sites, with or
without weights. At 128 ordinary sites three host workers plus the GPU
reduced the warm median from 0.085 to 0.072 ms per frame. The weighted
case at that size effectively tied. Three repeats on synthetic motion
are insufficient for an automatic dispatch rule.

The [first stable delivery target](plan.md#first-stable-delivery-target)
includes all three routes. The wheel currently exposes CPU construction.
The CUDA libraries, session and scheduler in this experiment live in
the benchmark tree. The next delivery step is an optional separately
identifiable GPU provider with a documented output contract. Keep an
installation without the CUDA toolkit or a GPU functional.

## How work is shared

The [hybrid session](../benchmarks/device/hybrid.py) hands a contiguous
prefix of the sequence to the cooperative CUDA constructor and assigns
the suffix to an explicit pool of CPU workers. Both sides use the same
particle order and snapshot of the fixed weights. Single input values
are widened exactly for strict CPU construction. The private Rust
`_host_frame` entry point copies a frame and its optional weights before
detaching from Python. Each worker constructs one independent mesh at
a time. The public synchronous borrowed-buffer API remains unchanged.

Device service uses two pinned slots and cached candidate IDs. The
scheduler preserves input order and waits for all submitted CPU work
even on failure. The host returns oriented simplices and hidden rows
with the same strict diagnostics as the reference. Explicit CPU work
is counted separately from device recovery. Active CPU call intervals
overlap the device service window in the recorded hybrid requests.
These intervals include host-side service and cannot establish
instruction-level overlap or GPU occupancy.

## Timings

The [records](evidence/resident_hybrid.jsonl) cover eight fixed-order
sequences of [synthetic motion](stream_results.md#live-and-batch-measurements).
Use the same 464 prepared frames, including the seed frames, with the
[previously selected widths](grid_results.md#which-width-to-use). Every
trial rechecks the ordered geometry digest after closing. Before timing,
the installed strict CPU reference must reproduce the archived geometry
on the original input bits. Both native digests are retained. All timed
device frames completed without host recovery in mixed precision.

Each sequence begins with one seed and has three groups of B more frames.
CPU4 uses four independent one-core workers. GPU reserves one CPU for
device service. H1 adds one compute worker and assigns it B/2 frames.
H2 and H3 assign B frames to two or three compute workers, respectively.
CPU4 and each hybrid pool use the same private Rust call. Hybrid trials
use a total allowance of two, three or four cores, including device
service. The different splits, group tails and budgets matter when
comparing columns. One host thread executes the Python
submission path. Individual threads may migrate within the admitted core set.

Values are median milliseconds per frame over three passes. Parentheses
include opening, seed, remaining work and close divided by the full
frame count. The first value measures service after the seed, including
any lazy worker startup, copies, transfers, synchronization and array
materialization. CUDA runtime initialization is warmed separately.
The first two passes reverse order and the last rotates it.

| Sites | Geometry | B | CPU4 | GPU | H1 | H2 | H3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | ordinary | 32 | 0.129 (0.141) | 0.085 (0.155) | 0.096 (0.154) | 0.093 (0.158) | 0.072 (0.134) |
| 1023 | ordinary | 32 | 1.169 (1.225) | 0.515 (0.745) | 0.735 (0.960) | 0.779 (1.022) | 0.604 (0.836) |
| 7232 | ordinary | 8 | 8.633 (9.744) | 4.042 (5.575) | 5.696 (7.047) | 5.852 (7.492) | 4.477 (6.085) |
| 128 | weighted | 32 | 0.149 (0.162) | 0.084 (0.147) | 0.143 (0.212) | 0.093 (0.161) | 0.084 (0.146) |
| 1023 | weighted | 32 | 1.233 (1.290) | 0.514 (0.740) | 0.912 (1.144) | 0.796 (1.033) | 0.576 (0.809) |
| 7232 | weighted | 8 | 8.983 (10.373) | 4.437 (6.160) | 5.966 (7.598) | 6.860 (8.582) | 4.545 (6.281) |
| 36193 | ordinary | 4 | 46.072 (57.979) | 25.759 (38.687) | 30.942 (43.092) | 33.426 (45.985) | 29.428 (41.699) |
| 36193 | weighted | 4 | 50.547 (61.912) | 26.617 (38.981) | 29.038 (41.162) | 35.175 (46.897) | 30.154 (42.819) |

The [resource samples](evidence/resident_hybrid_resources.jsonl) include
elapsed time, sampled peak process-family RSS in KiB and thread count.
The results measure throughput on already available frames. Live
latency, sustained operation, exported adjacency, TopoMT and OpenCASTp
analysis remain separate tests.

A fixed split can leave one side waiting. Next compare a bounded
schedule that accounts for measured service rates and the last partial
GPU group. Keep the same output and error checks. Only recommend a
hybrid region when it beats both single-device alternatives repeatably.
[Temporal mesh repair](https://git.uibcdf.org/MolI/trux/issues/4) remains
deferred until representative real trajectories are available.

## Validation and package identity

The [324 controls](evidence/resident_hybrid_controls.jsonl) cross
ordinary and weighted sites, single, double and mixed precision,
three GPU widths, one to three compute workers, direct or one or two
pinned slots, and caching off or on. Compare independent strict CPU and
Qhull results. Exercise a degenerate seed in the device prefix, replace
the caller's weight array contents, vary the split and retain earlier
outputs. Ordinary inputs additionally test a duplicate on a host worker.
CPU-only tests cover failures on the device side while a reader holds a
frame. This is not a qualification of single precision on all inputs.

Linux x86-64, Python 3.14.10, NumPy 2.5.5, CUDA 12.9, GCC 11.4
and an otherwise idle RTX 2080 Ti were used. The source distribution
was built from the package inputs in an isolated scratch copy. The
wheel was built from the sdist, installed into an empty target and
loaded from outside the checkout. Package metadata, Rust and Python
reported `0.1.0`. The wheel payload and imported native file matched.
The Rust suite passed 41 library and 3 integration tests. The installed
extension passed 348 Python tests from the source tree. No tag, public
release, other Python minor or distribution channel is implied.

| Local artifact | SHA-256 |
| --- | --- |
| `trux-0.1.0-cp314-cp314-linux_x86_64.whl` | `d389b241dfbb20764d29c0260a0700ab1171fcfa6274aaf1b861406f52ba78b0` |
| `trux-0.1.0.tar.gz` | `42d42717d9d15650f1b1993ec85f4f201e953b170222f0e98336ea58beda0b05` |
| `_native.cpython-314-x86_64-linux-gnu.so` | `112f1fa4225f406bb74e3c38471b7079bab2f4ce75095ab1c852600f7167a6ad` |

## Reproduction

Use the environment and resource guards from the
[cooperative study](grid_results.md#reproduction). In a clean scratch
copy set `work` outside the copy. Use a dedicated Cargo target for
each build and receiver. Keep an available GPU's full UUID in
`CUDA_VISIBLE_DEVICES`, and set `four` to four admitted CPU cores.
The benchmark bounds the caller's affinity within that set.
Run jobs separately after checking reservations and load.

```bash
sha256sum --quiet -c devguide/evidence/hybrid.sha256
export CARGO_BUILD_JOBS=2 CARGO_NET_OFFLINE=true
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CARGO_TARGET_DIR="$work/source-target"
cargo clippy --features python --lib --locked -- -D warnings
cargo clippy --tests --locked -- -D warnings
cargo test --locked --lib --tests -- --test-threads=2
CARGO_TARGET_DIR="$work/receiver-target" python -m build --no-isolation --outdir "$work/wheelhouse"
python -m pip install --target "$work/installed" --no-deps --no-index --no-compile "$work/wheelhouse/"*.whl
export PYTHONPATH="$work/installed" PYTHONNOUSERSITE=1
sha256sum "$work"/wheelhouse/* "$work"/installed/trux/*so
(cd "$work" && python -c 'import trux as trx; print(trx.__file__, trx.provider_info())')
taskset -c "$four" python -m pytest --receptor=llm -o cache_dir="$work/pytest" tests benchmarks
python -m benchmarks.device.hybrid_report
```

Compile B4, B16 and B32 with the
[grid build flags](grid_results.md#reproduction) into `$work/final`.
Use prepared `cna` and `qn` from the [resident setup](resident_results.md#reproduction).

```bash
taskset -c "$four" python -m benchmarks.device.hybrid_controls "$work/final"
for input in "$cna" "$qn"; do
    for kind in ordinary weighted; do
        flags=()
        if [[ $kind == weighted ]]; then flags+=(--weighted); fi
        taskset -c "$four" python -m benchmarks.device.hybrid_bench "$work/final" "$input" "${flags[@]}"
    done
done
```

The earlier grid study pins the original native identity. To repeat
that study on a new build, generate trajectory JSONL with the new
extension and pass that file with `--baseline` to both `grid` and
`grid_cpu`. Keep published evidence for the original revision intact.
