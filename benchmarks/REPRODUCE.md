# Reproduce the T-Ruxy comparisons

[Results](README.md) · [Protocol](../devguide/evaluation.md) · [Device experiments](device/README.md)

## Check the published tables

From the repository root, Python 3.11 or later can recalculate the
[three summary tables](README.md) without any scientific packages.
The check reads the committed records, recomputes the paired medians
and compares the rendered tables with the README. It cannot confirm
that a fresh build produces the same geometry.

```bash
python -m benchmarks.summary
python -m benchmarks.summary --check
```

The [cooperative GPU comparison](../devguide/whole_results.md#reproduction)
has its own checker, build commands and controls for complete meshes.

The [insertion schedule experiment](../devguide/elect_results.md#reproduction)
compares admission rules and checks live calls and fixed-weight chunks.

The [cross-check study](../devguide/ridge_results.md#reproduction)
adds the ridge certificate, direct CUDA audit and integer replay.

The [larger grid study](../devguide/late_results.md#reproduction)
covers synchronization experiments, partial launches, failure isolation
and memory cost for fixed-weight sessions.

The [block-local marks study](../devguide/block_results.md#reproduction)
includes collision and saturation tests, exhaustive searches, workspace
checks and timing of complete calls and reused sessions.

The [saved trajectory comparison](../devguide/real_stream_results.md#reproduction)
uses the local MolSysMT villin and rhodopsin fixtures. It includes
preparing the arrays, checking strict CPU and Qhull results, and
replaying the session, scheduling and cache records.

The [transfer capacity comparison](../devguide/capacity_results.md#reproduction)
covers synchronous updates, deferred transfers, interleaved chunks and
independent CPU references.

The [host planner comparison](../devguide/planner_results.md#reproduction)
measures Rust and NumPy preparation with an identical CUDA binary.
Its offline replay checks the host and device records together.

The [spatial ordering study](../devguide/scatter_results.md#reproduction)
checks individual updates, interleaved chunks and the impact of
the original file order with a fixed permutation on the device.

The [submission size comparison](../devguide/split_results.md#reproduction)
loads both completion policies in one binary. It checks the compiled
SM 75 kernels, observes launches with CUPTI and replays both parent
comparisons without requiring a profiler on the replay host.

The [batch completion study](../devguide/finish_results.md#reproduction)
compares two CUDA builds at fixed CPU assignments. Replay covers
interleaved streams, isolated live calls and entirely failed batches.

The [CPU placement comparison](../devguide/placement_results.md#reproduction)
assigns disjoint Linux CPU masks during chunk service. It checks
both fixed assignments and adaptive choices.

The [CPU round study](../devguide/rounds_results.md#reproduction)
compares one and two rounds with an adaptive policy and an extra
margin on the CPU forecast. It measures the interval from the end
of device service to collection of all outstanding frames.

The [worker startup study](../devguide/overlap_results.md#reproduction)
replays the CPU time and wall interval for each validation task.
The live comparison runs three policies in both orders. Keep the
two regenerated weighted references with the controls and timings.

The [automatic scheduling study](../devguide/adaptive_results.md#reproduction)
compares four routes while the runner changes either the size of the
worker pool or the number of physical cores the workers can use.
The automatic route measures parallel input checks before scheduling.

The [fixed-size streams](../devguide/steady_results.md#reproduction)
compare three routes over twelve calls. One schedule keeps three
CPU workers throughout. The other reduces the CPU pool to one worker
for four calls and restores the initial limit.

The [calibration comparison](../devguide/rate_results.md#reproduction)
runs two different sequences with fixed weights. Its offline replay
separates complete sessions, the first chunk, the following chunks
and the final chunk.

The [adaptive assignment study](../devguide/worker_results.md#reproduction)
compares GPU service, a fixed CPU suffix and two adaptive policies on
the same compact buffers. The control suite includes failed CPU work
and reuse after recovery.

The [compact transfer study](../devguide/transfer_results.md#reproduction)
holds CPU work fixed, varies the number of concurrent frames and
checks recovery, buffer reuse and result ownership with both decoders.

The [CUDA synchronization study](../devguide/round_results.md#reproduction)
compares individual calls and chunks in both execution orders. It
also tests isolated failure in the upper and lower halves of a row.

The [insertion study](../devguide/fetch_results.md#reproduction)
checks the same searches and retries after a change in read order.
It includes a separate comparison of three session allocations.

The [single-frame study](../devguide/live_results.md#reproduction)
includes uninstrumented timings, CUDA events, alternative insertion
widths and isolated compaction checks with Compute Sanitizer.

The [combined session study](../devguide/collect_results.md#reproduction)
compares individual updates and variable chunks on four routes. It
includes a host-only output check and a changing input buffer.

The [wider grid study](../devguide/span_results.md#reproduction)
checks up to 256 simultaneous proposals per mesh. It includes scan
counts, sanitizer commands, paired timings and fixed-weight sequences.

The [CUDA chunk study](../devguide/chunk_results.md#reproduction)
varies the block budget and batch size with moving coordinates, then
rotates six transfer and grouping policies for each structure.
The [adaptive hybrid study](../devguide/balance_results.md#reproduction)
checks variable and extended chunks against the same geometry digests.
It also replays every CPU allocation from the preceding calls.
The [continuous session protocol](../devguide/sustain_results.md#reproduction)
postpones geometry checks until close, measures calibration against the
earlier policy and verifies all six orders of three execution routes.

## Start a one-core run

Use a Linux checkout with a working Rust toolchain, C compiler, Python
headers and the [build and test dependencies](../pyproject.toml). The
recorded environment used Python 3.14.10, NumPy 2.5.5, SciPy 1.18.1
and Rust 1.100.0. For the exact candidate use the revision and native
digest in each study. The commands below measure the selected checkout.

Set `cpu` to one logical CPU available for this job. On a shared machine
check the allocation and load first. Keep results and builds outside
the checkout. Use the same Bash session for the remaining steps.

```bash
taskset -pc $$
cpu=12
work=$(mktemp -d)
mkdir "$work/source"
git archive HEAD | tar -x -C "$work/source"
export CARGO_TARGET_DIR="$work/target" CARGO_BUILD_JOBS=2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m pip install --no-build-isolation --no-deps --target "$work/receiver" "$work/source"
export PYTHONPATH="$work/receiver"
git rev-parse HEAD
python -c 'import truxy as trx; from trux import _native; print(trx.provider_info(), _native.__file__)'
sha256sum "$work"/receiver/trux/*so
```

Keep a separate build directory per source variant. Confirm the imported
file belongs to the receiver before interpreting timings.

## SciPy and Qhull in a few seconds

These two self-contained runs generate the same 2,000 sites. The first
asks for cells and neighbors. The second adds reciprocal face slots
and indexed face and edge tables. In each JSON line, compare the two
values under `median_ms`. The ratio in the README is `qhull / trux`.

```bash
taskset -c "$cpu" python -m benchmarks.topology --sites 2000 --rounds 4 --raw
taskset -c "$cpu" python -m benchmarks.topology --sites 2000 --rounds 4 --faces --edges
```

The published molecular timings use larger inputs. For those runs see
[the array protocol](../devguide/results.md#installed-t-rux-comparison-on-16-december-2026).

## CGAL and Geogram

The two protocols below use the same 24 seeded requests. Each needs
only its own optional C++ adapter. Neither
requires data from a molecular application for the synthetic cases.

| Compare against | What to run | Result |
| --- | --- | --- |
| CGAL | [Build the extension and run both seeds](../devguide/cgal_results.md#reproduction) | Per-input JSONL with paired times and independent checks |
| Geogram | [Build the extension and replay the suite](../devguide/geogram_results.md#reproduction) | Per-input JSONL checked against the same inputs and mesh digests |
| Either adapter | Use the separate first-call commands in the linked protocols | One process per measurement for CPU time and peak memory |

For the optional 5CNA and QN runs, use the original prepared inputs
described in the [evaluation guide](../devguide/evaluation.md).
Structure identifiers alone do not determine site selection, order or
radii. A different packet is a new experiment. The committed JSONL
files contain digests and results. They do not contain the coordinates.

## CPU scheduling, CUDA and hybrid experiments

For one mesh, follow the [CPU schedule study](../devguide/orientation_results.md#reproduction).
For a stream or chunk of frames, read the [CUDA requirements](device/README.md)
and [hybrid protocol](../devguide/hybrid_results.md#reproduction).
The existing results can be inspected on a CPU with the test dependencies
installed and without initializing CUDA.

```bash
python -m benchmarks.device.hybrid_report
```

Record hardware, CPU affinity, source revision, binary hashes, versions,
input hashes and raw timings alongside each new run. Retain failures
and report cold-start and steady-state costs separately. Once you have
saved the results, remove the scratch directory created for this run.
