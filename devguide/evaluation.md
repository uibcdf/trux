# Evaluation and test protocol

[Benchmark tables](../benchmarks/README.md) · [Quick start](../benchmarks/REPRODUCE.md)

## Build and identify the candidate

Use a compatible development interpreter, Rust toolchain and the build and
test tools declared in [pyproject.toml](../pyproject.toml). Follow the
site's resource and scheduling rules. For each source tree select a new
Cargo target directory. Do the same for a separate installed receiver.
Record the sources, output digest, loaded module path and actual route
before timing. For example, from the source root on Linux with the
development dependencies already installed, use a private scratch path
in `work` and a fresh source copy for packaging.

```bash
export CARGO_TARGET_DIR="$work/cargo" CARGO_BUILD_JOBS=2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export RUFF_CACHE_DIR="$work/ruff" PYTHONDONTWRITEBYTECODE=1
sha256sum Cargo.toml Cargo.lock src/*.rs python/{trux,truxy}/*.py
cargo fmt --check
cargo clippy --features python --lib --locked -- -D warnings
cargo clippy --tests --locked -- -D warnings
cargo test --locked --lib
ruff check .
ruff format --check .
CARGO_TARGET_DIR="$work/receiver-target" python -m pip install \
  --no-deps --no-build-isolation --target "$work/receiver" .
export PYTHONPATH="$work/receiver"
python -c 'import truxy as trx; from trux import _native; print(trx.provider_info(), _native.__file__)'
sha256sum "$work"/receiver/trux/*so
python -m pytest --receptor=llm -o cache_dir="$work/pytest" tests benchmarks
```

Check historical manifests on their original revision. For instance,
run `sha256sum --quiet -c devguide/evidence/hybrid.sha256` on
`126158f`, before later README changes.

For source iteration use `cargo build --locked --release --features python`.
In a scratch import directory, copy `python/trux/__init__.py` and
`python/truxy/__init__.py` into their respective package directories.
Place the resulting `libt_rux.so` at `trux/_native.so`. Set `PYTHONPATH`
to the scratch import directory in place of the installed receiver.
Use the correct target triple directory when the toolchain supplies a
default target. Remove disposable builds, test environments and caches
after retaining the relevant evidence.

## Execution and precision coverage

Use a four-CPU affinity budget to run [the matrix](../tests/test_modes.py)
without skips. The default pytest selection covers CPU output and policy
combinations. Include `benchmarks` explicitly for host checks of the device
header and the diagnostic drivers. Check the test summary for skips.
The [precision protocol](mode_results.md#reproduction) exercises the
instrumented Rust power predicate and runs the CUDA replay separately.
For OpenCL changes run the [four filters and formula controls](opencl_results.md#reproduction)
on an idle device. Check the raw mixed decisions against the recorded
first and double passes before exact recovery.
For device construction changes rerun the [resident controls and batches](resident_results.md#reproduction)
with both metrics, each supported input precision and both launch patterns.
Include the [exclusion and grouping matrix](exclusion_results.md#reproduction)
when changing predicates, enclosure arithmetic or the scan.
Run the [spatial index controls](slabs_results.md#reproduction) for
cell reuse, bounds, indexing or frame capacity changes. Reproduce historical
source manifests at their recorded revisions.
Run the [local traversal matrix](local_results.md#reproduction) when
changing face links, cavity discovery, slot recycling or launch cuts.
Use the diagnostic builds to verify the full conflict set and the
orientation and reciprocity of links after each edit. Retain a count
of frames recovered on the host for every precision and layout.
For candidate preparation and wide keys include the
[wide input matrix](hints_results.md#reproduction). Test late duplicates,
indices across 1,023, complete inputs and agreement across launch cuts.
Run the [session and concurrency checks](stream_results.md#reproduction)
for simultaneous cavities, cached candidate IDs and persistent buffers.
Compare the same ordered frames with and without caching and against
strict independent reconstructions. Test changing chunk lengths, late
duplicates, repeated close, old outputs and recovery after an error.
For [cooperative batches](grid_results.md#reproduction), verify that
one failed frame cannot stall its neighbors. Cover groups that exceed
device residency, shortened tails and exceptions with pending transfers.
Keep opening, priming, steady-state work and closing separately visible.
For [hybrid batches](hybrid_results.md#reproduction), verify CPU frame
counts, device frame counts, worker budgets, original order and error
propagation while another processor still holds input data. Compare
against both standalone routes on the same installed extension.
Record raw Qhull discrepancies. Recheck the affected cells with integer
determinants on the represented inputs before accepting any alternative.
Record input rounding, filter arithmetic, exact recovery and the actual
execution route. A rejected request for an unavailable route tests the
error contract only. Extend the matrix whenever a new route, numerical
policy or preset becomes available.

## Correctness controls

| Risk | Control |
| --- | --- |
| Region priority or wait accounting | Exercise every lead and owner at two and four workers. Run [worker diagnostics](../benchmarks/test_jobs.py) for missing, overlapping and repeated jobs. |
| Wrong first exit during insertion | Compare all entry slots with exact face signs, including cancellation and a loose mesh bound. Compare finite steps to the indexed walk during [trace replay](walk_results.md#correctness). |
| Wrong lifted orientation or sign | Rust sign tests at a plane and a power tie, perturbations on either side, independent integer enumeration of supporting four-site planes in Python |
| Wrong adjacency or ID convention | Enumerate opposite triples and sorted pairs, reconstruct ownership, compare both directions, hull sentinels, IDs and optional output selection |
| Hidden or misplaced sites | Compare every emitted tuple, including a hidden initial seed, under translation and input permutation. Check omitted indices against the input complement |
| Numerical and input failures | Signed zero duplicates, flat inputs, exact ties, coplanar hull insertion, near ties, invalid shapes, types, strides, nonfinite and out-of-range values |
| Producer independence | Compare ordinary meshes to SciPy Delaunay and regular meshes to independent lower facets of the lifted SciPy convex hull. Use exact small examples as the arbiter near ambiguous cases |
| Consumer behavior | Compare original atom supports, normalized adjacency, gates, intrusion, residence, centers, kind and solvent estimates in the optional TopoMT probe |

The [tests](../tests/test_geometry.py) run without either consumer.
The [additional controls](../benchmarks/oracles.py) generate fixed random
clouds and optionally replay independently recorded OpenCASTp oracle
digests. On Ixtlilton, with the original local evidence available, use

```bash
shared=/fast_data_2/MolI/opencastp/local_data
chains="$shared/columnar-natural-recovery-2026-12-07"
inputs="$shared/whole-analysis-restored-2026-12-03/inputs"
a="$inputs/5cna-input.npz"
b="$chains/8glv-QN-input.npz"
python benchmarks/oracles.py --seeds 360 \
  --oracle ../opencastp/devguide/artifacts/powertet_oracle_2026_12_15.jsonl \
  --case QN "$b" --case IH "$chains/8glv-IH-input.npz" \
  --case 2HGR "$inputs/2hgr-input.npz" --case 5CNA "$a"
```

Without the local files run `python benchmarks/oracles.py --seeds 360`.
The replay requires the prepared Å and Å² packet digest to match before
comparing cells. Its specific probe choice belongs to that fixture.
Ordinary cells are compared after conversion to nm. Never use unordered
tetrahedron equality alone to approve a consumer change.

## Benchmarks

[Topology](../benchmarks/topology.py) compares native construction and
NumPy output against SciPy/Qhull and the requested NumPy work. Use
`--sites 2000` instead of the local input for a synthetic smoke test.

```bash
for packet in "$a" "$b"; do
  python benchmarks/topology.py --angstrom-npz "$packet" --raw --rounds 4
  python benchmarks/topology.py --angstrom-npz "$packet" --faces --rounds 4
  python benchmarks/topology.py --angstrom-npz "$packet" --faces --edges --rounds 4
done
```

- Raw includes oriented simplices and neighbors. T-Rux also fills
  reciprocal slots internally. The other levels request reciprocal slots
  and one or both unique tables. NumPy builds the reference tables by
  sorting keys, calling `unique` and reindexing by first occurrence.
- Each pair starts with one untimed call per method. The order alternates
  in timed rounds. Timers cover prepared input through returned arrays.
  File loading, unit preparation, interpreter startup, cross-checks,
  hashing and final output disposal are outside these clocks.
- Check adjacency against independently reconstructed ownership, table
  conventions and the canonical cell digest in warm-up. Require the full
  arrays from each provider to be byte stable across timed calls. The
  two producers may label equivalent cells differently.

[Strategy comparison](../benchmarks/strategies.py) changes the Rust
constructor in two disposable source copies. Use a new private path.
The script checks the source identity and creates separate target trees.
Run with the baseline extension selected in `PYTHONPATH`.

```bash
python benchmarks/strategies.py "$work/variants" --build
python benchmarks/strategies.py "$work/variants" --angstrom-npz "$a" "$b"
```

The three Linux extensions execute the same native interface. Six cyclic
rounds after warm-up place each strategy twice in each position. They
change the local edge table and insertion order. The language stays fixed.

[DFND](../benchmarks/dfnd.py) is an optional laboratory probe requiring
a compatible TopoMT source environment. Run in a dedicated single-thread
process. It temporarily intercepts the triangulation dispatch during
construction, bypassing attribution on **both** paths to avoid false
provider credit. It leaves all TopoMT postprocessing unchanged and restores
the dispatcher after each call. It does not modify a consumer checkout.

```bash
python benchmarks/dfnd.py "$a" --sites 1024 --rounds 6
```

The timer spans `DelaunayFlowNetwork.from_coordinates_and_radii` on
a prefix of prepared Å coordinates and radii. Normalize row and face
slots by input indices, compare discrete outputs exactly and use
`rtol=1e-12` and `atol=1e-14` with matching NaNs for floating checks.
No subsequent topography query is timed.

## Profile comparisons

Use the same prepared inputs and source identity checks as above. The
[profile driver](../benchmarks/profiles.py) verifies the full ordinary
mesh, checks every returned array against its reference, and checks
interpolation on tetrahedron centroids outside the timed section.
Use a CPU allocation that permits the requested worker count.

```bash
python benchmarks/profiles.py --rounds 6 --angstrom-npz "$a"
python benchmarks/profiles.py --rounds 6 --angstrom-npz "$b"
python benchmarks/profiles.py --rounds 4 --threads 2 --angstrom-npz "$b"
python benchmarks/profiles.py --rounds 4 --threads 4 --angstrom-npz "$b"
```

Omit the input option for a seeded smoke test. Compare canonical
digests with the control records. Interpret the [timings and payload
sizes](profile_results.md) separately. The historical manifests
[profiles.sha256](evidence/profiles.sha256) and
[sources.sha256](evidence/sources.sha256) identify those earlier studies.
The [output comparison](output_results.md#reproduction) covers changes
to edge tables and canonical sorting. The [constructor comparison](constructor_results.md#reproduction)
records the earlier single-core manifest and the procedure for replaying
all six profiles. The [two-CPU comparison](pair_results.md#reproduction)
identifies the preceding source build and extends both latency and
throughput checks. The [spatial comparison](spatial_results.md#reproduction)
covers the first implementation on two and four workers. The
[region comparison](region_results.md#reproduction) restores that source
and measures projected cuts on matched CPU sets. The
[predicate study](predicate_results.md#reproduction) adds explicit
CPU schedules and requires complete byte equality across builds. The
[dispatch study](dispatch_results.md#reproduction) also compares work
counts from instrumented copies with the same site partitions. Use
`--spatial 2 4` with the oracle driver to check the spatial schedules
on a process with at least four admitted CPUs.

Use the [pair benchmark](pair_results.md#reproduction) for the dedicated
two-CPU route. Compare equal numbers of completed meshes and keep
single-mesh latency separate from throughput.

## Independent comparisons

Use the [Geogram replay](geogram_results.md#reproduction) for the same
24 generated requests and four optional molecular requests. It requires
the recorded inputs and canonical geometry to match the CGAL experiment.

### CGAL

Follow the [one-core protocol](cgal_results.md#reproduction) to compare
prepared arrays with a separately compiled CGAL adapter. The synthetic
suite needs no molecular checkout. Require matching canonical cells,
positive ordinary orientation, and sorted hidden sites for regular
meshes. Keep the benchmark extension outside the package. Recompute
the independent Qhull control for new inputs and retain any difference
between lifted charts with the supporting-plane evidence.

## Performance and efficiency by execution mode

Measure two workloads separately. For **single-mesh latency**, vary the
number of sites in one frame and report wall time until the requested
arrays are usable. For **throughput**, process a fixed set of independent
frames and report completed meshes per second. A multithreaded caller
running serial constructors provides a throughput baseline only.

For each workload include ordinary cells and neighbors, ordinary cells
with face and edge tables, and canonical weighted cells with hidden sites.
Use matching input bytes and output requests across providers. Include
small clouds, 5CNA, 2HGR, IH, QN, held-out structures and near ties.
Keep Qhull as an independent reference and compare speedups against the
fastest validated one-core implementation for the same request.

| Configuration | Comparison and efficiency measures |
| --- | --- |
| One CPU core | Pin one physical core, cap nested workers and record wall time, CPU seconds per mesh and peak host memory. |
| Two dedicated CPU threads | Compare directly with one core and the general two-worker implementation on the same cores. Record load imbalance and synchronization cost. |
| General CPU workers | Use 1, 2, 4 and larger admitted counts. Record physical cores, SMT placement, actual worker count, speedup per worker and peak memory. |
| One GPU | Keep host support minimal. Record host CPU time, device time, bytes transferred, peak device memory and the smallest workload with a repeatable end-to-end benefit. |
| One GPU with CPU workers | Vary the number of host compute workers. Compare to the same GPU alone and to the CPU-only route with the same host budget. Report work split, overlap, synchronization and exact repair costs. |

For a fixed batch let T(p) be total elapsed time using p CPU workers.
Report speedup T(1)/T(p), parallel efficiency T(1)/(p × T(p)) and
aggregate CPU seconds per completed mesh. For concurrent streams,
synchronize before stopping the wall clock. Keep device timings separate
from total latency. Report energy per mesh only when the measurements
can be attributed to this job. A shared device's overall power reading
does not establish that attribution.

Alternate method order across repeated trials. Keep cold and warm
measurements separate. Include retries and report failed and declined
requests alongside success counts. Record median and dispersion, and
report tail latency only when sample size supports it. Verify matching
topology, site maps, hidden sites and downstream results where applicable.
Publish the useful range of input sizes for each mode. A faster kernel
alone cannot establish an end-to-end gain.

Inspect host and device pressure before each run on a shared machine.
Use bounded workers, memory and wall time. Postpone GPU measurements
when other processes need the device. Record unavailable implementations
and deferred experiments explicitly.

## Before a production claim

Repeat on held-out structures, trajectory frames, realistic degeneracies
and the large inputs of both consumers. Include cold start, allocations,
input conversion, transfers, retries, certification, complete receiving
work and teardown. Record CPU model, thread affinity, device and driver
where applicable, timing distribution, latency, throughput, peak memory
per isolated provider, rejection rate and fallback cost. The benchmark
process high-water mark includes both providers and verification.
Keep failure records. Report uncertainty across repeated sessions and
accept a speedup only if complete matching results show a repeatable
benefit. Keep exact controls and the serial reference available for
every [execution mode](plan.md).
