# T-Ruxy developer guide

[Development checkpoint — 23 December 2026](development_checkpoint_2026_12_23.md)

[Benchmark overview](../benchmarks/README.md) · [Reproduction guide](../benchmarks/REPRODUCE.md) · [Exact geometry for Rust consumers](exact_geometry.md)

## Project name

On 25 December 2026, T-Rux became T-Ruxy. Trusty is the mascot.
Use `import truxy as trx` for new Python code. The distribution
declared in `pyproject.toml` is `truxy`. The private Forgejo
repository is [MolI/truxy](https://git.uibcdf.org/MolI/truxy).
In an existing clone, update `origin` by replacing the final
`trux.git` with `truxy.git` and keeping the host and transport.
The clone can stay at its current filesystem path.

Both Python imports share the existing `trux._native` extension,
public types and errors. Existing source editables that expose the
checkout's `python/` directory can import either module with their
current native binary. The installed distribution metadata takes
the new name on the next editable build.

Rust consumers use the existing Cargo package `t-rux` and crate
path `t_rux`. The machine-readable provider identifier remains
`trux`. Historical reports retain their provider names and native
digests.

On 16 December 2026, the TetraRex project became
[T-Rux](https://git.uibcdf.org/MolI/trux). At that point, the Python
import and distribution became `trux`, replacing `tetrarex`.
The Forgejo repository retained its history and issue numbers.

The [rename manifest](evidence/trux.sha256) belongs to
[853b873](https://git.uibcdf.org/MolI/truxy/src/commit/853b873aa74f19a11952e6e3c0b70dd4a43bd027).
For the [cavity study](flood_results.md) use the final
[pre-rename commit](https://git.uibcdf.org/MolI/truxy/src/commit/41513df5c14e5adc81cb6192d80c263df68bd6cf).
Historical commands use the package, file names and manifests of the
revision under test. Run those commands from the indicated revision
in a separate tree. Existing measurement files keep their original keys.
The `rounds` source manifest belongs to revision `8e255e4`.
The `overlap` source manifest belongs to revision `28fcd4d`.
The `adaptive` source manifest belongs to revision `d90b8ac`.
The `steady` source manifest belongs to revision `6a70c50`.
The `rate` source manifest belongs to revision `6098ab9`.
The `worker` source manifest belongs to revision `8358bb5`.
The `transfer` source manifest belongs to revision `0907829`.
The `round` source manifest belongs to revision `a55e1dd`.
The `fetch` source manifest belongs to revision `1c70806`.
The `live` source manifest belongs to revision `c421e0d`.
Use revision `562365d` for the `collect` source manifest, `4a023d9` for
`span`, and `52e0bf3` for `sustain`, `balance` and `chunk`.

## Purpose

T-Ruxy aims to be a reference implementation for ordinary and weighted
3D Delaunay triangulation in scientific computing. A general caller
should be able to build a single mesh, query a static field or process
a time series without molecular software. Measure time and memory to
**usable connectivity** across the [scientific workloads](plan.md#scientific-computing-beyond-the-first-consumers).
The first graph design target is
[TopoMT](https://git.uibcdf.org/MolI/topomt), especially DFND.
[OpenCASTp](https://git.uibcdf.org/MolI/opencastp) needs a second output
contract for weighted sites. A speedup matters only if the receiving
calculation still answers the same scientific question.

TopoMT is the team's primary molecular-topography workflow. Its
[receiving trials](plan.md#3-topomt--integration-priority) compare the T-Ruxy
ordinary mesh with SciPy/Qhull and independent DFND references before
production adoption. OpenCASTp develops independently as a CASTp option
and evaluates T-Ruxy as an optional weighted mesh provider. Standalone
geometry work serves both across the [planned execution modes](plan.md#5-execution-modes).
The reusable 3D locator is also a candidate for LinDelInt. That consumer
retains interpolation semantics and exterior point projection.

A successful TopoMT integration would supply the input tetrahedra, the
neighbors on the other side of each face, the reciprocal slots, and
on request a unique face and edge inventory. DFND could compute a gate
once per unique face and index it from either adjacent cell. That removes
repeated geometric indexing from individual analyses. Molecular input,
radii, gates, solvent, pocket definitions and downstream identities stay
with their consumers.

| Where to start | What it covers |
| --- | --- |
| [Resident CUDA sessions on saved trajectories](real_stream_results.md) | Comparing reservation policies, precision, ordering and CPU baselines on the MolSysMT villin and rhodopsin data |
| [Session transfer capacity](capacity_results.md) | Synchronous updates, deferred staging and matched CPU stream references |
| [Preparing CUDA sessions in Rust](planner_results.md) | Comparing identical insertion maps, latency to the first result and complete streams |
| [Spatial insertion order](scatter_results.md) | Preserving caller IDs while reducing competing CUDA proposals for fixed-weight streams |
| [CUDA dispatch by submission size](split_results.md) | Checking compiled wave code and actual launches for live calls, chunks and single-frame tails |
| [CUDA completion across frames](finish_results.md) | Reusing the proposal barrier for batch completion, with separate chunk and individual timings |
| [Separate CPU masks](placement_results.md) | Reserving one core within the process for the CUDA caller while three others build CPU meshes |
| [CPU rounds and CUDA completion](rounds_results.md) | Measuring outstanding CPU work and the benefit of filling the last GPU group |
| [CPU worker startup and recovery](overlap_results.md) | Recognizing simultaneous validation work and measuring its effect on session time |
| [Automatic CPU capacity estimates](adaptive_results.md) | Measuring concurrent input checks when worker limits change without notice |
| [Repeated chunks and CPU budgets](steady_results.md) | Constant chunk sizes, host thread limits, throughput and latency when the limits change |
| [Cold and warm CPU timings](rate_results.md) | First chunk size, later throughput and the final CPU assignment in two sequences |
| [Adaptive CPU assignments](worker_results.md) | Complete sessions, calibration cost and the effect of changing chunk sizes |
| [Compact GPU transfers](transfer_results.md) | Pinned memory, group size and timings with a fixed share of CPU geometry |
| [CUDA synchronization during insertion](round_results.md) | Latency, mixed GPU and hybrid batches, failure isolation and shared-memory checks |
| [Earlier reads during CUDA insertion](fetch_results.md) | Update latency, per-phase costs and the effect of session capacity on time and memory |
| [Latency of individual CUDA updates](live_results.md) | Parallel output compaction, pinned staging, per-phase timings and whole sessions |
| [Individual frames and chunks in one session](collect_results.md) | Hybrid latency, CPU assignments and a single pass to copy and check CUDA outputs |
| [Wider CUDA insertion groups](span_results.md) | Up to 256 blocks per mesh, avoiding full scans, timing and correctness of the second group of 128 |
| [Continuous hybrid sessions](sustain_results.md) | Calibration, ten back-to-back chunks, cumulative time saved and CPU assignments |
| [Balancing CPU and GPU frames](balance_results.md) | Predicted completion time, variable chunk sizes and the cost of calibration |
| [Sharing the CUDA grid between frames](chunk_results.md) | Per-frame block budgets, latency, throughput and allocations for two moving structures |
| [Block-local CUDA marks](block_results.md) | Shared-memory bounds, device allocation, session timings and collision tests |
| [Larger CUDA grids](late_results.md) | Late insertion groups of up to 128 blocks, complete-call times, per-frame memory and failure isolation |
| [CUDA cross checks](ridge_results.md) | Geometric proof for independent insertions, integer replay, direct pair audits and two timing series |
| [Simultaneous CUDA insertions](elect_results.md) | Resolve competing edits in early rounds, with two series of complete calls and fixed-weight session checks |
| [One large mesh on CUDA](whole_results.md) | Cooperative insertion, ranking costs, six CPU schedules and recovery across three precisions |
| [Finding the next cell](search_results.md) | Screening CPU walk exits and probing neighboring CUDA cells, with matched batch timings and precision controls |
| [Detecting exterior cells](exterior_results.md) | CPU insertion and output, paired molecular and synthetic inputs, visit order and four-worker variability |
| [Independent Geogram comparison](geogram_results.md) | Replaying the same 28 one-core requests, weight conversion and first-call memory |
| [Independent CGAL comparison](cgal_results.md) | Synthetic and molecular inputs, ordinary and regular cells, time, memory and a disputed Qhull lift |
| [OpenCL precision](opencl_results.md) | Single, double and mixed filters, CUDA controls and query order on molecular traces |
| [Resident CUDA meshes](resident_results.md) | Independent small meshes, host recovery, exact controls and whole-batch measurements |
| [GPU exclusion and grouping](exclusion_results.md) | Conservative spheres, compact candidate queues, rational checks and batch timings |
| [GPU candidate preparation](hints_results.md) | Wider keys, candidate counts, complete prepared inputs and an integer check of a Qhull discrepancy |
| [Concurrent insertion and trajectories](stream_results.md) | Fixed weights, live updates, variable chunks and complete timing controls |
| [Cooperative frame batches](grid_results.md) | Blocks per mesh, pinned transfers, failure isolation and a matched CPU comparison |
| [CPU and GPU on separate frames](hybrid_results.md) | Installed CPU checks, explicit concurrency, fixed splits and remaining delivery work |
| [GPU cavity traversal](local_results.md) | Reciprocal face links, nearest vertex search and full conflict checks |
| [GPU spatial indices](slabs_results.md) | Deferred vertex loads, two projection indices and 1,023-site frame controls |
| [Power tests during insertion](retry_results.md) | Repeated work, query-relative determinants and paired CPU measurements |
| [Execution and precision matrix](mode_results.md) | Output subsets, tie policies, paired meshes and experimental CPU and CUDA power filters |
| [Spatial jobs](jobs_results.md) | Per-worker waits, cut directions, deferred insertions and direct two-region dispatch |
| [Constructor walk](walk_results.md) | Shared face calculations, exact exit checks and spatial phase timings |
| [Orientation checks](orientation_results.md) | Grouped checks, certified signs, error order and CPU timing |
| [Cone assembly](cone_results.md) | Reusing local ranks, choosing the edge table and testing the 64-vertex limit |
| [Cavity boundary](boundary_results.md) | Ordered compaction, traversal alternatives and complete CPU timings |
| [Cavity traversal](flood_results.md) | Incoming faces, ordered visits and complete CPU timings |
| [Power determinant](cofactor_results.md) | Reusing cross products during CPU construction and comparing the GPU filters |
| [Weighted certificate](certificate_results.md) | Cost of deferred planes on one, two and four CPU cores and reusable CUDA workspaces |
| [Construction and face checks](construction_results.md) | Mixed Rust insertion, GPU verification of a fresh mesh and complete timings |
| [Mixed precision](precision_results.md) | Connectivity after binary32 input rounding and adaptive CUDA power filters |
| [Device power predicates](device_results.md) | CUDA, SYCL and OpenCL replay, transfer costs, insertion dependencies and exact signs |
| [Parallel regular output](regular_results.md) | Weighted checks, key ranges and complete CPU measurements |
| [Topology emission](emission_results.md) | Edge lookup, face allocation, weighted checks and complete CPU timings |
| [Mesh-wide bounds](filter_results.md) | Conservative orientation and power filters, retry costs and complete CPU comparisons |
| [Insertion costs](insertion_results.md) | Deferred work, local rank assignment, power signs and matched timings across CPU schedules |
| [Directed links](links_results.md) | Cavity assembly, full CPU timings and the boundary ordering experiment |
| [Exact ties and diagnostics](ties.md) | Strict witnesses, symbolic subdivision, independent checks and repeated-frame probe |
| [Output profiles](profiles.md) | Fast array inputs, selectable outputs, reuse, thread budget and storage ownership |
| [Spatial construction](spatial_results.md) | Parallel cavity insertion, comparison with previous schedules and memory costs |
| [Spatial task dispatch](dispatch_results.md) | Work per region, execution order, worker timing and complete CPU calls |
| [Indexed predicates](predicate_results.md) | CPU savings, exact recovery, worker timing and matched outputs |
| [Region comparison](region_results.md) | Partition choice, deferred insertions, peak memory and latency on matching CPUs |
| [Two CPU threads](pair_results.md) | Independent meshes, load balance, memory and single-mesh experiments |
| [Constructor measurements](constructor_results.md) | Cavity traversal, local ranks and paired measurements across six profiles |
| [Output optimizations](output_results.md) | Paired single-core times, peak memory and exact comparisons for the current output code |
| [Profile measurements](profile_results.md) | Latency and output bytes on one CPU core and initial multiworker observations |
| [Design](design.md) | Geometry, units, data flow, API conventions, exact predicates, limits and failure policy |
| [Plan](plan.md) | Implementation sequence, separate CPU and GPU routes, decision criteria and open risks |
| [Evaluation](evaluation.md) | Executable tests, benchmarks, reproducibility and independent controls |
| [Measurements](results.md) | First single-core evidence and what can be inferred from it |

For the CPU power and initial precision matrix studies, use
`6c3d86d1910dcac78825bcbb4f7c1c694c29dc37`.
The [OpenCL follow-up](opencl_results.md) extends their device checks.
For the spatial jobs study, use
`77213d6227235138d5d26d45290ed7dc35b0e5d4`
as shown in [the power test study](retry_results.md#reproduction).
For the constructor walk study, use
`9171f3b38b05c6587763d923bf21509232b1920a`
as shown in [the spatial jobs study](jobs_results.md#reproduction).
For the orientation study, use
`53ab799fb5f604d6caad2a9ed4c1f84491894d1b`
as shown in [the walk study](walk_results.md#reproduction).
For the cone study, use
`8eb9efba3954142978ba8f9f4de6d6e35fd6d45f`
as shown in [the orientation study](orientation_results.md#reproduction).
For the cavity boundary study, use
`c0ef40be7084d5bd5f528543184a986706461996`
as shown in [the cone study](cone_results.md#reproduction).
For the power determinant study, use
`ffc02c2092501f17d1659197ca7e8bf12384e9bf`
as shown in [the cavity study](flood_results.md#reproduction).
For the weighted certificate study, use
`13eab060083a7fe1565170532648e0522846f745`
as shown in [the power study](cofactor_results.md#reproduction).
For the construction and face study, use
`85882e7c192067628909ecd67c4d611f2933d944`
as shown in [the certificate study](certificate_results.md#reproduction).
For the precision study, use
`52868f41b0c9ac9b759140bbbbf18d3e25ac6369`
as shown in [the construction study](construction_results.md#reproduction).
For the original device replay, use
`c0699a4d0cb9dc48e1abd2843f602fd68d028079`
as shown in [the precision study](precision_results.md#reproduction).
For the parallel regular output study, use
`8b0177b528f2da91d6e5a536b9e9f6dfa1487417`
as shown in [the device study](device_results.md#reproduction).
For the topology emission study, use
`2dc7ccb1c55871f1a0a3a533b3c363defaa56145`
as shown in [the weighted output study](regular_results.md#reproduction).
For the mesh-wide bounds study, use
`6ea93ab46ba4fa4a2e3af432d5b6e6f692e34a1c`
as shown in [the topology study](emission_results.md#reproduction).
For the insertion study, use
`b79315c4c80df09e25b3921123e976547e9fbcae`
as shown in [the filter study](filter_results.md#reproduction).
For the directed-link study and earlier reports, start from
[the frozen source](https://git.uibcdf.org/MolI/truxy/src/commit/d3a2ea11f91469c58c4dd87c29cf0f2a5f9ad766).
The [reproduction instructions](insertion_results.md#reproduction)
show how to recover it using Git. Each historical manifest belongs to
the revision where it was recorded.

## Boundaries and status

- The CPU constructor supports profiles and independent output flags.
  The library builds independently of its consumers. SciPy/Qhull
  remains a permanent independent reference. Its broader hull API,
  options, higher dimensions and historical numbering are outside scope.
- The Rust API is a numerical boundary. The Python extension takes
  prepared NumPy arrays. It has no molecular preparation, runtime engine
  selection, network access, unit policy, or global worker pool. The
  only runtime Python dependency is NumPy. Rust uses num-bigint and
  num-traits for exact recovery and Rayon for bounded parallel work. SciPy, Pytest Receptor and Ruff
  belong to development. TopoMT is needed only for the optional DFND
  experiment. Revisit ArgDigest, SMonitor, DepDigest and PyUnitWizard
  adoption when adding a public convenience API, diagnostics, optional
  engines or quantity conversion. Adoption also needs correct scientific
  attribution for the executed provider.
- Integration is experimental. No consumer default, automatic retry,
  public package, license conclusion, supported platform matrix or
  scientific certification follows from these checks.
- [MolI #104](https://git.uibcdf.org/MolI/MolI/issues/104) and
  [MolSysSuite #143](https://git.uibcdf.org/MolI/MolSysSuite/issues/143)
  track classification and admission. Once registered, reconcile this
  existing source tree with the official starter, synchronized guides,
  dependency graph, testing policy and approved capability set. The
  Python metadata records a target range. The measurements identify the
  one interpreter actually exercised.

Trusty is the original T-Ruxy mascot from the OpenCASTp experiment.
The [illustration](trusty.png) is separate from the numerical fixtures.
