# Implementation plan

The objective is faster, correct **consumer results** with bounded memory.
Each milestone below has an independent exit test. Implementation, adoption
by a consumer and release qualification are separate decisions.

## Scientific computing beyond the first consumers

Make T-Rux competitive as a standalone 3D geometry engine accessible
from Rust and Python. The common input is a cloud of points, optionally
with power weights. Keep molecular conventions, interpolation rules and
simulation-specific state in callers. Scope comparisons to ordinary and
regular 3D Delaunay. Higher-dimensional hulls, constrained meshing and
a drop-in replacement for every Qhull operation are outside this target.

| Workload | Useful result | Evidence to collect |
| --- | --- | --- |
| Unstructured point clouds | Oriented cells or canonical weighted cells with hidden sites | Matched arrays, latency, CPU time, peak memory and refusal counts across densities, scales, input orders and near ties |
| Graphs and mesh traversal | Neighbor slots, faces, edges and boundaries | Reciprocal incidence, stable site identities and time through a downstream traversal |
| Scattered fields | Reusable locator and barycentric queries | Affine reproduction, exterior and shared-face behavior, construction cost and query throughput at different reuse counts |
| Ordered frames | One result per frame with immutable weights | Latency distribution for live updates, completed frames per second for chunks, peak host/device memory, transfers, recovery and close |

Use the following sequence to decide where to invest engineering work.

1. Establish a public-data comparison that runs without private inputs.
   The [one-core CGAL baseline](cgal_results.md) starts this with generated
   clouds and a Qhull check. Preserve failing and slower cases. Repeat on
   another host with held-out seeds and report where the ranking changes.
2. The [Geogram comparison](geogram_results.md) now covers the same
   cells and hidden-site contract. Next compare connectivity and
   amortized point location.
   For concurrency, match CPU budgets and distinguish a single mesh from
   several independent meshes. Include an optimized native comparison
   before attributing a gain to the construction algorithm.
3. Compare device construction with gDel3D and gReg3D where the geometry,
   output and precision contracts permit it. Include host conversion,
   transfers, recovery and synchronization. Preserve separate device
   and hybrid results for the [execution modes](evaluation.md#performance-and-efficiency-by-execution-mode).
4. Before making broader performance claims, provide reproducible builds,
   license and provenance review, runnable examples, held-out results and
   independent reproduction. Publish per-workload limits and failures.
   A win on one profile cannot stand in for the other outputs or devices.

These are comparative research objectives. The first delivery keeps its
own qualification requirements and can proceed alongside this work.

## First stable delivery target

Target `0.1.0` with CPU, optional GPU and explicit CPU+GPU operation.
Use the same three decimal fields for package, native provider and any
eventual release tag and title. Identify interim experiments by source
revision and binary digest. The version in a checkout does not establish
that the release has shipped.

1. Keep CPU installation independent of CUDA. Preserve strict geometry,
   per-output selection, pair and worker budgets. Verify the sdist,
   installed wheel and provenance for each declared environment.
2. Package an optional device provider. Validate provider identity and
   resource limits before allocating. Support both single updates and
   ordered chunks with immutable weights. Add independent checks for
   exported adjacency, reciprocal slots and canonical regular outputs.
3. Qualify actual host and device geometry work. The
   [fixed split experiment](hybrid_results.md) provides the baseline.
   The [adaptive experiment](balance_results.md) measures predicted
   completion times, CPU snapshots, transfers, tail groups and recovery.
   [Ten consecutive calls](sustain_results.md) test later calibration
   and cumulative cost on repeated synthetic positions.
   [Interleaving frames and chunks](collect_results.md) measures
   the wider grid and a combined output copy. The
   [single-frame study](live_results.md) measures parallel compaction
   and pinned staging in isolation. Next measure fresh
   frames from held-out trajectories, actual host CPU time and
   interruption during native calls. Check the return on extra CPU
   work before selecting a dispatch rule.
4. Replay supported outputs, precision choices and failures on held-out
   inputs. Recheck complete consumer results before any adoption.
   Keep the installed CPU reference and Qhull available. Record exactly
   which requests the installed device and hybrid routes can honor.

Keep temporal mesh repair separate. [T-Rux #4](https://git.uibcdf.org/MolI/trux/issues/4)
defers this study until representative real trajectories are available.
Start by measuring how many cells change under full reconstruction.

## 1. Standalone one-core baseline · implemented, qualification in progress

- Keep a Rust library without a Python requirement. Expose typed arrays
  through an optional PyO3 build. Supply ordinary oriented adjacency and
  optional unique tables for DFND, canonical weighted cells and hidden
  sites for OpenCASTp.
- Retain the best measured serial candidate. Compare it against SciPy/Qhull,
  the previous TetraRex experiment and the [CGAL control](cgal_results.md).
  Change one algorithmic choice per comparison.
- Exit when independent tests cover degeneracies, hidden sites and topology,
  all timed samples have matching outputs, and a separate installed
  receiver reproduces the same contract. See the [initial evidence](results.md) and
  [six-profile constructor comparison](constructor_results.md).
  Larger adversarial sets and independent geometry certification remain open.

## 2. OpenCASTp · next consumer validation

Evaluate the weighted path alongside the existing provider before any
decision on adoption. This work can proceed independently of TopoMT.

- Carry submitted weights unchanged. Validate every site against an
  independent lower-hull certificate, including sites missing from the
  final cells. Retain OpenCASTp's strict verification, exact recovery,
  historical ordering when required, and Qhull reference.
- Compare weighted and equal-weight cases, large shifts and near ties.
  Verify the original atom map, incidence, pocket and mouth memberships,
  geometry and all requested measurements after canonical alignment.
- Include consumer conversion, certification, recovery and materialization
  in timing. Retain a candidate only with matching results and a measured
  benefit for full feature requests. Preserving the same cells alone is
  insufficient for this decision.

## 3. TopoMT · adoption deferred

On 15 December 2026 we deferred production integration while TopoMT
evaluates its scientific concepts. TopoMT is the team's primary
molecular-topography workflow and the first receiving target for ordinary
T-Rux topology. Keep the standalone Delaunay, reciprocal-slot and unique
face and edge controls. The DFND layout remains a working example that
may change.

The opt-in receiver measures T-Rux against SciPy/Qhull and independent
physical references. Preserve the geometry, identity and connectivity
requirements in the [receiving contract](https://git.uibcdf.org/MolI/topomt/src/branch/main/devguide/DFND/trux_receiving_contract.md).
Review the following experiment before changing the production consumer.

The [standalone issue 1 replay](ties.md) tests the nine strict refusals
and an optional ordinary subdivision. It also measures single-worker
allocation reuse. Consumer graph semantics remain open.

1. Agree on row identity and tie handling with the TopoMT maintainers.
   Exercise ordinary Delaunay on centers in nm. Keep sorted tetrahedra for
   residence calculations and oriented rows for neighbor columns. Use a
   nontrivial local-to-global atom map and frames with varying geometry.
2. Retain the existing backend as a selectable reference. First measure
   changing only the triangulator. Then consume reciprocal slots in place
   of the reverse neighbor search, compute each gate once using
   `faces.vertices`, scatter it through `faces.ids - 1` and consume
   `edges.vertices` and `edges.ids` directly. Time each change separately.
3. Check boundary faces, atom supports, graph connectivity, gates,
   intrusion flags, residence classifications, component memberships,
   accessibility queries and stable identities. Resolve numbering and
   attribution before enabling an adapter. Include failure and fallback
   timings. A changed atom support or threshold decision blocks adoption.
4. Require a repeatable reduction in **time to a usable DFND graph** on
   representative inputs and repeated frames. Report peak RSS, setup and
   query times separately. Profile the remaining cost if construction
   accelerates but graph creation stays flat. Avoid making a consumer
   default based on a topology microbenchmark.

## Candidate 3D interpolation use

The [locator](profiles.md#repeated-3d-queries) provides interior supports
and explicit outside markers. A future LinDelInt evaluation should
compare source ID mapping, tie handling, projections, affine and
non-affine fields and adjoints. Time complete map preparation separately
from applying an existing map. Leave its 2D and exact recovery paths intact.

## 4. Robustness and resource limits

Independently review error bounds, adversarially exercise coplanar hull
insertions, and define a deterministic contract for exact co-power sets
before broadening the currently strict rejection behavior. Compare an
explicit tie policy to consumer recovery. Track the fraction of declined
requests and their cost. Replace fixed size limits only after checking
index overflow, worst-case growth, allocator failures and cancellation.
Test reuse of workspace across frames with changing atom counts, ordering
and weights. A rejected frame must leave no state in the next result.

## 5. Execution modes

Run the [performance and efficiency comparison](evaluation.md#performance-and-efficiency-by-execution-mode)
on standalone ordinary and weighted workloads. The [profile comparison](profile_results.md)
covers a serial constructor and initial general CPU runs with two and
four workers. Partitioning, selected output work and queries can run
concurrently. The [two-thread measurements](pair_results.md) cover
independent constructors and an experimental single-mesh route with
overlapped orientation checks. The [first spatial implementation](spatial_results.md)
constructs one mesh on two or four workers. It separates independent
cavities using snapshots and processes crossing cavities after each
merge. The [region comparison](region_results.md) measures the effect
of one fewer copy, projected median cuts and cell ownership by vertex
votes. The [predicate study](predicate_results.md) separates partition,
walk, merge and worker timings and measures indexed filters on the same
schedules. The [dispatch study](dispatch_results.md) measures visits,
conflict tests and worker placement. It uses previous local completions
to prioritize independent work. The [mesh filter study](filter_results.md)
measures serial boundary replay with unchanged retry counts. The
[emission study](emission_results.md) isolates reciprocal checks and
row construction on ordinary and weighted meshes and reduces the
cost of unique faces and edges. The [weighted output study](regular_results.md)
splits reciprocal checks and canonical key preparation across existing
workers and compares complete requests on two CPU sets. The
[power determinant study](cofactor_results.md) reduces arithmetic in
all CPU constructors, including deferred insertions. Combining density
levels reduced copying but increased retries. Keep the current barriers.
The [cavity traversal study](flood_results.md) removed immediate
backtracking and preserved first visits and exact tie diagnostics.
During replay this saved 23.75% of stack pops. The [boundary comparison](boundary_results.md)
retains a separate pass and compacts exposed faces in small groups.
The [cone study](cone_results.md) keeps the original rank lookups and
specializes assembly by edge table once per cavity. The
[orientation study](orientation_results.md) keeps immediate checks
and the two-thread pipeline. Both predicates read the sign bit after
a strict error test. The [walk study](walk_results.md) reuses
differences and cross products during construction. Its phase timings
showed no stable size threshold for a separate four-worker schedule.
The [job study](jobs_results.md) measures per-worker completion and
replay. Keep the two-region join and the current four-region iterator.
A narrower projected interval with nearby directions lowered four-worker
retries by 2.99% but saved only 0.06% on complete weighted calls.
The [retry study](retry_results.md) found that only 6.43% of four-worker
weighted replay tests had matching earlier inputs. Keep the query as
the common subtraction origin. Skip the per-vertex caches.
Next, separate the cost of local bounds from exact recovery by input
scale. Measure the impact on the distant-site control and on small
four-region requests. Preserve failure order and all tie witnesses.
Run the [mode matrix](mode_results.md) when revising the predicates.
The single and mixed filters need a reviewed error bound and tests of
other geometric predicates before considering a public precision option.
Retain independent CPU, GPU and hybrid evaluations.

| Mode | First experiment | Evidence required to keep it |
| --- | --- | --- |
| One CPU core | Profile walks, predicates, cavity matching and table emission. Compare insertion schedules. | Best complete serial output, checked against independent controls. |
| Two dedicated CPU threads | Use one serial constructor per frame. Check unequal sizes and the cost of concurrent scratch space. | Beat the serial and general two-worker references at comparable latency or throughput. |
| General multicore CPU | Compare spatial insertion with bounded batches of independent frames. Reduce snapshot cost and the number of deferred sites. | Sweep 1, 2, 4 and admitted larger counts. Report memory per worker, repair rate and scaling on single and multiple frames. |
| One GPU | Prototype parallel candidate generation, predicate filtering or topology emission with minimal host support. | Include allocation, transfer, synchronization and exact recovery. Identify any host computation and thresholds by size. |
| CPU plus GPU | Divide certified work explicitly between GPU batches and host verification or repair workers. | Beat the best admissible single-device route after all transfers and coordination. Include host thread count and peak device memory. |

All modes use the same scientific definitions and oracle sets. Each can
choose its own representation and scheduler. Independent frames increase
throughput without proving lower latency for a single mesh. Never classify
a CPU build as GPU based on device availability. Use explicit worker
budgets and only idle, authorized GPU capacity on shared machines.

### First device experiment and next decision

The [power replay](device_results.md) shares a single FP64 predicate
between CUDA, OpenCL and SYCL. All three ran on the same NVIDIA GPU.
Whole-trace throughput is promising, but the serial walk typically
asks about 40 cells per insertion. Even one device round trip per site
cost far more than replay on one CPU thread. Keep the walk local.
The `gpu` and `hybrid` routes remain [unimplemented](profiles.md).

The [construction and face experiment](construction_results.md)
counted and checked one opposite vertex per interior face of a completed
mesh. Four CPU workers built the mesh. CUDA mixed precision was faster
than four host workers for that pass on all four fixtures. Whole-call
results varied. Device setup cost more than the savings on a single call.

The [full certificate experiment](certificate_results.md) compared
the same changing proposals with OpenCASTp's plane-based method.
Prioritize direct CPU predicates and on-demand planes in an independent
consumer trial. Check the original exact certificate, full feature
outputs and whole-request latency before adoption. Keep the production
verifier independent of the constructor. The hybrid pass did not repay
initialization in either four-worker series of 48 calls. Revisit if a
consumer already has data resident on the device, or for longer
sequences with a measured benefit over the best host route.

For construction, compare independent regions or frames and resident
device work. Recheck affected neighborhoods before committing concurrent
changes. Preserve the tie policy. Identify CPU work in each experiment
and qualify hybrid construction separately from device construction.
An experiment with extra cores available only to the driver is still
a device replay. Keep an optional Rust host and CUDA Driver API path
under consideration for integration, as used in OpenCASTp.

The [resident CUDA experiment](resident_results.md) now builds independent
small meshes with oriented cells and hidden sites. Retain the CPU path
for individual requests. [Cached spheres and compact queues](exclusion_results.md)
reduced power evaluations and retries on QN and 5CNA. The
[projection study](slabs_results.md) found that deferring vertex
loads improved large batches more than either spatial index.
Retain the tagged scan and [online vertex search](local_results.md)
as controls. The [wide CUDA experiment](hints_results.md) prepares
candidate sites across queries and constructs both complete prepared
inputs.
The [cooperative CUDA study](stream_results.md) tests concurrent
cavities in one mesh and reuse across updates. Keep two performance
objectives for TopoMT and OpenCASTp. Measure end-to-end latency for
one arriving frame, and completed frames per second for a trajectory
chunk. Share immutable weights, validate particle order in the consumer
and rebuild each mesh independently. The [combined batch experiment](grid_results.md)
shares a cooperative grid between frames and measures two pinned
transfer slots. The [chunk study](chunk_results.md) tests occupancy
limits and group sizes on synthetic displacements of two structures.
The [wider grid study](span_results.md) tests up to 256 simultaneous
proposals for large meshes. It improves latency on 8GLV QN when one
frame has the GPU to itself. The [hybrid trial](collect_results.md)
measures both that change and the time to return owned cells and
hidden IDs. Test the combined path on more structures and permutations.
Next test real trajectories, sustained operation, long-term candidate
quality and transfer budgets on additional devices.
[Earlier cell reads](fetch_results.md) reduce insertion time and
the [capacity measurements](fetch_results.md#session-capacity) show a
trade-off between reservation size and update latency on QN. Check
longer streams before setting a policy for individual updates.
The [round vote experiment](round_results.md) reduces synchronization
for individual double and mixed updates. Qualify chunk throughput
separately for each input and host assignment before adopting it.
The [multi-frame completion study](finish_results.md) reuses the
next proposal barrier to count finished frames. Keep this option
experimental. The [dispatch comparison](split_results.md) selects
separate compiled kernels for individual calls and batches in the
same session. The SM 75 wave code matches each parent. Test stable
device load with continuous input and occasional individual calls
before selecting a default. Separate timer variation at session
boundaries from changes in measured device work.
The [spatial insertion experiment](scatter_results.md) reuses an
index map on the GPU. Keep the input-order control and evaluate
the cost of planning on long real trajectories in file order.
Track deferrals and changes in candidate quality over time. Measure
whether a new map repays its cost before considering periodic updates.
The [host planner comparison](planner_results.md) tests faster
construction of the same map. Measure session allocation separately
from the first transfer before changing how the device is opened.
Keep the reference planner for precision boundaries and cold starts.
The [capacity comparison](capacity_results.md) measures opening
without pinned slots and the cost of deferring them to the first
pipelined chunk. The [saved trajectory comparison](real_stream_results.md) includes
short real villin and rhodopsin series with fixed weights and three
precision modes. Qualify the policy next on representative larger
consumer selections and compare complete consumer requests.
The [compact transfers](transfer_results.md) cut the pinned payload
in half. Test longer sessions with the adaptive hybrid policy before
selecting group sizes. Keep CPU ownership of frames fixed in controls.
The [worker comparison](worker_results.md) found the largest benefit
during calibration on QN. Keep the previous policy for comparison on
long streams, especially on 5CNA where later chunks became slower.
The [calibration study](rate_results.md) separates the first assignment
from later CPU costs. Keep both worker policies for a test with longer
fixed-size streams and held-out trajectories. Check recovery after a
change in host load and count runs where all later calls stay on the GPU.
The [fixed-size study](steady_results.md) tests repeated batches and
explicit changes to the CPU pool. Next measure longer held-out streams
under unannounced contention. Compare resizing with restarting the
estimator at each change and account for cold workers on return.
The [automatic study](adaptive_results.md) estimates available CPU
service from input checks. The [startup study](overlap_results.md)
tests recovery when all three workers return.
The [CPU round study](rounds_results.md) measures the time left
after device service.
The [placement comparison](placement_results.md) changes CPU
affinity for chunk service. Measure long streams with a stable
worker pool and assess the benefit of learning the cost of a
second round from actual completion times at each CPU budget.
Check longer streams under memory
pressure and competing tasks before selecting a default.
Validate exported adjacency and
concurrent CPU+GPU construction before choosing a public route.

### Input and arithmetic precision

Keep prepared binary64 buffers and the original integer fallback.
[Input rounding](precision_results.md) changed the actual cells for
ordinary and weighted QN. A future binary32 input option should treat
the supplied values as authoritative. Widening those values is exact.
Require an explicit choice before discarding any input bits. Separate
input storage from the choice of predicate arithmetic.

Keep the CPU insertion filter in double precision. The
[full CPU comparison](construction_results.md#full-rust-construction)
showed a 5.6% median paired regression with the mixed first pass.
Keep the [mixed filter](precision_results.md#cuda-replay) available
for experimental independent device batches. Require a
reviewed binary32 error analysis, scale and underflow controls, and
exact recovery from the original bits before admitting any route.
Retain full double precision as a candidate for small batches. Test
orientation, cavity decisions, ties and final connectivity separately
before using mixed precision during construction.

The [OpenCL matrix](opencl_results.md) now exercises single, double and
mixed power decisions. The query-first order reduced FP32 deferrals on
all four molecular traces. Keep both orders in the replay controls.
Measure the mixed pass on a resident workload with independent queries
and include exact repair, synchronization and all client costs. Do not
choose a constructor route from predicate timings.

### Portability beyond NVIDIA

Keep execution mode (GPU or hybrid), hardware provider and requested
outputs independent.
Keep CUDA contexts, streams, allocators and launch details private to
the provider. The common Rust layer should describe work in terms of
site indices, prepared arrays, candidate batches, certified signs and
unresolved cases. Share the scientific contract, exact predicates,
tie handling and reference tests. Keep the choice of device layout
and scheduling inside each implementation.

The CPU path must build, import and run without a device SDK or driver.
Include a CPU-only installation check and a check for an explicitly
requested unavailable accelerator. Report the selected hardware and
where work ran. Preserve explicit failures for unsupported requests.

Use CUDA as a reference and test SYCL first for large independent
batches where hardware and compilers are available. Keep OpenCL as
a comparison, especially for transfer and synchronization behavior.
Reuse the [same cases](../benchmarks/device/README.md) on a non-NVIDIA
GPU before choosing a portable implementation. The current SYCL runner
uses CUDA for device identity. Replace this check with a verified
target-specific selector for each new provider. Consider HIP or Metal
when user demand and access to hardware justify another implementation.
Prototype the same ordinary and weighted batches on the target.
Verify precision and error bounds for its compiler and arithmetic,
measure the unresolved fraction and
compare complete calls with the best CPU route on that same machine.
Qualify GPU and hybrid execution separately for each provider. These
are candidates for evaluation, with no current device support claim.

## 6. Admission and delivery

Finalize API vocabulary, error types, dependency bounds, attribution,
provenance and supported environments before release. Record which
consumer tested which revision and installed artifact. Keep fallback
explicit and test it under absence, numerical rejection and resource
exhaustion. Publish performance claims only for executed configurations.
