# Implementation plan

The objective is faster, correct **consumer results** with bounded memory.
Each milestone below has an independent exit test. Implementation, adoption
by a consumer and release qualification are separate decisions.

## 1. Standalone one-core baseline · implemented, qualification in progress

- Keep a Rust library without a Python requirement. Expose typed arrays
  through an optional PyO3 build. Supply ordinary oriented adjacency and
  optional unique tables for DFND, canonical weighted cells and hidden
  sites for OpenCASTp.
- Retain the best measured serial candidate. Compare it against SciPy/Qhull,
  the previous TetraRex experiment and, when available, an independent
  regular triangulator. Change one algorithmic choice per comparison.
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

On 15 December 2026 we deferred integration while TopoMT evaluates its
scientific concepts. TopoMT remains a primary design target. Continue
standalone tests and benchmarks of ordinary Delaunay, reciprocal slots,
faces and edges in TetraRex. Treat the current DFND layout as a working
example that may change.

Revisit the adapter when the TopoMT team has settled the relevant geometry,
identity and connectivity requirements. Review the following experiment
against those decisions before changing the consumer. Work on robustness
and execution modes can proceed in the meantime.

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
workers and compares complete requests on two CPU sets. Next, measure
the remaining cost of deferred insertion and region imbalance on
weighted meshes. Test whether the work can be distributed more evenly
while keeping full link checks, exact recovery and canonical ordering.
Track total CPU time alongside latency.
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

### Proposed first NVIDIA experiment

Evaluate optional CUDA C++ kernels compiled with `nvcc` and a Rust host
using the CUDA Driver API. OpenCASTp already uses this arrangement in
`rust/cuda`. Keep TetraRex CPU builds independent of the CUDA toolkit
and retain the same prepared-array interface. This is a proposal.
The `gpu` and `hybrid` routes remain [unimplemented](profiles.md).

Start with batches of independent candidate cells and orientation or
power tests during construction. Use both ordinary and weighted inputs.
Measure how many candidates can be collected before the mesh needs
their answers. Give each batch a consistent mesh snapshot and recheck
any affected neighborhoods before committing insertions. Only trust
signs certified for the actual device arithmetic. Route uncertain signs
through the existing exact predicates and preserve the tie policy.

First measure the hybrid case with Rust workers handling insertion,
conflicts and exact recovery. Charge all staging, transfers, waits,
repairs, final output and teardown. Test a separate GPU route with
resident mesh data and minimal host support only when the device can
perform construction. Record host work explicitly. A predicate kernel
alone establishes no GPU triangulation speedup. Compare with the best
validated CPU schedule for each profile.

### Portability beyond NVIDIA

Design the boundary during the first CUDA experiment. Keep execution
mode (GPU or hybrid), hardware provider and requested outputs independent.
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

After measuring the NVIDIA GPU and hybrid routes, choose the next
target by user demand, access to representative hardware and the cost
of testing it. Consider HIP for AMD, Metal for Apple silicon and SYCL
for Intel. Before committing to a port, prototype the same ordinary
and weighted batch on the target. Verify precision and error bounds
for its compiler and arithmetic, measure the unresolved fraction and
compare complete calls with the best CPU route on that same machine.
Qualify GPU and hybrid execution separately for each provider. These
are candidates for evaluation, with no current device support claim.

## 6. Admission and delivery

Finalize API vocabulary, error types, dependency bounds, attribution,
provenance and supported environments before release. Record which
consumer tested which revision and installed artifact. Keep fallback
explicit and test it under absence, numerical rejection and resource
exhaustion. Publish performance claims only for executed configurations.
