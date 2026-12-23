# T-Rux development checkpoint — 23 December 2026

T-Rux provides standalone ordinary and regular 3D triangulation and
exact geometry for prepared inputs. TopoMT is the first integration
priority. T-Rux owns mesh construction, reciprocal topology, exact
location, and reusable geometric primitives. TopoMT owns the DFND
scientific model and OpenCASTp owns its independent CASTp workflow.
[Integration plan](plan.md) ·
[OpenCASTp checkpoint](https://git.uibcdf.org/MolI/opencastp/src/branch/main/devguide/development_checkpoint_2026_12_23.md)

## Published source and consumer state

- The internal tag [0.1.0](https://git.uibcdf.org/MolI/trux/src/tag/0.1.0)
  identifies `5c09236`. Merge `fe78ba2` joins that development line and
  the published Forgejo line through `0aedd055`. It includes the CPU
  ordinary and regular APIs, closed-cell incidence with exact-zero masks,
  final cospherical face labels, and insertion-only weighted tie recovery
  with strict final certification. The Rust API also exposes closed
  lattice searches and exact homogeneous normalization with documented
  integer limits and wide alternatives.
  [Incidence](incident_location.md) · [Face labels](face_labels.md) ·
  [Weighted ties](ties.md#weighted-insertion-and-final-supports) ·
  [Exact geometry](exact_geometry.md)
- TopoMT retains SciPy/Qhull as its triangulation reference and T-Rux as
  opt-in. The clipper can independently link the published exact
  primitives at `0aedd055`. Its 19 receiving runs reproduced the archived
  results. With the SciPy/Qhull mesh fixed, the complete medians were
  60.093 → 52.063 s for 5CNA and 4.972 → 4.771 s for 2PK4. The independent
  dry-face change in TopoMT preserved 93,028 ordered 5CNA rows and also
  accelerated its SciPy-based path.
  [TopoMT #198](https://git.uibcdf.org/MolI/topomt/issues/198) ·
  [T-Rux #10](https://git.uibcdf.org/MolI/trux/issues/10) ·
  [T-Rux #11](https://git.uibcdf.org/MolI/trux/issues/11) ·
  [PR #12](https://git.uibcdf.org/MolI/trux/pulls/12)
- OpenCASTp has a frozen one-core weighted receiver with complete scientific
  comparisons, plus live and chunk experiments. OpenCASTp owns admission
  of the weighted provider to its maintained workflow.
  [Weighted handoff](https://git.uibcdf.org/MolI/trux/issues/5) ·
  [Tie handling](https://git.uibcdf.org/MolI/trux/issues/6) ·
  [Trajectory integration](https://git.uibcdf.org/MolI/trux/issues/7)

## Evidence to pick up with TopoMT

- The December 23 wide-cutoff prototype extends the owner power route from
  u128 to guarded 132-bit cutoffs with exact BigInt fallback. On 858
  archived 5CNA supports, exact ordered owner rows and native geometry
  matched and the native clock fell from 7.24 to 2.54 s. Two paired live
  three-probe 5CNA sweeps took 106.75 → 91.30 s and 106.42 → 92.67 s after
  fixed mesh preparation. All 15 paired cuts matched and the new route was
  inactive on 2PK4. The tested extension is a patch on PR #14 revision
  `f4eb94b2`. Its build manifest, patches, controls and phase clocks are in
  `/fast_data_2/MolI/topomt/local_data/benchlab/trux-fixed-cutoff-2026-12-23/`.
  [T-Rux #13](https://git.uibcdf.org/MolI/trux/issues/13) ·
  [PR #14](https://git.uibcdf.org/MolI/trux/pulls/14)
- A prepared dense lineage replay on 5CNA found the same 218 links and
  per-provider scientific outputs. In one measurement per provider, the
  totals were 162.63 → 78.51 s with SciPy/Qhull and 169.36 → 79.35 s with
  T-Rux. The graph reprobes still occupied about 73 s. A separate native
  sweep-cache pilot had 99.7% reuse, measured 106.32 → 105.32 s, and added
  about 68 MiB of peak RSS. Retain that cache as an experiment. Receipts
  are under the same `benchlab` root in
  `trux-capacity-sweep-2026-12-22/public-replay/` and
  `trux-native-sweep-cache-2026-12-22/`.
  [TopoMT #201](https://git.uibcdf.org/MolI/topomt/issues/201) ·
  [T-Rux #15](https://git.uibcdf.org/MolI/trux/issues/15)

## Resume here

1. Follow TopoMT's receiving review of the bounded arithmetic in #13 and
   the prepared graph in #201. Reproduce the guarded fallback and inclusive
   cutoff, preserving exact owner order, support geometry, dry records,
   and the public projection. Use the clipper phase clocks to select the
   next experiment. The 5CNA one-cut diagnostic attributed 2.85 s to the
   face ring and 1.80 s to active tetrahedron intersections and polygon
   reconstruction. TopoMT owns decisions about the clipper and graph.
2. For OpenCASTp, retest the weighted handoff with the merged source, the
   strict Qhull reference and the public feature comparisons. Carry fixes
   that belong to the triangulator or geometry contract in T-Rux.
3. Maintain the standalone CPU reference, specialized pair and general
   worker routes. Qualify CUDA and CPU+GPU separately against the best
   CPU route for each output request, including precision, recovery,
   setup, transfers and result delivery. Fixed-weight live updates and
   ordered frame chunks have distinct latency and throughput checks.
   [Execution plan](plan.md#5-execution-modes) ·
   [Precision evidence](precision_results.md) · [Streams](stream_results.md)

Manual source checks run on Ixtlilton in `MolI_dev@3.14`. For consumer
work, record `trx.provider_info()` and any linked companion revision.
The editable's native artifact has its own build identity independently
of the checkout. Use a separate Cargo target for each source tree.
The pause publishes source and evidence to private Forgejo. Installed
candidate qualification, Conda publication and hosted CI remain deferred.
[Benchmark reproduction](../benchmarks/REPRODUCE.md)

## Checkpoint validation

On Ixtlilton in `MolI_dev@3.14`, the merged source passed 50 Rust library
tests and 231 Python tests against a fresh CPU release-mode extension in
an isolated import directory. The tested native SHA-256 is
`91762b2e7c4e1c91ce6a81f10b770c08ed4e8a27012e14ebb42b521eb896470d`.
Ruff lint and format checks passed. The tests exercised the source
checkout's CPU contracts. The device timing reports above retain their
original revisions and native digests.
