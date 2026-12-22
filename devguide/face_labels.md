# Labels for final ordinary Delaunay faces

20 December 2026 · [T-Rux #3](https://git.uibcdf.org/MolI/trux/issues/3) ·
[TopoMT receiving contract](https://git.uibcdf.org/MolI/topomt/src/branch/main/devguide/DFND/trux_receiving_contract.md)

On ordinary binary64 coordinates, request `face_labels` alongside any
other desired outputs. The flag includes the unique face table. Python
returns a `LabeledFaces` tuple for this selection, with the usual sorted
`vertices` rows and one-based `ids` plus a `labels` array aligned with
`vertices`. The Rust `Outputs::FACE_LABELS` flag returns the corresponding
`Triangulation::face_labels`.

| Byte | Geometric classification |
| --- | --- |
| 0 | Intrinsic interior face between cells with different circumspheres |
| 1 | Interior subdivision face between cells with a common empty sphere |
| 2 | Face on the hull |

During face-table emission, test the actual opposite site of an interior
face once, on first ownership. Verify that both reciprocal slots refer
to the same face. The original, unperturbed in-sphere predicate uses
filtered arithmetic and integer recovery to distinguish exact equality.
A strictly interior opposite site yields an engine consistency error.
Symbolic construction continues to collect its own tie trace. Components
across faces marked 1 recover the parent supports in a conforming mesh
when the caller needs them. TopoMT owns the interpretation of dry
contacts, wet patches, passages and probe ownership.

## Independent checks and measured cost

The exact oracle expands ordinary lifted determinants on dyadic integer
coordinates. Small cases include a tetrahedron, a shared face with one
ULP of perturbation in each direction, a cube and two adjacent
cospherical groups with different spheres. Independent lower-hull
enumeration checks the resulting parent supports. The Python suite
passed 225 tests, including opt-in, weighted refusal, topology identity,
symbolic-order and CPU schedule controls.

| TopoMT fixture | Site count | Faces | Cospherical interior faces | Parent supports | Shared tetrahedra across key orders |
| --- | ---: | ---: | ---: | ---: | ---: |
| separated_gates | 6 | 12 | 0 | 4 | 4 / 4 |
| rough_surface | 75 | 531 | 112 | 141 | 141 / 237 |
| parallel_passages | 16 | 68 | 8 | 20 | 20 / 28 |
| twin_hexagonal_pores | 128 | 992 | 240 | 224 | 317 / 452 |

Coordinate priority and input site-key priority yield identical parent
supports in each fixture. Separated gates records two construction tie
events with each policy and zero cospherical faces in the final mesh.

| TopoMT molecular frame | Face labels | Topology median | Topology with labels median | Extra result bytes |
| --- | ---: | ---: | ---: | ---: |
| 3PTB | 22,261 | 6.97 ms | 7.70 ms | 22,261 |
| 5CNA | 104,063 | 35.88 ms | 39.23 ms | 104,063 |

Both molecular inputs had zero cospherical interior faces. Seven
alternating pairs on one CPU measured construction and output
materialization on the same binary. The timings exclude file input,
verification and result release. The [raw records](evidence/face_labels.jsonl)
include per-pair times, coordinate digests and peak RSS across the
process, including verification. The isolated native image was
`02c008f3a533f92a7ce7da21633b28b7aea1d70f9278de97802b12227cf4db36`.

Run `python benchmarks/face_labels.py COORDINATES.npy` from the checkout
with the tested extension. Use `--symbolic` to compare the two key
policies. The files contain contiguous binary64 coordinates in nm,
prepared with the standard non-hydrogen selection from the TopoMT
receiving runner and the corresponding synthetic PDB frames. T-Rux
only consumes the coordinate arrays.

## TopoMT receiving trial

The [receiving records](evidence/face_labels_dfnd_receiving.json) use the
unmodified TopoMT runner with the isolated T-Rux build and an ABI 1
clipping companion compiled from the same source revision as the earlier
SciPy reception. Both compiled extensions were on a process-local
import path. The runner consumes T-Rux's cells and neighbor rows in
DFND. Face labels were verified separately on the same prepared inputs.

3PTB, 5CNA and separated gates matched the saved SciPy reference for
prepared-input and normalized-mesh digests, component-support digests,
wet and dry region counts, openings and the public feature inventory.
Separated gates used the symbolic mesh and matched both anchor passage
states, with passage at 1.0 Å and separation at 1.4 and 1.6 Å. This is
an isolated receiver check of three fixed cases.

On 5CNA, the measured T-Rux topology took 37.3 ms, followed by 7.01 s
for receiver preparation and 46.62 s for the strict DFND query. These
are one-shot observations. The largest workloads in that request are
inside the receiver and query. For the next TopoMT intake trial, measure
direct consumption of reciprocal slots, faces and edges before making a
provider-speed claim for the whole graph.

To replay, use TopoMT's `devtools.benchlab.trux_receiving` with
`--provider trux`, one CPU and explicit Rust clipping. Select
`--tie-policy symbolic` for separated gates. Use the recorded coordinate
selection and compare both provider receipts and all graph fields against
the saved SciPy experiment. Record the exact clipping binary separately.

## Receiving checkpoint on Forgejo main base

The focused restoration was tested on top of
[`956cab2`](https://git.uibcdf.org/MolI/trux/src/commit/956cab29341fd6374958fda52efcc526785fdb7b)
on Ixtlilton in `MolI_dev@3.14` using an isolated Rust release build.
The verified native SHA-256 was
`46e3cc4a21d061d9dfe74c483b7b9c1ba12fb9180a5d4dc2ea4b35b076e12db9`.
All 216 Python tests and 41 Rust library tests passed. The Python tests
included the existing incident locator and the independent face-label
controls.

The existing TopoMT receiver at `eb9c4be712bc7377ca781fffdd02186f70adca71`
matched the recorded 0.1.0 signatures when the optional output was
requested. `separated_gates` still had two construction events and zero
final cospherical interior faces. Both `rough_surface` orders still
reported 112 cospherical interior faces and the same 141 parent supports.
[Receiving receipts](evidence/face_labels_main_receiving.json) ·
[TopoMT #198](https://git.uibcdf.org/MolI/topomt/issues/198)
