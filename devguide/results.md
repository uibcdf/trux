# First single-core measurements

15 December 2026 · Linux x86-64 · Ixtlilton · Intel Xeon E5-2630 v4

**The algorithm and the output contract both matter.** Changing only
the Rust data structure and insertion schedule reduced the median time
by 42.5% on QN and 46.6% on 5CNA. Bypassing extra NumPy work increases
the advantage for topology preparation. The first full DFND construction
test showed no meaningful benefit from replacing the triangulator alone.

## What accounts for the improvement?

[Six timed rotations per variant](evidence/strategies.jsonl) after a
warm-up used the same Rust compiler, input arrays, predicates, output
schema and one CPU. All three versions returned the same canonical
tetrahedra and passed reciprocal adjacency and face ownership checks.

| Ordinary input | Sites | Hash table, median order | Local table, median order | Local table, rounds |
| --- | ---: | ---: | ---: | ---: |
| 5CNA | 7,232 | 87.9 ms | 55.2 ms | 46.9 ms |
| 8GLV chain QN | 36,193 | 478.5 ms | 308.4 ms | 275.1 ms |

Local edge matching reduces the number of general hash operations.
Inserting a sparse sample first and filling gaps changes which cells a
walk visits and which cavities are built. These comparisons isolate two
specific changes in a single language. They do not estimate an intrinsic
Rust versus C speed difference. The SciPy comparison also changes the
algorithm, library interface and returned data.

## Time to delivered mesh data

[Medians from four alternating pairs per row](evidence/timings.jsonl).
Each row has its own warm-up. All rows include cells and neighbors.
The tables include reciprocal slots. The reference uses SciPy Delaunay
with NumPy reconstruction only for the requested extra outputs.

| Input | Output | SciPy/Qhull + required NumPy | TetraRex | Ratio |
| --- | --- | ---: | ---: | ---: |
| 5CNA | Basic mesh | 145.0 ms | 52.6 ms | 2.76× |
| 5CNA | With unique faces | 355.5 ms | 50.4 ms | 7.05× |
| 5CNA | With unique faces and edges | 632.3 ms | 66.9 ms | 9.45× |
| QN | Basic mesh | 991.5 ms | 275.0 ms | 3.61× |
| QN | With unique faces | 2,286.2 ms | 289.5 ms | 7.90× |
| QN | With unique faces and edges | 3,851.6 ms | 414.3 ms | 9.30× |

The output contained 48,060 and 245,351 finite cells respectively.
The largest combined process peak was 208,932 KiB including checks and
both methods. Small differences across separately timed rows can reflect
noise. In particular, the 5CNA medians do not establish that producing
faces is cheaper than omitting them. These are warm array-to-array
measurements on a shared machine.

## Time to a TopoMT graph

The final [DFND probe](../benchmarks/dfnd.py) used the first 1,024 sites
of 5CNA, 6,469 cells, one warm-up per method and six alternating pairs.
Median graph construction was **863.5 ms** with the reference and
**869.5 ms** with TetraRex. The ranges overlap (847–922 and 840–917 ms).
The probe replaced only the source of cells and neighbors. TopoMT still
reconstructed the face and edge tables, searched for reciprocal slots
and ran all downstream geometry. Normalized neighbors, sites, atom map,
gates, intrusion flags, residence, centers, kinds and solvent estimates
agreed under the [test protocol](evaluation.md). There is no demonstrated
graph speedup, production integration or full query equivalence yet.

This experiment used a local TopoMT tree with existing uncommitted work
based on `5ff4aecf1bde74664952618cb5c4e7d776edaae6`. The observed
`topomt/dfnd/graph.py` SHA-256 was
`5934febe77ed4b098413893fb76a2720ba01c18add8042ec348cc3dc23ed38cb`,
and `topomt/delaunay_mesh.py` was
`2850b2ef93b0f42cb74730e3d72ad41df50d84bcb7e30925220890eea3795e57`.
The probe did not write consumer source. Repeat against a pinned consumer
revision and [test consumption of native tables](plan.md) before adoption.

## Correctness and build record

- Four Rust tests and 22 Python tests passed. The same 22 passed from
  a separately built and installed local wheel. Rustfmt, Clippy and Ruff
  checks passed. A separate smoke test with PyUnitWizard's standard
  length set to pm used explicit nm, Å and Å² conversions and preserved
  the original policy.
- [Independent controls](evidence/controls.jsonl) matched SciPy on 360
  generated clouds in each mode. All eight previously recorded cell
  digests matched for 5CNA, 2HGR, IH and QN with and without weights.
  OpenCASTp's local `powertet_oracle_2026_12_15.jsonl` had SHA-256
  `1b35df1a264925bbee4f02a6d75a59e539ecf47eb1870c3ca7ae0b8f43273bab`.
  These are cell checks. Full OpenCASTp certification, recovery and
  analysis timings remain open.
- Rust 1.100.0, Python 3.14.10 in `MolI_dev@3.14`, NumPy 2.5.5, SciPy
  1.18.1 and local Pytest Receptor `1.2.3+6.g4687c72`. Manual source
  tests and timings ran with native threads limited to one, pinned to
  logical CPU 18. Separate low-priority Cargo builds used two workers.
  No GPU was involved.
- [Source checksums](evidence/sources.sha256) identify the measured
  implementation and scripts. Timed source extension SHA-256
  `a6fcf09e69c3aace93b0d56dc67a805e06f4fe2f2a5e07894bfb154e3fec0c8a`.
  The separate CPython 3.14 wheel had SHA-256
  `916e103458adeefd94a0370d42434f30bb8a9e8fbd06a219b2a16ad697977f10`
  and its loaded extension had SHA-256
  `550ae8b9a2794e91361556e7623c756b73a555a47a52383b25353a81151f9733`.
  The wheel was a local test artifact. No release or compatibility
  outside the measured configuration is implied.

## Installed T-Rux comparison on 16 December 2026

The [installed CPU wheel](hybrid_results.md#validation-and-package-identity)
built from revision `126158f` ran on Ixtlilton, pinned to logical CPU 12.
The [four paired series](evidence/topology_0_1_0.jsonl) record Python
3.14.10, SciPy 1.18.1, NumPy 2.5.5, input and native digests and timings.
Each row gives medians in milliseconds from four alternating pairs after
a warm-up. Compare within a row. Host load and affinity can vary between
studies.

| Ordinary input | Requested data | SciPy/Qhull with any extra NumPy work | T-Rux | Ratio |
| --- | --- | ---: | ---: | ---: |
| 5CNA, 7,232 sites | Cells and neighbors | 177.23 | 31.50 | 5.63× |
| 8GLV QN, 36,193 sites | Cells and neighbors | 1,219.29 | 186.19 | 6.55× |
| 5CNA, 7,232 sites | Full topology | 811.11 | 37.95 | 21.37× |
| 8GLV QN, 36,193 sites | Full topology | 4,603.39 | 220.81 | 20.85× |

The [harness](../benchmarks/topology.py) times calls on prepared
float64 arrays. For cells and neighbors the reference calls SciPy
Delaunay directly. T-Rux also generates reciprocal slots internally.
Full topology adds reciprocal slots and indexed unique faces and edges.
NumPy builds these on the reference side, so the larger ratios include
the cost of this particular reconstruction. Canonical tetrahedra agreed
for both inputs and both requests. The harness verified adjacency and
requested tables outside timing and checked repeatability on each call.
The [earlier graph experiment](#time-to-a-topomt-graph) illustrates why
an application must actually reuse those tables to benefit. Weighted
construction, other triangulators and application speed require separate
comparisons.

To repeat, use the installed wheel and the prepared arrays described
in the [evaluation protocol](evaluation.md), with native
thread counts limited to one. Run from the benchmark source directory
containing the `benchmarks` package and verify the loaded extension digest.

```bash
for input in "$a" "$b"; do
    taskset -c 12 python -m benchmarks.topology --rounds 4 --angstrom-npz "$input" --raw
    taskset -c 12 python -m benchmarks.topology --rounds 4 --angstrom-npz "$input" --faces --edges
done
```
