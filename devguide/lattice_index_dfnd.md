# Exact lattice range queries for TopoMT DFND

22 December 2026 · [T-Rux #10](https://git.uibcdf.org/MolI/trux/issues/10) · [TopoMT #198](https://git.uibcdf.org/MolI/topomt/issues/198)

In the current 5CNA replay, TopoMT spends about half of the full query
in local DFND partitions. An isolated timing probe on the same requests
attributed 11.92 s to owner discovery and 10.90 s to clipping and
assembly. The separate lower-power queries took 0.64 s. These timings
come from a single instrumented run.

The prototype builds one immutable Rust `LatticeBoxIndex` for the
frame. Its box and equal-radius ball-union queries use closed integer
comparisons and preserve caller IDs. For support owners, let `upper`
be the minimax corner power and `largest_weight` the largest squared
expanded radius. A qualifying site is within squared distance
`upper + largest_weight` of at least one support corner. Checking
the union of these balls reduces the candidate set before the
existing power comparisons. Checked overflow in a squared distance
can only place it outside a representable squared radius. TopoMT
keeps the existing arbitrary-precision search when an input or bound
does not fit the index and continues to own clipping and region rules.
The provider API takes one common lattice and its squared units.

## Timings

Both arms use the same T-Rux triangulation and the same clipped geometry
model. Ixtlilton, Linux x86_64, `MolI_dev@3.14`, one pinned logical
CPU and one DFND worker. Times in seconds are medians of alternating
pairs. Native support construction and lower-power requests were
replayed separately, including frame setup and exact comparisons.
Setup is a separate column. Whole-query runs include substrate
preparation, queries and public projection.

| Frame | Pairs | Supports / lower-power queries | Frame setup | Support construction | Lower-power queries | Local partitions | Complete DFND |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2PK4 | 3 | 1,851 / 912 | 0.0021 → 0.0023 | 0.945 → 0.888 | 0.030 → 0.028 | 1.589 → 1.508 | 3.976 → 3.921 |
| 5CNA | 2 | 14,028 / 6,956 | 0.0233 → 0.0247 | 24.042 → 20.247 | 0.713 → 0.489 | 31.079 → 27.948 | 57.154 → 53.775 |

The 5CNA medians fell 15.8% for support construction,
10.1% for local partitions, and
5.9% for the full query. The two paired full-query reductions were 2.4%
and 9.1%. This spread limits the precision of the estimate for routine use.

Exact support geometry, owner and vertex numbering, component labels, and
ordered lower-power results matched on both frames. The full DFND replay
matched all 14 recorded comparisons, including wet and dry components,
openings, atomic membership, and public descriptors at the replay's
12-decimal resolution. An independent full scan matched 111 lower-power
queries. Twelve synthetic supports checked exact geometry with coordinate
translation and scaling beyond machine width. All 45 Rust library tests
passed in the isolated provider copy.

## Receiving trial

The pilot adapter is available with its replay instructions and receipts at
`/fast_data_2/MolI/topomt/local_data/benchlab/trux-lattice-index-2026-12-22/`.
Apply the adapter only to a scratch copy of the TopoMT clipping companion.
The native receipts retain SHA-256 hashes for both companions and the common
triangulator. Test the selectable route on TopoMT's additional reference
fixtures and measure peak memory before enabling it in normal queries.
