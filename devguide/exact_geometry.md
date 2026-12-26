# Exact geometry for Rust consumers

The Cargo package `t-rux` exposes `LatticeBoxIndex`,
`normalize_homogeneous` and `shifted_power_row` from `t_rux` with the default
feature set.
Cargo consumers can link the Rust library from a pinned Forgejo commit.
Use the Rust API with its `num-bigint` 0.4 dependency. These operations
work on caller-supplied geometry and leave the choice of lattice,
scientific units, and atom mapping to the consumer.

## Closed range queries

Build one immutable `LatticeBoxIndex` per coordinate snapshot.
Every entry supplies a `usize` ID and three signed `i128` lattice
coordinates. Box endpoints and ball centers use the same lattice.
Ball queries take a common `u128` squared radius, in squared lattice
units. Results include boundary contacts. A site in several query
balls produces one callback per indexed entry. Coincident entries
and repeated caller IDs are retained. Callback order is unspecified.
Sort by caller rank if the consumer needs stable order. Empty data,
an empty list of ball centers, and reversed box bounds produce no hits.

```rust
use t_rux::LatticeBoxIndex;

let index = LatticeBoxIndex::new([(10, [3, 4, 0]), (20, [6, 0, 0])]);
let mut ids = Vec::new();
index.for_each_in_balls(&[[0, 0, 0]], 25, |id| ids.push(id));
assert_eq!(ids, [10]);
```

A squared coordinate difference exceeding `u128::MAX` is larger
than any admissible radius. The index uses checked subtraction
from the radius budget, which gives the same answer when the sum
of squares lies outside the machine range. Coordinate differences
can span the full signed range. Index size is bounded by addressable
memory. Rebuild the index after changing coordinates.

When the caller starts with arbitrary-precision data, check conversion
of site coordinates and query endpoints or centers before using the
index. Check the exact squared radius for each ball query. If a value
does not fit, use a wide search with the original integers. For an
oversized squared radius, the existing arbitrary-precision enclosing
box is also a valid candidate search if the caller applies its final
exact comparison. Keep the full wide search for coordinates or box
bounds that do not fit. A closed range query reports candidates.
TopoMT makes its strict power comparison, ties, and clipping decisions
with the original exact values.

## Finite homogeneous points

`normalize_homogeneous([X, Y, Z, W])` takes four `BigInt` values.
It returns primitive integer coefficients with positive denominator
for the same point `(X/W, Y/W, Z/W)`. Common integer scaling and
reversal of all signs yield the same output. The origin becomes
`[0, 0, 0, 1]`. A zero denominator returns `None`. This is the
caller's invalid finite-point case.

```rust
use num_bigint::BigInt;
use t_rux::normalize_homogeneous;

let point = normalize_homogeneous([-2, 4, 0, -6].map(BigInt::from));
assert_eq!(point, Some([1, -2, 0, 3].map(BigInt::from)));
```

Normalization stays exact at every size and has no fixed bit limit.
The reduction uses machine operations on representable magnitudes.
For wider values, it applies integer reduction steps and checks that
each block reduces the larger magnitude. An unusable block falls back to
one exact Euclidean remainder. Signs, tangencies, and rational
point equality are preserved through normalization. The caller retains
ownership of point generation and domain validity.

## Shifted power rows

`shifted_power_row` evaluates one site's squared distances at a fixed-size
array of corners. Site and corner coordinates are signed `i128` values in
one lattice. Supply a nonnegative offset and inclusive cutoff as `u128`
in squared lattice units. For a power query, use `largest_weight - site_weight`
as the offset and `upper_power + largest_weight` as the cutoff. The
power at a corner is its shifted value minus `largest_weight`.

```rust
use t_rux::{ShiftedPowerRow, shifted_power_row};

let corners = [[0, 0, 0], [3, 4, 0]];
let result = shifted_power_row(&corners, [0, 0, 0], 2, 2);
assert_eq!(result, Some(ShiftedPowerRow::Narrow([2, 27])));
```

An absent row means no corner meets the cutoff. For a retained row,
`Narrow` contains all scores as `u128`. If a score overflows, `Wide`
contains the entire row as `BigInt`, with exact wide distances recovered
for the overflowing corners. Boundary equality counts as a hit.
Keep the wide search for frames or bounds outside the input widths.
The caller chooses the candidate sites, retains their identities, and
decides how to use the returned rows. [T-Ruxy #13](https://git.uibcdf.org/MolI/truxy/issues/13)
tracks the TopoMT receiving trial.

### Shifted cutoffs with 129–132 bits

Use `FixedPower::wide_cutoff` for positive cutoffs that exceed
`u128::MAX` and are at most `2^132 - 1`. Each corner uses the
same `i128` lattice and the site's same nonnegative `u128`
offset. `fixed_shifted_power_row` admits all coordinate differences
with magnitude at most `2^72 - 1`.

- `Eligible` returns all exact powers in corner order when at least
  one meets the inclusive cutoff. Compare powers directly and add
  them with `checked_add`. With at most four corners the guarded
  scores and their sum fit in the three-limb representation.
- `Rejected` means all powers were covered and exceeded the cutoff.
  An empty support is rejected.
- `OutOfRange` leaves the complete site decision to the exact
  caller. Keep the candidate and original inputs for arbitrary-
  precision evaluation. Use the same fallback if the lattice,
  offset or cutoff cannot be converted or a subsequent total
  does not fit.

The arithmetic result carries no owner or clipping policy. The caller
keeps input site order, exact distance data and its existing tie rules.
The [DFND receiving trial](https://git.uibcdf.org/MolI/truxy/issues/13)
identifies the performance and correctness controls for this contract.

## TopoMT receiving evidence

[TopoMT #198](https://git.uibcdf.org/MolI/topomt/issues/198) recorded
independent replays on 2PK4, 5CNA, and `separated_gates` at three probe
radii. The [report](https://git.uibcdf.org/MolI/topomt/src/commit/e104a0d0f15d312fad9299126c4896af4f6b7dba/devguide/DFND/trux_clipper_optimizations_2026_12_22.md)
identifies the native companions, the editable triangulator, and the
candidate patches. The TopoMT dry-face optimization uses existing
topology tables separately.

The range index is tracked in [T-Ruxy #10](https://git.uibcdf.org/MolI/truxy/issues/10).
[T-Ruxy #11](https://git.uibcdf.org/MolI/truxy/issues/11) tracks exact
normalization. The internal GCD helper is copied from OpenCASTp's
`rust/src/ratio_gcd.rs` with SHA-256
`894342a0c4f1b13130f1e726c793524cd66eeeeee11203c4492c0a8b867e13a5`.
This temporary overlap allows TopoMT to receive the verified reduction
while OpenCASTp keeps its current ratio and power-plane callers.
The T-Ruxy and OpenCASTp maintainers will review the shared exact-kernel
boundary under [OpenCASTp #11](https://git.uibcdf.org/MolI/opencastp/issues/11)
by 31 January 2027. Retire the duplicate after both consumers have
qualified a common implementation.
