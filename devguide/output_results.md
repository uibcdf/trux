# Single-core output optimization

15 December 2026 · Ixtlilton · Intel Xeon E5-2630 v4 · Linux x86-64

This study predates the [constructor changes](constructor_results.md).

**The largest reduction was in complete topology.** The edge builder now
indexes the first twelve larger neighbors directly by site and uses a
hash map for overflow. For canonical weighted output, sorting a single
unsigned key per cell halves the bytes per sort element. The mesh can
be released before expanding the result to int32. See the [invariants
and index limits](design.md#output-invariants).

## Complete Python calls

Medians in milliseconds with the interquartile range in brackets. Each
pair used the same prepared arrays, profile and single CPU thread. The
last column counts pairs with lower latency in the new build.

| Input | Profile | Previous | Current | Time change | Faster pairs |
| --- | --- | ---: | ---: | ---: | ---: |
| 8GLV QN | topology | 371.24 [368.03, 376.13] | 329.33 [325.68, 336.93] | −11.3% | 20/20 |
| 8GLV QN | regular | 285.12 [280.92, 290.42] | 274.79 [269.12, 285.01] | −3.6% | 14/20 |
| 8GLV QN | minimal | 249.16 [245.85, 258.78] | 246.21 [243.93, 254.21] | −1.2% | 13/20 |
| 5CNA | topology | 65.39 [64.73, 66.18] | 59.46 [58.91, 59.85] | −9.1% | 20/20 |
| 5CNA | regular | 52.65 [51.52, 58.78] | 50.76 [50.22, 54.31] | −3.6% | 20/20 |
| 5CNA | minimal | 46.80 [46.02, 50.72] | 46.99 [46.03, 50.71] | +0.4% | 11/20 |

The ordinary minimal profile uses neither optimization and shows no
consistent gain. The regular gain is smaller and noisier than the topology
gain. The measurements cover TetraRex only. They do not establish a
speedup for an OpenCASTp analysis, DFND, parallel runs or GPU execution.

[Paired samples](evidence/outputs.jsonl) include native, input and output
digests. The [driver](../benchmarks/compare_outputs.py) alternates order
for 20 rounds after one warm-up per build. The clock includes validation
by the library, triangulation and NumPy output creation. It excludes
loading, unit preparation, cross-checks and result destruction. Timings
use logical CPU 18 with nested math workers capped at one. The previous
extension matches the [earlier profile study](profile_results.md).
Use these paired measurements for changes between builds.

## Memory and CPU cost

For QN, four fresh Linux processes per build and profile each made one
call. The table gives medians. Peak resident memory includes Python,
NumPy, the inputs and returned arrays up to the end of the call.
CPU time covers just the call. These first calls have a different
allocation history from the repeated wall-time measurements above.

| Profile | Previous peak MiB | Current peak MiB | Previous CPU ms | Current CPU ms |
| --- | ---: | ---: | ---: | ---: |
| topology | 80.71 | 77.83 | 416.57 | 353.98 |
| regular | 51.31 | 49.51 | 300.82 | 285.22 |

The [resource samples](evidence/output_resources.jsonl) match the same
output digests. QN output sizes remain 26,789,904 and 3,857,248 bytes
respectively. Highly connected or sparse weighted inputs can put more
pairs in the overflow map. Peak savings can vary with the input.

## Correctness

All timed output arrays matched exactly in shape, dtype, order and
values. Warm-up also independently reconstructed the face and edge
tables, checked reciprocal links, and checked canonical weighted ordering
and hidden sites. The canonical digests matched the [reference
records](evidence/controls.jsonl) for QN and 5CNA.

The source build passed 10 Rust and 54 Python tests, including high
valence, sparse visible sites, 16-bit index boundaries and two-worker
agreement. The independent replay reproduced all eight reference cases
and 720 synthetic triangulations. Input precision, error bounds, exact
integer recovery and the power-tie rejection policy remain unchanged.
A separate experiment changing how filter maxima were computed was
slower in screening and was discarded.

## Reproduction

Use the [build environment and inputs](evaluation.md#correctness-controls)
with a fresh absolute scratch path in `work`, the checkout as the current
directory, and one admitted CPU for timing. This run used Rust 1.100.0,
Python 3.14.10, NumPy 2.5.5 and SciPy 1.18.1. The [source manifest](evidence/outputs.sha256)
identifies this study. The [reverse patch](evidence/output_baseline.patch)
recreates the previous Rust source inside a disposable copy. Its
`src/mesh.rs` must match the [previous checksum](evidence/profiles.sha256).
All other Rust files and the Python package are identical.

```bash
mkdir "$work/output-study" "$work/previous"
cp -R Cargo.toml Cargo.lock src python "$work/output-study/"
git -C "$work/output-study" apply "$PWD/devguide/evidence/links_baseline.patch"
git -C "$work/output-study" apply "$PWD/devguide/evidence/ties_baseline.patch"
git -C "$work/output-study" apply "$PWD/devguide/evidence/dispatch_baseline.patch"
git -C "$work/output-study" apply "$PWD/devguide/evidence/predicates_baseline.patch"
git -C "$work/output-study" apply "$PWD/devguide/evidence/regions_baseline.patch"
git -C "$work/output-study" apply "$PWD/devguide/evidence/spatial_baseline.patch"
git -C "$work/output-study" apply "$PWD/devguide/evidence/two_cpu_baseline.patch"
grep -E '  (Cargo\.|src/|python/)' devguide/evidence/constructor.sha256 |
  (cd "$work/output-study" && sha256sum -c -)
git -C "$work/output-study" apply "$PWD/devguide/evidence/constructor_baseline.patch"
grep '  src/mesh.rs$' devguide/evidence/outputs.sha256 |
  (cd "$work/output-study" && sha256sum -c -)
cp -R "$work/output-study/." "$work/previous/"
git -C "$work/previous" apply "$PWD/devguide/evidence/output_baseline.patch"
grep '  src/mesh.rs$' devguide/evidence/profiles.sha256 |
  (cd "$work/previous" && sha256sum -c -)
for build in previous current; do
  root="$work/output-study"
  if [ "$build" = previous ]; then root="$work/previous"; fi
  target="$work/target-$build"
  CARGO_TARGET_DIR="$target" cargo build --manifest-path "$root/Cargo.toml" \
    --locked --release --features python
  pkg="$work/lib-$build/tetrarex"
  mkdir -p "$pkg"
  cp "$root/python/tetrarex/__init__.py" "$pkg/"
  cp "$(find "$target" -path '*/release/libtetrarex.so')" "$pkg/_native.so"
  sha256sum "$pkg/_native.so"
done
export PYTHONPATH="$work/lib-current"
for packet in "$b" "$a"; do
  python benchmarks/compare_outputs.py --baseline "$work/lib-previous/tetrarex" \
    --angstrom-npz "$packet" --rounds 20
done
for profile in topology regular; do
  for build in previous current current previous previous current current previous; do
    PYTHONPATH="$work/lib-$build" python benchmarks/output_resources.py "$profile" "$b"
  done
done
```

Compare native identities before timing and match output digests across
runs. Use the [independent controls](evaluation.md#correctness-controls)
on the selected candidate. The installed wheel in the earlier study
predates these source changes.
