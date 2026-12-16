# Single-core constructor measurements

15 December 2026 · Ixtlilton · Intel Xeon E5-2630 v4 · Linux x86-64

**All six measured requests had lower median construction times on
both inputs.** The weighted `regular` request was faster in 24 of 24
pairs. QN `topology` was less consistent, with 8 wins in 12 pairs.
These are complete TetraRex calls starting from prepared NumPy inputs.
The later [two-CPU study](pair_results.md) covers dedicated execution.
Consumer analysis, GPU and hybrid timings remain open.

## What changed

During insertion the [mesh](../src/mesh.rs) stores the last site to
visit each cell and the removal flag in one 32-bit word. The site-to-rank
table also tags each rank with its cone generation, avoiding a separate
list and reset pass. The [index and reuse rules](design.md#construction)
cover empty weighted cavities, recycled slots and the exterior vertex.
The insertion schedule, geometric predicates, binary64 inputs, exact
integer recovery, link checks and output formats are unchanged.

A diagnostic build counted 2,852,941 stack pops and 1,534,549 distinct
cell visits across ordinary QN floods. Walking to a seed visited 379,374
cells. This motivated reducing work on each visit. In a separate
[screening run](evidence/constructor_screen.jsonl), eight rotating,
reversed rounds compared the preceding implementation, combined cell
marks, marks plus generation-tagged ranks, and a further four-bit mask
for exposed faces. All matched the prior output digests. The mask gave
mixed results. We retained the first two changes. Alternative walk
iteration and an additional conservative power filter also lacked a
consistent benefit and were discarded.

## Paired calls

Each entry shows the wall-time median in milliseconds followed by
the interquartile range. The last column counts faster calls in
12 alternating pairs after one warm-up per build and profile. Compare
within a row. Machine load changed across runs. The baseline here is
the exact native build from the [output study](output_results.md),
timed again alongside this candidate.

| Input | Request | Previous ms | Current ms | Reduction | Faster pairs |
| --- | --- | ---: | ---: | ---: | ---: |
| 8GLV QN | minimal | 285.16 [276.29, 295.28] | 264.26 [261.63, 269.23] | 7.3% | 11/12 |
| 8GLV QN | connectivity | 277.78 [274.03, 288.73] | 269.57 [258.92, 280.61] | 3.0% | 9/12 |
| 8GLV QN | topology | 367.40 [361.87, 373.29] | 356.23 [352.83, 363.28] | 3.0% | 8/12 |
| 8GLV QN | regular | 292.26 [289.25, 294.88] | 275.90 [274.98, 280.00] | 5.6% | 12/12 |
| 8GLV QN | interpolation | 275.84 [272.51, 280.67] | 262.37 [260.39, 267.45] | 4.9% | 11/12 |
| 8GLV QN | custom | 271.48 [270.62, 278.54] | 260.03 [258.14, 262.44] | 4.2% | 11/12 |
| 5CNA | minimal | 51.47 [50.02, 52.80] | 48.42 [47.25, 50.18] | 5.9% | 12/12 |
| 5CNA | connectivity | 51.24 [49.71, 52.29] | 48.02 [46.53, 48.83] | 6.3% | 11/12 |
| 5CNA | topology | 71.17 [68.46, 73.06] | 66.95 [63.00, 70.70] | 5.9% | 11/12 |
| 5CNA | regular | 58.46 [57.77, 59.29] | 55.06 [54.32, 56.12] | 5.8% | 12/12 |
| 5CNA | interpolation | 54.81 [54.17, 55.85] | 51.84 [51.10, 52.97] | 5.4% | 12/12 |
| 5CNA | custom | 55.67 [53.64, 57.92] | 53.07 [51.75, 54.81] | 4.7% | 11/12 |

Ordinary geometry used nm and the weighted input used Å with
`(radii + 1.4) ** 2` in Å². The `custom` request included oriented
tetrahedra, neighbors and boundary faces. The interpolation timer
covered building the locator. Each locator was then checked on the
same 256 query points, averaging four input positions per query with
seed 219. The [raw samples](evidence/constructor.jsonl) include elapsed
and CPU times, payload sizes and digests. For interpolation the output
digest covers the returned query indices and weights, and the byte
count covers retained geometry. No query speedup is inferred.

## Memory and verification

Four fresh Linux processes per build and request measured QN peak
resident memory through the end of one call, including interpreter,
libraries and inputs. Medians in MiB come from the
[resource samples](evidence/constructor_resources.jsonl).

| Request | Previous | Current |
| --- | ---: | ---: |
| minimal | 51.36 | 50.56 |
| topology | 77.88 | 77.09 |
| regular | 49.55 | 48.67 |

The [comparison driver](../benchmarks/compare_outputs.py) checked
returned fields, dtypes, shapes, order and values outside each timer.
All matched exactly, including query results. Topology warm-up also
reconstructed face and edge incidence independently. All emitted
canonical cell digests matched the [reference records](evidence/controls.jsonl).
The source build passed 12 Rust tests and 55 Python tests. Additional
checks covered generation reuse up to the current site limit, transition
to the hash table, weighted removal leaving free slots and a near-spherical
shell with 320 sites plus its center. The independent oracle run matched
720 generated triangulations and eight saved cases. These are source
checks. The earlier installed wheel predates the constructor work.

## Reproduction

Use the [evaluation environment and prepared inputs](evaluation.md#correctness-controls)
with an absolute, fresh scratch directory in `work`, 5CNA in `a` and QN
in `b`. Use the checkout root as the current directory. This run used
Rust 1.100.0, Python 3.14.10, NumPy 2.5.5 and SciPy 1.18.1. Timing used
logical CPU 18 and single-threaded math libraries. Select an admitted
core for the host in use. The [manifest](evidence/constructor.sha256)
and [reverse patch](evidence/constructor_baseline.patch) identify and
reconstruct the two source builds.

```bash
mkdir "$work/constructor-study" "$work/previous"
cp -R Cargo.toml Cargo.lock src python "$work/constructor-study/"
git -C "$work/constructor-study" apply "$PWD/devguide/evidence/links_baseline.patch"
git -C "$work/constructor-study" apply "$PWD/devguide/evidence/ties_baseline.patch"
git -C "$work/constructor-study" apply "$PWD/devguide/evidence/dispatch_baseline.patch"
git -C "$work/constructor-study" apply "$PWD/devguide/evidence/predicates_baseline.patch"
git -C "$work/constructor-study" apply "$PWD/devguide/evidence/regions_baseline.patch"
git -C "$work/constructor-study" apply "$PWD/devguide/evidence/spatial_baseline.patch"
git -C "$work/constructor-study" apply "$PWD/devguide/evidence/two_cpu_baseline.patch"
grep -E '  (Cargo\.|src/|python/)' devguide/evidence/constructor.sha256 |
  (cd "$work/constructor-study" && sha256sum -c -)
cp -R "$work/constructor-study/." "$work/previous/"
git -C "$work/previous" apply "$PWD/devguide/evidence/constructor_baseline.patch"
grep '  src/mesh.rs$' devguide/evidence/outputs.sha256 |
  (cd "$work/previous" && sha256sum -c -)
for build in previous current; do
  root="$work/constructor-study"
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
for packet in "$a" "$b"; do
  python benchmarks/compare_outputs.py --baseline "$work/lib-previous/tetrarex" \
    --angstrom-npz "$packet" --rounds 12 \
    --profiles minimal connectivity topology regular interpolation custom
done
for profile in minimal topology regular; do
  for build in previous current current previous previous current current previous; do
    PYTHONPATH="$work/lib-$build" python benchmarks/output_resources.py "$profile" "$b"
  done
done
```

Confirm the two native identities against the timing records and replay
the [independent controls](evaluation.md#correctness-controls). Keep the
previous source and build artifacts isolated from the candidate.
