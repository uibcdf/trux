# Detecting exterior cells during insertion

16 December 2026 · Ixtlilton · Xeon E5-2630 v4 · Linux x86-64

**The new CPU build used 3.44% less wall time and 3.22% less process
CPU time** at the median of 392 paired requests. It finished first
in 285 pairs. Both builds returned identical output bytes on every
timed request. The larger gains appeared in one-core ordinary meshes.
Four-worker results varied across runs, so scheduling defaults stay
unchanged. These measurements cover CPU source builds on one host.

## Why check the four IDs together?

Reviewing point location in Geogram 1.10.1 suggested looking at the
cost of recognizing the hull in T-Rux. We kept the checked walk and
its first qualifying exit. The change is specific to the
[T-Rux cell representation](../src/mesh.rs).

Each site ID is either an index in 0–39,999 or the vertex at infinity
(`FAR = u32::MAX`). The top bit of the bitwise OR of the four IDs
therefore answers whether the cell is exterior. This leaves the four
links and the marks out of the decision. A compile-time assertion
checks the site limit and marker. Test builds compare each decision
with an explicit search, including in instrumented builds.

During the conflict flood only exterior cells need the position of
`FAR` to select a hull face. A missing marker there returns an
inconsistency error. The same classification is used for walk stops,
the next walk hint, cone construction, spatial ownership and finite
output. It needs no new storage. Orientation, power, tie resolution,
the API and all device code stay unchanged.

## Prepared molecular requests

The [first series](evidence/exterior_a.jsonl) on cores 10–13 saved
3.67% in 216 pairs. The [second](evidence/exterior_b.jsonl) on
cores 16–19 saved 3.12% in 176 pairs with a different request order
and fewer two-worker cases. The combined statistic weights each pair
equally, so more frequent requests contribute more. Each saving is
the median of `100 × (1 − current / prior)` within pairs. Separate
time medians need not give the same ratio.

| Profile | Schedule | Workers | Wall saving | CPU saving | Faster pairs |
| --- | --- | ---: | ---: | ---: | ---: |
| minimal | cpu | 1 | 5.39% | 4.81% | 27/32 |
| connectivity | cpu | 1 | 8.15% | 8.15% | 13/16 |
| topology | cpu | 1 | 4.04% | 4.14% | 27/32 |
| regular | cpu | 1 | 2.74% | 2.75% | 54/72 |
| regular | cpu_dual | 2 | 4.68% | 4.81% | 15/16 |
| regular | cpu | 2 | 4.89% | 3.84% | 14/16 |
| regular | cpu | 4 | 3.78% | 3.53% | 10/16 |
| regular | cpu_spatial | 2 | 3.72% | 4.15% | 23/32 |
| regular | cpu_spatial | 4 | 1.01% | 0.53% | 38/72 |
| minimal | cpu_spatial | 4 | 2.04% | 0.27% | 21/32 |
| connectivity | cpu_spatial | 4 | 3.42% | 6.32% | 13/16 |
| topology | cpu_spatial | 2 | 8.17% | 4.81% | 7/8 |
| topology | cpu_spatial | 4 | 7.35% | 5.98% | 23/32 |

Inputs were 8GLV chains QN and IH, 5CNA and 2HGR. Ordinary requests
used nm. Weighted requests used Å and `(r + 1.4)²` in Å². The table
pools the cases tested for each schedule. Connectivity, general
multithreading and the dedicated two-thread schedule used QN alone.
On QN, median one-core regular time fell from 167.15 to 159.14 ms.
Four spatial workers took 106.31 and 105.47 ms respectively.

The [driver](../benchmarks/regions.py) warms both builds, alternates
which runs first and rotates affinity every two pairs. It measures
validation inside T-Rux, setup, construction, any fallback, merging
and result materialization. Wall time also includes releasing the
result. CPU time covers all process threads through return. Preparation
of input arrays, hashing and external checks are outside both clocks.
Peak sampled process-family RSS including Python and checks was
322,624 KiB in the first series and 310,284 KiB in the second.

### How stable are four spatial workers?

We repeated three cases with weak or negative results. The
[follow-up](evidence/exterior_repeat.jsonl) adds 16 pairs on each
core set per request. It stays separate from the original summary
because we selected the cases after seeing the results.

| Request | Initial wall saving | Repeat wall saving | Initial CPU saving | Repeat CPU saving | Repeat wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| QN minimal | −3.31% | 2.64% | −4.26% | 2.21% | 20/32 |
| 2HGR regular | −0.78% | 4.23% | −0.57% | 3.44% | 20/32 |
| IH regular | 0.31% | 3.23% | −3.15% | 3.78% | 19/32 |

The sign changed for two elapsed-time results and all three CPU
results. A small gain on a particular four-worker request remains
uncertain on this shared machine.

## Generated clouds

The [one-core comparison](../benchmarks/paired_clouds.py) reuses
the 12 seeded inputs from the [adapter comparisons](../benchmarks/README.md).
Uniform, clustered, thin and near-spherical clouds each have 1,024,
8,192 or 32,768 sites. We timed both T-Rux builds through return on
core 12, with one warm-up each and eight alternating pairs per request.
These [192 pairs](evidence/exterior_clouds.jsonl) exclude result
release. They are separate from the molecular series and do not
update any comparison with CGAL, Geogram or Qhull.

| Profile | Wall saving | CPU saving | Faster pairs |
| --- | ---: | ---: | ---: |
| minimal | 3.27% | 3.28% | 64/96 |
| regular | 2.82% | 2.82% | 66/96 |

Each request regenerates its inputs and recomputes the independent
Qhull reference, including both lifts and the exact disagreement
check where applicable. Each call checks input integrity, canonical
cells and ordered output bytes. Ordinary meshes must have positive
orientation, and regular meshes must return the correct hidden IDs.

## Correctness and scope

- The [instrumented comparison](evidence/exterior_visits.jsonl)
  checked four packets, ordinary and weighted construction, and one,
  two and four workers. First visits, expansion decisions and emitted
  cells matched byte for byte across 638,331 insertion attempts and
  25,645,211 first visits. Diagnostic clocks include instrumentation
  and are excluded from the timings above.
- [Geometric controls](evidence/exterior_controls.jsonl) covered 720
  generated triangulations, eight prepared requests and six more
  controls for coplanar hull sites, elongation and the 40,000-site
  limit. The prepared digests match the [saved controls](evidence/controls.jsonl).
- The [tie replay](evidence/exterior_ties.jsonl) checked 77 TopoMT
  fixtures, nine with ties. Outputs and tie events matched the parent
  for each key policy. The same three fixtures still have different
  triangulations between coordinate and site keys.
- The source checks passed 45 Rust and 364 Python tests, including
  the optional CGAL and Geogram adapter tests. No GPU performance or
  installed-package qualification is inferred from these CPU runs.

## Reproduction

The starting point was [7fb7299](https://git.uibcdf.org/MolI/trux/src/commit/7fb7299066a2b44e64265c6673318993c5b1ee72).
We used Rust 1.100.0, Python 3.14.10, NumPy 2.5.5 and SciPy 1.18.1.
The parent and current mesh source hashes start with `a7aafbf5` and
`c3d5ac07`. The matching frozen Python extension hashes start with
`a620fd08` and `ffe8ebfe`. Each paired record carries the full
extension hashes. Every source tree used a separate Cargo target.

From the root of this revision, verify the manifest and regenerate
the summaries. The cloud report needs an importable T-Rux build and
its test dependencies. No third-party benchmark extension is required.

```bash
sha256sum --quiet -c devguide/evidence/exterior.sha256
python benchmarks/cofactors.py devguide/evidence/exterior_{a,b}.jsonl
python benchmarks/cofactors.py devguide/evidence/exterior_repeat.jsonl
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python benchmarks/paired_clouds.py \
    --report devguide/evidence/exterior_clouds.jsonl
```

To collect new data, use Bash on Linux with the test dependencies
and cached Cargo sources. The example uses the core sets on the test
host. Choose available physical cores, apply local resource limits
and run one comparison at a time. The generated clouds need no local
coordinate files.

```bash
set -eu -o pipefail
work=$(mktemp -d)
prior=7fb7299066a2b44e64265c6673318993c5b1ee72
export CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
mkdir "$work/original" "$work/stage"
git archive "$prior" | tar -x -C "$work/original"
cp -R Cargo.toml Cargo.lock src python "$work/stage/"
build_variant() (
    cd "$work/$1"
    export CARGO_TARGET_DIR="$work/$1-target"
    lib="$work/$1-lib/trux"
    mkdir -p "$lib"
    sha256sum Cargo.toml Cargo.lock src/*.rs python/trux/*.py
    nice -n 10 taskset -c 10,11 cargo build --offline --release --features python --locked
    cp "$(find "$CARGO_TARGET_DIR" -type f -path '*/release/libt_rux.so')" "$lib/_native.so"
    cp python/trux/*.py "$lib/"
    sha256sum "$lib/"*
)
build_variant original
build_variant stage
export PYTHONPATH="$work/stage-lib:$PWD"
nice -n 10 taskset -c 12 python benchmarks/paired_clouds.py \
    --baseline "$work/original-lib/trux" --rounds 8 > "$work/clouds.jsonl"
python benchmarks/paired_clouds.py --report "$work/clouds.jsonl"
```

The molecular series requires the prepared packets on Ixtlilton.
Keep the same shell open for these commands.

```bash
shared=/fast_data_2/MolI/opencastp/local_data
ih=$shared/columnar-natural-recovery-2026-12-07/8glv-IH-input.npz
hgr=$shared/whole-analysis-restored-2026-12-03/inputs/2hgr-input.npz
qn=$shared/columnar-natural-recovery-2026-12-07/8glv-QN-input.npz
cna=$shared/whole-analysis-restored-2026-12-03/inputs/5cna-input.npz
bench() {
    local name=$1 cores=$2 packet=$3 rounds=$4
    shift 4
    nice -n 10 taskset -c "$cores" python benchmarks/regions.py "$packet" \
        --baseline "$work/original-lib/trux" --identical --rounds "$rounds" \
        "$@" >> "$work/$name.jsonl"
}
first() { bench first 10-13 "$@"; }
first "$qn" 16 --profiles regular --threads 1 2 4
first "$ih" 8 --profiles regular --threads 1 4
first "$cna" 8 --profiles regular topology --threads 1 2 4
first "$hgr" 8 --profiles regular --threads 1 4
first "$qn" 8 --profiles minimal connectivity topology --threads 1 4
first "$qn" 8 --profiles regular --threads 2 --execution cpu_dual
first "$qn" 8 --profiles regular --threads 2 4 --execution cpu
second() { bench second 16-19 "$@"; }
second "$qn" 8 --profiles regular --threads 4 2 1
second "$hgr" 8 --profiles regular --threads 4 1
second "$cna" 8 --profiles topology regular --threads 4 1
second "$ih" 8 --profiles regular --threads 4 1
second "$qn" 8 --profiles topology connectivity minimal --threads 4 1
second "$qn" 8 --profiles regular --threads 2 --execution cpu_dual
second "$qn" 8 --profiles regular --threads 4 2 --execution cpu
python benchmarks/cofactors.py "$work"/{first,second}.jsonl
for cores in 10-13 16-19; do
    bench repeat "$cores" "$qn" 16 --profiles minimal --threads 4
    bench repeat "$cores" "$hgr" 16 --profiles regular --threads 4
    bench repeat "$cores" "$ih" 16 --profiles regular --threads 4
done
python benchmarks/cofactors.py "$work/repeat.jsonl"
```

Run the diagnostic separately. Use the same source directories and
fresh test targets. Compare the visit and cell digests, counts and
face checks across runs. Build digests and clock samples can vary.

```bash
for k in original stage; do
    python benchmarks/flood_trace.py prepare --boundary "$work/$k" "$work/$k-trace"
    (
        cd "$work/$k-trace"
        export CARGO_TARGET_DIR="$work/$k-trace-target"
        nice -n 10 taskset -c 10,11 cargo test --offline --release --lib --locked --no-run
        find "$CARGO_TARGET_DIR" -type f -executable -name 't_rux-*' > "$work/$k-bin"
        test "$(wc -l < "$work/$k-bin")" -eq 1
        sha256sum "$(cat "$work/$k-bin")"
    )
done
nice -n 10 taskset -c 10-13 python benchmarks/flood_trace.py compare --boundary \
    "$(cat "$work/original-bin")" "$(cat "$work/stage-bin")" \
    --case QN "$qn" --case IH "$ih" --case 5CNA "$cna" --case 2HGR "$hgr" \
    > "$work/visits.jsonl"
```

For the geometric controls use the [oracle command](evaluation.md#correctness-controls)
with `--two-cpu --spatial 2 4 --spatial-limits`. Prepare the optional
[coordinate packet](ties.md#reproduction) in the same scratch directory
and run `python benchmarks/tie_keys.py "$work/fixtures.npz" "$work/original-lib/trux"`.
Retire temporary builds, packets and traces after verification.
