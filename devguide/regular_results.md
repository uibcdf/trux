# Parallel output for regular triangulations

15 December 2026 · Ixtlilton · Intel Xeon E5-2630 v4 · Linux x86_64

For weighted QN, four spatial workers reduced the median paired time
of the **complete TetraRex call by 6.8% and 2.9%** on two CPU sets.
The candidate won 36 of 48 pairs. Median CPU time through return
decreased by less than 1% in each run. The largest improvement inside
the engine was in the final output pass. These measurements use prepared
OpenCASTp inputs. Molecular preparation and pocket calculations are
outside the experiment. Execution defaults are unchanged.

## Where the time went

The [previous implementation](emission_results.md) scanned the entire
mesh on one worker to validate reciprocal links, mark visible sites and
pack keys. It could then sort keys in parallel. In the instrumented
four-worker QN run, the median scan through mesh release took 8.48 ms,
about 5.8% of the median call through return.

The [new implementation](design.md#parallel-regular-output) lets each
worker check a portion of the mesh and group its keys by the smallest
site during that scan. Combine visibility flags before computing hidden
sites. Ranges are ordered globally and each local sort writes directly
into its assigned rows. The existing thread pool handles both phases.
The serial path keeps its global sort. Custom output selections and
ordinary topology retain their existing algorithms.

In preliminary trials on constructed meshes we compared a split
scan with a global sort, a separate distribution pass and grouping
during the scan. The last method worked well on both large and small
meshes. We selected 256 possible first sites per range after screening
powers of two from 32 through 1,024. Requiring an average of at least
8,192 cell slots per part limits scheduling and storage overhead. These
parameters remain tuning choices.

The [prior timer](evidence/regular_prior.patch) measures the scan
through mesh release, sort and row conversion separately. The
[new timer](evidence/regular_current.patch) measures the split scan
through mesh release, then combines flags and counts, sorts ranges,
writes rows and releases the parts. Both are separate source builds.
The [phase medians](evidence/regular_phases.jsonl) are in ms over 16
pairs per input on cores 10–13 using `cpu_spatial` with four workers.
Each total is the median of per-call sums.

| Input | Prior scan | Prior sort | Prior rows | Prior total | New scan | New remaining work | New total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QN | 8.48 | 4.06 | 0.60 | 13.98 | 3.46 | 2.46 | 5.91 |
| 5CNA | 1.29 | 0.98 | 0.11 | 2.40 | 0.82 | 0.54 | 1.38 |
| IH | 8.61 | 3.81 | 0.59 | 13.86 | 3.14 | 2.39 | 5.49 |
| 2HGR | 3.77 | 2.35 | 0.30 | 6.32 | 2.05 | 1.36 | 3.44 |

## Complete CPU calls

The baseline is `2dc7ccb1c55871f1a0a3a533b3c363defaa56145`.
The [driver](../benchmarks/regions.py) warms up both builds once per
request, alternates which runs first and rotates the starting CPU every
two pairs. Both members use the same cores. QN and IH are chains of
8GLV. Weighted requests use coordinates in Å and the fixture weights
`(r + 1.4)²` in Å². Ordinary topology uses nm.

Wall time in ms adds result disposal to the call time per sample and
includes input validation, construction, any exact recovery, worker
setup and teardown and output conversion. Packet loading, preparation,
verification and hashing are outside these clocks. CPU time in ms
sums process threads through return. Wall columns give the median
and inclusive quartiles in brackets. Saving is the median of
`100 × (1 − new/prior)` within pairs. It can differ in sign from the
change in the two separate medians. The [first run](evidence/regular_selected.jsonl)
and [repeat](evidence/regular_repeat.jsonl) retain all samples and
the loaded binary, packet and result digests.

| Cores | Input | Route and threads | Prior wall | New wall | Saving | Wins | Prior CPU | New CPU |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10–13 | QN | cpu 1 | 192.87 [186.16, 232.56] | 186.52 [178.66, 204.10] | 5.3% | 19/24 | 192.85 | 186.51 |
| 10–13 | QN | cpu_spatial 2 | 154.91 [147.34, 187.00] | 146.80 [143.91, 150.84] | 6.9% | 19/24 | 260.50 | 250.90 |
| 10–13 | QN | cpu_spatial 4 | 135.73 [131.71, 139.87] | 128.08 [121.12, 138.05] | 6.8% | 19/24 | 322.94 | 321.06 |
| 10–13 | 5CNA | cpu 1 | 37.66 [34.35, 43.46] | 42.70 [33.71, 43.09] | 0.5% | 11/16 | 37.66 | 42.70 |
| 10–13 | 5CNA | cpu_spatial 2 | 34.13 [33.26, 38.84] | 34.51 [31.12, 39.40] | 5.9% | 11/16 | 51.87 | 52.53 |
| 10–13 | 5CNA | cpu_spatial 4 | 41.68 [37.06, 47.34] | 35.04 [33.96, 40.37] | 12.1% | 14/16 | 73.85 | 68.26 |
| 10–13 | IH | cpu_spatial 2 | 171.32 [145.90, 185.21] | 145.26 [143.44, 151.73] | 9.5% | 13/16 | 265.56 | 244.52 |
| 10–13 | IH | cpu_spatial 4 | 138.97 [130.78, 150.50] | 126.69 [120.62, 137.05] | 6.4% | 14/16 | 328.15 | 318.56 |
| 10–13 | 2HGR | cpu_spatial 2 | 81.80 [79.46, 82.85] | 79.74 [78.67, 82.12] | 0.7% | 9/16 | 133.49 | 132.55 |
| 10–13 | 2HGR | cpu_spatial 4 | 77.53 [76.45, 85.01] | 79.86 [73.46, 84.42] | 3.9% | 11/16 | 171.35 | 177.00 |
| 10–13 | QN | cpu_dual 2 | 211.05 [192.52, 222.31] | 190.76 [180.49, 217.10] | 5.8% | 11/16 | 259.19 | 235.73 |
| 10–13 | QN | cpu 2 | 206.23 [192.19, 226.05] | 187.70 [182.59, 220.20] | 2.9% | 13/16 | 217.81 | 200.81 |
| 10–13 | QN | cpu 4 | 209.36 [193.47, 226.65] | 218.38 [180.15, 222.77] | 2.5% | 10/16 | 228.67 | 241.73 |
| 10–13 | 5CNA topology | cpu 1 | 52.02 [49.67, 52.91] | 52.39 [50.57, 52.74] | -0.8% | 3/8 | 51.35 | 51.79 |
| 10–13 | 5CNA topology | cpu_spatial 4 | 40.26 [39.59, 42.99] | 42.78 [39.22, 52.01] | -7.7% | 3/8 | 73.99 | 75.46 |
| 10–13 | QN topology | cpu_spatial 4 | 163.86 [155.15, 175.50] | 173.19 [152.50, 186.30] | -1.0% | 3/8 | 359.39 | 382.03 |
| 16–19 | QN | cpu 1 | 201.68 [186.46, 229.90] | 188.76 [184.40, 193.81] | 2.3% | 17/24 | 201.66 | 188.74 |
| 16–19 | QN | cpu_spatial 2 | 154.21 [147.72, 181.85] | 144.97 [142.74, 151.73] | 4.6% | 20/24 | 254.09 | 242.87 |
| 16–19 | QN | cpu_spatial 4 | 143.96 [134.58, 154.03] | 140.14 [128.21, 147.95] | 2.9% | 17/24 | 339.84 | 337.73 |
| 16–19 | 5CNA | cpu_spatial 2 | 33.87 [32.69, 41.32] | 33.32 [31.22, 37.59] | 2.7% | 10/16 | 51.47 | 51.49 |
| 16–19 | 5CNA | cpu_spatial 4 | 36.66 [35.71, 40.52] | 37.89 [34.86, 44.72] | 1.7% | 9/16 | 71.10 | 76.32 |
| 16–19 | 2HGR | cpu_spatial 4 | 83.32 [77.99, 88.70] | 80.16 [75.57, 91.83] | 2.4% | 11/16 | 181.70 | 182.52 |
| 16–19 | IH | cpu_spatial 4 | 131.47 [127.32, 142.54] | 135.86 [123.56, 145.85] | -0.3% | 8/16 | 316.82 | 328.12 |

For QN the four-worker spatial median was 1.46× and 1.35× as fast
as the new one-core median, or 36% and 34% of ideal linear speedup.
Using two spatial workers gave 1.27× and 1.30× with less CPU time.
These comparisons across schedules are descriptive. Only calls on
the same schedule are paired. The new branch runs only on canonical
multiworker requests with at least 16,384 allocated cell slots.
Changes in serial and topology times cannot be attributed to running
the parallel output algorithm.

Across the initial series, 219 of 304 multithreaded regular pairs
favored the new build. Results vary on this shared machine. IH had
an even split on four workers in the repeat. For general `cpu` with
four threads on QN, the median increased from 209.36 to 218.38 ms
and CPU time increased as well. The spatial schedule remains the
faster of the tested four-worker modes for this packet.

### Comparison with the earlier mesh filter build

The [earlier comparison](emission_results.md#other-profiles) raised
a regression concern on weighted QN. We rebuilt `6ea93ab46ba4fa4a2e3af432d5b6e6f692e34a1c`
and [paired it directly](evidence/regular_earlier.jsonl) with the new
build. The earlier binary digest matched the original measurement.

| Cores | Input | Route and threads | Prior wall | New wall | Saving | Wins | Prior CPU | New CPU |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10–13 | QN | cpu_spatial 4 | 140.11 [133.84, 145.72] | 126.94 [122.28, 135.93] | 7.4% | 21/24 | 326.45 | 317.11 |
| 10–13 | 5CNA | cpu_spatial 4 | 37.30 [36.03, 38.54] | 34.64 [32.49, 41.31] | 6.5% | 15/24 | 69.40 | 70.67 |
| 16–19 | QN | cpu_spatial 4 | 141.65 [138.17, 151.64] | 127.07 [122.74, 139.55] | 10.2% | 21/24 | 329.64 | 319.53 |
| 16–19 | 5CNA | cpu_spatial 4 | 44.80 [37.99, 50.53] | 36.92 [35.20, 46.38] | 10.9% | 17/24 | 77.46 | 74.17 |

Against that earlier binary the current build won 42 of 48 QN pairs
and reduced median CPU time in both series. For 5CNA, CPU time went
up slightly in one series. This direct comparison avoids combining
percentages from separate runs.

### Topology control

The first eight-pair topology controls were slower in several cases.
We [repeated both spatial requests](evidence/regular_topology.jsonl)
on each CPU set.

| Cores | Input | Route and threads | Prior wall | New wall | Saving | Wins | Prior CPU | New CPU |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16–19 | 5CNA topology | cpu_spatial 4 | 37.10 [34.36, 39.02] | 38.66 [35.44, 40.68] | -0.9% | 7/16 | 65.35 | 69.04 |
| 16–19 | QN topology | cpu_spatial 4 | 149.23 [143.71, 166.55] | 152.06 [148.50, 166.85] | 0.2% | 9/16 | 340.56 | 348.63 |
| 10–13 | 5CNA topology | cpu_spatial 4 | 42.36 [36.21, 51.95] | 40.75 [38.91, 46.35] | -3.5% | 7/16 | 70.61 | 70.93 |
| 10–13 | QN topology | cpu_spatial 4 | 160.80 [146.83, 173.44] | 153.00 [149.49, 164.99] | -0.8% | 8/16 | 346.45 | 346.54 |

On QN the repeated paired savings were close to zero. For 5CNA the
new build lost nine of 16 pairs in both repeats. A small slowdown
on this profile is possible. Retain these controls in future studies.
There is no change to the face or edge algorithm in this revision.

### Memory

In [four fresh processes per build and route](evidence/regular_resources.jsonl),
median peak RSS through return on QN was 83.37 to 83.46 MiB for
two spatial workers and 92.61 to 92.70 MiB for four. On general
four-thread CPU it went from 78.62 to 80.33 MiB. These process
measurements include the Python driver. Private vectors and temporary
key storage can increase memory even when the peak occurs earlier.

## Correctness

All 552 uninstrumented comparison pairs produced byte-identical
buffers within each request and schedule. The timer builds also
matched those results. Weighted rows, including their order, matched
the independent [controls](evidence/controls.jsonl) and hidden sites
matched the complement of visible indices. Replay covered 720 random
triangulations, eight packet cases and [six large controls](evidence/spatial_large.jsonl)
up to 40,000 sites. All 77 [ordinary fixtures](evidence/ties.jsonl)
reproduced prior results, including [both key choices](evidence/regular_keys.jsonl)
on the nine tied cases. During preparation the PDB reader warned about
bond inference. The verified coordinate packet uses only positions.

The 35 Rust and 140 Python tests passed. New checks cover broken links,
removed slots, empty meshes and key ranges, sparse high indices,
and a 6,301-site weighted case against independent lifted SciPy/Qhull
facets on the dual, general three-worker and spatial two- and
four-worker routes. This is source-build evidence for CPU execution.

## Reproduction

From the repository root use the [evaluation environment](evaluation.md#build-and-identify-the-candidate)
and its [prepared packet paths](evaluation.md#correctness-controls).
Set `work` to an empty absolute scratch path. This source comparison
used Python 3.14.10, NumPy 2.5.5, SciPy 1.18.1 and Rust 1.100.0 in
MolI_dev@3.14. Each tree has its own target directory and import path.
Check the [manifest](evidence/regular.sha256), verify the loaded binaries
and keep the timed copies separate from the complete comparisons.

```bash
sha256sum -c devguide/evidence/regular.sha256
prior=2dc7ccb1c55871f1a0a3a533b3c363defaa56145
early=6ea93ab46ba4fa4a2e3af432d5b6e6f692e34a1c
for build in prior current early clockprior clocknew; do
  root="$work/$build"
  mkdir "$root"
  case "$build" in
    prior|clockprior) git archive "$prior" | tar -x -C "$root" ;;
    early) git archive "$early" | tar -x -C "$root" ;;
    current|clocknew) cp -R Cargo.toml Cargo.lock src python "$root/" ;;
  esac
  case "$build" in
    clockprior) git -C "$root" apply "$PWD/devguide/evidence/regular_prior.patch" ;;
    clocknew) git -C "$root" apply "$PWD/devguide/evidence/regular_current.patch" ;;
  esac
  target="$root-target"
  CARGO_TARGET_DIR="$target" cargo build --manifest-path "$root/Cargo.toml" \
    --locked --release --features python
  pkg="$root-lib/tetrarex"
  mkdir -p "$pkg"
  cp "$root/python/tetrarex/__init__.py" "$pkg/"
  cp "$(find "$target" -path '*/release/libtetrarex.so')" "$pkg/_native.so"
  PYTHONPATH="$root-lib" python -c 'import tetrarex as trx; print(trx._native.__file__)'
  sha256sum "$root/src/mesh.rs" "$pkg/_native.so"
done
export PYTHONPATH="$work/current-lib"
baseline="$work/prior-lib/tetrarex"
ih="$chains/8glv-IH-input.npz"
hgr="$inputs/2hgr-input.npz"
regular_pairs() {
  nice -n 10 taskset -c "$cpus" python benchmarks/regions.py "$1" \
    --baseline "$baseline" --rounds "$2" --identical "${@:3}"
}
cpus=10-13
regular_pairs "$b" 24 --threads 1 2 4
regular_pairs "$a" 16 --threads 1 2 4
regular_pairs "$ih" 16 --threads 2 4
regular_pairs "$hgr" 16 --threads 2 4
regular_pairs "$b" 16 --threads 2 --execution cpu_dual
regular_pairs "$b" 16 --threads 2 4 --execution cpu
regular_pairs "$a" 8 --threads 1 4 --profiles topology
regular_pairs "$b" 8 --threads 4 --profiles topology
cpus=16-19
regular_pairs "$b" 24 --threads 1 2 4
regular_pairs "$a" 16 --threads 2 4
regular_pairs "$hgr" 16 --threads 4
regular_pairs "$ih" 16 --threads 4
```

Use the same driver to measure the instrumented copies. For each
packet the first two timer lines are the warm-ups. The 16 measured
pairs start with the prior build first and alternate order. Group
by the `build` field after dropping the warm-ups. The phase logs
store these samples in `phases_ns` alongside each driver record.
Measure peak RSS independently in fresh processes.

```bash
(
  cpus=10-13
  export PYTHONPATH="$work/clocknew-lib"
  baseline="$work/clockprior-lib/tetrarex"
  for file in "$b" "$a" "$ih" "$hgr"; do
    regular_pairs "$file" 16 --threads 4 2>> "$work/timers.log"
  done
)
for mode in spatial2 spatial4 general4; do
  for build in prior current current prior prior current current prior; do
    PYTHONPATH="$work/$build-lib" nice -n 10 taskset -c 10-13 \
      python benchmarks/spatial.py "$b" --peak "$mode"
  done
done
(
  baseline="$work/early-lib/tetrarex"
  for cpus in 10-13 16-19; do
    regular_pairs "$b" 24 --threads 4
    regular_pairs "$a" 24 --threads 4
  done
)
for cpus in 16-19 10-13; do
  regular_pairs "$a" 16 --threads 4 --profiles topology
  regular_pairs "$b" 16 --threads 4 --profiles topology
done
```

For validation, run the [control commands](evaluation.md#correctness-controls)
with `--spatial 2 4 --two-cpu`. Prepare the coordinate packet with
the TopoMT block of the [tie study](ties.md#reproduction).

```bash
cargo test --locked --release
taskset -c 10-13 python -m pytest --receptor=llm -o cache_dir="$work/pytest" tests
taskset -c 10-13 python benchmarks/oracles.py --spatial 2 4 --spatial-limits
taskset -c 10-13 python benchmarks/ties.py "$work/fixtures.npz"
taskset -c 12 python benchmarks/tie_keys.py "$work/fixtures.npz" "$baseline"
```
