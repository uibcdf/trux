# Faster face and edge tables

15 December 2026 · Ixtlilton · Linux x86_64 · Intel Xeon E5-2630 v4

On ordinary QN the complete `topology` request took **220–229 ms on one
core** and **163–167 ms with four spatial workers**. The corresponding
baseline ranges were 260–282 ms and 185–207 ms. The new code won
**250 of 272** topology pairs across four inputs. These timings cover
TetraRex on prepared arrays. Integration with TopoMT remains deferred.
The weighted `regular` profile used for OpenCASTp tests showed mixed
results on complete requests.

## What changed

- For each lower endpoint, [edge lookup](../src/mesh.rs) fits 16 larger
  site indices and their IDs in 96 bytes, the same space as the previous
  12 entries. Check all 16 positions for a match or an empty slot with
  a bit mask. Keep the overflow map and first-appearance order. The site
  limit is checked at compile time. Output indices and IDs remain int32.
- Gather neighbor and reciprocal slots before emitting a row of four
  face IDs. Use the [exact face count](design.md) for the reservation.
  QN has 245,351 finite cells and 246 boundary triangles. The old
  reservation of 490,702 triples ran out just before the last of the
  490,825 faces, forcing a capacity increase.
- Use fixed compare-exchange sequences for triples and quadruples.
  These also sort the indices in each packed regular cell key. The
  global key sort, numerical predicates, tie policy and all reciprocal
  checks are unchanged.

An exploratory screen on prepared rows favored this mask over a shorter
scan, packed word comparisons and a linear-probing table. Accumulating
reciprocal errors in one word gave mixed results. We retained the
existing early error return. The complete comparisons below measure the
combined change. The isolated measurements help locate the savings.

## Complete CPU calls

Compare with `6ea93ab46ba4fa4a2e3af432d5b6e6f692e34a1c`, the
[mesh filter revision](filter_results.md). The [driver](../benchmarks/regions.py)
warms each build once, alternates which runs first and rotates the
starting core every two pairs. Within a pair both calls use the same
cores and worker budget. Ordinary coordinates use nm. Regular inputs
use Å with fixture weights `(r + 1.4)²` in Å². QN and IH are separate
chains of 8GLV.

For wall medians in ms, add `elapsed_ns` and `release_ns` per call. This
includes validation, construction, exact recovery, worker setup and
teardown, output arrays and result disposal. Exclude packet preparation,
hashing and correctness checks. CPU medians in ms sum the process
threads through return. Saving is the median of `100 × (1 − new/prior)`
over paired wall samples. Computing ratios before taking medians can
give a different sign from comparing the two wall medians.

The [first series](evidence/emission_selected.jsonl), [second series](evidence/emission_repeat.jsonl)
and [additional two-thread runs](evidence/emission_two.jsonl) include
the loaded native digests, inputs, outputs, wall and CPU samples.
The first table covers topology with reciprocal slots and both unique
tables.

| Cores | Input | Route and threads | Prior | New | Saving | Wins | Prior CPU | New CPU |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10–13 | 5CNA | cpu 1 | 54.99 | 47.06 | 11.92% | 16/16 | 54.56 | 46.45 |
| 10–13 | 5CNA | cpu_spatial 2 | 39.95 | 34.17 | 13.32% | 14/16 | 60.79 | 50.90 |
| 10–13 | 5CNA | cpu_spatial 4 | 45.02 | 35.35 | 17.77% | 15/16 | 77.00 | 66.92 |
| 10–13 | QN | cpu 1 | 260.26 | 220.38 | 16.58% | 16/16 | 258.09 | 217.27 |
| 10–13 | QN | cpu_spatial 2 | 190.74 | 160.19 | 17.57% | 14/16 | 299.08 | 260.63 |
| 10–13 | QN | cpu_spatial 4 | 184.75 | 162.51 | 13.33% | 15/16 | 395.24 | 365.33 |
| 10–13 | 5CNA | cpu_dual 2 | 53.98 | 46.77 | 12.86% | 15/16 | 67.16 | 58.87 |
| 10–13 | 5CNA | cpu 2 | 52.91 | 47.24 | 13.22% | 15/16 | 60.16 | 53.41 |
| 10–13 | 2HGR | cpu 1 | 143.39 | 126.48 | 13.17% | 8/8 | 142.15 | 124.62 |
| 10–13 | 2HGR | cpu_spatial 4 | 105.41 | 88.19 | 12.54% | 8/8 | 197.42 | 182.15 |
| 16–19 | QN | cpu 1 | 281.90 | 228.57 | 13.40% | 16/16 | 279.61 | 225.70 |
| 16–19 | QN | cpu_spatial 4 | 207.38 | 167.01 | 20.62% | 15/16 | 434.84 | 364.93 |
| 16–19 | 5CNA | cpu 1 | 58.76 | 50.72 | 13.67% | 14/16 | 58.34 | 50.18 |
| 16–19 | 5CNA | cpu_spatial 4 | 46.47 | 42.65 | 5.92% | 10/16 | 79.02 | 78.74 |
| 16–19 | IH | cpu 1 | 254.65 | 220.66 | 13.96% | 8/8 | 252.55 | 217.45 |
| 16–19 | IH | cpu_spatial 4 | 203.67 | 164.69 | 18.76% | 7/8 | 412.71 | 355.45 |
| 10–13 | QN | cpu_dual 2 | 266.46 | 240.67 | 11.69% | 16/16 | 348.86 | 312.99 |
| 10–13 | QN | cpu 2 | 271.00 | 221.43 | 14.56% | 15/16 | 305.66 | 254.09 |
| 16–19 | QN | cpu_spatial 2 | 193.63 | 164.96 | 11.97% | 13/16 | 310.56 | 269.64 |

With two threads on QN, spatial construction took 160.19 and 164.96 ms.
It finished within 3 ms of the four-worker median in both series,
using 26–29% less CPU time. The specialized dual route took 240.67 ms
and the general two-thread route 221.43 ms on cores 10–13. Comparisons
between schedules are descriptive. The pairings compare builds on
the same schedule.

### Other profiles

| Cores | Profile | Input | Route and threads | Prior | New | Saving | Wins | Prior CPU | New CPU |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10–13 | regular | QN | cpu 1 | 188.79 | 188.93 | 2.38% | 11/16 | 188.79 | 188.85 |
| 10–13 | regular | QN | cpu_spatial 4 | 137.82 | 139.45 | -0.88% | 7/16 | 321.06 | 333.47 |
| 10–13 | minimal | 5CNA | cpu 1 | 36.64 | 37.74 | -0.02% | 8/16 | 36.65 | 37.73 |
| 10–13 | minimal | 5CNA | cpu_spatial 4 | 33.35 | 32.59 | 6.44% | 9/16 | 62.93 | 62.05 |
| 10–13 | connectivity | 5CNA | cpu 1 | 38.05 | 39.46 | 3.08% | 10/16 | 38.04 | 39.46 |
| 10–13 | connectivity | 5CNA | cpu_spatial 4 | 33.98 | 32.64 | 4.29% | 10/16 | 65.19 | 61.01 |
| 10–13 | regular | 5CNA | cpu 1 | 44.21 | 42.94 | 2.71% | 15/16 | 44.15 | 42.94 |
| 10–13 | regular | 5CNA | cpu_spatial 4 | 34.22 | 33.20 | 2.93% | 10/16 | 65.57 | 64.92 |
| 16–19 | regular | QN | cpu 1 | 203.79 | 185.40 | 4.99% | 14/16 | 203.77 | 185.36 |
| 16–19 | regular | QN | cpu_spatial 4 | 143.54 | 150.65 | -0.03% | 8/16 | 335.01 | 346.14 |

On weighted QN, serial paired savings were 2.4% and 5.0%. With four
spatial workers median CPU time increased in both runs and the wall
medians increased by 1.63 and 7.11 ms. This warrants a separate
weighted spatial investigation. The small 5CNA controls vary across
profiles. Keep the existing execution choices.

In [four fresh processes per build and profile](evidence/emission_resources.jsonl)
on CPU 12, median peak RSS through return on serial QN went from
77.21 to 76.68 MiB for topology and 48.96 to 48.86 MiB for regular.
These process peaks include Python and NumPy. The differences are small.

## Isolating output costs

The [Rust diagnostic](../benchmarks/emission.rs) reuses a constructed
mesh. The [phase timings](evidence/emission_phases.jsonl) are medians
in milliseconds over 24 samples per operation and input on CPU 12. Each process discards
one warm-up and rotates the order for 12 rounds. The build order is
prior, current, current, prior.

| Mesh | Operation | QN prior | QN new | 5CNA prior | 5CNA new |
| --- | --- | ---: | ---: | ---: | ---: |
| Ordinary | reciprocal | 6.19 | 6.30 | 1.07 | 0.94 |
| Ordinary | rows | 4.35 | 4.50 | 0.68 | 0.67 |
| Ordinary | connectivity | 5.33 | 4.44 | 1.02 | 0.76 |
| Ordinary | faces | 32.79 | 22.27 | 5.33 | 3.35 |
| Ordinary | edges | 56.43 | 25.14 | 10.70 | 4.35 |
| Ordinary | topology | 101.07 | 63.58 | 17.84 | 10.60 |
| Weighted | reciprocal | 5.35 | 6.16 | 0.62 | 0.68 |
| Weighted | keys | 6.81 | 2.97 | 1.32 | 0.53 |
| Weighted | regular | 18.32 | 16.37 | 2.94 | 2.28 |

Each operation includes its own finite-cell scan. The times overlap.

- `reciprocal` checks all four links per finite cell, including live
  destination and reverse slot. `rows` writes oriented rows, compact
  cell IDs and site marks. `keys` writes packed keys and site marks
  before the global sort. The last two isolate work normally performed
  in the same pass as link checks.
- `connectivity` gathers neighbors and reciprocal slots given compact
  cell IDs. `faces` includes connectivity and the unique face table.
  `edges` builds both edge arrays.
- `topology` and `regular` each measure the whole Rust output path,
  including release of the consumed mesh. Mesh copying, triangulation,
  Python, checks against the complete output and result disposal sit
  outside the timer. Each build checks its isolated arrays against its
  own full output. For cross-build equality use the complete calls.

## Correctness

All 432 measured pairs matched byte for byte within each request and
schedule. The warm-up verifier independently reconstructed face and
edge IDs and checked opposite slots. All canonical digests matched
the [controls](evidence/controls.jsonl). The oracle replay reproduced
720 random triangulations, eight packet results and [six large
cases](evidence/spatial_large.jsonl) up to 40,000 sites. A separate
[5CNA comparison](evidence/emission_requests.jsonl) checked six output
requests including a boundary selection and 256 locator queries.

The 77 [prepared fixtures](evidence/ties.jsonl) reproduced the baseline
results, including all nine tied cases with both [key choices and input
reversals](evidence/emission_keys.jsonl). The PDB reader warned about
bond inference during preparation. The coordinate digest matched
exactly and these geometry checks consume only positions.

The 33 Rust and 139 Python tests passed. New tests cover high indices,
permutations, duplicate sort keys, the last inline slot, overflow and
hull counts on a weighted mesh with deleted cells. This study covers
CPU source builds only.

## Reproduction

Use the [evaluation environment](evaluation.md#build-and-identify-the-candidate)
and [packet paths](evaluation.md#correctness-controls) with a new absolute
scratch directory `work`. The host ran MolI_dev@3.14 with Python 3.14.10,
NumPy 2.5.5, SciPy 1.18.1 and Rust 1.100.0. The [manifest](evidence/emission.sha256)
covers the candidate sources, controls and logs. The measurements used
source builds with an independent Cargo target for each tree. Verify
the loaded native digests before comparing. Run from the repository root.

```bash
sha256sum -c devguide/evidence/emission.sha256
prior=6ea93ab46ba4fa4a2e3af432d5b6e6f692e34a1c
for build in prior current; do
  root="$work/$build"
  mkdir "$root"
  case "$build" in
    prior) git archive "$prior" | tar -x -C "$root" ;;
    current) cp -R Cargo.toml Cargo.lock src python "$root/" ;;
  esac
  target="$root-target"
  CARGO_TARGET_DIR="$target" cargo build --manifest-path "$root/Cargo.toml" \
    --locked --release --features python
  pkg="$root-lib/tetrarex"
  mkdir -p "$pkg"
  cp "$root/python/tetrarex/__init__.py" "$pkg/"
  cp "$(find "$target" -path '*/release/libtetrarex.so')" "$pkg/_native.so"
  PYTHONPATH="$root-lib" python -c 'import tetrarex as trx; print(trx._native.__file__)'
  sha256sum "$pkg/_native.so"
done
export PYTHONPATH="$work/current-lib"
baseline="$work/prior-lib/tetrarex"
ih="$chains/8glv-IH-input.npz"
hgr="$inputs/2hgr-input.npz"
compare_emission() {
  nice -n 10 taskset -c "$cpus" python benchmarks/regions.py "$1" \
    --baseline "$baseline" --rounds "$2" --identical "${@:3}"
}
cpus=10-13
compare_emission "$a" 16 --threads 1 2 4 --profiles topology
compare_emission "$b" 16 --threads 1 2 4 --profiles topology
compare_emission "$a" 16 --threads 2 --profiles topology --execution cpu_dual
compare_emission "$a" 16 --threads 2 --profiles topology --execution cpu
compare_emission "$b" 16 --threads 1 4 --profiles regular
compare_emission "$a" 16 --threads 1 4 --profiles minimal connectivity regular
compare_emission "$hgr" 8 --threads 1 4 --profiles topology
cpus=16-19
compare_emission "$b" 16 --threads 1 4 --profiles topology
compare_emission "$a" 16 --threads 1 4 --profiles topology
compare_emission "$b" 16 --threads 1 4 --profiles regular
compare_emission "$ih" 8 --threads 1 4 --profiles topology
cpus=10-13
compare_emission "$b" 16 --threads 2 --profiles topology --execution cpu_dual
compare_emission "$b" 16 --threads 2 --profiles topology --execution cpu
cpus=16-19
compare_emission "$b" 16 --threads 2 --profiles topology
```

Repeat the [oracle commands](evaluation.md#correctness-controls) with
`--spatial 2 4 --two-cpu` and prepare just the coordinate packet from the
[tie fixtures](ties.md#reproduction) using the TopoMT preparation block.
Use fresh processes for peak memory.

```bash
taskset -c 10-13 python benchmarks/oracles.py --spatial 2 4 --spatial-limits
taskset -c 10-13 python benchmarks/ties.py "$work/fixtures.npz"
taskset -c 12 python benchmarks/tie_keys.py "$work/fixtures.npz" "$baseline"
taskset -c 12 python benchmarks/compare_outputs.py --baseline "$baseline" \
  --angstrom-npz "$a" --rounds 8 \
  --profiles minimal connectivity topology regular interpolation custom
for profile in topology regular; do
  for build in prior current current prior prior current current prior; do
    PYTHONPATH="$work/$build-lib" nice -n 10 taskset -c 12 \
      python benchmarks/output_resources.py "$profile" "$b"
  done
done
```

The [phase probe](../benchmarks/emission.rs) uses disposable Rust test
trees. Supply little-endian binary64 coordinates in row order and an
optional file of weights. Record the rows starting with `{"sites"` on
standard error, the build and repetition, and the two printed digests.

```bash
python - "$work" "$b" "$a" <<'PY'
import sys
from pathlib import Path
import numpy as np

work = Path(sys.argv[1])
for case, path in zip(("qn", "cna"), sys.argv[2:]):
    with np.load(path) as data:
        p = np.ascontiguousarray(data["points"], dtype="<f8")
        r = np.ascontiguousarray(data["radii"], dtype="<f8")
        (p * .1).tofile(work / f"{case}.bin")
        p.tofile(work / f"{case}.regular")
        ((r + 1.4) ** 2).tofile(work / f"{case}.weights")
PY
for build in prior current; do
  root="$work/probe-$build"
  mkdir "$root"
  cp -R "$work/$build"/{src,Cargo.toml,Cargo.lock} "$root/"
  cp benchmarks/emission.rs "$root/src/"
  printf '\n#[cfg(test)]\n#[path = "emission.rs"]\nmod emission;\n' >> "$root/src/mesh.rs"
  CARGO_TARGET_DIR="$root-target" cargo test --manifest-path "$root/Cargo.toml" \
    --locked --lib --release --no-run
  bin=$(find "$root-target" -name 'tetrarex-*' -type f -executable)
  sha256sum "$root/src/mesh.rs" "$bin"
done
unset EMISSION_WEIGHTS
for build in prior current current prior; do
  bin=$(find "$work/probe-$build-target" -name 'tetrarex-*' -type f -executable)
  for case in qn cna; do
    for mode in bin regular; do
      export EMISSION_INPUT="$work/$case.$mode"
      if [[ $mode == regular ]]; then export EMISSION_WEIGHTS="$work/$case.weights"; fi
      nice -n 10 taskset -c 12 "$bin" --exact mesh::emission::emission_phases \
        --nocapture --test-threads=1
      unset EMISSION_WEIGHTS
    done
  done
done
```
