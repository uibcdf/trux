# Insertion costs on one, two and four CPU threads

15 December 2026 · Ixtlilton · Intel Xeon E5-2630 v4 · Linux x86_64

The [constructor](../src/mesh.rs) now assigns local ranks explicitly in
face order and inlines reciprocal edge consumption. The flood borrows
the cell and gets just the sign from the power predicate wrapper. An
exact zero enters a separate cold function to report the five sites
or resolve the ordinary symbolic tie. In the prior release build,
`nm -SC` showed a separate array `try_map` for ranking, a neighbor
helper and a conflict function. The measured build has the small
sign dispatch in the caller and a separate `power_sign` function.
Code generation depends on the toolchain. These timings measure the
combined change against [directed links](links_results.md).

[Predicate arithmetic](../src/predicates.rs), exact recovery, insertion
order, scheduling, table size and output contracts are unchanged. We
kept the existing cell layout after two slower trials with 24-byte
cells. Keep the same execution defaults. These are source builds on
prepared inputs. Consumer execution, packaged installations and GPU
execution remain separate evaluations.

## Deferred insertions

A [counter build](evidence/replay_counts.patch) of the prior revision
recorded [16 runs](evidence/replay_counts.jsonl) separately from timing.
The first six values of `counts` give cells visited during location and
power calls for each of three stages in order, the shared prefix, all
workers combined and serial replay. The last two values count deferred
sites and those located in the same finite cell with the same four site
IDs in the same order on retry. An exterior cell or a permutation does
not count as a match. These are operation counts, with no timing weights.

| Weighted, four workers | Deferred | Matching cells | Replay walk visits | Replay power calls | Share of power calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA | 1,685 | 428 | 19,300 | 81,588 | 25.7% |
| 2HGR | 3,537 | 933 | 42,749 | 179,715 | 21.3% |
| IH | 4,849 | 1,247 | 59,581 | 252,860 | 16.0% |
| QN | 4,965 | 1,286 | 60,853 | 256,875 | 16.1% |

Across two and four workers only 24.9–26.4% of weighted retries met
this strict match criterion. A cached cell would need validation after
the merge. We kept the full walk and optimized the work shared by all
insertions instead. Each instrumented mesh matched the archived
canonical supports.

## Paired comparisons

[The driver](../benchmarks/regions.py) alternated build order and
rotated the starting core every two pairs after one warm-up per build.
Each pair used the same CPU set. The regular profile uses Å and
`(radii + 1.4) ** 2` in Å². Connectivity and topology use nm without
weights. All requested buffers had identical digests across builds
and iterations. Each warm-up also checked geometry independently.

Elapsed columns show separate medians of `elapsed_ns + release_ns`,
including input validation, execution setup and teardown, merge,
retries, exact recovery, returned arrays and disposal. CPU columns
give median process times excluding disposal. Input preparation,
hashing and verification are outside timing. Saving is the median of
`100 × (1 − new / prior)` computed per elapsed pair. Wins count pairs
where the new elapsed time was lower. The host was shared. Short runs
can give different conclusions for paired savings and separate medians.

[Initial series](evidence/insertion_selected.jsonl) on cores 10–13.

| Input | Request | Schedule | Threads | Prior ms | New ms | Saving | Wins | Prior CPU ms | New CPU ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA | regular | `cpu` | 1 | 45.19 | 46.36 | 7.9% | 22/24 | 45.18 | 46.37 |
| 5CNA | regular | `cpu_spatial` | 2 | 41.24 | 36.97 | 10.9% | 20/24 | 62.83 | 56.87 |
| 5CNA | regular | `cpu_spatial` | 4 | 43.74 | 39.50 | 9.7% | 17/24 | 82.79 | 76.19 |
| 5CNA | topology | `cpu` | 1 | 66.44 | 61.10 | 7.2% | 23/24 | 66.07 | 60.66 |
| 5CNA | topology | `cpu_spatial` | 2 | 50.47 | 46.40 | 6.7% | 19/24 | 75.99 | 68.94 |
| 5CNA | topology | `cpu_spatial` | 4 | 50.83 | 47.19 | 6.4% | 20/24 | 90.86 | 82.97 |
| 5CNA | regular | `cpu_dual` | 2 | 51.07 | 46.09 | 9.4% | 14/16 | 64.01 | 59.05 |
| 5CNA | regular | `cpu` | 2 | 50.65 | 49.32 | 7.3% | 12/16 | 52.89 | 51.63 |
| 2HGR | regular | `cpu` | 1 | 127.45 | 116.55 | 12.5% | 15/16 | 127.45 | 116.50 |
| 2HGR | regular | `cpu_spatial` | 4 | 99.02 | 91.68 | 6.7% | 12/16 | 217.03 | 201.17 |
| QN | regular | `cpu` | 1 | 230.76 | 201.93 | 11.8% | 16/16 | 230.68 | 201.92 |
| QN | regular | `cpu_spatial` | 2 | 182.77 | 170.94 | 9.5% | 14/16 | 294.91 | 278.40 |
| QN | regular | `cpu_spatial` | 4 | 163.26 | 153.27 | 3.8% | 10/16 | 385.98 | 362.52 |
| IH | regular | `cpu` | 1 | 232.42 | 204.93 | 10.1% | 16/16 | 232.39 | 204.79 |
| IH | regular | `cpu_spatial` | 4 | 168.01 | 161.67 | 5.0% | 10/16 | 393.55 | 380.15 |
| QN | connectivity | `cpu` | 1 | 221.48 | 195.50 | 9.9% | 8/8 | 221.43 | 195.46 |
| QN | connectivity | `cpu_spatial` | 4 | 167.20 | 151.28 | 7.5% | 7/8 | 379.11 | 341.51 |
| QN | topology | `cpu` | 1 | 299.56 | 282.32 | 7.7% | 7/8 | 297.46 | 280.18 |
| QN | topology | `cpu_spatial` | 4 | 231.93 | 225.80 | 4.2% | 6/8 | 477.91 | 470.82 |

[Repeat](evidence/insertion_repeat.jsonl) on physical cores 16–19.

| Input | Request | Schedule | Threads | Prior ms | New ms | Saving | Wins | Prior CPU ms | New CPU ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA | regular | `cpu` | 1 | 43.11 | 45.04 | 7.9% | 21/24 | 43.11 | 45.03 |
| 5CNA | regular | `cpu_spatial` | 2 | 41.87 | 40.32 | 4.7% | 16/24 | 63.89 | 60.17 |
| 5CNA | regular | `cpu_spatial` | 4 | 44.12 | 39.74 | 12.6% | 15/24 | 83.44 | 75.04 |
| 5CNA | topology | `cpu` | 1 | 69.45 | 64.53 | 7.4% | 21/24 | 69.11 | 64.18 |
| 5CNA | topology | `cpu_spatial` | 2 | 55.04 | 46.24 | 11.7% | 23/24 | 76.80 | 68.95 |
| 5CNA | topology | `cpu_spatial` | 4 | 60.90 | 55.57 | 4.7% | 16/24 | 102.42 | 91.24 |
| QN | regular | `cpu` | 1 | 253.85 | 212.87 | 12.6% | 16/16 | 253.73 | 212.86 |
| QN | regular | `cpu_spatial` | 4 | 166.76 | 154.00 | 3.7% | 12/16 | 393.99 | 371.32 |
| IH | regular | `cpu_spatial` | 4 | 165.95 | 147.55 | 11.6% | 14/16 | 397.92 | 352.80 |
| 2HGR | regular | `cpu` | 1 | 120.64 | 108.74 | 7.9% | 15/16 | 120.63 | 108.66 |
| 2HGR | regular | `cpu_spatial` | 4 | 97.19 | 93.77 | 5.3% | 13/16 | 212.96 | 203.06 |

The new build won 268 of 320 pairs in the initial series and 182 of
224 on the second CPU set. On serial weighted 5CNA both series had
14 prior calls and 12 new calls below 48 ms out of 24. The middle two
new calls fell on opposite sides of this gap. The separate medians
went up despite 43 wins in 48 pairs. A [longer check](evidence/insertion_serial.jsonl)
on cores 10–13 gave 44.04 → 40.34 ms, 123 wins in 128 pairs and
8.6% paired saving. By core the paired savings were 8.4%, 8.0%,
9.4% and 8.5%. The saving was 9.7% with the prior build first and
7.4% with the new build first. This follow-up targeted the discrepancy
and is separate from the two series above.

## Correctness

The candidate passed 28 Rust tests in both debug and release and 137
Python tests. A [constructor test](../tests/diagnostics.rs) checks the
strict witness against the symbolic trace on a cospherical bipyramid.
It moves one coordinate by one binary64 step in each direction and
separately perturbs one weight by ±2⁻¹⁰⁰. The corresponding two and
three tetrahedron solutions test both signs, including exact recovery.

All [728 controls](evidence/controls.jsonl) and [six larger controls](evidence/spatial_large.jsonl)
through 40,000 sites reproduced their archived digests.
The [77 prepared cases](evidence/ties.jsonl) reproduced the recorded
rows, including strict witnesses. The [two-key replay](evidence/insertion_keys.jsonl)
matched topology buffers and symbolic events across builds for both
coordinate and persistent site keys, including reversed inputs on
the nine ties. Three systems still depend on the key choice as in
[the previous comparison](links_results.md#topomt-receiving-control).
The PDB reader warned about legacy bond inference. The selected
coordinate digest matched the frozen packet, and these tests use
coordinates only. No DFND calculation or consumer change was involved.

## Reproduction

Use the [evaluation environment](evaluation.md) and its `work`
(absolute scratch path), `a`, `b`, `inputs` and `chains` variables.
This run used MolI_dev@3.14, Python 3.14.10, NumPy 2.5.5, SciPy
1.18.1 and Rust 1.100.0. The [manifest](evidence/insertion.sha256)
covers the source and evidence. Each timing row records the actual
loaded extension hashes. Keep a separate target per build.

```bash
sha256sum -c devguide/evidence/insertion.sha256
prior=d3a2ea11f91469c58c4dd87c29cf0f2a5f9ad766
mkdir "$work/prior" "$work/current" "$work/probe"
git archive "$prior" | tar -x -C "$work/prior"
(cd "$work/prior" && sha256sum -c devguide/evidence/links.sha256)
cp -R Cargo.toml Cargo.lock src python "$work/current/"
git archive "$prior" | tar -x -C "$work/probe"
git -C "$work/probe" apply "$PWD/devguide/evidence/replay_counts.patch"
for build in prior current probe; do
  root="$work/$build"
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
ih="$chains/8glv-IH-input.npz"
hgr="$inputs/2hgr-input.npz"
compare_insertions() {
  nice -n 10 taskset -c "$cpus" python benchmarks/regions.py "$1" \
    --baseline "$work/lib-prior/tetrarex" --rounds "$2" --identical "${@:3}"
}
cpus=10-13
compare_insertions "$a" 24 --threads 1 2 4 --profiles regular topology
compare_insertions "$a" 16 --threads 2 --execution cpu_dual
compare_insertions "$a" 16 --threads 2 --execution cpu
compare_insertions "$hgr" 16 --threads 1 4
compare_insertions "$b" 16 --threads 1 2 4
compare_insertions "$ih" 16 --threads 1 4
compare_insertions "$b" 8 --threads 1 4 --profiles connectivity topology
cpus=16-19
compare_insertions "$a" 24 --threads 1 2 4 --profiles regular topology
compare_insertions "$b" 16 --threads 1 4
compare_insertions "$ih" 16 --threads 4
compare_insertions "$hgr" 16 --threads 1 4
cpus=10-13
compare_insertions "$a" 128 --threads 1
```

For counters only, use the probe build. The measured probe SHA-256 was
`eb3459a484070a0bec8c2fde118c631ac74bb2c852367b40569a3d28defe661c`.

```bash
PYTHONPATH="$work/lib-probe" taskset -c 10-13 python - \
  "$a" "$hgr" "$ih" "$b" 2>"$work/counts.jsonl" <<'PY'
import sys
import numpy as np
import tetrarex as trx

for path in sys.argv[1:]:
    with np.load(path, allow_pickle=False) as data:
        p, r = (np.ascontiguousarray(data[k], dtype=float) for k in ("points", "radii"))
    for weighted in (False, True):
        for n in (2, 4):
            trx.triangulate(p if weighted else p * 0.1,
                            weights=(r + 1.4) ** 2 if weighted else None,
                            threads=n, execution="cpu_spatial")
PY
cmp "$work/counts.jsonl" devguide/evidence/replay_counts.jsonl
```

For the [prepared tie fixtures](ties.md#reproduction) use the two
uninstrumented builds. Compare rows after the native identity headers.

```bash
taskset -c 10-13 python benchmarks/ties.py "$work/fixtures.npz"
taskset -c 12 python benchmarks/tie_keys.py "$work/fixtures.npz" "$work/lib-prior/tetrarex"
```
