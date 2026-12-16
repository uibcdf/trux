# Directed edges in the cavity constructor

15 December 2026 · Ixtlilton · Linux x86_64 · Intel Xeon E5-2630 v4

On 5CNA (7,232 sites), weighted construction with four spatial workers
saved **3.6% and 2.6%** in two paired comparisons against the
[diagnostics snapshot](ties.md). The change also helps the serial path.
The sign varied on ordinary four-worker topology and on weighted QN.
Keep the existing execution defaults. These measurements cover TetraRex
on prepared arrays and give no estimate of end-to-end consumer latency.

## What changed

The [constructor](../src/mesh.rs) builds one tetrahedron per boundary
triangle. Adjacent oriented triangles traverse their shared edge in
opposite directions. For a triangle `[a,b,c]`, register the future
cell slots opposite `a,b,c` at `(b,c), (c,a), (a,b)`. The existing
rank pass predicts the slots by iterating the frozen free list backwards,
then counting appended cells. It visits the boundary in the same order
as the subsequent construction loop.

The second pass reads and clears the three reversed entries. It can write
a cell with all four links already known, including the exterior link.
The surviving neighbor still receives its reciprocal link. This removes
the per-edge first/second occurrence branch and avoids revisiting a
previously emitted cone cell to fill in its links.

Each face inserts three keys and consumes three. A missing or duplicate
directed edge forces an empty lookup and rejection. A successful cone
empties the table. A 65th distinct vertex clears the partial table and
selects the existing hash fallback. The dense table stays at 64 × 64
`u32` slots per mesh. No new allocation, predicate, ordering rule or
thread pool is required.

## Complete CPU calls

The [driver](../benchmarks/regions.py) alternated builds on identical
CPU sets, rotated the starting core every two pairs, and warmed up each
build once. It checks the complete requested buffers byte for byte,
including oriented row order, neighbor slots, local tables and hidden
sites where requested. It independently checks topology or canonical
regular layout outside timing. The weighted inputs use Å and
`(radii + 1.4) ** 2` in Å². Ordinary inputs use nm.

Elapsed medians include validation, thread setup and teardown, exact
recovery, merge and replay when applicable, output creation and disposal.
Hashing and input preparation are outside timing. Aggregate CPU medians
exclude disposal. Paired saving is the median of `100 × (1 − new/old)`
over pairs. It can differ in sign from a comparison of the two elapsed
medians. Negative values mean slower calls.

[First run](evidence/links.jsonl) on cores 10–13.

| Case | Profile | Schedule | Threads | Prior ms | New ms | Paired saving | Wins | CPU prior ms | CPU new ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA | regular | `cpu` | 1 | 57.96 | 55.78 | 4.0% | 22/24 | 55.89 | 54.34 |
| 5CNA | regular | `cpu_spatial` | 2 | 62.68 | 59.03 | 4.6% | 20/24 | 64.04 | 61.53 |
| 5CNA | regular | `cpu_spatial` | 4 | 48.76 | 47.12 | 3.6% | 13/24 | 81.34 | 79.82 |
| 5CNA | topology | `cpu` | 1 | 73.98 | 71.68 | 3.9% | 19/24 | 72.04 | 69.97 |
| 5CNA | topology | `cpu_spatial` | 2 | 74.37 | 72.33 | 3.4% | 19/24 | 76.28 | 74.59 |
| 5CNA | topology | `cpu_spatial` | 4 | 57.61 | 59.50 | -3.1% | 8/24 | 90.02 | 88.67 |
| 2HGR | regular | `cpu` | 1 | 136.57 | 144.36 | 2.7% | 10/16 | 136.57 | 144.35 |
| 2HGR | regular | `cpu_spatial` | 4 | 105.56 | 103.22 | 1.2% | 8/16 | 226.10 | 223.73 |
| QN | regular | `cpu` | 1 | 256.01 | 227.83 | 10.6% | 15/16 | 255.93 | 227.74 |
| QN | regular | `cpu_spatial` | 4 | 172.85 | 178.62 | -2.6% | 6/16 | 405.57 | 419.30 |
| IH | regular | `cpu_spatial` | 4 | 170.77 | 169.45 | 2.6% | 10/16 | 403.79 | 399.36 |
| 5CNA | regular | `cpu_dual` | 2 | 51.14 | 50.04 | 3.3% | 16/16 | 65.02 | 63.53 |
| 5CNA | regular | `cpu` | 2 | 56.22 | 54.36 | 4.3% | 16/16 | 58.57 | 56.71 |

[Repeat](evidence/links_repeat.jsonl) on cores 16–19. The host remained
shared and these short comparisons have appreciable scheduling noise.

| Case | Profile | Schedule | Threads | Prior ms | New ms | Paired saving | Wins | CPU prior ms | CPU new ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA | topology | `cpu_spatial` | 4 | 63.67 | 61.01 | 3.8% | 18/32 | 107.77 | 107.68 |
| 5CNA | regular | `cpu_spatial` | 4 | 51.82 | 44.15 | 2.6% | 19/32 | 96.51 | 83.25 |
| QN | regular | `cpu_spatial` | 4 | 181.39 | 176.24 | 1.6% | 18/32 | 413.61 | 409.63 |
| 5CNA | regular | `cpu` | 1 | 55.86 | 53.50 | 3.9% | 20/24 | 55.81 | 53.45 |
| 5CNA | regular | `cpu_spatial` | 2 | 45.44 | 41.41 | 5.5% | 17/24 | 65.80 | 62.54 |
| 2HGR | regular | `cpu` | 1 | 149.20 | 153.05 | 2.8% | 11/16 | 149.09 | 153.05 |
| QN | regular | `cpu` | 1 | 272.63 | 267.58 | 4.3% | 13/16 | 272.63 | 267.54 |

## Alternative tested separately

Before changing the constructor we tried [reordering local sites](evidence/links_order.patch)
by distance to the nearest partition plane. Each region compared aligned
pairs at increasing spacings of 1, 2, 4, 8 and 16 ranks, promoting the
nearer member to an earlier density level. Every tested schedule kept the
reference cell supports. The [instrumented counts](evidence/links_retries.jsonl)
give deferred sites per level and worker. On weighted 5CNA with four
threads, the original schedule deferred 1,685 sites. Stopping after
spacing 4 gave 1,440 and spacing 16 gave 1,442. The latter also reduced
retries on weighted 2HGR, QN and IH. Yet [timing without instrumentation](evidence/links_order.jsonl)
gave a 3.1% paired slowdown on weighted 5CNA with four threads. Reordering
can change local IDs, so this experiment compared canonical supports and
verified each topology separately. We discarded it. All directed-edge
timings use the unchanged insertion schedule.

## TopoMT receiving control

The [TopoMT experiment](https://git.uibcdf.org/MolI/topomt/src/commit/ed2c062cbdefba1988612a0c31bad954de2ac0de/devguide/DFND/tetrarex_symbolic_replay.md)
used [the reference commit](https://git.uibcdf.org/MolI/tetrarex/src/commit/2886290cf693c70728250f48364abc4e24bf4e77).
For each of the 77 inputs we [compared](../benchmarks/tie_keys.py) the
old and new source extensions using both coordinate order and original
selected indices as persistent keys. We repeated the nine tied cases
in reverse order with keys aligned. Within each ordering the optimized
build reproduced every topology buffer byte for byte and all symbolic
events. [Three systems](evidence/links_keys.jsonl) had different supports
between the two keys. Common tetrahedra numbered 141/237 for
`rough_surface`, 20/28 for `parallel_passages` and 317/452 for
`twin_hexagonal_pores`.

TopoMT reports 19, 38 and 39 dry banks in `rough_surface` at 1.4 Å for
SciPy, symbolic XYZ and persistent row keys. It matched all 36 wet
components using exact witnesses. Record dry observables against the
actual mesh, including provider, build, tie policy, key mapping and
execution policy. A fresh row index is unsuitable when a selection
changes between frames. TopoMT owns the atom mapping, fallback and
physical correspondence tests. We did not rerun DFND or change its
provider. The optimized source digest using the issue recipe is
`12548c866d5437e492e32afcd03974d88885ff96da62229c84fddb66eb8455f9`.

## Checks and replay

The candidate passed 27 Rust tests in debug and release and 137 Python
tests against the source extension. Tests cover a closed 62-vertex ring
with two poles (64 vertices total), overflow at 65, free-list reuse followed by append,
a malformed repeated edge and the existing large shell comparison against
SciPy/Qhull. The [728 controls](evidence/controls.jsonl) and [six larger
controls](evidence/spatial_large.jsonl) through 40,000 sites reproduced
their archived digests. All 77 [TopoMT replay rows](evidence/ties.jsonl)
matched, including strict witnesses and symbolic event hashes. The
earlier installed wheel belongs to the diagnostics snapshot. This is a
source optimization with unchanged packaging.

Use [the evaluation environment](evaluation.md) and its `a`, `b`,
`chains` and `inputs` variables. These runs used Python 3.14.10, NumPy
2.5.5, SciPy 1.18.1 and Rust 1.100.0. Use an absolute scratch path in
`work` and separate targets. The [manifest](evidence/links.sha256)
identifies the measured sources and data. The [reverse patch](evidence/links_baseline.patch)
restores the preceding constructor. The [driver patch](evidence/links_drivers.patch)
is for historical study copies that include their benchmarks and docs.

```bash
sha256sum -c devguide/evidence/links.sha256
for build in prior current order counts; do
  root="$work/$build"
  mkdir "$root"
  cp -R Cargo.toml Cargo.lock src python "$root/"
  if [ "$build" != current ]; then
    git -C "$root" apply "$PWD/devguide/evidence/links_baseline.patch"
  fi
  case "$build" in
    order|counts) git -C "$root" apply "$PWD/devguide/evidence/links_order.patch" ;;
  esac
  if [ "$build" = counts ]; then
    git -C "$root" apply "$PWD/devguide/evidence/links_counts.patch"
  fi
  target="$work/target-$build"
  CARGO_TARGET_DIR="$target" cargo build --manifest-path "$root/Cargo.toml" --locked --release --features python
  pkg="$work/lib-$build/tetrarex"
  mkdir -p "$pkg"
  cp "$root/python/tetrarex/__init__.py" "$pkg/"
  cp "$(find "$target" -path '*/release/libtetrarex.so')" "$pkg/_native.so"
  sha256sum "$pkg/_native.so"
done
export PYTHONPATH="$work/lib-current"
compare_links() {
  nice -n 10 taskset -c "$cpus" python benchmarks/regions.py "$1" \
    --baseline "$work/lib-prior/tetrarex" --rounds "$2" "${@:3}"
}
ih="$chains/8glv-IH-input.npz"
hgr="$inputs/2hgr-input.npz"
cpus=10-13
compare_links "$a" 24 --identical --threads 1 2 4 --profiles regular topology
for packet in "$hgr" "$b"; do
  compare_links "$packet" 16 --identical --threads 1 4
done
compare_links "$ih" 16 --identical --threads 4
for mode in cpu_dual cpu; do
  compare_links "$a" 16 --identical --execution "$mode" --threads 2
done
cpus=16-19
compare_links "$a" 32 --identical --threads 4 --profiles topology regular
compare_links "$b" 32 --identical --threads 4
compare_links "$a" 24 --identical --threads 1 2
compare_links "$hgr" 16 --identical --threads 1
compare_links "$b" 16 --identical --threads 1
cpus=10-13
export PYTHONPATH="$work/lib-order"
compare_links "$a" 24 --profiles regular topology
for packet in "$hgr" "$b" "$ih"; do
  compare_links "$packet" 16
done
```

With the [prepared controls](ties.md#reproduction), validate both symbolic
orders in a separate Python process using the two builds above.

```bash
PYTHONPATH="$work/lib-current" taskset -c 12 python benchmarks/tie_keys.py \
  "$work/fixtures.npz" "$work/lib-prior/tetrarex"
```

For the separate [counter build](evidence/links_counts.patch), set
`PYTHONPATH="$work/lib-counts"` and `PROMOTE` to 0 (disabled), 1, 2,
4, 8 or 16. Call `trx.triangulate` once per packet, weight choice and
spatial worker count. Collect `deferred` from each stderr JSON record
in level order. The counter build is excluded from timings.
