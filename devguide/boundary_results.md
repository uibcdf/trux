# Compacting the cavity boundary

16 December 2026 · Ixtlilton · Xeon E5-2630 v4 · Linux x86_64

**Keep the 16-cell groups for CPU construction.** In 304 paired
T-Rux requests the median saving was 6.98% in elapsed time and 6.73%
in process CPU time. The new collector won 258 pairs. All requested
output digests matched. This study covers source builds on one host.
Scheduling defaults, numerical predicates, consumer code and GPU
implementations stay unchanged.

## Complete CPU calls

The [first series](evidence/boundary_first.jsonl) used cores 10–13
and saved 6.98% in 184 pairs. The [repeat](evidence/boundary_second.jsonl)
on cores 16–19 saved 6.93% in 120 pairs with a subset of schedules.
The [driver](../benchmarks/regions.py) warmed each build once, used
identical cores within pairs, alternated which ran first and rotated
the starting core every two pairs. The combined statistic weights each
pair equally. Separate medians in milliseconds can move differently
from the median of `100 × (1 − current / prior)` within pairs.

The clocks include validation, worker setup, construction, fallback,
merges, materialization and teardown. Wall time includes releasing the
result. CPU time includes all process threads through return. Both
exclude packet preparation, hashing and independent output checks.
The largest sampled process-family RSS was 331,852 KiB including the
interpreter and validation. Inputs are 8GLV QN and IH, 5CNA and 2HGR.
Regular requests use Å and `(r + 1.4)²` in Å². Ordinary requests use nm.

| QN request | Route | Workers | Prior ms | Current ms | Wall saving | CPU saving | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regular | cpu | 1 | 172.42 | 155.36 | 9.52% | 9.49% | 23/24 |
| Regular | cpu_dual | 2 | 173.36 | 168.35 | 6.81% | 5.44% | 8/8 |
| Regular | cpu | 2 | 163.96 | 162.04 | 2.90% | 2.24% | 6/8 |
| Regular | cpu | 4 | 165.44 | 156.65 | 4.18% | 5.31% | 6/8 |
| Regular | cpu_spatial | 2 | 129.36 | 121.63 | 5.67% | 6.25% | 21/24 |
| Regular | cpu_spatial | 4 | 118.15 | 112.26 | 4.00% | 4.05% | 20/24 |
| Connectivity | cpu | 1 | 159.72 | 144.90 | 10.35% | 10.35% | 16/16 |
| Connectivity | cpu_spatial | 4 | 123.04 | 114.81 | 8.79% | 8.21% | 13/16 |
| Topology | cpu | 1 | 221.87 | 198.95 | 7.42% | 7.52% | 16/16 |
| Topology | cpu_spatial | 4 | 149.29 | 141.31 | 4.72% | 5.08% | 13/16 |

Across the four inputs, one-core regular construction saved 7.86%
and won 70/72 pairs. Four spatial workers saved 3.66% and won 50/72.
Results on the shared machine vary. Four-worker IH saved just 1.16%
in 16 pairs, and the two-worker spatial path on 5CNA won only four
of eight regular comparisons. The fastest measured QN regular path
still used four spatial workers. The specialized two-thread path
improved but remained slower than the one-core call.

The parent mesh source and native digests begin with `c0af02af`
and `1e29fc13`. The new pair begins with `d832ffd2` and `629466ff`.
The full native digests are in each paired record.

## Collection and order

A completed, nonempty flood supplies a list of cells to replace. A face
survives exactly when the cell across it lacks the removal bit. The
[constructor](../src/mesh.rs) still reads all four neighbors of each
removed cell. It now fills an array of 64 candidate records, processing
up to 16 cells per group. Each record holds three oriented vertex IDs
and a reciprocal link, all `u32`. A write advances the cursor only when
the face survives. The next candidate overwrites an internal face.
One append per group copies only the valid prefix to the boundary.

Before candidate number `i` (zero based), the cursor is at most `i`.
All writes fit in 64 records even when every face is exposed. A final
internal face cannot leak past the copied prefix. The temporary array
costs 1 KiB per active collector. The variable length boundary still
needs storage proportional to the number of exposed faces. There is
no scratch array proportional to all four candidates per removed cell.
A group may be empty after filtering. Partial groups and groups with
all faces exposed follow the same rule.

This preserves removal order, face slot order, winding and reciprocal
links. The downstream cone reads the list in reverse and predicts
free-slot reuse from that order. No cone starts until the entire
boundary is available. A hidden site or interrupted regional attempt
exits before this pass. The [unit test](../src/mesh.rs) covers all
16 mask patterns twice, the vertex at infinity, permuted neighbor
slots, a preexisting free-list prefix and a final partial group.

## Alternatives

Each pilot used eight weighted pairs on QN and eight on 5CNA per
schedule. Cells in the table show median paired wall savings and wins.
The pilot binaries are separate from the main comparison.

| Collector | One core | Four spatial workers | All 32 pairs |
| --- | ---: | ---: | ---: |
| [Four-bit face mask](evidence/boundary_mask.patch) | 4.97% · 12/16 | 5.34% · 10/16 | [4.97%](evidence/boundary_mask.jsonl) |
| [Whole cavity buffer](evidence/boundary_compact.patch) | 8.04% · 14/16 | 0.79% · 9/16 | [6.05%](evidence/boundary_compact.jsonl) |
| [Record during traversal](evidence/boundary_capture.patch) | 3.82% · 12/16 | −3.36% · 7/16 | [3.31%](evidence/boundary_capture.jsonl) |
| [Groups of 16](evidence/boundary_batch.patch) | 8.08% · 16/16 | 0.98% · 9/16 | [7.07%](evidence/boundary_batch.jsonl) |

Capturing the boundary during traversal requires the originating slot
even on duplicate visits. The prototype doubled each stack entry to
eight bytes and kept a mask for each removed cell. It lost time with
four workers. Whole-cavity compaction needed room for four full records
per removed cell until truncation. The small groups kept the one-core
gain with bounded scratch. The mask remains a plausible alternative
on four workers. These screens are too small to select a different
collector by thread count.

## Isolated cost and controls

The [trace driver](../benchmarks/flood_trace.py) instruments two
separate test crates. It records the start and end of each completed
boundary pass. After stopping the clock it enumerates all four slots
with the original selection rule and checks the actual ordered
`(face, reciprocal link)` tuples one at a time. The driver compares
first visits, expansion decisions and emitted cell bytes between builds.
The visit and cell digests also matched the [previous trace](evidence/flood_visits.jsonl)
in all 24 configurations. These cover the four inputs, both weight modes
and one, two and four workers.

| Phase | Candidate faces | Kept | Prior ms | Current ms |
| --- | ---: | ---: | ---: | ---: |
| Serial or common prefix | 16,617,884 | 5,591,702 | 147.907 | 74.383 |
| Completed local insertions | 24,841,820 | 8,430,862 | 288.269 | 126.835 |
| Deferred replay | 4,571,840 | 1,459,008 | 41.002 | 20.483 |
| Total | 46,031,544 | 15,481,572 | 477.179 | 221.701 |

The [diagnostic sums](evidence/boundary_visits.jsonl) include clock
overhead and overlapping worker intervals. Each configuration was
traced once per build, prior first. The 53.54% reduction in the sum
describes the extraction loop under instrumentation. Use the separate
paired measurements above for request latency. The counters omit
interrupted attempts because those never reach collection.

The [independent checks](../benchmarks/oracles.py) reproduced
[720 generated triangulations and eight saved controls](evidence/controls.jsonl)
and [six larger comparisons](evidence/spatial_large.jsonl) through
40,000 sites. The [ordinary replay](evidence/boundary_keys.jsonl)
preserved both symbolic key policies on 77 cases including nine ties.
Only coordinates entered the replay. Their digest matched despite the
legacy PDB bond inference warning during preparation.

## Reproduction

Run from the repository root using the [evaluation environment](evaluation.md)
and Bash. The recorded builds used Python 3.14.10 and Rust 1.100.0.
Check the [manifest](evidence/boundary.sha256) and summarize the
stored series with the [paired report](../benchmarks/cofactors.py).

```bash
sha256sum --quiet -c devguide/evidence/boundary.sha256
python benchmarks/cofactors.py devguide/evidence/boundary_{first,second}.jsonl
for variant in mask compact capture batch; do
    python benchmarks/cofactors.py "devguide/evidence/boundary_$variant.jsonl"
done
```

For new measurements, use permitted physical cores and the local
resource monitor. Each build has a separate source and Cargo target.
The commands give the original machine's core sets and input locations.
Run one series at a time.

```bash
set -eu
work=$(mktemp -d)
prior=853b873aa74f19a11952e6e3c0b70dd4a43bd027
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
    sha256sum src/mesh.rs
    nice -n 10 taskset -c 10,11 cargo build --offline --release --features python --locked
    cp "$(find "$CARGO_TARGET_DIR" -type f -path '*/release/libt_rux.so')" "$lib/_native.so"
    cp python/trux/*.py "$lib/"
    sha256sum "$lib/"*
)
build_variant original
build_variant stage
export PYTHONPATH="$work/stage-lib"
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
first "$qn" 8 --profiles connectivity topology --threads 1 4
first "$qn" 8 --profiles regular --threads 2 --execution cpu_dual
first "$qn" 8 --profiles regular --threads 2 4 --execution cpu
second() { bench second 16-19 "$@"; }
second "$qn" 8 --profiles regular --threads 4 2 1
second "$hgr" 8 --profiles regular --threads 4 1
second "$cna" 8 --profiles topology regular --threads 4 1
second "$ih" 8 --profiles regular --threads 4 1
second "$qn" 8 --profiles topology connectivity --threads 4 1
python benchmarks/cofactors.py "$work"/{first,second}.jsonl
```

To replay a pilot, set `variant` to the corresponding name in the first
block and run this once per variant after the source setup.

```bash
cp -R "$work/original" "$work/$variant"
patch -p1 -d "$work/$variant" <"devguide/evidence/boundary_$variant.patch"
build_variant "$variant"
for packet in "$qn" "$cna"; do
    PYTHONPATH="$work/$variant-lib" bench "$variant" 10-13 "$packet" 8 \
        --profiles regular --threads 1 4
done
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
