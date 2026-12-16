# Cavity traversal without immediate backtracking

16 December 2026 · Ixtlilton · Xeon E5-2630 v4 · Linux x86_64

**Keep the incoming face on the stack.** With this change the Rust
constructor skipped 11,102,073 redundant pops across 24 instrumented
constructions. Separate uninstrumented comparisons saved a median
2.40% in elapsed time and 2.36% in aggregate CPU time over 440 pairs.
The dedicated two-thread route showed no clear benefit. Thread defaults,
arithmetic and output contracts stay unchanged. This study covers CPU
source builds. GPU and consumer timings remain separate.

## Why the skip is safe

Each pending [link](../src/mesh.rs) already identifies the destination
and the entry face in one 32-bit word. A cell pushes its neighbors only
after marking itself as removed for the current insertion. Links are
reciprocal and no slot can be recycled during traversal. Returning
through the entry face would always hit that mark. The seed has no
parent and retains all four slots. Every other expanded cell pushes
the remaining three in the same relative order. Visits through other
paths still check the mark at pop time. This keeps the order of
predicates, possible deferrals, tie witnesses and removed cells intact.
Boundary collection still examines all four faces.

## Ordered visits

The [diagnostic](../benchmarks/flood_trace.py) runs separate instrumented
Rust test binaries for ordinary and weighted QN, IH, 5CNA and 2HGR,
each on one core and with two and four spatial workers. For each site
the [recorder](../benchmarks/flood.rs) preserves attempt boundaries and
the sequence of cell IDs that passed the duplicate check, marking which
cells subsequently expanded. The sequence includes the last visit on
deferral. Sorting histories by site removes thread interleaving. Both
builds produced byte-identical histories and ordered simplex buffers for
each configuration. The driver also checked input digests and canonical
supports against the [controls](evidence/controls.jsonl).

| Phase | Attempts | First visits | Prior pops | Current pops | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Serial or common prefix | 214,810 | 9,047,426 | 16,832,694 | 12,893,033 | 23.40% |
| Local, including interrupted attempts | 377,252 | 14,181,372 | 26,055,977 | 19,990,256 | 23.28% |
| Deferred replay | 46,269 | 2,416,413 | 4,618,109 | 3,521,418 | 23.75% |
| Total | 638,331 | 25,645,211 | 47,506,780 | 36,404,707 | 23.37% |

These [counts](evidence/flood_visits.jsonl) measure work on the stack.
The change removed 50.78% of duplicate pops. The number of effective
visits stayed fixed. On weighted QN with four workers, the 4,965 deferred
insertions alone went from 493,689 to 376,473 pops. A completed flood
with `m` expansions used to pop `1 + 4m` entries. It now pops
`1 + 3m + (m > 0)`. Interrupted local attempts can discard pending work.

## Complete calls

The [first series](evidence/flood_first.jsonl) on cores 10–13 saved
2.38% over 264 pairs. A [repeat](evidence/flood_second.jsonl) on cores
16–19 covered a subset of requests and saved 2.41% over 176 pairs.
The [driver](../benchmarks/regions.py) warmed each build, alternated
which ran first and rotated core selection every two pairs. Each pair
used the same cores, input and output profile. Weighted input used Å
and `(r + 1.4)²` in Å². Ordinary input used nm.

Times include validation, worker setup, construction, merge, exact
recovery, materialization and teardown. Wall time also includes result
release. CPU time covers the process through return. Input preparation,
external checks and hashing were outside both clocks. Buffer digests
matched in every pair. The largest sampled process family used 318,764
KiB RSS including Python and verification. Savings below are medians of
`100 × (1 − current / prior)` over individual pairs. The separate
time medians can move differently.

| QN request | Route | Workers | Prior ms | Current ms | Wall saving | CPU saving | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regular | cpu | 1 | 172.60 | 165.93 | 3.59% | 3.60% | 26/32 |
| Regular | cpu_spatial | 2 | 141.03 | 135.76 | 2.32% | 1.77% | 19/32 |
| Regular | cpu_spatial | 4 | 124.56 | 123.42 | 2.27% | 1.25% | 20/32 |
| Regular | cpu_dual | 2 | 188.26 | 200.21 | −0.07% | −3.07% | 4/8 |
| Regular | cpu | 2 | 168.81 | 165.74 | 1.95% | 2.39% | 6/8 |
| Regular | cpu | 4 | 169.29 | 160.93 | 3.13% | 3.18% | 5/8 |
| Connectivity | cpu | 1 | 184.44 | 166.96 | 5.92% | 4.57% | 12/16 |
| Connectivity | cpu_spatial | 4 | 139.90 | 124.69 | 6.50% | 6.05% | 10/16 |
| Topology | cpu | 1 | 225.25 | 212.08 | 4.28% | 4.42% | 15/16 |
| Topology | cpu_spatial | 4 | 170.76 | 152.03 | 1.59% | 3.12% | 9/16 |

Across all four inputs the one-core regular calls won 93/112 pairs
and saved 2.78%. Four spatial workers won 72/112 and saved 2.37%.
The full set won 315/440. The small samples on this shared host are
exploratory. An earlier inline pilot lost five of eight four-worker
QN connectivity pairs. Its different build is excluded from the table.

## Controls

The [oracle](../benchmarks/oracles.py) reproduced the 720 generated
triangulations, eight molecular controls and [six larger comparisons
through 40,000 sites](evidence/spatial_large.jsonl). The [symbolic replay](evidence/flood_keys.jsonl)
preserved complete topology and tie events for both key choices on 77
ordinary inputs including nine ties. MolSysMT warned about legacy PDB
bond inference during preparation. Only coordinates were used and the
prepared packet digest matched. No consumer changes were required.

## Reproduction

Use the [pre-rename revision](https://git.uibcdf.org/MolI/trux/src/commit/41513df5c14e5adc81cb6192d80c263df68bd6cf)
for this entire section, including the linked build commands.
Its source, manifest and test binaries use the historical name.

The prior build and [power determinant manifest](evidence/cofactor.sha256)
belong to `ffc02c2092501f17d1659197ca7e8bf12384e9bf`. The recorded
source builds used Python 3.14.10 and Rust 1.100.0. The native digests
start with `30c7543bd677` and `a0e2d2ba2d0c` respectively. Each record
contains the complete pair of digests. Verify the [current manifest](evidence/flood.sha256)
and summarize the archived measurements from the project root.

```bash
sha256sum --quiet -c devguide/evidence/flood.sha256
python benchmarks/cofactors.py devguide/evidence/flood_{first,second}.jsonl
```

For fresh timings use the [CPU commands](../benchmarks/device/cofactors.md#cpu-builds-and-paired-runs)
with two substitutions. Set `prior` to the commit above and replace the
last QN call with `second "$qn" 8 --profiles topology connectivity --threads 4 1`.
Keep the same shell variables for the following diagnostic. Each test
executable gets its own source tree and target. Select authorized cores
and use the [shared host limits](evaluation.md).

```bash
for k in original stage; do
    python benchmarks/flood_trace.py prepare "$work/$k" "$work/$k-trace"
    (
        cd "$work/$k-trace"
        export CARGO_TARGET_DIR="$work/$k-trace-target"
        nice -n 10 taskset -c 10,11 cargo test --offline --release --lib --locked --no-run
        find "$CARGO_TARGET_DIR" -type f -executable -name 'tetrarex-*' > "$work/$k-bin"
        test "$(wc -l < "$work/$k-bin")" -eq 1
        sha256sum "$(cat "$work/$k-bin")"
    )
done
nice -n 10 taskset -c 10-13 python benchmarks/flood_trace.py compare \
    "$(cat "$work/original-bin")" "$(cat "$work/stage-bin")" \
    --case QN "$qn" --case IH "$ih" --case 5CNA "$cna" --case 2HGR "$hgr" \
    > "$work/visits.jsonl"
python - "$work/visits.jsonl" <<'PY'
from collections import Counter
import json, sys
def read(path):
    with open(path) as data:
        return [{k:v for k,v in json.loads(line).items() if k != 'binaries'} for line in data]
rows = read(sys.argv[1])
assert len(rows) == 24 and rows == read("devguide/evidence/flood_visits.jsonl")
for phase in ("initial", "local", "replay"):
    total = sum((Counter(r["phases"][phase]) for r in rows), Counter())
    print(phase, total, 100 * (1 - total["current"] / total["prior"]))
PY
```

For the optional tie check prepare only `fixtures.npz` from the
[coordinate recipe](ties.md#reproduction) in the same scratch directory.
Run `python benchmarks/tie_keys.py "$work/fixtures.npz" "$work/original-lib/tetrarex"`
with the new build on `PYTHONPATH`. Compare all rows after the build
header with the recorded replay.
