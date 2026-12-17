# Selecting simultaneous insertions on one GPU

16 December 2026 · Ixtlilton · GeForce RTX 2080 Ti · CUDA 12.9

Checking which earlier proposals actually won allowed more insertions
in the same round. A 64-block build with this check through the first
4,096 sites finished first in **155 of 160** comparisons with the
[previous 64-block constructor](whole_results.md). The median paired
wall time fell **9.42%**. This remains an opt-in CUDA experiment for
one mesh. Public dispatch, CPU schedules and hybrid execution are unchanged.

## Two series of complete calls

Each arrow shows the median for the reference followed by the median
for the candidate. Times are in milliseconds. Each series alternates
the starting build over ten pairs per row. The [second series](evidence/resident_elect_repeat.jsonl)
reverses case order and starts each row with the candidate. The
[first series](evidence/resident_elect.jsonl) saved 9.42% over 80 pairs
and the second saved 9.43%. Savings below are medians of
`100 × (1 − candidate / reference)` over the 20 individual pairs per row.

| Input | Geometry | Arithmetic | Rounds | First, ms | Reverse, ms | Saving | Wins |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA | ordinary | double | 256 → 190 | 17.22 → 14.26 | 24.28 → 20.06 | 17.36% | 20/20 |
| 5CNA | ordinary | mixed | 256 → 190 | 13.54 → 11.60 | 18.66 → 15.80 | 15.31% | 20/20 |
| 5CNA | weighted | double | 259 → 191 | 18.64 → 15.80 | 26.23 → 21.89 | 16.38% | 18/20 |
| 5CNA | weighted | mixed | 259 → 191 | 13.84 → 11.97 | 19.07 → 16.09 | 15.18% | 19/20 |
| 8GLV QN | ordinary | double | 736 → 663 | 78.74 → 73.20 | 77.58 → 72.90 | 6.09% | 19/20 |
| 8GLV QN | ordinary | mixed | 736 → 663 | 88.50 → 83.79 | 79.00 → 75.07 | 5.10% | 20/20 |
| 8GLV QN | weighted | double | 737 → 662 | 81.30 → 75.53 | 82.32 → 76.40 | 6.91% | 20/20 |
| 8GLV QN | weighted | mixed | 737 → 662 | 79.08 → 74.74 | 80.07 → 75.17 | 5.95% | 19/20 |

We repeated the [whole-mesh protocol](whole_results.md#time-to-usable-cells)
with the same ordered binary64 arrays, 7,232 sites in 5CNA and 36,193 in
8GLV chain QN. One host thread serves one GPU. Timing starts with host
arrays and includes validation, allocation, packing, transfers, construction,
any recovery, synchronization, release of device storage and delivery of
oriented cells and hidden IDs in NumPy. Input preparation, CUDA startup,
warmup and external checks are outside the timer. The machine was shared.
Even the reference moved from 13.84 to 19.07 ms for weighted 5CNA in
mixed arithmetic. Use the paired comparisons within each run.

## Admission rule

A proposal contains the tetrahedra to replace and the reciprocal links
at the boundary of that insertion cavity. Two proposals that overlap or
share a face conflict. Suppose A blocks B, B blocks C and A and C can
coexist, with input order A, B, C. One vote per cell can leave both B
and C waiting. The [new rule](../benchmarks/device/elect.cuh) admits
A and C together.

- Publish a 64-bit set of proposing blocks on each affected tetrahedron.
  Read those sets on removed cells and their boundary neighbors. Each
  block retains only conflicts with earlier pending site IDs.
- Admit proposals with no earlier blockers. Reject all proposals blocked
  by an admitted site. Repeat after ignoring those rejections. The order
  is acyclic. Each pass that changes the winners adds at least one.
  A single warp per block evaluates the same 64 rows using ballots.
- After the first 32 serial sites this rule runs through site count 4,096.
  A [kernel boundary](../benchmarks/device/wave.cuh) drains pending
  insertions before the original one-vote rule resumes. All rows in a
  cooperative grid use the same barriers, including failed and finished
  rows. A short final group reads only the active part of its own graph.

The extra cost is one grid barrier per elected round and
`4 × (capacity + 128)` bytes per mesh for the second claim word and the
graph. With capacity `12 × sites` this adds 347,648 bytes for 5CNA and
1,737,776 bytes for QN. The first word reuses the existing claim storage.
Each owner clears its word atomically after all graph rows have been read
from the claims. The ordinary admission path sees empty claims at the switch.

For weighted 5CNA, 16,442 proposals fell to 11,938 for 7,200 insertions
after initialization. For weighted QN, 47,099 fell to 42,191 for 36,161
insertions. Larger groups also cost more to certify. On weighted 5CNA
the number of new cell and peer pairs rose from 7,822,042 to 8,523,014.
The gain in time is smaller than the reduction in rounds.

## Selection trials

All screens were weighted. They are excluded from the 160 pairs above.

1. [Smaller edits first](evidence/resident_elect_priority.jsonl) increased
   the round count from 259 to 398 when ranking by removed cells and to
   403 by new cells on 5CNA. We dropped both options after this input.
2. [Using the graph throughout](evidence/resident_elect_greedy.jsonl)
   took 187 rounds on 5CNA and 657 on QN. Limiting retries of the vote
   to one extra pass took 194 and 662 respectively.
3. [Switching at different site counts](evidence/resident_elect_split.jsonl)
   tested 2,048, 4,096 and 40,000. The 4,096 build had the lowest median
   for three of four rows. The times were close. The choice is provisional
   on this GPU and these input orders.

## Scientific checks

The [report](../benchmarks/device/elect_report.py) matches the previous
geometry digests and baseline counters. Every call checks orientation,
canonical cells and hidden site IDs. The [reference](../benchmarks/device/hint_reference.py)
uses the strict CPU path and Qhull, with independent integer checks on
the known disagreement for rounded weighted QN. The audit verifies
that winners are independent and each rejected proposal in the graph
has an earlier winning blocker. Existing checks on reciprocal links,
sampled cavity contents and all excluded peer predicates remain enabled
in the audit builds. Different arithmetic can change the number of
certified exclusions. We require identical admissions in double and mixed.

- All complete meshes succeeded on GPU with double and mixed arithmetic
  for binary64 inputs and for explicitly rounded binary32 inputs. This
  includes launch steps of 257. Single required strict CPU recovery on
  all four rounded inputs. Single has no timing entry.
- [Session checks](evidence/resident_elect_sessions.jsonl) use five
  synthetic frames with 4,097 sites, placing one site past the switch.
  They cover ordinary and fixed-weight calls in all three precisions,
  one-frame updates, two-frame chunks with a final short chunk, cache
  reuse, and zero, one or two pinned buffers. Outputs match the CPU
  reference after the sessions close. These checks establish correctness
  on the recorded cases. Real trajectory timing remains open.
- [Additional controls](evidence/resident_elect_controls.jsonl) cover
  capacity failure, hidden sites, duplicates and partial groups. As in
  the previous study, a distant point in the weighted coordinate stress
  test triggered strict recovery in double and mixed with step 65.
  Compute Sanitizer 12.2.2 reported zero memory and synchronization
  errors and zero shared-memory hazards on the [short weighted cases](evidence/resident_elect_smoke.jsonl).
  Those runs cover small grids and cannot rule out global-memory races.

## Reproduction

Use this revision to check the evidence with NumPy, SciPy and a matching
T-Rux build. Earlier manifests, including `whole.sha256`, belong to their
original revisions. Use `7938e5f` for the previous complete comparison.

```bash
sha256sum -c --quiet devguide/evidence/elect.sha256
python -m benchmarks.device.elect_report
python -m pytest benchmarks/device/test_elect.py
```

To repeat the experiment, use the [previous build setup](whole_results.md#reproduction)
from the repository root at this revision. Run through the `common`
definition using fresh scratch storage and a separate Cargo target.
Use the same `cna` and `qn` packets and select one free GPU by UUID.
The following commands use the `nvcc` and `common` arrays from that setup.
Pin to an available host core, here 14. Archive the hashes with the results.

```bash
for name in small e2048 e4096 e40000 audit_small audit_e4096; do
    variant=(-DTRX_PACKED_HINTS=4 -DTRX_FIXED_PEER -DTRX_NEIGHBORS)
    if [[ "$name" == audit_* ]]; then variant+=(-DTRX_AUDIT); fi
    k=${name#audit_}
    if [[ "$k" == e* ]]; then variant+=(-DTRX_ELECT_UNTIL="${k#e}"); fi
    "${nvcc[@]}" "${common[@]}" "${variant[@]}" -DTRX_WAVE=64 -DTRX_HINTS=8 \
        "$PWD/benchmarks/device/resident.cu" -o "$work/cuda/$name.so"
done
sha256sum "$work/import/trux/"* "$work/cuda/"*.so > "$work/binaries.sha256"
sha256sum -c --quiet "$work/binaries.sha256"
measure_mesh() {
    local packet=$1 geometry=$2
    shift 2
    local flags=()
    if [[ "$geometry" == weighted ]]; then flags+=(--weighted); fi
    taskset -c 14 python -m benchmarks.device.whole --directory "$work/cuda" \
        --input "$packet" "${flags[@]}" "$@"
}
for f in "$cna" "$qn"; do
    for g in ordinary weighted; do
        measure_mesh "$f" "$g" --bits 64 32 --audit --builds small e4096 --repeats 5
    done
done > "$work/elect.jsonl"
for f in "$qn" "$cna"; do
    for g in weighted ordinary; do
        measure_mesh "$f" "$g" --bits 64 --builds e4096 small --repeats 5
    done
done > "$work/repeat.jsonl"
taskset -c 14 python -m benchmarks.device.elect_sessions "$work/cuda" > "$work/sessions.jsonl"
taskset -c 14 python -m benchmarks.device.whole_controls "$work/cuda" --build e4096 > "$work/controls.jsonl"
for tool in memcheck synccheck racecheck; do
    taskset -c 14 /opt/apps/cuda/12.2.2/bin/compute-sanitizer --tool "$tool" \
        --error-exitcode 1 python -m benchmarks.device.whole_controls "$work/cuda" --build e4096 --smoke
done
python - "$work" <<'PY'
import json
import sys
from pathlib import Path
from benchmarks.device.elect_report import check, match_repeat, summary
def read(name):
    return [json.loads(s) for s in (Path(sys.argv[1]) / name).read_text().splitlines()]
data, repeat = read("elect.jsonl"), read("repeat.jsonl")
check(data, read("sessions.jsonl"))
match_repeat(data, repeat)
summary(data, repeat)
PY
```

To replay the screens, run `measure_mesh` on weighted binary64 inputs.

- Apply the [priority patch](evidence/elect_priority.patch) with
  `patch -p1` to a fresh copy of `7938e5f`. Use the `small` flags above
  plus `TRX_PRIORITY=1` for `holes` or `2` for `cone`. Include audit
  builds and run `--audit --builds small holes cone --repeats 2` on 5CNA.
- Apply the [graph patch](evidence/elect_greedy.patch) to another fresh
  copy of `7938e5f`. Add `TRX_ELECTION=64` for `greedy` and `1` for
  `twice`. Run `--audit --builds small greedy twice --repeats 2` on
  5CNA then QN.
- At this revision use `--builds small e2048 e4096 e40000 --repeats 3`
  on QN then 5CNA. Each screen uses its own directory of binaries.
