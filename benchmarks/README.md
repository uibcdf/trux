# T-Ruxy benchmarks

[Reproduce a comparison](REPRODUCE.md) · [Raw records](../devguide/evidence/) · [Output definitions](../devguide/profiles.md) · [Back to T-Ruxy](../README.md)

**What does it cost to get usable 3D mesh data into NumPy?** Start
with the output your application needs. Cells, indexed topology and a
stream of independent frames have different costs.

Measurements from 16–18 December 2026 on Ixtlilton, Linux x86-64, Intel
Xeon E5-2630 v4. The local `0.1.0` build runs on CPU. GPU and hybrid
results come from separate experiments on an RTX 2080 Ti.

[Resident sessions on saved molecular dynamics frames](../devguide/real_stream_results.md)
compare two real trajectories, three precision modes, the fixed hybrid
route and matching CPU construction. The return on staging and the
best worker budget depend on the workload. Both double and mixed ran
without host recovery on the measured frames.

[Matching CUDA reservations to the call pattern](../devguide/capacity_results.md)
cut startup latency for individual updates and reduced device memory.
Deferring slots until a pipelined chunk advanced the first result in
all eight interleaved cases. The first chunk paid the deferred cost.

[Preparing the same insertion map in Rust](../devguide/planner_results.md)
reduced median time to the first GPU result by **11.36%** across
eight cases. Across 16 longer GPU and hybrid workloads the median
session saving was **1.00%**, with four regressions. The planner
runs once per session. Both versions use the same CUDA constructor
on two structures with synthetic motion.

[Interleaving spatial ranks](../devguide/scatter_results.md)
reduced median paired time per GPU update by **7.92% to 14.94%**
over the shuffled controls in eight comparisons. Whole sessions
alternating individual calls with chunks improved in **14 of 16**
GPU and hybrid cases. Planning cost matters on 8GLV QN. On short
streams in original file order, a simple shuffle was faster on
ordinary QN. These results use simulated motion and fixed weights.

[Selecting the kernel by frame count](../devguide/split_results.md)
preserved both sets of compiled instructions. Over 16 workloads,
the median paired session time fell **0.65%** against the original
round votes and rose **0.30%** against deferred completion. These
differences are small and vary by workload. The selector remains
an experimental CUDA option.

[Reusing a CUDA barrier across frames](../devguide/finish_results.md)
reduced paired chunk time per frame by **0.87% to 1.81%** across
eight weighted cases on GPU and hybrid routes. In complete sessions
the same change ranged from a **0.37% cost** to a **1.66% saving**.
These streams use synthetic motion and fixed weights. The option
remains experimental.

[Separating CPU cores for CUDA service](../devguide/placement_results.md)
left the number of late CPU completions unchanged at fixed splits.
Paired session time improved by 0.51% on QN and rose by 0.68% on
5CNA. The experiment uses four matched pairs per case.

[CPU rounds and CUDA completion](../devguide/rounds_results.md)
compare assigning one and two frames per CPU worker. Two rounds
finished earlier in **77 of 96** paired chunks on 5CNA. One round
won all **96** on QN. Steady already avoided two rounds on QN.
A 15% margin on additional rounds gave no consistent session gain.

[Measuring worker startup](../devguide/overlap_results.md) improved
detection of three available workers from **49 to 103 of 108** calls.
On weighted QN the new scheduler saved **1.26%** with changes to
the pool and **1.80%** with workers sharing cores against Adaptive.
On 5CNA each won half the pairs. Supplying a known limit was faster
than the new policy in all six shared-core 5CNA pairs.

[Automatic CPU capacity estimates](../devguide/adaptive_results.md)
reduced latency on the first QN chunk after a drop to one worker
from **463.56 to 215.52 ms**. On complete sessions with synthetic
motion, the automatic scheduler saved **13.65%** over the previous
Rate policy and **4.52%** over the GPU alone. An explicit
worker limit remains useful when available. On 5CNA with workers
sharing cores, automatic scheduling cost 2.55% more than supplying
the limit.

[Fixed-size streams and changing CPU budgets](../devguide/steady_results.md)
tested twelve chunks with fixed weights and mixed GPU arithmetic.
When the caller reduced the CPU worker limit from three to one and
restored it, the new hybrid scheduler saved **9.53%** on 5CNA and
**9.92%** on QN against the previous policy. The savings against
GPU service alone were **4.99%** and **6.69%**. Both tests used
synthetic motion. The caller supplied the limits.

[Separating the cost of starting the CPU workers](../devguide/rate_results.md)
reduced the time for four later 5CNA chunks by **7.91%** against
the previous worker policy. The same comparison on 8GLV QN saved
**0.31%**. Across the complete sessions starting with a long chunk,
the new hybrid policy saved **7.57%** on 5CNA and **9.01%** on QN
against GPU service alone. These runs use fixed weights, synthetic
motion and mixed device arithmetic.

[Scheduling CPU workers alongside the GPU](../devguide/worker_results.md)
saved **5.57%** over GPU service alone and **10.88%** over the previous
adaptive scheduler on weighted QN with mixed arithmetic. The largest
gain came on the first chunk. In [the next three chunks](../devguide/worker_results.md#after-calibration),
the difference against the previous policy narrowed to a 0.89% saving
on QN and a 2.44% slowdown on 5CNA. Both use synthetic motion.

[Compact CUDA transfers](../devguide/transfer_results.md) halve the
pinned payload for cell indices. On weighted QN in mixed arithmetic,
combining 16-bit transfers with groups of four instead of three
saved **4.97% per frame on GPU** and **2.59% in hybrid** with a fixed
CPU share. The NumPy result still contains owned `int32` arrays.
The [memory comparison](../devguide/transfer_results.md#memory-and-opening-time)
separates the effect of changing the transfer format alone.

[Fewer barriers during insertion](../devguide/round_results.md)
saved **1.77–6.05%** per individual update in double and mixed
arithmetic, relative to the build with earlier reads. Across the
eight workloads, 43 of 48 paired session medians improved.
The [GPU and hybrid chunk comparison](../devguide/round_results.md#alternating-updates-and-chunks)
uses a separate workload with synthetic motion and fixed weights
or ordinary triangulation.

[Earlier cell reads during insertion](../devguide/fetch_results.md)
saved **1.87–4.17%** per update across the eight measured workloads
in a paired comparison. The new build won 40 of 48 session medians.
For individual calls, [session capacity](../devguide/fetch_results.md#session-capacity)
also matters. On weighted QN, removing two unused transfer slots cut
median opening time from 24.79 to 2.37 ms in a separate mixed run.
All measurements use synthetic motion.

[Individual updates in an open GPU session](../devguide/live_results.md)
used the same writable array for each frame. Parallel compaction cut
median latency from **22.17 to 20.60 ms** on weighted 8GLV QN in mixed
precision. Including setup, the seed and close, those short sessions
were tied within 0.1%. This experiment used synthetic motion and
measured individual calls separately from the hybrid workload below.

[Interleaving frame updates and hybrid chunks](../devguide/collect_results.md)
tested a wider grid and a single host pass to copy and validate cells.
On weighted 8GLV QN, single-frame latency fell from **30.61 to 24.79 ms**.
Long chunks took **9.20 ms per frame** with three CPU workers assisting
the GPU and 10.04 ms with the same output operation on GPU-only service.
The new hybrid route beat the previous one in 31 of 32 complete sessions
across both inputs and geometries. On 5CNA, complete sessions with the
optimized GPU alone came within 1% of the new hybrid route in median
paired time. All four routes used synthetic motion and mixed precision.

[Expanding the CUDA grid for one mesh](../devguide/span_results.md)
reduced complete construction time by **6.91–11.25%** on 8GLV QN
across ordinary and weighted triangulation in double and mixed
precision. The wider constructor won 79 of 80 pairs against the
earlier GPU version. On 5CNA each median paired change was below
1% in magnitude. Groups of three QN frames share the GPU and leave
too few blocks per mesh to use the wider grid.

[Ten consecutive calls](../devguide/sustain_results.md) with three
CPU workers assisting one GPU saved a median **6.76% on weighted
5CNA** and **7.52% on weighted 8GLV QN** against GPU-only service.
All twelve paired sessions were faster, including opening, calibration
and close. The earlier hybrid policy already captured much of that
gain. The [per-call measurements](../devguide/sustain_results.md#where-time-is-spent)
show how many frames used the extra CPU workers. These sessions replay
synthetic motion with large chunks already available.

[Sharing CUDA blocks between frames](../devguide/chunk_results.md)
saved **16.03%** in median paired time for complete synthetic sequences
against the previous 128-block implementation. With two pinned slots,
a group of 9 frames on weighted 5CNA reached 2.47 ms/frame and 3
frames on weighted 8GLV chain QN reached 15.02 ms/frame in a separate
rotation of six settings. These are warm mixed-precision measurements.
See the [single-update table](../devguide/chunk_results.md#latency-and-throughput)
for latency and device memory.

[Storing visit marks in shared memory](../devguide/block_results.md)
reduced the device allocation for one weighted QN frame in mixed
precision from **232.36 to 20.30 MiB**. The 5CNA session went from
46.43 to 4.06 MiB. Complete calls saved **5.14%** in paired wall
time against the previous 128-block CUDA build. The session study
also compares one and two copies of a prepared frame.

[Using up to 128 blocks after site 4,096](../devguide/late_results.md)
saved **19.85%** in paired wall time on weighted 8GLV chain QN
in mixed precision. The two runs went from 49.54 to 39.53 ms and
from 49.61 to 39.87 ms. Weighted 5CNA saved **4.30%** in the same
mode. This option needs an extra 106 MiB per resident QN frame
or 21 MiB per 5CNA frame. The reference still uses 64 blocks.

[Certifying simultaneous insertions from the old mesh](../devguide/ridge_results.md)
reduced median paired wall time by **27.27%** across 160 calls paired
with the previous CUDA build. In mixed arithmetic on weighted 8GLV
chain QN, the two runs went from 74.49 to 49.49 ms and from 74.69
to 50.02 ms. The direct audit verified all 54,824,392 pairs for
this input.

[Resolving competing insertions](../devguide/elect_results.md) early in
construction saved a median **9.42%** against the previous cooperative
GPU build across 160 pairs. On weighted 5CNA the number of rounds fell
from 259 to 191. On weighted 8GLV chain QN it fell from 737 to 662.
These comparisons used a fresh baseline in each series.

In the earlier [whole-mesh study](../devguide/whole_results.md), the
cooperative CUDA build saved a median **25.64%** across 64 pairs
against the previous 64-block build. With weights, 5CNA took 13.80 ms
in mixed precision and 8GLV chain QN took 60.36 ms in double precision.
The fastest matching CPU medians were 26.51 and 124.50 ms. Single
precision required CPU recovery on all four complete inputs.

The [point location experiments](../devguide/search_results.md)
saved a median 1.19% on 384 paired CPU requests and 9.95% on 96
paired CUDA requests. Each figure compares two builds of the same
backend. On one complete weighted 5CNA mesh, a CPU core took
29.17 ms and the single-block mixed-precision GPU kernel took
103.47 ms including transfers. On 32 independent weighted subsets of 2,048
sites each, four CPU workers took 77.13 ms and the GPU took 63.41 ms.

The [exterior cell study](../devguide/exterior_results.md) compares two
T-Rux CPU builds on the same inputs. The newer build saved a median
3.44% across 392 paired molecular requests. The comparisons with other
libraries below retain their original builds and measurements.

## One CPU core with CGAL and Geogram

We ran 14 clouds twice, once for oriented Delaunay cells (`minimal`)
and once for canonical weighted cells and hidden site IDs (`regular`).
Twelve clouds are generated from seeds. Two come from prepared molecular
coordinates. The [input set](../devguide/cgal_results.md#paired-wall-times)
ranges from 1,024 to 36,193 sites and includes uniform, clustered,
thin and nearly spherical distributions.

| Comparison | Requested output | Median ratio | Range | Faster T-Rux calls |
| --- | --- | ---: | ---: | ---: |
| CGAL 6.1.1 | `minimal` | **1.82×** | 1.64–2.00× | 84/84 |
| CGAL 6.1.1 | `regular` | **1.98×** | 1.80–2.25× | 84/84 |
| Geogram 1.10.1 | `minimal` | **1.25×** | 1.17–1.36× | 83/84 |
| Geogram 1.10.1 | `regular` | **1.64×** | 1.48–1.75× | 84/84 |

Each ratio divides the other adapter's median time by T-Rux's median
on the same request. **Above 1× favors T-Rux.** The table gives the
median and range across the 14 input ratios. The last column counts
pairs where T-Rux finished first, six per input with alternating order. Each
comparison has its own T-Rux timings.

Both sides start with the same float64 arrays and finish with usable
NumPy outputs. Times include conversion inside each adapter, insertion
and output preparation. The results apply to these interfaces and this
host. They cannot rank native algorithms independently of their bindings.

- [CGAL timings and memory](../devguide/cgal_results.md) include an
  [integer check](../devguide/cgal_results.md#five-disputed-sites-on-weighted-qn)
  of five disputed sites on weighted QN.
- [Geogram timings and memory](../devguide/geogram_results.md) include
  the fourth coordinate used to encode weights. The original weights
  remain authoritative during validation.

## SciPy and Qhull on one CPU core

The ordinary Delaunay request here includes neighbors. Full topology
adds reciprocal slots, unique faces and edges, and the IDs relating
them to each tetrahedron. SciPy returns the cells and neighbors.
The reference uses NumPy to build the other requested tables.

| Input | Output | SciPy/Qhull (ms) | T-Rux (ms) | Ratio |
| --- | --- | ---: | ---: | ---: |
| 5CNA | Cells and neighbors | 177.23 | 31.50 | 5.63× |
| 5CNA | Full topology | 811.11 | 37.95 | 21.37× |
| 8GLV QN | Cells and neighbors | 1,219.29 | 186.19 | 6.55× |
| 8GLV QN | Full topology | 4,603.39 | 220.81 | 20.85× |

Each time is the median of four alternating pairs after warm-up.
The larger ratios include the cost of that NumPy reconstruction.
An application that rebuilds the same tables may see little benefit,
as the [first TopoMT graph trial](../devguide/results.md#time-to-a-topomt-graph)
illustrates. [Full protocol](../devguide/results.md#installed-t-rux-comparison-on-16-december-2026)
and [raw times](../devguide/evidence/topology_0_1_0.jsonl) are available.

## From one mesh to many frames

For **one mesh**, see [CPU scheduling](../devguide/orientation_results.md#complete-cpu-calls)
and [two-thread execution](../devguide/pair_results.md). For **two
independent meshes**, use the [paired API](../README.md#two-independent-meshes).
These studies separate work within a mesh from work across meshes.

For **trajectory chunks**, the earlier fixed-split table gives median milliseconds
per completed frame, using three passes of synthetic motion with fixed
weights. The experimental CUDA and hybrid constructors return oriented
cells and hidden sites. Each GPU column includes a host service thread.
The number after the plus sign counts extra CPU workers building other
frames. CPU (4) uses four independent workers.

| Sites | GPU group | CPU (4) | GPU | GPU + 1 | GPU + 2 | GPU + 3 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 32 | 0.149 | 0.084 | 0.143 | 0.093 | 0.084 |
| 1,023 | 32 | 1.233 | 0.514 | 0.912 | 0.796 | 0.576 |
| 7,232 | 8 | 8.983 | 4.437 | 5.966 | 6.860 | 4.545 |
| 36,193 | 4 | 50.547 | 26.617 | 29.038 | 35.175 | 30.154 |

The GPU alone had the smallest median for the three larger site counts. A fixed
CPU split can leave one side waiting for the other. These warm service
times include transfers and synchronization after the seed frame.
See [startup and close costs](../devguide/hybrid_results.md#timings),
[precision controls](../devguide/hybrid_results.md#validation-and-package-identity)
and [device experiments](device/README.md).

With the newer CUDA grid, [adaptive CPU and GPU scheduling](../devguide/balance_results.md)
reduced median service time for four variable weighted QN chunks from
834.0 ms with a fixed split to 544.7 ms. The GPU alone took 518.3 ms.
The [larger chunks](../devguide/balance_results.md#larger-chunks)
show how a longer queue changes the comparison. Session times include
the first call used to estimate CPU and GPU speed.

For **live updates**, measure time from the arrival of one frame to a
usable result. In a separate [streaming trial](../devguide/stream_results.md#choosing-a-route),
weighted QN took 59.2 ms per cached GPU update. The 26.6 ms above is
a throughput figure for already available frames. Real trajectory
behavior and complete molecular analyses still need validation.

## Verify the tables

From the repository root, use Python 3.11 or later. These commands read
tracked JSONL files and require no compiled extension or GPU.

```bash
python -m benchmarks.summary
python -m benchmarks.summary --check
```

To run new measurements, follow the [reproduction guide](REPRODUCE.md).
