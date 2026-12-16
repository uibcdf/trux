# Power predicates on CUDA, SYCL and OpenCL

15 December 2026 · Ixtlilton · Linux x86_64 · Xeon E5-2630 v4 · one RTX 2080 Ti

**Keep the current insertion walk on CPU.** CUDA and SYCL took 5.73 and
5.81 ms to replay all 1,532,594 weighted QN queries at once, including
transfers. Even giving the GPU every query for one insertion in advance,
waiting after each insertion cost 677 and 1,070 ms respectively. Serial
Rust took 52.13 ms to answer the same sequence. The next GPU experiment
should target a stage with many independent decisions already available.
Keep SYCL as the first portable candidate alongside the CUDA reference.
OpenCL remains useful for checking the same source on another runtime.

The CPU built every mesh. These times measure **replay of power signs**
alone. The public `gpu` and `hybrid` requests still fail explicitly.
No consumer, dependency or selection default changed.

## Which queries can run together?

The [recorder](../benchmarks/device/probe.rs) observes every
`Mesh::power_sign` call in a disposable serial build. For each contiguous
run with the same query site, count how many tetrahedra were tested.

| Prepared case | Queries | Runs | Median per run | 95th percentile | Largest |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | 290,926 | 7,228 | 39 | 65 | 141 |
| 5CNA weighted | 299,495 | 7,228 | 40 | 67 | 145 |
| 8GLV QN ordinary | 1,493,353 | 36,189 | 40 | 68 | 191 |
| 8GLV QN weighted | 1,532,594 | 36,189 | 40 | 70 | 188 |

Every new cavity depends on the mesh from previous insertions. Within a
cavity a returned sign also determines which neighbors get visited. The
run size is therefore optimistic for a synchronous implementation.
The [grouping experiment](evidence/device_sites.patch) pretends all
queries for 1, 8, 32 or 128 consecutive sites are available at once.
Upload points once per replay, then upload indices, launch, read signs
and wait once per group. This measures the cost of a given number of
round trips. It grants future knowledge to the device and omits the
work needed to find independent candidates.

Medians in ms over [eight rotated samples](evidence/device_sites.jsonl)
after one warm-up per schedule. Two physical host cores were available
to the driver. Neither computed geometry during the timed interval.

| Weighted input | Engine | 1 site | 8 sites | 32 sites | 128 sites |
| --- | --- | ---: | ---: | ---: | ---: |
| 5CNA | CUDA | 140.23 | 18.36 | 5.37 | 2.73 |
| 5CNA | SYCL | 221.37 | 35.19 | 9.26 | 3.62 |
| 5CNA | OpenCL | 258.84 | 38.02 | 10.07 | 4.22 |
| QN | CUDA | 677.04 | 93.80 | 28.14 | 13.33 |
| QN | SYCL | 1,070.00 | 169.98 | 45.34 | 19.56 |
| QN | OpenCL | 1,386.21 | 196.93 | 51.96 | 23.82 |

On weighted QN, even 128 sites per wait gave CUDA only 2.90 ms of
headroom against four Rust workers. Any candidate generator, consistency
check, extra transfer or recovery must fit into the comparison. These
artificial groups establish no safe production batch size.

## One large batch

Each value is a median in ms. [Rust](evidence/device_cpu.jsonl) executes
the existing indexed predicate with its mesh-wide bound, local check and
exact fallback. Timing includes collecting a new byte vector. A serial
loop and a reused four-worker Rayon pool alternate for 12 measurements
each. The Rust process can run on physical cores 10–13. The serial loop
uses one thread. The [device runs](evidence/device_gpu.jsonl) reuse
allocated buffers, with one host core (12) available here. Full replay
charges uploads of sites and indices, launch, output transfer and wait.
Each device median pools 12 rotated samples per process from two runs
in opposite engine order after warm-up. The first full call is separate.
Small differences can reflect clock changes or other activity on this
shared machine. The two QN timings for SYCL and CUDA are close enough
to warrant testing both on a complete stage.

| Prepared input | Rust serial | Rust 4 | CUDA | SYCL on CUDA | OpenCL |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | 6.59 | 2.01 | 1.03 | 1.04 | 1.97 |
| 5CNA weighted | 9.12 | 2.75 | 1.07 | 1.10 | 1.97 |
| QN ordinary | 39.69 | 16.02 | 5.50 | 5.54 | 6.85 |
| QN weighted | 52.13 | 16.23 | 5.73 | 5.81 | 7.06 |

## Transfers, waits and host affinity

For weighted QN, `resident` starts after both inputs are on the GPU and
includes reading all decisions. `dispatch` times launch through completion
and verifies the output after the timer stops. `chunks` transfers points
once, then sends queries in sequential blocks of 4,096 with a result
transfer and a wait per block. Times below are ms. The second pair of
processes used cores 12 and 13. This changes the CPU affinity available
to the driver. It adds no CPU predicate worker.

| Engine | Host cores | Full | Resident | Dispatch | Chunks |
| --- | ---: | ---: | ---: | ---: | ---: |
| CUDA | 1 | 5.73 | 1.55 | 1.29 | 16.69 |
| SYCL | 1 | 5.81 | 1.40 | 1.13 | 24.15 |
| OpenCL | 1 | 7.06 | 2.60 | 1.52 | 371.54 |
| CUDA | 2 | 5.66 | 1.33 | 1.06 | 16.35 |
| SYCL | 2 | 5.83 | 1.36 | 1.08 | 23.79 |
| OpenCL | 2 | 8.19 | 1.97 | 1.45 | 33.18 |

OpenCL was particularly sensitive to host affinity when the caller
waited repeatedly. The same change increased its full-batch median.
The experiment does not identify which driver mechanism caused this.

The CPU prepares 32 bytes per site, 20 per query and one output byte per
query. The largest explicit device allocation total was 33,342,650 bytes
for weighted QN. Driver memory and peak device memory are unmeasured.
The local monitor sampled process RSS and thread count every 300 ms.
The largest observed RSS and thread counts across the four molecular
inputs in the main experiment were 141,252 KiB and 4 for CUDA, 143,296 KiB
and 5 for SYCL, and 156,120 KiB and 8 for OpenCL. Thread counts include
runtime threads. Sampling can miss peaks.

Each process checks the GPU UUID and creates its context or queue and
buffers. Setup includes OpenCL program building. Across 16 molecular
processes per engine, median setup and explicit close times in ms were
372.83 and 0.72 for CUDA, 339.06 and 1.07 for SYCL, and 366.21 and 84.83
for OpenCL. Initialization dominates isolated calls. The records separate
`setup_ns`, `first_ns` and `close_ns`. Reading input files, host array
preparation, comparison, exact verification, process startup and runtime
shutdown after leaving the runner are outside these timers.

## Numerical checks

The [common source](../benchmarks/device/power.h) translates the
[local power bound](design.md) to one FP64 predicate with contraction
disabled and no fast math. It returns 1 for negative, 2 for positive
and 0 for unresolved. Only the exact oracle can return 3 for a tie.
The device checks the local bound directly. Every replay checks all
returned bytes against the initial replay, whose accepted signs are
compared with Rust arbitrary-precision results for **every query**.
The CPU reference also checks every sign. All three device paths
produced identical decision bytes across schedules and runs.

- The four serial CPU meshes matched the frozen canonical cells. All
  3,616,368 molecular queries were resolved with zero sign disagreements.
  Ordinary coordinates use nm. The weighted fixtures use Å and weights
  `(radius + 1.4 Å)²`. The packet recipe belongs to these fixtures only.
- Stress cases include both orientations, exact co-sphericity, translations,
  powers of two, small displacements and weight-only changes. There were
  36 unresolved decisions out of 48 ordinary cases and 84 out of 192
  weighted cases. The two sets contain 12 true ties each. All 24 were
  deferred, with their zero signs preserved.
- The [independent check](../benchmarks/device/verify.py) converts original
  binary64 inputs to scaled integers and expands the lifted 5 by 5
  determinant by permutations. It covers all 240 stress queries, every
  unresolved decision and 64 evenly spaced queries per molecular trace.
  Offline repair reproduced every exact oracle byte. It is outside the
  device timings. The device harness has no production recovery path.

These empirical controls leave formal device error analysis, exact recovery
inside complete calls and qualification on other hardware open.

## Reproduction

Use the [build and replay instructions](../benchmarks/device/README.md)
and [manifest](evidence/device.sha256). The production tree is unchanged
from `8b0177b528f2da91d6e5a536b9e9f6dfa1487417`. To check the previous
[weighted output study](regular_results.md) with its own manifest, extract
that commit into a clean temporary directory using `git archive`.

The measured compiler setup used Rust 1.100.0, Python 3.14.10, NVIDIA
driver 580.196.07, CUDA 12.9.86 with GCC 11.4, OpenCL C 1.2 with GCC
15.2 on the host and [AdaptiveCpp](https://github.com/AdaptiveCpp/AdaptiveCpp/tree/9f842c701a599107cc6d117d3539f971036363a1)
25.10.0 with Clang/LLVM 20.1.8. Its minimal compiler profile enabled
CUDA and disabled ROCm. Clang warned that CUDA 12.9 exceeds the latest
partially supported version (12.8). A CUDA 12.2 include directory supplied
a missing cuRAND header to Clang. The predicate uses no random functions.
The fatbinary tool also warned about the deprecated `image` option.
SYCL used the CUDA backend. OpenCL used the NVIDIA driver. Other vendors
and toolchains require separate verification.

The following SHA-256 digests identify the instrumented source files.

```text
10d367fec9c11e9811621642fd2d79662447d3c391df8d399d64a6e677d3f0d1  capture/src/mesh.rs
0b7b580864d05b07ec8fced267c1e9b12ddafa578f6ebc0c742a06ba042a478c  capture/src/predicates.rs
d73332c3e541f2ad9f1ebe4d7bb2084b8599ab5bdd3c3edb3941ab77b39330cc  sites/replay.cpp
```

The JSONL files identify trace, executable and device result digests.
The source CPU validation used a separate target with GPUs hidden,
32 Rust library tests, 140 Python geometry and profile tests and 8
[replay controls](../benchmarks/device/test_replay.py). All passed on
the four-core affinity. The tested native library SHA-256 was
`8c277a6728d82599e1420699892e5ed0cd0fc049d823b0a98b02898c59cbbf14`.
