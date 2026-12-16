# Output profile measurements

15 December 2026 · Linux x86-64 · Ixtlilton · Intel Xeon E5-2630 v4

These measurements predate the [edge and canonical output changes](output_results.md).
See the [latest single-core comparison](constructor_results.md) for all six profiles.

**Use the smallest layout that the next operation can consume.** On
8GLV chain QN, requesting only tetrahedra took 37.0% less time than
also producing the complete connectivity, face and edge tables. Output
payload fell by 85.3%. Both routes built the same 245,351 ordinary
tetrahedra. They deliver different amounts of additional data.
A caller that needs those tables should also time any reconstruction
it would have to do after a smaller request.

## Single-core costs

Medians in milliseconds of six calls after one warm-up per request.
The last column gives the QN logical numeric payload in bytes. It
excludes allocator capacity, temporary memory and Python object headers.
For interpolation preparation it counts the retained locator data.

| Request | 5CNA, 7,232 sites | QN, 36,193 sites | QN bytes |
| --- | ---: | ---: | ---: |
| Minimal | 55.51 | 280.53 | 3,925,616 |
| Connectivity | 58.22 | 300.25 | 8,832,636 |
| Connectivity via snapshot wrapper | 57.15 | 303.04 | 8,832,636 |
| Topology | 81.82 | 445.49 | 26,789,904 |
| Only boundary faces | 56.95 | 291.73 | 2,952 |
| Cells, neighbors and boundary faces | 54.70 | 285.81 | 7,854,184 |
| Weighted minimal | 55.37 | 288.78 | 3,857,248 |
| Regular with canonical order and hidden sites | 63.58 | 323.35 | 3,857,248 |
| Prepare locator | 56.32 | 290.78 | 8,719,864 |
| Locate 3,000 interior points on the prepared mesh | 18.41 | 48.68 | 144,000 |

The borrowed path avoids an input snapshot of 868,632 bytes on QN
ordinary geometry. The two connectivity times are similar. The timing
data alone do not establish a speedup from borrowing. The larger savings
come from avoiding unneeded tables or sorting. Returning only the hull
still requires the underlying mesh. Neither weighted fixture had hidden
sites, so an empty hidden array contributes zero payload bytes.

## General CPU workers

QN medians in milliseconds. One worker used logical CPU 18. The two
and four worker experiments used CPUs 16–17 and 16–19, respectively,
with four measured calls per request. These are separate short runs on
a shared system. The locator keeps its thread pool across queries.

| Operation | 1 worker | 2 workers | 4 workers |
| --- | ---: | ---: | ---: |
| Minimal | 280.53 | 308.90 | 321.93 |
| Topology | 445.49 | 448.17 | 390.36 |
| Regular | 323.35 | 321.69 | 357.57 |
| Prepare locator | 290.78 | 311.24 | 259.25 |
| Locate 3,000 points | 48.68 | 33.37 | 16.58 |

The query batch reached 2.94× the one-worker rate with four workers.
Construction showed mixed results. Keep the one-worker default. Only
parts of the work run concurrently, and thread-pool creation counts
toward construction. Dedicated two-thread scheduling, parallel insertion,
GPU and hybrid execution remain unmeasured.

## Evidence and limits

The [driver](../benchmarks/profiles.py) rotates and reverses the method
order. Timers start with prepared contiguous arrays and stop at the
Python return. File loading, unit conversion, reference checks, output
destruction and consumer work are outside the clocks. Each query batch
contains 3,000 sampled tetrahedron centroids, with seed 219. Results
reconstruct those queries within the checked tolerances. These timings
do not cover general exterior interpolation, DFND or OpenCASTp analyses.

The [raw timings and input digests](evidence/profiles.jsonl) and
[source checksums](evidence/profiles.sha256) identify the measured builds.
Ordinary and weighted canonical digests agree with the independent
[earlier controls](evidence/controls.jsonl). The eight reference cases
and 720 generated triangulations were replayed. The [profile tests](../tests/test_profiles.py)
also exercised all 255 nonempty output selections with and without
weights, input rejection, snapshot independence, near-flat queries,
boundary and exterior handling and multiworker agreement.

The source run used Rust 1.100.0, Python 3.14.10, NumPy 2.5.5 and SciPy
1.18.1 in `MolI_dev@3.14`. Eight Rust tests and 53 Python tests passed.
The source extension SHA-256 was
`73ce5405cc00d5bea3c5576d134b06222399bd9707fde125d1a550bad5e27223`.
The same Python tests passed in an isolated local wheel receiver with
extension SHA-256
`58de07182e75aac661071142096ba644427d11d612d4396f9588bbb28ee3e623`.
See [reproduction](evaluation.md#profile-comparisons) for the commands.
