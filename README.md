# T-Ruxy

[![MolSysSuite: Support Library](https://img.shields.io/badge/MolSysSuite-support%20library-2563eb?labelColor=24292f)](https://github.com/uibcdf/molsyssuite/blob/main/devguide/repository_badges.md#support-library)

<img src="devguide/trusty.png" width="200" alt="Trusty, the T-Ruxy mascot">

T-Ruxy builds ordinary and weighted 3D Delaunay meshes for scientific
computing. Request just the tetrahedra, the connectivity for a graph,
a full face and edge inventory or a reusable point locator. The Rust
library and NumPy interface operate on prepared Cartesian coordinates in
consistent units, with squared length units for power weights.

The private development build targets `0.1.0`. The installed package
runs on CPU. GPU and CPU+GPU construction are [research prototypes](devguide/hybrid_results.md).
See the [roadmap](devguide/plan.md#scientific-computing-beyond-the-first-consumers)
for planned capabilities and validation.

## Benchmarks

**[Compare T-Ruxy with CGAL, Geogram and SciPy/Qhull](benchmarks/README.md)**
or [run a comparison on your machine](benchmarks/REPRODUCE.md).
The results cover ordinary and weighted meshes, the cost of indexed
topology, memory use and experimental CPU+GPU throughput. The synthetic
comparisons run without any molecular software.

## Project name

The Python distribution is `truxy`. Use `import truxy as trx`.
Existing consumers can continue using `import trux as trx`. Both names
use the same functions, types and native extension. In Rust, use
`t_rux` with the Cargo package `t-rux`. The
[migration notes](devguide/README.md#project-name) cover the earlier
TetraRex and T-Rux names and their recorded results.

## Local development

Use a development environment with Rust 1.88 or newer, Python, NumPy,
setuptools, setuptools-rust and the test dependencies in
[pyproject.toml](pyproject.toml). From the repository root, use a separate
build directory for each checkout.

```bash
export CARGO_TARGET_DIR="$(mktemp -d)"
cargo test --locked --lib
python -m pip install --no-build-isolation --no-deps .
python -m pytest --receptor=llm tests/test_geometry.py tests/test_profiles.py
```

## Choose just the outputs you need

`triangulate(points)` accepts an aligned, C-contiguous native float64
array of shape `(n, 3)`. Only weighted geometry needs a second array.
Power weights have shape `(n,)` and use the square of the coordinate
scale. Pass prepared numeric arrays without unit wrappers. Keep them
stable during the call.

| Profile | Returned data |
| --- | --- |
| `minimal` | Oriented tetrahedra in `simplices` |
| `connectivity` | Minimal plus neighbors and reciprocal face slots |
| `topology` | Connectivity plus unique faces and edges with their IDs |
| `regular` | Canonical tetrahedra in `simplices` and hidden sites. Requires weights |
| `interpolation` | Reusable 3D locator with barycentric weights on demand |
| `custom` | Only the requested outputs, including the option of boundary faces alone |

```python
import numpy as np
import truxy as trx

points = np.random.default_rng(42).normal(size=(200, 3))
cells = trx.triangulate(points).simplices
hull = trx.triangulate(points, outputs=["boundary_faces"]).boundary_faces
network = trx.triangulate(points, profile="topology")
power_mesh = trx.triangulate(points, weights=np.ones(200))
locator = trx.triangulate(points, profile="interpolation")
indices, weights = locator.locate(points[:10])
assert (indices >= 0).all()
incident = locator.locate_incident(points[:10])
assert len(incident.offsets) == 11
```

For ordinary inputs the default is `minimal`. With weights the default
is `regular`. Explicit ordinary layouts also work with weights and keep
the cells oriented. The fast path borrows input buffers synchronously
and transfers native output vectors to NumPy. It rejects invalid memory
layouts instead of silently copying. The locator owns the geometry it
retains. Exterior interpolation queries receive four -1 indices and four zero
weights. The [closed-cell locator](devguide/incident_location.md) returns
all incident cells and exact-zero face masks for binary64 queries.

Use `execution="cpu"` and `threads=1` by default. More threads can assist
partitioning, output preparation and batches of queries. To overlap
insertion with orientation checks on one mesh, request
`trx.triangulate(points, execution="cpu_dual", threads=2)`. The experimental
route trades extra CPU work for potential latency savings. All orientations
must pass before return. See the [two-CPU measurements](devguide/pair_results.md)
before choosing a thread budget. GPU and hybrid requests fail explicitly.

For one large mesh, `trx.triangulate(points, weights=w, execution="cpu_spatial",
threads=4)` can insert independent cavities concurrently. Omit `weights`
for ordinary geometry. This experimental schedule supports two or four
workers. It uses more scratch memory and can change oriented cell order,
local face and edge IDs, and decisions on ambiguous inputs. The canonical
regular profile still returns sorted cells and hidden indices. See the
[spatial comparison](devguide/spatial_results.md), [region measurements](devguide/region_results.md)
and [current CPU results](devguide/predicate_results.md) before selecting it.

## Two independent meshes

With two available CPUs, use `trx.triangulate_pair` to build two frames
or systems concurrently. Similar sizes give the best utilization. Each
mesh keeps its own input indices. Both use the same profile or explicit
output selection. The call returns in input order.

```python
import numpy as np
import truxy as trx

rng = np.random.default_rng(70)
first = rng.normal(size=(200, 3))
second = rng.normal(size=(200, 3))
weights = np.ones(200)
a, b = trx.triangulate_pair(first, second, weights=weights)
assert a.simplices.shape[1] == b.simplices.shape[1] == 4
```

Use one shared weight array for aligned inputs or pass
`weights=(weights_a, weights_b)` for separate vectors. Omit weights
for ordinary geometry. The two arrays can have different site counts.
Keep all inputs stable until both results return. The call uses one
temporary worker plus the calling thread. An error rejects the pair.
See [time and memory per pair](devguide/pair_results.md).

## Fixed-unit wrappers

```python
import numpy as np
import truxy as trx

centers_nm = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.6, 0.0, 0.0],
        [0.0, 0.6, 0.0],
        [0.0, 0.0, 0.6],
        [0.1, 0.1, 0.1],
    ]
)
mesh = trx.delaunay_nm(centers_nm, faces=True, edges=True)
assert mesh.oriented_simplices.shape == (4, 4)
assert len(mesh.faces.vertices) == 10
assert len(mesh.edges.vertices) == 10

# A separate regular triangulation. Power weights are already squared.
weights_A2 = np.array([100.0, 100.0, 100.0, 100.0, 0.0])
regular = trx.regular_angstrom(centers_nm * 10, weights_A2)
assert regular.hidden.tolist() == [4]
```

Pass prepared C-contiguous float64 arrays. Coordinates have shape
`(n, 3)` and weights have shape `(n,)`. Consumers own unit conversion,
selection, radii and mapping to molecular atom IDs. Face columns belong
to **oriented** cells. The boundary neighbor and reciprocal slot are both
`-1`. The optional tables use one-based IDs. See the
[array contract and limits](devguide/design.md) before using the output.

## Exact ties and provenance

A tested tie in strict ordinary Delaunay raises `trx.GeometryError` with
`code == "exact_power_tie"`, four `generating_sites` and one `tested_site`.
These are zero-based input indices. Weighted construction can continue
past a provisional power tie. It checks the original final lower supports
before returning a mesh and gives the same typed error for a final tie.
For ordinary Delaunay an explicit option allows symbolic subdivisions.

```python
from itertools import product

import numpy as np
import truxy as trx

cube = np.array(list(product((-1.0, 1.0), repeat=3)))
assert trx.supports_site_count(len(cube))
mesh, report = trx.triangulate_with_report(
    cube, profile="topology", tie_policy="symbolic"
)
assert len(mesh.simplices) == 6 and report.events.shape[1] == 6
```

Read [tie handling and diagnostics](devguide/ties.md) before choosing a
policy. A valid subdivision can change downstream atom supports. The
implementation is experimental. Consumer adoption remains open. There is
no automatic fallback, public release or GPU backend.

[Developer guide](devguide/README.md) ·
[Implementation plan](devguide/plan.md) ·
[Validation and benchmarks](devguide/evaluation.md) ·
[Constructor benchmarks](devguide/constructor_results.md) ·
[Output benchmarks](devguide/output_results.md) ·
[First measurements](devguide/results.md)
