# T-Ruxy contributor instructions

## Mandatory MolSysSuite instructions

Read and follow `MOLSYSSUITE_GUIDE.md` before working in this repository.

Within their stated scope, its common rules take precedence over this file
and any nested `AGENTS.md`. Local instructions may refine them; deviations
require the documented policy exception process.

The synchronized guide is owned by `uibcdf/molsyssuite`. It includes the
[reusable-tool ownership rules](MOLSYSSUITE_GUIDE.md#modular-reusable-tools)
and [working-instruction rules](MOLSYSSUITE_GUIDE.md#durable-working-instructions).
For work under `devguide/`, also read `devguide/AGENTS.md` and its local
reporting protocol. Keep repository-specific instructions below.

## Local development

Use the [developer guide](devguide/README.md) for the current project name,
Python imports, native build and benchmark protocols. Preserve the public
`truxy` import and the existing `trux._native` extension. TopoMT owns the
ordinary DFND integration. OpenCASTp owns weighted geometry acceptance.

## Coordination

Follow the [MolI Git operations guide](https://git.uibcdf.org/MolI/MolI-git/src/branch/main/MOLI_GIT_GUIDE.md)
for the current tracker and push destination. The [component review](https://git.uibcdf.org/MolI/truxy/issues/17)
tracks adoption of [MolSysSuite guidance](MOLSYSSUITE_GUIDE.md).
Use `python devtools/devguide_index.py --check` to validate report indexes.
