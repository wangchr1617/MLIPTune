# Changes in 0.8.0

MLIPTune 0.8.0 adds source grouping, portable Run archives and MACE stress fitting. It also supports exporting a verified checkpoint for LAMMPS and migrating legacy hardlinked checkpoints offline.

On CPU-only hosts, MLIPTune maps the embedded e3nn TorchScript modules in GPU-saved MACE checkpoints to the CPU during loading. Explicit GPU loading and checkpoint verification are unchanged. See the [upgrade guide](python-api.md#upgrading-from-07) for compatibility and scientific checks.

## Prepare a Run for transfer

Keep related trajectories together using the [source grouping example](source_split.md). MLIPTune uses `grouped_split` for assignment and `archive_run` and `restore_run` for handoffs. Review the source IDs, label budget and plan before fitting. Keep evaluation labels outside the training worker. Record the manifest digest separately and verify it on the receiving worker.

MACE stress fitting requires consistent labels, a three-dimensional periodic cell and positive stress weight. Check the tensile-positive ASE convention in eV/Å³ and the component order `xx yy zz yz xz xy` against the [reference calculation](reference.md). After LAMMPS export, both MD and irradiation validation flags start false. Compare energies, forces and stresses in the target runtime and verify short-range behavior separately.

## Preserve old checkpoints

Some 0.7 Runs have a hard link from the selected epoch to the candidate. Keep the stopped original intact. Inspect the offline inventory with `inspect_legacy_run`, verify it against independent records and supply the reviewed digest to `migrate_legacy_run` with a new destination outside the source. Migration keeps completed evaluations closed.

On macOS, resolve the destination parent with `Path(tmp).resolve()` before appending the new directory name. If paths mix `/var` and `/private/var`, the archive check may report `Unregistered or missing Run files`. Check paths and files before retrying. Keep integrity checks enabled.
