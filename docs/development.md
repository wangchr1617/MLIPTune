# Release notes

## 0.9.0

Use [SevenNet](sevennet.md), export native ASE models and verify runtime sources. Run `python tools/source_manifest.py > SHA256SUMS` and verify with `sha256sum -c SHA256SUMS` at the destination. Obtain the manifest digest separately.

## 0.8.0

MLIPTune 0.8.0 adds source-group splitting, portable run archives, MACE stress fitting, verified LAMMPS export, and offline migration for hardlinked 0.7 checkpoints.

On CPU-only hosts, loading a GPU-saved MACE checkpoint now remaps embedded `e3nn` TorchScript modules to CPU automatically. Explicit GPU loading and checkpoint verification behave as before. See the [upgrade guide](python-api.md#upgrading-from-07) for compatibility details and scientific checks.

## Prepare a Run for transfer

Keep related trajectories in the same split using the [source grouping example](source_split.md). MLIPTune provides `grouped_split` for assignment, plus `archive_run` and `restore_run` for moving runs between machines. Review the source IDs, label budget, and plan before fitting, keep evaluation labels outside the training worker, and verify the manifest digest separately on the receiving host.

For MACE stress fitting, supply consistent stress labels on three-dimensional periodic cells and set a positive stress weight. Verify the tensile-positive ASE convention in eV/Å³ and the `xx yy zz yz xz xy` component order against your [reference calculation](reference.md). Freshly exported LAMMPS potentials always start with both MD and irradiation validation flags set to `false`: re-check energies, forces, and stresses in the target runtime and evaluate short-range repulsion separately.

## Preserve old checkpoints

Some 0.7 runs hardlink the published candidate file to the selected epoch checkpoint. Keep the stopped original directory intact, inspect it offline with `inspect_legacy_run`, confirm the inventory against your research records, and pass the reviewed digest to `migrate_legacy_run` with a new destination outside the source. Migration keeps completed evaluations closed.

On macOS, resolve the destination parent with `Path(tmp).resolve()` before appending the target directory name. Mixing `/var` and `/private/var` can trigger `Unregistered or missing Run files` during archive checks. Confirm paths and files before retrying rather than disabling integrity checks.
