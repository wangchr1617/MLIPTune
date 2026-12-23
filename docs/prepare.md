# Import a periodic project

Use one or more EXTXYZ files for the training pool. Use separate files for development and independent evaluation. The importer never creates a random split of a trajectory. If you only have a training trajectory, the command saves a project scaffold and lists the missing inputs.

```sh
mlip-tune prepare --output silicon-project \
  --trajectory training.extxyz --development development.extxyz \
  --evaluation independent.extxyz --valence Si=4
mlip-tune check --config silicon-project/project.toml
mlip-tune init --config silicon-project/project.toml --run silicon-run
mlip-tune run --run silicon-run --text
```

Without a checkpoint the project uses synthetic replay, which is useful for checking the CLI. For a real MatRIS project, add `--weights starting.pth.tar --cp2k-assets /path/to/cp2k-assets --reference-labels /path/to/accepted-labels`. For [MACE](mace.md), use `--weights starting.model --backend mace` with the same reference options. Supply `--head HEAD` for multihead checkpoints. The asset directory must contain `BASIS_MOLOPT`, `GTH_POTENTIALS`, and `dftd3.dat`. Choose a force gate in eV/Å and an energy-pair gate in eV with `--force-gate` and `--pair-gate`.

- The importer matches accepted MLIPTune JSON labels by geometry and verifies their atom order, units, reference protocol, and asset hashes. Partially labeled training pools reuse existing labels. A fully labeled pool skips reference jobs.
- A real project needs verified MLIPTune JSON records for existing labels. Embedded energy and forces cannot establish the original DFT protocol. Use clean geometries to request new DFT calculations. Synthetic replay can use embedded EXTXYZ data.
- Existing integer `atom_id` values are preserved. If they are absent, the importer assigns IDs by row order. Keep that order fixed across frames. Supply explicit IDs when atom rows can be reordered.
- The project contains single-frame EXTXYZ files, `inventory.json`, `project.toml`, and a source and artifact hash manifest in `import.json`. Independent labels live in `holdout/` and are never copied into frozen training inputs. For a real run, give the evaluator the prepared project directory as `validate --evaluation-root silicon-project`.

For periodic VASP labels, use `--oracle vasp --vasp-potcar /path/to/POTCAR` instead of `--cp2k-assets` and provide `--reference-protocol` with the [VASP settings](reference.md#vasp). The importer records the external potential path and checksum. A project uses a single reference protocol. Prepare separate projects for different protocols.

## Register independent labels outside the project

```sh
mlip-tune prepare --output silicon-project \
  --trajectory training.extxyz --development development.extxyz \
  --evaluation independent.extxyz --valence Si=4 \
  --reference-labels /data/references --sealed-evaluation
```

The importer checks the external independent label records and stores each
relative filename and original SHA-256 in the inventory. The generated project
contains independent geometries and label digests. The independent label files
stay in the reference directory. For a single label JSON input, the evaluation
root is its parent directory. After development acceptance, pass the external
directory to `mlip-tune validate --run silicon-run --evaluation-root /data/references`
and add `--execute` for a real backend. Run `check --config silicon-project/project.toml`
before freezing inputs. It verifies the capture of independent geometries and
metadata while leaving the external labels unread.

If the independent labels have already been validated and sealed, pass
`--sealed-evaluation --evaluation-manifest seal.json`. The manifest is a JSON
list with `geometry_id`, `label` and `label_sha256` in each entry. The label path
is relative to the evaluation root. Only the manifest and geometries are read
during this import. The evaluator checks the label digest and contents when
scoring. Supply open references for the training and development sets
separately through `--reference-labels`. For service-side sealed evaluation supply the manifest. See the [single-fit and iterative examples](run-handoffs.md).

In Python, `prepare_project()` accepts the same inputs using keyword
arguments, including `sealed_evaluation=True` and `evaluation_manifest`.
See the [public Python API](python-api.md).
