# Import a periodic project

Supply one or more EXTXYZ files for your training pool, and keep separate files for development and independent evaluation. The importer never splits a single trajectory at random. If you pass only training trajectories, it saves a project scaffold and lists the missing inputs you still need to provide.

```sh
mlip-tune prepare --output silicon-project \
  --trajectory training.extxyz --development development.extxyz \
  --evaluation independent.extxyz --valence Si=4
mlip-tune check --config silicon-project/project.toml
mlip-tune init --config silicon-project/project.toml --run silicon-run
mlip-tune run --run silicon-run --text
```

Without a checkpoint, the generated project uses synthetic replay so you can exercise the CLI immediately. For a real MatRIS run, add `--weights starting.pth.tar --cp2k-assets /path/to/cp2k-assets --reference-labels /path/to/accepted-labels`. For [MACE](mace.md), pass `--weights starting.model --backend mace` with the same reference flags, plus `--head HEAD` if the checkpoint has multiple heads. The CP2K asset directory must contain `BASIS_MOLOPT`, `GTH_POTENTIALS`, and `dftd3.dat`. Set development thresholds with `--force-gate` (eV/Å) and `--pair-gate` (eV).

Keep these rules in mind when preparing files:

- **Reuse verified labels:** The importer matches accepted MLIPTune JSON labels by geometry, checking atom order, units, reference protocol, and asset hashes. Partially labeled pools reuse what matches, and fully labeled pools skip DFT jobs altogether.
- **Keep protocols traceable:** Real projects require accepted MLIPTune JSON records for reused labels, because bare energy and force values embedded in an EXTXYZ file cannot prove the original DFT protocol. Supply clean geometries to request new DFT labels; only synthetic replay reads embedded EXTXYZ labels.
- **Preserve atom IDs:** Existing integer `atom_id` values are kept as is. When they are missing, the importer assigns IDs by row order, so keep atom ordering fixed across frames or add explicit IDs if rows can move.
- **Output layout:** The generated directory holds single-frame EXTXYZ files, `inventory.json`, `project.toml`, and `import.json` (recording source and output hashes). Independent labels live in `holdout/` and are never copied into frozen training inputs; for real evaluation, point `validate --evaluation-root` at the prepared project directory.

To label with VASP instead of CP2K, replace `--cp2k-assets` with `--oracle vasp --vasp-potcar /path/to/POTCAR` and pass your [VASP settings](reference.md#vasp) through `--reference-protocol`. Each project uses a single reference protocol, so prepare separate projects if you mix DFT setups.

## Register independent labels outside the project

To keep held-out reference files strictly outside the project directory, pass `--sealed-evaluation`:

```sh
mlip-tune prepare --output silicon-project \
  --trajectory training.extxyz --development development.extxyz \
  --evaluation independent.extxyz --valence Si=4 \
  --reference-labels /data/references --sealed-evaluation
```

Here the importer checks the external independent label files and writes only their relative filenames and SHA-256 digests into the inventory. The label files stay in `/data/references`, while the generated project holds only the geometries and digests. (For a single JSON label file, its parent directory serves as the evaluation root.) After a candidate passes development checks, score it with `mlip-tune validate --run silicon-run --evaluation-root /data/references`, adding `--execute` for a real backend. Running `check --config silicon-project/project.toml` beforehand confirms the metadata is complete without reading the external labels.

When independent labels are already validated and sealed beforehand, add `--sealed-evaluation --evaluation-manifest seal.json`. The manifest is a JSON list whose entries contain `geometry_id`, `label` (path relative to the evaluation root), and `label_sha256`. During import only the geometries and manifest are read; the evaluator checks the label contents and digests at scoring time. Supply training and development labels separately via `--reference-labels`. Service-side sealed evaluation requires a manifest; see the [single-fit and iterative examples](run-handoffs.md).

In Python, `prepare_project()` takes the same options as keyword arguments, including `sealed_evaluation=True` and `evaluation_manifest`. See the [Python API guide](python-api.md) for details.
