# MACE backend

MLIPTune fine-tunes native MACE `.model` checkpoints and exports converted files for LAMMPS simulations. Keep the native checkpoint, its source, license, SHA-256 digest, and target head name together with your training records so every run stays reproducible.

## Install and select a head

Install MLIPTune with the `mace` extra and confirm that the backend is visible:

```sh
python -m pip install 'mlip-tune[mace]'
mlip-tune backends
```

This extra requires `mace-torch>=0.3.16,<0.4`. Make sure your installed PyTorch build matches the CPU or CUDA device you plan to use. When a checkpoint has only one head with metadata, MLIPTune detects it automatically. For multihead models, set `model.head` explicitly using exact case-sensitive spelling. For instance, the [periodic template](https://github.com/wangchr1617/MLIPTune/blob/main/examples/periodic/project.toml) selects `omat_pbe` from MACE-MH-1, and a checkpoint whose head is named `default` must use lowercase. See [legacy single-output models](python-api.md#upgrading-from-07) if you are loading an older pre-head checkpoint.

Starting with `device = "cpu"` is usually simplest for quick checks. Even if a checkpoint was saved on CUDA, CPU loading remaps embedded `e3nn` TorchScript modules automatically. When you move to an allocated GPU, set `cuda` or a specific device such as `cuda:0` before initializing the run, and confirm GPU usage on the compute node.

!!! warning "Loading native checkpoints"
    PyTorch native `.model` files can execute arbitrary Python code when loaded. Only use checkpoints whose origin and SHA-256 digest you have independently checked.

## Prepare a periodic silicon fit

Before preparing a project, split your training, development, and independent evaluation structures by [source group](source_split.md). The example below uses CP2K assets, accepted training and development labels in `open-labels/`, and a [sealed external manifest](prepare.md#register-independent-labels-outside-the-project) for the held-out geometries. Set `MODEL` to your native checkpoint path and `HEAD` to its target head:

```sh
mlip-tune prepare --output si --trajectory train.extxyz \
  --development dev.extxyz --evaluation test.extxyz \
  --sealed-evaluation --evaluation-manifest seal.json \
  --reference-labels open-labels --cp2k-assets assets --valence Si=4 \
  --backend mace --weights "$MODEL" --head "$HEAD" --device cpu \
  --profiles readout --epochs 1 --batch-size 2
mlip-tune check --config si/project.toml
mlip-tune doctor --config si/project.toml
```

Fix any missing inputs reported by `check` before initializing a run. To use VASP instead of CP2K, replace the CP2K asset options with the [VASP protocol and POTCAR settings](reference.md#vasp). Keep the electronic energy definition, atom ordering, and element list consistent across every structure in the project.

An `ef` model fits energies and forces. To fit stress as well, supply matching stress labels on three-dimensional periodic cells, set a positive `--stress-weight`, and specify a development threshold with `--stress-gate`. Confirm that `task = "efs"` appears in the generated model settings. MLIPTune follows the ASE convention of tensile-positive stress in eV/Å³ ordered as `xx yy zz yz xz xy` (see [loss scaling](training-engine.md#matris-stress-loss)).

## Choose trainable layers

!!! note "Default fine-tuning profile differs by backend"
    **MACE defaults to `full`, while MatRIS defaults to `last_block`.** Set `training.profiles` explicitly before freezing inputs so you do not accidentally fine-tune every parameter on a small dataset.

When you list multiple profiles, each run starts from the same starting checkpoint for a fair comparison:

| MACE profile | Trainable parameters | Typical use case |
| --- | --- | --- |
| `readout` | Readout layers plus trainable scale/shift parameters, if present | Small datasets where keeping the pretrained representation fixed helps prevent overfitting |
| `last_block` | Readouts plus the final interaction and product blocks | Persistent local force errors after a readout-only fit |
| `last_two_blocks` | Readouts plus the last two interaction and product blocks | Larger datasets on models with at least two blocks |
| `full` | All model parameters | Broad configuration coverage, with sufficient memory and regression checks |

If your checkpoint has two compatible heads, [multihead replay](strategies.md) lets you retain examples from a second task while adapting to the new data. Set a distinct `replay_head`, a positive `replay_weight`, and a profile that updates shared blocks. Compare errors on both heads separately to watch for forgetting, and keep energy pairs within a single head.

## Review, fit and evaluate

Once preflight passes, initialize the run with `mlip-tune init --config si/project.toml --run si-run`. When compute resources are ready, start the workflow with `mlip-tune run --run si-run --execute` and follow the [review steps](workflow-guide.md#real-runs). In active learning loops, inspect the selected structures and gather any missing [reference labels](reference.md) before training; `mlip-tune training-plan --run si-run` previews the exact update count without loading the model.

In `train/report.json`, inspect both the development errors and the worst individual frames before unlocking more trainable layers. Only a candidate that passes development admission proceeds to independent scoring under separate authorization, and you should not tune hyperparameters against that final score. To run predictions in ASE, attach `atoms.calc = run.calculator(device="cpu")` to a supported geometry as shown in the [Python API guide](python-api.md).

## Export and check compatibility

Model export runs on CPU. Configure the trusted source settings described in [Run handoffs](run-handoffs.md), and pick a fresh output directory for each target interface. To export your admitted model, point `MODEL` at `run.checkpoint_path()` and update the trusted SHA-256 to match that candidate checkpoint:

```sh
mlip-tune export-lammps --model "$MODEL" --head "$HEAD" --output libtorch-si \
  --interface libtorch --accelerator cpu --dtype float64
mlip-tune export-lammps --model "$MODEL" --head "$HEAD" --output mliap-si \
  --interface mliap --accelerator kokkos --dtype float64
```

The `libtorch` interface requires a LAMMPS build with `pair_style mace`. The `mliap` interface requires `cuEquivariance` during conversion and Kokkos for ghost-atom exchange at runtime; leave `MACE_FORCE_CPU` and `MACE_ALLOW_CPU` unset. Keep `export_manifest.json` next to the exported file and verify the artifact digest separately before running MD.

| Recorded combination | Scope of evidence |
| --- | --- |
| Python 3.12, PyTorch 2.10.0, MACE 0.3.17, e3nn 0.4.4 | CPU loading and export regression on a small test model. `cuEquivariance` 0.10.0 passed in this setup; 0.14.1 failed the export check. |
| MACE-MPA-0 medium derivative, `default`, float64, ML-IAP/Kokkos, one GPU | Native vs. LAMMPS single points on two Si64 structures and a 1 eV interface trajectory. See [results and limits](joint.md). |
| MACE-MH-1 template, LibTorch targets, other model/runtime combinations | Configuration or conversion support alone does not confirm runtime parity. Re-check on your target host. |

Whenever you change environments, compare energy per atom, maximum force-vector difference, and stress components between native MACE and LAMMPS. Screen short-range repulsion separately before attempting high-energy collision simulations.
