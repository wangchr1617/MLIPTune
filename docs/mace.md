# MACE backend

Use a trusted native `.model` checkpoint for fitting. A converted LAMMPS file is a simulation artifact. Keep the native model, its source, license, digest and head name with the training records.

## Install and select a head

```sh
python -m pip install 'mlip-tune[mace]==0.8.0'
mlip-tune backends
```

The extra requests `mace-torch>=0.3.16,<0.4`. Check the installed PyTorch build against the intended device. A single head with metadata is inferred. For multiple heads, set the exact, case-sensitive `model.head` for the reference method. The [periodic template](https://github.com/wangchr1617/MLIPTune/blob/main/examples/periodic/project.toml) uses `omat_pbe` for MACE-MH-1. A checkpoint with `default` requires that spelling. See [legacy single-output models](python-api.md#upgrading-from-07) before loading an older checkpoint.

Start with `device = "cpu"`. CPU loading remaps embedded e3nn TorchScript modules even when weights were saved on CUDA. To fit on an assigned GPU, choose `cuda` or a visible device such as `cuda:0` before initialization. Check actual device use on the target host. Loading a native checkpoint can execute code. Only use a model whose origin and digest you have independently verified.

## Prepare a periodic silicon fit

Supply separate [source groups](source_split.md) for training, development and independent evaluation. This example assumes CP2K assets, accepted training and development labels under `open-labels/`, and a [prevalidated external manifest](prepare.md#register-independent-labels-outside-the-project) for the independent geometries. Set `MODEL` to the native file and `HEAD` to its target head.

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

Resolve missing inputs before initialization. For VASP, use the [VASP protocol and POTCAR settings](reference.md#vasp) in place of CP2K assets. Keep the electronic energy definition, structure identity and element order consistent within a project.

The `ef` task uses energy and forces. To include stress, supply matching stress labels on three-dimensional periodic cells, set positive `--stress-weight` and specify a development limit with `--stress-gate`. Check for `task = "efs"` in the model settings. Stress uses tensile-positive eV/Å³ in ASE order `xx yy zz yz xz xy`. See [loss scaling](training-engine.md#matris-stress-loss).

## Choose trainable layers

**MACE defaults to `full`. MatRIS defaults to `last_block`.** Set `training.profiles` explicitly before freezing inputs. Each profile starts from the same checkpoint.

| MACE profile | Parameters opened for fitting | When to compare |
| --- | --- | --- |
| `readout` | Readouts and trainable scale/shift parameters, if present | Small reference set, fixed representation |
| `last_block` | Also the final interaction and product blocks | Persistent local force errors |
| `last_two_blocks` | Also the preceding interaction and product blocks | Models with at least two blocks |
| `full` | All model parameters | Broader coverage with memory and regression checks |

With two compatible heads, [multihead replay](strategies.md) retains examples from a second task. Set a distinct `replay_head`, a positive `replay_weight` and a profile that updates shared blocks. Compare per-head errors to detect forgetting. Keep energy pairs within one head.

## Review, fit and evaluate

After preflight, initialize with `mlip-tune init --config si/project.toml --run si-run`. With a compute budget, start `mlip-tune run --run si-run --execute`. Follow the [review steps](workflow-guide.md#real-runs). For active learning, check the selected structures and collect missing [reference labels](reference.md) before training. Use `mlip-tune training-plan --run si-run` to inspect update counts at that stage.

Compare development errors and regression limits in `train/report.json`. Inspect the worst frames before increasing model flexibility. Only an admitted candidate proceeds to independent scoring under separate authorization. Do not tune against that score. For ASE, attach `atoms.calc = run.calculator(device="cpu")` to a supported geometry as in the [Python example](python-api.md).

## Export and check compatibility

Conversion runs on CPU. Supply the trusted source settings described in [Run handoffs](run-handoffs.md), then choose a new output directory for each interface. To export the admitted model, set `MODEL` to the verified path from `run.checkpoint_path()` and pin its digest in place of the starting checkpoint digest.

```sh
mlip-tune export-lammps --model "$MODEL" --head "$HEAD" --output libtorch-si \
  --interface libtorch --accelerator cpu --dtype float64
mlip-tune export-lammps --model "$MODEL" --head "$HEAD" --output mliap-si \
  --interface mliap --accelerator kokkos --dtype float64
```

LibTorch needs a LAMMPS build with `pair_style mace`. ML-IAP requires cuEquivariance for conversion and Kokkos for ghost exchange. Leave `MACE_FORCE_CPU` and `MACE_ALLOW_CPU` unset. Keep `export_manifest.json` beside the artifact and verify the artifact digest separately.

| Recorded combination | Scope of evidence |
| --- | --- |
| Python 3.12, PyTorch 2.10.0, MACE 0.3.17, e3nn 0.4.4 | CPU loading and export regression with a small test model. cuEquivariance 0.10.0 passed in this setup. 0.14.1 failed the export check. |
| MACE-MPA-0 medium derivative, `default`, float64, ML-IAP/Kokkos, one GPU | Native and LAMMPS single points on two Si64 structures and a 1 eV interface trajectory. [Results and limits](joint.md). |
| MACE-MH-1 template, LibTorch targets, other model and runtime combinations | Configuration or conversion support alone gives no evidence for a specific engine run. Recheck locally. |

Repeat comparisons of energy per atom, maximum force-vector difference and stress components on the target runtime. Verify short-range repulsion separately before considering collision simulations.
