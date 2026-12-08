# MLIPTune

MLIPTune is a workflow for adapting pretrained machine-learning interatomic potentials. It prepares candidate structures, manages CP2K or VASP reference labels, fine-tunes MatRIS or MACE, and scores the result on independent data. The bundled W12 recipe defines the reaction windows and scientific checks for a chloride solid electrolyte.

## Guides

- [Install the MatRIS backend](docs/matris.md) or follow the offline quickstart below.
- [Prepare and import data](docs/prepare.md).
- [Sample and select frames](docs/sampling.md) and choose a [fine-tuning strategy](docs/strategies.md).
- [Configure training, losses and CUDA memory](docs/training-engine.md).
- [Set up CP2K or VASP references](docs/reference.md) and [run cluster jobs](docs/cluster.md).
- [Look up project TOML options](docs/project-config.md).
- [Use the Python API and ASE calculators](docs/python-api.md).

## Offline quickstart

Use a POSIX environment with Python 3.11 or later. Install from the repository root with `python -m pip install .`, or install the supplied wheel. For an offline install, bring the package and its dependency wheels. The tested Python 3.12 versions are listed in [requirements-replay.txt](requirements-replay.txt).

Run these commands in a fresh directory. The demo uses synthetic structures and labels, so it runs without a GPU, model weights, PLUMED, or CP2K.

```sh
mlip-tune --version
mlip-tune example demo
mlip-tune check --config demo/project.toml
mlip-tune init --config demo/project.toml --run run
mlip-tune run --run run --text
mlip-tune run --run run --reviewed-plan run/propose/report.json
mlip-tune validate --run run
mlip-tune summary --run run --text
```

Expect 3 selected frames from 4 windows and 2 energy differences along the path. The training report should show `admitted: true`. The validation report should show `passed: true` and `evaluation_kind: "synthetic_replay"`. These results verify that the software stages connect end to end.

To exercise the periodic recipe, start the same sequence with `mlip-tune example demo --recipe periodic`. Both examples use separate training, development, and evaluation geometries.

## Terminal and script output

The CLI defaults to readable summaries on a terminal and canonical JSON when
the output is piped or redirected. Use `--text` or `--json` to override
the default, or select `--format auto|text|json`. These options work before
or after the command, including nested commands.

```sh
mlip-tune --json status --run run
mlip-tune summary --run run --json
mlip-tune --text run --run run
```

`status` retains the stage and label fields used by existing scripts.
`summary` includes the active round, development and independent metrics,
and warnings. In terminal output, follow the command under **Next step**
when the workflow reaches a handoff. **Next step** can prompt for a path
when the workflow does not have it, such as the external reference directory.

## Task numbers

Existing scripts can also use the `matris-workflow` command. List supported backend adapters with `mlip-tune backends`.

Run `mlip-tune` in a terminal to open the menu. Choose a group to see its tasks, or enter a task and its arguments directly. Enter `?` for the full menu and `0` to exit. Run `mlip-tune tasks` for the same catalog. In scripts, use `-task` or `--task`, for example `mlip-tune -task 501 --help`. Numbered and named commands take the same options and use the same output formats.

| Number | Named command |
| --- | --- |
| 101 / 102 / 103 / 104 | `doctor` / `init` / `status` / `example` |
| 105 / 106 / 107 / 108 / 109 | `prepare` / `check` / `summary` / `backends` / `run` |
| 201 / 202 / 203 | `diagnose` / `plan propose` / `plan freeze` |
| 301 / 302 | `sample` / `select` |
| 401 / 402 / 403 / 404 | `label prepare` / `label collect` / `label replay` / `label script` |
| 501 / 502 | `training-plan` / `train` |
| 601 | `validate` |
| 701 / 702 / 703 | `plot forces` / `plot pca` / `plot diagnostics` |

Some tasks take a subtask number followed by a value. Add `--help` after the subtask number to see its options.

```sh
mlip-tune -task 202 2 3 --run run --output reviewed-plan.json
mlip-tune -task 501 2 2 --profiles readout last_block --run run
```

The first command writes a draft with a three-label budget after task 202 has made a proposal. It checks the recipe minimum and the project's budget limit. Use task 203 with `--file reviewed-plan.json` to freeze it. The second command estimates two epochs of work per profile after task 401. Use the estimate to set `[training]` in the project file for a new run. The estimate leaves the current run and its settings intact.

## Python API

Run this replay in a separate fresh directory. The calculator returned by
`run.calculator()` can be attached to an ASE structure.

```python
from mlip_tune import Run, make_example

run = Run.initialize(make_example("demo"), "run")
run.diagnose()
run.propose()
run.freeze(run.root / "propose" / "report.json")
run.sample()
run.select()
run.prepare_labels()
results = Run.replay_labels(run.root / "label-pack", "simulated-cp2k")
run.collect(results)
assert run.training_plan()["ready"]
run.train()
calculator = run.calculator()
assert run.validate()["passed"]
```

See the [Python API guide](docs/python-api.md) for import, ASE consumption, and errors.

## Real runs

Start with the W12 [MatRIS template](examples/w12/project.toml) or [MACE template](examples/w12/mace.toml) and the [data inventory](examples/w12/inventory.json). Use paths relative to the project file and supply local model checkpoints, CP2K assets, and reference data. For other systems, see [Scientific recipes](docs/recipes.md). Run `mlip-tune check --config project.toml` to verify input files and configuration, and `mlip-tune doctor --config project.toml` to inspect the runtime. Use the [tested MatRIS installation](docs/matris.md), or install MACE dependencies with `python -m pip install '.[mace]'`. For MACE, set the checkpoint head explicitly. The MACE-MH-1 template uses `omat_pbe` as a starting head. Validate the target configuration on your site before production use.

- **Environment.** If the host needs shell settings, copy [`.env.example`](.env.example) to `.env`, edit it, and load it with `. ./.env`. The CLI reads project settings from TOML. Your shell supplies variables such as `PLUMED_KERNEL`.
- **Structures.** Use one structure per EXTXYZ file, with unique integer `atom_id` values and a boolean `mobile` field on sampling seeds. The W12 template assumes XY periodicity and a neutral, closed-shell system. Check the reaction atom IDs against each input structure.
- **Reference data.** Use the same [reference protocol](docs/reference.md) across labels. See `run/labels/<case>/label.json` for the accepted format, including geometry and asset hashes, energy in eV, and forces in eV/angstrom. Split periodic data by trajectory or another independent group. For W12, preserve the water-network split. Record the independent label hashes in the inventory and keep the labels with the evaluator.
- **Execution.** Add `--execute` to `diagnose`, `sample`, `select` (committee), `train`, and `validate` for real runs, or pass `execute=True` in Python. Independent scoring also needs `--evaluation-root`. The guided `run` command pauses for plan review, reference results, and independent validation. Resume with `--reviewed-plan`, `--results`, or `--execute` as indicated in its output.

For periodic solids, turn EXTXYZ trajectories and existing reference labels into a project with [`mlip-tune prepare`](docs/prepare.md). The [periodic example](examples/periodic/project.toml) shows the project format. Periodic runs support phonon displacements, one-shot parallel MD, and multibranch MD with checkpoint updates at fixed intervals. See the [strategy settings](docs/strategies.md) for dynamic committees and MACE multihead replay.

For three-dimensional MatRIS runs, try the [Si stress and NPT template](examples/periodic/si-stress.toml). See [isotropic NPT and branch restarts](docs/sampling.md#isotropic-npt-sampling), [stress labels and joint fitting](docs/training-engine.md#matris-stress-loss), and [safe fixed-cell sampling](docs/sampling.md).

### Fine-tuning

DFT errors on the development set guide the W12 plan. The default sampler uses PLUMED for restrained optimization in each reaction window. Use `[sampling].strategy = "trajectory_pool"` to import windows from precalculated trajectory branches. State checks and farthest-point sampling in PCA space select frames to label. [Strategy settings](docs/strategies.md) shows how to add a force-disagreement filter, train with or without historical labels, and constrain parameter drift.

Task **501** shows the frame and energy-pair counts, missing labels, and update budget without loading the model. For real runs, task **502** uses `[training].profiles` to compare training the readout (`readout`), the readout and last interaction block (`last_block`), the readout and last two interaction blocks (`last_two_blocks`), or the full model (`full`). All profiles start from the same checkpoint and use the same training data, settings, and update order.

Each epoch gets a checkpoint and a development score. Among candidates that pass development and historical regression checks, the workflow chooses the one with the lowest worst-case error relative to the thresholds. Task **601** then scores it on the independent set. If no candidate passes, validation reports `heldout_pending` and leaves the independent labels unread.

## Reference handoff

After `label prepare --run run`, copy the entire `run/label-pack/` directory to the compute host. It contains the case list, input files, hashes, and launcher. From the directory containing the copied `label-pack/`, run a case with your site's launcher and resource settings.

```sh
case_id=$(head -n 1 label-pack/case-list.txt)
sh label-pack/run_case.sh "$case_id" "$PWD/results" mpiexec -n 32 cp2k.psmp
```

For a batch system, generate an offline script with `mlip-tune label script --bundle run/label-pack --scheduler slurm --output label.slurm`. OpenPBS and Torque templates are also available. See [cluster jobs](docs/cluster.md) for CP2K and VASP launchers.

Bring the results back and run `mlip-tune label collect --run run --results results`. Exit code 3 means some labels are missing or failed. Rerun just those cases into a new results directory and collect again. Accepted labels are reused.

For small periodic cells, specify the electronic integration mesh in `[cp2k]` with `kpoints = [6, 6, 6]` and optional `gamma_centered = true`. The collector checks the actual mesh and cutoffs in the log against the frozen protocol. The defaults retain the historical electronic Γ-only path. Select a converged mesh for the property of interest. The phonon displacement report separately records the displacement in Å and the CP2K input and output hashes.

For VASP, see the [VASP inputs and collection checks](docs/reference.md#vasp). Set `[cp2k].stress = true` to request CP2K analytical stress for a three-dimensional periodic reference calculation. The collector converts the CP2K pressure tensor to tensile-positive ASE stress in eV/Å³ and records the convention in the receipt. Use `[training].stress_weight` with MatRIS to include stress in the fit.

| Report in the run directory | What to check |
| --- | --- |
| `label-pack/report.json` | Cases, geometry and input hashes, and reference settings |
| `collection.json` | Accepted labels, missing labels, and failure reasons |
| `labels/<case>/receipt.json` | Frozen reference protocol and input/output digests |
| `continuation/report.json` | Exploration check, budget, and the next decision for adaptive MD |
| `train/report.json` | Update budget, checkpoint hashes, development scores, and admission |
| `validate/report.json` | Independent scores for the starting and selected models, including stress when enabled |

## Plots

Plot commands export PNG, PDF, CSV, and a JSON report. Use a new output directory outside the frozen run.

```sh
mlip-tune -task 701 1 --run run --output plots/development
mlip-tune -task 702 1 --run run --output plots/selection
```

| Subtask | What it plots |
| --- | --- |
| 701 1 / 701 2 | Force components before and after fine-tuning on the development or training set |
| 701 3 | The same comparison on an independent set after task 601 has scored it |
| 701 4 | Archived W12 MatRIS predictions against the original CP2K forces |
| 702 1 | Candidate, selected, and reused windows in each PCA layer |
| 702 2 | One named layer, passed as the next argument. Find names in `select/report.json` under `projection`. |
| 702 3 | An FPS coverage preview on the archived W12 windows |

Real-run force plots (701 1–3) recompute the predictions and require `--execute`. A real independent plot also requires `--evaluation-root`. Each PCA panel uses its own limits and the same scale per unit on both axes. The plot shows the first two components. FPS can use additional components. For a selection saved by an older version, start a new run to record the projection. Multihead training force plots mark each head separately and export its component MAE.

### Strategy diagnostics

Use `mlip-tune plot diagnostics` to export a strategy-specific PNG, PDF, CSV, and source report. See [diagnostic commands](docs/strategies.md#strategy-diagnostics) for the CP2K phonon handoff, parallel trajectory comparison, iterative MD development errors, and multihead replay errors.

### Check against the W12 archive

If you have the W12 research archive, pass its root directory to the commands below. They check the 12 previously evaluated n04 CP2K logs and compare the stored predictions on matching geometries. The PCA example selects three representative points for illustration from those already labeled windows.

```sh
mlip-tune -task 701 4 --archive /path/to/w12 --output plots/w12-forces
mlip-tune -task 702 3 --archive /path/to/w12 --output plots/w12-pca
```

These commands only read archived outputs and write plots and their source data.

## Development

With the package and dependencies installed, run `python -m unittest discover -s tests -v`. Build a wheel with `python -m pip wheel --no-deps -w dist .`.

The repository includes configuration templates and the synthetic replay. Supply authorized model weights, runtime files, and research data separately.
