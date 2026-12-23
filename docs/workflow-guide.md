# Running an MLIPTune workflow

For periodic crystals, start by [importing your trajectories](prepare.md) into separate training, development, and independent sets. Pick [MACE](mace.md) or [MatRIS](matris.md), review the labeling budget, and compute DFT references only for missing frames. Select your candidate on the development set and save the independent set for one final check.

## Terminal and script output

The CLI adapts its output automatically: you get readable summaries in a terminal and canonical JSON when stdout is piped or redirected. Override this anytime with `--text`, `--json`, or `--format auto|text|json`, placed before or after the command (including nested subcommands):

```sh
mlip-tune --json status --run run
mlip-tune summary --run run --json
mlip-tune --text run --run run
```

`status` keeps the stage and label fields expected by existing scripts, while `summary` adds the active round, development and independent metrics, and warnings. When a workflow pauses for review or external input, follow the command printed under **Next step** (it will prompt you if a path such as the external reference directory is still needed).

## Task numbers

Existing scripts can still invoke `matris-workflow` as an alias. Run `mlip-tune backends` to list installed backend adapters.

Running `mlip-tune` interactively in a terminal opens a task menu: pick a group to browse, or type a task number and arguments directly (`?` prints the full menu and `0` exits). Run `mlip-tune tasks` to list the same catalog, and use `-task` or `--task` in scripts (for example `mlip-tune -task 501 --help`). Numbered and named commands accept the same options and output formats.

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

A few newer utilities are available by named command only; pass `--help` to inspect their inputs:

| Operation | Commands | Guide |
| --- | --- | --- |
| Split related records | `grouped-split` | [Source groups](source_split.md) |
| Transfer a Run | `archive-run`, `restore-run`, `stage` | [Handoffs](run-handoffs.md) |
| Inspect repulsion and export a checkpoint | `scan-dimers`, `export-lammps`, `validate-irradiation` | [MACE](mace.md) |
| Quarantine unlabelled recoil frames | `quarantine-feedback` | [Candidate quarantine](python-api.md#recoil-candidate-quarantine) |

Some tasks also accept a subtask number followed by a value (add `--help` after the subtask number to see its flags):

```sh
mlip-tune -task 202 2 3 --run run --output reviewed-plan.json
mlip-tune -task 501 2 2 --profiles readout last_block --run run
```

The first command drafts a revised plan with a budget of three labels after task 202 has created a proposal (enforcing both the recipe minimum and the project cap); pass it to task 203 with `--file reviewed-plan.json` to freeze it. The second estimates two epochs of training per profile after task 401 without altering the current run or its settings, so you can tune `[training]` before starting a new run.

## Python API

In a fresh directory, you can drive the entire synthetic replay from Python and attach the returned ASE calculator directly to a structure:

```python
from mlip_tune import Run, make_example

run = Run.initialize(make_example("demo", recipe="periodic"), "run")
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

See the [Python API guide](python-api.md) for data import, ASE inference, and error handling.

## Real runs

For chloride solid-electrolyte interfaces, start from the [MatRIS template](https://github.com/wangchr1617/MLIPTune/blob/main/examples/chloride-electrolyte/project.toml) or [MACE template](https://github.com/wangchr1617/MLIPTune/blob/main/examples/chloride-electrolyte/mace.toml) together with [inventory.json](https://github.com/wangchr1617/MLIPTune/blob/main/examples/chloride-electrolyte/inventory.json). Both templates omit `recipe` to select the default chloride interface protocol. Keep paths relative to the project file and supply local checkpoints, CP2K assets, and reference labels. For other systems, see [Scientific recipes](recipes.md).

Run `mlip-tune check --config project.toml` to inspect files and configuration, and `mlip-tune doctor --config project.toml` to check your runtime. Follow the [MatRIS installation notes](matris.md) or install MACE with `python -m pip install 'mlip-tune[mace]'`. MACE detects a unique head automatically; for multihead checkpoints (such as `omat_pbe` in the MACE-MH-1 template), set the exact case-sensitive name.

- **Environment:** If your host needs shell variables such as `PLUMED_KERNEL`, copy [`.env.example`](https://github.com/wangchr1617/MLIPTune/blob/main/.env.example) to `.env`, edit it, and source it with `. ./.env`. Project settings live in TOML.
- **Structures:** Store one configuration per EXTXYZ file with unique integer `atom_id` values, plus a boolean `mobile` property on sampling seeds. The chloride interface template assumes XY periodicity and a neutral, closed-shell system; verify the reaction atom IDs on every input structure.
- **Reference data:** Use one [reference protocol](reference.md) per project. Accepted labels follow `run/labels/<case>/label.json` (geometry and asset hashes, energy in eV, forces in eV/Å). Keep periodic trajectories or water-network groups intact across splits, record independent label hashes in the inventory, and keep the held-out labels with the evaluator.
- **Execution:** Real runs require `--execute` on `diagnose`, `sample`, `select` (committee), `train`, and `validate` (or `execute=True` in Python), plus `--evaluation-root` for independent scoring. The guided `run` command pauses automatically for plan review, label collection, and final validation; resume with `--reviewed-plan`, `--results`, or `--execute`.

For periodic solids, convert EXTXYZ trajectories and existing labels with [`mlip-tune prepare`](prepare.md) (see the [periodic template](https://github.com/wangchr1617/MLIPTune/blob/main/examples/periodic/project.toml)). Periodic runs support phonon displacements, one-shot parallel MD, and multibranch iterative MD. For three-dimensional MatRIS runs with stress and variable-cell dynamics, start from [si-stress.toml](https://github.com/wangchr1617/MLIPTune/blob/main/examples/periodic/si-stress.toml) and read [isotropic NPT sampling](sampling.md#isotropic-npt-sampling) and [stress fitting](training-engine.md#matris-stress-loss).

### Fine-tuning

In the chloride interface recipe, development-set DFT errors guide the plan. The default sampler runs restrained optimization with PLUMED in each reaction window, or you can set `[sampling].strategy = "trajectory_pool"` to import precomputed branches. State checks and PCA/FPS select which frames get labeled; see [strategy settings](strategies.md) to add committee filtering, historical replay, or starting-weight regularization.

Task **501** previews frame and energy-pair counts, missing labels, and update budgets without loading the model. For real runs, task **502** compares the profiles listed in `[training].profiles` (`readout`, `last_block`, `last_two_blocks`, or `full`), starting every profile from the same checkpoint, data, and update order.

After each epoch, MLIPTune saves a checkpoint and scores it on the development set. Among candidates that pass all development and regression checks, it selects the one with the smallest worst-case error relative to the thresholds, then evaluates it in task **601**. If no candidate passes, validation reports `heldout_pending` and leaves the independent labels unread.

## Reference handoff

After running `label prepare --run run`, copy the entire `run/label-pack/` directory to your compute host. It bundles the case list, input files, checksums, and launcher script. From the parent directory containing the copied `label-pack/`, run a case using your site launcher:

```sh
case_id=$(head -n 1 label-pack/case-list.txt)
sh label-pack/run_case.sh "$case_id" "$PWD/results" mpiexec -n 32 cp2k.psmp
```

For cluster queues, generate a batch script offline with `mlip-tune label script --bundle run/label-pack --scheduler slurm --output label.slurm` (OpenPBS and Torque are also supported; see [cluster jobs](cluster.md)). Bring the results back and run `mlip-tune label collect --run run --results results`. Exit code 3 means some labels are missing or failed: rerun only those cases into a new results directory and collect again, while already accepted labels are reused.

For small periodic cells, set `kpoints = [6, 6, 6]` and optional `gamma_centered = true` under `[cp2k]`; the collector verifies the actual mesh and cutoffs from the log against your frozen protocol. (The default stays Γ-only for historical compatibility, so choose a converged mesh for your property.) Phonon reports record the displacement in Å together with CP2K input and output hashes.

For VASP, see [VASP inputs and checks](reference.md#vasp). To include analytical stress from CP2K on a 3D periodic cell, set `[cp2k].stress = true`; the collector converts CP2K's pressure tensor to tensile-positive ASE stress in eV/Å³ and records the convention in the receipt. Pair this with `[training].stress_weight` in MatRIS or MACE.

| Report in the run directory | What to check |
| --- | --- |
| `label-pack/report.json` | Cases, geometry and input hashes, and reference settings |
| `collection.json` | Accepted labels, missing labels, and failure reasons |
| `labels/<case>/receipt.json` | Reference protocol and input/output digests |
| `continuation/report.json` | Exploration check, budget, and next decision for adaptive MD |
| `train/report.json` | Update budget, checkpoint hashes, development scores, and admission |
| `validate/report.json` | Independent scores for the starting and selected models (including stress when enabled) |

## Plots

Plot commands export PNG, PDF, CSV, and a JSON report. Always point `--output` at a new directory outside the frozen run:

```sh
mlip-tune -task 701 1 --run run --output plots/development
mlip-tune -task 702 1 --run run --output plots/selection
```

| Subtask | What it plots |
| --- | --- |
| 701 1 / 701 2 | Force components before and after fine-tuning on the development or training set |
| 701 3 | The same comparison on the independent set after task 601 has scored it |
| 702 1 | Candidate, selected, and reused windows in each PCA layer |
| 702 2 | One named layer passed as the next argument (find names under `projection` in `select/report.json`) |

On real runs, force plots (701 1-3) recompute predictions and need `--execute` (plus `--evaluation-root` for 701 3). Each PCA panel sets its own axis limits with equal unit scale on both axes and displays the first two components, even when FPS uses more. For selections saved by older versions, start a new run to record the projection. Multihead force plots label each head separately and export per-head component MAE.

### Strategy diagnostics

Use `mlip-tune plot diagnostics` to export strategy-specific PNG, PDF, CSV, and source reports. See [diagnostic commands](strategies.md#strategy-diagnostics) for CP2K phonon spectra, parallel trajectory comparisons, iterative MD development curves, and multihead replay errors.
