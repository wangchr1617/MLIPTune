# MLIPTune

Fine-tune a pretrained interatomic potential on a limited reference budget. MLIPTune selects structures, checks CP2K or VASP labels, trains MatRIS or MACE and evaluates the admitted checkpoint on a separate set.

[MACE](mace.md)  [MatRIS](matris.md)  [Examples](gallery.md)  [Python API](python-api.md)
{ .paths }

## Check forces with a displacement scan

[![Check forces with a displacement scan](examples/force_scan.png){ .plot }](force_scan.md)

In this synthetic replay the open circles show the negative slope of the energy curve. [Run the ASE example](force_scan.md)
{ .caption }

## Install

Use Python 3.11 or newer. To install the release covered here, run

```sh
python -m pip install mlip-tune==0.8.0
```

For a checkout, use `python -m pip install .` at the repository root. For an offline machine, bring the package and dependency wheels. See the [tested Python 3.12 environment](https://github.com/wangchr1617/MLIPTune/blob/main/requirements-replay.txt).

## Run a first offline cycle

In an empty directory on a POSIX system, create a synthetic periodic silicon project. No GPU, model weights, PLUMED or external electronic structure engine is needed.

```sh
mlip-tune --version
mlip-tune example demo --recipe periodic
mlip-tune check --config demo/project.toml
mlip-tune init --config demo/project.toml --run run
mlip-tune run --run run --text
```

Review `run/propose/report.json`. To accept this demonstration plan unchanged, continue with

```sh
mlip-tune run --run run --reviewed-plan run/propose/report.json
mlip-tune validate --run run
mlip-tune summary --run run --text
```

Check the training report for `admitted: true` and the validation report for `passed: true` and `evaluation_kind: "synthetic_replay"`. This verifies the workflow. Assess physical accuracy separately with independent reference data.

## Bring your own data

1. Pick a [scientific recipe](recipes.md), [import trajectories](prepare.md) and review the [project TOML](project-config.md).
2. Follow the [workflow guide](workflow-guide.md) to inspect the plan. Choose a [sampling method](sampling.md) and a [fine-tuning strategy](strategies.md).
3. Set up the [reference calculation](reference.md) and transfer the frozen inputs to the [cluster](cluster.md).
4. Install [MACE](mace.md) or [MatRIS](matris.md). Choose [losses and memory settings](training-engine.md) and use the [Python API](python-api.md) to attach a verified checkpoint to ASE.
5. For recoil studies, [check short-range repulsion and the LAMMPS interface](joint.md) before using the MACE potential.

## Changes in 0.8.0

To use the [0.8.0 interfaces](development.md), install the 0.8.0 checkout or wheel and verify that `mlip-tune --version` reports `0.8.0`. See [Run handoffs](run-handoffs.md) for MACE stress fitting, sealed evaluation and LAMMPS export. For older hardlinked checkpoints, start with [offline migration](python-api.md#upgrading-from-07).
