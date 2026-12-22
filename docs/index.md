# MLIPTune

Fine-tune a pretrained interatomic potential on a limited reference budget. MLIPTune selects structures, checks CP2K or VASP labels, trains MatRIS or MACE and evaluates the admitted checkpoint on a separate set.

[Workflow guide](workflow-guide.md)  [Python API](python-api.md)  [Split by source](source_split.md)
{ .paths }

## Check forces with a displacement scan

[![Check forces with a displacement scan](examples/force_scan.png){ .plot }](force_scan.md)

In this synthetic replay the open circles show the negative slope of the energy curve. [Run the ASE example](force_scan.md)
{ .caption }

## Install

Use Python 3.11 or newer. For the PyPI distribution, run

```sh
pip install mlip-tune
```

For a checkout, use `python -m pip install .` at the repository root. For an offline machine, bring the package and dependency wheels. See the [tested Python 3.12 environment](https://github.com/wangchr1617/MLIPTune/blob/main/requirements-replay.txt).

## Run a first offline cycle

In an empty directory on a POSIX system, create a synthetic W12 project. No GPU, model weights, PLUMED or external electronic structure engine is needed.

```sh
mlip-tune --version
mlip-tune example demo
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
4. Install the [MatRIS backend](matris.md) if needed. Choose [losses and memory settings](training-engine.md) and use the [Python API](python-api.md) to attach a verified checkpoint to ASE.

## Development interfaces

See the [development preview](development.md) for Run handoffs, MACE stress fitting, LAMMPS export and offline checkpoint migration.

The [Run handoff guide](run-handoffs.md) covers MACE stress fitting, sealed evaluation and LAMMPS export. Export alone leaves both validation flags false. For old hardlinked checkpoints, start with [offline migration](python-api.md#upgrading-from-07). This development build reports `0.8.0.dev1` via `mlip-tune --version`. Earlier development builds shared the `0.7.0` release number, so check their interfaces before use.
