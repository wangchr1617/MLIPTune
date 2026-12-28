# MLIPTune

MLIPTune helps you fine-tune pretrained **MACE**, **SevenNet** and **MatRIS** interatomic potentials when reference DFT calculations are expensive. It selects candidate structures, validates CP2K or VASP labels, trains the chosen model layers, and evaluates the winning checkpoint on a separate dataset.

[MACE](mace.md)  [SevenNet](sevennet.md)  [MatRIS](matris.md)  [Tutorials](gallery.md)  [Python API](python-api.md)
{ .paths }

## Check forces with a displacement scan

[![Check forces with a displacement scan](examples/force_scan.png){ .plot }](force_scan.md)

In this synthetic replay, the open circles show the negative numerical slope of the energy curve overlaid on the ASE force. [Run the ASE example](force_scan.md)
{ .caption }

## Install

Install the core package on Python 3.11 or later. This manual describes 0.9.0.

```sh
python -m pip install mlip-tune
```

From a source checkout, run `python -m pip install .` at the repository root. For offline machines, bring the package together with its dependency wheels; see [requirements-replay.txt](https://github.com/wangchr1617/MLIPTune/blob/main/requirements-replay.txt) for a tested Python 3.12 set.

## Run a first offline cycle

Create a synthetic periodic silicon project in an empty directory on Linux or macOS. This replay needs no GPU, model weights, PLUMED, or external DFT engine.

```sh
mlip-tune --version
mlip-tune example demo --recipe periodic
mlip-tune check --config demo/project.toml
mlip-tune init --config demo/project.toml --run run
mlip-tune run --run run --text
```

Review `run/propose/report.json`. To accept the demonstration plan as written and finish the cycle, run:

```sh
mlip-tune run --run run --reviewed-plan run/propose/report.json
mlip-tune validate --run run
mlip-tune summary --run run --text
```

Check that the training report shows `admitted: true` and the validation report shows `passed: true` with `evaluation_kind: "synthetic_replay"`. This confirms the software pipeline works end to end; physical accuracy must still be evaluated against independent reference data.

## Bring your own data

1. Pick a [scientific recipe](recipes.md), [import your trajectories](prepare.md), and review the [project TOML settings](project-config.md).
2. Follow the [workflow guide](workflow-guide.md) to inspect your plan, then choose a [sampling method](sampling.md) and a [fine-tuning strategy](strategies.md).
3. Configure your [CP2K or VASP reference](reference.md) and transfer the prepared label pack to a [cluster](cluster.md).
4. Install [MACE](mace.md), [SevenNet](sevennet.md) or [MatRIS](matris.md), tune your [losses and memory settings](training-engine.md), and attach the trained checkpoint to ASE through the [Python API](python-api.md).
5. Before running collision or recoil simulations with a MACE potential, [check short-range repulsion and the LAMMPS handoff](joint.md).

## Release notes

Version 0.9.0 adds [SevenNet training and export](sevennet.md).

Release 0.8.0 adds MACE stress fitting, source-group splitting, portable run handoffs, and LAMMPS export. See [Changes in 0.8.0](development.md) for an overview and [Run handoffs](run-handoffs.md) for complete examples. If you are migrating a 0.7 run with hardlinked checkpoints, start with [offline migration](python-api.md#upgrading-from-07).
