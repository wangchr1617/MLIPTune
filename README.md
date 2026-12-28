# MLIPTune

[English manual](https://wangchr1617.github.io/MLIPTune/) · [简体中文手册](https://wangchr1617.github.io/MLIPTune/zh/) · [Tutorials](https://wangchr1617.github.io/MLIPTune/gallery/)

MLIPTune adapts pretrained **MACE**, **SevenNet** and **MatRIS** machine-learning interatomic potentials to a new material system on a limited DFT budget. Starting from periodic structures or trajectories, it helps you select informative frames for CP2K or VASP, reuse compatible reference labels, fine-tune energies, forces, and stresses, and evaluate the final checkpoint on a separate dataset.

For independent trajectories, see [MLMD protocols and transport analysis](docs/mlmd.md). Try the CPU-only [replay example](examples/mlmd/protocol.json) before selecting a potential.

## Install

The core package requires Python 3.11 or later. Install optional model backends in an environment that matches their upstream PyTorch requirements:

```sh
python -m pip install mlip-tune
mlip-tune --version
```

| Goal | Install command | Where to start |
| --- | --- | --- |
| Fine-tune a native MACE model | `python -m pip install 'mlip-tune[mace]'` | [MACE backend, heads, and trainable layers](https://wangchr1617.github.io/MLIPTune/mace/) |
| Fine-tune a SevenNet model | `python -m pip install 'mlip-tune[sevennet]'` | [SevenNet profiles and export](docs/sevennet.md) |
| Fine-tune a MatRIS model | `python -m pip install 'mlip-tune[matris]'` | [MatRIS installation and checkpoints](https://wangchr1617.github.io/MLIPTune/matris/) |
| Explore offline with synthetic data | Core package only | [Check ASE forces against finite differences](https://wangchr1617.github.io/MLIPTune/force_scan/) |

The CLI and Python API run locally without a platform account. You supply your own checkpoints and external DFT engines. If you are migrating an existing 0.7 run with hardlinked checkpoints, start with the [upgrade guide](https://wangchr1617.github.io/MLIPTune/python-api/#upgrading-from-07).

## First run on CPU

You can test the full workflow locally on synthetic silicon data without a GPU, pretrained weights, or an external DFT code. In an empty directory on Linux or macOS, generate a project with four training windows and a two-label budget:

```sh
mlip-tune example demo --recipe periodic
mlip-tune check --config demo/project.toml
mlip-tune init --config demo/project.toml --run run
mlip-tune run --run run --text
```

Open `run/propose/report.json` to inspect the proposed plan. Accept it unchanged to finish the replay:

```sh
mlip-tune run --run run --reviewed-plan run/propose/report.json
mlip-tune validate --run run
mlip-tune summary --run run --text
```

Expect `admitted: true` in the training report and `passed: true` with `evaluation_kind: "synthetic_replay"` in the validation report. That confirms all workflow stages connect properly; use independent DFT references to judge physical accuracy.

## Working with your own data

1. [Group related trajectories](https://wangchr1617.github.io/MLIPTune/source_split/) before [importing EXTXYZ files](https://wangchr1617.github.io/MLIPTune/prepare/), keeping an independent evaluation set aside from the start.
2. [Choose a sampling strategy](https://wangchr1617.github.io/MLIPTune/sampling/) and confirm your [CP2K or VASP reference protocol](https://wangchr1617.github.io/MLIPTune/reference/) before generating new labels.
3. [Compare fine-tuning strategies](https://wangchr1617.github.io/MLIPTune/strategies/) on development data. Set trainable layers explicitly because MACE defaults to `full` while MatRIS defaults to `last_block`.
4. Load the selected model through [ASE and the Python API](https://wangchr1617.github.io/MLIPTune/python-api/) or [export MACE to LAMMPS](https://wangchr1617.github.io/MLIPTune/run-handoffs/). Before running recoil simulations, [screen short-range repulsion and hand off the potential to TDEkit](https://wangchr1617.github.io/MLIPTune/joint/).

[CLI workflow](https://wangchr1617.github.io/MLIPTune/workflow-guide/) · [TOML reference](https://wangchr1617.github.io/MLIPTune/project-config/) · [Release notes](https://wangchr1617.github.io/MLIPTune/development/)
