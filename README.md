# MLIPTune

[English manual](https://wangchr1617.github.io/MLIPTune/) · [简体中文手册](https://wangchr1617.github.io/MLIPTune/zh/) · [Examples](https://wangchr1617.github.io/MLIPTune/gallery/)

MLIPTune fine-tunes pretrained **MACE** and **MatRIS** interatomic potentials. Starting from periodic structures or trajectories, you can select frames for CP2K or VASP, reuse compatible labels, fit energies, forces and stresses, and compare a selected checkpoint with the starting model on independent data.

## Install

Use Python 3.11 or newer for the core package. Install optional backends in environments that meet their upstream requirements.

```sh
python -m pip install mlip-tune==0.8.0
mlip-tune --version
```

| Goal | Install | Start here |
| --- | --- | --- |
| Fine-tune a native MACE model | `python -m pip install 'mlip-tune[mace]==0.8.0'` | [Heads, devices and trainable layers](https://wangchr1617.github.io/MLIPTune/mace/) |
| Fine-tune a MatRIS model | `python -m pip install 'mlip-tune[matris]==0.8.0'` | [MatRIS installation and checkpoints](https://wangchr1617.github.io/MLIPTune/matris/) |
| Explore with synthetic data | Core package | [Check ASE forces by finite differences](https://wangchr1617.github.io/MLIPTune/force_scan/) |

The CLI and Python API run locally. Supply trusted checkpoints and any external calculation engines separately. For an existing 0.7 Run see [migration](https://wangchr1617.github.io/MLIPTune/python-api/#upgrading-from-07).

## First run on CPU

In an empty directory on a POSIX system, generate a silicon project with four training windows and a budget of two labels. This synthetic replay requires no weights, GPU or external engine.

```sh
mlip-tune example demo --recipe periodic
mlip-tune check --config demo/project.toml
mlip-tune init --config demo/project.toml --run run
mlip-tune run --run run --text
```

Inspect `run/propose/report.json`. Accept this example plan unchanged to finish the replay.

```sh
mlip-tune run --run run --reviewed-plan run/propose/report.json
mlip-tune validate --run run
mlip-tune summary --run run --text
```

Look for `admitted: true` in the training report and `passed: true` with `evaluation_kind: "synthetic_replay"` in the validation report. These checks exercise the workflow. Use independent reference data to assess physical accuracy.

## Working with your own data

1. [Group related trajectories](https://wangchr1617.github.io/MLIPTune/source_split/) before [importing EXTXYZ files](https://wangchr1617.github.io/MLIPTune/prepare/). Reserve independent labels for final scoring.
2. [Choose a sampling strategy](https://wangchr1617.github.io/MLIPTune/sampling/) and review the label budget. [Freeze the CP2K or VASP protocol](https://wangchr1617.github.io/MLIPTune/reference/) before collecting reference values.
3. [Compare fine-tuning strategies](https://wangchr1617.github.io/MLIPTune/strategies/) on development data. Set the trainable layers explicitly. MACE defaults to `full` and MatRIS to `last_block`.
4. Use [ASE and the Python API](https://wangchr1617.github.io/MLIPTune/python-api/) or [export MACE to LAMMPS](https://wangchr1617.github.io/MLIPTune/run-handoffs/). For recoil studies, [check short-range interactions and transfer a potential to TDEkit](https://wangchr1617.github.io/MLIPTune/joint/).

[CLI workflow](https://wangchr1617.github.io/MLIPTune/workflow-guide/) · [TOML reference](https://wangchr1617.github.io/MLIPTune/project-config/) · [Changes in 0.8.0](https://wangchr1617.github.io/MLIPTune/development/)
