# MLIPTune

[Documentation (English)](https://wangchr1617.github.io/MLIPTune/) · [简体中文文档](https://wangchr1617.github.io/MLIPTune/zh/)

MLIPTune is a workflow for adapting pretrained machine-learning interatomic potentials. It prepares candidate structures, manages CP2K or VASP reference labels, fine-tunes MatRIS or MACE, and scores the result on independent data. The bundled W12 recipe defines the reaction windows and scientific checks for a chloride solid electrolyte.

## Installation

MLIPTune 0.8.0 requires Python 3.11 or later. To use the [0.8.0 interfaces](https://wangchr1617.github.io/MLIPTune/blob/main/docs/development.md), run `python -m pip install .` from the 0.8.0 checkout and verify the version with `mlip-tune --version`. To install the latest version available on PyPI, run

```sh
python -m pip install mlip-tune
```

## Offline quickstart

Use a POSIX environment. For an offline install, bring the package and its dependency wheels. The tested Python 3.12 versions are listed in [requirements-replay.txt](https://github.com/wangchr1617/MLIPTune/blob/main/requirements-replay.txt).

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

MLIPTune also runs locally with your own trusted MatRIS or MACE checkpoints. The CLI and Python API need no platform account or service configuration. Only load native weights from a known source. For a v0.7 Run with a hardlinked candidate, keep the original intact and follow the [offline migration and compatibility guide](https://github.com/wangchr1617/MLIPTune/blob/main/docs/python-api.md#upgrading-from-07).

## Guides

- [Transfer a Run with selected or all checkpoints, train MACE with stress and export a LAMMPS potential](https://github.com/wangchr1617/MLIPTune/blob/main/docs/run-handoffs.md).
- [Install the MatRIS backend](https://github.com/wangchr1617/MLIPTune/blob/main/docs/matris.md) or follow the offline quickstart above.
- [Prepare and import data](https://github.com/wangchr1617/MLIPTune/blob/main/docs/prepare.md).
- [Sample and select frames](https://github.com/wangchr1617/MLIPTune/blob/main/docs/sampling.md) and choose a [fine-tuning strategy](https://github.com/wangchr1617/MLIPTune/blob/main/docs/strategies.md).
- [Configure training, losses and CUDA memory](https://github.com/wangchr1617/MLIPTune/blob/main/docs/training-engine.md).
- [Set up CP2K or VASP references](https://github.com/wangchr1617/MLIPTune/blob/main/docs/reference.md) and [run cluster jobs](https://github.com/wangchr1617/MLIPTune/blob/main/docs/cluster.md).
- [Look up project TOML options](https://github.com/wangchr1617/MLIPTune/blob/main/docs/project-config.md).
- [Use the Python API and ASE calculators](https://github.com/wangchr1617/MLIPTune/blob/main/docs/python-api.md).
- [Run the CLI, review plans, hand off labels and plot results](https://github.com/wangchr1617/MLIPTune/blob/main/docs/workflow-guide.md).

## Development

The public Python API is in `src/mlip_tune/`. The workflow engine and the `matris-workflow` compatibility command are in `src/matris_workflow/`. Project templates are in `examples/` and the regression suite is in `tests/`.

From a repository checkout, run

```sh
python -m pip install -e . build
python -m unittest discover -s tests -v
python -m build
```
