# MatRIS backend

MLIPTune uses the conservative energy-and-force path in [MatRIS 1.0.0](https://pypi.org/project/matris/) with eager PyTorch. You need Python 3.12 or later and a trusted local checkpoint from the [official release](https://github.com/HPC-AI-Team/MatRIS/releases/tag/v1.0.0).

Install the optional backend where the upstream dependency set resolves:

```bash
python -m pip install '.[matris]'
```

The recorded macOS arm64 CPU run used Python 3.12.8, PyTorch 2.15.0, and MatRIS 1.0.0. MatRIS upstream declares the CUDA graph package `nvalchemi-toolkit-ops` even when the eager CPU path does not use it. The CPU case was verified by installing the official MatRIS wheel without that optional GPU runtime, with the other CPU dependencies already present. To reproduce that layout in an environment with a supported CPU PyTorch build:

```bash
python -m pip install . 'torch>=2.11' 'pymatgen>=2024.9.10' ninja
python -m pip install --no-deps 'matris==1.0.0'
python -c 'from matris.applications.base import MatRISCalculator'
mlip-tune doctor --config /path/to/project.toml
```

For an offline CUDA node, stage wheels for its operating system and Python version. Check that the PyTorch CUDA build supports the installed NVIDIA driver. Have the batch job run `mlip-tune doctor` and a small CUDA smoke test before training. Report dependency resolution and GPU execution separately when using `--no-deps`.

Set `model.backend = "matris"`, choose `model.device = "cpu"` or a suitable CUDA device, and provide the local checkpoint path and SHA-256. The backend never replaces the input checkpoint. The train stage stores each fitted checkpoint and its optimizer history in the run directory. The benchmark case uses the official MatRIS 10M OAM checkpoint and three archived two-atom silicon CP2K labels. The development and independent evaluation geometries have separate labels and hashes.

The maintainers keep the original engineering checks in the local `_validation/v0.3.0/matris` directory. Its `verify.py` audits input and checkpoint hashes, checks the CP2K case outputs, and recomputes the recorded force errors from the stored predictions.
