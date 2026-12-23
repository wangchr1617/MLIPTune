# MatRIS backend

MLIPTune uses the conservative energy-and-force path in [MatRIS 1.0.0](https://pypi.org/project/matris/) with eager PyTorch (forces come directly from differentiating the energy). You need Python 3.12 or later and a local checkpoint from the [official MatRIS release](https://github.com/HPC-AI-Team/MatRIS/releases/tag/v1.0.0).

On platforms where the full upstream dependency set resolves cleanly, install the optional extra directly:

```bash
python -m pip install 'mlip-tune[matris]'
```

On CPU-only machines, MatRIS upstream still declares the CUDA-graph package `nvalchemi-toolkit-ops` even though the eager CPU path never calls it. Our macOS arm64 CPU test (Python 3.12.8, PyTorch 2.15.0, MatRIS 1.0.0) worked around this by installing the CPU dependencies first and then adding the official MatRIS wheel without that GPU-only package:

```bash
python -m pip install mlip-tune 'torch>=2.11' 'pymatgen>=2024.9.10' ninja
python -m pip install --no-deps 'matris==1.0.0'
python -c 'from matris.applications.base import MatRISCalculator'
mlip-tune doctor --config /path/to/project.toml
```

For offline CUDA nodes, stage wheels matching the target OS and Python version, and verify that your PyTorch CUDA build supports the installed NVIDIA driver. Run `mlip-tune doctor` and a small CUDA smoke test at the start of the job. When installing with `--no-deps`, keep track of dependency resolution and GPU execution separately.

In your project TOML, set `model.backend = "matris"`, pick `model.device = "cpu"` or a CUDA device, and provide the local checkpoint path and SHA-256 digest. MLIPTune never modifies your starting checkpoint; each fitted epoch and its optimizer history go into the run directory. The reference benchmark used the official MatRIS 10M OAM checkpoint with three two-atom silicon CP2K labels, keeping development and independent evaluation geometries and hashes separate.
