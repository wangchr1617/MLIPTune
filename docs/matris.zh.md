# MatRIS 后端

MLIPTune 在 PyTorch 即时执行模式下使用 [MatRIS 1.0.0](https://pypi.org/project/matris/) 的保守力计算路径，由能量求导得到力。请使用 Python 3.12 或更高版本，并在本地准备来自[官方发布页](https://github.com/HPC-AI-Team/MatRIS/releases/tag/v1.0.0)的可信模型检查点。

如果当前平台能解析上游的全部依赖，在源码根目录安装可选后端。

```bash
python -m pip install '.[matris]'
```

已记录的 macOS arm64 CPU 测试使用 Python 3.12.8、PyTorch 2.15.0 和 MatRIS 1.0.0。MatRIS 上游声明了 CUDA 图相关依赖 `nvalchemi-toolkit-ops`，但 CPU 即时执行路径用不到它。该测试先备齐其余 CPU 依赖，再单独安装官方 MatRIS wheel，跳过这项 GPU 运行时依赖。若平台支持 CPU 版 PyTorch，可按下列步骤复现。

```bash
python -m pip install . 'torch>=2.11' 'pymatgen>=2024.9.10' ninja
python -m pip install --no-deps 'matris==1.0.0'
python -c 'from matris.applications.base import MatRISCalculator'
mlip-tune doctor --config /path/to/project.toml
```

在离线 CUDA 节点上，提前准备与操作系统和 Python 版本匹配的 wheel，并核对 PyTorch 的 CUDA 构建与 NVIDIA 驱动是否兼容。训练前让批处理作业运行 `mlip-tune doctor` 和小规模 CUDA 测试。使用 `--no-deps` 时，应分别报告依赖解析和 GPU 实际运行的结果。

设置 `model.backend = "matris"`，选择 `model.device = "cpu"` 或合适的 CUDA 设备，提供本地检查点路径和 SHA-256。后端保留原始检查点，将各次拟合的检查点和优化器历史写入运行目录。基准算例采用官方 MatRIS 10M OAM 检查点和三份已归档的双原子硅 CP2K 标签。开发集与独立评估集的构型分别记录标签和哈希。

维护者在本地 `_validation/v0.3.0/matris` 保存了原始工程验证记录。目录中的 `verify.py` 核对输入和检查点哈希、检查 CP2K 输出，并从保存的预测值复算力误差。
