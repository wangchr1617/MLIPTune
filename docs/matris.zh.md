# MatRIS 后端

MLIPTune 在 PyTorch 即时执行模式下调用 [MatRIS 1.0.0](https://pypi.org/project/matris/) 的保守力路径（由能量求导得到力）。运行环境需要 Python 3.12 或更高版本，以及来自[官方发布页](https://github.com/HPC-AI-Team/MatRIS/releases/tag/v1.0.0)的本地模型检查点。

如果当前平台能直接解析上游的全部依赖，安装可选扩展即可：

```bash
python -m pip install 'mlip-tune[matris]'
```

在纯 CPU 机器上，MatRIS 上游仍声明了用于 CUDA 图加速的 `nvalchemi-toolkit-ops`，但 CPU 即时执行路径并不会用到它。在 macOS arm64（Python 3.12.8、PyTorch 2.15.0、MatRIS 1.0.0）上，可以先装好其余 CPU 依赖，再用 `--no-deps` 安装官方 MatRIS wheel 来跳过这个 GPU 专用依赖：

```bash
python -m pip install mlip-tune 'torch>=2.11' 'pymatgen>=2024.9.10' ninja
python -m pip install --no-deps 'matris==1.0.0'
python -c 'from matris.applications.base import MatRISCalculator'
mlip-tune doctor --config /path/to/project.toml
```

在离线 CUDA 节点上，请提前准备与操作系统和 Python 版本匹配的 wheel，并确认 PyTorch 的 CUDA 版本兼容当前 NVIDIA 驱动。正式训练前，先在批处理作业中跑一次 `mlip-tune doctor` 和小规模 CUDA 冒烟测试。使用 `--no-deps` 安装时，建议分别记录依赖解析情况和实际 GPU 运行结果。

在项目 TOML 中设置 `model.backend = "matris"`，选择 `model.device = "cpu"` 或可用的 CUDA 设备，并填写本地检查点路径与 SHA-256 摘要。后端不会覆盖原始权重，各轮拟合的检查点和优化器历史都会单独写入运行目录。参考基准算例采用官方 MatRIS 10M OAM 检查点和三份双原子硅 CP2K 标签，开发集与独立评估集的构型、标签和校验摘要彼此隔离。
