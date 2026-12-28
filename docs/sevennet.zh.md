# SevenNet 后端

在独立环境安装 SevenNet 0.13.0。使用已核验的本地 `.pth` 文件。导出前，由运行方设置 `MLIPTUNE_TRUSTED_MODEL_SHA256` 或只读的 `MLIPTUNE_TRUSTED_MODEL_ROOT`。

```sh
python -m pip install 'mlip-tune[sevennet]'
mlip-tune backends
mlip-tune export-model --backend sevennet --model tuned.pth --output native --interface ase
```

在 `[model]` 中设置 `backend = "sevennet"` 和 `task = "ef"`。周期结构需要应力时选 `efs`，标签使用 ASE 拉伸为正的 Voigt 顺序（xx、yy、zz、yz、xz、xy），单位为 eV/Å³。

`[training].profiles` 默认用 `readout` 更新能量读出层。`last_interaction` 同时更新最后一层消息传递，`full` 更新全部可学习参数。训练前，标准错误输出列出解冻层和参数占比。委员会成员沿用 `ensemble_seeds` 的独立种子。

`ase` 保留原生权重。`mliap` 需要与 LAMMPS 匹配的 Python 模块。`e3gnn` 导出单文件 TorchScript。每个交付目录都包含 `export_manifest.json`。运行资格按实际引擎、设备、模型摘要和系综分别验证。

[SevenNet ASE 接口](https://sevennet.readthedocs.io/en/stable/user_guide/ase_calculator.html) · [ML-IAP](https://sevennet.readthedocs.io/en/latest/user_guide/lammps_mliap.html) · [TorchScript](https://sevennet.readthedocs.io/en/latest/user_guide/lammps_torch.html)

## 多保真模型与并行分层导出

多保真模型的 `model.modal` 必须与权重中的分支名完全一致。准备和导出时用 `--modal` 指定同一分支，单保真模型省略此项。训练报告列出参与更新和冻结的模块。不同分支可能共享参数，各分支的精度需分别验证。保存的模型会记录选定分支。

```sh
mlip-tune export-model --backend sevennet --model tuned.pth --modal PBE \
  --interface e3gnn/parallel --output layers
```

单独保存 `export_manifest.json` 的 SHA-256。传输后调用 `mlip_tune.integration.verify_parallel_export("layers", manifest_sha256)` 核对目录。每个消息传递层对应一个从零编号的 `deployed_parallel_<i>.pt`，清单记录文件顺序、大小、摘要、模型、元素、截断半径和分支。

在已验证 MPI 并行接口的 [LAMMPS 环境](https://sevennet.readthedocs.io/en/latest/user_guide/lammps_torch.html) 中，单类 Si 可使用 `pair_style e3gnn/parallel` 和 `pair_coeff * * N layers Si`。N 为消息传递层数。MPI 进程和 GPU 数量按实际资源分配设置。
