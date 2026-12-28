# 分子动力学

从源码目录运行离线示例。示例用 Lennard-Jones 势检查续算和输出，采样量不足以估算扩散系数。

```sh
mlip-tune doctor --config examples/mlmd/protocol.json
mlip-tune mlmd --check --config examples/mlmd/protocol.json
mlip-tune mlmd --config examples/mlmd/protocol.json --output demo --max-steps 5
mlip-tune mlmd --config examples/mlmd/protocol.json --output demo --resume
```

## 模型资格

各后端分别安装。真实计算需由运行方提供模型摘要或只读模型根目录，以及独立的 `--qualification FILE`。步长和时长按体系设置。

```json
{
  "structure": "cell.extxyz",
  "model": {"backend": "sevennet", "weights": "sevennet.pth", "device": "cuda", "task": "efs"},
  "temperatures_K": [300, 450, 600],
  "seeds": [13, 87],
  "equilibration_steps": 20000,
  "production_steps": 100000,
  "timestep_fs": 0.5,
  "sample_every": 10,
  "analysis": {"species": "Li", "discard_fs": 2000, "ballistic_fs": 500}
}
```

资格文件绑定 `backend`、`model_sha256`、`interface`（ase）、`engine`（mliptune_mlmd）、`elements`、`properties`（energy、forces、stress）、`ensembles` 和模型分支。`temperature_K` 和 `pressure_GPa` 使用下限、上限组成的数组，超出范围时标记。NPT 只接受通过应力与 NPT 验证的 efs 模型。

单模型使用 `MLIPTUNE_TRUSTED_MODEL_SHA256`。多模型通过 `TrustPolicy(artifacts=...).activate()` 指定各路径和摘要。附加的 `committee` 成员采用与主模型相同的格式。最大原子力矢量标准差超过 `disagreement_eV_A`（默认 0.25 eV/Å）时，将构型写入 `extrapolation.extxyz`。分歧表示外推风险。

## 协议和输出

默认先用 FIRE 弛豫，再用各向同性 MTK NPT 平衡密度，最后固定平衡晶胞运行 Langevin NVT。自选流程时，替换两个步数字段为 `"stages": [{"ensemble":"nve","steps":2000}]` 或多阶段数组。最后一段用于统计。NVE 能量漂移默认限值 0.01 eV/原子/ps，归一化时长至少 1 ps。续算保留全精度坐标、动量、随机数、压强和温度耦合器状态及能量基准，需沿用原模型、环境和输入。

`trajectory.extxyz` 含从 1 开始的原子编号、周期晶胞、胞内位置和逐步累积的展开坐标 `unwrapped_A`。最小位移按后一个晶胞计算。原子间距使用胞内位置。按分支、阶段和用途拆分轨迹，`thermo.csv` 使用相同的采样时刻。文件清单记录轨迹、热力学表、摘要、检查点和回执的校验值。

## 示踪扩散

从生产段扣除质心漂移，按多时间原点求三维 MSD。拟合起点取三帧、区间的 1% 和指定弹道时长中的最大值，默认终点为区间的 5%。少于 128 帧或 9 个拟合点、整体漂移占主导、偏离扩散标度或斜率不一致时，保留 MSD。估算的不确定度取分块标准误、分块均值偏差和三窗口波动的最大值。

稳定状态还需满足平衡检查、至少 8 个有效独立片段、5 个分块、对数斜率 0.85 至 1.15、R² ≥ 0.98、MSD ≥ 1 Å²、相对不确定度 ≤ 25%。不同种子等权汇总。上述阈值用于判断采样质量，各温度独立报告。

[ASE MD](https://docs.ase-lib.org/ase/md.html) · [NPT unwrapping](https://doi.org/10.1021/acs.jctc.3c00308) · [Diffusion statistics](https://arxiv.org/abs/2003.09193)
