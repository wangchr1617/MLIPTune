# 项目 TOML 配置参考

可以从[周期体系示例](https://github.com/wangchr1617/MLIPTune/blob/main/examples/periodic/project.toml)起步。除非字段明确要求填写集群资源路径，权重和数据清单的相对路径都以 `project.toml` 所在目录为基准。请在首次拟合之前确定好开发集和独立评估集。

## 初始化前检查项目

```sh
mlip-tune check --config project.toml
mlip-tune check --config project.toml --json
mlip-tune doctor --config project.toml
```

`check` 会一次性排查常见配置与输入问题，包括 TOML 语法、必填字段、未知键（附拼写建议）、文件路径、权重与资源摘要、价电子覆盖情况以及数据集之间是否有重叠。它不会新建运行目录，也不会打开外部封存的独立标签。（检查 VASP 路径请在能读取 `POTCAR` 的主机上进行。）若语法错误导致无法解析，先按提示修复后再重跑。

配合脚本使用时，`--json` 会输出包含 `passed` 和 `issues` 的对象，通过返回退出码 `0`，存在问题返回 `2`。`doctor` 负责检查已安装依赖和可用的 DFT 启动程序，两者没有先后顺序。

## 设置项

| 设置项 | 常用值或作用 |
| --- | --- |
| `recipe` | 一般周期体系填 `periodic`；省略时选用氯化物界面方案 |
| `mode` | `real` 或 `replay` |
| `oracle` | `cp2k`（默认）或 `vasp` |
| `inventory`、`label_budget` | 数据清单路径，以及单轮新增标签上限 |
| `model.backend`、`model.device` | `matris` 或 `mace`；设备填 `cpu` 或 CUDA 设备 |
| `model.weights`、`model.sha256` | 预训练检查点路径与 SHA-256 摘要 |
| `sampling.strategy` | `trajectory_pool`、`parallel_md`、`iterative_md`、`phonon` 或方案默认值 |
| `sampling.total_label_budget` | 自适应流程全程允许新增的唯一标签总数 |
| `selection.strategy` | `pca_fps` 或 `committee` |
| `selection.top_k`、`selection.top_fraction` | 在 FPS 前先按分歧从高到低保留指定数量或比例的候选 |
| `selection.focus_elements`、`focus_radius_A` | 周期委员会关注的元素及按最小镜像计算的可选近邻半径 |
| `selection.min_force_std_eV_A` | 可选的委员会力预测分歧绝对下限 |
| `training.profiles` | `readout`、`last_block`、`last_two_blocks`、`full` |
| `training.energy_weight`、`pair_weight`、`stress_weight` | 能量、构型对能量差与应力项的可选权重 |
| `training.l2_reduction`、`l2_strength` | L2-SP 归约方式（默认 `mean`，可选 `sum`）与系数 |
| `training.memory_mode` | `cpu_offload`、`gpu` 或 `checkpoint` |
| `training.loss_normalization` | `none` 或 `gates` |
| `training.loss_type`、`training.huber_delta` | `mse` 或 `huber`（`huber_delta` 须为正） |
| `training.ensemble_seeds`、`training.ensemble_bootstrap` | 各成员随机种子，以及是否按种子有放回重采样 |
| `gates` | 物理验收阈值（开启归一化时也用作损失尺度） |

完整示例与各项方法参数见[采样](sampling.md)、[训练选项](training-engine.md)、[参考计算](reference.md)和[数据准备](prepare.md)。独立评估标签存放在项目外时，参见[导入封存评估数据](prepare.md#register-independent-labels-outside-the-project)。
