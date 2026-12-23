# 项目 TOML 配置参考

可从[周期体系示例](https://github.com/wangchr1617/MLIPTune/blob/main/examples/periodic/project.toml)起步。除非设置项明确要求提供计算环境中的资源路径，模型权重和数据清单的相对路径均以项目文件所在目录为准。首次拟合前固定开发集和独立评估集。

## 初始化前检查项目

```sh
mlip-tune check --config project.toml
mlip-tune check --config project.toml --json
mlip-tune doctor --config project.toml
```

`check` 会汇总配置与输入问题，检查 TOML 语法、必填项、未知键（给出相近拼写）、文件引用、权重及参考资源摘要、元素价电子设置是否齐全，以及不同数据集有无重叠。检查不会创建运行目录，也不会打开外部封存的独立标签。请在能读取指定 POTCAR 的主机上检查 VASP 路径。若语法错误导致 TOML 无法解析，先按提示修正，再重新检查。

自动化脚本可读取检查命令输出的 JSON 对象，其中包含 `passed` 和 `issues`。检查通过时退出码为 0，发现问题时为 2。`doctor` 报告已安装的依赖和可用的参考计算启动程序。这两项检查没有先后要求。

## 设置项

| 设置项 | 常用值或含义 |
| --- | --- |
| `recipe` | `periodic` 用于一般周期体系。省略时使用氯化物界面方案 |
| `mode` | `real` 或 `replay` |
| `oracle` | `cp2k`（默认）或 `vasp` |
| `inventory`、`label_budget` | 数据清单路径和单轮新增标签上限 |
| `model.backend`、`model.device` | `matris` 或 `mace`，设备选 `cpu` 或 CUDA 设备 |
| `model.weights`、`model.sha256` | 预训练检查点及其摘要 |
| `sampling.strategy` | `trajectory_pool`、`parallel_md`、`iterative_md`、`phonon` 或方案默认值 |
| `sampling.total_label_budget` | 自适应流程中允许新增的标签总数，按唯一标签计 |
| `selection.strategy` | `pca_fps` 或 `committee` |
| `selection.top_k`、`selection.top_fraction` | 在最远点采样（FPS）前按分歧从高到低保留指定数量或比例的候选 |
| `selection.focus_elements`、`focus_radius_A` | 周期体系模型委员会关注的元素，以及按最小镜像计算的可选近邻半径 |
| `selection.min_force_std_eV_A` | 可选的委员会力预测分歧绝对下限 |
| `training.profiles` | `readout`、`last_block`、`last_two_blocks`、`full` |
| `training.energy_weight`、`pair_weight`、`stress_weight` | 能量、构型对能量差和应力损失的可选权重 |
| `training.l2_reduction`、`l2_strength` | L2-SP 归约方式和系数，默认取 `mean` |
| `training.memory_mode` | `cpu_offload`、`gpu`、`checkpoint` |
| `training.loss_normalization` | `none` 或 `gates` |
| `training.loss_type`、`training.huber_delta` | `mse` 或 `huber`，Huber 阈值须为正 |
| `training.ensemble_seeds`、`training.ensemble_bootstrap` | 成员各自的随机种子，以及是否按种子重采样 |
| `gates` | 物理验收阈值，也可用作训练目标的尺度 |

完整示例和各方法特有的设置见[采样](sampling.md)、[训练](training-engine.md)、[参考计算方案](reference.md)和[数据准备](prepare.md)。

独立参考值存放在项目外时，参见[导入封存评估数据](prepare.md#register-independent-labels-outside-the-project)。
