# 训练选项

每次拟合时，MatRIS 和 MACE 默认只构建一次各训练样本的图并缓存在内存中。每次前向传播使用新的张量，以便对能量求导得到力和应力。设置 `graph_cache = false` 后按需重建图，可减少内存占用。

```toml
[training]
profiles = ["last_block"]
epochs = 4
lr = 5e-6
batch_size = 4
lr_schedule = "cosine"
weight_decay = 1e-6
energy_weight = 0.1
energy_alignment = "mean"
pair_weight = 0.1
```

## 批大小与学习率

- `batch_size` 指定每次 Adam 更新前对多少帧的梯度求平均，别名为 `grad_accum_steps`。逐帧计算可控制内存占用，并兼容不同的原子数。
- 先处理单帧损失，再处理构型对损失，两组独立分批。各组最后一批均按实际样本数平均梯度。
- 默认学习率策略为 `constant`。选择 `cosine` 时，学习率从 `lr` 开始，随计划的 Adam 更新逐步衰减至接近零。
- `weight_decay` 设置 Adam 权重衰减。默认每个样本更新一次，学习率恒定，权重衰减为零。

`training-plan` 列出优化器更新次数与样本顺序。训练报告分别记录单帧和构型对的均方损失。

## 联合拟合能量与力

默认损失包括力和已提供的构型对相对能量。将 `energy_weight` 设为正值，还可拟合各标注帧的每原子能量。设 `pair_weight = 0` 可关闭构型对损失。选定的能量偏移量在拟合期间固定。标签能量加上偏移量即为检查点能量基准下的目标值。

- `energy_alignment = "mean"` 取训练帧上初始检查点预测值与参考值之差的每原子平均值。
- `energy_alignment = "e0"` 为每种元素拟合一个偏移量（eV/原子），输入为初始检查点预测和训练标签。报告给出偏移量及拟合的数值秩。若秩小于元素种类数，说明已有组分只能约束偏移量的某些组合。需要独立确定各元素取值时，请直接提供偏移量。
- 使用 `energy_alignment = "e0"` 时，可用 `energy_e0 = { Si = 75.0 }` 直接赋值，必须覆盖训练帧中的所有元素。示例数值仅展示语法，请按自己的参考能量和检查点确定取值。

多头回放为每个输出头单独拟合偏移量。同一头内应保持参考方法和能量约定一致。最终报告记录偏移量及各轮能量损失，检查点在推理时沿用模型自身的能量基准。

## MatRIS 和 MACE 应力损失 {#matris-stress-loss}

三维周期晶胞可在 CP2K 参考计算中启用解析应力，并设置正的应力权重。

```toml
[cp2k]
stress = true

[training]
energy_weight = 0.1
energy_alignment = "mean"
stress_weight = 50.0
pair_weight = 0.0

[gates]
stress_eV_A3 = 0.01
```

损失覆盖 ASE Voigt 顺序 `xx yy zz yz xz xy` 的六个分量，单位为 eV/Å³，拉伸为正。应力项等于六个分量的均方误差乘以所设权重，每轮记录加权值。参与拟合的所有帧都需具有同一参考方案下的应力标签。默认应力权重为零。

MatRIS 和 MACE 都支持 `supports_stress`。可用 `model.task = "efs"` 显式请求应力。导入含应力的标签或启用 NPT 时会自动设置该任务。MACE 训练保留可求导的应力张量，梯度累积时每次前向传播都使用独立的图张量。合成回放拒绝应力计算。另见[周期 VASP 示例](run-handoffs.md)和 [NPT 重启条件](sampling.md#isotropic-npt-sampling)。

要在已配置的环境中检查真实 MatRIS 路径，将 `MLIPTUNE_MATRIS_WEIGHT` 指向可信权重，再运行 `python -m unittest discover -s tests -p test_training_stress.py`。

## 验证缓存前后的一致性

请使用可信的本地模型及对应后端。测试比较多次前向传播得到的能量、力和可训练参数的梯度，并统计启用和禁用缓存时的图转换次数。

```sh
MLIPTUNE_MATRIS_WEIGHT=/path/to/model.pth.tar \
MLIPTUNE_MACE_WEIGHT=/path/to/model.model MLIPTUNE_MACE_HEAD=default \
python -m unittest discover -s tests -p test_training_cache_backends.py
```

请分别为要测试的后端设置检查点变量。

## CUDA 显存与计时

通过 `training.memory_mode` 选择下列策略。

| 策略 | 行为 |
| --- | --- |
| `cpu_offload` | 默认策略。在 CUDA 上将自动微分保存的张量移到主机锁页内存。申请批处理资源时需预留足够的主机内存。 |
| `gpu` | 将保存的张量留在 CUDA 设备上。适合显存能容纳最大训练帧的情况。 |
| `checkpoint` | 为 MatRIS 启用激活重计算。后端遇到不支持的检查点操作时会报错。 |

`train/report.json` 包含选中拟合的 `epoch_history` 及各层配置和委员会的完整历史。每轮记录采样得到的进程常驻内存（RSS）、适用时的 CUDA 已分配和已预留显存峰值、不含检查点写入的训练时间，以及每次优化器更新的平均耗时。比较稳定运行性能时选用靠后的轮次。各模式用新进程启动，保证主机内存基线可比。

## 平衡损失项

默认 `loss_normalization = "none"` 和 `loss_type = "mse"` 沿用加权均方误差。若要按物理目标衡量残差，设置 `loss_normalization = "gates"`，并在 `[gates]` 中为启用项提供正尺度。对应键为 `force_eV_A`、`energy_eV_per_atom`、`stress_eV_A3` 和 `pair_eV`。能量损失使用每原子残差，构型对损失仍单独安排更新。

设置 `loss_type = "huber"` 和正值 `huber_delta` 可在零附近使用二次损失、在尾部使用线性损失。按阈值归一化时，delta 表示阈值的倍数。直接使用原始残差时，delta 沿用各项输入单位。

`training-plan` 列出所选目标、权重与尺度。每轮报告加权后的各项损失及其在单帧目标中的占比。未启用项对该目标的贡献为零。

## 混合组分回放中的 L2-SP

```toml
[training]
strategy = "l2_sp"
l2_reduction = "sum"
l2_strength = 0.25
pair_weight = 1.0
loss_normalization = "gates"
```

设可训练标量参数共有 N 个。默认 `l2_reduction = "mean"` 将参数相对初始检查点的偏移平方和乘以 `l2_strength / N`。采用 `"sum"` 时乘以 `l2_strength`。在相同可训练层配置下，将均值模式的系数除以 N 即得等效的求和模式系数。

报告记录各轮及入选检查点的参数均方根偏移。若某轮加权总损失非零，且已启用的 L2-SP 项占比低于 0.0001，`warnings` 中会出现 `l2_sp_contribution_negligible`。应结合加权占比、参数均方根偏移和留出集能量误差判断效果。对照开发集与固定回归集，用 `pair_weight` 平衡力和同组分能量差。修改可训练层或 `l2_strength` 后，重新检查两项占比。上面的数值可作为在开放数据集上校准的起点。
