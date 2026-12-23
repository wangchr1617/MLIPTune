# 训练选项

每次拟合时，MatRIS 和 MACE 默认会把各训练样本的计算图构建一次并缓存在内存里，同时在每次前向传播时创建新的张量来求力和应力导数。如果主机内存吃紧，可以设 `graph_cache = false`，改为按需重建计算图：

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

- `batch_size`（别名 `grad_accum_steps`）控制每次 Adam 更新前平均多少帧的梯度。逐帧计算能压低显存占用，也天然兼容原子数不同的构型。
- 单帧损失先跑，构型对损失后跑，两组分别分批；每组最后一批按实际样本数求平均。
- `lr_schedule` 默认是 `constant`；设为 `cosine` 后，学习率会从 `lr` 沿余弦曲线逐步衰减到接近零。
- `weight_decay` 设置 Adam 权重衰减。默认值为 `batch_size = 1`、`lr_schedule = "constant"`、`weight_decay = 0`。

运行 `mlip-tune training-plan` 可以提前查看优化器更新次数和样本顺序；训练报告中也会分开记录单帧损失与构型对损失。

## 联合拟合能量与力

默认损失包含力和已提供的构型对能量差。把 `energy_weight` 设为正值可同时拟合单帧每原子能量；设 `pair_weight = 0` 可关闭构型对损失。拟合期间能量偏移量固定不变，目标值为标签能量加上该偏移量（对齐到检查点自身的能量基准）。

- `energy_alignment = "mean"`：取训练帧上初始预测值与参考能量之差的每原子平均值作为统一偏移。
- `energy_alignment = "e0"`：用初始预测值和训练标签为每种元素拟合一个偏移量（eV/原子）。报告会同时给出偏移值和拟合矩阵的数值秩；如果秩小于元素种类数，说明现有组分无法唯一确定各元素取值，建议手动给出偏移量。
- 配合 `energy_alignment = "e0"`，可以用 `energy_e0 = { Si = 75.0 }` 直接赋值（须覆盖训练集中出现的全部元素；示例数字仅演示语法）。

多头回放会按输出头分别拟合偏移量，请保持同一头内的参考方法和能量约定一致。训练后的检查点在推理时仍沿用模型原生能量基准。

## MatRIS 和 MACE 应力损失 {#matris-stress-loss}

对于三维周期晶胞，先在 CP2K 参考计算中开启解析应力，再设置正的应力权重：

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

应力项计算 ASE Voigt 顺序 `xx yy zz yz xz xy`（单位 eV/Å³，拉伸为正）六个分量的均方误差，再乘以 `stress_weight`。参与拟合的所有帧都必须带有同一参考协议下的应力标签。默认权重为 0。

MatRIS 和 MACE 均支持 `supports_stress`。可以设置 `model.task = "efs"` 显式请求应力（导入含应力标签或启用 NPT 时会自动设置）。MACE 在梯度累积期间也会为每次前向传播保留独立的可微应力张量。合成回放不支持应力。详见[周期 VASP 示例](run-handoffs.md)和 [NPT 重启条件](sampling.md#isotropic-npt-sampling)。

要在本地测试真实 MatRIS 应力路径，设置 `MLIPTUNE_MATRIS_WEIGHT` 后运行 `python -m unittest discover -s tests -p test_training_stress.py`。

## 验证缓存前后的一致性

在已安装对应后端的环境中，下面这条测试会对比启用与禁用图缓存时的能量、力和可训练参数梯度，并统计图转换次数：

```sh
MLIPTUNE_MATRIS_WEIGHT=/path/to/model.pth.tar \
MLIPTUNE_MACE_WEIGHT=/path/to/model.model MLIPTUNE_MACE_HEAD=default \
python -m unittest discover -s tests -p test_training_cache_backends.py
```

只需设置你要测试的那个后端对应的环境变量即可。

## CUDA 显存与计时

通过 `training.memory_mode` 选择 PyTorch 自动微分张量的存放方式：

| 策略 | 行为说明 |
| --- | --- |
| `cpu_offload` | 默认策略。在 CUDA 上把保存的张量挪到主机锁页内存，提交作业时请预留充足的主机 RAM。 |
| `gpu` | 将张量留在显存中，适合显存足够装下最大训练帧的情况。 |
| `checkpoint` | 为 MatRIS 开启激活重计算（遇到不支持的操作会直接报错）。 |

`train/report.json` 除了保存选中拟合的 `epoch_history`，也保留了各层配置和委员会成员的完整历史，含进程 RSS、CUDA 已分配/已预留显存峰值、不含写盘的训练时间以及单次更新平均耗时。比较稳态速度时建议看靠后的 epoch，并在新进程中分别启动各模式以保持干净的内存基线。

## 平衡损失项

默认的 `loss_normalization = "none"` 和 `loss_type = "mse"` 计算常规加权均方误差。如果想按物理目标统一衡量残差，可设 `loss_normalization = "gates"`，并在 `[gates]` 里为启用项给出正尺度（`force_eV_A`、`energy_eV_per_atom`、`stress_eV_A3`、`pair_eV`）。能量项按每原子残差计算，构型对仍按独立批处理调度。

将 `loss_type` 设为 `"huber"` 并指定正值 `huber_delta`，可以在零附近保留二次损失、在大误差尾部转为线性损失。开启阈值归一化时，`huber_delta` 是阈值的倍数；否则沿用原始物理单位。

`training-plan` 会打印所选目标、权重和尺度；每轮报告会记录加权后的各项损失及其占单帧目标的比例（未启用项贡献为 0）。

## 混合组分回放中的 L2-SP

```toml
[training]
strategy = "l2_sp"
l2_reduction = "sum"
l2_strength = 0.25
pair_weight = 1.0
loss_normalization = "gates"
```

设可训练标量参数共有 N 个。默认 `l2_reduction = "mean"` 把参数相对初始权重的偏移平方和乘以 `l2_strength / N`；改为 `"sum"` 则直接乘以 `l2_strength`（同一配置下把 `mean` 系数除以 N 即可得到等效的 `sum` 系数）。

报告会记录每轮及最终选中模型的参数均方根偏移。如果某轮总加权损失非零，但启用的 L2-SP 项占比不到 0.0001，`warnings` 中会出现 `l2_sp_contribution_negligible`。建议结合加权占比、参数均方根偏移和留出集误差一起评估，改动可训练层或 `l2_strength` 后记得重新核对两项占比。
