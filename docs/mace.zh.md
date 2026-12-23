# MACE 后端

MLIPTune 直接微调原生 MACE `.model` 检查点，并可导出用于 LAMMPS 模拟的文件。建议把原生模型文件、来源、许可、SHA-256 摘要以及目标输出头名称一并归档，方便日后复现。

## 安装与选择输出头

安装带 `mace` 可选依赖的 MLIPTune，并确认后端已注册：

```sh
python -m pip install 'mlip-tune[mace]'
mlip-tune backends
```

该可选依赖要求 `mace-torch>=0.3.16,<0.4`，请确保当前 PyTorch 版本与目标 CPU 或 CUDA 环境匹配。如果模型元数据中只有一个输出头，程序会自动识别；多头模型需要通过 `model.head` 明确指定，且名称区分大小写。例如，[周期模板](https://github.com/wangchr1617/MLIPTune/blob/main/examples/periodic/project.toml)选择了 MACE-MH-1 的 `omat_pbe` 头；如果模型的头名为 `default`，也必须写成小写。较早的无头单输出检查点见[升级说明](python-api.md#从-07-升级)。

初次检查建议先设 `device = "cpu"`。即使权重原本保存在 CUDA 上，在 CPU 加载时 MLIPTune 也会自动将内嵌的 `e3nn` TorchScript 模块映射到 CPU。需要用 GPU 训练时，在初始化前将设备设为 `cuda` 或具体编号（如 `cuda:0`），再到计算节点上确认实际占用情况。

!!! warning "原生检查点安全提示"
    PyTorch 原生 `.model` 文件在加载时可能执行其中的 Python 代码。只应加载来源明确、且已独立核对过 SHA-256 摘要的权重。

## 准备周期硅微调

准备项目前，先按[来源组](source_split.md)分开训练集、开发集和独立评估集。下面示例使用 CP2K 资源目录、`open-labels/` 下已验收的训练与开发标签，以及记录独立评估构型的[外部封存清单](prepare.md#register-independent-labels-outside-the-project)。将 `MODEL` 设为原生权重路径，`HEAD` 设为目标头名：

```sh
mlip-tune prepare --output si --trajectory train.extxyz \
  --development dev.extxyz --evaluation test.extxyz \
  --sealed-evaluation --evaluation-manifest seal.json \
  --reference-labels open-labels --cp2k-assets assets --valence Si=4 \
  --backend mace --weights "$MODEL" --head "$HEAD" --device cpu \
  --profiles readout --epochs 1 --batch-size 2
mlip-tune check --config si/project.toml
mlip-tune doctor --config si/project.toml
```

初始化前请按 `check` 的提示补齐缺失输入。若改用 VASP，将 CP2K 资源参数替换为 [VASP 方案与 POTCAR 设置](reference.md#vasp)。同一项目内务必保持电子能量定义、结构标识和元素顺序一致。

`ef` 任务只拟合能量和力。如果需要同时拟合应力，请为三维周期晶胞提供同一协议下的应力标签，设置正的 `--stress-weight`，并用 `--stress-gate` 指定开发集验收上限；生成配置中应显示 `task = "efs"`。MLIPTune 采用 ASE 的应力约定：拉伸为正，单位 eV/Å³，分量顺序为 `xx yy zz yz xz xy`（详见[损失尺度](training-engine.md#matris-stress-loss)）。

## 选择可训练层

!!! note "两个后端的默认微调策略不同"
    **MACE 默认使用 `full`（全参数微调），而 MatRIS 默认使用 `last_block`。** 冻结输入前请显式写明 `training.profiles`，避免在小数据集上意外放开全部参数。

一次指定多个配置时，每个配置都会从同一个初始检查点出发，便于公平对比：

| MACE 配置 | 放开的训练参数 | 常见适用场景 |
| --- | --- | --- |
| `readout` | 读出层及模型自带的可训练缩放和平移参数 | 样本量较小，希望尽量保留原有表征 |
| `last_block` | 额外放开最后一个相互作用块和乘积块 | 只调读出层后，局域力误差依然偏大 |
| `last_two_blocks` | 再向前放开一组相互作用块和乘积块 | 数据较丰富，且模型至少包含两组块 |
| `full` | 全部模型参数 | 数据覆盖面广，同时有足够的显存和回归测试 |

如果检查点包含两个兼容的输出头，可以启用[多头回放](strategies.md)来兼顾原有任务。设置不同的 `replay_head`、正的 `replay_weight`，并选择能更新共享层的微调配置。训练后分别检查两个头的误差，留意是否出现遗忘；能量差构型对只能在同一头内构造。

## 审核、拟合和评估

预检通过后运行 `mlip-tune init --config si/project.toml --run si-run`。计算资源就绪时，执行 `mlip-tune run --run si-run --execute`，并按[工作流步骤](workflow-guide.md#real-runs)审核计划。在主动学习流程中，先检查选中的构型并收齐缺失的[参考标签](reference.md)；训练前可以用 `mlip-tune training-plan --run si-run` 预览优化器更新次数，这一步不会加载模型。

查看 `train/report.json` 时，除了开发集整体误差，也建议先排查误差最大的几帧，再决定是否放开更多层。只有通过开发集验收的候选模型才会进入独立评分（避免根据最终独立分数反复调参）。在 ASE 中调用模型时，只需给结构挂上 `atoms.calc = run.calculator(device="cpu")`，具体写法见 [Python 接口](python-api.md)。

## 导出与兼容性核查

转换过程在 CPU 上完成。先按 [Run 交接](run-handoffs.md)设置可信来源，再为每种目标接口指定一个尚不存在的输出目录。如果要导出通过验收的候选模型，把 `MODEL` 替换为 `run.checkpoint_path()` 返回的路径，并同步更新校验摘要：

```sh
mlip-tune export-lammps --model "$MODEL" --head "$HEAD" --output libtorch-si \
  --interface libtorch --accelerator cpu --dtype float64
mlip-tune export-lammps --model "$MODEL" --head "$HEAD" --output mliap-si \
  --interface mliap --accelerator kokkos --dtype float64
```

`libtorch` 接口需要编译了 `pair_style mace` 的 LAMMPS。`mliap` 接口在转换时需要 `cuEquivariance`，运行时依赖 Kokkos 交换幽灵原子，请不要设置 `MACE_FORCE_CPU` 或 `MACE_ALLOW_CPU`。导出后请把 `export_manifest.json` 和模型文件放在一起，使用前单独核对导出文件的 SHA-256。

| 已测试组合 | 实测覆盖范围 |
| --- | --- |
| Python 3.12、PyTorch 2.10.0、MACE 0.3.17、e3nn 0.4.4 | 小型测试模型的 CPU 加载与导出回归。该环境下 `cuEquivariance` 0.10.0 通过，0.14.1 未通过导出检查。 |
| MACE-MPA-0 medium 微调势、`default`、float64、单卡 ML-IAP/Kokkos | 两份 Si64 构型的原生与 LAMMPS 单点对照，以及 1 eV 接口轨迹。详见[结果与适用边界](joint.md)。 |
| MACE-MH-1 模板、LibTorch 目标及其他模型/环境组合 | 仅说明支持配置或转换，尚未验证具体引擎运行结果，请在本地重新核对。 |

更换运行环境后，建议重新比对每原子能量、最大力矢量差和应力分量；开展碰撞模拟前，务必单独检查短程排斥行为。
