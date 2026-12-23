# MACE 后端

微调需要可信的原生 `.model` 检查点。转换后的 LAMMPS 文件用于模拟。请把原生模型、来源、许可、摘要和输出头名称与训练记录一同保存。

## 安装与选择输出头

```sh
python -m pip install 'mlip-tune[mace]==0.8.0'
mlip-tune backends
```

可选依赖要求 `mace-torch>=0.3.16,<0.4`。检查 PyTorch 构建是否支持目标设备。元数据中只有一个头时可自动识别。多头模型应按参考方法指定 `model.head`，名称区分大小写。[周期模板](https://github.com/wangchr1617/MLIPTune/blob/main/examples/periodic/project.toml)为 MACE-MH-1 选择 `omat_pbe`。若模型头名为 `default`，须使用该小写形式。老版本检查点参见[旧单输出模型](python-api.md#从-07-升级)。

先用 `device = "cpu"`。即使权重在 CUDA 上保存，CPU 加载时也会映射内嵌的 e3nn TorchScript 模块。若已分配 GPU，在初始化前选择 `cuda` 或可见设备编号，例如 `cuda:0`，再到目标主机核实设备使用情况。原生检查点加载时可执行代码，请独立核实模型来源和摘要。

## 准备周期硅微调

为训练、开发和独立评估分别提供[独立来源组](source_split.md)。本例需要 CP2K 资源、`open-labels/` 下的合格训练与开发标签，以及独立构型对应的[已核验外部清单](prepare.md#register-independent-labels-outside-the-project)。将 `MODEL` 设为原生文件路径，`HEAD` 设为目标头名。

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

初始化前补齐缺失输入。采用 VASP 时将 CP2K 资源参数换成 [VASP 方案与 POTCAR 设置](reference.md#vasp)。同一项目内核对电子能量定义、结构标识与元素顺序。

`ef` 任务使用能量和力。若要拟合应力，请为三维周期晶胞提供同方案的应力标签，设定正的 `--stress-weight` 并用 `--stress-gate` 指定开发集上限。检查模型设置是否为 `task = "efs"`。应力以拉伸为正，单位 eV/Å³，ASE 分量顺序为 `xx yy zz yz xz xy`。详见[损失尺度](training-engine.md#matris-stress-loss)。

## 选择可训练层

**MACE 默认 `full`，MatRIS 默认 `last_block`。** 冻结输入前请显式设置 `training.profiles`。每种方案都从同一个检查点开始。

| MACE 方案 | 开放的训练参数 | 适合比较的情形 |
| --- | --- | --- |
| `readout` | 读出层及模型已有的可训练缩放和平移参数 | 参考集较小，保留原有表征 |
| `last_block` | 额外开放末尾的相互作用块与乘积块 | 局域力误差持续偏大 |
| `last_two_blocks` | 再开放前一组相互作用块与乘积块 | 模型至少含两组块 |
| `full` | 全部模型参数 | 数据覆盖更广，可检查显存和旧任务精度 |

若有两个兼容的头，可通过[多头回放](strategies.md)保留另一任务的样本。选择不同的 `replay_head`、正的 `replay_weight` 及能更新共享块的方案。分别比较各头误差，评估遗忘风险。只在同一头内构造能量对。

## 审核、拟合和评估

预检通过后执行 `mlip-tune init --config si/project.toml --run si-run`。有计算预算时运行 `mlip-tune run --run si-run --execute`，按[工作流步骤](workflow-guide.md#real-runs)审核。主动学习过程中先核对入选结构并收齐缺失的[参考标签](reference.md)，训练前用 `mlip-tune training-plan --run si-run` 核对更新次数。

在 `train/report.json` 中比较开发集误差与回归上限。增加可训练层之前先看误差最大的构型。仅对通过准入的候选，经单独授权后做独立评分，避免根据该分数调参。使用 ASE 时可参照 [Python 示例](python-api.md)，为模型支持的结构设置 `atoms.calc = run.calculator(device="cpu")`。

## 导出与兼容性核查

在 CPU 上进行转换。先参照 [Run 交接](run-handoffs.md)设置可信来源，为两种接口分别指定尚不存在的输出目录。若要导出已准入的候选，先将 `MODEL` 改为 `run.checkpoint_path()` 返回的已核验路径，并将可信摘要更新为候选摘要。

```sh
mlip-tune export-lammps --model "$MODEL" --head "$HEAD" --output libtorch-si \
  --interface libtorch --accelerator cpu --dtype float64
mlip-tune export-lammps --model "$MODEL" --head "$HEAD" --output mliap-si \
  --interface mliap --accelerator kokkos --dtype float64
```

LibTorch 需要支持 `pair_style mace` 的 LAMMPS 构建。ML-IAP 转换需要 cuEquivariance，运行时使用 Kokkos 交换幽灵原子。请勿设置 `MACE_FORCE_CPU` 和 `MACE_ALLOW_CPU`。将 `export_manifest.json` 与导出物放在一起，另行核实导出物摘要。

| 已记录的组合 | 证据范围 |
| --- | --- |
| Python 3.12、PyTorch 2.10.0、MACE 0.3.17、e3nn 0.4.4 | 小型测试模型的 CPU 加载与导出回归。在该环境下 cuEquivariance 0.10.0 通过，0.14.1 未通过导出检查。 |
| MACE-MPA-0 medium 微调势、`default`、float64、单卡 ML-IAP/Kokkos | 两份 Si64 结构的原生与 LAMMPS 单点对照及 1 eV 接口轨迹。参见[结果与适用边界](joint.md)。 |
| MACE-MH-1 模板、LibTorch 目标及其他模型与运行时组合 | 仅凭配置或转换支持无法确认具体引擎运行结果。需在本地复核。 |

在目标环境重新比较每原子能量、逐原子最大力矢量差和应力分量。开展碰撞模拟前还需单独验证短程排斥。
