# 运行 MLIPTune 工作流

周期晶体从[导入轨迹](prepare.md)开始。按来源隔离训练、开发和独立评估构型，选择 [MACE](mace.md) 或 [MatRIS](matris.md)。审核采样预算后，只为缺失参考值的构型准备计算。按开发集误差选择候选，独立评估只用于最后一次检验。

## 终端与脚本输出

CLI 在终端默认显示便于阅读的摘要，通过管道或重定向输出时默认使用规范化 JSON。可用 `--text`、`--json` 覆盖默认格式，或通过 `--format auto|text|json` 选择。选项可放在命令前后，也适用于嵌套子命令。

```sh
mlip-tune --json status --run run
mlip-tune summary --run run --json
mlip-tune --text run --run run
```

`status` 保留现有脚本使用的阶段和标签字段。`summary` 包含当前轮次、开发与独立评估指标以及警告。工作流等待交接时，按终端 **Next step** 下的命令继续。若缺少外部参考目录等路径，**Next step** 会提示补充。

## 任务编号

已有脚本也可以使用 `matris-workflow`。执行 `mlip-tune backends` 查看支持的后端适配器。

在终端输入 `mlip-tune` 打开菜单。选组查看任务，或直接输入任务及参数。输入 `?` 查看完整菜单，输入 `0` 退出。`mlip-tune tasks` 列出相同目录。脚本中可用 `-task` 或 `--task`，例如 `mlip-tune -task 501 --help`。编号命令与名称命令的选项、输出格式相同。

| 编号 | 命令名称 |
| --- | --- |
| 101 / 102 / 103 / 104 | `doctor` / `init` / `status` / `example` |
| 105 / 106 / 107 / 108 / 109 | `prepare` / `check` / `summary` / `backends` / `run` |
| 201 / 202 / 203 | `diagnose` / `plan propose` / `plan freeze` |
| 301 / 302 | `sample` / `select` |
| 401 / 402 / 403 / 404 | `label prepare` / `label collect` / `label replay` / `label script` |
| 501 / 502 | `training-plan` / `train` |
| 601 | `validate` |
| 701 / 702 / 703 | `plot forces` / `plot pca` / `plot diagnostics` |

以下操作直接使用命令名称。执行前可在命令后加 `--help` 检查输入要求。

| 操作 | 命令 | 指南 |
| --- | --- | --- |
| 按来源划分关联记录 | `grouped-split` | [来源分组](source_split.md) |
| 跨环境交接 Run | `archive-run`、`restore-run`、`stage` | [交接指南](run-handoffs.md) |
| 检查排斥并转换检查点 | `scan-dimers`、`export-lammps`、`validate-irradiation` | [MACE](mace.md) |
| 审核未标注帧 | `quarantine-feedback` | [候选隔离](python-api.md#隔离反冲候选构型) |

部分任务还接收子任务编号和随后的参数值。在子任务编号后加 `--help` 查看选项。

```sh
mlip-tune -task 202 2 3 --run run --output reviewed-plan.json
mlip-tune -task 501 2 2 --profiles readout last_block --run run
```

任务 202 生成提案后，第一条命令写出标注预算为 3 的草案，同时检查方案最低要求与项目预算上限。审核后用任务 203 加 `--file reviewed-plan.json` 冻结计划。任务 401 完成后，第二条命令估算每种可训练层配置训练两轮的工作量。据此调整新运行项目文件中的 `[training]`，估算过程保留当前运行及其设置。

## Python API

在另一个空目录运行这段回放。`run.calculator()` 返回的计算器可挂载到 ASE 结构上。

```python
from mlip_tune import Run, make_example

run = Run.initialize(make_example("demo", recipe="periodic"), "run")
run.diagnose()
run.propose()
run.freeze(run.root / "propose" / "report.json")
run.sample()
run.select()
run.prepare_labels()
results = Run.replay_labels(run.root / "label-pack", "simulated-cp2k")
run.collect(results)
assert run.training_plan()["ready"]
run.train()
calculator = run.calculator()
assert run.validate()["passed"]
```

导入数据、在 ASE 中使用模型和处理异常的方法见 [Python 接口指南](python-api.md)。

## 真实计算 {#real-runs}

氯化物界面可从 [MatRIS 模板](https://github.com/wangchr1617/MLIPTune/blob/main/examples/chloride-electrolyte/project.toml)或 [MACE 模板](https://github.com/wangchr1617/MLIPTune/blob/main/examples/chloride-electrolyte/mace.toml)和[数据清单](https://github.com/wangchr1617/MLIPTune/blob/main/examples/chloride-electrolyte/inventory.json)入手。这两份模板省略 `recipe` 以选择默认的氯化物界面方案。路径相对于项目文件，需自行提供本地模型检查点、CP2K 资源和参考数据。其他体系参见[计算方案](recipes.md)。用 `mlip-tune check --config project.toml` 核对输入和配置，用 `mlip-tune doctor --config project.toml` 检查运行环境。按[已验证的步骤安装 MatRIS](matris.md)，或用 `python -m pip install 'mlip-tune[mace]==0.8.0'` 安装 MACE 依赖。可自动识别 MACE 的唯一输出头。多头检查点须明确指定头名并区分大小写。MACE-MH-1 模板从 `omat_pbe` 头开始。正式使用前，在目标平台核验配置。

- **环境**。若主机需要设置 shell 变量，将 [`.env.example`](https://github.com/wangchr1617/MLIPTune/blob/main/.env.example) 复制为 `.env`，修改后用 `. ./.env` 加载。CLI 从 TOML 读取项目配置，`PLUMED_KERNEL` 等变量由 shell 提供。
- **结构**。每个 EXTXYZ 文件放一个构型，原子具有唯一整数 `atom_id`，采样起始结构还需布尔字段 `mobile`。氯化物界面模板假定体系在 XY 方向周期、电中性且为闭壳层。逐个结构核对参与反应的原子 ID。
- **参考数据**。各标签使用同一[参考方案](reference.md)。验收格式见 `run/labels/<case>/label.json`，包含几何与资源哈希、能量（eV）和力（eV/Å）。周期数据按轨迹或其他独立组划分。氯化物界面体系按水分子网络划分。清单中记录独立标签哈希，标签由评估方保管。
- **执行**。真实运行的 `diagnose`、`sample`、`select`（委员会）、`train` 和 `validate` 需加 `--execute`，Python 中传入 `execute=True`。独立评分还需 `--evaluation-root`。引导式 `run` 会在计划审核、收集参考结果和独立验证时暂停。按提示使用 `--reviewed-plan`、`--results` 或 `--execute` 继续。

周期固体可用 [`mlip-tune prepare`](prepare.md) 将 EXTXYZ 轨迹和已有参考标签转换为项目。格式见[周期体系示例](https://github.com/wangchr1617/MLIPTune/blob/main/examples/periodic/project.toml)。可选择声子位移、一次性并行 MD 或定期更新检查点的多分支 MD。动态委员会与 MACE 多头回放见[策略设置](strategies.md)。

三维 MatRIS 计算可参考[硅应力与 NPT 模板](https://github.com/wangchr1617/MLIPTune/blob/main/examples/periodic/si-stress.toml)，另见[各向同性 NPT 与分支重启](sampling.md#isotropic-npt-sampling)、[应力标签与联合拟合](training-engine.md#matris-stress-loss)和[固定晶胞采样的安全检查](sampling.md)。

### 微调

氯化物界面方案根据开发集上相对于 DFT 的误差制定计划。默认采样器通过 PLUMED 对每个反应窗口做约束势优化。设置 `[sampling].strategy = "trajectory_pool"` 可从预先计算的轨迹分支导入窗口。经过状态检查后，在 PCA 空间内用最远点采样选择待标注帧。如何按力预测分歧筛选、是否纳入历史标签以及如何限制参数漂移，见[策略设置](strategies.md)。

任务 **501** 无需加载模型即可列出帧数、能量对数、缺失标签和更新预算。真实运行的任务 **502** 根据 `[training].profiles` 比较只训练读出层（`readout`）、读出层和最后一个相互作用块（`last_block`）、读出层和最后两个相互作用块（`last_two_blocks`）或全模型（`full`）的效果。各配置共用起始检查点、训练数据、设置和更新顺序。

每个训练轮次都保存检查点并在开发集上评分。对于通过开发与历史回归检查的候选，程序先找出各自相对阈值最大的误差，再选取该值最小的模型。任务 **601** 对其做独立评分。若无候选通过，验证报告标记 `heldout_pending`，独立标签保持未读。

## 交接参考计算

执行 `label prepare --run run` 后，将整个 `run/label-pack/` 复制到计算主机。包中含算例清单、输入、哈希和启动脚本。在复制后的 `label-pack/` 的父目录中，按当地启动方式和资源配置运行算例。

```sh
case_id=$(head -n 1 label-pack/case-list.txt)
sh label-pack/run_case.sh "$case_id" "$PWD/results" mpiexec -n 32 cp2k.psmp
```

批处理系统可用 `mlip-tune label script --bundle run/label-pack --scheduler slurm --output label.slurm` 离线生成脚本。也提供 OpenPBS 与 Torque 模板。CP2K 和 VASP 启动设置见[集群作业](cluster.md)。

回传结果后运行 `mlip-tune label collect --run run --results results`。退出码 3 表示部分标签缺失或失败。只需在新的结果目录重跑这些算例并再次收集，已验收标签会复用。

小周期晶胞可在 `[cp2k]` 用 `kpoints = [6, 6, 6]` 和可选的 `gamma_centered = true` 指定电子积分网格。收集程序对照冻结方案核验日志中的实际网格和截断参数。默认沿用只取 Γ 点的电子结构计算。请针对目标性质做网格收敛测试。声子位移报告另行记录位移（Å）与 CP2K 输入、输出哈希。

VASP 详见[输入与收集检查](reference.md#vasp)。三维周期参考计算可设置 `[cp2k].stress = true` 请求解析应力。程序将 CP2K 压力张量换算为以拉伸为正的 ASE 应力（eV/Å³），并记录符号约定。MatRIS 和 MACE 可用 `[training].stress_weight` 将应力纳入拟合。

| 运行目录内的报告 | 核对内容 |
| --- | --- |
| `label-pack/report.json` | 算例、构型和输入哈希、参考设置 |
| `collection.json` | 已接收和缺失的标签、失败原因 |
| `labels/<case>/receipt.json` | 冻结的参考方案和输入输出摘要 |
| `continuation/report.json` | 自适应 MD 的探索检查、预算与后续决定 |
| `train/report.json` | 更新预算、检查点哈希、开发评分与准入结果 |
| `validate/report.json` | 初始和入选模型的独立评分，启用应力时也包含应力指标 |

## 绘图

绘图命令导出 PNG、PDF、CSV 和 JSON 报告。请在冻结的运行目录之外新建输出目录。

```sh
mlip-tune -task 701 1 --run run --output plots/development
mlip-tune -task 702 1 --run run --output plots/selection
```

| 子任务 | 绘图内容 |
| --- | --- |
| 701 1 / 701 2 | 开发集或训练集上微调前后的力分量 |
| 701 3 | 任务 601 完成评分后，在独立集上做同样比较 |
| 702 1 | 各 PCA 层的候选、选中和复用窗口 |
| 702 2 | 指定单层，下一参数填层名，可在 `select/report.json` 的 `projection` 下查找 |

真实计算的力图（701 1–3）会重新预测，需加 `--execute`。真实独立集绘图还需 `--evaluation-root`。每个 PCA 面板独立确定范围，横纵轴单位长度相同。图中展示前两个主成分，FPS 可使用更多分量。旧版筛选结果需开启新运行来记录投影。多头训练力图分别标注各输出头，并导出各头力分量的平均绝对误差（MAE）。

### 策略诊断

`mlip-tune plot diagnostics` 导出对应策略的 PNG、PDF、CSV 和数据来源报告。CP2K 声子任务交接、并行轨迹比较、迭代 MD 开发误差和多头回放误差见[诊断命令](strategies.md#strategy-diagnostics)。
