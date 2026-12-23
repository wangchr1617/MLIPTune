# 运行 MLIPTune 工作流

处理周期晶体时，一般先[导入轨迹](prepare.md)并拆分为训练、开发和独立评估三个集合，再选定 [MACE](mace.md) 或 [MatRIS](matris.md)。审核采样预算后，只为尚缺参考值的构型提交 DFT 计算；最终候选在开发集上挑出，独立集留到最后一次检验。

## 终端与脚本输出

命令行会自动区分使用场景：在终端里直接打印易读摘要，在管道或重定向时输出规范化 JSON。也可以用 `--text`、`--json` 或 `--format auto|text|json` 显式覆盖，选项放在命令前后都生效（嵌套子命令也一样）：

```sh
mlip-tune --json status --run run
mlip-tune summary --run run --json
mlip-tune --text run --run run
```

`status` 保留了既有脚本依赖的阶段和标签字段；`summary` 在此基础上增加当前轮次、开发集和独立集指标以及警告信息。流程暂停等待审核或外部文件时，直接照着终端里 **Next step** 下的提示命令继续即可；若缺少外部参考目录等路径，程序也会在那里提醒你补充。

## 任务编号

已有脚本仍可继续使用 `matris-workflow` 别名。运行 `mlip-tune backends` 可查看当前可用的后端适配器。

在终端直接运行 `mlip-tune` 会进入交互菜单：可以按组浏览，也可以直接输入任务编号和参数（输入 `?` 查看完整菜单，输入 `0` 退出）。`mlip-tune tasks` 会打印同样的清单。脚本中用 `-task` 或 `--task` 调用即可（例如 `mlip-tune -task 501 --help`）；编号命令与具名命令的参数和输出格式完全一致。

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

下面几项新增工具只提供具名命令，执行前加 `--help` 可查看所需参数：

| 操作 | 命令 | 指南 |
| --- | --- | --- |
| 按来源划分关联记录 | `grouped-split` | [来源分组](source_split.md) |
| 跨环境交接 Run | `archive-run`、`restore-run`、`stage` | [交接指南](run-handoffs.md) |
| 检查排斥并导出检查点 | `scan-dimers`、`export-lammps`、`validate-irradiation` | [MACE](mace.md) |
| 隔离未标注反冲帧 | `quarantine-feedback` | [候选隔离](python-api.md#隔离反冲候选构型) |

部分任务还支持在子任务编号后直接传值（在子任务编号后加 `--help` 查看选项）：

```sh
mlip-tune -task 202 2 3 --run run --output reviewed-plan.json
mlip-tune -task 501 2 2 --profiles readout last_block --run run
```

第一条命令在任务 202 生成提案后，另写一份预算为 3 个标签的修订草案（同时检查方案下限与项目上限），审核后传给任务 203 并加上 `--file reviewed-plan.json` 即可冻结。第二条命令在任务 401 完成后，估算各可训练层配置训练两轮的工作量，不会改动当前运行，方便你在新项目中调整 `[training]`。

## Python API

在新建的空目录里，也可以用 Python 跑通整轮合成回放，并直接把计算器挂载到 ASE 结构上：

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

关于数据导入、ASE 推理和异常处理，请参考 [Python 接口指南](python-api.md)。

## 真实计算 {#real-runs}

研究氯化物电解质界面时，可从 [MatRIS 模板](https://github.com/wangchr1617/MLIPTune/blob/main/examples/chloride-electrolyte/project.toml)或 [MACE 模板](https://github.com/wangchr1617/MLIPTune/blob/main/examples/chloride-electrolyte/mace.toml)以及 [inventory.json](https://github.com/wangchr1617/MLIPTune/blob/main/examples/chloride-electrolyte/inventory.json)起步。两份模板都省略了 `recipe`，以选用默认的氯化物界面方案。文件路径相对于项目文件解析，模型检查点、CP2K 资源和参考标签需自行准备；其他体系见[体系与计算方案](recipes.md)。

先运行 `mlip-tune check --config project.toml` 核对输入和配置，再运行 `mlip-tune doctor --config project.toml` 检查运行环境。MatRIS 请按[安装说明](matris.md)配置，MACE 可直接运行 `python -m pip install 'mlip-tune[mace]'`。MACE 会自动识别唯一的输出头；多头模型（如 MACE-MH-1 模板中的 `omat_pbe`）必须写明准确且区分大小写的头名。

- **环境变量：** 若主机需要 `PLUMED_KERNEL` 等 shell 变量，把 [`.env.example`](https://github.com/wangchr1617/MLIPTune/blob/main/.env.example) 复制成 `.env`，修改后执行 `. ./.env`。项目参数则统一写在 TOML 里。
- **结构文件：** 每个 EXTXYZ 文件放一个构型，包含唯一的整数 `atom_id`；采样种子还需布尔字段 `mobile`。氯化物界面模板默认 XY 周期、电中性、闭壳层，请逐帧核对参与反应的原子 ID。
- **参考数据：** 同一项目共用一种[参考方案](reference.md)。已验收标签存于 `run/labels/<case>/label.json`（含构型和资源摘要、能量 eV 和力 eV/Å）。划分数据时，周期体系保持轨迹完整，氯化物界面保持水分子网络完整；独立标签摘要写入清单，原文件留在评估方手中。
- **执行方式：** 真实运行需要在 `diagnose`、`sample`、`select`（委员会）、`train` 和 `validate` 上加 `--execute`（Python 中传 `execute=True`），独立评分还需 `--evaluation-root`。引导式 `run` 会在计划审核、标签回收和独立验证处自动暂停，按提示用 `--reviewed-plan`、`--results` 或 `--execute` 继续即可。

周期固体项目可通过 [`mlip-tune prepare`](prepare.md) 直接从 EXTXYZ 轨迹和已有标签生成（参考[周期模板](https://github.com/wangchr1617/MLIPTune/blob/main/examples/periodic/project.toml)），支持声子位移、并行 MD 和多分支迭代 MD。三维 MatRIS 应力拟合与变胞采样可参考 [si-stress.toml](https://github.com/wangchr1617/MLIPTune/blob/main/examples/periodic/si-stress.toml)，以及[各向同性 NPT 采样](sampling.md#isotropic-npt-sampling)和[应力拟合](training-engine.md#matris-stress-loss)。

### 微调

在氯化物界面方案中，开发集上的 DFT 误差决定采样计划。默认采样器用 PLUMED 对各反应窗口做约束势优化；也可以设 `[sampling].strategy = "trajectory_pool"` 直接导入预先算好的轨迹分支。经状态检查和 PCA/FPS 选出待标注帧后，可在[策略设置](strategies.md)中进一步开启委员会筛选、历史标签回放或权重正则化。

任务 **501** 可以在不加载模型的前提下列出帧数、构型对数、缺失标签和更新预算。真实运行中，任务 **502** 会按 `[training].profiles` 对比 `readout`、`last_block`、`last_two_blocks` 和 `full`；各配置都从同一初始检查点、同一份训练数据和同一更新顺序出发。

每个 epoch 结束后，程序会保存检查点并在开发集上打分。在所有通过开发及回归检查的候选中，挑出相对阈值最差项最小的那个进入任务 **601** 做独立评分。如果没有候选达标，验证报告会标记 `heldout_pending`，独立标签保持未读。

## 交接参考计算

执行 `label prepare --run run` 后，把整个 `run/label-pack/` 目录复制到计算主机。目录内已经打包了算例清单、输入文件、校验摘要和启动脚本。在复制后的 `label-pack/` 的父目录中，按集群启动方式运行算例即可：

```sh
case_id=$(head -n 1 label-pack/case-list.txt)
sh label-pack/run_case.sh "$case_id" "$PWD/results" mpiexec -n 32 cp2k.psmp
```

提交队列作业时，可用 `mlip-tune label script --bundle run/label-pack --scheduler slurm --output label.slurm` 离线生成脚本（也支持 OpenPBS 和 Torque，详见[集群作业](cluster.md)）。把结果传回后执行 `mlip-tune label collect --run run --results results`。如果返回退出码 3，说明有标签缺失或失败；只需在新结果目录里重跑这些算例再收集一次，已验收标签会自动复用。

对于小周期晶胞，可在 `[cp2k]` 中用 `kpoints = [6, 6, 6]` 和可选的 `gamma_centered = true` 指定积分网格，收集程序会对照日志核验实际网格与截断能。（默认值沿用历史 Γ 点设置，正式计算请先做好收敛性测试。）声子位移报告还会额外记录位移幅度（Å）及 CP2K 输入输出摘要。

VASP 流程见[输入与检查](reference.md#vasp)。三维周期 CP2K 计算如需解析应力，设置 `[cp2k].stress = true` 即可；程序会把压力张量换算成 ASE 约定的拉伸为正的应力（eV/Å³），并把符号约定记入回执。配合 MatRIS 或 MACE 的 `[training].stress_weight` 就能把应力纳入训练。

| 运行目录内的报告 | 建议核对的内容 |
| --- | --- |
| `label-pack/report.json` | 算例清单、构型与输入摘要、参考计算设置 |
| `collection.json` | 已接收标签、缺失标签与失败原因 |
| `labels/<case>/receipt.json` | 参考协议及输入输出校验摘要 |
| `continuation/report.json` | 自适应 MD 的探索检查、剩余预算与下一步决策 |
| `train/report.json` | 更新预算、检查点摘要、开发集评分与是否通过验收 |
| `validate/report.json` | 初始和入选模型的独立评分（启用应力时含应力指标） |

## 绘图

绘图命令会同时导出 PNG、PDF、CSV 和 JSON 报告。请把 `--output` 指向冻结运行目录之外的新目录：

```sh
mlip-tune -task 701 1 --run run --output plots/development
mlip-tune -task 702 1 --run run --output plots/selection
```

| 子任务 | 绘图内容 |
| --- | --- |
| 701 1 / 701 2 | 开发集或训练集上微调前后的力分量对比 |
| 701 3 | 任务 601 完成后，在独立集上做同样的对比 |
| 702 1 | 各 PCA 层的候选帧、选中帧和复用帧 |
| 702 2 | 单独绘制某个指定层（层名见 `select/report.json` 中的 `projection`） |

在真实运行中，力对比图（701 1-3）需要重新预测，因此要加 `--execute`（701 3 还需 `--evaluation-root`）。每个 PCA 面板各自确定坐标范围，但横纵轴保持相同单位长度；图上显示前两个主成分，不过 FPS 本身可以使用更多分量。旧版保存的筛选结果需重跑一次才能记录投影信息。多头模型的力图会分开标注各输出头并导出各自的分量 MAE。

### 策略诊断

`mlip-tune plot diagnostics` 可导出对应策略的 PNG、PDF、CSV 和数据来源报告。CP2K 声子谱、并行轨迹对比、迭代 MD 开发误差曲线和多头回放误差见[诊断命令](strategies.md#strategy-diagnostics)。
