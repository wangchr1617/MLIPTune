# Python 接口

在 Python 3.11 或更高版本中从 `mlip_tune` 导入公开接口。运行真实模型前请先安装对应的[后端依赖](workflow-guide.md#real-runs)；内置回放示例只依赖 ASE 和合成数据。

| 公开符号 | 用途 |
| --- | --- |
| `__version__` | 已安装的 MLIPTune 版本号 |
| `Run` | 初始化、恢复和查看可复现的工作流 |
| `make_example(root, *, recipe=None)` | 生成可离线运行的示例项目，返回 TOML 配置路径 |
| `prepare_project(output, trajectories, **options)` | 导入周期 EXTXYZ 和参考标签，返回生成文件路径 |
| `check_config(config)` | 执行静态预检，返回包含 `passed` 和 `issues` 的报告 |
| `doctor(config)` | 检查运行依赖、可用后端和参考计算启动程序 |
| `write_scheduler_script(bundle, scheduler, output, **options)` | 为冻结的任务包生成 PBS、Torque 或 Slurm 脚本 |
| `available_backends()` | 返回后端名称到能力记录的映射（含 `.profiles` 和 `.supports_stress`） |
| `available_oracles()` | 返回支持的参考计算程序名称 |
| `available_recipes()` | 返回内置计算方案名称 |
| `grouped_split(records, **options)` | 将互相关联的记录整组划分，避免跨集合泄露 |
| `Run.execute_stage(stage, **options)` | 执行一个已审核的交接阶段 |
| `archive_run(run, output, **options)`、`restore_run(bundle, destination, **options)` | 打包或恢复 Run（可选保留入选权重或全部权重）并校验回执 |
| `inspect_legacy_run(source)`、`migrate_legacy_run(source, destination, *, trusted_inventory_sha256)` | 检查离线 v0.7 Run，把硬链接候选复制为独立普通文件 |
| `TrustPolicy(...).activate()` | 在计算进程中限制模型加载和 Run 校验范围 |
| `export_lammps(model, output, **options)` | 将可信 MACE 检查点转换为目标 LAMMPS 运行时格式 |
| `export_model(model, output, *, backend, **options)` | 按所选接口导出可信模型并返回文件清单 |
| `check_mlmd(config, *, qualification=None)` | 预检[分子动力学输入](mlmd.md)并核对模型文件摘要，无需加载权重 |
| `run_mlmd(config, output, **options)` | 按温度和随机种子运行或续算分子动力学模拟 |
| `scan_dimers(model, **options)`、`validate_irradiation(export_manifest, **options)` | 扫描双原子排斥曲线，核验 MD 与碰撞证据 |
| `quarantine_feedback(bundle, output, **options)` | 检查反冲候选构型并生成独立的人工复核索引 |
| `irradiation_scope(protocol, **conditions)` | 列出反冲参数超出已核查协议范围的部分 |

完整参数与示例见 [Run 交接与 MACE 导出](run-handoffs.md)。

## 工作流工具接口

在自定义脚本或调度器中集成 MLIPTune 时，可从 `mlip_tune.integration` 导入以下工具函数；作业调度和权限控制由调用方负责。

| 函数 | 约定 |
| --- | --- |
| `geometry(path)`、`geometry_id(atoms)`、`unordered_geometry_id(atoms)` | 读取带稳定整数原子 ID 的单帧 EXTXYZ，计算折回晶胞后的几何 ID 和与原子编号无关的位点 ID。 |
| `source_groups(record)`、`checked_label(...)` | 统一来源分组格式，并核对标签与对应结构是否一致。 |
| `vasp_reference_protocol(settings)`、`parse_vasp_output(xml, atoms, spec, species_order=...)` | 核验周期 VASP PBE 方案，保留指定的元素顺序和电子自由能约定。 |
| `cp2k_reference_protocol(settings, periodic="XYZ")`、`cp2k_deck(atoms, spec, valence=...)`、`parse_cp2k_output(log, atoms, spec, include_protocol=True)` | 冻结 CP2K 设置、复现输入文件，并将解析出的日志参数与请求协议比对。 |
| `mace_runtime()`、`development_predictions(run, report)` | 退出时恢复 MACE 导入状态；在获授权的进程中读取开发集构型和已验证候选的预测函数。 |

所有参考工具都保持单位统一（能量 eV，力 eV/Å，ASE 约定的拉伸为正的应力 eV/Å³，顺序为 `xx yy zz yz xz xy`）。请将不同电子结构协议的标签分开存放；测试未发布版本时核验安装包摘要。

### 隔离反冲候选构型

上游工具（如 TDEkit）可以把一条搜索轨迹导出的候选构型打包成 `feedback.json`（上限 4 MiB）和 `candidates.extxyz`（上限 64 MiB）。MLIPTune 接收时不需要导入上游库：

```sh
mlip-tune quarantine-feedback /path/to/bundle --output review --json
```

传入 `--manifest-sha256` 可核对单独记录的清单摘要；重复传入 `--exclude-sha256` 可按元数据排除需隔离的运行、数据集、轨迹或构型标识（留空则无法检查跨项目重叠）。切勿向此命令传入独立测试集标签。

v1 JSON 清单包含 `kind="recoil_candidates"`、`schema_version=1`、`split="candidate"`、`dataset_sha256` 和 `frames` 列表。几何文件每帧含 2-4096 个原子，置于右手周期晶胞中，只保留元素和笛卡尔坐标（Å）。每帧元数据包括连续的零起始 `frame_index`、原始帧号 `source_frame`、`trajectory_sha256`、`run_sha256`、`potential_sha256`、笛卡尔单位向量 `direction`、`energy_eV`、`time_fs`、`seed`、`min_distance_A`、可为空的 `uncertainty_eV_A` 以及原因 `reason`（`high_energy`、`short_range` 或 `uncertain`，其中 `uncertain` 必须给出有限非负不确定度）。由于这些标注来自上游，筛选前请独立复核。

新目录会保留两份原文件，并写入标记 `status="review_required"` 的 `review.json` 索引。折回晶胞后位点重复的帧会通过 `duplicate_of` 指向首次出现的帧；跨包审阅时请把同一运行、同一轨迹作为一个整体。隔离操作只用于人工复核，不会分配数据集、消耗标注预算或将样本加入训练。（项目准备阶段会拒收完整反馈包，但无法识别已被剥离元数据的单独几何文件。）

### 物理条件覆盖范围

调用 `mlip_tune.irradiation_scope(protocol, composition=..., energies_eV=..., time_step_fs=..., steps=..., temperature_K=..., cell_A=...)` 可将计划中的反冲参数与已核查协议逐项比对（记得传入搜索与验证阶段的全部能量及所有初始温度）：

- `coverage` 对照碰撞网格检查正能量与时间步长。
- `tde_coverage` 额外要求固定晶胞 NVE 系综、元素组成和原子数完全一致、时长与步长落在 MD 窗口内、温度在容差内，且 3 × 3 初始周期晶胞（Å）相匹配。
- `gaps` 列出所有缺失或越界的条件。

如果协议给出了 `protocol.md.cell_A`，对应的 MD 证据也必须包含一致的 `md.cell_A`；双原子盒长不能代替晶体晶胞，缺少晶格矢量的旧协议也无法证明覆盖了完整的 TDE 条件。即使所有参数都满足，`validate_irradiation` 仍会分别把关 MD 与辐照证据；解读阈能前还需检查缺陷分类、模拟时长与晶胞尺寸收敛性、方向采样和统计不确定度。

## 导入与训练

在空目录中运行下面的周期合成回放示例，流程会在计划审核处暂停，方便体验完整的交互步骤：

```python
from mlip_tune import Run, check_config, make_example

config = make_example("demo", recipe="periodic")
preflight = check_config(config)
if not preflight["passed"]:
    raise ValueError(preflight["issues"])

run = Run.initialize(config, "run")
proposal = run.advance()
reviewed = run.advance(reviewed_plan=proposal["proposal"])
assert reviewed["next"] == "review_validation"
assert run.validate()["passed"]

summary = run.summary()
print(summary["stages"])
print(summary["development"]["metrics"])
```

处理真实数据时，向 `trajectories`、`development` 和 `evaluation` 分别传入训练、开发和独立评估 EXTXYZ 文件列表；外部独立标签见[封存评估说明](prepare.md#register-independent-labels-outside-the-project)：

```python
from mlip_tune import prepare_project

project = prepare_project(
    "silicon-project",
    ["training.extxyz"],
    development=["development.extxyz"],
    evaluation=["independent.extxyz"],
    labels="references",
    valence={"Si": 4},
    sealed_evaluation=True,
)
print(project["config"])
```

使用真实权重时，在调用模型的操作上传入 `execute=True`，训练前先冻结计划并收齐已验收的参考标签。候选模型通过开发集检查后，用 `run.validate(evaluation_root="independent-references", execute=True)` 执行独立评估（封存回放同样需要 `evaluation_root`）。

## 在 ASE 中使用训练后的检查点

`run.checkpoint_path()` 对照训练回执校验模型并返回其 `Path`，`run.calculator()` 返回标准 ASE `Calculator`。两者默认 `admitted_only=True`；如果想诊断未通过验收的检查点，可显式传入 `admitted_only=False`（完整性校验仍会照常执行）。真实计算器默认沿用项目配置里的设备，也可用 `run.calculator(device="cpu")` 或可用的 CUDA 设备覆盖。

把计算器挂到模型覆盖化学体系内的 ASE 结构上即可使用（以下衔接上面的周期示例）：

```python
from ase.io import read

checkpoint = run.checkpoint_path()
sample = run.sample()["frames"][0]
atoms = read(run.root / "sample" / sample["geometry"])
atoms.calc = run.calculator()
print(checkpoint, atoms.get_potential_energy(), atoms.get_forces().shape)
```

合成回放提供的是虚拟势，只用来离线测试接口；真实运行则会加载训练好的权重，用于求力、结构弛豫或 MD。

## 状态与异常

`run.summary()` 基于已校验的阶段回执，汇总已完成阶段、当前轮次、开发/独立指标、警告及下一步操作；底层的 `run.status()` 保留既有调用方所需的详细格式。

| 异常 | 触发场景 |
| --- | --- |
| `MLIPTuneError` | MLIPTune 工作流异常基类 |
| `ConfigError` | 配置格式有误或项目输入无效 |
| `StageOrderError` | 尚未完成前置阶段 |
| `IntegrityError` | 冻结回执、产物或摘要未通过校验 |
| `GateNotPassedError` | 检查点未通过开发验收，或多轮流程没有合格候选 |

这五个异常均继承自 `ValueError`；`check_config()` 则返回结构化问题列表，便于一次性展示全部配置错误。

## 从 0.7 升级

`mlip-tune`、`matris-workflow`、`Run.advance()` 以及本地回放和训练接口都可以脱离平台独立使用。原生 PyTorch 检查点加载时可能执行代码，请只使用来源可靠的模型；导出和双原子扫描始终需要可信目录或外部摘要。

### 保留旧 Run 的原始结果

v0.7 训练器会把 `train/candidate.*` 硬链接到 `train/candidates/` 下的入选轮次，常规归档会拒收这类链接。迁移前请停止写入、只读保留原始目录（或使用备份），并把清单写到原目录之外：

```python
import json
import mlip_tune as mt

inventory = mt.inspect_legacy_run("old-run")
with open("legacy-review.json", "x", encoding="utf-8") as out:
    json.dump(inventory, out, indent=2)
print(inventory["candidate_links"], inventory["inventory_sha256"])
```

对照原始科研记录核对链接、文件摘要、入选轮次和回执（清单只标识字节内容，来源需自行确认）。将审核过的 `inventory_sha256` 记在 Run 外，在第二步传入：

```python
import mlip_tune as mt

pin = input("Reviewed inventory SHA-256 ").strip()
run = mt.migrate_legacy_run("old-run", "migrated", trusted_inventory_sha256=pin)
manifest = mt.archive_run(run, "bundle", run_id="local-recovery", checkpoint_policy="all")
print(manifest["stage"], manifest["round"], manifest["test_opened"])
```

目标目录必须是原目录外的新目录。迁移会重核清单，把硬链接复制为内容一致的独立普通文件，跳过锁文件和可再生成的回放暂存文件，并在不加载模型、不打开外部评估标签的前提下验证科研记录。

需要注意以下边界规则：

- 目录内至少应存在一对内部候选硬链接（早期复制的轮次可能已是两个匹配回执的普通文件）；若已全部是普通文件，可直接走常规归档。
- 符号链接、外部硬链接、其他别名和已恢复的交接目录都会被拒收；跨节点转移过的 Run 请用 `restore_run` 并提供外部清单摘要。
- 已完成的独立评估保持终态，所有副本应共用同一份开封记录。
- 多轮归档会检查相邻轮次的主模型设置（权重路径与摘要随父轮更新，其余保持一致），以及继承的训练记录、能量对、构型和标签摘要。
- 若 v0.7 在候选被拒后写入了 `heldout_pending`（适用于单轮拟合或各轮均显式设置 `adaptive = false` 的固定轮数 `iterative_md` 末轮），归档器会核对原状态与回执谱系，将其归档为 `finetune` 阶段，并保留 `stop_reason="development_gate_failed"`、`test_opened=False` 和 `can_continue=False`。
- `summary()` 和 `status()` 需要可写锁文件；在只读介质上，请使用 `inspect_legacy_run` 查看原始报告，或先做一份校验过的私有副本。

迁移时先解析目标父目录真实路径，兼容 macOS 的 `/var` 与 `/private/var` 别名。上例用 `checkpoint_policy="all"` 保留全部 epoch 文件；默认 `selected_only` 仅保留每轮候选和必要委员会权重（详见[检查点保留与容量](run-handoffs.zh.md#checkpoint-retention-and-capacity)）。

### 限制计算进程的权限

在自动化工作进程中，可用 `with mt.TrustPolicy(model_root=site, model_sha256=approved_sha).activate():` 包裹整个流程。站点目录须由管理员控制且模型只读；`artifacts` 将批准的绝对路径映射到外部摘要，`manifest_sha256` 固定待恢复的 Run 清单，空策略不授予任何模型权限。并行 MD 子任务只获准读取自己的检查点。[原有服务环境变量](run-handoffs.zh.md)继续生效，不能被嵌套策略覆盖；受限进程内禁用了本地历史迁移。

### 科学行为变化

- MACE 会从元数据自动识别唯一输出头，多头模型必须给出大小写完全匹配的名称。仅本地 `ef` 拟合在显式指定 `head="Default"`、且能确认是单输出时，兼容无 `heads` 字段的旧模型（不适用于 `efs`、受管进程、多头回放和导出）。
- 应力拟合要求同协议标签、三维周期晶胞和正的 `stress_weight`，统一采用 ASE 拉伸为正的约定（`xx yy zz yz xz xy`，eV/Å³）；各向同性 NPT 要求模型支持应力。
- 同源关联样本须整组切分，独立标签留在外部。新的独立验证报告新增相对基座的 `regressions` 指标，即使绝对误差达标，出现退化仍可能被拒。迁移只保留原报告和原判据，不追认新的 DFT、MD 或辐照资格。

CPU 加载修复与交接检查步骤见 [0.8.0 版本说明](development.md)。
