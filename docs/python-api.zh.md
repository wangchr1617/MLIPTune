# Python 接口

在 Python 3.11 或更高版本中从 `mlip_tune` 导入。运行真实模型前请安装[后端依赖](workflow-guide.md#real-runs)。内置回放示例使用 ASE 和合成参考数据。

| 公开符号 | 用途 |
| --- | --- |
| `__version__` | 已安装的 MLIPTune 版本 |
| `Run` | 初始化、恢复和检查可追溯的工作流 |
| `make_example(root, *, recipe=None)` | 创建可离线运行的示例，返回项目 TOML 路径 |
| `prepare_project(output, trajectories, **options)` | 导入周期 EXTXYZ 和参考数据，返回产物路径等信息 |
| `check_config(config)` | 返回含 `passed` 和 `issues` 的静态预检报告 |
| `doctor(config)` | 报告运行依赖、后端可用性及参考计算启动程序 |
| `write_scheduler_script(bundle, scheduler, output, **options)` | 为冻结的参考任务包生成 PBS、Torque 或 Slurm 脚本 |
| `available_backends()` | 返回后端名称到能力记录的映射，含 `.profiles` 和 `.supports_stress` |
| `available_oracles()` | 返回受支持的参考计算程序名称 |
| `available_recipes()` | 返回受支持的计算方案名称 |
| `grouped_split(records, **options)` | 按相互关联的来源整组划分数据 |
| `Run.execute_stage(stage, **options)` | 执行一个经评审的交接阶段 |
| `archive_run(run, output, **options)`、`restore_run(bundle, destination, **options)` | 迁移入选或全部检查点并校验 Run 外部回执 |
| `inspect_legacy_run(source)`、`migrate_legacy_run(source, destination, *, trusted_inventory_sha256)` | 核对离线 v0.7 Run，将已核验的候选硬链接复制为独立文件 |
| `TrustPolicy(...).activate()` | 限制计算进程的模型加载与 Run 认证 |
| `export_lammps(model, output, **options)` | 为指定 LAMMPS 运行时转换可信 MACE 权重 |
| `scan_dimers(model, **options)`、`validate_irradiation(export_manifest, **options)` | 计算双原子曲线并核验 MD 与碰撞证据 |

参数与示例见 [Run 交接与 MACE 导出](run-handoffs.md)。

## 导入与训练

从空工作目录开始。下面用周期体系合成数据回放演示如何在计划审核处暂停并继续。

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

使用自己的结构时，分别提供训练、开发和独立评估 EXTXYZ 文件。`trajectories`、`development` 和 `evaluation` 均接收文件名序列。提供开放的参考标签，独立参考数据按[封存评估说明](prepare.md#register-independent-labels-outside-the-project)处理。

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

使用真实权重时，向运行模型的操作传入 `execute=True`。训练前冻结计划并收集已验收的参考值。真实候选模型通过开发验收后，用 `run.validate(evaluation_root="independent-references", execute=True)` 独立评估。封存标签的回放同样需要外部 `evaluation_root`。

## 在 ASE 中使用训练后的检查点

`run.checkpoint_path()` 对照训练记录校验已生成的检查点并返回其 `Path`。`run.calculator()` 返回标准 ASE `Calculator`。两者默认使用 `admitted_only=True`。为诊断未通过验收的检查点，可显式指定 `admitted_only=False`，此时仍会检查完整性。真实模型默认使用项目模型设置中冻结的设备，可用 `run.calculator(device="cpu")` 或可用的 CUDA 设备覆盖。

将计算器挂载到模型支持的化学体系内的 ASE 结构上。下面沿用周期示例，读取已输出的一帧采样构型。

```python
from ase.io import read

checkpoint = run.checkpoint_path()
sample = run.sample()["frames"][0]
atoms = read(run.root / "sample" / sample["geometry"])
atoms.calc = run.calculator()
print(checkpoint, atoms.get_potential_energy(), atoms.get_forces().shape)
```

回放模式提供合成势，供离线测试接口。真实计算器加载选定的权重，供 ASE 后续计算力、弛豫结构或运行分子动力学。短回放只验证软件流程。

## 状态与异常

`run.summary()` 读取核验过的阶段记录，报告已完成阶段、当前轮次、已有的开发与独立评估指标、警告和下一步操作。底层的 `run.status()` 保留现有调用方使用的详细状态格式。

| 异常 | 处理场景 |
| --- | --- |
| `MLIPTuneError` | MLIPTune 工作流异常基类 |
| `ConfigError` | 配置格式错误或项目输入无效 |
| `StageOrderError` | 缺少前置阶段 |
| `IntegrityError` | 冻结记录、产物或摘要未通过核验 |
| `GateNotPassedError` | 检查点未通过准入检查，或多轮流程没有合格的最终候选模型 |

这些类都继承自 `ValueError`。对于项目错误，`check_config()` 会返回结构化问题列表，调用方可以一次性展示。

## 从 0.7 升级

独立科研仍可直接使用 `mlip-tune`、`matris-workflow`、`Run.advance()` 以及本地回放与训练接口，无需平台账号或服务配置。原生检查点在加载时可能执行 Python 代码，只应使用来源可信的模型。导出与双原子扫描始终需要受信目录或外部可信摘要。

### 保留旧 Run 的原始结果

v0.7 训练器将 `train/candidate.*` 硬链接到 `train/candidates/` 下的入选轮次。常规归档拒绝链接。请先停止写入，只读保留自己掌管的原始目录或可信备份，在 Run 外生成清单。不要用这一流程给上传文件授权。

```python
import json
import mlip_tune as mt

inventory = mt.inspect_legacy_run("old-run")
with open("legacy-review.json", "x", encoding="utf-8") as out:
    json.dump(inventory, out, indent=2)
print(inventory["candidate_links"], inventory["inventory_sha256"])
```

用原始科研记录核对链接、文件摘要、入选轮次和回执。历史版本无需预先生成新版清单。清单只标识文件内容，还要独立确认来源。将审核后的 `inventory_sha256` 另存于 Run 外，在第二步输入该值。

```python
import mlip_tune as mt

pin = input("Reviewed inventory SHA-256 ").strip()
run = mt.migrate_legacy_run("old-run", "migrated", trusted_inventory_sha256=pin)
manifest = mt.archive_run(run, "bundle", run_id="local-recovery", checkpoint_policy="all")
print(manifest["stage"], manifest["round"], manifest["test_opened"])
```

目标必须是原目录外的新目录。迁移会再核清单，逐字节复制为独立文件，检查科学记录后发布。锁文件和可再生成的回放暂存结果不随迁移复制。整个过程不加载模型，也不打开外部独立标签。早期轮次经目录复制后，两个普通文件必须同时符合入选轮次和回执。至少保留一对内部候选硬链接时才需迁移。若已全为普通文件，可直接归档。

符号链接、外部硬链接、其他别名和已恢复的交接目录都会被拒绝。跨节点交接请用 `restore_run`，传入外部保存的清单摘要及父归档身份。已完成的独立验证仍为终态。所有副本应共用同一份独立开封记录。

所有多轮归档都会核对相邻两轮的主模型设置。权重路径和摘要随已核验的父轮更新，其余主模型设置保持一致。还会检查继承的训练记录、能量对、几何和标签摘要。自适应预算、反馈和委员会成员仍可按原规则变化。

若 v0.7 在候选未准入后写出 `heldout_pending`，离线归档会严格核对原格式和训练回执。适用范围包括单轮训练，以及完整固定轮数 `iterative_md` 的最后一轮。多轮时请传入整个流程的根目录。每轮都须明确设置 `adaptive = false`，之前各轮必须已准入且未进行独立验证。各轮采样、模型设置、开发集和独立集身份、阈值、继承的检查点及历史标签须相互一致。出现续跑决策、单独提交子轮或提前写入该状态都会被拒绝。

必须是开发判据失败，或能用冻结的诊断记录、评分及阈值复算出保护样本上的退化。归档记为 `finetune`，保留 `stop_reason="development_gate_failed"`、`test_opened=False` 和 `can_continue=False`。仍可读取原状态，不可继续执行其他阶段或在受管进程恢复。遇到未知格式请保留原件，离线查看 JSON 报告，勿改写回执或打开独立标签。`summary()` 和 `status()` 需要可写锁文件。在只读介质上可用 `inspect_legacy_run` 和原始报告核对，也可在经校验的私有副本上查看状态。

迁移时先解析目标父目录的真实路径，再比对清单，兼容 macOS 的 `/var` 与 `/private/var` 别名。上例指定 `all` 保留各个 epoch 的原件。默认 `selected_only` 保留每轮候选和必要的委员会权重，详见[检查点保留与容量](run-handoffs.zh.md#checkpoint-retention-and-capacity)。

### 限制计算进程的权限

受信计算进程可用 `with mt.TrustPolicy(model_root=site, model_sha256=approved_sha).activate():` 包裹完整操作。站点目录须由管理员控制，权重只读。`artifacts` 将批准的绝对路径映射到外部登记的 SHA-256。`manifest_sha256` 固定待恢复的 Run 清单。空策略不授予模型权限。每个并行 MD 子任务只获准读取自己的检查点。

[原有服务环境变量](run-handoffs.zh.md)继续生效，禁止用嵌套策略覆盖。每个计算进程的策略都应来自独立的受信配置。受管进程不能执行本地历史迁移。

### 科学行为变化

- MACE 可从元数据识别唯一输出头，多头需指定大小写完全匹配的名称。只有本地 `ef` 显式指定 `head="Default"`，且元素能、读出层及可选的缩放和平移均能证明是单输出时，才兼容缺少 `heads` 字段的旧模型。`efs`、受管进程、多头回放与导出均不采用这项兼容。
- MatRIS 与 MACE 保留能量和力训练。应力拟合需同协议标签、三维周期晶胞与正的 `stress_weight`。应力按 ASE 拉正约定，以 eV/Å³ 为单位，顺序为 `xx yy zz yz xz xy`。各向同性 NPT 要求模型支持应力。
- 同源关联样本须整组切分，独立标签留在外部。新独立验证报告增加相对基座的 `regressions`。即使绝对指标达标，出现退化仍可被拒绝。迁移保留旧报告及其原有判据，不追认 DFT、MD 或辐照适用性。完整历史标签直接训练和每轮手工评审见 [Run 交接](run-handoffs.zh.md)。

考虑到新增 API 和更严格的科学判据，建议下个版本为 **0.8.0**。当前安装版本保持不变。
