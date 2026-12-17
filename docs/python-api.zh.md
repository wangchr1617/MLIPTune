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
