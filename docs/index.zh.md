# MLIPTune

在参考计算预算有限时，如何挑选值得标注的构型并微调预训练原子间势？MLIPTune 负责筛选结构、核验 CP2K 或 VASP 标签、训练 MatRIS 或 MACE，再用独立数据评估通过开发验收的检查点。

[MACE](mace.md)  [MatRIS](matris.md)  [示例集](gallery.md)  [Python 接口](python-api.md)
{ .paths }

## 移动一个原子，核对能量与力

[![移动一个原子，核对能量与力](examples/force_scan.png){ .plot }](force_scan.md)

合成回放中，空心点表示能量曲线的负斜率。 [运行 ASE 示例](force_scan.md)
{ .caption }

## 安装

需要 Python 3.11 或更高版本。以下命令安装本手册对应的版本。

```sh
python -m pip install mlip-tune==0.8.0
```

若已获取源码，在仓库根目录执行 `python -m pip install .`。离线机器需提前备好软件包及依赖的 wheel，版本可参考[已测试的 Python 3.12 环境](https://github.com/wangchr1617/MLIPTune/blob/main/requirements-replay.txt)。

## 离线跑通第一轮

在 POSIX 系统的空目录中创建周期硅合成示例。这个流程无需 GPU、模型权重、PLUMED 或外部电子结构计算程序。

```sh
mlip-tune --version
mlip-tune example demo --recipe periodic
mlip-tune check --config demo/project.toml
mlip-tune init --config demo/project.toml --run run
mlip-tune run --run run --text
```

查看 `run/propose/report.json`。如果接受本例的原始计划，继续执行以下命令。

```sh
mlip-tune run --run run --reviewed-plan run/propose/report.json
mlip-tune validate --run run
mlip-tune summary --run run --text
```

检查训练报告中的 `admitted: true`，以及验证报告中的 `passed: true` 和 `evaluation_kind: "synthetic_replay"`。这些结果表明软件流程已跑通。模型的物理精度还需用独立参考数据评估。

## 换成自己的数据

1. 选择[计算方案](recipes.md)，[导入轨迹](prepare.md)，检查[项目 TOML](project-config.md)。
2. 按[工作流指南](workflow-guide.md)审核计划，选择[采样方法](sampling.md)和[微调策略](strategies.md)。
3. 设置[参考计算](reference.md)，将冻结的输入交给[集群](cluster.md)。
4. 安装 [MACE](mace.md) 或 [MatRIS](matris.md)，选择[损失与内存设置](training-engine.md)，再用 [Python 接口](python-api.md)将已核验的检查点接入 ASE。
5. 将 MACE 势用于反冲研究前，检查[短程排斥及 LAMMPS 接口](joint.md)。

## 0.8.0 版本说明

安装 0.8.0 源码或 wheel 后，运行 `mlip-tune --version` 确认版本为 `0.8.0`。参阅[版本说明](development.md)和 [Run 交接指南](run-handoffs.md)，了解 MACE 应力训练、封存评估与 LAMMPS 导出。旧检查点存在硬链接时，先看[离线迁移](python-api.md#从-07-升级)。
