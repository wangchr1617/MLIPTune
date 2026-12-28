# MLIPTune

当参考 DFT 计算预算有限时，如何挑出最值得标注的构型来微调预训练原子间势？MLIPTune 负责筛选结构、校验 CP2K 或 VASP 标签、训练 **MACE**、**SevenNet** 或 **MatRIS**，再在独立数据上评估选出的检查点。

[MACE](mace.md)  [SevenNet](sevennet.md)  [MatRIS](matris.md)  [教程](gallery.md)  [Python 接口](python-api.md)
{ .paths }

## 移动一个原子，核对能量与力

[![移动一个原子，核对能量与力](examples/force_scan.png){ .plot }](force_scan.md)

在这组合成回放中，空心点表示由能量曲线计算的负斜率，用来与 ASE 返回的力做对照。[运行 ASE 示例](force_scan.md)
{ .caption }

## 安装

核心包需要 Python 3.11 或更高版本。本手册对应 0.9.0。

```sh
python -m pip install mlip-tune
```

若使用本地源码，在仓库根目录运行 `python -m pip install .`。离线环境需提前准备本包和依赖的 wheel，可参考[已测试的 Python 3.12 依赖清单](https://github.com/wangchr1617/MLIPTune/blob/main/requirements-replay.txt)。

## 离线跑通第一轮

在 Linux 或 macOS 的空目录中生成一个周期硅合成项目。整个流程无需 GPU、模型权重、PLUMED 或外部 DFT 软件。

```sh
mlip-tune --version
mlip-tune example demo --recipe periodic
mlip-tune check --config demo/project.toml
mlip-tune init --config demo/project.toml --run run
mlip-tune run --run run --text
```

查看 `run/propose/report.json`。如果直接接受这份示例计划，继续执行以下命令即可完成整轮流程：

```sh
mlip-tune run --run run --reviewed-plan run/propose/report.json
mlip-tune validate --run run
mlip-tune summary --run run --text
```

如果训练报告显示 `admitted: true`，验证报告显示 `passed: true` 且 `evaluation_kind: "synthetic_replay"`，说明工作流各阶段已经顺利连通。模型的真实物理精度仍需用独立参考数据评估。

## 换成自己的数据

1. 选择[计算方案](recipes.md)，[导入轨迹](prepare.md)，并检查[项目 TOML 配置](project-config.md)。
2. 按[工作流指南](workflow-guide.md)审核计划，选择[采样方法](sampling.md)和[微调策略](strategies.md)。
3. 确定 [CP2K 或 VASP 参考计算设置](reference.md)，把生成好的任务包送到[集群](cluster.md)计算。
4. 安装 [MACE](mace.md)、[SevenNet](sevennet.md) 或 [MatRIS](matris.md)，调整[损失与显存选项](training-engine.md)，再通过 [Python 接口](python-api.md)将训练好的检查点接入 ASE。
5. 如果打算把 MACE 势用于碰撞或反冲模拟，先看[短程排斥检查与 LAMMPS 交接教程](joint.md)。

## 版本说明

0.9.0 新增 [SevenNet 微调与导出](sevennet.md)。

0.8.0 新增了 MACE 应力拟合、按来源整组划分、跨环境 Run 交接和 LAMMPS 导出。详见[版本说明](development.md)和 [Run 交接指南](run-handoffs.md)。若旧版 0.7 运行目录中的检查点包含硬链接，请先阅读[离线迁移指南](python-api.md#从-07-升级)。
