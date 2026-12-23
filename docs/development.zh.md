# 0.8.0 版本说明

MLIPTune 0.8.0 支持按来源分组、跨环境交接 Run、拟合 MACE 应力、向 LAMMPS 导出已核验的模型，以及离线迁移带硬链接的旧检查点。

在无 GPU 的主机上加载 GPU 保存的 MACE 检查点时，MLIPTune 会将内嵌的 e3nn TorchScript 模块映射到 CPU。显式 GPU 加载和检查点校验保持不变。兼容范围与科学判据见[升级指南](python-api.md#从-07-升级)。

## 准备 Run 交接

先按[来源划分示例](source_split.md)将同源轨迹保留在同一组。MLIPTune 使用 `grouped_split` 分组，通过 `archive_run` 和 `restore_run` 交接。训练前核对来源标识、标签预算和计划。独立评估标签应保留在训练环境外，清单摘要也应单独记录，在接收端核验。

MACE 应力训练需要同协议标签、三维周期晶胞和正的应力权重。按[参考计算](reference.md)核对 ASE 拉伸为正的符号约定、eV/Å³ 单位与 `xx yy zz yz xz xy` 分量顺序。刚导出 LAMMPS 势时，分子动力学和辐照验证标记均为假。需在目标运行环境核验能量、力和应力，并单独验证短程行为。

## 保留旧检查点

部分 0.7 Run 的候选文件与入选轮次文件之间存在硬链接。停止写入，保留原始目录。先用 `inspect_legacy_run` 核查离线清单，对照独立记录验证来源后，再把审阅过的摘要交给 `migrate_legacy_run`，将副本写入源目录之外的新位置。迁移不会重新开放已完成的评估。

在 macOS 上，先用 `Path(tmp).resolve()` 解析目标父目录，再拼接新目录名。混用 `/var` 和 `/private/var` 时，归档检查可能报 `Unregistered or missing Run files`。重试前核实路径和文件，保留完整性检查。
