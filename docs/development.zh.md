# 开发版预览

以下流程需要 MLIPTune 0.7.0 发行版之后的开发接口。计划交接前请核对已安装的接口。[ASE 示例](force_scan.md)可在 0.7.0 上直接运行。

## 准备 Run 交接

先按[来源划分示例](source_split.md)将同源轨迹保留在同一组。开发版使用 `grouped_split` 分组，通过 `archive_run` 和 `restore_run` 交接。训练前核对来源标识、标签预算和计划。独立评估标签应保留在训练环境外，清单摘要也应单独记录，在接收端核验。

MACE 应力训练需要同协议标签、三维周期晶胞和正的应力权重。按[参考计算](reference.md)核对 ASE 拉伸为正的符号约定、eV/Å³ 单位与 `xx yy zz yz xz xy` 分量顺序。刚导出 LAMMPS 势时，分子动力学和辐照验证标记均为假。需在目标运行环境核验能量、力和应力，并单独验证短程行为。

## 保留旧检查点

部分 0.7 Run 的候选文件与入选轮次文件之间存在硬链接。停止写入，保留原始目录。若开发版支持，先用 `inspect_legacy_run` 核查离线清单，对照独立记录验证来源后，再把审阅过的摘要交给 `migrate_legacy_run`，将副本写入源目录之外的新位置。迁移不会重新开放已完成的评估。

在 macOS 上，先用 `Path(tmp).resolve()` 解析目标父目录，再拼接新目录名。混用 `/var` 和 `/private/var` 时，归档检查可能报 `Unregistered or missing Run files`。重试前核实路径和文件，保留完整性检查。
