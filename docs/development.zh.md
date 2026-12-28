# 版本说明

## 0.9.0

新增 [SevenNet](sevennet.md) 后端、原生 ASE 模型导出与源码清单校验。运行 `python tools/source_manifest.py > SHA256SUMS` 后，在目标目录用 `sha256sum -c SHA256SUMS` 核对文件。清单摘要由交付方单独提供。

## 0.8.0

MLIPTune 0.8.0 新增了按来源整组划分数据、跨环境交接 Run、MACE 应力拟合、向 LAMMPS 导出已验证模型，以及离线迁移带硬链接的旧版 0.7 检查点。

现在，在纯 CPU 主机上加载 GPU 保存的 MACE 检查点时，程序会自动把内嵌的 `e3nn` TorchScript 模块映射到 CPU；显式 GPU 加载和摘要校验逻辑保持不变。兼容范围和科学检查要求见[升级指南](python-api.md#从-07-升级)。

## 准备 Run 交接

先参考[来源划分示例](source_split.md)，确保同源轨迹落在同一个集合中。MLIPTune 用 `grouped_split` 负责分组，用 `archive_run` 和 `restore_run` 负责跨环境交接。训练前请检查来源标识、标注预算和计划；独立评估标签始终留在训练环境之外，并在接收端用单独渠道记录的清单摘要做校验。

MACE 应力拟合要求同一协议下的应力标签、三维周期晶胞以及正的应力权重。请对照[参考计算](reference.md)确认拉伸为正的 ASE 约定、eV/Å³ 单位以及 `xx yy zz yz xz xy` 分量顺序。刚导出的 LAMMPS 势中，分子动力学和辐照验证标记初始均为 `false`，仍需在目标引擎中核对能量、力和应力，并单独排查短程排斥行为。

## 保留旧检查点

部分 0.7 运行目录中的候选文件与入选轮次文件之间存在硬链接。迁移前请停止写入并保留原目录，先用 `inspect_legacy_run` 生成离线清单，对照原始记录确认无误后，再把审核过的摘要传给 `migrate_legacy_run`，写入原目录之外的新位置。迁移不会重新开放已完成的独立评估。

在 macOS 上，拼接新目录名之前请先用 `Path(tmp).resolve()` 解析父目录真实路径；混用 `/var` 和 `/private/var` 时，归档检查可能会报 `Unregistered or missing Run files`。重试前先检查路径和文件本身，不要关闭完整性校验。
