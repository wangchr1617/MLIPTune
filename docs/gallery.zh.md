# 教程总览

可以从周期硅项目开始，也可以直接挑选与你的数据或势函数有关的问题。每篇都能下载 Notebook 和 Python 脚本。安装好 `mlip-tune` 后，按顺序离线运行即可。下方时间包含阅读输出的时间，不含安装环境。

## 跑通第一个项目

### [五分钟跑通离线主动学习回放](replay.md)

`CPU` `无需权重` `Linux / macOS` · 约 5 分钟

从两个构型的标注预算出发，跟踪周期硅合成项目中的入选帧，再到独立评估集上比较模型。

[创建项目](replay.md#project) · [计划和预算](replay.md#plan) · [跟踪入选帧](replay.md#selection) · [解读报告](replay.md#reports)

## 检查数据和计算器

### [让同源轨迹留在同一组](source_split.md)

`CPU` `无需权重` · 约 3 分钟

把 60 个合成帧按来源划分，看看为什么从同一结构出发的两条轨迹要留在同一组里。

[追溯初态](source_split.md#sources) · [核对分组](source_split.md#groups) · [绘制分组图](source_split.md#plot) · [共享同一批次](source_split.md#batch)

### [用能量变化核对 ASE 返回的力](force_scan.md)

`CPU` `无需权重` · 约 3 分钟

在合成硅晶格中微移一个原子，把 ASE 返回的力与能量曲线的负斜率放在一起对比。

[移动原子](force_scan.md#scan) · [有限差分](force_scan.md#difference) · [叠加曲线](force_scan.md#overlay)

## 判断模型的适用范围

### [压缩 Si₂ 时，排斥力为什么反而变小？](si2.md)

`CPU` `已有数据` · 约 4 分钟

重现 Si₂ 排斥力下降 66.3% 的现象，再与通用 ZBL 和公开 DMol97 能量换算的区间平均力作对照。

[端点排斥力](si2.md#endpoints) · [区间平均力](si2.md#mean) · [读懂两幅图](si2.md#compare)

### [检查 MACE 导出清单并对比两份 Si64 单点结果](export_check.md)

`CPU` `模拟导出` `已有误差记录` · 约 5 分钟

先检查 ML-IAP 导出清单，再用两份单点记录理解接口一致性与物理精度的区别。

[导出目标](export_check.md#export) · [回读清单](export_check.md#manifest) · [归一化误差](export_check.md#errors) · [解读容差](export_check.md#limits)

如果已经备好实际权重和 LAMMPS，可以继续阅读 [MACE 微调](mace.md)和[与 TDEkit 的联合教程](joint.md)。
