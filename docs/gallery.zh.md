# 教程总览

可以从周期硅回放开始，也可以直接选一篇解决你在数据划分、力核对或势函数导出时遇到的问题。每篇教程都自带输入，装好依赖后就能在 CPU 上离线运行；页面同时提供 `.ipynb` 和 `.py` 下载，运行脚本会自动保存高清 PNG 图片。

```sh
python -m pip install mlip-tune matplotlib jupyter
```

如果只运行 `.py` 脚本，可以不装 `jupyter`。下面标注的是依赖装好后在普通笔记本 CPU 上的大致运行时间。

## 跑通第一个项目

### [五分钟跑通离线主动学习回放](replay.md)

`CPU` `无需权重` `Linux / macOS` · 10–30 秒

从两个构型的标注预算出发，跟踪周期硅合成项目中的入选帧，最后在独立的合成评估集上对比模型表现。

- [创建周期硅项目](replay.md#project)
- [查看计划和预算](replay.md#plan)
- [跟踪入选帧](replay.md#selection)
- [读懂训练和验证报告](replay.md#reports)

## 检查数据和计算器

### [让同源轨迹留在同一组](source_split.md)

`CPU` `无需权重` · 5–15 秒

按来源划分 60 个合成帧，看看为什么从同一初始结构出发的两条轨迹必须留在同一组里。

- [追溯初始结构](source_split.md#sources)
- [核对两类来源标识](source_split.md#groups)
- [用颜色标出分组](source_split.md#plot)
- [如果所有帧来自同一批次](source_split.md#batch)

### [用能量变化核对 ASE 返回的力](force_scan.md)

`CPU` `无需权重` · 5–15 秒

在合成硅晶格中微移一个原子，把 ASE 返回的力与能量曲线的负斜率叠在一起对比。

- [移动第二个原子](force_scan.md#scan)
- [在区间中点比较](force_scan.md#difference)
- [叠加两种力的估计](force_scan.md#overlay)

## 判断模型的适用范围

### [压缩 Si₂ 时，排斥力为什么反而变小？](si2.md)

`CPU` `已有数据` · 5–15 秒

重现孤立 Si₂ 排斥力下降 66.3% 的现象，并与通用 ZBL 及公开 DMol97 能量换算的区间平均力作对照。

- [比较端点排斥力](si2.md#endpoints)
- [将能量差换算成区间平均力](si2.md#mean)
- [如何看这两幅图](si2.md#compare)

### [检查 MACE 导出清单并对比两份 Si64 单点结果](export_check.md)

`CPU` `模拟导出` `已有误差记录` · 5–15 秒

先用模拟转换演练 ML-IAP 清单交接，再画两份已有单点对比的误差，区分接口一致性与物理精度。

- [指定导出目标](export_check.md#export)
- [回读清单](export_check.md#manifest)
- [将实测误差除以各自容差](export_check.md#errors)
- [导出误差小意味着什么？](export_check.md#limits)

如果已经备好真实权重和 LAMMPS，可以继续阅读 [MACE 微调](mace.md)和[与 TDEkit 的联合教程](joint.md)。
