# 体系与计算方案

在项目 TOML 中填写 `recipe = "periodic"` 即可选择通用周期体系方案，该设置会随运行记录一并固定下来。（数据清单每一行里的 `recipe` 字段含义不同，它用来区分方案内部的材料或组分。）

`periodic` 方案适用于晶体和薄层结构，要求显式写出各元素的 CP2K 设置。它支持声子与分子动力学（MD）采样，会在各分支内为候选构型排序，也能评估同一分支中相邻帧的能量差；其中声子采样要求晶胞在 XYZ 三个方向均满足周期性。如果省略 `recipe`，程序会默认启用氯化物界面方案，提供 PLUMED 反应窗口、反应状态检查和特定位点的评分指标。

所有方案共用 `Run` 类来完成输入检查、数据划分、作业交接、标签回收、训练和独立验证；CP2K 后端负责为指定的 XY 或 XYZ 边界生成并核对单点输入，具体方案则提供物理默认值并选定相应的参考计算协议。

如果要新增方案，可以参考氯化物界面模块，在 [`recipes/__init__.py`](https://github.com/wangchr1617/MLIPTune/blob/main/src/matris_workflow/recipes/__init__.py) 中注册，并实现以下接口：

- `name`、`min_label_budget` 和 `require_pairs`：声明方案名称、最低标注预算及是否需要能量差构型对。
- `propose`、`sample_windows` 和 `select`：负责生成计划、窗口采样与挑选待标注帧。
- `reference_protocol` 和 `reference_input`：定义 DFT 参考协议和输入文件模板。
- `check_state`、`segments` 和 `force_observables`：用于评分与成对能量计算。
- 可选的 `make_demo` 和 `archived_dataset`：用于生成演示项目和绘制归档数据。

数据清单里可用 `network` 和 `trajectory_group` 标记相关构型，通用的划分检查会自动防止同一组数据跨集合泄露。编写新方案时请保持阶段名称和报告格式一致，并用兼容的真实参考数据完成验证后，再标记为已验证。
