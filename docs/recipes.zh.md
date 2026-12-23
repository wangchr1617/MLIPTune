# 体系与计算方案

在项目 TOML 中用 `recipe = "periodic"` 选择内置方案。运行时该选择会写入冻结输入。数据清单每一行的 `recipe` 字段仍用于区分方案内的材料或组分。

`periodic` 适合晶体和薄层结构，需要明确指定各元素的 CP2K 设置。它支持声子与分子动力学（MD）采样，在各分支内对候选构型排序，还可评估同一分支内有序帧之间的能量差。声子采样要求晶胞在 XYZ 三个方向均周期。省略 `recipe` 时采用默认的氯化物界面方案，提供 PLUMED 反应窗口、反应状态检查和位点相关的评分指标。

共用的 `Run` 类负责输入完整性检查、数据划分、作业交接、标签收集、训练和独立验证。CP2K 后端根据声明的 XY 或 XYZ 周期边界生成并核验单点输入。各方案给出物理参数默认值，选择受支持的参考计算流程。

新增方案时，可参考氯化物界面模块，在 [`recipes/__init__.py`](https://github.com/wangchr1617/MLIPTune/blob/main/src/matris_workflow/recipes/__init__.py) 中注册模块，并定义以下接口。

- `name`、`min_label_budget` 和 `require_pairs` 分别指定名称、最低标注预算和是否需要构型对。
- `propose`、`sample_windows` 和 `select` 分别用于制定计划、窗口采样和选择待标注构型。
- `reference_protocol` 和 `reference_input` 定义 DFT 计算方案与输入文件。
- `check_state`、`segments` 和 `force_observables` 用于评分和成对能量计算。
- 可选的 `make_demo` 和 `archived_dataset` 用于生成示例和绘制归档数据。

在清单中通过 `network` 和 `trajectory_group` 标记相关构型。通用划分检查会防止同组数据跨集合。不同方案应保持用户看到的阶段名称和作业报告一致。只有用兼容的真实参考数据完成核验后，才能将新方案标为已验证。
