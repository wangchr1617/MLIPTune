# 周期体系 MD 采样与筛选

`parallel_md` 和 `iterative_md` 均支持固定晶胞的分子动力学。默认使用速度 Verlet 算法进行 NVE 模拟。采样期间需要控温时，选用 Langevin NVT。

```toml
[sampling]
strategy = "iterative_md"
rounds = 2
steps = 100
sample_every = 5
timestep_fs = 1.0
ensemble = "nvt"
temperature_K = 300.0
friction_fs_inv = 0.01
min_distance_A = 0.65
max_force_eV_A = 50.0
max_energy_change_eV_per_atom = 10.0
```

为每条 MD 分支设置 `velocity_seed`。用相同种子和模型启动分支可复现 Langevin 随机噪声。迭代 MD 从已保存的位置、动量和随机数生成器状态继续运行。拟合新势后，下一段轨迹所用的力也会改变。

## 安全检查

每一步在调用势函数前先检查待计算构型，按最小距离限制筛查。力和势能必须为有限值，最大原子受力不得超过 `max_force_eV_A`。能量检查将当前每原子势能与本段起始构型在同一势函数下的每原子势能比较。请根据体系和模拟条件设置限制。

轨迹中止后，会保留此前采集的安全帧和起始构型之后最后一个安全步，即使末帧落在两次定期采样之间也会保留。触发中止的构型不进入候选池。`sample/report.json` 的 `trajectories.<branch>.termination` 记录原因、尝试执行的步和最后安全步。若起始构型就未通过检查，则没有可用的重启状态。

## 主成分分析与最远点采样

周期体系的描述符由元素比例和各无序元素对的近邻距离平滑直方图构成。统计包含 6 Å 内的周期镜像，近邻计数按原子数归一化。整体平移、同时旋转结构与晶胞、重新排列原子或将原子移到等价周期镜像，都不会改变特征。径向分布发生变化时描述符会响应，但具有相同对分布的不同排列可能得到相同描述符。

程序在各分支内将特征标准化，经主成分分析（PCA）投影后，用最远点采样（FPS）为合格帧排序。筛选报告列出描述符及参数。启用模型委员会评分时，力预测分歧阈值决定入围资格。还可利用已有 DFT 残差反馈，根据候选构型与开发帧的接近程度排序。

## 各向同性 NPT 采样 {#isotropic-npt-sampling}

请使用支持应力的 MatRIS 或 MACE 检查点和不含约束的三维周期结构。NPT 使用势函数通过 ASE 返回的应力驱动各向同性 Martyna–Tobias–Klein（MTK）压强调节器，保持晶胞形状不变，允许等比例缩放。

在已设置检查点、参考方案和数据划分的周期项目中加入以下配置。

```toml
[sampling]
strategy = "iterative_md"
ensemble = "npt"
rounds = 2
total_label_budget = 8
workers = 1
steps = 12
sample_every = 3
timestep_fs = 1.0
temperature_K = 300.0
pressure_GPa = 0.0
thermostat_damping_fs = 100.0
barostat_damping_fs = 1000.0
max_abs_pressure_GPa = 50.0
min_volume_ratio = 0.7
max_volume_ratio = 1.4
```

清单中各分支使用不同的 `velocity_seed`。分支可单独指定 `temperature_K`、`steps` 和 `sample_every`。如需从不同体积或应变出发，请提供不同的初始结构。迭代采样默认使用一个工作进程，内存充足时可增大 `workers` 并行运行分支。

各分支轨迹报告逐个记录安全步的时间、温度、体积和含动能贡献的总压强，也记录首个失败步、失败原因和最后安全帧。各轮体积限制始终以该分支的原始晶胞为基准。压强限制针对瞬时压强的绝对值，与目标压强无关。

重启时恢复该分支最后安全步的晶胞、位置、动量、MTK 恒温器和恒压器变量及随机数生成器状态。保持时间步长、目标温度与压强、控温与控压阻尼时间不变。比较重启轨迹时请保持 ASE 版本一致。

## 限制委员会候选池

在 `[selection]` 中设置 `top_k` 或 `top_fraction`，先按委员会力预测分歧对新候选排序，再做 FPS。两项互斥。若还需设绝对下限，可加 `min_force_std_eV_A`。所有候选都低于显式下限时，筛选仍会停止。

在 `[training]` 中同时配置 `ensemble_seeds` 和 `ensemble_bootstrap = true`，为每个成员从合格训练数据中有放回地重采样。种子和训练池固定时，各样本抽取次数可复现。训练及续训记录保留每个成员跨轮次使用的样本身份。

### 让委员会关注局部环境

```toml
[selection]
strategy = "committee"
top_fraction = 0.5
focus_elements = ["Zr"]
focus_radius_A = 3.4
```

用 `focus_elements` 指定评分元素。加上 `focus_radius_A` 后，还会纳入按最小镜像计算、距任一目标原子不超过该半径的所有原子。候选中没有目标元素时会报错。迭代流程尚无已拟合成员时，先用常规 PCA/FPS 选取首批样本。

局部评分用于判断分歧下限和 FPS 前的相对排序。`select/report.json` 中，`committee_scores_eV_A` 记录排序分数，`global_committee_scores_eV_A` 记录整帧最大值，`committee_focus_atom_counts` 记录参与评分的原子数，`committee_ranking_comparison` 记录原始排名重叠情况，以及入选和未入选样本的局部分数中位数。
