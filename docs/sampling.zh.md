# 周期体系 MD 采样与筛选

`parallel_md` 和 `iterative_md` 都支持固定晶胞的分子动力学模拟。默认采用速度 Verlet NVE 系综；如果采样期间需要控温，可切换到 Langevin NVT：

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

请为每条 MD 分支指定 `velocity_seed`：相同的种子和模型会复现完全一致的 Langevin 随机噪声。迭代 MD 会从上次保存的位置、动量和随机数状态继续推进，并在下一段使用微调后的新势函数。

## 安全检查

每次调用势函数之前，程序会先检查原子间距是否满足 `min_distance_A`；计算后检查能量和力是否为有限值、最大受力是否低于 `max_force_eV_A`，以及每原子势能相对本段起点（同一势函数下）的变化是否超出阈值。请根据具体材料和温度合理调整这些上限。

如果某条轨迹中途触发中止，程序会保留此前采到的安全帧，以及起点之后的最后一个安全步（即使它不在定期采样步上），触发中止的那一帧不会进入候选池。打开 `sample/report.json` 的 `trajectories.<branch>.termination` 即可查看中止原因、尝试步数和最后安全步。若起始构型本身就未通过检查，则不会生成重启状态。

## 主成分分析与最远点采样

周期体系默认用元素比例加上 6 Å 内各无序元素对的近邻距离平滑直方图（按原子数归一化）来描述构型。该描述符对平移、整体旋转、原子重排和周期折回均保持不变，不过对分布完全相同的不同排列仍可能得到相同特征。

程序在每条分支内将特征标准化，经主成分分析（PCA）投影后，再用最远点采样（FPS）为入围帧排序，并将参数记录在 `select/report.json`。启用模型委员会时，由力预测分歧阈值决定哪些帧能入围；此外也可以结合已有 DFT 残差反馈，优先挑选靠近开发集高误差构型的候选。

## 各向同性 NPT 采样 {#isotropic-npt-sampling}

如果使用支持应力的 MatRIS 或 MACE 检查点，且结构为无约束的三维周期晶胞，可以启用由 ASE 应力驱动的各向同性 Martyna–Tobias–Klein（MTK）恒压器来采样体积变化（保持晶胞形状不变，仅整体等比例缩放）。

在已准备好检查点、参考协议和数据划分的周期项目中加入以下配置：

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

清单里的每条分支需设置不同的 `velocity_seed`，也可按分支单独覆盖 `temperature_K`、`steps` 和 `sample_every`；想从不同体积或应变出发，直接提供不同的种子结构即可。迭代采样默认单进程运行，内存充足时可调大 `workers` 并行推进各分支。

轨迹报告会记录每个安全步的时间、温度、体积和总压强（含动能贡献），若中止还会记下首个失败步与原因。各轮体积上下限始终相对于该分支的初始晶胞计算，`max_abs_pressure_GPa` 则限制瞬时压强绝对值，与目标压强无关。

重启时会从最后安全步恢复晶胞、坐标、动量、MTK 恒温/恒压变量和随机数状态。重启前后请保持时间步长、目标温压及阻尼时间一致；如需逐帧对比轨迹，也请保持 ASE 版本相同。

## 限制委员会候选池

在 `[selection]` 下设置 `top_k` 或 `top_fraction`（两者互斥），可以在做 FPS 前先按委员会力预测分歧截留排名靠前的候选。如果还想加一道绝对下限，可以再设 `min_force_std_eV_A`；不过一旦所有候选都低于该下限，筛选就会停止。

在 `[training]` 下同时设置 `ensemble_seeds` 和 `ensemble_bootstrap = true`，可让每个委员各自从合格训练集中有放回地重采样。只要种子和候选池固定，抽取结果即可完全复现，回执也会记录各委员在每一轮实际用到的样本。

### 让委员会关注局部环境

```toml
[selection]
strategy = "committee"
top_fraction = 0.5
focus_elements = ["Zr"]
focus_radius_A = 3.4
```

设置 `focus_elements` 后，委员会只对目标元素原子打分；再加上 `focus_radius_A`，还会把按最小镜像计算、位于目标原子该半径内的邻居一并纳入（候选中缺少目标元素时会报错）。在尚未训练出委员会成员的首轮迭代中，流程会先用常规 PCA/FPS 选出第一批样本。

启用局部聚焦后，分歧下限和 FPS 前排序都以局部评分为准。`select/report.json` 中会分别记录：`committee_scores_eV_A`（局部评分）、`global_committee_scores_eV_A`（整帧最大值）、`committee_focus_atom_counts`（参与评分的原子数）以及 `committee_ranking_comparison`（与全局排名的重叠度及入选/未入选样本的局部分数中位数）。
