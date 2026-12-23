# 策略设置

在项目 TOML 中指定候选来源、选帧方法和训练策略。无论怎样组合，氯化物界面方案都会执行反应状态、几何结构和数据划分检查。

| 决策 | 设置 |
| --- | --- |
| 候选来源 | `plumed` 生成带约束势的窗口。`trajectory_pool` 从清单所列的轨迹分支导入窗口。 |
| 选帧 | `pca_fps` 选择具有多样性的窗口。`committee` 先按力预测分歧筛选，再对入围窗口做 FPS。 |
| 训练 | `target_only` 拟合选中帧及其构成能量对所需的锚点。`replay` 还在同一模型头上训练清单中兼容的历史标签。`l2_sp` 在回放基础上惩罚参数相对初始权重的偏移。 |
| 可训练层 | 在 `[training].profiles` 中选择 `readout`、`last_block`、`last_two_blocks` 或 `full`。 |

## 模型委员会示例

提供彼此不同且可信的检查点及其 SHA-256。各成员训练时的参考目标应可比。消耗参考计算预算前，先在开发集构型上校准力预测分歧阈值。下方数值仅供示范。

```toml
[selection]
strategy = "committee"
min_force_std_eV_A = 0.20

[[selection.members]]
backend = "mace"
head = "omat_pbe"
weights = "assets/member-a.model"
sha256 = "REPLACE"

[[selection.members]]
backend = "mace"
head = "omat_pbe"
weights = "assets/member-b.model"
sha256 = "REPLACE"
```

氯化物界面方案对每个核心原子计算委员会力矢量的标准差，取其中最大值作为分数。分数写入 `select/report.json`。若入围分支无法满足方案的标注要求，筛选将停止。

## 相对初始权重的正则化

将下列设置合并到已有训练表。默认正则项为可训练参数相对初始权重的均方偏移乘以 `l2_strength`。

```toml
[training]
strategy = "l2_sp"
l2_strength = 0.01
profiles = ["last_block"]
```

比较策略时保持开发集划分和参考标注预算一致。正式使用前，对通过准入检查的检查点做独立验证。

## 声子采样

在[周期体系示例](https://github.com/wangchr1617/MLIPTune/blob/main/examples/periodic/project.toml)中使用已弛豫的 XYZ 周期晶胞。若目标畸变需要超胞，请提供相应超胞。采样器根据初始模型预测的力，用有限差分构建 Hessian 矩阵，投影去除刚性平移，再按本征值排列剩余 Γ 点振动模式。编号从 0 开始，保留负本征值。每个入选模式用到参考构型及正负两个方向的位移构型。最大原子位移为 `amplitude_A`。首个完整模式至少预留三个新参考标签的预算。

```toml
[sampling]
strategy = "phonon"
mode_indices = [0, 1]
difference_step_A = 0.01
amplitude_A = 0.05
```

起始构型的残余力及各模式本征值写入 `sample/report.json`。

### 动态委员会 {#dynamic-committee}

周期迭代 MD 至少设置两个不同的 `training.ensemble_seeds`。未提供初始委员会时，首轮用结构 PCA 和 FPS 选帧。从第二轮开始，每个种子使用上一轮的最佳检查点。筛选报告记录实际检查点哈希和每个候选的最大力分歧。请根据开发数据为 `selection.min_force_std_eV_A` 设定正值。动态委员会的隐式阈值为 0.05 eV/Å。FPS 在超过阈值的帧中选取多样化样本。不使用集成模型时，仍可采用 DFT 残差反馈。

```toml
[training]
ensemble_seeds = [42, 73]
batch_size = 2
energy_weight = 0.1
energy_alignment = "mean"

[selection]
strategy = "committee"
min_force_std_eV_A = 0.05
```

## 并行 MD 与一次性微调

在清单中添加至少两条分支，各自使用不同的 ID 和整数 `velocity_seed`。可共用起始构型，也可从训练集中选不同构型。各工作进程加载冻结的基准势，按麦克斯韦分布初始化动量并将总动量归零，再用速度 Verlet 算法做 NVE 动力学。筛选时交替取各分支排名靠前的候选，收齐选中帧的 CP2K 标签后集中拟合一次。

```toml
[sampling]
strategy = "parallel_md"
workers = 2
steps = 200
sample_every = 20
timestep_fs = 1.0
temperature_K = 300.0
```

程序始终记录最后一个积分步。Python 调用方如需启动多个进程，请在 `if __name__ == "__main__":` 块中调用工作流。

## 固定间隔迭代 MD

在清单中提供一条或多条分支，各自指定不同的 `velocity_seed`，并准备带标签的开发集结构。设置两次更新之间的 MD 步数和最大区间数。各分支共享单段和全程的标注预算，重复构型共用一个参考标签。默认训练策略 `replay` 会把早期目标标签保留在训练池中。

```toml
[sampling]
strategy = "iterative_md"
rounds = 3
min_rounds = 2
total_label_budget = 12
workers = 1
steps = 200
sample_every = 20
timestep_fs = 1.0
temperature_K = 300.0
min_distance_A = 0.65
max_force_eV_A = 50.0
```

从同一项目运行根目录执行 `mlip-tune run --run run --execute`。每段输出当前提案和 CP2K 任务包。用 `--reviewed-plan` 和 `--results` 继续。正常分支从各自的末态重启，提前终止的分支贡献已采集的安全帧，后续不再开启。采用[动态委员会](#dynamic-committee)时按力分歧筛选候选。采用残差反馈时，筛选报告给出几何排序及到兼容开发帧的距离。变胞采样见[各向同性 NPT 指南](sampling.md#isotropic-npt-sampling)。

在用拟合后的检查点继续探索前，程序检查活动分支末态及新模型预测的能量和力。NPT 还要检查压强。续算记录包含检查点、分支安全性、反馈、剩余标注预算和终止原因。自适应模式下，`min_rounds` 可推迟因通过开发验收而触发的停止，预算、安全检查和最大轮数仍然有效。开发验收通过且多轮流程结束后，使用获准访问的评估根目录执行 `validate`。如需早期的固定间隔行为，设 `adaptive = false`。生产 MD 应冻结最终检查点并开启新轨迹。

## MACE 多头回放

提供同时含有两个指定输出头的 MACE 检查点。`[model].head` 处理目标 CP2K 标签，在训练表中另选回放头。两组数据共用一个优化器调度计划。为调整共享表征，至少开放一个相互作用块或训练完整模型。能量对在同一头内评估。

```toml
[training]
strategy = "multihead_replay"
replay_head = "mp_pbe_refit_add"
replay_weight = 0.5
profiles = ["last_block"]
```

将回放构型、标签路径及标签 SHA-256 添加到 `inventory.json` 的 `replay` 下。沿用常规标签中能量、力、稳定原子 ID、构型 ID 和单位字段。在各标签中增加 `replay_source` 对象。

| 回放标签来源 | 额外设置 |
| --- | --- |
| 原始参考值 | `energy_quantity` 设为 `electronic_total_energy` 或 `electronic_free_energy`。将 `replay_source.kind` 设为 `reference` 并提供 `replay_source.method`。 |
| 冻结的教师模型 | `energy_quantity` 设为 `potential_energy`。将 `replay_source.kind` 设为 `teacher`，记录回放 `head` 和教师模型的 `checkpoint_sha256`。 |

在清单中将兼容的已有目标标签标记为 `data_role: "target"`。这些标签留在目标头上，可提供 CP2K 锚点。训练计划列出各头的分配、力标签帧数和能量对数。导出的 MACE 检查点保留两个头。

## 策略诊断 {#strategy-diagnostics}

所有诊断均导出 PNG、PDF、CSV 和 JSON 报告。命令读取运行时冻结的策略。一次运行支持多种诊断时，例如声子采样结合多头回放，用 `--kind` 指定类型。

| 诊断 | 查看内容 |
| --- | --- |
| 声子 | 同一晶胞中 CP2K、初始模型和拟合模型的 Γ 点频率。下图显示带符号的模型误差。 |
| 并行 MD | 各轨迹相对自身起点的均方根位移和选中标注的采样帧。可比较两个稳定原子 ID 之间的最小镜像距离。 |
| 迭代 MD | 同一开发集上的初始误差及每段结束后入选检查点的误差。若有最终独立评分，另记在 JSON 报告中。 |
| 多头回放 | 每个头相对自身训练标签，在训练前后的力分量 MAE 和可用时的能量差 MAE。 |

```sh
mlip-tune plot diagnostics --run parallel --atom-ids 1 2 --output figures/parallel
mlip-tune plot diagnostics --run iterative --output figures/iterative
mlip-tune plot diagnostics --run replay-run --execute --output figures/multihead
```

声子计算先生成 CP2K 任务包。清单中有多个声子起始结构时，用 `--branch` 指定分支。

```sh
mlip-tune plot phonon-reference --run phonon --output phonon-reference
while IFS= read -r case_id; do
  sh phonon-reference/run_case.sh "$case_id" "$PWD/phonon-results" cp2k.psmp
done < phonon-reference/case-list.txt
mlip-tune plot diagnostics --kind phonon --run phonon --reference phonon-reference \
  --results phonon-results --execute --output figures/phonon
```

声子参考计算需要 `6N` 个笛卡尔位移单点。三组频谱使用相同位移和质量。程序对力常数做对称化并投影去除三个刚性平移模式。图中的负波数表示虚频。CSV 包含匹配模式所用的质量加权重叠平方。简并子空间内单个模式的对应关系可能随本征矢基底改变。
