# 策略设置

在项目 TOML 中可以自由组合候选来源、选帧方式和训练策略。在氯化物界面方案里，无论怎么搭配，程序都会照常执行反应状态、几何结构和数据划分检查。

| 决策项 | 可选设置 |
| --- | --- |
| 候选来源 | `plumed` 生成带约束势的窗口；`trajectory_pool` 从数据清单中的轨迹分支导入窗口。 |
| 选帧方式 | `pca_fps` 直接按多样性挑帧；`committee` 先按力预测分歧筛选，再做 FPS。 |
| 训练策略 | `target_only` 只拟合选中帧及其能量对锚点；`replay` 在同一输出头上保留兼容的历史标签；`l2_sp` 在回放基础上额外惩罚权重偏离初始值。 |
| 可训练层 | 在 `[training].profiles` 中选择 `readout`、`last_block`、`last_two_blocks` 或 `full`。 |

## 模型委员会示例

请提供彼此独立且来自可比参考协议的检查点及其 SHA-256。在真正投入 DFT 预算之前，先用开发集校准力预测分歧阈值（下面的数值仅作示范）：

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

在氯化物界面方案中，打分指标是核心原子上委员会力矢量标准差的最大值，结果写入 `select/report.json`。如果入围分支满足不了标注要求，筛选会自动停止。

## 相对初始权重的正则化

将下列选项合入 `[training]` 表即可启用 L2-SP。默认正则项等于可训练参数相对初始权重均方偏移的 `l2_strength` 倍：

```toml
[training]
strategy = "l2_sp"
l2_strength = 0.01
profiles = ["last_block"]
```

对比不同策略时，保持开发集划分和标注预算一致；正式使用前，再对通过验收的模型做独立评估。

## 声子采样

从[周期体系示例](https://github.com/wangchr1617/MLIPTune/blob/main/examples/periodic/project.toml)出发，准备已弛豫的 XYZ 周期晶胞（需要特定畸变时请使用超胞）。采样器根据初始模型预测的力构造有限差分 Hessian 矩阵，投影去除刚性平移，再按本征值排序剩余 Γ 点振动模式（从 0 开始编号，保留负本征值）。每个入选模式都会生成正负两个位移构型，最大原子位移为 `amplitude_A`；首个完整模式至少预留 3 个新标签的预算：

```toml
[sampling]
strategy = "phonon"
mode_indices = [0, 1]
difference_step_A = 0.01
amplitude_A = 0.05
```

起始构型的残余力和各模式本征值都会写入 `sample/report.json`。

### 动态委员会 {#dynamic-committee}

在周期迭代 MD 中，只要在 `training.ensemble_seeds` 里填至少两个不同的随机种子，就会自动启用动态委员会。如果没有提供初始委员会，首轮先用结构 PCA/FPS 选帧；从第二轮起，程序自动加载上一轮各随机种子对应的最佳检查点，并在 `select/report.json` 记录权重摘要和分歧分数。请按开发数据设定正的 `selection.min_force_std_eV_A`（隐式默认为 `0.05` eV/Å），FPS 会在超过阈值的候选中挑选多样化构型。不启用集成模型时，仍可使用 DFT 残差反馈。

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

在清单里至少配置两条分支，各自给出不同的 ID 和整数 `velocity_seed`（可共用同一起始构型，也可取训练集中不同的结构）。各进程分别加载基准势、抽取零质心动量的 Maxwell 初速度并运行速度 Verlet NVE。筛选时交替取各分支排名前列的候选，收齐 CP2K 标签后统一微调一次：

```toml
[sampling]
strategy = "parallel_md"
workers = 2
steps = 200
sample_every = 20
timestep_fs = 1.0
temperature_K = 300.0
```

最后一个积分步始终会被保留。从 Python 启动多进程并行时，请把调用放进 `if __name__ == "__main__":` 块中。

## 固定间隔迭代 MD

在清单中提供一条或多条带不同 `velocity_seed` 的分支，准备好带标签的开发集，然后设定每段 MD 步数（`steps`）和最大轮数（`rounds`）。所有分支共享单轮和全程的标注预算，重复构型只标注一次，默认 `replay` 策略会把早期目标标签保留在训练池里：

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

在运行根目录执行 `mlip-tune run --run run --execute` 即可启动。每一轮结束会生成新提案和 CP2K 任务包，按提示用 `--reviewed-plan` 和 `--results` 接着跑。正常分支各自从末态继续；提前中止的分支会交出已有安全帧并在后续轮次关闭。搭配[动态委员会](#dynamic-committee)可按力分歧筛选，搭配残差反馈则按到开发集的距离排序；变胞采样见[各向同性 NPT 指南](sampling.md#isotropic-npt-sampling)。

用新拟合的检查点继续探索之前，程序会自动检查活动分支的末态以及新模型给出的能量和力（NPT 还会检查压强）。续算回执会记下检查点、安全性结果、反馈信息、剩余预算和停止原因。自适应模式下，`min_rounds` 会推迟因通过开发验收而触发的提前停止，但预算、安全限制和最大轮数依然生效。想要早期的固定间隔行为，可设 `adaptive = false`。正式生产 MD 请始终用冻结后的最终模型另开新轨迹。

## MACE 多头回放

如果 MACE 检查点同时包含两个兼容的输出头，可以让 `[model].head` 处理目标 CP2K 标签，在 `[training]` 下指定另一个 `replay_head`。两组数据共用同一个优化器调度；请至少开放一个相互作用块（如 `last_block` 或更宽）以更新共享表征，并把能量差构型对限制在同一个头内：

```toml
[training]
strategy = "multihead_replay"
replay_head = "mp_pbe_refit_add"
replay_weight = 0.5
profiles = ["last_block"]
```

把回放构型、标签路径和 SHA-256 写入 `inventory.json` 的 `replay` 段；标签除常规字段外，还需附带 `replay_source` 对象：

| 回放标签来源 | 额外字段 |
| --- | --- |
| 原始参考计算 | 将 `energy_quantity` 设为 `electronic_total_energy` 或 `electronic_free_energy`，`replay_source.kind = "reference"`，并给出 `replay_source.method`。 |
| 冻结的教师模型 | 将 `energy_quantity` 设为 `potential_energy`，`replay_source.kind = "teacher"`，并记录 `head` 和教师模型的 `checkpoint_sha256`。 |

清单中兼容的既有目标标签请标记为 `data_role: "target"`，以便留在目标头上充当锚点。`training-plan` 会显示各头的帧数和构型对数，导出的 MACE 模型仍保留这两个输出头。

## 策略诊断 {#strategy-diagnostics}

所有诊断命令都会导出 PNG、PDF、CSV 和 JSON 报告，默认读取运行记录里冻结的策略。如果一次运行适用多种诊断（比如声子采样叠加多头回放），可用 `--kind` 明确指定：

| 诊断类型 | 展示内容 |
| --- | --- |
| 声子 | 同一晶胞下 CP2K、初始模型和拟合模型的 Γ 点频率，下方子图给出带符号误差。 |
| 并行 MD | 各轨迹相对自身起点的均方根位移与入选标注帧，可选比较一对稳定原子 ID 的最小镜像距离。 |
| 迭代 MD | 同一开发集上的初始误差，以及每轮入选检查点的误差曲线（若有独立评分则记入 JSON）。 |
| 多头回放 | 每个输出头相对自身训练标签在微调前后的力分量 MAE（若有则含能量差 MAE）。 |

```sh
mlip-tune plot diagnostics --run parallel --atom-ids 1 2 --output figures/parallel
mlip-tune plot diagnostics --run iterative --output figures/iterative
mlip-tune plot diagnostics --run replay-run --execute --output figures/multihead
```

声子诊断需要先生成包含 `6N` 个位移单点的 CP2K 任务包（如果清单里有多个声子初态，可用 `--branch` 指定分支）：

```sh
mlip-tune plot phonon-reference --run phonon --output phonon-reference
while IFS= read -r case_id; do
  sh phonon-reference/run_case.sh "$case_id" "$PWD/phonon-results" cp2k.psmp
done < phonon-reference/case-list.txt
mlip-tune plot diagnostics --kind phonon --run phonon --reference phonon-reference \
  --results phonon-results --execute --output figures/phonon
```

三组频谱使用完全一致的位移与原子质量，力常数经对称化并投影去掉三个刚性平移模式。图中负波数表示虚频；CSV 里同时保存了用于模式匹配的质量加权重叠平方（简并子空间中的模式编号可能随本征矢基底而变）。
