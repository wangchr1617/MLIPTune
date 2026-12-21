# Run 交接与 MACE 导出

按完整 Run 交接时，计算端保管模型、来源回执和测试集。MLIPTune 持有标签预算、委员会、随机状态和继续决策。下游仅执行明确请求的阶段。文中的数量、时间步长和阈值用于说明调用，实际值需要在开封测试集之前按目标材料和协议确定。

**源码版本说明**　0.7.0 发行包早于这些交接接口。确认当前源码已导出 `archive_run` 和 `grouped_split`，再用[来源划分示例](source_split.md)检查分组。

## 输入与信任边界

- 计算端从受控模型库设置 `MLIPTUNE_TRUSTED_MODEL_ROOT`。库内路径须真实、无链接，目录不可供组或其他用户写入，权重为只读普通文件，例如 `0400`。站点登记的 `MLIPTUNE_TRUSTED_MODEL_SHA256` 可单独限定已批准内容，也可与根目录同时使用。`SITE_MACE_WEIGHT` 是本文示例中的具体文件路径变量。
- 每个新进程从可信回执获得平台产物的绝对路径与 SHA-256 对照表，作为 JSON 对象写入 `MLIPTUNE_TRUSTED_ARTIFACTS`。只登记已核准的实际产物。受信工作进程在复制基座、写完模型或恢复已认证的完整 Run 时，会在本进程绑定新路径和摘要。后续加载逐个复核，原站点库设置可继续保留。
- 禁止从上传文件、用户表单、任务环境或归档内部读取信任设置。`trusted_model_root`、`trusted_model_sha256`、`trusted_manifest_sha256` 等 Python 参数仅供可信计算端设置。没有服务端信任设置时，现有本地后端仍可读取操作者自有的可信权重。导出和双原子扫描始终要求可信来源。多头模型必须给出区分大小写的 `head`，唯一头可自动识别，包括小写 `default`。
- `mt.grouped_split(records, seed=7)` 或 `mlip-tune grouped-split --records records.json --seed 7 --json` 返回 `train`、`development`、`evaluation` 三组 ID。每行需提供唯一 `id`，并至少给出 `trajectory_id`、`initial_structure_id`、`batch_id` 中一项。`trajectory_group`、`initial_configuration_id`、`initial_geometry_id`、`source_batch_id` 是同类键，`geometry_id` 提供额外约束。任意重叠的轨迹、初态或批次会传递合并，不足三个独立连通组即拒绝。按返回 ID 整组组织各自的 EXTXYZ，保留这些来源字段。材料类别放入 `recipe`，原有 inventory 的 `network` 仍表示明确的隔离组。
- 使用 XYZ 周期 Si 几何，保持原子顺序与整数 `atom_id`。开放目录 `accepted-open/` 只包含验收通过的训练与开发 JSON 标签。`vasp-pbe.json` 来自原始 VASP PBE 方案，须有 `stress=true`，保留电子自由能、k 点、截断能、赝势摘要等原始记录。可使用同协议的完整验收标签作为 `reference_protocol` 输入。CP2K 保持 PBE-D3(BJ)。原始方法、能量定义或资源不符时拒绝导入。缺少可追溯回执时，只能提供干净构型请求重新计算，不能替换来源字段。
- 训练标签须有与几何一致的 `geometry_id`、`atom_ids`、`energy`、`forces`、`energy_quantity`、`energy_unit`、`force_unit`、`reference_protocol` 和 `asset_hashes`。应力标签还须有 `stress`、`stress_method`、`stress_sign`、`stress_order` 和 `stress_unit`，拉伸为正，ASE 顺序 `xx yy zz yz xz xy`，单位 eV/Å³。通过检查的既有 MLIPTune 标签保留原始字段。平台应独立核对上游 DFT 计算、输入和输出的回执。
- 独立测试集只交接 `test.extxyz` 几何及预先核验的 `seal.json`。清单是 JSON 数组，每项含 `geometry_id`、`label`、`label_sha256`。两个摘要均为 64 位小写十六进制，`label` 是相对外部评估根目录的文件名。训练进程不挂载该目录。首次开封前在服务端按 `run_id`、轮次、父归档、候选摘要和测试集身份原子登记一次性授权，失败也不得依靠复制归档再次开封。

## 单轮 Si 微调

历史数据足够时可从 `prepare` 直接进入 `finetune`。所有轨迹窗口都必须有唯一、同协议的目标标签，另有开发集与预先封存的测试集。下例设置 `energy_weight`、`stress_weight` 和 `stress_gate`，导入器自动生成 `model.task = "efs"`。`device` 可选 `cpu`、`cuda` 或可见设备编号，例如 `cuda:1`。合成回放使用 `cpu`。

```python
import os
from pathlib import Path
import mlip_tune as mt

common = dict(
    development=["dev.extxyz"], evaluation=["test.extxyz"],
    labels="accepted-open", evaluation_manifest="seal.json", sealed_evaluation=True,
    weights=os.environ["SITE_MACE_WEIGHT"], backend="mace", device="cpu",
    oracle="vasp", reference_protocol="vasp-pbe.json", vasp_potcar=os.environ["MLIPTUNE_VASP_POTCAR"],
    budget=2, profiles=["readout"], epochs=1, batch_size=2,
    energy_weight=0.1, stress_weight=50.0, stress_gate=0.01,
)

def start(project, directory):
    check = mt.check_config(project["config"])
    if project["requires"] or not check["passed"]:
        raise ValueError(project["requires"], check["issues"])
    run = mt.Run.initialize(project["config"], directory)
    review = run.execute_stage("prepare", execute=True)
    print(review["proposal"])
    return run

project = mt.prepare_project("si", ["train-a.extxyz", "train-b.extxyz"], **common)
run = start(project, "si-run")
first = mt.archive_run(run, "prepared", run_id="si-01")
```

此时停止，核查 `run.root / "propose/report.json"` 中的全部分支与预算。由评审者确认后将通过的计划保存到 `reviewed.json`。不允许缺少审批或漏掉任一历史分支。直接微调不生成采样或 DFT 包，新增标签开销为零。

`archive_run` 在新目录内写出 `mliptune_run.tar.gz` 和 `run_manifest.json`。计算端在独立可信渠道保存实际清单文件的 SHA-256，以及归档摘要、父摘要、项目 ID、阶段和轮次。每次交接都从该渠道获取对应的 `MLIPTUNE_TRUSTED_RUN_MANIFEST_SHA256`。后面的代码在不同节点使用时，重新导入 `os` 和 `mlip_tune as mt`。

```python
run = mt.restore_run(
    "prepared", "fit-node", trusted_manifest_sha256=os.environ["MLIPTUNE_TRUSTED_RUN_MANIFEST_SHA256"],
    expected_run_id="si-01", expected_round=1, expected_stage="prepare",
    expected_parent_archive_sha256=None,
)
fit = run.execute_stage("finetune", reviewed_plan="reviewed.json", execute=True)
second = mt.archive_run(run, "fitted", run_id="si-01")
print(fit["admitted"], second["labels_spent"])
```

只有 `fit["admitted"]` 成立，且平台完成开封授权后，才在隔离的评估节点执行下一步。此时可信清单摘要应对应 `fitted`，`PREPARED_ARCHIVE_SHA256` 是首个 `prepared` 包的归档摘要。评估入场与最终通过分别核查开发数据、同构型误差、适用的径向符号和配对能差，以及相对基座的退化。评分后终止该 Run，包括评分未通过的情况。导出是独立调用，评分未通过时不得发布候选势。

```python
run = mt.restore_run(
    "fitted", "score-node", trusted_manifest_sha256=os.environ["MLIPTUNE_TRUSTED_RUN_MANIFEST_SHA256"],
    expected_run_id="si-01", expected_round=1, expected_stage="finetune",
    expected_parent_archive_sha256=os.environ["PREPARED_ARCHIVE_SHA256"],
)
score = run.execute_stage("validate_export", evaluation_root="/sealed/si-01", execute=True)
last = mt.archive_run(run, "scored", run_id="si-01")
if score["passed"]:
    potential = mt.export_lammps(run.checkpoint_path(), "potential", interface="mliap",
                                 accelerator="kokkos", dtype="float64")
```

## 多轮主动学习

沿用上述 `common` 和 `start`，每个种子文件恰含一帧。默认速度随机种子为 867294，多分支按输入顺序递增。单轮预算来自 `budget`，总新标签上限来自 `total_label_budget`。以下示例最多两轮，每轮至多两条。首次没有已训练的委员会时，MLIPTune 采用原有的几何筛选策略。后续轮次绑定前一轮成员的模型摘要、种子和 bootstrap 抽样回执。

```python
md_project = mt.prepare_project(
    "campaign", ["seed.extxyz"], **common,
    sampling=dict(strategy="iterative_md", rounds=2, min_rounds=2, total_label_budget=4,
                  steps=100, sample_every=10, ensemble="npt", temperature_K=300.0,
                  timestep_fs=0.5, pressure_GPa=0.0, workers=1),
    velocity_seed=42, ensemble_seeds=[3, 5], ensemble_bootstrap=True,
    committee_top_fraction=0.2,
)
campaign = start(md_project, "campaign-run")
```

下面演示同一计算进程按阶段调用。先评审首轮计划，另存 `reviewed-r1.json`，再筛选样本。

```python
def select_round(campaign, reviewed):
    packet = campaign.execute_stage("sample_select", reviewed_plan=reviewed, execute=True)
    if packet.get("next") == "dft_label":
        print(packet["job_package"], packet["selected"])
    return packet

def collect_round(campaign, results):
    ledger = campaign.execute_stage("dft_label", results=results)
    if ledger["pending"]:
        return ledger
    decision = campaign.execute_stage("finetune", execute=True)
    if decision["action"] == "continue":
        return campaign.execute_stage("sample_select", execute=True)
    return decision

packet = select_round(campaign, "reviewed-r1.json")
```

按 `packet["job_package"]` 运行冻结的 DFT 任务，完成后调用 `reply = collect_round(campaign, "results-r1")`。若 `pending` 非空，只补齐缺失或失败的任务，再用同一结果目录重试收集。若返回 `next="review_plan"`，评审新的 `proposal` 后调用 `select_round(campaign, "reviewed-r2.json")`。其他情况按 `stop_reason` 停止，只有 `development_target_reached` 可申请独立验证。安全检查、预算或筛选可能使项目提早结束。

跨节点时在每个已完成阶段调用 `archive_run`，下个进程先 `restore_run` 再执行单个 `execute_stage`。始终传入项目根 Run。采样请求返回待评审计划时，保留当前工作目录，评审后再调用同一阶段，完成筛选再归档。只有经 `finetune` 授权才可进入下一轮 `sample_select`。`dft_label` 允许收集未完成的批次，已验收标签不会重复计费。`validate_export` 是终态。

```sh
python -m mlip_tune stage finetune --bundle prepared --run fit-node \
  --expected-run-id si-01 --expected-round 1 --expected-stage prepare --first \
  --reviewed-plan reviewed.json --execute --archive-output fitted --json
```

`stage --bundle ... --archive-output ...` 可在一次工作进程中完成恢复、执行、交接。首包指定 `--first`，后续包改用 `--expected-parent-archive-sha256`。另有 `archive-run` 和 `restore-run` 单独命令。`prepare` 命令使用 `--device`、`--profiles`、`--epochs`、`--batch-size`、`--energy-weight`、`--stress-weight`、`--stress-gate`、`--ensemble-seeds`、`--ensemble-bootstrap`、`--committee-top-fraction` 和 `--velocity-seed`。`--sampling` 接收仅包含上述多轮字段的 JSON 文件。输入仍须通过 `check_config` 和 `Run.initialize`。

恢复目录须为空或不存在。默认最多 50,000 个文件，总计 16 GiB，单文件 4 GiB，可用 `max_files`、`max_bytes` 和 `max_file_bytes` 限制。恢复会核验外部清单摘要、完整归档、普通文件路径、大小、逐文件摘要、标签、预算、候选与委员会谱系，拒绝软硬链接、未登记模型、凭据和 POTCAR。禁止将整包自报摘要当作外部回执。VASP 只保留外部资源位置与 SHA-256。迁移后单文件通过 `MLIPTUNE_VASP_POTCAR` 指定，分元素时让 `MLIPTUNE_VASP_ASSET_ROOT` 指向含 `Si/POTCAR` 等文件的站点目录，启动器逐个核对摘要。独立标签继续由评估节点通过 `evaluation_root` 指定。

## 检查点保留与容量 {#checkpoint-retention-and-capacity}

`mt.archive_run(run, output, checkpoint_policy="selected_only")` 默认保留每轮起点、候选、必要委员会权重、完整报告、收据、标签和谱系。单模型的入选 epoch 已有独立的候选文件，冗余的 epoch 副本会省略。请用 `run.checkpoint_path()` 读取获准模型。原训练报告仍保留省略路径供追溯，这些路径在恢复目录中不可读。回放任务保留全部小型 JSON 文件。

若需所有 epoch 原件，请在原始 Run 上指定 `checkpoint_policy="all"`。已经缺失 epoch 的恢复目录不能再导出 `all`。命令行 `archive-run` 和 `stage` 都支持 `--checkpoint-policy selected_only|all`。`restore-run` 和 `stage --bundle` 都支持 `--max-bytes`，按解包后的文件内容总字节数设置正整数上限。例如 `--max-bytes 34359738368` 表示 32 GiB，请先确认工作盘容量。

版本 1 清单新增 `checkpoint_policy` 和 `omitted_checkpoints`，后者记录每个省略的 `run/.../train/candidates/...` 路径及原 SHA-256。两个字段都没有的旧清单必须包含全部原件。`files` 保留每个入包文件的 `path`、`size` 和 `sha256`。先独立核验清单摘要，再用 `sum(row["size"] for row in manifest["files"])` 得到解包内容的准确字节数。恢复轻量包需要新版读取程序。

若每轮训练 P 种策略、每种 E 个 epoch、共训练 S 个委员，单模型取 S = 0。每个已训练轮次先计一份起点和一份候选，再加本轮输入委员会的全部权重。`selected_only` 另计 S 份输出委员，`all` 另计 `max(1, S) * P * E` 份 epoch 权重。还要预留其他文件、归档与解包共存的空间。训练节点本地仍会写出全部 epoch。打包时校验所有现有文件，大权重采用标准 gzip 的无压缩数据块流式写入，保留源目录内容。

导入时各帧只记录自己的来源组，训练分支保留全部帧的来源并集。即使标签还未补齐，跨集合共享来源仍会被拒绝。若主动学习首轮就停止，获准完成独立验证后，`plot_forces("independent", ...)` 使用项目初始权重作基线。绘图不能代替独立开封。

## LAMMPS 与辐照证据

```sh
python -m mlip_tune export-lammps --model "$SITE_MACE_WEIGHT" --output exported \
  --interface mliap --accelerator kokkos --dtype float64 --json
```

MACE 0.3.17 在 CPU 上转换。转换时核对浮点参数和缓冲区的精度，成功或失败都会恢复调用前的 PyTorch 默认精度。该设置作用于整个进程，并发任务宜使用独立工作进程。`interface` 可选 `libtorch`、`mliap`，`accelerator` 描述目标运行时 `cpu` 或 `kokkos`，`dtype` 可选 `float32`、`float64`。本接口的 ML-IAP 仅支持 Kokkos 通信，要求已安装 cuEquivariance，禁用 CPU 回退。新目录包含 `mace.model-lammps.pt` 或 `mace.model-mliap_lammps.pt` 及 `export_manifest.json`。清单记录基座或候选摘要、输出摘要、头名、模型元素顺序、截断半径及三个选项。两个验证标志初始均为 false。实际 LAMMPS 的元素映射、单点能量、逐原子力与应力仍需在目标环境复验。

```sh
python -m mlip_tune scan-dimers --model "$SITE_MACE_WEIGHT" \
  --protocol protocol.json --json > curves.json
python -m mlip_tune validate-irradiation --manifest exported/export_manifest.json \
  --protocol protocol.json --evidence evidence.json --json > reviewed-manifest.json
```

`scan_dimers` 在孤立双原子上计算 `E(r) − E(∞)`、径向力和中心差分 `−dE/dr`，不附加 ZBL。对实际 `composition` 中的全部无序元素对含同种元素分别检查，不能从 Si 外推至模型元素表。正斥力或导数自洽都不足以证明辐照适用性。短程斥力随压缩减小会触发复核。

计算端独立提供冻结协议、`MLIPTUNE_TRUSTED_EVIDENCE_SHA256` 和 `MLIPTUNE_TRUSTED_REFERENCE_SHA256`。对应 Python 入口为 `mt.scan_dimers(model, composition={"Si": 64}, distances_A=grid)` 与 `mt.validate_irradiation(export_manifest, protocol=protocol, evidence=path, trusted_evidence_sha256=pin, trusted_reference_sha256=reference_pin)`。函数返回新对象。命令的辐照结论未通过时返回码为 3。评估只读取记录并复核实测量，忽略输入清单中原有的通过标志。

```python
from hashlib import sha256
import json
def protocol_sha256(protocol):
    data = json.dumps(protocol, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    return sha256(data.encode("utf-8")).hexdigest()
```

| 对象 | 最低要求 |
| --- | --- |
| `protocol.json` | 实际元素数量 `composition`，正数递增 `distances_A`，`transition_A=[low, high]`，正碰能量 `collision_energies_eV`，`r_start_A`，至少两种 `dt_fs`、`cell_A` 和 `observation_fs`，`md` 及 `tolerances`。距离网格在低端以下至少三点，过渡区内含两端至少三点。 |
| `evidence.json` | `schema_version=1`，`kind=mace_validation_evidence`，`protocol_sha256`，与势清单完全一致的 `model_sha256`、`artifact_sha256`、`head`、`interface`、`accelerator` 和 `dtype`。另附 `md`、`curves`、`reference` 与 `collisions`。文件引用含同目录普通文件 `file` 及 `sha256`。 |
| `md` | 按协议 `ensemble`、`duration_fs`、`timestep_fs`、`temperature_K`、`temperature_tolerance_K`、`min_distance_A`、`max_force_eV_A` 核对每一步的 `time_fs`、`temperature_K`、`energy_eV`、`min_distance_A` 和 `max_force_eV_A`。NVE 另核 `drift_eV`，NPT 另核 `volume_A3`、`pressure_GPa` 和 `max_abs_pressure_GPa`。 |
| 独立参考 | `schema_version=1`，`kind=dimer_reference`，`method`，`protocol_sha256`，按元素符号字典序排列的 `pairs`。每对有 `elements`、`points` 和 `collisions`。曲线逐点给 `distance_A`、`energy_eV`、`radial_force_eV_A`。每种入射能给 `energy_eV`、`r_min_A`、`outward_crossing_fs`、`peak_force_eV_A`、`kinetic_eV`。参考须独立获得并验收，禁止复制待测模型的计算结果。 |
| 碰撞轨迹 | `collisions` 每项给 `elements`、`energy_eV`、`cell_A`、`dt_fs`、`file` 和 `sha256`。每对、每种质心系入射能，固定最小晶胞改变步长，再固定最小步长改变晶胞。逐步提供正碰 Velocity Verlet 轨迹，覆盖所有观测时刻。 |
| `tolerances` | 各项正容差 `energy_eV`、`radial_force_eV_A`、`derivative_eV_A`、`drift_eV`、`r_min_A`、`outward_crossing_fs`、`peak_force_eV_A`、`kinetic_eV`。 |

碰撞 CSV 表头必须逐字一致。初态两原子沿正轴按编号排列，间距 `r_start_A`，相互作用能以初态为零。检查位置、速度与力的逐步积分关系、动量、能量漂移、最近接距离、回穿时间和出射动能。

```text
time_fs,r_A,pair_E_eV,kinetic_eV,delta_E_eV,v0_A_fs,v1_A_fs,F0_eV_A,F1_eV_A,p_total_ASE
```

`md_validated` 与 `irradiation_validated` 独立判定。组成、模型或协议不符，两项均拒绝。缺少独立短程参考或收敛证据时，辐照不通过。`evidence.failures` 列出相应原因。完整可执行格式见 [解析弹性碰撞回归](https://github.com/wangchr1617/MLIPTune/blob/main/tests/test_irradiation.py)，仅用于验证软件。
