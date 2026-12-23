# Run 交接与 MACE 导出

跨机器交接完整 Run 时，计算服务保管模型库、来源回执和独立测试集，MLIPTune 负责跟踪标注预算、委员会、随机状态和续跑决策。请在开封测试集之前固定好所有物理阈值；下文中的数值仅用来演示接口调用。

MLIPTune 0.8.0 新增了 `archive_run` 和 `grouped_split`。准备标签前，可以先运行一遍[来源划分示例](source_split.md)。

## 输入与信任边界

- **模型库：** 把 `MLIPTUNE_TRUSTED_MODEL_ROOT` 指向管理员受控目录（真实路径、无符号链接、不可被组或其他用户写入），权重为只读普通文件（如 `0400`）。也可用 `MLIPTUNE_TRUSTED_MODEL_SHA256` 单独限定或叠加校验；下文示例中的 `SITE_MACE_WEIGHT` 代表单个权重文件路径。
- **产物映射表：** 新进程可将 `MLIPTUNE_TRUSTED_ARTIFACTS` 设为绝对路径到外部登记 SHA-256 的 JSON 映射。运行过程中，获授权副本、新训练检查点和恢复的已校验权重都会绑定各自路径和摘要，每次加载都会重新核对字节内容。
- **信任边界：** 切勿从上传文件、网页表单、用户环境或归档内部读取信任设置。`trusted_model_root`、`trusted_model_sha256` 和 `trusted_manifest_sha256` 只能由受信计算代码传入。脱离服务模式后，本地用户仍可直接加载自有检查点；导出和双原子扫描始终需要授权。单一 MACE 输出头（含小写 `default`）会自动识别，多头模型必须给出区分大小写的准确头名。
- **来源分组：** `mt.grouped_split(records, seed=7)`（或 `mlip-tune grouped-split --records records.json --seed 7 --json`）返回 `train`、`development` 和 `evaluation` 三组 ID。每条记录需有唯一 `id`，以及 `trajectory_id`、`initial_structure_id`、`batch_id` 中至少一项（别名：`trajectory_group`、`initial_configuration_id`、`initial_geometry_id`、`source_batch_id`；`geometry_id` 作为附加约束）。来源重叠的记录会传递合并，不足三个独立组时会报错。材料类别放入 `recipe`，显式隔离组仍用 `network`。
- **参考标签：** XYZ 周期 Si 需保持原子顺序和整数 `atom_id`，`accepted-open/` 下只放已验收的开放训练/开发 JSON 标签。启用应力的 VASP PBE 电子自由能协议存为 `vasp-pbe.json`（也可直接复用同协议的完整验收标签），CP2K 则沿用 PBE-D3(BJ)；方法、资源或能量定义不符时会被拒收。
- **标签格式：** 复用的 MLIPTune 标签 JSON 需包含 `geometry_id`、`atom_ids`、`energy`、`forces`、`energy_quantity`、`energy_unit`、`force_unit`、`reference_protocol` 和 `asset_hashes`（应力标签另含 `stress`、`stress_method`、`stress_sign`、`stress_order` 和 `stress_unit`，采用 ASE 拉伸为正的 `xx yy zz yz xz xy` 顺序，单位 eV/Å³）。
- **封存测试集：** 只向训练进程交付 `test.extxyz` 几何文件和预先验证好的 `seal.json`（数组，每项含 `geometry_id`、相对评估根目录的 `label` 路径以及 64 位小写十六进制 `label_sha256`）。挂载外部测试目录前，服务端应按 run、轮次、父归档、候选摘要和测试集身份原子登记一次性开封记录，且跨失败任务和副本保留该记录。

## 单轮 Si 微调

如果每条轨迹窗口都已有同协议的历史标签，并且准备好了开发集和封存测试集，`prepare` 之后可以直接进入 `finetune`。导入器会自动选择 `model.task = "efs"`；`device` 可选 `cpu`、`cuda` 或可见设备编号如 `cuda:1`（合成回放使用 `cpu`）：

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

查看 `run.root / "propose/report.json"` 中的全部分支与预算，审核通过后另存为 `reviewed.json`。直接微调必须覆盖全部分支，不生成 DFT 任务包，新增标签数为零。

`archive_run` 会把 `mliptune_run.tar.gz` 和 `run_manifest.json` 写入新目录。请通过可信渠道记录清单摘要、归档/父归档摘要、Run ID、阶段和轮次，并在接收节点传入对应的 `MLIPTUNE_TRUSTED_RUN_MANIFEST_SHA256`：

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

仅当 `fit["admitted"]` 为真且获准一次性开封后，才在隔离的评估节点继续下一步（此时清单摘要对应 `fitted`，`PREPARED_ARCHIVE_SHA256` 来自 `prepared`）。无论评分通过还是失败，独立评估后 Run 即终止；仅评分通过后才允许导出模型：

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

复用上面的 `common` 和 `start`，每个种子文件放一帧（速度种子默认 867294，按输入顺序递增）。下例设定单轮最多 2 个、全程最多 4 个新标签。首轮没有初始委员会时先按几何多样性选帧，后续轮次自动继承已训练委员、权重摘要、种子和 bootstrap 抽样回执：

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

在同一工作进程内，审核首轮计划并存为 `reviewed-r1.json` 后，可用下面的辅助函数推进各轮：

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

运行 `packet["job_package"]` 中冻结的 DFT 任务后，调用 `reply = collect_round(campaign, "results-r1")`。若 `pending` 非空，只补跑缺失或失败的算例再重试收集。返回 `next="review_plan"` 时审核新提案并调用 `select_round(campaign, "reviewed-r2.json")`；否则按 `stop_reason` 停止（只有 `development_target_reached` 可以申请独立验证）。

跨节点执行时，每个阶段完成后先归档，再在下一节点恢复并运行单个 `execute_stage`（始终针对项目根目录）。如果采样返回待评审请求，请保留当前工作目录，提交审核计划完成筛选后再归档。只有 `finetune` 能授权进入下一轮 `sample_select`；部分回收 `dft_label` 不会重复扣减预算，`validate_export` 为终态。

```sh
python -m mlip_tune stage finetune --bundle prepared --run fit-node \
  --expected-run-id si-01 --expected-round 1 --expected-stage prepare --first \
  --reviewed-plan reviewed.json --execute --archive-output fitted --json
```

`stage --bundle ... --archive-output ...` 把恢复、执行和重新打包合为一步（首包用 `--first`，后续包改用 `--expected-parent-archive-sha256`）；`archive-run` 和 `restore-run` 也可单独调用。`prepare` 命令行接收 `--device`、`--profiles`、`--epochs`、`--batch-size`、`--energy-weight`、`--stress-weight`、`--stress-gate`、`--ensemble-seeds`、`--ensemble-bootstrap`、`--committee-top-fraction` 和 `--velocity-seed`，多轮参数则通过 `--sampling` 传入 JSON 文件。

恢复目标必须为空或不存在。默认上限为 50,000 个文件、总计 16 GiB、单文件 4 GiB（可用 `max_files`、`max_bytes` 和 `max_file_bytes` 调整）。恢复时核验外部清单摘要、归档、路径、大小、哈希、标签、预算和谱系，拒收软硬链接、未登记权重、凭据和 `POTCAR`。VASP 迁移后可用 `MLIPTUNE_VASP_POTCAR`（单文件）或 `MLIPTUNE_VASP_ASSET_ROOT`（包含 `Si/POTCAR` 等的目录）重定位资源，摘要校验照常生效；`evaluation_root` 只在评分阶段传入。

## 检查点保留与容量 {#checkpoint-retention-and-capacity}

默认的 `mt.archive_run(run, output, checkpoint_policy="selected_only")` 会保留每轮起点、候选、必要委员会权重及完整报告、回执、标签和谱系，同时省掉冗余的 epoch 文件（包括单模型获胜轮次的重复副本）。请通过 `run.checkpoint_path()` 读取获准模型；被省略的路径仍留在原训练报告里供追溯，但无法从轻量包加载。回放运行保留全部小型 JSON 文件。

如需保存每个 epoch 的权重，请在原始 Run 上指定 `checkpoint_policy="all"`（已省略的轻量恢复目录不能再导出 `"all"`）。命令行 `archive-run` 与 `stage` 支持 `--checkpoint-policy selected_only|all`；`restore-run` 与 `stage --bundle` 支持用 `--max-bytes` 指定解压后的总字节上限（例如 `--max-bytes 34359738368` 表示 32 GiB）。

v1 清单新增 `checkpoint_policy` 和 `omitted_checkpoints`（将省略的 `run/.../train/candidates/...` 路径映射到原 SHA-256）。缺少这两个字段的旧清单必须携带全部原文件。`files` 列出每个入包成员的 `path`、`size` 和 `sha256`，可用 `sum(row["size"] for row in manifest["files"])` 算出精确解压大小。恢复轻量包需使用新版读取器。

规划存储空间时，设 P 种策略、E 个 epoch、S 个委员（单模型取 S = 0）：每轮先计 1 份起点与 1 份候选，再加上输入委员权重；`selected_only` 另计 S 份输出委员，`all` 另计 `max(1, S) * P * E` 份 epoch 权重，同时预留打包与解包共存的磁盘空间。训练节点本地仍会写出全部 epoch；打包时大权重以标准 gzip 存储块流式写入，不改动源目录。

每帧保留自身的来源组，训练分支保留其并集，因此在标签补齐前也能拦住跨集合重叠。如果自适应流程首轮就停止，获准完成独立评分后，`plot_forces("independent", ...)` 会以初始权重作为基线（绘图本身不会开封测试集）。

## LAMMPS 与辐照证据

```sh
python -m mlip_tune export-lammps --model "$SITE_MACE_WEIGHT" --output exported \
  --interface mliap --accelerator kokkos --dtype float64 --json
```

MACE 0.3.17 在 CPU 上执行转换，会核对浮点参数/缓冲区精度并在退出时恢复 PyTorch 的进程级默认精度（并发任务请用独立进程）。`interface` 可选 `libtorch` 或 `mliap`，`accelerator` 选 `cpu` 或 `kokkos`，`dtype` 选 `float32` 或 `float64`。这里的 ML-IAP 路径要求 Kokkos 通信和 `cuEquivariance`，且禁用 CPU 回退。输出目录生成 `mace.model-lammps.pt` 或 `mace.model-mliap_lammps.pt` 以及 `export_manifest.json`（含双方摘要、头名、元素顺序、截断半径及选项）。两项验证标记初始均为 `false`，仍需在目标 LAMMPS 环境中重新比对类型映射、单点能量、力和应力。

```sh
python -m mlip_tune scan-dimers --model "$SITE_MACE_WEIGHT" \
  --protocol protocol.json --json > curves.json
python -m mlip_tune validate-irradiation --manifest exported/export_manifest.json \
  --protocol protocol.json --evidence evidence.json --json > reviewed-manifest.json
```

`scan_dimers` 在孤立双原子上计算 `E(r) − E(∞)`、径向力和中心差分 `−dE/dr`，不额外叠加 ZBL。请覆盖实际 `composition` 中的全部无序元素对（含同种元素），不要从 Si 的结果外推其他元素。斥力为正或导数自洽本身不足以证明适用性，压缩时斥力减弱会触发复核。

计算端另需提供冻结协议以及 `MLIPTUNE_TRUSTED_EVIDENCE_SHA256`、`MLIPTUNE_TRUSTED_REFERENCE_SHA256`。对应 Python 调用为 `mt.scan_dimers(model, composition={"Si": 64}, distances_A=grid)` 与 `mt.validate_irradiation(export_manifest, protocol=protocol, evidence=path, trusted_evidence_sha256=pin, trusted_reference_sha256=reference_pin)`。验证未通过时 CLI 返回退出码 3。校验器直接核查观测数据，忽略输入清单里自带的通过标志，也不会执行模型代码。

```python
from hashlib import sha256
import json
def protocol_sha256(protocol):
    data = json.dumps(protocol, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    return sha256(data.encode("utf-8")).hexdigest()
```

| 对象 | 最低要求 |
| --- | --- |
| `protocol.json` | 实际 `composition`、严格递增的正数 `distances_A`、`transition_A=[low, high]`、正碰能量 `collision_energies_eV`、`r_start_A`，至少两种 `dt_fs`、`cell_A` 和 `observation_fs`，以及 `md` 和 `tolerances`。距离网格在低端以下至少 3 点，过渡区内（含两端）至少 3 点。 |
| `evidence.json` | `schema_version=1`、`kind=mace_validation_evidence`、`protocol_sha256`，以及与清单一致的 `model_sha256`、`artifact_sha256`、`head`、`interface`、`accelerator`、`dtype`，外加 `md`、`curves`、`reference` 和 `collisions`。文件项指向同目录普通文件 `file` 及其 `sha256`。 |
| `md` | 协议字段（`ensemble`、`duration_fs`、`timestep_fs`、`temperature_K`、`temperature_tolerance_K`、`min_distance_A`、`max_force_eV_A`）及逐步记录的 `time_fs`、`temperature_K`、`energy_eV`、`min_distance_A`、`max_force_eV_A`（NVE 另含 `drift_eV`，NPT 另含 `volume_A3`、`pressure_GPa`、`max_abs_pressure_GPa`）。 |
| 独立参考 | `schema_version=1`、`kind=dimer_reference`、`method`、`protocol_sha256` 和按元素符号字典序排列的 `pairs`。每对包含 `elements`、`points`（`distance_A`、`energy_eV`、`radial_force_eV_A`）与 `collisions`（`energy_eV`、`r_min_A`、`outward_crossing_fs`、`peak_force_eV_A`、`kinetic_eV`）。切勿把待测模型自身当作参考。 |
| 碰撞轨迹 | 每项含 `elements`、`energy_eV`、`cell_A`、`dt_fs`、`file` 和 `sha256`。每对、每种质心系入射能都需固定最小晶胞变步长、固定最小步长变晶胞，逐步记录正碰 Velocity Verlet 轨迹并覆盖全部观测时刻。 |
| `tolerances` | 正容差项：`energy_eV`、`radial_force_eV_A`、`derivative_eV_A`、`drift_eV`、`r_min_A`、`outward_crossing_fs`、`peak_force_eV_A` 和 `kinetic_eV`。 |

碰撞 CSV 的表头必须逐字匹配下面一行。初态两原子沿正轴排列、间距 `r_start_A`，相互作用能以初态为零；校验器会检查位置/速度/力积分、动量守恒、能量漂移、最近接距离、回穿时刻和出射动能：

```text
time_fs,r_A,pair_E_eV,kinetic_eV,delta_E_eV,v0_A_fs,v1_A_fs,F0_eV_A,F1_eV_A,p_total_ASE
```

`md_validated` 和 `irradiation_validated` 分开判定：组成、模型或协议不符时两项均拒收；缺少独立短程参考或收敛性数据时辐照验证不通过（原因见 `evidence.failures`）。完整的软件测试格式示例见 [test_irradiation.py](https://github.com/wangchr1617/MLIPTune/blob/main/tests/test_irradiation.py)。
