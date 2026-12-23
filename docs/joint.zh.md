# 从 MACE 微调到辐照损伤模拟

[在 TDEkit 阅读本教程](https://wangchr1617.github.io/TDEkit/zh/joint/) · [Si₂ 排斥与 Si64 对照图](https://wangchr1617.github.io/MLIPTune/zh/gallery/)

微调和反冲模拟各自使用独立环境。两端只需交接导出的势文件和清单。先阅读 [MACE 微调](https://wangchr1617.github.io/MLIPTune/zh/mace/)与[反冲作业输入](https://wangchr1617.github.io/TDEkit/zh/tde-job/)。

## 选择检查点

安装带 mace 可选依赖的 MLIPTune。先按轨迹来源分组，再划分数据集。以周期 Si 为例，使用同一参考计算协议，先只训练读出层。在开发集比较每原子能量、力矢量以及 efs 模型的拉正应力，再决定是否批准独立评估。记录入选权重摘要和模型头，训练环境与独立评估标签隔离。

用 scan_dimers 逐元素对扫描，对照向外径向力、能量数值导数的负值和短程参考。下文 Si 案例应在此停止高能应用。后续步骤仅演示低能接口验证。

## 交接势文件

将 CANDIDATE 指向可信单头权重，另行配置可信摘要。导出环境需有 cuEquivariance，输出使用新目录。

```sh
python -m mlip_tune export-lammps --model "$CANDIDATE" --output inputs/model \
  --interface mliap --accelerator kokkos --dtype float64 --json
```

在安装了分析依赖的独立 TDEkit 环境中，将完整的 Si single_recoil 作业存为 inputs/single.json，结构、参考晶格和热态文件均置于 inputs 下。LMP 指向核验过的 ML-IAP/Kokkos 可执行文件。ARTIFACT_SHA256 填写独立核实的导出物摘要，注意与原生权重摘要区分。

```python
import json
import os
from pathlib import Path
from tdekit import standalone_mace, inspect_job

root = Path("inputs")
job = json.loads((root / "single.json").read_text())
job.update(standalone_mace(
    root, "model/export_manifest.json", elements=["Si"],
    artifact_sha256=os.environ["ARTIFACT_SHA256"],
    executable=os.environ["LMP"], gpus=1,
))
path = root / "mace.json"
with path.open("x") as stream:
    json.dump(job, stream)
print(inspect_job(path, standalone=True))
```

预检核对文件，不启动 LAMMPS。先用静态构型核对类型顺序、单位与原子 ID。低能运行另行获准后，独立模式 CLI 沿用同一配置，选择新工作目录，--trust-model-sha256 使用导出物摘要。通过引擎日志核实执行设备。

## 返回候选构型

用 export_feedback 选择已完成的搜索记录，保留热态种子、帧序号和入选原因。将 feedback.json 与 candidates.extxyz 交给 quarantine_feedback，同时提供受保护来源的摘要。先查重、审核来源，再申请标注。验证帧保持隔离。

## 已有验证记录

**Software tested**　两库独立安装，预检和候选审核无需共享 Python 进程。

**Interface verified**　候选版实测对照原生 MACE 与 ML-IAP float64。A 为晶格常数 5.43 Å 的理想金刚石型 Si，B 为小扰动构型。力按原子 ID 对齐，位形压力转换为 ASE 拉正应力，再逐分量比较。

| Si64 | ΔE (eV/atom) | max ‖ΔF‖ (eV/Å) | max abs(Δσ) (eV/Å³) |
| --- | ---: | ---: | ---: |
| A | 3.553 × 10⁻¹⁵ | 1.0275 × 10⁻¹⁴ | 8.736 × 10⁻¹⁰ |
| B | 8.882 × 10⁻¹⁶ | 1.9725 × 10⁻¹⁴ | 9.788 × 10⁻¹⁰ |

**Engine validated**　LAMMPS 使用 Kokkos 5.2.1 和单张 RTX 5090。Si64 沿 [110] 施加 1 eV 冲量，以 0.125 fs 积分 8 步，9 帧覆盖 1 fs。另一次 CPU 上 Si SW 验证使用相同能量、方向和时长。两条短轨迹均未验证缺陷持续性。

**Physically validated**　未通过。孤立 Si₂ 从 1.2 压到 1.0 Å 时，MACE-MPA-0 和微调势的向外径向力均从约 59.65 降至 20.10 eV/Å，降幅约 66%。未切换通用 ZBL 则从 85.01 升至 189.80 eV/Å。量级对照不足以标定修正势。解释阈能还需核实短程行为、尺寸与时间收敛、缺陷持续性和各方向独立统计。

```json
{"exploratory": true, "md_validated": false, "irradiation_validated": false, "threshold_established": false}
```
