# 从 MACE 微调到辐照损伤模拟

[在 TDEkit 阅读本教程](https://wangchr1617.github.io/TDEkit/zh/joint/) · [Si₂ 短程排斥](https://wangchr1617.github.io/MLIPTune/zh/si2/) · [Si64 接口对照](https://wangchr1617.github.io/MLIPTune/zh/export_check/)

MLIPTune 和 TDEkit 可以装在彼此独立的 Python 环境中，运行期间不需要共享代码；两端只通过导出的势文件和 `export_manifest.json` 交接。动手前建议先浏览 [MACE 微调](https://wangchr1617.github.io/MLIPTune/zh/mace/)和[反冲作业输入](https://wangchr1617.github.io/TDEkit/zh/tde-job/)。

## 选择检查点

先安装带 `mace` 可选依赖的 MLIPTune，按轨迹来源分组后再切分数据集，用同一套 DFT 协议在周期 Si 上先训练一版 `readout` 基线。在开发集上检查每原子能量、力矢量以及（对于 `efs` 模型）拉伸为正的应力，确认达标后再做独立评估。记录入选检查点的摘要与头名，并把评估标签留在训练环境之外。

随后用 `scan_dimers` 逐元素对做短程扫描，对比向外径向力、能量负数值导数以及独立的短程参考。下面记录的 Si 算例在压缩时出现排斥力骤降，因此高能碰撞模拟应在这一步叫停；后续步骤只用来演示低能接口联调。

## 交接势文件

将 `CANDIDATE` 指向来源已确认且摘要单独登记的单头权重，在装有 `cuEquivariance` 的环境中导出到一个新目录：

```sh
python -m mlip_tune export-lammps --model "$CANDIDATE" --output inputs/model \
  --interface mliap --accelerator kokkos --dtype float64 --json
```

切换到装有 `analysis` 可选依赖的独立 TDEkit 环境，先把完整的 Si `single_recoil` 作业存成 `inputs/single.json`，并把结构、参考晶格和热初态文件放在 `inputs/` 下。把 `LMP` 设为已确认可用的 ML-IAP/Kokkos 可执行文件，`ARTIFACT_SHA256` 填**导出文件**的 SHA-256（注意不要填成原生权重摘要）：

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

`inspect_job` 只检查文件和摘要，不会启动 LAMMPS。建议先用静态构型核对原子类型顺序、单位和原子 ID。需要运行低能测试时，用独立模式 CLI 指向同一份配置、新建工作目录，并把 `--trust-model-sha256` 设为导出文件摘要，最后从引擎日志里确认是否真正用到了 GPU。

## 返回候选构型

如果想把反冲轨迹中的高能或外推构型反馈回主动学习，可用 `export_feedback` 从已完成的搜索记录中筛选，保留热初态种子、帧号和入选原因。随后把 `feedback.json` 和 `candidates.extxyz` 交给 `quarantine_feedback`，并附上需要隔离数据集（如测试集）的来源校验和。先完成查重和来源复核，再决定是否补充 DFT 标签；验证帧始终保持隔离。

## 已有验证记录

**Software tested：** 两库可独立安装运行，预检和候选隔离无需共享 Python 进程。

**Interface verified：** 已记录的候选版检查在理想金刚石型 Si（晶格常数 5.43 Å，记为 A）和小扰动构型（记为 B）上对比了原生 MACE 与 LAMMPS ML-IAP/Kokkos（`float64`）。力按原子 ID 对齐，压力换算为 ASE 约定的拉伸为正的应力后逐分量比对：

| Si64 | ΔE (eV/atom) | max ‖ΔF‖ (eV/Å) | max abs(Δσ) (eV/Å³) |
| --- | ---: | ---: | ---: |
| A | 3.553 × 10⁻¹⁵ | 1.0275 × 10⁻¹⁴ | 8.736 × 10⁻¹⁰ |
| B | 8.882 × 10⁻¹⁶ | 1.9725 × 10⁻¹⁴ | 9.788 × 10⁻¹⁰ |

**Engine validated：** 在单张 RTX 5090 GPU 上用 LAMMPS + Kokkos 5.2.1 跑通了 Si64 沿 `[110]` 方向的 1 eV 冲量算例（步长 0.125 fs × 8 步，共 9 帧、1 fs）；另在 CPU 上用 Si SW 跑通了相同能量、方向和时长的算例。这两条短轨迹都不足以判断缺陷是否长期稳定。

**Physically validated：** 未通过。孤立 Si₂ 从 1.2 压缩到 1.0 Å 时，MACE-MPA-0 与微调势的向外径向力都从约 59.65 降到了 20.10 eV/Å（降幅约 66%），而未加开关函数的通用 ZBL 则从 85.01 升至 189.80 eV/Å。这样的量级对照还不足以标定修正势。在解读离位阈能之前，必须先补齐短程排斥、晶胞尺寸与时间步长收敛性、缺陷持续性以及各方向的独立统计验证。

```json
{"exploratory": true, "md_validated": false, "irradiation_validated": false, "threshold_established": false}
```
