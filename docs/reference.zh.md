# 参考计算

MLIPTune 会对照冻结的构型、输入文件、资源文件和协议来核验每一份 DFT 返回结果。同一次拟合使用的所有标签，必须来自同一套参考协议。

## CP2K

在项目 TOML 的 `[cp2k]` 表中指定电子态设置：

```toml
[cp2k]
charge = 1
multiplicity = 2
uks = true
```

`charge` 取整数（单位为元电荷，正值表示失去电子），`multiplicity` 为 `2S + 1`。默认采用电中性的限制性单重态；省略 `uks` 且多重度大于 1 时会自动开启非限制性 Kohn–Sham 计算，非限制性单重态则需显式写出 `uks = true`。价电子数、电荷和多重度必须自洽（详见 [CP2K DFT 输入](https://manual.cp2k.org/cp2k-2026_2-branch/CP2K_INPUT/FORCE_EVAL/DFT.html)）。

任务包会在协议和输入文件中同时记录电子态，收集程序也会核对 CP2K 日志里的电荷、多重度和 RKS/UKS 设置。训练集与独立评估集请使用同一套协议。（内置合成示例默认使用电中性限制性单重态。）

基组、赝势和 D3 参数文件应取自实际运行作业的同一个 CP2K 版本。更换任何参考文件后，请使用新摘要重新初始化运行并生成任务包。

### 解析应力 {#analytical-stress}

对于三维周期晶胞，在 `[cp2k]` 下设置 `stress = true` 即可在能量和力的基础上同时输出解析应力张量（k 点、电荷和自旋选项照常生效）：

```toml
[cp2k]
periodic = "XYZ"
stress = true
cutoff = 600
rel_cutoff = 60
eps_scf = 1e-8
kpoints = [8, 8, 8]
gamma_centered = true
```

上面的示例参数在施加应变的双原子硅晶胞上验证过，换用新体系时请重新做 k 点和网格收敛性测试。收集程序要求输出中恰好包含一个数值有限且对称的解析应力张量，并拒收协议不符的结果。设 `stress = false` 或省略该项时，继续沿用原有的能量/力协议和标签格式。

CP2K 打印的是以压缩为正的压力张量。MLIPTune 会对 bar 或 GPa 数值取反并换算为单位为 eV/Å³ 的 ASE 柯西应力，按 Voigt 顺序 `xx, yy, zz, yz, xz, xy` 存放（剪切项为张量分量）。协议和标签里均会记下单位、顺序、符号约定和解析方法，元数据里也保留 CP2K 原始单位。

硅参考校验通过均匀体积变化和工程剪切应变，将解析应力与能量导数做了交叉核对，并在应变中心比较了 8 × 8 × 8、6 × 6 × 6 和 10 × 10 × 10 网格。公开的[应力测试](https://github.com/wangchr1617/MLIPTune/blob/main/tests/test_cp2k_stress.py)覆盖了解析与单位换算逻辑。

在 MatRIS 或 MACE 中做应力拟合时，训练、开发和独立评估标签必须来自同一套 CP2K 协议；应力在训练和验证中的权重在 MLIPTune 项目里设置，`[cp2k].stress` 只控制 DFT 输出。

## VASP

VASP 支持全周期晶胞的固定构型参考计算，请使用计算中心已授权的安装环境，并填写外部 PAW 赝势的路径与 SHA-256 摘要。多个元素合并在同一个 `POTCAR` 里时，用 `potcar_elements` 按 POSCAR 字母顺序写出元素，并确保文件按相同顺序拼接：

```toml
oracle = "vasp"

[vasp]
encut = 650
ediff = 1e-8
kpoints = [8, 8, 8]
gamma_centered = true
ismear = 0
sigma = 0.05
ispin = 1
charge = 0
stress = true
potcar = "/licensed/potentials/Si/POTCAR"
potcar_sha256 = "replace-with-the-64-character-sha256"
```

如果习惯按倒空间间距采样，可以用 `kspacing`（Å⁻¹）代替固定网格，MLIPTune 会为每个构型算出显式网格并写入 `KPOINTS`。分元素存放赝势时，用 `[vasp.potcars.Si]` 等子表填写各自的 `path` 和 `sha256`，带电体系还需逐元素给出参考价电子数。任务包只包含 `POSCAR`、`INCAR`、`KPOINTS`（适用时）和资源清单；启动器在计算节点核对摘要后再调起 VASP，受许可保护的文件始终留在计算节点。

收集程序会检查 `vasprun.xml` 中的电子自由能、电子步收敛、晶胞与坐标一致性、元素顺序及实际生效参数。启用应力时，要求是静态 `ISIF = 2` 计算得到的有限且对称的张量，并把压缩为正的 kbar 转换为拉伸为正的 ASE 应力（eV/Å³，顺序 `xx yy zz yz xz xy`，见 [VASP 应力约定](https://vasp.at/wiki/ISIF)）。

从 0.8.0 起，解析器允许 XML 字段名 `GGA` 末尾带半角空格，但生效参数中仍必须恰好只有一条 `GGA` 且取值为 `PE`（若 `INCAR` 回显里也有则必须一致）。遇到重复或冲突字段时，请先对照原始输入输出文件排查。

对于纯 PBE 协议，程序会拒收生效参数或 `INCAR` 回显中启用（或存在歧义）的 `IVDW`、`LDAU`、`LHFCALC`、`METAGGA`、`LUSE_VDW` 和 `LVDW`。带色散修正、Hubbard U 或杂化泛函的计算应单独建立协议。

原生作业始终按字母序在 `POSCAR` 中分组写出元素。如果要解析已核对过原始输入和 PAW 摘要的外部 `POSCAR`，可将其实际的连续元素顺序传给 `matris_workflow.oracles.vasp.parse_output(payload, atoms, spec, species_order=["Si", "Ge"])`（`atoms` 必须按同样顺序排列，且每种元素连续出现一次）。解析器仍会校验元素计数、PAW 价电子、晶胞和坐标，并按传入的原子顺序返回力。
