# 参考计算

MLIPTune 按冻结的构型、输入、资源文件和计算方案核验参考结果。同一次拟合使用的标签应来自同一种参考方案。

## CP2K

在项目 TOML 的 CP2K 设置中指定电子态。

```toml
[cp2k]
charge = 1
multiplicity = 2
uks = true
```

电荷取整数，单位为元电荷，正值表示移除电子。自旋多重度为 `2S + 1`。MLIPTune 默认采用电中性的限制性单重态。省略 `uks` 且多重度大于 1 时，自动启用非限制性 Kohn–Sham 计算。非限制性单重态需显式设置 `uks = true`。价电子数、电荷和多重度必须相容。详见 [CP2K DFT 输入](https://manual.cp2k.org/cp2k-2026_2-branch/CP2K_INPUT/FORCE_EVAL/DFT.html)。

任务包在计算方案和输入文件中同时记录电子态。接收标签前，收集程序核对 CP2K 日志中的电荷、多重度及 RKS 或 UKS 设置。训练集与独立留出集须采用相同的参考方案。合成示例使用电中性的限制性单重态。

基组、赝势和 D3 参数文件应来自实际执行作业的 CP2K 版本。更换参考文件后，使用新校验值初始化一次新运行，并重新生成任务包。

### 解析应力 {#analytical-stress}

在 `[cp2k]` 下设置 `stress = true`，让 CP2K 在输出能量和力的同时给出完整的解析应力张量。该选项适用于三维周期晶胞，原有的 k 点、电荷和自旋设置仍然有效。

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

示例参数在施加应变的双原子硅晶胞上核验过。对新体系请重新检查 k 点与实空间网格收敛性。收集程序要求恰有一个完整、数值有限且对称的解析应力张量，并拒收计算方案不匹配的结果。设为 `stress = false` 或省略此项时，仍可使用原有的能量与力计算方案和标签格式。

CP2K 输出以压缩为正的压力张量。MLIPTune 对以 bar 或 GPa 输出的数值取反并换算单位，得到 ASE 约定的柯西应力（eV/Å³）。标签按 Voigt 顺序 `xx, yy, zz, yz, xz, xy` 排列，剪切项为张量分量。计算方案和标签均记录单位、顺序、符号约定和解析方法，从日志提取的元数据还保留 CP2K 原始单位。

硅参考算例通过均匀改变体积和施加非零工程剪切应变，将解析应力与能量导数交叉核对。在应变中心构型上，还将 8 × 8 × 8 网格与 6 × 6 × 6 和 10 × 10 × 10 网格比较。维护者另行保存原始日志、容差和冻结输入。公开的[应力测试](https://github.com/wangchr1617/MLIPTune/blob/main/tests/test_cp2k_stress.py)覆盖解析和换算。

在 MatRIS 或 MACE 中拟合应力时，训练、开发和独立参考标签须采用相同的 CP2K 方案。在 MLIPTune 项目中分别设置训练与验证的应力权重。CP2K 开关只控制参考输出。

## VASP

VASP 支持全周期晶胞的固定构型标注。请使用计算中心已授权的安装环境，指定外部 PAW 势文件的路径和 SHA-256。多个元素共用合并文件时，将 `potcar_elements` 设为 POSCAR 中按字母排序的元素序列，并按相同顺序拼接文件。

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

若参考方案按倒空间间距取样，用 `kspacing`（Å⁻¹）代替显式网格。MLIPTune 为每个结构推导出明确的网格并冻结在 KPOINTS 中。分元素提供资源时，在 `[vasp.potcars.Si]` 等表中给出 `path` 和 `sha256`。带电计算需逐元素提供参考价电子数。任务包包含 POSCAR、INCAR、适用时的 KPOINTS 及资源清单。启动程序在计算节点核对资源摘要后才运行 VASP。授权文件留在该环境中。

收集程序核查 `vasprun.xml` 中的电子自由能、电子步收敛情况、坐标与晶胞是否一致、元素顺序和实际生效的设置。启用应力时，必须从 `ISIF = 2` 的静态计算中取得数值有限且对称的张量。程序将以压缩为正的 kbar 数值转换为以拉伸为正的 ASE 应力（eV/Å³），顺序为 `xx yy zz yz xz xy`。详见 [VASP 应力约定](https://vasp.at/wiki/ISIF)。

MLIPTune 0.8.0 的收集程序允许 XML 字段名 `GGA` 末尾带半角空格。实际参数中仍须恰好有一个该字段，取值为 `PE`。如果 INCAR 回显中也有该字段，两处必须一致。遇到重复或冲突时，先对照原始输入和输出核实标签。

纯 PBE 协议会检查生效参数和 INCAR 回显，拒收开启或存在歧义的 `IVDW`、`LDAU`、`LHFCALC`、`METAGGA`、`LUSE_VDW` 和 `LVDW`。色散、Hubbard 修正和杂化泛函需要各自的参考协议。

原生任务按冻结 POSCAR 中的元素字母序分组。对于已核对原始输入和 PAW 摘要的外部 POSCAR，可将其实际连续分组传给 `matris_workflow.oracles.vasp.parse_output(payload, atoms, spec, species_order=["Si", "Ge"])`。`atoms` 中元素必须已按这个顺序排列，每种元素只能连续出现一组。解析仍会核对 XML 元素和计数、PAW 价电子、晶胞和坐标，并按传入原子顺序返回力。此参数本身不能证明外部输入可信。
