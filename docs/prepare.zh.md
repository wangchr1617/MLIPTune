# 导入周期体系项目

训练候选池可由一个或多个 EXTXYZ 文件组成。请为开发集和独立评估集分别准备文件。导入程序不会随机拆分同一条轨迹。如果只有训练轨迹，命令会保存项目骨架并列出缺失的输入。

```sh
mlip-tune prepare --output silicon-project \
  --trajectory training.extxyz --development development.extxyz \
  --evaluation independent.extxyz --valence Si=4
mlip-tune check --config silicon-project/project.toml
mlip-tune init --config silicon-project/project.toml --run silicon-run
mlip-tune run --run silicon-run --text
```

不提供检查点时，项目使用合成数据回放，便于检查命令行流程。真实 MatRIS 项目需加上 `--weights starting.pth.tar --cp2k-assets /path/to/cp2k-assets --reference-labels /path/to/accepted-labels`。使用 MACE 时再加 `--backend mace --head HEAD`。资源目录须包含 `BASIS_MOLOPT`、`GTH_POTENTIALS` 和 `dftd3.dat`。分别用 `--force-gate` 和 `--pair-gate` 指定力误差阈值（eV/Å）和构型对能量差的误差阈值（eV）。

- 导入程序按几何构型匹配已验收的 MLIPTune JSON 标签，核对原子顺序、单位、参考计算方案和资源哈希。部分标注的训练池会复用已有标签，全部标注后可跳过参考计算。
- 真实项目也可读取 EXTXYZ 中的能量（eV）和力（eV/Å）。通过 `--reference-protocol` 提供现有标签或参考方案 JSON，声明数据来源。能量应使用 DFT 电子自由能。程序优先读取 ASE 的 `free_energy`，缺失时会将 `energy` 视为所声明的自由能。
- 保留已有的整数 `atom_id`。缺失时按行号分配 ID，各帧须保持原子排列一致。如行序可能变化，请显式提供 ID。
- 项目包含单帧 EXTXYZ、`inventory.json`、`project.toml`，以及记录源文件和产物哈希的 `import.json`。独立标签位于 `holdout/`，不会复制到冻结的训练输入中。真实运行时，用 `validate --evaluation-root silicon-project` 向评估程序指定已准备好的项目目录。

周期体系使用 VASP 标签时，将 `--cp2k-assets` 换为 `--oracle vasp --vasp-potcar /path/to/POTCAR`，并用 `--reference-protocol` 提供 [VASP 设置](reference.md#vasp)。程序会记录外部势文件路径和校验值。每个项目只能使用一种参考方案，方案不同请分别建项目。

## 在项目外登记独立标签 {#register-independent-labels-outside-the-project}

```sh
mlip-tune prepare --output silicon-project \
  --trajectory training.extxyz --development development.extxyz \
  --evaluation independent.extxyz --valence Si=4 \
  --reference-labels /data/references --sealed-evaluation
```

导入程序检查外部独立标签记录，将各文件的相对路径和原始 SHA-256 写入清单。项目中保留独立构型和标签摘要，标签文件留在参考目录。如果输入为单个标签 JSON，评估根目录就是其父目录。开发验收通过后，用 `mlip-tune validate --run silicon-run --evaluation-root /data/references` 指定外部目录，真实后端还需加 `--execute`。冻结输入前运行 `check --config silicon-project/project.toml`，确认独立构型和元数据已记录。该检查不会读取外部标签。

若独立标签已经核验并封存，可传入 `--sealed-evaluation --evaluation-manifest seal.json`。清单是 JSON 列表，每项含 `geometry_id`、`label` 和 `label_sha256`，标签路径相对于评估根目录。此时独立数据仅导入清单和构型，评分时再检查标签摘要及内容。请通过 `--reference-labels` 或 EXTXYZ 内嵌数据另行提供开放的训练与开发参考值。

在 Python 中，`prepare_project()` 通过关键字参数接收相同输入，包括 `sealed_evaluation=True` 和 `evaluation_manifest`。详见[公开 Python API](python-api.md)。
