# 导入周期体系项目

请用一个或多个 EXTXYZ 文件提供训练候选池，并为开发集和独立评估集准备单独的文件。导入程序不会对同一条轨迹做随机拆分；如果目前只有训练轨迹，它会先生成项目骨架，并列出尚缺的输入。

```sh
mlip-tune prepare --output silicon-project \
  --trajectory training.extxyz --development development.extxyz \
  --evaluation independent.extxyz --valence Si=4
mlip-tune check --config silicon-project/project.toml
mlip-tune init --config silicon-project/project.toml --run silicon-run
mlip-tune run --run silicon-run --text
```

不传检查点时，项目默认使用合成数据回放，方便直接测试命令行流程。运行真实 MatRIS 项目时，补充 `--weights starting.pth.tar --cp2k-assets /path/to/cp2k-assets --reference-labels /path/to/accepted-labels`；改用 [MACE](mace.md) 时，换成 `--weights starting.model --backend mace`（多头模型另加 `--head HEAD`），参考参数不变。CP2K 资源目录须包含 `BASIS_MOLOPT`、`GTH_POTENTIALS` 和 `dftd3.dat`。可用 `--force-gate`（eV/Å）和 `--pair-gate`（eV）指定力误差和能量差阈值。

准备输入文件时请留意以下几点：

- **复用已有标签：** 导入程序会按几何构型匹配已验收的 MLIPTune JSON 标签，核对原子顺序、单位、参考协议和资源摘要。部分标注的训练池会自动复用匹配项，全部标注后可直接跳过参考计算。
- **保持协议可追溯：** 真实项目必须使用 MLIPTune JSON 格式的参考记录，因为单纯内嵌在 EXTXYZ 里的能量和力无法证明其原始 DFT 协议。需要新标注时请传入不含计算结果的纯几何构型；只有合成回放会读取内嵌数据。
- **保留原子 ID：** 文件中已有的整数 `atom_id` 会原样保留；若缺失，程序按行号分配 ID，此时请确保各帧原子顺序一致。如果原子行顺序可能变化，建议显式加上 `atom_id`。
- **生成目录结构：** 输出目录包含单帧 EXTXYZ、`inventory.json`、`project.toml`，以及记录源文件与产物摘要的 `import.json`。独立标签存放在 `holdout/` 下，不会被复制到训练输入中；真实评估时通过 `validate --evaluation-root silicon-project` 指定该目录。

若使用 VASP 标注周期体系，将 `--cp2k-assets` 换成 `--oracle vasp --vasp-potcar /path/to/POTCAR`，并通过 `--reference-protocol` 提供 [VASP 设置](reference.md#vasp)。每个项目只能采用一种参考协议；混用不同 DFT 设置时，请分别建立项目。

## 在项目外登记独立标签 {#register-independent-labels-outside-the-project}

如果希望把独立评估标签严格留在项目目录之外，可以加上 `--sealed-evaluation`：

```sh
mlip-tune prepare --output silicon-project \
  --trajectory training.extxyz --development development.extxyz \
  --evaluation independent.extxyz --valence Si=4 \
  --reference-labels /data/references --sealed-evaluation
```

此时导入程序会检查外部目录中的独立标签，但只把相对文件名和 SHA-256 摘要写入清单，标签原件仍留在 `/data/references`（若传入的是单个 JSON 文件，其父目录即为评估根目录）。候选模型通过开发集检查后，执行 `mlip-tune validate --run silicon-run --evaluation-root /data/references` 进行评分（真实后端加 `--execute`）。冻结输入前先运行 `check --config silicon-project/project.toml`，可以在不读取外部标签的前提下确认构型和元数据是否齐全。

如果独立标签提前已经验收并封存，可以传入 `--sealed-evaluation --evaluation-manifest seal.json`。清单是 JSON 列表，每项包含 `geometry_id`、`label`（相对于评估根目录的路径）和 `label_sha256`。导入阶段只读取清单和构型，评分阶段再检查标签摘要和内容；训练和开发标签需通过 `--reference-labels` 单独提供。服务端封存评估必须提供清单，示例见[单轮与多轮交接](run-handoffs.md)。

在 Python 中，`prepare_project()` 接收相同的关键字参数，包括 `sealed_evaluation=True` 和 `evaluation_manifest`。详见 [Python 接口](python-api.md)。
