# 让同源轨迹留在同一组

逐帧随机划分可能让近乎相同的构型同时出现在训练集和评估集。这里先追溯 60 个合成帧的来源，再分配十条轨迹。

[下载 Python 脚本](examples/source_split.py){ .md-button download }

## 准备环境

安装 MLIPTune 0.7.0 即可用保存的分组结果复现图表。若安装的开发版提供 `grouped_split`，脚本会重新划分并核对每条轨迹的归属。

若使用开发版，请在源码根目录运行 `python -m pip install .`。0.7.0 发行包不提供 `mlip_tune.grouped_split`。

```python
--8<-- "source_split.py:imports"
```

## 检查两类来源标识

轨迹 0 和 1 共享初始结构，其他轨迹分别独立起步。多个标识之间的关联会传递，划分至少需要三个独立组。

```python
--8<-- "source_split.py:compute"
```

## 用颜色标出分组

```python
--8<-- "source_split.py:plot"
```

![十条轨迹按训练、开发和独立评估着色](examples/source_split.png){ .plot }

## 解读结果

固定种子为 7 时，训练、开发和评估集分别有 **41、10、9 帧**。第 0、1 根柱子必须同色。保持同源组完整比精确满足比例更重要。

在开发版中，可给所有记录添加相同的批次 ID，检查函数能否拒绝划分这个唯一的连通组。实际使用中，[导入](prepare.md)和 [Run 交接](run-handoffs.md)（另见[开发版预览](development.md)）都应保留来源标识。
