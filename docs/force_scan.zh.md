# 用能量变化核对 ASE 返回的力

沿 x 方向移动一个 Si 原子，把 ASE 给出的力与能量曲线的负斜率作比较。内置周期合成回放只需 CPU，无需模型权重。

[下载 Python 脚本](examples/force_scan.py){ .md-button download }

## 准备环境

使用 Python 3.11 或以上版本安装 [MLIPTune](index.md)。示例在临时目录中创建独立项目，扫描结束后自动清理该目录。

```python
--8<-- "force_scan.py:imports"
```

## 移动第二个原子

示例只自动接受内置演示计划，实际项目需人工审核。扫描使用开发集构型，独立评估集保持封存。合成能量对 x 是二次函数，因此可用区间两端力的平均值核对能量差分。

```python
--8<-- "force_scan.py:compute"
```

## 叠加两种力的估计

```python
--8<-- "force_scan.py:plot"
```

![合成回放的能量和 x 方向力，空心点表示差分结果](examples/force_scan.png){ .plot }

## 解读结果

零位移处能量为 **0.213695 eV**，x 方向力为 **−0.326875 eV/Å**。空心点应落在 ASE 曲线上。这一步检查符号、分量和计算器接口，不能据此判断实际势函数的物理精度。

对真实势函数，应逐渐减小步长检查收敛性。另见[加载检查点](python-api.md)与[按来源划分数据](source_split.md)。
