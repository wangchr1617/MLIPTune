# 使用势函数前的五项检查

安装 `mlip-tune==0.8.0` 后，在空目录中用 Python 运行下载的脚本。A 类示例使用 CPU，在当前目录写出 PNG。B 类示例模拟转换过程，检查导出接口。所有示例均无需模型文件。

| 示例 | 输入 | 检查内容 |
| --- | --- | --- |
| A · [由能量核对力](force_scan.md) | 合成周期 Si | 比较 ASE 返回的力和能量曲线的负斜率 |
| A · [按来源划分数据](source_split.md) | 十条合成轨迹 | 让共享初态的轨迹留在同一集合 |
| A · [压缩 Si₂](examples/si2.py) | 模型计算归档与公开数据 | 压缩时排斥是否增强 |
| A · [Si64 一致性](examples/parity.py) | 单点计算归档 | 比较原生与导出实现 |
| B · [检查导出](examples/export_check.py) | 模拟权重与转换 | 核对清单与初始验证标记 |

## A · 短程排斥

[下载 si2.py](examples/si2.py){ .md-button download }

![Si 双原子归档径向力与区间均值](examples/si2.png){ .plot }

图 A 从左到右表示两个原子靠近，连线仅连接两个采样点。MACE-MPA-0 medium 与微调势的标记几乎重合。在分别对孤立 Si₂ 进行的 float64 扫描中，两者径向力依次下降 66.30% 和 66.31%，仍保持排斥。未加开关的[通用 ZBL 公式](https://docs.lammps.org/stable/pair_zbl.html)用于对照量级。直接叠加可能重复计入排斥。

图 B 以相互作用能增量除以 0.2 Å。微调势能量增加 8.131454 eV，DMol97 增加 27.7037 eV。柱高表示整个压缩区间的平均力，无法据此确定 1.1 Å 处的点力。

```python
--8<-- "si2.py:compute"
```

参考能量节选自 Nordlund、Hobler 和 Lehtola 的 [Repulsive interatomic potentials calculated at three levels of theory 数据集 v4](https://zenodo.org/records/22092149)，文件 `energies.14.14`，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。这里将能量差换算成区间平均力。孤立原子对的结果提示碰撞模拟存在风险，晶格环境与电子态仍需单独核验。

## A · 导出误差小意味着什么

[下载 parity.py](examples/parity.py){ .md-button download }

![两份 Si64 单点计算归档中的归一化偏差](examples/parity.png){ .plot }

原生 MACE 和 LAMMPS ML-IAP/Kokkos float64 使用相同权重。按 ID 匹配原子，用 ASE 单位将压力换算为拉伸为正的应力。第一份构型是晶格常数 5.43 Å 的理想金刚石结构 Si，未做零压松弛。第二份构型带有小扰动。图中每项偏差均除以对应容差。

```python
--8<-- "parity.py:compute"
```

两份输入都通过接口一致性检查。两种实现仍可能共有前述短程误差。

## B · 不加载权重检查导出

[下载 export_check.py](examples/export_check.py){ .md-button download }

```python
--8<-- "export_check.py:export"
```

脚本在临时示例中替代数值转换和精度设置，检查清单是否写出、源文件与制品摘要是否各自记录，以及两项验证标记是否均为 false。占位文件不能用于 LAMMPS。真实转换前请独立取得可信的源文件摘要，选择正确输出头，参见[联合教程](joint.md)。
