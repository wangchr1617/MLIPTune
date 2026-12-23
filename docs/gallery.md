# Five checks before using a potential

Run the downloaded scripts with Python in an empty directory after installing `mlip-tune==0.8.0`. Each A example uses the CPU and writes a PNG in the current directory. Example B checks export with a mock converter. None requires a model file.

| Example | Input | What to check |
| --- | --- | --- |
| A · [Force from energy](force_scan.md) | Synthetic periodic Si | Compare the ASE force to the negative slope of the energy |
| A · [Split by source](source_split.md) | Ten synthetic trajectories | Keep shared initial structures in one split |
| A · [Si₂ compression](examples/si2.py) | Archived model outputs and public data | Does repulsion increase with compression? |
| A · [Si64 parity](examples/parity.py) | Archived single points | Compare native and exported implementations |
| B · [Export check](examples/export_check.py) | Mock weights and conversion | Check the manifest and initial validation flags |

## A · Repulsion at short range

[Download si2.py](examples/si2.py){ .md-button download }

![Archived Si dimer forces and interval means](examples/si2.png){ .plot }

Read panel A from left to right as the atoms approach. Lines join two samples. The MACE-MPA-0 medium and fine-tuned symbols overlap. In independent float64 scans of isolated Si₂, their radial forces dropped by 66.30% and 66.31% respectively. Repulsion stayed positive. The [universal ZBL expression](https://docs.lammps.org/stable/pair_zbl.html) without switching gives a scale for comparison. Adding it directly risks counting repulsion twice.

Panel B compares the rise in interaction energy divided by 0.2 Å. The fine-tuned potential gains 8.131454 eV, versus 27.7037 eV for DMol97. Each bar spans the full interval in the calculation. Neither value gives a point force at 1.1 Å.

```python
--8<-- "si2.py:compute"
```

Reference energies selected from Nordlund, Hobler and Lehtola, [Repulsive interatomic potentials calculated at three levels of theory, data v4](https://zenodo.org/records/22092149), `energies.14.14`, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We converted energy differences to interval means. The isolated-pair comparison flags a problem for collision studies. Crystal environments and electronic states require separate checks.

## A · What a small export error means

[Download parity.py](examples/parity.py){ .md-button download }

![Archived normalized discrepancies in two Si64 single points](examples/parity.png){ .plot }

The native MACE and LAMMPS ML-IAP/Kokkos float64 runs used the same weights. We matched atoms by ID and converted pressure to tensile stress using ASE units. The first cell was ideal diamond Si at 5.43 Å, without pressure relaxation. The second had a small displacement. The plot divides each discrepancy by its own tolerance.

```python
--8<-- "parity.py:compute"
```

Both inputs pass the interface comparison. The two implementations can still share the short-range error above.

## B · Inspect an export without loading weights

[Download export_check.py](examples/export_check.py){ .md-button download }

```python
--8<-- "export_check.py:export"
```

The script replaces numerical conversion and dtype setup in a temporary example. It checks the written manifest, distinct source and artifact hashes, and both initial validation flags set to false. The placeholder cannot run in LAMMPS. For a real conversion, obtain the trusted source digest independently, choose the correct head and follow the [joint tutorial](joint.md).
