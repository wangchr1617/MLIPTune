"""Synthetic geometry for the W12 chloride recipe."""
from pathlib import Path

import numpy as np
from ase import Atoms

from ..example import reference
from ..manifest import save, write_geometry


def make_demo(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    mapping = dict(ta=1, cl=2, bridge=3, donor=4, acceptor=5, proton=6)
    inventory = dict(branches=[], development=[], evaluation=[], replay=[], protocol_exclusions=[])
    for split, delta in (("train", 0.0), ("development", .16), ("evaluation", -.14)):
        paths = []
        for i, distance in enumerate((2.39, 2.8, 3.18, 3.67)):
            atoms = Atoms(["Ta", "Cl", "O", "O", "O", "H", "H", "H", "H"],
                          positions=[[4, 4, 6], [4-distance, 4, 6], [4, 2, 6],
                                     [4, 8.75+delta, 6], [4, 6.14, 6],
                                     [4, (8.75+delta if i < 2 else 6.14)-1, 6],
                                     [4.9, 8.75+delta, 6], [4, 8.75+delta, 6.97],
                                     [4.95, 6.14, 6]],
                          cell=[14, 14, 30], pbc=[True, True, False])
            # Ninth atom is directly bound to the acceptor in every state.
            atoms.new_array("atom_id", np.arange(1, len(atoms) + 1))
            atoms.new_array("mobile", np.arange(len(atoms)) != 0)
            name = f"{split}-{i}"
            filename = name + ".extxyz"
            write_geometry(root / filename, atoms)
            if split == "train":
                paths.append(filename)
                continue
            save(root / (name + ".json"), reference(atoms))
            paths.append(dict(id=name, geometry=filename, label=name + ".json",
                              network=split, branch=split, recipe="parent", mapping=mapping,
                              role=("start", "opening", "opening", "separated")[i]))
        if split == "train":
            inventory["branches"].append(dict(id="parent-train", recipe="parent",
                network=split, mapping=mapping, windows=paths, responds_to=["chloride"]))
        else:
            inventory[split] = paths
    save(root / "inventory.json", inventory)
    path = root / "project.toml"
    path.write_text("""schema_version = 1
recipe = "w12_chloride"
mode = "replay"
inventory = "inventory.json"
label_budget = 3
trigger_energy_eV = 0.05
trigger_force_eV_A = 0.08

[model]
coefficient = 0.10

[gates]
pair_eV = 0.05
force_eV_A = 0.08
directional_eV_A = 0.08
direction_resolution_eV_A = 0.05
""")
    return path
