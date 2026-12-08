"""Two-atom silicon geometry for an offline synthetic replay."""
from pathlib import Path

import numpy as np
from ase.build import bulk

from ..example import reference
from ..manifest import save, write_geometry


def make_demo(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    crystal = bulk("Si", "diamond", a=5.43)
    crystal.new_array("atom_id", np.arange(1, len(crystal) + 1))
    inventory = dict(branches=[], development=[], evaluation=[], replay=[])
    splits = {
        "train": (-0.06, -0.02, 0.03, 0.07),
        "development": (-0.05, 0.04),
        "evaluation": (-0.04, 0.08),
    }
    for split, displacements in splits.items():
        windows = []
        for index, displacement in enumerate(displacements):
            key = f"{split}-{index}"
            filename = key + ".extxyz"
            atoms = crystal.copy()
            atoms.positions[1, 0] += displacement
            write_geometry(root / filename, atoms)
            if split == "train":
                windows.append(filename)
            else:
                label = key + ".json"
                save(root / label, reference(atoms))
                inventory[split].append(dict(id=key, geometry=filename, label=label, recipe="silicon",
                                             network=split, branch=split, window=index))
        if windows:
            inventory["branches"].append(dict(id="silicon-train", network=split, recipe="silicon",
                                             windows=windows))

    save(root / "inventory.json", inventory)
    config = root / "project.toml"
    config.write_text("""schema_version = 1
recipe = "periodic"
mode = "replay"
inventory = "inventory.json"
label_budget = 2

[model]
coefficient = 0.10

[cp2k.elements.Si]
valence = 4

[gates]
pair_eV = 0.05
force_eV_A = 0.08
directional_eV_A = 0.08
""")
    return config
