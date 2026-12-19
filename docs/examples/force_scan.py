# --8<-- [start:imports]
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
from ase.io import read
from mlip_tune import Run, make_example
# --8<-- [end:imports]


# --8<-- [start:compute]
with TemporaryDirectory() as tmp:
    root = Path(tmp)
    config = make_example(root / "demo", recipe="periodic")
    run = Run.initialize(config, root / "run")
    plan = run.advance()
    # Accept only the built-in synthetic plan automatically.
    fit = run.advance(reviewed_plan=plan["proposal"])
    assert fit["next"] == "review_validation"
    atoms = read(root / "demo" / "development-0.extxyz")
    atoms.calc = run.calculator()
    x0 = atoms.positions[1, 0]
    offsets = np.linspace(-0.3, 0.3, 61)
    energy, force = [], []
    for dx in offsets:
        atoms.positions[1, 0] = x0 + dx
        energy.append(atoms.get_potential_energy())
        force.append(atoms.get_forces()[1, 0])

slope = -np.diff(energy) / np.diff(offsets)
mid_force = (np.array(force[1:]) + force[:-1]) / 2
np.testing.assert_allclose(slope, mid_force, atol=1e-10, rtol=0)
print(energy[30], force[30])
# --8<-- [end:compute]

# --8<-- [start:plot]
fig, (left, right) = plt.subplots(1, 2, figsize=(7, 3.3), layout="constrained")
left.plot(offsets, energy, color="#47469b", lw=2.5)
left.set_ylabel("Energy (eV)")
right.plot(offsets, force, color="#00786c", lw=2.5, label="ASE")
midpoints = (offsets[1:] + offsets[:-1]) / 2
right.plot(midpoints[::6], slope[::6], "o", mfc="white",
           mec="#47469b", label="−ΔE / Δx")
right.set_ylabel("Force on atom 2 (eV/Å)")
right.legend(frameon=False)
for ax in (left, right):
    ax.set_xlabel("Displacement along x (Å)")
    ax.spines[["right", "top"]].set_visible(False)
fig.savefig("force_scan.png", dpi=200)
# --8<-- [end:plot]
