"""Synthetic prediction and CP2K-shaped replay outputs."""

import numpy as np
from ase.units import Bohr, Hartree

from .cp2k import BOUNDARIES
from .manifest import geometry_id


def predict(atoms, coefficient):
    # Synthetic mapping with an identifiable force/relative-energy parameter.
    x = atoms.positions[:, 0]
    return float(.5 * coefficient * (x @ x)), np.column_stack(
        (-coefficient * x, np.zeros((len(atoms), 2))))


def reference(atoms):
    energy, forces = predict(atoms, .25)
    return {"energy": energy, "forces": forces.tolist(), "geometry_id": geometry_id(atoms),
            "atom_ids": atoms.arrays["atom_id"].tolist(), "energy_unit": "eV",
            "force_unit": "eV/angstrom", "energy_quantity": "electronic_free_energy"}


def cp2k_replay(atoms, spec):
    label = reference(atoms)
    periodic = spec["periodic"]
    _, solver = BOUNDARIES[periodic]
    lines = ["SYNTHETIC CP2K REPLAY — no electronic structure calculation",
             " GLOBAL| Run type ENERGY_FORCE", f" POISSON| Solver {solver}",
             f" POISSON| Periodicity {periodic}", f" Electronic temperature [K]: {spec['temperature']}",
             f" eps_scf: {spec['eps_scf']}", " SCF WAVEFUNCTION OPTIMIZATION",
             " 1 Broyden 0.08 0.10 0.0 -1.0 0.0", " SCF run converged in 1 steps",
             f" ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] {label['energy'] / Hartree:.15e}",
             " Electronic entropic energy: 0.0",
             " MODULE QUICKSTEP: ATOMIC COORDINATES IN ANGSTROM"]
    for index, atom in enumerate(atoms, 1):
        xyz = " ".join(f"{v:.8f}" for v in atom.position)
        lines.append(f" {index} 1 {atom.symbol} {atom.number} {xyz} 0.0 0.0")
    lines.append(" FORCES| Atomic forces [hartree/bohr]")
    for index, vector in enumerate(np.asarray(label["forces"]) * Bohr / Hartree, 1):
        xyz = " ".join(f"{v:.14e}" for v in vector)
        lines.append(f" FORCES| {index} {xyz} {np.linalg.norm(vector):.14e}")
    return "\n".join([*lines, " FORCES| Sum", " PROGRAM ENDED AT replay", ""])


def make_example(root, *, recipe=None):
    from .recipes import DEFAULT, get_recipe

    return get_recipe(DEFAULT if recipe is None else recipe).make_demo(root)
