"""ASE + PLUMED windowed restraints for the W12 chloride recipe."""
import numpy as np
from ase.constraints import FixAtoms
from ase.optimize import FIRE

from ..manifest import require
from .w12_chloride import describe, sites


def plumed_windows(seed, branch, calc, output):
    from ase.calculators.plumed import Plumed
    from ase.units import fs

    atoms = seed.copy()
    mapping = branch["mapping"]
    idx = sites(atoms, mapping)
    _, _, start, _ = describe(atoms, mapping)
    settings = branch["sampling"]
    count = int(settings.get("windows", 6))
    require(count >= 3, "At least three PLUMED windows are required")
    require(atoms.has("mobile") and atoms.arrays["mobile"].shape == (len(atoms),),
            "A mobile mask is required for real sampling")
    end = [3.69, 2.14, float(settings["end_oo_A"]), 1.38]
    if "start_targets" in settings:
        require(len(settings["start_targets"]) == 4, "Four initial targets are required")
        start = settings["start_targets"]
    variables = dict(cl=("ta", "cl"), tao=("ta", "acceptor"), oo=("donor", "acceptor"),
                     dh=("donor", "proton"), ah=("acceptor", "proton"))
    lines = ["UNITS LENGTH=A ENERGY=eV TIME=fs"]
    lines.extend(f"{k}: DISTANCE ATOMS={idx[a]+1},{idx[b]+1}" for k, (a, b) in variables.items())
    lines.append("pt: COMBINE ARG=dh,ah COEFFICIENTS=1,-1 PERIODIC=NO")
    stable = {int(key): i for i, key in enumerate(atoms.arrays["atom_id"])}
    for index, (oxygen, hydrogen) in enumerate(settings.get("spectator_oh", [])):
        lines.extend([f"s{index}: DISTANCE ATOMS={stable[oxygen]+1},{stable[hydrogen]+1}",
                      f"w{index}: UPPER_WALLS ARG=s{index} AT=1.16 KAPPA=80 EXP=2 EPS=1 OFFSET=0"])
    for i, targets in enumerate(np.linspace(start, end, count)):
        fixed = ~atoms.arrays["mobile"].astype(bool)
        if i < 2:
            fixed[[stable[key] for key in settings.get("fixed_start_ids", [])]] = True
        atoms.set_constraint(FixAtoms(mask=fixed))
        values = ",".join(f"{value:.6f}" for value in targets)
        instructions = [*lines, f"bias: RESTRAINT ARG=cl,tao,oo,pt AT={values} KAPPA=32,24,24,35"]
        prefix = output / f"{branch['id']}-{i:02d}"
        prefix.with_suffix(".plumed.dat").write_text("\n".join(instructions) + "\n")
        bias = Plumed(calc, instructions, 1.0 * fs, atoms=atoms, log=str(prefix.with_suffix(".plumed.log")))
        atoms.calc = bias
        try:
            with FIRE(atoms, maxstep=.042, logfile=str(prefix.with_suffix(".fire.log"))) as optimizer:
                converged = bool(optimizer.run(fmax=.18, steps=int(settings.get("steps", 80))))
                steps = optimizer.nsteps
        finally:
            bias.plumed.finalize()
        result = atoms.copy()
        result.set_constraint()
        actual = describe(result, mapping)[2]
        yield result, {"converged": converged, "steps": steps,
                       "target": targets.tolist(), "actual": actual}
