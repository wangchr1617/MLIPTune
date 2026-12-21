"""Candidate generation with the frozen starting potential."""
from copy import deepcopy

import numpy as np
from ase.calculators.calculator import Calculator
from ase.neighborlist import neighbor_list
from ase.stress import full_3x3_to_voigt_6_stress
from ase.units import GPa
from scipy.linalg import null_space

from .backends import get_backend
from .manifest import require


def phonon_settings(settings):
    indices = settings.get("mode_indices", [0])
    delta = settings.get("difference_step_A", .01)
    amplitude = settings.get("amplitude_A", .05)
    require(isinstance(indices, list) and indices and all(type(i) is int and i >= 0 for i in indices)
            and len(set(indices)) == len(indices), "Specify distinct, nonnegative mode indices")
    require(all(type(x) in (float, int) and np.isfinite(x) and x > 0 for x in (delta, amplitude)),
            "Phonon step and amplitude must be finite and positive")
    return indices, delta, amplitude


def phonon_displacements(seed, delta):
    require(seed.pbc.all() and len(seed) >= 2, "Phonon analysis needs XYZ periodicity and at least two atoms")
    for index in range(3 * len(seed)):
        atom, axis = divmod(index, 3)
        for sign in (-1, 1):
            frame = seed.copy()
            frame.positions[atom, axis] += sign * delta
            yield index, sign, frame


def phonon_modes(seed, forces, delta):
    """Return eigenvalues and orthonormal mass-weighted Γ modes."""
    masses = seed.get_masses()
    require(np.isfinite(masses).all() and (masses > 0).all(), "Phonon analysis requires positive masses")
    force = np.asarray(forces, dtype=float)
    require(force.shape == (6 * len(seed), len(seed), 3) and np.isfinite(force).all(),
            "Expected all finite +/− Cartesian displacement forces")
    pairs = force.reshape(3 * len(seed), 2, 3 * len(seed))
    hessian = (pairs[:, 0, :] - pairs[:, 1, :]).T / (2 * delta)
    invsqrt = np.repeat(masses ** -.5, 3)
    translations = np.kron(masses[:, None] ** .5, np.eye(3))
    basis = null_space(translations.T)
    dynamical = ((hessian + hessian.T) / 2) * np.outer(invsqrt, invsqrt)
    eigenvalues, modes = np.linalg.eigh(basis.T @ dynamical @ basis)
    return eigenvalues, basis @ modes


def phonon_windows(seed, calculator, settings):
    """Generate paired Γ-mode displacements in the supplied simulation cell."""
    indices, delta, amplitude = phonon_settings(settings)
    require(max(indices) < 3 * len(seed) - 3, "Mode index exceeds the number of non-translational modes")

    def force(atoms):
        atoms.calc = calculator
        return atoms.get_forces()

    reference_force = force(seed.copy())
    require(np.isfinite(reference_force).all(), "Nonfinite force at phonon reference")
    eigenvalues, mass_weighted = phonon_modes(
        seed, [force(frame) for _, _, frame in phonon_displacements(seed, delta)], delta)
    modes = mass_weighted * np.repeat(seed.get_masses() ** -.5, 3)[:, None]
    frames = [(seed.copy(), {"is_reference": True, "converged": True,
                            "reference_max_force_eV_A": float(np.linalg.norm(reference_force, axis=1).max())})]
    for i in indices:
        vector = modes[:, i]
        # A fixed sign makes the generated pair order independent of the eigensolver's sign.
        vector = (vector * np.sign(vector[np.argmax(np.abs(vector))])).reshape(-1, 3)
        displacement = vector * amplitude / np.linalg.norm(vector, axis=1).max()
        for sign in (-1, 1):
            frame = seed.copy()
            frame.positions += sign * displacement
            frames.append((frame, {"mode_index": i, "sign": sign, "converged": True,
                                   "amplitude_A": amplitude,
                                   "eigenvalue_eV_A2_amu": float(eigenvalues[i])}))
    return frames


def strategy(config, recipe):
    default = getattr(recipe, "default_sampling", "plumed" if hasattr(recipe, "sample_windows") else "trajectory_pool")
    name = config.get("sampling", {}).get("strategy", default)
    require(name in ("plumed", "trajectory_pool", "phonon", "parallel_md", "iterative_md"), f"Unknown sampling strategy: {name!r}")
    if name == "plumed":
        require(hasattr(recipe, "sample_windows"), f"{recipe.name} has no PLUMED sampler")
    if name in ("phonon", "parallel_md", "iterative_md"):
        require(recipe.name == "periodic", f"{name} sampling uses the periodic recipe")
    return name


def md_settings(settings):
    steps = settings.get("steps")
    stride = settings.get("sample_every", 1)
    dt = settings.get("timestep_fs", 1.)
    temperature = settings.get("temperature_K", 300.)
    require(type(steps) is int and type(stride) is int and 1 <= stride <= steps,
            "MD steps and sample_every must be positive integers, with sample_every <= steps")
    require(all(type(x) in (int, float) and np.isfinite(x) and x > 0 for x in (dt, temperature)),
            "MD timestep and initial temperature must be finite and positive")
    return steps, stride, dt, temperature


def md_controls(settings):
    ensemble = settings.get("ensemble", "nve")
    require(ensemble in ("nve", "nvt", "npt"), "sampling.ensemble must be nve, nvt or npt")
    controls = {
        "friction_fs_inv": .01,
        "min_distance_A": .65,
        "max_force_eV_A": 50.,
        "max_energy_change_eV_per_atom": 10.,
    }
    if ensemble == "npt":
        dt = settings.get("timestep_fs", 1.)
        controls.update(thermostat_damping_fs=100 * dt, barostat_damping_fs=1000 * dt,
                        min_volume_ratio=.7, max_volume_ratio=1.4, max_abs_pressure_GPa=50.)
    for key, default in controls.items():
        value = settings.get(key, default)
        require(type(value) in (float, int) and np.isfinite(value) and value > 0,
                f"sampling.{key} must be finite and positive")
        controls[key] = value
    if ensemble == "npt":
        pressure = settings.get("pressure_GPa", 0.)
        require(type(pressure) in (float, int) and np.isfinite(pressure),
                "sampling.pressure_GPa must be finite")
        require(controls["min_volume_ratio"] < 1 < controls["max_volume_ratio"],
                "NPT volume ratios must lie on either side of one")
        controls["pressure_GPa"] = pressure
    return ensemble, controls


def md_branch_settings(settings, branch):
    return settings | {key: branch[key] for key in ("temperature_K", "steps", "sample_every") if key in branch}


def md_trajectory_settings(strategy, settings, branches):
    md_settings(settings)
    md_controls(settings)
    for branch in branches:
        md_settings(md_branch_settings(settings, branch))
    seeds = [row.get("velocity_seed") for row in branches]
    workers = settings.get("workers", 2 if strategy == "parallel_md" else 1)
    require(type(workers) is int and workers >= 1, "Specify positive MD workers")
    if strategy == "parallel_md":
        require(len(seeds) >= 2, "Use at least two branches for parallel MD")
    else:
        rounds = settings.get("rounds")
        require(type(rounds) is int and rounds >= 2, "Use at least two fixed intervals for iterative MD")
        require(seeds, "Use at least one branch for iterative MD")
    require(all(type(seed) is int and 0 <= seed < 2**64 for seed in seeds)
            and len(set(seeds)) == len(seeds), "Specify distinct unsigned velocity_seed values")


class _UnsafeMD(Exception):
    def __init__(self, reason, **details):
        super().__init__(reason)
        self.details = {"reason": reason, **details}


class _GuardedCalculator(Calculator):
    """Check the proposed geometry before evaluating the underlying potential."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, delegate, controls, *, reference_volume=None):
        super().__init__()
        self.delegate = delegate
        self.controls = controls
        self.initial_energy = None
        self.reference_volume = reference_volume
        if reference_volume is not None:
            self.implemented_properties = [*self.implemented_properties, "stress"]

    def calculate(self, atoms, properties, system_changes):
        super().calculate(atoms, properties, system_changes)
        if not np.isfinite(atoms.positions).all():
            raise _UnsafeMD("nonfinite_state")
        if self.reference_volume is not None:
            if not np.isfinite(atoms.cell).all():
                raise _UnsafeMD("nonfinite_cell")
            volume = abs(float(np.linalg.det(atoms.cell)))
            ratio = volume / self.reference_volume
            low, high = self.controls["min_volume_ratio"], self.controls["max_volume_ratio"]
            if not np.isfinite(ratio) or not low <= ratio <= high:
                raise _UnsafeMD("volume_limit", volume_A3=volume if np.isfinite(volume) else None,
                                volume_ratio=ratio if np.isfinite(ratio) else None,
                                min_volume_ratio=low, max_volume_ratio=high)
        min_distance = self.controls["min_distance_A"]
        distances = neighbor_list("d", atoms, min_distance)
        if distances.size:
            raise _UnsafeMD("minimum_distance", min_distance_A=float(distances.min()), limit_A=min_distance)
        try:
            forces = np.asarray(self.delegate.get_forces(atoms))
            energy = float(self.delegate.get_potential_energy(atoms))
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            raise _UnsafeMD("calculator_error", error=str(exc)) from exc
        if forces.shape != (len(atoms), 3):
            raise _UnsafeMD("invalid_force_shape")
        if not np.isfinite(forces).all():
            raise _UnsafeMD("nonfinite_forces")
        if not np.isfinite(energy):
            raise _UnsafeMD("nonfinite_energy")
        with np.errstate(over="ignore"):
            maximum_force = float(np.linalg.norm(forces.astype(float, copy=False), axis=1).max())
        force_limit = self.controls["max_force_eV_A"]
        if maximum_force > force_limit:
            raise _UnsafeMD("force_limit", max_force_eV_A=maximum_force if np.isfinite(maximum_force) else None,
                            limit_eV_A=force_limit)
        energy_per_atom = energy / len(atoms)
        if self.initial_energy is None:
            self.initial_energy = energy_per_atom
        change = abs(energy_per_atom - self.initial_energy)
        energy_limit = self.controls["max_energy_change_eV_per_atom"]
        if change > energy_limit:
            raise _UnsafeMD("energy_change_limit", energy_change_eV_per_atom=change if np.isfinite(change) else None,
                            limit_eV_per_atom=energy_limit)
        self.results = {"energy": energy, "forces": forces}
        if self.reference_volume is not None:
            try:
                stress = np.asarray(self.delegate.get_stress(atoms), dtype=float)
            except (ValueError, RuntimeError, FloatingPointError) as exc:
                raise _UnsafeMD("stress_error", error=str(exc)) from exc
            if stress.shape == (3, 3):
                stress = full_3x3_to_voigt_6_stress(stress)
            if stress.shape != (6,):
                raise _UnsafeMD("invalid_stress_shape")
            if not np.isfinite(stress).all():
                raise _UnsafeMD("nonfinite_stress")
            self.results["stress"] = stress


def _npt_integrator(atoms, dt, temperature, controls, initial):
    from ase.md.nose_hoover_chain import IsotropicMTKNPT
    from ase.units import fs

    class GuardedNPT(IsotropicMTKNPT):
        def _get_pressure(self):
            pressure = super()._get_pressure()
            pressure_GPa = float(pressure / GPa)
            if not np.isfinite(pressure_GPa):
                raise _UnsafeMD("nonfinite_pressure")
            limit = controls["max_abs_pressure_GPa"]
            if abs(pressure_GPa) > limit:
                raise _UnsafeMD("pressure_limit", pressure_GPa=pressure_GPa, limit_GPa=limit)
            return pressure

    integrator = GuardedNPT(
        atoms, timestep=dt * fs, temperature_K=temperature, pressure_au=controls["pressure_GPa"] * GPa,
        tdamp=controls["thermostat_damping_fs"] * fs, pdamp=controls["barostat_damping_fs"] * fs)
    parameters = {"timestep_fs": dt, "temperature_K": temperature,
                  **{key: controls[key] for key in ("pressure_GPa", "thermostat_damping_fs", "barostat_damping_fs")}}
    # ASE has no public checkpoint interface for the internal MTK variables.
    fields = {
        "reference_cell_A": (integrator, "_cell0"),
        "log_cell_scale": (integrator, "_eps"),
        "cell_momentum": (integrator, "_p_eps"),
        "thermostat_positions": (integrator._thermostat, "_eta"),
        "thermostat_momenta": (integrator._thermostat, "_p_eta"),
        "barostat_positions": (integrator._barostat, "_xi"),
        "barostat_momenta": (integrator._barostat, "_p_xi"),
    }
    if initial is not None:
        restart = initial.get("npt_state", {})
        require(isinstance(restart, dict) and restart.get("parameters") == parameters,
                "NPT restart requires unchanged integrator parameters")
        for key, (component, attribute) in fields.items():
            current = getattr(component, attribute)
            value = np.asarray(restart.get(key), dtype=float)
            require(value.shape == np.shape(current) and np.isfinite(value).all(), f"Invalid NPT restart: {key}")
            setattr(component, attribute, value.item() if value.ndim == 0 else value)
        with np.errstate(over="ignore", invalid="ignore"):
            restored_cell = integrator._cell0 * np.exp(integrator._eps)
        require(np.array_equal(atoms.cell, restored_cell), "NPT restart cell does not match the integrator state")
        integrator._volume0 = abs(float(np.linalg.det(integrator._cell0)))

    def snapshot():
        data = {key: np.asarray(getattr(component, attribute)) for key, (component, attribute) in fields.items()}
        if not all(np.isfinite(value).all() for value in data.values()):
            raise _UnsafeMD("nonfinite_npt_state")
        return {key: value.tolist() for key, value in data.items()} | {"parameters": parameters}

    return integrator, snapshot


def md_windows(seed, calculator, settings, *, velocity_seed=None, initial=None):
    """Run MD and return safe samples plus a full-precision restart."""
    from ase.md.langevin import Langevin
    from ase.md.verlet import VelocityVerlet
    from ase.units import fs, kB

    steps, stride, dt, temperature = md_settings(settings)
    ensemble, controls = md_controls(settings)
    require(len(seed) >= 2, "MD sampling requires at least two atoms")
    atoms = seed.copy()
    masses = atoms.get_masses()[:, None]
    require(np.isfinite(masses).all() and (masses > 0).all(), "MD sampling requires positive masses")
    if ensemble == "npt":
        require(atoms.pbc.all() and np.isfinite(atoms.cell).all() and atoms.cell.volume > 0,
                "NPT requires a three-dimensional periodic cell of positive volume")
        require(not atoms.constraints, "Isotropic MTK NPT requires unconstrained atoms")
        require("stress" in calculator.implemented_properties, "NPT requires a calculator that supports stress")
    if initial is None:
        require(type(velocity_seed) is int and 0 <= velocity_seed < 2**64,
                "Set an unsigned integer velocity_seed for an independent trajectory")
        rng = np.random.default_rng(velocity_seed)
        momenta = rng.normal(size=(len(atoms), 3)) * np.sqrt(masses * kB * temperature)
        momenta -= masses * momenta.sum(axis=0) / masses.sum()
        atoms.set_momenta(momenta)
        first_step = 0
    else:
        positions = np.asarray(initial["positions_A"], dtype=float)
        momenta = np.asarray(initial["momenta"], dtype=float)
        first_step = initial["step"]
        require(positions.shape == momenta.shape == (len(atoms), 3)
                and np.isfinite(positions).all() and np.isfinite(momenta).all()
                and type(first_step) is int and first_step >= 0, "Invalid MD restart state")
        if ensemble == "npt":
            cell = np.asarray(initial.get("cell_A"), dtype=float)
            require(cell.shape == (3, 3) and np.isfinite(cell).all() and np.linalg.det(cell) != 0,
                    "Invalid NPT restart cell")
            atoms.set_cell(cell)
        atoms.set_positions(positions)
        atoms.set_momenta(momenta)
        if ensemble in ("nvt", "npt"):
            rng = np.random.default_rng()
            try:
                rng.bit_generator.state = initial["rng_state"]
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{ensemble.upper()} restart requires a valid RNG state") from exc
    if ensemble == "npt":
        integrator, npt_state = _npt_integrator(atoms, dt, temperature, controls, initial)
        atoms.calc = _GuardedCalculator(calculator, controls, reference_volume=integrator._volume0)
        method = "isotropic_mtk_npt"
    elif ensemble == "nvt":
        atoms.calc = _GuardedCalculator(calculator, controls)
        integrator = Langevin(atoms, timestep=dt * fs, temperature_K=temperature,
                              friction=controls["friction_fs_inv"] / fs, fixcm=False, rng=rng)
        method = "langevin_nvt"
    else:
        atoms.calc = _GuardedCalculator(calculator, controls)
        integrator = VelocityVerlet(atoms, timestep=dt * fs)
        method = "velocity_verlet_nve"

    def state(step):
        positions = atoms.get_positions()
        momenta = atoms.get_momenta()
        if not np.isfinite(positions).all() or not np.isfinite(momenta).all():
            raise _UnsafeMD("nonfinite_state")
        snapshot = {"positions_A": positions.tolist(), "momenta": momenta.tolist(), "step": step}
        if ensemble in ("nvt", "npt"):
            snapshot["rng_state"] = deepcopy(rng.bit_generator.state)
        if ensemble == "npt":
            snapshot.update(cell_A=atoms.cell[:].tolist(), npt_state=npt_state())
        return snapshot

    trace = {"start": None, "end": None, "timestep_fs": dt, "integrator": method,
             "velocity_seed": velocity_seed if initial is None else None}
    if ensemble in ("nvt", "npt"):
        trace["temperature_K"] = temperature
    if ensemble == "nvt":
        trace["friction_fs_inv"] = controls["friction_fs_inv"]
    integrator_controls = {"friction_fs_inv", "pressure_GPa", "thermostat_damping_fs", "barostat_damping_fs"}
    trace["safety_limits"] = {key: value for key, value in controls.items() if key not in integrator_controls}
    if ensemble == "npt":
        trace.update(target_pressure_GPa=controls["pressure_GPa"], thermodynamics=[])

    def record_npt(step):
        pressure_GPa = float(integrator._get_pressure() / GPa)
        row = {"step": step, "time_fs": step * dt, "pressure_GPa": pressure_GPa,
               "temperature_K": float(atoms.get_temperature()), "volume_A3": float(atoms.get_volume())}
        if not all(np.isfinite(value) for value in row.values()):
            raise _UnsafeMD("nonfinite_npt_state")
        trace["thermodynamics"].append(row)
    frames = []
    step = first_step
    try:
        trace["start"] = state(first_step)
        atoms.get_forces(md=True)
        if ensemble == "npt":
            record_npt(first_step)
        trace["end"] = trace["start"]
        for elapsed in range(1, steps + 1):
            step = first_step + elapsed
            integrator.step()
            snapshot = state(step)
            if ensemble == "npt":
                record_npt(step)
            trace["end"] = snapshot
            if elapsed % stride == 0 or elapsed == steps:
                frames.append((atoms.copy(), {"md_step": step, "converged": True}))
    except _UnsafeMD as exc:
        last_safe = trace["end"]
        safe_step = None if last_safe is None else last_safe["step"]
        trace["termination"] = dict(exc.details, status="stopped", step=step, last_safe_step=safe_step)
        if (safe_step is not None and (safe_step > first_step or ensemble == "npt")
                and (not frames or frames[-1][1]["md_step"] != safe_step)):
            safe_atoms = seed.copy()
            if ensemble == "npt":
                safe_atoms.set_cell(last_safe["cell_A"])
            safe_atoms.set_positions(last_safe["positions_A"], apply_constraint=False)
            safe_atoms.set_momenta(last_safe["momenta"], apply_constraint=False)
            frames.append((safe_atoms, {"md_step": safe_step, "converged": True}))
    else:
        trace["termination"] = {"status": "completed", "step": step, "last_safe_step": step, "reason": None}
    return frames, trace


def md_job(args):
    from os import getpid
    from time import time_ns

    from .manifest import geometry
    from .training import build_calculator

    backend, checkpoint, model, seed_path, settings, branch = args
    started = time_ns()
    settings = md_branch_settings(settings, branch)
    if settings.get("ensemble") == "npt":
        require(get_backend(backend).supports_stress, "NPT sampling requires a stress-capable backend")
        model = dict(model, task="efs")
    calculator = build_calculator(backend, checkpoint, model)
    frames, state = md_windows(geometry(seed_path), calculator, settings,
                               velocity_seed=branch.get("velocity_seed"), initial=branch.get("md_restart"))
    state.update(worker_pid=getpid(), started_ns=started, finished_ns=time_ns())
    return branch["id"], frames, state


def _worker_md_job(item):
    from .trust import accept_worker_pin

    job, pin, managed = item
    with accept_worker_pin(job[1], pin, managed):
        return md_job(job)


def parallel_md(args, workers):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    if workers == 1:
        return list(map(md_job, args))
    from .trust import service_mode, worker_pin

    managed = service_mode()
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        return list(pool.map(_worker_md_job, ((job, worker_pin(job[1]), managed) for job in args)))
