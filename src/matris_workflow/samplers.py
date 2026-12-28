"""Candidate generation with the frozen starting potential."""

import numpy as np
from scipy.linalg import null_space

from .backends import get_backend
from .manifest import require
from .md_core import md_controls, md_settings, md_windows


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
