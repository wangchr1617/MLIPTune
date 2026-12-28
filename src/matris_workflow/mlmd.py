"""Independent, restartable molecular dynamics on an approved potential."""
from __future__ import annotations

from itertools import groupby
from pathlib import Path
import os

from ase.data import chemical_symbols
from ase.io import iread
from ase.optimize import FIRE
import numpy as np

from ._version import __version__
from .acquisition import atom_force_spread
from .file_lock import file_lock
from .manifest import digest, require
from .md_core import _GuardedCalculator, _UnsafeMD, md_controls, md_windows
from .md_output import FILES, TRACK, Journal, atomic
from .md_protocol import parse_protocol
from .training import build_calculator
from .transport import analyze_transport, pool_diffusion, unwrap_periodic
from .trust import pinned_snapshot, regular


def _calculator(model, symbols):
    backend = model["backend"]
    if backend == "replay":
        from ase.calculators.lj import LennardJones

        return LennardJones(epsilon=.01, sigma=1., rc=3.)
    with pinned_snapshot(model["weights"], model["sha256"]) as path:
        calc = build_calculator(backend, path, model)
    numbers = getattr(calc, "type_map", None)
    if backend == "mace" and hasattr(calc, "models"):
        numbers = calc.models[0].atomic_numbers.tolist()
    if numbers is not None:
        missing = symbols.difference(chemical_symbols[int(z)] for z in numbers)
        require(not missing, f"Checkpoint lacks elements: {sorted(missing)}")
    return calc


def _relax(atoms, primary, settings):
    _, controls = md_controls({})
    atoms.calc = _GuardedCalculator(primary, controls)
    with FIRE(atoms, logfile=None, maxstep=.1) as optimizer:
        converged = optimizer.run(fmax=settings["fmax_eV_A"], steps=settings["steps"])
        if not converged:
            raise _UnsafeMD("relaxation_not_converged", steps=optimizer.nsteps)
        return optimizer.nsteps


def _warn(state, reason):
    if reason not in state["warnings"]:
        state["warnings"].append(reason)


def _advance(atoms, calculators, protocol, config, state, journal, remaining):
    branch, stage = state["branch"], state["stage"]
    controls = protocol["stages"][stage]
    ensemble = controls["ensemble"]
    temp, seed = (protocol["branches"][branch][k] for k in ("temperature_K", "seed"))
    info = dict(branch=branch, stage=stage, ensemble=ensemble, role=controls["role"],
                target_temperature_K=temp, seed=seed)
    previous = state["last"]
    initial = state["continuation"]
    if previous is not None:
        atoms.set_cell(previous["cell_A"])
        atoms.set_positions(previous["positions_A"])
        atoms.set_momenta(previous["momenta"])

    if ensemble == "relax":
        try:
            steps = _relax(atoms, calculators[0], controls)
        except _UnsafeMD as exc:
            state["termination"] = exc.details
            return
        state["last"] = dict(positions_A=atoms.positions.tolist(), cell_A=atoms.cell[:].tolist(),
                             momenta=np.zeros_like(atoms.positions).tolist(), step=0)
        state["segments"].append(dict(info, steps=steps, volume_A3=float(atoms.get_volume())))
        state["stage"] += 1
        return

    first = initial["snapshot"]["step"] if initial else 0
    steps = controls["steps"] - first
    if remaining is not None:
        steps = min(remaining, steps)
    dt, stride = controls["timestep_fs"], controls["sample_every"]
    local = initial or {"snapshot": None, "reference_energy": None, "max_drift": 0., "spread": 0.}
    predictors = [lambda a, c=c: (None, c.get_forces(a)) for c in calculators]

    def observe(current, snapshot, pressure):
        step = snapshot["step"]
        if step == first and initial:
            return
        energy = float(current.get_potential_energy())
        kinetic = float(current.get_kinetic_energy())
        total = energy + kinetic
        temperature = float(current.get_temperature())
        if not np.isfinite([energy, kinetic, total, temperature]).all():
            raise _UnsafeMD("nonfinite_thermodynamics")
        cell = current.cell[:].tolist()
        wrapped = current.get_positions(wrap=True, eps=0.)
        if step == 0:
            local.update(reference_energy=energy/len(current), total0=total, cell_start_A=cell,
                         halves=[[0., 0., 0.], [0., 0., 0.]])
            unwrapped = current.get_positions()
        else:
            try:
                adjacent = unwrap_periodic([local["wrapped"], wrapped], [state["last"]["cell_A"], cell])
            except ValueError as error:
                raise _UnsafeMD("ambiguous_image", error=str(error)) from error
            unwrapped = np.asarray(local["unwrapped"]) + (adjacent[1] - adjacent[0])

        if step > controls["steps"]//2:
            half = local["halves"][int(step > controls["steps"]*3//4)]
            half[0] += 1
            half[1] += temperature
            half[2] += current.get_volume()
        drift = None
        if ensemble == "nve":
            # Normalize by at least one ps so startup oscillations do not cause false stops.
            drift = abs(total-local["total0"]) / len(current) / max(1., step*dt/1000.)
            local["max_drift"] = max(local["max_drift"], drift)
            if drift > controls.get("max_drift_eV_atom_ps", .01):
                raise _UnsafeMD("nve_energy_drift", drift_eV_atom_ps=drift)
        spread, outlier = None, False
        if len(calculators) > 1:
            spread = float(atom_force_spread(current, predictors).max())
            local["spread"] = max(local["spread"], spread)
            outlier = spread > config.get("disagreement_eV_A", .25)
            if outlier:
                state["outlier_count"] += 1
                _warn(state, "committee_extrapolation")
        if step:
            state["completed_steps"] += 1
            state["elapsed_fs"] += dt
        row = dict(info, step=step, time_fs=state["elapsed_fs"], temperature_K=temperature,
                   volume_A3=float(current.get_volume()), pressure_GPa=pressure, potential_eV=energy,
                   kinetic_eV=kinetic, total_eV=total, drift_eV_atom_ps=drift, committee_std_eV_A=spread)
        journal.observe(current, row, unwrapped, step % stride == 0, outlier)
        state["last"] = dict(snapshot, cell_A=cell)
        local.update(snapshot=snapshot, wrapped=wrapped.tolist(), unwrapped=unwrapped.tolist())
        state["continuation"] = local
        if step and step < controls["steps"] and step % config.get("checkpoint_every", 1000) == 0:
            journal.checkpoint(state, "running")

    previous_md = stage and protocol["stages"][stage-1]["ensemble"] != "relax"
    _, trace = md_windows(atoms, calculators[0], dict(controls, steps=steps, sample_every=1, temperature_K=temp),
                          velocity_seed=(seed + stage) % 2**64, initial=local["snapshot"],
                          observe=observe, retain=False, reference_energy_per_atom=local["reference_energy"],
                          carry_momenta=bool(previous_md))
    if trace["termination"]["status"] != "completed":
        state["termination"] = trace["termination"]
        return
    if first + steps == controls["steps"]:
        segment = dict(info, steps=controls["steps"], integrator=trace["integrator"],
                       duration_fs=controls["steps"]*dt, cell_start_A=local["cell_start_A"],
                       cell_end_A=state["last"]["cell_A"], max_committee_std_eV_A=local["spread"])
        if ensemble in ("npt", "nvt", "nve"):
            stable = controls["steps"] >= 100 and controls["steps"]*dt >= 3*(
                controls.get("barostat_damping_fs", 1000*dt) if ensemble == "npt"
                else 1 / controls.get("friction_fs_inv", .01))
            halves = [[t / n, v / n] for n, t, v in local["halves"] if n]
            segment["late_mean_temperature_volume"] = halves
            segment["equilibrium_check"] = bool(stable and len(halves) == 2
                and all(abs(t/temp-1) < .15 for t, _ in halves)
                and abs(halves[0][1]/halves[1][1]-1) < .03)
        if ensemble == "nve":
            segment["max_energy_drift_eV_atom_ps"] = local["max_drift"]
        state["segments"].append(segment)
        state["continuation"] = None
        state["stage"] += 1


def _stable_discard(times, temperatures, target, duration, stage):
    """Validate a distinct, unused thermal interval without adding integration steps."""
    if stage["ensemble"] not in ("nvt", "nve") or not duration:
        return False
    minimum = max(100 * stage["timestep_fs"], 3 / stage.get("friction_fs_inv", .01))
    if duration < minimum:
        return False
    elapsed = np.asarray(times) - times[0]
    thermal = np.asarray(temperatures)
    for fraction in (.5, .75):
        part = thermal[(elapsed >= duration * fraction) & (elapsed < duration * (fraction + .25))]
        if len(part) < 8 or not abs(part.mean() / target - 1) < .15:
            return False
    return True


def _analyze(path, atoms, analysis, protocol, segments):
    species = analysis["species"]
    indices = [i for i, symbol in enumerate(atoms.symbols) if symbol == species]
    options = {k: v for k, v in analysis.items() if k != "species"}
    rows = []
    frames = (frame for frame in iread(path, index=":", format="extxyz") if frame.info["role"] == "production")
    for branch, group in groupby(frames, key=lambda frame: frame.info["branch"]):
        info = protocol["branches"][branch]
        equilibrators = [s for s in segments if s["branch"] == branch and s["role"] == "equilibration"]
        production, = (s for s in segments if s["branch"] == branch and s["role"] == "production")
        times, positions, temperatures = [], [], []
        for frame in group:
            times.append(frame.info["time_fs"])
            positions.append(frame.arrays["unwrapped_A"])
            temperatures.append(frame.info["temperature_K"])
        if equilibrators:
            warmed = all(s.get("equilibrium_check") for s in equilibrators)
        else:
            warmed = _stable_discard(times, temperatures, info["temperature_K"],
                                     options.get("discard_fs", 0.), protocol["stages"][-1])
        equilibrated = bool(warmed and production.get("equilibrium_check"))
        # Image continuity was checked at every integration step before decimation.
        record = analyze_transport(times, positions, indices, masses=atoms.get_masses(),
                                   equilibrated=equilibrated, **options)
        if not production.get("equilibrium_check"):
            record["diagnostics"]["reasons"].append("production_stability_unconfirmed")
        rows.append(dict(record, species=species, **info))
    return rows


def _finalize(root, protocol, config, state, models, atoms, status):
    results = []
    if status == "completed" and config.get("analysis"):
        results = _analyze(root/TRACK, atoms, config["analysis"], protocol, state["segments"])
    by_temp = []
    for temperature in sorted({r["temperature_K"] for r in results}):
        group = [r for r in results if r["temperature_K"] == temperature]
        pooled = pool_diffusion(group)
        by_temp.append(dict(pooled, temperature_K=temperature))
    summary = dict(schema_version=1, status=status, backend=protocol["backend"],
                   synthetic=protocol["backend"] == "replay", model_sha256=protocol["model_sha256"],
                   segments=state["segments"], completed_steps=state["completed_steps"],
                   warnings=state["warnings"], outlier_count=state["outlier_count"],
                   transport=results, temperatures=by_temp, termination=state.get("termination"))
    atomic(root/"mlmd_summary.json", summary)
    receipt = dict(schema_version=1, kind="mlmd", version=__version__, status=status,
                   **protocol, committee_sha256=[m["sha256"] for m in models[1:]],
                   head=models[0].get("head"), modal=models[0].get("modal"), interface="ase",
                   synthetic=summary["synthetic"], coordinates="unwrapped_A", pbc=[True]*3,
                   unwrap="incremental_minimum_image", frame_identity="id",
                   summary_sha256=digest(root/"mlmd_summary.json"), trajectory_sha256=digest(root/TRACK))
    atomic(root/"receipt.json", receipt)
    files = (*FILES, "checkpoint.json", "receipt.json", "mlmd_summary.json")
    atomic(root/"manifest.json", dict(schema_version=1, files={key: digest(root/key) for key in files}))
    return summary


def run_mlmd(config, output, *, qualification=None, resume=False, max_steps=None):
    """Run one scan. Trust and qualification are supplied independently of the protocol."""
    require(max_steps is None or (type(max_steps) is int and max_steps > 0), "Invalid MD step allowance")
    atoms, models, protocol, config = parse_protocol(config, qualification)
    root = Path(output).absolute()
    if resume:
        require(root.is_dir() and not root.is_symlink(), "Missing MLMD output directory")
        regular(root/".lock")
    else:
        require(not os.path.lexists(root), "Choose a new MLMD output directory")
        root.mkdir(mode=0o700, parents=True)
    with file_lock(root/".lock"), Journal(root) as journal:
        state = journal.start(protocol, resume)
        calculators = [_calculator(model, set(atoms.get_chemical_symbols())) for model in models]
        start = state["completed_steps"]
        status = "completed"
        while state["branch"] < len(protocol["branches"]):
            remaining = None if max_steps is None else max_steps - (state["completed_steps"] - start)
            if remaining == 0:
                status = "paused"
                break
            _advance(atoms.copy(), calculators, protocol, config, state, journal, remaining)
            if state.get("termination"):
                status = "stopped"
                break
            if state["stage"] == len(protocol["stages"]):
                state["branch"] += 1
                if state["branch"] < len(protocol["branches"]):
                    state.update(stage=0, last=None, elapsed_fs=0.)
            journal.checkpoint(state, "running")
        journal.checkpoint(state, status)
        return _finalize(root, protocol, config, state, models, atoms, status)
