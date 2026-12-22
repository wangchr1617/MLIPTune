"""Scope-specific MD and irradiation evidence. No extrapolation to other compositions or energies."""
import hashlib
import io
from itertools import combinations_with_replacement
import json
import math
from pathlib import Path

import numpy as np
from ase import Atoms, units
from ase.data import atomic_masses, atomic_numbers

from .backends.mace import verified_calculator
from .manifest import canonical, digest, require
from .trust import open_regular, regular, sha256

_IDENT = ("model_sha256", "artifact_sha256", "head", "dtype", "accelerator", "interface")
_COLUMNS = b"time_fs,r_A,pair_E_eV,kinetic_eV,delta_E_eV,v0_A_fs,v1_A_fs,F0_eV_A,F1_eV_A,p_total_ASE"
_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError)


def _number(value):
    require(type(value) in (float, int) and math.isfinite(value), "Missing or nonfinite observation")
    return value


def _positive(value):
    require(_number(value) > 0, "Expected a positive protocol value")
    return value


def _grid(values, minimum=2):
    require(isinstance(values, list) and len(values) >= minimum and
            all(_positive(v) for v in values) and values == sorted(set(values)),
            "Expected a strictly increasing, positive measurement grid")
    return values


def _pairs(composition):
    require(isinstance(composition, dict) and composition
            and all(atomic_numbers.get(k, 0) and type(n) is int and n > 0 for k, n in composition.items()),
            "Supply actual element counts for the target system")
    return list(combinations_with_replacement(sorted(composition), 2))


def scan_dimers(model: str | Path, *, composition: dict[str, int], distances_A: list[float],
                trusted_model_sha256: str | None = None, trusted_model_root: str | Path | None = None,
                head: str | None = None, device: str = "cpu", step_A: float = 1.e-4) -> dict:
    """Evaluate isolated dimers in eV and Å with the unmodified native potential."""
    pairs = _pairs(composition)
    distances = _grid(distances_A)
    require(_positive(step_A) < distances[0], "Difference step exceeds the closest distance")
    calculator, checksum = verified_calculator(model, dict(device=device, head=head), strict=True,
                                               trusted_model_sha256=trusted_model_sha256,
                                               trusted_model_root=trusted_model_root)
    scans = []
    for pair in pairs:
        atoms = Atoms(pair, pbc=False)
        atoms.calc = calculator

        def energy(r):
            atoms.positions[1, 0] = r
            return _number(float(atoms.get_potential_energy()))

        separated = energy(max(distances[-1], float(calculator.r_max)) + 1.)
        points, turns = [], []
        for r in distances:
            interaction = energy(r) - separated
            force = atoms.get_forces()
            radial = _number(float((force[1, 0] - force[0, 0]) / 2))
            numerical = -(energy(r + step_A) - energy(r - step_A)) / (2 * step_A)
            if points and radial > points[-1]["radial_force_eV_A"] > 0:
                turns.append([points[-1]["distance_A"], r])
            points.append(dict(distance_A=r, energy_eV=interaction, radial_force_eV_A=radial,
                               derivative_force_eV_A=numerical))
        scans.append(dict(elements=list(pair), separated_energy_eV=separated, points=points, turnovers_A=turns))
    return dict(kind="dimer_scan", schema_version=1, model_sha256=checksum, head=calculator.head,
                dtype=calculator.default_dtype, composition=composition, step_A=step_A, pairs=scans,
                distance_range_A=[distances[0], distances[-1]], md_validated=False, irradiation_validated=False)


def _blob(path, expected=None):
    with open_regular(path) as stream:
        data = stream.read(64 * 1024**2 + 1)
    require(len(data) <= 64 * 1024**2, "Evidence file exceeds 64 MiB")
    if expected is not None:
        require(hashlib.sha256(data).hexdigest() == sha256(expected), "Evidence digest differs")
    return data


def _document(data, kind):
    def unique(items):
        require(len(dict(items)) == len(items), "Duplicate evidence key")
        return dict(items)

    doc = json.loads(data, object_pairs_hook=unique)
    canonical(doc)  # Reject nonfinite numbers, including in unrecognized fields.
    require(doc["kind"] == kind and type(doc["schema_version"]) is int and doc["schema_version"] == 1,
            "Wrong evidence kind or schema")
    return doc


def _relative(directory, filename):
    require(isinstance(filename, str) and filename and Path(filename).name == filename and
            "\\" not in filename and not filename.startswith("."), "Unsafe evidence path")
    return directory / filename


def _cell(value):
    require(isinstance(value, list) and len(value) == 3 and all(
        isinstance(row, list) and len(row) == 3 and all(_number(x) == x for x in row)
        for row in value), "Expected three cell vectors in Å")
    matrix = np.asarray(value, dtype=float)
    _positive(float(abs(np.linalg.det(matrix))))
    return matrix


def irradiation_scope(protocol: dict, *, composition: dict[str, int], energies_eV,
                      time_step_fs: float, steps: int, temperature_K=None, cell_A=None) -> dict:
    """Compare requested conditions with a protocol, never grant scientific approval.

    coverage describes the collision grid only. tde_coverage additionally tests
    the MD window, composition, initial temperatures and actual periodic cell.
    A dimer box is not a crystal. Evidence and physical convergence are separate.
    """
    _pairs(composition)
    require(type(steps) is int and steps > 0, "Expected a positive step count")
    dt = _positive(time_step_fs)
    duration = _positive(steps * dt)
    energies = sorted({_number(e) for e in energies_eV})
    require(energies and energies[0] >= 0, "Expected non-negative recoil energies")
    positive = {e for e in energies if e > 0}
    gaps = []
    if not positive or not positive.issubset(_positive(x) for x in protocol.get("collision_energies_eV", [])):
        gaps.append("collision_energies_eV")
    if dt not in [_positive(x) for x in protocol.get("dt_fs", [])]:
        gaps.append("dt_fs")
    coverage = not gaps
    if composition != protocol.get("composition"):
        gaps.append("composition")
    else:
        _pairs(protocol["composition"])
    md = protocol.get("md", {})
    if md.get("ensemble") != "nve":
        gaps.append("ensemble")
    if "duration_fs" not in md or duration > _positive(md["duration_fs"]) + 1.e-9:
        gaps.append("duration_fs")
    if "timestep_fs" not in md or dt > _positive(md["timestep_fs"]):
        gaps.append("timestep_fs")
    temperatures = temperature_K if isinstance(temperature_K, list) else [temperature_K]
    if (not temperatures or None in temperatures or not {"temperature_K", "temperature_tolerance_K"} <= md.keys()
            or not all(_number(t) >= 0 and abs(t - _positive(md["temperature_K"]))
                       <= _positive(md["temperature_tolerance_K"]) for t in temperatures)):
        gaps.append("temperature_K")
    if (cell_A is None or "cell_A" not in md
            or not np.allclose(_cell(cell_A), _cell(md["cell_A"]), rtol=0., atol=1.e-8)):
        gaps.append("cell_A")
    return dict(energies_eV=energies, time_step_fs=dt, duration_fs=duration, coverage=coverage,
                tde_coverage=not gaps, gaps=gaps)


def _md(protocol, data):
    settings = protocol["md"]
    require(data["ensemble"] == settings["ensemble"] and data["ensemble"] in ("nvt", "nve", "npt"),
            "MD ensemble mismatch")
    if "cell_A" in settings:
        require(np.allclose(_cell(settings["cell_A"]), _cell(data.get("cell_A")), rtol=0., atol=1.e-8),
                "MD initial cell mismatch")
    times = data["time_fs"]
    require(len(times) >= 3 and all(_number(t) == t for t in times)
            and math.isclose(times[-1], _positive(settings["duration_fs"]))
            and np.allclose(times, np.arange(len(times)) * _positive(settings["timestep_fs"]), rtol=0, atol=1.e-9),
            "Incomplete MD time history")
    for key in ("temperature_K", "energy_eV", "min_distance_A", "max_force_eV_A"):
        require(len(data[key]) == len(times) and all(_number(v) == v for v in data[key]), "Missing MD observation")
    require(min(data["min_distance_A"]) >= _positive(settings["min_distance_A"])
            and min(data["max_force_eV_A"]) >= 0 and max(data["max_force_eV_A"]) <= _positive(settings["max_force_eV_A"]),
            "Unsafe MD distances or forces")
    require(min(data["temperature_K"]) > 0 and
            abs(np.mean(data["temperature_K"]) - _positive(settings["temperature_K"]))
            <= _positive(settings["temperature_tolerance_K"]), "MD temperature outside tolerance")
    if data["ensemble"] == "npt":
        for key in ("volume_A3", "pressure_GPa"):
            require(len(data[key]) == len(times) and all(_number(v) == v for v in data[key]), "Missing NPT observation")
        require(min(data["volume_A3"]) > 0 and
                max(map(abs, data["pressure_GPa"])) <= _positive(settings["max_abs_pressure_GPa"]),
                "Unsafe NPT cell or pressure")
    if data["ensemble"] == "nve":
        require(max(data["energy_eV"]) - min(data["energy_eV"]) <= _positive(settings["drift_eV"]),
                "NVE energy drift exceeds tolerance")
    return dict(steps=len(times) - 1, duration_fs=times[-1], ensemble=data["ensemble"])


def _close(actual, expected, tolerance, name):
    require(abs(_number(actual) - _number(expected)) <= _positive(tolerance), f"Outside tolerance for {name}")


def _curve(points, reference, protocol):
    distances = _grid(protocol["distances_A"], 6)
    low, high = _grid(protocol["transition_A"])
    require(low in distances and high in distances and sum(r < low for r in distances) >= 3
            and sum(low <= r <= high for r in distances) >= 3, "Insufficient short-range or transition coverage")
    tolerances = protocol["tolerances"]
    previous = None
    for r, sample, truth in zip(distances, points, reference, strict=True):
        require(r == _positive(sample["distance_A"]) == _positive(truth["distance_A"]), "Different distance grid")
        for name in ("energy_eV", "radial_force_eV_A"):
            _close(sample[name], truth[name], tolerances[name], name)
        force = sample["radial_force_eV_A"]
        _close(force, sample["derivative_force_eV_A"], tolerances["derivative_eV_A"], "force vs -dE/dr")
        if r < low:
            require(force > 0 and sample["energy_eV"] > 0, "Missing repulsive core")
            if previous:
                require(previous["energy_eV"] > sample["energy_eV"] and previous["radial_force_eV_A"] >= force,
                        "Short-range force turnover requires independent review")
            previous = sample


def _impact(data, pair, energy, cell, dt, protocol):
    """Derive collision observables from the actual head-on, centre-of-mass trajectory."""
    require(data.split(b"\n", 1)[0].strip() == _COLUMNS, "Unknown collision CSV units or columns")
    values = np.loadtxt(io.BytesIO(data), delimiter=",", skiprows=1, comments=None, ndmin=2)
    require(values.shape[1] == 10 and len(values) >= 5 and np.isfinite(values).all(), "Invalid collision observations")
    time, r, potential, kinetic, drift, v0, v1, f0, f1, momentum = values.T
    m0, m1 = [atomic_masses[atomic_numbers[symbol]] for symbol in pair]
    require(np.allclose(time, np.arange(len(time)) * dt, rtol=0., atol=1.e-8)
            and 0 < min(r) < max(r) < cell / 2 and min(kinetic) >= 0 and abs(kinetic[0] - energy) < 1.e-6
            and v0[0] > 0 > v1[0] and v0[-1] < 0 < v1[-1], "Incomplete head-on trajectory")
    require(np.allclose(kinetic, (m0*v0*v0 + m1*v1*v1)/(2 * units.fs**2), rtol=1.e-6, atol=1.e-7)
            and np.max(abs(m0*v0 + m1*v1)) < 1.e-6 and np.max(abs(momentum)) < 1.e-6
            and np.max(abs(f0 + f1)) < 1.e-6, "Inconsistent centre-of-mass momentum or force")
    start = _positive(protocol["r_start_A"])
    require(start >= protocol["transition_A"][1] and abs(r[0] - start) < 1.e-8
            and abs(potential[0]) < 1.e-7, "Different initial pair separation or energy zero")
    # The accepted CSV protocol is head-on Velocity Verlet with relative position r=x1-x0.
    # Convert acceleration to Å/fs² before checking both updates on every recorded step.
    a0, a1 = f0 * units.fs**2 / m0, f1 * units.fs**2 / m1
    dr = dt * (v1 - v0)[:-1] + .5 * dt**2 * (a1 - a0)[:-1]
    require(np.max(abs(np.diff(r) - dr)) < 1.e-8 and all(
        np.max(abs(np.diff(v) - .5 * dt * (a[:-1] + a[1:]))) < 1.e-8
        for a, v in ((a0, v0), (a1, v1))), "Inconsistent Velocity Verlet positions, velocities or forces")
    limits = protocol["tolerances"]
    require(np.allclose(drift, kinetic + potential - energy, atol=1.e-7, rtol=0.)
            and np.max(abs(drift)) <= _positive(limits["drift_eV"]), "Collision energy drift")
    turning = int(np.argmin(r))
    require(0 < turning < len(time)-1 and protocol["distances_A"][0] <= r[turning] < protocol["transition_A"][0],
            "Collision did not turn in the measured repulsive core")
    crossed = np.flatnonzero((r >= r[0]) & (np.arange(len(r)) > turning))
    require(crossed.size, "Missing outward crossing")
    index = int(crossed[0])
    crossing = time[index-1] + dt*(r[0] - r[index-1])/(r[index] - r[index-1])
    samples = []
    for t in _grid(protocol["observation_fs"]):
        k = round(t / dt)
        require(index <= k < len(time) and abs(time[k] - t) < 1.e-8, "Incomplete observation window")
        samples.append(float(kinetic[k]))
    _close(max(samples), min(samples), limits["kinetic_eV"], "observation-time convergence")
    return dict(r_min_A=float(r[turning]), outward_crossing_fs=float(crossing),
                peak_force_eV_A=float(np.max(abs(f1))), kinetic_eV=samples[-1])


def _irradiation(protocol, evidence, directory, reference_pin):
    expected = _pairs(protocol["composition"])
    scans, truth = [], []
    for name, kind in (("curves", "dimer_scan"), ("reference", "dimer_reference")):
        entry = evidence[name]
        doc = _document(_blob(_relative(directory, entry["file"]), sha256(entry["sha256"])), kind)
        require([tuple(p["elements"]) for p in doc["pairs"]] == expected, "Missing or repeated element pair")
        if name == "curves":
            require(doc["composition"] == protocol["composition"]
                    and all(doc[key] == evidence[key] for key in ("model_sha256", "head", "dtype")),
                    "Unrelated dimer scan")
            scans = doc["pairs"]
        else:
            require(sha256(reference_pin) == entry["sha256"] and doc["protocol_sha256"] == evidence["protocol_sha256"]
                    and isinstance(doc["method"], str) and doc["method"].strip()
                    and doc.get("model_sha256") != evidence["model_sha256"], "Unverified independent reference")
            truth = doc["pairs"]
    steps = _grid(sorted(protocol["dt_fs"]))
    cells = _grid(protocol["cell_A"])
    energies = _grid(protocol["collision_energies_eV"], 1)
    controls = [(cells[0], dt) for dt in steps] + [(cell, steps[0]) for cell in cells[1:]]
    records, files = {}, set()
    for item in evidence["collisions"]:
        key = tuple(item["elements"]), _positive(item["energy_eV"]), _positive(item["cell_A"]), _positive(item["dt_fs"])
        require(key not in records and item["file"] not in files, "Duplicate collision evidence")
        records[key] = item
        files.add(item["file"])
    results = []
    for pair, scan, ref in zip(expected, scans, truth, strict=True):
        _curve(scan["points"], ref["points"], protocol)
        for energy, target in zip(energies, ref["collisions"], strict=True):
            require(_positive(target["energy_eV"]) == energy, "Collision energy not covered")
            baseline = None
            for cell, dt in controls:
                item = records.pop((pair, energy, cell, dt))
                trajectory = _blob(_relative(directory, item["file"]), sha256(item["sha256"]))
                values = _impact(trajectory, pair, energy, cell, dt, protocol)
                for name, actual in values.items():
                    tolerance = protocol["tolerances"][name]
                    _close(actual, target[name], tolerance, name)
                    if baseline:
                        _close(actual, baseline[name], tolerance, f"timestep or cell convergence of {name}")
                baseline = baseline or values
                results.append(dict(elements=list(pair), energy_eV=energy, cell_A=cell, dt_fs=dt, **values))
    require(not records, "Unexpected collision inputs")
    return results


def validate_irradiation(export_manifest: str | Path, *, protocol: dict, evidence: str | Path | None = None,
                         trusted_evidence_sha256: str | None = None,
                         trusted_reference_sha256: str | None = None) -> dict:
    """Return a new candidate manifest. Verification is independent for MD and irradiation.

    The worker supplies protocol and pins independently. Neither an input flag nor a result
    derived solely from this potential authorizes irradiation. No model code is executed.
    """
    path = Path(export_manifest)
    original = _document(_blob(path), "mace_potential")
    details = {"failures": {}}
    result = dict(original, md_validated=False, irradiation_validated=False, evidence=details)
    try:
        artifact = regular(_relative(path.parent, original["artifact"]))
        require(digest(artifact) == sha256(original["artifact_sha256"]), "Changed potential")
        sha256(original["model_sha256"])
        _pairs(protocol["composition"])
        require(set(protocol["composition"]) <= set(original["elements"]), "Unsupported target elements")
        identity = hashlib.sha256(canonical(protocol)).hexdigest()
        details.update(protocol_sha256=identity, composition=protocol["composition"])
        require(evidence is not None, "Missing evidence")
        source = Path(evidence)
        data = _document(_blob(source, sha256(trusted_evidence_sha256)), "mace_validation_evidence")
        require(all(original[k] == data[k] for k in _IDENT) and data["protocol_sha256"] == identity,
                "Wrong model, runtime, composition or protocol")
        details["evidence_sha256"] = trusted_evidence_sha256
    except _ERRORS as error:
        details["failures"]["identity"] = str(error)
        return result
    try:
        details["md"] = _md(protocol, data["md"])
        result["md_validated"] = True
    except _ERRORS as error:
        details["failures"]["md"] = str(error)
    try:
        distances = _grid(protocol["distances_A"])
        energies = _grid(protocol["collision_energies_eV"], 1)
        details.update(distance_range_A=[distances[0], distances[-1]], energy_range_eV=[energies[0], energies[-1]])
        details["collisions"] = _irradiation(protocol, data, source.parent, trusted_reference_sha256)
        details["reference_sha256"] = trusted_reference_sha256
        result["irradiation_validated"] = True
    except _ERRORS as error:
        details["failures"]["irradiation"] = str(error)
    return result
