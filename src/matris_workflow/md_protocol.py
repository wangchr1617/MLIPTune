"""MLMD protocol validation, independent of the optional model runtimes."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import io
import math
from pathlib import Path

from ase.io import read
import numpy as np

from ._version import __version__
from .backends import validate_model
from .manifest import canonical, load, require
from .md_core import md_controls, md_settings
from .trust import model_source, open_regular


def _known(values, allowed, label):
    require(isinstance(values, dict), f"Expected a {label} object")
    extra = set(values) - set(allowed.split())
    require(not extra, f"Unknown {label} fields: {sorted(extra)}")


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _count(value):
    return type(value) is int and value > 0


def _stages(config):
    custom = config.get("stages")
    if custom is None:
        require(config.get("protocol", "battery_diffusion") == "battery_diffusion", "Unknown MD protocol")
        custom = [
            {"ensemble": "relax", "steps": config.get("relax_steps", 200), "fmax_eV_A": config.get("fmax_eV_A", .05)},
            {"ensemble": "npt", "steps": config.get("equilibration_steps"), "pressure_GPa": config.get("pressure_GPa", 0.)},
            {"ensemble": "nvt", "steps": config.get("production_steps")},
        ]
    else:
        require(config.get("protocol", "custom") == "custom"
                and not (config.keys() & {"pressure_GPa", "relax_steps", "fmax_eV_A",
                                          "equilibration_steps", "production_steps"}),
                "Use either explicit stages or the battery diffusion protocol")
    require(isinstance(custom, list) and custom, "Expected a nonempty stage list")
    stages = []
    for i, row in enumerate(custom):
        require(isinstance(row, dict) and _count(row.get("steps")), "Set positive integer steps per stage")
        ensemble = row.get("ensemble")
        require(ensemble in ("relax", "nve", "nvt", "npt"), "Expected relax, nve, nvt or npt")
        role = "production" if i == len(custom) - 1 else "equilibration"
        if ensemble == "relax":
            _known(row, "ensemble steps fmax_eV_A", "relaxation")
            require(i == 0 and len(custom) > 1 and _positive(row.get("fmax_eV_A", .05)),
                    "Relaxation must precede dynamics and use a positive force tolerance")
            stages.append({"role": "relaxation", "fmax_eV_A": .05, **row})
            continue
        common = "ensemble steps role timestep_fs sample_every min_distance_A max_force_eV_A max_energy_change_eV_per_atom"
        extra = {"nve": "max_drift_eV_atom_ps", "nvt": "friction_fs_inv",
                 "npt": "pressure_GPa thermostat_damping_fs barostat_damping_fs "
                        "min_volume_ratio max_volume_ratio max_abs_pressure_GPa"}
        _known(row, common + " " + extra[ensemble], "stage")
        require(row.get("role", role) == role, "Only the last stage is the production interval")
        settings = {"role": role, "timestep_fs": config.get("timestep_fs", 1.),
                    "sample_every": config.get("sample_every", 1), **row}
        md_settings(settings)
        md_controls(settings)
        require(_positive(settings.get("max_drift_eV_atom_ps", .01)), "Invalid NVE energy drift threshold")
        stages.append(settings)
    return stages


def _structure(path):
    formats = {".cif": "cif", ".xyz": "extxyz", ".extxyz": "extxyz", ".vasp": "vasp", ".poscar": "vasp"}
    fmt = "vasp" if path.name.upper() in ("POSCAR", "CONTCAR") else formats.get(path.suffix.lower())
    require(fmt, "Expected CIF, POSCAR or extended XYZ")
    with open_regular(path) as handle:
        data = handle.read()
    stream = io.BytesIO(data) if fmt == "cif" else io.StringIO(data.decode())
    frames = read(stream, format=fmt, index=":")
    require(len(frames) == 1, "Select a single starting structure")
    atoms = frames[0]
    require(len(atoms) >= 2 and atoms.pbc.all() and np.isfinite(atoms.cell).all()
            and np.linalg.det(atoms.cell) > 1.e-8 and np.isfinite(atoms.positions).all()
            and np.isfinite(atoms.get_masses()).all() and (atoms.get_masses() > 0).all()
            and (atoms.numbers > 0).all(), "Expected a finite periodic cell with positive masses")
    require(not atoms.constraints, "Use an unconstrained cell for MLMD")
    atoms.calc = None
    return atoms, hashlib.sha256(data).hexdigest()


def _scope(model, elements, temperatures, stages, proof, warnings):
    require(isinstance(proof, dict) and proof, "Supply an independent model qualification")
    for key, value in {"backend": model["backend"], "interface": "ase", "engine": "mliptune_mlmd",
                       "head": model.get("head"), "modal": model.get("modal")}.items():
        require(proof.get(key) == value, f"Model qualification {key} mismatch")
    require(model["sha256"] == proof.get("model_sha256"), "Model qualification SHA-256 mismatch")
    require(isinstance(proof.get("elements"), list), "Missing validated elements")
    missing = elements.difference(proof["elements"])
    require(not missing, f"Unvalidated elements: {', '.join(sorted(missing))}")
    ensembles = {stage["ensemble"] for stage in stages} - {"relax"}
    properties = proof.get("properties", [])
    verified = proof.get("ensembles", [])
    require(isinstance(properties, list) and isinstance(verified, list) and {"energy", "forces"} <= set(properties),
            "Energy and forces require independent verification")
    if "npt" in ensembles:
        require(model.get("task") == "efs", "NPT requires model task efs")
        require("stress" in properties and "npt" in verified, "NPT requires validated stress and an NPT check")
    require(ensembles.issubset(verified), "Unverified ensemble for this model")
    pressures = [s.get("pressure_GPa", 0.) for s in stages if s["ensemble"] == "npt"]
    for key, name, requests in (("temperature_K", "temperature", temperatures), ("pressure_GPa", "pressure", pressures)):
        if not requests:
            continue
        if key == "temperature_K" and "temperature_by_ensemble_K" in proof:
            bounds = proof["temperature_by_ensemble_K"]
            require(isinstance(bounds, dict) and set(bounds) == set(verified)
                    and all(isinstance(pair, list) and len(pair) == 2
                            and all(_positive(v) for v in pair) and pair[0] <= pair[1]
                            for pair in bounds.values()), "Invalid per-ensemble temperature ranges")
            if any(min(requests) < bounds[mode][0] or max(requests) > bounds[mode][1] for mode in ensembles):
                warnings.append("temperature_outside_validation")
            continue
        limits = proof.get(key)
        if limits is None:
            warnings.append(name + "_range_unknown")
            continue
        require(isinstance(limits, list) and len(limits) == 2
                and all(type(x) in (int, float) and math.isfinite(x) for x in limits)
                and limits[0] <= limits[1], f"Invalid qualification range: {key}")
        if min(requests) < limits[0] or max(requests) > limits[1]:
            warnings.append(name + "_outside_validation")


def parse_protocol(config, qualification=None):
    if isinstance(config, (str, Path)):
        path = Path(config).absolute()
        config, base = load(path), path.parent
    else:
        config, base = deepcopy(config), Path.cwd()
    _known(config, "schema_version structure model committee disagreement_eV_A protocol stages temperatures_K seeds "
           "sample_every timestep_fs equilibration_steps production_steps pressure_GPa relax_steps fmax_eV_A "
           "checkpoint_every analysis", "MLMD")
    require(config.get("schema_version", 1) == 1, "Unknown MLMD schema")
    canonical(config)
    stages = _stages(config)
    temperatures, seeds = config.get("temperatures_K", [300.]), config.get("seeds", [42])
    require(isinstance(temperatures, list) and temperatures and all(_positive(t) for t in temperatures)
            and len(set(temperatures)) == len(temperatures), "Choose distinct, positive temperatures in K")
    require(isinstance(seeds, list) and seeds and all(type(s) is int and 0 <= s < 2**64 for s in seeds)
            and len(set(seeds)) == len(seeds), "Choose distinct unsigned trajectory seeds")
    require(_count(config.get("checkpoint_every", 1000)) and _positive(config.get("disagreement_eV_A", .25)),
            "Set a positive checkpoint interval and committee threshold")
    atoms, structure_pin = _structure(base / config["structure"])
    elements = set(atoms.get_chemical_symbols())
    if "analysis" in config:
        analysis = config["analysis"]
        _known(analysis, "species discard_fs ballistic_fs fit_start_fs fit_stop_fs", "analysis")
        require(analysis.get("species") in elements, "Choose a carrier species present in the structure")
        require(all(type(value) in (int, float) and math.isfinite(value) and value >= 0
                    for key, value in analysis.items() if key != "species"), "Invalid analysis time (fs)")
        last = stages[-1]
        interval = last["sample_every"] * last["timestep_fs"]
        frames = 1 + last["steps"] // last["sample_every"] - math.ceil(analysis.get("discard_fs", 0.) / interval)
        require(frames >= 2, "Too few retained production frames")
        if "fit_start_fs" in analysis or "fit_stop_fs" in analysis:
            require(0 <= analysis.get("fit_start_fs", -1) < analysis.get("fit_stop_fs", -1)
                    <= frames // 4 * interval, "Invalid MSD lag window")
    warnings = []
    models = []
    committee = config.get("committee", [])
    require(isinstance(committee, list), "Expected a list of committee checkpoints")
    for i, entry in enumerate([config["model"], *committee]):
        _known(entry, "backend device task weights sha256 head modal", "model")
        backend = entry.get("backend")
        if backend == "replay":
            require(not committee and set(entry) == {"backend"} and qualification is None,
                    "Replay uses a synthetic calculator without model credentials")
            models.append(dict(backend=backend, sha256=None))
            warnings.append("synthetic_replay")
            continue
        model = {"device": "cpu", "task": "ef", **entry}
        validate_model(backend, model)
        model["weights"] = str(base / model["weights"])
        _, pin = model_source(model["weights"], strict=True)
        require(entry.get("sha256", pin) == pin, "Input SHA-256 differs from the approved checkpoint")
        model["sha256"] = pin
        if i:
            require(all(model.get(k) == models[0].get(k) for k in ("backend", "head", "modal"))
                    and pin not in {m["sha256"] for m in models}, "Committee needs distinct, compatible checkpoints")
        else:
            _scope(model, elements, temperatures, stages, qualification, warnings)
        models.append(model)
    identity = dict(version=__version__, config=config, qualification=qualification, structure_sha256=structure_pin,
                    model_sha256=models[0]["sha256"], committee_sha256=[item["sha256"] for item in models[1:]])
    return atoms, models, dict(backend=models[0]["backend"], stages=stages, warnings=warnings,
                               branches=[{"temperature_K": t, "seed": s} for t in temperatures for s in seeds],
                               structure_sha256=structure_pin, model_sha256=models[0]["sha256"],
                               identity_sha256=hashlib.sha256(canonical(identity)).hexdigest()), config


def check_mlmd(config, *, qualification=None):
    """Validate the inputs and approved bytes without opening a checkpoint or inventing a runtime test."""
    return parse_protocol(config, qualification)[2]
