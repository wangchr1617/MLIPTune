"""Import periodic EXTXYZ structures and reference labels into a portable project."""
from collections.abc import Mapping
from hashlib import sha256
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ase.io import iread

from . import acquisition, iteration, samplers, training
from .backends import get_backend
from .example import reference
from .manifest import (
    checked_label, digest, geometry, geometry_id, load, paths_overlap, protected_files, require,
    same_path, save, write_geometry,
)
from .oracles import get_oracle
from .recipes import periodic
from .splits import register_groups, source_groups, validate_groups
from .trust import copy_checkpoint, publish_directory, service_mode


def reference_files(directory, *, protected=None):
    records = {}
    if directory is None:
        return records
    root = Path(directory)
    require(root.is_dir() or root.is_file(), f"Reference label source is missing: {root}")
    paths = sorted(root.rglob("*.json")) if root.is_dir() else [root]
    for path in paths:
        if protected and protected(path):
            continue
        payload = path.read_bytes()
        item = json.loads(payload)
        if not isinstance(item, dict) or not {"geometry_id", "energy", "forces"} <= item.keys():
            continue
        identity = item["geometry_id"]
        if identity in records:
            require(item == records[identity][0], f"Conflicting labels for geometry {identity}")
        else:
            records[identity] = (item, path, sha256(payload).hexdigest())
    require(records or protected, f"No MLIPTune reference label records in {root}")
    return records


def sealed_manifest(path):
    """Register an externally validated seal from its metadata alone."""
    payload = Path(path).read_bytes()
    entries = json.loads(payload)
    require(isinstance(entries, list) and entries, "The sealed evaluation manifest must be a nonempty list")
    records, labels = {}, set()
    for entry in entries:
        require(isinstance(entry, dict), "Invalid sealed evaluation manifest row")
        identity, label, checksum = (entry.get(key) for key in ("geometry_id", "label", "label_sha256"))
        require(all(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)
                    for value in (identity, checksum)), "Invalid sealed evaluation geometry ID or label digest")
        require(isinstance(label, str) and label and "\x00" not in label and not Path(label).is_absolute()
                and ".." not in Path(label).parts and Path(label) != Path("."),
                "Sealed evaluation label must be a relative file path without traversal")
        label = Path(label).as_posix()
        require(identity not in records and label not in labels, "Repeated geometry or label in sealed evaluation manifest")
        records[identity] = {"label": label, "label_sha256": checksum}
        labels.add(label)
    return records, sha256(payload).hexdigest()


def geometry_frames(path):
    species = explicit_ids = None
    for atoms in iread(path, index=":", format="extxyz"):
        has_ids = atoms.has("atom_id")
        if explicit_ids is None:
            explicit_ids = has_ids
            species = atoms.numbers.copy()
        require(has_ids == explicit_ids, f"Mixed atom_id presence in {path}")
        if not has_ids:
            require(np.array_equal(species, atoms.numbers),
                    f"Atom order or composition changed without atom_id in {path}")
            atoms.new_array("atom_id", np.arange(1, len(atoms) + 1, dtype=int))
        yield atoms


def toml_table(name, fields):
    return "[" + name + "]\n" + "\n".join(
        f"{json.dumps(key)} = {json.dumps(value, ensure_ascii=False, allow_nan=False)}"
        for key, value in fields.items())


def _sampling_options(sampling, velocity_seed, budget, backend):
    if sampling is None:
        require(velocity_seed is None, "velocity_seed requires iterative_md")
        return {"strategy": "trajectory_pool", "allow_labeled_pool": True}, None
    allowed = {"strategy", "steps", "rounds", "min_rounds", "total_label_budget", "sample_every",
               "ensemble", "temperature_K", "timestep_fs", "pressure_GPa", "workers"}
    require(backend != "replay" and isinstance(sampling, Mapping)
            and sampling.get("strategy") == "iterative_md" and set(sampling) <= allowed,
            "Supply only supported iterative_md settings for a real model")
    options = dict(sampling)
    iteration.configure({"sampling": options, "label_budget": budget})
    seed = 867294 if velocity_seed is None else velocity_seed
    require(type(seed) is int and 0 <= seed < 2**64, "Invalid MD velocity_seed")
    require("pressure_GPa" not in options or options.get("ensemble") == "npt",
            "Pressure requires the NPT ensemble")
    return options, seed


def import_project(output, trajectories, *, development=(), evaluation=(), labels=None,
                   weights=None, backend=None, head=None, modal=None, cp2k_assets=None, reference_protocol=None,
                   oracle="cp2k", vasp_potcar=None, valence=None, budget=8, force_gate=.15, pair_gate=.15,
                   sealed_evaluation=False, evaluation_manifest=None, device="cpu", profiles=None,
                   epochs=None, batch_size=None, energy_weight=None, stress_weight=None, stress_gate=None,
                   sampling=None, velocity_seed=None, ensemble_seeds=None, ensemble_bootstrap=None,
                   committee_top_fraction=None):
    """Prepare a project without opening or making up an independent split."""
    require(type(sealed_evaluation) is bool, "sealed_evaluation must be a boolean")
    require(evaluation_manifest is None or sealed_evaluation,
            "--evaluation-manifest requires --sealed-evaluation")
    require(not sealed_evaluation or (evaluation and (labels or evaluation_manifest)),
            "--sealed-evaluation requires evaluation geometries and external labels or a manifest")
    output = Path(output).resolve()
    require(not output.exists(), f"Project output already exists: {output}")
    require(type(budget) is int and budget > 0, "Use a positive label budget")
    require(all(type(x) in (int, float) and np.isfinite(x) and x > 0 for x in (force_gate, pair_gate)),
            "Use positive finite energy-pair and force gates")
    weights = Path(weights) if weights else None
    real = weights is not None
    require(not backend or real, "A real backend requires --weights")
    backend = (backend or "matris") if real else "replay"
    require(isinstance(device, str) and (device == "cpu" or real and re.fullmatch(r"cuda(?::(?:0|[1-9][0-9]*))?", device)),
            "Choose cpu, cuda or cuda:N for a real model")
    gates = {"pair_eV": pair_gate, "force_eV_A": force_gate}
    if stress_gate is not None:
        require(type(stress_gate) in (int, float) and np.isfinite(stress_gate) and stress_gate > 0,
                "Use a finite positive stress gate")
        gates["stress_eV_A3"] = stress_gate
    options = dict(epochs=epochs, batch_size=batch_size, energy_weight=energy_weight,
                   stress_weight=stress_weight, ensemble_bootstrap=ensemble_bootstrap)
    train = {key: value for key, value in options.items() if value is not None}
    for name, values in (("profiles", profiles), ("ensemble_seeds", ensemble_seeds)):
        if values is not None:
            require(isinstance(values, (list, tuple)), f"Specify a sequence for {name}")
            train[name] = list(values)
    require(not train or real, "Training options require a real model")
    training.options(backend, train, gates=gates)
    seeds = acquisition.ensemble_seeds({"training": train}, backend)
    sampling, velocity_seed = _sampling_options(sampling, velocity_seed, budget, backend)
    if committee_top_fraction is not None:
        require(seeds and velocity_seed is not None, "Relative committee selection requires iterative_md and seeds")
        acquisition.settings({"training": train, "sampling": sampling, "model": {"device": device},
                              "selection": {"top_fraction": committee_top_fraction}}, backend)
    require(backend != "sevennet" or head is None, "MACE heads do not apply to SevenNet")
    if modal is not None:
        from .backends import validate_modal
        require(real, "A modal requires a native checkpoint")
        validate_modal(backend, modal)
    require(head is None or isinstance(head, str) and head.strip(), "Invalid checkpoint head")
    reference_oracle = get_oracle({"oracle": oracle})
    require(vasp_potcar is None or oracle == "vasp", "--vasp-potcar requires --oracle vasp")
    require(cp2k_assets is None or oracle == "cp2k", "--cp2k-assets requires --oracle cp2k")
    roles = {"train": trajectories, "development": development, "evaluation": evaluation}
    paths = {role: [Path(path).resolve() for path in sources] for role, sources in roles.items()}
    flat = [path for sources in paths.values() for path in sources]
    require(paths["train"] and len(flat) == len(set(flat)), "Provide distinct EXTXYZ files for each input")
    require(not any(path.name == "candidates.extxyz" and (path.parent / "feedback.json").exists()
                    for path in flat), "Recoil candidates require separate review before project import")
    sources = {}
    require(not (real and service_mode() and sealed_evaluation and not evaluation_manifest),
            "Service-side sealed evaluation requires an external manifest")
    external_root = None
    if sealed_evaluation and labels:
        source = Path(labels).resolve()
        external_root = source if source.is_dir() else source.parent
    attestations = None
    if evaluation_manifest:
        attestations, seal_sha = sealed_manifest(evaluation_manifest)
        sources[str(Path(evaluation_manifest).resolve())] = seal_sha
    protected = None
    if attestations and external_root:
        protected = protected_files(external_root / row["label"] for row in attestations.values())
        require(not any(protected(path) for path in [*flat, weights, reference_protocol, vasp_potcar] if path),
                "Independent label cannot be used as project input")
    sources.update({str(path): digest(path) for path in flat})
    references = reference_files(labels, protected=protected)
    if reference_protocol:
        declaration = load(reference_protocol)
        overrides = declaration.get(oracle, {})
        declared = declaration.get("reference_protocol", overrides or declaration)
        require(all(declared[key] == overrides[key] for key in declared.keys() & overrides.keys()),
                "Reference protocol cannot be overwritten by project settings")
        settings = declared | overrides
        sources[str(Path(reference_protocol).resolve())] = digest(reference_protocol)
    else:
        settings = {}
    protocol_root = Path(reference_protocol).resolve().parent if reference_protocol else Path.cwd()
    imported_assets = reference_oracle.import_assets(settings, cp2k_assets or vasp_potcar, protocol_root, real)
    if oracle == "vasp" and valence:
        settings["valence"] = dict(settings.get("valence", {}), **valence)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "project"
        files = stage / "frames"
        files.mkdir(parents=True)
        inventory = dict(branches=[], replay=[], development=[], evaluation=[], replay_pairs=[])
        tracked, pending, labels_used, missing_labels = {}, [], [], []
        if sealed_evaluation:
            inventory["sealed_evaluation"] = True
        boundary, elements = None, set()
        split_ids, group_owners = {}, {}
        seen_open = []
        sealed_paths, external_digests = set(), {}
        for role, inputs in paths.items():
            for index, path in enumerate(inputs, 1):
                group = f"{role}-{index:03d}"
                windows = []
                provenance = set()
                first = None
                for frame, atoms in enumerate(geometry_frames(path)):
                    frame_groups = source_groups(atoms.info)
                    register_groups(group_owners, frame_groups, role)
                    provenance.update(frame_groups)
                    key = f"{group}-{frame:06d}"
                    relative = f"frames/{key}.extxyz"
                    write_geometry(stage / relative, atoms)
                    stable = geometry(stage / relative)
                    periodic.check_state(stable, {"id": key})
                    pbc = "XYZ" if stable.pbc[2] else "XY"
                    require(boundary is None or pbc == boundary, "Use one reference periodicity per project")
                    boundary = pbc
                    composition = stable.get_chemical_formula()
                    elements.update(stable.get_chemical_symbols())
                    identity = geometry_id(stable)
                    require(split_ids.setdefault(identity, role) == role, f"Geometry crosses data splits: {key}")
                    if sealed_evaluation:
                        if role == "evaluation":
                            require(not any(paths_overlap(stable, previous, 1e-5, ignore_ids=True)
                                            for previous in seen_open), f"Geometry crosses data splits: {key}")
                        else:
                            seen_open.append(stable)
                    tracked[relative] = digest(stage / relative)
                    if first is None:
                        first = stable
                    branch = group if same_path(first, stable) else key
                    row = dict(id=key, recipe=composition, geometry=relative,
                               trajectory_group=group, branch=branch, window=frame)
                    if frame_groups:
                        row["split_groups"] = [list(pair) for pair in sorted(frame_groups)]
                    if role == "train":
                        windows.append(relative)
                    if role == "evaluation" and attestations is not None:
                        require(not getattr(atoms.calc, "results", {}),
                                "Sealed evaluation trajectories must contain geometry only")
                        require(identity in attestations, f"Missing sealed evaluation manifest entry for {key}")
                        row.update(attestations.pop(identity))
                        inventory[role].append(row)
                        continue
                    archived = references.get(identity)
                    if sealed_evaluation and role == "evaluation":
                        require(archived is not None, f"Missing external sealed evaluation label for {key}")
                    if archived:
                        raw, source, source_sha = archived
                        require(not real or raw.get("backend") != "replay", "Synthetic labels cannot be used as DFT")
                        require(not real or isinstance(raw.get("reference_protocol"), dict),
                                f"Reference protocol is missing: {source}")
                        if real and not settings:
                            settings = raw["reference_protocol"]
                        digests = external_digests if sealed_evaluation and role == "evaluation" else sources
                        digests[str(source.resolve())] = source_sha
                        if real:
                            labels_used.append((key, raw, reference_oracle.import_asset_hashes(imported_assets, stable)))
                    else:
                        results = getattr(atoms.calc, "results", {})
                        source_sha = sources[str(path)]
                        raw = None
                        if "forces" in results and ("free_energy" in results or "energy" in results):
                            require(not real, "Real embedded labels lack verified provenance. Supply the original "
                                    "MLIPTune JSON receipts or provide clean geometries for new DFT labels")
                            raw = dict(energy=float(results.get("free_energy", results.get("energy"))),
                                       forces=np.asarray(results["forces"]).tolist(),
                                       geometry_id=identity, atom_ids=stable.arrays["atom_id"].tolist(),
                                       energy_quantity="electronic_free_energy",
                                       energy_unit="eV", force_unit="eV/angstrom")
                        elif role != "train" and not real:
                            raw = reference(stable)
                    if raw is None:
                        if role != "train":
                            missing_labels.append(key)
                        continue
                    checked_label(raw, stable, require_stress=real and settings.get("stress") is True)
                    if sealed_evaluation and role == "evaluation":
                        absolute = source.resolve()
                        require(absolute.is_relative_to(external_root),
                                f"Sealed evaluation label escapes the external directory: {source}")
                        label = absolute.relative_to(external_root).as_posix()
                        require(label not in sealed_paths, f"Repeated sealed evaluation label: {label}")
                        sealed_paths.add(label)
                        row.update(label=label, label_sha256=source_sha)
                        inventory[role].append(row)
                        continue
                    location = f"{'holdout' if role == 'evaluation' else 'references'}/{key}.json"
                    dest = stage / location
                    dest.parent.mkdir(exist_ok=True)
                    save(dest, dict(raw, imported_source_sha256=source_sha))
                    row.update(label=location, label_sha256=digest(dest))
                    tracked[location] = row["label_sha256"]
                    if role == "train":
                        row.update(data_role="target", network=group)
                        inventory["replay"].append(row)
                    else:
                        inventory[role].append(row)
                require(first is not None, f"No EXTXYZ structures in {path}")
                if role == "train":
                    item = dict(id=group, trajectory_group=group, recipe="periodic",
                                split_groups=[list(pair) for pair in sorted(provenance)])
                    if velocity_seed is None:
                        item["windows"] = windows
                    else:
                        require(len(windows) == 1, "Each iterative_md input file must contain one seed")
                        item.update(seed=windows[0], velocity_seed=velocity_seed + index - 1)
                    inventory["branches"].append(item)
        if velocity_seed is not None:
            samplers.md_trajectory_settings("iterative_md", sampling, inventory["branches"])
        validate_groups(inventory)
        require(not attestations, "Sealed evaluation manifest contains unmatched geometries")
        require(boundary is not None, "No periodic structures were imported")
        if not paths["evaluation"]:
            pending.append("an independent --evaluation trajectory")
        settings, missing_options = reference_oracle.configure_import(settings, boundary, elements, valence or {})
        pending.extend(missing_options)
        spec = reference_oracle.reference_protocol(settings, periodic)
        stress = spec.get("stress") is True
        require(not (stress_weight or stress_gate) or stress, f"Stress options require {oracle}.stress = true")
        if stress or sampling.get("ensemble") == "npt":
            require(real and get_backend(backend).supports_stress and boundary == "XYZ",
                    "Stress and NPT require an XYZ periodic stress-capable model")
        for key, raw, asset_hashes in labels_used:
            require(raw["reference_protocol"] == spec and raw.get("asset_hashes") == asset_hashes,
                    f"Reference protocol or {oracle.upper()} assets differ for {key}")
        model = {"coefficient": .10}
        if real:
            assets = stage / "assets"
            assets.mkdir()
            weight_name = "starting" + get_backend(backend).suffix
            copy_checkpoint(weights, assets / weight_name)
            model = {"backend": backend, "device": device, "weights": "assets/" + weight_name,
                     "sha256": digest(assets / weight_name)}
            if stress or sampling.get("ensemble") == "npt":
                model["task"] = "efs"
            if head:
                model["head"] = head
            if modal is not None:
                model["modal"] = modal
        fields, tables = reference_oracle.export_import_settings(settings, spec, imported_assets, stage, real)
        header = (f'schema_version = 1\nrecipe = "periodic"\nmode = "{("real" if real else "replay")}"\n'
                  f'inventory = "inventory.json"\nlabel_budget = {budget}\n')
        if oracle != "cp2k":
            header += f'oracle = "{oracle}"\n'
        text = [header, toml_table("model", model), toml_table(oracle, fields),
                *(toml_table(name, values) for name, values in tables.items()),
                toml_table("sampling", sampling), toml_table("gates", gates)]
        if train:
            text.append(toml_table("training", train))
        if committee_top_fraction is not None:
            text.append(toml_table("selection", {"top_fraction": committee_top_fraction}))
        if missing_labels:
            inventory["missing_reference_labels"] = missing_labels
            pending.extend(f"reference label for {key}" for key in missing_labels)
        for filename, sha in (sources | external_digests).items():
            require(digest(filename) == sha, f"Input changed during import: {filename}")
        save(stage / "inventory.json", dict(inventory, file_sha256=tracked))
        save(stage / "import.json", {"sources_sha256": sources, "artifacts_sha256": tracked,
                                     "requires": pending, "mode": "real" if real else "synthetic_replay"})
        (stage / "project.toml").write_text("\n\n".join(text) + "\n")
        publish_directory(stage, output)
    return {"config": str(output / "project.toml"), "inventory": str(output / "inventory.json"),
            "manifest": str(output / "import.json"), "requires": pending}
