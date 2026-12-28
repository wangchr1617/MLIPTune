"""Read-only checks for a project TOML, its inventory and referenced inputs."""

from collections import defaultdict
from difflib import get_close_matches
from itertools import combinations
import math
from pathlib import Path
import re
import stat
import tomllib
from typing import NotRequired, TypedDict

from ase.data import atomic_numbers

from . import acquisition, cp2k, samplers, training
from .backends import BACKENDS
from .manifest import child, digest, geometry, load, paths_overlap, token
from .oracles import vasp
from .recipes import DEFAULT, RECIPES


class _Issue(TypedDict):
    field: str
    message: str
    suggestion: NotRequired[str]


class _Report(TypedDict):
    config: str
    passed: bool
    issues: list[_Issue]


_TABLE_KEYS = {
    "": "schema_version recipe mode oracle inventory label_budget allow_unconverged trigger_energy_eV "
        "trigger_force_eV_A model cp2k vasp sampling selection training gates",
    "model": "backend device weights sha256 task head modal coefficient",
    "gates": "pair_eV force_eV_A directional_eV_A stress_eV_A3 energy_eV_per_atom "
             "direction_resolution_eV_A regression_pair_eV regression_force_eV_A",
    "sampling": "strategy allow_labeled_pool mode_indices difference_step_A amplitude_A steps sample_every "
                "timestep_fs temperature_K ensemble friction_fs_inv min_distance_A max_force_eV_A "
                "max_energy_change_eV_per_atom thermostat_damping_fs barostat_damping_fs min_volume_ratio "
                "max_volume_ratio max_abs_pressure_GPa pressure_GPa workers rounds adaptive "
                "min_rounds total_label_budget",
    "selection": "strategy top_k top_fraction min_force_std_eV_A focus_elements focus_radius_A members",
    "training": "strategy profiles epochs seed lr pair_weight batch_size grad_accum_steps lr_schedule "
                "weight_decay graph_cache energy_weight stress_weight energy_alignment energy_e0 l2_strength "
                "l2_reduction replay_head replay_weight memory_mode loss_normalization loss_type huber_delta "
                "ensemble_seeds ensemble_bootstrap",
    "cp2k": "asset_dir executable periodic cutoff rel_cutoff eps_scf elements sha256 "
            "charge multiplicity uks kpoints gamma_centered stress stress_method stress_order "
            "stress_unit stress_sign functional energy_quantity temperature",
    "vasp": "oracle executable functional periodic energy_quantity kpoints kspacing gamma_centered stress valence "
            + " ".join(sorted(set(vasp.PARAMETER_DEFAULTS) | vasp.ASSET_FIELDS | set(vasp.STRESS))),
}


def _text(value):
    return isinstance(value, str) and bool(value.strip()) and "\x00" not in value


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _finite(value):
    return type(value) is float and math.isfinite(value) or type(value) is int and value.bit_length() <= 1023


def _positive(value):
    return _finite(value) and value > 0


def _nonnegative(value):
    return _finite(value) and value >= 0


def _positive_integer(value):
    return type(value) is int and value > 0


def _boolean(value):
    return type(value) is bool


def _mesh(value):
    return isinstance(value, list) and len(value) == 3 and all(map(_positive_integer, value))


class _Check:
    def __init__(self, root: Path):
        self.root = root
        self.issues: list[_Issue] = []
        self.protected: set[Path] = set()
        self.protected_inodes: set[tuple[int, int]] = set()
        self.hashes: dict[Path, str] = {}

    def add(self, field, message, suggestion=None):
        issue = {"field": field, "message": message}
        if suggestion is not None:
            issue["suggestion"] = suggestion
        if issue not in self.issues:
            self.issues.append(issue)

    def allowed(self, data, field, keys):
        keys = sorted(keys)
        for key in sorted(data.keys() - set(keys)):
            near = get_close_matches(key, keys, n=1)
            prefix = f"{field}." if field else ""
            self.add(prefix + key, "Unknown setting.", prefix + near[0] if near else None)

    def table(self, data, key, field=None, *, required=False):
        field = field or key
        if key not in data:
            if required:
                self.add(field, "Required table is missing.", f"Add [{field}].")
            return {}
        value = data[key]
        if not isinstance(value, dict):
            self.add(field, "Expected a table.")
            return {}
        return value

    def fields(self, data, prefix, keys, accepts, expectation, *, required=False):
        for key in keys.split():
            field = f"{prefix}.{key}" if prefix else key
            if key in data:
                if not accepts(data[key]):
                    self.add(field, f"Expected {expectation}.")
            elif required:
                self.add(field, f"Required field is missing. Set {field} to {expectation}.")

    def validate(self, field, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (ValueError, OSError, TypeError, KeyError, IndexError, RuntimeError, OverflowError) as error:
            message = str(error) or type(error).__name__
            if isinstance(error, KeyError):
                message = f"Missing required setting or record {message}."
            self.add(field, message)

    def resolve(self, value, field, *, external=False):
        if not _text(value):
            self.add(field, "Set a nonempty file or directory path.")
            return None
        try:
            return (self.root / value).resolve() if external else child(self.root, value)
        except (OSError, ValueError, RuntimeError) as error:
            self.add(field, f"Invalid path {value!r}: {error}.")
            return None

    def protect(self, paths):
        for path in paths:
            self.protected.add(path)
            try:
                info = path.stat()
            except OSError:
                continue
            self.protected_inodes.add((info.st_dev, info.st_ino))

    def file(self, path, field, *, external=False):
        if path is None:
            return False
        info = None
        try:
            info = path.stat()
        except FileNotFoundError:
            pass
        except OSError as error:
            self.add(field, f"Cannot access {path}: {error}.")
            return False
        if path in self.protected or info and (info.st_dev, info.st_ino) in self.protected_inodes:
            self.add(field, f"Independent label cannot be used as an input: {path}.")
            return False
        if info and stat.S_ISREG(info.st_mode):
            return True
        self.add(field, f"File is missing or is not a regular file: {path}.",
                 "Run preflight on a host that can access the external POTCAR." if external else None)
        return False

    def hash(self, path, field, checksum):
        if not _sha(checksum):
            self.add(field, "Set the expected SHA-256 to 64 lowercase hexadecimal characters.")
            return
        if path is None:
            return
        if path not in self.hashes:
            current = self.validate(field, digest, path)
            if current is None:
                return
            self.hashes[path] = current
        if self.hashes[path] != checksum:
            self.add(field, f"SHA-256 mismatch for {path}. Expected {checksum}; found {self.hashes[path]}.",
                     "Restore the expected file or record the digest of the intended file.")

    def bad(self, prefix):
        return any(item["field"] == prefix or item["field"].startswith(prefix + ".")
                   for item in self.issues)


def _choice(check, data, prefix, key, options, default=None, *, required=False):
    check.fields(data, prefix, key, lambda value: isinstance(value, str) and value in options,
                 "one of " + ", ".join(options), required=required)
    value = data.get(key, default)
    return value if isinstance(value, str) and value in options else None


def _model(check, settings, prefix, backend, *, require_device=True):
    check.allowed(settings, prefix, _TABLE_KEYS["model"].split())
    check.fields(settings, prefix, "device", _text, "a nonempty ASE model device", required=require_device)
    if "modal" in settings:
        from .backends import validate_modal
        check.validate(prefix + ".modal", validate_modal, backend, settings["modal"])
    if backend == "sevennet" and "head" in settings:
        check.add(prefix + ".head", "MACE heads do not apply to SevenNet.")
    if backend == "mace":
        check.fields(settings, prefix, "head", _text, "the exact MACE checkpoint head")
    task = _choice(check, settings, prefix, "task", ("ef", "efs"), "ef")
    if task == "efs" and backend in BACKENDS and not BACKENDS[backend].supports_stress:
        check.add(prefix + ".task", f"The {backend} backend does not support the efs task.")
    path = check.resolve(settings.get("weights"), prefix + ".weights")
    available = check.file(path, prefix + ".weights")
    check.hash(path if available else None, prefix + ".sha256", settings.get("sha256"))


def _cp2k_settings(check, settings, recipe):
    check.fields(settings, "cp2k", "cutoff rel_cutoff eps_scf", _positive, "a finite positive number")
    check.fields(settings, "cp2k", "charge", lambda value: type(value) is int, "an integer")
    check.fields(settings, "cp2k", "multiplicity", _positive_integer, "a positive integer")
    check.fields(settings, "cp2k", "uks gamma_centered stress", _boolean, "true or false")
    check.fields(settings, "cp2k", "executable", _text, "a command or executable path")
    check.fields(settings, "cp2k", "kpoints", _mesh, "three positive integers")
    boundaries = ("XY",) if recipe and recipe.name == DEFAULT else ("XY", "XYZ")
    boundary = _choice(check, settings, "cp2k", "periodic", boundaries, boundaries[0] if len(boundaries) == 1 else "XYZ")
    if boundary == "XY" and _mesh(settings.get("kpoints")) and settings["kpoints"][2] != 1:
        check.add("cp2k.kpoints", "The nonperiodic Z axis requires one k-point.")
    if "gamma_centered" in settings and "kpoints" not in settings:
        check.add("cp2k.gamma_centered", "Set cp2k.kpoints when specifying gamma centering.")
    multiplicity = settings.get("multiplicity", 1)
    if settings.get("uks") is False and _positive_integer(multiplicity) and multiplicity > 1:
        check.add("cp2k.uks", "A multiplicity above one requires UKS.", "Set cp2k.uks = true.")
    if settings.get("stress") is True and boundary == "XY":
        check.add("cp2k.stress", "Analytical stress requires XYZ periodicity.")
    for key, value in {
        "functional": "PBE-D3(BJ)", "energy_quantity": "electronic_free_energy", "temperature": 300.,
    }.items():
        if key in settings and settings[key] != value:
            check.add(f"cp2k.{key}", f"The CP2K reference uses {value!r}.")
    for key, value in cp2k._stress_convention().items():
        if key in settings and (settings.get("stress") is not True or settings[key] != value):
            check.add(f"cp2k.{key}", f"This stress setting requires cp2k.stress = true and the value {value!r}.")

    elements = check.table(settings, "elements", "cp2k.elements")
    fallback = getattr(recipe, "VALENCE", {})
    valence = dict(fallback)
    for symbol in sorted(elements):
        field = f"cp2k.elements.{symbol}"
        if atomic_numbers.get(symbol, 0) <= 0:
            check.add(field, "Expected a chemical element symbol.")
        element = check.table(elements, symbol, field)
        check.allowed(element, field, {"valence", "basis", "potential"})
        check.fields(element, field, "valence", _positive_integer, "a positive integer",
                     required=symbol not in fallback and isinstance(elements[symbol], dict))
        check.fields(element, field, "basis potential", _text, "a nonempty CP2K name")
        if "valence" in element:
            valence[symbol] = element["valence"]
    return boundary, valence


def _cp2k_assets(check, settings, real):
    checksums = check.table(settings, "sha256", "cp2k.sha256", required=real)
    check.allowed(checksums, "cp2k.sha256", cp2k.ASSETS)
    if not real and "asset_dir" not in settings and not checksums:
        return
    directory = check.resolve(settings.get("asset_dir"), "cp2k.asset_dir")
    if directory is not None:
        try:
            if not directory.is_dir():
                check.add("cp2k.asset_dir", f"CP2K asset directory is missing: {directory}.")
                directory = None
        except OSError as error:
            check.add("cp2k.asset_dir", f"Cannot access {directory}: {error}.")
            directory = None
    for name in cp2k.ASSETS:
        checksum = f"cp2k.sha256.{name}"
        field = f"cp2k.asset_dir.{name}"
        # Run.initialize accepts symlinks inside the declared asset directory.
        path = check.resolve(str(directory / name), field, external=True) if directory else None
        available = check.file(path, field)
        check.hash(path if available else None, checksum, checksums.get(name))


def _vasp_settings(check, settings):
    _choice(check, settings, "vasp", "periodic", ("XYZ",), "XYZ")
    for key, value in {"oracle": "vasp", "functional": "PBE", "energy_quantity": "electronic_free_energy"}.items():
        _choice(check, settings, "vasp", key, (value,), value)
    check.fields(settings, "vasp", "encut ediff sigma kspacing", _positive, "a finite positive number")
    check.fields(settings, "vasp", "nelm", lambda value: type(value) is int and value >= 3, "an integer of at least 3")
    check.fields(settings, "vasp", "ispin", lambda value: type(value) is int and value in (1, 2), "1 or 2")
    check.fields(settings, "vasp", "ismear", lambda value: type(value) is int and value in (-5, -1, 0, 1, 2),
                 "one of -5, -1, 0, 1, 2")
    check.fields(settings, "vasp", "charge", lambda value: type(value) is int, "an integer")
    check.fields(settings, "vasp", "kpoints", _mesh, "three positive integers")
    check.fields(settings, "vasp", "gamma_centered stress", _boolean, "true or false")
    check.fields(settings, "vasp", "executable", _text, "a command or executable path")
    if "kpoints" in settings and "kspacing" in settings:
        check.add("vasp.kpoints", "Choose one mesh option.", "Remove vasp.kpoints or vasp.kspacing.")
    for key, value in vasp.STRESS.items():
        if key in settings and (settings.get("stress") is not True or settings[key] != value):
            check.add(f"vasp.{key}", f"This stress setting requires vasp.stress = true and the value {value!r}.")

    valence = check.table(settings, "valence", "vasp.valence")
    for symbol, value in sorted(valence.items()):
        if atomic_numbers.get(symbol, 0) <= 0 or not _positive(value):
            check.add(f"vasp.valence.{symbol}", "Use an element symbol and a finite positive valence.")
    if settings.get("charge") and not valence:
        check.add("vasp.valence", "A charged calculation needs the valence for each element in the inventory.")
    return valence


def _vasp_assets(check, settings):
    components = check.table(settings, "potcars", "vasp.potcars")
    single = "potcar" in settings
    if single == bool(components):
        check.add("vasp.potcar", "Declare a single POTCAR or a nonempty [vasp.potcars] element table.")
    if components and {"potcar_sha256", "potcar_elements"} & settings.keys():
        check.add("vasp.potcars", "Remove the single-file POTCAR settings when using an element table.")
    order = settings.get("potcar_elements")
    if order is not None and not (
        isinstance(order, list) and order and all(isinstance(item, str) and atomic_numbers.get(item, 0) > 0
                                                  for item in order) and order == sorted(set(order))
    ):
        check.add("vasp.potcar_elements", "Use unique element symbols in alphabetical POSCAR order.")
    def asset(value, field, checksum, checksum_field):
        if isinstance(value, str) and any(ch in value for ch in "\t\n\r"):
            check.add(field, "POTCAR paths cannot contain tabs or newlines.")
            path = None
        else:
            path = check.resolve(value, field, external=True)
        available = check.file(path, field, external=True)
        check.hash(path if available else None, checksum_field, checksum)

    if single:
        asset(settings["potcar"], "vasp.potcar", settings.get("potcar_sha256"), "vasp.potcar_sha256")
    for symbol in sorted(components):
        field = f"vasp.potcars.{symbol}"
        if atomic_numbers.get(symbol, 0) <= 0:
            check.add(field, "Expected a chemical element symbol.")
        entry = check.table(components, symbol, field)
        check.allowed(entry, field, {"path", "sha256"})
        asset(entry.get("path"), field + ".path", entry.get("sha256"), field + ".sha256")


def _inventory(check, data, real, *, needs_seed, adaptive, default_recipe):
    if not isinstance(data, dict):
        check.add("inventory", "Expected a JSON object.")
        return [], []
    if data.get("missing_reference_labels"):
        check.add("inventory.missing_reference_labels",
                  "Reference labels are missing. Prepare the project with all development and evaluation labels.")
    if "sealed_evaluation" in data and not _boolean(data["sealed_evaluation"]):
        check.add("inventory.sealed_evaluation", "Expected true or false.")
    sealed = data.get("sealed_evaluation") is True
    required = {"branches", "evaluation"}
    if adaptive:
        required.add("development")
    rows = {}
    for name in ("branches", "replay", "development", "evaluation"):
        field = f"inventory.{name}"
        value = data.get(name, [])
        rows[name] = []
        if not isinstance(value, list):
            check.add(field, "Expected a list of records.")
            continue
        if name in required and not value:
            check.add(field, f"At least one {name} record is required.")
        for index, row in enumerate(value):
            location = f"{field}[{index}]"
            if isinstance(row, dict):
                rows[name].append((location, row))
            else:
                check.add(location, "Expected a JSON object.")
    from .splits import validate_groups

    check.validate("inventory", validate_groups, {key: [row for _, row in records] for key, records in rows.items()})
    checksums = check.table(data, "file_sha256", "inventory.file_sha256")

    independent = {}
    for field, row in rows["evaluation"]:
        name = row.get("label")
        path = check.resolve(name, field + ".label", external=sealed)
        if isinstance(name, str) and sealed and (Path(name).is_absolute() or ".." in Path(name).parts):
            check.add(field + ".label", "Use a relative path without traversal in the external evaluation root.")
        if path is not None:
            independent[field + ".label"] = path
        if real or sealed or "label_sha256" in row:
            check.fields(row, field, "label_sha256", _sha, "64 lowercase hexadecimal characters", required=True)
    if not real and not sealed:
        for field, path in independent.items():
            check.file(path, field)
    check.protect(independent.values())

    seen_ids, groups = set(), {}
    files = {}
    development_labels = []
    for name, records in rows.items():
        split = "train" if name in ("branches", "replay") else name
        for field, row in records:
            identity = check.validate(field + ".id", token, row.get("id"))
            if identity is not None:
                if identity in seen_ids:
                    check.add(field + ".id", f"Repeated identifier: {identity}.")
                seen_ids.add(identity)
            network = row.get("network")
            if not network and not default_recipe:
                network = row.get("trajectory_group") or row.get("branch") or identity
            for group, value in (("network", network), ("trajectory_group", row.get("trajectory_group"))):
                if group in row or group == "network":
                    if not _text(value):
                        check.add(field + "." + group, "Set a nonempty split group ID.")
                    else:
                        other = groups.setdefault((group, value), split)
                        if other != split:
                            check.add(field + "." + group, f"Group {value!r} appears in both {other} and {split} splits.")
            if name == "branches" and {"md_restart", "iteration_series"} & row.keys():
                check.add(field, "MD restart and iteration series are generated by MLIPTune.")
            if name == "branches" and not needs_seed:
                windows = row.get("windows")
                if not isinstance(windows, list) or not windows:
                    check.add(field + ".windows", "Provide a nonempty list of EXTXYZ window files.")
                    continue
                for index, value in enumerate(windows):
                    files[f"{field}.windows[{index}]"] = (split, value)
                continue
            geometry_key = "seed" if name == "branches" else "geometry"
            files[field + "." + geometry_key] = (split, row.get(geometry_key))
            if name in ("replay", "development"):
                development_labels.append((field + ".label", row.get("label")))
    excluded = data.get("protocol_exclusions", [])
    if isinstance(excluded, list):
        for index, value in enumerate(excluded):
            files[f"inventory.protocol_exclusions[{index}]"] = ("excluded", value)
    else:
        check.add("inventory.protocol_exclusions", "Expected a list of EXTXYZ paths.")
    for field, value in development_labels:
        path = check.resolve(value, field)
        if check.file(path, field) and value in checksums:
            check.hash(path, field, checksums[value])
    geometries = {}
    for field, (split, value) in files.items():
        path = check.resolve(value, field)
        if not check.file(path, field):
            continue
        if value in checksums:
            check.hash(path, field, checksums[value])
        if path not in geometries:
            geometries[path] = check.validate(field, geometry, path)
        files[field] = (split, value, geometries[path])
    return [row for _, row in rows["branches"]], [
        (field, *entry) for field, entry in files.items() if len(entry) == 3 and entry[2] is not None
    ]


def _geometry_checks(check, entries, *, recipe, oracle, boundary, ref, valence, npt):
    # Composition first avoids comparing unrelated cells. Exact and near-match
    # semantics remain the same as Run.initialize.
    grouped = defaultdict(lambda: defaultdict(dict))
    compositions = {}
    ignore_ids = recipe is not None and recipe.name == "periodic"
    for field, split, path, atoms in entries:
        symbols = tuple(sorted(atoms.get_chemical_symbols()))
        grouped[(symbols, tuple(atoms.pbc))][split].setdefault(path, (field, atoms))
        if split == "excluded":
            continue
        compositions.setdefault(symbols, (field, path))
        if boundary is not None and atoms.pbc.tolist() != cp2k.BOUNDARIES[boundary][0]:
            check.add(field, f"{oracle.upper()} periodicity {boundary} does not match geometry {path}.")
        if npt and not atoms.pbc.all() and boundary != "XYZ":
            check.add(field, f"NPT requires an XYZ-periodic geometry: {path}.")
        if oracle == "vasp" and atoms.cell.handedness < 0:
            check.add(field, f"VASP requires a right-handed cell: {path}.")

    for group in grouped.values():
        for (left_split, left), (right_split, right) in combinations(group.items(), 2):
            if "excluded" in {left_split, right_split} and "train" not in {left_split, right_split}:
                continue
            for left_path, (_, left_atoms) in left.items():
                for right_path, (field, right_atoms) in right.items():
                    if paths_overlap(left_atoms, right_atoms, 1e-5, ignore_ids=ignore_ids):
                        check.add(field, f"Geometry overlap between {left_split} ({left_path}) and "
                                         f"{right_split} ({right_path}).", "Keep each geometry in only one data split.")

    if oracle == "vasp":
        _vasp_compositions(check, compositions, ref, valence)
    elif oracle == "cp2k":
        _cp2k_compositions(check, compositions, ref, valence)


def _cp2k_compositions(check, compositions, ref, valence):
    missing = set().union(*map(set, compositions)) - valence.keys()
    for symbol in sorted(missing):
        check.add(f"cp2k.elements.{symbol}.valence", f"Missing CP2K valence for {symbol}.",
                  f"Declare valence under [cp2k.elements.{symbol}].")
    charge, multiplicity = ref.get("charge", 0), ref.get("multiplicity", 1)
    if type(charge) is not int or not _positive_integer(multiplicity):
        return
    unpaired = multiplicity - 1
    for symbols, (field, path) in compositions.items():
        if all(_positive_integer(valence.get(symbol)) for symbol in symbols):
            electrons = sum(valence[symbol] for symbol in symbols) - charge
            if electrons <= 0 or electrons < unpaired or (electrons - unpaired) % 2:
                check.add(field, f"CP2K charge and multiplicity disagree with {electrons} valence electrons in {path}.",
                          "Check cp2k.charge, cp2k.multiplicity and the element valences.")


def _vasp_compositions(check, compositions, ref, valence):
    charge = ref.get("charge", 0)
    if valence or charge:
        missing = set().union(*map(set, compositions)) - valence.keys()
        for symbol in sorted(missing):
            check.add(f"vasp.valence.{symbol}", f"Missing VASP valence for {symbol}.")
    for symbols, (field, path) in compositions.items():
        species = sorted(set(symbols))
        if type(charge) is int and all(_positive(valence.get(symbol)) for symbol in symbols):
            if sum(valence[symbol] for symbol in symbols) <= charge:
                check.add(field, f"VASP NELECT must be positive for {path}.", "Check vasp.charge and vasp.valence.")
        potcars = ref.get("potcars", {})
        if isinstance(potcars, dict) and potcars:
            for symbol in sorted(set(species) - potcars.keys()):
                check.add(f"vasp.potcars.{symbol}", f"Missing external POTCAR for {symbol}.")
        elif "potcar" in ref and ref.get("potcar_elements", species if len(species) == 1 else None) != species:
            check.add("vasp.potcar_elements", f"Combined POTCAR order must match the species in {path}: {species}.")


def _sampling_checks(check, config, sampling, strategy, branches):
    check.fields(sampling, "sampling", "adaptive allow_labeled_pool", _boolean, "true or false")
    if strategy == "phonon":
        check.fields(sampling, "sampling", "difference_step_A amplitude_A", _positive, "a finite positive number")
        indices = sampling.get("mode_indices", [0])
        if not (isinstance(indices, list) and indices and all(type(value) is int and value >= 0 for value in indices)
                and len(indices) == len(set(indices))):
            check.add("sampling.mode_indices", "Use distinct nonnegative integer indices.")
    if strategy not in ("parallel_md", "iterative_md"):
        return
    check.fields(sampling, "sampling", "steps", _positive_integer, "a positive integer", required=True)
    check.fields(sampling, "sampling", "workers sample_every", _positive_integer, "a positive integer")
    check.fields(sampling, "sampling", "timestep_fs temperature_K friction_fs_inv min_distance_A max_force_eV_A "
                 "max_energy_change_eV_per_atom thermostat_damping_fs barostat_damping_fs min_volume_ratio "
                 "max_volume_ratio max_abs_pressure_GPa", _positive, "a finite positive number")
    check.fields(sampling, "sampling", "pressure_GPa", _finite, "a finite number")
    if strategy == "iterative_md":
        check.fields(sampling, "sampling", "rounds", lambda value: type(value) is int and value >= 2,
                     "an integer of at least 2", required=True)
        check.fields(sampling, "sampling", "min_rounds total_label_budget", _positive_integer, "a positive integer")
        if not check.bad("sampling") and type(config.get("label_budget")) is int:
            from .iteration import configure

            check.validate("sampling", configure, {**config, "sampling": dict(sampling)})

    if not check.bad("sampling") and branches:
        check.validate("sampling", samplers.md_trajectory_settings, strategy, sampling, branches)


def _training_checks(check, config, settings, backend, model, gates):
    check.fields(settings, "training", "epochs batch_size grad_accum_steps", _positive_integer, "a positive integer")
    check.fields(settings, "training", "stress_weight energy_weight weight_decay", _nonnegative,
                 "a finite nonnegative number")
    check.fields(settings, "training", "huber_delta replay_weight", _positive, "a finite positive number")
    check.fields(settings, "training", "graph_cache ensemble_bootstrap", _boolean, "true or false")
    for key, choices in {
        "strategy": training.STRATEGIES, "memory_mode": training.MEMORY_MODES,
        "loss_normalization": ("none", "gates"), "loss_type": ("mse", "huber"),
        "energy_alignment": ("mean", "e0"), "lr_schedule": ("constant", "cosine"), "l2_reduction": ("mean", "sum"),
    }.items():
        _choice(check, settings, "training", key, sorted(choices))
    if backend is None:
        return
    if settings.get("strategy") == "multihead_replay" and not model.get("head"):
        check.add("model.head", "Multihead replay requires an explicit target head.")
    check.validate("training.ensemble_seeds", acquisition.ensemble_seeds, config, backend)
    if not check.bad("training"):
        options = check.validate("training", training.options, backend, settings, gates=gates)
        if options is not None and backend in BACKENDS and "device" in model:
            check.validate("training.memory_mode", training.validate_memory_device, options["memory_mode"],
                           model["device"])


def _selection_checks(check, config, settings, backend, model):
    name = _choice(check, settings, "selection", "strategy", ("pca_fps", "committee"))
    check.fields(settings, "selection", "top_k", _positive_integer, "a positive integer")
    check.fields(settings, "selection", "top_fraction", lambda value: _positive(value) and value <= 1,
                 "a number greater than zero and at most one")
    if {"top_k", "top_fraction"} <= settings.keys():
        check.add("selection", "Choose one relative ranking option.", "Remove selection.top_k or selection.top_fraction.")
    check.fields(settings, "selection", "focus_radius_A", _positive, "a finite positive number")
    relative = "top_k" in settings or "top_fraction" in settings
    check.fields(settings, "selection", "min_force_std_eV_A", _nonnegative if relative else _positive,
                 "a finite nonnegative number" if relative else "a finite positive number")
    if name == "pca_fps" and relative:
        check.add("selection.strategy", "Relative ranking requires committee acquisition.")
    declared = settings.get("members", [])
    if not isinstance(declared, list):
        check.add("selection.members", "Use arrays of tables such as [[selection.members]].")
    else:
        for index, member in enumerate(declared):
            field = f"selection.members[{index}]"
            if not isinstance(member, dict):
                check.add(field, "Use a table for each committee member.")
                continue
            member_backend = _choice(check, member, field, "backend", BACKENDS, backend)
            _model(check, member, field, member_backend, require_device="device" not in model)
    if not check.bad("selection") and backend is not None and not check.bad("training.ensemble_seeds"):
        check.validate("selection", acquisition.settings, config, backend)


def _inspect(check, config):
    check.allowed(config, "", _TABLE_KEYS[""].split())
    check.fields(config, "", "schema_version", lambda value: type(value) is int and value == 1, "1", required=True)
    check.fields(config, "", "allow_unconverged", _boolean, "true or false")
    check.fields(config, "", "trigger_energy_eV trigger_force_eV_A", _nonnegative, "a finite nonnegative number")
    mode = _choice(check, config, "", "mode", ("replay", "real", "matris"), required=True)
    recipe = RECIPES.get(_choice(check, config, "", "recipe", RECIPES, DEFAULT))
    oracle = _choice(check, config, "", "oracle", ("cp2k", "vasp"), "cp2k")
    real = mode in ("real", "matris")
    budget = recipe.min_label_budget if recipe is not None else 1
    check.fields(config, "", "label_budget", lambda value: type(value) is int and value >= budget,
                 f"an integer of at least {budget}", required=True)
    sections = {}
    for name in tuple(_TABLE_KEYS)[1:]:
        sections[name] = check.table(config, name, required=name in ("model", "gates") or real and name == oracle)
        check.allowed(sections[name], name, _TABLE_KEYS[name].split())
    model = sections["model"]
    if mode == "matris":
        backend = "matris"
        _choice(check, model, "model", "backend", (backend,), backend)
    elif mode == "real":
        backend = _choice(check, model, "model", "backend", BACKENDS, required=True)
    else:
        backend = mode
        if mode == "replay":
            check.fields(model, "model", "coefficient", _finite, "a finite number", required="model" in config)
            if "backend" in model:
                check.add("model.backend", "Synthetic replay uses model.coefficient.")
    gates = sections["gates"]
    directional_required = recipe is not None and recipe.name == DEFAULT
    required_gates = "pair_eV force_eV_A directional_eV_A" if directional_required else "pair_eV force_eV_A"
    check.fields(gates, "gates", required_gates, _positive, "a finite positive gate", required=True)
    optional_gates = "stress_eV_A3 energy_eV_per_atom" if directional_required else (
        "directional_eV_A stress_eV_A3 energy_eV_per_atom"
    )
    check.fields(gates, "gates", optional_gates, _positive, "a finite positive gate")
    check.fields(gates, "gates", "direction_resolution_eV_A regression_pair_eV regression_force_eV_A",
                 _nonnegative, "a finite nonnegative number")

    sampling = sections["sampling"]
    strategy = _choice(check, sampling, "sampling", "strategy",
                       ("trajectory_pool", "plumed", "phonon", "parallel_md", "iterative_md"),
                       "plumed" if recipe and recipe.name == DEFAULT else "trajectory_pool")
    if strategy == "plumed" and recipe and recipe.name != DEFAULT:
        check.add("sampling.strategy", f"The {recipe.name} recipe has no PLUMED sampler.")
    if strategy in ("phonon", "parallel_md", "iterative_md"):
        if mode == "replay":
            check.add("sampling.strategy", f"{strategy} requires a real model backend.")
        if recipe and recipe.name != "periodic":
            check.add("sampling.strategy", f"{strategy} requires the periodic recipe.")
    ensemble = _choice(check, sampling, "sampling", "ensemble", ("nve", "nvt", "npt"), "nve")
    npt = ensemble == "npt"
    if npt and strategy not in ("parallel_md", "iterative_md"):
        check.add("sampling.ensemble", "NPT requires parallel_md or iterative_md sampling.")

    # Resolve the inventory first to protect all declared independent labels,
    # including any path incorrectly reused as a model or reference asset.
    path = check.resolve(config.get("inventory"), "inventory")
    branches, geometries = [], []
    if check.file(path, "inventory"):
        inventory = check.validate("inventory", load, path)
        branches, geometries = _inventory(check, inventory, real, needs_seed=real and strategy not in (None, "trajectory_pool"),
                                          adaptive=strategy == "iterative_md" and sampling.get("adaptive", True) is True,
                                          default_recipe=recipe is not None and recipe.name == DEFAULT)
    if real:
        _model(check, model, "model", backend)
    if mode is not None and recipe is not None:
        _sampling_checks(check, config, sampling, strategy, branches)
    config = {**config, **sections}
    if recipe is not None:
        config["recipe"] = recipe.name
    _training_checks(check, config, sections["training"], backend, model, gates)
    if "selection" in config and (sections["selection"] or strategy == "iterative_md"):
        _selection_checks(check, config, sections["selection"], backend, model)
    ref = sections.get(oracle, {})
    boundary, valence = None, {}
    if oracle == "cp2k":
        boundary, valence = _cp2k_settings(check, ref, recipe)
        _cp2k_assets(check, ref, real)
    elif oracle == "vasp":
        boundary, valence = "XYZ", _vasp_settings(check, ref)
        _vasp_assets(check, ref)
        if not real or recipe and recipe.name != "periodic":
            check.add("oracle", "VASP requires a real workflow using the periodic recipe.")

    stress = ref.get("stress") is True
    if (stress or npt) and (
            backend not in BACKENDS or not BACKENDS[backend].supports_stress or not recipe
            or recipe.name != "periodic" or boundary != "XYZ"):
        check.add(f"{oracle}.stress" if stress else "sampling.ensemble",
                  "Stress and NPT require the periodic recipe, a stress-capable backend and XYZ geometry.")
    stress_weight = sections["training"].get("stress_weight")
    if (_positive(stress_weight) or "stress_eV_A3" in gates) and not stress and oracle is not None:
        check.add(f"{oracle}.stress", "Stress training and gates require analytical stress.", f"Set {oracle}.stress = true.")
    _geometry_checks(check, geometries, recipe=recipe, oracle=oracle, boundary=boundary, ref=ref, valence=valence, npt=npt)


def check_config(config: str | Path, *, qualification=None) -> _Report:
    """Report static project and input issues without creating a run or opening independent labels."""
    path = Path(config)
    if path.suffix.lower() == ".json":
        from .md_protocol import check_mlmd

        issues = []
        try:
            check_mlmd(path, qualification=qualification)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            issues.append({"field": "mlmd", "message": str(exc)})
        return {"config": str(path), "passed": not issues, "issues": issues}
    check = _Check(path.absolute().parent)
    try:
        path = path.expanduser().resolve()
        check.root = path.parent
        with path.open("rb") as handle:
            settings = tomllib.load(handle)
    except tomllib.TOMLDecodeError as error:
        check.add("config", f"Invalid TOML in {path}: {error}.")
    except (OSError, RuntimeError, ValueError) as error:
        check.add("config", f"Cannot read project TOML {path}: {error}.")
    else:
        _inspect(check, settings)
    return {"config": str(path), "passed": not check.issues, "issues": check.issues}
