"""Fixed-geometry VASP references with external PAW potential assets."""

from collections import Counter
import hashlib
from itertools import groupby
import math
import os
from pathlib import Path
import re
import shutil
from xml.etree import ElementTree as ET

import numpy as np
from ase.data import atomic_numbers
from ase.units import GPa

from ..manifest import canonical, checked_label, digest, geometry_id, require

NAME = "vasp"
DEFAULT_EXECUTABLE = "vasp_std"
EXECUTABLE_ENV = "MLIPTUNE_VASP"
OUTPUT = "vasprun.xml"
RESULT_FILES = (OUTPUT, "output.log", "exit-code", "input-hashes")
INPUTS = ("INCAR", "KPOINTS", "POSCAR")
STRESS = {"stress_unit": "eV/angstrom^3", "stress_sign": "cauchy_tension_positive",
          "stress_order": ["xx", "yy", "zz", "yz", "xz", "xy"], "stress_method": "analytical"}
PARAMETER_DEFAULTS = {"encut": 520.0, "ediff": 1e-6, "nelm": 120, "ismear": 0,
                      "sigma": 0.05, "ispin": 1, "charge": 0}
ASSET_FIELDS = {"potcar", "potcar_sha256", "potcar_elements", "potcars"}


def _real(value, key, minimum=0):
    require(type(value) in (int, float) and math.isfinite(value) and value > minimum,
            f"VASP {key} must be finite and greater than {minimum}")
    return float(value)


def _integer(value, key):
    require(type(value) is int, f"VASP {key} must be an integer")
    return value


def reference_protocol(settings, recipe):
    require(recipe.name == "periodic" and settings.get("periodic", "XYZ") == "XYZ",
            "VASP requires the periodic recipe with XYZ-periodic structures")
    fields = set(PARAMETER_DEFAULTS) | ASSET_FIELDS | set(STRESS) | {
        "oracle", "functional", "periodic", "energy_quantity", "kpoints", "kspacing",
        "gamma_centered", "stress", "valence", "executable",
    }
    require(not (settings.keys() - fields),
            "Unknown VASP settings: " + ", ".join(sorted(settings.keys() - fields)))
    require(settings.get("oracle", NAME) == NAME and settings.get("functional", "PBE") == "PBE"
            and settings.get("energy_quantity", "electronic_free_energy") == "electronic_free_energy",
            "VASP references use PBE and electronic free energy")
    spec = {"oracle": NAME, "functional": "PBE", "periodic": "XYZ", "energy_quantity": "electronic_free_energy"}
    for key, default in PARAMETER_DEFAULTS.items():
        value = settings.get(key, default)
        spec[key] = _integer(value, key) if type(default) is int else _real(value, key)
    require(spec["nelm"] >= 3 and spec["ispin"] in (1, 2) and spec["ismear"] in (-5, -1, 0, 1, 2),
            "VASP requires NELM >= 3, ISPIN = 1 or 2 and supported ISMEAR (-5, -1, 0, 1, 2)")
    valence = settings.get("valence", {})
    require(isinstance(valence, dict) and all(symbol in atomic_numbers and type(count) in (float, int)
            and math.isfinite(count) and count > 0 for symbol, count in valence.items()), "Invalid VASP valence")
    require(not spec["charge"] or valence, "Declare [vasp.valence] for a charged calculation")
    if valence:
        spec["valence"] = valence
    mesh, spacing = settings.get("kpoints"), settings.get("kspacing")
    require(mesh is None or spacing is None, "Choose VASP kpoints or kspacing")
    if spacing is not None:
        spec["kspacing"] = _real(spacing, "kspacing")
    else:
        mesh = [1, 1, 1] if mesh is None else mesh
        require(isinstance(mesh, (list, tuple)) and len(mesh) == 3
                and all(type(n) is int and n > 0 for n in mesh), "VASP kpoints needs three positive integers")
        spec["kpoints"] = list(mesh)
    centered = settings.get("gamma_centered", True)
    stress = settings.get("stress", False)
    require(type(centered) is bool and type(stress) is bool, "VASP gamma_centered and stress must be Boolean")
    spec["gamma_centered"] = centered
    spec["stress"] = stress
    for key, value in STRESS.items():
        if key in settings:
            require(stress and settings[key] == value, f"VASP stress protocol mismatch: {key}")
    if stress:
        spec.update(STRESS)
    return spec


def _external_assets(settings):
    single = settings.get("potcar")
    components = settings.get("potcars")
    require(bool(single) != bool(components), "Supply one external VASP potcar or a [vasp.potcars] element table")
    if single:
        order = settings.get("potcar_elements")
        require(order is None or (isinstance(order, list) and bool(order)
                and all(isinstance(symbol, str) and symbol in atomic_numbers for symbol in order)
                and order == sorted(set(order))), "VASP potcar_elements must be unique and in alphabetical order")
        assets = {"POTCAR": {"path": single, "sha256": settings.get("potcar_sha256")}}
    else:
        require("potcar_sha256" not in settings and "potcar_elements" not in settings,
                "Single-file VASP POTCAR settings cannot accompany per-element assets")
        require(isinstance(components, dict), "VASP potcars must be a per-element table")
        assets = {}
        for symbol, spec in components.items():
            require(symbol in atomic_numbers and isinstance(spec, dict) and spec.keys() == {"path", "sha256"},
                    f"Invalid external VASP POTCAR entry: {symbol}")
            assets[f"{symbol}/POTCAR"] = spec
    for asset in assets.values():
        path, checksum = asset["path"], asset["sha256"]
        require(isinstance(path, str) and path and not any(ch in path for ch in "\t\n\r\0"),
                "VASP external POTCAR needs a path without tabs or newlines")
        require(isinstance(checksum, str) and re.fullmatch(r"[0-9a-f]{64}", checksum),
                "VASP external POTCAR needs a lowercase SHA-256")
    return assets


def _ordered_atoms(atoms):
    original = atoms.get_chemical_symbols()
    symbols = sorted(set(original))
    indices = [index for symbol in symbols for index, element in enumerate(original) if element == symbol]
    return symbols, indices


def _case_assets(settings, atoms=None):
    assets = _external_assets(settings)
    if atoms is None:
        return assets
    symbols, _ = _ordered_atoms(atoms)
    if "POTCAR" in assets:
        declared = settings.get("potcar_elements")
        require((declared is None and len(symbols) == 1) or declared == symbols,
                "Set potcar_elements to match the POSCAR species order for a combined VASP POTCAR")
        return assets
    selected = [f"{symbol}/POTCAR" for symbol in symbols]
    require(set(selected) <= assets.keys(), "Missing external VASP POTCAR for a POSCAR species")
    return {key: assets[key] for key in selected}


def asset_hashes(settings, atoms=None):
    return {key: value["sha256"] for key, value in _case_assets(settings, atoms).items()}


def used_asset_hashes(job, bundle):
    assets = job["asset_hashes"]
    require(all(bundle["asset_hashes"].get(key) == sha for key, sha in assets.items()),
            "VASP job references assets outside its frozen label pack")
    return assets


def initialize_assets(settings, source, assets):
    # The compute site may provide the asset at a path unavailable on the
    # preparing host. Freeze its location and checksum without copying bytes.
    for entry in _external_assets(settings).values():
        path = Path(os.path.abspath(source / entry["path"]))
        if path.exists():
            require(path.is_file() and digest(path) == entry["sha256"], f"VASP external POTCAR hash mismatch: {path}")
        entry["path"] = str(path)
        if settings.get("potcar"):
            settings["potcar"] = str(path)


def carry_assets(settings, assets, dest, relative):
    # VASP uses the already frozen external paths and hashes in its configuration.
    pass


def prepare_pack(settings, assets, stage, *, real):
    require(real, "VASP label packs require a real workflow")
    shutil.copyfile(Path(__file__).parent.parent / "run_vasp_case.sh", stage / "run_case.sh")
    return asset_hashes(settings)


def _validate_geometry(atoms):
    require(len(atoms) > 0 and atoms.pbc.all() and np.isfinite(atoms.cell[:]).all()
            and np.isfinite(atoms.positions).all() and atoms.cell.volume > 0
            and np.linalg.det(atoms.cell[:]) > 0,
            "VASP requires finite XYZ-periodic structures with a right-handed cell")


def _mesh(spec, atoms):
    if "kpoints" in spec:
        return tuple(spec["kpoints"])
    lengths = np.linalg.norm(atoms.cell.reciprocal()[:], axis=1)
    return tuple(max(1, math.ceil(length * 2 * math.pi / spec["kspacing"])) for length in lengths)


def _expected_electrons(valence, atoms, charge):
    symbols = atoms.get_chemical_symbols()
    require(set(symbols) <= valence.keys(), "Missing VASP valence for a POSCAR species")
    electrons = sum(valence[symbol] for symbol in symbols) - charge
    require(electrons > 0, "VASP NELECT must be positive")
    return electrons


def write_case(case, atoms, spec, settings, recipe=None):
    _validate_geometry(atoms)
    symbols, indices = _ordered_atoms(atoms)
    counts = Counter(atoms.get_chemical_symbols())

    def vector(row):
        return " ".join(f"{number:.16g}" for number in row)

    poscar = ["MLIPTune fixed-geometry reference", "1.0", *map(vector, atoms.cell[:]),
              " ".join(symbols), " ".join(str(counts[symbol]) for symbol in symbols), "Direct",
              *map(vector, atoms.get_scaled_positions(wrap=False)[indices])]
    (case / "POSCAR").write_text("\n".join(poscar) + "\n")
    incar = {key.upper(): spec[key] for key in ("encut", "ediff", "nelm", "ismear", "sigma", "ispin")}
    incar.update(GGA="PE", PREC="Accurate", ALGO="Normal", LREAL=".FALSE.", NSW=0, IBRION=-1,
                 ISIF=2 if spec["stress"] else 0, ISYM=0, ISTART=0, ICHARG=2, LWAVE=".FALSE.", LCHARG=".FALSE.")
    if spec["charge"] or "valence" in spec:
        incar["NELECT"] = _expected_electrons(spec["valence"], atoms, spec["charge"])
    (case / "INCAR").write_text("".join(f"{key} = {value}\n" for key, value in incar.items()))
    mesh = _mesh(spec, atoms)
    center = "Gamma" if spec["gamma_centered"] else "Monkhorst-Pack"
    (case / "KPOINTS").write_text(
        f"MLIPTune frozen electronic mesh\n0\n{center}\n{' '.join(map(str, mesh))}\n0 0 0\n")
    external = _case_assets(settings, atoms)
    (case / "external-assets.tsv").write_text(
        "".join(f"{name}\t{entry['sha256']}\t{entry['path']}\n" for name, entry in external.items()))
    inputs = {name: digest(case / name) for name in INPUTS}
    return {"input_sha256": hashlib.sha256(canonical(inputs)).hexdigest(), "input_hashes": inputs,
            "asset_hashes": {name: entry["sha256"] for name, entry in external.items()},
            "vasp_order": indices, "kpoint_grid": list(mesh)}


def check_pack(pack, jobs):
    require((pack / "run_case.sh").is_file()
            and all((pack / "cases" / job / name).is_file()
                    for job in jobs for name in (*INPUTS, "external-assets.tsv")), "Incomplete real VASP label pack")


def _one(node, query, description):
    matches = node.findall(query)
    require(len(matches) == 1, f"Expected one VASP {description}, found {len(matches)}")
    return matches[0]


def _number(text, description):
    try:
        number = float(text)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid VASP {description}") from error
    require(math.isfinite(number), f"Nonfinite VASP {description}")
    return number


def _array(node, name, length):
    found = _one(node, f"varray[@name='{name}']", name)
    rows = [[_number(value, name) for value in (entry.text or "").split()] for entry in found.findall("v")]
    require(len(rows) == length and all(len(row) == 3 for row in rows), f"Invalid VASP {name} shape")
    return np.asarray(rows)


def _check_structure(node, atoms, order):
    crystal = _one(node, "crystal", "crystal")
    cell = _array(crystal, "basis", 3)
    require(np.allclose(cell, atoms.cell[:], rtol=0, atol=5e-7), "VASP cell changed during the single point")
    fractional = _array(node, "positions", len(atoms))
    delta = fractional - atoms.get_scaled_positions(wrap=False)[order]
    require(np.allclose(delta - np.rint(delta), 0, rtol=0, atol=2e-7),
            "VASP geometry or atom order changed during the single point")


def _cell_rows(node, name):
    array = _one(node, f"array[@name='{name}']", name)
    rows = _one(array, "set", f"{name} set").findall("rc")
    return [[(field.text or "").strip() for field in row.findall("c")] for row in rows]


def _gga_values(nodes):
    # VASP 6.6.0 can right-pad the GGA field name with ASCII spaces.
    return [(node.text or "").strip().upper() for node in nodes if node.get("name", "").rstrip(" ") == "GGA"]


def _check_plain_pbe(groups):
    """GGA=PE also appears in hybrids and in dispersion- or Hubbard-corrected runs."""
    off = {"F", ".FALSE.", "FALSE"}
    disabled = {"IVDW": {"0"}, "METAGGA": {"--", "NONE", *off},
                "LDAU": off, "LHFCALC": off, "LUSE_VDW": off, "LVDW": off}
    seen = set()
    for group in groups:
        for node in group.iter():
            key = node.get("name", "").strip().upper()
            if node.tag in ("i", "v") and key in disabled:
                require(node.tag == "i" and key not in seen and
                        (node.text or "").strip().upper() in disabled[key],
                        f"Expected plain PBE with {key} disabled and unambiguous")
                seen.add(key)


def _check_parameters(root, spec, atoms, species, order):
    parameters = _one(root, "parameters", "effective parameters")
    _check_plain_pbe([parameters])
    _check_plain_pbe(root.findall("incar"))
    expected = {key.upper(): spec[key] for key in ("encut", "ediff", "nelm", "ismear", "sigma", "ispin")}
    expected.update(NSW=0, IBRION=-1, ISYM=0, ISIF=2 if spec["stress"] else 0)
    observed = {}
    for key, value in expected.items():
        entries = parameters.findall(f".//i[@name='{key}']")
        if key == "ENCUT" and not entries:
            # VASP 6 XML commonly calls the effective plane-wave cutoff ENMAX.
            entries = parameters.findall(".//i[@name='ENMAX']")
        require(len(entries) == 1, f"Missing or ambiguous VASP effective parameter: {key}")
        number = _number(entries[0].text, key)
        echo = root.findall(f"incar/i[@name='{key}']")
        require(len(echo) <= 1 and all(
                math.isclose(_number(entry.text, key), value, rel_tol=1e-8, abs_tol=1e-12) for entry in echo),
                f"VASP INCAR echo mismatch: {key}")
        require(math.isclose(number, value, rel_tol=1e-8, abs_tol=1e-12), f"VASP protocol mismatch: {key}")
        observed[key.lower()] = int(number) if type(value) is int else number
    gga = _gga_values(parameters.iter("i"))
    require(len(gga) == 1, f"Expected one VASP GGA, found {len(gga)}")
    require(gga[0] == "PE", "VASP exchange-correlation protocol mismatch: GGA")
    echo = _gga_values(root.findall("incar/i"))
    require(not echo or echo == gga, "VASP INCAR echo mismatch: GGA")
    metadata = _one(root, "atominfo", "atom information")
    labels = _cell_rows(metadata, "atoms")
    symbols = atoms.get_chemical_symbols()
    require(labels == [[symbols[i], str(species.index(symbols[i]) + 1)] for i in order],
            "VASP atom and species order differs from frozen POSCAR")
    atomtypes = _cell_rows(metadata, "atomtypes")
    counts = Counter(symbols)
    require(len(atomtypes) == len(species) and all(len(row) >= 5 and row[1] == symbol
            and row[0] == str(counts[symbol]) and row[4] for row, symbol in zip(atomtypes, species, strict=True)),
            "VASP pseudopotential species or counts differ from frozen POSCAR")
    valence = {symbol: _number(row[3], "PAW valence") for symbol, row in zip(species, atomtypes, strict=True)}
    require(all(value > 0 for value in valence.values()), "VASP PAW valence must be positive")
    if "valence" in spec:
        require(all(symbol in spec["valence"] and math.isclose(value, spec["valence"][symbol], abs_tol=1e-8)
                    for symbol, value in valence.items()), "VASP PAW valence differs from declared valence")
    nelect = _number(_one(parameters, ".//i[@name='NELECT']", "NELECT").text, "NELECT")
    require(math.isclose(nelect, _expected_electrons(valence, atoms, spec["charge"]), abs_tol=1e-8),
            "VASP electron count or charge mismatch")
    generation = _one(root, "kpoints/generation", "k-point generation")
    center = "gamma" if spec["gamma_centered"] else "monkhorst-pack"
    require(generation.get("param", "").strip().lower() == center, "VASP k-point centering differs")
    grid = _one(generation, "v[@name='divisions']", "k-point divisions")
    divisions = tuple(_number(token, "k-point divisions") for token in (grid.text or "").split())
    require(divisions == _mesh(spec, atoms), "VASP k-point grid differs")
    shift = generation.findall("v[@name='usershift']")
    require(not shift or (len(shift) == 1 and [_number(s, "k-point shift") for s in
            (shift[0].text or "").split()] == [0, 0, 0]), "VASP k-point shift differs")
    return dict(observed, functional="PBE", kpoints=list(_mesh(spec, atoms)), nelect=nelect,
                gamma_centered=spec["gamma_centered"], pseudopotentials=[row[4] for row in atomtypes])


def _free_energy(node):
    return _number(_one(node, "energy/i[@name='e_fr_energy']", "electronic free energy").text, "free energy")


def parse_output(payload, atoms, spec, *, species_order=None):
    """Bind XML to the native order or the verified contiguous groups of an external POSCAR."""
    _validate_geometry(atoms)
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as error:
        raise ValueError("VASP XML is incomplete or malformed") from error
    require(root.tag == "modeling", "Expected VASP modeling XML")
    if species_order is None:
        species, order = _ordered_atoms(atoms)
    else:
        species = [symbol for symbol, _ in groupby(atoms.get_chemical_symbols())]
        require(isinstance(species_order, (list, tuple)) and all(isinstance(s, str) for s in species_order)
                and list(species_order) == species and len(species) == len(set(species)),
                "External POSCAR species order must match distinct contiguous atom groups")
        order = range(len(atoms))
    observed = _check_parameters(root, spec, atoms, species, order)
    _check_structure(_one(root, "structure[@name='initialpos']", "initial POSCAR"), atoms, order)
    calculation = _one(root, "calculation", "single-point calculation")
    _check_structure(_one(calculation, "structure", "calculation structure"), atoms, order)
    finals = root.findall("structure[@name='finalpos']")
    require(len(finals) <= 1, "Unexpected duplicate VASP final geometry")
    if finals:
        _check_structure(finals[0], atoms, order)
    scf = calculation.findall("scstep")
    require(2 <= len(scf) < spec["nelm"], "VASP electronic convergence could not be verified before NELM")
    energies = [_free_energy(step) for step in scf]
    residual = abs(energies[-1] - energies[-2])
    # Both free energies may be printed to eight decimal places in XML.
    require(residual <= spec["ediff"] + 1.000001e-8, "VASP electronic free-energy change exceeds EDIFF")
    energy = _free_energy(calculation)
    # VASP may apply a small final free-energy correction outside the electronic loop.
    forces = _array(calculation, "forces", len(atoms))[np.argsort(order)]
    label = {"geometry_id": geometry_id(atoms), "atom_ids": atoms.arrays["atom_id"].tolist(),
             "energy": energy, "forces": forces.tolist(), "energy_unit": "eV", "force_unit": "eV/angstrom",
             "energy_quantity": spec["energy_quantity"], "scf_steps": len(scf), "scf_residual_eV": residual,
             "observed_reference_protocol": observed}
    tensors = calculation.findall("varray[@name='stress']")
    if spec["stress"]:
        tensor = _array(calculation, "stress", 3)
        require(tensors[0].get("unit", "kBar").lower() in ("kbar", "kb"), "VASP stress unit is not kBar")
        require(np.allclose(tensor, tensor.T, rtol=0, atol=1e-5), "VASP stress is not symmetric")
        tension = -(tensor + tensor.T) * (0.05 * GPa)
        stress = tension[(0, 1, 2, 1, 0, 0), (0, 1, 2, 2, 2, 1)]
        label.update(stress=stress.tolist(), **STRESS)
        observed.update(vasp_stress_unit="kBar", vasp_stress_sign="compression_positive", **STRESS)
    else:
        require(not tensors, "Unexpected VASP stress for an energy/force protocol")
    return checked_label(label, atoms, require_stress=spec["stress"])


def read_case(result, job, bundle, atoms):
    require(bundle.get("oracle") == NAME and bundle.get("mode") == "real", "VASP requires a real label bundle")
    require((result / "exit-code").read_text().strip() == "0", "VASP exit was nonzero")
    assets = used_asset_hashes(job, bundle)
    expected = job["input_hashes"] | {f"external/{name}": sha for name, sha in assets.items()}
    actual = {}
    for line in (result / "input-hashes").read_text().splitlines():
        parts = line.split(maxsplit=1)
        require(len(parts) == 2 and parts[1] not in actual, "Invalid or duplicate VASP input hash")
        actual[parts[1]] = parts[0]
    require(actual == expected, "VASP input or external POTCAR hash mismatch")
    require(geometry_id(atoms) == job["geometry_id"], "VASP frozen geometry differs")
    payload = (result / OUTPUT).read_bytes()
    label = parse_output(payload, atoms, bundle["protocol"])
    checksum = hashlib.sha256(payload).hexdigest()
    label.update(input_sha256=job["input_sha256"], output_sha256=checksum, xml_sha256=checksum)
    return label


def import_assets(settings, option, source, real):
    require(real, "VASP import requires --weights")
    imported = {key: settings[key] for key in sorted(ASSET_FIELDS) if key in settings}
    if option is not None:
        path = Path(option).resolve()
        if path.is_file():
            checksum = digest(path)
            require(imported.get("potcar_sha256", checksum) == checksum, "VASP external POTCAR hash mismatch")
            imported["potcar_sha256"] = checksum
        imported["potcar"] = str(path)
    initialize_assets(imported, source, None)
    return imported


def import_asset_hashes(assets, atoms):
    return asset_hashes(assets, atoms)


def configure_import(settings, boundary, elements, valence):
    require(boundary == "XYZ", "VASP requires XYZ-periodic structures")
    settings = dict(settings, periodic=boundary)
    if valence:
        require(set(valence) <= elements, "VASP --valence references an element absent from the project")
        settings["valence"] = dict(settings.get("valence", {}), **valence)
    return settings, []


def export_import_settings(settings, spec, imported, stage, real):
    fields = {key: value for key, value in (settings | imported).items()
              if value is not None and key not in ("valence", "potcars", "oracle", "energy_quantity")
              and key not in STRESS}
    tables = {}
    if "valence" in settings:
        tables["vasp.valence"] = settings["valence"]
    tables.update({"vasp.potcars." + symbol: value for symbol, value in sorted(imported.get("potcars", {}).items())})
    return fields, tables
