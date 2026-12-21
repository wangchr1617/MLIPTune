"""Portable CP2K decks and fixed-geometry acceptance."""
import hashlib
import re
from pathlib import Path
from string import Template

import numpy as np
from ase.units import Bohr, GPa, Hartree

from .manifest import checked_label, geometry_id, require

ASSETS = ("BASIS_MOLOPT", "GTH_POTENTIALS", "dftd3.dat")
NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EDed][-+]?\d+)?"
TRIPLE = rf"({NUM})\s+({NUM})\s+({NUM})"
STRESS_ORDER = ("xx", "yy", "zz", "yz", "xz", "xy")
STRESS_UNIT = "eV/angstrom^3"
STRESS_SIGN = "cauchy_tension_positive"
STRESS_METHOD = "analytical"

BOUNDARIES = {"XY": ([True, True, False], "ANALYTIC"),
              "XYZ": ([True, True, True], "PERIODIC")}


def protocol(settings):
    # Compatibility with pre-recipe Python users.
    from .recipes.w12_chloride import reference_protocol

    return reference_protocol(settings)


def reference_protocol(settings, *, periodic):
    require(periodic in BOUNDARIES, f"Unsupported CP2K boundary: {periodic}")
    require(settings.get("functional", "PBE-D3(BJ)") == "PBE-D3(BJ)"
            and settings.get("oracle", "cp2k") == "cp2k"
            and settings.get("temperature", 300.) == 300.
            and settings.get("energy_quantity", "electronic_free_energy") == "electronic_free_energy",
            "Expected the CP2K PBE-D3(BJ) electronic free-energy protocol at 300 K")
    charge, multiplicity, uks = _electronic_state(settings)
    spec = {"energy_quantity": "electronic_free_energy", "periodic": periodic,
            "temperature": 300.0, "eps_scf": settings.get("eps_scf", 1e-4),
            "cutoff": settings.get("cutoff", 800), "rel_cutoff": settings.get("rel_cutoff", 90),
            "charge": charge, "multiplicity": multiplicity, "functional": "PBE-D3(BJ)",
            "elements": settings.get("elements", {})}
    if {"charge", "multiplicity", "uks"} & settings.keys():
        spec["uks"] = uks
    if "kpoints" in settings:
        mesh, centered = _mesh_settings(settings, periodic)
        spec.update(kpoints=list(mesh), gamma_centered=centered)
    else:
        require("gamma_centered" not in settings, "gamma_centered requires a kpoints grid")
    if _stress_enabled(settings, periodic):
        spec.update(stress=True, **_stress_convention())
    return spec


def _stress_convention():
    return {"stress_method": STRESS_METHOD, "stress_order": list(STRESS_ORDER),
            "stress_unit": STRESS_UNIT, "stress_sign": STRESS_SIGN}


def _stress_enabled(settings, periodic, *, frozen=False):
    enabled = settings.get("stress", False)
    require(type(enabled) is bool, "CP2K stress must be true or false")
    require(not enabled or periodic == "XYZ", "CP2K stress requires three-dimensional periodicity")
    for key, expected in _stress_convention().items():
        if key in settings or (frozen and enabled):
            require(enabled and settings.get(key) == expected, f"CP2K stress protocol mismatch: {key}")
    return enabled


def _electronic_state(settings):
    charge = settings.get("charge", 0)
    multiplicity = settings.get("multiplicity", 1)
    require(type(charge) is int, "CP2K charge must be an integer")
    require(type(multiplicity) is int and multiplicity > 0,
            "CP2K multiplicity must be a positive integer")
    uks = settings.get("uks", multiplicity > 1)
    require(type(uks) is bool, "CP2K uks must be true or false")
    require(uks or multiplicity == 1, "CP2K multiplicity above one requires UKS")
    return charge, multiplicity, uks


def _mesh_settings(spec, periodic):
    mesh = spec["kpoints"]
    require(isinstance(mesh, (list, tuple)) and len(mesh) == 3
            and all(type(n) is int and n > 0 for n in mesh), "kpoints needs three positive integers")
    pbc, _ = BOUNDARIES[periodic]
    require(all(axis or n == 1 for axis, n in zip(pbc, mesh, strict=True)),
            "kpoints must be one on each nonperiodic axis")
    centered = spec.get("gamma_centered", False)
    require(type(centered) is bool, "gamma_centered must be true or false")
    return tuple(mesh), centered


def deck(atoms, spec, *, valence, project="label"):
    periodic = spec["periodic"]
    require(periodic in BOUNDARIES, f"Unsupported CP2K boundary: {periodic}")
    pbc, solver = BOUNDARIES[periodic]
    require(atoms.pbc.tolist() == pbc, f"CP2K requires {periodic} geometry")
    cell = atoms.cell[:]
    if periodic == "XY":
        require(np.allclose(cell[:2, 2], 0) and np.allclose(cell[2, :2], 0)
                and cell[2, 2] / 2 > np.ptp(atoms.positions[:, 2]), "Invalid cell for XY analytic Poisson")
    charge, multiplicity, uks = _electronic_state(spec)
    stress = _stress_enabled(spec, periodic, frozen=True)
    require(spec["functional"] == "PBE-D3(BJ)"
            and spec["energy_quantity"] == "electronic_free_energy",
            "Expected the PBE-D3(BJ) electronic free-energy protocol")
    symbols = atoms.get_chemical_symbols()
    kinds = []
    element_valence = {}
    for symbol in sorted(set(symbols)):
        override = spec["elements"].get(symbol, {})
        q = override.get("valence", valence.get(symbol))
        require(type(q) is int and q > 0,
                f"Missing element settings for {symbol}")
        element_valence[symbol] = q
        kinds.extend([f"  &KIND {symbol}",
                      f"    BASIS_SET {override.get('basis', f'DZVP-MOLOPT-SR-GTH-q{q}')}",
                      f"    POTENTIAL {override.get('potential', f'GTH-PBE-q{q}')}",
                      "  &END KIND"])
    electrons = sum(element_valence[s] for s in symbols) - charge
    unpaired = multiplicity - 1
    require(electrons > 0 and electrons >= unpaired and (electrons - unpaired) % 2 == 0,
            f"CP2K charge and multiplicity do not match the valence electron count ({electrons})")
    require(float(spec["eps_scf"]) > 0 and float(spec["cutoff"]) > 0
            and float(spec["rel_cutoff"]) > 0, "Invalid CP2K convergence parameters")
    sampling = ""
    if "kpoints" in spec:
        (a, b, c), centered = _mesh_settings(spec, periodic)
        sampling = ("    &KPOINTS\n"
                    f"      SCHEME MONKHORST-PACK {a} {b} {c}\n"
                    f"      GAMMA_CENTERED {'T' if centered else 'F'}\n"
                    "      SYMMETRY F\n"
                    "    &END KPOINTS\n"
                    "    &PRINT\n"
                    "      &KPOINTS ON\n"
                    "      &END KPOINTS\n"
                    "    &END PRINT\n")

    def xyz(row):
        return " ".join(f"{v:.8f}" for v in row)

    text = Path(__file__).with_name("energy_force.inp").read_text()
    spin_setting = ""
    if "uks" in spec or uks:
        spin_setting = f"    UKS {'T' if uks else 'F'}\n"
    return Template(text).substitute(
        cell="\n".join(f"    {key} [angstrom] {xyz(row)}" for key, row in zip("ABC", cell)),
        coordinates="\n".join(f"    {s} {xyz(row)}" for s, row in zip(symbols, atoms.positions)),
        kinds="\n".join(kinds), electronic_sampling=sampling, spin_setting=spin_setting,
        stress_setting="  STRESS_TENSOR ANALYTICAL\n" if stress else "",
        stress_print="    &STRESS_TENSOR ON\n    &END STRESS_TENSOR\n" if stress else "",
        solver=solver, project=project, **dict(spec, charge=charge, multiplicity=multiplicity),
    )


def number(text):
    value = float(text.upper().replace("D", "E"))
    require(np.isfinite(value), "Nonfinite CP2K value")
    return value


def one(pattern, text, description):
    hits = re.findall(pattern, text, re.M)
    require(len(hits) == 1, f"Expected one {description}, found {len(hits)}")
    return hits[0]


def _observed_reference(log, spec):
    charge, multiplicity, uks = _electronic_state(spec)
    if log.startswith("SYNTHETIC CP2K REPLAY"):
        require("kpoints" not in spec, "Synthetic CP2K replay needs the Gamma-only protocol")
        require((charge, multiplicity, uks) == (0, 1, False),
                "Synthetic CP2K replay needs a neutral restricted singlet protocol")
        return None
    actual = {"kpoints": [1, 1, 1], "gamma_centered": True, "kpoint_scheme": "Gamma-only"}
    found_charge = int(one(r"^[ \t]*DFT\| Charge[ \t]+([+-]?\d+)[ \t]*$", log, "CP2K charge"))
    require(found_charge == charge, "CP2K charge mismatch")
    found_multiplicity = int(one(r"^[ \t]*DFT\| Multiplicity[ \t]+(\d+)[ \t]*$",
                                 log, "CP2K multiplicity"))
    require(found_multiplicity == multiplicity, "CP2K multiplicity mismatch")
    spin = one(r"^[ \t]*DFT\| Spin [^\n]+?[ \t]+(RKS|UKS)[ \t]*$", log, "CP2K spin restriction")
    require((spin == "UKS") == uks, "CP2K spin restriction mismatch")
    # Keep the observed-reference payload stable for archived default labels.
    if "uks" in spec or (charge, multiplicity, uks) != (0, 1, False):
        actual.update(charge=found_charge, multiplicity=found_multiplicity, uks=spin == "UKS")
    if "kpoints" in spec:
        mesh, centered = _mesh_settings(spec, spec["periodic"])
        scheme = one(r"^\s*BRILLOUIN\| K-point scheme\s+([^\n]+?)\s*$", log,
                     "electronic k-point scheme")
        require(scheme == "Monkhorst-Pack", "CP2K electronic k-point scheme mismatch")
        grid = one(r"^\s*BRILLOUIN\| K-Point grid\s+(\d+)\s+(\d+)\s+(\d+)\s*$", log,
                   "electronic k-point grid")
        require(tuple(map(int, grid)) == mesh, "CP2K electronic k-point grid mismatch")
        matches = re.findall(r"^\s*BRILLOUIN\| Gamma-centered k-point mesh\s+(ON|OFF)\s*$", log, re.M)
        require(matches in ([], ["ON"], ["OFF"]) and (matches == ["ON"]) == centered,
                "CP2K electronic k-point centering mismatch")
        require(not re.search(r"^\s*BRILLOUIN\| K-Point point group symmetrization\s+ON\s*$", log, re.M),
                "CP2K point-group reduction differs from the reference protocol")
        actual.update(kpoints=list(mesh), gamma_centered=centered, kpoint_scheme=scheme)
    else:
        require(not re.search(r"^\s*BRILLOUIN\| K-(?:point scheme|Point grid)\b", log, re.M),
                "Expected Gamma-only electronic sampling")
    for key, heading in (("cutoff", "Density cutoff"), ("rel_cutoff", "Relative density cutoff")):
        hartree = number(one(rf"^\s*QS\| {heading} \[a\.u\.\]:\s+({NUM})\s*$", log, heading.lower()))
        # Quickstep reports these values to a tenth of a Hartree.
        require(np.isclose(hartree, float(spec[key]) / 2, atol=.050000001, rtol=0),
                f"CP2K {heading.lower()} mismatch")
        actual[key] = 2 * hartree
    return actual


def _stress_tensor(log, spec):
    enabled = _stress_enabled(spec, spec["periodic"], frozen=True)
    headers = list(re.finditer(
        r"^[ \t]*STRESS\|[ \t]+(Analytical|Numerical) stress tensor \[([^\]\n]+)\][ \t]*$",
        log, re.M,
    ))
    if not enabled:
        require(not headers, "Unexpected CP2K stress for an energy/force protocol")
        return None, None

    require(len(headers) == 1, "Expected one CP2K stress tensor")
    method, unit = headers[0].groups()
    require(method == "Analytical", "Expected CP2K analytical stress")
    require(unit in ("GPa", "bar"), f"Unexpected CP2K stress unit: {unit}")
    lines = log[headers[0].end():].split("\n", 6)[1:6]
    require(len(lines) >= 4 and lines[0].split() == ["STRESS|", "x", "y", "z"],
            "Missing CP2K stress columns")
    require(len(lines) == 4 or not re.match(r"[ \t]*STRESS\|[ \t]+[xyz][ \t]", lines[4]),
            "Extra CP2K stress row")
    matrix = []
    for axis, line in zip("xyz", lines[1:4], strict=True):
        match = re.fullmatch(rf"[ \t]*STRESS\|[ \t]+{axis}[ \t]+{TRIPLE}[ \t]*", line)
        require(match is not None, f"Invalid or nonfinite CP2K stress row: {axis}")
        row = [float(value.upper().replace("D", "E")) for value in match.groups()]
        require(np.isfinite(row).all(), f"Nonfinite CP2K stress row: {axis}")
        matrix.append(row)
    # CP2K prints virial divided by volume, positive in compression.
    stress = -np.asarray(matrix) * (GPa * (1e-4 if unit == "bar" else 1.))
    require(np.allclose(stress, stress.T, atol=1e-8, rtol=0), "CP2K stress is not symmetric")
    stress = (stress + stress.T) / 2
    return stress[(0, 1, 2, 1, 0, 0), (0, 1, 2, 2, 2, 1)].tolist(), unit


def parse_output(log, atoms, spec, *, include_protocol=False):
    require(log.count("PROGRAM ENDED AT") == 1 and "[ABORT]" not in log,
            "CP2K output incomplete or aborted")
    require("SCF run NOT converged" not in log, "CP2K SCF failed")
    one(r"^\s*GLOBAL\| Run type\s+ENERGY_FORCE\s*$", log, "ENERGY_FORCE")
    periodic = spec["periodic"]
    require(periodic in BOUNDARIES, f"Unsupported CP2K boundary: {periodic}")
    _, solver = BOUNDARIES[periodic]
    one(rf"^\s*POISSON\| Solver\s+{solver}\s*$", log, f"{solver} solver")
    one(rf"^\s*POISSON\| Periodicity\s+{periodic}\s*$", log, f"{periodic} periodicity")
    observed = _observed_reference(log, spec)
    temperature = number(one(rf"^\s*Electronic temperature \[K\]:\s+({NUM})\s*$", log, "temperature"))
    require(temperature == spec["temperature"], "CP2K temperature mismatch")
    eps = number(one(rf"^\s*eps_scf:\s+({NUM})\s*$", log, "SCF threshold"))
    require(np.isclose(eps, spec["eps_scf"], atol=0, rtol=1e-7), "CP2K SCF threshold mismatch")
    steps = int(one(r"SCF run converged in\s+(\d+)\s+steps", log, "SCF convergence"))
    require("SCF WAVEFUNCTION OPTIMIZATION" in log, "Missing SCF table")
    scf = log.split("SCF WAVEFUNCTION OPTIMIZATION", 1)[1].split("SCF run converged", 1)[0]
    last = one(rf"^\s*{steps}\s+\S+?\s*{NUM}\s+{NUM}\s+({NUM})\s+{NUM}\s+{NUM}\s*$",
               scf, "last SCF residual")
    require(0 <= number(last) <= eps, "CP2K final SCF residual too large")
    energy = number(one(rf"^\s*ENERGY\| Total FORCE_EVAL.*?\[hartree\]\s+({NUM})\s*$", log, "energy"))
    entropy = number(one(rf"^\s*Electronic entropic energy:\s+({NUM})\s*$", log, "electronic entropy"))
    coord = "MODULE QUICKSTEP: ATOMIC COORDINATES IN ANGSTROM"
    force = "FORCES| Atomic forces [hartree/bohr]"
    require(log.count(coord) == log.count(force) == 1 and "FORCES| Sum" in log,
            "Missing or repeated geometry/force table")
    rows = re.findall(rf"^\s*(\d+)\s+\d+\s+([A-Z][a-z]?)\s+\d+\s+{TRIPLE}\s+{NUM}\s+{NUM}\s*$",
                      log.split(coord, 1)[1].split(force, 1)[0], re.M)
    require([(int(i), x) for i, x, *_ in rows] == list(enumerate(atoms.symbols, 1)),
            "CP2K output atom order mismatch")
    require(np.allclose([[number(v) for v in row[2:]] for row in rows],
                        atoms.positions, atol=5.1e-7, rtol=0), "CP2K output geometry changed")
    forces = re.findall(rf"^\s*FORCES\|\s+(\d+)\s+{TRIPLE}\s+({NUM})\s*$",
                        log.split(force, 1)[1].split("FORCES| Sum", 1)[0], re.M)
    require([int(row[0]) for row in forces] == list(range(1, len(atoms) + 1)), "CP2K force row mismatch")
    vectors = np.array([[number(v) for v in row[1:4]] for row in forces])
    require(np.allclose(np.linalg.norm(vectors, axis=1), [number(row[4]) for row in forces],
                        rtol=1e-6, atol=1e-9), "CP2K force norms mismatch")
    label = {
        "geometry_id": geometry_id(atoms), "atom_ids": atoms.arrays["atom_id"].tolist(),
        "energy": energy * Hartree, "forces": (vectors * Hartree / Bohr).tolist(),
        "energy_unit": "eV", "force_unit": "eV/angstrom", "energy_quantity": spec["energy_quantity"],
        "electronic_entropy_hartree": entropy, "scf_steps": steps, "scf_residual": number(last),
    }
    stress, unit = _stress_tensor(log, spec)
    if stress is not None:
        label.update(stress=stress, **_stress_convention())
        if observed is not None:
            observed.update(stress=True, **_stress_convention(),
                            cp2k_stress_unit=unit, cp2k_stress_sign="compression_positive")
    if include_protocol and observed is not None:
        label["observed_reference_protocol"] = observed
    return checked_label(label, atoms)


def read_case(result, job, bundle, atoms):
    """Verify a portable single-point result against its frozen inputs."""
    require((result / "exit-code").read_text().strip() == "0", "CP2K exit was nonzero")
    expected = {"input.inp": job["input_sha256"],
                **{f"../../assets/{key}": value for key, value in bundle["asset_hashes"].items()}}
    actual = {}
    for line in (result / "input-hashes").read_text().splitlines():
        value, filename = line.split(maxsplit=1)
        require(filename not in actual, "Duplicate CP2K input or asset hash")
        actual[filename] = value
    require(expected == actual, "CP2K input or asset hash mismatch")
    payload = (result / "output.log").read_bytes()
    log = payload.decode()
    require(log.startswith("SYNTHETIC CP2K REPLAY") == (bundle["mode"] == "replay"),
            "Output backend does not match bundle")
    label = parse_output(log, atoms, bundle["protocol"], include_protocol=True)
    label.update(input_sha256=job["input_sha256"], output_sha256=hashlib.sha256(payload).hexdigest())
    return label
