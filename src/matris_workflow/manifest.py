"""Canonical identities and validated geometry/oracle records."""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
from ase.io import read, write

from .errors import IntegrityError


_streamed_files = ContextVar("mliptune_streamed_files", default=None)


def _file_stamp(info):
    return info.st_dev, info.st_ino, info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@contextmanager
def _streamed_digests(records):
    """Reuse just-verified file hashes inside one archive transaction, never across stages."""
    binding = _streamed_files.set(records)
    try:
        yield
        for path, (stamp, _) in records.items():
            if _file_stamp(path.lstat()) != stamp:
                raise IntegrityError(f"File changed during Run transfer: {path.name}")
    finally:
        _streamed_files.reset(binding)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(data):
    return (json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2,
                       allow_nan=False) + "\n").encode()


def digest(path):
    path = Path(path)
    records = _streamed_files.get()
    if records is not None and path in records:
        stamp, checksum = records[path]
        if _file_stamp(path.lstat()) != stamp:
            raise IntegrityError(f"File changed during Run transfer: {path.name}")
        return checksum
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save(path, data):
    Path(path).write_bytes(canonical(data))


def load(path):
    return json.loads(Path(path).read_text())


def token(value):
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value),
            f"Invalid identifier: {value!r}")
    return value


def child(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    require(path.is_relative_to(root), f"Path outside bundle: {relative}")
    return path


def protected_files(paths):
    """Detect reserved paths and inode aliases using metadata alone."""
    names = {Path(path).resolve() for path in paths}
    identities = set()
    for name in names:
        if name.exists():
            info = name.stat()
            identities.add((info.st_dev, info.st_ino))

    def protected(path):
        path = Path(path).resolve()
        if path in names:
            return True
        if not path.exists():
            return False
        info = path.stat()
        return (info.st_dev, info.st_ino) in identities

    return protected


def geometry(path):
    atoms = read(path, index=0, format="extxyz")
    require(len(atoms) and atoms.has("atom_id"), f"Missing stable atom IDs: {path}")
    ids = atoms.arrays["atom_id"]
    require(ids.shape == (len(atoms),) and ids.dtype.kind in "iu"
            and len(set(ids)) == len(atoms), f"Invalid atom IDs: {path}")
    require(np.isfinite(atoms.positions).all() and np.isfinite(atoms.cell[:]).all()
            and atoms.cell.volume > 0, f"Invalid geometry: {path}")
    return atoms


def write_geometry(path, atoms):
    clean = atoms.copy()
    clean.info.clear()
    clean.set_constraint()
    for name in set(clean.arrays) - {"numbers", "positions", "atom_id", "mobile"}:
        del clean.arrays[name]
    write(path, clean, format="extxyz", write_results=False)


def geometry_id(atoms):
    # Canonicalize ordering and periodic wrapping. The artifact hash still binds original order.
    order = np.argsort(atoms.arrays["atom_id"])
    frac = atoms.get_scaled_positions(wrap=True)[order]
    frac = np.round(frac, 8)
    frac[:, atoms.pbc] %= 1
    frac[frac == 0] = 0
    values = [atoms.arrays["atom_id"][order].tolist(), atoms.numbers[order].tolist(),
              frac.tolist(), atoms.cell[:].round(8).tolist(), atoms.pbc.tolist()]
    return hashlib.sha256(canonical(values)).hexdigest()


def unordered_geometry_id(atoms):
    """Identify the same cell and atomic sites independently of trajectory IDs."""
    fractional = atoms.get_scaled_positions(wrap=True).round(8)
    fractional[:, atoms.pbc] %= 1
    fractional[fractional == 0] = 0
    sites = sorted(zip(atoms.numbers.tolist(), fractional.tolist(), strict=True))
    identity = [sites, atoms.cell[:].round(8).tolist(), atoms.pbc.tolist()]
    return hashlib.sha256(canonical(identity)).hexdigest()


def same_path(a, b):
    return (np.array_equal(a.arrays["atom_id"], b.arrays["atom_id"])
            and np.array_equal(a.numbers, b.numbers) and np.array_equal(a.pbc, b.pbc)
            and np.allclose(a.cell[:], b.cell[:], rtol=0, atol=1e-8))


def paths_overlap(a, b, tolerance, *, ignore_ids=False):
    if geometry_id(a) == geometry_id(b):
        return True
    if ignore_ids and unordered_geometry_id(a) == unordered_geometry_id(b):
        return True
    order_a = np.argsort(a.arrays["atom_id"])
    order_b = np.argsort(b.arrays["atom_id"])
    left, right = a[order_a], b[order_b]
    if not same_path(left, right):
        return False
    from ase.geometry import find_mic
    _, distances = find_mic(left.positions - right.positions, left.cell, left.pbc)
    return bool(np.max(distances) <= tolerance)


def checked_label(record, atoms, *, energy_quantity="electronic_free_energy", require_stress=False):
    require(record.get("energy_unit") == "eV" and record.get("force_unit") == "eV/angstrom"
            and record.get("energy_quantity") == energy_quantity,
            "Unexpected label units or energy quantity")
    require(record.get("geometry_id") == geometry_id(atoms)
            and record.get("atom_ids") == atoms.arrays["atom_id"].tolist(),
            "Label geometry or atom order differs")
    force = np.asarray(record["forces"])
    require(force.shape == (len(atoms), 3) and force.dtype.kind in "iuf" and np.isfinite(force).all()
            and type(record["energy"]) in (int, float) and np.isfinite(record["energy"]),
            "Invalid label energy or forces")
    observed, protocol = record.get("observed_reference_protocol", {}), record.get("reference_protocol", {})
    require(isinstance(observed, dict) and isinstance(protocol, dict), "Invalid reference provenance")
    for key in observed.keys() & protocol.keys():
        if key in ("cutoff", "rel_cutoff") and protocol.get("functional") == "PBE-D3(BJ)":
            matches = np.isclose(observed[key], protocol[key], rtol=0, atol=.100000002)
        elif type(protocol[key]) in (float, int) and type(observed[key]) in (float, int):
            matches = np.isclose(observed[key], protocol[key], rtol=1.e-8, atol=1.e-12)
        else:
            matches = observed[key] == protocol[key]
        require(matches, f"Observed reference protocol differs from declared {key}")
    if require_stress or "stress" in record:
        require(record.get("stress_unit") == "eV/angstrom^3", "Missing or invalid stress unit")
        stress = np.asarray(record.get("stress"))
        require(stress.shape == (6,) and stress.dtype.kind in "iuf" and np.isfinite(stress).all(),
                "Missing or invalid stress components")
        protocol = record.get("reference_protocol", {})
        if protocol.get("stress") is True:
            for key in ("stress_unit", "stress_sign", "stress_method", "stress_order"):
                require(key in protocol and record.get(key) == protocol[key], f"Label stress convention differs: {key}")
    return record


def file_map(root):
    return {p.relative_to(root).as_posix(): digest(p)
            for p in sorted(root.rglob("*")) if p.is_file() and p.name != "receipt.json"}


def atomic_json(path, data):
    temporary = path.with_suffix(".tmp")
    save(temporary, data)
    os.replace(temporary, path)
