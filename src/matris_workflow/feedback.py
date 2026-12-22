"""Quarantine unlabelled recoil candidates. Never modify a project or a label budget."""

from hashlib import sha256 as digest_bytes
from io import StringIO
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers
from scipy.spatial import cKDTree

from .manifest import geometry_id, require, save, unordered_geometry_id
from .trust import open_regular, sha256

_FIELDS = {
    "frame_index", "source_frame", "trajectory_sha256", "run_sha256", "potential_sha256",
    "direction", "energy_eV", "time_fs", "seed", "min_distance_A", "uncertainty_eV_A", "reason",
}
_COMMON = ("trajectory_sha256", "run_sha256", "potential_sha256", "direction", "energy_eV", "seed")
_HEADER = re.compile(r'Lattice="([^"]+)"\s+Properties=species:S:1:pos:R:3\s+pbc="T T T"')


def _snapshot(path, limit):
    with open_regular(path) as stream:
        data = stream.read(limit + 1)
    require(0 < len(data) <= limit, f"Empty or oversized {path.name}")
    return data, digest_bytes(data).hexdigest()


def _unique(items):
    require(len(dict(items)) == len(items), "Duplicate feedback key")
    return dict(items)


def _finite(value):
    return type(value) in (int, float) and abs(value) <= sys.float_info.max


def _validate(row, index, rows):
    require(isinstance(row, dict) and row.keys() == _FIELDS, "Unexpected feedback fields")
    for field in ("trajectory_sha256", "run_sha256", "potential_sha256"):
        sha256(row[field])
    require(all(type(row[k]) is int and row[k] >= 0 for k in ("frame_index", "source_frame", "seed"))
            and row["frame_index"] == index, "Invalid candidate index or seed")
    require(all(_finite(row[k]) and row[k] >= 0 for k in ("energy_eV", "time_fs", "min_distance_A")),
            "Invalid recoil measurements")
    direction = row["direction"]
    require(isinstance(direction, list) and len(direction) == 3 and all(map(_finite, direction))
            and math.isclose(math.hypot(*direction), 1., abs_tol=1.e-8), "Expected a unit direction")
    error = row["uncertainty_eV_A"]
    require(row["reason"] in ("high_energy", "short_range", "uncertain") and
            ((error is None and row["reason"] != "uncertain") or (_finite(error) and error >= 0)),
            "Missing reason or invalid uncertainty")
    if index:
        require(all(row[key] == rows[0][key] for key in _COMMON)
                and row["source_frame"] > rows[index-1]["source_frame"]
                and row["time_fs"] > rows[index-1]["time_fs"], "Inconsistent source trajectory")


def _nearest(atoms):
    # The fractional minimum-image norm, times the cell's smallest singular
    # value, is a lower bound for the Cartesian distance in any image. Check
    # only nearby pairs, even in skewed cells, without forming an N×N matrix.
    fractional = atoms.get_scaled_positions() % 1.
    if atoms.cell.orthorhombic:
        lengths = atoms.cell.lengths()
        positions = (fractional * lengths) % lengths
        return cKDTree(positions, boxsize=lengths).query(positions, k=2)[0][:, 1].min()
    tree = cKDTree(fractional, boxsize=1.)
    distances, indices = tree.query(fractional, k=2)
    i = int(distances[:, 1].argmin())
    nearest = atoms.get_distance(i, indices[i, 1], mic=True)
    scale = np.linalg.svd(atoms.cell.array, compute_uv=False)[-1]
    require(scale > 0 and nearest > 0, "Overlapping atoms or singular cell")
    for index, point in enumerate(fractional):
        others = [j for j in tree.query_ball_point(point, nearest / scale) if j > index]
        if others:
            nearest = min(nearest, atoms.get_distances(index, others, mic=True).min())
    return nearest


def _geometry(stream, minimum):
    # Only the v1 unlabelled EXTXYZ subset is accepted. A general reader can
    # silently discard extra columns or attach energies and other results.
    size = int(stream.readline())
    header = _HEADER.fullmatch(stream.readline().strip())
    require(2 <= size <= 4096 and header, "Expected 2–4096 atoms and a geometry-only periodic header")
    cell = np.array(header[1].split(), dtype=float).reshape((3, 3))
    require(np.isfinite(cell).all() and 0 < np.linalg.det(cell) < math.inf, "Invalid periodic cell")
    symbols, positions = [], []
    for _ in range(size):
        symbol, x, y, z = stream.readline().split()
        require(atomic_numbers.get(symbol), "Unknown element")
        symbols.append(symbol)
        positions.append([float(x), float(y), float(z)])
    require(np.isfinite(positions).all(), "Nonfinite candidate positions")
    atoms = Atoms(symbols, positions, cell=cell, pbc=True)
    atoms.new_array("atom_id", np.arange(1, size + 1))
    require(minimum > 0 and math.isclose(_nearest(atoms), minimum, rel_tol=1.e-8),
            "Minimum distance differs from the candidate")
    return atoms


def quarantine_feedback(bundle: str | Path, output: str | Path, *,
                        manifest_sha256: str | None = None, exclude_sha256=()) -> dict:
    """Check one trajectory and index unique candidates for human review.

    Optional out-of-band exclusions are hashes of protected runs, trajectories
    or geometries, never paths to evaluation labels. No approval is inferred.
    """
    root, target = Path(bundle), Path(output)
    require(root.is_dir() and not root.is_symlink(), "Expected a feedback directory")
    require(not target.resolve().is_relative_to(root.resolve()), "Select a review directory outside the source")
    require(not os.path.lexists(target), "Choose a new quarantine directory")
    excluded = {sha256(item) for item in exclude_sha256}
    sidecar, identity = _snapshot(root / "feedback.json", 4 * 1024**2)
    if manifest_sha256 is not None:
        require(identity == sha256(manifest_sha256), "Changed feedback manifest")
    doc = json.loads(sidecar, object_pairs_hook=_unique)
    require(isinstance(doc, dict) and doc.keys() == {"schema_version", "kind", "split", "dataset_sha256", "frames"}
            and type(doc["schema_version"]) is int and doc["schema_version"] == 1
            and doc["kind"] == "recoil_candidates" and doc["split"] == "candidate"
            and isinstance(doc["frames"], list) and doc["frames"], "Expected candidate-only recoil feedback v1")
    for index, row in enumerate(doc["frames"]):
        _validate(row, index, doc["frames"])
    trajectory, batch = doc["frames"][0]["trajectory_sha256"], doc["frames"][0]["run_sha256"]
    expected = sha256(doc["dataset_sha256"])
    require(excluded.isdisjoint((expected, trajectory, batch)), "Excluded feedback source")
    payload, digest = _snapshot(root / "candidates.extxyz", 64 * 1024**2)
    require(digest == expected, "Changed feedback dataset")
    stream = StringIO(payload.decode("ascii"))
    records, seen, species = [], {}, None
    for index, row in enumerate(doc["frames"]):
        atoms = _geometry(stream, row["min_distance_A"])
        if species is None:
            species = atoms.numbers
        require(np.array_equal(species, atoms.numbers), "Trajectory changed atom types or order")
        ordered, sites = geometry_id(atoms), unordered_geometry_id(atoms)
        require(excluded.isdisjoint((ordered, sites)), "Excluded geometry")
        record = dict(row, trajectory_id=trajectory, batch_id=batch, geometry_id=ordered,
                      unordered_geometry_id=sites, split_groups=[["geometry", sites]])
        original = seen.setdefault(sites, index)
        if original != index:
            record["duplicate_of"] = original
        records.append(record)
    require(not stream.read().strip(), "Unlisted candidate frames")
    report = dict(schema_version=1, kind="recoil_review", status="review_required",
                  manifest_sha256=identity, dataset_sha256=digest, candidates=len(seen),
                  duplicates=len(records)-len(seen), exclusions_checked=len(excluded))
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        folder = Path(temp) / "quarantine"
        folder.mkdir(mode=0o700)
        (folder / "candidates.extxyz").write_bytes(payload)
        (folder / "feedback.json").write_bytes(sidecar)
        save(folder / "review.json", dict(report, frames=records))
        folder.rename(target)
    return dict(report, output=str(target))
