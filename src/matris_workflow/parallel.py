"""Closed, ordered SevenNet TorchScript directory. No checkpoint deserialization."""

import hashlib
import json
import math
import os
from pathlib import Path
import re

from ase.data import atomic_numbers

from .backends import validate_modal
from .manifest import require
from .trust import open_regular


INTERFACE = "e3gnn/parallel"
MANIFEST = "export_manifest.json"


def layer_files(directory, count):
    require(type(count) is int and 1 <= count <= 64, "Invalid message-passing layer count")
    files = []
    for index in range(count):
        name = f"deployed_parallel_{index}.pt"
        with open_regular(directory / name) as handle:
            before = os.fstat(handle.fileno())
            fingerprint = hashlib.sha256()
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                fingerprint.update(block)
            after = (directory / name).lstat()
        require(before.st_size > 0 and os.path.samestat(before, after) and before.st_mtime_ns == after.st_mtime_ns
                and before.st_size == after.st_size, "Parallel layer changed during verification")
        files.append(dict(name=name, size=before.st_size, sha256=fingerprint.hexdigest()))
    return files


def bundle_id(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _unique(pairs):
    keys = dict(pairs)
    require(len(keys) == len(pairs), "Duplicate export manifest key")
    return keys


def verify_parallel_export(directory, manifest_sha256):
    """Require a separately recorded manifest pin and exactly the listed layer files."""
    root = Path(directory)
    require(".." not in root.parts and not root.is_symlink() and root.is_dir(), "Expected a model directory")
    try:
        with open_regular(root / MANIFEST) as handle:
            data = handle.read(1024 * 1024 + 1)
        require(len(data) <= 1024 * 1024 and hashlib.sha256(data).hexdigest() == manifest_sha256,
                "Missing or changed export manifest")
        report = json.loads(data, object_pairs_hook=_unique)
        require(isinstance(report, dict) and report.get("kind") == "interatomic_potential"
                and report.get("schema_version") == 2 and report.get("backend") == "sevennet"
                and report.get("interface") == INTERFACE and report.get("dtype") in ("float32", "float64")
                and report.get("md_validated") is False and report.get("irradiation_validated") is False
                and isinstance(report.get("model_sha256"), str) and re.fullmatch("[a-f0-9]{64}", report["model_sha256"]),
                "Invalid parallel export identity")
        elements, cutoff = report.get("elements"), report.get("cutoff_A")
        require(isinstance(elements, list) and elements and all(isinstance(s, str) and atomic_numbers.get(s)
                for s in elements) and len(elements) == len(set(elements))
                and type(cutoff) in (float, int) and math.isfinite(cutoff) and cutoff > 0,
                "Invalid element order or cutoff")
        if "modal" in report or "available_modals" in report:
            modes = report.get("available_modals")
            require(isinstance(modes, list) and report.get("modal") in modes, "Missing or invalid modal")
            for name in modes:
                validate_modal("sevennet", name)
            require(len(set(modes)) == len(modes), "Duplicate modal")
        files = layer_files(root, report.get("message_passing_layers"))
        require({p.name for p in root.iterdir()} == {MANIFEST, *(entry["name"] for entry in files)}
                and report.get("files") == files and report.get("artifact_sha256") == bundle_id(files),
                "Missing, extra or changed parallel model layers")
    except (OSError, OverflowError) as error:
        raise ValueError("Missing or unreadable SevenNet parallel model") from error
    return report
