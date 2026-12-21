"""Retain selected checkpoints without changing any frozen training report or receipt."""
from pathlib import Path

from .backends import get_backend
from .manifest import load
from .trust import checked, sha256


def omitted_candidates(fit):
    """The active candidate has its own file. Committee members still use epoch paths."""
    if fit["backend"] == "replay":
        return {}
    suffix = get_backend(fit["backend"]).suffix
    members = {row["candidate"] for row in fit.get("ensemble", {}).get("members", [])}
    omitted = {}
    for row in fit["candidates"]:
        name = row["candidate"]
        checked(Path(name).parent == Path("candidates") and name == Path(name).as_posix()
                and name.endswith(suffix), "Invalid native epoch checkpoint")
        if name not in members:
            omitted[name] = sha256(row["sha256"])
    return omitted


def training_files(train, actual, original):
    """Account only for the exact omitted epoch set of a restored, authenticated round."""
    root = train.parent
    if "iteration_parent" in load(root / "inputs/config.json"):
        root = root.parent.parent
    handoff = root / ".handoff.json"
    if not handoff.is_file():
        return actual
    receipt = load(handoff)
    if receipt.get("checkpoint_policy") != "selected_only":
        return actual
    prefix = "run/" + train.relative_to(root).as_posix() + "/"
    omitted = {name[len(prefix):]: pin for name, pin in receipt["omitted_checkpoints"].items()
               if name.startswith(prefix)}
    if not omitted:
        return actual
    checked(not actual.keys() & omitted.keys() and omitted == omitted_candidates(load(train / "report.json")),
            "Epoch checkpoints differ from the authenticated selection")
    checked(all(original.get(name) == pin for name, pin in omitted.items()),
            "Omitted checkpoints differ from the original training receipt")
    return actual | omitted
