"""One-way local migration for the selected-epoch hardlinks created by MLIPTune 0.7."""
import hashlib
import io
import json
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory

from .backends import get_backend
from .errors import IntegrityError
from .manifest import canonical
from .run import Run, STAGES, VERSIONS
from .run_archive import _files, _path, _snapshot, _unique
from .training import select_candidate
from .trust import checked, service_mode, sha256


def _root(source):
    root = Path(source).absolute()
    checked(not service_mode(), "Legacy Run migration is local only")
    checked(".." not in root.parts and root.is_dir() and not root.is_symlink(), "Invalid legacy Run directory")
    return root.resolve(strict=True)


def _scan(root):
    """Reject every link except an internal pair. Even skipped locks must be ordinary files."""
    files, links = {}, {}
    for path in sorted(root.rglob("*")):
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode):
            continue
        checked(stat.S_ISREG(info.st_mode), "Legacy Run contains a symlink or special file")
        name = path.relative_to(root)
        if name.parts[0] == "rounds":
            checked(len(name.parts) >= 3 and name.parts[1].isdecimal(), "Invalid legacy round")
        parts = name.parts[2:] if name.parts[0] == "rounds" else name.parts
        if parts and (parts[0] == "replay-results" or len(parts) == 1 and parts[0] in
                      (".lock", ".campaign.lock", ".handoff.lock")):
            checked(info.st_nlink == 1, "Linked scratch or lock file")
            continue
        checked(parts[0] in (*STAGES, "inputs", "labels", "collection.json"), "Undeclared legacy file")
        _path("run/" + name.as_posix())
        checked(info.st_nlink in (1, 2), "Legacy Run contains an external or ambiguous link")
        if info.st_nlink == 2:
            links.setdefault((info.st_dev, info.st_ino), []).append(name)
        files[name] = info
    checked(links and all(len(pair) == 2 for pair in links.values()), "Expected internal legacy candidate pairs")
    for first, second in links.values():
        checked(any(active.parent.name == "train" and active.name in
                    ("candidate.json", "candidate.model", "candidate.pth.tar")
                    and winner.parent == active.parent / "candidates"
                    for active, winner in ((first, second), (second, first))),
                "Unexpected hardlink outside a legacy candidate pair")
    return files


def _fingerprint(info):
    return info.st_dev, info.st_ino, info.st_nlink, info.st_size, info.st_ctime_ns, info.st_mtime_ns


def _read_file(path, info, output):
    # Deliberately separate from trust.open_regular: normal loads and archives still reject all links.
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        checked(_fingerprint(os.fstat(stream.fileno())) == _fingerprint(info), "Legacy Run file changed")
        checksum = hashlib.sha256()
        while block := stream.read(1024 * 1024):
            checksum.update(block)
            if output is not None:
                output.write(block)
        checked(_fingerprint(path.lstat()) == _fingerprint(info) == _fingerprint(os.fstat(stream.fileno())),
                "Legacy Run file changed during read")
    return checksum.hexdigest()


def _record(root, path, files):
    checked(path in files and files[path].st_nlink == 1 and files[path].st_size <= 16 * 1024**2,
            "Missing or oversized legacy record")
    data = io.BytesIO()
    _read_file(root / path, files[path], data)
    result = json.loads(data.getvalue(), object_pairs_hook=_unique)
    canonical(result)
    return result


def _candidate(root, train, files, hashes):
    fit = _record(root, train / "report.json", files)
    receipt = _record(root, train / "receipt.json", files)
    suffix = ".json" if fit["backend"] == "replay" else get_backend(fit["backend"]).suffix
    active = train / ("candidate" + suffix)
    selected = select_candidate(fit["candidates"])
    prefix = f"seed-{selected['seed']}-" if "seed" in selected else ""
    name = f"candidates/{prefix}{selected['profile']}-{selected['epoch']:03d}{suffix}"
    winner = train / name
    checked(fit["candidate"] == active.name and selected["candidate"] == name
            and all(fit[key] == value for key, value in selected.items() if key != "candidate"),
            "Legacy active checkpoint does not match the selected epoch")
    # A copy between rounds may have split an earlier pair into two ordinary files.
    checked(active in files and winner in files and (files[active].st_nlink == files[winner].st_nlink == 1
            or os.path.samestat(files[active], files[winner])), "Wrong legacy candidate link")
    expected = {path.relative_to(train).as_posix(): hashes[path.as_posix()] for path in files
                if path.is_relative_to(train) and path != train / "receipt.json"}
    checked(all(receipt[key] == value for key, value in VERSIONS.items()) and receipt["files"] == expected
            and receipt["dependencies"] == {"label-pack": hashes[(train.parent / "label-pack/receipt.json").as_posix()]}
            and hashes[active.as_posix()] == hashes[winner.as_posix()] == sha256(fit["sha256"]),
            "Legacy training receipt or candidate digest mismatch")
    if files[active].st_nlink == 2:
        return {"active": active.as_posix(), "selected": winner.as_posix()}


def _inventory(root, destination=None):
    try:
        files = _scan(root)
        # Never even hash an evaluation label accidentally stored inside a historical Run.
        rounds = {Path(), *(Path(*p.parts[:2]) for p in files if p.parts[0] == "rounds")}
        for stage in rounds:
            inventory = _record(root, stage / "inputs/inventory.json", files)
            for row in inventory["evaluation"]:
                label = Path(row["label"])
                checked(not label.is_absolute() and ".." not in label.parts
                        and not (root / stage / "inputs/data" / label).exists(),
                        "Independent labels must remain external")
        hashes = {}
        for path, info in files.items():
            if destination is None:
                checksum = _read_file(root / path, info, None)
            else:
                target = destination / path
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as output:
                    checksum = _read_file(root / path, info, output)
            hashes[path.as_posix()] = checksum
        trains = [p.parent for p in files if p.parts[-2:] == ("train", "report.json")]
        pairs = [pair for train in trains if (pair := _candidate(root, train, files, hashes))]
        checked(len(pairs) * 2 == sum(f.st_nlink == 2 for f in files.values()), "Undeclared legacy link")
        checked({p: _fingerprint(f) for p, f in files.items()} ==
                {p: _fingerprint(f) for p, f in _scan(root).items()}, "Legacy Run changed during inspection")
        inventory = dict(schema_version=1, kind="legacy_run", files=hashes, candidate_links=pairs)
        return dict(inventory, inventory_sha256=hashlib.sha256(canonical(inventory)).hexdigest())
    except IntegrityError:
        raise
    except (OSError, KeyError, TypeError, AttributeError, ValueError, IndexError, OverflowError) as exc:
        raise IntegrityError("Invalid legacy Run") from exc


def inspect_legacy_run(source: str | Path) -> dict:
    """Inventory an operator-owned, offline legacy Run. A digest alone never proves provenance."""
    return _inventory(_root(source))


def migrate_legacy_run(source: str | Path, destination: str | Path, *, trusted_inventory_sha256: str) -> Run:
    """Copy a reviewed v0.7 Run to a new directory, preserving bytes and splitting candidate hardlinks."""
    root = _root(source)
    pin = sha256(trusted_inventory_sha256)
    target = Path(destination).absolute()
    checked(".." not in target.parts and not os.path.lexists(target)
            and not target.resolve().is_relative_to(root), "Choose a new directory outside the legacy Run")
    # Run resolves its root. Use the same namespace for the paths compared in
    # _snapshot when a temporary parent is an alias (e.g. /var on macOS).
    target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / "run"
        staged.mkdir(mode=0o700)
        report = _inventory(root, staged)
        checked(report["inventory_sha256"] == pin, "Legacy inventory differs from the reviewed digest")
        paths = _files(staged)
        _snapshot(Run(staged), paths)
        checked(not os.path.lexists(target), "Migration destination already exists")
        staged.rename(target)
    return Run(target)
