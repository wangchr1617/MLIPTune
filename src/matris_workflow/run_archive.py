"""A Run handoff authenticated outside the bundle. Never call tar.extract* or load a model here."""
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
from tempfile import TemporaryDirectory
import unicodedata
from uuid import uuid4
import zlib

from . import diagnostics, iteration, training
from .backends import get_backend
from .checkpoint_policy import omitted_candidates
from .errors import IntegrityError
from .file_lock import file_lock
from .manifest import _file_stamp, _streamed_digests, canonical, child, digest, load, save, token
from .run import Run, STAGES, VERSIONS
from .splits import validate_groups
from .stages import HANDOFFS, allowed, previous_receipt
from .trust import (authorize_restored, checked, manifest_pin, open_regular, regular, service_mode,
                    sha256, verify_archived_model)

ARCHIVE = "mliptune_run.tar.gz"
MANIFEST = "run_manifest.json"
_UNSET = object()
_PRIVATE = {".lock", ".campaign.lock", ".handoff.lock", ".handoff.json"}
_SECRET = re.compile(rb"(?i)(-----BEGIN [A-Z ]*PRIVATE KEY-----|authorization:\s*(basic|bearer)\s+|"
                     rb"[\"']?\b(password|passwd|secret|api[_-]?key|access[_-]?token|credentials|token)\b"
                     rb"[\"']?\s*[:=]\s*[^\s]|://[^/\s]+:[^/\s]+@)")


def _path(name):
    checked(isinstance(name, str) and name.startswith("run/") and "\\" not in name and ":" not in name
            and all(ch.isprintable() for ch in name)
            and all(p and not p.startswith(".") for p in name.split("/")), "Unsafe archive path")
    path = PurePosixPath(name)
    checked(path.name.upper() != "POTCAR" and not path.name.lower().endswith((".key", ".pem", ".env")),
            "Licensed or private files cannot enter a Run archive")
    return path


def _unique(pairs):
    result = {}
    for key, value in pairs:
        checked(key not in result, "Duplicate JSON field in handoff")
        result[key] = value
    return result


def _files(root, *, scan=True):
    """Transport only the frozen Run. Raw replay scratch is reproducible and never consumed on restore."""
    files = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        checked(not path.is_symlink(), "Symlinks are prohibited in a Run")
        if path.is_dir():
            continue
        regular(path)
        parts = relative.parts
        if parts[0] == "rounds":
            checked(len(parts) >= 3 and parts[1].isdecimal(), "Invalid round directory")
            parts = parts[2:]
        if (len(parts) == 1 and parts[0] in _PRIVATE) or parts[0] == "replay-results":
            continue
        checked(parts[0] in (*STAGES, "inputs", "labels", "collection.json"), "Undeclared Run file")
        key = "run/" + relative.as_posix()
        _path(key)
        if scan and path.suffix not in (".model", ".tar", ".pth"):
            with open_regular(path) as handle:
                tail = b""
                while block := handle.read(1024 * 1024):
                    checked(not _SECRET.search(tail + block), "Possible credential in Run data")
                    tail = block[-512:]
        files[key] = path
    return files


def _declared(run, reports):
    """Compute the allowed paths from the scientific records, independently of receipt.files."""
    root, inventory = run.root, run.inventory
    entries = {root / "inputs" / name for name in ("receipt.json", "inventory.json", "config.json")}
    native = {}
    if run.is_real:
        native[run._starting()] = run.config["model"]["sha256"]
        for i, member in enumerate(run.config.get("selection", {}).get("members", []), 1):
            native[root / "inputs/committee" / (str(i) + get_backend(member["backend"]).suffix)] = member["sha256"]
        if run.oracle.NAME == "cp2k":
            entries.update(root / "inputs/assets" / name for name in run.oracle.ASSETS)
    inputs = list(inventory["protocol_exclusions"])
    for branch in inventory["branches"]:
        inputs.extend(branch["windows"] if run.uses_stored_windows else [branch["seed"]])
    for name in ("replay", "development", "evaluation"):
        for row in inventory[name]:
            inputs.append(row["geometry"])
            if name != "evaluation":
                inputs.append(row["label"])
    entries.update(run._data(key) for key in inputs)
    for stage in reports:
        entries.update(root / stage / name for name in ("report.json", "receipt.json"))
    for row in reports.get("sample", {}).get("frames", []):
        entries.add(child(root / "sample", row["geometry"]))
    if "label-pack" in reports:
        pack = root / "label-pack"
        entries.update((pack / "run_case.sh", pack / "case-list.txt"))
        if run.oracle.NAME == "cp2k":
            case_files = ("geometry.extxyz", "input.inp")
            if run.is_real:
                entries.update(pack / "assets" / name for name in run.oracle.ASSETS)
        else:
            case_files = ("geometry.extxyz", "external-assets.tsv", *run.oracle.INPUTS)
        for job in reports["label-pack"]["jobs"]:
            key = token(job["id"])
            entries.update(pack / "cases" / key / name for name in case_files)
            if (root / "labels" / key).is_dir():
                entries.update(root / "labels" / key / name for name in
                               ("label.json", "receipt.json", *run.oracle.RESULT_FILES))
        if (root / "collection.json").is_file():
            entries.add(root / "collection.json")
    if fit := reports.get("train"):
        stage = root / "train"
        checked(fit["backend"] == run.backend, "Training backend differs from the Run")
        if run.is_real:
            suffix = get_backend(run.backend).suffix
            plan = fit["training_plan"]
            expected = {f"candidates/{prefix}{profile}-{epoch:03d}{suffix}"
                        for prefix in ([f"seed-{seed}-" for seed in plan.get("ensemble_seeds", [])] or [""])
                        for profile in plan["profiles"] for epoch in range(1, plan["epochs"] + 1)}
            checked(fit["candidate"] == "candidate" + suffix and len(fit["candidates"]) == len(expected)
                    and {row["candidate"] for row in fit["candidates"]} == expected,
                    "Candidate list differs from the frozen training schedule")
            winner = training.select_candidate(fit["candidates"])
            checked(all(fit.get(k) == winner.get(k) for k in ("sha256", "profile", "epoch", "seed")),
                    "Selected candidate differs from the training report")
            native[stage / fit["candidate"]] = fit["sha256"]
            for row in fit["candidates"]:
                native[stage / row["candidate"]] = row["sha256"]
            members = fit.get("ensemble", {}).get("members", [])
            checked([m["seed"] for m in members] == plan.get("ensemble_seeds", []),
                    "Missing or unexpected committee members")
            for member in members:
                candidates = [c for c in fit["candidates"] if c.get("seed") == member["seed"]]
                checked(candidates and training.select_candidate(candidates)["candidate"] == member["candidate"]
                        and member["candidate"] in expected and native[stage / member["candidate"]] == member["sha256"],
                        "Committee member was not produced by this fit")
        else:
            entries.update((stage / "candidate.json", stage / "candidates/synthetic-001.json"))
    checked(not any(path.name.lower().endswith((".model", ".pth.tar", ".pt", ".pth")) for path in entries),
            "Unregistered native model in a Run data file")
    return entries | set(native), native


def _data_digest(run, name):
    key = run._data(name).relative_to(run.root / "inputs").as_posix()
    return run.state["files"][key]


def _verify_inheritance(parent, current):
    """Compare verified receipts without regenerating a round or reading external data."""
    def model(item):
        return canonical({k: v for k, v in item.config["model"].items() if k not in ("weights", "sha256")})

    checked(model(parent) == model(current), "Model settings changed between rounds")
    selected = load(parent.root / "select/report.json")
    samples = load(parent.root / "sample/receipt.json")["files"]
    old = parent.inventory["replay"]
    history = current.inventory["replay"]
    checked(canonical(history[:len(old)]) == canonical(old)
            and canonical(current.inventory["replay_pairs"]) ==
                canonical(parent.inventory.get("replay_pairs", []) + selected["pairs"])
            and all(_data_digest(current, row[k]) == _data_digest(parent, row[k])
                    for row in old for k in ("geometry", "label")), "Previous training history changed")
    for row, frame in zip(history[len(old):], selected["frames"], strict=True):
        receipt = load(parent.root / "labels" / token(frame["id"]) / "receipt.json")
        geometry = child(parent.root / "sample", frame["geometry"]).relative_to(parent.root / "sample")
        checked(row["data_role"] == "target"
                and all(row[k] == frame[k] for k in ("id", "network", "recipe", "branch", "window"))
                and _data_digest(current, row["geometry"]) == samples[geometry.as_posix()]
                and _data_digest(current, row["label"]) == receipt["files"]["label.json"],
                "Carried label or geometry differs from the selected parent frame")


def _verify_fixed_terminal(run, rounds, total):
    """Only the last interval of a complete fixed campaign can own this status."""
    # _snapshot obtained these rounds through iteration._rounds, which binds every
    # parent receipt, checkpoint, committee and MD restart to the following round.
    first = rounds[0]
    checked(first._is_iteration_root and rounds[-1] is run and type(total) is int
            and len(rounds) == total >= 2, "Pending status requires the entire fixed campaign")

    def frozen(item):
        cfg, inventory = item.config, item.inventory
        records = inventory["development"] + inventory["evaluation"]
        inputs = [r["geometry"] for r in records] + [r["label"] for r in inventory["development"]]
        return canonical([item.backend, cfg["sampling"], cfg["label_budget"], cfg["gates"], cfg.get("training"),
                          item.oracle.reference_protocol(item.oracle_settings, item.recipe),
                          inventory["development"], inventory["evaluation"], inventory.get("sealed_evaluation"),
                          [_data_digest(item, name) for name in inputs]])

    expected = frozen(first)
    for item in rounds:
        config = item.config
        fit = load(item.root / "train/report.json")
        checked(item.is_real and config["sampling"].get("adaptive") is False and frozen(item) == expected
                and "iteration_feedback" not in config and not (item.root / "continuation").exists()
                and type(config.get("iteration_parent", {}).get("round", 1)) is int
                and fit["mode"] == config["mode"] == "real" and fit["backend"] == item.backend
                and fit["starting_checkpoint_sha256"] == config["model"]["sha256"]
                and load(item.root / "train/receipt.json").get("dependencies") ==
                    {"label-pack": digest(item.root / "label-pack/receipt.json")},
                "Inconsistent fixed campaign history")
        if item is not run:
            checked(not (item.root / "validate").exists() and fit["admitted"] is True
                    and fit["development"]["passed"] is True and fit["regressions"] == [],
                    "The preceding round must be admitted and unevaluated")


def _verify_pending(run, reports, rounds, total):
    """v0.7 could publish a rejected fit's status before touching the holdout."""
    fit = reports.get("train")
    mode = "real" if run.is_real else "replay"
    train = run.root / "train/receipt.json"
    stage = run.root / "validate"
    pending = canonical(dict(passed=False, state="heldout_pending", mode=mode))
    checked(not service_mode() and "continuation" not in reports
            and fit and fit.get("mode") == run.config["mode"] == mode and "label-pack" in reports
            and fit.get("admitted") is False and type(fit["development"].get("passed")) is bool,
            "Pending evaluation requires a rejected local fit")
    if run.sampling_strategy == "iterative_md" or "iteration_parent" in run.config or len(rounds) > 1:
        _verify_fixed_terminal(run, rounds, total)
    score = fit["development"]
    if score["passed"]:
        baseline, rows = reports.get("diagnose"), run.inventory["development"]
        checked(baseline and canonical(baseline) == canonical(fit.get("baseline"))
                and rows and score.get("failures") == []
                and all([p["id"] for p in report["points"]] == [row["id"] for row in rows]
                        for report in (baseline, score))
                and [(p["anchor"], p["target"]) for p in baseline["pairs"]] ==
                    [(p["anchor"], p["target"]) for p in score["pairs"]],
                "Inconsistent development regression inputs")
        failures = diagnostics.regressions(baseline, score, rows, run.config["gates"])
        checked(failures and canonical(failures) == canonical(fit["regressions"]),
                "Unverified development regression")
    receipt = dict(VERSIONS, files={"report.json": hashlib.sha256(pending).hexdigest()},
                   dependencies={"train": digest(train)})
    checked(load(train).get("dependencies") == {"label-pack": digest(run.root / "label-pack/receipt.json")}
            and (stage / "report.json").read_bytes() == pending
            and (stage / "receipt.json").read_bytes() == canonical(receipt),
            "Unverified pending evaluation status")


def _verify_round(run, rounds, total):
    inventory = run.inventory
    validate_groups(inventory)
    checked(inventory["evaluation"] and inventory["branches"], "Missing training or evaluation inventory")
    ownership = {}
    for group in ("branches", "replay", "development", "evaluation"):
        subset = "train" if group in ("branches", "replay") else group
        for row in inventory[group]:
            checked(row.get("network") and ownership.setdefault(row["network"], subset) == subset,
                    "Run network crosses data splits")
    for row in inventory["evaluation"]:
        checked(not run._data(row["label"]).exists(), "Independent labels must remain external")
        checked(isinstance(row["label"], str) and not Path(row["label"]).is_absolute()
                and ".." not in Path(row["label"]).parts, "Invalid external reference")
        if run.is_real or inventory.get("sealed_evaluation"):
            sha256(row["label_sha256"])
    if run.is_real:
        checked(digest(run._starting()) == sha256(run.config["model"]["sha256"]), "Changed starting model")
        for index, member in enumerate(run.config.get("selection", {}).get("members", []), 1):
            path = run.root / "inputs" / "committee" / (str(index) + get_backend(member["backend"]).suffix)
            checked(digest(path) == sha256(member["sha256"]), "Committee checkpoint mismatch")
        run.oracle.reference_protocol(run.oracle_settings, run.recipe)
    run._labeled(inventory["replay"], training_history=True)
    run._labeled(inventory["development"])
    reports = {name: run._report(name) for name in STAGES if (run.root / name).is_dir()}
    accepted = run._collected()
    pack = reports.get("label-pack")
    if pack:
        checked(pack["protocol"] == run.oracle.reference_protocol(run.oracle_settings, run.recipe),
                "Label protocol changed")
        jobs = {token(job["id"]): job for job in pack["jobs"]}
        checked(len(jobs) == len(pack["jobs"]) <= reports["plan"]["budget"] <= run.config["label_budget"]
                and set(jobs) == {row["id"] for row in reports["select"]["frames"]} and accepted.keys() <= jobs.keys(),
                "Job identity or budget mismatch")
        for key, label in accepted.items():
            job = jobs[key]
            checked(label["input_sha256"] == job["input_sha256"] and label["reference_protocol"] == pack["protocol"]
                    and label["asset_hashes"] == run.oracle.used_asset_hashes(job, pack)
                    and label["output_sha256"] == digest(run.root / "labels" / key / run.oracle.OUTPUT),
                    "Registered reference differs from the frozen job")
        launcher = Path(__file__).with_name("run_vasp_case.sh" if run.oracle.NAME == "vasp" else "run_case.sh")
        checked(digest(run.root / "label-pack/run_case.sh") == digest(launcher), "Untrusted reference launcher")
    else:
        checked(not accepted, "Labels have no reference job package")
    collected = run.root / "collection.json"
    if collected.exists():
        ledger = load(collected)
        checked(pack and sorted(accepted) == ledger["accepted"] and sorted(jobs.keys() - accepted.keys()) == ledger["pending"],
                "Collection status differs from registered labels")
    fit = reports.get("train")
    if fit:
        run._verified_candidate(fit)
        plan, _, pairs, _ = run._training_data()
        checked(plan["ready"] and plan == fit["training_plan"] and pairs == fit["pairs"]
                and set(accepted) == set(fit["label_receipts"]), "Incomplete or inconsistent training plan")
        checked(fit["admitted"] == (fit["development"]["passed"] and not fit["regressions"]),
                "Inconsistent development admission")
        if not run.is_real:
            for item in fit["candidates"]:
                checked(digest(child(run.root / "train", item["candidate"])) == sha256(item["sha256"]),
                        "Replay candidate changed")
    evaluation = reports.get("validate")
    if "validate" in reports and isinstance(evaluation, dict) and "state" in evaluation:
        try:
            _verify_pending(run, reports, rounds, total)
        except IntegrityError:
            raise
        except (KeyError, TypeError, ValueError, AttributeError, OSError) as exc:
            raise IntegrityError("Invalid pending evaluation records") from exc
    elif "validate" in reports:
        checked(isinstance(evaluation, dict) and type(evaluation.get("passed")) is bool
                and fit and fit["admitted"] and evaluation.get("checkpoint_sha256") == fit["sha256"]
                and isinstance(evaluation.get("label_hashes"), dict)
                and set(evaluation["label_hashes"]) == {row["id"] for row in inventory["evaluation"]},
                "Invalid independent validation receipt")
        for row in inventory["evaluation"]:
            if "label_sha256" in row:
                checked(evaluation["label_hashes"][row["id"]] == row["label_sha256"], "Changed evaluation identity")
    return reports, len(accepted)


def _snapshot(run, paths):
    declared, checkpoints = set(), {}
    rounds, total = iteration._rounds(run) if run._is_iteration_root else ([run], 1)
    limit = run.config.get("sampling", {}).get("total_label_budget", run.config["label_budget"] * total)
    spent = 0
    for index, current in enumerate(rounds, 1):
        reports, count = _verify_round(current, rounds, total)
        entries, native = _declared(current, reports)
        declared.update(entries)
        checkpoints.update(native)
        spent += count
        decision = reports.get("continuation")
        fit = reports.get("train")
        if decision:
            checked(decision["labels_spent"] == spent and decision["labels_remaining"] == limit - spent
                    and decision["action"] == ("stop" if decision["stop_reason"] else "continue"),
                    "Inconsistent continuation receipt")
            if decision["action"] == "continue":
                checked(index < total and spent < limit and decision["exploration"]["passed"]
                        and fit and decision["checkpoint_sha256"] == fit["sha256"], "Unsafe continuation")
        if index < len(rounds):
            checked(fit and "validate" not in reports, "Independent data cannot feed a later round")
            try:
                _verify_inheritance(current, rounds[index])
            except (KeyError, TypeError, AttributeError, OSError) as exc:
                raise IntegrityError("Invalid inherited training records") from exc
    checked(type(limit) is int and 0 <= spent <= limit, "Run budget overdrawn")
    opened = "validate" in reports and reports["validate"].get("state") != "heldout_pending"
    if opened:
        stage = "validate_export"
        checked((decision and decision["stop_reason"] == "development_target_reached")
                or (not decision and len(rounds) == total), "Premature independent validation")
    elif fit:
        stage = "finetune"
        if run._is_iteration_root and iteration._adaptive(run):
            checked(decision, "Evaluate exploration safety before transferring a fitted round")
    elif (current.root / "collection.json").exists():
        stage = "dft_label"
    elif "label-pack" in reports or decision:
        stage = "sample_select"
    else:
        checked("sample" not in reports and "select" not in reports, "Finish sampling and selection first")
        stage = "prepare"
    can_continue = bool(not opened and fit and len(rounds) < total and spent < limit and
                        (decision["action"] == "continue" if decision else fit["admitted"]))
    stop = decision["stop_reason"] if decision else None
    if opened and not stop:
        stop = "validated" if reports["validate"]["passed"] else "independent_gate_failed"
    elif fit and not fit["admitted"] and not decision:
        stop = "development_gate_failed"
    present = set(paths.values())
    missing = (previous_receipt(run) or {}).get("omitted_checkpoints", {})
    # Training receipts still name every epoch. Only candidates identified by
    # the authenticated handoff and checked by Run._verify may be unavailable.
    checked((not missing or missing.items() <= _selection(paths).items())
            and declared - present <= checkpoints.keys() and not present - declared
            and missing == {"run/" + p.relative_to(run.root).as_posix(): checkpoints[p]
                            for p in declared - present}, "Unregistered or missing Run files")
    models = {}
    for path, checksum in checkpoints.items():
        if path in present:
            checked(digest(path) == sha256(checksum), "Checkpoint differs from the frozen Run")
            models[path.relative_to(run.root)] = checksum
    pending = load(current.root / "collection.json")["pending"] if stage == "dft_label" else []
    return dict(round=len(rounds), stage=stage, labels_spent=spent, labels_remaining=limit - spent,
                pending_labels=pending,
                stop_reason=stop, test_opened=opened, can_continue=can_continue,
                history_only=bool(fit and fit.get("history_only"))), models


def _selection(paths):
    """Only registered epoch weights are optional. Replay artifacts remain byte-for-byte complete."""
    omitted = {}
    for name, report in paths.items():
        if re.fullmatch(r"run/(?:rounds/[0-9]+/)?train/report\.json", name):
            prefix = name.removesuffix("report.json")
            omitted.update({prefix + key: pin for key, pin in omitted_candidates(load(report)).items()})
    return omitted


class _HashedStream:
    """Hash the on-disk gzip stream, including its header and trailer, without a second pass."""

    def __init__(self, stream):
        self.stream = stream
        self.checksum = hashlib.sha256()

    def write(self, block):
        self.checksum.update(block)
        return self.stream.write(block)

    def read(self, size=-1):
        block = self.stream.read(size)
        self.checksum.update(block)
        return block


def _transfer(source, destination, size, path):
    """Hash and scan each source exactly once, including omitted checkpoint bytes."""
    checksum = hashlib.sha256()
    scan = path.suffix not in (".model", ".tar", ".pth")
    tail = b""
    while size:
        chunk = source.read(min(1024 * 1024, size))
        checked(chunk, "Truncated Run member")
        if scan:
            checked(not _SECRET.search(tail + chunk), "Possible credential in Run data")
            tail = chunk[-512:]
        checksum.update(chunk)
        if destination is not None:
            destination.write(chunk)
        size -= len(chunk)
    return checksum.hexdigest()


def _pack(directory, paths, omitted):
    entries, records = [], {}
    # Keep a standard gzip/USTAR container. Model payloads are already binary
    # and compress poorly; stored DEFLATE blocks avoid a CPU-bound compressor.
    level = 0 if any(p.suffix in (".model", ".tar", ".pth") for p in paths.values()) else 1
    with (directory / ARCHIVE).open("xb") as archive:
        stream = _HashedStream(archive)
        with gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0, compresslevel=level) as packed:
            for name, path in paths.items():
                include = name not in omitted
                with open_regular(path) as source:
                    info = os.fstat(source.fileno())
                    if include:
                        header = tarfile.TarInfo(name)
                        header.size, header.mode = info.st_size, 0o600
                        packed.write(header.tobuf(format=tarfile.USTAR_FORMAT))
                    checksum = _transfer(source, packed if include else None, info.st_size, path)
                    checked(_file_stamp(info) == _file_stamp(os.fstat(source.fileno())) == _file_stamp(path.lstat()),
                            "Run member changed during packing")
                    records[path] = (_file_stamp(info), checksum)
                if include:
                    packed.write(bytes(-info.st_size % 512))
                    entries.append(dict(path=name, size=info.st_size, sha256=checksum))
                else:
                    checked(omitted[name] == checksum, "Unselected checkpoint changed")
            packed.write(bytes(1024))
    return entries, records, stream.checksum.hexdigest()


def archive_run(run: Run | str | Path, output: str | Path, *, run_id: str | None = None,
                checkpoint_policy: str = "selected_only") -> dict:
    """Publish a new handoff. Keep selected models and committee weights, or every epoch with 'all'."""
    checked(checkpoint_policy in ("selected_only", "all"), "Invalid checkpoint policy")
    root = run.root if isinstance(run, Run) else Path(run).resolve()
    checked(root.is_dir(), "Run must be a directory")
    output = Path(output).absolute()
    checked(not os.path.lexists(output) and not output.resolve().is_relative_to(root),
            "Choose a new handoff directory outside the Run")
    output.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(root / ".handoff.lock"), TemporaryDirectory(dir=output.parent) as temp:
        paths = _files(root, scan=False)
        try:
            omitted = _selection(paths) if checkpoint_policy == "selected_only" else {}
        except (KeyError, TypeError, ValueError, OSError, AttributeError) as exc:
            raise IntegrityError("Invalid training selection") from exc
        directory = Path(temp) / "bundle"
        directory.mkdir(mode=0o700)
        entries, records, checksum = _pack(directory, paths, omitted)
        with _streamed_digests(records):
            active = Run(root)
            checked("iteration_parent" not in active.config, "Archive the complete campaign")
            before = previous_receipt(active)
            ident = token(run_id or (before["run_id"] if before else uuid4().hex))
            checked(not before or ident == before["run_id"], "Cannot change the Run identity")
            checked(checkpoint_policy != "all" or not (before or {}).get("omitted_checkpoints"),
                    "A selected-only source cannot supply missing epochs for an all-checkpoint archive")
            current, models = _snapshot(active, paths)
            if checkpoint_policy == "selected_only":
                checked(_selection(paths) == omitted, "Training selection changed during packing")
            if service_mode():
                for name, expected in models.items():
                    verify_archived_model(root / name, expected)
            allowed(before, current["stage"], current["round"], history_only=current["history_only"])
            checked(_files(root, scan=False) == paths, "Run membership changed during packing")
        manifest = dict(schema_version=1, kind="mliptune_run", run_id=ident, **current, files=entries,
                        checkpoint_policy=checkpoint_policy, omitted_checkpoints=omitted,
                        parent_archive_sha256=before["archive_sha256"] if before else None,
                        archive_sha256=checksum)
        save(directory / MANIFEST, manifest)
        directory.rename(output)
    return manifest


def _read_manifest(bundle, external, *, max_files, max_bytes, max_file_bytes):
    with open_regular(bundle / MANIFEST) as handle:
        data = handle.read(16 * 1024 * 1024 + 1)
    checked(len(data) <= 16 * 1024 * 1024 and hashlib.sha256(data).hexdigest() == sha256(external),
            "Run manifest does not match the trusted SHA-256 receipt")
    meta = json.loads(data, object_pairs_hook=_unique)
    canonical(meta)  # Reject non-finite JSON extensions before reading the archive.
    checked(type(meta["schema_version"]) is int and meta["schema_version"] == 1
            and meta["kind"] == "mliptune_run" and meta["stage"] in HANDOFFS
            and type(meta["round"]) is int and meta["round"] > 0
            and all(type(meta[key]) is int and meta[key] >= 0 for key in ("labels_spent", "labels_remaining"))
            and all(type(meta[key]) is bool for key in ("test_opened", "can_continue", "history_only")),
            "Invalid Run metadata")
    token(meta["run_id"])
    sha256(meta["archive_sha256"])
    if meta["parent_archive_sha256"] is not None:
        sha256(meta["parent_archive_sha256"])
    # A legacy manifest has neither field and must supply every checkpoint.
    checked(("checkpoint_policy" in meta) == ("omitted_checkpoints" in meta),
            "Incomplete checkpoint retention metadata")
    policy = meta.get("checkpoint_policy", "all")
    omitted = meta.get("omitted_checkpoints", {})
    checked(policy in ("selected_only", "all") and isinstance(omitted, dict)
            and (policy == "selected_only" or not omitted), "Invalid checkpoint retention metadata")
    for name, checksum in omitted.items():
        path = _path(name)
        checked(path.parent.parts[-2:] == ("train", "candidates")
                and path.name.endswith((".model", ".pth.tar", ".pth")), "Invalid omitted checkpoint path")
        sha256(checksum)
    entries = meta["files"]
    checked(isinstance(entries, list) and 0 < len(entries) <= max_files, "Run file count exceeds limit")
    seen, total = set(), 0
    for entry in entries:
        path = str(_path(entry["path"]))
        key = unicodedata.normalize("NFC", path).casefold()
        checked(path not in omitted and key not in seen and type(entry["size"]) is int and
                0 <= entry["size"] <= max_file_bytes, "Duplicate path or invalid file size")
        seen.add(key)
        sha256(entry["sha256"])
        total += entry["size"]
        checked(total <= max_bytes, "Unpacked Run exceeds byte limit")
    return meta


def _unpack(stream, root, entries):
    """Accept regular USTAR records only, without processing PAX, GNU sparse or link metadata."""
    records = {}
    with gzip.GzipFile(fileobj=stream, mode="rb") as packed:
        for item in entries:
            raw = packed.read(512)
            header = tarfile.TarInfo.frombuf(raw, "utf-8", "strict")
            checked(header.type == tarfile.REGTYPE and not header.linkname and header.name == item["path"]
                    and header.size == item["size"] and raw[257:263] == b"ustar\0",
                    "Undeclared, linked or inconsistent archive member")
            dest = root / item["path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as handle:
                checksum = _transfer(packed, handle, header.size, dest)
            checked(checksum == item["sha256"], "Extracted Run member digest mismatch")
            records[dest] = (_file_stamp(dest.lstat()), checksum)
            padding = -header.size % 512
            checked(packed.read(padding) == bytes(padding), "Invalid tar padding")
        tail = packed.read(12 * 1024 + 1)
        checked(1024 <= len(tail) <= 12 * 1024 and not any(tail), "Extra archive members or invalid trailer")
    return records


def restore_run(bundle: str | Path, destination: str | Path, *, trusted_manifest_sha256: str | None = None,
                expected_run_id: str | None = None, expected_round: int | None = None,
                expected_stage: str | None = None, expected_parent_archive_sha256=_UNSET,
                max_files: int = 50_000, max_bytes: int = 16 * 1024**3, max_file_bytes: int = 4 * 1024**3) -> Run:
    """Restore into a new/empty directory after external authentication. No weight is deserialized."""
    bundle, destination = Path(bundle), Path(destination).absolute()
    checked(all(type(v) is int and v > 0 for v in (max_files, max_bytes, max_file_bytes)), "Invalid Run limits")
    checked(not destination.is_symlink() and ".." not in destination.parts and (not destination.exists()
            or destination.is_dir() and not any(destination.iterdir())), "Restore requires an empty directory")
    checked(bundle.is_dir() and not bundle.is_symlink() and {p.name for p in bundle.iterdir()} == {ARCHIVE, MANIFEST},
            "Expected exactly one Run archive and manifest")
    try:
        meta = _read_manifest(bundle, manifest_pin(trusted_manifest_sha256), max_files=max_files,
                              max_bytes=max_bytes, max_file_bytes=max_file_bytes)
        for key, value in (("run_id", expected_run_id), ("round", expected_round), ("stage", expected_stage)):
            checked(value is None or value == meta[key], f"Different Run {key}")
        checked(expected_parent_archive_sha256 is _UNSET or expected_parent_archive_sha256 == meta["parent_archive_sha256"],
                "Different parent archive")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with open_regular(bundle / ARCHIVE) as stream, TemporaryDirectory(dir=destination.parent) as temp:
            # Include stored DEFLATE block overhead even for very large all-epoch bundles.
            limit = max_bytes + max_files * 1024
            checked(os.fstat(stream.fileno()).st_size <= limit + limit // 4096 + 16 * 1024**2,
                    "Compressed archive exceeds limit")
            archive = _HashedStream(stream)
            records = _unpack(archive, Path(temp).resolve(), meta["files"])
            checked(archive.checksum.hexdigest() == meta["archive_sha256"], "Archive SHA-256 differs")
            stage = (Path(temp) / "run").resolve()
            paths = _files(stage, scan=False)
            checked(set(paths) == {item["path"] for item in meta["files"]}, "Run paths differ")
            policy = meta.get("checkpoint_policy", "all")
            omitted = meta.get("omitted_checkpoints", {})
            checked(omitted == (_selection(paths) if policy == "selected_only" else {}),
                    "Checkpoint selection differs from the training reports")
            receipt = {key: meta[key] for key in ("run_id", "round", "stage", "archive_sha256",
                                                  "test_opened", "can_continue", "pending_labels")}
            receipt.update(checkpoint_policy=policy, omitted_checkpoints=omitted)
            save(stage / ".handoff.json", receipt)
            with _streamed_digests(records):
                run = Run(stage)
                actual, models = _snapshot(run, paths)
                checked(all(meta[key] == value for key, value in actual.items()), "Run state differs from manifest")
            stage.rename(destination)
            # The verified Run stores only its root and frozen data, no open paths.
            run.root = destination.resolve()
    except IntegrityError:
        raise
    except (KeyError, TypeError, ValueError, OSError, EOFError, tarfile.TarError,
            AttributeError, OverflowError, zlib.error, RecursionError) as error:
        raise IntegrityError(f"Invalid Run handoff: {error}") from error
    authorize_restored(run.root, models)
    return run
