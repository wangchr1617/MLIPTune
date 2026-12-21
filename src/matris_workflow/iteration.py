"""Fixed-interval MD with an immutable Run for each label and fitting batch."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from ase.units import GPa

from . import acquisition, training
from .backends import get_backend
from .file_lock import file_lock
from .manifest import child, digest, geometry, require, same_path
from .recipes.periodic import NoEligibleCandidates
from .trust import copy_checkpoint


def configure(config):
    sampling = config["sampling"]
    adaptive = sampling.setdefault("adaptive", True)
    require(type(adaptive) is bool, "sampling.adaptive must be a boolean")
    if adaptive:
        rounds = sampling.get("rounds")
        budget = config.get("label_budget")
        require(type(rounds) is int and type(budget) is int,
                "Configure integer rounds and label_budget for adaptive MD")
        minimum = sampling.get("min_rounds", 1)
        require(type(minimum) is int and 1 <= minimum <= rounds, "sampling.min_rounds must be within rounds")
        total = sampling.setdefault("total_label_budget", budget * rounds)
        require(type(total) is int and total > 0, "sampling.total_label_budget must be a positive integer")
        config["label_budget"] = min(budget, total)
        for key, default in (("min_distance_A", .65), ("max_force_eV_A", 50.)):
            value = sampling.setdefault(key, default)
            require(type(value) in (int, float) and np.isfinite(value) and value > 0, f"Invalid sampling.{key}")


def _adaptive(run):
    return run.config["sampling"].get("adaptive", False)


def _member_lineage(member):
    return {key: member[key] for key in ("seed", "sha256", "bootstrap_sha256") if key in member}


@contextmanager
def _locked(campaign):
    with file_lock(campaign.root / ".campaign.lock"):
        require(campaign._verify(campaign.root / "inputs") == campaign.state, "Campaign identity changed")
        yield


def _lineage(previous, index):
    with previous._locked():
        fit = previous._report("train")
        previous._report("sample")
        checkpoint = previous._verified_candidate(fit)
        lineage = {
            "round": index,
            "checkpoint_sha256": fit["sha256"],
            "train_receipt_sha256": digest(previous.root / "train" / "receipt.json"),
            "sample_receipt_sha256": digest(previous.root / "sample" / "receipt.json"),
        }
        members = fit.get("ensemble", {}).get("members", [])
        if members:
            require([member["seed"] for member in members] == previous.config["training"]["ensemble_seeds"],
                    "Fitted committee seeds differ from the frozen configuration")
            require(all(digest(child(previous.root / "train", member["candidate"])) == member["sha256"]
                        for member in members), "Fitted committee checkpoint differs from the training report")
            if previous.config["training"].get("ensemble_bootstrap"):
                require(all(member.get("bootstrap", {}).get("seed") == member["seed"]
                            and acquisition.bootstrap_digest(member["bootstrap"]) == member.get("bootstrap_sha256")
                            for member in members), "Bootstrap sample differs from the training report")
            lineage["committee"] = [_member_lineage(member) for member in members]
        if _adaptive(previous):
            decision = previous._report("continuation")
            require(decision["action"] == "continue" and decision["checkpoint_sha256"] == fit["sha256"],
                    "The preceding interval has no checked exploration checkpoint")
            lineage.update(continuation_receipt_sha256=digest(previous.root / "continuation" / "receipt.json"),
                           labels_spent=decision["labels_spent"])
        else:
            require(fit["admitted"], "The preceding interval has no admitted checkpoint")
        return lineage, checkpoint


def _rounds(campaign):
    runs = [campaign]
    total = campaign.config["sampling"]["rounds"]
    rounds = campaign.root / "rounds"
    published = sorted((path for path in rounds.glob("*") if path.name.isdecimal()),
                       key=lambda path: int(path.name))
    require(len(published) < total, "Unexpected number of iterative MD rounds")
    for index, path in enumerate(published, 2):
        require(path.name == f"{index:03d}", "Iterative MD round order is incomplete")
        next_round = type(campaign)(path)
        current = runs[-1]
        prior, _ = _lineage(current, index)
        sample = current._report("sample")
        decision = current._report("continuation") if _adaptive(current) else None
        expected = _next_branches(campaign, current, index, sample, decision)
        require(next_round.config["iteration_parent"] == prior
                and next_round.inventory["branches"] == expected
                and digest(next_round._starting()) == prior["checkpoint_sha256"],
                "Iterative MD checkpoint lineage changed")
        if "committee" in prior:
            members = next_round.config["selection"]["members"]
            require([_member_lineage(member) for member in members] == prior["committee"],
                    "Iterative MD committee lineage changed")
        runs.append(next_round)
    return runs, total


def _current(campaign):
    runs, total = _rounds(campaign)
    return runs[-1], len(runs), total


def _next_branches(campaign, previous, index, sample, decision):
    original = campaign.inventory["branches"]
    several = len(original) > 1
    health = decision["exploration"].get("branches", {}) if decision else {}
    branches = []
    for branch in previous.inventory["branches"]:
        key = branch["id"]
        trace = sample["trajectories"][key]
        if (trace["end"] is None or trace.get("termination", {}).get("status") == "stopped"
                or key in health and not health[key]["passed"]):
            continue
        series = branch.get("iteration_series", key) if several else original[0]["id"]
        next_branch = dict(branch, id=f"{series}-r{index:03d}", md_restart=trace["end"])
        if several:
            next_branch["iteration_series"] = series
        branches.append(next_branch)
    return branches


def _create_round(campaign, previous, index):
    lineage, checkpoint = _lineage(previous, index)
    config = deepcopy(previous.config)
    inventory = deepcopy(previous.inventory)
    sample = previous._report("sample")
    selected = previous._report("select")
    config["iteration_parent"] = lineage
    decision = previous._report("continuation") if _adaptive(previous) else None
    inventory["branches"] = _next_branches(campaign, previous, index, sample, decision)
    require(inventory["branches"], "No safe branches to continue")
    if _adaptive(previous):
        config["iteration_feedback"] = decision["feedback"]
        config["label_budget"] = min(campaign.config["label_budget"], decision["labels_remaining"])
    # Only the current interval's new labels are appended. Existing history remains frozen.
    history = Path("iteration-history") / f"{index - 1:03d}"
    rounds = campaign.root / "rounds"
    rounds.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=rounds) as temp:
        source = Path(temp)
        shutil.copytree(previous.root / "inputs" / "data", source, dirs_exist_ok=True)
        directory = child(source, history)
        directory.mkdir(parents=True)
        for frame in selected["frames"]:
            key = frame["id"]
            geometry = history / (key + ".extxyz")
            label = history / (key + ".json")
            shutil.copyfile(child(previous.root / "sample", frame["geometry"]), source / geometry)
            shutil.copyfile(child(previous.root / "labels", key) / "label.json", source / label)
            inventory["replay"].append(
                {k: frame[k] for k in ("id", "network", "recipe", "branch", "window")}
                | {"geometry": str(geometry), "label": str(label), "data_role": "target"})
        inventory.setdefault("replay_pairs", []).extend(selected["pairs"])

        weights = history / checkpoint.name
        copy_checkpoint(checkpoint, source / weights)
        config["model"].update(weights=str(weights), sha256=lineage["checkpoint_sha256"])
        oracle = previous.oracle
        oracle.carry_assets(config[oracle.NAME], previous.root / "inputs" / "assets", directory, history)
        if "committee" in lineage:
            members = previous._report("train")["ensemble"]["members"]
            config["selection"]["members"] = []
            for member in members:
                weights = history / Path(member["candidate"]).name
                copy_checkpoint(child(previous.root / "train", member["candidate"]), source / weights)
                config["selection"]["members"].append(dict(config["model"], weights=str(weights),
                    backend=previous.backend, **_member_lineage(member)))
        else:
            for position, member in enumerate(config.get("selection", {}).get("members", []), 1):
                filename = str(position) + get_backend(member["backend"]).suffix
                member["weights"] = str(history / ("committee-" + filename))
                copy_checkpoint(previous.root / "inputs" / "committee" / filename, source / member["weights"])
        return type(campaign)._initialize(config, inventory, source, rounds / f"{index:03d}")


def _branch_exploration(run, sample, branch, predict, npt):
    seed = geometry(run._data(branch["seed"]))
    trace = sample["trajectories"][branch["id"]]
    terminal = trace["end"]
    metrics = {"step": terminal["step"] if terminal else None, "min_distance_A": None,
               "max_force_eV_A": None, "energy_eV": None, "passed": False}
    termination = trace.get("termination", {})
    if terminal is None or termination.get("status") == "stopped":
        return dict(metrics, termination=termination)
    positions = np.asarray(terminal["positions_A"])
    momenta = np.asarray(terminal["momenta"])
    if (positions.shape != seed.positions.shape or momenta.shape != seed.positions.shape
            or not np.isfinite(positions).all() or not np.isfinite(momenta).all()):
        return metrics
    if npt:
        cell = np.asarray(terminal["cell_A"])
        if cell.shape != (3, 3) or not np.isfinite(cell).all() or np.linalg.det(cell) == 0:
            return metrics
        seed.set_cell(cell)
        seed.set_momenta(momenta)
        metrics["volume_A3"] = float(seed.get_volume())
    seed.set_positions(positions)
    frames = [seed, *(geometry(child(run.root / "sample", row["geometry"])) for row in sample["frames"]
                     if row["branch"] == branch["id"])]
    minimum = np.inf
    for frame in frames:
        distances = frame.get_all_distances(mic=True)
        np.fill_diagonal(distances, np.inf)
        minimum = min(minimum, float(distances.min()))
    metrics["min_distance_A"] = float(minimum)
    if metrics["min_distance_A"] < run.config["sampling"]["min_distance_A"]:
        return metrics
    predicted = predict(seed)
    energy, force = predicted[:2]
    force = np.asarray(force)
    if force.shape != positions.shape or not np.isfinite(force).all() or not np.isfinite(energy):
        return metrics
    metrics["energy_eV"] = float(energy)
    metrics["max_force_eV_A"] = float(np.linalg.norm(force, axis=1).max())
    if npt:
        stress = np.asarray(predicted[2])
        if stress.shape != (6,) or not np.isfinite(stress).all():
            return metrics
        pressure = (2 * seed.get_kinetic_energy() / (3 * seed.get_volume()) - stress[:3].mean()) / GPa
        if not np.isfinite(pressure):
            return metrics
        metrics["pressure_GPa"] = float(pressure)
        if abs(pressure) > trace["safety_limits"]["max_abs_pressure_GPa"]:
            return metrics
    metrics["passed"] = metrics["max_force_eV_A"] <= run.config["sampling"]["max_force_eV_A"]
    return metrics


def _exploration(run, checkpoint):
    sample = run._report("sample")
    npt = run.config["sampling"].get("ensemble") == "npt"
    options = {"stress": True} if npt else {}
    predict = training.predictor(run.backend, run.config["model"], checkpoint, **options)
    branches = {branch["id"]: _branch_exploration(run, sample, branch, predict, npt)
                for branch in run.inventory["branches"]}
    if len(branches) == 1 and not npt and "iteration_series" not in run.inventory["branches"][0]:
        return next(iter(branches.values()))
    return {"branches": branches, "passed": any(item["passed"] for item in branches.values())}


def _feedback(run, fit):
    rows = {row["id"]: row for row in run.inventory["development"]}
    seeds = [geometry(run._data(branch["seed"])) for branch in run.inventory["branches"]]
    points = sorted(fit["development"]["points"], key=lambda p: (-p["force_mae"], p["id"]))
    for point in points:
        row = rows[point["id"]]
        candidate = geometry(run._data(row["geometry"]))
        if any(same_path(seed, candidate) for seed in seeds):
            return {"method": "nearest_to_highest_development_force_residual",
                    "development_frame": point["id"], "force_mae_eV_A": point["force_mae"],
                    "geometry": row["geometry"], "reference_label_sha256": digest(run._data(row["label"]))}
    return None


def _decide(run, index, total):
    def prepare(_):
        fit = run._report("train")
        checkpoint = run._verified_candidate(fit)
        spent = run.config.get("iteration_parent", {}).get("labels_spent", 0) + len(fit["label_receipts"])
        limit = run.config["sampling"]["total_label_budget"]
        require(spent <= limit, "Accepted labels exceed the frozen campaign budget")
        safety = _exploration(run, checkpoint)
        dynamic = bool(fit.get("ensemble", {}).get("members"))
        feedback = None if dynamic else _feedback(run, fit)
        reason = None
        if not safety["passed"]:
            reason = "unsafe_checkpoint"
        elif fit["admitted"] and index >= run.config["sampling"].get("min_rounds", 1):
            reason = "development_target_reached"
        elif spent >= limit:
            reason = "label_budget_exhausted"
        elif index >= total:
            reason = "round_limit_reached"
        elif feedback is None and not dynamic:
            reason = "no_compatible_development_residual"
        return {"action": "stop" if reason else "continue", "stop_reason": reason,
                "development_admitted": fit["admitted"], "checkpoint_sha256": fit["sha256"],
                "exploration": safety, "feedback": feedback, "labels_spent": spent,
                "labels_remaining": limit - spent}

    return run._publish("continuation", ["sample", "train"], prepare)


def _terminal_step(run, decision):
    reason = decision["stop_reason"]
    if (run.root / "validate").exists():
        evaluation = run._report("validate")
        step = {"next": "complete", "validation_passed": evaluation["passed"],
                "report": str(run.root / "validate" / "report.json")}
    else:
        step = {"next": "review_validation" if reason == "development_target_reached" else "stopped"}
    return dict(step, stop_reason=reason, continuation=str(run.root / "continuation" / "report.json"))


def stop_empty(current, error):
    spent = current.config.get("iteration_parent", {}).get("labels_spent", 0)
    return current._publish("continuation", ["plan", "sample"], lambda _: {
        "action": "stop", "stop_reason": "no_eligible_candidates", "detail": str(error),
        "labels_spent": spent, "labels_remaining": current.config["sampling"]["total_label_budget"] - spent})


def _advance_adaptive(campaign, current, index, total, *, execute, reviewed_plan, results):
    if (current.root / "continuation").exists():
        decision = current._report("continuation")
    else:
        try:
            step = current._advance_round(execute=execute, reviewed_plan=reviewed_plan, results=results)
        except NoEligibleCandidates as error:
            decision = stop_empty(current, error)
        else:
            if step["next"] not in ("review_validation", "no_admitted_candidate"):
                return current, index, step
            if not execute:
                return current, index, {"next": "enable_execution", "stage": "exploration_safety"}
            decision = _decide(current, index, total)
    if decision["action"] == "stop":
        return current, index, _terminal_step(current, decision)
    current = _create_round(campaign, current, index + 1)
    return current, index + 1, current._advance_round(execute=execute)


def advance(campaign, *, execute, reviewed_plan, results):
    with _locked(campaign):
        current, index, total = _current(campaign)
        if _adaptive(campaign):
            current, index, step = _advance_adaptive(campaign, current, index, total, execute=execute,
                                                       reviewed_plan=reviewed_plan, results=results)
            return dict(step, round=index, total_rounds=total, active_run=str(current.root))
        step = current._advance_round(execute=execute, reviewed_plan=reviewed_plan, results=results)
        if step["next"] == "review_validation" and index < total:
            index += 1
            current = _create_round(campaign, current, index)
            step = current._advance_round(execute=execute)
        return dict(step, round=index, total_rounds=total, active_run=str(current.root))


def validate(campaign, evaluation_root, *, execute):
    with _locked(campaign):
        current, index, total = _current(campaign)
        if _adaptive(campaign):
            ready = ((current.root / "continuation").is_dir()
                     and current._report("continuation")["stop_reason"] == "development_target_reached")
        else:
            ready = index == total and (current.root / "train").is_dir()
        if not ready:
            return {"passed": False, "state": "heldout_pending", "round": index, "total_rounds": total}
        return current._validate_round(evaluation_root, execute=execute, baseline_checkpoint=campaign._starting())


def status(campaign):
    with _locked(campaign):
        current, index, total = _current(campaign)
        status = dict(current._round_status(), round=index, total_rounds=total, active_run=str(current.root))
        if (current.root / "continuation").exists():
            status["continuation"] = current._report("continuation")
        return status
