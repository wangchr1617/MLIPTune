"""One scientific handoff at a time. A worker never decides the next MD round."""
from . import iteration
from .errors import GateNotPassedError, StageOrderError
from .file_lock import file_lock
from .manifest import load, require
from .recipes.periodic import NoEligibleCandidates

HANDOFFS = ("prepare", "sample_select", "dft_label", "finetune", "validate_export")


def allowed(previous, stage, index, *, history_only=False):
    """Validate an archive edge independently of the call that produced it."""
    if not previous:
        return
    before = previous["stage"]
    old_index = previous["round"]
    if index == old_index + 1:
        require(before == "finetune" and stage == "sample_select" and previous["can_continue"],
                "Only an authorized finetune may start a new sampling round")
        return
    require(index == old_index and not previous["test_opened"], "Invalid round or terminal Run")
    if before == "dft_label" and previous.get("pending_labels"):
        require(stage == "dft_label", "Collect all pending reference jobs before fitting")
        return
    valid = {"prepare": {"sample_select"}, "sample_select": {"dft_label"},
             "dft_label": {"finetune"}, "finetune": {"validate_export"}}
    if before == "prepare" and stage == "finetune":
        require(history_only, "Direct fitting requires complete approved historical labels")
        return
    require(stage in valid.get(before, set()), f"Invalid Run transition from {before} to {stage}")


def previous_receipt(run):
    path = run.root / ".handoff.json"
    return load(path) if path.is_file() else None


def _prepare(run, execute):
    run.diagnose(execute=execute)
    run.propose()
    return {"next": "review_plan", "proposal": str(run.root / "propose" / "report.json")}


def _review(run, reviewed_plan, execute):
    request = _prepare(run, execute)
    if reviewed_plan is not None:
        run.freeze(reviewed_plan)
    elif not (run.root / "plan").is_dir():
        return request
    return None


def execute_stage(run, stage, *, execute=False, reviewed_plan=None, results=None, evaluation_root=None):
    """Run a single requested handoff. Only finetune can authorize exploration."""
    require(stage in HANDOFFS, "Unknown Run stage")
    require("iteration_parent" not in run.config, "Execute stages from the campaign root")
    with file_lock(run.root / ".handoff.lock"):
        prior = previous_receipt(run)
        current, index, total = iteration._current(run) if run._is_iteration_root else (run, 1, 1)
        if (current.root / "validate").exists() or prior and prior["test_opened"]:
            raise StageOrderError("Independent validation is terminal")
        if (current.root / "continuation").is_dir() and current._report("continuation")["action"] == "stop":
            if stage != "validate_export":
                raise StageOrderError("The campaign has stopped")
        if (current.root / "train").is_dir() and stage == "sample_select":
            require(run._is_iteration_root and index < total, "No further MD rounds are available")
            allowed(prior, stage, index + 1)
            with iteration._locked(run):
                current = iteration._create_round(run, current, index + 1)
            index += 1
        history = stage == "finetune" and not (current.root / "sample").is_dir()
        allowed(prior, stage, index, history_only=history)
        if (current.root / "train").is_dir() and stage != "validate_export":
            raise StageOrderError("A fitted round cannot return to an earlier stage")
        if stage == "prepare":
            require(not (current.root / "sample").exists(), "Preparation already completed")
            return _prepare(current, execute)
        if stage == "sample_select":
            if request := _review(current, reviewed_plan, execute):
                return request
            current.sample(execute=execute)
            try:
                selection = current.select(execute=execute)
            except NoEligibleCandidates as error:
                if not run._is_iteration_root or not iteration._adaptive(current):
                    raise
                return iteration.stop_empty(current, error)
            pack = current.prepare_labels()
            return {"next": "dft_label", "job_package": str(current.root / "label-pack"),
                    "selected": [row["id"] for row in selection["frames"]], "jobs": pack["jobs"]}
        if stage == "dft_label":
            package = current._report("label-pack")
            if package["jobs"] and results is None:
                raise StageOrderError("Supply the frozen job results")
            return current.collect(results or current.root)
        if stage == "finetune":
            if history:
                if _review(current, reviewed_plan, execute):
                    raise StageOrderError("Direct fitting requires a reviewed plan")
            else:
                require((current.root / "collection.json").is_file(), "Collect DFT labels before fitting")
            fit = current.train(execute=execute, history_only=history)
            if run._is_iteration_root and iteration._adaptive(current):
                return iteration._decide(current, index, total)
            return {"admitted": fit["admitted"], "checkpoint_sha256": fit["sha256"],
                    "can_continue": bool(fit["admitted"] and index < total)}
        run.checkpoint_path()  # Checks admission, campaign selection and exploration before opening labels.
        if not evaluation_root:
            raise StageOrderError("Supply the externally held evaluation_root")
        report = run.validate(evaluation_root, execute=execute)
        if "candidate" not in report:
            raise GateNotPassedError("The final candidate is not eligible for independent validation")
        return report
