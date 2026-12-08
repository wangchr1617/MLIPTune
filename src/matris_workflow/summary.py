"""Read-only status, error metrics, and handoffs for rounds and campaigns."""
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .run import Run


def _metrics(report: dict[str, Any]) -> dict[str, float]:
    points = report.get("points", [])
    pairs = report.get("pairs", [])
    radial = [value for point in points for value in point.get("radial", {}).values()]
    values = {
        "max_force_mae_eV_A": [point["force_mae"] for point in points],
        "max_core_mae_eV_A": [point["core_mae"] for point in points],
        "max_pair_error_eV": [abs(pair["error"]) for pair in pairs],
        "max_directional_error_eV_A": [abs(value["error"]) for value in radial],
        "max_stress_mae_eV_A3": [point["stress_mae"] for point in points if "stress_mae" in point],
    }
    return {name: max(errors) for name, errors in values.items() if errors}


def _score(report: dict[str, Any], baseline: dict[str, Any] | None = None) -> dict[str, Any]:
    result = {"passed": report["passed"], "metrics": _metrics(report), "failures": len(report["failures"])}
    if baseline is not None:
        result["baseline_metrics"] = _metrics(baseline)
    return result


def _round(run: "Run", index: int) -> dict[str, Any]:
    from .run import STAGES

    with run._locked():
        reports = {name: run._report(name) for name in STAGES if (run.root / name).exists()}
        pack = reports.get("label-pack")
        fit = reports.get("train")
        validation = reports.get("validate", {})
        continuation = reports.get("continuation")
        development = evaluation = labels = None
        warnings = set()
        if pack is not None:
            expected = {job["id"] for job in pack["jobs"]}
            accepted = expected.intersection(run._collected())
            labels = {"accepted": len(accepted), "pending": len(expected - accepted), "total": len(expected)}
        if fit is not None:
            development = _score(fit["development"], fit.get("baseline"))
            development.update(admitted=fit["admitted"], regressions=len(fit.get("regressions", [])),
                               profile=fit["profile"], epoch=fit["epoch"])
            warnings.update(fit.get("warnings", []))
        elif "diagnose" in reports:
            development = {"baseline_metrics": _metrics(reports["diagnose"]), "passed": None,
                           "metrics": {}, "failures": None, "admitted": None}
        if "candidate" in validation:
            evaluation = _score(validation["candidate"], validation.get("baseline"))
            evaluation["kind"] = validation["evaluation_kind"]
        if validation.get("state") == "heldout_pending":
            warnings.add("heldout_pending")
        return {
            "round": index, "run": str(run.root), "stages": {name: name in reports for name in STAGES},
            "admitted": fit["admitted"] if fit is not None else None,
            "validation_passed": evaluation["passed"] if evaluation is not None else None,
            "labels": labels, "development": development, "evaluation": evaluation,
            "warnings": sorted(warnings),
            "continuation": (None if continuation is None else
                             {key: continuation[key] for key in ("action", "stop_reason",
                                                                 "labels_spent", "labels_remaining")}),
        }


def _next_step(run: "Run", active: dict[str, Any], *, adaptive: bool, total: int) -> dict[str, Any]:
    stages = active["stages"]
    if active["evaluation"] is not None:
        return {"next": "complete", "report": str(run.root / "validate" / "report.json")}
    decision = active["continuation"]
    if decision and decision["action"] == "stop":
        return {"next": "review_validation" if decision["stop_reason"] == "development_target_reached" else "stopped"}
    if stages["train"]:
        if adaptive:
            if decision is None:
                return {"next": "enable_execution", "stage": "exploration_safety"}
            return {"next": "continue_campaign"}
        if active["admitted"]:
            return {"next": "continue_campaign" if active["round"] < total else "review_validation"}
        return {"next": "no_admitted_candidate", "report": str(run.root / "train" / "report.json")}
    if not stages["diagnose"] and run.is_real and run.inventory["development"]:
        return {"next": "enable_execution", "stage": "diagnose"}
    if stages["propose"] and not stages["plan"]:
        return {"next": "review_plan", "proposal": str(run.root / "propose" / "report.json")}
    if stages["plan"] and not stages["sample"] and not run.uses_stored_windows:
        return {"next": "enable_execution", "stage": "sample"}
    if stages["sample"] and not stages["select"] and run.config.get("selection", {}).get("members"):
        return {"next": "enable_execution", "stage": "select"}
    if stages["label-pack"] and run.is_real:
        if active["labels"]["pending"]:
            return {"next": "run_reference_jobs", "job_package": str(run.root / "label-pack")}
        return {"next": "enable_execution", "stage": "train"}
    return {"next": "advance"}


def _summary(campaign: "Run", runs: list["Run"], total: int, adaptive: bool) -> dict[str, Any]:
    current = runs[-1]
    index = len(runs) if campaign._is_iteration_root else current.config.get("iteration_parent", {}).get("round", 1)
    rounds = [_round(run, number) for number, run in enumerate(runs, index - len(runs) + 1)]
    active = rounds[-1]
    continuation = active["continuation"] or {}
    return {
        **active, "run": str(campaign.root), "active_run": str(current.root),
        "mode": current.config["mode"], "backend": current.backend, "recipe": current.recipe.name,
        "oracle": current.oracle.NAME, "gates": current.config["gates"].copy(),
        "total_rounds": total, "rounds": rounds, "stop_reason": continuation.get("stop_reason"),
        "warnings": sorted({warning for row in rounds for warning in row["warnings"]}),
        "requires_evaluation_root": current.is_real or bool(current.inventory.get("sealed_evaluation")),
        **_next_step(current, active, adaptive=adaptive, total=total),
    }


def summarize(run: "Run") -> dict[str, Any]:
    """Summarize frozen artifacts without opening independent label inputs."""
    if run._is_iteration_root:
        from . import iteration

        with iteration._locked(run):
            runs, total = iteration._rounds(run)
            return _summary(run, runs, total, iteration._adaptive(run))
    return _summary(run, [run], run.config.get("sampling", {}).get("rounds", 1), False)
