"""Compact terminal reports over the same values used by the JSON output."""
from argparse import Namespace
from pathlib import Path
import shlex
from typing import Any


def shell(*arguments: object) -> str:
    """Join arguments into a shell command with safe quoting."""
    return shlex.join(str(argument) for argument in arguments)


def _value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def _add_fields(lines: list[str], data: dict, fields: dict[str, str]) -> None:
    lines.extend(f"  {label:<24} {_value(data[key])}"
                 for key, label in fields.items() if data.get(key) is not None)


def _score_metrics(report: dict) -> dict:
    """Condense a validated report to the maximum error over each comparison."""
    if "metrics" in report:
        return report["metrics"]
    points = report.get("points", [])
    pairs = report.get("pairs", [])
    values = {
        label: max(values) for label, values in (
            ("force_mae_eV_A", [row["force_mae"] for row in points]),
            ("core_mae_eV_A", [row["core_mae"] for row in points]),
            ("pair_error_eV", [abs(row["error"]) for row in pairs]),
            ("stress_mae_eV_A3", [row["stress_mae"] for row in points if "stress_mae" in row]),
        ) if values
    }
    return values


_METRIC_LABELS = {
    "force_mae_eV_A": "Force MAE (eV/Å)",
    "max_force_mae_eV_A": "Force MAE (eV/Å)",
    "core_mae_eV_A": "Core force MAE (eV/Å)",
    "max_core_mae_eV_A": "Core force MAE (eV/Å)",
    "pair_error_eV": "Relative energy (eV)",
    "max_pair_error_eV": "Relative energy (eV)",
    "max_abs_pair_error_eV": "Relative energy (eV)",
    "max_directional_error_eV_A": "Directional force (eV/Å)",
    "stress_mae_eV_A3": "Stress MAE (eV/Å³)",
    "max_stress_mae_eV_A3": "Stress MAE (eV/Å³)",
}


def _score(lines: list[str], label: str, report: dict | None) -> None:
    if not report:
        return
    if "passed" in report:
        marker = "[x]" if report["passed"] else "[ ]"
        label = f"{marker} {label}"
    lines.append(label)
    metrics = _score_metrics(report)
    _add_fields(lines, metrics, {key: _METRIC_LABELS.get(key, key) for key in metrics})
    if report.get("failures"):
        failures = report["failures"]
        lines.append(f"  Failed comparisons       {failures if isinstance(failures, int) else len(failures)}")


def _ask_for(label: str, variable: str, command: str) -> str:
    prompt = shell("printf", label)
    return f'{prompt} >&2; IFS= read -r {variable} && {command} "${variable}"'


def _validate_command(root: Path, result: dict) -> str:
    args = ["mlip-tune", "validate", "--run", root]
    real = result.get("backend", "replay") != "replay"
    if real:
        args.append("--execute")
    if real or result.get("requires_evaluation_root"):
        return _ask_for("Independent reference directory: ", "evaluation_root",
                        shell(*args, "--evaluation-root"))
    return shell(*args)


def _next_step(args: Namespace, result: dict) -> str | None:
    command = args.command
    action = getattr(args, "action", "")
    root = getattr(args, "run", None)
    if command in ("prepare", "example", "check", "doctor"):
        config = getattr(args, "config", None) or result.get("config")
        if config and Path(config).suffix.lower() == ".json":
            if command == "check" and result.get("passed"):
                proof = getattr(args, "qualification", None)
                return shell("mlip-tune", "mlmd", "--config", config, "--output", "dynamics",
                             *(["--qualification", proof] if proof else []))
            return None
        if command in ("prepare", "example", "doctor") or not result.get("passed"):
            return shell("mlip-tune", "check", "--config", config)
        return shell("mlip-tune", "init", "--config", config, "--run", "run")
    if command == "init":
        return shell("mlip-tune", "run", "--run", result["run"])
    if command == "label" and action == "script":
        return shell("sed", "-n", "1,80p", result["script"])
    if root is None or command in ("stage", "archive-run", "restore-run"):
        return None
    advance = shell("mlip-tune", "run", "--run", root)
    if command in ("run", "status", "summary"):
        next_action = result.get("next")
        phase = result.get("stage")
        active = Path(result.get("active_run") or root)
        if next_action == "review_plan":
            proposal = result.get("proposal") or active / "propose" / "report.json"
            return shell("mlip-tune", "run", "--run", root, "--reviewed-plan", proposal)
        if next_action == "run_reference_jobs":
            package = result.get("job_package") or active / "label-pack"
            return shell("mlip-tune", "label", "script", "--bundle", package, "--scheduler", "pbs",
                         "--output", "labels.pbs")
        if next_action == "enable_execution" or (
            next_action == "continue_campaign" and result.get("backend") != "replay"
        ):
            if phase and phase not in ("diagnose", "sample", "select", "train", "exploration_safety"):
                return advance
            return f"{advance} --execute"
        if next_action == "review_validation":
            return _validate_command(root, result)
        if next_action in ("complete", "stopped", "no_admitted_candidate"):
            if command != "summary":
                return shell("mlip-tune", "summary", "--run", root)
            return None
    if command == "select":
        return shell("mlip-tune", "label", "prepare", "--run", root)
    if command == "label" and action == "prepare" and result.get("jobs"):
        return shell("mlip-tune", "label", "script", "--bundle", root / "label-pack",
                     "--scheduler", "pbs", "--output", "labels.pbs")
    if command == "label" and action == "collect" and result.get("pending"):
        return _ask_for("Reference results directory: ", "results",
                        shell("mlip-tune", "label", "collect", "--run", root, "--results"))
    if command == "training-plan" and result.get("ready"):
        training = shell("mlip-tune", "train", "--run", root)
        return f"{training} --execute" if result.get("backend", "replay") != "replay" else training
    if command in ("train", "validate", "plot"):
        return shell("mlip-tune", "summary", "--run", root)
    return advance


def _run_report(lines: list[str], report: dict) -> None:
    _add_fields(lines, report, {"run": "Run", "recipe": "Recipe", "mode": "Mode", "backend": "Backend"})
    if report.get("total_rounds", 0) > 1:
        lines.append(f"  Campaign round           {report['round']} of {report['total_rounds']}")
        for row in report.get("rounds", ()):
            finished = sum(bool(done) for done in row.get("stages", {}).values())
            lines.append(f"  Round {row['round']:<3}                {finished} completed stages")
    if report.get("stages"):
        lines.append("Stages")
        for stage, done in report["stages"].items():
            lines.append(f"  {'[x]' if done else '[ ]'} {stage}")
    _score(lines, "Development · maximum errors", report.get("development"))
    _score(lines, "Independent · maximum errors", report.get("evaluation"))
    _add_fields(lines, report, {"next": "Workflow state", "stage": "Required stage",
                                "stop_reason": "Stop reason", "report": "Report"})
    if report.get("next") == "review_plan":
        lines.append("  Review the proposed sampling plan before freezing it.")


def render(args: Namespace, result: dict) -> str:
    """Render a compact terminal summary without changing the machine payload."""
    command = args.command
    action = getattr(args, "action", "")
    title = {
        "doctor": "Runtime environment", "check": "Project configuration", "status": "Run status",
        "summary": "Run summary", "run": "Workflow progress", "prepare": "Prepared project",
        "example": "Example project", "init": "Frozen run", "diagnose": "Starting model diagnostics",
        "select": "Reference frame selection", "training-plan": "Training plan", "train": "Training result",
        "validate": "Independent evaluation", "backends": "Model backends", "mlmd": "Molecular dynamics",
    }.get(command, f"{command.title()} {action}".rstrip())
    good = result.get("admitted", result.get("passed", result.get("ready", not result.get("pending"))))
    good = good and result.get("status") not in ("stopped", "paused")
    lines = [f"{'[x]' if good else '[ ]'} {title}"]
    if command in ("status", "summary", "run"):
        _run_report(lines, result)
    elif command == "mlmd":
        _add_fields(lines, result, {"backend": "Backend", "model_sha256": "Model SHA-256",
                                   "status": "Status", "completed_steps": "Steps", "outlier_count": "Outliers"})
        if stop := result.get("termination"):
            lines.append(f"  Stop reason: {stop['reason']}")
        for record in result.get("temperatures", []):
            lines.append(f"  {record['temperature_K']:g} K   {record['status']}")
            if "D_m2_s" in record:
                lines.append(f"  D = {record['D_m2_s']:.4g} ± {record['uncertainty_m2_s']:.2g} m²/s")
    elif command == "quarantine-feedback":
        _add_fields(lines, result, {"status": "Disposition", "candidates": "Unique candidates",
                                    "duplicates": "Duplicate sites", "exclusions_checked": "Exclusions",
                                    "output": "Review directory"})
    elif command == "check":
        _add_fields(lines, result, {"config": "Configuration"})
        for issue in result["issues"]:
            message = f"  [!] {issue['field']}: {issue['message']}"
            if issue.get("suggestion") and issue["suggestion"] not in message:
                message += f" Suggestion: {issue['suggestion']}"
            lines.append(message)
    elif command == "doctor":
        _add_fields(lines, result, {"recipe": "Recipe", "mode": "Mode", "backend": "Backend",
                                    "sampling": "Sampling strategy", "oracle": "Reference oracle"})
        for name, version in result["packages"].items():
            lines.append(f"  [x] {name} {version}")
        for name, installed in result.get("backend_modules", {}).items():
            lines.append(f"  {'[x]' if installed else '[ ]'} {name}")
        for key in result:
            if key.endswith("_executable"):
                lines.append(f"  {key[:-11].upper()} launcher            {result[key] or 'not found on PATH'}")
        if "plumed_kernel_check" in result:
            lines.append(f"  PLUMED kernel             {result['plumed_kernel_check']}")
    elif command == "backends":
        for name, data in result.items():
            lines.append(f"  {'[x]' if data['installed'] else '[ ]'} {name}: {', '.join(data['profiles'])}")
    elif command == "grouped-split":
        for name, records in result.items():
            lines.append(f"  {name:<24} {', '.join(records)}")
    elif command in ("export-lammps", "scan-dimers", "validate-irradiation", "archive-run", "restore-run", "stage"):
        _add_fields(lines, result, {
            "run": "Run", "stage": "Stage", "round": "Round", "labels_remaining": "Remaining labels",
            "next": "Next", "proposal": "Review plan", "admitted": "Development admission", "passed": "Passed",
            "action": "Decision", "stop_reason": "Stop reason", "artifact": "Potential", "head": "Head",
            "model_sha256": "Native model SHA-256", "archive_sha256": "Archive SHA-256",
            "md_validated": "MD validated", "irradiation_validated": "Irradiation validated",
            "distance_range_A": "Distance range (Å)", "job_package": "Reference jobs",
        })
        for key, message in result.get("evidence", {}).get("failures", {}).items():
            lines.append(f"  {key:<24} {message}")
    elif command == "diagnose":
        _score(lines, "Development · maximum errors", result)
    elif command == "select":
        lines.append(f"  Frames selected          {len(result['frames'])}")
        _add_fields(lines, result, {"strategy": "Strategy"})
        _add_fields(lines, result.get("committee_ranking_comparison", {}), {
            "scored_frames": "Committee candidates", "changed_rank_count": "Rank changes",
        })
    elif command == "train":
        _add_fields(lines, result, {"profile": "Profile", "epoch": "Epoch", "candidate": "Checkpoint",
                                    "parameter_displacement_rms": "Parameter shift RMS"})
        _score(lines, "Development · maximum errors", result.get("development"))
    elif command == "validate":
        _score(lines, "Starting model · maximum errors", result.get("baseline"))
        _score(lines, "Candidate · maximum errors", result.get("candidate"))
        _add_fields(lines, result, {"evaluation_kind": "Evaluation", "state": "State"})
    else:
        _add_fields(lines, result, {
            "config": "Configuration", "run": "Run", "inventory": "Inventory", "script": "Script", "backend": "Backend",
            "strategy": "Strategy", "frames": "Training frames", "energy_pairs": "Relative energies",
            "total_updates": "Optimizer updates", "results": "Results", "source": "Source", "output": "Output",
        })
        for key in ("selected", "jobs", "accepted", "pending", "pending_labels", "failures", "missing", "requires"):
            value = result.get(key)
            if isinstance(value, (list, dict)):
                lines.append(f"  {key.replace('_', ' ').capitalize():<24} {len(value)}")
    for warning in result.get("warnings", []):
        lines.append(f"  [!] {warning}")
    if step := _next_step(args, result):
        lines.extend(("", "Next step", f"  {step}"))
    return "\n".join(lines)


def explain_error(args: Namespace, error: Exception) -> str:
    """Attach the failed field or path and an actionable continuation to CLI errors."""
    command = args.command
    root = getattr(args, "run", None)
    config = getattr(args, "config", None)
    action = getattr(args, "action", "")
    if isinstance(error, KeyError):
        field = error.args[0] if error.args else "unknown"
        if config is not None:
            return f"{config}: missing or malformed configuration field {field!r}. Run {shell('mlip-tune', 'check', '--config', config)}"
        if root is not None:
            return (f"{root}: {command} requires field {field!r} in the frozen run inputs or stage report. "
                    f"Inspect the preceding stage with {shell('mlip-tune', 'summary', '--run', root)}")
        return f"{command} {action}: missing or malformed input field {field!r}".replace(" :", ":")
    message = str(error)
    if command == "validate" and "evaluation_root" in message and root is not None:
        kind = "real" if "explicit execute" in message else "replay"
        return f"{message}. Supply the independently held labels with {_validate_command(root, {'backend': kind, 'requires_evaluation_root': True})}"
    if "explicit execute" in message and root is not None:
        if command == "validate":
            retry = _validate_command(root, {"backend": "real"})
        else:
            parts = ["mlip-tune", command]
            if action:
                parts.append(action)
            parts.extend(("--run", root))
            if getattr(args, "output", None):
                parts.extend(("--output", args.output))
            retry = shell(*parts, "--execute")
        return f"{message}. To enable model computation, run {retry}"
    if config is not None:
        prefix = "" if str(config) in message else f"{config}: "
        return f"{prefix}{message}\nRun {shell('mlip-tune', 'check', '--config', config)}"
    if root is not None:
        prefix = "" if str(root) in message else f"{root}: "
        return f"{prefix}{message}\nInspect the run with {shell('mlip-tune', 'summary', '--run', root)}"
    return message
