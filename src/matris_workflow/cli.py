"""Command line for the same stage methods exposed by Run."""
import argparse
import importlib.util
import os
from pathlib import Path
import shlex
import sys

from . import plots
from ._version import __version__
from .backends import available_backends
from .cli_text import explain_error, render
from .environment import doctor
from .example import make_example
from .manifest import canonical, load, require
from .recipes import DEFAULT, get_recipe
from .run import Run
from .stages import HANDOFFS


TASKS = {
    "101": ("Environment check", ("doctor",)),
    "102": ("Initialize a run", ("init",)),
    "103": ("Show run status", ("status",)),
    "104": ("Create a replay example", ("example",)),
    "105": ("Prepare a project from trajectories and references", ("prepare",)),
    "106": ("Check project configuration and referenced files", ("check",)),
    "107": ("Summarize a run and show its next step", ("summary",)),
    "108": ("List supported model backends", ("backends",)),
    "109": ("Continue the workflow to its next handoff", ("run",)),
    "201": ("Diagnose development residuals", ("diagnose",)),
    "202": ("Propose sampling plan", ("plan", "propose")),
    "203": ("Freeze reviewed sampling plan", ("plan", "freeze")),
    "301": ("Generate candidate structures", ("sample",)),
    "302": ("Select reference frames", ("select",)),
    "401": ("Prepare a reference job package", ("label", "prepare")),
    "402": ("Collect reference labels", ("label", "collect")),
    "403": ("Replay synthetic reference results", ("label", "replay")),
    "404": ("Write a reference scheduler script", ("label", "script")),
    "501": ("Preview fine-tuning data and budget", ("training-plan",)),
    "502": ("Train and score checkpoints", ("train",)),
    "601": ("Score the admitted checkpoint on the independent set", ("validate",)),
    "701": ("Plot forces before and after fine-tuning", ("plot", "forces")),
    "702": ("Plot PCA and FPS selection", ("plot", "pca")),
    "703": ("Plot sampling or training diagnostics", ("plot", "diagnostics")),
}

GROUPS = {
    "1": "Project setup",
    "2": "DFT diagnostics and planning",
    "3": "Sampling and frame selection",
    "4": "Reference labeling",
    "5": "Fine-tuning",
    "6": "Independent validation",
    "7": "Plots",
}


SUBTASKS = {
    "202": {
        "1": ("Propose a sampling plan", ("plan", "propose")),
        "2": ("Draft a reviewed plan with a label budget", ("plan", "budget")),
    },
    "501": {
        "1": ("Preview the frozen training plan", ("training-plan",)),
        "2": ("Estimate the cost for an epoch count and profiles", ("training-estimate",)),
    },
    "701": {
        "1": ("Plot development forces", ("plot", "forces", "--dataset", "development")),
        "2": ("Plot training forces", ("plot", "forces", "--dataset", "training")),
        "3": ("Plot forces from a completed independent evaluation",
              ("plot", "forces", "--dataset", "independent")),
        "4": ("Plot paired frame errors from an archived recipe report", ("plot", "archived-forces")),
    },
    "702": {
        "1": ("Plot all PCA layers", ("plot", "pca")),
        "2": ("Plot one PCA layer", ("plot", "pca-layer")),
        "3": ("Plot an FPS coverage preview from an evaluated recipe archive", ("plot", "archived-pca")),
    },
}


def print_subtasks(code):
    for child, (label, _) in SUBTASKS.get(code, {}).items():
        print(f"      - {code} {child}  {label}")


def print_group(group):
    print(f"\n{GROUPS[group]}")
    for code, (label, command) in TASKS.items():
        if code.startswith(group):
            print(f"  {code}  {label} ({' '.join(command)})")
            print_subtasks(code)


def print_tasks():
    print("MLIPTune tasks")
    for group in GROUPS:
        print_group(group)
    print("\nUse -task NUMBER [SUBTASK] --help for options, or run menu.")


def task_arguments(code, args):
    require(code in TASKS, f"Unknown task {code!r}. Run mlip-tune tasks.")
    if args and args[0].isdigit() and code in SUBTASKS:
        child, *extra = args
        require(child in SUBTASKS[code], f"Unknown subtask {code} {child}. Run mlip-tune tasks.")
        command = SUBTASKS[code][child][1]
        if "--dataset" in command:
            require(all(flag != "--dataset" and not flag.startswith("--dataset=") for flag in extra),
                    f"Task {code} {child} already selects its dataset")
        return [*command, *extra]
    return [*TASKS[code][1], *args]


def menu():
    print("MLIPTune")
    print("  prepare --help                 Import trajectories and reference labels")
    print("  check --config FILE            Check a project before initializing")
    print("  init --config FILE --run DIR   Start a project")
    print("  run --run DIR                  Continue to the next handoff")
    print("  summary --run DIR              Inspect progress and the next step")
    for key, label in GROUPS.items():
        print(f"  {key}  {label}")
    print("Choose a group or enter a task and its arguments. Enter ? for all tasks or 0 to exit.")
    while True:
        try:
            line = input("Task> ").strip()
            if line == "0":
                return 0
            if not line:
                continue
            if line == "?":
                print_tasks()
                continue
            if line in GROUPS:
                print_group(line)
                continue
            code, *args = shlex.split(line)
            if code in {command[0] for _, command in TASKS.values()}:
                try:
                    main([code, *args])
                except SystemExit:
                    pass
                continue
            require(code in TASKS, f"Unknown task {code!r}.")
            if not args:
                print_subtasks(code)
                args = shlex.split(input(f"Subtask and arguments for {code} (or --help)> "))
            elif len(args) == 1 and args[0] in SUBTASKS.get(code, {}):
                args.extend(shlex.split(input(f"Arguments for {code} {args[0]} (or --help)> ")))
            command = task_arguments(code, args)
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        except ValueError as error:
            print(f"mlip-tune: {error}", file=sys.stderr)
            continue
        try:
            status = main(command)
        except SystemExit as error:
            status = error.code
        if status:
            print(f"Task {code} returned {status}.", file=sys.stderr)


class OutputParser(argparse.ArgumentParser):
    """Accept output options at each command level without overriding an explicit parent choice."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("formatter_class", argparse.RawDescriptionHelpFormatter)
        super().__init__(*args, **kwargs)
        output = self.add_argument_group("Output format")
        output.add_argument("--format", dest="output_format", choices=("auto", "text", "json"),
                            default=argparse.SUPPRESS, help="Text on a terminal and JSON when piped by default")
        output.add_argument("--json", dest="output_format", action="store_const", const="json",
                            default=argparse.SUPPRESS, help="Always write canonical JSON")
        output.add_argument("--text", dest="output_format", action="store_const", const="text",
                            default=argparse.SUPPRESS, help="Always write the human-readable summary")


def parser():
    command = OutputParser(
        prog="mlip-tune", description="Adapt an interatomic potential from data import to independent validation.",
        epilog="Start offline with mlip-tune example demo, or inspect mlip-tune prepare --help.\n"
               "Use tasks or menu to browse the workflow, and -task NUMBER to run a numbered task.",
    )
    command.add_argument("--version", "-V", action="version", version=f"%(prog)s {__version__}")
    stage = command.add_subparsers(dest="command", required=True)
    stage.add_parser("tasks", help="List numbered tasks")
    stage.add_parser("menu", help="Open the interactive task menu")
    stage.add_parser("backends", help="Show supported model backends and profiles")
    feedback = stage.add_parser("quarantine-feedback", help="Index unlabelled recoil candidates for human review")
    feedback.add_argument("bundle", type=Path)
    feedback.add_argument("--output", type=Path, required=True)
    feedback.add_argument("--manifest-sha256", help="Independent pin for feedback.json")
    feedback.add_argument("--exclude-sha256", action="append", default=[], help="Protected source or geometry digest")
    archive = stage.add_parser("archive-run", help="Write a Run handoff and its detached manifest")
    archive.add_argument("--run", type=Path, required=True)
    archive.add_argument("--output", type=Path, required=True)
    archive.add_argument("--run-id")
    restore = stage.add_parser("restore-run", help="Restore an authenticated Run into an empty directory",
                               epilog="The worker supplies MLIPTUNE_TRUSTED_RUN_MANIFEST_SHA256.")
    single = stage.add_parser("stage", help="Execute one scientific handoff")
    single.add_argument("stage", choices=HANDOFFS)
    single.add_argument("--reviewed-plan", type=Path)
    single.add_argument("--results", type=Path)
    single.add_argument("--evaluation-root", type=Path)
    single.add_argument("--execute", action="store_true")
    single.add_argument("--archive-output", type=Path, help="Archive the completed handoff in this worker")
    single.add_argument("--run-id", help="Stable project ID for --archive-output")
    for item in (archive, single):
        item.add_argument("--checkpoint-policy", choices=("selected_only", "all"), default="selected_only",
                          help="Keep selected models and committee members (default), or all epoch checkpoints")
    for item in (restore, single):
        item.add_argument("--run", type=Path, required=True)
        item.add_argument("--bundle", type=Path, required=item is restore, help="Restore this bundle first")
        item.add_argument("--expected-run-id")
        item.add_argument("--expected-round", type=int)
        item.add_argument("--expected-stage", choices=HANDOFFS)
        item.add_argument("--max-bytes", type=int, help="Unpacked byte limit for --bundle (default 16 GiB)")
        parent = item.add_mutually_exclusive_group()
        parent.add_argument("--expected-parent-archive-sha256")
        parent.add_argument("--first", action="store_true", help="Require a null parent")
    scan = stage.add_parser("scan-dimers", help="Measure isolated native-model energy and radial force curves")
    scan.add_argument("--model", type=Path, required=True)
    scan.add_argument("--protocol", type=Path, required=True)
    scan.add_argument("--head")
    scan.add_argument("--device", default="cpu")
    validate = stage.add_parser("validate-irradiation", help="Verify independent MD and irradiation evidence")
    validate.add_argument("--manifest", type=Path, required=True)
    validate.add_argument("--protocol", type=Path, required=True)
    validate.add_argument("--evidence", type=Path)
    split = stage.add_parser("grouped-split", help="Assign complete groups of related input records")
    split.add_argument("--records", type=Path, required=True)
    split.add_argument("--seed", type=int, default=0)
    split.add_argument("--development-fraction", type=float, default=.15)
    split.add_argument("--evaluation-fraction", type=float, default=.15)
    export = stage.add_parser("export-lammps", help="Export a trusted native MACE model for LAMMPS",
                              epilog="The compute process supplies MLIPTUNE_TRUSTED_MODEL_ROOT or "
                                     "MLIPTUNE_TRUSTED_MODEL_SHA256 independently of the job.")
    export.add_argument("--model", required=True, type=Path)
    export.add_argument("--output", required=True, type=Path)
    export.add_argument("--interface", required=True, choices=("libtorch", "mliap"))
    export.add_argument("--accelerator", required=True, choices=("cpu", "kokkos"))
    export.add_argument("--dtype", required=True, choices=("float32", "float64"))
    export.add_argument("--head")
    bundle = stage.add_parser("export-model", help="Export a trusted ASE or LAMMPS potential")
    bundle.add_argument("--backend", required=True, choices=("mace", "sevennet"))
    bundle.add_argument("--model", required=True, type=Path)
    bundle.add_argument("--output", required=True, type=Path)
    bundle.add_argument("--interface", default="ase", choices=("ase", "mliap", "e3gnn", "e3gnn/parallel", "libtorch"))
    bundle.add_argument("--head")
    bundle.add_argument("--modal", help="SevenNet fidelity, case-sensitive")
    bundle.add_argument("--accelerator", choices=("cpu", "kokkos"))
    bundle.add_argument("--dtype", choices=("float32", "float64"))
    advance = stage.add_parser("run", help="Continue the workflow to its next handoff", epilog=(
        "Examples\n"
        "  mlip-tune run --run run\n"
        "  mlip-tune run --run run --reviewed-plan run/propose/report.json\n"
        "  mlip-tune run --run run --results results --execute"))
    advance.add_argument_group("Run directory").add_argument("--run", type=Path, required=True)
    handoffs = advance.add_argument_group("Workflow handoffs")
    handoffs.add_argument("--reviewed-plan", type=Path, help="Accepted plan JSON to freeze and use")
    handoffs.add_argument("--results", type=Path, help="Directory with returned reference outputs")
    handoffs.add_argument("--execute", action="store_true", help="Enable local model computation")
    config = stage.add_parser("doctor", help="Inspect installed runtime packages and reference launchers")
    config.add_argument("--config", type=Path, required=True)
    check = stage.add_parser("check", help="Check project configuration and input files without creating a run")
    check.add_argument("--config", type=Path, required=True)
    check.add_argument("--qualification", type=Path, help="Operator-supplied MLMD model qualification")
    dynamics = stage.add_parser("mlmd", help="Run or check an independent dynamics protocol")
    dynamics.add_argument("--config", type=Path, required=True)
    dynamics.add_argument("--qualification", type=Path, help="Operator-supplied model qualification")
    dynamics.add_argument("--check", action="store_true", help="Check without loading model weights")
    dynamics.add_argument("--output", type=Path)
    dynamics.add_argument("--max-steps", type=int, help="Pause after this many integration steps")
    dynamics.add_argument("--resume", action="store_true")
    demo = stage.add_parser("example", help="Generate a synthetic example project")
    demo.add_argument("directory", type=Path)
    demo.add_argument("--recipe", default=DEFAULT)
    initialize = stage.add_parser("init", help="Freeze project inputs into a new run directory")
    initialize.add_argument("--config", type=Path, required=True)
    initialize.add_argument("--run", type=Path, required=True)
    prepare = stage.add_parser("prepare", help="Import periodic EXTXYZ trajectories and reference labels", epilog=(
        "Examples\n"
        "  mlip-tune prepare --output project --trajectory training.extxyz --valence Si=4\n"
        "  mlip-tune prepare --output sealed --trajectory training.extxyz --development dev.extxyz \\\n"
        "    --evaluation heldout.extxyz --reference-labels references --sealed-evaluation --valence Si=4"))
    data = prepare.add_argument_group("Data splits")
    data.add_argument("--output", type=Path, required=True, help="New project directory to create")
    data.add_argument("--trajectory", type=Path, action="append", required=True, help="Training EXTXYZ trajectory; repeatable")
    data.add_argument("--development", type=Path, action="append", default=[], help="Development EXTXYZ; repeatable")
    data.add_argument("--evaluation", type=Path, action="append", default=[], help="Independent EXTXYZ; repeatable")
    reference_data = prepare.add_argument_group("Reference labels and assets")
    reference_data.add_argument("--reference-labels", type=Path, help="Existing label directory or one JSON label")
    reference_data.add_argument("--sealed-evaluation", action="store_true",
                                help="Register independent label paths and SHA-256 without copying the files")
    reference_data.add_argument("--evaluation-manifest", type=Path,
                                help="Register prevalidated independent labels from a geometry and digest manifest")
    reference_data.add_argument("--reference-protocol", type=Path, help="JSON recording the electronic-structure protocol")
    reference_data.add_argument("--oracle", choices=("cp2k", "vasp"), default="cp2k")
    reference_data.add_argument("--cp2k-assets", type=Path, help="Directory containing the reference CP2K data files")
    reference_data.add_argument("--vasp-potcar", type=Path, help="External VASP POTCAR path")
    reference_data.add_argument("--valence", action="append", default=[], metavar="ELEMENT=N",
                                help="Valence electron count; repeatable")
    model = prepare.add_argument_group("Starting model")
    model.add_argument("--weights", type=Path, help="Pretrained checkpoint; omit for replay")
    model.add_argument("--backend", choices=tuple(available_backends()))
    model.add_argument("--head", help="MACE checkpoint head")
    model.add_argument("--modal", help="SevenNet fidelity, case-sensitive")
    model.add_argument("--device", default="cpu", metavar="cpu|cuda|cuda:N")
    training = prepare.add_argument_group("Fine-tuning and optional iterative sampling")
    training.add_argument("--profiles", nargs="+", choices=("readout", "last_block", "last_two_blocks", "full"))
    training.add_argument("--epochs", type=int)
    training.add_argument("--batch-size", type=int)
    training.add_argument("--energy-weight", type=float)
    training.add_argument("--stress-weight", type=float)
    training.add_argument("--sampling", type=Path, help="JSON iterative_md controls, one seed per training file")
    training.add_argument("--velocity-seed", type=int)
    training.add_argument("--ensemble-seeds", nargs="+", type=int)
    training.add_argument("--ensemble-bootstrap", action="store_true", default=None)
    training.add_argument("--committee-top-fraction", type=float)
    gates = prepare.add_argument_group("Budget and development gates")
    gates.add_argument("--label-budget", type=int, default=8)
    gates.add_argument("--force-gate", type=float, default=.15, help="Development force gate in eV/Å")
    gates.add_argument("--pair-gate", type=float, default=.15, help="Development energy-pair gate in eV")
    gates.add_argument("--stress-gate", type=float, help="Development stress gate in eV/Å³")
    plan = stage.add_parser("plan").add_subparsers(dest="action", required=True)
    plan.add_parser("propose").add_argument("--run", type=Path, required=True)
    freeze = plan.add_parser("freeze")
    freeze.add_argument("--run", type=Path, required=True)
    freeze.add_argument("--file", type=Path, required=True)
    budget = plan.add_parser("budget", help="Write a reviewed proposal with a new label budget")
    budget.add_argument("budget", type=int)
    budget.add_argument("--run", type=Path, required=True)
    budget.add_argument("--output", type=Path, required=True)
    budget.add_argument("--note")
    estimate = stage.add_parser("training-estimate", help="Preview alternative training settings")
    estimate.add_argument("epochs", type=int)
    estimate.add_argument("--run", type=Path, required=True)
    estimate.add_argument("--profiles", nargs="+", required=True,
                          choices=("readout", "last_block", "last_two_blocks", "full"))
    plot = stage.add_parser("plot").add_subparsers(dest="action", required=True)
    for name in ("forces", "pca", "pca-layer"):
        command_plot = plot.add_parser(name)
        command_plot.add_argument("--run", type=Path, required=True)
        command_plot.add_argument("--output", type=Path, required=True)
        if name == "forces":
            command_plot.add_argument("--dataset", choices=("training", "development", "independent"),
                                      default="development")
            command_plot.add_argument("--execute", action="store_true")
            command_plot.add_argument("--evaluation-root", type=Path)
        elif name == "pca-layer":
            command_plot.add_argument("layer")
    diagnostic = plot.add_parser("diagnostics", help="Plot metrics specific to the sampling or training strategy", epilog=(
        "Examples\n"
        "  mlip-tune plot diagnostics --run run --kind parallel_md --output plots/md\n"
        "  mlip-tune plot diagnostics --run run --kind phonon --output plots/phonon --execute"))
    plot_paths = diagnostic.add_argument_group("Input run and plot destination")
    plot_paths.add_argument("--run", type=Path, required=True)
    plot_paths.add_argument("--output", type=Path, required=True)
    plot_kind = diagnostic.add_argument_group("Diagnostic selection")
    plot_kind.add_argument("--kind", choices=("phonon", "parallel_md", "iterative_md", "multihead"),
                           help="Infer the diagnostic from the run when omitted")
    plot_kind.add_argument("--atom-ids", type=int, nargs=2, metavar=("A", "B"))
    plot_kind.add_argument("--execute", action="store_true", help="Enable model prediction for phonon or multihead plots")
    plot_reference = diagnostic.add_argument_group("Optional phonon reference")
    plot_reference.add_argument("--reference", type=Path, help="Verified CP2K phonon reference package")
    plot_reference.add_argument("--results", type=Path, help="CP2K phonon single-point results")
    reference = plot.add_parser("phonon-reference", help="Prepare CP2K Cartesian displacements for a Γ-point comparison")
    reference.add_argument("--run", type=Path, required=True)
    reference.add_argument("--output", type=Path, required=True)
    reference.add_argument("--branch")
    for name in ("archived-forces", "archived-pca"):
        archived = plot.add_parser(name)
        archived.add_argument("--archive", type=Path, required=True, help="Root of the previously evaluated archive")
        archived.add_argument("--output", type=Path, required=True)
        archived.add_argument("--recipe", default=DEFAULT)
    label = stage.add_parser("label").add_subparsers(dest="action", required=True)
    label.add_parser("prepare").add_argument("--run", type=Path, required=True)
    collect = label.add_parser("collect")
    collect.add_argument("--run", type=Path, required=True)
    collect.add_argument("--results", type=Path, required=True)
    replay = label.add_parser("replay")
    replay.add_argument("--bundle", type=Path, required=True)
    replay.add_argument("--results", type=Path, required=True)
    script = label.add_parser("script", help="Write an offline batch script for a frozen reference label pack", epilog=(
        "Examples\n"
        "  mlip-tune label script --bundle run/label-pack --scheduler pbs --output labels.pbs\n"
        "  mlip-tune label script --bundle run/label-pack --scheduler slurm --output labels.slurm --cpus 32"))
    files = script.add_argument_group("Reference package and output")
    files.add_argument("--bundle", type=Path, required=True, help="Frozen label-pack directory")
    files.add_argument("--output", type=Path, required=True, help="Script file to write")
    files.add_argument("--results", default="labels", help="Results directory used by the generated script")
    resources = script.add_argument_group("Scheduler resources")
    resources.add_argument("--scheduler", choices=("pbs", "torque", "slurm"), required=True)
    resources.add_argument("--job-name", default="mliptune-labels")
    resources.add_argument("--walltime", default="01:00:00")
    resources.add_argument("--cpus", type=int, default=1)
    resources.add_argument("--executable", help="Reference executable or site wrapper")
    for name, help_text in {
        "diagnose": "Score the starting model against opened development data",
        "sample": "Generate or stage candidate structures",
        "select": "Select representative or high-disagreement frames",
        "training-plan": "Preview the required labels and fine-tuning budget",
        "train": "Fine-tune and score candidates on development data",
        "validate": "Score the admitted candidate on independent references",
        "status": "Inspect the existing stage receipts and label status",
        "summary": "Show current stages, validation metrics, warnings and next actions",
    }.items():
        item = stage.add_parser(name, help=help_text)
        item.add_argument("--run", type=Path, required=True)
        if name in ("sample", "select", "train", "validate", "diagnose"):
            item.add_argument("--execute", action="store_true", help="Enable real backend computation")
        if name == "validate":
            item.add_argument("--evaluation-root", type=Path)
    return command


def dispatch(args):
    name = args.command
    if name == "quarantine-feedback":
        from .feedback import quarantine_feedback

        return quarantine_feedback(args.bundle, args.output, manifest_sha256=args.manifest_sha256,
                                   exclude_sha256=args.exclude_sha256)
    if name == "archive-run":
        from .run_archive import archive_run

        return archive_run(args.run, args.output, run_id=args.run_id, checkpoint_policy=args.checkpoint_policy)
    if name in ("restore-run", "stage"):
        from .run_archive import restore_run

        if args.bundle:
            expected = {}
            if args.max_bytes is not None:
                expected["max_bytes"] = args.max_bytes
            if args.first or args.expected_parent_archive_sha256:
                expected["expected_parent_archive_sha256"] = args.expected_parent_archive_sha256
            active = restore_run(args.bundle, args.run, expected_run_id=args.expected_run_id,
                                 expected_round=args.expected_round, expected_stage=args.expected_stage,
                                 **expected)
        else:
            require(args.max_bytes is None, "--max-bytes requires --bundle")
            require(not any((args.first, args.expected_parent_archive_sha256, args.expected_run_id,
                             args.expected_round, args.expected_stage)), "Expected lineage requires --bundle")
            active = Run(args.run)
        if name == "restore-run":
            return {"run": str(active.root)}
        result = active.execute_stage(args.stage, execute=args.execute, reviewed_plan=args.reviewed_plan,
                                      results=args.results, evaluation_root=args.evaluation_root)
        if args.archive_output and (args.stage == "prepare" or result.get("next") != "review_plan"):
            from .run_archive import archive_run

            result = dict(result, handoff=archive_run(active, args.archive_output, run_id=args.run_id,
                                                       checkpoint_policy=args.checkpoint_policy))
        return result
    if name in ("scan-dimers", "validate-irradiation"):
        from .irradiation import scan_dimers, validate_irradiation
        protocol = load(args.protocol)
        if name == "scan-dimers":
            return scan_dimers(args.model, composition=protocol["composition"], distances_A=protocol["distances_A"],
                               device=args.device, head=args.head)
        return validate_irradiation(args.manifest, protocol=protocol, evidence=args.evidence,
                                    trusted_evidence_sha256=os.environ.get("MLIPTUNE_TRUSTED_EVIDENCE_SHA256"),
                                    trusted_reference_sha256=os.environ.get("MLIPTUNE_TRUSTED_REFERENCE_SHA256"))
    if name == "grouped-split":
        from .splits import grouped_split

        return grouped_split(load(args.records), seed=args.seed, development_fraction=args.development_fraction,
                             evaluation_fraction=args.evaluation_fraction)
    if name == "export-model":
        from .export import export_model

        return export_model(args.model, args.output, backend=args.backend, interface=args.interface,
                            accelerator=args.accelerator, dtype=args.dtype, head=args.head, modal=args.modal)
    if name == "export-lammps":
        from .export import export_lammps

        return export_lammps(args.model, args.output, interface=args.interface, accelerator=args.accelerator,
                             dtype=args.dtype, head=args.head)
    if name == "mlmd":
        from .md_protocol import check_mlmd
        from .mlmd import run_mlmd

        proof = load(args.qualification) if args.qualification else None
        if args.check:
            return check_mlmd(args.config, qualification=proof)
        require(args.output, "Set --output to a new directory or use --resume")
        return run_mlmd(args.config, args.output, qualification=proof, max_steps=args.max_steps, resume=args.resume)
    if name == "doctor":
        return doctor(args.config)
    if name == "check":
        from .preflight import check_config

        return check_config(args.config, qualification=load(args.qualification) if args.qualification else None)
    if name == "backends":
        return {key: {"checkpoint_suffix": spec.suffix, "profiles": spec.profiles, "supports_stress": spec.supports_stress,
                      "default_profile": spec.default_profile, "exports": spec.exports,
                      "multi_fidelity": spec.multi_fidelity,
                      "installed": all(importlib.util.find_spec(module) is not None for module in spec.modules)}
                for key, spec in available_backends().items()}
    if name == "example":
        return {"config": str(make_example(args.directory, recipe=args.recipe))}
    if name == "init":
        return {"run": str(Run.initialize(args.config, args.run).root)}
    if name == "prepare":
        from .prepare import import_project

        sampling = load(args.sampling) if args.sampling else None
        require(not args.sampling or isinstance(sampling, dict), "Expected a JSON object for --sampling")
        valence = {}
        for value in args.valence:
            symbol, separator, count = value.partition("=")
            require(separator and count.isdecimal() and symbol not in valence,
                    "Use --valence ELEMENT=N once per element")
            valence[symbol] = int(count)
        return import_project(args.output, args.trajectory, development=args.development, evaluation=args.evaluation,
                              labels=args.reference_labels, reference_protocol=args.reference_protocol,
                              weights=args.weights, backend=args.backend, head=args.head, modal=args.modal, cp2k_assets=args.cp2k_assets,
                              oracle=args.oracle, vasp_potcar=args.vasp_potcar,
                              valence=valence, budget=args.label_budget, force_gate=args.force_gate,
                              pair_gate=args.pair_gate, sealed_evaluation=args.sealed_evaluation,
                              evaluation_manifest=args.evaluation_manifest, device=args.device,
                              profiles=args.profiles, epochs=args.epochs, batch_size=args.batch_size,
                              energy_weight=args.energy_weight, stress_weight=args.stress_weight,
                              stress_gate=args.stress_gate, sampling=sampling,
                              velocity_seed=args.velocity_seed, ensemble_seeds=args.ensemble_seeds,
                              ensemble_bootstrap=args.ensemble_bootstrap,
                              committee_top_fraction=args.committee_top_fraction)
    if name == "label" and args.action == "replay":
        return {"results": str(Run.replay_labels(args.bundle, args.results))}
    if name == "label" and args.action == "script":
        from .hpc import write_script

        return {"script": str(write_script(args.bundle, args.scheduler, args.output, job_name=args.job_name,
                                           walltime=args.walltime, cpus=args.cpus, executable=args.executable,
                                           results=args.results))}
    if name == "plot" and args.action in ("archived-forces", "archived-pca"):
        recipe = get_recipe(args.recipe)
        require(hasattr(recipe, "archived_dataset"), "This recipe has no archive reader")
        archive = recipe.archived_dataset(args.archive)
        if args.action == "archived-pca":
            return plots.pca(archive["projection"], args.output, source="archived_windows",
                             recipe=recipe.name, provenance=archive["provenance"], selected_label="FPS subset")
        values = [value for row in archive["forces"] for value in plots.force_components(*row)]
        return plots.forces(values, args.output, source="archived_cp2k_matris",
                            dataset=archive["dataset"], provenance=archive["provenance"])
    run = Run(args.run)
    if name == "run":
        return run.advance(execute=args.execute, reviewed_plan=args.reviewed_plan, results=args.results)
    if name == "plot":
        if args.action in ("diagnostics", "phonon-reference"):
            from . import strategy_diagnostics

            if args.action == "phonon-reference":
                return strategy_diagnostics.phonon_reference(run, args.output, branch=args.branch)
            return strategy_diagnostics.plot(run, args.output, kind=args.kind, reference=args.reference,
                                             results=args.results, atom_ids=args.atom_ids, execute=args.execute)
        if args.action == "forces":
            return run.plot_forces(args.dataset, args.output, execute=args.execute,
                                   evaluation_root=args.evaluation_root)
        return run.plot_pca(args.output, layer=getattr(args, "layer", None))
    if name == "plan":
        if args.action == "budget":
            return run.draft_plan(args.budget, args.output, note=args.note)
        return run.propose() if args.action == "propose" else run.freeze(args.file)
    if name == "label":
        return run.prepare_labels() if args.action == "prepare" else run.collect(args.results)
    if name == "training-plan":
        return run.training_plan()
    if name == "training-estimate":
        return run.estimate_training(args.epochs, profiles=args.profiles)
    if name == "validate":
        return run.validate(args.evaluation_root, execute=args.execute)
    if name == "diagnose":
        return run.diagnose(execute=args.execute)
    if name in ("train", "sample", "select"):
        return getattr(run, name)(execute=args.execute)
    return getattr(run, name)()


def _resolve_task(argv: list[str], cli: argparse.ArgumentParser) -> list[str]:
    index = 0
    while index < len(argv):
        if argv[index] in ("--json", "--text") or argv[index].startswith("--format="):
            index += 1
        elif argv[index] == "--format" and index + 1 < len(argv):
            index += 2
        else:
            break
    if index == len(argv) or argv[index] not in ("-task", "--task"):
        return argv
    if index + 1 == len(argv):
        cli.error("a task number is required")
    try:
        return [*argv[:index], *task_arguments(argv[index + 1], argv[index + 2:])]
    except ValueError as error:
        cli.error(str(error))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        if sys.stdin.isatty():
            return menu()
        print_tasks()
        return 0
    cli = parser()
    args = cli.parse_args(_resolve_task(argv, cli))
    if args.command == "tasks":
        print_tasks()
        return 0
    if args.command == "menu":
        return menu()
    try:
        result = dispatch(args)
        output = getattr(args, "output_format", "auto")
        if output == "text" or (output == "auto" and sys.stdout.isatty()):
            if args.command in ("status", "run"):
                result = Run(args.run).summary() | result
            print(render(args, result))
        else:
            print(canonical(result).decode(), end="")
    except (ValueError, OSError, ImportError, KeyError, TypeError, AttributeError) as error:
        print(f"mlip-tune: {explain_error(args, error)}", file=sys.stderr)
        return 2
    if args.command == "mlmd" and result.get("status") == "stopped":
        return 3
    if args.command == "validate-irradiation" and not result["irradiation_validated"]:
        return 3
    if args.command == "check" and not result["passed"]:
        return 2
    return 3 if result.get("pending") else 0


if __name__ == "__main__":
    sys.exit(main())
