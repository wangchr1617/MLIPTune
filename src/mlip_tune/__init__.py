"""Public Python API for preparing, running, and consuming MLIPTune projects."""
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypedDict

from matris_workflow import Run
from matris_workflow._version import __version__
from matris_workflow.backends import Backend, available_backends as _available_backends
from matris_workflow.environment import doctor
from matris_workflow.feedback import quarantine_feedback
from matris_workflow.export import export_lammps, export_model
from matris_workflow.irradiation import irradiation_scope, scan_dimers, validate_irradiation
from matris_workflow.errors import (
    ConfigError, GateNotPassedError, IntegrityError, MLIPTuneError, StageOrderError,
)
from matris_workflow.example import make_example as _make_example
from matris_workflow.hpc import write_script as _write_script
from matris_workflow.oracles import ORACLES as _ORACLES
from matris_workflow.prepare import import_project as _import_project
from matris_workflow.preflight import check_config
from matris_workflow.recipes import RECIPES as _RECIPES
from matris_workflow.run_archive import archive_run, restore_run
from matris_workflow.legacy_run import inspect_legacy_run, migrate_legacy_run
from matris_workflow.splits import grouped_split
from matris_workflow.md_protocol import check_mlmd
from matris_workflow.mlmd import run_mlmd
from matris_workflow.trust import TrustPolicy

__all__ = [
    "__version__", "Run", "archive_run", "restore_run", "export_lammps", "export_model", "check_mlmd", "run_mlmd", "grouped_split",
    "inspect_legacy_run", "migrate_legacy_run", "TrustPolicy",
    "make_example", "prepare_project", "doctor", "check_config",
    "write_scheduler_script", "available_backends", "available_oracles", "available_recipes",
    "quarantine_feedback", "irradiation_scope", "scan_dimers", "validate_irradiation",
    "MLIPTuneError", "ConfigError", "StageOrderError",
    "IntegrityError", "GateNotPassedError",
]


class _PreparedProject(TypedDict):
    config: str
    inventory: str
    manifest: str
    requires: list[str]


def make_example(root: str | Path, *, recipe: str | None = None) -> Path:
    """Generate a synthetic replay project and return its TOML configuration path."""
    try:
        return _make_example(root, recipe=recipe)
    except (OSError, ValueError) as error:
        raise ConfigError(f"Cannot create example at {root}: {error}") from error


def prepare_project(
    output: str | Path, trajectories: Sequence[str | Path], *,
    development: Sequence[str | Path] = (), evaluation: Sequence[str | Path] = (),
    labels: str | Path | None = None, weights: str | Path | None = None,
    backend: str | None = None, head: str | None = None, modal: str | None = None, cp2k_assets: str | Path | None = None,
    reference_protocol: str | Path | None = None, oracle: str = "cp2k",
    vasp_potcar: str | Path | None = None, valence: Mapping[str, int | float] | None = None,
    budget: int = 8, force_gate: float = .15, pair_gate: float = .15,
    sealed_evaluation: bool = False, evaluation_manifest: str | Path | None = None,
    device: str = "cpu", profiles: Sequence[str] | None = None, epochs: int | None = None,
    batch_size: int | None = None, energy_weight: float | None = None,
    stress_weight: float | None = None, stress_gate: float | None = None,
    sampling: Mapping[str, int | float | str] | None = None, velocity_seed: int | None = None,
    ensemble_seeds: Sequence[int] | None = None, ensemble_bootstrap: bool | None = None,
    committee_top_fraction: float | None = None,
) -> _PreparedProject:
    """Import periodic EXTXYZ splits and return paths and pending requirements.

    Use sealed_evaluation to keep independent labels external. With no weights,
    the prepared project uses the synthetic replay backend. By default the
    input contains stored windows. For iterative_md supply one seed per file.
    """
    try:
        return _import_project(
            output, trajectories, development=development, evaluation=evaluation, labels=labels,
            weights=weights, backend=backend, head=head, modal=modal, cp2k_assets=cp2k_assets,
            reference_protocol=reference_protocol, oracle=oracle, vasp_potcar=vasp_potcar,
            valence=valence, budget=budget, force_gate=force_gate, pair_gate=pair_gate,
            sealed_evaluation=sealed_evaluation, evaluation_manifest=evaluation_manifest,
            device=device, profiles=profiles, epochs=epochs, batch_size=batch_size,
            energy_weight=energy_weight, stress_weight=stress_weight, stress_gate=stress_gate,
            sampling=sampling, velocity_seed=velocity_seed,
            ensemble_seeds=ensemble_seeds, ensemble_bootstrap=ensemble_bootstrap,
            committee_top_fraction=committee_top_fraction,
        )
    except MLIPTuneError:
        raise
    except KeyError as error:
        raise ConfigError(f"Cannot prepare project at {output}: required field {error.args[0]!r} "
                          "is missing from a reference label or protocol. Check the supplied JSON files.") from error
    except (OSError, ValueError, TypeError) as error:
        raise ConfigError(f"Cannot prepare project at {output}: {error}") from error


def write_scheduler_script(
    bundle: str | Path, scheduler: str, output: str | Path, *,
    job_name: str = "mliptune-labels", walltime: str = "01:00:00", cpus: int = 1,
    executable: str | Path | None = None, results: str | Path = "labels",
) -> Path:
    """Write a PBS, Torque, or Slurm array script for a frozen real label pack."""
    try:
        return _write_script(bundle, scheduler, output, job_name=job_name, walltime=walltime,
                             cpus=cpus, executable=executable, results=results)
    except MLIPTuneError:
        raise
    except (OSError, ValueError) as error:
        raise ConfigError(f"Cannot write scheduler script {output}: {error}") from error


def available_backends() -> dict[str, Backend]:
    """Return the supported real backend names and capability records."""
    return _available_backends()


def available_oracles() -> tuple[str, ...]:
    """Return the names of the supported reference calculators."""
    return tuple(_ORACLES)


def available_recipes() -> tuple[str, ...]:
    """Return the names of the built-in workflow recipes."""
    return tuple(_RECIPES)
