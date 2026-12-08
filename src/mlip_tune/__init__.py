"""Public Python API for preparing, running, and consuming MLIPTune projects."""
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypedDict

from matris_workflow import Run
from matris_workflow._version import __version__
from matris_workflow.backends import Backend, available_backends as _available_backends
from matris_workflow.environment import doctor
from matris_workflow.errors import (
    ConfigError, GateNotPassedError, IntegrityError, MLIPTuneError, StageOrderError,
)
from matris_workflow.example import make_example as _make_example
from matris_workflow.hpc import write_script as _write_script
from matris_workflow.oracles import ORACLES as _ORACLES
from matris_workflow.prepare import import_project as _import_project
from matris_workflow.preflight import check_config
from matris_workflow.recipes import RECIPES as _RECIPES

__all__ = [
    "__version__", "Run", "make_example", "prepare_project", "doctor", "check_config",
    "write_scheduler_script", "available_backends", "available_oracles", "available_recipes",
    "MLIPTuneError", "ConfigError", "StageOrderError", "IntegrityError", "GateNotPassedError",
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
    backend: str | None = None, head: str | None = None, cp2k_assets: str | Path | None = None,
    reference_protocol: str | Path | None = None, oracle: str = "cp2k",
    vasp_potcar: str | Path | None = None, valence: Mapping[str, int | float] | None = None,
    budget: int = 8, force_gate: float = .15, pair_gate: float = .15,
    sealed_evaluation: bool = False, evaluation_manifest: str | Path | None = None,
) -> _PreparedProject:
    """Import periodic EXTXYZ splits and return paths and pending requirements.

    Use sealed_evaluation to keep independent labels external. With no weights,
    the prepared project uses the synthetic replay backend.
    """
    try:
        return _import_project(
            output, trajectories, development=development, evaluation=evaluation, labels=labels,
            weights=weights, backend=backend, head=head, cp2k_assets=cp2k_assets,
            reference_protocol=reference_protocol, oracle=oracle, vasp_potcar=vasp_potcar,
            valence=valence, budget=budget, force_gate=force_gate, pair_gate=pair_gate,
            sealed_evaluation=sealed_evaluation, evaluation_manifest=evaluation_manifest,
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
