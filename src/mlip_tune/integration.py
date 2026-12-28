"""Supported interfaces for third-party tools handling periodic reference calculations.

Keep parsing and identity conventions in MLIPTune. Adapters supply the inputs,
outside trust policy, resource allocation and authorization. These functions
neither run a reference calculation nor grant permission to read model weights.
"""

from matris_workflow.backends import backend_capabilities
from matris_workflow.cp2k import (
    deck as cp2k_deck,
    parse_output as parse_cp2k_output,
    reference_protocol as cp2k_reference_protocol,
)
from matris_workflow.export import export_model
from matris_workflow.parallel import verify_parallel_export
from matris_workflow.manifest import checked_label, geometry, geometry_id, unordered_geometry_id
from matris_workflow.oracles.vasp import parse_output as parse_vasp_output
from matris_workflow.oracles.vasp import reference_protocol as _vasp_protocol
from matris_workflow.recipes import periodic
from matris_workflow.splits import source_groups
from matris_workflow.training import predictor as _predictor
from matris_workflow.transport import analyze_transport, pool_diffusion, unwrap_periodic
from matris_workflow.md_protocol import check_mlmd
from matris_workflow.mlmd import _calculator, run_mlmd
from matris_workflow.md_core import md_windows
from matris_workflow.trust import mace_runtime

__all__ = [
    "checked_label", "geometry", "geometry_id", "unordered_geometry_id", "source_groups",
    "cp2k_reference_protocol", "cp2k_deck", "parse_cp2k_output",
    "vasp_reference_protocol", "parse_vasp_output", "mace_runtime",
    "development_predictions", "backend_capabilities", "export_model", "verify_parallel_export", "check_mlmd", "run_mlmd",
    "analyze_transport", "pool_diffusion", "unwrap_periodic", "checkpoint_calculator", "probe_ensemble",
]


def vasp_reference_protocol(settings):
    """Return the validated periodic VASP protocol used by the VASP oracle."""
    return _vasp_protocol(settings, periodic)


def development_predictions(run, report):
    """Return development frames and a prediction callable for a verified checkpoint.

    Intended for diagnostics by an authorized worker after fitting. Independent
    labels are outside this interface. The usual model trust checks still apply.
    """
    candidate = run._verified_candidate(report)
    frames = run._labeled(run.inventory["development"])
    return frames, _predictor(run.backend, run.config["model"], candidate)


def checkpoint_calculator(model, symbols):
    """Load a native calculator only after checking the independent checkpoint pin."""
    from matris_workflow.backends import validate_model
    from matris_workflow.manifest import require
    from matris_workflow.trust import model_source

    validate_model(model["backend"], model)
    _, pin = model_source(model["weights"], strict=True)
    require(pin == model["sha256"], "Checkpoint does not match the approved bytes")
    return _calculator(model, set(symbols))


def probe_ensemble(atoms, calculator, ensemble, *, stress_checked=False):
    """Ten integration steps for engine qualification. No production fit or persistent approval."""
    from matris_workflow.manifest import require

    require(ensemble in ("nve", "nvt", "npt"), "Unknown probe ensemble")
    require(ensemble != "npt" or stress_checked is True, "Check stress before the NPT probe")
    settings = dict(ensemble=ensemble, steps=10, timestep_fs=.25, temperature_K=300.)
    if ensemble == "npt":
        settings["pressure_GPa"] = 0.
    _, trace = md_windows(atoms, calculator, settings, velocity_seed=42, retain=False)
    require(trace["termination"]["status"] == "completed", "Short dynamics check failed")
    return dict(settings, completed=True)
