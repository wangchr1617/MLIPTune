"""Supported interfaces for third-party tools handling periodic reference calculations.

Keep parsing and identity conventions in MLIPTune. Adapters supply the inputs,
outside trust policy, resource allocation and authorization. These functions
neither run a reference calculation nor grant permission to read model weights.
"""

from matris_workflow.cp2k import (
    deck as cp2k_deck,
    parse_output as parse_cp2k_output,
    reference_protocol as cp2k_reference_protocol,
)
from matris_workflow.manifest import checked_label, geometry, geometry_id, unordered_geometry_id
from matris_workflow.oracles.vasp import parse_output as parse_vasp_output
from matris_workflow.oracles.vasp import reference_protocol as _vasp_protocol
from matris_workflow.recipes import periodic
from matris_workflow.splits import source_groups
from matris_workflow.training import predictor as _predictor
from matris_workflow.trust import mace_runtime

__all__ = [
    "checked_label", "geometry", "geometry_id", "unordered_geometry_id", "source_groups",
    "cp2k_reference_protocol", "cp2k_deck", "parse_cp2k_output",
    "vasp_reference_protocol", "parse_vasp_output", "mace_runtime",
    "development_predictions",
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
