"""Conservative MatRIS inference and frozen-geometry fine-tuning."""
from contextlib import redirect_stdout
import sys

import numpy as np
from ase.units import GPa

from ..manifest import require
from ..trust import verified_path


def calculator(checkpoint, settings):
    with verified_path(checkpoint) as checkpoint, redirect_stdout(sys.stderr):
        from matris.applications.base import MatRISCalculator

        calc = MatRISCalculator(str(checkpoint), task=settings.get("task", "ef"),
                                device=settings["device"], mode="torch",
                                activation_checkpoint=False, tf32=False)
    require(calc.model.force_stress_head.is_conservation, "Expected conservative MatRIS model")
    return calc


def trainable_parameters(model, profile):
    from ..training import PROFILES

    model.eval().requires_grad_(profile == "full")
    if profile != "full":
        model.readout_norm.requires_grad_(True)
        model.energy_head.requires_grad_(True)
        depth = PROFILES[profile]
        require(depth <= len(model.interaction_block), f"Model has too few blocks for {profile}")
        if depth:
            for block in model.interaction_block[-depth:]:
                block.requires_grad_(True)
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    require(named, f"No trainable parameters for {profile}")
    return named


def fit(frames, pairs, checkpoint, settings, plan, profile, outputs, *, make_calculator=None):
    import torch
    from pymatgen.io.ase import AseAtomsAdaptor

    from ..training import clone_graph_tensors, graph_lookup, optimize

    device = settings["device"]
    torch.manual_seed(plan["seed"])
    model = (make_calculator or calculator)(checkpoint, settings).model
    named = trainable_parameters(model, profile)
    use_cache = plan.get("graph_cache", True)
    activation_checkpoint = plan.get("memory_mode") == "checkpoint"

    def build_graph(atoms):
        padded = atoms.copy()
        cell = padded.cell.copy()
        span = (np.abs(padded.positions).max() + 1) * max(5, model.config["num_layers"])
        cell[~padded.pbc] = 0
        cell = cell.complete()
        cell[~padded.pbc] *= span * model.config["pairwise_cutoff"]
        padded.set_cell(cell, scale_atoms=False)
        graph = model.graph_converter(
            AseAtomsAdaptor.get_structure(padded), atomic_numbers=padded.numbers,
            frac_coords=padded.get_scaled_positions(wrap=False), lattice_matrix=padded.cell.array,
            cart_coords=padded.positions, mode="torch",
        )
        return graph if use_cache else graph.to(device)

    def clone_graph(graph):
        if torch.is_tensor(graph):
            return clone_graph_tensors(graph, device)
        return type(graph).from_dict(clone_graph_tensors(graph.to_dict(), device))

    lookup = graph_lookup(build_graph, clone_graph, use_cache)

    def evaluate(atoms, task):
        graph = lookup(atoms)
        result = model([graph], task=task, is_training=True, mode="torch",
                       activation_checkpoint=activation_checkpoint, tf32=False)
        energy = result["e"][0]
        if model.is_intensive:
            energy = energy * result["atoms_per_graph"][0]
        if task == "efs":
            stress = result["s"][0]
            stress = (stress + stress.T) * (.5 * GPa)
            voigt = stress[(0, 1, 2, 1, 0, 0), (0, 1, 2, 2, 2, 1)]
            return energy, result["f"][0], voigt
        return energy, result["f"][0] if task == "ef" else None

    def save_checkpoint(path):
        torch.save({"config": model.config, "state_dict": model.state_dict()}, path)

    from torch.utils.checkpoint import CheckpointError

    try:
        return optimize(frames, pairs, plan, outputs, named, evaluate, save_checkpoint, device)
    except (CheckpointError, NotImplementedError) as error:
        if not activation_checkpoint:
            raise
        task = "efs" if plan.get("stress_weight") else "ef"
        raise ValueError(f"MatRIS activation checkpointing does not support this {task} training calculation: "
                         f"{error}") from error


