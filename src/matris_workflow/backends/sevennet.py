"""SevenNet 0.13 adapter. Native checkpoints are executable, trusted inputs."""
from contextlib import redirect_stdout
import json
import math
from pathlib import Path
import re
import sys

from ase.data import chemical_symbols

from ..manifest import digest, require
from ..trust import verified_path
from . import get_backend, validate_modal, validate_model

_READOUT = {"reduce_input_to_hidden", "reduce_hidden_to_energy", "readout_FCN"}


_LOCK = "_mliptune_modal"


def modal_binding(mapping, modal, locked=None):
    """Use the native, case-sensitive fidelity map, never the checkpoint's default."""
    if not mapping:
        require(modal is None and locked is None, "Single-fidelity checkpoints have no modal")
        return None
    require(isinstance(mapping, dict) and all(type(i) is int for i in mapping.values())
            and sorted(mapping.values()) == list(range(len(mapping))), "Invalid SevenNet modal map")
    for name in mapping:
        validate_modal("sevennet", name)
    require(isinstance(modal, str) and modal in mapping, f"Choose modal from {sorted(mapping)}")
    require(locked is None or locked == modal, f"Fine-tuned checkpoint is bound to modal {locked!r}")
    return modal


def _load(path, modal=None):
    from sevenn.checkpoint import SevenNetCheckpoint

    require(Path(path).is_file(), "Expected a local SevenNet checkpoint")
    checkpoint = SevenNetCheckpoint(str(path))
    model = checkpoint.build_model()
    modal_binding(model.modal_map, modal, checkpoint.config.get(_LOCK))
    model.set_is_batch_data(False)
    return checkpoint, model


def _metadata(model):
    numbers = list(model.type_map)
    require(numbers and all(type(z) is int and 0 < z < len(chemical_symbols) for z in numbers)
            and list(model.type_map.values()) == list(range(len(numbers))), "Invalid SevenNet element table")
    cutoff = float(model.cutoff)
    require(math.isfinite(cutoff) and cutoff > 0, "Invalid SevenNet cutoff")
    layers = [key for key, _ in model.named_children() if re.fullmatch(r"\d+_convolution", key)]
    require(layers and layers == [f"{i}_convolution" for i in range(len(layers))],
            "Invalid SevenNet interaction sequence")
    dtypes = {str(p.dtype).removeprefix("torch.") for p in model.parameters() if p.is_floating_point()}
    require(dtypes in ({"float32"}, {"float64"}), "Expected a uniform floating point model")
    return {"dtype": dtypes.pop(), "elements": [chemical_symbols[z] for z in numbers],
            "cutoff_A": cutoff, "message_passing_layers": len(layers)}


def inspect_checkpoint(path, *, modal=None):
    """Inspect a private snapshot already authorized by the caller."""
    _, model = _load(path, modal)
    details = _metadata(model)
    if modal is not None:
        details.update(modal=modal, available_modals=sorted(model.modal_map, key=model.modal_map.get))
    return details


def _calculator(model, settings):
    from sevenn.calculator import SevenNetCalculator

    return SevenNetCalculator(model=model, device=settings["device"], modal=settings.get("modal"))


def verified_calculator(checkpoint, settings, **trust):
    validate_model("sevennet", settings)
    with verified_path(checkpoint, **trust) as path, redirect_stdout(sys.stderr):
        _, model = _load(path, settings.get("modal"))
        return _calculator(model, settings), digest(path)


def calculator(checkpoint, settings):
    return verified_calculator(checkpoint, settings)[0]


def ase_stress(pressure):
    """Compression-positive xx yy zz xy yz xz to ASE tensile-positive Voigt, eV/Å³."""
    return -pressure.reshape(6)[[0, 1, 2, 4, 5, 3]]


def trainable_parameters(model, profile, *, modal=None):
    mapping = getattr(model, "modal_map", None)
    modal_binding(mapping, modal)
    profiles = get_backend("sevennet").profiles
    require(profile in profiles, f"Unknown SevenNet profile {profile!r}. Choose from: {', '.join(profiles)}")
    weights = list(model.named_parameters())
    layers = {key.partition(".")[0] for key, _ in weights}
    selected = layers.intersection(_READOUT)
    require(selected, "Missing SevenNet energy readout")
    if profile == "last_interaction":
        blocks = [int(name.split("_")[0]) for name in layers if re.fullmatch(r"\d+_convolution", name)]
        require(blocks, "Missing SevenNet interaction block")
        selected.update(name for name in layers if name.startswith(f"{max(blocks)}_"))
    if profile == "full":
        selected = layers

    # Non-learnable constants such as normalization denominators stay fixed.
    for name, parameter in weights:
        if name.partition(".")[0] not in selected:
            parameter.requires_grad_(False)
    named = [(name, param) for name, param in weights if param.requires_grad and param.numel()]
    count = sum(param.numel() for _, param in named)
    total = sum(param.numel() for _, param in weights)
    require(count > 0, f"No trainable SevenNet parameters for {profile}")
    report = dict(backend="sevennet", profile=profile, trainable_parameters=count, total_parameters=total,
                  trainable_fraction=count / total,
                  trainable_layers=sorted({name.partition(".")[0] for name, _ in named}))
    if mapping:
        conditioned = {name.partition(".")[0] for name, module in model.named_modules()
                       if getattr(module, "num_modalities", 0) > 1}
        active = set(report["trainable_layers"])
        report.update(modal=modal, modal_index=mapping[modal], available_modals=sorted(mapping, key=mapping.get),
                      trainable_modal_layers=sorted(active & conditioned),
                      frozen_modal_layers=sorted(conditioned - active), shared_parameters=True)
    print(json.dumps(report, sort_keys=True), file=sys.stderr, flush=True)
    return named, report


def fit(frames, pairs, checkpoint, settings, plan, profile, outputs):
    """Use the same objective, ordering and committee seeds as the other adapters."""
    from ..training import graph_lookup, optimize

    validate_model("sevennet", settings)
    require(not plan.get("stress_weight") or settings.get("task") == "efs", "Stress loss requires task efs")
    with verified_path(checkpoint) as path, redirect_stdout(sys.stderr):
        import sevenn
        import sevenn._keys as keys
        from sevenn.atom_graph_data import AtomGraphData
        from sevenn.train.dataload import unlabeled_atoms_to_graph
        import torch

        torch.manual_seed(plan["seed"])
        modal = settings.get("modal")
        source, model = _load(path, modal)
        model = model.to(settings["device"]).train()
        named, report = trainable_parameters(model, profile, modal=modal)

    def build(atoms):
        require(set(atoms.numbers).issubset(model.type_map), "SevenNet lacks an input element")
        return AtomGraphData.from_numpy_dict(unlabeled_atoms_to_graph(atoms, model.cutoff, with_shift=False))

    lookup = graph_lookup(build, lambda data: data.clone(), plan.get("graph_cache", True))

    def evaluate(atoms, task):
        graph = lookup(atoms).to(settings["device"])
        if modal is not None:
            graph[keys.DATA_MODALITY] = modal
        # SevenNet derives forces with autograd even in an energy-only alignment pass.
        with torch.enable_grad():
            result = model(graph)
        energy = result[keys.PRED_TOTAL_ENERGY].reshape(())
        forces = result[keys.PRED_FORCE][:len(atoms)]
        if task == "efs":
            require(atoms.pbc.all() and atoms.cell.volume > 0, "Stress requires a periodic volume")
            return energy, forces, ase_stress(result[keys.PRED_STRESS])
        return energy, forces

    def save_checkpoint(path):
        # The state dict is now in the current e3nn layout, even for 2024 weights.
        config = source.config
        config.update(version=sevenn.__version__, device="cpu")
        if modal is not None:
            config[_LOCK] = modal
        config[keys.CUEQUIVARIANCE_CONFIG] = {"use": False}
        config[keys.USE_FLASH_TP] = config[keys.USE_OEQ] = False
        state = {key: tensor.detach().cpu() for key, tensor in model.state_dict().items()}
        torch.save({"config": config, "model_state_dict": state}, path)

    receipt = optimize(frames, pairs, plan, outputs, named, evaluate, save_checkpoint, settings["device"])
    return {**receipt, **report}
