"""Conservative MACE energy/force inference and fine-tuning."""
from contextlib import redirect_stdout
import sys

from ..manifest import require


def calculator(checkpoint, settings):
    require(settings.get("task", "ef") == "ef",
            "Stress calculations with MACE are unavailable in MLIPTune")
    import torch
    with redirect_stdout(sys.stderr):
        from mace.calculators import MACECalculator

    # MACE's native model files serialize a module. The frozen input digest
    # verifies identity; the caller must supply a trusted local checkpoint.
    model = torch.load(checkpoint, map_location=settings["device"], weights_only=False)
    require(isinstance(model, torch.nn.Module)
            and all(hasattr(model, name) for name in ("r_max", "atomic_numbers", "readouts", "interactions", "products")),
            "Expected a native MACE energy/force model")
    heads = getattr(model, "heads", ["Default"])
    head = settings.get("head")
    require(head in heads, f"MACE head {head!r} is unavailable. Available heads: {', '.join(heads)}")
    missing = set(settings.get("required_heads", [])) - set(heads)
    require(not missing, f"MACE replay head unavailable: {', '.join(sorted(missing))}")
    return MACECalculator(models=[model], device=settings["device"], head=head)


def fit(frames, pairs, checkpoint, settings, plan, profile, outputs):
    require(not plan.get("stress_weight", 0.), "MACE stress training is unavailable")
    import torch
    with redirect_stdout(sys.stderr):
        from mace import data
        from mace.tools import torch_geometric, torch_tools

    from ..training import PROFILES, clone_graph_tensors, graph_lookup, optimize

    torch.manual_seed(plan["seed"])
    calc = calculator(checkpoint, settings)
    model = calc.models[0]
    if plan.get("strategy") == "multihead_replay":
        require(plan["replay_head"] in calc.available_heads,
                f'MACE replay head {plan["replay_head"]!r} is unavailable in this checkpoint')
    model.eval().requires_grad_(profile == "full")
    if profile != "full":
        model.readouts.requires_grad_(True)
        if hasattr(model, "scale_shift"):
            model.scale_shift.requires_grad_(True)
        depth = PROFILES[profile]
        require(depth <= min(len(model.interactions), len(model.products)),
                f"MACE model has too few blocks for {profile}")
        if depth:
            for block in [*model.interactions[-depth:], *model.products[-depth:]]:
                block.requires_grad_(True)
    named = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    require(named, f"No trainable MACE parameters for {profile}")
    use_cache = plan.get("graph_cache", True)

    def build_graph(atoms, head):
        config = data.config_from_atoms(atoms, key_specification=data.KeySpecification(), head_name=head)
        with torch_tools.default_dtype(calc.default_dtype):
            graph = data.AtomicData.from_config(config, z_table=calc.z_table, cutoff=calc.r_max,
                                               heads=calc.available_heads)
        batch = torch_geometric.Batch.from_data_list([graph])
        return (batch if use_cache else batch.to(calc.device)).to_dict()

    lookup = graph_lookup(build_graph, lambda graph: clone_graph_tensors(graph, calc.device), use_cache)

    def evaluate(atoms, task, head=None):
        batch = lookup(atoms, head or calc.head)
        result = model(batch, training=True, compute_force=task == "ef", compute_stress=False)
        return result["energy"][0], result.get("forces")

    def save_checkpoint(path):
        torch.save(model, path)

    return optimize(frames, pairs, plan, outputs, named, evaluate, save_checkpoint, settings["device"])
