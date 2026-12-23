"""Conservative MACE energy, force and stress inference and fine-tuning."""
from contextlib import redirect_stdout
import io
import pickle
import sys
from types import SimpleNamespace

from ..manifest import require
from ..trust import mace_runtime, model_source, service_mode


def _single_output(model):
    """A pre-head MACE has one elemental E0 table and a scalar output at every readout."""
    elements = len(getattr(model, "atomic_numbers", ()))
    energies = getattr(getattr(model, "atomic_energies_fn", None), "atomic_energies", None)
    readouts = getattr(model, "readouts", ())
    if (getattr(model, "num_heads", 1) != 1 or not elements or not readouts
            or getattr(energies, "shape", None) not in ((elements,), (1, elements))):
        return False
    scale_shift = getattr(model, "scale_shift", None)
    if scale_shift is not None and any(getattr(getattr(scale_shift, key, None), "shape", None) not in ((), (1,))
                                       for key in ("scale", "shift")):
        return False
    for block in readouts:
        layer = getattr(block, "linear_2", getattr(block, "linear", None))
        if getattr(block, "num_heads", 1) != 1 or getattr(getattr(layer, "irreps_out", None), "dim", None) != 1:
            return False
    return True


def select_head(model, head, *, legacy_ef=False):
    if (legacy_ef and head == "Default" and not hasattr(model, "heads") and not service_mode()
            and _single_output(model)):
        return head
    heads = getattr(model, "heads", None)
    require(isinstance(heads, (list, tuple)) and heads and all(isinstance(h, str) and h.strip() for h in heads)
            and len(set(heads)) == len(heads), "Invalid MACE checkpoint heads")
    if head is None:
        require(len(heads) == 1, "Multiple MACE heads. Specify the exact head explicitly")
        return heads[0]
    require(head in heads, f"MACE head {head!r} is unavailable. Available heads: {', '.join(heads)}")
    return head


class _CPUUnpickler(pickle._Unpickler):
    """Map e3nn's embedded TorchScript archives within this load only."""

    # The C unpickler has no per-instance BUILD hook. Keep the dispatch table
    # private so concurrent loads never see a different torch.jit.load.
    dispatch = pickle._Unpickler.dispatch.copy()

    def load_build(self):
        module, state = self.stack[-2:]
        scripts = state.get("__codegen__") if isinstance(state, dict) else None
        if not isinstance(scripts, dict) or not scripts or not all(
                isinstance(name, str) and isinstance(buf, bytes) for name, buf in scripts.items()):
            return super().load_build()

        from e3nn.util.codegen import CodeGenMixin
        if getattr(type(module), "__setstate__", None) is not CodeGenMixin.__setstate__:
            return super().load_build()

        # e3nn 0.4 saves JIT modules as bytes outside the outer storage map.
        # Restore the normal module state first, then its generated submodules.
        import torch
        self.stack[-1] = dict(state, __codegen__={})
        super().load_build()
        for name, buf in scripts.items():
            setattr(module, name, torch.jit.load(io.BytesIO(buf), map_location="cpu"))
        module.__codegen__ = list(scripts)

    dispatch[pickle.BUILD[0]] = load_build


def _load_cpu(source, device):
    import torch

    reader = SimpleNamespace(__name__=pickle.__name__, Unpickler=_CPUUnpickler, load=pickle.load)
    # PyTorch 2.10 clears this thread-local only after a successful unpickle.
    local = getattr(torch.serialization, "_serialization_tls", None)
    previous = getattr(local, "map_location", None)
    try:
        return torch.load(source, map_location=device, weights_only=False, pickle_module=reader)
    finally:
        if hasattr(local, "map_location"):
            local.map_location = previous


def load_native(source, device, head=None, *, legacy_ef=False):
    import torch
    if str(device).split(":")[0] == "cpu":
        model = _load_cpu(source, device)
    else:
        model = torch.load(source, map_location=device, weights_only=False)
    require(isinstance(model, torch.nn.Module)
            and all(hasattr(model, name) for name in ("r_max", "atomic_numbers", "readouts", "interactions", "products")),
            "Expected a native MACE energy/force model")
    selected = select_head(model, head, legacy_ef=legacy_ef)
    return model, selected


def calculator(checkpoint, settings):
    return verified_calculator(checkpoint, settings)[0]


def verified_calculator(checkpoint, settings, **trust):
    source, ident = model_source(checkpoint, **trust)
    with mace_runtime(), redirect_stdout(sys.stderr):
        from mace.calculators import MACECalculator

        legacy_ef = not trust and settings.get("task", "ef") == "ef" and not settings.get("required_heads")
        model, head = load_native(source, settings["device"], settings.get("head"), legacy_ef=legacy_ef)
        missing = set(settings.get("required_heads", [])) - set(getattr(model, "heads", [head]))
        require(not missing, f"MACE replay head unavailable: {', '.join(sorted(missing))}")
        return MACECalculator(models=[model], device=settings["device"], head=head), ident


def fit(frames, pairs, checkpoint, settings, plan, profile, outputs):
    import torch
    with mace_runtime(), redirect_stdout(sys.stderr):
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
        stress = task == "efs"
        if stress:
            require(atoms.pbc.all() and atoms.cell.volume > 0., "Stress requires a three-dimensional periodic cell")
        batch = lookup(atoms, calc.head if head is None else select_head(model, head))
        with torch_tools.default_dtype(calc.default_dtype):
            result = model(batch, training=True, compute_force=task in ("ef", "efs"), compute_stress=stress)
        energy = result["energy"][0]
        if stress:
            # MACE reports dE/d(strain)/V in eV/Å³ (ASE tensile-positive), not a virial.
            tensor = result.get("stress")
            require(tensor is not None and tensor.shape == (1, 3, 3), "Missing MACE stress tensor")
            sigma = .5 * (tensor[0] + tensor[0].T)
            voigt = sigma[(0, 1, 2, 1, 0, 0), (0, 1, 2, 2, 2, 1)]
            return energy, result["forces"], voigt
        return energy, result.get("forces")

    def save_checkpoint(path):
        torch.save(model, path)

    return optimize(frames, pairs, plan, outputs, named, evaluate, save_checkpoint, settings["device"])
