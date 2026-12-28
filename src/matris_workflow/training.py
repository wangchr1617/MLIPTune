"""Training schedules, shared losses, and runtime dispatch."""
from contextlib import nullcontext
from json import dumps
from math import ceil
from time import perf_counter

import numpy as np
from ase.data import atomic_numbers

from .backends import get_backend, validate_task
from .backends.matris import trainable_parameters as trainable_parameters
from .example import predict as replay_predict
from .manifest import require
from .training_resources import PeakRSS


def calculator(weight, device):
    """Compatibility entry point for the MatRIS ASE calculator."""
    return get_backend("matris").load().calculator(weight, {"device": device})


def build_calculator(backend, checkpoint, settings):
    spec = get_backend(backend)
    validate_task(spec, settings)
    return spec.load().calculator(checkpoint, settings)


def fit_matris(frames, pairs, checkpoint, settings, plan, profile, outputs):
    """Compatibility entry point for the conservative MatRIS optimizer."""
    def make_calculator(path, model_settings):
        return calculator(path, model_settings["device"])

    return get_backend("matris").load().fit(frames, pairs, checkpoint, settings, plan, profile, outputs,
                                          make_calculator=make_calculator)


def fit_backend(backend, frames, pairs, checkpoint, settings, plan, profile, outputs):
    fit = fit_matris if backend == "matris" else get_backend(backend).load().fit
    return fit(frames, pairs, checkpoint, settings, plan, profile, outputs)


def predictor(mode, model, checkpoint, *, stress=False):
    if stress:
        require(mode != "replay" and get_backend(mode).supports_stress,
                f"Stress prediction is unavailable for {mode}")
        model = dict(model, task="efs")
    if mode == "replay":
        return lambda atoms: replay_predict(atoms, checkpoint["coefficient"])
    calc = build_calculator(mode, checkpoint, model)

    def predict(atoms):
        if stress:
            require(atoms.pbc.all() and atoms.cell.volume > 0.,
                    "Stress requires a three-dimensional periodic cell")
        atoms = atoms.copy()
        atoms.calc = calc
        energy = atoms.get_potential_energy()
        forces = atoms.get_forces(apply_constraint=False)
        if not stress:
            return energy, forces
        voigt = atoms.get_stress(voigt=True, apply_constraint=False)
        require(voigt.shape == (6,) and np.isfinite(voigt).all(), "Invalid predicted stress")
        return energy, forces, voigt

    return predict


def fit_replay(frames, pairs):
    reference, basis = [], []
    energies = {}
    for key, (atoms, label) in frames.items():
        energy, force = replay_predict(atoms, 1.0)
        reference.extend(np.ravel(label["forces"]))
        basis.extend(force.ravel())
        energies[key] = energy, label["energy"]
    for pair in pairs:
        left, right = energies[pair["anchor"]], energies[pair["target"]]
        basis.append(right[0] - left[0])
        reference.append(right[1] - left[1])
    denominator = np.dot(basis, basis)
    require(denominator > 0, "Synthetic training is degenerate")
    return {"coefficient": float(np.dot(basis, reference) / denominator)}


PROFILES = {"readout": 0, "last_block": 1, "last_two_blocks": 2, "full": None}


STRATEGIES = ("replay", "target_only", "l2_sp", "multihead_replay")


MEMORY_MODES = ("gpu", "checkpoint", "cpu_offload")


def saved_tensor_context(device, memory_mode):
    """Select the saved-tensor policy used by CUDA training and gradient audits."""
    require(memory_mode in MEMORY_MODES, "Unknown training.memory_mode")
    if str(device).split(":")[0] == "cuda" and memory_mode == "cpu_offload":
        from torch.autograd.graph import save_on_cpu

        return save_on_cpu(pin_memory=True)
    return nullcontext()


def validate_memory_device(memory_mode, device):
    if memory_mode == "gpu":
        require(str(device).split(":")[0] == "cuda", 'training.memory_mode = "gpu" requires a CUDA device')


def loss_options(mode, settings, gates, *, energy_weight, pair_weight, stress_weight):
    memory_mode = settings.get("memory_mode", "cpu_offload")
    require(memory_mode in MEMORY_MODES, "Unknown training.memory_mode")
    require(memory_mode != "checkpoint" or mode == "matris",
            "Activation checkpoint memory mode requires the MatRIS backend")
    normalization = settings.get("loss_normalization", "none")
    require(normalization in ("none", "gates"), "Unknown training.loss_normalization")
    kind = settings.get("loss_type", "mse")
    require(kind in ("mse", "huber"), "Unknown training.loss_type")
    delta = settings.get("huber_delta", 1.)
    require(type(delta) in (int, float) and np.isfinite(delta) and delta > 0.,
            "training.huber_delta must be finite and positive")
    active = {"force": "force_eV_A"}
    active.update({key: gate for key, gate, weight in (
        ("energy", "energy_eV_per_atom", energy_weight),
        ("pair", "pair_eV", pair_weight),
        ("stress", "stress_eV_A3", stress_weight),
    ) if weight})
    scales = dict.fromkeys(active, 1.)
    if normalization == "gates":
        for term, name in active.items():
            value = (gates or {}).get(name)
            require(type(value) in (int, float) and np.isfinite(value) and value > 0.,
                    f"training.loss_normalization requires a positive gates.{name}")
            scales[term] = value
    return {"memory_mode": memory_mode, "loss_normalization": normalization, "loss_type": kind,
            "huber_delta": delta, "loss_scales": scales}


def options(mode, settings, *, gates=None):
    stress_weight = settings.get("stress_weight", 0.)
    require(type(stress_weight) in (int, float) and np.isfinite(stress_weight) and stress_weight >= 0,
            "training.stress_weight must be finite and nonnegative")
    require(stress_weight == 0. or (mode != "replay" and get_backend(mode).supports_stress),
            f"Stress training is unavailable for {mode}")
    strategy = settings.get("strategy", "replay")
    require(strategy in STRATEGIES, f"Unknown training strategy: {strategy!r}")
    strength = float(settings.get("l2_strength", 0.))
    require(np.isfinite(strength) and (strength > 0 if strategy == "l2_sp" else strength == 0),
            "Set a positive l2_strength for l2_sp only")
    reduction = settings.get("l2_reduction", "mean")
    require(reduction in ("mean", "sum"), "training.l2_reduction must be mean or sum")
    require("l2_reduction" not in settings or strategy == "l2_sp",
            "training.l2_reduction requires l2_sp")
    multihead = {}
    if strategy == "multihead_replay":
        require(mode == "mace", "Multihead replay requires a MACE checkpoint with distinct heads")
        head = settings.get("replay_head")
        weight = settings.get("replay_weight", 1.)
        require(isinstance(head, str) and head.strip(), "Set training.replay_head for multihead replay")
        require(type(weight) in (int, float) and np.isfinite(weight) and weight > 0,
                "Replay loss weight must be finite and positive")
        multihead = {"replay_head": head, "replay_weight": weight}
    if mode == "replay":
        require("profiles" not in settings and strategy != "l2_sp",
                "Real training profiles and l2_sp require a model backend")
        require(not {"memory_mode", "loss_normalization", "loss_type", "huber_delta"}.intersection(settings),
                "Memory and loss policies require a real model backend")
        return {"profiles": ["synthetic"], "strategy": strategy}
    backend = get_backend(mode)
    profiles = settings.get("profiles", [backend.default_profile])
    require(isinstance(profiles, list) and profiles
            and all(isinstance(profile, str) and profile in backend.profiles for profile in profiles)
            and len(set(profiles)) == len(profiles), f"Invalid or repeated training profile {profiles!r} for {mode}. "
            f"Choose from: {', '.join(backend.profiles)}")
    seed = settings.get("seed", 867294)
    epochs = settings.get("epochs", 1)
    lr = float(settings.get("lr", 5e-6))
    pair_weight = float(settings.get("pair_weight", .1))
    require(type(seed) is int and 0 <= seed < 2**64 and type(epochs) is int and epochs >= 1
            and np.isfinite([lr, pair_weight]).all() and lr > 0 and pair_weight >= 0,
            "Invalid training seed, epoch count, learning rate or pair weight")
    batch_size = settings.get("batch_size", settings.get("grad_accum_steps", 1))
    alias = settings.get("grad_accum_steps", batch_size)
    require(type(batch_size) is int and type(alias) is int and batch_size == alias and batch_size > 0,
            "Set batch_size or grad_accum_steps to a positive integer; both must agree if supplied")
    lr_schedule = settings.get("lr_schedule", "constant")
    require(lr_schedule in ("constant", "cosine"), "Unknown training.lr_schedule")
    weight_decay = settings.get("weight_decay", 0.)
    energy_weight = settings.get("energy_weight", 0.)
    for key, value in (("weight_decay", weight_decay), ("energy_weight", energy_weight)):
        require(type(value) in (int, float) and np.isfinite(value) and value >= 0,
                f"training.{key} must be finite and nonnegative")
    graph_cache = settings.get("graph_cache", True)
    require(type(graph_cache) is bool, "training.graph_cache must be boolean")
    alignment = settings.get("energy_alignment", "mean")
    require(alignment in ("mean", "e0"), "Unknown training.energy_alignment")
    energy_e0 = settings.get("energy_e0")
    if energy_e0 is not None:
        require(alignment == "e0" and isinstance(energy_e0, dict) and energy_e0
                and all(atomic_numbers.get(symbol, 0) > 0 and type(value) in (int, float)
                        and np.isfinite(value) for symbol, value in energy_e0.items()),
                "training.energy_e0 requires e0 alignment and finite offsets keyed by element symbol")
    losses = loss_options(mode, settings, gates, energy_weight=energy_weight, pair_weight=pair_weight,
                          stress_weight=stress_weight)
    return {"profiles": profiles, "seed": seed, "epochs": epochs, "strategy": strategy, **losses,
            "learning_rate": lr, "pair_weight": pair_weight, "l2_strength": strength,
            "l2_reduction": reduction, **multihead,
            "batch_size": batch_size, "lr_schedule": lr_schedule, "weight_decay": weight_decay,
            "graph_cache": graph_cache, "energy_weight": energy_weight,
            "energy_alignment": alignment, "energy_e0": energy_e0,
            **({"stress_weight": stress_weight} if "stress_weight" in settings else {})}


def assign_heads(target, replay, target_ids, replay_ids, pairs):
    require(target != replay, "Target and replay must use distinct output heads")
    require(target_ids and replay_ids, "Multihead replay requires both target and replay frames")
    require(set(target_ids).isdisjoint(replay_ids), "Target and replay frame IDs must be distinct")
    frames = dict.fromkeys(target_ids, target) | dict.fromkeys(replay_ids, replay)
    pair_counts = {target: 0, replay: 0}
    for pair in pairs:
        left, right = frames.get(pair["anchor"]), frames.get(pair["target"])
        require(left is not None and left == right, "Every energy pair must stay within one model head")
        pair_counts[left] += 1
    return {"frames": frames, "energy_pairs": pair_counts,
            "force_frames": {target: len(target_ids), replay: len(replay_ids)}}


def plan(mode, frame_ids, pairs, settings, *, include_schedule=True, gates=None):
    report = dict(options(mode, settings, gates=gates), mode=mode, backend=mode,
                  frames=len(frame_ids), energy_pairs=len(pairs))
    if mode == "replay":
        return dict(report, method="closed_form_replay", updates_per_profile=0,
                    total_updates=0, schedule=[])

    pair_count = len(pairs) if report["pair_weight"] else 0
    batch_size = report["batch_size"]
    updates = (ceil(len(frame_ids) / batch_size) + ceil(pair_count / batch_size)) * report["epochs"]
    report.update(method="adam", updates_per_profile=updates,
                  total_updates=updates * len(report["profiles"]),
                  loss_diagnostics={
                      "terms": [*report["loss_scales"], *(["l2_sp"] if report["l2_strength"] else [])],
                      "epoch_history_fields": ["weighted_loss", "weighted_loss_fraction"],
                      "basis": "mean contribution per optimizer update",
                  })
    if not include_schedule:
        return report
    rng = np.random.default_rng(report["seed"])
    schedule = [
        {"force_order": [frame_ids[i] for i in rng.permutation(len(frame_ids))],
         "pair_order": rng.permutation(pair_count).tolist()}
        for _ in range(report["epochs"])
    ]
    return dict(report, schedule=schedule)


def worst_normalized_error(score, gates):
    if not score["points"]:
        return None
    pair_error = max((abs(pair["error"]) for pair in score["pairs"]), default=0.) / gates["pair_eV"]
    force_error = max(max(p["force_mae"], p["core_mae"]) for p in score["points"]) / gates["force_eV_A"]
    radial_error = 0.
    if "directional_eV_A" in gates:
        radial_error = max((abs(r["error"]) for p in score["points"]
                            for r in p["radial"].values()), default=0.) / gates["directional_eV_A"]
    stress_error = 0.
    if "stress_eV_A3" in gates:
        stress_error = max((p["stress_mae"] for p in score["points"] if "stress_mae" in p),
                           default=0.) / gates["stress_eV_A3"]
    return max(pair_error, force_error, radial_error, stress_error)


def select_candidate(scored):
    def rank(candidate):
        error = candidate["worst_normalized_error"]
        return not candidate["admitted"], float("inf") if error is None else error
    return min(scored, key=rank)


def graph_lookup(build, clone, enabled):
    """Cache immutable input graphs for the lifetime of a fit."""
    if not enabled:
        return build
    cache = {}

    def lookup(atoms, *variant):
        key = (id(atoms), *variant)
        if key not in cache:
            cache[key] = (atoms, build(atoms, *variant))
        return clone(cache[key][1])

    return lookup


def clone_graph_tensors(graph, device):
    """Create fresh leaves for a forward pass without changing input grad flags."""
    import torch

    def clone(value):
        if not torch.is_tensor(value):
            return value
        return value.detach().to(device, copy=True).requires_grad_(value.requires_grad)

    if torch.is_tensor(graph):
        return clone(graph)
    return {key: clone(value) for key, value in graph.items()}


def aligned_energy_targets(frames, predict, head_by_frame, method, explicit_e0):
    """Align labels once to the input checkpoint in eV per atom using only training data."""
    import torch

    grouped = {}
    for key, (_, label) in frames.items():
        head = head_by_frame[key] if head_by_frame is not None else "default"
        grouped.setdefault(head, []).append(key)
    offsets, targets = {}, {}

    for head, keys in grouped.items():
        # An offset is meaningful only within a consistent reference energy convention.
        provenance = {(frames[key][1].get("energy_quantity"),
                       dumps(frames[key][1].get("replay_source"), sort_keys=True))
                      for key in keys}
        require(len(provenance) == 1, f"Energy alignment requires one reference source per head: {head}")
        atoms = [frames[key][0] for key in keys]
        reference = np.array([frames[key][1]["energy"] / len(a) for key, a in zip(keys, atoms, strict=True)])
        if explicit_e0 is None:
            with torch.no_grad():
                baseline = np.array([predict(key, "e")[0].item() / len(a)
                                     for key, a in zip(keys, atoms, strict=True)])
            require(np.isfinite(baseline).all(), f"Nonfinite input checkpoint energy for head: {head}")
            residual = baseline - reference
        if method == "mean":
            shift = float(residual.mean())
            offsets[head] = {"eV_per_atom": shift}
        else:
            elements = sorted({symbol for a in atoms for symbol in a.get_chemical_symbols()})
            fractions = np.array([[a.symbols.count(symbol) / len(a) for symbol in elements] for a in atoms])
            if explicit_e0 is None:
                values, _, rank, _ = np.linalg.lstsq(fractions, residual, rcond=None)
                offsets[head] = {"rank": int(rank)}
            else:
                require(explicit_e0.keys() >= set(elements),
                        f"training.energy_e0 is missing elements for head: {head}")
                values = np.array([explicit_e0[symbol] for symbol in elements])
                offsets[head] = {}
            shift = fractions @ values
            offsets[head]["e0"] = dict(zip(elements, values.tolist(), strict=True))
        targets.update(zip(keys, (reference + shift).tolist(), strict=True))

    return targets, {"method": method, "offsets": offsets}


def optimize(frames, pairs, plan, outputs, named, evaluate, save_checkpoint, device):
    import torch

    memory_mode = plan.get("memory_mode", "cpu_offload")
    validate_memory_device(memory_mode, device)
    cuda = torch.device(device).type == "cuda"
    loss_type = plan.get("loss_type", "mse")
    legacy_loss = loss_type == "mse" and plan.get("loss_normalization", "none") == "none"
    scales = plan.get("loss_scales", {})

    parameters = [parameter for _, parameter in named]
    head_by_frame = plan.get("head_assignment", {}).get("frames")
    replay_head = plan.get("replay_head")
    replay_weight = plan.get("replay_weight", 1.)

    def predict(key, task):
        atoms = frames[key][0]
        if head_by_frame is not None:
            return evaluate(atoms, task, head_by_frame[key])
        return evaluate(atoms, task)

    def loss_weight(key):
        return replay_weight if head_by_frame is not None and head_by_frame[key] == replay_head else 1.

    optimizer = torch.optim.Adam(parameters, lr=plan["learning_rate"], weight_decay=plan.get("weight_decay", 0.))
    scheduler = None
    if plan.get("lr_schedule") == "cosine" and plan["updates_per_profile"]:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=plan["updates_per_profile"])
    strength = plan.get("l2_strength", 0.)
    initial = [p.detach().clone() for p in parameters] if strength else []
    count = sum(p.numel() for p in parameters)
    reduction = plan.get("l2_reduction", "mean")
    divisor = count if reduction == "mean" else 1
    batch_size = plan.get("batch_size", 1)
    energy_weight = plan.get("energy_weight", 0.)
    stress_weight = plan.get("stress_weight", 0.)
    stress_targets = {}
    if stress_weight:
        for key, (atoms, label) in frames.items():
            voigt = np.asarray(label.get("stress"))
            require(atoms.pbc.all() and atoms.cell.volume > 0.,
                    f"Stress training requires a three-dimensional periodic cell: {key}")
            require(label.get("stress_unit") == "eV/angstrom^3" and voigt.shape == (6,)
                    and voigt.dtype.kind in "iuf" and np.isfinite(voigt).all(),
                    f"Missing or invalid ASE Voigt stress label: {key}")
            stress_targets[key] = voigt
    targets, alignment = {}, None
    if energy_weight:
        targets, alignment = aligned_energy_targets(frames, predict, head_by_frame,
                                                    plan["energy_alignment"], plan.get("energy_e0"))

    def deviation(term, residual):
        scale = scales.get(term, 1.)
        if scale != 1.:
            residual = residual / scale
        if loss_type == "huber":
            return torch.nn.functional.huber_loss(residual, torch.zeros_like(residual), delta=plan["huber_delta"])
        return residual.square().mean()

    def frame_losses(key):
        atoms, label = frames[key]
        energy, force, *stress = predict(key, "efs" if stress_weight else "ef")
        weight = loss_weight(key)
        loss = weight * deviation("force", force - force.new_tensor(label["forces"]))
        energy_loss = stress_loss = None
        if energy_weight:
            energy_loss = weight * energy_weight * deviation("energy", energy / len(atoms) - targets[key])
        if stress_weight:
            prediction, = stress
            stress_loss = weight * stress_weight * deviation("stress", prediction - prediction.new_tensor(stress_targets[key]))
        return loss, energy_loss, stress_loss

    def pair_losses(index):
        pair = pairs[index]
        left, right = pair["anchor"], pair["target"]
        energy_a, _ = predict(left, "e")
        energy_b, _ = predict(right, "e")
        target = frames[right][1]["energy"] - frames[left][1]["energy"]
        loss = loss_weight(left) * plan["pair_weight"] * deviation("pair", energy_b - energy_a - target)
        return loss, None, None

    def train_batches(order, make_losses):
        updates = 0
        sum_per_sample = np.zeros(3)
        sum_per_update = np.zeros(3)
        regularization_sum = 0.
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            for index, item in enumerate(batch, 1):
                with saved_tensor_context(device, memory_mode):
                    loss, energy_loss, stress_loss = make_losses(item)
                    combined = loss if energy_loss is None else loss + energy_loss
                    if stress_loss is not None:
                        combined = combined + stress_loss
                    if len(batch) > 1:
                        combined = combined / len(batch)
                    regularizer = None
                    if initial and index == len(batch):
                        regularizer = strength * sum((p - p0).square().sum()
                                                     for p, p0 in zip(parameters, initial, strict=True)) / divisor
                        combined = combined + regularizer
                    require(bool(torch.isfinite(combined).detach()), "Training loss is nonfinite")
                    combined.backward()
                    terms = np.array([value.detach().item() if value is not None else 0.
                                      for value in (loss, energy_loss, stress_loss)])
                    sum_per_sample += terms
                    sum_per_update += terms / len(batch)
                    if regularizer is not None:
                        regularization_sum += regularizer.detach().item()
            torch.nn.utils.clip_grad_norm_(parameters, 10, error_if_nonfinite=True)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            updates += 1
        means = (sum_per_sample / len(order)).tolist() if order else (None, None, None)
        return updates, means, sum_per_update, regularization_sum

    history = []
    for number, (epoch, output) in enumerate(zip(plan["schedule"], outputs, strict=True), 1):
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        with PeakRSS.create() as memory:
            started = perf_counter()
            force_updates, force_means, force_sums, force_regularizer = train_batches(epoch["force_order"], frame_losses)
            pair_updates, pair_means, pair_sums, pair_regularizer = train_batches(epoch["pair_order"], pair_losses)
            if cuda:
                torch.cuda.synchronize(device)
            seconds = perf_counter() - started
        updates = force_updates + pair_updates
        totals = dict(zip(("force", "energy", "stress", "pair", "l2_sp"),
                          (*force_sums.tolist(), float(pair_sums[0]), force_regularizer + pair_regularizer),
                          strict=True))
        total_loss = sum(totals.values())
        row = {
            "epoch": number, "force_updates": force_updates, "pair_updates": pair_updates,
            "weighted_loss": {key: value / updates if updates else None for key, value in totals.items()},
            "weighted_loss_fraction": {key: value / total_loss if total_loss else None
                                       for key, value in totals.items()},
            "epoch_training_seconds": seconds,
            "optimizer_seconds_per_step": seconds / updates if updates else None,
            "peak_host_rss_bytes": memory.peak,
            "host_rss_sample_interval_seconds": memory.interval,
        }
        if initial:
            with torch.no_grad():
                squared_shift = sum((p - p0).square().sum() for p, p0 in zip(parameters, initial, strict=True))
                row["parameter_displacement_rms"] = float((squared_shift / count).sqrt())
            row["warnings"] = (["l2_sp_contribution_negligible"]
                               if total_loss and totals["l2_sp"] / total_loss < 1e-4 else [])
        if cuda:
            row.update(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                       peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device))
        if legacy_loss:
            row.update(mean_weighted_force_mse=force_means[0], mean_weighted_pair_mse=pair_means[0])
            if energy_weight:
                row["mean_weighted_energy_per_atom_mse"] = force_means[1]
            if stress_weight:
                row["mean_weighted_stress_mse"] = force_means[2]
        save_checkpoint(output)
        history.append(row)
    receipt = {"trainable_parameters": count, "parameter_names": [name for name, _ in named],
               "epoch_history": history, "memory_mode": memory_mode}
    if initial:
        receipt.update(l2_reduction=reduction, parameter_displacement_rms=history[-1]["parameter_displacement_rms"],
                       warnings=sorted({warning for row in history for warning in row["warnings"]}))
    if alignment is not None:
        receipt["energy_alignment"] = alignment
    return receipt
