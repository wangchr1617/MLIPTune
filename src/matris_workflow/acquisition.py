"""Configuration and force-disagreement scoring for acquisition."""
from collections import Counter
from hashlib import sha256
from math import ceil
from statistics import median

import numpy as np
from ase.data import atomic_numbers

from .backends import get_backend, validate_model
from .manifest import canonical, require


def ensemble_seeds(config, backend):
    training = config.get("training", {})
    seeds = training.get("ensemble_seeds")
    bootstrap = training.get("ensemble_bootstrap", False)
    require(type(bootstrap) is bool, "training.ensemble_bootstrap must be a boolean")
    require(not bootstrap or seeds is not None, "training.ensemble_bootstrap requires ensemble_seeds")
    if seeds is None:
        return []
    require(backend != "replay" and isinstance(seeds, list) and len(seeds) >= 2
            and all(type(seed) is int and 0 <= seed < 2**64 for seed in seeds)
            and len(set(seeds)) == len(seeds),
            "training.ensemble_seeds requires at least two distinct unsigned seeds and a real backend")
    return seeds


def settings(config, backend):
    policy = config.get("selection", {})
    dynamic = (config.get("sampling", {}).get("strategy") == "iterative_md"
               and bool(ensemble_seeds(config, backend)))
    name = policy.get("strategy", "committee" if dynamic else "pca_fps")
    require(name in ("pca_fps", "committee"), f"Unknown selection strategy: {name!r}")
    relative = {key: policy[key] for key in ("top_k", "top_fraction") if key in policy}
    require(len(relative) <= 1, "Set only one of selection.top_k or selection.top_fraction")
    if "top_k" in relative:
        require(type(relative["top_k"]) is int and relative["top_k"] >= 1,
                "selection.top_k must be a positive integer")
    if "top_fraction" in relative:
        fraction = relative["top_fraction"]
        require(type(fraction) in (int, float) and np.isfinite(fraction) and 0 < fraction <= 1,
                "selection.top_fraction must be a number in (0, 1]")
    focus = {key: policy[key] for key in ("focus_elements", "focus_radius_A") if key in policy}
    if focus:
        require(name == "committee" and config.get("recipe", "periodic") == "periodic",
                "selection.focus_elements and focus_radius_A require a periodic committee")
        elements = focus.get("focus_elements")
        require(isinstance(elements, list) and elements
                and all(isinstance(symbol, str) and atomic_numbers.get(symbol, 0) > 0 for symbol in elements)
                and len(set(elements)) == len(elements),
                "selection.focus_elements must be a nonempty list of distinct element symbols")
        if "focus_radius_A" in focus:
            radius = focus["focus_radius_A"]
            require(type(radius) in (int, float) and np.isfinite(radius) and radius > 0.,
                    "selection.focus_radius_A must be finite and positive")
    if name == "pca_fps":
        require(not dynamic, "Iterative MD with ensemble_seeds requires committee selection")
        require(not relative, "selection.top_k and selection.top_fraction require committee selection")
        return {"strategy": name}
    require(backend != "replay", "Committee acquisition requires real model checkpoints")
    members = policy.get("members", [])
    bootstrap = dynamic and not members and "iteration_parent" not in config
    require(isinstance(members, list) and (len(members) >= 2 or bootstrap),
            "Committee requires at least two checkpoints")
    model = config["model"]
    normalized = []
    for member in members:
        require(isinstance(member, dict), "Committee members must be tables")
        item = dict(member)
        item.setdefault("backend", backend)
        item.setdefault("device", model["device"])
        get_backend(item["backend"])
        validate_model(item["backend"], item)
        sha = item.get("sha256", "")
        require(isinstance(sha, str) and len(sha) == 64 and all(c in "0123456789abcdef" for c in sha),
                "Committee checkpoint requires a lowercase SHA-256")
        require(isinstance(item.get("weights"), str) and item["weights"], "Committee checkpoint path is required")
        normalized.append(item)
    require(len({item["sha256"] for item in normalized}) == len(normalized),
            "Committee members must have distinct checkpoint digests")
    threshold = policy.get("min_force_std_eV_A", 0. if relative else 0.05 if dynamic else None)
    require(type(threshold) in (int, float) and np.isfinite(threshold)
            and (threshold >= 0 if relative else threshold > 0),
            "Committee force threshold must be finite and positive (or zero with relative ranking)")
    return {"strategy": name, "members": normalized, "min_force_std_eV_A": threshold, **relative, **focus}


def relative_pool(scores, identities, budget, *, top_k=None, top_fraction=None, min_score=0.):
    """Rank unique candidates by score, keeping their eligible aliases for FPS."""
    candidates = sorted((key for key in scores if scores[key] >= min_score),
                        key=lambda key: (-scores[key], key))
    unique = list(dict.fromkeys(identities[key] for key in candidates))
    count = top_k if top_k is not None else max(budget, ceil(top_fraction * len(unique)))
    kept = set(unique[:count])
    return {key for key in candidates if identities[key] in kept}


def bootstrap_sample(frame_ids, pair_count, *, seed):
    """Resample the frozen training pools with replacement, keeping their original sizes."""
    pool = sorted(frame_ids)
    require(pool and len(pool) == len(set(pool)), "Bootstrap requires a nonempty unique training pool")
    rng = np.random.Generator(np.random.PCG64(seed))
    frames = [pool[index] for index in rng.integers(len(pool), size=len(pool))]
    pairs = rng.integers(pair_count, size=pair_count).tolist() if pair_count else []
    report = {"method": "with_replacement", "seed": seed,
              "frame_counts": dict(sorted(Counter(frames).items())),
              "pair_counts": {str(index): count for index, count in sorted(Counter(pairs).items())}}
    return frames, pairs, report


def bootstrap_digest(report):
    return sha256(canonical(report)).hexdigest()


def focus_indices(atoms, elements, radius=None):
    """Find target elements and their neighbors under the geometry's periodicity."""
    centers = np.flatnonzero(np.isin(atoms.numbers, [atomic_numbers[s] for s in elements]))
    require(centers.size > 0, f"Committee candidate lacks focus elements: {', '.join(elements)}")
    if radius is None:
        return centers
    indices = np.arange(len(atoms))
    shell = np.zeros(len(atoms), dtype=bool)
    for center in centers:
        shell |= atoms.get_distances(center, indices, mic=True) <= radius
    return indices[shell]


def atom_force_spread(atoms, predictors):
    """Vector standard deviation of the committee force on each atom, in eV/Å."""
    forces = [np.asarray(predict(atoms)[1], dtype=float) for predict in predictors]
    require(len(forces) >= 2 and all(x.shape == (len(atoms), 3) and np.isfinite(x).all() for x in forces),
            "Invalid committee force predictions")
    spread = np.linalg.norm(np.std(forces, axis=0), axis=1)
    require(np.isfinite(spread).all(), "Nonfinite committee force disagreement")
    return spread


def force_spread(atoms, predictors, indices):
    """Largest vector standard deviation over the requested atoms, in eV/Å."""
    return float(atom_force_spread(atoms, predictors)[np.asarray(indices, dtype=int)].max())


def compare_rankings(global_scores, local_scores, selected):
    """Compare raw committee ranks and the scores of the final FPS subset."""
    global_rank = sorted(global_scores, key=lambda key: (-global_scores[key], key))
    local_rank = sorted(local_scores, key=lambda key: (-local_scores[key], key))
    raw_limit = len(selected)
    chosen = [local_scores[key] for key in local_rank if key in selected]
    omitted = [local_scores[key] for key in local_rank if key not in selected]
    return {
        "scored_frames": len(local_rank),
        "changed_rank_count": sum(a != b for a, b in zip(global_rank, local_rank, strict=True)),
        "top_rank_overlap": len(set(global_rank[:raw_limit]) & set(local_rank[:raw_limit])),
        "top_rank_count": raw_limit,
        "selected_median_eV_A": median(chosen) if chosen else None,
        "unselected_median_eV_A": median(omitted) if omitted else None,
    }
