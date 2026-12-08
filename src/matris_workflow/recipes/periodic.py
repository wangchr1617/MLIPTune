"""Periodic crystal and slab sampling without reaction-window assumptions."""
from collections import defaultdict

import numpy as np
from ase.neighborlist import neighbor_list

from .. import cp2k
from ..acquisition import relative_pool
from ..manifest import geometry_id, paths_overlap, require, same_path, unordered_geometry_id
from ..selection import fps

name = "periodic"
min_label_budget = 1
require_pairs = False
default_sampling = "trajectory_pool"


def propose(residuals, branches, config, *, has_development):
    return {"branches": [b["id"] for b in branches], "budget": config["label_budget"],
            "triggers": [], "reason": "configured periodic sampling branches"}


def reference_protocol(settings):
    return cp2k.reference_protocol(settings, periodic=settings.get("periodic", "XYZ"))


def reference_input(atoms, spec):
    return cp2k.deck(atoms, spec, valence={}, project="periodic-label")


def check_state(atoms, row):
    require(tuple(atoms.pbc) in ((True, True, True), (True, True, False)),
            f"Expected an XYZ or XY periodic structure: {row['id']}")


def force_observables(atoms, row):
    return list(range(len(atoms))), {}


def segments(rows, structures):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["network"], row["recipe"], row.get("branch", row["id"]))].append(row)
    pairs = []
    for (network, composition, branch), group in sorted(groups.items()):
        group.sort(key=lambda row: (row.get("window", 0), row["id"]))
        for left, right in zip(group, group[1:]):
            if not same_path(structures[left["id"]], structures[right["id"]]):
                continue
            pairs.append(dict(anchor=left["id"], target=right["id"], branch=branch,
                              recipe=composition, network=network, segment="frame-frame"))
    return pairs


class NoEligibleCandidates(ValueError):
    """The available pool cannot supply a new eligible reference case."""


def radial_features(structures):
    """Encode local periodic distances in smooth, species-pair radial channels."""
    elements = sorted({int(number) for atoms in structures for number in atoms.numbers})
    pairs = [(a, b) for i, a in enumerate(elements) for b in elements[i:]]
    lookup = np.zeros((max(elements) + 1, max(elements) + 1), dtype=int)
    for index, (a, b) in enumerate(pairs):
        lookup[a, b] = lookup[b, a] = index
    cutoff, width = 6., .25
    centers = np.arange(.5, cutoff, .5)
    spec = {"name": "species_pair_radial", "atomic_numbers": elements, "cutoff_A": cutoff,
            "width_A": width, "centers_A": centers.tolist()}
    features = []
    for atoms in structures:
        i, j, distance = neighbor_list("ijd", atoms, cutoff)
        species_pairs = lookup[atoms.numbers[i], atoms.numbers[j]]
        taper = (1. + np.cos(np.pi * distance / cutoff)) / 2.
        radial = np.empty((len(pairs), len(centers)))
        for index, center in enumerate(centers):
            weights = taper * np.exp(-.5 * ((distance - center) / width) ** 2)
            radial[:, index] = np.bincount(species_pairs, weights=weights, minlength=len(pairs)) / len(atoms)
        composition = np.bincount(atoms.numbers, minlength=len(lookup))[elements] / len(atoms)
        features.append(np.concatenate([composition, radial.ravel()]))
    return np.array(features), spec


def _relative_identities(groups, geometry_ids, known, scores, min_score):
    identities = {}
    for group in groups.values():
        modes = defaultdict(list)
        for row in group:
            if "mode_index" in row:
                modes[row["mode_index"]].append(row)
        if not modes:
            identities.update({row["id"]: geometry_ids[row["id"]] for row in group
                               if not row.get("is_reference") and geometry_ids[row["id"]] not in known})
            continue
        if not any(row.get("is_reference") for row in group):
            continue
        # A phonon displacement contributes only as a complete pair above the hard floor.
        for mode in modes.values():
            if {row["sign"] for row in mode} != {-1, 1}:
                continue
            keys = [row["id"] for row in mode]
            identity = tuple(sorted(geometry_ids[key] for key in keys))
            if set(identity) - known.keys() and all(scores[key] >= min_score for key in keys):
                identities.update(dict.fromkeys(keys, identity))
    return identities


def select(rows, structures, excluded, budget, *, allow_unconverged=False, known=None,
           score=None, min_score=0., priority=None, allow_labeled_pool=False, relative=None):
    groups = defaultdict(list)
    rejected, scores = {}, {}
    for row in rows:
        key = row["id"]
        atoms = structures[key]
        check_state(atoms, row)
        if not row["converged"] and not allow_unconverged:
            rejected[key] = "sampling check"
        elif any(paths_overlap(atoms, heldout, 1e-5, ignore_ids=True) for heldout in excluded):
            rejected[key] = "evaluation geometry overlap"
        else:
            groups[row["branch"]].append(row)
    known_rows = list((known or {}).values())
    paired_structures = structures | dict(known_rows)
    known = {unordered_geometry_id(atoms): key for key, atoms in known_rows}
    geometry_ids = {key: unordered_geometry_id(atoms) for key, atoms in structures.items()}
    selected_by_rank = None
    if relative:
        require(score is not None, "Relative committee ranking requires a score")
        scores = {row["id"]: score(structures[row["id"]], row)
                  for group in groups.values() for row in group if not row.get("is_reference")}
        identities = _relative_identities(groups, geometry_ids, known, scores, min_score)
        selected_by_rank = relative_pool({key: scores[key] for key in identities}, identities,
                                         budget, min_score=min_score, **relative)
        selected_by_rank.update(key for key in scores if geometry_ids[key] in known)
    chosen, reused, aliases, projections, transforms = {}, {}, {}, {}, {}
    candidate_batches = []

    for branch, group in sorted(groups.items()):
        decorated = []
        eligible = set()
        features, spec = radial_features([structures[row["id"]] for row in group])
        for row, feature in zip(group, features, strict=True):
            key = row["id"]
            atoms = structures[key]
            decorated.append(dict(row, features=feature.tolist()))
            if not relative and score is not None and not row.get("is_reference"):
                scores[key] = score(atoms, row)
            if (scores.get(key, min_score) >= min_score
                    and (selected_by_rank is None or key not in scores or key in selected_by_rank)):
                eligible.add(key)
        ranking, transform = fps(decorated, eligible=eligible)
        projections[branch] = {"points": transform.pop("points"), "variance_2d": transform.pop("variance_2d")}
        transforms[branch] = dict(transform, descriptor=spec)
        if any("mode_index" in row for row in group):
            references = [row for row in group if row.get("is_reference")]
            if not references:
                rejected[branch] = "missing phonon reference"
                continue
            require(len(references) == 1, f"Repeated phonon reference in {branch}")
            modes = defaultdict(list)
            for row in ranking:
                if "mode_index" in row:
                    modes[row["mode_index"]].append(row)
            for numbers, mode in enumerate(modes.values(), 1):
                if {row["sign"] for row in mode} == {-1, 1}:
                    candidate_batches.append((numbers, branch, references + mode))
        else:
            candidate_batches.extend((row["fps_rank"], branch, [row]) for row in ranking)

    geometric = sorted(candidate_batches, key=lambda item: item[:2])
    ranked = geometric
    feedback = None
    if priority is not None:
        distances = {batch[0]["id"]: priority(structures[batch[0]["id"]]) for _, _, batch in geometric}
        def rank(item):
            distance = distances[item[2][0]["id"]]
            return distance is None, distance, item[:2]

        ranked = sorted(geometric, key=rank)
        feedback = {"geometric_order": [batch[0]["id"] for _, _, batch in geometric],
                    "residual_order": [batch[0]["id"] for _, _, batch in ranked],
                    "distance_A": distances}
    included = defaultdict(dict)
    for _, branch, batch in ranked:
        new = {geometry_ids[row["id"]] for row in batch} - aliases.keys() - known.keys()
        if len(chosen) + len(new) > budget:
            continue
        for row in batch:
            key = row["id"]
            identity = geometry_ids[key]
            if identity in known:
                target = known[identity]
                reused[key] = target
            else:
                target = aliases.setdefault(identity, key)
                if target == key:
                    chosen.setdefault(key, dict(row, geometry_id=geometry_id(structures[key])))
                else:
                    reused[key] = target
            included[branch].setdefault(target, dict(row, id=target))

    if not chosen and not (allow_labeled_pool and reused and len(reused) == len(rows)):
        raise NoEligibleCandidates("No new candidates fit the label budget and selection threshold")
    pairs = []
    for branch, selected in sorted(included.items()):
        subset = sorted(selected.values(), key=lambda row: row["window"])
        if subset[0].get("is_reference"):
            pairs.extend(dict(anchor=subset[0]["id"], target=row["id"], branch=branch,
                              network=row["network"], recipe=row["recipe"], segment="reference-displaced")
                         for row in subset[1:] if same_path(paired_structures[subset[0]["id"]],
                                                            paired_structures[row["id"]]))
        else:
            for left, right in zip(subset, subset[1:]):
                if same_path(paired_structures[left["id"]], paired_structures[right["id"]]):
                    pairs.append(dict(anchor=left["id"], target=right["id"], branch=branch,
                                      network=right["network"], recipe=right["recipe"], segment="frame-frame"))
    for projection in projections.values():
        for point in projection["points"]:
            key = point["id"]
            point["status"] = ("selected" if key in chosen else "reused" if key in reused else
                               "below_threshold" if scores.get(key, min_score) < min_score else
                               "below_rank" if selected_by_rank is not None and key in scores
                               and key not in selected_by_rank else "candidate")
            if key in scores:
                point["force_std_eV_A"] = scores[key]
    report = {"frames": list(chosen.values()), "pairs": pairs, "reused": reused, "covered": sorted(included),
              "rejected": rejected, "projection": projections, "pca": transforms, "committee_scores_eV_A": scores}
    if feedback is not None:
        report["feedback"] = feedback
    return report


def make_demo(root):
    from .periodic_demo import make_demo as build

    return build(root)
