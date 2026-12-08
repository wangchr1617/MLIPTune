"""W12 chloride state checks and deterministic, stratified geometric selection."""
from collections import defaultdict

import numpy as np

from .. import cp2k
from ..acquisition import relative_pool
from ..manifest import geometry_id, paths_overlap, require, same_path
from ..selection import fps

name = "w12_chloride"
min_label_budget = 3
require_pairs = True
VALENCE = {"H": 1, "O": 6, "Cl": 7, "Li": 3, "Ta": 13, "Nb": 13, "W": 14, "F": 7}
SYMBOLS = dict(ta="Ta", cl="Cl", bridge="O", donor="O", acceptor="O", proton="H")


def sites(atoms, mapping):
    index = {int(key): i for i, key in enumerate(atoms.arrays["atom_id"])}
    require(set(mapping) == set(SYMBOLS) and len(set(mapping.values())) == len(mapping),
            "Missing or repeated reaction atom roles")
    require(all(key in index for key in mapping.values()), "Reaction atom ID missing")
    result = {role: index[value] for role, value in mapping.items()}
    require(all(atoms[i].symbol == SYMBOLS[role] for role, i in result.items()),
            "Reaction atom elements disagree")
    require(atoms.pbc.tolist() == [True, True, False], "W12 wet recipe requires XY")
    return result


def describe(atoms, mapping):
    idx = sites(atoms, mapping)
    ta, cl, bridge, donor, acceptor, proton = (idx[k] for k in SYMBOLS)
    d = atoms.get_all_distances(mic=True)
    np.fill_diagonal(d, np.inf)
    oxygen = np.flatnonzero(atoms.numbers == 8)
    hydrogen = np.flatnonzero(atoms.numbers == 1)
    oh = d[np.ix_(oxygen, hydrogen)]
    owner = oxygen[oh.argmin(axis=0)]
    counts = tuple(int((owner == i).sum()) for i in (donor, acceptor, bridge))
    unbound = hydrogen[oh.min(axis=0) >= 1.25]
    radius = d[ta, cl]
    q = d[donor, proton] - d[acceptor, proton]
    coords = [radius, d[ta, acceptor], d[donor, acceptor], q]
    metals = np.isin(atoms.get_chemical_symbols(), ["Ta", "Nb", "V", "Mo", "W"])
    role = None
    if d.min() > .65 and not counts[2] and all(i == proton and abs(q) <= .30 for i in unbound):
        if radius <= 2.55 and counts == (3, 1, 0) and not len(unbound):
            role = "start"
        elif (3.50 <= radius <= 3.93 and 1.93 <= d[ta, acceptor] <= 2.35
              and counts == (2, 2, 0) and not len(unbound) and d[cl, metals].min() >= 3.10):
            role = "separated"
        elif 2.55 < radius < 3.50 and counts in ((3, 1, 0), (2, 2, 0)):
            role = "opening"
    # Local shell distances and an overall nearest-neighbor distribution.
    shell = [np.sort(d[i, oxygen][np.isfinite(d[i, oxygen])])[:2]
             for i in (ta, cl, donor, acceptor)]
    features = [*coords, d[ta, bridge], d[donor, proton], d[acceptor, proton],
                *np.concatenate(shell), *np.quantile(d.min(axis=1), [.1, .5, .9])]
    return role, counts, list(map(float, coords)), list(map(float, features))


def select(rows, structures, excluded, budget, *, allow_unconverged=False, known=None,
           score=None, min_score=0., relative=None):
    paths = defaultdict(list)
    rejected = {}
    for row in rows:
        atoms = structures[row["id"]]
        role, proton, coords, features = describe(atoms, row["mapping"])
        if not role or (not row["converged"] and not allow_unconverged):
            rejected[row["id"]] = "state or optimizer check"
        elif any(paths_overlap(atoms, other, 1e-5) for other in excluded):
            rejected[row["id"]] = "evaluation geometry overlap"
        else:
            paths[row["branch"]].append(dict(row, role=role, proton=list(proton),
                                              coordinates=coords, features=features))
    layers = defaultdict(list)
    complete = {}
    for branch, windows in sorted(paths.items()):
        start = next((r for r in windows if r["role"] == "start"), None)
        end = next((r for r in reversed(windows) if r["role"] == "separated"), None)
        middle = [r for r in windows if r["role"] == "opening" and start and end
                  and start["window"] < r["window"] < end["window"]]
        if not middle:
            rejected[branch] = "missing ordered start/opening/separated"
            continue
        complete[branch] = start, end
        require(all(same_path(structures[start["id"]], structures[r["id"]])
                    for r in [*middle, end]), f"Changed atom mapping or cell on {branch}")
        for row in middle:
            layer = (row["recipe"], *map(str, row["proton"]))
            layers[layer].append(row)
    ranked, pca, disagreement = [], {}, {}
    selected_by_rank = None
    if relative:
        require(score is not None, "Relative committee ranking requires a score")
        openings = [row for pool in layers.values() for row in pool]
        disagreement = {row["id"]: score(structures[row["id"]], row) for row in openings}
        identities = {row["id"]: geometry_id(structures[row["id"]]) for row in openings}
        selected_by_rank = relative_pool(disagreement, identities, max(1, budget // 3),
                                         min_score=min_score, **relative)
    for layer, pool in sorted(layers.items()):
        eligible = selected_by_rank
        if score is not None and not relative:
            scores = {r["id"]: score(structures[r["id"]], r) for r in pool}
            disagreement.update(scores)
            eligible = {key for key, value in scores.items() if value >= min_score}
        ranking, pca["/".join(layer)] = fps(pool, local_features=len(pool[0]["features"]) - 3,
                                           eligible=eligible)
        ranked.extend(ranking)
    known = known or {}
    chosen, aliases, pairs, covered = {}, {}, [], set()
    reused = {}
    for mid in sorted(ranked, key=lambda row: (row["fps_rank"], row["id"])):
        branch = mid["branch"]
        if branch in covered:
            continue
        first, last = complete[branch]
        triplet = [first, mid, last]
        keys = [geometry_id(structures[r["id"]]) for r in triplet]
        if len(set(keys)) != 3:
            rejected[branch] = "repeated geometry across roles"
            continue
        if len(set(keys) - aliases.keys() - known.keys()) + len(chosen) > budget:
            rejected[branch] = "label budget does not cover complete path"
            continue
        ids = []
        for key, row in zip(keys, triplet, strict=True):
            if key in known:
                anchor, atoms = known[key]
                require(same_path(atoms, structures[row["id"]]),
                        "Reusable reference order differs from sampled geometry")
                reused[row["id"]] = anchor
                ids.append(anchor)
                continue
            if key not in aliases:
                aliases[key] = row["id"]
                chosen[row["id"]] = dict(row, geometry_id=key)
            require(same_path(structures[aliases[key]], structures[row["id"]]),
                    "Duplicate geometry has different atom order")
            ids.append(aliases[key])
        for left, right in zip(ids, ids[1:]):
            pairs.append({"anchor": left, "target": right, "branch": branch,
                          "recipe": mid["recipe"], "network": mid["network"]})
        covered.add(branch)
        rejected.pop(branch, None)
    require(chosen, "No complete three-state path fits the budget and selection threshold")
    projection = {}
    for layer, transform in pca.items():
        xy = transform.pop("points")
        for point in xy:
            key = point["id"]
            canonical = geometry_id(structures[key])
            if key in reused:
                status = "reused"
            elif key in chosen:
                status = "selected"
            elif canonical in aliases:
                status = "duplicate"
            elif disagreement.get(key, min_score) < min_score:
                status = "below_threshold"
            elif selected_by_rank is not None and key not in selected_by_rank:
                status = "below_rank"
            else:
                status = "candidate"
            point["status"] = status
            if key in disagreement:
                point["force_std_eV_A"] = disagreement[key]
        projection[layer] = {"points": xy, "variance_2d": transform.pop("variance_2d")}
    return {"frames": list(chosen.values()), "pairs": pairs, "pca": pca,
            "projection": projection, "reused": reused,
            "rejected": rejected, "covered": sorted(covered),
            "committee_scores_eV_A": disagreement}


ORDER = {"start": 0, "opening": 1, "separated": 2}


def segments(rows, structures):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["network"], row["recipe"], row["branch"])].append(row)
    pairs = []
    for (network, recipe, branch), group in sorted(groups.items()):
        group.sort(key=lambda row: (ORDER[row["role"]], row.get("window", 0), row["id"]))
        require(group[0]["role"] == "start" and group[-1]["role"] == "separated",
                f"Incomplete reference path: {branch}")
        for left, right in zip(group, group[1:]):
            require(same_path(structures[left["id"]], structures[right["id"]]),
                    f"Incompatible reference path: {branch}")
            pairs.append({"anchor": left["id"], "target": right["id"], "network": network,
                          "recipe": recipe, "branch": branch,
                          "segment": f"{left['role']}-{right['role']}"})
    return pairs


def check_state(atoms, row):
    require(describe(atoms, row["mapping"])[0] == row["role"],
            f"Reference geometry disagrees with state: {row['id']}")


def force_observables(atoms, row):
    idx = sites(atoms, row["mapping"])
    radial = {}
    for role in ("cl", "bridge"):
        i, j = idx["ta"], idx[role]
        vector = atoms.get_distance(i, j, mic=True, vector=True)
        radial[role] = (i, j, vector / np.linalg.norm(vector))
    return list(idx.values()), radial


def reference_protocol(settings):
    return cp2k.reference_protocol(settings, periodic="XY")


def reference_input(atoms, spec):
    return cp2k.deck(atoms, spec, valence=VALENCE, project="w12-label")


def sample_windows(seed, branch, calculator, output):
    from .w12_sampling import plumed_windows

    return plumed_windows(seed, branch, calculator, output)


def propose(residuals, branches, config, *, has_development):
    energy = config.get("trigger_energy_eV", config["gates"]["pair_eV"])
    force = config.get("trigger_force_eV_A", config["gates"]["force_eV_A"])
    triggers = ([dict(row, metric="chloride") for row in residuals["pairs"] if abs(row["error"]) > energy]
                + [dict(row, metric="local_force") for row in residuals["points"]
                   if max(row["force_mae"], row["core_mae"]) > force])
    recipes = {(r["recipe"], r["metric"]) for r in triggers}
    selected = [b["id"] for b in branches if not has_development
                or any((b["recipe"], trigger) in recipes
                       for trigger in b.get("responds_to", ["chloride", "local_force"]))]
    return {"branches": selected, "budget": config["label_budget"], "triggers": triggers,
            "reason": "DFT residuals" if has_development else "initial physical coverage"}


def archived_dataset(root):
    from .w12_archive import load_n04

    return load_n04(root)



def make_demo(root):
    from .w12_demo import make_demo as generate

    return generate(root)
