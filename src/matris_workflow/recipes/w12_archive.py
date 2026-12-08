"""Verify and load the already evaluated W12 n04 CP2K and MatRIS archive."""
from pathlib import Path

import numpy as np

from .. import cp2k
from ..manifest import child, digest, geometry, load, require
from ..selection import fps
from . import w12_chloride

MAPPING = {"ta": 34, "cl": 42, "bridge": 39, "donor": 169, "acceptor": 172, "proton": 171}


def _checksums(path):
    records = {}
    for line in path.read_text().splitlines():
        sha, filename = line.split(maxsplit=1)
        require(filename not in records and len(sha) == 64, f"Invalid checksum record: {path}")
        records[filename] = sha
    return records


def _verify(root, records, filename):
    path = child(root, filename)
    require(filename in records and digest(path) == records[filename], f"Archive checksum differs: {path}")
    return path


def load_n04(root):
    work = Path(root).resolve() / "workdir"
    calculations = work / "matris-mvp-2026-11-13"
    fit = work / "matris-dechlorination-late-fit-2026-11-14"
    training_file = fit / "fit/training.json"
    training = load(training_file)
    opened_file = fit / "validation-evaluation.json"
    opened = load(opened_file)
    checkpoint_hashes = {"before": training["initial_weights_sha256"], "after": training["checkpoint_sha256"]}
    prediction_file = fit / "validation-predictions.npz"
    expected = {f"n04-{direction}-{i:02d}" for direction in ("forward", "reverse") for i in range(1, 7)}
    require(opened["holdout"] == training["holdout_network"] == "n04"
            and set(opened["frames"]) == expected and "n04" not in training["trained_networks"],
            "Expected the previously evaluated n04 archive")
    training_ids = set(training["target_frame_ids"]) | set(training["replay_frame_ids"])
    require(not (training_ids & expected), "Archived n04 label appears in the training receipt")

    records, candidates, label_sources = [], [], {}
    with np.load(prediction_file, allow_pickle=False) as values:
        require(all(values[f"{name}_sha256"].item() == sha for name, sha in checkpoint_hashes.items()),
                "Archived prediction checkpoint hash differs from the training receipt")
        for direction in ("forward", "reverse"):
            batch = calculations / f"cp2k-cl-late-holdout-{direction}"
            inputs = _checksums(batch / "staged.sha256")
            outputs = _checksums(batch / "outputs.sha256")
            for case in load(_verify(batch, inputs, "cases.json")):
                key = case["name"]
                require(key in expected and key.startswith(f"n04-{direction}-"),
                        f"Unexpected archive frame: {key}")
                frame = _verify(batch, inputs, f"frames/{key}.extxyz")
                deck = _verify(batch, inputs, f"{key}/input.inp")
                log = _verify(batch, outputs, f"{key}/output.log")
                exit_code = _verify(batch, outputs, f"{key}/exit-code")
                require(exit_code.read_text().strip() == "0", f"CP2K failed for {key}")
                source = child(calculations, case["source"])
                require(digest(source) == case["source_sha256"] == values[f"{key}_source_sha256"].item(),
                        f"CP2K and MatRIS source hashes differ for {key}")
                atoms, seed = geometry(frame), geometry(source)
                require(np.array_equal(atoms.numbers, seed.numbers)
                        and np.array_equal(atoms.positions, seed.positions)
                        and np.array_equal(atoms.arrays["atom_id"], seed.arrays["atom_id"])
                        and np.array_equal(atoms.cell[:], seed.cell[:])
                        and np.array_equal(atoms.pbc, seed.pbc), f"CP2K and MatRIS geometries differ for {key}")
                spec = w12_chloride.reference_protocol({"eps_scf": case["eps_scf"]})
                label = cp2k.parse_output(log.read_text(), atoms, spec)
                before, after = (values[f"{method}_{key}_force"] for method in ("before", "after"))
                records.append((key, atoms, label, before, after))
                label_sources[key] = {"geometry_sha256": inputs[f"frames/{key}.extxyz"],
                                      "input_sha256": digest(deck), "output_sha256": digest(log),
                                      "scf_steps": label["scf_steps"]}
                role, _, _, features = w12_chloride.describe(atoms, MAPPING)
                require(role == "opening", f"Unexpected archive state for {key}")
                candidates.append({"id": key, "features": features})
    require(len(records) == len(expected) and {row[0] for row in records} == expected,
            "Incomplete archived CP2K labels or predictions")

    ranking, projection = fps(candidates, local_features=len(candidates[0]["features"]) - 3)
    subset = {point["id"] for point in ranking[:3]}
    for point in projection["points"]:
        point["status"] = "selected" if point["id"] in subset else "candidate"
    return {
        "dataset": "W12 n04 · 12 previously scored windows",
        "forces": records,
        "projection": {"n04/opening": projection},
        "provenance": {"training_receipt_sha256": digest(training_file),
                       "prior_evaluation_sha256": digest(opened_file),
                       "prediction_sha256": digest(prediction_file),
                       "model_sha256": checkpoint_hashes, "cp2k_labels": label_sources,
                       "fps_preview": {"candidate_count": len(candidates), "subset_size": len(subset),
                                       "purpose": "coverage preview on already labeled frames"}},
    }
