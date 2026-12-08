"""Read frozen workflow results and compute strategy-specific diagnostics."""
from pathlib import Path
import shutil

import numpy as np

from . import cp2k, iteration, plots, samplers, training
from .manifest import child, digest, file_map, geometry, geometry_id, load, require, same_path, save, write_geometry


def phonon_reference(run, output, *, branch=None):
    """Make a portable CP2K package for the full Γ-point force constant matrix."""
    require(run.is_real and run.sampling_strategy == "phonon", "Use a real phonon run")
    output = run._plot_output(output)
    with run._locked():
        branches = {entry["id"]: entry for entry in run.inventory["branches"]}
        require(branch in branches or (branch is None and len(branches) == 1),
                f"Specify --branch from: {', '.join(sorted(branches))}")
        key = branch or next(iter(branches))
        seed = geometry(run._data(branches[key]["seed"]))
        _, delta, _ = samplers.phonon_settings(run.config["sampling"])
        protocol = dict(run.recipe.reference_protocol(run.config.get("cp2k", {})), difference_step_A=delta)
        with plots._output(output) as stage:
            shutil.copytree(run.root / "inputs" / "assets", stage / "assets")
            shutil.copyfile(Path(__file__).with_name("run_case.sh"), stage / "run_case.sh")
            jobs = []
            for index, sign, atoms in samplers.phonon_displacements(seed, delta):
                name = f"d{index:05d}-{'plus' if sign > 0 else 'minus'}"
                case = stage / "cases" / name
                case.mkdir(parents=True)
                write_geometry(case / "geometry.extxyz", atoms)
                fixed = geometry(case / "geometry.extxyz")
                (case / "input.inp").write_text(run.recipe.reference_input(fixed, protocol))
                jobs.append(dict(id=name, index=index, sign=sign, geometry_id=geometry_id(fixed),
                                 input_sha256=digest(case / "input.inp")))
            report = {"kind": "phonon_reference", "branch": key, "geometry_id": geometry_id(seed),
                      "run_inputs_sha256": digest(run.root / "inputs" / "receipt.json"),
                      "difference_step_A": delta, "jobs": jobs, "protocol": protocol,
                      "asset_hashes": file_map(stage / "assets"), "mode": run.config["mode"]}
            (stage / "case-list.txt").write_text("".join(job["id"] + "\n" for job in jobs))
            save(stage / "report.json", report)
            save(stage / "receipt.json", {"schema_version": 1, "files": file_map(stage)})
    return {"output": str(output), "jobs": len(jobs), "branch": key}


def match_frequencies(reference, candidate):
    """Match normalized mass-weighted modes by maximum squared overlap."""
    from ase import units
    from scipy.optimize import linear_sum_assignment

    values, shapes = candidate
    overlap = np.square(reference[1].T @ shapes)
    rows, ordering = linear_sum_assignment(overlap, maximize=True)
    factor = units._hbar * 1e10 / np.sqrt(units._e * units._amu) / units.invcm
    signed = np.sign(values[ordering]) * np.sqrt(np.abs(values[ordering])) * factor
    return signed, overlap[rows, ordering]


def phonon(run, output, reference, results, *, execute):
    require(reference is not None and results is not None and execute,
            "Phonon diagnostics needs --reference, --results, and --execute")
    require(run.is_real and run.sampling_strategy == "phonon", "Use a real phonon run")
    with run._locked():
        run._verify(reference)
        bundle = load(reference / "report.json")
        require(bundle["kind"] == "phonon_reference" and
                bundle["run_inputs_sha256"] == digest(run.root / "inputs" / "receipt.json"),
                "Phonon bundle belongs to another run")
        branch = next(entry for entry in run.inventory["branches"] if entry["id"] == bundle["branch"])
        seed = geometry(run._data(branch["seed"]))
        delta = bundle["difference_step_A"]
        expected_protocol = run.recipe.reference_protocol(run.config.get("cp2k", {}))
        if "difference_step_A" in bundle["protocol"]:
            expected_protocol["difference_step_A"] = delta
        require(bundle["geometry_id"] == geometry_id(seed)
                and delta == samplers.phonon_settings(run.config["sampling"])[1]
                and bundle["protocol"] == expected_protocol
                and bundle["asset_hashes"] == file_map(run.root / "inputs" / "assets"),
                "Phonon reference geometry or protocol differs")
        fit = run._report("train")
        checkpoint = run._verified_candidate(fit)
        dispersions = list(samplers.phonon_displacements(seed, delta))
        require(len(bundle["jobs"]) == len(dispersions), "Phonon reference package is incomplete")
        ref_forces, frames, logs, decks = [], [], {}, {}
        observed = None
        for job, (index, sign, expected) in zip(bundle["jobs"], dispersions, strict=True):
            frame = geometry(child(reference / "cases", job["id"]) / "geometry.extxyz")
            require(job["index"] == index and job["sign"] == sign and same_path(frame, expected)
                    and job["geometry_id"] == geometry_id(frame)
                    and np.allclose(frame.positions, expected.positions, rtol=0, atol=5.1e-9),
                    f"Phonon displacement differs: {job['id']}")
            result = child(results, job["id"])
            label = cp2k.read_case(result, job, bundle, frame)
            ref_forces.append(label["forces"])
            frames.append(frame)
            logs[job["id"]] = label["output_sha256"]
            decks[job["id"]] = label["input_sha256"]
            if observed is None:
                observed = label["observed_reference_protocol"]
            require(observed == label["observed_reference_protocol"],
                    "Phonon displacements used different electronic reference protocols")
        ref_modes = samplers.phonon_modes(seed, ref_forces, delta)
        spectra = [match_frequencies(ref_modes, ref_modes)]
        for weight in (run._starting(), checkpoint):
            predict = training.predictor(run.backend, run.config["model"], weight)
            modes = samplers.phonon_modes(seed, [predict(frame)[1] for frame in frames], delta)
            spectra.append(match_frequencies(ref_modes, modes))
        (ref, _), (before, overlap_before), (after, overlap_after) = spectra
        rows = [{"mode": i + 1, "cp2k_cm-1": ref[i], "before_cm-1": before[i], "after_cm-1": after[i],
                 "before_squared_overlap": overlap_before[i], "after_squared_overlap": overlap_after[i]}
                for i in range(len(ref))]
        return plots.phonon_diagnostic(rows, output, {
            "branch": bundle["branch"], "geometry_id": bundle["geometry_id"],
            "difference_step_A": delta, "reference_jobs": len(frames), "reference_log_sha256": logs,
            "reference_input_sha256": decks, "observed_reference_protocol": observed,
            "reference_bundle_sha256": digest(reference / "receipt.json"),
            "starting_checkpoint_sha256": digest(run._starting()), "checkpoint_sha256": fit["sha256"],
            "admitted": fit["admitted"],
        })


def parallel_md(run, output, atom_ids=None):
    require(run.sampling_strategy == "parallel_md", "Use a parallel MD run")
    rows = []
    with run._locked():
        sample = run._report("sample")
        select = run._report("select") if (run.root / "select").is_dir() else {}
        selected = {row["id"] for row in select.get("frames", [])}
        reused = select.get("reused", {})
        branches = {row["id"]: row for row in run.inventory["branches"]}
        for name, trace in sample["trajectories"].items():
            seed = geometry(run._data(branches[name]["seed"]))
            origin = np.asarray(trace["start"]["positions_A"])
            seed.set_positions(origin)
            step = trace["start"]["step"]
            indices = None
            if atom_ids is not None:
                index = {int(value): i for i, value in enumerate(seed.arrays["atom_id"])}
                require(len(set(atom_ids)) == 2 and set(atom_ids) <= index.keys(),
                        f"Specify two distinct --atom-ids present in {name}")
                indices = [index[value] for value in atom_ids]
            windows = [row for row in sample["frames"] if row["branch"] == name]
            frames = [seed, *(geometry(child(run.root / "sample", row["geometry"])) for row in windows)]
            steps = [step, *(row["md_step"] for row in windows)]
            statuses = ["start", *("selected" if row["id"] in selected else
                                   "reused" if row["id"] in reused else "candidate" for row in windows)]
            for number, frame, status in zip(steps, frames, statuses, strict=True):
                require(same_path(seed, frame), f"MD frame cell or atom order changed in {name}")
                rms = float(np.sqrt(np.square(frame.positions - origin).sum(axis=1).mean()))
                distance = float(frame.get_distance(*indices, mic=True)) if indices is not None else None
                rows.append(dict(trajectory=name, step=number, time_fs=number * trace["timestep_fs"],
                                 rms_displacement_A=rms, pair_distance_A=distance, status=status))
        source = {"sample_sha256": digest(run.root / "sample" / "report.json"),
                  "selection_sha256": digest(run.root / "select" / "report.json") if select else None,
                  "sampling_checkpoint_sha256": sample["sampling_checkpoint_sha256"],
                  "atom_ids": atom_ids,
                  "velocity_seeds": {key: trace["velocity_seed"] for key, trace in sample["trajectories"].items()}}
    return plots.parallel_md_diagnostic(rows, output, source)


def error_metrics(report):
    points = report["points"]
    pairs = report["pairs"]
    require(points, "No development reference frames were scored")
    return {"force_mae_eV_A": float(np.mean([point["force_mae"] for point in points])),
            "pair_mae_eV": float(np.mean([abs(pair["error"]) for pair in pairs])) if pairs else None,
            "frames": len(points), "pairs": len(pairs)}


def iterative_md(run, output):
    require(run._is_iteration_root, "Use the iterative MD campaign root")
    rows, hashes = [], {}
    with iteration._locked(run):
        runs, total = iteration._rounds(run)
        development = run.inventory["development"]
        initial_hash = {row["id"]: digest(run._data(row["label"])) for row in development}
        for number, stage in enumerate(runs, 1):
            if not (stage.root / "train").is_dir():
                break
            with stage._locked():
                require(stage.inventory["development"] == development
                        and {row["id"]: digest(stage._data(row["label"])) for row in development} == initial_hash,
                        "Development references changed between MD intervals")
                fit = stage._report("train")
                stage._verified_candidate(fit)
                trace, = stage._report("sample")["trajectories"].values()
                if not rows:
                    rows.append(dict(round=0, md_step=trace["start"]["step"],
                                     checkpoint_sha256=fit["starting_checkpoint_sha256"], admitted=None,
                                     **error_metrics(fit["baseline"])))
                rows.append(dict(round=number, md_step=trace["end"]["step"],
                                 checkpoint_sha256=fit["sha256"], admitted=fit["admitted"],
                                 **error_metrics(fit["development"])))
                hashes[str(number)] = digest(stage.root / "train" / "report.json")
        require(rows, "Complete at least one fitted MD interval")
        final = runs[-1]
        holdout = None
        if (final.root / "validate").is_dir():
            evaluation = final._report("validate")
            if evaluation.get("evaluation_kind") == "independent":
                require(evaluation["checkpoint_sha256"] == rows[-1]["checkpoint_sha256"],
                        "Independent report belongs to another checkpoint")
                holdout = error_metrics(evaluation["candidate"])
        provenance = {"planned_rounds": total, "completed_rounds": len(rows) - 1,
                      "development_labels_sha256": initial_hash, "train_report_sha256_by_round": hashes,
                      "final_independent_error": holdout}
    return plots.iterative_md_diagnostic(rows, output, provenance)


def multihead(run, output, *, execute):
    require(run._multihead and execute, "Use a multihead replay run with --execute")
    with run._locked():
        fit = run._report("train")
        candidate = run._verified_candidate(fit)
        plan, frames, pairs, _ = run._training_data()
        assignment = plan["head_assignment"]["frames"]
        phases = (("before", run._starting()), ("after", candidate))
        rows = []
        for head in sorted(set(assignment.values())):
            keys = [key for key in frames if assignment[key] == head]
            head_pairs = [pair for pair in pairs if assignment[pair["anchor"]] == head]
            role = "target" if head == run.config["model"]["head"] else "replay"
            for phase, checkpoint in phases:
                predict = training.predictor(run.backend, dict(run.config["model"], head=head), checkpoint)
                energy, force_errors = {}, []
                for key in keys:
                    atoms, label = frames[key]
                    predicted_e, forces = predict(atoms)
                    energy[key] = float(predicted_e) - label["energy"]
                    error = np.asarray(forces) - np.asarray(label["forces"])
                    require(error.shape == (len(atoms), 3) and np.isfinite(error).all()
                            and np.isfinite(energy[key]), f"Invalid model prediction for {key}")
                    force_errors.extend(np.abs(error).ravel())
                pair_errors = [abs(energy[pair["target"]] - energy[pair["anchor"]]) for pair in head_pairs]
                rows.append(dict(head=head, role=role, phase=phase, frames=len(keys), pairs=len(head_pairs),
                                 force_components=len(force_errors),
                                 force_component_mae_eV_A=float(np.mean(force_errors)),
                                 pair_mae_eV=float(np.mean(pair_errors)) if pair_errors else None))
        provenance = {"dataset": "training", "fit_profile": fit["profile"], "epoch": fit["epoch"],
                      "starting_checkpoint_sha256": digest(run._starting()), "checkpoint_sha256": fit["sha256"],
                      "train_report_sha256": digest(run.root / "train" / "report.json"),
                      "head_assignment": assignment}
    return plots.multihead_diagnostic(rows, output, provenance)


def plot(run, output, *, kind=None, reference=None, results=None, atom_ids=None, execute=False):
    output = run._plot_output(output)
    mode = kind or ("multihead" if run._multihead else run.sampling_strategy)
    require(mode in ("phonon", "parallel_md", "iterative_md", "multihead"),
            "Choose a supported diagnostic with --kind")
    require(atom_ids is None or mode == "parallel_md", "--atom-ids applies to parallel MD diagnostics")
    require((reference is None and results is None) or mode == "phonon",
            "--reference and --results apply to phonon diagnostics")
    if mode == "phonon":
        return phonon(run, output, reference, results, execute=execute)
    if mode == "parallel_md":
        return parallel_md(run, output, atom_ids)
    if mode == "iterative_md":
        return iterative_md(run, output)
    return multihead(run, output, execute=execute)
