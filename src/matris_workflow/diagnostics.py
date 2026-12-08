"""Same-geometry model residuals, grouped by reaction path and network."""
import numpy as np

from .manifest import require


def evaluate(rows, frames, pairs, predict, gates, *, force_observables, require_pairs=True):
    points, energies = [], {}
    for row in rows:
        key = row["id"]
        atoms, ref = frames[key]
        prediction = predict(atoms)
        pred_e, pred_f = prediction[:2]
        pred_f = np.asarray(pred_f)
        require(pred_f.shape == (len(atoms), 3) and np.isfinite(pred_f).all()
                and np.isfinite(pred_e), f"Invalid prediction: {key}")
        ref_f = np.asarray(ref["forces"])
        errors = np.linalg.norm(pred_f - ref_f, axis=1)
        core, axes = force_observables(atoms, row)
        direction = {}
        for atom, (i, j, axis) in axes.items():
            predicted = float((pred_f[j] - pred_f[i]) @ axis / 2)
            reference = float((ref_f[j] - ref_f[i]) @ axis / 2)
            resolved = abs(reference) >= gates.get("direction_resolution_eV_A", .05)
            direction[atom] = {"reference": reference, "prediction": predicted,
                               "error": predicted - reference, "sign_ok":
                               bool(predicted * reference > 0) if resolved else None}
        energies[key] = (pred_e, ref["energy"])
        point = {"id": key, "network": row["network"], "recipe": row["recipe"],
                 "role": row.get("role", "frame"), "force_mae": float(errors.mean()),
                 "core_mae": float(errors[core].mean()),
                 "max_force_error": float(errors.max()), "radial": direction}
        if len(prediction) == 3:
            pred_s, ref_s = np.asarray(prediction[2]), np.asarray(ref.get("stress"))
            require(pred_s.shape == ref_s.shape == (6,) and np.isfinite(pred_s).all()
                    and np.isfinite(ref_s).all(), f"Invalid stress prediction or reference: {key}")
            stress = pred_s - ref_s
            force = pred_f - ref_f
            point.update(stress_mae=float(np.abs(stress).mean()), stress_rmse=float(np.sqrt(np.square(stress).mean())),
                         stress_prediction=pred_s.tolist(), stress_reference=ref_s.tolist(),
                         force_component_mae=float(np.abs(force).mean()),
                         force_component_rmse=float(np.sqrt(np.square(force).mean())),
                         energy_prediction_eV_per_atom=float(pred_e / len(atoms)),
                         energy_reference_eV_per_atom=float(ref["energy"] / len(atoms)),
                         volume_A3_per_atom=float(atoms.cell.volume / len(atoms)))
        points.append(point)
    deltas = []
    for pair in pairs:
        a, b = energies[pair["anchor"]], energies[pair["target"]]
        predicted, reference = b[0] - a[0], b[1] - a[1]
        deltas.append(dict(pair, prediction=predicted, reference=reference, error=predicted-reference))
    failures = []
    for point in points:
        if max(point["force_mae"], point["core_mae"]) > gates["force_eV_A"]:
            failures.append({"id": point["id"], "metric": "force"})
        if "stress_eV_A3" in gates and point["stress_mae"] > gates["stress_eV_A3"]:
            failures.append({"id": point["id"], "metric": "stress"})
        for role, radial in point["radial"].items():
            if abs(radial["error"]) > gates["directional_eV_A"] or radial["sign_ok"] is False:
                failures.append({"id": point["id"], "metric": f"radial_{role}"})
    failures.extend({"id": r["target"], "metric": "pair_energy"} for r in deltas
                    if abs(r["error"]) > gates["pair_eV"])
    return {"points": points, "pairs": deltas, "failures": failures,
            "passed": bool(points and (deltas or not require_pairs) and not failures)}


def regressions(baseline, candidate, rows, gates):
    """Protect explicitly designated opened historical paths during development."""
    protected = {row["id"] for row in rows if row.get("regression")}
    failures = []
    for form, metrics in (("points", ("force_mae", "core_mae")), ("pairs", ("error",))):
        for before, after in zip(baseline[form], candidate[form], strict=True):
            key = before.get("id", before.get("target"))
            if key not in protected and before.get("anchor") not in protected:
                continue
            tolerance = (gates.get("regression_pair_eV", 0) if form == "pairs"
                         else gates.get("regression_force_eV_A", 0))
            for metric in metrics:
                increase = abs(after[metric]) - abs(before[metric])
                if increase > tolerance + 1e-12:
                    failures.append({"id": key, "metric": metric, "increase": increase})
    return failures
