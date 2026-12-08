"""Native campaign state and selection, with deterministic model and reference fixtures."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from ase.build import bulk

from mlip_tune import Run
from matris_workflow import cp2k, samplers, training
from matris_workflow.example import predict, reference
from matris_workflow.manifest import digest, load, save, write_geometry


def silicon(displacement):
    atoms = bulk("Si", "diamond", a=5.43)
    atoms.positions[1, 0] += displacement
    atoms.new_array("atom_id", np.array([1, 2]))
    return atoms


class AdaptiveCampaignTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.calls = []
        self.outcomes = [.16, .25]
        for key, offset in (("seed", 0.), ("dev", .43), ("held", .53)):
            atoms = silicon(offset)
            write_geometry(self.root / f"{key}.extxyz", atoms)
            if key != "seed":
                label = reference(atoms)
                label.update(reference_protocol=cp2k.reference_protocol(
                    {"elements": {"Si": {"valence": 4}}}, periodic="XYZ"))
                save(self.root / f"{key}.json", label)
        weights = self.root / "start.pth.tar"
        save(weights, {"coefficient": .10})
        assets = self.root / "assets"
        assets.mkdir()
        for name in cp2k.ASSETS:
            (assets / name).write_text(name)
        hashes = {name: digest(assets / name) for name in cp2k.ASSETS}
        for key in ("dev", "held"):
            path = self.root / f"{key}.json"
            save(path, dict(load(path), asset_hashes=hashes))
        split = lambda key: {"id": key, "network": key, "recipe": "Si", "geometry": f"{key}.extxyz",
                             "label": f"{key}.json", "label_sha256": digest(self.root / f"{key}.json")}
        save(self.root / "inventory.json", {
            "branches": [{"id": "sample", "seed": "seed.extxyz", "network": "train",
                          "recipe": "Si", "velocity_seed": 42}],
            "development": [split("dev")], "evaluation": [split("held")],
        })
        asset_toml = "\n".join(f'"{name}" = "{value}"' for name, value in hashes.items())
        self.config = self.root / "project.toml"
        self.config.write_text(f'''schema_version = 1
mode = "real"
recipe = "periodic"
inventory = "inventory.json"
label_budget = 1
[model]
backend = "matris"
device = "cpu"
weights = "{weights.name}"
sha256 = "{digest(weights)}"
[cp2k]
asset_dir = "assets"
[cp2k.elements.Si]
valence = 4
[cp2k.sha256]
{asset_toml}
[sampling]
strategy = "iterative_md"
rounds = 2
steps = 3
sample_every = 1
[gates]
pair_eV = 1.
force_eV_A = 0.01
directional_eV_A = 1.
'''.replace('= 1.\n', '= 1.0\n'))
        for module, name, replacement in (
            (training, "predictor", lambda mode, config, weight:
                lambda atoms: predict(atoms, load(weight)["coefficient"])),
            (training, "fit_backend", self.fit),
            (samplers, "parallel_md", self.sample),
            (cp2k, "read_case", lambda result, job, pack, atoms: reference(atoms)),
        ):
            patched = patch.object(module, name, side_effect=replacement)
            patched.start()
            self.addCleanup(patched.stop)

    def fit(self, backend, frames, pairs, checkpoint, model, plan, profile, outputs):
        coefficient = self.outcomes.pop(0)
        for output in outputs:
            save(output, {"coefficient": coefficient})
        return {"parameters": 1}

    def sample(self, jobs, workers):
        _, _, _, _, _, branch = jobs[0]
        self.calls.append(branch["id"])
        start = branch.get("md_restart", self.state(0, 0.))
        offsets = (.10, .30, .40) if start["step"] else (.05, .10, .15)
        if hasattr(self, "no_candidate"):
            offsets = (.43, .43, .43)
        end = self.state(start["step"] + 3, offsets[-1])
        frames = [(silicon(offset), {"md_step": start["step"] + i, "converged": True})
                  for i, offset in enumerate(offsets, 1)]
        return [(branch["id"], frames, {"start": start, "end": end, "timestep_fs": 1.})]

    @staticmethod
    def state(step, offset):
        return {"step": step, "positions_A": silicon(offset).positions.tolist(),
                "momenta": [[0., 0., 0.], [0., 0., 0.]]}

    def enter(self, run, stage=None):
        active = stage or run.root
        step = run.advance(execute=True, reviewed_plan=active / "propose" / "report.json")
        if step["next"] == "run_reference_jobs":
            results = active / "oracle"
            for key in step["missing_labels"]:
                directory = results / key
                directory.mkdir(parents=True, exist_ok=True)
                for name in ("output.log", "exit-code", "input-hashes"):
                    (directory / name).write_text("unit test double\n")
            return results
        return step

    def test_failed_first_model_continues_with_feedback_and_resumes_once(self):
        run = Run.initialize(self.config, self.root / "run")
        self.assertEqual(run.advance(execute=True)["next"], "review_plan")
        results = self.enter(run)
        pending = run.validate(self.root / "missing-evaluation", execute=True)
        self.assertEqual(pending["state"], "heldout_pending")
        advanced = run.advance(execute=True, results=results)
        self.assertEqual(advanced["round"], 2)
        first = load(run.root / "train" / "report.json")
        self.assertFalse(first["admitted"])
        active = run.root / "rounds" / "002"
        self.assertEqual(load(active / "inputs" / "config.json")["model"]["sha256"], first["sha256"])
        results2 = self.enter(run, active)
        report = load(active / "select" / "report.json")
        self.assertEqual(report["feedback"]["development_frame"], "dev")
        self.assertEqual(report["frames"][0]["window"], 2)
        self.assertNotEqual(report["feedback"]["geometric_order"][0], report["feedback"]["residual_order"][0])
        self.enter(Run(run.root), active)
        self.assertEqual(self.calls, ["sample", "sample-r002"])
        packed_before = digest(active / "label-pack" / "receipt.json")
        stopped = run.advance(execute=True, results=results2)
        self.assertEqual(stopped["stop_reason"], "development_target_reached")
        self.assertEqual(Run(run.root).advance(execute=True)["stop_reason"], stopped["stop_reason"])
        self.assertEqual(digest(active / "label-pack" / "receipt.json"), packed_before)
        self.assertTrue(run.validate(self.root, execute=True)["passed"])

    def test_budget_stop_keeps_independent_labels_sealed(self):
        self.config.write_text(self.config.read_text().replace("rounds = 2", "rounds = 2\ntotal_label_budget = 1"))
        run = Run.initialize(self.config, self.root / "run")
        run.advance(execute=True)
        evidence = run.advance(execute=True, results=self.enter(run))
        self.assertEqual(evidence["stop_reason"], "label_budget_exhausted")
        self.assertEqual(run.validate(self.root / "absent", execute=True)["state"], "heldout_pending")
        self.assertFalse((run.root / "rounds").exists())

    def test_unsafe_checkpoint_stops_even_when_development_has_not_passed(self):
        self.config.write_text(self.config.read_text().replace("rounds = 2",
            "rounds = 2\nmax_force_eV_A = 0.01"))
        run = Run.initialize(self.config, self.root / "run")
        run.advance(execute=True)
        outcome = run.advance(execute=True, results=self.enter(run))
        self.assertEqual(outcome["stop_reason"], "unsafe_checkpoint")
        self.assertFalse(load(run.root / "continuation" / "report.json")["exploration"]["passed"])
        self.assertFalse((run.root / "rounds").exists())

    def test_no_candidates_is_terminal_without_a_label_package(self):
        self.no_candidate = True
        run = Run.initialize(self.config, self.root / "run")
        run.advance(execute=True)
        outcome = self.enter(run)
        self.assertEqual(outcome["stop_reason"], "no_eligible_candidates")
        self.assertEqual(run.advance(execute=True)["stop_reason"], outcome["stop_reason"])
        self.assertFalse((run.root / "label-pack").exists())

    def test_multi_branch_budget_stopped_track_and_trained_committee(self):
        inventory = load(self.root / "inventory.json")
        branch = inventory["branches"][0]
        inventory["branches"] = [dict(branch, id="healthy"), dict(branch, id="stopped", velocity_seed=57)]
        save(self.root / "inventory.json", inventory)
        self.config.write_text(self.config.read_text().replace("label_budget = 1", "label_budget = 2") + """
[training]
ensemble_seeds = [3, 5]

[selection]
strategy = "committee"
min_force_std_eV_A = 0.000000001
""")

        def sample(jobs, workers):
            self.calls.append([branch["id"] for _, _, _, _, _, branch in jobs])
            tracks = []
            for _, _, _, _, _, branch in jobs:
                start = branch.get("md_restart", self.state(0, 0.))
                offsets = (.29, .36, .40) if start["step"] else (.08, .12, .18)
                stopped = branch["id"] == "stopped"
                end = self.state(start["step"] + 3, offsets[-1])
                frames = [(silicon(offset), {"md_step": start["step"] + i, "converged": True})
                          for i, offset in enumerate(offsets, 1)]
                tracks.append((branch["id"], frames, {"start": start, "end": end,
                    "termination": {"status": "stopped" if stopped else "completed",
                                    "reason": "max_force" if stopped else None}}))
            return tracks

        self.outcomes = [.14, .15, .16, .17]
        with patch.object(samplers, "parallel_md", side_effect=sample):
            run = Run.initialize(self.config, self.root / "run")
            run.advance(execute=True)
            first_results = self.enter(run)
            first_pack = load(run.root / "label-pack/report.json")["jobs"]
            self.assertEqual(len({job["geometry_id"] for job in first_pack}), 2)
            moved = run.advance(execute=True, results=first_results)
            self.assertEqual(moved["round"], 2)
            first = run._report("train")["ensemble"]["members"]
            active = Path(moved["active_run"])
            second_results = self.enter(run, active)
            selection = load(active / "select/report.json")
            self.assertEqual([member["sha256"] for member in selection["committee"]["members"]],
                             [member["sha256"] for member in first])
            self.assertEqual(self.calls, [["healthy", "stopped"], ["healthy-r002"]])
            self.assertTrue(run._report("continuation")["exploration"]["branches"]["healthy"]["passed"])
            self.assertFalse(run._report("continuation")["exploration"]["branches"]["stopped"]["passed"])
            end = run.advance(execute=True, results=second_results)
            self.assertEqual(end["stop_reason"], "label_budget_exhausted")
            self.assertEqual(load(active / "continuation/report.json")["labels_spent"], 4)
