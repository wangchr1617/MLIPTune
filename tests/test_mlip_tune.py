import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from ase import Atoms

from matris_workflow import Run, make_example, training
from matris_workflow import acquisition, cp2k
from matris_workflow.manifest import digest


class MLIPTuneTests(unittest.TestCase):
    def test_public_package_and_config(self):
        from mlip_tune import Run as PublicRun
        from matris_workflow.backends import backend_name, available_backends

        self.assertIs(PublicRun, Run)
        self.assertEqual(backend_name({"mode": "matris"}), "matris")
        self.assertEqual(backend_name({"mode": "real", "model": {"backend": "mace"}}), "mace")
        self.assertEqual(set(available_backends()), {"matris", "mace", "sevennet"})
        with self.assertRaisesRegex(ValueError, "Unknown model backend"):
            backend_name({"mode": "real", "model": {"backend": "wrong"}})

    def test_l2_sp_plan_and_backend_capabilities(self):
        plan = training.plan("mace", ["a", "b"], [], {"strategy": "l2_sp", "l2_strength": .01})
        self.assertEqual(plan["backend"], "mace")
        self.assertEqual(plan["strategy"], "l2_sp")
        self.assertEqual(plan["l2_strength"], .01)
        self.assertEqual(plan["profiles"], ["full"])
        with self.assertRaisesRegex(ValueError, "l2_strength"):
            training.plan("mace", ["a"], [], {"strategy": "l2_sp", "l2_strength": -1})

    def test_committee_disagreement_is_max_vector_spread_for_selected_atoms(self):
        atoms = Atoms("HHe", positions=[[0, 0, 0], [0, 0, 1]])
        a = lambda at: (0., np.array([[1., 0., 0.], [0., 0., 0.]]))
        b = lambda at: (0., np.array([[3., 0., 0.], [0., 4., 0.]]))
        self.assertAlmostEqual(acquisition.force_spread(atoms, [a, b], [0]), 1.)
        self.assertAlmostEqual(acquisition.force_spread(atoms, [a, b], [1]), 2.)

    def test_real_trajectory_pool_freezes_committee_and_filters_before_fps(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = make_example(root / "demo")
            demo = config.parent
            inventory_path = demo / "inventory.json"
            inventory = json.loads(inventory_path.read_text())
            inventory["development"] = []
            for row in inventory["evaluation"]:
                row["label_sha256"] = digest(demo / row["label"])
            inventory_path.write_text(json.dumps(inventory))

            for name in ("start", "member-a", "member-b"):
                (demo / f"{name}.model").write_text(name)
            asset_dir = demo / "cp2k"
            asset_dir.mkdir()
            for name in cp2k.ASSETS:
                (asset_dir / name).write_text(name)
            settings = config.read_text().replace('mode = "replay"', 'mode = "real"')
            settings = settings.replace('coefficient = 0.10',
                f'backend = "mace"\ndevice = "cpu"\nhead = "omat_pbe"\nweights = "start.model"'
                f'\nsha256 = "{digest(demo / "start.model")}"')
            settings += '\n[cp2k]\nasset_dir = "cp2k"\n\n[cp2k.sha256]\n'
            settings += ''.join(f'"{name}" = "{digest(asset_dir / name)}"\n' for name in cp2k.ASSETS)
            settings += ('\n[sampling]\nstrategy = "trajectory_pool"\n'
                         '\n[selection]\nstrategy = "committee"\nmin_force_std_eV_A = 0.5\n')
            for name in ("member-a", "member-b"):
                settings += ('\n[[selection.members]]\nhead = "omat_pbe"\n'
                             f'weights = "{name}.model"\nsha256 = "{digest(demo / (name + ".model"))}"\n')
            config.write_text(settings)

            run = Run.initialize(config, root / "run")
            (demo / "member-a.model").unlink()
            self.assertEqual(run.advance()["next"], "review_plan")
            step = run.advance(reviewed_plan=run.root / "propose" / "report.json")
            self.assertEqual(step, {"next": "enable_execution", "stage": "select"})
            with self.assertRaisesRegex(ValueError, "explicit execute"):
                run.select()

            def predictor(backend, settings, checkpoint):
                self.assertEqual(backend, "mace")
                self.assertEqual(settings["head"], "omat_pbe")
                self.assertEqual(digest(checkpoint), settings["sha256"])
                sign = 1. if checkpoint.stem == "1" else -1.

                def predict(atoms):
                    forces = np.zeros((len(atoms), 3))
                    if atoms.get_distance(0, 1) > 3.:
                        forces[0, 0] = sign
                    return 0., forces
                return predict

            with patch.object(training, "predictor", side_effect=predictor):
                report = run.select(execute=True)
            self.assertEqual(report["strategy"], "committee")
            self.assertEqual(set(report["committee_scores_eV_A"]), {"parent-train-001", "parent-train-002"})
            projected = {row["id"]: row for layer in report["projection"].values() for row in layer["points"]}
            self.assertEqual(projected["parent-train-001"]["status"], "below_threshold")
            self.assertEqual(projected["parent-train-002"]["status"], "selected")
            self.assertEqual(len(run.prepare_labels()["jobs"]), 3)
            self.assertEqual(run.advance()["next"], "run_reference_jobs")

    def test_guided_run_stops_for_review_then_completes_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run = Run.initialize(make_example(root / "demo"), root / "run")
            first = run.advance()
            self.assertEqual(first["next"], "review_plan")
            self.assertFalse((run.root / "plan").exists())
            second = run.advance(reviewed_plan=run.root / "propose" / "report.json")
            self.assertEqual(second["next"], "review_validation")
            self.assertTrue(run.status()["stages"]["train"])
            self.assertFalse(run.status()["stages"]["validate"])
            self.assertTrue(run.validate()["passed"])
            self.assertEqual(run.advance()["next"], "complete")

    def test_target_only_keeps_required_anchor_but_drops_other_replay_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = make_example(root / "demo")
            config.write_text(config.read_text() + '\n[training]\nstrategy = "target_only"\n')
            inv_path = config.parent / "inventory.json"
            inventory = json.loads(inv_path.read_text())
            from matris_workflow.example import reference
            from matris_workflow.manifest import geometry

            for i, window in enumerate(("train-0.extxyz", "train-2.extxyz")):
                atoms = geometry(config.parent / window)
                if i == 1:
                    atoms.positions[0, 1] += .07
                    from matris_workflow.manifest import write_geometry
                    window = "archive-extra.extxyz"
                    write_geometry(config.parent / window, atoms)
                label = f"old-{i}.json"
                (config.parent / label).write_text(json.dumps(reference(atoms)))
                inventory["replay"].append({"id": f"old-{i}", "geometry": window, "label": label, "network": "train"})
            inv_path.write_text(json.dumps(inventory))
            run = Run.initialize(config, root / "run")
            run.advance()
            run.advance(reviewed_plan=run.root / "propose" / "report.json")
            plan = run.training_plan()
            self.assertEqual(plan["strategy"], "target_only")
            self.assertEqual(plan["replay_frames"], 1)
            self.assertEqual(plan["excluded_replay_frames"], 1)
