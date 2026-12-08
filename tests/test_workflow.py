import json
import shutil
import tempfile
import unittest
from pathlib import Path

from matris_workflow import Run, make_example
from matris_workflow.cp2k import parse_output


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = make_example(self.root / "demo")
        self.run = Run.initialize(self.config, self.root / "run")

    def prepare(self):
        self.run.diagnose()
        self.run.propose()
        self.run.freeze(self.run.root / "propose" / "report.json")
        self.run.sample()
        return self.run.select()

    def test_offline_cycle_and_resume(self):
        selected = self.prepare()
        self.assertEqual(len(selected["pairs"]), 2)
        self.assertEqual(len(selected["frames"]), 3)
        self.assertEqual(self.run.select(), selected)
        pack = self.run.prepare_labels()
        moved = shutil.copytree(self.run.root / "label-pack", self.root / "relocated")
        results = self.run.replay_labels(moved, self.root / "results")
        self.assertEqual(len(self.run.collect(results)["accepted"]), len(pack["jobs"]))
        self.assertTrue(self.run.train()["admitted"])
        self.assertEqual(self.run.validate()["evaluation_kind"], "synthetic_replay")
        self.assertTrue(self.run.validate()["passed"])

    def test_missing_results_can_be_retried(self):
        self.prepare()
        pack = self.run.prepare_labels()
        results = self.run.replay_labels(self.run.root / "label-pack", self.root / "results")
        first = pack["jobs"][0]["id"]
        output = results / first / "output.log"
        saved = output.read_bytes()
        output.unlink()
        self.assertEqual(len(self.run.collect(results)["pending"]), 1)
        with self.assertRaisesRegex(ValueError, "Pending"):
            self.run.train()
        output.write_bytes(saved)
        self.assertEqual(self.run.collect(results)["pending"], [])

    def test_tampered_artifact_and_holdout_rejected(self):
        self.prepare()
        geometry = next((self.run.root / "sample").glob("*.extxyz"))
        geometry.write_text("invalid")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.run.select()
        demo = self.config.parent
        rows = json.loads((demo / "inventory.json").read_text())
        rows["branches"][0]["network"] = rows["evaluation"][0]["network"]
        (demo / "inventory.json").write_text(json.dumps(rows))
        with self.assertRaisesRegex(ValueError, "split"):
            Run.initialize(self.config, self.root / "another")

    def test_invalid_cp2k_log(self):
        with self.assertRaises(ValueError):
            parse_output("SCF run NOT converged", None, {})

    def test_failed_development_does_not_load_independent_labels(self):
        config = self.config.read_text().replace("pair_eV = 0.05", "pair_eV = 1e-18")
        self.config.write_text(config)
        path = self.config.parent / "development-3.json"
        label = json.loads(path.read_text())
        label["energy"] += 0.5
        path.write_text(json.dumps(label))
        self.run = Run.initialize(self.config, self.root / "reject-run")
        self.prepare()
        self.run.prepare_labels()
        output = self.run.replay_labels(self.run.root / "label-pack", self.root / "reject-results")
        self.run.collect(output)
        self.assertFalse(self.run.train()["admitted"])
        for path in self.config.parent.glob("evaluation-*.json"):
            path.unlink()
        self.assertEqual(self.run.validate()["state"], "heldout_pending")

    def test_cp2k_rejects_wrong_periodicity_and_force_row_order(self):
        from matris_workflow.cp2k import protocol
        from matris_workflow.example import cp2k_replay
        from matris_workflow.manifest import geometry

        atoms = geometry(self.config.parent / "train-0.extxyz")
        spec = protocol({})
        log = cp2k_replay(atoms, spec)
        self.assertEqual(len(parse_output(log, atoms, spec)["forces"]), len(atoms))
        with self.assertRaisesRegex(ValueError, "XY periodicity"):
            parse_output(log.replace("Periodicity XY", "Periodicity XYZ"), atoms, spec)
        with self.assertRaisesRegex(ValueError, "force row"):
            parse_output(log.replace("FORCES| 1 ", "FORCES| 2 ", 1), atoms, spec)

    def test_independent_labels_are_not_copied_to_run(self):
        self.assertFalse(list((self.run.root / "inputs").rglob("evaluation-*.json")))
        inventory = self.config.parent / "inventory.json"
        data = json.loads(inventory.read_text())
        data["development"][0]["label"] = data["evaluation"][0]["label"]
        inventory.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Independent label"):
            Run.initialize(self.config, self.root / "leak")

    def test_portable_launcher_records_inputs_and_refuses_overwrite(self):
        import subprocess

        self.prepare()
        pack = self.run.prepare_labels()
        bundle = shutil.copytree(self.run.root / "label-pack", self.root / "launcher copy")
        key = pack["jobs"][0]["id"]
        (bundle / "assets").mkdir()
        (bundle / "assets" / "BASIS_MOLOPT").write_text("mock parameter fixture")
        mock = self.root / "stub.sh"
        mock.write_text('test "$1" = "-i" && test -f "$2" && test -f ../../assets/BASIS_MOLOPT\n')
        result = self.root / "returned results"
        command = ["sh", str(bundle / "run_case.sh"), key, str(result), "sh", str(mock)]
        subprocess.run(command, cwd=self.root, check=True)
        self.assertIn(pack["jobs"][0]["input_sha256"], (result / key / "input-hashes").read_text())
        again = subprocess.run(command, cwd=self.root, capture_output=True)
        self.assertEqual(again.returncode, 2)
        self.assertIn(b"Result already exists", again.stderr)

    def test_existing_compatible_anchor_is_reused(self):
        from matris_workflow.example import reference
        from matris_workflow.manifest import geometry

        demo = self.config.parent
        path = demo / "inventory.json"
        inventory = json.loads(path.read_text())
        row = dict(inventory["development"][0], id="previous-anchor", network="train",
                   geometry="train-0.extxyz", label="archive.json")
        inventory["replay"].append(row)
        (demo / "archive.json").write_text(json.dumps(reference(geometry(demo / row["geometry"]))))
        path.write_text(json.dumps(inventory))
        self.run = Run.initialize(self.config, self.root / "reuse-run")
        selection = self.prepare()
        self.assertEqual(len(selection["frames"]), 2)
        self.assertEqual(selection["pairs"][0]["anchor"], row["id"])
        self.assertEqual(len(self.run.prepare_labels()["jobs"]), 2)

    def test_matris_comparison_publishes_the_admitted_epoch(self):
        from unittest.mock import patch

        from matris_workflow import training
        from matris_workflow.example import predict
        from matris_workflow.manifest import digest, geometry, save

        self.prepare()
        self.run.prepare_labels()
        output = self.run.replay_labels(self.run.root / "label-pack", self.root / "comparison-results")
        self.run.collect(output)
        _, frames, pairs, accepted = self.run._training_data()
        plan = training.plan("matris", list(frames), pairs,
                             {"profiles": ["readout", "full"], "epochs": 2})
        plan.update(ready=True, pending_labels=[])
        start = self.root / "fixture-start"
        save(start, {"coefficient": 0.10})
        seen = []

        def fit(_frames, _pairs, checkpoint, _model, schedule, profile, outputs):
            self.assertEqual(checkpoint, start)
            self.assertEqual(schedule, plan)
            seen.append(profile)
            for path, coefficient in zip(outputs, [0.25, 0.10] if profile == "readout" else [0.20, 0.40]):
                save(path, {"coefficient": coefficient})
            return {"parameter_names": [profile], "trainable_parameters": 1}

        def predictor(_, __, checkpoint):
            return lambda atoms: predict(atoms, json.loads(checkpoint.read_text())["coefficient"])

        develop = {row["id"]: (geometry(self.run._data(row["geometry"])),
                               json.loads(self.run._data(row["label"]).read_text()))
                   for row in self.run.inventory["development"]}
        self.run.config["mode"] = "matris"
        # Simulate MatRIS checkpoints while retaining the replay labels and frozen stages.
        with patch.object(self.run, "_training_data", return_value=(plan, frames, pairs, accepted)), \
                patch.object(self.run, "_starting", return_value=start), \
                patch.object(self.run, "_labeled", return_value=develop), \
                patch.object(training, "fit_matris", side_effect=fit), \
                patch.object(training, "predictor", side_effect=predictor):
            with self.assertRaisesRegex(ValueError, "execute"):
                self.run.train()
            report = self.run.train(execute=True)
        self.assertEqual(seen, ["readout", "full"])
        self.assertTrue(report["admitted"])
        self.assertEqual((report["profile"], report["epoch"]), ("readout", 1))
        self.assertEqual(len(report["candidates"]), 4)
        self.assertEqual(digest(self.run.root / "train" / "candidate.pth.tar"), report["sha256"])
