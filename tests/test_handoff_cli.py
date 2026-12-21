"""Machine-readable handoff commands, trust pins supplied by the worker."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mlip_tune as api
from matris_workflow.manifest import digest, save
from test_v070_cli import invoke


class HandoffCommandTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_staged_review_archive_and_authenticated_restore(self):
        run = api.Run.initialize(api.make_example(self.root / "demo", recipe="periodic"), self.root / "run")
        code, data, _ = invoke("stage", "prepare", "--run", str(run.root))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(data)["next"], "review_plan")
        bundle = self.root / "published"
        code, data, _ = invoke("archive-run", "--run", str(run.root), "--output", str(bundle), "--run-id", "test")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(data)["stage"], "prepare")
        target = self.root / "restored"
        restore = ("restore-run", "--bundle", str(bundle), "--run", str(target), "--expected-run-id", "test",
                   "--expected-round", "1", "--expected-stage", "prepare", "--first")
        self.assertEqual(invoke(*restore)[0], 2)
        with patch.dict(os.environ, {"MLIPTUNE_TRUSTED_RUN_MANIFEST_SHA256": digest(bundle / "run_manifest.json")}):
            code, data, error = invoke(*restore)
            self.assertEqual((code, error), (0, ""))
        self.assertEqual(json.loads(data)["run"], str(target.resolve()))

    def test_grouped_split_and_no_self_declared_model_trust(self):
        records = self.root / "groups.json"
        save(records, [dict(id=name, trajectory_id=name) for name in "abc"])
        code, data, _ = invoke("grouped-split", "--records", str(records))
        self.assertEqual(code, 0)
        self.assertEqual(set(json.loads(data)), {"train", "development", "evaluation"})
        args = ("export-lammps", "--model", str(records), "--interface", "libtorch",
                "--dtype", "float64", "--accelerator", "cpu", "--output", str(self.root / "bad"))
        self.assertEqual(invoke(*args, "--trusted-model-sha256", digest(records))[0], 2)
        self.assertEqual(invoke(*args)[0], 2)
        self.assertFalse((self.root / "bad").exists())

    def test_periodic_preparation_has_only_structured_sampling_and_training_controls(self):
        settings = self.root / "md.json"
        args = ("prepare", "--trajectory", "train.extxyz", "--output", "project", "--sampling", str(settings),
                "--backend", "mace", "--device", "cuda", "--profiles", "readout", "--batch-size", "2",
                "--epochs", "1", "--stress-weight", "50", "--stress-gate", ".02", "--energy-weight", ".1",
                "--ensemble-seeds", "3", "5", "--ensemble-bootstrap", "--committee-top-fraction", ".2")
        with patch("matris_workflow.prepare.import_project", return_value={}) as prepare:
            save(settings, None)
            self.assertEqual(invoke(*args)[0], 2)
            prepare.assert_not_called()
            save(settings, {"strategy": "iterative_md", "steps": 2, "rounds": 3})
            self.assertEqual(invoke(*args)[0], 0)
            kwargs = prepare.call_args.kwargs
            self.assertEqual(kwargs["profiles"], ["readout"])
            self.assertEqual(kwargs["sampling"]["rounds"], 3)
            self.assertEqual(kwargs["ensemble_seeds"], [3, 5])
            self.assertEqual(kwargs["committee_top_fraction"], .2)
            self.assertTrue(kwargs["ensemble_bootstrap"])
