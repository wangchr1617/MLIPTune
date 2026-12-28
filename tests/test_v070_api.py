"""Downstream use of a trained Run through the supported MLIPTune API."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from ase import Atoms, units
from ase.calculators.calculator import Calculator
from ase.calculators.emt import EMT
from ase.io import read, write
from ase.md.verlet import VelocityVerlet

import mlip_tune as public
import test_adaptive_campaign


class PublicApiTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = public.make_example(self.root / "project", recipe="periodic")

    def initialize(self):
        return public.Run.initialize(self.config, self.root / "run")

    def advance_to_training(self, run):
        run.advance()
        return run.advance(reviewed_plan=run.root / "propose" / "report.json")

    def test_exports_and_error_hierarchy(self):
        self.assertEqual(public.__version__, "0.9.0")
        for name in ("Run", "make_example", "prepare_project", "doctor", "check_config",
                     "write_scheduler_script", "available_backends", "available_oracles", "available_recipes"):
            with self.subTest(name=name):
                self.assertIn(name, public.__all__)
                self.assertTrue(callable(getattr(public, name)))
        for error in (public.ConfigError, public.StageOrderError, public.IntegrityError, public.GateNotPassedError):
            self.assertTrue(issubclass(error, public.MLIPTuneError))
            self.assertTrue(issubclass(error, ValueError))
        self.assertEqual(set(public.available_backends()), {"matris", "mace", "sevennet"})
        self.assertEqual(set(public.available_oracles()), {"cp2k", "vasp"})
        self.assertIn("periodic", public.available_recipes())

    def test_missing_gates_reports_config_and_suggests_fix(self):
        self.config.write_text(self.config.read_text().replace("[gates]", "[gaets]"))
        with self.assertRaisesRegex(public.ConfigError, r"(?s)project\.toml.*\[gates\].*(Set|Add|Restore)"):
            self.initialize()
        self.assertFalse((self.root / "run").exists())

    def test_prepare_and_check_use_public_paths_and_return_a_runnable_project(self):
        demo = self.config.parent
        trajectories = {}
        for split in ("train", "development", "evaluation"):
            frames = [read(path) for path in sorted(demo.glob(f"{split}-*.extxyz"))]
            trajectories[split] = self.root / f"{split}.extxyz"
            write(trajectories[split], frames)
        imported = public.prepare_project(
            self.root / "imported", [trajectories["train"]], development=[trajectories["development"]],
            evaluation=[trajectories["evaluation"]], valence={"Si": 4}, labels=demo, sealed_evaluation=True,
        )
        self.assertEqual(imported["requires"], [])
        self.assertTrue(Path(imported["inventory"]).is_file())
        self.assertTrue(Path(imported["manifest"]).is_file())
        self.assertEqual(public.doctor(imported["config"])["backend"], "replay")
        preflight = public.check_config(imported["config"])
        self.assertTrue(preflight["passed"], preflight["issues"])
        run = public.Run.initialize(imported["config"], self.root / "import-run")
        self.assertEqual(self.advance_to_training(run)["next"], "review_validation")
        self.assertTrue(run.summary()["requires_evaluation_root"])
        self.assertTrue(run.validate(demo)["passed"])
        with self.assertRaisesRegex(public.ConfigError, "Sealed independent plots require --evaluation-root"):
            run.plot_forces("independent", self.root / "plot")

    def test_summary_keeps_independent_inputs_unopened_when_gate_fails(self):
        inventory = json.loads((self.config.parent / "inventory.json").read_text())
        path = self.config.parent / inventory["development"][0]["label"]
        record = json.loads(path.read_text())
        record["forces"][0][0] += 1.
        path.write_text(json.dumps(record))
        run = self.initialize()
        self.advance_to_training(run)
        for row in inventory["evaluation"]:
            (self.config.parent / row["label"]).unlink()
        self.assertEqual(run.validate()["state"], "heldout_pending")
        summary = run.summary()
        self.assertEqual(summary["next"], "no_admitted_candidate")
        self.assertIsNone(summary["evaluation"])
        self.assertIn("heldout_pending", summary["warnings"])

    def test_checkpoint_requires_training_even_when_gate_is_optional(self):
        run = self.initialize()
        with self.assertRaisesRegex(public.StageOrderError, r"(?i)train"):
            run.checkpoint_path(admitted_only=False)
        with self.assertRaises(public.StageOrderError):
            run.sample()

    def test_candidate_is_an_ase_calculator_that_updates_during_md(self):
        run = self.initialize()
        self.assertEqual(self.advance_to_training(run)["next"], "review_validation")
        self.assertEqual(run.checkpoint_path(), run.root / "train" / "candidate.json")
        calculator = run.calculator(device="cpu")
        self.assertIsInstance(calculator, Calculator)
        atoms = Atoms("Si2", positions=[[1, 0, 0], [2, 1, 1]])
        atoms.calc = calculator
        np.testing.assert_allclose(atoms.get_potential_energy(), .625)
        np.testing.assert_allclose(atoms.get_forces(), [[-.25, 0, 0], [-.5, 0, 0]])
        initial = atoms.positions.copy()
        with VelocityVerlet(atoms, .5 * units.fs) as dynamics:
            dynamics.run(3)
        self.assertLess(atoms.positions[0, 0], initial[0, 0])
        self.assertLess(atoms.get_potential_energy(), .625)

    def test_admission_is_required_by_default(self):
        inventory = json.loads((self.config.parent / "inventory.json").read_text())
        path = self.config.parent / inventory["development"][0]["label"]
        record = json.loads(path.read_text())
        record["forces"][0][0] += 1.
        path.write_text(json.dumps(record))
        run = self.initialize()
        self.assertEqual(self.advance_to_training(run)["next"], "no_admitted_candidate")
        with self.assertRaisesRegex(public.GateNotPassedError, r"(?i)development"):
            run.checkpoint_path()
        with self.assertRaises(public.GateNotPassedError):
            run.calculator()
        self.assertTrue(run.checkpoint_path(admitted_only=False).is_file())
        self.assertIsInstance(run.calculator(admitted_only=False), Calculator)

    def test_opt_out_still_checks_frozen_checkpoint_bytes(self):
        run = self.initialize()
        self.advance_to_training(run)
        checkpoint = run.checkpoint_path()
        checkpoint.write_text('{"coefficient": 0.35}')
        with self.assertRaisesRegex(public.IntegrityError, r"changed|digest"):
            run.checkpoint_path(admitted_only=False)
        with self.assertRaises(public.IntegrityError):
            run.calculator(admitted_only=False)

    def test_summary_shows_metrics_and_handoffs_without_running_stages(self):
        run = self.initialize()
        summary = run.summary()
        self.assertEqual(summary["next"], "advance")
        self.assertFalse(summary["stages"]["diagnose"])
        self.assertIsNone(summary["development"])
        self.assertIsNone(summary["evaluation"])
        run.advance()
        self.assertEqual(run.summary()["next"], "review_plan")
        run.advance(reviewed_plan=run.root / "propose" / "report.json")
        summary = run.summary()
        self.assertEqual(summary["next"], "review_validation")
        self.assertTrue(summary["development"]["passed"])
        self.assertLess(summary["development"]["metrics"]["max_force_mae_eV_A"], 1.e-10)
        self.assertIsNone(summary["evaluation"])
        self.assertFalse(summary["stages"]["validate"])
        run.validate()
        summary = run.summary()
        self.assertEqual(summary["next"], "complete")
        self.assertTrue(summary["evaluation"]["passed"])
        self.assertEqual(summary["rounds"][0]["round"], 1)
        self.assertEqual(json.loads(json.dumps(summary, allow_nan=False)), summary)

    def test_campaign_calculator_loads_terminal_round_with_selected_device(self):
        fixture = test_adaptive_campaign.AdaptiveCampaignTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        run = public.Run.initialize(fixture.config, fixture.root / "campaign")
        self.assertEqual(run.summary()["next"], "enable_execution")
        run.advance(execute=True)
        first = fixture.enter(run)
        script = public.write_scheduler_script(run.root / "label-pack", "slurm", self.root / "job.sh")
        self.assertEqual(script, self.root / "job.sh")
        self.assertIn("run_case.sh", script.read_text())
        first_round = run.advance(execute=True, results=first)
        self.assertEqual(first_round["round"], 2)
        with self.assertRaises(public.StageOrderError):
            run.checkpoint_path()
        active = Path(first_round["active_run"])
        second = fixture.enter(run, active)
        run.advance(execute=True, results=second)
        summary = run.summary()
        self.assertEqual((summary["round"], summary["total_rounds"]), (2, 2))
        self.assertEqual(summary["next"], "review_validation")
        self.assertEqual(summary["stop_reason"], "development_target_reached")
        self.assertFalse(summary["rounds"][0]["admitted"])
        self.assertTrue(summary["rounds"][1]["admitted"])
        self.assertTrue(summary["requires_evaluation_root"])
        checkpoint = active / "train" / "candidate.pth.tar"
        self.assertEqual(run.checkpoint_path(), checkpoint)
        # Replace the optional model runtime at the adapter boundary.
        with patch("matris_workflow.training.build_calculator", return_value=EMT()) as backend:
            calculator = run.calculator(device="cpu:1")
        self.assertIsInstance(calculator, Calculator)
        self.assertEqual(backend.call_args.args[:2], ("matris", checkpoint))
        self.assertEqual(backend.call_args.args[2]["device"], "cpu:1")
