import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mlip_tune import Run, make_example
from matris_workflow.manifest import geometry


class PeriodicDemoTests(unittest.TestCase):
    def test_periodic_demo_is_a_complete_crystal_replay(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = make_example(root / "demo", recipe="periodic")
            inventory = json.loads((config.parent / "inventory.json").read_text())
            first = geometry(config.parent / inventory["branches"][0]["windows"][0])
            self.assertEqual(first.get_chemical_formula(), "Si2")
            self.assertEqual(first.pbc.tolist(), [True, True, True])

            run = Run.initialize(config, root / "run")
            self.assertEqual(run.recipe.name, "periodic")
            self.assertEqual(run.advance()["next"], "review_plan")
            plan = run.root / "propose" / "report.json"
            self.assertEqual(run.advance(reviewed_plan=plan)["next"], "review_validation")
            self.assertTrue(run._report("train")["admitted"])
            self.assertEqual(run.status()["labels"]["pending"], [])
            validation = run.validate()
            self.assertEqual(validation["evaluation_kind"], "synthetic_replay")
            self.assertTrue(validation["passed"])
            self.assertTrue(validation["candidate"]["points"])
