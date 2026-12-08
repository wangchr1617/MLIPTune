import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from matris_workflow import Run, make_example
from matris_workflow.cli import main


class RecipePlotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = make_example(self.root / "demo")
        self.run = Run.initialize(self.config, self.root / "run")
        self.run.diagnose()
        self.run.propose()

    def task(self, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["-task", *args])
        return code, json.loads(output.getvalue())

    def select(self):
        self.run.freeze(self.run.root / "propose" / "report.json")
        self.run.sample()
        return self.run.select()

    def train(self):
        self.select()
        self.run.prepare_labels()
        source = self.run.replay_labels(self.run.root / "label-pack", self.root / "labels")
        self.run.collect(source)
        self.run.train()

    def test_recipe_identity_is_explicit_and_unknown_names_are_rejected(self):
        self.assertEqual(self.run.recipe.name, "w12_chloride")
        text = self.config.read_text().replace('recipe = "w12_chloride"', 'recipe = "missing"')
        self.config.write_text(text)
        with self.assertRaisesRegex(ValueError, "Unknown recipe"):
            Run.initialize(self.config, self.root / "unknown")

    def test_draft_budget_subtask_writes_review_file_without_freezing(self):
        out = self.root / "review.json"
        code, result = self.task("202", "2", "3", "--run", str(self.run.root),
                                 "--output", str(out))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.read_text())["budget"], 3)
        self.assertFalse((self.run.root / "plan").exists())
        with self.assertRaises(SystemExit):
            main(["-task", "202", "2", "0.04", "--run", str(self.run.root), "--output", str(out)])

    def test_pca_report_preserves_candidate_projection_and_exports(self):
        selected = self.select()
        chart = selected["projection"]
        self.assertGreaterEqual(sum(len(layer["points"]) for layer in chart.values()), 2)
        out = self.root / "selection-plot"
        code, result = self.task("702", "1", "--run", str(self.run.root), "--output", str(out))
        self.assertEqual(code, 0)
        self.assertTrue((out / "pca-fps.png").is_file())
        self.assertTrue((out / "pca-fps.csv").is_file())
        self.assertIn("pc1,pc2", (out / "pca-fps.csv").read_text())

    def test_force_plot_exports_matched_components_without_opening_independent_labels(self):
        self.train()
        out = self.root / "force-plot"
        code, result = self.task("701", "1", "--run", str(self.run.root), "--output", str(out))
        self.assertEqual(code, 0)
        self.assertEqual(result["source"], "synthetic_replay")
        self.assertTrue((out / "force-parity.png").is_file())
        self.assertIn("reference,before,after", (out / "force-components.csv").read_text())
        with self.assertRaisesRegex(ValueError, "independent"):
            self.run.plot_forces("independent", self.root / "held", evaluation_root=self.root / "missing")

    def test_training_subtask_estimates_without_changing_inputs(self):
        self.select()
        self.run.prepare_labels()
        code, preview = self.task("501", "2", "2", "--profiles", "readout", "last_block",
                                  "--run", str(self.run.root))
        self.assertEqual(code, 0)
        self.assertEqual(preview["total_updates"], 20)
        self.assertFalse(preview["ready"])
        self.assertEqual(self.run.training_plan()["profiles"], ["synthetic"])

    def test_completed_independent_plot_rejects_changed_label(self):
        self.train()
        self.assertTrue(self.run.validate()["passed"])
        result = self.run.plot_forces("independent", self.root / "scored-plot")
        self.assertEqual(result["frames"], 4)
        label = self.config.parent / "evaluation-0.json"
        label.write_text(label.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "Independent label digest"):
            self.run.plot_forces("independent", self.root / "changed-plot")

    def test_common_cp2k_deck_supports_declared_xyz_boundary(self):
        from ase import Atoms

        from matris_workflow import cp2k
        from matris_workflow.example import cp2k_replay

        atoms = Atoms("Si2", positions=[[1., 1., 1.], [3., 3., 3.]], cell=[8., 8., 8.], pbc=True)
        import numpy as np

        atoms.new_array("atom_id", np.array([1, 2]))
        protocol = dict(self.run.recipe.reference_protocol({}), periodic="XYZ")
        text = cp2k.deck(atoms, protocol, valence={"Si": 4})
        self.assertEqual(text.count("PERIODIC XYZ"), 2)
        self.assertIn("POISSON_SOLVER PERIODIC", text)
        label = cp2k.parse_output(cp2k_replay(atoms, protocol), atoms, protocol)
        self.assertEqual(len(label["forces"]), 2)

    def test_common_evaluation_dispatches_to_a_recipe_without_reaction_states(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from matris_workflow.recipes import RECIPES

        recipe = SimpleNamespace(name="test_recipe", min_label_budget=1, require_pairs=False,
                                 check_state=lambda *_: None,
                                 segments=lambda *_: [],
                                 force_observables=lambda atoms, row: (list(range(len(atoms))), {}))
        config = self.config.read_text().replace('recipe = "w12_chloride"', 'recipe = "test_recipe"')
        self.config.write_text(config)
        with patch.dict(RECIPES, {recipe.name: recipe}):
            run = Run.initialize(self.config, self.root / "recipe-run")
            report = run.diagnose()
        self.assertEqual(report["pairs"], [])
        self.assertEqual(len(report["points"]), 4)
        self.assertEqual(report["points"][0]["radial"], {})

class VisualScalingTests(unittest.TestCase):
    def test_pca_preserves_unit_scale_for_nearly_one_dimensional_data(self):
        from unittest.mock import patch

        from matris_workflow import plots

        projection = {"md": {"variance_2d": [1., 0.], "points": [
            {"id": "a", "pc1": -.03, "pc2": 3e-19, "status": "selected"},
            {"id": "b", "pc1": .03, "pc2": -3e-19, "status": "candidate"},
        ]}}
        with tempfile.TemporaryDirectory() as temp:
            def check_figure(figure, *_):
                axis = figure.axes[0]
                figure.canvas.draw()
                self.assertEqual(axis.get_aspect(), 1.)
                # Numerical noise stays close to PC2=0 instead of spanning the panel.
                self.assertLess(3e-19 / (axis.get_ylim()[1] - axis.get_ylim()[0]), 1e-10)

            destination = Path(temp) / "plot"
            with patch.object(plots, "_save_figure", side_effect=check_figure):
                plots.pca(projection, destination, source="iterative_md", recipe="periodic")

    def test_multihead_force_plot_exports_separate_series_and_head_mapping(self):
        import csv
        from unittest.mock import patch

        from matris_workflow import plots

        rows = [
            {"id": "target-1", "reference": 1., "before": .5, "after": .75},
            {"id": "replay-1", "reference": 0., "before": 0., "after": .125},
        ]
        by_frame = {"target-1": "target", "replay-1": "replay"}
        with tempfile.TemporaryDirectory() as temp:
            def check_figure(figure, *_):
                self.assertEqual([len(axis.collections) for axis in figure.axes], [2, 2])
                self.assertEqual({text.get_text() for text in figure.legends[0].get_texts()},
                                 {"replay", "target"})

            destination = Path(temp) / "plot"
            with patch.object(plots, "_save_figure", side_effect=check_figure):
                report = plots.forces(rows, destination, source="multihead_mace", dataset="training",
                                      provenance={"model_heads_by_frame": by_frame})
            self.assertEqual(report["component_mae_by_head_eV_A"], {
                "target": {"before": .5, "after": .25},
                "replay": {"before": 0., "after": .125},
            })
            with (destination / "force-components.csv").open() as handle:
                labels = {row["id"]: row["head"] for row in csv.DictReader(handle)}
            self.assertEqual(labels, by_frame)
