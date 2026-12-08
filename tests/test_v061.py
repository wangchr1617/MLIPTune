"""Acceptance tests for the v0.6.1 workflow controls."""
import shutil
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read

from matris_workflow import acquisition, training
from matris_workflow.example import reference
from matris_workflow.manifest import digest, load, save
from matris_workflow.prepare import import_project
from matris_workflow.run import Run

import test_prepare


class CommitteeFocusTests(unittest.TestCase):
    def test_focus_configuration_only_for_periodic_committee(self):
        config = {"model": {"device": "cpu"}, "training": {"ensemble_seeds": [1, 2]},
                  "sampling": {"strategy": "iterative_md"},
                  "selection": {"focus_elements": ["Zr"], "focus_radius_A": 3.4}}
        self.assertEqual(acquisition.settings(config, "matris")["focus_elements"], ["Zr"])
        for values in ({"focus_elements": []}, {"focus_elements": ["zr"]},
                       {"focus_elements": ["Zr", "Zr"]}, {"focus_radius_A": True},
                       {"focus_radius_A": 0}, {"focus_elements": "Zr"}):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "focus_"):
                acquisition.settings(config | {"selection": config["selection"] | values}, "matris")
        for config in (
            {"recipe": "w12_chloride", "selection": {"focus_elements": ["Zr"]}},
            {"training": {}, "selection": {"strategy": "pca_fps", "focus_elements": ["Zr"]}},
            {"selection": {"focus_radius_A": 3.4}},
        ):
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, "focus_"):
                acquisition.settings({"model": {"device": "cpu"}, "training": {"ensemble_seeds": [1, 2]},
                                      "sampling": {"strategy": "iterative_md"}} | config, "matris")

    def test_focus_includes_minimum_image_shell_and_refuses_absent_element(self):
        atoms = Atoms("ZrClLi", positions=[[.25, 0, 0], [9.75, 0, 0], [4, 0, 0]],
                      cell=[10, 10, 10], pbc=True)
        np.testing.assert_array_equal(acquisition.focus_indices(atoms, ["Zr"]), [0])
        np.testing.assert_array_equal(acquisition.focus_indices(atoms, ["Zr"], .5), [0, 1])
        with self.assertRaisesRegex(ValueError, "Zr"):
            acquisition.focus_indices(atoms[1:], ["Zr"], 3.4)


class SealedPrepareTests(unittest.TestCase):
    setUp = test_prepare.PrepareTests.setUp
    trajectory = test_prepare.PrepareTests.trajectory

    def fixture(self):
        train = self.trajectory("train.extxyz", [-.03, .06, .08], labeled=True)
        holdout = self.trajectory("holdout.extxyz", [.025, .095])
        labels = self.root / "external"
        labels.mkdir()
        for i, atoms in enumerate(read(holdout, index=":")):
            atoms.new_array("atom_id", np.array([1, 2]))
            save(labels / f"label-{i}.json", reference(atoms))
        return train, holdout, labels

    def test_sealed_labels_stay_external_and_validate_against_original_file_hash(self):
        train, holdout, labels = self.fixture()
        project = self.root / "project"
        development = self.trajectory("development.extxyz", [-.07, .05], labeled=True)
        prepared = import_project(project, [train], development=[development], evaluation=[holdout], labels=labels,
                                  valence={"Si": 4}, sealed_evaluation=True)
        inventory = load(prepared["inventory"])
        paths = [labels / row["label"] for row in inventory["evaluation"]]
        self.assertEqual([p.name for p in paths], ["label-0.json", "label-1.json"])
        self.assertEqual([digest(p) for p in paths], [row["label_sha256"] for row in inventory["evaluation"]])
        self.assertFalse((project / "holdout").exists())
        self.assertTrue(all(str(p) not in load(prepared["manifest"])["sources_sha256"] for p in paths))
        self.assertFalse(any(project.rglob("label-*.json")))
        run = Run.initialize(prepared["config"], self.root / "run")
        proposal = run.advance()["proposal"]
        self.assertEqual(run.advance(reviewed_plan=proposal)["next"], "review_validation")
        old = paths[0].read_bytes()
        paths[0].write_bytes(old + b"\n")
        with self.assertRaisesRegex(ValueError, "digest"):
            run.validate(labels)
        paths[0].write_bytes(old)
        self.assertTrue(run.validate(labels)["passed"])

    def test_single_external_file_requires_a_valid_independent_label(self):
        train, holdout, labels = self.fixture()
        from ase.io import write

        single = self.root / "single.extxyz"
        write(single, read(holdout, index=0), format="extxyz")
        label_path = labels / "label-0.json"
        prepared = import_project(self.root / "one", [train], evaluation=[single],
                                  labels=label_path, valence={"Si": 4}, sealed_evaluation=True)
        self.assertEqual(load(prepared["inventory"])["evaluation"][0]["label"], label_path.name)
        payload = load(label_path)
        save(label_path, payload | {"energy_unit": "J"})
        with self.assertRaisesRegex(ValueError, "units"):
            import_project(self.root / "bad", [train], evaluation=[single],
                           labels=label_path, valence={"Si": 4}, sealed_evaluation=True)
        with self.assertRaisesRegex(ValueError, "Missing external"):
            import_project(self.root / "missing", [train], evaluation=[holdout],
                           labels=labels / "label-1.json", valence={"Si": 4}, sealed_evaluation=True)

    def test_prevalidated_seal_import_needs_only_attestation_and_geometry(self):
        train, holdout, labels = self.fixture()
        seal = self.root / "seal.json"
        manifest = []
        for path in sorted(labels.iterdir()):
            manifest.append({"geometry_id": load(path)["geometry_id"], "label": path.name,
                             "label_sha256": digest(path)})
        save(seal, manifest)
        shutil.rmtree(labels)
        prepared = import_project(self.root / "project", [train], evaluation=[holdout],
                                  valence={"Si": 4}, sealed_evaluation=True, evaluation_manifest=seal)
        self.assertEqual(len(load(prepared["inventory"])["evaluation"]), 2)
        Run.initialize(prepared["config"], self.root / "run")
        manifest[0]["label"] = "../escape.json"
        save(seal, manifest)
        with self.assertRaisesRegex(ValueError, "relative|escape"):
            import_project(self.root / "bad", [train], evaluation=[holdout],
                           valence={"Si": 4}, sealed_evaluation=True, evaluation_manifest=seal)


class L2ReductionTests(unittest.TestCase):
    def test_strict_reduction_option_and_mean_default(self):
        settings = {"strategy": "l2_sp", "l2_strength": 1.}
        self.assertEqual(training.options("matris", settings)["l2_reduction"], "mean")
        self.assertEqual(training.options("matris", settings | {"l2_reduction": "sum"})["l2_reduction"], "sum")
        with self.assertRaisesRegex(ValueError, "l2_reduction"):
            training.options("matris", settings | {"l2_reduction": "median"})

    @unittest.skipUnless(find_spec("torch"), "optional Torch runtime is unavailable")
    def test_reduction_and_negligible_warning_use_effective_loss(self):
        import torch

        results = {}
        for strength, reduction in [(1., "mean"), (1., "sum"), (1e-12, "sum")]:
            parameter = torch.nn.Parameter(torch.zeros(4, dtype=torch.float64))
            frames = {key: (Atoms("Si"), {"forces": np.zeros((1, 3))}) for key in ("a", "b")}
            plan = training.plan("matris", list(frames), [], {
                "strategy": "l2_sp", "l2_strength": strength, "l2_reduction": reduction,
                "lr": .1, "pair_weight": 0.,
            })
            def evaluate(_atoms, _task):
                return parameter.sum(), (parameter.mean() + 1.).expand(1, 3)
            results[strength, reduction] = training.optimize(
                frames, [], plan, [None], [("weights", parameter)], evaluate, lambda _: None, "cpu")
        mean, total, tiny = (results[key]["epoch_history"][0] for key in [(1., "mean"), (1., "sum"), (1e-12, "sum")])
        self.assertAlmostEqual(total["weighted_loss"]["l2_sp"], 4 * mean["weighted_loss"]["l2_sp"])
        self.assertGreater(total["parameter_displacement_rms"], 0.)
        self.assertIn("l2_sp_contribution_negligible", tiny["warnings"])
        self.assertEqual(results[1e-12, "sum"]["warnings"], tiny["warnings"])
