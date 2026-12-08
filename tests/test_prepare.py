import tempfile
import unittest
from pathlib import Path

import numpy as np
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from matris_workflow import cp2k
from matris_workflow.example import predict
from matris_workflow.manifest import digest, geometry, load, save
from matris_workflow.prepare import import_project
from matris_workflow.run import Run


class PrepareTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def trajectory(self, name, shifts, *, labeled=False):
        path = self.root / name
        frames = []
        for offset in shifts:
            atoms = bulk("Si", "diamond", a=5.43)
            atoms.positions[1, 0] += offset
            if labeled:
                energy, forces = predict(atoms, .25)
                atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=forces)
            frames.append(atoms)
        write(path, frames, format="extxyz")
        return path

    def test_all_labeled_pool_runs_with_no_duplicate_oracle_jobs(self):
        train = self.trajectory("train.extxyz", [-.03, .06, .08], labeled=True)
        dev = self.trajectory("dev.extxyz", [-.07, .05])
        holdout = self.trajectory("holdout.extxyz", [.025, .095])
        data = self.root / "project"
        reply = import_project(data, [train], development=[dev], evaluation=[holdout], valence={"Si": 4})
        self.assertEqual(reply["requires"], [])
        inventory = load(reply["inventory"])
        self.assertEqual(len(inventory["replay"]), 3)
        self.assertEqual(digest(train), load(reply["manifest"])["sources_sha256"][str(train.resolve())])
        np.testing.assert_array_equal(geometry(data / inventory["replay"][0]["geometry"]).arrays["atom_id"], [1, 2])
        run = Run.initialize(reply["config"], self.root / "run")
        plan = run.advance()["proposal"]
        self.assertEqual(run.advance(reviewed_plan=plan)["next"], "review_validation")
        self.assertEqual(run._report("label-pack")["jobs"], [])
        self.assertEqual(len(run._report("train")["pairs"]), 2)
        self.assertTrue(run.validate()["passed"])
        self.assertFalse((run.root / "inputs/data" / inventory["evaluation"][0]["label"]).exists())

    def test_import_refuses_same_split_source_and_changed_input(self):
        train = self.trajectory("train.extxyz", [-.03, .06])
        dev = self.trajectory("dev.extxyz", [.04, .05])
        with self.assertRaisesRegex(ValueError, "distinct EXTXYZ"):
            import_project(self.root / "duplicate", [train], evaluation=[train])
        repeated = self.trajectory("other.extxyz", [.06, .07])
        with self.assertRaisesRegex(ValueError, "crosses data splits"):
            import_project(self.root / "overlap", [train], evaluation=[repeated])
        project = self.root / "project"
        result = import_project(project, [train], evaluation=[dev], valence={"Si": 4})
        selected = project / load(result["inventory"])["branches"][0]["windows"][0]
        selected.write_text(selected.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "Imported file hash mismatch"):
            Run.initialize(result["config"], self.root / "run")

    def test_single_trajectory_leaves_independent_data_explicit(self):
        train = self.trajectory("train.extxyz", [.02, .06])
        result = import_project(self.root / "project", [train], valence={"Si": 4})
        self.assertEqual(result["requires"], ["an independent --evaluation trajectory"])
        self.assertEqual(load(result["inventory"])["evaluation"], [])

    def test_import_preserves_a_real_analytic_stress_protocol(self):
        from ase.io import read

        from matris_workflow.example import reference

        train = self.trajectory("train.extxyz", [.02, .06])
        dev = self.trajectory("dev.extxyz", [.04])
        holdout = self.trajectory("held.extxyz", [.08])
        assets = self.root / "assets"
        labels = self.root / "labels"
        assets.mkdir()
        labels.mkdir()
        for name in cp2k.ASSETS:
            (assets / name).write_text(name)
        hashes = {name: digest(assets / name) for name in cp2k.ASSETS}
        stress = cp2k.reference_protocol({"stress": True, "elements": {"Si": {"valence": 4}}}, periodic="XYZ")
        metadata = {key: val for key, val in stress.items() if key.startswith("stress_")}
        for path in (dev, holdout):
            atoms = read(path)
            atoms.new_array("atom_id", np.array([1, 2]))
            label = reference(atoms)
            label.update(stress=[.01] * 6, reference_protocol=stress, asset_hashes=hashes, **metadata)
            save(labels / f"{path.stem}.json", label)
        checkpoint = self.root / "starting.pth.tar"
        checkpoint.write_bytes(b"test checkpoint")
        project = self.root / "project"
        prepared = import_project(project, [train], development=[dev], evaluation=[holdout],
                                  labels=labels, weights=checkpoint, cp2k_assets=assets)
        run = Run.initialize(prepared["config"], self.root / "run")
        self.assertTrue(run.uses_stress)
        frame, = run._labeled(run.inventory["development"]).values()
        self.assertEqual(frame[1]["stress"], [.01] * 6)
